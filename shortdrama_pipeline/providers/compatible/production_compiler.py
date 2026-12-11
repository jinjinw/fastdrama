"""Register assets once, then prepare reference boards and scene chains concurrently."""
from __future__ import annotations

import copy
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event, Lock
from pathlib import Path
from typing import Any, Callable

from shortdrama_pipeline.core.io_utils import ensure_dir, read_json, write_json
from shortdrama_pipeline.core.retry_policy import attempt_limit, retries_exhausted, RequestAttemptBudget, ExhaustedOperation, active_request_budget
from shortdrama_pipeline.core.workflow_errors import RecoverableWorkflowError
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.planning.planner import parse_canvas_draft_json, parse_json_object
from shortdrama_pipeline.planning.planner import validate_subject_casting_fields
from shortdrama_pipeline.planning.production_compiler import (
    authored_prop_bindings, carry_state, compact, expand_actor_position_slots, expand_registry_scene_bindings,
    normalize_shot_batch_fields, prefix_screenplay, registry_prompt, registry_schema,
    shot_batch_chains, shot_batch_prompt, shot_batch_schema, shot_batches, validate_json_fields, validate_json_structure,
    validate_registry, validate_authored_prop_scopes, validate_external_reference_fields,
    validate_storyboard_derivation_bases,
)
from shortdrama_pipeline.planning.production_state import ProductionBindingRepairExhausted
from shortdrama_pipeline.planning.reference_boards import (
    BOARD_FIELDS, compile_reference_board, inventory_schema, reference_board_prompt, reference_board_schema,
    scene_shot_uses,
)
from shortdrama_pipeline.planning.actor_positions import bind_actor_positions
from shortdrama_pipeline.planning.progress import planning_progress
from .planning_support import _canvas_output_limit_retry, _compact_stage_feedback
from .transport import _extract_text, post_json_budgeted


class ProductionCompilerStageError(RecoverableWorkflowError, ExhaustedOperation):
    def __init__(self, stage: str, error: Exception, attempts: int) -> None:
        super().__init__(f"production compiler {stage} failed after {attempts} local attempts: {error}",
                         code="planning.production_stage_failed",
                         details={"stage": stage, "attempts": attempts, "diagnosis": str(error), "retry_exhausted": True,
                                  "next_action": "Repair this production stage; retain the screenplay and completed stages."})
        self.public_message = f"生产策划局部阶段 {stage} 未通过，已保留剧本和完成的批次；请修复当前阶段后续跑。"
        self.retryable = False


class StagedProductionCompilerMixin:
    def _validate_production_reference_budgets(self, compiled: str, options: dict[str, Any]) -> None:
        """Check the real consumer within the producing batch, before commit."""
        context = options.get('planning_context') or {}
        image_budget = context.get('storyboard_reference_image_budget')
        video_budget = context.get('video_reference_image_budget')
        if image_budget is None and video_budget is None:
            return
        from shortdrama_pipeline.planning.reference_budget import (
            validate_storyboard_reference_budget, validate_video_reference_budget,
        )
        plan = parse_canvas_draft_json(compiled, dialogue_driven=bool(
            options.get('native_dialogue') or options.get('veo_native_dialogue')
            or context.get('i2v_native_dialogue')))
        if image_budget is not None:
            validate_storyboard_reference_budget(plan, int(image_budget))
        if video_budget is not None:
            validate_video_reference_budget(plan, int(video_budget))

    def _request_production_stage(
        self, *, stage: str, prompt: str, schema: dict[str, Any],
        options: dict[str, Any], max_tokens: int,
        validate: Callable[[dict[str, Any]], dict[str, Any]],
        stats: list[dict[str, Any]],
        validate_cached: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        prepare_result: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        normalize_result: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Retry only this contract; never append a previous full response."""
        stage_options = {key: value for key, value in options.items()
                         if key not in {"_structured_output_schema", "_structured_output_name",
                                        "_structured_output_strict", "_prompt_cache_key"}}
        ceiling = int(options.get("max_tokens_cap", self.max_tokens_cap))
        local_count = max(1, int(schema.get("properties", {}).get("shots", {}).get("minItems", 1)))
        stage_options.update(max_tokens=min(max_tokens, ceiling), max_tokens_cap=ceiling,
                             _prompt_cache_static_prefix=False,
                             shot_count=local_count, base_shot_count=local_count)
        system = "你是生产编译器。只完成当前阶段，返回符合schema的完整JSON，不返回字段补丁。用户要求、定稿剧本及已登记资产只读。"
        if self.response_format_json_schema:
            stage_options.update(_structured_output_name=f"shortdrama_{stage}",
                                 _structured_output_schema=schema, _structured_output_strict=False)
        else:
            prompt += "\n输出结构：" + compact(schema)
        fingerprint = hashlib.sha256(compact({
            "version": 1, "system": system, "prompt": prompt, "schema": schema,
            "model": stage_options.get("_model_override") or self.model,
            "endpoint": self.endpoint,
        }).encode()).hexdigest()
        root = Path(str(options["_run_dir"])) if options.get("_run_dir") else None
        checkpoint = root / "artifacts" / "planning" / "production_compiler" / f"{stage}.json" if root else None
        self._raise_if_cancelled(options)
        if checkpoint is not None and checkpoint.is_file():
            saved = read_json(checkpoint)
            if isinstance(saved, dict) and saved.get("fingerprint") == fingerprint:
                try:
                    # Actor-owned descriptions compile to internal IDs. Check
                    # that accepted canonical form without rerunning repairs.
                    if validate_cached is None:
                        validate_json_fields(saved["output"], schema)
                    result = (validate_cached or validate)(copy.deepcopy(saved["output"]))
                except (ValueError, KeyError):
                    pass
                else:
                    stats.append({"stage": stage, "cached": True, "attempts": 0})
                    return result
        attempts = attempt_limit(options.get("canvas_compiler_attempts")
                                 or options.get("canvas_draft_retry_attempts"))
        request_budget = active_request_budget() or RequestAttemptBudget(attempts)
        starting_used = request_budget.used
        last_error: Exception | None = None
        started = time.monotonic()
        for attempt in range(1, attempts + 1):
            if not request_budget.remaining:
                break
            progress = planning_progress(options)
            if attempt > 1 and progress:
                progress.retry(operation=stage, attempt=attempt, maximum=attempts,
                               step_id=options.get('_planning_progress_step'))
            messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            if last_error is not None:
                messages.append({"role": "user", "content":
                    "重新输出本阶段完整JSON，包含所有必填字段，不省略未报错字段；不是字段补丁。其他已完成阶段不变。修正以下错误："
                    + _compact_stage_feedback(last_error, limit=900)})
            for request_format in (self._planner_formats()[min(attempt - 1, len(self._planner_formats()) - 1)],):
                self._raise_if_cancelled(options)
                # Catch service failures only around the network request.
                # A NameError or a failed local file write must not reroll an LLM.
                try:
                    data = post_json_budgeted(self.client, self.endpoint,
                        self._planner_payload(messages, stage_options, request_format), budget=request_budget)
                except (OSError, RuntimeError, ValueError) as error:
                    if getattr(error, "_shortdrama_control", False) or retries_exhausted(error):
                        raise
                    last_error = error
                    continue
                self._record_api_usage(data, f"planner_{stage}", stage_options)
                self._raise_if_cancelled(options)
                report = {"stage": stage, "attempt": attempt, "messages": messages,
                          "http_attempts": request_budget.used - starting_used,
                          "shared_http_attempts": request_budget.used,
                          "schema": schema, "input_characters": sum(len(row["content"]) for row in messages)}
                try:
                    raw = _extract_text(data).strip()
                    report["raw_output"] = raw
                    if _canvas_output_limit_retry(data, stage_options, ceiling):
                        raise ValueError("本局部阶段输出未完成；保持描述简短，按完整schema重新输出。")
                    result = parse_json_object(raw)
                    if normalize_result is not None:
                        result = normalize_result(result)
                    # A misplaced field is one malformed stage response, not a
                    # casting problem for every character. Return all affected
                    # JSON paths to this stage's bounded retry before spending
                    # the shared HTTP budget on entity corrections.
                    validate_json_structure(result, schema)
                    if prepare_result is not None:
                        original = copy.deepcopy(result)
                        # Entity corrections belong to this same operation;
                        # transport and nested JSON repairs cannot reset its cap.
                        with request_budget.activate():
                            result = prepare_result(result)
                        if result != original:
                            report['accepted_after_local_repair'] = True
                    validate_json_fields(result, schema)
                    result = validate(result)
                except ProductionBindingRepairExhausted as error:
                    report["error"] = str(error)
                    raise
                except ValueError as error:
                    last_error = error
                    report["error"] = str(error)
                else:
                    report["valid"] = True
                    if checkpoint is not None:
                        write_json(ensure_dir(checkpoint.parent) / checkpoint.name,
                                   {"fingerprint": fingerprint, "output": result})
                    stats.append({"stage": stage, "cached": False, "attempts": request_budget.used - starting_used,
                                  "seconds": round(time.monotonic() - started, 3),
                                  "input_characters": report["input_characters"],
                                  "output_characters": len(raw)})
                finally:
                    # Keep the raw reply even when local repair is exhausted
                    # or a programming error interrupts validation.
                    report['http_attempts'] = request_budget.used - starting_used
                    report['shared_http_attempts'] = request_budget.used
                    if root is not None:
                        write_json(ensure_dir(root / "reports" / "production_compiler") /
                                   f"{stage}_attempt_{attempt:02d}_{request_format}.json", report)
                if report.get("valid"):
                    return result
            print(f"[planner] production {stage} attempt {attempt}/{attempts} failed: {last_error}", flush=True)
        raise ProductionCompilerStageError(stage, last_error or ValueError("no JSON response"), request_budget.used - starting_used) from last_error

    def _prepare_registry_subjects(
        self, result: dict[str, Any], screenplay: dict[str, Any], subject_schema: dict[str, Any],
        options: dict[str, Any], stats: list[dict[str, Any]], repaired: set[str],
    ) -> dict[str, Any]:
        """Repair one entity within the registry's remaining request budget."""
        rows = result.get('subjects')
        people = {person['id']: person for person in screenplay['characters']}
        if (not isinstance(rows, list) or any(not isinstance(row, dict) or not isinstance(row.get('id'), str) for row in rows)
                or len(rows) != len(people) or {row.get('id') for row in rows} != set(people)):
            return result  # An unlocatable structural failure keeps the stage's normal retry.
        candidate = copy.deepcopy(result)
        for index, row in enumerate(candidate['subjects']):
            identity = row['id']
            leaf = copy.deepcopy(subject_schema)
            leaf['properties']['id']['enum'] = [identity]
            visual = row.get('visual_spec') if isinstance(row.get('visual_spec'), dict) else {}
            for field in ('form', 'casting_origin'):
                constraint = leaf['properties']['visual_spec']['properties'][field]
                if visual.get(field) in constraint.get('enum', []):
                    constraint['enum'] = [visual[field]]

            def check_subject(value):
                validate_json_fields(value, leaf)
                plan = StoryPlan.from_dict({'title': '人物选角检查', 'subjects': [
                    {**value, 'name': people[identity]['name'], 'role': people[identity]['role']}], 'shots': []})
                validate_subject_casting_fields(plan)
                return value

            try:
                check_subject(row)
                continue
            except ValueError as error:
                if identity in repaired:
                    raise ProductionBindingRepairExhausted(
                        f'{identity}: casting correction scope already attempted') from error
                repaired.add(identity)
                diagnosis = str(error)
            self._raise_if_cancelled(options)
            patch_schema = {'type': 'object', 'properties': {'subject': leaf},
                            'required': ['subject'], 'additionalProperties': False}
            identity_id = people[identity].get('identity_id')
            related = [
                {'id': other['id'], 'appearance': other.get('visual_spec', {}).get('appearance', '')}
                for other in candidate['subjects']
                if identity_id and other['id'] != identity
                and people[other['id']].get('identity_id') == identity_id
            ]
            prompt = ('按schema返回当前人物的完整subject对象，未修改字段也要保留，补齐所有必填字段。'
                      '只改错误字段及与其冲突的描述，其余既有设定保持。'
                      '人物参考图用于身份绑定，不等于成片入镜；仅以声音出场也需完整选角与人物参考图，不输出空白图。'
                      '画风沿用global.art_style；同身份的其他年龄外貌仅参照稳定五官，不复制其年龄或服装。'
                      '原创人物补齐未定年龄与性别；真实或参考身份不猜未知信息。'
                      '人物ID、叙事身份和出场形态不改，不返回其他人物、道具、场景或片头。\n'
                      + compact({'global': {'character': people[identity],
                                            'art_style': result.get('art_style', {}),
                                            'related_identity_appearances': related},
                                 'local': {'subject': row, 'error': diagnosis}}))
            print(f'[planner] casting {identity}: local correction within shared request budget; other registry fields retained', flush=True)
            try:
                patch = self._request_production_stage(
                    stage=f'production_casting_{index + 1:03d}', prompt=prompt, schema=patch_schema,
                    options=options, max_tokens=1600,
                    validate=lambda data: {'subject': check_subject(data['subject'])}, stats=stats)
            except ProductionCompilerStageError as error:
                raise ProductionBindingRepairExhausted(
                    f'{identity}: local casting correction failed within shared request budget: {error}') from error
            candidate['subjects'][index] = patch['subject']
        return candidate

    def _compile_production_in_stages(
        self, request: str, screenplay: dict[str, Any], options: dict[str, Any],
        binding_budget: dict[str, Any],
    ) -> str:
        progress = planning_progress(options)
        if progress:
            # Screenplay modes share the same accepted production interface.
            progress.complete("screenplay", screenplay)
            progress.start("assets")
        schema = registry_schema(request, screenplay)
        registration_schema = inventory_schema(schema)
        stats: list[dict[str, Any]] = []
        repaired_casting: set[str] = set()

        def check_registry(result: dict[str, Any]) -> dict[str, Any]:
            validate_registry(result, screenplay, registration_schema)
            return result

        inventory = self._request_production_stage(
            stage="production_assets", prompt=registry_prompt(request, screenplay, include_boards=False,
                series_context=options.get("series_context")), schema=registration_schema,
            options=options, max_tokens=max(7000, len(screenplay["characters"]) * 650
                                          + len(screenplay.get("_scene_groups", [])) * 400 + 1200),
            validate=check_registry, stats=stats,
            prepare_result=lambda result: self._prepare_registry_subjects(
                result, screenplay, schema['properties']['subjects']['items'], options, stats, repaired_casting),
        )
        # The inventory already locks scene layouts, asset IDs and prop
        # appearances. Reference views only enrich the eventual draw requests.
        registry = expand_registry_scene_bindings(inventory, screenplay)
        with_boards = copy.deepcopy(inventory)
        board_tasks = [(kind, index) for kind in BOARD_FIELDS for index in range(len(inventory[kind]))]
        uses = scene_shot_uses(screenplay, registry['shot_scenes'])
        batch_size = max(1, int(options.get("canvas_compiler_shot_batch_size") or 4))
        batches = shot_batches(screenplay, registry, batch_size)
        chains = shot_batch_chains(screenplay, registry, batches)
        parallelism = max(1, int(options.get('canvas_enrichment_parallel_workers') or 4))
        workers = max(1, min(len(chains), parallelism))
        stopped = Event()
        progress_lock = Lock()
        first_failure: list[BaseException] = []
        committed = 0
        # Repairs are scoped by shot/field, but their accounting and report
        # sequence are shared across concurrently executing scene chains.
        binding_budget.setdefault('_lock', Lock())

        def check_cancelled() -> None:
            self._raise_if_cancelled(options)
            if stopped.is_set():
                raise RuntimeError('Another production planning task failed')

        chain_options = {**options, '_cancel_check': check_cancelled, '_planning_progress_step': 'shots'}
        board_options = {**options, '_cancel_check': check_cancelled, '_planning_progress_step': 'assets'}

        def prepare_board(kind: str, index: int) -> dict[str, Any]:
            asset = inventory[kind][index]
            patch = self._request_production_stage(
                stage=f'production_{kind[:-1]}_reference_{index + 1:03d}',
                prompt=reference_board_prompt(kind, asset, inventory['art_style'], request,
                    shot_uses=uses.get(asset['id'], []) if kind == 'scenes' else None,
                    english=screenplay.get('voiceover_language') == 'en'),
                schema=reference_board_schema(schema, kind), options=board_options, max_tokens=2200,
                validate=lambda value: value, stats=stats)
            return compile_reference_board(kind, patch)

        def finish_assets() -> dict[str, Any]:
            validate_registry(with_boards, screenplay, schema)
            finished_registry = expand_registry_scene_bindings(with_boards, screenplay)
            if progress:
                progress.complete("assets", finished_registry)
            return finished_registry

        def on_commit(index: int, ids: list[str]) -> None:
            nonlocal committed
            with progress_lock:
                committed += 1
                print(f"[planner] production batch {index}/{len(batches)} committed: {', '.join(ids)} "
                      f"(completed {committed}/{len(batches)})", flush=True)
                if progress:
                    progress.batch_complete(index, ids)

        def compile_chain(chain):
            started = time.monotonic()
            shots = [shot for _, batch in chain for shot in batch]
            wanted = {shot['id'] for shot in shots}
            local_screenplay = {**screenplay, 'shots': shots, '_scene_groups': [
                {**group, 'shot_ids': [identity for identity in group['shot_ids'] if identity in wanted]}
                for group in screenplay.get('_scene_groups', []) if wanted.intersection(group['shot_ids'])]}
            result = self._compile_production_chain(
                request, local_screenplay, registry, chain, chain_options,
                binding_budget, stats, on_commit)
            return chain[0][0], result, started, time.monotonic()

        def run_task(operation, *args):
            try:
                check_cancelled()
                return operation(*args)
            except BaseException as error:
                with progress_lock:
                    if not first_failure:
                        first_failure.append(error)
                    stopped.set()
                raise

        results = []
        if parallelism == 1:
            for kind, index in board_tasks:
                with_boards[kind][index].update(run_task(prepare_board, kind, index))
            final_registry = finish_assets()
            if progress:
                progress.start("shots", total=len(batches))
            results = [run_task(compile_chain, chain) for chain in chains]
        else:
            if progress:
                progress.start("shots", total=len(batches))
            pool = ThreadPoolExecutor(max_workers=parallelism, thread_name_prefix='production-plan')
            pending_boards = len(board_tasks)
            try:
                # Start scene chains immediately while reserving a lane for
                # reference boards. All tasks share the configured API limit.
                early_chains = min(len(chains), parallelism - 1)
                scene_futures = [pool.submit(run_task, compile_chain, chain) for chain in chains[:early_chains]]
                board_futures = {
                    pool.submit(run_task, prepare_board, kind, index): (kind, index)
                    for kind, index in board_tasks
                }
                scene_futures.extend(pool.submit(run_task, compile_chain, chain) for chain in chains[early_chains:])
                if not pending_boards:
                    final_registry = finish_assets()
                for future in as_completed([*scene_futures, *board_futures]):
                    value = future.result()
                    if future not in board_futures:
                        results.append(value)
                        continue
                    kind, index = board_futures[future]
                    with_boards[kind][index].update(value)
                    pending_boards -= 1
                    if not pending_boards:
                        final_registry = finish_assets()
            except BaseException:
                stopped.set()
                if first_failure:
                    raise first_failure[0]
                raise
            finally:
                pool.shutdown(wait=not stopped.is_set(), cancel_futures=True)

        # Completion order must not change shot order or let one scene chain
        # overwrite another's positions when both use the same physical scene.
        globals_ = {key: copy.deepcopy(value) for key, value in final_registry.items() if key != 'shot_scenes'}
        positions = {scene['id']: {} for scene in globals_['scenes']}
        patches = {}
        for _, result, _, _ in sorted(results, key=lambda entry: entry[0]):
            for scene in result['scenes']:
                labels = positions[scene['id']]
                for entry in scene['stations']:
                    if entry['id'] in labels and labels[entry['id']] != entry['description']:
                        raise ValueError('Concurrent production chains redefined an actor position')
                    labels[entry['id']] = entry['description']
            for shot in result['shots']:
                if shot['id'] in patches:
                    raise ValueError('Concurrent production chains returned a duplicate shot')
                patches[shot['id']] = shot
        for scene in globals_['scenes']:
            scene['stations'] = [{'id': identity, 'description': description}
                                 for identity, description in positions[scene['id']].items()]
        if set(patches) != {shot['id'] for shot in screenplay['shots']}:
            raise ValueError('Concurrent production chains omitted or added shots')
        if options.get("_run_dir"):
            write_json(Path(str(options["_run_dir"])) / "reports" / "production_compiler_summary.json",
                       {"mode": "staged", "shot_batch_size": batch_size, "stages": stats,
                        "shot_count": len(patches), "binding_repairs": binding_budget["used"],
                        "batch_scheduling": "scene_dependency_chains", "batch_workers": workers,
                        "shot_compilation_seconds": round(
                            max(entry[3] for entry in results) - min(entry[2] for entry in results), 3),
                        "batch_dependencies": [
                            {"stage": f"production_shots_{index:03d}",
                             "depends_on": [f"production_shots_{chain[offset - 1][0]:03d}"] if offset else [],
                             "shot_ids": [shot['id'] for shot in batch]}
                            for chain in chains for offset, (index, batch) in enumerate(chain)]})
        result = {**globals_, "shots": [patches[shot['id']] for shot in screenplay['shots']]}
        if progress:
            progress.publish("shots", result, message="分镜安排已生成，正在核对并发布策划")
        return compact(result)

    def _compile_production_chain(
        self, request: str, screenplay: dict[str, Any], registry: dict[str, Any],
        chain: list[tuple[int, list[dict[str, Any]]]], options: dict[str, Any],
        binding_budget: dict[str, Any], stats: list[dict[str, Any]],
        on_commit: Callable[[int, list[str]], None],
    ) -> dict[str, Any]:
        """Carry validated state only within one continuous authored scene."""
        globals_ = {key: value for key, value in registry.items() if key != "shot_scenes"}
        globals_ = copy.deepcopy(globals_)
        for scene in globals_["scenes"]:
            scene["stations"] = []
        by_shot = {row["shot_id"]: row["scene_id"] for row in registry["shot_scenes"]}
        patches: list[dict[str, Any]] = []
        context = options.get("planning_context") or {}
        scene_starts = {group["shot_ids"][0] for group in screenplay.get("_scene_groups", [])
                        if group.get("shot_ids")}
        for index, batch in chain:
            ids = [shot["id"] for shot in batch]
            prefix = prefix_screenplay(screenplay, len(patches) + len(batch))
            batch_registry = {**registry, "scenes": globals_["scenes"]}
            carried = carry_state(screenplay, patches)
            batch_schema = shot_batch_schema(request, screenplay, batch, batch_registry, carried)

            def check_batch(result: dict[str, Any]) -> dict[str, Any]:
                if [row["id"] for row in result["shots"]] != ids:
                    raise ValueError(f"This batch must return exactly these shots once in order: {ids!r}")
                validate_external_reference_fields({**globals_, "shots": result["shots"]})
                validate_authored_prop_scopes(batch, result['shots'], batch_registry)
                reference_warnings = validate_storyboard_derivation_bases(
                    result['shots'], carried, use_independent_frame=True)
                supplied = expand_actor_position_slots(screenplay, batch, batch_registry, carried, result["shots"])
                current = [{**row, "scene_id": by_shot[row["id"]]} for row in supplied]
                for row in current:
                    if row["id"] in scene_starts:
                        row["opening_frame"].pop("continue_previous_clip_tail", None)
                scenes, current = bind_actor_positions(
                    globals_["scenes"], carried, batch, current, scene_starts=scene_starts)
                payload = {**globals_, "scenes": scenes, "shots": [*patches, *current]}
                local_options = {**options, "_compiler_local_shot_ids": ids}
                checked = self._compile_with_local_binding_repair(
                    compact(payload), prefix, local_options, binding_budget, return_patch=True)
                accepted = parse_json_object(checked)
                validate_storyboard_derivation_bases(accepted['shots'][-len(batch):], carried)
                for warning in reference_warnings:
                    print(f"[planner] storyboard warning: {warning} 使用已规划的独立首帧。", flush=True)
                return {"shots": [{key: value for key, value in row.items() if key != "scene_id"}
                                  for row in accepted["shots"][-len(batch):]],
                        "scene_stations": {scene["id"]: scene["stations"] for scene in accepted["scenes"]}}

            def check_cached(result: dict[str, Any]) -> dict[str, Any]:
                if not isinstance(result, dict) or set(result) != {"shots", "scene_stations"}:
                    raise ValueError("Invalid compiled batch checkpoint")
                if [row["id"] for row in result["shots"]] != ids:
                    raise ValueError("Cached batch changed the authored shot order")
                validate_external_reference_fields({**globals_, "shots": result["shots"]})
                validate_storyboard_derivation_bases(result['shots'], carried)
                tables = result["scene_stations"]
                if not isinstance(tables, dict) or set(tables) != {scene["id"] for scene in globals_["scenes"]}:
                    raise ValueError("Cached batch changed the registered scenes")
                scenes = copy.deepcopy(globals_["scenes"])
                for scene in scenes:
                    entries = tables[scene["id"]]
                    if not isinstance(entries, list) or any(
                        not isinstance(entry, dict) or set(entry) != {"id", "description"}
                        or any(not isinstance(entry[key], str) or not entry[key].strip()
                               for key in ("id", "description"))
                        for entry in entries
                    ):
                        raise ValueError("Cached actor positions must be a list")
                    labels = {entry["id"]: entry["description"] for entry in entries}
                    if any(labels.get(entry["id"]) != entry["description"] for entry in scene["stations"]):
                        raise ValueError("Cached batch redefined an earlier actor position")
                    scene["stations"] = copy.deepcopy(entries)
                current = [{**row, "scene_id": by_shot[row["id"]]} for row in result["shots"]]
                validate_authored_prop_scopes(batch, current, batch_registry)
                # Check the full prefix locally. A valid resume does not ask
                # an LLM to repeat an already completed local repair.
                compiled = self._lock_screenplay_before_parse(
                    compact({**globals_, "scenes": scenes, "shots": [*patches, *current]}),
                    prefix, production_patch=True, require_visual_treatments=True,
                    require_opening_compositions=True,
                    require_bound_opening_roles=bool(options.get("_bound_opening_roles")))
                self._validate_production_reference_budgets(compiled, options)
                return result

            result = self._request_production_stage(
                stage=f"production_shots_{index:03d}",
                prompt=shot_batch_prompt(screenplay, batch, batch_registry, carried,
                                         reference_budget=context.get("storyboard_reference_image_budget"),
                                         video_budget=context.get("video_reference_image_budget")),
                schema=batch_schema, options=options, max_tokens=max(2400, len(batch) * 1100 + 400),
                validate=check_batch, validate_cached=check_cached, stats=stats,
                normalize_result=lambda batch_result: normalize_shot_batch_fields(
                    batch_result, batch_schema, screenplay_owns_tail=bool(screenplay.get('_require_camera_change'))),
            )
            for scene in globals_["scenes"]:
                scene["stations"] = copy.deepcopy(result["scene_stations"][scene["id"]])
            patches.extend({**row, "scene_id": by_shot[row["id"]]} for row in result["shots"])
            on_commit(index, ids)
        return {"scenes": globals_["scenes"], "shots": patches}
