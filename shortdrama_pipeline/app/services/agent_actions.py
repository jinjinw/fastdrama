"""Agent tool execution, workspace access, searches, and decision records."""
from __future__ import annotations

import contextlib
import json
import os
import re
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

from shortdrama_pipeline.agent.errors import english_error_summary
from shortdrama_pipeline.agent.reference_video import inspect_reference_video, load_reference_video
from shortdrama_pipeline.app.services.agent_production import AgentProductionService


class AgentActionService:
    def __init__(self, application: Any) -> None:
        self.application = application
        self.production = AgentProductionService(application)

    def _execute_agent_decision(self,
        decision: dict[str, Any],
        session_id: str,
        body: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        app = self.application
        raw_tool = str(decision.get("tool") or "")
        raw_args = decision.get("args") if isinstance(decision.get("args"), dict) else {}
        tool, args = raw_tool.strip(), dict(raw_args)
        if not tool:
            return {}
        body = {**body, **{key: args[key] for key in ("config", "force_regenerate", "force_audio") if key in args}}
        production_outcome = self.production.execute(tool, args, body, context)
        if production_outcome is not None:
            return production_outcome
        if tool == "get_status":
            run_id = app._agent_required_run_id(context)
            return {"content": app._agent_status_text(run_id), "action": {"tool": tool, "run_id": run_id}, "run_id": run_id}
        if tool == "cancel_job":
            run_id = app._agent_required_run_id(context)
            requested_job_id = str(args.get("job_id") or "").strip()
            jobs = app._job_summaries_for_run(run_id)
            if requested_job_id:
                matching = [job for job in jobs if str(job.get("job_id") or "") == requested_job_id]
                if not matching:
                    raise ValueError(f"job {requested_job_id} does not belong to current run {run_id}")
                target = matching[0]
            else:
                active = [
                    job
                    for job in jobs
                    if str(job.get("status") or "") in {"queued", "running", "cancelling"}
                ]
                if not active:
                    return {
                        "content": f"当前项目没有正在运行的后台任务。\nrun_id：{run_id}",
                        "action": {"tool": tool, "run_id": run_id},
                        "run_id": run_id,
                    }
                target = active[0]
                requested_job_id = str(target.get("job_id") or "")
            result = app._cancel_job(requested_job_id)
            job = result.get("job") if isinstance(result.get("job"), dict) else {}
            status = str(job.get("status") or target.get("status") or "cancelling")
            message = "停止请求已提交，后台会在当前调用退出后停止。"
            if status == "cancelled":
                message = "任务已经停止。"
            elif status in {"complete", "failed"}:
                message = f"任务已经结束，当前状态：{app._job_status_label(status)}。"
            return {
                "content": (
                    f"{message}\n"
                f"run_id：{run_id}\n"
                f"job_id：{requested_job_id}\n"
                f"状态：{app._job_status_label(status)}"
                ),
                "action": {
                    "tool": tool,
                    "run_id": run_id,
                    "job_id": requested_job_id,
                    "status": status,
                },
                "run_id": run_id,
                "job_id": requested_job_id,
            }
        if tool == "list_series":
            series = [{key: row[key] for key in ("series_id", "title", "episode_count", "asset_count")}
                      | {"latest_episode": row["episodes"][-1] if row["episodes"] else {}}
                      for row in app._list_series()]
            return {"content": json.dumps({"series": series}, ensure_ascii=False),
                    "action": {"tool": tool}, "series": series}
        if tool == "list_runs":
            runs = app._list_runs()
            names = [str(run.get("run_id") or "") for run in runs[:8]]
            content = "最近项目：" + ("、".join(names) if names else "暂无项目")
            return {"content": content, "action": {"tool": tool}, "runs": runs}
        if tool == "search_reference_images":
            return app._execute_reference_image_search_tool(args, session_id)
        if tool == "web_search":
            return app._execute_web_search_tool(args, body)
        if tool == "read_public_url":
            return app._execute_public_url_tool(args)
        if tool == "inspect_reference_video":
            return self._execute_reference_video_tool(args, session_id, body)
        if tool == "read_github_repository":
            return app._execute_github_repository_tool(args)
        if tool in {"read_file", "read_json", "write_json", "list_files", "glob_files", "search_text"}:
            return app._execute_workspace_tool(tool, args)
        if tool == "patch_plan":
            return app._execute_plan_edit_tool(tool, args, context)
        if tool in {"create_plan", "create_series_episode"}:
            if tool == "create_series_episode" and any(key in args for key in ("run_id", "resume_dialogue_screenplay", "story_mode")):
                raise ValueError("创建续集不接受旧 run_id、恢复策划或随机选故事参数；请使用该工具声明的参数")
            story_mode = "specified" if tool == "create_series_episode" else str(args.get("story_mode") or "").strip()
            if story_mode not in {"specified", "random"}:
                raise ValueError(f"{tool} requires story_mode=specified or story_mode=random")
            delivery_type = args.get("delivery_promise_type")
            if delivery_type not in {"planning_only", "generated_motion"}:
                raise ValueError(f"{tool} requires delivery_promise_type=planning_only or generated_motion")
            request, random_story = app._agent_planning_request(
                args.get("request"), body, story_mode
            )
            if not request:
                raise ValueError(f"{tool} requires request")
            payload = app._agent_runtime_body(body)
            original_request = app._append_agent_references_to_request(
                app._append_agent_documents_to_request(
                    app._agent_original_request(request, body), context
                ),
                context,
            )
            # `request` is the agent's context-resolved production brief.  It may
            # turn an anaphoric user message such as "就做这个片段" into the named
            # characters, event and requested adaptation style recovered from
            # conversation history.  Keep the raw user wording as provenance, but
            # never replace the resolved brief with that context-free fragment.
            planner_request = app._append_agent_references_to_request(
                app._append_agent_documents_to_request(request, context),
                context,
            )
            planner_request = str(planner_request or original_request).strip()
            original_request = str(original_request or planner_request).strip()
            reference_video_id = str(args.get("reference_video_id") or "").strip()
            if reference_video_id:
                report = load_reference_video(self._reference_video_directory(session_id), reference_video_id)
                width, height = report["size"]
                evidence = (
                    f"用户指定的视频参考《{report['title']}》，来源 {report['url']}，"
                    f"时长 {report['duration_seconds']:g} 秒，画面 {width}×{height}。"
                    f"以下为从画面和可用对白提炼的制作参考。\n"
                    f"{report['brief']}"
                )
                payload["reference_video_evidence"] = evidence
                planner_request = f"{planner_request}\n\n{evidence}"
            payload["request"] = planner_request
            payload["original_request"] = original_request
            payload["delivery_promise_type"] = delivery_type
            if args.get("target_aspect_ratio") is not None:
                payload["target_aspect_ratio"] = args["target_aspect_ratio"]
            if random_story:
                payload["_random_story"] = random_story
            if args.get("shot_count") is not None:
                payload["shot_count"] = max(1, min(80, int(args["shot_count"])))
            if "strict_shot_count" in args:
                payload["strict_shot_count"] = bool(args.get("strict_shot_count"))
            for key in ("shot_duration_min_seconds", "shot_duration_max_seconds"):
                if args.get(key) is not None:
                    payload[key] = float(args[key])
            target_duration = app._normalize_target_duration_seconds(
                args.get("target_duration_seconds"),
                source_request=original_request,
                require_source_evidence=True,
            )
            if target_duration is not None:
                payload["target_duration_seconds"] = target_duration
            arg_run_id = app._optional_run_id(args.get("run_id"))
            # The selected project is context, not permission to replace it.
            # Only an explicit tool argument may target existing planning.
            if tool == "create_series_episode":
                if args.get("start_planning") is False and args.get("delivery_promise_type") != "planning_only":
                    raise ValueError("仅创建空分集时 delivery_promise_type 应为 planning_only")
                series_id = self.production.resolve_series(args, context, register_source=True)
                # Keep a registration if job submission is retried within this
                # turn; a retry must not silently append a second episode.
                created = context.setdefault("_created_series_episodes", {})
                if series_id not in created:
                    created[series_id] = app._create_series_episode(series_id, {
                        "title": str(args.get("title") or "").strip(), "brief": planner_request,
                        "asset_versions": args.get("asset_versions"),
                    }, include_series=False)["run_id"]
                payload["run_id"] = created[series_id]
                if args.get("start_planning") is False:
                    episode = app._series_public_episode(payload["run_id"])
                    return {"content": f"已创建《{episode['series_title']}》第 {episode['episode_number']} 集草稿，未开始策划或生成。",
                            "action": {"tool": tool, "run_id": payload["run_id"], "series_id": series_id},
                            "run_id": payload["run_id"]}
            else:
                episode_draft = app._series_draft_target(str(context.get("run_id") or ""))
                payload["run_id"] = episode_draft or arg_run_id or app.make_run_id(original_request)
            if bool(args.get("resume_dialogue_screenplay", False)):
                if not (app._run_dir(payload["run_id"]) / "artifacts/dialogue_screenplay.json").is_file():
                    raise ValueError("当前项目没有已完成的台词剧本，不能从剧本续跑；请先完成策划。")
                payload["resume_dialogue_screenplay"] = True
                payload["resume_pre_review_draft"] = False
            result = app._start_plan_job(payload)
            if random_story:
                result["random_story"] = random_story
            title = "我已经开始生成策划。"
            if tool == "create_series_episode":
                episode = app._series_public_episode(payload["run_id"])
                title = f"已为《{episode['series_title']}》创建第 {episode['episode_number']} 集，开始生成策划。"
            return app._agent_job_outcome(
                tool,
                result,
                app._agent_job_message(
                    title,
                    result,
                    "完成后中间画布会出现可编辑的梗概、主体、场景和分镜。",
                ),
            )
        stage = app.stage_for_tool(tool, args)
        if stage and tool != "compose_final_video":
            run_id = app._agent_required_run_id(context)
            payload = app._agent_runtime_body(body)
            payload["stage"] = stage
            if "force_regenerate" in args:
                body["force_regenerate"] = bool(args.get("force_regenerate"))
            payload["force_regenerate"] = bool(body.get("force_regenerate", False))
            if "sample_only" in args:
                payload["sample_only"] = bool(args.get("sample_only", False))
            if args.get("sample_count"):
                payload["sample_count"] = int(args.get("sample_count") or 1)
            result = app._start_stage_job(run_id, payload)
            sample_prefix = "抽样" if payload.get("sample_only") else ""
            return app._agent_job_outcome(
                tool,
                result,
                app._agent_job_message(
                    f"我已经开始{sample_prefix}生成{app.stage_label(stage)}。",
                    result,
                    app._stage_next_step(stage),
                ),
            )
        if tool == "compose_final_video":
            run_id = app._agent_required_run_id(context)
            payload = app._agent_runtime_body(body)
            if "include_bgm" in args:
                payload["include_bgm"] = bool(args.get("include_bgm"))
            if "regenerate_delivery_assets" in args:
                payload["regenerate_delivery_assets"] = bool(
                    args.get("regenerate_delivery_assets")
                )
            result = app._start_final_job(run_id, payload)
            result["stage"] = "final"
            return app._agent_job_outcome(
                tool,
                result,
                app._agent_job_message(
                    "我已经开始重新拼接最终视频。",
                    result,
                    "完成后最终视频会出现在视频页和生成进度区域。",
                ),
            )
        if tool == "generate_full":
            run_id = app._agent_required_run_id(context)
            payload = app._agent_runtime_body(body)
            payload["force_regenerate"] = bool(body.get("force_regenerate", False))
            result = app._start_generate_job(run_id, payload)
            return app._agent_job_outcome(
                tool,
                result,
                app._agent_job_message(
                    "我已经开始跑完整生成流程。",
                    result,
                    "页面会按阶段更新素材、分镜、片段视频和最终视频。",
                ),
            )
        asset_kind = app.asset_kind_for_tool(tool)
        if asset_kind:
            run_id = app._agent_required_run_id(context)
            payload = app._agent_runtime_body(body)
            intent = str(args.get("edit_intent") or ("repair" if asset_kind == "storyboard" else "user_edit"))
            if intent not in {"repair", "user_edit", "restore_original"}:
                raise ValueError("Unknown image edit intent")
            explicit_user_edit = intent == "user_edit" and not body.get("_agent_auto_chain_internal")
            restore_original = intent == "restore_original" and not body.get("_agent_auto_chain_internal")
            payload.update(
                {
                    "kind": asset_kind,
                    "id": str(args.get("id") or ""),
                    "instruction": str(args.get("instruction") or ""),
                    "use_current_as_reference": bool(args.get("use_current_as_reference", True)),
                    "instruction_origin": "user" if explicit_user_edit else "automatic_repair",
                    "discard_previous_user_instruction": restore_original,
                }
            )
            if explicit_user_edit and asset_kind == "storyboard":
                user_instruction = str(body.get("message") or "").strip()
                if not user_instruction:
                    raise ValueError("Explicit storyboard edit requires the actual user message")
                payload["user_instruction"] = user_instruction
            result = app._start_asset_job(run_id, payload)
            return app._agent_job_outcome(
                tool,
                result,
                app._agent_job_message(
                    f"我已经开始重生成这个素材：{payload['kind']}:{payload['id']}。",
                    result,
                    "完成后素材详情会自动刷新，你可以对比新图和当前提示词。",
                ),
            )
        if tool in {"rebuild_clip", "preview_shot"}:
            run_id = app._agent_required_run_id(context)
            payload = app._agent_runtime_body(body)
            payload["id"] = str(args.get("id") or "")
            payload["force_audio"] = bool(body.get("force_audio", True))
            payload["preview"] = tool == "preview_shot"
            result = app._start_clip_job(run_id, payload)
            return app._agent_job_outcome(
                tool,
                result,
                app._agent_job_message(
                    f"我已经开始试做这个镜头：{payload['id']}。" if payload["preview"]
                    else f"我已经开始重建这个分镜的视频片段：{payload['id']}。",
                    result,
                    "完成后可以在视频页查看该片段。",
                ),
            )
        raise ValueError(f"unknown agent tool: {tool}")

    def _execute_web_search_tool(self, args: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("web_search query is required")
        config = app._config_from_body(body)
        agent_config = config.get("agent") if isinstance(config.get("agent"), dict) else {}
        endpoint = str(
            agent_config.get("web_search_endpoint")
            or os.environ.get("SHORTDRAMA_WEB_SEARCH_ENDPOINT")
            or ""
        ).strip()
        if not endpoint:
            raise RuntimeError("web_search requires agent.web_search_endpoint")
        model = str(
            agent_config.get("web_search_model")
            or os.environ.get("SHORTDRAMA_WEB_SEARCH_MODEL")
            or agent_config.get("model")
            or ""
        ).strip()
        api_key_env = str(
            agent_config.get("web_search_api_key_env")
            or agent_config.get("api_key_env")
            or "SHORTDRAMA_PROVIDER_API_KEY"
        ).strip()
        api_key = str(body.get("api_key") or os.environ.get(api_key_env) or "").strip()
        if not api_key:
            raise RuntimeError(f"web_search requires {api_key_env}")
        payload = {
            "model": model,
            "input": (
                "Search the live web for the following query. Return a concise factual synthesis, "
            "include dates when relevant, and preserve source citations.\n\nQuery: " + query
            ),
            "tools": [{"type": "web_search_preview"}],
            "max_output_tokens": 1600,
        }
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"web search HTTP {exc.code}: {detail}") from exc
        text, sources = app._web_search_response_content(result)
        if not text:
            raise RuntimeError("web search returned no readable answer")
        source_lines = [
            f"- {item.get('title') or item['url']}: {item['url']}"
            for item in sources
        ]
        content = text
        if source_lines:
            content += "\n\nSources:\n" + "\n".join(source_lines)
        return {
            "content": content,
            "action": {"tool": "web_search", "query": query},
            "query": query,
            "sources": sources,
        }

    def _reference_video_directory(self, session_id: str) -> Path:
        app = self.application
        return app.AGENT_STATE_DIR / app._safe_filename(session_id) / "reference_videos"

    def _execute_reference_video_tool(
        self, args: dict[str, Any], session_id: str, body: dict[str, Any],
    ) -> dict[str, Any]:
        url = str(args.get("url") or "").strip()
        if not url:
            raise ValueError("inspect_reference_video requires a public video URL.")
        report = inspect_reference_video(
            url, directory=self._reference_video_directory(session_id),
            config=self.application._config_from_body(body),
            language=str(body.get("reply_language") or "zh"),
        )
        return {
            "content": json.dumps(report, ensure_ascii=False),
            "action": {"tool": "inspect_reference_video", "reference_video_id": report["reference_video_id"]},
            "reference_video_id": report["reference_video_id"],
            "sources": [{"title": report["title"], "url": report["url"]}],
        }

    def _execute_public_url_tool(self, args: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        url = str(args.get("url") or "").strip()
        if not url:
            raise ValueError("read_public_url requires url")
        result = app.read_public_url(
            url,
            max_chars=app._bounded_int(
                args.get("max_chars"), default=30000, min_value=1000, max_value=100000
            ),
        )
        source_url = str(result["url"])
        content = (
            f"Source: {source_url}\n"
        f"Content-Type: {result['content_type']}\n"
        f"Truncated: {'yes' if result['truncated'] else 'no'}\n\n"
        f"{result['content']}"
        )
        return {
            "content": content,
            "action": {"tool": "read_public_url", "url": source_url},
            "url": source_url,
            "content_type": result["content_type"],
            "truncated": bool(result["truncated"]),
            "sources": [{"title": source_url, "url": source_url}],
        }

    def _execute_github_repository_tool(self, args: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        repository = str(args.get("repository") or "").strip()
        if not repository:
            raise ValueError("read_github_repository requires repository")
        raw_paths = args.get("paths")
        paths = (
            [str(path or "").strip() for path in raw_paths if str(path or "").strip()]
            if isinstance(raw_paths, list)
            else None
        )
        result = app.read_github_repository(
            repository,
            paths=paths,
            max_files=app._bounded_int(
                args.get("max_files"), default=12, min_value=1, max_value=20
            ),
            max_chars=app._bounded_int(
                args.get("max_chars"), default=60000, min_value=2000, max_value=120000
            ),
        )
        files = result.get("files") if isinstance(result.get("files"), list) else []
        file_paths = [str(item.get("path") or "") for item in files if isinstance(item, dict)]
        return {
            "content": str(result["content"]),
            "action": {
                "tool": "read_github_repository",
                "repository": result["repository"],
                "files": file_paths,
            },
            "repository": result["repository"],
            "repository_url": result["repository_url"],
            "default_branch": result["default_branch"],
            "files": files,
            "truncated": bool(result["truncated"]),
            "sources": [
                {"title": result["repository"], "url": result["repository_url"]},
                *[
                    {"title": item["path"], "url": item["url"]}
                    for item in files
                    if isinstance(item, dict) and item.get("path") and item.get("url")
                ],
            ],
        }

    def _execute_reference_image_search_tool(self,
        args: dict[str, Any],
        session_id: str,
    ) -> dict[str, Any]:
        """Download reviewable web image candidates without approving them."""
        app = self.application
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("search_reference_images query is required")
        purpose = app._reference_purpose(args.get("purpose"))
        target_name = str(args.get("target_name") or "").strip()[:120]
        limit = max(1, min(8, int(args.get("limit") or 6)))
        params = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": "6",
            "gsrlimit": str(min(20, limit * 3)),
            "prop": "imageinfo",
            "iiprop": "url|mime|size|extmetadata",
            "iiurlwidth": "960",
            "origin": "*",
        }
        api_url = "https://commons.wikimedia.org/w/api.php?" + urlencode(params)
        request = urllib.request.Request(
            api_url,
            headers={"User-Agent": "ShortDramaStudio/0.1 reference-review"},
        )
        pages: list[dict[str, Any]] = []
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read(4 * 1024 * 1024).decode("utf-8"))
            pages = payload.get("query", {}).get("pages", []) if isinstance(payload, dict) else []
        except (OSError, ValueError, urllib.error.URLError):
            # Shared HPC egress addresses are occasionally rate-limited by
            # Commons. Openverse provides a separate public search index and a
            # controlled thumbnail proxy, so it is a safe automatic fallback.
            pages = []
        commons_pages = list(pages)
        try:
            openverse_url = "https://api.openverse.org/v1/images/?" + urlencode(
                {"q": query, "page_size": str(min(20, limit * 3)), "mature": "false"}
            )
            openverse_request = urllib.request.Request(
                openverse_url,
                headers={"User-Agent": "ShortDramaStudio/0.1 reference-review"},
            )
            with urllib.request.urlopen(openverse_request, timeout=30) as response:
                openverse = json.loads(response.read(4 * 1024 * 1024).decode("utf-8"))
            pages = [
                *commons_pages,
                *[
                    {
                        "title": item.get("title") or "候选参考图",
                        "imageinfo": [{
                            "thumburl": item.get("thumbnail"),
                            "mime": "image/jpeg",
                            "descriptionurl": item.get("foreign_landing_url") or item.get("detail_url"),
                            "extmetadata": {
                                "LicenseShortName": {"value": item.get("license") or ""},
                                "Artist": {"value": item.get("creator") or ""},
                            },
                        }],
                        "download_host": "api.openverse.org",
                    }
                    for item in (openverse.get("results") or [])
                    if isinstance(item, dict)
                ],
            ]
        except (OSError, ValueError, urllib.error.URLError) as exc:
            pages = commons_pages
            if not pages:
                raise RuntimeError(f"reference image search failed: {exc}") from exc
        output_dir = app.ensure_dir(
            app.AGENT_STATE_DIR / (app._clean_agent_session_id(session_id) or "unknown") / "web_candidates"
        )
        candidates: list[dict[str, Any]] = []
        for page in pages:
            if len(candidates) >= limit or not isinstance(page, dict):
                break
            infos = page.get("imageinfo") if isinstance(page.get("imageinfo"), list) else []
            info = infos[0] if infos and isinstance(infos[0], dict) else {}
            mime_type = str(info.get("mime") or "").lower()
            if mime_type not in app.AGENT_REFERENCE_IMAGE_MIMES:
                continue
            remote_url = str(info.get("thumburl") or info.get("url") or "").strip()
            parsed = urlparse(remote_url)
            allowed_hosts = (
                {str(page["download_host"])} if page.get("download_host")
                else {"upload.wikimedia.org", "thumb.wikimedia.org"}
            )
            if parsed.scheme != "https" or parsed.hostname not in allowed_hosts:
                continue
            suffix = app.AGENT_REFERENCE_IMAGE_MIMES[mime_type]
            candidate_id = uuid.uuid4().hex[:12]
            path = output_dir / f"{candidate_id}{suffix}"
            download = urllib.request.Request(
                remote_url,
                headers={"User-Agent": "ShortDramaStudio/0.1 reference-review"},
            )
            try:
                with urllib.request.urlopen(download, timeout=30) as response:
                    content = response.read(12 * 1024 * 1024 + 1)
                if len(content) > 12 * 1024 * 1024:
                    continue
                path.write_bytes(content)
                from PIL import Image

                with Image.open(path) as image:
                    image.verify()
            except Exception:
                path.unlink(missing_ok=True)
                continue
            metadata = info.get("extmetadata") if isinstance(info.get("extmetadata"), dict) else {}
            relative_path = str(path.relative_to(app.ROOT))
            source_url = str(info.get("descriptionurl") or "").strip()
            if urlparse(source_url).scheme not in {"http", "https"}:
                source_url = ""
            candidates.append(
                {
                    "id": candidate_id,
                    "kind": "reference_image",
                    "media_type": "image",
                    "name": str(page.get("title") or f"候选图 {len(candidates) + 1}").removeprefix("File:"),
                    "path": relative_path,
                    "url": f"/media/{relative_path}",
                    "source": "web_search",
                    "source_url": source_url,
                    "license": str((metadata.get("LicenseShortName") or {}).get("value") or "").strip(),
                    "artist": re.sub(r"<[^>]+>", "", str((metadata.get("Artist") or {}).get("value") or ""))[:160],
                    "reference_usage": purpose,
                    "reference_target": target_name,
                    "approved": False,
                }
            )
        if not candidates:
            raise RuntimeError("没有找到可下载并预览的参考图片，请换一组更具体的英文视觉关键词")
        return {
            "content": f"我找到了 {len(candidates)} 张候选参考图，已下载到本会话。请先在卡片上确认“采用”，未经确认不会用于生成。",
            "action": {"tool": "search_reference_images", "query": query, "count": len(candidates)},
            "query": query,
            "reference_candidates": candidates,
        }

    def _web_search_response_content(self, result: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
        texts: list[str] = []
        sources: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        for output in result.get("output") or []:
            if not isinstance(output, dict) or output.get("type") != "message":
                continue
            for part in output.get("content") or []:
                if not isinstance(part, dict):
                    continue
                value = str(part.get("text") or "").strip()
                if value:
                    texts.append(value)
                for annotation in part.get("annotations") or []:
                    if not isinstance(annotation, dict):
                        continue
                    citation = annotation.get("url_citation") if isinstance(annotation.get("url_citation"), dict) else annotation
                    url = str(citation.get("url") or "").strip()
                    if not url or url in seen_urls:
                        continue
                    seen_urls.add(url)
                    sources.append({"url": url, "title": str(citation.get("title") or "").strip()})
        return "\n\n".join(texts), sources

    def _execute_workspace_tool(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        if tool == "read_file":
            path = app._workspace_path(args.get("path"))
            if not path.exists() or not path.is_file():
                raise FileNotFoundError(f"file not found: {app._workspace_rel(path)}")
            max_chars = app._bounded_int(args.get("max_chars"), default=20_000, min_value=1_000, max_value=100_000)
            if path.suffix.lower() in app.SUPPORTED_DOCUMENT_EXTENSIONS:
                text = app.extract_document_text(path, max_chars=max_chars)["text"]
                text = app._redact_secret_text(text)
            else:
                text = app._read_text_file(path, max_chars=max_chars)
            return {
                "content": text,
                "action": {"tool": tool, "path": app._workspace_rel(path)},
                "path": app._workspace_rel(path),
            }
        if tool == "read_json":
            path = app._workspace_path(args.get("path"))
            if not path.exists() or not path.is_file():
                raise FileNotFoundError(f"file not found: {app._workspace_rel(path)}")
            max_chars = app._bounded_int(args.get("max_chars"), default=20_000, min_value=1_000, max_value=100_000)
            payload = app.read_json(path)
            text = app._bounded_text(json.dumps(payload, ensure_ascii=False, indent=2), max_chars=max_chars)
            return {
                "content": app._redact_secret_text(text),
                "action": {"tool": tool, "path": app._workspace_rel(path)},
                "path": app._workspace_rel(path),
            }
        if tool == "write_json":
            path = app._workspace_path(args.get("path"))
            if path.suffix.lower() != ".json":
                raise ValueError("write_json path must end with .json")
            overwrite = bool(args.get("overwrite", True))
            if path.exists() and not overwrite:
                raise FileExistsError(f"file already exists: {app._workspace_rel(path)}")
            data = args.get("data")
            if not isinstance(data, (dict, list)):
                raise ValueError("write_json data must be a JSON object or array")
            app.write_json(path, data)
            return {
                "content": f"Wrote JSON {app._workspace_rel(path)}",
                "action": {"tool": tool, "path": app._workspace_rel(path)},
                "path": app._workspace_rel(path),
            }
        if tool == "list_files":
            path = app._workspace_path(args.get("path") or ".")
            if not path.exists():
                raise FileNotFoundError(f"path not found: {app._workspace_rel(path)}")
            if not path.is_dir():
                raise NotADirectoryError(f"path is not a directory: {app._workspace_rel(path)}")
            max_entries = app._bounded_int(args.get("max_entries"), default=200, min_value=1, max_value=1000)
            rows = []
            for child in sorted(path.iterdir())[:max_entries]:
                rows.append(
                    {
                        "path": app._workspace_rel(child),
                        "type": "directory" if child.is_dir() else "file",
                        "size": child.stat().st_size if child.is_file() else None,
                    }
                )
            return {
                "content": json.dumps(rows, ensure_ascii=False, indent=2),
                "action": {"tool": tool, "path": app._workspace_rel(path)},
                "path": app._workspace_rel(path),
                "entries": rows,
            }
        if tool == "glob_files":
            pattern = app._workspace_glob_pattern(args.get("pattern"))
            max_results = app._bounded_int(args.get("max_results"), default=200, min_value=1, max_value=1000)
            matches = []
            for path in sorted(app.ROOT.glob(pattern)):
                resolved = path.resolve()
                if not app._is_inside_workspace(resolved):
                    continue
                matches.append(app._workspace_rel(resolved))
                if len(matches) >= max_results:
                    break
            return {
                "content": "\n".join(matches) or "No matches",
                "action": {"tool": tool, "pattern": pattern},
                "matches": matches,
            }
        if tool == "search_text":
            query = str(args.get("query") or "").strip()
            if not query:
                raise ValueError("search_text query is required")
            base = app._workspace_path(args.get("path") or ".")
            max_results = app._bounded_int(args.get("max_results"), default=100, min_value=1, max_value=500)
            rows = app._search_workspace_text(base, query, max_results=max_results)
            return {
                "content": "\n".join(rows) or "No matches",
                "action": {"tool": tool, "path": app._workspace_rel(base), "query": query},
                "matches": rows,
            }
        raise ValueError(f"unknown workspace tool: {tool}")

    def _execute_plan_edit_tool(self, tool: str, args: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._agent_required_run_id(context)
        operations = args.get("operations")
        if not isinstance(operations, list) or not operations:
            raise ValueError(f"{tool} requires non-empty operations")
        result = app._patch_plan(run_id, operations)
        return {
            "content": f"已修改并校验 plan.json，共应用 {len(operations)} 个 patch。",
            "action": {"tool": tool, "run_id": run_id, "operation_count": len(operations)},
            "run_id": run_id,
            "run": result.get("run"),
        }

    def _execute_agent_decision_with_context_update(self,
        decision: dict[str, Any],
        session_id: str,
        body: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        app = self.application
        raw_tool = str(decision.get("tool") or "")
        raw_args = decision.get("args") if isinstance(decision.get("args"), dict) else {}
        args = dict(raw_args)
        argument_run_id = app._existing_run_id(args.get("run_id")) if raw_tool != "create_series_episode" else ""
        if raw_tool != "create_series_episode" and args.get("run_id") and not argument_run_id:
            raise ValueError("指定的项目不存在；未修改当前选中的项目")
        if argument_run_id:
            context["run_id"] = argument_run_id
            context["has_plan"] = bool((app._run_dir(argument_run_id) / "plan.json").exists())
            context["run_summary"] = app._agent_run_summary(argument_run_id)
            context["series_episode"] = app._series_public_episode(argument_run_id)
        outcome = app._execute_agent_decision(decision, session_id, body, context)
        if "config" in args:
            body["config"] = args["config"]
            context["config"] = args["config"]
        run_id = str(outcome.get("run_id") or "").strip()
        if run_id:
            app._record_agent_decision_log(run_id, decision, outcome, context, body)
            context["run_id"] = run_id
            context["has_plan"] = bool((app._run_dir(run_id) / "plan.json").exists())
            context["run_summary"] = app._agent_run_summary(run_id)
            context["series_episode"] = app._series_public_episode(run_id)
        return outcome

    def _record_agent_decision_log(self,
        run_id: str,
        decision: dict[str, Any],
        outcome: dict[str, Any],
        context: dict[str, Any],
        body: dict[str, Any],
    ) -> None:
        app = self.application
        action = outcome.get("action") if isinstance(outcome.get("action"), dict) else {}
        selected_tool = str(action.get("tool") or decision.get("tool") or "").strip()
        if not selected_tool or selected_tool in {"get_status", "list_runs", "list_series"}:
            return
        run_dir = app._run_dir(run_id)
        options = app._agent_decision_options(selected_tool, context)
        args = decision.get("args") if isinstance(decision.get("args"), dict) else {}
        metadata = {
            "agent_mode": "auto_chain" if body.get("_agent_auto_chain_internal") else "interactive",
            "tool_args": app._redact_trace_value(args),
            "stage": action.get("stage") or outcome.get("stage") or "",
            "sample_only": bool(args.get("sample_only", False)),
            "include_bgm": (
                bool(args.get("include_bgm"))
                if selected_tool == "compose_final_video" and "include_bgm" in args
                else None
            ),
        }
        category = "agent_tool_selection"
        if selected_tool == "compose_final_video":
            category = "composition_policy"
            if "include_bgm" not in args:
                choice = "compose_final_video_follow_config"
                reason = "Default policy follows the active config, including configured BGM."
            elif args.get("include_bgm"):
                choice = "compose_final_video_with_optional_bgm_variant"
                reason = "Agent explicitly requested BGM; final_video should point to the BGM version when mixing succeeds."
            else:
                choice = "compose_final_video_no_bgm_default"
                reason = "Agent explicitly requested no BGM."
        else:
            choice = selected_tool
            reason = str(decision.get("content") or outcome.get("content") or "Agent selected a registered tool based on current artifacts.").strip()
        with contextlib.suppress(Exception):
            app.append_decision_log(
                run_dir,
                category=category,
                subject=str(body.get("message") or ""),
                choice=choice,
                reason=reason,
                options_considered=options,
                confidence=0.72 if body.get("_agent_auto_chain_internal") else 0.78,
                user_visible=not bool(body.get("_agent_auto_chain_internal")),
                source="agent_auto_chain" if body.get("_agent_auto_chain_internal") else "agent",
                metadata={key: value for key, value in metadata.items() if value is not None},
            )

    def _agent_decision_options(self, selected_tool: str, context: dict[str, Any]) -> list[dict[str, Any]]:
        options: list[dict[str, Any]] = [{"tool": selected_tool, "selected": True}]
        run_summary = context.get("run_summary") if isinstance(context.get("run_summary"), dict) else {}
        planning = run_summary.get("planning") if isinstance(run_summary.get("planning"), dict) else {}
        for source, step in (
            ("planning_state.next", planning.get("next") if isinstance(planning.get("next"), dict) else {}),
            ("artifact_checklist.next", run_summary.get("next") if isinstance(run_summary.get("next"), dict) else {}),
        ):
            tool = str(step.get("tool") or "").strip() if isinstance(step, dict) else ""
            if tool:
                options.append({"tool": tool, "source": source, "reason": str(step.get("reason") or ""), "selected": tool == selected_tool})
        sample_gate = run_summary.get("sample_gate") if isinstance(run_summary.get("sample_gate"), dict) else {}
        for item in sample_gate.get("recommendations", []) if isinstance(sample_gate.get("recommendations"), list) else []:
            if not isinstance(item, dict):
                continue
            tool = str(item.get("tool") or "").strip()
            if tool:
                options.append(
                    {
                        "tool": tool,
                        "source": "sample_gate",
                        "sample_only": True,
                        "sample_count": int(item.get("sample_count") or 1),
                        "reason": str(item.get("reason") or ""),
                        "selected": tool == selected_tool,
                    }
                )
        deduped: list[dict[str, Any]] = []
        seen: set[tuple[str, str, bool]] = set()
        for option in options:
            key = (str(option.get("tool") or ""), str(option.get("source") or ""), bool(option.get("sample_only")))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(option)
        return deduped[:8]

    def _agent_provider(self, config: dict[str, Any]) -> str:
        agent = config.get("agent") if isinstance(config.get("agent"), dict) else {}
        return str(agent.get("provider") or "openai-tools").strip()

    def _is_standard_agent_provider(self, provider: str) -> bool:
        return provider.strip().lower() in {
            "standard",
            "standard-tools",
            "standard_tools",
            "openai-tools",
            "openai_tools",
            "function-calling",
            "function_calling",
            "tools",
        }

    def _standard_agent_error_result(self, error_text: str, *, config: dict[str, Any], language: str = "zh") -> dict[str, Any]:
        app = self.application
        agent_config = config.get("agent") if isinstance(config.get("agent"), dict) else {}
        envelope = app.error_envelope(error_text, where="agent.standard_tools")
        app.append_error_log(envelope, log_dir=agent_config.get("harness_log_dir") or "outputs/agent_logs")
        return {
            "content": app.public_error_message(envelope, language=language),
            "actions": [],
            "tool_results": [],
            "turn_id": "",
            "finish_reason": "llm_error",
            "status": "failed",
            "agent_mode": "standard_tools",
            "harness": {
                "turn_id": "",
                "status": "failed",
                "finish_reason": "llm_error",
                "transitions": [
                    {
                        "from": "llm_request",
                        "to": "finalizing_answer",
                        "reason": "standard_agent_exception",
                    }
                ],
                "tool_results": [],
                "tool_rounds": [],
                "errors": [envelope],
            },
        }

    def _public_error_detail(self, envelope: dict[str, Any]) -> dict[str, Any]:
        detail = {key: value for key, value in envelope.items() if key != "debug"}
        if detail.get("code"):
            detail["message_en"] = english_error_summary(detail)
        return detail

    def _public_harness_detail(self, harness: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        public = json.loads(json.dumps(harness, ensure_ascii=False, default=str))
        for error in public.get("errors", []) if isinstance(public.get("errors"), list) else []:
            if isinstance(error, dict):
                error.pop("debug", None)
        for record in public.get("tool_results", []) if isinstance(public.get("tool_results"), list) else []:
            app._strip_tool_record_debug(record)
        for round_item in public.get("tool_rounds", []) if isinstance(public.get("tool_rounds"), list) else []:
            for result in round_item.get("tool_results", []) if isinstance(round_item, dict) and isinstance(round_item.get("tool_results"), list) else []:
                app._strip_tool_record_debug(result)
        return public

    def _public_tool_results(self, results: Any) -> list[dict[str, Any]]:
        app = self.application
        if not isinstance(results, list):
            return []
        public = json.loads(json.dumps(results, ensure_ascii=False, default=str))
        for record in public:
            app._strip_tool_record_debug(record)
        return public

    def _strip_tool_record_debug(self, record: dict[str, Any]) -> None:
        app = self.application
        if not isinstance(record, dict):
            return
        metadata = record.get("metadata")
        if isinstance(metadata, dict) and isinstance(metadata.get("error"), dict):
            metadata["error"] = app._public_error_detail(metadata["error"])

    def _first_action_tool(self, actions: Any) -> str:
        if not isinstance(actions, list) or not actions:
            return ""
        first = actions[0]
        return str(first.get("tool") or "") if isinstance(first, dict) else ""

    def _agent_job_message(self, title: str, result: dict[str, Any], next_step: str = "") -> str:
        app = self.application
        details = [
            title.strip(),
            f"run_id：{result.get('run_id', '')}",
            f"job_id：{result.get('job_id', '')}",
        ]
        random_story = result.get("random_story") if isinstance(result.get("random_story"), dict) else {}
        if random_story:
            details.append("本次随机方式：LLM 自主选择题材、主角、场景、冲突和风格")
            if random_story.get("seed"):
                details.append(f"随机 seed：{random_story.get('seed')}")
        if result.get("stage"):
            details.append(f"阶段：{app.stage_label(str(result.get('stage') or ''))}")
        if next_step:
            details.append(next_step.strip())
        return "\n".join(part for part in details if part)

    def _stage_next_step(self, stage: str) -> str:
        return {
            "subjects": "完成后可以继续生成道具图。",
            "props": "完成后可以继续生成场景图。",
            "scenes": "完成后可以继续生成分镜图。",
            "storyboards": "完成后可以检查素材页里的分镜图，再继续生成片段视频。",
            "clips": "完成后可以在视频页查看片段，再继续做最终拼接。",
            "final": "完成后最终视频会出现在视频页。",
        }.get(stage, "页面会在任务完成后自动刷新。")

    def _agent_job_outcome(self, tool: str, result: dict[str, Any], content: str) -> dict[str, Any]:
        action = {
            "tool": tool,
            "run_id": result.get("run_id", ""),
            "job_id": result.get("job_id", ""),
        }
        if result.get("stage"):
            action["stage"] = result["stage"]
        if isinstance(result.get("random_story"), dict):
            action["random_story"] = result["random_story"]
        outcome = {
            "content": content,
            "action": action,
            "run_id": result.get("run_id", ""),
            "job_id": result.get("job_id", ""),
            "stage": result.get("stage", ""),
        }
        if isinstance(result.get("random_story"), dict):
            outcome["random_story"] = result["random_story"]
        return outcome
