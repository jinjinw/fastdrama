"""Opening-frame requirements shared by review and automatic image repair.

Fact IDs address declared fields, not words inferred from a story. A proposed
repair is not another source of requirements.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .asset_policy import SCENE_LAYOUT_AUTHORITY


STORYBOARD_REFERENCE_AUTHORITY = (
    "首帧定归属、位置和动作起态，人物和道具参考图不覆盖策划外观锚点，只有原剧情明确变化可覆盖；"
    "对应专属图优先于其它图中同一资产。角色图锁身份与未变服装。"
    + SCENE_LAYOUT_AUTHORITY + "不照搬参考姿态、开合或穿戴状态；"
    "角色图中的登记道具仍是同一件，归属转移须清除旧穿戴或旧位置，不在两处各留一件。"
)

SHOT_TEXT_VISIBILITY_GUIDANCE = (
    "参考资产文字固定其内容，不表示每个首帧都要读清。"
    "只有首帧起态或用户明确要求展示、读取时才要求清晰可读；后续读取不前置，资产的全剧用途不等于首帧要求。"
    "远景、侧向或遮挡造成看不清不算错字，不猜读数；实际清楚可读且与登记内容矛盾的文字仍须指出。"
)

PHYSICAL_ENTITY_COUNT_GUIDANCE = (
    "按登记ID及首帧状态观察，不按要求反填数量；已声明成组、拆分或组合的分件不算新增完整副本。"
    "同一物换持有人、放置或穿戴位置不产生新ID，未声明的同物多份仍算复制；不能为角色同款登记物臆造另一身份。"
    "现实物与原设定明确的非物理再现分开计数；已声明非物理人物或影像的穿戴、持物，不算现实资产的新副本。"
    "若登记物本就在影像中，仍检查影像内是否复制。不得只凭名称或透明画风臆定非物理。"
    "只数同一登记身份，不把同类别或近似外观的背景物全算成该ID；只排除space.scene_context明确允许且确属其他身份的背景物。"
    "遮挡或身份不明时count=null，不据此判复制。"
)


def reconstruct_storyboard_frame(metadata: dict[str, Any], evaluation: dict[str, Any]) -> bool:
    """Discard a candidate only when the reviewer explicitly requests it.

    Reframing controls the scope of an edit, not whether its current image is
    usable. Keeping the candidate preserves successful earlier corrections.
    Explicit user edits always retain their supplied base and numbering.
    """
    semantic = evaluation.get('semantic') or evaluation
    repair = semantic.get('repair_plan') or {}
    return bool(not metadata.get('user_instruction')
                and repair.get('mode') == 'reframe'
                and repair.get('reuse_candidate') is False)


def storyboard_requirements(metadata: dict[str, Any]) -> dict[str, Any]:
    contract = metadata.get("generation_contract") or {}
    opening = contract.get("opening_frame") or {}
    facts: dict[str, Any] = {
        "image.integrity": "图像完整、清晰可用，无损坏、严重畸变。",
        "image.layout": "单张剧情首帧；每个登记ID对应同一物或声明的一组，允许原剧情中的分件状态，不额外复制完整实体、参考设定板或增员；已声明载体内影像不算新增实体。不添加画外字幕、水印或无关UI。",
        "image.style": contract.get("visual_style") or "沿用参考图的可见画风、材质与光线。",
    }
    if opening.get("description"):
        facts["opening.description"] = opening["description"]
    if contract.get("action_context"):
        facts["action.context"] = contract["action_context"]
    composition = opening.get("composition") or {}
    facts['image.supporting_assets'] = [
        *(f'subject:{sid}' for sid in composition.get('support_subject_ids') or []),
        *(f'prop:{pid}' for pid in composition.get('support_prop_ids') or [])]
    for key in ("focus", "framing"):
        if composition.get(key):
            facts[f"view.composition.{key}"] = composition[key]
    for index, text in enumerate((opening.get("composition") or {}).get("must_show") or []):
        facts[f"opening.visible.{index}"] = text
    for key, prefix in (("prop_states", "opening.prop"), ("subject_forms", "opening.form"),
                        ("subject_states", "opening.subject")):
        for item_id, value in (opening.get(key) or {}).items():
            facts[f"{prefix}.{item_id}"] = value
    # The current opening is authoritative. Historical ledger prose can retain
    # obsolete ownership or poses after a transition; do not turn it into a
    # second hard contract, including when loading older saved metadata.
    for sid in opening.get("absent_subject_ids") or []:
        facts[f"opening.absent.{sid}"] = "第0秒尚未出现；不提前画入本人或替身。"
    for sid in opening.get("offscreen_subject_ids") or []:
        facts[f"opening.offscreen.{sid}"] = "本镜取景框外；保留世界位置，不补画入镜。"
    scopes = ((metadata.get("visual_directive") or {}).get("spatial_state") or {}).get("subject_visibility") or {}
    for ref_id, text in (contract.get("subject_visibility_contracts") or {}).items():
        sid = ref_id.partition(":")[2]
        facts[f"visibility.{sid}"] = scopes.get(sid) or text
    for sid in contract.get("speaking_subject_ids") or []:
        facts[f"visibility.speaker.{sid}"] = "按本镜可见性要求保留说话人的脸部与口部。"
    embedded = set(contract.get("embedded_reference_ids") or [])
    if contract.get("required_reference_ids"):
        facts["image.reference_authority"] = STORYBOARD_REFERENCE_AUTHORITY
    for ref_id in contract.get("required_reference_ids") or []:
        facts[f"reference.{ref_id}"] = (
            "只在指定载体内保留参考身份，不变成现实实体。" if ref_id in embedded else
            "在既定可见范围内匹配该参考身份；当前状态和持有人服从首帧，不照搬参考姿态。"
        )
        anchor = (contract.get("identity_anchors") or {}).get(ref_id) or {}
        if anchor.get("anchors"):
            facts[f"reference.{ref_id}"] += "策划锚点：" + str(anchor["anchors"])
    layout = contract.get("spatial_layout") or {}
    if contract.get("scene_context"):
        facts["space.scene_context"] = contract["scene_context"]
    if layout.get("scene_layout"):
        facts["space.layout"] = layout["scene_layout"]
    if any(ref.startswith('scene:') for ref in [*(contract.get('required_reference_ids') or []),
                                               *(contract.get('context_reference_ids') or [])]):
        facts['space.reference_authority'] = SCENE_LAYOUT_AUTHORITY
    if 'user_requirements' in layout:
        facts['space.user_requirements'] = layout['user_requirements']
    if layout.get("moves"):
        stations = layout.get("station_descriptions") or {}
        facts["space.clearance"] = [{**move, "destination": stations.get(move.get("to"), move.get("to"))}
                                   for move in layout["moves"]]
    for key, value in (contract.get("risk_profile") or {}).items():
        facts[f"risk.{key}"] = value
    for sid, station in (layout.get("opening_positions") or {}).items():
        facts[f"space.position.{sid}"] = {
            "station": station, "location": (layout.get("station_descriptions") or {}).get(station, station)}
    if metadata.get("user_instruction"):
        facts["user.edit"] = metadata["user_instruction"]
    return facts


def repair_requirement_ids(
    evaluation: dict[str, Any], metadata: dict[str, Any], *, for_edit: bool = False,
) -> list[str]:
    """Ground repairs in authored facts; candidate edits carry only their delta."""
    semantic = evaluation.get("semantic") or evaluation
    plan = semantic.get("repair_plan") or {}
    declared = plan.get("requirement_ids")
    from .image_review import is_llm_review
    if is_llm_review(semantic):
        # These IDs belong to the model-authored acceptance plan, not the old
        # fixed opening-frame rubric. Validate addresses without rewriting the
        # model's criteria into a second, incompatible source of requirements.
        checks = {row['id'] for row in (semantic.get('review_plan') or {}).get('checks') or []}
        if not isinstance(declared, list) or any(not isinstance(key, str) or key not in checks for key in declared):
            raise ValueError('repair cites an undeclared LLM image check')
        return list(dict.fromkeys(declared))
    facts = storyboard_requirements(metadata)
    if isinstance(declared, list) and declared:
        if any(not isinstance(key, str) or key not in facts for key in declared):
            raise ValueError("repair cites an undeclared opening-frame requirement")
        selected = list(dict.fromkeys(declared))
        corrected = {finding.get('requirement_id') for finding in semantic.get('findings') or []
                     if isinstance(finding, dict) and finding.get('severity') == 'critical'
                     and isinstance(finding.get('correction'), str)
                     and 0 < len(finding['correction'].strip()) <= 120}
        # Full requirement reports retain the opening/layout context. A real
        # image edit already has that context in the candidate; repeating it
        # turns a small correction into a new composition.
        immutable = ["user.edit"] if "user.edit" in facts else []
        if not for_edit:
            immutable += [key for key in facts if key == "opening.description"
                          or key.startswith(("opening.visible.", "opening.absent.", "opening.offscreen."))]
        if plan.get("mode") == "reframe" and not for_edit:
            immutable += [key for key in facts if key in {"space.layout", "space.clearance"}
                          or key.startswith(("space.position.", "view.composition."))]
        selected.extend(key for key in immutable if key not in selected)
        # A reference-based appearance edit needs its current ownership/state.
        # A grounded count or position correction already describes the delta;
        # do not append unrelated default rendering/wardrobe instructions.
        for target in plan.get("target_ids") or []:
            kind, _, item_id = target.partition(":")
            identity_edit = f'reference.{target}' in selected
            key = f"opening.prop.{item_id}"
            keep_prop_state = (not for_edit or identity_edit
                               or ('image.layout' in selected and 'image.layout' not in corrected))
            if kind == "prop" and keep_prop_state and key in facts and key not in selected:
                selected.append(key)
            if kind == "subject" and (not for_edit or identity_edit):
                state_keys = [f"opening.subject.{item_id}"]
                if not for_edit:
                    state_keys.append(f"opening.form.{item_id}")
                for state_key in state_keys:
                    if state_key in facts and state_key not in selected:
                        selected.append(state_key)
            reference_key = f"reference.{target}"
            if (not for_edit and plan.get('mode') == 'local'
                    and reference_key in facts and reference_key not in selected):
                selected.append(reference_key)
        return selected
    if for_edit:
        targets = plan.get("target_ids") or []
        selected = []
        for target in targets:
            kind, _, item_id = target.partition(":")
            keys = [f"opening.prop.{item_id}"] if kind == "prop" else []
            if kind == "subject":
                keys.append(f"opening.subject.{item_id}")
                if plan.get("mode") == "reframe":
                    keys.append(f"space.position.{item_id}")
            selected.extend(key for key in keys if key in facts)
            if not any(key in facts for key in keys) and f"reference.{target}" in facts:
                selected.append(f"reference.{target}")
        if "user.edit" in facts:
            selected.append("user.edit")
        return list(dict.fromkeys(selected)) or (["opening.description"] if "opening.description" in facts else [])
    # No semantic inference from legacy prose: preserve the authored opening,
    # object states and placements rather than adopting a new proposed pose.
    return [key for key in facts if key.startswith(("opening.", "space."))]


def repair_image_reference_ids(evaluation: dict[str, Any], metadata: dict[str, Any]) -> list[str]:
    """Select edit-only identity/layout evidence from cited contract fields.

    The candidate preserves all untargeted content. QA still receives the full
    original reference set; this function never infers a repair from story text.
    """
    references = metadata.get('reference_ids') or []
    contract = metadata.get('generation_contract') or {}
    plan = (evaluation.get('semantic') or {}).get('repair_plan') or {}
    targets = set(plan.get('target_ids') or [])
    allowed = set(contract.get('required_reference_ids') or references)
    from .image_review import is_llm_review
    semantic = evaluation.get('semantic') or evaluation
    if is_llm_review(semantic):
        plan = semantic.get('repair_plan') or {}
        # New reviews distinguish objects being changed from images needed
        # to guide that change. An explicit empty list means candidate-only;
        # do not restore old-state reference boards through the legacy path.
        if 'reference_ids' in plan:
            selected = plan['reference_ids']
            if (not isinstance(selected, list) or any(
                    not isinstance(rid, str) or rid not in references for rid in selected)
                    or len(selected) != len(set(selected))):
                raise ValueError('repair cites an undeclared or duplicate reference image')
            return [rid for rid in references if rid in selected]
        keys = set(repair_requirement_ids(evaluation, metadata, for_edit=True))
        selected = set(plan.get('target_ids') or [])
        cited = set()
        for check in (semantic.get('review_plan') or {}).get('checks') or []:
            if check['id'] in keys:
                cited.update(check.get('reference_ids') or [])
        if not cited.issubset(references):
            raise ValueError('repair cites an undeclared reference image')
        if not selected:
            selected = cited
        if plan.get('mode') == 'reframe':
            selected.update(rid for rid in references if rid.startswith('scene:'))
        if not selected.issubset(references):
            raise ValueError('repair cites an undeclared reference image')
        return [rid for rid in references if rid in selected]
    if not contract.get('opening_frame'):
        return [rid for rid in references if rid in targets and rid in allowed]
    keys = repair_requirement_ids(evaluation, metadata, for_edit=True)
    selected = set()
    # Reframing or changing a landmark-relative position needs the canonical
    # space, not just portraits of the people being moved. The candidate may
    # itself contain the incorrect layout and cannot be its own authority.
    if plan.get('mode') == 'reframe' or any(key.startswith('space.position.') for key in keys):
        selected.update(rid for rid in references if rid in allowed and rid.startswith('scene:'))
    changed = {finding.get('requirement_id') for finding in (evaluation.get('semantic') or {}).get('findings') or []
               if isinstance(finding, dict) and finding.get('severity') == 'critical'}
    subject_fields = ('opening.subject.', 'opening.form.', 'opening.absent.', 'opening.offscreen.',
                      'space.position.', 'visibility.speaker.', 'visibility.')
    for key in keys:
        if key.startswith('reference.'):
            selected.add(key.removeprefix('reference.'))
        if key in changed and key.startswith('opening.prop.'):
            # A state edit must not redesign the affected object or change
            # its markings. Send only this object's original identity source,
            # not the untouched cast or the entire scene/reference library.
            selected.add('prop:' + key.removeprefix('opening.prop.'))
        for prefix in subject_fields:
            if key.startswith(prefix):
                selected.add('subject:' + key.removeprefix(prefix))
                break
        if key in {'space.layout', 'space.clearance', 'view.composition.framing', 'image.style'}:
            selected.update(rid for rid in references if rid in allowed and rid.startswith('scene:'))
        if key in {'image.layout', 'image.reference_authority', 'view.composition.focus'} or key.startswith('opening.visible.'):
            selected.update(rid for rid in targets if rid.startswith('subject:'))
        if key == 'image.reference_authority':
            selected.update(targets)
    wanted = selected & allowed
    # Preserve a missing required ID for the caller's safe redraw fallback;
    # filtering it out here would silently turn an identity edit into guessing.
    return [rid for rid in references if rid in wanted] + sorted(wanted - set(references))


def repair_reference_name(reference_id: str, metadata: dict[str, Any], *, with_image: bool = True) -> str:
    """Display registered identity names, never internal IDs or casting fields."""
    contract = metadata.get('generation_contract') or {}
    anchor = (contract.get('identity_anchors') or {}).get(reference_id) or {}
    if name := str(anchor.get('name') or '').strip():
        return name
    kind = {'subject': '人物', 'prop': '物品', 'scene': '场景', 'continuity': '前镜画面'}.get(
        reference_id.partition(':')[0], '参考内容')
    references = metadata.get('reference_ids') or []
    if with_image and reference_id in references:
        return f'第{references.index(reference_id) + 1 + int(metadata.get("edit_reference_offset") or 0)}张参考图中的{kind}'
    return kind


def _display_repair_text(value: Any, metadata: dict[str, Any]) -> str:
    """Format declared ID references; this does not classify story wording."""
    if isinstance(value, dict):
        text = '；'.join(_display_repair_text(item, metadata) for item in value.values() if item)
    elif isinstance(value, list):
        text = '；'.join(_display_repair_text(item, metadata) for item in value if item)
    else:
        text = str(value or '').strip().rstrip('。；;')
    anchors = ((metadata.get('generation_contract') or {}).get('identity_anchors') or {})
    aliases = {}
    bare = {}
    for reference_id in dict.fromkeys([*(metadata.get('reference_ids') or []), *anchors]):
        label = repair_reference_name(reference_id, metadata)
        aliases[reference_id] = label
        item_id = reference_id.partition(':')[2]
        if item_id and not item_id.isdecimal():
            bare.setdefault(item_id, set()).add(label)
    aliases.update({key: next(iter(labels)) for key, labels in bare.items() if len(labels) == 1})
    if aliases:
        pattern = re.compile(r'(?<![A-Za-z0-9_])(?:' + '|'.join(
            re.escape(key) for key in sorted(aliases, key=len, reverse=True)) + r')(?![A-Za-z0-9_])')
        text = pattern.sub(lambda match: aliases[match.group()], text)
    return text


def render_repair_requirements(
    evaluation: dict[str, Any], metadata: dict[str, Any], *, for_edit: bool = False,
) -> str:
    from .image_review import is_llm_review
    semantic = evaluation.get('semantic') or evaluation
    if is_llm_review(semantic):
        repair_requirement_ids(evaluation, metadata, for_edit=for_edit)
        return str((semantic.get('repair_plan') or {}).get('change') or '')
    facts = storyboard_requirements(metadata)
    if for_edit:
        instructions = []
        contract = metadata.get("generation_contract") or {}
        corrections: dict[str, list[str]] = {}
        for finding in (evaluation.get('semantic') or {}).get('findings') or []:
            if (isinstance(finding, dict) and finding.get('severity') == 'critical'
                    and finding.get('requirement_id') in facts
                    and isinstance(finding.get('correction'), str)
                    and 0 < len(finding['correction'].strip()) <= 120):
                corrections.setdefault(finding['requirement_id'], []).append(finding['correction'])
        for key in repair_requirement_ids(evaluation, metadata, for_edit=True):
            value = facts[key]
            if key in corrections:
                # The same grounded review expresses this requirement as an
                # actionable target. Do not append its ambiguous source prose
                # again or replay a generic, spatially merged repair summary.
                text = ''.join(dict.fromkeys(_display_repair_text(item, metadata) + '。'
                                             for item in corrections[key]))
            elif key.startswith("space.position.") and isinstance(value, dict):
                name = repair_reference_name('subject:' + key.removeprefix('space.position.'), metadata)
                location = _display_repair_text(value.get('location') or value.get('station'), metadata)
                text = f'把{name}移到{location}。'
            elif key.startswith("opening.prop."):
                name = repair_reference_name('prop:' + key.removeprefix('opening.prop.'), metadata)
                text = f'{name}改成这样：{_display_repair_text(value, metadata)}。'
            elif key.startswith("opening.subject."):
                name = repair_reference_name('subject:' + key.removeprefix('opening.subject.'), metadata)
                text = f'{name}保持这个状态：{_display_repair_text(value, metadata)}。'
            elif key.startswith("reference."):
                reference_id = key.removeprefix("reference.")
                name = repair_reference_name(reference_id, metadata)
                references = metadata.get('reference_ids') or []
                source = (f'第{references.index(reference_id) + 1 + int(metadata.get("edit_reference_offset") or 0)}张参考图'
                          if reference_id in references else '对应参考图')
                if reference_id.startswith('subject:'):
                    text = f'{name}的样子按{source}修正，不照搬参考姿势和穿戴状态。'
                elif reference_id.startswith('scene:'):
                    text = f'固定布局按{source}修正，人物与物品的状态不变。'
                else:
                    text = f'{name}的外形按{source}修正，当前状态不变。'
                if reference_id in (contract.get("embedded_reference_ids") or []):
                    text += '只改原载体里的形象，不在现实空间另加一个。'
            elif key.startswith('opening.form.'):
                name = repair_reference_name('subject:' + key.removeprefix('opening.form.'), metadata)
                treatment = ((value.get('visual_treatment_zh') or value.get('visual_treatment'))
                             if isinstance(value, dict) else value)
                if not isinstance(treatment, str) or not re.search(r'[\u3400-\u9fff]', treatment):
                    raise ValueError('人物呈现方式的修图指令缺少中文 correction；请重新完成此项画面检查，不直接复制英文模型字段。')
                text = f'{name}的呈现方式请改成：{_display_repair_text(treatment or value, metadata)}。'
            elif key.startswith('opening.absent.'):
                name = repair_reference_name('subject:' + key.removeprefix('opening.absent.'), metadata)
                text = f'把{name}从画面中移除，此时还没有出现。'
            elif key.startswith('opening.offscreen.'):
                name = repair_reference_name('subject:' + key.removeprefix('opening.offscreen.'), metadata)
                text = f'调整取景，让{name}留在画外，人物原位置不变。'
            elif key == 'action.context':
                text = '补齐原动作需要的结构与空间，仍画动作开始前，不提前完成动作。'
            elif key == 'image.layout':
                text = ('移除多画出的完整副本，保留原定的人物和物品数量。'
                        if _confirmed_duplicate_locations(evaluation, metadata) else
                        '保持单张完整画面，不拼贴，不新增人物或物品。')
            elif key == 'image.reference_authority':
                text = '人物和物品的外观参照对应图片，不照搬参考图里的姿势和使用状态。'
            elif key == 'space.clearance':
                layout = contract.get('spatial_layout') or {}
                stations = layout.get('station_descriptions') or {}
                directions = []
                for move in value:
                    name = repair_reference_name('subject:' + move['subject_id'], metadata)
                    origin = _display_repair_text(stations.get(move.get('from'), move.get('from')), metadata)
                    destination = _display_repair_text(move.get('destination') or stations.get(move.get('to'), move.get('to')), metadata)
                    directions.append(f'给{name}从{origin}到{destination}留出通道，不提前把人移到终点。')
                text = ''.join(directions)
            else:
                text = _display_repair_text(value, metadata)
                if text:
                    text += '。'
            if text and text not in instructions:
                instructions.append(text)
        return ''.join(instructions)
    return "；".join(f"{key}={json.dumps(facts[key], ensure_ascii=False, separators=(',', ':'))}"
                    for key in repair_requirement_ids(evaluation, metadata))


def _confirmed_duplicate_locations(evaluation: dict[str, Any], metadata: dict[str, Any]) -> dict[str, list[str]]:
    """Use observed counts/instances, not a layout tag, to request deletion."""
    facts = storyboard_requirements(metadata)
    semantic = evaluation.get('semantic') or {}
    spatial = semantic.get('spatial_assessment') or {}
    confirmed = {}
    for check in semantic.get('pairwise_reference_checks') or []:
        if not isinstance(check, dict) or f"reference.{check.get('id')}" not in facts:
            continue
        places = check.get('observed_instances')
        if isinstance(places, list) and len(places) > 1 and all(isinstance(p, str) and p.strip() for p in places):
            confirmed[check['id']] = places
    for item in [*(semantic.get('entity_observations') or []), *(spatial.get('entity_observations') or [])]:
        if not isinstance(item, dict) or f"reference.{item.get('reference_id')}" not in facts:
            continue
        places = item.get('locations') or []
        if (type(item.get('count')) is int and item['count'] > 1
                and isinstance(places, list) and len(places) >= 2
                and all(isinstance(p, str) and p.strip() for p in places)):
            confirmed[item['reference_id']] = places
    return confirmed


def render_repair_observations(
    evaluation: dict[str, Any], metadata: dict[str, Any], *, duplicates_only: bool = False,
) -> str:
    """Hand off confirmed visual differences, never proposed extra actions.

    This is bounded supplementary evidence. All canonical requirements are
    rendered separately and are never truncated to fit this evidence budget.
    """
    facts = storyboard_requirements(metadata)
    rows = []
    if duplicates_only:
        return '；'.join(repair_reference_name(rid, metadata) + '多画了几份，分别在' + '、'.join(places)
                        for rid, places in _confirmed_duplicate_locations(evaluation, metadata).items())
    semantic = evaluation.get('semantic') or {}
    spatial = semantic.get('spatial_assessment') or {}
    spatial_findings = ([{**row, 'severity': 'critical'} for row in spatial.get('violations') or []
                         if isinstance(row, dict)] if spatial.get('status') == 'fail' else [])
    for finding in [*spatial_findings, *(semantic.get('findings') or [])]:
        if (not isinstance(finding,dict) or finding.get('severity') != 'critical'
                or finding.get('requirement_id') not in facts):
            continue
        observed = str(finding.get('observed') or '').strip()
        text = _display_repair_text(observed, metadata)
        if observed and text not in rows and sum(map(len,rows)) + len(text) <= 400:
            rows.append(text)
    for check in (evaluation.get('semantic') or {}).get('pairwise_reference_checks') or []:
        if not isinstance(check,dict) or f"reference.{check.get('id')}" not in facts:
            continue
        instances = check.get('observed_instances')
        if isinstance(instances,list) and len(instances)>1 and all(isinstance(p,str) for p in instances):
            text=repair_reference_name(check['id'], metadata)+'多画了几份，分别在'+ '、'.join(instances)
            if text not in rows and sum(map(len,rows))+len(text)<=400:
                rows.append(text)
    for item in spatial.get('entity_observations') or []:
        if (not isinstance(item,dict) or f"reference.{item.get('reference_id')}" not in facts
                or type(item.get('count')) is not int or item['count']<=1):
            continue
        places=item.get('locations') or []
        if all(isinstance(p,str) for p in places):
            text=repair_reference_name(item['reference_id'], metadata)+'多画了几份，分别在'+'、'.join(places)
            if text not in rows and sum(map(len,rows))+len(text)<=400:rows.append(text)
    return '；'.join(rows)


def _base_review_requirements(
    metadata: dict[str, Any], *, spatial_external: bool = False,
    reference_identity_external: bool = False, external_reference_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Project the canonical contract onto this judge's assigned checks."""
    facts = storyboard_requirements(metadata)
    if spatial_external:
        facts = {key: value for key, value in facts.items() if not key.startswith('space.')}
    if reference_identity_external:
        facts = {key: value for key, value in facts.items()
                 if not key.startswith('reference.') and key != 'image.reference_authority'}
    elif external_reference_ids:
        delegated = {'reference.' + identity for identity in external_reference_ids}
        facts = {key: value for key, value in facts.items() if key not in delegated}
    return facts


def _ground_prop_state_checks(
    parsed: dict[str, Any], facts: dict[str, Any], findings: list[dict[str, Any]], *, required: bool,
) -> list[dict[str, Any]]:
    """Ground model-observed states; never classify story words in Python.

    A visible contradiction of an authored current state is not a cosmetic
    warning. Unknown/occluded evidence does not authorize a correction.
    """
    expected = {key for key, value in facts.items()
                if key.startswith('opening.prop.') and isinstance(value, str) and value.strip()}
    checks = parsed.get('prop_state_checks')
    if not expected:
        if checks:
            raise ValueError('prop_state_checks cites states absent from the original requirements')
        return findings
    if checks is None and not required:
        return findings
    if not isinstance(checks, list):
        raise ValueError('prop_state_checks must assess every declared opening.prop state')
    seen, replacements = set(), []
    checked = {}
    for row in checks:
        if not isinstance(row, dict) or row.get('requirement_id') not in expected:
            raise ValueError('prop_state_checks must cite an exact declared opening.prop requirement')
        key = row['requirement_id']
        if key in seen:
            raise ValueError('duplicate prop_state_checks requirement')
        seen.add(key)
        matches = row.get('matches')
        if 'matches' not in row or (matches is not None and type(matches) is not bool):
            raise ValueError('prop_state_checks matches must be true, false or null')
        observed = row.get('observed')
        if not isinstance(observed, str) or not observed.strip() or len(observed) > 120:
            raise ValueError('prop_state_checks need a short actual visual observation')
        checked[key] = matches
        if matches is False:
            reason, correction = row.get('reason'), row.get('correction')
            if (not isinstance(reason, str) or not reason.strip() or len(reason) > 120
                    or not isinstance(correction, str) or not correction.strip() or len(correction) > 120):
                raise ValueError('a contradicted prop state needs a short reason and actionable correction')
            replacements.append({'requirement_id': key, 'severity': 'critical',
                                 'observed': observed, 'reason': reason, 'correction': correction})
    if seen != expected:
        raise ValueError('prop_state_checks omitted declared opening.prop requirements')
    kept = []
    for finding in findings:
        if not isinstance(finding, dict):
            kept.append(finding)  # The normal finding validator reports malformed entries.
            continue
        key = finding.get('requirement_id')
        if key not in checked or finding.get('severity') not in {'critical', 'warning'}:
            kept.append(finding)
        elif finding.get('severity') == 'critical' and checked[key] is not False:
            raise ValueError('prop_state_checks contradict a critical finding; recheck the same image')
        # Consistent duplicate state findings are represented once below.
    return [*kept, *replacements]


def ground_storyboard_review(
    parsed: dict[str, Any], metadata: dict[str, Any], *, spatial_external: bool = False,
    reference_identity_external: bool = False, external_reference_ids: set[str] | None = None,
    require_prop_state_checks: bool = False,
) -> dict[str, Any]:
    """Reject ungrounded judgments for re-review, never silently pass an image."""
    facts = _base_review_requirements(metadata, spatial_external=spatial_external,
        reference_identity_external=reference_identity_external, external_reference_ids=external_reference_ids)
    findings = parsed.get("findings")
    if not isinstance(findings, list):
        raise ValueError("storyboard review must cite original requirements in findings")
    findings = _ground_prop_state_checks(parsed, facts, list(findings), required=require_prop_state_checks)
    contract = metadata.get('generation_contract') or {}
    props = {ref for ref in contract.get('physical_reference_ids') or [] if ref.startswith('prop:')}
    observations = parsed.get('entity_observations')
    duplicate_ids = []
    if 'physical_reference_ids' in contract and not props and observations:
        raise ValueError('entity_observations cites props absent from the declared physical inventory')
    if props:
        if not isinstance(observations, list):
            raise ValueError('entity_observations must observe every registered physical prop in the candidate')
        seen = set()
        for row in observations:
            if not isinstance(row, dict) or row.get('reference_id') not in props or row['reference_id'] in seen:
                raise ValueError('invalid or duplicate physical prop observation')
            seen.add(row['reference_id'])
            count, places = row.get('count'), row.get('locations')
            if ((count is not None and (type(count) is not int or count < 0))
                    or not isinstance(places, list) or any(not isinstance(p,str) or not p.strip() for p in places)):
                raise ValueError('prop observation requires a visible count and observed locations, not expected values')
            if count is not None and count > 1:
                if len(places) < 2:
                    raise ValueError('multiple prop instances require at least two observed locations')
                duplicate_ids.append(row['reference_id'])
                findings.append({'requirement_id':'image.layout','severity':'critical',
                    'observed':row['reference_id']+': '+str(count)+' instances at '+'; '.join(places),
                    'reason':'同一登记道具出现多个现实实体，不符合唯一实体要求。'})
        if seen != props:
            raise ValueError('missing registered physical prop observations')
    critical, warnings, conflicts = [], [], []
    rubric = parsed.get("rubric", {})
    if rubric is None:
        rubric = {}
    if not isinstance(rubric, dict):
        raise ValueError("invalid storyboard rubric")
    for finding in findings:
        if not isinstance(finding, dict):
            raise ValueError("invalid storyboard finding")
        key = finding.get("requirement_id")
        severity = finding.get("severity")
        if not isinstance(key, str) or key not in facts or severity not in {"critical", "warning", "input_conflict"}:
            raise ValueError(f"unknown storyboard requirement {str(key)[:160]!r} or severity {str(severity)[:32]!r}")
        if not str(finding.get("observed") or "").strip() or not str(finding.get("reason") or "").strip():
            raise ValueError("storyboard finding lacks visual evidence")
        if 'correction' in finding and (not isinstance(finding['correction'], str)
                or len(finding['correction'].strip()) > 120):
            raise ValueError('storyboard correction must be one short instruction, at most 120 characters')
        if (severity == 'critical' and key.startswith('opening.form.')
                and isinstance(facts[key], dict) and facts[key].get('visual_treatment_en')
                and not re.search(r'[\u3400-\u9fff]', str(finding.get('correction') or ''))):
            raise ValueError('opening.form repair requires one short Chinese correction, not an English rendering field')
        {"critical": critical, "warning": warnings, "input_conflict": conflicts}[severity].append(finding)
    if (parsed.get("hard_fail") or any(
            isinstance(row, dict) and row.get("critical") for row in rubric.values())) and not (critical or conflicts):
        raise ValueError("hard failure has no grounded critical finding")
    result = dict(parsed)
    result["findings"] = findings
    result["warnings"] = [*(parsed.get("warnings") or []),
                          *(f"{row['requirement_id']}:{row['reason']}" for row in warnings)]
    codes = []
    for row in critical:
        key = row["requirement_id"]
        code = ("opening_state_mismatch" if key.startswith("opening.") else
                "spatial_layout_mismatch" if key.startswith("space.") else key)
        codes.append(code)
    if conflicts:
        codes.append("input_conflict")
    result["hard_fail"] = list(dict.fromkeys(codes))
    result["issues"] = [f"{row['requirement_id']}:{row['reason']}" for row in [*critical, *conflicts]]
    if critical or conflicts:
        result["status"] = "fail"
        repair = dict(parsed.get("repair_plan") or {})
        if duplicate_ids and repair.get('mode') != 'input_conflict':
            if not repair:
                repair={'mode':'local','target_ids':[],'region':'重复道具所在区域',
                        'change':'仅保留原首帧指定的唯一实体，移除其余副本。','keep':'保留其余正确内容。'}
            repair['target_ids']=list(dict.fromkeys([*(repair.get('target_ids') or []),*duplicate_ids]))
        repair["requirement_ids"] = list(dict.fromkeys(
            row["requirement_id"] for row in [*critical, *conflicts]))
        if conflicts:
            repair["mode"] = "input_conflict"
        targets = repair.get("target_ids")
        if targets is not None:
            if not isinstance(targets, list):
                raise ValueError("repair target_ids must be a list of registered reference IDs")
            registered = set((metadata.get("generation_contract") or {}).get("required_reference_ids") or [])
            normalized = []
            for target in targets:
                if not isinstance(target, str):
                    raise ValueError("repair target must be a registered reference ID")
                matches = [target] if target in registered else [ref for ref in registered if ref.partition(':')[2] == target]
                if len(matches) != 1:
                    raise ValueError(f"unknown or ambiguous repair target {target[:80]!r}; use an exact registered reference ID")
                normalized.append(matches[0])
            repair["target_ids"] = list(dict.fromkeys(normalized))
        result["repair_plan"] = repair
    if observations is not None:
        result['entity_observations'] = observations
    return result


def storyboard_judge_prompt(
    metadata: dict[str, Any], reference_records: list[dict[str, Any]], threshold: float,
    *, reference_identity_external: bool = False, spatial_external: bool = False,
    external_reference_ids: set[str] | None = None,
) -> str:
    facts = _base_review_requirements(metadata, spatial_external=spatial_external,
        reference_identity_external=reference_identity_external, external_reference_ids=external_reference_ids)
    references = [{"image": i, "id": f"{r.get('kind')}:{r.get('id')}", "name": r.get('name', ''),
                   "required": bool(r.get("required"))} for i, r in enumerate(reference_records, 1)]
    rubric = {key: {"score": 0, "max_score": maximum, "critical": False, "reason": ""}
              for key, maximum in [("image_integrity", 10), ("type_layout", 15), ("prompt_fidelity", 20),
                                    ("reference_consistency", 25), ("view_framing", 15), ("style_quality", 15)]}
    prop_ids = [ref for ref in (metadata.get('generation_contract') or {}).get('physical_reference_ids') or [] if ref.startswith('prop:')]
    state_ids = [key for key, value in facts.items()
                 if key.startswith('opening.prop.') and isinstance(value, str) and value.strip()]
    entity_fields = ({'entity_observations': [{'reference_id':ref,'count':None,'locations':[]} for ref in prop_ids]}
                     if prop_ids else {})
    state_fields = ({'prop_state_checks': [{'requirement_id': key, 'observed': '≤40字', 'matches': None,
                                          'reason': '', 'correction': ''} for key in state_ids]}
                    if state_ids else {})
    entity_instruction = (
        '1. entity_observations逐道具记待检图的数量及位置/持有人。'
        + PHYSICAL_ENTITY_COUNT_GUIDANCE + '重复须列两个实际位置。\n'
        if prop_ids else '1. 未登记实体道具，不输出entity_observations；不要把人物衣物或场景设施另造为登记道具。\n'
    )
    state_instruction = (
        'prop_state_checks仅评模板ID：相容true、明确反向false、缺依据才null。'
        '已见的开合、归属、穿戴方向或阶段矛盾，不因非焦点或部分遮挡降级；不猜隐藏。false给reason和correction，不重复列findings。'
        if state_ids else '未声明opening.prop.*起态，不输出prop_state_checks；其它原始要求仍检查，不另造状态项。'
    )
    response = {**entity_fields, **state_fields,
        "rubric": rubric, "score": 0.0, "status": "pass|fail", "reason": "",
        "findings": [{"requirement_id": "image.integrity", "severity": "critical",
                      "observed": "≤40字", "reason": "≤60字",
                      "correction": "≤80字中文"}],
        "reference_consistency": {"status": "pass|fail", "expected_ids": [], "matched_ids": [],
                                  "missing_or_wrong_ids": [], "swapped_or_confused_ids": [], "reason": ""},
        "view_assessment": {"status": "pass|warning|fail", "reason": ""},
        "repair_plan": None}
    return (
        "检查末图是否可作第0秒首帧，参考图仅供比对。\n"
        + ("外观身份由并行的逐参考图检查负责，本次只查当前画面；reference_consistency.status填not_applicable。\n"
           if reference_identity_external else
           '这些ID的外貌另行检查，本次只查其当前状态与可见性：' + ','.join(sorted(external_reference_ids)) + '。\n'
           if external_reference_ids else '')
        + ('世界站位与场景方位由独立空间检查负责，本次不判换边换位；visibility只查可见部位，不据此推断世界位置。\n'
           if spatial_external else '')
        + "原始要求=" + json.dumps(facts, ensure_ascii=False, separators=(",", ":"))
        + "\n参考图编号=" + json.dumps(references, ensure_ascii=False, separators=(",", ":"))
        + '\n' + entity_instruction +
        f"2. critical限错人、错物、复制{'' if spatial_external else '、实质站位矛盾'}或破坏原动作/证据的状态与归属错误。"
        "时序错误须有事件已完成、起态反转或无法接续的可见依据，不猜准备细节。"
        "未明示且能自然接上的瞬时姿态、手势、取景或普通细节仅warning。user.edit优先但不豁免上述错误。\n"
        "3. opening.description和opening.prop/subject/form/absent是第0秒事实，优先于参考图旧穿戴。"
        + state_instruction +
        "view.composition、opening.visible及visibility是拍摄扩写，仅其复述起态事实或用户明确要求时作硬依据；自行添出的准备姿态只提示，不增剧情前提。"
        "起态事实互斥才input_conflict，不要求同时满足冲突条件。"
        + ('' if spatial_external else '位置按space.position。') +
        "action.context是后续动作，不反推首帧姿态禁令；visibility只管部位和遮挡。被正常遮挡的细节不等于缺失。"
        + SHOT_TEXT_VISIBILITY_GUIDANCE +
        "只用给定可见读数和比较基准，不猜未给的绝对值。"
        + ('' if spatial_external else '空间只按声明地标核对，不从左右或ID猜顺序；缺参照且无明确矛盾记warning；要求互斥才input_conflict。') + '\n' +
        "4. findings只列有观察依据的差异，无问题填[]；requirement_id用原始要求完整键名，severity用critical|warning|input_conflict。"
        "observed≤40字；reason≤60字，说明破坏了哪项原动作或证据。"
        "critical给correction≤80字中文：写可见目标及最少连带变化，朝向/连接/遮挡不能锁作保留项，不只复述抽象状态。"
        "不抄现状或写ID，不新增要求。原要求为英文也用中文说明。非critical留空。\n"
        "5. rubric各reason≤24字，score为总分除以满分。"
        f"只有score>={threshold:.2f}、无critical/input_conflict且必需ID匹配时pass。"
        "失败时repair_plan填mode(local|reframe|input_conflict)、target_ids(最多4个必需参考ID)、requirement_ids、region(≤24字)、change(≤80字)、keep(≤40字)。"
        "外观/状态用local，构图/站位用reframe。不增要求或改故事；通过填null。\n"
        "只返回JSON=" + json.dumps(response, ensure_ascii=False, separators=(",", ":"))
    )
