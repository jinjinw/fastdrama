"""A small, independent check of authored world positions in a storyboard."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.usage import api_usage_from_response
from .image_contract import storyboard_requirements, ground_storyboard_review, PHYSICAL_ENTITY_COUNT_GUIDANCE


def spatial_reference(metadata: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Use an accepted shot layout, or its location's canonical scene board.

    A draft wall description is not visual evidence. Pick by declared artifact
    roles and scene ID, never by names or the wording of the story.
    """
    anchor = next((row for row in records if row.get('spatial_anchor')), None)
    if anchor:
        return anchor
    scene_id = (metadata.get('generation_contract') or {}).get('scene_id') or metadata.get('scene_id')
    return next((row for row in records if row.get('kind') == 'scene'
                 and (not scene_id or row.get('id') == scene_id)), None)


def spatial_judge_prompt(metadata: dict[str, Any], records: list[dict[str, Any]]) -> str:
    contract = metadata.get('generation_contract') or {}
    layout = contract.get("spatial_layout") or {}
    positions = layout.get("opening_positions") or {}
    cast = {f"subject:{r['id']}": r.get("name") or r["id"]
            for r in records if r.get("kind") == "subject" and r.get("id") in positions}
    facts = storyboard_requirements(metadata)
    requirements = {key: value for key, value in facts.items() if key.startswith("space.")}
    opening = contract.get('opening_frame') or {}
    camera_scope = {key: opening[key] for key in
                    ('subject_ids', 'offscreen_subject_ids', 'absent_subject_ids') if key in opening}
    props = {rid:(contract.get('identity_anchors') or {}).get(rid) or {}
             for rid in contract.get('physical_reference_ids') or [] if rid.startswith('prop:')}
    current_states = opening.get('prop_states') or {}
    prop_registry = {rid:{**{k:v for k,v in item.items() if k in {'name','anchors'}},
                          'current_state':current_states.get(rid.partition(':')[2], '')}
                     for rid,item in props.items()}
    entity_fields = ({"entity_observations":[{'reference_id':rid,'count':None,'locations':[]} for rid in props]}
                     if props else {})
    response = {"observed_positions": {f"subject:{sid}": "图中实际地标一侧或位置" for sid in positions},
                **entity_fields,
                "status": "pass|fail|not_observable|input_conflict", "reason": "≤80字",
                "violations": [{"requirement_id": " | ".join(
                    key for key in facts if key.startswith("space.") or key == "image.layout"),
                    "observed": "可见空间事实", "reason": "明确差异",
                    "correction": "≤80字中文，直接说移到哪个可见部位或删掉哪个多余实例"}]}
    reference = spatial_reference(metadata, records)
    anchor = reference if reference and reference.get('spatial_anchor') else None
    continuity = ""
    provenance = (
        '用户明确空间要求=' + json.dumps(layout['user_requirements'], ensure_ascii=False, separators=(',', ':'))
        + '；其余为策划设计。只因人物/登记道具换位、通道堵塞或主要结构反向才fail。'
        '辅助识别细节的内容和绑定对象正确时，非因果的位置变化只提示，不因策划写过位置就升为必需；用户明确方位要求仍须满足。'
        if 'user_requirements' in layout else '')
    if anchor:
        anchor_stations = anchor.get("anchor_stations") or {}
        locations = {f"subject:{sid}": anchor_stations.get(station, station)
                     for sid, station in (anchor.get("anchor_positions") or {}).items()}
        continuity = (
            f"图2是已确认场面，原位置={json.dumps(locations, ensure_ascii=False)}。"
            "还要逐角色比较原地标/座椅归属：同侧但互换相邻位置也失败；坐立/转身不授权换位，明确去新落点的位移除外。"
            "不同机位可改变画面左右，必须按固定地标判断，不能要求像素位置不变。"
        )
    elif reference:
        continuity = (
            '图2是已验收的空场景参考，确定设施及地标的实际布局，不把文字草案中非用户指定的墙向再作为硬约束。'
            '只比较可见空间关系，不把空景的门开合或物件状态覆盖到本镜起态；换机位与正常遮挡不算移位。'
        )
    return (
        "独立核对图1的现实实体数量及世界站位，不看绘画质感，不照抄要求当观察。"
        + provenance
        + (f"登记道具={json.dumps(prop_registry,ensure_ascii=False,separators=(',',':'))}。"
           "先逐道具填写entity_observations：只数图1的现实实例并列实际位置；"
           + PHYSICAL_ENTITY_COUNT_GUIDANCE +
           "只统计图1登记对象，不把图2实体合计。复制登记物须fail，引用image.layout；开合等状态由主检查处理。"
           if props else "未登记现实道具，不输出entity_observations，不从衣物或设施另造登记对象。") +
        f"本镜入画范围={json.dumps(camera_scope,ensure_ascii=False,separators=(',',':'))}。"
        "subject_ids为画内、offscreen_subject_ids为取景外、absent_subject_ids为尚未出现。"
        "入画范围独立于世界位置：旧站位或参照中的取景状态不覆盖本镜名单，不据此删画内角色或判换位；画内缺人由主检查处理。"
        "图1仅是第0秒：按opening_positions检查当前站位；space.clearance只检查后续移动路线可达，"
        "不要求人物已移动至to或结束位置。"
        "绕桌角的相邻不等于同一桌边；画面左右不等于世界站位。"
        "只判固定地标归属、换边换位或通道冲突；近似间距、坐立、转身、手部和袖口不在此判错。载体内影像不作真人占位。"
        "站位ID只是编号，不带几何含义；仅写相邻而未定义左右、前后或近远次序时，不得自行排序并判互换。"
        "同一地标邻域内、原动作可通过自然伸手或小步完成的摆位不判换位；跨地标、明确两侧/座位互换或通道堵死才fail。"
        "不能把相对旧落点的距离改读成两人此刻的距离。参照不足且没有明确反向证据时用not_observable；"
        "只有原要求互斥或必要接触不可兼容才用input_conflict，不要求精确摆姿。"
        f"人物编号={json.dumps(cast, ensure_ascii=False,separators=(',',':'))}。站位要求={json.dumps(requirements, ensure_ascii=False,separators=(',',':'))}。"
        f"原开场={json.dumps((layout and facts.get('opening.description')) or '', ensure_ascii=False,separators=(',',':'))}。"
        f"{continuity}"
        f"只返回JSON，编号作键：{json.dumps(response, ensure_ascii=False,separators=(',',':'))}。"
        "fail或input_conflict必须在violations引用原空间编号或image.layout并给观察依据；通过时violations=[]。"
        "可修的差异给correction：定位对象并写落点；跨到物件另一侧时交代身体朝向和谁遮挡谁，可露背面，不强留原正面；设施不动，机位可改。要求互斥不编修法。"
        "局部画外无法判断为not_observable，不猜测矛盾。"
        "原首帧明确的人物形态="
        + json.dumps((contract.get("opening_frame") or {}).get("subject_forms") or {},
                     ensure_ascii=False, separators=(',', ':')) + "。"
    )


def evaluate_storyboard_space(
    path: Path, *, metadata: dict[str, Any], reference_records: list[dict[str, Any]],
    evaluation: dict[str, Any], endpoint: str, model: str, api_key: str,
    timeout_seconds: int, max_retries: int,
) -> tuple[dict[str, Any], dict[str, Any] | list[dict[str, Any]] | None]:
    from .harness import _post_semantic_judge_json, _image_data_url, _extract_response_text, _parse_json_object

    content = [
        {"type": "text", "text": spatial_judge_prompt(metadata, reference_records) + "图1：当前首帧。"},
        {"type": "image_url", "image_url": {"url": _image_data_url(path, evaluation)}},
    ]
    reference = spatial_reference(metadata, reference_records)
    if reference:
        reference_path = Path(str(reference.get("path") or ""))
        if not reference_path.is_file():
            return {"status":"error", "observed_positions":{}, "reason":"空间参照图缺失"}, None
        content.extend([
            {"type":"text", "text": (
                "图2：已确认场面参照，只比较世界位置，不比较姿态或机位。" if reference.get('spatial_anchor') else
                "图2：已验收空场景参考，只比较设施和地标的实际布局，人物、道具及开合状态按本镜起态。")},
            {"type":"image_url", "image_url":{"url":_image_data_url(reference_path,evaluation)}},
        ])
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你是电影场记。独立核对现实实体数量和空间几何关系，先观察图，不顺着文字要求猜图。"},
            {"role": "user", "content": content},
        ],
        # This ceiling also covers reasoning on compatible reasoning models;
        # 800 can exhaust before any final JSON, despite a small visible answer.
        "max_tokens": max(1200, min(2400, int(evaluation.get("semantic_max_tokens") or 1600))),
        "response_format": {"type": "json_object"},
    }
    positions = ((metadata.get("generation_contract") or {}).get("spatial_layout") or {}).get("opening_positions") or {}
    allowed = {key for key in storyboard_requirements(metadata) if key.startswith("space.") or key == 'image.layout'}
    usages = []
    for attempt in range(2):
        data, error, _status = _post_semantic_judge_json(
            payload, endpoint=endpoint, api_key=api_key,
            timeout_seconds=timeout_seconds, max_retries=max_retries)
        if data:
            call = api_usage_from_response(data, stage="judge:storyboard_space", provider="image_semantic_judge",
                                           model=model, metadata=metadata)
            if call:
                usages.append(call)
        try:
            verdict = _parse_json_object(_extract_response_text(data)) if data else {}
            inventory = ground_storyboard_review({'status':'pass','findings':[],
                'entity_observations':verdict.get('entity_observations'),'rubric':{},'repair_plan':None},metadata)
            verdict['entity_observations']=inventory.get('entity_observations') or []
            if inventory.get('hard_fail'):
                verdict['violations']=[*(verdict.get('violations') or []),*inventory.get('findings',[])]
                if verdict.get('status')!='input_conflict':verdict['status']='fail'
                verdict['duplicate_prop_ids']=[r['reference_id'] for r in verdict['entity_observations']
                    if type(r.get('count')) is int and r['count']>1]
                verdict['reason']='；'.join(filter(None,[str(verdict.get('reason') or ''),'登记道具存在多个现实实例']))
        except (ValueError, TypeError, KeyError):
            verdict = {}
        observed = verdict.get("observed_positions")
        if isinstance(observed, dict):
            observed = {f"subject:{key}" if key in positions else key: value for key, value in observed.items()}
            verdict["observed_positions"] = observed
        violations = verdict.get("violations")
        grounded = isinstance(violations, list) and bool(violations) and all(
            isinstance(row, dict) and isinstance(row.get("requirement_id"), str)
            and row["requirement_id"] in allowed and row.get("observed") and row.get("reason")
            for row in violations)
        valid = (verdict.get("status") in {"pass", "fail", "not_observable", "input_conflict"}
                 and isinstance(observed, dict)
                 and (verdict.get("status") != "pass" or {f"subject:{sid}" for sid in positions}.issubset(observed))
                 and (verdict.get("status") not in {"fail", "input_conflict"} or grounded))
        if valid:
            if reference:
                verdict['continuity_checked' if reference.get('spatial_anchor') else 'scene_reference_checked'] = True
            return verdict, usages[0] if len(usages) == 1 else usages or None
        # Retry the verdict once on the same candidate; an invalid reviewer
        # response is not evidence that the image needs to be redrawn.
        if data is None:
            break
        payload={**payload,'messages':[*payload['messages'][:2],{'role':'user','content':
            '上一份结论格式或编号不完整。对同一张图重新输出：逐登记道具填写entity_observations，'
            '逐人物填写observed_positions；失败须引用原编号并给实际观察，不从原要求反填观察。'}]}
    return {"status": "error", "observed_positions": observed or {}, "reason": "空间验收未返回有原要求依据的有效结论",
            "received_status": verdict.get("status"), "error_type": type(error).__name__ if error else "InvalidVerdict"}, (
                usages[0] if len(usages) == 1 else usages or None)


def merge_spatial_assessment(base: dict[str, Any], spatial: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    result = {**base, "spatial_assessment": spatial}
    if spatial.get("status") in {"pass", "not_observable"}:
        return result
    if spatial.get('status') == 'error':
        # Missing QA is not an observed layout error and cannot justify a new
        # image. Preserve any real failure already found by another check.
        result['warnings'] = [*(base.get('warnings') or []), 'spatial_assessment_missing']
        if base.get('status') != 'fail':
            result['status'] = 'unverified'
            result['reason'] = str(spatial.get('reason') or '空间检查未返回有效结论')[:160]
        return result
    reason = str(spatial.get("reason") or "world positions differ")[:160]
    duplicates = spatial.get('duplicate_prop_ids') or []
    only_duplicates = bool(duplicates) and all(
        row.get('requirement_id')=='image.layout' for row in spatial.get('violations') or [] if isinstance(row,dict))
    code = ("registered_entity_duplicate" if only_duplicates else
            "spatial_layout_mismatch" if spatial.get("status") == "fail" else
            "storyboard_input_conflict" if spatial.get("status") == "input_conflict" else "spatial_assessment_missing")
    result["status"] = "fail"
    result["issues"] = [*(base.get("issues") or []), f"{code}:{reason}"]
    result["hard_fail"] = [*(base.get("hard_fail") or []), f"{code}:{reason}"]
    result["reason"] = "；".join(filter(None, [str(base.get("reason") or ""), reason]))[:500]
    repair = dict(base.get("repair_plan") or {})
    if spatial.get("status") in {"fail", "input_conflict"} and repair.get("mode") != "input_conflict":
        if spatial.get("status") == "fail" and base.get("repair_fallback"):
            return result
        positions = ((metadata.get("generation_contract") or {}).get("spatial_layout") or {}).get("opening_positions") or {}
        targets = list(dict.fromkeys([*(repair.get("target_ids") or []), *duplicates,
            *(f"subject:{sid}" for sid in positions if not only_duplicates)]))
        if len(targets) > 4:
            if spatial.get("status") == "input_conflict":
                targets = []
            else:
                result["repair_plan"] = None
                result["repair_fallback"] = "full_frame_too_many_failed_targets"
                return result
        result["repair_plan"] = {
            "mode": ("input_conflict" if spatial.get("status") == "input_conflict" else
                     "local" if only_duplicates and repair.get('mode')!='reframe' else "reframe"),
            "target_ids": targets, "region": "重复道具所在区域" if only_duplicates else "人物与固定地标的空间关系",
            "change": ("核对原开场与落点的可兼容性。" if spatial.get("status") == "input_conflict" else
                       "仅保留原首帧指定位置的唯一实体，清除多余副本。" if only_duplicates else
                       "恢复原定地标归属与站位，不增加姿态或距离要求。"),
            "keep": "保留不受修正影响的身份、衣着与首帧时序。",
            "requirement_ids": list(dict.fromkeys([*(repair.get("requirement_ids") or []),
                *(row["requirement_id"] for row in spatial.get("violations") or []
                  if isinstance(row, dict) and row.get("requirement_id") in storyboard_requirements(metadata))])),
        }
    return result
