from __future__ import annotations

from collections import Counter, defaultdict

from shortdrama_pipeline.core.models import Shot, StoryPlan


def apply_storyboard_spatial_continuity(plan: StoryPlan) -> bool:
    """Expose production blocking to independently generated keyframes.

    Production enrichment already describes each shot's opening composition and
    ending state for video generation. Storyboard generation used to ignore
    those fields, so consecutive keyframes could independently mirror the cast
    or teleport a held prop. This deterministic pass preserves parallel image
    generation: no shot waits for the previous image.
    """

    changed = _apply_shared_character_blocking(plan)
    scene_blocking = _scene_blocking_contracts(plan)
    previous: Shot | None = None
    for shot in plan.shots:
        visual = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
        contract_version = str(visual.get("spatial_continuity_contract") or "")
        generated_contract = contract_version.startswith("axis180-") or contract_version.startswith(
            "world-blocking-"
        )
        existing = str(
            visual.get("visible_subject_positions")
            or visual.get("subject_positions")
            or ""
        ).strip()
        opening = _direction_text(shot, "composition") or str(shot.composition or "").strip()
        world_blocking = str(visual.get("world_blocking") or "").strip()
        blocking_change = str(visual.get("blocking_change") or "").strip()

        parts = [
            "空间优先级：世界坐标与固定地标高于机位构图；切镜不得瞬移",
        ]
        canonical = scene_blocking.get(str(shot.scene_id or ""), "")
        if canonical:
            parts.append(canonical)
        if world_blocking:
            parts.append(f"本镜世界站位={world_blocking}")
            if blocking_change:
                parts.append(f"本镜画内换位={blocking_change}")
            else:
                parts.append("未另列换位；以既定站位开始，允许在画内连续完成剧情动作所需的自然移动，不切镜瞬移")
        if existing and not generated_contract:
            parts.append(f"既定站位={existing}")
        if opening:
            parts.append(
                "机位取景=" + opening
                + "（其中 screen/frame left/right、foreground/background 只描述画框位置，"
                "不能覆盖世界站位或交换人物与固定地标的关系）"
            )

        bridge = _continuity_bridge(previous, shot)
        # Keep concrete incoming state separately from the generated prose so
        # compact image prompts do not discard an explicitly requested bridge.
        if str(visual.get("continuity_opening_state") or "") != bridge:
            if bridge:
                visual["continuity_opening_state"] = bridge
            else:
                visual.pop("continuity_opening_state", None)
            shot.visual_directive = visual
            changed = True
        if bridge:
            parts.append(f"上一镜结束状态={bridge}")
            parts.append("切入本镜时先继承该状态；若剧情要求换位，必须在画内连续完成，禁止切镜瞬移")
        else:
            parts.append("若本镜含换位动作，以既定空间关系为起点并在画内完成")

        value = "；".join(part.rstrip("；") for part in parts if part).strip("；")
        if value and value != existing:
            visual["visible_subject_positions"] = value
            visual["spatial_continuity_contract"] = "world-blocking-v3"
            shot.visual_directive = visual
            changed = True
        previous = shot
    return changed


def _apply_shared_character_blocking(plan: StoryPlan) -> bool:
    """Project one scene-level staging plan, never independently invent seats.

    Changes are explicit planner-authored events, not keyword guesses. They
    take effect after their shot. No previous image is required, so boards can
    still be generated concurrently. Legacy plans without a shared scene
    declaration keep their existing per-shot state until replanned: freezing
    their first shot could erase a legitimate later entrance or sit-down.
    """
    initial = {
        scene.id: str((scene.visual_spec or {}).get("character_blocking") or "").strip()
        for scene in plan.scenes
    }
    changes: dict[str, list[str]] = defaultdict(list)
    changed = False
    for shot in plan.shots:
        base = initial.get(shot.scene_id, "")
        if not base:
            continue
        visual = dict(shot.visual_directive or {})
        if isinstance(visual.get("spatial_state"), dict) and visual["spatial_state"].get("version") == 1:
            # New compiler plans already carry exact inherited positions and
            # per-shot poses. Do not overwrite them with legacy prose history.
            if visual.get("scene_blocking") != base:
                visual["scene_blocking"] = base
                shot.visual_directive = visual
                changed = True
            continue
        state = base
        if changes[shot.scene_id]:
            state += "；此前已在画内完成的位移（后发生者优先）=" + "；".join(changes[shot.scene_id])
        if visual.get("world_blocking") != state or visual.get("scene_blocking") != base:
            visual["scene_blocking"] = base
            visual["world_blocking"] = state
            shot.visual_directive = visual
            changed = True
        move = str(visual.get("blocking_change") or "").strip()
        if move:
            changes[shot.scene_id].append(f"{shot.id}: {move}")
    return changed


def _scene_blocking_contracts(plan: StoryPlan) -> dict[str, str]:
    """Return one deterministic blocking/eyeline map for each scene.

    This uses only the immutable plan, so independently generated keyframes
    share one axis without introducing a previous-image dependency.
    """

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    first_seen: dict[str, dict[str, int]] = defaultdict(dict)
    for index, shot in enumerate(plan.shots):
        scene_id = str(shot.scene_id or "").strip()
        if not scene_id:
            continue
        for raw_subject_id in shot.subjects:
            subject_id = str(raw_subject_id or "").strip()
            if not subject_id:
                continue
            counts[scene_id][subject_id] += 1
            first_seen[scene_id].setdefault(subject_id, index)

    names = {
        str(subject.id): str(subject.name or subject.id)
        for subject in plan.subjects
        if str(subject.id or "").strip()
    }
    scene_layouts = {
        str(scene.id): str((scene.visual_spec or {}).get("space_layout") or "").strip()
        for scene in plan.scenes
        if str(scene.id or "").strip()
    }
    scene_staging = {
        scene.id: str((scene.visual_spec or {}).get("character_blocking") or "").strip()
        for scene in plan.scenes
    }
    contracts: dict[str, str] = {}
    for scene_id, frequency in counts.items():
        ordered = sorted(
            frequency,
            key=lambda subject_id: (
                -frequency[subject_id],
                first_seen[scene_id].get(subject_id, 10**9),
                subject_id,
            ),
        )
        if not ordered:
            continue
        clauses: list[str] = []
        layout = scene_layouts.get(scene_id, "")
        if layout:
            clauses.append(f"固定场景拓扑={layout}")
        if scene_staging.get(scene_id):
            contracts[scene_id] = "场景初始站位=" + scene_staging[scene_id]
            continue
        left = ordered[0]
        clauses.append(
            f"subject:{left}（{names.get(left, left)}）使用稳定轴位A"
        )
        if len(ordered) >= 2:
            right = ordered[1]
            clauses.append(
                f"subject:{right}（{names.get(right, right)}）使用稳定轴位B"
            )
        for subject_id in ordered[2:5]:
            clauses.append(
                f"subject:{subject_id}（{names.get(subject_id, subject_id)}）使用独立稳定轴位"
            )
        clauses.append(
            "A/B 是世界中的稳定关系而非画面左右；正反打可改变画框左右，"
            "但目光、固定地标、岗位、距离和世界位置不变；仅明确走位可画内移动"
        )
        contracts[scene_id] = "场景空间圣经=" + "；".join(clauses)
    return contracts


def _direction_text(shot: Shot, key: str) -> str:
    direction = shot.i2v_direction_en if isinstance(shot.i2v_direction_en, dict) else {}
    return str(direction.get(key) or "").strip()


def _continuity_bridge(previous: Shot | None, current: Shot) -> str:
    if previous is None or previous.scene_id != current.scene_id:
        return ""
    visual = (
        current.visual_directive
        if isinstance(current.visual_directive, dict)
        else {}
    )
    requested = visual.get("continuity_from_previous", False)
    if isinstance(requested, str):
        requested = requested.strip().lower() in {"1", "true", "yes", "on"}
    if requested is not True:
        # Shared cast or location alone does not require reproducing the prior
        # frame's exact hand/prop state. Keep the 180-degree blocking contract,
        # but let independently generated keyframes depict their own event.
        return ""
    if not _shares_visible_state(previous, current):
        return ""
    return _direction_text(previous, "ending_state") or str(previous.description or "").strip()


def _shares_visible_state(previous: Shot, current: Shot) -> bool:
    previous_subjects = {str(value).strip() for value in previous.subjects if str(value).strip()}
    current_subjects = {str(value).strip() for value in current.subjects if str(value).strip()}
    previous_props = {str(value).strip() for value in previous.props if str(value).strip()}
    current_props = {str(value).strip() for value in current.props if str(value).strip()}
    return bool(previous_subjects & current_subjects or previous_props & current_props)
