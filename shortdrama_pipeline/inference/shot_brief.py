"""Serialize shot-local facts; the LLM and its skill author the H3 prompt."""
from __future__ import annotations

import json
from typing import Any
from shortdrama_pipeline.planning.storyboard_composition import spatial_layout_contract


def parse_shot_brief(value: str) -> dict[str, Any] | None:
    """Recognize our data envelope, not words in a story or camera direction."""
    try:
        data = json.loads(value)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("format") == "h3_shot_facts" else None


def speech_segment_direction(direction: dict[str, Any], segment: dict[str, Any]) -> dict[str, Any]:
    """Preserve one shot's space while a single speaker performs each part."""
    index, count = int(segment["index"]), int(segment["count"])
    if not 0 <= index < count:
        raise ValueError("Invalid H3 speech-segment position")
    shot = dict(direction)
    shot["camera"] = {"anchor": "<Picture 1>", "locked": True}
    shot["speech_segment"] = {
        "index": index, "count": count,
        "continues_previous_segment": bool(index),
    }
    if index:
        # The first part may already have performed the full-shot opening event.
        shot.pop("event", None)
        shot.pop("performance", None)
        shot.pop("start_state", None)
        shot.pop("opening_frame", None)
        shot.pop("dialogue_entry", None)
        if isinstance(shot.get("spatial_layout"), dict):
            shot["spatial_layout"] = {key: value for key, value in shot["spatial_layout"].items()
                                      if key not in ("opening_positions", "moves")}
    if index < count - 1:
        shot.pop("ending_state", None)
        shot.pop("carry_to_next_shot", None)
        shot.pop("direct_reply_follows", None)
    return shot


def build_shot_brief(*, metadata: dict[str, Any], image_count: int,
                     audio_count: int, audio_speakers: list[Any],
                     duration: float, dialogue_pace: str = "natural",
                     fallback_action: str = "") -> str:
    cues = [c for c in metadata.get("subtitle_cues", [])
            if isinstance(c, dict) and str(c.get("text") or "").strip()]
    speakers = list(dict.fromkeys(str(c.get("speaker") or "").strip() for c in cues))
    bindings = {str(b.get("speaker") or "").strip(): b
                for b in metadata.get("speaking_subject_bindings", []) if isinstance(b, dict)}
    refs = [b for b in metadata.get("reference_bindings", []) if isinstance(b, dict)]
    opening = (metadata.get("visual_directive") or {}).get("opening_frame") or {}
    audio_only = set((metadata.get('visual_directive') or {}).get('audio_only_subject_ids', []))
    absent_at_start = set(opening.get("absent_subject_ids", []))
    pictures = {str(b.get("id") or ""): i
                for i, b in enumerate(refs, 2) if b.get("kind") == "subject" and i <= image_count}
    if len(refs) != image_count - 1:
        raise ValueError("H3 brief requires one binding per extra reference image")
    owners = [str(s).strip() for s in audio_speakers]
    if audio_count and (len(owners) != audio_count or owners != speakers):
        raise ValueError("H3 brief speaker/audio order mismatch")
    if not audio_count and owners:
        raise ValueError("H3 brief contains audio owners without audio files")
    visible = {str(s) for s in metadata.get("subject_ids", [])} - audio_only
    if metadata.get("strict_visible_reference_binding") and visible - pictures.keys():
        raise ValueError("H3 brief missing visible character identity reference")
    picture_facts = [{"reference": "<Picture 1>", "role": "opening_frame"}]
    uses_tail = metadata.get("uses_previous_clip_tail") is True
    if uses_tail:
        picture_facts[0]["source"] = "previous_clip_tail"
    for i, ref in enumerate(refs, 2):
        item = {"reference": f"<Picture {i}>", "kind": ref.get("kind", "visual"),
                "id": ref.get("id", "")}
        if ref.get("appears_after_opening"):
            item["appears_after_opening"] = True
        if ref.get('kind') == 'subject' and str(ref.get('id') or '') in audio_only:
            item['role'] = 'voice_identity_only_not_a_visible_body'
        picture_facts.append(item)
    subject_facts: list[dict[str, Any]] = []
    speaker_ids = {speaker: i for i, speaker in enumerate(speakers, 1)}
    subject_ids: dict[str, int] = {}
    for speaker, index in speaker_ids.items():
        b = bindings.get(speaker)
        if not b or b.get("is_embedded"):
            raise ValueError("H3 brief requires every dialogue speaker to have a planned identity")
        subject_id = str(b.get("subject_id") or "")
        is_audio_only = subject_id in audio_only
        if not is_audio_only and (not b.get('is_visible', True)
                                  or subject_id not in visible or subject_id not in pictures):
            raise ValueError("H3 brief speaker is missing its visible identity binding")
        if is_audio_only and subject_id not in pictures:
            raise ValueError('H3 audio-only speaker is missing its identity reference')
        subject_ids[subject_id] = index
        profile = b.get("voice_profile") or {}
        identity = {key: profile[key] for key in ("casting_en", "sound_en") if profile.get(key)}
        if not identity:
            identity = {key: profile[key] for key in ("voice_zh", "archetype_en", "pitch_en", "texture_en") if profile.get(key)}
        # Explicit age/gender metadata remains authoritative, without inferring it.
        for key in ("age", "gender"):
            if b.get(key):
                identity[key] = b[key]
        if not identity and b.get("voice"):
            identity["description"] = b["voice"]
        subject_facts.append({
            "subject": f"<Subject {index}>", "id": subject_id,
            "name": b.get("subject_name") or subject_id,
            "picture": f"<Picture {pictures[subject_id]}>", "voice_identity": identity,
        })
        if is_audio_only:
            subject_facts[-1]['visibility'] = 'audio_only_entire_shot'
    next_subject = len(subject_ids) + 1
    for subject_id, picture in pictures.items():
        if subject_id not in subject_ids:
            subject_ids[subject_id] = next_subject
            next_subject += 1
            subject_facts.append({
                "subject": f"<Subject {subject_ids[subject_id]}>", "id": subject_id,
                "name": next(ref.get("name") or subject_id for ref in refs
                             if ref.get("kind") == "subject" and str(ref.get("id") or "") == subject_id),
                "picture": f"<Picture {picture}>",
            })
    for item in subject_facts:
        item["present_at_start"] = item["id"] not in absent_at_start and item['id'] not in audio_only
    audio_facts = []
    for i, speaker in enumerate(owners, 1):
        sid = speaker_ids[speaker]
        audio_facts.append({"reference": f"<Audio {i}>", "role": "voice_timbre",
                            "speaker": f"<Subject {sid}> (S{sid})"})
    direction = metadata.get("i2v_direction_en") or {}
    shot = {key: direction[key] for key in ("event", "camera", "performance", "lighting", "ending_state")
            if direction.get(key)}
    if not shot.get("event"):
        shot["event"] = metadata.get("description") or fallback_action
    if not shot.get("camera") and metadata.get("camera"):
        shot["camera"] = metadata["camera"]
    visual = metadata.get("visual_directive") or {}
    opening_frame = visual.get("opening_frame")
    forms = visual.get("subject_forms") or {}
    for sid, form in forms.items():
        treatment = str(form.get("visual_treatment_en") or "").strip()
        if sid in subject_ids and sid not in audio_only and treatment:
            next(item for item in subject_facts if item["id"] == sid)["visual_treatment"] = treatment
    states = visual.get("performance_states")
    if isinstance(states, dict) and states.get("end_state"):
        shot["ending_state"] = states["end_state"]
        if metadata.get("description"):
            shot["event"] = metadata["description"]
        if states.get("start_state"):
            shot["start_state"] = states["start_state"]
    if metadata.get("ending_continuity"):
        shot["carry_to_next_shot"] = metadata["ending_continuity"]
    if cues and metadata.get("dialogue_entry"):
        shot["dialogue_entry"] = metadata["dialogue_entry"]
    if cues and metadata.get("direct_reply_follows"):
        shot["direct_reply_follows"] = True
    if isinstance(opening_frame, dict):
        if uses_tail:
            # The actual preceding video supplies visible state and framing.
            shot["opening_frame"] = {key: opening_frame[key]
                                     for key in ("subject_ids", "absent_subject_ids", "prop_ids")
                                     if key in opening_frame}
        else:
            # Rendering already belongs to the subject facts; send it only once.
            shot["opening_frame"] = {key: value for key, value in opening_frame.items()
                                     if key != "subject_forms"}
    for key in ("world_blocking", "blocking_change"):
        if key == "world_blocking" and isinstance(opening_frame, dict):
            shot["spatial_layout"] = spatial_layout_contract(visual)
            continue
        if key == "blocking_change" and shot.get("spatial_layout", {}).get("moves"):
            continue  # The structured endpoints already carry the same authored move.
        if visual.get(key):
            shot[key] = visual[key]
    segment = metadata.get("h3_speech_segment")
    if isinstance(segment, dict):
        shot = speech_segment_direction(shot, segment)
        if segment["index"]:
            # These refer to the full-shot opening, not this continuation's
            # actual first frame. Do not send contradictory time-zero facts.
            for item in subject_facts:
                item.pop("present_at_start", None)
            for item in picture_facts:
                item.pop("appears_after_opening", None)
    style = metadata.get("style_description_en") or metadata.get("style_description")
    if style:
        shot["style"] = style
    sound = metadata.get("sound_cue_en") or metadata.get("sound_cue")
    if sound:
        shot["sound"] = sound
    if metadata.get("dialogue_qa_retry_issues"):
        shot["previous_attempt_issues_to_correct"] = metadata["dialogue_qa_retry_issues"]
    if metadata.get("video_qa_retry"):
        shot["previous_video_review"] = metadata["video_qa_retry"]
    dialogue_facts = []
    for cue in cues:
        sid = speaker_ids[str(cue.get("speaker") or "").strip()]
        # Supply authored intentions, not mechanically generated pitch/energy curves.
        acting = {k: cue[k] for k in ("intent",) if cue.get(k)}
        perf = cue.get("performance") or {}
        acting.update({k: perf[k] for k in ("emotion_start", "emotion_turn", "emotion_end") if perf.get(k)})
        if not any(perf.get(k) for k in ("emotion_start", "emotion_turn", "emotion_end")):
            # Compact scene-first emotion is stored in performance_tags. Do not
            # silently discard it when no expanded delivery direction exists.
            delivery = [tag.strip() for tag in (cue.get("performance_tags") or [])
                        if isinstance(tag, str) and tag.strip()][:2]
            if delivery:
                acting["delivery"] = delivery
        language = {"en": "English", "zh": "Chinese"}.get(str(cue.get("language") or "zh").lower())
        label = f"[{language}] " if language else ""
        item = {"speaker": f"<Subject {sid}> (S{sid})",
                "block": f"<d>{label}{str(cue['text']).strip()}</d>"}
        if acting:
            item["acting"] = acting
        dialogue_facts.append(item)
    facts = {
        "format": "h3_shot_facts", "duration_seconds": duration,
        "pictures": picture_facts, "subjects": subject_facts, "audio": audio_facts,
        "shot": shot, "dialogue": dialogue_facts,
    }
    if dialogue_facts:
        facts["dialogue_pace"] = dialogue_pace
    return json.dumps(facts, ensure_ascii=False, indent=2)
