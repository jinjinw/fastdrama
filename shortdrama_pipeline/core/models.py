from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class DialogueLine:
    speaker: str
    text: str
    voice: str = ""
    voice_en: str = ""
    text_en: str = ""
    delivery: str = "dialogue"
    intent: str = ""
    performance_tags: list[str] = field(default_factory=list)
    performance: dict[str, Any] = field(default_factory=dict)
    # Original speech stays in text. These optional fields carry subtitle
    # translation and an explicitly preserved language override, not new speech.
    text_zh: str = ""
    spoken_language: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DialogueLine":
        performance_tags = _string_list(
            data.get("performance_tags")
            or data.get("emotion_tags")
            or data.get("delivery_tags")
            or []
        )
        compact_emotion = str(data.get("emotion") or "").strip()
        if compact_emotion and not performance_tags:
            performance_tags = [compact_emotion]
        return cls(
            speaker=str(data.get("speaker", "")).strip(),
            text=str(data.get("text", "")).strip(),
            voice=str(data.get("voice", "")).strip(),
            voice_en=str(data.get("voice_en", "")).strip(),
            text_en=str(
                data.get("text_en")
                or data.get("english_text")
                or data.get("subtitle_en")
                or data.get("caption_en")
                or ""
            ).strip(),
            delivery=str(
                data.get("delivery")
                or data.get("delivery_type")
                or data.get("mode")
                or "dialogue"
            ).strip().lower()
            or "dialogue",
            intent=str(data.get("intent") or data.get("dramatic_function") or "").strip(),
            performance_tags=performance_tags,
            performance=_clean_mapping(
                data.get("performance")
                or data.get("performance_direction")
                or data.get("delivery_curve")
                or {}
            ),
            text_zh=str(data.get("text_zh") or "").strip(),
            spoken_language=str(data.get("spoken_language") or "").strip().lower(),
        )


def spoken_dialogue_text(line: Any, default_language: str = "zh") -> str:
    """Keep explicitly authored foreign/code-switched speech in its own language.

    Legacy bilingual plans still select text_en for an English deployment.
    """
    original = str(getattr(line, "text", "") or "").strip()
    if str(getattr(line, "spoken_language", "") or "").strip():
        return original
    if default_language == "en":
        return str(getattr(line, "text_en", "") or "").strip() or original
    return original


def dialogue_chinese_caption(line: Any) -> str:
    translated = str(getattr(line, "text_zh", "") or "").strip()
    return translated or str(getattr(line, "text", "") or "").strip()


def spoken_dialogue_language(line: Any, default_language: str = "zh") -> str:
    explicit = str(getattr(line, "spoken_language", "") or "").strip().lower()
    if explicit:
        return explicit
    # Do not assert that a legacy code-switched line is entirely Mandarin.
    # This is a script-presence guard, not a guess at the foreign language.
    text = spoken_dialogue_text(line, default_language)
    if default_language == "zh" and re.search(r"[A-Za-z]", text):
        return "auto"
    return default_language


@dataclass(slots=True)
class MontageBeat:
    id: str
    description: str
    subjects: list[str] = field(default_factory=list)
    props: list[str] = field(default_factory=list)
    composition: str = ""
    emphasis: str = ""
    image_prompt: str = ""
    duration_weight: float = 1.0
    motion_style: str = ""
    transition: str = "cut"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MontageBeat":
        try:
            duration_weight = float(data.get("duration_weight", 1.0))
        except (TypeError, ValueError):
            duration_weight = 1.0
        return cls(
            id=str(data.get("id") or "").strip(),
            description=str(data.get("description") or data.get("visible_event") or "").strip(),
            subjects=_string_list(data.get("subjects", data.get("visible_subject_ids", []))),
            props=_string_list(data.get("props", data.get("visible_prop_ids", []))),
            composition=str(data.get("composition") or "").strip(),
            emphasis=str(data.get("emphasis") or data.get("narration_anchor") or "").strip(),
            image_prompt=str(data.get("image_prompt") or "").strip(),
            duration_weight=max(0.2, duration_weight),
            motion_style=str(data.get("motion_style") or "").strip().lower(),
            transition=str(data.get("transition") or "cut").strip().lower() or "cut",
        )


@dataclass(slots=True)
class ArtStyle:
    base_style: str
    visual_description: str
    prompt_prefix: str
    i2v_description_en: str = ""
    negative_prompt: str = ""
    aspect_ratio: str = "16:9"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArtStyle":
        return cls(
            base_style=str(data.get("base_style", "")).strip(),
            visual_description=str(data.get("visual_description", "")).strip(),
            i2v_description_en=str(data.get("i2v_description_en", "")).strip(),
            prompt_prefix=str(data.get("prompt_prefix", "")).strip(),
            negative_prompt=str(data.get("negative_prompt", "")).strip(),
            aspect_ratio=str(data.get("aspect_ratio", "16:9")).strip() or "16:9",
        )


@dataclass(slots=True)
class Subject:
    id: str
    name: str
    role: str
    description: str
    prompt: str = ""
    visual_spec: dict[str, Any] = field(default_factory=dict)
    reference_images: list[str] = field(default_factory=list)
    voice_profile: dict[str, Any] = field(default_factory=dict)
    image_prompt: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Subject":
        role = str(data.get("role") or data.get("description") or "").strip()
        visual_spec = data.get("visual_spec")
        if not isinstance(visual_spec, dict):
            visual_spec = {
                "form": data.get("form") or data.get("visual_form") or data.get("entity_form"),
                "gender": data.get("gender") or data.get("gender_presentation"),
                "voice_gender": data.get("voice_gender"),
                "casting_origin": data.get("casting_origin") or data.get("identity_source"),
                "appearance": data.get("appearance"),
                "image_description_zh": data.get("image_description_zh"),
                "age_en": data.get("age_en"),
                "identity_id": data.get("identity_id"),
                "manifestation": data.get("manifestation"),
                "visual_treatment_en": data.get("visual_treatment_en"),
                "wardrobe": data.get("wardrobe"),
                "features": data.get("features"),
            }
        else:
            # Compact model outputs sometimes keep one casting field at the
            # subject level while putting the rest under visual_spec. Merge
            # only missing values so an explicit nested contract remains
            # authoritative and does not trigger a costly full-plan retry.
            visual_spec = dict(visual_spec)
            for field, aliases in {
                "form": ("form", "visual_form", "entity_form"),
                "gender": ("gender", "gender_presentation"),
                "voice_gender": ("voice_gender",),
                "casting_origin": ("casting_origin", "identity_source"),
                "appearance": ("appearance",),
                "image_description_zh": ("image_description_zh",),
                "age_en": ("age_en",),
                "identity_id": ("identity_id",),
                "manifestation": ("manifestation",),
                "visual_treatment_en": ("visual_treatment_en",),
                "wardrobe": ("wardrobe",),
                "features": ("features",),
            }.items():
                if visual_spec.get(field) not in (None, ""):
                    continue
                for alias in aliases:
                    if data.get(alias) not in (None, ""):
                        visual_spec[field] = data[alias]
                        break
        voice_profile = data.get("voice_profile") if isinstance(data.get("voice_profile"), dict) else {}
        compact_voice = str(data.get("voice") or data.get("voice_zh") or "").strip()
        if compact_voice and not str(voice_profile.get("voice_zh") or "").strip():
            voice_profile = {**voice_profile, "voice_zh": compact_voice}
        return cls(
            id=str(data.get("id", "")).strip(),
            name=str(data.get("name", "")).strip(),
            role=role,
            description=str(data.get("description") or role).strip(),
            prompt=str(data.get("prompt", "")).strip(),
            visual_spec=_compact_subject_visual_spec(visual_spec),
            voice_profile=_compact_subject_voice_profile(voice_profile),
            reference_images=_string_list(data.get("reference_images", data.get("references", []))),
            image_prompt=str(data.get('image_prompt') or '').strip(),
        )


@dataclass(slots=True)
class PropAsset:
    id: str
    name: str
    role: str
    description: str
    prompt: str = ""
    visual_spec: dict[str, Any] = field(default_factory=dict)
    reference_images: list[str] = field(default_factory=list)
    image_prompt: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PropAsset":
        role_parts = []
        for value in (data.get("role"), data.get("description")):
            text = str(value or "").strip()
            if text and text not in role_parts:
                role_parts.append(text)
        appearance = str(data.get("appearance") or "").strip()
        visual_spec = data.get("visual_spec") if isinstance(data.get("visual_spec"), dict) else {}
        reference_views = data.get("reference_views", visual_spec.get("reference_views"))
        reference_pose = data.get("reference_pose", visual_spec.get("reference_pose"))
        if appearance:
            visual_spec = {"appearance": appearance}
        compact_visual = _compact_prop_visual_spec(visual_spec)
        if reference_pose is not None:
            if not isinstance(reference_pose, str) or not 1 <= len(reference_pose.strip()) <= 80:
                raise ValueError("prop.reference_pose must be a short nonempty display posture")
            compact_visual["reference_pose"] = reference_pose.strip()
        if reference_views is not None:
            if (not isinstance(reference_views, list) or len(reference_views) != 6
                    or any(not isinstance(view, str) or not view.strip() for view in reference_views)):
                raise ValueError("prop.reference_views must contain six nonempty view descriptions")
            compact_visual["reference_views"] = [view.strip() for view in reference_views]
        return cls(
            id=str(data.get("id", "")).strip(),
            name=str(data.get("name", "")).strip(),
            role="；".join(role_parts),
            description="；".join(role_parts),
            prompt=str(data.get("prompt", "")).strip(),
            visual_spec=compact_visual,
            reference_images=_string_list(data.get("reference_images", data.get("references", []))),
            image_prompt=str(data.get('image_prompt') or '').strip(),
        )


@dataclass(slots=True)
class SceneAsset:
    id: str
    name: str
    location: str
    time_of_day: str
    description: str
    prompt: str = ""
    visual_spec: dict[str, Any] = field(default_factory=dict)
    reference_images: list[str] = field(default_factory=list)
    image_prompt: str = ""
    user_requirement_ids: list[str] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneAsset":
        user_requirement_ids = data.get('user_requirement_ids')
        if user_requirement_ids is not None:
            if (not isinstance(user_requirement_ids, list)
                    or any(not isinstance(value, str) or not value.strip() for value in user_requirement_ids)
                    or len(set(user_requirement_ids)) != len(user_requirement_ids)):
                raise ValueError('scene.user_requirement_ids must be unique nonempty IDs')
            user_requirement_ids = list(user_requirement_ids)
        visual_spec = _clean_mapping(data.get("visual_spec", {}))
        if str(data.get("layout") or "").strip():
            visual_spec["space_layout"] = str(data.get("layout") or "").strip()
        if str(data.get("atmosphere") or "").strip():
            visual_spec["atmosphere"] = str(data.get("atmosphere") or "").strip()
        if str(data.get("blocking") or "").strip():
            visual_spec["character_blocking"] = str(data["blocking"]).strip()
        for key in ("referenced_prop_ids", "fixed_prop_identity_anchors", "independent_prop_ids"):
            if data.get(key) not in (None, "", [], {}):
                visual_spec[key] = data[key]
        description, layout, atmosphere, relations = _compact_scene_contract(
            location=data.get("location"),
            time_of_day=data.get("time_of_day"),
            description=data.get("description"),
            visual_spec=visual_spec,
        )
        compact_visual = _nonempty_mapping({"space_layout": layout, "atmosphere": atmosphere})
        compact_visual.update(relations)
        reference_views = data.get("reference_views", visual_spec.get("reference_views"))
        reference_state = data.get('reference_state', visual_spec.get('reference_state'))
        if reference_state is not None:
            if not isinstance(reference_state, str) or not 1 <= len(reference_state.strip()) <= 80:
                raise ValueError('scene.reference_state must contain 1–80 characters')
            compact_visual['reference_state'] = reference_state.strip()
        if reference_views is not None:
            if (not isinstance(reference_views, list) or len(reference_views) != 4
                    or any(not isinstance(view, str) or not view.strip() for view in reference_views)):
                raise ValueError("scene.reference_views must contain four nonempty camera directions")
            compact_visual["reference_views"] = [view.strip() for view in reference_views]
        return cls(
            id=str(data.get("id", "")).strip(),
            name=str(data.get("name", "")).strip(),
            location="",
            time_of_day="",
            description=description,
            prompt=str(data.get("prompt", "")).strip(),
            visual_spec=compact_visual,
            reference_images=_string_list(data.get("reference_images", data.get("references", []))),
            image_prompt=str(data.get('image_prompt') or '').strip(),
            user_requirement_ids=user_requirement_ids,
        )


@dataclass(slots=True)
class Shot:
    id: str
    act: str
    scene_id: str
    title: str
    description: str
    composition: str
    camera: str
    narration: str = ""
    narration_en: str = ""
    perspective: str = ""
    subjects: list[str] = field(default_factory=list)
    props: list[str] = field(default_factory=list)
    dialogues: list[DialogueLine] = field(default_factory=list)
    image_prompt: str = ""
    video_prompt: str = ""
    duration_seconds: float = 4.0
    action_duration_seconds: float = 0.0
    frame_type: str = "normal"
    visual_directive: dict[str, Any] = field(default_factory=dict)
    i2v_direction_en: dict[str, Any] = field(default_factory=dict)
    transition_to_next: dict[str, Any] = field(default_factory=dict)
    narration_delivery: list[str] = field(default_factory=list)
    music_cue: dict[str, Any] = field(default_factory=dict)
    sound_cue: dict[str, Any] = field(default_factory=dict)
    sound_cue_en: dict[str, Any] = field(default_factory=dict)
    dialogue_continuity: dict[str, Any] = field(default_factory=dict)
    editorial_beat: dict[str, Any] = field(default_factory=dict)
    montage_beats: list[MontageBeat] = field(default_factory=list)
    reference_images: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Shot":
        visual_directive = _clean_mapping(data.get("visual_directive", {}))
        for spatial_key in ("world_blocking", "blocking_change"):
            if spatial_key in data:
                visual_directive[spatial_key] = str(data.get(spatial_key) or "").strip()
        return cls(
            id=str(data.get("id", "")).strip(),
            act=str(data.get("act", "")).strip(),
            scene_id=str(data.get("scene_id", "")).strip(),
            title=str(data.get("title", "")).strip(),
            description=str(data.get("description", "")).strip(),
            narration=str(
                data.get("narration")
                or data.get("subtitle")
                or data.get("voiceover")
                or data.get("voice_over")
                or ""
            ).strip(),
            narration_en=str(
                data.get("narration_en")
                or data.get("subtitle_en")
                or data.get("voiceover_en")
                or data.get("caption_en")
                or data.get("english_narration")
                or ""
            ).strip(),
            perspective=str(
                data.get("perspective")
                or data.get("camera_perspective")
                or data.get("viewpoint")
                or ""
            ).strip(),
            composition=str(data.get("composition", "")).strip(),
            camera=str(data.get("camera", "")).strip(),
            subjects=[str(x).strip() for x in data.get("subjects", []) if str(x).strip()],
            props=[str(x).strip() for x in data.get("props", []) if str(x).strip()],
            dialogues=[
                DialogueLine.from_dict(x)
                for x in data.get("dialogues", [])
                if isinstance(x, dict)
            ],
            image_prompt=str(data.get("image_prompt", "")).strip(),
            video_prompt=str(data.get("video_prompt", "")).strip(),
            duration_seconds=float(data.get("duration_seconds", 4.0)),
            action_duration_seconds=float(data.get("action_duration_seconds", 0.0)),
            frame_type=str(data.get("frame_type", "normal")).strip() or "normal",
            visual_directive=visual_directive,
            i2v_direction_en=_clean_mapping(data.get("i2v_direction_en", {})),
            transition_to_next=_clean_mapping(data.get("transition_to_next", {})),
            narration_delivery=_string_list(data.get("narration_delivery", data.get("delivery_tags", []))),
            music_cue=_clean_mapping(data.get("music_cue", {})),
            sound_cue=_clean_mapping(data.get("sound_cue", data.get("sound_design", {}))),
            sound_cue_en=_clean_mapping(data.get("sound_cue_en", {})),
            dialogue_continuity=_clean_mapping(data.get("dialogue_continuity", {})),
            editorial_beat=_clean_mapping(data.get("editorial_beat", {})),
            montage_beats=[
                MontageBeat.from_dict(item)
                for item in data.get("montage_beats", data.get("visual_beats", []))
                if isinstance(item, dict)
            ],
            reference_images=_string_list(data.get("reference_images", data.get("references", []))),
        )


def is_nonverbal_insert_shot(shot: Shot) -> bool:
    """Allow a brief, intentional visual beat without inventing speech.

    Subjectless prop/evidence inserts remain backwards compatible. A visible
    character may also hold a silent reaction beat, but only when the planner
    explicitly marks it as nonverbal. This keeps an accidentally empty
    dialogue array from silently passing native-dialogue validation.
    """
    has_spoken_content = bool(
        str(shot.narration or "").strip()
        or any(str(line.text or line.text_en or "").strip() for line in shot.dialogues)
    )
    frame_type = str(shot.frame_type or "").strip().casefold().replace("-", "_")
    explicitly_nonverbal = frame_type in {
        "nonverbal",
        "nonverbal_insert",
        "silent_reaction",
        "visual_insert",
    }
    subjectless_insert = not shot.subjects and bool(
        shot.props or str(shot.description or "").strip()
    )
    return bool(
        not has_spoken_content
        and (explicitly_nonverbal or (subjectless_insert and float(shot.duration_seconds or 0.0) <= 4.5))
        and str(shot.description or "").strip()
    )


@dataclass(slots=True)
class IntroBeat:
    id: str
    visual: str
    action: str
    visual_en: str = ""
    action_en: str = ""
    sound: str = ""
    sound_en: str = ""
    image_prompt: str = ""
    anchor_shot_id: str = ""
    duration_seconds: float = 3.5
    transition: str = "cut"
    subject_ids: list[str] = field(default_factory=list)
    action_subject_id: str = ""
    action_prop_ids: list[str] = field(default_factory=list)
    prop_holders: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IntroBeat":
        try:
            duration = float(data.get("duration_seconds", 3.5))
        except (TypeError, ValueError):
            duration = 3.5
        return cls(
            id=str(data.get("id") or "").strip(),
            visual=str(data.get("visual") or data.get("description") or "").strip(),
            action=str(data.get("action") or data.get("motion") or "").strip(),
            visual_en=str(data.get("visual_en") or "").strip(),
            action_en=str(data.get("action_en") or "").strip(),
            sound=str(data.get("sound") or "").strip(),
            sound_en=str(data.get("sound_en") or "").strip(),
            image_prompt=str(data.get("image_prompt") or "").strip(),
            anchor_shot_id=str(data.get("anchor_shot_id") or data.get("shot_id") or "").strip(),
            duration_seconds=max(1.5, min(6.0, duration)),
            transition=str(data.get("transition") or "cut").strip().lower() or "cut",
            subject_ids=list(data.get("subject_ids") or []),
            action_subject_id=str(data.get("action_subject_id") or "").strip(),
            action_prop_ids=list(data.get("action_prop_ids") or []),
            prop_holders=dict(data.get("prop_holders") or {}),
        )


@dataclass(slots=True)
class IntroPlan:
    narration: str = ""
    narration_en: str = ""
    hook: str = ""
    cover_title: str = ""
    cover_support_action: str = ""
    cold_open_shot_id: str = ""
    cold_open_action: str = ""
    cold_open_action_en: str = ""
    cold_open_sound: str = ""
    cold_open_sound_en: str = ""
    beats: list[IntroBeat] = field(default_factory=list)
    beats_edited: bool = False
    flashback_shot_ids: list[str] = field(default_factory=list)
    ending_on_cover: bool = True
    cover_image_prompt: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "IntroPlan":
        if not isinstance(data, dict):
            data = {}
        intro = cls(
            narration=str(data.get("narration") or data.get("voiceover") or data.get("subtitle") or "").strip(),
            narration_en=str(
                data.get("narration_en")
                or data.get("voiceover_en")
                or data.get("subtitle_en")
                or data.get("caption_en")
                or ""
            ).strip(),
            hook=str(data.get("hook") or "").strip(),
            cover_title=str(data.get("cover_title") or data.get("title") or "").strip(),
            cover_image_prompt=str(data.get('cover_image_prompt') or '').strip(),
            cover_support_action=str(data.get("cover_support_action") or "").strip(),
            cold_open_shot_id=str(data.get("cold_open_shot_id") or "").strip(),
            cold_open_action=str(data.get("cold_open_action") or "").strip(),
            cold_open_action_en=str(data.get("cold_open_action_en") or "").strip(),
            cold_open_sound=str(data.get("cold_open_sound") or "").strip(),
            cold_open_sound_en=str(data.get("cold_open_sound_en") or "").strip(),
            beats=[
                IntroBeat.from_dict(item)
                for item in data.get("beats", data.get("dynamic_beats", []))
                if isinstance(item, dict)
            ],
            beats_edited=data.get("beats_edited") is True,
            flashback_shot_ids=_string_list(data.get("flashback_shot_ids", data.get("keyframe_shot_ids", []))),
            ending_on_cover=bool(data.get("ending_on_cover", True)),
        )
        legacy_keys = {
            "cold_open_shot_id",
            "cold_open_action",
            "cold_open_action_en",
            "cold_open_sound",
            "cold_open_sound_en",
            "flashback_shot_ids",
            "keyframe_shot_ids",
        }
        if intro.beats_edited or not any(key in data for key in legacy_keys):
            intro.sync_derived_fields()
        return intro

    def sync_derived_fields(self) -> None:
        """Keep legacy intro fields aligned with beats for runtime consumers."""
        if not self.beats and not self.beats_edited:
            return
        anchors: list[str] = []
        for beat in self.beats:
            shot_id = str(beat.anchor_shot_id or "").strip()
            if shot_id and shot_id not in anchors:
                anchors.append(shot_id)
        self.flashback_shot_ids = anchors
        first = self.beats[0] if self.beats else None
        self.cold_open_shot_id = first.anchor_shot_id if first else ""
        self.cold_open_action = first.action if first else ""
        self.cold_open_action_en = first.action_en if first else ""
        self.cold_open_sound = first.sound if first else ""
        self.cold_open_sound_en = first.sound_en if first else ""


@dataclass(slots=True)
class StoryPlan:
    title: str
    request: str
    summary: str
    highlights: list[str]
    art_style: ArtStyle
    subjects: list[Subject]
    props: list[PropAsset]
    scenes: list[SceneAsset]
    shots: list[Shot]
    narration_voice: str = ""
    narration_style: dict[str, Any] = field(default_factory=dict)
    narration_arc: dict[str, Any] = field(default_factory=dict)
    perspective_plan: dict[str, Any] = field(default_factory=dict)
    dialogue_strategy: dict[str, Any] = field(default_factory=dict)
    subtitle_language: str = "zh"
    voiceover_language: str = "zh"
    original_request: str = ""
    intro: IntroPlan = field(default_factory=IntroPlan)
    reference_images: list[str] = field(default_factory=list)
    creative_skills: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, resolve_asset_aliases: bool = True) -> "StoryPlan":
        voice_cast = data.get("voice_cast") if isinstance(data.get("voice_cast"), dict) else {}
        generation_overrides = (
            data.get("character_generation_overrides")
            if isinstance(data.get("character_generation_overrides"), dict)
            else {}
        )
        prop_generation_overrides = (
            data.get("prop_generation_overrides")
            if isinstance(data.get("prop_generation_overrides"), dict)
            else {}
        )
        scene_generation_overrides = (
            data.get("scene_generation_overrides")
            if isinstance(data.get("scene_generation_overrides"), dict)
            else {}
        )
        subjects = []
        for raw_subject in data.get("subjects", []):
            if not isinstance(raw_subject, dict):
                continue
            subject_data = dict(raw_subject)
            subject_id = str(subject_data.get("id") or "").strip()
            if not subject_data.get("voice_profile") and isinstance(voice_cast.get(subject_id), dict):
                subject_data["voice_profile"] = voice_cast[subject_id]
            override = generation_overrides.get(subject_id)
            if not subject_data.get("prompt") and isinstance(override, dict):
                subject_data["prompt"] = override.get("extra_prompt") or override.get("prompt") or ""
            subjects.append(Subject.from_dict(subject_data))
        scenes = []
        for raw_scene in data.get("scenes", []):
            if not isinstance(raw_scene, dict):
                continue
            scene_data = dict(raw_scene)
            scene_id = str(scene_data.get("id") or "").strip()
            override = scene_generation_overrides.get(scene_id)
            if isinstance(override, dict):
                if not scene_data.get("prompt"):
                    scene_data["prompt"] = override.get("extra_prompt") or override.get("prompt") or ""
                for key in ("referenced_prop_ids", "fixed_prop_identity_anchors", "independent_prop_ids", "reference_views", "reference_state"):
                    if scene_data.get(key) in (None, "", [], {}) and override.get(key) not in (None, "", [], {}):
                        scene_data[key] = override[key]
            scenes.append(SceneAsset.from_dict(scene_data))
        props = []
        for raw_prop in data.get("props", []):
            if not isinstance(raw_prop, dict):
                continue
            prop_data = dict(raw_prop)
            prop_id = str(prop_data.get("id") or "").strip()
            override = prop_generation_overrides.get(prop_id)
            if not prop_data.get("prompt") and isinstance(override, dict):
                prop_data["prompt"] = override.get("extra_prompt") or override.get("prompt") or ""
            props.append(PropAsset.from_dict(prop_data))
        shots = [
            Shot.from_dict(x)
            for x in data.get("shots", [])
            if isinstance(x, dict)
        ]
        _normalize_ids(subjects, props, scenes, shots, resolve_asset_aliases=resolve_asset_aliases)
        _repair_visible_interlocutor_subjects(subjects, shots)
        _deduplicate_exact_scenes(scenes, shots)
        return cls(
            title=str(data.get("title", "")).strip(),
            request=str(data.get("request", "")).strip(),
            original_request=str(
                data.get("original_request")
                or data.get("raw_user_request")
                or data.get("user_request")
                or data.get("request", "")
            ).strip(),
            summary=str(data.get("summary", "")).strip(),
            highlights=[str(x).strip() for x in data.get("highlights", []) if str(x).strip()],
            art_style=ArtStyle.from_dict(data.get("art_style", {})),
            subjects=subjects,
            props=props,
            scenes=scenes,
            shots=shots,
            narration_voice=str(data.get("narration_voice", data.get("tts_voice", ""))).strip(),
            narration_style=_clean_mapping(data.get("narration_style", {})),
            narration_arc=_clean_mapping(data.get("narration_arc", {})),
            perspective_plan=_clean_mapping(data.get("perspective_plan", data.get("viewpoint_plan", {}))),
            dialogue_strategy=_clean_mapping(data.get("dialogue_strategy", {})),
            subtitle_language=_normalize_language(data.get("subtitle_language") or data.get("caption_language") or "zh"),
            voiceover_language=_normalize_language(
                data.get("voiceover_language")
                or data.get("tts_language")
                or data.get("subtitle_language")
                or data.get("caption_language")
                or "zh"
            ),
            intro=IntroPlan.from_dict(data.get("intro", {})),
            reference_images=_string_list(data.get("reference_images", data.get("style_reference_images", []))),
            creative_skills=[
                _clean_mapping(item)
                for item in data.get("creative_skills", [])
                if isinstance(item, dict) and str(item.get("name") or item.get("id") or "").strip()
            ],
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["subjects"] = [_subject_payload(subject) for subject in self.subjects]
        payload["props"] = [_prop_payload(prop) for prop in self.props]
        payload["scenes"] = [_scene_payload(scene) for scene in self.scenes]
        voice_cast = {
            subject.id: _compact_subject_voice_profile(subject.voice_profile)
            for subject in self.subjects
            if subject.id and subject.voice_profile
        }
        if voice_cast:
            payload["voice_cast"] = voice_cast
        generation_overrides = {
            subject.id: {"extra_prompt": subject.prompt}
            for subject in self.subjects
            if subject.id and subject.prompt
        }
        if generation_overrides:
            payload["character_generation_overrides"] = generation_overrides
        prop_generation_overrides = {
            prop.id: {"extra_prompt": prop.prompt}
            for prop in self.props
            if prop.id and prop.prompt
        }
        if prop_generation_overrides:
            payload["prop_generation_overrides"] = prop_generation_overrides
        scene_generation_overrides: dict[str, dict[str, Any]] = {}
        for scene in self.scenes:
            override: dict[str, Any] = {}
            if scene.prompt:
                override["extra_prompt"] = scene.prompt
            for key in ("referenced_prop_ids", "fixed_prop_identity_anchors", "independent_prop_ids", "reference_views", "reference_state"):
                value = scene.visual_spec.get(key) if isinstance(scene.visual_spec, dict) else None
                if value not in (None, "", [], {}):
                    override[key] = value
            if scene.id and override:
                scene_generation_overrides[scene.id] = override
        if scene_generation_overrides:
            payload["scene_generation_overrides"] = scene_generation_overrides
        intro = payload.get("intro")
        if isinstance(intro, dict) and intro.get("beats"):
            for key in (
                "cold_open_shot_id",
                "cold_open_action",
                "cold_open_action_en",
                "cold_open_sound",
                "cold_open_sound_en",
                "flashback_shot_ids",
            ):
                intro.pop(key, None)
        return payload

    def to_core_dict(self, *, include_editable_fields: bool = True) -> dict[str, Any]:
        """Persist the authored plan, or project its smaller inputs for enrichment."""
        art_style = {
            "base_style": self.art_style.base_style,
            "visual_description": self.art_style.visual_description,
            "aspect_ratio": self.art_style.aspect_ratio,
        }
        intro = {
            "cover_title": self.intro.cover_title,
            "cover_image_prompt": self.intro.cover_image_prompt,
            "hook": self.intro.hook,
            "narration": self.intro.narration,
        }
        # Detailed beats may be explicitly edited in the UI. Once authored,
        # they are part of the editable contract, not disposable enrichment.
        if self.intro.beats:
            intro["beats"] = [asdict(beat) for beat in self.intro.beats]
        if include_editable_fields:
            art_style.update(prompt_prefix=self.art_style.prompt_prefix, negative_prompt=self.art_style.negative_prompt)
            intro.update(narration_en=self.intro.narration_en, cover_support_action=self.intro.cover_support_action)
            if not self.intro.beats:
                intro.update(
                    cold_open_shot_id=self.intro.cold_open_shot_id,
                    cold_open_action=self.intro.cold_open_action,
                    cold_open_action_en=self.intro.cold_open_action_en,
                    cold_open_sound=self.intro.cold_open_sound,
                    cold_open_sound_en=self.intro.cold_open_sound_en,
                    flashback_shot_ids=self.intro.flashback_shot_ids,
                )
        subjects = []
        for subject in self.subjects:
            item = {
                "id": subject.id,
                "image_prompt": subject.image_prompt,
                "name": subject.name,
                "role": subject.role,
                **dict(subject.visual_spec or {}),
            }
            voice_zh = str((subject.voice_profile or {}).get("voice_zh") or "").strip()
            if voice_zh:
                item["voice"] = voice_zh
            if include_editable_fields and subject.voice_profile:
                item["voice_profile"] = dict(subject.voice_profile)
            if subject.reference_images:
                item["reference_images"] = list(subject.reference_images)
            subjects.append(_nonempty_mapping(item))

        props = []
        for prop in self.props:
            item = {
                "id": prop.id,
                "image_prompt": prop.image_prompt,
                "name": prop.name,
                "role": prop.role,
                **dict(prop.visual_spec or {}),
            }
            if prop.reference_images:
                item["reference_images"] = list(prop.reference_images)
            props.append(_nonempty_mapping(item))

        scenes = []
        for scene in self.scenes:
            item = {
                "id": scene.id,
                "image_prompt": scene.image_prompt,
                "name": scene.name,
                "description": scene.description,
                "layout": str((scene.visual_spec or {}).get("space_layout") or ""),
                "atmosphere": str((scene.visual_spec or {}).get("atmosphere") or ""),
                "blocking": str((scene.visual_spec or {}).get("character_blocking") or ""),
                "independent_prop_ids": list((scene.visual_spec or {}).get("independent_prop_ids") or []),
                "reference_views": list((scene.visual_spec or {}).get("reference_views") or []),
                "reference_state": str((scene.visual_spec or {}).get('reference_state') or ''),
            }
            if scene.reference_images:
                item["reference_images"] = list(scene.reference_images)
            item = _nonempty_mapping(item)
            # [] means known absence of user scene constraints; omission means
            # an older plan with unknown provenance. Preserve the distinction
            # in the compact frontend save as well as the full serialization.
            if scene.user_requirement_ids is not None:
                item['user_requirement_ids'] = list(scene.user_requirement_ids)
            scenes.append(item)

        shots = []
        for shot in self.shots:
            dialogues = []
            for line in shot.dialogues:
                dialogue = {"speaker": line.speaker, "text": line.text}
                if line.performance_tags:
                    dialogue["emotion"] = str(line.performance_tags[-1])
                if include_editable_fields:
                    dialogue.update(asdict(line))
                    if line.delivery == "dialogue":
                        dialogue.pop("delivery")
                dialogues.append(_nonempty_mapping(dialogue))
            shot_payload = {
                "id": shot.id,
                "title": shot.title,
                "scene_id": shot.scene_id,
                "description": shot.description,
                "composition": shot.composition,
                "camera": shot.camera,
                "subjects": list(shot.subjects),
                "props": list(shot.props),
                "duration_seconds": shot.duration_seconds,
                "action_duration_seconds": shot.action_duration_seconds,
                "narration": shot.narration,
                "dialogues": dialogues,
                "sound_cue": dict(shot.sound_cue or {}),
            }
            if include_editable_fields:
                shot_payload.update(
                    perspective=shot.perspective,
                    narration_en=shot.narration_en,
                    narration_delivery=list(shot.narration_delivery),
                    montage_beats=[asdict(beat) for beat in shot.montage_beats],
                )
            if str(shot.frame_type or "").strip().casefold() != "normal":
                # A deliberately silent character reaction must survive the
                # compact planning save. Otherwise production reloads it as a
                # normal native-dialogue shot and mistakes it for missing
                # speech.
                shot_payload["frame_type"] = shot.frame_type
            if shot.dialogue_continuity:
                # Listener-facing story logic is part of the editable core,
                # not a disposable production prompt. Preserve it across a
                # canvas save/resume so later enrichment still sees the same
                # dialogue comprehension contract.
                shot_payload["dialogue_continuity"] = dict(shot.dialogue_continuity)
            spatial_directive = {
                key: str((shot.visual_directive or {}).get(key) or "").strip()
                for key in ("world_blocking", "blocking_change")
                if key in (shot.visual_directive or {})
            }
            if spatial_directive:
                # World-space blocking is editable story state, not a
                # disposable camera prompt.  Keep it in the compact canvas so
                # parallel enrichment batches and resumed runs share the same
                # physical topology.
                shot_payload.update(spatial_directive)
            spatial_state = (shot.visual_directive or {}).get("spatial_state")
            if isinstance(spatial_state, dict):
                shot_payload["visual_directive"] = {"spatial_state": deepcopy(spatial_state)}
            opening_frame = (shot.visual_directive or {}).get("opening_frame")
            if isinstance(opening_frame, dict):
                shot_payload.setdefault("visual_directive", {})["opening_frame"] = deepcopy(opening_frame)
            storyboard_derivation = (shot.visual_directive or {}).get("storyboard_derivation")
            if isinstance(storyboard_derivation, dict):
                # Preserve the planner's optional edit route across frontend
                # saves; production reloads this compact plan before selecting
                # an accepted source. Compatibility is checked at execution.
                shot_payload.setdefault("visual_directive", {})["storyboard_derivation"] = deepcopy(storyboard_derivation)
            performance_states = (shot.visual_directive or {}).get("performance_states")
            if isinstance(performance_states, dict):
                shot_payload.setdefault("visual_directive", {})["performance_states"] = deepcopy(performance_states)
            subject_forms = (shot.visual_directive or {}).get("subject_forms")
            if isinstance(subject_forms, dict):
                shot_payload.setdefault("visual_directive", {})["subject_forms"] = deepcopy(subject_forms)
            audio_only = (shot.visual_directive or {}).get('audio_only_subject_ids')
            if isinstance(audio_only, list):
                # This is story visibility, not a disposable prompt hint.
                # Losing it on frontend save would turn a voice into a body.
                shot_payload.setdefault('visual_directive', {})['audio_only_subject_ids'] = list(audio_only)
            if shot.reference_images:
                shot_payload["reference_images"] = list(shot.reference_images)
            shots.append(_nonempty_mapping(shot_payload))

        payload = {
            "title": self.title,
            "request": self.request,
            "original_request": self.original_request,
            "summary": self.summary,
            "subtitle_language": self.subtitle_language,
            "voiceover_language": self.voiceover_language,
            # These remain part of the compact plan because later audio jobs
            # reload plan.json and need the original casting decision.
            "narration_voice": self.narration_voice,
            "narration_style": dict(self.narration_style or {}),
            "perspective_plan": dict(self.perspective_plan or {}),
            "art_style": _nonempty_mapping(art_style),
            "intro": _nonempty_mapping(intro),
            "subjects": subjects,
            "props": props,
            "scenes": scenes,
            "shots": shots,
        }
        if not self.intro.ending_on_cover:
            payload["intro"]["ending_on_cover"] = False
        if self.intro.beats_edited:
            payload["intro"]["beats_edited"] = True
            payload["intro"].setdefault("beats", [])
        if include_editable_fields:
            payload.update(highlights=list(self.highlights), narration_arc=dict(self.narration_arc),
                           creative_skills=deepcopy(self.creative_skills))
        if self.reference_images:
            payload["reference_images"] = list(self.reference_images)
        if self.dialogue_strategy:
            payload["dialogue_strategy"] = _nonempty_mapping(
                dict(self.dialogue_strategy)
            )
        return _nonempty_mapping(payload)

    def validate(self) -> None:
        if not self.title:
            raise ValueError("plan.title is required")
        if not self.summary:
            raise ValueError("plan.summary is required")
        if not self.art_style.base_style:
            raise ValueError("plan.art_style.base_style is required")
        if not self.art_style.visual_description:
            raise ValueError("plan.art_style.visual_description is required")
        if not self.subjects:
            raise ValueError("plan.subjects must not be empty")
        if not self.scenes:
            raise ValueError("plan.scenes must not be empty")
        if not self.shots:
            raise ValueError("plan.shots must not be empty")

        subject_ids = {subject.id for subject in self.subjects}
        prop_ids = {prop.id for prop in self.props}
        scene_ids = {scene.id for scene in self.scenes}
        for records, ids, kind in (
            (self.subjects, subject_ids, "subject"),
            (self.props, prop_ids, "prop"),
            (self.scenes, scene_ids, "scene"),
        ):
            if len(records) != len(ids):
                raise ValueError(f"duplicate {kind}.id")
        shot_ids: set[str] = set()
        for shot in self.shots:
            if not shot.id:
                raise ValueError("every shot.id is required")
            if shot.id in shot_ids:
                raise ValueError(f"duplicate shot.id: {shot.id}")
            shot_ids.add(shot.id)
            if shot.scene_id not in scene_ids:
                raise ValueError(f"shot {shot.id} references missing scene_id {shot.scene_id}")
            missing_subjects = [x for x in shot.subjects if x not in subject_ids]
            if missing_subjects:
                raise ValueError(f"shot {shot.id} references missing subjects {missing_subjects}")
            missing_props = [x for x in shot.props if x not in prop_ids]
            if missing_props:
                raise ValueError(f"shot {shot.id} references missing props {missing_props}")
        beat_ids = [beat.id for beat in self.intro.beats if beat.id]
        if len(beat_ids) != len(set(beat_ids)):
            raise ValueError("片头节拍 ID 重复，请删除重复节拍再保存")

    def to_markdown(self) -> str:
        lines = [
            f"# {self.title}",
            "",
            f"用户原始请求：{self.original_request or self.request}",
            "",
        ]
        if self.request and self.original_request and self.request != self.original_request:
            lines.extend([f"策划输入：{self.request}", ""])
        lines.extend(
            [
                "## 故事梗概",
                self.summary,
                "",
                f"旁白音色：{self.narration_voice or '默认配置'}",
                "",
                f"旁白风格：{_format_mapping(self.narration_style) if self.narration_style else '默认配置'}",
                "",
                f"旁白起承转合：{_format_mapping(self.narration_arc) if self.narration_arc else '默认配置'}",
                "",
                f"视角策略：{_format_mapping(self.perspective_plan) if self.perspective_plan else '默认第三人称'}",
                "",
                f"对白推进策略：{_format_mapping(self.dialogue_strategy) if self.dialogue_strategy else '默认旁白驱动'}",
                f"题材 Skills：{'; '.join(str(item.get('name') or item.get('id') or '') for item in self.creative_skills) if self.creative_skills else '由策划自动选择'}",
                "",
                f"字幕语言：{self.subtitle_language or 'zh'}",
                f"语音语言：{self.voiceover_language or self.subtitle_language or 'zh'}",
                "",
                "## 开场 Introduction",
                f"- 封面标题：{self.intro.cover_title or self.title}",
                f"- 开场钩子：{self.intro.hook or '默认使用故事梗概'}",
                f"- 开场旁白：{self.intro.narration or '默认由标题和钩子生成'}",
                f"- 动态片头镜头：{len(self.intro.beats)} 个",
                f"- 最后落到封面：{'是' if self.intro.ending_on_cover else '否'}",
                "",
                "## 剧本亮点",
            ]
        )
        lines.extend(f"- {item}" for item in self.highlights)
        lines.extend(
            [
                "",
                "## 美术风格",
                f"- 基础风格：{self.art_style.base_style}",
                f"- 画面比例：{self.art_style.aspect_ratio}",
                f"- 风格描述：{self.art_style.visual_description}",
                "",
                "## 主体列表",
            ]
        )
        for subject in self.subjects:
            lines.extend(
                [
                    f"### {subject.name}",
                    f"- ID：{subject.id}",
                    f"- 角色：{subject.role}",
                    f"- 描述：{subject.description}",
                ]
            )
            if subject.visual_spec:
                lines.append(f"- 视觉设定：{_format_mapping(subject.visual_spec)}")
            if subject.prompt:
                lines.append(f"- 补充生图限制：{subject.prompt}")
        lines.extend(["", "## 道具列表"])
        if self.props:
            for prop in self.props:
                lines.extend(
                    [
                        f"### {prop.name}",
                        f"- ID：{prop.id}",
                        f"- 作用：{prop.role}",
                        f"- 描述：{prop.description}",
                    ]
                )
                if prop.visual_spec:
                    lines.append(f"- 视觉设定：{_format_mapping(prop.visual_spec)}")
                if prop.prompt:
                    lines.append(f"- 补充生图限制：{prop.prompt}")
        else:
            lines.append("无")
        lines.extend(["", "## 场景列表"])
        for scene in self.scenes:
            lines.extend(
                [
                    f"### {scene.name}",
                    f"- ID：{scene.id}",
                    f"- 时间/地点：{scene.time_of_day}，{scene.location}",
                    f"- 描述：{scene.description}",
                ]
            )
            if scene.visual_spec:
                lines.append(f"- 视觉设定：{_format_mapping(scene.visual_spec)}")
            if scene.prompt:
                lines.append(f"- 补充生图限制：{scene.prompt}")
        lines.extend(["", "## 分镜剧本"])
        for index, shot in enumerate(self.shots, start=1):
            dialogue = "；".join(
                f"{line.speaker}：{line.text}" for line in shot.dialogues if line.text
            )
            lines.extend(
                [
                    f"### 分镜 {index}：{shot.title}",
                    f"- ID：{shot.id}",
                    f"- 幕：{shot.act}",
                    f"- 场景：{shot.scene_id}",
                    f"- 画面描述：{shot.description}",
                    f"- 旁白字幕：{shot.narration if shot.narration else '默认使用画面描述'}",
                    f"- 视角：{shot.perspective or '默认'}",
                    f"- 构图设计：{shot.composition}",
                    f"- 运镜调度：{shot.camera}",
                    f"- 出镜主体：{', '.join(shot.subjects) if shot.subjects else '无'}",
                    f"- 出镜道具：{', '.join(shot.props) if shot.props else '无'}",
                    f"- 对白：{dialogue if dialogue else '无'}",
                    f"- 画面类型：{shot.frame_type}",
                    f"- 时长：{shot.duration_seconds:.1f}s",
                ]
            )
            if shot.visual_directive:
                lines.append(f"- 视觉指令：{_format_mapping(shot.visual_directive)}")
            if shot.transition_to_next:
                lines.append(f"- 到下一镜转场：{_format_mapping(shot.transition_to_next)}")
            if shot.narration_delivery:
                lines.append(f"- 旁白语气：{'、'.join(shot.narration_delivery)}")
            if shot.music_cue:
                lines.append(f"- 配乐提示：{_format_mapping(shot.music_cue)}")
            if shot.montage_beats:
                lines.append(
                    "- 蒙太奇视觉节拍："
                    + "；".join(
                        f"{beat.id or index}-{beat.description}" for beat in shot.montage_beats
                    )
                )
        return "\n".join(lines) + "\n"


def _clean_mapping(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {str(key).strip(): item for key, item in value.items() if str(key).strip()}


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _compact_subject_visual_spec(value: Any) -> dict[str, Any]:
    source = _clean_mapping(value)
    if not source:
        return {}
    compact = _nonempty_mapping(
        {
            "form": _join_mapping_values(source, "form", "visual_form", "entity_form"),
            "gender": _join_mapping_values(source, "gender", "gender_presentation"),
            "appearance": _join_mapping_values(
                source, "appearance", "identity", "type", "body_shape", "face_hair", "face", "eyes", "hair"
            ),
            "wardrobe": _join_mapping_values(
                source, "wardrobe", "clothing_or_material", "clothing", "palette", "colors"
            ),
            "features": _join_mapping_values(
                source, "features", "markers", "unique_marks", "visual_tone", "temperament"
            ),
        }
    )
    consumed = {
        "form", "visual_form", "entity_form", "gender", "gender_presentation",
        "appearance", "identity", "type", "body_shape", "face_hair", "face", "eyes", "hair",
        "wardrobe", "clothing_or_material", "clothing", "palette", "colors", "features",
        "markers", "unique_marks", "visual_tone", "temperament",
    }
    compact.update({key: item for key, item in source.items() if key not in consumed})
    return compact


def _compact_prop_visual_spec(value: Any) -> dict[str, Any]:
    source = _clean_mapping(value)
    if not source:
        return {}
    preferred = (
        "appearance",
        "type",
        "shape",
        "material",
        "clothing_or_material",
        "colors",
        "size",
        "scale",
        "unique_marks",
        "features",
    )
    remaining = tuple(key for key in source if key not in preferred and key not in {"reference_views", "reference_pose"})
    appearance = _join_mapping_values(source, *preferred, *remaining)
    compact: dict[str, Any] = {"appearance": appearance} if appearance else {}
    if "reference_views" in source:
        compact["reference_views"] = source["reference_views"]
    if "reference_pose" in source:
        compact["reference_pose"] = source["reference_pose"]
    return compact


def _compact_scene_contract(
    *,
    location: Any,
    time_of_day: Any,
    description: Any,
    visual_spec: Any,
) -> tuple[str, str, str, dict[str, Any]]:
    source = _clean_mapping(visual_spec)
    layout_keys = ("space_layout", "layout", "foreground_background")
    atmosphere_keys = ("lighting", "palette", "weather", "atmosphere")
    relation_keys = ("referenced_prop_ids", "fixed_prop_identity_anchors", "independent_prop_ids", "character_blocking")
    description_keys = ("scale", "materials", "material", "props", "environment_props", "era")
    consumed = set((*layout_keys, *atmosphere_keys, *relation_keys, *description_keys, "reference_views", "reference_state"))
    remaining = tuple(key for key in source if key not in consumed)
    scene_description = _join_unique_text(
        location,
        time_of_day,
        description,
        _join_mapping_values(source, *description_keys, *remaining),
    )
    layout = _join_mapping_values(source, *layout_keys)
    atmosphere = _join_mapping_values(source, *atmosphere_keys)
    relations = {
        key: source[key]
        for key in relation_keys
        if source.get(key) not in (None, "", [], {})
    }
    return scene_description, layout, atmosphere, relations


def _compact_subject_voice_profile(value: Any) -> dict[str, Any]:
    source = _clean_mapping(value)
    if not source:
        return {}
    compact = _nonempty_mapping(
        {
            "casting_en": _join_mapping_values(source, "casting_en", "archetype_en"),
            "sound_en": _join_mapping_values(source, "sound_en", "pitch_en", "texture_en"),
            "delivery_en": _join_mapping_values(source, "delivery_en", "rhythm_en", "articulation_en"),
            "range_en": _join_mapping_values(source, "range_en", "dynamic_range_en", "signature_trait_en"),
        }
    )
    consumed = {
        "casting_en", "archetype_en", "sound_en", "pitch_en", "texture_en", "delivery_en",
        "rhythm_en", "articulation_en", "range_en", "dynamic_range_en", "signature_trait_en",
    }
    compact.update({key: item for key, item in source.items() if key not in consumed})
    return compact


def _join_mapping_values(source: dict[str, Any], *keys: str) -> str:
    values: list[str] = []
    for key in keys:
        raw = source.get(key)
        if isinstance(raw, list):
            text = "、".join(str(item).strip() for item in raw if str(item).strip())
        else:
            text = str(raw or "").strip()
        if text and text not in values:
            values.append(text)
    return "；".join(values)


def _join_unique_text(*values: Any) -> str:
    rows: list[str] = []
    for value in values:
        if isinstance(value, list):
            text = "、".join(str(item).strip() for item in value if str(item).strip())
        else:
            text = str(value or "").strip()
        if text and text not in rows:
            rows.append(text)
    return "；".join(rows)


def _nonempty_mapping(value: dict[str, Any]) -> dict[str, Any]:
    return {key: item for key, item in value.items() if str(item or "").strip()}


def _subject_payload(subject: Subject) -> dict[str, Any]:
    visual = _compact_subject_visual_spec(subject.visual_spec)
    payload: dict[str, Any] = {
        "id": subject.id,
        "name": subject.name,
        "role": subject.role or subject.description,
        "form": visual.get("form", ""),
        # Gender and casting origin are production inputs, not decorative
        # metadata: character art and Voice Design must read the same choice.
        "gender": visual.get("gender", ""),
        "casting_origin": visual.get("casting_origin", ""),
        "age_en": visual.get("age_en", ""),
        "identity_id": visual.get("identity_id") or subject.id,
        "manifestation": visual.get("manifestation", ""),
        "visual_treatment_en": visual.get("visual_treatment_en", ""),
        "appearance": visual.get("appearance", ""),
        "wardrobe": visual.get("wardrobe", ""),
        "features": visual.get("features", ""),
    }
    if visual.get("image_description_zh"):
        payload["image_description_zh"] = visual["image_description_zh"]
    if visual.get("voice_gender"):
        payload["voice_gender"] = visual["voice_gender"]
    if subject.reference_images:
        payload["reference_images"] = list(subject.reference_images)
    if subject.image_prompt:
        payload['image_prompt'] = subject.image_prompt
    return payload


def _prop_payload(prop: PropAsset) -> dict[str, Any]:
    visual = _compact_prop_visual_spec(prop.visual_spec)
    payload: dict[str, Any] = {
        "id": prop.id,
        "name": prop.name,
        "role": prop.role or prop.description,
        "appearance": visual.get("appearance", ""),
    }
    if visual.get("reference_views"):
        payload["reference_views"] = list(visual["reference_views"])
    if visual.get("reference_pose"):
        payload["reference_pose"] = visual["reference_pose"]
    if prop.reference_images:
        payload["reference_images"] = list(prop.reference_images)
    if prop.image_prompt:
        payload['image_prompt'] = prop.image_prompt
    return payload


def _scene_payload(scene: SceneAsset) -> dict[str, Any]:
    description, layout, atmosphere, _ = _compact_scene_contract(
        location=scene.location,
        time_of_day=scene.time_of_day,
        description=scene.description,
        visual_spec=scene.visual_spec,
    )
    payload: dict[str, Any] = {
        "id": scene.id,
        "name": scene.name,
        "description": description,
        "layout": layout,
        "atmosphere": atmosphere,
    }
    if (scene.visual_spec or {}).get("character_blocking"):
        payload["blocking"] = scene.visual_spec["character_blocking"]
    if scene.reference_images:
        payload["reference_images"] = list(scene.reference_images)
    if scene.image_prompt:
        payload['image_prompt'] = scene.image_prompt
    if scene.user_requirement_ids is not None:
        payload['user_requirement_ids'] = list(scene.user_requirement_ids)
    return payload


def _format_mapping(value: dict[str, Any]) -> str:
    parts: list[str] = []
    for key, item in value.items():
        if isinstance(item, dict):
            formatted = _format_mapping(item)
        elif isinstance(item, list):
            formatted = "、".join(str(x).strip() for x in item if str(x).strip())
        else:
            formatted = str(item).strip()
        if formatted:
            parts.append(f"{key}：{formatted}")
    return "；".join(parts)


def _normalize_ids(
    subjects: list[Subject], props: list[PropAsset], scenes: list[SceneAsset], shots: list[Shot],
    *, resolve_asset_aliases: bool,
) -> None:
    for index, subject in enumerate(subjects, start=1):
        if not subject.id:
            subject.id = f"subject_{index:03d}"
    for index, prop in enumerate(props, start=1):
        if not prop.id:
            prop.id = f"prop_{index:03d}"
    for index, scene in enumerate(scenes, start=1):
        if not scene.id:
            scene.id = f"scene_{index:03d}"
    for index, shot in enumerate(shots, start=1):
        if not shot.id:
            shot.id = f"shot_{index:03d}"
    if not resolve_asset_aliases:
        return

    subject_aliases = {}
    for index, subject in enumerate(subjects, start=1):
        subject_aliases[subject.id] = subject.id
        subject_aliases[f"subject_{index:03d}"] = subject.id
        subject_aliases[f"SUB{index:02d}"] = subject.id
        subject_aliases[f"SUB{index}"] = subject.id
        subject_aliases[f"CH{index:02d}"] = subject.id
        subject_aliases[f"CH{index}"] = subject.id
        subject_aliases[str(index)] = subject.id
        if subject.name:
            subject_aliases[subject.name] = subject.id

    prop_aliases = {}
    for index, prop in enumerate(props, start=1):
        prop_aliases[prop.id] = prop.id
        prop_aliases[f"prop_{index:03d}"] = prop.id
        prop_aliases[f"PROP{index:02d}"] = prop.id
        prop_aliases[f"PROP{index}"] = prop.id
        prop_aliases[f"P{index:02d}"] = prop.id
        prop_aliases[f"P{index}"] = prop.id
        prop_aliases[str(index)] = prop.id
        if prop.name:
            prop_aliases[prop.name] = prop.id

    scene_aliases = {}
    for index, scene in enumerate(scenes, start=1):
        scene_aliases[scene.id] = scene.id
        scene_aliases[f"scene_{index:03d}"] = scene.id
        scene_aliases[f"SC{index:02d}"] = scene.id
        scene_aliases[f"SC{index}"] = scene.id
        scene_aliases[f"S{index:02d}"] = scene.id
        scene_aliases[f"S{index}"] = scene.id
        scene_aliases[str(index)] = scene.id
        if scene.name:
            scene_aliases[scene.name] = scene.id

    # Explicit IDs are authoritative even when a positional alias happens to
    # have the same spelling after an asset was deleted or moved.
    subject_aliases.update((subject.id, subject.id) for subject in subjects)
    prop_aliases.update((prop.id, prop.id) for prop in props)
    scene_aliases.update((scene.id, scene.id) for scene in scenes)
    for shot in shots:
        if shot.scene_id in scene_aliases:
            shot.scene_id = scene_aliases[shot.scene_id]
        elif scenes:
            shot.scene_id = _map_numbered_alias(shot.scene_id, scenes) or shot.scene_id
        shot.subjects = [
            subject_aliases.get(subject_id, _map_numbered_alias(subject_id, subjects) or subject_id)
            for subject_id in shot.subjects
            if subject_id
        ]
        shot.props = [
            prop_aliases.get(prop_id, _map_numbered_alias(prop_id, props) or prop_id)
            for prop_id in shot.props
            if prop_id
        ]


def _deduplicate_exact_scenes(
    scenes: list[SceneAsset],
    shots: list[Shot],
) -> None:
    """Reuse one scene asset when a compiler emitted byte-equivalent locations.

    Some production compilers assign a fresh scene id to every shot even when
    every reusable scene field is identical.  Generating those aliases wastes
    image calls and, more importantly, lets one physical room drift between
    cuts.  Only exact normalized contracts are merged; scenes with a different
    prompt, layout, atmosphere, prop anchors, or reference image stay distinct.
    """

    canonical_by_contract: dict[tuple[Any, ...], SceneAsset] = {}
    alias_to_canonical: dict[str, str] = {}
    unique_scenes: list[SceneAsset] = []
    for scene in scenes:
        contract = (
            str(scene.name or "").strip().casefold(),
            str(scene.location or "").strip().casefold(),
            str(scene.time_of_day or "").strip().casefold(),
            str(scene.description or "").strip(),
            str(scene.prompt or "").strip(),
            json.dumps(scene.visual_spec or {}, ensure_ascii=False, sort_keys=True),
            tuple(str(value).strip() for value in scene.reference_images),
        )
        canonical = canonical_by_contract.get(contract)
        if canonical is None:
            canonical_by_contract[contract] = scene
            unique_scenes.append(scene)
            continue
        if scene.id and canonical.id:
            alias_to_canonical[scene.id] = canonical.id

    if not alias_to_canonical:
        return
    scenes[:] = unique_scenes
    for shot in shots:
        shot.scene_id = alias_to_canonical.get(shot.scene_id, shot.scene_id)


def _repair_visible_interlocutor_subjects(subjects: list[Subject], shots: list[Shot]) -> None:
    """Bind the declared cast, entrances, and exact speaker identities."""
    ids = {subject.id for subject in subjects}
    names: dict[str, list[str]] = {}
    for subject in subjects:
        names.setdefault(subject.name, []).append(subject.id)
    for shot in shots:
        declared = list(shot.subjects)
        visual = shot.visual_directive if isinstance(shot.visual_directive, dict) else {}
        opening = visual.get("opening_frame")
        if isinstance(opening, dict):
            for key in ("subject_ids", "absent_subject_ids"):
                entries = opening.get(key)
                if isinstance(entries, list):
                    declared.extend(sid for sid in entries if isinstance(sid, str) and sid in ids)
        for line in shot.dialogues:
            speaker = str(line.speaker or "").strip()
            if speaker in ids:
                declared.append(speaker)
            elif len(names.get(speaker, [])) == 1:
                declared.append(names[speaker][0])
        shot.subjects = list(dict.fromkeys(declared))



def _map_numbered_alias(value: str, items: list[Any]) -> str:
    digits = "".join(char for char in value if char.isdigit())
    if not digits:
        return ""
    index = int(digits)
    if 1 <= index <= len(items):
        return items[index - 1].id
    return ""


def _normalize_language(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    if normalized in {"en", "eng", "english", "英文", "英语"}:
        return "en"
    return "zh"
