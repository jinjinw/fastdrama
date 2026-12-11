"""Generate background music cues and mix music with completed videos."""
from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.io_utils import read_json
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.providers.base import AssetResult
from shortdrama_pipeline.providers.local import BackgroundMusicMixer


def _music_profile_for_plan(
    plan: StoryPlan,
    request: str,
    config: dict[str, Any],
) -> dict[str, str]:
    """Keep explicit music settings; the music writer interprets the story brief."""
    return {
        "mood": str(config.get("mood") or "").strip(),
        "tempo": str(config.get("tempo") or "").strip(),
        "energy": str(config.get("energy") or "").strip(),
        "source": "config" if any(config.get(k) for k in ("mood", "tempo", "energy")) else "story_brief",
    }


def _music_sections_timeline(plan: StoryPlan, video: AssetResult) -> list[dict[str, Any]]:
    voiceover = video.metadata.get("full_video_voiceover") if isinstance(video.metadata, dict) else {}
    timing_path = str((voiceover or {}).get("shot_timing") or "") if isinstance(voiceover, dict) else ""
    timing: dict[str, Any] = {}
    if timing_path and Path(timing_path).exists():
        with contextlib.suppress(Exception):
            timing = read_json(Path(timing_path))
    timed_segments = timing.get("segments") if isinstance(timing, dict) else []
    if not isinstance(timed_segments, list):
        timed_segments = []
    if not timed_segments and isinstance(video.metadata, dict):
        timed_segments = video.metadata.get("clip_timeline") or []
    shots_by_index = {index: shot for index, shot in enumerate(plan.shots, start=1)}
    sections: list[dict[str, Any]] = []
    for segment in timed_segments:
        if not isinstance(segment, dict):
            continue
        try:
            start = max(0.0, float(segment.get("start") or 0.0))
            end = max(start, float(segment.get("end") or start))
            shot_index = int(segment.get("shot_index") or 0)
        except (TypeError, ValueError):
            continue
        kind = str(segment.get("kind") or "")
        if kind == "intro":
            cue = {"mood": "suspense", "energy": "mid", "purpose": "开场钩子"}
            shot = None
        else:
            shot = shots_by_index.get(shot_index)
            if shot is None or kind not in {"shot", "shot_narration"}:
                continue
            cue = dict(shot.music_cue) if isinstance(shot.music_cue, dict) else {}
            if not cue:
                cue = _fallback_music_cue_for_shot(shot)
        mood = str(cue.get("mood") or "neutral").strip().lower()
        energy = str(cue.get("energy") or "mid").strip().lower()
        purpose = str(cue.get("purpose") or "").strip()
        same_musical_state = bool(
            sections
            and sections[-1]["mood"] == mood
            and sections[-1]["energy"] == energy
        )
        current_duration = start - float(sections[-1]["start"]) if sections else 0.0
        purpose_changed = bool(
            sections
            and purpose
            and purpose != str(sections[-1].get("purpose") or "")
        )
        # A single generic cue can flatten several consecutive dramatic events even
        # when their broad mood labels match. Preserve continuity for short beats,
        # but expose a new score section at a meaningful purpose change or after a
        # long unbroken state so the music generator can articulate the edit.
        should_continue = same_musical_state and not (
            current_duration >= 32.0 or (purpose_changed and current_duration >= 18.0)
        )
        if should_continue:
            sections[-1]["end"] = end
            existing_purpose = str(sections[-1]["purpose"] or "")
            if purpose and purpose not in existing_purpose and len(existing_purpose) < 180:
                sections[-1]["purpose"] = "; ".join(
                    filter(None, [existing_purpose, purpose])
                )[:220]
        else:
            sections.append({"start": start, "end": end, "mood": mood, "energy": energy, "purpose": purpose})
    return sections


def _fallback_music_cue_for_shot(shot: Any) -> dict[str, str]:
    """Give the music writer the authored event instead of a guessed mood."""
    return {"purpose": str(getattr(shot, "description", "") or getattr(shot, "title", ""))}


class BackgroundMusicMixin:
    def apply_background_music(
        self,
        video: AssetResult,
        plan: StoryPlan,
        request: str,
        *,
        force_regenerate: bool = False,
        prepared_music: tuple[dict[str, Any], Path] | None = None,
    ) -> AssetResult:
        self._raise_if_cancelled()
        music_config = self.config.get("background_music", {})
        if not isinstance(music_config, dict) or not bool(music_config.get("enabled", False)):
            return video
        if video.path.suffix.lower() not in {".mp4", ".mov", ".m4v", ".webm"}:
            return video

        output_path = video.path.with_name(f"{video.path.stem}_bgm{video.path.suffix}")
        profile = _music_profile_for_plan(plan, request, music_config)
        music_sections = _music_sections_timeline(plan, video)
        mixer = BackgroundMusicMixer(music_config)
        try:
            return mixer.mix(
                video.path,
                output_path,
                metadata={
                    **video.metadata,
                    "title": plan.title,
                    "request": request,
                    "story_brief": plan.summary,
                    "music_profile": profile,
                    "music_sections": music_sections,
                    "force_regenerate": force_regenerate,
                },
                prepared_music=prepared_music,
            )
        except Exception as error:
            if bool(music_config.get("fail_on_error", False)):
                raise
            print(f"[bgm] failed to add background music; keeping original final video: {error}", flush=True)
            video.metadata = {
                **video.metadata,
                "background_music_error": f"{type(error).__name__}: {error}",
            }
            return video


    def prepare_background_music(
        self,
        video_path: Path,
        plan: StoryPlan,
        request: str,
        *,
        duration_seconds: float,
        video_metadata: dict[str, Any] | None = None,
        force_regenerate: bool = False,
    ) -> tuple[dict[str, Any], Path] | None:
        """Generate the final score early so it can overlap video rendering."""
        music_config = self.config.get("background_music", {})
        if not isinstance(music_config, dict) or not bool(music_config.get("enabled", False)):
            return None
        output_path = video_path.with_name(f"{video_path.stem}_bgm{video_path.suffix}")
        video = AssetResult(
            path=video_path,
            provider="pending_final_render",
            kind="final_video",
            metadata=dict(video_metadata or {}),
        )
        mixer = BackgroundMusicMixer(music_config)
        return mixer.prepare_music(
            duration_seconds,
            output_path,
            metadata={
                "title": plan.title,
                "request": request,
                "story_brief": plan.summary,
                "music_profile": _music_profile_for_plan(plan, request, music_config),
                "music_sections": _music_sections_timeline(plan, video),
                "force_regenerate": force_regenerate,
            },
        )
