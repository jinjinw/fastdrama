"""Prepare and synthesize full-video narration and apply its timeline."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.io_utils import (
    ensure_dir,
    normalize_extension,
    read_json,
    write_json,
    write_text,
)
from shortdrama_pipeline.core.models import StoryPlan
from shortdrama_pipeline.providers.base import AssetResult
from shortdrama_pipeline.providers.local import (
    _ffmpeg_env,
    _ffmpeg_executable,
    _probe_duration,
    _run_command,
)
from .media_utils import (
    _existing_asset,
    _positive_float,
    _positive_int,
    _safe_filename_token,
    _tts_voice_for_config,
)
from .narration_support import (
    _chunk_narration_delivery,
    _combine_chunk_alignment_payloads,
    _combine_spoken_segment_alignment_payloads,
    _ensure_silence_audio,
    _full_video_multivoice_enabled,
    _full_video_narration_segments,
    _full_video_script_lines,
    _full_video_segment_pause_seconds,
    _full_video_timing,
    _full_video_timing_has_compressed_tail,
    _full_video_tts_chunking_enabled,
    _full_video_tts_index_chunks,
    _full_video_voiceover_speed,
    _narration_speaker_and_voice_for_plan,
    _scale_alignment_payload,
    _speed_adjust_audio,
    _voiceover_alignment_text_matches,
    _voiceover_meta_matches,
    _voiceover_speed_meta_payload,
)
from .subtitles import (
    _build_global_ass,
    _build_global_srt,
    _burn_global_subtitles_and_mux_voice,
    _full_video_caption_events,
)


class NarrationMixin:
    def _prepare_full_video_voiceover_context(self, plan: StoryPlan, run_dir: Path) -> dict[str, Any]:
        tts_cfg = self.config.get("tts") if isinstance(self.config.get("tts"), dict) else {}
        audio_ext = normalize_extension(tts_cfg.get("extension", ".mp3"), ".mp3")
        voiceover_speed = _full_video_voiceover_speed(self.config)
        narration_dir = ensure_dir(run_dir / "narration")
        audio_dir = ensure_dir(run_dir / "audio")

        segments = _full_video_narration_segments(plan, self.config)
        segment_texts = [segment["text"] for segment in segments]
        segment_deliveries = [list(segment.get("narration_delivery") or []) for segment in segments]
        full_text = "\n".join(segment_texts)
        script_path = narration_dir / "full_video_script.txt"
        tts_script_path = narration_dir / "full_video_tts_script.txt"
        segments_path = narration_dir / "full_video_segments.json"
        write_text(script_path, "\n".join(_full_video_script_lines(segments)) + "\n")
        write_text(tts_script_path, full_text + "\n")
        write_json(segments_path, segments)
        narration_speaker, narration_voice = _narration_speaker_and_voice_for_plan(self.config, plan)

        voiceover_path = audio_dir / f"000_full_video_narration{audio_ext}"
        raw_voiceover_path = (
            audio_dir / f"000_full_video_narration_raw{audio_ext}"
            if abs(voiceover_speed - 1.0) > 0.001
            else voiceover_path
        )
        alignment_path = audio_dir / "000_full_video_narration_alignment.json"
        raw_alignment_path = (
            audio_dir / "000_full_video_narration_raw_alignment.json"
            if raw_voiceover_path != voiceover_path
            else alignment_path
        )
        speed_meta_path = audio_dir / "000_full_video_narration_speed.json"
        narration_style = dict(plan.narration_style) if isinstance(plan.narration_style, dict) else plan.narration_style
        if isinstance(narration_style, dict) and abs(voiceover_speed - 1.0) > 0.001:
            narration_style["speed"] = 1.0
        tts_metadata = {
            "kind": "full_video_narration",
            "shot_id": "full_video",
            "text": full_text,
            "skip_text_prefix": bool(tts_cfg.get("full_video_skip_text_prefix", True)),
            "narration_style": narration_style,
            "postprocess_speed": voiceover_speed,
            "speaker": narration_speaker,
            "voice": narration_voice,
            "speech_only": True,
        }
        alignment_payload: dict[str, Any] = {}
        reusable_voiceover = (
            self._reuse_existing_assets()
            and voiceover_path.exists()
            and _voiceover_meta_matches(speed_meta_path, voiceover_speed, segments, self.config)
            and _voiceover_alignment_text_matches(alignment_path, full_text)
        )
        if (
            reusable_voiceover
        ):
            print(f"[reuse] full-video narration: {voiceover_path}", flush=True)
            audio_result = _existing_asset(
                voiceover_path,
                "audio",
                {"text": full_text, **tts_metadata},
            )
            if alignment_path.exists():
                alignment_payload = read_json(alignment_path)
        else:
            reusable_raw_voiceover = (
                self._reuse_existing_assets()
                and raw_voiceover_path.exists()
                and _voiceover_meta_matches(speed_meta_path, voiceover_speed, segments, self.config)
                and _voiceover_alignment_text_matches(raw_alignment_path, full_text)
            )
            if reusable_raw_voiceover:
                print(f"[reuse] full-video narration source: {raw_voiceover_path}", flush=True)
                audio_result = _existing_asset(
                    raw_voiceover_path,
                    "audio",
                    {"text": full_text, **tts_metadata, "raw_voiceover": True},
                )
                if raw_alignment_path.exists():
                    alignment_payload = read_json(raw_alignment_path)
            else:
                print(f"[generate] full-video narration: {raw_voiceover_path}", flush=True)
                if _full_video_multivoice_enabled(segments, self.config):
                    audio_result, alignment_payload = self._synthesize_full_video_spoken_segments(
                        segments=segments,
                        output_path=raw_voiceover_path,
                        run_dir=run_dir,
                        metadata=tts_metadata,
                    )
                else:
                    audio_result, alignment_payload = self._synthesize_full_video_narration_audio(
                        full_text=full_text,
                        segment_texts=segment_texts,
                        segment_deliveries=segment_deliveries,
                        output_path=raw_voiceover_path,
                        run_dir=run_dir,
                        speaker=narration_speaker,
                        voice=narration_voice,
                        metadata=tts_metadata,
                    )
                write_json(raw_alignment_path, alignment_payload)

            if abs(voiceover_speed - 1.0) > 0.001:
                print(f"[audio] speed up full-video narration: {voiceover_speed:.3f}x", flush=True)
                _speed_adjust_audio(raw_voiceover_path, voiceover_path, voiceover_speed, self.config)
                alignment_payload = _scale_alignment_payload(alignment_payload, 1.0 / voiceover_speed)
                write_json(alignment_path, alignment_payload)
                write_json(
                    speed_meta_path,
                    _voiceover_speed_meta_payload(
                        self.config,
                        voiceover_speed,
                        segments,
                        raw_voiceover_path,
                        voiceover_path,
                    ),
                )
                audio_result = AssetResult(
                    path=voiceover_path,
                    provider=f"{audio_result.provider}+ffmpeg_atempo",
                    kind=audio_result.kind,
                    metadata={
                        **audio_result.metadata,
                        "source_audio": str(raw_voiceover_path),
                        "postprocess_speed": voiceover_speed,
                    },
                )
            else:
                write_json(
                    speed_meta_path,
                    _voiceover_speed_meta_payload(
                        self.config,
                        voiceover_speed,
                        segments,
                        raw_voiceover_path,
                        voiceover_path,
                    ),
                )

        audio_duration = _probe_duration(voiceover_path)
        if audio_duration <= 0:
            raise RuntimeError(f"could not probe full-video narration duration: {voiceover_path}")
        timing = _full_video_timing(
            segment_texts=segment_texts,
            alignment_payload=alignment_payload,
            audio_duration=audio_duration,
            video_duration=0.0,
        )
        if _full_video_timing_has_compressed_tail(segment_texts, timing, self.config):
            repair_modes = (
                ["segments"]
                if _full_video_multivoice_enabled(segments, self.config)
                else ["chunks", "segments"]
            )
            for repair_mode in repair_modes:
                print(
                    f"[audio] full-video narration alignment is implausible; "
                    f"regenerating with {repair_mode}",
                    flush=True,
                )
                if repair_mode == "chunks":
                    audio_result, alignment_payload = self._synthesize_full_video_narration_chunks(
                        segment_texts=segment_texts,
                        segment_deliveries=segment_deliveries,
                        output_path=raw_voiceover_path,
                        run_dir=run_dir,
                        speaker=narration_speaker,
                        voice=narration_voice,
                        metadata=tts_metadata,
                    )
                else:
                    audio_result, alignment_payload = self._synthesize_full_video_spoken_segments(
                        segments=segments,
                        output_path=raw_voiceover_path,
                        run_dir=run_dir,
                        metadata=tts_metadata,
                    )
                write_json(raw_alignment_path, alignment_payload)
                if abs(voiceover_speed - 1.0) > 0.001:
                    print(f"[audio] speed up full-video narration: {voiceover_speed:.3f}x", flush=True)
                    _speed_adjust_audio(raw_voiceover_path, voiceover_path, voiceover_speed, self.config)
                    alignment_payload = _scale_alignment_payload(alignment_payload, 1.0 / voiceover_speed)
                    write_json(alignment_path, alignment_payload)
                    audio_result = AssetResult(
                        path=voiceover_path,
                        provider=f"{audio_result.provider}+ffmpeg_atempo",
                        kind=audio_result.kind,
                        metadata={
                            **audio_result.metadata,
                            "source_audio": str(raw_voiceover_path),
                            "postprocess_speed": voiceover_speed,
                        },
                    )
                write_json(
                    speed_meta_path,
                    _voiceover_speed_meta_payload(
                        self.config,
                        voiceover_speed,
                        segments,
                        raw_voiceover_path,
                        voiceover_path,
                    ),
                )
                audio_duration = _probe_duration(voiceover_path)
                timing = _full_video_timing(
                    segment_texts=segment_texts,
                    alignment_payload=alignment_payload,
                    audio_duration=audio_duration,
                    video_duration=0.0,
                )
                if not _full_video_timing_has_compressed_tail(segment_texts, timing, self.config):
                    break
            else:
                raise RuntimeError(
                    "full-video narration remains out of sync after chunk and segment repair; "
                    "refusing to burn invalid subtitles"
                )
        for timed_segment, source_segment in zip(timing["segments"], segments):
            timed_segment.update(
                {
                    "segment_id": source_segment["segment_id"],
                    "kind": source_segment["kind"],
                    "segment_index": timed_segment["index"],
                    "speaker": source_segment.get("speaker", ""),
                    "voice": source_segment.get("voice", ""),
                    "caption_text": source_segment.get("caption_text", source_segment.get("text", "")),
                    "caption_text_en": source_segment.get("caption_text_en", ""),
                }
            )
            if "shot_id" in source_segment:
                timed_segment["shot_id"] = source_segment["shot_id"]
            if "shot_index" in source_segment:
                timed_segment["shot_index"] = source_segment["shot_index"]
            if "dialogue_index" in source_segment:
                timed_segment["dialogue_index"] = source_segment["dialogue_index"]
        return {
            "segments": segments,
            "segment_texts": segment_texts,
            "full_text": full_text,
            "script_path": script_path,
            "tts_script_path": tts_script_path,
            "segments_path": segments_path,
            "voiceover_path": voiceover_path,
            "alignment_path": alignment_path,
            "alignment_payload": alignment_payload,
            "audio_result": audio_result,
            "audio_duration": audio_duration,
            "timing": timing,
        }


    def _synthesize_full_video_narration_audio(
        self,
        *,
        full_text: str,
        segment_texts: list[str],
        segment_deliveries: list[list[str]],
        output_path: Path,
        run_dir: Path,
        speaker: str,
        voice: str,
        metadata: dict[str, Any],
    ) -> tuple[AssetResult, dict[str, Any]]:
        tts_cfg = self.config.get("tts") if isinstance(self.config.get("tts"), dict) else {}
        readable_chars = len([char for char in full_text if not char.isspace()])
        chunk_enabled = _full_video_tts_chunking_enabled(tts_cfg, readable_chars)
        if chunk_enabled and hasattr(self.providers.tts, "synthesize_with_timestamps"):
            return self._synthesize_full_video_narration_chunks(
                segment_texts=segment_texts,
                segment_deliveries=segment_deliveries,
                output_path=output_path,
                run_dir=run_dir,
                speaker=speaker,
                voice=voice,
                metadata=metadata,
            )
        if hasattr(self.providers.tts, "synthesize_with_timestamps"):
            stable_delivery = _chunk_narration_delivery(
                segment_deliveries,
                list(range(len(segment_texts))),
            )
            audio_result, alignment_payload = self.providers.tts.synthesize_with_timestamps(
                full_text,
                output_path,
                speaker=speaker,
                voice=voice,
                metadata={
                    **metadata,
                    "narration_delivery": stable_delivery,
                    "single_request_continuous_voiceover": True,
                },
            )
        else:
            audio_result = self.providers.tts.synthesize(
                full_text,
                output_path,
                speaker=speaker,
                voice=voice,
                metadata=metadata,
            )
            alignment_payload = {}
        self._record_api_usage(run_dir, audio_result)
        return audio_result, alignment_payload


    def _synthesize_full_video_narration_chunks(
        self,
        *,
        segment_texts: list[str],
        segment_deliveries: list[list[str]],
        output_path: Path,
        run_dir: Path,
        speaker: str,
        voice: str,
        metadata: dict[str, Any],
    ) -> tuple[AssetResult, dict[str, Any]]:
        if not hasattr(self.providers.tts, "synthesize_with_timestamps"):
            full_text = "\n".join(segment_texts)
            audio_result = self.providers.tts.synthesize(
                full_text,
                output_path,
                speaker=speaker,
                voice=voice,
                metadata=metadata,
            )
            self._record_api_usage(run_dir, audio_result)
            return audio_result, {}

        tts_cfg = self.config.get("tts") if isinstance(self.config.get("tts"), dict) else {}
        chunk_chars = _positive_int(tts_cfg.get("full_video_tts_chunk_chars"), default=900)
        indexed_chunks = _full_video_tts_index_chunks(segment_texts, chunk_chars)
        chunks = [[segment_texts[index] for index in indexes] for indexes in indexed_chunks]
        if len(chunks) <= 1:
            full_text = "\n".join(segment_texts)
            delivery = _chunk_narration_delivery(segment_deliveries, list(range(len(segment_texts))))
            audio_result, alignment_payload = self.providers.tts.synthesize_with_timestamps(
                full_text,
                output_path,
                speaker=speaker,
                voice=voice,
                metadata={**metadata, "narration_delivery": delivery},
            )
            self._record_api_usage(run_dir, audio_result)
            return audio_result, alignment_payload

        ffmpeg = _ffmpeg_executable()
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is not available")
        ensure_dir(output_path.parent)
        chunk_paths: list[Path] = []
        chunk_texts: list[str] = []
        chunk_payloads: list[dict[str, Any]] = []
        chunk_durations: list[float] = []
        stable_chunk_delivery = _chunk_narration_delivery(
            segment_deliveries,
            list(range(len(segment_texts))),
        )
        consistent_chunk_delivery = bool(
            tts_cfg.get("full_video_tts_consistent_chunk_delivery", True)
        )
        chunk_voice_ids: set[str] = set()
        for chunk_index, (chunk_segments, segment_indexes) in enumerate(zip(chunks, indexed_chunks), start=1):
            chunk_text = "\n".join(chunk_segments)
            chunk_delivery = (
                stable_chunk_delivery
                if consistent_chunk_delivery
                else _chunk_narration_delivery(segment_deliveries, segment_indexes)
            )
            chunk_path = output_path.with_name(f"{output_path.stem}_part_{chunk_index:03d}{output_path.suffix}")
            print(
                f"[generate] full-video narration chunk {chunk_index}/{len(chunks)}: {chunk_path}",
                flush=True,
            )
            chunk_result, chunk_payload = self.providers.tts.synthesize_with_timestamps(
                chunk_text,
                chunk_path,
                speaker=speaker,
                voice=voice,
                metadata={
                    **metadata,
                    "chunk_index": chunk_index,
                    "chunk_count": len(chunks),
                    "text": chunk_text,
                    "narration_delivery": chunk_delivery,
                },
            )
            self._record_api_usage(run_dir, chunk_result)
            chunk_voice_id = str(chunk_result.metadata.get("voice_id") or "").strip()
            if chunk_voice_id:
                chunk_voice_ids.add(chunk_voice_id)
            if len(chunk_voice_ids) > 1:
                raise RuntimeError(
                    "full-video narration chunks used different ElevenLabs voice IDs; "
                    "refusing to concatenate an inconsistent voice track"
                )
            duration = _probe_duration(chunk_path)
            if duration <= 0:
                raise RuntimeError(f"could not probe full-video narration chunk duration: {chunk_path}")
            chunk_paths.append(chunk_path)
            chunk_texts.append(chunk_text)
            chunk_payloads.append(chunk_payload)
            chunk_durations.append(duration)

        concat_path = output_path.with_name(f"{output_path.stem}_chunks.concat.txt")
        concat_lines = "\n".join(f"file '{path.resolve()}'" for path in chunk_paths)
        write_text(concat_path, concat_lines + "\n")
        joiner = self.config.get("joiner") if isinstance(self.config.get("joiner"), dict) else {}
        configured_crossfade = _positive_float(
            tts_cfg.get("full_video_tts_chunk_crossfade_seconds"),
            default=0.04,
        )
        crossfade_seconds = min(
            configured_crossfade,
            min(max(0.0, duration) for duration in chunk_durations) * 0.2,
        )
        command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
        for path in chunk_paths:
            command.extend(["-i", str(path)])
        filters = [
            f"[{index}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=mono,"
            f"loudnorm=I=-18:LRA=7:TP=-1.5[chunk{index}]"
            for index in range(len(chunk_paths))
        ]
        mixed_label = "chunk0"
        for index in range(1, len(chunk_paths)):
            output_label = f"joined{index}"
            filters.append(
                f"[{mixed_label}][chunk{index}]acrossfade=d={crossfade_seconds:.3f}:c1=tri:c2=tri"
                f"[{output_label}]"
            )
            mixed_label = output_label
        command.extend(
            [
                "-filter_complex",
                ";".join(filters),
                "-map",
                f"[{mixed_label}]",
                "-c:a",
                "libmp3lame" if output_path.suffix.lower() == ".mp3" else "aac",
                "-b:a",
                "128k",
                str(output_path),
            ]
        )
        _run_command(
            command,
            env=_ffmpeg_env(),
            srun=joiner.get("srun") if isinstance(joiner.get("srun"), dict) else {},
            job_name="full_voiceover_chunks",
        )
        alignment_payload = _combine_chunk_alignment_payloads(
            chunk_texts,
            chunk_payloads,
            chunk_durations,
            crossfade_seconds=crossfade_seconds,
        )
        return AssetResult(
            path=output_path,
            provider=f"{self.providers.tts.provider_name}+chunked_ffmpeg_concat",
            kind="audio",
            metadata={
                **metadata,
                "chunked_tts": True,
                "chunk_count": len(chunks),
                "chunk_paths": [str(path) for path in chunk_paths],
                "concat_path": str(concat_path),
                "chunk_crossfade_seconds": crossfade_seconds,
                "chunk_loudness_target_lufs": -18,
                "consistent_chunk_delivery": consistent_chunk_delivery,
                "chunk_delivery": stable_chunk_delivery if consistent_chunk_delivery else [],
                "voice_id": next(iter(chunk_voice_ids), ""),
            },
        ), alignment_payload


    def _synthesize_full_video_spoken_segments(
        self,
        *,
        segments: list[dict[str, Any]],
        output_path: Path,
        run_dir: Path,
        metadata: dict[str, Any],
    ) -> tuple[AssetResult, dict[str, Any]]:
        ffmpeg = _ffmpeg_executable()
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is not available")
        ensure_dir(output_path.parent)
        spoken_segments = [segment for segment in segments if str(segment.get("text") or "").strip()]
        if not spoken_segments:
            raise RuntimeError("no spoken segments for full-video voiceover")

        segment_paths: list[Path] = []
        concat_paths: list[Path] = []
        segment_texts: list[str] = []
        segment_payloads: list[dict[str, Any]] = []
        segment_durations: list[float] = []
        segment_pauses_before: list[float] = []
        segment_records: list[dict[str, Any]] = []
        use_timestamps = hasattr(self.providers.tts, "synthesize_with_timestamps")
        for segment_index, segment in enumerate(spoken_segments, start=1):
            text = str(segment.get("text") or "").strip()
            speaker = str(segment.get("speaker") or "旁白").strip() or "旁白"
            voice = _tts_voice_for_config(self.config, str(segment.get("voice") or "").strip())
            segment_path = output_path.with_name(
                f"{output_path.stem}_seg_{segment_index:03d}_{_safe_filename_token(speaker)}{output_path.suffix}"
            )
            segment_metadata = {
                **metadata,
                "text": text,
                "segment_id": segment.get("segment_id"),
                "segment_index": segment_index,
                "segment_count": len(spoken_segments),
                "segment_kind": segment.get("kind"),
                "shot_id": segment.get("shot_id") or segment.get("segment_id"),
                "shot_index": segment.get("shot_index"),
                "speaker": speaker,
                "voice": voice,
            }
            print(
                f"[generate] full-video spoken segment {segment_index}/{len(spoken_segments)} "
                f"{speaker}: {segment_path}",
                flush=True,
            )
            if use_timestamps:
                segment_result, segment_payload = self.providers.tts.synthesize_with_timestamps(
                    text,
                    segment_path,
                    speaker=speaker,
                    voice=voice,
                    metadata=segment_metadata,
                )
            else:
                segment_result = self.providers.tts.synthesize(
                    text,
                    segment_path,
                    speaker=speaker,
                    voice=voice,
                    metadata=segment_metadata,
                )
                segment_payload = {}
            self._record_api_usage(run_dir, segment_result)
            duration = _probe_duration(segment_path)
            if duration <= 0:
                raise RuntimeError(f"could not probe full-video spoken segment duration: {segment_path}")
            previous_segment = spoken_segments[segment_index - 2] if segment_index > 1 else None
            pause_before = _full_video_segment_pause_seconds(previous_segment, segment, self.config)
            if pause_before > 0:
                silence_path = _ensure_silence_audio(
                    output_path.with_name(
                        f"{output_path.stem}_silence_{int(round(pause_before * 1000)):04d}ms{output_path.suffix}"
                    ),
                    pause_before,
                    self.config,
                )
                concat_paths.append(silence_path)
            concat_paths.append(segment_path)
            segment_paths.append(segment_path)
            segment_texts.append(text)
            segment_payloads.append(segment_payload)
            segment_durations.append(duration)
            segment_pauses_before.append(pause_before)
            segment_records.append(
                {
                    "segment_id": segment.get("segment_id"),
                    "kind": segment.get("kind"),
                    "speaker": speaker,
                    "voice": voice,
                    "path": str(segment_path),
                    "pause_before_seconds": pause_before,
                    "duration_seconds": duration,
                    "text": text,
                }
            )

        concat_path = output_path.with_name(f"{output_path.stem}_segments.concat.txt")
        concat_lines = "\n".join(f"file '{path.resolve()}'" for path in concat_paths)
        write_text(concat_path, concat_lines + "\n")
        joiner = self.config.get("joiner") if isinstance(self.config.get("joiner"), dict) else {}
        _run_command(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_path),
                "-c:a",
                "libmp3lame" if output_path.suffix.lower() == ".mp3" else "aac",
                "-b:a",
                "128k",
                str(output_path),
            ],
            env=_ffmpeg_env(),
            srun=joiner.get("srun") if isinstance(joiner.get("srun"), dict) else {},
            job_name="full_voiceover_multivoice",
        )
        alignment_payload = _combine_spoken_segment_alignment_payloads(
            segment_texts,
            segment_payloads,
            segment_durations,
            segment_pauses_before,
        )
        return AssetResult(
            path=output_path,
            provider=f"{self.providers.tts.provider_name}+multivoice_ffmpeg_concat",
            kind="audio",
            metadata={
                **metadata,
                "multivoice_tts": True,
                "segment_count": len(spoken_segments),
                "segment_paths": [str(path) for path in segment_paths],
                "concat_paths": [str(path) for path in concat_paths],
                "segment_pauses_before": segment_pauses_before,
                "segments": segment_records,
                "concat_path": str(concat_path),
            },
        ), alignment_payload


    def _apply_full_video_voiceover(
        self,
        video: AssetResult,
        plan: StoryPlan,
        run_dir: Path,
        *,
        prepared: dict[str, Any] | None = None,
    ) -> AssetResult:
        if video.path.suffix.lower() not in {".mp4", ".mov", ".m4v", ".webm"}:
            return video
        subtitle_dir = ensure_dir(run_dir / "subtitles")

        context = prepared or self._prepare_full_video_voiceover_context(plan, run_dir)
        segments = context["segments"]
        segment_texts = context["segment_texts"]
        script_path = Path(context["script_path"])
        tts_script_path = Path(context.get("tts_script_path") or script_path)
        segments_path = Path(context["segments_path"])
        voiceover_path = Path(context["voiceover_path"])
        alignment_path = Path(context["alignment_path"])
        alignment_payload = context.get("alignment_payload") if isinstance(context.get("alignment_payload"), dict) else {}
        audio_result = context["audio_result"]
        audio_duration = float(context["audio_duration"])
        video_duration = _probe_duration(video.path)
        timing = {
            **context["timing"],
            "video_duration_seconds": video_duration,
            "segments": [dict(segment) for segment in context["timing"]["segments"]],
        }
        caption_events = _full_video_caption_events(
            segment_texts,
            timing["segments"],
            self.config,
            alignment_payload=alignment_payload,
        )
        subtitle_ass = subtitle_dir / "global_synced.ass"
        subtitle_srt = subtitle_dir / "global_synced.srt"
        timing_path = subtitle_dir / "shot_timing.json"
        events_path = subtitle_dir / "global_synced_events.json"
        write_text(subtitle_ass, _build_global_ass(caption_events, self.config))
        write_text(subtitle_srt, _build_global_srt(caption_events))
        write_json(timing_path, timing)
        write_json(events_path, caption_events)

        output_path = video.path.with_name(f"{video.path.stem}_voiceover{video.path.suffix}")
        voiced = _burn_global_subtitles_and_mux_voice(
            video_path=video.path,
            audio_path=voiceover_path,
            subtitle_path=subtitle_ass,
            output_path=output_path,
            config=self.config,
        )
        voiced.metadata = {
            **voiced.metadata,
            "source_video": str(video.path),
            "full_video_voiceover": {
                "mode": "single_full_video_tts_track_with_global_subtitle_timing",
                "narration_script": str(script_path),
                "tts_script": str(tts_script_path),
                "segments_json": str(segments_path),
                "audio_path": str(voiceover_path),
                "audio": audio_result.to_dict(),
                "alignment_json": str(alignment_path) if alignment_payload else "",
                "subtitle_ass": str(subtitle_ass),
                "subtitle_srt": str(subtitle_srt),
                "caption_events": str(events_path),
                "shot_timing": str(timing_path),
                "timing_source": timing["source"],
                "segment_count": len(segments),
                "shot_count": len(plan.shots),
                "audio_duration_seconds": audio_duration,
                "source_video_duration_seconds": video_duration,
            },
        }
        return voiced
