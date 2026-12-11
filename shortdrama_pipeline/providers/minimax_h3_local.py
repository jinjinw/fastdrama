from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.io_utils import ensure_dir, write_json, write_text
from shortdrama_pipeline.core.retry_policy import retry_limit
from shortdrama_pipeline.inference.shot_brief import parse_shot_brief

from .base import AssetResult, I2VProvider


_FILESYSTEM_POOL_SUBMIT_LOCK = threading.Lock()


def _visual_grounding_reasons(metadata: dict[str, Any]) -> list[str]:
    """Return structured reasons that make image-aware prompt compilation useful.

    The production plan and reference bindings describe the shot in text.
    Include images in the prompt compiler when the actual framing or placement
    matters. Callers may override this using ``visual_grounding_required``.
    """
    explicit = metadata.get("visual_grounding_required")
    if isinstance(explicit, bool):
        return ["explicit_required"] if explicit else []
    reasons: list[str] = []
    if metadata.get("uses_previous_clip_tail") is True:
        reasons.append("previous_clip_tail")
    bindings = [
        item
        for item in (metadata.get("speaking_subject_bindings") or [])
        if isinstance(item, dict)
    ]
    speaker_ids = {
        str(item.get("subject_id") or item.get("speaker") or "").strip().casefold()
        for item in bindings
        if str(item.get("subject_id") or item.get("speaker") or "").strip()
    }
    if len(speaker_ids) > 1:
        reasons.append("multiple_speakers")
    if any(not bool(item.get("is_visible", True)) for item in bindings):
        reasons.append("offscreen_speaker")
    if bool(metadata.get("external_offscreen_dialogue", False)):
        reasons.append("external_offscreen_dialogue")
    subject_ids = metadata.get("subject_ids") or []
    if len(subject_ids) > 1:
        # With two or more visible bodies, even a small mismatch between the
        # planned camera prose and the accepted opening frame can make H3 add
        # a duplicate body to satisfy both. The same GPT compile is already
        # needed for dialogue; include Picture 1 so its actual body count and
        # placement win over stale staging prose.
        reasons.append("multi_subject_spatial_grounding")
    elif len(subject_ids) == 1:
        opening = (metadata.get("visual_directive") or {}).get("opening_frame") or {}
        if opening.get("subject_ids") and opening.get("prop_ids"):
            reasons.append("actor_prop_framing")
    if bool(
        metadata.get("internal_coverage_cuts", False)
        and metadata.get("allow_cross_subject_dialogue_coverage", False)
    ):
        # A valid first frame does not determine the later reaction framing.
        # The compiler must see the accepted pixels to ground the cut target,
        # crop, eye line, and opening spatial relationship.
        reasons.append("internal_coverage_cut")
    if int(metadata.get("montage_beat_count") or 0) > 1:
        reasons.append("multi_keyframe_montage")

    return list(dict.fromkeys(reasons))


def _archive_previous_job_record(job_path: Path) -> None:
    """Preserve an earlier generation attempt before a retry overwrites it."""
    if not job_path.is_file():
        return
    try:
        previous = json.loads(job_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    request_id = str(previous.get("id") or "unknown").strip() or "unknown"
    archive_path = job_path.with_name(
        f"{job_path.name.removesuffix('.json')}.attempt-{request_id}.json"
    )
    if not archive_path.exists():
        shutil.copy2(job_path, archive_path)


class LocalMiniMaxH3VideoProvider(I2VProvider):
    """MiniMax-H3 Ref2VA generation through an SGLang video server."""

    provider_name = "local_minimax_h3_video"
    supports_prompt_prefetch = True

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.cancel_check = config.get("_cancel_check")
        self.transport = str(config.get("transport", "http")).strip().lower()
        if self.transport not in {"http", "filesystem_pool"}:
            raise ValueError(
                "MiniMax-H3 transport must be 'http' or 'filesystem_pool'"
            )
        model_root = Path(os.environ.get("SHORTDRAMA_MODEL_ROOT", "models")).expanduser()
        self.model_path = str(
            config.get("model_path")
            or os.environ.get("MINIMAX_H3_MODEL_PATH")
            or model_root / "MiniMax-H3"
        )
        self.endpoint = str(config.get("endpoint", "")).strip().rstrip("/")
        self.endpoint_env = str(
            config.get("endpoint_env", "MINIMAX_H3_SERVER_URL")
        ).strip()
        self.service_dir = Path(
            str(config.get("service_dir", "outputs/minimax_h3_ref2va_service"))
        ).expanduser().resolve()
        raw_service_dirs = config.get("service_dirs") or []
        if isinstance(raw_service_dirs, str):
            raw_service_dirs = [raw_service_dirs]
        self.service_dirs = [
            Path(str(value)).expanduser().resolve()
            for value in raw_service_dirs
            if str(value).strip()
        ]
        raw_service_dir_globs = config.get("service_dir_globs") or []
        if isinstance(raw_service_dir_globs, str):
            raw_service_dir_globs = [raw_service_dir_globs]
        self.service_dir_globs = [
            str(value).strip()
            for value in raw_service_dir_globs
            if str(value).strip()
        ]
        self.require_live_slurm_workers = bool(
            config.get("require_live_slurm_workers", False)
        )
        if (
            self.transport == "filesystem_pool"
            and not self.service_dirs
            and not self.service_dir_globs
        ):
            self.service_dirs = [self.service_dir]
        self._worker_lock = threading.Lock()
        self._next_worker = 0
        self.server_info_path = Path(
            str(config.get("server_info_path", self.service_dir / "sglang_server.json"))
        ).expanduser().resolve()
        self.default_duration = float(config.get("seconds", 8))
        self.fixed_seconds = bool(config.get("fixed_seconds", True))
        self.width = int(config.get("width", 1344))
        self.height = int(config.get("height", 768))
        self.aspect_ratio = str(config.get("aspect_ratio", "auto")).strip() or "auto"
        self.short_edge = int(config.get("short_edge", min(self.width, self.height)))
        self.include_reference_images = bool(config.get("include_reference_images", True))
        self.reference_safety_policy = str(
            config.get("reference_safety_policy", "standard")
        ).strip().lower()
        if self.reference_safety_policy not in {
            "standard",
            "first_frame_only_no_audio",
        }:
            raise ValueError(
                "MiniMax-H3 reference_safety_policy must be 'standard' or "
                "'first_frame_only_no_audio'"
            )
        self.max_reference_images = max(
            0, min(8, int(config.get("max_reference_images", 3)))
        )
        self.max_audio_references = max(
            0, min(3, int(config.get("max_audio_references", 3)))
        )
        raw_audio_transfer = config.get("audio_reference_transfer", ["voice_timbre"])
        if isinstance(raw_audio_transfer, str):
            raw_audio_transfer = [raw_audio_transfer]
        allowed_audio_transfer = {"voice_timbre", "emotion", "rhythm", "delivery"}
        self.audio_reference_transfer = [
            str(value).strip().lower()
            for value in raw_audio_transfer
            if str(value).strip().lower() in allowed_audio_transfer
        ] or ["voice_timbre"]
        self.dialogue_pace = str(config.get("dialogue_pace", "natural")).strip().lower()
        self.prompt_suffix = str(config.get("prompt_suffix", "")).strip()
        self.subtitle_mode = str(config.get("subtitle_mode", "none")).strip().lower()
        self.native_audio_tail_padding_seconds = max(
            0.0, float(config.get("native_audio_tail_padding_seconds", 0.0))
        )
        self.poll_interval_seconds = max(
            0.2, float(config.get("poll_interval_seconds", 5))
        )
        self.health_timeout_seconds = max(
            1.0, float(config.get("worker_startup_timeout_seconds", 120))
        )
        self.request_timeout_seconds = max(
            1.0, float(config.get("request_timeout_seconds", 60))
        )
        self.download_timeout_seconds = max(
            1.0, float(config.get("download_timeout_seconds", 600))
        )
        self.generation_timeout_seconds = max(
            1.0, float(config.get("generation_timeout_seconds", 7200))
        )
        self.filesystem_worker_retries = retry_limit(config.get("filesystem_worker_retries"))
        self.filesystem_max_inflight_per_worker = max(
            1, int(config.get("filesystem_max_inflight_per_worker", 1))
        )
        self.seed_offset = int(
            os.getenv("MINIMAX_H3_SEED_OFFSET", str(config.get("seed_offset", 0)))
        )
        self.num_inference_steps = int(config.get("num_inference_steps", 50))
        self.flow_shift = float(config.get("flow_shift", 12.0))
        self.audio_flow_shift = float(config.get("audio_flow_shift", 3.0))
        raw_context_ir = config.get("context_ir") or {}
        if not isinstance(raw_context_ir, dict):
            raise ValueError("MiniMax-H3 context_ir config must be an object")
        self.context_ir_config = dict(raw_context_ir)
        try:
            configured_prompt_workers = max(
                1,
                min(int(raw_context_ir.get("parallel_workers") or 4), 16),
            )
        except (TypeError, ValueError):
            configured_prompt_workers = 4
        # Keep speculative prefetch bounded by the configured compiler pool.
        # A filesystem transport does not make the upstream multimodal API
        # faster: expanding its implicit default to 16 can saturate that API,
        # make every request miss the handoff deadline, and starve the H3 GPU.
        # Sites that have measured higher upstream capacity may still opt in
        # with ``prefetch_parallel_workers`` explicitly.
        default_prefetch_workers = configured_prompt_workers
        try:
            prefetch_prompt_workers = max(
                1,
                min(
                    int(
                        raw_context_ir.get("prefetch_parallel_workers")
                        or default_prefetch_workers
                    ),
                    16,
                ),
            )
        except (TypeError, ValueError):
            prefetch_prompt_workers = default_prefetch_workers
        self.prompt_compile_workers = max(
            configured_prompt_workers,
            prefetch_prompt_workers,
        )
        self._prompt_compile_semaphore = threading.BoundedSemaphore(
            self.prompt_compile_workers
        )
        configured_context_ir_mode = str(raw_context_ir.get("mode") or "").strip().lower()
        if not configured_context_ir_mode:
            configured_context_ir_mode = (
                "api" if bool(raw_context_ir.get("enabled", False)) else "local"
            )
        if configured_context_ir_mode not in {"local", "api", "gpt"}:
            raise ValueError("MiniMax-H3 context_ir.mode must be 'local', 'api', or 'gpt'")
        self.context_ir_mode = configured_context_ir_mode
        self.context_ir_enabled = configured_context_ir_mode == "api"
        self.gpt_prompt_compiler_enabled = configured_context_ir_mode == "gpt"
        self.context_ir_required = bool(raw_context_ir.get("required", True))
        self.dialogue_text_compile = bool(
            raw_context_ir.get("dialogue_text_compile", True)
        )
        self.visual_grounding_mode = str(
            raw_context_ir.get("visual_grounding") or "auto"
        ).strip().lower()
        visual_grounding_aliases = {
            "required": "always",
            "enabled": "always",
            "disabled": "never",
            "off": "never",
            "on": "always",
        }
        self.visual_grounding_mode = visual_grounding_aliases.get(
            self.visual_grounding_mode,
            self.visual_grounding_mode,
        )
        if self.visual_grounding_mode not in {"always", "auto", "never"}:
            raise ValueError(
                "MiniMax-H3 context_ir.visual_grounding must be "
                "'always', 'auto', or 'never'"
            )

    def generate(
        self,
        image_path: Path,
        output_path: Path,
        *,
        prompt: str,
        duration_seconds: float,
        audio_paths: list[Path] | None = None,
        reference_images: list[Path] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        image_path = Path(image_path).resolve()
        output_path = Path(output_path).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(
                f"MiniMax-H3 reference image does not exist: {image_path}"
            )
        if self.width % 32 or self.height % 32:
            raise ValueError("MiniMax-H3 width and height must both be multiples of 32")

        cues = (metadata or {}).get("subtitle_cues", [])
        speaking_owners = {
            str(cue.get("speaker") or "").strip()
            for cue in cues if isinstance(cue, dict) and str(cue.get("text") or "").strip()
        }
        if self.max_audio_references == 1 and len(speaking_owners) > 1:
            raise ValueError(
                "Single-speaker H3 profile received multiple dialogue owners; "
                "replan into separate shots without dropping or changing dialogue"
            )

        # A logical body shot can contain several native-H3 requests. Dispatch
        # before the per-request audio limit: each child has exactly one owner.
        from shortdrama_pipeline.inference.h3_dialogue_segments import (
            generate_segments,
            should_segment,
        )

        if should_segment(self.config, metadata or {}):
            return generate_segments(
                self, image_path, output_path, prompt=prompt,
                duration=_h3_duration(duration_seconds or self.default_duration),
                audio_paths=[Path(path).expanduser().resolve() for path in (audio_paths or [])],
                reference_images=[Path(path).expanduser().resolve() for path in (reference_images or [])],
                metadata=metadata or {},
            )

        audio = _existing_unique_paths(audio_paths or [])
        if self.reference_safety_policy == "first_frame_only_no_audio":
            audio = []
        elif len(audio) > self.max_audio_references:
            raise ValueError(
                f"MiniMax-H3 accepts at most {self.max_audio_references} audio references per shot"
            )
        audio = audio[: self.max_audio_references]
        metadata = dict(metadata or {})
        # Internal scheduling hint used by the storyboard/H3 pipeline.  It
        # performs the exact prompt preparation below (including Context-IR)
        # but deliberately stops before submitting GPU work.  The normal call
        # then gets a disk-cache hit for the identical accepted keyframe.
        prompt_prefetch_only = bool(metadata.pop("_prompt_prefetch_only", False))
        raw_bindings = [
            item
            for item in (metadata.get("reference_bindings") or [])
            if isinstance(item, dict)
        ]
        reference_pairs: list[tuple[Path, dict[str, Any]]] = []
        seen_reference_paths: set[Path] = set()
        for index, raw_path in enumerate(reference_images or []):
            path = Path(raw_path).expanduser().resolve()
            if not path.is_file() or path == image_path or path in seen_reference_paths:
                continue
            seen_reference_paths.add(path)
            binding = dict(raw_bindings[index]) if index < len(raw_bindings) else {}
            reference_pairs.append((path, binding))
        if self.reference_safety_policy == "first_frame_only_no_audio":
            reference_pairs = []
        elif self.include_reference_images:
            reference_pairs = reference_pairs[: self.max_reference_images]
        else:
            # Keep compact identity crops for every visible planned character,
            # including silent listeners, and designs of props not visible in
            # the opening frame. Ordinary scene/prop context remains disabled.
            reference_pairs = [
                pair
                for pair in reference_pairs
                if bool(pair[1].get("required_for_speaker_identity", False))
                or bool(pair[1].get("required_for_visible_identity", False))
                or bool(pair[1].get("required_for_prop_identity", False))
            ][: self.max_reference_images]
        extra_images = [path for path, _ in reference_pairs]
        metadata["reference_bindings"] = [binding for _, binding in reference_pairs]

        duration = _h3_duration(
            self.default_duration
            if self.fixed_seconds and not metadata.get("h3_speech_segment")
            else duration_seconds or self.default_duration
        )
        images = [image_path, *extra_images]

        def local_ir_prompt() -> str:
            return _h3_reference_prompt(
                str(prompt or "").strip(),
                image_count=len(images),
                audio_count=len(audio),
                audio_reference_mode=str(
                    metadata.get("audio_reference_mode") or "exact_dialogue"
                ),
                audio_reference_speakers=list(
                    metadata.get("audio_reference_speakers") or []
                ),
                audio_reference_transfer=self.audio_reference_transfer,
                dialogue_pace=self.dialogue_pace,
                metadata=metadata,
            )

        # A network compiler authors the six-section IR once. Do not make it
        # rewrite an already expanded local IR full of duplicate guardrails.
        # Specialized montage/legacy off-screen contracts keep their existing
        # representation until a compact equivalent has been validated.
        audio_only_ids = set((metadata.get('visual_directive') or {}).get('audio_only_subject_ids', []))
        brief_input = bool(
            (self.context_ir_enabled or self.gpt_prompt_compiler_enabled)
            and self.context_ir_config.get("input_format", "shot_brief") == "shot_brief"
            and not metadata.get("montage_keyframes")
            and not metadata.get("internal_coverage_cuts")
            and not metadata.get("external_offscreen_dialogue")
            and not str(prompt or "").lstrip().startswith("subject_definitions:")
            and not any(b.get("is_embedded") or (
                            not b.get("is_visible", True) and b.get('subject_id') not in audio_only_ids)
                        for b in metadata.get("speaking_subject_bindings", []) if isinstance(b, dict))
        )
        if brief_input:
            from shortdrama_pipeline.inference.shot_brief import build_shot_brief

            if audio and str(metadata.get("audio_reference_mode") or "exact_dialogue") != "character_voice":
                raise ValueError("H3 brief audio references must use character_voice mode")
            draft_prompt = build_shot_brief(
                metadata=metadata, image_count=len(images), audio_count=len(audio),
                audio_speakers=list(metadata.get("audio_reference_speakers") or []),
                duration=duration, dialogue_pace=self.dialogue_pace,
                fallback_action=str(prompt or "").strip(),
            )
        else:
            draft_prompt = local_ir_prompt()
        if self.prompt_suffix:
            facts = parse_shot_brief(draft_prompt)
            if facts is not None:
                facts["additional_instruction"] = self.prompt_suffix
                draft_prompt = json.dumps(facts, ensure_ascii=False, indent=2)
            else:
                draft_prompt = f"{draft_prompt}\n\n{self.prompt_suffix}".strip()

        prompt_compiler_metadata: dict[str, Any] = {
            "mode": self.context_ir_mode,
            "compiler": "h3_ref2va_local_v1",
            "status": "local_compiled",
            "input_format": "shot_brief" if brief_input else "local_ir",
        }
        context_ir_metadata: dict[str, Any] = {}
        final_prompt = draft_prompt
        visual_grounding_reasons = _visual_grounding_reasons(metadata)
        network_compiler_configured = (
            self.context_ir_enabled or self.gpt_prompt_compiler_enabled
        )
        has_dialogue = bool(re.search(r"<d>.*?</d>", draft_prompt, flags=re.DOTALL))
        use_text_compile = bool(
            self.gpt_prompt_compiler_enabled
            and (brief_input or (self.dialogue_text_compile and has_dialogue))
        )
        use_visual_grounding = network_compiler_configured and (
            self.visual_grounding_mode == "always"
            or (
                self.visual_grounding_mode == "auto"
                and bool(visual_grounding_reasons)
            )
        )
        prompt_compiler_metadata.update(
            {
                "visual_grounding": self.visual_grounding_mode,
                "visual_grounding_used": use_visual_grounding,
                "visual_grounding_reasons": visual_grounding_reasons,
                "text_compile": use_text_compile,
                "dialogue_text_compile": use_text_compile and has_dialogue,
                "silent_text_compile": use_text_compile and not has_dialogue,
            }
        )
        if self.context_ir_enabled and (use_visual_grounding or brief_input):
            try:
                with self._prompt_compile_semaphore:
                    final_prompt, context_ir_metadata = self._expand_context_ir(
                        draft_prompt=draft_prompt,
                        images=images,
                        audio=audio,
                        duration=duration,
                        output_path=output_path,
                    )
            except Exception as error:
                if self.context_ir_required or brief_input:
                    raise
                context_ir_metadata = {
                    "enabled": True,
                    "status": "fallback",
                    "error": str(error),
                }
                final_prompt = local_ir_prompt()
                prompt_compiler_metadata["status"] = "local_fallback"
                print(
                    "[minimax-h3] Context-IR failed; using the auditable draft "
                    f"prompt because context_ir.required=false: {error}",
                    flush=True,
                )
            else:
                prompt_compiler_metadata.update(
                    {
                        "compiler": "minimax_h3_context_ir_api",
                        "status": str(context_ir_metadata.get("status") or "compiled"),
                    }
                )
        elif self.gpt_prompt_compiler_enabled and (
            use_visual_grounding or use_text_compile
        ):
            from shortdrama_pipeline.inference.prompt_compiler import (
                compile_h3_prompt_with_gpt,
            )

            try:
                with self._prompt_compile_semaphore:
                    final_prompt, context_ir_metadata = compile_h3_prompt_with_gpt(
                        draft_prompt=draft_prompt,
                        images=images,
                        audio=audio,
                        duration=duration,
                        output_path=output_path,
                        config=self.context_ir_config,
                        include_image_payloads=use_visual_grounding,
                    )
            except Exception as error:
                if self.context_ir_required or brief_input:
                    raise
                context_ir_metadata = {
                    "enabled": True,
                    "status": "fallback",
                    "compiler": "gpt5.6_context_ir_distilled",
                    "error": str(error),
                }
                final_prompt = local_ir_prompt()
                prompt_compiler_metadata["status"] = "local_fallback"
                print(
                    "[minimax-h3] GPT prompt compiler failed; using the auditable "
                    f"local draft because context_ir.required=false: {error}",
                    flush=True,
                )
            else:
                prompt_compiler_metadata.update(
                    {
                        "compiler": "gpt5.6_context_ir_distilled",
                        "status": str(context_ir_metadata.get("status") or "compiled"),
                        "compile_scope": (
                            "visual_grounded"
                            if use_visual_grounding
                            else "dialogue_text_only" if has_dialogue else "silent_action_text_only"
                        ),
                    }
                )
        elif network_compiler_configured:
            final_prompt = local_ir_prompt()
            context_ir_metadata = {
                "enabled": False,
                "status": "visual_grounding_skipped",
                "mode": self.visual_grounding_mode,
                "reasons": visual_grounding_reasons,
            }
            prompt_compiler_metadata["status"] = "visual_grounding_skipped"

        if parse_shot_brief(final_prompt) is not None:
            raise ValueError(
                "H3 shot facts require an LLM-authored prompt; enable the Context-IR "
                "prompt compiler. Uncompiled facts cannot be submitted to H3."
            )

        if network_compiler_configured:
            write_text(
                output_path.with_suffix(output_path.suffix + ".pre-context-ir.prompt.txt"),
                draft_prompt,
            )

        # Keep deterministic validation evidence beside the exact prompt used.
        # Without this, the frontend exposed only "validation_fallback" and
        # silently discarded the reason, which made quality regressions such as
        # a disappearing prop unnecessarily difficult to diagnose.
        for key in ("validation", "validation_errors", "attempts", "example_ids"):
            if key in context_ir_metadata:
                prompt_compiler_metadata[key] = context_ir_metadata[key]

        prompt_compiler_metadata.update(
            {
                "draft_chars": len(draft_prompt),
                "output_chars": len(final_prompt),
                "network_request": (
                    use_visual_grounding or use_text_compile or (self.context_ir_enabled and brief_input)
                ),
            }
        )
        write_json(
            output_path.with_suffix(output_path.suffix + ".prompt-compiler.json"),
            prompt_compiler_metadata,
        )

        # Persist the provider-specific prompt, after all wrapping and suffixes,
        # so the sibling media record exposes exactly what the model received.
        write_text(
            output_path.with_suffix(output_path.suffix + ".prompt.txt"),
            final_prompt,
        )

        if prompt_prefetch_only:
            return AssetResult(
                path=output_path,
                provider=self.provider_name,
                kind="video_prompt_prefetch",
                metadata={
                    "prompt_compiler": prompt_compiler_metadata,
                    "context_ir": context_ir_metadata,
                    "prefetch_only": True,
                },
            )

        payload = {
            "task": "ref2va",
            "prompt": final_prompt,
            "conditions": [
                *(
                    {"type": "image", "uri": path.as_uri(), "role": "reference"}
                    for path in images
                ),
                *(
                    {"type": "audio", "uri": path.as_uri(), "role": "reference"}
                    for path in audio
                ),
            ],
            "target": {
                "short_edge": self.short_edge,
                "aspect_ratio": self.aspect_ratio,
                "duration_seconds": duration,
            },
            "seed": _request_seed(
                metadata,
                seed_offset=(
                    self.seed_offset + int(metadata.get("seed_offset", 0))
                ),
            ),
            "num_inference_steps": self.num_inference_steps,
            "flow_shift": self.flow_shift,
            "audio_flow_shift": self.audio_flow_shift,
        }
        # Keep the actual transport input after the worker replaces job.json
        # with its completion record. This also follows best-candidate restores.
        write_json(output_path.with_suffix(output_path.suffix + ".request.json"),
                   {"schema_version": 1, "output_path": str(output_path), "payload": payload})
        if self.transport == "filesystem_pool":
            completed = None
            for worker_attempt in range(self.filesystem_worker_retries + 1):
                try:
                    completed = self._generate_with_filesystem_worker(
                        payload=payload,
                        output_path=output_path,
                    )
                    break
                except Exception as error:
                    if (
                        worker_attempt >= self.filesystem_worker_retries
                        or not _retryable_filesystem_worker_failure(error)
                    ):
                        raise
                    output_path.unlink(missing_ok=True)
                    print(
                        "[minimax-h3] filesystem worker returned no usable result; "
                        f"retrying on another worker ({worker_attempt + 2}/"
                        f"{self.filesystem_worker_retries + 1})",
                        flush=True,
                    )
            if completed is None:
                raise RuntimeError("MiniMax-H3 filesystem worker produced no result")
            request_id = str(completed["id"])
            endpoint = str(completed.get("worker_dir") or "filesystem_pool")
        else:
            endpoint = self._wait_for_server()
            completed, request_id = self._generate_with_http_server(
                endpoint=endpoint,
                payload=payload,
                output_path=output_path,
            )

        print(f"[minimax-h3] completed job {request_id} for {output_path.name}", flush=True)

        result_metadata = {
            "model": "MiniMax-H3-Base-Ref2VA",
            "model_path": self.model_path,
            "request_id": request_id,
            "endpoint": endpoint,
            "transport": self.transport,
            "duration": duration,
            "width": self.width,
            "height": self.height,
            "input_reference_sent": True,
            "audio_reference_sent": bool(audio),
            "reference_safety_policy": self.reference_safety_policy,
            "audio_paths": [str(path) for path in audio],
            "reference_images": [str(path) for path in extra_images],
            "native_audio": True,
            "inference_time_s": completed.get("inference_time_s"),
            "generation_wall_s": completed.get("generation_wall_s"),
            "queue_wait_s": completed.get("queue_wait_s"),
            "worker_index": completed.get("worker_index"),
            "worker_host": completed.get("host"),
            "optimization_profile": completed.get("profile"),
            "prompt_compiler": prompt_compiler_metadata,
            "context_ir": context_ir_metadata,
            "peak_memory_mb": completed.get(
                "peak_memory_mb", completed.get("peak_memory_mb_per_gpu")
            ),
            **metadata,
        }
        return self._finalize_native_output(output_path, result_metadata, duration, completed)

    def _finalize_native_output(
        self, output_path: Path, result_metadata: dict[str, Any], duration: float,
        completed: dict[str, Any],
    ) -> AssetResult:
        """Apply the normal tail/subtitle policy once to a completed video."""
        if self.native_audio_tail_padding_seconds > 0 and not result_metadata.get("_skip_native_tail_padding"):
            from .local import append_silent_media_tail, _probe_video_duration

            applied_tail_seconds = self.native_audio_tail_padding_seconds
            minimum_duration = _optional_positive_float(
                result_metadata.get("minimum_output_duration_seconds")
            )
            if result_metadata.get("omit_reply_padding") and not result_metadata.get("sync_duration_seconds"):
                cue_end = max(
                    (_optional_positive_float(cue.get("end_seconds"))
                     for cue in (result_metadata.get("subtitle_cues") or []) if isinstance(cue, dict)),
                    default=0.0,
                )
                if cue_end and minimum_duration > 0:
                    minimum_duration = min(minimum_duration, cue_end)
            measured_duration = 0.0
            if minimum_duration > 0:
                measured_duration = _probe_video_duration(output_path)
                if measured_duration > 0:
                    applied_tail_seconds = _minimum_required_tail_seconds(
                        measured_duration=measured_duration,
                        minimum_duration=minimum_duration,
                        fps=int(self.config.get("fps") or 24),
                    )
            if applied_tail_seconds > 0:
                append_silent_media_tail(
                    output_path,
                    applied_tail_seconds,
                    config=self.config,
                    source_duration_seconds=(measured_duration or duration),
                    has_audio=True,
                )
            result_metadata["native_audio_tail_padding_seconds"] = applied_tail_seconds
            result_metadata["native_audio_tail_padding_configured_seconds"] = (
                self.native_audio_tail_padding_seconds
            )
            if minimum_duration > 0:
                result_metadata["minimum_output_duration_seconds"] = minimum_duration
                result_metadata["native_audio_tail_source_duration_seconds"] = measured_duration
        subtitle_cues = result_metadata.get("subtitle_cues")
        if (
            self.subtitle_mode == "burn"
            and not bool(result_metadata.get("defer_subtitle_burn", False))
            and isinstance(subtitle_cues, list)
            and subtitle_cues
        ):
            from .local import burn_subtitle_cues

            burn_subtitle_cues(output_path, subtitle_cues, config=self.config)
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="video",
            metadata={**result_metadata, "server_response": completed},
        )

    def _expand_context_ir(
        self,
        *,
        draft_prompt: str,
        images: list[Path],
        audio: list[Path],
        duration: float,
        output_path: Path,
    ) -> tuple[str, dict[str, Any]]:
        """Compile multimodal references into the official H3-Base context IR."""
        config = self.context_ir_config
        api_key_env = str(config.get("api_key_env", "MINIMAX_API_KEY")).strip()
        api_key = os.environ.get(api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(
                f"MiniMax H3-Context-IR requires {api_key_env}; configure it in api.env"
            )
        api_base_env = str(config.get("api_base_env", "MINIMAX_API_BASE")).strip()
        api_base = (
            os.environ.get(api_base_env, "").strip()
            or str(config.get("api_base", "https://api.minimax.io")).strip()
        ).rstrip("/")
        public_base_env = str(
            config.get("public_media_base_url_env", "SHORTDRAMA_PUBLIC_BASE_URL")
        ).strip()
        public_base = (
            os.environ.get(public_base_env, "").strip()
            or str(config.get("public_media_base_url", "")).strip()
        )
        if not public_base:
            raise RuntimeError(
                "MiniMax H3-Context-IR needs a public media URL; configure "
                f"{public_base_env} to the current web/tunnel origin"
            )
        public_token_env = str(
            config.get("public_media_token_env", "SHORTDRAMA_PUBLIC_TOKEN")
        ).strip()
        public_token = (
            os.environ.get(public_token_env, "").strip()
            or str(config.get("public_media_token", "")).strip()
        )
        media_root = Path(
            str(config.get("public_media_root", Path.cwd()))
        ).expanduser().resolve()
        image_urls = [
            _public_media_url(path, media_root, public_base, public_token)
            for path in images
        ]
        audio_urls = [
            _public_media_url(path, media_root, public_base, public_token)
            for path in audio
        ]
        signature = _context_ir_signature(
            draft_prompt=draft_prompt,
            media_paths=[*images, *audio],
            duration=duration,
            ratio=str(config.get("ratio", "16:9")),
        )
        response_path = output_path.with_suffix(
            output_path.suffix + ".context-ir.json"
        )
        if response_path.is_file():
            try:
                cached = json.loads(response_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cached = {}
            cached_prompt = _context_ir_prompt(cached)
            if cached.get("input_signature") == signature and cached_prompt:
                write_text(
                    output_path.with_suffix(
                        output_path.suffix + ".context-ir.prompt.txt"
                    ),
                    cached_prompt,
                )
                return cached_prompt, {
                    "enabled": True,
                    "status": "cached",
                    "task_id": str(cached.get("task_id") or ""),
                    "input_signature": signature,
                }

        content: list[dict[str, Any]] = [{"type": "text", "text": draft_prompt}]
        content.extend(
            {
                "type": "image_url",
                "image_url": {"url": url},
                "role": "reference_image",
            }
            for url in image_urls
        )
        content.extend(
            {
                "type": "audio_url",
                "audio_url": {"url": url},
                "role": "reference_audio",
            }
            for url in audio_urls
        )
        request_payload = {
            "model": str(config.get("model", "MiniMax-H3")),
            "content": content,
            "duration": int(round(duration)),
            "ratio": str(config.get("ratio", "16:9")),
        }
        write_json(
            output_path.with_suffix(output_path.suffix + ".context-ir.request.json"),
            {**request_payload, "input_signature": signature},
        )
        submission = self._context_ir_request_json(
            f"{api_base}/v2/h3_context_ir",
            method="POST",
            api_key=api_key,
            payload=request_payload,
        )
        task_id = str(submission.get("task_id") or "").strip()
        if not task_id:
            raise RuntimeError(
                f"MiniMax H3-Context-IR did not return task_id: {submission}"
            )
        deadline = time.monotonic() + max(
            1.0, float(config.get("generation_timeout_seconds", 900))
        )
        poll_seconds = max(0.5, float(config.get("poll_interval_seconds", 2)))
        result: dict[str, Any] = {}
        while time.monotonic() < deadline:
            result = self._context_ir_request_json(
                f"{api_base}/v2/query/video_generation/"
                f"{urllib.parse.quote(task_id, safe='')}",
                method="GET",
                api_key=api_key,
            )
            task = result.get("task") if isinstance(result.get("task"), dict) else {}
            status = str(task.get("status") or result.get("status") or "").lower()
            expanded_prompt = _context_ir_prompt(result)
            if expanded_prompt and status in {"", "succeeded", "success", "completed", "done"}:
                stored = {
                    **result,
                    "task_id": task_id,
                    "input_signature": signature,
                }
                write_json(response_path, stored)
                write_text(
                    output_path.with_suffix(
                        output_path.suffix + ".context-ir.prompt.txt"
                    ),
                    expanded_prompt,
                )
                return expanded_prompt, {
                    "enabled": True,
                    "status": "compiled",
                    "task_id": task_id,
                    "input_signature": signature,
                    "usage": task.get("usage"),
                }
            if status in {"failed", "error", "cancelled", "canceled"}:
                raise RuntimeError(f"MiniMax H3-Context-IR failed: {result}")
            time.sleep(poll_seconds)
        raise TimeoutError(
            "MiniMax H3-Context-IR did not finish within "
            f"{float(config.get('generation_timeout_seconds', 900)):g}s: {task_id}"
        )

    def _context_ir_request_json(
        self,
        url: str,
        *,
        method: str,
        api_key: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        body = None
        headers = {"Authorization": f"Bearer {api_key}"}
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        timeout = max(
            1.0,
            float(self.context_ir_config.get("request_timeout_seconds", 120)),
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"MiniMax H3-Context-IR HTTP {error.code} from {url}: {detail[:2000]}"
            ) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise RuntimeError(
                f"MiniMax H3-Context-IR request failed for {url}: {error}"
            ) from error
        if not isinstance(decoded, dict):
            raise RuntimeError(
                f"MiniMax H3-Context-IR returned a non-object response from {url}"
            )
        return decoded

    def _generate_with_http_server(
        self,
        *,
        endpoint: str,
        payload: dict[str, Any],
        output_path: Path,
    ) -> tuple[dict[str, Any], str]:
        response = self._request_json(
            f"{endpoint}/v1/videos", method="POST", payload=payload
        )
        request_id = str(response.get("id") or "").strip()
        if not request_id:
            raise RuntimeError(
                f"MiniMax-H3 submission did not return a video id: {response}"
            )

        ensure_dir(output_path.parent)
        job_path = output_path.with_suffix(output_path.suffix + ".job.json")
        _archive_previous_job_record(job_path)
        write_json(
            job_path,
            {
                **response,
                "provider": self.provider_name,
                "endpoint": endpoint,
                "state": "submitted",
            },
        )
        print(f"[minimax-h3] submitted job {request_id} for {output_path.name}", flush=True)
        completed = self._poll_video(endpoint, request_id)
        self._materialize_video(endpoint, request_id, completed, output_path)
        completed_record = {
            **completed,
            "provider": self.provider_name,
            "endpoint": endpoint,
            "state": "completed",
        }
        write_json(job_path, completed_record)
        return completed, request_id

    def _generate_with_filesystem_worker(
        self,
        *,
        payload: dict[str, Any],
        output_path: Path,
    ) -> dict[str, Any]:
        request_id = uuid.uuid4().hex
        ensure_dir(output_path.parent)
        submitted_at = time.time()
        job_path = output_path.with_suffix(output_path.suffix + ".job.json")
        _archive_previous_job_record(job_path)
        # Provider instances are created per run. Coordinate submissions across
        # all runs so they do not all enqueue their first request on worker 0.
        with _FILESYSTEM_POOL_SUBMIT_LOCK:
            worker_index, worker_dir = self._select_filesystem_worker()
            requests_dir = ensure_dir(worker_dir / "requests")
            responses_dir = ensure_dir(worker_dir / "responses")
            request_path = requests_dir / f"{request_id}.json"
            response_path = responses_dir / f"{request_id}.json"
            request_record = {
                "schema_version": 1,
                "id": request_id,
                "submitted_at": submitted_at,
                "worker_index": worker_index,
                "output_path": str(output_path),
                "payload": payload,
            }
            write_json(
                job_path,
                {
                    **request_record,
                    "provider": self.provider_name,
                    "transport": self.transport,
                    "worker_dir": str(worker_dir),
                    "state": "submitted",
                },
            )
            write_json(request_path, request_record)
        print(
            f"[minimax-h3] submitted job {request_id} to worker {worker_index} "
            f"for {output_path.name}",
            flush=True,
        )

        deadline = time.monotonic() + self.generation_timeout_seconds
        while time.monotonic() < deadline:
            self._raise_if_cancelled()
            if response_path.is_file():
                try:
                    response = json.loads(response_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    time.sleep(self.poll_interval_seconds)
                    continue
                state = str(response.get("state") or response.get("status") or "").lower()
                if state in {"failed", "error", "cancelled", "canceled"}:
                    write_json(job_path, {**response, "provider": self.provider_name})
                    raise RuntimeError(
                        f"MiniMax-H3 filesystem worker failed: {response.get('error') or response}"
                    )
                if state in {"completed", "succeeded", "done", "success"}:
                    if not output_path.is_file() or output_path.stat().st_size < 1024:
                        raise RuntimeError(
                            f"MiniMax-H3 worker completed without a valid MP4: {output_path}"
                        )
                    completed = {
                        **response,
                        "id": request_id,
                        "submitted_at": submitted_at,
                        "worker_index": worker_index,
                        "worker_dir": str(worker_dir),
                        "queue_wait_s": float(response.get("started_at", submitted_at))
                        - submitted_at,
                    }
                    write_json(job_path, {**completed, "provider": self.provider_name})
                    response_path.unlink(missing_ok=True)
                    return completed
            time.sleep(self.poll_interval_seconds)
        raise TimeoutError(
            "MiniMax-H3 filesystem worker did not finish within "
            f"{self.generation_timeout_seconds:g}s: {request_id}"
        )

    def _select_filesystem_worker(self) -> tuple[int, Path]:
        deadline = time.monotonic() + self.generation_timeout_seconds
        while time.monotonic() < deadline:
            self._raise_if_cancelled()
            workers = self._wait_for_filesystem_workers()
            ranked: list[tuple[int, int, str, Path]] = []
            for worker in workers:
                try:
                    state = json.loads(
                        (worker / "worker.json").read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError, TypeError):
                    continue
                status = str(state.get("status") or "").lower()
                queued = len(list((worker / "requests").glob("*.json")))
                active = 1 if status == "busy" else 0
                ranked.append((queued + active, queued, str(worker), worker))
            if ranked:
                ranked.sort(key=lambda item: (item[0], item[1], item[2]))
                load, _, _, worker = ranked[0]
                if load < self.filesystem_max_inflight_per_worker:
                    return self._filesystem_workers().index(worker), worker
            time.sleep(min(self.poll_interval_seconds, 1.0))
        raise TimeoutError(
            "MiniMax-H3 filesystem pool had no free worker slot within "
            f"{self.generation_timeout_seconds:g}s"
        )

    def _raise_if_cancelled(self) -> None:
        if callable(self.cancel_check):
            self.cancel_check()

    def _filesystem_workers(self) -> list[Path]:
        workers = list(self.service_dirs)
        for pattern in self.service_dir_globs:
            workers.extend(Path(value).resolve() for value in sorted(glob.glob(pattern)))
        deduplicated: list[Path] = []
        seen: set[str] = set()
        for worker in workers:
            identity = str(worker)
            if identity in seen:
                continue
            seen.add(identity)
            deduplicated.append(worker)
        return deduplicated

    def _wait_for_filesystem_workers(self) -> list[Path]:
        deadline = time.monotonic() + self.health_timeout_seconds
        last_states: dict[str, Any] = {}
        while time.monotonic() < deadline:
            live_slurm_workers: set[str] | None = None
            if self.require_live_slurm_workers:
                from shortdrama_pipeline.inference.runtime import live_h3_workers

                live_slurm_workers = {
                    str(path)
                    for path in live_h3_workers(
                        {
                            "service_dirs": [str(path) for path in self.service_dirs],
                            "service_dir_globs": list(self.service_dir_globs),
                        }
                    )
                }
            states: dict[str, Any] = {}
            available: list[Path] = []
            for worker_dir in self._filesystem_workers():
                path = worker_dir / "worker.json"
                try:
                    state = json.loads(path.read_text(encoding="utf-8"))
                    states[str(worker_dir)] = state
                    if (
                        str(state.get("status") or "").lower() in {"ready", "busy"}
                        and (
                            live_slurm_workers is None
                            or str(worker_dir) in live_slurm_workers
                        )
                    ):
                        available.append(worker_dir)
                except (OSError, json.JSONDecodeError):
                    states[str(worker_dir)] = "missing"
            if available:
                return available
            last_states = states
            time.sleep(min(self.poll_interval_seconds, 2.0))
        raise RuntimeError(
            "MiniMax-H3 filesystem worker pool is not ready: "
            f"{last_states}"
        )

    def _resolve_endpoint(self) -> str:
        if self.endpoint_env:
            value = os.environ.get(self.endpoint_env, "").strip().rstrip("/")
            if value:
                return value
        if self.endpoint:
            return self.endpoint
        try:
            payload = json.loads(self.server_info_path.read_text(encoding="utf-8"))
            value = str(payload.get("endpoint") or payload.get("url") or "").strip()
            if value:
                return value.rstrip("/")
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
        raise RuntimeError(
            "MiniMax-H3 SGLang endpoint is not configured. Set "
            f"{self.endpoint_env or 'MINIMAX_H3_SERVER_URL'} or start "
            "scripts/launchers/run_minimax_h3_sol_ref2va_8gpu_pool_srun.sh."
        )

    def _wait_for_server(self) -> str:
        deadline = time.monotonic() + self.health_timeout_seconds
        last_error: Exception | None = None
        endpoint = ""
        while time.monotonic() < deadline:
            try:
                endpoint = self._resolve_endpoint()
                health = self._request_json(
                    f"{endpoint}/health",
                    method="GET",
                    timeout_seconds=min(self.request_timeout_seconds, 10),
                )
                if str(health.get("status") or "").lower() == "ok":
                    return endpoint
            except Exception as error:  # Server may still be loading its weights.
                last_error = error
            time.sleep(min(self.poll_interval_seconds, 2.0))
        raise RuntimeError(
            f"MiniMax-H3 SGLang server is not healthy at {endpoint or 'unresolved endpoint'}: "
            f"{last_error}"
        )

    def _poll_video(self, endpoint: str, request_id: str) -> dict[str, Any]:
        quoted_id = urllib.parse.quote(request_id, safe="")
        deadline = time.monotonic() + self.generation_timeout_seconds
        while time.monotonic() < deadline:
            detail = self._request_json(
                f"{endpoint}/v1/videos/{quoted_id}", method="GET"
            )
            status = str(detail.get("status") or "").strip().lower()
            if status in {"completed", "succeeded", "done", "success"}:
                return detail
            if status in {"failed", "error", "cancelled", "canceled"}:
                raise RuntimeError(f"MiniMax-H3 video generation failed: {detail}")
            time.sleep(self.poll_interval_seconds)
        raise TimeoutError(
            "MiniMax-H3 video generation did not finish within "
            f"{self.generation_timeout_seconds:g}s: {request_id}"
        )

    def _materialize_video(
        self,
        endpoint: str,
        request_id: str,
        response: dict[str, Any],
        output_path: Path,
    ) -> None:
        candidates = [response.get("file_path"), *(response.get("file_paths") or [])]
        source = next(
            (
                Path(str(value)).expanduser().resolve()
                for value in candidates
                if value and Path(str(value)).expanduser().resolve().is_file()
            ),
            None,
        )
        temporary = output_path.with_suffix(output_path.suffix + ".download")
        if source is not None:
            shutil.copyfile(source, temporary)
        else:
            quoted_id = urllib.parse.quote(request_id, safe="")
            request = urllib.request.Request(
                f"{endpoint}/v1/videos/{quoted_id}/content", method="GET"
            )
            with urllib.request.urlopen(
                request, timeout=self.download_timeout_seconds
            ) as response_stream, temporary.open("wb") as output_stream:
                shutil.copyfileobj(response_stream, output_stream)
        if temporary.stat().st_size < 1024:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(
                f"MiniMax-H3 completed without a valid MP4: {output_path}"
            )
        temporary.replace(output_path)

    def _request_json(
        self,
        url: str,
        *,
        method: str,
        payload: dict[str, Any] | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        body = None
        headers: dict[str, str] = {}
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(
                request, timeout=timeout_seconds or self.request_timeout_seconds
            ) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"MiniMax-H3 HTTP {error.code} from {url}: {detail[:2000]}"
            ) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise RuntimeError(f"MiniMax-H3 request failed for {url}: {error}") from error
        if not isinstance(decoded, dict):
            raise RuntimeError(f"MiniMax-H3 returned a non-object response from {url}")
        return decoded


def _optional_positive_float(value: Any) -> float:
    try:
        return max(0.0, float(value or 0.0))
    except (TypeError, ValueError):
        return 0.0


def _minimum_required_tail_seconds(
    *,
    measured_duration: float,
    minimum_duration: float,
    fps: int,
) -> float:
    """Return only the missing duration, ignoring at most one frame."""
    measured = max(0.0, float(measured_duration))
    required = max(0.0, float(minimum_duration))
    tolerance = 1.0 / max(1, int(fps))
    deficit = required - measured
    return 0.0 if deficit <= tolerance else deficit


def _existing_unique_paths(paths: list[Path]) -> list[Path]:
    output: list[Path] = []
    seen: set[str] = set()
    for candidate in paths:
        path = Path(candidate).expanduser().resolve()
        identity = str(path)
        if not path.is_file() or identity in seen:
            continue
        seen.add(identity)
        output.append(path)
    return output


def _public_media_url(
    path: Path,
    media_root: Path,
    public_base_url: str,
    access_token: str = "",
) -> str:
    """Map a local pipeline artifact to the web server's authenticated media route."""
    resolved = Path(path).expanduser().resolve()
    root = Path(media_root).expanduser().resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as error:
        raise RuntimeError(
            f"Context-IR media is outside public_media_root {root}: {resolved}"
        ) from error
    parsed = urllib.parse.urlsplit(str(public_base_url).strip())
    if not parsed.scheme or not parsed.netloc:
        raise RuntimeError(
            f"Invalid Context-IR public media base URL: {public_base_url!r}"
        )
    media_path = "/".join(
        part
        for part in (
            parsed.path.rstrip("/"),
            "media",
            urllib.parse.quote(relative.as_posix(), safe="/"),
        )
        if part
    )
    if not media_path.startswith("/"):
        media_path = "/" + media_path
    query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    if access_token and not any(key == "token" for key, _ in query):
        query.append(("token", access_token))
    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, media_path, urllib.parse.urlencode(query), "")
    )


def _context_ir_signature(
    *,
    draft_prompt: str,
    media_paths: list[Path],
    duration: float,
    ratio: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(str(draft_prompt).encode("utf-8"))
    digest.update(f"\0duration={float(duration):.3f}\0ratio={ratio}".encode("utf-8"))
    for value in media_paths:
        path = Path(value).expanduser().resolve()
        stat = path.stat()
        digest.update(
            f"\0{path}\0{stat.st_size}\0{stat.st_mtime_ns}".encode("utf-8")
        )
    return digest.hexdigest()


def _context_ir_prompt(response: dict[str, Any]) -> str:
    task = response.get("task")
    task = task if isinstance(task, dict) else {}
    content = task.get("content")
    content = content if isinstance(content, dict) else {}
    return str(content.get("prompt") or "").strip()


def _h3_duration(value: float) -> float:
    return max(4.0, min(15.0, float(value)))


def _h3_reference_prompt(
    prompt: str, *, image_count: int, audio_count: int,
    audio_reference_mode: str, audio_reference_speakers: list[Any],
    audio_reference_transfer: list[str] | None = None,
    dialogue_pace: str = "natural", metadata: dict[str, Any] | None = None,
) -> str:
    """Build the same grounded request used by the standard LLM compiler."""
    from shortdrama_pipeline.inference.shot_brief import build_shot_brief

    metadata = metadata or {}
    if audio_count and audio_reference_mode != "character_voice":
        raise ValueError("H3 audio must be character_voice references; dialogue stays in <d> blocks")
    if len(metadata.get("montage_keyframes") or []) > 1:
        raise ValueError("Generate montage beats as separate single-take clips, then join them")
    return build_shot_brief(
        metadata=metadata, image_count=image_count, audio_count=audio_count,
        audio_speakers=audio_reference_speakers,
        duration=_h3_duration(float(metadata.get("resolved_duration_seconds") or 6)),
        dialogue_pace=dialogue_pace, fallback_action=str(prompt or "").strip(),
    )



def _request_seed(
    metadata: dict[str, Any] | None,
    *,
    seed_offset: int = 0,
) -> int:
    shot_id = str((metadata or {}).get("shot_id") or "minimax-h3")
    base_seed = sum(
        (index + 1) * ord(char) for index, char in enumerate(shot_id)
    )
    return (base_seed + int(seed_offset)) % (2**31)


def _retryable_filesystem_worker_failure(error: Exception) -> bool:
    """Identify worker-local empty-output failures that are safe to fail over."""
    text = str(error).lower()
    return any(
        marker in text
        for marker in (
            "expected one minimax-h3 result, got none",
            "completed without a valid mp4",
            "returned no usable output file",
            "stale file handle",
            "worker_restart_required",
            "cuda error",
            "nccl",
        )
    )
