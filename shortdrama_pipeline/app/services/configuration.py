"""Bind run settings, duration overrides, media tools, and cancellation checks."""
from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any

from shortdrama_pipeline.app.runtime_config import apply_target_aspect_ratio


class AppConfigurationService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _resolve_config_path(self, config_path: str | Path) -> tuple[Path, bool]:
        app = self.application
        return app.resolve_config_path(app.ROOT, config_path)

    def _public_config_path(self, path: Path) -> str:
        app = self.application
        return app.public_config_path(app.ROOT, path)

    def _config_from_body(self, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        config_path = str(body.get("config") or app.DEFAULT_CONFIG)
        path, migrated = app._resolve_config_path(config_path)
        if migrated:
            body["config"] = app._public_config_path(path)
        config = app.load_config(path)
        if body.get("target_aspect_ratio") is not None:
            apply_target_aspect_ratio(config, body["target_aspect_ratio"])
        reference_short_edge = body.get("reference_image_short_edge")
        if reference_short_edge is not None:
            edge = int(reference_short_edge)
            if edge < 128 or edge > 2048 or edge % 32:
                raise ValueError("reference_image_short_edge must be 128..2048 and divisible by 32")
            runtime = config.setdefault("runtime", {})
            environment = runtime.setdefault("environment", {})
            environment["H3_REF2VA_REFERENCE_RESIZE_MODE"] = "short_edge"
            environment["H3_REF2VA_TARGET_SHORT_EDGE"] = str(edge)
            requested_allow_upscale = body.get("reference_image_allow_upscale")
            if requested_allow_upscale is None:
                # Supplying only a short-edge override must not silently flip the
                # config's resident pool from ``up1`` to ``up0``.  Besides changing
                # image conditioning, that used to launch a second 8-GPU service
                # and let concurrent frontend work target different queue roots.
                configured_allow_upscale = str(
                    environment.get("H3_REF2VA_ALLOW_UPSCALE", "0")
                ).strip().lower()
                allow_upscale = configured_allow_upscale in {
                    "1", "true", "yes", "on",
                }
            else:
                allow_upscale = bool(requested_allow_upscale)
            environment["H3_REF2VA_ALLOW_UPSCALE"] = "1" if allow_upscale else "0"
            base_root = str(
                environment.get("MINIMAX_H3_SOL_SERVICE_ROOT")
                or environment.get("MINIMAX_H3_SERVICE_ROOT")
                or "outputs/minimax_h3_reference_service"
            ).rstrip("/")
            # Config files may already point at a resolution-specific resident
            # pool.  Reapplying the same frontend override must select that pool,
            # not create ``..._refse1024_up1_refse1024_up1`` and request another
            # eight GPUs.  Strip every legacy variant suffix before selecting the
            # requested variant; this also lets a 2K/1K/512 comparison switch
            # cleanly between sibling pools.
            pool_root = re.sub(r"(?:_refse\d+_up[01])+$", "", base_root)
            service_root = f"{pool_root}_refse{edge}_up{int(allow_upscale)}"
            environment["MINIMAX_H3_SOL_SERVICE_ROOT"] = service_root
            i2v = config.setdefault("i2v", {})
            configured_dirs = i2v.get("service_dirs") or []
            if isinstance(configured_dirs, str):
                configured_dirs = [configured_dirs]
            remapped_dirs: list[str] = []
            base_prefix = f"{base_root}/"
            for configured_dir in configured_dirs:
                configured_text = str(configured_dir or "").rstrip("/")
                if configured_text.startswith(base_prefix):
                    relative = configured_text[len(base_prefix) :]
                    remapped_dirs.append(f"{service_root}/{relative}")
            if not remapped_dirs:
                remapped_dirs = [f"{service_root}/worker_00"]
            i2v["service_dir"] = remapped_dirs[0]
            i2v["service_dirs"] = remapped_dirs
        app._configure_media_binary_environment(config)
        output_root = body.get("output_root")
        if output_root:
            config.setdefault("output", {})["root"] = str(output_root)
        if "force_audio" in body:
            config["clip_force_audio"] = bool(body.get("force_audio", True))
        if "include_bgm" in body:
            config.setdefault("background_music", {})["enabled"] = bool(body.get("include_bgm", False))
        planner_config = config.setdefault("planner", {})
        for recovery_key in (
            "resume_pre_review_draft",
            "resume_dialogue_screenplay",
        ):
            if recovery_key in body:
                planner_config[recovery_key] = bool(body.get(recovery_key))
        shot_count = body.get("shot_count")
        if shot_count:
            requested_count = int(shot_count)
            planner_config.setdefault("base_shot_count", int(planner_config.get("shot_count", 6)))
            planner_config["shot_count"] = requested_count
            planner_config["requested_shot_count"] = requested_count
            # A requested count is a production target, not permission to make a
            # dense story inaudible. First simplify dispensable branches, then
            # exceed the target only when required causal beats still need room.
            if bool(body.get("strict_shot_count", False)):
                planner_config["shot_count_mode"] = "fixed"
                planner_config["shot_count_min"] = requested_count
                planner_config["shot_count_max"] = requested_count
            else:
                planner_config["shot_count_mode"] = "auto"
                planner_config["shot_count_min"] = min(
                    requested_count,
                    int(planner_config.get("shot_count_min") or 16),
                )
                planner_config["shot_count_max"] = max(
                    requested_count,
                    int(planner_config.get("shot_count_max") or 36),
                )
        target_duration = app._normalize_target_duration_seconds(
            body.get("target_duration_seconds")
        )
        if target_duration is not None:
            planner_config["target_duration_seconds"] = target_duration
        duration_min = body.get("shot_duration_min_seconds")
        duration_max = body.get("shot_duration_max_seconds")
        if duration_min is not None or duration_max is not None:
            duration_policy = config.setdefault("i2v", {}).setdefault(
                "dialogue_duration_policy", {}
            )
            if duration_min is not None:
                duration_policy["min_seconds"] = max(1.0, min(60.0, float(duration_min)))
            if duration_max is not None:
                duration_policy["max_seconds"] = max(1.0, min(60.0, float(duration_max)))
            if (
                duration_policy.get("min_seconds") is not None
                and duration_policy.get("max_seconds") is not None
                and float(duration_policy["min_seconds"]) > float(duration_policy["max_seconds"])
            ):
                duration_policy["min_seconds"], duration_policy["max_seconds"] = (
                    duration_policy["max_seconds"],
                    duration_policy["min_seconds"],
                )
        api_key = str(body.get("api_key") or "").strip()
        if api_key:
            env_names = {"SHORTDRAMA_PROVIDER_API_KEY"}
            for section in ("agent", "planner", "image", "i2v"):
                env_name = str(config.get(section, {}).get("api_key_env") or "").strip()
                if env_name and app._api_key_value_matches_env(api_key, env_name):
                    env_names.add(env_name)
            evaluation_env = str(config.get("evaluation", {}).get("semantic_api_key_env") or "").strip()
            if evaluation_env and app._api_key_value_matches_env(api_key, evaluation_env):
                env_names.add(evaluation_env)
            for env_name in env_names:
                os.environ[env_name] = api_key
        tts_api_key = str(
            body.get("tts_api_key")
            or body.get("elevenlabs_api_key")
            or body.get("ttsApiKey")
            or body.get("elevenlabsApiKey")
            or ""
        ).strip()
        if tts_api_key:
            tts_env_name = str(config.get("tts", {}).get("api_key_env") or "").strip()
            if tts_env_name:
                os.environ[tts_env_name] = tts_api_key
        bgm_api_key = str(
            body.get("bgm_api_key")
            or body.get("elevenlabs_music_api_key")
            or body.get("bgmApiKey")
            or body.get("elevenlabsMusicApiKey")
            or ""
        ).strip()
        if bgm_api_key:
            bgm_env_name = str(config.get("background_music", {}).get("api_key_env") or "").strip()
            if bgm_env_name:
                os.environ[bgm_env_name] = bgm_api_key
        if app._full_video_voiceover_enabled(config):
            config.setdefault("i2v", {})["subtitle_mode"] = "none"
            joiner_cfg = config.setdefault("joiner", {})
            if isinstance(joiner_cfg, dict):
                transition_cfg = joiner_cfg.setdefault("transition", {})
                if isinstance(transition_cfg, dict):
                    transition_cfg["enabled"] = False
        if body.get("run_id"):
            app._series_runtime_config(str(body["run_id"]), config)
        return config

    def _bind_run_config(self, run_dir: Path, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        result = app.bind_run_config(app.ROOT, run_dir, body)
        result["run_id"] = run_dir.name
        return result

    def _requested_shot_duration_overrides(self,
        request: str,
        body: dict[str, Any],
    ) -> dict[str, float]:
        """Normalize structured tool/config values; never parse intent from prose."""
        overrides: dict[str, float] = {}
        for key in ("shot_duration_min_seconds", "shot_duration_max_seconds"):
            if body.get(key) is not None:
                value = float(body[key])
                if not math.isfinite(value) or not 1 <= value <= 15:
                    raise ValueError(f"{key} must stay within 1..15 seconds")
                overrides[key] = value
        if len(overrides) == 2 and overrides["shot_duration_min_seconds"] > overrides["shot_duration_max_seconds"]:
            raise ValueError("shot duration minimum exceeds maximum")
        return overrides

    def _normalize_target_duration_seconds(self,
        value: Any,
        *,
        source_request: str = "",
        require_source_evidence: bool = False,
    ) -> dict[str, float | str] | None:
        """Validate the Agent's structured finished-film duration contract."""
        if not isinstance(value, dict):
            return None
        try:
            lower = float(value.get("min"))
            upper = float(value.get("max"))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(lower) or not math.isfinite(upper):
            return None
        lower, upper = sorted((lower, upper))
        if lower < 10.0 or upper > 3600.0:
            raise ValueError("target_duration_seconds must stay within 10..3600 seconds")
        evidence = str(value.get("source_text") or "").strip()
        if require_source_evidence:
            source_text = str(source_request or "")
            if not evidence or evidence not in source_text:
                return None
        result: dict[str, float | str] = {"min": lower, "max": upper}
        if evidence:
            result["source_text"] = evidence
        return result

    def _runtime_config_payload(self, run_dir: Path) -> dict[str, Any]:
        app = self.application
        return app.runtime_config_payload(app.ROOT, run_dir)

    def _configure_media_binary_environment(self, config: dict[str, Any]) -> None:
        """Expose configured shared media tools to helpers without section context."""
        candidates: list[Path] = []
        for section_name in ("i2v", "intro", "joiner", "background_music"):
            section = config.get(section_name)
            if not isinstance(section, dict):
                continue
            value = str(section.get("ffmpeg_binary") or section.get("ffmpeg_path") or "").strip()
            if value:
                candidates.append(Path(value).expanduser())
        for candidate in candidates:
            if not candidate.is_file():
                continue
            os.environ["FFMPEG_BINARY"] = str(candidate.resolve())
            sibling_probe = candidate.with_name("ffprobe")
            if sibling_probe.is_file():
                os.environ["FFPROBE_BINARY"] = str(sibling_probe.resolve())
            break

    def _api_key_value_matches_env(self, value: str, env_name: str) -> bool:
        if not str(value or "").strip() or not str(env_name or "").strip():
            return False
        normalized_env = str(env_name).strip().upper()
        return normalized_env == "SHORTDRAMA_PROVIDER_API_KEY" or normalized_env.endswith("_API_KEY")

    def _attach_job_cancel_check(self, config: dict[str, Any], body: dict[str, Any]) -> str:
        app = self.application
        job_id = str(body.get("_job_id") or "").strip()
        if job_id:
            config["_cancel_check"] = lambda job_id=job_id: app._raise_if_job_cancelled(job_id)
        return job_id

    def _raise_if_config_cancelled(self, config: dict[str, Any]) -> None:
        cancel_check = config.get("_cancel_check")
        if callable(cancel_check):
            cancel_check()

    def _print_usage_progress(self, usage_report: dict[str, Any] | None) -> None:
        if not usage_report:
            return
        summary = usage_report.get("summary")
        if not isinstance(summary, dict):
            return
        print(
            "[usage] "
        f"calls={int(summary.get('call_count') or 0)} "
        f"input={int(summary.get('input_tokens') or 0)} "
        f"output={int(summary.get('output_tokens') or 0)} "
        f"total={int(summary.get('total_tokens') or 0)} "
        f"reasoning={int(summary.get('reasoning_tokens') or 0)} "
        f"image={int(summary.get('image_tokens') or 0)}",
            flush=True,
        )
