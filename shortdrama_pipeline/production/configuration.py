"""Load production configuration and construct provider instances."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from shortdrama_pipeline.core.io_utils import read_json
from shortdrama_pipeline.providers.base import (
    I2VProvider,
    ImageProvider,
    PlannerProvider,
    TTSProvider,
    VideoJoiner,
)
from shortdrama_pipeline.providers.local import (
    FFmpegVideoJoiner,
    NarratedMontageVideoProvider,
    StaticSlideshowVideoProvider,
)
from shortdrama_pipeline.providers.llm_protocols import llm_api_style
from shortdrama_pipeline.providers.cloud_video import CloudVideoProvider
from shortdrama_pipeline.providers.video_api import VIDEO_APIS
from shortdrama_pipeline.providers.minimax_h3_local import LocalMiniMaxH3VideoProvider
from shortdrama_pipeline.providers.mock import (
    MockI2VProvider,
    MockImageProvider,
    MockPlannerProvider,
    MockTTSProvider,
    MockVideoJoiner,
)
from shortdrama_pipeline.providers.compatible.media import CompatibleImageProvider
from shortdrama_pipeline.providers.compatible.planner import CompatibleResponsesPlannerProvider
from shortdrama_pipeline.providers.qwen_image_local import LocalQwenImage21Provider
from shortdrama_pipeline.providers.elevenlabs import ElevenLabsTTSProvider


PRODUCTION_PLAN_CACHE_VERSION = "coverage_identity_intro_bindings_v3"


DEFAULT_CONFIG: dict[str, Any] = {
    "output": {
        "root": "outputs",
        "overwrite": False,
    },
    "planner": {
        "provider": "mock",
        "shot_count": 6,
        "temperature": 1.0,
        # A small high-precision native-language scan runs beside the existing
        # story/fidelity/title reviews. It catches broken wording without
        # turning contextual ellipsis or character jargon into false errors.
        "dialogue_naturalness_review_enabled": True,
    },
    "image": {
        "provider": "mock",
        "extension": ".svg",
    },
    "tts": {
        "enabled": True,
        "provider": "mock",
        "extension": ".mock_audio.txt",
    },
    "i2v": {
        "provider": "mock",
        "extension": ".mock_video.json",
        # Apply a restrained phrase-level fader ride to H3's own soundtrack
        # during the subtitle encode already required for every dialogue shot.
        # This preserves native speech, timing, pitch, and lip sync while
        # making the planned energy turn audible without another model call.
        "dialogue_mix_automation": {
            "enabled": True,
            "db_per_energy_step": 2.2,
            "max_attenuation_db": 4.5,
            "minimum_span_seconds": 1.2,
            # Dialogue QA previews the exact fader curve in the same audio
            # decode it already performs.  Preserve naturally expressive H3
            # speech and apply the curve only when the measured LRA improves.
            "preview_gate_enabled": True,
            "protect_source_lra_lu": 1.8,
            "minimum_predicted_lra_gain_lu": 0.1,
            "audio_bitrate": "192k",
        },
    },
    "joiner": {
        "provider": "mock",
        "extension": ".mock_film.json",
    },
    "background_music": {
        "enabled": False,
        "library_index": "assets/music/index.json",
        "non_dialogue_boost_db": 8.0,
        "volume_ramp_seconds": 0.4,
        "fade_in_seconds": 0.35,
        "fade_out_seconds": 2.0,
        "normalize_music_loudness": True,
        "music_target_lufs": -18.0,
        "music_target_lra": 11.0,
        "music_true_peak_db": -2.0,
    },
    "usage": {
        "enabled": True,
        "pricing": {},
    },
}


@dataclass(slots=True)
class ProviderBundle:
    planner: PlannerProvider
    image: ImageProvider
    tts: TTSProvider
    i2v: I2VProvider
    joiner: VideoJoiner


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: Path | None = None) -> dict[str, Any]:
    if path is None:
        return deep_merge({}, DEFAULT_CONFIG)
    config = _expand_config_environment(_load_config_file(path.resolve(), seen=set()))
    _apply_llm_connection(config)
    return deep_merge(DEFAULT_CONFIG, config)


def _apply_llm_connection(config: dict[str, Any]) -> None:
    """Share a text connection while permitting role-specific overrides."""
    if "llm" not in config:
        return
    shared = config["llm"]
    if not isinstance(shared, dict):
        raise ValueError("llm must be a JSON object")
    connection = {
        key: shared[key] for key in ("endpoint", "base_url", "model", "api_key_env", "api_style")
        if key in shared
    }

    def with_connection(role: dict[str, Any]) -> dict[str, Any]:
        merged = {**connection, **role}
        if role.get("base_url") and not role.get("endpoint"):
            merged.pop("endpoint", None)
        style = merged.get("api_style")
        if role.get("request_format") and not role.get("api_style"):
            style = role["request_format"]
        endpoint = str(merged.get("endpoint") or "").strip()
        if role.get("endpoint") and not role.get("api_style") and not role.get("request_format"):
            style = None
        style = llm_api_style(style, endpoint)
        if not endpoint and merged.get("base_url"):
            suffix = {"responses": "responses", "messages": "chat/completions", "anthropic": "messages"}[style]
            endpoint = f"{str(merged['base_url']).rstrip('/')}/{suffix}"
        return {**merged, "endpoint": endpoint, "api_style": style}

    config["agent"] = with_connection(config.get("agent") or {})
    config["planner"] = with_connection({
        "provider": "openai-compatible-responses", **(config.get("planner") or {}),
    })
    i2v = config.get("i2v") or {}
    compiler = i2v.get("context_ir") or {}
    if compiler.get("mode") == "gpt":
        i2v["context_ir"] = with_connection(compiler)


_ENV_WITH_DEFAULT = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*):-([^}]*)\}")


def _expand_config_environment(value: Any) -> Any:
    """Expand ``${NAME:-default}`` strings without making env vars mandatory."""
    if isinstance(value, dict):
        return {key: _expand_config_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_config_environment(item) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        configured = os.environ.get(match.group(1))
        return configured if configured else match.group(2)

    return _ENV_WITH_DEFAULT.sub(replace, value)


def _load_config_file(path: Path, *, seen: set[Path]) -> dict[str, Any]:
    if path in seen:
        chain = " -> ".join(str(item) for item in [*seen, path])
        raise ValueError(f"config inheritance cycle: {chain}")
    data = read_json(path)
    parent_value = data.pop("extends", None)
    if not parent_value:
        return data
    parent_path = Path(str(parent_value))
    if not parent_path.is_absolute():
        parent_path = path.parent / parent_path
    parent_path = parent_path.resolve()
    return deep_merge(
        _load_config_file(parent_path, seen={*seen, path}),
        data,
    )


def build_providers(config: dict[str, Any]) -> ProviderBundle:
    planner_cfg = config.get("planner", {})
    image_cfg = dict(config.get("image", {}))
    if callable(config.get("_cancel_check")):
        image_cfg["_cancel_check"] = config["_cancel_check"]
    tts_cfg = config.get("tts", {})
    i2v_cfg = dict(config.get("i2v", {}))
    if callable(config.get("_cancel_check")):
        i2v_cfg["_cancel_check"] = config["_cancel_check"]
    joiner_cfg = config.get("joiner", {})

    planner_provider = str(planner_cfg.get("provider", "mock"))
    if planner_provider == "mock":
        planner = MockPlannerProvider()
    elif planner_provider in {
        "openai-compatible-responses",
        "openai_compatible_responses",
    }:
        planner = CompatibleResponsesPlannerProvider(planner_cfg)
    else:
        raise ValueError(f"unsupported planner provider in H3 pipeline: {planner_provider}")

    image_provider = str(image_cfg.get("provider", "mock"))
    if image_provider == "mock":
        image = MockImageProvider()
    elif image_provider in {
        "openai-compatible-image",
        "openai_compatible_image",
        "gptimage2",
        "gpt-image-2",
    }:
        image = CompatibleImageProvider(image_cfg)
    elif image_provider in {
        "local-qwen-image-2.1",
        "qwen-image-2.1-local",
        "local-qwen-image21",
    }:
        image = LocalQwenImage21Provider(image_cfg)
    else:
        raise ValueError(f"unsupported image provider in H3 pipeline: {image_provider}")

    if image_provider != 'mock':
        from shortdrama_pipeline.providers.image_prompt import PromptAuthoredImageProvider
        image = PromptAuthoredImageProvider(image, planner, {
            **planner_cfg, '_cancel_check': config.get('_cancel_check')})

    tts_provider = str(tts_cfg.get("provider", "mock"))
    if tts_provider == "mock":
        tts = MockTTSProvider()
    elif tts_provider == "elevenlabs":
        tts = ElevenLabsTTSProvider(tts_cfg)
        if tts.voice_selection_mode == 'library' or tts.voice_design_fallback_to_voice_pool:
            from shortdrama_pipeline.providers.voice_library import select_library_voice
            tts.library_selector = lambda **kwargs: select_library_voice(planner, **kwargs)
    else:
        raise ValueError(f"unsupported TTS provider in H3 pipeline: {tts_provider}")

    i2v_provider = str(i2v_cfg.get("provider", "mock"))
    if i2v_provider == "mock":
        i2v = MockI2VProvider()
    elif i2v_provider in {"static-slideshow", "static_slideshow"}:
        i2v = StaticSlideshowVideoProvider(i2v_cfg)
    elif i2v_provider in {"local-minimax-h3", "minimax-h3-local"}:
        i2v = LocalMiniMaxH3VideoProvider(i2v_cfg)
    elif i2v_provider in VIDEO_APIS:
        i2v = CloudVideoProvider(i2v_cfg)
    elif i2v_provider in {"narrated-montage", "montage-slideshow"}:
        i2v = NarratedMontageVideoProvider(i2v_cfg)
    else:
        raise ValueError(f"unsupported I2V provider in H3 pipeline: {i2v_provider}")

    joiner_provider = str(joiner_cfg.get("provider", "mock"))
    if joiner_provider == "mock":
        joiner = MockVideoJoiner()
    elif joiner_provider == "ffmpeg":
        joiner = FFmpegVideoJoiner(joiner_cfg)
    else:
        raise ValueError(f"unknown joiner provider: {joiner_provider}")

    return ProviderBundle(planner=planner, image=image, tts=tts, i2v=i2v, joiner=joiner)
