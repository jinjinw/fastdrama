#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shortdrama_pipeline.production.configuration import build_providers, load_config


CONFIGS = sorted((ROOT / "configs").glob("*.json"))

# Provider construction is validated without making network calls. A clean
# clone intentionally has no api.env yet, so use inert protocol-compatible
# endpoints for this structural smoke test.
os.environ.setdefault("SHORTDRAMA_LLM_ENDPOINT", "https://example.invalid/v1/responses")
os.environ.setdefault("SHORTDRAMA_VISION_ENDPOINT", "https://example.invalid/v1/chat/completions")
os.environ.setdefault("SHORTDRAMA_IMAGE_ENDPOINT", "https://example.invalid/v1/images/generations")


def local_path(value: object) -> Path:
    path = Path(str(value or "")).expanduser()
    return path if path.is_absolute() else ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-runtime",
        action="store_true",
        help="also require local model weights, fonts, and worker launchers",
    )
    parser.add_argument(
        "--config", type=Path, action="append",
        help="check only this profile (repeatable)",
    )
    args = parser.parse_args()
    profiles = [path.resolve() for path in args.config] if args.config else CONFIGS
    if not args.check_runtime and not os.environ.get("HAPPYWAN_API_ENDPOINT", "").strip():
        os.environ["HAPPYWAN_API_ENDPOINT"] = "https://example.invalid/api/v1"
    errors: list[str] = []
    visible_configs = [
        path
        for path in CONFIGS if not args.config
        if not bool((json.loads(path.read_text(encoding="utf-8")).get("ui") or {}).get("hidden"))
    ]
    if not args.config and not visible_configs:
        errors.append("no frontend configuration is visible")
    visible_labels: dict[str, list[str]] = {}
    for path in visible_configs:
        raw = json.loads(path.read_text(encoding="utf-8"))
        label = str((raw.get("ui") or {}).get("name") or path.stem).strip()
        visible_labels.setdefault(label, []).append(path.name)
    for label, names in visible_labels.items():
        if len(names) > 1:
            errors.append(f"duplicate visible frontend name {label!r}: {names}")
    for path in profiles:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            config = load_config(path)
            providers = build_providers(config)
        except Exception as error:
            errors.append(f"{path.name}: {type(error).__name__}: {error}")
            continue
        expected_i2v = {
            "local-minimax-h3": "local_minimax_h3_video",
            "minimax-h3-local": "local_minimax_h3_video",
            "narrated-montage": "narrated_montage",
            "montage-slideshow": "narrated_montage",
            "ark-video": "ark-video",
            "minimax-video": "minimax-video",
            "magi-video": "magi-video",
            "happywan-video": "happywan-video",
        }.get(str(config.get("i2v", {}).get("provider") or ""))
        expected_image = {
            "openai-compatible-image": "openai_compatible_image",
            "local-qwen-image-2.1": "local_qwen_image_2_1",
        }.get(str(config.get("image", {}).get("provider") or ""))
        expected = {
            "planner": "openai_compatible_planner",
            "image": expected_image,
            "tts": "elevenlabs_tts",
            "i2v": expected_i2v,
            "joiner": "ffmpeg_joiner",
        }
        actual = {
            name: getattr(getattr(providers, name), "provider_name", "")
            for name in expected
        }
        if actual != expected:
            errors.append(f"{path.name}: providers={actual}")
        i2v_provider = str(config.get("i2v", {}).get("provider") or "")
        runtime_paths = []
        if config["i2v"].get("font_file"):
            runtime_paths.append(local_path(config["i2v"]["font_file"]))
        if i2v_provider in {"local-minimax-h3", "minimax-h3-local"}:
            runtime = config.get("runtime") or {}
            launcher = local_path(runtime.get("worker_launcher"))
            if not runtime.get("auto_start_workers") or not launcher.is_file():
                errors.append(f"{path.name}: invalid automatic worker launcher")
            runtime_paths.append(local_path(config["i2v"].get("model_path")))
            prompt_skill_dir = Path(
                os.environ.get(
                    "MINIMAX_H3_PROMPT_SKILL_DIR",
                    str(
                        ROOT
                        / "third_party"
                        / "MiniMax-H3"
                        / "skills"
                        / "h3-prompt-writing"
                    ),
                )
            ).expanduser()
            runtime_paths.extend(
                [
                    prompt_skill_dir / "SKILL.md",
                    prompt_skill_dir / "references" / "ref-en.txt",
                ]
            )
        elif bool((raw.get("runtime") or {}).get("auto_start_workers")):
            errors.append(f"{path.name}: non-H3 config must not start H3 workers")
        if args.check_runtime:
            for required in runtime_paths:
                if not required.exists():
                    errors.append(f"{path.name}: missing runtime dependency {required}")
    if errors:
        print("SMOKE TEST FAILED")
        print("\n".join(f"- {error}" for error in errors))
        return 1
    print("SMOKE TEST PASSED")
    for path in profiles:
        print(f"- {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
