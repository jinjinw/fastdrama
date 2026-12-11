#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
import traceback
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _load_pipeline(model_path: Path, runtime_dir: Path):
    sys.path.insert(0, str(runtime_dir))
    import diffusers
    import torch
    import transformers
    from diffusers import QwenImage21Pipeline

    pipe = QwenImage21Pipeline.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe, torch, diffusers, transformers


def _load_prompt_enhancers(
    *,
    torch,
    prompt_rewrite_dir: Path | None,
    t2i_path: Path | None,
    edit_path: Path | None,
    t2i_url: str = "",
    edit_url: str = "",
    t2i_model: str = "Qwen-Image-2.1-PE-T2I",
    edit_model: str = "Qwen-Image-2.1-PE-I2I",
) -> dict[str, dict[str, Any]]:
    if prompt_rewrite_dir is None or (t2i_path is None and edit_path is None):
        return {}
    sys.path.insert(0, str(prompt_rewrite_dir))
    import pe_core

    loaded: dict[str, dict[str, Any]] = {}
    endpoints = {"t2i": t2i_url.rstrip("/"), "edit": edit_url.rstrip("/")}
    served_models = {"t2i": t2i_model, "edit": edit_model}
    for task, model_path in (("t2i", t2i_path), ("edit", edit_path)):
        if model_path is None:
            continue
        common = {
            "profile": pe_core.get_profile(task),
            "system_prompt": pe_core.load_system_prompt(None, str(model_path)),
            "core": pe_core,
            "model_path": str(model_path),
        }
        if endpoints[task]:
            loaded[task] = {
                **common,
                "backend": "openai_compatible",
                "url": endpoints[task],
                "served_model": served_models[task],
            }
            continue
        from run_transformers import rewrite
        from transformers import AutoModelForImageTextToText, AutoProcessor

        processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
        model = AutoModelForImageTextToText.from_pretrained(
            str(model_path),
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).to("cuda").eval()
        loaded[task] = {
            **common,
            "backend": "transformers",
            "model": model,
            "processor": processor,
            "rewrite": rewrite,
        }
    return loaded


def _image_data_uri(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _flatten_text_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if (
            isinstance(content, list)
            and len(content) == 1
            and isinstance(content[0], dict)
            and content[0].get("type") == "text"
        ):
            flattened.append({"role": message.get("role"), "content": content[0].get("text", "")})
        else:
            flattened.append(message)
    return flattened


def _rewrite_with_endpoint(
    bundle: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    seed: int,
) -> tuple[str, str]:
    profile = bundle["profile"]
    payload = {
        "model": bundle["served_model"],
        "messages": _flatten_text_messages(messages),
        "temperature": profile.temperature,
        "top_p": profile.top_p,
        "top_k": profile.top_k,
        "min_p": profile.min_p,
        "presence_penalty": profile.presence_penalty,
        "max_tokens": profile.max_new_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": True},
        "stream": False,
    }
    request = urllib.request.Request(
        bundle["url"] + "/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"prompt enhancer endpoint returned HTTP {error.code}: {body[:2000]}"
        ) from error
    message = result["choices"][0]["message"]
    reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "")
    content = str(message.get("content") or "")
    if reasoning:
        return reasoning.strip(), content.strip()
    return bundle["core"].split_thinking(content)


def _enhance_prompt(
    prompt: str,
    request: dict[str, Any],
    prompt_enhancers: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    config = request.get("prompt_enhancer")
    config = config if isinstance(config, dict) else {}
    if not bool(config.get("enabled", False)):
        return prompt, {"enabled": False}
    task = str(config.get("task") or "").strip().lower()
    bundle = prompt_enhancers.get(task)
    if bundle is None:
        raise RuntimeError(f"Qwen-Image prompt enhancer is not loaded for task {task!r}")

    core = bundle["core"]
    profile = bundle["profile"]
    image_paths = [Path(str(value)) for value in (request.get("reference_images") or [])]
    if task == "edit" and not image_paths:
        raise RuntimeError("Qwen-Image edit prompt enhancer requires reference images")
    if task == "t2i" and image_paths:
        raise RuntimeError("Qwen-Image t2i prompt enhancer cannot accept reference images")
    images = [core.load_image(path, profile.image_max_pixels) for path in image_paths]
    message_images = (
        [_image_data_uri(image) for image in images]
        if bundle.get("backend") == "openai_compatible"
        else images
    )
    messages = core.build_messages(bundle["system_prompt"], prompt, message_images)
    started_at = time.time()
    seed = int(config.get("seed", 42))
    if bundle.get("backend") == "openai_compatible":
        thinking, answer = _rewrite_with_endpoint(bundle, messages, seed=seed)
    else:
        thinking, answer = bundle["rewrite"](
            bundle["model"],
            bundle["processor"],
            messages,
            max_new_tokens=profile.max_new_tokens,
            temperature=profile.temperature,
            top_p=profile.top_p,
            top_k=profile.top_k,
            presence_penalty=profile.presence_penalty,
            seed=seed,
        )
    parsed = core.parse_answer(answer, profile)
    if not bool(parsed.get("parse_ok")):
        raise RuntimeError("Qwen-Image prompt enhancer returned an invalid answer object")
    rewritten = str(parsed.get("positive_prompt") or "").strip()
    post_constraints = str(config.get("post_constraints") or "").strip()
    enhanced = "\n\n".join(part for part in (rewritten, post_constraints) if part)
    return enhanced, {
        "enabled": True,
        "task": task,
        "model_path": bundle["model_path"],
        "backend": str(bundle.get("backend") or "transformers"),
        "raw_prompt": prompt,
        "enhanced_prompt": enhanced,
        "wh_ratio": str(parsed.get("wh_ratio") or ""),
        "ratio_follow": str(parsed.get("ratio_follow") or ""),
        "parse_ok": True,
        "thinking_characters": len(thinking),
        "elapsed_seconds": time.time() - started_at,
    }


def _claim_request(request_dir: Path) -> Path | None:
    for path in sorted(request_dir.glob("*.json"), key=lambda candidate: candidate.stat().st_mtime):
        claimed = path.with_name(f".{path.stem}.running-{os.getpid()}.json")
        try:
            os.replace(path, claimed)
        except FileNotFoundError:
            continue
        return claimed
    return None


def _run_request(
    pipe,
    torch,
    request: dict[str, Any],
    worker_index: int,
    prompt_enhancers: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    from PIL import Image

    started_at = time.time()
    references = []
    for value in request.get("reference_images") or []:
        with Image.open(value) as source:
            references.append(source.convert("RGB"))
    raw_prompt = str(request.get("prompt") or "")
    prompt_enhancement: dict[str, Any]
    try:
        prompt, prompt_enhancement = _enhance_prompt(
            raw_prompt, request, prompt_enhancers
        )
    except Exception as error:
        enhancer_config = request.get("prompt_enhancer")
        enhancer_config = enhancer_config if isinstance(enhancer_config, dict) else {}
        if not bool(enhancer_config.get("fail_open", False)):
            raise
        prompt = raw_prompt
        prompt_enhancement = {
            "enabled": True,
            "task": str(enhancer_config.get("task") or ""),
            "parse_ok": False,
            "fallback_to_raw_prompt": True,
            "error": f"{type(error).__name__}: {error}",
            "raw_prompt": raw_prompt,
            "enhanced_prompt": raw_prompt,
        }

    seed = int(request.get("seed") or 0)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "height": int(request.get("height") or 1024),
        "width": int(request.get("width") or 1024),
        "num_inference_steps": int(request.get("num_inference_steps") or 40),
        "true_cfg_scale": float(request.get("true_cfg_scale") or 1.0),
        "generator": generator,
        "output_resolution": int(request.get("output_resolution") or 1024),
        "use_kv_cache": bool(request.get("use_kv_cache", True)),
    }
    if references:
        kwargs["image"] = references
    if kwargs["true_cfg_scale"] > 1.0 and str(request.get("negative_prompt") or "").strip():
        kwargs["negative_prompt"] = str(request["negative_prompt"])
    image = pipe(**kwargs).images[0]
    output_path = Path(str(request["output_path"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.stem}.{uuid.uuid4().hex}.png")
    image.save(temporary, format="PNG")
    os.replace(temporary, output_path)
    return {
        "status": "complete",
        "request_id": request.get("request_id"),
        "worker_index": worker_index,
        "output_path": str(output_path),
        "seed": seed,
        "prompt_enhancement": prompt_enhancement,
        "elapsed_seconds": time.time() - started_at,
        "finished_at": time.time(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--service-dir", type=Path, required=True)
    parser.add_argument("--worker-index", type=int, required=True)
    parser.add_argument("--prompt-rewrite-dir", type=Path)
    parser.add_argument("--pe-t2i-path", type=Path)
    parser.add_argument("--pe-edit-path", type=Path)
    parser.add_argument("--pe-t2i-url", default="")
    parser.add_argument("--pe-edit-url", default="")
    parser.add_argument("--pe-t2i-model", default="Qwen-Image-2.1-PE-T2I")
    parser.add_argument("--pe-edit-model", default="Qwen-Image-2.1-PE-I2I")
    args = parser.parse_args()

    request_dir = args.service_dir / "requests"
    result_dir = args.service_dir / "results"
    request_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.service_dir / "worker.json"
    _write_json_atomic(
        state_path,
        {
            "schema_version": 1,
            "status": "loading",
            "worker_index": args.worker_index,
            "host": os.uname().nodename,
            "pid": os.getpid(),
            "slurm_job_id": str(os.environ.get("SLURM_JOB_ID") or ""),
            "model_path": str(args.model_path),
            "started_at": time.time(),
        },
    )
    try:
        pipe, torch, diffusers, transformers = _load_pipeline(args.model_path, args.runtime_dir)
        prompt_enhancers = _load_prompt_enhancers(
            torch=torch,
            prompt_rewrite_dir=args.prompt_rewrite_dir,
            t2i_path=args.pe_t2i_path,
            edit_path=args.pe_edit_path,
            t2i_url=args.pe_t2i_url,
            edit_url=args.pe_edit_url,
            t2i_model=args.pe_t2i_model,
            edit_model=args.pe_edit_model,
        )
    except Exception as error:
        _write_json_atomic(
            state_path,
            {
                "schema_version": 1,
                "status": "error",
                "worker_index": args.worker_index,
                "host": os.uname().nodename,
                "pid": os.getpid(),
                "slurm_job_id": str(os.environ.get("SLURM_JOB_ID") or ""),
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
                "updated_at": time.time(),
            },
        )
        raise

    state = {
        "schema_version": 1,
        "status": "ready",
        "worker_index": args.worker_index,
        "host": os.uname().nodename,
        "pid": os.getpid(),
        "slurm_job_id": str(os.environ.get("SLURM_JOB_ID") or ""),
        "model_path": str(args.model_path),
        "torch_version": torch.__version__,
        "diffusers_version": diffusers.__version__,
        "transformers_version": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "prompt_enhancers": {
            task: {
                "model_path": str(bundle.get("model_path") or ""),
                "backend": str(bundle.get("backend") or ""),
                "url": str(bundle.get("url") or ""),
            }
            for task, bundle in prompt_enhancers.items()
        },
        "started_at": time.time(),
        "updated_at": time.time(),
        "active_request": None,
        "completed_requests": 0,
    }
    _write_json_atomic(state_path, state)

    while True:
        claimed = _claim_request(request_dir)
        if claimed is None:
            time.sleep(0.2)
            continue
        try:
            request = json.loads(claimed.read_text(encoding="utf-8"))
            request_id = str(request["request_id"])
            state.update(status="busy", active_request=request_id, updated_at=time.time())
            _write_json_atomic(state_path, state)
            try:
                result = _run_request(
                    pipe,
                    torch,
                    request,
                    args.worker_index,
                    prompt_enhancers,
                )
            except Exception as error:
                result = {
                    "status": "error",
                    "request_id": request_id,
                    "worker_index": args.worker_index,
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                    "finished_at": time.time(),
                }
            _write_json_atomic(result_dir / f"{request_id}.json", result)
            state["completed_requests"] = int(state.get("completed_requests") or 0) + 1
        finally:
            claimed.unlink(missing_ok=True)
            state.update(status="ready", active_request=None, updated_at=time.time())
            _write_json_atomic(state_path, state)


if __name__ == "__main__":
    raise SystemExit(main())
