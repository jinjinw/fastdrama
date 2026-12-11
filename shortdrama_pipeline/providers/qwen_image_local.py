from __future__ import annotations

import json
import hashlib
import os
import re
import secrets
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

from shortdrama_pipeline.core.io_utils import ensure_dir, write_text

from .base import AssetResult, ImageProvider


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_POOL_START_LOCK = threading.Lock()


class LocalQwenImage21Provider(ImageProvider):
    """Qwen-Image 2.1 provider backed by resident Slurm GPU workers.

    Requests and results travel through small JSON files on the shared
    filesystem.  This avoids exposing compute nodes over the network and lets
    the existing asset/storyboard executors keep their normal concurrency.
    """

    provider_name = "local_qwen_image_2_1"

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.model = str(config.get("model") or "Qwen/Qwen-Image-2.1")
        model_root = Path(os.environ.get("SHORTDRAMA_MODEL_ROOT", "models")).expanduser()
        self.model_path = _resolve_path(
            config.get("model_path")
            or os.environ.get("QWEN_IMAGE_MODEL_PATH")
            or model_root / "Qwen-Image-2.1"
        )
        self.service_root = _resolve_path(
            config.get("service_root") or "outputs/qwen_image21_local_service"
        )
        workers = max(1, int(config.get("workers", 4)))
        configured_dirs = config.get("service_dirs")
        if isinstance(configured_dirs, list) and configured_dirs:
            self.service_dirs = [_resolve_path(value) for value in configured_dirs]
        else:
            self.service_dirs = [self.service_root / f"worker_{index:02d}" for index in range(workers)]
        self.worker_launcher = _resolve_path(
            config.get("worker_launcher")
            or "scripts/launchers/run_qwen_image21_pool_srun.sh"
        )
        self.runtime_dir = _resolve_path(
            config.get("runtime_dir") or "third_party/qwen_image21_runtime"
        )
        self.max_reference_images = max(
            1, min(10, int(config.get("max_reference_images", 5)))
        )
        self.inference_steps = max(1, int(config.get("num_inference_steps", 40)))
        self.true_cfg_scale = float(config.get("true_cfg_scale", 1.0))
        self.output_resolution = max(256, int(config.get("output_resolution", 1024)))
        self.use_kv_cache = bool(config.get("use_kv_cache", True))
        prompt_enhancer = config.get("prompt_enhancer")
        self.prompt_enhancer = (
            dict(prompt_enhancer) if isinstance(prompt_enhancer, dict) else {}
        )
        self.timeout_seconds = max(60.0, float(config.get("timeout_seconds", 900)))
        self.startup_timeout_seconds = max(
            60.0, float(config.get("startup_timeout_seconds", 1200))
        )
        self.poll_interval_seconds = max(
            0.1, float(config.get("poll_interval_seconds", 0.25))
        )
        self._round_robin = 0
        self._selection_lock = threading.Lock()
        self._worker_liveness_cache_until = 0.0
        self._active_worker_job_ids: set[str] = set()
        self._cancel_check = config.get("_cancel_check")

    def generate(
        self,
        prompt: str,
        output_path: Path,
        *,
        aspect_ratio: str,
        negative_prompt: str = "",
        reference_images: list[Path] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        self._raise_if_cancelled()
        self._ensure_workers_ready()
        output_path = output_path.resolve()
        ensure_dir(output_path.parent)
        source_references = [
            path.resolve()
            for path in (reference_images or [])
            if path.exists() and path.is_file()
        ][: self.max_reference_images]
        usable_references = self._condition_reference_images(source_references, metadata or {})
        self.validate_edit_reference(usable_references, metadata)
        width, height = self._size(aspect_ratio)
        final_prompt = _adapt_qwen_image_prompt(
            str(prompt).strip(),
            reference_count=len(usable_references),
            metadata=metadata or {},
        )
        if negative_prompt.strip() and self.true_cfg_scale <= 1.0:
            final_prompt += f"\nAvoid: {negative_prompt.strip()}"

        worker_dir = self._select_worker()
        request_id = uuid.uuid4().hex
        request_path = worker_dir / "requests" / f"{request_id}.json"
        result_path = worker_dir / "results" / f"{request_id}.json"
        request = {
            "schema_version": 1,
            "request_id": request_id,
            "created_at": time.time(),
            "model": self.model,
            "prompt": final_prompt,
            "negative_prompt": str(negative_prompt or ""),
            "reference_images": [str(path) for path in usable_references],
            "source_reference_images": [str(path) for path in source_references],
            "output_path": str(output_path),
            "width": width,
            "height": height,
            "num_inference_steps": self.inference_steps,
            "true_cfg_scale": self.true_cfg_scale,
            "output_resolution": self.output_resolution,
            "use_kv_cache": self.use_kv_cache,
            "seed": secrets.randbits(31),
            "prompt_enhancer": {
                "enabled": bool(self.prompt_enhancer.get("enabled", False)),
                "task": "edit" if usable_references else "t2i",
                "seed": int(self.prompt_enhancer.get("seed", 42)),
                "fail_open": bool(self.prompt_enhancer.get("fail_open", False)),
                "post_constraints": _qwen_post_enhancement_constraints(
                    metadata or {}, reference_count=len(usable_references)
                ),
            },
        }
        _write_json_atomic(request_path, request)

        deadline = time.monotonic() + self.timeout_seconds
        while not result_path.exists():
            self._raise_if_cancelled()
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Qwen-Image 2.1 request {request_id} timed out after "
                    f"{self.timeout_seconds:.0f}s"
                )
            time.sleep(self.poll_interval_seconds)
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if str(result.get("status")) != "complete":
            raise RuntimeError(
                "Qwen-Image 2.1 generation failed: "
                + str(result.get("error") or "unknown worker error")
            )
        if not output_path.exists() or output_path.stat().st_size <= 0:
            raise RuntimeError(f"Qwen-Image worker returned without output: {output_path}")

        write_text(output_path.with_suffix(output_path.suffix + ".prompt.txt"), final_prompt)
        prompt_enhancement = (
            result.get("prompt_enhancement")
            if isinstance(result.get("prompt_enhancement"), dict)
            else {}
        )
        if prompt_enhancement:
            write_text(
                output_path.with_suffix(output_path.suffix + ".enhanced_prompt.txt"),
                str(prompt_enhancement.get("enhanced_prompt") or final_prompt),
            )
            _write_json_atomic(
                output_path.with_suffix(output_path.suffix + ".prompt_enhancer.json"),
                prompt_enhancement,
            )
        result_metadata = {
            "model": self.model,
            "model_path": str(self.model_path),
            "size": f"{width}x{height}",
            "seed": request["seed"],
            "num_inference_steps": self.inference_steps,
            "true_cfg_scale": self.true_cfg_scale,
            "use_kv_cache": self.use_kv_cache,
            "reference_images": [str(path) for path in usable_references],
            "source_reference_images": [str(path) for path in source_references],
            "reference_images_sent": len(usable_references),
            "request_transport": "shared_filesystem_queue",
            "worker_index": result.get("worker_index"),
            "elapsed_seconds": result.get("elapsed_seconds"),
            "prompt_enhancement": prompt_enhancement,
            **(metadata or {}),
        }
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="image",
            metadata=result_metadata,
        )

    def _condition_reference_images(
        self,
        reference_images: list[Path],
        metadata: dict[str, Any],
    ) -> list[Path]:
        if metadata.get("local_edit_base_path"):
            # An edit operates on the complete candidate. The original
            # identity-ID list may also describe a different reference order;
            # it cannot safely drive crops of the candidate or edit evidence.
            return reference_images
        reference_ids = metadata.get("reference_ids")
        if not isinstance(reference_ids, list) or len(reference_ids) != len(reference_images):
            return reference_images
        conditioned: list[Path] = []
        for path, raw_reference_id in zip(reference_images, reference_ids):
            reference_id = str(raw_reference_id or "")
            kind = reference_id.split(":", 1)[0].strip().lower()
            if kind == "subject":
                view = _subject_condition_view(metadata, reference_id)
                conditioned.append(
                    self._crop_reference_board(path, kind="subject", view=view)
                )
            elif kind in {"scene", "prop"}:
                conditioned.append(
                    self._crop_reference_board(path, kind=kind, view="front")
                )
            else:
                conditioned.append(path)
        return conditioned

    def _crop_reference_board(self, path: Path, *, kind: str, view: str) -> Path:
        try:
            stat = path.stat()
            with Image.open(path) as source:
                width, height = source.size
                if width < height * 1.35:
                    return path
                box = _reference_board_crop_box(width, height, kind=kind, view=view)
                if box is None:
                    return path
                digest = hashlib.sha256(
                    f"qwen-ref-crop-v2|{path}|{stat.st_mtime_ns}|{stat.st_size}|{kind}|{view}|{box}".encode()
                ).hexdigest()[:20]
                output_path = self.service_root / "condition_views" / f"{digest}.png"
                if output_path.exists() and output_path.stat().st_size > 0:
                    return output_path
                ensure_dir(output_path.parent)
                image = source.convert("RGB").crop(box)
                temporary = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
                image.save(temporary, format="PNG")
                os.replace(temporary, output_path)
                return output_path
        except (OSError, ValueError):
            return path

    def _size(self, aspect_ratio: str) -> tuple[int, int]:
        sizes = {
            "16:9": (1792, 1024),
            "9:16": (1024, 1792),
            "4:3": (1536, 1152),
            "3:4": (1152, 1536),
            "3:2": (1536, 1024),
            "2:3": (1024, 1536),
            "1:1": (1024, 1024),
        }
        configured = self.config.get("sizes")
        if isinstance(configured, dict):
            value = configured.get(str(aspect_ratio))
            parsed = _parse_size(value)
            if parsed:
                return parsed
        return sizes.get(str(aspect_ratio), (1792, 1024))

    def _ensure_workers_ready(self) -> None:
        if self._ready_worker_dirs():
            return
        with _POOL_START_LOCK:
            if self._ready_worker_dirs():
                return
            self._launch_workers_if_needed()
        deadline = time.monotonic() + self.startup_timeout_seconds
        while time.monotonic() < deadline:
            self._raise_if_cancelled()
            if len(self._ready_worker_dirs()) == len(self.service_dirs):
                return
            time.sleep(1.0)
        states = [
            _read_json_or_empty(path / "worker.json").get("status", "missing")
            for path in self.service_dirs
        ]
        raise TimeoutError(f"Qwen-Image 2.1 workers did not become ready: {states}")

    def _ready_worker_dirs(self) -> list[Path]:
        candidates: list[tuple[Path, str]] = []
        for path in self.service_dirs:
            state = _read_json_or_empty(path / "worker.json")
            if state.get("status") == "ready":
                candidates.append((path, str(state.get("slurm_job_id") or "").strip()))
        if not candidates:
            return []
        now = time.monotonic()
        if now >= self._worker_liveness_cache_until:
            job_ids = sorted({job_id for _, job_id in candidates if job_id})
            self._active_worker_job_ids = _active_slurm_job_ids(job_ids)
            self._worker_liveness_cache_until = now + 2.0
        return [
            path
            for path, job_id in candidates
            if job_id and job_id in self._active_worker_job_ids
        ]

    def _launch_workers_if_needed(self) -> None:
        marker_path = self.service_root / "launcher.json"
        marker = _read_json_or_empty(marker_path)
        pid = int(marker.get("pid") or 0)
        if pid > 0 and _process_alive(pid):
            return
        if not self.worker_launcher.exists():
            raise FileNotFoundError(f"missing Qwen image worker launcher: {self.worker_launcher}")
        ensure_dir(self.service_root)
        for service_dir in self.service_dirs:
            ensure_dir(service_dir / "requests")
            ensure_dir(service_dir / "results")
        log_path = self.service_root / "launcher.log"
        env = {
            str(key): str(value)
            for key, value in os.environ.items()
            if not str(key).startswith("SLURM_")
            or str(key) in {"SLURM_BROKER_TOKEN", "SLURM_CLUSTER_NAME", "SLURM_CONF"}
        }
        env.update(
            {
                "TERM": "dumb",
                "NO_COLOR": "1",
                "QWEN_IMAGE21_MODEL_DIR": str(self.model_path),
                "QWEN_IMAGE21_SERVICE_ROOT": str(self.service_root),
                "QWEN_IMAGE21_RUNTIME_DIR": str(self.runtime_dir),
                "QWEN_IMAGE21_WORKERS": str(len(self.service_dirs)),
                "SLURM_ACCOUNT": str(self.config.get("slurm_account") or ""),
                "SLURM_PARTITION": str(self.config.get("slurm_partition") or "batch"),
                "SLURM_QOS": str(self.config.get("slurm_qos") or "interactive"),
                "SLURM_TIME": str(self.config.get("slurm_time") or "04:00:00"),
            }
        )
        with log_path.open("ab", buffering=0) as log_file:
            process = subprocess.Popen(
                [str(self.worker_launcher)],
                cwd=PROJECT_ROOT,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        _write_json_atomic(
            marker_path,
            {
                "pid": process.pid,
                "started_at": time.time(),
                "launcher": str(self.worker_launcher),
            },
        )

    def _select_worker(self) -> Path:
        ready = self._ready_worker_dirs()
        if not ready:
            raise RuntimeError("no ready Qwen-Image 2.1 workers")
        with self._selection_lock:
            start = self._round_robin
            self._round_robin += 1
        candidates = ready[start % len(ready) :] + ready[: start % len(ready)]
        return min(candidates, key=_queued_request_count)

    def _raise_if_cancelled(self) -> None:
        if callable(self._cancel_check):
            self._cancel_check()


def _parse_size(value: Any) -> tuple[int, int] | None:
    text = str(value or "").lower().strip()
    if "x" not in text:
        return None
    width_text, height_text = text.split("x", 1)
    try:
        width, height = int(width_text), int(height_text)
    except ValueError:
        return None
    if width < 256 or height < 256 or width % 16 or height % 16:
        return None
    return width, height


def _adapt_qwen_image_prompt(
    prompt: str,
    *,
    reference_count: int,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Translate pipeline reference bindings into Qwen's edit semantics.

    Qwen-Image 2.1 is deliberately good at rendering text and at reconstructing
    condition images.  Raw ``{{Image N}}`` asset-map syntax can therefore be
    interpreted as a request for a labelled contact sheet.  The conditions are
    identity/look references in this pipeline, never output panels, and the
    actual bilingual subtitles are burned after video generation.
    """
    from shortdrama_pipeline.core.prompt_text import normalize_prompt_punctuation

    text = normalize_prompt_punctuation(str(prompt or "").strip())
    if (metadata or {}).get('image_prompt_authored'):
        return text  # The configured official PE still runs in the worker.
    if str((metadata or {}).get("kind") or "").strip().lower() in {
        "subject", "prop", "scene", "reference_view", "subject_view", "prop_view",
    }:
        # Asset boards intentionally use white backgrounds and multiple views.
        # Storyboard-only composition rules would contradict both their first
        # requests and candidate-image edits.
        return text
    text = re.sub(r"对白同步显示中英字幕[；;，,。]?", "", text)
    text = re.sub(r"中英(?:双语)?字幕[；;，,。]?", "", text)
    if reference_count <= 0:
        return text

    if str((metadata or {}).get("kind") or "").lower().startswith(("storyboard", "shot")):
        text = _compact_storyboard_prompt(text)

    def replace_binding(match: re.Match[str]) -> str:
        kind, name, raw_index = match.group(1), match.group(2).strip(), match.group(3)
        index = int(raw_index)
        native_label = f"<image{index}>"
        if kind == "角色":
            return (
                f"参考图 {native_label} 里的人物是剧情角色「{name}」的唯一身份来源。"
                f"在最终剧情画面中只出现一次「{name}」，保留脸、发型、体型和服装，"
                "但不复制参考图的白底、姿势或排版。"
            )
        return (
            f"参考图 {native_label} 是剧情{kind}「{name}」的外观来源。"
            f"把「{name}」自然融入同一剧情画面，不复制参考图的白底、姿势或排版。"
        )

    text = re.sub(
        r"^(角色|场景|道具)\s+(.+?)\s+的参考图是\s*\{\{Image\s+(\d+)\}\}\s*$",
        replace_binding,
        text,
        flags=re.MULTILINE | re.IGNORECASE,
    )

    def replace_image_token(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return f"参考图 <image{index}> 对应的资产"

    text = re.sub(r"\{\{Image\s+(\d+)\}\}", replace_image_token, text, flags=re.IGNORECASE)
    text = re.sub(r"\bImage\s+(\d+)\b", replace_image_token, text, flags=re.IGNORECASE)
    subject_rule = _qwen_subject_count_rule(metadata or {})
    kind = str((metadata or {}).get("kind") or "").strip().lower()
    if kind == "cover":
        cover_title = str((metadata or {}).get("cover_title") or "").strip()
        text_contract = (
            f"画面内只允许出现封面主标题“{cover_title}”，必须逐字准确；"
            "不得出现任何其它文字、人物姓名、Image 编号、字幕、说明文字、UI 或水印。"
        )
    else:
        text_contract = (
            "严禁人物姓名、Image 编号、字幕、说明文字、标题、UI 和水印。"
        )
    contract = (
        "图像输出协议（最高优先级）：只生成一张全画幅、无边框的最终剧情画面。"
        f"本次提供的 {reference_count} 张输入图片已由模型标记为 <image1> 到 <image{reference_count}>，"
        "它们全是身份、物体或场景条件，"
        "绝不能把任何输入图片本身画进结果，也不能复制它们的白底设定稿、多视图排版或原始构图。"
        "严禁拼贴、分屏、漫画格、设定表、对比图、缩略图、边框和标签。"
        f"{text_contract}把参考资产自然地融合到同一个连续空间、同一个时间点和同一个镜头中。"
        f"{subject_rule}"
    )
    return f"{contract}\n\n{text}"


def _qwen_post_enhancement_constraints(
    metadata: dict[str, Any],
    *,
    reference_count: int,
) -> str:
    """Return immutable pipeline rules appended after the official rewrite.

    The official enhancer is allowed to clarify composition and appearance but
    cannot be the authority for cast count, identity binding, or cover text.
    Keeping these rules outside the rewritten text also makes a PE checkpoint
    upgrade incapable of silently weakening them.
    """
    kind = str(metadata.get("kind") or "").strip().lower()
    if kind in {"subject", "prop", "scene", "reference_view", "subject_view", "prop_view"}:
        if metadata.get("local_edit_base_path"):
            return "按原编辑指令只改明确指出的问题，保留待修改图的其余设计、文字、画风和画幅，不新增内容。"
        constraints = (metadata.get("asset_generation_contract") or {}).get("constraints") or {}
        return "\n".join([
            "资产参考图仍遵循以下原要求，不因提示词扩写改成剧情单帧：",
            *[str(value) for value in constraints.values()],
            "保留原请求的画风、设定图布局和物内字样；只修改明确要求改变的内容。",
        ])
    if reference_count <= 0:
        return ""
    lines = [
        "Pipeline hard constraints (override any conflicting rewritten detail):",
        "Produce one full-frame image at one moment in one continuous space; no collage, split screen, contact sheet, inset, reflection duplicate, before/after pair, border, label, UI, or watermark.",
        _qwen_subject_count_rule(metadata),
        "Every input image is only a visual condition. Never draw an input image, reference sheet, or extra copy of its person inside the result.",
    ]
    reference_ids = metadata.get("reference_ids")
    first_reference_id = (
        str(reference_ids[0] or "").strip().lower()
        if isinstance(reference_ids, list) and reference_ids
        else ""
    )
    if first_reference_id.startswith(("storyboard:", "continuity:")):
        lines.append(
            "<image1> is the canonical story frame. Preserve every visible character's exact face, hair, apparent age, body proportions, clothing type, clothing layers, and clothing colors unless the original user instruction explicitly requests that specific attribute to change. Do not invent a jacket, uniform, accessory, or costume change."
        )
    if kind == "cover":
        cover_title = str(metadata.get("cover_title") or "").strip()
        lines.append(
            f'The only visible text is the exact cover title "{cover_title}". Render it verbatim and add no other text.'
        )
    else:
        lines.append("Do not render any title, subtitle, caption, name, image index, or other text.")
    return "\n".join(lines)


def _compact_storyboard_prompt(prompt: str) -> str:
    """Project the shared verbose prompt onto Qwen's concise edit format."""
    lines = [line.strip() for line in str(prompt or "").splitlines() if line.strip()]
    bindings = [
        line
        for line in lines
        if re.match(
            r"^(?:角色|场景|道具)\s+.+?\s+的参考图是\s*\{\{Image\s+\d+\}\}\s*$",
            line,
            re.I,
        )
    ]
    selected_prefixes = (
        "任务：",
        "风格：",
        "画面：",
        "构图：",
        "视角：",
        "表演：",
        "出镜：",
        "环境：",
        "约束：",
    )
    shot_facts = [line for line in lines if line.startswith(selected_prefixes)]
    repair_prefixes = (
        "重试修正：",
        "多主体身份重试约束：",
        "- 必须同时保留全部必需主体",
        "- 本次只纠正或补充失败主体",
        "- 失败主体身份锚点",
        "- 具体视觉修正",
    )
    shot_facts.extend(line for line in lines if line.startswith(repair_prefixes))
    opening = re.search(r"本镜开场=([^\n；]+)", prompt)
    if opening:
        shot_facts.append(f"开场站位与动作：{opening.group(1).strip()}。")
    if not shot_facts:
        return prompt
    return "\n".join(["参考图与角色绑定：", *bindings, "最终画面：", *shot_facts])


def _qwen_subject_count_rule(metadata: dict[str, Any]) -> str:
    raw_subjects = metadata.get("subjects")
    subject_ids = [str(value) for value in raw_subjects] if isinstance(raw_subjects, list) else []
    if not subject_ids:
        return "输入条件图不得额外增加任何人物。"
    contract = metadata.get("generation_contract")
    anchors = contract.get("identity_anchors") if isinstance(contract, dict) else {}
    names: list[str] = []
    for subject_id in subject_ids:
        anchor = anchors.get(f"subject:{subject_id}") if isinstance(anchors, dict) else None
        name = str(anchor.get("name") or subject_id) if isinstance(anchor, dict) else subject_id
        if name not in names:
            names.append(name)
    joined = "、".join(names)
    return (
        f"本镜登记的剧情人物只有 {len(names)} 个：{joined}。每个角色最多出现一次，"
        "条件图中的人物与剧情角色是同一个人，绝不能作为额外的人再次站在画面里。"
        "只显示构图明确要求的身体范围；若要求手、肩背、后脑或过肩前景，不得为了展示参考身份而补画另一具全身。"
    )


def _subject_condition_view(metadata: dict[str, Any], reference_id: str) -> str:
    contract = metadata.get("generation_contract")
    views = contract.get("reference_views") if isinstance(contract, dict) else {}
    view = views.get(reference_id) if isinstance(views, dict) else None
    return view if view in {"front", "side", "back"} else "front"


def _reference_board_crop_box(
    width: int,
    height: int,
    *,
    kind: str,
    view: str,
) -> tuple[int, int, int, int] | None:
    if kind == "subject":
        horizontal = {
            # Leave the white gutters outside each canonical view.  A sliver
            # of an adjacent limb is enough for an edit model to preserve it
            # as a second person in the generated shot.
            "front": (0.30, 0.50),
            "side": (0.55, 0.69),
            "back": (0.80, 0.95),
        }.get(view, (0.30, 0.50))
        return (
            int(width * horizontal[0]),
            int(height * 0.015),
            int(width * horizontal[1]),
            int(height * 0.985),
        )
    if kind == "scene":
        # Scene boards are 2x2.  Keep the first clean establishing view and
        # trim the label band at the bottom of its cell.
        return (0, 0, int(width * 0.495), int(height * 0.43))
    if kind == "prop":
        # Prop boards are 3x2.  The top-left cell is the canonical front view.
        return (0, 0, int(width * 0.33), int(height * 0.43))
    return None


def _queued_request_count(worker_dir: Path) -> int:
    return sum(1 for _ in (worker_dir / "requests").glob("*.json"))


def _resolve_path(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _read_json_or_empty(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}
    return value if isinstance(value, dict) else {}


def _active_slurm_job_ids(job_ids: list[str]) -> set[str]:
    if not job_ids:
        return set()
    try:
        result = subprocess.run(
            ["squeue", "-h", "-j", ",".join(job_ids), "-o", "%A"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return set()
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True
