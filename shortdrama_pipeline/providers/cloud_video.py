"""Hosted image-to-video generation with resumable asynchronous jobs."""
from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import Request, urlopen

from shortdrama_pipeline.core.io_utils import ensure_dir, read_json, write_json
from shortdrama_pipeline.core.usage import api_usage_from_response
from shortdrama_pipeline.providers.base import AssetResult, I2VProvider
from shortdrama_pipeline.providers.local import _has_audio_stream, _probe_video_duration
from shortdrama_pipeline.providers.compatible.media import _image_path_to_data_url
from shortdrama_pipeline.providers.video_api import VIDEO_APIS


_TRANSIENT_HTTP_ERRORS = {408, 429, 500, 502, 503, 504}


class CloudVideoProvider(I2VProvider):
    postprocess_native_subtitles = True

    def __init__(self, config: dict[str, Any]) -> None:
        self.provider_name = str(config["provider"])
        self.api = VIDEO_APIS[self.provider_name]
        self.endpoint = str(config.get("endpoint") or self.api.endpoint).rstrip("/")
        if not self.endpoint:
            raise ValueError(f"{self.provider_name} requires the workspace API base URL in i2v.endpoint")
        self.origin = _origin(self.endpoint)
        if urlsplit(self.endpoint).query:
            raise ValueError("i2v.endpoint must be an API base URL without a query")
        self.model = str(config.get("model") or "").strip()
        if not self.model:
            raise ValueError(f"{self.provider_name} requires i2v.model")
        self.api_key_env = str(config.get("api_key_env") or self.api.api_key_env)
        self.reference_mode = str(config.get("reference_mode") or "first_frame")
        if self.reference_mode not in {"first_frame", "multimodal"}:
            raise ValueError(f"{self.provider_name} does not support reference_mode={self.reference_mode}")
        self.max_reference_images = int(config.get("max_reference_images", 8))
        self.max_audio_references = int(config.get("max_audio_references", 3))
        self.native_dialogue = bool(config.get("native_dialogue", False))
        self.native_audio = bool(config.get("native_audio", self.native_dialogue))
        if self.native_dialogue and not self.native_audio:
            raise ValueError("i2v.native_dialogue requires native audio from the video model")
        if self.reference_mode == "first_frame":
            for key in ("dialogue_audio_reference", "dialogue_audio_override"):
                if (config.get(key) or {}).get("enabled"):
                    raise ValueError(f"{key} is unavailable with first_frame video conditioning")
        self.minimum_seconds = int(config.get("min_duration_seconds", 4))
        self.maximum_seconds = int(config.get("max_duration_seconds", 8))
        self.durations = sorted({int(value) for value in config.get("duration_choices", [])})
        if self.minimum_seconds < 1 or self.maximum_seconds < self.minimum_seconds:
            raise ValueError("Invalid i2v duration range")
        if any(not self.minimum_seconds <= value <= self.maximum_seconds for value in self.durations):
            raise ValueError("i2v.duration_choices must fit the configured duration range")
        default_ratio = self.api.first_frame_ratio if self.reference_mode == "first_frame" else "16:9"
        self.aspect_ratio = str(config.get("aspect_ratio") or default_ratio)
        self.max_image_side = int(config.get("reference_image_max_side", 1280))
        self.options = dict(config.get("options") or {})
        self.interval = float(config.get("poll_interval_seconds", 3))
        self.job_timeout = float(config.get("generation_timeout_seconds", 1200))
        self.request_timeout = float(config.get("request_timeout_seconds", 45))
        self.download_timeout = float(config.get("download_timeout_seconds", 120))
        self.cancel_check = config.get("_cancel_check")
        for interval in (self.interval, self.job_timeout, self.request_timeout, self.download_timeout):
            if not math.isfinite(interval) or interval <= 0:
                raise ValueError("Cloud video timeouts and polling interval must be positive")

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
        metadata = dict(metadata or {})
        if metadata.get("_prompt_prefetch_only"):
            raise ValueError("Cloud video submission requires an accepted storyboard")
        self._check_cancelled()
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"{self.api_key_env} is required for {self.provider_name}")
        seconds = self._seconds(duration_seconds)
        submit_url, payload = self._submission(
            image_path, reference_images or [], audio_paths or [], prompt, seconds, metadata,
        )
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if len(encoded) > 64_000_000:
            raise ValueError("Video request exceeds 64 MB. Reduce the size of the references.")
        fingerprint = hashlib.sha256(submit_url.encode() + b"\n" + encoded).hexdigest()
        ensure_dir(output_path.parent)
        job_path = output_path.with_suffix(output_path.suffix + ".cloud-job.json")
        with job_path.with_suffix(".lock").open("a") as lock:
            while True:
                self._check_cancelled()
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    self._wait(0.2)
            started_at = time.time()
            job = read_json(job_path) if job_path.is_file() else {}
            if job.get("fingerprint") != fingerprint:
                try:
                    submitted = self._api_json(submit_url, key, timeout=self.request_timeout, body=encoded)
                except HTTPError as error:
                    raise RuntimeError(
                        f"{self.provider_name} video submission returned HTTP {error.code}: {_http_error_detail(error)}"
                    ) from error
                job = {"fingerprint": fingerprint, **self._job_urls(submitted)}
                write_json(job_path, job)
            print(f"[video] {self.provider_name} task {job['id']} for {output_path.name}", flush=True)
            try:
                result = self._wait_for_result(job, key)
                media_url = self._result_video_url(result)
            except _VideoTaskFailed:
                job_path.unlink(missing_ok=True)
                raise
            needs_audio = self.native_dialogue and metadata.get("native_dialogue", True) and (
                metadata.get("dialogues") or metadata.get("subtitle_cues")
            )
            try:
                self._download(media_url, output_path, needs_audio=bool(needs_audio))
            except _InvalidVideo:
                job_path.unlink(missing_ok=True)
                raise
            write_json(output_path.with_suffix(output_path.suffix + ".job.json"), {
                "record_kind": "cloud_video_request",
                "provider": self.provider_name,
                "request_id": job["id"],
                "output_path": str(output_path),
                "started_at": started_at,
                "completed_at": time.time(),
            })
            job_path.unlink(missing_ok=True)
        usage = api_usage_from_response(
            result, stage="i2v", provider=self.provider_name, model=self.model, metadata=metadata,
        )
        metadata.update(model=self.model, seconds=seconds, provider_task_id=job["id"])
        if usage:
            metadata["api_usage"] = usage
        return AssetResult(path=output_path, provider=self.provider_name, kind="video", metadata=metadata)

    def _seconds(self, requested: float) -> int:
        if not math.isfinite(requested) or requested <= 0 or requested > self.maximum_seconds:
            raise ValueError(f"{self.model}: requested duration {requested:g}s exceeds configured generation capacity")
        seconds = max(self.minimum_seconds, math.ceil(requested))
        if self.durations:
            seconds = next((allowed for allowed in self.durations if allowed >= seconds), 0)
            if not seconds:
                raise ValueError(f"{self.model}: no supported duration for {requested:g}s")
        return seconds

    def _submission(
        self, image: Path, refs: list[Path], audio: list[Path], prompt: str, seconds: int,
        metadata: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        if self.reference_mode == "first_frame" and (refs or audio):
            raise ValueError(f"{self.model} accepts an opening image, without separate image or audio references")
        if len(refs) > self.max_reference_images or len(audio) > self.max_audio_references:
            raise ValueError(f"{self.model}: too many video reference images or audio clips")
        options = dict(self.options)
        if "seed" in options:
            options["seed"] = int(options["seed"]) + int(metadata.get("seed_offset") or 0)
        multimodal = self.reference_mode == "multimodal"
        image_role = "reference_image" if multimodal else "first_frame"
        if multimodal:
            image_label = "@image" if self.provider_name == "ark-video" else "Image "
            audio_label = "@audio" if self.provider_name == "ark-video" else "Audio "
            anchored = "{{Image 1}}" in prompt
            prompt = re.sub(r"\{\{Image (\d+)\}\}", lambda match: image_label + match[1], prompt)
            if not anchored:
                prompt = f"Start the scene from {image_label}1. {prompt}"
            speakers = metadata.get("audio_reference_speakers") or []
            if len(speakers) == len(audio) and audio:
                voice_refs = ", ".join(
                    f"{speaker}: {audio_label}{index}" for index, speaker in enumerate(speakers, 1)
                )
                prompt += f"\nSpeaker voice references: {voice_refs}."
        media = [
            (image_role, "image_url", _image_path_to_data_url(path, max_size=self.max_image_side))
            for path in [image, *refs]
        ]
        media.extend(("reference_audio", "audio_url", _audio_data_url(path)) for path in audio)
        submit_url = f"{self.endpoint}/{self.api.submit_path}"
        if self.provider_name == "happywan-video":
            return submit_url, {
                "model": self.model,
                "input": {"prompt": prompt, "media": [{"type": role, "url": url} for role, _, url in media]},
                "parameters": {
                    **options,
                    "reference_task_type": "reference" if multimodal else "auto",
                    "ratio": self.aspect_ratio, "duration": seconds, "audio": self.native_audio,
                },
            }
        return submit_url, {
            **options, "model": self.model,
            "content": [
                {"type": "text", "text": prompt},
                *({"type": kind, "role": role, kind: {"url": url}} for role, kind, url in media),
            ],
            "ratio": self.aspect_ratio, "duration": seconds, "generate_audio": self.native_audio,
        }

    def _job_urls(self, submitted: dict[str, Any]) -> dict[str, str]:
        data = submitted.get(self.api.submit_object) or {} if self.api.submit_object else submitted
        raw_id = data.get(self.api.id_field)
        if not isinstance(raw_id, str) or not raw_id:
            raise RuntimeError(f"{self.provider_name} did not return a video task ID: {_task_error(submitted)}")
        task_id = quote(raw_id, safe="")
        return {"id": raw_id, "status_url": f"{self.endpoint}/{self.api.status_path}/{task_id}"}

    def _wait_for_result(self, job: dict[str, str], key: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.job_timeout
        while (remaining := deadline - time.monotonic()) > 0:
            self._check_cancelled()
            try:
                response = self._api_json(job["status_url"], key, timeout=min(self.request_timeout, remaining))
                status = response.get(self.api.status_object, response) if self.api.status_object else response
                state = str(status.get(self.api.status_field) or "").lower()
                if (state in {"failed", "error", "canceled", "cancelled", "expired", "unknown"}
                        or status.get("error") or response.get("error")):
                    raise _VideoTaskFailed(f"{self.provider_name} task {job['id']} failed: {_task_error(status)}")
                if state in {"completed", "succeeded"}:
                    return {**status, "usage": status.get("usage") or response.get("usage")}
            except HTTPError as error:
                if error.code not in _TRANSIENT_HTTP_ERRORS:
                    raise RuntimeError(
                        f"{self.provider_name} task {job['id']} returned HTTP {error.code}"
                    ) from error
            except (URLError, TimeoutError):
                pass
            self._wait(min(self.interval, max(0.0, deadline - time.monotonic())))
        raise TimeoutError(f"{self.provider_name} task {job['id']} is still pending after {self.job_timeout:g}s")

    def _api_json(self, url: str, key: str, *, timeout: float, body: bytes | None = None) -> dict[str, Any]:
        if _origin(url) != self.origin:
            raise ValueError("Cloud video task endpoint left the configured API origin")
        request = Request(url, data=body, headers={"Content-Type": "application/json"})
        request.add_unredirected_header("Authorization", f"Bearer {key}")
        if self.provider_name == "happywan-video" and body is not None:
            request.add_header("X-DashScope-Async", "enable")
        with urlopen(request, timeout=timeout) as response:
            data = json.load(response)
        if not isinstance(data, dict):
            raise RuntimeError(f"{self.provider_name} returned an invalid task response")
        return data

    def _result_video_url(self, data: dict[str, Any]) -> str:
        result = data.get(self.api.result_object) or {} if self.api.result_object else data
        url = result.get(self.api.video_field)
        if not isinstance(url, str) or not url:
            raise _VideoTaskFailed(f"{self.provider_name} completed without a video URL")
        return urljoin(self.endpoint + "/", url)

    def _download(self, url: str, output: Path, *, needs_audio: bool) -> None:
        _origin(url)
        temporary_path: Path | None = None
        try:
            deadline = time.monotonic() + self.download_timeout
            with urlopen(Request(url), timeout=self.download_timeout) as response, tempfile.NamedTemporaryFile(
                dir=output.parent, suffix=".mp4", delete=False,
            ) as media:
                temporary_path = Path(media.name)
                size = 0
                while block := response.read1(1024 * 1024):
                    self._check_cancelled()
                    size += len(block)
                    if size > 256 * 1024 * 1024:
                        raise _InvalidVideo("Hosted video exceeds the 256 MiB download limit")
                    if time.monotonic() > deadline:
                        raise TimeoutError("Hosted video download timed out")
                    media.write(block)
            if _probe_video_duration(temporary_path) <= 0:
                raise _InvalidVideo(f"{self.provider_name} returned an unreadable video")
            if needs_audio and not _has_audio_stream(temporary_path):
                raise _InvalidVideo(f"{self.provider_name} returned a spoken shot without an audio track")
            self._check_cancelled()
            temporary_path.replace(output)
        finally:
            if temporary_path:
                temporary_path.unlink(missing_ok=True)

    def _check_cancelled(self) -> None:
        if callable(self.cancel_check):
            self.cancel_check()

    def _wait(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while (remaining := deadline - time.monotonic()) > 0:
            self._check_cancelled()
            time.sleep(min(0.2, remaining))


class _VideoTaskFailed(RuntimeError):
    pass


class _InvalidVideo(RuntimeError):
    pass


def _origin(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
        raise ValueError("Cloud video endpoints must be HTTP(S) URLs without credentials")
    return parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)


def _task_error(response: dict[str, Any]) -> str:
    error = (response.get("error") or response.get("failure") or response.get("message")
             or response.get("code") or response.get("status") or response.get("task_status"))
    if isinstance(error, dict):
        error = error.get("message") or error.get("code")
    return str(error or "unknown error")[:400]


def _http_error_detail(error: HTTPError) -> str:
    try:
        body = json.loads(error.read(4096))
    except (OSError, ValueError):
        return str(error.reason)
    return _task_error(body) if isinstance(body, dict) else str(error.reason)


def _audio_data_url(path: Path) -> str:
    mime = {".wav": "audio/wav", ".mp3": "audio/mp3"}.get(path.suffix.lower())
    if mime is None or path.stat().st_size > 15_000_000:
        raise ValueError("Video audio references must be WAV or MP3 files under 15 MB")
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"
