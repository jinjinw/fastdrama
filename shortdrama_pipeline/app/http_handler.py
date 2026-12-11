"""HTTP routes, authentication, static files, and media delivery.

The application supplies state and service callbacks through ``application``.
"""
from __future__ import annotations

import contextlib
import json
import os
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse


class ShortDramaRequestHandler(BaseHTTPRequestHandler):
    application: Any
    server_version = "ShortDramaUI/0.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        app = self.application
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if not self._check_auth(parsed):
                self._error(401, "access token required")
                return
            if path == "/":
                self._serve_file(app.WEB_DIR / "index.html")
            elif path in {"/app.css", "/studio-v2.css", "/app.js", "/series.js", "/series.css",
                          "/agent-markdown.js", "/i18n.js", "/vendor/markdown-it-15.0.3.min.js",
                          "/vendor/shortdrama-sans-sc-v1.woff2"}:
                self._serve_file(app.WEB_DIR / path.lstrip("/"))
            elif path == "/api/series":
                self._json({"series": app._list_series()})
            elif path.startswith("/api/series/"):
                series_id = unquote(path.removeprefix("/api/series/")).strip("/")
                self._series_json(app._series_payload, series_id)
            elif path == "/api/configs":
                self._json(
                    {
                        "configs": app._list_configs(),
                        "config_options": app._config_options(),
                        "default": app.DEFAULT_CONFIG,
                        "server_credentials": {
                            "provider": bool(os.environ.get("SHORTDRAMA_PROVIDER_API_KEY")),
                            "elevenlabs": bool(os.environ.get("ELEVENLABS_API_KEY")),
                        },
                    }
                )
            elif path == "/api/agent/tools":
                self._json({"tools": app.available_tools()})
            elif path == "/api/agent/sessions":
                view = (parse_qs(parsed.query).get("view") or [""])[0]
                self._json({"sessions": app._list_agent_sessions(summary_only=True) if view == "summary" else app._list_agent_sessions()})
            elif path.startswith("/api/agent/sessions/"):
                session_id = unquote(path.removeprefix("/api/agent/sessions/")).strip("/")
                self._json(app._agent_session_payload(session_id))
            elif path == "/api/runs":
                query = parse_qs(parsed.query)
                detailed = str((query.get("details") or [""])[0]).strip().lower() in {
                    "1",
                    "true",
                    "yes",
                }
                with contextlib.suppress(TypeError, ValueError):
                    recent_details = max(
                        0,
                        min(64, int((query.get("recent_details") or ["0"])[0])),
                    )
                if "recent_details" not in locals():
                    recent_details = 0
                search = str((query.get("search") or [""])[0]).strip()[:200]
                options = {"search": search} if search else {}
                runs, list_mode = app._list_runs_with_mode(
                    detailed=detailed, recent_details=recent_details, **options,
                )
                self._json({"runs": runs, "list_mode": list_mode})
            elif path == "/api/jobs":
                query = parse_qs(parsed.query)
                run_id = str((query.get("run_id") or [""])[0]).strip()
                self._json(app._jobs_payload(run_id=app._clean_run_id(run_id)) if run_id else app._jobs_payload())
            elif path.startswith("/api/runs/") and path.endswith("/image-attempts/view"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/image-attempts/view")).strip("/")
                self._html(app._run_image_attempts_html(run_id))
            elif path.startswith("/api/runs/") and path.endswith("/image-attempts"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/image-attempts")).strip("/")
                query = parse_qs(parsed.query)
                stage = (query.get("stage") or [""])[0]
                item_id = (query.get("id") or [""])[0]
                if stage or item_id:
                    self._json(app._run_image_attempts_payload(run_id, stage=stage, item_id=item_id))
                else:
                    self._json(app._run_image_attempts_payload(run_id))
            elif path.startswith("/api/runs/") and path.endswith("/trace"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/trace")).strip("/")
                self._json(app._run_trace_payload(run_id))
            elif path.startswith("/api/runs/") and path.endswith("/assets/impact"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/assets/impact")).strip("/")
                query = parse_qs(parsed.query)
                self._json(app._image_change_impact(
                    run_id, (query.get("kind") or [""])[0], (query.get("id") or [""])[0],
                ))
            elif path.startswith("/api/runs/"):
                run_id = unquote(path.removeprefix("/api/runs/")).strip("/")
                view = str((parse_qs(parsed.query).get("view") or [""])[0]).strip().lower()
                self._json(app._run_core_payload(run_id) if view == "core" else app._run_payload(run_id))
            elif path.startswith("/api/jobs/"):
                job_id = unquote(path.removeprefix("/api/jobs/")).strip("/")
                view = (parse_qs(parsed.query).get("view") or [""])[0]
                self._json(app._job_payload(job_id, profile_only=True) if view == "profile" else app._job_payload(job_id))
            elif path.startswith("/media/"):
                rel_path = unquote(path.removeprefix("/media/"))
                self._serve_media(rel_path)
            else:
                self._error(404, "not found")
        except Exception as exc:  # pragma: no cover - exposed in browser
            if app._is_client_disconnect(exc):
                return
            self._error(500, exc, where="api.get")

    def do_POST(self) -> None:
        app = self.application
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if not self._check_auth(parsed):
                self._error(401, "access token required")
                return
            body = self._read_json()
            body["_server_base_url"] = app._request_base_url(self)
            if path == "/api/series":
                self._series_json(app._create_series, body)
            elif path.startswith("/api/series/") and path.endswith("/episodes"):
                series_id = unquote(path.removeprefix("/api/series/").removesuffix("/episodes")).strip("/")
                self._series_json(app._create_series_episode, series_id, body)
            elif path.startswith("/api/series/") and path.endswith("/publish"):
                series_id = unquote(path.removeprefix("/api/series/").removesuffix("/publish")).strip("/")
                self._series_json(app._publish_series_assets, series_id, body)
            elif path == "/api/plan":
                self._json(app._submit_project_job(
                    str(body.get("run_id") or ""), path, body, lambda: app._start_plan_job(body)
                ))
            elif path == "/api/agent/sessions":
                self._json(app._create_agent_session(body))
            elif path == "/api/agent/sessions/resolve":
                self._json(app._resolve_agent_session(body))
            elif path.startswith("/api/jobs/") and path.endswith("/cancel"):
                job_id = unquote(path.removeprefix("/api/jobs/").removesuffix("/cancel")).strip("/")
                self._json(app._cancel_job(job_id))
            elif path.startswith("/api/agent/sessions/") and path.endswith("/cancel"):
                session_id = unquote(path.removeprefix("/api/agent/sessions/").removesuffix("/cancel")).strip("/")
                self._json(app._cancel_agent_turn(session_id, language=body.get("reply_language")))
            elif path.startswith("/api/agent/sessions/") and path.endswith("/language"):
                session_id = unquote(path.removeprefix("/api/agent/sessions/").removesuffix("/language")).strip("/")
                self._json(app._set_agent_reply_language(session_id, body.get("reply_language")))
            elif path.startswith("/api/agent/sessions/") and path.endswith("/messages"):
                session_id = unquote(path.removeprefix("/api/agent/sessions/").removesuffix("/messages")).strip("/")
                self._json(app._send_agent_message(session_id, body))
            elif path.startswith("/api/runs/") and path.endswith("/intro-beats/regenerate"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/intro-beats/regenerate")).strip("/")
                self._json(app._submit_project_job(run_id, path, body, lambda: app._start_intro_beat_job(run_id, body)))
            elif path.startswith("/api/runs/") and path.endswith("/intro-beats/versions"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/intro-beats/versions")).strip("/")
                self._json(app._update_intro_beat_version(run_id, body))
            elif path.startswith("/api/runs/") and path.endswith("/duplicate"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/duplicate")).strip("/")
                self._json(app._submit_project_job(run_id, path, body, lambda: app._start_duplicate_run_job(run_id, body)))
            elif path.startswith("/api/runs/") and path.endswith("/plan"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/plan")).strip("/")
                self._json(app._save_plan(run_id, body))
            elif path.startswith("/api/runs/") and path.endswith("/config"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/config")).strip("/")
                self._json(app._update_run_config(run_id, body))
            elif path.startswith("/api/runs/") and path.endswith("/generate"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/generate")).strip("/")
                self._json(app._submit_project_job(run_id, path, body, lambda: app._start_generate_job(run_id, body)))
            elif path.startswith("/api/runs/") and path.endswith("/stage"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/stage")).strip("/")
                self._json(app._submit_project_job(run_id, path, body, lambda: app._start_stage_job(run_id, body)))
            elif path.startswith("/api/runs/") and path.endswith("/assets/regenerate"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/assets/regenerate")).strip("/")
                self._json(app._submit_project_job(run_id, path, body, lambda: app._start_asset_job(run_id, body)))
            elif path.startswith("/api/runs/") and path.endswith("/assets/replace"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/assets/replace")).strip("/")
                self._json(app._replace_asset(run_id, body))
            elif path.startswith("/api/runs/") and path.endswith("/image-attempts/restore"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/image-attempts/restore")).strip("/")
                self._json(app._restore_image_attempt_version(run_id, body))
            elif path.startswith("/api/runs/") and path.endswith("/clips/rebuild"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/clips/rebuild")).strip("/")
                self._json(app._submit_project_job(run_id, path, body, lambda: app._start_clip_job(run_id, body)))
            elif path.startswith("/api/runs/") and path.endswith("/final/rebuild"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/final/rebuild")).strip("/")
                self._json(app._submit_project_job(run_id, path, body, lambda: app._start_final_job(run_id, body)))
            elif path.startswith("/api/runs/") and path.endswith("/final/versions/select"):
                run_id = unquote(path.removeprefix("/api/runs/").removesuffix("/final/versions/select")).strip("/")
                self._json(app._select_final_version(run_id, body))
            else:
                self._error(404, "not found")
        except Exception as exc:  # pragma: no cover - exposed in browser
            if app._is_client_disconnect(exc):
                return
            self._error(500, exc, where="api.post")

    def _series_json(self, operation: Any, *args: Any) -> None:
        from shortdrama_pipeline.core.workflow_errors import UserInputError
        try:
            result = operation(*args)
        except FileNotFoundError as error:
            raise UserInputError("剧集或共享素材不存在", status=404) from error
        except ValueError as error:
            raise UserInputError(str(error)) from error
        self._json(result)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        return data

    def _json(self, data: Any, status: int = 200) -> None:
        payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        self._write_response(status, "application/json; charset=utf-8", payload)

    def _html(self, markup: str, status: int = 200) -> None:
        payload = markup.encode("utf-8")
        self._write_response(status, "text/html; charset=utf-8", payload)

    def _error(self, status: int, message: BaseException | str, *, where: str = "api") -> None:
        app = self.application
        if app._is_client_disconnect(message):
            return
        from shortdrama_pipeline.core.workflow_errors import UserInputError
        if isinstance(message, UserInputError):
            status = message.http_status
        envelope = app.error_envelope(message, where=where, extra={"http_status": status})
        if status == 401:
            envelope.update(
                {
                    "code": "auth.token_required",
                    "category": "auth",
                    "message": "访问需要 token，请使用带 token 的页面链接。",
                    "retryable": False,
                }
            )
        elif status == 404:
            envelope.update(
                {
                    "code": "http.not_found",
                    "category": "http",
                    "message": "请求的资源不存在。",
                    "retryable": False,
                }
            )
        if status >= 500:
            app.append_error_log(envelope)
        public_detail = app._public_error_detail(envelope)
        language = "en" if self.headers.get("X-ShortDrama-Language") == "en" else "zh"
        message_text = app.public_error_message(envelope, language=language)
        self._json(
            {
                "error": message_text,
                "error_message": message_text,
                "error_detail": public_detail,
            },
            status=status,
        )

    def _serve_file(self, path: Path) -> None:
        app = self.application
        if not path.exists():
            self._error(404, "static file not found")
            return
        content_type = app._file_content_type(str(path))
        data = path.read_bytes()
        self._write_response(200, content_type, data)

    def _serve_media(self, rel_path: str) -> None:
        app = self.application
        path = (app.ROOT / rel_path).resolve()
        # The UI token grants access to project media, not the repository's
        # api.env, source, model weights or container images. Resolve both
        # sides so symlinks cannot escape the explicitly shared directories.
        media_roots = (
            app.ROOT / "outputs", app.ROOT / "assets", app.ROOT / "uploads",
            app.AGENT_STATE_DIR, app.FINAL_SPOOL_ROOT, app.RECOVERY_SPOOL_ROOT,
        )
        allowed = any(path.is_relative_to(Path(root).resolve()) for root in media_roots)
        if not allowed or not path.exists() or not path.is_file():
            self._error(404, "media not found")
            return
        content_type = app._file_content_type(str(path))
        if path.name == "profile_gantt.svg" and path.parent.name == "reports":
            self._serve_profile_chart(path, content_type)
            return
        size = path.stat().st_size
        range_header = str(self.headers.get("Range") or "").strip()
        try:
            byte_range = app._parse_http_byte_range(range_header, size) if range_header else None
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Accept-Ranges", "bytes")
            self._maybe_set_auth_cookie()
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        start, end = byte_range if byte_range is not None else (0, max(0, size - 1))
        length = max(0, end - start + 1)
        try:
            self.send_response(206 if byte_range is not None else 200)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            if byte_range is not None:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self._maybe_set_auth_cookie()
            self.send_header("Content-Length", str(length))
            self.end_headers()
            with path.open("rb") as handle:
                handle.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = handle.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except app.CLIENT_DISCONNECT_ERRORS:
            return

    def _serve_profile_chart(self, path: Path, content_type: str) -> None:
        # Standalone SVG documents do not inherit the Studio's Chinese font.
        # Keep the saved report intact, including reports from earlier runs.
        document = path.read_bytes()
        close = document.rfind(b"</svg>")
        if close >= 0:
            style = (
                b'<style>@import url("/app.css?v=20261126-readable-workspace");'
                b'text{font-family:"ShortDrama Sans SC",system-ui,sans-serif}</style>'
            )
            document = document[:close] + style + document[close:]
        self._write_response(200, content_type, document)

    def _write_response(self, status: int, content_type: str, payload: bytes) -> bool:
        app = self.application
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self._maybe_set_auth_cookie()
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return True
        except app.CLIENT_DISCONNECT_ERRORS:
            return False

    def _check_auth(self, parsed) -> bool:
        app = self.application
        if not app.ACCESS_TOKEN:
            return True
        token = parse_qs(parsed.query).get("token", [""])[0]
        token = token or self.headers.get("X-ShortDrama-Token", "")
        if not token:
            token = app._cookie_value(self.headers.get("Cookie", ""), "sd_token")
        ok = token == app.ACCESS_TOKEN
        self._auth_cookie = ok
        return ok

    def _maybe_set_auth_cookie(self) -> None:
        app = self.application
        if getattr(self, "_auth_cookie", False) and app.ACCESS_TOKEN:
            self.send_header(
                "Set-Cookie",
                f"sd_token={app.ACCESS_TOKEN}; HttpOnly; SameSite=Lax; Path=/; Max-Age=604800",
            )
