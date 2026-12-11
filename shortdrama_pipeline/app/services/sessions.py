"""Agent sessions, messages, cancellation, compaction, and automatic continuation."""
from __future__ import annotations

import base64
import contextlib
import json
import mimetypes
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from shortdrama_pipeline.agent.language import reply_language
from shortdrama_pipeline.agent.progress import AgentTurnProgress
from shortdrama_pipeline.core.series import SeriesStore, episode_metadata


class AgentSessionService:
    def __init__(self, application: Any) -> None:
        self.application = application

    def _load_agent_sessions_locked(self) -> None:
        app = self.application
        if not app.AGENT_SESSIONS_PATH.exists():
            return
        try:
            data = app.read_json(app.AGENT_SESSIONS_PATH)
        except Exception as exc:
            print(f"[agent] failed to load persisted sessions: {exc}", flush=True)
            return
        sessions = data.get("sessions") if isinstance(data, dict) else {}
        if not isinstance(sessions, dict):
            return
        for session_id, raw in sessions.items():
            if not isinstance(raw, dict):
                continue
            session = app._normalize_agent_session(raw, fallback_session_id=str(session_id))
            if session:
                app.AGENT_SESSIONS[str(session["session_id"])] = session

    def _save_agent_sessions_locked(self) -> None:
        app = self.application
        app.ensure_dir(app.AGENT_STATE_DIR)
        payload = {
            "schema_version": 1,
            "updated_at": time.time(),
            "sessions": {
                str(session_id): app._agent_session_for_persistence(session)
                for session_id, session in sorted(
                    app.AGENT_SESSIONS.items(),
                    key=lambda item: float(item[1].get("updated_at") or 0),
                    reverse=True,
                )
            },
        }
        app.write_json(app.AGENT_SESSIONS_PATH, payload)

    def _normalize_agent_session(self, raw: dict[str, Any], *, fallback_session_id: str = "") -> dict[str, Any]:
        app = self.application
        now = time.time()
        session_id = app._clean_agent_session_id(raw.get("session_id")) or app._clean_agent_session_id(fallback_session_id)
        if not session_id:
            return {}
        last_job_id = str(raw.get("last_job_id") or "")
        job_notices = list(raw.get("job_notices") or [])[-100:] if isinstance(raw.get("job_notices"), list) else []
        last_job_status = str(raw.get("last_job_status") or "")
        if not last_job_status and last_job_id and last_job_id in job_notices:
            # Older persisted sessions did not store the terminal status, but a
            # notice is written only after that job has completed/failed/cancelled.
            last_job_status = "terminal"
        session = {
            "session_id": session_id,
            "run_id": app._optional_run_id(raw.get("run_id")),
            "reply_language": reply_language(raw.get("reply_language")),
            "created_at": float(raw.get("created_at") or now),
            "updated_at": float(raw.get("updated_at") or now),
            "last_job_id": last_job_id,
            "last_job_status": last_job_status,
            "job_notices": job_notices,
            "auto_chain": raw.get("auto_chain") if isinstance(raw.get("auto_chain"), dict) else {"active": False},
            "messages": list(raw.get("messages") or [])[-200:] if isinstance(raw.get("messages"), list) else [],
            "turn_records": list(raw.get("turn_records") or [])[-80:] if isinstance(raw.get("turn_records"), list) else [],
            "compacted_summary": str(raw.get("compacted_summary") or ""),
            "compacted_turns": int(raw.get("compacted_turns") or 0),
            "last_compaction_reason": str(raw.get("last_compaction_reason") or ""),
            "compaction_snapshots": list(raw.get("compaction_snapshots") or [])[-20:] if isinstance(raw.get("compaction_snapshots"), list) else [],
            "documents": list(raw.get("documents") or [])[-6:] if isinstance(raw.get("documents"), list) else [],
            "recovered": True,
        }
        return session

    def _agent_session_for_persistence(self, session: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        clean = {
            "session_id": session.get("session_id"),
            "run_id": session.get("run_id", ""),
            "reply_language": reply_language(session.get("reply_language")),
            "created_at": session.get("created_at"),
            "updated_at": session.get("updated_at"),
            "last_job_id": session.get("last_job_id", ""),
            "last_job_status": session.get("last_job_status", ""),
            "job_notices": list(session.get("job_notices") or [])[-100:],
            "auto_chain": app._sanitize_agent_auto_chain(session.get("auto_chain") if isinstance(session.get("auto_chain"), dict) else {}),
            "messages": list(session.get("messages") or [])[-200:],
            "turn_records": list(session.get("turn_records") or [])[-80:],
            "compacted_summary": session.get("compacted_summary", ""),
            "compacted_turns": int(session.get("compacted_turns") or 0),
            "last_compaction_reason": session.get("last_compaction_reason", ""),
            "compaction_snapshots": list(session.get("compaction_snapshots") or [])[-20:],
            "documents": list(session.get("documents") or [])[-6:],
            "recovered": bool(session.get("recovered")),
        }
        return json.loads(json.dumps(clean, ensure_ascii=False, default=str))

    def _sanitize_agent_auto_chain(self, chain: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        clean = dict(chain or {})
        body = clean.get("body") if isinstance(clean.get("body"), dict) else {}
        clean["body"] = app._agent_auto_chain_body(body)
        return clean

    def _append_agent_jsonl(self, session_id: str, name: str, record: dict[str, Any]) -> None:
        app = self.application
        safe_session = app._clean_agent_session_id(session_id) or "unknown"
        path = app.ensure_dir(app.AGENT_STATE_DIR / safe_session) / name
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def _list_agent_sessions(self, *, summary_only: bool = False) -> list[dict[str, Any]]:
        app = self.application
        with app.AGENT_LOCK:
            sessions = [app._public_agent_session(session, include_messages=False, summary_only=summary_only)
                        for session in app.AGENT_SESSIONS.values()]
        return sorted(sessions, key=lambda item: float(item.get("updated_at") or 0), reverse=True)

    def _create_agent_session(self, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        session = app._new_agent_session(body)
        with app.AGENT_LOCK:
            app.AGENT_SESSIONS[session["session_id"]] = session
            app._save_agent_sessions_locked()
        return {"session": app._public_agent_session(session)}

    def _resolve_agent_session(self, body: dict[str, Any]) -> dict[str, Any]:
        """Restore a project's conversation without retargeting ongoing work."""
        app = self.application
        run_id = app._clean_run_id(str(body.get("run_id") or ""))
        run_dir = app._run_dir(run_id)
        if not run_dir.is_dir():
            raise FileNotFoundError("项目不存在，无法恢复会话")
        meta = episode_metadata(run_dir)
        series_id = str(meta.get("series_id") or "")
        with app.AGENT_LOCK:
            if series_id:
                store = SeriesStore(app.ROOT)
                series = store.load(series_id)
                if run_id not in {row["run_id"] for row in series["episodes"]}:
                    raise ValueError("项目未登记在对应连续剧中")
                session = app.AGENT_SESSIONS.get(str(series.get("agent_session_id") or ""))
                if not session:
                    # Persist one stable association for all episodes. Recheck
                    # under the series lock before adopting an older session.
                    with store.edit(series_id) as series:
                        session = app.AGENT_SESSIONS.get(str(series.get("agent_session_id") or ""))
                        if not session:
                            run_ids = {row["run_id"] for row in series["episodes"]}
                            if run_id not in run_ids:
                                raise ValueError("项目未登记在对应连续剧中")
                            session = self._conversation_for_runs_locked(run_ids)
                            if not session:
                                session = app._new_agent_session({"run_id": run_id})
                                app.AGENT_SESSIONS[session["session_id"]] = session
                            app._save_agent_sessions_locked()
                            series["agent_session_id"] = session["session_id"]
            else:
                session = self._conversation_for_runs_locked({run_id})
                if not session:
                    session = app._new_agent_session({"run_id": run_id})
                    app.AGENT_SESSIONS[session["session_id"]] = session
                    app._save_agent_sessions_locked()
            return {"session": app._public_agent_session(session),
                    "run_id": run_id, "series_id": series_id}

    def _conversation_for_runs_locked(self, run_ids: set[str]) -> dict[str, Any] | None:
        app = self.application
        candidates = [session for session in app.AGENT_SESSIONS.values()
                      if session.get("run_id") in run_ids or any(
                          isinstance(row, dict) and row.get("run_id") in run_ids
                          for row in session.get("turn_records") or [])]
        if not candidates:
            return None

        def priority(session: dict[str, Any]) -> tuple:
            active = app._agent_active_turn_public(str(session["session_id"])).get("active")
            chain = session.get("auto_chain") or {}
            history = len(session.get("messages") or []) + int(session.get("compacted_turns") or 0)
            return (bool(active or chain.get("active")), history,
                    float(session.get("updated_at") or 0), str(session["session_id"]))

        # Prefer the ongoing/original conversation to empty sessions created by
        # the old per-episode lookup. Other histories remain available as-is.
        return max(candidates, key=priority)

    def _new_agent_session(self, body: dict[str, Any], session_id: str | None = None) -> dict[str, Any]:
        app = self.application
        now = time.time()
        return {
            "session_id": app._clean_agent_session_id(session_id) or uuid.uuid4().hex[:12],
            "run_id": app._optional_run_id(body.get("run_id")),
            "reply_language": reply_language(body.get("reply_language")),
            "created_at": now,
            "updated_at": now,
            "last_job_id": "",
            "last_job_status": "",
            "job_notices": [],
            "auto_chain": {"active": False},
            "messages": [],
            "turn_records": [],
            "compacted_summary": "",
            "compacted_turns": 0,
            "last_compaction_reason": "",
            "compaction_snapshots": [],
            "documents": [],
            "recovered": bool(session_id),
        }

    def _ingest_agent_attachments(self, session_id: str, raw_attachments: Any) -> list[dict[str, Any]]:
        app = self.application
        attachments = raw_attachments if isinstance(raw_attachments, list) else []
        if not attachments:
            return []
        if len(attachments) > 3:
            raise ValueError("at most 3 documents can be attached to one message")
        safe_session = app._clean_agent_session_id(session_id)
        if not safe_session:
            raise ValueError("invalid agent session for document attachment")
        output_dir = app.ensure_dir(app.AGENT_STATE_DIR / safe_session / "attachments")
        records: list[dict[str, Any]] = []
        total_characters = 0
        for item in attachments:
            if not isinstance(item, dict):
                raise ValueError("attachment must be an object")
            original_name = Path(str(item.get("name") or "document")).name
            suffix = Path(original_name).suffix.lower()
            if suffix not in app.SUPPORTED_DOCUMENT_EXTENSIONS:
                allowed = ", ".join(sorted(app.SUPPORTED_DOCUMENT_EXTENSIONS))
                raise ValueError(f"unsupported document type {suffix or '<none>'}; allowed: {allowed}")
            data_url = str(item.get("data_url") or "")
            if not data_url:
                raise ValueError(f"attachment data is missing: {original_name}")
            try:
                encoded = data_url.split(",", 1)[1] if data_url.startswith("data:") else data_url
                content = base64.b64decode(encoded, validate=True)
            except Exception as exc:
                raise ValueError(f"invalid attachment encoding: {original_name}") from exc
            if len(content) > 15 * 1024 * 1024:
                raise ValueError(f"attachment exceeds 15 MB: {original_name}")
            safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(original_name).stem).strip("._") or "document"
            stored_name = f"{uuid.uuid4().hex[:12]}_{safe_stem[:80]}{suffix}"
            stored_path = output_dir / stored_name
            stored_path.write_bytes(content)
            remaining = max(1, 160_000 - total_characters)
            extracted = app.extract_document_text(stored_path, max_chars=min(100_000, remaining))
            text = app._redact_secret_text(str(extracted["text"]))
            total_characters += len(text)
            records.append(
                {
                    "id": uuid.uuid4().hex[:12],
                    "name": original_name,
                    "path": str(stored_path.relative_to(app.ROOT)),
                    "mime_type": str(item.get("type") or mimetypes.guess_type(original_name)[0] or "application/octet-stream"),
                    "size": len(content),
                    "text": text,
                    "characters": len(text),
                    "page_count": extracted.get("page_count"),
                    "truncated": bool(extracted.get("truncated")),
                    "created_at": time.time(),
                }
            )
            if total_characters >= 160_000:
                break
        return records

    def _reference_purpose(self, value: Any) -> str:
        app = self.application
        purpose = str(value or "auto").strip().lower()
        return purpose if purpose in app.AGENT_REFERENCE_PURPOSES else "auto"

    def _ingest_agent_reference_images(self, session_id: str, raw_images: Any) -> list[dict[str, Any]]:
        app = self.application
        images = raw_images if isinstance(raw_images, list) else []
        if not images:
            return []
        if len(images) > 6:
            raise ValueError("at most 6 reference images can be attached to one message")
        safe_session = app._clean_agent_session_id(session_id)
        if not safe_session:
            raise ValueError("invalid agent session for reference image attachment")
        output_dir = app.ensure_dir(app.AGENT_STATE_DIR / safe_session / "reference_images")
        records: list[dict[str, Any]] = []
        for item in images:
            if not isinstance(item, dict):
                raise ValueError("reference image must be an object")
            original_name = Path(str(item.get("name") or "reference.png")).name
            data_url = str(item.get("data_url") or "")
            if not data_url.startswith("data:image/"):
                raise ValueError(f"reference image data is invalid: {original_name}")
            mime_type = data_url[5:].split(";", 1)[0].lower()
            suffix = app.AGENT_REFERENCE_IMAGE_MIMES.get(mime_type)
            if not suffix:
                raise ValueError(f"unsupported reference image type: {mime_type}")
            content = app._decode_data_url(data_url)
            if len(content) > 20 * 1024 * 1024:
                raise ValueError(f"reference image exceeds 20 MB: {original_name}")
            safe_stem = app._safe_filename(Path(original_name).stem)[:80] or "reference"
            stored_path = output_dir / f"{uuid.uuid4().hex[:12]}_{safe_stem}{suffix}"
            stored_path.write_bytes(content)
            try:
                from PIL import Image

                with Image.open(stored_path) as image:
                    image.verify()
            except Exception as exc:
                stored_path.unlink(missing_ok=True)
                raise ValueError(f"invalid reference image: {original_name}") from exc
            relative_path = str(stored_path.relative_to(app.ROOT))
            records.append(
                {
                    "id": uuid.uuid4().hex[:12],
                    "kind": "reference_image",
                    "media_type": "image",
                    "name": original_name,
                    "path": relative_path,
                    "url": f"/media/{relative_path}",
                    "mime_type": mime_type,
                    "size": len(content),
                    "reference_usage": app._reference_purpose(item.get("reference_usage")),
                    "reference_target": str(item.get("reference_target") or "").strip()[:120],
                    "source": "user_upload",
                    "approved": True,
                    "created_at": time.time(),
                }
            )
        return records

    def _public_agent_document(self, document: dict[str, Any]) -> dict[str, Any]:
        return {
            key: document.get(key)
            for key in (
                "id",
                "name",
                "path",
                "mime_type",
                "size",
                "characters",
                "page_count",
                "truncated",
                "created_at",
            )
        }

    def _clean_agent_session_id(self, value: Any) -> str:
        raw = str(value or "").strip()
        if not raw:
            return ""
        return "".join(ch for ch in raw if ch.isalnum() or ch in {"-", "_"})[:64]

    def _agent_planning_request(self, request: Any, body: dict[str, Any], story_mode: str) -> tuple[str, dict[str, Any]]:
        app = self.application
        raw_request = str(request or "").strip()
        if story_mode == "random":
            return app._random_story_request(body)
        return raw_request, {}

    def _agent_original_request(self, planner_request: Any, body: dict[str, Any]) -> str:
        body_message = str(body.get("message") or "").strip()
        if body_message and not bool(body.get("_agent_auto_chain_internal")):
            return body_message
        return str(planner_request or "").strip()

    def _append_agent_documents_to_request(self, value: str, context: dict[str, Any]) -> str:
        documents = context.get("documents") if isinstance(context.get("documents"), list) else []
        if not documents:
            return value
        sections = [str(value or "").strip(), "附加的原始文档内容如下："]
        for document in documents[-6:]:
            if not isinstance(document, dict):
                continue
            name = str(document.get("name") or "document")
            text = str(document.get("text") or "").strip()
            if text:
                sections.extend([f"--- BEGIN DOCUMENT: {name} ---", text, f"--- END DOCUMENT: {name} ---"])
        return "\n\n".join(section for section in sections if section)

    def _append_agent_references_to_request(self, value: str, context: dict[str, Any]) -> str:
        app = self.application
        assets = context.get("selected_assets") if isinstance(context.get("selected_assets"), list) else []
        references = [
            item
            for item in assets
            if isinstance(item, dict)
            and str(item.get("media_type") or "").lower() == "image"
            and str(item.get("path") or "").strip()
        ]
        if not references:
            return value
        purpose_labels = {
            "auto": "由用户本条消息判断用途",
            "subject": "角色/主角参考",
            "scene": "场景参考",
            "style": "全局画风参考",
            "prop": "道具参考",
            "shot": "特定分镜参考",
        }
        lines = [
            str(value or "").strip(),
            "用户本轮已确认使用以下本地参考图。必须逐字保留 path，并写入策划中正确对象的 reference_images；不要只把它描述进 prompt：",
        ]
        for index, item in enumerate(references, start=1):
            purpose = app._reference_purpose(item.get("reference_usage"))
            target = str(item.get("reference_target") or "").strip()
            source = str(item.get("source") or "project")
            approved = bool(item.get("approved", source != "web_search"))
            if source == "web_search" and not approved:
                continue
            lines.append(
                f"{index}. path={item['path']}；用途={purpose_labels[purpose]}"
                + (f"；目标={target}" if target else "")
            )
        return "\n".join(line for line in lines if line)

    def _random_story_request(self, body: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        shot_count = 0
        with contextlib.suppress(TypeError, ValueError):
            parsed = int(body.get("shot_count") or 0)
            if parsed > 0:
                shot_count = parsed
        seed = uuid.uuid4().hex[:8]
        info = {
            "seed": seed,
            "mode": "llm_random",
            "shot_count": shot_count or "auto",
        }
        count_instruction = (
            f"- 严格分镜数：{shot_count}\n"
            if shot_count > 0
            else "- 分镜数：按故事的信息量和戏剧节拍自动决定，简单故事不灌水，复杂转折不硬压缩\n"
        )
        request = (
            f"随机新故事生成（seed: {seed}）。请你自主判断并创作一部原创中文短剧："
        "题材、主角、场景、核心冲突、反转方式和视觉风格都由你根据 seed 独立选择。"
        "不要复述用户这句命令，不要套用固定模板。\n"
            + count_instruction
            +
            "要求：故事要有明确起承转合，主体、道具、场景要适合后续生成一致性参考图；"
        "剧情必须具体、可拍、低废图率，避免泛泛的抽象概念。"
        )
        return request, info

    def _agent_session_payload(self, session_id: str) -> dict[str, Any]:
        app = self.application
        with app.AGENT_LOCK:
            session = app.AGENT_SESSIONS.get(session_id)
            if not session:
                raise KeyError(f"unknown agent session {session_id}")
            return {"session": app._public_agent_session(session)}

    def _set_agent_reply_language(self, session_id: str, value: Any) -> dict[str, str]:
        app = self.application
        language = reply_language(value)
        with app.AGENT_LOCK:
            session = app.AGENT_SESSIONS.get(session_id)
            if not session:
                raise ValueError(f"unknown Agent session: {session_id}")
            if session.get("reply_language") != language:
                session["reply_language"] = language
                app._save_agent_sessions_locked()
        return {"reply_language": language}

    def _send_agent_message(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        request_id = re.sub(r"[^A-Za-z0-9._-]+", "", str(body.get("client_request_id") or ""))[:96]
        if not request_id:
            return app._send_agent_message_once(session_id, body)

        key = (session_id, request_id)
        owner = False
        with app.AGENT_REQUESTS_LOCK:
            entry = app.AGENT_REQUESTS.get(key)
            if entry is None:
                entry = {
                    "created_at": time.time(),
                    "event": threading.Event(),
                    "result": None,
                    "error": None,
                }
                app.AGENT_REQUESTS[key] = entry
                owner = True

        if not owner:
            if not entry["event"].wait(timeout=app.AGENT_REQUEST_WAIT_SECONDS):
                raise TimeoutError("matching agent request is still running")
            if entry.get("error") is not None:
                raise RuntimeError(str(entry["error"]))
            return json.loads(json.dumps(entry.get("result") or {}, ensure_ascii=False, default=str))

        try:
            result = app._send_agent_message_once(session_id, body)
            with app.AGENT_REQUESTS_LOCK:
                entry["result"] = result
            return result
        except Exception as exc:
            with app.AGENT_REQUESTS_LOCK:
                entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            with app.AGENT_REQUESTS_LOCK:
                entry["event"].set()
                if len(app.AGENT_REQUESTS) > app.AGENT_REQUEST_CACHE_LIMIT:
                    completed = sorted(
                        (
                            (cached_key, cached_entry)
                            for cached_key, cached_entry in app.AGENT_REQUESTS.items()
                            if cached_entry["event"].is_set() and cached_key != key
                        ),
                        key=lambda item: float(item[1].get("created_at") or 0),
                    )
                    overflow = len(app.AGENT_REQUESTS) - app.AGENT_REQUEST_CACHE_LIMIT
                    for cached_key, _ in completed[:overflow]:
                        app.AGENT_REQUESTS.pop(cached_key, None)

    def _begin_agent_turn(self, session_id: str) -> dict[str, Any]:
        app = self.application
        entry = {
            "turn_token": uuid.uuid4().hex,
            "cancel_event": threading.Event(),
            "started_at": time.time(),
        }
        entry['progress'] = AgentTurnProgress(uuid.uuid4().hex[:12], entry['started_at'])
        with app.AGENT_ACTIVE_TURNS_LOCK:
            previous = app.AGENT_ACTIVE_TURNS.get(session_id)
            if previous and not previous["cancel_event"].is_set():
                raise RuntimeError("this Agent session already has an active turn")
            app.AGENT_ACTIVE_TURNS[session_id] = entry
        return entry

    def _finish_agent_turn(self, session_id: str, turn_token: str) -> None:
        app = self.application
        with app.AGENT_ACTIVE_TURNS_LOCK:
            current = app.AGENT_ACTIVE_TURNS.get(session_id)
            if current and current.get("turn_token") == turn_token:
                app.AGENT_ACTIVE_TURNS.pop(session_id, None)

    def _agent_active_turn_public(self, session_id: str) -> dict[str, Any]:
        app = self.application
        with app.AGENT_ACTIVE_TURNS_LOCK:
            entry = app.AGENT_ACTIVE_TURNS.get(session_id)
            if not entry:
                return {"active": False, "cancel_requested": False}
            cancel_requested = bool(entry["cancel_event"].is_set())
            return {
                "active": not cancel_requested,
                "cancel_requested": cancel_requested,
                "started_at": entry.get("started_at"),
                "preview": entry['progress'].preview() if not cancel_requested else None,
            }

    def _cancel_agent_turn(self, session_id: str, *, language: str | None = None) -> dict[str, Any]:
        app = self.application
        submitted_job_id = ""
        with app.AGENT_ACTIVE_TURNS_LOCK:
            entry = app.AGENT_ACTIVE_TURNS.get(session_id)
            if entry:
                entry["cancel_event"].set()
                submitted_job_id = str(entry.get("submitted_job_id") or "")

        with app.AGENT_LOCK:
            session = app.AGENT_SESSIONS.get(session_id)
            if not session:
                raise ValueError(f"unknown Agent session: {session_id}")
            auto_chain = session.get("auto_chain") if isinstance(session.get("auto_chain"), dict) else {}
            language = reply_language(language or session.get("reply_language"))
            chain_was_active = bool(auto_chain.get("active"))
            active_job_id = str(
                submitted_job_id
                or auto_chain.get("active_job_id")
                or session.get("last_job_id")
                or ""
            )
            with app.JOBS_LOCK:
                active_job = app.JOBS.get(active_job_id) if active_job_id else None
                job_is_active = bool(
                    active_job
                    and str(active_job.get("status") or "") in {"queued", "running", "cancelling"}
                )
            has_active_work = bool(entry or chain_was_active or job_is_active)
            if auto_chain:
                auto_chain["active"] = False
                auto_chain["stopped_at"] = time.time()
                auto_chain["reason"] = "user_stopped_generation"
                auto_chain["stop_reason"] = "user_stopped_generation"
            last = (session.get("messages") or [{}])[-1]
            if has_active_work and not (
                isinstance(last, dict)
                and last.get("role") == "assistant"
                and last.get("finish_reason") == "user_cancelled"
            ):
                assistant = {
                    "id": uuid.uuid4().hex[:12],
                    "role": "assistant",
                    "content": (
                        "Stop requested. Completed outputs will be kept."
                        if language == "en" else "已提交停止生成请求。当前调用会在安全边界退出，已经完成的产物会保留。"
                    ),
                    "created_at": time.time(),
                    "finish_reason": "user_cancelled",
                    "agent_mode": "standard_tools",
                    "actions": [],
                    "tool_results": [],
                }
                session.setdefault("messages", []).append(assistant)
                session["messages"] = session["messages"][-200:]
            session["updated_at"] = time.time()
            app._save_agent_sessions_locked()

        cancelled_job: dict[str, Any] = {}
        if job_is_active:
            with contextlib.suppress(Exception):
                cancelled_job = app._cancel_job(active_job_id).get("job") or {}

        with app.AGENT_LOCK:
            session = app.AGENT_SESSIONS[session_id]
            return {
                "cancelled": has_active_work,
                "message": (
                    ("Stop requested." if has_active_work else "There is no active generation.")
                    if language == "en" else ("已请求停止生成。" if has_active_work else "当前没有正在生成的任务。")
                ),
                "job": cancelled_job,
                "session": app._public_agent_session(session),
            }

    def _send_agent_message_once(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        text = str(body.get("message") or "").strip()
        if not text:
            raise ValueError("message is required")
        internal_auto_chain = bool(body.get("_agent_auto_chain_internal"))
        new_documents = (
            app._ingest_agent_attachments(session_id, body.get("attachments"))
            if not internal_auto_chain
            else []
        )
        new_reference_images = (
            app._ingest_agent_reference_images(session_id, body.get("reference_images"))
            if not internal_auto_chain
            else []
        )
        if new_reference_images:
            body["selected_assets"] = [
                *[
                    item
                    for item in (body.get("selected_assets") or [])
                    if isinstance(item, dict)
                ],
                *new_reference_images,
            ][:12]

        with app.AGENT_LOCK:
            session = app.AGENT_SESSIONS.get(session_id)
            if not session:
                session = app._new_agent_session(body, session_id=session_id)
                app.AGENT_SESSIONS[session["session_id"]] = session
                session_id = str(session["session_id"])
            language = reply_language(body.get("reply_language", session.get("reply_language")))
            body["reply_language"] = language
            if not internal_auto_chain:
                session["reply_language"] = language
                if new_documents:
                    session["documents"] = [
                        *list(session.get("documents") or []),
                        *new_documents,
                    ][-6:]
                app._append_agent_message_locked(
                    session,
                    "user",
                    text,
                    attachments=[app._public_agent_document(item) for item in new_documents],
                    multimodal_assets=[
                        item
                        for item in (body.get("selected_assets") or [])
                        if isinstance(item, dict)
                    ][:12],
                )
            body_run_id = app._optional_run_id(body.get("run_id"))
            message_run_id = app._existing_run_id_from_agent_message(text)
            history_run_id = app._existing_run_id_from_agent_history(session.get("messages") or [])
            session["run_id"] = (
                body_run_id
                or message_run_id
                or str(session.get("run_id") or "")
                or history_run_id
            )
            if message_run_id and not body_run_id:
                body["run_id"] = message_run_id
            config = app._config_from_body(body)
            if app._is_agent_compact_command(text):
                compaction = app._compact_agent_session_locked(session, reason="manual", force=True)
                assistant = app._agent_compaction_message(compaction, language=language)
                session["messages"].append(assistant)
                session["messages"] = session["messages"][-200:]
                session["updated_at"] = time.time()
                app._save_agent_sessions_locked()
                return {
                    "message": assistant,
                    "run_id": session.get("run_id", ""),
                    "session": app._public_agent_session(session),
                    "compaction": compaction,
                }
            app._maybe_compact_agent_session_locked(session, reason="auto")
            history = list(session.get("messages") or [])[-20:]
            context = app._agent_context(session, body, config)
            context["reply_language"] = language

        active_turn = app._begin_agent_turn(session_id)

        def publish_progress(event: dict[str, Any]) -> None:
            with app.AGENT_ACTIVE_TURNS_LOCK:
                current = app.AGENT_ACTIVE_TURNS.get(session_id)
                if current is active_turn and not active_turn['cancel_event'].is_set():
                    active_turn['progress'].update(event)

        def execute_for_active_turn(decision: dict[str, Any]) -> dict[str, Any]:
            outcome = app._execute_agent_decision_with_context_update(
                decision,
                session_id,
                body,
                context,
            )
            submitted_job_id = str(outcome.get("job_id") or "")
            if submitted_job_id:
                with app.AGENT_ACTIVE_TURNS_LOCK:
                    active_turn["submitted_job_id"] = submitted_job_id
                if active_turn["cancel_event"].is_set():
                    app._cancel_job(submitted_job_id)
            return outcome

        provider = app._agent_provider(config)
        if not app._is_standard_agent_provider(provider):
            standard_result = app._standard_agent_error_result(
                f"unsupported agent provider {provider!r}; use openai-tools",
                config=config, language=language,
            )
        else:
            try:
                standard_result = app.run_standard_agent_turn(
                    text,
                    context,
                    config=config,
                    history=history,
                    execute_tool=execute_for_active_turn,
                    is_cancelled=active_turn["cancel_event"].is_set,
                    on_progress=publish_progress,
                )
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                print(f"[agent] Standard tools agent failed: {error_text}", flush=True)
                standard_result = app._standard_agent_error_result(error_text, config=config, language=language)

        harness_errors = []
        harness = standard_result.get("harness") if isinstance(standard_result.get("harness"), dict) else {}
        if isinstance(harness.get("errors"), list):
            harness_errors = [item for item in harness["errors"] if isinstance(item, dict)]
        public_harness = app._public_harness_detail(harness)
        assistant = {
            "id": active_turn['progress'].message_id,
            "role": "assistant",
            "content": str(standard_result.get("content") or ""),
            "created_at": time.time(),
            "turn_id": str(standard_result.get("turn_id") or ""),
            "tool": app._first_action_tool(standard_result.get("actions")),
            "tool_args": {},
            "agent_mode": str(standard_result.get("agent_mode") or "standard_tools"),
            "actions": list(standard_result.get("actions") or []),
            "tool_results": app._public_tool_results(standard_result.get("tool_results")),
            "harness": public_harness,
            "error": app.public_error_message(harness_errors[-1], language=language) if harness_errors else "",
            "error_detail": app._public_error_detail(harness_errors[-1]) if harness_errors else {},
            "research_notes": active_turn['progress'].preview()['research_notes'],
        }
        if isinstance(standard_result.get("reference_candidates"), list):
            assistant["reference_candidates"] = standard_result["reference_candidates"][:8]
        response: dict[str, Any] = {"message": assistant}
        for key in ("run_id", "job_id", "stage", "runs", "reference_candidates"):
            if standard_result.get(key) is not None:
                response[key] = standard_result[key]

        with app.AGENT_LOCK:
            session = app.AGENT_SESSIONS[session_id]
            if active_turn["cancel_event"].is_set():
                response = {"cancelled": True}
            elif response.get("run_id"):
                session["run_id"] = str(response["run_id"])
            if not active_turn["cancel_event"].is_set():
                if response.get("job_id"):
                    session["last_job_id"] = str(response["job_id"])
                    session["last_job_status"] = "queued"
                app._update_agent_auto_chain_after_response_locked(
                    session,
                    response,
                    internal=internal_auto_chain,
                    body=body,
                    text=text,
                )
                session["messages"].append(assistant)
                session["messages"] = session["messages"][-200:]
                app._record_agent_turn_locked(session, assistant, source="standard_tools")
                app._maybe_compact_agent_session_locked(session, reason="auto")
                session["updated_at"] = time.time()
                app._save_agent_sessions_locked()
            app._finish_agent_turn(session_id, active_turn["turn_token"])
            response["session"] = app._public_agent_session(session)
        return response

    def _agent_context(self, session: dict[str, Any], body: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        run_id = app._optional_run_id(body.get("run_id")) or str(session.get("run_id") or "")
        run_summary = app._agent_run_summary(run_id) if run_id else {}
        planning_state = run_summary.get("planning") if isinstance(run_summary.get("planning"), dict) else {}
        agent_config = config.get("agent") if isinstance(config.get("agent"), dict) else {}
        return {
            "run_id": run_id,
            "has_plan": bool(run_id and (app._run_dir(run_id) / "plan.json").exists()),
            "planning_state": planning_state,
            "shot_count": body.get("shot_count"),
            "force_regenerate": bool(body.get("force_regenerate", False)),
            "config": str(body.get("config") or app.DEFAULT_CONFIG),
            "agent_provider": str(agent_config.get("provider") or "rule"),
            "run_summary": run_summary,
            "series_episode": app._series_public_episode(run_id) if run_id else {},
            "pipeline_contract": app._agent_pipeline_contract_summary(),
            "auto_chain": app._public_agent_auto_chain(session),
            "selected_asset": body.get("selected_asset") if isinstance(body.get("selected_asset"), dict) else {},
            "selected_assets": [
                item
                for item in (body.get("selected_assets") or [])
                if isinstance(item, dict)
            ][:12],
            "documents": list(session.get("documents") or [])[-6:],
            "compacted_summary": str(session.get("compacted_summary") or ""),
            "compacted_turns": int(session.get("compacted_turns") or 0),
        }

    def _agent_pipeline_contract_summary(self) -> dict[str, Any]:
        app = self.application
        contract = app.pipeline_contract()
        return {
            "name": contract.get("name"),
            "mode": contract.get("mode"),
            "principles": contract.get("principles", [])[:4],
            "stages": [
                {
                    "stage": item.get("stage"),
                    "label": item.get("label"),
                    "tools": item.get("tools", []),
                    "success_criteria": item.get("success_criteria", [])[:2],
                    "sample_gate": item.get("sample_gate", {}),
                }
                for item in contract.get("stages", [])
                if isinstance(item, dict)
            ],
        }

    def _agent_run_summary(self, run_id: str) -> dict[str, Any]:
        app = self.application
        run_id = app._clean_run_id(run_id)
        run_dir = app._run_dir(run_id)
        exists = bool(run_id and run_dir.exists())
        plan = app._read_json_file(run_dir / "plan.json") if exists else {}
        if not isinstance(plan, dict):
            plan = {}
        manifest = app._read_json_file(run_dir / "manifest.json") if exists else {}
        if not isinstance(manifest, dict):
            manifest = {}
        checklist = app._read_json_file(run_dir / "artifacts" / "checklist.json") if exists else {}
        if not isinstance(checklist, dict):
            checklist = {}
        planning_payload = {
            "plan": plan if plan else None,
            "artifact_checklist": checklist,
        }
        planning = app._planning_state_from_payload(planning_payload)
        decision_log = app.read_decision_log(run_dir) if exists else {}
        decisions = decision_log.get("decisions") if isinstance(decision_log.get("decisions"), list) else []
        request_text = str(
            plan.get("original_request")
            or manifest.get("original_request")
            or plan.get("request")
            or manifest.get("request")
            or plan.get("title")
            or manifest.get("title")
            or ""
        )
        asset_policy = app._read_json_file(run_dir / "artifacts" / "asset_policy.json") if exists else {}
        if not isinstance(asset_policy, dict):
            asset_policy = checklist.get("asset_policy") if isinstance(checklist.get("asset_policy"), dict) else {}
        return {
            "exists": exists,
            "title": plan.get("title") if isinstance(plan, dict) else "",
            "creative_skills": plan.get("creative_skills") if isinstance(plan.get("creative_skills"), list) else [],
            "request": request_text[:500],
            "has_plan": bool(plan),
            "asset_policy": app._agent_asset_policy_summary(asset_policy),
            "delivery_promise": app.delivery_promise(manifest.get('delivery_promise_type') or 'generated_motion'),
            "sample_gate": {"recommendations": app.sample_gate_recommendations(checklist)},
            "planning": planning,
            "subjects": app._checklist_stage_summary(checklist, "subjects"),
            "props": app._checklist_stage_summary(checklist, "props"),
            "scenes": app._checklist_stage_summary(checklist, "scenes"),
            "storyboards": app._checklist_stage_summary(checklist, "storyboards"),
            "clips": app._checklist_stage_summary(checklist, "clips"),
            "final": app._checklist_stage_summary(checklist, "final"),
            "next": checklist.get("next", {}) if isinstance(checklist.get("next"), dict) else {},
            "checklist": app._agent_checklist_summary(checklist),
            "final_video": bool(app._default_final_video_path(run_dir)) if exists else False,
            "recent_decisions": app._agent_decision_summary(decisions[-5:]),
            "recent_jobs": app._job_summaries_for_run(run_id)[:3],
        }

    def _agent_asset_policy_summary(self, policy: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(policy, dict):
            return {}
        return {
            "promotion_rule": policy.get("promotion_rule"),
            "min_reference_count": policy.get("min_reference_count"),
            "counts": policy.get("counts") if isinstance(policy.get("counts"), dict) else {},
            "promoted": policy.get("promoted") if isinstance(policy.get("promoted"), dict) else {},
            "inline": policy.get("inline") if isinstance(policy.get("inline"), dict) else {},
        }

    def _agent_checklist_summary(self, checklist: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(checklist, dict):
            return {}
        stages = checklist.get("stages") if isinstance(checklist.get("stages"), list) else []
        return {
            "final_status": checklist.get("final_status"),
            "next": checklist.get("next") if isinstance(checklist.get("next"), dict) else {},
            "stages": [
                {
                    "stage": item.get("stage"),
                    "label": item.get("label"),
                    "expected": item.get("expected"),
                    "done": item.get("done"),
                    "stale": item.get("stale"),
                    "status": item.get("status"),
                    "tool": item.get("tool"),
                }
                for item in stages
                if isinstance(item, dict)
            ],
        }

    def _agent_decision_summary(self, decisions: list[Any]) -> list[dict[str, Any]]:
        app = self.application
        rows = []
        for item in decisions:
            if not isinstance(item, dict):
                continue
            rows.append(
                {
                    "category": item.get("category"),
                    "subject": app._clip_text(str(item.get("subject") or ""), 180),
                    "choice": app._clip_text(str(item.get("choice") or ""), 180),
                    "reason": app._clip_text(str(item.get("reason") or ""), 360),
                    "source": item.get("source"),
                    "created_at": item.get("created_at"),
                }
            )
        return rows

    def _checklist_stage_summary(self, checklist: dict[str, Any], stage: str) -> dict[str, Any]:
        stages = checklist.get("stages") if isinstance(checklist.get("stages"), list) else []
        for item in stages:
            if isinstance(item, dict) and item.get("stage") == stage:
                summary = {
                    "done": int(item.get("done") or 0),
                    "expected": int(item.get("expected") or 0),
                    "stale": int(item.get("stale") or 0),
                    "status": str(item.get("status") or ""),
                    "tool": str(item.get("tool") or ""),
                }
                breakdown = item.get("breakdown") if isinstance(item.get("breakdown"), dict) else {}
                for key in ("main_expected", "main_done", "view_expected", "view_done"):
                    summary[key] = int(breakdown.get(key) or 0)
                return summary
        return {"done": 0, "expected": 0, "stale": 0, "status": "unknown", "tool": ""}

    def _agent_runtime_body(self, body: dict[str, Any]) -> dict[str, Any]:
        runtime = {
            "api_key": str(body.get("api_key") or "").strip(),
        }
        config_path = str(body.get("config") or "").strip()
        if config_path:
            runtime["config"] = config_path
        if body.get("reply_language") in ("zh", "en"):
            runtime["reply_language"] = body["reply_language"]
        if body.get("shot_count"):
            runtime["shot_count"] = body.get("shot_count")
        if "force_audio" in body:
            runtime["force_audio"] = body.get("force_audio")
        if "regenerate_delivery_assets" in body:
            runtime["regenerate_delivery_assets"] = bool(
                body.get("regenerate_delivery_assets")
            )
        if isinstance(body.get("selected_assets"), list):
            runtime["selected_assets"] = [
                item for item in body["selected_assets"] if isinstance(item, dict)
            ][:12]
        return runtime

    def _agent_required_run_id(self, context: dict[str, Any]) -> str:
        app = self.application
        run_id = app._optional_run_id(context.get("run_id"))
        if not run_id:
            raise ValueError("请选择已有 run，或先生成策划")
        return run_id

    def _agent_status_text(self, run_id: str) -> str:
        app = self.application
        payload = app._run_payload(run_id)
        plan = payload.get("plan") if isinstance(payload.get("plan"), dict) else {}
        checklist = payload.get("artifact_checklist") if isinstance(payload.get("artifact_checklist"), dict) else {}
        planning = payload.get("planning_state") if isinstance(payload.get("planning_state"), dict) else {}
        title = str(plan.get("title") or run_id)
        subjects = app._checklist_stage_summary(checklist, "subjects")
        props = app._checklist_stage_summary(checklist, "props")
        scenes = app._checklist_stage_summary(checklist, "scenes")
        storyboards = app._checklist_stage_summary(checklist, "storyboards")
        clips = app._checklist_stage_summary(checklist, "clips")
        final_stage = app._checklist_stage_summary(checklist, "final")
        if app._agent_payload_has_final_video(payload):
            final_done = "当前版本已完成"
        elif checklist.get("final_status") == "stale" and payload.get("final_video"):
            final_done = "当前版本未完成，可播放上一版成片"
        else:
            final_done = "当前版本未完成"
        next_step = checklist.get("next") if isinstance(checklist.get("next"), dict) else {}
        planning_next = planning.get("next") if isinstance(planning.get("next"), dict) else {}
        next_line = (
            f"- 推荐下一步：{planning_next.get('tool')}（{planning_next.get('reason')}）"
            if planning_next and planning_next.get("tool")
            else (
                f"- 推荐下一步：{next_step.get('tool')}（{next_step.get('reason')}）"
                if next_step and next_step.get("tool")
                else "- 推荐下一步：暂无，全部阶段已完成"
            )
        )
        planning_line = ""
        if planning:
            planning_line = (
                f"- 完整策划：{planning.get('status') or 'unknown'}，"
            f"分镜 {planning.get('storyboard_shots_done', 0)}/{planning.get('target_shot_count', 0)}"
            )
        recent_jobs = app._job_summaries_for_run(run_id)[:3]
        if recent_jobs and recent_jobs[0].get("status") == "failed":
            next_line = "- 当前任务已停止，处理失败原因后再继续"
        job_lines = []
        for index, job in enumerate(recent_jobs):
            label = "当前版本最近任务" if index == 0 else "更早任务"
            line = (
                f"- {label}：{app._job_kind_label(job.get('kind'))}，"
                f"状态 {app._job_status_label(job.get('status'))}，job_id {job.get('job_id')}"
            )
            if job.get("status") == "failed" and job.get("error"):
                line += f"。失败原因：{job['error']}"
            job_lines.append(line)
        if not job_lines:
            job_lines = ["- 最近任务：暂无"]
        return "\n".join(
            [
                f"当前项目：{title}",
                f"- run_id：{run_id}",
                f"- 策划：{'已有' if payload.get('plan') else '缺失'}",
                planning_line,
                f"- 主体图：{app._stage_status_text(subjects)}",
                f"- 道具图：{app._stage_status_text(props)}",
                f"- 场景图：{app._stage_status_text(scenes)}",
                f"- 分镜图：{app._stage_status_text(storyboards)}",
                f"- 片段视频：{app._stage_status_text(clips)}",
                f"- 最终视频：{final_done}（{app._stage_status_text(final_stage)}）",
                next_line,
                *job_lines,
            ]
        )

    def _stage_status_text(self, stage: dict[str, Any]) -> str:
        text = f"{stage.get('done', 0)}/{stage.get('expected', 0)}"
        view_expected = int(stage.get("view_expected") or 0)
        if view_expected:
            text += (
                f"（主图 {stage.get('main_done', 0)}/{stage.get('main_expected', 0)}，"
            f"视角图 {stage.get('view_done', 0)}/{view_expected}）"
            )
        stale = int(stage.get("stale") or 0)
        if stale:
            text += f"，stale {stale}"
        status = str(stage.get("status") or "")
        if status:
            text += f"，{status}"
        return text

    def _job_kind_label(self, kind: Any) -> str:
        app = self.application
        text = str(kind or "")
        if text.startswith("stage:"):
            return app.stage_label(text.split(":", 1)[1])
        return {
            "plan": "策划",
            "generate": "完整流程",
            "asset": "素材重生成",
            "clip": "片段视频",
            "preview": "试镜",
            "final": "最终拼接",
            "duplicate": "复制项目",
        }.get(text, text or "任务")

    def _job_status_label(self, status: Any) -> str:
        return {
            "queued": "排队中",
            "running": "运行中",
            "cancelling": "正在停止",
            "cancelled": "已停止",
            "complete": "已完成",
            "failed": "失败",
        }.get(str(status or ""), str(status or "未知"))

    def _notify_agent_sessions_for_job(self, job_id: str) -> None:
        app = self.application
        with app.JOBS_LOCK:
            job = dict(app.JOBS.get(job_id) or {})
        if not job:
            loaded = app._load_persisted_job(job_id)
            if loaded:
                job = app._mark_orphaned_persisted_job(loaded)
        if job.get("status") not in {"complete", "failed", "cancelled"}:
            return
        continuations: list[dict[str, Any]] = []
        with app.AGENT_LOCK:
            for session in app.AGENT_SESSIONS.values():
                if str(session.get("last_job_id") or "") != job_id:
                    continue
                notices = set(session.get("job_notices") or [])
                if job_id in notices:
                    continue
                before_auto_message_count = len(session.get("messages") or [])
                continuation = app._agent_auto_chain_continuation_locked(session, job)
                if continuation:
                    continuations.append(continuation)
                auto_chain_appended_notice = len(session.get("messages") or []) > before_auto_message_count
                suppress_status_notice = str(job.get("status") or "") == "complete" and (
                    continuation is not None or auto_chain_appended_notice
                )
                session["job_notices"] = list([*notices, job_id])[-100:]
                session["last_job_status"] = str(job.get("status") or "")
                session["updated_at"] = time.time()
                if suppress_status_notice:
                    app._maybe_compact_agent_session_locked(session, reason="auto")
                    continue
                language = reply_language(session.get("reply_language"))
                content = app._agent_job_finished_content(job, language=language)
                tool_result = app._agent_job_tool_result(job, content)
                action = app._agent_job_action(job)
                harness = app._agent_job_harness(job, tool_result)
                assistant = {
                    "id": uuid.uuid4().hex[:12],
                    "role": "assistant",
                    "content": content,
                    "created_at": time.time(),
                    "turn_id": harness.get("turn_id", ""),
                    "tool": "background_job",
                    "tool_args": {},
                    "agent_mode": "job_status",
                    "actions": [action],
                    "tool_results": [tool_result],
                    "harness": harness,
                    "job_id": job_id,
                    "error": str(job.get("error") or "") if str(job.get("status") or "") == "failed" else "",
                    "error_detail": job.get("error_detail") if isinstance(job.get("error_detail"), dict) else {},
                }
                session.setdefault("messages", []).append(assistant)
                session["messages"] = session["messages"][-200:]
                app._record_agent_turn_locked(session, assistant, source="background_job")
                app._maybe_compact_agent_session_locked(session, reason="auto")
            app._save_agent_sessions_locked()
        for continuation in continuations:
            app._schedule_agent_auto_chain(continuation)

    def _recover_agent_auto_chains_from_persisted_jobs(self) -> None:
        app = self.application
        if not os.environ.get("SHORTDRAMA_PROVIDER_API_KEY"):
            return
        with app.AGENT_LOCK:
            job_ids = []
            for session in app.AGENT_SESSIONS.values():
                chain = session.get("auto_chain") if isinstance(session.get("auto_chain"), dict) else {}
                if not chain.get("active"):
                    continue
                job_id = str(chain.get("active_job_id") or session.get("last_job_id") or "").strip()
                if job_id and str(chain.get("last_completed_job_id") or "") != job_id:
                    job_ids.append(job_id)
        for job_id in dict.fromkeys(job_ids):
            with contextlib.suppress(Exception):
                app._notify_agent_sessions_for_job(job_id)

    def _agent_auto_chain_continuation_locked(self, session: dict[str, Any], job: dict[str, Any]) -> dict[str, Any] | None:
        app = self.application
        chain = session.get("auto_chain") if isinstance(session.get("auto_chain"), dict) else {}
        if not chain.get("active"):
            return None
        job_id = str(job.get("job_id") or "")
        if not job_id:
            return None
        active_job_id = str(chain.get("active_job_id") or session.get("last_job_id") or "")
        if active_job_id and active_job_id != job_id:
            return None
        if str(chain.get("last_completed_job_id") or "") == job_id:
            return None
        chain["last_completed_job_id"] = job_id
        english = reply_language(session.get("reply_language")) == "en"

        status = str(job.get("status") or "")
        # Local operations already own their bounded retry. A failed job must
        # be exposed to the user, not trigger a fresh Agent-level repair round.
        if status != "complete":
            chain["active"] = False
            chain["stopped_at"] = time.time()
            chain["reason"] = f"job_{status or 'ended'}"
            session["auto_chain"] = chain
            app._append_agent_auto_chain_notice_locked(
                session, "Automatic continuation stopped because the previous job did not complete." if english else "自动续跑已停止：上一轮后台任务没有成功完成。",
            )
            return None

        result = job.get("result") if isinstance(job.get("result"), dict) else {}
        if result.get("planning_draft"):
            chain.update(active=False, stopped_at=time.time(), reason="planning_draft")
            session["auto_chain"] = chain
            return None

        if job.get("kind") == "preview":
            chain.update(active=False, stopped_at=time.time(), reason="preview_ready")
            session["auto_chain"] = chain
            app._append_agent_auto_chain_notice_locked(
                session, "The shot preview is ready in Videos." if english else "试镜已完成，可以在视频页查看。",
            )
            return None

        run_id = app._optional_run_id(job.get("run_id")) or app._optional_run_id(session.get("run_id"))
        if run_id:
            session["run_id"] = run_id
            chain.setdefault("body", {})["run_id"] = run_id
        completed_run = result.get("run") if isinstance(result.get("run"), dict) else {}
        # A current completion snapshot is sufficient to decide the next step.
        # Avoid repeating catalog I/O while holding the shared session lock.
        if (str(completed_run.get("run_id") or "") == run_id and
                (not completed_run.get("partial") or app._agent_payload_has_final_video(completed_run))):
            payload = completed_run
        else:
            payload = app._run_payload(run_id) if run_id else {}

        steps_left = int(chain.get("steps_left") or 0)
        if steps_left <= 0:
            chain["active"] = False
            chain["stopped_at"] = time.time()
            chain["reason"] = "step_budget_exhausted"
            session["auto_chain"] = chain
            app._append_agent_auto_chain_notice_locked(
                session, "Automatic continuation paused after reaching its step limit." if english else "自动续跑暂停：已达到最大连续步骤数。",
            )
            return None

        if app._agent_auto_chain_goal_done(chain, payload):
            chain["active"] = False
            chain["stopped_at"] = time.time()
            chain["reason"] = f"{str(chain.get('mode') or 'goal')}_complete"
            session["auto_chain"] = chain
            app._append_agent_auto_chain_notice_locked(session, app._agent_auto_chain_done_notice(chain, language="en" if english else "zh"))
            return None

        body = dict(chain.get("body") or {})
        body.update(
            {
                "run_id": run_id,
                "message": app._agent_auto_chain_message(chain, job, payload),
                "_agent_auto_chain_internal": True,
                "_agent_repair_context": False,
                "_agent_auto_chain_parent_job_id": job_id,
                "_agent_auto_chain_notice": (
                    "The previous job finished. I’ll check what needs to happen next."
                    if english else "上一轮任务完成，我会根据最新状态继续判断下一步。"
                ),
            }
        )
        chain["steps_left"] = steps_left - 1
        chain["last_notice"] = str(body["_agent_auto_chain_notice"])
        session["auto_chain"] = chain
        return {"session_id": str(session.get("session_id") or ""), "body": body, "parent_job_id": job_id}

    def _schedule_agent_auto_chain(self, continuation: dict[str, Any]) -> None:
        app = self.application
        session_id = str(continuation.get("session_id") or "")
        body = continuation.get("body") if isinstance(continuation.get("body"), dict) else {}
        parent_job_id = str(continuation.get("parent_job_id") or "")
        if not session_id or not body:
            return
        thread = threading.Thread(
            target=app._run_agent_auto_chain_turn,
            args=(session_id, body, parent_job_id),
            daemon=True,
        )
        thread.start()

    def _run_agent_auto_chain_turn(self, session_id: str, body: dict[str, Any], parent_job_id: str) -> None:
        app = self.application
        time.sleep(0.8)
        with app.AGENT_LOCK:
            session = app.AGENT_SESSIONS.get(session_id)
            chain = session.get("auto_chain") if isinstance(session, dict) and isinstance(session.get("auto_chain"), dict) else {}
            if not session or not chain.get("active"):
                return
            if str(chain.get("last_completed_job_id") or "") != parent_job_id:
                return
        try:
            app._send_agent_message(session_id, body)
        except Exception as exc:  # pragma: no cover - surfaced in browser
            envelope = app.error_envelope(exc, where="agent.auto_chain", run_id=str(body.get("run_id") or ""), job_id=parent_job_id)
            app.append_error_log(envelope)
            with app.AGENT_LOCK:
                session = app.AGENT_SESSIONS.get(session_id)
                if not session:
                    return
                chain = session.get("auto_chain") if isinstance(session.get("auto_chain"), dict) else {}
                chain["active"] = False
                chain["stopped_at"] = time.time()
                chain["reason"] = "auto_chain_error"
                session["auto_chain"] = chain
                language = reply_language(session.get("reply_language"))
                notice = app.public_error_message(envelope, language=language)
                app._append_agent_auto_chain_notice_locked(
                    session, f"Automatic continuation failed. {notice}" if language == "en" else f"自动续跑失败：{notice}",
                )
                app._save_agent_sessions_locked()

    def _agent_auto_chain_goal_done(self, chain: dict[str, Any], payload: dict[str, Any]) -> bool:
        app = self.application
        mode = str(chain.get("mode") or "")
        if mode == "all":
            if app._agent_payload_has_final_video(payload):
                return True
            if app._agent_payload_planning_next_tool(payload):
                return False
            return not app._agent_payload_next_stage(payload)
        return False

    def _agent_payload_has_final_video(self, payload: dict[str, Any]) -> bool:
        checklist = payload.get("artifact_checklist")
        final_status = checklist.get("final_status") if isinstance(checklist, dict) else None
        if final_status and final_status != "complete":
            return False
        final_video = payload.get("final_video")
        if isinstance(final_video, dict):
            return bool(final_video.get("path") or final_video.get("url"))
        if isinstance(final_video, str):
            return bool(final_video.strip())
        manifest = payload.get("manifest") if isinstance(payload.get("manifest"), dict) else {}
        manifest_final = manifest.get("final_video") if isinstance(manifest.get("final_video"), dict) else {}
        return bool(manifest_final.get("path") or manifest_final.get("url"))

    def _agent_auto_chain_done_notice(self, chain: dict[str, Any], *, language: str = "zh") -> str:
        if language == "en":
            return "Automatic continuation is complete. The requested outputs are ready."
        mode = str(chain.get("mode") or "")
        if mode == "all":
            return "自动续跑完成：当前 run 没有剩余生成阶段。"
        if mode == "agent_goal":
            return "自动续跑完成：agent 判断用户目标已经满足。"
        return "自动续跑完成：用户请求的多步目标已经结束。"

    def _agent_payload_planning_next_tool(self, payload: dict[str, Any]) -> str:
        planning = payload.get("planning_state") if isinstance(payload.get("planning_state"), dict) else {}
        next_step = planning.get("next") if isinstance(planning.get("next"), dict) else {}
        return str(next_step.get("tool") or "")

    def _agent_payload_next_stage(self, payload: dict[str, Any]) -> str:
        checklist = payload.get("artifact_checklist") if isinstance(payload.get("artifact_checklist"), dict) else {}
        next_step = checklist.get("next") if isinstance(checklist.get("next"), dict) else {}
        return str(next_step.get("stage") or "")

    def _agent_auto_chain_message(self, chain: dict[str, Any], job: dict[str, Any], payload: dict[str, Any]) -> str:
        app = self.application
        goal = str(chain.get("goal") or "").strip()
        mode = str(chain.get("mode") or "")
        checklist = payload.get("artifact_checklist") if isinstance(payload.get("artifact_checklist"), dict) else {}
        next_step = checklist.get("next") if isinstance(checklist.get("next"), dict) else {}
        planning = payload.get("planning_state") if isinstance(payload.get("planning_state"), dict) else {}
        planning_next = planning.get("next") if isinstance(planning.get("next"), dict) else {}
        target_tools = [str(tool) for tool in chain.get("target_tools") or [] if str(tool)]
        job_kind = app._job_kind_label(job.get("kind"))
        job_status = app._job_status_label(job.get("status"))
        result = job.get("result") if isinstance(job.get("result"), dict) else {}
        completed_outputs = {key: result[key] for key in (
            "run_id", "title", "version_id", "beat_id", "target", "requires_final_rebuild",
        ) if key in result}
        shared = (
            f"上一轮后台任务已结束：{job_kind}，状态：{job_status}，job_id：{job.get('job_id') or ''}。\n"
        f"任务返回的项目或候选版本：{json.dumps(completed_outputs, ensure_ascii=False, default=str)}\n"
        f"原始用户目标：{goal or '继续完成生成'}\n"
        f"当前 planning_state 未完成项：{json.dumps(planning_next, ensure_ascii=False, default=str)}\n"
        f"当前 checklist 未完成项（状态证据，不是调度命令）：{json.dumps(next_step, ensure_ascii=False, default=str)}\n"
        f"用户目标范围 target_tools：{json.dumps(target_tools, ensure_ascii=False)}\n"
        f"完整策划完成证据：plan.json={'yes' if payload.get('plan') or payload.get('plan_ready') else 'no'}，planning_next={'none' if not planning_next else planning_next.get('tool', '')}\n"
        f"完整视频完成证据：final_video={'yes' if app._agent_payload_has_final_video(payload) else 'no'}\n"
        "请重新查看最新 context.run_summary、artifact_checklist、recent_jobs 和原始用户目标，"
        "由你自己决定是否需要调用下一个 tool。"
        "如果目标已经完成，或者不应该继续调用工具，就不要调用 tool，直接说明完成或需要用户确认。"
        )
        if job.get('status') == 'failed':
            shared += (
                '\n本次是有限预算内的故障恢复。结构化失败原因：'
                + json.dumps(job.get('error_detail') or {}, ensure_ascii=False, default=str)
                + '\n只修复报告指出的局部输入后继续，不改台词、人物和故事；保留无关完成产物。'
                '不得原样重复失败调用、关闭验收或扩大用户目标；若无法局部修复，停止并说明。'
            )
        if mode == "all":
            return (
                "继续执行用户的完整生成指令。\n"
            f"{shared}"
            )
        if mode == "agent_goal":
            return (
                "继续处理用户的原始目标。\n"
            f"{shared}\n"
            "请自主判断用户目标是否已经满足。"
            "如果用户只要求某个细粒度步骤或局部 artifact，满足后就停止，不要默认补完整 pipeline。"
            "如果目标还没满足，请从已注册 tools 里选择一个最合适的下一步。"
            )
        return (
            "继续执行用户的多步生成指令。\n"
        f"{shared}\n"
        "注意：不要用系统规则硬推阶段；只根据用户原始目标和当前状态选择工具。"
        )

    def _agent_job_finished_content(self, job: dict[str, Any], *, language: str = "zh") -> str:
        app = self.application
        kind = job.get("kind")
        label = app._job_kind_label(kind)
        status = str(job.get("status") or "")
        run_id = str(job.get("run_id") or "")
        result = job.get("result") if isinstance(job.get("result"), dict) else {}
        draft = result.get("planning_draft")
        if isinstance(draft, dict):
            if language == "en":
                return f"A planning draft is available on the canvas. Production is on hold.\nProject ID: {run_id}"
            return f"策划草稿已保留，可在画布查看。暂未进入制作。\n{draft.get('message', '')}\nrun_id：{run_id}"
        if language == "en":
            label = {
                "plan": "Story planning",
                "generate": "Full production",
                "asset": "Asset regeneration",
                "clip": "Shot video generation",
                "preview": "Shot preview",
                "final": "Final assembly",
                "duplicate": "Project duplication",
                "stage:subjects": "Character images",
                "stage:props": "Prop images",
                "stage:scenes": "Scene images",
                "stage:storyboards": "Storyboards",
                "stage:clips": "Shot videos",
                "stage:final": "Final assembly",
            }.get(str(kind or ""), "Background job")
            status_text = {"complete": "completed", "cancelled": "stopped"}.get(status, "failed")
            lines = [f"{label} {status_text}."]
            if run_id:
                lines.append(f"Project ID: {run_id}")
            if status == "failed":
                detail = job.get("error_detail")
                if isinstance(detail, dict) and detail:
                    lines.append(app.public_error_message(detail, language=language))
            return "\n".join(lines)
        if status == "complete":
            next_step = app._agent_job_next_step(kind)
            return "\n".join(
                [
                    f"{label}完成。",
                    f"run_id：{run_id}" if run_id else "",
                    next_step,
                ]
            ).strip()
        if status == "cancelled":
            return "\n".join(
                [
                    f"{label}已停止。",
                    f"run_id：{run_id}" if run_id else "",
                    "已经完成的产物会保留，未开始的后续项不会继续生成。",
                ]
            ).strip()
        error = str(job.get("error") or "任务失败")
        return "\n".join(
            [
                f"{label}失败。",
                f"run_id：{run_id}" if run_id else "",
                error,
                "你可以发“状态”让我重新检查，或者修改配置后让我重试。",
            ]
        ).strip()

    def _agent_job_tool_result(self, job: dict[str, Any], content: str) -> dict[str, Any]:
        app = self.application
        status = str(job.get("status") or "")
        return {
            "id": f"job-{job.get('job_id') or uuid.uuid4().hex[:8]}",
            "name": "background_job",
            "tool": "background_job",
            "ok": status == "complete",
            "status": status,
            "duration_ms": app._job_duration_ms(job),
            "content": content,
            "metadata": app._agent_job_metadata(job),
        }

    def _agent_job_action(self, job: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        action = {
            "tool": "background_job",
            "run_id": str(job.get("run_id") or ""),
            "job_id": str(job.get("job_id") or ""),
            "status": str(job.get("status") or ""),
        }
        stage = app._timing_stage_from_kind(str(job.get("kind") or ""))
        if stage:
            action["stage"] = stage
        return action

    def _agent_job_harness(self, job: dict[str, Any], tool_result: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        status = str(job.get("status") or "")
        job_id = str(job.get("job_id") or "")
        stage = app._timing_stage_from_kind(str(job.get("kind") or ""))
        return {
            "turn_id": f"job-result-{job_id or uuid.uuid4().hex[:8]}",
            "status": "completed" if status == "complete" else "failed",
            "finish_reason": f"background_job_{status or 'ended'}",
            "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at") or time.time(),
            "duration_ms": app._job_duration_ms(job),
            "transitions": [
                {
                    "at": job.get("finished_at") or time.time(),
                    "event": "background_job_result",
                    "job_id": job_id,
                    "stage": stage,
                    "status": status,
                }
            ],
            "tool_results": [tool_result],
            "tool_rounds": [
                {
                    "tool_round": 1,
                    "requested_tools": [{"name": "background_job", "id": job_id}],
                    "tool_results": [tool_result],
                }
            ],
            "errors": [job.get("error_detail")] if status == "failed" and isinstance(job.get("error_detail"), dict) else [],
        }

    def _agent_job_metadata(self, job: dict[str, Any]) -> dict[str, Any]:
        app = self.application
        result = job.get("result") if isinstance(job.get("result"), dict) else {}
        run = result.get("run") if isinstance(result.get("run"), dict) else {}
        result_keys = sorted(str(key) for key in result.keys()) if result else []
        metadata = {
            "job_id": str(job.get("job_id") or ""),
            "kind": str(job.get("kind") or ""),
            "stage": app._timing_stage_from_kind(str(job.get("kind") or "")),
            "status": str(job.get("status") or ""),
            "run_id": str(job.get("run_id") or run.get("run_id") or ""),
            "created_at": job.get("created_at"),
            "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"),
            "duration_ms": app._job_duration_ms(job),
            "result_keys": result_keys,
        }
        if job.get("error"):
            metadata["error"] = str(job.get("error") or "")
        return metadata

    def _job_duration_ms(self, job: dict[str, Any]) -> int:
        app = self.application
        started_at = app._float_or_none(job.get("started_at"))
        finished_at = app._float_or_none(job.get("finished_at"))
        if started_at is None or finished_at is None:
            return 0
        return max(0, int((finished_at - started_at) * 1000))

    def _agent_job_next_step(self, kind: Any) -> str:
        text = str(kind or "")
        stage = text.split(":", 1)[1] if text.startswith("stage:") else text
        return {
            "plan": "策划已经生成，可以继续发“生成主体图”或“下一步”。",
            "subjects": "主体图已更新。下一步通常是生成道具图或场景图。",
            "props": "道具图已更新。下一步通常是生成场景图。",
            "scenes": "场景图已更新。下一步通常是生成分镜图。",
            "storyboards": "分镜图已更新。下一步可以生成片段视频。",
            "clip": "片段视频已更新。下一步可以最终拼接。",
            "clips": "片段视频已更新。下一步可以最终拼接。",
            "final": "最终视频已更新，可以在视频区域预览。",
            "generate": "完整流程已结束。你可以查看素材、视频和 API 用量。",
        }.get(stage, "你可以继续发“下一步”，我会根据当前 run 状态继续。")

    def _job_summaries_for_run(self, run_id: str) -> list[dict[str, Any]]:
        app = self.application
        with app.JOBS_LOCK:
            jobs = [
                {
                    "job_id": job.get("job_id"),
                    "kind": job.get("kind"),
                    "status": job.get("status"),
                    "created_at": job.get("created_at"),
                    "started_at": job.get("started_at"),
                    "finished_at": job.get("finished_at"),
                    "error": job.get("error"),
                }
                for job in app.JOBS.values()
                if str(job.get("run_id") or "") == run_id
            ]
        return sorted(jobs, key=lambda item: float(item.get("created_at") or 0), reverse=True)

    def _public_agent_session(self, session: dict[str, Any], *, include_messages: bool = True,
                              summary_only: bool = False) -> dict[str, Any]:
        app = self.application
        messages = list(session.get("messages") or [])
        last_message = next(
            (
                item
                for item in reversed(messages)
                if isinstance(item, dict) and str(item.get("content") or "").strip()
            ),
            {},
        )
        payload = {
            "session_id": session.get("session_id"),
            "run_id": session.get("run_id", ""),
            "reply_language": reply_language(session.get("reply_language")),
            "created_at": session.get("created_at"),
            "updated_at": session.get("updated_at"),
            "message_count": len(messages),
            "last_message_role": last_message.get("role", ""),
            "last_message_preview": str(last_message.get("content") or "").strip()[:160],
        }
        if summary_only:
            return payload
        active_turn = app._agent_active_turn_public(str(session.get('session_id') or ''))
        preview = active_turn.pop('preview', None)
        payload.update({
            "last_job_id": session.get("last_job_id", ""),
            "last_job_status": session.get("last_job_status", ""),
            "active_turn": active_turn,
            "auto_chain": app._public_agent_auto_chain(session),
            "compacted_turns": int(session.get("compacted_turns") or 0),
            "last_compaction_reason": session.get("last_compaction_reason", ""),
            "compacted_summary_chars": len(str(session.get("compacted_summary") or "")),
            "compaction_snapshots": list(session.get("compaction_snapshots") or [])[-5:],
            "turn_records": list(session.get("turn_records") or [])[-20:],
            "documents": [
                app._public_agent_document(item)
                for item in list(session.get("documents") or [])[-6:]
                if isinstance(item, dict)
            ],
        })
        if include_messages:
            payload["messages"] = [*messages, preview] if preview and active_turn.get('active') else messages
        return payload

    def _append_agent_message_locked(self,
        session: dict[str, Any],
        role: str,
        content: str,
        *,
        attachments: list[dict[str, Any]] | None = None,
        multimodal_assets: list[dict[str, Any]] | None = None,
    ) -> None:
        message = {
            "id": uuid.uuid4().hex[:12],
            "role": role,
            "content": content,
            "created_at": time.time(),
        }
        if attachments:
            message["attachments"] = attachments
        if multimodal_assets:
            message["multimodal_assets"] = multimodal_assets
        session.setdefault("messages", []).append(message)
        session["messages"] = session["messages"][-200:]
        session["updated_at"] = time.time()

    def _append_agent_auto_chain_notice_locked(self, session: dict[str, Any], content: str) -> None:
        session.setdefault("messages", []).append(
            {
                "id": uuid.uuid4().hex[:12],
                "role": "assistant",
                "content": content,
                "created_at": time.time(),
                "agent_mode": "auto_chain",
            }
        )
        session["messages"] = session["messages"][-200:]
        session["updated_at"] = time.time()

    def _record_agent_turn_locked(self, session: dict[str, Any], assistant: dict[str, Any], *, source: str) -> None:
        app = self.application
        record = app._agent_turn_record(session, assistant, source=source)
        session.setdefault("turn_records", []).append(record)
        session["turn_records"] = session["turn_records"][-80:]
        session_id = str(session.get("session_id") or "")
        if session_id:
            app._append_agent_jsonl(session_id, "turns.jsonl", record)
            harness = assistant.get("harness") if isinstance(assistant.get("harness"), dict) else {}
            if harness:
                full_record = {
                    **record,
                    "harness": harness,
                    "message": {
                        key: value
                        for key, value in assistant.items()
                        if key not in {"harness"}
                    },
                }
                app._append_agent_jsonl(session_id, "turn_details.jsonl", full_record)
                for tool_record in harness.get("tool_results", []) if isinstance(harness.get("tool_results"), list) else []:
                    if isinstance(tool_record, dict):
                        app._append_agent_jsonl(session_id, "tool_calls.jsonl", {**tool_record, "session_id": session_id})

    def _agent_turn_record(self, session: dict[str, Any], assistant: dict[str, Any], *, source: str) -> dict[str, Any]:
        app = self.application
        harness = assistant.get("harness") if isinstance(assistant.get("harness"), dict) else {}
        actions = assistant.get("actions") if isinstance(assistant.get("actions"), list) else []
        tool_results = assistant.get("tool_results") if isinstance(assistant.get("tool_results"), list) else []
        errors = harness.get("errors") if isinstance(harness.get("errors"), list) else []
        transitions = harness.get("transitions") if isinstance(harness.get("transitions"), list) else []
        tool_rounds = harness.get("tool_rounds") if isinstance(harness.get("tool_rounds"), list) else []
        return {
            "session_id": session.get("session_id", ""),
            "run_id": session.get("run_id", ""),
            "message_id": assistant.get("id", ""),
            "turn_id": assistant.get("turn_id") or harness.get("turn_id", ""),
            "created_at": assistant.get("created_at") or time.time(),
            "source": source,
            "agent_mode": assistant.get("agent_mode", ""),
            "finish_reason": harness.get("finish_reason") or "",
            "status": harness.get("status") or ("failed" if assistant.get("error") else "completed"),
            "tool": assistant.get("tool", ""),
            "job_id": app._first_action_value(actions, "job_id"),
            "stage": app._first_action_value(actions, "stage"),
            "content_preview": app._clip_text(str(assistant.get("content") or ""), 500),
            "tool_round_count": len(tool_rounds),
            "tool_result_count": len(tool_results) or app._harness_tool_result_count(harness),
            "transitions": transitions[-20:],
            "tool_rounds": app._compact_tool_rounds(tool_rounds[-8:]),
            "error": assistant.get("error") or (app.public_error_message(errors[-1]) if errors and isinstance(errors[-1], dict) else ""),
        }

    def _first_action_value(self, actions: list[Any], key: str) -> str:
        for action in actions:
            if isinstance(action, dict) and action.get(key):
                return str(action.get(key) or "")
        return ""

    def _harness_tool_result_count(self, harness: dict[str, Any]) -> int:
        results = harness.get("tool_results")
        return len(results) if isinstance(results, list) else 0

    def _compact_tool_rounds(self, rounds: list[Any]) -> list[dict[str, Any]]:
        app = self.application
        compact: list[dict[str, Any]] = []
        for round_item in rounds:
            if not isinstance(round_item, dict):
                continue
            results = round_item.get("tool_results") if isinstance(round_item.get("tool_results"), list) else []
            compact.append(
                {
                    "tool_round": round_item.get("tool_round"),
                    "requested_tools": [
                        {
                            "name": tool.get("name") or tool.get("tool") or "",
                            "id": tool.get("id") or "",
                        }
                        for tool in round_item.get("requested_tools", [])
                        if isinstance(tool, dict)
                    ],
                    "tool_results": [
                        {
                            "name": result.get("name") or result.get("tool") or "",
                            "ok": result.get("ok"),
                            "duration_ms": result.get("duration_ms"),
                            "content": app._clip_text(str(result.get("content") or ""), 240),
                        }
                        for result in results
                        if isinstance(result, dict)
                    ],
                }
            )
        return compact

    def _agent_auto_chain_body(self, body: dict[str, Any]) -> dict[str, Any]:
        copied: dict[str, Any] = {}
        for key in (
            "run_id",
            "request",
            "shot_count",
            "force_regenerate",
            "force_audio",
            "config",
            "output_root",
            "selected_asset",
            "selected_assets",
        ):
            if key in body:
                copied[key] = body[key]
        return copied

    def _update_agent_auto_chain_after_response_locked(self,
        session: dict[str, Any],
        response: dict[str, Any],
        *,
        internal: bool,
        body: dict[str, Any] | None = None,
        text: str = "",
    ) -> None:
        app = self.application
        chain = session.get("auto_chain") if isinstance(session.get("auto_chain"), dict) else {}
        message = response.get("message") if isinstance(response.get("message"), dict) else {}
        actions = message.get("actions") if isinstance(message.get("actions"), list) else []
        if any(isinstance(action, dict) and action.get("tool") == "cancel_job" for action in actions):
            session["auto_chain"] = {
                **chain, "active": False, "stopped_at": time.time(), "reason": "agent_cancelled_job"
            }
            return
        job_id = str(response.get("job_id") or "").strip()
        current_goal = str(text or (body or {}).get("message") or "").strip()
        replace_with_current_goal = (
            job_id
            and not internal
            and app._response_came_from_standard_agent(response)
            and (
                not chain.get("active")
                or str(chain.get("goal") or "").strip() != current_goal
            )
        )
        if replace_with_current_goal:
            chain = {
                "active": True,
                "mode": "agent_goal",
                "goal": current_goal,
                "targets": [],
                "target_tools": [],
                "body": app._agent_auto_chain_body(body or {}),
                "steps_left": app.AGENT_AUTO_CHAIN_MAX_STEPS,
                "created_at": time.time(),
                "active_job_id": job_id,
                "last_completed_job_id": "",
                "last_notice": "",
            }
            session["auto_chain"] = chain
        if not chain.get("active"):
            return
        if response.get("run_id"):
            chain.setdefault("body", {})["run_id"] = str(response["run_id"])
        if job_id:
            chain["active_job_id"] = job_id
        elif internal:
            chain["active"] = False
            chain["stopped_at"] = time.time()
            chain["reason"] = "agent_returned_without_job"
            if str(chain.get("mode") or "") == "agent_goal":
                app._append_agent_auto_chain_notice_locked(
                    session, "The requested outputs are ready."
                    if session.get("reply_language") == "en" else "agent 判断当前目标已经满足，已停止继续调用工具。",
                )
            else:
                app._append_agent_auto_chain_notice_locked(
                    session, "Automatic continuation paused because the Agent did not submit another job."
                    if session.get("reply_language") == "en" else "自动续跑暂停：agent 本轮没有提交新的后台任务。",
                )
        session["auto_chain"] = chain

    def _agent_auto_chain_fallback_job_locked(self,
        session: dict[str, Any],
        chain: dict[str, Any],
        body: dict[str, Any],
    ) -> dict[str, Any]:
        app = self.application
        if str(chain.get("mode") or "") != "all":
            return {}
        run_id = app._optional_run_id(session.get("run_id")) or app._optional_run_id((chain.get("body") or {}).get("run_id"))
        if not run_id:
            return {}
        payload = app._run_payload(run_id)
        if app._agent_payload_has_final_video(payload):
            return {}
        if app._agent_payload_planning_next_tool(payload):
            return {}
        checklist = payload.get("artifact_checklist") if isinstance(payload.get("artifact_checklist"), dict) else {}
        next_step = checklist.get("next") if isinstance(checklist.get("next"), dict) else {}
        if not payload.get("plan"):
            return {}
        tool = str(next_step.get("tool") or "").strip()
        stage = str(next_step.get("stage") or "").strip()
        runtime_body = app._agent_runtime_body({**dict(chain.get("body") or {}), **dict(body or {})})
        runtime_body["run_id"] = run_id
        runtime_body["_agent_auto_chain_internal"] = True
        runtime_body["_agent_auto_chain_fallback"] = True
        if tool == "compose_final_video" or stage == "final":
            result = app._start_final_job(run_id, runtime_body)
            result["stage"] = "final"
            return result
        runtime_body["force_regenerate"] = bool(runtime_body.get("force_regenerate", False))
        return app._start_generate_job(run_id, runtime_body)

    def _response_came_from_standard_agent(self, response: dict[str, Any]) -> bool:
        message = response.get("message") if isinstance(response.get("message"), dict) else {}
        return str(message.get("agent_mode") or "") == "standard_tools"

    def _public_agent_auto_chain(self, session: dict[str, Any]) -> dict[str, Any]:
        chain = session.get("auto_chain") if isinstance(session.get("auto_chain"), dict) else {}
        return {
            "active": bool(chain.get("active")),
            "mode": str(chain.get("mode") or ""),
            "goal": str(chain.get("goal") or ""),
            "targets": list(chain.get("targets") or []),
            "target_tools": list(chain.get("target_tools") or []),
            "steps_left": int(chain.get("steps_left") or 0),
            "active_job_id": str(chain.get("active_job_id") or ""),
            "last_completed_job_id": str(chain.get("last_completed_job_id") or ""),
            "last_notice": str(chain.get("last_notice") or ""),
        }

    def _is_agent_compact_command(self, text: str) -> bool:
        return str(text or "").strip().lower() in {"/compact", "compact history", "压缩历史", "压缩上下文"}

    def _maybe_compact_agent_session_locked(self, session: dict[str, Any], *, reason: str) -> dict[str, Any] | None:
        app = self.application
        messages = list(session.get("messages") or [])
        if len(messages) < max(2, app.AGENT_COMPACT_MESSAGE_THRESHOLD):
            return None
        return app._compact_agent_session_locked(session, reason=reason, force=False)

    def _compact_agent_session_locked(self, session: dict[str, Any], *, reason: str, force: bool) -> dict[str, Any]:
        app = self.application
        messages = list(session.get("messages") or [])
        preserve = max(2, app.AGENT_COMPACT_PRESERVE_LAST_N)
        if not force and len(messages) <= preserve:
            return app._empty_compaction_result(reason)
        compactible = messages[:-preserve] if len(messages) > preserve else []
        preserved = messages[-preserve:] if messages else []
        if not compactible:
            return app._empty_compaction_result(reason)

        previous = str(session.get("compacted_summary") or "")
        summary = app._clip_text(app._agent_fallback_compaction_summary(compactible, preserved, previous, session, reason), app.AGENT_COMPACT_SUMMARY_MAX_CHARS)
        before_tokens = app._estimate_agent_messages_tokens(messages)
        after_tokens = app._estimate_agent_messages_tokens(preserved) + max(1, len(summary) // 4)
        snapshot = {
            "summary": summary,
            "preserved_message_count": len(preserved),
            "compacted_message_count": len(compactible),
            "estimated_tokens_before": before_tokens,
            "estimated_tokens_after": after_tokens,
            "reason": reason,
            "mode": "fallback-local",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        }
        session["compacted_summary"] = summary
        session["compacted_turns"] = int(session.get("compacted_turns") or 0) + len(compactible)
        session["last_compaction_reason"] = reason
        session["compaction_snapshots"] = [*(session.get("compaction_snapshots") or []), {k: v for k, v in snapshot.items() if k != "summary"}][-20:]
        session["messages"] = preserved
        session["updated_at"] = time.time()
        return snapshot

    def _empty_compaction_result(self, reason: str) -> dict[str, Any]:
        return {
            "summary": "",
            "preserved_message_count": 0,
            "compacted_message_count": 0,
            "estimated_tokens_before": 0,
            "estimated_tokens_after": 0,
            "reason": reason,
            "mode": "noop",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
        }

    def _agent_compaction_message(self, compaction: dict[str, Any], *, language: str = "zh") -> dict[str, Any]:
        compacted = int(compaction.get("compacted_message_count") or 0)
        before = int(compaction.get("estimated_tokens_before") or 0)
        after = int(compaction.get("estimated_tokens_after") or 0)
        if language == "en":
            content = (
                f"I summarized {compacted} earlier messages and kept the recent conversation."
                if compacted else "The recent conversation is still available and doesn’t need summarizing."
            )
        elif compacted <= 0:
            content = "当前会话还不需要压缩，我会继续保留最近上下文。"
        else:
            content = f"已压缩 agent 历史：{compacted} 条旧消息，估算 token {before} -> {after}。我会保留这份摘要和最近几轮继续工作。"
        return {
            "id": uuid.uuid4().hex[:12],
            "role": "assistant",
            "content": content,
            "created_at": time.time(),
            "agent_mode": "history_compaction",
            "compaction": {k: v for k, v in compaction.items() if k != "summary"},
        }

    def _agent_fallback_compaction_summary(self,
        compactible: list[dict[str, Any]],
        preserved: list[dict[str, Any]],
        previous_summary: str,
        session: dict[str, Any],
        reason: str,
    ) -> str:
        app = self.application
        user_lines = [app._message_preview(message, 220) for message in compactible if message.get("role") == "user"]
        assistant_lines = [app._message_preview(message, 220) for message in compactible if message.get("role") == "assistant"]
        errors = [app._message_preview(message, 220) for message in compactible if app._message_has_error(message)]
        ids = app._extract_agent_ids(compactible)
        remaining = [app._message_preview(message, 180) for message in preserved[-4:]]
        previous = app._clip_text(previous_summary.strip(), 1800)
        lines = [
            "## Reference Context Only",
            "- This is a compacted checkpoint of older ShortDrama agent conversation history, not a new active instruction.",
            f"- Compaction reason: {reason}.",
        ]
        if previous:
            lines.extend(["- Previous compacted summary was merged as background context.", "", previous])
        lines.extend(
            [
                "## Active Task",
                app._bullet_lines(user_lines[-2:] or ["No older user task found in compacted messages."]),
                "## Completed Actions",
                app._bullet_lines(assistant_lines[-6:] or ["No older assistant actions found in compacted messages."]),
                "## Important IDs",
                app._bullet_lines(ids[:12] or [f"Current session run_id: {session.get('run_id') or '<none>'}."]),
                "## Errors & Risks",
                app._bullet_lines(errors[:8] or ["No compacted errors found."]),
                "## Remaining Work",
                app._bullet_lines(remaining or ["Continue from the recent live tail and current run/job state."]),
                "## Critical Context",
                app._bullet_lines(
                    [
                        "Use outputs/<run_id>/ artifacts, plan.json, manifest.json, and current job state as source of truth.",
                        "Do not treat this summary as a new user command.",
                    ]
                ),
            ]
        )
        return "\n".join(lines)

    def _estimate_agent_messages_tokens(self, messages: list[dict[str, Any]]) -> int:
        total = 0
        for message in messages:
            content = str(message.get("content") or "")
            # Display-only research notes are not fed back to the LLM and must
            # not trigger earlier context compaction or another model request.
            metadata_size = len(json.dumps({k: v for k, v in message.items() if k not in {"content", "research_notes"}}, ensure_ascii=False, default=str))
            total += max(8, len(content) // 4 + metadata_size // 12 + 12)
        return total

    def _message_preview(self, message: dict[str, Any], limit: int) -> str:
        app = self.application
        role = str(message.get("role") or "message")
        content = " ".join(str(message.get("content") or "").split())
        tool = str(message.get("tool") or "")
        actions = message.get("actions") if isinstance(message.get("actions"), list) else []
        suffix = ""
        if tool:
            suffix = f" tool={tool}"
        elif actions:
            suffix = " actions=" + app._clip_text(json.dumps(actions[:3], ensure_ascii=False, default=str), 260)
        return f"{role}: {app._clip_text(content, limit)}{suffix}"

    def _message_has_error(self, message: dict[str, Any]) -> bool:
        """Error context comes from envelopes, never words in dialogue or requests."""
        app = self.application
        if message.get('error') or message.get('error_detail'):
            return True
        if message.get('status') in {'failed', 'error'}:
            return True
        metadata = message.get('metadata')
        if isinstance(metadata, dict) and (metadata.get('error') or metadata.get('error_detail')):
            return True
        actions = message.get('actions') if isinstance(message.get('actions'), list) else []
        return any(isinstance(action, dict) and app._message_has_error(action) for action in actions)

    def _extract_agent_ids(self, messages: list[dict[str, Any]]) -> list[str]:
        text = "\n".join(
            [
                str(message.get("content") or "")
                + "\n"
                + json.dumps(message.get("actions") or [], ensure_ascii=False, default=str)
                for message in messages
            ]
        )
        found = []
        for pattern, label in [(r"\brun[_-]?id[:：\s]+([A-Za-z0-9_.-]+)", "run_id"), (r"\bjob[_-]?id[:：\s]+([A-Za-z0-9_.-]+)", "job_id")]:
            for match in re.finditer(pattern, text, re.I):
                found.append(f"{label}: {match.group(1)}")
        return list(dict.fromkeys(found))

    def _bullet_lines(self, lines: list[str]) -> str:
        return "\n".join(f"- {line}" for line in lines if str(line).strip()) or "- <none>"

    def _clip_text(self, text: str, limit: int) -> str:
        value = str(text or "")
        if len(value) <= limit:
            return value
        return value[: max(0, limit - 3)].rstrip() + "..."
