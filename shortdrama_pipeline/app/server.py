"""Application entry point and shared runtime for the web UI and CLI.

HTTP handling lives in ``http_handler``; application operations live in
``services``. This module assembles those services with one shared context for
sessions, jobs, cancellation, resource locks, and production callbacks.
"""
from __future__ import annotations

import argparse

from shortdrama_pipeline.app.services.dispatch import JobDispatchService
from shortdrama_pipeline.app.services.planning import AppPlanningService
from shortdrama_pipeline.app.services.intro import IntroService
from shortdrama_pipeline.app.services.generation import GenerationService
from shortdrama_pipeline.app.services.image_attempts import ImageAttemptService
from shortdrama_pipeline.app.services.assets import ReferenceAssetService
from shortdrama_pipeline.app.services.storyboards import StoryboardService
from shortdrama_pipeline.app.services.clips import ClipService
from shortdrama_pipeline.app.services.reference_inputs import ReferenceInputService
from shortdrama_pipeline.app.services.finalization import FinalizationService
from shortdrama_pipeline.app.services.configuration import AppConfigurationService
from shortdrama_pipeline.app.services.media_catalog import MediaCatalogService
from shortdrama_pipeline.app.services.voice_casting import VoiceCastingService
from shortdrama_pipeline.app.services.series import SeriesService

from shortdrama_pipeline.app.http_handler import ShortDramaRequestHandler
from shortdrama_pipeline.app.services.sessions import AgentSessionService
from shortdrama_pipeline.app.services.agent_actions import AgentActionService
from shortdrama_pipeline.app.services.projects import ProjectService
from shortdrama_pipeline.app.services.reports import ReportService
from shortdrama_pipeline.app.services.jobs import JobService
import base64
import contextlib
import filecmp
import glob
import hashlib
import html
import json
import math
import mimetypes
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ThreadPoolExecutor,
    TimeoutError as FutureTimeoutError,
    as_completed,
    wait,
)
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlencode, urlparse

from shortdrama_pipeline.app.config_catalog import (
    DEFAULT_CONFIG,
    config_options,
    list_configs,
)
from shortdrama_pipeline.app.http_utils import (
    CLIENT_DISCONNECT_ERRORS,
    cookie_value as _cookie_value,
    file_content_type as _file_content_type,
    is_client_disconnect as _is_client_disconnect,
    parse_http_byte_range as _parse_http_byte_range,
    request_base_url as _request_base_url,
)
from shortdrama_pipeline.app.http_server import BoundedThreadingHTTPServer
from shortdrama_pipeline.app.runtime_config import (
    bind_run_config,
    public_config_path,
    resolve_config_path,
    runtime_config_payload,
)
from shortdrama_pipeline.agent.tools import available_tools, stage_label
from shortdrama_pipeline.agent.web_reader import (
    read_github_repository,
    read_public_url,
)
from shortdrama_pipeline.agent.workspace import (
    WorkspaceAccess,
    bounded_int as _bounded_int,
    bounded_text as _bounded_text,
    redact_secret_text as _redact_secret_text,
)
from shortdrama_pipeline.production.asset_policy import should_promote_asset, subject_reference_metadata
from shortdrama_pipeline.media.clip_visual_qa import (
    analyze_camera_continuity,
    analyze_clip_visuals,
    stabilize_unintended_dialogue_zoom,
)
from shortdrama_pipeline.core.external_references import (
    materialize_plan_external_references,
    read_external_references,
    reference_paths as external_reference_paths,
)
from shortdrama_pipeline.core.contracts import (
    append_decision_log,
    delivery_promise,
    pipeline_contract,
    read_decision_log,
    sample_gate_recommendations,
    tool_contracts,
)
from shortdrama_pipeline.agent.errors import append_error_log, error_envelope, public_error_message
from shortdrama_pipeline.agent.tools import asset_kind_for_tool, stage_for_tool
from shortdrama_pipeline.production.harness import (
    append_evaluation,
    evaluate_image_asset,
    evaluate_image_semantics,
    evaluation_summary,
    image_evaluation_enabled,
    image_repair_instruction,
    image_retry_limit,
    opening_state_is_invalid,
    parallel_workers,
)
from shortdrama_pipeline.core.io_utils import ensure_dir, make_run_id, read_json, write_json, write_text
from shortdrama_pipeline.core.io_utils import safe_asset_filename as _safe_filename
from shortdrama_pipeline.core.json_patch import apply_json_patch
from shortdrama_pipeline.core.environment import load_local_api_env
from shortdrama_pipeline.media.intro import (
    build_intro_assets,
    build_intro_audio,
    intro_audio_enabled,
    intro_enabled,
    intro_keyframe_prefetch_specs,
    intro_required_storyboard_ids,
    intro_transition_spec,
    prefetch_intro_keyframe,
    regenerate_intro_beat_keyframe,
    regenerate_intro_beat_video,
)
from shortdrama_pipeline.core.models import StoryPlan, is_nonverbal_insert_shot, dialogue_chinese_caption
from shortdrama_pipeline.providers.elevenlabs import _voice_design_description
from shortdrama_pipeline.planning.spatial_input_repair import StoryboardInputConflict, input_conflict_reported
from shortdrama_pipeline.planning.review import write_plan_review
from shortdrama_pipeline.media.dialogue_qa import (
    align_dialogue_cues_to_transcript,
    analyze_audio_dynamics,
    evaluate_dialogue_transcript,
    exact_expected_dialogue_span,
    is_transient_dialogue_qa_error,
    minimum_lra_for_dialogue_cues,
    resolve_native_output_cues,
    transcribe_dialogue_clip,
)
from shortdrama_pipeline.core.documents import SUPPORTED_DOCUMENT_EXTENSIONS, extract_document_text
from shortdrama_pipeline.planning.context import planner_options_from_config
from shortdrama_pipeline.production.pipeline import ShortDramaPipeline
from shortdrama_pipeline.production.media_utils import (
    _tts_voice_for_config,
    _media_duration_status,
    minimum_native_output_duration,
    build_final_transition_specs,
)
from shortdrama_pipeline.production.narration_support import (
    _apply_full_video_sync_durations,
    _full_video_voiceover_enabled,
    _narrated_montage_enabled,
    _prepare_full_voiceover_intro_duration,
    dialogue_tts_metadata,
)
from shortdrama_pipeline.production.dialogue import (
    _i2v_dialogue_audio_modes,
    _i2v_external_offscreen_dialogue_enabled,
    _external_offscreen_dialogue_override_config,
    _i2v_dialogue_reference_mode,
    _dialogue_qa_candidate_rank,
    _should_retry_severely_flat_dialogue,
    _i2v_audio_reference_specs,
    _character_voice_reference_tts_metadata,
    _synthesize_character_voice_reference,
    _speech_audio_enabled,
    _localized_dialogue_text,
    _dialogue_voice_description,
    _dialogue_qa_soft_failure_only,
    _dialogue_qa_fail_on_exhausted_retries,
    _dialogue_qa_retry_limit,
    _i2v_dialogue_qa_retry_prompt,
)
from shortdrama_pipeline.production.image_repair import (
    _image_fail_on_exhausted_retries,
    _image_retry_limit_for_stage,
    _is_image_safety_rejection,
    _is_illicit_image_safety_rejection,
    _safety_safe_image_retry_prompt,
    _repair_prompt_for_next_attempt,
    _storyboard_retry_inputs,
)
from shortdrama_pipeline.production.references import (
    _asset_reference_records_with_views,
    _asset_reference_views,
    _asset_view_path,
    _external_reference_manifest,
    _select_i2v_reference_records,
    _bind_speaker_identity_references,
    _requires_dedicated_speaker_identity_references,
    _speaking_subject_bindings,
)
from shortdrama_pipeline.production.asset_policy import (
    subject_supports_turnaround_views as _subject_supports_turnaround_views,
)
from shortdrama_pipeline.planning.prompts import (
    annotate_storyboard_reference_requirements,
    append_i2v_reference_binding,
    build_i2v_prompt,
    build_native_dialogue_cues,
    resolve_i2v_shot_duration,
    append_reference_image_binding,
    build_prop_prompt,
    build_prop_view_prompt,
    build_scene_prompt,
    build_shot_subtitle,
    build_storyboard_generation_contract,
    build_montage_beat_prompt,
    build_storyboard_prompt,
    build_subject_prompt,
    build_subject_view_prompt,
    storyboard_context_reference_ids,
    storyboard_required_reference_ids,
    video_reference_subject_ids,
)
from shortdrama_pipeline.production.configuration import load_config
from shortdrama_pipeline.providers.local import (
    _probe_duration,
    burn_subtitle_cues,
    replace_video_audio_with_dialogue,
)
from shortdrama_pipeline.core.run_artifacts import read_run_artifacts, run_artifacts_need_sync, sync_run_artifacts
from shortdrama_pipeline.production.reference_selector import (
    select_storyboard_references,
    storyboard_requires_previous_reference,
)
from shortdrama_pipeline.inference.refiner_contract import (
    ltx_refiner_enabled,
    preserve_clean_stage1_master,
    run_ltx_refiner,
)
from shortdrama_pipeline.media.tts_utils import narration_tts_metadata
from shortdrama_pipeline.core.usage import append_run_usage_calls, usage_calls_from_asset_results
from shortdrama_pipeline.agent.standard import run_standard_agent_turn


ROOT = Path.cwd().resolve()
WORKSPACE = WorkspaceAccess(ROOT)
FINAL_SPOOL_ROOT = Path(
    os.environ.get("SHORTDRAMA_FINAL_SPOOL_ROOT") or "/tmp/shortdrama_final_spool"
).expanduser().resolve()
RECOVERY_SPOOL_ROOT = Path(
    os.environ.get("SHORTDRAMA_RECOVERY_SPOOL_ROOT") or "/tmp/shortdrama_recoverable"
).expanduser().resolve()
load_local_api_env(ROOT)
WEB_DIR = Path(__file__).resolve().parents[1] / "web"
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.RLock()
PROJECT_COPY_LOCK = threading.RLock()
RUN_LOCK_STALE_SECONDS = int(os.environ.get("SHORTDRAMA_RUN_LOCK_STALE_SECONDS", "1200"))
RUN_LOCK_POLL_SECONDS = float(os.environ.get("SHORTDRAMA_RUN_LOCK_POLL_SECONDS", "2"))
RUN_LOCKS: dict[str, "_RunExecutionLock"] = {}
RUN_LOCKS_LOCK = threading.RLock()
CHARACTER_VOICE_MAP_LOCK = threading.RLock()
CHARACTER_VOICE_RESERVATION_LOCKS: dict[tuple[str, str], threading.Lock] = {}
CLIP_MEDIA_CACHE_LOCK = threading.RLock()
IMAGE_ATTEMPT_LOCK = threading.RLock()
RUN_TIMING_LOCK = threading.RLock()
AGENT_SESSIONS: dict[str, dict[str, Any]] = {}
AGENT_LOCK = threading.RLock()
AGENT_COMPACT_MESSAGE_THRESHOLD = int(os.environ.get("SHORTDRAMA_AGENT_COMPACT_MESSAGE_THRESHOLD", "28"))
AGENT_COMPACT_PRESERVE_LAST_N = int(os.environ.get("SHORTDRAMA_AGENT_COMPACT_PRESERVE_LAST_N", "10"))
AGENT_COMPACT_SUMMARY_MAX_CHARS = int(os.environ.get("SHORTDRAMA_AGENT_COMPACT_SUMMARY_MAX_CHARS", "6000"))
AGENT_AUTO_CHAIN_MAX_STEPS = int(os.environ.get("SHORTDRAMA_AGENT_AUTO_CHAIN_MAX_STEPS", "80"))
AGENT_STATE_DIR = ROOT / ".shortdrama_agent_state"
AGENT_SESSIONS_PATH = AGENT_STATE_DIR / "sessions.json"
MAIN_THREAD_ID = 0
MAIN_THREAD_CALLS: "queue.Queue[_MainThreadCall]" = queue.Queue()
ACCESS_TOKEN = ""
HTTP_MAX_WORKERS = max(1, int(os.environ.get("SHORTDRAMA_HTTP_MAX_WORKERS", "8")))
HTTP_REQUEST_QUEUE_SIZE = max(1, int(os.environ.get("SHORTDRAMA_HTTP_REQUEST_QUEUE_SIZE", "128")))
AGENT_REQUEST_CACHE_LIMIT = max(16, int(os.environ.get("SHORTDRAMA_AGENT_REQUEST_CACHE_LIMIT", "256")))
AGENT_REQUEST_WAIT_SECONDS = max(30, int(os.environ.get("SHORTDRAMA_AGENT_REQUEST_WAIT_SECONDS", "1200")))
AGENT_REQUESTS: dict[tuple[str, str], dict[str, Any]] = {}
AGENT_REQUESTS_LOCK = threading.RLock()
AGENT_ACTIVE_TURNS: dict[str, dict[str, Any]] = {}
AGENT_ACTIVE_TURNS_LOCK = threading.RLock()
RUN_LIST_FAST_THRESHOLD = max(
    16,
    int(os.environ.get("SHORTDRAMA_RUN_LIST_FAST_THRESHOLD", "200")),
)


class JobCancelled(RuntimeError):
    pass


class JobTimeout(RuntimeError):
    pass


class _RunExecutionLock:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.owner_job_id = ""
        self.owner_thread_id = 0
        self.acquired_at = 0.0
        self.last_seen_at = 0.0

    def owner_snapshot(self) -> dict[str, Any]:
        return {
            "owner_job_id": self.owner_job_id,
            "owner_thread_id": self.owner_thread_id,
            "acquired_at": self.acquired_at,
            "last_seen_at": self.last_seen_at,
        }


def main() -> None:
    global ACCESS_TOKEN, MAIN_THREAD_ID
    parser = argparse.ArgumentParser(description="Run the ShortDrama local web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--token",
        default=os.environ.get("SHORTDRAMA_UI_TOKEN", ""),
        help="Optional access token required by query, cookie, or X-ShortDrama-Token.",
    )
    args = parser.parse_args()
    ACCESS_TOKEN = str(args.token or "").strip()
    with AGENT_LOCK:
        _load_agent_sessions_locked()
    _recover_agent_auto_chains_from_persisted_jobs()

    MAIN_THREAD_ID = threading.get_ident()
    server = BoundedThreadingHTTPServer(
        (args.host, args.port),
        ShortDramaHandler,
        max_workers=HTTP_MAX_WORKERS,
        queue_size=HTTP_REQUEST_QUEUE_SIZE,
    )
    print(f"ShortDrama UI: http://{args.host}:{args.port}", flush=True)
    if ACCESS_TOKEN:
        print("Access token protection: enabled", flush=True)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        _main_thread_dispatch_loop()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


class _MainThreadCall:
    def __init__(self, fn) -> None:
        self.fn = fn
        self.event = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None


def _main_thread_dispatch_loop() -> None:
    while True:
        call = MAIN_THREAD_CALLS.get()
        try:
            call.result = call.fn()
        except BaseException as exc:
            call.error = exc
        finally:
            call.event.set()


def _run_on_main_thread(fn):
    if not MAIN_THREAD_ID or threading.get_ident() == MAIN_THREAD_ID:
        return fn()
    call = _MainThreadCall(fn)
    MAIN_THREAD_CALLS.put(call)
    call.event.wait()
    if call.error:
        raise call.error
    return call.result


class ShortDramaHandler(ShortDramaRequestHandler):
    application = sys.modules[__name__]


def _list_configs() -> list[str]:
    return list_configs(ROOT)


def _config_options() -> list[dict[str, str]]:
    return config_options(ROOT, load_config)


AGENT_REFERENCE_PURPOSES = {"auto", "subject", "scene", "style", "prop", "shot"}
AGENT_REFERENCE_IMAGE_MIMES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}


_workspace_path = WORKSPACE.resolve
_workspace_glob_pattern = WORKSPACE.validate_glob_pattern
_is_inside_workspace = WORKSPACE.contains
_workspace_rel = WORKSPACE.relative
_read_text_file = WORKSPACE.read_text
_search_workspace_text = WORKSPACE.search_text


def _require_production_ready(run_dir: Path) -> None:
    """Keep draft canvas nodes editable while preventing premature media generation."""
    from shortdrama_pipeline.core.series import episode_metadata
    if episode_metadata(run_dir).get("binding_status") == "pending":
        raise RuntimeError("本集的剧集素材匹配尚未完成；请先完成策划，不能使用未绑定的人物或音色生成视频")
    lifecycle_path = run_dir / "artifacts" / "planning_lifecycle.json"
    if not lifecycle_path.exists():
        return
    lifecycle = read_json(lifecycle_path)
    if not isinstance(lifecycle, dict) or lifecycle.get("ready_for_production", True) is not False:
        return
    message = str(lifecycle.get("message") or "策划节点仍在补齐生产信息").strip()
    raise RuntimeError(f"{message}；完成后再启动素材或视频生成")


_H3_PROMPT_PREFETCH_SIDECAR_SUFFIXES = (
    ".gpt-context-ir.request.json",
    ".gpt-context-ir.response.json",
    ".gpt-context-ir.prompt.txt",
    ".gpt-context-ir.cache.json",
    ".pre-context-ir.prompt.txt",
    ".prompt-compiler.json",
    ".prompt.txt",
)


class _JobWriter:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self._buffer = ""

    def write(self, text: str) -> int:
        if not text:
            return 0
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._append(line)
        return len(text)

    def flush(self) -> None:
        if self._buffer:
            self._append(self._buffer)
            self._buffer = ""

    def _append(self, line: str) -> None:
        with JOBS_LOCK:
            job = JOBS.get(self.job_id)
            if not job:
                return
            job.setdefault("log", []).append(line)
            if len(job["log"]) > 1000:
                job["log"] = job["log"][-1000:]
        # Plain stdout is diagnostic detail, not authoritative progress.  A
        # synchronous Lustre rewrite for every streamed chunk or log line can
        # stall the provider reader for several seconds and has previously
        # added tens of seconds to a 20-shot planning job.  Keep live logs in
        # memory; structured events still persist milestones, and every
        # terminal path persists the final snapshot containing the full log.
        try:
            sys.__stdout__.write(f"[job {self.job_id}] {line}\n")
            sys.__stdout__.flush()
        except Exception:
            pass


def _extension(value: Any, fallback: str) -> str:
    ext = str(value or fallback).strip() or fallback
    return ext if ext.startswith(".") else f".{ext}"


# Bind one application context so all services share the same sessions,
# jobs, locks, configuration, and callbacks used by frontend and CLI.
_sessions_service = AgentSessionService(sys.modules[__name__])
_load_agent_sessions_locked = _sessions_service._load_agent_sessions_locked
_save_agent_sessions_locked = _sessions_service._save_agent_sessions_locked
_normalize_agent_session = _sessions_service._normalize_agent_session
_agent_session_for_persistence = _sessions_service._agent_session_for_persistence
_sanitize_agent_auto_chain = _sessions_service._sanitize_agent_auto_chain
_append_agent_jsonl = _sessions_service._append_agent_jsonl
_list_agent_sessions = _sessions_service._list_agent_sessions
_create_agent_session = _sessions_service._create_agent_session
_resolve_agent_session = _sessions_service._resolve_agent_session
_new_agent_session = _sessions_service._new_agent_session
_ingest_agent_attachments = _sessions_service._ingest_agent_attachments
_reference_purpose = _sessions_service._reference_purpose
_ingest_agent_reference_images = _sessions_service._ingest_agent_reference_images
_public_agent_document = _sessions_service._public_agent_document
_clean_agent_session_id = _sessions_service._clean_agent_session_id
_agent_planning_request = _sessions_service._agent_planning_request
_agent_original_request = _sessions_service._agent_original_request
_append_agent_documents_to_request = _sessions_service._append_agent_documents_to_request
_append_agent_references_to_request = _sessions_service._append_agent_references_to_request
_random_story_request = _sessions_service._random_story_request
_agent_session_payload = _sessions_service._agent_session_payload
_set_agent_reply_language = _sessions_service._set_agent_reply_language
_send_agent_message = _sessions_service._send_agent_message
_begin_agent_turn = _sessions_service._begin_agent_turn
_finish_agent_turn = _sessions_service._finish_agent_turn
_agent_active_turn_public = _sessions_service._agent_active_turn_public
_cancel_agent_turn = _sessions_service._cancel_agent_turn
_send_agent_message_once = _sessions_service._send_agent_message_once
_agent_context = _sessions_service._agent_context
_agent_pipeline_contract_summary = _sessions_service._agent_pipeline_contract_summary
_agent_run_summary = _sessions_service._agent_run_summary
_agent_asset_policy_summary = _sessions_service._agent_asset_policy_summary
_agent_checklist_summary = _sessions_service._agent_checklist_summary
_agent_decision_summary = _sessions_service._agent_decision_summary
_checklist_stage_summary = _sessions_service._checklist_stage_summary
_agent_runtime_body = _sessions_service._agent_runtime_body
_agent_required_run_id = _sessions_service._agent_required_run_id
_agent_status_text = _sessions_service._agent_status_text
_stage_status_text = _sessions_service._stage_status_text
_job_kind_label = _sessions_service._job_kind_label
_job_status_label = _sessions_service._job_status_label
_notify_agent_sessions_for_job = _sessions_service._notify_agent_sessions_for_job
_recover_agent_auto_chains_from_persisted_jobs = _sessions_service._recover_agent_auto_chains_from_persisted_jobs
_agent_auto_chain_continuation_locked = _sessions_service._agent_auto_chain_continuation_locked
_schedule_agent_auto_chain = _sessions_service._schedule_agent_auto_chain
_run_agent_auto_chain_turn = _sessions_service._run_agent_auto_chain_turn
_agent_auto_chain_goal_done = _sessions_service._agent_auto_chain_goal_done
_agent_payload_has_final_video = _sessions_service._agent_payload_has_final_video
_agent_auto_chain_done_notice = _sessions_service._agent_auto_chain_done_notice
_agent_payload_planning_next_tool = _sessions_service._agent_payload_planning_next_tool
_agent_payload_next_stage = _sessions_service._agent_payload_next_stage
_agent_auto_chain_message = _sessions_service._agent_auto_chain_message
_agent_job_finished_content = _sessions_service._agent_job_finished_content
_agent_job_tool_result = _sessions_service._agent_job_tool_result
_agent_job_action = _sessions_service._agent_job_action
_agent_job_harness = _sessions_service._agent_job_harness
_agent_job_metadata = _sessions_service._agent_job_metadata
_job_duration_ms = _sessions_service._job_duration_ms
_agent_job_next_step = _sessions_service._agent_job_next_step
_job_summaries_for_run = _sessions_service._job_summaries_for_run
_public_agent_session = _sessions_service._public_agent_session
_append_agent_message_locked = _sessions_service._append_agent_message_locked
_append_agent_auto_chain_notice_locked = _sessions_service._append_agent_auto_chain_notice_locked
_record_agent_turn_locked = _sessions_service._record_agent_turn_locked
_agent_turn_record = _sessions_service._agent_turn_record
_first_action_value = _sessions_service._first_action_value
_harness_tool_result_count = _sessions_service._harness_tool_result_count
_compact_tool_rounds = _sessions_service._compact_tool_rounds
_agent_auto_chain_body = _sessions_service._agent_auto_chain_body
_update_agent_auto_chain_after_response_locked = _sessions_service._update_agent_auto_chain_after_response_locked
_agent_auto_chain_fallback_job_locked = _sessions_service._agent_auto_chain_fallback_job_locked
_response_came_from_standard_agent = _sessions_service._response_came_from_standard_agent
_public_agent_auto_chain = _sessions_service._public_agent_auto_chain
_is_agent_compact_command = _sessions_service._is_agent_compact_command
_maybe_compact_agent_session_locked = _sessions_service._maybe_compact_agent_session_locked
_compact_agent_session_locked = _sessions_service._compact_agent_session_locked
_empty_compaction_result = _sessions_service._empty_compaction_result
_agent_compaction_message = _sessions_service._agent_compaction_message
_agent_fallback_compaction_summary = _sessions_service._agent_fallback_compaction_summary
_estimate_agent_messages_tokens = _sessions_service._estimate_agent_messages_tokens
_message_preview = _sessions_service._message_preview
_message_has_error = _sessions_service._message_has_error
_extract_agent_ids = _sessions_service._extract_agent_ids
_bullet_lines = _sessions_service._bullet_lines
_clip_text = _sessions_service._clip_text

_agent_actions_service = AgentActionService(sys.modules[__name__])
_execute_agent_decision = _agent_actions_service._execute_agent_decision
_execute_web_search_tool = _agent_actions_service._execute_web_search_tool
_execute_public_url_tool = _agent_actions_service._execute_public_url_tool
_execute_github_repository_tool = _agent_actions_service._execute_github_repository_tool
_execute_reference_image_search_tool = _agent_actions_service._execute_reference_image_search_tool
_web_search_response_content = _agent_actions_service._web_search_response_content
_execute_workspace_tool = _agent_actions_service._execute_workspace_tool
_execute_plan_edit_tool = _agent_actions_service._execute_plan_edit_tool
_execute_agent_decision_with_context_update = _agent_actions_service._execute_agent_decision_with_context_update
_record_agent_decision_log = _agent_actions_service._record_agent_decision_log
_agent_decision_options = _agent_actions_service._agent_decision_options
_agent_provider = _agent_actions_service._agent_provider
_is_standard_agent_provider = _agent_actions_service._is_standard_agent_provider
_standard_agent_error_result = _agent_actions_service._standard_agent_error_result
_public_error_detail = _agent_actions_service._public_error_detail
_public_harness_detail = _agent_actions_service._public_harness_detail
_public_tool_results = _agent_actions_service._public_tool_results
_strip_tool_record_debug = _agent_actions_service._strip_tool_record_debug
_first_action_tool = _agent_actions_service._first_action_tool
_agent_job_message = _agent_actions_service._agent_job_message
_stage_next_step = _agent_actions_service._stage_next_step
_agent_job_outcome = _agent_actions_service._agent_job_outcome

_projects_service = ProjectService(sys.modules[__name__])
_series_service = SeriesService(sys.modules[__name__])
_list_series = _series_service._list_series
_series_payload = _series_service._series_payload
_create_series = _series_service._create_series
_create_series_episode = _series_service._create_series_episode
_publish_series_assets = _series_service._publish_series_assets
_series_context = _series_service._series_context
_bind_series_plan = _series_service._bind_series_plan
_materialize_series_assets = _series_service._materialize_series_assets
_series_runtime_config = _series_service._series_runtime_config
_series_draft_target = _series_service._series_draft_target
_series_auto_publish = _series_service._series_auto_publish
_series_public_episode = _series_service._series_public_episode
_optional_run_id = _projects_service._optional_run_id
_existing_run_id = _projects_service._existing_run_id
_existing_run_id_from_agent_message = _projects_service._existing_run_id_from_agent_message
_existing_run_id_from_agent_history = _projects_service._existing_run_id_from_agent_history
_run_id_timestamp = _projects_service._run_id_timestamp
_fast_run_listing = _projects_service._fast_run_listing
_enrich_recent_run_rows = _projects_service._enrich_recent_run_rows
_list_runs_with_mode = _projects_service._list_runs_with_mode
_list_runs = _projects_service._list_runs
_project_metadata = _projects_service._project_metadata
_unique_copy_run_id = _projects_service._unique_copy_run_id
_rewrite_copied_project_references = _projects_service._rewrite_copied_project_references
_project_copy_entry_is_ignored = _projects_service._project_copy_entry_is_ignored
_update_project_copy_progress = _projects_service._update_project_copy_progress
_copy_project_tree = _projects_service._copy_project_tree
_active_project_jobs = _projects_service._active_project_jobs
_duplicate_run = _projects_service._duplicate_run
_start_duplicate_run_job = _projects_service._start_duplicate_run_job
_normalized_plan_data = _projects_service._normalized_plan_data
_run_core_payload = _projects_service._run_core_payload
_core_plan_data = _projects_service._core_plan_data
_core_shot_data = _projects_service._core_shot_data
_run_payload = _projects_service._run_payload
_character_voice_reference_records = _projects_service._character_voice_reference_records
_attach_prompt_sidecar = _projects_service._attach_prompt_sidecar
_enrich_background_music_record = _projects_service._enrich_background_music_record
_discover_intro_generated_beats = _projects_service._discover_intro_generated_beats
_intro_payload = _projects_service._intro_payload
_manifest_media_record = _projects_service._manifest_media_record

_reports_service = ReportService(sys.modules[__name__])
_run_trace_payload = _reports_service._run_trace_payload
_run_image_attempts_payload = _reports_service._run_image_attempts_payload
_run_image_attempts_html = _reports_service._run_image_attempts_html
_image_attempt_group_html = _reports_service._image_attempt_group_html
_image_attempt_card_html = _reports_service._image_attempt_card_html
_image_attempt_groups = _reports_service._image_attempt_groups
_image_attempt_compact = _reports_service._image_attempt_compact
_attempt_evaluation_status = _reports_service._attempt_evaluation_status
_run_trace_summary = _reports_service._run_trace_summary
_run_trace_job_counts = _reports_service._run_trace_job_counts
_run_trace_failed_eval_summary = _reports_service._run_trace_failed_eval_summary
_read_json_file = _reports_service._read_json_file
_read_jsonl_file = _reports_service._read_jsonl_file
_run_trace_jobs = _reports_service._run_trace_jobs
_run_trace_image_attempts = _reports_service._run_trace_image_attempts
_run_trace_agent_records = _reports_service._run_trace_agent_records
_agent_session_matches_run = _reports_service._agent_session_matches_run
_filter_agent_jsonl_by_run = _reports_service._filter_agent_jsonl_by_run
_run_trace_source_files = _reports_service._run_trace_source_files
_trace_file_info = _reports_service._trace_file_info
_redact_trace_value = _reports_service._redact_trace_value
_trace_key_is_secret = _reports_service._trace_key_is_secret
_run_usage_payload = _reports_service._run_usage_payload
_run_timings_payload = _reports_service._run_timings_payload
_public_timing_event = _reports_service._public_timing_event
_record_job_timing = _reports_service._record_job_timing
_append_run_timing = _reports_service._append_run_timing
_timing_event_key = _reports_service._timing_event_key
_job_timing_event = _reports_service._job_timing_event
_timing_stage_from_kind = _reports_service._timing_stage_from_kind
_float_or_none = _reports_service._float_or_none
_public_usage_call = _reports_service._public_usage_call
_usage_latency_ms = _reports_service._usage_latency_ms

_jobs_service = JobService(sys.modules[__name__])
_create_job = _jobs_service._create_job
_cancel_active_jobs_for_run = _jobs_service._cancel_active_jobs_for_run
_run_job = _jobs_service._run_job
_job_run_id = _jobs_service._job_run_id
_run_execution_lock = _jobs_service._run_execution_lock
_acquire_run_execution_lock = _jobs_service._acquire_run_execution_lock
_wait_for_run_execution_lock = _jobs_service._wait_for_run_execution_lock
_set_run_lock_owner = _jobs_service._set_run_lock_owner
_release_run_execution_lock = _jobs_service._release_run_execution_lock
_mark_stale_lock_owner_if_needed = _jobs_service._mark_stale_lock_owner_if_needed
_is_run_lock_owner_stale = _jobs_service._is_run_lock_owner_stale
_mark_job_stale_lock_failed = _jobs_service._mark_job_stale_lock_failed
_finalize_cancelled_job = _jobs_service._finalize_cancelled_job
_run_job_locked = _jobs_service._run_job_locked
_build_profile_after_final_video = _jobs_service._build_profile_after_final_video
_job_payload = _jobs_service._job_payload
_jobs_payload = _jobs_service._jobs_payload
_maybe_notify_agent_sessions_for_terminal_job = _jobs_service._maybe_notify_agent_sessions_for_terminal_job
_cancel_job = _jobs_service._cancel_job
_mark_orphaned_persisted_job = _jobs_service._mark_orphaned_persisted_job
_job_cancel_requested = _jobs_service._job_cancel_requested
_stop_job_on_failure = _jobs_service._stop_job_on_failure
_raise_if_job_cancelled = _jobs_service._raise_if_job_cancelled
_append_job_event = _jobs_service._append_job_event
_bounded_job_events = _jobs_service._bounded_job_events
_initialize_job_item_progress = _jobs_service._initialize_job_item_progress
_initialize_job_phase_progress = _jobs_service._initialize_job_phase_progress
_update_job_phase_progress = _jobs_service._update_job_phase_progress
_apply_item_event_to_job_progress = _jobs_service._apply_item_event_to_job_progress
_record_job_event_timing = _jobs_service._record_job_event_timing
_job_event_item_id = _jobs_service._job_event_item_id
_job_timeout_seconds = _jobs_service._job_timeout_seconds
_job_store_dir = _jobs_service._job_store_dir
_job_store_path = _jobs_service._job_store_path
_persist_job_snapshot = _jobs_service._persist_job_snapshot
_load_persisted_job = _jobs_service._load_persisted_job
_load_persisted_jobs = _jobs_service._load_persisted_jobs
_public_job_payload = _jobs_service._public_job_payload
_public_job_result_summary = _jobs_service._public_job_result_summary


# Production services use the same application state as Agent and job services.
_dispatch_service = JobDispatchService(sys.modules[__name__])
_submit_project_job = _dispatch_service._submit_project_job
_start_plan_job = _dispatch_service._start_plan_job
_record_video_delivery_goal = _dispatch_service._record_video_delivery_goal
_start_generate_job = _dispatch_service._start_generate_job
_start_stage_job = _dispatch_service._start_stage_job
_start_asset_job = _dispatch_service._start_asset_job
_start_clip_job = _dispatch_service._start_clip_job
_start_final_job = _dispatch_service._start_final_job
_start_intro_beat_job = _dispatch_service._start_intro_beat_job

_planning_service = AppPlanningService(sys.modules[__name__])
_create_plan = _planning_service._create_plan
_apply_request_metadata_to_run = _planning_service._apply_request_metadata_to_run
_prepare_production_plan = _planning_service._prepare_production_plan
_save_plan = _planning_service._save_plan
_cover_title_is_only_plan_change = _planning_service._cover_title_is_only_plan_change
_last_plan_change_is_cover_title_only = _planning_service._last_plan_change_is_cover_title_only
_refresh_cached_production_plan_cover_title = _planning_service._refresh_cached_production_plan_cover_title
_archive_removed_plan_artifacts = _planning_service._archive_removed_plan_artifacts
_update_run_config = _planning_service._update_run_config
_patch_plan = _planning_service._patch_plan

_intro_service = IntroService(sys.modules[__name__])
_regenerate_intro_beat = _intro_service._regenerate_intro_beat
_update_intro_beat_version = _intro_service._update_intro_beat_version
_intro_regeneration_plan = _intro_service._intro_regeneration_plan
_intro_beat_identity = _intro_service._intro_beat_identity
_require_intro_beat_keyframe = _intro_service._require_intro_beat_keyframe
_invalidate_intro_beat_outputs = _intro_service._invalidate_intro_beat_outputs

_generation_service = GenerationService(sys.modules[__name__])
_start_h3_worker_prewarm = _generation_service._start_h3_worker_prewarm
_cleanup_pipeline_created_voices = _generation_service._cleanup_pipeline_created_voices
_generate_video = _generation_service._generate_video
_generate_video_impl = _generation_service._generate_video_impl
_preview_shot = _generation_service._preview_shot
_rebuild_final_with_job_events = _generation_service._rebuild_final_with_job_events
_generate_stage = _generation_service._generate_stage
_generate_stage_impl = _generation_service._generate_stage_impl
_apply_stage_sample_gate = _generation_service._apply_stage_sample_gate

_image_attempts_service = ImageAttemptService(sys.modules[__name__])
_generate_image_with_harness = _image_attempts_service._generate_image_with_harness
_image_candidate_quality_rank = _image_attempts_service._image_candidate_quality_rank
_is_required_storyboard_identity_failure = _image_attempts_service._is_required_storyboard_identity_failure
_evaluation_event_metadata = _image_attempts_service._evaluation_event_metadata
_evaluation_reason_summary = _image_attempts_service._evaluation_reason_summary
_compact_string_list = _image_attempts_service._compact_string_list
_save_image_attempt_snapshot = _image_attempts_service._save_image_attempt_snapshot
_save_failed_image_attempt_snapshot = _image_attempts_service._save_failed_image_attempt_snapshot
_path_relative_for_media = _image_attempts_service._path_relative_for_media
_reserve_image_attempt_version = _image_attempts_service._reserve_image_attempt_version
_mark_current_image_attempt = _image_attempts_service._mark_current_image_attempt
_ensure_current_image_attempt_snapshot = _image_attempts_service._ensure_current_image_attempt_snapshot
_media_url_for_path = _image_attempts_service._media_url_for_path
_restore_attempt_image = _image_attempts_service._restore_attempt_image
_restore_image_attempt_version = _image_attempts_service._restore_image_attempt_version
_restore_image_attempt_from_meta = _image_attempts_service._restore_image_attempt_from_meta
_current_image_attempt_path = _image_attempts_service._current_image_attempt_path
_resolve_attempt_path = _image_attempts_service._resolve_attempt_path
_update_image_attempt_evaluation = _image_attempts_service._update_image_attempt_evaluation

_assets_service = ReferenceAssetService(sys.modules[__name__])
_generate_reference_assets_stage = _assets_service._generate_reference_assets_stage
_asset_dag_priority_key = _assets_service._asset_dag_priority_key
_generate_subject_stage = _assets_service._generate_subject_stage
_generate_prop_stage = _assets_service._generate_prop_stage
_generate_subject_reference_views_stage = _assets_service._generate_subject_reference_views_stage
_generate_prop_reference_views_stage = _assets_service._generate_prop_reference_views_stage
_generate_scene_stage = _assets_service._generate_scene_stage
_shot_reference_asset_keys = _assets_service._shot_reference_asset_keys
_regenerate_asset = _assets_service._regenerate_asset
_replace_asset = _assets_service._replace_asset
_image_change_impact = _assets_service._image_change_impact
_clear_generated_assets = _assets_service._clear_generated_assets

_storyboards_service = StoryboardService(sys.modules[__name__])
_generate_storyboard_stage = _storyboards_service._generate_storyboard_stage
_generate_montage_storyboards = _storyboards_service._generate_montage_storyboards

_clips_service = ClipService(sys.modules[__name__])
_generate_clip_stage = _clips_service._generate_clip_stage
_run_clip_postprocessor = _clips_service._run_clip_postprocessor
_rebuild_clip = _clips_service._rebuild_clip
_rebuild_clip_impl = _clips_service._rebuild_clip_impl
_promote_h3_prompt_prefetch_artifacts = _clips_service._promote_h3_prompt_prefetch_artifacts
_storyboard_visual_qa_verified = _clips_service._storyboard_visual_qa_verified
_generate_clip_for_shot = _clips_service._generate_clip_for_shot
_apply_full_video_clip_sync_metadata = _clips_service._apply_full_video_clip_sync_metadata
_cached_clip_duration = _clips_service._cached_clip_duration
_expected_clip_path = _clips_service._expected_clip_path
_clip_output_reusable = _clips_service._clip_output_reusable
_clip_parallel_workers = _clips_service._clip_parallel_workers
_clip_pipeline_workers = _clips_service._clip_pipeline_workers
_clip_postprocess_workers = _clips_service._clip_postprocess_workers
_storyboard_clip_streaming_enabled = _clips_service._storyboard_clip_streaming_enabled
_storyboard_clip_streaming_workers = _clips_service._storyboard_clip_streaming_workers
_ready_h3_filesystem_worker_count = _clips_service._ready_h3_filesystem_worker_count

_reference_inputs_service = ReferenceInputService(sys.modules[__name__])
_materialize_node_reference_uploads = _reference_inputs_service._materialize_node_reference_uploads
_selected_agent_reference_paths = _reference_inputs_service._selected_agent_reference_paths
_reference_target_key = _reference_inputs_service._reference_target_key
_bind_selected_agent_references_to_plan = _reference_inputs_service._bind_selected_agent_references_to_plan
_reference_images_for_shot = _reference_inputs_service._reference_images_for_shot
_i2v_reference_records_for_shot = _reference_inputs_service._i2v_reference_records_for_shot
_storyboard_prompt_and_references = _reference_inputs_service._storyboard_prompt_and_references
_storyboard_depends_on_previous = _reference_inputs_service._storyboard_depends_on_previous
_reference_ids = _reference_inputs_service._reference_ids
_storyboard_metadata = _reference_inputs_service._storyboard_metadata
_dedupe_string_list = _reference_inputs_service._dedupe_string_list
_reference_records_for_shot = _reference_inputs_service._reference_records_for_shot
_append_reference_record = _reference_inputs_service._append_reference_record

_finalization_service = FinalizationService(sys.modules[__name__])
_prepare_full_voiceover_sync_for_plan = _finalization_service._prepare_full_voiceover_sync_for_plan
_configure_full_voiceover_sync_mode = _finalization_service._configure_full_voiceover_sync_mode
_rebuild_final = _finalization_service._rebuild_final
_archive_final_version = _finalization_service._archive_final_version
_final_versions_payload = _finalization_service._final_versions_payload
_select_final_version = _finalization_service._select_final_version
_rebuild_final_impl = _finalization_service._rebuild_final_impl

_configuration_service = AppConfigurationService(sys.modules[__name__])
_resolve_config_path = _configuration_service._resolve_config_path
_public_config_path = _configuration_service._public_config_path
_config_from_body = _configuration_service._config_from_body
_bind_run_config = _configuration_service._bind_run_config
_requested_shot_duration_overrides = _configuration_service._requested_shot_duration_overrides
_normalize_target_duration_seconds = _configuration_service._normalize_target_duration_seconds
_runtime_config_payload = _configuration_service._runtime_config_payload
_configure_media_binary_environment = _configuration_service._configure_media_binary_environment
_api_key_value_matches_env = _configuration_service._api_key_value_matches_env
_attach_job_cancel_check = _configuration_service._attach_job_cancel_check
_raise_if_config_cancelled = _configuration_service._raise_if_config_cancelled
_print_usage_progress = _configuration_service._print_usage_progress

_media_catalog_service = MediaCatalogService(sys.modules[__name__])
_run_dir = _media_catalog_service._run_dir
_clean_run_id = _media_catalog_service._clean_run_id
_image_records = _media_catalog_service._image_records
_video_records = _media_catalog_service._video_records
_planning_state_from_payload = _media_catalog_service._planning_state_from_payload
_find_final_video = _media_catalog_service._find_final_video
_default_final_video_path = _media_catalog_service._default_final_video_path
_media_record = _media_catalog_service._media_record
_logical_media_relative_path = _media_catalog_service._logical_media_relative_path
_asset_id_from_path = _media_catalog_service._asset_id_from_path
_asset_stem = _media_catalog_service._asset_stem
_is_video_file = _media_catalog_service._is_video_file
_asset_path = _media_catalog_service._asset_path
_storyboard_path = _media_catalog_service._storyboard_path
_find_by_id = _media_catalog_service._find_by_id
_find_shot = _media_catalog_service._find_shot
_append_instruction = _media_catalog_service._append_instruction
_decode_data_url = _media_catalog_service._decode_data_url
_image_extension = _media_catalog_service._image_extension
_audio_extension = _media_catalog_service._audio_extension
_video_extension = _media_catalog_service._video_extension

_voice_casting_service = VoiceCastingService(sys.modules[__name__])
_character_voice_map_path = _voice_casting_service._character_voice_map_path
_apply_character_voice_map = _voice_casting_service._apply_character_voice_map
_record_character_voice_assignment = _voice_casting_service._record_character_voice_assignment
_character_voice_reservation_lock = _voice_casting_service._character_voice_reservation_lock
_character_voice_is_cached = _voice_casting_service._character_voice_is_cached
_character_voice_assignment_usable = _voice_casting_service._character_voice_assignment_usable
_character_voice_reference_file_valid = _voice_casting_service._character_voice_reference_file_valid
_reserve_character_voice = _voice_casting_service._reserve_character_voice
_apply_reference_image_voice_casting = _voice_casting_service._apply_reference_image_voice_casting
_preflight_character_voice_service = _voice_casting_service._preflight_character_voice_service
_prepare_character_voice_assignments = _voice_casting_service._prepare_character_voice_assignments
_prefetch_character_dialogue_audio_for_shot = _voice_casting_service._prefetch_character_dialogue_audio_for_shot


if __name__ == "__main__":
    main()
