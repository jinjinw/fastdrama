from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.io_utils import ensure_dir
from shortdrama_pipeline.core.workflow_errors import (
    RecoverableWorkflowError,
    VoiceDesignBlockedError,
    VoiceDesignQuotaError,
    VoiceReferenceUnavailableError,
)

from .base import AssetResult, TTSProvider


_MANDARIN_VOICE_DESIGN_VALIDATION_TEXT = (
    "清晨的阳光穿过窗户，城市在安静中慢慢醒来。今天我们要讲一个关于勇气、选择和归来的故事。"
    "主人公沿着熟悉的街道向前走，认真听着远处的钟声，也记得每一个重要约定。无论风雨怎样变化，"
    "她都会保持冷静，用清楚自然的普通话，把事情的原因、经过和结果完整地告诉大家。"
)

# Share one process-wide budget across voice design, catalog operations and TTS.
# Other processes using the same account have independent budgets; configure a
# lower limit here when they need headroom.
_TTS_REQUEST_GATE = threading.BoundedSemaphore(
    max(1, int(os.environ.get("ELEVENLABS_MAX_CONCURRENT_REQUESTS", "4")))
)


def _read_elevenlabs_response_with_retry(
    request: urllib.request.Request,
    *,
    timeout: int,
    attempts: int | None = None,
) -> bytes:
    """Limit all ElevenLabs HTTP calls and retry explicit rate-limit failures.

    Do not retry ambiguous transport failures on voice-creation POSTs: the
    server may already have created a voice. Preserve HTTP errors for callers
    that inspect status codes (for example, cleanup treats 404 as success).
    """
    from shortdrama_pipeline.core.retry_policy import attempt_limit
    attempts = attempt_limit(attempts)
    for attempt in range(1, attempts + 1):
        try:
            with _TTS_REQUEST_GATE:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    return response.read()
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt >= attempts:
                raise
            retry_after = error.headers.get("Retry-After", "") if error.headers else ""
            error.close()
        delay = min(8.0, float(2 ** (attempt - 1)))
        try:
            delay = max(delay, min(60.0, float(retry_after)))
        except (ValueError, TypeError):
            pass
        # Never hold a concurrency slot during backoff.
        time.sleep(delay)
    raise RuntimeError("ElevenLabs rate limit retries exhausted")


def _read_tts_response_with_retry(
    request: urllib.request.Request,
    *,
    timeout: int,
    attempts: int | None = None,
) -> bytes:
    """Keep TTS error reporting while sharing the account request gate."""
    try:
        return _read_elevenlabs_response_with_retry(request, timeout=timeout, attempts=attempts)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"ElevenLabs TTS HTTP {error.code}: {detail[:500]}") from error


class ElevenLabsTTSProvider(TTSProvider):
    provider_name = "elevenlabs_tts"

    def __init__(self, config: dict[str, Any]) -> None:
        self.base_url = str(config.get("base_url", "https://api.elevenlabs.io/v1"))
        self.api_key_env = str(config.get("api_key_env", "ELEVENLABS_API_KEY"))
        self.voice_id_env = str(config.get("voice_id_env", "ELEVENLABS_DEFAULT_VOICE_ID"))
        self.default_voice_id = os.environ.get(self.voice_id_env, "") or str(config.get("voice_id", ""))
        self.voice_ids = {
            str(key): str(value) for key, value in config.get("voice_ids", {}).items()
        }
        self._configured_voice_ids = set(self.voice_ids.values())
        self.auto_assign_character_voices = bool(config.get("auto_assign_character_voices", True))
        self.auto_design_character_voices = bool(config.get("auto_design_character_voices", False))
        self.auto_design_narrator_voice = bool(config.get("auto_design_narrator_voice", False))
        self.auto_fetch_character_voices = bool(config.get("auto_fetch_character_voices", True))
        self.voice_selection_mode = str(config.get('voice_selection_mode', 'legacy'))
        if self.voice_selection_mode not in {'legacy', 'library'}:
            raise ValueError('tts.voice_selection_mode must be legacy or library')
        library_categories = config.get('voice_library_categories', ['premade'])
        if not isinstance(library_categories, list) or not library_categories:
            raise ValueError('tts.voice_library_categories must be a nonempty list')
        self.voice_library_categories = set(library_categories)
        self.library_selector = None
        self._library_selections: dict[str, dict[str, Any]] = {}
        if self.voice_selection_mode == 'library':
            self.auto_design_character_voices = False
            self.auto_design_narrator_voice = False
        self.character_voice_ids_env = str(config.get("character_voice_ids_env", "ELEVENLABS_CHARACTER_VOICE_IDS"))
        self.character_voice_ids = _voice_id_list(config.get("character_voice_ids"))
        self.character_voice_groups = _voice_id_groups(config.get("character_voice_groups"))
        self.voice_design_model_id = str(config.get("voice_design_model_id", "eleven_multilingual_ttv_v2"))
        self.voice_design_output_format = str(
            config.get("voice_design_output_format", config.get("output_format", "mp3_44100_128"))
        )
        self.voice_design_auto_generate_text = bool(config.get("voice_design_auto_generate_text", True))
        self.voice_design_should_enhance = bool(config.get("voice_design_should_enhance", True))
        self.voice_design_guidance_scale = config.get("voice_design_guidance_scale", 5)
        self.voice_design_quality = config.get("voice_design_quality")
        self.voice_design_loudness = config.get("voice_design_loudness")
        self.voice_design_seed = config.get("voice_design_seed", config.get("seed"))
        self.voice_design_seed_salt = str(config.get("voice_design_seed_salt") or "").strip()
        self.voice_design_reuse_saved_voices = bool(config.get("voice_design_reuse_saved_voices", True))
        self.voice_design_fallback_to_voice_pool = bool(config.get("voice_design_fallback_to_voice_pool", True))
        self.delete_created_voices_after_use = bool(
            config.get("delete_created_voices_after_use", True)
        )
        self.voice_fallback_require_age_gender_match = bool(
            config.get("voice_fallback_require_age_gender_match", True)
        )
        self.voice_design_validate_mandarin_narrator = bool(
            config.get("voice_design_validate_mandarin_narrator", True)
        )
        self.voice_design_mandarin_max_wer = float(
            config.get("voice_design_mandarin_max_wer", 0.08)
        )
        self.narrator_speakers = {
            _normalize_voice_key(value)
            for value in config.get("narrator_speakers", ["旁白", "开场旁白", "解说", "narrator", "voiceover"])
        }
        self._speaker_voice_assignments: dict[str, str] = {}
        self._speaker_voice_cursor = 0
        self._voice_assignment_lock = threading.RLock()
        self._voice_catalog_lock = threading.RLock()
        self._fetched_character_voices: list[dict[str, Any]] | None = None
        self._fetched_character_voice_ids: list[str] | None = None
        self._voice_design_validations: dict[str, dict[str, Any]] = {}
        self._voice_design_errors: dict[str, Exception] = {}
        self._voice_design_capacity_exhausted = False
        self._voice_design_quota_error: VoiceDesignQuotaError | None = None
        self._created_voice_ids: set[str] = set()
        self.model_id = str(config.get("model_id", "eleven_v3"))
        self.language_code = str(config.get("language_code", "zh"))
        self.output_format = str(config.get("output_format", "mp3_44100_128"))
        self.timeout_seconds = int(config.get("timeout_seconds", 180))
        self.long_form_timeout_seconds = int(
            config.get("long_form_timeout_seconds", 600)
        )
        self.voice_settings = dict(config.get("voice_settings", {}))
        self.text_prefix = str(config.get("text_prefix", "")).strip()
        self.text_suffix = str(config.get("text_suffix", "")).strip()
        self.use_narration_delivery_tags = bool(config.get("use_narration_delivery_tags", True))
        self.speech_only = bool(config.get("speech_only", True))
        configured_speech_tags = _string_list(config.get("allowed_speech_tags"))
        self.allowed_speech_tags = {
            _normalize_audio_tag(tag)
            for tag in (configured_speech_tags or _DEFAULT_SPEECH_TAGS)
            if _normalize_audio_tag(tag)
        }
        self.seed = config.get("seed")
        self.apply_text_normalization = str(config.get("apply_text_normalization", "")).strip()
        self.enable_logging = config.get("enable_logging")
        self.optimize_streaming_latency = config.get("optimize_streaming_latency")

    def preflight_narrator(self, speaker: str, voice: str) -> None:
        """Validate known narration prerequisites without calling the service."""
        if not os.environ.get(self.api_key_env, "").strip():
            raise RecoverableWorkflowError(
                f"片头旁白需要 ElevenLabs API key。请在 api.env 设置 {self.api_key_env}。",
                code="audio.intro_api_key_missing",
                details={"env": self.api_key_env},
            )
        if self.default_voice_id or self.voice_ids.get(speaker) or self.voice_ids.get(voice):
            return
        if self.auto_assign_character_voices and (
            self.auto_design_narrator_voice or not self._is_narrator_speaker(speaker)
        ):
            return
        raise RecoverableWorkflowError(
            f"片头旁白缺少 ElevenLabs 音色。请在 api.env 设置 {self.voice_id_env}，"
            "或在配置的 tts.voice_ids 中指定旁白音色。",
            code="audio.intro_voice_missing",
            details={"env": self.voice_id_env},
        )

    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        speaker: str,
        voice: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"{self.api_key_env} is required for ElevenLabs TTS")
        request_language_code = self._language_code_for_metadata(metadata or {})
        voice_id = self._voice_id_for(
            speaker,
            voice,
            language_code=request_language_code,
        )
        if not voice_id:
            raise RuntimeError(
                "ElevenLabs voice id is required. Set ELEVENLABS_DEFAULT_VOICE_ID "
                "or configure tts.voice_ids."
            )

        query_params: dict[str, Any] = {"output_format": self.output_format}
        if self.enable_logging is not None:
            query_params["enable_logging"] = str(bool(self.enable_logging)).lower()
        if self.optimize_streaming_latency is not None:
            query_params["optimize_streaming_latency"] = int(self.optimize_streaming_latency)
        query = urllib.parse.urlencode(query_params)
        url = f"{self.base_url}/text-to-speech/{urllib.parse.quote(voice_id)}?{query}"
        request_text = self._prepare_text(text, metadata=metadata)
        payload: dict[str, Any] = {
            "text": request_text,
            "model_id": self.model_id,
        }
        if request_language_code:
            payload["language_code"] = request_language_code
        request_voice_settings = self._voice_settings_for_metadata(metadata or {})
        if request_voice_settings:
            payload["voice_settings"] = request_voice_settings
        if self.seed is not None:
            payload["seed"] = int(self.seed)
        if self.apply_text_normalization:
            payload["apply_text_normalization"] = self.apply_text_normalization

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        ensure_dir(output_path.parent)
        output_path.write_bytes(
            _read_tts_response_with_retry(request, timeout=self.timeout_seconds)
        )
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="audio",
            metadata={
                "speaker": speaker,
                "voice": voice,
                "voice_id": voice_id,
                "model_id": self.model_id,
                "language_code": request_language_code,
                "request_text": request_text,
                "voice_settings": request_voice_settings,
                **self._voice_design_metadata(
                    speaker,
                    voice,
                    voice_id,
                    request_language_code,
                ),
                **(metadata or {}),
            },
        )

    def synthesize_with_timestamps(
        self,
        text: str,
        output_path: Path,
        *,
        speaker: str,
        voice: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> tuple[AssetResult, dict[str, Any]]:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"{self.api_key_env} is required for ElevenLabs TTS")
        request_language_code = self._language_code_for_metadata(metadata or {})
        voice_id = self._voice_id_for(
            speaker,
            voice,
            language_code=request_language_code,
        )
        if not voice_id:
            raise RuntimeError(
                "ElevenLabs voice id is required. Set ELEVENLABS_DEFAULT_VOICE_ID "
                "or configure tts.voice_ids."
            )

        query_params: dict[str, Any] = {"output_format": self.output_format}
        if self.enable_logging is not None:
            query_params["enable_logging"] = str(bool(self.enable_logging)).lower()
        if self.optimize_streaming_latency is not None:
            query_params["optimize_streaming_latency"] = int(self.optimize_streaming_latency)
        query = urllib.parse.urlencode(query_params)
        url = f"{self.base_url.rstrip('/')}/text-to-speech/{urllib.parse.quote(voice_id)}/with-timestamps?{query}"
        request_text = self._prepare_text(text, metadata=metadata)
        payload: dict[str, Any] = {
            "text": request_text,
            "model_id": self.model_id,
        }
        if request_language_code:
            payload["language_code"] = request_language_code
        request_voice_settings = self._voice_settings_for_metadata(metadata or {})
        if request_voice_settings:
            payload["voice_settings"] = request_voice_settings
        if self.seed is not None:
            payload["seed"] = int(self.seed)
        if self.apply_text_normalization:
            payload["apply_text_normalization"] = self.apply_text_normalization

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        ensure_dir(output_path.parent)
        request_timeout = (
            max(self.timeout_seconds, self.long_form_timeout_seconds)
            if bool((metadata or {}).get("single_request_continuous_voiceover"))
            else self.timeout_seconds
        )
        data = json.loads(
            _read_tts_response_with_retry(request, timeout=request_timeout).decode("utf-8")
        )
        audio_base64 = str(data.get("audio_base64") or "")
        if not audio_base64:
            raise RuntimeError("ElevenLabs with-timestamps response did not include audio_base64")
        output_path.write_bytes(base64.b64decode(audio_base64))
        data.pop("audio_base64", None)
        data["request_text"] = request_text
        data["voice_id"] = voice_id
        result = AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="audio",
            metadata={
                "speaker": speaker,
                "voice": voice,
                "voice_id": voice_id,
                "model_id": self.model_id,
                "language_code": request_language_code,
                "request_text": request_text,
                "voice_settings": request_voice_settings,
                "timestamps": True,
                **self._voice_design_metadata(
                    speaker,
                    voice,
                    voice_id,
                    request_language_code,
                ),
                **(metadata or {}),
            },
        )
        return result, data

    def _read_voice_service_status(self, path: str, api_key: str) -> Any:
        request = urllib.request.Request(self.base_url.rstrip('/') + path,
            headers={'xi-api-key': api_key}, method='GET')
        return json.loads(_read_elevenlabs_response_with_retry(
            request, timeout=min(self.timeout_seconds, 8), attempts=1))

    def preflight_voice_design(self, speakers: dict[str, str]) -> dict[str, Any]:
        """Best-effort read-only check; unavailable quota data is not a rejection.

        This never reserves a voice or generates audio. Existing explicit IDs,
        verified assignments and potentially reusable exact briefs retain the
        normal reservation policy, even when new voice design is unavailable.
        """
        if not self.auto_assign_character_voices or not self.auto_design_character_voices:
            return {'status': 'not_required'}
        with self._voice_assignment_lock:
            pending = {str(speaker).strip(): str(voice or '').strip()
                       for speaker, voice in speakers.items()
                       if not self._is_narrator_speaker(str(speaker))
                       and not (self.voice_ids.get(str(speaker).strip())
                                or self.voice_ids.get(str(voice or '').strip())
                                or self._speaker_voice_assignments.get(
                                    _normalize_voice_key(str(speaker or '').strip() or voice)))}
        if not pending:
            return {'status': 'not_required'}
        api_key = os.environ.get(self.api_key_env, '')
        if not api_key:
            raise VoiceReferenceUnavailableError({'provider': 'elevenlabs',
                'reason': 'api_key_missing', 'api_key_env': self.api_key_env})
        try:
            data = self._read_voice_service_status('/user/subscription', api_key)
        except (OSError, ValueError) as error:
            return {'status': 'unknown', 'reason': type(error).__name__}
        used, maximum = ((data.get('voice_add_edit_counter'), data.get('max_voice_add_edits'))
                         if isinstance(data, dict) else (None, None))
        if not (type(used) is int and type(maximum) is int and used >= 0 and maximum >= 0):
            return {'status': 'unknown', 'reason': 'quota_fields_unavailable'}
        report = {'used': used, 'limit': maximum, 'checked_speakers': len(pending)}
        if used < maximum:
            return {**report, 'status': 'available'}
        if self.voice_design_fallback_to_voice_pool and callable(self.library_selector):
            # Confirmed quota exhaustion is a routing decision, not a failure
            # before the design-to-library fallback can run. Do not create a
            # voice merely to reproduce an already confirmed quota error.
            with self._voice_assignment_lock:
                self._voice_design_capacity_exhausted = True
                self._voice_design_quota_error = VoiceDesignQuotaError(used, maximum, list(pending))
            return {**report, 'status': 'exhausted_library_fallback'}
        if self.voice_design_fallback_to_voice_pool and not self.voice_fallback_require_age_gender_match:
            return {**report, 'status': 'exhausted_configured_pool_fallback'}
        if self.voice_design_reuse_saved_voices or (
                self.voice_design_fallback_to_voice_pool and self.auto_fetch_character_voices):
            try:
                catalog = self._read_voice_service_status('/voices', api_key)
            except (OSError, ValueError) as error:
                return {**report, 'status': 'unknown_existing_voices', 'reason': type(error).__name__}
            catalog = catalog.get('voices') if isinstance(catalog, dict) else None
            if not isinstance(catalog, list):
                return {**report, 'status': 'unknown_existing_voices', 'reason': 'invalid_catalog'}
            pending = {speaker: voice for speaker, voice in pending.items() if not any(
                isinstance(row, dict) and row.get('voice_id')
                and row['voice_id'] != self.default_voice_id
                and self._voice_description_matches_brief(row, voice) for row in catalog)}
            if not pending:
                return {**report, 'status': 'exhausted_existing_candidates'}
        raise VoiceDesignQuotaError(used, maximum, list(pending))

    def _voice_id_for(
        self,
        speaker: str,
        voice: str,
        *,
        language_code: str = "",
        _allow_design: bool = True,
    ) -> str:
        speaker_key = str(speaker or "").strip()
        voice_key = str(voice or "").strip()
        with self._voice_assignment_lock:
            explicit = self.voice_ids.get(speaker_key) or self.voice_ids.get(voice_key)
        if explicit:
            return explicit
        is_narrator = self._is_narrator_speaker(speaker_key)
        if is_narrator and not self.auto_design_narrator_voice:
            return self.default_voice_id
        if not self.auto_assign_character_voices:
            return self.default_voice_id

        assignment_key = speaker_key or voice_key
        if not assignment_key:
            return self.default_voice_id
        normalized_key = _normalize_voice_key(assignment_key)
        with self._voice_assignment_lock:
            if normalized_key in self._speaker_voice_assignments:
                return self._speaker_voice_assignments[normalized_key]

        if self.voice_selection_mode == 'library' and not is_narrator:
            return self._select_library_voice_id(speaker_key, voice_key, language_code=language_code)

        should_design = _allow_design and (self.auto_design_character_voices or (
            is_narrator and self.auto_design_narrator_voice
        ))
        if should_design:
            design_brief = voice_key
            if is_narrator and not design_brief:
                design_brief = _default_narrator_voice_brief(language_code)
            try:
                designed_voice_id = self._design_character_voice_id(
                    speaker_key, design_brief, language_code=language_code)
            except VoiceDesignQuotaError as error:
                if not (self.voice_design_fallback_to_voice_pool and callable(self.library_selector)):
                    raise
                return self._select_library_voice_id(speaker_key, design_brief,
                    language_code=language_code, quota_error=error)
            if designed_voice_id:
                with self._voice_assignment_lock:
                    existing = self._speaker_voice_assignments.get(normalized_key)
                    if existing:
                        return existing
                    self._speaker_voice_assignments[normalized_key] = designed_voice_id
                    return designed_voice_id

        if is_narrator:
            return self.default_voice_id

        # Pool fallback remains serialized so parallel Voice Design failures
        # cannot make candidate allocation depend on thread completion order.
        with self._voice_assignment_lock:
            existing = self._speaker_voice_assignments.get(normalized_key)
            if existing:
                return existing
            pool = self._character_voice_pool_for(speaker_key, voice_key)
            if not pool:
                if self.voice_fallback_require_age_gender_match:
                    cause = self._voice_design_errors.get(normalized_key)
                    raise VoiceReferenceUnavailableError({
                        'provider': 'elevenlabs', 'speaker': speaker_key,
                        'http_status': cause.code if isinstance(cause, urllib.error.HTTPError) else None,
                    }) from cause
                return self.default_voice_id
            voice_id = self._next_character_voice_id(pool)
            self._speaker_voice_assignments[normalized_key] = voice_id
            return voice_id

    def _select_library_voice_id(self, speaker: str, brief: str, *, language_code: str = '',
                                 quota_error: VoiceDesignQuotaError | None = None) -> str:
        """One stable library assignment; never create or delete a library voice."""
        normalized = _normalize_voice_key(speaker or brief)
        with self._voice_assignment_lock:
            existing = self._speaker_voice_assignments.get(normalized)
            if existing:
                return existing
            if not callable(self.library_selector):
                raise VoiceReferenceUnavailableError({'provider': 'elevenlabs',
                    'speaker': speaker, 'reason': 'voice_library_selector_missing'})
            catalog = [row for row in self._fetch_character_voices()
                       if row.get('category') in self.voice_library_categories]
            selection = self.library_selector(speaker=speaker, brief=brief,
                catalog=catalog, used=list(self._speaker_voice_assignments.values()),
                language_code=language_code or self.language_code, model_id=self.model_id)
            if quota_error is not None:
                selection = {**selection, 'fallback_reason': 'voice_design_quota_exhausted',
                    'voice_design_quota': dict(quota_error.recovery_details),
                    'warning': '定制音色创建额度耗尽，已使用现有库音色。' + str(selection.get('warning') or '')}
            voice_id = str(selection['voice_id'])
            self._library_selections[speaker] = selection
            self._speaker_voice_assignments[normalized] = voice_id
            if quota_error is not None:
                print(f'[elevenlabs] {speaker}: voice-design quota exhausted; using existing library voice', flush=True)
            return voice_id

    def _invalidate_character_voice_assignment(self, speaker: str, expected_voice_id: str) -> None:
        """Forget only this speaker's rejected ID, without touching voices/files."""
        speaker_key = str(speaker or "").strip()
        expected = str(expected_voice_id or "").strip()
        if not speaker_key or not expected:
            return
        normalized = _normalize_voice_key(speaker_key)
        with self._voice_assignment_lock:
            if self.voice_ids.get(speaker_key) == expected:
                self.voice_ids.pop(speaker_key, None)
            if self._speaker_voice_assignments.get(normalized) == expected:
                self._speaker_voice_assignments.pop(normalized, None)

    def _language_code_for_metadata(self, metadata: dict[str, Any]) -> str:
        value = str(
            metadata.get("language_code")
            or metadata.get("language")
            or self.language_code
            or ""
        ).strip().lower()
        if value.startswith("zh"):
            return "zh"
        if value.startswith("en"):
            return "en"
        return value

    def _voice_design_metadata(
        self,
        speaker: str,
        voice: str,
        voice_id: str,
        language_code: str,
    ) -> dict[str, Any]:
        selection = self._library_selections.get(str(speaker).strip())
        if selection:
            return {'voice_selection': 'library_fallback' if selection.get('fallback_reason') else 'library',
                    'library_selection': selection}
        is_narrator = self._is_narrator_speaker(speaker)
        enabled = self.auto_design_narrator_voice if is_narrator else self.auto_design_character_voices
        if not enabled:
            return {'voice_selection': 'configured_default' if is_narrator else 'assigned_voice'}
        brief = str(voice or "").strip()
        if is_narrator and not brief:
            brief = _default_narrator_voice_brief(language_code)
        return {
            "voice_selection": (
                "voice_design" if voice_id and voice_id != self.default_voice_id else "voice_design_fallback"
            ),
            "voice_design_brief": brief,
            "voice_design_prompt": _voice_design_description(brief, language_code),
            "voice_design_model_id": self.voice_design_model_id,
            **self._voice_design_validations.get(voice_id, {}),
        }

    def _is_narrator_speaker(self, speaker: str) -> bool:
        normalized = _normalize_voice_key(speaker)
        if not normalized:
            return False
        if normalized in self.narrator_speakers:
            return True
        return False

    def _character_voice_pool_for(self, speaker: str, voice: str) -> list[str]:
        """Reuse only exact designed briefs unless unverified pooling was explicitly enabled."""
        matching = [
            str(item.get("voice_id") or "").strip()
            for item in self._fetch_character_voices()
            if self._voice_description_matches_brief(item, voice)
        ] if self.auto_fetch_character_voices else []
        if self.voice_fallback_require_age_gender_match:
            return _dedupe_voice_ids(matching)
        # This opt-out permits an unverified pool; it never infers character traits.
        pool = [
            *matching,
            *self.character_voice_groups.get("default", []),
            *_voice_id_list(os.environ.get(_voice_group_env_name("default"), "")),
            *self.character_voice_ids,
            *_voice_id_list(os.environ.get(self.character_voice_ids_env, "")),
        ]
        return _dedupe_voice_ids([v for v in pool if v != self.default_voice_id])

    @staticmethod
    def _voice_description_matches_brief(item: dict[str, Any], brief: str) -> bool:
        description = str(item.get("description") or "").strip()
        if description.startswith("Recording language: "):
            description = description.partition(". ")[2]
        return bool(str(brief or "").strip()) and description == str(brief).strip()



    def _design_character_voice_id(
        self,
        speaker: str,
        voice: str,
        *,
        language_code: str = "",
    ) -> str:
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise VoiceReferenceUnavailableError({'provider': 'elevenlabs',
                'speaker': speaker, 'reason': 'api_key_missing', 'api_key_env': self.api_key_env})
        description = _voice_design_description(
            voice,
            language_code or self.language_code,
        )
        validate_mandarin = (
            self.voice_design_validate_mandarin_narrator
            and self._is_narrator_speaker(speaker)
            and str(language_code or self.language_code).lower().startswith("zh")
        )
        cache_variant = "mandarin-preview-qa-v1" if validate_mandarin else ""
        seed_salt = str(self.voice_design_seed_salt or "").strip()
        if seed_salt:
            cache_variant = f"{cache_variant}|{seed_salt}".strip("|")
        voice_name = _voice_design_name(speaker, voice, cache_variant=cache_variant)
        if self.voice_design_reuse_saved_voices:
            existing = self._find_existing_voice_id_by_name(voice_name)
            if existing:
                return existing
        if self._voice_design_capacity_exhausted and self._voice_design_quota_error is not None:
            raise self._voice_design_quota_error
        try:
            generated_voice_id, validation = self._request_voice_design_preview(
                api_key,
                description,
                validation_text=(
                    _MANDARIN_VOICE_DESIGN_VALIDATION_TEXT
                    if validate_mandarin
                    else ""
                ),
                seed_salt=f"{seed_salt}|{speaker}|{voice}",
            )
            if not generated_voice_id:
                raise VoiceReferenceUnavailableError({'provider': 'elevenlabs',
                    'speaker': speaker, 'reason': 'voice_design_empty_preview'})
            voice_id = self._create_designed_voice(
                api_key,
                voice_name,
                description,
                generated_voice_id,
            )
            if voice_id and validation:
                self._voice_design_validations[voice_id] = validation
            if voice_id:
                with self._voice_assignment_lock:
                    self._voice_design_errors.pop(_normalize_voice_key(speaker or voice), None)
            if not voice_id:
                raise VoiceReferenceUnavailableError({'provider': 'elevenlabs',
                    'speaker': speaker, 'reason': 'voice_design_empty_created_voice'})
            return voice_id
        except urllib.error.HTTPError as exc:
            detail = _voice_service_error_detail(exc)
            # These are exact API status codes, never matches against prose.
            status = detail.get('status')
            if status == 'blocked_generation':
                raise VoiceDesignBlockedError(speaker, http_status=exc.code) from exc
            if not isinstance(status, str) or status not in {'voice_add_edit_limit_reached', 'quota_exceeded'}:
                raise
            error = VoiceDesignQuotaError(None, None, [speaker],
                provider_status=detail['status'], http_status=exc.code)
            with self._voice_assignment_lock:
                self._voice_design_errors[_normalize_voice_key(speaker or voice)] = exc
                self._voice_design_capacity_exhausted = True
                self._voice_design_quota_error = error
            raise error from exc

    def _find_existing_voice_id_by_name(self, voice_name: str) -> str:
        target = str(voice_name or "").strip()
        if not target:
            return ""
        for item in self._fetch_character_voices():
            if str(item.get("name") or "").strip() == target:
                return str(item.get("voice_id") or "").strip()
        return ""

    def _request_voice_design_preview(
        self,
        api_key: str,
        description: str,
        *,
        validation_text: str = "",
        target_age: str = "",
        seed_salt: str = "",
    ) -> tuple[str, dict[str, Any]]:
        query = urllib.parse.urlencode({"output_format": self.voice_design_output_format})
        url = f"{self.base_url.rstrip('/')}/text-to-voice/design?{query}"
        payload: dict[str, Any] = {
            "voice_description": description,
            "model_id": self.voice_design_model_id,
            "auto_generate_text": (
                False if validation_text else self.voice_design_auto_generate_text
            ),
            "should_enhance": self.voice_design_should_enhance,
        }
        if validation_text:
            payload["text"] = validation_text
        if self.voice_design_guidance_scale is not None:
            payload["guidance_scale"] = float(self.voice_design_guidance_scale)
        if self.voice_design_quality is not None:
            payload["quality"] = float(self.voice_design_quality)
        if self.voice_design_loudness is not None:
            payload["loudness"] = float(self.voice_design_loudness)
        if self.voice_design_seed is not None:
            base_seed = int(self.voice_design_seed)
            if seed_salt:
                digest = hashlib.sha1(
                    f"{base_seed}|{seed_salt}".encode("utf-8")
                ).hexdigest()
                payload["seed"] = int(digest[:8], 16) & 0x7FFFFFFF
            else:
                payload["seed"] = base_seed
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        data = json.loads(_read_elevenlabs_response_with_retry(
            request, timeout=min(self.timeout_seconds, 120)
        ).decode("utf-8"))
        previews = data.get("previews") if isinstance(data, dict) else []
        if not isinstance(previews, list):
            return "", {}
        if validation_text and target_age:
            return self._select_age_voice_preview(previews, target_age)
        if validation_text:
            return self._select_mandarin_voice_preview(
                previews,
                validation_text,
            )
        for preview in previews:
            if not isinstance(preview, dict):
                continue
            generated_voice_id = str(preview.get("generated_voice_id") or "").strip()
            if generated_voice_id:
                return generated_voice_id, {}
        return "", {}

    @staticmethod
    def _select_age_voice_preview(
        previews: list[Any],
        target_age: str,
    ) -> tuple[str, dict[str, Any]]:
        """Select age-extreme voices from equal-text previews, not arbitrarily first."""
        candidates: list[tuple[float, int, str]] = []
        for index, preview in enumerate(previews):
            if not isinstance(preview, dict):
                continue
            generated_voice_id = str(preview.get("generated_voice_id") or "").strip()
            if not generated_voice_id:
                continue
            try:
                duration = float(preview.get("duration_secs") or 0.0)
            except (TypeError, ValueError):
                duration = 0.0
            candidates.append((duration, index, generated_voice_id))
        if not candidates:
            return "", {}
        # Every candidate speaks exactly the same fixed text. Older voices are
        # selected for their slower mature articulation; child/teen voices use
        # the brisker candidate. This is a low-cost audible-age discriminator
        # and avoids three extra speech-recognition calls during planning.
        if target_age == "older-adult":
            duration, index, voice_id = max(candidates)
        else:
            duration, index, voice_id = min(candidates)
        return voice_id, {
            "voice_design_age_selection": {
                "target_age": target_age,
                "candidate_index": index,
                "candidate_count": len(candidates),
                "duration_seconds": duration,
                "selection": "longest_equal_text_preview"
                if target_age == "older-adult"
                else "shortest_equal_text_preview",
            }
        }

    def _select_mandarin_voice_preview(
        self,
        previews: list[Any],
        expected_text: str,
    ) -> tuple[str, dict[str, Any]]:
        """Choose the preview with the clearest standard-Mandarin transcript."""
        from shortdrama_pipeline.media.dialogue_qa import (
            evaluate_dialogue_transcript,
            transcribe_dialogue_clip,
        )

        ranked: list[tuple[float, float, int, str, dict[str, Any]]] = []
        with tempfile.TemporaryDirectory(prefix="shortdrama-mandarin-voice-") as temp_dir:
            for index, preview in enumerate(previews):
                if not isinstance(preview, dict):
                    continue
                generated_voice_id = str(preview.get("generated_voice_id") or "").strip()
                encoded = str(
                    preview.get("audio_base_64")
                    or preview.get("audio_base64")
                    or ""
                ).strip()
                if not generated_voice_id or not encoded:
                    continue
                candidate_path = Path(temp_dir) / f"candidate_{index:02d}.mp3"
                try:
                    candidate_path.write_bytes(base64.b64decode(encoded))
                    transcript = transcribe_dialogue_clip(
                        candidate_path,
                        api_key_env=self.api_key_env,
                        model_id="scribe_v1",
                        timeout_seconds=min(self.timeout_seconds, 120),
                    )
                    result = evaluate_dialogue_transcript([expected_text], transcript)
                except Exception as exc:
                    print(
                        f"[elevenlabs] Mandarin narrator preview QA failed for candidate "
                        f"{index + 1}: {_http_error_summary(exc)}",
                        flush=True,
                    )
                    continue
                wer_value = result.get("wer")
                wer = float(wer_value) if isinstance(wer_value, (int, float)) else 1.0
                probability = float(transcript.get("language_probability") or 0.0)
                language = str(transcript.get("language_code") or "").lower()
                language_penalty = 0.0 if language in {"zh", "zho", "cmn"} else 1.0
                ranked.append((language_penalty, wer, index, generated_voice_id, {
                    "voice_design_mandarin_qa": {
                        "status": (
                            "pass"
                            if language_penalty == 0.0
                            and probability >= 0.9
                            and wer <= self.voice_design_mandarin_max_wer
                            else "best_available"
                        ),
                        "candidate_index": index,
                        "candidate_count": len(previews),
                        "language_code": language,
                        "language_probability": probability,
                        "wer": wer,
                        "max_wer": self.voice_design_mandarin_max_wer,
                    }
                }))
        if not ranked:
            return "", {}
        _, _, _, generated_voice_id, validation = min(ranked)
        qa = validation.get("voice_design_mandarin_qa") or {}
        if qa.get("status") != "pass":
            return "", validation
        return generated_voice_id, validation

    def _create_designed_voice(
        self,
        api_key: str,
        voice_name: str,
        description: str,
        generated_voice_id: str,
    ) -> str:
        url = f"{self.base_url.rstrip('/')}/text-to-voice"
        payload = {
            "voice_name": voice_name,
            "voice_description": description,
            "generated_voice_id": generated_voice_id,
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "xi-api-key": api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        data = json.loads(_read_elevenlabs_response_with_retry(
            request, timeout=min(self.timeout_seconds, 120)
        ).decode("utf-8"))
        voice_id = str(data.get("voice_id") or "").strip() if isinstance(data, dict) else ""
        if voice_id:
            self._created_voice_ids.add(voice_id)
            created_voice = dict(data)
            created_voice.setdefault("name", voice_name)
            # Preserve exactly the brief actually submitted, including when
            # the API returns an empty/normalized description.
            created_voice["description"] = description
            with self._voice_catalog_lock:
                if self._fetched_character_voices is not None:
                    self._fetched_character_voices.append(created_voice)
                if self._fetched_character_voice_ids is not None:
                    self._fetched_character_voice_ids = _dedupe_voice_ids(
                        self._fetched_character_voice_ids + [voice_id]
                    )
        return voice_id

    def cleanup_created_voices(self) -> dict[str, Any]:
        """Delete only voices created by this provider instance."""
        targets = sorted(self._created_voice_ids)
        if not targets or not self.delete_created_voices_after_use:
            return {"requested": len(targets), "deleted": 0, "failures": []}
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            return {
                "requested": len(targets),
                "deleted": 0,
                "failures": [{"voice_id": voice_id, "error": "missing_api_key"} for voice_id in targets],
            }
        deleted: list[str] = []
        failures: list[dict[str, str]] = []
        for voice_id in targets:
            url = f"{self.base_url.rstrip('/')}/voices/{urllib.parse.quote(voice_id)}"
            request = urllib.request.Request(
                url,
                headers={"xi-api-key": api_key, "Accept": "application/json"},
                method="DELETE",
            )
            try:
                _read_elevenlabs_response_with_retry(
                    request, timeout=min(self.timeout_seconds, 30)
                )
                deleted.append(voice_id)
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    deleted.append(voice_id)
                else:
                    failures.append(
                        {"voice_id": voice_id, "error": _http_error_summary(error)}
                    )
            except Exception as error:  # pragma: no cover - operational guard
                failures.append(
                    {"voice_id": voice_id, "error": f"{type(error).__name__}: {error}"}
                )
        for voice_id in deleted:
            self._created_voice_ids.discard(voice_id)
            self._voice_design_validations.pop(voice_id, None)
        if deleted:
            with self._voice_catalog_lock:
                if self._fetched_character_voices is not None:
                    self._fetched_character_voices = [
                        item
                        for item in self._fetched_character_voices
                        if str(item.get("voice_id") or "").strip() not in deleted
                    ]
                if self._fetched_character_voice_ids is not None:
                    self._fetched_character_voice_ids = [
                        voice_id
                        for voice_id in self._fetched_character_voice_ids
                        if voice_id not in deleted
                    ]
        return {
            "requested": len(targets),
            "deleted": len(deleted),
            "failures": failures,
        }

    def _next_character_voice_id(self, pool: list[str]) -> str:
        if not pool:
            return self.default_voice_id
        used = set(self._speaker_voice_assignments.values())
        available = [voice_id for voice_id in pool if voice_id not in used]
        if available:
            return available[0]
        voice_id = pool[self._speaker_voice_cursor % len(pool)]
        self._speaker_voice_cursor += 1
        return voice_id

    def _fetch_character_voice_ids(self) -> list[str]:
        with self._voice_catalog_lock:
            if self._fetched_character_voice_ids is not None:
                return self._fetched_character_voice_ids
            self._fetched_character_voice_ids = [
                str(item.get("voice_id") or "").strip()
                for item in self._fetch_character_voices()
                if str(item.get("voice_id") or "").strip()
            ]
            return self._fetched_character_voice_ids

    def _voice_id_matches_casting(self, voice_id: str, descriptor: str) -> bool:
        """Verify explicit assignment or exact authored-brief provenance, not inferred traits."""
        target = str(voice_id or "").strip()
        if target in self._configured_voice_ids:
            return True
        from .voice_library import catalog_digest
        for selection in self._library_selections.values():
            if selection.get('voice_id') == target and selection.get('brief') == descriptor:
                return any(v.get('voice_id') == target and
                           catalog_digest(v) == selection.get('catalog_sha256')
                           for v in self._fetch_character_voices())
        return any(
            str(item.get("voice_id") or "").strip() == target
            and self._voice_description_matches_brief(item, descriptor)
            for item in self._fetch_character_voices()
        )



    def _fetch_character_voices(self) -> list[dict[str, Any]]:
        with self._voice_catalog_lock:
            return self._fetch_character_voices_unlocked()

    def _fetch_character_voices_unlocked(self) -> list[dict[str, Any]]:
        if self._fetched_character_voices is not None:
            return self._fetched_character_voices
        self._fetched_character_voices = []
        self._fetched_character_voice_ids = []
        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            if self.voice_selection_mode == 'library':
                self._fetched_character_voices = None
                raise VoiceReferenceUnavailableError({'provider': 'elevenlabs',
                    'reason': 'api_key_missing'})
            return self._fetched_character_voices
        url = f"{self.base_url.rstrip('/')}/voices"
        request = urllib.request.Request(
            url,
            headers={"xi-api-key": api_key},
            method="GET",
        )
        try:
            data = json.loads(_read_elevenlabs_response_with_retry(
                request, timeout=min(self.timeout_seconds, 30)
            ).decode("utf-8"))
        except Exception:
            if self.voice_selection_mode == 'library':
                self._fetched_character_voices = None
                raise VoiceReferenceUnavailableError({'provider': 'elevenlabs',
                    'reason': 'voice_library_catalog_unavailable'})
            return self._fetched_character_voices
        voices = data.get("voices") if isinstance(data, dict) else []
        if not isinstance(voices, list):
            if self.voice_selection_mode == 'library':
                self._fetched_character_voices = None
                raise VoiceReferenceUnavailableError({'provider': 'elevenlabs',
                    'reason': 'voice_library_invalid_catalog'})
            return self._fetched_character_voices
        fetched: list[dict[str, Any]] = []
        voice_ids: list[str] = []
        for item in voices:
            if not isinstance(item, dict):
                continue
            voice_id = str(item.get("voice_id") or "").strip()
            if not voice_id or voice_id == self.default_voice_id:
                continue
            fetched.append(item)
            voice_ids.append(voice_id)
        self._fetched_character_voices = fetched
        self._fetched_character_voice_ids = _dedupe_voice_ids(voice_ids)
        return self._fetched_character_voices

    def _prepare_text(self, text: str, metadata: dict[str, Any] | None = None) -> str:
        text = str(text or "").strip()
        metadata = metadata or {}
        speech_only = bool(metadata.get("speech_only", self.speech_only))
        if speech_only:
            if bool(metadata.get("allow_inline_speech_tags", False)):
                text = _filter_inline_speech_tags(text, self.allowed_speech_tags)
            else:
                text = _strip_inline_audio_tags(text)
        parts = []
        if self.text_prefix and not metadata.get("skip_text_prefix") and not _metadata_has_style_tags(metadata):
            parts.append(self.text_prefix)
        metadata_prefix = "" if metadata.get("skip_audio_tags") else self._metadata_prefix(
            metadata,
            speech_only=speech_only,
        )
        if metadata_prefix:
            parts.append(metadata_prefix)
        if text:
            parts.append(text)
        if self.text_suffix:
            parts.append(self.text_suffix)
        return " ".join(parts).strip()

    def _metadata_prefix(self, metadata: dict[str, Any], *, speech_only: bool = False) -> str:
        tags: list[str] = []
        narration_style = metadata.get("narration_style")
        if isinstance(narration_style, dict):
            tags.extend(_string_list(narration_style.get("base_tags")))
            tags.extend(_string_list(narration_style.get("tags")))
        if self.use_narration_delivery_tags:
            tags.extend(_string_list(metadata.get("narration_delivery")))
        tags.extend(_string_list(metadata.get("elevenlabs_tags")))
        if speech_only:
            tags = [_canonical_speech_tag(tag) for tag in tags]
            tags = [tag for tag in tags if _normalize_audio_tag(tag) in self.allowed_speech_tags]
        if not tags:
            return ""
        return " ".join(_format_audio_tag(tag) for tag in _dedupe_tags(tags))

    def _voice_settings_for_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        settings = dict(self.voice_settings)
        narration_style = metadata.get("narration_style")
        if not isinstance(narration_style, dict):
            return settings
        for key in ("stability", "similarity_boost", "style"):
            if key in narration_style:
                settings[key] = _clamp_float(narration_style.get(key), 0.0, 1.0, settings.get(key))
        if "speed" in narration_style:
            settings["speed"] = _clamp_float(narration_style.get("speed"), 0.7, 1.2, settings.get("speed"))
        if "use_speaker_boost" in narration_style:
            settings["use_speaker_boost"] = bool(narration_style.get("use_speaker_boost"))
        return settings


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _format_audio_tag(value: str) -> str:
    value = str(value or "").strip()
    if not value:
        return ""
    if value.startswith("[") and value.endswith("]"):
        return value
    return f"[{value}]"


def _normalize_audio_tag(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().strip("[]").strip()).casefold()


def _strip_inline_audio_tags(text: str) -> str:
    # Eleven v3 interprets bracketed English phrases as performative audio tags.
    # Narration text must remain speech-only; concrete sounds are mixed as SFX.
    cleaned = re.sub(r"\[\s*[A-Za-z][A-Za-z0-9 _,\-']{0,63}\s*\]", " ", str(text or ""))
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _filter_inline_speech_tags(text: str, allowed_tags: set[str]) -> str:
    """Preserve only allow-listed performative tags in a speech-only sample.

    Character voice references benefit from demonstrating audible range, but
    Eleven v3 also accepts non-speech tags such as laughter and sound effects.
    Keeping this filter at the provider boundary lets the reference use a few
    safe delivery turns without allowing accidental non-dialogue audio.
    """

    def replace(match: re.Match[str]) -> str:
        canonical = _canonical_speech_tag(match.group(1))
        if _normalize_audio_tag(canonical) not in allowed_tags:
            return " "
        return _format_audio_tag(canonical)

    cleaned = re.sub(
        r"\[\s*([A-Za-z][A-Za-z0-9 _,\-']{0,63})\s*\]",
        replace,
        str(text or ""),
    )
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


_DEFAULT_SPEECH_TAGS = [
    "analytical",
    "anticipatory",
    "calm",
    "cautious",
    "clear",
    "confident",
    "controlled",
    "conversational",
    "conversational storyteller",
    "curious",
    "decisive",
    "determined",
    "dramatic",
    "dry",
    "educational",
    "emotional",
    "emphatic",
    "excited",
    "explanatory",
    "firm",
    "focused",
    "gentle",
    "hopeful",
    "hushed",
    "low voice",
    "measured",
    "observant",
    "playful",
    "precise",
    "professional",
    "reflective",
    "regretful",
    "relieved",
    "restrained",
    "sad",
    "serious",
    "soft",
    "storyteller",
    "surprised",
    "suspenseful",
    "tense",
    "thoughtful",
    "triumphant",
    "urgent",
    "warm",
    "worried",
]

_SPEECH_TAG_ALIASES = {
    "amused": "playful",
    "bitter": "regretful",
    "blunt": "firm",
    "cheerful": "excited",
    "clipped": "precise",
    "competitive": "confident",
    "embarrassed": "cautious",
    "low": "low voice",
    "matter-of-fact": "measured",
    "quiet": "soft",
    "shaken": "worried",
    "shocked": "surprised",
    "smooth": "controlled",
    "stunned": "surprised",
    "teasing": "playful",
    "tight": "tense",
    "uneasy": "worried",
}


def _canonical_speech_tag(value: str) -> str:
    normalized = _normalize_audio_tag(value)
    return _SPEECH_TAG_ALIASES.get(normalized, str(value or "").strip())


def _dedupe_tags(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        tag = str(value or "").strip()
        if not tag:
            continue
        key = tag.strip("[]").strip().lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(tag)
    return result


def _metadata_has_style_tags(metadata: dict[str, Any]) -> bool:
    narration_style = metadata.get("narration_style")
    if not isinstance(narration_style, dict):
        return False
    return bool(_string_list(narration_style.get("base_tags")) or _string_list(narration_style.get("tags")))


def _voice_id_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = re.split(r"[,;\s]+", value)
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list):
        return []
    return _dedupe_voice_ids([str(item).strip() for item in value if str(item).strip()])


def _voice_id_groups(value: Any) -> dict[str, list[str]]:
    if not isinstance(value, dict):
        return {}
    groups: dict[str, list[str]] = {}
    for key, raw_items in value.items():
        group = _normalize_voice_key(key)
        if not group:
            continue
        groups[group] = _voice_id_list(raw_items)
    return groups


def _voice_design_name(
    speaker: str,
    voice: str,
    *,
    cache_variant: str = "",
) -> str:
    label = re.sub(r"\s+", " ", str(speaker or "character").strip())[:24] or "character"
    digest = hashlib.sha1(
        f"{speaker}\n{voice}\n{cache_variant}".encode("utf-8")
    ).hexdigest()[:10]
    return f"ShortDrama {label} {digest}"


def _default_narrator_voice_brief(language_code: str = "") -> str:
    language = str(language_code or "").strip().lower()
    if language.startswith("zh"):
        return (
            "用标准普通话讲述短剧的成年旁白声音，中低音区，温暖、有质感，不刻意苍老。"
            "语速利落自然，咬字清楚，停顿克制，句尾有落点；"
            "能自然表现悬念、着急、惊讶和温情，不持续喊叫。"
        )
    return (
        "An original short-drama storyteller with immediate dramatic presence; "
        "Warm adult low-mid register, textured and memorable; "
        "Brisk conversational pacing, crisp articulation, controlled pauses and strong sentence landings; "
        "Moves naturally from suspense and urgency to surprise, warmth and decisive payoff without constant shouting"
    )

def _voice_design_description(voice: str, language_code: str = "") -> str:
    """Send authored prose unchanged; language also travels in preview metadata.

    New plans supply voice_zh including the spoken language. Do not prepend an
    English header or reassemble a description from H3's English identity.
    language_code remains accepted for callers and legacy saved assignments.
    """
    brief = str(voice or "").strip()
    if not brief:
        raise ValueError("Voice Design requires an authored character voice description")
    if len(brief) > 1000:
        raise ValueError(
            "Authored Voice Design description exceeds 1000 characters; "
            "shorten the voice profile rather than truncating its casting facts"
        )
    return brief


def _voice_service_error_detail(exc: urllib.error.HTTPError) -> dict[str, Any]:
    """Preserve structured service details so classification cannot consume the evidence."""
    cached = getattr(exc, '_shortdrama_service_detail', None)
    if isinstance(cached, dict):
        return cached
    try:
        body = exc.read().decode('utf-8', errors='replace')
    except OSError:
        body = ''
    try:
        payload = json.loads(body)
        detail = payload.get('detail') if isinstance(payload, dict) else None
        result = detail if isinstance(detail, dict) else {'message': str(detail or '')}
    except ValueError:
        result = {'message': body[:500]}
    exc._shortdrama_service_detail = result
    return result


def _http_error_summary(exc: Exception) -> str:
    if not isinstance(exc, urllib.error.HTTPError):
        return str(exc)
    detail = _voice_service_error_detail(exc)
    body = str(detail.get('message') or detail.get('status') or '')
    body = re.sub(r"\s+", " ", body)[:500]
    suffix = f": {body}" if body else ""
    return f"HTTP {exc.code} {exc.reason}{suffix}"


def _dedupe_voice_ids(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        voice_id = str(value or "").strip()
        if not voice_id or voice_id in seen:
            continue
        seen.add(voice_id)
        result.append(voice_id)
    return result


def _normalize_voice_key(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "").strip().lower())


def _voice_group_env_name(group_name: str) -> str:
    safe = re.sub(r"[^A-Z0-9]+", "_", str(group_name or "").upper()).strip("_")
    return f"ELEVENLABS_{safe}_VOICE_IDS" if safe else "ELEVENLABS_CHARACTER_VOICE_IDS"



def _clamp_float(value: Any, minimum: float, maximum: float, fallback: Any = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        try:
            number = float(fallback)
        except (TypeError, ValueError):
            number = minimum
    return max(minimum, min(maximum, number))
