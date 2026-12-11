"""Keep assessed native videos and restore one coherent result after QA retries."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import shutil
import subprocess
from typing import Any
import uuid

from shortdrama_pipeline.core.io_utils import ensure_dir, write_json
from shortdrama_pipeline.providers.base import AssetResult
from .dialogue import _dialogue_qa_candidate_rank, _dialogue_qa_soft_failure_only
from .media_utils import _looks_like_video_file


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class NativeDialogueCandidates:
    """Candidates belong to this operation, never an unrelated earlier render."""

    SIDECARS = (
        '.prompt.txt', '.director.prompt.txt', '.pre-context-ir.prompt.txt',
        '.gpt-context-ir.prompt.txt', '.gpt-context-ir.request.json',
        '.gpt-context-ir.response.json', '.gpt-context-ir.cache.json',
        '.context-ir.json', '.prompt-compiler.json', '.job.json', '.timing.json', '.request.json',
    )

    def __init__(self, run_dir: Path | None, clip_path: Path, *, config: dict[str, Any],
                 review_kind: str = "dialogue"):
        if review_kind not in {"dialogue", "identity"}:
            raise ValueError("Unknown native video review kind")
        self.review_kind = review_kind
        self.clip_path = Path(clip_path)
        root = (Path(run_dir) / f'qa/{review_kind}_candidates' if run_dir is not None
                else self.clip_path.parent / f'.{review_kind}_candidates')
        self.folder = root / self.clip_path.stem / uuid.uuid4().hex[:12]
        self.config = config
        self.candidates: list[dict[str, Any]] = []
        self.excluded: list[dict[str, Any]] = []

    def record(self, result: AssetResult, *, attempt: int, qa: dict[str, Any],
               transcript: dict[str, Any], cues: list[dict[str, Any]]) -> None:
        if not _looks_like_video_file(Path(result.path)):
            self.excluded.append({'attempt': attempt, 'reason': 'missing_or_invalid_video_header'})
            return
        folder = ensure_dir(self.folder / f'attempt_{attempt:02d}')
        video = folder / self.clip_path.name
        # A copy is intentional: subtitle/output tools may modify their input.
        shutil.copy2(result.path, video)
        digest = _sha256(video)
        sidecars = []
        for suffix in self.SIDECARS:
            source = Path(str(self.clip_path) + suffix)
            if source.is_file():
                shutil.copy2(source, folder / source.name)
                sidecars.append(suffix)
        candidate = {'attempt': attempt, 'path': str(video), 'sha256': digest,
                     'qa': copy.deepcopy(qa), 'transcript': copy.deepcopy(transcript),
                     'cues': copy.deepcopy(cues), 'metadata': copy.deepcopy(result.metadata),
                     'sidecars': sidecars}
        self.candidates.append(candidate)
        write_json(folder / 'candidate.json', candidate)

    def _decode(self, path: Path) -> bool:
        from shortdrama_pipeline.media.clip_visual_qa import _run
        from shortdrama_pipeline.providers.local import _ffmpeg_executable

        ffmpeg = _ffmpeg_executable(self.config)
        if not ffmpeg or not _looks_like_video_file(path):
            return False
        try:
            decoded = _run([ffmpeg, '-nostdin', '-hide_banner', '-v', 'error', '-xerror',
                            '-threads', '1', '-i', str(path), '-map', '0:v:0', '-map', '0:a:0',
                            '-threads', '1', '-f', 'null', '-'], timeout=20,
                           srun_config=self.config.get('srun'))
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            return False
        return decoded.returncode == 0

    def restore_best(
        self, result: AssetResult, *, attempts: int, allow_content_warning: bool,
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]] | None:
        """Return the least-failing decodable candidate, not a fabricated pass."""
        rank = (_dialogue_qa_candidate_rank if self.review_kind == 'dialogue' else
                lambda qa: (qa.get('status') == 'pass', float(qa.get('score') or 0)))
        ranked = sorted(self.candidates, key=lambda row: rank(row['qa']), reverse=True)
        for candidate in ranked:
            qa = candidate['qa']
            if (not allow_content_warning and qa.get('status') != 'pass'
                    and not (self.review_kind == 'dialogue'
                             and _dialogue_qa_soft_failure_only(qa.get('issues', [])))):
                continue
            video = Path(candidate['path'])
            if not self._decode(video):
                self.excluded.append({'attempt': candidate['attempt'], 'reason': 'audio_video_decode_failed'})
                continue
            if _sha256(video) != candidate['sha256']:
                self.excluded.append({'attempt': candidate['attempt'], 'reason': 'candidate_bytes_changed'})
                continue
            shutil.copy2(video, result.path)
            for suffix in self.SIDECARS:
                target = Path(str(self.clip_path) + suffix)
                if suffix in candidate['sidecars']:
                    shutil.copy2(video.parent / target.name, target)
                else:
                    target.unlink(missing_ok=True)
            selected = {**copy.deepcopy(qa), 'accepted_with_warning': True,
                        'acceptance': 'quality_warning', 'terminal_failure': False,
                        'retry_exhausted': True, 'selected_attempt': candidate['attempt'],
                        'generation_attempts': attempts, 'candidate_count': len(self.candidates),
                        'selected_video_path': str(video), 'selected_video_sha256': candidate['sha256'],
                        'restored_better_attempt': candidate['attempt'] != attempts,
                        'selection_policy': ('qa_status_then_completeness_then_word_error_then_dynamics'
                                             if self.review_kind == 'dialogue' else 'qa_status_then_visual_score')}
            write_json(Path(str(self.clip_path) + f'.{self.review_kind}-qa.json'), selected)
            write_json(self.folder / 'selection.json', {'selected': selected, 'excluded': self.excluded})
            result.metadata = copy.deepcopy(candidate['metadata'])
            result.metadata[f'{self.review_kind}_qa'] = selected
            print(f"[{self.review_kind}-warning] {self.clip_path.stem}: selected native attempt "
                  f"{candidate['attempt']}/{attempts}; retained QA issues: {', '.join(selected.get('issues', []))}",
                  flush=True)
            return selected, copy.deepcopy(candidate['transcript']), copy.deepcopy(candidate['cues'])
        if self.candidates or self.excluded:
            write_json(self.folder / 'selection.json', {'selected': None, 'excluded': self.excluded,
                       'reason': 'no_decodable_candidate_allowed_by_policy'})
        return None
