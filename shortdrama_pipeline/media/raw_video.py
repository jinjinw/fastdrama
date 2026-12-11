"""Immutable model-output evidence, before subtitles or other clip processing."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import uuid

from shortdrama_pipeline.core.io_utils import ensure_dir, write_json
from shortdrama_pipeline.production.media_utils import _safe_filename


def archive_raw_video(source: Path, run_dir: Path, shot_id: str, *,
                      generation_attempt: int, seed_offset: int) -> dict:
    """Copy exact bytes, not a hardlink that a later in-place write can alter."""
    source=Path(source)
    if not source.is_file() or source.stat().st_size <= 0:
        raise ValueError(f'Cannot archive an empty model video: {source}')
    folder=ensure_dir(Path(run_dir)/'qa/clips/raw')
    output=folder/f'{_safe_filename(shot_id)}.attempt_{generation_attempt+1:02d}.{uuid.uuid4().hex[:12]}{source.suffix}'
    temporary=None
    digest=hashlib.sha256()
    size=0
    try:
        with tempfile.NamedTemporaryFile(prefix='.raw-',dir=folder,delete=False) as target:
            temporary=Path(target.name)
            with source.open('rb') as data:
                while chunk:=data.read(1024*1024):
                    target.write(chunk);digest.update(chunk);size+=len(chunk)
            target.flush();os.fsync(target.fileno())
        os.replace(temporary,output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    record={'source':str(source),'path':str(output),'sha256':digest.hexdigest(),
            'bytes':size,'shot_id':shot_id,'generation_attempt':generation_attempt,
            'seed_offset':seed_offset,'stage':'raw_model_output_before_postprocessing'}
    write_json(output.with_suffix(output.suffix+'.json'),record)
    return record
