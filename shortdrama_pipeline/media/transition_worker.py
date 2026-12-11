from __future__ import annotations

import argparse
import os
from pathlib import Path

from shortdrama_pipeline.core.io_utils import read_json, write_json
from shortdrama_pipeline.providers.local import FFmpegVideoJoiner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render a duration-aware transition tree inside one CPU allocation."
    )
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    request = read_json(args.request)
    os.environ["SHORTDRAMA_CPU_ALLOCATION_ACTIVE"] = "1"
    joiner = FFmpegVideoJoiner(request["config"])
    result = joiner._concat_with_transitions_batched(
        str(request["ffmpeg_exe"]),
        [Path(value) for value in request["video_paths"]],
        Path(request["output_path"]),
        metadata=request.get("metadata") if isinstance(request.get("metadata"), dict) else {},
    )
    write_json(Path(request["result_path"]), result.to_dict())


if __name__ == "__main__":
    main()
