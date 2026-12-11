#!/usr/bin/env bash
set -euo pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT_DIR="${SHORTDRAMA_ROOT_DIR:-${SLURM_SUBMIT_DIR:-$SCRIPT_ROOT}}"
ROOT_DIR="$(cd "$ROOT_DIR" && pwd)"
MODEL_DIR="${MINIMAX_H3_MODEL_DIR:-${SHORTDRAMA_MODEL_ROOT:-$ROOT_DIR/models}/MiniMax-H3}"
PID_FILE="$ROOT_DIR/run/minimax_h3_diffusers_download/download.pid"

mkdir -p "$(dirname "$PID_FILE")"
printf '%s\n' "$$" > "$PID_FILE"
export TERM=dumb NO_COLOR=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1

echo "download_started=$(date -Is) host=$(hostname) pid=$$"
"$ROOT_DIR/.venv/bin/python" -u - <<PY
from huggingface_hub import snapshot_download

result = snapshot_download(
    repo_id="MiniMaxAI/MiniMax-H3",
    local_dir="$MODEL_DIR",
    allow_patterns=[
        "modular_model_index.json",
        "transformer_ref/*",
        "vae/*",
        "audio_vae/*",
        "scheduler/*",
        "audio_scheduler/*",
    ],
    max_workers=4,
)
print(f"download_complete={result}", flush=True)
PY
echo "download_exit_code=0 finished=$(date -Is)"
