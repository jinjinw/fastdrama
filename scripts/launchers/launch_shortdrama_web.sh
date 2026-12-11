#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

# Local files keep credentials out of commands and browser storage. Explicitly
# exported shell variables remain authoritative; api.env overrides .env.
declare -A SHORTDRAMA_EXPLICIT_ENV=()
while IFS= read -r key; do
  SHORTDRAMA_EXPLICIT_ENV["$key"]="${!key}"
done < <(compgen -e)
for env_file in "$ROOT_DIR/.env" "$ROOT_DIR/api.env"; do
  if [[ -f "$env_file" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$env_file"
    set +a
  fi
done
for key in "${!SHORTDRAMA_EXPLICIT_ENV[@]}"; do
  export "$key=${SHORTDRAMA_EXPLICIT_ENV[$key]}"
done

# A long-lived web service may be started from an interactive Slurm shell.  Do
# not let its child `srun` calls inherit that shell's allocation: otherwise
# CPU rendering/QA steps are submitted as nested job steps and can wait forever
# when the parent step already owns every allocated CPU.  Keep only the cluster
# discovery/auth variables needed to submit fresh jobs.  Operators can opt out
# for an intentionally allocation-bound deployment.
if [[ "${SHORTDRAMA_PRESERVE_SLURM_JOB_ENV:-0}" != "1" ]]; then
  while IFS= read -r key; do
    case "$key" in
      SLURM_CONF|SLURM_CLUSTER_NAME|SLURM_BROKER_TOKEN|SLURM_JWT)
        ;;
      *)
        unset "$key"
        ;;
    esac
  done < <(compgen -e | grep '^SLURM_' || true)
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18761}"
TOKEN="${SHORTDRAMA_UI_TOKEN:-}"
LOG_FILE="${SHORTDRAMA_WEB_LOG:-logs/shortdrama_web_${PORT}.log}"
FFMPEG_BIN_DIR="${SHORTDRAMA_FFMPEG_BIN:-}"
export MINIMAX_H3_AUTHORIZED="${MINIMAX_H3_AUTHORIZED:-0}"

if [[ -z "$TOKEN" ]]; then
  echo "SHORTDRAMA_UI_TOKEN is required; set it in api.env or the environment." >&2
  exit 2
fi

if [[ -n "$FFMPEG_BIN_DIR" && -x "$FFMPEG_BIN_DIR/ffmpeg" ]]; then
  export PATH="$FFMPEG_BIN_DIR:$PATH"
fi

PYTHON_BIN="${SHORTDRAMA_PYTHON:-$ROOT_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found at $PYTHON_BIN; create .venv or set SHORTDRAMA_PYTHON." >&2
  exit 2
fi

mkdir -p "$(dirname "$LOG_FILE")"

{
  echo "==== $(date -Is) starting ShortDrama web ===="
  echo "cwd=$ROOT_DIR"
  echo "host=$HOST port=$PORT"
  echo "log=$LOG_FILE"
  exec "$PYTHON_BIN" -u -m shortdrama_pipeline.app.server \
    --host "$HOST" \
    --port "$PORT" \
    --token "$TOKEN"
} >> "$LOG_FILE" 2>&1
