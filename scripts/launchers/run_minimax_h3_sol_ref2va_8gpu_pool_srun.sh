#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${SHORTDRAMA_ROOT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
ROOT_DIR="$(cd "$ROOT_DIR" && pwd)"
cd "$ROOT_DIR"

MODEL_ROOT="${SHORTDRAMA_MODEL_ROOT:-$ROOT_DIR/models}"
MODEL_DIR="${MINIMAX_H3_MODEL_DIR:-$MODEL_ROOT/MiniMax-H3}"
H3_ENV="${MINIMAX_H3_ENV:-$ROOT_DIR/.venv-minimax-h3-gb200}"
SERVICE_ROOT="${MINIMAX_H3_SOL_SERVICE_ROOT:-$ROOT_DIR/outputs/minimax_h3_sol_ref2va_8gpu_pool}"
CONTAINER_IMAGE="${MINIMAX_H3_CONTAINER_IMAGE:-$ROOT_DIR/containers/sglang-h3-71145ca-aarch64.sqsh}"
CONTAINER_MOUNTS="${MINIMAX_H3_CONTAINER_MOUNTS:-/lustre:/lustre}"
NODES="${SLURM_NODES:-${H3_SLURM_NODES:-2}}"
TASKS_PER_NODE="${H3_SLURM_TASKS_PER_NODE:-4}"
CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-${H3_SLURM_CPUS_PER_TASK:-16}}"
# Separate allocations can share a physical host. A fixed rendezvous port
# collides with another job even when GPUs are allocated correctly. All ranks
# in the allocated job compute the same default; explicit overrides still win.
MASTER_PORT="${MINIMAX_H3_MASTER_PORT_BASE:-$((20000 + ${SLURM_JOB_ID:-0} % 20000))}"

if [[ "${MINIMAX_H3_AUTHORIZED:-}" != "1" ]]; then
  echo "Set MINIMAX_H3_AUTHORIZED=1 after confirming MiniMax authorization." >&2
  exit 2
fi
if [[ "$NODES" -ne 2 || "$TASKS_PER_NODE" -ne 4 ]]; then
  echo "The Ulysses8 worker requires two nodes and four ranks per node." >&2
  exit 3
fi
mkdir -p "$SERVICE_ROOT/worker_00"

if [[ "${1:-}" != "--inside-srun" ]]; then
  # A per-task GPU environment variable is itself an srun allocation option,
  # even though this launcher explicitly requests four GPUs per node below.
  # Use the per-node request on clusters that disallow job-scoped GPU TRES.
  unset SLURM_GPUS_PER_TASK
  rm -f "$SERVICE_ROOT/worker_00/master_addr"
  SRUN_EXCLUDE_ARGS=()
  EXCLUDE_NODES="${SLURM_EXCLUDE:-}"
  if [[ -z "$EXCLUDE_NODES" && -s "$SERVICE_ROOT/exclude_nodes" ]]; then
    read -r EXCLUDE_NODES <"$SERVICE_ROOT/exclude_nodes"
  fi
  if [[ -n "$EXCLUDE_NODES" ]]; then
    SRUN_EXCLUDE_ARGS+=(--exclude="$EXCLUDE_NODES")
  fi
  SRUN_ACCOUNT_ARGS=()
  if [[ -n "${SLURM_ACCOUNT:-}" ]]; then
    SRUN_ACCOUNT_ARGS+=(--account="$SLURM_ACCOUNT")
  fi
  exec srun \
    "${SRUN_ACCOUNT_ARGS[@]}" \
    --partition="${SLURM_PARTITION:-batch}" \
    --qos="${SLURM_QOS:-interactive}" \
    --nodes=2 --ntasks=8 --ntasks-per-node=4 \
    --gres=gpu:4 --gpu-bind=single:1 --cpu-bind=none \
    --cpus-per-task="$CPUS_PER_TASK" --mem=0 \
    --time="${SLURM_TIME:-04:00:00}" --kill-on-bad-exit=1 \
    "${SRUN_EXCLUDE_ARGS[@]}" \
    --container-image="$CONTAINER_IMAGE" \
    --container-mounts="$CONTAINER_MOUNTS" \
    --container-workdir="$ROOT_DIR" \
    --job-name=h3-sol-ref2va-8g \
    --output="$SERVICE_ROOT/slurm_%t.out" \
    --error="$SERVICE_ROOT/slurm_%t.err" \
    --export=ALL \
    "$0" --inside-srun
fi

MASTER_ADDR_FILE="$SERVICE_ROOT/worker_00/master_addr"
if [[ "${SLURM_PROCID:?}" == "0" ]]; then
  hostname -s >"${MASTER_ADDR_FILE}.tmp"
  mv "${MASTER_ADDR_FILE}.tmp" "$MASTER_ADDR_FILE"
fi
deadline=$((SECONDS + 120))
while [[ ! -s "$MASTER_ADDR_FILE" ]]; do
  if (( SECONDS >= deadline )); then
    echo "Timed out waiting for rank 0 to publish the master address." >&2
    exit 4
  fi
  sleep 1
done
read -r MASTER_ADDR <"$MASTER_ADDR_FILE"
export MASTER_ADDR MASTER_PORT
export RANK="${SLURM_PROCID:?}" LOCAL_RANK=0 WORLD_SIZE=8
export H3_ALLOW_EXPERIMENTAL_TOPOLOGY=1
export H3_EXPERIMENTAL_NUM_GPUS=8 H3_EXPERIMENTAL_ULYSSES_DEGREE=8
export H3_NUM_GPUS=8 H3_TP_SIZE=1 H3_ULYSSES_DEGREE=8
export H3_SOL_PROFILE="${H3_SOL_PROFILE:-pdd8_sol_tau1_nosink}"
export H3_ENCODER_PARALLEL="${H3_ENCODER_PARALLEL:-fold}"
export H3_TEXT_ATTENTION_BACKEND="${H3_TEXT_ATTENTION_BACKEND:-torch_sdpa}"
export H3_REQUEST_EPOCH_FILE="$SERVICE_ROOT/worker_00/request_epoch.txt"
export H3_SOL_EVENT_LOG="$SERVICE_ROOT/worker_00/sol_events_rank{rank}.jsonl"
export PYTHONPATH="$ROOT_DIR/third_party/Sana-sol-engine/techniques/sparse_backends:$ROOT_DIR/third_party/Sana-sol-engine:$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 SGLANG_BUILD_RUST_EXTS=none
export SOL_ATTN_STRICT=1 TORCH_CUDA_ARCH_LIST=10.0
export SOL_ATTN_PREPROCESS_AUTOTUNE_BY_TOKEN="${SOL_ATTN_PREPROCESS_AUTOTUNE_BY_TOKEN:-0}"
export H3_ASYNC_VIDEO_SAVE="${H3_ASYNC_VIDEO_SAVE:-1}"
# The encoder is already asynchronous and nice'd below.  Delaying it by three
# seconds made each completed clip appear three seconds later without reducing
# GPU work, so start it immediately by default.
export H3_ASYNC_VIDEO_DELAY_SECONDS="${H3_ASYNC_VIDEO_DELAY_SECONDS:-0.0}"
export H3_ASYNC_VIDEO_NICE="${H3_ASYNC_VIDEO_NICE:-10}"
export H3_ASYNC_VIDEO_CPU_RESERVE="${H3_ASYNC_VIDEO_CPU_RESERVE:-0}"
export SGLANG_DISABLE_MINIMAX_H3_FUSED_QKNORM=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8

# Never compile Triton kernels through Lustre. A stale shared-cache handle on
# one rank leaves the other seven ranks blocked in the next collective.
H3_RANK_CACHE_ROOT="${H3_LOCAL_COMPILE_CACHE_ROOT:-/tmp}/shortdrama-h3-${SLURM_JOB_ID}-${SLURM_PROCID}"
mkdir -p "$H3_RANK_CACHE_ROOT/triton" "$H3_RANK_CACHE_ROOT/torchinductor"
export TRITON_CACHE_DIR="$H3_RANK_CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$H3_RANK_CACHE_ROOT/torchinductor"

exec "$H3_ENV/bin/python" scripts/workers/minimax_h3_sol_ref2va_8gpu_worker.py \
  --model-path "$MODEL_DIR" \
  --service-dir "$SERVICE_ROOT/worker_00" \
  --worker-index 0 \
  --master-port "$MASTER_PORT"
