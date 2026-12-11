#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${SHORTDRAMA_ROOT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
ROOT_DIR="$(cd "$ROOT_DIR" && pwd)"
cd "$ROOT_DIR"

MODEL_ROOT="${SHORTDRAMA_MODEL_ROOT:-$ROOT_DIR/models}"
MODEL_DIR="${QWEN_IMAGE21_MODEL_DIR:-$MODEL_ROOT/Qwen-Image-2.1}"
RUNTIME_DIR="${QWEN_IMAGE21_RUNTIME_DIR:-$ROOT_DIR/third_party/qwen_image21_runtime}"
PROMPT_REWRITE_DIR="${QWEN_IMAGE21_PROMPT_REWRITE_DIR:-$ROOT_DIR/third_party/Qwen-Image-2.1/prompt_rewrite}"
PE_ENABLED="${QWEN_IMAGE21_PE_ENABLED:-1}"
PE_T2I_DIR="${QWEN_IMAGE21_PE_T2I_DIR:-$MODEL_ROOT/Qwen-Image-2.1-PE-T2I}"
PE_EDIT_DIR="${QWEN_IMAGE21_PE_EDIT_DIR:-$MODEL_ROOT/Qwen-Image-2.1-PE-I2I}"
PE_BACKEND="${QWEN_IMAGE21_PE_BACKEND:-sglang}"
PE_T2I_PORT="${QWEN_IMAGE21_PE_T2I_PORT:-18120}"
PE_EDIT_PORT="${QWEN_IMAGE21_PE_EDIT_PORT:-18121}"
# The enhancer only rewrites one image prompt at a time.  A smaller static KV
# pool leaves headroom for the second enhancer's cold load on both nodes while
# preserving the same model weights, prompts, and generated text.
PE_MEM_FRACTION="${QWEN_IMAGE21_PE_MEM_FRACTION:-0.18}"
PE_CONTEXT_LENGTH="${QWEN_IMAGE21_PE_CONTEXT_LENGTH:-65536}"
SERVICE_ROOT="${QWEN_IMAGE21_SERVICE_ROOT:-$ROOT_DIR/outputs/qwen_image21_local_service}"
WORKERS="${QWEN_IMAGE21_WORKERS:-4}"
CONTAINER_IMAGE="${QWEN_IMAGE21_CONTAINER_IMAGE:-$ROOT_DIR/containers/sglang-h3-71145ca-aarch64.sqsh}"
CONTAINER_MOUNTS="${QWEN_IMAGE21_CONTAINER_MOUNTS:-/lustre:/lustre}"

if [[ "$WORKERS" -ne 4 && "$WORKERS" -ne 8 ]]; then
  echo "Qwen image workers must be 4 (one node) or 8 (two nodes)." >&2
  exit 2
fi
NODES="$((WORKERS / 4))"
if [[ ! -f "$MODEL_DIR/model_index.json" ]]; then
  echo "Missing Qwen-Image 2.1 weights at $MODEL_DIR" >&2
  exit 3
fi
if [[ "$PE_ENABLED" == "1" ]]; then
  [[ -f "$PROMPT_REWRITE_DIR/pe_core.py" ]] || {
    echo "Missing official Qwen-Image 2.1 prompt rewrite code at $PROMPT_REWRITE_DIR" >&2
    exit 4
  }
  [[ -f "$PE_T2I_DIR/config.json" && -f "$PE_T2I_DIR/system_prompt.txt" ]] || {
    echo "Missing Qwen-Image 2.1 T2I prompt enhancer at $PE_T2I_DIR" >&2
    exit 5
  }
  [[ -f "$PE_EDIT_DIR/config.json" && -f "$PE_EDIT_DIR/system_prompt.txt" ]] || {
    echo "Missing Qwen-Image 2.1 I2I prompt enhancer at $PE_EDIT_DIR" >&2
    exit 6
  }
fi
mkdir -p "$SERVICE_ROOT"

if [[ "${1:-}" != "--inside-srun" ]]; then
  # The frontend commonly runs inside a small CPU allocation.  Submit a new
  # four-GPU allocation instead of accidentally creating a step in that job.
  unset SLURM_JOB_ID SLURM_JOBID SLURM_STEP_ID SLURM_STEPID
  SRUN_ACCOUNT_ARGS=()
  if [[ -n "${SLURM_ACCOUNT:-}" ]]; then
    SRUN_ACCOUNT_ARGS+=(--account="$SLURM_ACCOUNT")
  fi
  exec srun \
    "${SRUN_ACCOUNT_ARGS[@]}" \
    --partition="${SLURM_PARTITION:-batch}" \
    --qos="${SLURM_QOS:-interactive}" \
    --nodes="$NODES" --ntasks="$WORKERS" --ntasks-per-node=4 \
    --gres=gpu:4 --gpu-bind=single:1 --cpu-bind=none \
    --cpus-per-task="${QWEN_IMAGE21_CPUS_PER_TASK:-12}" --mem=0 \
    --time="${SLURM_TIME:-04:00:00}" --kill-on-bad-exit=1 \
    --container-image="$CONTAINER_IMAGE" \
    --container-mounts="$CONTAINER_MOUNTS" \
    --container-workdir="$ROOT_DIR" \
    --job-name=qwen-image21-4g \
    --output="$SERVICE_ROOT/slurm_%t.out" \
    --error="$SERVICE_ROOT/slurm_%t.err" \
    --export=ALL \
    "$0" --inside-srun
fi

WORKER_INDEX="${SLURM_PROCID:?}"
WORKER_LOCAL_INDEX="${SLURM_LOCALID:-$((WORKER_INDEX % 4))}"
WORKER_NODE_INDEX="${SLURM_NODEID:-$((WORKER_INDEX / 4))}"
SERVICE_DIR="$SERVICE_ROOT/worker_$(printf '%02d' "$WORKER_INDEX")"
mkdir -p "$SERVICE_DIR/requests" "$SERVICE_DIR/results"

export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1 DIFFUSERS_VERBOSITY=error TRANSFORMERS_VERBOSITY=error
export PYTHONPATH="$RUNTIME_DIR:$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}" NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-8}"

# Stagger each node's four ranks while allowing two-node cold loads to overlap.
sleep "$((WORKER_LOCAL_INDEX * 4 + WORKER_NODE_INDEX * 2))"
PE_ARGS=()
if [[ "$PE_ENABLED" == "1" ]]; then
  PE_ARGS+=(
    --prompt-rewrite-dir "$PROMPT_REWRITE_DIR"
    --pe-t2i-path "$PE_T2I_DIR"
    --pe-edit-path "$PE_EDIT_DIR"
  )
  if [[ "$PE_BACKEND" == "sglang" ]]; then
    # Enhancers listen on loopback, so every node owns a local pair.  They
    # share GPU 0/1 with the image workers and do not request extra cards.
    if [[ "$WORKER_LOCAL_INDEX" == "0" ]]; then
      env PYTHONPATH="$ROOT_DIR" python -m sglang.launch_server \
        --model-path "$PE_T2I_DIR" \
        --served-model-name Qwen-Image-2.1-PE-T2I \
        --host 127.0.0.1 --port "$PE_T2I_PORT" \
        --context-length "$PE_CONTEXT_LENGTH" \
        --mem-fraction-static "$PE_MEM_FRACTION" \
        --max-running-requests 8 \
        --reasoning-parser qwen3 \
        >"$SERVICE_ROOT/prompt_enhancer_t2i_node_${WORKER_NODE_INDEX}.log" 2>&1 &
    elif [[ "$WORKER_LOCAL_INDEX" == "1" ]]; then
      # Loading both large PE checkpoints at once can briefly exceed host
      # memory even though their steady state fits.  Serialize only the cold
      # load: the edit enhancer starts as soon as T2I reports healthy, while
      # all four image workers still run concurrently afterwards.
      t2i_ready=0
      for _ in $(seq 1 600); do
        if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PE_T2I_PORT}/health', timeout=2).read()" >/dev/null 2>&1; then
          t2i_ready=1
          break
        fi
        sleep 2
      done
      [[ "$t2i_ready" == "1" ]] || {
        echo "T2I prompt enhancer did not become ready before edit startup" >&2
        exit 7
      }
      env PYTHONPATH="$ROOT_DIR" python -m sglang.launch_server \
        --model-path "$PE_EDIT_DIR" \
        --served-model-name Qwen-Image-2.1-PE-I2I \
        --host 127.0.0.1 --port "$PE_EDIT_PORT" \
        --context-length "$PE_CONTEXT_LENGTH" \
        --mem-fraction-static "$PE_MEM_FRACTION" \
        --max-running-requests 8 \
        --reasoning-parser qwen3 \
        >"$SERVICE_ROOT/prompt_enhancer_edit_node_${WORKER_NODE_INDEX}.log" 2>&1 &
    fi

    for port in "$PE_T2I_PORT" "$PE_EDIT_PORT"; do
      ready=0
      for _ in $(seq 1 600); do
        if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${port}/health', timeout=2).read()" >/dev/null 2>&1; then
          ready=1
          break
        fi
        sleep 2
      done
      [[ "$ready" == "1" ]] || {
        echo "Prompt enhancer service on port $port did not become ready" >&2
        exit 7
      }
    done
    PE_ARGS+=(
      --pe-t2i-url "http://127.0.0.1:$PE_T2I_PORT"
      --pe-edit-url "http://127.0.0.1:$PE_EDIT_PORT"
    )
  fi
fi

exec python scripts/workers/qwen_image21_worker.py \
  --model-path "$MODEL_DIR" \
  --runtime-dir "$RUNTIME_DIR" \
  --service-dir "$SERVICE_DIR" \
  --worker-index "$WORKER_INDEX" \
  "${PE_ARGS[@]}"
