#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_ROOT="${SHORTDRAMA_MODEL_ROOT:-$ROOT_DIR/models}"
HF_CLI="${HF_CLI:-$ROOT_DIR/.venv/bin/hf}"

if [[ "${MINIMAX_H3_AUTHORIZED:-0}" != "1" ]]; then
  echo "MiniMax-H3 license acceptance is required before downloading model files." >&2
  echo "Review https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE" >&2
  echo "Then rerun with MINIMAX_H3_AUTHORIZED=1." >&2
  exit 1
fi

if [[ ! -x "$HF_CLI" ]]; then
  echo "Missing Hugging Face CLI: $HF_CLI" >&2
  exit 2
fi

mkdir -p "$MODEL_ROOT"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"

# Revisions are deliberately pinned. Updating a revision is a correctness change,
# not a routine cache refresh.
"$HF_CLI" download MiniMaxAI/MiniMax-H3 \
  --revision bfc8ed0353f5a9733be73e6b2c98ec0948195b86 \
  --include 'Ref2VA/*' \
  --local-dir "$MODEL_ROOT/MiniMax-H3"

"$HF_CLI" download lightx2v/Minimax-h3-Turbo \
  --revision 2f015e66b37c585cea9dc4ae6f1850ea8788e742 \
  --include minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors \
  --include minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors \
  --local-dir "$MODEL_ROOT/Minimax-h3-Turbo"

"$HF_CLI" download alibaba-pai/MiniMax-H3-Acc-LoRAs \
  --revision 335001fb9e5455d68a0caa18ec2e319072150328 \
  --include MiniMax-H3-Ref2VA-Acc-8Step.safetensors \
  --local-dir "$MODEL_ROOT/MiniMax-H3-Acc-LoRAs"

test -f "$MODEL_ROOT/MiniMax-H3/Ref2VA/model_index.json"
test -f "$MODEL_ROOT/Minimax-h3-Turbo/minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors"
test -f "$MODEL_ROOT/Minimax-h3-Turbo/minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors"
test -f "$MODEL_ROOT/MiniMax-H3-Acc-LoRAs/MiniMax-H3-Ref2VA-Acc-8Step.safetensors"

echo "GB200 model assets downloaded and verified under $MODEL_ROOT"
