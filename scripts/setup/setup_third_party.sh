#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
THIRD_PARTY_DIR="${SHORTDRAMA_THIRD_PARTY_DIR:-$ROOT_DIR/third_party}"
COMPONENT="${1:-all}"

SANA_REPOSITORY="${SANA_SOL_ENGINE_REPOSITORY:-https://github.com/NVlabs/Sana.git}"
SANA_REVISION="${SANA_SOL_ENGINE_REVISION:-801f04055badca8cc1f3644e973188068f14ad98}"
QWEN_REPOSITORY="${QWEN_IMAGE21_REPOSITORY:-https://github.com/QwenLM/Qwen-Image-2.1.git}"
QWEN_REVISION="${QWEN_IMAGE21_REVISION:-fb7ae1d1f9611cd91524d03c53c5246b36ac8577}"
MINIMAX_H3_REVISION="d21241f0a4b3acbb34c97dae47fa417b7065e438"
MINIMAX_H3_SKILL_BASE_URL="https://raw.githubusercontent.com/MiniMax-AI/MiniMax-H3/$MINIMAX_H3_REVISION/skills/h3-prompt-writing"
DIFFUSERS_REVISION="${QWEN_IMAGE21_DIFFUSERS_REVISION:-8b3c707ebd3ec4881f4190cf42931da07eaf3b65}"
RUNTIME_PYTHON="${QWEN_IMAGE21_SETUP_PYTHON:-$ROOT_DIR/.venv/bin/python}"
SANA_REF2VA_PATCH="$ROOT_DIR/scripts/setup/sana_ref2va_runtime.patch"

case "$COMPONENT" in
  all|h3|qwen) ;;
  *)
    echo "usage: $0 [all|h3|qwen]" >&2
    exit 2
    ;;
esac

command -v git >/dev/null 2>&1 || {
  echo "git is required to prepare third-party sources" >&2
  exit 3
}
mkdir -p "$THIRD_PARTY_DIR"

download_verified_file() {
  local name="$1"
  local url="$2"
  local destination="$3"
  local expected_sha256="$4"
  local actual

  if [[ -f "$destination" ]]; then
    actual="$(sha256sum "$destination" | awk '{print $1}')"
    if [[ "$actual" == "$expected_sha256" ]]; then
      echo "$name already present and verified"
      return
    fi
    echo "$name exists but does not match the pinned checksum: $destination" >&2
    exit 4
  fi
  mkdir -p "$(dirname "$destination")"
  local temporary="${destination}.download.$$"
  curl --fail --location --silent --show-error --max-time 120 \
    "$url" -o "$temporary"
  actual="$(sha256sum "$temporary" | awk '{print $1}')"
  if [[ "$actual" != "$expected_sha256" ]]; then
    echo "$name checksum mismatch: expected $expected_sha256, got $actual" >&2
    exit 5
  fi
  mv "$temporary" "$destination"
  echo "$name downloaded and verified"
}

checkout_pinned_repository() {
  local name="$1"
  local repository="$2"
  local revision="$3"
  local destination="$4"
  local allow_local_patch="${5:-0}"

  if [[ -e "$destination" && ! -d "$destination/.git" ]]; then
    echo "$name exists but is not a Git checkout: $destination" >&2
    exit 4
  fi
  if [[ -e "$destination" ]]; then
    local existing
    existing="$(git -C "$destination" rev-parse HEAD)"
    if [[ "$existing" != "$revision" ]]; then
      echo "$name is already checked out at $existing" >&2
      echo "expected $revision; move the existing directory and run this installer again" >&2
      exit 5
    fi
    if [[ "$allow_local_patch" != "1" && -n "$(git -C "$destination" status --short)" ]]; then
      echo "$name checkout contains local changes: $destination" >&2
      exit 6
    fi
  else
    git clone --filter=blob:none --no-checkout "$repository" "$destination"
    git -C "$destination" fetch --depth=1 origin "$revision"
    git -C "$destination" checkout --detach "$revision"
  fi
  local actual
  actual="$(git -C "$destination" rev-parse HEAD)"
  [[ "$actual" == "$revision" ]] || {
    echo "$name revision mismatch: expected $revision, got $actual" >&2
    exit 7
  }
  echo "$name ready at $actual"
}

if [[ "$COMPONENT" == "all" || "$COMPONENT" == "h3" ]]; then
  if [[ "${MINIMAX_H3_AUTHORIZED:-0}" != "1" ]]; then
    echo "MiniMax-H3 license acceptance is required before installing H3 components." >&2
    echo "Review https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE" >&2
    echo "Then rerun with MINIMAX_H3_AUTHORIZED=1." >&2
    exit 8
  fi
  command -v curl >/dev/null 2>&1 || {
    echo "curl is required to download the official MiniMax-H3 prompt skill" >&2
    exit 8
  }
  command -v sha256sum >/dev/null 2>&1 || {
    echo "sha256sum is required to verify downloaded upstream files" >&2
    exit 8
  }
  OFFICIAL_SKILL_DIR="$THIRD_PARTY_DIR/MiniMax-H3/skills/h3-prompt-writing"
  download_verified_file \
    "MiniMax H3 prompt skill" \
    "$MINIMAX_H3_SKILL_BASE_URL/SKILL.md" \
    "$OFFICIAL_SKILL_DIR/SKILL.md" \
    "a7000443588ca3f145e3b3fd8900f14e0325dc460bd811268fac89a9dc8e56d0"
  download_verified_file \
    "MiniMax H3 OpenAI skill metadata" \
    "$MINIMAX_H3_SKILL_BASE_URL/agents/openai.yaml" \
    "$OFFICIAL_SKILL_DIR/agents/openai.yaml" \
    "7770c9d784b7251ab882ee29a738219a3f01811e57ba7fc7822fa83eb8438c1a"
  download_verified_file \
    "MiniMax H3 base prompt reference" \
    "$MINIMAX_H3_SKILL_BASE_URL/references/base-en.txt" \
    "$OFFICIAL_SKILL_DIR/references/base-en.txt" \
    "2cfebc096a6e08370f288d468d90b60f7f9bcb938f94bf090816e910e48e75fc"
  download_verified_file \
    "MiniMax H3 Ref2VA prompt reference" \
    "$MINIMAX_H3_SKILL_BASE_URL/references/ref-en.txt" \
    "$OFFICIAL_SKILL_DIR/references/ref-en.txt" \
    "1e574f356716ad55612247ffb7bbccbcdb484ad96599d63c7dca1af186b1fab7"
  [[ -f "$THIRD_PARTY_DIR/MiniMax-H3/skills/h3-prompt-writing/SKILL.md" \
      && -f "$THIRD_PARTY_DIR/MiniMax-H3/skills/h3-prompt-writing/references/ref-en.txt" ]] || {
    echo "the pinned MiniMax-H3 download does not contain h3-prompt-writing" >&2
    exit 9
  }
  checkout_pinned_repository \
    "Sana Sol-Engine" \
    "$SANA_REPOSITORY" \
    "$SANA_REVISION" \
    "$THIRD_PARTY_DIR/Sana-sol-engine" \
    1
  if git -C "$THIRD_PARTY_DIR/Sana-sol-engine" apply --check "$SANA_REF2VA_PATCH" 2>/dev/null; then
    git -C "$THIRD_PARTY_DIR/Sana-sol-engine" apply "$SANA_REF2VA_PATCH"
    echo "ShortDrama Ref2VA runtime patch applied"
  elif git -C "$THIRD_PARTY_DIR/Sana-sol-engine" apply --reverse --check "$SANA_REF2VA_PATCH" 2>/dev/null; then
    echo "ShortDrama Ref2VA runtime patch already applied"
  else
    echo "the Sana checkout does not match the pinned Ref2VA runtime patch" >&2
    exit 10
  fi
  [[ -f "$THIRD_PARTY_DIR/Sana-sol-engine/models/minimax_h3/GB200/registration.py" ]] || {
    echo "the pinned Sana checkout does not contain MiniMax-H3 GB200 support" >&2
    exit 11
  }
  [[ -f "$THIRD_PARTY_DIR/Sana-sol-engine/techniques/sparse_backends/sol_attn_backend.py" ]] || {
    echo "the pinned Sana checkout does not contain Sol-Attn" >&2
    exit 12
  }
fi

if [[ "$COMPONENT" == "all" || "$COMPONENT" == "qwen" ]]; then
  checkout_pinned_repository \
    "Qwen Image 2.1" \
    "$QWEN_REPOSITORY" \
    "$QWEN_REVISION" \
    "$THIRD_PARTY_DIR/Qwen-Image-2.1"
  [[ -f "$THIRD_PARTY_DIR/Qwen-Image-2.1/prompt_rewrite/pe_core.py" ]] || {
    echo "the pinned Qwen checkout does not contain prompt_rewrite/pe_core.py" >&2
    exit 13
  }
  [[ -x "$RUNTIME_PYTHON" ]] || {
    echo "Qwen runtime Python is missing or not executable: $RUNTIME_PYTHON" >&2
    exit 14
  }
  QWEN_RUNTIME_DIR="$THIRD_PARTY_DIR/qwen_image21_runtime"
  if [[ -d "$QWEN_RUNTIME_DIR/transformers-5.17.0.dist-info" \
      && -d "$QWEN_RUNTIME_DIR/tokenizers-0.23.2.dist-info" \
      && -d "$QWEN_RUNTIME_DIR/huggingface_hub-1.32.0.dist-info" \
      && -d "$QWEN_RUNTIME_DIR/accelerate-1.15.0.dist-info" \
      && -d "$QWEN_RUNTIME_DIR/diffusers-0.41.0.dev0.dist-info" \
      && -f "$QWEN_RUNTIME_DIR/diffusers-0.41.0.dev0.dist-info/direct_url.json" \
      && "$(cat "$QWEN_RUNTIME_DIR/diffusers-0.41.0.dev0.dist-info/direct_url.json")" == *"$DIFFUSERS_REVISION"* ]]; then
    echo "Pinned Qwen Image 2.1 runtime is already installed"
  else
    "$RUNTIME_PYTHON" -m pip install \
      --disable-pip-version-check \
      --no-compile \
      --no-deps \
      --upgrade \
      --target "$QWEN_RUNTIME_DIR" \
      "transformers==5.17.0" \
      "tokenizers==0.23.2" \
      "huggingface_hub==1.32.0" \
      "accelerate==1.15.0" \
      "git+https://github.com/huggingface/diffusers.git@$DIFFUSERS_REVISION"
  fi
  echo "Qwen Image 2.1 runtime ready at $THIRD_PARTY_DIR/qwen_image21_runtime"
fi
