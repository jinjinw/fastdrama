#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DESTINATION="${MINIMAX_H3_CONTAINER_IMAGE:-$ROOT_DIR/containers/sglang-h3-71145ca-aarch64.sqsh}"
SOURCE_MANIFEST="sha256:71145ca99ebc458265e93cebd00b52bb9f419f052e7d0de09a54fa0f72fed888"
SOURCE="docker://lmsysorg/sglang:$SOURCE_MANIFEST"
MINIMUM_BYTES=20000000000
MARKER="${DESTINATION}.verified"

mkdir -p "$(dirname "$DESTINATION")"
if [[ -f "$DESTINATION" && -f "$MARKER" ]]; then
  actual_bytes="$(stat -c %s "$DESTINATION")"
  recorded_bytes="$(sed -n 's/^archive_bytes=//p' "$MARKER")"
  if [[ "$actual_bytes" -ge "$MINIMUM_BYTES" ]] && \
     [[ "$recorded_bytes" == "$actual_bytes" ]] && \
     grep -qx "source_manifest=$SOURCE_MANIFEST" "$MARKER"; then
    echo "Verified GB200 SGLang container already exists: $DESTINATION"
    exit 0
  fi
fi

if ! command -v enroot >/dev/null 2>&1; then
  echo "enroot is required to materialize the pinned ARM64 SGLang image." >&2
  exit 3
fi

if [[ -e "$DESTINATION" ]]; then
  backup="${DESTINATION}.incomplete.$(date -u +%Y%m%dT%H%M%SZ)"
  mv "$DESTINATION" "$backup"
  echo "Preserved incomplete image as: $backup"
fi

temporary="${DESTINATION}.importing.$$"
cleanup() {
  rm -f "$temporary"
}
trap cleanup EXIT

echo "Importing pinned linux/arm64 SGLang image on HSG..."
ENROOT_MAX_PROCESSORS="${ENROOT_MAX_PROCESSORS:-2}" \
ENROOT_MAX_CONNECTIONS="${ENROOT_MAX_CONNECTIONS:-1}" \
ENROOT_TRANSFER_RETRIES="${ENROOT_TRANSFER_RETRIES:-10}" \
ENROOT_SQUASH_OPTIONS="${ENROOT_SQUASH_OPTIONS:--comp lzo -noD -mem 1024M}" \
  enroot import -a aarch64 -o "$temporary" "$SOURCE"

actual_bytes="$(stat -c %s "$temporary")"
if [[ "$actual_bytes" -lt "$MINIMUM_BYTES" ]]; then
  echo "Container is unexpectedly small: expected at least $MINIMUM_BYTES bytes, got $actual_bytes" >&2
  exit 4
fi
if command -v unsquashfs >/dev/null 2>&1 && ! unsquashfs -s "$temporary" >/dev/null; then
  echo "Container failed the SquashFS integrity check: $temporary" >&2
  exit 5
fi
actual_sha256="$(sha256sum "$temporary" | awk '{print $1}')"

mv "$temporary" "$DESTINATION"
marker_temporary="${MARKER}.tmp.$$"
printf 'source_manifest=%s\narchive_bytes=%s\narchive_sha256=%s\n' \
  "$SOURCE_MANIFEST" "$actual_bytes" "$actual_sha256" >"$marker_temporary"
mv "$marker_temporary" "$MARKER"
trap - EXIT
echo "GB200 SGLang container ready: $DESTINATION"
