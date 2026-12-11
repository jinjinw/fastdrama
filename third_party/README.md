# Third-party source dependencies

This directory is populated locally by `scripts/setup/setup_third_party.sh`.
Downloaded source trees and Python packages are not committed to this
repository.

The pipeline keeps third-party code separate from `models/`:

- `models/` contains model checkpoints and LoRA weights.
- `third_party/` contains external source code and locally installed runtime
  packages.

## Required layouts

All shipped H3 profiles require the official Sana Sol-Engine checkout:

```text
third_party/MiniMax-H3/
└── skills/h3-prompt-writing/

third_party/Sana-sol-engine/
├── models/minimax_h3/
└── techniques/sparse_backends/
```

The Qwen Image profile additionally requires:

```text
third_party/Qwen-Image-2.1/prompt_rewrite/
third_party/qwen_image21_runtime/
```

`qwen_image21_runtime` is a small package override layer, not a standalone
Python environment. CUDA, PyTorch, Pillow, Safetensors, and other transitive
dependencies come from the configured GPU container. Keeping those packages
out of this directory avoids duplicating hardware-specific frameworks on the
shared filesystem.

Install both dependency sets from the repository root:

```bash
scripts/setup/setup_third_party.sh all
```

Install only one set when it is needed:

```bash
scripts/setup/setup_third_party.sh h3
scripts/setup/setup_third_party.sh qwen
```

The H3 installer refuses to download H3-related upstream material unless
`MINIMAX_H3_AUTHORIZED=1` is present in its environment. Set it only after
reviewing the current upstream license and confirming that your intended use
is authorized. If the official prompt skill is managed elsewhere, set
`MINIMAX_H3_PROMPT_SKILL_DIR` to its `h3-prompt-writing` directory.

The installer uses pinned upstream commits and applies the repository's small
Ref2VA compatibility patch to Sana. It refuses to overwrite an existing
checkout at a different revision. To use dependencies managed
elsewhere, point the runtime at them with `QWEN_IMAGE21_RUNTIME_DIR` and
`QWEN_IMAGE21_PROMPT_REWRITE_DIR`; for H3, place or mount the compatible Sana
checkout at `third_party/Sana-sol-engine`.

Review [the repository's third-party notices](../THIRD_PARTY_NOTICES.md) and
comply with each upstream project's license before use. Model weights remain
governed by their own model licenses and are not downloaded by this script.
