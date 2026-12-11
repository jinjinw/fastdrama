# Third-party notices

The Apache License 2.0 in this repository covers code, original documentation,
and procedurally synthesized BGM authored for ShortDrama H3 Pipeline. It does
not relicense the components below. Review the current upstream terms before
installing, running, modifying, or redistributing them.

## Bundled asset

### Noto Sans CJK SC

- Project: <https://github.com/notofonts/noto-cjk>
- Local file: `assets/fonts/NotoSansCJKsc-Regular.otf`
- License: SIL Open Font License 1.1
- License text: `assets/fonts/OFL.txt`

The font remains under the SIL Open Font License and is not covered by this
repository's Apache-2.0 license.

The WAV files under `assets/music/` were procedurally synthesized for this
project without third-party samples and are project-authored content covered
by the repository's Apache-2.0 license.

## Installed or downloaded at setup time

The following source materials and model files are not committed to this
repository. Setup scripts download pinned upstream revisions into Git-ignored
directories.

### MiniMax H3

- Official source and prompt skill: <https://github.com/MiniMax-AI/MiniMax-H3>
- Model and license: <https://huggingface.co/MiniMaxAI/MiniMax-H3>
- Terms: MiniMax H3 Community License Agreement

The installer downloads only the four official `h3-prompt-writing` files from
a pinned upstream commit and verifies their SHA-256 checksums. The skill and
MiniMax H3 model weights are not distributed as Apache-2.0 content. The setup
and model-download scripts require
the user to acknowledge the upstream license with
`MINIMAX_H3_AUTHORIZED=1`. This environment variable records the user's own
decision; it does not grant rights or replace the upstream agreement.

### Sana SOL Engine

- Project: <https://github.com/NVlabs/Sana>
- License: Apache License 2.0, as provided by the pinned upstream checkout

The setup script downloads a pinned checkout and applies the project's Ref2VA
compatibility patch locally.

### Qwen Image 2.1 and supporting runtime

- Project: <https://github.com/QwenLM/Qwen-Image-2.1>
- Supporting Diffusers source: <https://github.com/huggingface/diffusers>
- Licenses: the licenses included in each pinned upstream checkout

These components are used only by the optional local-Qwen image profile and
are installed under the Git-ignored `third_party/` directory.

### Model acceleration files

The optional Turbo and PDD8 LoRA files downloaded by
`scripts/setup/download_gb200_models.sh` remain under the terms published on
their respective model pages. They are never committed to this repository.

## Method acknowledgements

The project-authored story and dialogue skills cite public writing skills that
informed their general craft vocabulary. Full upstream copies are not
redistributed. Source links and adaptation notes are recorded in:

- `shortdrama_pipeline/skills/shortdrama-story-dialogue/references/sources.md`
- `shortdrama_pipeline/skills/shortdrama-dialogue-action-engine/references/sources.md`

Those acknowledgements do not change the license of the independently written
project files and do not relicense any upstream work.
