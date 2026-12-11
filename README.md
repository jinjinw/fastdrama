# FastDrama project page

This is a static website: no API keys, application server, or GPU is required
to view it. It includes complete generated short dramas, the report's figures,
the three-deployment video comparison, measured results, and the report PDF.

## Preview

From the repository root:

```bash
python3 -m http.server 8000 --directory docs --bind 127.0.0.1
```

Open `http://127.0.0.1:8000`. For GitHub Pages, the repository's existing
workflow publishes this directory when Pages is enabled with **GitHub
Actions** as the source. Repository visibility and your GitHub plan determine
whether Pages is available; checking in this website does not change either.

## Keep the page consistent with the report

The current title, author list, abstract, tables, and headline ratios come
from `main.tex`, `sections/`, and `results/deployment_ladder_20261027.json`.
After editing the report, compile `main.tex`, then run:

```bash
python3 -m pip install pymupdf
python3 scripts/build_project_page.py --pdf path/to/main.pdf --render-figures
python3 scripts/build_project_page.py --check
```

The builder verifies the deployment table against its recorded measurements.
It also checks the scheduling means against the individual measurements in the
appendix and the two-story system comparison against
`results/system_comparison_20261117.json`.
It records a source fingerprint in the page and `assets/project.json` so a
stale page can be detected. `--ffmpeg /path/to/ffmpeg` also refreshes comparison
video posters. Building the page does not run any generation jobs.

## Showcase media

`showcase.json` defines the selected films and their selection notes.
`assets/showcase/manifest.json` records their source runs and media hashes.
The complete playback copies retain the original story and produced audio;
only the video resolution and compression are changed for web delivery.
Full-film playback retains bilingual subtitles. The project film above the
showcase uses original shot audio and music. It begins muted and offers a
**Tap for sound** control. Its editable timeline and soundtrack export are
documented in [`video/intro/`](../video/intro/README.md).

To export a revised selection from an existing pipeline output directory:

```bash
python3 scripts/prepare_showcase.py --pipeline-root /path/to/pipeline \
  --ffmpeg /path/to/ffmpeg
python3 scripts/build_project_page.py
```

`assets/comparisons/deployment21/` contains the actual productions and shot
videos used for the report's deployment comparison. These are distinct from
the selected showcase films. Playback is for inspection, not a claim of
perceptual quality equivalence.

The report's generated-example filmstrips use four of the same productions.
Their consecutive-shot selection and unretouched source frames are in
`figures/generated_examples/`. Run
`python3 scripts/draw_generated_examples.py --render` from the repository root
to redraw them without accessing the pipeline or generating new media.

All website media is stored as repository-relative files. No tunnel hostname,
private filesystem path, or access token is needed to serve the page.

Chinese titles and premises use a small, locally served Noto Sans CJK SC font
subset under the SIL Open Font License (see `assets/fonts/OFL.txt`). When
these texts change, regenerate the subset using the builder's
`--font /path/to/NotoSansCJKsc-Regular.otf` option with `fonttools` and `brotli`
installed. Keep the original font's `OFL.txt` beside that font file.

Latin text uses a locally served Geist variable font under the same license;
see `assets/fonts/Geist-OFL.txt`. The page has no external font dependency.

## Presentation

The layout is implemented in this repository, with visual inspiration from
[StreamRender-H3](https://nvlabs.github.io/Sana/Sol-Engine/StreamRender-H3/),
[Sol-Engine](https://nvlabs.github.io/Sana/Sol-Engine/), and
[Sol-H3](https://nvlabs.github.io/Sana/Sol-Engine/Sol-H3/).
The figures, videos, and measurements on this page are FastDrama's own.
Native video controls remain available throughout the project film and after
starting a showcase film. The project film respects reduced-motion preferences.
Run `scripts/check_project_page.py` with Playwright installed to check playback,
mobile layouts, and keyboard controls.
