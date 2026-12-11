# Command and script reference

The core application lives in `shortdrama_pipeline/`. This directory contains
the executable helpers used to install dependencies, launch services, run model
workers, maintain generated projects, and validate an installation.

## `launchers/`

Service entry points:

- `launch_shortdrama_web.sh`: starts the web application.
- `run_minimax_h3_sol_ref2va_8gpu_pool_srun.sh`: launches the distributed H3 worker.
- `run_qwen_image21_pool_srun.sh`: launches the local Qwen Image 2.1 pool.

The CLI itself is part of the Python package. Use
`python -m shortdrama_pipeline.cli run ...` or the installed `shortdrama run ...`
command.

## `workers/`

Model-serving implementations used by the launchers. This includes the H3
workers, H3 runtime overlays, and the Qwen Image worker. Users normally do not
invoke these files directly.

## `setup/`

Installation helpers:

- `download_gb200_models.sh`: downloads the configured model snapshots.
- `download_minimax_h3_diffusers_components.sh`: fetches the H3 Diffusers components.
- `materialize_gb200_sglang_container.sh`: prepares the SGLang container image.
- `setup_third_party.sh`: installs pinned Sana Sol-Engine and Qwen Image source/runtime dependencies.

## `tools/`

Runtime reporting tools. `profile_run_gantt.py` is invoked automatically after
a project finishes to create its SVG, PNG, and JSON timing reports.

## `validation/`

Installation and behavior checks:

- `smoke_test.py`: credential-free structural and runtime validation.

From the repository root, run the basic check with:

```bash
.venv/bin/python scripts/validation/smoke_test.py
```

Python cache directories such as `__pycache__/` are generated locally and are
not part of the source distribution.
