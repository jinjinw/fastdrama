# Install and run FastDrama

Use this guide to set up the supplied H3 deployment and generate your first short drama.
The project overview and sample films are in the [README](../README.md).
To generate video without a local GPU worker, use the [hosted video setup](providers.md#hosted-video).

## Prerequisites

Prepare these dependencies before the first end-to-end run.

- a Responses, Chat Completions, or Anthropic Messages endpoint for planning;
- a compatible multimodal endpoint for image inspection;
- either a compatible Images API or the optional local Qwen Image profile;
- an ElevenLabs key for the default voice-reference, dialogue-QA,
  introduction-narration, and music stages;
- licensed MiniMax-H3 weights and, for PDD8, its accelerated LoRA;
- FFmpeg and ffprobe;
- a compatible GPU runtime.

The five local H3 configurations use this topology:

- Slurm with Pyxis/Enroot;
- two GPU nodes with four GPUs per node;
- one distributed eight-GPU H3 worker;
- TP1 and Ulysses8;
- a shared filesystem visible at the same absolute path on the web host, both
  compute nodes, and inside the container.

The steps below use this topology. For other deployments, adapt the worker launcher
and profile to your cluster.

## 1. Clone and install the web application

Python 3.10 or newer is required for the web application.

```bash
cd /shared/path/visible/on/all/compute/nodes
git clone https://github.com/jinjinw/fastdrama.git
cd fastdrama

python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
cp api.env.example api.env
chmod 600 api.env
```

Install the system tools if they are not already available:

```bash
command -v ffmpeg
command -v ffprobe
command -v srun
command -v enroot
```

The application environment (`.venv`) runs the web server and pipeline. It is
different from the H3 worker environment created in step 5.

## 2. Configure API providers

Edit `api.env`. A remote-image profile needs values equivalent to the
following:

```dotenv
SHORTDRAMA_PROVIDER_API_KEY=replace-me

SHORTDRAMA_LLM_ENDPOINT=https://your-text-provider.example/v1/responses
SHORTDRAMA_LLM_API_STYLE=responses
SHORTDRAMA_LLM_API_KEY_ENV=SHORTDRAMA_PROVIDER_API_KEY
SHORTDRAMA_LLM_MODEL=your-text-model

SHORTDRAMA_VISION_ENDPOINT=https://your-vision-provider.example/v1/chat/completions
SHORTDRAMA_VISION_API_KEY_ENV=SHORTDRAMA_PROVIDER_API_KEY
SHORTDRAMA_VISION_MODEL=your-multimodal-model

SHORTDRAMA_IMAGE_ENDPOINT=https://your-image-provider.example/v1/images/generations
SHORTDRAMA_IMAGE_API_KEY_ENV=SHORTDRAMA_PROVIDER_API_KEY
SHORTDRAMA_IMAGE_MODEL=your-image-model

ELEVENLABS_API_KEY=replace-me
ELEVENLABS_DEFAULT_VOICE_ID=your-narrator-voice-id
SHORTDRAMA_UI_TOKEN=replace-with-a-long-random-token
```

For other text endpoints, see the [provider settings](providers.md#text-models).
The image provider must support image generation and reference-guided editing.
Choose an ElevenLabs narrator voice that supports the language of your drama.
For local H3 character voice references, supply an authorized reference or a provider-approved `tts.voice_ids` entry for each speaking child.

Do not commit `api.env`. The file is Git-ignored and may contain credentials.

The Agent can read an exact public webpage URL and can inspect bounded text
content from a public GitHub repository. Public repositories require no extra
credential. For frequent GitHub reads, optionally set
`SHORTDRAMA_GITHUB_TOKEN` in `api.env` to raise GitHub API rate limits. URL
reading rejects private-network addresses, non-text responses, and oversized
downloads; repository reading returns a bounded file tree and selected text
files rather than cloning arbitrary repositories onto the server.

To adapt a video, paste its public Bilibili watch link or direct MP4 URL into
the Agent chat and describe what you want to keep. The Agent samples the video
frames and uses the configured vision model to prepare a brief for the story
planner. When ElevenLabs speech-to-text is configured, it also uses the spoken
dialogue as a reference. References can be up to ten minutes and 64 MiB.

New stories default to landscape. Ask the Agent for portrait or landscape in
your story request. When recreating a reference video, the Agent can also
follow its framing. The selected format applies to storyboards, video clips,
the introduction, and the final video.

For portrait production directly from a local H3 configuration, set
`planner.target_aspect_ratio` and `i2v.aspect_ratio` to `"9:16"` and use portrait
dimensions for `intro` and `joiner`.

## 3. Install the H3 integration source

All five profiles use the pinned MiniMax-H3 integration layer. Profiles whose
names contain `sol` enable sparse SOL attention; dense profiles use the same
integration without activating the sparse kernel.

Review the upstream
[MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)
before continuing. If you accept its terms and are authorized to use H3 in your
location and deployment, acknowledge that decision for the setup scripts:

```bash
export MINIMAX_H3_AUTHORIZED=1
scripts/setup/setup_third_party.sh h3
```

This downloads and checksum-verifies a pinned official `h3-prompt-writing`
skill into `third_party/MiniMax-H3/`, creates
`third_party/Sana-sol-engine/`, and applies the repository's Ref2VA
compatibility patch. These upstream files remain separate from the
Apache-2.0 project source. The installer is pinned and safe to rerun.

For the optional local-Qwen profile, also run:

```bash
scripts/setup/setup_third_party.sh qwen
```

See [the third-party runtime guide](../third_party/README.md) for the installed
layout and upstream-license responsibilities.

## 4. Download model weights

Replace `/path/to/fastdrama-data` with a directory your GPU workers can access.

Accept the relevant model licenses first. Install the Hugging Face CLI in the
application environment, authenticate if the repositories require it, and
download the pinned H3 and PDD8 files:

```bash
. .venv/bin/activate
python -m pip install "huggingface_hub[cli]>=0.34,<2"
hf auth login

export SHORTDRAMA_MODEL_ROOT=/path/to/fastdrama-data/models
scripts/setup/download_gb200_models.sh
```

`SHORTDRAMA_MODEL_ROOT` must be on the shared filesystem. The PDD8 profiles
require at least:

```text
/path/to/fastdrama-data/models/
├── MiniMax-H3/Ref2VA/
└── MiniMax-H3-Acc-LoRAs/
    └── MiniMax-H3-Ref2VA-Acc-8Step.safetensors
```

You may instead download the licensed files yourself and reproduce the layout
described in [models/README.md](../models/README.md).

The local-Qwen profile additionally needs the Qwen Image and prompt-enhancer
weights shown in that document. Begin with a remote-image profile unless local
Qwen Image is specifically required; this reduces the number of services that
must be brought up for the first video.

## 5. Prepare the GPU container and worker Python

The supplied container materialization helper is for the validated ARM64 GPU
environment. Store the resulting image on the shared filesystem:

```bash
export MINIMAX_H3_CONTAINER_IMAGE=/path/to/fastdrama-data/containers/sglang-h3-71145ca-aarch64.sqsh
scripts/setup/materialize_gb200_sglang_container.sh
```

The container supplies CUDA, PyTorch, SGLang, and the hardware-specific Python
packages. Create a small shared virtual environment from that container's
Python so the worker can reuse its system packages. Adjust the partition and
mount root for your cluster:

```bash
export MINIMAX_H3_ENV=/path/to/fastdrama-data/envs/minimax-h3

srun --partition=batch --nodes=1 --ntasks=1 --gres=gpu:1 \
  --container-image="$MINIMAX_H3_CONTAINER_IMAGE" \
  --container-mounts=/path/to/fastdrama-data:/path/to/fastdrama-data \
  python3 -m venv --system-site-packages "$MINIMAX_H3_ENV"
```

Verify the interpreter from the same container runtime:

```bash
srun --partition=batch --nodes=1 --ntasks=1 --gres=gpu:1 \
  --container-image="$MINIMAX_H3_CONTAINER_IMAGE" \
  --container-mounts=/path/to/fastdrama-data:/path/to/fastdrama-data \
  "$MINIMAX_H3_ENV/bin/python" -c 'import torch, sglang; print(torch.cuda.is_available())'
```

The expected result is `True`. On x86_64, another GPU generation, a cluster
without Pyxis/Enroot, or a non-Slurm system, prepare an equivalent runtime and
replace the supplied worker launcher. Do not use the ARM64 image blindly.

Add the shared paths to `api.env`:

```dotenv
MINIMAX_H3_AUTHORIZED=1
SHORTDRAMA_MODEL_ROOT=/path/to/fastdrama-data/models
MINIMAX_H3_CONTAINER_IMAGE=/path/to/fastdrama-data/containers/sglang-h3-71145ca-aarch64.sqsh
MINIMAX_H3_CONTAINER_MOUNTS=/path/to/fastdrama-data:/path/to/fastdrama-data
MINIMAX_H3_ENV=/path/to/fastdrama-data/envs/minimax-h3
SHORTDRAMA_SLURM_ACCOUNT=your-slurm-account
```

Set `MINIMAX_H3_AUTHORIZED=1` only after accepting the model license. The
repository itself, model directory, worker environment, and output directory
must all be visible inside the container. Mount a common parent directory when
they do not already live below `/shared`. Leave `SHORTDRAMA_SLURM_ACCOUNT`
empty only when your Slurm installation permits allocations without an
explicit account; the value is applied to both GPU-worker and CPU jobs.

## 6. Create a site configuration

Do not edit a shipped profile in place. Copy the closest configuration:

```bash
cp configs/h3-pdd8-sol.json configs/my-cluster-pdd8-sol.json
```

For a first end-to-end run, PDD8 + SOL is the recommended supplied profile: it
uses the same complete pipeline as Base while requiring far fewer H3
transformer evaluations.

Open the copied JSON and review every deployment-specific field:

- give `ui.name` a unique label such as `My cluster · PDD8 + SOL`;
- `runtime.partition`, `runtime.qos`, node count, task count, and time limit;
- every nested `srun.partition`, account, CPU, memory, and time setting;
- `runtime.worker_launcher`;
- the `runtime.environment` model/LoRA and attention values;
- container mounts and any paths that must be visible on compute nodes.

Find the fields that usually need site adaptation with:

```bash
rg -n 'partition|qos|account|worker_launcher|model_path|service_dir|srun' \
  configs/my-cluster-pdd8-sol.json
```

Every shipped JSON file is standalone; profiles do not inherit hidden values
from one another. A new JSON file under `configs/` automatically appears in
the frontend selector after the web service restarts.

## 7. Run preflight checks

First verify package imports and configuration structure. This check does not
use a GPU or paid API:

```bash
.venv/bin/python scripts/validation/smoke_test.py
```

Then load the local environment and check filesystem dependencies:

```bash
set -a
. ./api.env
set +a

.venv/bin/python scripts/validation/smoke_test.py --check-runtime \
  --config configs/my-cluster-pdd8-sol.json
test -x "$MINIMAX_H3_ENV/bin/python"
test -f "$MINIMAX_H3_CONTAINER_IMAGE"
test -f "$SHORTDRAMA_MODEL_ROOT/MiniMax-H3/Ref2VA/model_index.json"
test -f "$SHORTDRAMA_MODEL_ROOT/MiniMax-H3-Acc-LoRAs/MiniMax-H3-Ref2VA-Acc-8Step.safetensors"
sinfo -N
```

`--check-runtime` verifies local paths, fonts, model roots, and launchers. It
cannot prove that credentials are valid or that the scheduler can allocate two
nodes. Before a paid full run, also verify that your chosen API endpoints are
reachable and that Slurm can allocate the topology declared in your copied
configuration.

## 8. Start the frontend

Run the server from the repository root:

```bash
scripts/launchers/launch_shortdrama_web.sh
```

The launcher reads `.env` and then `api.env`, binds to `127.0.0.1:18761`, and
writes its log under `logs/`. Keep this terminal open.

For a remote cluster, create an SSH tunnel from your own computer:

```bash
ssh -N -L 18761:127.0.0.1:18761 USER@LOGIN_HOST
```

Then open this URL locally, replacing the token with the value from `api.env`:

```text
http://127.0.0.1:18761/?token=YOUR_SHORTDRAMA_UI_TOKEN
```

You can confirm that the server exposes the configurations before starting a
generation:

```bash
curl --fail "http://127.0.0.1:18761/api/configs?token=$SHORTDRAMA_UI_TOKEN"
```

Do not bind the service to a public interface unless it is protected by an
authenticated reverse proxy and firewall.

## 9. Generate the first short drama in the browser

1. Select the unique `ui.name` from your copied profile, for example
   **My cluster · PDD8 + SOL**, in the **生成模式** selector.
2. In the Agent window, enter a concrete story request, for example:

   ```text
   拍一部中文黏土动画短剧。搬家时，妈妈要扔掉一个破旧的纸风筝，她25岁的儿子请她先看看自己为什么留了它这么多年。请直接生成完整视频并保留中英字幕。
   ```

3. Send the request. The Agent creates the plan and continues automatically
   when you request a complete video.
4. Watch planning results and generated assets appear on the canvas.
5. Follow the work on the canvas. Reference preparation can overlap with H3
   worker startup. Each shot can proceed when its own inputs and resources
   are ready. See the [production workflow](01_ARCHITECTURE.md).
6. Keep the web service running through final assembly. Once the video is
   available, the profiler builds the timing report and Gantt chart.

To review before production, request **仅完成策划，不生成视频**. After editing,
ask the Agent to generate the complete video or click **一键生成完整视频**.
The Agent also supports the production controls available in the UI: creating
series and episodes, publishing shared assets, selecting configurations,
editing plans, replacing images, restoring image attempts, managing intro
candidates, copying projects, and inspecting progress, timing, or call records.
For example, ask **沿用当前项目的人物和音色，再生成一集完整短剧**; an independent
project is registered as episode one automatically. Destructive edits still
require an explicit user request.

The same Agent window accepts source-reading requests before planning, for
example `读取 https://github.com/OWNER/REPO，先总结 README 和 index.html，不要生成短剧`.
The Agent reports which files it actually read and whether any returned text
was truncated.

A successful run contains these artifacts:

```text
outputs/<run-id>/
├── plan.json
├── assets/
│   ├── subjects/ props/ scenes/
│   └── voices/
├── storyboard/
├── clips/
├── final/*.mp4
└── reports/
    ├── profile_gantt.svg
    ├── profile_gantt.png
    └── profile.json
```

Open the final video on the project page and confirm that it plays with audio.
The canvas also shows individual shots, prompts, and subtitles. See
[plans and artifacts](03_PLAN_AND_ARTIFACTS.md) for the saved files.

## Troubleshooting the first run

### The browser does not open

- Confirm the server process is still running.
- Inspect `logs/shortdrama_web_18761.log`.
- On a remote host, confirm the SSH tunnel is active.
- Use the same UI token in `api.env` and in the browser URL.

### Planning or image generation fails immediately

- Check the endpoint URL, API style, model name, key variable, and provider
  compatibility in `api.env`.
- Confirm the image endpoint supports both generation and reference-guided
  editing.
- Use the run's `debug_id` to locate the corresponding server-log entry.

### H3 waits for a worker or times out

- Inspect the Slurm queue and the worker logs under the configured
  `service_dir`.
- Confirm the job received two nodes, four GPUs per node, and eight ranks.
- Confirm the repository and every configured path are mounted at the same
  absolute path inside the container.
- Confirm `MINIMAX_H3_ENV/bin/python`, the Ref2VA model, and the PDD8 LoRA exist
  from inside the container.
- Confirm the copied profile uses valid partitions, QoS, account, and time
  limits for your site.

### Final assembly fails

- Run `ffmpeg -version` and `ffprobe -version` on the web host and CPU nodes.
- If they are not on `PATH`, set `SHORTDRAMA_FFMPEG_BIN` to the directory that
  contains both executables.
- Check available disk space in the repository, output, and temporary
  directories.
