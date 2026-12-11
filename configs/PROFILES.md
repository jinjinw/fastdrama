# Configuration guide

For a field-by-field explanation of the default accelerated profile, see
[`README.md`](README.md).

| Configuration | Video generation | Image generation | Intended use |
|---|---|---|---|
| `h3-base.json` | Dense Base, 50 steps | OpenAI-compatible Images API | Quality-first path without SOL |
| `h3-base-sol.json` | Dense Base, 50 steps, SOL | OpenAI-compatible Images API | Quality-first path with SOL attention |
| `h3-pdd8.json` | PDD accelerated LoRA, 8 transformer evaluations | OpenAI-compatible Images API | Faster path without SOL |
| `h3-pdd8-sol.json` | PDD accelerated LoRA, 8 transformer evaluations, SOL | OpenAI-compatible Images API | Default frontend and CLI path |
| `h3-pdd8-sol-qwen-image.json` | Same PDD8 + SOL video path | Local Qwen Image 2.1, 8 workers | Fully local image generation |
| `cloud-video.json` | Seedance 2.5 through Volcengine Ark | OpenAI-compatible Images API | Hosted Seedance |
| `cloud-minimax-h3.json` | MiniMax H3 through MiniMax | OpenAI-compatible Images API | Hosted H3 |
| `cloud-magi-2.json` | MAGI-2 through Sand AI | OpenAI-compatible Images API | Hosted MAGI-2 |
| `cloud-happywan.json` | HappyWan through Alibaba Cloud Model Studio | OpenAI-compatible Images API | Hosted HappyWan |

The PDD files use nine scheduler sigma points to perform eight transformer
evaluations. This is why a loaded PDD configuration can contain
`num_inference_steps: 9` while the user-facing name remains PDD8.

## Required services

- The local H3 configurations launch one distributed eight-GPU H3 worker across
  two four-GPU Slurm nodes by default.
- Planning and the browser Agent can use Responses, Chat Completions, or
  native Anthropic Messages. Image inspection uses a configurable multimodal
  Chat Completions endpoint.
- The remote-image configurations require an OpenAI-compatible
  `/images/generations` endpoint and, for reference-guided images, a compatible
  `/images/edits` endpoint.
- The Qwen Image configuration additionally requires local Qwen Image weights,
  prompt-enhancer weights, runtime dependencies, and eight image workers.
- Introduction narration, character voice references, dialogue transcription,
  and generated music require `ELEVENLABS_API_KEY` in the default profiles.

## Configuring API providers

The planning, vision, and image providers are selected by API protocol rather
than vendor name. The default audio path uses ElevenLabs separately. Set these
variables in `api.env`:

```bash
SHORTDRAMA_LLM_ENDPOINT=https://your-host/v1/responses
SHORTDRAMA_LLM_API_STYLE=responses
SHORTDRAMA_LLM_API_KEY_ENV=YOUR_LLM_API_KEY
SHORTDRAMA_LLM_MODEL=your-text-model

SHORTDRAMA_VISION_ENDPOINT=https://your-host/v1/chat/completions
SHORTDRAMA_VISION_API_KEY_ENV=YOUR_LLM_API_KEY
SHORTDRAMA_VISION_MODEL=your-multimodal-model

SHORTDRAMA_IMAGE_ENDPOINT=https://your-image-host/v1/images/generations
SHORTDRAMA_IMAGE_API_KEY_ENV=YOUR_IMAGE_API_KEY
SHORTDRAMA_IMAGE_MODEL=your-image-model

YOUR_LLM_API_KEY=replace-me
YOUR_IMAGE_API_KEY=replace-me

# Introduction narration, character voice references, dialogue QA, and music
ELEVENLABS_API_KEY=replace-me
```

For another text or video provider, follow the [API provider guide](../docs/providers.md).
If no compatible remote image API is available, select
`h3-pdd8-sol-qwen-image.json`; its image generation and prompt enhancement are
local, while planning and image inspection can still use any compatible LLM
endpoint.

## Adapting a configuration to another cluster

Model weights are not included. Create the repository-root `models/` layout
described in [`models/README.md`](../models/README.md), or point
`SHORTDRAMA_MODEL_ROOT` at an existing model root. The default Slurm topology
is a working example, not a universal cluster default. Prepare the runtime
image as described in the root README, then copy the closest configuration and
review:

- Slurm account, GPU/CPU partitions, QoS, node count, and GPU topology;
- container image, mounts, Python environments, and upstream runtime paths;
- worker launcher, service directory, ports, and time limits;
- model, LoRA, Qwen Image, and prompt-enhancer paths.

Set `SHORTDRAMA_SLURM_ACCOUNT` in `api.env` when your scheduler requires an
explicit account. An empty value omits the Slurm account argument. Do not put
API keys, UI tokens, signed URLs, or user-specific output paths in a JSON
configuration.

## Verifying a modified configuration

Run `python scripts/validation/smoke_test.py` first, then generate a small project. Check:

1. model revision, LoRA, step count, attention backend, and reference policy;
2. worker count, tensor/context parallelism, and GPU allocation;
3. native H3 dialogue and speaker/reference binding;
4. subtitles, introduction, BGM, and final assembly;
5. service startup, retries, and successful final MP4 creation.

Create a new named configuration for substantial runtime or quality changes so
the original profile remains available for comparison and recovery.
