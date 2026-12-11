<h1 align="center">🎬 FastDrama</h1>

<p align="center"><strong>From a story request to a complete short drama.</strong></p>
<p align="center">
  Generate reference images, storyboards, and shot videos with dialogue, then assemble a subtitled film.
</p>

<p align="center">
  <a href="https://jinjinw.github.io/fastdrama/">🌐 Project page</a> &nbsp;·&nbsp;
  <a href="#quick-start">🚀 Quick start</a> &nbsp;·&nbsp;
  <a href="https://github.com/jinjinw/fastdrama/blob/gh-pages/paper.pdf">📄 Technical report</a> &nbsp;·&nbsp;
  <a href="#documentation">📚 Documentation</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/project-film-poster.jpg">
    <img src="docs/media/project-film-preview.webp" width="768" alt="FastDrama preview showing generated short-drama scenes and the production workflow">
  </picture>
</p>

## 🎞️ Sample dramas

<table>
<thead>
<tr>
<th width="33%">One More Minute in the Suit</th>
<th width="33%">A Voice from Before</th>
<th width="33%">The Kite That Never Flew</th>
</tr>
</thead>
<tbody>
<tr>
<td align="center" valign="top" width="33%">

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/wedding-suit.jpg">
  <img src="docs/media/one-more-minute-in-the-suit-preview.webp" width="480" alt="A father and daughter try on his wedding suit">
</picture>
<br><sub>Cinematic realism</sub>

</td>
<td align="center" valign="top" width="33%">

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/a-voice-from-before.jpg">
  <img src="docs/media/a-voice-from-before-preview.webp" width="480" alt="An older man tunes a radio in a Chinese ink animation">
</picture>
<br><sub>Chinese ink animation</sub>

</td>
<td align="center" valign="top" width="33%">

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/the-kite-that-never-flew.jpg">
  <img src="docs/media/the-kite-that-never-flew-preview.webp" width="480" alt="A mother and son hold a kite in a clay-animated drama">
</picture>
<br><sub>Clay animation</sub>

</td>
</tr>
</tbody>
</table>

<a name="quick-start"></a>
<a name="run-your-first-drama"></a>

## 🚀 Quick start

### 1. Choose how to generate video

| Choose | What you need |
| --- | --- |
| **Hosted video** for a first run without a GPU cluster | An API key for one [supported video provider](docs/providers.md#hosted-video), such as Seedance 2.5 |
| **Local H3** to run shot inference on your cluster | The supplied profiles use one eight-GPU worker across two four-GPU nodes with Slurm, Pyxis/Enroot, and a shared filesystem. Prepare the [H3 integration, weights, and GPU runtime](docs/setup.md#3-install-the-h3-integration-source). |

Both routes use Python 3.10+, FFmpeg and ffprobe, a font for subtitles (including a CJK font for Chinese), and API access for story planning, image generation, image checks, and ElevenLabs. [Setup prerequisites](docs/setup.md#prerequisites)

### 2. Install and configure

Authenticate with GitHub if access to the repository is restricted. For local H3, clone into a shared directory visible at the same path from the web server and both compute nodes.

```bash
git clone https://github.com/jinjinw/fastdrama.git
cd fastdrama
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
cp api.env.example api.env
chmod 600 api.env
```

In `api.env`, set the text, vision, and image API settings, `ELEVENLABS_API_KEY`, an ElevenLabs narrator voice ID in `ELEVENLABS_DEFAULT_VOICE_ID`, and a long random `SHORTDRAMA_UI_TOKEN`. The image API needs to support both generation and reference-guided edits. [Example API settings](docs/setup.md#2-configure-api-providers)

- **Hosted video.** For Seedance 2.5, add `ARK_API_KEY` to `api.env` and use [`configs/cloud-video.json`](configs/cloud-video.json). If you have a different provider, use its [profile and key](docs/providers.md#hosted-video).
- **Local H3.** After preparing the GPU runtime and weights, copy [`configs/h3-pdd8-sol.json`](configs/h3-pdd8-sol.json) to `configs/my-cluster-pdd8-sol.json`. Set `ui.name` to **My cluster · PDD8 + SOL**, then adapt the Slurm settings and paths to your cluster. [Profile setup](docs/setup.md#6-create-a-site-configuration) · [Runtime checks](docs/setup.md#7-run-preflight-checks)

### 3. Start the web app

Run these commands from the repository root. The first checks the installation and profiles without calling paid APIs or allocating GPUs.

```bash
.venv/bin/python scripts/validation/smoke_test.py
scripts/launchers/launch_shortdrama_web.sh
```

Keep the launcher running. Open `http://127.0.0.1:18761/?token=YOUR_SHORTDRAMA_UI_TOKEN` with the token from `api.env`. If the server is remote, [open an SSH tunnel first](docs/setup.md#8-start-the-frontend).

### 4. Generate your first short drama

1. In **Generation mode** (**生成模式**), choose **Cloud Video · Seedance 2.5** for the hosted example or **My cluster · PDD8 + SOL** for the local example. If you configured a different profile, choose its display name.
2. Paste the following request into the **Agent** panel and send it. The Agent plans the story and continues through final assembly.

   ```text
   拍一部三镜头的中文黏土动画短剧。搬家时，妈妈要扔掉旧风筝，
   她25岁的儿子请她等一下，给她看风筝背面她小时候写的名字。
   请直接生成完整视频，并保留中英字幕。
   ```

3. Follow the generated assets and shots on the canvas. When production finishes, open **Final drama** (**最终成片**) to watch the result. On disk, the MP4 is in `outputs/<run-id>/final/` and the timing chart is in `outputs/<run-id>/reports/`. [Plans and artifacts](docs/03_PLAN_AND_ARTIFACTS.md)

### Generate from the CLI

Run from the repository root with `.venv` activated. This example uses the local H3 profile you configured in step 2.

```bash
shortdrama run "Generate a three-shot short drama about two adult watchmakers fixing a pocket watch before closing. Include Mandarin dialogue and Chinese-English subtitles." \
  --config configs/my-cluster-pdd8-sol.json \
  --shot-count 3 --strict-shot-count
```

Use `--config configs/cloud-video.json` for Seedance after setting `ARK_API_KEY`. The command waits for the timing report before printing the final MP4 path. To generate just an editable plan, use `shortdrama plan` with the same request and profile.

The smoke test checks installation and profile structure. Set `SHORTDRAMA_LLM_MODEL` and the provider credentials in `api.env` before making requests. [First-run troubleshooting](docs/setup.md#troubleshooting-the-first-run)

## 🧩 How it works

- **Production harness.** FastDrama plans the story and schedules tasks when their inputs and resources are ready. The image service can prepare later storyboards while the GPU generates a shot and CPU workers process earlier shot videos.
- **Shot inference engine.** MiniMax-H3 Ref2VA generates video with native dialogue. The accelerated profiles use few-step inference, sparse attention, and shared reference-image features.
- **Studio.** Open cards on the browser canvas to inspect plans, assets, and shot videos. The CLI uses the same production workflow. A series can reuse character images and speaker references across episodes.

[![Production canvas for The Kite That Never Flew with connected task cards for assets, storyboards, shots, and the final film](docs/media/browser-canvas.jpg)](docs/media/browser-canvas.jpg)

In the report's shared 21-shot comparison, FastDrama reduced end-to-end latency from **125.8 minutes to 12.7 minutes** on one eight-GPU worker per deployment. [Experimental setup and results](https://github.com/jinjinw/fastdrama/blob/gh-pages/paper.pdf)

<details>
<summary>Production graph</summary>

![Production graph showing reference preparation, storyboards, shot generation, and clip processing](docs/media/production-harness.png)

</details>

## ⚙️ Configuration profiles

| Profile | Video generation | Image generation |
| --- | --- | --- |
| [Base](configs/h3-base.json) | 50 steps, dense attention | Compatible Images API |
| [Base + SOL](configs/h3-base-sol.json) | 50 steps, sparse attention | Compatible Images API |
| [PDD8](configs/h3-pdd8.json) | 8 steps, dense attention | Compatible Images API |
| [PDD8 + SOL](configs/h3-pdd8-sol.json) | 8 steps, sparse attention | Compatible Images API |
| [PDD8 + SOL + Qwen Image](configs/h3-pdd8-sol-qwen-image.json) | 8 steps, sparse attention | Local Qwen Image |
| [Cloud Video · Seedance 2.5](configs/cloud-video.json) | Volcengine Ark | Compatible Images API |
| [Cloud Video · MiniMax H3](configs/cloud-minimax-h3.json) | MiniMax API | Compatible Images API |
| [Cloud Video · MAGI-2](configs/cloud-magi-2.json) | Sand AI API | Compatible Images API |
| [Cloud Video · HappyWan](configs/cloud-happywan.json) | Alibaba Cloud Model Studio | Compatible Images API |

Start with PDD8 + SOL for the supplied remote-image workflow. [Choose a profile](configs/PROFILES.md) · [Configuration fields](configs/README.md)

<a name="documentation"></a>

## 📚 Documentation

- [Installation and troubleshooting](docs/setup.md) · [Operations](docs/07_OPERATIONS.md)
- [Architecture](docs/01_ARCHITECTURE.md) · [Planning](docs/planning.md) · [Series and shared assets](docs/series.md)
- [H3 runtime](docs/05_H3_RUNTIME.md) · [SOL Engine integration](docs/SOL_ENGINE_INTEGRATION.md) · [Audio, subtitles, and assembly](docs/06_AUDIO_SUBTITLES_FINAL.md)

## 📄 License

Code, original documentation, and procedurally synthesized BGM authored for
FastDrama are released under the [Apache License 2.0](LICENSE).
Model weights, downloaded upstream repositories, the official MiniMax H3
prompt-writing skill, and the bundled Noto font remain subject to their
respective licenses and terms. [Third-party notices](THIRD_PARTY_NOTICES.md)
