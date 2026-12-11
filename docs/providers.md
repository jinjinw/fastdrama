# API providers

FastDrama selects text, image, and video services separately. Use the same JSON configuration in the web Agent and with `shortdrama run --config`. Put API keys in `api.env` and use `api_key_env` in JSON to name the variable that holds each key.

## Text models

The profile's `llm` section applies to the Agent and the planner. It also supplies the connection for the H3 prompt compiler in profiles that use it. The `agent`, `planner`, and `i2v.context_ir` sections can override their own connection settings.

| `api_style` | Example services | Endpoint to use |
| --- | --- | --- |
| `responses` | OpenAI or a Responses-compatible gateway | `https://api.openai.com/v1/responses` |
| `messages` | OpenRouter, LiteLLM, vLLM, Ollama | The service's `/v1/chat/completions` URL |
| `messages` | Gemini's OpenAI compatibility endpoint | `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions` |
| `anthropic` | Claude Messages API | `https://api.anthropic.com/v1/messages` |

Set `SHORTDRAMA_LLM_ENDPOINT`, `SHORTDRAMA_LLM_API_STYLE`, `SHORTDRAMA_LLM_MODEL`, and `SHORTDRAMA_LLM_API_KEY_ENV` in `api.env`. Use a tool-calling model for the Agent. Select a model that accepts images for an H3 prompt compiler that uses visual grounding. Native Claude requests return a complete response and support Agent tool calls. On local compatible endpoints which ignore API keys, set the corresponding variable to a nonempty local placeholder.

For example, this profile uses a local planner and a separate Claude Agent. Set the model IDs to ones that your endpoints serve.

```json
{
  "llm": {
    "api_style": "messages",
    "base_url": "http://127.0.0.1:8000/v1",
    "model": "your-local-text-model",
    "api_key_env": "LOCAL_LLM_KEY"
  },
  "agent": {
    "api_style": "anthropic",
    "endpoint": "https://api.anthropic.com/v1/messages",
    "model": "${SHORTDRAMA_AGENT_MODEL:-}",
    "api_key_env": "ANTHROPIC_API_KEY"
  },
  "planner": {
    "response_format_json": false,
    "response_format_json_schema": false
  }
}
```

The two planner format flags let endpoints without JSON response modes use the schemas described in the prompts. Leave them enabled when the endpoint supports those modes. The canvas compiler uses the planner model by default. Set `SHORTDRAMA_CANVAS_COMPILER_MODEL` to select a different model on that same endpoint. The vision judge uses `SHORTDRAMA_VISION_*` and the image generator uses `SHORTDRAMA_IMAGE_*`, each with its own endpoint and credential.

## Hosted video

Configure the text, vision, and image endpoints, then set the key for your hosted video profile in `api.env`. Install FFmpeg, FFprobe, and a CJK font for subtitles. The video model generates the actors' dialogue. ElevenLabs supplies introduction narration, transcription, and music. Set `ELEVENLABS_API_KEY` and `ELEVENLABS_DEFAULT_VOICE_ID` in `api.env` to enable narration.

| Profile | API model ID | Key | Official API |
| --- | --- | --- | --- |
| [Seedance 2.5](../configs/cloud-video.json) | `doubao-seedance-2-5-260628` | `ARK_API_KEY` | [Volcengine Ark](https://console.volcengine.com/ark/region:cn-beijing/docs/seedance-2-5) |
| [MiniMax H3](../configs/cloud-minimax-h3.json) | `MiniMax-H3` | `MINIMAX_API_KEY` | [MiniMax H3 video API](https://platform.minimax.io/docs/api-reference/video-generation-v2-create) |
| [MAGI-2](../configs/cloud-magi-2.json) | `magi-2` | `SAND_API_KEY` | [Sand AI video API](https://platform.sand.ai/docs/ark-generations/) |
| [HappyWan](../configs/cloud-happywan.json) | `happywan` | `DASHSCOPE_API_KEY` | [Alibaba Cloud Model Studio](https://www.alibabacloud.com/help/en/model-studio/happywan-video-generation-api-reference) |

For HappyWan, set `HAPPYWAN_API_ENDPOINT` to your workspace's regional API base URL through `/api/v1`. Use the API key for that workspace. On each profile you can set `i2v.endpoint` if your account uses a different API base.

```bash
shortdrama run "A tailor finds a letter inside a wedding jacket and has one hour to return it." \
  --config configs/cloud-video.json
```

The profiles use `reference_mode: first_frame` to animate the accepted storyboard. Set `reference_mode` to `multimodal` to pass additional images and voice references. In that mode the storyboard is the first reference image and guides the opening composition. Set `max_reference_images` to the number of extra images and enable `dialogue_audio_reference` with `mode: character_voice` to send speaker audio. Check the selected model's reference limits in its API guide.

The supplied profiles plan 4–8 second shots. If you change this range, update both the video duration limits and the planning duration policy. The browser and CLI use the selected profile for body shots and dynamic introduction clips. Dialogue checks, subtitle rendering, and final assembly run through the same production workflow.
