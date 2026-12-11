# Model setup

Download the required weights after accepting the corresponding model
licenses. The repository's Apache-2.0 license does not cover these weights.
MiniMax H3 in particular uses its own
[Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
The default configurations use this directory layout:

```text
models/
├── MiniMax-H3/
├── MiniMax-H3-Acc-LoRAs/
│   └── MiniMax-H3-Ref2VA-Acc-8Step.safetensors
├── Qwen-Image-2.1/                 # local-Qwen profile only
├── Qwen-Image-2.1-PE-T2I/          # local-Qwen profile only
└── Qwen-Image-2.1-PE-I2I/          # local-Qwen profile only
```

You can create these directories under `models/`, or use an existing shared
model directory by setting this value in `api.env`:

```dotenv
SHORTDRAMA_MODEL_ROOT=/absolute/path/to/model-root
```

The selected model root should use the same layout. To configure individual
locations, use `MINIMAX_H3_MODEL_PATH`, `QWEN_IMAGE_MODEL_PATH`,
`QWEN_IMAGE21_PE_T2I_DIR`, and `QWEN_IMAGE21_PE_EDIT_DIR`.
