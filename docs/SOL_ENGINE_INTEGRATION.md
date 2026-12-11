# SOL Engine integration

The supplied H3 worker depends on an external runtime integration checkout for
MiniMax-H3 registration and the supported dense, PDD8, and SOL profiles. The
checkout is not bundled with this repository. SOL sparse attention is enabled
only by the profiles whose names contain `sol`; dense profiles use the same
integration layer without activating the SOL kernel.

## Expected installation

Review the [MiniMax-H3 license and installation steps](setup.md#3-install-the-h3-integration-source).
Once authorized, install the pinned checkout from the repository root.

```bash
export MINIMAX_H3_AUTHORIZED=1
scripts/setup/setup_third_party.sh h3
```

It is installed at:

```text
third_party/Sana-sol-engine/
```

The installer verifies the upstream revision and expected MiniMax-H3/Sol-Attn
files. Preserve the upstream license and notices when redistributing a prepared
runtime.

The integration must provide:

- MiniMax-H3 SGLang model registration;
- the runtime profiles named by `H3_SOL_PROFILE`;
- reference-aware sparse-attention kernels for the target GPU architecture;
- correctness checks for the selected model and LoRA;
- FirstBlock cache support for the Base+SOL profile.

## Runtime profiles

- `fullopt_exact` uses SOL and FirstBlock cache for Base 50-step generation.
- `pdd8_sol_tau1_nosink` uses reference-aware SOL attention with no sink for
  PDD8 generation. The denoising cache is disabled.
- `dense` uses dense attention for both Base and PDD8. The PDD8 configuration
  additionally supplies the eight-step LoRA and sampler settings.

The shipped 8-GPU launcher passes the selected name through `H3_SOL_PROFILE`.
`SOL_ATTN_STRICT=1` makes a SOL profile fail during startup when its required
kernel is unavailable instead of silently changing inference behavior.

## Verification

After installing the dependency:

1. run `python scripts/validation/smoke_test.py --check-runtime`;
2. start with a short single-clip generation;
3. confirm all eight ranks become ready under the same worker;
4. inspect the worker logs for the requested profile and attention backend;
5. verify the output MP4 is decodable and contains native audio.

Use the [installation guide](setup.md#9-generate-the-first-short-drama-in-the-browser)
to verify the complete workflow from the browser.
