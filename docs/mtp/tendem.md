# AX Tendem on MLX

The primary AX Engine 9.0 workload pairs `qwen3.8-27b:axq` with AX Tendem.
The target pack uses AXQ MXFP4 and contains an MTP sidecar. Tendem and the
secondary public DFlash2 checkpoint both use the MLX DFlash2 verifier.
The published drafter weights are BF16. AX Engine converts the drafter
matrices to MXFP4 at load by default.

| Priority | Artifact | Revision |
|---|---|---|
| Target | `AutomatosX/AX-Qwen3.8-27B-MLX-AXQ-MXFP4-MTP` | `b2c5354f779e430d0c1733143db848a72b71c16e` |
| Primary | `AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2` | `b5e582a9f6ed344f71398deb2aa2a9bd6bc709e4` |
| Secondary | `z-lab/Qwen3.8-27B-DFlash2` | `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` |

To compare the two checkpoints on 8.x or 9.x, point the runner at one
local snapshot at a time. Each directory must contain `config.json` and
`model.safetensors`. Use the same target and greedy text requests for both.

```bash
AX_MLX_DFLASH2_DIR="$TENDEM_DIR" ax-engine serve qwen3.8-27b:axq
AX_MLX_DFLASH2_DIR="$DFLASH2_DIR" ax-engine serve qwen3.8-27b:axq
```

Run `ax-engine-bench doctor --mlx-model-artifacts-dir "$TARGET_DIR" --json`
with the same environment to preview local discovery. When available,
`model_artifacts.drafter_candidate` shows the source, precision and expected
pin. The server verifies automatic artifacts at load. Check the reported
`drafter_identity` before recording a result. Explicit directories are
operator overrides. Automatic selection in 9.0 uses the
primary pack's AXQuant manifest digest and the cached revision and hashes.
If the Tendem snapshot is absent, the public drafter can serve eligible
requests. A corrupt selected snapshot disables drafting. With neither
drafter installed, the standard target routes remain available.
[Discovery order](../MLX-BACKEND.md#dflash2-artifact-selection)

## Greedy parity check

Run the five local servers sequentially with the pinned snapshots above.
Use a release binary from a clean shell with the stock MLX environment.

```bash
python3 scripts/check_tendem_parity.py \
  --server target/release/ax-engine-server --target "$TARGET_DIR" \
  --tendem "$TENDEM_DIR" --public "$DFLASH2_DIR"
```

Each fresh server warms up once, then generates 128 tokens for synthetic
inputs of 16, 32, 127, 128, 129, 256 and 512 tokens. Direct decoding brackets
two Tendem runs with public DFlash2 in the middle. The check verifies the
target manifest, loaded checkpoint and precision, and request draft counters.
JSON reports the first differing output index and median end-to-end latency.
Exit status 0 requires identical token IDs on every run. A token mismatch
returns 1 with the JSON report. An invalid comparison aborts before the report.

On Mac Mini M5 Pro 64G RAM both drafters matched direct decoding on six of
seven inputs. For the 127-token input both first differed at output token
66 (JSON index 65). Two direct runs matched on all seven inputs.

Use direct greedy output as the control and report token differences
alongside speed. Use the checkpoint's eight-row block as the baseline.
See the [M5 runtime comparison](../performance/mlx-0.33.0-admission-2026-12-23.md#m5-checks-before-the-pin-ships)
for paired speed and output checks. Model MTP qualification
remains separate. [AX Tendem training and experiments](https://github.com/defai-digital/ax-tendem)
