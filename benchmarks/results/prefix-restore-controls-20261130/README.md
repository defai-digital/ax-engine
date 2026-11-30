# Prefix restore controls on M2 Ultra, 2026-11-30

The two controls used Qwen3.5 0.8B decision AXQ MXFP4 on M2 Ultra 192 GB,
macOS 27.2.1. These are functional measurements. The server run used its
existing optimized binary (SHA-256
`7aca4f54388de437668af20ef11fb4c043cb5f56af6b353b44816568fdca74b0`)
with the stall target off. It measures the input to the scheduling problem.
There is no before/after scheduler performance comparison in these results.

**Measurement correction.** The v1 overlap probe used `top_k=1`. An exact
snapshot could be read and then discarded for a cold prefill while the
counters still credited all its tokens to L2. The v1 chunk gaps and TTFT
include that possible replay. The checksum and file-read measurements cover
the actual reader calls. See the [v2 controls and legacy-entry replay](restore-accounting/)
for the corrected interpretation and comparison.

## Disk restore during decode

The server used a private cache directory, content-addressed copies of the
model shards, two request slots, a 4,096-token batch budget, direct decode,
diagnostic `AX_MLX_PREFIX_CACHE_DISK_ADMISSION=always` and a write queue of 8.
The priming server completed its writes before restart. The file pages could
remain in the OS cache.

```sh
python scripts/probe_disk_prefix_overlap.py --model-id qwen3.5-0.8b \
  --prefix-tokens 2048 --prime --output prime.json
# Restart the same server with the same model and disk cache directory.
python scripts/probe_disk_prefix_overlap.py --model-id qwen3.5-0.8b \
  --prefix-tokens 2048 --primed prime.json --output probe.json
```

In this single trial the runner restored 2,048 tokens from L2. The 128 decode
tokens matched the solo control. The longest client chunk gap intersecting
the restore window was 352.89 ms. The long request's TTFT was 355.74 ms.
The runner attributed 4.85 ms to disk reads and 122.55 ms to checksum work.
The receipt includes all three intersecting gaps and the portion of each that
fell inside the window. These client intervals also include scheduling and
delivery time.

## Opt-in SHA-2 comparison

Two release builds of the patched server read the stock server's primed
snapshot above. Both builds used Rust 1.99.1, the same input IDs, the same
pack and the same server settings. Each observation used a fresh process.
The stall target was off to isolate the hashing change.

```sh
cargo build --release --locked -p ax-engine-server
cargo build --release --locked -p ax-engine-server --features accelerated-sha2
```

| Order | SHA-2 build | File read (ms) | Checksum (ms) | Restore request TTFT (ms) | Maximum overlapping decode gap (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Stock | 4.65 | 117.60 | 421.29 | 418.31 |
| 2 | Accelerated | 4.82 | 19.59 | 253.96 | 250.30 |
| 3 | Accelerated | 4.99 | 20.44 | 252.34 | 249.31 |
| 4 | Stock | 4.50 | 115.55 | 346.20 | 343.28 |

All four raw receipts in `paired/` bind to `prime.json`. Each reported a
mixed prefill/decode batch, a 2,048-token L2 restore, identical restore and
solo/mixed decode output IDs, and no *reported* fallback. TTFT and chunk gaps include
work outside the checksum stage. Two runs per build on this host support
the checksum experiment only. M5 measurements remain open.

| Build | Executable SHA-256 |
| --- | --- |
| Stock | `04ad29673c300bc53436c43a4a4a825dacdb8966598db633b9999036172f18ab` |
| Accelerated | `765a29b461a45df249454c4f63cd5a722d3a616a238c0c50897245323f171e8c` |

On M4 Pro, both hash backends also matched Python's SHA-256 on 1,048,593
bytes (byte `i % 256` at offset `i`, fed to the Rust hasher in 313-byte
chunks). The digest was
`198fe22858bf90dd34cba065bf3e3d4680918f930e94ce51807b9b3055f2eb1e`.

In a separate fresh directory, the accelerated server primed a new cache.
After restart the stock server restored all 2,048 tokens with matching IDs.
The priming and consuming receipts are in `reverse/`.

## Warm reference

```sh
export AX_NO_SPEC=1
python scripts/verify_prefix_reuse_equivalence.py --model-id qwen3.5-0.8b \
  --mlx-artifacts-dir "$PACK" --mode warm_repeat --pad-to-block-size 512 \
  --max-output-tokens 8 --record-warm --output warm-reference.json
python scripts/verify_prefix_reuse_equivalence.py --model-id qwen3.5-0.8b \
  --mlx-artifacts-dir "$PACK" --mode warm_repeat --pad-to-block-size 512 \
  --max-output-tokens 8 --warm-reference warm-reference.json --output warm-candidate.json
```

Two independent runs used the same native extension, identified in both
artifacts. All five cold controls reported zero physical reuse. All five
warm requests restored 512 tokens from L1 and matched the reference's eight
output IDs. The negative controls for fallback, mismatched prefix length
and divergent IDs live in the script tests. The AX Engine for SGLang v0.6.7
offline `check_model_regression.py compare-greedy` command independently
matched all five saved token sequences (`sglang-greedy.json`). For that
comparison each input sequence was reconstructed from the pack tokenizer
and verified against the saved input digest. Changing one output token made
the SGLang check fail on exactly one prompt.

## Follow-up experiments

1. Repeat the disk overlap control on M5 Max with the same released build and
   on a larger prefix. Compare the checksum, materialization and read phases
   alongside the solo and overlapping decode gaps. Use these figures to decide
   which host-side work to move off the runner. Keep model state adoption and
   validation on the owning runner.
2. For a Qwen 3.8 27B batched verifier experiment, compare chain and candidate
   tree at C2 and C4 on M5. Bind the actual per-lane lengths, committed tokens,
   peak memory and token IDs. Use matched warm-state controls across builds
   before changing dispatch. The SGLang CUDA graph width table is specific to
   that backend.
3. Profile Flash Next warm prompt processing within its one-request envelope,
   recording restore and prefill times separately from first visible text.
