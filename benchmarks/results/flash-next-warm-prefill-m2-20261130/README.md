# Flash Next repeated-prompt prefill on M2 Ultra

The three prompts from the [M5 HTTP comparison](../qwen38-m5-peer-20261125/)
have 65, 84 and 133 input tokens. On an M2 Ultra with the ordinary 16-token
KV block size, repeating any of them recomputed the full prompt. A disjoint
64-token control restored the entire prompt from L1 on both repeats. The
instrumented server matched the baseline's output IDs and text on all 12
requests at this block size.

With one-token blocks and the same total token capacity, all four prompts
restored from L1 on both repeats. The first visit to the prose prompt already
differed at the fifth generated ID (7849 at block size 16, 13698 at block
size 1). Each configuration reproduced its own result on both repeats. This
geometry fails the output-identity comparison and remains experimental.

## Measurements

Each number is the median of the two repeat visits to the same prompt.
Native first token and first nonempty OpenAI text came from independent
processes. Visit 1 had zero reused tokens for every case in every native run.

| Prompt | Tokens | Reused per repeat, 16 / 1 | Candidate native first token (ms), 16 / 1 | Candidate first text (ms), 16 / 1 | Candidate L1 restore (ms), 16 / 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 65 | 0 / 65 | 644.89 / 33.77 | 649.90 / 33.88 | — / 5.97 |
| Math | 84 | 0 / 84 | 805.77 / 33.14 | 804.36 / 33.59 | — / 5.74 |
| Prose | 133 | 0 / 133 | 1120.94 / 33.11 | 1117.39 / 33.77 | — / 6.02 |
| Aligned code | 64 | 64 / 64 | 33.90 / 33.41 | 34.25 / 33.02 | 5.99 / 5.91 |

On the candidate, the three unaligned repeats at block size 16 spent
610, 771 and 1086 ms respectively in prefill forward (two-visit medians).
All observed full restores reported zero prefill forward time. The new
`ax_mlx_prefix_cache_flash_next_restore_wall_us` counter sums successful
direct L1 rehydration, validation and adoption on the host. Each measured
hit restored once. Lookup, queueing, failure handling and subsequent device
completion fall outside this interval. Use the hit and reused-token counters
to distinguish a miss from a duration that rounded to zero.

The patch also avoids a per-layer cache clone when recurrent state would
reject a trim to an earlier positive position. All native requests reported
zero blocked trims. These timings cannot quantify the clone saving.
This is a small functional experiment with fixed run order on M2 Ultra.
It does not establish a throughput improvement over the baseline, explain a
peer engine's timing, or qualify either setting on M5.

## Method and replay

- M2 Ultra 192 GB, macOS 27.2.1, MLX 0.32.4, internal SSD. All 49 members
  of the Flash Next MXFP4 pack at `ff2a28485eb89bb60e8fe35dd6c65c51e63ee7b3`
  matched the [publisher inventory](../flash-next-priority-short-drain-m2-20261123/mxfp4-inventory.json).
  See the [verification receipt](pack-verification.json).
- Rust 1.99.1 release servers with the accelerated SHA-2 feature.
  Baseline SHA-256 was `d3484dda0c06f0f4c23bc11613bf223f2abacca9a43cbe8380919e1d55fbb59f`
  from the [previous experiment](../prefix-restore-controls-20261130/restore-accounting/).
  Candidate SHA-256 was `9ae74b22db3fee1d550c65c6ae41b0c07c320fef08fd463efc91f24ed90c6f35`.
- Six fresh, resident, single-slot servers ran serially. Each configuration
  used the native stream first, then the OpenAI completions stream. Server
  order was baseline (16 × 1024), candidate (16 × 1024), candidate (1 × 16384).
  Each process ran the unrelated `short-answer` warmup and then three
  consecutive visits to each case. The aligned control uses the last 64 IDs
  of the code prompt and starts with a different token. This short workload
  exercises a fraction of the configured 16,384-token capacity.
- The driver submits the same input IDs to each endpoint, uses greedy sampling
  and requires eight generated tokens. It verifies the native prompt echo and
  output identity, checks OpenAI completion usage and finish reason, and
  rejects changes between repeated visits to the same case.

From the repository root, set `PACK` to the pinned pack directory and use a
fresh process and output path for each observation. Run the native and text
commands separately, restarting the server between them. Add
`--block-size-tokens 1 --total-blocks 16384` to the candidate server for the
one-token experiment.

```sh
cargo build --release --locked -p ax-engine-server --features accelerated-sha2
target/release/ax-engine-server --host 127.0.0.1 --port 46471 --mlx \
  --model-id flash-profile --mlx-model-artifacts-dir "$PACK" \
  --max-concurrent-requests 1 --mlx-mtp-policy disabled \
  --disable-ngram-acceleration --stream-experts off

# In a second shell, select native or text to match this fresh server.
RESULTS=benchmarks/results/flash-next-warm-prefill-m2-20261130
python "$RESULTS/profile.py" --mode native --pack "$PACK" \
  --corpus benchmarks/corpora/serving/qwen38_dflash2_paired.jsonl \
  --base-url http://127.0.0.1:46471 --output native.json
```

The [offline comparator](compare.py) reconstructs and checks every input
against its recorded digest and uses the sibling project's
`check_model_regression.py compare-greedy` at revision
`d09a46e0ef2054e47661459422c025e094cedfa9`. It matched 12/12 native
sequences across builds and 9/12 across geometries. OpenAI text hashes
showed the same case-level divergence. Raw receipts retain the per-visit
timings, tokens or text hashes, and route counters or stream usage.

```sh
python "$RESULTS/compare.py" ../ax-engine-sglang replay-identity
diff -ru "$RESULTS/identity" replay-identity
```
