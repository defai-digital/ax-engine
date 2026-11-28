# History copies for the resident AX Draft

The optional `--ax-draft-resident-copy` route proposes a contiguous span already present in the same request. It can reuse code from the prompt or from previously emitted tokens, including across a prompt/output boundary. It uses only the most recent 4,096 committed tokens. It looks for the longest matching suffix from six through sixteen tokens, breaks ties by recency, and offers four through seven tokens for target verification. It truncates at the first terminal token and leaves room for the target correction or bonus. If no span qualifies, the regular 0.8B backbone and MTP head supply the proposals.

A verified copy queues its original anchor and only the accepted prefix for the resident model. The next resident forward consumes this queue alongside its new anchor. Once the queue reaches 32 tokens a resident step must catch up before copying again. The 27B target always commits its own verified prefix. The optional request gate still chooses whether to use the resident path at all.

## Greedy serving on MLX

Throughput in tok/s pools post-anchor tokens over the server's decode time. Parentheses show whole token streams matching direct greedy generation on the same hardware. Each arm restarts the server and warms up. The earlier and later sets contain 12 held-out HumanEval-derived tasks each, capped at 128 output tokens or EOS. The six new Python tasks use a 256-token cap or EOS. The M2 Ultra has 192 GB and the M4 Pro has 64 GB. Both use MLX 0.32.4 and the same release executable, target weights, request router and existing rank-32 adapter for the baseline and copy comparison.

| Hardware | Suite | Direct | Resident | Resident with copies | DFlash2 |
| --- | --- | ---: | ---: | ---: | ---: |
| M2 Ultra | Earlier HumanEval | 35.52 (12/12) | 53.95 (12/12) | 56.36 (12/12) | — |
| M2 Ultra | Later HumanEval | 35.57 (12/12) | 48.94 (12/12) | 51.18 (12/12) | 61.47 (12/12) |
| M2 Ultra | New Python tasks | 35.19 (6/6) | 46.23 (6/6) | 48.89 (6/6) | 67.18 (6/6) |
| M4 Pro | Earlier HumanEval | 15.80 (12/12) | 33.14 (12/12) | 34.31 (12/12) | — |
| M4 Pro | Later HumanEval | 15.81 (12/12) | 30.19 (12/12) | 30.86 (12/12) | 42.45 (12/12) |
| M4 Pro | New Python tasks | 15.63 (6/6) | 24.26 (6/6) | 25.93 (6/6) | 46.94 (6/6) |

The later suite was repeated for both resident arms. On M2 Ultra, the repeat reached 50.94 tok/s with resident proposals and 51.64 tok/s with copies. The first pair used 397 and 380 verification rounds. On M4 Pro, the repeat reached 30.54 tok/s with resident proposals and 31.00 tok/s with copies. The first pair used 387 and 370 verification rounds. The first M2 measurements overlapped a release unit-test build on the CPU. The repeat ran after the build completed. Exactness is relative to the local direct reference. The M5 Max was unreachable and RunPod reported no running B200.

## New Python tasks on M2 Ultra

Two tasks edit a supplied function and four synthesize a new function. The task IDs, tokenized prompts and expected function calls are in the [fixture](resident-copy-code.jsonl). We decoded each output, removed an outer Markdown fence if present, and executed the function in an isolated Python process against the fixed examples.

| Route | Decode tok/s | Exact streams | Tasks passing every case | Cases passed |
| --- | ---: | ---: | ---: | ---: |
| Gated resident | 46.23 | 6/6 | 6/6 | 18/18 |
| Gated resident with history copies | 48.89 | 6/6 | 6/6 | 18/18 |
| DFlash2 | 67.18 | 6/6 | 6/6 | 18/18 |
| Direct | 35.19 | 6/6 | 6/6 | 18/18 |
| Always resident | 53.61 | 6/6 | 6/6 | 18/18 |
| Always resident with history copies | 57.08 | 6/6 | 6/6 | 18/18 |
| Gated retrained resident with history copies | 49.37 | 6/6 | 6/6 | 18/18 |

On the M4 Pro the gated resident, gated copy, retrained gated copy, direct and DFlash2 routes each passed the same 18/18 checks.

The gate sent four of the six requests to the resident path. The two edits accepted 51/56 and 39/42 copied tokens. The run-length task rejected all seven copied tokens proposed to it. The other three tasks recorded zero copied tokens. Forcing the resident route on these six tasks improved aggregate throughput further. Other fixtures in the [request routing experiment](RESIDENT-PROMPT-GATE.md) show the cost and parity loss from forcing the same resident model on chat.

The frozen rank-32 adapter and the lookup use no DFlash2 weights. The independent DFlash2 comparison uses the target's packaged adaptive route. Prompt reuse is disabled for all arms. A canonical simulation of request-local copies reduced the earlier resident round count from 387 to 359 and the later count from 388 to 369. This replay truncates a candidate at a terminal token before deciding whether it qualifies. An initial screen that checked EOS only during verification counted one additional round on the later set. Native timings include lookup, target verification and deferred resident catch-up.

To reproduce, add `--ax-draft-resident-copy` to the [resident routing benchmark](RESIDENT-PROMPT-GATE.md#reproduce). Use the same server without the flag for the resident control. For the new fixture use `--prompts benchmarks/results/ax-draft-scale/resident-copy-code.jsonl --output-tokens 256 --respect-eos`.

[Per-request token hashes, timings, verification counts and function checks](resident-history-copy-runs.json).


## Longer code and fixed-length chat

The same M2 release server reran the original eight code requests at 256 tokens, and both chat suites at 128 tokens, with their fixed-length policy. Throughput is post-anchor tok/s.

| Suite | Routed exact | Resident requests | Copied tokens accepted / proposed | Routed | Direct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original code | 8/8 | 2/8 | 3 / 56 | 35.64 | 35.84 |
| Chat | 6/6 | 0/6 | 0 / 0 | 35.92 | 35.96 |
| Multilingual chat | 8/8 | 0/8 | 0 / 0 | 35.98 | 36.01 |

## Target verification kernel layouts

A separate M2 Ultra prototype varied SIMD groups per threadgroup and output columns per SIMD group in the existing MXFP4 window Metal kernel. The two random seeds each compared sixteen layouts on the actual first layer's feed-forward and gated-delta weights, using four activation samples, five warmup sweeps and sixteen timed sweeps for each shape. Only modes with bit-identical FP16 results to the original geometry on all checked outputs could qualify. Selection required at least 4.5% speedup on each seed. Four-row verification retained the existing configuration. Eight-row copies qualified on three matrices. Relative to two SIMD groups and two columns per group, the smaller of the two speedups was 17.1% for gate/up, 9.1% for down and 9.4% for gated-delta input.

The same diagnostic executable ran the later coding cohort with the original layout, the selected layouts and the original layout again. Throughput was 51.20, 51.82 and 51.63 tok/s respectively. All three produced 12/12 exact streams and the same number of verification rounds per request. These numbers measure the full decode including resident catch-up. The isolated kernel percentages apply only to the qualifying eight-row projections.

The same three-run test on the M4 Pro measured 30.02, 30.59 and 31.09 tok/s. All matched 12/12 and had identical per-request round counts. The variant fell between the two M4 controls. The measurements support keeping the changed kernel layouts in the prototype.

## Training the resident readout

The existing rank-32 adapter trained only on positions where gold was in the frozen top eight. The follow-up uses the seven hardest frozen negatives plus gold for every training position. Across all 41,567 positions in fit and development, 3,463 gold tokens fell outside the initial eight candidates. All 33,322 fit positions can contribute to this loss. Training samples the two backbone depths. The third proposal comes from the frozen MTP head. Development replays full-vocabulary argmax and that MTP head on canonical prefixes. Both rank choices, 32 and 64, use seed 42 and the original prompt-disjoint fit/development split. Checkpoint and scale selection use only the 24 development coding requests. Multiple changes distinguish this recipe from the previous rank-32 training.

The selected rank-64 adapter took 600 updates and uses scale 1.0. The canonical development round count changed from 648 to 643. The original rank-32 model was selected using a different development objective. The independent reproduction of this training script matched all development metrics. Its largest selected-weight difference was 2.4e-07.

| Hardware | Suite | Copies with original adapter | Copies with retrained adapter |
| --- | --- | ---: | ---: |
| M2 Ultra | Earlier HumanEval | 56.36 (12/12) | 56.15 (12/12) |
| M2 Ultra | Later HumanEval | 51.18 (12/12) | 51.78 (12/12) |
| M2 Ultra | New Python tasks | 48.89 (6/6) | 49.37 (6/6) |
| M4 Pro | Earlier HumanEval | 34.31 (12/12) | 34.45 (12/12) |
| M4 Pro | Later HumanEval | 30.86 (12/12) | 31.30 (12/12) |
| M4 Pro | New Python tasks | 25.93 (6/6) | 25.92 (6/6) |

M2 Ultra measured changes from retraining were -0.4% on earlier, +1.2% on later, +1.0% on new.

M4 Pro measured changes from retraining were +0.4% on earlier, +1.4% on later, -0.1% on new.

On the later M2 suite, the original readout in the repeat with source counters accepted 118 of 150 copied tokens.

On the later cohort, the retrained copy path on M2 Ultra delivered 1,201 post-anchor tokens in 380 rounds. At its observed average round cost, matching DFlash2 would allow at most 320 rounds. If the count stays at 380, the time budget is 51.4 ms per round. On M4 Pro the corresponding budgets are 272 rounds at the observed average cost, or 74.0 ms at 370 rounds. These break-even calculations hold output length fixed.

The router weights and threshold stay fixed for the two readouts. On directly routed requests both readouts are bypassed. Running the same direct comparison on each host controls for hardware-dependent changes in greedy output.

Use the old adapter, quantized 0.8B pack, 27B teacher recording and matching resident capture from the [adapter experiment](RESIDENT-READOUT-ADAPTER.md). The output directory is created by the trainer. Select the checkpoint listed by the resulting summary and pass it as the resident adapter alongside the copy flag.

```sh
python benchmarks/results/ax-draft-scale/train_hybrid_readout.py "$small_pack" "$teacher" "$train_small" "$adapter" "$output_dir"
```

Claude Code Opus 5.5 xhigh reviewed the source changes. Antigravity and AX Code Qwen 4 Max reviewed the design and served results. Grok Build returned HTTP 402 because its usage balance was exhausted. All performance claims use the measured serving output.
