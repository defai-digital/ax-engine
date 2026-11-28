# Request routing for the resident AX Draft

The experimental router selects a path before prefill. It estimates how many output tokens the verified resident model will deliver per round. Admitted requests use the rank-32 AX readout with two 0.8B backbone proposals and one MTP proposal. Other requests take the runner's ordinary prefill and decode. The benchmark disables generic n-gram and packaged MTP speculation, so those requests decode directly on the 27B target. At inference the router reads only prompt token IDs. It needs neither a request label nor a preliminary model pass.

The routing features are the square roots of token counts in 4,096 buckets, normalized by the square root of the token count. One vector covers the prompt and another covers its last 32 tokens. The small ridge model scores them once on the CPU. The runner checks the gate only for otherwise eligible greedy, complete, cold prefills. The separate resident model still occupies memory when its route is inactive. Requests taking the direct path skip resident prefill and request cache allocation.

The mixed-request test exposed an interaction with direct decode startup. Direct pipelining can consume the prefill anchor to prepare the next token. The speculative verifier needs that same anchor outside the target cache. The runner now starts the direct pipeline only for requests without an active AX Draft state.

## Training

The target and resident recordings cover 1,006 different tokenized requests. Teacher-forced labels replay the deployed draft arrangement and full-vocabulary affine 6-bit readout on canonical target prefixes. Every round respects EOS, its bonus or correction token, and the recorded budget. Rollouts retain the full prompt for the MTP head. The native MTP warmup cap is 256 tokens, and 30 training prompts exceed that length. Rolling cache arithmetic, margin-triggered singleton rechecks, and runtime latency are measured separately in serving.

Of the 1,006 requests, 805 fit the coefficients, 101 select the regularization and 100 calibrate a one-sided allowance for overprediction. The selected ridge penalty is 1.0. The tuning mean absolute error is 0.320 tokens per round, compared with 0.531 for a constant predictor. The gate subtracts 0.612 tokens per round, the 91st sorted overprediction residual among the 100 calibration requests. Its pre-existing break-even estimate is 2.317 tokens per round (35.7 tok/s, 59 ms per resident round and a 10% reserve). The packed offset includes both the break-even threshold and the allowance.

The calibration responds to optimistic canonical yield estimates seen with an initial uncalibrated model. The two HumanEval cohorts and existing chat fixtures informed the investigation. They have disjoint full prompts and IDs from training, and the coding cohorts share template families with the training data. The nine-request transfer set was written after selecting the calibration rule. It covers three differently worded requests each in coding, math and chat. These small suites do not establish domain-wide performance.

## Native serving

### M2 Ultra, 192 GB

| Suite | Direct tok/s | Routed tok/s | DFlash2 tok/s | DFlash2 exact | Routed exact | Resident requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Later HumanEval | 35.42 | 51.02 | 61.31 | 12/12 | 12/12 | 12/12 |
| Earlier HumanEval | 35.44 | 55.46 | 67.03 | 12/12 | 12/12 | 12/12 |
| Original code, 256 tokens | 35.85 | 35.99 | — | — | 8/8 | 2/8 |
| Chat | 35.76 | 35.86 | 37.12 | 4/6 | 6/6 | 0/6 |
| Multilingual chat holdout | 35.76 | 35.86 | 36.34 | 7/8 | 8/8 | 0/8 |
| Alternating chat and code | 35.94 | 41.22 | — | — | 4/4 | 2/4 |
| New coding, math and chat | 35.84 | 35.82 | 48.76 | 9/9 | 9/9 | 0/9 |

### M4 Pro, 64 GB

| Suite | Direct tok/s | Routed tok/s | DFlash2 tok/s | DFlash2 exact | Routed exact | Resident requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Later HumanEval | 15.79 | 29.70 | 41.13 | 12/12 | 12/12 | 12/12 |
| Chat | 15.98 | 15.95 | 24.17 | 4/6 | 6/6 | 0/6 |
| Multilingual chat holdout | 15.97 | 15.97 | 23.29 | 4/8 | 8/8 | 0/8 |

Both hardware runs use MLX 0.32.4, a Rust 1.99.1 release build and the pinned 27B MXFP4 target. Every gate decision and score is cross-checked against Python on the exact served token IDs (absolute tolerance 1e-8). Each measured request also reports whether speculation was active. All directly routed requests have zero drafted tokens. The M5 Max was unreachable. The RunPod account reported zero running B200 pods during the final MLX comparison.

On the later HumanEval set the M2 Ultra resident needs 397 verification rounds and DFlash2 needs 223. The earlier M2 cohort and both chat suites confirm that request routing can keep the fast code path for these coding templates and preserve direct token streams on chat prompts where forcing the resident path changed the output. Its chat throughput tracks direct decoding. The gate leaves the 0.8B model's proposals unchanged on admitted requests.

### Static resident control on M2 Ultra

| Suite | Forced resident tok/s | Forced exact | Routed tok/s | Routed exact | Faster service path selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat | 29.19 | 4/6 | 35.86 | 6/6 | 6/6 |
| Multilingual chat | 28.54 | 7/8 | 35.86 | 8/8 | 8/8 |
| Later HumanEval | 51.04 | 12/12 | 51.02 | 12/12 | 12/12 |

Faster service path counts compare each measured direct and forced-resident wall time, including prefill. The JSON also includes the sum of the faster per-request times and paired, prompt-resampled decode-rate intervals. For later HumanEval, median time to first token was 575.5 ms for direct, 580.2 ms for routed, and 552.3 ms for DFlash2. Throughput is the aggregate across measured decode times.

On the original eight 256-token coding requests, only 2/8 used the resident model and 8/8 matched direct. All nine differently worded coding, math and chat requests took the direct route and 9/9 matched direct. Token equality compares generated IDs. These fixtures have no independent answer grader.

The direct reference is specific to each GPU. With the same server, MLX libraries and prompt files, direct streams matched across the two machines on 11/12 later HumanEval requests, 0/6 chat requests and 3/8 multilingual chat requests. Each table compares with the reference from its own machine.

The M4 Pro also ran alternating chat and code at budgets of one, two and eight tokens through the streaming and nonstreaming native endpoints. Both settings of the generic n-gram switch matched the corresponding direct prefix on all 12 requests each. Short budgets can disable n-gram speculation independently of this switch.

The original 96-token transfer test clipped all three math answers before their conclusions. With a 768-token limit on the M4 Pro, all three stopped at EOS on the direct path and gave the correct final answers of 120 square units, a greatest common divisor of 2, and 9:36. This checks three final answers from the target model.

## Where the code throughput goes

On the 12 later code requests the adapted hybrid has 388 rounds in canonical replay. Granting it perfect accuracy at the third proposal alone reduces this to 369. Perfect accuracy at only the first or second proposal gives 355 or 357 rounds respectively. Granting perfect selection whenever the correct token is among the top four at all three depths reduces the simulation to 329 rounds. Those simulations omit selection, verification and cache costs, and the precise round counts can differ from native serving.

To isolate width, a prototype chained the resident model's own MTP hidden row into another MTP step, leaving the two backbone proposals and the target verification protocol intact. All widths matched 12/12 on the M2 Ultra. On the M4 Pro the four-proposal variant matched 11/12. Its output for long-code-data-054 differed from direct decoding at token 18. Widths three and five matched 12/12.

| Hardware | Proposals | Decode tok/s | Verification rounds |
| --- | ---: | ---: | ---: |
| M2 Ultra | 3 | 50.98 | 397 |
| M2 Ultra | 4 | 47.48 | 360 |
| M2 Ultra | 5 | 43.48 | 340 |
| M4 Pro | 3 | 30.02 | 387 |
| M4 Pro | 4 | 28.91 | 358 |
| M4 Pro | 5 | 29.15 | 331 |

The three-proposal serving lane took 59.3 ms per round on average. At its measured cost it would need at most 330 rounds to match DFlash2, or at the same 397 rounds it would need 49.3 ms per round. Wider chains save target passes but cost more time per pass. The tested MTP extension stays out of the serving implementation.

Mean native wall time in milliseconds on the M2 Ultra, from a separate diagnostic executable. Timers bracket the existing proposal, verification (including prefix restoration and margin rechecks), and resident commit fences. The logger runs after those timers. Only the 12 measured requests are counted.

| Proposals | Draft ms | Verify and restore ms | Resident commit ms | Rechecks |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 7.51 | 51.33 | 0.08 | 16/397 |
| 4 | 8.28 | 60.94 | 0.09 | 20/360 |

Verification and cache restoration took 87.1% of the three timed stages at width three. Holding this work and its round count fixed, even eliminating the other two stages and all remaining overhead would yield only 58.9 tok/s on these requests. Closing the measured code gap requires fewer target passes, cheaper target verification, or both.

Claude Code Opus 5.5 xhigh, Antigravity and AX Code Qwen 4 Max reviewed the calibration, prefill routing and bootstrap interaction. Grok Build returned HTTP 402. The one-sided calibration residual is an empirical allowance. Its coverage on new prompt families and other hardware is unmeasured.

[Per-request score, token hash, timing, calibration and phase receipts](resident-prompt-gate-runs.json).

[History-copy serving, fresh executable coding tasks and the retrained resident readout](RESIDENT-HISTORY-COPY.md).

## Reproduce

Use the captures and rank-32 adapter from the [resident readout experiment](RESIDENT-READOUT-ADAPTER.md). The teacher directory includes the tokenized prompts, aligned sequences, and target states. The resident capture contains the corresponding sequences and small hidden rows.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/train_resident_gate.py" "$teacher" "$train_small" "$small_pack" \
  "$adapter" "$gate"
python "$bench/probe_hybrid_depth.py" "$small_pack" "$adapter" "$captures" \
  --fresh "$earlier_prompts" "$earlier_teacher" --later "$later_prompts" "$later_teacher"
```

Add `--ax-draft-resident-gate "$gate"` to the resident-adapter benchmark command. The harness reads the native decision for each request, checks its speculation telemetry and records the decision and score. For the measured direct fallback configuration, it passes `--disable-ngram-acceleration` to the server and disables its generic MTP policy. Each comparison uses the same release executable, target weights and prompts. Decode throughput divides the sum of post-anchor tokens by the sum of server generation times. Time to first token and total service time include the request's prefill.
