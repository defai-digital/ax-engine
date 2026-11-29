# Refreshing the AX resident draft on real Python prefixes

The 27B target verifies proposals from a separate 0.8B backbone and its MTP head. This experiment retrains the AX rank-64 adapter for the two backbone proposals. The goal is to improve the number of accepted tokens per verifier call at the same serving cost.

## Data and alignment

The capture program selected one function from each of 128 distinct Python standard-library files. It ranked function names by deterministic hash and retained up to 224 tokens per function. Starting with token 16, 21,240 positions had enough context and a following token. At 15,992 positions the target itself chose the source anchor given the preceding source tokens. These positions supply extra depth-zero training examples.

For anchor at position i, the target feature is its post-normalized hidden row at i−1, the small model feature is its row at i, and the label is the target's greedy prediction at i. Both models consume the same causal prefix. The source file's next token may differ from this label. Each retained window had zero exact 24-token spans in common with the prompts and continuations of the original development partition and both held-out cohorts. Shorter common idioms and semantic overlap remain possible.

## Training and canonical replay

Both arms start from the deployed rank-64 adapter. For each training position the existing 6-bit adapter readout supplies seven hard negatives, and the target label gets an eighth slot. Updates fit a correction to these frozen starting logits and penalize departures from the starting hidden-state adjustment. Both arms run 600 AdamW updates with identical sampling seeds. Each minibatch has 64 noncoding and 192 coding examples. The mixed-data arm replaces the last 64 on-policy depth-zero coding examples with teacher-forced depth-zero source examples. The first 192 examples use the same depth mixture in both arms. The third proposal continues to use the frozen 0.8B MTP head.

| Training and checkpoint rule | Coding development rounds | Earlier held-out rounds | Later held-out rounds |
| --- | ---: | ---: | ---: |
| Deployed readout | 643 | 387 | 387 |
| Best generated-only refresh, 350 steps | 634 | — | — |
| Selected mixed-data refresh, 350 steps | 631 | 385 | 381 |

Selection compares development rounds and then complete three-token prefixes across both arms and the baseline. The selected model matched the first token on 1,079 of 1,208 later positions, compared with 1,063 for the deployed readout. Complete three-token prefixes rose from 722 to 737. The two held-out cohorts each have 12 HumanEval requests. Canonical replay omits rolling-cache drift, live prompt copies and verifier latency. Native generation is required to establish a throughput gain.

## Native throughput

The selected checkpoint replaced the deployed adapter with the same target, resident pack, candidate vocabulary, prompt router and release executable. In the 12 later HumanEval prompts it reduced the native M2 Ultra verifier count from 374 to 368. Decode throughput was 54.31 and 53.72 tok/s, compared with 53.41 in the previous adapter's final run. The M4 Pro count dropped from 363 to 358 and the repeated runs reached 33.35 and 33.26 tok/s, compared with 32.54 previously. Every one of these runs matched its host's direct stream on 12/12 requests. The historical DFlash2 rates on the same prompts are 61.49 on M2 and 42.43 on M4.

On M2 the refreshed model retained 8/8 on the long coding prompts at 36.52 tok/s. On the two six-task Python cohorts it retained 6/6 at 49.46 and 43.05 tok/s, passing all 18 and 16 functional checks respectively. On M4 the two six-task cohorts reached 26.48 and 21.03 tok/s, with 6/6 exact and all 34 function checks passing. The original eight long coding prompts matched 7/8 on that GPU at 17.22 tok/s. The M4 matrix request diverged at the same index as with the original router and adapter. These functional-suite rates were close to those of the previous adapter. A second training process selected the same checkpoint and reproduced both held-out score dictionaries. Its largest selected-weight difference was 1.2e−7. The unselected 600-step mixed checkpoint differed by one second-token hit and had the same round count. Repeating the first three source captures reproduced every token, label and activation.

The selected adapter SHA-256 is `b5e50037b4837f9a4536811453863aaa4b583b760088285e0a51ee8adbb24279`. Pass its safetensors file through the existing `--ax-draft-resident-adapter` benchmark option.

## Choosing the next width from the last accepted prefix

A separate opt-in prototype shortened a round to two guesses after a total miss or extended it to four after a full three- or four-token acceptance. An intermediate result reset the width to three, and history-copy rounds reset the controller. Each bound was tested independently and then together, using the original adapter. On the six coding development requests, the fixed width of three yielded 58.77 tok/s on M2, compared with 58.68, 56.39 and 55.98 for the short, long and combined rules. All four arms matched 6/6. On M4 the four rates were 36.46, 36.22, 36.16 and 36.30. Each matched 5/6. The four-token upper bound saved some verifier calls but made the complete decode slower. This policy stayed out of the server.

## Rechecking uncertain target rows

A separate native test forced the resident on all eight original long coding prompts and varied the verifier's minimum top-two margin. At 0.125, 0.25 and 0.5, respectively, M2 Ultra matched 6/8, 7/8 and 6/8 direct streams. M4 Pro matched 4/8, 2/8 and 3/8. M2 decode rates were 38.31, 35.66 and 34.64 tok/s, and M4 rates were 22.00, 21.37 and 19.90. The same-hardware direct output supplies each reference. The launch harness explicitly forwards the higher thresholds into the native process. Greedy output parity did not improve monotonically.

On the original frozen prompt router the compact head kept 8/8 on M2 and reached 7/8 at 17.23 tok/s on M4. The M4 matrix task first diverged at output token 219. An arithmetic threshold alone could not restore full parity across these fixtures. The extra source training changes proposal quality and does not guarantee parity.

## Follow-up training on coding continuations

Each experiment started from the selected source-refresh adapter. The development set comprises 24 coding prompts. The earlier and later sets each comprise 12 separate prompts. The numbers below count simulated verifier calls. The evaluator counts a third-token hit only when the first and second proposals also matched. Checkpoint selection used development rounds and then the number of three-token prefix hits.

| Training change | Development rounds | Earlier rounds | Later rounds |
| --- | ---: | ---: | ---: |
| Source-refresh baseline | 631 | 385 | 381 |
| Distill target scores on eight competing tokens | 629 | 380 | 384 |
| Add a layer-15 target signal to the first two guesses | 628 | 386 | 385 |
| Train the resident MTP third-token correction | 624 | 380 | 380 |

The target-layer experiment compared layers 15, 31, 47 and the final target hidden state on identical training rows. Aligned taps existed at 735 of 2,113 development positions. Missing rows used the source-refresh baseline. The selected layer improved development rounds but increased rounds on both holdouts.

The third-token adapter used 31,713 training positions, of which 26,106 followed two correct guesses. The selected 600-step checkpoint used the ordinary domain-weighted mixture and a residual scale of 0.5. On the two holdouts, the count of fully matched three-token prefixes rose from 883 to 933 and from 737 to 783. The modest change in verifier rounds illustrates why prefix hit counts alone cannot establish native throughput. These are offline coding experiments. [Development checkpoints and held-out replay scores](resident-source-followup-replay.json)

## Native verifier and resident cache timing

Each control → variant → control sequence used the same release executable, source-refresh checkpoint and 12 later coding prompts. The verifier variant selected the final target hidden row on the GPU and submitted it with the greedy decision. The resident cache variant combined deferred MTP transitions into a single batched KV update. The two sequences used separate executables.

| GPU | Verifier staging off → on → off (tok/s) | Batched MTP cache off → on → off (tok/s) | Exact on every run |
| --- | --- | --- | --- |
| M2 Ultra | 54.31 → 54.48 → 53.80 | 54.36 → 54.13 → 54.27 | 12/12 |
| M4 Pro | 33.34 → 33.36 → 33.34 | 33.35 → 33.27 → 33.33 | 12/12 |

All runs used 368 target verification rounds on M2 and 358 on M4. Neither scheduling change produced a clear speed improvement across hosts. The unmodified refreshed adapter achieved 58.55 tok/s on the earlier coding cohort on M2 and 36.25 tok/s on M4. Each host matched 12/12 direct streams.

The M2 math and chat fixtures each matched all six direct streams. All six math outputs ended in the expected integer. The router sent every math and chat request to direct decode, at 35.19 and 35.98 tok/s respectively. These runs establish fallback parity on those prompts. [Per-request token hashes, decode times, verifier counts and math answers](resident-verifier-submission-runs.json)

## Source data for the second proposal

We added 384 functions and methods to the original 128 windows. The 512 distinct token streams contain 83,130 usable positions. In 48,544 positions the 27B teacher predicted both consecutive source anchors. For the second proposal, training takes the target state from before the first anchor and the small model state after the second. The label is the teacher's next greedy token. All candidate banks include the label and seven competing tokens from the deployed readout. No captured window shared a contiguous 24-token span with the development or two evaluation cohorts. Ten windows shared at least one such span with an earlier training window; shorter and semantic overlaps are possible.

Both arms started from the published source-refresh adapter. A minibatch contained 64 generated noncoding rows, 128 generated coding rows, 32 source first guesses and 32 second guesses. The last group supplied either generated coding rows or consecutive teacher-confirmed source rows. These controls match depth, sample count and optimizer schedule. They do not match example difficulty or classify reachability under the resident's first guess. The source arm at 350 steps won on coding development with 630 simulated rounds versus the starting checkpoint's 631. The earlier and later coding holdouts stayed at 385 and 381. The additional data improved the development prefix count but has yet to reduce either holdout's verifier count.

To reproduce, pass `--extend-from "$source_data" --windows 384` when capturing to a new directory. Run the refresh program with the published source-refresh adapter as its baseline, the expanded directory as its source input and `--source-depth-one`. Claude, Antigravity and Qwen reviewed alignment and the matched control. The source audit checked every window's index alignment and measured exact overlap after their review. Grok returned HTTP 402. [Source counts, overlap and held-out metrics](resident-source-depth-replay.json)

## Third-token adapter in native decoding

The selected MTP correction ran after the small model's final MTP norm and before its 6-bit candidate projection. It uses the same pre-round target state as the first two proposals. On earlier HumanEval, target verification dropped from 362 to 358 rounds on both GPUs. The measured decode rates rose from 58.55 to 59.00 tok/s on M2 and 36.25 to 36.58 on M4 across separate executables. All four runs matched 12/12 direct streams. On later HumanEval, the same-binary off/on/off rates were 53.86/54.40/54.35 on M2 and 33.36/33.42/33.25 on M4. The correction saved one round on each machine and retained 12/12. These small differences do not establish a general speed gain.

Both six-task coding suites still matched direct and passed all 34 functional checks on each GPU. Long-code parity stayed at 8/8 on M2 and 7/8 on M4. The last training row for proposal depth two uses `targets[i] = generated_tokens[i + 1]` and target history at `i - 2`. Python and Rust both adjust the post-norm MTP state, and the native tensor loader requires three depth rows. These checks resolve the indexing and norm-order questions raised in QA. Selection used the full vocabulary and the serving comparison used the smaller production vocabulary. [Per-request native metrics and function checks](resident-tail-native-runs.json)

## Why the M4 matrix output diverged

A diagnostic server kept a separate cache from the same prefill and advanced it with one target token per call. The resident route reproduced its original 256-token output exactly. Its first difference from both the saved direct stream and the diagnostic singleton was token index 219. The current round had proposed three tokens. It rejected the first and already performed its low-margin singleton recheck at row zero.

Running that singleton again from the resident's pre-round cache produced token 9057, exactly what the resident emitted. Starting the same verifier block with the independently advanced cache produced token 2397, as did direct decoding. This identifies accumulated differences in the target cache as sufficient to change the decision on this request. Retrying the same singleton from the same cache cannot recover the direct token. Partial cache swaps gave mixed results. The attention-cache swaps could not run on this storage layout, so the experiment does not isolate one responsible layer or tensor. Diagnostic shadow timing includes a second target execution and is excluded from throughput comparisons. [First differing row, cache interventions and output hashes](resident-m4-matrix-shadow.json)

## Verifier arithmetic for copied spans

The resident proposes up to three model tokens. The history-copy branch proposes four to seven previously seen tokens. A prototype selected the Qwen exact arithmetic profile on the longer copy windows and kept the usual throughput arithmetic for model proposals. On the original eight fixed-length coding prompts, this configuration matched the direct stream on 8/8 requests on both M2 Ultra and M4 Pro. Decode rates were 36.19 and 17.13 tok/s, compared with 36.52 and 17.22 on the refreshed control. The control had matched 8/8 and 7/8 respectively.

On the M4 matrix prompt by itself, applying the profile to all multi-token windows first differed from direct at index 180. Applying it only to model-sized windows first differed at index 51. Applying it only to copy-sized windows matched all 256 tokens at 20.80 tok/s. The control first differed at 219 and decoded this prompt at 21.13 tok/s. These are results on known regression cases. The profile name describes kernel selection and does not guarantee token parity across workloads. [Matched output hashes, rates and window controls](resident-copy-arithmetic-runs.json)

### Opt-in native copy profile

Add `--ax-draft-exact-copy-verify` alongside `--ax-draft-resident-copy` in the comparison harness. The server setting is `AX_DRAFT_EXPERIMENT_EXACT_COPY_VERIFY=1` with resident history copying enabled. The runner selects arithmetic by proposal source. Only a multi-row history copy uses the Qwen exact profile. Model-generated blocks use the throughput profile. A singleton fallback drops the window guard and inherits the decode call's exact scope. The two window profiles write to the same target cache. This switch does not establish equivalence to sequential target arithmetic.

| Release binary, decode tok/s | M2 Ultra | M4 Pro | Same-host token parity |
| --- | ---: | ---: | ---: |
| Original eight coding requests | 36.33 | 17.13 | 8/8 on each |
| Later HumanEval | 51.93 | 32.15 | 12/12 on each |
| First six function tasks | 46.46 | 24.96 | 6/6 on each |
| Second six function tasks | 41.98 | 20.56 | 6/6 on each |

Both hosts passed all 34 executable checks on the two function suites. Historical DFlash2 throughput on the same later HumanEval prompts was 61.49 and 42.43 tok/s respectively. The existing throughput profile remains the default.

A third six-function suite was frozen before running the native release. On M2, direct, AX and DFlash2 all produced the same six streams and passed all 21 checks. Decode throughput was 35.37, 43.39 and 61.68 tok/s respectively. On M4 the three lanes also matched all six streams and passed all 21 checks, at 15.72, 22.05 and 42.47 tok/s respectively. The frozen router bypassed the resident on three requests. On the three admitted requests, AX processed 294 decode tokens in 96 speculative rounds at 52.68 tok/s. DFlash2 processed those tokens in 50 rounds at 60.65 tok/s. The remaining three ran at 35.26 tok/s on the AX route and 63.08 tok/s with DFlash2. Supply the frozen JSONL to `--prompts` with `--output-tokens 192 --respect-eos`. Only its input token IDs are sent to inference. [Frozen prompts and function cases](resident-transfer-functions.jsonl) · [Release binary, per-request hashes, decode timings and functional checks](resident-copy-profile-release.json)

Claude Code Opus 5.5 xhigh, Antigravity and AX Code Qwen 4 Max reviewed arithmetic scope and cache ownership. Grok Build returned HTTP 402. The focused Rust suite passed 21 tests and skipped three model-dependent probes. The native benchmarks used the actual model packs on both hosts.

## Cost of extending the three resident proposals

A diagnostic used the six M2 coding development prompts (653 decode tokens). Each round started with the ordinary three model guesses. The existing independent history-copy path stayed enabled in all arms. The diagnostic supplied known direct tokens at positions four onward, only while the emitted prefix still matched the reference. In the conditional arms it widened the verification window only when the first three guesses also matched. Both the tail tokens and the conditional test use information unavailable during inference. The measurements include native verification and draft cache catch-up. They omit the cost of predicting the extra tokens and computing an actual decision rule.

| M2 development arm | Decode tok/s | Verifier rounds | Drafted tokens |
| --- | ---: | ---: | ---: |
| Standard width three | 59.15 | 176 | 609 |
| Always extend to five | 58.72 | 139 | 720 |
| Conditionally extend to five | 64.23 | 139 | 620 |
| Always extend to seven | 61.47 | 110 | 749 |
| Conditionally extend to seven | 70.21 | 110 | 613 |

All five runs matched direct on 6/6 streams. At width seven the conditional and unconditional runs used the same 110 rounds. Conditional extension avoided evaluating 136 unsuccessful proposal positions and saved 1.32 seconds. This result prioritizes predicting when a longer window will pay for itself. A causal lookup using up to six preceding token IDs, training-source counts and request-local continuations predicted too few extra correct tokens in a separate calibration replay. The calibrated policy selected width three. That screen used an older rank-64 checkpoint and modeled latency.

Two distillation fits also tested changes to existing 0.8B parameters without adding inference operations. They fitted the final normalization gain or the last feedforward projection on 65,839 depth-labeled examples. The MXFP4 arm kept the existing group scales and checked a bit-exact encode/decode round trip on the original packed tensor. The first fit perturbed too many quantization codes. A second fit scaled its updates by each group's quantization step and applied Adam bias correction. Its selected normalization checkpoint improved complete three-token matches on development from 1,409 to 1,412, with 631 rounds for both checkpoints. Earlier and later held-out round counts stayed at 385 and 381. In M2 native serving the selected checkpoint again used 368 later HumanEval rounds and 96 rounds to serve the three resident-selected requests in the six-function transfer suite. The deployed checkpoint is unchanged. [Development timings, token hashes, training ablations and causal screen](resident-extension-dev.json)

### Per-round cost and learned fourth and fifth proposals

A second M2 release build timed proposal construction, target verification and resident cache commit on the six development requests. It recorded the exact proposed IDs and the accepted prefix length for every measured round. Startup warmups were excluded by matching the prompt and request instance, the direct stream's anchor at the logged offset and the per-request serving round count. The entire measured stream matched direct in all five arms. The timers cover host-visible execution through the existing synchronization points.

| M2 rounds with an incorrect first-three-token prefix | Rounds | Mean propose (ms) | Mean verify (ms) | Mean resident commit (ms) |
| --- | ---: | ---: | ---: | ---: |
| Always extend to five | 50 | 8.0 | 72.0 | 0.1 |
| Conditional width five | 50 | 8.3 | 52.8 | 0.1 |
| Always extend to seven | 34 | 10.1 | 91.8 | 0.1 |
| Conditional width seven | 34 | 10.1 | 52.7 | 0.1 |

The M4 direct comparison qualified only the conditional width-five diagnostic on all six streams (41.98 tok/s). The width-three control reached 36.88 tok/s on 5/6 and conditional width seven reached 46.09 tok/s on 5/6.

A recurrent resident MTP head produced positions four and five after the two ordinary backbone proposals and the standard third-token MTP proposal. A separately trained rank-64 residual changed the last two readouts. Training used only pre-existing training requests, the gold continuation and seven mined alternatives. The corrected fourth and fifth positions consumed the target history available at the start of the speculative round. The two-step MTP attention retained the preceding predicted hidden state and the speculative K/V rows. A development-only selection chose step 600. Relative to frozen width five, complete five-token matches rose from 516 to 585 out of 1,298 earlier coding positions and from 391 to 448 out of 1,208 later positions. Teacher-forced later verifier rounds fell from 316 to 306.

On M2, native width three decoded the six development requests at 58.94 tok/s. Frozen width five reached 53.34 and trained width five reached 52.22. All three matched every direct output. The trained fixed-width model decoded the earlier and later 12-request cohorts at 53.50 and 49.11 tok/s with 12/12 exact on each. In a separate exact-copy build, requiring a third-proposal margin of 1, 3 or 5 before extending yielded 51.10, 52.94 and 53.93 tok/s on development, versus 55.37 for the same binary at width three. All four matched 6/6. Fixed width three remained the selected deployment setting. [Training, native token hashes and per-phase timings](resident-long-mtp-runs.json)

## Reproduction

Use the baseline, matched 27B teacher captures, 0.8B captures and tokenized prompts from the resident readout experiments. The capture program reads the active Python interpreter's standard library. Compare the recorded module, function, source and tokenizer digests when reproducing on a different installation. Generated activations and source snippets stay local.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/capture_resident_source.py" "$target" "$small" "$source_data"
python "$bench/refresh_resident_adapter.py" "$small" "$baseline" "$source_data" "$output" \
  --train "$train_small" "$train_prompts" "$train_teacher" \
  --fresh "$earlier_small" "$earlier_prompts" "$earlier_teacher" \
  --later "$later_small" "$later_prompts" "$later_teacher"
```

Claude Code Opus 5.5 xhigh, Antigravity and AX Code Qwen 4 Max reviewed alignment, source overlap and the generated-only control. Grok Build returned HTTP 402 for exhausted credit.

[Training, source hashes and native verifier-margin receipts](resident-source-refresh-runs.json) · [Deployed resident setup](RESIDENT-VOCABULARY.md)
