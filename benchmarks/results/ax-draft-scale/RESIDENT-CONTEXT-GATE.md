# Prompt-context admission for the MLX resident draft

AX Draft can use the independent 0.8B resident's final prompt representation to recognize requests that benefit from speculative decoding. The existing lexical gate gets the first decision. On a rejection, the optional gate probes the normal resident prefill and scores its last hidden row. A nonnegative score selects the resident and reuses its prepared state. A second rejection takes the regular target path. The 27B target still verifies each proposed continuation.

The experiment uses greedy single-request serving, the pinned Qwen 3.8 27B MXFP4 target, the source-refresh readout, three proposals and exact arithmetic for request-history copies. In the benchmark runner add `--ax-draft-resident-context-gate "$bench/resident-context-gate.safetensors"` to the existing resident prompt gate and MTP-tail configuration. The corresponding native variable is `AX_DRAFT_EXPERIMENT_RESIDENT_CONTEXT_GATE`.

## Measured coding transfer

The six Python functions stop at EOS or 192 output tokens. Decode throughput pools the tokens after the first over server decode time. Service throughput includes all returned tokens and server prefill time. Each configuration uses a fresh, warmed single-request server. The two lexical-only measurements bracket the candidate on M2.

| GPU and setting | Decode tok/s | Service tok/s | Identical to direct | Executed cases |
| --- | ---: | ---: | ---: | ---: |
| M2 Ultra, lexical only | 42.97 | 36.30 | 6/6 | 21/21 |
| M2 Ultra, fitted context gate | 53.36 | 43.28 | 6/6 | 21/21 |
| M2 Ultra, lexical only repeat | 43.23 | 36.49 | 6/6 | 21/21 |
| M2 Ultra, DFlash2 | 61.68 | 49.24 | 6/6 | same tokens |
| M4 Pro, lexical only, pilot | 22.06 | 18.75 | 6/6 | 21/21 |
| M4 Pro, context pilot | 32.18 | 25.45 | 5/6 | 21/21 |
| M4 Pro, DFlash2 | 42.47 | 31.72 | 6/6 | same tokens |

The pilot used separately extracted prompt features and has a different weight-file digest. The M4 pilot first differed on split fares at zero-based output index 50. Both GPUs retained 8/8 exact streams on the earlier long-code set. On M2 the fitted gate also retained 12/12 on later HumanEval. The six math and six chat controls all routed to direct decode and matched the direct streams.

Eight independently frozen mixed-format prompts cover four source-only requests and four other formats. The fitted M2 gate admitted the four coding requests and one prose request. It matched 8/8 direct streams and passed the 12 executable cases, with 38.78 decode and 33.85 service tok/s. The M4 pilot matched 8/8 and passed 12/12. Treat classification, token agreement, functional correctness and throughput as separate measurements.

## Fit and reproduction

Train with `python "$bench/train_resident_context_gate.py" "$small" "$output/resident-context-gate.safetensors"`. The fixture supplies 1,440 tokenized training prompts and 96 calibration prompts. Fit and calibration have distinct task text, and the trainer rejects repeated tokenized inputs. The 0.8B remains frozen. Ridge regression scores its L2-normalized final prompt row. The calibration threshold includes a 0.025 score buffer above the largest negative score. The selected fit classified 40/48 positives and 48/48 negatives on that calibration set. The eight mixed-format prompts and the six function prompts are separate from checkpoint selection.

The native-to-Python feature check on M2 compared the pilot score decision on 96 calibration and eight mixed-format prompts. All 104 decisions agreed. The minimum hidden-row cosine was 0.99968 and the maximum absolute score difference was 0.03914. Antigravity and Claude Code Opus 5.5 requested the final-row and normalization check. Both reviewed the M4 diagnostic alongside AX Code Qwen 4 Max. Grok Build returned HTTP 402.

[Measured request timings and token digests](resident-context-gate-runs.json) · [Mixed-format prompts and function cases](resident-context-transfer.jsonl) · [Six independent coding prompts](resident-transfer-functions.jsonl)

## Admission before MTP warmup

The context gate reads the final backbone row before preparing the MTP cache or gathering the prompt vocabulary. If it declines, the target can start immediately. On acceptance the same backbone cache and final row continue into the resident.

An M2 comparison ran the same 16 short requests in baseline/candidate/candidate/baseline order with four output tokens. All 64 outputs, selected routes and gate scores matched their corresponding controls. For the eight declined requests the mean time to first token per run was 198.99, 196.80, 196.61 and 199.48 ms. For the eight admitted requests it was 208.07, 208.51, 208.86 and 209.08 ms. The candidate kept 6/6 exact on the separate coding functions at 53.87 decode tok/s and 8/8 exact on the mixed set at 39.16 tok/s. These short-prompt differences measure prefill latency on this host.

The equivalent pilot feature audit on M4 preserved all 96 calibration and eight mixed-format routing decisions. Its minimum native/reference cosine was 0.99937 and its maximum absolute score difference was 0.03637. [Per-request prefill and feature measurements](resident-context-prefill-runs.json)

## Decode arithmetic on context-admitted requests

With the context gate loaded, add `--ax-draft-context-direct-decode` to run newly admitted requests with the native direct arithmetic scope during decode. The server flag is `AX_DRAFT_EXPERIMENT_CONTEXT_DIRECT_DECODE=1`. An explicit context admission carries the prepared cache. Lexically admitted and bypassed requests retain their previous profiles. Multi-row model and history-copy verification apply their own arithmetic settings. A proposal truncated to a single token still uses the exact two-row selective verifier. The comparison harness checks each request's admission, actual request profile, speculative activity, terminal status, complete streamed output and timing.

On M4 the original split-fares disagreement survived verifier margins from 0.125 through 1.0 and survived setting the multi-row model verifier to exact. A singleton trace cloned from the ordinary draft prefill reproduced the disagreeing sequence, including token 7903 at zero-based position 50, where direct generated 2216. Independently changing target prefill or the surrounding decode arithmetic recovered all six exact streams. These comparisons establish sensitivity to the arithmetic path. They do not identify one cache component as the cause. An early scope prototype failed the M2 request near EOS when the selected two-row verifier inherited the surrounding direct setting. Giving that verifier its required exact scope allowed the complete response to finish.

| Six independent functions | Decode tok/s | Service tok/s | Token exact | Functional cases |
| --- | ---: | ---: | ---: | ---: |
| M2 Ultra, AX with context decode scope | 53.44 | 43.37 | 6/6 | 21/21 |
| M2 Ultra, DFlash2 | 61.68 | 49.24 | 6/6 | identical outputs |
| M4 Pro, AX with context decode scope | 32.66 | 25.79 | 6/6 | 21/21 |
| M4 Pro, DFlash2 | 42.47 | 31.72 | 6/6 | identical outputs |

The same executable also matched 8/8 original long coding streams on both GPUs, at 36.08 tok/s on M2 and 17.14 tok/s on M4. On the six independent functions, three requests per GPU used the new decode scope and the three lexical admissions used the original scope.

Both engines generated the same 519 post-anchor tokens on each GPU. On M4 AX needed 167 verifier rounds, averaging 3.11 emitted tokens per round. DFlash2 needed 85 rounds and averaged 6.11. A wider native AX policy trained on 48 requests and calibrated on 16 reduced the later M2 HumanEval cohort from 368 to 328 rounds. The extra work took its decode rate from 52.11 to 51.79 tok/s. Selecting width from the committed token and prior acceptance before running the GPU proposal also lost throughput, at 51.33 versus 52.09 tok/s. Neither width policy was enabled.

Claude Code Opus 5.5, Antigravity and AX Code Qwen 4 Max reviewed the scope isolation. Their checks led to a distinct context-admission type, a separate native request-scope record and a comparison against lexical-only decisions. Grok Build returned HTTP 402. [Per-request comparisons, measured round cost and width controls](resident-context-decode-runs.json)

The same release subsequently matched direct on both GPUs for the two additional six-function coding suites (18/18 and 16/16 executable cases), the twelve later HumanEval requests and the eight mixed-format requests (12/12 executable cases). Both hosts matched the six math and six chat direct controls. The gate declined all of these requests. These measurements use the previously selected gate and decode arithmetic.

## Predicting the continuation after three resident guesses

A separate AX head uses 256 channels of the target state available before the committed anchor, five committed token IDs including the anchor, and three resident guesses. A 192-wide recurrent classifier predicts the next positions over a training-only vocabulary. Verification still uses the full target. Training used 28,460 positions. The coding development partition selected three extra guesses at joint probability 0.7. The model and policy were frozen before evaluating either transfer partition. Canonical replay assumes the first three guesses are correct and excludes windows without four observable future labels before EOS.

| Coding cohort | M2 Ultra off / on / off, decode tok/s | M4 Pro off / on / off, decode tok/s |
| --- | --- | --- |
| Six independent functions | 53.39 / 52.84 / 53.62 | 32.74 / 32.63 / 32.74 |
| Twelve later HumanEval requests | 51.92 / 51.13 / 52.47 | 32.25 / 32.37 / 32.26 |

Every output matched direct token-for-token. In a separate instrumented M2 run on the six functions, the extended block fired four times. All four resident prefixes matched, but the target accepted just two of the twelve additional guesses. On later HumanEval it accepted 57 of 99 additional guesses. The candidate reduced verifier calls from 368 to 354 there. The CPU classifier took about 0.12 ms per eligible round, while the wider target passes reduced end-to-end decode throughput on M2. The independent resident continues to use three model proposals in the main configuration.

The trainer takes three pairs of arguments, each consisting of a teacher capture directory and its prompt JSONL. Run `train_resident_block_tail.py --train TRAIN TRAIN_PROMPTS --earlier EARLIER EARLIER_PROMPTS --later LATER LATER_PROMPTS --output OUTPUT --reference-fixture` with NumPy, CPU PyTorch and safetensors. The fixture checks abstention, proposal IDs, EOS and remaining budget. The native prototype matched all 101 reference decisions, including all 51 extensions. A second fit reproduced every model tensor and its selected policy.

Claude Code Opus 5.5, Antigravity and AX Code Qwen 4 Max reviewed the method. Their comments prompted validation on real resident guesses and an independent check of the MBPP capture boundary. For one sampled position per request where anchor and successor differed, the full 27B readout of the stored row predicted the anchor on 95/95 fit and 24/24 calibration requests. Grok Build returned HTTP 402. [Per-request exactness, timings, offline fit and native acceptance](resident-block-tail-runs.json)

The standalone MLX continuation and CLI are available on branch `experiment/mlx-resident-block-continuation` at `bd4ed4219`. The release CLI accepted the fitted file via `--ax-draft-resident-block-tail` and reproduced the six M2 direct outputs at 53.60 decode tok/s. This run checked integration. The off/on/off measurements above establish the speed comparison. An independent trace on M4 also accepted two of twelve extra guesses on the six functions and 54 of 96 on later HumanEval.

## Variable continuation length from actual resident proposals

The optional continuation on branch `experiment/mlx-online-tail-width` at `66542ce7e` can stop after any of four extra guesses. The full target verifies the resulting prefix. Fitting used 48 MBPP requests and recorded both successful and rejected resident prefixes. The classifier receives the causal hidden row that emitted the anchor, the five committed IDs ending at that anchor and the three proposed IDs. The number accepted by the target is a training label. The policy requires 0.97 cumulative confidence. On 24 separate requests it offered 64 extra tokens and 55 agreed with the recorded continuation. The production Rust predictor matched all 568 held-out reference decisions, including shorter budgets and terminal-token handling.

A separate run recorded the actual 256 input channels directly from the M2 serving process on 119 requests. This allowed calibration to use every eligible generation position, including those after divergence from a Python rollout. Fitting on 95 requests selected the same checkpoint, limit and confidence threshold. On the remaining 24 requests the policy offered 88 extra tokens over 683 rounds, of which 71 matched. These are fixed-trajectory counts. The native comparisons below include the changed round boundaries.

| Coding suite | M2 Ultra off / adaptive / off, decode tok/s | M4 Pro off / adaptive / off, decode tok/s |
| --- | --- | --- |
| Six independent functions | 53.36 / 53.53 / 54.29 | 32.74 / 32.81 / 32.73 |
| Twelve later HumanEval requests | 42.39 / 52.89 / 52.60 | 32.27 / 32.46 / 32.13 |
| Eight original long-code requests | 36.17 / 36.54 / 36.53 | 17.12 / 17.11 / 17.12 |

Every arm matched direct greedy output on its own host. On the six independent functions the model avoided one verifier round per host. The first M2 control on later HumanEval ran much slower than the repeat with the same 368 rounds. The 42.39 tok/s control cannot support an isolated treatment estimate. The six-function M2 rate fell within the two controls and the M4 rate rose by under 0.3%. Claude Code Opus 5.5, Antigravity and AX Code Qwen 4 Max reviewed the assumptions and checks. Grok Build returned HTTP 402. [Per-prompt exactness, times and fit results](resident-variable-tail-runs.json)

## Supplemental arithmetic admission

Branch `experiment/mlx-arithmetic-admission` at `498dc29f5` adds an optional second classifier after both the original lexical and context gates decline a request. It scores token counts from the full prompt and its last 32 tokens, then uses the existing resident prefill and context decode arithmetic for newly admitted requests. The frozen 0.8B draft and full 27B verifier serve these requests. Fitting used GSM8K training stories, numeric stories paired with non-computational instructions and measured direct/resident examples. Calibration admitted six measured positive requests and no negative calibration examples. The evaluation also included ordinary conversational prompts.

| M2 Ultra | Off / on / off, decode tok/s | Full streams equal to direct |
| --- | --- | --- |
| Six arithmetic requests | 35.42 / 48.27 / 35.53 | 6/6 |
| Six conversational requests | 36.04 / 36.38 / 36.16 | 6/6 |
| Six independent coding functions | 54.32 / 54.32 / 54.54 | 6/6 |

The new classifier admitted all six arithmetic prompts and one conversational prompt. The coding controls retained their previous routes. The six arithmetic output hashes match the prior direct references with validated final integer answers. This small set uses a consistent answer-format instruction. [Prompt-level routes, token hashes and end-to-end times](resident-arithmetic-admission-runs.json)

A frozen-gate follow-up selected 20 GSM8K test questions by sorting question hashes with prefix `ax-arithmetic-extra-v1/`. Selection used no performance or routing results. At a 192-token cap on M2, direct decoding reached 35.29 tok/s and the candidate reached 47.23 tok/s (+33.8%). All 20 full streams matched. Both produced 19/20 correct final integers on a separate answer line. Both hit the cap before completing the twentieth answer.

On M4 Pro the six arithmetic prompts ran at 15.65 / 28.15 / 15.64 tok/s with the gate off / on / off. The enabled gate matched direct on 5/6 math prompts, 5/6 conversational prompts and 6/6 coding functions.
