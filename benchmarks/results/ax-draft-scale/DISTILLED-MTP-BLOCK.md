# AX distilled MTP draft block on MLX

AX fitted a narrower gated FFN inside the 27B target's supplied recurrent MTP head. Attention and other weights come from that head. The independent AX 0.8B resident uses a separate architecture. Neither candidate uses DFlash2 weights. The trained FFN retains 8,192 of 17,408 channels. Output regression on coding continuations compensates for discarded channels before serving. Width selection used 18 development tasks after fitting on 77 tasks. On 24 other tasks, 2,053 of 2,086 first proposals matched the parent and 2,002 matched the recorded target continuation.

The selected long-chat candidate uses the `mlx-ffn8192-v1` draft block and its `long-chat-readout-49152.json` head. The selected MLX verifier is implemented on `experiment/mlx-fitted-ax-verifier` at `15990f509`. To reproduce its serving policy with `qualify_fitted_draft.py`, set `--depth 1 --bits 4 --history-tail supported --margin 0 --replay checkpoint --grouped-replay`. The head can be regenerated with `fit_long_chat_readout.py`, using `multilingual-mixed.json` as the parent, `coding-mtp-readout.json` as the protected vocabulary and the frozen training prompts and teacher tokens. Its SHA-256 is `3054f56b8371f2425fd0b17097a7ded65891647138dba0823f094226a273d612`. [Training prompts](fitted-long-chat-training.jsonl) · [Teacher continuations](fitted-long-chat-teacher.jsonl) · [Verifier results](#singleton-checkpoint-recovery-on-the-newer-long-conversations)

The following measurements are development results. M5-or-later performance qualification is pending.

| Native greedy cohort | GPU | Parent / AX fitted / parent repeat, decode tok/s | Fitted full streams equal to direct |
| --- | --- | --- | --- |
| Six independent functions | M2 Ultra | 63.72 / 62.83 / 63.84 | 6/6 |
| Twelve later HumanEval requests | M2 Ultra | 64.82 / 66.12 / 65.19 | 12/12 |
| Eight original long-code requests | M2 Ultra | 51.26 / 51.65 / 51.26 | 7/8 |
| Six independent functions | M4 Pro | 35.90 / 35.82 / pending | 6/6 |

For the six functions DFlash2 previously reached 61.68 tok/s on M2 and 42.47 on M4. These DFlash2 measurements were collected separately. The fitted block needed 127 verifier rounds on each host for the six functions, compared with 121 for the parent. The M2 long-code URI stream first differed from direct at zero-based output position 91 in both the fitted and parent arms.

A second fit reduced the FFN to 2,048 channels using a rank-64 correction. It matched 1,978 of 2,086 target tokens on the same held-out first-step replay. Both trainers and the quantized projection loader are on branch `experiment/mlx-distilled-draft-block`. Timing uses warmed generation and excludes the first token. [Checkpoint bindings, fit partitions, per-request time and output hashes](distilled-mtp-block-runs.json)

## AX causal verifier development checks

Commit `06965bc62` on `experiment/mlx-fitted-ax-verifier` feeds proposals from the 4-bit fitted block to AX’s causal verifier. At proposal depth four, all six independent functions and all twelve later HumanEval requests matched direct greedy decoding on both M2 Ultra and M4 Pro. Each check compares the token sequence and finish reason against a direct run on the same machine. On the eight long-code requests with a fixed cap of 256 tokens, five matched on M2 Ultra and four on M4 Pro. The long-code cohort still needs work.

The experiment branch includes `qualify_fitted_draft.py`. A fixed `--depth` permits development checks on either machine. On M5 or later, `--tune-prompts` selects the depth on separate prompts before comparing AX with DFlash2 twice per frozen suite. The report records decode and service throughput and counts exact streams.

Commit `81ca06e8b` keeps the target on direct greedy prefill. The fitted head takes its prompt history from the same forward, replaying only the target’s final layer on a private cache when direct prefill omits hidden rows. Eight-token boundary checks with prompt lengths 1, 73 and 1,121 matched direct on M2 Ultra. The earlier two-pass control used separate whole-target prefills and reproduced the original first-divergence positions on both chips.

| Long code, 256 output tokens per request | AX singleton control | Four proposals, throughput verifier | Four proposals, row-exact verifier |
| --- | ---: | ---: | ---: |
| M2 Ultra | 8/8 | 5/8 | 7/8 |
| M4 Pro | 8/8 | 4/8 | 3/8 |

Each cell counts identical token streams and finish reasons against direct greedy decoding from the same binary on the same machine. The singleton control proposed zero tokens. On M2 the remaining row-exact mismatch was the cursor task at index 94. Both four-proposal arms actually proposed tokens on every request. These development results isolate the divergence to multi-token execution or the state that it retains. M5 speed and the preferred arithmetic on M5 remain open. [Per-request hashes, first differences, proposal counts and model identity](fitted-verifier-development.json)

### Replay from the start of a verification block

On the M4 Pro cursor request, AX’s throughput verifier first diverged at output token index 94. Its low-margin tail recheck chose token 8900. Replaying the same inputs one at a time from the start of that block chose 1144, as did a separate singleton trajectory from target prefill and the free-running direct reference. The recorded block started at physical offset 128 and accepted two of four proposals. This identifies a cache-state difference inside that block.

A prototype rebuilt the target state one token at a time for partially accepted or uncertain blocks. With row-exact window arithmetic on M2 Ultra it matched direct on all eight 256-token long-code requests, proposing 2,768 tokens and accepting 1,341. Decode throughput was 21.23 tok/s versus 35.69 for direct. The throughput window with the same recovery matched seven of eight on M2 Ultra and six of eight on M4 Pro. Recovery limited to uncertain tails is under evaluation. These are development measurements.

### Selective replay and grouped submission

Limiting recovery to low-margin tails restored 7/8 long-code streams on M2 Ultra in either verifier mode. On M4 Pro it restored 4/8 with the throughput verifier and 3/8 with the row-exact verifier. The M2 log-parsing task identified a second source of divergence. At output index 169 the speculative path and a singleton replay from the current block boundary both chose 958. The singleton trajectory from initial prefill chose 1910, matching free-running direct decode. The retained state had therefore diverged before this block.

Commit `b6cbe9ca2` also allows the row-exact verifier to submit the known singleton inputs for a partially accepted block together. If an intermediate prediction differs, it discards provisional KV and rebuilds only through the first mismatch. On M2, serial and grouped submissions both matched 8/8, took 699 rounds and reached 21.64 and 21.86 decode tok/s respectively. On M4 they both matched 4/8. These runs do not qualify M5 throughput. [Per-request comparisons, binary hashes and diagnostic token IDs](fitted-prefix-recovery.json)

### Same-executable comparison and teacher-forced verification

On M2 Ultra the independently fitted 8,192-channel MTP block at depth four reached 65.53 and 65.43 decode tok/s on the six independent coding functions. DFlash2 reached 61.55 and 61.50 tok/s on the same executable and prompts, with AX/DFlash2/DFlash2/AX ordering. Each arm matched the direct token stream and finish reason for every function. The functions passed 21 of 21 deterministic cases. Including prompt processing, service throughput was 51.50/51.44 tok/s for AX and 49.15/49.11 for DFlash2. The pooled decode ratio was 1.064. Resampling the six prompts with both repeats kept together gave a 95% interval of 0.970–1.130. These measurements describe this workload on development hardware.

On M4 Pro, a diagnostic replaced the learned proposals with greedy singleton target predictions from an independently advanced cache. On the heap prompt at a 40-token cap, the margin-recheck verifier diverged at output index 17 even with these proposals. At block offset 33, row 4, the recheck emitted 421 while both teacher-forced singleton references chose 1332. Turning off the recheck recovered the first 40 tokens on that prompt. With the real learned proposals and 256-token raw prompts, disabling rechecks matched 5/8 compared with 4/8 for the original verifier. The remaining mismatches preclude a lossless throughput claim on this workload.

The layer audit also compared all five rows at cursor offset 37. Computing all 64 layers one token at a time produced zero difference across every checked hidden state versus singletons starting at the same boundary. On the short sort diagnostic, serializing four layers still differed at token 5. Sixteen and 64 layers both matched through token 64. [Model identity, paired measurements, functional cases and diagnostics](fitted-native-controls.json)

On the separate twelve-request HumanEval-derived cohort, both AX passes and both DFlash2 passes reproduced all direct streams. AX reached 65.59 and 65.77 decode tok/s versus 61.19 and 61.26 for DFlash2 on M2 Ultra. The paired ratio was 1.073 with a prompt-bootstrap 95% interval of 1.052–1.092. Five direct streams reached the common 128-token cap. This evaluates decoding parity and speed on the captured continuations. Functional grading above applies to the separate six-function suite.

The fixed-length long-code comparison used 14 prompts and 256 generated tokens per request. DFlash2 matched all 14 direct streams on both passes at 45.91 and 45.89 decode tok/s on M2 Ultra. AX matched 10/14 on each pass at 46.34 and 46.27 tok/s. Its first differences recurred at the same zero-based indices on both passes: URI 91, cursor 94, log 169 and projection-code-1 113. The four changed streams prevent an equal-output speed comparison. A short GPU state test overlapped the first AX pass. The [per-request measurements](fitted-native-controls.json) include both repeats.

### Learned proposal depth on raw coding requests

On M2 Ultra, the eight original 256-token coding requests reached 8/8 at 47.40 decode tok/s with one learned proposal per round. Three proposals reached 7/8 at 50.87 tok/s, four reached 5/8, and seven reached 8/8 at 33.40 tok/s. DFlash2 reproduced all eight at 46.02 tok/s in each saved pass. The width screen followed the same-binary DFlash2 comparison.

On all fourteen raw requests, depth one matched 13/14 at 47.38 and 47.26 tok/s. Both passes first diverged on the weather-station parser at output index 113. The two depth-one runs matched 6/6 on the independent functions at 51.76 and 51.84 tok/s, and 12/12 on the later cohort at 51.91 and 51.83 tok/s. Four proposals were faster on both shorter cohorts.

At the parser's first disagreement, a depth-one low-margin fallback selected token 57. A singleton from the live cache also selected 57, while a singleton advanced from target prefill selected 220. Running the whole request with exact pair arithmetic, or with the original throughput arithmetic and the extra margin recheck disabled, recovered the first 126 direct tokens. Replaying uncertain tails with throughput arithmetic still diverged at index 113.

The M4 Pro same-binary control also completed. DFlash2 matched 4 of the 14 same-host direct streams at 30.24 decode tok/s. These development results use a separate reference on each chip. [Per-request results and diagnostic controls](fitted-width-controls.json)

With the low-margin recheck disabled, a fresh same-executable AX/DFlash2/DFlash2/AX comparison at one learned proposal reproduced 13/14 versus 14/14 in both passes. AX reached 49.76/49.63 decode tok/s, DFlash2 45.92/45.94. AX recovered the weather-station parser but first differed on the URI task at index 91 in both passes. The outputs differ, so this comparison does not establish a lossless speed gain. With four learned proposals and rechecks disabled, an independent screening run recovered the original eight at 47.92 tok/s.

In the M4 Pro cursor audit, the fitted row-QMV route constructed 272 projection graph nodes for five target rows at offset 37. Each row already differed from its same-boundary singleton at layer zero. Running the GDN recurrence row by row as well gave the same first differing layer on all five rows. These observations motivate comparing the intermediate projections and attention output before changing the target arithmetic. [Per-request results and matched controls](fitted-width-controls.json)

The [twelve frozen HumanEval input-ID sequences](fitted-humaneval-continuations.jsonl) reproduce the prompt-file hash in the measurement receipt. The independent six use [the transfer function inputs](resident-transfer-functions.jsonl). To reconstruct the full fourteen in order, concatenate [the original eight raw prompts](mlx-long-code-prompts.jsonl) followed by [the six projection prompts](selective-projection-fresh-prompts.jsonl).

### Math and chat with the learned head active

On six arithmetic questions at a 128-token ceiling, both AX runs proposed tokens on every question. All six answers ended before the cap and their final integer matched the answer key for direct, AX and DFlash2. Both speculative decoders also reproduced every direct output token and stop reason. AX reached 59.53 and 59.64 decode tok/s and DFlash2 reached 58.83 and 58.91 on M2 Ultra. The paired ratio of 1.012 had a prompt-bootstrap 95% interval of 0.938–1.092. [Answer key and prompts](compact-mtp-math.jsonl) · [Per-question timing, grades and proposal counts](fitted-domain-controls.json)

The six chat requests activated the learned head in every AX run. The AX passes each matched 5/6 direct streams at 32.92 and 32.90 decode tok/s, with a difference on the budget conversation. The DFlash2 passes each matched 4/6 at 35.97 and 36.15 tok/s, with differences on the budget and Chinese reading-group conversations. Direct reached 35.81 tok/s. Five direct answers reached the common 128-token ceiling. This experiment measures captured continuation parity and leaves full-answer quality open.

With four learned proposals per round, the target accepted 357 of 1,214 proposed chat tokens (29.4%) in each pass. The two Chinese conversations accounted for 113 of 561 (20.1%). At the same depth, arithmetic reached 288 of 396 (72.7%), and the six coding functions reached 404 of 500 (80.8%). Each rejected suffix still incurs draft and verifier work. [Chat and arithmetic counters](fitted-domain-controls.json) · [Coding counters](fitted-native-controls.json)

On the two Chinese continuations (256 tokens total), 108 target tokens were absent from the 32,768-row coding shortlist. A 49,152-row readout retaining every existing token and alternating Han and other tokenizer ranks after adding disjoint chat training tokens reduced the missing count to 52. The same-size rank-only control missed 98. This counts representable target tokens and does not measure the head’s probability of choosing them or the cost of the larger projection. [Inputs and measured continuations](fitted-domain-controls.json)

### Calibrating the single-proposal margin

At the two known first divergences, the raw verifier's winning margin was 0.015625 on both requests. It selected token 471 at row zero on URI; direct chose 23336. It selected token 220 at row one on the weather-station parser, which agreed with direct. The effects of rechecking earlier rounds matter because each round changes the next cache boundary.

Of the active thresholds 0, 0.015625, 0.03125, 0.0625 and 0.125, the smallest to recover both 126-token calibration prefixes was 0.03125. At this fixed threshold the first full 256-token run on M2 Ultra reproduced all fourteen direct streams at 48.83 decode tok/s. This includes the two selected failures and twelve other raw requests. Prior same-host DFlash2 runs reached about 45.9 tok/s. This comparison spans executables. The exact-stream result is a development result pending repeated matched comparison and M5 qualification. [Threshold trials and per-request receipts](fitted-margin-controls.json)

### Same-executable replication of the selected margin

On M2 Ultra, direct greedy decode reached 35.70 tok/s. AX, DFlash2, DFlash2 and AX then ran on the same executable, with the same target and 256 generated tokens for each of fourteen requests. Both decoders proposed tokens on every request and all four passes reproduced every direct token and stop reason. AX reached 48.86 and 49.06 decode tok/s. DFlash2 reached 46.07 and 46.02. The pooled AX decode improvement was +6.3% (95% prompt-bootstrap interval +2.6% to +9.8%). Including prefill, AX reached 46.84 and 47.02 service tok/s, and DFlash2 reached 44.28 and 44.24.

Two of the fourteen requests served to select the threshold. Among the other twelve, both decoders also matched every stream twice and the pooled decode difference was +5.5% (95% interval +2.0% to +8.6%). At the same fixed depth of one, AX matched 6/6 short functions at 52.12 tok/s and 12/12 HumanEval continuations at 52.49 tok/s. The faster short-code runs above used depth four. A new [eight-request raw-code cohort](fitted-prospective-long-code.jsonl) was frozen after calibration for a prospective comparison. [Per-request timings and output hashes](fitted-margin-controls.json)

### Native bilingual draft readout comparison

The 49,152-row mixed Han and non-Han readout reached 34.06 and 34.12 decode tok/s on M2 Ultra. Both runs reproduced 5/6 direct conversations. The 32,768-row coding head, timed between them, reached 32.99 tok/s and matched 5/6. The target accepted 369/1,166 mixed-head proposals per pass (31.6%), compared with 357/1,214 (29.4%) for the coding head. The same-size rank-only expansion matched 4/6. All heads first diverged at token 82 of the budget conversation. Prior same-executable DFlash2 runs reached 35.97 and 36.15 tok/s. Five direct conversations hit the 128-token cap. [Per-conversation timing, token digests and proposal counts](fitted-chat-head-controls.json)

### Prospective long-code check

Eight new coding requests were committed before benchmarking at 256 tokens per request. On M2 Ultra, AX reached 49.64/49.39 decode tok/s and DFlash2 reached 48.22/48.17. Each decoder matched 7/8 direct streams on each pass. Both generated token 3542 in place of direct token 1122 at zero-based index 144 of the quoted-record parser. The complete outputs of the two speculative decoders matched one another on every request. Their paired decode difference was +2.7%. The direct agreement requirement failed on this suite. [Frozen prompts](fitted-prospective-long-code.jsonl) · [Per-request digests and timings](fitted-prospective-long-runs.json)

### Teacher-supported head at 32,768 rows

Using 3,974 assistant continuation positions from 128 separate chat-training prompts, AX replaced 8,192 parent rows. It preserved every parent row used by the 77 coding-fit tasks, every nonzero prior and the byte and special-token rows. The resulting head matched 5/6 direct chat streams at depth four, reaching 33.59 decode tok/s. In the same executable, the larger mixed head reached 34.09 at 5/6.

With one proposal and margin 0.03125, the compact head reached 44.18 tok/s. DFlash2 reached 36.16. Both produced identical outputs to one another on all six requests and matched the direct baseline on four. Switching dynamically between one and four proposals reached 40.74 tok/s at 4/6.

The audit found two types of divergence on exact score ties. On the quoted-record parser, the raw verifier selected direct token 1122. The recheck from the live boundary selected 3542. On the budget conversation, the raw verifier selected direct token 3487 at offset 184, row two. A singleton replay from the same block boundary also selected 3487. The tail recheck from the partially committed target window selected 16556. [Training, native output digests, per-request timings and first differing decisions](fitted-chat-head-controls.json)

### Online direct rounds and first-proposal calibration

An optional controller compared target-only and four-proposal rounds inside each request, caching the target-only input rows for the next draft step. On M2 Ultra it matched 4/6 and 4/6 direct streams at 37.29 and 36.96 decode tok/s. DFlash2 reached 36.10 with 4/6 exact. Fifteen fitted-route tests, including private-cache reentry with pending accepted rows, ran on the M4 development unit.

For a separate readout experiment, AX recorded the top eight first-position draft logits and the verified next token on 128 chat-training requests. The fitter used positions before the first divergence from an independently recorded target and excluded repeated warmup rows. It fit compact-vocabulary bias offsets on 1,237 positions and selected the regularization on 417 positions from eight separate prompt groups. The frozen parent picked the teacher token on 274/417 development positions and the selected correction on 279/417. The 2,380 changed biases share the original 32,768-row projection. These are development ranking counts for the first proposal. [Configuration, native counters and fit receipt](fitted-chat-head-controls.json)

### Exact finite ties on chat

With exact finite ties retaining the original target argmax, the 32,768-row teacher-supported head at depth one matched 5/6 direct chat streams at 44.69 decode tok/s on M2 Ultra. The wider bilingual head at depth four matched 6/6 at 34.64 tok/s. These are single-pass screens against the earlier same-host direct reference. The budget prompt and the quoted-record parser motivated this setting. [Per-request output digests and throughput](fitted-chat-head-controls.json)

### Long coding after keeping exact ties

At one proposal and margin 0.03125, keeping finite ties matched 8/8 of the newer raw coding streams at 49.73 decode tok/s and 14/14 of the earlier streams at 49.08 tok/s. These are single passes against the earlier M2 Ultra direct references. The quoted-record prompt informed this change. It is development data for this variant. [Full output digests and timings](fitted-prospective-long-runs.json)

### Two-proposal chat candidate

At two proposals and margin 0.03125, the 49,152-row bilingual readout matched all six direct conversations at 41.37 decode tok/s and 36.09 service tok/s on M2 Ultra. This was the first middle-depth candidate to clear the development screen. Its settings were frozen for same-executable repetition and the separate multilingual suite. With one proposal the bilingual readout matched 5/6 at 43.94 tok/s. With four proposals the compact teacher-supported head matched 6/6 at 34.04 tok/s and the larger bilingual head matched 6/6 at 34.64 tok/s.

At output index 22 of the reading-group conversation, one-proposal verification selected 134519 on a margin of 0.015625. Its partial-cache recheck also selected 134519. Both a singleton replay from the block boundary and the direct trajectory selected 102283. Four-proposal verification had an exact tie on the same output position and selected 102283. [All head and depth screens with per-request counters](fitted-chat-head-controls.json)

### Replicated two-proposal chat result

Direct, DFlash2, AX, AX and DFlash2 ran on the same M2 Ultra executable with the previously selected two-proposal bilingual head. AX matched 6/6 and 6/6 direct token streams and stop reasons at 41.63 and 41.60 decode tok/s. DFlash2 matched 4/6 and 4/6 at 36.21 and 36.20. Service throughput including prefill was 36.30/36.28 for AX and 32.17/32.18 for DFlash2. 5 of 6 direct answers reached the 128-token cap. On the 4 requests whose outputs matched direct in every pass, the paired AX/DFlash2 decode ratio was 1.186 (95% prompt-bootstrap interval 1.134–1.218). [All timings, output hashes and mismatches](fitted-chat-head-controls.json)

### Separate multilingual evaluation

Direct, DFlash2, AX, AX and DFlash2 ran on the same M2 Ultra executable with the previously selected two-proposal bilingual head. AX matched 5/8 and 5/8 direct token streams and stop reasons at 39.45 and 39.44 decode tok/s. DFlash2 matched 7/8 and 7/8 at 35.89 and 35.90. Service throughput including prefill was 37.13/37.13 for AX and 33.98/33.99 for DFlash2. 7 of 8 direct answers reached the 256-token cap. On the 4 requests whose outputs matched direct in every pass, the paired AX/DFlash2 decode ratio was 1.125 (95% prompt-bootstrap interval 1.069–1.179). [All timings, output hashes and mismatches](fitted-chat-head-controls.json)

### Candidate-row FP32 audit

A native M4 Pro diagnostic gathered the tied target output rows, dequantized them and recomputed their dot products with the batch hidden state in FP32. Across three probed prompts, four emitted positions had a finite tie. The raw tie choice matched the singleton target on the same input history once. Rescoring matched it three times. On the reading-group prompt at offset 98, the singleton selected 97033, outside the pair {102283, 134519}. Rescoring those two output rows could not recover the singleton choice. This small diagnostic retains the existing output policy. [Token IDs, scores and singleton decisions](fitted-chat-head-controls.json)

### Tracing the three multilingual differences

On the museum and Traditional Chinese theatre prompts, the raw verified token matched direct at the first difference. A singleton replay from the start of that same block confirmed the raw choice. The recheck from a partially committed window replaced it with a different token. Both raw top-two margins were 0.015625. The affected rows were the second row of the museum window and the third row of the theatre window. On the Spanish market dialogue, direct selected 10838 and AX emitted 220 at output index 57. The raw window selected 10838 and a singleton from the same block boundary chose 220. [Per-prompt scores, cache comparisons and tied vocabulary rows](fitted-chat-head-controls.json)

### Multilingual recovery screen

After inspecting the earlier eight multilingual prompts, we compared five verification settings against their original direct token streams and stop reasons on M2 Ultra. Keeping each raw verified winner matched 7/8 at 39.86 decode tok/s. The remaining divergence was the Traditional Chinese theatre dialogue at index 235. Replaying uncertain prefixes matched 6/8 at 39.44 tok/s, grouped replay matched 6/8 at 39.33 tok/s, and replaying partial windows matched 5/8 at 25.99 tok/s. Restricting prefix replay to tail rows matched 7/8 at 39.39 tok/s. These single-pass results use development data. [Per-request digests, timings and mismatches](fitted-chat-head-controls.json)

The same bilingual head at two proposals, with replay restricted to tail rows, matched 6/6 on the earlier chat suite at 41.53 decode tok/s and 8/8 on the newer raw coding suite at 50.85 tok/s. On the earlier multilingual eight it matched 7/8 at 39.39 tok/s. A separate rule that refreshed KV from the block boundary while retaining the raw winner matched 6/6 at 41.18 tok/s and 7/8 at 39.24 tok/s on the two chat suites. Both rules still diverged at token 235 of the theatre dialogue. Each measurement is a single M2 Ultra pass. [Per-request evidence](fitted-chat-head-controls.json)

### Prospective short multilingual conversations

The two-proposal raw-argmax configuration selected on the earlier eight long conversations matched all eight new English, Traditional Chinese, Spanish and Japanese direct responses, including their natural stop reasons. All answers ended in 11–50 tokens, below the 192-token cap. Both AX and both DFlash2 repetitions were exact. AX reached 37.05 and 37.25 decode tok/s on M2 Ultra, against 32.10 and 32.09 for DFlash2. The matched-prompt ratio was 1.158 with a 95% prompt-bootstrap interval of 0.907–1.361. Including prefill, AX reached 23.18/23.27 and DFlash2 reached 21.32/21.31 tok/s. Separate cold processes for direct and AX also matched all eight original streams in reverse prompt order. The earlier long multilingual suite still had one AX divergence with this setting. [Prompts](fitted-prospective-short-chat.jsonl) · [Output digests, timings and cold control](fitted-chat-head-controls.json)

### Long-dialogue decision at index 235

On the M2 Ultra theatre prompt, raw widths two, three and four first disagreed with direct at index 235. The one-proposal raw verifier matched the entire 240-token reference prefix. At width two the third row was a bonus after accepting both proposals. Its top two raw scores tied at 17.15625, and the verifier emitted 96114. Both the same-boundary singleton and a singleton advanced from prefill chose the direct token 97578. On M4 Pro, the raw, baseline-margin and refreshed policies all first disagreed with that host’s direct output at index 42, on a margin of 0.125. The differing locations reinforce the need to rerun against a host-local direct reference on M5. [Native traces and per-width digests](fitted-chat-head-controls.json)

### Exact-tie replay on reached tail rows

With the bilingual head and two learned proposals, rebuilding from the block boundary only when a reached non-anchor row had an exact finite tie matched 8/8 earlier long multilingual outputs at 39.15 decode tok/s and 6/6 earlier chat outputs at 41.49 tok/s in one M2 Ultra pass each. The long suite had previously matched 7/8 with raw argmax, and DFlash2 matched 7/8 twice at 35.89–35.90 on the same executable. The theatre trace informed this candidate. To reproduce it, use `--depth 2 --bits 4 --margin 0 --margin-rows tail --replay tail` and the bilingual readout. Non-finite margin values also trigger the existing fallback. [Settings, digests, and timings](fitted-chat-head-controls.json)

Independent CLI reviews of the identical short answers separated output parity from instruction following. Claude Code, AGY and Grok all flagged the Traditional Chinese storybook answer for proposing stickers after the venue prohibited sticking things up. They differed over two Spanish answers. All three passed the remaining five. These responses were identical under direct, AX and DFlash2. [Per-reviewer judgments](fitted-chat-head-controls.json)

The same two-proposal tail-tie policy matched 8/8 naturally stopping short chats at 37.04 decode tok/s and 7/8 newer long raw-code streams at 50.96 tok/s. These were one-pass comparisons to existing direct outputs. [Per-request digests and timings](fitted-chat-head-controls.json)

### Repeated qualification on unseen long multilingual conversations

With the policy frozen at `dbe67a871`, AX reproduced 5/8 direct outputs in both warm runs at 33.01 decode tok/s on M2 Ultra. DFlash2 reproduced 7/8 at 29.71 and 29.79. Direct reached 35.47. The responses spanned 352–384 tokens and six reached the cap. Cold AX reproduced the same 5/8 in reverse prompt order. Cold direct reproduced all eight. Across the four prompts where both methods matched direct in both repetitions, the pooled AX/DFlash2 decode speed ratio was 1.075 with a 95% prompt-bootstrap interval of 0.954–1.238. [Hashes, stop reasons, per-prompt timings and counters](fitted-chat-head-controls.json)

Diagnostic runs reproduced the first three long-chat divergences and the earlier quoted-record coding divergence. All four had tied top scores at the failing verified row. On English map, rerunning the anchor as a single token chose the direct token. On Japanese stationery, Traditional Chinese watchmaking and coding, single-token verification from the block's cached state still diverged, while sequential replay from prefill matched direct. On coding, tail replay itself replaced the correct raw winner. The observations identify two distinct numerical paths and do not establish one tie policy that fixes all four. [Per-case rows and token IDs](fitted-chat-head-controls.json)

### Draft normalization and verifier cost

On 128 separate chat-training requests, the native 4-bit draft recorded the contributions of 80 channel groups to its top eight first-proposal scores. The bounded normalization fit used 1,345 positions and selected on 462 positions from disjoint prompt families. The unchanged weights won 312 development positions. Half and full adjustments each won 311. Selection retained the original checkpoint. [Training split, hashes and selection](fitted-chat-head-controls.json)

An M4 Pro ABBA comparison restricted runner-up reductions to rows eligible for verification. All eight outputs and stop reasons matched the original AX implementation in each run on both suites. The trial/base pooled decode ratios were 0.9975 on short chat and 1.0002 on longer mixed chat. The narrower reduction provided no material end-to-end speedup there. [Per-prompt times and output digests](fitted-chat-head-controls.json)

### Short learned chains and FP32 tied candidates

Each M2 Ultra development run below compares all output tokens and stop reasons against the original host-local direct reference. The supported short-chain arm used one learned proposal, an optional request-local continuation, a 0.03125 margin and retained finite ties. The FP32 arm used two learned proposals, a zero margin and resolved reached ties from their target head rows.

| Suite | Short chain, exact / decode tok/s | FP32 tie, exact / decode tok/s |
|---|---:|---:|
| Newer long multilingual | 4/8 · 38.38 | 7/8 · 33.22 |
| Newer long raw code | 8/8 · 49.79 | 7/8 · 51.43 |
| Earlier long multilingual | 7/8 · 42.46 | 7/8 · 39.44 |
| Short multilingual | 8/8 · 39.76 | 8/8 · 37.25 |
| Arithmetic | 6/6 · 52.20 | 6/6 · 57.18 |

The FP32 arm recovered all three earlier first divergences on the newer long multilingual suite. A different Japanese response diverged at output index 174. The frozen tail-replay policy matched 5/8 at 33.01 and DFlash2 matched 7/8 at 29.71–29.79. The new settings were chosen after inspecting these cases. [Per-request output hashes, counters and timings](fitted-chat-head-controls.json)

### Target vocabulary coverage on longer multilingual training topics

The M4 Pro direct target supplied 192 tokens per prompt for 48 English, Traditional Chinese, Spanish and Japanese conversations. Three topics per language entered the fit and one topic per language was reserved for selection. At a fixed 49,152 candidate rows, replacing 1,054 rows increased development coverage from 1,716/2,304 target tokens (74.5%) to 1,954/2,304 (84.8%). The full 32,768-row coding vocabulary and its priors were retained. Coverage counts representable tokens; proposal acceptance and output parity require a native decoding comparison. [Training prompts](fitted-long-chat-training.jsonl) · [Target tokens](fitted-long-chat-teacher.jsonl) · [Splits, per-language counts and checkpoint hashes](fitted-chat-head-controls.json)

### FP32 resolution on the short learned chain

Combining the history-supported single proposal with FP32 resolution matched 7/8 newer long multilingual streams at 38.85 decode tok/s, 7/8 newer coding streams at 50.15, 7/8 earlier long conversations at 43.47, 8/8 short conversations at 40.75 and 6/6 arithmetic streams at 51.59. Each is one M2 Ultra run. The longer-chain FP32 diagnostic reproduced the same Japanese landscape divergence at token index 174. Both singleton controls chose the raw token 104054. FP32 projection of the batched hidden chose 247007, with a lead of 0.001024 between the tied rows. [Matched-stream comparisons, per-request timing and diagnostic scores](fitted-chat-head-controls.json)

On eight separate long conversations, the frozen native verifier accepted 959/2,052 proposals (46.7%) with the earlier head and 1,009/2,001 (50.4%) with the trained head. Decode throughput was 38.38 and 39.55 tok/s respectively in separate, noninterleaved runs on the same executable. Both matched 4/8 direct streams and the trained configuration matched 8/8 earlier-head streams. Both used one learned proposal, a supported history tail, a 0.03125 margin and retained finite ties. [Counters, per-prompt timings and output digests](fitted-chat-head-controls.json)

### Singleton checkpoint recovery on the newer long conversations

On a reached target tie, this policy replays the previously published input tokens from the last singleton checkpoint, validates the current draft prefix, and publishes the corrected cache and next anchor. The first M2 Ultra run with the original bilingual head and one history-supported proposal matched all eight complete long multilingual streams at 28.67 decode tok/s (27.71 including prefill). The same suite's earlier direct and DFlash2 runs reached 35.47 and 29.71–29.79 decode tok/s respectively. This development result followed inspection of earlier divergences. [Per-prompt hashes, timings and verifier settings](fitted-chat-head-controls.json)

A further eight long conversations in the same four languages were frozen before any candidate decoded them. For the first validation, choose among the original-head singleton checkpoint, the longer-topic trained head with that checkpoint, and its layer-grouped journal replay. Require 8/8 on the existing long-chat development set, then select the highest pooled decode throughput among those eligible. Use the chosen configuration for the full new suite with the same target, two repetitions per speculative method, reversed cold controls and a 384-token ceiling respecting EOS. [Frozen validation prompts](fitted-checkpoint-validation-chat.jsonl)

On M4 Pro, the same original and trained compact heads matched 0/8 and 0/8 host-local direct outputs on the eight longer chats. Their pooled decode rates were 20.56 and 21.17 tok/s, in that order with a fresh server per configuration. [M4 native counters and output hashes](fitted-chat-head-controls.json)

With the longer-topic trained readout, the same singleton checkpoint policy again matched 8/8 long conversations and reached 29.19 decode tok/s in one M2 Ultra run. The separate FP32 tie rule with a final-hidden rounding sensitivity guard matched 7/8 at 39.89 and diverged on the Japanese landscape prompt at index 174. A native cancellation fixture tested the rounding guard. The layer-grouped journal also reproduced the exact attention keys, values and both gated-delta states of singleton recovery on a patterned hybrid fixture, across chunks of eight and three inputs after nonempty prefill. [Run counters, digests and timings](fitted-chat-head-controls.json)

Layer-grouped replay with the trained head matched 8/8 on the long-chat development set and reached 30.71 decode tok/s, up from 29.19 for singleton journal replay of the same eight outputs. Service throughput was 29.60 versus 28.20 tok/s. Earlier DFlash2 runs reached 29.71 and 29.79 decode tok/s at 7/8, and earlier direct decode reached 35.47. The grouped result is one pass and the DFlash2 runs used a different executable. Following the frozen selection rule at `31f6c9773`, the grouped policy was selected for the independent suite. [Binary identity, selection ledger and per-request outputs](fitted-chat-head-controls.json)

On the M4 Pro development host, singleton and layer-grouped checkpoint recovery matched 3/8 and 3/8 of the host-local direct streams on the original long-chat suite. They reached 9.96 and 10.26 decode tok/s, respectively, and matched each other on 8/8 complete outputs. [M4 per-prompt counters, hashes and first differences](fitted-chat-head-controls.json)

### Independent checkpoint validation on four-language long chat

The frozen grouped candidate matched direct on 8/8 prompts in each of two warm passes (33.29 and 33.31 decode tok/s) and on all eight in a fresh process with reversed order and no warmup (33.24). DFlash2 matched 6/8 in both warm passes at 30.70 and 30.72. Direct reached 35.55. On the six prompts with identical complete streams and stop reasons for every method in both warm passes, the pooled AX/DFlash2 throughput ratio was 1.110 (95% prompt-bootstrap interval 0.965–1.327). This comparison used one executable on M2 Ultra. [Selection, binary hashes, counters and all seven passes](fitted-checkpoint-validation-results.json)

Using the same selected grouped checkpoint for each M2 Ultra development workload, AX matched 6/6 arithmetic outputs at 52.13 decode tok/s, 8/8 short multilingual responses at 40.76, 7/8 newer coding outputs at 46.72, and 7/8 earlier long conversations at 38.85. The coding divergence began at token 144 in the quoted-record parser. Each rate comes from one warm run. [Outputs, counters and timing by workload](fitted-chat-head-controls.json)

Eight additional coding prompts are frozen for the next independent check. Candidates are the selected grouped checkpoint, the first-recovery direct tail at zero margin, and the grouped direct tail at 0.03125. Select the fastest candidate on the original eight coding requests among those reproducing all eight, all six arithmetic outputs and the eight newer long-chat outputs. If no candidate qualifies, retain the independent coding set unused. Run the selected candidate against direct and DFlash2 on the same executable with 256 fixed output tokens and reversed cold controls. [Frozen coding prompts](fitted-checkpoint-validation-code.jsonl)

### Target singletons after the first checkpoint recovery

On M4 Pro the first-recovery handoff reproduced 7/8 complete direct streams at 15.08 decode tok/s. The repeated-recovery control reproduced 3/8 at 10.00 with the same trained head, server and profiling. The handoff reduced recoveries from 81 to eight and used 2,868 direct steps. It accepted 52/126 draft tokens, compared with 991/2,014 for the control. Most of the handoff output came from target singletons. It cannot correct an incorrect token published before the first recovery. [Per-request hashes, recoveries, fallback steps and QA receipts](fitted-checkpoint-handoff-results.json)

On M2 Ultra the first-recovery handoff matched 8/8 long conversations at 28.87, 7/8 coding outputs at 44.99, 6/6 arithmetic outputs at 52.13, 8/8 short conversations at 40.72 decode tok/s. The coding parser diverged at output index 144 and recorded zero recoveries in 256 tokens, so the exact-tie trigger never ran on that request. [Per-request trigger counts and token hashes](fitted-checkpoint-handoff-results.json)

The grouped 0.03125 direct-tail candidate satisfied the frozen cross-domain selection on M2 Ultra. It matched 8/8 coding streams at 32.86 decode tok/s, 6/6 arithmetic streams at 51.97 and 8/8 newer long conversations at 32.33. Replaying 143 already emitted inputs took 3.01 seconds on the quoted-record parser. Total recovery time across the eight coding prompts was 13.7 seconds. The candidate qualified for the independent correctness check, while development coding throughput remained below the earlier DFlash2 result of 48.17–48.22 tok/s. [Selection, token digests and recovery counters](fitted-checkpoint-code-selection.json)

On M4 Pro, omitting the unused final target readout during grouped history replay produced the same eight streams and the same 991 accepted proposals as the original grouped implementation. Recovery time was 149.84 seconds with the original trunk and 149.49 seconds with cache-only replay. Decode throughput was 10.23 and 10.26 tok/s. A grouped 0.03125 first-recovery handoff matched 7/8 against direct at 15.12 tok/s. [Native per-request measurements and review receipts](fitted-checkpoint-handoff-results.json)

On the independently frozen coding suite the near-tie handoff and DFlash2 both matched 8/8 direct output streams in both warm passes. AX reached 27.61 and 27.55 decode tok/s, DFlash2 reached 47.96 and 48.04, and direct reached 35.65. Cold reversed AX also matched 8/8 at 27.43. The paired AX/DFlash2 throughput ratio was 0.575 (95% prompt-bootstrap interval 0.549–0.598). These eight independent requests sustained output parity and exposed the cost of the first-recovery handoff on coding. [Matched benchmark and cold receipts](fitted-checkpoint-code-validation-results.json)

On the trained single-proposal parser trace, row zero at cache offset 184 chose token 3542 with top scores 32.125 and 32.09375. A singleton from the live boundary chose 1122, as did a sequential singleton from prefill and the direct reference. The 0.03125 checkpoint also emitted 1122 after replaying 143 published inputs. This trace isolates a case where recomputing the current window alone can recover the direct choice. [Recorded scores and comparison tokens](fitted-checkpoint-code-selection.json)

Replacing singleton history reconstruction with native causal prefill in chunks of at most 64 retained 8/8 coding outputs at 44.50 decode tok/s on M2 Ultra, with 5.11 seconds of cumulative checkpoint recovery. Math matched 6/6 and short chat 8/8. Newer long chat matched 6/8 at 33.24. On M4 Pro it matched 0/8 long-chat streams at 16.80. Batched prefill changes the arithmetic of the recovered state. [Per-request output hashes, recovery and acceptance counters](fitted-fast-recovery-results.json)

Rechecking small positive margins from the live window and keeping full journal recovery for exact ties matched 8/8 coding streams at 46.05 decode tok/s, 6/6 arithmetic at 52.07, and 8/8 short conversations at 39.69 on M2 Ultra. Coding used nine local rechecks and one full recovery (139 previous inputs, 2.96 seconds). The parser needed two local rechecks and zero historical inputs. Newer long conversations matched 7/8 at 29.90, with the radio reply diverging at output index 314. The candidate failed the common cross-domain parity requirement. [Per-request hashes, native counters and QA receipts](fitted-fast-recovery-results.json)

Retaining two recent target boundaries for short history replay matched 8/8 coding outputs at 47.10 decode tok/s on M2 Ultra. It matched 6/8 newer long conversations at 35.26. On M4 Pro it matched 0/8 long conversations at 16.26. The target state at the saved boundary can already differ from sequential decode. [Per-request recovery, output parity and timing](fitted-fast-recovery-results.json)

On M2 Ultra, the consensus check for exact ties matched 8/8 development coding streams at 50.17 decode tok/s, 6/6 arithmetic at 52.52, and 8/8 short conversations at 39.92. Long conversations matched 6/8 at 37.20. In a separate radio trace with local margin rechecks, the wide target rejected draft token 279 for 9959 at offset 413. The local singleton reinstated 279, while the sequential singleton reproduced 9959. [Development measurements and radio trace](fitted-fast-recovery-results.json)

The request-level routing policy selected bounded recent replay on all eight development coding requests and the canonical checkpoint on all eight long conversations. On M2 Ultra it matched 8/8 coding streams at 48.06 decode tok/s, 6/6 arithmetic at 52.66, 8/8 long conversations at 31.09, and 8/8 short conversations at 41.21. With bounded replay on M4 Pro and a zero minimum margin, covering one adjacent native logit increased long-chat parity from 0/8 to 1/8 and reduced throughput from 16.26 to 12.17 tok/s. [Per-request counters and parity](fitted-fast-recovery-results.json)

Eight fresh coding prompts span Python, Rust, JavaScript, SQL, Go, C++, Swift and TypeScript. Freeze the candidate before generating any of their responses. Choose the fastest coding configuration that matched all eight coding, all six arithmetic and all eight long-chat development references. Compare AX and DFlash2 against direct with the same binary, 256 fixed output tokens, two warm passes in mirrored order and a cold pass in reversed prompt order. Report throughput and per-prompt token fidelity. These short prefixes do not measure implementation correctness. A separate repeat of the older Python set measures improvement on the previously observed gap. [Frozen multilingual coding inputs](fitted-routing-validation-code.jsonl)

Canonical adjudication when a local recheck reinstates a rejected proposal recovered the radio response. It was the only adjudication of that kind in eight newer long chats. This policy matched 8/8 coding outputs at 46.70 decode tok/s, 6/6 arithmetic at 52.66, 8/8 newer long chats at 28.34 and 8/8 short chats at 40.08 on M2 Ultra. The faster acceptance-routed candidate at depth one reached 45.96 tok/s on a single repeat of the previously observed independent Python tasks, with 7/8 matching the saved direct reference. The color-group response first diverged at zero-based output index 159. The direct and AX executable hashes differ for this diagnostic. [Per-request tokens and checkpoint counts](fitted-fast-recovery-results.json)

On a single repeat of the older independent Python tasks, the rejection-adjudication policy matched 8/8 reference streams at 38.81 decode tok/s. Three requests replayed 140, 158 and 251 inputs, taking 11.56 seconds in total. The acceptance-routed mismatch at output 159 began with “regions” where direct emitted “connected components”. Before decoding any fresh multilingual coding prompt, fix a secondary candidate at depth one with acceptance-routed consensus and a full canonical journal. Qualify it on the fresh prompts only if all prior coding, math, long-chat and older Python streams match direct. Report this arm separately from the primary selection, including any failed eligibility check. [Python repeat receipts](fitted-fast-recovery-results.json)

On the M4 Pro development machine, the adaptive policy matched 3/8 long-chat streams at 10.72 decode tok/s. Extending the uncertainty threshold to adjacent native logits retained 3/8 at 10.37. The local-positive-margin policy matched 3/8 at 10.26 with exact ties only and 0/8 at 10.02 with adjacent scores. [Same-host controls](fitted-fast-recovery-results.json)

Before the fresh eight-language suite, the coding-throughput rule selected one learned proposal. The otherwise identical fixed-depth trials with two and four proposals matched all coding, arithmetic and long-chat development outputs. They reached 44.75 and 46.20 coding tok/s, 57.35 and 61.76 arithmetic tok/s, and 29.14 and 24.43 long-chat tok/s, respectively. One proposal remained fastest for coding at 48.06. [Selection and locked executable, model and input hashes](fitted-fast-recovery-results.json)

The fixed secondary candidate matched all eight stored direct Python streams at 49.67 decode tok/s (47.25 including prefill) on M2 Ultra. All eight requests crossed the learned acceptance threshold. Three reached ties passed the local agreement check and none replayed historical inputs. Previous DFlash2 runs reached 47.96 and 48.04. This is a single development-host repeat against a stored reference with a different binary. [Per-request token digests, timings and recovery counters](fitted-fast-recovery-results.json)

The same frozen routed-consensus candidate passed the remaining M2 Ultra eligibility screens. It matched 8/8 development coding streams at 50.36 decode tok/s, 6/6 arithmetic at 52.56, 8/8 long conversations at 31.14 and 8/8 short conversations at 41.17. Together with the older Python repeat, it qualifies for the fresh eight-language test under the previously fixed rule. [Per-request verification records](fitted-fast-recovery-results.json)

At the earlier color-group error, the batched target rejected draft token 13211 and selected 8173 with scores 26.875 and 26.859375. Replaying 14 inputs from a recent speculative checkpoint replaced it with 13211. Both the live-window singleton and the singleton advanced from target prefill selected 8173. The newer routed-consensus policy preserved the entire stream. [Trace and comparative replay results](fitted-fast-recovery-results.json)

On M4 Pro the sparse winner exclusion and original dense mask produced identical coding outputs in all four runs. With the same fitted drafter, acceptance-routed verifier and eight 256-token requests, the pooled scatter/control throughput ratio was 1.0040 (95% prompt-bootstrap interval 1.0020–1.0059). [Component and full-model measurements](fitted-fast-recovery-results.json)

On M4 Pro the same executable and eight Python inputs isolated activation precision. Native BF16 AX matched 4/8 BF16 direct streams at 14.41 decode tok/s. Forced FP16 AX matched 8/8 FP16 direct at 24.47. FP16 direct matched only 2/8 native BF16 direct streams, and 8/8 saved M2 direct streams. All four native AX divergences picked the FP16-direct token at their first mismatch. The FP16 rate measures a different target precision. [Four-arm tokens, counters and QA](fitted-fast-recovery-results.json)

The primary acceptance-routed candidate on M2 Ultra matched 7/8 older Python streams at 46.07 and 46.04 decode tok/s; DFlash2 matched 8/8 at 48.33 and 48.27. On the fresh eight-language suite AX matched 5/8 at 45.14 and 45.05, while DFlash2 matched 6/8 at 46.25 and 46.20. Reversed cold runs repeated each parity count. Four blinded CLI reviewers could not verify any complete implementation in the reviewed Rust, JavaScript, C++ and Go prefixes. Four separate SQLite tasks were frozen for executable checks with thinking disabled and natural EOS under a 384-token cap. Each has three datasets with expected result rows. [Paired results and QA](fitted-routing-primary-results.json) · [Functional SQL fixtures](fitted-functional-sql.jsonl)

An opt-in verifier widened a learned prefix using a 4–7-token continuation after an exact committed suffix match. In two M4 Pro passes it widened 20 times on eight coding prompts and accepted 34 of 141 history tokens versus 20 of 31 with the supported tail. It matched 5/8 base streams at 16.02 and 16.02 decode tok/s. The base reached 16.80 and 16.81. [Four-run native control](fitted-fast-recovery-results.json)

On the M2 Ultra development machine, the secondary routed-consensus candidate matched the direct decoder on all eight earlier Python prompts at 50.00 and 49.93 decode tok/s. DFlash2 also matched 8/8 at 48.40 and 48.38. The paired throughput gain was 3.26%. The reversed cold run matched 8/8 in both arms at 49.98 and 48.38. On the eight fresh multilingual tasks AX matched 7/8 at 35.03 and 34.89 and DFlash2 matched 6/8 at 46.21 and 46.15. The cold run matched 7/8 and 6/8 at 35.00 and 46.19. Rust first diverged at zero-based output index 93 in both decoders. DFlash2 also diverged on JavaScript at index 136. For the six prompts where both decoders reproduced the complete direct stream in both passes, the pooled AX-to-DFlash2 throughput ratio was 0.822. Each prompt used a 256-token budget. M5+ performance and runnable coding quality require separate measurements. [Per-request timings, output hashes and warm/cold comparisons](fitted-routing-secondary-results.json)

Reserve eight further multilingual coding prompts for candidates that reproduce the complete direct streams on both existing eight-task coding sets, the six arithmetic tasks and the eight long conversations. Select by pooled coding decode throughput across the two existing sets. Run the selected recipe and actual DFlash2 proposals on identical hardware, binary, inputs and budgets with two mirrored warm passes and reversed cold runs. Use the same fixed 256-token budget as the earlier multilingual comparison. The held-out prompts stay unused until a candidate passes the development parity checks. [Frozen multilingual recovery validation](fitted-recovery-validation-code.jsonl)

### Full-history recovery on multilingual code

The profiling pass reproduced all eight locked AX streams on M2 Ultra. The four slow prompts each needed one canonical reconstruction. Rust, JavaScript, SQL and C++ replayed 222, 134, 214 and 231 inputs. Together the four events accounted for 16.94 of 58.31 seconds of decode time (29.0%). The other four requests recorded zero full recoveries. Rust's earlier divergence at output index 93 occurred at a fully accepted bonus with FP16 scores 27.59375 and 27.578125. The batched verifier and local singleton both emitted token 1510. The sequential reference emitted 421. [Per-request timings and the traced decision](fitted-routed-coding-profile.json)

An explicit one-step native bonus policy recovered Rust's reference token by replaying 91 previous inputs in the clipped test. Across all eight multilingual inputs it matched 8/8 in one full pass at 31.57 decode tok/s. A prefill witness accepted token 1510 at that very same Rust decision. Requiring agreement with live and batched decisions reduced full replay cost but also lost the previously exact JavaScript output. [Canonical bonus and witness comparison](fitted-history-bonus-results.json)

For the four separately frozen executable SQL tasks, all eight decode arms passed both the group-average and earliest-backtrack tasks and failed both the cutoff-price and unique-pairs tasks. Each arm passed 9/12 datasets. The direct query unnecessarily required a change dated exactly day 10 on the cutoff-price task and emitted duplicate unordered pairs on the links task. All outputs stopped naturally. AX and DFlash2 each matched 3/4 direct streams, with distinct mismatching prompts. [Generated SQL, token hashes and executable case results](fitted-functional-sql-results.json)
