# AX Draft training-data scale

## MLX hardware for AX Draft

Qualify AX Draft speed on Apple M5 or later. Use M2 and M4 for development, debugging and output-equivalence tests. Record the GPU and distinguish development timings from qualifying results. Compare AX and DFlash2 on the same qualifying host, target pack, tokenized prompts, output limits and warm-up settings. Report decode throughput, service throughput and full-token equivalence for each cohort.

This experiment keeps the independently initialized AX Draft model and
measures the effect of adding 620 templated English prompts. The original
166 tokenized prompts include 138 training prompts and 28 held-out prompts.
The additional prompts comprise 128 code, 144 math and 348 prose tasks.
All additions go into the training split. The expanded run therefore uses
758 training prompts and the same 28 held-out prompts.

The main control and the expanded fixed-shortlist arm share the same
ordered token IDs, hidden width (256), draft depth (7), transition rank
(16), loss decay (0.35) and 2,500 training steps. Seeds 0 and 1 run
independently. Matching steps gives the two arms the same optimizer budget.
The expanded learned-shortlist arm reselects token IDs from its training
split. Its result includes any change in shortlist coverage.

The AXQ MXFP4 and NVFP4 teachers are evaluated independently. On MLX,
the original teacher has 96 tokens per prompt and the added recordings
have 24. Only the final features are used. On B200 all prompts have
96 tokens from the same fixed-batch target-only capture. Recorded greedy
acceptance uses canonical continuations and omits the first target token
in each prompt. Its tokens-per-round metric includes the target token
emitted at the end of a verification round.

## Recorded acceptance

Each cell gives seed 0 / seed 1 on the fixed 28-prompt split (2,660
scored decode tokens per seed).

| Teacher | Training split and shortlist | First-token top-1 | Seven-draft tokens/round |
| --- | --- | ---: | ---: |
| MLX | 138 prompts, 2,783 token IDs | 22.03% / 22.26% | 1.242 / 1.254 |
| MLX | 758 prompts, fixed 2,783 token IDs | 24.44% / 24.51% | 1.282 / 1.269 |
| MLX | 758 prompts, learned 3,780 token IDs | 24.06% / 24.74% | 1.263 / 1.280 |
| B200 | 138 prompts, 3,080 token IDs | 22.52% / 22.74% | 1.246 / 1.247 |
| B200 | 758 prompts, fixed 3,080 token IDs | 33.53% / 34.06% | 1.397 / 1.404 |
| B200 | 758 prompts, learned 4,096 token IDs | 33.87% / 32.41% | 1.407 / 1.361 |
| B200 | 758 prompts, width 512 and 7,598 token IDs | 32.71% / 31.58% | 1.376 / 1.362 |

Both fixed-shortlist comparisons preserve vocabulary coverage. The B200
arms have 72.9% first-token coverage at this shortlist size. Their wider
shortlist increases coverage to 89.4% while lowering realized acceptance
relative to the fixed arm. CPU rescoring with paired resampling of the
28 prompt IDs gave 95% percentile intervals of [0.111, 0.193] and
[0.114, 0.205] for the B200 fixed-arm gain in tokens per round. The MLX
intervals were [0.020, 0.062] and [-0.008, 0.040]. These intervals
describe this prompt cohort. The added data use templated English and
the MLX arm has shorter added continuations. This record does not
establish the effect on longer, multilingual or unrelated workloads.
[Raw offline scores by backend and prompt class](offline.json).

### MLX architecture controls

On the original 166-prompt teacher at 1,600 steps, the seed-0 shared
head gave 1.247 tokens per round. Duplicating its initial projection
for the first draft position changed this to 1.245. The new head has
3,610,526 parameters versus 2,895,295 in the shared model. Copying the
initialized projection consumes no new initialization RNG draws.
Concatenating two preceding final rows before the current final row
scored 1.150 at approximately the original parameter count and 1.143
at width 256. The earliest row is repeated when the prompt has no
previous decode features. A shared projection with two-lag causal
attention and a zero-initialized residual scored 1.220 and 1.227 across
two seeds. These history layouts were used for offline comparisons.

## Native MLX decode

The Qwen 3.8 27B AXQ MXFP4 target was tested on an M2 Ultra 192 GB with
MLX 0.32.4 and Rust 1.99.1. All routes generate up to 96 greedy tokens
on the same 12 held-out `tap-test-` prompts. Timed decode tails comprise
1,140 tokens. Use the 1.0 draft-score margin and verify two rows on a
speculative round. This compares seed-0 checkpoints in forward and
reverse order.

| Route | Pass 1 tok/s | Pass 2 tok/s | Accepted drafts per pass | Exact vs direct per pass |
| --- | ---: | ---: | ---: | ---: |
| Direct greedy | 33.32 | 33.27 | 0 | Reference |
| 138-prompt control | 33.67 | 33.67 | 144 | 12/12 |
| Expanded fixed shortlist | 33.79 | 33.81 | 162 | 11/12 |
| Expanded learned shortlist | 33.86 | 33.67 | 148 | 12/12 |

The fixed-shortlist arm increases acceptance and produces a different
token on one prompt in both passes. The learned-shortlist arm passed
this cohort and its decode rate was near the control in both orders.
This is a diagnostic run on M2 Ultra.
[Raw tokens and timings](mlx-online.json).

### Request-local n-gram proposals

The MLX probe can try a next-token candidate from the existing AX Engine
n-gram table. The table starts with the current request's prompt and
first target token. Each round feeds only target-verified output into
this table. A table hit uses the existing causal two-row verifier and
skips the AX Draft projection for that round. Misses use the selected
AX Draft checkpoint and its usual logit margin.

On the original 12 prompts, the hybrid used the seed-0 expanded fixed
checkpoint and accepted 212 proposals, 79 of them from the n-gram table.
It reached 35.18 tok/s against a nearby direct repeat of 33.26 tok/s and
matched 12/12 outputs. Suppressing the neural branch produced 34.02 tok/s
and matched 11/12. A second, distinct
[12-prompt input set](hybrid-holdout.jsonl) tests each route at the same
96-token limit and with predictors frozen.

| Route on the second prompt set | Decode tok/s | Accepted drafts | Exact vs direct |
| --- | ---: | ---: | ---: |
| Direct | 33.10 | 0 | Reference |
| Expanded learned shortlist | 35.16 | 205 | 12/12 |
| Expanded fixed shortlist with n-gram | 37.57 | 278 | 11/12 |

The hybrid's first difference on the new set is at token 92 of
`hybrid-prose-handbook`. The observed gain describes this native
diagnostic route. Its output mismatch leaves the greedy parity gate open.
The new set uses four prompts each for code, math and prose, with two
prose prompts requesting Traditional Chinese output. None share an ID or
token array with the 786 training and held-out inputs in the scale study.

To run the same route, append `--ngram` after `--min-margin 1.0` in the
two-row probe command. Add `--audit` last to compare its cache with a
single-row shadow decode. The n-gram table is only enabled when requested
in the probe.

### Warm-start from a late intermediate layer

On M2 Ultra, add the post-layer state at zero-based layer 55 to the
existing rival-loss checkpoint. Capture 32 greedy tokens for 24 prompts
each from the scale code, math and prose groups and another 24 from the
chat training set. In each ordered group select index `floor(i * N / 24)`
for `i = 0..23` after excluding evaluation IDs and tokenized inputs.
The code and chat evaluation recordings match the previous teacher
continuations on all 20 prompts.

Use `ax_draft_teacher ... --taps 55` for the tapped recordings and
`combine_recordings.py` to retain their final block for the matched
controls. Pass `--tap-warm-start` to `finetune_pair_ranker.py` for the
tapped arm. Train both arms with seed 0, learning rate 0.0001,
`--rival-weight 1`, and 80 or 240 steps. Both starts had identical
first-batch loss on the same 2,163 eligible tokens. The tapped arm
independently normalizes both feature blocks and starts with a zero
projection for the intermediate block.

At 80 steps the tap gained six first-token hits out of 1,530 scored
positions on the coding follow-up and lost nine out of 762 in chat,
relative to the matched final-only arm. Fixed-margin replay estimated
35.40 tok/s for tapped chat and 35.09 for its matched control. Replay
uses recorded features and excludes the cost of capturing them online.

| Native route on the six chat prompts | Decode tok/s | Exact vs direct | Accepted drafts |
| --- | ---: | ---: | ---: |
| 80 steps, final block | 35.24 | 4/6 | 107 |
| 80 steps, layer 55 and final block | 35.51 | 4/6 | 110 |
| Prior chat specialist, same server binary | 35.61 | 6/6 | 116 |

Both new arms first diverged at token indices 82 and 22 on the same two
requests. The tapped arm fell short of the existing exact chat
checkpoint in both throughput and parity. The native run covered only
chat. [Replay and native measurements](late-tap-ranker-runs.json).

### Verifier margin and direct-reference controls

In a standalone replay of the layer-55 checkpoint, the paired verifier
already reran a singleton at output token 83 of `chat-budget`. The
singleton from the speculative cache emitted 16556. The same raw
pair from the direct shadow cache emitted the reference token 3487.
Layer-zero convolution state first differed after output token 2,
and recurrent state after token 5. This finds a cache-dependent
failure at the same prefix. The first divergent operation is still
unknown. On `chat-reading-zh`, the standalone direct shadow and
speculative output were identical across the full 128-token replay.
Forcing all 127 decode rounds through the AX Draft singleton path
restored the native zero-budget output on `chat-budget` and reproduced
the same token-23 difference on `chat-reading-zh`.

The uninstrumented probe reproduced the audit outputs at the original
margin. A wider margin changes the earlier cache trajectory by rerunning
more singletons. These screening runs each cover the two known
regressions and use the zero-budget native direct reference.

| Verifier margin | Exact against native direct | Rechecks | Probe tok/s |
| --- | ---: | ---: | ---: |
| 0.125 | 0/2 | 8 | 34.56 |
| 0.25 | 0/2 | 9 | 34.24 |
| 0.5 | 1/2 | 19 | 32.85 |
| 1.0 | 1/2 | 29 | 31.00 |

On the same server binary, fresh zero-budget direct reproduced both
saved benchmark streams. Restoring the runner's default memory
prefix-cache budget changed those streams at tokens 83 and 23. The
six-prompt default-budget direct run matched the saved AX Draft output
on all six. Core prefix reuse and disk caching were disabled throughout.
The paired serving benchmark keeps a zero memory budget for both lanes.
The default-budget run is a direct-reference control only.

To reproduce the margin sweep, use the same two prompts and the
80-step tapped checkpoint. Set `AX_MLX_QWEN_LINEAR_MTP_EXACT=1`,
`AX_MLX_INVARIANT_MXFP4_QMV_FAST=1`, `AX_MLX_PIPELINE_GRANULARITY=layer`,
and `AX_DRAFT_EXPERIMENT_SINGLETON_SUBMIT=1`. Run
`ax_draft_teacher "$pack" "$prompts" "$output" 128 "$draft" 2 --min-margin 1 --ngram --verify-margin "$gap" --selective-mxfp4-stock-output`.
Add `--audit` to record the shadow cache comparison. For the native
control, run `compare_dflash2.py direct` with
`--direct-default-memory-prefix-budget`.
[Audit, margin sweep and direct-reference receipts](late-tap-parity-audit.json).

### Cache component intervention at the first divergent token

The `--audit-cache-mix` probe finds the first differing standalone
shadow token. When it is the first row of a round and the two original
caches cause different singleton predictions, the intervention copies
selected cache layers between those aligned prefixes in both directions.
Each trial decodes the same anchor from a disposable clone and records
the output ID and top-two margin. The all-layer swaps serve as controls
against the original singleton predictions. The compared prefixes have
identical token IDs up to the failing round.

On `chat-budget` at output token 83, copying GDN convolution state
from the direct cache restores the expected ID. Copying the speculative
convolution state back also reproduces the divergence. Direct
convolution state from layer indices 48 through 63 alone restores the
expected ID in the speculative cache. The reverse swap over that range
still predicts the expected ID. A full-attention-only swap or a
GDN-recurrent-only swap preserves both original predictions.

The two previously observed coding regressions use the 5e-5
fine-tuned draft. Replacing either all convolution state or all
full-attention state restores `hybrid-code-cursor` at token 95.
Replacing all GDN state switches the token in both directions on
`projection-code-3` at token 117. Several partial swaps restore the
expected ID in that prompt. The interventions measure which stored
state is sufficient to alter each output. Upstream operations may
have contributed to the state difference in any of these cases.

The probe reproduced all four earlier 128-token streams. The
interventions are diagnostic and their timings are excluded from
serving comparisons. To reproduce, replace `--audit` with
`--audit-cache-mix` in the two-row run above. Use the
[fine-tuned checkpoint](PAIR-RANKER-FINETUNE.md) for the coding inputs.
[State interventions and singleton controls](cache-intervention-audit.json).

### Invariant GDN input projection

The `--invariant-gdn-input-from INDEX` probe enables the existing
row-invariant MXFP4 projection for packed QKVZ or fused QKVZ+BA
in selected GDN layers. The target is the same 64-layer Qwen 3.8
27B pack. The two arms start at layer 48 and layer 0. These arms
keep the stock selective verifier's batched attention output,
feed-forward projections and separate BA projection. A separate
cache key distinguishes the fused graphs below and above the chosen
layer. The instrumented replay observed a 16,480-output QKVZ+BA
Metal graph in both arms and reproduced their tokens. A compiled
graph may execute many times after its construction.

| Projection policy | Chat exact vs standalone / native | Code exact vs standalone / native | Chat probe tok/s | Code probe tok/s |
| --- | ---: | ---: | ---: | ---: |
| Stock selective | 1/2 / 0/2 | 0/2 / 0/2 | 32.26 | 39.61 |
| Invariant from layer 48 | 2/2 / 1/2 | 1/2 / 1/2 | 34.40 | 38.69 |
| Invariant from layer 0 | 2/2 / 1/2 | 2/2 / 2/2 | 33.93 | 37.24 |
| Stock selective repeat | 1/2 / 0/2 | 0/2 / 0/2 | 34.61 | 39.46 |

These are single-pass, 128-token regression screens on the same
binary with the tapped chat and 5e-5 coding checkpoints. The chat
baseline repeat shows the scale of measurement variation. The
native reference uses zero memory prefix-cache budget. The remaining
native chat difference is the previously isolated token 23 of
`chat-reading-zh`. The results establish a useful parity intervention
on the screened cases. Serving throughput requires a separate
same-setting native benchmark.

On the full probe sets, the layer-48 profile matches the zero-budget
native reference on 5/6 chats, up from 4/6 for the stock profile
with the same tapped draft. It matches 13/14 code prompts with the
rival-loss draft. The same-binary stock rerun matches the reference
on the affected `tap-test-code-break` request, where the layer-48
arm first differs at output token 64. The profile stays in the probe.
The native serving benchmark has no comparable speed improvement
from this profile.

A separate Metal check reconstructed the 16,480 packed rows from
the four GDN input weight tensors at layers 0, 48 and 62.
On two fixed inputs per layer and dtype, the paired kernel matched
separate stock singletons bit-for-bit in both QKVZ and BA for FP16
and BF16. This check holds the inputs fixed at each projection.

Reproduce with the same settings as the verifier margin experiment,
using either `--invariant-gdn-input-from 48` or
`--invariant-gdn-input-from 0` in place of
`--selective-mxfp4-stock-output`.
[Projection screens and graph checks](invariant-gdn-input-runs.json).

### Two-row fused GDN Metal tiling

The projection screen uses the real 16,480-output fused QKVZ+BA
weights at layers 0, 48 and 62, with two input seeds in FP16 and
BF16. It interleaves 25 blocking evaluations of each variant after
three warmups. All 24 custom variants in each of the 12 configurations
match singleton output bits. Halving the number of output rows per
SIMD group from four to two with the same two SIMD groups per
threadgroup reduces projection latency by 7.2% on average. Stock
batched MLX remains faster in this screen and produces different
output bits from the singleton. An independent check also compares
the fused projection against four separate source projections.

The runtime prototype changes only the 16,480-output projection
in the experimental invariant GDN lane. With the layer-48 profile
and the same tapped checkpoint, the six chat requests run at
35.47, 35.42, 35.60 and 35.48 tok/s in old/new/new/old order.
The runs reproduce every prior chat token and acceptance count.
Excluding the first prompt of each launch, the two old runs are both
35.22 tok/s and the new runs are 35.36 and 35.37 tok/s. The small
warmed-probe gain leaves the serving gap open. The 14 coding probes
at 256 tokens reproduce the original profile's outputs and acceptance
counts, including its one divergence against native direct. The
runtime returns to the original tile and the benchmark keeps the
fused projection option.

Reproduce the isolated comparison using
`probe_invariant_ffn.py "$pack" --projection gdn_fused_input --layer 48 --rows 2 --dtype float16 --seed 129`.
Repeat with the reported layer, dtype and seed combinations.
[Projection timings and decode checks](fused-gdn-tiling-runs.json).

### Native shortlist score distillation

`ax_draft_teacher ... --shortlist-logits CONFIG.json` records the
native singleton scores on the draft's ordered shortlist. Each
score row predicts the token following the anchor for the
corresponding hidden row. The last row of each request contains
NaNs because that anchor has no recorded successor. The trainer
validates the ordered shortlist and checks that every selected
greedy label attains the maximum score. The capture also supports
`--taps`.

Train from the rival-loss checkpoint using 48 recorded tokens on
144 prompts, 36 evenly spaced inputs each from the scale code,
math, prose and chat training groups. Evaluation IDs and exact
tokenized inputs are excluded. Warm-start all four arms with
240 steps, seed 0, a 0.0001 learning rate and `--rival-weight 1`.
The control uses the existing hard-label objective. The other
arms mix in temperature-scaled cross-entropy using
`--distillation-weight` and `--distillation-temperature`.
The teacher distribution is conditional on the shortlist and
the soft term is scaled by the square of the temperature. Loss
values across temperatures include different teacher entropy
constants. First-token acceptance and frozen replay are the
evaluation metrics.

All four arms train on the same 4,921 eligible successors. The 48
inputs shared with an earlier recording reproduce their shorter
greedy traces. Separate smoke captures with and without the layer-55
tap give identical score files. Their final hidden blocks also match.

The temperature-2, weight-0.25 arm raises chat replay from 35.09 to
35.61 estimated tok/s versus its hard-label control, accepting 100
learned proposals instead of 78. At the same number of scored
positions on the fixed no-n-gram subset, it improves from 100 to
106 correct proposals. At margin 1 it also proposes more often,
crossing the gate at 334 positions compared with 248 for the control.
Coding development replay falls below the source checkpoint for all
three soft arms. The math top-1 score for the chat-selected arm is
38.58%, compared with 38.98% for the hard-label control.

In a single native serving pass on the same six chat inputs and
matched server binary, the selected arm reaches 35.72 tok/s and
accepts 133 proposals. Its hard-label control reaches 35.48 tok/s
and accepts 113. The two runs match 4/6 zero-budget direct outputs
and differ on the same requests at tokens 115 and 23. The prior
chat specialist repeats 6/6 at 35.56 tok/s. These chat inputs
also selected the soft candidate in replay. The exact specialist
remains the preferred chat checkpoint for this cohort.
[Training, replay and native serving receipts](shortlist-distillation-runs.json).

### Distilling from the exact chat checkpoint

Warm-start directly from the prior 6/6 chat specialist. Use the 36
chat requests from the native score recording and exclude its
other 108 inputs. Match seed 0, 120 updates, the hardest-rival
objective, the shortlist and the score data. At each of two learning
rates, 0.000015 and 0.00005, compare hard labels with a 0.25 weight
on temperature-2 distillation. Use the six established chat requests
to select the better soft checkpoint by fixed-margin replay. For the
separate margin arm, sweep the same replay, freeze the best soft gate
at 2.0, and keep the weights unchanged.

On the six-request development screen, the selected soft arm reaches
35.26 tok/s and its learning-rate-matched hard control reaches 35.31.
Both match 4/6 native direct streams. The specialist repeats 6/6
at 35.55 tok/s. The selected soft arm's increase in accepted
proposals in replay does not predict exactness.
Raising the soft proposal gate to 2.0 moves this screen to
36.15 tok/s and 5/6. The remaining difference starts at token 23
of `chat-reading-zh`.

The [eight-prompt native holdout](mlx-chat-distillation-holdout.jsonl)
contains two-turn requests in English, Traditional Chinese, Spanish
and Japanese. It shares neither prompt IDs nor tokenized inputs with
the training and development subsets. All lanes use the same server
binary, target pack, 128-token output budget and zero memory
prefix-cache budget. Each rate covers all eight completed requests.
Each lane runs once in a separate process after the harness warmup.

| Native holdout route | Decode tok/s | Exact vs direct | Accepted drafts |
| --- | ---: | ---: | ---: |
| Direct | 35.94 | 8/8 | 0 |
| Existing specialist | 34.92 | 6/8 | 146 |
| Matched hard labels | 35.19 | 6/8 | 153 |
| Distilled, margin 1.0 | 34.40 | 5/8 | 149 |
| Distilled, margin 2.0 | 35.29 | 6/8 | 141 |
| DFlash2 | 36.30 | 7/8 | 594 |

Each route gives the same exactness count when comparison ends at
the first recorded EOS. The specialist's six-request parity thus
does not extend to this holdout. The higher gate improves the soft
arm's speed and parity on both sets. It still falls short of direct
decode on the holdout, and its throughput lead over the hard control
is a single-pass observation. The specialist remains the exact arm
for the original six requests.
[Training settings, per-prompt timings and parity](chat-specialist-distillation-runs.json).

### Measuring verifier rechecks by round

Append `--trace-rounds` to a direct or two-row draft probe. The trace
records emitted and accepted counts, total target rows across all
forwards in the round, and elapsed wall time through n-gram table
updates. A paired round with one singleton recheck uses three
forward rows. The trace adds no synchronizations. Deferred GPU
work can still move cost between adjacent rounds, and standalone
direct has different singleton scheduling from the draft route.
`summarize_round_trace.py draft.jsonl direct.jsonl` checks the counts
and only pools aligned cost comparisons before the first output
difference.

On the 14 coding requests, learned and n-gram pair hits and misses
take roughly 35 ms. The 68 rechecks take roughly 64 ms. Repricing
all of those rechecks at the ordinary pair cost saves about two
seconds across 3,570 generated tokens with the route held fixed.
That provides a scale estimate alongside the much larger gap in
the matched native DFlash2 comparison.

The experimental `--recheck-pair-tail` route applies only to an
accepted selective pair whose first row clears the margin and whose
second row needs a singleton recheck. It restores the pair cache
to the first input and consumes the accepted draft token in a
singleton forward. It then emits the pair's confident first token
and the singleton's next token. The cache is published after the
singleton succeeds. If the first row needs rechecking, the original
anchor singleton fallback still applies.

| Diagnostic probe set | Baseline tok/s | Tail recheck tok/s | Baseline exact | Tail recheck exact | Tail rechecks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 38.61 | 38.95 | 14/14 | 14/14 | 18 |
| Original chat | 35.57 | 35.95 | 6/6 | 5/6 | 4 |
| Multilingual chat | 35.02 | 35.37 | 6/8 | 5/8 | 5 |
| Math | 39.22 | 39.39 | 4/4 | 4/4 | 0 |

Exactness uses the saved zero-budget native direct streams. The
timings come from one probe pass per arm. Math exercises no tail
rechecks, so its timing variation provides a control. The coding
probe preserves every baseline token and needs a paired native
timing check. On both chat sets, retaining the pair's first row
adds a divergence. The serving policy retains the original recheck.
[Round costs, acceptance and first differences](round-recheck-runs.json).

#### Native coding follow-up

The serving harness exposes the same opt-in via
`--ax-draft-tail-recheck`. The runner reads
`AX_DRAFT_EXPERIMENT_PAIR_TAIL_RECHECK=1` when loading the draft.
Pair and singleton layer submission both stay enabled. A clean
worktree build isolates the experiment from other in-progress
verifier changes. Each arm starts a fresh server and receives a
32-token warmup before the timed 256-token requests.

The four-prompt screen uses a fresh zero-cache direct reference,
then runs off, on, on, off. The earlier probe recorded tail rechecks
on heap, log and projection-6, with zero on code-break. The gate
requires every stream to match direct, both paired improvements to
reach 0.20 tok/s, and the median improvement of the three trigger
cases to exceed the absolute movement of the control in each pair.

The four-prompt off/on/on/off passes reach 37.73, 38.24, 38.28 and
37.69 tok/s. All four passes match direct on all four inputs.
The paired gains are 0.51 and 0.59 tok/s. Code-break varies by
0.02% and 0.12%, below the 1.68% and 1.81% median gains on
the three prompts selected for observed probe rechecks. The native
logs confirm the effective setting in each fresh process.

| Full native coding lane | Decode tok/s | Exact vs direct | Accepted drafts |
| --- | ---: | ---: | ---: |
| Direct | 35.88 | 14/14 | 0 |
| AX Draft, existing recheck | 38.48 | 14/14 | 842 |
| AX Draft, tail recheck | 38.85 | 14/14 | 859 |
| DFlash2 | 45.98 | 14/14 | 2,450 |

The full comparison runs each lane once, in direct, on, off,
DFlash2 order. The tail option preserves every AX Draft output
and improves the rate on 11 of 14 prompts versus off. Its pooled
gain is 0.38 tok/s, or 0.98%. It remains 7.13 tok/s behind
DFlash2, corresponding to 14.24 extra decode seconds across
3,570 tokens. The option stays explicitly experimental because
the prior chat probes lose parity.
[Same-build native timings and token checks](native-tail-recheck-runs.json).

### Training for pair verification cost

The optional `--routing-cost-weight` objective encourages a correct
winner above the serving proposal margin and penalizes a wrong winner
above that margin. The smooth hit term compares the gold score with
the strongest wrong score. The miss term compares the strongest
wrong score with the larger of the gold score and the second wrong
score, so a close pair of wrong candidates has a lower estimated
proposal cost. The miss-to-hit cost ratio is 0.30, consistent with
the observed pair and singleton timings. The hardest-rival term
continues to provide a ranking gradient on very difficult examples.

Start from the original rival checkpoint and replay request-local
n-grams over 400 training prompts from the code, math and chat
groups. The matched arms train on 5,784 in-shortlist n-gram misses
for 600 steps, seed 0 and learning rate 0.0001. The outside-shortlist
arms have 2,667 additional rows. `--routing-include-outside` applies
the same miss cost to those rows and weights the two pools by their
counts. A separate arm combines the new objective with the earlier
abstention penalty. The fixed-margin and margin-sweep results use
the same target replay and include outside-shortlist outcomes.

Across the 14 coding prompts, the original ranker sees 2,601
positions where n-grams provide no candidate. Of those, 707 labels
are outside the shortlist and another 603 rank below the first
eight proposals. Only 153 of the 707 positions use an off-list
token observed in the selected training rows. A static 512-token
extension by training frequency covers 89 positions. A causal pool
of the 32 most recent distinct off-list tokens covers 240 positions.
These coverage counts assume an oracle selects the right token and
do not measure a trained selector's acceptance or its cost.

The prevalence-weighted cost arm improves fixed-margin code
replay by 0.06 tok/s on development and 0.05 tok/s on follow-up
versus the matched control. The abstention-only control is faster
on development code. The results provide little evidence of a
coding speed gain from this training change.

| Native chat lane | Decode tok/s | Exact vs direct |
| --- | ---: | ---: |
| Matched hard control | 35.69 | 5/6 |
| Abstention only | 36.42 | 5/6 |
| Cost with abstention | 36.13 | 4/6 |
| Cost with abstention and proposal margin 1.25 | 36.28 | 5/6 |
| Existing specialist | 35.55 | 6/6 |

These six-prompt runs use the same server binary as the native
tail-recheck comparison with its tail option disabled. The tuned
margin is selected on these same six replay inputs. The scored
chat proposals improve under some settings, while the tested cost
arms do not match the existing specialist's native parity.
[Training, shortlist coverage and native checks](routing-cost-ranker-runs.json).

### NVFP4-trained checkpoints on MLX

The B200 fixed-shortlist checkpoints load unchanged in the native MLX
probe. On the canonical MLX recordings, they score 35.23% and 34.40%
first-token top-1, and 1.416 and 1.397 tokens per round for seeds 0 and 1.
The source teacher uses 96-token continuations for all added prompts.
Backend, trace length, and training-window count differ from the native
MLX training experiment, so the transfer does not isolate those effects.

| Cohort | Route | Decode tok/s | Accepted drafts | Exact vs direct |
| --- | --- | ---: | ---: | ---: |
| Original | Direct | 33.19 | 0 | Reference |
| Original | NVFP4 checkpoint | 35.39 | 226 | 11/12 |
| Original | NVFP4 checkpoint with n-gram | 36.31 | 263 | 11/12 |
| Fresh | Direct | 33.20 | 0 | Reference |
| Fresh | NVFP4 checkpoint | 35.70 | 266 | 10/12 |
| Fresh | NVFP4 checkpoint with n-gram | 38.78 | 305 | 11/12 |

The causal audit localizes the fresh MLX-trained hybrid's mismatch at
token 92. The serial reference chose ID 9077 with a logit margin of
0.03125. A singleton step from the speculative cache at the same prefix
also chose 9077, with a margin of 0.015625. The two-row route chose
ID 25. Disabling the MXFP4 verify QMM did not change this result. The
existing exact recurrent setting matched the serial output on the
audited prompt, both with and without the QMM override.

In full-cohort reruns, both direct and hybrid commands used
`AX_MLX_QWEN_LINEAR_MTP_EXACT=1` and `AX_MLX_MTP_VERIFY_QMM_MXFP4=0`.
The recurrent setting resolves the audited discrepancy and different
mismatches remain elsewhere in the cohort.

| Cohort | Route | Decode tok/s | Exact vs direct |
| --- | --- | ---: | ---: |
| Original | Direct | 32.50 | 12/12 |
| Original | MLX checkpoint with n-gram | 35.57 | 11/12 |
| Original | NVFP4 checkpoint with n-gram | 37.71 | 12/12 |
| Fresh | Direct | 32.23 | 12/12 |
| Fresh | MLX checkpoint with n-gram | 38.20 | 11/12 |
| Fresh | NVFP4 checkpoint with n-gram | 39.30 | 11/12 |

The faster hybrid checkpoint matched all 12 original prompts with this
profile and missed one of the 12 fresh prompts. The MLX-trained
learned-shortlist checkpoint matched both cohorts in the ordinary
two-row margin-gated probe. [Raw outputs and parity audits](mlx-hybrid.json).

### Recheck low-margin target logits

The two-row verifier can re-run a single target row from the pre-round
cache when a row that would emit a token has a small top-two logit gap.
This checks target scores after verification. The earlier 1.0 neural
proposal margin still controls whether a pair is attempted. N-gram
proposals also use the target check.

These runs use the same 96-token cap and two 12-prompt MLX cohorts on
M2 Ultra. Each accepted pair produces two tokens, and each target
recheck discards the tentative pair before committing the singleton.

| Cohort | Hybrid checkpoint | Target gap | Decode tok/s | Rechecks | Exact vs direct |
| --- | --- | ---: | ---: | ---: | ---: |
| Fresh | Direct reference | — | 33.13 | 0 | Reference |
| Fresh | MLX | Off | 37.41 | 0 | 11/12 |
| Fresh | MLX | 0.125 | 36.66 | 12 | 12/12 |
| Fresh | NVFP4 | 0.125 | 37.82 | 6 | 11/12 |
| Fresh | NVFP4 | 0.25 | 36.87 | 25 | 11/12 |
| Original | Direct reference | — | 33.18 | 0 | Reference |
| Original | MLX | 0.125 | 33.65 | 22 | 12/12 |
| Original | NVFP4 | 0.125 | 35.23 | 23 | 12/12 |
| Original | NVFP4 | 0.25 | 34.66 | 42 | 12/12 |

The MLX checkpoint at 0.125 matched all 24 prompts, with a 10.6% gain
on the fresh set and a 1.4% gain on the original set against their
direct references. The threshold was explored on these cohorts. The
transferred checkpoint still differs at output token 95 of
`hybrid-code-cursor` at both thresholds. The check gives bounded
parity evidence and adds a target forward on each recheck.

The forced-recheck audit raised the threshold so all 66 attempted
pairs in `hybrid-prose-handbook` fell back. Its 96 tokens matched the
singleton shadow. The counter reports 227 evaluated rows across 95
decode rounds, including both discarded rows per recheck.

Append `--verify-margin 0.125` after `--ngram` to reproduce a gated
run. [Raw runs](mlx-verify-margin.json) and
[forced-recheck audit](mlx-forced-singleton-audit.jsonl).

### Results by workload

The fixed-shortlist replay measures code (10 prompts), math (9) and
prose (9). The table averages the two CPU-rescored seeds' tokens per
round. Prose here consists of single writing requests.

| Target teacher | Code | Math | Prose |
| --- | ---: | ---: | ---: |
| MLX MXFP4 | 1.230 → 1.238 | 1.186 → 1.261 | 1.339 → 1.337 |
| B200 NVFP4 | 1.214 → 1.298 | 1.230 → 1.486 | 1.303 → 1.446 |

A separate MLX probe uses six multi-turn conversations, with two
requesting Traditional Chinese. Each input has a user message, an
assistant response and a follow-up user message. The same two-row
verifier, draft margin 1.0, target gap 0.125 and n-gram route are
used for both checkpoints. These are single passes with the same
forced 96-token cap. One direct trace crosses an end-of-turn token
at position 29.

| Chat route | Decode tok/s | Accepted drafts | Exact vs direct |
| --- | ---: | ---: | ---: |
| Direct | 32.81 | 0 | Reference |
| 138-prompt control hybrid | 32.53 | 78 | 4/6 |
| 758-prompt fixed-shortlist hybrid | 32.57 | 77 | 5/6 |

The expanded chat arm still differs at token 83 in `chat-budget`.
The six-prompt test shows no meaningful speedup from the expanded
training set. [Chat inputs](mlx-chat-prompts.jsonl) and
[raw outputs](mlx-chat-runs.json).

### Multi-turn training and coding shortlist reachability

Adding 128 templated English and Traditional Chinese chat prompts
increases the MLX training split to 886 requests. The added teacher
continuations are 32 tokens. The original 28 targets and the six new
multi-turn evaluations are held out. Training keeps the original
expanded MLX shortlist and matches steps and widths. The six-chat
offline scores improve from 1.205 to 1.215 tokens per round for seed 0
and 1.183 to 1.223 for seed 1. Code changes from 1.247 to 1.237 and
1.229 to 1.260. In the native chat probe seed 0 measured 31.87 tok/s
with 81 accepted drafts and 4/6 exact outputs against the nearby
32.81 tok/s direct reference. This is a small offline improvement
without a demonstrated online speedup.
[Training prompts](mlx-chat-training-prompts.jsonl),
[offline replay](mlx-chat-training-replay.json) and
[native probe](mlx-chat-retrained.jsonl).

On the 10 held-out coding prompts, the fixed shortlist covers 69.7%
of the next target tokens on both teachers. A perfect ranker using
that same shortlist has a seven-draft bound of 2.99 tokens per round
on MLX and 2.95 on B200, versus the measured fixed-shortlist acceptance
of about 1.25 and 1.30 for seed 0. The reachability bound assumes
perfect ranking and an optimal stop at each round.

### Longer coding continuations

Run four original and four fresh coding inputs up to 256 greedy tokens
each on M2 Ultra. The two hybrid arms use the same proposal margin 1.0,
request-local n-grams and target verify margin 0.125. Each run times
2,040 tokens after prefill.

| Route | Decode tok/s | Accepted drafts | Exact vs direct |
| --- | ---: | ---: | ---: |
| Direct | 33.16 | 0 | Reference |
| 138-prompt control hybrid | 34.74 | 407 | 8/8 |
| 758-prompt expanded hybrid | 34.69 | 411 | 8/8 |

The expanded hybrid is 4.6% faster than direct in this bounded test.
Both checkpoints trigger 42 target rechecks and achieve nearly the
same rate. The result supports the hybrid decode route on these
prompts. It does not establish a speed improvement from the extra
training for long code. [Inputs](mlx-long-code-prompts.jsonl) and
[raw decode results](mlx-long-code.json).

## Request-local vocabulary pointer

The replay trained two small listwise rankers on the M2 Ultra GPU with
MLX, using 400 prompts disjoint from evaluation by request ID and exact
input tokens. Both score the last 32 distinct tokens outside the draft
shortlist at causal n-gram misses. One uses request history and the
other also uses the cosine similarity of the current pre-anchor hidden
state and the pre-anchor state of the candidate's last occurrence.
An abstain class covers targets absent from the candidates. The
replay only attempts the pointer when the existing ranker abstains,
and freezes its confidence gate on eight development code prompts.

| Cohort | Baseline tok/s | History ranker tok/s | Zero-cost perfect pointer tok/s |
| --- | ---: | ---: | ---: |
| Code development (8) | 38.67 | 38.72 | 40.01 |
| Code followup (6) | 39.32 | 39.44 | 40.31 |
| Chat (6) | 34.92 | 34.79 | 36.26 |
| Math (4) | 39.15 | 39.46 | 40.55 |

All rates are fixed-teacher replay estimates with previously measured
verifier timings. The history ranker column charges a hypothetical
0.10 ms per reached pointer call, including abstentions. Math uses code
timings as a proxy. The history ranker recovered 29 of 93 reachable
followup code targets as top-1 before routing, and the frozen policy
accepted 7 of its 10 followup proposals. The hidden-state arm recovered
the same 29 and estimated 39.43 tok/s. Even a perfect zero-cost pointer
on this narrow fallback route adds only 0.99 tok/s on followup code.
The experiment leaves native serving untouched. It includes no native
timing or output-equivalence claim.

[Replay script](replay_context_pointer.py) and
[full cost sensitivity and cohort results](context-pointer-replay-runs.json).

## Reproduction

Generate the same input records, then split off the added rows for MLX.

```sh
base=benchmarks/results/ax-draft-mlx-multi-tap
run=benchmarks/results/ax-draft-scale
python "$run/build_prompts.py" "$base/prompts.jsonl" "$pack/tokenizer.json" scale.jsonl
rg '"id": "scale-' scale.jsonl > new-prompts.jsonl
cargo +1.99.1 build --release -p ax-engine-mlx --bin ax_draft_teacher
probe=target/release/ax_draft_teacher
"$probe" "$pack" new-prompts.jsonl new-teacher 24
python "$run/combine_recordings.py" control "$original_teacher"
python "$run/combine_recordings.py" expanded "$original_teacher" new-teacher
```

The SHA-256 of `scale.jsonl` is
`e59487d102a76c9710306a8dd739cceb0d4f3899a821f412cca590cddcb2fcfd`.
Use the [previous teacher instructions](../ax-draft-mlx-multi-tap/README.md)
to create the original recording. On B200, capture all of `scale.jsonl`
using `capture_ax_draft_teacher.py`, batch size 8, length 96, hidden size
5120 and target vocabulary size 248320. Use the resulting recording as
`expanded`, then create the matching control from its first 166 prompts.

```sh
python "$run/combine_recordings.py" control expanded --limit-first 166
```

Train each arm from scratch. Use `--device cpu` for the MLX experiment
and `--device cuda` for the NVFP4 experiment.

```sh
for seed in 0 1; do
  python scripts/train_ax_draft.py control "control-$seed" \
    --width 256 --depth 7 --vocab 4096 --steps 2500 --seed "$seed" \
    --depth-decay 0.35 --holdout $(cat "$base/holdout-ids.txt")
  python scripts/train_ax_draft.py expanded "expanded-fixed-$seed" \
    --width 256 --depth 7 --vocabulary-from control-0/config.json \
    --steps 2500 --seed "$seed" --depth-decay 0.35 \
    --holdout $(cat "$base/holdout-ids.txt")
done
```

Replace `--vocabulary-from control-0/config.json` with `--vocab 4096`
for the learned-shortlist arm. The wider B200 arm uses `--width 512`
and `--vocab 8192` and changes two model dimensions together.

Probe all MLX checkpoints with the same held-out subset. Run this sequence
in reverse for the second pass.

```sh
rg '"id": "tap-test-' "$base/prompts.jsonl" > mlx-online-prompts.jsonl
"$probe" "$pack" mlx-online-prompts.jsonl direct.jsonl 96 --direct
for arm in control expanded-fixed expanded-learned; do
  "$probe" "$pack" mlx-online-prompts.jsonl "$arm.jsonl" 96 "$arm-0" 2 --min-margin 1.0
done
python scripts/evaluate_ax_draft.py direct.jsonl control.jsonl expanded-fixed.jsonl expanded-learned.jsonl
```

## Mixed coding fit of the independent 0.8B resident

The mixed-code LoRA trainer fits blocks 19 and 23 on target continuations from MBPP and HumanEval. It rewards the probabilities of the first correct token and two consecutive correct tokens. Of 239 coding tasks, 155 trained the model, 36 selected the update, and 48 measured held-out agreement after requantization. Correct successive proposals increased from 3,315/4,324 (76.67%) to 3,470/4,324 (80.25%). A second run reproduced the quantized pack byte for byte.

On M2 Ultra, the routed resident matched direct greedy decoding on 6/6 independent functions, 12/12 later HumanEval requests and 8/8 long coding requests. It proposed tokens on 6, 12 and 2 requests respectively. On the six functions it took 170 verifier rounds versus 166 for the original resident. On the twelve later requests it took 367 versus 368. The held-out proposal improvement has yet to demonstrate an M5 speed gain. [Fit partitions, checkpoint bindings and per-request native evidence](mixed-resident-lora-runs.json)

Reproduce the fit with the archived rollouts and resident pack in the shared model directory. Choose a fresh output directory.

```sh
models=/Volumes/Ext16TR0/models
adapter_dir="$models/ax-draft-qwen38-27b-resident-source-refresh-r64"
experiment="$adapter_dir/mixed-lora-blocks-19-23"
.venv/bin/python benchmarks/results/ax-draft-scale/fit_resident_backbone_lora.py \
  --mixed-code --resident "$models/AX-Qwen3.5-0.8B-decision-MLX-AXQ-MXFP4-MTP" \
  --adapter "$adapter_dir/adapter.safetensors" --readout "$experiment/readout.json" \
  --rollouts "$experiment/rollouts" --output mixed-resident-fit
```

### Fitting for verification calls

The mixed coding trainer also accepts `--round-objective`. Its loss estimates the number of verifier calls left in each recorded continuation. Each two-proposal round advances by one, two or three tokens. The gradient follows the probabilities of reaching each subsequent boundary. An optional `--round-margin-temperature 0.5` bases the hit probability on the target token’s margin over its best competitor. Requantized development rounds select the checkpoint, with the initial resident eligible.

On 48 separate coding tasks, the two-proposal greedy replay took 1,677 calls with the original resident, 1,664 with the probability objective and 1,663 with the margin objective. Native M2 Ultra decoding also uses a third proposal and history copies. On six functions the corresponding native counts were 166, 169 and 170. On twelve later requests they were 368, 370 and 370. All three matched direct output on both cohorts. The native results give no basis to select either checkpoint for M5 performance. The training command above reproduces these variants by adding the corresponding flags. [Checkpoint identities, selection scores and native per-request results](resident-round-objective.json)

### Distilling the independent resident to 20 layers

The fitter selects a group of four blocks on 36 coding tasks, fits the group's residual into the preceding FFN down projection using 155 training tasks, and quantizes the result back to MXFP4. The selected model removes original layers 8 through 11. The runtime uses 20 layers and the existing projection at layer 7. Its loader is on the experimental resident branch at commit `7613fceb3`.

The 20-layer candidate matched the M2 Ultra direct token stream and finish reason on 6/6 functions, 12/12 later HumanEval prompts and 8/8 long coding prompts. It proposed tokens on two of the eight long prompts. Under the same gate and executable, alternating 24/20/20/24 layers gave 54.11/50.44/50.25/53.97 decode tok/s on six functions and 52.61/51.24/50.81/52.57 on the twelve later prompts. Verification increased from 166 to 181 rounds and from 368 to 384 respectively. These development measurements keep the 24-layer model as the control. [Per-request checks, checkpoint bindings and both paired passes](resident-depth-fold.json)

Using the model paths above, reproduce the fold in a fresh directory.

```sh
.venv/bin/python benchmarks/results/ax-draft-scale/fit_resident_depth.py \
  --resident "$models/AX-Qwen3.5-0.8B-decision-MLX-AXQ-MXFP4-MTP" \
  --adapter "$adapter_dir/adapter.safetensors" --vocab "$experiment/readout.json" \
  --rollouts "$experiment/rollouts" --partitions "$experiment/fit.json" --out resident-depth-20
```

### Training on the resident's decoding trajectory

With `--trajectory-objective`, the trainer scores a third proposal from the resident's MTP head and replays history copies over committed tokens. It trains on the positions reached during greedy replay. The 24-layer checkpoint reduced held-out simulated verification calls on 48 coding tasks from 1,356 to 1,333 on M4 and from 1,354 to 1,337 on M2 Ultra. The 20-layer checkpoint reduced M4 calls from 1,400 to 1,378. These are offline round counts. The 14-prompt native timings in the receipt measure the candidates before this training. [Training identities and native controls](resident-trajectory-runs.json)

Using the paths and fold from the preceding examples, train and export a standalone MLX resident. The final pack includes the tokenizer, MTP head, native tensor descriptors and 20 renumbered backbone layers. On 48 held-out requests the exported pack reproduced every checked backbone and MTP hidden state from the training representation.

```sh
.venv/bin/python benchmarks/results/ax-draft-scale/fit_resident_backbone_lora.py \
  --mixed-code --round-objective --trajectory-objective --round-margin-temperature 0.5 \
  --resident "$models/AX-Qwen3.5-0.8B-decision-MLX-AXQ-MXFP4-MTP" \
  --adapter "$adapter_dir/adapter.safetensors" --readout "$experiment/readout.json" \
  --rollouts "$experiment/rollouts" --depth-fold resident-depth-20 --output trajectory-20
.venv/bin/python benchmarks/results/ax-draft-scale/materialize_resident_depth.py \
  trajectory-20/pack trajectory-20/depth-fold trajectory-20-standalone
```

The trained 20-layer pack subsequently matched all 6 independent functions, 12 later functions and 8 raw coding prompts on M2 Ultra. It proposed on 6, 12 and 2 requests, respectively. Against its original 20-layer control, verification fell from 181 to 180 rounds on the six functions and from 384 to 374 on the twelve. On M4 Pro the trained 20- and 24-layer models each matched 6/6 and 12/12 on the function cohorts and 7/8 on the raw prompts. The first mismatch on the same raw matrix prompt moved with the checkpoint. Both routed all six math and all six chat requests to direct decoding and matched their outputs. The independent resident's MTP K/V-only catch-up experiment preserved all tested coding streams and round counts, with no consistent throughput improvement in alternating passes on M2 Ultra. [Per-request native results and K/V-only passes](resident-trajectory-runs.json)
