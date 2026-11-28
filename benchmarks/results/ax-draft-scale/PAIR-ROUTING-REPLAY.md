# AX Draft confidence routing on MLX

The learned one-token proposer and the request-local n-gram table can
disagree or offer a low-confidence token. The original route uses the
longest available two- to four-token n-gram context before considering
the learned draft. The optional `--ngram-confidence` threshold uses the
existing majority-recurrence lookup, including fallback to a shorter
context whose vote fraction clears the threshold. If the table declines,
the learned proposal and its margin gate run as usual.

## Fixed-trace estimate

Capture the same exact greedy teacher tokens and pre-anchor hidden rows
that the probe uses. The replay reconstructs the bounded n-gram
continuation table from the prompt and committed output prefix, and
runs the depth-0 scorer from the frozen NVFP4-trained v3 checkpoint in
NumPy. Each simulated request advances by the accepted prefix and the
target token. It charges 31 ms for a singleton, 38 ms for a pair, and
0.9 ms for the learned proposal calculation. These are approximate
costs from the earlier profiling pass. Fixed-trace replay does not
model verifier-margin retries or numerical drift across cache updates.

The first eight coding requests select the thresholds. The six additional
coding requests and all six chat requests are scored with the same
selected thresholds. The selected profile is 1.75 for the learned
margin and 0.9 for the n-gram vote fraction. The baseline uses 1.0 and
0.0. Both require at least one n-gram observation and a minimum context
of two tokens. The frozen prompt inputs and the direct output IDs match
the earlier native probe.

A dynamic-programming bound uses future outcomes to route only correct
proposals on the recorded trace. It uses the same singleton/pair
costs and gives the proposal source zero cost. A second bound
allows a perfect learned ranker to select any token already in
its fixed 3,080-token shortlist.

| Cohort | Known proposals, ideal routing tok/s | Perfect shortlist ranker tok/s |
| --- | ---: | ---: |
| Code | 41.16 | 48.18 |
| Chat | 37.70 | 43.66 |

The estimates give the existing coding proposals limited room from
routing alone at these costs. On the fixed code traces the learned
top-1 is correct at 1,162 of 3,570 positions. The required token is
present in the shortlist at 2,556 positions. An output-bias-only
adaptation and a rank-24 output-head adaptation on 758 existing MLX
training requests were also screened in fixed-trace replay. Relative
to the original checkpoint, the bias-only arm estimates +0.49% on the
six additional coding inputs and +0.16% on chat. The rank-24 arm
estimates +0.97% on those coding inputs and −1.35% on chat. These arms
are evaluated separately from the routing thresholds.

Grok Build, Claude Code Opus 5.5 xhigh, Antigravity, and AX Code Qwen
4 Max reviewed the routing diagnostic. They called for splitting
by complete request, retaining raw token IDs, and checking actual
committed-cache behavior.

## Native probe

On M2 Ultra 192 GB with MLX 0.32.4, the code run used 256 greedy
output tokens per prompt and the chat run used 128, including the
prefill anchor. The route comparison ran candidate then baseline
on code, followed by baseline then candidate on chat. The timers
measure decode after the anchor. The reference is the probe's exact
direct output on the same prompt IDs and budgets.

| Cohort | Baseline tok/s | Candidate tok/s | Bounded change | Candidate exact |
| --- | ---: | ---: | ---: | ---: |
| Original code | 36.17 | 36.45 | +0.8% | 8/8 |
| Additional code | 36.04 | 36.54 | +1.4% | 6/6 |
| All code | 36.11 | 36.49 | +1.0% | 14/14 |
| Chat | 33.41 | 33.64 | +0.7% | 4/6 |

The code candidate reduces pair attempts from 1,804 to 1,405 and
extra singleton redo from 83 to 66. The accepted proportion increases
from 46.4% to 55.6%, while the absolute accepted count drops from 837
to 781. The original chat route matches all six sequences. The candidate
changes `chat-shift` at token 115 and `chat-reading-zh` at token 23,
so it remains an explicit probe setting. The routing profile retains
the separate serving/probe comparability limits.
The six additional coding requests repeat in baseline-then-candidate
order and remain 6/6, at 35.76 and 36.48 tok/s, respectively. The
explicit threshold of zero reproduces `--ngram` token IDs, acceptance
counts, and fallback counts in the four-request CLI control.
The follow-up using only a 1.25 learned margin matches three of six
chat streams against the probe reference.
[Full native outputs and timings](pair-routing-replay-runs.json).
[Prior DFlash2 serving comparison](DFLASH2-PAIRED.md).

## Output-bias calibration and the serving reference

Fit only the checkpoint's 3,080 output biases on 23,137 first-row
examples from 758 earlier MLX teacher requests. The training split
excludes evaluation IDs and the original checkpoint's held-out IDs.
The base weights, shortlist and runtime settings are fixed. The
calibration uses 200 minibatches of 512, an Adam step size of 0.01,
and an L2 term of `10 / vocabulary size`. The checked-in script
reproduces the tested checkpoint byte-for-byte. Its safetensors
SHA-256 is
`013f44a7c1920bcc0ce6ed364d277bf2253dbe5eae63cd8c96dedc323e86a269`.

The four earlier probe/serving disagreements all follow the serving
reference in the bias-only control. The full-cohort replay uses the
original n-gram and verifier settings and compares both exact references.

| Cohort | Bias-only tok/s | Exact vs probe direct | Exact vs serving direct |
| --- | ---: | ---: | ---: |
| Code | 36.17 | 12/14 | 14/14 |
| Chat | 33.15 | 4/6 | 6/6 |

The unadapted model matches the serving reference on 12/14 code and
4/6 chat requests. Calibration changes the proposal schedule, so it
can alter accumulated numerical cache state. All 20 serving matches
are observed token-sequence results from this workload. The bias
checkpoint remains experimental, and the probe and server retain
separate throughput measurement boundaries.
Combining the bias calibration with the higher routing thresholds
matches two of four serving sequences in the regression control.

## Reproduce

Use the [original code inputs](mlx-long-code-prompts.jsonl),
[additional code inputs](selective-projection-fresh-prompts.jsonl), and
[chat inputs](mlx-chat-prompts.jsonl). Concatenate the code inputs in
that order. Run the replay with the seed-0 v3 checkpoint from the
[accuracy study](ACCURACY.md). Use the expanded MLX training recording
described in the scale experiment for `mlx_training_teacher`.
[Training capture setup](README.md#reproduction).

```sh
export AX_MLX_QWEN_LINEAR_MTP_EXACT=1
export AX_MLX_INVARIANT_MXFP4_QMV_FAST=1
probe=target/release/ax_draft_teacher
"$probe" "$pack" "$code" code-teacher 256
"$probe" "$pack" "$chat" chat-teacher 128
python benchmarks/results/ax-draft-scale/replay_pair_routing.py \
  "$draft" code-teacher "$code" chat-teacher "$chat"
python benchmarks/results/ax-draft-scale/calibrate_pair_bias.py \
  "$draft" "$mlx_training_teacher" "$bias_draft" \
  --exclude-prompts "$code" "$chat"
"$probe" "$pack" "$code" code-pair.jsonl 256 "$draft" 2 \
  --min-margin 1.75 --ngram-confidence 0.9 --verify-margin 0.125 \
  --selective-mxfp4-stock-output
```
