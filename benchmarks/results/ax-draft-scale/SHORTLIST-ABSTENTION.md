# AX Draft shortlist abstention training

The AX Draft ranker uses a fixed shortlist of 3,080 tokens. A neural
proposal is necessarily wrong when the next teacher token is absent.
The existing trainer drops these examples. This experiment keeps that
training and supplies a second batch whose teacher token is outside the
shortlist. A hinge loss penalizes proposal gaps greater than half the
checkpoint's serving margin. It has zero gradient for an already
low-confidence example. The loss and additional sampling are opt-in.
Checkpoint format, serving thresholds and target verification stay fixed.

Three arms warm-start the [rival-only checkpoint](RIVAL-RANKER.md) on
the M2 Ultra GPU. All share the same seed, 600 steps, batch size 128,
learning rate 0.0001, and hardest-rival objective. They sample the same
sequence of in-shortlist batches from 25,401 examples. The two
abstention arms use an independent RNG and draw an additional batch
from 5,937 out-of-shortlist examples per step, at loss weights 0.1 or
0.3. The recording combines the original expanded MLX teacher and
the chat teacher, including held-out recordings that the trainer excludes.
No trained prompt in any arm matches an evaluation ID or complete
tokenized input.

## Fixed teacher traces

The eight development code prompts choose weight 0.3 at the existing
1.0 proposal threshold. The remaining six code and all six chat prompts
are readouts. Counts below are measured across all teacher positions,
including positions where native serving can use an n-gram. Replay
throughput uses measured verifier costs and approximate n-gram routing.

| Cohort | Ranker | High-confidence outside-shortlist proposals | High-confidence correct proposals | Est. tok/s |
| --- | --- | ---: | ---: | ---: |
| Development code | Warm start | 222 / 658 | 503 | 36.96 |
| Development code | Continued control | 252 / 658 | 518 | 36.98 |
| Development code | Abstention 0.1 | 219 / 658 | 515 | 37.08 |
| Development code | Abstention 0.3 | 193 / 658 | 507 | 37.19 |
| Additional code | Warm start | 141 / 356 | 495 | 37.59 |
| Additional code | Continued control | 141 / 356 | 509 | 37.68 |
| Additional code | Abstention 0.1 | 125 / 356 | 503 | 37.62 |
| Additional code | Abstention 0.3 | 111 / 356 | 495 | 37.62 |
| Chat | Warm start | 126 / 343 | 134 | 33.62 |
| Chat | Continued control | 118 / 343 | 134 | 33.98 |
| Chat | Abstention 0.1 | 72 / 343 | 130 | 34.25 |
| Chat | Abstention 0.3 | 38 / 343 | 120 | 34.27 |

A threshold sweep checks whether abstention simply shrinks proposal gaps.
At an outside-shortlist count no greater than weight 0.3, the continued
control retains at most 496 versus 507 correct proposals on development
code, 492 versus 495 on additional code, and 90 versus 120 on chat.
This is a comparison of the measured threshold grid. Per-cohort
control thresholds illustrate the trade-off and do not define a new
serving policy. The additional-code control reaches 37.83 estimated
tok/s at its matched point versus 37.62 for the candidate. More
high-confidence correct proposals on the fixed trace can still yield
less improvement after n-gram priority and round skipping.

## Native serving

The new runs use the same optimized MLX server executable as the
[prior run](RIVAL-ROUTING.md), with a new process and one warmup per
arm. All streams are checked against the saved direct greedy IDs
from the earlier [paired serving run](PAIR-SYNC-SERVING.md).
Code requests emit 256 tokens and chat requests emit 128. The
throughput calculation uses the SDK decode timer after the prefill
anchor. Direct and DFlash2 were not rerun in this campaign. The
new timed launches are ordered 0.3, continued control, then
0.1 on chat. The next two launches repeat chat with the continued
control and the prior rival-only checkpoint, in that order. The final
launch checks a same-seed 0.3 retraining run on chat.

| Ranker | Code exact | Code tok/s | Chat exact | Chat tok/s |
| --- | ---: | ---: | ---: | ---: |
| Prior rival-only | 14/14 | 37.00 | 5/6 | 33.87 |
| Continued control | 13/14 | 36.65 | 6/6 | 34.00 |
| Abstention 0.1 |  |  | 5/6 | 34.42 |
| Abstention 0.3 | 14/14 | 37.00 | 5/6 | 34.42 |

The continued control differs at token 64 of `tap-test-code-break`,
and both abstention arms differ at token 83 of `chat-budget`.
The prior ranker differs at token 115 of `chat-shift`.
The 0.3 arm verifies 193 proposals and accepts 101 on chat,
versus 285 and 116 for the continued control. On code it verifies
1,639 and accepts 843, versus 1,780 and 856. The reduction in
proposed drafts therefore also reduces accepted drafts relative
to the continued control. The 0.1 arm was screened on chat alone.

The continued control repeats 6/6 chat at 34.22 tok/s. The prior
ranker repeats 5/6 at 33.66 tok/s. Each checkpoint reproduces all
six of its earlier streams and its proposal and acceptance counts.
The two measurements pool to 34.11 and 33.77 tok/s, respectively,
an observed increase of about 1%. The launches were sequential.
The continued control's code regression prevents promotion as a
shared checkpoint. The prior 45.90 code and 36.99 chat DFlash2
rates remain ahead.

Same-seed 0.3 retraining produced weight differences up to
approximately 7.2e-6. It reproduced the fixed-trace summary and all
six native chat streams and route counts. It reached 34.65 tok/s and
still differed from direct at token 83 of `chat-budget`.

The continued control and 0.3 candidates were retained locally as
`mlx-pair-abstain-control-0` and `mlx-pair-abstain-0.3-0`. No serving
default changed. The checkpoint digests, native streams and replay
counts are in the [run receipt](shortlist-abstention-runs.json).

Ruff, gradient checks above and below the abstention boundary, legacy
two-token training-layout checks, holdout checks, proposal counter
boundary checks, and invalid-weight CLI checks passed. Claude Code
Opus 5.5 xhigh, Antigravity, and AX Code Qwen 4 Max reviewed the
comparison. Qwen 4 Max also reviewed the matched-threshold finding.
Grok Build returned HTTP 402.

## Reproduce

Use the combined expanded MLX and chat teacher recording from the
[scale experiment](README.md), the rival-only warm start, the fixed
code and chat prompt fixtures, and the 27B target pack.

```sh
bench=benchmarks/results/ax-draft-scale
for weight in 0 .1 .3; do
  python "$bench/finetune_pair_ranker.py" "$draft" "$training_teacher" "abstain-$weight" \
    --exclude-prompts "$bench/mlx-long-code-prompts.jsonl" \
      "$bench/selective-projection-fresh-prompts.jsonl" "$bench/mlx-chat-prompts.jsonl" \
    --steps 600 --learning-rate .0001 --rival-weight 1 --abstention-weight "$weight"
done
python "$bench/evaluate_first_token.py" "$recordings" \
  "$bench/oracle-verifier-width-runs.json" "$draft" abstain-{0,.1,.3} \
  --proposal-margins $(seq 0.5 0.025 4) 4.5 5 6 8
```

Use the [native harness](AX-DRAFT-SERVING.md#reproduce) for the
continued control and weight 0.3. Pass the six chat IDs with
`--only` for the weight 0.1 screen and both repeat runs.
