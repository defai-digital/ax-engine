# AX Draft recurrent block continuation

The trained long-code v3 checkpoint supplies the first learned
proposal. The request-local n-gram still has priority. An independent
gated recurrent head then autoregressively proposes up to three
additional tokens, using the same pre-anchor target feature and the
proposed parent token at each step. Parents outside the shortlist
map to an unknown embedding. The original n-gram token is still
verified verbatim. The first scorer, vocabulary, and target weights
stay frozen.

The trainer uses the 1,006-prompt long-code recording and masks
cross-request targets and post-EOS targets. During training it
consumes teacher parents. During replay it consumes its guesses.
One arm trains on all valid windows and one assigns a quarter
weight when the frozen first scorer misses the gold parent. Each
runs 1,800 updates per seed on M2 Ultra with MLX. The eight code
development prompts choose maximum width and a confidence threshold.
Training uses a dense one-hot embedding projection to make repeated
parent-token gradients deterministic. Replay uses the equivalent
embedding lookup.
The six code followup, 12 HumanEval, and six chat prompts do not
participate in training or routing calibration.

## Replay and cost sensitivity

An additional router fits conditional acceptance probabilities on
the eight development requests. It uses proposal margins and n-gram
statistics, then selects the width minimizing expected measured
latency less the value of the expected emitted tokens. The one-draft
policy retains its proposal margin of 1.0. All routes reuse fixed
teacher states, so rechecks and cache drift are approximated by
previously measured outcome costs. The replay charges the measured
incremental cost of computing all four proposals before the width
decision. It uses known EOS only to close fresh teacher traces.

The width-sensitivity calculation scales incremental costs above
the pair verifier, while holding singleton and pair costs fixed.
It is a hypothetical cost change. The separate perfect-router
ceiling can choose which prefix to verify with no timing penalty for
drafting, and the perfect-draft ceiling also assumes every proposal
is correct. The [same-server DFlash2 result](LONG-CODE-TEACHER.md)
on the 12 HumanEval tasks is 66.98 tok/s and 12/12 exact.

| Model | Existing code dev | Existing code followup | Fresh code | Chat |
| --- | ---: | ---: | ---: | ---: |
| One draft | 38.88 | 39.43 | 43.53 | 35.39 |
| All, seed 42 | 38.12 | 38.88 | 43.13 | 34.61 |
| Reachable, seed 42 | 38.35 | 39.05 | 43.52 | 35.00 |
| All, seed 43 | 38.21 | 38.84 | 43.02 | 34.67 |
| Reachable, seed 43 | 38.25 | 38.96 | 43.58 | 34.89 |

The values are replay estimates in tok/s. With the historical
selective verifier costs, the calibrated width router never widens
fresh-code verification at seed 42. The best tested block predicts
93 complete four-token prefixes out of 1,250 eligible fresh-code
positions. Cutting incremental width costs by half lifts the best
calibrated fresh-code estimate to 44.81 tok/s. The fixed-margin and
calibrated results do not support a serving switch.

## Native matched-prefix width probe

The probe uses three of the fresh HumanEval prompts and tests known
proposals plus a rejection at every draft position. Each trial starts
from a freshly cloned singleton prefix and uses the target top-two
margin guard. The lanes are selective exact, stock projection with
exact arithmetic, stock projection with relaxed verification and the
verify QMM option enabled, and selective exact again. Each lane uses
the same release probe, 48 matched prefixes, and per-layer submission.
Parity compares committed tokens to the singleton sequence within each
lane. This does not measure accumulated drift in a full decode.

| Profile | 1 row | 2 rows | 3 rows | 4 rows | 5 rows | Matched trials |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| selective | 30.44 | 34.57 | 49.40 | 61.29 | 87.10 | 720/720 |
| stock-exact | 30.46 | 48.77 | 49.43 | 61.31 | 87.13 | 720/720 |
| stock-relaxed | 30.19 | 35.71 | 46.15 | 50.11 | 59.92 | 720/720 |
| selective-repeat | 30.47 | 34.58 | 49.42 | 61.28 | 87.09 | 720/720 |

Values are mean milliseconds for known continuations. The stock
relaxed lane reduces the five-row time by 31%. It also changes
the two-row cost. Its perfect-draft ceiling on the 12 fresh traces
is 83.13 tok/s. With the actual trained candidates and a perfect
selector, the best run reaches 54.68. The calibrated policy with
those costs peaks at 43.06, below the selective pair baseline
estimate of 44.01. A separate sensitivity uses the real selective
pair costs and real relaxed wide costs without mixing arithmetic in
a live cache. It reaches 43.89 with the seed-42 model and router.

The two seed-42 checkpoint files reproduce byte for byte with
the deterministic training projection. Synthetic controls cover
EOS, request indexing, routing, and the final verification slot.
Claude Opus 5.5, Antigravity, and Qwen 4 Max reviewed the work.
Grok Build returned HTTP 402.

[Training, width measurements, and replay](block-continuation-runs.json).

## Reproduce

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/train_block_continuation.py" "$long_checkpoint" "$output" \
  --training "$long_scope" "$long_scope/prompts.jsonl" \
  --code "$code_teacher" "$code_prompts" \
  --fresh-code "$fresh_teacher" "$fresh_prompts" \
  --chat "$chat_teacher" "$chat_prompts" --seed 42
```

Use the first three fresh HumanEval prompts for the native width probe.
Set `AX_DRAFT_ORACLE_PROFILE=selective` with
`AX_MLX_QWEN_LINEAR_MTP_EXACT=1` for the current verifier. Use
`AX_DRAFT_ORACLE_PROFILE=stock` and set exact arithmetic to `1` or
`0` for the two stock lanes. Enable
`AX_MLX_MTP_VERIFY_QMM_MXFP4=1` for the relaxed verifier kernel.
[Matched-prefix probe setup](ORACLE-VERIFIER-WIDTH.md#reproduce).

Extract the measured costs from the receipt to reproduce the
native-cost replay.

```sh
jq '.native_width_profiles.cases | map_values(.metrics)' \
  "$bench/block-continuation-runs.json" > "$costs"
```

Pass `--width-profile "$costs"` to the trainer.
