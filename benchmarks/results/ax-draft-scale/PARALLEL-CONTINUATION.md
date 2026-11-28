# AX Draft parallel continuation on MLX

The parallel heads keep the existing frozen AX Draft first proposal and
predict up to three further tokens. They attend to the current and three
previous committed target states. Feature windows are causal and reset by
request. The positioned head adds an input-dependent query and vocabulary
bias for each output position. The refined head predicts the second token
first and uses that token to update the third and fourth positions in
parallel. Its training consumes the teacher's second token. Replay consumes
its own prediction, so a wrong second token ends the accepted prefix.

Each variant trains for 1,800 GPU updates on the same 1,006-request teacher
scope. Parallel variants use seeds 42 and 43. The recurrent comparator uses
seed 42 and sees only the current target state. Both weighting modes from
the original block experiment are included. The variants compare complete
architectures that differ in history, parameterization, and readout schedule.
The eight development requests calibrate the width router. The 12 earlier
and 12 later HumanEval requests stop at EOS or the 128-token cap. The six
chat requests use the fixed cap. Training, development, and evaluation
inputs pass the existing ID and tokenized-prompt overlap check.

## Later HumanEval results

| Architecture | Complete four-token prefixes out of 1,160 | Calibrated replay tok/s | Free proposer and perfect width selection tok/s |
| --- | ---: | ---: | ---: |
| Recurrent | 92 | 41.03 | 53.07 |
| Parallel with shared position projection | 0 | 40.81 | 48.66 |
| Parallel with position-specific queries | 61 | 40.83 | 52.17 |
| Parallel with second-token refinement | 81 | 40.90 | 52.63 |

Each column reports the best observed arm within an architecture. The
conditional replay uses the stock relaxed verifier costs measured on this
cohort, with actual proposer latency charged to calibrated routing. The
selection ceiling uses the same verifier costs and accepts a width only
when its full proposed prefix is correct. It grants free proposals and
uses teacher knowledge to choose the route. The recurrent and refined
four-token proposers each take about 0.67 ms in isolation on M2 Ultra.

The [native suffix route](SUFFIX-INDEX-SERVING.md) reached 43.04 tok/s on this
cohort. DFlash2 reached 60.84 tok/s. Both matched 12/12 direct outputs in
that comparison. These new proposer variants run in offline replay. The
best refined head approaches recurrent acceptance on the earlier cohort
but loses more complete blocks on the later cohort. Its second stage adds
back the head time saved by a single parallel readout.

The later timing profile uses 48 canonical prefixes from the first three
later requests. The exact selective and stock relaxed lanes each match
720/720 singleton checks, including forced draft rejections. The relaxed
lane uses 30.16, 36.07, 46.68, 51.45, and 60.22 ms for one through five rows
with known continuations. This is fixed-prefix verifier parity. Online
rolling-cache parity would require serving tests.

Saved-weight replay reproduces every acceptance count from training runs.
Synthetic controls check request boundaries, future rows, width slicing,
and refined inference when its second token matches the teacher. Claude
Opus 5.5 xhigh, Antigravity, and AX Code Qwen 4 Max reviewed the implementation.
Grok Build returned HTTP 402.

[Acceptance, replay and verifier receipts](parallel-continuation-runs.json).

## Reproduce

Use the [block training setup](BLOCK-CONTINUATION.md) and pass
`--architecture parallel`, `positioned`, or `refined`. The existing
recurrent architecture is the default. Add `--later-code RECORDING PROMPTS`
using the later trace from the [early-exit benchmark](EARLY-EXIT.md), which
stores the final normalized block after the intermediate taps. For timing,
run the fixed-prefix probe from the block experiment on the first three
later HumanEval requests. Pass `--later-width-profile JSON` with the same
per-outcome mean timings schema as `--width-profile`, using keys `selective`
and `stock-relaxed`. Pass `--replay-weights DIRECTORY` to test a saved set
of `all.safetensors` and `reachable.safetensors` weights without retraining.
