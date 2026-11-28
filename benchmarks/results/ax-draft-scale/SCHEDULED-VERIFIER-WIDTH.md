# AX Draft verifier width with per-layer GPU scheduling

The [native scheduling experiment](VERIFIER-SCHEDULING.md) found
a 2.39% code throughput increase for the two-row AX Draft route
under per-layer asynchronous GPU submission. This follow-up measures
whether the same scheduling policy changes the economics of wider
causal verification.

Use the same release diagnostic executable for all lanes, on an
Apple M2 Ultra with MLX 0.32.4, Qwen 3.8 27B AXQ MXFP4 and the
[rival-only checkpoint](RIVAL-RANKER.md). Start fresh processes in
the order off, every layer, off. Each process evaluates 16 canonical
singleton prefixes per prompt after one warmup prefix. The prompts
are `tap-test-code-heap`, `hybrid-code-cursor`, `chat-budget` and
`chat-reading-zh`.

For each prefix, test the singleton and every width from two to
five rows. Each width runs a known continuation and a control with
one altered proposal at every possible draft position. The timer
covers the target forward, readback, cache commit or rollback, and
margin recheck. Proposal generation and the caller's cache clone
are outside the timer. The test rotates the order of verifier cases.
Emitted token IDs and actual accepted and committed counts are
recorded along with timing.

The [suffix replay](SUFFIX-DRAFT-REPLAY.md) now accepts these
measured cost tables, evaluates three-draft suffixes when four-row
costs are present, and uses directly observed intermediate rejection
costs. The [neural second-token replay](CONDITIONAL-SECOND-TOKEN.md)
can also consume the new cost tables. The traces use canonical target
states. The replay charges the measured mean of each outcome and
advances by the teacher match length. Its estimate can overstate
progress when a margin recheck emits fewer tokens than the match
would otherwise commit. Both replays omit accumulated cache drift.

## Measured costs

These are mean milliseconds for a canonical continuation, including
any margin recheck. Each cell pools 32 prefixes.

| Cohort and submission | 1 row | 2 rows | 3 rows | 4 rows | 5 rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code, off | 30.25 | 36.88 | 53.12 | 64.88 | 90.89 |
| Code, every layer | 30.30 | 35.43 | 51.20 | 63.09 | 88.50 |
| Code, off repeat | 30.50 | 37.01 | 53.23 | 64.56 | 90.68 |
| Chat, off | 30.47 | 38.96 | 53.93 | 65.67 | 94.76 |
| Chat, every layer | 30.44 | 37.50 | 52.21 | 64.07 | 92.48 |
| Chat, off repeat | 30.56 | 39.02 | 54.57 | 66.08 | 94.81 |

Each of the 2,880 trials emits the corresponding canonical
singleton prefix. All three lanes reproduce token IDs, accepted
counts and fallback outcomes at every prefix. With per-layer submission,
adding the third row costs 15.76 ms on code and 14.70 ms on chat.
For the four-row code verifier, rejection at the first, second, and
third draft costs 61.15, 63.67, and 64.66 ms, respectively.

## Routing replay

These rates use every-layer costs. The one-draft hybrid uses the
rival-only checkpoint and the existing n-gram priority. The wider
fixed-policy column takes the best measured suffix policy for each
cohort, so it is an optimistic readout for deployment of a single
policy. The hindsight route chooses from proposals already available
on the teacher prefix and pays no proposal overhead. The perfect
ranker supplies an accurate single draft whenever the next token is
in the checkpoint shortlist and also pays no proposal overhead.

| Cohort | One-draft hybrid | Best wider fixed policy | Hindsight with available proposals | Perfect one-token ranker |
| --- | ---: | ---: | ---: | ---: |
| Development code | 38.67 | 38.67 | 42.56 | 50.34 |
| Additional code | 39.32 | 39.25 | 42.96 | 52.22 |
| Chat | 34.91 | 34.96 | 37.94 | 44.34 |

The best wider setting loses 0.002 estimated tok/s on development
code and 0.069 on additional code. The chat increase is 0.040.
The separate learned second-token replay, which omits n-grams
and proposal time, estimates 38.30 code tok/s and 35.12 chat tok/s
with pairs alone. The best three-row results across existing adapters
and proposed thresholds are 38.16 and 35.05, respectively.

Future-aware routing among the tested proposals still falls short
of the historical 45.90 code tok/s DFlash2 benchmark under these
assumptions. The perfect one-token case shows a larger ceiling if
the ranker can identify far more of the tokens it can already emit.
These are conditional estimates on reused traces and a matched-prefix
timing boundary. The earlier DFlash2 result uses a native serving timer.
The evidence supports keeping the two-row native policy.

The three Metal width sweeps and the real-pack partial-commit
regression passed. The legacy suffix command reproduces its saved
receipt. Synthetic controls verify measured intermediate costs, legacy
interpolation and causal three-draft suffixes. Claude Code Opus 5.5
xhigh and Antigravity reviewed the test and its limits. Grok Build
returned HTTP 402. Qwen 4 Max reviewed the measured results after
the initial design review returned HTTP 403.

[Measured trials and replay receipts](scheduled-verifier-width-runs.json).

## Reproduce

Use the four listed tokenized prompts and the pinned target and
rival-only checkpoint. Launch the [width diagnostic](ORACLE-VERIFIER-WIDTH.md#reproduce) three times with distinct output
paths and `AX_MLX_PIPELINE_GRANULARITY` set to `off`, `layer`,
then `off`. Group measurements by cohort, width, and rejected
position. Use the arithmetic mean of elapsed milliseconds as the
`mean_ms` entry for each outcome.

```sh
bench=benchmarks/results/ax-draft-scale
costs="$bench/scheduled-verifier-width-runs.json"
python "$bench/replay_suffix_draft.py" "$rival" "$code_teacher" "$chat_teacher" \
  --costs "$costs" --cost-arm layer
python "$bench/evaluate_second_token.py" "$code_teacher" "$pair" "$conditional" \
  --measured-cohort code --costs "$costs" --cost-arm layer
```
