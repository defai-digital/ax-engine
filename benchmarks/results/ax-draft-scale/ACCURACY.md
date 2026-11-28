# AX Draft accuracy and parity work

The draft ranker and the target verifier have separate acceptance gates.
Training measures survival along a proposal path from fixed teacher
features. Serving requires exact output token IDs against a frozen
target-only reference using the same request grouping and numerical
settings.

## Plan and outcome

1. Add a rank-64 residual conditional on draft position. Compare it
   with the original model and a nearly parameter-matched residual
   whose gate is shared across positions. Keep the exact train and
   holdout split, ordered shortlist, step budget, seed and width.
   Export the experimental v3 checkpoint for the native MLX probe.
2. Extend `--audit` with two counterfactuals at the first output
   divergence. Re-run a singleton from the speculative prefix, and
   re-run the same proposed pair from the direct prefix without the
   verifier margin check. Record whether the original pair rechecked.
3. Replay context-dependent weighting of the existing rank-16 selected
   parent transition and an added expected-prefix-survival training loss
   as separate offline arms. Keep the seven-token free-running scorer.
   A teacher-forced loss alone is insufficient evidence to adopt either.
4. For promotion, use a frozen prompt-hash split of longer code,
   multi-turn chat, and math, exact output IDs through the requested
   limit, and repeated, interleaved throughput comparisons. On B200
   compare within each fixed batch size. The last B200 C8 campaign
   already showed a direct C1 versus C8 numerical difference. A wider
   sequence needs its own throughput gate since verifier cost changes.

Grok Build suggested conditioning later positions on the selected
token. The current path uses that token ID in its rank-16 edge, so the
offline arm adds context to that edge. Antigravity suggested a
prefix-survival objective and the cache swap. Claude Code Opus 5.5
xhigh reviewed the implementation, including shared depth slicing
and disabling the margin fallback during the counterfactual. The
configured AX Code Qwen 4 Max endpoint denied access with HTTP 403.

## Recorded results

Cohorts retain 28 held-out prompts per teacher and 2,660 decode tokens.
Values are seven-draft tokens per round. The B200 rows use the saved
NVFP4 features and CPU training. The last two arms add one change
each to the depth-gated adapter. Model selection remains experimental.

| Training and model | Seed 0 | Seed 1 |
| --- | ---: | ---: |
| NVFP4, no adapter | 1.4015 | 1.3869 |
| NVFP4, position-shared adapter | 1.4015 | 1.3811 |
| NVFP4, position-gated adapter | 1.4179 | 1.4378 |
| NVFP4, gated adapter and context-dependent parent transition | 1.4316 | 1.4332 |
| NVFP4, gated adapter and expected prefix-survival loss | 1.4371 | 1.4355 |
| MLX, no adapter | 1.2825 | 1.2691 |
| MLX, position-gated adapter | 1.3001 | 1.3039 |

The position-gated adapter improves both matched seeds and adds 33,216
parameters. The position-shared control adds 32,832 parameters. The
context-dependent transition arm multiplies the chosen parent's
transition embedding by `1 + tanh(W * shared)`. The survival arm
subtracts 0.3 times the expected accepted prefix length from the
existing loss. It uses cumulative gold-token log probabilities and
masks missing shortlist labels. Both added arms have mixed seed
results versus the gated-only model. [Offline runs](accuracy-offline.json)

## Native MLX diagnostic decode

The v3 format is loaded by `ax_draft_teacher` on MLX. Its native CUDA
route has not been qualified. The two 256-token adapter runs use the
previous eight coding prompts, two verify rows, the request-local
n-gram route, the proposal margin of 1.0 and the target gap of 0.125.
The earlier direct and MLX fixed-shortlist rows are reused as
references. The adapter probes are single passes measured separately.

| Checkpoint | Decode tok/s | Accepted drafts | Exact output |
| --- | ---: | ---: | ---: |
| Direct reference | 33.16 | 0 | Reference |
| Expanded MLX without adapter | 34.69 | 411 | 8/8 |
| MLX with adapter | 34.84 | 430 | 6/8 |
| NVFP4 with adapter, run on MLX | 35.66 | 471 | 7/8 |

Neither adapter passes the eight-prompt parity gate. The v3 path stays
limited to the explicit native probe. [Raw adapter runs](accuracy-online.json)

## Counterfactual replays

At the chat mismatch (token 83) and the transferred code mismatch
(token 95), the singleton from the speculative cache picks the same
different token as serving. The raw pair on the direct cache picks
the canonical direct token. The original margin recheck fired in both
cases. Raising its threshold cannot guarantee canonical IDs because
the fallback starts from the speculative cache.

For the handbook prompt at token 92, both the raw pair on the direct
cache and the singleton on the speculative prefix give the expected
token. The mismatch requires the combination of the speculative
state and pair verifier in this replay.
[Audit snapshots](accuracy-audits.jsonl)

To reproduce the model, train the matching expanded recording with
`--depth-adapter --width 256 --depth 7 --steps 2500 --depth-decay 0.35`
and the fixed shortlist and holdout arguments from the
[scale study](README.md). Add `--audit` to a two-row probe to enable
the counterfactual replays.
