# Adaptive width for the resident MLX drafter

The native probe reads the small model's first-token logit margin and
top-token probability, along with the current output position. A model
fits the conditional probability of one through four matching drafts
using those three inputs. At run time it selects the width that minimizes
expected verifier and draft cost minus the value of the expected output
tokens. It clamps the width to leave room for the target's bonus or
correction token. The first drafted token stays in the device cache and
the remaining guesses use the existing lazy proposal path.

Calibration uses the 12 earlier HumanEval requests and earlier measured
verification timing. The two- and four-proposal costs use the earlier
resident probe. Width one uses half of the two-proposal cost and width
three interpolates between two and four. The later 12 HumanEval requests
are held out by both request ID and tokenized prompt. The first-token
features in replay come from canonical prefixes. The native timing
includes the confidence reduction, host decision and cache restoration.

## Held-out HumanEval on M2 Ultra

| Proposal policy | Decode tok/s | Exact vs native direct |
| --- | ---: | ---: |
| Fixed one | 46.15 | 12/12 |
| Fixed three | 47.61 | 12/12 |
| Fixed four | 45.04 | 12/12 |
| Adaptive | 48.14 | 12/12 |

The replay estimates 51.27 tok/s for the adaptive policy and 49.91 for
fixed three. The actual policy gains 1.1% over the fastest fixed
control in the library probe. It chooses one, three or four proposals
in 103, 154 and 152 rounds respectively, with one final singleton. The
historical DFlash2 serving result on the same prompts is 60.84 tok/s.
[Serving comparison](SUFFIX-CONSENSUS.md).

## Chat control investigation

Removing layer submission from the original probe preserves the two
first differences against the serving control. Replacing the hidden-state
prefill with plain `chunked_prefill` also preserves them. With plain
prefill, the fixed one-draft diagnostic reaches 36.27 tok/s and matches
all six library direct outputs. Both routes still match four of the six
historical serving outputs. The first differences are at zero-based
output indices 114 on `chat-shift` and 22 on `chat-reading-zh`. The
exact cause of the discrepancy remains open.

The release build, three GPU test lanes, and a synthetic width accounting
check passed. Repeating calibration reproduced the policy and the replay.
Claude Opus 5.5 xhigh, Antigravity, and AX Code Qwen 4 Max reviewed the
implementation. Grok Build returned HTTP 402.

[Calibration, output and timing receipts](adaptive-resident-width-runs.json).

## Reproduce

Use the models and recordings from the
[resident draft experiment](SMALL-RESIDENT-DRAFT.md). Fit the policy on
the earlier HumanEval prompt file and teacher output, and reserve the
later 12 for evaluation.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/calibrate_resident_width.py" "$small_pack" \
  "$bench/block-continuation-runs.json" "$bench/small-resident-draft-runs.json" \
  "$policy" --dev "$earlier_prompts" "$earlier_teacher" \
  --heldout "$later_prompts" "$later_teacher"
```

Run the native resident probe with `AX_DRAFT_SMALL_LAZY=1`,
`AX_DRAFT_SMALL_WIDTHS=4`, and `AX_DRAFT_SMALL_WIDTH_MODEL` pointing to the
fitted JSON. Run without the width model for fixed-width controls.
Set `AX_DRAFT_SMALL_PLAIN_PREFILL=1` to reproduce the chat diagnostic.
