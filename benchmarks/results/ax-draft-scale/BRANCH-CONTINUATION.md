# Complementary AX Draft branches on MLX

The recurrent continuation follows the request-local n-gram when it
has one, or the frozen neural scorer's best token otherwise. Four other
paths test whether different proposals cover its misses. The refined
head follows the same first token. Two recurrent paths use the best and
second-best neural first tokens. A final recurrent path follows the
primary first token and the second-best recurrent token at position two.
All continuations come from the saved heads in the
[parallel continuation experiment](PARALLEL-CONTINUATION.md).

The replay uses pre-anchor target features, the committed anchor and
earlier tokens, and each head's own proposed parents. The n-gram root
keeps its actual token ID even when it uses the learned unknown-token
embedding. No head retrains on the replay inputs. The two code sets stop
at the first EOS or the 128-token cap. The chat set uses the fixed cap.

| Later HumanEval strategy | Correct first tokens / 1,196 | Complete four-token prefixes / 1,160 | Free proposer and perfect path selection, tok/s |
| --- | ---: | ---: | ---: |
| Recurrent chain | 632 | 92 | 53.07 |
| Recurrent and refined | 632 | 103 | 53.60 |
| Alternate neural roots | 748 | 106 | 54.25 |
| Alternate second token | 632 | 98 | 53.59 |
| All five paths | 748 | 123 | 54.91 |

The rates in the table grant a selector advance knowledge of which path
and width will match, charge no proposal work, and price the one selected
path using the measured linear verifier costs. The earlier HumanEval set
reaches 56.33 tok/s under the same assumptions. The measured serving
references for the two sets are 66.98 and 60.84 tok/s with DFlash2, and
43.87 and 43.04 tok/s with AX Draft. The later result would still need
about 9.8% lower linear verification costs under perfect path and width
selection to reach 60.84 tok/s with this candidate pool.

The fixed-budget replay verifies a trie with at most two, three, or four
draft nodes. A shared prefix uses one node. If the alternatives share a
root and only two draft nodes fit, the replay keeps the two-token primary
path. The longest matching path advances the teacher prefix and the
verifier supplies one more token. The replay uses single-row GPU proposer
medians, measured with resident weights and a position without an n-gram.

The native fixed-prefix probe verifies a chain plus an alternate root on
the first three later HumanEval prompts. It covers three through five
total rows, rejection at each possible primary depth, and both row orders.
It includes tree layout and cache commit in the timer. All 432 timed cases
matched the singleton path and the next token after cache commit. Across
rejection depths, mean tree time was 50.35, 55.21, and 61.61 ms. The prior
linear profile for the same row counts and accepted lengths takes 47.67,
51.90, and 61.17 ms. Reusing these fork timings by row count and accepted
depth, the best fixed schedule that actually branches estimates 34.80
tok/s. The corresponding linear schedule estimates 36.18 tok/s. The probe
measures a particular fork geometry and one post-commit token. It does
not cover every replay shape or a full rolling serving run.

The GPU repeat reproduced the candidate hit counts, route counts, and
perfect-selection estimates. Claude Opus 5.5 xhigh and Antigravity
reviewed the replay and native probe. AX Code Qwen 4 Max returned HTTP
403, and Grok Build returned HTTP 402.

[Raw replay and timing receipts](branch-continuation-runs.json).

## Reproduce

Use the earlier and later teacher sets and saved weights from the
[parallel continuation experiment](PARALLEL-CONTINUATION.md). The costs
JSON maps cohort names to the same per-outcome linear verifier profile
used there. The `earlier` and `later` entries use the respective stock
relaxed profiles. The `chat` entry uses the `layer.chat` profile from
`scheduled-verifier-width-runs.json`.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/replay_branch_continuation.py" "$first_checkpoint" \
  "$recurrent42/all.safetensors" "$refined43/all.safetensors" "$costs" \
  --cohort earlier "$earlier_teacher" "$earlier_prompts" \
  --cohort later "$later_teacher" "$later_prompts" \
  --cohort chat "$chat_teacher" "$chat_prompts" \
  --fork-timing later "$native_output"
```

Select the first three later prompts for the fixed-prefix tree probe.

```sh
export AX_DRAFT_TEST_TARGET="$pack" AX_DRAFT_ORACLE_PROMPTS="$first_three_later"
export AX_DRAFT_ORACLE_OUTPUT="$native_output"
export AX_MLX_INVARIANT_MXFP4_QMV_FAST=1 AX_MLX_PIPELINE_GRANULARITY=layer
export AX_MLX_QWEN_LINEAR_MTP_EXACT=0 AX_MLX_MTP_VERIFY_QMM_MXFP4=1
cargo test --release -p ax-engine-mlx --lib branch_verifier_at_fixed_prefixes -- --ignored
```
