# AX Draft suffix consensus routing

The experimental suffix index can carry `"policy":"consensus"`. For a
candidate that agrees with the request-local n-gram, the mode requires a
unique winner with at least half the continuation votes. When the n-gram
disagrees or has no prediction, a suffix of at least five context tokens
can propose independently if at least two complete observations support
the same continuation unanimously. Candidate widths remain two through
four and the order remains longest candidate, then longest context. Both
policies use the same target verifier and terminal truncation. Existing
artifacts select the original three-quarters agreement rule.

The teacher replay varies context length, vote support, vote fraction,
whether the n-gram must agree, and maximum width. The 12 earlier HumanEval
requests select the rule. The later 12 HumanEval requests, 14 legacy code
requests, and six chat requests do not contribute to selection. Frozen
counts come from the same 1,006-request training scope as the original
suffix route. The replay also tests two- and three-token contexts using an
expanded analysis index. The selected rule keeps the four-token minimum.

| Replay cohort | Pair tok/s | Original suffix tok/s | Consensus tok/s | Perfect path selection tok/s |
| --- | ---: | ---: | ---: | ---: |
| Earlier HumanEval | 44.01 | 46.56 | 47.07 | 58.60 |
| Later HumanEval | 42.26 | 43.24 | 43.74 | 53.68 |
| Legacy code | 39.11 | 38.99 | 38.96 | 44.23 |
| Chat | 35.39 | 35.06 | 35.10 | 38.90 |

Replay uses canonical greedy prefixes and measured verifier costs. It
omits CPU suffix lookup and accumulated cache differences. The perfect
selector additionally grants free proposals and advance knowledge of valid
paths. The 6-chat replay uses the long-code checkpoint. Native chat uses
the chat specialist. Repeating the GPU replay reproduces the JSON bytes.

[Original suffix routing](SUFFIX-INDEX-SERVING.md).

## Native serving

The release server runs on Apple M2 Ultra with MLX 0.32.4. Each lane starts
a new server and runs one untimed warmup. The two suffix artifacts contain
the same rows and counts. The consensus artifact adds a policy field.
Decode rates use server generation time and exclude the prefill anchor.

| Cohort | Original suffix tok/s | Consensus tok/s | Exact original / consensus |
| --- | ---: | ---: | ---: |
| Later HumanEval first pass | 42.58 | 43.40 | 12/12, 12/12 |
| Later HumanEval reverse order | 43.12 | 43.56 | 12/12, 12/12 |
| Legacy code | 38.74 | 38.74 | 14/14, 14/14 |
| Chat | 35.50 | 35.36 | 6/6, 6/6 |

The later HumanEval consensus runs accept 459 drafts in 754 decode steps.
The original route accepts 436 in 778 steps in both passes. Consensus
improves decode throughput by 1.0–1.9% across the comparisons. The historical
DFlash2 measurement for the same HumanEval prompts is 60.84 tok/s and
12/12. Chat accepts 121 drafts in 641 steps with either artifact.

Five isolated Rust tests cover artifact compatibility, vote ties, bounded
history and consensus without an n-gram. Synthetic replay checks cover
committed history and the terminal slot. Claude Opus 5.5, Antigravity and
Qwen 4 Max reviewed the implementation. Grok Build returned HTTP 402.

[Native token streams, timing, and replay receipts](suffix-consensus-runs.json).

## Reproduce

Use the same training recording and excluded prompt files as the original
suffix router. Add `--consensus` to `build_suffix_index.py` to build the
native consensus artifact. A separate `--min-context 2` run builds the
analysis index for the replay sweep. Pass that index to
`replay_suffix_policy.py CHECKPOINT INDEX COSTS` with one
`--cohort NAME RECORDING PROMPTS` entry per cohort. Use names `dev`,
`later`, `legacy`, and `chat`. The costs JSON maps those names to profile
tables in the format used by `scheduled-verifier-width-runs.json`. Use
selective costs for one and two rows, relaxed costs for wider cases. The
HumanEval cohorts use their respective measured costs. Use the historical
code or chat pair costs and the later wide costs for legacy code or chat.

Supply either native index to `compare_dflash2.py ax-draft` via
`--ax-draft-suffix-table`, holding the server, checkpoint, and input fixed.
Use `--respect-eos` on HumanEval and fixed 128-token runs on legacy code
and chat. Use the long-code checkpoint for HumanEval, rival ranker for
legacy code, and chat specialist for chat.
