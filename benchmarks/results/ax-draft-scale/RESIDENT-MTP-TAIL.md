# Resident MTP tail for AX Draft

The MLX resident 0.8B model produces the first two proposals with its
backbone. Its own one-layer MTP head produces the third. The 27B target
verifies the same three-proposal block as the resident baseline. The
MTP option requires fixed width three and a full-vocabulary readout.
The benchmark uses the optional affine 6-bit readout for both resident
lanes.

Each request keeps backbone and MTP caches. At backbone position `t`,
the MTP cache contains transitions through `t-1`. The MTP tail stages
the next transition with the second proposed token. The verifier's
accepted prefix selects a joint snapshot. Accepted tokens beyond the
snapshot enter the next backbone call alongside the verifier's anchor.
That call also restores MTP transitions using backbone hidden states.
The MTP cache uses the configured prefill history cap and absolute
RoPE offset.

## Canonical replay on M2 Ultra

The Python MLX screen replays teacher prefixes with the resident pack's
raw MTP sidecar and the affine 6-bit readout. A complete prefix requires
three matching predictions. Simulated rounds start with the target's
first generated token and account for the verifier bonus, the output
cap and terminal tokens. The replay uses canonical context and omits
rolling cache arithmetic, proposal time and verifier cost.

| Proposals | Earlier complete prefixes | Earlier rounds | Later complete prefixes | Later rounds |
| --- | ---: | ---: | ---: | ---: |
| Three backbone | 826 | 413 | 712 | 403 |
| Two backbone, then MTP | 786 | 417 | 669 | 403 |
| One backbone, then two MTP | 702 | 440 | 576 | 421 |
| Two backbone, then MTP with a 16-row window | 627 | 434 | 601 | 407 |

The earlier cohort has 1,298 candidate positions and the later cohort
has 1,208. A stateless one-row MTP projection and argmax take about
0.75–0.76 ms. That isolated measurement excludes MTP history and
the backbone catch-up required in serving.

## Native serving on M2 Ultra

Every timing lane uses the same Rust release executable and MLX 0.32.4.
Each lane starts a fresh server and warms up before measurement. The
rate counts post-anchor tokens and decode time. Each code task stops
at EOS or 128 output tokens.

| HumanEval lane | Earlier tok/s | Later tok/s | Earlier / later exact vs direct | Earlier / later rounds |
| --- | ---: | ---: | ---: | ---: |
| Direct | 35.50 | 35.56 | Reference | — |
| Three backbone | 49.68 | 47.92 | 12/12, 12/12 | 423, 409 |
| Two backbone, then MTP | 51.69 | 49.50 | 12/12, 12/12 | 423, 411 |
| Three backbone, repeat | — | 47.87 | —, 12/12 | —, 409 |
| Two backbone, then MTP, repeat | — | 49.47 | —, 12/12 | —, 411 |
| DFlash2 | — | 61.48 | —, 12/12 | —, 223 |

The hybrid is 4.0% faster on the earlier cohort and 3.3% faster on the
later cohort. The later native round count increases by two. The gain
comes from shorter rounds. DFlash2 completes the same later streams
with 188 fewer rounds and leads by 11.98 tok/s in the first hybrid run.
At the hybrid's measured 59.0 ms per round, matching DFlash2 on those
1,201 output tokens would require roughly 331 rounds. At the current
411 rounds, it would require 47.5 ms per round.

On the six fixed-length chat requests, the hybrid reaches 29.27 tok/s
and matches 4/6 direct streams. Direct reaches 35.96 tok/s. The first
differences are at tokens 115 on `chat-shift` and 23 on `chat-reading-zh`.
The existing AX Draft chat specialist reaches 35.66 tok/s and matches
6/6 direct streams. The hybrid remains an explicit experiment.

The release tests pass the 0–3 accepted-token rollback cases and native
MLX catch-up after single-token and capped multi-chunk prefill. The
invalid-width and missing-resident argument checks also pass.
Claude Opus 5.5 xhigh and Antigravity reviewed the accepted-prefix
mapping, prefill history offset and rollback. Grok Build returned HTTP
402 and AX Code Qwen 4 Max returned HTTP 403.
[Per-prompt timings, token hashes and replay receipts](resident-mtp-tail-runs.json).

## Reproduce

Use the packs, checkpoint and serving command from the
[resident serving comparison](RESIDENT-SERVING.md). Pass
`--ax-draft-resident-readout-bits 6` for both resident lanes and add
`--ax-draft-resident-mtp-tail` for the hybrid lane. The direct and
DFlash2 controls use the `direct` and `adaptive` lanes respectively.

Run `python benchmarks/results/ax-draft-scale/probe_resident_mtp_tail.py "$small" "$capture_root"`
for the canonical replay. The capture root contains `fresh-src` and
`later-src`. Each directory has `prompts.jsonl` with tokenized `input_ids`
and `sequences.jsonl` with captured target `tokens`, joined by `id`.
