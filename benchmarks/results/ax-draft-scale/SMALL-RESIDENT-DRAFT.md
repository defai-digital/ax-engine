# Resident small drafter with the MLX AX Draft verifier

The local AX Qwen3.5 0.8B MXFP4 pack proposes tokens for the Qwen 3.8 27B
AXQ MXFP4 target. The probe checks the vocabulary and added-token IDs
before running. It uses the existing selective exact two-row verifier and
the relaxed suffix verifier for wider blocks. The same 0.125 target margin
can force a singleton recheck. All output token IDs come from the target.

The two models hold separate request caches. A partial acceptance restores
the small model's snapshot corresponding to the accepted prefix. A full
acceptance defers consuming the last draft token to the next small-model
forward, which consumes it together with the target's bonus token. At an
EOS boundary the speculative draft stops before the terminal token. The
target decides whether to emit it.

The synchronous proposer evaluates each small-model guess before building
the next step. The lazy proposer keeps its draft tokens in device arrays and
evaluates the block before transferring the candidates to the verifier.
The lazy route can compute unused steps past a guessed terminal, which it
discards. The rolling benchmark times decode after prefill, counts both
prefills separately, and compares complete token streams with direct
native greedy. Each prompt gets its own canonical direct control.

## Later HumanEval on M2 Ultra

| Maximum drafts | Synchronous tok/s | Lazy tok/s | Exact synchronous / lazy | Accepted / rounds |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 46.22 | 46.20 | 12/12, 12/12 | 545 / 663 |
| 2 | 45.11 | 45.64 | 12/12, 12/12 | 717 / 491 |
| 4 | 43.80 | 44.99 | 12/12, 12/12 | 843 / 365 |

The same-library direct controls run at 33.89 and 33.93 tok/s. The earlier
serving experiment on these prompts measured 43.56 tok/s for AX Draft
suffix consensus and 60.84 tok/s for DFlash2. The resident model results
come from the native library benchmark. Its timer includes terminal tokens
when present. Removing only those terminal tokens makes all 12 direct
streams identical to the recorded serving controls.
[Serving comparison and token receipts](SUFFIX-CONSENSUS.md).

At width four, lazy proposal time decreases from 13.79 to 12.55 ms per
round while target verification still takes about 61 ms. At width one,
the target already takes about 35.3 ms per round. At that measured cost,
two emitted tokens per round with free drafting would reach about 56.6
tok/s. This places the measured DFlash2 rate beyond the pair path's budget
at its current verification cost. The small-model prefill adds about 26 ms
per later HumanEval prompt in the probe.

The earlier 12 HumanEval tasks reach 47.14 tok/s with two lazy drafts and
49.34 tok/s with four. Both runs match 12/12 direct streams. The historical
serving result on that cohort is 66.98 tok/s with DFlash2. The earlier
four-draft run accepts 938 tokens in 360 rounds, compared with 843 in 365
rounds on the later cohort. [Earlier serving comparison](LONG-CODE-TEACHER.md).

On the six fixed-length chat tasks, direct runs at 34.07 tok/s. One lazy
draft reaches 36.29 tok/s and two reach 30.47 tok/s. Both match all six
same-library direct streams. The library direct control itself matches
only four of the recorded serving streams. `chat-shift` and
`chat-reading-zh` differ, so this benchmark does not establish 6/6
serving parity. On both HumanEval sets the direct controls match the
recorded serving streams after excluding the final EOS when serving omits it.

## Adaptive width replay

The replay computes small-model predictions on canonical 27B prefixes. A
dynamic program knows each future accepted prefix and selects zero through
four proposals to minimize total time. It pays the measured later-code
single, pair and wide verifier costs by acceptance outcome, and the native
mean lazy proposer time at each width. The three-proposal cost interpolates
between widths two and four. Perfect selection reaches 62.03 tok/s under
these assumptions. With free proposals the estimate is 72.51 tok/s. These
are conditional replay ceilings. They omit any cost of predicting a width
and accumulated verifier arithmetic changes. The tested fixed-width model
still falls short of DFlash2.

Claude Opus 5.5 xhigh and Antigravity reviewed the implementation. Qwen 4 Max
returned HTTP 403 and Grok Build returned HTTP 402. The four native GPU
lanes and the invalid-width error check completed.

[Native token streams, timings and replay receipts](small-resident-draft-runs.json).

## Reproduce

Use the HumanEval and chat fixtures from the previous serving measurements.
Run the native probe in release mode on Apple Silicon with the pinned MLX
wheel. `AX_DRAFT_ORACLE_OUTPUT` must point to a new JSONL file.

```sh
export AX_DRAFT_TEST_TARGET="$target_pack" AX_DRAFT_TEST_SMALL="$small_pack"
export AX_DRAFT_TEST_CHECKPOINT="$long_code_checkpoint"
export AX_DRAFT_ORACLE_PROMPTS="$prompt_file" AX_DRAFT_ORACLE_OUTPUT="$output"
export AX_MLX_INVARIANT_MXFP4_QMV_FAST=1 AX_MLX_PIPELINE_GRANULARITY=layer
export AX_MLX_QWEN_LINEAR_MTP_EXACT=1
export AX_MLX_MTP_VERIFY_QMM_MXFP4=1 AX_DRAFT_EXPERIMENT_SINGLETON_SUBMIT=1
cargo test --release -p ax-engine-mlx --lib small_resident_draft_native_decode -- --ignored
```

Set `AX_DRAFT_SMALL_LAZY=1` to measure the device-driven proposal schedule.
`AX_DRAFT_SMALL_WIDTHS` selects one to four draft tokens with the default
`1,2,4`. Set `AX_DRAFT_SMALL_IGNORE_EOS=1` for fixed-length chat. The default
output cap is 128 tokens.

Run `replay_resident_width.py SMALL_PACK LATER_PROMPTS LATER_TEACHER`
with `parallel-continuation-runs.json` and the native receipt as the final
two arguments to reproduce the adaptive-width estimates.
