# AX Draft contiguous request-local suffix replay

This experiment scores a contiguous historical continuation as one
draft block. A suffix match may come from the prompt or previously
committed output of the same request. For suffix lengths 12, 8, 6, 4,
and 2, the lookup considers only occurrences whose complete
continuation is already in the prefix. It picks the most frequent
block at that width and context length, breaking ties by recency.
The forward policy tries longer draft widths first and then longer
contexts. It uses the existing one-draft n-gram or learned proposer
when no suffix block passes the support and vote-fraction gates.

The replay uses 14 code and six chat greedy teacher traces, split
into eight development code and six additional code prompts. It
charges the measured two-, three-, and five-row verifier costs
from the [matched-prefix benchmark](ORACLE-VERIFIER-WIDTH.md).
The timing distinguishes full acceptance, first rejection and late
rejection. For five rows, intermediate rejected prefixes interpolate
between the first and last rejection costs. The estimated rates omit
suffix lookup overhead and cache drift. The n-gram fallback uses the
existing Python approximation, and the neural fallback uses the
5e-5 checkpoint with a 1.0 margin and an estimated 0.9 ms proposal
cost. The reprised cohorts have been used by previous experiments.

## Results

| Cohort | One-draft hybrid | Two-draft suffix policy | Four-draft unrestricted suffix policy | Future-aware routing with available drafts | Perfect one-token shortlist ranker |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development code | 36.91 | 36.87 | 31.58 | 40.84 | 47.92 |
| Additional code | 37.51 | 37.49 | 32.87 | 41.55 | 49.52 |
| Chat | 33.52 | 33.57 | 31.10 | 37.00 | 42.74 |

Rates are estimated tokens per second. The two-draft setting uses
at least two votes and a vote fraction of 1.0, selected among suffix
policies on development code. The unrestricted policy requires one
vote and can choose two or four drafts. It increases code acceptance
and loses throughput under the measured five-row cost.

The future-aware route is a dynamic-programming estimate that knows
which available proposals match, may shorten a candidate, and pays
zero proposal overhead. It selects no four-draft rounds. The perfect
ranker separately assumes any correct next token in the checkpoint's
existing shortlist can be supplied as a one-token draft. It has
the same access to n-gram candidates and zero proposal overhead.
These bounds apply to the observed traces and assigned latencies.
They favor learning a more accurate ranker over routing the existing
proposals more cleverly. The perfect-ranker rates are not measured
serving throughput. The [same-server DFlash2 benchmark](PAIR-SYNC-SERVING.md)
measured 45.90 code and 36.99 chat tok/s, using a different timing
boundary from the replay.

Two replay invocations produced identical JSON. Synthetic controls
covered invisibility of future tokens, a suffix overlapping its own
match, output budget, recency tie-breaking, and the oracle's ability
to retain a cheaper route. Claude Code Opus 5.5 xhigh and Antigravity
reviewed trace causality and the estimate's limits. Grok Build
returned HTTP 402 and AX Code Qwen 4 Max returned HTTP 403.

[All policy and oracle results](suffix-draft-replay.json).

## Reproduce

Use the [fine-tuned checkpoint](PAIR-RANKER-FINETUNE.md) and canonical
teacher recordings for the same ordered prompts and output budgets.

```sh
python benchmarks/results/ax-draft-scale/replay_suffix_draft.py \
  "$draft" "$code_teacher" "$chat_teacher"
```
