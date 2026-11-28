# AX Draft local MLX experiment

AX Draft is an independent model trained from scratch. This experiment uses
the native MLX Qwen 3.8 27B AXQ MXFP4 target on M2 Ultra 192 GB, Rust 1.99.1,
and MLX 0.32.4. The four held-out prompts and 64-token decode cap match the
original pilot. These local runs do not qualify a serving default.

## Implementation and decision gates

1. Compare direct greedy against a causal pair (one anchor and one draft)
   and the four-row tree. Require exact output token IDs before comparing
   speed. Use the shadow audit to separate prior cache-state differences
   from the current verifier forward.
2. Run an unprofiled speed comparison. Use separate profiling runs for
   proposal, target forward, and accepted-prefix commit, because profiling
   adds a synchronization point.
3. Compare the 294-token, 1,024-token, and larger train-derived shortlists
   on the same held-out recordings, plus the full-vocabulary reachability
   bound. Test inference-aware top-eight reranking as an auxiliary loss
   against the original training objective. Require a measured gain
   before changing the experimental model's default training recipe.
4. On B200, compare AX Draft and DFlash2 against the matching target-only
   greedy batch. First use eager decode without overlap, then enable
   decode graphs, and finally enable overlap. Run throughput separately
   after the parity checks pass.

## Training and offline evaluation

The target recorded 96 output tokens each on 70 prompts. Four were
held out, leaving 66 training prompts and 6,270 possible next-token
windows. The four 200-step runs used seed 0, 128 hidden units and a
rank-16 transition. Candidate alignment adds a small reranking loss
after the first 50 steps. A missing shortlist label masks that position
and the rest of its window.

| Requested shortlist | Actual size | First-token coverage | Best-case, one draft | Best-case, three drafts | Best-case, seven drafts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 294 | 294 | 48.2% | 1.45 | 1.79 | 1.89 |
| 1,024 | 1,024 | 57.9% | 1.57 | 2.08 | 2.30 |
| 4,096 | 1,691 | 60.5% | 1.58 | 2.13 | 2.42 |
| Full vocabulary | 248,320 | 100% | 1.98 | 3.96 | 7.92 |

The best-case columns are decode tokens per round on fixed canonical
traces. The full-vocabulary row is a coverage bound. It has no trained
checkpoint or timing result.

| Checkpoint | Parameters | First-token top-1 | First-token top-8 | Recorded chain, seven drafts |
| --- | ---: | ---: | ---: | ---: |
| 294 + alignment | 757,862 | 12.6% | 29.5% | 1.118 |
| 1,024 + alignment | 968,832 | 12.6% | 28.7% | 1.131 |
| 1,691 + alignment | 1,161,595 | 9.2% | 26.1% | 1.095 |
| 1,024 original objective | 968,832 | 12.6% | 27.9% | 1.138 |

The chain uses the target's recorded state at the start of each round.
It measures proposal survival and cannot reproduce online target state
or MLX best-first tree behavior. The 1,024-class control is the better
chain candidate in this run. The checkpoint format remains compatible
with the MLX and SGLang proposal loaders. On CPU the SGLang proposal
worker returned the same 490 token IDs as the trainer-side chain scorer
for each of the four checkpoints, using recorded features from all 70
requests.

## Local decode results

| Route | Decode tok/s | Decode tokens per round | Exact match |
| --- | ---: | ---: | ---: |
| Direct greedy | 31.43 | 1.000 | Reference |
| Causal pair, 1,024 original objective | 25.80 | 1.151 | 3/4 |
| Causal pair, 1,024 + alignment | 27.85 | 1.135 | 3/4 |
| Direct greedy, exact profile | 31.85 | 1.000 | Separate reference |
| Causal pair, 1,024 original objective, exact profile | 27.23 | 1.145 | 3/4 |

These are single local runs. In the separately profiled alignment arm,
one speculative round averaged 0.52 ms proposal, 36.62 ms verification
and 2.98 ms acceptance and commit. At that effective cost, the direct
reference would require about 1.26 decode tokens per speculative round.
The two causal routes diverged from
direct at output token 50 on `code-cache` (one-based). In the earlier
two-row tree audit and the causal pair audit, a singleton forward from the previously committed
speculative cache produced the same divergent token, with tied top
logits. The direct replay of the same prefix had a top-two margin of
0.015625. This locates an observable difference before the current
verifier's forward without identifying which cache update caused it.
The exact arithmetic profile also diverged at token 50, with the two
token IDs reversed between the direct and speculative routes.
These routes remain diagnostic. No new run was performed on B200.

## Confidence-gated two-row follow-up

The two-row probe now accepts an optional minimum logit margin. Below
the threshold it runs one native greedy target step. The threshold of
1.0 was selected using the four held-out prompt families, so the
following runs are exploratory.

| Pair | Direct greedy tok/s | Margin-gated tok/s | Exact |
| --- | ---: | ---: | ---: |
| 1 | 33.08 | 33.19 | 4/4 |
| 2 | 32.79 | 33.30 | 4/4 |
| 3 | 32.72 | 33.11 | 4/4 |

The gated route speculated 49 times and accepted 18 draft tokens in
each pass. The ungated two-row repeat measured 30.33 tok/s and matched
3/4. A gate threshold that suppressed all draft rounds matched 4/4 at
32.12 tok/s, which includes scoring and dispatch overhead. The few
percent spread in these runs is small relative to the sample size.
On a separate 12-prompt cohort (four prompts each for code, math and
prose, 96 output tokens per request), the same gate ran at 32.90 tok/s
against direct greedy at 33.40 tok/s and matched 10/12 outputs. The gate
accepted 73 of 220 proposals across the cohort. The larger run does not
support a speedup or an exact-output serving default.
[Raw follow-up runs](confidence-gate.json) ·
[Independent prompts](confidence-gate-fresh-prompts.jsonl) ·
[Independent results](confidence-gate-fresh.json)

The layer audit compares logical K/V and recurrent state at the same
prefix length, before the divergent anchor. For both fresh failures
it found differences in all 16 full-attention K/V layers and all 48
recurrent GDN states. A singleton step from the speculative cache
reproduced the divergent token in both cases. The direct top-two logit
margin was 0.015625, while the speculative cache produced a tie. This
records the state at the first output divergence. The layer that
introduced the first state difference remains open.
[Raw layer audit](confidence-gate-cache-audit.json)

## Reproduce

```sh
cargo +1.99.1 build --release -p ax-engine-mlx --bin ax_draft_teacher
probe=target/release/ax_draft_teacher
"$probe" "$pack" "$local_artifacts/expanded-prompts.jsonl" "$teacher" 96
python scripts/train_ax_draft.py "$teacher" sweep.json --coverage-only \
  --holdout code-cache math-cistern prose-operations code-checksum
python scripts/train_ax_draft.py "$teacher" draft --depth 7 --steps 200 --vocab 1024 \
  --holdout code-cache math-cistern prose-operations code-checksum
"$probe" "$pack" "$local_artifacts/holdout.jsonl" direct.jsonl 64 --direct
"$probe" "$pack" "$local_artifacts/holdout.jsonl" pair.jsonl 64 draft 2
"$probe" "$pack" "$local_artifacts/holdout.jsonl" pair-profile.jsonl 64 draft 2 --profile
"$probe" "$pack" "$local_artifacts/holdout.jsonl" pair-audit.jsonl 64 draft 2 --audit
"$probe" "$pack" "$local_artifacts/holdout.jsonl" gated.jsonl 64 draft 2 --min-margin 1.0
python scripts/evaluate_ax_draft.py direct.jsonl pair.jsonl pair-profile.jsonl
```

Add `--align-candidates` for the auxiliary-loss arm. Audit output carries
the first divergent token and the result from decoding one row on the
speculative cache. Audit runs include shadow decoding.
Set `AX_MLX_QWEN_LINEAR_MTP_EXACT=1` for both routes to reproduce the
separate exact-profile comparison.
