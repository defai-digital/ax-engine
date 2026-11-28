# Target-conditioned resident readout

The adapter adjusts the resident 0.8B model's final hidden row before
its existing affine 6-bit vocabulary projection. The 27B verifier
supplies the final hidden row from the token before the current anchor.
The draft sees that state once per round and reuses its projected value
at each proposal depth. The low-rank residual combines it with the small
model's current hidden state. With the MTP tail enabled, the residual
applies to the two backbone proposals and the third proposal uses the
existing MTP head. All emitted tokens still pass through the 27B verifier.

## Training and fixed-prefix replay

The teacher recording has 1,006 requests including 120 HumanEval-derived
code prompts. The code alternates among six programming languages. A
deterministic split by request ID reserves one fifth of each scope, including
24 code requests used to select the checkpoint and scale. Complete tokenized
prompts and request IDs are disjoint across the training recording and
both 12-request evaluation cohorts. The selected rank-32 checkpoint uses
30,557 eligible training positions. Long-code positions have three times
the sampling weight of other eligible positions.

At zero-based proposal depth `d`, training supplies target history from `i - d`
for a small hidden row at `i`. The target recording stores the state before
consuming its anchor. The small recording stores the state after consuming
the same anchor. Both training and inference compute FP32 RMS normalization,
add the residual in FP32 and round to the small activation dtype for the
vocabulary projection. The training loss uses eight candidates from the
frozen readout. Checkpoint selection and evaluation score the full
vocabulary with the affine 6-bit readout. The three held-out-prefix
predictions use the backbone at every depth in this table.

| Model | Dev rounds | Earlier rounds | Later rounds | Earlier 3-token hits | Later 3-token hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original readout | 690 | 413 | 403 | 827 | 712 |
| Selected rank 32 | 632 | 376 | 385 | 960 | 811 |

The simulator chooses a correction or bonus token per round, respects
EOS and the output cap, and uses canonical prefixes. Its counts exclude
the latency of verification and proposal generation. The serving test
measures rolling state and the cost of the adapter.

The training script reproduces the development selection and both
held-out cohorts' hit and round counts. The selected checkpoint's
largest weight difference across trainings is 1.5 × 10⁻⁷. Full-vocabulary
evaluation selects a token outside the original eight on two of the
later cohort's depth-two rows and on zero earlier rows.

## Native MLX serving

All lanes use one release server executable, MLX 0.32.4 and the pinned
27B MXFP4 target on an M2 Ultra GPU. Each lane restarts and warms before
measurement. The code prompts stop at EOS or 128 output tokens. Decode
rates count the tokens and time after the prefill anchor.

| Later HumanEval lane | Decode tok/s | Exact vs direct | Verification rounds |
| --- | ---: | ---: | ---: |
| Direct | 35.54 | Reference | — |
| Resident MTP tail | 49.43 | 12/12 | 411 |
| Resident MTP tail with adapter | 50.92 | 12/12 | 397 |
| Three backbone proposals with adapter | 49.83 | 12/12 | 393 |
| Resident MTP tail, repeat | 49.52 | 12/12 | 411 |
| Resident MTP tail with adapter, repeat | 51.05 | 12/12 | 397 |
| DFlash2 | 61.47 | 12/12 | 223 |

| Earlier HumanEval lane | Decode tok/s | Exact vs direct | Verification rounds |
| --- | ---: | ---: | ---: |
| Direct | 35.45 | Reference | — |
| Resident MTP tail | 51.72 | 12/12 | 423 |
| Resident MTP tail with adapter | 55.27 | 12/12 | 395 |

The paired throughput gains are 6.9% on the earlier cohort and 3.0% and
3.1% on the two later comparisons. The paired request bootstrap gives
95% percentile intervals of 3.5% to 10.5%, −0.9% to 7.1%, and −0.7% to
7.0%, respectively. The later intervals include zero. The all-backbone
adapter reduces verification rounds further on the later cohort, and
the hybrid retains the higher throughput through less proposal work
per round. DFlash2 leads the repeat by 10.42 tok/s and takes 174 fewer
verification rounds.

On the six fixed-length chat prompts, the adapter lane reaches 29.08
tok/s and matches 4/6 direct streams. Direct reaches 35.86 tok/s. The
first differences are token 115 on `chat-shift` and token 23 on
`chat-reading-zh`. The adapter remains an explicit experiment.

The release build and training reproduction pass. A zero residual
reproduces the resident baseline's output tokens and speculation counters
on two code prompts. The native loader rejects malformed layout and
non-finite weights. Claude Opus 5.5 xhigh and Antigravity reviewed causal
alignment and benchmark methodology. Grok Build returned HTTP 402 and
AX Code Qwen 4 Max returned HTTP 403.
[Per-request timings, token hashes and checkpoint receipts](resident-readout-adapter-runs.json).

## Reproduce

Use the pack and small hidden captures from the
[readout precision experiment](RESIDENT-READOUT-PRECISION.md). Include
`train-small` in the capture root alongside `fresh-small` and `later-small`.
Its capture uses the combined 1,006-request long teacher scope.
Each target recording supplies `metadata.json`, `sequences.jsonl` and
`states.f32`. Target captures may include layer taps before the final
hidden state. Supply the corresponding tokenized prompt file for each.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/train_resident_adapter.py" "$small" "$captures" "$output" \
  --train "$train_prompts" "$train_teacher" \
  --fresh "$earlier_prompts" "$earlier_teacher" \
  --later "$later_prompts" "$later_teacher"
```

Read the selected checkpoint name from `training.json` in the output
directory. Add `--ax-draft-resident-adapter PATH` to the
[resident MTP serving command](RESIDENT-MTP-TAIL.md#reproduce).
The [request routing experiment](RESIDENT-PROMPT-GATE.md) selects this adapter or direct decode before prefill.
The adapter requires the target's final hidden row, fixed width three
and `--ax-draft-resident-readout-bits 6`. To compare three backbone
proposals with the adapter, omit the MTP tail flag.
