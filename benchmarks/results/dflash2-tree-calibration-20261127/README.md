# DFlash2 branch probability calibration on MLX

The [exported model](model.json) learns a shared slope and seven depth
intercepts over DFlash2's 16 candidate probabilities per position. The
Metal tree builder uses it to spend the same eight verification rows on
branches more likely to be accepted. The target and drafter checkpoints
provide the logits and the target still selects every emitted token.

## Offline replay

Apple M2 Ultra 192 GB, MLX 0.32.4, Qwen 3.8 27B AXQ MXFP4 at
`b2c5354f779e430d0c1733143db848a72b71c16e` and the MXFP4 runtime draft of
`z-lab/Qwen3.8-27B-DFlash2` at `50307d4c4cde6860d4eee73e2547cd786fe8e8a4`.
Both runs used the [fixed corpus](../../corpora/serving/qwen38_dflash2_paired.jsonl),
one request at a time with greedy 64-token completion budgets and prefix
reuse off. Capture used `AX_MLX_DFLASH2_TRACE_ACCEPT_CAP=0` and chained
verification. Startup warmup records were excluded. Each request contributed
62 traced positions after excluding the first and last output tokens.

| Split | Prompts | Chain, 8 rows | Plain tree, 8 rows | Calibrated tree, 8 rows |
| --- | ---: | ---: | ---: | ---: |
| Training, cross-fit by request | 4 | 69 | 65 | 65 |
| Holdout, frozen model | 4 | 71 | 64 | 63 |

Cells count verifier rounds for the same 248 traced output tokens in each
split. The training prompts were `code-shards`, `math-trains`, `prose-library`
and `short-answer`. The held-out prompts were `code-cache`, `math-cistern`,
`prose-operations` and `code-checksum`. Only `prose-operations` saved a round
against the plain tree in that split. These are simulated rounds under the
recorded chain token trajectory.

## Serving comparison

The same optimized server ran four launches on the M2 Ultra in plain,
calibrated, calibrated, plain order. Both arms pinned the eight-row tree
and eight-row draft window and enabled round tracing. Each launch served
the four held-out prompts through the streaming completions endpoint.
End-to-end throughput divides the 256 reported completion tokens by the
sum of the four request durations.

| Launch | Tree rounds | End-to-end tok/s |
| --- | ---: | ---: |
| Plain, first | 64 | 28.68 |
| Calibrated, first | 63 | 29.00 |
| Calibrated, second | 63 | 29.00 |
| Plain, second | 64 | 28.65 |

The four visible outputs matched byte for byte in all launches. One prose
request accounted for the saved round. Pooled throughput rose by about
1.2% on this small workload. The result is limited to the forced tree
route on M2 Ultra. M5 performance and CUDA calibration are unmeasured,
so calibration remains opt-in. [Per-request timings and hashes](serving.jsonl).

See [training and launch settings](../../../docs/DFLASH2-TREE-VERIFY.md#train-a-branch-probability-calibrator).
