# Predicting the next coding token before running the resident backbone

This MLX experiment tests whether a small AX-trained network can replace the first sequential 0.8B backbone pass. At each recorded position the target's 27B hidden state has already produced the anchor token. The network receives that state and the known anchor's embedding and predicts the small hidden row after the anchor. A frozen affine six-bit 0.8B projection scores the full 248,320-token vocabulary. The label is the target's *following* token. The recorded post-anchor small state is available for supervision and for the full-backbone controls.

There are 33,322 fit positions from 805 requests. Half of every minibatch comes from coding. The joint loss combines next-token cross entropy, soft distillation at temperature two from the small head, and relative mean-square hidden-state error. The fit vocabulary for the two classification terms contains 5,903 rows. Inference and checkpoint selection score the full head. The 24 coding development requests select among 300, 600 and 1,200 updates. Both HumanEval cohorts have 12 requests, each with a distinct ID and full tokenized prompt from training.

The cached-state ablation also receives the preceding resident hidden row. The training program masks that input to zero at every request boundary. This arm assumes that the preceding small hidden row is available. Native serving can have verified tokens pending for the small model to process.

| Full-vocabulary next-token agreement | Coding development | Earlier HumanEval | Later HumanEval |
| --- | ---: | ---: | ---: |
| Frozen real small state | 84.38% | 85.29% | 82.78% |
| Real small state with the deployed AX adapter | 91.43% | 92.60% | 88.00% |
| Known anchor only | 30.62% | 28.04% | 28.73% |
| Hidden-state regression | 50.69% | 48.38% | 50.17% |
| Joint loss | 70.14% | 67.49% | 67.38% |
| Joint loss and preceding small state | 67.63% | 65.33% | 64.82% |

The joint network's top-two logit margin reached four on 451 of 1,208 later positions. Both it and the adapted resident were correct on 440 of those positions in aggregate. On the earlier cohort the joint network got 499 of 514 such positions correct, and the resident got 502. These sets condition on the proposed network's own margin. Equal aggregate counts can include different errors. This experiment measures one-step agreement on canonical prefixes. An unconditional replacement would lose too much agreement. The new networks were excluded from the server.

A second training process reproduced the complete score report for all four arms. Claude Code Opus 5.5 xhigh, Antigravity and AX Code Qwen 4 Max reviewed input alignment, training loss and evaluation controls. Grok returned HTTP 402 for exhausted credit.

To reproduce, use the aligned prompt and state captures from the resident readout experiment. Each triple has a small-state capture, a tokenized prompt file and a 27B teacher capture.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/train_resident_bridge.py" "$small_pack" "$rank64_adapter" "$output" \
  --train "$train_small" "$train_prompts" "$train_teacher" \
  --earlier "$earlier_small" "$earlier_prompts" "$earlier_teacher" \
  --later "$later_small" "$later_prompts" "$later_teacher"
```

[Full checkpoint and paired confidence receipts](resident-bridge-runs.json) · [Capture requirements](RESIDENT-READOUT-ADAPTER.md)
