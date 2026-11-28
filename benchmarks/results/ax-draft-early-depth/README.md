# AX Draft early-position loss weighting

Greedy acceptance stops at the first mismatch. This experiment adjusts
the existing geometric loss weights, leaving the independent draft
architecture, tensor schema and inference implementation unchanged.
The control uses 0.8 per position. The main candidate uses 0.35,
giving the first two positions more weight relative to the end of the block.

The MLX recording and prompt split are from the [multi-layer ablation](../ax-draft-mlx-multi-tap/README.md).
The final-feature models have width 256 and use the same 2,783-token
shortlist, 1,600 steps and prompt split. The separate NVFP4 experiment
uses saved B200 target-only features, 66 training prompts and four
held-out prompts. Both NVFP4 arms use CPU training, width 128, a
1,024-token shortlist, 350 steps and seed 0.

## Recorded acceptance

| Teacher | Decay | Seed | First-token top-1 | Seven-draft tokens/round |
| --- | ---: | ---: | ---: | ---: |
| MLX | 0.80 | 0 | 16.88% | 1.196 |
| MLX | 0.80 | 1 | 17.52% | 1.200 |
| MLX | 0.35 | 0 | 21.88% | 1.247 |
| MLX | 0.35 | 1 | 21.65% | 1.245 |
| MLX | 0.12 | 0 | 22.71% | 1.237 |
| B200 NVFP4 | 0.80 | 0 | 13.95% | 1.138 |
| B200 NVFP4 | 0.35 | 0 | 20.00% | 1.214 |

At 0.12 the first-token hit rate increases again, but the realized
seven-draft acceptance falls relative to 0.35. The 0.35 candidate is
the online MLX arm. A one-seed projected-feature-dropout diagnostic
also tested 0.3 dropout. It scored 1.161 at 0.80 decay and 1.229 at
0.35. Dropout changed the sampling RNG stream in that diagnostic,
so those results only guided whether to retain the option.

The MLX-trained and NVFP4-trained 0.35 checkpoints also matched the
SGLang CPU selector, respectively 1,162 and 490 proposal token IDs.
NVFP4 figures above describe offline chain replay on B200 recordings.

## Native MLX decode

The 12-prompt M2 Ultra cohort is the same held-out subset used in
the preceding multi-layer study. The gate uses the existing 1.0
margin threshold for both checkpoints. The second pair reverses the
measurement order.

| Pass | Route | Decode tok/s | Accepted drafts | Exact versus direct |
| --- | --- | ---: | ---: | ---: |
| 1 | Direct | 33.29 | 0 | Reference |
| 1 | 0.80 gated pair | 33.11 | 102 | 12/12 |
| 1 | 0.35 gated pair | 33.57 | 129 | 12/12 |
| 1 | 0.35 ungated pair | 31.57 | 173 | 11/12 |
| 2 | Direct | 33.56 | 0 | Reference |
| 2 | 0.35 gated pair | 33.42 | 129 | 12/12 |

The new gated checkpoint accepts 26.5% more drafts on this cohort.
The two paired results are near the direct rate. The ungated route
still diverges on one prompt. [Raw runs](online.json)

## Reproduce

```sh
split=benchmarks/results/ax-draft-mlx-multi-tap/holdout-ids.txt
python scripts/train_ax_draft.py "$teacher" "$checkpoint" --final-only \
  --width 256 --depth 7 --vocab 4096 --steps 1600 --seed 0 \
  --depth-decay 0.35 --holdout $(cat "$split")
```

Use `--depth-decay 0.8` for the control and `--seed 1` for the second
seed.
