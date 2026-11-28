# AX Draft first-token fine-tuning on MLX

Warm-start the existing v3 256-wide AX Draft checkpoint from
`native-b200-0`. Train for 600 steps on the Apple GPU with MLX 0.32.4,
batch size 128 and seed 0. The input is the teacher hidden state before
the anchor, paired with the anchor ID. The target is the next greedy
token ID. The inherited 3,080-token shortlist is fixed. Train only on
labels inside that shortlist. The first-position objective updates the
shared trunk, output head, first depth row and gate with AdamW and an L2
penalty toward the initial weights. The transition tensors and later
depth rows retain their stored values. Shared parameters can still
change later-position scores. Repeating the 5e-5 run with the same seed
changes the checkpoint weights by at most 1.36e-6. The original
tested safetensors SHA-256 is
`cb61810a39951d14d7dec6b8c36e0820ceb91dec0c9b2e560278bafa3f9e6f30`.

The expanded MLX teacher recording contributes 23,137 examples from
758 requests. Exclude the pretrained model's 28 held-out prompt IDs
and all 20 evaluation prompt IDs. Comparing the 758 training input
token sequences with the 20 evaluation inputs found zero identical
sequences. This check covers raw prompt identity. The performance
cohorts have already been used for earlier AX Draft experiments.

## Offline selection

The first eight coding prompts select the rate by estimated throughput
at the same 1.0 proposal margin used by the server. This selects
`5e-5` among the two trained variants. The six other coding requests,
six chat requests and nine teacher math requests are evaluation
cohorts. Top-1 means the first proposal from canonical teacher states
matches the next target token before applying any gate.

| Checkpoint | Development code top-1 | Additional code top-1 | Chat top-1 | Math top-1 |
| --- | ---: | ---: | ---: | ---: |
| Bias-calibrated serving baseline | 29.3% | 37.3% | 21.4% | 41.8% |
| Fine-tuned, 5e-5 | 29.9% | 38.2% | 23.4% | 42.0% |
| Fine-tuned, 2e-4 | 29.9% | 38.4% | 22.8% | 39.4% |
| Halfway parameter interpolation | 29.7% | 37.9% | 22.2% | 42.1% |

The interpolation averages each parameter with the bias-calibrated
serving checkpoint. It was screened after observing the first fine-tuned
serving result and is exploratory. Only the selected rate and the
interpolation were run in serving.

## Native serving comparison

The MLX server executable has the same SHA-256 as the earlier
[three-lane serving comparison](AX-DRAFT-SERVING.md). A fresh no-spec
run reproduces all 20 saved direct streams. Throughput uses the SDK
generation timer, excluding the first token. The bias-calibrated
baseline timing is from the earlier run of the same binary. This
comparison uses a single measured run per model on M2 Ultra 192 GB.

| Cohort | Bias baseline tok/s | Fine-tuned tok/s | Bias exact | Fine-tuned exact |
| --- | ---: | ---: | ---: | ---: |
| All code | 36.15 | 36.65 | 12/14 | 10/14 |
| Additional code | 36.32 | 36.87 | 5/6 | 4/6 |
| Chat | 33.23 | 33.30 | 4/6 | 5/6 |

The code run submits 82 fewer draft tokens and accepts 11 more.
Its speed is 1.4% higher, with two fewer exact sequences overall.
The chat run accepts two fewer drafts and recovers one exact
sequence. The fine-tuned checkpoint stays experimental.

The halfway interpolation matches 5/6 additional code and 3/6 chat
against the same direct reference. Its timing was sampled while a
short training repeat overlapped on the GPU, so those timings are
retained for diagnosis only.

The standalone diagnostic audits two newly failing code prompts.
For both, the first GDN convolution state starts to differ after
three emitted tokens. At output tokens 95 and 117 respectively,
a singleton on the already-committed speculative cache reproduces
the alternate token. The standalone serial logit margin is 0.015625
in both cases, while the speculative-cache singleton has a tie.
The audit supports accumulated cache differences as part of these
two failures. It uses the probe to inspect state, with token divergence
at the same positions in the serving comparison.

Claude Code Opus 5.5 xhigh, Grok Build, Antigravity, and AX Code Qwen
4 Max reviewed the experiment design. The results support using
full-output token ID regression as the gate after offline prediction
improves.

[Raw serving streams, offline scores, and cache audit](pair-ranker-finetune-runs.json).

## Reproduce

Reuse the expanded MLX training recording and raw token fixtures from the
[scale study](README.md#reproduction). Combine the two code files in the
same order as the [serving comparison](AX-DRAFT-SERVING.md).

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/finetune_pair_ranker.py" "$draft" "$mlx_training_teacher" \
  "$candidate" --steps 600 --learning-rate 0.00005 \
  --exclude-prompts "$code" "$chat"
python "$bench/compare_dflash2.py" ax-draft --server "$server" --target "$pack" \
  --drafter "$candidate" --output-dir "$out"
python "$bench/compare_dflash2.py" direct --server "$server" --target "$pack" --output-dir "$out"
```
