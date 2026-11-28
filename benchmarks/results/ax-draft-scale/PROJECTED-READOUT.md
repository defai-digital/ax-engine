# AX Draft projected target readout

This experiment uses the Qwen 3.8 27B target's pretrained output and
token embedding weights to train an independent draft model. A small
transition consumes the current normalized pre-anchor state and the
known anchor's frozen projected embedding. It predicts coordinates
for the next state. A compressed copy of the target head converts
those coordinates to candidate scores.

Fit the centered basis on training successor states with randomized
PCA. For each target vocabulary row, project the weight into the
basis and store the weight's dot product with the center as an
intercept. Inference takes a dot product with the projected weight
and adds the intercept. Training uses 5,233 labels, the union of the
existing shortlist and observed training labels. The frozen readout
can also score all 248,320 target token IDs. The separate untied head
uses the same training labels and transition dimensions.
[MLX quantized matrix operation](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantized_matmul.html).

The run uses the 886-prompt MXFP4 training split and the previously
recorded code, chat, and math evaluation cohorts. Training samples
only eligible n-gram misses. The auxiliary variant penalizes error
in the actual projected successor feature during training. All
candidate scoring at inference uses the current state and anchor.
The learned-projection variant initializes its lift from the PCA
basis, trains against the original frozen target weight rows, and
folds the resulting lift into the head before timing.

## MLX replay

The following rank-512 rows use margins chosen on the eight code
development prompts. Code followup uses six different prompts.
The replay charges the measured incremental proposer cost. The
base at margin 1.0 is included because that is the native setting.
All rates below are estimated decode tokens per second.

| Scorer | Code development | Code followup | Chat | Math |
| --- | ---: | ---: | ---: | ---: |
| Base, margin 1.0 | 38.67 | 39.32 | 34.91 | 39.15 |
| Untied, training vocabulary | 37.27 | 37.70 | 34.88 | 37.55 |
| Frozen, training vocabulary | 37.71 | 37.96 | 35.11 | 38.22 |
| Frozen, full vocabulary | 37.25 | 37.64 | 34.64 | 37.68 |
| Frozen with auxiliary loss, training vocabulary | 38.06 | 38.39 | 35.90 | 38.16 |
| Frozen with auxiliary loss, full vocabulary | 37.66 | 37.99 | 35.50 | 37.76 |

At rank 512, the auxiliary mode evaluates a prepared single position
in 0.37 ms with the training vocabulary and 0.88 ms with the full
vocabulary, compared with 0.39 ms for the base. Timings include the
anchor gather and score reduction, using resident matrices and
pre-normalized states. Adding resident full-vocabulary rows
reduces the code replay rate. The learned rank-192 lift also falls
below the base, at 37.54 tok/s on followup code for its training
vocabulary and 37.29 for the full vocabulary.

Applying just the frozen projected head to the actual successor
feature is a separate diagnostic. The correct token ranks in the
top eight on 1,562 of 2,593 eligible code rows at rank 192 and 2,183
at rank 512. The learned transition has much lower top-1 accuracy
than this diagnostic. Larger readouts alone do not recover the
followup code speed.

The larger training vocabulary includes the true token on 175 of
705 eligible code n-gram misses with a label outside the old
shortlist. The rank-512 auxiliary arm picks 18 such tokens with
the training vocabulary and 20 with the full vocabulary. In a
separate fixed-trace diagnostic, a perfect selector choosing
between the base and that arm's training-vocabulary top-1 proposals
could reach 42.90 tok/s on development code and 43.89 on followup.
That estimate grants free selection, permits singleton skips, and
retains first n-gram priority.

## Native-compatible checkpoint

A separate rank-512 arm uses the existing v3 single-position
activation order. It uses a shared zero embedding for anchors
outside the training vocabulary. The exporter precomputes anchor
vectors and folds the trained query and frozen readout into the
v3 output weights. The exported checkpoint emits one proposal in
the existing greedy two-row verifier. Its depth transition weights
are zero. No new native code path is required.

The independently computed factorized and folded scores agree on
the winning token and on gated proposal decisions at all 4,840 code,
chat, and math positions. The maximum score-margin difference is
0.000031. At the frozen margin of 0.5, the folded checkpoint
estimates 38.41 tok/s on followup code and 35.28 on chat. The
existing native chat specialist estimates 35.21 on those chat
traces at its serving margin. Probe rates alone do not establish
stream equivalence.

## Native serving screen

The same release server from the CPU scorer experiment runs fresh
direct, checkpoint control, and folded candidate for each cohort.
The code control is the rival checkpoint. The chat control is
the six-request specialist. Both speculative lanes use Accelerate
for proposal scoring and Metal for target verification. Each lane
is one ordered pass with a fresh process and an untimed warmup.

| Native lane | Code tok/s | Code exact | Chat tok/s | Chat exact |
| --- | ---: | ---: | ---: | ---: |
| Direct | 35.88 | 4/4 | 35.96 | 6/6 |
| Checkpoint control | 38.76 | 4/4 | 35.91 | 6/6 |
| Folded projected head | 37.66 | 3/4 | 35.58 | 4/6 |

The candidate differs first at code token 64 on
`tap-test-code-break` and chat tokens 83 and 23 on
`chat-budget` and `chat-reading-zh`. It submits 93 more
code drafts and accepts the same number as the control.
The shortlist experiment does not replace the serving checkpoint.

The synthetic affine projection and folded-decision checks passed.
Training at rank 512 reproduced all three tested weight files and
the v3 export byte for byte. Claude Opus 5.5, Antigravity, and Qwen
reviewed the experiment. Grok Build returned HTTP 402.

## Reproduce

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/train_projected_readout.py" "$pack" "$rival" "$experiment" \
  --training "$training_recording" "$training_prompts" \
  --code "$code_recording" "$code_prompts" \
  --chat "$chat_recording" "$chat_prompts" \
  --math "$math_recording" "$math_prompts" --rank 512

python "$bench/export_projected_readout.py" \
  "$rival" "$experiment/frozen.safetensors" "$export" \
  --training "$training_recording" "$training_prompts" \
  --code "$code_recording" "$code_prompts" \
  --chat "$chat_recording" "$chat_prompts" \
  --math "$math_recording" "$math_prompts"
```

[Model and serving receipts](projected-readout-runs.json).
