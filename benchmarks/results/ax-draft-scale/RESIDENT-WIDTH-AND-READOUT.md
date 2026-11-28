# Resident AX Draft width and vocabulary readout on MLX

The fixed resident draft route accepts up to eight proposals. The
calibrated adaptive model retains its four-proposal range. Both use
the same target verifier. The suffix-table route retains its existing
limit. The new readout option keeps the full small-model vocabulary
for the first guess and uses a fixed shortlist for later guesses.
It gathers the corresponding rows of the small model's output head
once at load and maps every selected row back to its tokenizer ID.

The shortlist contains the 5,324 unique post-anchor IDs from the
1,006-request long-code teacher training data. On later HumanEval
canonical prefixes, 709 positions have three correct full-vocabulary
proposals, compared with 636 for the hybrid readout. This offline
comparison shows the acceptance tradeoff without charging head time.

## Full-vocabulary width sweep

The M2 Ultra runs MLX 0.32.4 and the pinned Qwen 3.8 27B MXFP4 target.
Generation stops at EOS or 128 output tokens. Each lane starts a new
server and uses the server's post-anchor decode timing. Mean decode time
per round includes proposal, target verification, and cache work.

| Proposals | Later HumanEval tok/s | Exact vs direct | Rounds | Decode ms/round |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 47.47 | 12/12 | 411 | 61.55 |
| 5 | 41.93 | 12/12 | 327 | 87.59 |
| 6 | 37.15 | 12/12 | 315 | 102.64 |
| 8 | 24.30 | 12/12 | 293 | 168.69 |

The direct control reaches 35.57 tok/s. Increasing the draft width
reduces the number of rounds but raises the cost per round on this host.
The resident default stays at three. The prior same-binary comparison
with DFlash2 measured 60.82 tok/s on these prompts.
[Baseline comparison](RESIDENT-SERVING.md).

The earlier HumanEval cohort follows the same pattern, reaching 49.17,
42.81, and 27.81 tok/s at widths three, six and eight. Each matches all 12
direct outputs in that cohort.

## Hybrid vocabulary readout

On the later cohort, the width-three full-vocabulary control on the
shortlist-capable binary reaches 47.53 tok/s. The shortlist reaches
47.01 tok/s and both match 12/12. It cuts time per round from 61.47 to
60.82 ms and increases the round count from 411 to 420. At width six,
the shortlist reaches 35.95 tok/s with 12/12 exact. The extra verifier
rounds outweigh the cheaper readout on this workload.

On the earlier cohort the shortlist reaches 48.44 tok/s versus 49.17
for full vocabulary on the width-sweep binary. Both match 12/12.
Isolated single-row projection and argmax take a median 0.67 ms with
the full head and 0.24 ms with the shortlist, measured over 56 samples
per lane after warmup. This microbenchmark excludes the small trunk and
target verifier. Shortlist use remains explicit.

Rust release builds, argument checks, and the two cohort sweeps passed.
Claude Opus 5.5 xhigh, Antigravity and Qwen 4 Max reviewed the readout
and verifier bounds. Grok Build returned HTTP 402.
[Native timing and token receipts](resident-width-and-readout-runs.json).

## Reproduce

Use the target, resident pack and checkpoint from the
[resident serving comparison](RESIDENT-SERVING.md). Run the native
benchmark with `--ax-draft-resident-width 3`, `5`, `6`, or `8`.
Build the shortlist from the training recording, keeping the evaluation
prompts out of that recording.

```sh
jq -sc '[.[] | .tokens[1:][]] | unique' "$long_training/sequences.jsonl" > "$shortlist"
```

Set `--ax-draft-resident-shortlist "$shortlist"` to enable it. The original
full-vocabulary arm uses the same flags with that argument omitted.
