# AX Draft first-token training against the hardest rival

The existing first-token trainer can mix cross entropy with a
softplus loss on the gap between the teacher logit and the highest
incorrect logit. The teacher index is masked out before selecting
the rival. The requested margin is 1.0, matching the serving proposal
threshold. The inherited shortlist, tensor layout, n-gram priority,
and target verifier stay fixed.

Five arms warm-start the 5e-5 MLX checkpoint and run 600 updates on
the Apple M2 Ultra GPU. The same 23,137 examples, batch size, seed,
and excluded prompt IDs are used throughout. At learning rate
0.0003, the arms use cross entropy, a half-and-half blend, or the
rival loss alone. At 0.00005, the arms use cross entropy or the blend.
Use the eight development code traces to choose one arm by
estimated decode throughput at the fixed serving threshold. Reserve
the six additional code and six chat prompts for readout. These
prompts have appeared in earlier AX Draft experiments.

## Fixed-trace replay

| Training arm | Development code top-1 | Additional code top-1 | Chat top-1 | Development code est. tok/s | Additional code est. tok/s | Chat est. tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Warm start | 29.90% | 38.17% | 23.36% | 36.91 | 37.51 | 33.52 |
| Cross entropy, 0.0003 | 28.58% | 37.12% | 21.78% | 36.67 | 37.51 | 33.41 |
| Mixed, 0.0003 | 28.77% | 37.06% | 21.78% | 36.85 | 37.42 | 33.58 |
| Rival only, 0.0003 | 28.63% | 37.19% | 21.52% | 36.96 | 37.59 | 33.62 |
| Mixed, 0.00005 | 29.90% | 38.10% | 23.36% | 36.94 | 37.62 | 33.51 |
| Cross entropy, 0.00005 | 30.20% | 38.50% | 23.88% | 36.83 | 37.65 | 33.39 |

The replay uses canonical teacher states and the singleton, pair-hit
and pair-miss means from the [verifier benchmark](ORACLE-VERIFIER-WIDTH.md).
It includes the existing n-gram approximation and a 0.9 ms learned
proposal estimate. It omits accumulated cache drift. The rival-only
arm wins development replay by 0.05 estimated tok/s, even while its
unconditional top-1 falls. This is a small routing and confidence
effect and needs the native comparison.

## Native MLX serving

Use the synchronized AX Draft server from the
[matched serving campaign](PAIR-SYNC-SERVING.md) for both
checkpoints. Run baseline then rival-only, each in a new process
with the same six additional code and six chat requests. Compare
the complete output streams against the saved direct outputs from
that same server binary. The new baseline reproduces all 12 of its
previous output streams.

| Cohort | Baseline tok/s | Rival-only tok/s | Baseline exact | Rival-only exact |
| --- | ---: | ---: | ---: | ---: |
| Additional code | 37.38 | 37.16 | 4/6 | 6/6 |
| Chat | 33.56 | 33.82 | 5/6 | 5/6 |

The candidate reduces drafted/accepted counts from 761/385 to
722/370 on additional code and 339/117 to 315/114 on chat.
The code changes recover both previous mismatches. In chat,
the model recovers `chat-reading-zh` and newly diverges on
`chat-shift` at token 115.

A separate candidate run on all 14 code prompts reproduces
the six exact outputs and reaches **14/14 at 37.00 tok/s**.
The earlier matched-server baseline was 10/14 at 36.97 tok/s
and DFlash2 was 14/14 at 45.90 tok/s. These full-code times use
the same binary from separate campaigns. The local checkpoint
is `mlx-pair-rival-3e-4-0`. Its safetensors SHA-256 digest is
`15fa34fedb543fd298afb859de535867e8a3572a8853e7ff7270b8b27580f48c`.
The checkpoint remains an experimental option. The user-facing
route still requires explicit checkpoint selection.

The loss gradient check confirms that the teacher receives a
negative gradient, the strongest incorrect logit receives a positive
one, and other logits receive zero. All five checkpoints preserve
the config and frozen transition tensors and contain finite weights.
The fixed-trace evaluator reproduces its JSON output. Claude Code
Opus 5.5 xhigh, Antigravity and AX Code Qwen 4 Max completed QA.
Grok Build returned HTTP 402.

[Training, replay and serving receipts](rival-ranker-runs.json).

## Reproduce

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/finetune_pair_ranker.py" "$draft" "$training_teacher" "$candidate" \
  --exclude-prompts "$code_prompts" "$chat_prompts" --steps 600 \
  --learning-rate 0.0003 --rival-weight 1 --rival-margin 1
python "$bench/evaluate_first_token.py" "$recordings" \
  "$bench/oracle-verifier-width-runs.json" "$draft" "$candidate"
```

For the native check, use the same server and target pack with
`compare_dflash2.py ax-draft`, once per draft checkpoint. The
`--only` selector takes the six additional code and six chat IDs
for the paired run and the 14 code IDs for the repeat.
