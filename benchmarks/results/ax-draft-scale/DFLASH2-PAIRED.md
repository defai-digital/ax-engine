# AX Draft and DFlash2 on the same tokenized prompts

The serving lanes use one AX Engine server binary on Apple M2 Ultra 192 GB
with MLX 0.32.4 and the Qwen 3.8 27B AXQ MXFP4 target at
`b2c5354f779e430d0c1733143db848a72b71c16e`. The DFlash2 runtime loads the
MXFP4 draft converted from `z-lab/Qwen3.8-27B-DFlash2` at
`50307d4c4cde6860d4eee73e2547cd786fe8e8a4`. It uses the adaptive window
with handoff disabled. Server direct disables speculation and enables the
exact Qwen profile and invariant MXFP4 projection. The pre-existing
server binary has SHA-256
`e277181ae2a30e32d1072d7044e53a3f14f2c1d202f589c639f49eaa9223d71b`.

The server generates greedily from the same raw prompt-token IDs as the
AX Draft library probe. Prefill reuse is disabled. One untimed 32-token
warmup precedes each serving lane. The DFlash2 pass ran before direct.
Each of the 14 coding prompts generates 256 tokens and each of the six
chat prompts generates 128, including the prefill anchor. Throughput
uses server-reported generation time or the probe decode timer and
excludes the anchor. These measurements compare the serving baseline
and the library probe across separate launches. Serving and probe
throughput also include different scheduling and measurement boundaries.

| Workload | Direct serving tok/s | DFlash2 serving tok/s | AX Draft probe tok/s | DFlash2 vs serving direct | AX Draft vs serving direct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coding | 34.54 | 45.75 | 35.81 | 10/14 | 12/14 |
| Chat | 34.35 | 36.79 | 33.20 | 6/6 | 4/6 |

Exactness compares entire token ID sequences. AX Draft matches its own
library direct reference on all 20 prompts. The library and serving
direct streams differ at the first listed positions in four prompts,
which account for every AX Draft difference against serving direct.
An additional serving pass sets `AX_NO_SPEC=1` for those four inputs.
All four reproduce the original serving-direct token IDs, so turning
off the remaining speculation routes leaves the discrepancy intact.

| Prompt | Probe direct vs serving direct | DFlash2 vs serving direct |
| --- | ---: | ---: |
| `tap-test-code-break` | 64 | 64 |
| `hybrid-code-cursor` | Match | 95 |
| `hybrid-code-log` | Match | 170 |
| `projection-code-1` | 114 | 114 |
| `chat-shift` | 115 | Match |
| `chat-budget` | 83 | Match |

DFlash2 emits 3.21 coding tokens per reported decode step and 2.49 for
chat. AX Draft emits 1.31 and 1.18 per probe round, respectively. The
AX Draft round count includes fallback rounds as one round, and the
extra singleton recheck contributes to the elapsed timer. These counts
show a larger difference in tokens per round than in elapsed throughput.

[Serving tokens and timers](dflash2-paired-serving.json).
[Earlier AX Draft timings and direct traces](SELECTIVE-PROJECTION-FOLLOWUP.md).

## Request-local n-gram chain screening

The prototype replaces a one-draft n-gram round with one causal
verification of up to two or three draft tokens. The learned proposer
still uses the existing two-row route. The implementation stashes the
linear inputs, restores or replays only the accepted prefix, and
retains the same verifier margin. Four prompts contributed 127 decode
tokens each. All routes matched the library direct token IDs through
the 128-token cap.

| Maximum n-gram draft length | Accepted n-gram tokens | Total rounds | Verified tok/s |
| --- | ---: | ---: | ---: |
| 1 | 22 | 408 | 34.83 |
| 2 | 26 | 403 | 33.55 |
| 3 | 31 | 399 | 32.90 |

The wider blocks accepted up to nine more n-gram tokens across the four
prompts and reduced the round count by nine. Their pooled speed fell by
3.7% and 5.5%. Only the receipts are retained from this screening.
Grok Build reviewed the diagnostic design and highlighted the
comparability problem between probe and server timings.

[Per-prompt screening receipts](dflash2-paired-ngram-screen.jsonl).

## Reproduce the serving comparison

The harness uses the existing tokenized fixtures, checks route and
output length, and confirms that the streamed token IDs match the
terminal response before writing them. The two launches use the same
server executable and target.

```sh
harness=benchmarks/results/ax-draft-scale/compare_dflash2.py
python "$harness" adaptive --server "$server" --target "$pack" \
  --drafter "$dflash2_pack" --output-dir "$out"
python "$harness" direct --server "$server" --target "$pack" --output-dir "$out"
```
