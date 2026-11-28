# AX Draft checkpoint refresh against direct and DFlash2

This campaign measures the current rival-only AX Draft checkpoint,
the earlier bias-calibrated AX Draft checkpoint, adaptive DFlash2,
and direct greedy with one release server executable. The current
AX Draft settings include [pair](VERIFIER-SCHEDULING.md) and
[singleton](SINGLETON-SCHEDULING.md) per-layer GPU submission for both
checkpoints. The benchmark uses the pinned Qwen 3.8 27B AXQ MXFP4
target and the DFlash2 draft revision recorded in the
[earlier matched benchmark](PAIR-SYNC-SERVING.md). The AX Draft bias
was calibrated with evaluation prompt IDs excluded
[as documented](PAIR-ROUTING-REPLAY.md).

M5 Max was unreachable, so the run uses M2 Ultra and MLX 0.32.4.
The 14 fixed code requests produce 256 output tokens and the six
chat requests produce 128. All launches use one concurrent request,
cold prompt prefixes, one untimed warmup, and the same greedy input
token IDs and output budgets. Code and chat run in fresh-process
order direct, bias, DFlash2, rival. The separate math screen uses four
existing hybrid math prompts at 128 output tokens.

The harness checks the streamed outputs against the terminal response.
The receipt compares every output ID against the fresh direct run.
Throughput pools the SDK decode time after the first token. Loopback
delivery time and time to first token remain in the raw rows. These
are ordered measurements on fixed prompt sets. They compare practical
configurations on one device, and do not isolate the effect of every
scheduling choice or establish repeatability on M5.

## Fixed code and chat suites

| Route | Code tok/s | Code exact | Chat tok/s | Chat exact |
| --- | ---: | ---: | ---: | ---: |
| Direct greedy | 35.89 | 14/14 | 36.02 | 6/6 |
| AX Draft, rival-only | 38.47 | 14/14 | 35.22 | 5/6 |
| AX Draft, bias-calibrated | 38.09 | 12/14 | 35.19 | 4/6 |
| Adaptive DFlash2 | 45.97 | 14/14 | 37.01 | 4/6 |

The fresh direct and rival streams reproduce their previous
20-request receipts. Rival code is 7.2% faster than direct and
16.3% slower than DFlash2. The two speculative methods reproduce
all 14 code streams against direct. The rival route emits 1.31
post-anchor tokens per reported speculative step versus 3.20
for DFlash2. The number of accepted drafts is 842 versus 2,450.

On chat, the rival checkpoint differs only at token 115 of
`chat-shift`. DFlash2 and the bias checkpoint differ at tokens 83
and 23 of `chat-budget` and `chat-reading-zh`. The chat intersection
contains three prompts where both rival and DFlash2 reproduce
direct. On those prompts the rates are 35.05 and 36.05 tok/s.
The intersection is a descriptive subset selected by outcomes.
The bias checkpoint additionally differs at tokens 64 and 114
of `tap-test-code-break` and `projection-code-1`. This run provides
no basis to replace the rival checkpoint.

## Math screen

Four math inputs from [the hybrid holdout](hybrid-holdout.jsonl)
run in fresh-process order direct, DFlash2, rival, bias. All four
routes reproduce all four direct token streams at 128 output tokens.
This checks greedy parity, without measuring mathematical answer
accuracy.

| Route | Math tok/s | Tokens per speculative step |
| --- | ---: | ---: |
| Direct greedy | 36.09 | |
| AX Draft, rival-only | 39.40 | 1.33 |
| AX Draft, bias-calibrated | 38.91 | 1.33 |
| Adaptive DFlash2 | 47.50 | 3.74 |

The rival route improves over direct by 9.2% and remains 17.0%
behind DFlash2 in this small screen.

## Separate chat checkpoint

An additional six-request pass uses the continued-control
checkpoint from the [singleton scheduling test](SINGLETON-SCHEDULING.md)
with both scheduling options enabled. It matches direct on **6/6**
at **35.61 tok/s**, reproducing the earlier exactness result.
DFlash2 is 37.01 tok/s on all six. On the four requests where
both reproduce direct, the specialist is 36.04 and DFlash2 is
36.21 tok/s. This outcome-selected subset does not represent the
complete chat suite. Code and math were not run with the specialist
in this campaign.

The measured code and math gaps remain open. Chat exactness and
code performance currently favor different AX Draft checkpoints.
The fresh runs test benchmark configurations and leave the serving
selection as an explicit operator choice.

The multi-checkpoint validator preserves the earlier receipt
output and rejects reserved or duplicate names. The alternate
prompt input rejects missing budgets and duplicate prompt IDs.
Ruff, Python compilation, and receipt checks passed. Claude Code
Opus 5.5, Antigravity, and Qwen 4 Max reviewed the comparison
design. Grok Build returned HTTP 402.

[Raw streams, timing, and checkpoint digests](matched-ranker-refresh-runs.json).

## Reproduce

Run fresh processes in the listed order. Use the same server,
target, draft revisions, and scheduler settings for each replay.

```sh
bench=benchmarks/results/ax-draft-scale
harness="$bench/compare_dflash2.py"
python "$harness" direct --server "$server" --target "$pack" --output-dir "$out"
python "$harness" ax-draft --server "$server" --target "$pack" \
  --drafter "$bias" --output-dir "$bias_out" --ax-draft-pipeline layer --ax-draft-singleton-submit
python "$harness" adaptive --server "$server" --target "$pack" \
  --drafter "$dflash" --output-dir "$out"
python "$harness" ax-draft --server "$server" --target "$pack" \
  --drafter "$rival" --output-dir "$out" --ax-draft-pipeline layer --ax-draft-singleton-submit
python "$bench/compare_serving_runs.py" "$out" --additional-ax-draft bias "$bias_out"
```

For math, select the four IDs starting with `hybrid-math-` in
`hybrid-holdout.jsonl`, append `--prompts "$math_prompts"
--output-tokens 128`, and use fresh output directories.
