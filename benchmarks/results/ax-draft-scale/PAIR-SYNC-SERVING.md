# AX Draft synchronization through native MLX serving

Both AX Draft runs use the same 5e-5 fine-tuned checkpoint and Qwen
3.8 27B AXQ MXFP4 target on Apple M2 Ultra with MLX 0.32.4.
The earlier server executable and the synchronization-enabled build
are rerun in this campaign. The fresh build supplies all three current
lanes, AX Draft, adaptive DFlash2 and direct greedy. The DFlash2
checkpoint is the pinned 27B snapshot from the earlier comparison.
The worktree includes independent DFlash2 calibration edits, and the
calibration setting is unset. The benchmark harness strips inherited
AX settings and sets the same request and prefix-cache limits per lane.

The launches run sequentially, in the order prior AX Draft, current
AX Draft, current DFlash2, then current direct. Each launch uses one
untimed warmup and a maximum of one concurrent request. The code set
has 14 prompts at 256 output tokens. The chat set has six prompts
at 128. EOS is ignored. Each stream must match the terminal response
and carry exactly the requested input and output token sequences.
Decode throughput pools tokens after the first output and the
corresponding SDK generation time. SSE timing captures loopback
stream delivery and is included in the receipts.

| Cohort | Direct tok/s | Prior AX Draft tok/s | Current AX Draft tok/s | DFlash2 tok/s | AX Draft exact vs direct | DFlash2 exact vs direct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 35.93 | 36.79 | 36.97 | 45.90 | 10/14 | 14/14 |
| Chat | 36.05 | 33.43 | 33.45 | 36.99 | 5/6 | 4/6 |

Current AX Draft and the earlier server emit the same 20 token
sequences and identical speculation counters. Current direct
reproduces all 20 reference outputs from the earlier campaign.
The sequential runs show a 0.49% code increase and a 0.04% chat
increase for AX Draft. A single ordered comparison cannot separate
differences this small from run-to-run variation.

Relative to DFlash2, AX Draft is 19.5% slower on code and 9.6%
slower on chat. On prompts where both routes match current direct,
the rates are 36.72 versus 45.88 tok/s for 10 code prompts and
33.79 versus 36.20 for four chat prompts. This selected subset is a
diagnostic comparison. AX Draft averages 1.31 code and 1.18 chat
tokens per decode step. DFlash2 averages 3.20 and 2.49. The
synchronization change leaves those counts unchanged.

The receipt checker reproduces the earlier campaign and rejects
negative controls for a mismatched route marker and token count.
Claude Code Opus 5.5 xhigh and Antigravity reviewed the design,
with particular attention to run order and the shared-exact subset.
Grok Build returned HTTP 402 and AX Code Qwen 4 Max returned HTTP 403.

[Raw serving streams, metrics, and binary hashes](pair-sync-serving-runs.json).
[Two-row probe results](PAIR-SYNC.md).
[Earlier paired benchmark and harness](AX-DRAFT-SERVING.md).

Summarize completed harness directories with:

```sh
python benchmarks/results/ax-draft-scale/compare_serving_runs.py "$current" --prior "$prior"
```
