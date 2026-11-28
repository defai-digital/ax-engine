# AX Draft batched attention output follow-up

This experiment keeps the target and draft checkpoints fixed and changes
the arithmetic used for the Qwen 3.8 27B attention output projection.
The previous selective profile uses the singleton-ordered invariant
projection for the 6,144-to-5,120 shape. The new
`--selective-mxfp4-stock-output` probe uses the stock batched MXFP4
projection for that shape. It applies only to the explicit two-row AX
Draft verifier under the exact Qwen profile.

## Screening

The earlier selective profile missed one of six additional coding
requests and one of six chat requests. [Earlier results](SELECTIVE-PROJECTION.md).

On the two problem prompts,
changing the 6,144-wide projection alone can restore both token streams.
Maintaining the invariant kernel on a different subset can also fix
those two traces while moving the mismatch to another prompt. The
broader sweep therefore compares the complete token sequences for every
request.

| Invariant shapes in screening | Code exact | Chat exact | Code tok/s | Chat tok/s |
| --- | ---: | ---: | ---: | ---: |
| Remaining eligible shapes only | 14/14 | 6/6 | 35.44 | 33.15 |
| GDN input only | 14/14 | 5/6 | 34.71 | 32.78 |
| GDN input and remaining eligible shapes | 14/14 | 5/6 | 34.60 | 32.19 |

The two alternate profiles fail different chat requests. The sweep reused
known failures and established prompts, so these counts measure regression
coverage on the frozen sets. Grok Build, Claude Code Opus 5.5 xhigh,
Antigravity, and AX Code Qwen 4 Max reviewed the diagnostic plan. Claude
Code also reviewed the probe scope, compile-cache identity, and audit.

## Same-build native probe

M2 Ultra 192 GB, MLX 0.32.4, Rust 1.99.1. All rows use greedy decoding
with the same target pack and tokenized inputs. Throughput counts
generated tokens after the prefill anchor divided by summed decode
time. Chat runs in direct, AX Draft, direct, then AX Draft order with the
coding runs between the third and fourth chat launches. Code runs pair
then direct. Exactness compares every token ID, including output length.

| Cohort | Exact vs direct | Direct tok/s | AX Draft tok/s | Change |
| --- | ---: | ---: | ---: | ---: |
| Original code | 8/8 | 32.37 | 35.97 | +11.1% |
| Additional code | 6/6 | 32.38 | 35.59 | +9.9% |
| All code | 14/14 | 32.38 | 35.81 | +10.6% |
| Chat, both passes | 6/6 each | 32.63 | 33.20 | +1.7% |

The chat direct passes measured 32.80 and 32.47 tok/s. The AX Draft
passes measured 33.43 and 32.97 tok/s. The code pair run accepted 837
of 1,804 proposals. The first chat pair run accepted 117 of 335 proposals.
The current results cover the listed prompts and an opt-in probe.
DFlash2 and M5-class performance need separate runs under the same workload.

[Full token sequences and timings](selective-projection-followup-runs.json).

## Same-prefix cache audit

At each completed round that still shares its emitted prefix with
serial decoding, the audit can compare the first GDN layer's convolution
state. This state check stops at the first token mismatch or first
convolution mismatch. Both selective profiles show the same counts of
changed values after the first pair. The new profile restores the output
tokens on these traces with that early drift still present. The first
convolution difference locates an early symptom of state drift. Its
relationship to the later token mismatches remains unresolved.

| Prompt | Old profile conv. divergence | Old first token mismatch | New profile conv. divergence | New matching tokens |
| --- | ---: | ---: | ---: | ---: |
| `projection-code-1` | 10 of 30,720 at 3 | 114 | 10 of 30,720 at 3 | 128/128 |
| `chat-shift` | 8 of 30,720 at 3 | 115 | 8 of 30,720 at 3 | 128/128 |

Fully invariant projection records no layer-0 convolution differences
in 94 and 102 checks, respectively, and both traces match serial
decoding through the 128-token audit cap.
[Same-prefix audit traces](selective-projection-followup-audits.jsonl).

## Reproduce

Use the [original code prompts](mlx-long-code-prompts.jsonl),
[additional code prompts](selective-projection-fresh-prompts.jsonl) and
[chat prompts](mlx-chat-prompts.jsonl). The draft is the NVFP4-trained seed-0
v3 checkpoint from [the accuracy study](ACCURACY.md). The target is the
Qwen 3.8 27B AXQ MXFP4 revision
`b2c5354f779e430d0c1733143db848a72b71c16e`.

```sh
export AX_MLX_QWEN_LINEAR_MTP_EXACT=1
export AX_MLX_INVARIANT_MXFP4_QMV_FAST=1
probe=target/release/ax_draft_teacher
"$probe" "$pack" "$prompts" direct.jsonl "$limit" --direct
"$probe" "$pack" "$prompts" pair.jsonl "$limit" "$draft" 2 \
  --min-margin 1 --ngram --verify-margin 0.125 --selective-mxfp4-stock-output
python scripts/evaluate_ax_draft.py direct.jsonl pair.jsonl
```

Set `limit=256` for coding and `limit=128` for chat. Append `--audit`
to a pair run to record the first same-prefix state difference. Audit
timings include an independent serial replay and host readback.
