# Retaining verified proposals before a singleton recheck

The resident 0.8B draft proposes tokens for the 27B target. The verifier checks the top-two logit margin on each accepted proposal and the correction or bonus. Previously, uncertainty anywhere in that interval discarded the whole block and ran a singleton from its original anchor. The opt-in resident path can now keep the leading proposals that passed the existing threshold of 0.125. The first uncertain row is recomputed from the restored prefix with the singleton target path.

For an uncertain row at zero-based index j, the retained target cache contains the anchor and j−1 proposals. The singleton consumes the jth proposal and supplies the next token and hidden row. The round publishes j accepted proposals and that singleton token. Uncertainty at row zero uses the original retry. The threshold is a numerical heuristic. Complete token equality is tested against a separate direct greedy run on each host.

## Serving

Each arm starts a fresh server, warms it, then runs one request at a time with prompt reuse disabled. The target is the pinned Qwen 3.8 27B AXQ MXFP4 pack on MLX 0.32.4. The resident uses the trained rank-64 readout, frozen prompt gate, three proposals and request-local copies. Throughput pools post-anchor tokens over measured server decode time. The JSON also records total service time. Counts in the rounds column exclude requests routed to direct decode.

| GPU | Suite | Resident control tok/s | Prefix recheck tok/s | DFlash2 tok/s | Resident rounds | Exact vs direct |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M2 Ultra | Later HumanEval | 51.81 | 52.87 | 61.47 | 380 → 374 | 12/12 |
| M2 Ultra | Previous six Python tasks | 49.37 | 49.37 | 67.18 | 63 → 63 | 6/6 |
| M2 Ultra | Independent six Python tasks | 42.97 | 42.94 | 62.77 | 38 → 38 | 6/6 |
| M4 Pro | Later HumanEval | 31.35 | 32.31 | 42.45 | 370 → 363 | 12/12 |
| M4 Pro | Previous six Python tasks | 25.92 | 26.31 | 46.94 | 65 → 63 | 6/6 |
| M4 Pro | Independent six Python tasks | 20.83 | 20.80 | 44.86 | 39 → 39 | 6/6 |

The later cohort and the independent six each have same-executable flag-on/off measurements. For the previous six tasks the resident control is the previously measured rank-64 run. The historical DFlash2 controls use the same prompts, target and output budgets. The independent six include a newly measured DFlash2 control. The later HumanEval cohort was capped at 128 tokens, the previous Python tasks at 256 and the independent Python tasks at 192. All three stop at EOS.

On M2 Ultra, retaining the prefix changed later-cohort decode throughput by +2.0%. The release binary built without the suffix-extension prototype repeated at 52.91 tok/s, 12/12 exact. Its measured requests retained the following prefixes before a singleton recheck (1 token × 1, 2 tokens × 1, 3 tokens × 1).

On M4 Pro, retaining the prefix changed later-cohort decode throughput by +3.1%. The release binary built without the suffix-extension prototype repeated at 32.31 tok/s, 12/12 exact. Its measured requests retained the following prefixes before a singleton recheck (1 token × 1, 2 tokens × 2, 3 tokens × 1).

The additional six coding prompts were written before observing their outputs and have distinct IDs and tokenized prompts from the 1,006 teacher requests, earlier and later HumanEval cohorts, and previous six coding tasks. Their examples include a nonmutation check. The fixture fixes the questions, tokenizer inputs and expected calls. The per-arm receipts record each function's checks.

M2 Ultra routed 3/6 independent prompts to the resident. The generated answers passed all 16 cases across the six functions. Target-only decoding measured 35.17 tok/s.

M4 Pro routed 3/6 independent prompts to the resident. The generated answers passed all 16 cases across the six functions. Target-only decoding measured 15.63 tok/s.

## Original longer outputs

These M2 Ultra runs use the original fixed-length policy. The reference is the direct output for the same fixture and output budget.

| Suite | Resident requests | Prefix recheck tok/s | Exact vs direct |
| --- | ---: | ---: | ---: |
| Original code, 256 tokens | 2/8 | 36.42 | 8/8 |
| Chat, 128 tokens | 0/6 | 35.93 | 6/6 |
| Multilingual chat, 128 tokens | 0/8 | 35.97 | 8/8 |

## Copying after three model proposals

A separate prototype used the three unverified model proposals solely as part of a lookup key. It searched the previous 4,096 committed tokens for the longest suffix up to 16 tokens, with minimum key lengths three and four tested separately. A match could add three or four committed tokens, truncating before EOS and reserving the correction slot. Accepted copied tokens beyond the resident snapshots were queued for catch-up. The target still verified all proposed tokens.

On the later M2 cohort, a minimum key length of three reduced the round count from 380 to 365. Throughput fell to 49.30 tok/s. At minimum length four there were 371 rounds at 51.06 tok/s. On M4 the same arms yielded 355 and 361 rounds at 30.16 and 30.26 tok/s. Both arms matched 12/12 on each host. The wider target passes consumed the round savings. This prototype was excluded from the final executable.

## Reproduction and limits

Add `--ax-draft-resident-prefix-recheck` to the [rank-64 resident and copy benchmark](RESIDENT-HISTORY-COPY.md). For the independent suite pass `--prompts benchmarks/results/ax-draft-scale/resident-prefix-code.jsonl --output-tokens 192 --respect-eos`. Remove the recheck flag for the control. The prefix margin test covers each possible uncertain row in an eight-row window, including the bonus. Nineteen AX Draft unit tests passed. Three integration probes requiring model fixtures were skipped by the unit-test command. The native serving benchmarks loaded the real packs on M2 Ultra and M4 Pro. The M5 Max was unreachable. RunPod reported its B200 stopped.

Claude Code Opus 5.5 xhigh, Antigravity and AX Code Qwen 4 Max reviewed the design and evaluation. Claude also reviewed the final verifier source. Antigravity reviewed the retained-prefix code excerpts after its full-source request timed out. Qwen's additional source-only request returned HTTP 403. Grok Build returned HTTP 402 due to exhausted credit. This experiment makes no general quality or performance claim outside the measured workloads.

[Per-request timings, token hashes, and checks](resident-prefix-recheck-runs.json) · [Independent code fixture](resident-prefix-code.jsonl)
