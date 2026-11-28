# AX Draft two-row synchronization screen

This screen uses the Qwen 3.8 27B AXQ MXFP4 target and the MLX
5e-5 fine-tuned AX Draft checkpoint on an Apple M2 Ultra with
MLX 0.32.4. The native probe uses one n-gram draft, a neural
proposal margin of 1.0, a target margin of 0.125 and the exact
profile with batched attention output.

The proposal experiment evaluates the neural draft's argmax and
vocabulary gather in the same blocking call as the top-two proposal
scores. The route still makes the same margin decision on the host.
The commit experiment uses one blocking evaluation for target
predictions, both next-hidden rows, the full-attention backing
buffers, and both the final and checkpoint GDN states. The host then
selects the accepted prefix. It skips the later evaluation only
when the selected tensors are ready and no replay rebuilt them.
The target margin fallback still discards the verifier clone and
computes a singleton from the original state.

Every lane runs the same optimized executable in a fresh process
with the same token inputs. Code uses `tap-test-code-break`,
`hybrid-code-cursor`, `projection-code-1`, and `projection-code-3`.
Chat uses all six prompts from the paired serving benchmark. Each
request generates 128 tokens. The reported rate is the number of
tokens after the anchor divided by summed decode time. The screening
order is code/chat baseline, chat/code proposal, code/chat commit,
chat/code combined, and then code/chat repeated baseline.

| Lane | Code tok/s | Chat tok/s |
| --- | ---: | ---: |
| Baseline | 36.56 | 33.05 |
| Proposal | 36.97 | 33.16 |
| Commit | 37.00 | 33.46 |
| Both | 37.01 | 33.43 |
| Repeated baseline | 36.79 | 33.28 |

Every lane reproduces every baseline token and the proposal,
acceptance and fallback counts. The baseline itself matches the
saved no-spec serving sequence on 1/4 code and 5/6 chat inputs.
The code subset includes known regressions. Its parity rate should
not be generalized to the larger cohort.

The combined arm advanced to the full code and chat cohorts.
The screening rule required identical token sequences, at least
0.5% better code throughput than the faster baseline run, and
chat throughput within 1% of the slower baseline run.

## Full cohort

| Cohort | Baseline tok/s | Combined tok/s | Exact vs baseline | Exact vs saved no-spec serving |
| --- | ---: | ---: | ---: | ---: |
| Code, 14 prompts × 256 tokens | 36.02 | 36.65 | 14/14 | 10/14 |
| Chat, 6 prompts × 128 tokens | 33.14 | 33.49 | 6/6 | 5/6 |

The combined arm gains 1.7% on code and 1.0% on chat. The
same-binary probe comparison runs baseline then combined on code
and the reverse on chat. Every prompt also preserves the route
counters, including accepted drafts and verifier rechecks. The
cumulative parity gaps against direct serving therefore persist.
DFlash2 was not rerun for this comparison.

The implementation retains the combined scheduling in the existing
selective MXFP4 AX Draft profile. Cache synchronization is restricted
to exact two-row verification. A later projection replay still
evaluates its fresh tensors. Wider n-gram blocks and the ordinary
non-selective verifier use their established evaluation order.
The final implementation passed the real-pack Metal control for
accepted and rejected pairs, forced margin fallback, and wider
partial acceptance. Ten focused AX Draft library tests also passed.

Claude Code Opus 5.5 xhigh, Antigravity, and AX Code Qwen 4 Max
reviewed the evaluation order and the state lifetime at acceptance,
trim, and margin fallback. Grok Build returned HTTP 402.

[Raw tokens, timing and route counters](pair-sync-runs.json).
[Serving comparison with DFlash2](AX-DRAFT-SERVING.md).
