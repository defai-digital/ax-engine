# AX distilled MTP draft block on MLX

AX fitted a narrower gated FFN inside the 27B target's supplied recurrent MTP head. Attention and other weights come from that head. The independent AX 0.8B resident uses a separate architecture. Neither candidate uses DFlash2 weights. The trained FFN retains 8,192 of 17,408 channels. Output regression on coding continuations compensates for discarded channels before serving. Width selection used 18 development tasks after fitting on 77 tasks. On 24 other tasks, 2,053 of 2,086 first proposals matched the parent and 2,002 matched the recorded target continuation.

The following measurements are development results. M5-or-later performance qualification is pending.

| Native greedy cohort | GPU | Parent / AX fitted / parent repeat, decode tok/s | Fitted full streams equal to direct |
| --- | --- | --- | --- |
| Six independent functions | M2 Ultra | 63.72 / 62.83 / 63.84 | 6/6 |
| Twelve later HumanEval requests | M2 Ultra | 64.82 / 66.12 / 65.19 | 12/12 |
| Eight original long-code requests | M2 Ultra | 51.26 / 51.65 / 51.26 | 7/8 |
| Six independent functions | M4 Pro | 35.90 / 35.82 / pending | 6/6 |

For the six functions DFlash2 previously reached 61.68 tok/s on M2 and 42.47 on M4. These DFlash2 measurements were collected separately. The fitted block needed 127 verifier rounds on each host for the six functions, compared with 121 for the parent. The M2 long-code URI stream first differed from direct at zero-based output position 91 in both the fitted and parent arms.

A second fit reduced the FFN to 2,048 channels using a rank-64 correction. It matched 1,978 of 2,086 target tokens on the same held-out first-step replay. Both trainers and the quantized projection loader are on branch `experiment/mlx-distilled-draft-block`. Timing uses warmed generation and excludes the first token. [Checkpoint bindings, fit partitions, per-request time and output hashes](distilled-mtp-block-runs.json)
