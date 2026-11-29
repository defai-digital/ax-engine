# Compact vocabulary for the independent AX resident draft

The experimental MLX path uses the resident 0.8B backbone, the AX rank-64 readout adapter and the 0.8B model's own MTP tail. Every proposal receives a full-vocabulary 27B verification. At prefill the resident gathers the packed six-bit projection rows, scales and quantization biases once for that request. All three proposals use that same table and convert the winning row back to a tokenizer ID. Sorting the IDs preserves the order of equal scores. Input embeddings still cover the entire vocabulary.

The base vocabulary includes both end tokens, the first 65,536 token IDs and the continuations observed in the 805 fit requests. It has 66,080 unique IDs. Adding prompt tokens improved coverage from 2,122 to 2,131 of the 2,137 coding development tokens. The size was selected as the smallest tested base band with at least 99.5% coverage after prompt augmentation. The 24 coding development requests selected the size, and the later HumanEval requests only measured its performance.

## Native serving

Each arm starts a fresh release server, warms up and generates one greedy response at a time. The 12 later HumanEval prompts have a 128-token budget with EOS. All streams matched the direct greedy reference from their own GPU. Rates pool the measured post-anchor tokens over decode time. Service throughput includes prefill and the first token.

| Later HumanEval | M2 Ultra decode tok/s | M4 Pro decode tok/s |
| --- | ---: | ---: |
| Full resident head | 52.07, 52.80 | 31.70 |
| Fixed base, gathered at prefill | 53.36 | 32.81 |
| Base plus prompt | 53.45, 53.62 | 32.21, 32.86 |
| Historical DFlash2 | 61.49 | 42.43 |

The final executable repeated the prompt-augmented run at 53.41 tok/s on M2 and 32.54 on M4, with 12/12 exact on each. The two candidate-vocabulary unit tests passed in the AX Draft suite (21 passed, 3 fixture-dependent tests skipped).

For the first full/compact pair the M2 service rate increased from 38.67 to 39.36 tok/s and M4 from 21.60 to 22.04. The M2 pair had 374 verified rounds in each arm, compared with 223 for DFlash2. Both M4 arms had 363 rounds. The fixed base on M4 required 362. A paired prompt bootstrap of the first full/compact pair gives a decode ratio interval of 1.011–1.054 on M2 and 0.999–1.030 on M4. Host drift across launches is a separate source of variation. The comparison does not establish a separate throughput gain from including prompt IDs.

| Frozen prompt gate, base plus prompt | M2 Ultra decode tok/s | M4 Pro decode tok/s | Exact streams |
| --- | ---: | ---: | ---: |
| Six Python tasks with 18 functional cases | 49.59 | 26.47 | 6/6 on each |
| Six other Python tasks with 16 cases | 43.13 | 20.91 | 6/6 on each |
| Original long coding tasks | 36.43 | — | 8/8 on M2 |
| Original chat | 35.98 | — | 6/6 on M2 |

Both GPUs passed all 34 executable function checks. The gate bypassed the resident for all six chat requests. M5 Max was unreachable. These are opt-in MLX results. The B200 measurement in the compact MTP report times a different, native 27B draft head.

## Dedicated coding workload

Disabling the frozen request router gives every coding request to the compact resident. On the first six Python tasks this increased M2 throughput from 49.59 to 57.84 tok/s and M4 from 26.47 to 35.74. On the second six it increased M2 from 43.13 to 55.33 and M4 from 20.91 to 33.38. All twelve complete streams on each host matched direct decoding, and all 34 function checks passed on each GPU. Here the benchmark starts on a dedicated coding workload. It receives no knowledge of whether the generated answer passes its tests.

On the original eight long coding requests forcing the resident on M2 increased throughput from 36.43 to 38.31, but only 6/8 streams matched. The first differences occurred at indices 91 (URI) and 63 (word break). The pre-existing router retained 8/8 on M2. On M4 the ungated resident measured 22.00 tok/s and matched 4/8 against a direct run of the original long requests. Historical DFlash2 reached 67.19 and 62.78 tok/s on the two six-request M2 suites. On these data the faster dedicated setting does not replace the routed one across workloads.

Padding each prompt-augmented support to a multiple of 256 gave 53.59 and 53.61 tok/s on M2, against 53.64 unpadded with the same binary. On M4 both padded measurements gave 32.89, with 32.85 unpadded. Copies of the largest token ID fill the pad. All six runs preserved the original round count and matched 12/12 streams.

Claude Code Opus 5.5 xhigh, Antigravity and AX Code Qwen 4 Max reviewed the experimental design. Claude also reviewed the Rust changes. The resulting projection test compares the compact six-bit rows with the selected full rows using FP16 inputs at the 1,024-wide resident hidden size, including odd and padded output widths. Qwen's additional source review returned HTTP 403. Grok returned HTTP 402 for exhausted credit.

## Reproduce

Use the pinned resident, target, trained adapter, prompt gate and history-copy settings from the resident prefix recheck report. Decompress the candidate list and add the new option to the same benchmark command.

```sh
bench=benchmarks/results/ax-draft-scale
gzip -dc "$bench/resident-vocabulary-v1.json.gz" > /tmp/ax-resident-vocabulary.json
# Append to the resident ax-draft benchmark command:
# --resident-vocabulary /tmp/ax-resident-vocabulary.json
# Refit from the teacher capture with sequences.jsonl and prompts.jsonl:
python "$bench/fit_resident_vocabulary.py" "$teacher" /tmp/refit-resident-vocabulary.json
```

[Resident command and packs](RESIDENT-PREFIX-RECHECK.md) · [Per-request timings, output digests, round counts and function checks](resident-vocabulary-runs.json) · [27B native MTP comparison](COMPACT-MTP-READOUT.md)
