# Resident AX Draft readout precision

The resident route can repack the small model's affine 8-bit output head
as affine 4-bit or 6-bit at load. Embeddings and the 27B target retain
their original weights. Both replacements cover the full vocabulary.
The adaptive width model still reads first-token confidence from the
original head. Requantization and a vocabulary shortlist are mutually
exclusive.

## Canonical prefix screen

The screen uses the resident model's saved hidden rows for the later
HumanEval cohort. It compares the argmax of each readout to the target's
next token. Prefix counts require every token in the consecutive window
to match. Single-row timing includes argmax and synchronization, with 56
samples per head after eight warmup samples.

| Head | Correct next tokens / 1,208 | Correct 3-token prefixes | Median readout ms |
| --- | ---: | ---: | ---: |
| Affine 8-bit | 1,002 | 713 | 0.678 |
| Affine 6-bit | 1,000 | 712 | 0.543 |
| Affine 4-bit | 993 | 696 | 0.447 |
| MXFP4 | 995 | 698 | 0.473 |

MXFP4 was screened offline. The serving option supports affine 4-bit
and 6-bit. The repacked head adds a resident allocation because the
original weight also serves as the embedding table. A second screen
reproduces the token and prefix counts on both cohorts.

## Native MLX serving

The M2 Ultra GPU runs MLX 0.32.4. All lanes use the same release
executable and pinned 27B MXFP4 target. Each lane starts a fresh server
and warms up once. Generation stops at EOS or 128 tokens. The throughput
uses decode tokens and time after the prefill anchor. Resident lanes use
three proposals.

| Later HumanEval lane | Decode tok/s | Exact vs direct | Accepted drafts | Decode rounds |
| --- | ---: | ---: | ---: | ---: |
| Direct | 35.50 | Reference | 0 | — |
| Affine 8-bit | 47.52 | 12/12 | 797 | 411 |
| Affine 6-bit | 47.89 | 12/12 | 799 | 409 |
| Affine 4-bit | 47.56 | 12/12 | 795 | 413 |
| Affine 8-bit repeat | 47.45 | 12/12 | 797 | 411 |
| Affine 6-bit repeat | 47.89 | 12/12 | 799 | 409 |
| DFlash2 | 61.35 | 12/12 | 993 | 223 |

The average of the two 6-bit rates is 0.85% higher than the average
8-bit rate. The readout microbenchmark shows a roughly 20% reduction
in projection and argmax time. A three-proposal round saves roughly
0.4 ms in isolated readout work, against about 62 ms measured for the
full round in the 8-bit control. DFlash2 completes the same streams in
186 fewer verification rounds and leads the 6-bit lane by 13.46 tok/s.

On the 12 earlier HumanEval requests, affine 6-bit reaches 49.66 tok/s
and matches all 12 direct token streams. The direct control runs at
35.45 tok/s. The benchmark covers code completion with greedy decoding.

The release build and invalid benchmark argument checks passed. Claude
Opus 5.5 xhigh, Antigravity and AX Code Qwen 4 Max reviewed the readout.
The custom projection returns a single final row even after a two-token
cache update. Grok Build returned HTTP 402.
[Per-prompt timings, token hashes and replay counts](resident-readout-precision-runs.json).

## Reproduce

Use the setup from the [resident serving comparison](RESIDENT-SERVING.md).
Add `--ax-draft-resident-readout-bits 4` or `6` to its command and keep
the fixed width at three. The control uses the pack's original 8-bit
head. This changes only the draft proposal readout. Every emitted token
still passes through the target verifier.

Run `python benchmarks/results/ax-draft-scale/probe_resident_readout.py "$small" "$hidden_root"`
to replay the readout screen. The hidden root holds `fresh-small` and
`later-small`. Each contains row-major `hidden.f16`, a `metadata.json`
with `rows` and `hidden_size`, and a `sequences.jsonl` with each sequence's
starting row (`start`) and target `tokens`.
