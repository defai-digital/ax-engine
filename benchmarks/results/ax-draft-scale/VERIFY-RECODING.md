# Resident target verification on two MLX GPUs

The verified rank-64 resident with request-history copies ran the later 12 HumanEval-derived prompts at up to 128 tokens or EOS. Each arm used a fresh, warmed server, MLX 0.32.4 and the same 27B MXFP4 pack. The first and last arms on each machine used identical settings. All seven arms matched the host's saved direct greedy reference on all 12 complete token streams.

| Setting | M2 Ultra decode tok/s | M4 Pro decode tok/s |
| --- | ---: | ---: |
| Initial control | 51.80 | 30.36 |
| Explicit packed FFN | 51.67 | 31.16 |
| Explicit fused GDN | 51.76 | 30.68 |
| Both explicit | 51.77 | 31.33 |
| SIMD32 GDN prework | 51.65 | 31.81 |
| GDN tape capture, allow prefix checkpoint | 51.85 | 31.28 |
| Final control | 51.82 | 31.34 |

Packed FFN and fused GDN are already enabled by the throughput path where eligible. Those arms measure run variation. M2 used 380 rounds in every arm. M4 used 370 except for SIMD32 prework, which used 368. The M4 control changed by 3.2% over the run. Across these settings the gap to the earlier DFlash2 measurements of 61.47 and 42.45 tok/s persists.

## Weight representation

The probes compare four real first-layer projections at four and eight FP16 input rows. They time synchronous, warmed operations on random activations with rotated mode order. The affine probe tests 5-bit and 8-bit recodings of the signed E2M1 values in half-units, with a per-group affine offset of 12. Both formats reproduced every dequantized FP16 weight value in the four matrices. The native MXFP4 window was faster than either affine format on every M2 shape. The receipt includes the stock MXFP4 and dense FP16 controls and matrix-output differences.

A second probe keeps the upper byte of each dequantized FP16 weight. It checks that every discarded low byte is zero before using a matrix. The tiled variant prearranges eight output channels in the Metal SIMD matrix fragment's lane order. These expanded weights cost one byte per weight, versus half a byte plus a scale per 32 weights for MXFP4. Packing, memory allocation and model loading are outside the timed loop.

| Eight input rows | M2 Ultra best speed ratio | M4 Pro best speed ratio |
| --- | ---: | ---: |
| FFN gate and up | 1.38× | 1.05× |
| FFN down | 1.30× | 1.17× |
| GDN QKV and Z | 1.27× | 1.04× |
| GDN output | 1.19× | 1.05× |

Ratios divide the MXFP4 window median by the fastest screened median on that shape and host. Selecting and timing the fastest layout on the same inputs can overstate the gain. The fastest eight-row kernels changed FP16 outputs by up to 0.001953125 relative to the window kernel. Matrix-output argmax measures an intermediate projection and cannot certify vocabulary tokens. Four-row windows account for the ordinary three-proposal path. On M4, the existing window won at four rows on all four shapes. These timings are isolated kernel measurements. The upper-byte and affine paths have no serving default.

A second M2 run with seed 93 executed both published probes. Its best eight-row upper-byte ratios were 1.40×, 1.28×, 1.30× and 1.20× in the table's order. The same numerical checks compare every output value. A separate layout experiment kept the original four-bit storage footprint by interleaving 32 words of codes with two words of E8M0 scales for each eight-channel, 32-input block. Four-row windows won on every sampled projection. At eight rows only the two FFN projections improved, by about 2% each. The receipt records the fastest compact layout and the window for each shape. These tests cover first-layer matrices and exclude packing time.

Run the probes with the pinned 27B target pack and MLX environment. The JSON includes per-shape medians and numerical checks.

```sh
python benchmarks/results/ax-draft-scale/probe_verify_affine.py "$target_pack" affine.json
python benchmarks/results/ax-draft-scale/probe_verify_upper_byte.py "$target_pack" upper-byte.json
```

[Serving and projection receipts](verify-recoding-runs.json) · [Resident software and model setup](RESIDENT-HISTORY-COPY.md)
