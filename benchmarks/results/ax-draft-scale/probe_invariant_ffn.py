#!/usr/bin/env python3
"""Measure singleton-invariant MXFP4 tilings on real short projections."""

import argparse
import json
import statistics as st
import time
from pathlib import Path

import mlx.core as mx

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("pack", type=Path)
parser.add_argument("--seed", type=int, default=81)
parser.add_argument("--rows", type=int, choices=(2, 3, 4), default=3)
parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
parser.add_argument(
    "--kernel-source",
    type=Path,
    default=Path(__file__).resolve().parents[3] / "crates/ax-engine-mlx/src/model/shared/utils.rs",
)
args = parser.parse_args()
pack = args.pack
weights = json.loads((pack / "model.safetensors.index.json").read_text())["weight_map"]
shards = {}


def load(name, part):
    key = f"language_model.model.layers.0.{name}.{part}"
    shard = weights[key]
    if shard not in shards:
        shards[shard] = mx.load(str(pack / shard))
    return shards[shard][key]


def projection(name):
    return load(name, "weight"), load(name, "scales")


def packed(a, b):
    return tuple(
        mx.concatenate((x, y), axis=0) for x, y in zip(projection(a), projection(b), strict=True)
    )


original = (
    args.kernel_source.read_text()
    .split('const INVARIANT_MXFP4_QMV_FAST_KERNEL_SOURCE: &str = r#"', 1)[1]
    .split('"#;', 1)[0]
)
decode_start = original.index(
    "            for (uint token", original.index("const device ushort* packed16")
)
decode_end = original.index("        }\n    }", decode_start)
hoisted = (
    original[:decode_start]
    + """
            float accum[Leading] = {};
            for (uint i = 0; i < ValuesPerThread / 4; ++i) {
                ushort pack = packed16[i];
                float deq[4];
                for (uint n = 0; n < 4; ++n) {
                    uint nibble = (pack >> (n * 4)) & 0xfu;
                    half mag = as_type<half>(ushort((nibble & 7u) << 9));
                    mag *= 16384.0h;
                    deq[n] = (nibble & 8u) ? -static_cast<float>(mag) : static_cast<float>(mag);
                }
                for (uint token = 0; token < (uint)Leading; ++token) {
                    float p0 = x_values[token][4 * i] * deq[0];
                    float p1 = x_values[token][4 * i + 1] * deq[1];
                    float p2 = x_values[token][4 * i + 2] * deq[2];
                    float p3 = x_values[token][4 * i + 3] * deq[3];
                    accum[token] += (p0 + p1 + p2 + p3);
                }
            }
            for (uint token = 0; token < (uint)Leading; ++token) {
                result[token][row] += scale * accum[token];
            }
"""
    + original[decode_end:]
)
kernels = {}
for mode, source in (("original", original), ("hoisted", hoisted)):
    if "in_grid.y * 8 + simd_group * 4" not in source or "result[Leading][4]" not in source:
        raise ValueError("unexpected MXFP4 kernel template; use the recorded source revision")
    for group in (1, 2, 4, 8):
        for rows in (1, 2, 4):
            code = source.replace(
                "in_grid.y * 8 + simd_group * 4",
                f"in_grid.y * {group * rows} + simd_group * {rows}",
            )
            code = code.replace("result[Leading][4]", f"result[Leading][{rows}]").replace(
                "row < 4", f"row < {rows}"
            )
            tag = f"{mode}_{group}_{rows}"
            kernels[tag] = (
                mx.fast.metal_kernel(
                    name=f"ax_draft_exact_{tag}",
                    input_names=["x", "weight", "scales"],
                    output_names=["out"],
                    source=code,
                ),
                group,
                rows,
            )


def run(name, x, weight, scales):
    rows, k = x.shape
    n = weight.shape[0]
    if name == "stock":
        return mx.quantized_matmul(
            x, weight, scales, transpose=True, group_size=32, bits=4, mode="mxfp4"
        )
    kernel, group, m = kernels[name]
    return kernel(
        inputs=[x, weight, scales],
        template=[
            ("InputT", x.dtype),
            ("OutT", x.dtype),
            ("Leading", rows),
            ("OutDim", n),
            ("InputDim", k),
            ("GroupSize", 32),
            ("GroupCount", k // 32),
            ("PackedCols", k // 8),
        ],
        grid=(32, n // m, 1),
        threadgroup=(32, group, 1),
        output_shapes=[(rows, n)],
        output_dtypes=[x.dtype],
    )[0]


mx.random.seed(args.seed)
report = {}
for name, (weight, scales) in {
    "ffn_gate_up": packed("mlp.gate_proj", "mlp.up_proj"),
    "ffn_down": projection("mlp.down_proj"),
    "gdn_qkvz": packed("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
    "gdn_output": projection("linear_attn.out_proj"),
}.items():
    x = mx.random.normal((args.rows, weight.shape[1] * 8)).astype(getattr(mx, args.dtype))
    mx.eval(x, weight, scales)
    reference = mx.concatenate(
        [run("stock", x[i : i + 1], weight, scales) for i in range(args.rows)]
    )
    batched_reference = run("stock", x, weight, scales)
    mx.eval(reference)
    mx.eval(batched_reference)
    result = {}
    kinds = ["stock", *kernels]
    schedules = {kind: [] for kind in kinds}
    for _ in range(3):
        for kind in kinds:
            mx.eval(run(kind, x, weight, scales))
    for loop in range(25):
        for index in range(len(kinds)):
            kind = kinds[(loop + index) % len(kinds)]
            start = time.perf_counter()
            mx.eval(run(kind, x, weight, scales))
            schedules[kind].append(1000 * (time.perf_counter() - start))
    for kind in kinds:
        actual = run(kind, x, weight, scales)
        different = mx.sum(actual.view(mx.uint16) != reference.view(mx.uint16))
        different_batched = mx.sum(actual.view(mx.uint16) != batched_reference.view(mx.uint16))
        result[kind] = {
            "median_ms": st.median(schedules[kind]),
            "different_bits": int(different.item()),
            "different_bits_from_batched_stock": int(different_batched.item()),
        }
    report[name] = result
print(json.dumps(report, indent=2))
