#!/usr/bin/env python3
"""Measure numerically lossless affine recoding of MXFP4 verification weights."""

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
from probe_pair_window import make_kernels, projections

# MLX affine packing uses one little-endian bitstream per quantization group.
pack = mx.fast.metal_kernel(
    name="ax_verify_fp4_to_uniform",
    input_names=["fp4"],
    output_names=["out"],
    source="""
    uint dst=thread_position_in_grid.x;
    uint row=dst/(KDim*Bits/32), word=dst%(KDim*Bits/32);
    uint offset=(word*32)/Bits;
    uint packed=0u;
    constexpr uint levels[8]={0,1,2,3,4,6,8,12};
    for(uint i=offset;i<KDim && i*Bits<(word+1)*32;i++){
        uint v=(fp4[row*(KDim/8)+i/8] >> (4*(i%8))) & 15u;
        uint code=(v & 8u)? 12u-levels[v&7u] : 12u+levels[v&7u];
        int shift=int(i*Bits)-int(word*32);
        packed|=shift<0? code>>uint(-shift) : code<<uint(shift);
    }
    out[dst]=packed;
""",
)


def measure(name, pair, kernel, rows, repeats, dtype=mx.float16):
    w, scales = pair
    n, k = w.shape
    k *= 8
    dense = mx.dequantize(w, scales, group_size=32, bits=4, mode="mxfp4", dtype=dtype)
    scale = (2 ** (scales.astype(mx.float32) - 128)).astype(dtype)
    bias = scale * (-12)
    xs = [mx.random.normal((rows, k)).astype(dtype) for _ in range(8)]
    rep = {}
    for bits in (5, 8):
        packed = pack(
            inputs=[w],
            template=[("KDim", k), ("Bits", bits)],
            grid=(n * k * bits // 32, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n, k * bits // 32)],
            output_dtypes=[mx.uint32],
        )[0]
        ref = mx.dequantize(packed, scale, bias, group_size=32, bits=bits)
        bad = int(mx.sum(ref != dense).item())
        if bad:
            raise ValueError(f"{name}: affine {bits}-bit conversion changed {bad} weight values")
        rep[bits] = packed
    mx.eval(xs, dense, scale, bias, rep)

    def run(mode, x):
        if mode == "window":
            return kernel(
                inputs=[x, w, scales],
                template=[("InputT", dtype), ("Rows", rows), ("KDim", k), ("NDim", n)],
                grid=(n // 2 * 32, 1, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(rows, n)],
                output_dtypes=[dtype],
            )[0]
        if mode == "dense":
            return x @ dense.T
        if mode == "stock":
            return mx.quantized_matmul(
                x, w, scales, transpose=True, group_size=32, bits=4, mode="mxfp4"
            )
        bits = int(mode[1:])
        return mx.quantized_matmul(
            x, rep[bits], scale, bias, transpose=True, group_size=32, bits=bits
        )

    modes = ("window", "stock", "a5", "a8", "dense")
    times = {v: [] for v in modes}
    for i in range(5 + repeats):
        x = xs[i % len(xs)]
        j = i % len(modes)
        for m in modes[j:] + modes[:j]:
            begin = time.perf_counter_ns()
            mx.eval(run(m, x))
            if i >= 5:
                times[m].append((time.perf_counter_ns() - begin) / 1e6)
    reference = mx.stack([run("window", x) for x in xs])
    report = {}
    for m in modes:
        res = mx.stack([run(m, x) for x in xs])
        diff = mx.abs(reference.astype(mx.float32) - res.astype(mx.float32))
        report[m] = dict(
            ms=statistics.median(times[m]),
            max_error=mx.max(diff).item(),
            different=int(mx.sum(diff != 0).item()),
        )
    return dict(results=report, dense_values=n * k, dequant_value_mismatches=0, k=k, n=n, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()
    kernels = make_kernels(
        Path(__file__).resolve().parents[3] / "crates/ax-engine-mlx/src/model/shared/verify_qmm.rs"
    )
    mx.random.seed(args.seed)
    results = {}
    for shape, weights in projections(args.pack).items():
        for width in (4, 8):
            name = f"{shape}-{width}"
            results[name] = measure(name, weights, kernels[2, 2], width, 25)
            print(
                name,
                {m: round(v["ms"], 3) for m, v in results[name]["results"].items()},
                flush=True,
            )
    args.output.write_text(json.dumps(results, indent=2) + "\n")
