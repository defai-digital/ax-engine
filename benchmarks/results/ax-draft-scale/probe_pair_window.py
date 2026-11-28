#!/usr/bin/env python3
"""Screen AX's MXFP4 verifier kernel for two input rows using real layer weights."""

import argparse
import itertools
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx


def projections(pack):
    index = json.loads((pack / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}

    def tensors(name):
        values = []
        for suffix in ("weight", "scales"):
            key = f"language_model.model.layers.0.{name}.{suffix}"
            file = index[key]
            if file not in shards:
                shards[file] = mx.load(str(pack / file))
            values.append(shards[file][key])
        return tuple(values)

    def packed(first, second):
        return tuple(
            mx.concatenate([a, b], axis=0)
            for a, b in zip(tensors(first), tensors(second), strict=True)
        )

    return {
        "ffn_gate_up": packed("mlp.gate_proj", "mlp.up_proj"),
        "ffn_down": tensors("mlp.down_proj"),
        "gdn_qkvz": packed("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
        "gdn_output": tensors("linear_attn.out_proj"),
    }


def make_kernels(kernel_file):
    source = kernel_file.read_text()

    def extract(tag):
        marker = f'const VERIFY_QMM_MXFP4_WINDOW_{tag}: &str = r#"'
        return source.split(marker, 1)[1].split('"#;', 1)[0]

    header, code = extract("HEADER"), extract("SOURCE")
    group_marker = "constexpr int SimdGroups = 2;"
    result_marker = "constexpr int Results = 2;"
    if code.count(group_marker) != 1 or code.count(result_marker) != 1:
        raise ValueError("MXFP4 window kernel no longer has the expected tiling literals")
    return {
        (groups, cols): mx.fast.metal_kernel(
            name=f"ax_pair_window_g{groups}c{cols}",
            input_names=["x", "weight", "scales"],
            output_names=["out"],
            source=code.replace(group_marker, f"constexpr int SimdGroups = {groups};").replace(
                result_marker, f"constexpr int Results = {cols};"
            ),
            header=header,
        )
        for groups, cols in itertools.product((1, 2, 4, 8), repeat=2)
    }


def measure(kernels, weights, dtype, samples, repeats):
    weight, scales = weights
    n, packed_k = weight.shape
    k = packed_k * 8
    if k % 256 or scales.shape != (n, k // 32):
        raise ValueError("unexpected MXFP4 input or scale dimensions")
    inputs = [mx.random.normal((2, k)).astype(dtype) for _ in range(samples)]
    mx.eval(weight, scales, *inputs)
    layouts = {f"g{g}c{c}": (g, c, fn) for (g, c), fn in kernels.items() if n % (g * c) == 0}

    def stock(x):
        return mx.quantized_matmul(
            x, weight, scales, transpose=True, group_size=32, bits=4, mode="mxfp4"
        )

    def run(name, x):
        if name == "stock":
            return stock(x)
        groups, cols, kernel = layouts[name]
        return kernel(
            inputs=[x, weight, scales],
            template=[("InputT", dtype), ("Rows", 2), ("KDim", k), ("NDim", n)],
            grid=(n // cols * 32, 1, 1), threadgroup=(groups * 32, 1, 1),
            output_shapes=[(2, n)], output_dtypes=[dtype],
        )[0]

    modes = ["stock", *layouts]
    times = {mode: [] for mode in modes}
    for trial in range(repeats + 5):
        x = inputs[trial % samples]
        shift = trial % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            start = time.perf_counter_ns()
            mx.eval(run(mode, x))
            if trial >= 5:
                times[mode].append((time.perf_counter_ns() - start) / 1e6)
    scores = {}
    for mode, values in times.items():
        scores[mode] = {"median_ms": statistics.median(values)}
        if len(values) > 1:
            low, _, high = statistics.quantiles(values, method="inclusive")
            scores[mode]["iqr_ms"] = high - low
    expected = mx.stack([stock(x) for x in inputs])
    mx.eval(expected)
    for mode, report in scores.items():
        actual = mx.stack([run(mode, x) for x in inputs])
        delta = mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))
        report["different_bits"] = int(
            mx.sum(actual.view(mx.uint16) != expected.view(mx.uint16)).item()
        )
        report["max_abs_error"] = float(mx.max(delta).item())
    return {"input": k, "output": n, "compared_values": samples * 2 * n, "modes": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--seed", type=int, default=81)
    parser.add_argument("--repeats", type=int, default=40)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    kernel_file = (
        Path(__file__).resolve().parents[3] / "crates/ax-engine-mlx/src/model/shared/verify_qmm.rs"
    )
    kernels = make_kernels(kernel_file)
    matrices = projections(args.pack)
    mx.random.seed(args.seed)
    output = {}
    for dtype in (mx.float16, mx.bfloat16):
        output[str(dtype)] = {
            name: measure(kernels, weights, dtype, 6, args.repeats)
            for name, weights in matrices.items()
        }
    print(json.dumps({"seed": args.seed, "repeats": args.repeats, "results": output}, indent=2))


if __name__ == "__main__":
    main()
