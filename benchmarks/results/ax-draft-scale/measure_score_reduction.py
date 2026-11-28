#!/usr/bin/env python3
"""Check and time a fused AX Draft verifier reduction on MLX Metal."""

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

WIDTH = 248_320
CHUNKS = (256, 512, 1024, 2048, 4096)
DTYPES = (mx.float16, mx.bfloat16, mx.float32)


def mlxscores(logits):
    predicted = mx.argmax(logits, axis=-1)
    best = mx.expand_dims(predicted, -1)
    masked = mx.where(
        mx.arange(logits.shape[1], dtype=mx.uint32) == best,
        mx.array(-np.inf, dtype=logits.dtype),
        logits,
    )
    runner_up = mx.max(masked, axis=-1, keepdims=True)
    top = mx.concatenate([mx.take_along_axis(logits, best, axis=-1), runner_up], axis=-1)
    return predicted, top.astype(mx.float32)


def build_reduction(shaders):
    partial = mx.fast.metal_kernel(
        name="ax_draft_score_partial", input_names=["logits"],
        output_names=["partial", "suspect", "indices"],
        source=(shaders / "score_partial.metal").read_text(),
    )
    finish = mx.fast.metal_kernel(
        name="ax_draft_score_finish", input_names=["partial", "suspect", "indices"],
        output_names=["pred", "top", "bad"], source=(shaders / "score_finish.metal").read_text(),
    )

    def fused(logits, chunk):
        rows, width = logits.shape
        shards = (width - 1) // chunk + 1
        layout = [("WIDTH", width), ("SHARDS", shards)]
        parts = partial(
            inputs=[logits], template=[("CHUNK", chunk), *layout],
            output_shapes=[(rows, 2 * shards), (rows, shards), (rows, shards)],
            output_dtypes=[mx.float32, mx.uint32, mx.uint32],
            grid=(32 * shards, rows, 1), threadgroup=(128, 1, 1),
        )
        return finish(
            inputs=parts, template=layout,
            output_shapes=[(rows,), (rows, 2), (rows,)],
            output_dtypes=[mx.uint32, mx.float32, mx.uint32],
            grid=(32, rows, 1), threadgroup=(32, 1, 1),
        )

    return fused


def check(fused, samples, dtype):
    scores = np.full((8, WIDTH), -np.inf, dtype=np.float32)
    scores[:, [0, 127, 8192, WIDTH - 1]] = [
        [0, 5, 1, 4.875], [-1, 2, 2, 1], [np.nan, 1, 2, 3], [-np.inf, 1, 2, 3],
        [np.inf, 1, 2, 3], [-np.inf] * 4, [-0.0, +0.0, -1, -2], [0, 2, 1, np.nan],
    ]
    edges = [
        mx.array(scores[offset:offset + 2]).astype(dtype) for offset in range(0, len(scores), 2)
    ]
    for logits in (*samples, *edges):
        pred, top = mlxscores(logits)
        expected_pred, expected_top = np.array(pred), np.array(top)
        expected_suspect = np.isnan(np.array(logits.astype(mx.float32))).any(axis=1)
        for chunk in CHUNKS:
            actual_pred, actual_top, suspect = map(np.array, fused(logits, chunk))
            clean = ~expected_suspect
            np.testing.assert_array_equal(suspect, expected_suspect)
            np.testing.assert_array_equal(actual_pred[clean], expected_pred[clean])
            np.testing.assert_array_equal(actual_top[clean], expected_top[clean])


def time_scores(fused, samples, count):
    modes = (0, *CHUNKS)
    samples_by_mode = {mode: [] for mode in modes}
    for step in range(count):
        logits = samples[step % len(samples)]
        shift = step % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            start = time.perf_counter_ns()
            mx.eval(*(fused(logits, mode) if mode else mlxscores(logits)))
            samples_by_mode[mode].append((time.perf_counter_ns() - start) / 1000)
    return {
        str(mode) if mode else "mlx": statistics.median(times)
        for mode, times in samples_by_mode.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shaders", type=Path, help="directory containing the two score shaders")
    parser.add_argument("--samples", type=int, default=150)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    fused = build_reduction(args.shaders)
    rng = np.random.default_rng(0)
    inputs = [mx.array(rng.standard_normal((2, WIDTH), dtype=np.float32)) for _ in range(6)]
    measurements = {}
    for dtype in DTYPES:
        samples = [logits.astype(dtype) for logits in inputs]
        check(fused, samples, dtype)
        measurements[str(dtype)] = time_scores(fused, samples, args.samples)
    print(json.dumps({
        "rows": 2, "vocabulary": WIDTH, "samples_per_lane": args.samples, "median_us": measurements,
    }, indent=2))


if __name__ == "__main__":
    main()
