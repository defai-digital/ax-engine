"""MXFP4 quantized matmul error vs a float64 reference at Qwen 3.8 27B shapes.

usage: qmm_shapes.py <out.json>
Same seeds on every runtime; reports max/mean abs error and an output digest.
"""
import hashlib
import json
import sys

import mlx.core as mx
import numpy as np

SHAPES = [(5120, 17408), (17408, 5120), (5120, 5120)]
ROWS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64]
out = {"mlx": mx.__version__, "device": mx.device_info()["device_name"], "cases": []}
for k, n in SHAPES:
    rng = np.random.default_rng(k * 31 + n)
    w = (rng.standard_normal((n, k)) * 0.02).astype(np.float32)
    wq, scales = mx.quantize(mx.array(w, dtype=mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
    w_deq = np.array(
        mx.dequantize(wq, scales, group_size=32, bits=4, mode="mxfp4").astype(mx.float32)
    ).astype(np.float64)
    for rows in ROWS:
        x = rng.standard_normal((rows, k)).astype(np.float32)
        xb = mx.array(x, dtype=mx.bfloat16)
        y = mx.quantized_matmul(xb, wq, scales, transpose=True, group_size=32, bits=4, mode="mxfp4")
        y32 = np.array(y.astype(mx.float32))
        ref = np.array(xb.astype(mx.float32)).astype(np.float64) @ w_deq.T
        err = np.abs(y32.astype(np.float64) - ref)
        out["cases"].append({
            "k": k, "n": n, "rows": rows,
            "max_abs_error": float(err.max()),
            "mean_abs_error": float(err.mean()),
            "ref_abs_mean": float(np.abs(ref).mean()),
            "digest": hashlib.sha256(y32.tobytes()).hexdigest()[:16],
        })
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("ok", out["mlx"], out["device"], len(out["cases"]))
