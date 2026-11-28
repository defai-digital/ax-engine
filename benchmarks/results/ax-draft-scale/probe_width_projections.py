#!/usr/bin/env python3
"""Measure stock MLX MXFP4 projection cost using layer zero of the pinned 27B pack."""

from pathlib import Path
import json
import statistics as st
import argparse
import time

import mlx.core as mx

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('pack', type=Path)
pack = parser.parse_args().pack
weights = json.loads((pack / "model.safetensors.index.json").read_text())["weight_map"]
tensors_by_shard = {}

def load(name, part):
    key = f"language_model.model.layers.0.{name}.{part}"
    shard = weights[key]
    if shard not in tensors_by_shard:
        tensors_by_shard[shard] = mx.load(str(pack / shard))
    return tensors_by_shard[shard][key]

def projection(name):
    return load(name, "weight"), load(name, "scales")

def packed(a, b):
    return tuple(mx.concatenate((x, y), axis=0) for x, y in zip(projection(a), projection(b), strict=True))

matrices = {
    "ffn_gate_up":[5120, packed("mlp.gate_proj", "mlp.up_proj")],
    "ffn_down":[17408, projection("mlp.down_proj")],
    "gdn_qkvz":[5120, packed("linear_attn.in_proj_qkv", "linear_attn.in_proj_z")],
    "gdn_output":[6144, projection("linear_attn.out_proj")],
}
mx.random.seed(81)

def qmm(x, pair):
    return mx.quantized_matmul(x, *pair, transpose=True, group_size=32, bits=4, mode="mxfp4")

report = {}
for name, (k, pair) in matrices.items():
    x = mx.random.normal((6, k)).astype(mx.bfloat16)
    zeros = mx.zeros((3, k), dtype=mx.bfloat16)
    mx.eval(*pair, x, zeros)
    def run(kind):
        if kind == "split2+1":
            return mx.concatenate((qmm(x[:2], pair), qmm(x[2:3], pair)))
        if isinstance(kind, str):
            n = int(kind[-1])
            return qmm(mx.concatenate((x[:3], zeros[:n-3])), pair)[:3]
        return qmm(x[:kind], pair)
    kinds = [1, 2, 3, 4, 5, "split2+1", "pad4", "pad6"]
    times = {kind: [] for kind in kinds}
    for loop in range(35):
        for index in range(len(kinds)):
            kind = kinds[(index + loop) % len(kinds)]
            start = time.perf_counter()
            y = run(kind)
            mx.eval(y)
            if loop >= 5:
                times[kind].append((time.perf_counter()-start)*1000)
    report[name] = {"in":k, "out":pair[0].shape[0], "ms":{k:st.median(v) for k,v in times.items()}}
    ref = run("split2+1")
    comparisons = {kind: mx.sum(run(kind) != ref) for kind in (3,"pad4","pad6")}
    mx.eval(*comparisons.values())
    report[name]["different_from_split_rows"] = {k:int(v.item()) for k,v in comparisons.items()}
print(json.dumps(report, indent=2))
