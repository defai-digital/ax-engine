"""Measure small-model readout precision on canonical teacher feature rows."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import numpy as np
from mlx_lm import load
from train_block_continuation import first_eos_end


def eval_group(source, variants):
    meta = json.loads((source / "metadata.json").read_text())
    states = np.memmap(
        source / "hidden.f16", mode="r", dtype="<f2", shape=(meta["rows"], meta["hidden_size"])
    )
    hits = {k: [] for k in variants}
    stable = {k: 0 for k in variants}
    for line in (source / "sequences.jsonl").read_text().splitlines():
        row = json.loads(line)
        tokens = row["tokens"][: first_eos_end(row["tokens"])]
        count = len(tokens) - 1
        x = mx.array(np.array(states[row["start"] : row["start"] + count]))
        picks = {}
        for label, fn in variants.items():
            picks[label] = np.array(
                [
                    t
                    for i in range(0, count, 32)
                    for t in mx.argmax(fn(x[i : i + 32]), axis=-1).tolist()
                ]
            )
            hits[label].append(picks[label] == tokens[1:])
            stable[label] += int(np.sum(picks[label] == picks["affine8"]))
    samples = mx.array(np.array(states[:64]))
    timing = {k: [] for k in variants}
    labels = list(variants)
    for i in range(64):
        x = samples[i : i + 1]
        mx.eval(x)
        for label in labels[i % len(labels) :] + labels[: i % len(labels)]:
            start = perf_counter_ns()
            mx.eval(mx.argmax(variants[label](x), axis=-1))
            if i >= 8:
                timing[label].append((perf_counter_ns() - start) / 1e6)
    return {
        k: {
            "top1": sum(int(h.sum()) for h in rows),
            "same_token_as_8bit": stable[k],
            "positions": sum(len(h) for h in rows),
            "head_ms": median(timing[k]),
            "prefix_hits": {
                i: sum(
                    int(np.sum(np.convolve(h, np.ones(i, dtype=int), mode="valid") == i))
                    for h in rows
                    if len(h) >= i
                )
                for i in (2, 3, 4, 6)
            },
        }
        for k, rows in hits.items()
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare full-vocabulary resident readout precision"
    )
    parser.add_argument("small_pack", type=Path)
    parser.add_argument("hidden_root", type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    text = load(str(args.small_pack))[0].language_model
    if not text.args.tie_word_embeddings:
        raise ValueError("expected the resident benchmark pack with tied embeddings")
    head = text.model.embed_tokens
    dense = mx.dequantize(
        head.weight, head.scales, head.biases, group_size=head.group_size, bits=head.bits
    ).astype(mx.float16)
    variants = {"affine8": head.as_linear}
    for bits, group, mode in ((4, 64, "affine"), (6, 64, "affine"), (4, 32, "mxfp4")):
        w, *aux = mx.quantize(dense, group_size=group, bits=bits, mode=mode)
        mx.eval(w, *aux)
        variants[f"affine{bits}" if mode == "affine" else mode] = (
            lambda x, w=w, aux=aux, group=group, bits=bits, mode=mode: mx.quantized_matmul(
                x, w, *aux, transpose=True, group_size=group, bits=bits, mode=mode
            )
        )
    print(
        json.dumps(
            {g: eval_group(args.hidden_root / f"{g}-small", variants) for g in ("fresh", "later")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
