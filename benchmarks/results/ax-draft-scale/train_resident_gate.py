"""Predict verified tokens per resident round from prompt tokens before prefill."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from probe_hybrid_depth import proposal_ranks
from probe_resident_mtp_tail import MtpTail
from train_resident_adapter import (
    calibration_mask,
    quantized_head,
    read_scope,
    readout,
    rows,
    statistics,
)


def features(tokens):
    if not tokens:
        raise ValueError("expected nonempty prompt tokens")

    def normalized_counts(ids):
        counts = np.bincount(np.asarray(ids, dtype=np.int64) % 4096, minlength=4096)
        return np.sqrt(counts) / np.sqrt(len(ids))

    return np.concatenate([normalized_counts(tokens), normalized_counts(tokens[-32:])])


def fit(x, y, regularizer):
    center = x.mean(axis=0)
    centered = x - center
    gram = centered @ centered.T
    weights = centered.T @ np.linalg.solve(gram + regularizer * np.eye(len(x)), y - y.mean())
    return weights, y.mean() - center @ weights


def missed_top_one(hidden, gold, packed):
    return np.concatenate(
        [
            np.asarray(mx.argmax(readout(hidden[i : i + 32], packed), axis=-1)) != gold[i : i + 32]
            for i in range(0, len(gold), 32)
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("capture", type=Path, help="resident token and hidden capture directory")
    parser.add_argument("pack", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    mx.set_default_device(mx.gpu)
    prompts_path = args.teacher / "prompts.jsonl"
    dataset = read_scope(args.capture, prompts_path, args.teacher)
    model = load(str(args.pack))[0].language_model
    mtp = MtpTail(model, args.pack / "mtp.safetensors")
    weights = mx.load(str(args.adapter))
    ranked = proposal_ranks(
        model,
        mtp,
        quantized_head(args.pack),
        weights,
        args.capture,
        prompts_path,
        dataset,
        missed_top_one,
    )
    names, yields = [], []
    offset = 0
    for name, rank in zip(dataset["names"], ranked, strict=True):
        length = rank.shape[1]
        gold = dataset["targets"][offset : offset + length]
        offset += length
        if not length:
            continue
        picks = np.where(rank == 0, gold, -1)
        metrics = statistics({"targets": gold, "lengths": [length]}, picks)
        names.append(name)
        yields.append(length / metrics["rounds"])
    prompts = {row["id"]: row["input_ids"] for row in rows(prompts_path)}
    x = np.stack([features(prompts[name]) for name in names])
    y = np.array(yields)
    dev, _ = calibration_mask(np.array(names))
    # Keep the one-sided error calibration separate from the ridge selection.
    ordered = sorted(np.flatnonzero(dev), key=lambda i: hashlib.sha256(names[i].encode()).digest())
    tuning = ordered[::2]
    calibration = ordered[1::2]
    if len(calibration) < 10:
        raise ValueError("too few calibration requests for the 90% lower yield bound")
    trials = []
    for regularizer in (0.01, 0.1, 1.0, 10.0):
        w, bias = fit(x[~dev], y[~dev], regularizer)
        error = np.mean(np.abs(x[tuning] @ w + bias - y[tuning]))
        trials.append((error, regularizer, w, bias))
    error, regularizer, w, bias = min(trials, key=lambda item: item[0])
    # Charge a one-sided prediction error before admitting the more expensive path.
    residuals = np.sort(x[calibration] @ w + bias - y[calibration])
    rank = math.ceil((len(calibration) + 1) * 0.9)
    allowance = max(0.0, residuals[rank - 1])
    # Historical direct/pair baseline and resident round cost, with a 10% reserve.
    threshold = 35.7 * 0.059 * 1.1
    mx.save_safetensors(
        str(args.output),
        {
            "weight": mx.array(w.astype(np.float32)),
            "offset": mx.array([bias - threshold - allowance], dtype=mx.float32),
        },
    )
    print(
        json.dumps(
            {
                "train": int((~dev).sum()),
                "tuning_requests": len(tuning),
                "calibration_requests": len(calibration),
                "overprediction_allowance": allowance,
                "tuning_mae": error,
                "regularizer": regularizer,
                "threshold": threshold,
                "baseline_tuning_mae": np.abs(y[tuning] - y[~dev].mean()).mean(),
                "development_routed": int(np.sum(x[dev] @ w + bias - allowance >= threshold)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
