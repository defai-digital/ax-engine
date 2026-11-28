"""Replay individual proposal-depth improvements on the resident hybrid draft."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from probe_resident_mtp_tail import MtpTail
from train_resident_adapter import normalized, quantized_head, read_scope, readout, rows, statistics


def ranks(hidden, gold, packed):
    result = []
    for start in range(0, len(gold), 32):
        scores = readout(hidden[start : start + 32], packed)
        ids = mx.array(gold[start : start + 32], dtype=mx.int32)[:, None]
        truth = mx.take_along_axis(scores, ids, axis=-1)
        # Match argmax's first-index tie rule, including on quantized logits.
        ahead = (scores > truth) | ((scores == truth) & (mx.arange(scores.shape[-1]) < ids))
        result.append(np.asarray(mx.sum(ahead, axis=-1)))
    return np.concatenate(result) if result else np.empty(0, dtype=np.int32)


def proposal_ranks(model, mtp, packed, weights, capture, prompts, dataset, scorer=ranks):
    prompt_map = {r["id"]: r["input_ids"] for r in rows(prompts)}
    offset = 0
    for row, length in zip(rows(capture / "sequences.jsonl"), dataset["lengths"], strict=True):
        prompt = prompt_map[row["id"]]
        tokens = row["tokens"][: length + 1]
        gold = dataset["targets"][offset : offset + length]
        small = dataset["x"][offset : offset + length]
        history = dataset["history"][offset : offset + length]
        offset += length
        if not length:
            yield np.empty((3, 0), dtype=np.int32)
            continue
        local = normalized(small) @ weights["hidden"]
        target = normalized(history) @ weights["target"]
        rank = np.full((3, length), -1, dtype=np.int32)
        for depth in range(min(2, length)):
            context = target[: length - depth] * weights["depth"][depth]
            delta = (local[depth:] + context) @ weights["project"]
            corrected = (small[depth:].astype(mx.float32) + delta).astype(mx.float16)
            rank[depth, depth:] = scorer(corrected, gold[depth:], packed)
        if length > 2:
            source = mx.array([prompt + tokens], dtype=mx.int32)
            backbone = model.model(source[:, :-1]).astype(mx.float16)
            hidden, _, _ = mtp.teacher(backbone, source[:, 1:])
            tail = hidden[0, len(prompt) + 1 : -1]
            assert len(tail) == length - 2
            rank[2, 2:] = scorer(tail, gold[2:], packed)
        yield rank


def evaluate(model, mtp, packed, weights, capture, prompts, teacher):
    dataset = read_scope(capture, prompts, teacher)
    ranks_by_request = proposal_ranks(model, mtp, packed, weights, capture, prompts, dataset)
    rank = np.concatenate(list(ranks_by_request), axis=1)
    arms = {"baseline": (1, 1, 1)}
    for depth in range(3):
        for key, limit in (("top4", 4), ("perfect", np.iinfo(np.int32).max)):
            limits = [1] * 3
            limits[depth] = limit
            arms[f"{key}_depth_{depth + 1}"] = limits
    arms["top4_all"] = (4, 4, 4)
    arms["perfect_all"] = (np.iinfo(np.int32).max,) * 3
    result = {}
    for name, limits in arms.items():
        hit = (rank >= 0) & (rank < np.asarray(limits)[:, None])
        picks = np.where(hit, dataset["targets"], -1)
        result[name] = statistics(dataset, picks)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("captures", type=Path)
    for name in ("fresh", "later"):
        parser.add_argument(
            f"--{name}", nargs=2, required=True, type=Path, metavar=("PROMPTS", "TEACHER")
        )
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    model = load(str(args.pack))[0].language_model
    mtp = MtpTail(model, args.pack / "mtp.safetensors")
    packed = quantized_head(args.pack)
    weights = mx.load(str(args.adapter))
    print(
        json.dumps(
            {
                name: evaluate(
                    model,
                    mtp,
                    packed,
                    weights,
                    args.captures / f"{name}-small",
                    *getattr(args, name),
                )
                for name in ("fresh", "later")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
