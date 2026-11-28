#!/usr/bin/env python3
"""Calibrate AX Draft output bias using first-row predictions on MLX teacher data."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from safetensors.numpy import save_file

from replay_pair_routing import draft_logits, load_draft, read_lines


def calibrate(logits, labels):
    offset = np.zeros(logits.shape[-1], dtype=np.float32)
    momentum = np.zeros_like(offset)
    variance = np.zeros_like(offset)
    rng = np.random.default_rng(20261128)
    for step in range(1, 201):
        indexes = rng.integers(len(labels), size=512)
        scores = logits[indexes] + offset
        scores -= scores.max(axis=-1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        probabilities[np.arange(len(indexes)), labels[indexes]] -= 1.0
        gradient = probabilities.mean(axis=0) + 10.0 * offset / len(offset)
        momentum = 0.9 * momentum + 0.1 * gradient
        variance = 0.999 * variance + 0.001 * gradient * gradient
        average = momentum / (1.0 - 0.9**step)
        scale = np.sqrt(variance / (1.0 - 0.999**step)) + 1e-8
        offset -= 0.01 * average / scale
    return offset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude-prompts", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory already exists")

    config, weights = load_draft(args.checkpoint)
    vocabulary = config["vocabulary"]
    classes = {token: index for index, token in enumerate(vocabulary)}
    trained = json.loads((args.checkpoint / "training.json").read_text())
    excluded = set(trained["holdout_prompts"])
    for prompts in args.exclude_prompts:
        excluded.update(row["id"] for row in read_lines(prompts))

    metadata = json.loads((args.recording / "metadata.json").read_text())
    if (
        metadata["version"] != 1
        or metadata.get("tap_layers")
        or metadata["hidden_size"] != config["hidden_size"]
        or metadata["vocab_size"] != config["target_vocab_size"]
    ):
        parser.error("teacher and draft feature layouts differ")
    state_path = args.recording / "states.f32"
    shape = (metadata["rows"], metadata["hidden_size"])
    if state_path.stat().st_size != shape[0] * shape[1] * 4:
        parser.error("teacher hidden-state file has unexpected size")
    states = np.memmap(state_path, dtype="<f4", mode="r", shape=shape)

    anchors, labels, indexes, ids = [], [], [], []
    end = 0
    for record in read_lines(args.recording / "sequences.jsonl"):
        if record["row"] != end:
            parser.error("teacher recording has invalid row offsets")
        tokens = record["tokens"]
        end += len(tokens)
        if record["id"] in excluded:
            continue
        ids.append(record["id"])
        for index, (anchor, target) in enumerate(zip(tokens[:-1], tokens[1:], strict=True)):
            if target in classes:
                anchors.append(anchor)
                labels.append(classes[target])
                indexes.append(record["row"] + index)
    if end != shape[0] or len(set(ids)) != len(ids) or not labels:
        parser.error("invalid training rows or empty calibration split")

    logits = np.concatenate(list(draft_logits(states[indexes], anchors, vocabulary, weights)))
    offset = calibrate(logits, np.asarray(labels))
    weights["output.bias"] = weights["output.bias"] + offset
    args.output.mkdir()
    copyfile(args.checkpoint / "config.json", args.output / "config.json")
    save_file(weights, args.output / "model.safetensors")
    training = {
        "steps": 200,
        "batch_size": 512,
        "seed": 20261128,
        "regularization": 10.0,
        "training_examples": len(labels),
        "training_ids": ids,
        "bias_min": float(offset.min()),
        "bias_max": float(offset.max()),
    }
    (args.output / "training.json").write_text(json.dumps(training, indent=2) + "\n")


if __name__ == "__main__":
    main()
