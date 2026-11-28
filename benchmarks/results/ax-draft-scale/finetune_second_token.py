#!/usr/bin/env python3
"""Fine-tune the second AX Draft token while preserving the first-token scorer."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from finetune_pair_ranker import pair_features, training_rows
from replay_pair_routing import load_draft, read_lines
from safetensors.numpy import load_file, save_file

CONDITIONAL_WEIGHTS = "offline-conditional.safetensors"
CONDITIONAL_TENSORS = (
    "second_context_down.weight",
    "second_parent_gate.weight",
    "second_context_up.weight",
)


def load_second_token_replay(checkpoint):
    path = checkpoint / CONDITIONAL_WEIGHTS
    if not path.is_file():
        return load_draft(checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    weights = load_file(path)
    if config["version"] != 3 or config.get("tap_layers"):
        raise ValueError("conditional replay requires a final-hidden v3 base")
    if not all(name in weights for name in CONDITIONAL_TENSORS):
        raise ValueError("missing conditional adapter tensors")
    return config, weights


def depth_logits(depth, gate, shared, depth_features, weights):
    adapted = (depth_features * gate) @ weights["depth_up.weight"].T
    queries = nn.silu(shared + depth + adapted)
    return queries @ weights["output.weight"].T + weights["output.bias"]


def second_logits(parameters, shared, depth_features, parents, weights, rank_scale):
    if "second_context_up.weight" in parameters:
        parent = parameters["parent.weight"][parents]
        features = nn.silu(shared @ parameters["second_context_down.weight"].T)
        gate = parent @ parameters["second_parent_gate.weight"].T
        shared = shared + (features * gate) @ parameters["second_context_up.weight"].T
    scores = depth_logits(parameters["depth"], parameters["gate"], shared, depth_features, weights)
    return scores + (parameters["parent.weight"][parents] @ parameters["child"].T) * rank_scale


def second_parameters(weights):
    parameters = {
        "depth": weights["depth"][1],
        "gate": weights["depth_gate"][1],
        "parent.weight": weights["parent.weight"],
        "child": weights["child"],
    }
    parameters.update((name, weights[name]) for name in CONDITIONAL_TENSORS if name in weights)
    return parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude-prompts", nargs="+", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--conditional-width", type=int, default=0)
    parser.add_argument(
        "--committed-parent", action="store_true",
        help="train with every recorded parent because it is already verified before prediction",
    )
    args = parser.parse_args()
    if args.steps < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("steps and learning rate must be positive and finite")
    if args.output.exists():
        parser.error("output directory already exists")
    if args.conditional_width < 0:
        parser.error("conditional width must be nonnegative")

    config, stored = load_draft(args.checkpoint)
    training_before = json.loads((args.checkpoint / "training.json").read_text())
    excluded = set(training_before["holdout_prompts"])
    for prompts in args.exclude_prompts:
        excluded.update(row["id"] for row in read_lines(prompts))
    hidden, anchors, labels, layout_ids = training_rows(args.recording, config, excluded, depth=2)
    weights = {name: mx.array(value) for name, value in stored.items()}
    shared, depth_features = pair_features(weights, hidden, anchors)
    mx.eval(shared, depth_features)

    if args.committed_parent:
        reachable = np.arange(labels.shape[0])
    else:
        # A speculative second token can only follow a correct first draft.
        hits = []
        for start in range(0, labels.shape[0], 256):
            stop = min(start + 256, labels.shape[0])
            first = depth_logits(
                weights["depth"][0],
                weights["depth_gate"][0],
                shared[start:stop],
                depth_features[start:stop],
                weights,
            )
            hit = mx.argmax(first, axis=-1) == labels[start:stop, 0]
            hits.extend((start + np.flatnonzero(np.array(hit))).tolist())
        reachable = np.asarray(hits)
    if not reachable.size:
        raise ValueError("no reachable second-token training labels")

    parameters = second_parameters(weights)
    if args.conditional_width:
        if "second_context_up.weight" in parameters:
            parser.error("the checkpoint already has a conditional adapter")
        width = args.conditional_width
        mx.random.seed(args.seed)
        parameters.update(
            {
                "second_context_down.weight": mx.random.normal((width, config["width"]))
                / np.sqrt(config["width"]),
                "second_parent_gate.weight": mx.random.normal((width, config["rank"]))
                / np.sqrt(config["rank"]),
                "second_context_up.weight": mx.zeros((config["width"], width)),
            }
        )
    initial = dict(parameters)
    rank_scale = config["rank"] ** -0.5
    optimizer = optim.AdamW(learning_rate=args.learning_rate, weight_decay=0.0)
    optimizer.init(parameters)
    output_weights = {
        name: weights[name] for name in ("depth_up.weight", "output.weight", "output.bias")
    }

    def loss(parameters, initial, output_weights, shared, depth_features, labels):
        logits = second_logits(
            parameters, shared, depth_features, labels[:, 0], output_weights, rank_scale
        )
        penalty = sum(
            mx.mean(mx.square(value - initial[name])) for name, value in parameters.items()
        )
        return nn.losses.cross_entropy(logits, labels[:, 1], reduction="mean") + 0.1 * penalty

    value_and_grad = mx.value_and_grad(loss)

    def train_step(parameters, initial, output_weights, shared, depth_features, labels):
        objective, gradient = value_and_grad(
            parameters, initial, output_weights, shared, depth_features, labels
        )
        gradient, _ = optim.clip_grad_norm(gradient, max_norm=1.0)
        return objective, optimizer.apply_gradients(gradient, parameters)

    compiled_step = mx.compile(train_step, inputs=optimizer.state, outputs=optimizer.state)
    rng = np.random.default_rng(args.seed)
    batch_size = 128
    losses = []
    for _ in range(args.steps):
        rows = mx.array(rng.choice(reachable, batch_size).astype(np.int32))
        value, parameters = compiled_step(
            parameters, initial, output_weights, shared[rows], depth_features[rows], labels[rows]
        )
        mx.eval(value, parameters, optimizer.state)
        losses.append(float(value.item()))
    if not np.isfinite(losses).all():
        raise ValueError("fine-tuning produced a nonfinite loss")

    stored["depth"][1] = np.array(parameters["depth"])
    stored["depth_gate"][1] = np.array(parameters["gate"])
    for name in ("parent.weight", "child"):
        stored[name] = np.ascontiguousarray(np.array(parameters[name]))
    for name in CONDITIONAL_TENSORS:
        if name in parameters:
            stored[name] = np.ascontiguousarray(np.array(parameters[name]))
    args.output.mkdir()
    (args.output / "config.json").write_bytes((args.checkpoint / "config.json").read_bytes())
    filename = CONDITIONAL_WEIGHTS if args.conditional_width else "model.safetensors"
    save_file(stored, args.output / filename)
    report = {
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": batch_size,
        "learning_rate": args.learning_rate,
        "conditional_width": args.conditional_width,
        "in_shortlist_samples": labels.shape[0],
        "reachable_samples": len(reachable),
        "eligible_prompt_ids": layout_ids,
        "holdout_prompts": sorted(excluded),
        "first_batch_loss": losses[0],
        "mean_last_50_loss": float(np.mean(losses[-50:])),
    }
    if args.committed_parent:
        report["committed_parent"] = True
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"eligible_prompt_ids", "holdout_prompts"}}
        )
    )


if __name__ == "__main__":
    main()
