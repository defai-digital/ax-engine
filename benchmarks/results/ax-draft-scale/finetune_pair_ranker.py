#!/usr/bin/env python3
"""Warm-start an AX Draft first-token ranker on MLX teacher rows."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from replay_pair_routing import load_draft, ngram_positions, read_lines, read_tap_layers
from safetensors.numpy import save_file


def teacher_recording(recording, config):
    metadata = json.loads((recording / "metadata.json").read_text())
    taps = read_tap_layers(config)
    width = config["hidden_size"]
    shape = (metadata["rows"], width)
    state_path = recording / "states.f32"
    if (
        metadata["version"] != (2 if taps else 1)
        or read_tap_layers(metadata) != taps
        or metadata["hidden_size"] != width
        or metadata["vocab_size"] != config["target_vocab_size"]
        or state_path.stat().st_size != shape[0] * width * 4
    ):
        raise ValueError("teacher recording and draft have incompatible feature layouts")
    states = np.memmap(state_path, dtype="<f4", mode="r", shape=shape)
    seen = set()
    end = 0
    records = read_lines(recording / "sequences.jsonl")
    for record in records:
        tokens = record["tokens"]
        request_id = record["id"]
        if record["row"] != end or request_id in seen:
            raise ValueError("teacher recording has duplicate IDs or invalid row offsets")
        if any(not 0 <= token < metadata["vocab_size"] for token in tokens):
            raise ValueError(f"teacher has an out-of-range token for {request_id}")
        seen.add(request_id)
        end += len(tokens)
    if end != shape[0]:
        raise ValueError("incomplete teacher state index")
    return states, records


def training_rows(
    recording, config, excluded, depth=1, *, outside_shortlist=False, ngram_prompts=None,
    return_indices=False,
):
    if outside_shortlist and depth != 1:
        raise ValueError("outside-shortlist training requires one-token targets")
    if ngram_prompts is not None and depth != 1:
        raise ValueError("n-gram training selection requires one-token targets")
    states, records = teacher_recording(recording, config)
    classes = {token: index for index, token in enumerate(config["vocabulary"])}
    indexes, anchors, labels = [], [], []
    trained = set()
    for record in records:
        request_id, tokens = record["id"], record["tokens"]
        if request_id in excluded:
            continue
        positions = range(len(tokens) - depth)
        if ngram_prompts is not None:
            if request_id not in ngram_prompts:
                raise ValueError(f"missing n-gram training prompt for {request_id}")
            candidates = ngram_positions(ngram_prompts[request_id], tokens)
            positions = (pos for pos, choices in enumerate(candidates) if not choices)
        for pos in positions:
            continuation = tokens[pos + 1 : pos + depth + 1]
            in_shortlist = all(token in classes for token in continuation)
            if in_shortlist != outside_shortlist:
                indexes.append(record["row"] + pos)
                anchors.append(classes.get(tokens[pos], len(classes)))
                labels.append([classes.get(token, -1) for token in continuation])
                trained.add(request_id)
    if not labels:
        raise ValueError("empty training split")
    labels = np.asarray(labels, dtype=np.int32)
    batch = (
        mx.array(states[indexes]),
        mx.array(np.asarray(anchors, dtype=np.int32)),
        mx.array(labels[:, 0] if depth == 1 else labels),
        sorted(trained),
    )
    return (*batch, indexes) if return_indices else batch


def shortlist_teacher_scores(recording, vocabulary, indices, labels):
    metadata = json.loads((recording / "metadata.json").read_text())
    path = recording / "shortlist-next.f32"
    shape = (metadata["rows"], len(vocabulary))
    if (
        metadata.get("shortlist_next_vocabulary") != vocabulary
        or path.stat().st_size != shape[0] * shape[1] * 4
    ):
        raise ValueError("teacher score size or ordered shortlist does not match")
    scores = np.memmap(path, dtype="<f4", mode="r", shape=shape)[indices]
    gold = scores[np.arange(len(indices)), np.asarray(labels)]
    if not np.isfinite(scores).all() or np.any(gold != np.max(scores, axis=-1)):
        raise ValueError("invalid teacher scores or mismatch with the recorded greedy labels")
    return mx.array(scores)


def pair_features(parameters, hidden, anchor, *, feature_blocks=1):
    blocks = hidden.astype(mx.float32).reshape(
        hidden.shape[0], feature_blocks, hidden.shape[-1] // feature_blocks
    )
    normalized = blocks * mx.rsqrt(mx.mean(mx.square(blocks), axis=-1, keepdims=True) + 1e-5)
    normalized = normalized.reshape(hidden.shape)
    context = normalized @ parameters["context.weight"].T + parameters["anchor.weight"][anchor]
    shared = context + nn.silu(context @ parameters["mix.weight"].T + parameters["mix.bias"])
    depth_features = nn.silu(shared @ parameters["depth_down.weight"].T)
    return shared, depth_features


def pair_logits(parameters, hidden, anchor, *, feature_blocks=1):
    shared, depth_features = pair_features(parameters, hidden, anchor, feature_blocks=feature_blocks)
    adapted = (depth_features * parameters["depth_gate"][0]) @ parameters["depth_up.weight"].T
    queries = nn.silu(shared + parameters["depth"][0] + adapted)
    return queries @ parameters["output.weight"].T + parameters["output.bias"]


def hardest_rival_loss(logits, labels, margin):
    gold = mx.take_along_axis(logits, labels[:, None], axis=-1)
    rivals = mx.where(mx.arange(logits.shape[-1]) == labels[:, None], -mx.inf, logits)
    return mx.mean(nn.softplus(mx.max(rivals, axis=-1, keepdims=True) - gold + margin))


def abstention_loss(logits, maximum_margin):
    top = mx.topk(logits, 2, axis=-1)
    gap = mx.abs(top[:, 0] - top[:, 1])
    return mx.mean(nn.relu(gap - maximum_margin))


def routing_cost_loss(logits, labels, margin, temperature, miss_cost):
    """Estimate the reject cost minus acceptance savings on shortlisted labels."""
    gold = mx.take_along_axis(logits, labels[:, None], axis=-1)
    rivals = mx.where(mx.arange(logits.shape[-1]) == labels[:, None], -mx.inf, logits)
    top_rivals = mx.topk(rivals, 2, axis=-1)
    best = mx.max(top_rivals, axis=-1, keepdims=True)
    second = mx.min(top_rivals, axis=-1, keepdims=True)
    hit = mx.sigmoid((gold - best - margin) / temperature)
    miss = mx.sigmoid((best - mx.maximum(gold, second) - margin) / temperature)
    return mx.mean(miss_cost * miss - hit)


def routing_outside_loss(logits, margin, temperature, miss_cost):
    """Every attempted proposal is wrong when the gold token is off-list."""
    top = mx.topk(logits, 2, axis=-1)
    gap = mx.abs(top[:, 0] - top[:, 1])
    return miss_cost * mx.mean(mx.sigmoid((gap - margin) / temperature))


def add_teacher_taps(config, weights, recording):
    metadata = json.loads((recording / "metadata.json").read_text())
    taps = read_tap_layers(metadata)
    if read_tap_layers(config) or not taps:
        raise ValueError("tap warm-start requires a final-hidden draft and a tapped recording")
    old_width = config["hidden_size"]
    extra = old_width * len(taps)
    if metadata["version"] != 2 or metadata["hidden_size"] != old_width + extra:
        raise ValueError("tapped recording must retain the source final feature width")
    # Keep the original projection on the final block at initialization.
    context = np.pad(weights["context.weight"], ((0, 0), (extra, 0)))
    expanded = {**weights, "context.weight": context}
    return {**config, "tap_layers": taps, "hidden_size": old_width + extra}, expanded


def expand_ranker_width(config, weights, width, seed):
    old = config["width"]
    if width <= old:
        raise ValueError("expanded width must exceed the source width")
    extra = width - old
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    axes = {
        "context.weight": ((0, extra), (0, 0)),
        "anchor.weight": ((0, 0), (0, extra)),
        "mix.weight": ((0, extra), (0, extra)),
        "mix.bias": ((0, extra),),
        "depth": ((0, 0), (0, extra)),
        "depth_down.weight": ((0, 0), (0, extra)),
        "depth_up.weight": ((0, extra), (0, 0)),
        "output.weight": ((0, 0), (0, extra)),
    }
    expanded = {**weights, **{key: np.pad(weights[key], pad) for key, pad in axes.items()}}
    hidden = config["hidden_size"]
    expanded["context.weight"][old:] = (
        rng.standard_normal((extra, hidden), dtype=np.float32) / np.sqrt(hidden)
    )
    expanded["mix.weight"][old:, old:] = (
        rng.standard_normal((extra, extra), dtype=np.float32) / np.sqrt(extra)
    )
    # New features start active, with zero connections back into old
    # channels and logits. This gives the new output columns a gradient.
    return {**config, "width": width}, expanded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude-prompts", nargs="+", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rival-weight", type=float, default=0.0)
    parser.add_argument("--rival-margin", type=float, default=1.0)
    parser.add_argument(
        "--distillation-weight", type=float, default=0.0,
        help="mix the existing objective with the recorded shortlist logit distribution",
    )
    parser.add_argument("--distillation-temperature", type=float, default=2.0)
    parser.add_argument(
        "--routing-cost-weight", type=float, default=0.0,
        help="optimize a smooth approximation of savings at the inference proposal margin",
    )
    parser.add_argument("--routing-miss-cost", type=float, default=0.30)
    parser.add_argument("--routing-temperature", type=float, default=0.5)
    parser.add_argument(
        "--routing-include-outside", action="store_true",
        help="include outside-shortlist rows at their prevalence in the training split",
    )
    parser.add_argument(
        "--tap-warm-start", action="store_true",
        help="initialize context columns for the intermediate layers in the teacher recording",
    )
    parser.add_argument(
        "--expand-width", type=int,
        help="add trainable channels while preserving the source scorer at initialization",
    )
    parser.add_argument(
        "--abstention-weight", type=float, default=0.0,
        help="penalize confident proposals when the teacher token is outside the shortlist",
    )
    parser.add_argument(
        "--ngram-training-prompts", type=Path, nargs="+",
        help="use only rows without a request-local n-gram candidate on the teacher prefix",
    )
    args = parser.parse_args()
    if args.steps < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("steps and learning rate must be positive and finite")
    if args.output.exists():
        parser.error("output directory already exists")
    if not 0.0 <= args.rival_weight <= 1.0:
        parser.error("rival weight must be in [0, 1]")
    if not np.isfinite(args.rival_margin) or args.rival_margin < 0:
        parser.error("rival margin must be finite and nonnegative")
    if not 0.0 <= args.distillation_weight <= 1.0:
        parser.error("distillation weight must be in [0, 1]")
    if not np.isfinite(args.distillation_temperature) or args.distillation_temperature <= 0:
        parser.error("distillation temperature must be positive and finite")
    if not np.isfinite(args.routing_cost_weight) or args.routing_cost_weight < 0:
        parser.error("routing cost weight must be finite and nonnegative")
    if not np.isfinite(args.routing_miss_cost) or args.routing_miss_cost < 0:
        parser.error("routing miss cost must be finite and nonnegative")
    if not np.isfinite(args.routing_temperature) or args.routing_temperature <= 0:
        parser.error("routing temperature must be positive and finite")
    if args.routing_include_outside and not args.routing_cost_weight:
        parser.error("--routing-include-outside requires a positive routing cost weight")
    if not np.isfinite(args.abstention_weight) or args.abstention_weight < 0:
        parser.error("abstention weight must be finite and nonnegative")
    config, weights = load_draft(args.checkpoint, allow_taps=True)
    if args.tap_warm_start:
        config, weights = add_teacher_taps(config, weights, args.recording)
    feature_blocks = len(read_tap_layers(config)) + 1
    source_width = config["width"]
    if args.expand_width is not None:
        if args.expand_width <= source_width:
            parser.error("--expand-width must exceed the source width")
        config, weights = expand_ranker_width(config, weights, args.expand_width, args.seed)
    training_before = json.loads((args.checkpoint / "training.json").read_text())
    excluded = set(training_before["holdout_prompts"])
    for prompts in args.exclude_prompts:
        excluded.update(row["id"] for row in read_lines(prompts))
    ngram_prompts = None
    if args.ngram_training_prompts:
        ngram_prompts = {}
        for path in args.ngram_training_prompts:
            for row in read_lines(path):
                request_id, tokens = row["id"], row["input_ids"]
                if request_id in ngram_prompts:
                    parser.error(f"duplicate n-gram training prompt ID {request_id}")
                ngram_prompts[request_id] = tokens
    training = training_rows(
        args.recording, config, excluded, ngram_prompts=ngram_prompts,
        return_indices=bool(args.distillation_weight),
    )
    hidden, anchors, labels, trained_ids = training[:4]
    teacher = mx.zeros((0, len(config["vocabulary"])))
    temperature = args.distillation_temperature
    if args.distillation_weight:
        scores = shortlist_teacher_scores(args.recording, config["vocabulary"], training[4], labels)
        teacher = mx.softmax(scores / temperature, axis=-1)
        mx.eval(teacher)
    proposal_margin = config.get("proposal_margin", 1.0)
    if (args.abstention_weight or args.routing_cost_weight) and (
        not np.isfinite(proposal_margin) or proposal_margin <= 0
    ):
        parser.error("routing or abstention loss requires a positive, finite proposal margin")
    use_outside = bool(args.abstention_weight or args.routing_include_outside)
    if use_outside:
        outside_hidden, outside_anchors, outside_labels, outside_ids = training_rows(
            args.recording, config, excluded, outside_shortlist=True, ngram_prompts=ngram_prompts
        )
    else:
        outside_ids = []
    inside_fraction = (
        labels.size / (labels.size + outside_labels.size) if args.routing_include_outside else 1.0
    )
    # Depth rows beyond the first and the tree's transition weights retain
    # their prior values. The gradient for unused rows is zero.
    frozen = {"parent.weight", "child"}
    parameters = {name: mx.array(value) for name, value in weights.items() if name not in frozen}
    prior = dict(parameters)
    optimizer = optim.AdamW(learning_rate=args.learning_rate, weight_decay=0.0)
    optimizer.init(parameters)

    def loss(parameters, original, hidden, anchors, labels, soft, outside_hidden, outside_anchors):
        logits = pair_logits(parameters, hidden, anchors, feature_blocks=feature_blocks)
        # Keep the same penalty per context coefficient when adding input columns.
        penalty = sum(
            mx.mean(mx.square(value - original[name]))
            * (feature_blocks if name == "context.weight" else 1)
            for name, value in parameters.items()
        )
        objective = nn.losses.cross_entropy(logits, labels, reduction="mean")
        if args.rival_weight > 0:
            objective = (
                1.0 - args.rival_weight
            ) * objective + args.rival_weight * hardest_rival_loss(
                logits, labels, args.rival_margin
            )
        if args.distillation_weight:
            soft_loss = -mx.mean(mx.sum(soft * nn.log_softmax(logits / temperature, axis=-1), axis=-1))
            objective = (
                (1.0 - args.distillation_weight) * objective
                + args.distillation_weight * temperature**2 * soft_loss
            )
        if args.routing_cost_weight:
            objective = objective + args.routing_cost_weight * inside_fraction * routing_cost_loss(
                logits, labels, proposal_margin, args.routing_temperature, args.routing_miss_cost
            )
        if use_outside:
            outside_logits = pair_logits(
                parameters, outside_hidden, outside_anchors, feature_blocks=feature_blocks
            )
        if args.abstention_weight:
            objective = objective + args.abstention_weight * abstention_loss(
                outside_logits, proposal_margin / 2
            )
        if args.routing_include_outside:
            outside_cost = routing_outside_loss(
                outside_logits, proposal_margin, args.routing_temperature, args.routing_miss_cost
            )
            objective = objective + args.routing_cost_weight * (1 - inside_fraction) * outside_cost
        return objective + 0.1 * penalty

    value_and_grad = mx.value_and_grad(loss)

    def train_step(parameters, original, hidden, anchors, labels, soft, outside_hidden, outside_anchors):
        objective, gradient = value_and_grad(
            parameters, original, hidden, anchors, labels, soft, outside_hidden, outside_anchors
        )
        gradient, _ = optim.clip_grad_norm(gradient, max_norm=1.0)
        return objective, optimizer.apply_gradients(gradient, parameters)

    compiled_step = mx.compile(train_step, inputs=optimizer.state, outputs=optimizer.state)
    rng = np.random.default_rng(args.seed)
    outside_rng = np.random.default_rng(np.random.SeedSequence([args.seed, 1]))
    batch_size = 128
    losses = []
    outside_batch = (hidden[:0], anchors[:0])
    for _ in range(args.steps):
        rows = mx.array(rng.integers(0, labels.size, batch_size, dtype=np.int32))
        if use_outside:
            outside_rows = mx.array(
                outside_rng.integers(0, outside_labels.size, batch_size, dtype=np.int32)
            )
            outside_batch = (outside_hidden[outside_rows], outside_anchors[outside_rows])
        value, parameters = compiled_step(
            parameters, prior, hidden[rows], anchors[rows], labels[rows],
            teacher[rows] if args.distillation_weight else teacher, *outside_batch,
        )
        mx.eval(value, parameters, optimizer.state)
        losses.append(float(value.item()))
    if not np.isfinite(losses).all():
        raise ValueError("fine-tuning produced a nonfinite loss")

    for name, array in parameters.items():
        weights[name] = np.ascontiguousarray(np.array(array))
    args.output.mkdir()
    output_config = args.output / "config.json"
    if args.expand_width is None and not args.tap_warm_start:
        output_config.write_bytes((args.checkpoint / "config.json").read_bytes())
    else:
        output_config.write_text(json.dumps(config, indent=2) + "\n")
    save_file(weights, args.output / "model.safetensors")
    report = {
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": batch_size,
        "learning_rate": args.learning_rate,
        "rival_weight": args.rival_weight,
        "rival_margin": args.rival_margin,
        "samples": labels.size,
        "train_prompts": sorted(set(trained_ids) | set(outside_ids)),
        "holdout_prompts": sorted(excluded),
        "first_batch_loss": losses[0],
        "mean_last_50_loss": float(np.mean(losses[-50:])),
    }
    if args.abstention_weight:
        report.update(
            abstention_weight=args.abstention_weight,
            abstention_maximum_margin=proposal_margin / 2,
            abstention_samples=outside_labels.size,
        )
    if args.distillation_weight:
        report.update(
            distillation_weight=args.distillation_weight,
            distillation_temperature=temperature,
        )
    if args.routing_cost_weight:
        report.update(
            routing_cost_weight=args.routing_cost_weight,
            routing_miss_cost=args.routing_miss_cost,
            routing_temperature=args.routing_temperature,
            routing_proposal_margin=proposal_margin,
        )
    if args.routing_include_outside:
        report.update(routing_outside_samples=outside_labels.size)
    if ngram_prompts is not None:
        report["ngram_miss_only"] = True
    if args.expand_width is not None:
        report.update(source_width=source_width, width=config["width"])
    if feature_blocks > 1:
        report["tap_layers"] = config["tap_layers"]
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_prompts")}))


if __name__ == "__main__":
    main()
