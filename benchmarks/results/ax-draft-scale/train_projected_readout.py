#!/usr/bin/env python3
"""Train AX Draft transitions with a frozen compressed target vocabulary readout."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from replay_pair_routing import load_draft
from train_context_attention import (
    GATES,
    assess,
    base_scores,
    digest,
    load_inputs,
    load_trace,
    picks,
    prepare,
)

WIDTH = 256
BATCH = 96
GATE_SWEEP = (0.125, 0.25, *GATES, 4.0, 6.0, 8.0, 12.0, 20.0)
HEAD = "language_model.lm_head"
EMBEDDING = "language_model.model.embed_tokens"


def fit_basis(trace, rank, seed):
    """Randomized PCA on training-only successor states."""
    sample = trace.hidden[mx.array(trace.misses + 1)]
    center = mx.mean(sample, axis=0)
    sample = sample - center
    rng = np.random.default_rng(seed)
    sketch = mx.array(rng.standard_normal((sample.shape[1], rank + 24), dtype=np.float32))
    for _ in range(2):
        sketch = sample.T @ (sample @ sketch)
        orthogonal, _ = np.linalg.qr(np.asarray(sketch), mode="reduced")
        sketch = mx.array(orthogonal)
    compressed = sample @ sketch
    _, eigenvectors = np.linalg.eigh(np.asarray(compressed.T @ compressed))
    basis = sketch @ mx.array(eigenvectors[:, -rank:][:, ::-1].copy())
    mx.eval(basis, center)
    return center, basis


def load_packed(pack, prefix):
    index = json.loads((pack / "model.safetensors.index.json").read_text())["weight_map"]
    rule = json.loads((pack / "config.json").read_text())["quantization"][prefix]
    if rule["mode"] != "affine":
        raise ValueError(f"expected affine target tensor for {prefix}")
    names = [f"{prefix}.{part}" for part in ("weight", "scales", "biases")]
    shards = {index[name] for name in names}
    if len(shards) != 1:
        raise ValueError(f"target parts span multiple shards for {prefix}")
    arrays = mx.load(str(pack / shards.pop()))
    return tuple(arrays[name] for name in names), rule


def project_packed(inputs, packed, rule):
    chunks = []
    for start in range(0, packed[0].shape[0], 4096):
        chunk = tuple(part[start : start + 4096] for part in packed)
        projected = mx.quantized_matmul(inputs, *chunk, transpose=True, **rule)
        vectors = mx.contiguous(projected.T.astype(mx.float16))
        mx.eval(vectors)
        chunks.append(vectors)
    result = mx.concatenate(chunks)
    mx.eval(result)
    return result


def head_projection(center, basis, packed, rule):
    # The target has no standalone output bias. Centering introduces W * center.
    inputs = mx.concatenate((center[None], basis.T), axis=0)
    return project_packed(inputs, packed, rule)


def project_tokens(pack, center, basis):
    packed, rule = load_packed(pack, HEAD)
    readout = head_projection(center, basis, packed, rule)
    packed, rule = load_packed(pack, EMBEDDING)
    embeddings = project_packed(basis.T, packed, rule)
    return readout, mx.fast.rms_norm(embeddings, None, 1e-5)


class Transition(nn.Module):
    def __init__(self, hidden_width, rank, classes, tied, *, native=False):
        super().__init__()
        self.native = native
        self.hidden = nn.Linear(hidden_width, WIDTH, bias=False)
        self.anchor = nn.Linear(rank, WIDTH)
        self.mix = nn.Linear(WIDTH, WIDTH)
        self.query = nn.Linear(WIDTH, rank)
        self.readout = None if tied else nn.Linear(rank, classes)

    def __call__(self, states, anchors):
        h = self.hidden(states) + self.anchor(anchors)
        residual = nn.silu(self.mix(h)) if self.native else self.mix(nn.silu(h))
        return self.query(nn.silu(h + residual))


def pack_readout(factors, dtype):
    weights = mx.contiguous(factors[:, 1:].astype(dtype))
    intercept = mx.contiguous(factors[:, 0].astype(dtype))
    mx.eval(weights, intercept)
    return weights, intercept


def projected_scores(query, readout):
    weights, intercept = readout
    return query.astype(weights.dtype) @ weights.T + intercept


def train(
    trace, embeddings, factors, center, basis, train_ids, mode, steps, seed, *, exact_readout=None
):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    tied = mode != "free"
    feature_loss = mode in {"tied_feature", "native_feature"}
    rank = basis.shape[1]
    model = Transition(
        trace.hidden.shape[-1], rank, len(train_ids), tied, native=mode == "native_feature"
    )
    if exact_readout is not None:
        model.lift = nn.Linear(rank, trace.hidden.shape[-1], bias=False)
        model.lift.weight = mx.contiguous(basis)
    classes = np.full(factors.shape[0], -1, dtype=np.int32)
    classes[train_ids] = np.arange(len(train_ids), dtype=np.int32)
    class_ids = mx.array(classes)
    selected = pack_readout(factors[mx.array(train_ids)], mx.float32)
    optimizer = optim.AdamW(learning_rate=0.00035)
    optimizer.init(model.trainable_parameters())
    state = [model.state, optimizer.state]
    if feature_loss:
        targets = (trace.hidden - center) @ basis
        targets_scale = mx.maximum(mx.mean(targets[mx.array(trace.misses + 1)] ** 2), 1e-5)
        mx.eval(targets, targets_scale)

    def loss(indices):
        query = model(trace.hidden[indices], embeddings[trace.anchors[indices]].astype(mx.float32))
        if exact_readout is not None:
            lifted = (model.lift(query) + center).astype(exact_readout.dtype)
            logits = (lifted @ exact_readout.T).astype(mx.float32)
        else:
            logits = projected_scores(query, selected) if tied else model.readout(query)
        labels = class_ids[trace.gold[indices]]
        value = nn.losses.cross_entropy(logits, labels, reduction="mean")
        if feature_loss:
            value += 0.5 * nn.losses.mse_loss(query, targets[indices + 1]) / targets_scale
        return value

    value_grad = nn.value_and_grad(model, loss)

    def step(indices):
        value, grads = value_grad(indices)
        optimizer.update(model, grads)
        return value

    step = mx.compile(step, inputs=state, outputs=state)
    losses = []
    for _ in range(steps):
        batch = rng.choice(trace.misses, size=BATCH, replace=True)
        value = step(mx.array(batch))
        mx.eval(value, state)
        losses.append(value.item())
    return model, [float(np.mean(losses[i : i + 100])) for i in range(0, steps, 100)]


def score_functions(
    weights, base_ids, factors, embeddings, train_ids, models, *, learned_factors=None
):
    base_map = np.full(factors.shape[0], len(base_ids), dtype=np.int32)
    base_map[base_ids] = np.arange(len(base_ids), dtype=np.int32)
    base_map = mx.array(base_map)
    train_ids = mx.array(train_ids)
    selected = pack_readout(factors[train_ids], mx.float16)
    full = pack_readout(factors, mx.float16)
    full_ids = mx.arange(factors.shape[0])
    base_ids = mx.array(base_ids)
    mx.eval(base_map, full_ids, base_ids)

    def base(trace, indices):
        scores = base_scores(trace.hidden[indices], base_map[trace.anchors[indices]], weights)
        return picks(scores, base_ids)

    def draft(trace, indices, mode, readout, ids):
        model = models[mode]
        query = model(trace.hidden[indices], embeddings[trace.anchors[indices]].astype(mx.float32))
        if model.readout is not None:
            logits = model.readout(query)
        else:
            logits = projected_scores(query, readout)
        return picks(logits, ids)

    scorers = {
        "base": base,
        "free_train_vocab": lambda t, i: draft(t, i, "free", selected, train_ids),
        "tied_train_vocab": lambda t, i: draft(t, i, "tied", selected, train_ids),
        "tied_full_vocab": lambda t, i: draft(t, i, "tied", full, full_ids),
        "feature_train_vocab": lambda t, i: draft(t, i, "tied_feature", selected, train_ids),
        "feature_full_vocab": lambda t, i: draft(t, i, "tied_feature", full, full_ids),
    }
    if learned_factors is not None:
        learned_full = pack_readout(learned_factors, mx.float16)
        learned_selected = pack_readout(learned_factors[train_ids], mx.float16)
        scorers.update(
            {
                "learned_train_vocab": lambda t, i: draft(
                    t, i, "learned_basis", learned_selected, train_ids
                ),
                "learned_full_vocab": lambda t, i: draft(
                    t, i, "learned_basis", learned_full, full_ids
                ),
            }
        )
    return scorers


def measure(trace, scorers):
    slots = trace.misses[:: max(1, len(trace.misses) // 96)][:96]
    names = list(scorers)
    totals = {name: [] for name in names}
    for iteration, index in enumerate([*slots[:12], *slots, *slots]):
        row = mx.array([int(index)])
        mx.eval(row)
        for offset in range(len(names)):
            name = names[(iteration + offset) % len(names)]
            start = perf_counter_ns()
            mx.eval(*scorers[name](trace, row))
            if iteration >= 12:
                totals[name].append((perf_counter_ns() - start) / 1e6)
    return {name: median(times) for name, times in totals.items()}


def replay(trace, score):
    result = []
    for name, tokens, grams, span in trace.requests:
        predictions = []
        for start in range(span.start, span.stop, 32):
            rows = mx.arange(start, min(span.stop, start + 32))
            ids, gaps = score(trace, rows)
            mx.eval(ids, gaps)
            predictions.extend(zip(ids.tolist(), gaps.tolist(), strict=True))
        result.append((name, (tokens, grams, predictions)))
    return result


def oracle_reconstruction(trace, center, basis, readout):
    """Measure the readout on exact projected successor features, outside routing."""
    counts = {"rows": 0, "top1": 0, "top8": 0}
    for start in range(0, len(trace.misses), 32):
        indices = mx.array(trace.misses[start : start + 32])
        gold = trace.gold[indices, None]
        query = (trace.hidden[indices + 1] - center) @ basis
        scores = projected_scores(query, readout)
        gold_scores = mx.take_along_axis(scores, gold, axis=-1)
        columns = mx.arange(scores.shape[-1])[None]
        better = (scores > gold_scores) | ((scores == gold_scores) & (columns < gold))
        rank = mx.sum(better, axis=-1)
        counts["rows"] += len(indices)
        counts["top1"] += int(mx.sum(rank == 0).item())
        counts["top8"] += int(mx.sum(rank < 8).item())
    return counts


def load_cohorts(recordings, config):
    vocab = config["target_vocab_size"]
    width = config["hidden_size"]
    traces = {}
    known_ids, known_inputs = set(), set()
    identity = {i: i for i in range(vocab)}
    for name, (recording, path) in recordings.items():
        prompts = load_inputs(path)
        sequences = {tuple(ids) for ids in prompts.values()}
        if (
            len(sequences) != len(prompts)
            or known_inputs.intersection(sequences)
            or known_ids.intersection(prompts)
        ):
            raise ValueError(f"overlapping request or duplicate tokenized prompts in {name}")
        known_ids.update(prompts)
        known_inputs.update(sequences)
        trace = load_trace(recording, prompts, identity, width, vocab)
        if any(not 0 <= token < vocab for _, tokens, _, _ in trace.requests for token in tokens):
            raise ValueError(f"out-of-range recorded token in {name}")
        prepare(trace)
        traces[name] = trace

    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    for name in ("training", "code", "chat", "math"):
        parser.add_argument(f"--{name}", nargs=2, type=Path, required=True)
    parser.add_argument("--rank", type=int, default=192)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learned-basis", action="store_true")
    parser.add_argument("--chat-control", type=Path, help="optional specialist reference")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    mx.set_default_device(mx.gpu)
    config, weights = load_draft(args.checkpoint)
    weights = {key: mx.array(val) for key, val in weights.items()}
    vocab = config["target_vocab_size"]
    width = config["hidden_size"]
    if args.steps < 1 or not 1 <= args.rank <= min(width - 24, 512):
        parser.error("invalid update count or projection rank")

    traces = load_cohorts(
        {name: getattr(args, name) for name in ("training", "code", "chat", "math")}, config
    )

    training = traces["training"]
    if len(training.misses) < args.rank + 24 or len(traces["code"].requests) <= 8:
        raise ValueError("need sufficient training rows and a code followup split")
    base_ids = config["vocabulary"]
    train_ids = sorted(set(base_ids).union(training.gold[mx.array(training.misses)].tolist()))
    center, basis = fit_basis(training, args.rank, args.seed)
    factors, embeddings = project_tokens(args.target, center, basis)
    if factors.shape[0] != vocab or embeddings.shape[0] != vocab:
        raise ValueError("target vocabulary differs from the draft")
    mx.eval(factors, embeddings)
    mx.save_safetensors(
        str(args.output / "frozen.safetensors"),
        {
            "center": center,
            "basis": basis,
            "readout": factors,
            "embeddings": embeddings,
            "training_vocab": mx.array(train_ids),
        },
    )

    training_fingerprint = digest(args.training[1])
    checkpoint_fingerprint = digest(args.checkpoint / "model.safetensors")
    frozen_path = args.output / "frozen.safetensors"
    (args.output / "frozen.json").write_text(
        json.dumps(
            {
                "training_input_sha256": training_fingerprint,
                "base_checkpoint_sha256": checkpoint_fingerprint,
                "frozen_sha256": digest(frozen_path),
            },
            indent=2,
        )
        + "\n"
    )

    models, losses = {}, {}
    for mode in ("free", "tied", "tied_feature"):
        models[mode], losses[mode] = train(
            training, embeddings, factors, center, basis, train_ids, mode, args.steps, args.seed
        )
        models[mode].save_weights(str(args.output / f"{mode}.safetensors"))

    learned_factors = None
    if args.learned_basis:
        packed, rule = load_packed(args.target, HEAD)
        ids = mx.array(train_ids)
        exact = mx.dequantize(*(part[ids] for part in packed), dtype=mx.float16, **rule)
        mx.eval(exact)
        model, loss = train(
            training,
            embeddings,
            factors,
            center,
            basis,
            train_ids,
            "learned_basis",
            args.steps,
            args.seed,
            exact_readout=exact,
        )
        models["learned_basis"] = model
        losses["learned_basis"] = loss
        model.save_weights(str(args.output / "learned_basis.safetensors"))
        learned_factors = head_projection(center, model.lift.weight, packed, rule)
        mx.save_safetensors(
            str(args.output / "learned_readout.safetensors"), {"readout": learned_factors}
        )
    scorers = score_functions(
        weights,
        base_ids,
        factors,
        embeddings,
        train_ids,
        models,
        learned_factors=learned_factors,
    )
    durations = measure(traces["code"], scorers)
    timing = json.loads(Path(__file__).with_name("scheduled-verifier-width-runs.json").read_text())[
        "layer"
    ]
    base_gate = config.get("proposal_margin", 1.0)
    arms = {}
    for name, score in scorers.items():
        code = replay(traces["code"], score)
        groups = {"code_dev": code[:8], "code_followup": code[8:]}
        groups.update({group: replay(traces[group], score) for group in ("chat", "math")})
        extra_ms = max(0, durations[name] - durations["base"])
        sweep = {
            gate: assess(groups["code_dev"], gate, timing["code"], extra_ms) for gate in GATE_SWEEP
        }
        gate = max(sweep, key=lambda item: sweep[item]["estimated_tps"])
        arms[name] = {
            "gate": gate,
            "development_sweep": sweep,
            "cohorts": {
                key: assess(rows, gate, timing["chat" if key == "chat" else "code"], extra_ms)
                for key, rows in groups.items()
            },
            "fixed_base_gate": {
                key: assess(rows, base_gate, timing["chat" if key == "chat" else "code"], extra_ms)
                for key, rows in groups.items()
            },
        }

    specialist = None
    if args.chat_control:
        specialist_config, specialist_weights = load_draft(args.chat_control)
        if (specialist_config["target_vocab_size"], specialist_config["hidden_size"]) != (
            vocab,
            width,
        ):
            raise ValueError("chat specialist requires the same target")
        specialist_weights = {key: mx.array(value) for key, value in specialist_weights.items()}
        specialist_scorer = score_functions(
            specialist_weights,
            specialist_config["vocabulary"],
            factors,
            embeddings,
            train_ids,
            models,
        )["base"]
        chat_rows = replay(traces["chat"], specialist_scorer)
        margin = specialist_config.get("proposal_margin", 1.0)
        specialist = {
            **assess(chat_rows, margin, timing["chat"], 0.0),
            "margin": margin,
            "weight_sha256": digest(args.chat_control / "model.safetensors"),
        }

    reconstruction_readout = pack_readout(factors, mx.float16)
    report = {
        "device": str(mx.default_device()),
        "rank": args.rank,
        "steps": args.steps,
        "seed": args.seed,
        "training_requests": len(training.requests),
        "training_ngram_misses": len(training.misses),
        "training_vocab": len(train_ids),
        "full_vocab": vocab,
        "training_input_sha256": training_fingerprint,
        "target_manifest_sha256": digest(args.target / "model-manifest.json"),
        "base_checkpoint_sha256": checkpoint_fingerprint,
        "training_mean_loss_per_100": losses,
        "trained_weight_sha256": {
            mode: digest(args.output / f"{mode}.safetensors") for mode in models
        },
        "scorer_median_ms": durations,
        "projected_true_successor": {
            key: oracle_reconstruction(traces[key], center, basis, reconstruction_readout)
            for key in ("code", "chat", "math")
        },
        "arms": arms,
        "chat_specialist_reference": specialist,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
