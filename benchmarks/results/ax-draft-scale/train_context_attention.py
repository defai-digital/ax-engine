#!/usr/bin/env python3
"""Train and replay AX Draft with attention over recent committed target features."""

import argparse
import json
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from replay_pair_routing import (
    PROPOSAL_MS,
    load_draft,
    ngram_positions,
    read_lines,
    read_tap_layers,
    simulate,
)

WINDOW = 8
WIDTH = 160
BATCH_SIZE = 128
GATES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)


@dataclass
class Trace:
    requests: list
    hidden: mx.array
    anchors: mx.array
    windows: mx.array
    valid: mx.array
    gold: mx.array
    misses: np.ndarray


def load_inputs(path):
    rows = read_lines(path)
    inputs = {row["id"]: row["input_ids"] for row in rows}
    if len(inputs) != len(rows):
        raise ValueError(f"duplicate request ID in {path}")
    return inputs


def causal_windows(length, offset):
    positions = np.arange(length, dtype=np.int32)[:, None]
    local = positions + np.arange(1 - WINDOW, 1, dtype=np.int32)
    return np.maximum(local, 0) + offset, local >= 0


def load_trace(recording, inputs, dictionary, width, vocab_size, *, allow_tapped_final=False):
    meta = json.loads((recording / "metadata.json").read_text())
    taps = read_tap_layers(meta) if allow_tapped_final and meta["version"] == 2 else []
    # Teacher v2 packs ascending post-layer taps followed by the final post-norm state.
    row_width = width * (len(taps) + 1)
    if (meta["version"], meta["hidden_size"], meta["vocab_size"]) != (
        2 if taps else 1,
        row_width,
        vocab_size,
    ):
        raise ValueError("expected a final-only teacher recording with matching width")
    path = recording / "states.f32"
    if path.stat().st_size != meta["rows"] * row_width * 4:
        raise ValueError("teacher state file has an invalid size")
    mmap = np.memmap(path, dtype="<f4", mode="r", shape=(meta["rows"], row_width))[:, -width:]
    records = read_lines(recording / "sequences.jsonl")
    selected = {}
    offset = 0
    for row in records:
        tokens = row["tokens"]
        if row["row"] != offset or len(tokens) < 2:
            raise ValueError("invalid teacher request")
        if row["id"] in inputs:
            if row["id"] in selected:
                raise ValueError("duplicate recorded request ID")
            selected[row["id"]] = row
        offset += len(tokens)
    if offset != len(mmap) or selected.keys() != inputs.keys():
        raise ValueError("teacher recording does not cover the requested data")
    hidden, anchors, windows, valid, gold, misses, requests = [], [], [], [], [], [], []
    missing = len(dictionary)
    offset = 0
    for name, prompt in inputs.items():
        row = selected[name]
        tokens = row["tokens"]
        length = len(tokens) - 1
        gram = list(ngram_positions(prompt, tokens))
        if len(gram) != length:
            raise ValueError(f"n-gram rows do not align with the teacher labels for {name}")
        history, mask = causal_windows(length, offset)
        hidden.append(mmap[row["row"] : row["row"] + length])
        anchors.extend(dictionary.get(t, missing) for t in tokens[:-1])
        gold.extend(dictionary.get(t, missing) for t in tokens[1:])
        windows.append(history)
        valid.append(mask)
        misses.extend(offset + i for i, candidates in enumerate(gram[:-1]) if not candidates)
        requests.append((name, tokens, gram, slice(offset, offset + length)))
        offset += length
    return Trace(
        requests,
        mx.array(np.concatenate(hidden)),
        mx.array(anchors, mx.int32),
        mx.array(np.concatenate(windows)),
        mx.array(np.concatenate(valid)),
        mx.array(gold, mx.int32),
        np.array(misses, dtype=np.int32),
    )


def base_scores(hidden, anchors, w):
    context = hidden @ w["context.weight"].T + w["anchor.weight"][anchors]
    shared = context + nn.silu(context @ w["mix.weight"].T + w["mix.bias"])
    depth = nn.silu(shared @ w["depth_down.weight"].T) * w["depth_gate"][0]
    query = shared + w["depth"][0] + depth @ w["depth_up.weight"].T
    return nn.silu(query) @ w["output.weight"].T + w["output.bias"]


class ContextRanker(nn.Module):
    """Attention over state-and-anchor pairs with a zero-initialized residual head."""

    def __init__(self, hidden_size, classes, input_width, attention, auxiliary=False):
        super().__init__()
        self.use_attention = attention
        self.feature = nn.Linear(hidden_size, WIDTH, bias=False)
        self.anchor = nn.Linear(input_width, WIDTH, bias=False)
        self.qkv = nn.Linear(WIDTH, WIDTH * 3, bias=False)
        self.lag = mx.zeros(WINDOW)
        self.mix = nn.Linear(WIDTH, WIDTH)
        self.output = nn.Linear(WIDTH, classes, bias=False)
        self.output.weight = mx.zeros_like(self.output.weight)
        self.future = nn.Linear(WIDTH, input_width) if auxiliary else None

    def __call__(self, hidden, anchors, valid, *, training_features=False):
        h = self.feature(hidden) + self.anchor(anchors)
        q, k, v = mx.split(self.qkv(nn.silu(h)), 3, axis=-1)
        if self.use_attention:
            logits = mx.sum(q[:, -1:] * k, axis=-1) / WIDTH**0.5 + self.lag
            attention = mx.softmax(mx.where(valid, logits, -mx.inf), axis=-1)
            value = mx.sum(attention[..., None] * v, axis=1)
        else:
            value = v[:, -1]
        query = nn.silu(self.mix(value) + h[:, -1])
        residual = self.output(query)
        if training_features:
            return residual, self.future(query)
        return residual


def evaluate_rows(trace, indices, weights, model, *, training_features=False):
    anchors = trace.anchors[indices]
    hidden = trace.hidden[indices]
    baseline = base_scores(hidden, anchors, weights)
    if model is None:
        return baseline
    columns = slice(None) if model.use_attention else slice(-1, None)
    window = trace.windows[indices, columns]
    residual = model(
        trace.hidden[window],
        weights["anchor.weight"][trace.anchors[window]],
        trace.valid[indices, columns],
        training_features=training_features,
    )
    if training_features:
        delta, features = residual
        return baseline + delta, features
    return baseline + residual


def objective(scores, labels, classes):
    in_vocabulary = labels < classes
    safe_labels = mx.minimum(labels, classes - 1)
    truth = mx.take_along_axis(scores, safe_labels[:, None], axis=-1).squeeze(-1)
    rivals = mx.where(mx.arange(classes) == safe_labels[:, None], -mx.inf, scores)
    rival = mx.max(rivals, axis=-1)
    ce = nn.losses.cross_entropy(scores, safe_labels)
    top = mx.topk(scores, 2, axis=-1)
    gap = mx.max(top, axis=-1) - mx.min(top, axis=-1)
    return mx.mean(
        mx.where(
            in_vocabulary, (ce + nn.softplus(rival - truth + 1)) / 2, 0.25 * nn.relu(gap - 0.5)
        )
    )


def train(trace, weights, classes, arm, steps, seed, output):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    auxiliary = arm == "attention_aux"
    model = ContextRanker(
        trace.hidden.shape[-1],
        classes,
        weights["anchor.weight"].shape[1],
        attention=arm != "point",
        auxiliary=auxiliary,
    )
    optimizer = optim.AdamW(learning_rate=0.0003)

    def loss(indices):
        result = evaluate_rows(trace, indices, weights, model, training_features=auxiliary)
        labels = trace.gold[indices]
        if auxiliary:
            scores, features = result
            # Train-only target. The sampling pool excludes the last row
            # of every request, so the successor cannot cross a boundary.
            delta = trace.hidden[indices + 1] - trace.hidden[indices]
            target = delta @ weights["context.weight"].T
            return objective(scores, labels, classes) + 0.5 * nn.losses.mse_loss(features, target)
        return objective(result, labels, classes)

    gradient = nn.value_and_grad(model, loss)
    optimizer.init(model.trainable_parameters())
    state = [model.state, optimizer.state]

    def step(indices):
        value, grads = gradient(indices)
        optimizer.update(model, grads)
        return value

    step = mx.compile(step, inputs=state, outputs=state)
    losses = []
    for _ in range(steps):
        indices = mx.array(rng.choice(trace.misses, size=BATCH_SIZE, replace=True))
        value = step(indices)
        mx.eval(value, state)
        losses.append(value.item())
    model.save_weights(str(output))
    return model, [float(np.mean(losses[i : i + 100])) for i in range(0, steps, 100)]


def prepare(trace):
    trace.hidden = mx.fast.rms_norm(trace.hidden, None, 1e-5)
    mx.eval(trace.hidden, trace.anchors, trace.windows, trace.valid, trace.gold)


def picks(scores, classes):
    winners = mx.argmax(scores, axis=-1)
    top = mx.topk(scores, 2, axis=-1)
    gap = mx.max(top, axis=-1) - mx.min(top, axis=-1)
    return classes[winners], gap


def replay_rows(trace, weights, model, classes):
    result = []
    for name, tokens, gram, span in trace.requests:
        predictions = []
        for start in range(span.start, span.stop, 128):
            indices = mx.arange(start, min(span.stop, start + 128))
            token, gap = picks(evaluate_rows(trace, indices, weights, model), classes)
            predictions.extend(zip(token.tolist(), gap.tolist(), strict=True))
        result.append((name, (tokens, gram, predictions)))
    return result


def measure_proposer(trace, weights, models, classes):
    indices = trace.misses[:: max(1, len(trace.misses) // 128)][:128]
    times = {name: [] for name in models}
    order = list(models)
    for iteration, index in enumerate([*indices[:12], *indices, *indices]):
        item = mx.array([int(index)])
        mx.eval(item)
        for offset in range(len(models)):
            name = order[(offset + iteration) % len(models)]
            start = perf_counter_ns()
            mx.eval(*picks(evaluate_rows(trace, item, weights, models[name]), classes))
            if iteration >= 12:
                times[name].append((perf_counter_ns() - start) / 1e6)
    return {name: median(samples) for name, samples in times.items()}


def assess(rows, gate, timing, extra_ms):
    metrics = simulate(
        [row for _, row in rows],
        (gate, 1, 0, 2),
        timing,
        supplemental_cost=lambda _request, _step: extra_ms,
    )
    samples = [
        prediction == target
        for _, (tokens, grams, predictions) in rows
        for target, gram, (prediction, _) in zip(tokens[1:], grams, predictions, strict=True)
        if not gram
    ]
    return {**metrics, "ngram_miss_top1": sum(samples), "ngram_misses": len(samples)}


def candidate_oracle(trace, weights, timing, indices_to_requests):
    """Fixed-cache ceiling with first-n-gram precedence and free selection."""
    direct_ms = timing["1-known"]["mean_ms"]
    pair_ms = timing["2-known"]["mean_ms"]
    bounds = (1, 2, 4, 8, 16, 32)
    totals = {bound: 0.0 for bound in (*bounds, "all_in_shortlist")}
    outputs = 0
    classes = weights["output.bias"].shape[0]
    columns = mx.arange(classes)[None]
    for _, tokens, grams, span in trace.requests[indices_to_requests]:
        length = span.stop - span.start
        outputs += length
        ranks = []
        for start in range(span.start, span.stop, 128):
            indices = mx.arange(start, min(span.stop, start + 128))
            scores = evaluate_rows(trace, indices, weights, None)
            labels = trace.gold[indices, None]
            target = mx.take_along_axis(scores, mx.minimum(labels, classes - 1), axis=-1)
            earlier = (scores > target) | ((scores == target) & (columns < labels))
            rank = mx.where(labels[:, 0] < classes, 1 + mx.sum(earlier, axis=-1), classes + 1)
            ranks.extend(rank.tolist())
        for bound in totals:
            limit = classes if bound == "all_in_shortlist" else bound
            costs = np.zeros(length + 1)
            for index in range(length - 1, -1, -1):
                costs[index] = direct_ms + costs[index + 1]
                if index == length - 1:
                    continue
                gram = grams[index]
                if gram:
                    possible = gram[0][0] == tokens[index + 1]
                    overhead = 0.0
                else:
                    possible = ranks[index] <= limit
                    overhead = PROPOSAL_MS
                if possible:
                    costs[index] = min(costs[index], pair_ms + overhead + costs[index + 2])
            totals[bound] += costs[0]
    return {bound: 1000 * outputs / elapsed for bound, elapsed in totals.items()}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--training", nargs=2, type=Path, required=True)
    for name in ("code", "chat", "math"):
        parser.add_argument(f"--{name}", nargs=2, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    args.output.mkdir(exist_ok=False)
    mx.set_default_device(mx.gpu)
    config, weights = load_draft(args.checkpoint)
    classes = mx.array(config["vocabulary"])
    if weights["anchor.weight"].shape[0] != len(classes) + 1:
        raise ValueError("the base checkpoint must have an out-of-shortlist anchor row")
    default_gate = config.get("proposal_margin", 1.0)
    dictionary = {token: i for i, token in enumerate(config["vocabulary"])}
    weights = {key: mx.array(value) for key, value in weights.items()}
    seen, seen_inputs, traces = set(), set(), {}
    for name in ("training", "code", "chat", "math"):
        recording, path = getattr(args, name)
        inputs = load_inputs(path)
        inputs_set = {tuple(ids) for ids in inputs.values()}
        if (
            len(inputs_set) != len(inputs)
            or seen.intersection(inputs)
            or seen_inputs.intersection(inputs_set)
        ):
            raise ValueError(f"overlapping request IDs or prompt tokens in {name}")
        seen.update(inputs)
        seen_inputs.update(inputs_set)
        trace = load_trace(
            recording, inputs, dictionary, config["hidden_size"], config["target_vocab_size"]
        )
        prepare(trace)
        traces[name] = trace

    if len(traces["code"].requests) <= 8 or not len(traces["training"].misses):
        raise ValueError("need a code followup split and eligible training examples")

    models, training = {"base": None}, {}
    for arm in ("point", "attention", "attention_aux"):
        models[arm], training[arm] = train(
            traces["training"],
            weights,
            len(dictionary),
            arm,
            args.steps,
            args.seed,
            args.output / f"{arm}.safetensors",
        )
    timing = json.loads(Path(__file__).with_name("scheduled-verifier-width-runs.json").read_text())[
        "layer"
    ]
    proposal = measure_proposer(traces["code"], weights, models, classes)
    arms = {}
    for name, model in models.items():
        code = replay_rows(traces["code"], weights, model, classes)
        groups = {"code_dev": code[:8], "code_followup": code[8:]}
        groups.update(
            {
                group: replay_rows(traces[group], weights, model, classes)
                for group in ("chat", "math")
            }
        )
        extra = max(0, proposal[name] - proposal["base"])
        sweep = {gate: assess(groups["code_dev"], gate, timing["code"], extra) for gate in GATES}
        gate = max(sweep, key=lambda value: sweep[value]["estimated_tps"])
        arms[name] = {
            "gate": gate,
            "weights_sha256": digest(args.output / f"{name}.safetensors") if model else None,
            "development_sweep": sweep,
            "fixed_gate": default_gate,
            "fixed_gate_tps": {
                group: assess(
                    rows, default_gate, timing["chat" if group == "chat" else "code"], extra
                )["estimated_tps"]
                for group, rows in groups.items()
            },
            "cohorts": {
                group: {
                    "requests": len(rows),
                    **assess(rows, gate, timing["chat" if group == "chat" else "code"], extra),
                }
                for group, rows in groups.items()
            },
        }
    print(
        json.dumps(
            {
                "device": str(mx.default_device()),
                "state_window": WINDOW,
                "feature_width": WIDTH,
                "seed": args.seed,
                "steps": args.steps,
                "training_requests": len(traces["training"].requests),
                "training_ngram_misses": len(traces["training"].misses),
                "training_sha256": digest(args.training[1]),
                "checkpoint_sha256": digest(args.checkpoint / "model.safetensors"),
                "training_mean_loss_by_100_steps": training,
                "proposer_median_ms": proposal,
                "base_candidate_oracle": {
                    "code_dev": candidate_oracle(traces["code"], weights, timing["code"], slice(8)),
                    "code_followup": candidate_oracle(
                        traces["code"], weights, timing["code"], slice(8, None)
                    ),
                    "chat": candidate_oracle(traces["chat"], weights, timing["chat"], slice(None)),
                },
                "arms": arms,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
