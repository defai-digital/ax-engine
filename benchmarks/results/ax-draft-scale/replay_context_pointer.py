#!/usr/bin/env python3
"""Train and replay a causal request-local AX Draft pointer."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from replay_pair_routing import draft_scores, load_draft, ngram_positions, read_lines, simulate

WIDTH = 32
FEATURES = 9
BASE_POLICY = (1.0, 1, 0.0, 2)
COSTS = (0.0, 0.1, 0.25)


def pointer_rows(prompt, tokens, states, ngrams, shortlist):
    """Score positions from the same pre-anchor state offset as the draft."""
    history = {}
    counts = Counter()
    complete = prompt + tokens
    start = len(prompt)

    for position, token in enumerate(complete[:-1]):
        if token not in shortlist:
            history.pop(token, None)
            history[token] = position
            counts[token] += 1
        index = position - start
        if index < 0 or ngrams[index] or not history:
            continue

        candidates = list(reversed(history))[:WIDTH]
        features = np.zeros((WIDTH, FEATURES), dtype=np.float32)
        ids = np.full(WIDTH, -1, dtype=np.int32)
        for rank, candidate in enumerate(candidates):
            previous = history[candidate]
            predecessor = previous - start - 1
            ids[rank] = candidate
            features[rank, :7] = (
                np.log1p(rank),
                np.log1p(position - previous),
                np.log1p(counts[candidate]),
                previous < start,
                previous > 0 and complete[previous - 1] == token,
                previous >= 2 and position >= 1
                and complete[previous - 2] == complete[position - 1],
                candidate == token,
            )
            if predecessor >= 0:
                features[rank, 7] = 1.0
                features[rank, 8] = np.dot(states[index], states[predecessor])
        yield index, ids, features


def load_cohort(recording, inputs, vocabulary, weights):
    metadata = json.loads((recording / "metadata.json").read_text())
    width = weights["context.weight"].shape[1]
    if metadata["version"] != 1 or metadata["hidden_size"] != width:
        raise ValueError("incompatible teacher recording")
    path = recording / "states.f32"
    if path.stat().st_size != metadata["rows"] * width * 4:
        raise ValueError("invalid teacher recording size")
    states = np.memmap(path, mode="r", dtype="<f4", shape=(metadata["rows"], width))
    by_id = {}
    shortlist = set(vocabulary)
    for record in read_lines(recording / "sequences.jsonl"):
        request = record["id"]
        if request not in inputs:
            continue
        tokens = record["tokens"]
        offset = record["row"]
        if request in by_id or len(tokens) < 2 or offset < 0 or offset + len(tokens) > len(states):
            raise ValueError(f"invalid teacher sequence {request}")
        hidden = states[offset:offset + len(tokens) - 1]
        unit = hidden / np.maximum(np.linalg.norm(hidden, axis=1, keepdims=True), 1e-8)
        ngrams = list(ngram_positions(inputs[request], tokens))
        base = draft_scores(hidden, tokens[:-1], vocabulary, weights)
        examples = list(pointer_rows(inputs[request], tokens, unit, ngrams, shortlist))
        by_id[request] = (tokens, ngrams, base, examples)
    return [by_id[request] for request in inputs]


def examples_for(rows):
    features, valid, targets = [], [], []
    for tokens, _, _, examples in rows:
        for index, ids, inputs in examples:
            matches = np.flatnonzero(ids == tokens[index + 1])
            features.append(inputs)
            valid.append(ids >= 0)
            targets.append(int(matches[0]) if len(matches) else WIDTH)
    return mx.array(np.stack(features)), mx.array(np.stack(valid)), mx.array(targets, mx.int32)


def train(rows, use_state):
    mx.random.seed(42)
    columns = FEATURES if use_state else FEATURES - 2
    ranker = nn.Sequential(nn.Linear(columns, 32), nn.SiLU(), nn.Linear(32, 1))
    optimizer = optim.AdamW(learning_rate=0.003)
    features, valid, targets = examples_for(rows)

    def score(inputs, mask):
        candidates = ranker(inputs[..., :columns]).squeeze(-1)
        candidates = mx.where(mask, candidates, -1e9)
        return mx.concatenate((candidates, mx.zeros_like(candidates[:, :1])), axis=1)

    def loss(inputs, mask, labels):
        return nn.losses.cross_entropy(score(inputs, mask), labels, reduction="mean")

    gradient = nn.value_and_grad(ranker, loss)
    losses = []
    rng = np.random.default_rng(42)
    for _ in range(8):
        order = rng.permutation(len(targets)).astype(np.int32)
        total = 0
        for start in range(0, len(order), 256):
            batch = mx.array(order[start:start + 256])
            value, grads = gradient(features[batch], valid[batch], targets[batch])
            optimizer.update(ranker, grads)
            mx.eval(ranker.parameters(), optimizer.state)
            total += value.item() * len(batch)
        losses.append(total / len(order))
    return score, losses


def predict(rows, score):
    metrics = Counter()
    predictions = []
    for tokens, _, _, examples in rows:
        positions = {}
        if examples:
            indices, ids, features = zip(*examples, strict=True)
            ids = np.stack(ids)
            if score is None:
                winners = np.argmax(ids >= 0, axis=1)
                confidence = np.ones(len(indices))
            else:
                scores = score(mx.array(np.stack(features)), mx.array(ids >= 0))
                probabilities = np.asarray(mx.softmax(scores, axis=1))[:, :WIDTH]
                winners = np.argmax(probabilities, axis=1)
                confidence = probabilities[np.arange(len(ids)), winners]
            for index, choices, winner, probability in zip(indices, ids, winners, confidence, strict=True):
                token = int(choices[winner])
                target = tokens[index + 1]
                metrics["eligible"] += 1
                metrics["oracle"] += target in choices
                metrics["top1"] += token == target
                positions[index] = (token, float(probability))
        predictions.append(positions)
    return predictions, dict(metrics)


def evaluate(rows, pointers, measured, threshold, cost):
    patched = []
    eligible = []
    selected = []
    for (tokens, grams, base, _), pointer in zip(rows, pointers, strict=True):
        positions = {
            index for index in pointer
            if threshold <= 1 and base[index][1] < BASE_POLICY[0]
        }
        eligible.append(positions)
        proposals = base.copy()
        accepted = {}
        for index in positions:
            token, probability = pointer[index]
            if probability >= threshold:
                proposals[index] = (token, BASE_POLICY[0])
                accepted[index] = int(token == tokens[index + 1])
        selected.append(accepted)
        patched.append((tokens, grams, proposals))
    calls = drafted = hits = 0

    def charge(request, index):
        nonlocal calls, drafted, hits
        if index in selected[request]:
            drafted += 1
            hits += selected[request][index]
        if index in eligible[request]:
            calls += 1
            return cost
        return 0.0

    result = simulate(patched, BASE_POLICY, measured, supplemental_cost=charge)
    return {**result, "pointer_calls": calls, "pointer_drafted": drafted, "pointer_accepted": hits}


def oracle_pointers(rows):
    return [
        {
            index: (tokens[index + 1], float(tokens[index + 1] in ids))
            for index, ids, _ in examples
        }
        for tokens, _, _, examples in rows
    ]


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_inputs(path):
    rows = read_lines(path)
    result = {row["id"]: row["input_ids"] for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate request ID in {path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("training", nargs=2, type=Path, metavar=("RECORDING", "PROMPTS"))
    for cohort in ("code", "chat", "math"):
        parser.add_argument(f"--{cohort}", nargs=2, type=Path, required=True)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    config, weights = load_draft(args.checkpoint)
    vocabulary = config["vocabulary"]
    train_inputs = load_inputs(args.training[1])
    seen_ids = set(train_inputs)
    seen_prompts = {tuple(ids) for ids in train_inputs.values()}
    cohorts = {}
    timings = json.loads(Path(__file__).with_name("scheduled-verifier-width-runs.json").read_text())["layer"]

    for name in ("code", "chat", "math"):
        recording, prompt_file = getattr(args, name)
        inputs = load_inputs(prompt_file)
        fingerprints = {tuple(ids) for ids in inputs.values()}
        if seen_ids.intersection(inputs) or seen_prompts.intersection(fingerprints):
            raise ValueError(f"duplicate request across training or evaluation cohorts: {name}")
        seen_ids.update(inputs)
        seen_prompts.update(fingerprints)
        rows = load_cohort(recording, inputs, vocabulary, weights)
        if name == "code":
            if len(rows) <= 8:
                raise ValueError("code cohort needs separate development and followup prompts")
            cohorts["code_dev"] = (rows[:8], timings["code"])
            cohorts["code_followup"] = (rows[8:], timings["code"])
        else:
            cohorts[name] = (rows, timings["chat" if name == "chat" else "code"])

    training = load_cohort(args.training[0], train_inputs, vocabulary, weights)
    results = {
        "device": str(mx.default_device()),
        "training_requests": len(train_inputs),
        "training_prompts_sha256": digest(args.training[1]),
        "source_checkpoint_sha256": digest(args.checkpoint / "model.safetensors"),
        "request_counts": {name: len(rows) for name, (rows, _) in cohorts.items()},
        "oracle_replay_at_zero_cost": {
            name: evaluate(rows, oracle_pointers(rows), measured, 1.0, 0.0)
            for name, (rows, measured) in cohorts.items()
        },
        "arms": {},
    }
    for arm in ("recency", "history", "history_and_state"):
        score, losses = (None, []) if arm == "recency" else train(training, arm == "history_and_state")
        dev, timing = cohorts["code_dev"]
        dev_pointers, _ = predict(dev, score)
        thresholds = (1.0, 2.0) if arm == "recency" else (2.0, 0.65, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15)
        sweep = {
            threshold: evaluate(dev, dev_pointers, timing, threshold, 0.1)
            for threshold in thresholds
        }
        baseline = simulate([row[:3] for row in dev], BASE_POLICY, timing)
        threshold = max(sweep, key=lambda gate: sweep[gate]["estimated_tps"])
        enabled = sweep[threshold]["estimated_tps"] > baseline["estimated_tps"]
        result = {"loss": losses, "threshold": threshold, "enabled": enabled, "code_dev_sweep": sweep}
        for name, (rows, measured) in cohorts.items():
            pointers, metrics = predict(rows, score)
            baseline = simulate([row[:3] for row in rows], BASE_POLICY, measured)
            result[name] = {
                **metrics,
                "baseline": baseline,
                "pointer_replay": {
                    str(cost): evaluate(rows, pointers, measured, threshold, cost)
                    for cost in COSTS
                },
            }
        results["arms"][arm] = result
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
