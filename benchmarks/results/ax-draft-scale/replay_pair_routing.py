#!/usr/bin/env python3
"""Estimate two-row AX Draft routing on fixed greedy teacher traces."""

import argparse
from collections import Counter, defaultdict
from functools import partial
import itertools
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

# Approximate costs from the local four-prompt profiling control.
DIRECT_MS = 31.0
PAIR_MS = 38.0
PROPOSAL_MS = 0.9


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_tap_layers(layout):
    taps = layout.get("tap_layers")
    if taps is None:
        return []
    if (
        not isinstance(taps, list)
        or any(type(layer) is not int or layer < 0 for layer in taps)
        or taps != sorted(set(taps))
    ):
        raise ValueError("AX Draft tap layers must be unique, increasing nonnegative indices")
    return taps


def load_draft(checkpoint, *, allow_taps=False):
    config = json.loads((checkpoint / "config.json").read_text())
    taps = read_tap_layers(config)
    if config["version"] != 3 or (taps and not allow_taps):
        raise ValueError("expected a v3 depth-adapter checkpoint in a supported feature layout")
    weights = load_file(checkpoint / "model.safetensors")
    width = config["hidden_size"]
    if (
        width <= 0
        or width % (len(taps) + 1)
        or weights["context.weight"].shape != (config["width"], width)
    ):
        raise ValueError("invalid AX Draft context projection shape")
    return config, weights


def draft_logits(states, ids, vocabulary, weights, *, feature_blocks=1):
    lookup = {token: index for index, token in enumerate(vocabulary)}
    for start in range(0, len(ids), 64):
        end = start + 64
        anchors = [lookup.get(token, len(vocabulary)) for token in ids[start:end]]
        hidden = np.asarray(states[start:end], dtype=np.float32)
        blocks = hidden.reshape(len(hidden), feature_blocks, hidden.shape[-1] // feature_blocks)
        hidden = (blocks / np.sqrt(np.mean(blocks * blocks, axis=-1, keepdims=True) + 1e-5)).reshape(
            hidden.shape
        )
        context = hidden @ weights["context.weight"].T + weights["anchor.weight"][anchors]
        shared = context + silu(context @ weights["mix.weight"].T + weights["mix.bias"])
        depth = silu(shared @ weights["depth_down.weight"].T) * weights["depth_gate"][0]
        queries = shared + weights["depth"][0] + depth @ weights["depth_up.weight"].T
        yield silu(queries) @ weights["output.weight"].T + weights["output.bias"]


def draft_scores(states, ids, vocabulary, weights, *, feature_blocks=1):
    vocabulary = np.asarray(vocabulary)
    predictions = []
    for scores in draft_logits(states, ids, vocabulary, weights, feature_blocks=feature_blocks):
        best = np.argmax(scores, axis=-1)
        top = scores[np.arange(len(best)), best].copy()
        scores[np.arange(len(best)), best] = -np.inf
        margins = top - np.max(scores, axis=-1)
        predictions.extend(zip(vocabulary[best].tolist(), margins.tolist(), strict=True))
    return predictions


def silu(values):
    return values / (1.0 + np.exp(-values))


def ngram_positions(prompt, tokens):
    complete = prompt + tokens
    if len(complete) >= 4096:
        raise ValueError("replay input exceeds the supported n-gram table envelope")
    tables = defaultdict(dict)
    for index, token in enumerate(complete):
        for length in (2, 3, 4):
            if index < length:
                continue
            key = tuple(complete[index - length:index])
            candidates = tables[key]
            count, _ = candidates.get(token, (0, 0))
            candidates[token] = (count + 1, index)
            if len(candidates) > 4:
                oldest = min(candidates, key=lambda item: candidates[item][1])
                del candidates[oldest]
        if len(prompt) <= index < len(complete) - 1:
            predictions = []
            for length in (4, 3, 2):
                if index + 1 < length:
                    continue
                candidates = tables.get(tuple(complete[index + 1 - length:index + 1]))
                if candidates:
                    winner = max(candidates, key=candidates.__getitem__)
                    support, _ = candidates[winner]
                    total = sum(count for count, _ in candidates.values())
                    predictions.append((winner, support, float(np.float32(support / total)), length))
            yield predictions


def load(recording, prompt_file, vocabulary, weights, *, scorer=draft_scores, tap_layers=()):
    metadata = json.loads((recording / "metadata.json").read_text())
    if (
        metadata["version"] != (2 if tap_layers else 1)
        or read_tap_layers(metadata) != list(tap_layers)
        or metadata["hidden_size"] != weights["context.weight"].shape[-1]
        or metadata["hidden_size"] % (len(tap_layers) + 1)
    ):
        raise ValueError("teacher recording and draft have incompatible feature layouts")
    if tap_layers:
        scorer = partial(scorer, feature_blocks=len(tap_layers) + 1)
    records = read_lines(recording / "sequences.jsonl")
    inputs = {row["id"]: row["input_ids"] for row in read_lines(prompt_file)}
    if len(inputs) != len(records) or set(inputs) != {row["id"] for row in records}:
        raise ValueError("recording and prompts have different request IDs")
    width = metadata["hidden_size"]
    state_path = recording / "states.f32"
    if state_path.stat().st_size != metadata["rows"] * width * 4:
        raise ValueError("teacher hidden-state shape does not match metadata")
    states = np.memmap(state_path, dtype="<f4", mode="r", shape=(metadata["rows"], width))
    offset = 0
    rows = []
    for record in records:
        tokens = record["tokens"]
        if record["row"] != offset or len(tokens) < 2:
            raise ValueError(f"invalid state offset or token count for {record['id']}")
        end = offset + len(tokens)
        scores = scorer(states[offset:end - 1], tokens[:-1], vocabulary, weights)
        rows.append((tokens, list(ngram_positions(inputs[record["id"]], tokens)), scores))
        offset = end
    if offset != metadata["rows"]:
        raise ValueError("recording rows do not cover the hidden-state file")
    return rows


def simulate(rows, policy, measured=None, *, supplemental_cost=None):
    threshold, min_support, confidence, min_context = policy
    confidence = float(np.float32(confidence))
    counters = Counter()
    elapsed = 0.0
    direct_ms, hit_ms, miss_ms = DIRECT_MS, PAIR_MS, PAIR_MS
    if measured is not None:
        direct_ms = measured["1-known"]["mean_ms"]
        hit_ms = measured["2-known"]["mean_ms"]
        miss_ms = measured["2-alter-0"]["mean_ms"]
    for request, (tokens, ngrams, predictions) in enumerate(rows):
        index = 0
        while index < len(tokens) - 1:
            if index == len(tokens) - 2:
                elapsed += direct_ms
                counters["direct"] += 1
                break
            gram = next(
                (token for token, support, probability, context in ngrams[index]
                 if support >= min_support and probability >= confidence and context >= min_context),
                None,
            )
            if gram is None:
                elapsed += PROPOSAL_MS
                if supplemental_cost is not None:
                    elapsed += supplemental_cost(request, index)
                proposal, margin = predictions[index]
                if margin < threshold:
                    elapsed += direct_ms
                    counters["direct"] += 1
                    index += 1
                    continue
                source = "learned"
            else:
                proposal = gram
                source = "ngram"
            counters[source] += 1
            accepted = proposal == tokens[index + 1]
            elapsed += hit_ms if accepted else miss_ms
            counters[f"{source}_accepted"] += accepted
            index += 1 + accepted
    tokens = sum(len(row[0]) - 1 for row in rows)
    return {"estimated_tps": tokens * 1000 / elapsed, **counters}


def oracle(rows, shortlist):
    """Use future labels to bound routing under the assumed costs."""
    totals = [0.0, 0.0]
    decoded = 0
    for tokens, ngrams, predictions in rows:
        size = len(tokens) - 1
        decoded += size
        for index_oracle, allow_any_vocab in enumerate((False, True)):
            costs = [0.0] * (size + 1)
            for index in range(size - 1, -1, -1):
                target = tokens[index + 1]
                correct = target in shortlist if allow_any_vocab else target == predictions[index][0]
                correct |= any(gram[0] == target for gram in ngrams[index])
                costs[index] = costs[index + 1] + DIRECT_MS
                if correct and index + 1 < size:
                    costs[index] = min(costs[index], costs[index + 2] + PAIR_MS)
            totals[index_oracle] += costs[0]
    return {
        "known_proposals_estimated_tps": decoded * 1000 / totals[0],
        "shortlist_estimated_tps": decoded * 1000 / totals[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("code_recording", type=Path)
    parser.add_argument("code_prompts", type=Path)
    parser.add_argument("chat_recording", type=Path)
    parser.add_argument("chat_prompts", type=Path)
    args = parser.parse_args()
    config, weights = load_draft(args.checkpoint, allow_taps=True)
    vocabulary = config["vocabulary"]
    tap_layers = read_tap_layers(config)
    code = load(args.code_recording, args.code_prompts, vocabulary, weights, tap_layers=tap_layers)
    chat = load(args.chat_recording, args.chat_prompts, vocabulary, weights, tap_layers=tap_layers)
    if len(code) <= 8 or not chat:
        raise ValueError("expected eight development coding requests plus evaluation requests")
    groups = {"code_dev": code[:8], "code_followup": code[8:], "chat": chat}
    thresholds = [0.0, .25, .5, .75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]
    candidates = itertools.product(thresholds, (1, 2, 3), (0.0, .5, .7, .9), (2, 3, 4))
    best = max(candidates, key=lambda policy: simulate(code[:8], policy)["estimated_tps"])
    baseline = (1.0, 1, 0.0, 2)
    shortlist = set(vocabulary)
    print(json.dumps({
        "baseline": baseline,
        "frozen_candidate": best,
        "cohorts": {
            name: {"baseline": simulate(rows, baseline), "frozen_candidate": simulate(rows, best)}
            for name, rows in groups.items()
        },
        "oracle": {"code": oracle(code, shortlist), "chat": oracle(chat, shortlist)},
    }, indent=2))


if __name__ == "__main__":
    main()
