#!/usr/bin/env python3
"""Replay independent AX Draft pairs and triples on canonical teacher traces."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from finetune_pair_ranker import pair_features, teacher_recording
from finetune_second_token import (
    depth_logits,
    load_second_token_replay,
    second_logits,
    second_parameters,
)
from replay_pair_routing import DIRECT_MS, PAIR_MS


def predictions(checkpoint, recording):
    config, stored = load_second_token_replay(checkpoint)
    weights = {name: mx.array(value) for name, value in stored.items()}
    parameters = second_parameters(weights)
    rank_scale = config["rank"] ** -0.5
    vocabulary = np.asarray(config["vocabulary"])
    indices = {token: index for index, token in enumerate(vocabulary)}
    states, records = teacher_recording(recording, config)
    for record in records:
        tokens = np.asarray(record["tokens"])
        start = record["row"]
        stop = start + len(tokens) - 1
        if stop <= start:
            continue
        anchors = mx.array([indices.get(token, len(vocabulary)) for token in tokens[:-1]])
        shared, adapted = pair_features(weights, mx.array(states[start:stop]), anchors)
        first = depth_logits(
            weights["depth"][0], weights["depth_gate"][0], shared, adapted, weights
        )
        first_classes = mx.argmax(first, axis=-1)
        second = second_logits(parameters, shared, adapted, first_classes, weights, rank_scale)
        second_classes = mx.argmax(second, axis=-1)
        margins = []
        for scores in (first, second):
            top = mx.topk(scores, 2, axis=-1)
            margins.append(np.array(mx.abs(top[:, 0] - top[:, 1])))
        predicted = np.stack(
            [vocabulary[np.array(first_classes)], vocabulary[np.array(second_classes)]], axis=1
        )
        yield tokens, predicted, *margins


def replay(rows, second_margin, timing=None):
    schedule = [0, 0, 0]
    elapsed = 0.0
    for tokens, predicted, first_gap, second_gap in rows:
        position = 0
        while position < len(predicted):
            drafts = 0
            if position + 1 < len(predicted) and first_gap[position] >= 1.0:
                drafts = 1
                if position + 2 < len(predicted) and second_gap[position] >= second_margin:
                    drafts = 2
            accepted = 0
            for index in range(drafts):
                if predicted[position, index] != tokens[position + index + 1]:
                    break
                accepted += 1
            schedule[drafts] += 1
            if timing is not None:
                outcome = "known" if accepted == drafts else f"alter-{accepted}"
                elapsed += timing[f"{drafts + 1}-{outcome}"]["mean_ms"]
            position += accepted + 1
    return schedule, elapsed


def summarize(rows, timing=None):
    positions = sum(len(tokens) - 1 for tokens, *_ in rows)
    first_hits = sum(
        np.count_nonzero(predicted[:, 0] == tokens[1:]) for tokens, predicted, *_ in rows
    )
    (singles, pairs, _), measured_pair_elapsed = replay(rows, float("inf"), timing)
    pair_elapsed = singles * DIRECT_MS + pairs * PAIR_MS
    routes = {}
    for margin in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        attempted = both = first_only = 0
        for tokens, predicted, first_gap, second_gap in rows:
            selection = (first_gap[:-1] >= 1.0) & (second_gap[:-1] >= margin)
            first = predicted[:-1, 0] == tokens[1:-1]
            second = predicted[:-1, 1] == tokens[2:]
            attempted += np.count_nonzero(selection)
            both += np.count_nonzero(selection & first & second)
            first_only += np.count_nonzero(selection & first & ~second)
        (singles, pairs, triples), measured_elapsed = replay(rows, margin, timing)
        fixed_elapsed = singles * DIRECT_MS + pairs * PAIR_MS
        routes[str(margin)] = {
            "eligible_positions": int(attempted),
            "two_hits": int(both),
            "first_only": int(first_only),
            "replay_rounds": [singles, pairs, triples],
            "tokens_per_round": positions / (singles + pairs + triples),
            "break_even_triple_ms": (pair_elapsed - fixed_elapsed) / triples if triples else None,
        }
        if timing is not None:
            routes[str(margin)]["estimated_tok_s"] = 1000 * positions / measured_elapsed
    report = {"first_hits": int(first_hits), "positions": positions, "routes": routes}
    if timing is not None:
        report["pair_only_estimated_tok_s"] = 1000 * positions / measured_pair_elapsed
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--measured-cohort", choices=("code", "chat"))
    parser.add_argument("--costs", type=Path, help="receipt with a named measured cost table")
    parser.add_argument("--cost-arm", default="baseline")
    args = parser.parse_args()
    timing = None
    if args.costs and not args.measured_cohort:
        parser.error("--costs requires --measured-cohort")
    if args.measured_cohort:
        receipt = args.costs or Path(__file__).with_name("oracle-verifier-width-runs.json")
        timing = json.loads(receipt.read_text())[args.cost_arm][args.measured_cohort]
    result = {}
    for checkpoint in args.checkpoints:
        result[checkpoint.name] = summarize(list(predictions(checkpoint, args.recording)), timing)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
