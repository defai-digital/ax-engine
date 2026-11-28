#!/usr/bin/env python3
"""Replay AX Draft scores that reuse the prior hidden row and the committed anchor."""

import argparse
import json
import math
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
from replay_pair_routing import ngram_positions, read_lines, simulate


def blend_scores(first, prior, available, fraction):
    if prior is None or fraction == 0:
        return first
    blended = prior if fraction == 1 else first[1:] + fraction * (prior - first[1:])
    scores = mx.where(available[:, None], blended, first[1:])
    return mx.concatenate([first[:1], scores], axis=0)


def replay_rows(checkpoint, recording, prompt_file, fractions):
    config, arrays = load_second_token_replay(checkpoint)
    weights = {name: mx.array(value) for name, value in arrays.items()}
    parameters = second_parameters(weights)
    vocabulary = np.asarray(config["vocabulary"])
    classes = {token: index for index, token in enumerate(vocabulary)}
    rank_scale = config["rank"] ** -0.5
    states, teacher = teacher_recording(recording, config)
    prompts = {row["id"]: row["input_ids"] for row in read_lines(prompt_file)}
    if set(prompts) != {record["id"] for record in teacher}:
        raise ValueError("prompt and teacher IDs differ")
    result = {fraction: [] for fraction in fractions}
    for record in teacher:
        tokens = record["tokens"]
        if len(tokens) < 2:
            raise ValueError("committed-parent replay requires at least two output tokens")
        start = record["row"]
        parent_indices = np.asarray([classes.get(token, -1) for token in tokens[:-1]])
        anchors = mx.array(np.where(parent_indices >= 0, parent_indices, len(vocabulary)))
        context, adapted = pair_features(
            weights, mx.array(states[start:start + len(anchors)]), anchors
        )
        first = depth_logits(
            weights["depth"][0], weights["depth_gate"][0], context, adapted, weights
        )
        # The first output has no preceding generated parent. For later
        # positions, the currently committed anchor is the prior row's parent.
        parent_ids = parent_indices[1:]
        prior = None
        if len(parent_ids):
            prior = second_logits(
                parameters, context[:-1], adapted[:-1], mx.array(np.maximum(parent_ids, 0)),
                weights, rank_scale,
            )
        available = mx.array(parent_ids >= 0)
        mx.eval(first, *([prior] if prior is not None else []))
        ngrams = list(ngram_positions(prompts[record["id"]], tokens))
        for fraction in fractions:
            logits = blend_scores(first, prior, available, fraction)
            ids = vocabulary[np.array(mx.argmax(logits, axis=-1))]
            top = mx.topk(logits, 2, axis=-1)
            gap = np.array(mx.abs(top[:, 0] - top[:, 1]))
            predictions = list(zip(ids.tolist(), gap.tolist(), strict=True))
            result[fraction].append((tokens, ngrams, predictions))
    return result, classes


def rescue_rows(baseline, previous, classes, minimum, prior_minimum):
    rows, evaluated = [], []
    for (tokens, ngrams, first), (_, _, prior) in zip(baseline, previous, strict=True):
        predictions, use_prior = [], []
        for pos, (current, earlier) in enumerate(zip(first, prior, strict=True)):
            eligible = pos > 0 and tokens[pos] in classes and current[1] < minimum
            use_prior.append(eligible)
            predictions.append(
                (earlier[0], minimum) if eligible and earlier[1] >= prior_minimum else current
            )
        rows.append((tokens, ngrams, predictions))
        evaluated.append(use_prior)
    return rows, evaluated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("costs", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--extra-proposal-ms", type=float, default=0.5)
    parser.add_argument("--extra-rescue-ms", type=float, default=0.5)
    args = parser.parse_args()
    if any(
        not math.isfinite(fee) or fee < 0
        for fee in (args.extra_proposal_ms, args.extra_rescue_ms)
    ):
        parser.error("additional proposal cost must be finite and nonnegative")
    if len({path.name for path in args.checkpoints}) != len(args.checkpoints):
        parser.error("checkpoint directory names must be distinct")
    costs = json.loads(args.costs.read_text())["layer"]
    results = {}
    fractions = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
    for checkpoint in args.checkpoints:
        recordings = {
            cohort: replay_rows(
                checkpoint, args.recordings / f"{cohort}-teacher",
                args.recordings / f"{cohort}.jsonl", fractions
            )
            for cohort in ("code", "chat")
        }
        runs = {cohort: traces for cohort, (traces, _) in recordings.items()}
        if len(runs["code"][0.0]) <= 8 or not runs["chat"][0.0]:
            raise ValueError("expected eight development code traces and both follow-up cohorts")
        output = {}
        for measure, cohort, subset in (
            ("dev", "code", slice(0, 8)),
            ("additional", "code", slice(8, None)),
            ("chat", "chat", slice(None)),
        ):
            report = {}
            classes = recordings[cohort][1]
            for fraction in fractions:
                rows = runs[cohort][fraction][subset]
                positions = sum(len(tokens) - 1 for tokens, _, _ in rows)
                correct = sum(
                    prediction == target
                    for tokens, _, proposals in rows
                    for (prediction, _), target in zip(proposals, tokens[1:], strict=True)
                )
                extra = args.extra_proposal_ms if fraction else 0

                def blend_cost(req, pos, fee=extra, traces=rows, vocabulary=classes):
                    return fee if pos > 0 and traces[req][0][pos] in vocabulary else 0

                report[str(fraction)] = {
                    "top1": correct / positions,
                    "positions": positions,
                    "margin_sweep": {
                        str(margin): {
                            "optimistic": simulate(rows, (margin, 1, 0, 2), costs[cohort]),
                            "extra_cost": simulate(
                                rows, (margin, 1, 0, 2), costs[cohort],
                                supplemental_cost=blend_cost,
                            ),
                        }
                        for margin in (0.75, 1.0, 1.25, 1.5)
                    },
                }
            rescue = {}
            for margin in (0.75, 1.0, 1.25, 1.5):
                for prior_margin in (0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
                    rows, evaluated = rescue_rows(
                        runs[cohort][0.0][subset], runs[cohort][1.0][subset],
                        classes, margin, prior_margin,
                    )
                    policy = (margin, 1, 0, 2)
                    rescue[f"{margin}:{prior_margin}"] = {
                        "optimistic": simulate(rows, policy, costs[cohort]),
                        "extra_cost": simulate(
                            rows, policy, costs[cohort],
                            supplemental_cost=lambda req, pos, mask=evaluated: (
                                args.extra_rescue_ms if mask[req][pos] else 0
                            ),
                        ),
                    }
            output[measure] = {"blend": report, "rescue": rescue}
        results[checkpoint.name] = output
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
