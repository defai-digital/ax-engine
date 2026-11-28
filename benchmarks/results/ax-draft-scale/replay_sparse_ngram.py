#!/usr/bin/env python3
"""Replay one-token proposals from sparse contexts in the committed request prefix."""

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from replay_pair_routing import draft_logits, load, load_draft, read_lines, simulate

OFFSETS = (
    (0, 2, 3), (0, 1, 3), (0, 2, 4), (0, 1, 4),
    (0, 2), (0, 3), (0, 4), (0, 5), (0, 8), (0,),
)


def matches(prompt, tokens):
    # Add a continuation only after it is committed, including the anchor.
    full = prompt + tokens
    tables = {pattern: defaultdict(Counter) for pattern in OFFSETS}
    for end, token in enumerate(full[:-1]):
        candidates = []
        for pattern, table in tables.items():
            if end > pattern[-1]:
                context = tuple(full[end - 1 - offset] for offset in pattern)
                counters = table[context]
                # Reinsert on observation so equal supports pick the latest.
                count = counters.pop(token, 0)
                counters[token] = count + 1
            if end >= len(prompt) and end >= pattern[-1]:
                context = tuple(full[end - offset] for offset in pattern)
                counters = table.get(context)
                if counters:
                    prediction = max(reversed(counters), key=counters.get)
                    candidates.append(
                        (len(pattern), prediction, counters[prediction], counters.total())
                    )
        if end >= len(prompt):
            yield candidates


def train_static_table(recording, training_prompts, excluded, excluded_inputs):
    prompts = {}
    for file in training_prompts:
        for row in read_lines(file):
            if row["id"] in prompts:
                raise ValueError(f"duplicate training prompt: {row['id']}")
            prompts[row["id"]] = row["input_ids"]
    tables = defaultdict(Counter)
    used_prompts = observations = 0
    for row in read_lines(recording / "sequences.jsonl"):
        if row["id"] in excluded:
            continue
        prefix = prompts[row["id"]]
        if tuple(prefix) in excluded_inputs:
            continue
        full = prefix + row["tokens"]
        for end in range(len(prefix), len(full)):
            for length in range(2, min(end, 6) + 1):
                tables[tuple(full[end - length:end])][full[end]] += 1
        used_prompts += 1
        observations += len(row["tokens"])
    static = {}
    for context, counters in tables.items():
        # Break equal counts by smallest token ID, independent of file order.
        prediction = min(counters, key=lambda token: (-counters[token], token))
        static[context] = (len(context), prediction, counters[prediction], counters.total())
    return static, {
        "prompts": used_prompts, "observations": observations, "contexts": len(static),
    }


def static_matches(prompt, tokens, table):
    full = prompt + tokens
    for end in range(len(prompt) + 1, len(full)):
        yield [
            row
            for length in range(2, min(end, 6) + 1)
            if (row := table.get(tuple(full[end - length:end]))) is not None
        ]


def raw_scores(states, anchors, vocabulary, weights):
    return np.concatenate(list(draft_logits(states, anchors, vocabulary, weights)))


def best_scores(logits, vocabulary):
    indices = np.argmax(logits, axis=1)
    rows = np.arange(len(indices))
    runner_up = np.partition(logits, -2, axis=1)[:, -2]
    margins = logits[rows, indices] - runner_up
    return list(zip(vocabulary[indices].tolist(), margins.tolist(), strict=True))


def replay_rows(directory, cohort, config, weights, lookup):
    prompt_file = directory / f"{cohort}.jsonl"
    recording = directory / f"{cohort}-teacher"
    prompts = {row["id"]: row["input_ids"] for row in read_lines(prompt_file)}
    vocabulary = np.asarray(config["vocabulary"])
    return [
        (t, ngrams, best_scores(logits, vocabulary), list(lookup(prompts[row["id"]], t)), logits)
        for row, (t, ngrams, logits) in zip(
            read_lines(recording / "sequences.jsonl"),
            load(recording, prompt_file, config["vocabulary"], weights, scorer=raw_scores),
            strict=True,
        )
    ]


def add_candidates(rows, policy):
    width, support, confidence = policy
    for tokens, ngrams, predictions, sparse, _ in rows:
        merged = []
        for ordinary, matches_at_anchor in zip(ngrams, sparse, strict=True):
            if ordinary or not width:
                merged.append(ordinary)
                continue
            best = max(
                (
                    (length, count, count / total, token)
                    for length, token, count, total in matches_at_anchor
                    if length >= width and count >= support and count / total >= confidence
                ),
                key=lambda row: row[:3],
                default=None,
            )
            merged.append([(best[3], best[1], best[2], 2)] if best else [])
        yield tokens, merged, predictions


def hindsight(rows, timing):
    direct = timing["1-known"]["mean_ms"]
    hit = timing["2-known"]["mean_ms"]
    baseline_ms = expanded_ms = generated = newly_covered = 0
    for tokens, ngrams, predictions, extra, _ in rows:
        length = len(tokens) - 1
        baseline = [0.0] * (length + 1)
        expanded = baseline.copy()
        for position in reversed(range(length)):
            target = tokens[position + 1]
            base_match = predictions[position][0] == target or any(
                cand[0] == target for cand in ngrams[position]
            )
            extra_match = not ngrams[position] and any(
                cand[1] == target for cand in extra[position]
            )
            baseline[position] = direct + baseline[position + 1]
            expanded[position] = direct + expanded[position + 1]
            if position + 1 < length:
                if base_match:
                    baseline[position] = min(baseline[position], hit + baseline[position + 2])
                if base_match or extra_match:
                    expanded[position] = min(expanded[position], hit + expanded[position + 2])
                newly_covered += int(extra_match and not base_match)
        baseline_ms += baseline[0]
        expanded_ms += expanded[0]
        generated += length
    return {
        "baseline_estimated_tps": 1000 * generated / baseline_ms,
        "expanded_estimated_tps": 1000 * generated / expanded_ms,
        "newly_covered_positions": newly_covered,
    }


def score_with_votes(rows, vocabulary, strength, min_width):
    classes = {token: index for index, token in enumerate(vocabulary)}
    for tokens, ngrams, predictions, extra, logits in rows:
        adjusted = list(predictions)
        for position, (ordinary, evidence) in enumerate(zip(ngrams, extra, strict=True)):
            if ordinary:
                continue
            boosts = {}
            for width, token, support, total in evidence:
                if width >= min_width and token in classes:
                    column = classes[token]
                    # Multiple related contexts are correlated. Use their strongest vote once.
                    weighted_vote = np.log1p(support) * support / total
                    boosts[column] = max(boosts.get(column, 0), weighted_vote)
            if boosts:
                scores = logits[position:position + 1].copy()
                for column, boost in boosts.items():
                    scores[0, column] += strength * boost
                adjusted[position] = best_scores(scores, vocabulary)[0]
        yield tokens, ngrams, adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("costs", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--training-recording", type=Path)
    parser.add_argument("--training-prompts", type=Path, nargs="+")
    args = parser.parse_args()
    if bool(args.training_recording) != bool(args.training_prompts):
        parser.error("--training-recording and --training-prompts must be supplied together")
    config, weights = load_draft(args.checkpoint)
    lookup = matches
    metadata = {}
    if args.training_recording is not None:
        evaluation = [
            row
            for cohort in ("code", "chat")
            for row in read_lines(args.recordings / f"{cohort}.jsonl")
        ]
        native_holdouts = json.loads((args.checkpoint / "training.json").read_text())
        table, metadata = train_static_table(
            args.training_recording, args.training_prompts,
            {row["id"] for row in evaluation} | set(native_holdouts["holdout_prompts"]),
            {tuple(row["input_ids"]) for row in evaluation},
        )
        if not table:
            raise ValueError("empty training continuation table")

        def lookup(prompt, tokens):
            return static_matches(prompt, tokens, table)

    datasets = {
        cohort: replay_rows(args.recordings, cohort, config, weights, lookup)
        for cohort in ("code", "chat")
    }
    if len(datasets["code"]) <= 8 or not datasets["chat"]:
        raise ValueError("expected eight development code traces and both follow-up cohorts")
    costs = json.loads(args.costs.read_text())["layer"]
    groups = {
        "development_code": (datasets["code"][:8], costs["code"]),
        "additional_code": (datasets["code"][8:], costs["code"]),
        "chat": (datasets["chat"], costs["chat"]),
    }
    widths = (2, 3, 4, 5) if metadata else (1, 2, 3)
    policies = [(0, 0, 0.0), *itertools.product(widths, (1, 2, 3), (0.5, 0.75, 1.0))]
    output = {}
    bounds = {}
    ranker_results = {}
    ranker_baseline = {}
    for cohort, (rows, timing) in groups.items():
        bounds[cohort] = hindsight(rows, timing)
        output[cohort] = {}
        for policy in policies:
            augmented = list(add_candidates(rows, policy))
            result = simulate(augmented, (1.0, 1, 0, 2), timing)
            result["all_extra_eligible"] = sum(
                not old and bool(new)
                for original, updated in zip(rows, augmented, strict=True)
                for old, new in zip(original[1], updated[1], strict=True)
            )
            output[cohort][str(policy)] = result
        ranker_results[cohort] = {}
        vocabulary = np.asarray(config["vocabulary"])
        margins = (0.75, 1.0, 1.25, 1.5)
        base = list(add_candidates(rows, (0, 0, 0.0)))
        ranker_baseline[cohort] = {
            str(margin): simulate(base, (margin, 1, 0, 2), timing) for margin in margins
        }
        for strength, min_width in itertools.product((0.25, 0.5, 1.0, 2.0, 4.0), widths):
            adjusted = list(score_with_votes(rows, vocabulary, strength, min_width))
            for margin in margins:
                ranker_results[cohort][str((strength, min_width, margin))] = simulate(
                    adjusted, (margin, 1, 0, 2), timing,
                )
    selected = max(
        output["development_code"], key=lambda key: output["development_code"][key]["estimated_tps"]
    )
    selected_rerank = max(
        ranker_results["development_code"],
        key=lambda key: ranker_results["development_code"][key]["estimated_tps"],
    )
    print(json.dumps({
        "training": metadata, "cohorts": output, "hindsight": bounds, "selected_on_code": selected,
        "rerank": ranker_results, "rerank_baseline": ranker_baseline,
        "rerank_selected_on_code": selected_rerank,
    }, indent=2))


if __name__ == "__main__":
    main()
