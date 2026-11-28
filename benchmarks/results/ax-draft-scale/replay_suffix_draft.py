#!/usr/bin/env python3
"""Replay contiguous request-local drafts using measured MLX verifier costs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluate_second_token import predictions
from replay_pair_routing import load_draft, ngram_positions, read_lines


def suffix_positions(prompt, tokens, context_lengths, depths):
    history = list(prompt) + list(tokens)
    matches = defaultdict(list)
    for end in range(1, len(history)):
        for length in context_lengths:
            if end >= length:
                context = tuple(history[end - length : end])
                matches[context].append(end)
        if end < len(prompt) + 1:
            continue

        candidates = {}
        for depth in depths:
            if end + depth >= len(history):
                continue
            for length in context_lengths:
                if end < length:
                    continue
                context = tuple(history[end - length : end])
                # Only score complete continuations already in the prefix.
                previous = [p for p in matches[context] if p + depth <= end]
                if not previous:
                    continue
                counts = Counter(tuple(history[p : p + depth]) for p in previous)
                recent = {tuple(history[p : p + depth]): p for p in previous}
                winner = max(counts, key=lambda value: (counts[value], recent[value]))
                candidates[depth, length] = (winner, counts[winner], len(previous))
        yield candidates


def hit_count(proposal, actual):
    for index, (draft, expected) in enumerate(zip(proposal, actual[: len(proposal)], strict=True)):
        if draft != expected:
            return index
    return len(proposal)


def trial_cost(timing, depth, accepted):
    rows = depth + 1
    if accepted == depth:
        return timing[f"{rows}-known"]["mean_ms"]
    observed = timing.get(f"{rows}-alter-{accepted}")
    if observed is not None:
        return observed["mean_ms"]
    first = timing[f"{rows}-alter-0"]["mean_ms"]
    last = timing[f"{rows}-alter-{depth - 1}"]["mean_ms"]
    return first + (last - first) * accepted / (depth - 1)


def rows_for_replay(fixtures, recording, checkpoint, context_lengths, depths=(4, 2)):
    prompts = {row["id"]: row["input_ids"] for file in fixtures for row in read_lines(file)}
    teacher = read_lines(recording / "sequences.jsonl")
    for record, (tokens, draft, gap, _) in zip(
        teacher, predictions(checkpoint, recording), strict=True
    ):
        tokens = tokens.tolist()
        prompt = prompts[record["id"]]
        ngrams = list(ngram_positions(prompt, tokens))
        suffixes = list(suffix_positions(prompt, tokens, context_lengths, depths))
        if len(ngrams) != len(suffixes) or len(suffixes) != len(tokens) - 1:
            raise ValueError(f"misaligned trace for {record['id']}")
        yield record["id"], tokens[1:], draft[:, 0].tolist(), gap.tolist(), ngrams, suffixes


def base_actions(position, remaining, draft, gap, ngrams):
    if remaining < 2:
        return (), 0.0
    if ngrams[position]:
        return (ngrams[position][0][0],), 0.0
    return ((draft[position],) if gap[position] >= 1.0 else ()), 0.9


def run_policy(traces, timing, depth, support, fraction):
    counts = Counter()
    elapsed = outputs = doubles = 0
    for _, actual, draft, gap, ngrams, suffixes in traces:
        position = 0
        while position < len(actual):
            remaining = len(actual) - position
            proposal, overhead = base_actions(position, remaining, draft, gap, ngrams)
            for (width, _), (candidate, votes, total) in suffixes[position].items():
                if (
                    width <= depth
                    and remaining > width
                    and votes >= support
                    and votes / total >= fraction
                ):
                    proposal, overhead = candidate, 0.0
                    counts[f"suffix_width_{width}"] += 1
                    break
            accepted = hit_count(proposal, actual[position:])
            counts["rounds"] += 1
            counts["accepted"] += accepted
            doubles += int(len(proposal) > 1 and accepted == len(proposal))
            elapsed += trial_cost(timing, len(proposal), accepted) + overhead
            position += accepted + 1
        outputs += len(actual)
    return {
        **counts,
        "full_suffix_accepts": doubles,
        "tokens_per_round": outputs / counts["rounds"],
        "estimated_tok_s": 1000 * outputs / elapsed,
    }


def oracle_bound(traces, timing, depth, shortlist=None, supported=(1, 2, 4)):
    elapsed = outputs = 0
    selected = Counter()
    for _, actual, draft, gap, ngrams, suffixes in traces:
        cost = [0.0] * (len(actual) + 1)
        path = [0] * len(actual)
        for position in range(len(actual) - 1, -1, -1):
            usable = len(actual) - position - 1
            actions = {()}
            if usable:
                if gap[position] >= 1.0:
                    actions.add((draft[position],))
                actions.update((row[0],) for row in ngrams[position])
            for (width, _), (candidate, _, _) in suffixes[position].items():
                if width <= depth:
                    actions.update(
                        candidate[:length] for length in supported if length <= min(width, usable)
                    )
            matches = {
                len(action)
                for action in actions
                if hit_count(action, actual[position:]) == len(action)
            }
            if shortlist is not None:
                for width in supported:
                    if width <= min(depth, usable) and all(
                        token in shortlist for token in actual[position : position + width]
                    ):
                        matches.add(width)
            path[position], cost[position] = min(
                (
                    (width, trial_cost(timing, width, width) + cost[position + width + 1])
                    for width in matches
                ),
                key=lambda pair: (pair[1], pair[0]),
            )
        position = 0
        while position < len(actual):
            width = path[position]
            selected[str(width)] += 1
            position += width + 1
        elapsed += cost[0]
        outputs += len(actual)
    return {"estimated_tok_s": outputs * 1000 / elapsed, "selected_drafts": selected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("code_recording", type=Path)
    parser.add_argument("chat_recording", type=Path)
    parser.add_argument("--costs", type=Path, help="receipt with a named measured cost table")
    parser.add_argument("--cost-arm", default="baseline")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    costs_file = args.costs or (directory / "oracle-verifier-width-runs.json")
    timing = json.loads(costs_file.read_text())[args.cost_arm]
    suffix_depths = (
        (4, 3, 2) if all("4-known" in timing[cohort] for cohort in ("code", "chat")) else (4, 2)
    )
    supported = (1, *sorted(suffix_depths))
    config, _ = load_draft(args.checkpoint)
    shortlist = set(config["vocabulary"])
    code = list(
        rows_for_replay(
            [
                directory / "mlx-long-code-prompts.jsonl",
                directory / "selective-projection-fresh-prompts.jsonl",
            ],
            args.code_recording,
            args.checkpoint,
            (12, 8, 6, 4, 2),
            suffix_depths,
        )
    )
    chat = list(
        rows_for_replay(
            [directory / "mlx-chat-prompts.jsonl"],
            args.chat_recording,
            args.checkpoint,
            (12, 8, 6, 4, 2),
            suffix_depths,
        )
    )
    results = {}
    settings = [(0, 1, 0.0)] + [
        (depth, support, fraction)
        for depth in sorted(suffix_depths)
        for support in (1, 2)
        for fraction in (0.0, 0.75, 1.0)
    ]
    for cohort, traces, costs in (
        ("development_code", code[:8], timing["code"]),
        ("additional_code", code[8:], timing["code"]),
        ("chat", chat, timing["chat"]),
    ):
        results[cohort] = {
            "prompts": [row[0] for row in traces],
            "policies": {
                f"{depth}:{support}:{fraction}": run_policy(traces, costs, depth, support, fraction)
                for depth, support, fraction in settings
            },
            "oracles": {
                str(depth): oracle_bound(traces, costs, depth, supported=supported)
                for depth in (0, *sorted(suffix_depths))
            },
            "perfect_shortlist": {
                str(depth): oracle_bound(traces, costs, depth, shortlist, supported)
                for depth in supported
            },
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
