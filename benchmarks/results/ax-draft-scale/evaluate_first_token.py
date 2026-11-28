#!/usr/bin/env python3
"""Compare first-token draft checkpoints at the serving proposal threshold."""

import argparse
import json
import math
from pathlib import Path

from replay_pair_routing import load, load_draft, simulate


def proposal_counts(rows, shortlist, margin_threshold):
    correct = confident_correct = outside = confident_outside = 0
    for tokens, _, proposals in rows:
        for (prediction, margin), target in zip(proposals, tokens[1:], strict=True):
            correct += prediction == target
            confident_correct += prediction == target and margin >= margin_threshold
            if target not in shortlist:
                outside += 1
                confident_outside += margin >= margin_threshold
    return {
        "correct_above_margin": confident_correct,
        "outside_shortlist": outside,
        "outside_shortlist_above_margin": confident_outside,
    }, correct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("costs", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--proposal-margins", type=float, nargs="+")
    args = parser.parse_args()
    if len({path.name for path in args.checkpoints}) != len(args.checkpoints):
        parser.error("checkpoint directory names must be distinct")
    if args.proposal_margins and any(
        not math.isfinite(value) or value < 0 for value in args.proposal_margins
    ):
        parser.error("proposal margins must be finite and nonnegative")
    costs = json.loads(args.costs.read_text())["baseline"]
    out = {}
    for path in args.checkpoints:
        cfg, weights = load_draft(path)
        code = load(
            args.recordings / "code-teacher",
            args.recordings / "code.jsonl",
            cfg["vocabulary"],
            weights,
        )
        chat = load(
            args.recordings / "chat-teacher",
            args.recordings / "chat.jsonl",
            cfg["vocabulary"],
            weights,
        )
        if len(code) <= 8 or not chat:
            raise ValueError("expected eight development code traces and both follow-up cohorts")
        result = {}
        shortlist = set(cfg["vocabulary"])
        serving_margin = cfg.get("proposal_margin", 1.0)
        for key, rows, cohort in (
            ("dev", code[:8], "code"),
            ("followup", code[8:], "code"),
            ("chat", chat, "chat"),
        ):
            positions = sum(len(tokens) - 1 for tokens, _, _ in rows)
            counts, hits = proposal_counts(rows, shortlist, serving_margin)
            result[key] = {
                "top1": hits / positions,
                "positions": positions,
                **counts,
                "fixed": simulate(rows, (serving_margin, 1, 0, 2), costs[cohort]),
            }
            if args.proposal_margins:
                result[key]["proposal_margin_sweep"] = {
                    str(value): {
                        **simulate(rows, (value, 1, 0, 2), costs[cohort]),
                        **proposal_counts(rows, shortlist, value)[0],
                    }
                    for value in args.proposal_margins
                }
        out[path.name] = result
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
