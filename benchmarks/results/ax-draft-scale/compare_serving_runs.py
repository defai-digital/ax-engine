#!/usr/bin/env python3
"""Validate and summarize matched native MLX serving receipts."""

import argparse
import json
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent
COHORTS = (
    ("code", "mlx-long-code-prompts.jsonl", 256),
    ("code", "selective-projection-fresh-prompts.jsonl", 256),
    ("chat", "mlx-chat-prompts.jsonl", 128),
)
LOAD_MESSAGES = {
    "ax-draft": "Experimental AX Draft loaded",
    "adaptive": "DFlash2 drafter loaded (greedy text requests)",
}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def load_lane(folder, route, expected):
    log = (folder / f"{route}.log").read_text()
    for lane, marker in LOAD_MESSAGES.items():
        if (marker in log) != (lane == route):
            raise ValueError(f"{folder}: unexpected {lane} startup marker for {route}")
    rows = read_jsonl(folder / f"{route}.jsonl")
    observed = [(row["id"], len(row["tokens"])) for row in rows]
    if observed != expected:
        raise ValueError(f"{folder}: prompt order or output budgets differ for {route}")
    for row in rows:
        stats = row["performance"]
        mtp = stats["mtp"]
        count = len(row["tokens"]) - 1
        if (
            row["finish_reason"] != "max_output_tokens"
            or stats["generation_token_count"] != count
            or stats["generation_time_us"] <= 0
            or row["decode_seconds"] <= 0
            or bool(mtp["active"]) != (route != "direct")
            or bool(mtp["draft_tokens"]) != (route != "direct")
            or not 0 <= mtp["accepted_tokens"] <= mtp["draft_tokens"]
        ):
            raise ValueError(f"{folder}: invalid {route} receipt for {row['id']}")
    return rows


def first_difference(tokens, reference):
    return next(
        (
            index
            for index, pair in enumerate(zip(tokens, reference, strict=True), 1)
            if pair[0] != pair[1]
        ),
        None,
    )


def stats(rows, ref):
    n = sum(len(row["tokens"]) - 1 for row in rows)
    stats = [row["performance"] for row in rows]
    mtp = [row["mtp"] for row in stats]
    steps = sum(row["decode_steps"] for row in mtp)
    differences = {
        row["id"]: difference
        for row in rows
        if (difference := first_difference(row["tokens"], ref[row["id"]])) is not None
    }
    return {
        "prompts": len(rows),
        "generation_tokens": n,
        "server_tok_s": n * 1e6 / sum(row["generation_time_us"] for row in stats),
        "stream_tok_s": n / sum(row["decode_seconds"] for row in rows),
        "exact": len(rows) - len(differences),
        "first_differences": differences,
        "drafted": sum(row["draft_tokens"] for row in mtp),
        "accepted": sum(row["accepted_tokens"] for row in mtp),
        "mtp_steps": steps,
        "post_anchor_tokens_per_mtp_step": n / steps if steps else None,
    }


def shared_exact_stats(ids, runs, ref, first, second, summary):
    same = set(ids) - (
        summary[first]["first_differences"].keys() | summary[second]["first_differences"].keys()
    )
    return {
        lane: stats([row for row in runs[lane] if row["id"] in same], ref)
        for lane in (first, second)
    } if same else {}


def summarize(current, prior, additional_drafts=()):
    cohort_ids = {}
    expected = []
    for cohort, file, budget in COHORTS:
        ids = [row["id"] for row in read_jsonl(FIXTURES / file)]
        cohort_ids.setdefault(cohort, []).extend(ids)
        expected.extend((prompt_id, budget) for prompt_id in ids)

    runs = {lane: load_lane(current, lane, expected) for lane in ("direct", "ax-draft", "adaptive")}
    if prior is not None:
        runs["prior-ax-draft"] = load_lane(prior, "ax-draft", expected)
    for name, folder in additional_drafts:
        if not name or name in runs or name in {
            "both_exact", "draft_changes_from_prior", "additional_both_exact"
        }:
            raise ValueError(f"invalid or duplicate AX Draft lane name: {name!r}")
        runs[name] = load_lane(folder, "ax-draft", expected)
    ref = {row["id"]: row["tokens"] for row in runs["direct"]}
    summary = {}
    for cohort, ids in cohort_ids.items():
        summary[cohort] = {
            lane: stats([row for row in rows if row["id"] in ids], ref)
            for lane, rows in runs.items()
        }
        exact = shared_exact_stats(ids, runs, ref, "ax-draft", "adaptive", summary[cohort])
        if exact:
            summary[cohort]["both_exact"] = exact
        if additional_drafts:
            paired = {}
            for name, _ in additional_drafts:
                exact = shared_exact_stats(
                    ids, runs, ref, name, "adaptive", summary[cohort]
                )
                if exact:
                    paired[name] = exact
            summary[cohort]["additional_both_exact"] = paired
        if prior is not None:
            summary[cohort]["draft_changes_from_prior"] = {
                row["id"]: difference
                for row, old in zip(runs["ax-draft"], runs["prior-ax-draft"], strict=True)
                if row["id"] in ids
                if (difference := first_difference(row["tokens"], old["tokens"])) is not None
            }
    return {"summary": summary, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument(
        "--additional-ax-draft", nargs=2, action="append", default=[], metavar=("NAME", "DIR"),
        help="compare another AX Draft checkpoint against the same direct and DFlash2 streams",
    )
    args = parser.parse_args()
    extra = [(name, Path(folder)) for name, folder in args.additional_ax_draft]
    print(json.dumps(summarize(args.current, args.prior, extra), separators=(",", ":")))


if __name__ == "__main__":
    main()
