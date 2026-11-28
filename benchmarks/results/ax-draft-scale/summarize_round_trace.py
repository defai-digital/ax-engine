#!/usr/bin/env python3
"""Measure where actual AX Draft decode rounds spend time."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median


def read(path, *, direct):
    requests = {}
    for line in path.read_text().splitlines():
        request = json.loads(line)
        name = request["id"]
        if name in requests:
            raise ValueError(f"duplicate request ID {name}")
        trace = request["round_trace"]
        if request["rounds"] != len(trace):
            raise ValueError(f"invalid round count for {name}")
        offset = 1
        for step in trace:
            source = step["source"]
            emitted, accepted = step["emitted"], step["accepted"]
            pair = source in {"ngram", "draft"}
            recheck = step["singleton_recheck"]
            tail = step.get("rechecked_tail", False)
            if (
                step["first_output_index"] != offset
                or step["elapsed_us"] <= 0
                or (direct and source != "direct")
                or (not direct and source not in {
                    "ngram", "draft", "draft_abstained", "draft_terminal",
                })
                or accepted not in (0, 1)
                or (accepted and not pair)
                or (recheck and bool(accepted) != tail)
                or (tail and not recheck)
                or (recheck and not pair)
                or emitted != accepted + 1
                or step["forward_rows"] != (2 + recheck if pair else 1)
            ):
                raise ValueError(f"invalid round trace for {name} at output index {offset}")
            offset += emitted
        if (
            offset != len(request["tokens"])
            or sum(step["accepted"] for step in trace) != request["accepted"]
            or sum(step["forward_rows"] for step in trace) != request["verify_rows"]
            or sum(step["forward_rows"] > 1 for step in trace) != request["draft_rounds"]
            or sum(step["singleton_recheck"] for step in trace) != request.get("verify_fallbacks", 0)
            or sum(step.get("rechecked_tail", False) for step in trace)
            != request.get("pair_tail_rechecks", 0)
        ):
            raise ValueError(f"round totals do not match request summary for {name}")
        requests[name] = request
    if not requests:
        raise ValueError("expected at least one request")
    return requests


def summarize(draft, direct):
    if draft.keys() != direct.keys():
        raise ValueError("draft and direct have different request IDs")
    buckets = defaultdict(list)
    per_request = {}
    for name, request in draft.items():
        reference = direct[name]
        first_difference = next(
            (index for index, (a, b) in enumerate(
                zip(request["tokens"], reference["tokens"], strict=True)
            ) if a != b),
            None,
        )
        # The direct probe produces one token per round. Its first generated
        # anchor comes from prefill and has no decode time.
        direct_us = {step["first_output_index"]: step["elapsed_us"]
                     for step in reference["round_trace"]}
        emitted = 0
        for step in request["round_trace"]:
            outcome = (
                "tail_recheck" if step.get("rechecked_tail", False)
                else "recheck" if step["singleton_recheck"]
                else "accepted" if step["accepted"]
                else "miss" if step["forward_rows"] > 1
                else "single"
            )
            start = step["first_output_index"]
            end = start + step["emitted"]
            aligned_us = None
            # Keep the workload comparison on the shared token stream.
            # A two-token commit can straddle the first divergent token.
            if first_difference is None or end <= first_difference:
                aligned_us = sum(direct_us[index] for index in range(start, end))
            buckets[(step["source"], outcome)].append(
                (step["emitted"], step["elapsed_us"], aligned_us)
            )
            emitted += step["emitted"]
        per_request[name] = {
            "first_difference_zero_based": first_difference,
            "draft_tok_s": emitted / request["decode_seconds"],
            "direct_tok_s": emitted / reference["decode_seconds"],
            "draft_trace_fraction": sum(step["elapsed_us"] for step in request["round_trace"])
            / (1e6 * request["decode_seconds"]),
            "direct_trace_fraction": sum(step["elapsed_us"] for step in reference["round_trace"])
            / (1e6 * reference["decode_seconds"]),
        }
    rows = {}
    direct_us = mean(step["elapsed_us"] for row in direct.values() for step in row["round_trace"])
    for (source, outcome), observations in sorted(buckets.items()):
        aligned = [(elapsed, saved_reference) for _, elapsed, saved_reference in observations
                   if saved_reference is not None]
        rows[f"{source}.{outcome}"] = {
            "rounds": len(observations),
            "emitted": sum(emitted for emitted, _, _ in observations),
            "mean_ms": mean(elapsed for _, elapsed, _ in observations) / 1e3,
            "median_ms": median(elapsed for _, elapsed, _ in observations) / 1e3,
            "aligned_rounds": len(aligned),
            "aligned_delta_ms": sum(elapsed - ref for elapsed, ref in aligned) / 1e3,
        }
    break_even = {}
    abstain = rows.get("draft_abstained.single")
    for source in ("ngram", "draft"):
        hits = [rows[f"{source}.{label}"] for label in ("accepted", "tail_recheck")
                if f"{source}.{label}" in rows]
        misses = [rows[f"{source}.{label}"] for label in ("miss", "recheck")
                  if f"{source}.{label}" in rows]
        if not hits or not misses:
            continue
        miss_count = sum(item["rounds"] for item in misses)
        miss = sum(item["rounds"] * item["mean_ms"] for item in misses) / miss_count
        hit_count = sum(item["rounds"] for item in hits)
        hit = sum(item["rounds"] * item["mean_ms"] for item in hits) / hit_count
        baseline = direct_us / 1e3
        gain = baseline + miss - hit
        # The qualified draft singleton includes learned scoring. Real
        # serving direct and the standalone direct probe can schedule
        # differently, so report a second reference without conflating them.
        abstain_baseline = abstain["mean_ms"] if abstain else None
        abstain_gain = abstain_baseline + miss - hit if abstain else 0
        break_even[source] = {
            "measured_acceptance_fraction": hit_count / (hit_count + miss_count),
            "estimated_break_even_fraction": (miss - baseline) / gain if gain > 0 else None,
            "estimated_break_even_vs_draft_abstention":
                (miss - abstain_baseline) / abstain_gain if abstain_gain > 0 else None,
        }
    emitted = sum(len(row["tokens"]) - 1 for row in direct.values())
    return {
        "pooled_draft_tok_s": emitted / sum(row["decode_seconds"] for row in draft.values()),
        "pooled_direct_tok_s": emitted / sum(row["decode_seconds"] for row in direct.values()),
        "direct_mean_ms": direct_us / 1e3,
        "buckets": rows,
        "break_even": break_even,
        "requests": per_request,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft", type=Path)
    parser.add_argument("direct", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(read(args.draft, direct=False), read(args.direct, direct=True)),
                     indent=2))


if __name__ == "__main__":
    main()
