#!/usr/bin/env python3
"""Compare MLX AX Draft probes with their direct greedy reference."""

import argparse
import json
from pathlib import Path


def read_probe(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: expected one result per prompt")
    return {row["id"]: row for row in rows}


def compare(reference, rows):
    if any("first_audit_difference" in row for row in rows.values()):
        raise ValueError("shadow-audit probes cannot be used for throughput comparisons")
    if rows.keys() != reference.keys():
        raise ValueError("probe prompt IDs differ from the direct reference")
    if any(len(row["tokens"]) != len(reference[key]["tokens"]) for key, row in rows.items()):
        raise ValueError("probe output lengths differ from the direct reference")
    differences = {}
    for key, row in rows.items():
        for position, (expected, actual) in enumerate(
            zip(reference[key]["tokens"], row["tokens"], strict=True), start=1
        ):
            if actual != expected:
                differences[key] = {"position": position, "expected": expected, "actual": actual}
                break
    tokens = sum(len(row["tokens"]) - 1 for row in rows.values())
    rounds = sum(row["rounds"] for row in rows.values())
    decode = sum(row["decode_seconds"] for row in rows.values())
    report = {
        "matched": len(rows) - len(differences),
        "prompts": len(rows),
        "first_differences": differences,
        "decode_tokens": tokens,
        "decode_tok_s": tokens / decode,
        "decode_tokens_per_round": tokens / rounds,
        "rounds": rounds,
        "draft_rounds": sum(row.get("draft_rounds", 0) for row in rows.values()),
        "accepted": sum(row["accepted"] for row in rows.values()),
    }
    if all("profile" in row for row in rows.values()):
        report["profile_seconds"] = {
            phase: sum(row["profile"][phase] for row in rows.values())
            for phase in next(iter(rows.values()))["profile"]
        }
    if all("prefill_seconds" in row for row in rows.values()):
        report["prefill_seconds"] = sum(row["prefill_seconds"] for row in rows.values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direct", type=Path)
    parser.add_argument("probes", nargs="+", type=Path)
    args = parser.parse_args()
    direct = read_probe(args.direct)
    reference = compare(direct, direct)
    if reference["draft_rounds"]:
        parser.error("the reference must use direct greedy decoding")
    results = {}
    for path in args.probes:
        report = compare(direct, read_probe(path))
        report["decode_speedup"] = report["decode_tok_s"] / reference["decode_tok_s"]
        results[str(path)] = report
    print(json.dumps({"direct": reference, "comparisons": results}, indent=2))
    return int(any(report["first_differences"] for report in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
