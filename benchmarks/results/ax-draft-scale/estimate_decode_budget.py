#!/usr/bin/env python3
"""Price fixed-route AX Draft speedups against the historical DFlash2 decode rate."""

import argparse
import json
from pathlib import Path


def read_lane(path, name):
    return json.loads(path.read_text())["runs"][name]


def throughput(rows):
    tokens = micros = 0
    for row in rows:
        performance = row["performance"]
        count = performance["generation_token_count"]
        elapsed = performance["generation_time_us"]
        if count <= 0 or count != len(row["tokens"]) - 1 or elapsed <= 0:
            raise ValueError(f"invalid post-anchor decode timer for {row['id']}")
        tokens += count
        micros += elapsed
    if not tokens:
        raise ValueError("empty serving lane")
    return tokens, micros / 1e6


def decode_budget(native, probe, reference):
    for row, ref in zip(native, reference, strict=True):
        if (row["id"], len(row["tokens"])) != (ref["id"], len(ref["tokens"])):
            raise ValueError("native and reference prompt IDs or token budgets differ")
    pairs = singletons = rechecks = 0
    for row, check in zip(native, probe, strict=True):
        mtp = row["performance"]["mtp"]
        if (
            row["id"] != check["id"]
            or row["tokens"] != check["tokens"]
            or mtp["draft_tokens"] != check["draft_rounds"]
            or mtp["accepted_tokens"] != check["accepted"]
            or mtp["decode_steps"] != check["rounds"]
        ):
            raise ValueError(f"native and probe route differ for {row['id']}")
        rounds = check["rounds"]
        attempts = check["draft_rounds"]
        accepted = check["accepted"]
        retries = check["verify_fallbacks"]
        if not (
            0 <= retries <= attempts - accepted <= attempts <= rounds
            and check["verify_rows"] == rounds + attempts + retries
            and len(row["tokens"]) - 1 == rounds + accepted
        ):
            raise ValueError(f"invalid one-draft route counters for {row['id']}")
        pairs += attempts
        rechecks += retries
        singletons += rounds - attempts + retries
    tokens, native_seconds = throughput(native)
    ref_tokens, ref_seconds = throughput(reference)
    goal_seconds = tokens * ref_seconds / ref_tokens
    to_save = max(native_seconds - goal_seconds, 0.0)
    return {
        "tokens": tokens,
        "native_tok_s": tokens / native_seconds,
        "reference_tok_s": ref_tokens / ref_seconds,
        "native_seconds": native_seconds,
        "target_seconds": goal_seconds,
        "seconds_to_save": to_save,
        "pair_attempts": pairs,
        "singleton_invocations": singletons,
        "singleton_rechecks": rechecks,
        "pair_only_ms_per_call": to_save * 1000 / pairs if pairs else None,
        "singleton_only_ms_per_call": to_save * 1000 / singletons if singletons else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    directory = Path(__file__).resolve().parent
    parser.add_argument("--native", type=Path, default=directory / "verifier-scheduling-runs.json")
    parser.add_argument("--probe", type=Path, default=directory / "rival-routing-runs.json")
    parser.add_argument("--reference", type=Path, default=directory / "pair-sync-serving-runs.json")
    args = parser.parse_args()
    native = read_lane(args.native, "full-layer")
    reference = read_lane(args.reference, "adaptive")
    out = {}
    for cohort, selection in (("code", slice(0, 14)), ("chat", slice(14, None))):
        probe = read_lane(args.probe, f"probe-{cohort}-1")
        out[cohort] = decode_budget(native[selection], probe, reference[selection])
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
