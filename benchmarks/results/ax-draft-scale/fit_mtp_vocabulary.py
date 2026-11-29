"""Fit a compact greedy draft readout for the pinned Qwen 3.8 27B target."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

EOS = {248044, 248046}


def continuation(tokens):
    for token in tokens:
        if not 0 <= token < 248320:
            raise ValueError("teacher token outside target vocabulary")
        yield token
        if token in EOS:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", type=Path)
    parser.add_argument(
        "--excluded-ids", type=Path, help="JSON list overriding the stratified development split"
    )
    parser.add_argument("--base-rows", type=int, choices=(8192, 98304), default=98304)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bias-scale", type=float, default=0.1)
    args = parser.parse_args()
    if not math.isfinite(args.bias_scale) or abs(args.bias_scale) > 4:
        parser.error("bias scale must be finite and between -4 and 4")
    rows = [json.loads(line) for line in args.sequences.read_text().splitlines()]
    if args.excluded_ids:
        excluded = set(json.loads(args.excluded_ids.read_text()))
    else:
        excluded = set()
        for coding in (True, False):
            group = [r["id"] for r in rows if r["id"].startswith("long-code-data-") == coding]
            group.sort(key=lambda name: hashlib.sha256(name.encode()).digest())
            excluded.update(group[: max(1, len(group) // 5)])
    all_counts, code, dev = Counter(), Counter(), Counter()
    seen = set()
    for record in rows:
        name = record["id"]
        if name in seen:
            raise ValueError(f"duplicate sequence {name}")
        seen.add(name)
        tokens = list(continuation(record["tokens"]))
        if name in excluded:
            dev.update(tokens)
            continue
        all_counts.update(tokens)
        if name.startswith("long-code-data-"):
            code.update(tokens)
    if not excluded <= seen or not code or not dev:
        raise ValueError("incomplete fit or development partition")
    # Low-numbered tokenizer rows cover punctuation, bytes, and common subwords.
    ids = sorted(set(range(args.base_rows)) | all_counts.keys() | EOS)
    size = len(set(range(8192)) | all_counts.keys() | EOS)
    prior_ratio = (all_counts.total() + size) / (code.total() + size)
    bias = [
        args.bias_scale
        * max(-2, min(2, math.log(prior_ratio * (1 + code[t]) / (1 + all_counts[t]))))
        if t < 8192 or t in all_counts or t in EOS
        else 0.0
        for t in ids
    ]
    args.output.write_text(
        json.dumps(dict(schema="ax-qwen38-27b-mtp-readout-v1", tokens=ids, bias=bias)) + "\n"
    )
    print(
        json.dumps(
            dict(
                fit_requests=len(seen - excluded),
                dev_requests=len(excluded),
                rows=len(ids),
                dev_covered=sum(dev[t] for t in ids),
                dev_tokens=dev.total(),
            )
        )
    )


if __name__ == "__main__":
    main()
