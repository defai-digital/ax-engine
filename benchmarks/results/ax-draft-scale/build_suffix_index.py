#!/usr/bin/env python3
"""Export frozen contiguous AX Draft suffix counts from training-only teacher traces."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from replay_pair_routing import read_lines
from train_context_attention import digest, load_inputs

MIN_CONTEXT = 4
MAX_CONTEXT = 12
MAX_DEPTH = 4


def build(recording, prompts, excluded, *, min_context=MIN_CONTEXT):
    if not 2 <= min_context <= MIN_CONTEXT:
        raise ValueError("minimum suffix context must be between two and four")
    meta = json.loads((recording / "metadata.json").read_text())
    vocab = meta["vocab_size"]
    rows = read_lines(recording / "sequences.jsonl")
    train_ids = {row["id"] for row in rows}
    if len(train_ids) != len(rows) or train_ids != prompts.keys():
        raise ValueError("training prompts must match index recording requests")
    train_tokens = {tuple(ids) for ids in prompts.values()}
    if len(train_tokens) != len(prompts):
        raise ValueError("duplicate training prompts")
    for evaluation in excluded:
        if train_ids.intersection(evaluation) or any(
            tuple(ids) in train_tokens for ids in evaluation.values()
        ):
            raise ValueError("suffix index training overlaps evaluation")
    outcomes = defaultdict(Counter)
    for row in rows:
        sequence = prompts[row["id"]] + row["tokens"]
        if any(type(token) is not int or not 0 <= token < vocab for token in sequence):
            raise ValueError("invalid token in suffix index training")
        for end in range(min_context, len(sequence) - 1):
            continuation = tuple(sequence[end : end + MAX_DEPTH])
            for context in range(min_context, min(MAX_CONTEXT, end) + 1):
                outcomes[tuple(sequence[end - context : end])][continuation] += 1
    return {
        "version": 1 if min_context == MIN_CONTEXT else 2,
        "vocab_size": vocab,
        "rows": [
            [list(context), list(sorted(options.items()))]
            for context, options in sorted(outcomes.items())
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("training_prompts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--min-context",
        type=int,
        default=MIN_CONTEXT,
        help="contexts shorter than four write a replay-only index",
    )
    parser.add_argument("--consensus", action="store_true", help="use the native consensus policy")
    args = parser.parse_args()
    if args.consensus and args.min_context != MIN_CONTEXT:
        parser.error("native consensus requires the default minimum context")
    index = build(
        args.recording,
        load_inputs(args.training_prompts),
        [load_inputs(path) for path in args.exclude],
        min_context=args.min_context,
    )
    if args.consensus:
        index["policy"] = "consensus"
    with args.output.open("x") as file:
        json.dump(index, file, separators=(",", ":"))
        file.write("\n")
    print(
        json.dumps(
            {
                "context_count": len(index["rows"]),
                "continuation_count": sum(len(row[1]) for row in index["rows"]),
                "bytes": args.output.stat().st_size,
                "sha256": digest(args.output),
                "training_prompt_sha256": digest(args.training_prompts),
                "training_index_sha256": digest(args.recording / "sequences.jsonl"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
