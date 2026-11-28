#!/usr/bin/env python3
"""Create matched short and long training scopes from one code teacher capture."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

from finetune_pair_ranker import teacher_recording
from replay_pair_routing import load_draft, ngram_positions
from train_context_attention import digest, load_inputs


def validate_inputs(base, added, excluded):
    ids = set()
    fingerprints = set()
    for scope in (base, added, *excluded):
        sequences = {tuple(tokens) for tokens in scope.values()}
        if (
            len(sequences) != len(scope)
            or ids.intersection(scope)
            or fingerprints.intersection(sequences)
        ):
            raise ValueError("training and evaluation prompts must be unique and disjoint")
        ids.update(scope)
        fingerprints.update(sequences)


def selected(recording, config, prompts):
    states, rows = teacher_recording(recording, config)
    by_id = {row["id"]: row for row in rows}
    if not prompts.keys() <= by_id.keys():
        raise ValueError("missing teacher record for a selected prompt")
    return states, [by_id[name] for name in prompts]


def clipped(records, eos, limit):
    result = []
    for row in records:
        tokens = row["tokens"]
        end = next((i + 1 for i, token in enumerate(tokens) if token in eos), len(tokens))
        stop = min(limit, end)
        if stop < 2:
            continue
        result.append({**row, "tokens": tokens[:stop]})
    return result


def write_scope(output, config, sources):
    width, vocab = config["hidden_size"], config["target_vocab_size"]
    shortlist = set(config["vocabulary"])
    counts = Counter()
    added = Counter()
    with tempfile.TemporaryDirectory(prefix=".scope-", dir=output.parent) as temp:
        path = Path(temp)
        with (
            (path / "states.f32").open("wb") as binary,
            (path / "sequences.jsonl").open("w") as index,
            (path / "prompts.jsonl").open("w") as prompts,
        ):
            for source_index, (states, records, inputs) in enumerate(sources):
                for row in records:
                    name, tokens = row["id"], row["tokens"]
                    start = row["row"]
                    state = states[start : start + len(tokens)]
                    if state.shape != (len(tokens), width):
                        raise ValueError(f"truncated state rows for {name}")
                    state.tofile(binary)
                    index.write(json.dumps({**row, "row": counts["rows"]}) + "\n")
                    prompts.write(json.dumps({"id": name, "input_ids": inputs[name]}) + "\n")
                    for statistics in (counts, added) if source_index else (counts,):
                        statistics["rows"] += len(tokens)
                        statistics["requests"] += 1
                    for label, grams in zip(
                        tokens[1:], ngram_positions(inputs[name], tokens), strict=True
                    ):
                        if not grams:
                            for statistics in (counts, added) if source_index else (counts,):
                                statistics["ngram_misses"] += 1
                                if label in shortlist:
                                    statistics["inside_shortlist_misses"] += 1
        (path / "metadata.json").write_text(
            json.dumps(
                {
                    "version": 1,
                    "hidden_size": width,
                    "vocab_size": vocab,
                    "rows": counts["rows"],
                }
            )
            + "\n"
        )
        path.rename(output)
    return {
        "total": dict(counts),
        "added": dict(added),
        "prompts_sha256": digest(output / "prompts.jsonl"),
        "sequences_sha256": digest(output / "sequences.jsonl"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", nargs=2, type=Path, required=True)
    parser.add_argument("--added", nargs=2, type=Path, required=True)
    parser.add_argument("--exclude", nargs="+", type=Path, required=True)
    parser.add_argument("--eos", nargs="+", type=int, required=True)
    parser.add_argument("--short", type=int, default=24)
    parser.add_argument("--long", type=int, default=96)
    args = parser.parse_args()
    if not 2 <= args.short < args.long:
        parser.error("require 2 <= short < long")
    config, _ = load_draft(args.checkpoint)
    base_inputs = load_inputs(args.base[1])
    added_inputs = load_inputs(args.added[1])
    validate_inputs(base_inputs, added_inputs, [load_inputs(path) for path in args.exclude])
    holdout_ids = set(
        json.loads((args.checkpoint / "training.json").read_text())["holdout_prompts"]
    )
    if holdout_ids.intersection(base_inputs) or holdout_ids.intersection(added_inputs):
        raise ValueError("training requests overlap original ranker holdouts")
    base_states, base_records = selected(args.base[0], config, base_inputs)
    added_states, added_records = selected(args.added[0], config, added_inputs)
    eos = set(args.eos)
    short = clipped(added_records, eos, args.short)
    long = clipped(added_records, eos, args.long)
    if not short or len(short) != len(long):
        raise ValueError("matched short and long scopes need shared nonempty requests")
    if any(
        a["id"] != b["id"] or b["tokens"][: len(a["tokens"])] != a["tokens"]
        for a, b in zip(short, long, strict=True)
    ):
        raise ValueError("short teacher labels must be a prefix of the long capture")
    extended = sum(len(a["tokens"]) < len(b["tokens"]) for a, b in zip(short, long, strict=True))
    args.output.mkdir(exist_ok=False)
    base = (base_states, base_records, base_inputs)
    arms = {"base": write_scope(args.output / "base", config, [base])}
    for name, records in (("short", short), ("long", long)):
        arms[name] = write_scope(
            args.output / name, config, [base, (added_states, records, added_inputs)]
        )
    print(
        json.dumps(
            {
                "short_cap": args.short,
                "long_cap": args.long,
                "eos_ids": sorted(eos),
                "prepared_scopes": arms,
                "raw_added_prompts_sha256": digest(args.added[1]),
                "added_requests_with_later_supervision": extended,
                "raw_added_index_sha256": digest(args.added[0] / "sequences.jsonl"),
                "code_captures_dropped_first_eos": len(added_records) - len(long),
                "capture_requests_stopped_at_eos": sum(
                    any(token in eos for token in row["tokens"]) for row in added_records
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
