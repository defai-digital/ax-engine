"""Fit a candidate vocabulary for the 0.8B resident, including prompt identifiers."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

EOS = {248044, 248046}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def clipped(tokens):
    for token in tokens:
        if not isinstance(token, int) or not 0 <= token < 248320:
            raise ValueError("invalid target token ID")
        yield token
        if token in EOS:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sequences = read(args.capture / "sequences.jsonl")
    prompt_rows = read(args.capture / "prompts.jsonl")
    prompts = {r["id"]: r["input_ids"] for r in prompt_rows}
    if len(prompts) != len(prompt_rows):
        raise ValueError("duplicate prompt ID")
    names = [r["id"] for r in sequences]
    if len(names) != len(set(names)) or set(names) != prompts.keys():
        raise ValueError("expected one prompt and continuation per unique request")
    dev = set()
    for coding in (True, False):
        group = [n for n in names if n.startswith("long-code-data-") == coding]
        group.sort(key=lambda n: hashlib.sha256(n.encode()).digest())
        dev.update(group[: max(1, len(group) // 5)])
    fit = set(EOS)
    held = []
    for r in sequences:
        tokens = list(clipped(r["tokens"]))
        if r["id"] not in dev:
            fit.update(tokens)
        elif r["id"].startswith("long-code-data-"):
            held.append((set(prompts[r["id"]]), Counter(tokens)))
    if not held:
        raise ValueError("missing coding development examples")
    trials = []
    for size in (256, 1024, 4096, 8192, 16384, 32768, 65536, 98304, 131072):
        common = fit | set(range(size))
        cover = sum(
            n
            for prompt, counts in held
            for token, n in counts.items()
            if token in common or token in prompt
        )
        total = sum(counts.total() for _, counts in held)
        static = sum(n for _, counts in held for token, n in counts.items() if token in common)
        trials.append(
            dict(base_rows=size, rows=len(common), covered=cover, static=static, total=total)
        )
    selected = next((x for x in trials if x["covered"] >= 0.995 * x["total"]), None)
    if selected is None or not selected["total"]:
        raise ValueError("no candidate vocabulary reaches 99.5% coding development coverage")
    ids = sorted(fit | set(range(selected["base_rows"])))
    args.output.write_text(
        json.dumps(dict(tokens=ids, include_prompt_tokens=True), separators=(",", ":")) + "\n"
    )
    print(
        json.dumps(
            dict(
                fit_requests=len(names) - len(dev),
                development=len(dev),
                coding_development=len(held),
                selected=selected,
                trials=trials,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
