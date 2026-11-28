#!/usr/bin/env python3
"""Build deterministic code-only teacher requests from HumanEval problem statements."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

LANGUAGES = ("Python", "Rust", "TypeScript", "Go", "Java", "C++")
FENCES = ("python", "rust", "typescript", "go", "java", "cpp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("human_eval", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    with gzip.open(args.human_eval, "rt") as stream:
        tasks = sorted((json.loads(line) for line in stream), key=lambda x: x["task_id"])
    if (
        args.start < 0
        or args.count < 1
        or args.start + args.count > len(tasks)
        or len({row["task_id"] for row in tasks}) != len(tasks)
    ):
        parser.error("expected a valid sample size and unique HumanEval IDs")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rng = np.random.default_rng(41)
    chosen = rng.permutation(len(tasks))[args.start : args.start + args.count]
    ids_seen = set()
    with args.output.open("x") as output:
        for number, choice in enumerate(chosen, start=args.start):
            row = tasks[int(choice)]
            language = number % len(LANGUAGES)
            statement = row["prompt"].rstrip()
            # Prefill the opening code fence so captured rows emphasize code.
            request = (
                f"Implement the behavior described by the following Python specification "
                f"in {LANGUAGES[language]}. Return a complete function and any required "
                f"imports. Output code only.\n\n{statement}"
            )
            rendered = (
                f"<|im_start|>user\n{request}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                f"```{FENCES[language]}\n"
            )
            tokens = tokenizer.encode(rendered, add_special_tokens=False).ids
            key = tuple(tokens)
            if key in ids_seen or not 1 <= len(tokens) <= 2048:
                raise ValueError("duplicate or unsupported tokenized teacher input")
            ids_seen.add(key)
            task = row["task_id"].removeprefix("HumanEval/")
            output.write(json.dumps({"id": f"long-code-data-{int(task):03}", "input_ids": tokens}))
            output.write("\n")


if __name__ == "__main__":
    main()
