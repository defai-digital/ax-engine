#!/usr/bin/env python3
"""Price oracle width selection for a resident drafter on canonical MLX states."""

import argparse
import json
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from replay_pair_routing import read_lines
from replay_suffix_draft import trial_cost
from train_block_continuation import first_eos_end
from train_context_attention import load_inputs


def best_path(hits, costs, proposal):
    count = len(hits)
    elapsed = [0.0] * (count + 1)
    actions = [(0, 0)] * count
    for position in range(count - 1, -1, -1):
        room = min(4, count - position - 1)
        prefix = 0
        while prefix < room and hits[position + prefix]:
            prefix += 1
        elapsed[position], chosen = min(
            (
                trial_cost(costs, width, min(width, prefix))
                + proposal[width]
                + elapsed[position + min(width, prefix) + 1],
                width,
            )
            for width in range(room + 1)
        )
        actions[position] = (chosen, min(chosen, prefix))
    widths = Counter()
    position = 0
    while position < count:
        width, accepted = actions[position]
        widths[width] += 1
        position += accepted + 1
    return elapsed[0], widths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("small_pack", "prompts", "teacher", "verifier_costs", "native_receipt"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    profile = json.loads(args.verifier_costs.read_text())["later_verifier"]
    costs = {
        **profile["selective"],
        **{
            key: value
            for key, value in profile["stock-relaxed"].items()
            if int(key.split("-", 1)[0]) > 2
        },
    }
    native = json.loads(args.native_receipt.read_text())
    measured = native["native_summary"]["final-lazy-later"]["widths"]
    proposer = {0: 0.0, **{int(k): v["proposal_ms_per_round"] for k, v in measured.items()}}
    proposer[3] = (proposer[2] + proposer[4]) / 2
    lm = load(str(args.small_pack))[0].language_model
    head = lm.model.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head
    prompts = load_inputs(args.prompts)
    hits = []
    ids = set()
    for record in read_lines(args.teacher / "sequences.jsonl"):
        name = record["id"]
        if name not in prompts or name in ids:
            raise ValueError(f"unknown or duplicated request {name}")
        ids.add(name)
        tokens = record["tokens"][: first_eos_end(record["tokens"])]
        if len(tokens) <= 1:
            continue
        prefix = prompts[name]
        encoded = mx.array([prefix + tokens[:-1]], mx.int32)
        hidden = lm.model(encoded)[0, len(prefix) :].astype(mx.float16)
        hits.append(np.asarray(mx.argmax(head(hidden), axis=-1)) == tokens[1:])
    if ids != prompts.keys() or not hits:
        raise ValueError("incomplete teacher scope")
    out = {}
    for name, prices in (("free", dict.fromkeys(range(5), 0.0)), ("measured", proposer)):
        elapsed = 0.0
        widths = Counter()
        for result in hits:
            ms, rounds = best_path(result, costs, prices)
            elapsed += ms
            widths.update(rounds)
        out[name] = {
            "ideal_tok_s": 1000 * sum(map(len, hits)) / elapsed,
            "rounds_by_width": dict(sorted(widths.items())),
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
