#!/usr/bin/env python3
"""Fit a width policy from the resident drafter's first-token confidence."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from replay_pair_routing import read_lines
from replay_suffix_draft import trial_cost
from train_block_continuation import first_eos_end
from train_context_attention import digest, load_inputs


def features(lm, prompts, recording):
    head = lm.model.embed_tokens.as_linear if lm.args.tie_word_embeddings else lm.lm_head
    result = {}
    for row in read_lines(recording / "sequences.jsonl"):
        name = row["id"]
        if name not in prompts or name in result:
            raise ValueError(f"unexpected teacher request {name}")
        tokens = row["tokens"][: first_eos_end(row["tokens"])]
        prompt = prompts[name]
        inputs = mx.array([prompt + tokens[:-1]], mx.int32)
        hidden = lm.model(inputs)[0, len(prompt) :].astype(mx.float16)
        confidence, picks = [], []
        for start in range(0, len(tokens) - 1, 32):
            scores = head(hidden[start : start + 32]).astype(mx.float32)
            top = mx.topk(scores, 2)
            best = mx.max(top, axis=-1)
            margin = best - mx.min(top, axis=-1)
            log_p = best - mx.logsumexp(scores, axis=-1)
            signal = mx.stack((mx.log1p(margin), mx.maximum(-12.0, log_p)), axis=1)
            pick = mx.argmax(scores, axis=-1)
            mx.eval(signal, pick)
            confidence.extend(signal.tolist())
            picks.extend(pick.tolist())
        hit = np.asarray(picks) == tokens[1:]
        streak = np.zeros(len(hit), dtype=np.int32)
        for pos in range(len(hit) - 2, -1, -1):
            if hit[pos]:
                streak[pos] = min(4, streak[pos + 1] + 1)
        position = np.minimum(np.arange(len(hit)), 64) / 64
        result[name] = (np.column_stack((np.asarray(confidence).reshape(-1, 2), position)), streak)
    if result.keys() != prompts.keys():
        raise ValueError("incomplete teacher scope")
    return list(result.values())


def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -25, 25)))


def standardize(inputs, center, scale):
    return np.column_stack((np.ones(len(inputs)), (inputs - center) / scale))


def fit(dev, strength):
    # The last four positions may be censored by the verifier bonus slot.
    inputs = np.concatenate([x[:-4] for x, _ in dev])
    streak = np.concatenate([s[:-4] for _, s in dev])
    center = inputs.mean(axis=0)
    scale = np.maximum(0.05, inputs.std(axis=0))
    inputs = standardize(inputs, center, scale)
    coefficients = []
    for depth in range(4):
        live = streak >= depth
        data, labels = inputs[live], streak[live] > depth
        if not len(labels):
            raise ValueError(f"no training positions reached depth {depth + 1}")
        beta = np.zeros(inputs.shape[1])
        for _ in range(250):
            penalty = beta.copy()
            penalty[0] = 0
            beta -= 0.2 * (
                data.T @ (sigmoid(data @ beta) - labels) / len(labels) + strength * penalty
            )
        coefficients.append(beta)
    return center, scale, np.stack(coefficients, axis=1)


def simulate(rows, costs, token_value, model=None, fixed=1):
    elapsed, count = 0.0, 0
    rounds = Counter()
    hit_counts = np.minimum(np.arange(5)[:, None], np.arange(5))
    utilities = np.take_along_axis(costs, hit_counts, axis=1) - token_value * (1 + hit_counts)
    for inputs, streak in rows:
        if model is not None:
            center, scale, coefficients = model
            survival = np.cumprod(
                sigmoid(standardize(inputs, center, scale) @ coefficients), axis=1
            )
        pos = 0
        while pos < len(streak):
            room = min(4, len(streak) - pos - 1)
            width = min(fixed, room)
            if model is not None and room:
                outcomes = -np.diff(np.r_[1.0, survival[pos], 0.0])
                width = min(
                    range(1, room + 1),
                    key=lambda w: outcomes @ utilities[w],
                )
            accepted = min(width, int(streak[pos]))
            elapsed += costs[width, accepted]
            rounds[width] += 1
            pos += accepted + 1
        count += len(streak)
    return {"tok_s": count * 1000 / elapsed, "rounds": dict(sorted(rounds.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("small_pack", "verifier_costs", "native_receipt", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--dev", nargs=2, required=True, type=Path)
    parser.add_argument("--heldout", nargs=2, required=True, type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    dev_prompts, held_prompts = (load_inputs(group[0]) for group in (args.dev, args.heldout))
    if dev_prompts.keys() & held_prompts.keys() or (
        {tuple(p) for p in dev_prompts.values()} & {tuple(p) for p in held_prompts.values()}
    ):
        raise ValueError("development and held-out prompts overlap")
    lm = load(str(args.small_pack))[0].language_model
    dev = features(lm, dev_prompts, args.dev[1])
    held = features(lm, held_prompts, args.heldout[1])
    cases = json.loads(args.verifier_costs.read_text())["native_width_profiles"]["cases"]
    profiles = {name: cases[name]["metrics"] for name in ("selective", "stock-relaxed")}
    verify = {
        **profiles["selective"],
        **{k: v for k, v in profiles["stock-relaxed"].items() if int(k.split("-", 1)[0]) > 2},
    }
    arms = json.loads(args.native_receipt.read_text())["native_summary"]["final-lazy-earlier"][
        "widths"
    ]
    proposal = {0: 0.0, **{int(k): v["proposal_ms_per_round"] for k, v in arms.items()}}
    proposal[1] = proposal[2] / 2
    proposal[3] = (proposal[2] + proposal[4]) / 2
    costs = np.array(
        [[trial_cost(verify, w, min(a, w)) + proposal[w] for a in range(5)] for w in range(5)]
    )
    models = {s: fit(dev, s) for s in (0.005, 0.02, 0.08)}
    strength, value = max(
        product(models, (14.0, 16.0, 18.0, 20.0, 22.0)),
        key=lambda pair: simulate(dev, costs, pair[1], models[pair[0]])["tok_s"],
    )
    center, scale, coefficients = models[strength]
    policy = {
        "center": center.tolist(),
        "scale": scale.tolist(),
        "coefficients": coefficients.tolist(),
        "cost_ms": costs.tolist(),
        "token_value_ms": value,
    }
    args.output.write_text(json.dumps(policy, indent=2) + "\n")
    print(
        json.dumps(
            {
                "regularization": strength,
                "token_value_ms": value,
                "dev_prompt_sha256": digest(args.dev[0]),
                "heldout_prompt_sha256": digest(args.heldout[0]),
                "policy_sha256": digest(args.output),
                "results": {
                    name: {
                        "adaptive": simulate(rows, costs, value, models[strength]),
                        "fixed": {w: simulate(rows, costs, value, fixed=w) for w in range(1, 5)},
                    }
                    for name, rows in (("dev", dev), ("heldout", held))
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
