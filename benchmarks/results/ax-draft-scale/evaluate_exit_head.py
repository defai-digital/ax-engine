#!/usr/bin/env python3
"""Replay target early-exit proposals on greedy teacher rows using MLX."""

import argparse
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from train_projected_readout import HEAD, load_packed

FINAL_NORM = "language_model.model.norm.weight"


@dataclass
class Cohort:
    states: np.memmap
    rows: np.ndarray
    gold: np.ndarray
    lengths: list[int]
    ids: set[str]
    layers: tuple[int, ...]

    @classmethod
    def load(cls, path, hidden, vocab, eos=()):
        meta = json.loads((path / "metadata.json").read_text())
        layers = tuple(meta["tap_layers"])
        width = hidden * (len(layers) + 1)
        if (meta["version"], meta["hidden_size"], meta["vocab_size"]) != (2, width, vocab):
            raise ValueError(f"incompatible teacher metadata in {path}")
        state_file = path / "states.f32"
        if state_file.stat().st_size != meta["rows"] * width * 4:
            raise ValueError(f"wrong state file size in {path}")
        rows, gold, lengths, ids = [], [], [], set()
        offset = 0
        for line in (path / "sequences.jsonl").read_text().splitlines():
            row = json.loads(line)
            tokens = row["tokens"]
            if row["row"] != offset or row["id"] in ids or len(tokens) < 2:
                raise ValueError(f"invalid sequence in {path}")
            offset += len(tokens)
            stop = next((i + 1 for i, token in enumerate(tokens) if token in eos), len(tokens))
            # A row emits its token. Start after the generated anchor.
            rows.extend(range(row["row"] + 1, row["row"] + stop))
            gold.extend(tokens[1:stop])
            lengths.append(stop - 1)
            ids.add(row["id"])
        if offset != meta["rows"] or not rows or min(gold) < 0 or max(gold) >= vocab:
            raise ValueError(f"incomplete or invalid teacher scope in {path}")
        states = np.memmap(state_file, dtype="<f4", mode="r", shape=(offset, width))
        return cls(states, np.asarray(rows), np.asarray(gold), lengths, ids, layers)

    def features(self, section, hidden):
        start = section * hidden
        return mx.array(self.states[self.rows, start : start + hidden])


def sequential_replay(hits, lengths, width):
    """Count committed drafts before the first miss and one verified token per round."""
    attempts = np.zeros(width + 1, dtype=int)
    accepted = 0
    start = 0
    for length in lengths:
        position = start
        end = start + length
        while position < end:
            # Reserve one token for the exact verifier, including at the boundary.
            proposals = min(width, end - position - 1)
            attempts[proposals] += 1
            prefix = 0
            while prefix < proposals and hits[position + prefix]:
                prefix += 1
            accepted += prefix
            position += prefix + 1
        start = end
    if start != len(hits) or int(attempts.sum()) + accepted != start:
        raise ValueError("inconsistent replay rows")
    return {"rounds_by_draft_width": attempts.tolist(), "accepted": accepted}


def classify(scores, features, batch=32):
    picks = []
    for start in range(0, len(features), batch):
        logits = scores(features[start : start + batch])
        top = mx.argmax(logits, axis=-1)
        finite = mx.all(mx.isfinite(logits))
        mx.eval(top, finite)
        if not finite.item():
            raise ValueError(f"nonfinite readout at batch starting {start}")
        picks.append(np.asarray(top))
    return np.concatenate(picks)


def timing_ms(scores, sample):
    for _ in range(10):
        mx.eval(mx.argmax(scores(sample), axis=-1))
    times = []
    for _ in range(30):
        start = perf_counter_ns()
        mx.eval(mx.argmax(scores(sample), axis=-1))
        times.append((perf_counter_ns() - start) / 1e6)
    return median(times)


def train_exit(features, gold, vocabulary, steps, eps):
    target = mx.array(np.searchsorted(vocabulary, gold).astype(np.int32))
    model = nn.Sequential(
        nn.Linear(features.shape[1], 192), nn.SiLU(), nn.Linear(192, len(vocabulary))
    )
    optimizer = optim.AdamW(learning_rate=0.001, weight_decay=0.01)
    features = mx.fast.rms_norm(features, None, eps)

    def loss(model, inputs, expected):
        scores = model(inputs)
        return nn.losses.cross_entropy(scores, expected, reduction="mean")

    evaluate = nn.value_and_grad(model, loss)
    rng = np.random.default_rng(19)
    for _ in range(steps):
        batch = mx.array(rng.integers(0, len(gold), 96, dtype=np.int32))
        _, grads = evaluate(model, features[batch], target[batch])
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    return model


def summarize(cohort, picks):
    hits = picks == cohort.gold
    return {
        "requests": len(cohort.lengths),
        "positions": len(picks),
        "hits": int(hits.sum()),
        "replay": {width: sequential_replay(hits, cohort.lengths, width) for width in (1, 2, 4)},
    }


def price_replay(result, timing_rows):
    """Price a staged schedule with one full graph build and singleton tail per round."""
    warmup = 4
    direct = median(t for row in timing_rows for t in row["direct_us"][warmup:]) / 1000
    costs = {}
    for depth, exit_result in result["exits"].items():
        rows = [
            t
            for prompt in timing_rows
            for split in prompt["splits"]
            if split["depth"] == int(depth)
            for t in split["rows"][warmup:]
        ]
        prefix = median(row["prefix_eval_us"] for row in rows) / 1000
        tail = median(row["tail_eval_us"] for row in rows) / 1000
        build = median(row["build_us"] for row in rows) / 1000
        costs[depth] = {
            "samples": len(rows),
            "prefix_eval_ms": prefix,
            "tail_eval_ms": tail,
            "graph_build_ms": build,
            "conditional_tok_s": {},
        }
        for name, modes in exit_result["cohorts"].items():
            throughput = {}
            for mode, screen in modes.items():
                head = 0.0 if mode == "oracle" else exit_result["standalone_readout_ms"][mode]
                prices = {}
                for width, replay in screen["replay"].items():
                    rounds = replay["rounds_by_draft_width"]
                    if sum(rounds) + replay["accepted"] != screen["positions"]:
                        raise ValueError(f"wrong token count for {name}/{mode}/{width}")
                    elapsed = rounds[0] * direct + sum(
                        count * ((drafts + 1) * prefix + drafts * head + tail + build)
                        for drafts, count in enumerate(rounds[1:], start=1)
                    )
                    prices[width] = screen["positions"] * 1000 / elapsed
                throughput[mode] = prices
            costs[depth]["conditional_tok_s"][name] = throughput
    return {"direct_ms": direct, "warmup_per_prompt": warmup, "exits": costs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("recordings", type=Path, help="directory containing train and eval traces")
    parser.add_argument("--eval", nargs="+", default=["code", "fresh", "blind", "chat"])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--profile", type=Path, help="optional native --profile-exits JSONL")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("steps must be positive")
    mx.set_default_device(mx.gpu)
    pack_config = json.loads((args.pack / "config.json").read_text())
    config = pack_config["text_config"]
    eos = pack_config["eos_token_id"]
    eos = {eos} if isinstance(eos, int) else set(eos)
    hidden, vocab = config["hidden_size"], config["vocab_size"]
    train = Cohort.load(args.recordings / "train", hidden, vocab, eos)
    cohorts = {
        name: Cohort.load(
            args.recordings / name, hidden, vocab, eos if name in ("fresh", "blind") else ()
        )
        for name in args.eval
    }
    for name, cohort in cohorts.items():
        if train.ids & cohort.ids or train.layers != cohort.layers:
            raise ValueError(f"training overlap or mismatched taps for {name}")
    vocabulary = np.unique(train.gold)
    packed, rule = load_packed(args.pack, HEAD)
    index = json.loads((args.pack / "model.safetensors.index.json").read_text())["weight_map"]
    norm = mx.load(str(args.pack / index[FINAL_NORM]))[FINAL_NORM].astype(mx.float32)
    eps = config["rms_norm_eps"]

    def readout(features):
        return mx.quantized_matmul(features.astype(mx.float16), *packed, transpose=True, **rule)

    def lens(features):
        return readout(mx.fast.rms_norm(features, norm, eps))

    final_control = {}
    for name, cohort in cohorts.items():
        final = cohort.features(len(train.layers), hidden)
        batched = classify(readout, final)
        misses = np.flatnonzero(batched != cohort.gold)
        singleton_misses = sum(
            classify(readout, final[i : i + 1])[0] != cohort.gold[i] for i in misses
        )
        if singleton_misses > 0.01 * len(final):
            raise ValueError(
                f"final readout disagrees at {singleton_misses}/{len(final)} for {name}"
            )
        final_control[name] = {
            "batch_disagreements": len(misses),
            "singleton_disagreements_among_batch_misses": int(singleton_misses),
            "positions": len(final),
        }

    result = {
        "device": str(mx.default_device()),
        "mlx_version": version("mlx"),
        "train_requests": len(train.ids),
        "eos_token_ids": sorted(eos),
        "training_positions": len(train.gold),
        "learned_vocabulary": len(vocabulary),
        "training_steps_per_exit": args.steps,
        "final_control": final_control,
        "exits": {},
        "eval_vocabulary_coverage": {
            name: int(np.isin(cohort.gold, vocabulary).sum()) for name, cohort in cohorts.items()
        },
    }
    for section, layer in enumerate(train.layers):
        mx.random.seed(19)
        training = train.features(section, hidden)
        model = train_exit(training, train.gold, vocabulary, args.steps, eps)

        def learned(features, model=model):
            return model(mx.fast.rms_norm(features, None, eps).astype(mx.float16))

        sample = training[:1]
        mx.eval(sample)
        exit_result = {
            "standalone_readout_ms": {
                "lens": timing_ms(lens, sample),
                "learned": timing_ms(learned, sample),
            },
            "cohorts": {},
        }
        for name, cohort in cohorts.items():
            features = cohort.features(section, hidden)
            exit_result["cohorts"][name] = {
                "lens": summarize(cohort, classify(lens, features)),
                "learned": summarize(cohort, vocabulary[classify(learned, features)]),
                "oracle": summarize(cohort, cohort.gold),
            }
        result["exits"][layer + 1] = exit_result
    if args.profile:
        timings = [json.loads(line) for line in args.profile.read_text().splitlines()]
        result["staged_cost_model"] = price_replay(result, timings)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
