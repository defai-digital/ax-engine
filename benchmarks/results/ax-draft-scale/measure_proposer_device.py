#!/usr/bin/env python3
"""Compare one-position AX Draft scoring on Metal and Apple CPU BLAS."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import numpy as np
from replay_pair_routing import load_draft, ngram_positions, read_lines, silu

PROPOSAL_MARGIN = 1.0
WARMUP = 64
REPEATS = 3


def load_positions(recording, prompts):
    inputs = {row["id"]: row["input_ids"] for row in read_lines(prompts)}
    meta = json.loads((recording / "metadata.json").read_text())
    if meta["version"] != 1:
        raise ValueError("expected final-only teacher hidden rows")
    shape = (meta["rows"], meta["hidden_size"])
    states = np.memmap(recording / "states.f32", mode="r", dtype="<f4", shape=shape)
    records = read_lines(recording / "sequences.jsonl")
    if len(records) != len(inputs) or {row["id"] for row in records} != inputs.keys():
        raise ValueError("teacher and prompts disagree on request IDs")
    positions = []
    offset = 0
    for row in records:
        tokens = row["tokens"]
        if row["row"] != offset or len(tokens) < 2:
            raise ValueError(f"invalid teacher offset or token count for {row['id']}")
        grams = list(ngram_positions(inputs[row["id"]], tokens))
        # The last decode slot uses a singleton without scoring a proposal.
        positions.extend(
            (states[offset + index], token, tokens[index + 1])
            for index, token in enumerate(tokens[:-2])
            if not grams[index]
        )
        offset += len(tokens)
    if offset != len(states):
        raise ValueError("teacher sequences do not cover the recording")
    if not positions:
        raise ValueError("expected at least one eligible n-gram miss")
    return positions


def scorer_functions(config, weights):
    vocabulary = np.asarray(config["vocabulary"], dtype=np.uint32)
    lookup = {int(token): i for i, token in enumerate(vocabulary)}
    mlx_weights = {key: mx.array(value) for key, value in weights.items()}
    gpu = mx.gpu
    cpu = mx.cpu

    def numpy_score(hidden, anchor):
        w = weights
        hidden = hidden / np.sqrt(np.mean(hidden * hidden) + np.float32(1e-5))
        context = w["context.weight"] @ hidden + w["anchor.weight"][anchor]
        shared = context + silu(w["mix.weight"] @ context + w["mix.bias"])
        down = silu(w["depth_down.weight"] @ shared) * w["depth_gate"][0]
        query = shared + w["depth"][0] + w["depth_up.weight"] @ down
        scores = w["output.weight"] @ silu(query) + w["output.bias"]
        best = int(np.argmax(scores))
        maximum = scores[best]
        scores[best] = -np.inf
        return best, float(maximum - np.max(scores))

    def mlx_scores(device):
        def score(hidden, anchor_class):
            w = mlx_weights
            normalized = mx.fast.rms_norm(hidden, None, 1e-5, stream=device)
            context = normalized @ w["context.weight"].T + w["anchor.weight"][anchor_class]
            shared = context + mx_sigmoid_silu(context @ w["mix.weight"].T + w["mix.bias"])
            down = mx_sigmoid_silu(shared @ w["depth_down.weight"].T) * w["depth_gate"][0]
            query = shared + w["depth"][0] + down @ w["depth_up.weight"].T
            return mx_sigmoid_silu(query) @ w["output.weight"].T + w["output.bias"]

        def run(hidden, anchor, program=score):
            with mx.stream(device):
                scores = program(hidden, anchor)
                best = mx.argmax(scores)
                top = mx.topk(scores, 2)
                mx.eval(best, top)
                values = np.asarray(top)
                return int(best.item()), float(abs(values[0] - values[1]))

        return run, score

    def mx_sigmoid_silu(x):
        return x * mx.sigmoid(x)

    run_gpu, graph = mlx_scores(gpu)
    run_cpu, _ = mlx_scores(cpu)
    compiled = mx.compile(graph)
    result = {
        "mlx_gpu": run_gpu,
        "mlx_gpu_compiled": lambda hidden, anchor: run_gpu(hidden, anchor, compiled),
        "mlx_cpu": run_cpu,
        "numpy_cpu": lambda hidden, anchor: numpy_score(np.asarray(hidden), int(anchor.item())),
    }
    return vocabulary, lookup, result


def measure(positions, config, weights):
    vocabulary, lookup, scorers = scorer_functions(config, weights)
    cache = {
        token: mx.array(lookup.get(token, len(vocabulary)), dtype=mx.uint32)
        for _, token, _ in positions
    }
    rows = [(mx.array(state), cache[token], target) for state, token, target in positions]
    mx.eval(*(hidden for hidden, _, _ in rows), *cache.values())
    names = list(scorers)
    timings = {name: [] for name in names}
    observations = {name: [] for name in names}
    warmup = rows[:WARMUP]
    for _ in range(2):
        for hidden, anchor, _ in warmup:
            for score in scorers.values():
                score(hidden, anchor)
    for repeat in range(REPEATS):
        for index, (hidden, anchor, target) in enumerate(rows):
            measured = {}
            for offset in range(len(names)):
                name = names[(index + repeat + offset) % len(names)]
                start = perf_counter_ns()
                best, margin = scorers[name](hidden, anchor)
                micros = (perf_counter_ns() - start) / 1000
                measured[name] = (int(vocabulary[best]), margin, micros)
            ref = measured["mlx_gpu"]
            for name, (token, margin, micros) in measured.items():
                timings[name].append(micros)
                if repeat == 0:
                    observations[name].append((token, margin, target, ref[0], ref[1]))
    report = {}
    for name, comparisons in observations.items():
        samples = timings[name]
        report[name] = {
            "median_us": median(samples),
            "p90_us": float(np.percentile(samples, 90)),
            "median_delta_vs_gpu_us": median(
                x - y for x, y in zip(samples, timings["mlx_gpu"], strict=True)
            ),
            "argmax_disagreements": sum(a != b for a, _, _, b, _ in comparisons),
            "max_margin_difference": max(abs(x - y) for _, x, _, _, y in comparisons),
            "proposal_disagreements": sum(
                (a if x >= PROPOSAL_MARGIN else None) != (b if y >= PROPOSAL_MARGIN else None)
                for a, x, _, b, y in comparisons
            ),
            "proposals": sum(x >= PROPOSAL_MARGIN for _, x, _, _, _ in comparisons),
            "correct_proposals": sum(
                a == target and x >= PROPOSAL_MARGIN for a, x, target, _, _ in comparisons
            ),
        }
    return {"positions": len(rows), "runs_per_position": REPEATS, "timing": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--cohort",
        nargs=2,
        type=Path,
        action="append",
        required=True,
        metavar=("RECORDING", "PROMPTS"),
    )
    args = parser.parse_args()
    config, weights = load_draft(args.checkpoint)
    mx.set_default_device(mx.gpu)
    print(
        json.dumps(
            {
                prompts.stem: measure(load_positions(recording, prompts), config, weights)
                for recording, prompts in args.cohort
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
