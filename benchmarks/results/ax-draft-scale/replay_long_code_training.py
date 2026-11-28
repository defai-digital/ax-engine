#!/usr/bin/env python3
"""Compare matched long-code data checkpoints at the unchanged AX Draft margin."""

import argparse
import json
from pathlib import Path

import numpy as np
from replay_pair_routing import load, load_draft, simulate
from train_context_attention import digest, load_inputs

GATE = (1.0, 1, 0, 2)


def evaluate(rows, names, measured):
    report = simulate(rows, GATE, measured)
    for segment, span in (("first_23", slice(23)), ("after_23", slice(23, None))):
        matches = [
            token == expected
            for tokens, grams, predictions in rows
            for expected, gram, (token, _) in list(
                zip(tokens[1:-1], grams[:-1], predictions[:-1], strict=True)
            )[span]
            if not gram
        ]
        report[segment] = {"ngram_misses": len(matches), "correct_top1": sum(matches)}
    report["requests"] = {
        name: {
            "tokens": len(row[0]) - 1,
            "milliseconds": (len(row[0]) - 1)
            * 1000
            / simulate([row], GATE, measured)["estimated_tps"],
        }
        for name, row in zip(names, rows, strict=True)
    }
    return report


def stop_at_eos(rows, names, eos):
    kept_rows, kept_names = [], []
    for (tokens, grams, scores), name in zip(rows, names, strict=True):
        end = next((i + 1 for i, token in enumerate(tokens) if token in eos), len(tokens))
        if end >= 2:
            kept_rows.append((tokens[:end], grams[: end - 1], scores[: end - 1]))
            kept_names.append(name)
    if not kept_rows:
        raise ValueError("no scored output before EOS")
    return kept_rows, kept_names


def bootstrap_delta(left, right):
    if left.keys() != right.keys():
        raise ValueError("paired bootstrap requires the same requests")
    token_count = np.array([x["tokens"] for x in left.values()])
    left_ms = np.array([x["milliseconds"] for x in left.values()])
    right_ms = np.array([right[name]["milliseconds"] for name in left])
    if any(right[name]["tokens"] != left[name]["tokens"] for name in left):
        raise ValueError("paired bootstrap requires identical token counts")
    rng = np.random.default_rng(2026)
    sample = rng.integers(0, len(left), (4096, len(left)))
    tokens = token_count[sample].sum(axis=1) * 1000
    deltas = tokens / right_ms[sample].sum(axis=1) - tokens / left_ms[sample].sum(axis=1)
    return np.percentile(deltas, (2.5, 50, 97.5)).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for group in ("code", "chat", "math", "fresh_code"):
        parser.add_argument(f"--{group.replace('_', '-')}", nargs=2, type=Path, required=True)
    parser.add_argument("--warm-start", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--fresh-eos", nargs="+", type=int, required=True)
    args = parser.parse_args()
    timing = json.loads(Path(__file__).with_name("scheduled-verifier-width-runs.json").read_text())[
        "layer"
    ]
    base_config, _ = load_draft(args.warm_start)
    if base_config.get("proposal_margin", 1.0) != GATE[0]:
        raise ValueError("the replay margin differs from the serving checkpoint")
    vocab = base_config["vocabulary"]
    cohorts = {}
    for group in ("code", "chat", "math", "fresh_code"):
        recording, prompts = getattr(args, group)
        inputs = load_inputs(prompts)
        names = [
            json.loads(line)["id"]
            for line in (recording / "sequences.jsonl").read_text().splitlines()
        ]
        if set(names) != inputs.keys() or not names:
            raise ValueError(f"recording and input scope disagree for {group}")
        cohorts[group] = (recording, prompts, names)

    results = {}
    paths = {"warm_start": args.warm_start}
    for arm in ("base", "short", "long"):
        for seed in (0, 1):
            paths[f"{arm}_{seed}"] = args.trained / f"{arm}-{seed}"
    for arm, path in paths.items():
        config, weights = load_draft(path)
        if config != base_config:
            raise ValueError(f"training arm changed the checkpoint layout or margin: {arm}")
        report = json.loads((path / "training.json").read_text())
        if arm != "warm_start":
            source = arm.split("_")[0]
            scope = load_inputs(args.prepared / source / "prompts.jsonl")
            if not set(report["train_prompts"]) <= scope.keys():
                raise ValueError(f"checkpoint draws examples outside the specified scope: {arm}")
        evaluation = {}
        for group, (recording, prompts, names) in cohorts.items():
            rows = load(recording, prompts, vocab, weights)
            measured = timing["chat" if group == "chat" else "code"]
            if group == "code":
                if len(rows) <= 8:
                    raise ValueError("need code development and followup partitions")
                evaluation["code_dev"] = evaluate(rows[:8], names[:8], measured)
                evaluation["code_followup"] = evaluate(rows[8:], names[8:], measured)
            elif group == "fresh_code":
                prefix, names_before_eos = stop_at_eos(rows, names, set(args.fresh_eos))
                evaluation[group] = evaluate(prefix, names_before_eos, measured)
            else:
                evaluation[group] = evaluate(rows, names, measured)
        results[arm] = {
            "weights_sha256": digest(path / "model.safetensors"),
            "training": {
                key: report[key]
                for key in (
                    "samples",
                    "steps",
                    "learning_rate",
                    "seed",
                    "rival_weight",
                )
            },
            "evaluation": evaluation,
        }

    intervals = {}
    for seed in (0, 1):
        short, long = [results[f"{arm}_{seed}"]["evaluation"] for arm in ("short", "long")]
        intervals[seed] = {
            cohort: bootstrap_delta(short[cohort]["requests"], long[cohort]["requests"])
            for cohort in short
        }
    print(
        json.dumps(
            {
                "proposal_margin": GATE[0],
                "results": results,
                "long_minus_short_paired_percentiles_tok_s": intervals,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
