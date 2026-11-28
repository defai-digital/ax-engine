#!/usr/bin/env python3
"""Measure complementary AX Draft branches using canonical teacher prefixes."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import mlx.core as mx
from replay_pair_routing import load_draft
from replay_suffix_draft import trial_cost
from train_block_continuation import DEPTH, create_model, first_eos_end, matched_prefix
from train_context_attention import base_scores, digest, load_inputs, load_trace, prepare

MODES = {
    "chain": ("primary",),
    "model_fork": ("primary", "refined"),
    "root_fork": ("primary", "neural", "runner_up"),
    "tail_fork": ("primary", "tail"),
    "all": ("primary", "refined", "neural", "runner_up", "tail"),
}


def best_two(scores):
    best = mx.argmax(scores, axis=-1)
    others = mx.where(mx.arange(scores.shape[-1]) == best[:, None], -mx.inf, scores)
    return best, mx.argmax(others, axis=-1)


class Proposer:
    def __init__(self, weights, vocabulary, recurrent, refined):
        self.weights = weights
        self.vocab = mx.array([*vocabulary, -1], mx.int32)
        self.recurrent = recurrent
        self.refined = refined

    def __call__(self, trace, rows, grams, names):
        if not names or names[0] != "primary":
            raise ValueError("a branch proposal must start with the primary path")
        hidden = trace.hidden[rows]
        anchors = trace.anchors[rows]
        anchor = self.weights["anchor.weight"][anchors]
        scores = base_scores(hidden, anchors, self.weights)
        neural, runner_up = best_two(scores)
        primary = mx.where(grams >= 0, grams, neural)
        roots = {"primary": primary, "neural": neural, "runner_up": runner_up}
        output = {}

        root_names = [name for name in roots if name in names]
        first = mx.stack([roots[name] for name in root_names], axis=1)
        state = mx.broadcast_to(
            self.recurrent.start(hidden, anchor)[:, None, :],
            (*first.shape, self.recurrent.initial.weight.shape[0]),
        )
        state, second_scores = self.recurrent.advance(state, first)
        second = mx.argmax(second_scores, axis=-1)
        if "tail" in names:
            _, alternate = best_two(second_scores[:, 0])
            first = mx.concatenate((first, primary[:, None]), axis=1)
            second = mx.concatenate((second, alternate[:, None]), axis=1)
            state = mx.concatenate((state, state[:, :1]), axis=1)
            root_names.append("tail")
        columns = [first, second]
        for _ in range(2, DEPTH):
            state, continuation = self.recurrent.advance(state, columns[-1])
            columns.append(mx.argmax(continuation, axis=-1))
        words = self.vocab[mx.stack(columns, axis=-1)]
        for index, name in enumerate(root_names):
            output[name] = words[:, index]
        if "refined" in names:
            logits = self.refined(trace, rows, anchor, primary)
            tail = self.vocab[mx.argmax(logits, axis=-1)]
            output["refined"] = mx.concatenate((self.vocab[primary, None], tail), axis=1)
        return output


def proposals(trace, scorer, lookup, *, stop_at_eos):
    for name, full, ngrams, span in trace.requests:
        tokens = full[: first_eos_end(full)] if stop_at_eos else full
        paths = []
        for start in range(0, len(tokens) - 1, 128):
            stop = min(start + 128, len(tokens) - 1)
            gram_tokens = [g[0][0] if g else None for g in ngrams[start:stop]]
            gram_ids = mx.array(
                [lookup.get(t, len(lookup)) if t is not None else -1 for t in gram_tokens], mx.int32
            )
            rows = mx.arange(span.start + start, span.start + stop)
            output = scorer(trace, rows, gram_ids, MODES["all"])
            mx.eval(*output.values())
            output = {key: value.tolist() for key, value in output.items()}
            for i, gram in enumerate(gram_tokens):
                row = {key: value[i] for key, value in output.items()}
                if gram is not None:
                    for key in ("primary", "tail", "refined"):
                        row[key][0] = gram
                paths.append(row)
        if len(paths) != len(tokens) - 1:
            raise ValueError(f"wrong proposal alignment for {name}")
        yield tokens[1:], paths


def trie_prefixes(paths, budget):
    """Retain a bounded trie of token prefixes in deterministic priority order."""
    paths = [path for path in paths if path]
    if not budget or not paths:
        return {}
    shared_root = all(path[0] == paths[0][0] for path in paths[1:])
    primary_depth = min(len(paths[0]), budget if len(paths) == 1 else max(1, budget - 1))
    if shared_root and budget == 2:
        primary_depth = min(len(paths[0]), budget)
    nodes = dict.fromkeys(tuple(paths[0][:end]) for end in range(1, primary_depth + 1))
    for end in range(1, budget + 1):
        for path in paths[1:]:
            if end <= len(path) and len(nodes) < budget:
                nodes.setdefault(tuple(path[:end]), None)
    # Duplicate branches can leave capacity for extending the primary path.
    for end in range(primary_depth + 1, len(paths[0]) + 1):
        if len(nodes) < budget:
            nodes.setdefault(tuple(paths[0][:end]), None)
    return nodes


def score(trace, names, costs, proposal_ms, fork_costs=None):
    totals = {depth: [0, 0] for depth in range(1, DEPTH + 1)}
    schedules = (2, 3, 4)
    rounds = {depth: 0 for depth in schedules}
    elapsed = {depth: 0.0 for depth in schedules}
    branched = dict.fromkeys(schedules, 0)
    tokens = 0
    oracle_ms = 0.0
    for gold, rows in trace:
        tokens += len(gold)
        best = [0.0] * (len(gold) + 1)
        for i in reversed(range(len(gold))):
            room = min(DEPTH, len(gold) - i - 1)
            expected = gold[i : i + room]
            longest = max(matched_prefix(rows[i][name][:room], expected) for name in names)
            for n in range(1, room + 1):
                totals[n][0] += longest >= n
                totals[n][1] += 1
            best[i] = min(trial_cost(costs, n, n) + best[i + n + 1] for n in range(longest + 1))
        oracle_ms += best[0]

        for width in schedules:
            i = 0
            while i < len(gold):
                budget = min(width, len(gold) - i - 1)
                paths = [rows[i][name][:budget] for name in names]
                nodes = trie_prefixes(paths, budget)
                accepted = max(
                    (len(p) for p in nodes if tuple(gold[i : i + len(p)]) == p), default=0
                )
                forked = bool(nodes) and max(map(len, nodes)) < len(nodes)
                branched[width] += forked
                if forked and fork_costs is not None:
                    elapsed[width] += fork_costs[len(nodes) + 1, accepted]["mean_ms"]
                else:
                    elapsed[width] += trial_cost(costs, len(nodes), accepted)
                if budget:
                    elapsed[width] += proposal_ms
                rounds[width] += 1
                i += accepted + 1
    return {
        "post_anchor_tokens": tokens,
        "prefix_hits": totals,
        "perfect_selection_tok_s": 1000 * tokens / oracle_ms,
        "row_cost_replay": {
            w: {"tok_s": 1000 * tokens / elapsed[w], "rounds": rounds[w], "forks": branched[w]}
            for w in schedules
        },
    }


def load_fork_costs(path):
    groups = defaultdict(list)
    positions = defaultdict(set)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        case = row["rows"], row["accepted_prefix"]
        position = row["id"], row["sample"], row["sibling_first"]
        if case in positions[position] or row["microseconds"] <= 0:
            raise ValueError(f"invalid timing trial in {path}")
        positions[position].add(case)
        groups[case].append(row)
    expected = {(rows, depth) for rows in range(3, 6) for depth in range(rows - 1)}
    if not positions or any(cases != expected for cases in positions.values()):
        raise ValueError(f"incomplete fork timing cases in {path}")
    return {
        key: {
            "trials": len(group),
            "mean_ms": mean(r["microseconds"] for r in group) / 1000,
            "matches": sum(r["matches_singleton_and_next"] for r in group),
        }
        for key, group in groups.items()
    }


def time_modes(scorer, trace, gram_id):
    position = trace.requests[0][3].start
    row, gram = mx.array([position]), mx.array([gram_id])
    mx.eval(row, gram)
    samples = {mode: [] for mode in MODES}
    modes = list(MODES)
    for i in range(36):
        for mode in modes[i % len(modes) :] + modes[: i % len(modes)]:
            start = perf_counter_ns()
            mx.eval(*scorer(trace, row, gram, MODES[mode]).values())
            if i >= 8:
                samples[mode].append((perf_counter_ns() - start) / 1e6)
    return {mode: median(times) for mode, times in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "recurrent", "refined", "costs"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--cohort",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "RECORDING", "PROMPTS"),
    )
    parser.add_argument("--fork-timing", nargs=2, metavar=("NAME", "NATIVE_JSONL"))
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    config, raw = load_draft(args.first)
    weight = {name: mx.array(value) for name, value in raw.items()}
    vocab = config["vocabulary"]
    lookup = {word: index for index, word in enumerate(vocab)}
    models = {}
    for architecture in ("recurrent", "refined"):
        model = create_model(
            config["hidden_size"], weight["anchor.weight"].shape[1], len(vocab), architecture
        )
        model.load_weights(str(getattr(args, architecture)), strict=True)
        models[architecture] = model
    scorer = Proposer(weight, vocab, **models)
    costs = json.loads(args.costs.read_text())
    fork_cohort, measured_fork = None, None
    if args.fork_timing:
        fork_cohort, receipt = args.fork_timing
        if fork_cohort not in [name for name, _, _ in args.cohort]:
            parser.error("--fork-timing must identify an evaluation cohort")
        measured_fork = load_fork_costs(Path(receipt))
    out = {"device": str(mx.default_device()), "cohorts": {}}
    seen, inputs_seen = set(), set()
    for name, recording, prompt in args.cohort:
        prompts = load_inputs(Path(prompt))
        inputs = {tuple(ids) for ids in prompts.values()}
        if (
            name in out["cohorts"]
            or seen & prompts.keys()
            or inputs_seen & inputs
            or len(inputs) != len(prompts)
        ):
            raise ValueError(f"duplicate evaluation input for {name}")
        seen.update(prompts)
        inputs_seen.update(inputs)
        trace = load_trace(
            Path(recording),
            prompts,
            lookup,
            config["hidden_size"],
            config["target_vocab_size"],
            allow_tapped_final=True,
        )
        prepare(trace)
        rows = list(proposals(trace, scorer, lookup, stop_at_eos=name != "chat"))
        timings = time_modes(scorer, trace, -1)
        out["cohorts"][name] = {
            "requests": len(rows),
            "prompt_sha256": digest(Path(prompt)),
            "proposer_ms": timings,
            "strategies": {
                mode: score(rows, branches, costs[name], timings[mode])
                for mode, branches in MODES.items()
            },
        }
        if name == fork_cohort:
            out["cohorts"][name]["fixed_prefix_fork_costs"] = {
                f"{row_count}:{accepted}": values
                for (row_count, accepted), values in measured_fork.items()
            }
            out["cohorts"][name]["measured_fork_geometry_proxy"] = {
                mode: score(rows, branches, costs[name], timings[mode], measured_fork)[
                    "row_cost_replay"
                ]
                for mode, branches in MODES.items()
            }
    out["sha256"] = {
        name: digest(path)
        for name, path in (
            ("first", args.first / "model.safetensors"),
            ("recurrent", args.recurrent),
            ("refined", args.refined),
            ("costs", args.costs),
        )
    }
    if args.fork_timing:
        out["sha256"]["fork_timing"] = digest(Path(args.fork_timing[1]))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
