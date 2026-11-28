#!/usr/bin/env python3
"""Choose suffix routing rules on a development trace before held-out replay."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import mlx.core as mx
from replay_pair_routing import PROPOSAL_MS, load_draft
from replay_suffix_draft import hit_count, trial_cost
from train_block_continuation import EOS_IDS, first_eos_end, top
from train_context_attention import base_scores, digest, load_inputs, load_trace, prepare


@dataclass(frozen=True)
class Candidate:
    tokens: tuple[int, ...]
    context: int
    votes: int
    total: int


@dataclass(frozen=True)
class Rule:
    context: int = 4
    numerator: int = 3
    threshold: int = 1
    ungated: int = 0
    depth: int = 4

    def matches(self, candidate, ngram):
        if candidate.context < self.context or len(candidate.tokens) > self.depth:
            return False
        if (
            candidate.votes < self.threshold
            or 4 * candidate.votes < self.numerator * candidate.total
        ):
            return False
        if candidate.tokens[0] == ngram:
            return True
        return (
            self.ungated > 0
            and candidate.context >= 5
            and candidate.votes >= self.ungated
            and candidate.votes == candidate.total
        )


def candidate_rows(prompt, output, frozen):
    history = list(prompt)
    ends = defaultdict(list)
    for end in range(2, len(history) + 1):
        for size in range(2, min(12, end) + 1):
            ends[tuple(history[end - size : end])].append(end)
    for i, anchor in enumerate(output[:-1]):
        history.append(anchor)
        end = len(history)
        candidates = []
        for size in range(min(12, end), 1, -1):
            context = tuple(history[end - size : end])
            for width in range(min(4, len(output) - i - 2), 1, -1):
                votes = Counter(
                    tuple(history[pos : pos + width])
                    for pos in ends[context]
                    if pos >= max(0, end - 4096) + size and pos + width <= end
                )
                for continuation, count in frozen.get(context, ()):
                    if len(continuation) >= width:
                        votes[continuation[:width]] += count
                if votes:
                    winners = votes.most_common(2)
                    winner, count = winners[0]
                    if len(winners) == 1 or winners[1][1] < count:
                        candidates.append(Candidate(winner, size, count, votes.total()))
            ends[context].append(end)
        yield sorted(candidates, key=lambda c: (len(c.tokens), c.context), reverse=True)


def prepare_replay(trace, prompts, weights, vocab, frozen, *, stop_at_eos):
    for name, tokens, grams, span in trace.requests:
        if stop_at_eos:
            tokens = tokens[: first_eos_end(tokens)]
        if len(tokens) <= 1:
            continue
        inputs = trace.hidden[span.start : span.start + len(tokens) - 1]
        anchors = trace.anchors[span.start : span.start + len(tokens) - 1]
        pred, margins = top(base_scores(inputs, anchors, weights))
        neural = vocab[pred].tolist()
        margins = margins.tolist()
        rows = []
        for i, candidates in enumerate(candidate_rows(prompts[name], tokens, frozen)):
            gram = grams[i][0][0] if grams[i] else None
            base = ()
            overhead = 0.0
            if i + 2 < len(tokens):
                if gram is not None:
                    base = (gram,)
                else:
                    overhead = PROPOSAL_MS
                    if margins[i] >= 1.0:
                        base = (neural[i],)
            rows.append((gram, base, overhead, candidates))
        yield name, tokens[1:], rows


def simulate(traces, costs, rule, *, respect_eos=False):
    milliseconds = 0.0
    outputs = 0
    rounds = Counter()
    accepted = Counter()
    uncorroborated = 0
    for _, gold, rows in traces:
        i = 0
        while i < len(rows):
            gram, baseline, overhead, candidates = rows[i]
            choice = next((c for c in candidates if rule and rule.matches(c, gram)), None)
            if choice:
                draft = choice.tokens
                if respect_eos:
                    stop = next(
                        (i for i, token in enumerate(draft) if token in EOS_IDS), len(draft)
                    )
                    draft = draft[:stop]
                if len(draft) >= 2:
                    baseline, overhead = draft, 0.0
                    uncorroborated += baseline[0] != gram
            width = len(baseline)
            hits = hit_count(baseline, gold[i:])
            rounds[width] += 1
            accepted[width] += hits
            milliseconds += trial_cost(costs, width, hits) + overhead
            i += hits + 1
        outputs += len(gold)
    return {
        "tok_s": 1000 * outputs / milliseconds,
        "tokens": outputs,
        "rounds": dict(sorted(rounds.items())),
        "accepted": dict(sorted(accepted.items())),
        "uncorroborated_rounds": uncorroborated,
    }


def oracle(traces, costs):
    milliseconds = 0.0
    outputs = 0
    for _, gold, rows in traces:
        dp = [0.0] * (len(gold) + 1)
        for i in reversed(range(len(gold))):
            _, baseline, _, candidates = rows[i]
            longest = max(hit_count(c.tokens, gold[i:]) for c in candidates) if candidates else 0
            longest = max(longest, hit_count(baseline, gold[i:]))
            dp[i] = min(trial_cost(costs, w, w) + dp[i + w + 1] for w in range(longest + 1))
        milliseconds += dp[0]
        outputs += len(gold)
    return 1000 * outputs / milliseconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "suffix_index", "costs"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--cohort",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "RECORDING", "PROMPTS"),
    )
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    config, raw = load_draft(args.checkpoint)
    weights = {name: mx.array(weight) for name, weight in raw.items()}
    vocabulary = config["vocabulary"]
    lookup = {t: i for i, t in enumerate(vocabulary)}
    artifact = json.loads(args.suffix_index.read_text())
    if artifact["vocab_size"] != config["target_vocab_size"]:
        raise ValueError("suffix index targets a different vocabulary")
    frozen = {
        tuple(ctx): [(tuple(ids), n) for ids, n in entries] for ctx, entries in artifact["rows"]
    }
    costs = json.loads(args.costs.read_text())
    traces = {}
    seen, tokenized = set(), set()
    for name, recording, file in args.cohort:
        prompts = load_inputs(Path(file))
        ids = {tuple(p) for p in prompts.values()}
        if name in traces or seen & prompts.keys() or tokenized & ids or len(ids) != len(prompts):
            raise ValueError(f"duplicated prompt in {name}")
        seen.update(prompts)
        tokenized.update(ids)
        trace = load_trace(
            Path(recording),
            prompts,
            lookup,
            config["hidden_size"],
            config["target_vocab_size"],
            allow_tapped_final=True,
        )
        prepare(trace)
        traces[name] = list(
            prepare_replay(
                trace,
                prompts,
                weights,
                mx.array(vocabulary),
                frozen,
                stop_at_eos=name not in ("chat", "legacy"),
            )
        )
    dev = traces["dev"]
    default = Rule()
    candidates = [
        Rule(*args) for args in product((2, 3, 4, 5), (2, 3, 4), (1, 2, 4), (0, 2, 4), (3, 4))
    ]
    winner = max(
        [default, *candidates],
        key=lambda rule: simulate(dev, costs["dev"], rule, respect_eos=True)["tok_s"],
    )
    print(
        json.dumps(
            {
                "device": str(mx.default_device()),
                "suffix_sha256": digest(args.suffix_index),
                "rules": {"current": asdict(default), "selected": asdict(winner)},
                "cohorts": {
                    name: {
                        "requests": len(rows),
                        "pair": simulate(rows, costs[name], None),
                        "current": simulate(
                            rows, costs[name], default, respect_eos=name in ("dev", "later")
                        ),
                        "selected": simulate(
                            rows, costs[name], winner, respect_eos=name in ("dev", "later")
                        ),
                        "perfect_selection": oracle(rows, costs[name]),
                    }
                    for name, rows in traces.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
