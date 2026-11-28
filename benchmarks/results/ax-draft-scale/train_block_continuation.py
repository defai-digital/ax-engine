#!/usr/bin/env python3
"""Train recurrent multi-token continuations for a frozen AX Draft first scorer."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from replay_pair_routing import PROPOSAL_MS, load_draft
from replay_suffix_draft import trial_cost
from train_context_attention import base_scores, digest, load_inputs, load_trace, prepare

DEPTH = 4
WIDTH = 256
GATES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)
BATCH = 128
EOS_IDS = {248044, 248046}


class Continuation(nn.Module):
    def __init__(self, hidden, anchors, classes):
        super().__init__()
        self.initial = nn.Linear(hidden, WIDTH, bias=False)
        self.anchor = nn.Linear(anchors, WIDTH)
        self.parent = nn.Embedding(classes + 1, WIDTH)
        self.input_gate = nn.Linear(WIDTH, WIDTH * 2)
        self.state_gate = nn.Linear(WIDTH, WIDTH * 2, bias=False)
        self.readout = nn.Linear(WIDTH, classes)

    def start(self, hidden, anchor):
        return nn.silu(self.initial(hidden) + self.anchor(anchor))

    def advance(self, state, parent, *, train=False):
        if train:
            # Dense one-hot projection avoids scatter-add order differences
            # when a sampled batch repeats the same parent token.
            columns = mx.arange(self.parent.weight.shape[0])
            encoded = (parent[:, None] == columns).astype(self.parent.weight.dtype)
            embedding = encoded @ self.parent.weight
        else:
            embedding = self.parent(parent)
        gate, value = mx.split(self.input_gate(embedding) + self.state_gate(state), 2, axis=-1)
        gate = mx.sigmoid(gate)
        state = state * (1 - gate) + gate * mx.tanh(value)
        return state, self.readout(state)


class ParallelContinuation(nn.Module):
    """Use the first proposal to predict later positions in one readout."""

    def __init__(self, hidden, anchors, classes, *, positioned=False, refined=False):
        super().__init__()
        positioned = positioned or refined
        self.history = nn.Linear(hidden, WIDTH, bias=False)
        self.anchor = nn.Linear(anchors, WIDTH)
        self.parent = nn.Embedding(classes + 1, WIDTH)
        self.position = mx.random.normal((DEPTH - 1, WIDTH)) * 0.02
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.mix = nn.Linear(WIDTH, WIDTH)
        self.readout = nn.Linear(WIDTH, classes)
        if positioned:
            self.position_query = nn.Linear(WIDTH, (DEPTH - 1) * WIDTH)
            self.position_bias = mx.zeros((DEPTH - 1, classes))
        if refined:
            self.refine_parent = nn.Linear(WIDTH, WIDTH)
            self.refine_query = nn.Linear(WIDTH, WIDTH)
        self.positioned = positioned
        self.refined = refined

    def embed(self, parent, *, train):
        if not train:
            return self.parent(parent)
        columns = mx.arange(self.parent.weight.shape[0])
        return (parent[:, None] == columns).astype(self.parent.weight.dtype) @ self.parent.weight

    def __call__(self, trace, indices, anchor, parent, *, second=None, positions=DEPTH - 1):
        train = second is not None
        recent = self.history(trace.hidden[trace.windows[indices, -4:]])
        embedding = self.embed(parent, train=train)
        current = recent[:, -1] + self.anchor(anchor) + embedding
        queries = current[:, None, :] + self.position[:positions]
        if self.positioned:
            position_delta = self.position_query(current).reshape(-1, DEPTH - 1, WIDTH)
            queries = queries + position_delta[:, :positions]
        scores = self.query(queries) @ self.key(recent).swapaxes(-1, -2) / WIDTH**0.5
        scores = mx.where(trace.valid[indices, None, -4:], scores, -mx.inf)
        context = mx.softmax(scores, axis=-1) @ recent
        latent = queries + self.mix(context)
        if self.refined:
            first = self.readout(nn.silu(latent[:, :1])) + self.position_bias[:1]
            if positions == 1:
                return first
            if second is None:
                second = mx.argmax(first[:, 0], axis=-1)
            tail = latent[:, 1:positions]
            parent_features = self.refine_parent(self.embed(second, train=train))
            tail = tail + self.refine_query(tail * nn.silu(parent_features[:, None, :]))
            later = self.readout(nn.silu(tail)) + self.position_bias[1:positions]
            return mx.concatenate((first, later), axis=1)
        logits = self.readout(nn.silu(latent))
        return logits + self.position_bias[:positions] if self.positioned else logits


def first_eos_end(tokens):
    return next((i + 1 for i, token in enumerate(tokens) if token in EOS_IDS), len(tokens))


def windows(trace):
    """Gather local teacher children and mask positions after the first EOS."""
    labels, valid = [], []
    for _, tokens, _, span in trace.requests:
        if len(tokens) - 1 != span.stop - span.start:
            raise ValueError("misaligned training window")
        row = np.arange(span.start, span.stop)
        positions = row[:, None] + np.arange(DEPTH)
        end = span.start + first_eos_end(tokens) - 1
        labels.append(np.minimum(positions, span.stop - 1))
        valid.append(positions < end)
    return trace.gold[mx.array(np.concatenate(labels))], mx.array(np.concatenate(valid))


def create_model(hidden, anchors, classes, architecture):
    dimensions = (hidden, anchors, classes)
    return (
        Continuation(*dimensions)
        if architecture == "recurrent"
        else ParallelContinuation(
            *dimensions,
            positioned=architecture in ("positioned", "refined"),
            refined=architecture == "refined",
        )
    )


def fit(trace, weights, classes, steps, seed, mode, architecture="recurrent"):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = create_model(
        trace.hidden.shape[-1], weights["anchor.weight"].shape[1], classes, architecture
    )
    labels, valid = windows(trace)
    # Training can also extend a verified n-gram parent outside the shortlist.
    pool = np.flatnonzero(np.asarray(valid[:, 1]))
    if not len(pool):
        raise ValueError("no multi-token training windows")
    optimizer = optim.AdamW(learning_rate=0.00035)
    optimizer.init(model.trainable_parameters())
    state = [model.state, optimizer.state]

    def loss(indices):
        hidden = trace.hidden[indices]
        anchor_ids = trace.anchors[indices]
        chosen = labels[indices]
        available = valid[indices]
        anchor = weights["anchor.weight"][anchor_ids]
        if isinstance(model, ParallelContinuation):
            parallel = model(trace, indices, anchor, chosen[:, 0], second=chosen[:, 1])
        else:
            features = model.start(hidden, anchor)
        if mode == "reachable":
            first = mx.argmax(base_scores(hidden, anchor_ids, weights), axis=-1)
            # Keep a quarter weight on other prefixes, including n-gram starts.
            prefix_weight = mx.where(first == chosen[:, 0], 1.0, 0.25)
        else:
            prefix_weight = mx.ones_like(chosen[:, 0], dtype=mx.float32)
        total = mx.array(0.0)
        for depth in range(1, DEPTH):
            if isinstance(model, ParallelContinuation):
                logits = parallel[:, depth - 1]
            else:
                features, logits = model.advance(features, chosen[:, depth - 1], train=True)
            gold = chosen[:, depth]
            active = available[:, depth] & (gold < classes)
            safe = mx.minimum(gold, classes - 1)
            ce = nn.losses.cross_entropy(logits, safe)
            scale = prefix_weight * active / depth
            total += mx.sum(ce * scale) / mx.maximum(mx.sum(scale > 0), 1)
        return total

    objective = nn.value_and_grad(model, loss)

    def step(indices):
        value, grads = objective(indices)
        optimizer.update(model, grads)
        return value

    step = mx.compile(step, inputs=state, outputs=state)
    values = []
    for _ in range(steps):
        ids = mx.array(rng.choice(pool, BATCH, replace=True).astype(np.int32))
        value = step(ids)
        mx.eval(value, state)
        values.append(value.item())
    return model, [float(np.mean(values[i : i + 100])) for i in range(0, steps, 100)]


def top(scores):
    ranked = mx.topk(scores, 2, axis=-1)
    gap = mx.max(ranked, axis=-1) - mx.min(ranked, axis=-1)
    return mx.argmax(scores, axis=-1), gap


def propose(trace, indices, model, weights, gram_ids, vocabulary, steps=DEPTH):
    hidden, anchor_ids = trace.hidden[indices], trace.anchors[indices]
    neural, first_gap = top(base_scores(hidden, anchor_ids, weights))
    first = mx.where(gram_ids >= 0, gram_ids, neural)
    proposals, gaps = [first], [mx.where(gram_ids >= 0, mx.inf, first_gap)]
    if steps > 1:
        anchor = weights["anchor.weight"][anchor_ids]
        if isinstance(model, ParallelContinuation):
            tokens, margins = top(model(trace, indices, anchor, first, positions=steps - 1))
            proposals.extend(mx.unstack(tokens, axis=1))
            gaps.extend(mx.unstack(margins, axis=1))
        else:
            current = model.start(hidden, anchor)
            for _ in range(1, steps):
                current, logits = model.advance(current, proposals[-1])
                token, gap = top(logits)
                proposals.append(token)
                gaps.append(gap)
    encoded = mx.stack(proposals, axis=1)
    words = vocabulary[encoded]
    return words, mx.stack(gaps, axis=1)


def replay_data(trace, model, weights, vocabulary, lookup, *, stop_at_eos=False):
    rows = []
    for name, all_tokens, grams, span in trace.requests:
        length = len(all_tokens)
        if span.stop - span.start != length - 1 or len(grams) != length - 1:
            raise ValueError(f"misaligned teacher spans for {name}")
        if stop_at_eos:
            length = first_eos_end(all_tokens)
        tokens = all_tokens[:length]
        if length < 2:
            continue
        candidates = []
        for start in range(0, length - 1, 128):
            stop = min(start + 128, length - 1)
            first_grams = [gram[0][0] if gram else None for gram in grams[start:stop]]
            ids = mx.array(
                [-1 if token is None else lookup.get(token, len(lookup)) for token in first_grams]
            )
            indices = mx.arange(span.start + start, span.start + stop)
            words, gaps = propose(trace, indices, model, weights, ids, vocabulary)
            for gram, guesses, margins in zip(
                first_grams, words.tolist(), gaps.tolist(), strict=True
            ):
                if gram is not None:
                    guesses[0] = gram
                detail = grams[len(candidates)][0] if gram is not None else None
                candidates.append((detail, guesses, margins))
        rows.append((name, tokens, candidates))
    return rows


def matched_prefix(guesses, gold):
    for offset, (candidate, expected) in enumerate(zip(guesses, gold, strict=True)):
        if candidate != expected:
            return offset
    return len(guesses)


def policy(rows, timing, limit, gate, block_ms, *, route=None):
    counts = {str(w): {"rounds": 0, "full_accepts": 0, "accepted": 0} for w in range(DEPTH + 1)}
    total_ms, emitted = 0.0, 0
    for name, tokens, candidates in rows:
        i = 0
        while i < len(candidates):
            is_gram, guesses, scores = candidates[i]
            room = min(limit, len(candidates) - i - 1)
            width = 0
            if room and (is_gram or scores[0] >= 1.0):
                width = 1
                if room > 1:
                    total_ms += block_ms
                    if route is None:
                        for gap in scores[1:room]:
                            if gap < gate:
                                break
                            width += 1
                    else:
                        width = min(room, int(route[name][i]))
            if room and not is_gram:
                total_ms += PROPOSAL_MS
            gold = tokens[i + 1 : i + width + 1]
            hit = matched_prefix(guesses[:width], gold)
            total_ms += trial_cost(timing, width, hit)
            state = counts[str(width)]
            state["rounds"] += 1
            state["full_accepts"] += width > 0 and hit == width
            state["accepted"] += hit
            i += 1 + hit
        emitted += len(candidates)
    return {"estimated_tps": 1000 * emitted / total_ms, "tokens": emitted, "widths": counts}


def route_features(gram, margins):
    _, support, confidence, length = gram or (0, 0, 0.0, 0)
    return np.array(
        [
            1.0,
            float(gram is not None),
            np.log1p(support),
            confidence,
            length / 4,
            *np.clip(margins, 0, 12) / 12,
        ]
    )


def routing_examples(rows):
    features, matches = [], []
    for _, tokens, candidates in rows:
        for index, (gram, guesses, margins) in enumerate(candidates):
            room = min(DEPTH, len(candidates) - index - 1)
            eligible = room and (gram is not None or margins[0] >= 1.0)
            if not eligible:
                continue
            features.append(route_features(gram, margins))
            expected = tokens[index + 1 : index + room + 1]
            matches.append(
                [
                    (depth < room, token == expected[depth] if depth < room else False)
                    for depth, token in enumerate(guesses)
                ]
            )
    return np.array(features), np.array(matches)


def fit_router(rows):
    """Fit conditional acceptance probabilities on the eight development requests."""
    x, labels = routing_examples(rows)
    if not len(x):
        raise ValueError("development traces have no eligible routing positions")
    available, correct = labels.transpose(2, 0, 1)
    prior = np.ones(len(x), dtype=bool)
    coefficients = []
    for depth in range(DEPTH):
        active = prior & available[:, depth]
        inputs, target = x[active], correct[active, depth]
        coefficients_at_depth = np.zeros(x.shape[1])
        if len(inputs):
            for _ in range(320):
                score = np.clip(inputs @ coefficients_at_depth, -30, 30)
                error = 1 / (1 + np.exp(-score)) - target
                penalty = coefficients_at_depth.copy()
                penalty[0] = 0
                gradient = inputs.T @ error / len(inputs) + 0.012 * penalty
                coefficients_at_depth -= 0.25 * gradient
        else:
            coefficients_at_depth[0] = -30
        coefficients.append(coefficients_at_depth)
        prior &= available[:, depth] & correct[:, depth]
    return np.array(coefficients).T


def build_route(rows, timing, parameters, baseline_tps):
    # Evaluate all margins before choosing whether to pay for wider verification.
    actions = {
        width: np.array(
            [
                trial_cost(timing, width, hit) - 1000 * (hit + 1) / baseline_tps
                for hit in range(width + 1)
            ]
        )
        for width in range(1, DEPTH + 1)
    }
    routes = {}
    for name, _, candidates in rows:
        route = np.ones(len(candidates), dtype=np.int32)
        for index, (gram, _, margins) in enumerate(candidates):
            room = min(DEPTH, len(candidates) - index - 1)
            if room <= 1 or (not gram and margins[0] < 1.0):
                continue
            features = route_features(gram, margins)
            scores = np.clip(features @ parameters, -30, 30)
            survival = np.cumprod(1 / (1 + np.exp(-scores)))
            best = float("inf")
            for width in range(1, room + 1):
                outcomes = -np.diff(np.r_[1.0, survival[:width], 0.0])
                cost = outcomes @ actions[width]
                if cost < best:
                    route[index], best = width, cost
        routes[name] = route
    return routes


def discount_width(timing, discount):
    result = {}
    for key, stats in timing.items():
        rows, outcome = key.split("-", 1)
        if int(rows) <= 2:
            result[key] = stats
            continue
        pair = timing["2-alter-0" if outcome == "alter-0" else "2-known"]["mean_ms"]
        result[key] = {**stats, "mean_ms": pair + (stats["mean_ms"] - pair) * (1 - discount)}
    return result


def sensitivity(split, timing, block_ms):
    dev = split["code_dev"]
    parameters = fit_router(dev)
    result = {}
    for discount in (0.0, 0.25, 0.5, 0.75, 1.0):
        discounted = {name: discount_width(cost, discount) for name, cost in timing.items()}
        throughput = policy(dev, timing["code"], 1, 0, 0.0)["estimated_tps"]
        results = {}
        for name, rows in split.items():
            cost = discounted["chat" if name == "chat" else "code"]
            route = build_route(rows, cost, parameters, throughput)
            replay = policy(rows, cost, DEPTH, 0, block_ms, route=route)
            results[name] = {
                "calibrated_router": replay,
                "oracle": oracle(rows, cost),
            }
        result[str(discount)] = results
    return result


def oracle(rows, timing):
    """Perfect selection and free drafting under the measured width costs."""
    paths = {"learned_block": 0.0, "perfect_block": 0.0}
    tokens = 0
    for _, gold, candidates in rows:
        length = len(candidates)
        tokens += length
        for arm in paths:
            dp = [0.0] * (length + 1)
            for i in reversed(range(length)):
                dp[i] = dp[i + 1] + trial_cost(timing, 0, 0)
                for d in range(1, min(DEPTH, length - i - 1) + 1):
                    continuation = gold[i + 1 : i + d + 1]
                    if arm == "perfect_block" or candidates[i][1][:d] == continuation:
                        dp[i] = min(dp[i], dp[i + d + 1] + trial_cost(timing, d, d))
            paths[arm] += dp[0]
    return {name: 1000 * tokens / elapsed for name, elapsed in paths.items()}


def measure(trace, model, weights, vocabulary):
    use = trace.misses[:: max(1, len(trace.misses) // 80)][:80]
    elapsed = {n: [] for n in (1, 2, 3, 4)}
    for step, position in enumerate([*use[:8], *use, *use]):
        row, no_gram = mx.array([int(position)]), mx.array([-1])
        mx.eval(row, no_gram)
        for offset in range(4):
            width = 1 + (offset + step) % 4
            start = perf_counter_ns()
            mx.eval(*propose(trace, row, model, weights, no_gram, vocabulary, width))
            if step >= 8:
                elapsed[width].append((perf_counter_ns() - start) / 1e6)
    return {n: median(values) for n, values in elapsed.items()}


def hits(rows):
    total = [0] * DEPTH
    hits_all = [0] * DEPTH
    for _, tokens, candidates in rows:
        for i, (_, guesses, _) in enumerate(candidates):
            room = min(DEPTH, len(candidates) - i - 1)
            hit = matched_prefix(guesses[:room], tokens[i + 1 : i + room + 1])
            for j in range(room):
                total[j] += 1
                hits_all[j] += hit > j
    return {depth + 1: [hits_all[depth], total[depth]] for depth in range(DEPTH)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    for group in ("training", "code", "fresh_code", "chat"):
        parser.add_argument(f"--{group.replace('_', '-')}", nargs=2, type=Path, required=True)
    parser.add_argument("--later-code", nargs=2, type=Path)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width-profile", type=Path, help="optional fresh-code native timing JSON")
    parser.add_argument("--later-width-profile", type=Path, help="optional later-code timing JSON")
    parser.add_argument("--replay-weights", type=Path, help="use saved continuation weights")
    parser.add_argument(
        "--architecture",
        choices=("recurrent", "parallel", "positioned", "refined"),
        default="recurrent",
    )
    if (args := parser.parse_args()).steps < 1:
        parser.error("steps must be positive")
    args.output.mkdir(exist_ok=False)
    mx.set_default_device(mx.gpu)
    config, raw = load_draft(args.checkpoint)
    dictionary = {token: i for i, token in enumerate(config["vocabulary"])}
    weights = {name: mx.array(value) for name, value in raw.items()}
    vocab = mx.array([*config["vocabulary"], 0], mx.int32)
    traces, seen, known = {}, set(), set()
    for name in ("training", "code", "fresh_code", "chat", "later_code"):
        if getattr(args, name) is None:
            continue
        recording, inputs = getattr(args, name)
        prompts = load_inputs(inputs)
        fingerprints = {tuple(tokens) for tokens in prompts.values()}
        if len(fingerprints) != len(prompts) or seen.intersection(prompts) or known & fingerprints:
            raise ValueError(f"overlapping requests or tokenized prompts in {name}")
        seen.update(prompts)
        known.update(fingerprints)
        trace = load_trace(
            recording,
            prompts,
            dictionary,
            config["hidden_size"],
            config["target_vocab_size"],
            allow_tapped_final=True,
        )
        prepare(trace)
        traces[name] = trace

    if len(traces["code"].requests) <= 8 or not len(traces["code"].misses):
        raise ValueError("need development and followup code and measurement positions")
    timing = json.loads(Path(__file__).with_name("scheduled-verifier-width-runs.json").read_text())[
        "layer"
    ]
    profile = None
    if args.width_profile:
        profile = json.loads(args.width_profile.read_text())
        if not {"selective", "stock-exact", "stock-relaxed", "selective-repeat"} <= profile.keys():
            raise ValueError("native timing profile is incomplete")
    later_profile = None
    if args.later_width_profile:
        if args.later_code is None:
            parser.error("--later-width-profile requires --later-code")
        later_profile = json.loads(args.later_width_profile.read_text())
    arms = {}
    for name in ("all", "reachable"):
        if args.replay_weights:
            model = create_model(
                config["hidden_size"],
                weights["anchor.weight"].shape[1],
                len(dictionary),
                args.architecture,
            )
            checkpoint = args.replay_weights / f"{name}.safetensors"
            model.load_weights(str(checkpoint), strict=True)
            loss = []
        else:
            model, loss = fit(
                traces["training"],
                weights,
                len(dictionary),
                args.steps,
                args.seed,
                name,
                args.architecture,
            )
            checkpoint = args.output / f"{name}.safetensors"
            model.save_weights(str(checkpoint))
        latencies = measure(traces["code"], model, weights, vocab)
        blocks = max(0, latencies[4] - latencies[1])
        legacy = replay_data(traces["code"], model, weights, vocab, dictionary)
        fresh = replay_data(
            traces["fresh_code"], model, weights, vocab, dictionary, stop_at_eos=True
        )
        chat = replay_data(traces["chat"], model, weights, vocab, dictionary)
        split = {
            "code_dev": legacy[:8],
            "code_followup": legacy[8:],
            "fresh_code": fresh,
            "chat": chat,
        }
        if "later_code" in traces:
            split["later_code"] = replay_data(
                traces["later_code"], model, weights, vocab, dictionary, stop_at_eos=True
            )
        candidates = {}
        for width in range(2, DEPTH + 1):
            for gate in GATES:
                candidates[width, gate] = policy(
                    split["code_dev"], timing["code"], width, gate, blocks
                )["estimated_tps"]
        width, gate = max(candidates, key=candidates.__getitem__)
        actual_profiles = {}
        later_profiles = {}
        if profile is not None or later_profile is not None:
            params = fit_router(split["code_dev"])
            baseline = policy(split["code_dev"], timing["code"], 1, 0, 0.0)["estimated_tps"]
            for key, measured, profiles in (
                ("fresh_code", profile, actual_profiles),
                ("later_code", later_profile, later_profiles),
            ):
                if key not in split or measured is None:
                    continue
                cohort = split[key]
                for profile_name, costs in measured.items():
                    route = build_route(cohort, costs, params, baseline)
                    profiles[profile_name] = {
                        "one_draft": policy(cohort, costs, 1, 0, 0.0),
                        "calibrated_router": policy(cohort, costs, DEPTH, 0, blocks, route=route),
                        "oracle": oracle(cohort, costs),
                    }
        arms[name] = {
            "fresh_code_native_cost_profiles": actual_profiles,
            "later_code_native_cost_profiles": later_profiles,
            "loss": loss,
            "weights_sha256": digest(checkpoint),
            "median_proposer_ms_by_width": latencies,
            "development_gate_and_width": [gate, width],
            "development_width_gate_rates": {f"{k[0]}:{k[1]}": v for k, v in candidates.items()},
            "verifier_cost_sensitivity": sensitivity(split, timing, blocks),
            "cohorts": {
                cohort: {
                    "requests": len(rows),
                    "prefix_hit_counts": hits(rows),
                    "one_draft": policy(rows, costs, 1, 0, 0.0),
                    "selected_block": policy(rows, costs, width, gate, blocks),
                    "selected_block_free": policy(rows, costs, width, gate, 0.0),
                    "oracle": oracle(rows, costs),
                }
                for cohort, rows in split.items()
                for costs in [timing["chat" if cohort == "chat" else "code"]]
            },
        }
    print(
        json.dumps(
            {
                "device": str(mx.default_device()),
                "architecture": args.architecture,
                "seed": args.seed,
                "depth": DEPTH,
                "native_timing_profile_sha256": digest(args.width_profile)
                if args.width_profile
                else None,
                "later_timing_profile_sha256": digest(args.later_width_profile)
                if args.later_width_profile
                else None,
                "steps": 0 if args.replay_weights else args.steps,
                "training_requests": len(traces["training"].requests),
                "training_prompts_sha256": digest(args.training[1]),
                "first_scorer_sha256": digest(args.checkpoint / "model.safetensors"),
                "arms": arms,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
