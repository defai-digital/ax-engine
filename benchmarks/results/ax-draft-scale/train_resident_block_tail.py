#!/usr/bin/env python3
"""Fit a CPU continuation head for positions after three resident proposals."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from torch import nn
from torch.nn import functional as F

TARGET_WIDTH = 5120
CHANNELS = 256
HISTORY = 8
DEPTH = 4
VOCAB_LIMIT = 3071
EOS = {248044, 248046}
SEED = 9301


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def examples(name, prompt, tokens, states, columns, anchor_match=None):
    stop = next((i for i, token in enumerate(tokens) if token in EOS), len(tokens))
    # The cached row at i predicts the anchor at i. No later hidden row is available.
    for i in range(stop - 7):
        if anchor_match is not None and not anchor_match[i]:
            continue
        history = (prompt[-HISTORY:] + tokens[max(0, i - 4) : i + 4])[-HISTORY:]
        history = ([248044] * HISTORY + history)[-HISTORY:]
        hidden = states[i, -TARGET_WIDTH:][columns].astype(np.float32)
        yield name, history, tokens[i + 4 : i + 8], hidden


def read_teacher(directory, prompts_path, columns):
    meta = json.loads((directory / "metadata.json").read_text())
    if meta["hidden_size"] != TARGET_WIDTH * (1 + len(meta.get("tap_layers", []))):
        raise ValueError(f"unexpected teacher width in {directory}")
    states = np.memmap(
        directory / "states.f32", dtype="<f4", mode="r", shape=(meta["rows"], meta["hidden_size"])
    )
    prompt_rows = records(prompts_path)
    prompts = {r["id"]: r["input_ids"] for r in prompt_rows}
    sequences = records(directory / "sequences.jsonl")
    names = [r["id"] for r in sequences]
    if (
        len(prompts) != len(prompt_rows)
        or len(set(names)) != len(names)
        or set(names) != set(prompts)
    ):
        raise ValueError(f"teacher and prompt IDs differ in {directory}")
    result = []
    for row in sequences:
        start, tokens = row["row"], row["tokens"]
        if start < 0 or start + len(tokens) > len(states):
            raise ValueError(f"teacher rows exceed the capture for {row['id']}")
        result.extend(examples(row["id"], prompts[row["id"]], tokens, states[start:], columns))
    return result, prompts


def read_mbpp(directory, columns):
    prompts = {}
    result = []
    for item in json.loads((directory / "manifest.json").read_text()):
        with np.load(directory / item["file"]) as data:
            ids = data["tokens"].astype(int).tolist()
            start = item["anchor_start"]
            name = item["symbol"]
            prompt, tokens = ids[:start], ids[start:]
            match, hidden = data["anchor_match"], data["h"]
            if (
                not prompt
                or name in prompts
                or hidden.shape != (len(tokens) - 1, TARGET_WIDTH)
                or match.dtype != np.bool_
                or match.shape != (len(hidden),)
                or item["rows"] != len(hidden)
                or int(match.sum()) != item["teacher_anchors"]
                or hashlib.sha256(data["tokens"].astype("<i4").tobytes()).hexdigest()
                != item["token_sha256"]
                or data["anchor"].tolist() != tokens[:-1]
            ):
                raise ValueError(f"misaligned model capture for {name}")
            prompts[name] = prompt
            result.extend(examples(name, prompt, tokens, hidden, columns, match))
    return result, prompts


def check_scopes(scopes):
    seen_ids, seen_inputs = set(), set()
    for name, (_, prompts) in scopes.items():
        inputs = set(map(tuple, prompts.values()))
        if seen_ids.intersection(prompts) or seen_inputs.intersection(inputs):
            raise ValueError(f"overlapping prompts or task IDs in {name}")
        seen_ids.update(prompts)
        seen_inputs.update(inputs)


class BlockTail(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.embedding = nn.Embedding(classes, 32)
        self.input = nn.Linear(CHANNELS + HISTORY * 32, 192)
        self.step = nn.Linear(192 + 32, 192)
        self.output = nn.Linear(192, classes)
        self.depth = nn.Parameter(torch.zeros(DEPTH, 192))

    def forward(self, tokens, hidden, labels=None):
        z = F.gelu(self.input(torch.cat((hidden, self.embedding(tokens).flatten(1)), dim=1)))
        parent = tokens[:, -1]
        scores = []
        for j in range(DEPTH):
            delta = self.step(torch.cat((z, self.embedding(parent)), dim=1))
            z = F.gelu(delta + z + self.depth[j])
            logits = self.output(z)
            scores.append(logits)
            parent = logits.argmax(-1) if labels is None else labels[:, j]
        return torch.stack(scores, dim=1)


def encode(data, index, scale):
    tokens = torch.tensor([[index.get(v, 0) for v in r[1]] for r in data])
    labels = torch.tensor([[index.get(v, 0) for v in r[2]] for r in data])
    hidden = torch.from_numpy(np.stack([r[3] for r in data]) / scale).clamp(-6, 6)
    return tokens, hidden, labels


@torch.no_grad()
def evaluate(model, dataset, allowed):
    tokens, hidden, labels = dataset
    probabilities, correct = [], []
    for i in range(0, len(tokens), 128):
        logits = model(tokens[i : i + 128], hidden[i : i + 128])
        prob, pred = logits.softmax(-1).max(-1)
        probabilities.append((prob * allowed[pred]).cumprod(1))
        correct.append(((pred == labels[i : i + 128]) & allowed[pred]).long().cumprod(1))
    confidence, matches = torch.cat(probabilities), torch.cat(correct)
    trials = []
    for width, cost in ((2, 1.15), (3, 1.65), (4, 2.1)):
        for threshold in (0.15, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95):
            keep = confidence[:, width - 1] >= threshold
            selected = int(keep.sum())
            accepted = int(matches[keep, :width].sum())
            trials.append(
                dict(
                    width=width,
                    threshold=threshold,
                    selected=selected,
                    accepted=accepted,
                    modeled_net=round(accepted - cost * selected, 2),
                )
            )
    return trials


@torch.no_grad()
def write_reference(path, model, data, index, scale, vocab, allowed, width, threshold):
    tokens, hidden, _ = encode(data, index, scale)
    confidence, predicted = [], []
    for i in range(0, len(data), 64):
        prob, ids = model(tokens[i : i + 64], hidden[i : i + 64])[:, :width].softmax(-1).max(-1)
        confidence.extend((prob * allowed[ids]).prod(1).tolist())
        predicted.extend(ids.tolist())
    confidence = np.array(confidence)
    emit = confidence >= threshold
    indices = np.unique(
        np.concatenate(
            [
                np.argsort(abs(confidence - threshold))[:40],
                np.flatnonzero(emit)[:32],
                np.flatnonzero(~emit)[:32],
            ]
        )
    )
    lookup = np.array([0, *vocab], dtype=np.float32)
    expected = lookup[np.asarray(predicted)[indices]]
    expected[~emit[indices]] = 0
    save_file(
        dict(
            last=np.array([data[i][1] for i in indices], np.float32),
            hidden=np.array([data[i][3] for i in indices], np.float32),
            expected=expected,
            accept=emit[indices].astype(np.float32),
        ),
        str(path),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "earlier", "later"):
        parser.add_argument(
            "--" + key, type=Path, nargs=2, metavar=("TEACHER", "PROMPTS"), required=True
        )
    parser.add_argument(
        "--mbpp", type=Path, help="optional capture containing disjoint fit and cal manifests"
    )
    parser.add_argument(
        "--reference-fixture",
        action="store_true",
        help="write a held-out decision and token-ID fixture for the native experiment",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    columns = np.sort(rng.choice(TARGET_WIDTH, CHANNELS, replace=False)).astype(np.int32)
    scopes = {
        name: read_teacher(*getattr(args, name), columns) for name in ("train", "earlier", "later")
    }
    if args.mbpp:
        for split in ("fit", "cal"):
            scopes["mbpp_" + split] = read_mbpp(args.mbpp / split, columns)
    check_scopes(scopes)
    original, prompts = scopes["train"]
    dev_ids = set()
    for coding in (True, False):
        group = [name for name in prompts if name.startswith("long-code-data-") == coding]
        group.sort(key=lambda key: hashlib.sha256(key.encode()).digest())
        dev_ids.update(group[: max(1, len(group) // 5)])
    fit = [r for r in original if r[0] not in dev_ids]
    dev = [r for r in original if r[0] in dev_ids and r[0].startswith("long-code-data-")]
    if args.mbpp:
        fit.extend(scopes["mbpp_fit"][0])
    counts = Counter()
    for _, prefix, labels, _ in fit:
        counts.update(prefix + labels)
    vocab = [k for k, _ in counts.most_common(VOCAB_LIMIT)]
    index = {v: i + 1 for i, v in enumerate(vocab)}
    allowed = torch.tensor([False, *(v not in EOS for v in vocab)])
    scale = np.maximum(0.03, np.sqrt(np.mean(np.stack([r[3] for r in fit]) ** 2, axis=0)))
    tokens, hidden, labels = encode(fit, index, scale)
    validation = encode(dev, index, scale)
    sample = np.array([3.0 if r[0].startswith(("mbpp-", "long-code-data-")) else 1.0 for r in fit])
    sample /= sample.sum()
    model = BlockTail(len(vocab) + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.012)
    selected, best_net, checkpoint = None, float("-inf"), None
    for step in range(1, 1001):
        ii = torch.from_numpy(rng.choice(len(fit), 256, p=sample))
        logits = model(tokens[ii], hidden[ii], labels[ii])
        loss = F.cross_entropy(logits.flatten(0, 1), labels[ii].flatten())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step in (150, 350, 650, 1000):
            options = [r for r in evaluate(model, validation, allowed) if r["selected"] >= 10]
            if options:
                pick = max(options, key=lambda r: (r["modeled_net"], r["width"], r["threshold"]))
                if pick["modeled_net"] > best_net:
                    best_net = pick["modeled_net"]
                    selected = {**pick, "step": step}
                    checkpoint = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if checkpoint is None:
        raise ValueError("no policy reached the minimum development coverage")
    model.load_state_dict(checkpoint)
    width, threshold = selected["width"], selected["threshold"]
    metrics = {}
    for name in ("earlier", "later", *(("mbpp_cal",) if args.mbpp else ())):
        data = scopes[name][0]
        result = next(
            r
            for r in evaluate(model, encode(data, index, scale), allowed)
            if r["width"] == width and r["threshold"] == threshold
        )
        metrics[name] = {"positions": len(data), **result}
    args.output.mkdir(parents=True, exist_ok=True)
    weights = {k: v.numpy() for k, v in checkpoint.items()}
    weights.update(
        vocab=np.asarray(vocab, dtype=np.float32),
        cols=columns.astype(np.float32),
        scale=scale,
        route=np.array([width, threshold], dtype=np.float32),
    )
    save_file(weights, str(args.output / "tail.safetensors"))
    if args.reference_fixture:
        write_reference(
            args.output / "native-fixture.safetensors",
            model,
            scopes["later"][0],
            index,
            scale,
            vocab,
            allowed,
            width,
            threshold,
        )
    report = dict(
        fit_positions=len(fit), dev_positions=len(dev), selected=selected, transfer=metrics
    )
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
