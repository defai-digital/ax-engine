"""Train a low-rank resident readout adapter against a frozen 27B teacher."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm import load
from train_block_continuation import EOS_IDS, first_eos_end

COHORTS = ("train", "fresh", "later")
CHECKPOINT_STEPS = (150, 300, 600, 1000)
SCALES = (0.0, 0.25, 0.5, 0.75, 1.0)
CANDIDATE_COUNT = 8
WIDTH = 3


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_scope(capture, prompts, teacher):
    meta = json.loads((capture / "metadata.json").read_text())
    states = np.memmap(
        capture / "hidden.f16", mode="r", dtype="<f2", shape=(meta["rows"], meta["hidden_size"])
    )
    target_meta = json.loads((teacher / "metadata.json").read_text())
    target_states = np.memmap(
        teacher / "states.f32",
        mode="r",
        dtype="<f4",
        shape=(target_meta["rows"], target_meta["hidden_size"]),
    )
    target_width = target_meta["hidden_size"] // (1 + len(target_meta.get("tap_layers", [])))
    target = {row["id"]: row for row in rows(teacher / "sequences.jsonl")}
    source = rows(capture / "sequences.jsonl")
    prompt_map = {row["id"]: tuple(row["input_ids"]) for row in rows(prompts)}
    names = [row["id"] for row in source]
    if len(set(names)) != len(names) or set(names) != set(prompt_map):
        raise ValueError(f"unexpected request IDs in {capture}")

    small_indices, target_indices, targets, lengths = [], [], [], []
    for row in source:
        tokens = row["tokens"][: first_eos_end(row["tokens"])]
        recorded = target[row["id"]]
        if recorded["tokens"][: len(tokens)] != tokens:
            raise ValueError(f"teacher and resident token streams differ for {row['id']}")
        count = len(tokens) - 1
        lengths.append(count)
        small_indices.extend(range(row["start"], row["start"] + count))
        target_indices.extend(range(recorded["row"], recorded["row"] + count))
        targets.extend(tokens[1:])

    return {
        "x": mx.array(np.asarray(states[small_indices])),
        "history": mx.array(target_states[target_indices, -target_width:].astype(np.float16)),
        "names": np.array(names),
        "targets": np.array(targets),
        "lengths": np.array(lengths),
        "positions": np.concatenate([np.arange(n, dtype=np.int32) for n in lengths]),
        "prompts": set(prompt_map.values()),
    }


def audit_overlap(data):
    seen_ids, seen_prompts = set(), set()
    for name in COHORTS:
        dataset = data[name]
        ids, prompts = set(dataset["names"]), dataset["prompts"]
        if seen_ids & ids or seen_prompts & prompts:
            raise ValueError(f"evaluation scope overlaps earlier scope: {name}")
        seen_ids.update(ids)
        seen_prompts.update(prompts)


def calibration_mask(names):
    dev = set()
    code = np.char.startswith(names, "long-code-data-")
    for group in (np.flatnonzero(code), np.flatnonzero(~code)):
        ordered = sorted(group, key=lambda i: hashlib.sha256(names[i].encode()).digest())
        dev.update(ordered[: max(1, len(ordered) // 5)])
    return np.array([i in dev for i in range(len(names))]), code


def quantized_head(pack):
    model = load(str(pack))[0].language_model
    if not model.args.tie_word_embeddings:
        raise ValueError("expected the resident benchmark pack with tied embeddings")
    head = model.model.embed_tokens
    if head.group_size != 64 or head.bits != 8:
        raise ValueError("expected an affine 8-bit group-64 source embedding")
    dense = mx.dequantize(head.weight, head.scales, head.biases, group_size=64, bits=8).astype(
        mx.float16
    )
    packed = mx.quantize(dense, group_size=64, bits=6)
    mx.eval(packed)
    return packed


def readout(x, packed):
    return mx.quantized_matmul(x, *packed, transpose=True, group_size=64, bits=6)


def candidate_subset(states, packed):
    candidates, logits = [], []
    for offset in range(0, len(states), 64):
        scores = readout(states[offset : offset + 64], packed)
        winner = mx.argmax(scores, axis=-1, keepdims=True)
        others = mx.put_along_axis(scores, winner, mx.array(-float("inf"), scores.dtype), axis=-1)
        ids = mx.argpartition(-others, CANDIDATE_COUNT - 2, axis=-1)[:, : CANDIDATE_COUNT - 1]
        selected = mx.take_along_axis(scores, ids, axis=-1)
        order = mx.argsort(-selected, axis=-1)
        ids = mx.concatenate([winner, mx.take_along_axis(ids, order, axis=-1)], axis=-1)
        candidates.append(np.asarray(ids, dtype=np.uint32))
        logits.append(np.asarray(mx.take_along_axis(scores, ids, axis=-1), dtype=np.float32))
    return np.concatenate(candidates), np.concatenate(logits)


def normalized(x):
    return mx.fast.rms_norm(x.astype(mx.float32), None, 1e-5)


class Adapter(nn.Module):
    def __init__(self, hidden, rank, target):
        super().__init__()
        self.hidden = nn.Linear(hidden, rank, bias=False)
        self.target = nn.Linear(target, rank, bias=False)
        self.project = nn.Linear(rank, hidden, bias=False)
        self.project.weight = mx.random.normal(self.project.weight.shape) * 0.025
        self.depth = nn.Embedding(WIDTH, rank)
        factors = np.array([[1.0], [0.75], [0.5]], dtype=np.float32)
        self.depth.weight = mx.array(np.repeat(factors, rank, axis=1))

    def __call__(self, x, history, depth):
        latent = self.target(normalized(history)) * self.depth(depth)
        return self.project(latent + self.hidden(normalized(x)))

    def export(self, path, scale):
        mx.save_safetensors(
            str(path),
            {
                "hidden": mx.contiguous(self.hidden.weight.T),
                "target": mx.contiguous(self.target.weight.T),
                "project": mx.contiguous(self.project.weight.T * scale),
                "depth": self.depth.weight,
            },
        )


def statistics(dataset, picks, request_mask=None):
    if picks.ndim == 1:
        picks = np.broadcast_to(picks, (WIDTH, len(picks)))
    matches = picks == dataset["targets"][None, :]
    hits = [0, 0, 0]
    rounds = positions = 0
    offset = 0
    for request, count in enumerate(dataset["lengths"]):
        end = offset + count
        if request_mask is not None and not request_mask[request]:
            offset = end
            continue
        hit = matches[:, offset:end]
        gold = dataset["targets"][offset:end]
        positions += count
        hits[0] += int(hit[0].sum())
        hits[1] += int(np.sum(hit[0, :-1] & hit[1, 1:]))
        hits[2] += int(np.sum(hit[0, :-2] & hit[1, 1:-1] & hit[2, 2:]))
        i = 0
        while i < count:
            accepted = 0
            for depth in range(min(WIDTH, count - i - 1)):
                if not hit[depth, i + depth] or gold[i + depth] in EOS_IDS:
                    break
                accepted += 1
            rounds += 1
            i += accepted + 1
        offset = end
    return {"positions": int(positions), "hits": hits, "rounds": rounds}


def predictions(model, dataset, indices, scales, packed):
    output = {scale: [] for scale in scales}
    for start in range(0, len(indices), 64):
        positions = indices[start : start + 64]
        ix = mx.array(positions.astype(np.int32))
        states = dataset["x"][ix]
        delays = [
            mx.array(np.minimum(dataset["positions"][positions], depth)) for depth in range(WIDTH)
        ]
        deltas = [model(states, dataset["history"][ix - age], age) for age in delays]
        for scale in scales:
            picks = [
                mx.argmax(
                    readout((states.astype(mx.float32) + scale * delta).astype(mx.float16), packed),
                    axis=-1,
                )
                for delta in deltas
            ]
            mx.eval(picks)
            output[scale].append(np.stack([np.asarray(pick) for pick in picks]))
    return {scale: np.concatenate(batches, axis=1) for scale, batches in output.items()}


def fit(train, emb, dev, code, packed, rank, seed):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = Adapter(train["x"].shape[1], rank, train["history"].shape[1])
    optimizer = optim.AdamW(learning_rate=6e-4, weight_decay=0.025)
    optimizer.init(model.trainable_parameters())
    state = [model.state, optimizer.state]
    match = train["candidates"] == train["targets"][:, None]
    selected = np.flatnonzero(np.repeat(~dev, train["lengths"]) & match.any(axis=1))
    weights = np.where(np.repeat(code, train["lengths"])[selected], 3.0, 1.0)
    weights /= weights.sum()
    target = mx.array(match.argmax(axis=1).astype(np.int32))

    def objective(model, ix, depth):
        delta = model(train["x"][ix], train["history"][ix - depth], depth)
        correction = mx.sum(delta[:, None, :] * emb[train["embedding_rows"][ix]], axis=-1)
        scores = train["logits"][ix] + correction
        return mx.mean(nn.losses.cross_entropy(scores, target[ix])) + 0.25 * mx.mean(delta * delta)

    value_and_grad = nn.value_and_grad(model, objective)

    def update(ix, depth):
        loss, grad = value_and_grad(model, ix, depth)
        optimizer.update(model, grad)
        return loss

    update = mx.compile(update, inputs=state, outputs=state)
    dev_code = dev & code
    dev_rows = np.flatnonzero(np.repeat(dev_code, train["lengths"]))
    checkpoint = None
    for step in range(1, CHECKPOINT_STEPS[-1] + 1):
        ix = rng.choice(selected, size=256, replace=True, p=weights).astype(np.int32)
        depth = np.minimum(train["positions"][ix], rng.integers(0, WIDTH, len(ix), dtype=np.int32))
        loss = update(mx.array(ix), mx.array(depth))
        mx.eval(loss, state)
        if step not in CHECKPOINT_STEPS:
            continue
        for scale, picks in predictions(model, train, dev_rows, SCALES, packed).items():
            padded = np.repeat(train["candidates"][:, 0][None, :], WIDTH, axis=0)
            padded[:, dev_rows] = picks
            metrics = statistics(train, padded, dev_code)
            priority = (metrics["rounds"], -metrics["hits"][2], scale, step)
            if checkpoint is None or priority < checkpoint[0]:
                checkpoint = (
                    priority,
                    model.parameters(),
                    {**metrics, "scale": scale, "step": step, "loss": float(loss.item())},
                )
    _, params, selected_checkpoint = checkpoint
    model.update(params)
    return model, selected_checkpoint, len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("small_pack", type=Path)
    parser.add_argument("resident_captures", type=Path)
    parser.add_argument("output", type=Path)
    for name in COHORTS:
        parser.add_argument(
            f"--{name}", nargs=2, type=Path, required=True, metavar=("PROMPTS", "TEACHER")
        )
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    args.output.mkdir(parents=True, exist_ok=False)
    data = {
        name: read_scope(args.resident_captures / f"{name}-small", *getattr(args, name))
        for name in COHORTS
    }
    audit_overlap(data)
    packed = quantized_head(args.small_pack)
    for dataset in data.values():
        dataset["candidates"], logits = candidate_subset(dataset["x"], packed)
        dataset["logits"] = mx.array(logits)

    train = data["train"]
    ids, index = np.unique(train["candidates"], return_inverse=True)
    train["embedding_rows"] = mx.array(index.reshape(train["candidates"].shape).astype(np.int32))
    gather = mx.array(ids)
    embeddings = mx.dequantize(*(x[gather] for x in packed), group_size=64, bits=6)
    embeddings = embeddings.astype(mx.float32)
    mx.eval(embeddings)
    dev, code = calibration_mask(train["names"])
    report = {
        "scope": {name: len(ds["names"]) for name, ds in data.items()},
        "development": int((dev & code).sum()),
        "baseline": {
            name: statistics(ds, ds["candidates"][:, 0])
            for name, ds in data.items()
            if name != "train"
        },
        "models": {},
    }
    report["baseline"]["development"] = statistics(train, train["candidates"][:, 0], dev & code)
    trained = {}
    for rank, seed in ((16, 0), (32, 0), (32, 1)):
        model, checkpoint, count = fit(train, embeddings, dev, code, packed, rank, seed)
        name = f"fold-rank{rank}-k{CANDIDATE_COUNT}-{seed}"
        model.export(args.output / f"{name}.safetensors", checkpoint["scale"])
        metrics = {
            "config": {
                "rank": rank,
                "k": CANDIDATE_COUNT,
                "seed": seed,
                "selected": checkpoint,
                "training_positions": count,
            }
        }
        report["models"][name] = metrics
        trained[name] = model
    report["selected"] = min(
        report["models"],
        key=lambda name: (
            report["models"][name]["config"]["selected"]["rounds"],
            -report["models"][name]["config"]["selected"]["hits"][2],
            name,
        ),
    )
    print("selected on development", report["selected"], flush=True)
    for name, model in trained.items():
        metrics = report["models"][name]
        scale = metrics["config"]["selected"]["scale"]
        for scope in ("fresh", "later"):
            ds = data[scope]
            picks = predictions(model, ds, np.arange(len(ds["targets"])), [scale], packed)[scale]
            outside = ~(picks[:, :, None] == ds["candidates"][None, :, :]).any(axis=-1)
            metrics[scope] = {
                **statistics(ds, picks),
                "outside_candidate_subset_by_depth": outside.sum(axis=1).tolist(),
            }
        print(name, json.dumps(metrics), flush=True)
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
