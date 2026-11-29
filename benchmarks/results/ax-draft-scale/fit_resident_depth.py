"""Select a four-block Qwen group and distill its residual into the preceding MXFP4 FFN."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from resident_rounds import greedy_rounds
from train_resident_adapter import normalized, quantized_head, readout

parser = argparse.ArgumentParser(description=__doc__)
for name in ("resident", "rollouts", "vocab", "adapter", "partitions", "out"):
    parser.add_argument("--" + name, required=True, type=Path)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
model = load(str(args.resident))[0].language_model.model
model.eval()
layers = list(model.layers)
if len(layers) != 24 or any(
    layer.is_linear != ((i + 1) % 4 != 0) for i, layer in enumerate(layers)
):
    raise ValueError("Expected a 24-layer resident with one attention block per quartet")
partition = json.loads(args.partitions.read_text())
names = {phase: partition[phase + "_tasks"] for phase in ("fit", "selection", "validation")}
vocab = json.loads(args.vocab.read_text())["tokens"]
adapter = mx.load(str(args.adapter))
pack = quantized_head(args.resident)
tasks = {}
partition_keys = [key for keys in names.values() for key in keys]
if len(partition_keys) != len(set(partition_keys)) or not all(names.values()):
    raise ValueError("Expected nonempty disjoint training, selection, and validation tasks")
seen_sources, seen_prompts = set(), set()
for split in ("fit", "cal"):
    base = args.rollouts / split
    for row in json.loads((base / "manifest.json").read_text()):
        with np.load(base / row["file"]) as f:
            start = row["anchor_start"]
            n = min(96, len(f["tokens"]) - start - 1, len(f["h"]))
            if start >= 1 and n >= 5:
                key = row["symbol"]
                source = row["source_sha256"]
                prompt = tuple(f["tokens"][:start])
                if key in tasks or source in seen_sources or prompt in seen_prompts:
                    raise ValueError(f"Duplicate task, source or prompt in rollouts: {key}")
                seen_sources.add(source)
                seen_prompts.add(prompt)
                tasks[key] = (f["tokens"][: start + n + 1].copy(), start, mx.array(f["h"][:n]))

if set(tasks) != set(partition_keys):
    raise ValueError("Rollout tasks and supplied calibration partitions differ")


class Recorder(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.is_linear = layer.is_linear

    def __call__(self, x, mask=None, cache=None):
        self.x = x
        self.y = self.layer(x, mask=mask, cache=cache)
        return self.y


class Bridge(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.left, self.right, self.bias = weights
        self.is_linear = True

    def __call__(self, x, mask=None, cache=None):
        return x + ((x.astype(mx.float32) @ self.left) @ self.right + self.bias).astype(x.dtype)


def assess(keys):
    first = both = pairs = positions = rounds = 0
    for key in keys:
        tokens, start, h = tasks[key]
        x = model(mx.array(tokens[:-1])[None])[0, start:]
        vs = mx.array(np.union1d(vocab, tokens[:start]).astype(np.int32))
        head = tuple(v[vs] for v in pack)
        predictions = []
        for depth in (0, 1):
            xs = x[depth:]
            delta = (
                normalized(xs) @ adapter["hidden"]
                + (normalized(h[: len(xs)]) @ adapter["target"]) * adapter["depth"][depth]
            )
            logits = readout(
                (xs.astype(mx.float32) + delta @ adapter["project"]).astype(mx.float16), head
            )
            predictions.append(np.asarray(vs[mx.argmax(logits, axis=-1)]))
        hit = predictions[0] == tokens[start + 1 :]
        tail = predictions[1] == tokens[start + 2 :]
        rounds += greedy_rounds(hit, tail)
        first += int(hit.sum())
        both += int((hit[:-1] & tail).sum())
        positions += len(hit)
        pairs += len(tail)
    return dict(rounds=rounds, first=first, both=both, positions=positions, pairs=pairs)


class DownRecorder(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear

    def __call__(self, x):
        self.x = x
        return self.linear(x)


control = assess(names["selection"])
held_control = assess(names["validation"])
print("control", control, held_control, flush=True)
groups = list(range(0, 24, 4))
xs = {g: [] for g in groups}
ys = {g: [] for g in groups}
taps = [Recorder(layer) for layer in layers]
model.layers = taps
for key in names["fit"]:
    tokens, start, _ = tasks[key]
    y = model(mx.array(tokens[:-1])[None])
    retained = [(taps[g].x[0, start::4], taps[g + 3].y[0, start::4]) for g in groups]
    mx.eval(y, *[a for pair in retained for a in pair])
    for g, (x, y) in zip(groups, retained, strict=True):
        xs[g].append(np.asarray(x.astype(mx.float32)))
        ys[g].append(np.asarray((y - x).astype(mx.float32)))
model.layers = layers
rng = np.random.default_rng(53)
best = None
trials = []
for g in groups:
    x = np.concatenate(xs.pop(g))
    y = np.concatenate(ys.pop(g))
    xm = x.mean(0)
    ym = y.mean(0)
    x = x - xm
    y = y - ym
    # Randomized SVD of teacher residuals, followed by ridge regression in the retained subspace.
    omega = rng.normal(size=(y.shape[1], 80)).astype(np.float32)
    q = np.linalg.qr(y @ omega, mode="reduced")[0]
    q = np.linalg.qr(y @ (y.T @ q), mode="reduced")[0]
    _, _, vt = np.linalg.svd(q.T @ y, full_matrices=False)
    right = vt[:64].copy()
    gram = x.T @ x
    gram.flat[:: gram.shape[0] + 1] += 0.02 * float(np.trace(gram)) / gram.shape[0]
    left = np.linalg.solve(gram, x.T @ (y @ right.T))
    bias = ym - xm @ left @ right
    weights = tuple(mx.array(a.astype(np.float32)) for a in (left, right, bias))
    model.layers = layers[:g] + [Bridge(weights)] + layers[g + 4 :]
    # Mask selection after replacing the first group must use the first actual attention layer.
    model.fa_idx = next(i for i, layer in enumerate(model.layers) if not layer.is_linear)
    report = assess(names["selection"])
    trials.append(dict(start=g, selection=report))
    print("candidate", g, report, flush=True)
    score = (report["rounds"], -report["both"], -report["first"])
    # Folding needs a preceding FFN. Group zero supplies a diagnostic control only.
    if g and (best is None or score < best[0]):
        best = (score, g)
_, group = best
selection_trials = trials
model.layers = layers
model.fa_idx = next(i for i, layer in enumerate(layers) if not layer.is_linear)
prev = layers[group - 1].mlp
down = prev.down_proj
rec = DownRecorder(down)
first = Recorder(layers[group])
last = Recorder(layers[group + 3])
taps = list(layers)
taps[group], taps[group + 3] = first, last
model.layers = taps
prev.down_proj = rec
inputs = []
residuals = []
for key in names["fit"]:
    ids, start, _ = tasks[key]
    v = model(mx.array(ids[:-1])[None])
    a = rec.x[0, start::3].astype(mx.float32)
    diff = last.y[0, start::3].astype(mx.float32) - first.x[0, start::3].astype(mx.float32)
    mx.eval(v, a, diff)
    inputs.append(np.asarray(a))
    residuals.append(np.asarray(diff))
x = np.concatenate(inputs)
y = np.concatenate(residuals)
prev.down_proj = down
model.layers = layers[:group] + layers[group + 4 :]
model.fa_idx = next(i for i, layer in enumerate(model.layers) if not layer.is_linear)
base_w = mx.dequantize(down.weight, down.scales, group_size=32, bits=4, mode="mxfp4").astype(
    mx.float32
)
drop_only = assess(names["selection"])
print("drop only", group, drop_only, flush=True)
rng = np.random.default_rng(19)
omega = rng.normal(size=(y.shape[1], 160)).astype(np.float32)
q = np.linalg.qr(y @ omega, mode="reduced")[0]
q = np.linalg.qr(y @ (y.T @ q), mode="reduced")[0]
_, _, vt = np.linalg.svd(q.T @ y, full_matrices=False)
gram = x.T @ x
ridge_unit = float(np.trace(gram)) / gram.shape[0]
rhs = x.T @ (y @ vt[:128].T)
winner = None
trials = []
for alpha in (0.01, 0.1):
    regularized = gram.copy()
    regularized.flat[:: regularized.shape[0] + 1] += alpha * ridge_unit
    coeff = np.linalg.solve(regularized, rhs)
    for rank in (32, 64, 128):
        delta = mx.array((coeff[:, :rank] @ vt[:rank]).T.copy())
        w, scale = mx.quantize(
            (base_w + delta).astype(mx.float16), group_size=32, bits=4, mode="mxfp4"
        )
        down.weight, down.scales = w, scale
        result = assess(names["selection"])
        print("candidate", alpha, rank, result, flush=True)
        trials.append(dict(ridge=alpha, rank=rank, selection=result))
        score = (result["rounds"], -result["both"], -result["first"])
        if winner is None or score < winner[0]:
            winner = (score, alpha, rank, w, scale)
_, alpha, rank, down.weight, down.scales = winner
held = assess(names["validation"])
dst = args.out / "folded-down.safetensors"
mx.save_safetensors(str(dst), {"down.weight": down.weight, "down.scales": down.scales})


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


binding = dict(
    start=group,
    count=4,
    teacher_sha256=digest(args.resident / "model.safetensors"),
    weights_sha256=digest(dst),
)
(args.out / "folded-depth.json").write_text(json.dumps(binding, indent=2) + "\n")
summary = dict(
    **binding,
    rank=rank,
    ridge=alpha,
    control=control,
    held_control=held_control,
    group_trials=selection_trials,
    drop_only=drop_only,
    trials=trials,
    held=held,
    partitions=names,
)
(args.out / "fit.json").write_text(json.dumps(summary, indent=2) + "\n")
print("chosen", group, alpha, rank, held, flush=True)
