"""Train the deployed two-backbone adapter with every supervised gold token eligible."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm import load
from probe_resident_mtp_tail import MtpTail
from train_resident_adapter import (
    Adapter,
    calibration_mask,
    normalized,
    quantized_head,
    read_scope,
    readout,
    rows,
    statistics,
)


def training_candidates(data, packed):
    candidates = []
    logits = []
    injected = 0
    for i in range(0, len(data["targets"]), 64):
        score = readout(data["x"][i : i + 64], packed)
        gold = mx.array(data["targets"][i : i + 64].astype(np.int32))[:, None]
        best = mx.argpartition(-score, 7, axis=-1)[:, :8]
        inc = mx.any(best == gold, axis=1, keepdims=True)
        # Reserve one slot for gold even when every mined negative outscores it.
        others = mx.put_along_axis(score, gold, mx.array(-float("inf"), score.dtype), axis=-1)
        neg = mx.argpartition(-others, 6, axis=-1)[:, :7]
        ids = mx.concatenate([neg, gold], axis=1)
        candidates.append(np.asarray(ids))
        logits.append(np.asarray(mx.take_along_axis(score, ids, axis=1)).astype(np.float32))
        injected += int(mx.sum(~inc).item())
    return np.concatenate(candidates), mx.array(np.concatenate(logits)), injected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("pack", "teacher", "capture", "baseline", "output"):
        ap.add_argument(key, type=Path)
    args = ap.parse_args()
    mx.set_default_device(mx.gpu)
    args.output.mkdir(parents=True, exist_ok=False)
    data = read_scope(args.capture, args.teacher / "prompts.jsonl", args.teacher)
    dev, code = calibration_mask(data["names"])
    packed = quantized_head(args.pack)
    ids, scores, injected = training_candidates(data, packed)
    vocab, inverse = np.unique(ids, return_inverse=True)
    embedding_indices = mx.array(inverse.reshape(ids.shape).astype(np.int32))
    sub = mx.array(vocab)
    emb = mx.dequantize(*(x[sub] for x in packed), group_size=64, bits=6).astype(mx.float32)
    mx.eval(emb)
    fit = np.flatnonzero(np.repeat(~dev, data["lengths"]))
    sampling_weights = np.where(np.repeat(code, data["lengths"])[fit], 3.0, 1.0)
    sampling_weights /= sampling_weights.sum()
    dev_ix = np.flatnonzero(np.repeat(dev & code, data["lengths"]))
    check = dict(targets=data["targets"][dev_ix], lengths=data["lengths"][dev & code])
    prompt_map = {r["id"]: r["input_ids"] for r in rows(args.teacher / "prompts.jsonl")}
    full = load(str(args.pack))[0].language_model
    mtp = MtpTail(full, args.pack / "mtp.safetensors")
    tails = []
    for r, k, keep in zip(
        rows(args.capture / "sequences.jsonl"), data["lengths"], dev & code, strict=True
    ):
        if not keep:
            continue
        prompt = prompt_map[r["id"]]
        source = mx.array([prompt + r["tokens"][: k + 1]], dtype=mx.int32)
        if k <= 2:
            tails.append(np.full(k, -1))
            continue
        backbone = full.model(source[:, :-1]).astype(mx.float16)
        hidden, _, _ = mtp.teacher(backbone, source[:, 1:])
        hidden = hidden[0, len(prompt) + 1 : -1]
        tail = np.concatenate(
            [
                np.asarray(mx.argmax(readout(hidden[j : j + 32], packed), axis=-1))
                for j in range(0, len(hidden), 32)
            ]
        )
        assert len(tail) == k - 2
        tails.append(np.concatenate([[-1, -1], tail]))
    tails = np.concatenate(tails)

    def measure(model, scale):
        picks = [[], []]
        for start in range(0, len(dev_ix), 48):
            ix = dev_ix[start : start + 48]
            index = mx.array(ix.astype(np.int32))
            small = data["x"][index]
            for h in (0, 1):
                dep = mx.array(np.minimum(data["positions"][ix], h).astype(np.int32))
                delta = model(small, data["history"][index - dep], dep)
                hidden = (small.astype(mx.float32) + scale * delta).astype(mx.float16)
                picks[h].append(np.asarray(mx.argmax(readout(hidden, packed), axis=-1)))
        return statistics(
            check, np.stack([np.concatenate(picks[0]), np.concatenate(picks[1]), tails])
        )

    baseline = mx.load(str(args.baseline))

    def baseline_delta(hidden, history, depth):
        local = normalized(hidden) @ baseline["hidden"]
        context = (normalized(history) @ baseline["target"]) * baseline["depth"][depth]
        return (local + context) @ baseline["project"]

    ref = measure(baseline_delta, 1.0)
    report = dict(
        training_rows=len(fit),
        all_rows=len(ids),
        outside_old_top8=injected,
        dev_questions=int((dev & code).sum()),
        baseline=ref,
        models={},
    )
    print("baseline", ref, flush=True)

    def train_rank(rank):
        mx.random.seed(42)
        rng = np.random.default_rng(42)
        model = Adapter(data["x"].shape[1], rank, data["history"].shape[1])
        opt = optim.AdamW(learning_rate=6e-4, weight_decay=0.025)
        opt.init(model.trainable_parameters())
        state = [model.state, opt.state]

        def loss_fn(model, i, d):
            delta = model(data["x"][i], data["history"][i - d], d)
            pred = scores[i] + mx.sum(delta[:, None, :] * emb[embedding_indices[i]], axis=-1)
            return -mx.mean(nn.log_softmax(pred, axis=-1)[:, -1]) + 0.25 * mx.mean(delta * delta)

        grad = nn.value_and_grad(model, loss_fn)

        def update(i, d):
            loss, g = grad(model, i, d)
            opt.update(model, g)
            return loss

        update = mx.compile(update, inputs=state, outputs=state)
        for step in range(1, 601):
            ix = rng.choice(fit, 256, replace=True, p=sampling_weights).astype(np.int32)
            dep = np.minimum(
                data["positions"][ix], rng.integers(0, 2, size=len(ix), dtype=np.int32)
            )
            loss = update(mx.array(ix), mx.array(dep))
            mx.eval(loss, state)
            if step in (150, 350, 600):
                for scale in (0.5, 1.0):
                    name = f"r{rank}-s{step}-x{scale:g}"
                    metric = measure(model, scale)
                    report["models"][name] = metric
                    model.export(args.output / (name + ".safetensors"), scale)
                    print(name, metric, flush=True)

    for rank in (32, 64):
        train_rank(rank)
    report["selected"] = min(
        report["models"],
        key=lambda k: (report["models"][k]["rounds"], -report["models"][k]["hits"][2], k),
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
