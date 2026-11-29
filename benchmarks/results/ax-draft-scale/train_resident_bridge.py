"""Train a one-step draft from the target's pre-anchor state and the known anchor."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from train_resident_adapter import (
    audit_overlap,
    calibration_mask,
    normalized,
    read_scope,
    readout,
)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["pack", "adapter", "output"]:
        p.add_argument(field, type=Path)
    for name in ["train", "earlier", "later"]:
        p.add_argument(
            "--" + name,
            type=Path,
            nargs=3,
            required=True,
            metavar=("RESIDENT", "PROMPTS", "TEACHER"),
        )
    p.add_argument(
        "--cached-only",
        action="store_true",
        help="train the previous-state ablation only",
    )
    return p.parse_args()


class Bridge(nn.Module):
    def __init__(self, hidden, target, use_history, joint, use_previous=False):
        super().__init__()
        self.anchor = nn.Linear(hidden, 512)
        self.history = nn.Linear(target, 512, bias=False) if use_history else None
        self.previous = nn.Linear(hidden, 512, bias=False) if use_previous else None
        self.up = nn.Linear(512, 1024)
        self.out = nn.Linear(1024, hidden)
        self.joint = joint

    def __call__(self, emb, history, previous):
        v = self.anchor(normalized(emb))
        if self.history is not None:
            v = v + self.history(normalized(history))
        if self.previous is not None:
            v = v + self.previous(normalized(previous))
        return self.out(nn.gelu(self.up(nn.gelu(v))))


def scores(pred, target):
    okay = pred == target
    return dict(correct=int(okay.sum()), count=len(okay), agreement=float(okay.mean()))


def main():
    args = arguments()
    args.output.mkdir(parents=True, exist_ok=True)
    data = {name: read_scope(*getattr(args, name)) for name in ["train", "earlier", "later"]}
    audit_overlap({"train": data["train"], "fresh": data["earlier"], "later": data["later"]})
    for name, ds in data.items():
        rows = [
            json.loads(line)
            for line in (getattr(args, name)[0] / "sequences.jsonl").read_text().splitlines()
        ]
        if [r["id"] for r in rows] != ds["names"].tolist():
            raise ValueError("capture order differs")
        anchors = np.concatenate(
            [r["tokens"][:n] for r, n in zip(rows, ds["lengths"], strict=True)]
        )
        ds["anchors"] = mx.array(anchors.astype(np.int32))
    train = data["train"]
    dev, code = calibration_mask(train["names"])
    dev_rows = np.repeat(dev, train["lengths"])
    code_rows = np.repeat(code, train["lengths"])
    keep = np.flatnonzero(~dev_rows)
    coding = np.flatnonzero(~dev_rows & code_rows)
    other = np.flatnonzero(~dev_rows & ~code_rows)
    bank = np.union1d(np.arange(2048), train["targets"][keep]).astype(np.int32)
    labels = np.searchsorted(bank, train["targets"])
    # Only training rows are consumed by the loss; testing uses the complete vocabulary.
    targets = mx.array(labels.astype(np.int32))
    model = load(str(args.pack))[0].language_model
    embed = model.model.embed_tokens
    if not model.args.tie_word_embeddings or embed.bits != 8 or embed.group_size != 64:
        raise ValueError("expected tied 8-bit resident embedding")
    f = mx.dequantize(embed.weight, embed.scales, embed.biases, group_size=64, bits=8).astype(
        mx.float16
    )
    packed = mx.quantize(f, group_size=64, bits=6)
    dense_bank = mx.dequantize(*(a[mx.array(bank)] for a in packed), group_size=64, bits=6)
    mx.eval(dense_bank, packed)
    for ds in data.values():
        ds["emb"] = embed(ds["anchors"])
        # A new request cannot see the last small hidden row of the previous request.
        positions = mx.array(ds["positions"])
        indices = mx.maximum(mx.arange(len(positions)) - 1, 0)
        ds["previous"] = mx.where(
            (positions > 0)[:, None], ds["x"][indices], mx.zeros_like(ds["x"])
        )
        mx.eval(ds["emb"], ds["previous"])
    adapter = mx.load(str(args.adapter))
    select = {
        "dev": (train, np.flatnonzero(dev_rows & code_rows)),
        "earlier": (data["earlier"], np.arange(len(data["earlier"]["targets"]))),
        "later": (data["later"], np.arange(len(data["later"]["targets"]))),
    }

    baseline = {}

    def evaluate(transform, names, store_baseline=False):
        out = {}
        for name in names:
            ds, ix = select[name]
            picks, margins = [], []
            for start in range(0, len(ix), 48):
                i = mx.array(ix[start : start + 48].astype(np.int32))
                x = transform(ds, i).astype(mx.float16)
                logits = readout(x, packed)
                top = mx.topk(logits, 2, axis=-1)
                picks.extend(np.asarray(mx.argmax(logits, axis=-1)).tolist())
                margins.extend(
                    np.asarray(mx.abs(top[:, 0].astype(mx.float32) - top[:, 1])).tolist()
                )
            ref = ds["targets"][ix]
            pred = np.array(picks)
            margin = np.array(margins)
            if store_baseline:
                baseline[name] = pred
            result = scores(pred, ref)
            result["margin_thresholds"] = {
                str(v): dict(
                    **scores(pred[margin >= v], ref[margin >= v]),
                    resident_correct=int((baseline[name][margin >= v] == ref[margin >= v]).sum()),
                    coverage=float((margin >= v).mean()),
                )
                for v in (1, 2, 4, 8)
                if (margin >= v).any()
            }
            out[name] = result
        return out

    def adapted(ds, i):
        x = ds["x"][i]
        h = ds["history"][i]
        z = (
            normalized(x) @ adapter["hidden"]
            + (normalized(h) @ adapter["target"]) * adapter["depth"][0]
        )
        return x.astype(mx.float32) + z @ adapter["project"]

    report = dict(
        fit_requests=int((~dev).sum()),
        fit_positions=len(keep),
        bank_rows=len(bank),
        adapted_resident=evaluate(adapted, select, store_baseline=True),
        true_resident=evaluate(lambda ds, i: ds["x"][i], select),
        arms={},
    )
    print("resident", report["adapted_resident"]["dev"]["agreement"], flush=True)
    arms = [
        ("anchor_only", False, True),
        ("hidden_mse", True, False),
        ("joint", True, True),
        ("cached_joint", True, True),
    ]

    def train_arm(arm, use_h, joint):
        mx.random.seed(17)
        rng = np.random.default_rng(17)
        net = Bridge(
            train["x"].shape[1],
            train["history"].shape[1],
            use_h,
            joint,
            arm == "cached_joint",
        )
        opt = optim.AdamW(learning_rate=0.0008, weight_decay=0.001)

        def loss_fn(net, ix):
            y = net(train["emb"][ix], train["history"][ix], train["previous"][ix])
            truth = train["x"][ix].astype(mx.float32)
            mse = mx.mean((y - truth) ** 2) / (mx.mean(truth**2) + 1e-5)
            if not net.joint:
                return mse
            logits = (y.astype(mx.float16) @ dense_bank.T).astype(mx.float32)
            soft = (truth.astype(mx.float16) @ dense_bank.T).astype(mx.float32)
            p = mx.softmax(soft / 2, axis=-1)
            distill = mx.mean(mx.logsumexp(logits / 2, axis=-1) - mx.sum(p * logits / 2, axis=-1))
            return (
                nn.losses.cross_entropy(logits, targets[ix], reduction="mean")
                + 0.4 * distill
                + 0.6 * mse
            )

        value_grad = nn.value_and_grad(net, loss_fn)

        def update(ix):
            value, grad = value_grad(net, ix)
            opt.update(net, grad)
            return value

        opt.init(net.trainable_parameters())
        state = [net.state, opt.state]
        step_fn = mx.compile(update, inputs=state, outputs=state)
        mx.eval(net.parameters())
        best = -1
        checkpoints = {}
        saved = None
        for step in range(1, 1201):
            ii = np.concatenate([rng.choice(coding, 96), rng.choice(other, 96)]).astype(np.int32)
            val = step_fn(mx.array(ii))
            mx.eval(val, state)
            if step not in [300, 600, 1200]:
                continue
            dev_result = evaluate(
                lambda ds, i: net(ds["emb"][i], ds["history"][i], ds["previous"][i]),
                ["dev"],
            )["dev"]
            checkpoints[str(step)] = dev_result
            if dev_result["correct"] > best:
                best = dev_result["correct"]
                best_step = step
                saved = {k: mx.array(v) for k, v in tree_flatten(net.parameters())}
            print(arm, step, dev_result["agreement"], flush=True)
        net.update(tree_unflatten(list(saved.items())))
        if arm in ("joint", "cached_joint"):
            mx.save_safetensors(str(args.output / (arm + ".safetensors")), saved)
        return dict(
            checkpoints=checkpoints,
            selected_step=best_step,
            scores=evaluate(
                lambda ds, i: net(ds["emb"][i], ds["history"][i], ds["previous"][i]),
                select,
            ),
        )

    for arm, use_h, joint in arms:
        if args.cached_only and arm != "cached_joint":
            continue
        report["arms"][arm] = train_arm(arm, use_h, joint)
        (args.output / "bridge-results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
