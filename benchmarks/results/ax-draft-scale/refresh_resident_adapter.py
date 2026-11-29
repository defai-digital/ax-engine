"""Refresh the deployed two-depth resident adapter against its own hard negatives."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm import load
from probe_resident_mtp_tail import MtpTail
from train_resident_adapter import (
    Adapter,
    audit_overlap,
    calibration_mask,
    normalized,
    quantized_head,
    read_scope,
    readout,
    rows,
    statistics,
)


def validate_source_capture(row, capture):
    tokens = capture["tokens"]
    start = row.get("anchor_start", 16)
    if not isinstance(start, int) or not 1 <= start < len(tokens) - 1:
        raise ValueError(f"invalid first anchor position for {row['symbol']}")
    anchors = tokens[start:-1]
    mask = capture["anchor_match"]
    digest = hashlib.sha256(tokens.astype("<i4").tobytes()).hexdigest()
    if digest != row["token_sha256"] or not np.array_equal(anchors, capture["anchor"]):
        raise ValueError(f"source capture and anchor IDs differ for {row['symbol']}")
    if (
        mask.dtype != np.bool_
        or mask.shape != anchors.shape
        or capture["target"].shape != anchors.shape
        or capture["x"].shape[0] != len(anchors)
        or capture["h"].shape[0] != len(anchors)
        or row["rows"] != len(anchors)
        or int(mask.sum()) != row["teacher_anchors"]
    ):
        raise ValueError(f"source capture has incorrect row counts for {row['symbol']}")
    return mask


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ["pack", "baseline", "source", "out"]:
        p.add_argument(n, type=Path)
    for n in ["train", "fresh", "later"]:
        p.add_argument("--" + n, nargs=3, type=Path, required=True)
    p.add_argument(
        "--source-depth-one",
        action="store_true",
        help="compare confirmed two-anchor source prefixes with matched on-policy second guesses",
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = {k: read_scope(*getattr(args, k)) for k in ["train", "fresh", "later"]}
    audit_overlap(data)
    train = data["train"]
    dev, code = calibration_mask(train["names"])
    base = mx.load(str(args.baseline))
    packed = quantized_head(args.pack)

    def correction(weights, x, h, d):
        local = normalized(x) @ weights["hidden"]
        context = (normalized(h) @ weights["target"]) * weights["depth"][d]
        return (local + context) @ weights["project"]

    adjust = partial(correction, base)
    lm = load(str(args.pack))[0].language_model
    mtp = MtpTail(lm, args.pack / "mtp.safetensors")

    def canonical(name, mask):
        ds = data[name]
        indices = np.flatnonzero(np.repeat(mask, ds["lengths"]))
        prompts = {r["id"]: r["input_ids"] for r in rows(getattr(args, name)[1])}
        tails = []
        for row, k, keep in zip(
            rows(getattr(args, name)[0] / "sequences.jsonl"), ds["lengths"], mask, strict=True
        ):
            if not keep:
                continue
            prompt = prompts[row["id"]]
            if k <= 2:
                tails.append(np.full(k, -1))
                continue
            src = mx.array([prompt + row["tokens"][: k + 1]], dtype=mx.int32)
            z, _, _ = mtp.teacher(lm.model(src[:, :-1]).astype(mx.float16), src[:, 1:])
            z = z[0, len(prompt) + 1 : -1]
            tokens = np.concatenate(
                [
                    np.asarray(mx.argmax(readout(z[j : j + 32], packed), axis=-1))
                    for j in range(0, len(z), 32)
                ]
            )
            assert len(tokens) == k - 2
            tails.append(np.concatenate([[-1, -1], tokens]))
        return (
            ds,
            indices,
            np.concatenate(tails),
            dict(targets=ds["targets"][indices], lengths=ds["lengths"][mask]),
        )

    scopes = {"dev": canonical("train", dev & code)}

    def measure(fn, scope):
        ds, ix, tail, ref = scope
        pred = [[], []]
        for j in range(0, len(ix), 64):
            pos = ix[j : j + 64]
            i = mx.array(pos.astype(np.int32))
            x = ds["x"][i]
            for depth in range(2):
                d = mx.array(np.minimum(ds["positions"][pos], depth).astype(np.int32))
                state = (x.astype(mx.float32) + fn(x, ds["history"][i - d], d)).astype(mx.float16)
                pred[depth].append(np.asarray(mx.argmax(readout(state, packed), axis=-1)))
        return statistics(ref, np.stack([np.concatenate(z) for z in pred] + [tail]))

    # Mine negatives from the deployed readout using only history available at round start.
    xs = []
    hs = []
    ds = []
    ys = []
    fit = np.flatnonzero(np.repeat(~dev, train["lengths"]))
    flags = []
    for depth in range(2):
        ix = fit[train["positions"][fit] >= depth]
        i = mx.array(ix.astype(np.int32))
        xs.append(train["x"][i])
        hs.append(train["history"][i - depth])
        ds.extend([depth] * len(ix))
        ys.extend(train["targets"][ix])
        flags.extend(np.repeat(code, train["lengths"])[ix].astype(int))
    held_grams = set()

    def grams(tokens):
        return {tuple(tokens[j : j + 24]) for j in range(len(tokens) - 23)}

    dev_names = set(train["names"][dev])
    for scope in ("train", "fresh", "later"):
        capture, prompt_file, _ = getattr(args, scope)
        prompts = {r["id"]: r["input_ids"] for r in rows(prompt_file)}
        for r in rows(capture / "sequences.jsonl"):
            if scope != "train" or r["id"] in dev_names:
                held_grams.update(grams(prompts[r["id"]] + r["tokens"]))
    excluded_source = []
    for row in rows_source(args.source):
        with np.load(args.source / row["file"]) as q:
            tokens = q["tokens"]
            mask = validate_source_capture(row, q)
            count = int(mask.sum())
            if grams(tokens.tolist()) & held_grams:
                excluded_source.append(row["symbol"])
                continue
            if not count:
                continue
            xs.append(mx.array(q["x"][mask]))
            hs.append(mx.array(q["h"][mask]))
            ys.extend(q["target"][mask])
            ds.extend([0] * count)
            flags.extend([2] * count)
            if args.source_depth_one:
                # The context comes from before the first anchor in the round.
                # At the second guess the resident has consumed both anchors.
                second = np.flatnonzero(mask[1:] & mask[:-1]) + 1
                if not np.array_equal(q["target"][second - 1], q["anchor"][second]):
                    raise ValueError(f"consecutive teacher anchors differ for {row['symbol']}")
                xs.append(mx.array(q["x"][second]))
                hs.append(mx.array(q["h"][second - 1]))
                ys.extend(q["target"][second])
                ds.extend([1] * len(second))
                flags.extend([3] * len(second))
    x = mx.concatenate(xs)
    h = mx.concatenate(hs)
    dep = mx.array(ds, dtype=mx.int32)
    y = mx.array(np.asarray(ys, dtype=np.int32))
    flags = np.asarray(flags)
    candidates = []
    references = []
    for j in range(0, len(y), 64):
        sl = slice(j, j + 64)
        z = adjust(x[sl], h[sl], dep[sl])
        a = (x[sl].astype(mx.float32) + z).astype(mx.float16)
        log = readout(a, packed)
        gold = y[sl, None]
        masked = mx.put_along_axis(log, gold, mx.array(-float("inf"), log.dtype), axis=-1)
        neg = mx.argpartition(-masked, 6, axis=-1)[:, :7]
        ids = mx.concatenate([neg, gold], axis=1)
        candidates.append(np.asarray(ids))
        references.append(np.asarray(mx.take_along_axis(log, ids, axis=1)).astype(np.float32))
    ids = np.concatenate(candidates)
    vocab, inv = np.unique(ids, return_inverse=True)
    v = mx.array(vocab)
    slot = mx.array(inv.reshape(ids.shape).astype(np.int32))
    emb = mx.dequantize(*(a[v] for a in packed), bits=6, group_size=64).astype(mx.float32)
    ref = mx.array(np.concatenate(references))
    mx.eval(slot, emb, ref)
    base_dev = measure(adjust, scopes["dev"])
    candidates = {"baseline": base_dev}
    groups = (0, 1, 2, 3) if args.source_depth_one else (0, 1, 2)
    report = dict(
        excluded_source=excluded_source,
        baseline=base_dev,
        counts={str(k): int((flags == k).sum()) for k in groups},
        dev=candidates,
    )
    print("baseline", report["counts"], base_dev, flush=True)

    def start():
        model = Adapter(x.shape[1], base["hidden"].shape[-1], h.shape[-1])
        for key in ("hidden", "target", "project"):
            getattr(model, key).weight = mx.array(np.array(base[key].T))
        model.depth.weight = mx.array(np.array(base["depth"]))
        return model

    pools = {k: np.flatnonzero(flags == k) for k in groups}
    comparison_depth = int(args.source_depth_one)
    generated_control = np.flatnonzero((flags == 1) & (np.asarray(ds) == comparison_depth))

    def train_arm(extra):
        model = start()
        opt = optim.AdamW(learning_rate=1e-4, weight_decay=0.001)
        opt.init(model.trainable_parameters())
        state = [model.state, opt.state]

        def loss_fn(model, i):
            dx = model(x[i], h[i], dep[i]) - adjust(x[i], h[i], dep[i])
            logits = ref[i] + mx.sum(dx[:, None, :] * emb[slot[i]], axis=-1)
            return -mx.mean(nn.log_softmax(logits, axis=-1)[:, -1]) + 0.6 * mx.mean(dx * dx)

        grad = nn.value_and_grad(model, loss_fn)

        def update(i):
            val, g = grad(model, i)
            opt.update(model, g)
            return val

        if args.source_depth_one:
            extra_pool = pools[3] if extra else generated_control
            batches = [(pools[0], 64), (pools[1], 128), (pools[2], 32), (extra_pool, 32)]
            label = "source-d1" if extra else "onpolicy-d1"
        else:
            extra_pool = pools[2] if extra else generated_control
            batches = [(pools[0], 64), (pools[1], 128), (extra_pool, 64)]
            label = "mixed" if extra else "onpolicy"
        if any(not len(pool) for pool, _ in batches):
            raise ValueError("source or generated training pool is empty")
        rng = np.random.default_rng(184)
        for step in range(1, 601):
            # Keep the number of coding rows and optimizer steps fixed across arms.
            ix = np.concatenate([rng.choice(pool, n) for pool, n in batches])
            v = update(mx.array(ix.astype(np.int32)))
            mx.eval(v, state)
            if step in (150, 350, 600):
                key = f"{label}-{step}"
                candidates[key] = measure(model, scopes["dev"])
                model.export(args.out / (key + ".safetensors"), 1.0)
                print(key, candidates[key], flush=True)

    train_arm(False)
    train_arm(True)
    best = min(
        candidates,
        key=lambda k: (candidates[k]["rounds"], -candidates[k]["hits"][2], k != "baseline"),
    )
    report["selected"] = best
    winner = None if best == "baseline" else mx.load(str(args.out / (best + ".safetensors")))
    for name in ["fresh", "later"]:
        scope = canonical(name, np.ones(len(data[name]["names"]), dtype=bool))
        metric = {"baseline": measure(adjust, scope)}
        if winner is not None:
            metric[best] = measure(partial(correction, winner), scope)
        report[name] = metric
    (args.out / "scores.json").write_text(json.dumps(report, indent=2) + "\n")


def rows_source(root):
    return json.loads((root / "manifest.json").read_text())


if __name__ == "__main__":
    main()
