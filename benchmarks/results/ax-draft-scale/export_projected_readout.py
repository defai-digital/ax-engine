#!/usr/bin/env python3
"""Train and fold a projected target readout into the existing AX Draft v3 layout."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from replay_pair_routing import load_draft
from train_context_attention import (
    assess,
    base_scores,
    digest,
    picks,
)
from train_projected_readout import (
    GATE_SWEEP,
    WIDTH,
    load_cohorts,
    pack_readout,
    projected_scores,
    replay,
    train,
)


def fold(model, readout, embeddings, ids, transition_rank):
    weight, intercept = readout
    classes = len(ids)
    unknown = model.anchor(mx.zeros((1, embeddings.shape[1])))
    anchors = model.anchor(embeddings[ids].astype(mx.float32))
    return {
        "context.weight": model.hidden.weight,
        "anchor.weight": mx.concatenate((anchors, unknown), axis=0),
        "mix.weight": model.mix.weight,
        "mix.bias": model.mix.bias,
        "depth": mx.zeros((2, WIDTH)),
        "depth_down.weight": mx.zeros((64, WIDTH)),
        "depth_gate": mx.zeros((2, 64)),
        "depth_up.weight": mx.zeros((WIDTH, 64)),
        "output.weight": weight @ model.query.weight,
        "output.bias": intercept + weight @ model.query.bias,
        "parent.weight": mx.zeros((classes, transition_rank)),
        "child": mx.zeros((classes, transition_rank)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("output", type=Path)
    for group in ("training", "code", "chat", "math"):
        parser.add_argument(f"--{group}", nargs=2, type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1600)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("expected positive steps")
    mx.set_default_device(mx.gpu)
    config, _ = load_draft(args.checkpoint)
    provenance = json.loads(args.frozen.with_suffix(".json").read_text())
    training_fingerprint = digest(args.training[1])
    frozen_fingerprint = digest(args.frozen)
    if (
        provenance["training_input_sha256"] != training_fingerprint
        or provenance["base_checkpoint_sha256"] != digest(args.checkpoint / "model.safetensors")
        or provenance["frozen_sha256"] != frozen_fingerprint
    ):
        raise ValueError("frozen tensors do not match their training and base receipts")
    params = mx.load(str(args.frozen))
    factors, embeddings = params["readout"], params["embeddings"]
    ids = params["training_vocab"].astype(mx.int32)
    vocab = config["target_vocab_size"]
    traces = load_cohorts(
        {group: getattr(args, group) for group in ("training", "code", "chat", "math")}, config
    )

    words = np.asarray(ids)
    train_ids = np.array(
        sorted(
            set(config["vocabulary"]).union(
                traces["training"].gold[mx.array(traces["training"].misses)].tolist()
            )
        ),
        np.int32,
    )
    if not np.array_equal(train_ids, words) or len(traces["code"].requests) <= 8:
        raise ValueError(
            "frozen vocabulary disagrees with training labels or missing code followup"
        )
    table = np.full(vocab, len(words), dtype=np.int32)
    table[words] = np.arange(len(words), dtype=np.int32)
    table = mx.array(table)
    masked = mx.where((table < len(words))[:, None], embeddings, 0)
    mx.eval(masked, table)
    model, losses = train(
        traces["training"],
        masked,
        factors,
        params["center"],
        params["basis"],
        train_ids,
        "native_feature",
        args.steps,
        42,
    )
    readout = pack_readout(factors[ids], mx.float32)
    tensors = fold(model, readout, embeddings, ids, config["rank"])
    mx.eval(tensors)

    def original(trace, indices):
        anchor = masked[trace.anchors[indices]].astype(mx.float32)
        return picks(projected_scores(model(trace.hidden[indices], anchor), readout), ids)

    def folded(trace, indices):
        return picks(
            base_scores(trace.hidden[indices], table[trace.anchors[indices]], tensors), ids
        )

    timing = json.loads(Path(__file__).with_name("scheduled-verifier-width-runs.json").read_text())[
        "layer"
    ]
    actual = {group: replay(traces[group], folded) for group in ("code", "chat", "math")}
    dev, followup = actual["code"][:8], actual["code"][8:]
    sweep = {gate: assess(dev, gate, timing["code"], 0.0) for gate in GATE_SWEEP}
    gate = max(sweep, key=lambda item: sweep[item]["estimated_tps"])
    checks = {}
    for group, rows in actual.items():
        reference = replay(traces[group], original)
        comparisons = [
            (a, b)
            for (_, (_, _, x)), (_, (_, _, y)) in zip(reference, rows, strict=True)
            for a, b in zip(x, y, strict=True)
        ]
        checks[group] = {
            "positions": len(comparisons),
            "argmax_differences": sum(a[0] != b[0] for a, b in comparisons),
            "proposal_differences": sum(
                (a[0] if a[1] >= gate else None) != (b[0] if b[1] >= gate else None)
                for a, b in comparisons
            ),
            "max_margin_difference": max(abs(a[1] - b[1]) for a, b in comparisons),
        }

    args.output.mkdir(exist_ok=False)
    cx = {
        **config,
        "width": WIDTH,
        "depth": 2,
        "vocabulary": words.tolist(),
        "proposal_margin": gate,
    }
    (args.output / "config.json").write_text(json.dumps(cx) + "\n")
    path = args.output / "model.safetensors"
    mx.save_safetensors(
        str(path), {name: array.astype(mx.float32) for name, array in tensors.items()}
    )
    result = {
        "device": str(mx.default_device()),
        "steps": args.steps,
        "training_sha256": training_fingerprint,
        "frozen_sha256": frozen_fingerprint,
        "export_sha256": digest(path),
        "margin": gate,
        "training_loss": losses,
        "development_sweep": sweep,
        "folded_agreement": checks,
        "folded_replay": {
            group: assess(rows, gate, timing["chat" if group == "chat" else "code"], 0.0)
            for group, rows in {
                "code_dev": dev,
                "code_followup": followup,
                **{group: actual[group] for group in ("chat", "math")},
            }.items()
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
