"""Train the optional resident request gate on the frozen 0.8B model's final prompt row."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from safetensors.numpy import save_file
from tokenizers import Tokenizer


def examples(tokenizer, data):
    tokens, labels = [], []
    for label, contracts in ((1, data["source"]), (-1, data["other"])):
        for j, contract in enumerate(contracts):
            for i, task in enumerate(data["tasks"]):
                text = task + " " + contract if (i + j) % 2 else contract + "\n" + task
                chat = (
                    "<|im_start|>user\n"
                    + text
                    + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
                for prompt in (chat, text):
                    tokens.append(tokenizer.encode(prompt, add_special_tokens=False).ids)
                    labels.append(label)
    return tokens, np.asarray(labels)


def last_rows(model, sequences):
    features = np.empty((len(sequences), model.norm.weight.size), dtype=np.float64)
    ordered = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    for start in range(0, len(ordered), 8):
        indices = ordered[start : start + 8]
        batch = [sequences[i] for i in indices]
        width = max(map(len, batch))
        padded = mx.array([row + [0] * (width - len(row)) for row in batch], mx.int32)
        last = mx.array([len(row) - 1 for row in batch])
        hidden = model(padded)[mx.arange(len(batch)), last].astype(mx.float32)
        features[indices] = np.asarray(hidden)
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resident_pack", type=Path)
    parser.add_argument("output", type=Path, help="destination .safetensors file")
    parser.add_argument(
        "--contracts",
        type=Path,
        default=Path(__file__).with_name("resident-context-contracts.json"),
    )
    args = parser.parse_args()
    tokenizer_file = args.resident_pack / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokenizer_file))
    specs = json.loads(args.contracts.read_text())
    if set(specs["fit"]["tasks"]) & set(specs["calibration"]["tasks"]):
        raise ValueError("calibration tasks overlap training")
    fit_text, y = examples(tok, specs["fit"])
    cal_text, labels = examples(tok, specs["calibration"])
    unique = {tuple(ids) for ids in fit_text + cal_text}
    if len(unique) != len(fit_text) + len(cal_text):
        raise ValueError("duplicate tokenized prompt in fit or calibration")
    model = load(str(args.resident_pack))[0].language_model.model
    fit = last_rows(model, fit_text)
    cal = last_rows(model, cal_text)
    mean_x, mean_y = fit.mean(axis=0), np.mean(y)
    centered = fit - mean_x
    covariance = centered.T @ centered
    rhs = centered.T @ (y - mean_y)
    results, best = [], None
    for strength in (0.003, 0.03, 0.3, 3.0):
        weight = np.linalg.solve(covariance + strength * np.eye(fit.shape[1]), rhs)
        offset = mean_y - mean_x @ weight
        scores = cal @ weight + offset
        offset -= max(0.0, scores[labels < 0].max() + 0.025)
        weight = weight.astype(np.float32)
        offset = np.float32(offset)
        admit = cal @ weight + offset >= 0.0
        true_positive = int(np.sum(admit & (labels > 0)))
        false_positive = int(np.sum(admit & (labels < 0)))
        order = (true_positive, -false_positive, strength)
        results.append(
            dict(ridge=strength, true_positive=true_positive, false_positive=false_positive)
        )
        if best is None or order > best[0]:
            best = (order, weight, offset)
    order, weight, offset = best
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file({"weight": weight, "offset": np.asarray([offset])}, str(args.output))
    print(
        json.dumps(
            dict(
                checkpoint_sha256=file_digest(args.output),
                contracts_sha256=file_digest(args.contracts),
                tokenizer_sha256=file_digest(tokenizer_file),
                train=len(y),
                calibration_positive=int(sum(labels > 0)),
                calibration_negative=int(sum(labels < 0)),
                selected_ridge=order[-1],
                calibration=results,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
