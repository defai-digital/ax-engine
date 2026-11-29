"""Collect target and small states for teacher-forced Python standard-library code."""

import argparse
import ast
import hashlib
import json
import sysconfig
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from tokenizers import Tokenizer


def windows(tok, wanted):
    root = Path(sysconfig.get_path("stdlib"))
    found = []
    excluded = {
        "site-packages",
        "test",
        "tests",
        "idlelib",
        "ensurepip",
        "turtledemo",
        "venv",
        "__pycache__",
    }
    for file in sorted(root.rglob("*.py")):
        rel = file.relative_to(root)
        if excluded.intersection(rel.parts) or rel.name.startswith("test"):
            continue
        try:
            text = file.read_text("utf-8")
            tree = ast.parse(text)
        except (ValueError, SyntaxError, UnicodeError):
            continue
        lines = text.splitlines(keepends=True)
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            body = "".join(lines[node.lineno - 1 : node.end_lineno])
            if len(body) < 350:
                continue
            ids = tok.encode(body, add_special_tokens=False).ids[:224]
            if len(ids) < 96:
                continue
            name = str(rel) + ":" + node.name
            found.append(
                (
                    hashlib.sha256(name.encode()).hexdigest(),
                    str(rel),
                    name,
                    ids,
                    hashlib.sha256(body.encode()).hexdigest(),
                )
            )
    seen = set()
    for _, file, name, ids, digest in sorted(found):
        if file in seen:
            continue
        seen.add(file)
        yield name, ids, digest
        if len(seen) >= wanted:
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["target", "small", "output"]:
        p.add_argument(k, type=Path)
    p.add_argument("--windows", type=int, default=128)
    a = p.parse_args()
    if a.windows < 1:
        p.error("--windows must be positive")
    a.output.mkdir(parents=True, exist_ok=False)
    tok = Tokenizer.from_file(str(a.target / "tokenizer.json"))
    if tok.get_vocab() != Tokenizer.from_file(str(a.small / "tokenizer.json")).get_vocab():
        raise ValueError("token ID mismatch")
    corpus = list(windows(tok, a.windows))
    print("modules", len(corpus), flush=True)
    target = load(str(a.target))[0].language_model
    small = load(str(a.small))[0].language_model
    head = (
        target.model.embed_tokens.as_linear if target.args.tie_word_embeddings else target.lm_head
    )
    manifest = []
    for i, (name, ids, digest) in enumerate(corpus):
        src = mx.array([ids], dtype=mx.int32)
        hidden = target.model(src)[0]
        x = small.model(src)[0]
        # Full next-token categorical teacher, in short row blocks to bound temporary logits.
        pred = mx.concatenate(
            [mx.argmax(head(hidden[j : j + 32]), axis=-1) for j in range(0, len(ids), 32)]
        )
        mx.eval(x, hidden, pred)
        pred = np.asarray(pred)
        anchor = np.arange(16, len(ids) - 1)
        same_anchor = pred[anchor - 1] == np.asarray(ids)[anchor]
        name_file = f"window-{i:04d}.npz"
        np.savez(
            a.output / name_file,
            tokens=np.asarray(ids, dtype=np.int32),
            x=np.asarray(x[16:-1].astype(mx.float16)),
            h=np.asarray(hidden[15:-2].astype(mx.float16)),
            target=pred[anchor].astype(np.int32),
            anchor_match=same_anchor,
            anchor=np.asarray(ids, dtype=np.int32)[anchor],
        )
        manifest.append(
            dict(
                symbol=name,
                source_sha256=digest,
                token_sha256=hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest(),
                rows=len(anchor),
                teacher_anchors=int(same_anchor.sum()),
                file=name_file,
            )
        )
        if i % 16 == 0:
            print(i, name, int(same_anchor.sum()), len(anchor), flush=True)
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
