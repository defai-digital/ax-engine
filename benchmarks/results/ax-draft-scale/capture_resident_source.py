"""Collect target and small states for teacher-forced Python standard-library code."""

import argparse
import ast
import hashlib
import json
import shutil
import sysconfig
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from tokenizers import Tokenizer


def windows(tok, wanted, previous=None):
    """The initial corpus uses one top-level function per file. Extensions include methods."""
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
        nodes = tree.body if previous is None else ast.walk(tree)
        for node in nodes:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            body = "".join(lines[node.lineno - 1 : node.end_lineno])
            if len(body) < 350:
                continue
            ids = tok.encode(body, add_special_tokens=False).ids[:224]
            if len(ids) < 96:
                continue
            name = f"{rel}:{node.name}"
            if previous is not None:
                name += f":{node.lineno}"
            found.append(
                (
                    hashlib.sha256(name.encode()).hexdigest(),
                    str(rel),
                    name,
                    ids,
                    hashlib.sha256(body.encode()).hexdigest(),
                )
            )
    per_file = {}
    limit = 1 if previous is None else 4
    hashes = {r["source_sha256"] for r in previous or []}
    emitted = 0
    for _, file, name, ids, digest in sorted(found):
        if per_file.get(file, 0) >= limit or (previous is not None and digest in hashes):
            continue
        hashes.add(digest)
        per_file[file] = per_file.get(file, 0) + 1
        yield name, ids, digest
        emitted += 1
        if emitted == wanted:
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["target", "small", "output"]:
        p.add_argument(k, type=Path)
    p.add_argument("--windows", type=int, default=128)
    p.add_argument(
        "--extend-from",
        type=Path,
        help="copy a corpus and capture additional functions, up to four per file",
    )
    a = p.parse_args()
    if a.windows < 1:
        p.error("--windows must be positive")
    a.output.mkdir(parents=True, exist_ok=False)
    tok = Tokenizer.from_file(str(a.target / "tokenizer.json"))
    if tok.get_vocab() != Tokenizer.from_file(str(a.small / "tokenizer.json")).get_vocab():
        raise ValueError("token ID mismatch")
    previous = None
    if a.extend_from:
        previous = json.loads((a.extend_from / "manifest.json").read_text())
        for row in previous:
            filename = row["file"]
            if Path(filename).name != filename or not filename.endswith(".npz"):
                raise ValueError("expected a local capture filename")
            shutil.copyfile(a.extend_from / filename, a.output / filename)
    corpus = list(windows(tok, a.windows, previous))
    print("modules", len(corpus), flush=True)
    target = load(str(a.target))[0].language_model
    small = load(str(a.small))[0].language_model
    head = (
        target.model.embed_tokens.as_linear if target.args.tie_word_embeddings else target.lm_head
    )
    manifest = list(previous or [])
    prior_files = {row["file"] for row in manifest}
    next_extra = 0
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
        if previous is not None:
            while f"extra-{next_extra:04d}.npz" in prior_files:
                next_extra += 1
            name_file = f"extra-{next_extra:04d}.npz"
            next_extra += 1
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
