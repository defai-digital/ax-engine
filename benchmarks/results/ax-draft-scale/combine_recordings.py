"""Combine compatible teacher recordings using only their final feature rows."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from train_ax_draft import read_recording


def combine(sources, destination, limit_first):
    recordings = [read_recording(source) for source in sources]
    features = {(meta["hidden_size"] // (1 + len(meta.get("tap_layers", []))),
                 meta["vocab_size"]) for meta, _, _ in recordings}
    if len(features) != 1:
        raise ValueError("incompatible target feature dimensions or token ranges")
    hidden, vocab = features.pop()

    _, first_rows, _ = recordings[0]
    if limit_first is not None and not 1 <= limit_first <= len(first_rows):
        raise ValueError("first-recording limit exceeds the input prompt count")
    selections = [rows[:limit_first] if index == 0 else rows
                  for index, (_, rows, _) in enumerate(recordings)]
    ids = [row["id"] for rows in selections for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("recordings contain duplicate prompt IDs")
    if destination.exists():
        raise FileExistsError(destination)

    count = 0
    with tempfile.TemporaryDirectory(prefix=".teacher-", dir=destination.parent) as work:
        combined = Path(work)
        with (combined / "states.f32").open("wb") as binary, \
             (combined / "sequences.jsonl").open("w") as index_file:
            for (_, _, states), rows in zip(recordings, selections, strict=True):
                for row in rows:
                    start, tokens = row["row"], row["tokens"]
                    states[start : start + len(tokens), -hidden:].tofile(binary)
                    index_file.write(json.dumps({**row, "row": count}) + "\n")
                    count += len(tokens)
        (combined / "metadata.json").write_text(json.dumps({
            "version": 1, "hidden_size": hidden, "vocab_size": vocab, "rows": count,
        }) + "\n")
        combined.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--limit-first", type=int)
    args = parser.parse_args()
    combine(args.sources, args.destination, args.limit_first)


if __name__ == "__main__":
    main()
