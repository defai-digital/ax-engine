"""Replay the saved native lanes with the AX Engine for SGLang greedy comparator."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parents[1] / "corpora/serving/qwen38_dflash2_paired.jsonl"


def export_lane(directory, name, inputs):
    rows = json.loads((HERE / f"{name}.json").read_text())
    expected = [(key, visit) for key in inputs for visit in range(1, 4)]
    if [(row["case"], row["visit"]) for row in rows] != expected:
        raise ValueError(f"{name}: unexpected case order or visit count")
    prompts = [inputs[row["case"]] for row in rows]
    outputs = [row["output_token_ids"] for row in rows]
    for row, ids, out in zip(rows, prompts, outputs, strict=True):
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        if row["input_sha256"] != digest or row["input_tokens"] != len(ids) or len(out) != 8:
            raise ValueError(f"{name}: inconsistent prompt or completion length")
    destination = directory / name
    destination.mkdir()
    (destination / "input_ids.json").write_text(json.dumps(prompts))
    (destination / "tokens.json").write_text(json.dumps(outputs))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sglang", type=Path, help="AX Engine for SGLang checkout")
    parser.add_argument("output_dir", type=Path, help="new directory for the two comparisons")
    args = parser.parse_args()
    args.output_dir.mkdir()
    corpus = {
        row["id"]: row["input_tokens"] for row in map(json.loads, CORPUS.read_text().splitlines())
    }
    inputs = {key: corpus[key] for key in ("code-shards", "math-trains", "prose-library")}
    inputs["aligned-code"] = inputs["code-shards"][-64:]
    comparator = args.sglang / "scripts/check_model_regression.py"
    with tempfile.TemporaryDirectory() as tmp:
        lanes = {
            name: export_lane(Path(tmp), name, inputs)
            for name in ("baseline-native", "candidate-native", "candidate-native-one")
        }
        for left, right, report in [
            ("baseline-native", "candidate-native", "builds"),
            ("candidate-native", "candidate-native-one", "geometry"),
        ]:
            output = args.output_dir / f"{report}.json"
            result = subprocess.run(
                [
                    sys.executable,
                    str(comparator),
                    "compare-greedy",
                    "--reference",
                    str(lanes[left]),
                    "--candidate",
                    str(lanes[right]),
                    "--out",
                    str(output),
                ],
                check=False,
            )
            if result.returncode not in (0, 1) or not output.is_file():
                raise SystemExit(f"{report}: comparator failed ({result.returncode})")
            passed = json.loads(output.read_text())["passed"]
            if passed != (result.returncode == 0) or (report == "builds" and not passed):
                raise SystemExit(f"{report}: unexpected comparator result")


if __name__ == "__main__":
    main()
