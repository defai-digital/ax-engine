"""Profile exact repeated Flash Next prompts in one resident single-slot server."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import bench_ax_serving as bench
from tokenizers import Tokenizer


def run(args):
    tokenizer = Tokenizer.from_file(str(args.pack / "tokenizer.json"))
    corpus = {row["id"]: row for row in map(json.loads, args.corpus.read_text().splitlines())}

    def prompt_ids(key):
        row = corpus[key]
        ids = tokenizer.encode(row["input_text"], add_special_tokens=False).ids
        if ids != row["input_tokens"]:
            raise ValueError(f"{key}: pinned tokenizer differs from corpus")
        return ids

    cases = {key: prompt_ids(key) for key in ("code-shards", "math-trains", "prose-library")}
    cases["aligned-code"] = cases["code-shards"][-64:]
    run_request = request if args.mode == "native" else text_request
    warmup_ids = prompt_ids("short-answer")
    run_request(args, "warmup", warmup_ids, 0)
    rows = []
    for key, ids in cases.items():
        for visit in range(3):
            row = run_request(args, key, ids, visit)
            identity = "output_token_ids" if args.mode == "native" else "text_sha256"
            if visit and row[identity] != rows[-1][identity]:
                raise ValueError(f"{key}: greedy output changed across repeat")
            rows.append(row)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


def request(args, key, ids, visit):
    item = bench.PromptItem(key, "", None, ids, len(ids), 8, {})
    terminal = None

    def observe(*params):
        nonlocal terminal
        for name, event, elapsed in bench.http_sse_events(*params):
            if name == "response":
                terminal = event["response"]["status"]
            yield name, event, elapsed

    origin = time.perf_counter()
    row = bench.run_one_request(
        prompt=item,
        model_id="flash-profile",
        base_url=args.base_url,
        input_kind="tokens",
        temperature=0,
        top_k=0,
        top_p=1,
        seed=1234,
        ignore_eos=True,
        scheduled_offset_s=0,
        benchmark_started=origin,
        timeout=180,
        record_token_ids=True,
        stream_func=observe,
    )
    out = row.get("output_token_ids")
    if (
        not row["ok"]
        or terminal != "finished"
        or row.get("prompt_token_ids") != ids
        or not isinstance(out, list)
        or len(out) != 8
        or row["ttft_ms"] is None
        or row["output_identity"] != bench.output_identity(out, [])
    ):
        raise ValueError(f"{key}: incomplete or inconsistent native stream")
    keep = ("ax_mlx_prefix_cache_", "ax_mlx_prefill_", "ax_scheduler_scheduled_prefill_tokens")
    return {
        "case": key,
        "visit": visit + 1,
        "input_tokens": len(ids),
        "input_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "output_token_ids": out,
        "first_token_ms": row["ttft_ms"],
        "route": {k: v for k, v in row["route_decisions"].items() if k.startswith(keep)},
    }


def text_request(args, key, ids, visit):
    payload = {
        "model": "flash-profile",
        "prompt": ids,
        "max_tokens": 8,
        "temperature": 0,
        "top_k": 0,
        "top_p": 1,
        "seed": 1234,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    fragments = []
    first = None
    usage = None
    reason = None
    done = False
    for name, event, elapsed in bench.http_sse_events(
        args.base_url + "/v1/completions", payload, 180, time.perf_counter()
    ):
        if "error" in event or (name == "__http_status__" and event["status"] != 200):
            raise ValueError(f"{key}: HTTP stream failed")
        done |= event.get("done") is True
        if event.get("usage") is not None:
            usage = event["usage"]
        for choice in event.get("choices", []):
            text = choice.get("text", "")
            if text:
                if first is None:
                    first = elapsed * 1000
                fragments.append(text)
            reason = choice.get("finish_reason") or reason
    if (
        not done
        or first is None
        or reason != "length"
        or not usage
        or usage.get("prompt_tokens") != len(ids)
        or usage.get("completion_tokens") != 8
    ):
        raise ValueError(f"{key}: incomplete completion stream ({reason}, {usage})")
    return {
        "case": key,
        "visit": visit + 1,
        "input_tokens": len(ids),
        "input_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "first_text_ms": first,
        "usage": usage,
        "text_sha256": hashlib.sha256("".join(fragments).encode()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("native", "text"), default="native")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    run(args)
