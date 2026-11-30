#!/usr/bin/env python3
"""Measure an active decode stream while a second request restores a disk prefix.

On a dedicated server with disk prefix caching enabled, run --prime. Restart
the same server with the same cache directory and at least two request slots,
then pass --primed RECEIPT. Both invocations need a distinct --output path.
One trial reports client-observed chunk gaps and restore TTFT. Repeat with a
fresh server for every cold-L1 trial. The OS file cache may still be warm.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time

if __package__:
    from . import bench_ax_serving as bench
    from .build_serving_shared_prefix_corpus import build_prefix_tokens
else:
    import bench_ax_serving as bench
    from build_serving_shared_prefix_corpus import build_prefix_tokens


SCHEMA = "ax.disk_prefix_overlap.v2"


def prompt(name, tokens, budget):
    return bench.PromptItem(name, name, None, tokens, len(tokens), budget, {})


def request(args, item, origin, stream):
    terminal_status = None

    def observe_terminal(*params):
        nonlocal terminal_status
        for name, payload, elapsed in stream(*params):
            if name == "response":
                terminal_status = payload["response"].get("status")
            yield name, payload, elapsed

    row = bench.run_one_request(
        prompt=item,
        model_id=args.model_id,
        base_url=args.base_url,
        input_kind="tokens",
        temperature=0,
        top_k=0,
        top_p=1,
        seed=1234,
        ignore_eos=True,
        scheduled_offset_s=time.perf_counter() - origin,
        benchmark_started=origin,
        timeout=args.timeout,
        record_token_ids=True,
        stream_func=observe_terminal,
    )
    ids = row.get("output_token_ids")
    if (
        not row["ok"]
        or terminal_status != "finished"
        or row["prompt_token_ids"] != item.input_tokens
        or row["output_tokens"] != item.max_output_tokens
        or not isinstance(ids, list)
        or len(ids) != item.max_output_tokens
        or any(type(t) is not int or t < 0 for t in ids)
        or row["output_identity"] != bench.output_identity(ids, [])
        or row["ttft_ms"] is None
    ):
        raise ValueError(f"{item.id}: incomplete or inconsistent stream ({row.get('error')})")
    # The deterministic generator and its digest identify the long input.
    del row["prompt_token_ids"]
    return row


def overlap_metrics(decode, restore):
    route = restore["route_decisions"]
    if (
        route.get("ax_mlx_prefix_cache_restore_source") != 3
        or route.get("ax_mlx_prefix_cache_disk_hits", 0) < 1
        or route.get("ax_mlx_prefix_cache_reused_tokens", 0) != restore["input_tokens"]
        or route.get("ax_mlx_prefix_cache_disk_fallback_recompute", 0) != 0
    ):
        raise ValueError("long request lacks a successful physical L2 restore")
    start = restore["started_at_s"]
    end = start + restore["ttft_ms"] / 1000
    stamp = decode["started_at_s"] + decode["ttft_ms"] / 1000
    first = stamp
    gaps = []
    inside_ms = []
    for gap in decode["stream_step_interval_ms"]:
        following = stamp + gap / 1000
        if stamp < end and start < following:
            gaps.append(gap)
            inside_ms.append((min(end, following) - max(start, stamp)) * 1000)
        stamp = following
    if first > start or stamp <= end or not gaps:
        raise ValueError("active output chunks did not span the restore request's first token")
    return {
        "restore_ttft_ms": restore["ttft_ms"],
        "overlapping_chunk_gaps_ms": gaps,
        "chunk_gap_time_inside_restore_window_ms": inside_ms,
        "overlapping_chunk_gap_p95_ms": bench.percentile(gaps, 0.95),
        "overlapping_chunk_gap_max_ms": max(gaps),
    }


def run(args, stream=bench.http_sse_events):
    tokens = build_prefix_tokens(args.prefix_tokens, start_token=200, token_span=512)
    long = prompt("restore", tokens, 1)
    short = prompt("decode", [42], args.decode_tokens)
    workload = {
        "model_id": args.model_id,
        "sampling": {"temperature": 0, "top_k": 0, "top_p": 1, "seed": 1234},
        "prefix_tokens": len(tokens),
        "input_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
    }
    origin = time.perf_counter()
    result = {"schema_version": SCHEMA, "workload": workload}
    if args.prime:
        row = request(args, long, origin, stream)
        result.update(phase="prime", prime=row)
        route = row["route_decisions"]
        if route.get("ax_mlx_prefix_cache_reused_tokens", 0) > 0:
            result["error"] = "priming request already reused a physical prefix"
        elif not (
            route.get("ax_mlx_prefix_cache_disk_admitted", 0) > 0
            and (
                route.get("ax_mlx_prefix_cache_disk_store_enqueued", 0) > 0
                or route.get("ax_mlx_prefix_cache_disk_store_committed", 0) > 0
            )
        ):
            result["error"] = "no admitted disk write observed during priming"
        return result
    raw = args.primed.read_bytes()
    prior = json.loads(raw)
    if (
        not isinstance(prior, dict)
        or prior.get("schema_version") != SCHEMA
        or prior.get("phase") != "prime"
        or "error" in prior
        or prior.get("workload") != workload
    ):
        raise ValueError("priming receipt belongs to a different workload")
    solo = request(args, short, origin, stream)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None

        def start_restore_on_output(*params):
            nonlocal pending
            for event in stream(*params):
                if pending is None and bench.delta_token_count(event[0], event[1]) > 0:
                    pending = pool.submit(request, args, long, origin, stream)
                yield event

        decode = request(args, short, origin, start_restore_on_output)
        if pending is None:
            raise ValueError("decode never emitted a chunk")
        restore = pending.result()
    result.update(
        phase="probe",
        primed_sha256=hashlib.sha256(raw).hexdigest(),
        solo=solo,
        decode=decode,
        restore=restore,
        solo_chunk_gap_p95_ms=bench.percentile(solo["stream_step_interval_ms"], 0.95),
    )
    if (
        restore["output_token_ids"] != prior["prime"]["output_token_ids"]
        or solo["output_token_ids"] != decode["output_token_ids"]
    ):
        result["error"] = "output token IDs differ from the corresponding control"
    elif not solo["stream_step_interval_ms"]:
        result["error"] = "solo control has no inter-chunk interval"
    else:
        try:
            result.update(overlap_metrics(decode, restore))
        except ValueError as error:
            result["error"] = str(error)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--prime", action="store_true")
    phase.add_argument("--primed", type=Path, help="receipt from the priming server")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:31418")
    parser.add_argument("--prefix-tokens", type=bench.positive_int, default=8192)
    parser.add_argument("--decode-tokens", type=bench.positive_int, default=128)
    parser.add_argument("--timeout", type=bench.optional_positive_float, default=120.0)
    args = parser.parse_args()
    if args.decode_tokens < 2 or not math.isfinite(args.timeout):
        parser.error("at least two decode tokens and a finite timeout are required")
    if args.output.exists():
        parser.error("--output must be a new receipt")
    try:
        result = run(args)
        with args.output.open("x") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")
        if "error" in result:
            parser.exit(1, f"disk prefix overlap probe failed: {result['error']}\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"disk prefix overlap probe failed: {error}\n")


if __name__ == "__main__":
    main()
