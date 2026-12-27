#!/usr/bin/env python3
"""Compare direct, AX Tendem and public DFlash2 greedy tokens on the pinned 27B pack."""

import argparse
import hashlib
import json
import os
import socket
import statistics
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from .ab_mtp_embed_perf import http_json, start_server, stop_server
    from .bench_mtp_differential import first_diff_index
else:
    from ab_mtp_embed_perf import http_json, start_server, stop_server
    from bench_mtp_differential import first_diff_index

MANIFEST = "ee704531cca3bbe083f8acb3e65d34c972d24b95b076aa51b77f21b01cd62bb1"
PINS = {
    "tendem": "AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2@b5e582a9f6ed344f71398deb2aa2a9bd6bc709e4",
    "public": "z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
}
LENGTHS = (16, 32, 127, 128, 129, 256, 512)
ORDER = ("direct", "tendem", "public", "tendem", "direct")
NUMERICS = ("MLX_GATED_DELTA_CHUNK", "AX_MLX_NAX_VERIFY_NATIVE_SDPA", "MLX_ENABLE_TF32")


def validate(reply, prompt, count, drafting):
    tokens = reply.get("output_tokens")
    if (
        reply.get("status") != "finished"
        or reply.get("prompt_tokens") != prompt
        or not isinstance(tokens, list)
        or len(tokens) != count
        or any(type(t) is not int or t < 0 for t in tokens)
    ):
        raise ValueError("Incomplete or invalid greedy token response")
    stats = (reply.get("route") or {}).get("crossover_decisions", {})
    proposed = stats.get("ax_mtp_draft_source_dflash2_tokens", 0)
    accepted = stats.get("ax_mtp_accepted_source_dflash2_tokens", 0)
    total = stats.get("ax_mtp_draft_tokens", 0)
    if not 0 <= accepted <= proposed == total or (proposed > 0) != drafting:
        raise ValueError("Unexpected draft source or silent fallback")
    return tokens


def generate(base, length, count, drafting):
    prompt = [1 + (i * 53 + length * 13) % 20000 for i in range(length)]
    body = {
        "model": "q27",
        "input_tokens": prompt,
        "max_output_tokens": count,
        "sampling": {
            "temperature": 0,
            "seed": 0,
            "top_k": 0,
            "top_p": 1,
            "repetition_penalty": 1,
            "ignore_eos": True,
        },
    }
    start = time.monotonic()
    reply = http_json("POST", base + "/v1/generate", body)
    elapsed = 1000 * (time.monotonic() - start)
    return validate(reply, prompt, count, drafting), round(elapsed, 2)


def measure(args, arm):
    drafting = arm != "direct"
    flags = [
        "--max-concurrent-requests",
        "1",
        "--stream-experts",
        "off",
        "--mlx-mtp-policy",
        "required" if drafting else "disabled",
    ]
    if not drafting:
        flags.append("--disable-ngram-acceleration")
    env = {
        "HF_HUB_OFFLINE": "1",
        "RUST_LOG": "info",
        "NO_PROXY": "localhost",
        "AX_MLX_PREFIX_CACHE_MAX_BYTES": "0",
        "AX_MLX_PREFIX_CACHE_MAX_ENTRIES": "0",
        "AX_MLX_PREFIX_CACHE_DISK_DISABLED": "1",
        "AX_ENGINE_PREFIX_REUSE_DISABLED": "1",
        "AX_MLX_DFLASH2": str(int(drafting)),
        "AX_MLX_DFLASH2_BF16": "0",
        "AX_MLX_DFLASH2_HANDOFF": "0",
        "AX_MLX_DFLASH2_WINDOW": "8",
        "AX_MLX_DFLASH2_DIR": str(getattr(args, arm)) if drafting else "",
    }
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    base = f"http://localhost:{port}"
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.log"
        proc = start_server(
            server_bin=args.server,
            model_dir=args.target,
            model_id="q27",
            port=port,
            env_extra=env,
            log_path=log,
            extra_args=flags,
        )
        try:
            for _ in range(360):
                if proc.poll() is not None:
                    raise RuntimeError(f"{arm} startup failed")
                try:
                    http_json("GET", base + "/v1/models", timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError(arm)
            if drafting and not any(
                "DFlash2 drafter loaded" in line and PINS[arm] in line and "Mxfp4" in line
                for line in log.read_text(errors="replace").splitlines()
            ):
                raise ValueError(f"Unverified {arm} checkpoint or precision")
            generate(base, 23, 16, drafting)
            return {n: generate(base, n, 128, drafting) for n in LENGTHS}
        finally:
            stop_server(proc)


def compare(runs):
    if len(runs) != len(ORDER) or any(tuple(run) != LENGTHS for run in runs):
        raise ValueError("Missing or reordered measurements")
    results = []
    for arm, run in zip(ORDER, runs, strict=True):
        differences = []
        for length, (tokens, _) in run.items():
            index = first_diff_index(runs[0][length][0], tokens)
            if index is not None:
                differences.append({"input_len": length, "first_difference_zero_based": index})
        results.append(
            {
                "arm": arm,
                "differences_vs_direct": differences,
                "median_request_ms": round(statistics.median(ms for _, ms in run.values()), 2),
            }
        )
    return {"exact": all(not r["differences_vs_direct"] for r in results), "runs": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("server", "target", *PINS):
        parser.add_argument("--" + option, required=True, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    manifest = args.target / "axquant_manifest.json"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != MANIFEST:
        parser.error("Expected the pinned 27B AXQ MXFP4 target manifest")
    for key in NUMERICS:
        if key in os.environ and not os.environ[key].isdecimal():
            parser.error(f"Expected a numeric {key} override")
    runs = []
    for arm in ORDER:
        print(f"Checking {arm}", file=sys.stderr, flush=True)
        runs.append(measure(args, arm))
    report = compare(runs)
    report["snapshots"] = PINS
    report["overrides"] = {key: int(os.environ[key]) for key in NUMERICS if key in os.environ}
    print(json.dumps(report, indent=2))
    return 0 if report["exact"] else 1


if __name__ == "__main__":
    sys.exit(main())
