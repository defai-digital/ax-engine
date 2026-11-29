#!/usr/bin/env python3
"""Record native MLX serving timings and exact tokens for native decode routes."""

import argparse
import json
import os
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("lane", choices=("direct", "adaptive", "ax-draft", "target-mtp"))
parser.add_argument("--server", type=Path, required=True)
parser.add_argument("--target", type=Path, required=True)
parser.add_argument("--drafter", type=Path)
parser.add_argument("--output-dir", type=Path, required=True)
parser.add_argument("--only", nargs="+", metavar="PROMPT_ID")
parser.add_argument("--prompts", type=Path, help="alternate JSONL with id and input_ids")
parser.add_argument("--output-tokens", type=int, help="output budget for the alternate suite")
parser.add_argument("--respect-eos", action="store_true", help="end a request at a target EOS")
parser.add_argument(
    "--direct-default-memory-prefix-budget", action="store_true",
    help="use the runner's default memory prefix-cache budget for a direct-reference control",
)
parser.add_argument(
    "--ax-draft-pipeline",
    help="set layer scheduling for the AX Draft lane (off, layer, or block:N)",
)
parser.add_argument(
    "--ax-draft-singleton-submit", action="store_true",
    help="apply the layer scheduling policy to AX Draft singleton forwards as well",
)
parser.add_argument(
    "--ax-draft-tail-recheck", action="store_true",
    help="retain the confident first row before rechecking an accepted pair's tail",
)
parser.add_argument(
    "--ax-draft-cpu-proposal", action="store_true",
    help="use the experimental Accelerate scorer for the v3 AX Draft lane",
)
parser.add_argument("--ax-draft-suffix-table", type=Path, help="load frozen AX Draft suffix counts")
parser.add_argument("--ax-draft-resident", type=Path, help="use a resident Qwen draft pack")
parser.add_argument("--ax-draft-resident-width", type=int, choices=range(1, 9))
parser.add_argument("--ax-draft-resident-policy", type=Path)
parser.add_argument("--ax-draft-resident-readout-bits", type=int, choices=(4, 6))
parser.add_argument(
    "--ax-draft-resident-copy", action="store_true", help="verify long copies from request history"
)
parser.add_argument(
    "--ax-draft-resident-prefix-recheck", action="store_true",
    help="retain preceding verified proposals when a later row needs a singleton recheck",
)
parser.add_argument(
    "--ax-draft-exact-copy-verify", action="store_true",
    help="use the Qwen exact arithmetic profile when verifying resident history copies",
)
parser.add_argument(
    "--ax-draft-resident-context-gate", type=Path,
    help="score the resident prefill's final hidden row when the prompt gate selects direct decode",
)
parser.add_argument("--ax-draft-resident-mtp-tail", action="store_true")
parser.add_argument("--ax-draft-resident-adapter", type=Path)
parser.add_argument(
    "--ax-draft-resident-gate", type=Path, help="choose resident or direct decode before prefill",
)
parser.add_argument(
    "--ax-draft-resident-shortlist", type=Path, help="token IDs for guesses after the first",
)
parser.add_argument(
    "--mtp-readout", type=Path, help="compact greedy draft vocabulary for target-mtp"
)
parser.add_argument(
    "--mtp-depth", type=int, choices=range(1, 8), help="recurrent proposal depth for target-mtp"
)
parser.add_argument(
    "--mtp-readout-gate", type=Path, help="use the fitted prompt gate with the compact MTP head"
)
parser.add_argument(
    "--resident-vocabulary", type=Path, help="compact candidate rows for the independent resident draft"
)
parser.add_argument(
    "--ax-draft-context-direct-decode", action="store_true",
    help="use the direct arithmetic scope during decode for newly context-admitted requests",
)
args = parser.parse_args()
if args.ax_draft_context_direct_decode and not args.ax_draft_resident_context_gate:
    parser.error("--ax-draft-context-direct-decode requires the resident context gate")
if args.ax_draft_resident_context_gate and not (
    args.lane == "ax-draft" and args.ax_draft_resident
    and args.ax_draft_resident_gate and args.ax_draft_resident_mtp_tail
):
    parser.error("--ax-draft-resident-context-gate requires the AX Draft resident, prompt gate and MTP tail")
if args.ax_draft_exact_copy_verify and not args.ax_draft_resident_copy:
    parser.error("--ax-draft-exact-copy-verify requires --ax-draft-resident-copy")
if args.resident_vocabulary and not (
    args.ax_draft_resident_adapter and args.ax_draft_resident_mtp_tail
):
    parser.error("--resident-vocabulary requires a resident adapter and MTP tail")
if args.mtp_readout_gate and not args.mtp_readout:
    parser.error("--mtp-readout-gate requires --mtp-readout")
if args.lane != "target-mtp" and (args.mtp_readout or args.mtp_depth):
    parser.error("--mtp-readout and --mtp-depth require target-mtp")
lane = args.lane
if args.direct_default_memory_prefix_budget and lane != "direct":
    parser.error("--direct-default-memory-prefix-budget requires the direct lane")
if args.ax_draft_singleton_submit and lane != "ax-draft":
    parser.error("--ax-draft-singleton-submit requires the ax-draft lane")
if args.ax_draft_tail_recheck and lane != "ax-draft":
    parser.error("--ax-draft-tail-recheck requires the ax-draft lane")
if args.ax_draft_cpu_proposal and lane != "ax-draft":
    parser.error("--ax-draft-cpu-proposal requires the ax-draft lane")
if args.ax_draft_suffix_table is not None and lane != "ax-draft":
    parser.error("--ax-draft-suffix-table requires the ax-draft lane")
if args.ax_draft_resident and (lane != "ax-draft" or args.ax_draft_suffix_table):
    parser.error("--ax-draft-resident requires the ax-draft lane without a suffix table")
if not args.ax_draft_resident and (
    args.ax_draft_resident_width
    or args.ax_draft_resident_policy
    or args.ax_draft_resident_shortlist
    or args.ax_draft_resident_readout_bits
    or args.ax_draft_resident_mtp_tail
    or args.ax_draft_resident_adapter
    or args.ax_draft_resident_gate
    or args.ax_draft_resident_copy
    or args.ax_draft_resident_prefix_recheck
):
    parser.error("resident options require --ax-draft-resident")
if args.ax_draft_resident_readout_bits and args.ax_draft_resident_shortlist:
    parser.error("resident shortlist and readout requantization are mutually exclusive")
if args.ax_draft_resident_policy and (args.ax_draft_resident_width or 3) > 4:
    parser.error("resident policies support at most four proposals")
if args.ax_draft_resident_mtp_tail and (
    (args.ax_draft_resident_width or 3) != 3
    or args.ax_draft_resident_policy
    or args.ax_draft_resident_shortlist
):
    parser.error("resident MTP tail requires fixed width three without the tail-only shortlist")
if args.ax_draft_resident_adapter and (
    (args.ax_draft_resident_width or 3) != 3
    or args.ax_draft_resident_policy
    or args.ax_draft_resident_readout_bits != 6
):
    parser.error("resident adapter requires fixed width three and affine 6-bit readout")
if args.ax_draft_pipeline is not None:
    if lane != "ax-draft":
        parser.error("--ax-draft-pipeline requires the ax-draft lane")
    if not re.fullmatch(r"off|layer|block:[1-9][0-9]*", args.ax_draft_pipeline):
        parser.error("--ax-draft-pipeline must be off, layer, or block:N with N >= 1")
if lane in ("adaptive", "ax-draft") and args.drafter is None:
    parser.error("--drafter is required for speculative lanes")
if (args.prompts is None) != (args.output_tokens is None):
    parser.error("--prompts and --output-tokens must be supplied together")
if args.output_tokens is not None and args.output_tokens < 3:
    parser.error("--output-tokens must be at least 3")
folder = args.output_dir
fixtures = Path(__file__).resolve().parent


def read(path, budget):
    return [(row, budget) for row in map(json.loads, (fixtures / path).read_text().splitlines())]


prompts = (
    read(args.prompts.resolve(), args.output_tokens)
    if args.prompts is not None
    else read("mlx-long-code-prompts.jsonl", 256)
    + read("selective-projection-fresh-prompts.jsonl", 256)
    + read("mlx-chat-prompts.jsonl", 128)
)
ids = [row["id"] for row, _ in prompts]
if not ids or len(set(ids)) != len(ids):
    parser.error("expected nonempty prompts with unique IDs")
if args.only:
    selected = set(args.only)
    prompts = [(row, budget) for row, budget in prompts if row["id"] in selected]
    if len(prompts) != len(selected):
        parser.error("unknown prompt ID in --only")
folder.mkdir(parents=True, exist_ok=True)
env = {key: value for key, value in os.environ.items() if not key.startswith("AX_")}
env.update(
    RUST_LOG="info",
    AX_ENGINE_PREFIX_REUSE_DISABLED="1",
    AX_MLX_PREFIX_CACHE_DISK_DISABLED="1",
    AX_MLX_PREFIX_CACHE_MAX_BYTES="0",
)
if args.direct_default_memory_prefix_budget:
    del env["AX_MLX_PREFIX_CACHE_MAX_BYTES"]
if lane == "ax-draft":
    if args.resident_vocabulary:
        env["AX_DRAFT_EXPERIMENT_RESIDENT_VOCABULARY"] = str(args.resident_vocabulary.resolve())
    env.update(
        AX_MLX_DFLASH2="0",
        AX_MLX_INVARIANT_MXFP4_QMV_FAST="1",
        AX_MLX_EXPERIMENTAL_AX_DRAFT_DIR=str(args.drafter.resolve()),
    )
    if args.ax_draft_pipeline is not None:
        env["AX_MLX_PIPELINE_GRANULARITY"] = args.ax_draft_pipeline
    if args.ax_draft_singleton_submit:
        env["AX_DRAFT_EXPERIMENT_SINGLETON_SUBMIT"] = "1"
    if args.ax_draft_tail_recheck:
        env["AX_DRAFT_EXPERIMENT_PAIR_TAIL_RECHECK"] = "1"
    if args.ax_draft_cpu_proposal:
        env["AX_DRAFT_EXPERIMENT_CPU_PROPOSAL"] = "1"
        env["VECLIB_MAXIMUM_THREADS"] = "1"
    if args.ax_draft_suffix_table is not None:
        env["AX_DRAFT_EXPERIMENT_SUFFIX_TABLE"] = str(args.ax_draft_suffix_table.resolve())
        env["AX_MLX_MTP_VERIFY_QMM_MXFP4"] = "1"
    if args.ax_draft_resident:
        env["AX_DRAFT_EXPERIMENT_RESIDENT_DIR"] = str(args.ax_draft_resident.resolve())
        env["AX_MLX_MTP_VERIFY_QMM_MXFP4"] = "1"
        if args.ax_draft_resident_width:
            env["AX_DRAFT_EXPERIMENT_RESIDENT_WIDTH"] = str(args.ax_draft_resident_width)
        if args.ax_draft_resident_policy:
            policy_path = args.ax_draft_resident_policy.resolve()
            env["AX_DRAFT_EXPERIMENT_RESIDENT_POLICY"] = str(policy_path)
        if args.ax_draft_resident_shortlist:
            shortlist_path = args.ax_draft_resident_shortlist.resolve()
            env["AX_DRAFT_EXPERIMENT_RESIDENT_SHORTLIST"] = str(shortlist_path)
        if args.ax_draft_resident_readout_bits:
            bits = args.ax_draft_resident_readout_bits
            env["AX_DRAFT_EXPERIMENT_RESIDENT_READOUT_BITS"] = str(bits)
        if args.ax_draft_resident_mtp_tail:
            env["AX_DRAFT_EXPERIMENT_RESIDENT_MTP_TAIL"] = "1"
        if args.ax_draft_resident_prefix_recheck:
            env["AX_DRAFT_EXPERIMENT_RESIDENT_PREFIX_RECHECK"] = "1"
        if args.ax_draft_exact_copy_verify:
            env["AX_DRAFT_EXPERIMENT_EXACT_COPY_VERIFY"] = "1"
        if args.ax_draft_resident_copy:
            env["AX_DRAFT_EXPERIMENT_RESIDENT_COPY"] = "1"
        if args.ax_draft_context_direct_decode:
            env["AX_DRAFT_EXPERIMENT_CONTEXT_DIRECT_DECODE"] = "1"
        if args.ax_draft_resident_context_gate:
            context_gate_path = args.ax_draft_resident_context_gate.resolve()
            env["AX_DRAFT_EXPERIMENT_RESIDENT_CONTEXT_GATE"] = str(context_gate_path)
        if args.ax_draft_resident_gate:
            env["AX_DRAFT_EXPERIMENT_RESIDENT_GATE"] = str(args.ax_draft_resident_gate.resolve())
        if args.ax_draft_resident_adapter:
            adapter_path = args.ax_draft_resident_adapter.resolve()
            env["AX_DRAFT_EXPERIMENT_RESIDENT_ADAPTER"] = str(adapter_path)
elif lane == "target-mtp":
    env.update(AX_MLX_DFLASH2="0", AX_MLX_INVARIANT_MXFP4_QMV_FAST="1")
    if args.mtp_readout:
        env["AX_MLX_EXPERIMENT_MTP_READOUT"] = str(args.mtp_readout.resolve())
    if args.mtp_readout_gate:
        env["AX_MLX_EXPERIMENT_MTP_READOUT_GATE"] = str(args.mtp_readout_gate.resolve())
    if args.mtp_depth:
        env["AX_MLX_QWEN_LINEAR_THROUGHPUT_MTP_DEPTH"] = str(args.mtp_depth)
elif lane == "direct":
    env.update(
        AX_NO_SPEC="1",
        AX_MLX_DFLASH2="0",
        AX_MLX_QWEN_LINEAR_MTP_EXACT="1",
        AX_MLX_INVARIANT_MXFP4_QMV_FAST="1",
    )
else:
    env.update(
        AX_MLX_DFLASH2="1",
        AX_MLX_DFLASH2_DIR=str(args.drafter.resolve()),
        AX_MLX_DFLASH2_HANDOFF="0",
    )
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
url = f"http://127.0.0.1:{port}"
server = [
    str(args.server.resolve()),
    "--mlx",
    "--model-id", "qwen3.8-27b:axq",
    "--mlx-model-artifacts-dir", str(args.target.resolve()),
    "--host", "127.0.0.1",
    "--api-key", "",
    "--port", str(port),
    "--max-concurrent-requests", "1",
    "--mlx-mtp-policy", {"target-mtp": "required", "adaptive": "auto"}.get(lane, "disabled"),
]
if lane == "target-mtp" or args.ax_draft_resident_gate:
    server.append("--disable-ngram-acceleration")


def run(prompt, budget):
    body = json.dumps({
        "model": "qwen3.8-27b:axq",
        "input_tokens": prompt["input_ids"],
        "max_output_tokens": budget,
        "sampling": {"temperature": 0, "ignore_eos": not args.respect_eos},
    }).encode()
    req = urllib.request.Request(
        url + "/v1/generate/stream", data=body, headers={"Content-Type": "application/json"}
    )
    route_log = folder / f"{lane}.log"
    gated = args.ax_draft_resident_gate or args.mtp_readout_gate
    log_offset = route_log.stat().st_size if gated else None
    start = time.monotonic()
    first = last = result = None
    seen = []
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            event = None
            for line in response:
                if line.startswith(b"event:"):
                    event = line[6:].strip()
                    continue
                if not line.startswith(b"data:"):
                    continue
                now = time.monotonic()
                payload = json.loads(line[5:].strip())
                if event == b"error":
                    raise RuntimeError(payload)
                if event == b"step" and (delta := payload.get("delta_tokens")):
                    seen.extend(delta)
                    first = now if first is None else first
                    last = now
                if event == b"response":
                    result = payload["response"]
                    break
    except urllib.error.HTTPError as err:
        raise RuntimeError(err.read().decode()) from err
    if result is None or result["prompt_tokens"] != prompt["input_ids"]:
        raise RuntimeError(f"missing or different prompt tokens for {prompt['id']}")
    if result["finish_reason"] == "max_output_tokens":
        expected_length = len(seen) == budget
    else:
        expected_length = (
            args.respect_eos and result["finish_reason"] == "stop" and 1 <= len(seen) <= budget
        )
    if result["output_tokens"] != seen or not expected_length:
        raise RuntimeError(
            f"unexpected output for {prompt['id']}: finish={result['finish_reason']}, "
            f"streamed={len(seen)}, returned={len(result['output_tokens'])}, budget={budget}"
        )
    performance = result["performance"]
    if (
        first is None
        or (len(seen) > 1 and first >= last)
        or performance["generation_token_count"] != len(seen) - 1
    ):
        raise RuntimeError(f"incomplete decode timing for {prompt['id']}")
    route = {}
    expected_active = lane != "direct"
    if log_offset is not None:
        with route_log.open("rb") as stream:
            stream.seek(log_offset)
            messages = stream.read()
        decisions = re.findall(rb"AX Draft prefill route resident=(true|false) score=(\S+)", messages)
        if len(decisions) != 1:
            raise RuntimeError(f"expected one prefill route for {prompt['id']}")
        decision, score = decisions[0]
        expected_active = decision == b"true"
        route_name = "compact_mtp" if args.mtp_readout_gate else "resident"
        route = {f"{route_name}_selected": expected_active, f"{route_name}_score": float(score)}
        if args.ax_draft_context_direct_decode:
            admission = re.findall(rb"AX Draft prefill route [^\n]*context_admitted=(true|false)", messages)
            scopes = re.findall(rb"AX Draft request decode profile direct_scope=(true|false)", messages)
            if len(admission) != 1 or scopes != (admission if expected_active else []):
                raise RuntimeError(f"unexpected context decode scope for {prompt['id']}")
            route["context_admitted"] = admission[0] == b"true"
            route["context_direct_decode"] = scopes == [b"true"]
    if args.ax_draft_resident_copy:
        decisions = result["route"].get("crossover_decisions", {})
        route["history_copy_proposed_tokens"] = decisions.get("ax_mtp_draft_source_ngram_tokens", 0)
        route["history_copy_accepted_tokens"] = decisions.get(
            "ax_mtp_accepted_source_ngram_tokens", 0
        )
    if bool(performance["mtp"]["active"]) != expected_active:
        raise RuntimeError(f"unexpected speculation route for {prompt['id']}")
    return {
        "id": prompt["id"],
        **route,
        "request_id": result["request_id"],
        "tokens": seen,
        "finish_reason": result["finish_reason"],
        "decode_seconds": last - first,
        "ttft_seconds": first - start,
        "performance": performance,
        "step_count": result["step_count"],
    }


with (folder / f"{lane}.jsonl").open("x") as results, (folder / f"{lane}.log").open("w") as log:
    process = subprocess.Popen(server, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            if process.poll() is not None:
                raise RuntimeError(f"server exited {process.returncode}")
            try:
                with urllib.request.urlopen(url + "/health", timeout=1) as response:
                    if json.load(response).get("status") == "ok":
                        break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError("server did not become ready")
        run(prompts[0][0], 32)
        for prompt, budget in prompts:
            row = run(prompt, budget)
            results.write(json.dumps(row, separators=(",", ":")) + "\n")
            results.flush()
            elapsed = row["decode_seconds"]
            speed = round((len(row["tokens"]) - 1) / elapsed, 2) if elapsed else "one streamed token"
            print(lane, row["id"], speed, flush=True)
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
