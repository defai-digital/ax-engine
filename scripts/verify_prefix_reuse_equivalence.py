#!/usr/bin/env python3
"""Token-exact equivalence harness for the prefix-reuse warm path.

This is the correctness gate that any `prefix_cache_supported()` loosening
must pass before merge. Silent token drift between cold and warm_repeat
output is the worst possible failure mode for prefix-cache work, so the
harness is fail-closed and runs across a multi-prompt corpus.

For each prompt in the corpus, the harness:

  1. Opens a fresh Session.
  2. Cold call:   generate(prompt, seed=S, max=N, temperature=0)
  3. Warm repeat: generate(prompt, seed=S, max=N, temperature=0)
  4. Compares output tokens byte-for-byte. PASS requires exact match.

The same seed and temperature=0 is mandatory — any deviation invalidates
the comparison. The harness records the per-prompt result, an aggregate
verdict, selected environment flags that can alter optimization behavior,
and route telemetry (`ax_mlx_prefix_cache_hits`,
`ax_mlx_prefix_cache_warmup_tokens`, `retained_cache_hits`,
`prefix_reused_blocks`) for both calls so that a passing run on a
loosened gate also proves the prefix cache actually fired.

Exit codes (matching ax-engine-bench convention):

  0  all prompts produce token-exact match
  3  any prompt diverges (correctness failure)

Usage:

    python scripts/verify_prefix_reuse_equivalence.py \\
        --model-id qwen3-5-9b \\
        --mlx-artifacts-dir .internal/models/Qwen3.5-9B-MLX-4bit \\
        --output benchmarks/results/profiling/prefix-reuse-equivalence/

Artifact schema: ax.prefix_reuse_equivalence.v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "ax.prefix_reuse_equivalence.v1"

PROVENANCE_ENV_FLAGS = [
    # Retained for older checked-in artifacts; runtime now uses
    # AX_DISABLE_MLA_PREFIX_RESTORE as the fail-closed switch.
    "AX_ALLOW_MLA_PREFIX_RESTORE",
    "AX_DISABLE_MLA_PREFIX_RESTORE",
    "AX_MLX_MLA_PREFILL_CHUNK",
    "AX_NO_SPEC",
]

BOOLEAN_PROVENANCE_ENV_FLAGS = {
    "AX_ALLOW_MLA_PREFIX_RESTORE",
    "AX_DISABLE_MLA_PREFIX_RESTORE",
    "AX_NO_SPEC",
}

# Default corpus — 5 prompts of varied lengths, picked so a per-prompt
# regression bisects clearly when one diverges. Token counts are
# tokenizer-dependent; the harness re-tokenizes per model.
DEFAULT_CORPUS = [
    {
        "id": "p1_short_factoid",
        "text": "What is the capital of France? Answer in one short sentence.",
    },
    {
        "id": "p2_medium_explain",
        "text": (
            "Explain the difference between supervised and unsupervised learning, "
            "and give one concrete example for each. Keep the answer under 200 "
            "words and avoid bullet points."
        ),
    },
    {
        "id": "p3_long_story",
        "text": (
            "Write the opening paragraph of a noir detective story set in 1947 "
            "Shanghai. The narrator should be the detective. Mention rain, a "
            "cigarette, and a missing brass key. Keep it to about 120 words."
        ),
    },
    {
        "id": "p4_code_request",
        "text": (
            "Write a Python function `fibonacci(n)` that returns the nth "
            "Fibonacci number using memoization. Include a brief docstring "
            "and one example call."
        ),
    },
    {
        "id": "p5_repetition_safe",
        "text": (
            "List five fruits and for each give one short adjective describing "
            "its colour. Format: `<fruit>: <adjective>`."
        ),
    },
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model-id", required=True)
    p.add_argument("--mlx-artifacts-dir", required=True, type=Path)
    p.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/profiling/prefix-reuse-equivalence"),
        help="Output JSON path or directory.",
    )
    p.add_argument("--max-output-tokens", type=int, default=32)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="Optional JSON list of {id, text}. Defaults to the built-in 5-prompt corpus.",
    )
    p.add_argument(
        "--mode",
        choices=["warm_repeat", "warm_extend"],
        default="warm_repeat",
        help=(
            "warm_repeat: same prompt issued twice in a single Session — verifies "
            "full-prefix snapshot/restore. warm_extend: prompt P warms cache, then "
            "P+suffix is issued; compared against a cold-baseline run of P+suffix "
            "in a separate Session. Verifies partial-prefix restore + extension "
            "prefill correctness."
        ),
    )
    p.add_argument(
        "--extend-suffix",
        type=str,
        default=(
            " Now continue with a second paragraph that introduces a new character "
            "and a small twist. Keep the same tone."
        ),
        help="Suffix appended to each corpus prompt for warm_extend mode.",
    )
    p.add_argument(
        "--pad-to-block-size",
        type=int,
        default=None,
        help=(
            "If set, right-pads each tokenized prompt up to the next multiple of "
            "this block size by repeating tokens from the prompt's tail. Use this "
            "to exercise the architecture-restricted snapshot path (linear / "
            "sliding-window / MLA all require exactly block-aligned prompts to "
            "hit the physical prefix cache). 16 is the typical block_size_tokens."
        ),
    )
    p.add_argument("--record-warm", action="store_true", help=(
        "Fingerprint the local pack and save warm token IDs for a later --warm-reference run."
    ))
    p.add_argument("--warm-reference", type=Path, help=(
        "Compare this run against a known-good artifact captured with --record-warm. "
        "Both runs must restore the same physical prefix and emit identical warm token IDs."
    ))
    return p.parse_args()


def pad_tokens_to_block_size(
    tokens: list[int], block_size: int | None
) -> list[int]:
    """Right-pad `tokens` to a multiple of `block_size` by repeating the tail."""
    if block_size is None or block_size <= 0:
        return list(tokens)
    if not tokens:
        return []
    remainder = len(tokens) % block_size
    if remainder == 0:
        return list(tokens)
    need = block_size - remainder
    padding = (tokens * ((need // len(tokens)) + 1))[:need]
    return list(tokens) + padding


def build_warm_extend_token_pair(
    tokenizer,
    base_text: str,
    extend_suffix: str,
    pad_to_block_size: int | None,
) -> tuple[list[int], list[int]]:
    """Build (base, extended) token lists with base as an exact prefix.

    Independently padding `encode(base)` and `encode(base+suffix)` breaks
    prefix equality (padding + possible BPE merge across the join). The
    warm_extend physical-hit path requires the stored base snapshot to be a
    block-aligned exact prefix of the extended request.
    """
    base_tokens = pad_tokens_to_block_size(
        tokenizer.encode(base_text).ids, pad_to_block_size
    )
    suffix_tokens = tokenizer.encode(extend_suffix).ids
    extended_tokens = pad_tokens_to_block_size(
        base_tokens + suffix_tokens, pad_to_block_size
    )
    return base_tokens, extended_tokens


def load_corpus(args: argparse.Namespace) -> list[dict]:
    if args.corpus is None:
        return DEFAULT_CORPUS
    text = args.corpus.read_text()
    items = json.loads(text)
    if not isinstance(items, list):
        raise SystemExit("--corpus must point to a JSON list of {id, text}")
    for item in items:
        if not isinstance(item, dict) or "id" not in item or "text" not in item:
            raise SystemExit("each --corpus item must be {id: str, text: str}")
    if not items:
        # An empty corpus makes `all_pass = total_pass == len(corpus)`
        # vacuously true; refuse it so a truncated/typo'd corpus cannot PASS.
        raise SystemExit("--corpus must contain at least one item")
    return items


PREFIX_TELEMETRY_KEYS = [
    "retained_cache_hits",
    "prefix_reused_blocks",
    "prefix_reused_tokens",
    "ax_mlx_prefix_cache_hits",
    "ax_mlx_prefix_cache_restore_source",
    "ax_mlx_prefix_cache_misses",
    "ax_mlx_prefix_cache_blocked",
    "ax_mlx_prefix_cache_blocked_unsupported_layout",
    "ax_mlx_prefix_cache_blocked_policy_disabled",
    "ax_mlx_prefix_cache_warmup_tokens",
    "ax_mlx_prefix_cache_reused_tokens",
    "ax_mlx_prefix_cache_stores",
    "ax_mlx_prefix_cache_entries",
]


def parse_truthy_env(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes"}


def collect_environment_flags() -> dict[str, dict[str, object]]:
    return {
        name: {
            "set": name in os.environ,
            "value": os.environ.get(name),
            "truthy": (
                parse_truthy_env(os.environ.get(name))
                if name in BOOLEAN_PROVENANCE_ENV_FLAGS
                else None
            ),
        }
        for name in PROVENANCE_ENV_FLAGS
    }


def run_generate(session, tokens: list[int], max_output_tokens: int, seed: int) -> dict:
    output_tokens: list[int] = []
    crossover_decisions: dict[str, int] = {}
    terminal = None
    for event in session.stream_generate(
        input_tokens=tokens,
        max_output_tokens=max_output_tokens,
        temperature=0.0,
        seed=seed,
        deterministic=True,
    ):
        if event.delta_tokens:
            output_tokens.extend(event.delta_tokens)
        if event.event == "response" and event.response is not None:
            terminal = event.response
            if event.response.route and event.response.route.crossover_decisions:
                crossover_decisions = dict(event.response.route.crossover_decisions)
    if (terminal is None or terminal.status != "finished" or not output_tokens
            or terminal.output_tokens != output_tokens or terminal.prompt_tokens != tokens):
        raise SystemExit("generation did not finish with matching prompt and streamed token IDs")
    return {
        "output_tokens": output_tokens,
        "telemetry": {k: crossover_decisions.get(k, 0) for k in PREFIX_TELEMETRY_KEYS},
    }


def compare_token_lists(cold: list[int], warm: list[int]) -> dict:
    if cold == warm:
        return {
            "tokens_match": True,
            "shared_prefix_len": len(cold),
            "first_divergence_index": None,
        }
    n = min(len(cold), len(warm))
    first_div = next((i for i in range(n) if cold[i] != warm[i]), n)
    return {
        "tokens_match": False,
        "shared_prefix_len": first_div,
        "first_divergence_index": first_div,
    }


def pack_fingerprint(directory):
    # The native manifest can reference a shard in a subdirectory. Bind those
    # weights as well as optional top-level MTP weights and execution configs.
    manifest = directory / "model-manifest.json"
    paths = set(directory.glob("*.safetensors"))
    if manifest.is_file():
        tensors = json.loads(manifest.read_bytes())["tensors"]
        paths.update(directory / tensor["file"] for tensor in tensors)
        paths.add(manifest)
    if not paths or paths == {manifest}:
        raise ValueError("warm comparison requires local weights")
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "mtplx_runtime.json",
    ):
        if (directory / name).is_file():
            paths.add(directory / name)
    entries = []
    for path in sorted(paths):
        with path.open("rb") as stream:
            entries.append(
                (
                    str(path.relative_to(directory)),
                    hashlib.file_digest(stream, "sha256").hexdigest(),
                )
            )
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def require_cold(telemetry):
    if (
        telemetry["ax_mlx_prefix_cache_restore_source"] in (2, 3)
        or telemetry["ax_mlx_prefix_cache_hits"] > 0
        or telemetry["ax_mlx_prefix_cache_reused_tokens"] > 0
    ):
        raise ValueError("cold control reused a physical prefix")


def warm_record(base, requested, cold, warm):
    """Bind the checkpoint boundary and the exact tokenized continuation."""
    require_cold(cold["telemetry"])
    encoded = json.dumps([base, requested], separators=(",", ":")).encode()
    telemetry = warm["telemetry"]
    if telemetry["ax_mlx_prefix_cache_restore_source"] not in (2, 3) or not 0 < telemetry[
        "ax_mlx_prefix_cache_reused_tokens"
    ] <= len(requested):
        raise ValueError(
            f"warm request of {len(requested)} tokens did not restore a physical prefix"
        )
    return {
        "input_sha256": hashlib.sha256(encoded).hexdigest(),
        "restore_source": telemetry["ax_mlx_prefix_cache_restore_source"],
        "reused_tokens": telemetry["ax_mlx_prefix_cache_reused_tokens"],
        "output_ids": warm["output_tokens"],
    }


def compare_warm_reference(current, reference):
    if (
        not isinstance(reference, dict)
        or reference.get("schema_version") != SCHEMA_VERSION
        or not isinstance(reference.get("aggregate"), dict)
        or reference["aggregate"].get("verdict") != "PASS"
    ):
        raise ValueError("reference must be a passing prefix equivalence artifact")
    keys = ("mode", "max_output_tokens", "seed", "pad_to_block_size", "pack_sha256")
    if (
        not current["config"].get("pack_sha256")
        or any(current["config"][key] != reference["config"].get(key) for key in keys)
        or current["model"]["model_id"] != reference["model"]["model_id"]
    ):
        raise ValueError("warm reference model, fingerprint or generation configuration differs")
    expected = reference["per_prompt"]
    rows = current["per_prompt"]
    if not rows or [r["id"] for r in rows] != [r["id"] for r in expected]:
        raise ValueError("warm reference prompt sequence differs")
    failures = []
    for row, old in zip(rows, expected, strict=True):
        record = row["warm_record"]
        require_cold(old["cold_telemetry"])
        prior = old.get("warm_record")
        if not isinstance(prior, dict) or record["input_sha256"] != prior.get("input_sha256"):
            raise ValueError(f"{row['id']}: warm reference tokenized input differs")
        if (
            record["restore_source"] not in (2, 3)
            or record["reused_tokens"] <= 0
            or (record["restore_source"], record["reused_tokens"])
            != (prior.get("restore_source"), prior.get("reused_tokens"))
        ):
            raise ValueError(
                f"{row['id']}: physical restore source or prefix length differs or is missing"
            )
        ids = prior.get("output_ids")
        if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError(f"{row['id']}: warm reference output IDs missing or invalid")
        comparison = compare_token_lists(ids, record["output_ids"])
        if not comparison["tokens_match"]:
            failures.append({"id": row["id"], **comparison})
    return failures


def run(args: argparse.Namespace) -> tuple[dict, int]:
    try:
        from ax_engine import Session
    except ImportError as e:
        raise SystemExit("ax_engine not importable; run `maturin develop` first") from e
    try:
        from tokenizers import Tokenizer
    except ImportError as e:
        raise SystemExit("tokenizers not installed") from e

    if not args.mlx_artifacts_dir.is_dir():
        raise SystemExit(f"--mlx-artifacts-dir not found: {args.mlx_artifacts_dir}")
    tok_path = args.mlx_artifacts_dir / "tokenizer.json"
    if not tok_path.is_file():
        raise SystemExit(f"tokenizer.json not found at {tok_path}")
    tokenizer = Tokenizer.from_file(str(tok_path))
    corpus = load_corpus(args)
    print(f"corpus: {len(corpus)} prompts; max_output_tokens={args.max_output_tokens}")

    def new_session() -> "Session":
        s = Session(
            model_id=args.model_id,
            mlx=True,
            mlx_model_artifacts_dir=str(args.mlx_artifacts_dir),
            deterministic=True,
        )
        # Allocator/code-cache warmup — does NOT seed the prefix cache with
        # any prompt that appears in the corpus.
        _ = s.generate(
            input_tokens=tokenizer.encode("hello").ids,
            max_output_tokens=4,
            temperature=0.0,
            seed=args.seed,
        )
        return s

    def pad_to_block(tokens: list[int]) -> list[int]:
        return pad_tokens_to_block_size(tokens, args.pad_to_block_size)

    record_warm = args.record_warm or args.warm_reference is not None
    per_prompt = []
    total_pass = 0
    if args.mode == "warm_repeat":
        # Single Session: cold then warm using the same prompt. The warm call
        # exercises the same-prompt snapshot path.
        session = new_session()
        print("running warm_repeat mode on shared Session")
        for item in corpus:
            prompt_id = item["id"]
            tokens = pad_to_block(tokenizer.encode(item["text"]).ids)
            if not tokens:
                raise SystemExit(f"prompt '{prompt_id}' tokenized to empty list")
            print(f"  {prompt_id}: cold ... ", end="", flush=True)
            cold = run_generate(session, tokens, args.max_output_tokens, args.seed)
            print("warm ... ", end="", flush=True)
            warm = run_generate(session, tokens, args.max_output_tokens, args.seed)
            cmp_result = compare_token_lists(
                cold["output_tokens"], warm["output_tokens"]
            )
            passed = cmp_result["tokens_match"]
            if passed:
                total_pass += 1
            print("PASS" if passed else "FAIL")
            per_prompt.append(
                {
                    "id": prompt_id,
                    "prompt_preview": item["text"][:100],
                    "prompt_token_count": len(tokens),
                    "cold_output_token_count": len(cold["output_tokens"]),
                    "warm_output_token_count": len(warm["output_tokens"]),
                    **cmp_result,
                    "cold_telemetry": cold["telemetry"],
                    "warm_telemetry": warm["telemetry"],
                }
            )
            if record_warm:
                per_prompt[-1]["warm_record"] = warm_record(tokens, tokens, cold, warm)
    else:
        # warm_extend: cold baseline runs in a fresh Session A (no cache hits
        # possible — Session is fresh, only the allocator-warmup "hello" call
        # touched the cache). Warm path uses Session B where prompt P is run
        # first to populate cache, then P+suffix is run. The warm-extend call
        # SHOULD hit the snapshot for P and only need to prefill the suffix.
        # Both produce output that must be token-exact equal.
        #
        # Token construction keeps base_tokens as an *exact prefix* of
        # extended_tokens (pad base, then append suffix tokens, then pad the
        # whole). Independently padding encode(base) and encode(base+suffix)
        # is wrong: padding and BPE merges break prefix equality so the
        # physical cache cannot hit even when the text shares a head.
        print("running warm_extend mode (two Sessions per prompt)")
        for item in corpus:
            prompt_id = item["id"]
            base_text = item["text"]
            extended_text = base_text + args.extend_suffix
            base_tokens, extended_tokens = build_warm_extend_token_pair(
                tokenizer,
                base_text,
                args.extend_suffix,
                args.pad_to_block_size,
            )
            if not extended_tokens:
                raise SystemExit(f"prompt '{prompt_id}' extended-tokenized to empty")
            if extended_tokens[: len(base_tokens)] != base_tokens:
                raise SystemExit(
                    f"prompt '{prompt_id}': base_tokens is not a prefix of "
                    "extended_tokens (warm_extend harness invariant)"
                )
            print(f"  {prompt_id}: cold(extended) ... ", end="", flush=True)
            session_a = new_session()
            cold = run_generate(
                session_a, extended_tokens, args.max_output_tokens, args.seed
            )
            del session_a
            print("warm(base then extended) ... ", end="", flush=True)
            session_b = new_session()
            # Warm the cache with the base prompt. Output discarded.
            _ = run_generate(
                session_b, base_tokens, args.max_output_tokens, args.seed
            )
            warm = run_generate(
                session_b, extended_tokens, args.max_output_tokens, args.seed
            )
            del session_b
            cmp_result = compare_token_lists(
                cold["output_tokens"], warm["output_tokens"]
            )
            passed = cmp_result["tokens_match"]
            if passed:
                total_pass += 1
            print("PASS" if passed else "FAIL")
            per_prompt.append(
                {
                    "id": prompt_id,
                    "prompt_preview": extended_text[:100],
                    "base_prompt_token_count": len(base_tokens),
                    "extended_prompt_token_count": len(extended_tokens),
                    "cold_output_token_count": len(cold["output_tokens"]),
                    "warm_output_token_count": len(warm["output_tokens"]),
                    **cmp_result,
                    "cold_telemetry": cold["telemetry"],
                    "warm_telemetry": warm["telemetry"],
                }
            )

            if record_warm:
                per_prompt[-1]["warm_record"] = warm_record(base_tokens, extended_tokens, cold, warm)

    all_pass = total_pass == len(corpus)
    verdict = "PASS" if all_pass else "FAIL"

    pack_sha256 = pack_fingerprint(args.mlx_artifacts_dir) if record_warm else None
    artifact = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": platform.platform(),
        "environment_flags": collect_environment_flags(),
        "model": {
            "model_id": args.model_id,
            "artifacts_dir": str(args.mlx_artifacts_dir),
        },
        "config": {
            "mode": args.mode,
            "pack_sha256": pack_sha256,
            "extend_suffix": args.extend_suffix if args.mode == "warm_extend" else None,
            "pad_to_block_size": args.pad_to_block_size,
            "max_output_tokens": args.max_output_tokens,
            "seed": args.seed,
            "prompt_count": len(corpus),
            "corpus_source": "default" if args.corpus is None else str(args.corpus),
        },
        "aggregate": {
            "prompts_total": len(corpus),
            "prompts_matching_exactly": total_pass,
            "verdict": verdict,
        },
        "per_prompt": per_prompt,
    }
    if record_warm:
        from ax_engine import _ax_engine
        with Path(_ax_engine.__file__).open("rb") as native:
            artifact["native_extension_sha256"] = hashlib.file_digest(native, "sha256").hexdigest()
    if args.warm_reference:
        try:
            raw = args.warm_reference.read_bytes()
            differences = compare_warm_reference(artifact, json.loads(raw))
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise SystemExit(f"invalid warm comparison: {error}") from error
        artifact["warm_reference"] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "differences": differences,
        }
        if differences:
            artifact["aggregate"]["verdict"] = "FAIL"
            all_pass = False
    return artifact, 0 if all_pass else 3


def main() -> int:
    args = parse_args()
    try:
        artifact, exit_code = run(args)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    out_path = args.output
    if out_path.is_dir() or (not out_path.exists() and out_path.suffix != ".json"):
        out_path.mkdir(parents=True, exist_ok=True)
        safe_id = args.model_id.replace("/", "_").replace(" ", "_")
        date_part = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        # Include the mode: warm_repeat and warm_extend are different evidence
        # and must not overwrite each other on the same day.
        out_path = out_path / f"{safe_id}-{args.mode}-{date_part}.json"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.warm_reference and (args.warm_reference.resolve() == out_path.resolve()
                                or (out_path.exists() and out_path.samefile(args.warm_reference))):
        raise SystemExit("--output must be distinct from --warm-reference")
    out_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print(f"\nwrote {out_path}")
    a = artifact["aggregate"]
    print(f"verdict: {a['verdict']} (cold/warm matches: {a['prompts_matching_exactly']}/{a['prompts_total']})")
    if exit_code != 0:
        for diff in artifact.get("warm_reference", {}).get("differences", []):
            print(f"  {diff['id']}: warm reference diverged at idx={diff['first_divergence_index']}")
        for p in artifact["per_prompt"]:
            if not p["tokens_match"]:
                print(
                    f"  {p['id']}: first divergence at idx={p['first_divergence_index']} "
                    f"(shared_prefix_len={p['shared_prefix_len']}, "
                    f"cold_count={p['cold_output_token_count']}, "
                    f"warm_count={p['warm_output_token_count']})"
                )
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
