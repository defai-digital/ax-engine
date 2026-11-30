#!/usr/bin/env python3
"""Unit tests for prefix-reuse equivalence harness provenance helpers."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

SCRIPT_PATH = Path(__file__).with_name("verify_prefix_reuse_equivalence.py")
REPO_ROOT = SCRIPT_PATH.resolve().parents[1]
GLM_CHUNK16_ARTIFACT = (
    REPO_ROOT
    / "benchmarks/results/profiling/prefix-reuse-equivalence/"
    / "glm47-warm-extend-chunk16-provenance-2026-05-14.json"
)
GLM_DEFAULT_MLA_CHUNK16_ARTIFACT = (
    REPO_ROOT
    / "benchmarks/results/profiling/prefix-reuse-equivalence/"
    / "glm47-warm-extend-default-mla-chunk16-2026-05-14.json"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "verify_prefix_reuse_equivalence", SCRIPT_PATH
)
assert MODULE_SPEC and MODULE_SPEC.loader
verify_prefix = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = verify_prefix
MODULE_SPEC.loader.exec_module(verify_prefix)


class PrefixReuseEquivalencePadHelpersTests(unittest.TestCase):
    def test_pad_tokens_to_block_size_right_pads_with_tail_repeat(self) -> None:
        self.assertEqual(
            verify_prefix.pad_tokens_to_block_size([1, 2, 3], 4),
            [1, 2, 3, 1],
        )
        self.assertEqual(verify_prefix.pad_tokens_to_block_size([1, 2, 3, 4], 4), [1, 2, 3, 4])
        self.assertEqual(verify_prefix.pad_tokens_to_block_size([9], None), [9])

    def test_warm_extend_pair_keeps_base_as_exact_prefix(self) -> None:
        class FakeTok:
            def encode(self, text: str):
                class Out:
                    def __init__(self, ids):
                        self.ids = ids

                # Distinct vocab ids so independent encode(base+suffix) would differ.
                if text == "BASE":
                    return Out([10, 11, 12])
                if text == " SUFFIX":
                    return Out([20, 21])
                if text == "BASE SUFFIX":
                    # Simulates a tokenizer that would not preserve the padded base.
                    return Out([10, 11, 12, 99, 20, 21])
                raise AssertionError(f"unexpected text {text!r}")

        base, extended = verify_prefix.build_warm_extend_token_pair(
            FakeTok(), "BASE", " SUFFIX", pad_to_block_size=4
        )
        self.assertEqual(base, [10, 11, 12, 10])
        self.assertEqual(extended[: len(base)], base)
        self.assertEqual(len(extended) % 4, 0)


class PrefixReuseEquivalenceProvenanceTests(unittest.TestCase):
    def test_truthy_env_parser_matches_fastpath_contract(self) -> None:
        for value in ["1", "true", "TRUE", " yes "]:
            with self.subTest(value=value):
                self.assertTrue(verify_prefix.parse_truthy_env(value))
        for value in [None, "", "0", "false", "no", "enabled"]:
            with self.subTest(value=value):
                self.assertFalse(verify_prefix.parse_truthy_env(value))

    def test_collect_environment_flags_records_unset_and_truthy_values(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            flags = verify_prefix.collect_environment_flags()
        self.assertEqual(
            set(flags),
            set(verify_prefix.PROVENANCE_ENV_FLAGS),
        )
        self.assertFalse(flags["AX_ALLOW_MLA_PREFIX_RESTORE"]["set"])
        self.assertIsNone(flags["AX_ALLOW_MLA_PREFIX_RESTORE"]["value"])
        self.assertFalse(flags["AX_ALLOW_MLA_PREFIX_RESTORE"]["truthy"])
        self.assertFalse(flags["AX_DISABLE_MLA_PREFIX_RESTORE"]["set"])
        self.assertIsNone(flags["AX_DISABLE_MLA_PREFIX_RESTORE"]["value"])
        self.assertFalse(flags["AX_DISABLE_MLA_PREFIX_RESTORE"]["truthy"])
        self.assertFalse(flags["AX_MLX_MLA_PREFILL_CHUNK"]["set"])
        self.assertIsNone(flags["AX_MLX_MLA_PREFILL_CHUNK"]["value"])
        self.assertIsNone(flags["AX_MLX_MLA_PREFILL_CHUNK"]["truthy"])

        with patch.dict(
            os.environ,
            {
                "AX_ALLOW_MLA_PREFIX_RESTORE": " yes ",
                "AX_DISABLE_MLA_PREFIX_RESTORE": "0",
                "AX_MLX_MLA_PREFILL_CHUNK": "16",
                "AX_NO_SPEC": "0",
            },
            clear=True,
        ):
            flags = verify_prefix.collect_environment_flags()
        self.assertTrue(flags["AX_ALLOW_MLA_PREFIX_RESTORE"]["set"])
        self.assertEqual(flags["AX_ALLOW_MLA_PREFIX_RESTORE"]["value"], " yes ")
        self.assertTrue(flags["AX_ALLOW_MLA_PREFIX_RESTORE"]["truthy"])
        self.assertTrue(flags["AX_DISABLE_MLA_PREFIX_RESTORE"]["set"])
        self.assertEqual(flags["AX_DISABLE_MLA_PREFIX_RESTORE"]["value"], "0")
        self.assertFalse(flags["AX_DISABLE_MLA_PREFIX_RESTORE"]["truthy"])
        self.assertTrue(flags["AX_MLX_MLA_PREFILL_CHUNK"]["set"])
        self.assertEqual(flags["AX_MLX_MLA_PREFILL_CHUNK"]["value"], "16")
        self.assertIsNone(flags["AX_MLX_MLA_PREFILL_CHUNK"]["truthy"])
        self.assertTrue(flags["AX_NO_SPEC"]["set"])
        self.assertEqual(flags["AX_NO_SPEC"]["value"], "0")
        self.assertFalse(flags["AX_NO_SPEC"]["truthy"])

    def test_glm_chunk16_investigation_artifact_has_provenance_and_real_hit(self) -> None:
        artifact = json.loads(GLM_CHUNK16_ARTIFACT.read_text())

        self.assertEqual(artifact["schema_version"], verify_prefix.SCHEMA_VERSION)
        self.assertEqual(artifact["config"]["mode"], "warm_extend")
        self.assertEqual(artifact["config"]["pad_to_block_size"], 16)
        self.assertEqual(
            artifact["aggregate"],
            {
                "prompts_matching_exactly": 5,
                "prompts_total": 5,
                "verdict": "PASS",
            },
        )
        flags = artifact["environment_flags"]
        self.assertTrue(flags["AX_ALLOW_MLA_PREFIX_RESTORE"]["truthy"])
        self.assertEqual(flags["AX_MLX_MLA_PREFILL_CHUNK"]["value"], "16")
        self.assertIsNone(flags["AX_MLX_MLA_PREFILL_CHUNK"]["truthy"])
        self.assertTrue(
            any(
                row["warm_telemetry"]["ax_mlx_prefix_cache_hits"] > 0
                for row in artifact["per_prompt"]
            )
        )

    def test_glm_default_mla_chunk16_artifact_has_no_opt_in_restore_flag(self) -> None:
        artifact = json.loads(GLM_DEFAULT_MLA_CHUNK16_ARTIFACT.read_text())

        self.assertEqual(artifact["schema_version"], verify_prefix.SCHEMA_VERSION)
        self.assertEqual(artifact["config"]["mode"], "warm_extend")
        self.assertEqual(artifact["config"]["pad_to_block_size"], 16)
        self.assertEqual(
            artifact["aggregate"],
            {
                "prompts_matching_exactly": 5,
                "prompts_total": 5,
                "verdict": "PASS",
            },
        )
        flags = artifact["environment_flags"]
        self.assertFalse(flags["AX_ALLOW_MLA_PREFIX_RESTORE"]["set"])
        self.assertFalse(flags["AX_DISABLE_MLA_PREFIX_RESTORE"]["truthy"])
        self.assertFalse(flags["AX_MLX_MLA_PREFILL_CHUNK"]["set"])
        self.assertIsNone(flags["AX_MLX_MLA_PREFILL_CHUNK"]["truthy"])
        self.assertTrue(
            any(
                row["warm_telemetry"]["ax_mlx_prefix_cache_hits"] > 0
                for row in artifact["per_prompt"]
            )
        )


class WarmReferenceTests(unittest.TestCase):
    def artifact(self):
        return {
            "schema_version": verify_prefix.SCHEMA_VERSION, "aggregate": {"verdict": "PASS"},
            "model": {"model_id": "fixture"},
            "config": dict(mode="warm_extend", seed=1, max_output_tokens=2,
                           pad_to_block_size=16, pack_sha256="test-pack"),
            "per_prompt": [{"id": "a", "cold_telemetry": {
                "ax_mlx_prefix_cache_restore_source": 0, "ax_mlx_prefix_cache_hits": 0,
                "ax_mlx_prefix_cache_reused_tokens": 0,
            }, "warm_record": {
                "input_sha256": "fixture", "output_ids": [0, 2],
                "restore_source": 2, "reused_tokens": 16,
            }}],
        }

    def test_known_good_warm_ids_find_shared_cold_and_warm_drift(self):
        reference = self.artifact()
        current = deepcopy(reference)
        self.assertEqual(verify_prefix.compare_warm_reference(current, reference), [])
        current["per_prompt"][0]["warm_record"]["output_ids"][1] = 3
        failures = verify_prefix.compare_warm_reference(current, reference)
        self.assertEqual(failures[0]["first_divergence_index"], 1)

    def test_requires_same_workload_and_physical_boundary(self):
        for part, key, val in (("config", "pack_sha256", "other"),
                               ("record", "input_sha256", "other"),
                               ("record", "restore_source", 3),
                               ("record", "restore_source", 0),
                               ("record", "reused_tokens", 32)):
            reference = self.artifact()
            current = deepcopy(reference)
            obj = current["config"] if part == "config" else current["per_prompt"][0]["warm_record"]
            obj[key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_prefix.compare_warm_reference(current, reference)

    def test_reference_whose_cold_control_restored_cannot_pass(self):
        reference = self.artifact()
        reference["per_prompt"][0]["cold_telemetry"]["ax_mlx_prefix_cache_restore_source"] = 3
        with self.assertRaisesRegex(ValueError, "cold control"):
            verify_prefix.compare_warm_reference(self.artifact(), reference)

    def test_missing_or_truncated_stream_is_rejected(self):
        session = Mock()
        session.stream_generate.return_value = []
        with self.assertRaises(SystemExit):
            verify_prefix.run_generate(session, [5], 2, 1)
        terminal = SimpleNamespace(status="finished", route=None, output_tokens=[3], prompt_tokens=[5])
        session.stream_generate.return_value = [
            SimpleNamespace(event="response", delta_tokens=[], response=terminal)]
        with self.assertRaises(SystemExit):
            verify_prefix.run_generate(session, [5], 2, 1)

    def test_fingerprint_changes_with_weights(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            weights = folder / "model.safetensors"
            weights.write_bytes(b"a")
            before = verify_prefix.pack_fingerprint(folder)
            weights.write_bytes(b"b")
            self.assertNotEqual(before, verify_prefix.pack_fingerprint(folder))


if __name__ == "__main__":
    unittest.main()
