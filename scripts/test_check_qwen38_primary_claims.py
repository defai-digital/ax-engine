#!/usr/bin/env python3
"""Unit tests for check_qwen38_primary_claims.py."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("check_qwen38_primary_claims.py")
MODULE_SPEC = importlib.util.spec_from_file_location(
    "check_qwen38_primary_claims", MODULE_PATH
)
assert MODULE_SPEC and MODULE_SPEC.loader
checker = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = checker
MODULE_SPEC.loader.exec_module(checker)

STATUS = checker.STATUS_SENTENCE
FLASH_NEXT_STATUS = checker.FLASH_NEXT_STATUS_SENTENCE
BODY = (
    f"{STATUS}\n"
    f"{FLASH_NEXT_STATUS}\n"
    "ax-engine serve qwen3.8-27b:axq\n"
    "qwen3.8-flash-next:axq\n"
    "AutomatosX/AX-Qwen3.8-27B-MLX-AXQ-MXFP4-MTP "
    "b2c5354f779e430d0c1733143db848a72b71c16e\n"
)


class CheckQwen38PrimaryClaimsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def write(self, relative: str | Path, text: str) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def seed_required(self) -> None:
        for relative in (*checker.STATUS_FILES, *checker.FLASH_NEXT_STATUS_FILES):
            self.write(relative, BODY)

    def test_clean_docs_pass(self) -> None:
        self.seed_required()
        checker.check_qwen38_primary_claims(self.root)

    def test_flash_next_status_follows_the_committed_release_verdict(self) -> None:
        self.seed_required()
        verdict_path = self.root / checker.FLASH_NEXT_RELEASE_VERDICT
        release = checker.flash_next
        good = json.loads(release.RELEASE_VERDICT.read_text())
        gates = good["gates"]
        for verdict, expected in (
            (None, release.STATUS_OPEN),
            (good, release.STATUS_RELEASED),
            ({**good, "pack_revision": "other"}, release.STATUS_OPEN),
            ({**good, "gates": gates[:1]}, release.STATUS_OPEN),
            ({**good, "gates": [*gates[:-1], {**gates[-1], "passed": False}]}, release.STATUS_OPEN),
            ({**good, "release_ready": False}, release.STATUS_OPEN),
            ({**good, "mtp_certification": {}}, release.STATUS_OPEN),
        ):
            if verdict is None:
                verdict_path.unlink(missing_ok=True)
            else:
                self.write(checker.FLASH_NEXT_RELEASE_VERDICT, json.dumps(verdict))
            self.assertEqual(checker.flash_next_status_sentence(self.root), expected)
        # Docs still carrying the open sentence fail once the verdict passes.
        self.write(checker.FLASH_NEXT_RELEASE_VERDICT, json.dumps(good))
        with self.assertRaisesRegex(checker.PrimaryClaimError, "Flash Next status sentence"):
            checker.check_qwen38_primary_claims(self.root)

    def test_missing_status_sentence_fails(self) -> None:
        self.seed_required()
        self.write("README.md", "ax-engine serve qwen3.8-27b:axq\n")
        with self.assertRaisesRegex(
            checker.PrimaryClaimError, "canonical Qwen 3.8 27B status sentence"
        ):
            checker.check_qwen38_primary_claims(self.root)

    def test_host_alias_in_prose_fails(self) -> None:
        self.seed_required()
        self.write("docs/PERFORMANCE.md", BODY + "Host `df-macbookpro-m5`.\n")
        with self.assertRaisesRegex(
            checker.PrimaryClaimError, r"docs/PERFORMANCE\.md:.*SSH host alias"
        ):
            checker.check_qwen38_primary_claims(self.root)

    def test_mini_alias_is_private_but_hardware_label_is_public(self) -> None:
        self.seed_required()
        self.write("docs/PERFORMANCE.md", BODY + "Mac Mini M5 Pro 64G RAM.\n")
        checker.check_qwen38_primary_claims(self.root)
        alias = "-".join(("zz", "macmini", "99"))
        self.write("docs/PERFORMANCE.md", BODY + f"Test host {alias}.\n")
        with self.assertRaisesRegex(checker.PrimaryClaimError, "SSH host alias"):
            checker.check_qwen38_primary_claims(self.root)

    def test_historical_benchmark_path_is_allowed(self) -> None:
        self.seed_required()
        self.write(
            "docs/PERFORMANCE.md",
            BODY
            + "[campaign](../benchmarks/results/mtp-axq-peer/"
            "2026-08-31-df-macbookpro-m5/)\n",
        )
        checker.check_qwen38_primary_claims(self.root)

    def test_unearned_tier2_claim_fails(self) -> None:
        self.seed_required()
        self.write(
            "docs/FAQ.md",
            "Qwen 3.8 27B is MTP Tier 2 certified.\n",
        )
        with self.assertRaisesRegex(
            checker.PrimaryClaimError, "unearned Qwen 3.8 MTP Tier 2"
        ):
            checker.check_qwen38_primary_claims(self.root)

    def test_unearned_tier2_claim_fails_even_beside_pending_sentence(self) -> None:
        # The exemption is per phrase: the canonical pending sentence in the
        # same file must not shield a positive certified claim.
        self.seed_required()
        self.write(
            "README.md",
            BODY + "Qwen 3.8 MTP Tier 2 certified, ready to ship.\n",
        )
        with self.assertRaisesRegex(
            checker.PrimaryClaimError, "unearned Qwen 3.8 MTP Tier 2"
        ):
            checker.check_qwen38_primary_claims(self.root)

    def test_negated_tier2_claim_is_a_disclosure(self) -> None:
        self.seed_required()
        self.write(
            "docs/FAQ.md",
            BODY + "Qwen 3.8 27B is not MTP Tier 2 certified yet.\n",
        )
        checker.check_qwen38_primary_claims(self.root)

    def test_missing_flash_next_status_sentence_fails(self) -> None:
        self.seed_required()
        self.write(
            "docs/model-certifications/qwen3.8-flash-next.md",
            "qwen3.8-flash-next:axq\n",
        )
        with self.assertRaisesRegex(
            checker.PrimaryClaimError, "canonical Qwen 3.8 Flash Next status sentence"
        ):
            checker.check_qwen38_primary_claims(self.root)

    def test_missing_flash_next_evidence_fails_even_with_candidate_sentence(self) -> None:
        self.seed_required()
        self.write(
            "docs/model-certifications/qwen3.8-flash-next.md",
            BODY + "[QA](../../benchmarks/results/missing.json)\n",
        )
        with self.assertRaisesRegex(checker.PrimaryClaimError, "missing Flash Next evidence"):
            checker.check_qwen38_primary_claims(self.root)
        self.write("benchmarks/results/missing.json", "{}")
        checker.check_qwen38_primary_claims(self.root)


if __name__ == "__main__":
    unittest.main()
