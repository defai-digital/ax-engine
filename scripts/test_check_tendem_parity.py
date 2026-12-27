"""Fail closed on route fallback, short output and unstable controls."""

import unittest

from scripts import check_tendem_parity as parity


class TendemParityTests(unittest.TestCase):
    def test_requires_dflash2_instead_of_mtp_or_silent_fallback(self):
        decisions = {"ax_mtp_draft_tokens": 0}
        reply = {
            "prompt_tokens": [3],
            "output_tokens": [4, 7],
            "status": "finished",
            "route": {"crossover_decisions": decisions},
        }
        self.assertEqual(parity.validate(reply, [3], 2, False), [4, 7])
        with self.assertRaises(ValueError):
            parity.validate(reply, [3], 2, True)
        decisions["ax_mtp_draft_tokens"] = 7
        with self.assertRaises(ValueError):
            parity.validate(reply, [3], 2, True)
        decisions["ax_mtp_draft_source_dflash2_tokens"] = 7
        self.assertEqual(parity.validate(reply, [3], 2, True), [4, 7])
        with self.assertRaises(ValueError):
            parity.validate(reply, [3], 2, False)
        with self.assertRaises(ValueError):
            parity.validate(reply, [3], 3, True)
        with self.assertRaises(ValueError):
            parity.validate(reply, [5], 2, True)

    def test_differences_include_direct_replay_and_omit_ids(self):
        runs = [{n: ([4444, 5555], 1) for n in parity.LENGTHS} for _ in parity.ORDER]
        self.assertTrue(parity.compare(runs)["exact"])
        for index in (1, 2, 3, 4):
            runs[index][127] = ([4444, 6666], 2)
            report = parity.compare(runs)
            self.assertFalse(report["exact"])
            self.assertEqual(
                report["runs"][index]["differences_vs_direct"],
                [{"input_len": 127, "first_difference_zero_based": 1}],
            )
            self.assertNotIn("6666", str(report))
            runs[index][127] = ([4444, 5555], 2)
        with self.assertRaises(ValueError):
            parity.compare(runs[:-1])
