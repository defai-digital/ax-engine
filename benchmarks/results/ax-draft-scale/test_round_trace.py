"""Check tail-recheck accounting and same-prefix timing boundaries."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from summarize_round_trace import read, summarize


def step(start, source, *, tail=False):
    return {
        "first_output_index": start,
        "source": source,
        "forward_rows": 3 if tail else 1,
        "accepted": int(tail),
        "emitted": 1 + int(tail),
        "singleton_recheck": tail,
        "rechecked_tail": tail,
        "elapsed_us": 65_000 if tail else 30_000,
    }


class RoundTraceTest(unittest.TestCase):
    def test_tail_commit_counts_both_outputs_and_excludes_divergent_timing(self):
        direct = {
            "id": "request", "tokens": [1, 2, 3, 4], "rounds": 3, "accepted": 0,
            "verify_rows": 3, "draft_rounds": 0, "decode_seconds": 0.09,
            "round_trace": [step(i, "direct") for i in range(1, 4)],
        }
        draft = {
            "id": "request", "tokens": [1, 2, 9, 4], "rounds": 2, "accepted": 1,
            "verify_rows": 4, "draft_rounds": 1, "decode_seconds": 0.095,
            "verify_fallbacks": 1, "pair_tail_rechecks": 1,
            "round_trace": [step(1, "draft", tail=True), step(3, "draft_terminal")],
        }
        with TemporaryDirectory() as folder:
            paths = Path(folder) / "draft.jsonl", Path(folder) / "direct.jsonl"
            for path, data in zip(paths, (draft, direct), strict=True):
                path.write_text(json.dumps(data) + "\n")
            report = summarize(read(paths[0], direct=False), read(paths[1], direct=True))
            self.assertEqual(report["requests"]["request"]["first_difference_zero_based"], 2)
            self.assertEqual(report["buckets"]["draft.tail_recheck"]["emitted"], 2)
            self.assertEqual(report["buckets"]["draft.tail_recheck"]["aligned_rounds"], 0)
            draft["round_trace"][0]["forward_rows"] = 2
            paths[0].write_text(json.dumps(draft) + "\n")
            with self.assertRaisesRegex(ValueError, "invalid round trace"):
                read(paths[0], direct=False)


if __name__ == "__main__":
    unittest.main()
