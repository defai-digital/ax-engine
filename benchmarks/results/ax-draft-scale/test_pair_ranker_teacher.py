"""Check row and shortlist alignment for native teacher scores."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx
import numpy as np

from finetune_pair_ranker import shortlist_teacher_scores, training_rows


class ShortlistScoresTest(unittest.TestCase):
    def test_training_selects_the_same_hidden_and_score_rows(self):
        config = {"hidden_size": 2, "target_vocab_size": 16, "vocabulary": [2, 6, 12]}
        with TemporaryDirectory() as folder:
            path = Path(folder)
            metadata = {
                "version": 1, "hidden_size": 2, "rows": 6, "vocab_size": 16,
                "shortlist_next_vocabulary": config["vocabulary"],
            }
            (path / "metadata.json").write_text(json.dumps(metadata))
            records = [{"id": "a", "row": 0, "tokens": [2, 9, 6]},
                       {"id": "b", "row": 3, "tokens": [6, 12, 2]}]
            (path / "sequences.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records)
            )
            states = np.arange(12, dtype="<f4").reshape(6, 2)
            states.tofile(path / "states.f32")
            logits = np.array([
                [2, 1, 0], [0, 9, 1], [np.nan] * 3,
                [1, 0, 3], [4, 4, 2], [np.nan] * 3,
            ], dtype="<f4")
            logits.tofile(path / "shortlist-next.f32")
            with mx.stream(mx.cpu):
                hidden, anchors, labels, _, indices = training_rows(
                    path, config, set(), return_indices=True
                )
                self.assertEqual(indices, [1, 3, 4])
                np.testing.assert_array_equal(np.asarray(hidden), states[indices])
                np.testing.assert_array_equal(np.asarray(anchors), [3, 1, 2])
                np.testing.assert_array_equal(np.asarray(labels), [1, 2, 0])
                loaded = shortlist_teacher_scores(path, config["vocabulary"], indices, labels)
                np.testing.assert_array_equal(np.asarray(loaded), logits[indices])
                with self.assertRaisesRegex(ValueError, "ordered shortlist"):
                    shortlist_teacher_scores(path, [6, 2, 12], indices, labels)
                with self.assertRaisesRegex(ValueError, "recorded greedy labels"):
                    shortlist_teacher_scores(path, config["vocabulary"], [0, 3, 4], labels)
                with self.assertRaisesRegex(ValueError, "recorded greedy labels"):
                    shortlist_teacher_scores(path, config["vocabulary"], [2, 3, 4], labels)


if __name__ == "__main__":
    unittest.main()
