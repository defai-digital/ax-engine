"""Check agreement between warm-start training and fixed-trace replay."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx
import numpy as np

from finetune_pair_ranker import add_teacher_taps, pair_logits
from replay_pair_routing import draft_logits, load_draft
from safetensors.numpy import save_file


class TapRankerTest(unittest.TestCase):
    def test_untapped_callers_must_opt_in_to_taps(self):
        config = {"version": 3, "hidden_size": 10, "width": 3, "tap_layers": [55]}
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "config.json").write_text(json.dumps(config))
            save_file({"context.weight": np.zeros((3, 10), dtype=np.float32)},
                      path / "model.safetensors")
            with self.assertRaises(ValueError):
                load_draft(path)
            self.assertEqual(load_draft(path, allow_taps=True)[0], config)
            (path / "config.json").write_text(json.dumps({**config, "hidden_size": 5}))
            with self.assertRaisesRegex(ValueError, "context projection shape"):
                load_draft(path, allow_taps=True)
            legacy = {**config, "tap_layers": None}
            (path / "config.json").write_text(json.dumps(legacy))
            self.assertEqual(load_draft(path)[0], legacy)

    def test_warm_start_and_per_block_normalization(self):
        rng = np.random.default_rng(55)
        vocabulary = [1, 4, 7, 8]
        shapes = {
            "context.weight": (3, 5),
            "anchor.weight": (5, 3),
            "mix.weight": (3, 3),
            "mix.bias": (3,),
            "depth": (2, 3),
            "depth_down.weight": (2, 3),
            "depth_gate": (2, 2),
            "depth_up.weight": (3, 2),
            "output.weight": (4, 3),
            "output.bias": (4,),
        }
        weights = {
            name: rng.normal(0, 0.3, shape).astype(np.float32) for name, shape in shapes.items()
        }
        final = rng.standard_normal((3, 5), dtype=np.float32)
        tap = 100 * rng.standard_normal(final.shape, dtype=np.float32)
        states = np.concatenate([tap, final], axis=1)
        ids = [1, 7, 11]
        config = {"hidden_size": 5}

        with TemporaryDirectory() as folder:
            path = Path(folder)
            metadata = {"version": 2, "tap_layers": [55], "hidden_size": 10}
            (path / "metadata.json").write_text(json.dumps(metadata))
            tapped, expanded = add_teacher_taps(config, weights, path)
        self.assertEqual(tapped, {"hidden_size": 10, "tap_layers": [55]})
        np.testing.assert_array_equal(expanded["context.weight"][:, :5], 0)
        reference = next(draft_logits(final, ids, vocabulary, weights))
        initialized = next(draft_logits(states, ids, vocabulary, expanded, feature_blocks=2))
        np.testing.assert_allclose(initialized, reference, atol=1e-6)

        expanded["context.weight"][:, :5] = weights["context.weight"]
        expected = next(draft_logits(states, ids, vocabulary, expanded, feature_blocks=2))
        global_rms = next(draft_logits(states, ids, vocabulary, expanded))
        self.assertFalse(np.allclose(expected, global_rms))
        with mx.stream(mx.cpu):
            modeled = pair_logits(
                {name: mx.array(value) for name, value in expanded.items()},
                mx.array(states),
                mx.array([0, 2, 4]),
                feature_blocks=2,
            )
            np.testing.assert_allclose(np.asarray(modeled), expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
