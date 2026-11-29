import itertools
import unittest

import mlx.core as mx
from resident_rounds import expected_rounds, greedy_hit_probability, greedy_rounds


class ResidentRoundsTests(unittest.TestCase):
    def test_all_short_deterministic_sequences(self):
        for n in range(5):
            for matches in itertools.product([False, True], repeat=max(0, 2 * n - 1)):
                first, second = matches[:n], matches[n:]
                observed = expected_rounds(
                    mx.array(first, mx.float32), mx.array(second, mx.float32)
                )
                self.assertEqual(observed.item(), greedy_rounds(first, second))

    def test_margin_competes_with_best_other_even_for_ties_and_unknown_labels(self):
        logits = mx.array([[4.0, 3, 0], [4, 3, 0], [4, 4, 1], [5, 1, 1]])
        labels = mx.array([0, 1, 0, -1])
        prob = greedy_hit_probability(logits, labels, 1.0).tolist()
        for actual, expected in zip(prob, [0.73105858, 0.26894142, 0.5, 0], strict=True):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_probability_and_gradient_at_partial_final_block(self):
        # At three tokens, the first round can emit one, two or all three.
        # A failed first proposal leaves an expected 1.7 calls on the last two.
        a = mx.array([0.4, 0.3, 0.8])
        b = mx.array([0.2, 0.9])
        self.assertAlmostEqual(expected_rounds(a, b).item(), 1 + 0.6 * 1.7 + 0.4 * 0.8, places=5)
        derivative = mx.grad(lambda x: expected_rounds(x, b))(a).tolist()
        for actual, expected in zip(derivative, [-0.9, -0.6, 0], strict=True):
            self.assertAlmostEqual(actual, expected, places=5)
