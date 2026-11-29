import itertools
import unittest

import mlx.core as mx
from resident_rounds import expected_rounds, greedy_hit_probability, greedy_rounds
from resident_trajectory import copy_from_history, replay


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


class ResidentTrajectoryTests(unittest.TestCase):
    def test_greedy_boundaries_use_bonus_and_truncate_the_last_block(self):
        tokens = list(range(12))
        picks = [tokens[d + 1 :] for d in range(3)]
        self.assertEqual(
            replay(tokens, 0, picks), ([0, 4, 8], dict(rounds=3, copies=0, accepted=8))
        )
        picks[1][0] = -1
        self.assertEqual(replay(tokens, 0, picks)[0], [0, 2, 6])
        picks[0][0] = 248046
        self.assertEqual(replay(tokens, 0, picks)[0], [0, 1, 5, 9])

    def test_copy_uses_verified_suffix_and_counts_rejection_and_end(self):
        suffix = [1, 2, 3, 4, 5, 6]
        first = suffix + [10, 11, 12, 13] + suffix
        self.assertEqual(copy_from_history(first, 6), [10, 11, 12, 13, 1, 2])
        self.assertEqual(copy_from_history(first, 3), ())
        self.assertEqual(copy_from_history(suffix + [10, 248046, 12, 13] + suffix, 5), ())
        tokens = first + [10, 11, 99, 248046, 42, 43]
        picks = [[-1] * (6 - d) for d in range(3)]
        self.assertEqual(
            replay(tokens, len(first) - 1, picks), ([3], dict(rounds=2, copies=1, accepted=2))
        )
