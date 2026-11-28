"""Check the smooth latency objective against the proposal outcomes."""

import unittest

import mlx.core as mx
import numpy as np

from finetune_pair_ranker import routing_cost_loss, routing_outside_loss


class RoutingCostTest(unittest.TestCase):
    def test_routes_order_by_savings_and_keep_runner_up(self):
        with mx.stream(mx.cpu):
            labels = mx.array([0])

            def cost(scores):
                logits = mx.array([scores], dtype=mx.float32)
                return routing_cost_loss(logits, labels, 1.0, 0.2, 0.3).item()

            confident_hit = cost([4, 0, 0, 0])
            abstain = cost([0, 0, 0, 0])
            confident_miss = cost([0, 4, 0, 0])
            close_wrong_rivals = cost([0, 4, 3.9, 0])
            self.assertLess(confident_hit, abstain)
            self.assertLess(abstain, confident_miss)
            self.assertLess(close_wrong_rivals, confident_miss)
            self.assertAlmostEqual(cost([14, 10, 10, 10]), confident_hit)

    def test_routing_gradient_and_outside_miss_cost(self):
        with mx.stream(mx.cpu):
            scores = np.array([[1.6, 2.7, 0.9, -0.3]], dtype=np.float32)
            labels = mx.array([0])

            def objective(logits):
                return routing_cost_loss(logits, labels, 1.0, 0.5, 0.3)

            gradient = np.asarray(mx.grad(objective)(mx.array(scores)))
            step_size = 0.002
            for index in range(scores.size):
                step = np.zeros_like(scores)
                step[0, index] = step_size
                difference = (
                    objective(mx.array(scores + step)).item()
                    - objective(mx.array(scores - step)).item()
                ) / (2 * step_size)
                self.assertAlmostEqual(gradient[0, index], difference, places=4)
            close = routing_outside_loss(mx.array([[2.0, 1.9, 0, 0]]), 1.0, 0.5, 0.3)
            certain = routing_outside_loss(mx.array([[4.0, 1.9, 0, 0]]), 1.0, 0.5, 0.3)
            self.assertLess(close.item(), certain.item())


if __name__ == "__main__":
    unittest.main()
