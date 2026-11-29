"""Verification cost of a two-token draft on a fixed target continuation."""

import mlx.core as mx


def greedy_rounds(first_matches, second_matches):
    """Count target calls, including each block's corrective or bonus token."""
    if len(second_matches) != max(0, len(first_matches) - 1):
        raise ValueError("depth-two matches must omit the last boundary")
    pos = rounds = 0
    while pos < len(first_matches):
        accepted = int(first_matches[pos])
        if accepted and pos < len(second_matches):
            accepted += int(second_matches[pos])
        pos += 1 + accepted
        rounds += 1
    return rounds


def greedy_hit_probability(logits, labels, temperature):
    """Smooth the greedy decision using the margin over the strongest other token."""
    values = logits.astype(mx.float32)
    safe = mx.maximum(labels, 0)
    target = mx.take_along_axis(values, safe[:, None], axis=-1)[:, 0]
    winners = mx.argmax(values, axis=-1)
    two = mx.topk(values, k=2, axis=-1)
    other = mx.where(winners == safe, mx.min(two, axis=-1), mx.max(two, axis=-1))
    return mx.sigmoid((target - other) / temperature) * (labels >= 0)


def expected_rounds(first_probability, second_probability):
    """Differentiable expected target calls with teacher-forced conditional probabilities."""
    n = len(first_probability)
    if len(second_probability) != max(0, n - 1):
        raise ValueError("depth-two probabilities must omit the last boundary")
    # Successive futures correspond to zero, one or two accepted proposals.
    # All continuations beyond the last token have zero remaining cost.
    one = two = three = mx.array(0.0, dtype=mx.float32)
    second = mx.concatenate([second_probability, mx.zeros((1,), dtype=mx.float32)])
    for i in reversed(range(n)):
        first = first_probability[i]
        future = one + first * (two - one) + first * second[i] * (three - two)
        one, two, three = 1 + future, one, two
    return one
