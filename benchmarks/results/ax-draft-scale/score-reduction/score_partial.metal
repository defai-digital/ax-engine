    const uint lane = thread_index_in_simdgroup;
    const uint shard = thread_position_in_grid.x / 32;
    const uint row = thread_position_in_grid.y;
    const uint start = shard * CHUNK;
    const uint end = min(start + CHUNK, uint(WIDTH));
    float best = -INFINITY;
    float next = -INFINITY;
    uint invalid = 0;
    uint first_index = WIDTH;
    for (uint col = start + lane; col < end; col += 32) {
        const float value = float(logits[row * WIDTH + col]);
        invalid |= uint(isnan(value));
        if (value > best) {
            next = best;
            best = value;
            first_index = col;
        } else {
            next = max(next, value);
            if (value == best) first_index = min(first_index, col);
        }
    }
    const float winner = simd_max(best);
    const uint ties = simd_sum(uint(best == winner));
    const float other = simd_max(best == winner ? next : best);
    const uint first = simd_min(best == winner ? first_index : uint(WIDTH));
    const uint has_nan = simd_max(invalid);
    if (lane == 0) {
        const uint index = 2 * (row * SHARDS + shard);
        partial[index] = winner;
        partial[index + 1] = ties > 1 ? winner : other;
        suspect[row * SHARDS + shard] = has_nan;
        indices[row * SHARDS + shard] = first;
    }
