    const uint lane = thread_index_in_simdgroup;
    const uint row = thread_position_in_grid.y;
    const uint base = row * SHARDS;
    float best = -INFINITY;
    float next = -INFINITY;
    uint first = WIDTH;
    uint has_nan = 0;
    for (uint shard = lane; shard < SHARDS; shard += 32) {
        const uint index = base + shard;
        const float a = partial[2 * index];
        const float b = partial[2 * index + 1];
        if (a > best) {
            next = max(best, b);
            best = a;
            first = indices[index];
        } else {
            next = max(next, a);
            if (a == best) first = min(first, indices[index]);
        }
        has_nan |= suspect[index];
    }
    const float winner = simd_max(best);
    const uint ties = simd_sum(uint(best == winner));
    const float other = simd_max(best == winner ? next : best);
    const uint first_index = simd_min(best == winner ? first : uint(WIDTH));
    const uint invalid = simd_max(has_nan);
    if (lane == 0) {
        pred[row] = first_index;
        top[2*row] = winner;
        top[2*row+1] = ties > 1 ? winner : other;
        bad[row] = invalid;
    }
