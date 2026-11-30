# Qwen 3.8 27B DFlash2 verification under four-client load

On M2 Ultra 192 GB and M4 Pro 64 GB, every measured DFlash2 round that
verified multiple requests together used a chain. Both servers had an
explicit eight-row tree setting. Solo rounds used the eight-row tree,
including the solo rounds that occurred during four-client runs.

Disabling cohort verification while keeping four clients reproduced the
solo-tree output IDs for all eight comparisons on each host. With cohorts
enabled, exact matches fell to six on M2 Ultra and one on M4 Pro.

| Serving configuration | M2 Ultra outputs matching solo tree | M4 Pro outputs matching solo tree |
| --- | ---: | ---: |
| One client, chain | 8/8 | 4/8 |
| Four clients, cohort verification on | 6/8 | 1/8 |
| Four clients, cohort verification off | 8/8 | 8/8 |

Each denominator is four prompts run twice and compared against the
corresponding same-host solo-tree pass. The two solo-tree passes matched
on all four prompts on both hosts. On M2 Ultra the first differing token
for both packed `code-cache` observations was at zero-based index 49.
On M4 Pro, `math-trains` matched on one packed pass and diverged at index
60 on the other. The other three prompts diverged on both packed passes.
The comparison establishes greedy sequence identity. It does not measure
answer quality or establish which kernel caused a difference.

| Host and serving configuration | Solo tree lane-rounds | Multi-lane chain lane-rounds | Multi-lane tree lane-rounds |
| --- | ---: | ---: | ---: |
| M2 Ultra, four clients and cohorts on | 16 | 158 | 0 |
| M4 Pro, four clients and cohorts on | 18 | 152 | 0 |

Counts sum the two four-client passes and exclude warmups. Each request
reports one record for its part of a forward. A forward with four measured
lanes contributes four lane-rounds. The new optional route check requires
the tree size and multiple lanes to occur in the same completed round.
The current MLX cohort implementation packs chains. This experiment gives
a negative control for future work on packed trees. The Jetson Thor tree
size policy in AX Engine for SGLang depends on its own batched CUDA path.

## Method

Both hosts used MLX 0.32.4, the release server from `47f172b1e`
(SHA-256 `9ae74b22db3fee1d550c65c6ae41b0c07c320fef08fd463efc91f24ed90c6f35`),
and the same verified target files and drafter. M2 Ultra ran macOS 27.2.1
and M4 Pro ran macOS 27.0. Target revision was
`b2c5354f779e430d0c1733143db848a72b71c16e`. Drafter revision was
`50307d4c4cde6860d4eee73e2547cd786fe8e8a4`. The pinned target inventory
and the two drafter files matched byte for byte across hosts.
[Model hashes](verified-models.json).

Each pass used `scripts/bench_ax_serving.py` with the
[fixed corpus](../../corpora/serving/qwen38_dflash2_paired.jsonl),
`--input-kind tokens --record-token-ids --ignore-eos --warmup-requests 1
--requests 4`, native greedy sampling and seed zero. After the code warmup,
each pass measured math, prose, short answer and code cache, with output
budgets of 96, 96, 32 and 96 tokens. The first server ran one, four, four
and one clients in that order. Two additional fresh servers each ran two
passes, first a solo chain, then four clients with cohorts off. Route tracing
was enabled throughout. These are functional controls, with no throughput
or default-policy decision.

For a live repeat, use the verified server and model paths, the same MLX
libraries, and a fresh server per configuration. The common settings are

```sh
export AX_ENGINE_PREFIX_REUSE_DISABLED=1 AX_MLX_PREFIX_CACHE_DISK_DISABLED=1
export AX_MLX_DFLASH2=1 AX_MLX_DFLASH2_DIR="$DRAFTER" AX_MLX_DFLASH2_WINDOW=8
export AX_MLX_DFLASH2_ROUND_TRACE=1 AX_MLX_TREE_VERIFY=0
export AX_MLX_MTP_RELAXED_TARGET_VERIFY=1 AX_MLX_MTP_LINEAR_PROJECTED_REPLAY=1
export AX_MLX_DFLASH2_TREE_ROWS=8 AX_MLX_DFLASH2_COHORT=1
"$SERVER" --host 127.0.0.1 --port 31418 --mlx --model-id qwen3.8-27b:axq \
  --mlx-model-artifacts-dir "$TARGET" --max-concurrent-requests 4 --mlx-mtp-policy auto
```

Set `AX_MLX_DFLASH2_TREE_ROWS=0` for the solo-chain process and
`AX_MLX_DFLASH2_COHORT=0` with eight tree rows for the four-client
unpacked process. Capture stderr for each process.

## Offline replay

The archive contains the native serving artifacts and the DFlash2 round and
cohort log lines from each process. Local paths and port numbers were removed
from the serving metadata. Each trace must come from the same server process
as its attached native pass because request IDs can recur after restarts.

```sh
results=benchmarks/results/dflash2-cohort-tree-controls-20261130
out=$(mktemp -d)
tar -xJf "$results/evidence.tar.xz" -C "$out"
for host in m2-ultra m4-pro; do
  bash "$results/compare.sh" "$out/$host" > "$out/$host.json"
done
# Expected to exit 2 with "no measured multi-lane DFlash2 tree round".
bash "$results/compare.sh" "$out/m4-pro" --require-cohort-tree four
```

The sibling project's `check_model_regression.py compare-greedy` at
`d09a46e0ef2054e47661459422c025e094cedfa9` independently compared the
native IDs, ordered by pass and then prompt ID. Its reports include the
conditioning prefix and the first differing token for each mismatch.
[Six greedy comparisons](sglang-greedy.json).
