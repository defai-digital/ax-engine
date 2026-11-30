# Exact disk prefix restores during a second stream

The original overlap test counted an L2 read as token reuse even when the
runner subsequently threw away the cache and recomputed the entire prompt.
Its `top_k=1` request did not meet the engine's cached-first-token contract.
The v2 probe selects deterministic greedy sampling with `top_k=0`, verifies
the echoed input and output IDs, and requires the exact input length to be
reused with no fallback. The receipt schema rejects v1 priming records.

## M2 Ultra controls

These functional runs used M2 Ultra 192 GB, macOS 27.2.1, Rust 1.99.1, MLX
0.32.4 and the Qwen3.5 0.8B decision AXQ MXFP4 MTP pack. Both servers used
the release profile with `--locked -p ax-engine-server --features accelerated-sha2`.
The baseline binary from the previous experiment had SHA-256
`765a29b461a45df249454c4f63cd5a722d3a616a238c0c50897245323f171e8c`.
The candidate had SHA-256
`d3484dda0c06f0f4c23bc11613bf223f2abacca9a43cbe8380919e1d55fbb59f`.

Each sampling configuration had its own private cache primed by the baseline.
The same 2,048 input IDs produced the same 44,705,596-byte payload length.
The header of the v1 entry carried the absent-token sentinel. The v2 entry
carried the greedy output token 200. See [header observations](headers.json).
Every overlap run used a fresh server, the same primed directory, a
128-output-token decode stream, two slots and a 4,096-token batch budget.
The operating system could retain the files in memory.

| Sampling and binary | Disk hits | Credited tokens | Disk fallback | Restore wall (ms) | Prefill forward (ms) | Request TTFT (ms) | Longest overlapping gap (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1, baseline | 1 | 2,048 | 0 | 29.94* | 285.38 | 341.83 | 337.12 |
| v1, candidate | 0 | 0 | 1 | 0 | 212.22 | 240.88 | ineligible |
| v2, baseline | 1 | 2,048 | 0 | 24.64* | 4.71 | 41.52 | 38.22 |
| v2, candidate 1 | 1 | 2,048 | 0 | 26.73 | 4.68 | 41.37 | 38.77 |
| v2, candidate 2 | 1 | 2,048 | 0 | 25.62 | 4.44 | 39.74 | 36.97 |

\* The baseline counter summed read and checksum time. The candidate measures
wall time from the capacity decision through validation and state adoption or
rejection on a decoded hit. Lookup before the capacity decision and any
subsequent cold prefill are outside this interval. In the two v2 candidate
runs, measured reads took 4.88 and 4.66 ms, checksum work 20.53 and 19.67 ms,
and native deserialization outside reader calls 0.88 and 0.87 ms.

On v1 the candidate bypassed the unnecessary disk read and produced token
200 through cold prefill. The overlap check correctly returned an error for
this case. Its receipt preserves both output streams and the fallback
counters. The v1 and v2 workloads use different sampling settings. Their
timings cannot estimate a runtime speedup. These small samples do not set
scheduling defaults.

## Compatibility controls

- A v2 greedy consumer opened a copy of the v1 entry with no cached output
  token. It recorded one physical hit, one fallback and zero reused tokens,
  then produced the cold control's token 200. See [legacy replay](tokenless-greedy.json).
- Extending the same v1 prefix by token 777 under `top_k=1` reused 2,048
  tokens and computed the suffix. Both the restored and independent cold
  requests produced token 248046. See [partial hit](suffix-partial.json)
  and [cold request](suffix-cold.json).
- AX Engine for SGLang at `d09a46e` checked the saved AX outputs with
  `scripts/check_model_regression.py compare-greedy`. All 12 comparisons
  matched. Ten compare a restore with its priming output or a mixed decode
  with its solo control. Two cover the legacy and suffix cases above. See
  [token comparison](sglang-greedy.json).

## M4 Pro supported-tier check

A second private cache on M4 Pro 64 GB, macOS 27.0, used the same two
executables, MLX wheel libraries, verified model shards and v2 workload.
Each row used a fresh server. The baseline again produced the priming entry.

| Run order | Binary | Reused tokens | Restore wall (ms) | Request TTFT (ms) | Longest overlapping gap (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Candidate | 2,048 | 26.52 | 39.07 | 36.07 |
| 2 | Baseline | 2,048 | 26.05* | 39.76 | 36.76 |
| 3 | Candidate | 2,048 | 26.87 | 39.20 | 36.28 |

The baseline uses the earlier timing definition. The candidate attributed
0.96 and 0.74 ms to deserialization outside reads. Both long and active
decode outputs matched their controls in all three runs. See the [M4 Pro
receipts](m4-pro/) and [six token comparisons](m4-pro/sglang-greedy.json).

## Reproduction

Use the server and disk settings from the [parent experiment](../README.md).
Run each probe in a fresh server process with the same model and private
cache directory. Allow the priming write to finish before restarting.

```sh
python scripts/probe_disk_prefix_overlap.py --model-id qwen3.5-0.8b \
  --prefix-tokens 2048 --prime --output prime-v2.json
# Restart the server.
python scripts/probe_disk_prefix_overlap.py --model-id qwen3.5-0.8b \
  --prefix-tokens 2048 --primed prime-v2.json --output probe-v2.json
```

The v1 negative control uses the probe from commit `c659c7312` and its
own priming directory. The corrected timings isolate a much smaller host
restore interval for the oMLX-inspired off-runner read experiment. M5
measurements are still needed to select a scheduling policy.
