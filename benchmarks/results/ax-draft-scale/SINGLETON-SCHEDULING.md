# AX Draft singleton GPU scheduling and fixed-route speed budget

The [per-layer scheduling experiment](VERIFIER-SCHEDULING.md)
improved the two-row AX Draft verifier without changing output or
route counts. The singleton path still builds its whole target graph
before blocking on token and hidden outputs. This experiment applies
the same residual-only layer submission hints to AX Draft singleton
work, including verifier rechecks. The prefill, two-row verifier,
margin rules, and other model callers keep their established paths.

## Fixed-route speed budget

The budget script joins the native every-layer receipt to the
corresponding library probe. It requires identical output token
streams and matching accepted, attempted and decode-round counts
per prompt. It checks that one-draft accounting agrees with the count
of verified rows in the probe. Singleton invocations include ordinary
one-row rounds and rechecks after the verifier. The latter are
inferred from the matching probe, whose route exposes the recheck
counter. The target rate uses the earlier native DFlash2 measurements.

| Quantity | Code | Chat |
| --- | ---: | ---: |
| Produced tokens after anchor | 3,570 | 762 |
| Native AX Draft tok/s | 37.80 | 34.39 |
| Historical DFlash2 tok/s | 45.90 | 36.99 |
| Native seconds | 94.44 | 22.16 |
| Target seconds | 77.77 | 20.60 |
| Seconds to save | 16.67 | 1.56 |
| Pair attempts | 1,697 | 315 |
| Singleton invocations | 1,099 | 350 |
| Singleton rechecks | 68 | 17 |
| Required saving if pairs alone improve, ms per call | 9.82 | 4.95 |
| Required saving if singletons alone improve, ms per call | 15.16 | 4.45 |

This budget holds proposal behavior, verifier outcomes and all
other costs fixed. Required savings are average reductions and can
come from different call types in a real implementation. For scale,
the [matched-prefix means](SCHEDULED-VERIFIER-WIDTH.md) were 35.43
ms for a code pair with a known continuation and 30.30 ms for a
code singleton. The required savings above are about 28% and 50%
of those respective local means. The budget uses native serving time
and the local means are context only. It does not predict either
change's attainable speed.

## Native scheduling test

The screen uses M2 Ultra, MLX 0.32.4, the Qwen 3.8 27B AXQ MXFP4
target, and the rival-only draft checkpoint. The same release server
runs off, on and off repeat. All three launches use per-layer
submission for the pair verifier. The on arm additionally submits
the residual for every non-final layer when forwarding an AX Draft
singleton. The terminal token and hidden evaluation remains in place.
The experiment uses an opt-in switch in the benchmark binary.

Each launch restarts the native server and runs one warmup. The
screen uses three code cases at 256 tokens and three chat cases at
128 tokens with the same request order. Throughput uses the SDK
decode timer and excludes the prefill anchor. Advance if all native
streams and route counters reproduce, the code rate beats the faster
off control by at least 0.5%, and the chat rate is no more than 1%
below the slower off control.

| Screen lane | Code tok/s | Chat tok/s |
| --- | ---: | ---: |
| Off | 37.69 | 34.71 |
| On | 38.37 | 35.44 |
| Off repeat | 37.70 | 34.63 |

Every screen lane reproduces all six saved AX Draft token streams
and speculative counters. The on arm advances to an ordered
full-suite comparison against off, with both launches on the same
binary.

## Full suite

| Rival-only checkpoint | Code exact | Code tok/s | Chat exact | Chat tok/s |
| --- | ---: | ---: | ---: | ---: |
| Singleton submission on | 14/14 | 38.46 | 5/6 | 35.13 |
| Singleton submission off | 14/14 | 37.89 | 5/6 | 34.47 |

The on and off results match for all 20 token streams and all
speculation counters. Each matches the saved direct output on all
14 code streams and on five chat streams. `chat-shift` first differs
from direct at token 115 in both. This one ordered full-suite pair
shows a 1.50% code and 1.91% chat increase. The code rate remains
16.2% below the prior 45.90 tok/s DFlash2 reference. Direct and
DFlash2 were not rerun with this build.

The separate continued-control chat checkpoint also reproduces
all six of its earlier direct-matching streams and its speculation
counters. It reaches 35.58 tok/s, up from the earlier per-layer
result of 34.84 tok/s, with the same target and a rebuilt server.
Code was not run with this checkpoint. DFlash2's earlier chat
rate was 36.99 tok/s.

The singleton submission switch remains opt-in. The benchmark
harness has an explicit argument so both relative and absolute
benchmarks can select the same scheduling configuration. The
product's ordinary greedy model calls do not activate the new
scheduling branch.

The budget reproduces its JSON output and rejects mismatched
streams and inconsistent route and retry counts. Eleven focused
AX Draft Rust tests, Ruff, formatting, and the invalid benchmark
lane check passed. Claude Code Opus
5.5 xhigh, Antigravity, and Qwen 4 Max reviewed the approach.
Grok Build returned HTTP 402.

[Native token streams, counters, and speed budget](singleton-scheduling-runs.json).

## Reproduce

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/estimate_decode_budget.py"
python "$bench/compare_dflash2.py" ax-draft --server "$server" \
  --target "$pack" --drafter "$draft" --output-dir "$out" \
  --ax-draft-pipeline layer --ax-draft-singleton-submit
```

Omit `--ax-draft-singleton-submit` for the control on the same binary.
For native serving, set `AX_MLX_PIPELINE_GRANULARITY=layer` and
`AX_DRAFT_EXPERIMENT_SINGLETON_SUBMIT=1` alongside the established
AX Draft opt-in. Leave the latter variable unset for the control.
