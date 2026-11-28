# AX Draft verifier scheduling

The native two-row AX Draft verifier builds a 64-layer MLX graph.
The exact verifier already submits the final residual and logits
asynchronously before blocking for the token decision and cache
materialization. This screen uses the existing intermediate
residual-only submission policy to overlap more of graph construction
with GPU execution. The benchmark harness exposes the policy for the
AX Draft lane. It clears ambient AX settings and applies the requested
policy to the fresh server process.

The screen uses Apple M2 Ultra, MLX 0.32.4, the Qwen 3.8 27B MXFP4
target, and the [rival-only checkpoint](RIVAL-RANKER.md). All scheduling
runs use one binary and the same prompt order. The launch order is
off, every eight layers, every four layers, every layer, and off again.
Each launch restarts the server and runs one untimed warmup. Three
code requests produce 256 tokens each and three chat requests produce
128. Rates pool the post-anchor output and SDK decode time. Token
IDs and speculative counters are compared per prompt, with the
saved non-speculative runs also used as a reference.

A setting advances to the full suite if it reproduces all baseline
streams and route counters, improves code by 0.5% over the faster
screen control, and keeps chat within 1% of the slower control.
Select the fastest qualifying code screen.

A second experiment uses a separate same-binary A/B with intermediate
submission off. It evaluates the common two-row hidden tensor with the
verifier decision, then slices the accepted row. The existing path
materializes two separate row gathers with the verifier decision.
The experiment keeps cache leaves, rollback, logit reduction and
draft weights fixed. Slicing after the decision can defer work until
the next proposer, so the test times the complete decode.

## Screen

| Intermediate submission | Code tok/s | Chat tok/s |
| --- | ---: | ---: |
| Off | 37.36 | 33.51 |
| Every 8 layers | 38.46 | 34.53 |
| Every 4 layers | 38.44 | 34.82 |
| Every layer | 38.51 | 34.74 |
| Off, repeated | 37.65 | 34.14 |

Every screen lane reproduces all six saved AX Draft streams and
speculation counters. The screen matches the direct reference on
all three code requests and on two of three chat requests.
Every-layer submission qualifies and has the highest screening
code rate. Its lead over either block size is small on this sample.
Only the selected setting advances to the full cohort.


## Full suite

| Checkpoint and scheduling | Code exact | Code tok/s | Chat exact | Chat tok/s |
| --- | ---: | ---: | ---: | ---: |
| Rival-only, every layer | 14/14 | 37.80 | 5/6 | 34.39 |
| Rival-only, off | 14/14 | 36.92 | 5/6 | 33.85 |
| Continued control, every layer | | | 6/6 | 34.84 |

The full suite runs every layer first, then off with the same binary
and rival-only weights. All 20 greedy streams and speculative counters
match across the two runs. The observed throughput gains are 2.39%
on code and 1.59% on chat. Median loopback time to first token
is approximately 284 ms for code and 402 ms for chat in both runs.
This is one ordered full-suite comparison, following the screen.

The separate 6/6 chat run uses the [continued-control
checkpoint](SHORTLIST-ABSTENTION.md) with every-layer scheduling. It
reproduces all six streams and speculative counts from that checkpoint's
earlier off runs. Its previous pooled chat speed was 34.11 tok/s. Code
was not retested with this checkpoint. The prior off run scored 13/14.
The earlier DFlash2 measurements were 45.90 tok/s for code and
36.99 for chat. Direct and DFlash2 were not re-run here. The scheduling
option remains an explicit M2 Ultra experiment.

## Hidden row selection

The current row gathers run at 37.63 code and 34.07 chat tok/s.
Slicing the common ready tensor after the decision runs at 37.64
code and 34.09 chat tok/s. All six streams and speculative counters
match between arms. The two differences are under 0.1% and there
is no measured reason to replace the gathers. The temporary
runtime code was removed.

Ruff, Python compilation, invalid scheduling values and
invalid lane controls passed. Claude Code Opus 5.5 xhigh and
Antigravity reviewed the scheduling and row-selection design.
Grok Build returned HTTP 402 and AX Code Qwen 4 Max returned
HTTP 403 on the design and screen review attempts.

[Native tokens, timing and route counters](verifier-scheduling-runs.json).

## Reproduce

Reproduce a scheduling lane with the pinned target and rival
checkpoint, using the same release server for each launch.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/compare_dflash2.py" ax-draft --server "$server" \
  --target "$pack" --drafter "$draft" --output-dir "$out" \
  --ax-draft-pipeline layer
```

Use `off` for the control. Supply `--only tap-test-code-break
hybrid-code-cursor projection-code-1 chat-shift chat-budget
chat-reading-zh` to reproduce the six-request screen.
