# Resident AX Draft in MLX serving

The experimental AX Draft route can load a second resident Qwen pack.
It checks both token vocabularies before serving. The target remains
responsible for its own prefill, candidate verification and emitted
token IDs. Requests keep a separate small-model cache. A successful
target verification publishes both cache updates. Partial acceptance
restores the corresponding small-model snapshot. Full acceptance
defers the last draft token to the next small-model forward.

The resident mode supports one to four proposals and the fitted
[adaptive width policy](ADAPTIVE-RESIDENT-WIDTH.md). It uses the existing
experimental AX Draft eligibility rules, verifier margin and single-request
limits. Fixed and adaptive resident modes share the same target verifier.

## Same-binary MLX measurements

The M2 Ultra uses MLX 0.32.4. Each lane starts a fresh release server and
warms up once. Decode rates come from server generation time and omit the
prefill anchor. The later HumanEval cohort uses EOS or 128 output tokens.

| Later HumanEval | Decode tok/s | Exact vs direct | Accepted drafts | Decode rounds |
| --- | ---: | ---: | ---: | ---: |
| Direct | 35.55 | Reference | 0 | — |
| Resident fixed three | 47.50 | 12/12 | 797 | 411 |
| Resident adaptive | 47.24 | 12/12 | 798 | 410 |
| DFlash2 | 60.82 | 12/12 | 993 | 223 |

The adaptive controller saves 51 proposed tokens and one verifier round
relative to fixed three, with a small throughput loss in this run. The
fixed route improves over direct by 33.6%. DFlash2 completes 188 fewer
verifier rounds on the same prompts. The speed gap is 13.32 tok/s.

| Chat, 128 tokens | Decode tok/s | Exact vs direct |
| --- | ---: | ---: |
| Direct | 36.04 | Reference |
| Resident fixed one | 36.05 | 4/6 |
| DFlash2 | 36.96 | 4/6 |
| Existing AX Draft chat specialist | 35.91 | 6/6 |

The resident route differs on `chat-shift` at token 115 and on
`chat-reading-zh` at token 23. DFlash2 differs on `chat-budget` at token
83 and on `chat-reading-zh` at token 23. The specialist remains the
measured exact AX Draft option for this chat cohort. Resident mode is
explicitly enabled by the operator.

The release build and argument validation passed. Claude Opus 5.5 xhigh,
Antigravity and Qwen 4 Max reviewed the cache rollback logic. Grok Build
returned HTTP 402. [Serving token streams and telemetry](resident-serving-runs.json).

## Reproduce

Use the target, small pack and verifier checkpoint from the
[resident model probe](SMALL-RESIDENT-DRAFT.md). Use the later HumanEval
prompts with `--respect-eos` and a 128-token limit. Use the same fixed limit
without `--respect-eos` on the six chat requests.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/compare_dflash2.py" ax-draft --server "$server" --target "$target" \
  --drafter "$checkpoint" --ax-draft-resident "$small" --ax-draft-resident-width 3 \
  --ax-draft-pipeline layer --ax-draft-singleton-submit --respect-eos \
  --prompts "$later_prompts" --output-tokens 128 --output-dir "$output"
```

For the adaptive experiment, use `--ax-draft-resident-width 4` and
`--ax-draft-resident-policy "$policy"`. For the DFlash2 comparison use the
`adaptive` lane and the DFlash2 pack. Run the `direct` lane to obtain the
serving token reference on the same binary.
