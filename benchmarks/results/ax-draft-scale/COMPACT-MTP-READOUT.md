# AX compact MTP draft on MLX

This experiment uses the frozen recurrent MTP block supplied with the Qwen 3.8 27B target. AX fits the vocabulary and a per-token coding bias. The independent 0.8B AX resident draft remains a separate model. Neither AX path loads DFlash2 weights. Only the DFlash2 benchmark lane loads its drafter.

The released vocabulary contains 98,479 rows. The exporter retains the first 98,304 tokenizer rows, the continuation tokens observed in the fit partition, and the two end tokens. For the original 8,192-row band and fit support, the bias is 0.1 times the clipped log ratio of two add-one-smoothed token distributions. These come from 96 coding requests and all 805 fit requests. The expanded band receives zero bias on previously unobserved rows. The verifier and its full target projection are independent of these choices.

The smaller 10,899-row vocabulary covered 2,055 of 2,137 coding development tokens. The expanded vocabulary covered all 2,137. Coverage measures whether the correct token can be proposed. Position, context and recurrent prediction errors still affect acceptance. None of the evaluation prompts matches a fit request by ID or complete token sequence. Coding development and evaluation include tasks from the same HumanEval source.

## Running the fitted head

Use the pinned 27B MXFP4 MTP export, revision `b2c5354f779e430d0c1733143db848a72b71c16e`, and MLX 0.32.4. The loader checks the tokenizer and AXQuant manifest digests. It materializes the selected rows from the same packed draft matrix, scales and quantization biases used by full-vocabulary MTP. The greedy shortcut maps its selected row back to the target token ID before the next proposal. Paths that consume full logits or confidence keep their native projection.

```sh
bench=benchmarks/results/ax-draft-scale
gzip -dc "$bench/compact-mtp-27b-v1.json.gz" > /tmp/ax-27b-mtp-vocabulary.json
python3 "$bench/compare_dflash2.py" target-mtp \
  --server "$SERVER" --target "$PACK" \
  --mtp-readout /tmp/ax-27b-mtp-vocabulary.json --mtp-depth 4 \
  --prompts "$bench/resident-prefix-code.jsonl" --output-tokens 192 \
  --respect-eos --output-dir "$RESULTS"
```

The raw JSON SHA-256 is `52b78da5fc57a041f681f8845b10d5597f41415a43a53bdb52927aa45e42eab3`. To reproduce it from the teacher capture, run `fit_mtp_vocabulary.py sequences.jsonl output.json`. The deterministic stratified split withholds 201 of 1,006 requests. The benchmark starts one server per arm, warms it with a 32-token request and excludes warm-up and first-token latency from pooled decode throughput. The results also record service time, rounds, draft and acceptance counts and per-request token hashes.

## Optional prompt routing

Add `--mtp-readout-gate "$bench/compact-mtp-prompt-gate.safetensors"` to use the previously fitted AX resident yield predictor. The score uses the entire prompt and its last 32 tokens. Greedy requests below its frozen threshold take direct decode after MTP prefill. They still pay the prefill cost. The predictor was trained for the resident draft and is reused here without fitting on the speed tests.

On M2 Ultra this policy routed two of eight original long coding requests to the compact head. All eight matched direct decoding. The ungated compact head diverged on the URI task. All six original chat requests took the direct path and matched. Prompt selection predicts yield and cannot guarantee greedy equivalence on arbitrary requests. See the measurements below for both selected and bypassed workloads.

## Measured serving results

Both Apple hosts used the same release binary, target, tokenizer and prompts. The later HumanEval cohort has 12 prompts, a 128-token output cap and normal EOS stopping. Width 4 was fastest among widths 3 through 6 that preserved all six development streams on M2 Ultra.

| Later HumanEval, decode tok/s | M2 Ultra | M4 Pro |
| --- | ---: | ---: |
| Independent AX resident, previous run | 52.9 | 32.3 |
| Full-vocabulary target MTP, width 4 | 62.49 | 34.80 |
| Compact AX vocabulary, width 4 | 65.25 | 36.60 |
| Compact repeat | 65.44 | 36.61 |
| Compact with prompt gate | 65.33 | 36.61 |
| DFlash2 | 61.49 | 42.43 |

Every new arm in this table matched the host's direct token stream on 12/12 requests. The compact head beat DFlash2 on 9/12 M2 requests and 0/12 M4 requests. A paired 5,000-resample prompt bootstrap gave ratios of 1.019–1.106 on M2 and 0.824–0.898 on M4. These intervals describe variation across these prompts. Service throughput including the first token on M2 was 45.91 tok/s for compact and 44.22 for DFlash2. Compact and full-vocabulary MTP both used 275 verification rounds at width 4 on M2. Restricting the projection improved speed at the same round count. DFlash2 used 223 rounds.

The six development prompts on M4 matched direct on 4/6 at every width. The M4 table reports a fixed-width diagnostic. It did not pass development selection. One discrepancy began at the first token and another at zero-based position 77. Shortening MTP prompt history to one row retained both discrepancies. A separate prototype generated the first token and cached target state through the direct greedy prefill and seeded the draft with that single normalized hidden row. It restored 6/6 at 29.77 tok/s and retained 12/12 at 33.43 tok/s on later HumanEval. This prototype is excluded from the shipped configuration.

| M2 Ultra suite | Compact alone | Compact with gate | DFlash2 | Exact with gate |
| --- | ---: | ---: | ---: | ---: |
| Earlier HumanEval, 12 | 68.07 | — | — | — |
| Original long code, 8 | 51.62 | 39.36 | 46.27 | 8/8 |
| Six Python tasks, 18 functional checks | 67.05 | 52.70 | 67.19 | 6/6 |
| Six independent Python tasks, 16 checks | 68.29 | 43.80 | 62.78 | 6/6 |
| Six arithmetic tasks, 192-token cap | 60.16 | 34.72 | 59.01 | 6/6 |
| Original chat, 6 | 40.22 | 35.64 | — | 6/6 |
| Additional chat, 8 | 38.68 | 35.69 | — | 8/8 |

All rates are pooled decode tok/s. The ungated arm matched 12/12 on earlier HumanEval, 7/8 on original long code, 5/6 on original chat and 6/8 on additional chat. Both compact configurations passed all 18 and 16 Python function checks in their respective cohorts on both GPUs. In the six arithmetic problems the 192-token runs produced all six exact integer answers. At 64 tokens even direct decoding finished only three answers in the prescribed format. The router bypassed all math and chat prompts. Relative to the previous resident implementation, the gated long-code rate increased from 36.42 to 39.36 tok/s at 8/8 exact.

An independently fitted continuation-phrase model for the 0.8B resident improved the M2 later cohort from 52.83 to 52.97 tok/s with 12/12 exact in each run. It saved one of 374 verification rounds. That isolated comparison did not justify integrating the phrase model.

Claude Code Opus 5.5 xhigh reviewed the design, Rust projection, and prompt-gate behavior. Antigravity reviewed the experiment design and the conditions for an accuracy-preserving speed claim. AX Code Qwen 4 Max reviewed the resident phrase proposal. Its readout follow-up returned HTTP 403, and its source review timed out. Grok returned HTTP 402 for exhausted credit. The M5 Max SSH connection timed out.

[Per-request timings, first divergences, output digests and functional results](compact-mtp-runs.json) · [Arithmetic fixture and answer key](compact-mtp-math.jsonl)

On B200 the BF16 compact projection measured 0.2724 ms against 0.3754 ms for the full projection, repeated in two processes. This times a single draft readout on CUDA. See the two-process receipt in the ax-engine-sglang repository under `results/ax_draft_b200/compact-mtp-readout.json`.
