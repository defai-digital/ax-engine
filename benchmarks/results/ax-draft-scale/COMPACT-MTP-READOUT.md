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
