# AX Draft v1 pilot

AX Draft is a separate draft model trained from random initialization on
AX Engine outputs. Its inputs are the target's final normalized hidden
state before the anchor and the anchor token. A shared 128-wide bottleneck
and four learned position queries predict future tokens in parallel. A
rank-16 transition score conditions each candidate on its parent. The loss
emphasizes early positions and trains the parallel logits as well as the
conditional scores. The pilot uses a shortlist learned from the training
split, so it can propose only tokens on that list.

MLX keeps proposal scoring on Metal, then passes the candidate lattice to
AX Engine's existing packed tree verifier. The target chooses the output,
and the verifier commits the accepted KV path and replays GDN state. The
trainer's batched PyTorch lattice was also exercised on B200. SGLang
serving and multi-request verifier scheduling are outside this pilot.

## Training and test split

The teacher was Qwen 3.8 27B AXQ MXFP4 at
`b2c5354f779e430d0c1733143db848a72b71c16e`, recorded on Apple M2 Ultra
with MLX 0.32.4. PyTorch 2.8.0+cu129 trained **757,478** parameters on one
NVIDIA B200 for 100 steps with seed 0. There were 480 training windows
from eight requests and four held-out requests of 64 tokens each. The
training shortlist has 294 token IDs. CUDA's top-eight candidates
contained the true token in 55, 45, 41 and 34 of 240 held-out windows at
successive depths. Those figures measure candidate coverage before tree
allocation or verification.

## Native MLX evaluation

The same optimized AX Engine binary ran a direct control and both draft
tree widths for the four held-out prompts, with 64 tokens per prompt.
Rates exclude prefill and the first token. Each arm ran once.

| Route | Target rounds | Drafts accepted | Exact token streams | Decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| Direct | 252 | 0 | 4/4 | 33.64 |
| AX Draft, four rows | 220 | 32 | 3/4 | 19.41 |
| AX Draft, eight rows | 210 | 42 | 4/4 | 12.75 |

The direct control matched the captured teacher output on all prompts.
The four-row tree first diverged at zero-based token 49 on `code-cache`.
Fewer rounds did not offset the cost of wider verification and cache
commit on M2 Ultra. The pilot stays in the diagnostic runner. M5 serving
and SGLang end-to-end performance have not been measured.

[MLX measurements and token hashes](mlx-runs.jsonl) · [Training receipt](training.json)

The checkpoint SHA-256 is
`43a58353e367b6a03dcbc1610cc368ecc70bbc4315e85dd91ea3ce402e7f9a3f`.

## Reproduce

Prepare a JSONL prompt file with unique `id` and `input_ids` fields using
the target tokenizer. This run used the eight prompts in the
[paired corpus](../../corpora/serving/qwen38_dflash2_paired.jsonl) and four
prompts in the [smoke corpus](../../corpora/serving/smoke.jsonl). Reserve
`code-cache`, `math-cistern`, `prose-operations`, and `code-checksum` for
evaluation. The capture command writes greedy tokens and pre-anchor
features. The trainer requires NumPy, PyTorch and safetensors.

```bash
cargo +1.99.1 build --release -p ax-engine-mlx --bin ax_draft_teacher
target/release/ax_draft_teacher "$pack" prompts.jsonl teacher 64
python scripts/train_ax_draft.py teacher draft --device cuda \
  --holdout code-cache math-cistern prose-operations code-checksum
target/release/ax_draft_teacher "$pack" holdout.jsonl direct.jsonl 64 --direct
target/release/ax_draft_teacher "$pack" holdout.jsonl tree4.jsonl 64 draft 4
target/release/ax_draft_teacher "$pack" holdout.jsonl tree8.jsonl 64 draft 8
```
