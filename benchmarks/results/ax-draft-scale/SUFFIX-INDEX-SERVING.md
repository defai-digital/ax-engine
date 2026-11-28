# AX Draft frozen suffix index in native serving

The experimental AX Draft lane combines a frozen table of suffix
counts from the 1,006-request long teacher scope with occurrences
in the request's most recent 4,096 committed tokens. The table
excludes development fixtures, the earlier 12 HumanEval tasks,
and the 12 additional HumanEval tasks used for native readout.

Candidate widths are two through four draft tokens. Contexts
contain four through 12 tokens. A candidate must be the unique
best continuation for its width and context, have at least 75% of
the votes among complete continuations at that width, and agree
with the existing request-local one-token n-gram. The target's
remaining output budget bounds width. A terminal token truncates
the candidate before it enters the wide verifier. A failed wide
verification leaves the request's original cache available to
the ordinary pair path.

The standard AX Draft pair verifier keeps its exact selective
profile. The wider suffix uses the stock relaxed verifier that
reduced five-row time from 87.10 to 59.92 ms in the
[matched-prefix probe](BLOCK-CONTINUATION.md). Its tentative cache
is isolated. A close target result runs the existing exact
singleton recheck before the next request state is published.
The route is explicitly enabled by providing a frozen table.

The index stores 501,157 contexts and 590,207 continuation counts
in 35.8 MB. The request history is not part of the artifact and
never contributes to another request's votes. The input is the
same public-task teacher and mixed training scope used for the
[long continuation experiment](LONG-CODE-TEACHER.md).

## Native results

The M2 Ultra runs a clean release server with MLX 0.32.4. The
AX Draft code lanes use the long-code checkpoint. The chat
lanes use the 6/6 specialist checkpoint. Both use the same CPU
proposer setting. Greedy references are generated on the same
binary, with an EOS-or-128-token budget for code. Chat uses a
fixed 128-token budget. Only the 12 additional HumanEval tasks
appear in the code table below.

| Code lane | Decode tok/s | Exact vs. direct | Accepted drafts | Decode steps |
| --- | ---: | ---: | ---: | ---: |
| Direct | 35.59 | 12/12 | 0 | — |
| Pair | 42.23 | 12/12 | 377 | 837 |
| Suffix | 42.61 | 12/12 | 436 | 778 |
| DFlash2 | 60.84 | 12/12 | 993 | 223 |
| Suffix repeat | 43.04 | 12/12 | 436 | 778 |
| Pair repeat | 42.23 | 12/12 | 377 | 837 |

Across the two comparisons the suffix mode cuts reported decode
steps from 837 to 778. The candidate's verified streams and
acceptance counters reproduce on repeat. DFlash2 is
17.80 tok/s
faster than the best suffix run on the same prompts.

On chat, the pair lane is 35.91 tok/s and the suffix
lane is 35.47 tok/s. Both match all six direct
streams. The suffix mode remains opt-in because this small code
improvement does not extend to chat.

Four standalone Rust tests passed for the lookup module. The
frozen index and the summaries reproduce byte for byte.
Claude Opus 5.5, Antigravity, and Qwen 4 Max reviewed the
implementation and its transactional fallback. Grok Build
returned HTTP 402. [Native and training receipts](suffix-index-serving-runs.json).

## Reproduce

Generate the 12 additional native prompts from the same pinned
HumanEval archive as the long continuation experiment.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/build_long_code_teacher_prompts.py" "$human_eval" \
  "$pack/tokenizer.json" "$blind_prompts" --start 132 --count 12
python "$bench/build_suffix_index.py" "$long_scope" "$long_scope/prompts.jsonl" \
  "$suffix_table" --exclude "$code_prompts" "$chat_prompts" \
  "$chat_holdout" "$earlier_humaneval" "$blind_prompts"

python "$bench/compare_dflash2.py" ax-draft --server "$server" --target "$pack" \
  --drafter "$long_draft" --prompts "$blind_prompts" --output-tokens 128 --respect-eos \
  --ax-draft-pipeline layer --ax-draft-singleton-submit --ax-draft-cpu-proposal \
  --ax-draft-suffix-table "$suffix_table" --output-dir "$output"
```

The pair control omits `--ax-draft-suffix-table`. The native
comparison uses a fresh process and one untimed warmup per lane.
