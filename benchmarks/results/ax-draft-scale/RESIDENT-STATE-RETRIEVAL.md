# Predicting AX draft blocks from earlier target states

The fitted bank contains 22,794 coded positions from 215 training tasks. Each key contains 256 scaled, normalized channels of the final target state that emitted the current anchor. Its value contains up to seven subsequent target-generated token IDs. On MLX the speculative decoder checks its existing in-request history copy first. It then searches training states with the same anchor, ranks them by cosine similarity plus a recency-independent bonus for a matching token suffix, and finds the longest prefix shared by five of eight neighbors. At least three tokens must agree. The 27B target verifies the proposed span. The 0.8B resident processes the accepted prefix when it next runs. A lookup miss takes the existing resident path.

The fitter and native implementation are on branch `experiment/mlx-state-retrieval`. The tested release is commit `17d77cf55`. Add `--ax-draft-state-retrieval PATH` to the [native context-gated resident comparison](RESIDENT-CONTEXT-GATE.md). The fitted bank with the independent NumPy reference fixture is stored locally under `ax-draft-qwen38-27b-state-retrieval/mlx-bank-v1`. Neither the search nor the 0.8B resident uses DFlash2 weights.

## Fit and replay

A first fit used 48 MBPP tasks and evaluated a fixed policy on 24 others. The independent Rust lookup matched the reference on all 568 held-out decisions, including shorter budgets and EOS. Complete prompt hashes and MBPP source digests were disjoint across training and this evaluation. The six independent serving functions, twelve later HumanEval requests and eight original coding prompts had no complete prompt in the bank. These checks allow partial code overlap. Five agreeing neighbors include the nearest row itself.

A separate capture read the actual 256 features supplied by the running M2 verifier on 119 requests. Only training tasks contributed bank entries. Each fit query excluded its own task, then each of 24 held-out tasks queried the frozen bank. The new fit chose the same policy. In the held-out 683 three-proposal rounds, it selected 139 replacements, offering 591 tokens of which 543 matched the recorded continuation. The resident had 344 accepted tokens on those 139 rounds. These are local alternatives on an existing trajectory. Overlapping future positions can contribute to multiple hypothetical rounds.

On the earlier 568-round reference, the first eight generated positions accounted for zero additional matched tokens compared with the resident on the selected rounds. Positions 8 through 31 added 49 matches and positions 32 onward added 93. An expanded 54,786-row bank and a learned 64-dimensional retrieval metric gave similar or lower modeled gains. The smaller 256-channel bank was used for serving.

## Greedy MLX serving

Each arm used the same executable, frozen admission logic, target and prompts. Decode tok/s pools post-anchor tokens over generation time. The middle column for each GPU uses the fitted bank and the standard throughput verifier. Both controls disable training-bank retrieval.

| Coding cohort | M2 Ultra off / on / off | M4 Pro off / on / off | Full streams equal to direct |
| --- | --- | --- | --- |
| Six independent functions | 54.15 / 54.70 / 54.13 | 32.71 / 32.96 / 32.73 | 6/6 on both GPUs |
| Twelve later HumanEval requests | 52.92 / 53.50 / 53.03 | 32.23 / 32.66 / 32.26 | 12/12 on both GPUs |

On the six independent functions, the M2 service rate including prefill increased from 43.85 to 44.22 tok/s. AX reduced verifier calls by one on each host. DFlash2's separate same-workload decode rates were 61.68 on M2 and 42.47 on M4. On later HumanEval, the fitted bank saved three M2 verifier calls and four M4 calls. Both GPUs also retained 8/8 exact original long-code outputs and 8/8 exact mixed-format outputs. M2 decoded those cohorts at 36.55 and 40.06 tok/s respectively, and M4 at 17.06 and 20.53 tok/s.

The diagnostic exact-arithmetic verifier yielded 4/6 direct-equivalent outputs on M4, diverging on cap changes and split fares. Standard throughput arithmetic gave 6/6 on that host. The alternative is excluded from the selected configuration. Claude Code Opus 5.5, AX Code Qwen 4 Max and Antigravity reviewed causal alignment, vote counting, cache replay and full-stream equivalence. Grok Build returned HTTP 402. [Per-task output hashes, service times, verifier counts and fit records](resident-state-retrieval-runs.json)

On the separate 24-task MBPP calibration cohort, native M2 retrieval used 688 verification rounds versus 741 for the forced resident control. The streams agreed on 23/24 tasks. Task `mbpp-train-743` first differed at output index 17. Subsequent direct decoding confirmed 24/24 exact streams in both forced-resident controls and 23/24 with retrieval. Direct selected token 1103 at that position. Retrieval selected 2574. An exact-arithmetic retrieval rerun also differed at the same position.

Frozen-policy replay on native resident trajectories localized the loss of benefit across workloads. On the six independent tasks the bank replaced 16 of 164 eligible three-proposal rounds and matched 43 tokens against 41 for the resident on those rounds. On twelve later tasks it replaced 29 of 335 and matched 96 against 80. On the MBPP calibration cohort it matched 543 against 344. These comparisons count local verified prefixes, including overlapping future positions. They do not predict verifier calls saved on a new trajectory.

A second model fitted per-width utility using task-grouped fourfold training and 24 reserved MBPP requests. With learned widths, both GPUs retained 6/6 direct-equivalent streams, but used two more verifier calls than their controls. Six-task decode rates fell from 54.44 to 53.81 tok/s on M2 and from 32.73 to 32.44 on M4. The fixed policy remains the faster six-task configuration.
