# AX Draft GDN input projection invariance

A two-row AX Draft verifier can commit a different first-layer GDN
convolution tail and recurrent state than the singleton target path.
The tail stores raw projected QKV rows. This experiment varies the
projection schedule while leaving the draft checkpoint, n-gram route,
margin, and GDN recurrence implementation fixed.

The experiment uses the 5e-5 fine-tuned AX Draft checkpoint on Apple M2
Ultra with MLX 0.32.4 and the Qwen 3.8 27B AXQ MXFP4 target. The four
regressions generate 128 greedy output tokens. The legacy shape-screening
binary uses bit 1 for FFN shapes, bit 2 for GDN inputs, bit 4 for
6,144-input projections, and bit 8 for remaining projections. A set
bit keeps the singleton reduction order through the invariant kernel.
The ordinary two-row profile uses bit 8 alone for the shapes on this
pack. Compare with both existing references. The probe runs canonical
singleton decoding under the explicit exact profile. The native
no-spec serving reference follows the separate serving arithmetic
controls.

| Invariant groups | Against serving | Against probe | Decode tok/s |
| --- | ---: | ---: | ---: |
| Remaining | 0/4 | 1/4 | 36.27 |
| GDN inputs and remaining | 3/4 | 4/4 | 34.32 |
| FFN, GDN inputs and remaining | 3/4 | 4/4 | 29.47 |
| All groups | 3/4 | 4/4 | 28.68 |

The same-binary audit on current code compares the first GDN layer at
each completed commit while emitted tokens still share a prefix, until
each tensor first differs. The added recurrent check reports its own
first mismatching position and number of checks. GDN inputs use the
invariant projection in the experimental arm. This keeps the 5,120-input,
48-, 96-, 16,384- and 16,480-output shapes eligible for the invariant
kernel in the batched-attention-output profile. The rest of that
profile stays fixed.

| Prompt | Baseline first conv divergence | Baseline first recurrent divergence | Baseline token divergence vs probe |
| --- | ---: | ---: | ---: |
| `hybrid-code-cursor` | 3 | 3 | 95 |
| `projection-code-1` | 3 | 3 | 114 |
| `projection-code-3` | 3 | 3 | 117 |
| `chat-reading-zh` | 6 | 7 | Match |

The three coding rows initially change 10 of 30,720 convolution values.
The recurrent state differs by 3,646, 7,929, and 384 of 786,432 values,
respectively, at the same prefix. With the invariant GDN input, all
three first-layer convolution and recurrent states remain identical
against the probe for 93, 95, and 96 commits, respectively, through
the 128-token cap. This intervention shows the input projection
schedule is material to the observed state drift. It does not prove
whole-model bitwise equivalence or equivalence to the serving direct
route. Layer range and QKV-versus-BA effects remain unisolated.

The fourth regression, `chat-reading-zh`, also preserves both local
state tensors across 114 commits. Its output matches the standalone
probe while still differing from the native serving reference at
token 23.

## Full prompt screen

The fine-tuned checkpoint with invariant GDN inputs was evaluated in
the unprofiled library probe, with 256 tokens for the 14 code prompts
and 128 tokens for the six chat prompts. The four-case screen prompted
this profile choice, so the full set includes the screening inputs.

| Cohort | Decode tok/s | Exact vs probe direct | Exact vs serving direct |
| --- | ---: | ---: | ---: |
| Coding | 34.70 | 14/14 | 14/14 |
| Chat | 32.19 | 4/6 | 4/6 |

The same-binary four-case audit reproduces the screening outputs, and
the full run removes every observed code mismatch for this checkpoint.
The invariant input route gives up 5.4% in the controlled legacy screen.
The exploratory projection change was removed after testing. The
new audit fields remain available under `--audit`. The full screen uses
the library probe timing boundary. It does not provide a new comparison
against the DFlash2 serving timer.

Ten focused AX Draft library tests pass. The release probe also
completed both audit lanes and all 20 unprofiled requests.

Claude Code Opus 5.5 xhigh, Antigravity, and AX Code Qwen 4 Max
reviewed the isolation design. Grok Build returned HTTP 402.

[Full inputs and native serving references](AX-DRAFT-SERVING.md).
[Fine-tuned checkpoint baseline](PAIR-RANKER-FINETUNE.md).
[Raw screening and audit receipts](gdn-input-invariance-runs.json).
