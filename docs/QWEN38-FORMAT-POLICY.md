# Qwen 3.8 AXQ formats and migration

Qwen 3.8 27B and Qwen 3.8 Flash Next target **MLX-backed AXQ MXFP4 and
MXFP8 packs with MTP sidecars**. Flash Next also supports the **affine
6-bit/group64 MTP pack** as the quality/size balance point (ADR-050,
2026-10-23, superseding the MX-only rule of ADR-039). Standalone affine 4-bit
and 8-bit packs and non-MTP catalog variants stay unsupported. Other model
families retain their existing support.

| Model | Current selector | Pinned MXFP4 MTP revision | Affine 6-bit MTP | MXFP8 MTP |
| --- | --- | --- | --- | --- |
| Qwen 3.8 27B | `qwen3.8-27b:axq`, `qwen3.8-27b:axq-mxfp4`, `qwen3.8-27b:mxfp4` | `b2c5354f779e430d0c1733143db848a72b71c16e` | Loader admits affine 6-bit/group64; no pinned catalog pack | Candidate via `qwen3.8-27b:mxfp8` or `qwen3.8-27b:axq-mxfp8` at `11d81dd63869cc80be5c541520071aa9192192b6` |
| Qwen 3.8 Flash Next | `qwen3.8-flash-next:axq`, `qwen3.8-flash-next:mxfp4` | `ff2a28485eb89bb60e8fe35dd6c65c51e63ee7b3` | `qwen3.8-flash-next:axq-6bit` at `3c1dd547d70cb7bf01dd0a89c41c400dde32ed39` (public; on 128 GB run with `--stream-experts off`) | Explicit local functional preview at `48b9aa5f002f29a9f8ab7cfe5c7185e342595b1b`. Catalog admission is pending. |

The generic AXQ selectors resolve to MXFP4 MTP. An explicitly named
unsupported format, such as `qwen3.8-flash-next:axq-4bit`, returns an error;
it does not silently select another precision. Existing cache files are left
intact.

MXFP4 and MXFP8 describe exported quantization modes, not affine integer
4-bit and 8-bit weights. Preserve per-tensor metadata: MXFP4 packs include
protected affine8 embeddings, routers or output heads, and full-precision
tensors. Those companions do not make the pack a standalone affine variant.
In particular, the pinned 27B config has a top-level affine default but
its decoder projection overrides are MXFP4. Do not relabel tensor modes.

The native loader admits MXFP4, MXFP8 (27B) and affine 6-bit/group64
projections for Flash Next and for Qwen 3.8 27B AX Quant packs identified by
their source-model metadata, and rejects other standalone affine widths.
Older Qwen models share the `qwen3_5` architecture, so architecture name
alone cannot identify the 27B format scope. Unknown Flash Next exporter
identities remain blocked. Experimental flags do not bypass this scope.

The Flash Next MXFP8 preview requires `AX_ENGINE_FLASH_NEXT_EXPERIMENTAL=1`
for local manifest validation and serving. It uses bounded MXFP8 n-gram
reads, mode-bound expert paging and the canonical singleton MTP verifier.
Auto selected paging on MacBook Pro M5 Max 128 GB. The short functional
control enabled `AX_MLX_FLASH_NEXT_SELECTED_EXPERTS=1` and used
`--prefill-chunk 1 --max-concurrent-requests 1`. See the
[Flash Next MXFP8 preview receipt](../benchmarks/results/qualification/2026-11-18-flash-next-mxfp8-preview/).

A Flash Next pack from a newer AX Quant exporter loads only when it declares
its weight layout. `axquant_manifest.json` must use `schema_version`
`axquant.artifact.v3` with `runtime.schema_version` `axquant.runtime.v2`, and
set `runtime.ax_engine.weight_sanitize` to `hf_norm_only`,
`weight_layout.norm_weights` to `raw_delta` and `weight_layout.conv1d_axes` to
`mlx`. The engine still checks the conv1d tensor shapes and the format scope
above. The declaration is the exporter's claim, not a numerical-parity
qualification. Each artifact version pairs with one runtime version: the
loader and `ax-engine-bench doctor` accept only artifact.v2 / runtime.v1 and
artifact.v3 / runtime.v2, and refuse any other combination.

Next to MXFP4 experts, protected projections are affine 8-bit at group size
32 (the output head may also use group size 64). A pack with 8-bit/group-64
attention stays refused. Admitting it needs, on that pack: MTP acceptance and
greedy quality within the MXFP4 baseline's run noise, decode throughput on
the Flash Next SKU (MacBook Pro M5 Max 128 GB), and the native-path checks
above.

MTP sidecar availability does not promote MTP to a product default. Use
`--mlx-mtp-policy required` for explicit MTP; the normal route remains a
necessary control. DFlash2 is a separate block drafter for greedy text on
Qwen 3.8 27B and Qwen 3.6 35B-A3B. It runs only when its own checkpoint is
already present, and it does not promote MTP or change this format scope.
See [DFlash2](mtp/README.md#dflash2). MTP-S, MTP-P and MTP-D require evidence
tied to each pack.
Receipts of one format do not qualify another: the MXFP4 release gates do
not qualify the 6-bit pack, and the September 6-bit receipts do not qualify
MXFP4 or MXFP8. New 27B and Flash Next qualification campaigns use
MacBook Pro M5 Max 128 GB. Mac mini M4 Pro 64 GB is the supported-tier
check for 27B.

The 27B MXFP8 Candidate has pack-bound native functional evidence on MacBook
Pro M5 Max 128 GB. The paired raw greedy probe diverged between direct decode
and required MTP. MXFP8 SKU qualification and MTP-S/P/D remain open. See the
[27B MXFP8 receipt](../benchmarks/results/qualification/2026-11-18-qwen38-27b-mxfp8-catalog/).
AX Quant owns conversion and pack publication.
