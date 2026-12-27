//! Environment-backed optimization flags for ax-engine-mlx fast paths.
//!
//! Each accessor reads its environment variable once per process and caches
//! the result in a `OnceLock`. Every flag is parsed by [`env_flag`] (opt-in)
//! or [`env_flag_default_on`] (kill switch): the value is parsed
//! case-insensitively after trimming ASCII whitespace and `1`, `true`, `yes`,
//! or `on` (any casing) engages the flag. Any other value (including unset)
//! leaves an opt-in flag disabled; a default-on flag stays enabled when unset
//! and must be killed with an explicit non-truthy value. Default-on accessors
//! document their kill-switch semantics at the accessor.
//!
//! The pattern intentionally mirrors DS4's `ds4_metal_get_*` shape-gated
//! pipeline cache: every fast path declares an explicit predicate, a documented
//! opt-in or kill switch, and an explicit fallback. Co-locating the env-var
//! names here gives a single grep target for "which optimization flags does the
//! runtime expose?" and matches the W1.3 / W2.a audit conventions.
//!
//! Qwen linear-MTP exact arithmetic is the one model-scoped exception: its
//! environment value is still cached, but production runners install a
//! thread-local selection derived from the loaded artifact capability.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// Maximum number of committed prompt transitions retained in the Qwen MTP
/// head cache. `0` means unlimited. Keeping this reader beside the other
/// process-cached fast-path knobs lets prefill capture and decode warmup share
/// one value instead of independently interpreting the environment.
pub(crate) fn mtp_warmup_cap() -> usize {
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("AX_MLX_MTP_WARMUP_CAP")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap_or(256)
    })
}

/// Optional fixed MTP proposal depth used for controlled admission trials.
/// Unset keeps the adaptive controller; positive values are clamped to the
/// model head's advertised maximum.
pub(crate) fn mtp_fixed_draft_depth() -> Option<usize> {
    static CACHED: OnceLock<Option<usize>> = OnceLock::new();
    *CACHED.get_or_init(|| parse_positive_usize_env("AX_MLX_MTP_FIXED_DRAFT_DEPTH"))
}

/// Opt-in acceptance-prefix depth control for the three-token throughput
/// profile after at least 32 observations at each of the first two draft
/// positions, with acceptance below 75% and 50% respectively. Partial
/// acceptance shrinks the next proposal to the accepted
/// prefix (at least one); a full window grows by one. Successful workloads
/// retain the existing controller. Explicit fixed depth takes precedence.
/// This does not enable MTP or alter target verification.
pub(crate) fn mtp_conservative_depth_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| env_flag("AX_MLX_MTP_CONSERVATIVE_DEPTH"))
}

/// `AX_MLX_MTP_DEPTH3_HYSTERESIS` — keep a three-token proposal window after
/// accepting its first two drafts. Also engaged by throughput MTP.
pub(crate) fn mtp_depth3_hysteresis_enabled() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    *ENV.get_or_init(|| env_flag("AX_MLX_MTP_DEPTH3_HYSTERESIS"))
        || qwen_linear_throughput_mtp_enabled()
}

/// `AX_MLX_MTP_DEPTH3_MISS_BACKOFF` — for a three-token Qwen head, start deep
/// and back off to two drafts only after a complete miss. Any accepted draft
/// restores depth three on the next cycle. Also engaged by throughput MTP.
pub(crate) fn mtp_depth3_miss_backoff_enabled() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    *ENV.get_or_init(|| env_flag("AX_MLX_MTP_DEPTH3_MISS_BACKOFF"))
        || qwen_linear_throughput_mtp_enabled()
}

/// Warm only the admitted Flash Next MTP payload on its open descriptor
/// before calling the existing mapped loader.
#[cfg(target_os = "macos")]
pub(crate) fn flash_next_mtp_sidecar_prefetch_enabled() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    *ENV.get_or_init(|| env_flag("AX_MLX_FLASH_NEXT_MTP_SIDECAR_PREFETCH"))
}

/// Process-level Flash Next numerics preset.
///
/// `Exact` is the shipped default and changes no switch. `Fast` opts into
/// the relaxed indexed QSA prefill path when
/// `AX_MLX_FLASH_NEXT_QSA_INDEXED_PREFILL` is unset. One process has one
/// preset: the indexed-prefill decision is cached on first read, so a later
/// install does not retier a process that has already resolved it.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u8)]
pub enum MlxNumericsPreset {
    /// Shipped switches. Indexed QSA prefill stays off unless the env opts in.
    #[default]
    Exact = 0,
    /// Opt into relaxed indexed QSA prefill unless the env sets that switch.
    Fast = 1,
}

static MLX_NUMERICS_PRESET: AtomicU8 = AtomicU8::new(MlxNumericsPreset::Exact as u8);

/// Install the process numerics preset. Safe to call again with the same
/// value. A different value after the indexed-prefill flag has been read
/// does not change that cached decision.
pub fn install_mlx_numerics_preset(preset: MlxNumericsPreset) {
    MLX_NUMERICS_PRESET.store(preset as u8, Ordering::Relaxed);
}

/// Preset installed for this process. `Exact` until [`install_mlx_numerics_preset`].
pub fn mlx_numerics_preset() -> MlxNumericsPreset {
    match MLX_NUMERICS_PRESET.load(Ordering::Relaxed) {
        1 => MlxNumericsPreset::Fast,
        _ => MlxNumericsPreset::Exact,
    }
}

/// `exact` or `fast`, for logs and `/v1/memory`.
pub fn mlx_numerics_preset_name() -> &'static str {
    mlx_numerics_name_of(mlx_numerics_preset())
}

/// Spelling of one preset. `/v1/memory` reports the installed value.
pub(crate) fn mlx_numerics_name_of(preset: MlxNumericsPreset) -> &'static str {
    match preset {
        MlxNumericsPreset::Exact => "exact",
        MlxNumericsPreset::Fast => "fast",
    }
}

/// Truthy flag spellings: `1`, `true`, `yes`, `on` (ASCII case-insensitive,
/// surrounding ASCII whitespace ignored). Every other value is falsy.
fn parse_bool_value(raw: &str) -> bool {
    let trimmed = raw.trim_ascii();
    trimmed.eq_ignore_ascii_case("1")
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
        || trimmed.eq_ignore_ascii_case("on")
}

/// Reader threads per Flash Next n-gram gather. 32 and 64 beat 16 by 2-5% of
/// cold TTFT on the M5 Max (random-read IOPS scale to about 32 threads);
/// `AX_FLASH_NEXT_NGRAM_READ_THREADS` overrides it, clamped to 1..=128, read once.
pub(crate) fn flash_next_ngram_read_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("AX_FLASH_NEXT_NGRAM_READ_THREADS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .map_or(32, |n| n.clamp(1, 128))
    })
}

/// Flash Next reads the next prefill chunk's n-gram rows while the current
/// chunk computes. Kill switch: `AX_FLASH_NEXT_NGRAM_PREFETCH=0`.
pub(crate) fn flash_next_ngram_prefetch_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("AX_FLASH_NEXT_NGRAM_PREFETCH"))
}

/// Flash Next submits the layers built so far to the GPU every this many
/// layers of a one-row decode step, without waiting, so the GPU computes the
/// early layers while the host builds the rest of the graph. The arrays and
/// what they compute are unchanged. **Default: every 3 layers.** M5 Max,
/// MXFP4 pack, 3 prompts x 2 at 64 tokens: 51.6 -> 57.0 tok/s, identical text;
/// cadences of 1, 3 and 6 layers measured 57.1 / 57.0 / 56.7.
/// `AX_FLASH_NEXT_EAGER_DISPATCH=0` keeps the single submit at the end of the
/// step; another number sets the cadence.
pub(crate) fn flash_next_eager_dispatch_layers() -> usize {
    static LAYERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LAYERS.get_or_init(|| {
        std::env::var("AX_FLASH_NEXT_EAGER_DISPATCH")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or(3)
    })
}

/// Flash Next concatenates the projections of one layer that read the same
/// input (GDN qkv, gate, decay and beta; MoE router and shared-expert gate;
/// MoE shared gate and up; attention q, k and v) along the output axis at
/// load, so a one-row decode step launches one quantized matmul per group.
/// Each output row of MLX's one-row quantized matmul is independent of the
/// other rows, so every member receives the bits of its own call.
/// **Default: on.** The fused copies add resident weight memory;
/// `AX_FLASH_NEXT_FUSE_PROJECTIONS=0` skips building them.
pub(crate) fn flash_next_fuse_projections_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("AX_FLASH_NEXT_FUSE_PROJECTIONS"))
}

/// Flash Next keeps the QSA K/V history as a sealed prefix plus a short tail
/// so a decode step copies only the tail. Kill switch:
/// `AX_FLASH_NEXT_KV_SEGMENTS=0`.
pub(crate) fn flash_next_kv_segments_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("AX_FLASH_NEXT_KV_SEGMENTS"))
}

/// Flash Next runs the singleton (one-row) GDN recurrence as two native pointwise
/// kernels that keep both MLX reductions, instead of the ~26-op portable
/// sequence; bit-identical to the portable recurrence (real-pack gate).
/// Kill switch: `AX_MLX_FLASH_NEXT_GDN_METAL=0`.
pub(crate) fn flash_next_gdn_metal_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("AX_MLX_FLASH_NEXT_GDN_METAL"))
}

/// Flash Next builds the QSA rotary cos/sin tables once per decode step
/// instead of once per layer and call. Kill switch:
/// `AX_FLASH_NEXT_ROPE_CACHE=0`.
pub(crate) fn flash_next_qsa_rope_cache_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("AX_FLASH_NEXT_ROPE_CACHE"))
}

/// Flash Next keeps the pooled QSA block keys in the index cache and pools
/// only newly completed blocks. Kill switch:
/// `AX_FLASH_NEXT_POOLED_CACHE=0`.
pub(crate) fn flash_next_qsa_pooled_cache_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("AX_FLASH_NEXT_POOLED_CACHE"))
}

/// Flash Next pre-reads the n-gram scales and biases planes into the OS page
/// cache after the model weights finish loading, so first-seen row gathers
/// need about one cold read instead of three. Running it earlier would let
/// the ~70 GB weight read evict the ~6 GB of aux planes again. Kill switch:
/// `AX_FLASH_NEXT_NGRAM_WARM_AUX=0`.
pub(crate) fn flash_next_ngram_warm_aux_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag_default_on("AX_FLASH_NEXT_NGRAM_WARM_AUX"))
}

/// Read `name` as an opt-in flag. Only the [`parse_bool_value`] truthy
/// spellings engage it; unset or any other value (including junk and empty)
/// is `false`.
pub(crate) fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|raw| parse_bool_value(&raw))
}

/// Read `name` as a default-on kill switch: unset is `true`; a set value is
/// parsed with the same [`parse_bool_value`] truthy set, so `0`, `false`,
/// `off`, `no`, empty, and junk values all disable the flag.
pub(crate) fn env_flag_default_on(name: &str) -> bool {
    std::env::var(name).map_or(true, |raw| parse_bool_value(&raw))
}

/// Opt-in per-request route evidence (`AX_MLX_ROUTE_EVIDENCE`).
/// Counters stay off unless the flag uses a truthy spelling.
pub(crate) fn route_evidence_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("AX_MLX_ROUTE_EVIDENCE"))
}

/// Opt-in value-priced prefix restore (`AX_MLX_PREFIX_RESTORE_VALUE`) and
/// semantic snapshot cut points (`AX_MLX_PREFIX_SEMANTIC_CUTS`) are resolved
/// in `ax-engine-core` so the request edge and the runner agree on them (the
/// edge skips hint construction when they are off).
///
/// The two switches carry different contracts. Restore value only chooses
/// among snapshots that already exist, so it must never change the text.
/// Semantic cuts change the prefill chunk partition — cut capture splits the
/// cold prefill, and the plan is part of the execution signature — so their
/// output equals a cold run under the same setting, not necessarily the
/// switch-off output.
pub(crate) fn prefix_restore_value_enabled() -> bool {
    ax_engine_core::prefix_features::restore_value_enabled()
}

pub(crate) fn prefix_semantic_cuts_enabled() -> bool {
    ax_engine_core::prefix_features::semantic_cuts_enabled()
}

/// Activation dtype policy for the Qwen hybrid (`qwen3_5`) runtime,
/// `AX_MLX_ACTIVATION_DTYPE`:
///
/// - `auto` (default, also unset): `float16` on GPUs before the Apple M3
///   generation, which have no native bfloat16 arithmetic (MLX converts per
///   op), `bfloat16` on every other or unknown GPU.
/// - `bfloat16`: the pack's native activation dtype.
/// - `float16`: run the activation stream and every non-quantized tensor
///   (norm weights, affine scales/biases, embeddings) in fp16. Quantized
///   payloads are untouched.
///
/// Evidence (2026-10-10, 27B MXFP4, `docs/performance/
/// qwen38-27b-pre-m3-prefill-2026-10-10.md`): on an M2 Ultra the per-op
/// prefill floor is 208 tok/s in bf16 and 279 tok/s in fp16, and stock
/// mlx_lm cast to fp16 prefilled 33% faster with identical greedy tokens.
/// On the M5 Max fp16 is +5% prefill and +6-8% MTP decode with identical
/// real-prompt tokens but early divergence on random-token prompts, so
/// native-bf16 hosts keep bf16 until a certification pass admits fp16
/// there. Resolved once per process; invalid values keep `bfloat16`.
pub(crate) fn activation_dtype() -> mlx_sys::MlxDtype {
    static CACHED: OnceLock<mlx_sys::MlxDtype> = OnceLock::new();
    *CACHED.get_or_init(|| {
        activation_dtype_for(
            std::env::var("AX_MLX_ACTIVATION_DTYPE").ok().as_deref(),
            || mlx_sys::gpu_device_architecture().ok(),
        )
    })
}

/// Whether the activation-dtype policy applies to `model_family`: the Qwen
/// hybrid families whose runtime graph is dtype-agnostic end to end (every
/// custom kernel templates on the activation dtype or falls back to MLX
/// ops) and whose non-quantized tensors `weights.rs` casts to match. Every
/// other family keeps bf16 regardless of the host.
pub(crate) fn activation_dtype_policy_applies(model_family: &str) -> bool {
    matches!(
        model_family.to_ascii_lowercase().as_str(),
        "qwen3_5" | "qwen3_next"
    )
}

/// [`activation_dtype`] for one model family: the policy dtype where it
/// applies, bf16 everywhere else.
pub(crate) fn activation_dtype_for_family(model_family: &str) -> mlx_sys::MlxDtype {
    if activation_dtype_policy_applies(model_family) {
        activation_dtype()
    } else {
        mlx_sys::MlxDtype::Bfloat16
    }
}

/// Pure policy behind [`activation_dtype`]. `architecture` is consulted only
/// for `auto`; MLX names Apple GPUs `applegpu_g<gen>[size]` (M1 = 13,
/// M2 = 14, M3 = 15, M4 = 16, M5 = 17) and generations below 15 lack native
/// bfloat16.
pub(crate) fn activation_dtype_for(
    requested: Option<&str>,
    architecture: impl FnOnce() -> Option<String>,
) -> mlx_sys::MlxDtype {
    match requested
        .map(|raw| raw.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("float16" | "fp16" | "f16" | "half") => mlx_sys::MlxDtype::Float16,
        Some("bfloat16" | "bf16") => mlx_sys::MlxDtype::Bfloat16,
        Some("auto") | None => {
            if gpu_lacks_native_bf16(architecture) {
                mlx_sys::MlxDtype::Float16
            } else {
                mlx_sys::MlxDtype::Bfloat16
            }
        }
        _ => mlx_sys::MlxDtype::Bfloat16,
    }
}

/// Whether the GPU is an Apple generation below 15 (M1/M2), which has no
/// native bfloat16 arithmetic. Unknown architectures count as native so
/// the bf16 path stays the fallback.
pub(crate) fn gpu_lacks_native_bf16(architecture: impl FnOnce() -> Option<String>) -> bool {
    architecture()
        .is_some_and(|arch| gpu_generation(&arch).is_some_and(|generation| generation < 15))
}

/// Parse the generation number out of an MLX GPU architecture string such
/// as `applegpu_g14d` (`Some(14)`); `None` when it has no `g<digits>` tag.
/// The trailing letter is the die size, and base dies end in `g` too
/// (`applegpu_g13g` is M1), so take the first `g` followed by a digit.
pub(crate) fn gpu_generation(architecture: &str) -> Option<u32> {
    let start = architecture
        .match_indices('g')
        .map(|(index, _)| index + 1)
        .find(|&index| architecture[index..].starts_with(|c: char| c.is_ascii_digit()))?;
    let digits: String = architecture[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok()
}

fn parse_positive_usize_env(var: &str) -> Option<usize> {
    let raw = std::env::var(var).ok()?;
    let n: usize = raw.trim().parse().ok()?;
    (n > 0).then_some(n)
}

fn parse_nonnegative_f32_env(var: &str) -> Option<f32> {
    let raw = std::env::var(var).ok()?;
    parse_nonnegative_f32(&raw)
}

fn parse_nonnegative_f32(raw: &str) -> Option<f32> {
    let value: f32 = raw.trim().parse().ok()?;
    (value.is_finite() && value >= 0.0).then_some(value)
}

macro_rules! env_flag {
    ($(#[$meta:meta])* pub $fn_name:ident, $env_var:literal) => {
        $(#[$meta])*
        pub fn $fn_name() -> bool {
            static CACHED: OnceLock<bool> = OnceLock::new();
            *CACHED.get_or_init(|| env_flag($env_var))
        }
    };
    ($(#[$meta:meta])* $fn_name:ident, $env_var:literal) => {
        $(#[$meta])*
        pub(crate) fn $fn_name() -> bool {
            static CACHED: OnceLock<bool> = OnceLock::new();
            *CACHED.get_or_init(|| env_flag($env_var))
        }
    };
}

/// Default-on counterpart of `env_flag!`. Production code uses this for fast
/// paths that should run by default but need a documented kill switch
/// reachable via env var (e.g. `AX_MLX_PREFILL_FFN_COMPILE_SWIGLU=0`).
macro_rules! env_flag_default_on {
    ($(#[$meta:meta])* pub $fn_name:ident, $env_var:literal) => {
        $(#[$meta])*
        pub fn $fn_name() -> bool {
            static CACHED: OnceLock<bool> = OnceLock::new();
            *CACHED.get_or_init(|| env_flag_default_on($env_var))
        }
    };
    ($(#[$meta:meta])* $fn_name:ident, $env_var:literal) => {
        $(#[$meta])*
        pub(crate) fn $fn_name() -> bool {
            static CACHED: OnceLock<bool> = OnceLock::new();
            *CACHED.get_or_init(|| env_flag_default_on($env_var))
        }
    };
}

env_flag!(
    /// The process-wide `AX_NO_SPEC` switch disables n-gram acceleration and
    /// model-based speculation. Session preflight and runner activation share
    /// its cached value. Truthy values follow the module-level parser contract.
    pub ngram_acceleration_disabled,
    "AX_NO_SPEC"
);

env_flag!(
    /// Opt-in page-aligned no-cache reads for the resident Flash Next MXFP4 trunk.
    flash_next_aligned_nocache,
    "AX_MLX_FLASH_NEXT_ALIGNED_NOCACHE"
);

/// Override the resident Flash Next buffered reader. An unset value or `auto`
/// uses the measured serving profile. Explicit off retains the mapped reader.
pub(crate) fn flash_next_aligned_buffered_override() -> Option<bool> {
    static ENV: OnceLock<Option<bool>> = OnceLock::new();
    *ENV.get_or_init(|| {
        std::env::var_os("AX_MLX_FLASH_NEXT_ALIGNED_BUFFERED")
            .as_deref()
            .and_then(parse_flash_next_aligned_buffered)
    })
}

fn parse_flash_next_aligned_buffered(raw: &std::ffi::OsStr) -> Option<bool> {
    let Some(value) = raw.to_str() else {
        return Some(false);
    };
    if value.trim().eq_ignore_ascii_case("auto") {
        return None;
    }
    Some(parse_bool_value(value))
}

#[test]
fn flash_next_aligned_buffered_override_distinguishes_auto_from_off() {
    use std::ffi::OsStr;

    for (value, expected) in [
        ("0", Some(false)),
        ("false", Some(false)),
        ("1", Some(true)),
        ("on", Some(true)),
        (" auto ", None),
        ("unknown", Some(false)),
    ] {
        assert_eq!(
            parse_flash_next_aligned_buffered(OsStr::new(value)),
            expected
        );
    }
}

/// Whether `AX_MLX_SKIP_MTP_SIDECAR` disables loading `mtp.safetensors`.
pub fn mtp_sidecar_loading_disabled() -> bool {
    env_flag("AX_MLX_SKIP_MTP_SIDECAR")
}

env_flag!(
    /// `AX_MLX_SKIP_DECODE_ROUTE_TELEMETRY` — on pure single-token decode
    /// steps, skip appending the large crossover-decision map (profile
    /// counters, layout telemetry, ngram/MTP counters). Prefill / multi-token
    /// steps and the first request still get full route metadata. Opt-in for
    /// competitive single-stream decode (M5 Max Qwen3.5-9B SSE).
    skip_decode_route_telemetry,
    "AX_MLX_SKIP_DECODE_ROUTE_TELEMETRY"
);

env_flag_default_on!(
    /// `AX_MLX_DECODE_SAMPLING_GPU_TOPK` — route exact top-k sampling through
    /// MLX `argpartition_axis` and gather only the top-k full-domain
    /// probabilities back to CPU.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_DECODE_SAMPLING_GPU_TOPK=0`).
    decode_sampling_gpu_topk_enabled,
    "AX_MLX_DECODE_SAMPLING_GPU_TOPK"
);

env_flag_default_on!(
    /// `AX_THINK_SOFT_CLOSE` — rank-based think soft-close: while inside an
    /// open think block and within the soft window ahead of the answer
    /// reserve / think cap, materialize logits and emit the think-close
    /// token early when it ranks in the model's own top-3 (ds4-style soft
    /// close, ds4_eval.c soft_limit_think_close_rank).
    ///
    /// **Default: ON** (kill-switch via `AX_THINK_SOFT_CLOSE=0`).
    think_soft_close_enabled,
    "AX_THINK_SOFT_CLOSE"
);

env_flag!(
    /// `AX_MLX_BATCHED_PREFILL` — route eligible cold text prefill items
    /// through one padded batched forward per planned cohort
    /// (`ax_engine_core::prefill_cohort` drives the grouping; the model must
    /// pass `model::supports_batched_prefill`). **Default: OFF** —
    /// experimental: parity with the sequential path is tolerance-verified,
    /// not byte-exact certified (padded batching changes reduction shapes).
    pub batched_prefill_enabled,
    "AX_MLX_BATCHED_PREFILL"
);

/// `AX_MLX_BATCHED_PREFILL_TOKENS` — override the padded-token admission
/// budget (`rows * max_len` cap) for one batched prefill cohort. Unset uses
/// `ax_engine_core::prefill_cohort::default_padded_token_budget` over the
/// session prefill chunk and the rows cap. `0` disables the cap.
pub(crate) fn batched_prefill_token_budget_override() -> Option<u32> {
    static CACHED: OnceLock<Option<u32>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("AX_MLX_BATCHED_PREFILL_TOKENS")
            .ok()
            .and_then(|raw| raw.trim().parse().ok())
    })
}

/// `AX_MLX_MTP_VERIFY_SUBMIT_LAYERS` — submit the speculative verify graph to
/// the GPU every N transformer layers instead of only at the end of the build.
///
/// **Default: 0 (off).** Set to a positive layer interval to enable.
///
/// The verify forward is the one decode graph with no double buffer: the host
/// builds every layer, then blocks in `eval`. On a dense model that build is a
/// small share of a step, because the step itself is long — it streams every
/// weight. On a sparse-expert model it is not: the step reads only the routed
/// experts and is several times shorter, so the same absolute build cost
/// becomes ~40% of a step, paid with the GPU idle. Measured on Qwen3.6-35B-A3B
/// AXQ (`df-macbookpro-m5`, AX Engine 6.14.0): 4.1 ms of build against a
/// 10.4 ms eval, on every speculative step.
///
/// Submitting each chunk with `async_eval` lets the GPU start the early layers
/// while the host still builds the later ones — the same overlap idea as
/// cache-only prefill chunks, but mid-loop submits only the residual
/// `hidden` (not the full cache-ref set). Side-output K/V and linear-attn
/// state are materialised by the caller's terminal eval; re-submitting them
/// every chunk causes MoE gather_qmm backpressure.
///
/// Exactness-preserving: `async_eval` schedules an already-built graph and
/// changes no operand, shape, or reduction order. Only the synchronisation
/// point moves.
///
/// **Buffer caps:** MLX charges a `gather_qmm`'s full expert stack against
/// `MLX_MAX_MB_PER_BUFFER`, so a too-low cap can split every MoE layer into
/// its own command buffer and blunt the overlap (see
/// `docs/performance/gather-qmm-async-serialization.md`). Do **not** raise
/// the cap solely to improve the speculative/direct A/B ratio on Qwen3.6
/// MoE: raising it lifts direct decode as well (and can regress prefill on
/// the `qwen3_5` family, which is why auto buffer caps exclude that family).
/// Measure absolute tok/s with the product buffer policy you already ship.
///
/// Measured sweet spot on 35B-A3B AXQ: interval **8** (default remains off).
pub(crate) fn mtp_verify_submit_layer_interval() -> usize {
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("AX_MLX_MTP_VERIFY_SUBMIT_LAYERS")
            .ok()
            .and_then(|raw| raw.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// Resolve the chunked-submit interval for one forward build.
///
/// Single-position builds return `0`: a `seq == 1` decode step is the direct
/// pipeline's, and that path already double-buffers. An interval at or beyond
/// the layer count also returns `0` — the sole submit it would schedule is the
/// caller's own terminating `eval`, so it is pure overhead.
pub(crate) fn verify_submit_interval_for_build(
    seq: usize,
    layer_count: usize,
    configured: usize,
    model_family: &str,
) -> usize {
    // Depth-1 Qwen linear verify is S=2..4. Mid-loop async_eval of `hidden`
    // is a win on long prefill-shaped graphs (35B-A3B interval 8) and pure
    // overhead on the short teacher-forced step when stacked on
    // AX_MLX_PIPELINE_GRANULARITY=layer. The widened throughput window only
    // applies to the Qwen linear families; other families keep the certified
    // S=2..=4 short-verify band.
    if seq
        <= qwen_linear_mtp_max_verify_seq_for_family(
            qwen_linear_throughput_mtp_enabled(),
            qwen_linear_throughput_mtp_depth(),
            qwen_linear_throughput_family(model_family),
        ) as usize
        || configured == 0
        || configured >= layer_count
    {
        return 0;
    }
    configured
}

/// Default mid-loop submit stride for exact S=2..=4 verify when
/// `AX_MLX_MTP_VERIFY_SUBMIT_LAYERS` is unset.
///
/// Skipping every layer-boundary hint (`pipelinenohint`) left the GPU idle
/// during the 64-layer encode. Per-layer `PIPELINE=layer` on this short
/// graph is the other extreme. Four layers is the middle: MLX can fuse a
/// small chunk while host encode of the next chunk overlaps GPU.
///
/// Measured `bf56ee6b` used interval 8 instead of per-layer hints and
/// washed (verify_forward 2.907s vs 2.819s). Production stays on per-layer
/// PIPELINE; this helper remains for the unit contract.
#[cfg(test)]
pub(crate) const EXACT_SHORT_VERIFY_SUBMIT_DEFAULT: usize = 4;

/// Submit interval for exact Qwen linear MTP verify (`seq` 2..=4).
///
/// Official `AX_MLX_MTP_VERIFY_SUBMIT_LAYERS=8` is ignored by
/// [`verify_submit_interval_for_build`] on these lengths because it used to
/// *stack* on `PIPELINE=layer`. This helper uses the configured interval
/// *instead of* per-layer hints. Unset configured falls back to
/// [`EXACT_SHORT_VERIFY_SUBMIT_DEFAULT`].
#[cfg(test)]
pub(crate) fn exact_short_verify_submit_interval(
    seq: usize,
    layer_count: usize,
    configured: usize,
) -> usize {
    if !(2..=4).contains(&seq) || layer_count == 0 {
        return 0;
    }
    let n = if configured == 0 {
        EXACT_SHORT_VERIFY_SUBMIT_DEFAULT
    } else {
        configured
    };
    if n >= layer_count { 0 } else { n }
}

/// `AX_MLX_BATCHED_PREFILL_ROWS` — cap on rows per batched prefill cohort.
/// Default 8; `0` disables the cap.
pub(crate) fn batched_prefill_max_rows() -> u32 {
    static CACHED: OnceLock<u32> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("AX_MLX_BATCHED_PREFILL_ROWS")
            .ok()
            .and_then(|raw| raw.trim().parse().ok())
            .unwrap_or(8)
    })
}

env_flag_default_on!(
    /// `AX_MLX_LOAD_KERNEL_WARMUP` — at model load, compile the custom
    /// Metal kernel specializations the first request would otherwise
    /// hit (the linear-attention gated-delta + conv1d family, and the
    /// Flash Next QSA prefill block-key kernel) so the lazy
    /// MSL→pipeline compile does not land inside the first request's
    /// latency. Best-effort: warm-up failure logs a warning and the
    /// model still loads.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_LOAD_KERNEL_WARMUP=0`).
    pub load_kernel_warmup_enabled,
    "AX_MLX_LOAD_KERNEL_WARMUP"
);

env_flag_default_on!(
    /// `AX_MLX_GEMMA4_ASSISTANT_MTP_COALESCED_VERIFY` — coalesce independent
    /// greedy Gemma 4 assistant-MTP verify graphs into one MLX completion
    /// barrier. The route stays row-exact: every request retains its own
    /// batch=1 graph, KV cache, acceptance decision, and assistant draft.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_GEMMA4_ASSISTANT_MTP_COALESCED_VERIFY=0`). The production route
    /// is fail-closed and only admits exact-greedy assistant-only drafts.
    gemma4_assistant_mtp_coalesced_verify_enabled,
    "AX_MLX_GEMMA4_ASSISTANT_MTP_COALESCED_VERIFY"
);

env_flag_default_on!(
    /// `AX_MLX_GEMMA4_ASSISTANT_MTP_SEQUENTIAL_ORACLE` — under temperature 0,
    /// re-verify Gemma assistant drafts with singleton production forwards so
    /// accepted tokens match MTP-off greedy (multi-token teacher-forced argmax
    /// can disagree on shared-KV / sliding-window / softcap paths).
    ///
    /// **Default: ON** for exactness. Kill-switch via
    /// `AX_MLX_GEMMA4_ASSISTANT_MTP_SEQUENTIAL_ORACLE=0` restores multi-token
    /// verify (faster; formal pilots must re-check exactness before claiming
    /// Tier 2). Coalesced greedy verify still uses the sequential oracle when
    /// this flag is on.
    gemma4_assistant_mtp_sequential_oracle_enabled,
    "AX_MLX_GEMMA4_ASSISTANT_MTP_SEQUENTIAL_ORACLE"
);

env_flag_default_on!(
    /// `AX_MLX_GEMMA4_ASSISTANT_MTP_CYCLE_GUARD` — under formal multi-token
    /// verify (`SEQUENTIAL_ORACLE=0`), force the pure-direct sequential oracle
    /// when the pending draft continues an established repetition cycle at the
    /// committed history tail. Cycle-continuation false accepts were the
    /// dominant formal Tier 2 divergence mode (teacher-forced multi-token
    /// matching a loop draft while sequential greedy would break the cycle).
    ///
    /// **Default: ON** (exactness-preserving: only routes *more* steps to the
    /// sequential oracle, never fewer). Kill-switch via
    /// `AX_MLX_GEMMA4_ASSISTANT_MTP_CYCLE_GUARD=0` for ablations.
    gemma4_assistant_mtp_cycle_guard_enabled,
    "AX_MLX_GEMMA4_ASSISTANT_MTP_CYCLE_GUARD"
);

env_flag_default_on!(
    /// `AX_MLX_GEMMA4_ASSISTANT_MTP_SENSITIVE_F32` — use f32 long-context
    /// attention for the numerically sensitive middle-upper layer band of a
    /// dense Gemma assistant-MTP verifier while retaining the BF16 fold on the
    /// remaining layers.
    ///
    /// **Default: ON.** Four-prompt differential testing on immutable 12B and
    /// 31B packs found that all-BF16 cache drift can flip long-context near
    /// ties. The selective band restores direct-token identity without the
    /// full-f32 verifier cost. The kill-switch is diagnostic only.
    gemma4_assistant_mtp_sensitive_f32_enabled,
    "AX_MLX_GEMMA4_ASSISTANT_MTP_SENSITIVE_F32"
);

env_flag!(
    /// `AX_MLX_GEMMA4_ASSISTANT_MTP_EARLY_GEN_PURE_DIRECT` — experimental:
    /// under formal multi-token verify (`SEQUENTIAL_ORACLE=0`), force the
    /// pure-direct sequential path for the first N generated tokens (see
    /// `GEMMA_MT_EARLY_GEN_PURE_DIRECT_TOKENS`).
    ///
    /// **Default: OFF.** This diagnostic switch changes only the early
    /// verification windows. Later multi-token windows still require
    /// their own exactness evidence.
    gemma4_assistant_mtp_early_gen_pure_direct_enabled,
    "AX_MLX_GEMMA4_ASSISTANT_MTP_EARLY_GEN_PURE_DIRECT"
);

env_flag_default_on!(
    /// `AX_MLX_DECODE_MTP_TARGET_PROB_WORKSPACE` — reuse request-local CPU
    /// buffers while building/extracting MTP target probabilities.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_DECODE_MTP_TARGET_PROB_WORKSPACE=0`).
    decode_mtp_target_prob_workspace_enabled,
    "AX_MLX_DECODE_MTP_TARGET_PROB_WORKSPACE"
);

env_flag_default_on!(
    /// `AX_MLX_PREFILL_FFN_COMPILE_SWIGLU` — Qwen3 / GLM / shared-expert
    /// SwiGLU compile fusion (W1 spike K of fusion PRD).
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_PREFILL_FFN_COMPILE_SWIGLU=0`).
    ///
    /// Routes `silu(gate) * up` chains in Qwen 3 dense FFN, Qwen MoE routed
    /// experts, the shared expert path, and any future SwiGLU consumer through
    /// a compiled closure with the same `MlxClosure::try_apply` fail-closed
    /// contract used by the embedding compile cache.
    prefill_ffn_compile_swiglu_enabled,
    "AX_MLX_PREFILL_FFN_COMPILE_SWIGLU"
);

env_flag_default_on!(
    /// `AX_MLX_PACK_QKV_PROJECTIONS` — materialize split dense-attention Q/K/V
    /// projections into one packed projection at load time.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_PACK_QKV_PROJECTIONS=0`).
    ///
    /// Mirrors the dense FFN gate/up packing contract: when Q/K/V quantization
    /// metadata is compatible, the loader materializes the concatenated weight
    /// before the forward path consumes it. Unsupported shapes fall back to the
    /// split-projection path in `weights.rs`.
    dense_attention_qkv_packing_enabled,
    "AX_MLX_PACK_QKV_PROJECTIONS"
);

env_flag_default_on!(
    /// `AX_MLX_PACK_DENSE_FFN_GATE_UP` — materialize dense FFN gate/up
    /// projections into one packed projection at load time.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_PACK_DENSE_FFN_GATE_UP=0`).
    ///
    /// Collapses the dense FFN gate and up matmuls into one quantized matmul
    /// plus a last-dim slice when the artifact ships split projections, the
    /// quantization metadata is compatible, and the family runtime consumes
    /// the packed route. Qwen runtimes intentionally keep split projections.
    dense_ffn_gate_up_packing_enabled,
    "AX_MLX_PACK_DENSE_FFN_GATE_UP"
);

env_flag_default_on!(
    /// `AX_MLX_GEGLU_MUL_METAL` — route split Gemma-family GEGLU
    /// `gelu_approx(gate) * up` through a custom MLX Metal elementwise node.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_GEGLU_MUL_METAL=0`).
    ///
    /// This covers MoE expert paths where gate/up projections are already
    /// materialized as separate tensors. Packed dense FFN layers use the
    /// narrower packed GEGLU kernel below. The split Metal kernel is not
    /// bit-exact against `gelu_approx_mul` (the kill path), so `=0` is a
    /// numerics-tier token.
    geglu_mul_metal_enabled,
    "AX_MLX_GEGLU_MUL_METAL"
);

env_flag_default_on!(
    /// `AX_MLX_DENSE_GEGLU_PACKED_METAL` — route packed dense Gemma-family
    /// GEGLU activation through a custom MLX Metal elementwise kernel.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_DENSE_GEGLU_PACKED_METAL=0`).
    ///
    /// This is narrower than the unstable `MlxClosure::compile` GeGLU path
    /// and narrower than the whole-FFN C++ shim: it only fuses the packed
    /// gate/up split plus `gelu_approx(gate) * up` activation into one lazy MLX
    /// graph node. Quantized gate/up and down matmuls remain the normal MLX
    /// operations, preserving profiling and avoiding the decode regression
    /// observed with the whole-FFN direct shim. The kill path is bit-exact
    /// with this kernel (`packed_geglu_metal_matches_direct_geglu_for_bf16_packed_gate_up`),
    /// so `=0` adds no numerics-tier token.
    dense_geglu_packed_metal_enabled,
    "AX_MLX_DENSE_GEGLU_PACKED_METAL"
);

env_flag_default_on!(
    /// `AX_MLX_DENSE_SWIGLU_PACKED_METAL` — route packed dense Qwen-family
    /// SwiGLU activation through a custom MLX Metal elementwise kernel.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_DENSE_SWIGLU_PACKED_METAL=0`).
    ///
    /// Mirrors the packed GEGLU fast path for dense FFN layers that already
    /// materialize gate/up as one projection. The Metal node fuses the last-dim
    /// split plus `silu(gate) * up`; unsupported shapes fall back to the existing
    /// compiled-closure / imperative SwiGLU path. Low-precision rows already
    /// call `silu_mul`, which is bit-exact. The f32 kernel is not
    /// (`packed_swiglu_metal_matches_direct_swiglu_for_bf16_packed_gate_up`
    /// only bounds the error), so `=0` is a numerics-tier token.
    dense_swiglu_packed_metal_enabled,
    "AX_MLX_DENSE_SWIGLU_PACKED_METAL"
);

env_flag_default_on!(
    /// `AX_MLX_QWEN_DENSE_FFN_GATE_UP_MATVEC_METAL` — decode-only Qwen dense
    /// FFN gate/up affine-quantized SwiGLU Metal kernel.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_QWEN_DENSE_FFN_GATE_UP_MATVEC_METAL=0`).
    ///
    /// On M5 Max Qwen3.5-9B-MLX-4bit, this path with the split-FFN compile
    /// short-circuit below measures ~110–111 tok/s pure decode vs ~107 when the
    /// host-side compiled split-FFN graph wins the race and skips the kernel.
    /// Model-specific shapes that regress, and otherwise unsupported shapes,
    /// fall back to two MLX quantized matmuls + SwiGLU.
    qwen_dense_ffn_gate_up_matvec_metal_enabled,
    "AX_MLX_QWEN_DENSE_FFN_GATE_UP_MATVEC_METAL"
);

const QWEN_LINEAR_MTP_EXACT_ENV: &str = "AX_MLX_QWEN_LINEAR_MTP_EXACT";

/// How the Qwen linear-MTP exact arithmetic profile was selected.
///
/// The route code is emitted by `MlxRunner` so benchmark artifacts distinguish
/// the production auto-capability path from an explicit operator override.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum QwenLinearMtpExactSelection {
    /// The loaded model does not satisfy the runtime's exact-profile contract.
    Ineligible,
    /// The model satisfies the runtime contract and the environment is unset.
    Auto,
    /// The model satisfies the contract and the operator explicitly enabled it.
    ExplicitEnabled,
    /// The operator explicitly disabled the profile.
    ExplicitDisabled,
}

impl QwenLinearMtpExactSelection {
    pub(crate) fn route_code(self) -> u32 {
        match self {
            Self::Ineligible => 0,
            Self::Auto => 1,
            Self::ExplicitEnabled => 2,
            Self::ExplicitDisabled => 3,
        }
    }
}

pub(crate) fn qwen_linear_mtp_exact_env_override() -> Option<bool> {
    static CACHED: OnceLock<Option<bool>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var(QWEN_LINEAR_MTP_EXACT_ENV)
            .ok()
            .map(|raw| parse_bool_value(&raw))
    })
}

pub(crate) fn resolve_qwen_linear_mtp_exact_with_override(
    model_eligible: bool,
    explicit: Option<bool>,
) -> (bool, QwenLinearMtpExactSelection) {
    if !model_eligible {
        return (false, QwenLinearMtpExactSelection::Ineligible);
    }
    match explicit {
        Some(true) => (true, QwenLinearMtpExactSelection::ExplicitEnabled),
        Some(false) => (false, QwenLinearMtpExactSelection::ExplicitDisabled),
        None => (true, QwenLinearMtpExactSelection::Auto),
    }
}

/// Resolve the per-model Qwen linear-MTP exact profile.
///
/// A truthy environment value records an explicit selection but cannot bypass
/// the model capability gate. A falsy or malformed value is a kill switch.
/// When the environment is unset, certified models select the profile
/// automatically.
pub(crate) fn resolve_qwen_linear_mtp_exact(
    model_eligible: bool,
) -> (bool, QwenLinearMtpExactSelection) {
    resolve_qwen_linear_mtp_exact_with_override(
        model_eligible,
        qwen_linear_mtp_exact_env_override(),
    )
}

thread_local! {
    /// Runner-scoped selection. `None` preserves the legacy explicit-env
    /// behavior for standalone probes that call model functions directly.
    static QWEN_LINEAR_MTP_EXACT_SCOPE: Cell<Option<bool>> = const { Cell::new(None) };
    /// Runner-scoped marker for an oMLX-style relaxed target verifier. This is
    /// deliberately separate from the singleton-exact arithmetic profile:
    /// verify-only fused preprocessing/native causal SDPA are safe here, while
    /// row-exact projection and residual routes must remain disabled.
    static QWEN_LINEAR_MTP_TARGET_VERIFY_SCOPE: Cell<bool> = const { Cell::new(false) };
    /// Runner-scoped marker for one relaxed Qwen MTP request call. Unlike the
    /// target-forward marker, this remains active during the matching cold
    /// prefill, drafting, and accepted-history refold, but is disabled for
    /// ordinary/direct sessions.
    static QWEN_LINEAR_MTP_RELAXED_SESSION_SCOPE: Cell<bool> = const { Cell::new(false) };
    /// Graph-construction marker for the whole Qwen target-verifier closure.
    /// Nested per-layer closures and eager/async submit hints must stay out of
    /// an enclosing `mlx_compile` trace, while arithmetic fast paths remain
    /// available to the traced body.
    static QWEN_LINEAR_MTP_WHOLE_VERIFY_TRACE_SCOPE: Cell<bool> = const { Cell::new(false) };
}

/// Restores the previous thread-local exact-profile selection on drop.
#[must_use]
pub(crate) struct QwenLinearMtpExactScope {
    previous: Option<bool>,
}

impl Drop for QwenLinearMtpExactScope {
    fn drop(&mut self) {
        QWEN_LINEAR_MTP_EXACT_SCOPE.with(|current| current.set(self.previous));
    }
}

/// Select the exact arithmetic profile for one model-runner call.
///
/// MLX graph construction is synchronous on the runner thread, so a scoped
/// thread-local keeps concurrent resident models isolated without mutating
/// process-wide environment state.
pub(crate) fn scoped_qwen_linear_mtp_exact(enabled: bool) -> QwenLinearMtpExactScope {
    let previous = QWEN_LINEAR_MTP_EXACT_SCOPE.with(|current| {
        let previous = current.get();
        current.set(Some(enabled));
        previous
    });
    QwenLinearMtpExactScope { previous }
}

/// Whether the current model call uses the Qwen linear-attention exact
/// speculative-verifier arithmetic contract.
///
/// Production runners install a per-model scope. Standalone diagnostic probes
/// that do not install a scope retain the historical
/// `AX_MLX_QWEN_LINEAR_MTP_EXACT=1` opt-in behavior.
pub(crate) fn qwen_linear_mtp_exact_enabled() -> bool {
    QWEN_LINEAR_MTP_EXACT_SCOPE.with(|current| {
        current
            .get()
            .unwrap_or_else(|| qwen_linear_mtp_exact_env_override().unwrap_or(false))
    })
}

/// Restores the previous relaxed target-verifier marker on drop.
#[must_use]
pub(crate) struct QwenLinearMtpTargetVerifyScope {
    previous: bool,
}

impl Drop for QwenLinearMtpTargetVerifyScope {
    fn drop(&mut self) {
        QWEN_LINEAR_MTP_TARGET_VERIFY_SCOPE.with(|current| current.set(self.previous));
    }
}

/// Mark one target-model forward as a short Qwen linear-MTP verifier.
pub(crate) fn scoped_qwen_linear_mtp_target_verify(
    enabled: bool,
) -> QwenLinearMtpTargetVerifyScope {
    let previous = QWEN_LINEAR_MTP_TARGET_VERIFY_SCOPE.with(|current| {
        let previous = current.get();
        current.set(enabled);
        previous
    });
    QwenLinearMtpTargetVerifyScope { previous }
}

/// Whether verify-only fast kernels may use their multi-token forms.
///
/// The exact profile historically implied this permission. Relaxed target
/// verification now carries it independently so turning row-exact arithmetic
/// off does not accidentally restore full-history f32 casts, array masks, and
/// portable GDN preprocessing.
pub(crate) fn qwen_linear_mtp_verify_fast_kernels_enabled() -> bool {
    qwen_linear_mtp_exact_enabled()
        || QWEN_LINEAR_MTP_TARGET_VERIFY_SCOPE.with(|current| current.get())
}

/// Whether the current model call is the relaxed Qwen linear-MTP target
/// verifier rather than ordinary prefill/decode or row-exact replay.
pub(crate) fn qwen_linear_mtp_target_verify_enabled() -> bool {
    QWEN_LINEAR_MTP_TARGET_VERIFY_SCOPE.with(|current| current.get())
}

env_flag_default_on!(
    /// `AX_MLX_NAX_VERIFY_NATIVE_SDPA` — on M5 or later (NAX active, linked MLX
    /// >= 0.32.5 so `sdpa_split` exists), a relaxed
    /// target verify (DFlash2, relaxed MTP) skips the per-row singleton SDPA
    /// fold and hands the whole 2..8-row window to MLX's native SDPA, which
    /// routes it to the NAX `sdpa_split` kernel. The fold exists only to keep
    /// singleton-decode reduction identity; the relaxed verifier does not
    /// promise that identity. Exact profiles and M3/M4 keep the fold.
    nax_verify_native_sdpa_env,
    "AX_MLX_NAX_VERIFY_NATIVE_SDPA"
);

/// True when this forward may give multi-row verify attention to MLX whole.
pub(crate) fn nax_verify_native_sdpa_active() -> bool {
    qwen_linear_mtp_target_verify_enabled()
        && !qwen_linear_mtp_exact_enabled()
        // NAX host *and* an MLX whose metallib carries `sdpa_split`.
        && crate::hardware::nax_verify_sdpa_kernels_active()
        && nax_verify_native_sdpa_env()
}

env_flag!(
    /// `AX_MLX_MTP_TARGET_LAYER_COMPILE` — allow the existing fixed-shape
    /// Qwen S=2..=4 layer closures inside the relaxed target verifier. The
    /// row-exact profile retains its historical behavior independently.
    ///
    mtp_target_layer_compile_env,
    "AX_MLX_MTP_TARGET_LAYER_COMPILE"
);

/// Relaxed-verifier layer closures. Also engaged by throughput MTP.
pub(crate) fn mtp_target_layer_compile_enabled() -> bool {
    mtp_target_layer_compile_env() || qwen_linear_throughput_mtp_enabled()
}

env_flag!(
    /// `AX_MLX_MTP_PACKED_VERIFY_FFN` — use the prepacked gate/up projection
    /// inside the fixed-shape Qwen target-verifier FFN closure. This keeps the
    /// verifier's relaxed arithmetic contract while removing one skinny QMM
    /// dispatch per eligible dense layer.
    ///
    mtp_packed_verify_ffn_env,
    "AX_MLX_MTP_PACKED_VERIFY_FFN"
);

/// Packed verifier FFN. Also engaged by throughput MTP.
pub(crate) fn mtp_packed_verify_ffn_enabled() -> bool {
    mtp_packed_verify_ffn_env() || qwen_linear_throughput_mtp_enabled()
}

/// Whether fixed-shape Qwen verifier layer closures may engage.
pub(crate) fn qwen_linear_mtp_layer_compile_enabled() -> bool {
    !qwen_linear_mtp_whole_verify_trace_enabled()
        && (qwen_linear_mtp_exact_enabled()
            || (qwen_linear_mtp_target_verify_enabled() && mtp_target_layer_compile_enabled()))
}

env_flag!(
    /// `AX_MLX_MTP_WHOLE_VERIFY_COMPILE` — compile the complete dense
    /// Qwen3.5 target-verifier step with explicit full-attention and
    /// gated-delta cache tensor inputs/outputs. Exact target semantics are
    /// preserved; failure or an explicit physical KV cap selects the
    /// ordinary verifier.
    ///
    /// **Default: OFF.** No named bit-exact test covers this compile, so the
    /// numerics tier records `mtp_whole_verify` when it is on. A false token
    /// only misses a prefix snapshot. M5 Max 2026-09-15 depth-3 flappy A/B:
    /// greedy identity held and compile actually ran (774 hits / 12 fallbacks)
    /// but decode GM 0.976 vs off (below ADR-003 D5 1.01; slower).
    mtp_whole_verify_compile_enabled,
    "AX_MLX_MTP_WHOLE_VERIFY_COMPILE"
);

env_flag!(
    /// `AX_MLX_MTP_PROFITABILITY_THROUGHPUT` — admit the existing request-local
    /// MTP profitability latch on greedy Qwen linear throughput (relaxed
    /// verify, projected replay, recurrent depth ≤ 3). Default OFF: probes
    /// tax a winning depth-3 path. M5 2026-09-15 `python_modules_long` product
    /// MTP / direct GM 2.03 (accept 0.81–0.91); the 0.96× loss was exact
    /// depth-one, not this path.
    mtp_profitability_throughput_enabled,
    "AX_MLX_MTP_PROFITABILITY_THROUGHPUT"
);

env_flag!(
    /// `AX_MLX_MTP_COST_MODEL_DEPTH` — hand the Qwen linear MTP draft depth to
    /// the measured cost-model controller (`runner/mtp_depth_controller.rs`)
    /// instead of the streak controller: per-position acceptance EMAs,
    /// per-depth cycle-wall EMAs, a measured direct-step baseline, staleness
    /// probes, and a park latch when every speculative depth loses to direct
    /// decode.
    ///
    /// **Default: OFF** (v1 opt-in). `AX_MLX_MTP_BYPASS_THRESHOLD=0` (force
    /// MTP) freezes the controller at the verify width with no probes and no
    /// park, so MTP-P evidence binds to a fixed mechanism;
    /// `AX_MLX_MTP_FIXED_DRAFT_DEPTH` still preempts the controller outright.
    mtp_cost_model_depth_enabled,
    "AX_MLX_MTP_COST_MODEL_DEPTH"
);

env_flag!(
    /// `AX_MLX_FLASH_NEXT_STICKY_FALLBACK` — restore the legacy Flash Next
    /// draft-cursor policy: any transient block or step error drops the cursor,
    /// so the request decodes direct for the rest of its generation.
    ///
    /// **Default: OFF.** Off, a blocked step keeps the cursor (ThinkControl /
    /// PendingDirect) or drops it (no budget, wrong sampling, step error), and
    /// a paused cursor catches up when the block clears. On, every block drops
    /// the cursor and no step ever pauses.
    flash_next_sticky_fallback_env_enabled,
    "AX_MLX_FLASH_NEXT_STICKY_FALLBACK"
);

thread_local! {
    /// Test-scoped kill-switch override. `None` reads the process environment,
    /// which is the only path production uses.
    static FLASH_NEXT_STICKY_FALLBACK_SCOPE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Restores the previous sticky-fallback selection on drop.
#[cfg(test)]
#[must_use]
pub(crate) struct FlashNextStickyFallbackScope {
    previous: Option<bool>,
}

#[cfg(test)]
impl Drop for FlashNextStickyFallbackScope {
    fn drop(&mut self) {
        FLASH_NEXT_STICKY_FALLBACK_SCOPE.with(|current| current.set(self.previous));
    }
}

/// Select the legacy drop-on-block policy for one test scope. The kill switch
/// itself is a `OnceLock`-cached env read, so a test that has to flip it needs
/// this hook instead of mutating process state.
#[cfg(test)]
pub(crate) fn scoped_flash_next_sticky_fallback(enabled: bool) -> FlashNextStickyFallbackScope {
    let previous = FLASH_NEXT_STICKY_FALLBACK_SCOPE.with(|current| {
        let previous = current.get();
        current.set(Some(enabled));
        previous
    });
    FlashNextStickyFallbackScope { previous }
}

/// Whether a blocked Flash Next decode step drops the draft cursor.
pub(crate) fn flash_next_sticky_fallback_enabled() -> bool {
    FLASH_NEXT_STICKY_FALLBACK_SCOPE
        .with(Cell::get)
        .unwrap_or_else(flash_next_sticky_fallback_env_enabled)
}

env_flag!(
    /// `AX_MLX_MTP_NATIVE_GREEDY_VERIFY_LOGITS` — build greedy target-verifier
    /// logits with the native greedy post-norm path instead of the sampled
    /// softmax contract.
    ///
    /// **Default: OFF.** M5 Max 2026-09-15 depth-3 flappy A/B: greedy identity
    /// held, decode GM 0.997 vs off (below ADR-003 D5 1.01).
    mtp_native_greedy_verify_logits_enabled,
    "AX_MLX_MTP_NATIVE_GREEDY_VERIFY_LOGITS"
);

env_flag!(
    /// `AX_MLX_MTP_LINEAR_LAYER_COMPILE` — compile each complete gated-delta
    /// layer in a short Qwen3.5 target-verifier step while leaving the
    /// full-attention layers on their existing paged route. The closure
    /// threads conv/recurrent state and the compact replay tape explicitly.
    ///
    mtp_linear_layer_compile_env,
    "AX_MLX_MTP_LINEAR_LAYER_COMPILE"
);

/// Compiled gated-delta verifier layers. Also engaged by throughput MTP.
pub(crate) fn mtp_linear_layer_compile_enabled() -> bool {
    mtp_linear_layer_compile_env() || qwen_linear_throughput_mtp_enabled()
}

/// Restores the previous whole-verifier trace marker on drop.
#[must_use]
pub(crate) struct QwenLinearMtpWholeVerifyTraceScope {
    previous: bool,
}

impl Drop for QwenLinearMtpWholeVerifyTraceScope {
    fn drop(&mut self) {
        QWEN_LINEAR_MTP_WHOLE_VERIFY_TRACE_SCOPE.with(|current| current.set(self.previous));
    }
}

/// Mark synchronous graph construction for one whole target-verifier closure.
pub(crate) fn scoped_qwen_linear_mtp_whole_verify_trace(
    enabled: bool,
) -> QwenLinearMtpWholeVerifyTraceScope {
    let previous = QWEN_LINEAR_MTP_WHOLE_VERIFY_TRACE_SCOPE.with(|current| {
        let previous = current.get();
        current.set(enabled);
        previous
    });
    QwenLinearMtpWholeVerifyTraceScope { previous }
}

/// Whether the current thread is tracing the enclosing whole verifier graph.
pub(crate) fn qwen_linear_mtp_whole_verify_trace_enabled() -> bool {
    QWEN_LINEAR_MTP_WHOLE_VERIFY_TRACE_SCOPE.with(|current| current.get())
}

/// Restores the previous relaxed Qwen MTP session marker on drop.
#[must_use]
pub(crate) struct QwenLinearMtpRelaxedSessionScope {
    previous: bool,
}

impl Drop for QwenLinearMtpRelaxedSessionScope {
    fn drop(&mut self) {
        QWEN_LINEAR_MTP_RELAXED_SESSION_SCOPE.with(|current| current.set(self.previous));
    }
}

/// Mark one runner call as relaxed Qwen MTP request work.
pub(crate) fn scoped_qwen_linear_mtp_relaxed_session(
    enabled: bool,
) -> QwenLinearMtpRelaxedSessionScope {
    let previous = QWEN_LINEAR_MTP_RELAXED_SESSION_SCOPE.with(|current| {
        let previous = current.get();
        current.set(enabled);
        previous
    });
    QwenLinearMtpRelaxedSessionScope { previous }
}

/// Whether the current runner call belongs to a relaxed Qwen MTP request.
pub(crate) fn qwen_linear_mtp_relaxed_session_enabled() -> bool {
    QWEN_LINEAR_MTP_RELAXED_SESSION_SCOPE.with(|current| current.get())
}

env_flag_default_on!(
    /// `AX_MLX_MTP_ASYNC_DUAL_GATE_UP` — co-submit the two dense FFN
    /// projections during relaxed Qwen MTP request work. Ordinary direct
    /// sessions and row-exact verification are unchanged.
    ///
    /// **Default: ON inside the relaxed MTP session scope only**
    /// (kill-switch via `AX_MLX_MTP_ASYNC_DUAL_GATE_UP=0`).
    mtp_async_dual_gate_up_enabled,
    "AX_MLX_MTP_ASYNC_DUAL_GATE_UP"
);

/// Whether one short Qwen MTP FFN should co-submit gate/up qmm.
pub(crate) fn should_mtp_async_dual_gate_up(model_family: &str, seq: i32) -> bool {
    should_mtp_async_dual_gate_up_for(
        mtp_async_dual_gate_up_enabled(),
        qwen_linear_mtp_relaxed_session_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_mtp_async_dual_gate_up`].
pub(crate) fn should_mtp_async_dual_gate_up_for(
    enabled: bool,
    relaxed_session: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && relaxed_session
        && !qwen_linear_mtp_whole_verify_trace_enabled()
        && qwen_linear_mtp_verify_seq_contains(seq as i64)
        && model_family.eq_ignore_ascii_case("qwen3_5")
}

env_flag_default_on!(
    /// `AX_MLX_MTP_LA_OUT_PROJ_SILU_MUL_QMM` — fuse gated RMS output
    /// preparation with the quantized linear-attention output projection,
    /// preserving float32 gating and the output cast before projection,
    /// during relaxed Qwen MTP request work. Ordinary direct sessions and
    /// row-exact verification retain their existing arithmetic.
    ///
    /// **Default: ON inside the relaxed MTP session scope only**
    /// (kill-switch via `AX_MLX_MTP_LA_OUT_PROJ_SILU_MUL_QMM=0`).
    mtp_la_out_proj_silu_mul_qmm_enabled,
    "AX_MLX_MTP_LA_OUT_PROJ_SILU_MUL_QMM"
);

/// Recurrent Qwen MTP draft width used when the pack sidecar publishes
/// `mtp_depth_max=1` but the head is applied recurrently. Matches the
/// existing exact-verifier window (`QWEN_LINEAR_EXACT_MAX_VERIFY_DRAFTS`).
pub(crate) const QWEN_LINEAR_THROUGHPUT_MTP_DEPTH: usize = 3;

/// Widest configurable throughput draft width: the verify QMM epilogue
/// writes `4 * rows` accumulators from one 32-lane simdgroup, so the verify
/// window (`depth + 1` rows) must stay at or below 8.
pub(crate) const QWEN_LINEAR_THROUGHPUT_MTP_DEPTH_MAX: usize = 7;

/// Recurrent Qwen MTP draft width under the throughput profile.
///
/// `AX_MLX_QWEN_LINEAR_THROUGHPUT_MTP_DEPTH=<1..=7>` overrides the default of
/// [`QWEN_LINEAR_THROUGHPUT_MTP_DEPTH`]. Widths beyond 3 are experimental:
/// the projected-replay rollback, the committed-fold async draft and every
/// fixed-shape verify fusion follow the configured width through
/// [`qwen_linear_mtp_max_verify_drafts`],
/// the verifier still decides every token (MTP-S), and the depth-3
/// controllers stay off. Measured 2026-09-22 on the M5 Max 6bit-MTP pack at
/// depth 4: flappy 82.7 -> 90.5 tok/s with 7 of 8 greedy streams identical to
/// depth 3 (one near-tie flip under the relaxed S=5 arithmetic). Invalid or
/// out-of-range values keep the default; changes no default.
pub(crate) fn qwen_linear_throughput_mtp_depth() -> usize {
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("AX_MLX_QWEN_LINEAR_THROUGHPUT_MTP_DEPTH")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|depth| (1..=QWEN_LINEAR_THROUGHPUT_MTP_DEPTH_MAX).contains(depth))
            .unwrap_or(QWEN_LINEAR_THROUGHPUT_MTP_DEPTH)
    })
}

/// Drafts the projected-replay / lazy-checkpoint verifier path serves: the
/// certified 3 (`QWEN_LINEAR_EXACT_MAX_VERIFY_DRAFTS`) or the configured
/// throughput width when it is wider.
pub(crate) fn qwen_linear_mtp_max_verify_drafts() -> usize {
    qwen_linear_mtp_max_verify_drafts_for(
        qwen_linear_throughput_mtp_enabled(),
        qwen_linear_throughput_mtp_depth(),
    )
}

/// Pure helper for [`qwen_linear_mtp_max_verify_drafts`]. The width only
/// follows the configured depth under the throughput profile: the exact
/// (non-throughput) profile keeps its certified S=2..4 window whatever the
/// process environment says.
pub(crate) const fn qwen_linear_mtp_max_verify_drafts_for(
    throughput_enabled: bool,
    throughput_depth: usize,
) -> usize {
    if throughput_enabled && throughput_depth > QWEN_LINEAR_EXACT_MAX_VERIFY_DRAFTS_CERTIFIED {
        throughput_depth
    } else {
        QWEN_LINEAR_EXACT_MAX_VERIFY_DRAFTS_CERTIFIED
    }
}

/// Certified verifier width in drafts (three drafts plus the committed token).
pub(crate) const QWEN_LINEAR_EXACT_MAX_VERIFY_DRAFTS_CERTIFIED: usize = 3;

/// Widest verify sequence (drafts + 1) the fixed-shape verify paths accept.
pub(crate) fn qwen_linear_mtp_max_verify_seq() -> i32 {
    qwen_linear_mtp_max_verify_seq_for(
        qwen_linear_throughput_mtp_enabled(),
        qwen_linear_throughput_mtp_depth(),
    )
}

/// Pure helper for [`qwen_linear_mtp_max_verify_seq`].
pub(crate) const fn qwen_linear_mtp_max_verify_seq_for(
    throughput_enabled: bool,
    throughput_depth: usize,
) -> i32 {
    qwen_linear_mtp_max_verify_drafts_for(throughput_enabled, throughput_depth) as i32 + 1
}

/// Whether `seq` (any integer width) is a multi-token verify shape.
pub(crate) fn qwen_linear_mtp_verify_seq_contains(seq: i64) -> bool {
    (2..=i64::from(qwen_linear_mtp_max_verify_seq())).contains(&seq)
}

/// Widest verify window the fused gated-delta verify kernels serve. The
/// kernels take the row count as a template argument and keep only
/// `2 * SeqLen * Dk` activation values in threadgroup memory (4 KiB at eight
/// bf16 rows of 128 dims), so the width is not tied to the MTP draft depth.
/// Eight rows is the DFlash2 verify block.
pub(crate) const QWEN_LINEAR_FUSED_GDN_VERIFY_MAX_SEQ: i32 = 8;

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_FUSED_GDN_VERIFY` — admit verify windows wider than the
    /// MTP depth (up to [`QWEN_LINEAR_FUSED_GDN_VERIFY_MAX_SEQ`] rows) to the
    /// fused gated-delta verify kernels. Without it DFlash2's 8-row block falls
    /// back to the separate conv/QK-norm and recurrence kernels. The fused
    /// kernels are bit-identical to that composition
    /// (`fused_gated_delta_verify_bf16_128d_matches_portable_prework`).
    /// **Default: ON**; `0` restores the MTP-depth ceiling.
    dflash2_fused_gdn_verify_enabled,
    "AX_MLX_DFLASH2_FUSED_GDN_VERIFY"
);

/// `AX_MLX_FUSED_GDN_VERIFY_MAX_SEQ`: experimental. Widest verify window the
/// fused gated-delta verify kernels admit (8 to 32 rows; threadgroup memory is
/// `2 * rows * Dk` bf16, 16 KiB at 32 rows of 128 dims). Unset keeps
/// [`QWEN_LINEAR_FUSED_GDN_VERIFY_MAX_SEQ`]. A measurement switch for the
/// lattice-tree port (verify cost of 16- and 32-node windows), not a tuned mode.
/// Read once per process.
pub(crate) fn fused_gdn_verify_max_seq() -> i32 {
    static CACHED: OnceLock<i32> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("AX_MLX_FUSED_GDN_VERIFY_MAX_SEQ")
            .ok()
            .and_then(|raw| raw.trim().parse::<i32>().ok())
            .filter(|rows| (QWEN_LINEAR_FUSED_GDN_VERIFY_MAX_SEQ..=32).contains(rows))
            .unwrap_or(QWEN_LINEAR_FUSED_GDN_VERIFY_MAX_SEQ)
    })
}

/// Whether the fused gated-delta verify kernels admit a `seq`-row window.
pub(crate) fn qwen_linear_fused_gdn_verify_seq_contains(seq: i64) -> bool {
    qwen_linear_fused_gdn_verify_seq_contains_for(
        seq,
        qwen_linear_mtp_max_verify_seq(),
        dflash2_fused_gdn_verify_enabled(),
    )
}

/// Pure helper for [`qwen_linear_fused_gdn_verify_seq_contains`].
pub(crate) fn qwen_linear_fused_gdn_verify_seq_contains_for(
    seq: i64,
    mtp_max_verify_seq: i32,
    wide: bool,
) -> bool {
    let max = if wide {
        mtp_max_verify_seq.max(fused_gdn_verify_max_seq())
    } else {
        mtp_max_verify_seq
    };
    (2..=i64::from(max)).contains(&seq)
}

/// Families the Qwen linear throughput profile is measured on (the same
/// predicate `qwen_linear_attention_direct_cpp_default_family` uses). The
/// widened verify window under `AX_MLX_QWEN_LINEAR_THROUGHPUT_MTP_DEPTH` only
/// applies to these families; every other family keeps the certified width.
pub(crate) fn qwen_linear_throughput_family(model_family: &str) -> bool {
    matches!(model_family, "qwen3_5" | "qwen3_next")
}

/// Effective Qwen linear verify width (in drafts) for one model family.
///
/// Families outside the throughput profile keep
/// [`QWEN_LINEAR_EXACT_MAX_VERIFY_DRAFTS_CERTIFIED`] whatever the configured
/// throughput depth says, so a widened `AX_MLX_QWEN_LINEAR_THROUGHPUT_MTP_DEPTH`
/// cannot widen a Gemma (or any non-Qwen-linear) model's verify window.
pub(crate) const fn qwen_linear_mtp_max_verify_drafts_for_family(
    throughput_enabled: bool,
    throughput_depth: usize,
    throughput_family: bool,
) -> usize {
    if throughput_family {
        qwen_linear_mtp_max_verify_drafts_for(throughput_enabled, throughput_depth)
    } else {
        QWEN_LINEAR_EXACT_MAX_VERIFY_DRAFTS_CERTIFIED
    }
}

/// Pure helper: widest verify sequence (drafts + 1) for one model family.
pub(crate) const fn qwen_linear_mtp_max_verify_seq_for_family(
    throughput_enabled: bool,
    throughput_depth: usize,
    throughput_family: bool,
) -> i32 {
    qwen_linear_mtp_max_verify_drafts_for_family(
        throughput_enabled,
        throughput_depth,
        throughput_family,
    ) as i32
        + 1
}

/// Whether `seq` is a multi-token verify shape for one model family (family-
/// scoped [`qwen_linear_mtp_verify_seq_contains`]).
pub(crate) fn qwen_linear_mtp_verify_seq_contains_for_family(
    seq: i64,
    throughput_enabled: bool,
    throughput_depth: usize,
    throughput_family: bool,
) -> bool {
    (2..=i64::from(qwen_linear_mtp_max_verify_seq_for_family(
        throughput_enabled,
        throughput_depth,
        throughput_family,
    )))
        .contains(&seq)
}

env_flag_default_on!(
    /// `AX_MLX_QWEN_LINEAR_THROUGHPUT_MTP` — optimization profile for
    /// Qwen3.5/3.8 linear packs with an explicitly requested MTP sidecar:
    /// recurrent depth 3, projected-replay rollback, and stock target verify.
    ///
    /// **Default: ON** (kill-switch `AX_MLX_QWEN_LINEAR_THROUGHPUT_MTP=0`
    /// restores the exact/candidate policy). This does not promote Auto MTP.
    qwen_linear_throughput_mtp_enabled,
    "AX_MLX_QWEN_LINEAR_THROUGHPUT_MTP"
);

env_flag!(
    /// `AX_MLX_MTP_LINEAR_PROJECTED_REPLAY` — let a Qwen gated-delta MTP
    /// verifier adopt/restore its clone and, after a partial accept, reuse the
    /// projected QKV/A/B tensors to rebuild only recurrent state.
    ///
    /// Also engaged by [`qwen_linear_throughput_mtp_enabled`].
    mtp_linear_projected_replay_env,
    "AX_MLX_MTP_LINEAR_PROJECTED_REPLAY"
);

/// Projected-replay rollback for Qwen linear MTP.
pub(crate) fn mtp_linear_projected_replay_enabled() -> bool {
    mtp_linear_projected_replay_env() || qwen_linear_throughput_mtp_enabled()
}

env_flag!(
    /// `AX_MLX_MTP_RELAXED_TARGET_VERIFY` — keep the exact Qwen MTP draft
    /// head active while building the target verifier with stock MLX
    /// arithmetic. Also engaged by [`qwen_linear_throughput_mtp_enabled`].
    mtp_relaxed_target_verify_env,
    "AX_MLX_MTP_RELAXED_TARGET_VERIFY"
);

/// Stock-arithmetic Qwen linear MTP target verifier.
pub(crate) fn mtp_relaxed_target_verify_enabled() -> bool {
    mtp_relaxed_target_verify_env() || qwen_linear_throughput_mtp_enabled()
}

env_flag!(
    /// `AX_MLX_MTP_SPLIT_VERIFY_HIDDEN_EVAL` — materialize the target trunk's
    /// post-norm hidden rows before scheduling the verify-window LM head and
    /// argmax.
    mtp_split_verify_hidden_eval_env,
    "AX_MLX_MTP_SPLIT_VERIFY_HIDDEN_EVAL"
);

/// Split hidden/LM-head eval. Also engaged by throughput MTP.
pub(crate) fn mtp_split_verify_hidden_eval_enabled() -> bool {
    mtp_split_verify_hidden_eval_env() || qwen_linear_throughput_mtp_enabled()
}

env_flag!(
    /// `AX_MLX_MTP_LAZY_ADOPT_STATE` — leave an accepted relaxed Qwen MTP
    /// verifier cache lazy until the next target forward consumes it.
    mtp_lazy_adopt_state_env,
    "AX_MLX_MTP_LAZY_ADOPT_STATE"
);

/// Lazy adopt of relaxed verifier cache. Also engaged by throughput MTP.
pub(crate) fn mtp_lazy_adopt_state_enabled() -> bool {
    mtp_lazy_adopt_state_env() || qwen_linear_throughput_mtp_enabled()
}

env_flag!(
    /// `AX_MLX_MTP_DEVICE_GREEDY_ACCEPT` — compute the greedy MTP acceptance
    /// prefix match on device (`mtp_greedy_accept_lazy`) and read back a
    /// packed `[accept_count, correction_token]` pair instead of downloading
    /// the full verifier argmax window. Applies only to greedy
    /// (`temperature <= 0`), non-optimistic, non-singleton-replay
    /// linear-attention steps whose draft window is entirely MTP-sourced;
    /// every other case keeps the host-side `mtp_accept_count` path.
    ///
    /// **Default: OFF** (experimental).
    mtp_device_greedy_accept_enabled,
    "AX_MLX_MTP_DEVICE_GREEDY_ACCEPT"
);

env_flag_default_on!(
    /// `AX_MLX_MTP_REBIND_VERIFY_FA` — after a relaxed Qwen verifier has
    /// produced replacement full-attention K/V buffers, rebind the rollback
    /// source cache to those outputs before the evaluation fence.  The source
    /// retains its pre-verify gated-delta states and logical length, so partial
    /// replay and fallback recompute remain valid, while the superseded K/V
    /// handles no longer prevent MLX from donating `slice_update` inputs.
    ///
    /// **Default: ON** (kill-switch `AX_MLX_MTP_REBIND_VERIFY_FA=0`).
    /// M5 Max 2026-09-15 depth-3 flappy: greedy identity held, decode GM 1.005.
    mtp_rebind_verify_fa_enabled,
    "AX_MLX_MTP_REBIND_VERIFY_FA"
);

env_flag!(
    /// `AX_MLX_MTP_LINEAR_TAPE_CAPTURE` — record the compact gated-delta
    /// recurrence tape during a relaxed Qwen verifier instead of writing a
    /// second full recurrent-state checkpoint for every linear layer.
    mtp_linear_tape_capture_env,
    "AX_MLX_MTP_LINEAR_TAPE_CAPTURE"
);

/// Linear-attention tape capture. Kept env-only: it disables the fused GDN
/// verifier, which is the throughput-MTP default.
pub(crate) fn mtp_linear_tape_capture_enabled() -> bool {
    mtp_linear_tape_capture_env()
}

env_flag_default_on!(
    /// `AX_MLX_MTP_SKIP_PREFIX_CHECKPOINT` — retain the verifier's projected
    /// QKV/A/B inputs but do not write a full recurrent-state checkpoint at
    /// the confirmed row. Fused GDN verify stays eligible via the
    /// no-checkpoint fused kernel.
    ///
    /// **Default: ON** (kill-switch `AX_MLX_MTP_SKIP_PREFIX_CHECKPOINT=0`).
    /// M5 Max 2026-09-15 flappy: greedy identity held at depth 1 and 3
    /// (decode GM 1.001 / 1.000). Avoids the 144 MiB/cycle row-0 write.
    mtp_skip_prefix_checkpoint_enabled,
    "AX_MLX_MTP_SKIP_PREFIX_CHECKPOINT"
);

env_flag!(
    /// `AX_MLX_MTP_REUSE_PROCESSED_GDN` — retain the verifier's already
    /// materialized normalized Q/K/V rows and reuse their accepted prefix
    /// during gated-delta rollback.
    mtp_reuse_processed_gdn_env,
    "AX_MLX_MTP_REUSE_PROCESSED_GDN"
);

/// Reuse processed GDN rows on rollback. Also engaged by throughput MTP.
pub(crate) fn mtp_reuse_processed_gdn_enabled() -> bool {
    mtp_reuse_processed_gdn_env() || qwen_linear_throughput_mtp_enabled()
}

env_flag!(
    /// `AX_MLX_MTP_GDN_PREWORK_SIMD32` — use a SIMD-width, four-values-per-lane
    /// conv/SiLU/QK-normalization kernel for short Qwen target-verifier blocks.
    ///
    /// **Default: OFF** pending matched M5 admission.
    mtp_gdn_prework_simd32_enabled,
    "AX_MLX_MTP_GDN_PREWORK_SIMD32"
);

env_flag!(
    /// `AX_MLX_MTP_FUSED_GDN_VERIFY` — fuse the short Qwen verifier's
    /// depthwise conv, Q/K normalization, and gated-delta recurrence into one
    /// Metal dispatch. The kernel preserves activation-dtype rounding and the
    /// recurrent update order, and falls back on any unsupported shape.
    mtp_fused_gated_delta_verify_env,
    "AX_MLX_MTP_FUSED_GDN_VERIFY"
);

/// Fused GDN verifier. Also engaged by throughput MTP.
pub(crate) fn mtp_fused_gated_delta_verify_enabled() -> bool {
    mtp_fused_gated_delta_verify_env() || qwen_linear_throughput_mtp_enabled()
}

env_flag!(
    /// `AX_MLX_MTP_REFOLD_ACCEPTED_HISTORY` — rebuild committed Qwen MTP-head
    /// history from target-backbone hidden rows after each verify cycle. The
    /// draft cache is one position behind the proposed token list, so this also
    /// fixes the legacy rejection trim's shifted-entry accounting. OFF by
    mtp_refold_accepted_history_env,
    "AX_MLX_MTP_REFOLD_ACCEPTED_HISTORY"
);

/// Rebuild MTP-head KV from target hidden rows. Also engaged by throughput MTP.
pub(crate) fn mtp_refold_accepted_history_enabled() -> bool {
    mtp_refold_accepted_history_env() || qwen_linear_throughput_mtp_enabled()
}

env_flag!(
    /// `AX_MLX_MTP_BATCHED_COMMITTED_FOLD` — fold accepted drafts plus the
    /// correction/bonus token through the Qwen MTP head in one batched pass,
    /// then seed the next greedy draft chain from the final folded row. This
    /// mirrors oMLX's committed-history cycle and avoids a second first-depth
    /// read of the MTP-head weights.
    ///
    mtp_batched_committed_fold_env,
    "AX_MLX_MTP_BATCHED_COMMITTED_FOLD"
);

/// Batched committed-history MTP fold. Also engaged by throughput MTP.
pub(crate) fn mtp_batched_committed_fold_enabled() -> bool {
    mtp_batched_committed_fold_env() || qwen_linear_throughput_mtp_enabled()
}

env_flag!(
    /// `AX_MLX_MTP_LAST_COMMITTED_QUERY` — during a batched committed-history
    /// fold, project the attention query/gate only for the final row. Earlier
    /// rows contribute K/V history but their attention outputs are discarded.
    ///
    mtp_last_committed_query_env,
    "AX_MLX_MTP_LAST_COMMITTED_QUERY"
);

/// Last-row query during committed-history fold. Also engaged by throughput MTP.
pub(crate) fn mtp_last_committed_query_enabled() -> bool {
    mtp_last_committed_query_env() || qwen_linear_throughput_mtp_enabled()
}

/// Exact-contract check scoped to the decode shapes the verify/replay
/// invariant actually constrains. The invariant is between the S=2..=4
/// verify forward and the S=1 in-session singleton replay — both consume the
/// same cache state, so it holds regardless of how earlier prefill chunks
/// (seq > 4) computed their projections. Callers guarding fusion decisions
/// that also affect prefill must use this seq-aware variant so fused prefill
/// kernels stay enabled under the exact profile; callers guarding
/// decode-only paths keep [`qwen_linear_mtp_exact_enabled`].
///
/// Caveat: fused prefill can flip greedy argmax on near-ties, so a run under
/// the narrowed scope is a new configuration whose token stream may differ
/// from the fully de-fused one — the verify/replay correctness mode is
/// unaffected.
pub(crate) fn qwen_linear_mtp_exact_for_seq(seq: i32) -> bool {
    qwen_linear_mtp_exact_enabled() && seq <= qwen_linear_mtp_max_verify_seq()
}

/// Exact S=2..=4 verify: `async_eval` kernel-boundary tensors (fused QKVZ+BA
/// projections, GatedDelta, FA SDPA) so their GPU work overlaps host encode
/// of the still-lazy portable RMS+SiLU gate + o_proj.
///
/// Factory `69522a58` kept trial-2 `39a36e3f` but `--full` washed/regressed
/// (verify work moved forward→eval; general-long 1.038→1.023). Unhooked.
/// Does not eval `hidden`, residual, or the portable gate output — those
/// grouping changes reproduced factory trial-2 `f4b5490d`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn should_exact_verify_async_kernel_boundary(seq: i32) -> bool {
    qwen_linear_mtp_exact_enabled() && qwen_linear_mtp_verify_seq_contains(seq as i64)
}

env_flag!(
    /// `AX_MLX_INVARIANT_MXFP4_QMV_FAST` — S=2 exact verify uses the
    /// microbatch MXFP4 `fp_qmv_fast` clone (weights loaded once, per-row
    /// arithmetic matches isolated MLX S=1). Default OFF: factory `--full`
    /// on Qwen3.8-27B MXFP4 diverged on agent-coding and ran general-long
    /// at ~0.84× vs MLX's own M=2 path.
    invariant_mxfp4_qmv_fast_enabled,
    "AX_MLX_INVARIANT_MXFP4_QMV_FAST"
);

env_flag!(
    /// `AX_MLX_QWEN_DENSE_FFN_MATVEC_EXT_BITS` — admit 6-bit and 8-bit
    /// affine weights into the Qwen decode gate/up SwiGLU and down matvec
    /// Metal kernels (6-bit via the MLX `qdot` 4-values-per-3-bytes
    /// unpacker; 8-bit via the existing power-of-2 shift unpack). Default
    /// OFF pending a formal A/B on the 6-bit flagship and 8-bit packs;
    /// 4-bit engagement is unchanged and stays under
    /// `AX_MLX_QWEN_DENSE_FFN_GATE_UP_MATVEC_METAL`.
    qwen_dense_ffn_matvec_ext_bits_enabled,
    "AX_MLX_QWEN_DENSE_FFN_MATVEC_EXT_BITS"
);

env_flag_default_on!(
    /// `AX_MLX_EXACT_LM_HEAD_WINDOW_INVARIANT` — under the exact MTP
    /// profile, project a 2..=4-row verify window through a quantized affine
    /// `lm_head` with one `Leading`-invariant qmv_fast launch instead of one
    /// singleton launch per row. The invariant kernel keeps every row on the
    /// singleton arithmetic (same lane assignment, K blocks and reduction
    /// order whatever `Leading` is), so verify logits stay bit-identical to
    /// the row-by-row loop while the head is read once per window instead of
    /// once per row (an 8-bit 248k-vocab head is 1.3 GB; a depth-3 window
    /// re-read it three extra times per verify cycle).
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_EXACT_LM_HEAD_WINDOW_INVARIANT=0`). Flappy MTP depth 3 on
    /// the 27B MXFP4 pack: output tokens identical to the row loop on both
    /// the M2 Ultra and the M5 Max; throughput neutral on the M5 Max.
    exact_lm_head_window_invariant_enabled,
    "AX_MLX_EXACT_LM_HEAD_WINDOW_INVARIANT"
);

env_flag_default_on!(
    /// `AX_MLX_EXACT_DENSE_WEIGHT_T_GEMV` — under the exact MTP profile,
    /// dense projections whose head carries a contiguous `[in, out]`
    /// `decode_weight_t` read it directly through the multi-row GEMV
    /// instead of the invariant dense kernel. The invariant kernel reads
    /// `qw.weight`, which `prepare_contiguous_decode_weight_t` replaced
    /// with a lazy transpose view — `ensure_row_contiguous` then
    /// re-materializes the full head (2.54 GB on Qwen3.8-27B) on **every**
    /// draft and verify call. Measured on the 6bit-MTP pack (M5): draft
    /// 18.6 ms/step and verify-eval 22.9 ms/step against 4.1 / 6.4 on the
    /// quantized-head MXFP4 sibling — the whole 0.80× MTP regression.
    /// One arithmetic serves S=1..8 so MTP-off and verify stay mutually
    /// consistent; greedy streams may shift vs the old kernel, so packs
    /// certified on it need a re-cert pass.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_EXACT_DENSE_WEIGHT_T_GEMV=0`).
    exact_dense_weight_t_gemv_enabled,
    "AX_MLX_EXACT_DENSE_WEIGHT_T_GEMV"
);

env_flag_default_on!(
    /// `AX_MLX_INVARIANT_QMV_BF16_Q4` — route bf16-input, 4-bit affine
    /// projections that take the invariant `qmv_fast` microbatch kernel
    /// through its bf16/4-bit specialisation (raw-bit x registers, unscaled
    /// nibble unpack). Bit-identical per row to the generic kernel; measured
    /// 4-11% faster on the M5 Max at the S=3..4 verify shapes, neutral at
    /// S=1..2; end-to-end neutral on the 6bit-MTP pack, whose default
    /// relaxed verifier only sends S=1 steps through this route.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_INVARIANT_QMV_BF16_Q4=0`).
    invariant_qmv_bf16_q4_enabled,
    "AX_MLX_INVARIANT_QMV_BF16_Q4"
);

env_flag_default_on!(
    /// `AX_MLX_MTP_DENSE_HEAD_DRAFT_Q4` - kill-switch for the dense-head draft
    /// requantization (the historical name is kept for compatibility). When
    /// the target lm_head is dense (unquantized) and no draft-head spec was
    /// configured, derive a `draft_lm_head` at MTP load whose width now comes
    /// from `AX_MLX_MTP_DENSE_HEAD_DRAFT_BITS` (default 3, group 64; 3-bit
    /// measured +1.7% flappy / +1.6% long_code / +1.8% python_modules_long vs
    /// 4-bit on the Qwen 3.8 27B AXQ-6bit-MTP pack with greedy identity
    /// unchanged). Draft logits only propose tokens (verify decides on the
    /// target head's own arithmetic); the dense head otherwise costs a
    /// full-weight read per draft step - 2.54 GB on Qwen3.8-27B. The 2-bit
    /// decode overlay tried first collapsed acceptance and tripped the MTP
    /// bypass gate (2026-08-19 M5 A/B). Costs one ~320 MB buffer at load.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_MTP_DENSE_HEAD_DRAFT_Q4=0`).
    mtp_dense_head_draft_q4_enabled,
    "AX_MLX_MTP_DENSE_HEAD_DRAFT_Q4"
);

/// `AX_MLX_DFLASH2_DIR`: explicit directory of a DFlash2 drafter
/// checkpoint (`config.json` + `model.safetensors`). When unset the runner looks
/// for `dflash2/` inside the model directory and pinned model-specific snapshots
/// in the Hugging Face cache. Read once per process.
pub(crate) fn dflash2_dir() -> Option<&'static std::path::Path> {
    static CACHED: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            std::env::var("AX_MLX_DFLASH2_DIR")
                .ok()
                .map(|raw| raw.trim().to_owned())
                .filter(|raw| !raw.is_empty())
                .map(std::path::PathBuf::from)
        })
        .as_deref()
}

env_flag_default_on!(
    /// `AX_MLX_UNLIMITED_OCR_PAGE_GUARD` - keep Unlimited-OCR-2 output to one
    /// `<PAGE>` per prompt page (EOS banned until the last page, only EOS after
    /// an extra marker, 20,000-token page cap), as the released generation does.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_UNLIMITED_OCR_PAGE_GUARD=0`).
    unlimited_ocr_page_guard_enabled,
    "AX_MLX_UNLIMITED_OCR_PAGE_GUARD"
);

env_flag_default_on!(
    /// `AX_MLX_DFLASH2` - DFlash2 block speculation for greedy text requests on
    /// a target with an admitted drafter (Qwen 3.8 27B, Qwen 3.6 35B-A3B)
    /// whenever a drafter checkpoint can be found
    /// (ADR-045). `--mlx-mtp-policy disabled`, the direct baseline switches and
    /// a missing drafter keep it off too.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_DFLASH2=0`).
    dflash2_enabled,
    "AX_MLX_DFLASH2"
);

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_HANDOFF` - lets a DFlash2 request hand off to the
    /// session's MTP head, or to direct decode when MTP is off, once its
    /// measured throughput falls below the estimate for that route (low
    /// acceptance, e.g. prose). The handoff is final for the request.
    ///
    /// **Default: ON** (`AX_MLX_DFLASH2_HANDOFF=0` keeps requests on DFlash2).
    dflash2_handoff_enabled,
    "AX_MLX_DFLASH2_HANDOFF"
);

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_PROBE` - a request DFlash2 handed to direct decode
    /// keeps capturing the drafter's target layers and probes DFlash2 again
    /// after a cooldown (128 tokens, doubling up to 4,096 while probes keep
    /// handing off), so content that turns back to code gets DFlash2 again.
    /// A handoff to MTP stays final.
    ///
    /// **Default: ON** (`AX_MLX_DFLASH2_PROBE=0` makes every handoff final).
    dflash2_probe_enabled,
    "AX_MLX_DFLASH2_PROBE"
);

/// Hugging Face hub cache roots to search for the DFlash2 drafter, in priority
/// order: `HF_HUB_CACHE`, `HF_HOME/hub`, `~/.cache/huggingface/hub`. Read once.
pub(crate) fn hf_hub_cache_roots() -> &'static [std::path::PathBuf] {
    static CACHED: OnceLock<Vec<std::path::PathBuf>> = OnceLock::new();
    CACHED.get_or_init(|| {
        let var = |name: &str| {
            std::env::var(name)
                .ok()
                .map(|raw| raw.trim().to_owned())
                .filter(|raw| !raw.is_empty())
        };
        let mut roots = Vec::new();
        if let Some(cache) = var("HF_HUB_CACHE") {
            roots.push(std::path::PathBuf::from(cache));
        }
        if let Some(home) = var("HF_HOME") {
            roots.push(std::path::PathBuf::from(home).join("hub"));
        }
        if let Some(home) = var("HOME") {
            roots.push(
                std::path::PathBuf::from(home)
                    .join(".cache")
                    .join("huggingface")
                    .join("hub"),
            );
        }
        roots
    })
}

env_flag_default_on!(
    /// `AX_MLX_PREFIX_BOUNDARY_REPLAY` — on linear-attention models, an exact
    /// prompt replay restores the snapshot captured at the prompt's last block
    /// boundary and runs only the partial block after it (the cold run's own
    /// final step), instead of flooring the restore onto the prefill-chunk
    /// grid and replaying up to a chunk of claimed tokens. **Default: ON**;
    /// `0` restores the grid floor.
    prefix_boundary_replay_enabled,
    "AX_MLX_PREFIX_BOUNDARY_REPLAY"
);

env_flag_default_on!(
    /// `AX_MLX_PREFIX_END_STATE_ONLY` — on linear-attention models whose
    /// in-memory snapshots stay live, a text-only greedy request keeps the
    /// end of an unaligned prompt as its end-of-prompt state alone. Its cold
    /// prefill runs the schedule of an uncached prefill instead of stopping
    /// at the last block boundary to capture a snapshot there (a single-row
    /// step and a forward of 1 to 15 rows, 55 to 106 ms on the M5 Max with
    /// Qwen 3.8 27B), and its replay restores the end-of-prompt state or a
    /// grid rung, never that boundary. A replay that misses the end-of-prompt
    /// state recomputes from the rung below instead of from the boundary.
    /// Requests that sample or use logits processors keep the boundary
    /// snapshot. **Default: ON**; `0` restores the boundary split for every
    /// request.
    prefix_end_state_only_enabled,
    "AX_MLX_PREFIX_END_STATE_ONLY"
);

env_flag_default_on!(
    /// `AX_MLX_PREFIX_LIVE_SNAPSHOT` — on linear-attention models whose
    /// full-attention layers are not in the shared paged pool, the in-memory
    /// prefix store keeps a clone of the live cache (shared, immutable MLX
    /// buffers) instead of serializing it to bytes, and a hit clones it back
    /// instead of deserializing. The restored state is the same arrays the
    /// cold run produced, so the replay is unchanged; it only drops the
    /// O(prefix) serialize on store and copy on restore (~1.6 GB at 25K
    /// tokens on the 27B). The disk mirror still serializes. **Default: ON**;
    /// `0` restores the byte payload.
    prefix_live_snapshot_enabled,
    "AX_MLX_PREFIX_LIVE_SNAPSHOT"
);

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_COHORT_PACKED_DRAFT` — in a batched DFlash2 round,
    /// drafts every lane in one drafter graph: projections, convolutions,
    /// MLP and LM head run once over all lanes' rows and only each lane's
    /// context attention runs per lane, so the drafter weights are read once
    /// per round instead of once per lane. Drafts only steer which rows the
    /// target verifies. **Default: ON**; `0` drafts each lane alone.
    dflash2_cohort_packed_draft_enabled,
    "AX_MLX_DFLASH2_COHORT_PACKED_DRAFT"
);

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_SELECTOR` — picks each DFlash2 draft token with the
    /// checkpoint's trained candidate selector (the top-k logits rescored by
    /// a low-rank pair score against the previous pick) instead of the plain
    /// argmax, as the drafter's reference runtime does. On the M5 Max 27B
    /// suite it accepts 2.9% more tokens per round for 0.3 ms more per round
    /// (decode +2.4%; prose +3.7%). Drafts only choose which rows the target
    /// verifies. **Default: ON**; `0` restores the argmax.
    dflash2_selector_enabled,
    "AX_MLX_DFLASH2_SELECTOR"
);

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_FUSED_CONV` — runs each DFlash2 drafter grouped
    /// convolution as one Metal kernel instead of a chain of about twenty MLX
    /// ops; it rounds every step like the chain, so drafts are unchanged.
    /// **Default: ON**; `0` restores the op chain.
    dflash2_fused_conv_enabled,
    "AX_MLX_DFLASH2_FUSED_CONV"
);

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_COHORT_WINDOW` — in a batched DFlash2 round on a host
    /// with the NAX verify hand-off (M5+), picks each lane's window to
    /// maximize the cohort's expected tokens per millisecond of a fixed
    /// packed-round cost curve, which keeps low-acceptance cohorts under the
    /// 16-row projection step (4-way prose +20% on the M5 Max). **Default:
    /// ON**; `0` keeps every lane on its own window.
    dflash2_cohort_window_enabled,
    "AX_MLX_DFLASH2_COHORT_WINDOW"
);

env_flag!(
    /// Project packed DFlash2 hidden states with the standalone LM-head
    /// shape for each lane to isolate row-dependent verifier arithmetic.
    dflash2_cohort_lane_head_enabled,
    "AX_MLX_DFLASH2_COHORT_LANE_HEAD"
);

env_flag!(
    /// Coalesce two resident Flash Next greedy text pipelines for measurement.
    flash_next_direct_coalescing_enabled,
    "AX_MLX_FLASH_NEXT_DIRECT_COALESCING"
);

env_flag!(
    /// Yield after each physical forward in a resident Flash Next prefill.
    flash_next_prefill_split_enabled,
    "AX_MLX_FLASH_NEXT_PREFILL_SPLIT"
);

env_flag!(
    /// Reuse an audited Flash Next prefix at its existing 2,048-row prefill boundary.
    flash_next_fixed_prefix_extension_enabled,
    "AX_MLX_FLASH_NEXT_FIXED_PREFIX_EXTENSION"
);

env_flag!(
    /// Learn fixed Flash Next prefixes from completed follow-up requests.
    flash_next_learn_prefix_fork_enabled,
    "AX_MLX_FLASH_NEXT_LEARN_PREFIX_FORK"
);

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_COHORT` — batched DFlash2: when two or more decode
    /// requests of one engine step take a DFlash2 round, verify them in one
    /// row-packed target forward and one evaluation (`model::packed_verify`)
    /// instead of one round after another. Qwen 3.5/3.8 dense hybrid only.
    /// A lane's verify logits can differ in the last bits from a solo verify
    /// (kernels pick tiles by total rows), so greedy text may depend on how
    /// many requests run together. **Default: ON**; `0` restores per-request
    /// rounds.
    dflash2_cohort_enabled,
    "AX_MLX_DFLASH2_COHORT"
);

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_ASYNC_DRAFT` — submit the DFlash2 drafter graph to the
    /// GPU as soon as it is built, before the target verify graph is built.
    /// The drafter then runs while the host builds and MLX encodes the verify
    /// forward, instead of the GPU idling until the round's single eval
    /// (M5 Max: ~1 ms per solo round, several ms per cohort round).
    /// Token-identical: the same graph runs, only the submission point moves.
    /// **Default: ON**; `0` restores the single-eval round.
    dflash2_async_draft_enabled,
    "AX_MLX_DFLASH2_ASYNC_DRAFT"
);

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_PREDRAFT` — draft the next DFlash2 round as soon as a
    /// round's accepted tokens are known and submit that drafter graph to the
    /// GPU before the round's commit bookkeeping, telemetry, engine step and
    /// server delivery run. The next step then only builds the verify graph
    /// while the drafter is already running. A pre-draft that the next plan
    /// does not use (hand-off, budget, a different anchor) is rolled back to
    /// the drafter cursor it started from. Token-identical. **Default: ON**;
    /// `0` drafts at the start of each round.
    dflash2_predraft_enabled,
    "AX_MLX_DFLASH2_PREDRAFT"
);

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_HEAD_SUBSET` — the solo drafter projects its draft
    /// positions through the first 148,288 and the last 320 rows of the
    /// target's quantized LM head instead of all of it, which is about 60% of
    /// the head's bytes, while the last 64 tokens of the request (prompt and
    /// output) all lie in those rows. A draft outside them can then not be
    /// proposed, so text that has used such a token keeps the whole head. The
    /// target verify always reads the whole head: the emitted tokens are still
    /// the target's own. **Default: ON**; `0` drafts through the whole head.
    dflash2_head_subset_enabled,
    "AX_MLX_DFLASH2_HEAD_SUBSET"
);

env_flag!(
    /// `AX_MLX_DFLASH2_ROUND_TRACE` — one stderr line per DFlash2 round with
    /// the host-side split of the round (gap since the previous commit, draft
    /// build, cache clone, verify build, eval wait, commit), for host-overlap
    /// work. **Default: OFF.**
    dflash2_round_trace_enabled,
    "AX_MLX_DFLASH2_ROUND_TRACE"
);

/// `AX_MLX_DFLASH2_LOGIT_PROBE=position,left_id,right_id` captures two
/// verifier scores at one zero-based output position in an untimed rerun.
pub(crate) fn dflash2_logit_probe() -> Option<(usize, [u32; 2])> {
    static CACHED: OnceLock<Option<(usize, [u32; 2])>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        let value = std::env::var("AX_MLX_DFLASH2_LOGIT_PROBE").ok()?;
        let mut fields = value.split(',');
        let position = fields.next()?.parse().ok()?;
        let left = fields.next()?.parse().ok()?;
        let right = fields.next()?.parse().ok()?;
        (left != right && fields.next().is_none()).then_some((position, [left, right]))
    })
}

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_TOPK_KERNEL` — the DFlash2 candidate selector finds each
    /// position's top-k logits with one Metal kernel (a per-row selection)
    /// instead of `argpartition`, which sorts the whole 248K-entry row
    /// (0.45 ms per round at one lane, 2 ms at four on the M5 Max). Same
    /// candidate set; ties at the boundary take the lower token id.
    /// **Default: ON**; `0` restores `argpartition`.
    dflash2_topk_kernel_enabled,
    "AX_MLX_DFLASH2_TOPK_KERNEL"
);

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_DENSE_FULL_WINDOW` — on hosts with the NAX verify
    /// hand-off, dense targets verify the drafter's whole block every round
    /// instead of the adaptive window. **Default: ON**; `0` restores the
    /// adaptive window. `AX_MLX_DFLASH2_WINDOW` still takes precedence.
    dflash2_dense_full_window_enabled,
    "AX_MLX_DFLASH2_DENSE_FULL_WINDOW"
);

/// `AX_MLX_DFLASH2_WINDOW`: pin the DFlash2 verify window to this many rows
/// (anchor plus drafts, 3 to the drafter's block size). Unset or `0` lets the
/// per-request policy choose it from the observed acceptance. Read once per
/// process.
pub(crate) fn dflash2_window_override() -> Option<usize> {
    static CACHED: OnceLock<Option<usize>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("AX_MLX_DFLASH2_WINDOW")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|rows| *rows >= 3)
    })
}

/// Caps verifier rows per lane only when multiple requests share a DFlash2
/// forward. An explicit global verifier window takes precedence.
pub(crate) fn dflash2_cohort_max_rows() -> Option<usize> {
    static CACHED: OnceLock<Option<usize>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("AX_MLX_DFLASH2_COHORT_MAX_ROWS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|rows| *rows >= 3)
    })
}

env_flag!(
    /// Materialize partial-prefix linear state separately in DFlash2 round traces.
    dflash2_profile_replay_enabled,
    "AX_MLX_DFLASH2_PROFILE_REPLAY"
);

/// `AX_MLX_DFLASH2_CANDIDATE_TRACE=<path>`: append JSON lines to `<path>` for
/// the offline tree-verify simulator (`scripts/simulate_dflash2_tree.py`):
/// per solo DFlash2 draft, every position's top-k candidates, their drafter
/// logits and the selector's edge score for every pair of consecutive
/// candidates; per committed round, the tokens it emitted. Capture only: the
/// drafted chain and the committed tokens are unchanged. Costs one small
/// extra evaluation and host read per round. **Default: unset (off).** Read
/// once per process.
pub(crate) fn dflash2_candidate_trace_path() -> Option<&'static str> {
    static CACHED: OnceLock<Option<String>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            std::env::var("AX_MLX_DFLASH2_CANDIDATE_TRACE")
                .ok()
                .map(|raw| raw.trim().to_owned())
                .filter(|path| !path.is_empty())
        })
        .as_deref()
}

/// `AX_MLX_DFLASH2_TRACE_ACCEPT_CAP=<n>`: measurement aid for
/// `AX_MLX_DFLASH2_CANDIDATE_TRACE`. A solo linear DFlash2 round commits at
/// most `n` drafts, as if draft `n` had been rejected; `0` makes every round
/// emit only the target's own token, so the next round drafts from the very
/// next output position and one run records a draft at every position. The
/// emitted tokens are still the target's choices, but decoding is much slower
/// (up to one verify round per token). The window policy and the hand-off keep
/// reading the uncapped match count, so the request stays on DFlash2.
/// **Default: unset (no cap).** Read once per process.
pub(crate) fn dflash2_trace_accept_cap() -> Option<usize> {
    static CACHED: OnceLock<Option<usize>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("AX_MLX_DFLASH2_TRACE_ACCEPT_CAP")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
    })
}

/// `AX_MLX_DFLASH2_TREE_ROWS=<n>`: verify a draft tree of `n` rows (4 to 16)
/// in one target forward instead of one chain of the round's window; `0`
/// keeps the chain. The tree is grown best first from the drafter's
/// candidate table, so a round whose first choice misses can still accept a
/// runner-up and what follows it. Solo greedy rounds on the dense Qwen
/// gated-delta stack with the selector; everything else keeps the chain. The
/// committed tokens are still the target's own choices, but off-chain rows
/// see their keys in another order than a chain verify would, so sums can
/// differ in the last bits.
/// **Default: unset**, which is 8 rows where a NAX kernel serves the verify
/// projections (M5 or later) and the chain elsewhere: see
/// `dflash2_tree::tree_rows`. Read once per process.
///
/// `Some(0)` is the explicit chain, `None` unset or out of range.
pub(crate) fn dflash2_tree_rows_setting() -> Option<i32> {
    static CACHED: OnceLock<Option<i32>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("AX_MLX_DFLASH2_TREE_ROWS")
            .ok()
            .and_then(|raw| raw.trim().parse::<i32>().ok())
            .filter(|rows| {
                *rows == 0
                    || (4..=crate::linear_attention_ops::GATED_DELTA_TREE_MAX_ROWS).contains(rows)
            })
    })
}

/// Path to an optional fitted DFlash2 branch probability model.
pub(crate) fn dflash2_tree_calibration_path() -> Option<std::ffi::OsString> {
    std::env::var_os("AX_MLX_DFLASH2_TREE_CALIBRATION").filter(|path| !path.is_empty())
}

/// `AX_MLX_DFLASH2_BLOCK`: experimental. Draft and verify this many rows per
/// round (anchor plus drafts, 4 to 32) instead of the block size the drafter
/// checkpoint records (8). The drafter was trained at the recorded size; longer
/// blocks are a measurement switch for the lattice-tree port, not a tuned mode.
/// Unset or `0` keeps the checkpoint's block. Read once per process.
pub(crate) fn dflash2_block_override() -> Option<i32> {
    static CACHED: OnceLock<Option<i32>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("AX_MLX_DFLASH2_BLOCK")
            .ok()
            .and_then(|raw| raw.trim().parse::<i32>().ok())
            .filter(|rows| (4..=32).contains(rows))
    })
}

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_LANE_BATCHED_GDN` - in a row-packed DFlash2 cohort
    /// verify, consecutive lanes with the same row count run their gated-delta
    /// conv and recurrence in one fused dispatch per layer (each lane's state
    /// bound in place) instead of one dispatch per lane. Bit-identical
    /// (`lane_batched_fused_verify_matches_one_call_per_lane`).
    /// **Default: ON**; `0` restores one core per lane.
    dflash2_lane_batched_gdn_enabled,
    "AX_MLX_DFLASH2_LANE_BATCHED_GDN"
);

env_flag_default_on!(
    /// `AX_MLX_DFLASH2_FUSED_QKV` - stack each drafter layer's `q_proj`,
    /// `k_proj` and `v_proj` at load so the block rows take one matmul instead
    /// of three (read at load). Bit-identical for the default MXFP4 drafter;
    /// the bf16 drafter can differ by one ulp where the wider GEMM picks
    /// another tile. **Default: ON**; `0` keeps three projections.
    dflash2_fused_qkv_enabled,
    "AX_MLX_DFLASH2_FUSED_QKV"
);

env_flag!(
    /// `AX_MLX_DFLASH2_BF16` - keep the DFlash2 drafter in bf16 instead of
    /// quantizing its large matrices to MXFP4 at load (0.3% more tokens per
    /// round, about 25% slower drafting). **Default: OFF** (MXFP4).
    dflash2_bf16_enabled,
    "AX_MLX_DFLASH2_BF16"
);

env_flag!(
    /// `AX_MLX_TREE_VERIFY` - verify a DFlash2 draft as a tree of at most four
    /// nodes (top-2 tokens at the first two draft positions) instead of one
    /// linear chain. Each branch runs the canonical greedy verify on its own
    /// cache clone. **Default: OFF.** Unset, `0`, or any other non-truthy
    /// value keeps today's linear DFlash2 path.
    tree_verify_enabled,
    "AX_MLX_TREE_VERIFY"
);

pub(crate) use ax_engine_core::expert_stream_discount_ngram_enabled;

env_flag_default_on!(
    /// `AX_MLX_MTP_QUANTIZED_HEAD_DRAFT` - requantize a quantized target
    /// lm_head of at least 6 bits that is wider than the draft width (the
    /// 8-bit g64 head of the
    /// Qwen 3.8 27B MXFP4 / affine-4bit MTP packs) into a draft-only head at
    /// `AX_MLX_MTP_DENSE_HEAD_DRAFT_BITS` (default 3, group 64). The draft head
    /// reads the vocabulary projection once per draft step (1.35 GB at 8 bits
    /// on the 27B, three times per depth-3 round); verify still decides every
    /// token on the target head. M5 Max 128 GB, 27B MXFP4, 17 real prompts,
    /// greedy depth 3: 70.3 -> 77.2 tok/s at 3 bits (75.7 at 4 bits), 17/17
    /// outputs token-identical to MTP with the full-width head. The 4-bit
    /// Qwen 3.6 35B-A3B head is left
    /// alone: 3 bits measured +0.3% there.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_MTP_QUANTIZED_HEAD_DRAFT=0`).
    mtp_quantized_head_draft_enabled,
    "AX_MLX_MTP_QUANTIZED_HEAD_DRAFT"
);

env_flag_default_on!(
    /// `AX_MLX_MTP_PENALIZED_VERIFY` - keep Qwen linear MTP on for sampled
    /// requests (temperature > 0) that carry a repetition, presence or
    /// frequency penalty or a logit_bias. Each verify row is sampled on the
    /// host from the target logits processed with the committed history plus
    /// the drafts before it (the law direct decode samples from); the
    /// rejection residual and the bonus token use the same processed rows.
    /// No-repeat n-gram bans and greedy requests keep the direct route.
    /// M5 Max, 27B MXFP4, 17 real prompts, 256 tokens: Qwen's sampled
    /// settings (T 0.7, top_p 0.8, top_k 20, presence 1.5) decode at 47.7
    /// vs 29.3 tok/s on the direct route; at T 0.01 with presence 1.5 and
    /// repetition 1.05, 56.9 vs 33.5 tok/s, and the share of outputs equal to
    /// direct decode (10/17) matches unpenalised MTP against direct (10/17).
    ///
    /// **Default: ON** (kill-switch `AX_MLX_MTP_PENALIZED_VERIFY=0`).
    mtp_penalized_verify_enabled,
    "AX_MLX_MTP_PENALIZED_VERIFY"
);

env_flag!(
    /// `AX_MLX_QWEN4_EXP_VISION` - load the Qwen3-VL style vision tower a
    /// qwen4_exp pack ships (about 0.85 GB of BF16 on Qwen 3.8 Flash Next)
    /// so chat requests may carry images.
    ///
    /// **Default: OFF** while image input is an uncertified preview
    /// (`AX_MLX_QWEN4_EXP_VISION=1` loads the tower).
    qwen4_exp_vision_enabled,
    "AX_MLX_QWEN4_EXP_VISION"
);

env_flag_default_on!(
    /// `AX_MLX_LINEAR_PREFIX_GRID_RUNG` - on hybrid linear-attention models,
    /// also capture a prefix snapshot at the last prefill-chunk boundary of a
    /// completed prompt. Restore floors every multi-token warm extension to
    /// that chunk grid and linear state cannot be trimmed, so without this
    /// rung a sibling prompt or a follow-up turn finds only the block-aligned
    /// boundary snapshot and misses. The rung splits the cold prefill exactly
    /// on a chunk boundary it already crosses, so no chunk shape changes.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_LINEAR_PREFIX_GRID_RUNG=0`).
    linear_prefix_grid_rung_enabled,
    "AX_MLX_LINEAR_PREFIX_GRID_RUNG"
);

/// `AX_MLX_MTP_DENSE_HEAD_DRAFT_BITS` - width of the requantized draft-only
/// lm_head built for dense (unquantized) targets. Defaults to 3 (group 64);
/// accepts only `3` or `4`, and any other value falls back to the default.
/// The explicit `AX_MLX_MTP_DRAFT_LM_HEAD_BITS`/`_GROUP_SIZE` override and the
/// runtime spec still take precedence over this fallback.
pub(crate) fn mtp_dense_head_draft_bits() -> i32 {
    static CACHED: OnceLock<i32> = OnceLock::new();
    *CACHED.get_or_init(|| {
        mtp_dense_head_draft_bits_for(
            std::env::var("AX_MLX_MTP_DENSE_HEAD_DRAFT_BITS")
                .ok()
                .as_deref(),
        )
    })
}

/// Pure parser for `AX_MLX_MTP_DENSE_HEAD_DRAFT_BITS`: `3` or `4`, defaulting
/// to 3 for any other (including unset) value. Kept side-effect free so it can
/// be unit-tested without touching the process environment.
pub(crate) fn mtp_dense_head_draft_bits_for(raw: Option<&str>) -> i32 {
    match raw.map(str::trim) {
        Some("3") => 3,
        Some("4") => 4,
        _ => 3,
    }
}

env_flag!(
    /// `AX_MLX_MTP_FORCE_REQUESTED` — treat every pack as certified for
    /// *default-on* model MTP, bypassing the `axquant_runtime.json` `"mtp"`
    /// certification gate (`enabled_by_default` + `optimized`/measured
    /// speedup >= 1.0x). For formal benches and certification runs against
    /// packs whose metadata has not been stamped yet. Route safety
    /// (`MtpModelPolicy::route_safe`), `--ax-direct`, and `AX_NO_SPEC`
    /// still apply — this only neutralizes the certification check, it
    /// cannot resurrect an unsafe or explicitly disabled route.
    /// Default OFF.
    mtp_force_requested,
    "AX_MLX_MTP_FORCE_REQUESTED"
);

env_flag!(
    /// `AX_MLX_DENSE_WIDE_GEMV` — dense (unquantized) projections with a
    /// contiguous `[in, out]` `decode_weight_t` and 1..=8 leading rows take
    /// a multi-row Metal GEMV that reads each weight element once and FMAs
    /// it against every row. MLX has no dense analogue of `qmv_wide`, so
    /// the S=1→2 step on its steel GEMM costs ~1.97× (measured M3 Max) —
    /// this is the MTP-verify / small-cohort shape on dense lm_heads.
    /// Default OFF pending the formal A/B.
    dense_wide_gemv_enabled,
    "AX_MLX_DENSE_WIDE_GEMV"
);

env_flag!(
    /// `AX_MLX_EXACT_RMS_GATE_METAL` — keep the fused RMS+SiLU gate Metal
    /// kernels under the exact MTP profile instead of the blanket portable
    /// fallback. Default OFF: factory MXFP4 measured any Metal gate on
    /// MTP-on flipping token 41 vs MTP-off (`f4b5490d`), and the exact
    /// profile has skipped the gate for every pack (affine included) since.
    /// A/B lever: if that flip was multi-token SDPA reduction drift (now
    /// handled by the singleton-fold / per-position verify paths) rather
    /// than the gate kernel itself, this returns rms_norm+silu+multiply+
    /// astype per LA layer per step to one Metal dispatch.
    exact_rms_gate_metal_enabled,
    "AX_MLX_EXACT_RMS_GATE_METAL"
);

env_flag!(
    /// `AX_MLX_MTP_ASYNC_DRAFT` — schedule the greedy zero-gate MTP draft
    /// with `async_eval` and defer host token extraction to the start of the
    /// next decode cycle, overlapping the draft head's GPU forward with
    /// per-token host work (detokenization, stream emission).
    ///
    /// **Default: OFF** (opt-in via `AX_MLX_MTP_ASYNC_DRAFT=1`).
    ///
    /// Exactness-preserving: the identical lazy draft graph is evaluated;
    /// only the synchronization point moves. Engages under the exact profile
    /// or the explicit projected-replay profile, with the confidence gate
    /// disabled, non-stochastic drafting, and skip-state off — the regime
    mtp_async_draft_env,
    "AX_MLX_MTP_ASYNC_DRAFT"
);

/// Overlap greedy MTP draft with host work. Also engaged by throughput MTP.
pub(crate) fn mtp_async_draft_enabled() -> bool {
    mtp_async_draft_env() || qwen_linear_throughput_mtp_enabled()
}

env_flag!(
    /// `AX_MLX_GEMMA_DUAL_GATE_UP_METAL` — multi-token Gemma dense FFN dual
    /// gate/up affine-quantized Metal kernel with fused GEGLU product.
    ///
    /// **Default: OFF** (opt-in via `AX_MLX_GEMMA_DUAL_GATE_UP_METAL=1`).
    ///
    /// Profile residual (mbp-m5 pure Gemma 13.8k): gate_up dual qmm ~3.3s
    /// (~38% pure wall); thr≥1.15 needs ~11% pure cut. v1/v2 Metal regressed
    /// pure wall (X re-read / idle-thread K stride). v3 is tiled GEMM
    /// (BM×BN×BK, full-TG coop loads + fused gelu_approx*up). Production stays
    /// on two MLX qmm + Metal GEGLU until pure wall proves a ≥~7.5% cut.
    gemma_dual_gate_up_metal_enabled,
    "AX_MLX_GEMMA_DUAL_GATE_UP_METAL"
);

env_flag_default_on!(
    /// `AX_MLX_LAYER_SCALAR_FUSED_ADD` — fuse Gemma-family residual add plus
    /// scalar layer-scale multiply into one custom MLX Metal elementwise node.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_LAYER_SCALAR_FUSED_ADD=0`).
    ///
    /// Gemma 4 E2B ships one scalar per layer (`shape=[1]`). The unfused path
    /// emits `add` then `multiply` in every decoder layer for every direct
    /// decode token. This path only engages when both inputs have identical
    /// shape/dtype and the scalar has exactly one element; all other shapes use
    /// the normal broadcast-safe MLX ops.
    layer_scalar_fused_add_enabled,
    "AX_MLX_LAYER_SCALAR_FUSED_ADD"
);

env_flag_default_on!(
    /// `AX_MLX_GEMMA4_PER_LAYER_INPUT_GATE_COMPILE` — compile the exact
    /// Gemma4 per-layer-input `gelu_approx(gate) * input` decode activation.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_GEMMA4_PER_LAYER_INPUT_GATE_COMPILE=0`).
    ///
    /// Uses a fixed-shape closure because E2B/E4B decode is always
    /// `[1, 1, D]`; this avoids the shapeless GEGLU stream failure observed on
    /// older MLX releases while matching mlx-lm's compiled GELU activation.
    gemma4_per_layer_input_gate_compile_enabled,
    "AX_MLX_GEMMA4_PER_LAYER_INPUT_GATE_COMPILE"
);

env_flag!(
    /// `AX_MLX_FUSED_PREFILL_ATTENTION` — collapse the offset-0 multi-token
    /// prefill attention chain (attn RMSNorm → packed-QKV qmm → per-head QK
    /// norm → RoPE → maskless "causal" SDPA → o-proj qmm) into one C++ shim
    /// call per layer (mlxcel `fused_causal_prefill_attention` residual,
    /// mlx_cxx_bridge.cpp ~4028).
    ///
    /// **Default: OFF** (opt-in A/B). Phase-1 eligibility is strict: first
    /// chunk only (`token_offset == 0`, empty cache), packed affine QKV,
    /// Gemma-family text layers without KV sharing, mrope, value norm, rope
    /// freq tables, rings, or protected prefixes; sliding-window layers only
    /// when `seq <= window` (causal ≡ windowed there). SDPA runs in the
    /// model dtype via MLX fast SDPA rather than the portable
    /// full-precision route, so outputs are close-but-not-bit-identical —
    /// keep opt-in until a greedy token-exactness pass is recorded.
    fused_prefill_attention_enabled,
    "AX_MLX_FUSED_PREFILL_ATTENTION"
);

env_flag!(
    /// `AX_MLX_QWEN_FUSED_PREFILL_ATTENTION` — Qwen-family entry to the
    /// mlxcel `fused_causal_prefill_attention` residual (attn RMSNorm →
    /// QKV → QK-norm → RoPE → maskless causal SDPA → o-proj).
    ///
    /// **Default: OFF**. Offset-0 remasured p2048 895.52 vs 891.02 (2026-08-13);
    /// offset chunks crashed SSE. Gemma stays on `AX_MLX_FUSED_PREFILL_ATTENTION`
    /// (also OFF). Not an FFN host-fusion/compile lever.
    qwen_fused_prefill_attention_enabled,
    "AX_MLX_QWEN_FUSED_PREFILL_ATTENTION"
);

env_flag!(
    /// `AX_MLX_QWEN_LINEAR_ADD_RMS_NORM` — fuse `hidden + attn` with the
    /// pre-FFN RMSNorm on Qwen linear-attention layers (`add_rms_norm_pair`).
    ///
    /// **Default: OFF**. AXQ remasured p2048 890.38 vs 891.02 (2026-08-13).
    /// Full-attn `standard::layer_forward` already uses this pair.
    qwen_linear_add_rms_norm_enabled,
    "AX_MLX_QWEN_LINEAR_ADD_RMS_NORM"
);

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_INTERLAYER_ADD_RMS` — on Qwen linear→linear
    /// prefill boundaries, defer the post-FFN residual add and fuse it with
    /// the next layer's attn RMSNorm (`add_rms_norm_pair`).
    ///
    /// **Default: OFF**. Community p2048 904.845/858=1.054599 (0.996× standing
    /// 908.5, 2026-08-13). AXQ p2048 886.952/862.825=1.027962 (0.995× q2only).
    /// Same class as linear-attn add_rms wash. Not FFN compile.
    qwen_prefill_interlayer_add_rms_enabled,
    "AX_MLX_QWEN_PREFILL_INTERLAYER_ADD_RMS"
);

/// Whether Qwen generate prefill should fuse post-FFN add into the next
/// linear layer's attn RMSNorm.
pub(crate) fn should_qwen_prefill_interlayer_add_rms(model_family: &str, seq: i32) -> bool {
    should_qwen_prefill_interlayer_add_rms_for(
        qwen_prefill_interlayer_add_rms_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_qwen_prefill_interlayer_add_rms`].
pub(crate) fn should_qwen_prefill_interlayer_add_rms_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq > 1
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

/// Whether this linear layer should stash raw FFN for the next linear layer.
pub(crate) fn should_defer_qwen_prefill_ffn_residual(
    model_family: &str,
    seq: i32,
    layer_idx: usize,
    next_is_linear: bool,
    skip_post_attention_ffn: bool,
) -> bool {
    should_defer_qwen_prefill_ffn_residual_for(
        should_qwen_prefill_interlayer_add_rms(model_family, seq),
        next_is_linear,
        skip_post_attention_ffn,
        layer_idx,
    )
}

/// Pure helper for [`should_defer_qwen_prefill_ffn_residual`].
pub(crate) fn should_defer_qwen_prefill_ffn_residual_for(
    interlayer_enabled: bool,
    next_is_linear: bool,
    skip_post_attention_ffn: bool,
    layer_idx: usize,
) -> bool {
    interlayer_enabled && next_is_linear && !skip_post_attention_ffn && layer_idx < usize::MAX
}

/// Families whose full-attn prefill can use the fused causal chain.
pub(crate) fn fused_prefill_attention_family_supported(model_family: &str) -> bool {
    matches!(
        model_family,
        "gemma4" | "gemma4_vl" | "gemma3" | "qwen3_5" | "qwen3_next"
    )
}

env_flag_default_on!(
    /// `AX_MLX_GEMMA4_FUSED_PREFILL_ATTENTION_P128` — Gemma 4 contract p128
    /// only: attempt mlxcel `fused_causal_prefill_attention` (attn RMSNorm →
    /// packed QKV → QK-norm → RoPE → maskless causal SDPA → o-proj). Profile
    /// residual on `df-macbookpro-m5`: p128 prefill is layer-stack / first KV
    /// dominated; 80/96 layers are sliding with `seq <= window` so causal ≡
    /// windowed. Global `AX_MLX_FUSED_PREFILL_ATTENTION` stays OFF. Kill with
    /// `AX_MLX_GEMMA4_FUSED_PREFILL_ATTENTION_P128=0`.
    gemma4_fused_prefill_attention_p128_enabled,
    "AX_MLX_GEMMA4_FUSED_PREFILL_ATTENTION_P128"
);

/// Whether Gemma 4 contract p128 should attempt fused causal prefill attention.
pub(crate) fn should_gemma4_fused_prefill_p128(model_family: &str, seq: i32) -> bool {
    should_gemma4_fused_prefill_p128_for(
        gemma4_fused_prefill_attention_p128_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_gemma4_fused_prefill_p128`].
pub(crate) fn should_gemma4_fused_prefill_p128_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq == 128
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_unified"
        )
}

/// Fold Gemma sandwich `post_attention_layernorm` into the fused p128 C++
/// call so the first-KV layer does not pay a second RMS FFI after o-proj.
pub(crate) fn should_gemma4_fused_prefill_fold_post_norm(
    model_family: &str,
    seq: i32,
    has_post_norm: bool,
) -> bool {
    should_gemma4_fused_prefill_fold_post_norm_for(
        gemma4_fused_prefill_attention_p128_enabled(),
        model_family,
        seq,
        has_post_norm,
    )
}

/// Pure helper for [`should_gemma4_fused_prefill_fold_post_norm`].
pub(crate) fn should_gemma4_fused_prefill_fold_post_norm_for(
    fused_p128_enabled: bool,
    model_family: &str,
    seq: i32,
    has_post_norm: bool,
) -> bool {
    has_post_norm && should_gemma4_fused_prefill_p128_for(fused_p128_enabled, model_family, seq)
}

/// Sequence-aware entry used by the shipped layer forward.
pub(crate) fn fused_prefill_attention_should_try_for_seq(model_family: &str, seq: i32) -> bool {
    if !fused_prefill_attention_family_supported(model_family) {
        return false;
    }
    if model_family.starts_with("qwen") {
        return qwen_fused_prefill_attention_enabled();
    }
    if should_gemma4_fused_prefill_p128(model_family, seq) {
        return true;
    }
    fused_prefill_attention_enabled()
}

/// Qwen p2048's second 1024-token chunk crashed the offset fused
/// `qkv_rope_split` + `sdpa_oproj` pair. Offset-0 one-shot fuse stays on.
pub(crate) fn fused_prefill_qwen_skip_offset(model_family: &str, offset_chunk: bool) -> bool {
    model_family.starts_with("qwen") && offset_chunk
}

env_flag!(
    /// `AX_MLX_QWEN_SKIP_LINEAR_PREFILL_MASK` — do not materialize SDPA
    /// causal/offset masks for linear-attention layers.
    ///
    /// **Default: OFF**. Remasured binary `39ea84c7…` (2026-08-13): community
    /// p2048 904.629/858=1.054347; AXQ p2048 888.720/862.825=1.030012
    /// (0.997× q2only). Wash. Not FFN/add_rms/pipeline-block.
    qwen_skip_linear_prefill_mask_enabled,
    "AX_MLX_QWEN_SKIP_LINEAR_PREFILL_MASK"
);

/// Whether Qwen prefill should omit the SDPA mask on a linear-attn layer.
pub(crate) fn should_skip_linear_prefill_mask(model_family: &str, is_linear_layer: bool) -> bool {
    should_skip_linear_prefill_mask_for(
        qwen_skip_linear_prefill_mask_enabled(),
        model_family,
        is_linear_layer,
    )
}

/// Pure helper for [`should_skip_linear_prefill_mask`].
pub(crate) fn should_skip_linear_prefill_mask_for(
    enabled: bool,
    model_family: &str,
    is_linear_layer: bool,
) -> bool {
    enabled
        && is_linear_layer
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_EVAL_KV_ONLY` — on intermediate Qwen
    /// `forward_cache_only` chunks, `eval` KV + linear-state refs only.
    ///
    /// **Default: OFF**. Paired with skip-linear-mask; remasured wash
    /// (2026-08-13, `39ea84c7…`). Not the closed lazy-intermediate skip.
    qwen_prefill_eval_kv_only_enabled,
    "AX_MLX_QWEN_PREFILL_EVAL_KV_ONLY"
);

/// Whether an intermediate Qwen cache-only chunk should eval KV refs only.
pub(crate) fn should_qwen_prefill_eval_kv_only(
    model_family: &str,
    is_final_chunk: bool,
    total_tokens: usize,
) -> bool {
    should_qwen_prefill_eval_kv_only_for(
        qwen_prefill_eval_kv_only_enabled(),
        model_family,
        is_final_chunk,
        total_tokens,
    )
}

/// Pure helper for [`should_qwen_prefill_eval_kv_only`].
pub(crate) fn should_qwen_prefill_eval_kv_only_for(
    enabled: bool,
    model_family: &str,
    is_final_chunk: bool,
    total_tokens: usize,
) -> bool {
    enabled
        && !is_final_chunk
        && skip_cache_only_split_for_family(model_family, total_tokens)
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

env_flag_default_on!(
    /// `AX_MLX_EXACT_SIZE_FIRST_KV` — first prefill write stores K/V (and
    /// GLM-MLA latents) at the exact prompt length instead of
    /// `zeros` + `slice_update` into a `KV_CHUNK_TOKENS` (256) padded
    /// buffer.
    ///
    /// **Default: ON**. Contract p128 is the only Wave-1 prompt whose first
    /// write is not a 256-token multiple (`chunk_ceiling(128) == 256`).
    /// p512 / p2048 already take the aligned exact-store path, so the 2026-08-13
    /// p2048 remasure was a no-op. Kill with `AX_MLX_EXACT_SIZE_FIRST_KV=0`.
    exact_size_first_kv_enabled,
    "AX_MLX_EXACT_SIZE_FIRST_KV"
);

/// Whether a fresh-layer first write should store the prompt-sized buffer.
pub(crate) fn should_exact_size_first_kv(write_start: usize) -> bool {
    should_exact_size_first_kv_for(exact_size_first_kv_enabled(), write_start)
}

/// Pure helper for [`should_exact_size_first_kv`].
pub(crate) fn should_exact_size_first_kv_for(enabled: bool, write_start: usize) -> bool {
    enabled && write_start == 0
}

env_flag!(
    /// `AX_MLX_EXACT_SIZE_KV_GROW` — when a prefill chunk appends exactly
    /// at the current FA/MLA capacity and the new length is
    /// `KV_CHUNK_TOKENS`-aligned, `concatenate` old∥new instead of
    /// `zeros(new_cap)` + two `slice_update`s.
    ///
    /// **Default: OFF**. Remasured binary `1b4a9e67…` (2026-08-13): community
    /// p2048 903.997/858=1.053610; AXQ p2048 886.967/862.825=1.027980
    /// (0.995× q2only). Slight regression. Not FFN.
    exact_size_kv_grow_enabled,
    "AX_MLX_EXACT_SIZE_KV_GROW"
);

/// Whether a capacity-tight aligned grow should concatenate instead of zeros.
pub(crate) fn should_exact_size_kv_grow(
    write_start: usize,
    old_capacity: usize,
    write_end: usize,
    new_capacity: usize,
) -> bool {
    should_exact_size_kv_grow_for(
        exact_size_kv_grow_enabled(),
        write_start,
        old_capacity,
        write_end,
        new_capacity,
    )
}

/// Pure helper for [`should_exact_size_kv_grow`].
pub(crate) fn should_exact_size_kv_grow_for(
    enabled: bool,
    write_start: usize,
    old_capacity: usize,
    write_end: usize,
    new_capacity: usize,
) -> bool {
    enabled && write_start == old_capacity && write_end == new_capacity && write_end > old_capacity
}

env_flag!(
    /// `AX_MLX_SKIP_UNUSED_FULL_KV_VIEW_SLICE` — when the SDPA view is the
    /// entire FA backing buffer, return K/V directly instead of a no-op
    /// `slice`.
    ///
    /// **Default: OFF**. Remasured binary `6643006c…` (2026-08-13): community
    /// p2048 903.515/858=1.053048; AXQ p2048 887.394/862.825=1.028475
    /// (0.996× q2only). Wash. Not FFN.
    skip_unused_full_kv_view_slice_enabled,
    "AX_MLX_SKIP_UNUSED_FULL_KV_VIEW_SLICE"
);

/// Whether a full-buffer FA view can skip the identity slice.
pub(crate) fn should_skip_unused_full_kv_view_slice(
    view_start: usize,
    write_end: usize,
    capacity: usize,
) -> bool {
    should_skip_unused_full_kv_view_slice_for(
        skip_unused_full_kv_view_slice_enabled(),
        view_start,
        write_end,
        capacity,
    )
}

/// Pure helper for [`should_skip_unused_full_kv_view_slice`].
pub(crate) fn should_skip_unused_full_kv_view_slice_for(
    enabled: bool,
    view_start: usize,
    write_end: usize,
    capacity: usize,
) -> bool {
    enabled && view_start == 0 && write_end == capacity && capacity > 0
}

env_flag!(
    /// `AX_MLX_QWEN_SKIP_UNUSED_LA_OUT_RESHAPE` — after `rms_norm_gated`,
    /// skip `reshape([1,S,V])` when the tensor is already that shape
    /// before `out_proj` qmm.
    ///
    /// **Default: OFF**. Remasured binary `0928ddf1…` (2026-08-13): community
    /// p2048 904.239/858=1.053892; AXQ p2048 888.900/862.825=1.030221
    /// (0.998× q2only). Wash. Not the closed silu_mul fuse.
    qwen_skip_unused_la_out_reshape_enabled,
    "AX_MLX_QWEN_SKIP_UNUSED_LA_OUT_RESHAPE"
);

/// Whether LA `out_proj` can take `hidden` without a reshape.
pub(crate) fn should_skip_unused_la_out_reshape(shape: &[i32], seq: i32, value_dim: i32) -> bool {
    should_skip_unused_la_out_reshape_for(
        qwen_skip_unused_la_out_reshape_enabled(),
        shape,
        seq,
        value_dim,
    )
}

/// Pure helper for [`should_skip_unused_la_out_reshape`].
pub(crate) fn should_skip_unused_la_out_reshape_for(
    enabled: bool,
    shape: &[i32],
    seq: i32,
    value_dim: i32,
) -> bool {
    enabled && shape == [1, seq, value_dim]
}

env_flag!(
    /// `AX_MLX_QWEN_LA_REUSE_INITIAL_STATE_ZEROS` — reuse one Float32 zeros
    /// template for the initial gated-delta recurrent state instead of
    /// allocating `zeros` on every linear layer of p2048 chunk 1 (48
    /// identical shapes). Chunk 2 already has state. Not FFN, not
    /// GatedDelta tile/compile/contiguous.
    ///
    /// **Default: OFF**. Remasured binary `dc519b17…` (2026-08-13): community
    /// p2048 904.358/858=1.054032; AXQ p2048 888.016/862.825=1.029195
    /// (0.997× q2only). Wash. Not GatedDelta tile/compile/contiguous.
    qwen_la_reuse_initial_state_zeros_enabled,
    "AX_MLX_QWEN_LA_REUSE_INITIAL_STATE_ZEROS"
);

/// Whether the initial recurrent state should reuse a zeros template.
pub(crate) fn should_reuse_la_initial_state_zeros() -> bool {
    should_reuse_la_initial_state_zeros_for(qwen_la_reuse_initial_state_zeros_enabled())
}

/// Pure helper for [`should_reuse_la_initial_state_zeros`].
pub(crate) fn should_reuse_la_initial_state_zeros_for(enabled: bool) -> bool {
    enabled
}

env_flag!(
    /// `AX_MLX_PREFILL_CLEAR_CACHE_PER_CHUNK` — after each *intermediate*
    /// prefill chunk is evaluated, call MLX `clear_cache()` (return freelist
    /// to the OS / pool) before building the next chunk's graph.
    ///
    /// **Default: OFF**. Residual vs mlxcel `chunked_prefill_last_logits`
    /// (generate.rs / issue #672). On mbp-m5 pure Gemma 13.8k measured
    /// ~+1.9% cold wall vs final-only clear — thr path keeps final-only.
    /// Opt-in for peak-memory A/B.
    prefill_clear_cache_per_chunk_enabled,
    "AX_MLX_PREFILL_CLEAR_CACHE_PER_CHUNK"
);

/// `AX_MLX_PREFILL_TIME_DEBUG=1` — shared gate for prefill timing/engagement
/// diagnostics printed to stderr (see also the per-chunk build/eval split in
/// `generate.rs`). Diagnostic only.
pub(crate) fn prefill_time_debug_env() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| env_flag("AX_MLX_PREFILL_TIME_DEBUG"))
}

/// Multi-model (sibling-resident) prefill-rotation hint.
///
/// Set by the server when more than one model is resident. Ring-rotated
/// multi-token prefill keeps SWA layers at O(window + chunk) storage, which
/// the S1 dual-model contract (Qwen3.5-9B stream + Gemma 4 12B long prefill,
/// M5 Max) measured as a decisive win over ordered prefill: Qwen stream
/// 19.65 vs 17.74 tok/s and Gemma prefill leg 8096 vs 9141 ms. Exclusive
/// single-model sessions keep ordered prefill (the
/// `AX_MLX_ROTATING_SLIDING_PREFILL` doc records the long-decode ring-carry
/// cost that motivated the default), so this hint scopes the rotation to
/// exactly the topology where it wins. `AX_MLX_ROTATING_SLIDING_PREFILL=1`
/// still forces rotation everywhere; `=0` only clears the env opt-in, not
/// this hint.
static SIBLING_PREFILL_ROTATION: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Server hook: flag whether sibling models are resident (see
/// [`sibling_prefill_rotation`]).
pub fn set_sibling_prefill_rotation(enabled: bool) {
    SIBLING_PREFILL_ROTATION.store(enabled, std::sync::atomic::Ordering::Release);
}

/// Whether sibling-resident prefill rotation is currently requested.
///
/// `AX_MLX_SIBLING_PREFILL_ROTATION=0|off|false` hard-forces the hint off
/// (and `=1|on|true` forces it on) regardless of the server hook, so
/// A/B teardowns can isolate ring-rotated prefill storage. Unset keeps
/// the hint-driven behavior unchanged.
pub(crate) fn sibling_prefill_rotation() -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    match OVERRIDE.get_or_init(|| {
        std::env::var("AX_MLX_SIBLING_PREFILL_ROTATION")
            .ok()
            .and_then(|raw| match raw.trim().to_ascii_lowercase().as_str() {
                "0" | "off" | "false" => Some(false),
                "1" | "on" | "true" => Some(true),
                _ => None,
            })
    }) {
        Some(forced) => *forced,
        None => SIBLING_PREFILL_ROTATION.load(std::sync::atomic::Ordering::Acquire),
    }
}

env_flag_default_on!(
    /// `AX_MLX_ROTATING_SLIDING_DECODE` — use a rotating backing store for
    /// sliding-window KV layers on rollback-free direct greedy decode.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_ROTATING_SLIDING_DECODE=0`).
    ///
    /// This mirrors `mlx_lm`'s `RotatingKVCache` behavior for Gemma-family
    /// sliding-window layers once decode depth exceeds the window: SDPA sees a
    /// bounded window-sized backing store instead of a full-context buffer plus
    /// retained-window slice views. The runner only enables this for direct
    /// greedy decode, where no n-gram rollback or sampling replay is required.
    pub rotating_sliding_decode_enabled,
    "AX_MLX_ROTATING_SLIDING_DECODE"
);

env_flag!(
    /// `AX_MLX_ROTATING_SLIDING_PREFILL` — use rotating sliding-window KV
    /// during multi-token prefill (not only decode).
    ///
    /// **Default: OFF** (opt-in via `AX_MLX_ROTATING_SLIDING_PREFILL=1`).
    ///
    /// When enabled, prefill sizes rings as `window + prefill_chunk` so
    /// multi-token chunks fit the ring eligibility gate. That geometry cannot
    /// be safely shrunk for pure single-token decode without remapping, and
    /// keeping the oversized ring through long-context decode was measured to
    /// regress Gemma 4 decode@2048 by ~15–35% vs the 2026-07-14 pure-window
    /// path. Ordered prefill + pure window decode (default) restores that
    /// contract; enable this flag only for peak-memory A/B of long prefill.
    rotating_sliding_prefill_enabled,
    "AX_MLX_ROTATING_SLIDING_PREFILL"
);

env_flag_default_on!(
    /// `AX_MLX_ROTATING_BOUNDED_ROLLBACK` — extend rotating sliding-window
    /// KV to n-gram-active and sampled (non-greedy) requests via
    /// bounded-rollback rings.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_ROTATING_BOUNDED_ROLLBACK=0`); has no effect when
    /// `AX_MLX_ROTATING_SLIDING_DECODE=0` disables rotation entirely.
    ///
    /// Bounded rings allocate `window + slack` slots (slack covers the
    /// deepest n-gram verify forward, `MAX_DRAFT_LEN + 1`) so `trim_to` can
    /// roll back rejected draft tokens without reordering: a rolled-back
    /// token's successor rewrites the same `t % capacity` slot. SDPA over a
    /// bounded ring always carries a slot-validity mask
    /// (`create_ring_sliding_mask`). With this OFF, n-gram-active requests
    /// keep the pre-6.6.2 behavior: O(context) sliding-layer buffers with
    /// ordered window views; the rollback-free classes (direct sessions,
    /// sticky per-request n-gram disable) still rotate with pure
    /// window-sized rings.
    rotating_bounded_rollback_enabled,
    "AX_MLX_ROTATING_BOUNDED_ROLLBACK"
);

env_flag_default_on!(
    /// `AX_MLX_MULTI_TOKEN_WINDOW_VIEWS` — present sliding-window layers with a
    /// `window + seq - 1` retained K/V view on multi-token forwards (chunked
    /// prefill continuation chunks, n-gram verify, assistant-MTP verify)
    /// instead of the full-context view.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_MULTI_TOKEN_WINDOW_VIEWS=0`).
    ///
    /// Each query in a multi-token forward attends at most the `window` keys
    /// ending at its own position, so the chunk as a whole needs only the last
    /// `window + seq - 1` cached tokens. MLX masked SDPA does not skip
    /// masked-out K/V blocks, so the previous full-context view paid
    /// O(context) reads and scores per sliding layer per chunk — the dominant
    /// sliding-layer cost for long-context prefill and every speculative
    /// verify forward. `mlx_lm` gets the same bound from its
    /// `RotatingKVCache` prefill trim. Storage is unaffected (rollback and
    /// prefix-cache snapshots still see full backing buffers); only the view
    /// handed to SDPA and the matching mask width shrink. Multimodal
    /// media-overlay masks span the full context (media blocks may attend
    /// beyond the window), and the view width follows the hoisted mask, so
    /// those forwards keep full views.
    multi_token_window_views_enabled_env,
    "AX_MLX_MULTI_TOKEN_WINDOW_VIEWS"
);

/// Whether multi-token sliding layers use the retained window view.
///
/// Controlled by `AX_MLX_MULTI_TOKEN_WINDOW_VIEWS` (default ON). Pure-direct
/// rings and multi-token `window + seq - 1` views share geometry, so no
/// request-local override is required for Gemma assistant-MTP exactness.
pub(crate) fn multi_token_window_views_enabled() -> bool {
    multi_token_window_views_enabled_env()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoeMtBf16Identity {
    Folded,
    Gemma,
    DenseGemma,
}

thread_local! {
    static MOE_MT_BF16_IDENTITY: std::cell::Cell<Option<MoeMtBf16Identity>> =
        const { std::cell::Cell::new(None) };
}

/// MoE multi-token identity: keep SDPA/projections on bf16 singleton-compatible
/// path (no f32 multi-token upcast) so teacher-forced matches pure-direct.
#[must_use]
pub(crate) struct MoeMtBf16IdentityScope {
    prev: Option<MoeMtBf16Identity>,
}

impl Drop for MoeMtBf16IdentityScope {
    fn drop(&mut self) {
        MOE_MT_BF16_IDENTITY.with(|c| c.set(self.prev));
    }
}

pub(crate) fn scoped_moe_mt_bf16_identity(mode: MoeMtBf16Identity) -> MoeMtBf16IdentityScope {
    let prev = MOE_MT_BF16_IDENTITY.with(|current| current.replace(Some(mode)));
    MoeMtBf16IdentityScope { prev }
}

pub(crate) fn moe_mt_bf16_identity_enabled() -> bool {
    MOE_MT_BF16_IDENTITY.with(|current| {
        matches!(
            current.get(),
            Some(MoeMtBf16Identity::Folded | MoeMtBf16Identity::Gemma)
        )
    })
}

pub(crate) fn gemma_moe_mt_bf16_identity_enabled() -> bool {
    MOE_MT_BF16_IDENTITY.with(|current| current.get() == Some(MoeMtBf16Identity::Gemma))
}

pub(crate) fn gemma_dense_verify_identity_enabled() -> bool {
    MOE_MT_BF16_IDENTITY.with(|current| current.get() == Some(MoeMtBf16Identity::DenseGemma))
}

env_flag!(
    /// Opt in to affine projection kernels in the dense Gemma verifier.
    gemma_dense_verify_affine_requested,
    "AX_MLX_GEMMA_DENSE_VERIFY_AFFINE"
);

env_flag!(
    /// Also use affine FFN projections where the dense verifier supports them.
    gemma_dense_verify_affine_ffn_requested,
    "AX_MLX_GEMMA_DENSE_VERIFY_AFFINE_FFN"
);

pub(crate) fn gemma_dense_verify_affine_enabled() -> bool {
    gemma_dense_verify_identity_enabled() && gemma_dense_verify_affine_requested()
}

pub(crate) fn gemma_dense_verify_affine_ffn_enabled() -> bool {
    gemma_dense_verify_affine_enabled() && gemma_dense_verify_affine_ffn_requested()
}

env_flag!(
    /// `AX_MLX_GEMMA4_VERIFY_QMM_LM_HEAD` — route an eligible affine Gemma 4
    /// verifier language head through the skinny multi-row verify kernel.
    /// Admission-only until exactness and throughput are proven on the pin.
    gemma4_verify_qmm_lm_head_enabled,
    "AX_MLX_GEMMA4_VERIFY_QMM_LM_HEAD"
);

env_flag!(
    /// `AX_MLX_GEMMA_MT_PERPOS_FFN` — per-position dense FFN on short multi-token
    /// verify (seq 2..8). Improves 4-bit greedy exactness vs pure-direct but
    /// collapses multi-token speed (smokef12/17). Opt-in for 4-bit identity
    /// experiments; keep OFF for 6-bit / 31B formal Tier 2 speed.
    gemma_mt_perpos_ffn_enabled,
    "AX_MLX_GEMMA_MT_PERPOS_FFN"
);

env_flag_default_on!(
    /// `AX_MLX_MULTI_TOKEN_F32_ATTENTION` — upcast Q/K/V to f32 for SDPA on
    /// multi-token forwards (`seq > 1`) so teacher-forced verify stays closer
    /// to sequential singleton decode under bf16 accumulation drift.
    ///
    /// **Default: ON** for Gemma assistant-MTP Tier 2 greedy exactness
    /// (period-6 cycle-break near-ties). Kill-switch via
    /// `AX_MLX_MULTI_TOKEN_F32_ATTENTION=0`. Singleton decode (`seq == 1`) stays
    /// bf16 (enabling f32 on pure-direct regressed 12B6 general exactness).
    multi_token_f32_attention_enabled,
    "AX_MLX_MULTI_TOKEN_F32_ATTENTION"
);

env_flag_default_on!(
    /// `AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_F32_SDPA` — keep Gemma 4 contract
    /// prefill (`seq >= 128`) SDPA in the model dtype. The default-ON
    /// `AX_MLX_MULTI_TOKEN_F32_ATTENTION` upcast is for short teacher-forced
    /// MTP verify (`seq` 2..=8). On Gemma 4 p128 that upcast runs on every
    /// full-attention layer (96 on 12B) for a one-shot prefill mlxcel never
    /// pays. Decode `seq==1` and short MTP verify stay on f32. Not an MLP
    /// compile and not an attn-norm/QKV fuse. Kill with
    /// `AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_F32_SDPA=0`.
    gemma4_prefill_skip_unused_f32_sdpa_enabled,
    "AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_F32_SDPA"
);

/// Whether Gemma 4 contract prefill should skip the unused f32 SDPA upcast.
pub(crate) fn should_gemma4_prefill_skip_unused_f32_sdpa(model_family: &str, seq: i32) -> bool {
    should_gemma4_prefill_skip_unused_f32_sdpa_for(
        gemma4_prefill_skip_unused_f32_sdpa_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_gemma4_prefill_skip_unused_f32_sdpa`].
pub(crate) fn should_gemma4_prefill_skip_unused_f32_sdpa_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= 128
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_unified"
        )
}

env_flag_default_on!(
    /// `AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_EMBED_CLIP` — skip the token-id
    /// `clip` before embedding gather on Gemma 4 contract prefill
    /// (`seq >= 128`). The clip exists so out-of-range client ids cannot
    /// read past the table; bench / generate prompts are in-range, and
    /// mlxcel never pays this gather-prep. Decode and short MTP verify
    /// keep the clip. Not an FFN compile. Kill with
    /// `AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_EMBED_CLIP=0`.
    gemma4_prefill_skip_unused_embed_clip_enabled,
    "AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_EMBED_CLIP"
);

env_flag_default_on!(
    /// `AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_LAST_RESIDUAL` — on the last
    /// transformer layer of Gemma 4 contract prefill (`seq >= 128`), slice
    /// residual inputs to the last token *before* add + pre-FFN RMSNorm.
    /// Fused causal still emits a full-seq last-layer `attn_proj`; the
    /// last-only FFN only needs the last residual row, so the prefix add
    /// is unused work mlxcel's lazy eval never pays. Does not
    /// `async_eval` and does not take last-query (that left fused and
    /// remasured wash). Decode and short MTP keep add-then-slice. Kill
    /// with `AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_LAST_RESIDUAL=0`.
    gemma4_prefill_skip_unused_last_residual_enabled,
    "AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_LAST_RESIDUAL"
);

env_flag!(
    /// `AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_LAST_FFN_PACKED` — on the last
    /// transformer layer of Gemma 4 contract prefill (`seq >= 128`), skip
    /// packed prefill qmm for the last-only 1-token FFN.
    ///
    /// **Default: OFF**. Remasured on `df-macbookpro-m5` (2026-08-15,
    /// `gemma4-axq-v7-lastffn` + repeat): 12B p128 647.28/657.70 vs fused
    /// 651.57/659.48 (0.982× / 0.997×). Leaving packed for a split last
    /// FFN does not move 1.10× and dipped the first fleet. Decode
    /// unharmed. Keep opt-in only.
    gemma4_prefill_skip_unused_last_ffn_packed_enabled,
    "AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_LAST_FFN_PACKED"
);

/// Whether Gemma 4 last-only prefill should skip unused packed prefill FFN.
pub(crate) fn should_gemma4_prefill_skip_unused_last_ffn_packed(
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    should_gemma4_prefill_skip_unused_last_ffn_packed_for(
        gemma4_prefill_skip_unused_last_ffn_packed_enabled(),
        model_family,
        last_position_only,
        seq,
    )
}

/// Pure helper for [`should_gemma4_prefill_skip_unused_last_ffn_packed`].
pub(crate) fn should_gemma4_prefill_skip_unused_last_ffn_packed_for(
    enabled: bool,
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    enabled
        && last_position_only
        && seq >= 128
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_unified"
        )
}

/// Whether Gemma 4 last-only prefill should skip unused prefix residual add.
pub(crate) fn should_gemma4_prefill_skip_unused_last_residual(
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    should_gemma4_prefill_skip_unused_last_residual_for(
        gemma4_prefill_skip_unused_last_residual_enabled(),
        model_family,
        last_position_only,
        seq,
    )
}

/// Pure helper for [`should_gemma4_prefill_skip_unused_last_residual`].
pub(crate) fn should_gemma4_prefill_skip_unused_last_residual_for(
    enabled: bool,
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    enabled
        && last_position_only
        && seq >= 128
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_unified"
        )
}

env_flag_default_on!(
    /// `AX_MLX_GEMMA4_PREFILL_BF16_EMBED` — dequantize Gemma 4 AXQ embed
    /// rows straight to BF16 on contract prefill (`seq >= 128`) and skip
    /// the follow-on `astype(..., bfloat16)` when the gather is already
    /// BF16. AXQ `embed_tokens` is 8-bit; the default path dequants to f32
    /// then casts. mlxcel never pays that unused f32 table. Does not
    /// `async_eval` and does not split the fused layer graph. Decode and
    /// short MTP keep f32 dequant + cast. Kill with
    /// `AX_MLX_GEMMA4_PREFILL_BF16_EMBED=0`.
    gemma4_prefill_bf16_embed_enabled,
    "AX_MLX_GEMMA4_PREFILL_BF16_EMBED"
);

/// Whether Gemma 4 contract prefill should dequant embeddings to BF16.
pub(crate) fn should_gemma4_prefill_bf16_embed(model_family: &str, seq: i32) -> bool {
    should_gemma4_prefill_bf16_embed_for(gemma4_prefill_bf16_embed_enabled(), model_family, seq)
}

/// Pure helper for [`should_gemma4_prefill_bf16_embed`].
pub(crate) fn should_gemma4_prefill_bf16_embed_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= 128
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_unified"
        )
}

/// Whether Gemma 4 contract prefill should skip the unused embed-id clip.
pub(crate) fn should_gemma4_prefill_skip_unused_embed_clip(model_family: &str, seq: i32) -> bool {
    should_gemma4_prefill_skip_unused_embed_clip_for(
        gemma4_prefill_skip_unused_embed_clip_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_gemma4_prefill_skip_unused_embed_clip`].
pub(crate) fn should_gemma4_prefill_skip_unused_embed_clip_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= 128
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_unified"
        )
}

env_flag_default_on!(
    /// `AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_LAYER_MASKS` — skip the per-forward
    /// `build_layer_masks_for_forward` hoist on Gemma 4 contract prefill
    /// (`seq >= 128`) when every layer would resolve to `None`. Fresh p128
    /// (and p512) sit inside the 1024-token sliding window, fused causal
    /// prefill is maskless, and `attention_mask_array` already returns
    /// `None`. mlxcel never allocates this per-layer `Vec`. Decode, short
    /// MTP verify, offset chunks, rotating rings, and `seq > window`
    /// (p2048) keep the hoist. Kill with
    /// `AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_LAYER_MASKS=0`.
    gemma4_prefill_skip_unused_layer_masks_enabled,
    "AX_MLX_GEMMA4_PREFILL_SKIP_UNUSED_LAYER_MASKS"
);

/// Whether Gemma 4 contract prefill should skip the unused layer-mask hoist.
pub(crate) fn should_gemma4_prefill_skip_unused_layer_masks(
    model_family: &str,
    seq: i32,
    key_len: usize,
    min_sliding_window: Option<usize>,
    rotating_slack: usize,
) -> bool {
    should_gemma4_prefill_skip_unused_layer_masks_for(
        gemma4_prefill_skip_unused_layer_masks_enabled(),
        model_family,
        seq,
        key_len,
        min_sliding_window,
        rotating_slack,
    )
}

/// Pure helper for [`should_gemma4_prefill_skip_unused_layer_masks`].
pub(crate) fn should_gemma4_prefill_skip_unused_layer_masks_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
    key_len: usize,
    min_sliding_window: Option<usize>,
    rotating_slack: usize,
) -> bool {
    if !enabled || rotating_slack > 0 || seq < 128 {
        return false;
    }
    if !matches!(
        model_family.to_ascii_lowercase().as_str(),
        "gemma4" | "gemma4_unified"
    ) {
        return false;
    }
    let seq_u = seq as usize;
    if key_len.saturating_sub(seq_u) > 0 {
        return false;
    }
    !matches!(min_sliding_window, Some(window) if seq_u > window)
}

env_flag!(
    /// `AX_MLX_GEMMA4_PREFILL_PIPELINE_HINT_P128` — after every non-final
    /// Gemma 4 contract-p128 layer, `async_eval(hidden)` so MLX can start
    /// layer N while the host builds N+1 (mlxcel `pipeline_hint` /
    /// `MLXCEL_PIPELINE_GRANULARITY=layer`).
    ///
    /// **Default: OFF**. Remasured on `df-macbookpro-m5` (2026-08-15,
    /// `gemma4-axq-v7-pipehint` + repeat): 12B p128 609.66/610.59 vs fused
    /// 651.57/659.48 (0.924× / 0.926×). 26B p128 0.978/0.980 vs baseline.
    /// Per-layer `async_eval` splits the fused lazy graph and undoes the
    /// skip-f32+fused win. Decode and p512/p2048 were unharmed. Keep
    /// opt-in only.
    gemma4_prefill_pipeline_hint_p128_enabled,
    "AX_MLX_GEMMA4_PREFILL_PIPELINE_HINT_P128"
);

env_flag!(
    /// `AX_MLX_GEMMA4_PREFILL_LAST_QUERY_P128` — on the last transformer
    /// layer of Gemma 4 contract p128, write full K/V then run Q / SDPA /
    /// o_proj on the last token only. Does **not** `async_eval` mid-graph.
    ///
    /// **Default: OFF**. Remasured on `df-macbookpro-m5` (2026-08-15,
    /// `gemma4-axq-v7-lastquery` + repeat): 12B p128 654.41/654.66 vs fused
    /// 651.57/659.48 (0.992× / 0.993×). One last-layer Q/SDPA/o_proj skip
    /// does not move 1.10× and leaves fused for a portable last layer.
    /// Decode unharmed. Keep opt-in only.
    gemma4_prefill_last_query_p128_enabled,
    "AX_MLX_GEMMA4_PREFILL_LAST_QUERY_P128"
);

/// Whether Gemma 4 last-only p128 should skip unused prefix Q / SDPA / o_proj.
pub(crate) fn should_gemma4_prefill_last_query_p128(
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    should_gemma4_prefill_last_query_p128_for(
        gemma4_prefill_last_query_p128_enabled(),
        model_family,
        last_position_only,
        seq,
    )
}

/// Pure helper for [`should_gemma4_prefill_last_query_p128`].
pub(crate) fn should_gemma4_prefill_last_query_p128_for(
    enabled: bool,
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    enabled
        && last_position_only
        && seq == 128
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_unified"
        )
}

/// Whether Gemma 4 contract p128 should submit a per-layer pipeline hint.
pub(crate) fn should_gemma4_prefill_pipeline_hint_p128(
    model_family: &str,
    seq: usize,
    layer_idx: usize,
    total_layers: usize,
) -> bool {
    should_gemma4_prefill_pipeline_hint_p128_for(
        gemma4_prefill_pipeline_hint_p128_enabled(),
        model_family,
        seq,
        layer_idx,
        total_layers,
    )
}

/// Pure helper for [`should_gemma4_prefill_pipeline_hint_p128`].
pub(crate) fn should_gemma4_prefill_pipeline_hint_p128_for(
    enabled: bool,
    model_family: &str,
    seq: usize,
    layer_idx: usize,
    total_layers: usize,
) -> bool {
    enabled
        && seq == 128
        && total_layers > 0
        && layer_idx + 1 < total_layers
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_unified"
        )
}

env_flag_default_on!(
    /// `AX_MLX_DENSE_LONG_MT_BF16_FOLD` — dense multi-token long history
    /// (`key_len >= 512`) uses the same bf16 singleton-query fold as MoE
    /// multi-token, avoiding full-history f32 K/V upcast.
    ///
    /// **Default: ON** for Gemma 12B/31B agent long Tier 2 speed (dense-sing-v4
    /// was exact under f32 fold at ~0.91× weighted). Kill-switch via
    /// `AX_MLX_DENSE_LONG_MT_BF16_FOLD=0` restores the prior f32 long fold.
    /// Short multi-token still uses f32 batched SDPA for general exactness.
    dense_long_mt_bf16_fold_enabled_env,
    "AX_MLX_DENSE_LONG_MT_BF16_FOLD"
);

thread_local! {
    static DENSE_LONG_MT_LAYER_SCOPE: Cell<Option<usize>> = const { Cell::new(None) };
    static DENSE_LONG_MT_F32_RANGE_SCOPE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

#[must_use]
pub(crate) struct DenseLongMtLayerScope {
    previous: Option<usize>,
}

impl Drop for DenseLongMtLayerScope {
    fn drop(&mut self) {
        DENSE_LONG_MT_LAYER_SCOPE.with(|current| current.set(self.previous));
    }
}

pub(crate) fn scoped_dense_long_mt_layer(layer_idx: usize) -> DenseLongMtLayerScope {
    let previous = DENSE_LONG_MT_LAYER_SCOPE.with(|current| {
        let previous = current.get();
        current.set(Some(layer_idx));
        previous
    });
    DenseLongMtLayerScope { previous }
}

#[must_use]
pub(crate) struct DenseLongMtF32RangeScope {
    previous: Option<(usize, usize)>,
}

impl Drop for DenseLongMtF32RangeScope {
    fn drop(&mut self) {
        DENSE_LONG_MT_F32_RANGE_SCOPE.with(|current| current.set(self.previous));
    }
}

pub(crate) fn scoped_dense_long_mt_f32_range(
    start: usize,
    count: usize,
) -> DenseLongMtF32RangeScope {
    let previous = DENSE_LONG_MT_F32_RANGE_SCOPE.with(|current| {
        let previous = current.get();
        current.set(Some((start, count)));
        previous
    });
    DenseLongMtF32RangeScope { previous }
}

fn dense_long_mt_bf16_fold_enabled_for(
    enabled: bool,
    layer_idx: Option<usize>,
    f32_range: Option<(usize, usize)>,
) -> bool {
    enabled
        && !layer_idx.is_some_and(|layer_idx| {
            f32_range.is_some_and(|(start, count)| {
                layer_idx >= start && layer_idx < start.saturating_add(count)
            })
        })
}

pub(crate) fn dense_long_mt_bf16_fold_enabled() -> bool {
    dense_long_mt_bf16_fold_enabled_for(
        dense_long_mt_bf16_fold_enabled_env(),
        DENSE_LONG_MT_LAYER_SCOPE.with(Cell::get),
        DENSE_LONG_MT_F32_RANGE_SCOPE.with(Cell::get),
    )
}

env_flag!(
    /// `AX_MLX_DIRECT_CPP_GEMMA4_POST_ATTN_FFN` — opt-in direct C++ route for
    /// Gemma4 dense post-attention residual + FFN + layer-scalar orchestration.
    ///
    /// **Default: OFF — real-model A/B rejected promotion (2026-06-11).** The P0
    /// clean microbench artifact showed this large-block boundary beating the
    /// portable Rust/MLX FFI composition, but the full A/B on the two models that
    /// can engage the route (Gemma 4 31B and 12B 4-bit, `all_hits`) regressed
    /// decode to 0.89-0.97x and prefill to 0.91-0.98x;
    /// `check_direct_gemma4_ffn_route_promotion.py` decision: `not_promoted`.
    /// E2B/E4B (per-layer-embedding weights) and 26B-A4B (MoE router) cannot take
    /// the route at all. Artifacts:
    /// `benchmarks/results/inference/mlx-inference/2026-06-11-gemma4-ffn-route-ab/`.
    /// The production route is guarded to dense packed-quantized Gemma4 layers
    /// without per-layer input gating, profiling, last-position slicing, or
    /// active weight rotation.
    direct_cpp_gemma4_post_attn_ffn_enabled,
    "AX_MLX_DIRECT_CPP_GEMMA4_POST_ATTN_FFN"
);

env_flag!(
    /// `AX_MLX_DENSE_QMATMUL_RMS_NORM` — fuse the dense FFN down-projection
    /// and post-FFN RMSNorm into one C++ call (mlxcel post_feedforward_ln sits
    /// on FFN out before residual add; AX fuses down qmm + that rms).
    ///
    /// **Default: OFF**. First pure A/B on mbp-m5 looked ~6% faster but a
    /// 3-rep confirm (2026-07-25 pure-qmm-rms-confirm) was median ~1.00×
    /// (thermal noise). Prior Gemma 4 31B decode A/B also ~0.45% slower.
    /// Opt-in only until a cool multi-rep pure win holds.
    dense_qmatmul_rms_norm_enabled,
    "AX_MLX_DENSE_QMATMUL_RMS_NORM"
);

env_flag!(
    /// `AX_MLX_O_PROJ_QMATMUL_RMS_NORM` — fuse attention `o_proj` quantized
    /// matmul with Gemma sandwich `post_attention_layernorm` into one C++ call
    /// (`quantized_matmul_rms_norm`). Profile residual: pure Gemma 13.8k
    /// `post_attn_output_proj` ~0.78s (larger than rope_kv ~0.54s).
    ///
    /// mlxcel keeps `o_proj.forward` then `post_attention_layernorm.forward`
    /// as separate ops (`gemma4.rs` project_output + layer residual).
    ///
    /// **Default: OFF** (opt-in pure A/B). Only applies when `attn_post_norm`
    /// is present and there is no attention output gate.
    o_proj_qmatmul_rms_norm_enabled,
    "AX_MLX_O_PROJ_QMATMUL_RMS_NORM"
);

env_flag!(
    /// `AX_MLX_ATTN_NORM_QKV_FUSE` — fuse attention input RMSNorm with the
    /// packed dense QKV quantized matmul into one C++ call
    /// (`rms_norm_quantized_matmul`). Profile residual: pure Gemma 13.8k
    /// `pre_sdpa_qkv_proj` ~1.07s (next largest after gate_up / down / o_proj).
    ///
    /// mlxcel: `input_layernorm.forward` then separate Q/K/V (or opt-in fused
    /// QKV) — no norm+proj fuse (`gemma4.rs` layer residual).
    ///
    /// **Default: OFF** (opt-in pure A/B). Requires packed QKV + scales.
    attn_norm_qkv_fuse_enabled,
    "AX_MLX_ATTN_NORM_QKV_FUSE"
);

env_flag!(
    /// `AX_MLX_QWEN_ATTN_NORM_QKV_FUSE` — Qwen full-attn: fuse `attn_norm`
    /// with packed QKV `quantized_matmul` via `rms_norm_quantized_matmul`.
    ///
    /// **Default: OFF**. Four-lane remasure (binary `544a8b5d…`, 2026-08-13):
    /// community p2048 906.020/858.000=1.055968 (3d FAIL; 0.997× standing
    /// 908.5). p128 463.775 vs standing 472.770 (regression). AXQ --ax-direct
    /// panicked (`portable path materializes attn_norm`) when exact skipped
    /// the fuse after `normed` was cleared. Gemma stays OFF.
    qwen_attn_norm_qkv_fuse_enabled,
    "AX_MLX_QWEN_ATTN_NORM_QKV_FUSE"
);

env_flag_default_on!(
    /// `AX_MLX_GEMMA4_ATTN_NORM_QKV_FUSE_P128` — Gemma 4 contract p128 only:
    /// fuse `attn_norm` into the packed QKV `quantized_matmul` via
    /// `rms_norm_quantized_matmul`. Profile residual on `df-macbookpro-m5`:
    /// p128 prefill is forward-dominated; `pre_sdpa_qkv_proj` is the next
    /// named band after FFN (not another MLP compile). 80/96 Gemma 4 AXQ
    /// layers already hold packed QKV. p512/p2048 stay on the portable
    /// rms-then-qmm path. Kill with `AX_MLX_GEMMA4_ATTN_NORM_QKV_FUSE_P128=0`.
    gemma4_attn_norm_qkv_fuse_p128_enabled,
    "AX_MLX_GEMMA4_ATTN_NORM_QKV_FUSE_P128"
);

/// Whether Gemma 4 contract p128 should fuse attn RMSNorm into packed QKV.
pub(crate) fn should_gemma4_attn_norm_qkv_fuse_p128_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq == 128
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_unified"
        )
}

/// Whether this family should fuse attn RMSNorm into packed QKV qmm.
pub(crate) fn should_attn_norm_qkv_fuse(model_family: &str, seq: i32) -> bool {
    should_attn_norm_qkv_fuse_for(
        qwen_attn_norm_qkv_fuse_enabled(),
        attn_norm_qkv_fuse_enabled(),
        gemma4_attn_norm_qkv_fuse_p128_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_attn_norm_qkv_fuse`].
pub(crate) fn should_attn_norm_qkv_fuse_for(
    qwen_enabled: bool,
    global_enabled: bool,
    gemma4_p128_enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    if model_family.eq_ignore_ascii_case("qwen3_5") {
        return qwen_enabled;
    }
    if should_gemma4_attn_norm_qkv_fuse_p128_for(gemma4_p128_enabled, model_family, seq) {
        return true;
    }
    global_enabled
}

/// Whether the fused rms+QKV call will run. Exact / moe-mt identity skip
/// the fuse and still need a standalone `attn_norm`.
pub(crate) fn should_call_attn_norm_qkv_fuse(
    family_enabled: bool,
    packed_qkv: bool,
    has_kv_source: bool,
    skip_fuse: bool,
) -> bool {
    family_enabled && packed_qkv && !has_kv_source && !skip_fuse
}

env_flag!(
    /// `AX_MLX_DUAL_QMM_GEGLU` — multi-token split dense FFN: one C++ call for
    /// `gelu_approx(qmm(x,gate)) * qmm(x,up)` (no mx::compile). Profile residual:
    /// pure Gemma 13.8k `post_attn_ffn_gate_up` ~3.3s (only stage with thr≥21
    /// pure-cut headroom after measured rejects).
    ///
    /// mlxcel multi-token bits=8: two `UnifiedLinear::forward` +
    /// `compiled_geglu_approx_activation` (gemma4.rs ~917–920). Custom dual
    /// Metal (v1/v2) and dual-qmm compile already rejected on mbp-m5; this is
    /// the remaining host-FFI collapse of that same sequence.
    ///
    /// **Default: OFF** (opt-in pure A/B). Production stays portable dual qmm +
    /// Metal GEGLU.
    dual_qmm_geglu_enabled,
    "AX_MLX_DUAL_QMM_GEGLU"
);

env_flag!(
    /// `AX_MLX_ASYNC_DUAL_GATE_UP` — after multi-token dual gate/up qmm graphs
    /// are built (portable or shape-compiled), `async_eval([gate, up])` before
    /// GEGLU so both matmuls submit as one Metal command group.
    ///
    /// Profile residual: pure Gemma `post_attn_ffn_gate_up` ~3.26s. mlxcel
    /// multi-token bits=8 builds both `UnifiedLinear::forward` qmm then
    /// `compiled_geglu` (gemma4.rs ~917–920); MLX can schedule the pair when
    /// they share one eval frontier. AX otherwise may materialize gate then up
    /// serially through Metal GEGLU deps.
    ///
    /// **Default: OFF** (opt-in pure A/B under cache_eval).
    async_dual_gate_up_enabled,
    "AX_MLX_ASYNC_DUAL_GATE_UP"
);

env_flag!(
    /// `AX_MLX_GEMMA4_ASYNC_DUAL_GATE_UP_P128` — co-submit Gemma 4 split
    /// gate/up qmm with `async_eval` at contract p128 so MLX can schedule the
    /// pair as one Metal command group (mlxcel builds both `UnifiedLinear`
    /// then activation). Global `AX_MLX_ASYNC_DUAL_GATE_UP` stays OFF.
    /// Decode and short MTP verify (`seq < 128`) stay serial.
    ///
    /// **Default: OFF**. Remasured wash/dip on `df-macbookpro-m5` (2026-08-15)
    /// versus the skip-f32 + fused-p128 stack. Mid-graph `async_eval` is not
    /// part of the winning default. Keep opt-in only.
    gemma4_async_dual_gate_up_p128_enabled,
    "AX_MLX_GEMMA4_ASYNC_DUAL_GATE_UP_P128"
);

/// Whether Gemma 4 contract p128 should async-submit split gate/up.
pub(crate) fn should_gemma4_async_dual_gate_up_p128(model_family: &str, seq: i32) -> bool {
    should_gemma4_async_dual_gate_up_p128_for(
        gemma4_async_dual_gate_up_p128_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_gemma4_async_dual_gate_up_p128`].
pub(crate) fn should_gemma4_async_dual_gate_up_p128_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq == 128
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_unified"
        )
}

env_flag!(
    /// `AX_MLX_GEMMA4_ASYNC_FIRST_KV_P128` — after the contract-p128 first KV
    /// write, `async_eval` the stored K/V so MLX can start that layer's first-KV
    /// / fused-attention graph while the host encodes the residual + FFN.
    ///
    /// **Default: OFF**. Remasured on `df-macbookpro-m5` (2026-08-15,
    /// `gemma4-axq-v7-asynckv` + repeat): 12B p128 616.45/624.15 vs fused-p128
    /// 651.57/659.48 (0.946× / 0.958×). The submit undoes the fused-p128 win.
    /// Decode unchanged. Keep opt-in only.
    gemma4_async_first_kv_p128_enabled,
    "AX_MLX_GEMMA4_ASYNC_FIRST_KV_P128"
);

/// Whether Gemma 4 contract p128 should async-submit the first KV write.
pub(crate) fn should_gemma4_async_first_kv_p128(model_family: &str, seq: i32) -> bool {
    should_gemma4_async_first_kv_p128_for(gemma4_async_first_kv_p128_enabled(), model_family, seq)
}

/// Pure helper for [`should_gemma4_async_first_kv_p128`].
pub(crate) fn should_gemma4_async_first_kv_p128_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq == 128
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_unified"
        )
}

env_flag!(
    /// `AX_MLX_GEMMA4_DUAL_STREAM_GATE_UP_P128` — issue Gemma 4 split gate/up
    /// qmm on two process-static GPU streams at contract p128 so M5 Max can
    /// overlap the pair (mlxcel still runs two sequential UnifiedLinear).
    /// Compiled AXQ split-MLP stays off on this shape so the streams engage.
    ///
    /// **Default: OFF**. Remasured on `df-macbookpro-m5` (2026-08-15,
    /// `gemma4-axq-v7-dualstream`): 12B p128 567.19/614.92=0.922× and 31B
    /// 310.80/327.53=0.949×. Dual streams plus skipping compiled split-MLP
    /// regresses the fused-p128 stack. Keep opt-in only.
    gemma4_dual_stream_gate_up_p128_enabled,
    "AX_MLX_GEMMA4_DUAL_STREAM_GATE_UP_P128"
);

/// Whether Gemma 4 contract p128 should dual-stream split gate/up.
pub(crate) fn should_gemma4_dual_stream_gate_up_p128(model_family: &str, seq: i32) -> bool {
    should_gemma4_dual_stream_gate_up_p128_for(
        gemma4_dual_stream_gate_up_p128_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_gemma4_dual_stream_gate_up_p128`].
pub(crate) fn should_gemma4_dual_stream_gate_up_p128_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq == 128
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_unified"
        )
}

env_flag!(
    /// `AX_MLX_CACHE_ONLY_CHUNK_EVAL` — materialise KV after **every** cache-only
    /// prefill chunk (not only the last). Pure greedy long prompts use the
    /// mlx-lm-style cache-only prefix (n−1 tokens) with deferred eval; for
    /// pure Gemma 13.8k that is ~27 lazy chunks in one graph.
    ///
    /// mlxcel residual (`generate.rs` `chunked_prefill_last_logits` ~293–323,
    /// issue #672): force `eval` between prefill chunks so the lazy graph and
    /// freelist never span the whole prompt. AX already does this on the
    /// non-cache-only loop (`eval_with_kv_refs` per chunk) but not on the
    /// cache-only pure path.
    ///
    /// **Default: OFF** (opt-in pure A/B). Short prompts (≤2–3 chunks) keep
    /// deferred final-barrier behaviour unless the flag is set.
    cache_only_chunk_eval_enabled,
    "AX_MLX_CACHE_ONLY_CHUNK_EVAL"
);

env_flag!(
    /// `AX_MLX_CACHE_ONLY_CHUNK_ASYNC_EVAL` — under cache-only chunk eval,
    /// submit intermediate chunk KV with `async_eval` instead of blocking
    /// `eval`, so the host can build chunk N+1 while GPU runs chunk N.
    /// The final cache-only chunk still uses a blocking barrier so decode
    /// sees fully materialised KV.
    ///
    /// Path A residual (mbp-m5 pure thr): multi-process keep_base already uses
    /// `CACHE_ONLY_CHUNK_EVAL=1` (~27 blocking barriers on Gemma 13.8k). Those
    /// barriers serialise host graph build behind GPU completion. Async
    /// intermediate barriers target host/GPU overlap without collapsing the
    /// #672 "no giant lazy graph" property (each chunk is still submitted).
    ///
    /// No-op unless `AX_MLX_CACHE_ONLY_CHUNK_EVAL=1`. **Default: OFF**.
    cache_only_chunk_async_eval_enabled,
    "AX_MLX_CACHE_ONLY_CHUNK_ASYNC_EVAL"
);

/// Whether a cache-only prefill chunk should use non-blocking KV submit.
///
/// Intermediate chunks under both `CACHE_ONLY_CHUNK_EVAL` and
/// `CACHE_ONLY_CHUNK_ASYNC_EVAL` async-submit; the final cache-only chunk
/// always blocks so the subsequent decode step sees settled KV.
pub(crate) fn cache_only_chunk_should_async_eval(is_final_cache_only_chunk: bool) -> bool {
    cache_only_chunk_should_async_eval_for(
        cache_only_chunk_eval_enabled(),
        cache_only_chunk_async_eval_enabled(),
        is_final_cache_only_chunk,
    )
}

/// Pure helper for [`cache_only_chunk_should_async_eval`] (unit-testable).
pub(crate) fn cache_only_chunk_should_async_eval_for(
    chunk_eval_enabled: bool,
    async_eval_enabled: bool,
    is_final_cache_only_chunk: bool,
) -> bool {
    chunk_eval_enabled && async_eval_enabled && !is_final_cache_only_chunk
}

/// mlxcel `MLXCEL_PIPELINE_GRANULARITY` parity — layer-boundary `async_eval`
/// hints during multi-layer prefill.
///
/// mlxcel residual (`mlxcel_core::utils::pipeline_hint`, models/gemma4.rs layer
/// loop): after each transformer layer, optionally `async_eval(hidden)` so MLX
/// can start executing layer N while host builds layer N+1 / weight traffic
/// overlaps. Documented for M5 (NA + GPU shader cores). Default `off` preserves
/// full-graph fusion (same as mlxcel).
///
/// Values of `AX_MLX_PIPELINE_GRANULARITY`:
/// - unset / `off` / empty → no intermediate eval
/// - `layer` → hint after every non-final layer
/// - `block:N` → hint every N layers (N≥1; invalid N falls back to 4)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineGranularity {
    Off,
    PerLayer,
    PerBlock(usize),
}

/// Parse `AX_MLX_PIPELINE_GRANULARITY` without caching (tests / diagnostics).
pub(crate) fn parse_pipeline_granularity(raw: &str) -> PipelineGranularity {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("off") {
        return PipelineGranularity::Off;
    }
    if trimmed.eq_ignore_ascii_case("layer") {
        return PipelineGranularity::PerLayer;
    }
    if let Some((prefix, rest)) = trimmed.split_once(':')
        && prefix.trim().eq_ignore_ascii_case("block")
    {
        let n = rest.trim().parse::<usize>().unwrap_or(4).max(1);
        return PipelineGranularity::PerBlock(n);
    }
    // Unknown → fail-closed to off (preserve fusion).
    PipelineGranularity::Off
}

/// Process-cached pipeline granularity. Default OFF.
pub(crate) fn pipeline_granularity() -> PipelineGranularity {
    static CACHED: OnceLock<PipelineGranularity> = OnceLock::new();
    *CACHED.get_or_init(|| match std::env::var("AX_MLX_PIPELINE_GRANULARITY") {
        Ok(raw) => parse_pipeline_granularity(&raw),
        Err(_) => PipelineGranularity::Off,
    })
}

/// Qwen prefill fires an `async_eval` hint every this many layers when
/// [`should_qwen_prefill_pipeline_block`] is on. mlxcel `block:N` analog.
pub(crate) const QWEN_PREFILL_PIPELINE_BLOCK: usize = 8;

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_PIPELINE_BLOCK` — after every 8 non-final Qwen
    /// 3.5/3.6 prefill layers with `seq >= 1024`, `async_eval(hidden)` so
    /// GPU can start layer N while the host builds N+1.
    ///
    /// **Default: OFF**. Community p2048 904.335/858=1.054004 (0.995× standing
    /// 908.5, 2026-08-13). AXQ p2048 888.809/862.825=1.030115 (0.998× q2only).
    /// Same class as intermediate-chunk async_eval. Not FFN compile.
    qwen_prefill_pipeline_block_enabled,
    "AX_MLX_QWEN_PREFILL_PIPELINE_BLOCK"
);

/// Whether Qwen generate prefill should submit a layer-block pipeline hint.
pub(crate) fn should_qwen_prefill_pipeline_block(
    model_family: &str,
    seq: usize,
    layer_idx: usize,
    total_layers: usize,
) -> bool {
    should_qwen_prefill_pipeline_block_for(
        qwen_prefill_pipeline_block_enabled(),
        model_family,
        seq,
        layer_idx,
        total_layers,
        QWEN_PREFILL_PIPELINE_BLOCK,
    )
}

/// Pure helper for [`should_qwen_prefill_pipeline_block`].
pub(crate) fn should_qwen_prefill_pipeline_block_for(
    enabled: bool,
    model_family: &str,
    seq: usize,
    layer_idx: usize,
    total_layers: usize,
    block: usize,
) -> bool {
    enabled
        && seq >= 1024
        && block >= 1
        && total_layers > 0
        && layer_idx + 1 < total_layers
        && (layer_idx + 1).is_multiple_of(block)
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

/// Whether a layer-boundary pipeline hint should fire after `layer_idx`
/// (0-based) of `total_layers`. Never fires after the final layer.
pub(crate) fn pipeline_hint_should_fire(layer_idx: usize, total_layers: usize) -> bool {
    if total_layers == 0 || layer_idx + 1 >= total_layers {
        return false;
    }
    match pipeline_granularity() {
        PipelineGranularity::Off => false,
        PipelineGranularity::PerLayer => true,
        PipelineGranularity::PerBlock(n) => (layer_idx + 1).is_multiple_of(n),
    }
}

/// Blocking layer-boundary evaluation for prefill fairness diagnostics.
///
/// Unlike [`pipeline_granularity`], which only submits an `async_eval` hint,
/// `AX_MLX_PIPELINE_EVAL_GRANULARITY` inserts a completion barrier. This is an
/// opt-in physical probe for measuring whether shorter GPU command bursts
/// improve cross-process fairness; production defaults to `off`.
///
/// Accepted values are `off`, `layer`, `block:N` (`N >= 1`), `sublayer`, and
/// `yield:N` (`N >= 1` milliseconds). `sublayer` keeps the per-layer barriers
/// and adds a Gemma4 text-prefill barrier between attention output projection
/// and the post-attention FFN. `yield:N` is the dual-stream residual: fire a
/// barrier at multi-token layer boundaries only when ≥ `N` ms of wall time
/// have elapsed since the previous fire, capping GPU monopolization for a
/// sibling process without forcing a barrier on every layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineEvalGranularity {
    Off,
    PerLayer,
    PerBlock(usize),
    Sublayer,
    /// Wall-clock dual-stream yield: fire when ≥ N milliseconds elapsed.
    YieldMs(u64),
}

/// Parse `AX_MLX_PIPELINE_EVAL_GRANULARITY` without caching.
///
/// Malformed values fail closed to [`PipelineEvalGranularity::Off`] so a typo
/// cannot introduce blocking barriers into the normal prefill path.
pub(crate) fn parse_pipeline_eval_granularity(raw: &str) -> PipelineEvalGranularity {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("off") {
        return PipelineEvalGranularity::Off;
    }
    if trimmed.eq_ignore_ascii_case("layer") {
        return PipelineEvalGranularity::PerLayer;
    }
    if trimmed.eq_ignore_ascii_case("sublayer") {
        return PipelineEvalGranularity::Sublayer;
    }
    if let Some((prefix, value)) = trimmed.split_once(':') {
        let value = value.trim();
        if prefix.eq_ignore_ascii_case("block")
            && let Ok(n) = value.parse::<usize>()
            && n > 0
        {
            return PipelineEvalGranularity::PerBlock(n);
        }
        if prefix.eq_ignore_ascii_case("yield")
            && let Ok(n) = value.parse::<u64>()
            && n > 0
        {
            return PipelineEvalGranularity::YieldMs(n);
        }
    }
    PipelineEvalGranularity::Off
}

/// Process-cached blocking prefill-eval granularity. Default OFF.
pub(crate) fn pipeline_eval_granularity() -> PipelineEvalGranularity {
    static CACHED: OnceLock<PipelineEvalGranularity> = OnceLock::new();
    *CACHED.get_or_init(|| match std::env::var("AX_MLX_PIPELINE_EVAL_GRANULARITY") {
        Ok(raw) => parse_pipeline_eval_granularity(&raw),
        Err(_) => PipelineEvalGranularity::Off,
    })
}

/// Pure wall-clock yield predicate for dual-stream prefill barriers.
///
/// - Decode (`seq_len <= 1`) and the final layer never fire.
/// - First eligible boundary fires when `last_fire_ns` is `None`.
/// - Subsequent fires require `now_ns - last >= yield_ms * 1_000_000`.
///
/// Callers that fire must advance `last_fire_ns` to `now_ns` (see
/// [`pipeline_eval_should_fire`]).
pub(crate) fn pipeline_eval_yield_should_fire(
    last_fire_ns: Option<u64>,
    now_ns: u64,
    yield_ms: u64,
    seq_len: usize,
    layer_idx: usize,
    total_layers: usize,
) -> bool {
    if yield_ms == 0 || seq_len <= 1 || total_layers == 0 || layer_idx + 1 >= total_layers {
        return false;
    }
    let Some(last) = last_fire_ns else {
        return true;
    };
    let elapsed_ns = now_ns.saturating_sub(last);
    elapsed_ns >= yield_ms.saturating_mul(1_000_000)
}

fn pipeline_eval_should_fire_for(
    granularity: PipelineEvalGranularity,
    seq_len: usize,
    layer_idx: usize,
    total_layers: usize,
) -> bool {
    if seq_len <= 1 || total_layers == 0 || layer_idx + 1 >= total_layers {
        return false;
    }
    match granularity {
        PipelineEvalGranularity::Off => false,
        PipelineEvalGranularity::PerLayer | PipelineEvalGranularity::Sublayer => true,
        PipelineEvalGranularity::PerBlock(n) => (layer_idx + 1).is_multiple_of(n),
        // YieldMs needs wall-clock state; use the process path in
        // [`pipeline_eval_should_fire`]. Pure layer filters still apply.
        PipelineEvalGranularity::YieldMs(_) => false,
    }
}

/// Parse `AX_MLX_PIPELINE_EVAL_TAIL_LAYERS` without caching.
///
/// Dual-stream concurrent residual: force per-layer blocking eval on the last
/// `N` multi-token layers (final layer still exempt) so early prefill can use a
/// thr-oriented base granularity (`block:8`) while the tail yields to a sibling
/// decode process for stream-gap fairness. Default **0** (off). Malformed or
/// empty values fail closed to **0**.
pub(crate) fn parse_pipeline_eval_tail_layers(raw: &str) -> usize {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("off") {
        return 0;
    }
    trimmed.parse::<usize>().unwrap_or_default()
}

/// Process-cached tail-layer count. Default 0 (overlay off).
pub(crate) fn pipeline_eval_tail_layers() -> usize {
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED.get_or_init(|| match std::env::var("AX_MLX_PIPELINE_EVAL_TAIL_LAYERS") {
        Ok(raw) => parse_pipeline_eval_tail_layers(&raw),
        Err(_) => 0,
    })
}

/// Pure predicate: is `layer_idx` among the last `tail_n` multi-token layers
/// before the final layer?
///
/// Eligible layers are `0..total_layers-2` (final always exempt). Tail of size
/// `N` is `[total-1-N, total-2]` clamped to zero. Used by the dual-stream
/// concurrent residual so thr stacks can monopolize early layers then yield.
pub(crate) fn pipeline_eval_layer_in_tail(
    layer_idx: usize,
    total_layers: usize,
    tail_n: usize,
) -> bool {
    if tail_n == 0 || total_layers < 2 || layer_idx + 1 >= total_layers {
        return false;
    }
    let first_tail = total_layers.saturating_sub(1).saturating_sub(tail_n);
    layer_idx >= first_tail
}

/// Whether the diagnostic blocking barrier should fire after this layer.
///
/// Decode (`seq_len == 1`) and the final transformer layer are always exempt.
/// `yield:N` consults a process-wide last-fire timestamp (atomic) so multi-
/// process concurrent thr stacks can cap GPU monopolization in wall time.
/// When `AX_MLX_PIPELINE_EVAL_TAIL_LAYERS=N` is set, the last `N` multi-token
/// layers force a layer-eval barrier regardless of the base granularity.
pub(crate) fn pipeline_eval_should_fire(
    seq_len: usize,
    layer_idx: usize,
    total_layers: usize,
) -> bool {
    if seq_len <= 1 || total_layers == 0 || layer_idx + 1 >= total_layers {
        return false;
    }
    let tail_n = pipeline_eval_tail_layers();
    if pipeline_eval_layer_in_tail(layer_idx, total_layers, tail_n) {
        return true;
    }
    match pipeline_eval_granularity() {
        PipelineEvalGranularity::YieldMs(yield_ms) => {
            use std::sync::atomic::{AtomicU64, Ordering};
            use std::time::{SystemTime, UNIX_EPOCH};
            static LAST_FIRE_NS: AtomicU64 = AtomicU64::new(0);
            let now_ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            let last_raw = LAST_FIRE_NS.load(Ordering::Relaxed);
            let last = if last_raw == 0 { None } else { Some(last_raw) };
            if pipeline_eval_yield_should_fire(
                last,
                now_ns,
                yield_ms,
                seq_len,
                layer_idx,
                total_layers,
            ) {
                LAST_FIRE_NS.store(now_ns, Ordering::Relaxed);
                true
            } else {
                false
            }
        }
        other => pipeline_eval_should_fire_for(other, seq_len, layer_idx, total_layers),
    }
}

fn pipeline_sublayer_eval_should_fire_for(
    granularity: PipelineEvalGranularity,
    seq_len: usize,
    model_family: &str,
) -> bool {
    matches!(granularity, PipelineEvalGranularity::Sublayer)
        && seq_len > 1
        && model_family == "gemma4"
}

/// Whether to block after standard Gemma4 text attention output projection.
///
/// This exact family gate deliberately excludes decode, Gemma VL/unified,
/// assistant, diffusion, and every non-Gemma target from the diagnostic probe.
pub(crate) fn pipeline_sublayer_eval_should_fire(seq_len: usize, model_family: &str) -> bool {
    pipeline_sublayer_eval_should_fire_for(pipeline_eval_granularity(), seq_len, model_family)
}

env_flag!(
    /// `AX_MLX_NATIVE_OFFSET_CAUSAL` — for full-attention multi-token prefill
    /// with KV cache offset (`key_len > seq`), skip materializing an
    /// O(seq×key_len) bool causal array and use MLX `mask="causal"` instead.
    ///
    /// MLX steel SDPA sets `qL_off = key_len - query_len` so query i attends
    /// keys j ≤ offset+i — same rule as `create_causal_mask(seq, offset, None)`.
    /// mlxcel `causal_attention(window_size=0)` always uses
    /// `fast_scaled_dot_product_attention_causal` (native causal), never an
    /// array mask for full-window layers.
    ///
    /// **Default: OFF**. Gemma 13.8k A/B rejected (1.064×). Qwen 3.6 27B
    /// p2048 remasured 889.3 vs 891.0 (2026-08-13). Sliding-window layers
    /// still need explicit masks when the window constraint is active.
    native_offset_causal_enabled,
    "AX_MLX_NATIVE_OFFSET_CAUSAL"
);

env_flag!(
    /// `AX_MLX_DENSE_GEGLU_DOWN_FUSE` — multi-token split GEGLU product fused
    /// into the dense FFN down_proj quantized matmul (one C++ graph-build for
    /// gelu_approx(gate)*up → down qmm). Targets pure prefill residual after
    /// dual gate_up qmm (activation + down ~2.5s profiled).
    ///
    /// **Default: OFF** (opt-in A/B). mlxcel keeps activation then down separate
    /// for bits=8 multi-token (compiled_geglu then down_proj.forward).
    dense_geglu_down_fuse_enabled,
    "AX_MLX_DENSE_GEGLU_DOWN_FUSE"
);

env_flag!(
    /// `AX_MLX_QWEN_SWIGLU_DOWN_FUSE` — multi-token split SwiGLU product fused
    /// into the dense FFN down_proj quantized matmul (one C++ graph for
    /// `silu(gate)*up → down qmm`).
    ///
    /// **Default: OFF**. AXQ remasured p2048 876.21 vs 891.02 (2026-08-13).
    /// Gemma GEGLU fuse stays on `AX_MLX_DENSE_GEGLU_DOWN_FUSE` (also OFF).
    qwen_swiglu_down_fuse_enabled,
    "AX_MLX_QWEN_SWIGLU_DOWN_FUSE"
);

env_flag!(
    /// `AX_MLX_QWEN_DUAL_QMM_SWIGLU` — multi-token split gate/up as one C++
    /// call: `silu(qmm(x,gate)) * qmm(x,up)`. No `mx::compile`, no down fuse,
    /// no dual-stream. Targets p2048 `gate_up` 837ms + activation 54ms.
    ///
    /// **Default: OFF**. AXQ remasured p2048 875.21 vs 891.02 (2026-08-13).
    /// Gemma stays on `AX_MLX_DUAL_QMM_GEGLU` (also default OFF).
    qwen_dual_qmm_swiglu_enabled,
    "AX_MLX_QWEN_DUAL_QMM_SWIGLU"
);

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_DUAL_QMM_SWIGLU_METAL` — multi-token 4-bit
    /// gate/up qmm + SwiGLU in one Metal kernel using `simdgroup_matrix`
    /// 8×8 MMA.
    ///
    /// **Default: OFF**. Community remasured p2048 prefill ~179 vs 908
    /// (~0.20×, 2026-08-13). Same class as Gemma dual Metal 8.5× reject.
    /// Host-FFI `dual_qmm_swiglu` also stays OFF (875 vs 891).
    ///
    /// Precision (2026-09-17): the kernel now emits gate/up in the input
    /// dtype and the wrapper applies the stock `silu_mul`, so BF16/FP16
    /// results are bit-exact against the split path (same contract as the
    /// decode matvec and packed paths). The flag stays OFF on throughput.
    qwen_prefill_dual_qmm_swiglu_metal_enabled,
    "AX_MLX_QWEN_PREFILL_DUAL_QMM_SWIGLU_METAL"
);

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_FLAT_DOWN_QMM` — reshape Qwen split-prefill down
    /// activations `[B,S,I] → [B*S,I]` before the affine qmm, then restore
    /// `[B,S,H]`. Standalone down GEMM (no silu+down fuse).
    ///
    /// **Default: OFF**. AXQ remasured p2048 888.33 vs 891.02 (2026-08-13).
    /// Gemma stays on the 3-D qw path.
    qwen_prefill_flat_down_qmm_enabled,
    "AX_MLX_QWEN_PREFILL_FLAT_DOWN_QMM"
);

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_FLAT_FFN` — reshape Qwen split-prefill FFN
    /// activations `[B,S,H] → [B*S,H]` before gate/up/down qmm, then
    /// restore `[B,S,H]`. All three affine qmms see a 2-D leading dim.
    ///
    /// **Default: OFF**. Four-lane remasure (binary `77435b62…`, 2026-08-13):
    /// AXQ p2048 889.673/862.825=1.031116 (0.9985× q2only 891). Community
    /// p2048 909.796/858.000=1.060369 (3d FAIL). Same class as standalone
    /// flat-down 888. Standalone down flatten stays OFF.
    qwen_prefill_flat_ffn_enabled,
    "AX_MLX_QWEN_PREFILL_FLAT_FFN"
);

/// Whether Qwen prefill FFN should flatten `[B,S,H] → [B*S,H]`.
pub(crate) fn should_qwen_prefill_flat_ffn(model_family: &str, seq: i32, rank: usize) -> bool {
    should_qwen_prefill_flat_ffn_for(qwen_prefill_flat_ffn_enabled(), model_family, seq, rank)
}

/// Pure helper for [`should_qwen_prefill_flat_ffn`].
pub(crate) fn should_qwen_prefill_flat_ffn_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
    rank: usize,
) -> bool {
    enabled && seq > 1 && rank == 3 && model_family.eq_ignore_ascii_case("qwen3_5")
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_CONTIGUOUS_FFN` — materialize a contiguous
    /// `[B,S,H]` before Qwen split-prefill gate/up/down qmm.
    ///
    /// **Default: OFF**. Four-lane remasure (binary `f72c4606…`, 2026-08-13):
    /// AXQ p2048 891.078/862.825=1.032745 (1.0001× q2only 891). Community
    /// p2048 908.312/858.000=1.058639 (3d FAIL). Flat-FFN stays OFF.
    qwen_prefill_contiguous_ffn_enabled,
    "AX_MLX_QWEN_PREFILL_CONTIGUOUS_FFN"
);

/// Whether Qwen prefill FFN should `contiguous` the activation.
pub(crate) fn should_qwen_prefill_contiguous_ffn(
    model_family: &str,
    seq: i32,
    rank: usize,
) -> bool {
    should_qwen_prefill_contiguous_ffn_for(
        qwen_prefill_contiguous_ffn_enabled(),
        model_family,
        seq,
        rank,
    )
}

/// Pure helper for [`should_qwen_prefill_contiguous_ffn`].
pub(crate) fn should_qwen_prefill_contiguous_ffn_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
    rank: usize,
) -> bool {
    enabled && seq > 1 && rank == 3 && model_family.eq_ignore_ascii_case("qwen3_5")
}

env_flag!(
    /// `AX_MLX_QWEN_LA_OUT_PROJ_SILU_MUL_QMM` — Qwen linear-attention
    /// prefill output: `rms_norm` then `silu(z) * normed` fused into the
    /// `out_proj` quantized matmul.
    ///
    /// **Default: OFF**. Four-lane remasure (binary `2b846b04…`, 2026-08-13):
    /// AXQ p2048 890.888/862.825=1.032524 (0.9999× q2only 891). Community
    /// p2048 909.631/858.000=1.060177 (3d FAIL). SwiGLU→down stays OFF.
    qwen_la_out_proj_silu_mul_qmm_enabled,
    "AX_MLX_QWEN_LA_OUT_PROJ_SILU_MUL_QMM"
);

/// Whether Qwen linear-attn prefill should fuse gated RMS into out_proj qmm.
pub(crate) fn should_qwen_la_out_proj_silu_mul_qmm(model_family: &str, seq: i32) -> bool {
    should_qwen_la_out_proj_silu_mul_qmm_for(
        qwen_la_out_proj_silu_mul_qmm_enabled()
            || (mtp_la_out_proj_silu_mul_qmm_enabled()
                && qwen_linear_mtp_relaxed_session_enabled()),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_qwen_la_out_proj_silu_mul_qmm`].
pub(crate) fn should_qwen_la_out_proj_silu_mul_qmm_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled && seq > 1 && model_family.eq_ignore_ascii_case("qwen3_5")
}

env_flag!(
    /// `AX_MLX_DIRECT_CPP_QK_NORM_ROPE` — opt-in direct C++ probe route for
    /// standard attention Q/K `as_strided -> rms_norm -> rope`.
    ///
    /// **Default: OFF**. This is intentionally not default-on: the microbench
    /// candidate reduced Rust op count, but production decode still needs a
    /// same-commit Gemma 4 E2B A/B before promotion. The route only engages
    /// when Q/K norm exists and the flat QK-norm diagnostic fallback is not
    /// active.
    direct_cpp_qk_norm_rope_enabled,
    "AX_MLX_DIRECT_CPP_QK_NORM_ROPE"
);

env_flag_default_on!(
    /// `AX_MLX_QWEN_DIRECT_CPP_QK_NORM_ROPE` — default Qwen-family direct C++
    /// route for standard-attention Q/K `as_strided -> rms_norm -> rope`.
    ///
    /// **Default: ON for Qwen3.5/Qwen3Next only** (kill-switch via
    /// `AX_MLX_QWEN_DIRECT_CPP_QK_NORM_ROPE=0`). This keeps the older global
    /// probe opt-in for non-Qwen families while reducing the full-attention
    /// decode op count on hybrid Qwen linear-attention models.
    qwen_direct_cpp_qk_norm_rope_enabled,
    "AX_MLX_QWEN_DIRECT_CPP_QK_NORM_ROPE"
);

env_flag!(
    /// `AX_MLX_QWEN_GATED_DELTA_PREFILL_CONTIGUOUS` — `contiguous` Q/K/V/A/B
    /// before the GatedDelta prefill TG kernel.
    ///
    /// **Default: OFF**. Four-lane remasure (binary `6e56e7ed…`, 2026-08-13):
    /// AXQ p2048 889.558/862.825=1.030983 (0.9984× q2only 891). Community
    /// p2048 908.438/858.000=1.058787 (3d FAIL). Tile-512/streaming stay OFF.
    qwen_gated_delta_prefill_contiguous_enabled,
    "AX_MLX_QWEN_GATED_DELTA_PREFILL_CONTIGUOUS"
);

env_flag!(
    /// `AX_MLX_QWEN_LA_FUSED_QKVZ_BA_QMM` — one concatenated affine qmm for
    /// matching-bit packed QKVZ+BA on Qwen multi-token prefill.
    ///
    /// **Default: OFF**. Per-forward concat (binary `37125559…`) p2048
    /// 887.779/862.825=1.028921. Load-time concat (binary `1fa58239…`)
    /// community p2048 907.712/858=1.057940 (0.999× standing 908.5). Wash.
    qwen_la_fused_qkvz_ba_qmm_enabled,
    "AX_MLX_QWEN_LA_FUSED_QKVZ_BA_QMM"
);

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_DOWN_COMPILE` — shape-compile only the Qwen split
    /// prefill **down** qmm.
    ///
    /// **Default: OFF**. Four-lane remasure (binary `99f65ba3…`, 2026-08-13):
    /// community p2048 904.141/858=1.053779 (0.995× standing 908.5). 3a PASS.
    /// Same class as full split FFN compile 888.77. Keep imperative down qw.
    qwen_prefill_down_compile_enabled,
    "AX_MLX_QWEN_PREFILL_DOWN_COMPILE"
);

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_CHUNK_1536` — raise the linear-attention runner
    /// chunk cap to 1536 so p2048 is 1536+512.
    ///
    /// **Default: OFF**. Interim community p2048 ~898.7 vs standing 908.5
    /// (2026-08-13). Same class as single-2048 889–890. Keep two 1024s.
    qwen_prefill_chunk_1536_enabled,
    "AX_MLX_QWEN_PREFILL_CHUNK_1536"
);

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_CHUNK_1280` — raise the linear-attention runner
    /// chunk cap to 1280 so p2048 is 1280+768. FFN qmm runs at M=1280 then
    /// M=768. GatedDelta already tiles at 1024 when seq>1024, so this is not
    /// the closed 1536 (1536+512) or single-2048 path. Not FFN-host-fusion
    /// or dequant-dense.
    ///
    /// **Default: OFF**. Remasured binary `8c08e31b…` (2026-08-14): 3b
    /// 1.024008 / 3d 1.048763 wash (0.992× q2only). M=1280+768 does not
    /// beat two 1024s.
    qwen_prefill_chunk_1280_enabled,
    "AX_MLX_QWEN_PREFILL_CHUNK_1280"
);

env_flag!(
    /// `AX_MLX_QWEN_COMPILED_GATED_DELTA_PREFILL` — wrap the GatedDelta
    /// prefill TG oneshot (`qwen35_gated_delta_v3`) in `mx::compile`.
    ///
    /// **Default: OFF**. Community p2048 905.390/858=1.055235 (0.997× standing
    /// 908.5, 2026-08-13). Same class as compiled QK-RoPE / split FFN compile.
    qwen_compiled_gated_delta_prefill_enabled,
    "AX_MLX_QWEN_COMPILED_GATED_DELTA_PREFILL"
);

/// Whether GatedDelta prefill should use the compiled TG oneshot.
pub(crate) fn should_qwen_compiled_gated_delta_prefill(seq: i32) -> bool {
    should_qwen_compiled_gated_delta_prefill_for(qwen_compiled_gated_delta_prefill_enabled(), seq)
}

/// Pure helper for [`should_qwen_compiled_gated_delta_prefill`].
pub(crate) fn should_qwen_compiled_gated_delta_prefill_for(enabled: bool, seq: i32) -> bool {
    enabled && seq > 1
}

/// Minimum leading elements before Qwen packed FFN prefill compile engages.
/// 512-token packed compile was slower; p2048 is two 1024 chunks (unmeasured).
pub(crate) const QWEN_PACKED_FFN_PREFILL_COMPILE_MIN_LEADING: i64 = 1024;

env_flag!(
    /// `AX_MLX_QWEN_PACKED_FFN_PREFILL_COMPILE` — let the dense packed FFN
    /// prefill compile (`AX_MLX_DENSE_FFN_COMPILE_PREFILL`) engage on Qwen
    /// when `leading >= 1024`.
    ///
    /// **Default: OFF**. Community p2048 904.620/858=1.054337 (0.996× standing
    /// 908.5, 2026-08-13). Community 4-bit has no packed gate/up, so this
    /// cannot move 3d. 512-token packed compile stays closed. Same class as
    /// split FFN compile.
    qwen_packed_ffn_prefill_compile_enabled,
    "AX_MLX_QWEN_PACKED_FFN_PREFILL_COMPILE"
);

/// Whether Qwen packed FFN prefill should use the fixed-shape compile path.
pub(crate) fn should_qwen_packed_ffn_prefill_compile(model_family: &str, leading: i64) -> bool {
    should_qwen_packed_ffn_prefill_compile_for(
        qwen_packed_ffn_prefill_compile_enabled(),
        model_family,
        leading,
    )
}

/// Pure helper for [`should_qwen_packed_ffn_prefill_compile`].
pub(crate) fn should_qwen_packed_ffn_prefill_compile_for(
    enabled: bool,
    model_family: &str,
    leading: i64,
) -> bool {
    enabled
        && model_family.to_ascii_lowercase().starts_with("qwen")
        && leading >= QWEN_PACKED_FFN_PREFILL_COMPILE_MIN_LEADING
}

/// Whether Qwen split prefill should compile the standalone down qmm.
pub(crate) fn should_qwen_prefill_down_compile_for(enabled: bool, seq: i32, leading: i64) -> bool {
    enabled && seq > 1 && leading >= QWEN_SPLIT_FFN_PREFILL_COMPILE_MIN_LEADING
}

/// Minimum sequence length before packed LA input compile engages.
/// 512-token packed FFN compile was slower; p2048 is two 1024 chunks.
pub(crate) const QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ: i32 = 1024;

env_flag!(
    /// `AX_MLX_QWEN_PACKED_LA_INPUTS_COMPILE` — compile packed QKVZ/BA
    /// projection (two affine qmm + reshape/slice/concat) when `seq >= 1024`.
    ///
    /// **Default: OFF**. Remasured binary `6b6b2e06…` (2026-08-13): community
    /// p2048 904.726/858=1.054460; AXQ p2048 888.959/862.825=1.030289
    /// (0.998× q2only). Wash. Not FFN/GatedDelta compile, not fused QKVZ+BA.
    qwen_packed_la_inputs_compile_enabled,
    "AX_MLX_QWEN_PACKED_LA_INPUTS_COMPILE"
);

/// Whether packed LA inputs should use the fixed-shape compile path.
pub(crate) fn should_qwen_packed_la_inputs_compile(seq: i32) -> bool {
    should_qwen_packed_la_inputs_compile_for(qwen_packed_la_inputs_compile_enabled(), seq)
}

/// Pure helper for [`should_qwen_packed_la_inputs_compile`].
pub(crate) fn should_qwen_packed_la_inputs_compile_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_LA_POST_INPUT_COMPILE` — compile the existing C++
    /// post-input block (conv1d + SiLU + split + qk RMSNorm + scale) when
    /// `seq >= 1024`.
    ///
    /// **Default: OFF**. Remasured binary `e535cf3e…` (2026-08-13): community
    /// p2048 911.056/858=1.061838; AXQ p2048 894.749/862.825=1.036999
    /// (1.004× q2only). Wash. Not packed-LA-inputs compile, not GatedDelta
    /// compile, not prefill post-input Metal.
    qwen_la_post_input_compile_enabled,
    "AX_MLX_QWEN_LA_POST_INPUT_COMPILE"
);

/// Whether LA post-input should use the fixed-shape compile path.
pub(crate) fn should_qwen_la_post_input_compile(seq: i32) -> bool {
    should_qwen_la_post_input_compile_for(qwen_la_post_input_compile_enabled(), seq)
}

/// Pure helper for [`should_qwen_la_post_input_compile`].
pub(crate) fn should_qwen_la_post_input_compile_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_CONTIGUOUS_LA_INPUT` — `contiguous([B,S,H])` the
    /// linear-attn activation before the two packed QKVZ/BA prefill qmms at
    /// `seq >= 1024`. Not FFN `contiguous([B,S,H])` (washed), not LA *weight*
    /// contiguous (washed), not QKV-before-conv1d (washed), not flatten
    /// (washed), not dequant-dense.
    ///
    /// **Default: OFF**. Remasured binary `2680dd89…` (2026-08-14): 3b
    /// 1.028100 / 3d 1.052324 wash (0.996× q2only). Contiguous LA input
    /// does not cut compute-bound qmm.
    qwen_prefill_contiguous_la_input_enabled,
    "AX_MLX_QWEN_PREFILL_CONTIGUOUS_LA_INPUT"
);

/// Whether LA prefill should `contiguous` the activation before QKVZ/BA qmm.
pub(crate) fn should_qwen_prefill_contiguous_la_input(model_family: &str, seq: i32) -> bool {
    should_qwen_prefill_contiguous_la_input_for(
        qwen_prefill_contiguous_la_input_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_qwen_prefill_contiguous_la_input`].
pub(crate) fn should_qwen_prefill_contiguous_la_input_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

env_flag!(
    /// `AX_MLX_QWEN_LA_CONTIGUOUS_QKV` — `contiguous` the packed QKV
    /// activation before the post-input depthwise conv1d at `seq >= 1024`.
    ///
    /// **Default: OFF**. Remasured binary `0f01c381…` (2026-08-13): community
    /// p2048 904.710/858=1.054442; AXQ p2048 887.915/862.825=1.029078
    /// (0.997× q2only). Wash. Not GatedDelta contiguous, not FFN contiguous.
    qwen_la_contiguous_qkv_enabled,
    "AX_MLX_QWEN_LA_CONTIGUOUS_QKV"
);

/// Whether packed LA QKV should be materialized before post-input conv1d.
pub(crate) fn should_qwen_la_contiguous_qkv(seq: i32) -> bool {
    should_qwen_la_contiguous_qkv_for(qwen_la_contiguous_qkv_enabled(), seq)
}

/// Pure helper for [`should_qwen_la_contiguous_qkv`].
pub(crate) fn should_qwen_la_contiguous_qkv_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_LA_PREFILL_Q2_PROJ` — use a load-time 2-bit gs32 overlay
    /// of packed QKVZ/BA for `seq >= 1024`. Decode keeps the checkpoint pack.
    ///
    /// **Default: OFF**. Remasured binary `82ffde4a…` (2026-08-14): community
    /// p2048 903.735/858=1.053305; AXQ p2048 889.075/862.825=1.030423
    /// (0.998× q2only). Wash. Not Hub requant, not 2-bit decode lm_head.
    qwen_la_prefill_q2_proj_enabled,
    "AX_MLX_QWEN_LA_PREFILL_Q2_PROJ"
);

/// Whether packed LA prefill should use the 2-bit projection overlay.
pub(crate) fn should_qwen_la_prefill_q2(seq: i32) -> bool {
    should_qwen_la_prefill_q2_for(qwen_la_prefill_q2_proj_enabled(), seq)
}

/// Pure helper for [`should_qwen_la_prefill_q2`].
pub(crate) fn should_qwen_la_prefill_q2_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_Q2_DOWN` — use a 2-bit gs32 overlay of dense
    /// `down_proj` for `seq >= 1024`. Decode and gate/up stay on the
    /// checkpoint pack.
    ///
    /// **Default: OFF**. Remasured wash/regression on M5 (3b 1.028080 /
    /// 3d 1.053854). Not Hub requant, not 2-bit LA QKVZ/BA (washed), not
    /// 2-bit decode lm_head.
    qwen_prefill_q2_down_enabled,
    "AX_MLX_QWEN_PREFILL_Q2_DOWN"
);

/// Whether Qwen split prefill should use a 2-bit down overlay.
pub(crate) fn should_qwen_prefill_q2_down(seq: i32) -> bool {
    should_qwen_prefill_q2_down_for(qwen_prefill_q2_down_enabled(), seq)
}

/// Pure helper for [`should_qwen_prefill_q2_down`].
pub(crate) fn should_qwen_prefill_q2_down_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_GD_PREFILL_CHUNKWISE` — split GatedDelta prefill at
    /// `seq >= 1024` into no-copy 256-token chunks (B=1 views, no
    /// `contiguous` materialize). Not tile-512 (copies + sequential 512 TG),
    /// not streaming, not compiled GD.
    ///
    /// **Default: OFF**. Remasured binary `282cf2fd…` (2026-08-14): 3b
    /// 1.031608 / 3d 1.054279 wash (0.999× q2only).
    qwen_gd_prefill_chunkwise_enabled,
    "AX_MLX_QWEN_GD_PREFILL_CHUNKWISE"
);

/// Whether GatedDelta prefill should use the no-copy 256-token chunkwise path.
pub(crate) fn should_qwen_gd_prefill_chunkwise(seq: i32) -> bool {
    should_qwen_gd_prefill_chunkwise_for(qwen_gd_prefill_chunkwise_enabled(), seq)
}

/// Pure helper for [`should_qwen_gd_prefill_chunkwise`].
pub(crate) fn should_qwen_gd_prefill_chunkwise_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_FFN_GS64` — runtime gs64 overlay of dense FFN
    /// gate/up/down (and packed gate+up) at `seq >= 1024`. Decode stays on
    /// the checkpoint group size. Same bits, not Hub requant, not 2-bit.
    ///
    /// **Default: OFF**. Remasured binary `4a2744c7…` (2026-08-14): 3b
    /// 1.021428 / 3d 1.051264 regression (0.989× q2only).
    qwen_prefill_ffn_gs64_enabled,
    "AX_MLX_QWEN_PREFILL_FFN_GS64"
);

/// Whether Qwen split/packed prefill should use a gs64 FFN overlay.
pub(crate) fn should_qwen_prefill_ffn_gs64(seq: i32) -> bool {
    should_qwen_prefill_ffn_gs64_for(qwen_prefill_ffn_gs64_enabled(), seq)
}

/// Pure helper for [`should_qwen_prefill_ffn_gs64`].
pub(crate) fn should_qwen_prefill_ffn_gs64_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_Q3_FFN` — 3-bit gs32 overlay of dense FFN
    /// gate/up/down (and packed gate+up) at `seq >= 1024`. Decode stays on
    /// the checkpoint pack. Not Hub requant, not 2-bit down (washed), not
    /// gs64 (regressed).
    ///
    /// **Default: OFF**. Remasured binary `dc7036c2…` (2026-08-14): 3b
    /// 0.998390 / 3d 1.014054 regression (0.967× q2only). MLX 3-bit qmm
    /// is slower than 4/6-bit at M=1024.
    qwen_prefill_q3_ffn_enabled,
    "AX_MLX_QWEN_PREFILL_Q3_FFN"
);

/// Whether Qwen split/packed prefill should use a 3-bit FFN overlay.
pub(crate) fn should_qwen_prefill_q3_ffn(seq: i32) -> bool {
    should_qwen_prefill_q3_ffn_for(qwen_prefill_q3_ffn_enabled(), seq)
}

/// Pure helper for [`should_qwen_prefill_q3_ffn`].
pub(crate) fn should_qwen_prefill_q3_ffn_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_CONTIGUOUS_FFN_WEIGHTS` — materialize contiguous
    /// FFN `weight`/`scales`/`biases` for `seq >= 1024` qmm. Decode keeps the
    /// checkpoint views. Not activation `contiguous([B,S,H])` (washed), not a
    /// fuse, not a bit-width overlay.
    ///
    /// **Default: OFF**. Remasured binary `99c3b4cc…` (2026-08-14): 3b
    /// 1.027826 / 3d 1.051032 wash (0.995× q2only).
    qwen_prefill_contiguous_ffn_weights_enabled,
    "AX_MLX_QWEN_PREFILL_CONTIGUOUS_FFN_WEIGHTS"
);

/// Whether Qwen prefill should use contiguous FFN quantized tensors.
pub(crate) fn should_qwen_prefill_contiguous_ffn_weights(seq: i32) -> bool {
    should_qwen_prefill_contiguous_ffn_weights_for(
        qwen_prefill_contiguous_ffn_weights_enabled(),
        seq,
    )
}

/// Pure helper for [`should_qwen_prefill_contiguous_ffn_weights`].
pub(crate) fn should_qwen_prefill_contiguous_ffn_weights_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_ASYNC_GATE_UP` — `async_eval([gate, up])` at
    /// `seq >= 1024` so the two split FFN qmms (community) or the packed
    /// gate+up qmm (AXQ) submit before SwiGLU/down is built. Not GPU
    /// dual-stream (closed), not pipeline-block `async_eval(hidden)` (washed),
    /// not a fuse/compile/bit-width overlay.
    ///
    /// **Default: OFF**. Remasured binary `aebcaa13…` (2026-08-14): 3b
    /// 1.024894 / 3d 1.049201 wash (0.992× q2only).
    qwen_prefill_async_gate_up_enabled,
    "AX_MLX_QWEN_PREFILL_ASYNC_GATE_UP"
);

/// Whether Qwen prefill should async-submit gate/up before down.
pub(crate) fn should_qwen_prefill_async_gate_up(seq: i32) -> bool {
    should_qwen_prefill_async_gate_up_for(qwen_prefill_async_gate_up_enabled(), seq)
}

/// Pure helper for [`should_qwen_prefill_async_gate_up`].
pub(crate) fn should_qwen_prefill_async_gate_up_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_FFN_F32_INPUT` — cast Qwen dense FFN activations
    /// to Float32 for `seq >= 1024` qmm, then restore the original dtype.
    /// Not a fuse, not compile, not a bit-width overlay, not async-gate-up.
    ///
    /// **Default: OFF**. Remasured binary `128d9a6c…` (2026-08-14): 3b
    /// 0.851037 / 3d 0.870636 regression (0.824× q2only). F32 activations
    /// make the steel qmm slower at M=1024.
    qwen_prefill_ffn_f32_input_enabled,
    "AX_MLX_QWEN_PREFILL_FFN_F32_INPUT"
);

/// Whether Qwen prefill FFN should run qmm in Float32.
pub(crate) fn should_qwen_prefill_ffn_f32_input_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_EVAL_FFN_INPUT` — `eval(&[x])` the Qwen dense
    /// FFN activation at `seq >= 1024` before gate/up/packed qmm so the
    /// residual+norm graph materializes once. Not a fuse, not compile, not
    /// a bit-width overlay, not async-gate-up, not F32-input.
    ///
    /// **Default: OFF**. Remasured binary `56b9ea50…` (2026-08-14): 3b
    /// 1.021296 / 3d 1.043878 wash (0.989× q2only). Extra sync eval does
    /// not cut compute-bound qmm.
    qwen_prefill_eval_ffn_input_enabled,
    "AX_MLX_QWEN_PREFILL_EVAL_FFN_INPUT"
);

/// Whether Qwen prefill FFN should eval its input before qmm.
pub(crate) fn should_qwen_prefill_eval_ffn_input_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_EVAL_LA_INPUT` — `eval(&[x])` the Qwen linear-
    /// attention activation at `seq >= 1024` before QKVZ/BA qmm so the
    /// residual+norm graph materializes once. Not a fuse, not compile, not
    /// a bit-width overlay, not async-gate-up, not F32-input, not FFN-input
    /// eval (closed wash).
    ///
    /// **Default: OFF**. Remasured binary `e2e8dc60…` (2026-08-14): 3b
    /// 1.018881 / 3d 1.044070 wash (0.987× q2only). Sync eval of LA input
    /// does not cut compute-bound qmm.
    qwen_prefill_eval_la_input_enabled,
    "AX_MLX_QWEN_PREFILL_EVAL_LA_INPUT"
);

/// Whether Qwen prefill LA should eval its input before qmm.
pub(crate) fn should_qwen_prefill_eval_la_input_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_ASYNC_LA_OUTPUTS` — `async_eval([qkv,z,a,b])`
    /// at `seq >= 1024` after packed LA projections so the QKVZ/BA qmm
    /// submits before conv/GatedDelta is built. Not GPU dual-stream
    /// (closed), not FFN async-gate-up (closed), not sync eval of LA/FFN
    /// input (closed washes), not a fuse/compile/bit-width overlay.
    ///
    /// **Default: OFF**. Remasured binary `d27396ad…` (2026-08-14): 3b
    /// 1.029902 / 3d 1.054108 wash (0.997× q2only). Async submit of LA
    /// outputs does not cut compute-bound qmm.
    qwen_prefill_async_la_outputs_enabled,
    "AX_MLX_QWEN_PREFILL_ASYNC_LA_OUTPUTS"
);

/// Whether Qwen prefill should async-submit packed LA outputs.
pub(crate) fn should_qwen_prefill_async_la_outputs_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_ASYNC_PACKED_GATE_UP` — `async_eval([packed])`
    /// at `seq >= 1024` after the packed gate+up qmm so it submits before
    /// SwiGLU/down is built. Not split `async_eval([gate,up])` (closed),
    /// not GPU dual-stream, not a fuse/compile/bit-width overlay.
    ///
    /// **Default: OFF**. Remasured binary `7e6557af…` (2026-08-14): 3b
    /// 1.026856 / 3d 1.050946 wash (0.994× q2only). Async submit of packed
    /// gate+up does not cut compute-bound qmm.
    qwen_prefill_async_packed_gate_up_enabled,
    "AX_MLX_QWEN_PREFILL_ASYNC_PACKED_GATE_UP"
);

/// Whether Qwen prefill should async-submit packed gate+up before SwiGLU.
pub(crate) fn should_qwen_prefill_async_packed_gate_up_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_CONTIGUOUS_LA_WEIGHTS` — contiguous QKVZ/BA
    /// `weight`/`scales`/`biases` for `seq >= 1024` qmm. Decode keeps the
    /// checkpoint views. Not FFN contiguous-weights (closed wash), not
    /// activation contiguous, not a fuse/compile/bit-width overlay.
    ///
    /// **Default: OFF**. Remasured binary `8578ce78…` (2026-08-14): 3b
    /// 1.025765 / 3d 1.050233 wash (0.993× q2only). Contiguous LA weights
    /// do not cut compute-bound qmm.
    qwen_prefill_contiguous_la_weights_enabled,
    "AX_MLX_QWEN_PREFILL_CONTIGUOUS_LA_WEIGHTS"
);

/// Whether Qwen prefill should use contiguous LA quantized tensors.
pub(crate) fn should_qwen_prefill_contiguous_la_weights(seq: i32) -> bool {
    should_qwen_prefill_contiguous_la_weights_for(qwen_prefill_contiguous_la_weights_enabled(), seq)
}

/// Pure helper for [`should_qwen_prefill_contiguous_la_weights`].
pub(crate) fn should_qwen_prefill_contiguous_la_weights_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_EVAL_ATTN_INPUT` — `eval(&[x])` the Qwen full-
    /// attention activation at `seq >= 1024` before QKVO qmm so the
    /// residual+norm graph materializes once. Not a fuse, not compile, not
    /// a bit-width overlay, not FFN/LA input eval (closed washes).
    ///
    /// **Default: OFF**. Remasured binary `03568893…` (2026-08-14): 3b
    /// 1.023343 / 3d 1.047094 wash (0.991× q2only). Sync eval of attn
    /// input does not cut compute-bound qmm.
    qwen_prefill_eval_attn_input_enabled,
    "AX_MLX_QWEN_PREFILL_EVAL_ATTN_INPUT"
);

/// Whether Qwen prefill attention should eval its input before qmm.
pub(crate) fn should_qwen_prefill_eval_attn_input_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_EVAL_FFN_HIDDEN` — `eval(&[h])` the Qwen SwiGLU
    /// activation at `seq >= 1024` before down qmm so silu_mul materializes
    /// once. Not eval of FFN *input* (closed wash), not a fuse, not compile,
    /// not a bit-width overlay.
    ///
    /// **Default: OFF**. Remasured binary `5aa63cc4…` (2026-08-14): 3b
    /// 1.015480 / 3d 1.038232 regression (0.983× q2only). Sync eval of
    /// SwiGLU hidden before down does not cut compute-bound qmm.
    qwen_prefill_eval_ffn_hidden_enabled,
    "AX_MLX_QWEN_PREFILL_EVAL_FFN_HIDDEN"
);

/// Whether Qwen prefill FFN should eval SwiGLU hidden before down qmm.
pub(crate) fn should_qwen_prefill_eval_ffn_hidden_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_CONTIGUOUS_ATTN_WEIGHTS` — contiguous QKVO /
    /// packed-QKV `weight`/`scales`/`biases` for `seq >= 1024` qmm. Decode
    /// keeps the checkpoint views. Not FFN/LA contiguous-weights (closed
    /// washes), not a fuse/compile/bit-width overlay.
    ///
    /// **Default: OFF**. Remasured binary `a91776cc…` (2026-08-14): 3b
    /// 1.026977 / 3d 1.050236 wash (0.994× q2only). Contiguous attn
    /// weights do not cut compute-bound qmm.
    qwen_prefill_contiguous_attn_weights_enabled,
    "AX_MLX_QWEN_PREFILL_CONTIGUOUS_ATTN_WEIGHTS"
);

/// Whether Qwen prefill should use contiguous attention quantized tensors.
pub(crate) fn should_qwen_prefill_contiguous_attn_weights(model_family: &str, seq: i32) -> bool {
    should_qwen_prefill_contiguous_attn_weights_for(
        qwen_prefill_contiguous_attn_weights_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_qwen_prefill_contiguous_attn_weights`].
pub(crate) fn should_qwen_prefill_contiguous_attn_weights_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_SKIP_UNUSED_LA_OUT` — on cache-only last-layer
    /// prefill (`skip_post_attention_ffn`), skip LA `out_proj` and the
    /// discarded residual add after conv/recurrent state is written. Not
    /// skip unused LA out *reshape* (closed wash), not a fuse/compile.
    ///
    /// **Default: OFF**. Remasured binary `ce7dd8ae…` (2026-08-14): 3b
    /// 1.026321 / 3d 1.050153 wash (0.994× q2only). Skipping unused last-
    /// layer LA out_proj does not cut compute-bound qmm.
    qwen_prefill_skip_unused_la_out_enabled,
    "AX_MLX_QWEN_PREFILL_SKIP_UNUSED_LA_OUT"
);

/// Whether Qwen cache-only last-layer prefill should skip unused LA out_proj.
pub(crate) fn should_qwen_prefill_skip_unused_la_out(
    model_family: &str,
    skip_post_attention_ffn: bool,
    seq: i32,
) -> bool {
    should_qwen_prefill_skip_unused_la_out_for(
        qwen_prefill_skip_unused_la_out_enabled(),
        model_family,
        skip_post_attention_ffn,
        seq,
    )
}

/// Pure helper for [`should_qwen_prefill_skip_unused_la_out`].
pub(crate) fn should_qwen_prefill_skip_unused_la_out_for(
    enabled: bool,
    model_family: &str,
    skip_post_attention_ffn: bool,
    seq: i32,
) -> bool {
    enabled
        && skip_post_attention_ffn
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_ASYNC_DOWN` — `async_eval([down])` at
    /// `seq >= 1024` after the dense FFN down qmm so it submits before
    /// residual/next-layer rms is built. Not split async-gate-up (closed),
    /// not async-packed-gate-up (closed), not pipeline-block (closed).
    ///
    /// **Default: OFF**. Remeasured on `df-macbookpro-m5` after-async-down
    /// (`09d9a68d…`) 3b 1.025088 / 3d 1.048606 wash (0.993× q2only).
    qwen_prefill_async_down_enabled,
    "AX_MLX_QWEN_PREFILL_ASYNC_DOWN"
);

/// Whether Qwen prefill should async-submit FFN down before residual.
pub(crate) fn should_qwen_prefill_async_down_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_LAST_TOKEN_O_PROJ` — on last-position-only
    /// generate prefill (`seq >= 1024`), slice SDPA / LA recurrent output
    /// to the last token *before* flatten + o_proj / LA out_proj. KV and
    /// linear state are already written. Not skip-unused-LA-out (cache-only
    /// skip of the whole last-layer out_proj), not a fuse/compile/bit-width
    /// overlay, not eval/async/contiguous.
    ///
    /// **Default: OFF**. Remasured binary `ad3de508…` (2026-08-14): 3b
    /// 1.026098 / 3d 1.051811 wash (0.994× q2only). One last-layer o_proj
    /// slice cannot move the 1.15/1.20 bars.
    qwen_prefill_last_token_o_proj_enabled,
    "AX_MLX_QWEN_PREFILL_LAST_TOKEN_O_PROJ"
);

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_REUSE_ROPE` — precompute NeoX cos/sin once per
    /// prefill forward (`seq >= 1024`) and apply to every full-attn Q/K.
    /// Not compiled QK-RoPE (closed), not fused prefill attention (closed),
    /// not last-token o_proj (closed 3d miss), not eval/async/contiguous.
    ///
    /// **Default: OFF**. Remasured binary `fc8b7496…` (2026-08-14): community
    /// and AXQ p2048 crashed (`SSE stream ended without a terminal response`)
    /// on the first 1024-token chunk. Skipping fused C++ qk_norm_rope for the
    /// portable apply is a regression. Helpers stay for the unit tests.
    qwen_prefill_reuse_rope_enabled,
    "AX_MLX_QWEN_PREFILL_REUSE_ROPE"
);

/// Whether Qwen prefill should reuse one cos/sin table across full-attn layers.
pub(crate) fn should_qwen_prefill_reuse_rope(model_family: &str, seq: i32) -> bool {
    should_qwen_prefill_reuse_rope_for(qwen_prefill_reuse_rope_enabled(), model_family, seq)
}

/// Pure helper for [`should_qwen_prefill_reuse_rope`].
pub(crate) fn should_qwen_prefill_reuse_rope_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

/// Whether Qwen last-only prefill should run o_proj on the last token only.
pub(crate) fn should_qwen_prefill_last_token_o_proj(
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    should_qwen_prefill_last_token_o_proj_for(
        qwen_prefill_last_token_o_proj_enabled(),
        model_family,
        last_position_only,
        seq,
    )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_LAST_QUERY_SDPA` — on last-position-only generate
    /// prefill (`seq >= 1024`), write full K/V then run Q+SDPA on the last
    /// query only. Implied when `AX_MLX_QWEN_PREFILL_LAST_QUERY_Q_PROJ` is
    /// on (Q is already S=1). Not last-token o_proj (closed: slices *after*
    /// full SDPA), not skip-unused-LA-out (last 27B layer is full-attn).
    ///
    /// **Default: OFF**. Remasured binary `6d4e0d38…` (2026-08-14): 3b
    /// 1.029076 / 3d 1.054203 wash (0.997× q2only). Last-query SDPA is one
    /// full-attn layer and does not cut compute-bound qmm.
    qwen_prefill_last_query_sdpa_enabled,
    "AX_MLX_QWEN_PREFILL_LAST_QUERY_SDPA"
);

/// Whether Qwen last-only prefill should SDPA the last query only.
/// Last-token Q proj and skip-unused-QK-norm already yield S=1 Q, so those
/// flags imply this one.
pub(crate) fn should_qwen_prefill_last_query_sdpa(
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    should_qwen_prefill_last_query_sdpa_for(
        qwen_prefill_last_query_sdpa_enabled()
            || qwen_prefill_last_query_q_proj_enabled()
            || qwen_prefill_skip_unused_qk_norm_enabled(),
        model_family,
        last_position_only,
        seq,
    )
}

/// Pure helper for [`should_qwen_prefill_last_query_sdpa`].
pub(crate) fn should_qwen_prefill_last_query_sdpa_for(
    enabled: bool,
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    enabled
        && last_position_only
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_LAST_QUERY_Q_PROJ` — on last-position-only
    /// generate prefill (`seq >= 1024`), write full K/V then run `q_proj`
    /// on the last token only. Not last-query SDPA (closed: still paid
    /// full-seq Q qmm then sliced), not last-token o_proj (closed).
    ///
    /// **Default: OFF**. First remasure `f763ca23…` crashed p2048 (Q S=1,
    /// SDPA used full-seq). Cleanup remasure binary `13a85878…` (2026-08-14):
    /// no crash; 3a PASS; 3d 903.383/857.999=**1.052896 FAIL** (need 986.699);
    /// vs q2only 0.994 wash. AXQ killed after 3d FAIL. Last-layer Q skip
    /// does not cut compute-bound qmm.
    qwen_prefill_last_query_q_proj_enabled,
    "AX_MLX_QWEN_PREFILL_LAST_QUERY_Q_PROJ"
);

/// Whether Qwen last-only prefill should project Q on the last token only.
pub(crate) fn should_qwen_prefill_last_query_q_proj(
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    should_qwen_prefill_last_query_q_proj_for(
        qwen_prefill_last_query_q_proj_enabled(),
        model_family,
        last_position_only,
        seq,
    )
}

/// Pure helper for [`should_qwen_prefill_last_query_q_proj`].
pub(crate) fn should_qwen_prefill_last_query_q_proj_for(
    enabled: bool,
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    enabled
        && last_position_only
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_SKIP_UNUSED_QK_NORM` — on last-position-only
    /// generate prefill (`seq >= 1024`), slice full-seq Q to the last token
    /// *before* QK-norm + RoPE so the discarded prefix does not pay RMSNorm.
    /// Last-token Q proj already yields S=1 (no-op). Not last-query SDPA
    /// (closed: still paid full-seq Q-norm then sliced), not FFN /
    /// contiguous / compile / skip-astype.
    ///
    /// **Default: OFF**. Remasured binary `ece19de3…` (2026-08-14): 3a PASS;
    /// 3d 903.798/857.999=**1.053380 FAIL** (need 986.699); vs q2only 0.995
    /// wash. AXQ killed after 3d FAIL. Last-layer QK-norm skip does not cut
    /// compute-bound qmm.
    qwen_prefill_skip_unused_qk_norm_enabled,
    "AX_MLX_QWEN_PREFILL_SKIP_UNUSED_QK_NORM"
);

/// Whether Qwen last-only prefill should skip unused prefix QK-norm.
pub(crate) fn should_qwen_prefill_skip_unused_qk_norm(
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    should_qwen_prefill_skip_unused_qk_norm_for(
        qwen_prefill_skip_unused_qk_norm_enabled(),
        model_family,
        last_position_only,
        seq,
    )
}

/// Pure helper for [`should_qwen_prefill_skip_unused_qk_norm`].
pub(crate) fn should_qwen_prefill_skip_unused_qk_norm_for(
    enabled: bool,
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    enabled
        && last_position_only
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

/// Pure helper for [`should_qwen_prefill_last_token_o_proj`].
pub(crate) fn should_qwen_prefill_last_token_o_proj_for(
    enabled: bool,
    model_family: &str,
    last_position_only: bool,
    seq: i32,
) -> bool {
    enabled
        && last_position_only
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_ASYNC_SDPA` — `async_eval([sdpa])` at
    /// `seq >= 1024` after full-attn SDPA so it submits before flatten +
    /// o_proj is built. Not async-down (closed), not async-LA-outputs
    /// (closed), not fused-attn (closed), not reuse-RoPE (crashed).
    ///
    /// **Default: OFF**. Remasured binary `db50b0f2…` (2026-08-14): 3b
    /// 1.028962 / 3d 1.050581 wash (0.996× q2only). Async submit of SDPA
    /// does not cut compute-bound qmm.
    qwen_prefill_async_sdpa_enabled,
    "AX_MLX_QWEN_PREFILL_ASYNC_SDPA"
);

/// Whether Qwen prefill should async-submit SDPA before o_proj.
pub(crate) fn should_qwen_prefill_async_sdpa_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_ASYNC_GD` — `async_eval([gd])` at `seq >= 1024`
    /// after GatedDelta so the recurrent kernel submits before
    /// rms_norm_gated + out_proj is built. Not async-LA-outputs (packed
    /// QKVZ/BA, closed), not async-SDPA (closed), not GD-chunkwise (closed).
    ///
    /// **Default: OFF**. Remasured binary `af8582ff…` (2026-08-14): 3b
    /// 1.031631 / 3d 1.054870 wash (0.999× q2only). Async submit of
    /// GatedDelta does not cut compute-bound qmm.
    qwen_prefill_async_gd_enabled,
    "AX_MLX_QWEN_PREFILL_ASYNC_GD"
);

/// Whether Qwen prefill should async-submit GatedDelta before LA out_proj.
pub(crate) fn should_qwen_prefill_async_gd_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_EVAL_GD` — `eval([gd])` at `seq >= 1024` after
    /// GatedDelta so the recurrent kernel materializes once before
    /// rms_norm_gated + out_proj. Not async-GD (closed wash), not
    /// eval-LA-input (before QKVZ/BA, closed), not eval-FFN-hidden (closed).
    ///
    /// **Default: OFF**. Remasured binary `09808d15…` (2026-08-14): 3b
    /// 1.024523 / 3d 1.047978 wash/regression (0.992× q2only). Sync eval of
    /// GatedDelta does not cut compute-bound qmm.
    qwen_prefill_eval_gd_enabled,
    "AX_MLX_QWEN_PREFILL_EVAL_GD"
);

/// Whether Qwen prefill should eval GatedDelta before LA out_proj.
pub(crate) fn should_qwen_prefill_eval_gd_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_CONTIGUOUS_GD` — `contiguous(gd)` at
    /// `seq >= 1024` after GatedDelta so rms_norm_gated + out_proj see a
    /// packed activation. Not GD-contiguous *inputs* (closed), not FFN/LA/attn
    /// weight contiguous (closed), not eval/async-GD (closed).
    ///
    /// **Default: OFF**. Remasured binary `2863e243…` (2026-08-14): 3b
    /// 1.029082 / 3d 1.053013 wash (0.997× q2only). Contiguous GatedDelta
    /// output does not cut compute-bound qmm.
    qwen_prefill_contiguous_gd_enabled,
    "AX_MLX_QWEN_PREFILL_CONTIGUOUS_GD"
);

/// Whether Qwen prefill should contiguous GatedDelta before LA out_proj.
pub(crate) fn should_qwen_prefill_contiguous_gd_for(enabled: bool, seq: i32) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_SPLIT_PACKED` — at `seq >= 1024`, run Qwen dense
    /// FFN gate/up as two steel `quantized_matmul`s instead of one packed
    /// qmm with 2× output rows. Gemma prefill already prefers split because
    /// two qmatmuls beat packed at 128/512/2048. Not a fuse, compile, async,
    /// contiguous, eval, tile, or bit-width overlay. Not the closed 4-bit
    /// *pack* (that merged split → packed and regressed).
    ///
    /// **Default: OFF**. Remasured binary `efe6e151…` (2026-08-14): 3b
    /// 1.025586 / 3d 1.050229 wash (0.993× q2only). Two steel qmatmuls do
    /// not beat packed 2×-wide qmm at M=1024 on this 27B path.
    qwen_prefill_split_packed_enabled,
    "AX_MLX_QWEN_PREFILL_SPLIT_PACKED"
);

/// Whether Qwen prefill should split packed gate/up into two qmms.
pub(crate) fn should_qwen_prefill_split_packed(model_family: &str, seq: i32) -> bool {
    should_qwen_prefill_split_packed_for(qwen_prefill_split_packed_enabled(), model_family, seq)
}

/// How the Qwen prefill dequant-dense route holds the dense weight.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PrefillDequantDenseMode {
    /// Route disabled (steel qmm).
    Off,
    /// Dequantize once per weight and keep the `[in, out]` dense copy
    /// resident for the process (2 bytes per parameter: ~54 GB on the 27B).
    Cached,
    /// Dequantize inside the prefill graph on every call; the dense copy is
    /// a transient that MLX frees after the matmul. Costs one extra
    /// bandwidth pass per chunk, holds no resident copy.
    Transient,
}

/// `AX_MLX_QWEN_PREFILL_DEQUANT_DENSE` — at `seq >= 1024`, dequantize
/// affine weights once and run steel dense `matmul` instead of
/// `quantized_matmul`. This changes the compute kernel (dense GEMM vs
/// fused dequant+MMA), not overlay/eval/async/contiguous/split/bit-width.
/// Not a Hub requant. Decode GEMV (seq=1) stays on steel qmm.
///
/// **Default: OFF**. Remasured binary `81a35c6f…` (2026-08-14) with
/// `AX_MLX_QWEN_PREFILL_DEQUANT_DENSE=1`: 3b **0.998513** / 3d
/// **1.020320** regression (0.967× q2only). Dense GEMM is slower than
/// steel qmm at M=1024 on this 27B path on the M5 Max.
///
/// M2 Ultra (no NAX, no native bf16; 2026-10-10, 27B MXFP4): the same
/// flag measured p2048 prefill 255.5 vs 215.3 tok/s (+19%), because
/// steel dense GEMM beats the MXFP4 qmm there. The value `transient`
/// selects [`qwen_prefill_dequant_dense_mode`]'s per-call dequant (no
/// resident dense copy); truthy values keep the cached copy.
///
/// `AX_MLX_QWEN_PREFILL_DEQUANT_DENSE` as a mode: `auto` (default) is the
/// transient per-call dequant on GPUs without native bf16 and off
/// elsewhere; `transient` forces the per-call dequant, any truthy spelling
/// the resident cached copy, any falsy spelling off (ASCII
/// case-insensitive, whitespace trimmed).
pub(crate) fn qwen_prefill_dequant_dense_mode() -> PrefillDequantDenseMode {
    static CACHED: OnceLock<PrefillDequantDenseMode> = OnceLock::new();
    *CACHED.get_or_init(|| {
        prefill_dequant_dense_mode_for(
            std::env::var("AX_MLX_QWEN_PREFILL_DEQUANT_DENSE")
                .ok()
                .as_deref(),
            || mlx_sys::gpu_device_architecture().ok(),
        )
    })
}

/// Pure policy behind [`qwen_prefill_dequant_dense_mode`]. `auto` (and
/// unset) selects the transient dense GEMM on GPUs without native bf16
/// (where the steel dense GEMM beats the MXFP4 qmm) and stays off
/// elsewhere; `transient` / truthy / falsy force a mode.
pub(crate) fn prefill_dequant_dense_mode_for(
    raw: Option<&str>,
    architecture: impl FnOnce() -> Option<String>,
) -> PrefillDequantDenseMode {
    match raw
        .map(|value| value.trim_ascii().to_ascii_lowercase())
        .as_deref()
    {
        Some("transient") => PrefillDequantDenseMode::Transient,
        Some("auto") | None => {
            if gpu_lacks_native_bf16(architecture) {
                PrefillDequantDenseMode::Transient
            } else {
                PrefillDequantDenseMode::Off
            }
        }
        Some(value) if parse_bool_value(value) => PrefillDequantDenseMode::Cached,
        _ => PrefillDequantDenseMode::Off,
    }
}

/// Minimum prefill chunk length (tokens) for the dequant-dense route,
/// `AX_MLX_QWEN_PREFILL_DEQUANT_DENSE_MIN_SEQ`. Default 1024 (the M5 Max
/// crossover) on native-bf16 GPUs and 512 on GPUs without native bf16,
/// where the M2 Ultra measured p512 prefill 308 vs 284 tok/s with the
/// transient dense GEMM admitted at 512 (p128 unchanged).
pub(crate) fn qwen_prefill_dequant_dense_min_seq() -> i32 {
    static CACHED: OnceLock<i32> = OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_positive_usize_env("AX_MLX_QWEN_PREFILL_DEQUANT_DENSE_MIN_SEQ")
            .and_then(|value| i32::try_from(value).ok())
            .unwrap_or_else(|| {
                prefill_dequant_dense_default_min_seq(|| mlx_sys::gpu_device_architecture().ok())
            })
    })
}

/// Pure default behind [`qwen_prefill_dequant_dense_min_seq`].
pub(crate) fn prefill_dequant_dense_default_min_seq(
    architecture: impl FnOnce() -> Option<String>,
) -> i32 {
    if gpu_lacks_native_bf16(architecture) {
        512
    } else {
        QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
    }
}

env_flag!(
    /// `AX_MLX_QWEN_LA_NORM_QKVZ_FUSE` — at `seq >= 1024`, fuse linear-attn
    /// `attn_norm` into packed QKVZ/BA `quantized_matmul` via
    /// `rms_norm_quantized_matmul`. Not FFN fuse, not dequant-dense, not the
    /// closed full-attn `AX_MLX_QWEN_ATTN_NORM_QKV_FUSE`.
    ///
    /// **Default: OFF**. Remasured binary `1fe62f3b…` (2026-08-14): 3b
    /// 1.027604 / 3d 1.052036 wash (0.995× q2only). Fusing RMSNorm into LA
    /// qmm does not cut compute-bound qmm.
    qwen_la_norm_qkvz_fuse_enabled,
    "AX_MLX_QWEN_LA_NORM_QKVZ_FUSE"
);

/// Whether Qwen prefill should fuse attn RMSNorm into LA QKVZ/BA qmm.
pub(crate) fn should_qwen_la_norm_qkvz_fuse(model_family: &str, seq: i32) -> bool {
    should_qwen_la_norm_qkvz_fuse_for(qwen_la_norm_qkvz_fuse_enabled(), model_family, seq)
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_SKIP_BF16_ASTYPE` — when the embedding gather is
    /// already BF16, skip the redundant `astype(..., bfloat16)` on Qwen
    /// prefill (`seq > 1`). Not FFN, not contiguous, not compile.
    ///
    /// **Default: OFF**. Remasured binary `f2afbf68…` (2026-08-14): 3b
    /// 1.027348 / 3d 1.052426 wash (0.995× q2only). Skipping a no-op
    /// embed astype does not cut compute-bound qmm.
    qwen_prefill_skip_bf16_astype_enabled,
    "AX_MLX_QWEN_PREFILL_SKIP_BF16_ASTYPE"
);

/// Whether Qwen prefill should skip a no-op BF16 astype.
pub(crate) fn should_qwen_prefill_skip_bf16_astype(model_family: &str, seq: i32) -> bool {
    should_qwen_prefill_skip_bf16_astype_for(
        qwen_prefill_skip_bf16_astype_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_qwen_prefill_skip_bf16_astype`].
pub(crate) fn should_qwen_prefill_skip_bf16_astype_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq > 1
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_FLAT_QMM` — reshape every Qwen prefill `qw`
    /// activation `[B,S,H] → [B*S,H]` before steel `quantized_matmul`, then
    /// restore `[B,S,out]`. Not FFN-only flat-ffn (closed wash), not last-
    /// layer Q/SDPA (closed crash/wash), not dequant-dense (regression).
    /// Changes the qmm leading shape so steel can pick a 2-D GEMM kernel.
    ///
    /// **Default: OFF**. Remasured binary `8926e7f1…` (2026-08-14): community
    /// p2048 903.763/857.999=1.053338 wash (0.995× q2only). Flattening every
    /// prefill qmm to 2-D does not beat 3-D steel qmm. AXQ killed after 3d
    /// FAIL. Helpers stay for the unit tests.
    qwen_prefill_flat_qmm_enabled,
    "AX_MLX_QWEN_PREFILL_FLAT_QMM"
);

/// Whether every Qwen prefill qmm should flatten to a 2-D leading dim.
pub(crate) fn should_qwen_prefill_flat_qmm_for(enabled: bool, seq: i32, rank: usize) -> bool {
    enabled && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ && rank == 3
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_TILE_QMM` — run steel `quantized_matmul` on
    /// 512-token slices of `[B,S,H]` at `seq >= 1024`, then concatenate.
    /// Changes the qmm leading dim (M=512 vs M=1024). Not flatten-qmm
    /// (closed: rank change), not chunk-1280/single-2048 (closed), not
    /// last-layer Q/SDPA/QK-norm, not bit-width overlay.
    ///
    /// **Default: OFF**. Remasured binary `6bf46184…` (2026-08-14): 3a PASS
    /// (p2048 pre 869.531/931.742=0.933231); 3d 869.531/857.999=**1.013440
    /// FAIL** (need 986.699); vs q2only **0.957 regression**. Two M=512
    /// steel launches lose to one M=1024. AXQ killed after 3d FAIL.
    qwen_prefill_tile_qmm_enabled,
    "AX_MLX_QWEN_PREFILL_TILE_QMM"
);

/// Whether Qwen prefill qmm should tile the sequence dim.
pub(crate) fn should_qwen_prefill_tile_qmm_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

pub(crate) const QWEN_PREFILL_QMM_TILE: i32 = 512;

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_DUAL_AFFINE_QMM` — one C++ call for Qwen split
    /// prefill gate+up steel `quantized_matmul` at `seq >= 1024`. Not
    /// tile/flatten (closed), not compile-block (compiled dual / split FFN
    /// compile closed), not dual-stream (regression), not dual_qmm_swiglu
    /// (regression), not last-layer skip. Qwen never reached the existing
    /// Gemma `uses_geglu` dual-affine branch.
    ///
    /// **Default: OFF**. Remasured binary `94067aea…` (2026-08-15): 3a PASS
    /// (p2048 pre 901.800/930.594=0.969058); 3d 901.800/857.999=**1.051050
    /// FAIL** (need 986.699); vs q2only 0.993 wash. One C++ FFI for two
    /// steel qmms does not beat two Rust qw. AXQ killed after 3d FAIL.
    qwen_prefill_dual_affine_qmm_enabled,
    "AX_MLX_QWEN_PREFILL_DUAL_AFFINE_QMM"
);

/// Whether Qwen split prefill should issue gate+up as one dual-affine qmm.
pub(crate) fn should_qwen_prefill_dual_affine_qmm_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_SKIP_UNUSED_EMBED_CLIP` — skip the Metal `clip`
    /// of token ids before embed gather on Qwen prefill (`seq >= 1024`).
    /// Contract prompts are in-range; the clip is a safety gather for
    /// malformed client ids. Not FFN/qmm/compile/last-layer, not
    /// skip-astype / async-embed (closed washes).
    ///
    /// **Default: OFF**. Remasured binary `3ee188a3…` (2026-08-15): 3a PASS
    /// (p2048 pre 903.379/931.044=0.970286); 3d 903.379/857.999=**1.052891
    /// FAIL** (need 986.699); vs q2only 0.994 wash. AXQ killed after 3d
    /// FAIL. Skipping one embed-id clip does not cut compute-bound qmm.
    qwen_prefill_skip_unused_embed_clip_enabled,
    "AX_MLX_QWEN_PREFILL_SKIP_UNUSED_EMBED_CLIP"
);

env_flag_default_on!(
    /// `AX_MLX_QWEN_PREFILL_SKIP_UNUSED_F32_SDPA` — keep Qwen prefill SDPA
    /// in the model dtype at `seq >= 128` (was `>= 1024`; lowered to the
    /// Gemma 4 contract gate for the fleet short-prefill miss — p128/p512
    /// paid the upcast on every full-attn layer). `AX_MLX_MULTI_TOKEN_F32_ATTENTION`
    /// is default-ON for Gemma short teacher-forced verify; on 27B prefill
    /// it upcasts every full-attn Q/K/V to f32 (16 layers × two 1024
    /// chunks). Decode `seq==1` and short MTP verify stay on the Gemma
    /// exactness path. Not FFN/qmm/compile/last-layer, not skip-embed-clip.
    ///
    /// **Default: ON** (kill switch `=0`). Remasured binary `fbf0b12d…`
    /// (2026-08-15): 3a PASS (p2048 pre 914.746/931.574=0.981936); 3d
    /// 914.746/857.999=**1.066139 FAIL** (need 986.699); vs q2only
    /// **1.0068** small gain, not 1.15. AXQ killed after 3d FAIL. bf16 SDPA
    /// does not cut compute-bound qmm.
    /// M3 Max re-measure (2026-08-16, qwen3.8-27b-axq-4bit, fair_prefill_
    /// bench_probe, 5 reps): p2048 192.1 vs 191.9 baseline (wash); p10240
    /// **172.0 vs 166.7 (+3.2%)** — the f32 K/V astype cost grows with the
    /// cached prefix, so the win appears at agentic prompt lengths the p2048
    /// gate never exercised. Do NOT stack with NATIVE_OFFSET_CAUSAL: the
    /// pair regresses (176.6 @ p2048, 165.6 @ p10240).
    qwen_prefill_skip_unused_f32_sdpa_enabled,
    "AX_MLX_QWEN_PREFILL_SKIP_UNUSED_F32_SDPA"
);

env_flag_default_on!(
    /// `AX_MLX_HY_V3_PREFILL_SKIP_F32_SDPA` — keep Hy-MT2 (`hy_v3`) prefill SDPA
    /// in the model dtype at `seq >= 128`, like the Qwen/Gemma 4 contract gate.
    /// `AX_MLX_MULTI_TOKEN_F32_ATTENTION` is default-ON for short teacher-forced
    /// verify (`seq` 2..=8); on a prefill chunk it casts the whole cached K/V
    /// of every full-attention layer to f32 and runs the SDPA in f32. All 48
    /// `hy_v3` layers are full attention, so the cost grows with the cached
    /// prefix.
    ///
    /// **Default: ON** (kill switch `=0`), `hy_v3` only. M2 Ultra, MXFP4 pack,
    /// prefix cache off, 24-token greedy output identical in every arm:
    /// p2066 2.28 -> 2.13 s, p3369 3.79 -> 3.36 s, p10248 16.32 -> 13.27 s
    /// (-19%). Stacking `AX_MLX_NATIVE_OFFSET_CAUSAL=1` gave p10248 12.85 s
    /// (a further 3%) and is deliberately not enabled: the Qwen flag above
    /// documents that the pair regresses on M3 Max, and there is no `hy_v3`
    /// evidence on other hosts.
    hy_v3_prefill_skip_f32_sdpa_enabled,
    "AX_MLX_HY_V3_PREFILL_SKIP_F32_SDPA"
);

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_BF16_EMBED_DEQUANT` — dequantize gathered
    /// embedding rows to BF16 instead of the MLX default f32, then
    /// `astype` to BF16. Not skip-astype (that only skips a no-op when
    /// the gather is already BF16), not skip-embed-clip, not FFN/qmm/
    /// compile/last-layer/f32-SDPA.
    ///
    /// **Default: OFF**. Remasured binary `5afde179…` (2026-08-15): 3a PASS
    /// (p2048 pre 901.813/930.039=0.969651); 3d 901.813/857.999=**1.051065
    /// FAIL** (need 986.699); vs q2only 0.993 wash. AXQ killed after 3d
    /// FAIL. BF16 embed dequant does not cut compute-bound qmm.
    qwen_prefill_bf16_embed_dequant_enabled,
    "AX_MLX_QWEN_PREFILL_BF16_EMBED_DEQUANT"
);

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_NATIVE_OFFSET_CAUSAL` — on Qwen prefill
    /// `seq >= 1024`, use MLX native `mask="causal"` for the offset-1024
    /// second chunk instead of an O(seq×key) bool array. Prior
    /// `AX_MLX_NATIVE_OFFSET_CAUSAL` remasure (889 vs 891) ran under the
    /// default-ON f32 SDPA upcast; this pairs with
    /// `AX_MLX_QWEN_PREFILL_SKIP_UNUSED_F32_SDPA`. Not FFN/qmm/compile/
    /// last-layer, not embed-clip / bf16-dequant.
    ///
    /// **Default: OFF**. Remasured binary `890e5d30…` (2026-08-15) stacked
    /// with `SKIP_UNUSED_F32_SDPA=1`: 3a PASS (p2048 pre
    /// 915.689/930.961=0.983596); 3d 915.689/857.999=**1.067238 FAIL**
    /// (need 986.699); vs q2only 1.008; vs f32-skip-only 1.001 wash.
    /// AXQ killed after 3d FAIL. Native causal does not add on top of bf16
    /// SDPA.
    qwen_prefill_native_offset_causal_enabled,
    "AX_MLX_QWEN_PREFILL_NATIVE_OFFSET_CAUSAL"
);

env_flag_default_on!(
    /// `AX_MLX_NAX_ATTENTION` — allow Neural Accelerator attention policy
    /// (allowlisted full-attn native `mask="causal"` at `seq >= 1024`) on
    /// M5+ running macOS 26.2+.
    ///
    /// **Default: ON** when [`crate::hardware::neural_accelerator_active`]
    /// is true. Kill-switch via `AX_MLX_NAX_ATTENTION=0`. Off-switch only:
    /// the flag cannot enable the route on M1–M4 or macOS < 26.2.
    nax_attention_allowed,
    "AX_MLX_NAX_ATTENTION"
);

/// Hardware + kill-switch predicate for NAX attention policy.
pub(crate) fn nax_attention_enabled() -> bool {
    nax_attention_enabled_for(
        nax_attention_allowed(),
        crate::hardware::neural_accelerator_active(),
    )
}

/// Pure helper for [`nax_attention_enabled`].
pub(crate) fn nax_attention_enabled_for(allowed: bool, neural_accelerator_active: bool) -> bool {
    allowed && neural_accelerator_active
}

/// Whether a model family may use native offset-causal SDPA on NAX hosts.
pub(crate) fn nax_native_offset_causal_family(model_family: &str) -> bool {
    matches!(
        model_family.to_ascii_lowercase().as_str(),
        "qwen3"
            | "qwen3_5"
            | "qwen3_next"
            | "qwen3_vl"
            | "qwen3_vl_moe"
            | "llama3"
            | "llama4"
            | "mistral3"
            | "mixtral"
            | "glm4_moe_lite"
            | "gpt_oss"
            | "muse_glimmer"
            | "minimax_m3"
            | "minicpmv4_6"
            | "nemotron_h"
    )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_SKIP_UNUSED_SWIGLU_COMPILE` — at `seq >= 1024`,
    /// run Qwen `silu(gate)*up` as imperative `silu_mul` instead of the
    /// default-ON `AX_MLX_PREFILL_FFN_COMPILE_SWIGLU` closure. Packed Qwen
    /// prefill compile is already known slower at the 512-token boundary;
    /// this is the shipped split-activation compile tax (mutex + try_apply
    /// on every dense FFN layer × two 1024 chunks). Not an opt-in FFN-block
    /// / down / dual-gate compile remasure (those closed as wash).
    ///
    /// **Default: OFF**.
    qwen_prefill_skip_unused_swiglu_compile_enabled,
    "AX_MLX_QWEN_PREFILL_SKIP_UNUSED_SWIGLU_COMPILE"
);

/// Whether Qwen prefill should skip the unused SwiGLU compile.
pub(crate) fn should_qwen_prefill_skip_unused_swiglu_compile(model_family: &str, seq: i32) -> bool {
    should_qwen_prefill_skip_unused_swiglu_compile_for(
        qwen_prefill_skip_unused_swiglu_compile_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_qwen_prefill_skip_unused_swiglu_compile`].
pub(crate) fn should_qwen_prefill_skip_unused_swiglu_compile_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

/// Whether the Qwen env opt-in permits native offset-causal SDPA.
pub(crate) fn should_qwen_prefill_native_offset_causal_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

/// Whether prefill should use native offset-causal SDPA.
///
/// The Qwen env opt-in is host-independent and Qwen-only. NAX hosts extend
/// the route to the explicit full-attention family allowlist. Sliding-window
/// layers continue to materialize their required masks.
pub(crate) fn should_prefill_native_offset_causal(model_family: &str, seq: i32) -> bool {
    should_prefill_native_offset_causal_for(
        qwen_prefill_native_offset_causal_enabled(),
        nax_attention_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_prefill_native_offset_causal`].
pub(crate) fn should_prefill_native_offset_causal_for(
    qwen_opt_in_enabled: bool,
    nax_enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    should_qwen_prefill_native_offset_causal_for(qwen_opt_in_enabled, model_family, seq)
        || (nax_enabled
            && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
            && nax_native_offset_causal_family(model_family))
}

/// Whether Qwen prefill should dequant embeddings directly to BF16.
pub(crate) fn should_qwen_prefill_bf16_embed_dequant(model_family: &str, seq: i32) -> bool {
    should_qwen_prefill_bf16_embed_dequant_for(
        qwen_prefill_bf16_embed_dequant_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_qwen_prefill_bf16_embed_dequant`].
pub(crate) fn should_qwen_prefill_bf16_embed_dequant_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

/// Whether Qwen prefill should skip the unused f32 SDPA upcast.
pub(crate) fn should_qwen_prefill_skip_unused_f32_sdpa(model_family: &str, seq: i32) -> bool {
    should_qwen_prefill_skip_unused_f32_sdpa_for(
        qwen_prefill_skip_unused_f32_sdpa_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_qwen_prefill_skip_unused_f32_sdpa`].
///
/// Contract-prefill gate is `seq >= 128`, mirroring
/// [`should_gemma4_prefill_skip_unused_f32_sdpa_for`]: the f32 upcast exists
/// for short teacher-forced MTP verify (`seq` 2..=8), and decode `seq == 1`
/// never arms the guard. The former `seq >= 1024` gate left every p128/p512
/// full-attention layer paying a Q/K/V f32 round-trip that mlxcel never pays
/// (PRD-M5-FLEET-AX-VS-MLXCEL short-prefill miss).
pub(crate) fn should_qwen_prefill_skip_unused_f32_sdpa_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= 128
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next" | "qwen3_vl_moe" | "qwen3_vl"
        )
}

/// Whether Hy-MT2 (`hy_v3`) prefill should skip the unused f32 SDPA upcast.
pub(crate) fn should_hy_v3_prefill_skip_f32_sdpa(model_family: &str, seq: i32) -> bool {
    should_hy_v3_prefill_skip_f32_sdpa_for(hy_v3_prefill_skip_f32_sdpa_enabled(), model_family, seq)
}

/// Pure helper for [`should_hy_v3_prefill_skip_f32_sdpa`]. The `seq >= 128`
/// gate mirrors [`should_qwen_prefill_skip_unused_f32_sdpa_for`]: decode
/// (`seq == 1`) never arms the guard and n-gram verify windows (`seq` 2..=8)
/// keep the f32 exactness path.
pub(crate) fn should_hy_v3_prefill_skip_f32_sdpa_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled && seq >= 128 && model_family.eq_ignore_ascii_case("hy_v3")
}

/// Whether Qwen prefill should skip the unused embed-id clip.
pub(crate) fn should_qwen_prefill_skip_unused_embed_clip(model_family: &str, seq: i32) -> bool {
    should_qwen_prefill_skip_unused_embed_clip_for(
        qwen_prefill_skip_unused_embed_clip_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_qwen_prefill_skip_unused_embed_clip`].
pub(crate) fn should_qwen_prefill_skip_unused_embed_clip_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_ASYNC_EMBED` — after token embed (+ optional
    /// `hidden_states_scale`), `async_eval([hidden])` at `seq >= 1024` so
    /// the GPU starts the gather while the host builds the first-layer
    /// graph. Not skip-astype (closed wash), not pipeline-block
    /// `async_eval(hidden)` after layers (closed), not post-qmm async
    /// (gate-up / packed / LA / down / SDPA / GD, all closed).
    ///
    /// **Default: OFF**. Remasured binary `a3d8e261…` (2026-08-14): 3b
    /// 1.029260 / 3d 1.054017 wash (0.997× q2only). Async submit of the
    /// embed gather does not cut compute-bound qmm.
    qwen_prefill_async_embed_enabled,
    "AX_MLX_QWEN_PREFILL_ASYNC_EMBED"
);

/// Whether Qwen prefill should async-submit the embedding gather.
pub(crate) fn should_qwen_prefill_async_embed_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

/// Pure helper for [`should_qwen_la_norm_qkvz_fuse`].
pub(crate) fn should_qwen_la_norm_qkvz_fuse_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

/// Whether Qwen prefill should replace qmm with dequant + dense GEMM.
#[cfg(test)]
pub(crate) fn should_qwen_prefill_dequant_dense_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    should_qwen_prefill_dequant_dense_for_min_seq(
        enabled,
        model_family,
        seq,
        QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ,
    )
}

/// [`should_qwen_prefill_dequant_dense_for`] with an explicit chunk floor.
pub(crate) fn should_qwen_prefill_dequant_dense_for_min_seq(
    enabled: bool,
    model_family: &str,
    seq: i32,
    min_seq: i32,
) -> bool {
    enabled
        && seq >= min_seq.max(2)
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

/// Pure helper for [`should_qwen_prefill_split_packed`].
pub(crate) fn should_qwen_prefill_split_packed_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq >= QWEN_PACKED_LA_INPUTS_COMPILE_MIN_SEQ
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "qwen3_5" | "qwen3_next"
        )
}

/// Whether Qwen prefill should merge matching-bit QKVZ/BA into one qmm.
pub(crate) fn should_qwen_la_fused_qkvz_ba_qmm(seq: i32, same_quant: bool) -> bool {
    should_qwen_la_fused_qkvz_ba_qmm_for(qwen_la_fused_qkvz_ba_qmm_enabled(), seq, same_quant)
}

/// Pure helper for [`should_qwen_la_fused_qkvz_ba_qmm`].
pub(crate) fn should_qwen_la_fused_qkvz_ba_qmm_for(
    enabled: bool,
    seq: i32,
    same_quant: bool,
) -> bool {
    enabled && seq > 1 && same_quant
}

/// Whether GatedDelta prefill should materialize contiguous QKV/AB.
pub(crate) fn should_qwen_gated_delta_prefill_contiguous(seq: i32) -> bool {
    should_qwen_gated_delta_prefill_contiguous_for(
        qwen_gated_delta_prefill_contiguous_enabled(),
        seq,
    )
}

/// Pure helper for [`should_qwen_gated_delta_prefill_contiguous`].
pub(crate) fn should_qwen_gated_delta_prefill_contiguous_for(enabled: bool, seq: i32) -> bool {
    enabled && seq > 1
}

env_flag!(
    /// `AX_MLX_GEMMA_DIRECT_CPP_QK_NORM_ROPE` — opt-in Gemma-family direct C++
    /// route for standard-attention Q/K `as_strided -> rms_norm -> rope`
    /// (including proportional-RoPE full-attention layers that pass freqs).
    ///
    /// **Default: OFF**. Residual vs mlxcel `compiled_q_path_proportional`:
    /// AX already had the C++ composite. Enabling it for gemma* pure 13.8k
    /// prefill on mbp-m5 (2026-07-24) measured ~+1.6% cold wall vs portable
    /// multi-FFI path (pure-gemma-qkrope-ab). Keep opt-in for decode-focused
    /// A/B; pure prefill thr path remains portable.
    ///
    /// Pair with `AX_MLX_COMPILED_QK_NORM_ROPE=1` (mlx-sys C++) to also wrap
    /// the freqs path in `mx::compile` (mlxcel `compiled_q_path_proportional`
    /// parity). Both flags stay opt-in until pure A/B shows a stable cut.
    gemma_direct_cpp_qk_norm_rope_enabled,
    "AX_MLX_GEMMA_DIRECT_CPP_QK_NORM_ROPE"
);

env_flag!(
    /// `AX_MLX_DIRECT_CPP_LINEAR_ATTENTION_INPUTS` — opt-in direct C++ route
    /// for Qwen linear-attention packed QKVZ/BA projection staging. This
    /// global flag force-enables the route for any compatible caller shape.
    ///
    /// **Default: OFF**. The Qwen3.5/Qwen3Next production default is controlled
    /// by `AX_MLX_QWEN_DIRECT_CPP_LINEAR_ATTENTION_INPUTS`; keep this separate
    /// opt-in surface for A/B and non-Qwen compatibility probes.
    direct_cpp_linear_attention_inputs_enabled,
    "AX_MLX_DIRECT_CPP_LINEAR_ATTENTION_INPUTS"
);

env_flag_default_on!(
    /// `AX_MLX_QWEN_DIRECT_CPP_LINEAR_ATTENTION_INPUTS` — default Qwen
    /// linear-attention packed QKVZ/BA projection staging direct C++ route.
    ///
    /// **Default: ON for Qwen3.5/Qwen3Next only** (kill-switch via
    /// `AX_MLX_QWEN_DIRECT_CPP_LINEAR_ATTENTION_INPUTS=0`). The route skips
    /// per-op MLX FFI dispatches for packed projection, reshape, slice, and
    /// concat staging before the Qwen gated-delta block. It is family-scoped
    /// because the verified win is on Qwen linear-attention decode when paired
    /// with the post-input route.
    qwen_direct_cpp_linear_attention_inputs_enabled,
    "AX_MLX_QWEN_DIRECT_CPP_LINEAR_ATTENTION_INPUTS"
);

env_flag!(
    /// `AX_MLX_DIRECT_CPP_LINEAR_ATTENTION_POST_INPUT` — opt-in direct C++
    /// route for the Qwen linear-attention post-input block. This global flag
    /// force-enables the route for any compatible caller shape.
    ///
    /// **Default: OFF**. The Qwen3.5/Qwen3Next production default is controlled
    /// by `AX_MLX_QWEN_DIRECT_CPP_LINEAR_ATTENTION_POST_INPUT`; keep this
    /// separate opt-in surface for A/B and non-Qwen compatibility probes.
    direct_cpp_linear_attention_post_input_enabled,
    "AX_MLX_DIRECT_CPP_LINEAR_ATTENTION_POST_INPUT"
);

env_flag_default_on!(
    /// `AX_MLX_QWEN_DIRECT_CPP_LINEAR_ATTENTION_POST_INPUT` — default Qwen
    /// linear-attention post-input direct C++ route.
    ///
    /// **Default: ON for Qwen3.5/Qwen3Next only** (kill-switch via
    /// `AX_MLX_QWEN_DIRECT_CPP_LINEAR_ATTENTION_POST_INPUT=0`). The route
    /// fuses conv1d (with cached-state carry), SiLU, last-dim split into q/k/v,
    /// head-major reshape, per-head RMSNorm on q and k, and scale constants
    /// into one Rust→C++ round-trip while leaving the gated-delta Metal kernel
    /// and all non-Qwen families on their existing paths.
    qwen_direct_cpp_linear_attention_post_input_enabled,
    "AX_MLX_QWEN_DIRECT_CPP_LINEAR_ATTENTION_POST_INPUT"
);

env_flag_default_on!(
    /// `AX_MLX_QWEN_LINEAR_ATTENTION_DECODE_POST_INPUT_METAL` — route Qwen
    /// linear-attention single-token decode post-input work through one Metal
    /// kernel.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_QWEN_LINEAR_ATTENTION_DECODE_POST_INPUT_METAL=0`).
    ///
    /// This is narrower than the direct C++ post-input route: it only engages
    /// for `seq=1`, an existing cached conv state, equal Q/K/V head dims, and a
    /// power-of-two head dim. Unsupported shapes fall back to the existing
    /// C++/portable post-input paths.
    qwen_linear_attention_decode_post_input_metal_enabled,
    "AX_MLX_QWEN_LINEAR_ATTENTION_DECODE_POST_INPUT_METAL"
);

env_flag!(
    /// `AX_MLX_QWEN_LINEAR_ATTENTION_PREFILL_POST_INPUT_METAL` — route Qwen
    /// linear-attention multi-token post-input (conv + SiLU + split + QK-norm)
    /// through the existing Metal kernel (`Seq` is already a template).
    ///
    /// **Default: OFF**. AXQ remasured p2048 874.96 vs 891.02 (2026-08-13).
    /// Decode stays on the seq<=4 default-ON flag.
    qwen_linear_attention_prefill_post_input_metal_enabled,
    "AX_MLX_QWEN_LINEAR_ATTENTION_PREFILL_POST_INPUT_METAL"
);

env_flag_default_on!(
    /// `AX_MLX_QWEN_GATED_DELTA_DECODE_METAL` — route Qwen single-token
    /// GatedDelta recurrent updates through the decode-specialized Metal
    /// kernel.
    ///
    /// **Default: ON** for A/B until the Qwen decode benchmark decides whether
    /// this specialization is net-positive with the post-input Metal route.
    qwen_gated_delta_decode_metal_enabled,
    "AX_MLX_QWEN_GATED_DELTA_DECODE_METAL"
);

/// `AX_MLX_QWEN_GATED_DELTA_PREFILL_MLX` — run the Qwen GatedDelta prefill
/// recurrence through MLX's `gated_delta_update` on supported
/// 128-dimensional heads, T=128..2048. Unset, the host decides
/// ([`qwen_gated_delta_prefill_mlx_default`]); `1` turns it on anywhere and
/// `0` restores the AX recurrence. Decode, short verifier windows and the
/// dedicated Flash Next GDN are unchanged.
pub fn qwen_gated_delta_prefill_mlx_enabled() -> bool {
    qwen_gated_delta_prefill_mlx_override().unwrap_or_else(|| {
        qwen_gated_delta_prefill_mlx_default(crate::hardware::neural_accelerator_active())
    })
}

/// Explicit `AX_MLX_QWEN_GATED_DELTA_PREFILL_MLX`, if any.
pub(crate) fn qwen_gated_delta_prefill_mlx_override() -> Option<bool> {
    static CACHED: OnceLock<Option<bool>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("AX_MLX_QWEN_GATED_DELTA_PREFILL_MLX")
            .ok()
            .map(|raw| parse_bool_value(&raw))
    })
}

/// Pure default behind [`qwen_gated_delta_prefill_mlx_enabled`].
///
/// On for Neural Accelerator hosts: on the MacBook Pro M5 Max 128 GB the
/// MLX recurrence takes a 1,496-row Qwen 3.8 27B prefill from 1,534 to
/// 1,473 ms. It rounds differently from the AX recurrence. Over 46
/// natural-text prompts the next-token logits keep their top token in every
/// case and move by a median of 0.24 at most (KL 1.6e-4), where the prefill
/// schedule change alone moves them by 0.16 (KL 8.9e-5); see
/// `docs/performance/qwen38-27b-prefill-schedule-2026-11-25.md`. Other
/// hosts keep the AX recurrence until they are measured.
pub(crate) fn qwen_gated_delta_prefill_mlx_default(neural_accelerator: bool) -> bool {
    neural_accelerator
}

/// What `AX_MLX_QWEN_GATED_DELTA_PREFILL_MLX` changes against this host's
/// default: `None` when the route is the default one.
pub(crate) fn qwen_gated_delta_prefill_mlx_deviation(
    enabled: bool,
    neural_accelerator: bool,
) -> Option<bool> {
    (enabled != qwen_gated_delta_prefill_mlx_default(neural_accelerator)).then_some(enabled)
}

/// Keep short calls on AX: the M2 Ultra T=32 probe regressed with MLX.
pub(crate) fn qwen_gated_delta_prefill_mlx_seq_eligible(seq: i32) -> bool {
    (128..=2048).contains(&seq)
}

/// Shortest Flash Next prefill chunk that runs MLX's `gated_delta_update`
/// kernel instead of the sequential AX recurrence
/// (`AX_MLX_FLASH_NEXT_GDN_PREFILL_MLX_MIN_SEQ`, 32 to 128; MLX's kernel
/// starts at 32 rows). Unset, [`flash_next_gdn_prefill_mlx_default_min_seq`]
/// picks it for the host.
pub(crate) fn flash_next_gdn_prefill_mlx_min_seq() -> i32 {
    static CACHED: OnceLock<i32> = OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_positive_usize_env("AX_MLX_FLASH_NEXT_GDN_PREFILL_MLX_MIN_SEQ")
            .and_then(|value| i32::try_from(value).ok())
            .filter(|value| (32..=128).contains(value))
            .unwrap_or_else(|| {
                flash_next_gdn_prefill_mlx_default_min_seq(
                    crate::hardware::neural_accelerator_active(),
                )
            })
    })
}

/// Pure default behind [`flash_next_gdn_prefill_mlx_min_seq`].
///
/// 32 on Neural Accelerator hosts: on the MacBook Pro M5 Max 128 GB a Flash
/// Next prefill forward costs 111 ms at 32 rows and 184 ms at 127 rows with
/// MLX's kernel, against 175 ms and 450 ms with the sequential recurrence.
/// Other hosts keep 128, the floor the M2 Ultra probe set.
pub(crate) fn flash_next_gdn_prefill_mlx_default_min_seq(neural_accelerator: bool) -> i32 {
    if neural_accelerator { 32 } else { 128 }
}

/// Whether a Flash Next prefill chunk of `seq` rows runs MLX's recurrence.
pub(crate) fn flash_next_gdn_prefill_mlx_seq_eligible(seq: i32) -> bool {
    (flash_next_gdn_prefill_mlx_min_seq()..=2048).contains(&seq)
}

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_GDN_PREFILL_MLX` — dedicated Flash Next prefill
    /// through MLX 0.32.3 with existing FP32 normalization and gates.
    /// Default ON; T=128..2048 and supported 128-dimensional heads only. Set
    /// `AX_MLX_FLASH_NEXT_GDN_PREFILL_MLX=0` to restore the sequential AX
    /// recurrence. Singleton decode, short MTP verification and expert paging
    /// are unchanged.
    pub flash_next_gdn_prefill_mlx_enabled,
    "AX_MLX_FLASH_NEXT_GDN_PREFILL_MLX"
);

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT` — choose Flash Next QSA blocks for
    /// single-query steps (decode, singleton verification) on the device instead
    /// of reading the scores back to the host, so one token's layers evaluate in
    /// one graph. Default ON; set `=0` to restore the host selection. The
    /// default device order is a negated-score argsort. Its float compare
    /// flushes subnormals, so a subnormal can tie with zero. Decode does not
    /// promise host parity for a subnormal score. Multi-query
    /// chunks follow `AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT_MULTI` below.
    flash_next_qsa_device_select_enabled,
    "AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT"
);

/// Short multi-query verifier windows (at most this many rows) may select on
/// the device when `AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT_MULTI` is on. Longer
/// prefill chunks select on the device when
/// `AX_MLX_FLASH_NEXT_QSA_PREFILL_DEVICE_SELECT` is on (the default).
pub(crate) const QSA_DEVICE_SELECT_MULTI_MAX_QUERIES: i32 = 4;

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT_MULTI` — choose QSA blocks on the
    /// device for short multi-query verifier windows (the block/batched MTP
    /// verifier), removing the per-layer score read-back stall. Selection order
    /// is score descending, then the lower block id. The default negated-score
    /// argsort depends on MLX tie and NaN order. Its float compare flushes
    /// subnormals, so a subnormal can tie with zero. Decode does not promise
    /// host parity for a subnormal score. `=1` on
    /// `AX_MLX_FLASH_NEXT_QSA_DECODE_BLOCK_KEY` orders a unique block key
    /// instead, so that result does not depend on argsort stability. Default
    /// ON; set `=0` to restore host selection for multi-query chunks.
    flash_next_qsa_device_select_multi_enabled,
    "AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT_MULTI"
);

env_flag!(
    /// `AX_MLX_FLASH_NEXT_QSA_DECODE_BLOCK_KEY` — opt single-query decode and
    /// short verifier windows into a unique device block key instead of the
    /// negated-score argsort. The key is the prefill finite-score encoding
    /// (score descending, lower block id, signed zero collapsed), with a causal
    /// NaN rewritten to the -inf class and a future block keyed above every
    /// causal key. Keys in one row are unique, so the partition and argsort do
    /// not depend on sort stability. **Default: OFF**. Unset does not launch
    /// or compile this kernel on the decode path. Set `=1` to opt in. The
    /// ordered tokens match the host sort for finite scores, and the selection
    /// graph does not read the key back. A missing block-key kernel uses the
    /// argsort too. Enable it when an MLX bump breaks the tie and NaN order
    /// the default argsort relies on. That argsort compares floats and flushes
    /// subnormals; decode does not promise host parity for a subnormal score.
    /// This does not change prefill
    /// (`AX_MLX_FLASH_NEXT_QSA_PREFILL_DEVICE_SELECT`) and does not by itself
    /// move a step off the device: single-query selection still follows
    /// `AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT`, and short windows still follow
    /// `AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT_MULTI`.
    flash_next_qsa_decode_block_key_enabled,
    "AX_MLX_FLASH_NEXT_QSA_DECODE_BLOCK_KEY"
);

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_QSA_PREFILL_DEVICE_SELECT` — choose QSA blocks for a
    /// prefill chunk on the device. Scores stay on the device: a total order
    /// key (score descending, lower block id first, signed zero collapsed,
    /// subnormals ordered from their IEEE bits)
    /// is partitioned and sorted there, then the existing attend path gathers
    /// those indices. Default ON; the ordered indices and the logits match
    /// the host sort. Set `=0` to restore that host sort exactly.
    /// Single-query decode stays on `AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT`.
    /// Short verifier windows stay on
    /// `AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT_MULTI`.
    flash_next_qsa_prefill_device_select_enabled,
    "AX_MLX_FLASH_NEXT_QSA_PREFILL_DEVICE_SELECT"
);

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_QSA_DENSE_SHORT_CONTEXT` — when a Flash Next context
    /// fits the QSA token budget (2,051 tokens for the shipped geometry), every
    /// query keeps every visible token, so attend densely and causally instead of
    /// scoring blocks and gathering. Same result in exact arithmetic; the fused
    /// kernel sums keys in cache order rather than score order. Default ON; set
    /// `=0` to restore the selected path everywhere.
    flash_next_qsa_dense_short_context_enabled,
    "AX_MLX_FLASH_NEXT_QSA_DENSE_SHORT_CONTEXT"
);

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_QSA_BATCHED_ATTENTION` — attend a Flash Next prefill
    /// chunk of 16 or more queries in padded, masked sub-batches instead of one
    /// gather and attention call per query. Each query still attends to exactly
    /// its own selected tokens. The padded call reduces over the sub-batch's
    /// max length, so it is not bit-identical to the per-query exact-length
    /// SDPA. Default ON; set `=0` to restore that path (a numerics-tier token).
    flash_next_qsa_batched_attention_enabled,
    "AX_MLX_FLASH_NEXT_QSA_BATCHED_ATTENTION"
);

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_QSA_MASKED_DENSE_PREFILL` — attend a Flash Next
    /// prefill chunk whose queries select their tokens as one dense attention
    /// call over the whole K/V history, with a `[queries, tokens]` boolean
    /// mask that keeps each query's own selection, instead of copying every
    /// query's selected K/V rows into padded sub-batches
    /// (`AX_MLX_FLASH_NEXT_QSA_BATCHED_ATTENTION`) and attending one query per
    /// batch entry.
    ///
    /// Each query still attends to exactly its own selected tokens. Nothing
    /// is copied per query, and MLX runs its multi-query attention kernel,
    /// the one the dense short-context path uses. On the MacBook Pro M5 Max
    /// 128 GB one layer of a 2,048-query chunk over 4,096 tokens fell from
    /// 61 ms to 6 ms. The cost grows with the history, so the call is used
    /// for chunks of 64 or more queries up to 8,192 tokens of history and
    /// for chunks of 512 or more up to 32,768; other chunks, verifier
    /// windows and decode keep their paths.
    ///
    /// The kernel sums in cache order and in different groups, so the result
    /// differs from the padded call in rounding: the kill is a numerics-tier
    /// token. Kill switch only: the call applies on Neural Accelerator hosts
    /// (M5 and later), where it was measured end to end (see
    /// [`flash_next_qsa_masked_dense_prefill_enabled`]).
    /// **Default: ON**; `0` restores the padded sub-batches.
    flash_next_qsa_masked_dense_prefill_allowed,
    "AX_MLX_FLASH_NEXT_QSA_MASKED_DENSE_PREFILL"
);

/// Hardware and kill-switch predicate for masked dense Flash Next QSA
/// prefill attention.
pub(crate) fn flash_next_qsa_masked_dense_prefill_enabled() -> bool {
    flash_next_qsa_masked_dense_prefill_allowed() && crate::hardware::neural_accelerator_active()
}

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_QSA_INDEXED_NAX_PREFILL` — attend a long-history
    /// Flash Next QSA prefill chunk with the indexed kernel on the GPU tensor
    /// units instead of the masked dense call or the padded sub-batches.
    ///
    /// The kernel reads each query's selected K/V rows in place, so its cost
    /// follows the selection (about 2,051 rows) and not the history. On the
    /// MacBook Pro M5 Max 128 GB one layer of a 2,048-query chunk takes 5.7
    /// to 5.9 ms at any history, where the masked dense call takes 5.6 ms at
    /// 4,096 tokens, 11.0 at 8,192 and 16.7 at 12,288. It serves chunks of 64
    /// or more queries from 4,096 tokens of history up; shorter histories,
    /// verifier windows and decode keep their paths.
    ///
    /// Softmax runs over the same selected rows with float32 scores and
    /// accumulation and the output is rounded once. Against float64 attention
    /// on the same bfloat16 inputs its output is the correctly rounded value
    /// in 99.9% of elements (masked dense 23%, padded 58%), so it differs
    /// from both in rounding; `0` restores them and is a numerics-tier token.
    /// It applies on Neural Accelerator hosts only (see
    /// [`flash_next_qsa_indexed_nax_prefill_enabled`]): the kernel is laid
    /// out for the tensor units and must not run on another GPU.
    flash_next_qsa_indexed_nax_prefill_allowed,
    "AX_MLX_FLASH_NEXT_QSA_INDEXED_NAX_PREFILL"
);

/// Hardware and switch predicate for the tensor-unit indexed QSA prefill
/// kernel.
pub(crate) fn flash_next_qsa_indexed_nax_prefill_enabled() -> bool {
    flash_next_qsa_indexed_nax_prefill_allowed() && crate::hardware::neural_accelerator_active()
}

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_QSA_FUSED_GATHER` — gather one Flash Next QSA
    /// prefill sub-batch's selected K/V rows straight into the
    /// `[queries, kv_heads, selected, head_dim]` layout the masked SDPA call
    /// consumes, instead of gathering `[queries, selected, kv_heads,
    /// head_dim]` and then transposing that tile into a second full copy.
    ///
    /// The flat source is `[tokens * kv_heads, head_dim]`, so one row is a
    /// `(token, head)` pair and a per-head index tile lands the gather in
    /// SDPA order. Same elements, same order, same dtype and the same `-1`
    /// padding as the two-copy path, so the SDPA call and its output are
    /// unchanged; only the copy that produced the transposed tile is gone.
    /// Default ON; set `=0` to restore the gather-then-transpose copy.
    flash_next_qsa_fused_gather_enabled,
    "AX_MLX_FLASH_NEXT_QSA_FUSED_GATHER"
);

env_flag!(
    /// `AX_MLX_FLASH_NEXT_QSA_PAIRED_GATHER` uses the experimental paired
    /// BF16 K/V copy for single-batch selected prefill with up to 8K history
    /// tokens. It retains the existing tile sizes, mask and SDPA. Default OFF.
    flash_next_qsa_paired_gather_enabled,
    "AX_MLX_FLASH_NEXT_QSA_PAIRED_GATHER"
);

env_flag!(
    /// `AX_MLX_FLASH_NEXT_QSA_GROUPED_EVAL` bounds live Flash Next
    /// selected-attention temporaries by evaluating up to two unchanged
    /// SDPA tiles at a time in wide BF16 prefills. Default OFF.
    flash_next_qsa_grouped_eval_enabled,
    "AX_MLX_FLASH_NEXT_QSA_GROUPED_EVAL"
);

/// `AX_MLX_FLASH_NEXT_QSA_INDEXED_PREFILL` — attend Flash Next QSA prefill
/// chunks by reading each query's selected K/V rows straight out of the
/// sealed/tail history in a custom Metal kernel, instead of gathering a
/// padded `[queries, selected, kv_heads, head_dim]` tile and running masked
/// `scaled_dot_product_attention` over it.
///
/// **Default OFF**. Selection order, causal membership, scale, the GQA
/// mapping and the dtype transition are preserved, so this attends to the
/// same values as the gathered path, but the reduction order and online
/// softmax rescaling differ: it is not bit-identical to MLX's fused SDPA.
/// Decode, verifier windows, multi-batch calls and unsupported geometries
/// keep the gathered path. Set `=1` to opt in; `=0` restores today's path.
///
/// A chunk that masked dense attention covers
/// (`AX_MLX_FLASH_NEXT_QSA_MASKED_DENSE_PREFILL`, on by default on M5 and
/// later) takes that call instead, which is the faster of the two; the
/// indexed kernel then serves the chunks it does not cover.
///
/// An explicit environment value wins, including `0`, empty, and junk.
/// When the variable is unset, the process numerics preset `fast` opts in
/// and `exact` (the shipped default) stays off. The result is cached for
/// the process, so the preset must be installed before the first read.
pub(crate) fn flash_next_qsa_indexed_prefill_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        indexed_prefill_enabled_for(
            std::env::var("AX_MLX_FLASH_NEXT_QSA_INDEXED_PREFILL")
                .ok()
                .as_deref(),
            mlx_numerics_preset(),
        )
    })
}

/// Pure form of [`flash_next_qsa_indexed_prefill_enabled`].
pub(crate) fn indexed_prefill_enabled_for(
    env_raw: Option<&str>,
    preset: MlxNumericsPreset,
) -> bool {
    if let Some(raw) = env_raw {
        return parse_bool_value(raw);
    }
    preset == MlxNumericsPreset::Fast
}

env_flag!(
    /// `AX_MLX_FLASH_NEXT_QSA_TILED_SCORES` — score Flash Next QSA blocks in
    /// query tiles so a long prefill chunk is not rejected by the monolithic
    /// 256 MiB score workspace. Default OFF. Tiling runs only on proven GPU
    /// and MLX pairs for GEMM shapes that match monolithic score bits. Every
    /// other shape keeps the monolithic scores and the 256 MiB check. Set
    /// `=1` to opt in. This does not by itself change the outer prefill chunk.
    flash_next_qsa_tiled_scores_enabled,
    "AX_MLX_FLASH_NEXT_QSA_TILED_SCORES"
);

/// Outer prefill chunks a tiled-score measurement may request. 8192 is one
/// of the measured sizes, not the default chunk.
pub(crate) const FLASH_NEXT_QSA_TILED_OUTER_CHUNKS: [usize; 3] = [2048, 4096, 8192];

/// `requested` is honored only while tiled scores are on, the runtime gate
/// (GPU architecture, MLX version, and the production score contract) passes,
/// and the value is one of [`FLASH_NEXT_QSA_TILED_OUTER_CHUNKS`]. Any other
/// request keeps the existing chunk. A gate-failing runtime with the knobs
/// set behaves as if the knobs were off. A chunk the monolithic 256 MiB check
/// would reject is a measurement configuration, not a baseline comparison.
pub(crate) fn flash_next_tiled_outer_chunk_override(
    tiled_scores: bool,
    requested: Option<usize>,
) -> Option<usize> {
    flash_next_tiled_outer_chunk_override_gated(
        tiled_scores,
        requested,
        crate::qwen4_exp_qsa::flash_next_qsa_tiled_score_gate_open(),
    )
}

/// Pure form of [`flash_next_tiled_outer_chunk_override`]. `gate_open` is the
/// arch, MLX version, and production-contract check.
pub(crate) fn flash_next_tiled_outer_chunk_override_gated(
    tiled_scores: bool,
    requested: Option<usize>,
    gate_open: bool,
) -> Option<usize> {
    if !tiled_scores || !gate_open {
        return None;
    }
    requested.filter(|chunk| FLASH_NEXT_QSA_TILED_OUTER_CHUNKS.contains(chunk))
}

/// `AX_MLX_FLASH_NEXT_QSA_TILED_PREFILL_CHUNK` — when tiled scores are on,
/// run Flash Next outer prefill at 2048, 4096, or 8192 instead of the
/// long-prompt clamp. Unset, or set while tiled scores are off, keeps the
/// current chunk. 8192 is not the default.
///
/// Measure TTFT as the serving bench does: request to the first content or
/// reasoning chunk. Same-chunk A/B isolates this change. Then sweep 512,
/// 2048, 4096, and 8192. A chunk the monolithic score check rejects is not a
/// baseline. Fixtures are 8192, 32768, and 39936 tokens; 39936 is past the
/// 32k standard and is listed separately when it does not fit in 128 GiB.
/// One resident request, MTP off, prefix hits disabled, greedy 32 tokens.
/// Two warm-ups and ten interleaved runs: median, p95, peak memory, QSA
/// time, and ordered indices. Whole-model qualification of the larger
/// chunks is a later increment.
pub(crate) fn flash_next_qsa_tiled_outer_prefill_chunk() -> Option<usize> {
    static CACHED: OnceLock<Option<usize>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        flash_next_tiled_outer_chunk_override(
            flash_next_qsa_tiled_scores_enabled(),
            parse_positive_usize_env("AX_MLX_FLASH_NEXT_QSA_TILED_PREFILL_CHUNK"),
        )
    })
}

/// Round a pinned MLX vector SDPA block override to its partition alignment
/// for the prefill reservation. A zero result uses the stock bound.
pub(crate) fn mlx_sdpa_partition_reservation_override() -> u64 {
    static CACHED: OnceLock<u64> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("MLX_SDPA_BLOCKS")
            .ok()
            .and_then(|raw| raw.trim().parse::<i32>().ok())
            .and_then(|blocks| u64::try_from(blocks).ok())
            .map_or(0, |blocks| blocks.next_multiple_of(32))
    })
}

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_PREFILL_EXPERT_SORT` — gather routed experts in
    /// expert-id order for Flash Next prefill chunks of at least 64 tokens, as
    /// mlx-lm's SwitchGLU does for long prompts. Default ON; set `=0` to
    /// restore the unsorted gather. A sorted gather can take MLX's grouped
    /// RHS kernel instead of the per-row QMV, so the kill is a numerics-tier
    /// token. Decode and short verifier windows never sort.
    flash_next_prefill_expert_sort_enabled,
    "AX_MLX_FLASH_NEXT_PREFILL_EXPERT_SORT"
);

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_LONG_PROMPT_WIDE_CHUNK` — a Flash Next prompt of
    /// 2,048 tokens or more keeps the runner's prefill chunk (2,048) instead
    /// of the 512-token long-prompt clamp, while the whole prompt fits the
    /// index-score workspace at that chunk
    /// (`QsaConfig::monolithic_score_context_limit`, 32,768 tokens for the
    /// production indexer). Every forward streams each routed expert stack
    /// once, about 0.2 s whatever the row count, so four 512-row forwards
    /// pay it four times: on the MacBook Pro M5 Max 128 GB first text of a
    /// 2,233-token prompt fell from 1.60 s to 1.35 s and of a 31,223-token
    /// prompt from 36.9 s to 33.3 s. Longer
    /// prompts, expert streaming, the two-sequence prefill split and hosts
    /// without a Neural Accelerator keep the clamp. The chunk changes how
    /// rows are batched, so the kill is a numerics-tier token.
    /// **Default: ON**; `0` restores the clamp.
    flash_next_long_prompt_wide_chunk_enabled,
    "AX_MLX_FLASH_NEXT_LONG_PROMPT_WIDE_CHUNK"
);

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_MOE_PREFILL_PAD` — pad a sorted Flash Next prefill
    /// gather that holds fewer than four pairs per expert with zero rows, so
    /// MLX runs its batched expert kernel instead of one matvec per pair.
    /// Kill switch only: the padding applies on Neural Accelerator hosts,
    /// where it was measured (see
    /// [`flash_next_moe_prefill_pad_enabled`]). The batched kernel
    /// accumulates in another order, so the kill is a numerics-tier token.
    flash_next_moe_prefill_pad_allowed,
    "AX_MLX_FLASH_NEXT_MOE_PREFILL_PAD"
);

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_HC_PREFILL_KERNELS` — run the hyper-connection
    /// grouped norm, stream mix and residual write of a Flash Next prefill
    /// chunk of at least 64 rows as one Metal kernel each instead of the MLX
    /// op chain. Each kernel reproduces the chain bit for bit and is
    /// self-checked against it before first use. Kill switch only: the
    /// kernels apply on Neural Accelerator hosts, where they were measured
    /// (see [`flash_next_hc_prefill_kernels_enabled`]).
    flash_next_hc_prefill_kernels_allowed,
    "AX_MLX_FLASH_NEXT_HC_PREFILL_KERNELS"
);

/// Hardware and kill-switch predicate for the Flash Next hyper-connection
/// prefill kernels.
pub(crate) fn flash_next_hc_prefill_kernels_enabled() -> bool {
    flash_next_hc_prefill_kernels_allowed() && crate::hardware::neural_accelerator_active()
}

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_MOE_PREFILL_SUM` — fold the unsort, the routing
    /// weights and the sum over the routed experts of a sorted Flash Next
    /// prefill gather into one Metal kernel. The kernel reproduces the MLX op
    /// chain bit for bit and is self-checked against it before first use.
    /// Kill switch only: the kernel applies on Neural Accelerator hosts, where
    /// it was measured (see [`flash_next_moe_prefill_sum_enabled`]).
    flash_next_moe_prefill_sum_allowed,
    "AX_MLX_FLASH_NEXT_MOE_PREFILL_SUM"
);

/// Hardware and kill-switch predicate for the Flash Next routed-sum prefill
/// kernel.
pub(crate) fn flash_next_moe_prefill_sum_enabled() -> bool {
    flash_next_moe_prefill_sum_allowed() && crate::hardware::neural_accelerator_active()
}

env_flag_default_on!(
    /// `AX_MLX_FLASH_NEXT_MOE_GATHER_NAX_PREFILL` — run the routed expert
    /// projections of a sorted Flash Next prefill gather through AX's port of
    /// MLX's tensor-unit gather kernel with 64-row tiles, where MLX takes
    /// 32-row tiles. The port accumulates in MLX's order, reproduces it bit
    /// for bit and is self-checked against it before first use. Kill switch
    /// only: the kernel applies on Neural Accelerator hosts (see
    /// [`flash_next_moe_gather_nax_prefill_enabled`]).
    flash_next_moe_gather_nax_prefill_allowed,
    "AX_MLX_FLASH_NEXT_MOE_GATHER_NAX_PREFILL"
);

/// Hardware and kill-switch predicate for the Flash Next sorted expert
/// gather port.
pub(crate) fn flash_next_moe_gather_nax_prefill_enabled() -> bool {
    flash_next_moe_gather_nax_prefill_allowed() && crate::hardware::neural_accelerator_active()
}

/// Hardware and kill-switch predicate for the Flash Next prefill gather
/// padding.
pub(crate) fn flash_next_moe_prefill_pad_enabled() -> bool {
    flash_next_moe_prefill_pad_allowed() && crate::hardware::neural_accelerator_active()
}

env_flag!(
    /// `AX_MLX_QWEN_GATED_DELTA_PREFILL_STREAMING` — route long multi-token
    /// GatedDelta prefill (seq > 512) through a streaming Metal kernel that
    /// fuses g/beta each step without a CacheCapacity-sized TG array.
    ///
    /// **Default: OFF** (opt-in via
    /// `AX_MLX_QWEN_GATED_DELTA_PREFILL_STREAMING=1`).
    ///
    /// p128/p512 stay on the 512 TG kernel either way. Default-on streaming
    /// (one 2048 forward) was remasured on df-macbookpro-m5 AXQ p2048 at
    /// 871 vs 891 tok/s for two 1024 TG chunks (2026-08-13). Keep 1024.
    qwen_gated_delta_prefill_streaming_enabled,
    "AX_MLX_QWEN_GATED_DELTA_PREFILL_STREAMING"
);

env_flag!(
    /// `AX_MLX_QWEN_GATED_DELTA_PREFILL_TILE_512` — tile multi-token GatedDelta
    /// prefill at the 512 TG specialization when seq > 512.
    ///
    /// **Default: OFF**. Alone on two 1024 chunks: 892.80 vs 891.02.
    /// Combined with one 2048 FFN: 889.96 vs 891.02 (2026-08-13).
    qwen_gated_delta_prefill_tile_512_enabled,
    "AX_MLX_QWEN_GATED_DELTA_PREFILL_TILE_512"
);

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_SINGLE_2048` — raise the linear-attention runner
    /// chunk cap to 2048 so p2048 is one FFN pass (M=2048).
    ///
    /// **Default: OFF**. With tile-512 remasured p2048 889.96 vs 891.02
    /// (2026-08-13). Same class as 2048+tile-1024 887. Keep two 1024 FFN
    /// stacks. Streaming stays default-OFF.
    qwen_prefill_single_2048_enabled,
    "AX_MLX_QWEN_PREFILL_SINGLE_2048"
);

env_flag_default_on!(
    /// `AX_MLX_PACK_LINEAR_ATTENTION_PROJECTIONS` — load-time packing for Qwen
    /// linear-attention projections.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_PACK_LINEAR_ATTENTION_PROJECTIONS=0`).
    ///
    /// Materializes split QKV/Z/A/B projections into packed QKVZ/BA projections
    /// when the artifact layout and quantization metadata are compatible. This
    /// reduces per-layer projection dispatch count on Qwen 3.6 dense and MoE
    /// linear-attention layers while preserving a fail-closed split fallback for
    /// incompatible shapes.
    linear_attention_projection_packing_enabled,
    "AX_MLX_PACK_LINEAR_ATTENTION_PROJECTIONS"
);

env_flag_default_on!(
    /// `AX_MLX_LINEAR_ATTENTION_RMS_NORM_GATE_METAL` — route Qwen
    /// linear-attention post-RMSNorm gating through a custom MLX Metal
    /// elementwise kernel.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_LINEAR_ATTENTION_RMS_NORM_GATE_METAL=0`).
    ///
    /// Keeps RMSNorm itself on the normal MLX path, then fuses the following
    /// `silu(gate.float32) * normed.float32 -> hidden dtype` chain into one
    /// lazy MLX graph node. Unsupported shapes/dtypes fall back to the existing
    /// MLX operation chain.
    linear_attention_rms_norm_gate_metal_enabled,
    "AX_MLX_LINEAR_ATTENTION_RMS_NORM_GATE_METAL"
);

env_flag_default_on!(
    /// `AX_MLX_MOE_FUSE_SHARED_EXPERT_ADD` — fuse the shared-expert add
    /// into the Qwen3 MoE weighted-sum Metal kernel.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_MOE_FUSE_SHARED_EXPERT_ADD=0`).
    ///
    /// When the shared expert is present and the weighted-sum Metal kernel
    /// is eligible, the shared-expert output is added inside the same kernel
    /// that combines the top-k expert outputs — eliminating one `add`
    /// dispatch per MoE layer. **Decode-only (seq==1):** at prefill the
    /// weighted-sum is bandwidth-bound, where the fused kernel's extra input
    /// read costs more than the dispatch it saves, so prefill falls back to
    /// the separate `add`. Also falls back when the kernel is ineligible
    /// (dtype or shape mismatch) or the flag is off.
    moe_fuse_shared_expert_add_enabled,
    "AX_MLX_MOE_FUSE_SHARED_EXPERT_ADD"
);

env_flag_default_on!(
    /// `AX_MLX_QWEN3_MOE_NARROW_SOFTMAX` — narrow softmax for the Qwen3
    /// MoE router. The router does argpartition on raw logits to find top-k
    /// indices, then applies `softmax_precise` only to the selected top-k
    /// subset (matching the Gemma4 router pattern). This eliminates the
    /// full-width softmax over all experts (128–512), reducing per-layer
    /// router overhead on decode.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_QWEN3_MOE_NARROW_SOFTMAX=0`).
    /// Promoted from opt-in after validation confirmed token-for-token
    /// equivalence with the `precise=True` reference path. Full-width softmax
    /// plus a top-k renormalize is not bit-identical to the subset softmax,
    /// so the kill is a numerics-tier token.
    qwen3_moe_narrow_softmax_enabled,
    "AX_MLX_QWEN3_MOE_NARROW_SOFTMAX"
);

env_flag!(
    /// `AX_MLX_MOE_LAYER_COMPILE` — enable per-layer compiled MoE decode
    /// closure.
    ///
    /// **Default: OFF** (opt-in via `AX_MLX_MOE_LAYER_COMPILE=1`).
    /// Each MoE layer's decode forward path is wrapped in an `MlxClosure`
    /// compiled via `mlx_compile` with `shapeless=true`. Only engages for
    /// `seq == 1` (decode). Falls back to the uncompiled path on
    /// compilation or apply failure, permanently per layer.
    ///
    /// History. Default-on originally; reverted 2026-06-19 (`19120c10`)
    /// after long-running-process crashes. The real abort vector — a Rust
    /// panic from an in-body op-status failure unwinding across the C++
    /// trampoline, fatal under the release `panic = "abort"` profile — is
    /// now closed by construction (poison propagation,
    /// `mlx_sys::error::ClosureBodyGuard`), so opting in is safe: failures
    /// degrade to per-layer imperative fallbacks. Briefly re-promoted
    /// default-on on 2026-07-17, then reverted the same day when the
    /// review found the promotion evidence invalid: on gather-routed MoE
    /// (Qwen3-Next class) MLX cannot shapeless-compile the closure at all
    /// ("[Primitive::output_shapes] GatherQMM cannot infer output shapes"
    /// — every layer falls back permanently, one warn each), so the
    /// measured +1.6% was pair noise on a path that never engaged; on
    /// Gemma-4-26B-A4B the dual-path closure does engage and measured a
    /// neutral 1.003 (3 interleaved pairs, parity clean). No family shows
    /// a ≥1.01 win, so per ADR-003 D5 the flag stays opt-in. Upstream
    /// follow-up candidate: GatherQMM `output_shapes` support in MLX
    /// compile would make this promotable on MoE.
    moe_layer_compile_enabled,
    "AX_MLX_MOE_LAYER_COMPILE"
);

/// `AX_MLX_DENSE_FFN_COMPILE` — enable per-layer compiled dense FFN
/// decode closure.
///
/// **Default: ON** (kill-switch via `AX_MLX_DENSE_FFN_COMPILE=0`).
/// Default-on for Qwen 3.6 decode throughput. Set
/// `AX_MLX_DENSE_FFN_COMPILE=0` to disable if stream-registry issues
/// are observed. Each dense FFN layer's decode forward is wrapped in an
/// `MlxClosure` compiled via `mlx_compile` with `shapeless=true`,
/// collapsing the gate_up projection + split + SwiGLU activation + down
/// projection + optional post-norm into a single compiled graph. Only
/// engages for `seq == 1` (decode) and SwiGLU activation families
/// (GEGLU's `gelu_approx` tree is known to abort under MLX compilation).
/// Falls back to the uncompiled path on compilation failure.
pub(crate) fn dense_ffn_compile_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let value = *CACHED.get_or_init(|| env_flag_default_on("AX_MLX_DENSE_FFN_COMPILE"));
    if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::info!(
            target = "ax_engine_mlx",
            enabled = value,
            "AX_MLX_DENSE_FFN_COMPILE resolved (set =0 to disable)"
        );
    }
    value
}

env_flag_default_on!(
    /// `AX_MLX_DENSE_FFN_COMPILE_PREFILL` — compile dense packed FFN for
    /// multi-token prefill with a **per-shape** cache.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_DENSE_FFN_COMPILE_PREFILL=0`).
    ///
    /// Unlike decode (`shapeless=true`, seq always 1), prefill compiles with
    /// `shapeless=false` and keys the cache by leading element count so each
    /// prompt length gets a correct fixed-shape graph. Required because MLX
    /// shapeless compile of quantized matmul is not shape-polymorphic
    /// (see mlp unit test). Requires packed gate/up. SwiGLU uses `silu_mul`;
    /// GEGLU (Gemma) uses the Metal-backed `geglu` helper inside the closure.
    ///
    /// Short prompts skip compile when `leading_elements` is below
    /// [`DENSE_FFN_PREFILL_COMPILE_MIN_LEADING`] so compile cost is not paid
    /// on 128-token microbenches (2026-07-12 short-prompt regression under
    /// unconditional default-on). Long Gemma prompts (512+) amortize compile.
    /// Qwen packed prefill stays imperative because a paired 2w/5m check found
    /// the fixed-shape compile slower at the 512-token boundary.
    dense_ffn_compile_prefill_enabled,
    "AX_MLX_DENSE_FFN_COMPILE_PREFILL"
);

env_flag!(
    /// `AX_MLX_QWEN_COMPILED_DUAL_GATE_UP` — compile the two split affine
    /// gate/up qmms on Qwen multi-token prefill (`mx::compile`, shape-specific).
    ///
    /// **Default: OFF**. AXQ p2048 remasured 890.96 vs 891.02 for two
    /// imperative qw (2026-08-13). Gemma stays on `AX_MLX_COMPILED_DUAL_GATE_UP`
    /// (also default OFF). Dual-stream GPU overlap remains default-OFF.
    qwen_compiled_dual_gate_up_enabled,
    "AX_MLX_QWEN_COMPILED_DUAL_GATE_UP"
);

env_flag!(
    /// `AX_MLX_QWEN_SPLIT_FFN_PREFILL_COMPILE` — shape-compile the Qwen
    /// **split** FFN (gate + up + SwiGLU + down) for multi-token prefill.
    ///
    /// **Default: OFF**. AXQ remasured p2048 888.77 vs 891.02 for imperative
    /// split qw (2026-08-13). Packed Qwen prefill compile stays forbidden.
    qwen_split_ffn_prefill_compile_enabled,
    "AX_MLX_QWEN_SPLIT_FFN_PREFILL_COMPILE"
);

/// Minimum `batch * seq` before Qwen split FFN prefill compile engages.
/// 128 covers every formal 27B contract shape; shorter prompts stay
/// imperative so compile tax is not paid on decode-adjacent microbenches.
pub(crate) const QWEN_SPLIT_FFN_PREFILL_COMPILE_MIN_LEADING: i64 = 128;

/// Minimum leading element count (product of non-last dims) before dense FFN
/// prefill compile engages. `batch * seq` for standard `[B,S,H]` layouts;
/// 256 covers mid-length prompts; README 128-token rows stay uncompiled
/// so short-prompt microbenches avoid compile tax.
pub(crate) const DENSE_FFN_PREFILL_COMPILE_MIN_LEADING: i64 = 256;

/// Gemma 4 contract p128 leading count. Packed prefill compile normally
/// waits for [`DENSE_FFN_PREFILL_COMPILE_MIN_LEADING`]; this shape is the
/// measured miss (`df-macbookpro-m5` skip-f32+fused residual).
pub(crate) const GEMMA4_PACKED_FFN_COMPILE_P128_LEADING: i64 = 128;

env_flag!(
    /// `AX_MLX_GEMMA4_PACKED_FFN_COMPILE_P128` — at contract p128, take the
    /// packed gate/up path and shape-compile the dense FFN (Metal GEGLU
    /// inside the closure). Split gate/up stays on for p512/p2048.
    ///
    /// **Default: OFF**. Remasured on `df-macbookpro-m5` (2026-08-15,
    /// `gemma4-axq-v7-packffn` + repeat): 12B p128 656.50/651.95 vs fused
    /// 651.57/659.48 (1.008× / 1.001×). 26B p128 592.95/592.23 vs fused
    /// 604.22/599.45 (0.981× / 0.980×). No 1.10×; 26B dips vs fused.
    /// Keep opt-in only.
    gemma4_packed_ffn_compile_p128_enabled,
    "AX_MLX_GEMMA4_PACKED_FFN_COMPILE_P128"
);

/// Whether Gemma 4 contract p128 should compile packed dense FFN.
pub(crate) fn should_gemma4_packed_ffn_compile_p128(model_family: &str, seq: i32) -> bool {
    should_gemma4_packed_ffn_compile_p128_for(
        gemma4_packed_ffn_compile_p128_enabled(),
        model_family,
        seq,
    )
}

/// Pure helper for [`should_gemma4_packed_ffn_compile_p128`].
pub(crate) fn should_gemma4_packed_ffn_compile_p128_for(
    enabled: bool,
    model_family: &str,
    seq: i32,
) -> bool {
    enabled
        && seq == 128
        && matches!(
            model_family.to_ascii_lowercase().as_str(),
            "gemma4" | "gemma4_unified"
        )
}

env_flag_default_on!(
    /// `AX_MLX_RESIDENCY_REFRESH` — keep the wired weights GPU-resident
    /// while the server is idle.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_RESIDENCY_REFRESH=0`).
    ///
    /// macOS drops the residency of wired Metal allocations after a few
    /// seconds without GPU work, although MLX's request stands. The next
    /// request then waits for the weights to become resident again: on the
    /// MacBook Pro M5 Max 128 GB a 1,492-token Flash Next request takes
    /// 0.69 s back to back and 1.2 to 1.5 s after 3 to 40 s of idle. With
    /// the switch on, the loader sets MLX's
    /// `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS` to
    /// [`crate::weights::RESIDENCY_REFRESH_INTERVAL_MS`] before the first GPU
    /// op, and the same request takes 0.73 to 0.74 s after 3 to 60 s of
    /// idle. A value of the MLX variable already in the environment wins
    /// over this switch in both directions: `0` there leaves the refresh
    /// off, and a positive value keeps it on under
    /// `AX_MLX_RESIDENCY_REFRESH=0`. MLX refreshes every residency set of
    /// the process, so on a host short of memory this works against the
    /// system's reclaim. Arithmetic is unaffected.
    residency_refresh_enabled,
    "AX_MLX_RESIDENCY_REFRESH"
);

env_flag_default_on!(
    /// `AX_MLX_AUTO_BUFFER_CAPS` — auto-raise MLX Metal command-buffer caps
    /// for many-large-tensor (MoE-class) checkpoints.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_AUTO_BUFFER_CAPS=0`).
    ///
    /// MLX splits a Metal command buffer once accumulated input bytes exceed
    /// `MLX_MAX_MB_PER_BUFFER` (default 40–50 MB), counting each expert
    /// stack at its full size; on MoE checkpoints every layer splits and the
    /// scheduler backpressure turns `async_eval` into a barrier (zero
    /// host/GPU overlap). When the loaded checkpoint has at least
    /// [`crate::weights::BUFFER_CAP_MIN_BIG_TENSORS`] tensors above the MLX
    /// default cap and the user has not set the MLX variables themselves,
    /// the loader raises them to 1024 MB / 1000 ops before the first GPU op.
    /// Explicit `MLX_MAX_*_PER_BUFFER` values remain authoritative for every
    /// family. The raise applies only to families with positive server-path
    /// evidence (`qwen3_next`/Coder-Next: +22–25% decode, bit-identical);
    /// Gemma, unlimited-OCR, and `qwen3_5` (Qwen3.5/3.6 hybrids) retain MLX
    /// defaults — on the server path the giant command buffers cost those
    /// families prefill throughput and (for `qwen3_5` MoE) a one-way
    /// per-request prefill degradation, with no decode win materializing
    /// outside decode-trace. On M5+ with macOS 26.2+ the raise is further
    /// restricted to `qwen3_next` (the only family with a measured M5
    /// decode win); other eligible families keep MLX defaults so giant
    /// command buffers do not stall NAX. Pre-M5 hosts still raise
    /// **optimistically on first process decision** for eligible families
    /// (including dense-first loads) so multi-model servers that load
    /// Llama then MoE still get the MoE win.
    /// Evidence and exclusion A/Bs:
    /// `docs/performance/gather-qmm-async-serialization.md`.
    auto_buffer_caps_enabled,
    "AX_MLX_AUTO_BUFFER_CAPS"
);

env_flag!(
    /// `AX_MLX_MOE_ROUTER_FUSED_METAL` — enable fused MoE router Metal
    /// kernel for decode.
    ///
    /// **Default: OFF** (opt-in). When the model uses the Qwen3 narrow-softmax
    /// router path and the logits are castable to f32, the post-matmul router
    /// chain (argpartition + take_along_axis + softmax + renormalize) is
    /// collapsed into a single Metal kernel dispatch. Decode-only (seq==1).
    /// Falls back to the MLX op path when ineligible.
    ///
    /// **Not promoted (2026-07-16 A/B, Qwen3-Coder-Next-4bit,
    /// `scripts/ab_moe_router_fused.py`, 5×256-step interleaved reps):**
    /// route reach was 100% (attempts=hits=12768/run, zero fallbacks) but
    /// decode was 0.9949x baseline (median 69.86 vs 70.22 tok/s) and greedy
    /// parity is broken: the kernel returns f32 softmax weights while the
    /// fallback's subset-softmax stays bf16, perturbing every MoE layer
    /// output; top-k boundary selections flip from the first decode
    /// forward's layer 1 and the token stream diverges deterministically.
    /// Per the fused-downproj precedent, "more accurate but different" is
    /// not shippable. Raw artifacts:
    /// `benchmarks/results/inference/mlx-inference/2026-07-16-qwen3-coder-next-router-fused-ab/`.
    moe_router_fused_metal_enabled,
    "AX_MLX_MOE_ROUTER_FUSED_METAL"
);

env_flag!(
    /// `AX_MLX_LINEAR_ATTENTION_WHOLE_LAYER_METAL` — enable whole-layer
    /// Metal kernel for linear-attention decode.
    ///
    /// **Default: OFF** (opt-in). When eligible (seq==1 decode), runs the
    /// compositional whole-layer linear-attention Metal path (gated-delta +
    /// Metal gate helpers + projections). Decode-only. Falls back when
    /// ineligible. Single-dispatch mega-kernel remains residual. `=1` swaps
    /// in that kernel, so it is a numerics-tier token.
    linear_attention_whole_layer_metal_enabled,
    "AX_MLX_LINEAR_ATTENTION_WHOLE_LAYER_METAL"
);

env_flag!(
    /// `AX_MLX_MOE_DEEP_EXPERT_BLOCK_METAL` — enable deep expert-block
    /// fusion Metal path for MoE decode.
    ///
    /// **Default: OFF** (opt-in). Compositional path: gather_qmm gate_up →
    /// Metal fused activation/unsort → gather_qmm down → Metal weighted-sum.
    /// Decode-only batch=1. Falls back when ineligible. Single-dispatch
    /// 4-bit mega-kernel remains residual. `=1` swaps in that kernel, so
    /// it is a numerics-tier token.
    moe_deep_expert_block_metal_enabled,
    "AX_MLX_MOE_DEEP_EXPERT_BLOCK_METAL"
);

env_flag!(
    /// `AX_MLX_MOE_FUSED_EXPERT_BLOCK` — enable fused MoE expert block
    /// Metal kernel for decode.
    ///
    /// **Default: OFF** (opt-in). When the model is eligible (seq==1,
    /// compatible dtype, unsorted gather), the activation + squeeze +
    /// unsort chain is routed through a fused Metal kernel, reducing
    /// dispatch count per MoE layer. Falls back to the standard dispatch
    /// sequence when ineligible.
    ///
    /// Precision (2026-09-17): SwiGLU rows gather gate/up in one dispatch
    /// and then apply the stock `silu_mul`, so BF16/FP16 results are
    /// bit-exact against the split path; GeGLU rows keep the rounded
    /// in-kernel chain. The flag stays OFF pending a throughput A/B.
    moe_fused_expert_block_enabled,
    "AX_MLX_MOE_FUSED_EXPERT_BLOCK"
);

env_flag!(
    /// `AX_MLX_MOE_EXPERT_PARALLEL` — enable expert-parallel Metal dispatch
    /// for MoE prefill.
    ///
    /// **Default: OFF** (opt-in). When enabled and the prefill sequence
    /// length is > 1, expert tokens are binned per-expert and the load-
    /// balance is checked. Falls back to sequential `gather_qmm` when
    /// the token distribution is highly skewed (max_bin > 2x mean_bin)
    /// or the parallel kernel is not yet available.
    moe_expert_parallel_enabled,
    "AX_MLX_MOE_EXPERT_PARALLEL"
);

env_flag_default_on!(
    /// `AX_MLX_MOE_SWIGLU_PACKED_METAL` — route the MoE expert SwiGLU
    /// activation through the same packed Metal kernel used by the dense
    /// FFN path.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_MOE_SWIGLU_PACKED_METAL=0`).
    ///
    /// When the MoE expert gate_up projection is packed (the common Qwen3
    /// path), the gather_qmm output is passed directly to the packed
    /// `ax_qwen_packed_swiglu_v1` kernel, which fuses the last-dim split,
    /// SiLU, and multiply into one dispatch instead of slice + slice +
    /// silu_mul. **Decode-only (seq==1):** at prefill the tensor is large
    /// and bandwidth-bound, where the separate slice+silu_mul ops are
    /// faster than the single packed dispatch, so prefill uses the split
    /// path. Also falls back when the kernel is ineligible or the flag is
    /// off. The packed kernel and the split path are different arithmetic
    /// routes, and there is no bit-exact proof, so `=0` is a numerics-tier
    /// token.
    moe_swiglu_packed_metal_enabled,
    "AX_MLX_MOE_SWIGLU_PACKED_METAL"
);

env_flag_default_on!(
    /// `AX_MLX_MOE_GEGLU_PACKED_METAL` — route the MoE expert GEGLU
    /// activation (Gemma4 MoE) through the packed Metal kernel used by the
    /// dense FFN path.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_MOE_GEGLU_PACKED_METAL=0`).
    ///
    /// When the MoE expert gate_up projection is packed (Gemma4 MoE), the
    /// gather_qmm output is passed directly to `packed_geglu_metal_impl`,
    /// which fuses the last-dim split, GELU-approx, and multiply into one
    /// dispatch instead of slice + slice + gelu_approx_mul. Saves 2 MLX
    /// graph nodes per MoE layer per decode step (~48 nodes on Gemma4 27B
    /// with 24 MoE layers). Engages for decode and for **moderate prefill**
    /// (`seq <= MOE_PACKED_GEGLU_PREFILL_MAX_SEQ`); very long prefill keeps
    /// the split path where separate ops are bandwidth-friendlier. The
    /// packed kernel matches the split path bit-for-bit
    /// (`packed_geglu_metal_matches_direct_geglu_for_bf16_packed_gate_up`),
    /// so `=0` adds no numerics-tier token.
    moe_geglu_packed_metal_enabled,
    "AX_MLX_MOE_GEGLU_PACKED_METAL"
);

/// Prefill seq ceiling for MoE packed GeGLU Metal. Above this, fall back to
/// split activation (large gather tensors become bandwidth-bound).
pub(crate) const MOE_PACKED_GEGLU_PREFILL_MAX_SEQ: usize = 512;

env_flag_default_on!(
    /// `AX_MLX_F32_PACK_BF16_NORMALIZE` — cast stray F32 floating tensors
    /// (norms, quantization scales/biases, embeddings) to BF16 at load for
    /// quantized qwen3_5-class packs. Holo3 35B 6bit ships them F32,
    /// promoting the whole activation stream to f32: M5 Max measurements
    /// were ~25% slower at p2048 prefill and ~5% slower at decode vs the
    /// BF16 sibling (Ornith 6bit, same 35B-A3B graph). Not a requant —
    /// quantized integer payloads are untouched, and dense F32 checkpoints
    /// remain F32.
    ///
    /// **Default: ON** (kill switch `=0`).
    f32_pack_bf16_normalize_enabled,
    "AX_MLX_F32_PACK_BF16_NORMALIZE"
);

/// Prefill seq ceiling for MoE packed SwiGLU Metal (Qwen3 MoE experts).
///
/// The packed kernel is decode-only ("prefill is bandwidth-bound; split
/// slice+silu_mul is faster"). M5 A/B on Ornith 35B 6bit (2026-08-18,
/// two rounds, reps 5): band=512 measured +1.2%/-1.7% at p128 and
/// +0.6%/+0.3% at p512 — a wash within session noise, so the shipped
/// decode-only behavior stays. `AX_MLX_MOE_SWIGLU_PREFILL_MAX_SEQ=N`
/// remains for future-host A/Bs; default 0.
pub(crate) fn moe_packed_swiglu_prefill_max_seq() -> usize {
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED
        .get_or_init(|| parse_positive_usize_env("AX_MLX_MOE_SWIGLU_PREFILL_MAX_SEQ").unwrap_or(0))
}

/// Seq ceiling for the fused MoE shared-expert weighted-sum kernel.
///
/// Shipped threshold is 64 ("beyond this the weighted-sum is
/// bandwidth-bound and the fused kernel's extra input read costs more").
/// `AX_MLX_MOE_SHARED_FUSION_SEQ_THRESHOLD=N` overrides for A/B on the
/// 35B-A3B class contract shapes.
fn moe_shared_fusion_seq_override() -> Option<usize> {
    static CACHED: OnceLock<Option<usize>> = OnceLock::new();
    *CACHED.get_or_init(|| parse_positive_usize_env("AX_MLX_MOE_SHARED_FUSION_SEQ_THRESHOLD"))
}

pub(crate) fn moe_shared_fusion_seq_threshold(default_threshold: usize) -> usize {
    moe_shared_fusion_seq_override().unwrap_or(default_threshold)
}

/// Tuning override for the MLA prefill chunk size. Smaller chunks let
/// cold and warm-extend prefill paths produce the same SDPA Q/K shape
/// sequence over the same absolute positions, avoiding the reproduced
/// GLM-4.7-Flash warm_extend fp-drift diagnosed by
/// `verify_prefix_reuse_equivalence.py --mode warm_extend`. The canonical
/// default-path harness passes 5/5 with a real prefix-cache hit after this
/// change. `MlxRunner::from_artifacts` defaults to 16 for MLA models when
/// this env is unset. Set
/// `AX_MLX_MLA_PREFILL_CHUNK=N` to override (larger N trades correctness
/// margin for prefill throughput). Returns `None` when unset/invalid;
/// callers supply their own MLA default.
pub(crate) fn mla_prefill_chunk_override() -> Option<usize> {
    static CACHED: OnceLock<Option<usize>> = OnceLock::new();
    *CACHED.get_or_init(|| parse_positive_usize_env("AX_MLX_MLA_PREFILL_CHUNK"))
}

/// Default `prefill_chunk` value applied when a model has MLA layers
/// and `AX_MLX_MLA_PREFILL_CHUNK` is unset. Sized to the prefix-cache
/// block_size so the chunked_prefill loop produces the same SDPA shape
/// sequence whether the prompt was processed cold or restored from a
/// snapshot and extended.
pub(crate) const MLA_DEFAULT_PREFILL_CHUNK: usize = 16;

/// Resolve the effective prefill chunk before any caller performs prefill
/// work. MLA models use the MLA-specific default/override; other models keep
/// the caller-selected value. The result is always at least one token so the
/// chunked-prefill loop cannot receive a zero-sized chunk.
pub(crate) fn resolve_prefill_chunk(
    has_mla_attention: bool,
    requested_prefill_chunk: usize,
    mla_override: Option<usize>,
) -> usize {
    let resolved = if has_mla_attention {
        mla_override.unwrap_or(MLA_DEFAULT_PREFILL_CHUNK)
    } else {
        requested_prefill_chunk
    };
    resolved.max(1)
}

/// Optional large cold-prefill chunk for MLA (`AX_MLX_MLA_COLD_PREFILL_CHUNK`).
///
/// Default is unset: MLA cold prefill matches the warm-extend chunk (R2) so
/// snapshot producers and cold full-prefix runs share one SDPA shape trail.
/// Setting this opt-in restores the historical dual-path cold throughput
/// experiment and can re-open warm_extend token drift — use only with the
/// equivalence harness.
pub(crate) fn mla_cold_prefill_chunk_override() -> Option<usize> {
    static CACHED: OnceLock<Option<usize>> = OnceLock::new();
    *CACHED.get_or_init(|| parse_positive_usize_env("AX_MLX_MLA_COLD_PREFILL_CHUNK"))
}

/// Resolve MLA cold-prefill chunk size.
///
/// - Default (R2): same as warm-extend `warm_prefill_chunk` so store + cold
///   baselines stay token-exact under warm_extend.
/// - Opt-in large cold: `AX_MLX_MLA_COLD_PREFILL_CHUNK=N` (throughput only).
pub(crate) fn resolve_mla_cold_prefill_chunk(
    warm_prefill_chunk: usize,
    cold_override: Option<usize>,
) -> usize {
    cold_override.unwrap_or(warm_prefill_chunk).max(1)
}

/// Whether a prefill is cold (empty cache) or warm-extend (non-empty cache).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum PrefillChunkMode {
    /// `seq_len == 0` — produce into an empty cache (store producer / cold baseline).
    Cold = 0,
    /// `seq_len > 0` — extend after restore or partial prefill.
    WarmExtend = 1,
}

/// Select the prefill chunk for a request from cache occupancy.
///
/// Entry-point contract (design Track A / PR2 matrix): every path that runs
/// chunked prefill must use this rule so cold and warm trails cannot silently
/// swap fields. Returns `(chunk_tokens, mode)`.
pub(crate) fn select_prefill_chunk_for_request(
    seq_len: usize,
    cold_prefill_chunk: usize,
    warm_prefill_chunk: usize,
) -> (usize, PrefillChunkMode) {
    if seq_len == 0 {
        (cold_prefill_chunk.max(1), PrefillChunkMode::Cold)
    } else {
        (warm_prefill_chunk.max(1), PrefillChunkMode::WarmExtend)
    }
}

/// Long-prompt Metal-friendly prefill chunk (M5 Max Gemma-12B 4-bit pure
/// sweep 2026-07-24: 512 tok/s-best; 1536/2048 slower).
pub(crate) const LONG_PROMPT_PREFILL_CHUNK: usize = 512;
/// Remaining-prompt threshold that engages [`long_prompt_prefill_chunk`].
pub(crate) const LONG_PROMPT_PREFILL_THRESHOLD: usize = 2048;

/// Cap applied to long remaining prompts. Default
/// [`LONG_PROMPT_PREFILL_CHUNK`]; override with
/// `AX_MLX_LONG_PROMPT_PREFILL_CHUNK=N` for pure / S1 thr A/B of intermediate
/// sizes (e.g. 768) that the original 512-vs-1536/2048 sweep did not cover.
pub(crate) fn long_prompt_prefill_chunk() -> usize {
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_positive_usize_env("AX_MLX_LONG_PROMPT_PREFILL_CHUNK")
            .unwrap_or(LONG_PROMPT_PREFILL_CHUNK)
            .max(1)
    })
}

/// Whether the Gemma-12B 512-token long-prompt clamp applies to this family.
///
/// The clamp is Gemma-12B M5 evidence (2026-07-24). Applying it to
/// `qwen3_5` (Qwen 3.5/3.6 linear 27B) splits a 2048-token prefill into
/// four evals and is the p2048 cell that misses mlx_lm. Decode on this
/// family is not SWA-ring-bound, so the Gemma decode penalty does not
/// apply. `muse_glimmer` is exempt for the same shape reason: its sliding
/// window is 2048, so a 512-token clamp buys no SWA trimming below the
/// window and only splits a 2048-token prefill into four evals. `hy_v3`
/// (128-expert MoE) is exempt because the clamp starves its routed experts:
/// M5 Max 128 GB, Hy-MT2-30B-A3B MXFP4 stage profile (2026-10-12), 2,066-token
/// prompt, routed-expert time 0.442 s at chunk 512 vs 0.257 s at 2048 (mlx_lm,
/// 2048-step: 0.245 s) and cold prefill 0.62 s vs 0.46 s (mlx_lm 0.40 s);
/// the same per-chunk MoE dispatch cost that motivates
/// `AX_MLX_QWEN_MOE_PREFILL_SINGLE_2048`. Other families keep the historical
/// clamp.
pub(crate) fn long_prompt_prefill_clamp_applies(model_family: &str) -> bool {
    !(model_family.eq_ignore_ascii_case("qwen3_5")
        || model_family.eq_ignore_ascii_case("muse_glimmer")
        || model_family.eq_ignore_ascii_case("qwen3_vl_moe")
        || model_family.eq_ignore_ascii_case("qwen3_vl")
        || model_family.eq_ignore_ascii_case("hy_v3"))
}

env_flag_default_on!(
    /// `AX_MLX_QWEN_MOE_PREFILL_SINGLE_2048` — MoE hybrid linear-attention
    /// models (Qwen 3.6 35B-A3B class) prefill in one 2048-token chunk
    /// instead of two 1024 chunks. Per-chunk MoE argsort/gather/dispatch
    /// overhead scales with chunk count; `df-macbookpro-m5` A/B
    /// (2026-08-17, 35B AXQ 6bit, p2048, reps 5): **+11.9%** prefill
    /// (2813.59 → 3149.26 tok/s), decode flat. Dense hybrids (27B) keep the
    /// 1024 TG tile (single-2048 measured wash there, 2026-08-13).
    ///
    /// **Default: ON** (kill switch `=0`).
    qwen_moe_prefill_single_2048_enabled,
    "AX_MLX_QWEN_MOE_PREFILL_SINGLE_2048"
);

env_flag!(
    /// `AX_MLX_SKIP_COLD_PREFILL_CACHE_CLEAR` — keep MLX's buffer freelist
    /// across requests instead of dropping it before every cold prefill.
    /// The historical clear protects decode `eval_kv_refs` wall from a
    /// previous request's residency, but it also forces every buffer in the
    /// prefill graph to be re-allocated inside the measured window — a cost
    /// mlxcel never pays (its process-wide pool stays warm; it clears
    /// *after* the prefill timer). p128 short-prefill lever for
    /// PRD-M5-FLEET-AX-VS-MLXCEL.
    ///
    /// **Default: OFF** (clear preserved). M5 A/B 2026-08-17
    /// (`df-macbookpro-m5`, 27B AXQ 6bit, p128/p512, reps 5): **wash** —
    /// p128 378.55 (off) vs 378.10 (on), p512 703.77 vs 703.34. The clear
    /// is not the short-prefill gap; do not reopen without new evidence.
    skip_cold_prefill_cache_clear_enabled,
    "AX_MLX_SKIP_COLD_PREFILL_CACHE_CLEAR"
);

/// Drop MLX's graph/buffer cache before a cold prefill so the previous
/// request's decode residency does not inflate `eval_kv_refs` wall.
pub(crate) fn should_clear_mlx_cache_before_cold_prefill(seq_len: usize) -> bool {
    should_clear_mlx_cache_before_cold_prefill_for(skip_cold_prefill_cache_clear_enabled(), seq_len)
}

/// Pure helper for [`should_clear_mlx_cache_before_cold_prefill`].
pub(crate) fn should_clear_mlx_cache_before_cold_prefill_for(
    skip_enabled: bool,
    seq_len: usize,
) -> bool {
    seq_len == 0 && !skip_enabled
}

/// Contract shapes (p128/p512/p2048) should use one prefill forward.
///
/// The n−1 cache-only split is the mlx_lm-shaped high-water path, but
/// mlxcel-bench-decode does a single 128/512/2048 forward. On
/// `df-macbookpro-m5` Wave-1 that split left Gemma 4 E2B p128 at 0.35×
/// mlxcel. Skip it for Certified non-DeepSeek families up to 2048.
/// `muse_glimmer` (dense standard route, SWA window 2048 ≥ every contract
/// shape) joins the list for the Wave-2 AXQ lane: its split cost is the
/// same two-forward shape, and its sliding window never trims below 2048.
pub(crate) fn skip_cache_only_split_for_family(model_family: &str, total_tokens: usize) -> bool {
    if !(1..=2048).contains(&total_tokens) {
        return false;
    }
    matches!(
        model_family.to_ascii_lowercase().as_str(),
        "qwen3_5"
            | "qwen3_next"
            | "qwen3"
            | "gemma4"
            | "glm4_moe_lite"
            | "gpt_oss"
            | "muse_glimmer"
            | "qwen3_vl"
            | "qwen3_vl_moe"
    )
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_INTERMEDIATE_ASYNC_EVAL` — after each non-final
    /// Qwen 3.5/3.6 prefill chunk, `async_eval` KV so GPU runs chunk N while
    /// the host builds chunk N+1.
    ///
    /// Qwen 3.6 27B p2048 remasured 890.5 vs 891.0 for the lazy two-chunk
    /// graph (2026-08-13). **Default: OFF**.
    qwen_prefill_intermediate_async_eval_enabled,
    "AX_MLX_QWEN_PREFILL_INTERMEDIATE_ASYNC_EVAL"
);

/// Whether a non-final Qwen prefill chunk should async-submit KV.
pub(crate) fn should_async_eval_intermediate_qwen_prefill(
    model_family: &str,
    is_final_chunk: bool,
) -> bool {
    should_async_eval_intermediate_qwen_prefill_for(
        qwen_prefill_intermediate_async_eval_enabled(),
        model_family,
        is_final_chunk,
    )
}

/// Pure helper for [`should_async_eval_intermediate_qwen_prefill`].
pub(crate) fn should_async_eval_intermediate_qwen_prefill_for(
    enabled: bool,
    model_family: &str,
    is_final_chunk: bool,
) -> bool {
    enabled && !is_final_chunk && model_family.eq_ignore_ascii_case("qwen3_5")
}

env_flag!(
    /// `AX_MLX_QWEN_PREFILL_LAZY_INTERMEDIATE` — skip the blocking
    /// `eval_with_kv_refs` after a non-final Qwen 3.5/3.6 `--ax-direct`
    /// chunk on contract totals `1..=2048`.
    ///
    /// **Default: OFF**. Four-lane remasure (binary `b50c209f…`, 2026-08-13):
    /// AXQ p2048 889.887/862.825=1.031365 (0.9987× q2only 891). Community
    /// p2048 910.410/858.000=1.061085 (3d still FAIL). Same class as
    /// intermediate async_eval 890.5. Cache-only prefix still last-chunk-evals.
    qwen_prefill_lazy_intermediate_enabled,
    "AX_MLX_QWEN_PREFILL_LAZY_INTERMEDIATE"
);

/// Whether a non-final Qwen `--ax-direct` chunk should stay lazy.
pub(crate) fn should_keep_lazy_intermediate_qwen_prefill(
    model_family: &str,
    is_final_chunk: bool,
    total_tokens: usize,
) -> bool {
    should_keep_lazy_intermediate_qwen_prefill_for(
        qwen_prefill_lazy_intermediate_enabled(),
        model_family,
        is_final_chunk,
        total_tokens,
    )
}

/// Pure helper for [`should_keep_lazy_intermediate_qwen_prefill`].
pub(crate) fn should_keep_lazy_intermediate_qwen_prefill_for(
    enabled: bool,
    model_family: &str,
    is_final_chunk: bool,
    total_tokens: usize,
) -> bool {
    enabled
        && !is_final_chunk
        && model_family.eq_ignore_ascii_case("qwen3_5")
        && skip_cache_only_split_for_family(model_family, total_tokens)
}

/// Scale a base prefill chunk for the remaining prompt length.
///
/// Long remaining prompts clamp to [`long_prompt_prefill_chunk`] so formal S1
/// thr keeps the pure envelope when the session base is larger (e.g. 1536).
/// Short prompts keep `base_chunk` (S0 34-token prompts are a single chunk
/// either way, so TTFT is dominated by warmup/host, not chunk size). The clamp
/// is skipped for families where [`long_prompt_prefill_clamp_applies`] is false.
pub(crate) fn scale_prefill_chunk_for_remaining_in_family(
    base_chunk: usize,
    remaining_tokens: usize,
    model_family: &str,
) -> usize {
    // Measurement mode only. The default chunk is unchanged unless
    // `AX_MLX_FLASH_NEXT_QSA_TILED_PREFILL_CHUNK` names 2048, 4096, or 8192
    // while tiled scores are on. Whole-model qualification of those chunks
    // is a later increment. Do not treat a chunk the monolithic score check
    // would reject as a successful baseline comparison.
    if model_family.eq_ignore_ascii_case("qwen4_exp")
        && let Some(chunk) = flash_next_qsa_tiled_outer_prefill_chunk()
    {
        return chunk;
    }
    let base = base_chunk.max(1);
    if remaining_tokens >= LONG_PROMPT_PREFILL_THRESHOLD
        && long_prompt_prefill_clamp_applies(model_family)
    {
        base.clamp(1, long_prompt_prefill_chunk())
    } else {
        base
    }
}

/// Token count for constructor JIT warm-up. Non-MLA models keep the historical
/// small warm-up prompt. MLA models warm at least one full effective chunk so
/// the compiled prefill graph matches the default chunk-aligned runtime path.
pub(crate) fn prefill_warmup_token_count(
    has_mla_attention: bool,
    effective_prefill_chunk: usize,
) -> usize {
    if has_mla_attention {
        effective_prefill_chunk.max(1)
    } else {
        8
    }
}

/// Prefill lengths to JIT at runner construction.
///
/// Always includes the historical lightweight warm-up plus short interactive
/// prompt shapes (32/34/64). The flip S0 contract uses 34 prompt tokens; those
/// graphs are shape-sensitive on hybrid Qwen3.5 (linear + full attention).
pub(crate) fn prefill_warmup_token_lengths(
    has_mla_attention: bool,
    effective_prefill_chunk: usize,
) -> Vec<usize> {
    let base = prefill_warmup_token_count(has_mla_attention, effective_prefill_chunk).max(1);
    let mut lengths = vec![base, 32, 34, 64];
    lengths.sort_unstable();
    lengths.dedup();
    lengths
}

/// Disk prefix-cache directory. When `AX_MLX_PREFIX_CACHE_DIR=<path>`
/// is set (and `AX_MLX_PREFIX_CACHE_DISK_DISABLED` is not engaged),
/// `MlxRunner` opens an L2 file-backed prefix cache rooted at that
/// directory and writes snapshots there alongside the in-memory L1
/// store. Unset by default — the disk cache is **opt-in**.
/// Cached at first read per the module-level OnceLock contract.
pub(crate) fn prefix_cache_dir() -> Option<std::path::PathBuf> {
    use std::path::PathBuf;
    static CACHED: OnceLock<Option<PathBuf>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            let raw = std::env::var("AX_MLX_PREFIX_CACHE_DIR").ok()?;
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(PathBuf::from(trimmed))
            }
        })
        .clone()
}

env_flag!(
    /// **Defensive kill switch.** Engaged by
    /// `AX_MLX_PREFIX_CACHE_DISK_DISABLED`, this forces the L2 disk
    /// prefix cache off even when `AX_MLX_PREFIX_CACHE_DIR` is set.
    /// Used by operators who want to disable the disk path without
    /// editing the cache-directory environment variable (e.g. to
    /// isolate a regression to the L1-only path during diagnosis).
    prefix_cache_disk_disabled,
    "AX_MLX_PREFIX_CACHE_DISK_DISABLED"
);

env_flag!(
    /// **Defensive kill switch.** Engaged by `AX_DISABLE_MLA_PREFIX_RESTORE`,
    /// this re-engages the historical `mla_extend_unsafe` safety gate in
    /// `restore_reused_prefix_state` that refused to restore an MLA snapshot
    /// for Prefill-mode requests. The gate was originally added because
    /// post-restore `chunked_prefill` over a suffix drifted fp-wise from a
    /// cold full-prefill on GLM-4.7-Flash. Evidence points to
    /// shape-dependent SDPA kernel selection in MLX, where cold and warm
    /// paths dispatched different chunk shapes. Aligning the MLA prefill
    /// chunk size to the prefix-cache block size (default 16; see
    /// `MLA_DEFAULT_PREFILL_CHUNK`) **and** matching cold production to that
    /// same chunk (R2; see `resolve_mla_cold_prefill_chunk`) is required for
    /// warm_extend token-exact parity when a real snapshot hit occurs.
    /// This flag exists as a fail-closed escape hatch if a future workload
    /// exposes a residual drift vector those chunk-alignment rules miss.
    /// Engaging it is a numerics-tier token (`mla_prefix_restore=0`): the
    /// warm restore this gate refuses can drift from a cold prefill.
    mla_prefix_restore_disabled,
    "AX_DISABLE_MLA_PREFIX_RESTORE"
);

// ── DiffusionGemma denoise-loop overrides ──────────────────────────────────
//
// These accessors let benchmark campaigns sweep convergence thresholds and
// toggle the compiled denoise closure without recompiling. All are read once
// per process and cached via OnceLock.

#[cfg(test)]
env_flag!(
    /// `AX_MLX_GEMMA4_ASSISTANT_COMPILE` — reserved for pure-graph assistant
    /// MTP compile (Phase B).
    ///
    /// **Default: OFF** (opt-in via `AX_MLX_GEMMA4_ASSISTANT_COMPILE=1`).
    ///
    /// History: a Phase-4 scaffold wrapped the imperative assistant forward
    /// in an uncompiled `MlxClosure` that re-synced scalars every depth and
    /// could only add overhead. That wrapper is removed; when this flag is
    /// set the runner still runs the real forward path until a pure
    /// `mlx_compile` design (target KV + dynamic RoPE as array inputs) lands
    /// with same-artifact A/B evidence for default-on promotion.
    gemma4_assistant_compile_enabled,
    "AX_MLX_GEMMA4_ASSISTANT_COMPILE"
);

env_flag!(
    /// `AX_MLX_GEMMA4_ASSISTANT_LAZY_MULTI_DEPTH` — fuse multi-depth Gemma
    /// assistant drafting into a single materialize.
    ///
    /// **Default: OFF** (opt-in via `AX_MLX_GEMMA4_ASSISTANT_LAZY_MULTI_DEPTH=1`).
    ///
    /// Builds the full depth chain lazily (argmax token of depth `d` feeds
    /// embedding of depth `d+1` without a host sync) and materialises all
    /// draft tokens + GPU-exact confidences in one `eval`. Host-side
    /// confidence gates still apply after materialisation and stop the
    /// accepted prefix at the first miss — same correctness contract as the
    /// per-depth sync loop. Depth-1 drafts are unchanged.
    ///
    /// Same-artifact A/B on gemma-4-12b-it-4bit-ffn4-assistant-mtp (depth 2,
    /// n-gram stacking off, flappy + long_code, gen=256) was accept-neutral
    /// but not a clear decode win: deep drafts rarely clear the 0.999 deep
    /// gate on 12B, so the always-fused chain pays for depth-1 forwards that
    /// the gated early-stop path already ran when the first gate passes.
    /// Keep opt-in for workloads where deep drafts fire often (e.g. looser
    /// deep gate probes).
    gemma4_assistant_lazy_multi_depth_enabled,
    "AX_MLX_GEMMA4_ASSISTANT_LAZY_MULTI_DEPTH"
);

env_flag_default_on!(
    /// `AX_MLX_GEMMA4_ASSISTANT_DEEP_NEEDS_FIRST_CONF` — only spend a second
    /// (deep) assistant forward when the first draft token's confidence
    /// already clears the deep gate.
    ///
    /// **Default: ON** (kill-switch via
    /// `AX_MLX_GEMMA4_ASSISTANT_DEEP_NEEDS_FIRST_CONF=0`).
    ///
    /// Mirrors vLLM Gemma 4 MTP practice of starting with a small
    /// `num_speculative_tokens` and dynamic speculation depth: if the
    /// assistant is not already extremely confident on position 0 (the same
    /// bar required to keep a deep draft), a frozen-KV recurrent step is
    /// unlikely to clear the deep gate, so the extra forward is pure waste.
    /// Accept rate is unchanged when deep drafts were never kept; when they
    /// fire, conf0 is typically already above the deep bar.
    gemma4_assistant_deep_needs_first_conf_enabled,
    "AX_MLX_GEMMA4_ASSISTANT_DEEP_NEEDS_FIRST_CONF"
);

env_flag!(
    /// `AX_DIFFUSION_NO_EMBEDDING_CACHE` — opt-out of per-layer embedding
    /// input caching on the imperative denoise fallback. Default: cache is
    /// **ON** for non-full-pipeline paths (fingerprint skip of ~46 embed
    /// dispatches when tokens are unchanged). Full-pipeline compile does
    /// not use this cache (`mlx_compile` purity).
    diffusion_no_embedding_cache,
    "AX_DIFFUSION_NO_EMBEDDING_CACHE"
);

env_flag!(
    /// `AX_DIFFUSION_NO_KV_CONCAT_BUFFER` — opt-out of pre-allocated KV
    /// concatenation buffers on the imperative denoise fallback. Default:
    /// buffer path is **ON** for non-full-pipeline paths (`slice_update` +
    /// `contiguous`/`eval`, bit-matched to re-concatenate). Full-pipeline
    /// compile does not use these buffers (`mlx_compile` purity).
    diffusion_no_kv_concat_buffer,
    "AX_DIFFUSION_NO_KV_CONCAT_BUFFER"
);

// Legacy opt-in names kept so older bench scripts still force-enable (no-ops
// when the new defaults already enable the path). Prefer the `NO_*` kill
// switches for new work.

env_flag!(
    /// `AX_DIFFUSION_NO_FULL_PIPELINE` — opt-out of the full-pipeline compiled
    /// closure that fuses forward + softmax + entropy + sampling + acceptance
    /// into a single MLX graph (~280 dispatches → 1). Supersedes the
    /// forward-only compiled closure. **Default ON** for best performance.
    diffusion_no_full_pipeline,
    "AX_DIFFUSION_NO_FULL_PIPELINE"
);

env_flag!(
    /// `AX_DIFFUSION_NO_COMPILED_FORWARD` — opt-out of the compiled
    /// forward closure that is enabled by default when self-conditioning
    /// is off. When set to `1`, the imperative forward path is used.
    diffusion_no_compiled_forward,
    "AX_DIFFUSION_NO_COMPILED_FORWARD"
);

env_flag_default_on!(
    /// `AX_MTP_COMPILED_HEAD` — compile the multi-depth MTP draft chain
    /// into a single `mlx_compile`-fused closure dispatch.
    ///
    /// **Default: ON** (kill switch via `AX_MTP_COMPILED_HEAD=0`).
    ///
    /// Wraps the full multi-depth Qwen MTP head recurrence (forward + post-norm
    /// + logits across all D draft depths) in one `MlxClosure::compile` call to
    /// fuse ops across the chain.  The closure is **pure**: it captures only
    /// model constants (cfg/weights/head), receives the existing context as the
    /// explicit inputs `init_k`/`init_v`, threads the new per-depth K/V
    /// functionally (concat, no cache mutation), and emits the final K/V as
    /// outputs for the caller to commit.  This satisfies `mlx_compile`'s
    /// pure-function contract (see `MlxClosure::new_dyn`).
    ///
    /// The RoPE offset is passed as an `MlxArray` runtime input (via
    /// `mlx_fast_rope_dynamic`) rather than baked as a constant, so the
    /// compiled closure is reused across decode steps without recompilation.
    ///
    /// Applies to the Qwen MTP head only.  GLM (MLA latent cache)
    /// deliberately stays on the imperative path.  Gemma assistant-MTP is a
    /// separate path and also ignores this flag.
    mtp_compiled_head_enabled,
    "AX_MTP_COMPILED_HEAD"
);

env_flag_default_on!(
    /// `AX_MTP_COMPILED_HEAD_FIXED_KV` — give the compiled multi-depth Qwen
    /// draft head a fixed-capacity K/V buffer and an explicit tensor write
    /// offset. This avoids concatenating the complete MTP history at every
    /// draft depth and makes one compiled closure reusable across steps.
    ///
    /// **Default: ON** (kill-switch `AX_MTP_COMPILED_HEAD_FIXED_KV=0`).
    /// M5 Max 2026-09-15 depth-3 flappy: greedy identity held, decode GM 1.002.
    mtp_compiled_head_fixed_kv_enabled,
    "AX_MTP_COMPILED_HEAD_FIXED_KV"
);

env_flag!(
    /// `AX_DIFFUSION_NO_SKIP_COMMIT` — opt-out of the causal commit
    /// skip that is enabled by default on convergence with high
    /// acceptance. When set to `1`, the causal commit pass always runs.
    diffusion_no_skip_commit,
    "AX_DIFFUSION_NO_SKIP_COMMIT"
);

env_flag!(
    /// `AX_DIFFUSION_PROFILE` — enable per-layer timing output for the
    /// bidirectional denoiser forward pass. When set to `1`, each layer
    /// call in `forward_bidirectional` is timed and reported via
    /// `eprintln!`, giving per-step observability into the denoise
    /// pipeline. Default OFF; opt-in for profiling.
    diffusion_profile_enabled,
    "AX_DIFFUSION_PROFILE"
);

env_flag_default_on!(
    /// `AX_MLX_BATCHED_SHARED_PROJ` — route batched-decode projections
    /// (QKV, attention output, FFN, lm_head) through a single batched
    /// `quantized_matmul` (`ProjectionBatchPolicy::Shared`) instead of the
    /// per-row `RowExact` loop.
    ///
    /// **Default: ON** (kill-switch via `AX_MLX_BATCHED_SHARED_PROJ=0`, which
    /// restores the per-row bit-exact path). `RowExact` runs one
    /// `quantized_matmul` per batch row so each row is bit-identical to
    /// single-request decode, but it re-reads the weight B times and so does
    /// not amortize the weight read — the batched FFN + lm_head then dominate
    /// and cap aggregate scaling at ~1.24× (Phase 3.4,
    /// docs/performance/batched-decode-ceiling.md). `Shared` reads each weight
    /// once for all rows and amortizes: **+56% aggregate throughput at batch=8
    /// on Llama-8B-4bit** (65→97 tok/s, 1.23×→1.92× scaling).
    ///
    /// The batched vs per-row `quantized_matmul` bf16 accumulation drift
    /// (~2.3e-2) does **not** flip greedy argmax: the decoded token stream is
    /// byte-identical to RowExact across three dense checkpoints (Llama-3.1-8B,
    /// Qwen3-4B, Ministral-8B) and the 25 batched correctness tests pass with
    /// this policy. Batched decode is itself opt-in (`AX_MLX_BATCHED_DECODE`),
    /// so the appropriate certification is greedy-token equivalence, which this
    /// meets; the kill-switch restores bit-exactness if a checkpoint ever needs
    /// it.
    batched_shared_projections_enabled,
    "AX_MLX_BATCHED_SHARED_PROJ"
);

env_flag_default_on!(
    /// `AX_MLX_BATCHED_STATE_MATERIALIZE` — schedule the batched gated-delta
    /// conv/recurrent state for evaluation at the end of every batched decode
    /// step.
    ///
    /// **Default: ON** (kill switch via `AX_MLX_BATCHED_STATE_MATERIALIZE=0`,
    /// which restores the purely lazy state update).
    ///
    /// Each step's state is a fresh kernel output consumed by the *next* step's
    /// kernel; nothing on the logits path reads it, so without an explicit
    /// materialization the state node stays pending and the next step's kernel
    /// graph is built on top of it. A long-running cohort therefore keeps one
    /// suspended graph per step alive for the whole session — the failure mode
    /// that drove another engine into Metal's resource limit after ~40 minutes.
    /// The commit uses `async_eval`, not a blocking `eval`: the decode step
    /// already blocks once on argmax, and scheduling alone releases the
    /// intermediate nodes. State bytes are unchanged.
    batched_state_materialize_enabled,
    "AX_MLX_BATCHED_STATE_MATERIALIZE"
);

/// Diffusion convergence: mean entropy threshold below which strict
/// convergence triggers. Defaults to 0.005 when unset.
pub(crate) fn diffusion_entropy_threshold() -> Option<f32> {
    static CACHED: OnceLock<Option<f32>> = OnceLock::new();
    *CACHED.get_or_init(|| parse_nonnegative_f32_env("AX_DIFFUSION_ENTROPY_THRESHOLD"))
}

/// Diffusion convergence: update-rate threshold below which adaptive
/// convergence triggers. Defaults to 0.075 (7.5%) when unset.
pub(crate) fn diffusion_acceptance_rate_threshold() -> Option<f32> {
    static CACHED: OnceLock<Option<f32>> = OnceLock::new();
    *CACHED.get_or_init(|| parse_nonnegative_f32_env("AX_DIFFUSION_ACCEPTANCE_RATE_THRESHOLD"))
}

/// Diffusion convergence: entropy plateau delta below which plateau
/// convergence triggers (after step 16 warmup). Defaults to 0.001 when unset.
pub(crate) fn diffusion_entropy_plateau_delta() -> Option<f32> {
    static CACHED: OnceLock<Option<f32>> = OnceLock::new();
    *CACHED.get_or_init(|| parse_nonnegative_f32_env("AX_DIFFUSION_ENTROPY_PLATEAU_DELTA"))
}

/// Diffusion: maximum denoise steps per block. Defaults to 48 when unset.
pub(crate) fn diffusion_max_steps() -> Option<usize> {
    static CACHED: OnceLock<Option<usize>> = OnceLock::new();
    *CACHED.get_or_init(|| parse_positive_usize_env("AX_DIFFUSION_MAX_STEPS"))
}

/// Diffusion: max denoise steps to run per engine decode call when multi-step
/// scheduling is enabled. `None` / unset means monoblock (run until
/// convergence or `max_denoise_steps` inside one call).
pub(crate) fn diffusion_steps_per_engine_step() -> Option<usize> {
    static CACHED: OnceLock<Option<usize>> = OnceLock::new();
    *CACHED.get_or_init(|| parse_positive_usize_env("AX_DIFFUSION_STEPS_PER_ENGINE_STEP"))
}

/// Diffusion: steps between convergence checks. Defaults to 1 (check every
/// step). Larger values reduce per-step scalar evals (negligible — see A/B) but
/// detect convergence on a coarser grid, overshooting the true convergence step
/// and wasting denoise passes. Kept as an override for benchmarking only.
pub(crate) fn diffusion_check_interval() -> Option<usize> {
    static CACHED: OnceLock<Option<usize>> = OnceLock::new();
    *CACHED.get_or_init(|| parse_positive_usize_env("AX_DIFFUSION_CHECK_INTERVAL"))
}

/// Diffusion sampler strategy override. Returns the raw env-var string when
/// `AX_DIFFUSION_SAMPLER` is set (e.g. `"confidence_threshold"` or
/// `"entropy_bound"`). The caller maps the string to `DiffusionSampler`.
pub(crate) fn diffusion_sampler() -> Option<String> {
    static CACHED: OnceLock<Option<String>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            std::env::var("AX_DIFFUSION_SAMPLER")
                .ok()
                .map(|s| s.trim().to_lowercase())
        })
        .clone()
}

/// Diffusion confidence-threshold sampler: accept positions whose peak
/// softmax probability exceeds this value. Defaults to 0.9 when unset.
pub(crate) fn diffusion_confidence_threshold() -> Option<f32> {
    static CACHED: OnceLock<Option<f32>> = OnceLock::new();
    *CACHED.get_or_init(|| parse_nonnegative_f32_env("AX_DIFFUSION_CONFIDENCE_THRESHOLD"))
}

/// Diffusion temperature schedule override. Returns the raw env-var string
/// when `AX_DIFFUSION_TEMPERATURE_SCHEDULE` is set (e.g. `"exponential"` or
/// `"linear"`). `None` keeps the manifest default (Linear).
pub(crate) fn diffusion_temperature_schedule() -> Option<String> {
    static CACHED: OnceLock<Option<String>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            std::env::var("AX_DIFFUSION_TEMPERATURE_SCHEDULE")
                .ok()
                .map(|s| s.trim().to_lowercase())
        })
        .clone()
}

/// Diffusion self-conditioning skip threshold. When the canvas acceptance
/// rate exceeds this value, the expensive `prob × embed_table` matmul is
/// skipped because the self-conditioning signal barely changes. Defaults to
/// 0.95 when unset.
pub(crate) fn diffusion_sc_skip_acceptance_rate() -> Option<f32> {
    static CACHED: OnceLock<Option<f32>> = OnceLock::new();
    *CACHED.get_or_init(|| parse_nonnegative_f32_env("AX_DIFFUSION_SC_SKIP_ACCEPTANCE_RATE"))
}

/// `AX_MLX_MTP_GDN_TGY` — value rows processed by one short gated-delta
/// verifier threadgroup. Accepted values are `4 | 8 | 16 | 32`; any other
/// value (including unset or non-numeric) falls back to the historical default
/// of `4`. The value is read without trimming, matching the original dispatch
/// site's exact parse.
pub(crate) fn gated_delta_verify_threadgroup_y_env() -> i32 {
    static CACHED: OnceLock<i32> = OnceLock::new();
    *CACHED.get_or_init(|| {
        gated_delta_verify_threadgroup_y_env_for(
            std::env::var("AX_MLX_MTP_GDN_TGY").ok().as_deref(),
        )
    })
}

/// Pure parser for `AX_MLX_MTP_GDN_TGY`.
pub(crate) fn gated_delta_verify_threadgroup_y_env_for(raw: Option<&str>) -> i32 {
    raw.and_then(|value| value.parse::<i32>().ok())
        .filter(|value| matches!(value, 4 | 8 | 16 | 32))
        .unwrap_or(4)
}

/// `AX_MLX_MULTIMODAL_PREFIX_REUSE` — process gate for multimodal prefix
/// reuse (WS-M3 / R-M3). Default off; engaged by the shared truthy spellings
/// (`1` / `true` / `yes` / `on`, ASCII case-insensitive after trimming).
pub(crate) fn multimodal_prefix_reuse_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        multimodal_prefix_reuse_for(
            std::env::var("AX_MLX_MULTIMODAL_PREFIX_REUSE")
                .ok()
                .as_deref(),
        )
    })
}

/// Pure parser for `AX_MLX_MULTIMODAL_PREFIX_REUSE`; delegates to the shared
/// [`parse_bool_value`] truthy set.
pub(crate) fn multimodal_prefix_reuse_for(raw: Option<&str>) -> bool {
    raw.is_some_and(parse_bool_value)
}

/// `AX_EMBED_MEAN_COMPILE_THRESHOLD` — minimum `batch_size * max_seq_len`
/// before the mean-pool compiled embedding closure is attempted. Defaults to
/// 512; read without trimming, matching the original dispatch site.
pub(crate) const EMBED_MEAN_COMPILE_DEFAULT_THRESHOLD: usize = 512;

pub(crate) fn embed_mean_compile_threshold() -> usize {
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED.get_or_init(|| {
        embed_mean_compile_threshold_for(
            std::env::var("AX_EMBED_MEAN_COMPILE_THRESHOLD")
                .ok()
                .as_deref(),
        )
    })
}

/// Pure parser for `AX_EMBED_MEAN_COMPILE_THRESHOLD`.
pub(crate) fn embed_mean_compile_threshold_for(raw: Option<&str>) -> usize {
    raw.and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(EMBED_MEAN_COMPILE_DEFAULT_THRESHOLD)
}

/// `AX_MLX_MTP_LINEAR_EXACT_REPLAY` — kill switch for the Qwen linear-MTP
/// exact replay path. Default off; any value other than the exact byte string
/// `"0"` engages the switch (no trimming), matching the original decode-step
/// site.
pub(crate) fn mtp_linear_exact_replay_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        mtp_linear_exact_replay_for(
            std::env::var("AX_MLX_MTP_LINEAR_EXACT_REPLAY")
                .ok()
                .as_deref(),
        )
    })
}

/// Pure parser for `AX_MLX_MTP_LINEAR_EXACT_REPLAY`.
pub(crate) fn mtp_linear_exact_replay_for(raw: Option<&str>) -> bool {
    raw.map(|value| value != "0").unwrap_or(false)
}

/// `AX_MLX_MTP_NGRAM_CACHE_POLICY` — whether an n-gram-filled draft window
/// preserves (advances) the MTP cache instead of resetting it. Default true;
/// only the exact byte string `"reset"` (no trimming) disables preservation.
pub(crate) fn mtp_ngram_cache_preserved() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        mtp_ngram_cache_preserved_for(
            std::env::var("AX_MLX_MTP_NGRAM_CACHE_POLICY")
                .ok()
                .as_deref(),
        )
    })
}

/// Pure parser for `AX_MLX_MTP_NGRAM_CACHE_POLICY`.
pub(crate) fn mtp_ngram_cache_preserved_for(raw: Option<&str>) -> bool {
    raw.map(|value| value != "reset").unwrap_or(true)
}

/// `AX_MLX_GEMMA4_MOE_LONG_MT` — engage the Gemma 4 MoE long-context
/// multi-token path. Default off; engaged by the exact byte string `"1"` or a
/// case-insensitive `"true"` (no trimming), matching the original forward
/// site.
pub(crate) fn gemma4_moe_long_mt_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        gemma4_moe_long_mt_for(std::env::var("AX_MLX_GEMMA4_MOE_LONG_MT").ok().as_deref())
    })
}

/// Pure parser for `AX_MLX_GEMMA4_MOE_LONG_MT`.
pub(crate) fn gemma4_moe_long_mt_for(raw: Option<&str>) -> bool {
    raw.map(|value| value == "1" || value.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// `AX_GEMMA4_LOOP_DETECTION` — loop-detection selector for the Gemma 4
/// family. Unset defaults to [`Gemma4LoopDetectionMode::Default`]; the exact
/// accepted set (`off`/`0`/`false`/`no` and `force`) is preserved from the
/// original per-request resolver.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Gemma4LoopDetectionMode {
    Off,
    Force,
    Default,
}

pub(crate) fn gemma4_loop_detection_mode() -> Gemma4LoopDetectionMode {
    static CACHED: OnceLock<Gemma4LoopDetectionMode> = OnceLock::new();
    *CACHED.get_or_init(|| {
        gemma4_loop_detection_mode_for(std::env::var("AX_GEMMA4_LOOP_DETECTION").ok().as_deref())
    })
}

/// Pure parser for `AX_GEMMA4_LOOP_DETECTION`.
pub(crate) fn gemma4_loop_detection_mode_for(raw: Option<&str>) -> Gemma4LoopDetectionMode {
    let env = raw.unwrap_or("on").trim().to_ascii_lowercase();
    match env.as_str() {
        "off" | "0" | "false" | "no" => Gemma4LoopDetectionMode::Off,
        "force" => Gemma4LoopDetectionMode::Force,
        _ => Gemma4LoopDetectionMode::Default,
    }
}

/// `AX_MLX_PRICED_MEMORY` — kill switch for the priced expert-stream memory
/// plan. Unset means on; only an explicit false-y value restores the legacy
/// fixed-headroom Auto formula. Read once: the plan is resolved at admission,
/// never per decode step.
pub(crate) fn priced_memory_env() -> Option<String> {
    static CACHED: OnceLock<Option<String>> = OnceLock::new();
    CACHED
        .get_or_init(|| std::env::var("AX_MLX_PRICED_MEMORY").ok())
        .clone()
}

/// `AX_STREAM_EXPERT_CACHE_BYTES` — explicit byte budget for resident expert
/// layer stacks. Unset means "no operator byte cap". Read once: the loader
/// resolves the budget when it builds the expert layer stacks.
pub(crate) fn stream_expert_cache_bytes_env() -> Option<String> {
    static CACHED: OnceLock<Option<String>> = OnceLock::new();
    CACHED
        .get_or_init(|| std::env::var("AX_STREAM_EXPERT_CACHE_BYTES").ok())
        .clone()
}

/// `AX_MLX_MEMORY_CEILING_BYTES` — explicit load-admission ceiling in bytes.
/// Unset means "derive it from host RAM". The priced plan still keeps the last
/// 4 GiB for the system, so an override can never page the kernel out. Read
/// once: the ceiling is resolved at admission, never per decode step.
pub(crate) fn memory_ceiling_override_env() -> Option<String> {
    static CACHED: OnceLock<Option<String>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            std::env::var(ax_engine_core::memory_budget::MEMORY_PLAN_CEILING_OVERRIDE_ENV).ok()
        })
        .clone()
}

/// Resolved numerics and prefill-partition switches that the prefix identity
/// must commit to.
///
/// The suffix is empty when every field is at its shipped default, so the
/// execution signature and the L1 layer layout stay byte-identical to the
/// pre-tier key and the disk schema stays `ax.mlx.disk_prefix_key.v4`.
/// A non-empty suffix is `;numerics=` plus the deviation tokens below, in
/// this order, comma-separated:
///
/// - `indexed` — indexed QSA prefill on (default off; not bit-identical)
/// - `chunk=N` — tiled outer prefill chunk resolved to N (default unset)
/// - `decode_key` — unique QSA decode block key on (default off)
/// - `qsa_decode_select=0` — single-query device select off (subnormal ties)
/// - `qsa_multi_select=0` — short-window device select off (tie / NaN order)
/// - `qsa_dense=0` — dense short-context attend off (different sum order)
/// - `fused_prefill` — fused causal prefill attention on (not bit-identical)
/// - `qwen_fused_prefill` — Qwen entry to that fused residual on
/// - `gemma4_fused_p128=0` — Gemma 4 p128 fused prefill off
/// - `moe_router` — fused MoE router on (greedy stream diverges)
/// - `moe_expert` — fused expert block on (GeGLU is not bit-exact)
/// - `long_chunk=N` — long-prompt clamp not 512
/// - `batched_proj=row` — batched shared projection off (restores row-exact)
/// - `mt_f32=0` — multi-token f32 attention off (near-ties)
/// - `gemma4_prefill_f32=0` / `qwen_prefill_f32=0` / `hy_prefill_f32=0` —
///   prefill skip of the f32 SDPA upcast is off
/// - `gemma_sensitive_f32=0` — sensitive f32 band off (near-ties)
/// - `gemma_seq_oracle=0` — sequential assistant-MTP oracle off
/// - `gemma_cycle_guard=0` — cycle guard off
/// - `gemma_early_direct` — early pure-direct verify on
/// - `gemma_mt_perpos` — per-position multi-token FFN on
/// - `invariant_mxfp4` — MXFP4 qmv-fast verify on (diverges)
/// - `dense_gemv=0` — exact dense weight-T GEMV off (greedy may shift)
/// - `relaxed_mtp=0` — relaxed Qwen MTP target verify off
/// - `nax_verify_sdpa=0` — M5+ relaxed verify keeps the singleton SDPA fold
/// - `throughput_mtp=0` — Qwen throughput MTP profile off
/// - `mtp_depth=N` — throughput draft width not 3, only while that profile is on
/// - `qwen_exact=0` — explicit `AX_MLX_QWEN_LINEAR_MTP_EXACT` kill
/// - `narrow_softmax=0` — full-width MoE softmax instead of the top-k subset
/// - `expert_sort=0` — unsorted Flash Next prefill expert gather
/// - `moe_prefill_pad=0` — short sorted Flash Next prefill gathers stay on the per-pair kernel
/// - `flash_next_wide_chunk=0` — long Flash Next prompts prefill in 512-token chunks
/// - `qsa_batched=0` — padded max-length QSA SDPA off (different reduction)
/// - `qsa_masked_dense=0` — selected QSA prefill chunks attend in padded sub-batches
/// - `qsa_indexed_nax=0` — long-history QSA prefill chunks leave the tensor-unit kernel
/// - `gd_streaming` / `gd_tile_512` / `gd_chunkwise` — GatedDelta prefill route
/// - `gd_decode_metal=0` — singleton GatedDelta decode leaves the Metal kernel
/// - `single_2048` / `prefill_chunk=1536` / `prefill_chunk=1280` —
///   linear-attention runner chunk cap not the shipped 1024
/// - `moe_single_2048=0` — MoE hybrid prefill leaves the one-2048 chunk
/// - `mla_chunk=N` / `mla_cold=N` — MLA prefill chunk overrides
/// - `mla_prefix_restore=0` — MLA warm-snapshot restore killed; the warm path can drift
/// - `gdn_prefill_mlx=0` — Flash Next GDN prefill leaves the MLX recurrence
/// - `gdn_prefill_mlx_min=N` — that route's shortest chunk differs from auto
/// - `qwen_gdn_mlx` / `qwen_gdn_mlx=0` — Qwen GatedDelta prefill uses, or leaves, the MLX
///   recurrence against this host's default
/// - `dequant_dense=off|cached|transient` — dense-GEMM prefill differs from auto
/// - `dequant_min=N` — that route's minimum sequence differs from auto
/// - `ffn_gs64` / `ffn_q3` / `la_q2` / `down_q2` — prefill bit-width overlays
/// - `moe_parallel` — expert-parallel prefill gather
/// - `nax_attn=0` — NAX attention killed on a host that would use it
/// - `native_causal` / `qwen_native_causal` — native causal SDPA instead of an array mask
/// - `geglu_down_fuse` / `swiglu_down_fuse` / `dual_qmm_swiglu` — fused FFN graphs
/// - `flat_qmm` / `flat_ffn` / `flat_down` / `tile_qmm` — prefill GEMM shape changes
/// - `la_fused_qkvz` / `la_norm_qkvz` / `ffn_f32` — fused or upcast prefill qmms
/// - `wide_gemv` / `matvec_ext` / `rms_gate_metal` — decode kernels without a bit-exact proof
/// - `moe_swiglu_packed=0` — packed MoE SwiGLU leaves the f32 kernel
/// - `la_whole_layer` / `moe_deep_expert` — opt-in whole-layer linear attention or deep expert block
/// - `geglu_mul=0` / `dense_swiglu_packed=0` — dense activation kernels without a bit-exact kill
/// - `pack_qkv=0` / `pack_gate_up=0` / `pack_la=0` — load-time projection packing off
/// - `layer_scalar=0` / `moe_shared_add=0` / `f32_pack_bf16=0` — fused or dtype-normalization kills
/// - `gemma4_bf16_embed=0` / `dense_bf16_fold=0` / `gemma4_attn_qkv_fuse=0` / `la_decode_post=0`
/// - `qwen_cpp_qk=0` / `qwen_cpp_la_in=0` / `qwen_cpp_la_post=0` / `mtp_la_out_fuse=0`
/// - opt-in route names (`gemma_dual_gate_up`, `dual_qmm_geglu`, `qwen_add_rms`,
///   `dense_qmm_rms`, `attn_qkv_fuse`, `cpp_qk`, `mtp_fused_gdn`, `qwen_split_packed`,
///   `last_query_sdpa`, and the other default-off numeric routes in the suffix)
/// - `moe_swiglu_prefill=N` / `moe_shared_seq=N` — seq ceilings moved off the shipped value
/// - `batched_prefill` — padded cohort prefill (reduction shape is not bit-exact)
/// - `batched_rows=N` / `batched_tokens=N` — that cohort's admission caps moved
/// - `gdn_tgy=N` — gated-delta verifier threadgroup not 4
/// - `native_greedy_logits` — native greedy post-norm logits instead of sampled softmax
/// - `reuse_rope` — one precomputed RoPE table instead of the fused QK-norm path
/// - `mtp_whole_verify` — compiled whole verifier; no named bit-exact test
/// - `mtp_packed_verify` — raw packed verifier FFN opt-in (throughput already covers its profile)
/// - `mtp_exact_replay` — exact linear-MTP replay engaged
/// - `mtp_projected_replay` / `mtp_refold` / `mtp_committed_fold` / `mtp_last_query` —
///   raw opts that change verifier state or history; throughput already covers the profile
/// - `mtp_tape` — tape capture, which leaves the fused gated-delta verifier
/// - `qwen4_vision` — Qwen4 vision tower loaded
/// - `act=f16` or `act=bf16` — activation dtype differs from the auto policy
///
/// Switches whose docs prove bit-identical results, or that never change
/// text (`AX_MLX_PREFIX_RESTORE_VALUE`), are fields on this struct so a test
/// can flip them, and they contribute no token. Semantic cuts stay in the
/// existing `semantic_cuts=` field of the execution signature.
///
/// `AX_MLX_FLASH_NEXT_PREFILL_EXPERT_SORT=0` is not bit-identical. Sorting
/// the gather is a permutation of rows only while each row stays on the
/// per-row QMV. MLX's grouped RHS kernel runs instead when the indices are
/// sorted, each product is one row, the batch is at least 16, and each
/// expert is reused at least four times. A 64-token prefill meets that.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct NumericsTierSwitches {
    pub(crate) dflash2_cohort_lane_head: bool,
    pub(crate) flash_next_direct_coalescing: bool,
    pub(crate) flash_next_fixed_prefix_extension: bool,
    pub(crate) indexed_prefill: bool,
    pub(crate) tiled_prefill_chunk: Option<usize>,
    pub(crate) decode_block_key: bool,
    pub(crate) qsa_device_select: bool,
    pub(crate) qsa_device_select_multi: bool,
    pub(crate) qsa_dense_short: bool,
    pub(crate) fused_prefill: bool,
    pub(crate) qwen_fused_prefill: bool,
    pub(crate) gemma4_fused_p128: bool,
    pub(crate) moe_router_fused: bool,
    pub(crate) moe_fused_expert_block: bool,
    pub(crate) long_prompt_chunk: usize,
    pub(crate) batched_shared_proj: bool,
    pub(crate) multi_token_f32_attention: bool,
    pub(crate) gemma4_prefill_skip_f32: bool,
    pub(crate) qwen_prefill_skip_f32: bool,
    pub(crate) hy_v3_prefill_skip_f32: bool,
    pub(crate) gemma_sensitive_f32: bool,
    pub(crate) gemma_sequential_oracle: bool,
    pub(crate) gemma_cycle_guard: bool,
    pub(crate) gemma_early_direct: bool,
    pub(crate) gemma_mt_perpos_ffn: bool,
    pub(crate) gemma_dense_affine: bool,
    pub(crate) gemma_dense_affine_ffn: bool,
    pub(crate) invariant_mxfp4: bool,
    pub(crate) dense_weight_t_gemv: bool,
    pub(crate) relaxed_mtp: bool,
    pub(crate) nax_verify_sdpa: bool,
    pub(crate) throughput_mtp: bool,
    pub(crate) throughput_mtp_depth: usize,
    pub(crate) qwen_exact_killed: bool,
    pub(crate) activation_deviation: Option<&'static str>,
    pub(crate) tiled_scores: bool,
    pub(crate) prefill_device_select: bool,
    pub(crate) gdn_metal: bool,
    pub(crate) narrow_softmax: bool,
    pub(crate) auto_buffer_caps: bool,
    pub(crate) prefix_restore_value: bool,
    pub(crate) exact_lm_head_window: bool,
    pub(crate) dual_qmm_swiglu_metal: bool,
    pub(crate) qsa_batched_attention: bool,
    pub(crate) qsa_grouped_eval: bool,
    pub(crate) qsa_fused_gather: bool,
    pub(crate) invariant_qmv_bf16_q4: bool,
    pub(crate) prefill_expert_sort: bool,
    pub(crate) moe_prefill_pad: bool,
    pub(crate) flash_next_wide_chunk: bool,
    pub(crate) qsa_masked_dense: bool,
    /// Long-history QSA prefill chunks may attend with the tensor-unit
    /// indexed kernel (`AX_MLX_FLASH_NEXT_QSA_INDEXED_NAX_PREFILL`).
    pub(crate) qsa_indexed_nax: bool,
    pub(crate) gd_streaming: bool,
    pub(crate) gd_tile_512: bool,
    pub(crate) gd_chunkwise: bool,
    pub(crate) gd_decode_metal: bool,
    pub(crate) single_2048: bool,
    pub(crate) prefill_chunk_1536: bool,
    pub(crate) prefill_chunk_1280: bool,
    pub(crate) moe_single_2048: bool,
    pub(crate) mla_prefill_chunk: Option<usize>,
    pub(crate) mla_cold_chunk: Option<usize>,
    pub(crate) mla_prefix_restore_disabled: bool,
    pub(crate) flash_gdn_prefill_mlx: bool,
    pub(crate) flash_gdn_prefill_mlx_min_seq: Option<i32>,
    pub(crate) qwen_gdn_prefill_mlx: Option<bool>,
    pub(crate) mlx_gated_delta_chunk: Option<usize>,
    pub(crate) dequant_dense: Option<&'static str>,
    pub(crate) dequant_dense_min_seq: Option<i32>,
    pub(crate) ffn_gs64: bool,
    pub(crate) ffn_q3: bool,
    pub(crate) la_q2: bool,
    pub(crate) down_q2: bool,
    pub(crate) moe_expert_parallel: bool,
    pub(crate) nax_attention_killed: bool,
    pub(crate) native_offset_causal: bool,
    pub(crate) qwen_native_offset_causal: bool,
    pub(crate) geglu_down_fuse: bool,
    pub(crate) swiglu_down_fuse: bool,
    pub(crate) dual_qmm_swiglu: bool,
    pub(crate) flat_qmm: bool,
    pub(crate) flat_ffn: bool,
    pub(crate) flat_down: bool,
    pub(crate) tile_qmm: bool,
    pub(crate) la_fused_qkvz: bool,
    pub(crate) ffn_f32: bool,
    pub(crate) wide_gemv: bool,
    pub(crate) matvec_ext_bits: bool,
    pub(crate) exact_rms_gate: bool,
    pub(crate) la_norm_qkvz: bool,
    pub(crate) moe_swiglu_packed: bool,
    pub(crate) moe_geglu_packed: bool,
    pub(crate) linear_attention_whole_layer: bool,
    pub(crate) moe_deep_expert_block: bool,
    pub(crate) geglu_mul: bool,
    pub(crate) dense_swiglu_packed: bool,
    pub(crate) pack_qkv: bool,
    pub(crate) pack_gate_up: bool,
    pub(crate) pack_la: bool,
    pub(crate) layer_scalar: bool,
    pub(crate) moe_shared_add: bool,
    pub(crate) f32_pack_bf16: bool,
    pub(crate) gemma4_bf16_embed: bool,
    pub(crate) dense_bf16_fold: bool,
    pub(crate) gemma4_attn_qkv_fuse: bool,
    pub(crate) la_decode_post: bool,
    pub(crate) qwen_cpp_qk: bool,
    pub(crate) qwen_cpp_la_in: bool,
    pub(crate) qwen_cpp_la_post: bool,
    pub(crate) mtp_la_out_fuse: bool,
    pub(crate) gemma_dual_gate_up: bool,
    pub(crate) dual_qmm_geglu: bool,
    pub(crate) qwen_add_rms: bool,
    pub(crate) qwen_inter_add_rms: bool,
    pub(crate) dense_qmm_rms: bool,
    pub(crate) o_proj_rms: bool,
    pub(crate) attn_qkv_fuse: bool,
    pub(crate) qwen_attn_qkv_fuse: bool,
    pub(crate) la_out_proj_fuse: bool,
    pub(crate) qwen_bf16_embed: bool,
    pub(crate) qwen_skip_bf16_astype: bool,
    pub(crate) qwen_dual_affine: bool,
    pub(crate) la_prefill_post: bool,
    pub(crate) cpp_qk: bool,
    pub(crate) gemma_cpp_qk: bool,
    pub(crate) cpp_la_in: bool,
    pub(crate) cpp_la_post: bool,
    pub(crate) cpp_gemma4_ffn: bool,
    pub(crate) mtp_fused_gdn: bool,
    pub(crate) mtp_gdn_prework: bool,
    pub(crate) gemma4_p128_packed: bool,
    pub(crate) qwen_split_packed: bool,
    pub(crate) gemma4_moe_long: bool,
    pub(crate) gemma4_verify_qmm: bool,
    pub(crate) last_query_sdpa: bool,
    pub(crate) last_query_q: bool,
    pub(crate) last_token_o: bool,
    pub(crate) gemma4_last_query: bool,
    pub(crate) moe_swiglu_prefill: Option<usize>,
    pub(crate) moe_shared_seq: Option<usize>,
    pub(crate) batched_prefill: bool,
    pub(crate) batched_rows: Option<u32>,
    pub(crate) batched_tokens: Option<u32>,
    pub(crate) gdn_tgy: Option<i32>,
    pub(crate) native_greedy_logits: bool,
    pub(crate) reuse_rope: bool,
    pub(crate) mtp_whole_verify_compile: bool,
    pub(crate) mtp_packed_verify: bool,
    pub(crate) mtp_exact_replay: bool,
    pub(crate) mtp_projected_replay: bool,
    pub(crate) mtp_refold: bool,
    pub(crate) mtp_committed_fold: bool,
    pub(crate) mtp_last_query: bool,
    pub(crate) mtp_tape: bool,
    pub(crate) qwen4_vision: bool,
}

impl Default for NumericsTierSwitches {
    fn default() -> Self {
        Self {
            dflash2_cohort_lane_head: false,
            flash_next_direct_coalescing: false,
            flash_next_fixed_prefix_extension: false,
            indexed_prefill: false,
            tiled_prefill_chunk: None,
            decode_block_key: false,
            qsa_device_select: true,
            qsa_device_select_multi: true,
            qsa_dense_short: true,
            fused_prefill: false,
            qwen_fused_prefill: false,
            gemma4_fused_p128: true,
            moe_router_fused: false,
            moe_fused_expert_block: false,
            long_prompt_chunk: LONG_PROMPT_PREFILL_CHUNK,
            batched_shared_proj: true,
            multi_token_f32_attention: true,
            gemma4_prefill_skip_f32: true,
            qwen_prefill_skip_f32: true,
            hy_v3_prefill_skip_f32: true,
            gemma_sensitive_f32: true,
            gemma_sequential_oracle: true,
            gemma_cycle_guard: true,
            gemma_early_direct: false,
            gemma_mt_perpos_ffn: false,
            gemma_dense_affine: false,
            gemma_dense_affine_ffn: false,
            invariant_mxfp4: false,
            dense_weight_t_gemv: true,
            relaxed_mtp: true,
            nax_verify_sdpa: true,
            throughput_mtp: true,
            throughput_mtp_depth: QWEN_LINEAR_THROUGHPUT_MTP_DEPTH,
            qwen_exact_killed: false,
            activation_deviation: None,
            tiled_scores: false,
            prefill_device_select: true,
            gdn_metal: true,
            narrow_softmax: true,
            auto_buffer_caps: true,
            prefix_restore_value: false,
            exact_lm_head_window: true,
            dual_qmm_swiglu_metal: false,
            qsa_batched_attention: true,
            qsa_grouped_eval: false,
            qsa_fused_gather: true,
            invariant_qmv_bf16_q4: true,
            prefill_expert_sort: true,
            moe_prefill_pad: true,
            flash_next_wide_chunk: true,
            qsa_masked_dense: true,
            qsa_indexed_nax: true,
            gd_streaming: false,
            gd_tile_512: false,
            gd_chunkwise: false,
            gd_decode_metal: true,
            single_2048: false,
            prefill_chunk_1536: false,
            prefill_chunk_1280: false,
            moe_single_2048: true,
            mla_prefill_chunk: None,
            mla_cold_chunk: None,
            mla_prefix_restore_disabled: false,
            flash_gdn_prefill_mlx: true,
            flash_gdn_prefill_mlx_min_seq: None,
            qwen_gdn_prefill_mlx: None,
            mlx_gated_delta_chunk: None,
            dequant_dense: None,
            dequant_dense_min_seq: None,
            ffn_gs64: false,
            ffn_q3: false,
            la_q2: false,
            down_q2: false,
            moe_expert_parallel: false,
            nax_attention_killed: false,
            native_offset_causal: false,
            qwen_native_offset_causal: false,
            geglu_down_fuse: false,
            swiglu_down_fuse: false,
            dual_qmm_swiglu: false,
            flat_qmm: false,
            flat_ffn: false,
            flat_down: false,
            tile_qmm: false,
            la_fused_qkvz: false,
            ffn_f32: false,
            wide_gemv: false,
            matvec_ext_bits: false,
            exact_rms_gate: false,
            la_norm_qkvz: false,
            moe_swiglu_packed: true,
            moe_geglu_packed: true,
            linear_attention_whole_layer: false,
            moe_deep_expert_block: false,
            geglu_mul: true,
            dense_swiglu_packed: true,
            pack_qkv: true,
            pack_gate_up: true,
            pack_la: true,
            layer_scalar: true,
            moe_shared_add: true,
            f32_pack_bf16: true,
            gemma4_bf16_embed: true,
            dense_bf16_fold: true,
            gemma4_attn_qkv_fuse: true,
            la_decode_post: true,
            qwen_cpp_qk: true,
            qwen_cpp_la_in: true,
            qwen_cpp_la_post: true,
            mtp_la_out_fuse: true,
            gemma_dual_gate_up: false,
            dual_qmm_geglu: false,
            qwen_add_rms: false,
            qwen_inter_add_rms: false,
            dense_qmm_rms: false,
            o_proj_rms: false,
            attn_qkv_fuse: false,
            qwen_attn_qkv_fuse: false,
            la_out_proj_fuse: false,
            qwen_bf16_embed: false,
            qwen_skip_bf16_astype: false,
            qwen_dual_affine: false,
            la_prefill_post: false,
            cpp_qk: false,
            gemma_cpp_qk: false,
            cpp_la_in: false,
            cpp_la_post: false,
            cpp_gemma4_ffn: false,
            mtp_fused_gdn: false,
            mtp_gdn_prework: false,
            gemma4_p128_packed: false,
            qwen_split_packed: false,
            gemma4_moe_long: false,
            gemma4_verify_qmm: false,
            last_query_sdpa: false,
            last_query_q: false,
            last_token_o: false,
            gemma4_last_query: false,
            moe_swiglu_prefill: None,
            moe_shared_seq: None,
            batched_prefill: false,
            batched_rows: None,
            batched_tokens: None,
            gdn_tgy: None,
            native_greedy_logits: false,
            reuse_rope: false,
            mtp_whole_verify_compile: false,
            mtp_packed_verify: false,
            mtp_exact_replay: false,
            mtp_projected_replay: false,
            mtp_refold: false,
            mtp_committed_fold: false,
            mtp_last_query: false,
            mtp_tape: false,
            qwen4_vision: false,
        }
    }
}

impl NumericsTierSwitches {
    /// Live process switches for `model_family`.
    ///
    /// Activation-dtype deviation is family-scoped: families outside the
    /// dtype policy keep bf16 regardless of `AX_MLX_ACTIVATION_DTYPE`.
    pub(crate) fn resolved(model_family: &str) -> Self {
        Self {
            dflash2_cohort_lane_head: model_family == "qwen3_5"
                && dflash2_cohort_lane_head_enabled(),
            flash_next_direct_coalescing: model_family == "qwen4_exp"
                && flash_next_direct_coalescing_enabled(),
            flash_next_fixed_prefix_extension: model_family == "qwen4_exp"
                && flash_next_fixed_prefix_extension_enabled(),
            indexed_prefill: flash_next_qsa_indexed_prefill_enabled(),
            tiled_prefill_chunk: flash_next_qsa_tiled_outer_prefill_chunk(),
            decode_block_key: flash_next_qsa_decode_block_key_enabled(),
            qsa_device_select: flash_next_qsa_device_select_enabled(),
            qsa_device_select_multi: flash_next_qsa_device_select_multi_enabled(),
            qsa_dense_short: flash_next_qsa_dense_short_context_enabled(),
            fused_prefill: fused_prefill_attention_enabled(),
            qwen_fused_prefill: qwen_fused_prefill_attention_enabled(),
            gemma4_fused_p128: gemma4_fused_prefill_attention_p128_enabled(),
            moe_router_fused: moe_router_fused_metal_enabled(),
            moe_fused_expert_block: moe_fused_expert_block_enabled(),
            long_prompt_chunk: long_prompt_prefill_chunk(),
            batched_shared_proj: batched_shared_projections_enabled(),
            multi_token_f32_attention: multi_token_f32_attention_enabled(),
            gemma4_prefill_skip_f32: gemma4_prefill_skip_unused_f32_sdpa_enabled(),
            qwen_prefill_skip_f32: qwen_prefill_skip_unused_f32_sdpa_enabled(),
            hy_v3_prefill_skip_f32: hy_v3_prefill_skip_f32_sdpa_enabled(),
            gemma_sensitive_f32: gemma4_assistant_mtp_sensitive_f32_enabled(),
            gemma_sequential_oracle: gemma4_assistant_mtp_sequential_oracle_enabled(),
            gemma_cycle_guard: gemma4_assistant_mtp_cycle_guard_enabled(),
            gemma_early_direct: gemma4_assistant_mtp_early_gen_pure_direct_enabled(),
            gemma_mt_perpos_ffn: gemma_mt_perpos_ffn_enabled(),
            gemma_dense_affine: gemma_dense_verify_affine_requested(),
            gemma_dense_affine_ffn: gemma_dense_verify_affine_ffn_requested(),
            invariant_mxfp4: invariant_mxfp4_qmv_fast_enabled(),
            dense_weight_t_gemv: exact_dense_weight_t_gemv_enabled(),
            relaxed_mtp: mtp_relaxed_target_verify_enabled(),
            nax_verify_sdpa: nax_verify_native_sdpa_env(),
            throughput_mtp: qwen_linear_throughput_mtp_enabled(),
            throughput_mtp_depth: qwen_linear_throughput_mtp_depth(),
            qwen_exact_killed: qwen_linear_mtp_exact_env_override() == Some(false),
            activation_deviation: activation_dtype_deviation(model_family),
            tiled_scores: flash_next_qsa_tiled_scores_enabled(),
            prefill_device_select: flash_next_qsa_prefill_device_select_enabled(),
            gdn_metal: flash_next_gdn_metal_enabled(),
            narrow_softmax: qwen3_moe_narrow_softmax_enabled(),
            auto_buffer_caps: auto_buffer_caps_enabled(),
            prefix_restore_value: prefix_restore_value_enabled(),
            exact_lm_head_window: exact_lm_head_window_invariant_enabled(),
            dual_qmm_swiglu_metal: qwen_prefill_dual_qmm_swiglu_metal_enabled(),
            qsa_batched_attention: flash_next_qsa_batched_attention_enabled(),
            // The kill only changes numerics where the masked call would run.
            qsa_masked_dense: flash_next_qsa_masked_dense_prefill_allowed()
                || !crate::hardware::neural_accelerator_active(),
            // The kill only changes numerics where the kernel would run. A
            // failed kernel self-test also keeps the other paths, without a
            // token: it is a property of the host, not a setting.
            qsa_indexed_nax: flash_next_qsa_indexed_nax_prefill_allowed()
                || !crate::hardware::neural_accelerator_active(),
            qsa_grouped_eval: model_family == "qwen4_exp" && flash_next_qsa_grouped_eval_enabled(),
            qsa_fused_gather: flash_next_qsa_fused_gather_enabled(),
            invariant_qmv_bf16_q4: invariant_qmv_bf16_q4_enabled(),
            prefill_expert_sort: flash_next_prefill_expert_sort_enabled(),
            // The kill only changes numerics where the padding would run.
            moe_prefill_pad: flash_next_moe_prefill_pad_allowed()
                || !crate::hardware::neural_accelerator_active(),
            flash_next_wide_chunk: flash_next_long_prompt_wide_chunk_enabled()
                || !crate::hardware::neural_accelerator_active(),
            gd_streaming: qwen_gated_delta_prefill_streaming_enabled(),
            gd_tile_512: qwen_gated_delta_prefill_tile_512_enabled(),
            gd_chunkwise: qwen_gd_prefill_chunkwise_enabled(),
            gd_decode_metal: qwen_gated_delta_decode_metal_enabled(),
            single_2048: qwen_prefill_single_2048_enabled(),
            prefill_chunk_1536: qwen_prefill_chunk_1536_enabled(),
            prefill_chunk_1280: qwen_prefill_chunk_1280_enabled(),
            moe_single_2048: qwen_moe_prefill_single_2048_enabled(),
            mla_prefill_chunk: mla_chunk_tier_deviation(mla_prefill_chunk_override()),
            mla_cold_chunk: mla_cold_prefill_chunk_override(),
            mla_prefix_restore_disabled: mla_prefix_restore_disabled(),
            flash_gdn_prefill_mlx: flash_next_gdn_prefill_mlx_enabled(),
            flash_gdn_prefill_mlx_min_seq: {
                let auto = flash_next_gdn_prefill_mlx_default_min_seq(
                    crate::hardware::neural_accelerator_active(),
                );
                let actual = flash_next_gdn_prefill_mlx_min_seq();
                (actual != auto).then_some(actual)
            },
            qwen_gdn_prefill_mlx: qwen_gated_delta_prefill_mlx_deviation(
                qwen_gated_delta_prefill_mlx_enabled(),
                crate::hardware::neural_accelerator_active(),
            ),
            // An explicit MLX chunk can change recurrent state even with stock TF32.
            mlx_gated_delta_chunk: parse_positive_usize_env("MLX_GATED_DELTA_CHUNK"),
            dequant_dense: dequant_dense_tier_token(
                qwen_prefill_dequant_dense_mode(),
                prefill_dequant_dense_mode_for(None, || mlx_sys::gpu_device_architecture().ok()),
            ),
            dequant_dense_min_seq: {
                let auto = prefill_dequant_dense_default_min_seq(|| {
                    mlx_sys::gpu_device_architecture().ok()
                });
                let actual = qwen_prefill_dequant_dense_min_seq();
                (actual != auto).then_some(actual)
            },
            ffn_gs64: qwen_prefill_ffn_gs64_enabled(),
            ffn_q3: qwen_prefill_q3_ffn_enabled(),
            la_q2: qwen_la_prefill_q2_proj_enabled(),
            down_q2: qwen_prefill_q2_down_enabled(),
            moe_expert_parallel: moe_expert_parallel_enabled(),
            nax_attention_killed: nax_attention_killed_for_tier(
                nax_attention_allowed(),
                crate::hardware::neural_accelerator_active(),
            ),
            native_offset_causal: native_offset_causal_enabled(),
            qwen_native_offset_causal: qwen_prefill_native_offset_causal_enabled(),
            geglu_down_fuse: dense_geglu_down_fuse_enabled(),
            swiglu_down_fuse: qwen_swiglu_down_fuse_enabled(),
            dual_qmm_swiglu: qwen_dual_qmm_swiglu_enabled(),
            flat_qmm: qwen_prefill_flat_qmm_enabled(),
            flat_ffn: qwen_prefill_flat_ffn_enabled(),
            flat_down: qwen_prefill_flat_down_qmm_enabled(),
            tile_qmm: qwen_prefill_tile_qmm_enabled(),
            la_fused_qkvz: qwen_la_fused_qkvz_ba_qmm_enabled(),
            ffn_f32: qwen_prefill_ffn_f32_input_enabled(),
            wide_gemv: dense_wide_gemv_enabled(),
            matvec_ext_bits: qwen_dense_ffn_matvec_ext_bits_enabled(),
            exact_rms_gate: exact_rms_gate_metal_enabled(),
            la_norm_qkvz: qwen_la_norm_qkvz_fuse_enabled(),
            moe_swiglu_packed: moe_swiglu_packed_metal_enabled(),
            moe_geglu_packed: moe_geglu_packed_metal_enabled(),
            linear_attention_whole_layer: linear_attention_whole_layer_metal_enabled(),
            moe_deep_expert_block: moe_deep_expert_block_metal_enabled(),
            geglu_mul: geglu_mul_metal_enabled(),
            dense_swiglu_packed: dense_swiglu_packed_metal_enabled(),
            pack_qkv: dense_attention_qkv_packing_enabled(),
            pack_gate_up: dense_ffn_gate_up_packing_enabled(),
            pack_la: linear_attention_projection_packing_enabled(),
            layer_scalar: layer_scalar_fused_add_enabled(),
            moe_shared_add: moe_fuse_shared_expert_add_enabled(),
            f32_pack_bf16: f32_pack_bf16_normalize_enabled(),
            gemma4_bf16_embed: gemma4_prefill_bf16_embed_enabled(),
            dense_bf16_fold: dense_long_mt_bf16_fold_enabled_env(),
            gemma4_attn_qkv_fuse: gemma4_attn_norm_qkv_fuse_p128_enabled(),
            la_decode_post: qwen_linear_attention_decode_post_input_metal_enabled(),
            qwen_cpp_qk: qwen_direct_cpp_qk_norm_rope_enabled(),
            qwen_cpp_la_in: qwen_direct_cpp_linear_attention_inputs_enabled(),
            qwen_cpp_la_post: qwen_direct_cpp_linear_attention_post_input_enabled(),
            mtp_la_out_fuse: mtp_la_out_proj_silu_mul_qmm_enabled(),
            gemma_dual_gate_up: gemma_dual_gate_up_metal_enabled(),
            dual_qmm_geglu: dual_qmm_geglu_enabled(),
            qwen_add_rms: qwen_linear_add_rms_norm_enabled(),
            qwen_inter_add_rms: qwen_prefill_interlayer_add_rms_enabled(),
            dense_qmm_rms: dense_qmatmul_rms_norm_enabled(),
            o_proj_rms: o_proj_qmatmul_rms_norm_enabled(),
            attn_qkv_fuse: attn_norm_qkv_fuse_enabled(),
            qwen_attn_qkv_fuse: qwen_attn_norm_qkv_fuse_enabled(),
            la_out_proj_fuse: qwen_la_out_proj_silu_mul_qmm_enabled(),
            qwen_bf16_embed: qwen_prefill_bf16_embed_dequant_enabled(),
            qwen_skip_bf16_astype: qwen_prefill_skip_bf16_astype_enabled(),
            qwen_dual_affine: qwen_prefill_dual_affine_qmm_enabled(),
            la_prefill_post: qwen_linear_attention_prefill_post_input_metal_enabled(),
            cpp_qk: direct_cpp_qk_norm_rope_enabled(),
            gemma_cpp_qk: gemma_direct_cpp_qk_norm_rope_enabled(),
            cpp_la_in: direct_cpp_linear_attention_inputs_enabled(),
            cpp_la_post: direct_cpp_linear_attention_post_input_enabled(),
            cpp_gemma4_ffn: direct_cpp_gemma4_post_attn_ffn_enabled(),
            mtp_fused_gdn: mtp_fused_gated_delta_verify_env(),
            mtp_gdn_prework: mtp_gdn_prework_simd32_enabled(),
            gemma4_p128_packed: gemma4_packed_ffn_compile_p128_enabled(),
            qwen_split_packed: qwen_prefill_split_packed_enabled(),
            gemma4_moe_long: gemma4_moe_long_mt_enabled(),
            gemma4_verify_qmm: gemma4_verify_qmm_lm_head_enabled(),
            last_query_sdpa: qwen_prefill_last_query_sdpa_enabled(),
            last_query_q: qwen_prefill_last_query_q_proj_enabled(),
            last_token_o: qwen_prefill_last_token_o_proj_enabled(),
            gemma4_last_query: gemma4_prefill_last_query_p128_enabled(),
            moe_swiglu_prefill: {
                let seq = moe_packed_swiglu_prefill_max_seq();
                (seq != 0).then_some(seq)
            },
            moe_shared_seq: moe_shared_fusion_seq_override(),
            batched_prefill: batched_prefill_enabled(),
            batched_rows: {
                let rows = batched_prefill_max_rows();
                (rows != 8).then_some(rows)
            },
            batched_tokens: batched_prefill_token_budget_override(),
            gdn_tgy: {
                let rows = gated_delta_verify_threadgroup_y_env();
                (rows != 4).then_some(rows)
            },
            native_greedy_logits: mtp_native_greedy_verify_logits_enabled(),
            reuse_rope: qwen_prefill_reuse_rope_enabled(),
            mtp_whole_verify_compile: mtp_whole_verify_compile_enabled(),
            mtp_packed_verify: mtp_packed_verify_ffn_env(),
            mtp_exact_replay: mtp_linear_exact_replay_enabled(),
            mtp_projected_replay: mtp_linear_projected_replay_env(),
            mtp_refold: mtp_refold_accepted_history_env(),
            mtp_committed_fold: mtp_batched_committed_fold_env(),
            mtp_last_query: mtp_last_committed_query_env(),
            mtp_tape: mtp_linear_tape_capture_env(),
            qwen4_vision: qwen4_exp_vision_enabled(),
        }
    }
}

fn activation_dtype_deviation(model_family: &str) -> Option<&'static str> {
    if !activation_dtype_policy_applies(model_family) {
        return None;
    }
    let requested = std::env::var("AX_MLX_ACTIVATION_DTYPE").ok();
    let normalized = requested
        .as_deref()
        .map(|raw| raw.trim().to_ascii_lowercase());
    if matches!(normalized.as_deref(), None | Some("") | Some("auto")) {
        return None;
    }
    let auto = activation_dtype_for(None, || mlx_sys::gpu_device_architecture().ok());
    let resolved = activation_dtype_for(requested.as_deref(), || {
        mlx_sys::gpu_device_architecture().ok()
    });
    if resolved == auto {
        None
    } else if resolved == mlx_sys::MlxDtype::Float16 {
        Some("act=f16")
    } else {
        Some("act=bf16")
    }
}

/// Read the bit-exact fields so they stay part of the resolved snapshot
/// without contributing a token. The suffix test flips them and expects
/// the empty string.
fn acknowledge_bit_exact_switches(switches: &NumericsTierSwitches) {
    let _ = (
        switches.tiled_scores,
        switches.prefill_device_select,
        switches.gdn_metal,
        switches.auto_buffer_caps,
        switches.prefix_restore_value,
        switches.exact_lm_head_window,
        switches.dual_qmm_swiglu_metal,
        switches.qsa_fused_gather,
        switches.invariant_qmv_bf16_q4,
        switches.moe_geglu_packed,
    );
}

/// MLA chunk override that differs from [`MLA_DEFAULT_PREFILL_CHUNK`].
/// An explicit 16 keeps the shipped partition and adds no token.
pub(crate) fn mla_chunk_tier_deviation(chunk: Option<usize>) -> Option<usize> {
    chunk.filter(|value| *value != MLA_DEFAULT_PREFILL_CHUNK)
}

/// Token when the dequant-dense mode differs from the architecture auto policy.
pub(crate) fn dequant_dense_tier_token(
    mode: PrefillDequantDenseMode,
    auto: PrefillDequantDenseMode,
) -> Option<&'static str> {
    if mode == auto {
        return None;
    }
    Some(match mode {
        PrefillDequantDenseMode::Off => "dequant_dense=off",
        PrefillDequantDenseMode::Cached => "dequant_dense=cached",
        PrefillDequantDenseMode::Transient => "dequant_dense=transient",
    })
}

/// True when MLX `GatherQMM` takes the grouped RHS kernel instead of the
/// per-row QMV. `batch` is the number of gathered rows and `experts` is the
/// weight-stack count. The grouped kernel reuses weights across rows, so a
/// sort of those rows is not a bit-identical permutation.
#[cfg(test)]
pub(crate) fn gather_qmm_grouped_rhs_kernel(
    rows_per_matvec: i32,
    batch: i32,
    experts: i32,
    right_sorted: bool,
) -> bool {
    rows_per_matvec == 1 && batch >= 16 && right_sorted && experts > 0 && batch / experts >= 4
}

/// `AX_MLX_NAX_ATTENTION=0` changes SDPA only on a host whose accelerator is on.
pub(crate) fn nax_attention_killed_for_tier(allowed: bool, accelerator_active: bool) -> bool {
    !allowed && accelerator_active
}

/// Compact numerics-tier component. Empty at shipped defaults.
pub(crate) fn numerics_tier_suffix(switches: &NumericsTierSwitches) -> String {
    acknowledge_bit_exact_switches(switches);
    let mut tokens = Vec::new();
    if switches.dflash2_cohort_lane_head {
        tokens.push("packed_verify_lm_head".to_string());
    }
    if switches.flash_next_direct_coalescing {
        tokens.push("two_resident_direct_rows".to_string());
    }
    if switches.flash_next_fixed_prefix_extension {
        tokens.push("flash_next_fixed_prefix_extension".to_string());
    }
    if switches.indexed_prefill {
        tokens.push("indexed".to_string());
    }
    if let Some(chunk) = switches.tiled_prefill_chunk {
        tokens.push(format!("chunk={chunk}"));
    }
    if switches.decode_block_key {
        tokens.push("decode_key".to_string());
    }
    if !switches.qsa_device_select {
        tokens.push("qsa_decode_select=0".to_string());
    }
    if !switches.qsa_device_select_multi {
        tokens.push("qsa_multi_select=0".to_string());
    }
    if !switches.qsa_dense_short {
        tokens.push("qsa_dense=0".to_string());
    }
    if switches.fused_prefill {
        tokens.push("fused_prefill".to_string());
    }
    if switches.qwen_fused_prefill {
        tokens.push("qwen_fused_prefill".to_string());
    }
    if !switches.gemma4_fused_p128 {
        tokens.push("gemma4_fused_p128=0".to_string());
    }
    if switches.moe_router_fused {
        tokens.push("moe_router".to_string());
    }
    if switches.moe_fused_expert_block {
        tokens.push("moe_expert".to_string());
    }
    if switches.long_prompt_chunk != LONG_PROMPT_PREFILL_CHUNK {
        tokens.push(format!("long_chunk={}", switches.long_prompt_chunk));
    }
    if !switches.batched_shared_proj {
        tokens.push("batched_proj=row".to_string());
    }
    if !switches.multi_token_f32_attention {
        tokens.push("mt_f32=0".to_string());
    }
    if !switches.gemma4_prefill_skip_f32 {
        tokens.push("gemma4_prefill_f32=0".to_string());
    }
    if !switches.qwen_prefill_skip_f32 {
        tokens.push("qwen_prefill_f32=0".to_string());
    }
    if !switches.hy_v3_prefill_skip_f32 {
        tokens.push("hy_prefill_f32=0".to_string());
    }
    if !switches.gemma_sensitive_f32 {
        tokens.push("gemma_sensitive_f32=0".to_string());
    }
    if !switches.gemma_sequential_oracle {
        tokens.push("gemma_seq_oracle=0".to_string());
    }
    if !switches.gemma_cycle_guard {
        tokens.push("gemma_cycle_guard=0".to_string());
    }
    if switches.gemma_early_direct {
        tokens.push("gemma_early_direct".to_string());
    }
    if switches.gemma_mt_perpos_ffn {
        tokens.push("gemma_mt_perpos".to_string());
    }
    if switches.gemma_dense_affine {
        tokens.push("gemma_dense_affine".to_string());
    }
    if switches.gemma_dense_affine_ffn {
        tokens.push("gemma_dense_affine_ffn".to_string());
    }
    if switches.invariant_mxfp4 {
        tokens.push("invariant_mxfp4".to_string());
    }
    if !switches.dense_weight_t_gemv {
        tokens.push("dense_gemv=0".to_string());
    }
    if !switches.relaxed_mtp {
        tokens.push("relaxed_mtp=0".to_string());
    }
    if !switches.nax_verify_sdpa {
        tokens.push("nax_verify_sdpa=0".to_string());
    }
    if !switches.throughput_mtp {
        tokens.push("throughput_mtp=0".to_string());
    }
    if switches.throughput_mtp && switches.throughput_mtp_depth != QWEN_LINEAR_THROUGHPUT_MTP_DEPTH
    {
        tokens.push(format!("mtp_depth={}", switches.throughput_mtp_depth));
    }
    if switches.qwen_exact_killed {
        tokens.push("qwen_exact=0".to_string());
    }
    if !switches.narrow_softmax {
        tokens.push("narrow_softmax=0".to_string());
    }
    if !switches.moe_prefill_pad {
        tokens.push("moe_prefill_pad=0".to_string());
    }
    if !switches.flash_next_wide_chunk {
        tokens.push("flash_next_wide_chunk=0".to_string());
    }
    if !switches.prefill_expert_sort {
        tokens.push("expert_sort=0".to_string());
    }
    if !switches.qsa_batched_attention {
        tokens.push("qsa_batched=0".to_string());
    }
    if !switches.qsa_masked_dense {
        tokens.push("qsa_masked_dense=0".to_string());
    }
    if !switches.qsa_indexed_nax {
        tokens.push("qsa_indexed_nax=0".to_string());
    }
    if switches.qsa_grouped_eval {
        tokens.push("qsa_grouped_eval".to_string());
    }
    if switches.gd_streaming {
        tokens.push("gd_streaming".to_string());
    }
    if switches.gd_tile_512 {
        tokens.push("gd_tile_512".to_string());
    }
    if switches.gd_chunkwise {
        tokens.push("gd_chunkwise".to_string());
    }
    if !switches.gd_decode_metal {
        tokens.push("gd_decode_metal=0".to_string());
    }
    if switches.single_2048 {
        tokens.push("single_2048".to_string());
    }
    if switches.prefill_chunk_1536 {
        tokens.push("prefill_chunk=1536".to_string());
    }
    if switches.prefill_chunk_1280 {
        tokens.push("prefill_chunk=1280".to_string());
    }
    if !switches.moe_single_2048 {
        tokens.push("moe_single_2048=0".to_string());
    }
    if let Some(chunk) = switches.mla_prefill_chunk {
        tokens.push(format!("mla_chunk={chunk}"));
    }
    if let Some(chunk) = switches.mla_cold_chunk {
        tokens.push(format!("mla_cold={chunk}"));
    }
    if switches.mla_prefix_restore_disabled {
        tokens.push("mla_prefix_restore=0".to_string());
    }
    if !switches.flash_gdn_prefill_mlx {
        tokens.push("gdn_prefill_mlx=0".to_string());
    }
    if let Some(min_seq) = switches.flash_gdn_prefill_mlx_min_seq {
        tokens.push(format!("gdn_prefill_mlx_min={min_seq}"));
    }
    match switches.qwen_gdn_prefill_mlx {
        Some(true) => tokens.push("qwen_gdn_mlx".to_string()),
        Some(false) => tokens.push("qwen_gdn_mlx=0".to_string()),
        None => {}
    }
    if let Some(chunk) = switches.mlx_gated_delta_chunk {
        tokens.push(format!("mlx_gdn_chunk={chunk}"));
    }
    if let Some(dequant) = switches.dequant_dense {
        tokens.push(dequant.to_string());
    }
    if let Some(min_seq) = switches.dequant_dense_min_seq {
        tokens.push(format!("dequant_min={min_seq}"));
    }
    if switches.ffn_gs64 {
        tokens.push("ffn_gs64".to_string());
    }
    if switches.ffn_q3 {
        tokens.push("ffn_q3".to_string());
    }
    if switches.la_q2 {
        tokens.push("la_q2".to_string());
    }
    if switches.down_q2 {
        tokens.push("down_q2".to_string());
    }
    if switches.moe_expert_parallel {
        tokens.push("moe_parallel".to_string());
    }
    if switches.nax_attention_killed {
        tokens.push("nax_attn=0".to_string());
    }
    if switches.native_offset_causal {
        tokens.push("native_causal".to_string());
    }
    if switches.qwen_native_offset_causal {
        tokens.push("qwen_native_causal".to_string());
    }
    if switches.geglu_down_fuse {
        tokens.push("geglu_down_fuse".to_string());
    }
    if switches.swiglu_down_fuse {
        tokens.push("swiglu_down_fuse".to_string());
    }
    if switches.dual_qmm_swiglu {
        tokens.push("dual_qmm_swiglu".to_string());
    }
    if switches.flat_qmm {
        tokens.push("flat_qmm".to_string());
    }
    if switches.flat_ffn {
        tokens.push("flat_ffn".to_string());
    }
    if switches.flat_down {
        tokens.push("flat_down".to_string());
    }
    if switches.tile_qmm {
        tokens.push("tile_qmm".to_string());
    }
    if switches.la_fused_qkvz {
        tokens.push("la_fused_qkvz".to_string());
    }
    if switches.ffn_f32 {
        tokens.push("ffn_f32".to_string());
    }
    if switches.wide_gemv {
        tokens.push("wide_gemv".to_string());
    }
    if switches.matvec_ext_bits {
        tokens.push("matvec_ext".to_string());
    }
    if switches.exact_rms_gate {
        tokens.push("rms_gate_metal".to_string());
    }
    if switches.la_norm_qkvz {
        tokens.push("la_norm_qkvz".to_string());
    }
    if !switches.moe_swiglu_packed {
        tokens.push("moe_swiglu_packed=0".to_string());
    }
    if switches.linear_attention_whole_layer {
        tokens.push("la_whole_layer".to_string());
    }
    if switches.moe_deep_expert_block {
        tokens.push("moe_deep_expert".to_string());
    }
    if !switches.geglu_mul {
        tokens.push("geglu_mul=0".to_string());
    }
    if !switches.dense_swiglu_packed {
        tokens.push("dense_swiglu_packed=0".to_string());
    }
    if !switches.pack_qkv {
        tokens.push("pack_qkv=0".to_string());
    }
    if !switches.pack_gate_up {
        tokens.push("pack_gate_up=0".to_string());
    }
    if !switches.pack_la {
        tokens.push("pack_la=0".to_string());
    }
    if !switches.layer_scalar {
        tokens.push("layer_scalar=0".to_string());
    }
    if !switches.moe_shared_add {
        tokens.push("moe_shared_add=0".to_string());
    }
    if !switches.f32_pack_bf16 {
        tokens.push("f32_pack_bf16=0".to_string());
    }
    if !switches.gemma4_bf16_embed {
        tokens.push("gemma4_bf16_embed=0".to_string());
    }
    if !switches.dense_bf16_fold {
        tokens.push("dense_bf16_fold=0".to_string());
    }
    if !switches.gemma4_attn_qkv_fuse {
        tokens.push("gemma4_attn_qkv_fuse=0".to_string());
    }
    if !switches.la_decode_post {
        tokens.push("la_decode_post=0".to_string());
    }
    if !switches.qwen_cpp_qk {
        tokens.push("qwen_cpp_qk=0".to_string());
    }
    if !switches.qwen_cpp_la_in {
        tokens.push("qwen_cpp_la_in=0".to_string());
    }
    if !switches.qwen_cpp_la_post {
        tokens.push("qwen_cpp_la_post=0".to_string());
    }
    if !switches.mtp_la_out_fuse {
        tokens.push("mtp_la_out_fuse=0".to_string());
    }
    if switches.gemma_dual_gate_up {
        tokens.push("gemma_dual_gate_up".to_string());
    }
    if switches.dual_qmm_geglu {
        tokens.push("dual_qmm_geglu".to_string());
    }
    if switches.qwen_add_rms {
        tokens.push("qwen_add_rms".to_string());
    }
    if switches.qwen_inter_add_rms {
        tokens.push("qwen_inter_add_rms".to_string());
    }
    if switches.dense_qmm_rms {
        tokens.push("dense_qmm_rms".to_string());
    }
    if switches.o_proj_rms {
        tokens.push("o_proj_rms".to_string());
    }
    if switches.attn_qkv_fuse {
        tokens.push("attn_qkv_fuse".to_string());
    }
    if switches.qwen_attn_qkv_fuse {
        tokens.push("qwen_attn_qkv_fuse".to_string());
    }
    if switches.la_out_proj_fuse {
        tokens.push("la_out_proj_fuse".to_string());
    }
    if switches.qwen_bf16_embed {
        tokens.push("qwen_bf16_embed".to_string());
    }
    if switches.qwen_skip_bf16_astype {
        tokens.push("qwen_skip_bf16_astype".to_string());
    }
    if switches.qwen_dual_affine {
        tokens.push("qwen_dual_affine".to_string());
    }
    if switches.la_prefill_post {
        tokens.push("la_prefill_post".to_string());
    }
    if switches.cpp_qk {
        tokens.push("cpp_qk".to_string());
    }
    if switches.gemma_cpp_qk {
        tokens.push("gemma_cpp_qk".to_string());
    }
    if switches.cpp_la_in {
        tokens.push("cpp_la_in".to_string());
    }
    if switches.cpp_la_post {
        tokens.push("cpp_la_post".to_string());
    }
    if switches.cpp_gemma4_ffn {
        tokens.push("cpp_gemma4_ffn".to_string());
    }
    if switches.mtp_fused_gdn {
        tokens.push("mtp_fused_gdn".to_string());
    }
    if switches.mtp_gdn_prework {
        tokens.push("mtp_gdn_prework".to_string());
    }
    if switches.gemma4_p128_packed {
        tokens.push("gemma4_p128_packed".to_string());
    }
    if switches.qwen_split_packed {
        tokens.push("qwen_split_packed".to_string());
    }
    if switches.gemma4_moe_long {
        tokens.push("gemma4_moe_long".to_string());
    }
    if switches.gemma4_verify_qmm {
        tokens.push("gemma4_verify_qmm".to_string());
    }
    if switches.last_query_sdpa {
        tokens.push("last_query_sdpa".to_string());
    }
    if switches.last_query_q {
        tokens.push("last_query_q".to_string());
    }
    if switches.last_token_o {
        tokens.push("last_token_o".to_string());
    }
    if switches.gemma4_last_query {
        tokens.push("gemma4_last_query".to_string());
    }
    if let Some(seq) = switches.moe_swiglu_prefill {
        tokens.push(format!("moe_swiglu_prefill={seq}"));
    }
    if let Some(seq) = switches.moe_shared_seq {
        tokens.push(format!("moe_shared_seq={seq}"));
    }
    if switches.batched_prefill {
        tokens.push("batched_prefill".to_string());
    }
    if let Some(rows) = switches.batched_rows {
        tokens.push(format!("batched_rows={rows}"));
    }
    if let Some(tokens_cap) = switches.batched_tokens {
        tokens.push(format!("batched_tokens={tokens_cap}"));
    }
    if let Some(rows) = switches.gdn_tgy {
        tokens.push(format!("gdn_tgy={rows}"));
    }
    if switches.native_greedy_logits {
        tokens.push("native_greedy_logits".to_string());
    }
    if switches.reuse_rope {
        tokens.push("reuse_rope".to_string());
    }
    if switches.mtp_whole_verify_compile {
        tokens.push("mtp_whole_verify".to_string());
    }
    if switches.mtp_packed_verify {
        tokens.push("mtp_packed_verify".to_string());
    }
    if switches.mtp_exact_replay {
        tokens.push("mtp_exact_replay".to_string());
    }
    if switches.mtp_projected_replay {
        tokens.push("mtp_projected_replay".to_string());
    }
    if switches.mtp_refold {
        tokens.push("mtp_refold".to_string());
    }
    if switches.mtp_committed_fold {
        tokens.push("mtp_committed_fold".to_string());
    }
    if switches.mtp_last_query {
        tokens.push("mtp_last_query".to_string());
    }
    if switches.mtp_tape {
        tokens.push("mtp_tape".to_string());
    }
    if switches.qwen4_vision {
        tokens.push("qwen4_vision".to_string());
    }
    if let Some(activation) = switches.activation_deviation {
        tokens.push(activation.to_string());
    }
    if tokens.is_empty() {
        String::new()
    } else {
        format!(";numerics={}", tokens.join(","))
    }
}

/// Live numerics-tier component for one model family.
pub(crate) fn numerics_tier_suffix_for_family(model_family: &str) -> String {
    numerics_tier_suffix(&NumericsTierSwitches::resolved(model_family))
}

/// Append a numerics-tier suffix. An empty suffix returns `base` unchanged,
/// which is what keeps the default execution signature and L1 layout bytes
/// identical to the pre-tier identity.
pub(crate) fn append_numerics_tier(base: &str, suffix: &str) -> String {
    if suffix.is_empty() {
        base.to_string()
    } else {
        format!("{base}{suffix}")
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod qwen_linear_verify_width_tests {
    use super::{
        QWEN_LINEAR_EXACT_MAX_VERIFY_DRAFTS_CERTIFIED, qwen_linear_mtp_max_verify_drafts_for,
        qwen_linear_mtp_max_verify_seq_for,
    };

    #[test]
    fn verify_width_follows_the_throughput_depth_only_beyond_the_certified_three() {
        assert_eq!(QWEN_LINEAR_EXACT_MAX_VERIFY_DRAFTS_CERTIFIED, 3);
        for depth in 1..=3 {
            assert_eq!(qwen_linear_mtp_max_verify_drafts_for(true, depth), 3);
            assert_eq!(qwen_linear_mtp_max_verify_seq_for(true, depth), 4);
        }
        assert_eq!(qwen_linear_mtp_max_verify_drafts_for(true, 4), 4);
        assert_eq!(qwen_linear_mtp_max_verify_seq_for(true, 4), 5);
        // The widest configurable window (depth 7 -> 8 rows) is the verify
        // QMM epilogue budget of 4 * rows <= 32 accumulators per simdgroup.
        assert_eq!(
            qwen_linear_mtp_max_verify_seq_for(true, super::QWEN_LINEAR_THROUGHPUT_MTP_DEPTH_MAX),
            8
        );
    }

    #[test]
    fn exact_profile_keeps_the_certified_window_whatever_the_depth_env_says() {
        // The exact (non-throughput) profile is the certified configuration:
        // a stray AX_MLX_QWEN_LINEAR_THROUGHPUT_MTP_DEPTH must not widen it.
        for depth in 1..=8 {
            assert_eq!(qwen_linear_mtp_max_verify_drafts_for(false, depth), 3);
            assert_eq!(qwen_linear_mtp_max_verify_seq_for(false, depth), 4);
        }
    }
}

#[cfg(test)]
mod per_call_env_accessor_tests;
