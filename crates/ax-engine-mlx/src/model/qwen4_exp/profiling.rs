//! Test-binary-only synchronized attribution. Barriers perturb scheduling;
//! these measurements are not end-to-end throughput benchmarks.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use sha2::{Digest, Sha256};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[path = "gdn_geometry_tests.rs"]
pub(crate) mod gdn_geometry;

/// Stages dumped when `AX_FLASH_NEXT_DUMP_POSITIONS` is set and no stage
/// allow-list is provided. Full-sequence dumps of every stage at 2k tokens
/// are too large for the records-attribution campaign.
const DEFAULT_POSITION_STAGES: &[&str] = &[
    "embedding",
    "ple_rows",
    "ngram_lookup",
    "ple_delta",
    "ple_conv_activated",
    "ple_operator",
    "attention_hc_read",
    "gdn",
    "qsa_gather_indices",
    "qsa",
    "qsa_output",
    "attention_hc_write",
    "mlp_hc_read",
    "moe_compute",
    "mlp_hc_write",
    "lm_head",
];

#[derive(Clone, serde::Serialize)]
struct Sample {
    layer: Option<usize>,
    stage: &'static str,
    seconds: f64,
    /// MLX op wrappers invoked on this thread since the previous mark: the
    /// graph-construction cost a stage adds regardless of device time.
    ops: u64,
    chunk_offset: usize,
    chunk_len: usize,
}

#[derive(serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum PagingEvent {
    SelectedPrefillDecision {
        unique_experts: usize,
        requested_payload_bytes: usize,
        capacity_bytes: usize,
        capacity_miss: bool,
    },
    LayerCacheHit {
        layer: u32,
    },
    LayerLoaded {
        layer: u32,
        materialized_payload_bytes: usize,
        seconds: f64,
    },
}

#[derive(serde::Serialize)]
struct PagingSample {
    layer: Option<usize>,
    chunk_offset: usize,
    chunk_len: usize,
    event: PagingEvent,
}

fn record_paging(event: PagingEvent) {
    CAPTURE.with_borrow_mut(|capture| {
        if let Some(capture) = capture {
            capture.paging.push(PagingSample {
                layer: capture.layer,
                chunk_offset: DUMP_OFFSET.get(),
                chunk_len: DUMP_CHUNK_LEN.get(),
                event,
            });
        }
    });
}

pub(crate) fn selected_prefill_decision(unique_experts: usize, bytes: usize, capacity: usize) {
    record_paging(PagingEvent::SelectedPrefillDecision {
        unique_experts,
        requested_payload_bytes: bytes,
        capacity_bytes: capacity,
        capacity_miss: bytes > capacity,
    });
}

pub(crate) fn layer_cache_hit(layer: u32) {
    record_paging(PagingEvent::LayerCacheHit { layer });
}

pub(crate) fn layer_loaded(layer: u32, materialized_payload_bytes: usize, seconds: f64) {
    record_paging(PagingEvent::LayerLoaded {
        layer,
        materialized_payload_bytes,
        seconds,
    });
}

struct Capture {
    layer: Option<usize>,
    previous: Instant,
    previous_ops: u64,
    samples: Vec<Sample>,
    paging: Vec<PagingSample>,
}

thread_local! {
    static CAPTURE: RefCell<Option<Capture>> = const { RefCell::new(None) };
    static DUMP_LAYER: Cell<usize> = const { Cell::new(usize::MAX) };
    static DUMP_FORWARD: Cell<usize> = const { Cell::new(0) };
    static DUMP_HC: Cell<usize> = const { Cell::new(0) };
    static DUMP_OFFSET: Cell<usize> = const { Cell::new(0) };
    static DUMP_CHUNK_LEN: Cell<usize> = const { Cell::new(0) };
    static EVALS: Cell<u64> = const { Cell::new(0) };
}

thread_local! {
    static SKIPPED_STAGES: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
}

/// Timing ablation for `flash_next_prefill_latency_scan`: a stage named in
/// `AX_FLASH_NEXT_SCAN_SKIP` (`moe`, `gdn`, `gdn_recurrence`, `qsa`) is
/// replaced by a zero or pass-through result, so the difference to the
/// whole forward is that stage's cost inside one unsynchronized evaluation.
/// The outputs of such a run are meaningless.
pub(crate) fn skip_stage(stage: &str) -> bool {
    SKIPPED_STAGES.with_borrow_mut(|slot| {
        slot.get_or_insert_with(|| {
            std::env::var("AX_FLASH_NEXT_SCAN_SKIP")
                .map(|value| parse_stage_csv(&value))
                .unwrap_or_default()
        })
        .iter()
        .any(|skipped| skipped == stage)
    })
}

/// Per-layer operator splits requested by the prefill stage profile.
const LAYER_SPLIT_STAGES: &[&str] = &[
    "ngram_lookup",
    "ple_rows",
    "qsa_indexer",
    "qsa",
    "qsa_d_attend",
    "qsa_da_gather",
    "qsa_da_layout",
    "qsa_da_sdpa",
    "gdn_chunked",
    "gdn",
    "moe_routing",
    "moe_compute",
];

pub(crate) fn layer(index: usize) {
    DUMP_LAYER.set(index);
    DUMP_HC.set(0);
    CAPTURE.with_borrow_mut(|capture| {
        if let Some(capture) = capture {
            capture.layer = Some(index);
        }
    });
}

pub(crate) fn begin_forward_dump() {
    DUMP_LAYER.set(usize::MAX);
    DUMP_FORWARD.set(DUMP_FORWARD.get() + 1);
}

pub(crate) fn begin_chunk(offset: usize, len: usize) {
    DUMP_OFFSET.set(offset);
    DUMP_CHUNK_LEN.set(len);
    CAPTURE.with_borrow_mut(|capture| {
        if let Some(capture) = capture {
            capture.layer = None;
            capture.previous = Instant::now();
            capture.previous_ops = mlx_sys::op_count_snapshot();
        }
    });
}

pub(crate) fn reset_evals() {
    EVALS.set(0);
}

pub(crate) fn note_eval() {
    EVALS.set(EVALS.get().saturating_add(1));
}

fn evals() -> u64 {
    EVALS.get()
}

fn parse_usize_csv(value: &str) -> Vec<usize> {
    value
        .split(|ch: char| ch == ',' || ch.is_whitespace())
        .filter(|part| !part.is_empty())
        .map(|part| part.parse::<usize>().expect("diagnostic dump position"))
        .collect()
}

fn parse_stage_csv(value: &str) -> Vec<String> {
    value
        .split(|ch: char| ch == ',' || ch.is_whitespace())
        .filter(|part| !part.is_empty())
        .map(|part| part.to_string())
        .collect()
}

fn dump_positions() -> Option<BTreeSet<usize>> {
    let value = std::env::var("AX_FLASH_NEXT_DUMP_POSITIONS").ok()?;
    if value.trim().is_empty() {
        return None;
    }
    Some(parse_usize_csv(&value).into_iter().collect())
}

fn dump_layer_env() -> Option<usize> {
    std::env::var("AX_FLASH_NEXT_DUMP_LAYER")
        .ok()
        .map(|value| value.parse::<usize>().expect("diagnostic layer index"))
}

fn dump_stages() -> Option<Vec<String>> {
    match std::env::var("AX_FLASH_NEXT_DUMP_STAGES") {
        Ok(value) if !value.trim().is_empty() => Some(parse_stage_csv(&value)),
        _ if dump_positions().is_some() => Some(
            DEFAULT_POSITION_STAGES
                .iter()
                .map(|stage| (*stage).to_string())
                .collect(),
        ),
        _ => None,
    }
}

fn stage_allowed(stage: &str) -> bool {
    let Some(list) = dump_stages() else {
        return true;
    };
    if list.iter().any(|item| item == "*" || item == "all") {
        return true;
    }
    list.iter().any(|item| item == stage)
}

fn dump_root() -> Option<PathBuf> {
    if let Some(root) = std::env::var_os("AX_FLASH_NEXT_FIRST_LAYER_DUMP") {
        return Some(PathBuf::from(root));
    }
    if dump_positions().is_some() {
        let root = std::env::var_os("AX_FLASH_NEXT_LOGITS_DIR")?;
        return Some(PathBuf::from(root).join("stages"));
    }
    None
}

fn should_dump(stage: &str) -> bool {
    if !stage_allowed(stage) {
        return false;
    }
    if stage == "embedding" {
        return true;
    }
    let layer = DUMP_LAYER.get();
    if let Some(selected) = dump_layer_env() {
        return layer == selected;
    }
    if dump_positions().is_some() {
        return true;
    }
    layer == 0
}

/// Sequence axis and grouping for a chunk-length tensor.
/// Prefers `[1, chunk, ...]`, then an axis equal to `chunk_len`, then an
/// axis that is an integer multiple of `chunk_len` (token-major grouped
/// rows such as PLE n-gram gathers).
fn sequence_axis(shape: &[i32], chunk_len: i32) -> Option<(usize, i32)> {
    if chunk_len <= 0 || shape.is_empty() {
        return None;
    }
    if shape.len() >= 2 && shape[0] == 1 && shape[1] == chunk_len {
        return Some((1, 1));
    }
    for (axis, &dim) in shape.iter().enumerate() {
        if dim == chunk_len {
            return Some((axis, 1));
        }
    }
    // Token-major grouped rows (PLE n-gram gathers): [seq * heads, width].
    // Do not treat a trailing feature dim that happens to be a multiple of
    // the chunk length as a sequence axis.
    let dim0 = shape[0];
    if dim0 > chunk_len && dim0 % chunk_len == 0 {
        let group = dim0 / chunk_len;
        if group <= 64 {
            return Some((0, group));
        }
    }
    None
}

fn extract_position(
    data: &[f32],
    shape: &[i32],
    axis: usize,
    group: i32,
    local: usize,
) -> (Vec<f32>, Vec<i32>) {
    let dims: Vec<usize> = shape.iter().map(|&dim| dim as usize).collect();
    let before: usize = dims[..axis].iter().copied().product();
    let dim = dims[axis];
    let after: usize = dims[axis + 1..].iter().copied().product();
    let group = group as usize;
    let start = local.checked_mul(group).expect("dump position grouping");
    let end = start.checked_add(group).expect("dump position grouping");
    assert!(end <= dim, "dump position {local} exceeds axis {dim}");
    let mut out = Vec::with_capacity(before.saturating_mul(group).saturating_mul(after));
    for prefix in 0..before {
        for index in start..end {
            let offset = (prefix * dim + index) * after;
            out.extend_from_slice(&data[offset..offset + after]);
        }
    }
    let mut out_shape = shape.to_vec();
    out_shape[axis] = group as i32;
    (out, out_shape)
}

fn write_f32le(path: &Path, values: &[f32]) {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    std::fs::write(path, bytes).unwrap();
}

fn layer_label() -> serde_json::Value {
    let layer = DUMP_LAYER.get();
    if layer == usize::MAX {
        serde_json::Value::Null
    } else {
        serde_json::json!(layer)
    }
}

fn layer_name() -> String {
    let layer = DUMP_LAYER.get();
    if layer == usize::MAX {
        "none".to_string()
    } else {
        layer.to_string()
    }
}

fn stage_stem(stage: &str) -> String {
    if stage.starts_with("hc_") {
        format!("hc-{}-{stage}", DUMP_HC.get())
    } else {
        stage.to_string()
    }
}

fn dump_full(root: &Path, stage: &str, array: &MlxArray) {
    let values = mlx_sys::astype(array, MlxDtype::Float32, None);
    mlx_sys::try_eval(&[&values]).expect("first-layer diagnostic evaluation");
    std::fs::create_dir_all(root).unwrap();
    let name = if stage.starts_with("hc_") {
        format!(
            "forward-{}-hc-{}-{stage}",
            DUMP_FORWARD.get(),
            DUMP_HC.get()
        )
    } else {
        format!("forward-{}-{stage}", DUMP_FORWARD.get())
    };
    write_f32le(&root.join(format!("{name}.f32le")), values.data_f32());
    std::fs::write(
        root.join(format!("{name}.json")),
        serde_json::to_vec(&serde_json::json!({
            "shape": array.shape(), "dtype": format!("{:?}", array.dtype()),
            "layer": DUMP_LAYER.get(),
        }))
        .unwrap(),
    )
    .unwrap();
}

fn dump_selected(root: &Path, stage: &str, array: &MlxArray, wanted: &BTreeSet<usize>) {
    let chunk_len = DUMP_CHUNK_LEN.get();
    let offset = DUMP_OFFSET.get();
    if chunk_len == 0 {
        return;
    }
    let locals: Vec<usize> = wanted
        .iter()
        .copied()
        .filter(|&pos| pos >= offset && pos < offset + chunk_len)
        .map(|pos| pos - offset)
        .collect();
    if locals.is_empty() {
        return;
    }
    let values = mlx_sys::astype(array, MlxDtype::Float32, None);
    mlx_sys::try_eval(&[&values]).expect("position diagnostic evaluation");
    let shape = array.shape();
    let Some((axis, group)) = sequence_axis(&shape, chunk_len as i32) else {
        return;
    };
    std::fs::create_dir_all(root).unwrap();
    let data = values.data_f32();
    let stem = stage_stem(stage);
    let layer = layer_name();
    for local in locals {
        let position = offset + local;
        let (slice, out_shape) = extract_position(data, &shape, axis, group, local);
        let name = format!("layer-{layer}-{stem}-pos-{position}");
        write_f32le(&root.join(format!("{name}.f32le")), &slice);
        std::fs::write(
            root.join(format!("{name}.json")),
            serde_json::to_vec(&serde_json::json!({
                "shape": out_shape,
                "original_shape": shape,
                "dtype": format!("{:?}", array.dtype()),
                "layer": layer_label(),
                "stage": stage,
                "position": position,
                "sequence_axis": axis,
                "group": group,
                "chunk_start": offset,
                "chunk_len": chunk_len,
                "local_index": local,
                "forward": DUMP_FORWARD.get(),
            }))
            .unwrap(),
        )
        .unwrap();
    }
}

/// Whether `dump(stage, ..)` would write anything right now, so a caller can
/// skip building an expensive array (such as a flattened K/V history).
pub(crate) fn dump_requested(stage: &str) -> bool {
    dump_root().is_some() && should_dump(stage)
}

pub(crate) fn dump(stage: &'static str, arrays: &[&MlxArray]) {
    let Some(root) = dump_root() else {
        return;
    };
    if stage == "embedding" {
        begin_forward_dump();
    }
    if !should_dump(stage) {
        return;
    }
    let Some(array) = arrays.first() else {
        return;
    };
    if stage == "hc_scaled" {
        DUMP_HC.set(DUMP_HC.get() + 1);
    }
    if let Some(wanted) = dump_positions() {
        dump_selected(&root, stage, array, &wanted);
    } else {
        dump_full(&root, stage, array);
    }
}

/// Test-only n-gram row IDs and per-row hashes at dumped positions.
pub(crate) fn dump_ngram_lookup(token_count: usize, row_ids: &[u64], rows: &MlxArray) {
    if token_count == 0 || !row_ids.len().is_multiple_of(token_count) {
        return;
    }
    let Some(root) = dump_root() else {
        return;
    };
    let Some(wanted) = dump_positions() else {
        return;
    };
    if !should_dump("ngram_lookup") {
        return;
    }
    let heads = row_ids.len() / token_count;
    let chunk_len = DUMP_CHUNK_LEN.get();
    let offset = DUMP_OFFSET.get();
    if chunk_len == 0 || chunk_len != token_count {
        return;
    }
    let values = mlx_sys::astype(rows, MlxDtype::Float32, None);
    mlx_sys::try_eval(&[&values]).expect("n-gram lookup diagnostic evaluation");
    let data = values.data_f32();
    let width = if rows.shape().len() == 2 {
        rows.shape()[1] as usize
    } else {
        return;
    };
    if data.len() != token_count * heads * width {
        return;
    }
    std::fs::create_dir_all(&root).unwrap();
    let layer = layer_name();
    for pos in wanted {
        if pos < offset || pos >= offset + chunk_len {
            continue;
        }
        let local = pos - offset;
        let start = local * heads;
        let ids = &row_ids[start..start + heads];
        let mut hashes = Vec::with_capacity(heads);
        for head in 0..heads {
            let row_start = (start + head) * width;
            let row = &data[row_start..row_start + width];
            let mut hash = Sha256::new();
            for value in row {
                hash.update(value.to_le_bytes());
            }
            hashes.push(format!("{:x}", hash.finalize()));
        }
        let name = format!("layer-{layer}-ngram_lookup-pos-{pos}");
        std::fs::write(
            root.join(format!("{name}.json")),
            serde_json::to_vec_pretty(&serde_json::json!({
                "stage": "ngram_lookup",
                "layer": layer_label(),
                "position": pos,
                "heads_per_token": heads,
                "row_ids": ids,
                "row_sha256": hashes,
                "embedding_width": width,
                "chunk_start": offset,
                "chunk_len": chunk_len,
                "local_index": local,
                "forward": DUMP_FORWARD.get(),
            }))
            .unwrap(),
        )
        .unwrap();
    }
}

pub(crate) fn mark(stage: &'static str, arrays: &[&MlxArray]) {
    dump(stage, arrays);
    CAPTURE.with_borrow_mut(|capture| {
        if let Some(capture) = capture {
            eval(arrays);
            note_eval();
            let now = Instant::now();
            let ops_now = mlx_sys::op_count_snapshot();
            capture.samples.push(Sample {
                layer: capture.layer,
                stage,
                seconds: now.duration_since(capture.previous).as_secs_f64(),
                ops: ops_now.saturating_sub(capture.previous_ops),
                chunk_offset: DUMP_OFFSET.get(),
                chunk_len: DUMP_CHUNK_LEN.get(),
            });
            capture.previous = now;
            capture.previous_ops = ops_now;
        }
    });
}

struct CaptureGuard;

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        CAPTURE.with_borrow_mut(|capture| *capture = None);
    }
}

/// Host-side recorder for the QSA attention outputs the indexed-prefill drift
/// test compares. Whole-module `#[cfg(test)]` so the evaluation it needs is
/// test-only machinery, not a request-path eval site.
#[cfg(test)]
mod attention_capture {
    use super::{DUMP_LAYER, DUMP_OFFSET};
    use mlx_sys::{MlxArray, MlxDtype};
    use std::cell::{Cell, RefCell};

    /// One QSA attention output captured at the `qsa_d_attend` boundary, in
    /// call order, together with the layer and chunk that produced it. Copied
    /// to the host as fp32 so the drift test can compare two arms element by
    /// element instead of through timing or the attention timing mark.
    #[derive(Clone)]
    pub(crate) struct AttentionSample {
        pub(crate) layer: Option<usize>,
        pub(crate) chunk_offset: usize,
        pub(crate) ordinal: usize,
        pub(crate) shape: Vec<i32>,
        pub(crate) values: Vec<f32>,
    }

    thread_local! {
        static SAMPLES: RefCell<Option<Vec<AttentionSample>>> = const { RefCell::new(None) };
        static ORDINAL: Cell<usize> = const { Cell::new(0) };
    }

    /// Start recording QSA attention outputs on this thread.
    pub(crate) fn begin() {
        ORDINAL.set(0);
        SAMPLES.with_borrow_mut(|slot| *slot = Some(Vec::new()));
    }

    /// Stop recording and return the captured outputs in call order.
    pub(crate) fn take() -> Vec<AttentionSample> {
        SAMPLES.with_borrow_mut(Option::take).unwrap_or_default()
    }

    /// Record one attention output. Only the drift test enables this, so the
    /// copy to the host costs nothing on any other test or on the product path.
    pub(crate) fn capture(array: &MlxArray) {
        SAMPLES.with_borrow_mut(|slot| {
            let Some(samples) = slot.as_mut() else {
                return;
            };
            // `astype` preserves the source strides and one arm's attention is a
            // transposed view of the kernel tile, so force a row-major copy
            // before reading it back.
            let values =
                mlx_sys::contiguous(&mlx_sys::astype(array, MlxDtype::Float32, None), None);
            mlx_sys::try_eval(&[&values]).expect("attention capture evaluation");
            let layer = DUMP_LAYER.get();
            samples.push(AttentionSample {
                layer: (layer != usize::MAX).then_some(layer),
                chunk_offset: DUMP_OFFSET.get(),
                ordinal: ORDINAL.get(),
                shape: array.shape(),
                values: values.data_f32().to_vec(),
            });
            ORDINAL.set(ORDINAL.get().saturating_add(1));
        });
    }
}

#[cfg(test)]
pub(crate) use attention_capture::{
    AttentionSample, begin as begin_attention_capture, capture as capture_attention,
    take as take_attention_capture,
};

pub(crate) struct GeometryForward {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) state: Option<Qwen4ExpState>,
    pub(crate) logits: Option<MlxArray>,
}

thread_local! {
    static GEOMETRY_FORWARDS: RefCell<Option<Vec<GeometryForward>>> = const { RefCell::new(None) };
}

pub(crate) fn capture_geometry_forwards() {
    GEOMETRY_FORWARDS.with_borrow_mut(|slot| assert!(slot.replace(Vec::new()).is_none()));
}

pub(crate) fn take_geometry_forwards() -> Vec<GeometryForward> {
    GEOMETRY_FORWARDS.with_borrow_mut(|slot| slot.take().unwrap())
}

pub(crate) fn record_geometry_forward(start: usize, state: &Qwen4ExpState, logits: &MlxArray) {
    GEOMETRY_FORWARDS.with_borrow_mut(|slot| {
        if let Some(forwards) = slot {
            let end = state.position();
            let state = matches!(end, 2047 | 2048 | 8192 | 8193).then(|| state.clone());
            let logits = matches!(end, 8192 | 8193).then(|| logits.clone());
            forwards.push(GeometryForward {
                start,
                end,
                state,
                logits,
            });
        }
    });
}

fn snapshot(state: Qwen4ExpState) -> Vec<u8> {
    let mut cache = crate::kv_cache::MlxKVCache::new_contiguous(state.layers.len());
    cache.advance(state.position());
    cache.qwen4_exp = Some(state);
    cache.serialize_to_bytes()
}

fn env_usize(name: &str) -> Option<usize> {
    let value = std::env::var(name).ok()?;
    if value.trim().is_empty() {
        return None;
    }
    Some(value.parse::<usize>().expect(name))
}

fn chunk_ranges(token_count: usize, chunk_size: usize) -> Vec<(usize, usize)> {
    let chunk_size = chunk_size.max(1);
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < token_count {
        let end = start.saturating_add(chunk_size).min(token_count);
        ranges.push((start, end));
        start = end;
    }
    ranges
}

fn deterministic_prompt_ids(len: usize, vocab: u32) -> Vec<u32> {
    assert!(vocab > 16, "vocab must exceed reserved prompt ids");
    let span = vocab - 16;
    (0..len)
        .map(|index| 16 + ((index as u32).wrapping_mul(131).wrapping_add(17) % span))
        .collect()
}

fn prompt_ids(source: &str, vocab: u32) -> Vec<u32> {
    let tokens: Vec<u32> =
        serde_json::from_str(source).unwrap_or_else(|err| panic!("prompt ids JSON: {err}"));
    assert!(!tokens.is_empty(), "prompt ids must not be empty");
    assert!(
        tokens.iter().all(|&id| id < vocab),
        "prompt ids contain an out-of-vocab id"
    );
    tokens
}

fn profile_prompt_ids(vocab: u32) -> Vec<u32> {
    if let Ok(raw) = std::env::var("AX_FLASH_NEXT_PROMPT_IDS") {
        return prompt_ids(&raw, vocab);
    }
    // A long prompt is easier to keep in a file than in the environment.
    if let Ok(path) = std::env::var("AX_FLASH_NEXT_PROMPT_IDS_FILE") {
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("AX_FLASH_NEXT_PROMPT_IDS_FILE {path}: {err}"));
        return prompt_ids(&raw, vocab);
    }
    let len = env_usize("AX_FLASH_NEXT_PROFILE_TOKENS").expect(
        "AX_FLASH_NEXT_PROMPT_IDS, AX_FLASH_NEXT_PROMPT_IDS_FILE or AX_FLASH_NEXT_PROFILE_TOKENS",
    );
    assert!(
        (1..=32768).contains(&len),
        "AX_FLASH_NEXT_PROFILE_TOKENS {len} is out of range"
    );
    deterministic_prompt_ids(len, vocab)
}

fn stage_totals(samples: &[Sample]) -> BTreeMap<String, f64> {
    let mut totals = BTreeMap::new();
    for sample in samples {
        *totals.entry(sample.stage.to_string()).or_insert(0.0) += sample.seconds;
    }
    totals
}

fn layer_stage_records(samples: &[Sample]) -> Vec<serde_json::Value> {
    let mut by_layer: BTreeMap<usize, BTreeMap<String, f64>> = BTreeMap::new();
    for sample in samples {
        let Some(layer) = sample.layer else {
            continue;
        };
        if !LAYER_SPLIT_STAGES.contains(&sample.stage) {
            continue;
        }
        *by_layer
            .entry(layer)
            .or_default()
            .entry(sample.stage.to_string())
            .or_insert(0.0) += sample.seconds;
    }
    by_layer
        .into_iter()
        .map(|(layer, stages)| {
            let mut value = serde_json::Map::new();
            value.insert("layer".to_string(), serde_json::json!(layer));
            for (stage, seconds) in stages {
                value.insert(stage, serde_json::json!(seconds));
            }
            serde_json::Value::Object(value)
        })
        .collect()
}

fn samples_for_chunk(samples: &[Sample], offset: usize, len: usize) -> Vec<Sample> {
    samples
        .iter()
        .filter(|sample| sample.chunk_offset == offset && sample.chunk_len == len)
        .cloned()
        .collect()
}

fn chunk_json(
    index: usize,
    offset: usize,
    tokens: usize,
    seconds: f64,
    samples: &[Sample],
) -> serde_json::Value {
    serde_json::json!({
        "index": index,
        "offset": offset,
        "tokens": tokens,
        "seconds": seconds,
        "stage_seconds": stage_totals(samples),
        "layer_stage_seconds": layer_stage_records(samples),
        "samples": samples,
    })
}

#[test]
fn dump_position_csv_parses_commas_and_spaces() {
    assert_eq!(parse_usize_csv("345,396, 479"), vec![345, 396, 479]);
    assert_eq!(
        parse_stage_csv("ple_rows,qsa_gather_indices"),
        vec!["ple_rows".to_string(), "qsa_gather_indices".to_string()]
    );
}

#[test]
fn default_position_stages_cover_attribution_pairs() {
    for stage in [
        "gdn",
        "qsa_output",
        "moe_compute",
        "attention_hc_read",
        "attention_hc_write",
        "mlp_hc_read",
        "mlp_hc_write",
        "ple_operator",
        "ngram_lookup",
        "ple_rows",
    ] {
        assert!(
            DEFAULT_POSITION_STAGES.contains(&stage),
            "{stage} must be in the records-attribution dump set"
        );
    }
}

#[test]
fn sequence_axis_prefers_batch_seq_layout() {
    assert_eq!(sequence_axis(&[1, 128, 2560], 128), Some((1, 1)));
    assert_eq!(sequence_axis(&[128, 151936], 128), Some((0, 1)));
    assert_eq!(sequence_axis(&[512, 64], 128), Some((0, 4)));
    assert_eq!(sequence_axis(&[4, 2560], 128), None);
}

#[test]
fn extract_position_takes_one_token_and_grouped_rows() {
    let hidden: Vec<f32> = (0..12).map(|value| value as f32).collect();
    let (slice, shape) = extract_position(&hidden, &[1, 4, 3], 1, 1, 2);
    assert_eq!(shape, vec![1, 1, 3]);
    assert_eq!(slice, vec![6.0, 7.0, 8.0]);
    let rows: Vec<f32> = (0..24).map(|value| value as f32).collect();
    let (grouped, grouped_shape) = extract_position(&rows, &[8, 3], 0, 2, 1);
    assert_eq!(grouped_shape, vec![2, 3]);
    assert_eq!(grouped, vec![6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
}

#[test]
fn chunk_ranges_match_server_prefill_schedule() {
    assert_eq!(crate::generate::DEFAULT_PREFILL_CHUNK, 2048);
    assert_eq!(chunk_ranges(512, 2048), vec![(0, 512)]);
    assert_eq!(chunk_ranges(2048, 2048), vec![(0, 2048)]);
    assert_eq!(
        chunk_ranges(8192, 2048),
        vec![(0, 2048), (2048, 4096), (4096, 6144), (6144, 8192)]
    );
    assert_eq!(
        chunk_ranges(5000, 2048),
        vec![(0, 2048), (2048, 4096), (4096, 5000)]
    );
    assert_eq!(chunk_ranges(0, 2048), Vec::<(usize, usize)>::new());
}

#[test]
fn deterministic_prompt_ids_stay_in_vocab() {
    let ids = deterministic_prompt_ids(8192, 151_936);
    assert_eq!(ids.len(), 8192);
    assert!(ids.iter().all(|&id| (16..151_936).contains(&id)));
    assert_eq!(ids, deterministic_prompt_ids(8192, 151_936));
    assert_ne!(ids[0], ids[1]);
}

#[test]
fn layer_stage_records_split_qsa_gdn_moe_and_ple() {
    let sample =
        |layer: Option<usize>, stage: &'static str, seconds: f64, offset: usize, len: usize| {
            Sample {
                layer,
                stage,
                seconds,
                ops: 0,
                chunk_offset: offset,
                chunk_len: len,
            }
        };
    let samples = vec![
        sample(None, "embedding", 0.01, 0, 512),
        sample(Some(0), "ngram_lookup", 0.02, 0, 512),
        sample(Some(0), "ple_rows", 0.03, 0, 512),
        sample(Some(0), "gdn_chunked", 0.40, 0, 512),
        sample(Some(0), "gdn", 0.05, 0, 512),
        sample(Some(1), "qsa_indexer", 0.20, 0, 512),
        sample(Some(1), "qsa", 0.30, 0, 512),
        sample(Some(1), "moe_routing", 0.07, 0, 512),
        sample(Some(1), "moe_compute", 0.50, 0, 512),
        sample(Some(1), "attention_hc_read", 0.01, 0, 512),
        sample(None, "lm_head", 0.04, 0, 512),
        sample(Some(1), "moe_compute", 0.10, 2048, 2048),
    ];
    let first = samples_for_chunk(&samples, 0, 512);
    let records = layer_stage_records(&first);
    assert_eq!(records.len(), 2);
    assert_eq!(records[0]["layer"], 0);
    assert_eq!(records[0]["ngram_lookup"], 0.02);
    assert_eq!(records[0]["ple_rows"], 0.03);
    assert_eq!(records[0]["gdn_chunked"], 0.40);
    assert_eq!(records[0]["gdn"], 0.05);
    assert!(records[0].get("qsa").is_none());
    assert_eq!(records[1]["layer"], 1);
    assert_eq!(records[1]["qsa_indexer"], 0.20);
    assert_eq!(records[1]["qsa"], 0.30);
    assert_eq!(records[1]["moe_routing"], 0.07);
    assert_eq!(records[1]["moe_compute"], 0.50);
    assert!(records[1].get("attention_hc_read").is_none());
    let totals = stage_totals(&first);
    assert!((totals["moe_compute"] - 0.50).abs() < f64::EPSILON);
    assert_eq!(samples_for_chunk(&samples, 2048, 2048).len(), 1);
}

#[test]
#[ignore = "requires a generated oracle or explicit real campaign pack; synchronized attribution only"]
fn flash_next_synchronized_operator_profile() {
    use crate::model::ModelConfig;
    use ax_engine_core::{NativeModelArtifacts, NativeRuntimeStatus, WeightSanitize};
    use std::path::PathBuf;

    let (artifacts, tokens) = if let Some(root) = std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK") {
        let artifacts = NativeModelArtifacts::from_dir(PathBuf::from(root)).unwrap();
        let tokens: Vec<u32> =
            serde_json::from_str(&std::env::var("AX_FLASH_NEXT_PROMPT_IDS").unwrap()).unwrap();
        (artifacts, tokens)
    } else {
        let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_ORACLE_DIR").unwrap());
        let mut manifest = ax_engine_core::convert::convert_hf_model_dir(&root).unwrap();
        manifest.weight_sanitize = WeightSanitize::HfToMlx;
        manifest.runtime_status = NativeRuntimeStatus::default();
        let fixture: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("logits.json")).unwrap()).unwrap();
        let tokens: Vec<u32> = serde_json::from_value(fixture["tokens"].clone()).unwrap();
        (
            NativeModelArtifacts::from_manifest_and_root(root, manifest).unwrap(),
            tokens,
        )
    };
    assert!((2..=128).contains(&tokens.len()));
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let initial = Qwen4ExpState::new(trunk, cfg.compile_cache_identity);
    let prefix = forward(
        trunk,
        &tokens[..tokens.len() - 1],
        &initial,
        cfg.compile_cache_identity,
        ProjectionBatchPolicy::Shared,
    )
    .unwrap();
    let tail = &tokens[tokens.len() - 1..];
    let mut records = Vec::new();
    // Each pair uses identical inputs and immutable state. The control is
    // immediately followed by an instrumented replay with warm file caches.
    for (name, input, state) in [
        ("prefill", &tokens[..tokens.len() - 1], &initial),
        ("singleton", tail, &prefix.state),
    ] {
        let control_ops_start = mlx_sys::op_count_snapshot();
        let start = Instant::now();
        let control = forward(
            trunk,
            input,
            state,
            cfg.compile_cache_identity,
            ProjectionBatchPolicy::Shared,
        )
        .unwrap();
        let control_seconds = start.elapsed().as_secs_f64();
        let control_ops = mlx_sys::op_count_take(control_ops_start);
        CAPTURE.with_borrow_mut(|capture| {
            assert!(capture.is_none());
            *capture = Some(Capture {
                layer: None,
                previous: Instant::now(),
                previous_ops: mlx_sys::op_count_snapshot(),
                samples: Vec::new(),
                paging: Vec::new(),
            });
        });
        let guard = CaptureGuard;
        let measured = forward(
            trunk,
            input,
            state,
            cfg.compile_cache_identity,
            ProjectionBatchPolicy::Shared,
        )
        .unwrap();
        let capture = CAPTURE.with_borrow_mut(Option::take).unwrap();
        drop(guard);
        assert_eq!(measured.logits.data_f32(), control.logits.data_f32());
        assert_eq!(snapshot(measured.state), snapshot(control.state));
        let mut totals = BTreeMap::new();
        for sample in &capture.samples {
            *totals.entry(sample.stage).or_insert(0.0) += sample.seconds;
        }
        records.push(serde_json::json!({
            "name": name, "tokens": input.len(), "control_seconds": control_seconds,
            "control_ops": control_ops,
            "stage_seconds": totals, "samples": capture.samples,
            "expert_paging": capture.paging,
            "logits_exact": true, "state_bytes_exact": true,
        }));
    }
    let evidence = serde_json::json!({
        "qualification": false, "method": "synchronized stage attribution with exact control replay",
        "cache_state": "warm after preceding same-input control; no OS cache purge",
        "expert_streaming": trunk.expert_stream.is_some(), "records": records,
        "peak_bytes": mlx_sys::get_peak_memory(),
    });
    if let Some(path) = std::env::var_os("AX_FLASH_NEXT_PROFILE_OUTPUT") {
        std::fs::write(path, serde_json::to_vec_pretty(&evidence).unwrap()).unwrap();
    }
    eprintln!("{evidence}");
}

#[test]
#[ignore = "requires the real campaign pack on the authorized M2 host; no qualification claim"]
fn flash_next_real_gdn_metal_control() {
    use crate::model::{ModelConfig, shared::qwen4_exp_gdn_metal::with_mode};
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let tokens: Vec<u32> =
        serde_json::from_str(&std::env::var("AX_FLASH_NEXT_PROMPT_IDS").unwrap()).unwrap();
    let expected: Vec<u32> =
        serde_json::from_str(&std::env::var("AX_FLASH_NEXT_EXPECTED_IDS").unwrap()).unwrap();
    assert!((2..=32).contains(&tokens.len()));
    assert_eq!(expected.len(), 16);
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    assert!(
        trunk.expert_stream.is_none(),
        "resident operator experiment"
    );
    let initial = Qwen4ExpState::new(trunk, cfg.compile_cache_identity);
    let (prefix, _) = with_mode(false, || {
        forward(
            trunk,
            &tokens[..tokens.len() - 1],
            &initial,
            cfg.compile_cache_identity,
            ProjectionBatchPolicy::Shared,
        )
        .unwrap()
    });
    let mut records = Vec::new();
    let mut reference_logits: Vec<Vec<f32>> = Vec::new();
    let mut reference_state = Vec::new();
    // Alternate order after an untimed compilation warmup. Compare whole
    // greedy continuations; the prefix schedule and weight handles are shared.
    let _ = with_mode(true, || {
        forward(
            trunk,
            &tokens[tokens.len() - 1..],
            &prefix.state,
            cfg.compile_cache_identity,
            ProjectionBatchPolicy::Shared,
        )
        .unwrap()
    });
    for (round, native) in [false, true, true, false, false, true]
        .into_iter()
        .enumerate()
    {
        let start = Instant::now();
        let ((ids, logits, next_state), dispatches) = with_mode(native, || {
            let mut state = prefix.state.clone();
            let mut next = tokens[tokens.len() - 1];
            let mut ids = Vec::new();
            let mut logits = Vec::new();
            for _ in 0..expected.len() {
                let output = forward(
                    trunk,
                    &[next],
                    &state,
                    cfg.compile_cache_identity,
                    ProjectionBatchPolicy::Shared,
                )
                .unwrap();
                let selected = mlx_sys::argmax(&output.logits, None);
                eval(&[&selected]);
                next = selected.data_u32()[0];
                ids.push(next);
                logits.push(output.logits.data_f32().to_vec());
                state = output.state;
            }
            (ids, logits, state)
        });
        let seconds = start.elapsed().as_secs_f64();
        let state_position = next_state.position();
        let state_bytes = snapshot(next_state);
        if round == 0 {
            reference_logits.clone_from(&logits);
            reference_state.clone_from(&state_bytes);
        }
        let state_exact = state_bytes == reference_state;
        let mut max_logit_error = 0.0_f32;
        for (&actual, &control) in logits
            .iter()
            .flatten()
            .zip(reference_logits.iter().flatten())
        {
            assert!(actual.is_finite() && control.is_finite());
            max_logit_error = max_logit_error.max((actual - control).abs());
        }
        records.push(serde_json::json!({"round": round, "native": native,
            "seconds": seconds, "tokens": ids, "expected_ids": expected,
            "native_dispatches": dispatches, "max_logit_error": max_logit_error,
            "state_position": state_position, "state_bytes_exact": state_exact, "tokens_match": ids == expected}));
        let evidence = serde_json::json!({"qualification": false,
            "method": "same-prefix resident alternating singleton continuations; logits copied to host",
            "records": records, "peak_bytes": mlx_sys::get_peak_memory()});
        if let Some(path) = std::env::var_os("AX_FLASH_NEXT_PROFILE_OUTPUT") {
            std::fs::write(path, serde_json::to_vec_pretty(&evidence).unwrap()).unwrap();
        }
        eprintln!(
            "GDN control round={round} native={native} seconds={seconds} dispatches={dispatches} max_logit_error={max_logit_error} ids={ids:?}"
        );
        assert_eq!(
            ids, expected,
            "native candidate must preserve the resident token control"
        );
        assert_eq!(dispatches > 0, native);
        assert_eq!(
            max_logit_error, 0.0,
            "elementwise fusion must preserve exact logits"
        );
        assert!(state_exact, "elementwise fusion must preserve exact state");
    }
}

struct ChunkedPrefillTiming {
    seconds: f64,
    samples: Vec<Sample>,
    paging: Vec<PagingSample>,
    chunks: Vec<(usize, usize, f64)>,
    mlx_evals: u64,
    peak_bytes: usize,
    final_logits: Vec<f32>,
    final_state: Vec<u8>,
}

fn run_chunked_prefill(
    trunk: &Qwen4ExpWeights,
    tokens: &[u32],
    owner: u64,
    chunk_size: usize,
    capture: bool,
) -> ChunkedPrefillTiming {
    let plan = chunk_ranges(tokens.len(), chunk_size)
        .into_iter()
        .map(|(start, end)| (start, end, LogitRows::All))
        .collect::<Vec<_>>();
    run_prefill_plan(trunk, tokens, owner, &plan, capture, None)
}

fn run_prefill_plan(
    trunk: &Qwen4ExpWeights,
    tokens: &[u32],
    owner: u64,
    plan: &[(usize, usize, LogitRows)],
    capture: bool,
    mut peer: Option<&mut PrefillPeer>,
) -> ChunkedPrefillTiming {
    reset_evals();
    mlx_sys::reset_peak_memory();
    let guard = if capture {
        CAPTURE.with_borrow_mut(|slot| {
            assert!(slot.is_none());
            *slot = Some(Capture {
                layer: None,
                previous: Instant::now(),
                previous_ops: mlx_sys::op_count_snapshot(),
                samples: Vec::new(),
                paging: Vec::new(),
            });
        });
        Some(CaptureGuard)
    } else {
        None
    };
    let mut state = Qwen4ExpState::new(trunk, owner);
    let wall = Instant::now();
    let mut chunk_times = Vec::new();
    let mut final_logits = None;
    for &(offset, end, rows) in plan {
        assert_eq!(state.position(), offset);
        let chunk_start = Instant::now();
        let forward_tokens = &tokens[offset..end];
        let output = if let Some(peer) = peer.as_deref_mut()
            && matches!((offset, forward_tokens.len()), (0, 512) | (7680, 511))
        {
            peer.interleave(trunk, forward_tokens, &state, owner)
        } else {
            forward_with_rows(
                trunk,
                forward_tokens,
                &state,
                owner,
                ProjectionBatchPolicy::Shared,
                rows,
            )
        }
        .unwrap();
        state = output.state;
        if end == tokens.len() {
            assert_ne!(rows, LogitRows::Skip);
            final_logits = Some(output.logits);
        } else {
            drop(output.logits);
        }
        chunk_times.push((offset, end - offset, chunk_start.elapsed().as_secs_f64()));
    }
    let seconds = wall.elapsed().as_secs_f64();
    let (samples, paging) = if capture {
        let captured = CAPTURE.with_borrow_mut(Option::take).unwrap();
        (captured.samples, captured.paging)
    } else {
        (Vec::new(), Vec::new())
    };
    drop(guard);
    let mlx_evals = evals();
    let peak_bytes = mlx_sys::get_peak_memory();
    // Host copies and serialization belong outside the measured forward and
    // capture scope. These controls cover the final chunk and complete state.
    let final_logits = final_logits.unwrap().data_f32().to_vec();
    let final_state = snapshot(state);
    ChunkedPrefillTiming {
        seconds,
        samples,
        paging,
        chunks: chunk_times,
        mlx_evals,
        peak_bytes,
        final_logits,
        final_state,
    }
}

fn physical_split_prefill_plan(prompt_len: usize) -> Vec<(usize, usize, LogitRows)> {
    const LOGICAL_WIDTH: usize = 2048;
    const FORWARD_WIDTH: usize = 512;
    assert!(prompt_len > 0 && prompt_len.is_multiple_of(LOGICAL_WIDTH));
    (0..prompt_len)
        .step_by(LOGICAL_WIDTH)
        .flat_map(|start| {
            let end = start + LOGICAL_WIDTH;
            chunk_ranges(LOGICAL_WIDTH - 1, FORWARD_WIDTH)
                .into_iter()
                .map(move |(from, to)| (start + from, start + to, LogitRows::Skip))
                .chain(std::iter::once((
                    end - 1,
                    end,
                    if end == prompt_len {
                        LogitRows::Last
                    } else {
                        LogitRows::Skip
                    },
                )))
        })
        .collect()
}

struct PrefillPeer {
    owner: u64,
    state: Qwen4ExpState,
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
    cuts: Vec<PrefillPeerCut>,
}

#[derive(serde::Serialize)]
struct PrefillPeerCut {
    offset: usize,
    width: usize,
    layers: usize,
    advance_seconds: f64,
    peer_seconds: f64,
}

impl PrefillPeer {
    fn forward(&mut self, weights: &Qwen4ExpWeights, input: &[u32]) -> Result<(), String> {
        let output = forward_with_rows(
            weights,
            input,
            &self.state,
            self.owner,
            ProjectionBatchPolicy::Shared,
            LogitRows::Last,
        )?;
        let selected = mlx_sys::argmax(&output.logits, None);
        mlx_sys::try_eval(&[&selected]).map_err(|error| error.to_string())?;
        self.tokens.push(selected.data_u32()[0]);
        self.logits.push(output.logits.data_f32().to_vec());
        self.state = output.state;
        Ok(())
    }

    fn decode(&mut self, weights: &Qwen4ExpWeights) -> Result<(), String> {
        self.forward(weights, &[*self.tokens.last().unwrap()])
    }

    fn interleave(
        &mut self,
        weights: &Qwen4ExpWeights,
        tokens: &[u32],
        state: &Qwen4ExpState,
        owner: u64,
    ) -> Result<Qwen4ExpOutput, String> {
        let prepare = || {
            PreparedForward::new(
                weights,
                Cow::Owned(tokens.to_vec()),
                prepare_text_hidden(weights, tokens, state, owner)?,
                state,
                owner,
                ProjectionBatchPolicy::Shared,
                ProjectionBatchPolicy::Shared,
                LogitRows::Skip,
            )
        };
        let budget = NonZeroUsize::new(8);
        let offset = state.position();
        if offset == 0 {
            let before = snapshot(state.clone());
            let ForwardAdvance::Pending(aborted) = prepare()?.advance(weights, owner, budget)?
            else {
                return Err("expected a suspended cache-only forward".into());
            };
            assert!(
                aborted
                    .advance(weights, owner.wrapping_add(1), budget)
                    .is_err()
            );
            assert!(
                before == snapshot(state.clone()),
                "aborted forward changed the original cache"
            );
        }
        let mut staged = prepare()?;
        loop {
            let started = Instant::now();
            let pending = match staged.advance(weights, owner, budget)? {
                ForwardAdvance::Complete(output) => return Ok(output),
                ForwardAdvance::Pending(pending) => pending,
            };
            assert_eq!(pending.next.position(), offset);
            let advance_seconds = started.elapsed().as_secs_f64();
            let started = Instant::now();
            self.decode(weights)?;
            self.cuts.push(PrefillPeerCut {
                offset,
                width: tokens.len(),
                layers: pending.layers_completed,
                advance_seconds,
                peer_seconds: started.elapsed().as_secs_f64(),
            });
            staged = pending;
        }
    }
}

#[test]
#[ignore = "requires the resident pinned Flash Next pack; test-only interleaving"]
fn flash_next_fixed_prefill_layer_peer_keeps_both_states() {
    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let artifacts = ax_engine_core::NativeModelArtifacts::from_dir(root).unwrap();
    let model = crate::model::ModelConfig::from_manifest(artifacts.manifest());
    let tokens = profile_prompt_ids(artifacts.manifest().vocab_size);
    assert_eq!(tokens.len(), 8192);
    let plan = physical_split_prefill_plan(tokens.len());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    assert!(trunk.expert_stream.is_none());
    assert_eq!(trunk.layers.len(), 48);
    let owner = model.compile_cache_identity;
    let peer_owner = owner.wrapping_add(1);
    let make_peer = || {
        let mut peer = PrefillPeer {
            owner: peer_owner,
            state: Qwen4ExpState::new(trunk, peer_owner),
            tokens: Vec::new(),
            logits: Vec::new(),
            cuts: Vec::new(),
        };
        peer.forward(trunk, &tokens[8192 - 69..]).unwrap();
        peer
    };
    let mut solo_peer = make_peer();
    for _ in 0..10 {
        solo_peer.decode(trunk).unwrap();
    }
    let solo_prefill = run_prefill_plan(trunk, &tokens, owner, &plan, false, None);
    let mut shared_peer = make_peer();
    let shared_prefill =
        run_prefill_plan(trunk, &tokens, owner, &plan, false, Some(&mut shared_peer));

    let expected_cuts = [(0, 512), (7680, 511)]
        .into_iter()
        .flat_map(|(offset, width)| {
            (8..48)
                .step_by(8)
                .map(move |layers| (offset, width, layers))
        });
    assert!(
        shared_peer
            .cuts
            .iter()
            .map(|cut| (cut.offset, cut.width, cut.layers))
            .eq(expected_cuts)
    );
    assert_eq!(shared_peer.tokens, solo_peer.tokens);
    let exact = |left: &[f32], right: &[f32]| {
        left.len() == right.len()
            && left
                .iter()
                .zip(right)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits())
    };
    assert_eq!(shared_peer.logits.len(), solo_peer.logits.len());
    assert!(
        shared_peer
            .logits
            .iter()
            .zip(&solo_peer.logits)
            .all(|(a, b)| exact(a, b))
    );
    assert!(exact(
        &shared_prefill.final_logits,
        &solo_prefill.final_logits
    ));
    let peer_state = snapshot(shared_peer.state);
    assert!(
        peer_state == snapshot(solo_peer.state),
        "peer state changed"
    );
    assert!(
        shared_prefill.final_state == solo_prefill.final_state,
        "prefill state changed"
    );
    assert_eq!(solo_prefill.final_logits.len(), model.vocab_size as usize);
    let evidence = serde_json::json!({
        "schema": "ax-engine.flash-next.prefill-transaction.v1",
        "qualification": false,
        "aborted_forward_preserves_original_state": true,
        "peer_prompt_tokens": 69,
        "peer_outputs": shared_peer.tokens,
        "cuts": shared_peer.cuts,
        "long_widths": plan.iter().map(|(start, end, _)| end - start).collect::<Vec<_>>(),
        "both_states_and_logits_exact": true,
        "peer_state_sha256": format!("{:x}", Sha256::digest(&peer_state)),
        "long_state_sha256": format!("{:x}", Sha256::digest(&shared_prefill.final_state)),
        "solo_chunks": solo_prefill.chunks,
        "interleaved_chunks": shared_prefill.chunks,
        "solo_peak_bytes": solo_prefill.peak_bytes,
        "interleaved_peak_bytes": shared_prefill.peak_bytes,
    });
    let output = std::env::var_os("AX_FLASH_NEXT_PROFILE_OUTPUT").unwrap();
    std::fs::write(output, serde_json::to_vec_pretty(&evidence).unwrap()).unwrap();
}

#[test]
fn physical_split_profile_uses_all_production_cut_boundaries() {
    let plan = physical_split_prefill_plan(8192);
    assert_eq!(
        plan.iter()
            .map(|(start, end, _)| end - start)
            .collect::<Vec<_>>(),
        [512, 512, 512, 511, 1].repeat(4)
    );
    let (sample, cache) = plan.split_last().unwrap();
    assert_eq!(*sample, (8191, 8192, LogitRows::Last));
    assert!(cache.iter().all(|&(_, _, rows)| rows == LogitRows::Skip));
}

#[test]
#[ignore = "requires the pinned resident Flash Next pack"]
fn flash_next_paired_gather_prefill_exactness_and_timing() {
    use crate::model::shared::qwen4_exp_attention_gather::with_paired_gather;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let artifacts = ax_engine_core::NativeModelArtifacts::from_dir(root).unwrap();
    let cfg = crate::model::ModelConfig::from_manifest(artifacts.manifest());
    let tokens = profile_prompt_ids(artifacts.manifest().vocab_size);
    assert_eq!(tokens.len(), 8192);
    let plan = physical_split_prefill_plan(tokens.len());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    assert!(trunk.expert_stream.is_none());
    let run = |paired| {
        with_paired_gather(paired, || {
            run_prefill_plan(
                trunk,
                &tokens,
                cfg.compile_cache_identity,
                &plan,
                false,
                None,
            )
        })
    };
    let (baseline, stock_dispatches) = run(false);
    assert_eq!(stock_dispatches, 0);
    let mut arms = Vec::new();
    for (arm, enabled) in [true, true, false, false, true].into_iter().enumerate() {
        let (actual, dispatches) = run(enabled);
        assert_eq!(dispatches > 0, enabled);
        assert_eq!(actual.final_logits.len(), baseline.final_logits.len());
        assert!(
            actual
                .final_logits
                .iter()
                .zip(&baseline.final_logits)
                .all(|(actual, expected)| actual.to_bits() == expected.to_bits())
        );
        assert!(actual.final_state == baseline.final_state);
        if arm == 0 {
            continue;
        }
        arms.push(serde_json::json!({
            "paired": enabled,
            "paired_dispatches": dispatches,
            "seconds": actual.seconds,
            "chunks": actual.chunks,
            "peak_bytes": actual.peak_bytes,
        }));
    }
    let evidence = serde_json::json!({
        "scope": "Resident 8192-token physical split prefill; model forwards only",
        "qualification": false,
        "final_state_and_logits_exact": true,
        "arms": arms,
    });
    let output = std::env::var_os("AX_FLASH_NEXT_PROFILE_OUTPUT").unwrap();
    std::fs::write(output, serde_json::to_vec_pretty(&evidence).unwrap()).unwrap();
}

#[test]
#[ignore = "requires the pinned resident Flash Next pack; synchronized attribution only"]
fn flash_next_physical_split_prefill_stage_profile() {
    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let artifacts = ax_engine_core::NativeModelArtifacts::from_dir(root).unwrap();
    let cfg = crate::model::ModelConfig::from_manifest(artifacts.manifest());
    let tokens = profile_prompt_ids(artifacts.manifest().vocab_size);
    assert_eq!(tokens.len(), 8192);
    let plan = physical_split_prefill_plan(tokens.len());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    assert!(trunk.expert_stream.is_none());
    let control = run_prefill_plan(
        trunk,
        &tokens,
        cfg.compile_cache_identity,
        &plan,
        false,
        None,
    );
    let traced = run_prefill_plan(
        trunk,
        &tokens,
        cfg.compile_cache_identity,
        &plan,
        true,
        None,
    );
    assert_eq!(control.final_logits.len(), cfg.vocab_size as usize);
    assert_eq!(traced.final_logits.len(), control.final_logits.len());
    assert!(
        control
            .final_logits
            .iter()
            .zip(&traced.final_logits)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert!(control.final_state == traced.final_state);
    assert_eq!(control.chunks.len(), plan.len());
    assert_eq!(traced.chunks.len(), plan.len());
    let last_layer = trunk.layers.len().checked_sub(1).unwrap();
    let chunks = plan
        .iter()
        .zip(control.chunks.iter().zip(&traced.chunks))
        .map(
            |(
                &(start, end, rows),
                (&(offset, len, untraced), &(traced_offset, traced_len, traced_wall)),
            )| {
                assert_eq!((start, end - start), (offset, len));
                assert_eq!((offset, len), (traced_offset, traced_len));
                let samples = samples_for_chunk(&traced.samples, offset, len);
                assert!(!samples.is_empty());
                let terminal = samples
                    .iter()
                    .filter(|sample| {
                        sample.layer == Some(last_layer)
                            && matches!(
                                sample.stage,
                                "attention_hc_write"
                                    | "mlp_hc_read"
                                    | "moe_routing"
                                    | "moe_compute"
                                    | "mlp_hc_write"
                                    | "final_mixer"
                            )
                    })
                    .map(|sample| sample.seconds)
                    .sum::<f64>();
                serde_json::json!({
                    "offset": offset, "tokens": len, "cache_only": rows == LogitRows::Skip,
                    "wall_seconds": untraced, "traced_wall_seconds": traced_wall,
                    "stages": stage_totals(&samples), "terminal_stateless_stages_seconds": terminal,
                })
            },
        )
        .collect::<Vec<_>>();
    let evidence = serde_json::json!({
        "scope": "Resident fixed-width trunk; synchronized stage attribution only",
        "state_and_final_logits_exact": true,
        "control_seconds": control.seconds, "traced_seconds": traced.seconds,
        "control_peak_bytes": control.peak_bytes, "traced_peak_bytes": traced.peak_bytes,
        "traced_stages": stage_totals(&traced.samples), "chunks": chunks,
    });
    let output = std::env::var_os("AX_FLASH_NEXT_PROFILE_OUTPUT").unwrap();
    std::fs::write(output, serde_json::to_vec_pretty(&evidence).unwrap()).unwrap();
}

#[test]
#[ignore = "requires the real campaign pack on the authorized M2 host; synchronized attribution only"]
fn flash_next_prefill_stage_profile() {
    use crate::model::ModelConfig;
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let vocab = artifacts.manifest().vocab_size;
    let tokens = profile_prompt_ids(vocab);
    let chunk_size = env_usize("AX_FLASH_NEXT_PREFILL_CHUNK_SIZE")
        .unwrap_or(crate::generate::DEFAULT_PREFILL_CHUNK);
    assert!(chunk_size >= 1, "prefill chunk size must be positive");
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let owner = cfg.compile_cache_identity;
    // Tests keep the tensor-unit QSA kernel off. `AX_FLASH_NEXT_PROFILE_TENSOR_UNIT=1`
    // profiles the serving default of a Neural Accelerator host.
    let tensor_unit = env_usize("AX_FLASH_NEXT_PROFILE_TENSOR_UNIT") == Some(1);
    assert!(
        !tensor_unit
            || crate::model::shared::qwen4_exp_attention_indexed::tensor_unit_kernel_verified(),
        "AX_FLASH_NEXT_PROFILE_TENSOR_UNIT needs a host where the kernel passes its self-test"
    );
    let run = |synchronized: bool| {
        let action = || run_chunked_prefill(trunk, &tokens, owner, chunk_size, synchronized);
        if tensor_unit {
            crate::model::shared::qwen4_exp_attention_indexed::with_tensor_unit_attention(
                true, action,
            )
        } else {
            action()
        }
    };
    let unsync = run(false);
    let sync = run(true);
    assert!(
        sync.final_logits == unsync.final_logits,
        "synchronized prefill changed final chunk logits"
    );
    assert!(
        sync.final_state == unsync.final_state,
        "synchronized prefill changed final serialized state"
    );
    let mut synchronized_chunks = Vec::new();
    for (index, &(offset, len, seconds)) in sync.chunks.iter().enumerate() {
        let chunk_samples = samples_for_chunk(&sync.samples, offset, len);
        synchronized_chunks.push(chunk_json(index, offset, len, seconds, &chunk_samples));
    }
    let unsynchronized_chunks: Vec<serde_json::Value> = unsync
        .chunks
        .iter()
        .enumerate()
        .map(|(index, &(offset, len, seconds))| {
            serde_json::json!({
                "index": index,
                "offset": offset,
                "tokens": len,
                "seconds": seconds,
            })
        })
        .collect();
    let ratio = if unsync.seconds > 0.0 {
        Some(sync.seconds / unsync.seconds)
    } else {
        None
    };
    let evidence = serde_json::json!({
        "qualification": false,
        "method": "chunked prefill synchronized stage attribution with unsynchronized wall-clock control",
        "cache_state": "unsynchronized control first in this process; synchronized replay after that control; no OS cache purge",
        "expert_streaming": trunk.expert_stream.is_some(),
        "final_chunk_logits_exact": true,
        "final_state_bytes_exact": true,
        "correctness_scope": "final chunk logits and complete final serialized state; not intermediate chunk logits",
        "host_control_capture": "outside forward timing and MLX counters; control host buffers retained during synchronized replay",
        "prompt_tokens": tokens.len(),
        "chunk_size": chunk_size,
        "tensor_unit_attention": tensor_unit,
        "chunk_schedule": chunk_ranges(tokens.len(), chunk_size),
        "unsynchronized": {
            "seconds": unsync.seconds,
            "peak_bytes": unsync.peak_bytes,
            "mlx_evals": unsync.mlx_evals,
            "chunks": unsynchronized_chunks,
        },
        "synchronized": {
            "seconds": sync.seconds,
            "peak_bytes": sync.peak_bytes,
            "mlx_evals": sync.mlx_evals,
            "stage_seconds": stage_totals(&sync.samples),
            "layer_stage_seconds": layer_stage_records(&sync.samples),
            "expert_paging": sync.paging,
            "chunks": synchronized_chunks,
        },
        "sync_unsync_ratio": ratio,
        "peak_bytes": sync.peak_bytes.max(unsync.peak_bytes),
    });
    if let Some(path) = std::env::var_os("AX_FLASH_NEXT_PROFILE_OUTPUT") {
        std::fs::write(path, serde_json::to_vec_pretty(&evidence).unwrap()).unwrap();
    }
    eprintln!("{evidence}");
}

/// Warm prefill wall time by prompt length, one chunk each, with the last
/// row's logits only (what a served request computes). The first run of a
/// length pays its kernel and closure compiles, so it is reported apart from
/// the best of the following runs. `AX_FLASH_NEXT_SCAN_ROWS` lists the prefix
/// lengths taken from the prompt ids.
#[test]
#[ignore = "requires AX_FLASH_NEXT_PROFILE_PACK and AX_FLASH_NEXT_PROMPT_IDS(_FILE); timing only"]
fn flash_next_prefill_latency_scan() {
    use crate::model::ModelConfig;
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let tokens = profile_prompt_ids(artifacts.manifest().vocab_size);
    let lengths = parse_usize_csv(&std::env::var("AX_FLASH_NEXT_SCAN_ROWS").unwrap());
    let repeats = env_usize("AX_FLASH_NEXT_SCAN_REPEATS").unwrap_or(4).max(2);
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let owner = cfg.compile_cache_identity;
    let mut records = Vec::new();
    // `AX_FLASH_NEXT_SCAN_PREFIX` rows are prefilled first, untimed, in
    // forwards of at most 2,048 rows, so the scan times a forward that
    // continues a context of that length.
    let prefix = env_usize("AX_FLASH_NEXT_SCAN_PREFIX").unwrap_or(0);
    let mut context = Qwen4ExpState::new(trunk, owner);
    for chunk in tokens[..prefix].chunks(2048) {
        let output = forward_with_rows(
            trunk,
            chunk,
            &context,
            owner,
            ProjectionBatchPolicy::Shared,
            LogitRows::Skip,
        )
        .unwrap();
        mlx_sys::try_eval(&output.state.arrays()).unwrap();
        context = output.state;
    }
    for &len in &lengths {
        assert!(
            (1..=tokens.len() - prefix).contains(&len),
            "scan length {len}"
        );
        // The state is not serialized here: a run with a skipped stage has
        // no complete state to serialize.
        let seconds: Vec<f64> = (0..repeats)
            .map(|_| {
                let state = context.clone();
                let start = Instant::now();
                let output = forward_with_rows(
                    trunk,
                    &tokens[prefix..prefix + len],
                    &state,
                    owner,
                    ProjectionBatchPolicy::Shared,
                    LogitRows::Last,
                )
                .unwrap();
                mlx_sys::try_eval(&[&output.logits]).unwrap();
                start.elapsed().as_secs_f64()
            })
            .collect();
        let warm = seconds[1..].iter().copied().fold(f64::INFINITY, f64::min);
        eprintln!(
            "prefill_scan tokens={len} first_ms={:.1} warm_ms={warm_ms:.1} ms_per_token={:.3}",
            seconds[0] * 1e3,
            warm * 1e3 / len as f64,
            warm_ms = warm * 1e3,
        );
        records
            .push(serde_json::json!({ "tokens": len, "seconds": seconds, "warm_seconds": warm }));
    }
    if let Some(path) = std::env::var_os("AX_FLASH_NEXT_PROFILE_OUTPUT") {
        std::fs::write(path, serde_json::to_vec_pretty(&records).unwrap()).unwrap();
    }
}

#[test]
#[ignore = "requires the real campaign pack on the authorized M2 host"]
fn flash_next_last_row_logits_match_the_full_projection() {
    use crate::model::ModelConfig;
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let vocab = artifacts.manifest().vocab_size;
    let tokens = profile_prompt_ids(vocab);
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let owner = cfg.compile_cache_identity;
    let initial = Qwen4ExpState::new(trunk, owner);
    let run = |rows| {
        forward_with_rows(
            trunk,
            &tokens,
            &initial,
            owner,
            ProjectionBatchPolicy::Shared,
            rows,
        )
        .unwrap()
    };
    let all = run(LogitRows::All);
    let last = run(LogitRows::Last);
    let skip = run(LogitRows::Skip);
    let n = tokens.len() as i32;
    assert_eq!(last.logits.shape(), [1, vocab as i32]);
    let full_last = mlx_sys::slice(&all.logits, &[n - 1, 0], &[n, vocab as i32], &[1, 1], None);
    mlx_sys::eval(&[&full_last, &last.logits]);
    let (a, b) = (full_last.data_f32(), last.logits.data_f32());
    let max_abs = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let argmax = |values: &[f32]| {
        values
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .map(|(index, _)| index)
    };
    eprintln!(
        "last-row vs full-projection logits: max_abs={max_abs} argmax {:?}/{:?}",
        argmax(a),
        argmax(b)
    );
    assert_eq!(
        argmax(a),
        argmax(b),
        "last-row logits changed the greedy token"
    );
    assert!(max_abs < 0.5, "last-row logits drifted by {max_abs}");
    // The skipped projection must leave the recurrent state and hidden untouched.
    let as_f32 = |value: &MlxArray| astype(value, MlxDtype::Float32, None);
    let (skip_hidden, all_hidden) = (as_f32(&skip.hidden), as_f32(&all.hidden));
    mlx_sys::eval(&[&skip_hidden, &all_hidden]);
    assert_eq!(skip_hidden.data_f32(), all_hidden.data_f32());
    assert!(
        snapshot(skip.state) == snapshot(all.state),
        "skipping the LM head changed the state"
    );
}

/// The attention path the real-pack comparisons below run against the padded
/// sub-batches ("gathered" arm). `AX_FLASH_NEXT_DRIFT_CANDIDATE=masked_dense`
/// selects masked dense prefill attention; unset, the indexed kernel.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CandidateArm {
    Indexed,
    MaskedDense,
}

#[cfg(test)]
impl CandidateArm {
    fn from_env() -> Self {
        match std::env::var("AX_FLASH_NEXT_DRIFT_CANDIDATE").as_deref() {
            Ok("masked_dense") => Self::MaskedDense,
            Ok("indexed") | Err(_) => Self::Indexed,
            Ok(other) => panic!("unknown AX_FLASH_NEXT_DRIFT_CANDIDATE {other:?}"),
        }
    }

    /// Run `action` on the candidate path, or on the padded sub-batches with
    /// both candidates off.
    fn with<T>(self, candidate: bool, action: impl FnOnce() -> T) -> T {
        use crate::model::shared::qwen4_exp_attention::with_masked_dense;
        use crate::model::shared::qwen4_exp_attention_indexed::with_indexed_attention;

        with_indexed_attention(candidate && self == Self::Indexed, || {
            with_masked_dense(candidate && self == Self::MaskedDense, action)
        })
    }

    /// Calls this thread has made on the candidate path.
    fn dispatches(self) -> u64 {
        match self {
            Self::Indexed => crate::model::shared::qwen4_exp_attention_indexed::dispatch_count(),
            Self::MaskedDense => {
                crate::model::shared::qwen4_exp_attention::masked_dense_calls_for_test()
            }
        }
    }
}

/// Greedy identity of the candidate QSA prefill arm ([`CandidateArm`], the
/// indexed kernel by default) against the gathered arm on the real pack.
///
/// The indexed kernel is not bit-identical to fused SDPA (different reduction
/// order and online rescaling), so the contract is behavioural: the same
/// prompt must produce the same greedy token ids, decoded from each arm's own
/// state, and the same generated text. Logit deltas are reported instead of
/// asserted.
///
/// `AX_FLASH_NEXT_INDEXED_PROMPT_TOKENS` (default 2048) selects how much of the
/// fixture prompt to prefill and `AX_FLASH_NEXT_INDEXED_DECODE_TOKENS`
/// (default 32) how many tokens to generate greedily. Prefill runs in 1024-token
/// chunks, the schedule the server uses.
#[test]
#[ignore = "requires AX_FLASH_NEXT_PROFILE_PACK and AX_FLASH_NEXT_PROMPT_IDS"]
fn flash_next_indexed_prefill_keeps_greedy_tokens_on_real_pack() {
    use crate::model::ModelConfig;
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let tokens: Vec<u32> =
        serde_json::from_str(&std::env::var("AX_FLASH_NEXT_PROMPT_IDS").unwrap()).unwrap();
    // Default to the whole fixture prompt and the 256 greedy tokens the
    // acceptance contract names, so a bare run needs no numeric tuning.
    let prompt_len = env_usize("AX_FLASH_NEXT_INDEXED_PROMPT_TOKENS")
        .unwrap_or(tokens.len())
        .min(tokens.len());
    let decode_steps = env_usize("AX_FLASH_NEXT_INDEXED_DECODE_TOKENS").unwrap_or(256);
    assert!(prompt_len >= 1024, "the prompt needs at least one chunk");

    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let vocab = artifacts.manifest().vocab_size as usize;
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let owner = cfg.compile_cache_identity;

    // Last position's logits, the ones greedy sampling reads.
    let last_logits = |array: &MlxArray| -> Vec<f32> {
        let logits = astype(array, MlxDtype::Float32, None);
        eval(&[&logits]);
        let data = logits.data_f32();
        data[data.len() - vocab..].to_vec()
    };
    let argmax = |logits: &[f32]| -> u32 {
        let mut best = 0usize;
        for (index, value) in logits.iter().enumerate() {
            if value > &logits[best] {
                best = index;
            }
        }
        best as u32
    };

    struct Arm {
        /// Logits at the end of prefill: the only place the two arms can
        /// disagree before decode amplifies rounding.
        prefill: Vec<f32>,
        boundary: Vec<f32>,
        ids: Vec<u32>,
        state: Vec<u8>,
    }
    let candidate = CandidateArm::from_env();
    let run = |indexed: bool| -> Arm {
        candidate.with(indexed, || {
            let mut state = Qwen4ExpState::new(trunk, owner);
            let mut logits = None;
            for (offset, end) in chunk_ranges(prompt_len, 1024) {
                let output = forward(
                    trunk,
                    &tokens[offset..end],
                    &state,
                    owner,
                    ProjectionBatchPolicy::Shared,
                )
                .unwrap();
                state = output.state;
                logits = Some(output.logits);
            }
            let prefill = last_logits(&logits.expect("prefill logits"));
            let mut boundary = prefill.clone();
            let mut ids = Vec::new();
            for _ in 0..decode_steps {
                let id = argmax(&boundary);
                ids.push(id);
                let output =
                    forward(trunk, &[id], &state, owner, ProjectionBatchPolicy::Shared).unwrap();
                state = output.state;
                boundary = last_logits(&output.logits);
            }
            Arm {
                prefill,
                boundary,
                ids,
                state: snapshot(state),
            }
        })
    };

    let gathered = run(false);
    let indexed = run(true);
    assert_eq!(
        gathered.ids.len(),
        decode_steps,
        "greedy decode produced the wrong token count"
    );
    let first_mismatch = gathered
        .ids
        .iter()
        .zip(&indexed.ids)
        .position(|(a, b)| a != b);
    let prefill_delta = gathered
        .prefill
        .iter()
        .zip(&indexed.prefill)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_logit_delta = gathered
        .boundary
        .iter()
        .zip(&indexed.boundary)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let top = |logits: &[f32]| -> (usize, f32, f32) {
        let mut best = 0usize;
        for (index, value) in logits.iter().enumerate() {
            if value > &logits[best] {
                best = index;
            }
        }
        let mut second = f32::NEG_INFINITY;
        for (index, value) in logits.iter().enumerate() {
            if index != best && *value > second {
                second = *value;
            }
        }
        (best, logits[best], logits[best] - second)
    };
    let (gbest, gval, gmargin) = top(&gathered.boundary);
    let (ibest, ival, imargin) = top(&indexed.boundary);
    eprintln!(
        "INDEXED_GREEDY candidate={candidate:?} prompt_tokens={prompt_len} decode_steps={decode_steps} ids_equal={} state_bytes_equal={} prefill_logit_delta={prefill_delta:.6} final_logit_delta={max_logit_delta:.6} gathered_top={gbest}:{gval:.6}(+{gmargin:.6}) indexed_top={ibest}:{ival:.6}(+{imargin:.6})",
        first_mismatch.is_none(),
        gathered.state == indexed.state,
    );
    assert!(
        first_mismatch.is_none(),
        "indexed prefill changed greedy token {first_mismatch:?} (max logit delta {max_logit_delta:.6})"
    );
    // Identical ids are identical text: this crate has no tokenizer (it lives
    // in ax-engine-sdk), and decoding is a pure function of the id sequence.
}

/// Per-layer, per-chunk drift of the indexed QSA prefill arm against the
/// gathered arm on the real pack.
///
/// This is the diagnosis for a failing greedy identity check: both arms run the
/// same prompt chunk by chunk on their own request state, every QSA layer's
/// attention output is captured at the `qsa_d_attend` boundary, and the two
/// arms are compared element by element. The report names the layer, chunk,
/// query, head and dim where the arms first diverge and where they differ most,
/// plus the last-row logits per chunk and the greedy continuation.
///
/// A wrong selected block, tail, GQA mapping, mask or segment boundary moves
/// whole query rows by O(1); a different accumulation order moves every row by
/// a rounding step. So the tripwire is the *first* layer that differs: no row
/// may move by more than 1e-2 on average, and no element by more than
/// `ATTENTION_DRIFT_CEILING`. Later layers only amplify that first difference
/// and are reported, not gated.
///
/// A chunk both arms attend with the gathered path is the harness control: it
/// must be bit-identical, which proves the capture itself adds no noise.
///
/// `AX_FLASH_NEXT_INDEXED_REQUIRE_IDENTICAL=1` turns the diagnosis into the
/// acceptance gate: every attention element and every greedy token must match.
#[test]
#[ignore = "requires AX_FLASH_NEXT_PROFILE_PACK and AX_FLASH_NEXT_PROMPT_IDS(_FILE)"]
fn flash_next_indexed_prefill_attention_drift_on_real_pack() {
    use crate::model::ModelConfig;
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    /// One bf16 rounding step is 2^-8 relative, so two reduction orders can
    /// only disagree by about that much; anything far above it came from
    /// reading different rows. The ceiling covers one step up to a magnitude
    /// of 4; a larger element may move by one step of its own.
    const ATTENTION_DRIFT_CEILING: f32 = 2e-2;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let vocab = artifacts.manifest().vocab_size;
    let tokens = profile_prompt_ids(vocab);
    assert!(
        tokens.len() > 1024,
        "the drift test needs a multi-chunk prompt"
    );
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let owner = cfg.compile_cache_identity;
    let chunk_size = env_usize("AX_FLASH_NEXT_INDEXED_CHUNK_SIZE")
        .unwrap_or(crate::generate::DEFAULT_PREFILL_CHUNK);
    let decode_steps = env_usize("AX_FLASH_NEXT_INDEXED_DECODE_TOKENS").unwrap_or(256);
    let require_identical =
        std::env::var("AX_FLASH_NEXT_INDEXED_REQUIRE_IDENTICAL").is_ok_and(|value| value == "1");

    // Only the last row's logits are read, and both arms use the same
    // projection mode, so the comparison stays exact while a full
    // multi-thousand-row projection (gigabytes per chunk) is avoided.
    let last_logits = |array: &MlxArray| -> Vec<f32> {
        let logits = astype(array, MlxDtype::Float32, None);
        eval(&[&logits]);
        let data = logits.data_f32();
        data[data.len() - vocab as usize..].to_vec()
    };
    let argmax = |logits: &[f32]| -> usize {
        let mut best = 0usize;
        for (index, value) in logits.iter().enumerate() {
            if value > &logits[best] {
                best = index;
            }
        }
        best
    };
    // Distance from the winning logit to the runner-up: how much drift a
    // flipped argmax had to cross.
    let margin = |logits: &[f32], best: usize| -> f32 {
        let mut second = f32::NEG_INFINITY;
        for (index, value) in logits.iter().enumerate() {
            if index != best && *value > second {
                second = *value;
            }
        }
        logits[best] - second
    };

    struct Drift {
        layer: Option<usize>,
        chunk_offset: usize,
        shape: Vec<i32>,
        elements: usize,
        differing: usize,
        first: Option<(usize, f32, f32)>,
        /// Largest absolute difference and the element that carries it.
        max_abs: f32,
        max_abs_at: Option<(usize, f32, f32)>,
        /// Largest difference in bf16 steps at the element's own magnitude,
        /// with the multiple and the element. Informational: it is ill
        /// conditioned near zero, where the step shrinks with the value.
        max_ulp: f32,
        max_ulp_at: Option<(usize, f32, f32, f32)>,
        over_one_ulp: usize,
        over_eight_ulp: usize,
        over_64_ulp: usize,
        /// Mean absolute difference per query row, and how many query rows a
        /// wrong block, tail or head group would have pushed above 1e-2: such
        /// a bug moves a whole row, rounding moves every row a little.
        max_query_mean: f64,
        queries_mean_over_1e_2: usize,
    }

    // `[batch, heads, queries, head_dim]` flat index -> (query, head, dim).
    let coordinates = |shape: &[i32], index: usize| -> (usize, usize, usize) {
        assert_eq!(shape.len(), 4, "attention output rank");
        let (heads, queries, dim) = (shape[1] as usize, shape[2] as usize, shape[3] as usize);
        (
            (index / (heads * dim)) % queries,
            (index / dim) % heads,
            index % dim,
        )
    };

    // Both arms store bf16, so this is the smallest step either one can
    // represent at `value`: eight significant bits, spacing 2^(exponent - 7).
    let bf16_step = |value: f32| -> f32 {
        let magnitude = value.abs();
        if !magnitude.is_finite() || magnitude < f32::MIN_POSITIVE {
            return f32::MIN_POSITIVE;
        }
        let exponent = ((magnitude.to_bits() >> 23) & 0xff) as i32 - 127;
        2f32.powi(exponent - 7)
    };

    let drift = |gathered: &AttentionSample, indexed: &AttentionSample| -> Drift {
        assert_eq!(gathered.shape, indexed.shape, "attention output shape");
        assert_eq!(
            gathered.values.len(),
            indexed.values.len(),
            "attention output size"
        );
        let shape = gathered.shape.clone();
        let (heads, queries, dim) = (
            shape[1].max(0) as usize,
            shape[2].max(0) as usize,
            shape[3].max(0) as usize,
        );
        let row = heads.saturating_mul(dim).max(1);
        let mut row_abs = vec![0.0f64; queries.max(1)];
        let mut differing = 0usize;
        let mut first = None;
        let mut max_abs = 0.0f32;
        let mut max_abs_at = None;
        let mut max_ulp = 0.0f32;
        let mut max_ulp_at = None;
        let (mut over_one_ulp, mut over_eight_ulp, mut over_64_ulp) = (0usize, 0usize, 0usize);
        for (index, (&a, &b)) in gathered.values.iter().zip(&indexed.values).enumerate() {
            if a.to_bits() == b.to_bits() {
                continue;
            }
            let abs = (a - b).abs();
            let ulps = abs / bf16_step(a.abs().max(b.abs()));
            differing += 1;
            if first.is_none() {
                first = Some((index, a, b));
            }
            // Compare against the running metric, never against a value from
            // the element: a previous version compared `abs` with the gathered
            // value and silently kept the first differing element.
            if abs > max_abs {
                max_abs = abs;
                max_abs_at = Some((index, a, b));
            }
            if ulps > max_ulp {
                max_ulp = ulps;
                max_ulp_at = Some((index, a, b, ulps));
            }
            if ulps > 1.0 {
                over_one_ulp += 1;
            }
            if ulps > 8.0 {
                over_eight_ulp += 1;
            }
            if ulps > 64.0 {
                over_64_ulp += 1;
            }
            if let Some(slot) = row_abs.get_mut(index / row) {
                *slot += f64::from(abs);
            }
        }
        let max_query_mean = row_abs
            .iter()
            .map(|sum| sum / row as f64)
            .fold(0.0f64, f64::max);
        let queries_mean_over_1e_2 = row_abs
            .iter()
            .filter(|sum| **sum / row as f64 > 1e-2)
            .count();
        Drift {
            layer: gathered.layer,
            chunk_offset: gathered.chunk_offset,
            shape,
            elements: gathered.values.len(),
            differing,
            first,
            max_abs,
            max_abs_at,
            max_ulp,
            max_ulp_at,
            over_one_ulp,
            over_eight_ulp,
            over_64_ulp,
            max_query_mean,
            queries_mean_over_1e_2,
        }
    };

    let ranges = chunk_ranges(tokens.len(), chunk_size);
    let mut states = [
        Qwen4ExpState::new(trunk, owner),
        Qwen4ExpState::new(trunk, owner),
    ];
    let candidate = CandidateArm::from_env();
    eprintln!("INDEXED_DRIFT_CANDIDATE {candidate:?}");
    let mut drifts: Vec<Drift> = Vec::new();
    let mut chunk_logits: Vec<(usize, Vec<f32>, Vec<f32>)> = Vec::new();
    let mut dispatches_total = 0u64;
    for &(offset, end) in &ranges {
        let mut captured: [Vec<AttentionSample>; 2] = [Vec::new(), Vec::new()];
        let mut logits: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut dispatched = [0u64; 2];
        for (arm, indexed) in [(0usize, false), (1usize, true)] {
            let before = candidate.dispatches();
            begin_attention_capture();
            let output = candidate.with(indexed, || {
                forward_with_rows(
                    trunk,
                    &tokens[offset..end],
                    &states[arm],
                    owner,
                    ProjectionBatchPolicy::Shared,
                    LogitRows::Last,
                )
                .unwrap()
            });
            dispatched[arm] = candidate.dispatches().saturating_sub(before);
            captured[arm] = take_attention_capture();
            logits[arm] = last_logits(&output.logits);
            states[arm] = output.state;
        }
        dispatches_total = dispatches_total.saturating_add(dispatched[1]);
        assert_eq!(
            captured[0].len(),
            captured[1].len(),
            "chunk {offset}: attention call count"
        );
        for (gathered, indexed) in captured[0].iter().zip(&captured[1]) {
            assert_eq!(gathered.layer, indexed.layer, "chunk {offset}: call order");
            assert_eq!(
                gathered.ordinal, indexed.ordinal,
                "chunk {offset}: attention call ordinal"
            );
            assert_eq!(
                gathered.chunk_offset, indexed.chunk_offset,
                "chunk {offset}: capture window"
            );
            drifts.push(drift(gathered, indexed));
        }
        // The control holds only until the candidate first runs: after that
        // the two arms carry different states into every later chunk.
        if dispatched[1] == 0 && dispatches_total == 0 {
            for sample in drifts.iter().filter(|d| d.chunk_offset == offset) {
                assert_eq!(
                    sample.differing, 0,
                    "chunk {offset} layer {:?} took the gathered arm twice but drifted",
                    sample.layer
                );
            }
        } else if dispatched[1] != 0 {
            assert_eq!(
                dispatched[0], 0,
                "chunk {offset}: the gathered arm dispatched the indexed kernel"
            );
        }
        chunk_logits.push((offset, logits[0].clone(), logits[1].clone()));
    }
    assert!(
        dispatches_total > 0,
        "the indexed arm never dispatched: the drift report would be vacuous"
    );
    assert!(!drifts.is_empty(), "no attention outputs were captured");

    let layer_order = |layer: Option<usize>| layer.unwrap_or(usize::MAX);
    drifts.sort_by_key(|d| (d.chunk_offset, layer_order(d.layer)));
    let mut worst_abs = 0.0f32;
    let mut worst_query_mean = 0.0f64;
    for d in &drifts {
        worst_abs = worst_abs.max(d.max_abs);
        worst_query_mean = worst_query_mean.max(d.max_query_mean);
        let describe = |point: Option<(usize, f32, f32)>| -> String {
            match point {
                None => "none".to_string(),
                Some((index, a, b)) => {
                    let (query, head, dim) = coordinates(&d.shape, index);
                    format!("q{query}/h{head}/d{dim}:{a:.6}/{b:.6}")
                }
            }
        };
        let ulp_point = match d.max_ulp_at {
            None => "none".to_string(),
            Some((index, a, b, ulps)) => {
                let (query, head, dim) = coordinates(&d.shape, index);
                format!("{ulps:.2}ulp@q{query}/h{head}/d{dim}:{a:.6}/{b:.6}")
            }
        };
        eprintln!(
            "INDEXED_DRIFT layer={} chunk={} elements={} differing={} max_abs={:.6}@{} max_ulp={} gt1ulp={} gt8ulp={} gt64ulp={} max_query_mean_abs={:.8} rows_over_1e-2={} first={}",
            d.layer
                .map_or_else(|| "none".to_string(), |layer| layer.to_string()),
            d.chunk_offset,
            d.elements,
            d.differing,
            d.max_abs,
            describe(d.max_abs_at),
            ulp_point,
            d.over_one_ulp,
            d.over_eight_ulp,
            d.over_64_ulp,
            d.max_query_mean,
            d.queries_mean_over_1e_2,
            describe(d.first),
        );
    }

    let mut logit_rows = Vec::new();
    for (offset, gathered, indexed) in &chunk_logits {
        let delta = gathered
            .iter()
            .zip(indexed)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let (gathered_top, indexed_top) = (argmax(gathered), argmax(indexed));
        let (gathered_margin, indexed_margin) =
            (margin(gathered, gathered_top), margin(indexed, indexed_top));
        eprintln!(
            "INDEXED_DRIFT_LOGITS chunk={offset} max_abs={delta:.6} gathered_argmax={gathered_top}(+{gathered_margin:.6}) indexed_argmax={indexed_top}(+{indexed_margin:.6})"
        );
        logit_rows.push(serde_json::json!({
            "chunk_offset": offset,
            "max_abs": delta,
            "gathered_argmax": gathered_top,
            "indexed_argmax": indexed_top,
            "gathered_margin": gathered_margin,
            "indexed_margin": indexed_margin,
        }));
    }

    let Some((_, gathered_logits, indexed_logits)) = chunk_logits.last() else {
        panic!("prefill produced no logits");
    };
    let mut next = [argmax(gathered_logits), argmax(indexed_logits)];
    let mut ids: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    let mut argmax_flips = 0usize;
    let mut first_flip: Option<serde_json::Value> = None;
    let mut max_step_delta = 0.0f32;
    for step in 0..decode_steps {
        let mut step_logits: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        for (arm, token) in next.iter().enumerate() {
            ids[arm].push(*token as u32);
            let output = forward_with_rows(
                trunk,
                &[*token as u32],
                &states[arm],
                owner,
                ProjectionBatchPolicy::Shared,
                LogitRows::Last,
            )
            .unwrap();
            step_logits[arm] = last_logits(&output.logits);
            states[arm] = output.state;
        }
        let delta = step_logits[0]
            .iter()
            .zip(&step_logits[1])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        max_step_delta = max_step_delta.max(delta);
        let picks = [argmax(&step_logits[0]), argmax(&step_logits[1])];
        if picks[0] != picks[1] {
            argmax_flips += 1;
            if first_flip.is_none() {
                first_flip = Some(serde_json::json!({
                    "step": step,
                    "gathered": picks[0],
                    "indexed": picks[1],
                    "gathered_margin": margin(&step_logits[0], picks[0]),
                    "indexed_margin": margin(&step_logits[1], picks[1]),
                    "logit_delta": delta,
                }));
            }
        }
        next = picks;
    }
    let diverged_at = ids[0].iter().zip(&ids[1]).position(|(a, b)| a != b);

    let summary = serde_json::json!({
        "prompt_tokens": tokens.len(),
        "chunk_size": chunk_size,
        "decode_steps": decode_steps,
        "indexed_dispatches": dispatches_total,
        "max_attention_delta": worst_abs,
        "attention": drifts
            .iter()
            .map(|d| {
                let point = |point: Option<(usize, f32, f32)>| -> serde_json::Value {
                    match point {
                        None => serde_json::Value::Null,
                        Some((index, a, b)) => {
                            let (query, head, dim) = coordinates(&d.shape, index);
                            serde_json::json!({
                                "index": index,
                                "query": query,
                                "head": head,
                                "dim": dim,
                                "gathered": a,
                                "indexed": b,
                            })
                        }
                    }
                };
                serde_json::json!({
                    "layer": d.layer,
                    "chunk_offset": d.chunk_offset,
                    "elements": d.elements,
                    "differing": d.differing,
                    "max_abs": d.max_abs,
                    "max_abs_at": point(d.max_abs_at),
                    "max_ulp": d.max_ulp,
                    "max_ulp_at": d.max_ulp_at.map(|(index, a, b, ulps)| {
                        let (query, head, dim) = coordinates(&d.shape, index);
                        serde_json::json!({
                            "index": index,
                            "query": query,
                            "head": head,
                            "dim": dim,
                            "gathered": a,
                            "indexed": b,
                            "ulps": ulps,
                        })
                    }),
                    "over_one_ulp": d.over_one_ulp,
                    "over_eight_ulp": d.over_eight_ulp,
                    "over_64_ulp": d.over_64_ulp,
                    "max_query_mean_abs": d.max_query_mean,
                    "rows_over_1e-2": d.queries_mean_over_1e_2,
                    "first": point(d.first),
                })
            })
            .collect::<Vec<_>>(),
        "logits": logit_rows,
        "greedy": {
            "diverged_at": diverged_at,
            "argmax_flips": argmax_flips,
            "first_flip": first_flip,
            "max_step_logit_delta": max_step_delta,
        },
    });
    if let Some(path) = std::env::var_os("AX_FLASH_NEXT_PROFILE_OUTPUT") {
        std::fs::write(path, serde_json::to_vec_pretty(&summary).unwrap()).unwrap();
    }
    eprintln!(
        "INDEXED_DRIFT_SUMMARY prompt_tokens={} chunk_size={chunk_size} captures={} indexed_dispatches={dispatches_total} max_attention_delta={worst_abs:.6} max_query_mean_abs={worst_query_mean:.8} greedy_diverged_at={diverged_at:?} argmax_flips={argmax_flips} max_step_logit_delta={max_step_delta:.6}",
        tokens.len(),
        drifts.len(),
    );

    // A wrong block, tail, GQA mapping, mask or segment boundary puts O(1)
    // differences on specific queries in the FIRST QSA layer, before any
    // upstream amplification can contaminate the comparison. Rounding only
    // moves each element by a small multiple of its own bf16 step.
    let first_qsa_layer = drifts.iter().find(|d| d.differing > 0);
    if let Some(first) = first_qsa_layer {
        // The first layer that differs is the first place the kernel can be
        // blamed: anything later has already been through a different residual
        // stream. A wrong block, tail, GQA mapping, mask or segment boundary
        // moves whole rows, so the per-row mean would jump to the scale of the
        // attention values; a different reduction order moves every row by a
        // rounding step.
        assert_eq!(
            first.queries_mean_over_1e_2,
            0,
            "layer {:?} chunk {}: {} query rows moved by more than 1e-2 on average (max row mean {:.6}, max element {:.6} at {:?}): a wrong block, tail, GQA mapping, mask or segment boundary, not rounding",
            first.layer,
            first.chunk_offset,
            first.queries_mean_over_1e_2,
            first.max_query_mean,
            first.max_abs,
            first.max_abs_at,
        );
        // One bf16 step at the element's own magnitude is rounding at any
        // size: the absolute ceiling alone would reject a single step on a
        // value of 4 or more.
        let one_step = first.max_abs_at.map_or(0.0, |(_, left, right)| {
            let magnitude = left.abs().max(right.abs()).max(f32::MIN_POSITIVE);
            2f32.powf(magnitude.log2().floor() - 7.0)
        });
        assert!(
            first.max_abs <= ATTENTION_DRIFT_CEILING.max(one_step),
            "layer {:?} chunk {}: one attention element moved by {:.6} (ceiling {ATTENTION_DRIFT_CEILING}, one bf16 step {one_step}) at {:?}",
            first.layer,
            first.chunk_offset,
            first.max_abs,
            first.max_abs_at,
        );
    }
    // Anything past the first differing layer has already been through a
    // different residual stream, so its drift is amplification of the
    // first-layer rounding, not an independent verdict. Report it, do not gate
    // on it: the ceiling above is the first-layer tripwire.
    eprintln!(
        "INDEXED_DRIFT_AMPLIFICATION first_layer_max={:.6} downstream_max={worst_abs:.6} downstream_max_query_mean={worst_query_mean:.8} (rounding at layer {:?} amplified by the remaining layers)",
        first_qsa_layer.map_or(0.0, |d| d.max_abs),
        first_qsa_layer.and_then(|d| d.layer),
    );
    if require_identical {
        let differing: usize = drifts.iter().map(|d| d.differing).sum();
        assert_eq!(differing, 0, "indexed attention is not bit-identical");
        assert_eq!(
            diverged_at, None,
            "indexed prefill changed the greedy continuation"
        );
    }
}

#[test]
fn paging_capture_preserves_context_without_evaluation() {
    assert!(CAPTURE.with_borrow(Option::is_none));
    let evaluations = evals();
    selected_prefill_decision(3, 300, 256);
    assert!(CAPTURE.with_borrow(Option::is_none));
    CAPTURE.with_borrow_mut(|slot| {
        *slot = Some(Capture {
            layer: None,
            previous: Instant::now(),
            previous_ops: mlx_sys::op_count_snapshot(),
            samples: Vec::new(),
            paging: Vec::new(),
        });
    });
    let guard = CaptureGuard;
    begin_chunk(12, 6);
    layer(4);
    selected_prefill_decision(2, 256, 256);
    selected_prefill_decision(3, 384, 256);
    layer_loaded(4, 4096, 0.25);
    layer_cache_hit(4);
    let captured = CAPTURE.with_borrow_mut(Option::take).unwrap();
    drop(guard);
    assert!(captured.samples.is_empty());
    assert_eq!(evals(), evaluations);
    let events = serde_json::to_value(captured.paging).unwrap();
    assert_eq!(events.as_array().unwrap().len(), 4);
    for event in events.as_array().unwrap() {
        assert_eq!(event["layer"], 4);
        assert_eq!(event["chunk_offset"], 12);
        assert_eq!(event["chunk_len"], 6);
    }
    assert_eq!(events[0]["event"]["capacity_miss"], false);
    assert_eq!(events[1]["event"]["capacity_miss"], true);
    assert_eq!(events[1]["event"]["unique_experts"], 3);
    assert_eq!(events[2]["event"]["kind"], "layer_loaded");
    assert_eq!(events[2]["event"]["materialized_payload_bytes"], 4096);
    assert_eq!(events[3]["event"]["kind"], "layer_cache_hit");
    assert!(CAPTURE.with_borrow(Option::is_none));
}

/// Fused elementwise stretches against the eager graph on a real pack: every
/// output must match bit for bit, because verifier windows and the exact MTP
/// profile compare decode rows with singleton rows and a compiled stretch that
/// rounded differently would silently break that contract.
#[test]
#[ignore = "requires AX_FLASH_NEXT_PROFILE_PACK and AX_FLASH_NEXT_PROMPT_IDS (>= 24 ids)"]
fn flash_next_fused_matches_eager_on_real_pack() {
    use crate::model::ModelConfig;
    use crate::model::shared::qwen4_exp_fused::{
        ForceGuard, ForceOnlyGuard, Stretch, applied_for_test, force_for_test, force_only_for_test,
    };
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let tokens: Vec<u32> =
        serde_json::from_str(&std::env::var("AX_FLASH_NEXT_PROMPT_IDS").unwrap()).unwrap();
    // The prefill prefix is `len - 17` rows and must exceed the fuse limit (8).
    assert!(tokens.len() >= 26, "need at least 26 prompt ids");
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let owner = cfg.compile_cache_identity;
    // `AX_FUSE_TEST_ONLY=gdn_beta,gdn_post` bisects a divergence to named stretches.
    let only: Option<Vec<Stretch>> = std::env::var("AX_FUSE_TEST_ONLY").ok().map(|raw| {
        let selected: Vec<Stretch> = raw
            .split(',')
            .map(|name| {
                Stretch::ALL
                    .iter()
                    .copied()
                    .find(|s| s.name() == name.trim())
                    .unwrap_or_else(|| panic!("AX_FUSE_TEST_ONLY: unknown stretch {name:?}"))
            })
            .collect();
        assert!(!selected.is_empty(), "AX_FUSE_TEST_ONLY selected nothing");
        selected
    });
    let fused_mode = || -> (Option<ForceGuard>, Option<ForceOnlyGuard>) {
        match &only {
            Some(stretches) => (None, Some(force_only_for_test(stretches))),
            None => (Some(force_for_test(Some(true))), None),
        }
    };
    let run = |input: &[u32], state: &Qwen4ExpState, policy: ProjectionBatchPolicy| {
        forward(trunk, input, state, owner, policy).unwrap()
    };
    let bits = |output: &Qwen4ExpOutput| -> Vec<u32> {
        let logits = astype(&output.logits, MlxDtype::Float32, None);
        eval(&[&logits]);
        logits.data_f32().iter().map(|v| v.to_bits()).collect()
    };

    // Every stretch. Aggregate counters cannot prove that each one ran, so all
    // checks below are per stretch; stretches outside the enabled set must not
    // run at all.
    const WATCH: [Stretch; Stretch::COUNT] = Stretch::ALL;
    let enabled_in_fused: Vec<Stretch> = only.clone().unwrap_or_else(|| WATCH.to_vec());
    // A compiled stretch whose work a native kernel took over (`replaced_by`)
    // counts as exercised when its native twin ran instead.
    let replacement_ran = |stretch: Stretch, before: &[u64], after: &[u64]| -> bool {
        stretch
            .replaced_by()
            .and_then(|native| WATCH.iter().position(|w| *w == native))
            .is_some_and(|index| after[index] > before[index])
    };
    let snapshot_counts = || {
        let mut counts = [0u64; Stretch::COUNT];
        for (index, stretch) in WATCH.iter().enumerate() {
            counts[index] = applied_for_test(*stretch);
        }
        counts
    };

    let initial = Qwen4ExpState::new(trunk, owner);
    let split = tokens.len() - 17;
    // Prefill is never fused (rows > 8); it only provides the shared state.
    // Even with fusion forced on, a prefill chunk must not apply any stretch.
    let before_prefill = snapshot_counts();
    let prefix = {
        let _mode = fused_mode();
        run(&tokens[..split], &initial, ProjectionBatchPolicy::Shared)
    };
    assert_eq!(
        before_prefill,
        snapshot_counts(),
        "prefill chunks have more than 8 rows and must never fuse"
    );

    // Verifier windows from the same state, both policies.
    for policy in [
        ProjectionBatchPolicy::Shared,
        ProjectionBatchPolicy::RowExact,
    ] {
        for rows in [1usize, 2, 3, 4, 8] {
            let window = &tokens[split..split + rows];
            let eager = {
                let _mode = force_for_test(Some(false));
                run(window, &prefix.state, policy)
            };
            let before_fused = snapshot_counts();
            let fused = {
                let _mode = fused_mode();
                run(window, &prefix.state, policy)
            };
            let after_fused = snapshot_counts();
            for (index, stretch) in WATCH.iter().enumerate() {
                // The native hyper-connection read is a single-token path.
                if *stretch == Stretch::HcNativeLowGate && rows > 1 {
                    continue;
                }
                if enabled_in_fused.contains(stretch) {
                    assert!(
                        after_fused[index] > before_fused[index]
                            || replacement_ran(*stretch, &before_fused, &after_fused),
                        "{policy:?} rows {rows}: stretch {} never fused",
                        stretch.name(),
                    );
                } else {
                    assert_eq!(
                        after_fused[index],
                        before_fused[index],
                        "{policy:?} rows {rows}: stretch {} ran while disabled",
                        stretch.name(),
                    );
                }
            }
            assert_eq!(bits(&eager), bits(&fused), "{policy:?} rows {rows}: logits");
            assert_eq!(
                snapshot(eager.state),
                snapshot(fused.state),
                "{policy:?} rows {rows}: retained state"
            );
        }
    }

    // A 16-step singleton chain: errors compound through the recurrent state,
    // so equal logits at every step and equal final state is the strong check.
    let mut eager_state = prefix.state.clone();
    let mut fused_state = prefix.state.clone();
    let before_chain = snapshot_counts();
    let (mut eager_secs, mut fused_secs) = (0.0f64, 0.0f64);
    for step in 0..16 {
        let token = [tokens[split + step]];
        let started = Instant::now();
        let eager = {
            let _mode = force_for_test(Some(false));
            run(&token, &eager_state, ProjectionBatchPolicy::Shared)
        };
        eval(&[&eager.logits]);
        eager_secs += started.elapsed().as_secs_f64();
        let started = Instant::now();
        let fused = {
            let _mode = fused_mode();
            run(&token, &fused_state, ProjectionBatchPolicy::Shared)
        };
        eval(&[&fused.logits]);
        fused_secs += started.elapsed().as_secs_f64();
        assert_eq!(bits(&eager), bits(&fused), "singleton step {step}: logits");
        eager_state = eager.state;
        fused_state = fused.state;
    }
    assert_eq!(snapshot(eager_state), snapshot(fused_state), "chain state");
    let after_chain = snapshot_counts();
    let mut hc_applied = [0u64; Stretch::COUNT];
    for (index, stretch) in WATCH.iter().enumerate() {
        let applied = after_chain[index] - before_chain[index];
        hc_applied[index] = applied;
        if !enabled_in_fused.contains(stretch) {
            assert_eq!(applied, 0, "stretch {} ran while disabled", stretch.name());
            continue;
        }
        if replacement_ran(*stretch, &before_chain, &after_chain) {
            continue;
        }
        // Per token: 96 reads and 96 writes for the HC stretches, 36 layers for
        // the GDN stretches, 48 applies for moe_combine and 96 for moe_swiglu,
        // 24 q/k rotations for the qsa_rope halves (the 96-id prompt stays
        // inside the dense context limit, so the indexer never runs), 12
        // output gates for qsa_gate and 48 routing tails for moe_route_tail.
        // Deliberately loose lower bounds.
        let per_token_floor: u64 = if stretch.name().starts_with("gdn_") {
            30
        } else if stretch.name().starts_with("moe_") {
            40
        } else if stretch.name().starts_with("qsa_rope") {
            20
        } else if stretch.name() == "qsa_gate" {
            10
        } else {
            48
        };
        assert!(
            applied >= 16 * per_token_floor,
            "stretch {}: applied only {applied} times over the 16-step chain \
             (lower bound {})",
            stretch.name(),
            16 * per_token_floor,
        );
    }
    eprintln!(
        "FUSED_VS_EAGER chain16 eager_ms={:.1} fused_ms={:.1} applied={} hc_applied=[{}]",
        eager_secs * 1e3,
        fused_secs * 1e3,
        hc_applied.iter().sum::<u64>(),
        hc_applied
            .iter()
            .map(|count| count.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );

    // The same 16-step chain under the verifier RowExact projection policy:
    // per-row exact projections trace a different eager graph, so the fused
    // stretches must still match bit for bit and hit the same per-stretch
    // floors.
    let mut rowexact_eager_state = prefix.state.clone();
    let mut rowexact_fused_state = prefix.state.clone();
    let before_rowexact = snapshot_counts();
    let (mut rowexact_eager_secs, mut rowexact_fused_secs) = (0.0f64, 0.0f64);
    for step in 0..16 {
        let token = [tokens[split + step]];
        let started = Instant::now();
        let eager = {
            let _mode = force_for_test(Some(false));
            run(
                &token,
                &rowexact_eager_state,
                ProjectionBatchPolicy::RowExact,
            )
        };
        eval(&[&eager.logits]);
        rowexact_eager_secs += started.elapsed().as_secs_f64();
        let started = Instant::now();
        let fused = {
            let _mode = fused_mode();
            run(
                &token,
                &rowexact_fused_state,
                ProjectionBatchPolicy::RowExact,
            )
        };
        eval(&[&fused.logits]);
        rowexact_fused_secs += started.elapsed().as_secs_f64();
        assert_eq!(bits(&eager), bits(&fused), "RowExact step {step}: logits");
        rowexact_eager_state = eager.state;
        rowexact_fused_state = fused.state;
    }
    assert_eq!(
        snapshot(rowexact_eager_state),
        snapshot(rowexact_fused_state),
        "RowExact chain state"
    );
    let after_rowexact = snapshot_counts();
    let mut rowexact_applied = [0u64; Stretch::COUNT];
    for (index, stretch) in WATCH.iter().enumerate() {
        let applied = after_rowexact[index] - before_rowexact[index];
        rowexact_applied[index] = applied;
        if !enabled_in_fused.contains(stretch) {
            assert_eq!(applied, 0, "stretch {} ran while disabled", stretch.name());
            continue;
        }
        if replacement_ran(*stretch, &before_rowexact, &after_rowexact) {
            continue;
        }
        // Per token: 96 reads and 96 writes for the HC stretches, 36 layers for
        // the GDN stretches, 48 applies for moe_combine and 96 for moe_swiglu,
        // 24 q/k rotations for the qsa_rope halves (the 96-id prompt stays
        // inside the dense context limit, so the indexer never runs), 12
        // output gates for qsa_gate and 48 routing tails for moe_route_tail.
        // Deliberately loose lower bounds.
        let per_token_floor: u64 = if stretch.name().starts_with("gdn_") {
            30
        } else if stretch.name().starts_with("moe_") {
            40
        } else if stretch.name().starts_with("qsa_rope") {
            20
        } else if stretch.name() == "qsa_gate" {
            10
        } else {
            48
        };
        assert!(
            applied >= 16 * per_token_floor,
            "stretch {}: applied only {applied} times over the 16-step RowExact chain \
             (lower bound {})",
            stretch.name(),
            16 * per_token_floor,
        );
    }
    eprintln!(
        "FUSED_VS_EAGER_ROWEXACT chain16 eager_ms={:.1} fused_ms={:.1} applied={} hc_applied=[{}]",
        rowexact_eager_secs * 1e3,
        rowexact_fused_secs * 1e3,
        rowexact_applied.iter().sum::<u64>(),
        rowexact_applied
            .iter()
            .map(|count| count.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
}

/// The QSA rotary table cache builds each cos/sin table once per decode step
/// instead of once per layer and call. The cached arrays are the outputs of the
/// same ops, so logits and the retained state must match the uncached run bit
/// for bit. Use a prompt long enough (> 2,200 ids) that the selected-attention
/// path and its pooled block keys are active for the last rows, so the block
/// table cache is exercised as well as the query/key tables.
#[test]
#[ignore = "requires AX_FLASH_NEXT_PROFILE_PACK and AX_FLASH_NEXT_PROMPT_IDS (> 2,200 ids)"]
fn flash_next_rope_cache_matches_uncached_on_real_pack() {
    use crate::model::ModelConfig;
    use crate::qwen4_exp_qsa::with_rope_cache;
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let tokens: Vec<u32> =
        serde_json::from_str(&std::env::var("AX_FLASH_NEXT_PROMPT_IDS").unwrap()).unwrap();
    assert!(tokens.len() > 2_200, "need more than 2,200 prompt ids");
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let owner = cfg.compile_cache_identity;
    let run = |input: &[u32], state: &Qwen4ExpState, policy: ProjectionBatchPolicy| {
        forward(trunk, input, state, owner, policy).unwrap()
    };
    let bits = |output: &Qwen4ExpOutput| -> Vec<u32> {
        let logits = astype(&output.logits, MlxDtype::Float32, None);
        eval(&[&logits]);
        logits.data_f32().iter().map(|v| v.to_bits()).collect()
    };

    let initial = Qwen4ExpState::new(trunk, owner);
    let split = tokens.len() - 17;
    // Prefill chunks use the same cached tables (many rows, one table per key).
    let prefix_uncached = with_rope_cache(false, || {
        run(&tokens[..split], &initial, ProjectionBatchPolicy::Shared)
    });
    let prefix = with_rope_cache(true, || {
        run(&tokens[..split], &initial, ProjectionBatchPolicy::Shared)
    });
    assert_eq!(bits(&prefix_uncached), bits(&prefix), "prefill logits");
    assert_eq!(
        snapshot(prefix_uncached.state.clone()),
        snapshot(prefix.state.clone()),
        "prefill state"
    );

    for policy in [
        ProjectionBatchPolicy::Shared,
        ProjectionBatchPolicy::RowExact,
    ] {
        for rows in [1usize, 2, 3, 4, 8] {
            let window = &tokens[split..split + rows];
            let uncached = with_rope_cache(false, || run(window, &prefix.state, policy));
            let cached = with_rope_cache(true, || run(window, &prefix.state, policy));
            assert_eq!(bits(&uncached), bits(&cached), "{policy:?} rows {rows}");
            assert_eq!(
                snapshot(uncached.state),
                snapshot(cached.state),
                "{policy:?} rows {rows}: retained state"
            );
        }
    }

    let mut uncached_state = prefix.state.clone();
    let mut cached_state = prefix.state.clone();
    let (mut uncached_secs, mut cached_secs) = (0.0f64, 0.0f64);
    for step in 0..16 {
        let token = [tokens[split + step]];
        let started = Instant::now();
        let uncached = with_rope_cache(false, || {
            run(&token, &uncached_state, ProjectionBatchPolicy::Shared)
        });
        eval(&[&uncached.logits]);
        uncached_secs += started.elapsed().as_secs_f64();
        let started = Instant::now();
        let cached = with_rope_cache(true, || {
            run(&token, &cached_state, ProjectionBatchPolicy::Shared)
        });
        eval(&[&cached.logits]);
        cached_secs += started.elapsed().as_secs_f64();
        assert_eq!(bits(&uncached), bits(&cached), "singleton step {step}");
        uncached_state = uncached.state;
        cached_state = cached.state;
    }
    assert_eq!(
        snapshot(uncached_state),
        snapshot(cached_state),
        "chain state"
    );
    eprintln!(
        "ROPE_CACHE_VS_UNCACHED chain16 uncached_ms={:.1} cached_ms={:.1}",
        uncached_secs * 1e3,
        cached_secs * 1e3
    );
}

/// Synchronized decode attribution at long context: chunked prefill of all but
/// the last `AX_FLASH_NEXT_PROFILE_STEPS` (default 8) ids, then that many
/// singleton decode steps, each replayed once as an unmeasured control and once
/// under capture. Reports per-step averages of the stage seconds and MLX ops,
/// so QSA cost can be compared between a short and a long prompt.
#[test]
#[ignore = "requires AX_FLASH_NEXT_PROFILE_PACK and AX_FLASH_NEXT_PROMPT_IDS; synchronized attribution only"]
fn flash_next_decode_context_stage_profile() {
    // `AX_FLASH_NEXT_PROFILE_GDN_METAL=1` profiles the production GDN path (the
    // native singleton kernel); unit tests default to the portable recurrence.
    let native = std::env::var("AX_FLASH_NEXT_PROFILE_GDN_METAL").as_deref() == Ok("1");
    let _ = crate::model::shared::qwen4_exp_gdn_metal::with_mode(
        native,
        decode_context_stage_profile_body,
    );
}

fn decode_context_stage_profile_body() {
    use crate::model::ModelConfig;
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let tokens: Vec<u32> =
        serde_json::from_str(&std::env::var("AX_FLASH_NEXT_PROMPT_IDS").unwrap()).unwrap();
    let steps = env_usize("AX_FLASH_NEXT_PROFILE_STEPS").unwrap_or(8);
    assert!(
        steps >= 1 && tokens.len() > steps + 1,
        "need more ids than steps"
    );
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let owner = cfg.compile_cache_identity;

    let prefix_len = tokens.len() - steps;
    let mut state = Qwen4ExpState::new(trunk, owner);
    // The QSA score workspace (256 MiB) caps chunk x context; 1,024-token chunks
    // stay inside it up to about 70k tokens.
    let chunk_size = env_usize("AX_FLASH_NEXT_PREFILL_CHUNK_SIZE").unwrap_or(1024);
    for (offset, end) in chunk_ranges(prefix_len, chunk_size) {
        let output = forward(
            trunk,
            &tokens[offset..end],
            &state,
            owner,
            ProjectionBatchPolicy::Shared,
        )
        .unwrap();
        eval(&[&output.logits]);
        state = output.state;
    }
    // Serializing evaluates every cache array, so the first measured step does
    // not pay for the prefill graph.
    drop(snapshot(state.clone()));

    let mut stage_seconds: BTreeMap<&'static str, f64> = BTreeMap::new();
    let mut stage_ops: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut control_seconds = 0.0f64;
    for step in 0..steps {
        let input = [tokens[prefix_len + step]];
        let started = Instant::now();
        let control = forward(trunk, &input, &state, owner, ProjectionBatchPolicy::Shared).unwrap();
        eval(&[&control.logits]);
        control_seconds += started.elapsed().as_secs_f64();
        CAPTURE.with_borrow_mut(|capture| {
            assert!(capture.is_none());
            *capture = Some(Capture {
                layer: None,
                previous: Instant::now(),
                previous_ops: mlx_sys::op_count_snapshot(),
                samples: Vec::new(),
                paging: Vec::new(),
            });
        });
        let guard = CaptureGuard;
        let measured =
            forward(trunk, &input, &state, owner, ProjectionBatchPolicy::Shared).unwrap();
        let capture = CAPTURE.with_borrow_mut(Option::take).unwrap();
        drop(guard);
        assert_eq!(measured.logits.data_f32(), control.logits.data_f32());
        for sample in &capture.samples {
            *stage_seconds.entry(sample.stage).or_insert(0.0) += sample.seconds;
            *stage_ops.entry(sample.stage).or_insert(0) += sample.ops;
        }
        state = measured.state;
    }

    // Optional op census: one extra singleton forward under the per-thread op
    // trace, so the evidence records WHICH MLX ops the step issues and from
    // which engine function. No capture, no eval — forward's own dispatches
    // are the census. The last prompt id is reused because there is no next
    // id; the logits are discarded, only the bump sites matter.
    let mut op_trace_json = serde_json::Value::Null;
    if std::env::var("AX_FLASH_NEXT_OP_TRACE").as_deref() == Ok("1") {
        let input = [tokens[tokens.len() - 1]];
        mlx_sys::op_trace_begin();
        let traced = forward(trunk, &input, &state, owner, ProjectionBatchPolicy::Shared).unwrap();
        let entries = mlx_sys::op_trace_end();
        drop(traced);
        eprintln!(
            "OP_TRACE distinct={} showing top {}",
            entries.len(),
            entries.len().min(60)
        );
        for entry in entries.iter().take(60) {
            eprintln!("{:>8}  {:<28} {}", entry.count, entry.op, entry.caller);
        }
        op_trace_json = serde_json::json!(
            entries
                .iter()
                .take(150)
                .map(|entry| serde_json::json!({
                    "caller": entry.caller,
                    "op": entry.op,
                    "count": entry.count,
                }))
                .collect::<Vec<_>>()
        );
    }

    let per_step = |total: f64| total / steps as f64;
    let evidence = serde_json::json!({
        "qualification": false,
        "method": "synchronized per-step stage attribution at long context",
        "context_tokens": prefix_len,
        "steps": steps,
        "control_seconds_per_step": per_step(control_seconds),
        "stage_seconds_per_step": stage_seconds
            .iter()
            .map(|(stage, seconds)| (stage.to_string(), per_step(*seconds)))
            .collect::<BTreeMap<_, _>>(),
        "stage_ops_per_step": stage_ops
            .iter()
            .map(|(stage, ops)| (stage.to_string(), *ops / steps as u64))
            .collect::<BTreeMap<_, _>>(),
        "op_trace": op_trace_json,
    });
    if let Some(path) = std::env::var_os("AX_FLASH_NEXT_PROFILE_OUTPUT") {
        std::fs::write(path, serde_json::to_vec_pretty(&evidence).unwrap()).unwrap();
    }
    eprintln!("{evidence}");
}

/// The QSA K/V history stored as a sealed prefix plus a short tail must give
/// bit-identical logits and serialized state to the single flat array. Small
/// limits (`AX_KV_TEST_LIMITS=min,seal`, default `64,32`) make the 70-step
/// chain and the verifier windows cross several seal boundaries on a short
/// prompt; the prompt must have more than 2,200 ids so the selected-attention
/// path is active, and windows run from the same prefix state so a discarded
/// (rejected) staged state is replayed from an unsealed history.
#[test]
#[ignore = "requires AX_FLASH_NEXT_PROFILE_PACK and AX_FLASH_NEXT_PROMPT_IDS (> 2,300 ids)"]
fn flash_next_kv_segments_match_flat_on_real_pack() {
    use crate::model::ModelConfig;
    use crate::model::shared::qwen4_exp_kv_history::with_kv_segments;
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let tokens: Vec<u32> =
        serde_json::from_str(&std::env::var("AX_FLASH_NEXT_PROMPT_IDS").unwrap()).unwrap();
    assert!(tokens.len() > 2_300, "need more than 2,300 prompt ids");
    let limits = std::env::var("AX_KV_TEST_LIMITS").unwrap_or_else(|_| "64,32".to_string());
    let (min_tokens, seal_tokens) = {
        let (min, seal) = limits.split_once(',').expect("AX_KV_TEST_LIMITS=min,seal");
        (
            min.trim().parse::<usize>().unwrap(),
            seal.trim().parse::<usize>().unwrap(),
        )
    };
    let segmented = Some((min_tokens, seal_tokens));
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let owner = cfg.compile_cache_identity;
    let run = |input: &[u32], state: &Qwen4ExpState, policy: ProjectionBatchPolicy| {
        forward(trunk, input, state, owner, policy).unwrap()
    };
    let bits = |output: &Qwen4ExpOutput| -> Vec<u32> {
        let logits = astype(&output.logits, MlxDtype::Float32, None);
        eval(&[&logits]);
        logits.data_f32().iter().map(|v| v.to_bits()).collect()
    };
    let chain_steps = 70usize;
    let split = tokens.len() - chain_steps - 10;
    let prefill = |limits: Option<(usize, usize)>| {
        with_kv_segments(limits, || {
            let mut state = Qwen4ExpState::new(trunk, owner);
            let mut last_bits = Vec::new();
            for (offset, end) in chunk_ranges(split, 1024) {
                let output = run(&tokens[offset..end], &state, ProjectionBatchPolicy::Shared);
                if end == split {
                    last_bits = bits(&output);
                }
                state = output.state;
            }
            (state, last_bits)
        })
    };
    let (flat_prefix, flat_last) = prefill(None);
    let (seg_prefix, seg_last) = prefill(segmented);
    assert_eq!(flat_last, seg_last, "prefill logits");
    assert_eq!(
        snapshot(flat_prefix.clone()),
        snapshot(seg_prefix.clone()),
        "prefill state"
    );

    for policy in [
        ProjectionBatchPolicy::Shared,
        ProjectionBatchPolicy::RowExact,
    ] {
        for rows in [1usize, 2, 3, 4, 8] {
            let window = &tokens[split..split + rows];
            let flat = with_kv_segments(None, || run(window, &flat_prefix, policy));
            let seg = with_kv_segments(segmented, || run(window, &seg_prefix, policy));
            assert_eq!(bits(&flat), bits(&seg), "{policy:?} rows {rows}: logits");
            assert_eq!(
                snapshot(flat.state),
                snapshot(seg.state),
                "{policy:?} rows {rows}: retained state"
            );
        }
    }

    let mut flat_state = flat_prefix.clone();
    let mut seg_state = seg_prefix.clone();
    let (mut flat_secs, mut seg_secs) = (0.0f64, 0.0f64);
    // Proof that the decode chain really gathers from the two segments and
    // never rebuilds the whole history (snapshots below are outside the loop).
    crate::model::shared::qwen4_exp_kv_history::reset_counters_for_test();
    for step in 0..chain_steps {
        let token = [tokens[split + step]];
        let started = Instant::now();
        let flat = with_kv_segments(None, || {
            run(&token, &flat_state, ProjectionBatchPolicy::Shared)
        });
        eval(&[&flat.logits]);
        flat_secs += started.elapsed().as_secs_f64();
        let started = Instant::now();
        let seg = with_kv_segments(segmented, || {
            run(&token, &seg_state, ProjectionBatchPolicy::Shared)
        });
        eval(&[&seg.logits]);
        seg_secs += started.elapsed().as_secs_f64();
        assert_eq!(bits(&flat), bits(&seg), "singleton step {step}");
        flat_state = flat.state;
        seg_state = seg.state;
    }
    let segmented_gathers =
        crate::model::shared::qwen4_exp_kv_history::segmented_gathers_for_test();
    let flat_concats = crate::model::shared::qwen4_exp_kv_history::flat_concats_for_test();
    assert!(
        segmented_gathers >= 12 * (chain_steps as u64 / 2),
        "segmented gathers only {segmented_gathers} times over the chain"
    );
    assert_eq!(flat_concats, 0, "the decode chain rebuilt a flat history");
    assert_eq!(snapshot(flat_state), snapshot(seg_state), "chain state");
    eprintln!(
        "KV_SEGMENTS_VS_FLAT limits={min_tokens},{seal_tokens} chain{chain_steps} flat_ms={:.1} segmented_ms={:.1}",
        flat_secs * 1e3,
        seg_secs * 1e3
    );
}

/// The cached pooled block keys (extended by newly completed blocks only)
/// must give bit-identical logits and serialized state to recomputing every
/// block each step. The prompt needs more than 2,300 ids so the selected
/// attention path (and with it the indexer's block scoring) is active; the
/// 70-step chain completes a new block every fourth token, and the verifier
/// windows run from the same prefix so a rejected staged cache is replayed
/// from the committed one.
#[test]
#[ignore = "requires AX_FLASH_NEXT_PROFILE_PACK and AX_FLASH_NEXT_PROMPT_IDS (> 2,300 ids)"]
fn flash_next_pooled_cache_matches_full_on_real_pack() {
    use crate::model::ModelConfig;
    use crate::qwen4_exp_qsa::with_pooled_cache;
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let tokens: Vec<u32> =
        serde_json::from_str(&std::env::var("AX_FLASH_NEXT_PROMPT_IDS").unwrap()).unwrap();
    assert!(tokens.len() > 2_300, "need more than 2,300 prompt ids");
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let owner = cfg.compile_cache_identity;
    let run = |input: &[u32], state: &Qwen4ExpState, policy: ProjectionBatchPolicy| {
        forward(trunk, input, state, owner, policy).unwrap()
    };
    let bits = |output: &Qwen4ExpOutput| -> Vec<u32> {
        let logits = astype(&output.logits, MlxDtype::Float32, None);
        eval(&[&logits]);
        logits.data_f32().iter().map(|v| v.to_bits()).collect()
    };
    let chain_steps = 70usize;
    let split = tokens.len() - chain_steps - 10;
    let prefill = |enabled: bool| {
        with_pooled_cache(enabled, || {
            let mut state = Qwen4ExpState::new(trunk, owner);
            let mut last_bits = Vec::new();
            for (offset, end) in chunk_ranges(split, 1024) {
                let output = run(&tokens[offset..end], &state, ProjectionBatchPolicy::Shared);
                if end == split {
                    last_bits = bits(&output);
                }
                state = output.state;
            }
            (state, last_bits)
        })
    };
    let (full_prefix, full_last) = prefill(false);
    let (cached_prefix, cached_last) = prefill(true);
    assert_eq!(full_last, cached_last, "prefill logits");
    assert_eq!(
        snapshot(full_prefix.clone()),
        snapshot(cached_prefix.clone()),
        "prefill state"
    );

    for policy in [
        ProjectionBatchPolicy::Shared,
        ProjectionBatchPolicy::RowExact,
    ] {
        for rows in [1usize, 2, 3, 4, 8] {
            let window = &tokens[split..split + rows];
            let full = with_pooled_cache(false, || run(window, &full_prefix, policy));
            let cached = with_pooled_cache(true, || run(window, &cached_prefix, policy));
            assert_eq!(bits(&full), bits(&cached), "{policy:?} rows {rows}: logits");
            assert_eq!(
                snapshot(full.state),
                snapshot(cached.state),
                "{policy:?} rows {rows}: retained state"
            );
        }
    }

    let mut full_state = full_prefix.clone();
    let mut cached_state = cached_prefix.clone();
    let (mut full_secs, mut cached_secs) = (0.0f64, 0.0f64);
    for step in 0..chain_steps {
        let token = [tokens[split + step]];
        let started = Instant::now();
        let full = with_pooled_cache(false, || {
            run(&token, &full_state, ProjectionBatchPolicy::Shared)
        });
        eval(&[&full.logits]);
        full_secs += started.elapsed().as_secs_f64();
        let started = Instant::now();
        let cached = with_pooled_cache(true, || {
            run(&token, &cached_state, ProjectionBatchPolicy::Shared)
        });
        eval(&[&cached.logits]);
        cached_secs += started.elapsed().as_secs_f64();
        assert_eq!(bits(&full), bits(&cached), "singleton step {step}");
        full_state = full.state;
        cached_state = cached.state;
    }
    assert_eq!(snapshot(full_state), snapshot(cached_state), "chain state");
    eprintln!(
        "POOLED_CACHE_VS_FULL chain{chain_steps} full_ms={:.1} cached_ms={:.1}",
        full_secs * 1e3,
        cached_secs * 1e3
    );
}

/// Long-prompt exactness of the decode-path switches against an all-off
/// baseline: the compiled stretches (including the QSA rotary stretches, which
/// only reach the indexer and the pooled blocks once selected attention is
/// active), the native GDN singleton kernel, and both together. Every arm must
/// give bit-identical logits for the chunked prefill, verifier windows of
/// 1/2/3/4/8 rows under Shared and RowExact, and a 16-step chain, and an
/// identical final serialized state. The prompt needs more than 2,300 ids.
#[test]
#[ignore = "requires AX_FLASH_NEXT_PROFILE_PACK and AX_FLASH_NEXT_PROMPT_IDS (> 2,300 ids)"]
fn flash_next_long_context_arms_match_baseline_on_real_pack() {
    use crate::model::ModelConfig;
    use crate::model::shared::qwen4_exp_fused::{
        Stretch, applied_for_test, force_for_test, force_only_for_test,
    };
    use crate::model::shared::qwen4_exp_gdn_metal::with_mode;
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let tokens: Vec<u32> =
        serde_json::from_str(&std::env::var("AX_FLASH_NEXT_PROMPT_IDS").unwrap()).unwrap();
    assert!(tokens.len() > 2_300, "need more than 2,300 prompt ids");
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let owner = cfg.compile_cache_identity;
    let bits = |output: &Qwen4ExpOutput| -> Vec<u32> {
        let logits = astype(&output.logits, MlxDtype::Float32, None);
        eval(&[&logits]);
        logits.data_f32().iter().map(|v| v.to_bits()).collect()
    };
    let chain_steps = 16usize;
    let split = tokens.len() - chain_steps - 10;

    struct Observed {
        logits: Vec<(String, Vec<u32>)>,
        final_state: Vec<u8>,
    }
    let compiled_only: Vec<Stretch> = Stretch::ALL
        .iter()
        .copied()
        .filter(|stretch| !stretch.is_native())
        .collect();
    let observe = |fuse: bool, only_compiled: bool, metal: bool| -> (Observed, u64) {
        let _fuse = (!only_compiled).then(|| force_for_test(Some(fuse)));
        let _only = only_compiled.then(|| force_only_for_test(&compiled_only));
        let (observed, dispatches) = with_mode(metal, || {
            let run = |input: &[u32], state: &Qwen4ExpState, policy: ProjectionBatchPolicy| {
                forward(trunk, input, state, owner, policy).unwrap()
            };
            let mut logits = Vec::new();
            let mut state = Qwen4ExpState::new(trunk, owner);
            for (offset, end) in chunk_ranges(split, 1024) {
                let output = run(&tokens[offset..end], &state, ProjectionBatchPolicy::Shared);
                if end == split {
                    logits.push(("prefill".to_string(), bits(&output)));
                }
                state = output.state;
            }
            for policy in [
                ProjectionBatchPolicy::Shared,
                ProjectionBatchPolicy::RowExact,
            ] {
                for rows in [1usize, 2, 3, 4, 8] {
                    let output = run(&tokens[split..split + rows], &state, policy);
                    logits.push((format!("{policy:?} rows {rows}"), bits(&output)));
                }
            }
            for step in 0..chain_steps {
                let output = run(
                    &[tokens[split + step]],
                    &state,
                    ProjectionBatchPolicy::Shared,
                );
                logits.push((format!("chain step {step}"), bits(&output)));
                state = output.state;
            }
            Observed {
                logits,
                final_state: snapshot(state),
            }
        });
        (observed, dispatches)
    };

    let (baseline, baseline_dispatches) = observe(false, false, false);
    assert_eq!(
        baseline_dispatches, 0,
        "the baseline must not use the GDN kernel"
    );
    for (name, fuse, only_compiled, metal) in [
        ("fuse", true, false, false),
        ("compiled_only", true, true, false),
        ("gdn_metal", false, false, true),
        ("fuse+gdn_metal", true, false, true),
        ("compiled_only+gdn_metal", true, true, true),
    ] {
        let native_before = (
            applied_for_test(Stretch::GdnNativeDecay),
            applied_for_test(Stretch::GdnNativeQk),
            applied_for_test(Stretch::HcNativeLowGate),
        );
        let rope_before = (
            applied_for_test(Stretch::QsaRopeLo),
            applied_for_test(Stretch::QsaRopeHi),
        );
        let gate_before = applied_for_test(Stretch::QsaGate);
        let tail_before = applied_for_test(Stretch::MoeRouteTail);
        let (arm, dispatches) = observe(fuse, only_compiled, metal);
        assert_eq!(arm.logits.len(), baseline.logits.len());
        for ((label, expected), (_, actual)) in baseline.logits.iter().zip(&arm.logits) {
            assert_eq!(expected, actual, "{name}: logits differ at {label}");
        }
        assert_eq!(baseline.final_state, arm.final_state, "{name}: final state");
        if metal {
            assert!(dispatches > 0, "{name}: the native GDN kernel never ran");
        } else {
            assert_eq!(dispatches, 0, "{name}: the native GDN kernel ran");
        }
        let rope_after = (
            applied_for_test(Stretch::QsaRopeLo),
            applied_for_test(Stretch::QsaRopeHi),
        );
        let gate_after = applied_for_test(Stretch::QsaGate);
        let tail_after = applied_for_test(Stretch::MoeRouteTail);
        if fuse {
            // 12 QSA layers x (attention q, attention k, indexer q) per decode
            // row at least over the 16-step chain, 12 output gates and 48
            // routing tails per row.
            assert!(
                rope_after.0 - rope_before.0 >= 16 * 36 && rope_after.1 - rope_before.1 >= 16 * 36,
                "{name}: QSA rotary stretches applied only {rope_before:?} -> {rope_after:?}"
            );
            assert!(
                gate_after - gate_before >= 16 * 10,
                "{name}: QsaGate applied only {gate_before} -> {gate_after}"
            );
            assert!(
                tail_after - tail_before >= 16 * 40,
                "{name}: MoeRouteTail applied only {tail_before} -> {tail_after}"
            );
        } else {
            assert_eq!(rope_before, rope_after, "{name}: stretches ran while off");
            assert_eq!(gate_before, gate_after, "{name}: QsaGate ran while off");
            assert_eq!(
                tail_before, tail_after,
                "{name}: MoeRouteTail ran while off"
            );
        }
        let native_after = (
            applied_for_test(Stretch::GdnNativeDecay),
            applied_for_test(Stretch::GdnNativeQk),
            applied_for_test(Stretch::HcNativeLowGate),
        );
        if fuse && !only_compiled {
            // 36 GDN layers (decay/beta and q/k/v scale) and 96 hyper-connection
            // reads per decode row, over the 16-step chain (loose bounds).
            assert!(
                native_after.0 - native_before.0 >= 16 * 30
                    && native_after.1 - native_before.1 >= 16 * 30
                    && native_after.2 - native_before.2 >= 16 * 40,
                "{name}: native stretches applied only {native_before:?} -> {native_after:?}"
            );
        } else {
            assert_eq!(
                native_before, native_after,
                "{name}: native stretches ran while off"
            );
        }
        eprintln!("LONG_ARM {name}: identical, gdn kernel dispatches {dispatches}");
    }
}

/// 8192-token prompt at the original outer chunk. Compares host QSA indices
/// and final-logit bits with tiled scores off and on. A chunk the monolithic
/// score check would reject is not this comparison.
#[test]
#[ignore = "requires AX_FLASH_NEXT_PROFILE_PACK and AX_FLASH_NEXT_PROMPT_IDS; 8192-token prompt at the original outer chunk"]
fn flash_next_qsa_tiled_matches_monolithic_on_real_pack() {
    use crate::model::ModelConfig;
    use crate::qwen4_exp_qsa::{
        capture_host_selections, tiled_selection_count, with_prefill_device_select,
        with_tiled_scores,
    };
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let vocab = artifacts.manifest().vocab_size;
    let tokens = profile_prompt_ids(vocab);
    assert_eq!(
        tokens.len(),
        8192,
        "the real-pack comparison is an 8192-token prompt"
    );
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let streaming = crate::fastpath::qwen_gated_delta_prefill_streaming_enabled();
    let cap = crate::linear_attention_ops::linear_attention_prefill_chunk_cap(
        streaming,
        cfg.moe_expert_count > 0,
    );
    let chunk = cap.min(crate::fastpath::long_prompt_prefill_chunk()).max(1);
    let owner = cfg.compile_cache_identity;
    let run = |tiled: bool| {
        // Device selection can keep a single score tensor in both arms.
        let before = tiled_selection_count();
        let result = capture_host_selections(|| {
            with_prefill_device_select(false, || {
                with_tiled_scores(tiled, || {
                    run_chunked_prefill(trunk, &tokens, owner, chunk, false)
                })
            })
        });
        let tiles = tiled_selection_count() - before;
        eprintln!("real-pack QSA tiled={tiled} calls={tiles} chunk={chunk}");
        assert_eq!(
            tiles > 0,
            tiled,
            "expected a distinct QSA route in each arm"
        );
        result
    };
    let ((off, off_indices), (on, on_indices)) = (run(false), run(true));
    assert!(!off_indices.is_empty(), "host selections were not recorded");
    assert_eq!(
        on_indices, off_indices,
        "tiled scores changed ordered QSA indices at chunk {chunk}"
    );
    assert_eq!(on.final_logits.len(), off.final_logits.len());
    for (index, (left, right)) in off.final_logits.iter().zip(&on.final_logits).enumerate() {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "tiled scores changed logit bits at {index}"
        );
    }
}

/// 8192-token prompt at the same outer chunk as the tiled comparison.
/// Device prefill selection must keep the host index order and the final
/// logit bits.
#[test]
#[ignore = "requires AX_FLASH_NEXT_PROFILE_PACK and AX_FLASH_NEXT_PROMPT_IDS; 8192-token prompt at the original outer chunk"]
fn flash_next_qsa_prefill_device_select_matches_host_on_real_pack() {
    use crate::model::ModelConfig;
    use crate::qwen4_exp_qsa::{capture_host_selections, with_prefill_device_select};
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let vocab = artifacts.manifest().vocab_size;
    let tokens = profile_prompt_ids(vocab);
    assert_eq!(
        tokens.len(),
        8192,
        "the real-pack comparison is an 8192-token prompt"
    );
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let streaming = crate::fastpath::qwen_gated_delta_prefill_streaming_enabled();
    let cap = crate::linear_attention_ops::linear_attention_prefill_chunk_cap(
        streaming,
        cfg.moe_expert_count > 0,
    );
    let chunk = cap.min(crate::fastpath::long_prompt_prefill_chunk()).max(1);
    let owner = cfg.compile_cache_identity;
    let run = |device: bool| {
        capture_host_selections(|| {
            with_prefill_device_select(device, || {
                run_chunked_prefill(trunk, &tokens, owner, chunk, false)
            })
        })
    };
    let ((host, host_indices), (device, device_indices)) = (run(false), run(true));
    assert!(
        !host_indices.is_empty(),
        "host selections were not recorded"
    );
    assert_eq!(
        device_indices, host_indices,
        "prefill device selection changed ordered QSA indices at chunk {chunk}"
    );
    assert_eq!(device.final_logits.len(), host.final_logits.len());
    for (index, (left, right)) in host
        .final_logits
        .iter()
        .zip(&device.final_logits)
        .enumerate()
    {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "prefill device selection changed logit bits at {index}"
        );
    }
}

/// 8192-token prompt at the original outer chunk: the fused selected-K/V
/// gather must keep the final logit bits and the final serialized state, and
/// it must remove the separate `qsa_da_layout` copy. Both arms are measured
/// with synchronized attribution, so the printed split is the before/after
/// `qsa_d_attend` breakdown.
#[test]
#[ignore = "requires AX_FLASH_NEXT_PROFILE_PACK and AX_FLASH_NEXT_PROMPT_IDS; 8192-token prompt"]
fn flash_next_qsa_prefill_fused_gather_matches_today_on_real_pack() {
    use crate::model::ModelConfig;
    use crate::model::shared::qwen4_exp_attention::{
        fused_gather_tiles_for_test, with_fused_gather,
    };
    use ax_engine_core::NativeModelArtifacts;
    use std::path::PathBuf;

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let vocab = artifacts.manifest().vocab_size;
    let tokens = profile_prompt_ids(vocab);
    assert_eq!(
        tokens.len(),
        8192,
        "the real-pack comparison is an 8192-token prompt"
    );
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let streaming = crate::fastpath::qwen_gated_delta_prefill_streaming_enabled();
    let cap = crate::linear_attention_ops::linear_attention_prefill_chunk_cap(
        streaming,
        cfg.moe_expert_count > 0,
    );
    let chunk = cap.min(crate::fastpath::long_prompt_prefill_chunk()).max(1);
    let owner = cfg.compile_cache_identity;
    let run = |fused: bool| {
        with_fused_gather(fused, || {
            run_chunked_prefill(trunk, &tokens, owner, chunk, true)
        })
    };
    let tiles_before = fused_gather_tiles_for_test();
    let before = run(false);
    assert_eq!(
        fused_gather_tiles_for_test(),
        tiles_before,
        "the baseline arm ran the fused gather"
    );
    let after = run(true);
    assert!(
        fused_gather_tiles_for_test() > tiles_before,
        "the fused arm never ran the fused gather"
    );
    assert_eq!(after.final_logits.len(), before.final_logits.len());
    for (index, (left, right)) in before
        .final_logits
        .iter()
        .zip(&after.final_logits)
        .enumerate()
    {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "fused gather changed logit bits at {index}"
        );
    }
    assert_eq!(
        after.final_state, before.final_state,
        "fused gather changed the final serialized state"
    );

    let qsa_split = |samples: &[Sample]| -> serde_json::Value {
        let totals = stage_totals(samples);
        let mut map = serde_json::Map::new();
        for (stage, seconds) in &totals {
            if stage.starts_with("qsa_d") {
                map.insert(stage.clone(), serde_json::json!(seconds));
            }
        }
        let attend: f64 = totals.get("qsa_d_attend").copied().unwrap_or(0.0);
        let parts: f64 = [
            "qsa_da_flatten",
            "qsa_da_gather",
            "qsa_da_layout",
            "qsa_da_sdpa",
        ]
        .iter()
        .filter_map(|stage| totals.get(*stage))
        .sum();
        map.insert("qsa_d_attend".to_string(), serde_json::json!(attend));
        map.insert("qsa_da_parts_sum".to_string(), serde_json::json!(parts));
        serde_json::Value::Object(map)
    };
    let evidence = serde_json::json!({
        "prompt_tokens": tokens.len(),
        "chunk_size": chunk,
        "fused_gather_units": fused_gather_tiles_for_test() - tiles_before,
        "final_logits_exact": true,
        "final_state_exact": true,
        "before": {
            "seconds": before.seconds,
            "qsa_d_split": qsa_split(&before.samples),
        },
        "after": {
            "seconds": after.seconds,
            "qsa_d_split": qsa_split(&after.samples),
        },
    });
    if let Some(path) = std::env::var_os("AX_FLASH_NEXT_PROFILE_OUTPUT") {
        std::fs::write(path, serde_json::to_vec_pretty(&evidence).unwrap()).unwrap();
    }
    eprintln!("{evidence}");
}

/// How often two queries in one prefill chunk select the same complete blocks,
/// in the same score order, with the same visible-tail start, so that one
/// gather could serve both.
///
/// Measurement only: the host selection path is forced and the recorded index
/// lists are read back. No production path changes. The launch fixes the
/// shape: `AX_MLX_LONG_PROMPT_PREFILL_CHUNK=2048` for a 2048-token chunk, and
/// `AX_FLASH_NEXT_QSA_DENSE_SHORT_CONTEXT=0` so the first chunk also records a
/// selection instead of attending densely on the identity.
#[test]
#[ignore = "requires AX_FLASH_NEXT_PROFILE_PACK and AX_FLASH_NEXT_PROMPT_IDS; 8192-token prompt at 2048-token chunks"]
fn flash_next_qsa_prefill_pair_rate_on_real_pack() {
    use crate::model::ModelConfig;
    use crate::qwen4_exp_qsa::{capture_host_selections, with_prefill_device_select};
    use ax_engine_core::NativeModelArtifacts;
    use std::collections::HashMap;
    use std::path::PathBuf;

    /// Outer prefill chunk this measurement is defined at.
    const CHUNK: usize = 2048;
    /// Queries per pairing sub-batch: pairs never cross a boundary.
    const SUB_BATCH: usize = 512;

    #[derive(Default)]
    struct PairRow {
        adjacent_matches: usize,
        adjacent_pairs: usize,
        block_only_matches: usize,
        adjacent_set_matches: usize,
        adjacent_jaccard_ppm: u64,
        any_matches: usize,
        any_pairs: usize,
        largest_group: usize,
        largest_set_group: usize,
    }

    /// Overlap of two sorted block sets in parts per million: the intersection
    /// divided by the union. Two empty selections count as identical, so a
    /// query with no complete block does not read as a mismatch.
    fn jaccard_ppm(left: &[i32], right: &[i32]) -> u64 {
        if left.is_empty() && right.is_empty() {
            return 1_000_000;
        }
        let (mut left_index, mut right_index, mut common) = (0usize, 0usize, 0usize);
        while left_index < left.len() && right_index < right.len() {
            match left[left_index].cmp(&right[right_index]) {
                std::cmp::Ordering::Less => left_index += 1,
                std::cmp::Ordering::Greater => right_index += 1,
                std::cmp::Ordering::Equal => {
                    common += 1;
                    left_index += 1;
                    right_index += 1;
                }
            }
        }
        let union = left.len() + right.len() - common;
        (common as u64 * 1_000_000) / union as u64
    }

    /// Split one query's recorded index list into its complete-block ids in
    /// score order and its visible-tail start, or `None` when the list does
    /// not fit `abs_pos`.
    ///
    /// A query keeps `min(block_topk, complete)` blocks, each expanded to
    /// `ratio` consecutive tokens, then the visible tail. So the tail length
    /// and the block count are closed-form in the position.
    fn parse_query(
        list: &[i32],
        abs_pos: usize,
        ratio: usize,
        block_topk: usize,
    ) -> Option<(Vec<i32>, usize)> {
        let visible = abs_pos + 1;
        let complete = visible / ratio;
        let tail_start = complete * ratio;
        let tail_len = visible - tail_start;
        if list.len() < tail_len {
            return None;
        }
        let block_len = list.len() - tail_len;
        if !block_len.is_multiple_of(ratio) || block_len / ratio != block_topk.min(complete) {
            return None;
        }
        for (offset, token) in list[block_len..].iter().enumerate() {
            if *token as usize != tail_start + offset {
                return None;
            }
        }
        let mut blocks = Vec::with_capacity(block_len / ratio);
        for run in list[..block_len].chunks_exact(ratio) {
            let start = run[0] as usize;
            if !start.is_multiple_of(ratio) || start / ratio >= complete {
                return None;
            }
            if run
                .iter()
                .enumerate()
                .any(|(index, token)| *token as usize != start + index)
            {
                return None;
            }
            blocks.push((start / ratio) as i32);
        }
        Some((blocks, tail_start))
    }

    let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_PROFILE_PACK").unwrap());
    let artifacts = NativeModelArtifacts::from_dir(root).unwrap();
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let vocab = artifacts.manifest().vocab_size;
    let tokens = profile_prompt_ids(vocab);
    assert_eq!(
        tokens.len(),
        8192,
        "the pair-rate measurement is an 8192-token prompt"
    );
    let indexer = &artifacts.manifest().qwen4_exp;
    let ratio = indexer
        .indexer_compress_ratio
        .expect("indexer_compress_ratio") as usize;
    let budget = indexer.indexer_budget.expect("indexer_budget") as usize;
    assert!(
        ratio > 0 && budget.is_multiple_of(ratio),
        "indexer geometry: budget {budget}, ratio {ratio}"
    );
    let block_topk = budget / ratio;
    let ranges = chunk_ranges(tokens.len(), CHUNK);
    assert!(
        ranges.iter().all(|&(start, end)| end - start == CHUNK),
        "AX_MLX_LONG_PROMPT_PREFILL_CHUNK must be {CHUNK}: got {ranges:?}"
    );
    let weights = crate::weights::load_weights(&artifacts).unwrap();
    let trunk = weights.qwen4_exp.as_ref().unwrap();
    let qsa_layers: Vec<usize> = trunk
        .layers
        .iter()
        .enumerate()
        .filter(|(_, layer)| matches!(&layer.attention, Qwen4ExpAttentionBranch::Qsa(_)))
        .map(|(index, _)| index)
        .collect();
    assert!(!qsa_layers.is_empty(), "no QSA layer in the trunk");
    let owner = cfg.compile_cache_identity;
    let (timing, log) = capture_host_selections(|| {
        with_prefill_device_select(false, || {
            run_chunked_prefill(trunk, &tokens, owner, CHUNK, false)
        })
    });
    eprintln!(
        "PAIR_RATE config: layers {}, qsa layers {}, ratio {ratio}, block_topk \
         {block_topk}, chunk {CHUNK}, sub-batch {SUB_BATCH}, prefill {:.3} s",
        trunk.layers.len(),
        qsa_layers.len(),
        timing.seconds
    );
    assert!(!log.is_empty(), "host selections were not recorded");

    let mut rows: BTreeMap<(usize, usize), PairRow> = BTreeMap::new();
    let mut seen: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut slot_in_base: BTreeMap<usize, usize> = BTreeMap::new();
    for (call, entry) in log.iter().enumerate() {
        assert_eq!(entry.len(), 1, "call {call}: batch must be 1");
        let queries = &entry[0];
        let mut parsed = None;
        let mut base = None;
        'find: for &(offset, len) in &ranges {
            if queries.len() > len {
                continue;
            }
            // A call covers its whole chunk. A shorter call would be an
            // internal split, which is aligned at the pairing sub-batch.
            let stride = if queries.len() == len { len } else { SUB_BATCH };
            let mut sub = 0;
            while sub + queries.len() <= len {
                let candidate: Option<Vec<(Vec<i32>, usize)>> = (0..queries.len())
                    .map(|query| {
                        parse_query(&queries[query], offset + sub + query, ratio, block_topk)
                    })
                    .collect();
                if let Some(candidate) = candidate {
                    parsed = Some(candidate);
                    base = Some(offset + sub);
                    break 'find;
                }
                sub += stride;
            }
        }
        let (parsed, base) = match (parsed, base) {
            (Some(parsed), Some(base)) => (parsed, base),
            _ => panic!(
                "call {call}: {} recorded queries do not fit any {CHUNK}-token chunk at ratio \
                 {ratio}, block_topk {block_topk}",
                queries.len()
            ),
        };
        let slot = slot_in_base.entry(base).or_insert(0);
        let layer = *qsa_layers.get(*slot).unwrap_or_else(|| {
            panic!(
                "call {call}: chunk {base} has more QSA calls than the {} QSA layers",
                qsa_layers.len()
            )
        });
        *slot += 1;
        assert!(
            seen.insert((layer, base)),
            "call {call}: layer {layer} chunk {base} recorded two selections"
        );
        let row = rows.entry((layer, base)).or_default();
        for sub in parsed.chunks(SUB_BATCH) {
            let mut by_key: HashMap<(&[i32], usize), usize> = HashMap::new();
            let mut by_blocks: HashMap<&[i32], usize> = HashMap::new();
            let mut by_set: HashMap<&[i32], usize> = HashMap::new();
            let mut sorted_sets: Vec<Vec<i32>> = Vec::with_capacity(sub.len());
            for (blocks, tail_start) in sub {
                *by_key.entry((blocks.as_slice(), *tail_start)).or_default() += 1;
                *by_blocks.entry(blocks.as_slice()).or_default() += 1;
                let mut set = blocks.clone();
                set.sort_unstable();
                sorted_sets.push(set);
            }
            for set in &sorted_sets {
                *by_set.entry(set.as_slice()).or_default() += 1;
            }
            for pair in sub.windows(2) {
                let (left_blocks, left_tail) = (&pair[0].0, pair[0].1);
                let (right_blocks, right_tail) = (&pair[1].0, pair[1].1);
                row.adjacent_pairs += 1;
                if left_blocks == right_blocks {
                    row.block_only_matches += 1;
                    if left_tail == right_tail {
                        row.adjacent_matches += 1;
                    }
                }
            }
            for pair in sorted_sets.windows(2) {
                let (left, right) = (pair[0].as_slice(), pair[1].as_slice());
                if left == right {
                    row.adjacent_set_matches += 1;
                }
                row.adjacent_jaccard_ppm += jaccard_ppm(left, right);
            }
            for count in by_key.values() {
                row.any_matches += count * (count - 1) / 2;
            }
            row.any_pairs += sub.len() * (sub.len() - 1) / 2;
            for count in by_blocks.values() {
                row.largest_group = row.largest_group.max(*count);
            }
            for count in by_set.values() {
                row.largest_set_group = row.largest_set_group.max(*count);
            }
        }
    }

    let percent = |hits: usize, total: usize| {
        if total == 0 {
            0.0
        } else {
            100.0 * hits as f64 / total as f64
        }
    };
    let jaccard = |sum_ppm: u64, pairs: usize| {
        if pairs == 0 {
            0.0
        } else {
            (sum_ppm as f64 / pairs as f64) / 10_000.0
        }
    };
    eprintln!(
        "PAIR_RATE table: adjacent = (q, q+1) in a {SUB_BATCH}-query sub-batch with identical \
         complete blocks in score order and the same visible-tail start; any = same over every \
         pair in the sub-batch; group = largest set of queries with identical complete blocks; \
         set = adjacent pairs whose block set matches ignoring order; jac = mean adjacent \
         block-set Jaccard; setgrp = largest group sharing a block set"
    );
    eprintln!(
        "{:>5} {:>6} {:>8} {:>10} {:>10} {:>6} {:>8} {:>7} {:>7}",
        "layer", "chunk", "pairs", "adjacent%", "any%", "group", "set%", "jac%", "setgrp"
    );
    for ((layer, base), row) in &rows {
        eprintln!(
            "{:>5} {:>6} {:>8} {:>9.2}% {:>9.2}% {:>6} {:>7.2}% {:>6.1}% {:>7}",
            layer,
            base,
            row.adjacent_pairs,
            percent(row.adjacent_matches, row.adjacent_pairs),
            percent(row.any_matches, row.any_pairs),
            row.largest_group,
            percent(row.adjacent_set_matches, row.adjacent_pairs),
            jaccard(row.adjacent_jaccard_ppm, row.adjacent_pairs),
            row.largest_set_group
        );
    }

    let mut per_layer: BTreeMap<usize, PairRow> = BTreeMap::new();
    for ((layer, _), row) in &rows {
        let total = per_layer.entry(*layer).or_default();
        total.adjacent_matches += row.adjacent_matches;
        total.adjacent_pairs += row.adjacent_pairs;
        total.block_only_matches += row.block_only_matches;
        total.adjacent_set_matches += row.adjacent_set_matches;
        total.adjacent_jaccard_ppm += row.adjacent_jaccard_ppm;
        total.any_matches += row.any_matches;
        total.any_pairs += row.any_pairs;
        total.largest_group = total.largest_group.max(row.largest_group);
        total.largest_set_group = total.largest_set_group.max(row.largest_set_group);
    }
    eprintln!(
        "{:>5} {:>9} {:>10} {:>10} {:>6} {:>8} {:>7} {:>7}",
        "layer", "pairs", "adjacent%", "any%", "group", "set%", "jac%", "setgrp"
    );
    for (layer, row) in &per_layer {
        eprintln!(
            "{:>5} {:>9} {:>9.2}% {:>9.2}% {:>6} {:>7.2}% {:>6.1}% {:>7}",
            layer,
            row.adjacent_pairs,
            percent(row.adjacent_matches, row.adjacent_pairs),
            percent(row.any_matches, row.any_pairs),
            row.largest_group,
            percent(row.adjacent_set_matches, row.adjacent_pairs),
            jaccard(row.adjacent_jaccard_ppm, row.adjacent_pairs),
            row.largest_set_group
        );
    }

    let adjacent_pairs: usize = rows.values().map(|row| row.adjacent_pairs).sum();
    let adjacent_matches: usize = rows.values().map(|row| row.adjacent_matches).sum();
    let block_only_matches: usize = rows.values().map(|row| row.block_only_matches).sum();
    let any_pairs: usize = rows.values().map(|row| row.any_pairs).sum();
    let any_matches: usize = rows.values().map(|row| row.any_matches).sum();
    let adjacent_set_matches: usize = rows.values().map(|row| row.adjacent_set_matches).sum();
    let adjacent_jaccard_ppm: u64 = rows.values().map(|row| row.adjacent_jaccard_ppm).sum();
    let largest_group: usize = rows
        .values()
        .map(|row| row.largest_group)
        .max()
        .unwrap_or(0);
    let largest_set_group: usize = rows
        .values()
        .map(|row| row.largest_set_group)
        .max()
        .unwrap_or(0);
    assert!(adjacent_pairs > 0, "no adjacent pair was measured");
    let p = adjacent_matches as f64 / adjacent_pairs as f64;
    assert!(p.is_finite());
    eprintln!(
        "PAIR_RATE overall: chunks {}, layer-chunks {}, adjacent {}/{} = p {p:.4}, \
         blocks only {:.4}, any pair {}/{} = {:.4}, largest group {largest_group}",
        slot_in_base.len(),
        rows.len(),
        adjacent_matches,
        adjacent_pairs,
        block_only_matches as f64 / adjacent_pairs as f64,
        any_matches,
        any_pairs,
        any_matches as f64 / any_pairs as f64
    );
    eprintln!(
        "PAIR_RATE sets: adjacent block-set identical {}/{} = {:.4}, mean Jaccard {:.4}, \
         largest set group {largest_set_group}",
        adjacent_set_matches,
        adjacent_pairs,
        adjacent_set_matches as f64 / adjacent_pairs as f64,
        adjacent_jaccard_ppm as f64 / adjacent_pairs as f64 / 1_000_000.0
    );
    eprintln!(
        "PAIR_RATE estimate: at f = 1 the pairwise gather bound is 1.945 * p = {:.3} s of a \
         14.84 s prefill",
        1.945 * p
    );
}
