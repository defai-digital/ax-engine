use std::collections::BTreeMap;

#[cfg(test)]
use ax_engine_core::RequestSnapshot;
use ax_engine_core::{
    PrefillHints, RequestMultimodalInputs, RequestState, RouteMetadata, SamplingParams, StopReason,
};
use serde::{Deserialize, Serialize};

use crate::backend::RuntimeReport;
use crate::request::{EngineStepReport, SessionRequestReport, SessionRequestState};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GenerateRequest {
    pub model_id: String,
    pub input_tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_text: Option<String>,
    #[serde(default, skip_serializing_if = "RequestMultimodalInputs::is_empty")]
    pub multimodal_inputs: RequestMultimodalInputs,
    pub max_output_tokens: u32,
    #[serde(default)]
    pub sampling: GenerateSampling,
    /// Strings that terminate generation early. The matching string is excluded
    /// from the output. Empty vec means no early stop strings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<String>,
    /// Typed prefill hints (semantic snapshot cut points) derived from the
    /// rendered prompt's full tokenization. Not part of `metadata`.
    #[serde(default, skip_serializing_if = "PrefillHints::is_empty")]
    pub prefill_hints: PrefillHints,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GenerateResponse {
    pub request_id: u64,
    pub model_id: String,
    pub prompt_tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_text: Option<String>,
    pub output_tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output_token_logprobs: Vec<Option<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_text: Option<String>,
    /// Token count reported by a text-only delegated backend when token arrays are not available.
    /// When set, takes precedence over `prompt_tokens.len()` for usage reporting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_token_count: Option<u32>,
    /// Token count reported by a text-only delegated backend when token arrays are not available.
    /// When set, takes precedence over `output_tokens.len()` for usage reporting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_token_count: Option<u32>,
    pub status: GenerateStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<GenerateFinishReason>,
    pub step_count: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_step: Option<u64>,
    pub route: GenerateRouteReport,
    pub runtime: RuntimeReport,
    /// Versioned, monotonic timing and acceleration telemetry. Native streams
    /// populate this at the SDK boundary so desktop and server clients use the
    /// same generation-speed denominator.
    #[serde(default)]
    pub performance: GeneratePerformanceReport,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GenerateStreamRequestEvent {
    pub request: SessionRequestReport,
    pub runtime: RuntimeReport,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GenerateStreamStepEvent {
    pub request: SessionRequestReport,
    pub step: EngineStepReport,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub delta_tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub delta_token_logprobs: Vec<Option<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_text: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GenerateStreamResponseEvent {
    pub response: GenerateResponse,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case", tag = "event", content = "data")]
// Keep the wire schema unboxed so SDK, Python, and SSE callers see the same
// event payload shape even though the terminal response is the largest variant.
#[allow(clippy::large_enum_variant)]
pub enum GenerateStreamEvent {
    Request(GenerateStreamRequestEvent),
    Step(GenerateStreamStepEvent),
    Response(GenerateStreamResponseEvent),
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize, Default)]
pub struct GenerateRouteReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_plan: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention_route: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix_cache_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub barrier_mode: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub crossover_decisions: BTreeMap<String, u32>,
}

impl GenerateRouteReport {
    pub(crate) fn with_execution_plan(plan: impl Into<String>) -> Self {
        Self {
            execution_plan: Some(plan.into()),
            attention_route: None,
            kv_mode: None,
            prefix_cache_path: None,
            barrier_mode: None,
            crossover_decisions: Default::default(),
        }
    }

    pub(crate) fn from_route(route: &RouteMetadata) -> Self {
        let crossover_decisions = route
            .crossover_decisions
            .iter()
            .filter(|(key, _)| !ax_engine_core::scheduler::is_request_scoped_internal_decision(key))
            .cloned()
            .collect::<BTreeMap<_, _>>();

        Self {
            execution_plan: route.execution_plan.clone(),
            attention_route: route.attention_route.clone(),
            kv_mode: route.kv_mode.clone(),
            prefix_cache_path: route.prefix_cache_path.clone(),
            barrier_mode: route.barrier_mode.clone(),
            crossover_decisions,
        }
    }

    /// Returns the raw numeric value for a route decision key, if present.
    pub fn decision(&self, key: &str) -> Option<u32> {
        self.crossover_decisions.get(key).copied()
    }

    #[cfg(test)]
    /// Returns the MLA latent KV dimension for this request, when reported by the MLX model route.
    pub(crate) fn mla_kv_latent_dim(&self) -> Option<u32> {
        self.decision(ax_engine_core::ROUTE_DECISION_AX_MLX_MODEL_MLA_KV_LATENT_DIM)
    }

    #[cfg(test)]
    /// Returns the number of active MoE experts selected per token, when reported by the route.
    pub(crate) fn moe_active_experts(&self) -> Option<u32> {
        self.decision(ax_engine_core::ROUTE_DECISION_AX_MLX_MODEL_MOE_ACTIVE_EXPERTS)
    }
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct GenerateMtpReport {
    pub available: bool,
    pub requested: bool,
    pub active: bool,
    pub direct_fallback_steps: u32,
    pub draft_tokens: u32,
    pub accepted_tokens: u32,
    pub decode_steps: u32,
}

impl GenerateMtpReport {
    pub(crate) fn from_route(route: &GenerateRouteReport) -> Self {
        let decision = |key| route.decision(key).unwrap_or_default();
        let decode_steps = decision("ax_mtp_decode_steps");
        Self {
            available: decision("ax_mtp_available") != 0,
            requested: decision("ax_mtp_requested") != 0,
            active: decode_steps != 0,
            direct_fallback_steps: decision("ax_mtp_direct_fallback_steps"),
            draft_tokens: decision("ax_mtp_draft_tokens"),
            accepted_tokens: decision("ax_mtp_accepted_tokens"),
            decode_steps,
        }
    }

    #[cfg(test)]
    pub(crate) fn acceptance_rate(&self) -> Option<f64> {
        (self.draft_tokens != 0)
            .then(|| f64::from(self.accepted_tokens) / f64::from(self.draft_tokens))
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct GeneratePerformanceReport {
    pub metrics_version: u32,
    /// Complete stream time measured with a monotonic clock at the SDK boundary.
    pub total_time_us: u64,
    /// Stream creation to the first committed output token or text delta.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_to_first_token_us: Option<u64>,
    /// Authoritative throughput denominator. For autoregressive generation this
    /// starts at the first committed output boundary; block diffusion uses the
    /// complete generation interval because work finishes before block drain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_time_us: Option<u64>,
    /// Tokens generated during `generation_time_us`. This excludes the initial
    /// autoregressive output batch and counts all block-diffusion output tokens.
    pub generation_token_count: u32,
    /// Native prompt-evaluation time accumulated through the step that commits
    /// the first autoregressive output. This excludes time a stream consumer
    /// spends between pulls. Block diffusion has no separate prompt phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_eval_time_us: Option<u64>,
    /// MLX runner portion of `prompt_eval_time_us`, excluding engine scheduler
    /// and request-bookkeeping work.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_runner_time_us: Option<u64>,
    /// Native output-token evaluation time after the first autoregressive
    /// output boundary. Block diffusion includes all native generation work.
    /// This is comparable to Ollama's `eval_duration`; unlike
    /// `generation_time_us`, it excludes tokenizer, IPC, and caller backpressure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_eval_time_us: Option<u64>,
    /// MLX runner portion of `model_eval_time_us`. This matches AX Engine's
    /// low-level benchmark denominator and is useful for separating runner
    /// throughput from engine and client overhead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_runner_time_us: Option<u64>,
    /// Output tokens produced during `model_eval_time_us`, excluding the first
    /// autoregressive output batch and counting the full block-diffusion output.
    /// This is comparable to Ollama's `eval_count`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_eval_token_count: Option<u32>,
    #[serde(default)]
    pub mtp: GenerateMtpReport,
}

impl Default for GeneratePerformanceReport {
    fn default() -> Self {
        Self {
            metrics_version: 2,
            total_time_us: 0,
            time_to_first_token_us: None,
            generation_time_us: None,
            generation_token_count: 0,
            prompt_eval_time_us: None,
            prompt_runner_time_us: None,
            model_eval_time_us: None,
            model_runner_time_us: None,
            model_eval_token_count: None,
            mtp: GenerateMtpReport::default(),
        }
    }
}

impl GeneratePerformanceReport {
    #[cfg(test)]
    pub(crate) fn generation_tokens_per_second(&self) -> Option<f64> {
        let (token_count, time_us) = match (self.model_eval_token_count, self.model_eval_time_us) {
            (Some(token_count), Some(time_us)) => (token_count, time_us),
            _ => (self.generation_token_count, self.generation_time_us?),
        };
        (time_us != 0 && token_count != 0)
            .then(|| f64::from(token_count) * 1_000_000.0 / time_us as f64)
    }

    #[cfg(test)]
    /// End-to-end stream delivery speed after the first autoregressive output
    /// boundary (or over the full block-diffusion request). This includes
    /// consumer decoding, IPC, and backpressure between stream pulls.
    pub(crate) fn delivery_tokens_per_second(&self) -> Option<f64> {
        let generation_time_us = self.generation_time_us?;
        (generation_time_us != 0 && self.generation_token_count != 0).then(|| {
            f64::from(self.generation_token_count) * 1_000_000.0 / generation_time_us as f64
        })
    }

    #[cfg(test)]
    pub(crate) fn runner_tokens_per_second(&self) -> Option<f64> {
        let time_us = self.model_runner_time_us?;
        let token_count = self.model_eval_token_count?;
        (time_us != 0 && token_count != 0)
            .then(|| f64::from(token_count) * 1_000_000.0 / time_us as f64)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerateStatus {
    Pending,
    Finished,
    Cancelled,
    Failed,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerateFinishReason {
    Stop,
    MaxOutputTokens,
    ContentFilter,
    Cancelled,
    Error,
}

/// Map a delegated backend's finish reason onto the response status. Error and
/// ContentFilter terminations are failures (the response carries the mapped
/// finish reason plus the report's `last_error`), Cancelled stays cancelled,
/// and everything else (including no finish reason) is a normal finish.
pub(crate) fn generate_status_from_finish_reason(
    finish_reason: Option<GenerateFinishReason>,
) -> GenerateStatus {
    match finish_reason {
        Some(GenerateFinishReason::Error) | Some(GenerateFinishReason::ContentFilter) => {
            GenerateStatus::Failed
        }
        Some(GenerateFinishReason::Cancelled) => GenerateStatus::Cancelled,
        _ => GenerateStatus::Finished,
    }
}

/// Map a delegated backend's terminal `stop`/`stop_type` pair onto the SDK
/// finish reason. One shared mapping serves both the blocking and streaming
/// llama.cpp paths — they previously diverged, and the streaming copy lacked
/// `"word"`, so stop-string terminations were reported as errors.
pub(crate) fn finish_reason_from_stop_type(
    stop: bool,
    stop_type: Option<&str>,
) -> Option<GenerateFinishReason> {
    if !stop {
        return None;
    }
    match stop_type {
        // llama.cpp reports "limit"; OpenAI-compatible servers (vLLM,
        // mistral.rs, mlx) report "length".
        Some("limit" | "length") => Some(GenerateFinishReason::MaxOutputTokens),
        // "eos" = natural end of sequence, "word" = llama.cpp stop-string
        // match, "stop" = the OpenAI-compatible equivalent. A terminal chunk
        // without a stop_type is a normal completion.
        Some("eos" | "word" | "stop") | None => Some(GenerateFinishReason::Stop),
        Some("content_filter") => Some(GenerateFinishReason::ContentFilter),
        Some(unknown) => {
            tracing::warn!(
                stop_type = unknown,
                "delegated backend returned unknown stop_type; reporting error finish reason"
            );
            Some(GenerateFinishReason::Error)
        }
    }
}

/// Map a terminal OpenAI-style `finish_reason` string onto the SDK finish
/// reason. One shared mapping serves the delegated compatibility adapters
/// (llama.cpp server chat completions, mlx-lm); `adapter` names the caller in
/// the unknown-reason warning. An empty or absent reason is a non-terminal
/// chunk, tool-call terminations are clean stops, and an unknown non-empty
/// reason (for example `abort`) is a reported error rather than a clean finish
/// with no reason.
pub(crate) fn finish_reason_from_openai_reason(
    value: Option<&str>,
    adapter: &str,
) -> Option<GenerateFinishReason> {
    match value {
        Some("stop") => Some(GenerateFinishReason::Stop),
        Some("length") => Some(GenerateFinishReason::MaxOutputTokens),
        Some("content_filter") => Some(GenerateFinishReason::ContentFilter),
        // A tool-call or function-call terminal is a normal stop, mirroring the
        // OpenAI chat completion stream adapter, not an unknown reason.
        Some("tool_calls" | "function_call") => Some(GenerateFinishReason::Stop),
        Some("") | None => None,
        Some(unknown) => {
            tracing::warn!(
                adapter,
                finish_reason = unknown,
                "delegated adapter returned unknown OpenAI finish_reason; reporting error finish reason"
            );
            Some(GenerateFinishReason::Error)
        }
    }
}

/// Admission result for the requested native JSON constraint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JsonConstraintStatus {
    Disabled,
    Enforced,
    PostHocValidationRequired,
}

/// Immutable compiled request contract. The source schema is retained to detect
/// mutation of the public sampling fields after preparation.
#[derive(Clone, Debug)]
pub struct PreparedJsonConstraint {
    schema: serde_json::Value,
    strict: bool,
    budget: bool,
    grammar: Option<std::sync::Arc<ax_engine_core::grammar::JsonGrammar>>,
    status: JsonConstraintStatus,
}

impl PreparedJsonConstraint {
    pub fn schema(&self) -> &serde_json::Value {
        &self.schema
    }
    pub fn has_grammar(&self) -> bool {
        self.grammar.is_some()
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GenerateSampling {
    #[serde(default)]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default)]
    pub top_k: u32,
    /// Minimum probability threshold for nucleus sampling.
    /// Tokens with probability < min_p * max_token_probability are discarded.
    /// None / 0.0 disables min-p filtering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f32,
    /// Number of most-recent tokens considered when applying repetition penalty.
    /// None lets each backend use its own default (typically 64 for llama.cpp, 20 for mlx-lm).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_context_size: Option<u32>,
    /// OpenAI-style presence penalty over generated tokens (0 disables).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub presence_penalty: f32,
    /// OpenAI-style frequency penalty over generated tokens (0 disables).
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub frequency_penalty: f32,
    /// N-gram size that must not repeat. Zero disables the processor.
    #[serde(default)]
    pub no_repeat_ngram_size: u32,
    /// Maximum recent token history inspected for repeated n-grams.
    #[serde(default = "default_ngram_window")]
    pub ngram_window: u32,
    /// OpenAI-style `logit_bias`: token id -> bias added to its logit
    /// (JSON keys are token-id strings). Empty disables it.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub logit_bias: std::collections::BTreeMap<u32, f32>,
    /// JSON Schema every generated answer must follow (`response_format`
    /// json_schema; `{"type":"object"}` for json_object). Native MLX
    /// sessions constrain decoding to it; a schema the grammar compiler
    /// cannot enforce exactly is left to the caller's post-hoc validation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<serde_json::Value>,
    /// Reject constraints that cannot be fully enforced before enqueue.
    /// False preserves the caller-owned post-hoc validation contract.
    #[serde(default, skip_serializing_if = "is_false")]
    pub json_schema_strict: bool,
    /// Opt in to tokenizer-aware JSON completion within the output budget.
    /// Requires a fully enforced schema and native MLX; an infeasible budget
    /// or bounded-search exhaustion fails explicitly without fabricated text.
    #[serde(default, skip_serializing_if = "is_false")]
    pub grammar_budget: bool,
    #[serde(skip)]
    pub prepared_json_constraint: Option<PreparedJsonConstraint>,
    #[serde(default)]
    pub seed: u64,
    /// True when `seed` was explicitly supplied, including zero. Non-zero
    /// seeds are treated as explicit without this flag; set it to make
    /// `seed: 0` a reproducible request.
    #[serde(default, skip_serializing_if = "is_false")]
    pub seed_explicit: bool,
    /// Per-request deterministic override. `None` inherits the session default.
    /// This flag is independent from `seed`: a seed stabilizes the RNG stream
    /// for sampling-capable backends, while deterministic controls whether AX
    /// asks the native engine to use deterministic execution behavior.
    #[serde(default)]
    pub deterministic: Option<bool>,
    /// When true, native generation ignores model EOS / terminal token ids and
    /// stops only at `max_output_tokens` or explicit cancellation/error. This
    /// is intended for fixed-token benchmark runs; production callers should
    /// leave it at the default `false`.
    #[serde(default, skip_serializing_if = "is_false")]
    pub ignore_eos: bool,
}

impl Default for GenerateSampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: None,
            repetition_penalty: 1.0,
            repetition_context_size: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            no_repeat_ngram_size: 0,
            ngram_window: 128,
            logit_bias: std::collections::BTreeMap::new(),
            json_schema: None,
            json_schema_strict: false,
            grammar_budget: false,
            prepared_json_constraint: None,
            seed: 0,
            seed_explicit: false,
            deterministic: None,
            ignore_eos: false,
        }
    }
}

impl GenerateSampling {
    pub fn prepare_json_constraint(&mut self) -> Result<JsonConstraintStatus, String> {
        if self.grammar_budget && self.ignore_eos {
            self.prepared_json_constraint = None;
            return Err("grammar_budget requires EOS stopping".to_string());
        }
        let Some(schema) = self.json_schema.as_ref() else {
            self.prepared_json_constraint = None;
            if self.grammar_budget {
                return Err("grammar_budget requires json_schema".to_string());
            }
            return Ok(JsonConstraintStatus::Disabled);
        };
        if let Some(prepared) = self.prepared_json_constraint.as_ref()
            && prepared.schema == *schema
            && prepared.strict == self.json_schema_strict
            && prepared.budget == self.grammar_budget
        {
            return Ok(prepared.status);
        }
        self.prepared_json_constraint = None;
        let strict = ax_engine_core::grammar::JsonGrammar::validate_strict_schema(schema);
        if self.json_schema_strict || self.grammar_budget {
            strict.as_ref().map_err(ToString::to_string)?;
        }
        let compiled = ax_engine_core::grammar::JsonGrammar::from_schema(schema);
        let status = if strict.is_ok() && compiled.is_ok() {
            JsonConstraintStatus::Enforced
        } else {
            JsonConstraintStatus::PostHocValidationRequired
        };
        let grammar = match compiled {
            Ok(grammar) => Some(std::sync::Arc::new(
                grammar.with_completion_budget(self.grammar_budget),
            )),
            Err(error) if self.json_schema_strict || self.grammar_budget => {
                return Err(error.to_string());
            }
            Err(_) => None,
        };
        self.prepared_json_constraint = Some(PreparedJsonConstraint {
            schema: schema.clone(),
            strict: self.json_schema_strict,
            budget: self.grammar_budget,
            grammar,
            status,
        });
        Ok(status)
    }

    /// Set `seed` and mark it explicit, so `seed: 0` is reproducible.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self.seed_explicit = true;
        self
    }

    pub(crate) fn effective_deterministic(&self, default_deterministic: bool) -> bool {
        self.deterministic.unwrap_or(default_deterministic)
    }

    pub(crate) fn into_core(
        mut self,
        default_deterministic: bool,
    ) -> Result<SamplingParams, String> {
        let status = self.prepare_json_constraint()?;
        if status == JsonConstraintStatus::PostHocValidationRequired {
            tracing::warn!(
                "JSON constraint requires caller-owned post-hoc validation; use json_schema_strict to reject unsupported constraints"
            );
        }
        let deterministic = self.effective_deterministic(default_deterministic);
        Ok(SamplingParams {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
            repetition_context_size: self.repetition_context_size,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            no_repeat_ngram_size: self.no_repeat_ngram_size,
            ngram_window: self.ngram_window,
            logit_bias: self.logit_bias.into_iter().collect(),
            json_grammar: self
                .prepared_json_constraint
                .and_then(|prepared| prepared.grammar),
            seed: self.seed,
            seed_explicit: self.seed_explicit || self.seed != 0,
            deterministic,
            ignore_eos: self.ignore_eos,
        })
    }
}

const fn default_ngram_window() -> u32 {
    128
}

impl GenerateResponse {
    /// Returns a prompt token count only when AX has an authoritative source for it:
    /// either explicit backend-reported usage or a concrete prompt token array.
    pub fn known_prompt_token_count(&self) -> Option<u32> {
        self.prompt_token_count.or_else(|| {
            if !self.prompt_tokens.is_empty() {
                Some(self.prompt_tokens.len() as u32)
            } else {
                None
            }
        })
    }

    /// Returns a completion token count only when AX has an authoritative source for it:
    /// either explicit backend-reported usage or a concrete output token array.
    pub fn known_output_token_count(&self) -> Option<u32> {
        self.output_token_count.or_else(|| {
            if !self.output_tokens.is_empty() {
                Some(self.output_tokens.len() as u32)
            } else {
                None
            }
        })
    }

    pub fn known_usage(&self) -> Option<(u32, u32)> {
        Some((
            self.known_prompt_token_count()?,
            self.known_output_token_count()?,
        ))
    }

    /// Authoritative prompt token count. Prefers backend-reported counts (delegated backends)
    /// over token array length (native MLX backend). Returns None only when neither is available.
    pub fn prompt_tokens_used(&self) -> Option<u32> {
        self.known_prompt_token_count()
    }

    #[cfg(test)]
    pub(crate) fn from_snapshot(
        snapshot: RequestSnapshot,
        step_count: u64,
        ttft_step: Option<u64>,
        runtime: RuntimeReport,
    ) -> Self {
        let status = GenerateStatus::from_request_state(snapshot.state);
        let finish_reason =
            GenerateFinishReason::from_request_state(snapshot.state, snapshot.terminal_stop_reason);

        let route = GenerateRouteReport::from_route(&snapshot.route_metadata_hint);
        let mtp = GenerateMtpReport::from_route(&route);

        Self {
            request_id: snapshot.request_id.0,
            model_id: snapshot.model_id.0,
            prompt_tokens: snapshot.prompt_tokens,
            prompt_text: None,
            output_tokens: snapshot.generated_tokens,
            output_token_logprobs: snapshot.generated_token_logprobs,
            output_text: None,
            prompt_token_count: None,
            output_token_count: None,
            status,
            finish_reason,
            step_count,
            ttft_step,
            route,
            runtime,
            performance: GeneratePerformanceReport {
                mtp,
                ..GeneratePerformanceReport::default()
            },
        }
    }

    pub(crate) fn from_report(
        report: SessionRequestReport,
        step_count: u64,
        ttft_step: Option<u64>,
        runtime: RuntimeReport,
    ) -> Self {
        let status = GenerateStatus::from_session_state(report.state);
        let finish_reason = report.finish_reason.or_else(|| {
            GenerateFinishReason::from_session_state(report.state, report.terminal_stop_reason)
        });

        let mtp = GenerateMtpReport::from_route(&report.route);

        Self {
            request_id: report.request_id,
            model_id: report.model_id,
            prompt_tokens: report.prompt_tokens,
            prompt_text: None,
            output_tokens: report.output_tokens,
            output_token_logprobs: report.output_token_logprobs,
            output_text: None,
            prompt_token_count: None,
            output_token_count: None,
            status,
            finish_reason,
            step_count,
            ttft_step,
            route: report.route,
            runtime,
            performance: GeneratePerformanceReport {
                mtp,
                ..GeneratePerformanceReport::default()
            },
        }
    }
}

impl GenerateStreamEvent {
    pub fn event_name(&self) -> &'static str {
        match self {
            Self::Request(_) => "request",
            Self::Step(_) => "step",
            Self::Response(_) => "response",
        }
    }
}

impl GenerateStatus {
    #[cfg(test)]
    pub(crate) fn from_request_state(state: RequestState) -> Self {
        match state {
            RequestState::Finished => Self::Finished,
            RequestState::Cancelled => Self::Cancelled,
            RequestState::Failed => Self::Failed,
            RequestState::Waiting
            | RequestState::Runnable
            | RequestState::BlockedOnMemory
            | RequestState::Running => Self::Pending,
        }
    }

    pub(crate) fn from_session_state(state: SessionRequestState) -> Self {
        match state {
            SessionRequestState::Finished => Self::Finished,
            SessionRequestState::Cancelled => Self::Cancelled,
            SessionRequestState::Failed => Self::Failed,
            SessionRequestState::Waiting
            | SessionRequestState::Runnable
            | SessionRequestState::BlockedOnMemory
            | SessionRequestState::Running => Self::Pending,
        }
    }
}

impl GenerateFinishReason {
    pub(crate) fn from_request_state(
        state: RequestState,
        terminal_stop_reason: Option<StopReason>,
    ) -> Option<Self> {
        match state {
            RequestState::Finished => match terminal_stop_reason {
                Some(StopReason::EosToken) | Some(StopReason::LoopDetected) => Some(Self::Stop),
                Some(StopReason::MaxOutputTokens) | None => Some(Self::MaxOutputTokens),
                Some(StopReason::Cancelled) => Some(Self::Cancelled),
                Some(StopReason::Error) => Some(Self::Error),
            },
            RequestState::Cancelled => Some(Self::Cancelled),
            RequestState::Failed => Some(Self::Error),
            RequestState::Waiting
            | RequestState::Runnable
            | RequestState::BlockedOnMemory
            | RequestState::Running => None,
        }
    }

    pub(crate) fn from_session_state(
        state: SessionRequestState,
        terminal_stop_reason: Option<StopReason>,
    ) -> Option<Self> {
        match state {
            SessionRequestState::Finished => match terminal_stop_reason {
                Some(StopReason::EosToken) | Some(StopReason::LoopDetected) => Some(Self::Stop),
                Some(StopReason::MaxOutputTokens) | None => Some(Self::MaxOutputTokens),
                Some(StopReason::Cancelled) => Some(Self::Cancelled),
                Some(StopReason::Error) => Some(Self::Error),
            },
            SessionRequestState::Cancelled => Some(Self::Cancelled),
            SessionRequestState::Failed => Some(Self::Error),
            SessionRequestState::Waiting
            | SessionRequestState::Runnable
            | SessionRequestState::BlockedOnMemory
            | SessionRequestState::Running => None,
        }
    }
}

const fn default_top_p() -> f32 {
    1.0
}

fn is_zero_f32(value: &f32) -> bool {
    *value == 0.0
}

const fn default_repetition_penalty() -> f32 {
    1.0
}

fn is_false(value: &bool) -> bool {
    !*value
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::backend::{CapabilityReport, ResolutionPolicy, SelectedBackend, SupportTier};
    use crate::request::{SessionRequestReport, SessionRequestState};
    use ax_engine_core::StopReason;

    fn runtime_report(
        selected_backend: SelectedBackend,
        capabilities: CapabilityReport,
        fallback_reason: Option<&str>,
    ) -> RuntimeReport {
        let (support_tier, resolution_policy) = match selected_backend {
            SelectedBackend::Mlx => (SupportTier::MlxPreview, ResolutionPolicy::MlxOnly),
            SelectedBackend::MlxLmDelegated => (
                SupportTier::MlxLmDelegated,
                ResolutionPolicy::AllowMlxLmDelegated,
            ),
            SelectedBackend::LlamaCpp => (SupportTier::LlamaCpp, ResolutionPolicy::AllowLlamaCpp),
        };

        RuntimeReport {
            selected_backend,
            support_tier,
            resolution_policy,
            capabilities,
            fallback_reason: fallback_reason.map(|reason| reason.to_string()),
            host: Default::default(),
            metal_toolchain: Default::default(),
            mlx_runtime: None,
            mlx_model: None,
            delegated_runtime: None,
        }
    }

    #[test]
    fn from_route_drops_request_scoped_internal_keys() {
        use ax_engine_core::scheduler::{
            DFLASH2_DRAFTED_REQUEST_PREFIX, ROUTE_EVIDENCE_REQUEST_PREFIX, RouteMetadata,
        };

        let route = RouteMetadata {
            execution_plan: None,
            attention_route: None,
            kv_mode: None,
            prefix_cache_path: None,
            barrier_mode: None,
            crossover_decisions: vec![
                ("ax_mlx_generation_kind".to_string(), 1),
                (format!("{DFLASH2_DRAFTED_REQUEST_PREFIX}7"), 3),
                (format!("{ROUTE_EVIDENCE_REQUEST_PREFIX}7:decode_rounds"), 1),
            ],
        };
        let report = GenerateRouteReport::from_route(&route);
        assert_eq!(report.decision("ax_mlx_generation_kind"), Some(1));
        assert_eq!(report.crossover_decisions.len(), 1);
    }

    #[test]
    fn strict_json_constraints_reject_unsupported_assertions_and_stale_preparation() {
        for schema in [
            serde_json::json!({"type":"number", "minimum": 3}),
            serde_json::json!({"type":"string", "pattern":"^safe$"}),
            serde_json::json!({"type":"object", "properties":{"x": {"type":"number", "minimum":0}}}),
            serde_json::json!({"type":"object", "additionalProperties":{"type":"string"}}),
            serde_json::json!({"type":"string", "const": 7}),
            serde_json::json!({"type":"string", "maxLength": -1}),
            serde_json::json!({"type":"object", "required":[7]}),
            serde_json::json!({"type":"string", "minLength":4294967295_u64}),
            serde_json::json!({"const":7, "enum":[8]}),
        ] {
            let mut sampling = GenerateSampling {
                json_schema: Some(schema),
                json_schema_strict: true,
                ..Default::default()
            };
            assert!(sampling.prepare_json_constraint().is_err());
            assert!(sampling.clone().into_core(false).is_err());
            sampling.json_schema_strict = false;
            assert_eq!(
                sampling.prepare_json_constraint().unwrap(),
                JsonConstraintStatus::PostHocValidationRequired
            );
        }
        let mut sampling = GenerateSampling {
            json_schema: Some(serde_json::json!({"type":"object"})),
            json_schema_strict: true,
            ..Default::default()
        };
        assert_eq!(
            sampling.prepare_json_constraint().unwrap(),
            JsonConstraintStatus::Enforced
        );
        let first = sampling
            .prepared_json_constraint
            .as_ref()
            .unwrap()
            .grammar
            .clone()
            .unwrap();
        let core = sampling.clone().into_core(false).unwrap();
        assert!(std::sync::Arc::ptr_eq(
            &first,
            core.json_grammar.as_ref().unwrap()
        ));
        sampling.json_schema = Some(serde_json::json!({"type":"string", "pattern":"x"}));
        assert!(sampling.prepare_json_constraint().is_err());
        assert!(sampling.prepared_json_constraint.is_none());
        sampling.json_schema = None;
        assert_eq!(
            sampling.prepare_json_constraint().unwrap(),
            JsonConstraintStatus::Disabled
        );
    }

    #[test]
    fn grammar_budget_requires_enforced_schema_and_invalidates_preparation() {
        let mut sampling = GenerateSampling {
            grammar_budget: true,
            ..Default::default()
        };
        assert!(sampling.prepare_json_constraint().is_err());
        sampling.json_schema = Some(serde_json::json!({"type":"string", "pattern":"x"}));
        assert!(sampling.prepare_json_constraint().is_err());
        sampling.json_schema = Some(serde_json::json!({"type":"object"}));
        assert_eq!(
            sampling.prepare_json_constraint().unwrap(),
            JsonConstraintStatus::Enforced
        );
        let enabled = sampling
            .clone()
            .into_core(false)
            .unwrap()
            .json_grammar
            .unwrap();
        assert!(enabled.completion_budget());
        sampling.grammar_budget = false;
        let disabled = sampling
            .clone()
            .into_core(false)
            .unwrap()
            .json_grammar
            .unwrap();
        assert!(!disabled.completion_budget());
        assert!(!std::sync::Arc::ptr_eq(&enabled, &disabled));
        sampling.grammar_budget = true;
        sampling.json_schema = None;
        assert!(sampling.into_core(false).is_err());
    }

    #[test]
    fn sampling_effective_deterministic_inherits_session_default() {
        let sampling = GenerateSampling::default();

        assert!(sampling.effective_deterministic(true));
        assert!(!sampling.effective_deterministic(false));
    }

    #[test]
    fn sampling_effective_deterministic_respects_request_override() {
        let mut sampling = GenerateSampling {
            deterministic: Some(false),
            ..GenerateSampling::default()
        };
        assert!(!sampling.effective_deterministic(true));

        sampling.deterministic = Some(true);
        assert!(sampling.effective_deterministic(false));
    }

    #[test]
    fn sampling_seed_does_not_force_deterministic_override() {
        let sampling = GenerateSampling {
            seed: 42,
            deterministic: None,
            ..GenerateSampling::default()
        };
        let core = sampling.clone().into_core(false).unwrap();

        assert_eq!(core.seed, 42);
        assert!(!sampling.effective_deterministic(false));
        assert!(!core.deterministic);
    }

    #[test]
    fn sampling_with_seed_marks_zero_explicit() {
        let sampling = GenerateSampling::default().with_seed(0);
        assert_eq!(sampling.seed, 0);
        assert!(sampling.seed_explicit);
        let core = sampling.into_core(false).unwrap();

        assert_eq!(core.seed, 0);
        assert!(core.seed_explicit);
    }

    #[test]
    fn sampling_nonzero_seed_is_explicit_without_the_flag() {
        let sampling = GenerateSampling {
            seed: 7,
            ..GenerateSampling::default()
        };
        let core = sampling.into_core(false).unwrap();

        assert_eq!(core.seed, 7);
        assert!(core.seed_explicit);
    }

    #[test]
    fn sampling_into_core_uses_effective_deterministic_override() {
        let sampling = GenerateSampling {
            seed: 42,
            deterministic: Some(true),
            ignore_eos: true,
            ..GenerateSampling::default()
        };
        let core = sampling.into_core(false).unwrap();

        assert_eq!(core.seed, 42);
        assert!(core.deterministic);
        assert!(core.ignore_eos);
    }

    #[test]
    fn route_report_preserves_crossover_decisions() {
        let route = RouteMetadata {
            execution_plan: Some("phase1.qwen3".to_string()),
            attention_route: Some("paged_decode".to_string()),
            kv_mode: Some("paged".to_string()),
            prefix_cache_path: Some("live_request_share".to_string()),
            barrier_mode: None,
            crossover_decisions: vec![
                ("prefix_reused_tokens".to_string(), 64),
                (
                    ax_engine_core::ROUTE_DECISION_AX_MLX_KV_CAPACITY_KIB.to_string(),
                    24,
                ),
                (
                    ax_engine_core::ROUTE_DECISION_AX_MLX_KV_GROWTH_COUNT.to_string(),
                    3,
                ),
                (
                    ax_engine_core::ROUTE_DECISION_AX_MLX_KV_SLIDING_RECLAIMABLE_CAPACITY_KIB
                        .to_string(),
                    8,
                ),
                (
                    ax_engine_core::ROUTE_DECISION_AX_MLX_MODEL_MLA_KV_LATENT_DIM.to_string(),
                    512,
                ),
                (
                    ax_engine_core::ROUTE_DECISION_AX_MLX_MODEL_MOE_ACTIVE_EXPERTS.to_string(),
                    4,
                ),
            ],
        };

        let report = GenerateRouteReport::from_route(&route);

        assert_eq!(
            report.crossover_decisions.get("prefix_reused_tokens"),
            Some(&64)
        );
        assert_eq!(
            report
                .crossover_decisions
                .get(ax_engine_core::ROUTE_DECISION_AX_MLX_KV_CAPACITY_KIB),
            Some(&24)
        );
        assert_eq!(
            report
                .crossover_decisions
                .get(ax_engine_core::ROUTE_DECISION_AX_MLX_KV_GROWTH_COUNT),
            Some(&3)
        );
        assert_eq!(
            report
                .crossover_decisions
                .get(ax_engine_core::ROUTE_DECISION_AX_MLX_KV_SLIDING_RECLAIMABLE_CAPACITY_KIB),
            Some(&8)
        );
        assert_eq!(report.mla_kv_latent_dim(), Some(512));
        assert_eq!(report.moe_active_experts(), Some(4));
        assert_eq!(
            report.prefix_cache_path.as_deref(),
            Some("live_request_share")
        );
    }

    #[test]
    fn response_from_snapshot_reports_mtp_activity_without_inventing_timing() {
        use ax_engine_core::{
            BlockTable, CacheGroupId, ModelId, RequestId, RequestRecord, RequestSubmission,
            SequenceNo,
        };

        let record = RequestRecord::new(
            RequestSubmission {
                prefill_hints: Default::default(),
                request_id: RequestId(1),
                model_id: ModelId("qwen3".to_string()),
                input_tokens: vec![1, 2],
                multimodal_inputs: Default::default(),
                sampling_params: Default::default(),
                max_output_tokens: 8,
                arrival_sequence: SequenceNo(1),
                metadata: None,
            },
            BlockTable::empty(CacheGroupId(0)),
        );
        for active in [false, true] {
            let mut snapshot = record.snapshot();
            snapshot.state = RequestState::Finished;
            if active {
                snapshot.route_metadata_hint.crossover_decisions = vec![
                    ("ax_mtp_available".to_string(), 1),
                    ("ax_mtp_requested".to_string(), 1),
                    ("ax_mtp_decode_steps".to_string(), 2),
                    ("ax_mtp_draft_tokens".to_string(), 6),
                    ("ax_mtp_accepted_tokens".to_string(), 4),
                ];
            }
            let response = GenerateResponse::from_snapshot(
                snapshot,
                3,
                Some(2),
                runtime_report(SelectedBackend::Mlx, CapabilityReport::mlx_preview(), None),
            );
            assert_eq!(response.performance.mtp.active, active);
            assert_eq!(response.performance.mtp.requested, active);
            assert_eq!(
                response.performance.mtp.draft_tokens,
                if active { 6 } else { 0 }
            );
            assert_eq!(
                response.performance.mtp.accepted_tokens,
                if active { 4 } else { 0 }
            );
            assert_eq!(response.performance.total_time_us, 0);
        }
    }

    #[test]
    fn response_from_report_preserves_terminal_metadata() {
        let response = GenerateResponse::from_report(
            SessionRequestReport {
                request_id: 9,
                model_id: "qwen3".to_string(),
                state: SessionRequestState::Finished,
                prompt_tokens: vec![1, 2, 3],
                processed_prompt_tokens: 3,
                output_tokens: vec![4, 5],
                output_token_logprobs: vec![Some(-0.25), Some(-0.5)],
                prompt_len: 3,
                output_len: 2,
                max_output_tokens: 2,
                cancel_requested: false,
                execution_plan_ref: Some("phase1.qwen3.paged_decode".to_string()),
                route: GenerateRouteReport {
                    execution_plan: Some("phase1.qwen3.paged_decode".to_string()),
                    attention_route: Some("qwen3_paged_decode".to_string()),
                    kv_mode: Some("paged_metadata".to_string()),
                    prefix_cache_path: None,
                    barrier_mode: Some("serial".to_string()),
                    crossover_decisions: BTreeMap::from([
                        ("ax_mtp_available".to_string(), 1),
                        ("ax_mtp_requested".to_string(), 1),
                        ("ax_mtp_decode_steps".to_string(), 2),
                        ("ax_mtp_draft_tokens".to_string(), 6),
                        ("ax_mtp_accepted_tokens".to_string(), 4),
                    ]),
                },
                finish_reason: Some(GenerateFinishReason::MaxOutputTokens),
                terminal_stop_reason: Some(StopReason::MaxOutputTokens),
                last_error: None,
            },
            3,
            Some(2),
            runtime_report(SelectedBackend::Mlx, CapabilityReport::mlx_preview(), None),
        );

        assert!(response.performance.mtp.active);
        assert!(response.performance.mtp.requested);
        assert_eq!(response.performance.mtp.draft_tokens, 6);
        assert_eq!(response.performance.mtp.accepted_tokens, 4);
        assert_eq!(response.request_id, 9);
        assert_eq!(response.status, GenerateStatus::Finished);
        assert_eq!(
            response.finish_reason,
            Some(GenerateFinishReason::MaxOutputTokens)
        );
        assert_eq!(response.step_count, 3);
        assert_eq!(response.ttft_step, Some(2));
        assert_eq!(response.output_tokens, vec![4, 5]);
        assert_eq!(
            response.output_token_logprobs,
            vec![Some(-0.25), Some(-0.5)]
        );
        assert_eq!(response.prompt_text, None);
        assert_eq!(response.output_text, None);
    }

    #[test]
    fn response_from_report_preserves_stop_finish_reason() {
        let response = GenerateResponse::from_report(
            SessionRequestReport {
                request_id: 10,
                model_id: "qwen3".to_string(),
                state: SessionRequestState::Finished,
                prompt_tokens: vec![1, 2, 3],
                processed_prompt_tokens: 3,
                output_tokens: vec![4],
                output_token_logprobs: vec![Some(-0.125)],
                prompt_len: 3,
                output_len: 1,
                max_output_tokens: 4,
                cancel_requested: false,
                execution_plan_ref: None,
                route: GenerateRouteReport::default(),
                finish_reason: Some(GenerateFinishReason::Stop),
                terminal_stop_reason: Some(StopReason::EosToken),
                last_error: None,
            },
            2,
            Some(2),
            runtime_report(SelectedBackend::Mlx, CapabilityReport::mlx_preview(), None),
        );

        assert_eq!(response.finish_reason, Some(GenerateFinishReason::Stop));

        let looped = GenerateFinishReason::from_request_state(
            RequestState::Finished,
            Some(StopReason::LoopDetected),
        );
        assert_eq!(looped, Some(GenerateFinishReason::Stop));
    }

    #[test]
    fn active_generate_states_report_pending_without_finish_reason() {
        for state in [
            RequestState::Waiting,
            RequestState::Runnable,
            RequestState::BlockedOnMemory,
            RequestState::Running,
        ] {
            assert_eq!(
                GenerateStatus::from_request_state(state),
                GenerateStatus::Pending
            );
            assert_eq!(GenerateFinishReason::from_request_state(state, None), None);
        }

        for state in [
            SessionRequestState::Waiting,
            SessionRequestState::Runnable,
            SessionRequestState::BlockedOnMemory,
            SessionRequestState::Running,
        ] {
            assert_eq!(
                GenerateStatus::from_session_state(state),
                GenerateStatus::Pending
            );
            assert_eq!(GenerateFinishReason::from_session_state(state, None), None);
        }
    }

    #[test]
    fn known_usage_uses_token_arrays_for_token_native_paths() {
        let response = GenerateResponse {
            request_id: 1,
            model_id: "qwen3".to_string(),
            prompt_tokens: vec![1, 2, 3],
            prompt_text: None,
            output_tokens: vec![4, 5],
            output_token_logprobs: vec![None, None],
            output_text: None,
            prompt_token_count: None,
            output_token_count: None,
            status: GenerateStatus::Finished,
            finish_reason: Some(GenerateFinishReason::Stop),
            step_count: 2,
            ttft_step: Some(1),
            route: GenerateRouteReport::default(),
            runtime: runtime_report(SelectedBackend::Mlx, CapabilityReport::mlx_preview(), None),
            performance: GeneratePerformanceReport::default(),
        };

        assert_eq!(response.known_prompt_token_count(), Some(3));
        assert_eq!(response.known_output_token_count(), Some(2));
        assert_eq!(response.known_usage(), Some((3, 2)));
    }

    #[test]
    fn known_usage_prefers_backend_reported_counts_for_text_backends() {
        let response = GenerateResponse {
            request_id: 2,
            model_id: "qwen3".to_string(),
            prompt_tokens: Vec::new(),
            prompt_text: Some("hello".to_string()),
            output_tokens: Vec::new(),
            output_token_logprobs: Vec::new(),
            output_text: Some("world".to_string()),
            prompt_token_count: Some(7),
            output_token_count: Some(3),
            status: GenerateStatus::Finished,
            finish_reason: Some(GenerateFinishReason::Stop),
            step_count: 0,
            ttft_step: None,
            route: GenerateRouteReport::default(),
            runtime: runtime_report(
                SelectedBackend::LlamaCpp,
                CapabilityReport::llama_cpp_baseline(),
                Some("MLX preview not ready"),
            ),
            performance: GeneratePerformanceReport::default(),
        };

        assert_eq!(response.known_prompt_token_count(), Some(7));
        assert_eq!(response.known_output_token_count(), Some(3));
        assert_eq!(response.known_usage(), Some((7, 3)));
    }

    #[test]
    fn known_usage_omits_unknown_text_only_counts() {
        let response = GenerateResponse {
            request_id: 3,
            model_id: "qwen3".to_string(),
            prompt_tokens: Vec::new(),
            prompt_text: Some("hello".to_string()),
            output_tokens: Vec::new(),
            output_token_logprobs: Vec::new(),
            output_text: Some("world".to_string()),
            prompt_token_count: None,
            output_token_count: None,
            status: GenerateStatus::Finished,
            finish_reason: Some(GenerateFinishReason::MaxOutputTokens),
            step_count: 0,
            ttft_step: None,
            route: GenerateRouteReport::with_execution_plan("llama_cpp.blocking_cli"),
            runtime: runtime_report(
                SelectedBackend::LlamaCpp,
                CapabilityReport::llama_cpp_cli_baseline(),
                Some("MLX preview not ready"),
            ),
            performance: GeneratePerformanceReport::default(),
        };

        assert_eq!(response.known_prompt_token_count(), None);
        assert_eq!(response.known_output_token_count(), None);
        assert_eq!(response.known_usage(), None);
    }

    #[test]
    fn known_usage_omits_empty_token_native_output_without_reported_count() {
        let response = GenerateResponse {
            request_id: 4,
            model_id: "qwen3".to_string(),
            prompt_tokens: vec![1, 2, 3],
            prompt_text: None,
            output_tokens: Vec::new(),
            output_token_logprobs: Vec::new(),
            output_text: None,
            prompt_token_count: None,
            output_token_count: None,
            status: GenerateStatus::Finished,
            finish_reason: Some(GenerateFinishReason::MaxOutputTokens),
            step_count: 0,
            ttft_step: None,
            route: GenerateRouteReport::with_execution_plan("mlx.preview"),
            runtime: runtime_report(SelectedBackend::Mlx, CapabilityReport::mlx_preview(), None),
            performance: GeneratePerformanceReport::default(),
        };

        assert_eq!(response.known_prompt_token_count(), Some(3));
        assert_eq!(response.known_output_token_count(), None);
        assert_eq!(response.known_usage(), None);
    }

    #[test]
    fn mtp_report_exposes_actual_route_and_acceptance() {
        let route = GenerateRouteReport {
            crossover_decisions: BTreeMap::from([
                ("ax_mtp_available".to_string(), 1),
                ("ax_mtp_requested".to_string(), 1),
                ("ax_mtp_decode_steps".to_string(), 7),
                ("ax_mtp_draft_tokens".to_string(), 20),
                ("ax_mtp_accepted_tokens".to_string(), 15),
            ]),
            ..GenerateRouteReport::default()
        };

        let mtp = GenerateMtpReport::from_route(&route);
        assert!(mtp.available);
        assert!(mtp.requested);
        assert!(mtp.active);
        assert_eq!(mtp.decode_steps, 7);
        assert_eq!(mtp.acceptance_rate(), Some(0.75));
    }

    #[test]
    fn performance_report_uses_generation_phase_denominator() {
        let performance = GeneratePerformanceReport {
            generation_time_us: Some(2_000_000),
            generation_token_count: 50,
            ..GeneratePerformanceReport::default()
        };

        assert_eq!(performance.generation_tokens_per_second(), Some(25.0));
        assert_eq!(performance.delivery_tokens_per_second(), Some(25.0));
    }

    #[test]
    fn performance_report_prefers_native_model_eval_denominator() {
        let performance = GeneratePerformanceReport {
            generation_time_us: Some(4_000_000),
            generation_token_count: 80,
            model_eval_time_us: Some(2_000_000),
            model_runner_time_us: Some(1_500_000),
            model_eval_token_count: Some(60),
            ..GeneratePerformanceReport::default()
        };

        assert_eq!(performance.generation_tokens_per_second(), Some(30.0));
        assert_eq!(performance.delivery_tokens_per_second(), Some(20.0));
        assert_eq!(performance.runner_tokens_per_second(), Some(40.0));
    }
}
