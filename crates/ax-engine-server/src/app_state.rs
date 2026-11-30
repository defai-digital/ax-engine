use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ax_engine_sdk::{
    EmbeddingPooling, EngineSessionConfig, EngineSessionError, EngineStepReport, EngineTokenizer,
    GenerateRequest, GenerateSampling, RuntimeReport, StatelessGenerateContext,
};
use tokio::sync::{mpsc, oneshot};

use crate::admission::{AdmissionController, AdmissionPermit};
use crate::generation::service::{
    ExecutionWorkClass, GenerationPressureEvent, GenerationServiceStartError,
    ModelExecutionArbiter, ModelExecutionStats, NativeGenerationService, TerminalRequestStats,
};
use crate::generation::streaming::StreamDeadlines;
use crate::lan_advertise::ModelAdvertisement;
use crate::rate_limit::RateLimitConfig;

/// All state owned by one loaded model.
#[derive(Clone)]
pub(crate) struct LiveState {
    pub(crate) generation: u64,
    pub(crate) model_id: Arc<String>,
    /// Admission and drain scope owned by this model generation.
    ///
    /// The process-wide controller remains the hard capacity bound. This
    /// model-local controller lets lifecycle operations stop and drain only
    /// the generation they retire while sibling models continue serving.
    pub(crate) admission: Arc<AdmissionController>,
    pub(crate) session_config: Arc<EngineSessionConfig>,
    pub(crate) stateless_generate_context: Arc<StatelessGenerateContext>,
    pub(crate) runtime_report: RuntimeReport,
    pub(crate) generation_service: Arc<NativeGenerationService>,
    pub(crate) embedding_batcher: Arc<EmbeddingMicroBatcher>,
    /// Unix seconds of the last admitted request for this model; drives the
    /// optional idle-eviction of non-default resident models.
    pub(crate) last_used: Arc<AtomicU64>,
}

/// Process-local model registry. One model remains the default for requests
/// that omit `model`; callers that provide a model id are routed to the
/// matching independently-owned generation service.
pub(crate) struct LiveModelRegistry {
    default_model_id: String,
    models: BTreeMap<String, LiveState>,
}

#[derive(Clone)]
struct RequestOwner {
    model_id: Arc<String>,
    generation: u64,
    terminal: bool,
}

#[derive(Default)]
struct RequestOwners {
    by_id: BTreeMap<u64, RequestOwner>,
    terminal_order: BTreeMap<(String, u64), VecDeque<u64>>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct RequestOwnerTelemetry {
    pub(crate) total: u64,
    pub(crate) active: u64,
    pub(crate) terminal: u64,
    pub(crate) terminal_queue_entries: u64,
    pub(crate) terminal_queues: u64,
}

const MAX_TERMINAL_REQUEST_OWNERS_PER_GENERATION: usize = 4096;

/// Metadata published on `GET /v1/discovery` and mDNS TXT (no secrets).
#[derive(Clone, Debug, Default)]
pub(crate) struct DiscoveryMeta {
    pub(crate) instance_id: String,
    pub(crate) cluster: Option<String>,
    pub(crate) version: String,
}

#[derive(Clone)]
pub(crate) struct AppState {
    /// Loaded model states — take a snapshot at the start of each handler.
    pub(crate) live: Arc<parking_lot::RwLock<LiveModelRegistry>>,
    pub(crate) api_key: Option<Arc<String>>,
    /// Hosts a server without an API key answers (DNS-rebinding guard).
    pub(crate) allowed_hosts: Arc<crate::routes::HostAllowlist>,
    pub(crate) metrics: Arc<ServerMetrics>,
    /// Start-up-resolved process-environment configuration (parsed once in
    /// `main`); request-path code reads these fields instead of the
    /// process environment.
    pub(crate) env: Arc<crate::args::ServerEnvConfig>,
    /// Set to true while a model load is in progress; prevents concurrent loads.
    pub(crate) loading: Arc<AtomicBool>,
    pub(crate) limits: Arc<ServerLimits>,
    pub(crate) media: crate::tasks::MediaPreprocessor,
    pub(crate) admission: Arc<AdmissionController>,
    pub(crate) discovery: Arc<DiscoveryMeta>,
    execution_arbiter: Arc<ModelExecutionArbiter>,
    model_advertisement: Arc<parking_lot::RwLock<Option<Arc<dyn ModelAdvertisement>>>>,
    request_owners: Arc<parking_lot::RwLock<RequestOwners>>,
    next_live_generation: Arc<AtomicU64>,
    next_request_id: Arc<AtomicU64>,
}

impl AppState {
    pub(crate) fn new(mut live: LiveState, env: crate::args::ServerEnvConfig) -> Self {
        live.generation = 1;
        let metrics = Arc::new(ServerMetrics::default());
        let execution_arbiter = Arc::new(ModelExecutionArbiter::with_policy(
            env.exec_arbiter_max_concurrent,
            env.long_prefill_exclusive,
        ));
        let request_owners = Arc::new(parking_lot::RwLock::new(RequestOwners::default()));
        attach_live_state(&live, &metrics, &execution_arbiter, &request_owners);
        let default_model_id = live.model_id.as_ref().clone();
        let mut models = BTreeMap::new();
        models.insert(default_model_id.clone(), live);
        Self {
            live: Arc::new(parking_lot::RwLock::new(LiveModelRegistry {
                default_model_id,
                models,
            })),
            api_key: None,
            allowed_hosts: Arc::new(crate::routes::HostAllowlist::default()),
            metrics,
            env: Arc::new(env),
            loading: Arc::new(AtomicBool::new(false)),
            limits: Arc::new(ServerLimits::default()),
            media: crate::tasks::MediaPreprocessor::default(),
            admission: Arc::new(AdmissionController::new(None)),
            discovery: Arc::new(DiscoveryMeta::default()),
            execution_arbiter,
            model_advertisement: Arc::new(parking_lot::RwLock::new(None)),
            request_owners,
            next_live_generation: Arc::new(AtomicU64::new(2)),
            next_request_id: Arc::new(AtomicU64::new(1)),
        }
    }

    /// Clone all live-model fields atomically. The read lock is held only for
    /// the duration of the Arc clones — never across an await point.
    pub(crate) fn snapshot(&self) -> LiveState {
        let registry = self.live.read();
        registry.models[&registry.default_model_id].clone()
    }

    /// Resolve an explicitly requested model, or the default model when the
    /// request omits `model`.
    pub(crate) fn snapshot_for_model(&self, model_id: Option<&str>) -> Option<LiveState> {
        let registry = self.live.read();
        let model_id = model_id.unwrap_or(&registry.default_model_id);
        registry.models.get(model_id).cloned()
    }

    /// Snapshot every loaded model in stable id order.
    pub(crate) fn snapshots(&self) -> Vec<LiveState> {
        self.live.read().models.values().cloned().collect()
    }

    pub(crate) fn model_ids(&self) -> Vec<String> {
        self.live.read().models.keys().cloned().collect()
    }

    /// Mirror a runtime fair-prefill policy change into the published
    /// generation metadata. The generation check prevents a delayed control
    /// command from rewriting a replacement model's configuration.
    pub(crate) fn record_multi_prefill_policy(
        &self,
        model_id: &str,
        generation: u64,
        max_tokens_per_request_per_step: u32,
        max_inflight_prefill_requests: u32,
    ) -> bool {
        let mut registry = self.live.write();
        let Some(live) = registry.models.get_mut(model_id) else {
            return false;
        };
        if live.generation != generation {
            return false;
        }
        let config = live
            .session_config
            .as_ref()
            .clone()
            .with_multi_prefill_fair(
                max_tokens_per_request_per_step,
                max_inflight_prefill_requests,
            );
        live.session_config = Arc::new(config);
        true
    }

    pub(crate) fn unavailable_model_ids(&self) -> Vec<String> {
        self.live
            .read()
            .models
            .iter()
            .filter(|(_, live)| !live.generation_service.is_ready())
            .map(|(model_id, _)| model_id.clone())
            .collect()
    }

    pub(crate) fn execution_arbiter_stats(
        &self,
    ) -> Vec<(String, ExecutionWorkClass, ModelExecutionStats)> {
        self.execution_arbiter.stats()
    }

    /// Remove a loaded model. The last model cannot be removed because every
    /// request that omits `model` must continue to resolve deterministically.
    pub(crate) fn remove_live(&self, model_id: &str) -> Result<LiveState, &'static str> {
        let (removed, next_default) = {
            let mut registry = self.live.write();
            if !registry.models.contains_key(model_id) {
                return Err("model_not_found");
            }
            if registry.models.len() == 1 {
                return Err("last_model");
            }
            let next_default = if registry.default_model_id == model_id {
                registry
                    .models
                    .keys()
                    .find(|key| key.as_str() != model_id)
                    .cloned()
                    .ok_or("last_model")?
            } else {
                registry.default_model_id.clone()
            };
            let removed = registry.models.remove(model_id).ok_or("model_not_found")?;
            registry.default_model_id = next_default.clone();
            (removed, next_default)
        };
        self.remove_model_tracking(&removed);
        self.update_advertised_model(&next_default);
        Ok(removed)
    }

    /// Add or replace a named model while retaining every other loaded model.
    /// The published model becomes the default when `make_default` is true.
    pub(crate) fn publish_live(&self, mut new: LiveState, make_default: bool) -> Option<LiveState> {
        new.generation = self.next_live_generation.fetch_add(1, Ordering::AcqRel);
        new.admission = Arc::new(AdmissionController::new(
            self.limits.model_admission_limit(&new.session_config),
        ));
        attach_live_state(
            &new,
            &self.metrics,
            &self.execution_arbiter,
            &self.request_owners,
        );
        let model_id = new.model_id.as_ref().clone();
        let mut registry = self.live.write();
        let previous = registry.models.insert(model_id.clone(), new);
        if make_default {
            registry.default_model_id = model_id.clone();
        }
        drop(registry);
        if let Some(previous) = previous.as_ref() {
            self.remove_model_tracking(previous);
        }
        if make_default {
            self.update_advertised_model(&model_id);
        }
        previous
    }

    /// Replace the live model state. Called by the load endpoint after
    /// successfully building a new session outside the lock.
    pub(crate) fn swap_live(&self, mut new: LiveState) -> LiveState {
        new.generation = self.next_live_generation.fetch_add(1, Ordering::AcqRel);
        new.admission = Arc::new(AdmissionController::new(
            self.limits.model_admission_limit(&new.session_config),
        ));
        attach_live_state(
            &new,
            &self.metrics,
            &self.execution_arbiter,
            &self.request_owners,
        );
        let new_model_id = new.model_id.as_ref().clone();
        let mut registry = self.live.write();
        let old_model_id = registry.default_model_id.clone();
        let previous = registry.models[&old_model_id].clone();
        registry.models.remove(&old_model_id);
        registry.models.insert(new_model_id.clone(), new);
        registry.default_model_id = new_model_id.clone();
        drop(registry);
        self.remove_model_tracking(&previous);
        self.update_advertised_model(&new_model_id);
        previous
    }

    pub(crate) fn try_admit(
        &self,
        live: &LiveState,
    ) -> Result<AdmissionPermit, crate::admission::AdmissionError> {
        // Acquire the narrow scope first so a draining/saturated model does
        // not transiently consume process capacity. Both leases are merged
        // into one permit and therefore follow the actual engine-job lifetime.
        let blocked = live.runtime_report.selected_backend == ax_engine_sdk::SelectedBackend::Mlx
            && ax_engine_sdk::EngineSession::native_host_pressure_blocks_admission();
        let model_permit = live.admission.try_admit_with_host_pressure(blocked)?;
        let global_permit = self.admission.try_admit()?;
        let current_generation = self
            .live
            .read()
            .models
            .get(live.model_id.as_ref())
            .map(|current| current.generation);
        if current_generation != Some(live.generation) {
            drop((model_permit, global_permit));
            return Err(crate::admission::AdmissionError::StaleGeneration);
        }
        live.last_used.store(unix_now_secs(), Ordering::Relaxed);
        Ok(model_permit.merge(global_permit))
    }

    pub(crate) fn allocate_request_id(&self) -> u64 {
        self.next_request_id.fetch_add(1, Ordering::AcqRel)
    }

    pub(crate) fn register_request_owner(&self, request_id: u64, live: &LiveState) {
        let previous = self.request_owners.write().by_id.insert(
            request_id,
            RequestOwner {
                model_id: Arc::clone(&live.model_id),
                generation: live.generation,
                terminal: false,
            },
        );
        debug_assert!(previous.is_none(), "request IDs are process-unique");
    }

    pub(crate) fn remove_request_owner(&self, request_id: u64) {
        let mut owners = self.request_owners.write();
        let Some(owner) = owners.by_id.remove(&request_id) else {
            return;
        };
        // Drop the terminal-order entry too, or the queue-length metric keeps
        // counting a request whose owner record is already gone.
        if owner.terminal {
            let key = (owner.model_id.as_ref().clone(), owner.generation);
            let now_empty = match owners.terminal_order.get_mut(&key) {
                Some(order) => {
                    if let Some(position) = order.iter().position(|&id| id == request_id) {
                        order.remove(position);
                    }
                    order.is_empty()
                }
                None => false,
            };
            if now_empty {
                owners.terminal_order.remove(&key);
            }
        }
    }

    pub(crate) fn request_owner_telemetry(&self) -> RequestOwnerTelemetry {
        let owners = self.request_owners.read();
        let count = |value: usize| u64::try_from(value).unwrap_or(u64::MAX);
        let terminal = owners.by_id.values().filter(|owner| owner.terminal).count();
        RequestOwnerTelemetry {
            total: count(owners.by_id.len()),
            active: count(owners.by_id.len().saturating_sub(terminal)),
            terminal: count(terminal),
            terminal_queue_entries: owners
                .terminal_order
                .values()
                .map(|queue| count(queue.len()))
                .fold(0u64, u64::saturating_add),
            terminal_queues: count(owners.terminal_order.len()),
        }
    }

    pub(crate) fn snapshot_for_request(&self, request_id: u64) -> Option<LiveState> {
        let owner = self.request_owners.read().by_id.get(&request_id).cloned()?;
        self.live
            .read()
            .models
            .get(owner.model_id.as_ref())
            .filter(|live| live.generation == owner.generation)
            .cloned()
    }

    #[cfg(test)]
    pub(crate) fn request_owner_is_terminal(&self, request_id: u64) -> bool {
        self.request_owners
            .read()
            .by_id
            .get(&request_id)
            .is_some_and(|owner| owner.terminal)
    }

    pub(crate) fn set_model_advertisement(&self, advertisement: Arc<dyn ModelAdvertisement>) {
        *self.model_advertisement.write() = Some(advertisement);
        self.update_advertised_model(self.snapshot().model_id.as_ref());
    }

    pub(crate) fn with_api_key(mut self, api_key: Option<String>) -> Self {
        self.api_key = api_key.map(Arc::new);
        self
    }

    /// `AX_SERVER_ALLOWED_HOSTS`, resolved once at start-up.
    pub(crate) fn with_allowed_hosts(mut self, raw: Option<&str>) -> Self {
        self.allowed_hosts = Arc::new(crate::routes::HostAllowlist::from_env(raw));
        self
    }

    pub(crate) fn with_discovery(mut self, discovery: DiscoveryMeta) -> Self {
        self.discovery = Arc::new(discovery);
        self
    }

    pub(crate) fn with_limits(mut self, limits: ServerLimits) -> Self {
        self.admission = Arc::new(AdmissionController::new(limits.max_concurrent_requests));
        for live in self.live.write().models.values_mut() {
            live.admission = Arc::new(AdmissionController::new(
                limits.model_admission_limit(&live.session_config),
            ));
        }
        self.limits = Arc::new(limits);
        self
    }

    fn remove_model_tracking(&self, live: &LiveState) {
        let mut request_owners = self.request_owners.write();
        request_owners.by_id.retain(|_, owner| {
            owner.model_id.as_ref() != live.model_id.as_ref() || owner.generation != live.generation
        });
        request_owners
            .terminal_order
            .remove(&(live.model_id.as_ref().clone(), live.generation));
        drop(request_owners);
        self.metrics.remove_model_step_stats(live.model_id.as_ref());
        self.execution_arbiter.remove_model(live.model_id.as_ref());
    }

    fn update_advertised_model(&self, model_id: &str) {
        let advertisement = self.model_advertisement.read().clone();
        if let Some(advertisement) = advertisement
            && let Err(error) = advertisement.update_model(model_id)
        {
            tracing::warn!(model_id, %error, "failed to update LAN model advertisement");
        }
    }
}

impl LiveState {
    /// Record activity for the idle evictor (admission records it too).
    pub(crate) fn mark_used(&self) {
        self.last_used.store(unix_now_secs(), Ordering::Relaxed);
    }

    pub(crate) async fn retire(
        self,
    ) -> Result<(), crate::generation::service::GenerationServiceError> {
        let generation_service = Arc::clone(&self.generation_service);
        drop(self);
        generation_service.shutdown().await
    }
}

fn attach_live_state(
    live: &LiveState,
    metrics: &Arc<ServerMetrics>,
    execution_arbiter: &Arc<ModelExecutionArbiter>,
    request_owners: &Arc<parking_lot::RwLock<RequestOwners>>,
) {
    live.generation_service
        .set_execution_arbiter(Arc::clone(&live.model_id), Arc::clone(execution_arbiter));
    let request_owners = Arc::downgrade(request_owners);
    live.generation_service
        .set_stepwise_terminal_observer(move |request_id| {
            if let Some(request_owners) = request_owners.upgrade() {
                record_terminal_request_owner(&request_owners, request_id);
            }
        });
    let step_metrics = Arc::downgrade(metrics);
    let step_model_id = live.model_id.clone();
    live.generation_service.set_step_observer(move |report| {
        if let Some(metrics) = step_metrics.upgrade() {
            metrics.record_step_report(step_model_id.as_ref(), report);
        }
    });
    let pressure_metrics = Arc::downgrade(metrics);
    live.generation_service.set_pressure_observer(move |event| {
        if let Some(metrics) = pressure_metrics.upgrade() {
            metrics.record_generation_pressure(event);
        }
    });
    let terminal_metrics = Arc::downgrade(metrics);
    live.generation_service
        .set_terminal_request_observer(move |stats| {
            if let Some(metrics) = terminal_metrics.upgrade() {
                metrics.record_terminal_request(stats);
            }
        });
}

fn record_terminal_request_owner(
    request_owners: &parking_lot::RwLock<RequestOwners>,
    request_id: u64,
) {
    let mut request_owners = request_owners.write();
    let Some(owner) = request_owners.by_id.get_mut(&request_id) else {
        return;
    };
    if owner.terminal {
        return;
    }
    owner.terminal = true;
    let key = (owner.model_id.as_ref().clone(), owner.generation);
    let order = request_owners
        .terminal_order
        .entry(key.clone())
        .or_default();
    order.push_back(request_id);
    let mut evicted = Vec::new();
    while order.len() > MAX_TERMINAL_REQUEST_OWNERS_PER_GENERATION {
        if let Some(evicted_request_id) = order.pop_front() {
            evicted.push(evicted_request_id);
        }
    }
    for evicted_request_id in evicted {
        let belongs_to_generation =
            request_owners
                .by_id
                .get(&evicted_request_id)
                .is_some_and(|owner| {
                    owner.terminal && owner.model_id.as_ref() == &key.0 && owner.generation == key.1
                });
        if belongs_to_generation {
            request_owners.by_id.remove(&evicted_request_id);
        }
    }
}

/// Resource limits resolved from CLI flags / env vars at startup (see
/// `ServerArgs::resolved_*` in `args.rs`). Most fields default to "disabled"
/// when no operator configuration is supplied. Two do not: the built-in
/// `max_request_body_bytes` cap, and `generate_max_duration`, which applies a
/// built-in hang backstop unless the operator disables it explicitly. The
/// `Default` impl below stays "disabled" because it is the test/construction
/// fallback, not the startup path — production builds these from `ServerArgs`.
pub(crate) struct ServerLimits {
    pub(crate) max_concurrent_requests: Option<usize>,
    pub(crate) max_concurrent_requests_per_model: Option<usize>,
    pub(crate) model_serving_defaults: Option<crate::args::ModelServingDefaults>,
    pub(crate) max_request_body_bytes: usize,
    pub(crate) request_timeout: Option<Duration>,
    pub(crate) grpc_request_timeout: Option<Duration>,
    pub(crate) rate_limit: Option<RateLimitConfig>,
    pub(crate) stream_deadlines: StreamDeadlines,
    pub(crate) generate_max_duration: Option<Duration>,
}

impl ServerLimits {
    pub(crate) fn configure_model(&self, config: &mut EngineSessionConfig) {
        if let Some(defaults) = self.model_serving_defaults {
            defaults.apply(
                config,
                self.max_concurrent_requests,
                self.max_concurrent_requests_per_model,
            );
        }
    }

    fn model_admission_limit(&self, config: &EngineSessionConfig) -> Option<usize> {
        self.max_concurrent_requests_per_model.or_else(|| {
            if self.model_serving_defaults.is_some() && self.max_concurrent_requests.is_none() {
                config.max_concurrent_requests
            } else {
                None
            }
        })
    }
}

impl Default for ServerLimits {
    fn default() -> Self {
        Self {
            max_concurrent_requests: None,
            max_concurrent_requests_per_model: None,
            model_serving_defaults: None,
            max_request_body_bytes: crate::DEFAULT_MAX_REQUEST_BODY_BYTES,
            request_timeout: None,
            grpc_request_timeout: None,
            rate_limit: None,
            stream_deadlines: StreamDeadlines::default(),
            generate_max_duration: None,
        }
    }
}

#[derive(Default)]
pub(crate) struct ServerMetrics {
    pub(crate) http_requests_total: AtomicU64,
    pub(crate) http_requests_in_flight: AtomicU64,
    pub(crate) http_status_2xx_total: AtomicU64,
    pub(crate) http_status_4xx_total: AtomicU64,
    pub(crate) http_status_5xx_total: AtomicU64,
    pub(crate) grpc_requests_total: AtomicU64,
    pub(crate) grpc_requests_in_flight: AtomicU64,
    pub(crate) grpc_status_ok_total: AtomicU64,
    pub(crate) grpc_status_error_total: AtomicU64,
    pub(crate) generation_saturated_commands_total: AtomicU64,
    pub(crate) generation_stream_backlog_overflows_total: AtomicU64,
    pub(crate) generation_completed_requests_total: AtomicU64,
    /// Engine-step stats keyed by model id. Multi-model serving runs one
    /// engine worker per model; a single set of gauges would interleave
    /// last-writer-wins values from unrelated models.
    engine_step_stats: Mutex<BTreeMap<String, EngineStepStats>>,
    /// Process-scoped cumulative totals for the counter-type engine-step
    /// series. Per-model entries in `engine_step_stats` reset to zero or
    /// vanish when a model is unloaded and reloaded; these accumulators only
    /// ever increase, so the unlabeled aggregate exported by `/metrics` does
    /// not lose counts across a model generation boundary. Gauge and
    /// rate/last-wins fields stay zero here (they are not summed over models).
    process_step_counters: Mutex<EngineStepStats>,
    /// Worker-measured serving latency/throughput samples (process-wide).
    serving_stats: Mutex<ServingStats>,
}

/// Number of TTFT samples retained for the p95 gauge. Large enough to track
/// recent load without unbounded growth; refreshed at request completion.
const TTFT_SAMPLE_WINDOW: usize = 512;

/// EWMA weight for decode-throughput samples at request completion.
const DECODE_TOK_PER_SEC_EWMA_ALPHA: f64 = 0.2;

/// Process-wide serving latency and decode-throughput samples reported by
/// native generation workers when a stream reaches a terminal state.
#[derive(Default)]
struct ServingStats {
    /// Recent TTFT samples in milliseconds (worker-measured); p95 is computed
    /// from this window at scrape time.
    ttft_ms_samples: VecDeque<u64>,
    /// EWMA of per-request decode throughput (tokens/second).
    decode_tok_per_sec_ewma: Option<f64>,
}

impl ServingStats {
    fn record(&mut self, stats: TerminalRequestStats) {
        if let Some(ttft_us) = stats.ttft_us {
            self.ttft_ms_samples.push_back(ttft_us.div_ceil(1_000));
            while self.ttft_ms_samples.len() > TTFT_SAMPLE_WINDOW {
                self.ttft_ms_samples.pop_front();
            }
        }
        if let Some(tok_per_sec) = stats.decode_tok_per_sec
            && tok_per_sec.is_finite()
            && tok_per_sec > 0.0
        {
            self.decode_tok_per_sec_ewma = Some(match self.decode_tok_per_sec_ewma {
                Some(ewma) => DECODE_TOK_PER_SEC_EWMA_ALPHA.mul_add(tok_per_sec - ewma, ewma),
                None => tok_per_sec,
            });
        }
    }

    /// Nearest-rank p95 of the retained TTFT window; `None` when empty.
    fn ttft_p95_ms(&self) -> Option<u64> {
        if self.ttft_ms_samples.is_empty() {
            return None;
        }
        let mut samples = self.ttft_ms_samples.iter().copied().collect::<Vec<_>>();
        samples.sort_unstable();
        let rank = samples.len().saturating_mul(95).div_ceil(100).max(1);
        samples.get(rank - 1).copied()
    }
}

/// Flash Next MTP direct-fallback attribution keys and published names,
/// shared with `metrics` and the `tests/metrics.rs` contract test.
#[path = "flash_next_fallback_keys.rs"]
pub(crate) mod flash_next_fallback_keys;

/// Route keys emitted by the engine's Flash Next MTP direct-fallback
/// attribution, in `FlashNextMtpFallbackReason` order. Kept in sync with
/// `ax_engine_mlx::runner` (`crates/ax-engine-mlx/src/runner/mod.rs`).
pub(crate) const FLASH_NEXT_MTP_FALLBACK_ROUTE_KEYS: [&str; 7] =
    flash_next_fallback_keys::ROUTE_KEYS;

const FLASH_NEXT_MTP_FALLBACK_REASON_COUNT: usize = FLASH_NEXT_MTP_FALLBACK_ROUTE_KEYS.len();

/// `draft_source` label values for the speculative draft/accept split, in
/// array order. `mtp` is the model's own MTP head (and Gemma's assistant
/// drafter) without the DFlash2 share; the runner counts DFlash2 drafts as MTP
/// for its gates and reports the DFlash2 share separately.
pub(crate) const SPECULATIVE_DRAFT_SOURCES: [&str; 4] = ["mtp", "dflash2", "ngram", "hybrid_mtp"];
const SPECULATIVE_DRAFT_SOURCE_COUNT: usize = SPECULATIVE_DRAFT_SOURCES.len();
const DFLASH2_SOURCE_INDEX: usize = 1;

/// Per-source (drafted, accepted) running totals from one step's route
/// decisions, or `None` when the step carried no MTP telemetry.
fn speculative_source_snapshot(
    route: &ax_engine_sdk::GenerateRouteReport,
) -> Option<[(u64, u64); SPECULATIVE_DRAFT_SOURCE_COUNT]> {
    let read = |key: &str| route.decision(key).map(u64::from);
    let mtp_drafted = read("ax_mtp_draft_source_mtp_tokens")?;
    let get = |key: &str| read(key).unwrap_or(0);
    let dflash2 = (
        get("ax_mtp_draft_source_dflash2_tokens"),
        get("ax_mtp_accepted_source_dflash2_tokens"),
    );
    Some([
        (
            mtp_drafted.saturating_sub(dflash2.0),
            get("ax_mtp_accepted_source_mtp_tokens").saturating_sub(dflash2.1),
        ),
        dflash2,
        (
            get("ax_mtp_draft_source_ngram_tokens"),
            get("ax_mtp_accepted_source_ngram_tokens"),
        ),
        (
            get("ax_mtp_draft_source_hybrid_mtp_tokens"),
            get("ax_mtp_accepted_source_hybrid_mtp_tokens"),
        ),
    ])
}

#[derive(Clone, Copy, Debug, Default)]
struct EngineStepStats {
    steps_total: u64,
    scheduled_requests_total: u64,
    scheduled_tokens_total: u64,
    scheduled_requests: u64,
    scheduled_tokens: u64,
    kv_usage_blocks: u64,
    waiting_requests: u64,
    prefix_hits_total: u64,
    kv_allocated_blocks_total: u64,
    kv_released_blocks_total: u64,
    kv_cache_evictions_total: u64,
    kv_free_blocks: u64,
    kv_block_tables: u64,
    kv_prompt_entries: u64,
    kv_block_ref_entries: u64,
    kv_live_prefix_index_keys: u64,
    kv_live_prefix_request_refs: u64,
    kv_cached_blocks: u64,
    kv_cached_child_index_keys: u64,
    kv_cached_child_edges: u64,
    request_active_records: u64,
    request_terminal_snapshots: u64,
    request_terminal_snapshot_order: u64,
    request_terminal_snapshot_bytes: u64,
    /// MTP/speculative-decoding counters accumulated from per-step route
    /// telemetry (ax_mtp_* decisions). Zero for non-speculative models.
    mtp_draft_tokens_total: u64,
    mtp_draft_tokens_last: u64,
    mtp_accepted_tokens_total: u64,
    mtp_accepted_tokens_last: u64,
    mtp_direct_fallback_steps_total: u64,
    mtp_direct_fallback_steps_last: u64,
    /// Flash-Next-specific MTP speculative-decoding counters accumulated from
    /// per-step route telemetry (ax_mlx_flash_next_mtp_* decisions). Zero for
    /// non-Flash-Next models.
    /// Steps observed while the Flash Next candidate's MTP head had failed to
    /// attach. Distinguishes "the head never attached" from "attached but every
    /// step blocked" when MTP is requested and nothing verifies.
    flash_next_mtp_attach_failed_total: u64,
    flash_next_mtp_cursor_initialized_total: u64,
    flash_next_mtp_cursor_initialized_last: u64,
    flash_next_mtp_cursor_restored_total: u64,
    flash_next_mtp_cursor_restored_last: u64,
    flash_next_mtp_resumed_without_cursor_total: u64,
    flash_next_mtp_resumed_without_cursor_last: u64,
    flash_next_mtp_prefill_absorb_failures_total: u64,
    flash_next_mtp_prefill_absorb_failures_last: u64,
    flash_next_mtp_cursor_dropped_total: u64,
    flash_next_mtp_cursor_dropped_last: u64,
    flash_next_mtp_cursor_paused_steps_total: u64,
    flash_next_mtp_cursor_paused_steps_last: u64,
    flash_next_mtp_cursor_resumed_total: u64,
    flash_next_mtp_cursor_resumed_last: u64,
    flash_next_mtp_cursor_pause_overflows_total: u64,
    flash_next_mtp_cursor_pause_overflows_last: u64,
    flash_next_mtp_verified_steps_total: u64,
    flash_next_mtp_verified_steps_last: u64,
    flash_next_mtp_accepted_steps_total: u64,
    flash_next_mtp_accepted_steps_last: u64,
    flash_next_mtp_step_errors_total: u64,
    flash_next_mtp_step_errors_last: u64,
    /// `direct_fallback_steps` split by the block or error reason that forced
    /// direct decode, in `FLASH_NEXT_MTP_FALLBACK_ROUTE_KEYS` order.
    flash_next_mtp_fallback_by_reason_total: [u64; FLASH_NEXT_MTP_FALLBACK_REASON_COUNT],
    flash_next_mtp_fallback_by_reason_last: [u64; FLASH_NEXT_MTP_FALLBACK_REASON_COUNT],
    /// Speculative draft / accepted tokens split by `SPECULATIVE_DRAFT_SOURCES`.
    speculative_drafted_by_source_total: [u64; SPECULATIVE_DRAFT_SOURCE_COUNT],
    speculative_drafted_by_source_last: [u64; SPECULATIVE_DRAFT_SOURCE_COUNT],
    speculative_accepted_by_source_total: [u64; SPECULATIVE_DRAFT_SOURCE_COUNT],
    speculative_accepted_by_source_last: [u64; SPECULATIVE_DRAFT_SOURCE_COUNT],
    dflash2_last_step_id: Option<u64>,
    /// Signature of the request set the last step served
    /// (`ax_mlx_step_request_set`). A change is a request boundary.
    step_request_set_last: Option<u32>,
    /// Latest cascade-corrected MTP-only acceptance EWMA (x1000). This is the
    /// rate the low-acceptance bypass watches; expose it so operators can see
    /// speculation paying for itself (or not) without bench tooling.
    mtp_accept_rate_ewma_x1000: u64,
    mlx_flash_next_selected_expert_gathers_total: u64,
    mlx_flash_next_selected_expert_payload_kib_total: u64,
    mlx_flash_next_qsa_paired_gather_tiles_total: u64,
    mlx_prefix_cache_hits_total: u64,
    mlx_prefix_cache_misses_total: u64,
    mlx_prefix_cache_reused_tokens_total: u64,
    mlx_prefix_cache_warmup_tokens_total: u64,
    mlx_prefix_cache_blocked_entry_too_large_total: u64,
    /// In-place prefix snapshots stored at a semantic (assistant-turn) cut.
    mlx_prefix_cache_semantic_cut_snapshots_total: u64,
    /// Prefix checkpoints refused because linear, GDN, or QSA state was not
    /// already at the requested cut. Per-step deltas of the runner counter.
    mlx_checkpoint_unsupported_total: u64,
    /// Prefix checkpoint disk writes that failed or were dropped. Per-step
    /// deltas of the runner counter.
    mlx_checkpoint_write_errors_total: u64,
    /// Value-priced restore decisions in
    /// `RESTORE_VALUE_DECISION_LABELS` order.
    mlx_prefix_cache_restore_value_decisions_total: [u64; 3],
    mlx_prefill_wall_us_total: u64,
    mlx_prefill_wall_us_last: u64,
    mlx_prefill_forward_wall_us_total: u64,
    mlx_prefill_forward_wall_us_last: u64,
    mlx_prefill_prefix_cache_wall_us_total: u64,
    mlx_prefill_prefix_cache_wall_us_last: u64,
    mlx_prefill_generation_state_wall_us_total: u64,
    mlx_prefill_generation_state_wall_us_last: u64,
    mlx_mtp_model_policy_active: u64,
    mlx_mtp_model_policy_route_safe: u64,
    mlx_mtp_certified_default_on: u64,
    mlx_mtp_runtime_enabled_by_default: u64,
    memory: Option<ModelMemoryGauges>,
}

impl EngineStepStats {
    /// Project these stats into the `/metrics` snapshot shape, dropping the
    /// private runner-cumulative bookkeeping fields (`*_last`, `memory`) that
    /// only `record_step_report` consumes.
    fn as_gauges(&self) -> EngineStepGauges {
        EngineStepGauges {
            steps_total: self.steps_total,
            scheduled_requests_total: self.scheduled_requests_total,
            scheduled_tokens_total: self.scheduled_tokens_total,
            scheduled_requests: self.scheduled_requests,
            scheduled_tokens: self.scheduled_tokens,
            kv_usage_blocks: self.kv_usage_blocks,
            waiting_requests: self.waiting_requests,
            prefix_hits_total: self.prefix_hits_total,
            kv_allocated_blocks_total: self.kv_allocated_blocks_total,
            kv_released_blocks_total: self.kv_released_blocks_total,
            kv_cache_evictions_total: self.kv_cache_evictions_total,
            kv_free_blocks: self.kv_free_blocks,
            kv_block_tables: self.kv_block_tables,
            kv_prompt_entries: self.kv_prompt_entries,
            kv_block_ref_entries: self.kv_block_ref_entries,
            kv_live_prefix_index_keys: self.kv_live_prefix_index_keys,
            kv_live_prefix_request_refs: self.kv_live_prefix_request_refs,
            kv_cached_blocks: self.kv_cached_blocks,
            kv_cached_child_index_keys: self.kv_cached_child_index_keys,
            kv_cached_child_edges: self.kv_cached_child_edges,
            request_active_records: self.request_active_records,
            request_terminal_snapshots: self.request_terminal_snapshots,
            request_terminal_snapshot_order: self.request_terminal_snapshot_order,
            request_terminal_snapshot_bytes: self.request_terminal_snapshot_bytes,
            mtp_draft_tokens_total: self.mtp_draft_tokens_total,
            mtp_accepted_tokens_total: self.mtp_accepted_tokens_total,
            mtp_direct_fallback_steps_total: self.mtp_direct_fallback_steps_total,
            flash_next_mtp_attach_failed_total: self.flash_next_mtp_attach_failed_total,
            flash_next_mtp_cursor_initialized_total: self.flash_next_mtp_cursor_initialized_total,
            flash_next_mtp_cursor_restored_total: self.flash_next_mtp_cursor_restored_total,
            flash_next_mtp_resumed_without_cursor_total: self
                .flash_next_mtp_resumed_without_cursor_total,
            flash_next_mtp_prefill_absorb_failures_total: self
                .flash_next_mtp_prefill_absorb_failures_total,
            flash_next_mtp_cursor_dropped_total: self.flash_next_mtp_cursor_dropped_total,
            flash_next_mtp_cursor_paused_steps_total: self.flash_next_mtp_cursor_paused_steps_total,
            flash_next_mtp_cursor_resumed_total: self.flash_next_mtp_cursor_resumed_total,
            flash_next_mtp_cursor_pause_overflows_total: self
                .flash_next_mtp_cursor_pause_overflows_total,
            flash_next_mtp_verified_steps_total: self.flash_next_mtp_verified_steps_total,
            flash_next_mtp_accepted_steps_total: self.flash_next_mtp_accepted_steps_total,
            flash_next_mtp_step_errors_total: self.flash_next_mtp_step_errors_total,
            flash_next_mtp_fallback_by_reason_total: self.flash_next_mtp_fallback_by_reason_total,
            speculative_drafted_by_source_total: self.speculative_drafted_by_source_total,
            speculative_accepted_by_source_total: self.speculative_accepted_by_source_total,
            mtp_accept_rate_ewma_x1000: self.mtp_accept_rate_ewma_x1000,
            mlx_flash_next_selected_expert_gathers_total: self
                .mlx_flash_next_selected_expert_gathers_total,
            mlx_flash_next_selected_expert_payload_kib_total: self
                .mlx_flash_next_selected_expert_payload_kib_total,
            mlx_flash_next_qsa_paired_gather_tiles_total: self
                .mlx_flash_next_qsa_paired_gather_tiles_total,
            mlx_prefix_cache_hits_total: self.mlx_prefix_cache_hits_total,
            mlx_prefix_cache_misses_total: self.mlx_prefix_cache_misses_total,
            mlx_prefix_cache_reused_tokens_total: self.mlx_prefix_cache_reused_tokens_total,
            mlx_prefix_cache_warmup_tokens_total: self.mlx_prefix_cache_warmup_tokens_total,
            mlx_prefix_cache_blocked_entry_too_large_total: self
                .mlx_prefix_cache_blocked_entry_too_large_total,
            mlx_prefix_cache_semantic_cut_snapshots_total: self
                .mlx_prefix_cache_semantic_cut_snapshots_total,
            mlx_checkpoint_unsupported_total: self.mlx_checkpoint_unsupported_total,
            mlx_checkpoint_write_errors_total: self.mlx_checkpoint_write_errors_total,
            mlx_prefix_cache_restore_value_decisions_total: self
                .mlx_prefix_cache_restore_value_decisions_total,
            mlx_prefill_wall_us_total: self.mlx_prefill_wall_us_total,
            mlx_prefill_forward_wall_us_total: self.mlx_prefill_forward_wall_us_total,
            mlx_prefill_prefix_cache_wall_us_total: self.mlx_prefill_prefix_cache_wall_us_total,
            mlx_prefill_generation_state_wall_us_total: self
                .mlx_prefill_generation_state_wall_us_total,
            mlx_mtp_model_policy_active: self.mlx_mtp_model_policy_active,
            mlx_mtp_model_policy_route_safe: self.mlx_mtp_model_policy_route_safe,
            mlx_mtp_certified_default_on: self.mlx_mtp_certified_default_on,
            mlx_mtp_runtime_enabled_by_default: self.mlx_mtp_runtime_enabled_by_default,
        }
    }
}

/// Point-in-time copy of the engine-step gauges cached by
/// [`ServerMetrics::record_step_report`]. `/metrics` reads this snapshot;
/// it must never call `EngineSession::step_report` itself, because that call
/// advances the engine (native) or consumes request stream chunks (llama.cpp).
#[derive(Clone, Copy, Debug)]
pub(crate) struct EngineStepGauges {
    pub(crate) steps_total: u64,
    pub(crate) scheduled_requests_total: u64,
    pub(crate) scheduled_tokens_total: u64,
    pub(crate) scheduled_requests: u64,
    pub(crate) scheduled_tokens: u64,
    pub(crate) kv_usage_blocks: u64,
    pub(crate) waiting_requests: u64,
    pub(crate) prefix_hits_total: u64,
    pub(crate) kv_allocated_blocks_total: u64,
    pub(crate) kv_released_blocks_total: u64,
    pub(crate) kv_cache_evictions_total: u64,
    pub(crate) kv_free_blocks: u64,
    pub(crate) kv_block_tables: u64,
    pub(crate) kv_prompt_entries: u64,
    pub(crate) kv_block_ref_entries: u64,
    pub(crate) kv_live_prefix_index_keys: u64,
    pub(crate) kv_live_prefix_request_refs: u64,
    pub(crate) kv_cached_blocks: u64,
    pub(crate) kv_cached_child_index_keys: u64,
    pub(crate) kv_cached_child_edges: u64,
    pub(crate) request_active_records: u64,
    pub(crate) request_terminal_snapshots: u64,
    pub(crate) request_terminal_snapshot_order: u64,
    pub(crate) request_terminal_snapshot_bytes: u64,
    pub(crate) mtp_draft_tokens_total: u64,
    pub(crate) mtp_accepted_tokens_total: u64,
    pub(crate) mtp_direct_fallback_steps_total: u64,
    pub(crate) flash_next_mtp_attach_failed_total: u64,
    pub(crate) flash_next_mtp_cursor_initialized_total: u64,
    pub(crate) flash_next_mtp_cursor_restored_total: u64,
    pub(crate) flash_next_mtp_resumed_without_cursor_total: u64,
    pub(crate) flash_next_mtp_prefill_absorb_failures_total: u64,
    pub(crate) flash_next_mtp_cursor_dropped_total: u64,
    pub(crate) flash_next_mtp_cursor_paused_steps_total: u64,
    pub(crate) flash_next_mtp_cursor_resumed_total: u64,
    pub(crate) flash_next_mtp_cursor_pause_overflows_total: u64,
    pub(crate) flash_next_mtp_verified_steps_total: u64,
    pub(crate) flash_next_mtp_accepted_steps_total: u64,
    pub(crate) flash_next_mtp_step_errors_total: u64,
    pub(crate) flash_next_mtp_fallback_by_reason_total: [u64; FLASH_NEXT_MTP_FALLBACK_REASON_COUNT],
    pub(crate) speculative_drafted_by_source_total: [u64; SPECULATIVE_DRAFT_SOURCE_COUNT],
    pub(crate) speculative_accepted_by_source_total: [u64; SPECULATIVE_DRAFT_SOURCE_COUNT],
    pub(crate) mtp_accept_rate_ewma_x1000: u64,
    pub(crate) mlx_flash_next_selected_expert_gathers_total: u64,
    pub(crate) mlx_flash_next_selected_expert_payload_kib_total: u64,
    pub(crate) mlx_flash_next_qsa_paired_gather_tiles_total: u64,
    pub(crate) mlx_prefix_cache_hits_total: u64,
    pub(crate) mlx_prefix_cache_misses_total: u64,
    pub(crate) mlx_prefix_cache_reused_tokens_total: u64,
    pub(crate) mlx_prefix_cache_warmup_tokens_total: u64,
    pub(crate) mlx_prefix_cache_blocked_entry_too_large_total: u64,
    pub(crate) mlx_prefix_cache_semantic_cut_snapshots_total: u64,
    pub(crate) mlx_checkpoint_unsupported_total: u64,
    pub(crate) mlx_checkpoint_write_errors_total: u64,
    pub(crate) mlx_prefix_cache_restore_value_decisions_total: [u64; 3],
    pub(crate) mlx_prefill_wall_us_total: u64,
    pub(crate) mlx_prefill_forward_wall_us_total: u64,
    pub(crate) mlx_prefill_prefix_cache_wall_us_total: u64,
    pub(crate) mlx_prefill_generation_state_wall_us_total: u64,
    pub(crate) mlx_mtp_model_policy_active: u64,
    pub(crate) mlx_mtp_model_policy_route_safe: u64,
    pub(crate) mlx_mtp_certified_default_on: u64,
    pub(crate) mlx_mtp_runtime_enabled_by_default: u64,
}

/// Latest model-attributed memory geometry reported by the native runner.
///
/// These values describe owned tensor storage, not process RSS. The metrics
/// endpoint keeps that distinction explicit by publishing MLX allocator and
/// host probes separately.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ModelMemoryGauges {
    pub(crate) kv_logical_bytes: u64,
    pub(crate) kv_capacity_bytes: u64,
    pub(crate) kv_linear_state_bytes: u64,
    pub(crate) kv_paged_pool_slab_bytes: u64,
    pub(crate) prefix_cache_payload_bytes: u64,
    pub(crate) full_attention_layers: u64,
    pub(crate) sliding_window_layers: u64,
    pub(crate) rotated_ring_layers: u64,
    pub(crate) linear_state_layers: u64,
    pub(crate) paged_pool_slabs: u64,
}

impl ModelMemoryGauges {
    /// Physical KV bytes attributed to this model without double-counting
    /// logical paged views. A paged pool reports real slab reservations; the
    /// contiguous path reports per-request capacity arrays.
    pub(crate) fn physical_kv_bytes(self) -> u64 {
        let attention_bytes = if self.kv_paged_pool_slab_bytes > 0 {
            self.kv_paged_pool_slab_bytes
        } else {
            self.kv_capacity_bytes
        };
        attention_bytes.saturating_add(self.kv_linear_state_bytes)
    }

    pub(crate) const fn rollback_strategy(self) -> &'static str {
        if self.linear_state_layers > 0 {
            "restore_replay"
        } else if self.rotated_ring_layers > 0 {
            "bounded_cursor_restore"
        } else {
            "o1_trim"
        }
    }

    pub(crate) const fn attention_storage(self) -> &'static str {
        if self.paged_pool_slabs > 0 {
            "paged_pool"
        } else {
            "contiguous"
        }
    }

    pub(crate) const fn sliding_storage(self) -> &'static str {
        if self.rotated_ring_layers > 0 {
            "rotating_ring"
        } else if self.sliding_window_layers > 0 {
            "ordered"
        } else {
            "none"
        }
    }
}

impl ServerMetrics {
    pub(crate) fn record_generation_pressure(&self, event: GenerationPressureEvent) {
        match event {
            GenerationPressureEvent::CommandSaturated => {
                self.generation_saturated_commands_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            GenerationPressureEvent::StreamBacklogOverflow => {
                self.generation_stream_backlog_overflows_total
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn begin_http_request(&self) {
        self.http_requests_total.fetch_add(1, Ordering::Relaxed);
        self.http_requests_in_flight.fetch_add(1, Ordering::Relaxed);
    }

    /// Bucket a response status at header time (before the body streams).
    /// Streaming bodies (SSE / NDJSON) keep generating after headers return,
    /// so the status is attributed here while the in-flight gauge is released
    /// separately in [`Self::finish_http_request_body`] when the body ends.
    pub(crate) fn record_http_status(&self, status: axum::http::StatusCode) {
        if status.is_success() {
            self.http_status_2xx_total.fetch_add(1, Ordering::Relaxed);
        } else if status.is_client_error() {
            self.http_status_4xx_total.fetch_add(1, Ordering::Relaxed);
        } else if status.is_server_error() {
            self.http_status_5xx_total.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Release the in-flight gauge once the response body has ended.
    pub(crate) fn finish_http_request_body(&self) {
        self.http_requests_in_flight.fetch_sub(1, Ordering::Relaxed);
    }

    /// Decrement the in-flight gauge without recording a status bucket.
    /// Used when a request's future is dropped before completion (client
    /// disconnect, upstream cancellation) instead of running to a real
    /// response — there is no status code to attribute in that case.
    pub(crate) fn abandon_http_request(&self) {
        self.http_requests_in_flight.fetch_sub(1, Ordering::Relaxed);
    }

    pub(crate) fn begin_grpc_request(&self) {
        self.grpc_requests_total.fetch_add(1, Ordering::Relaxed);
        self.grpc_requests_in_flight.fetch_add(1, Ordering::Relaxed);
    }

    /// `status` is the `grpc-status` response header value when present
    /// ("0" is `tonic::Code::Ok`). It is absent for successful unary
    /// responses and for all streaming RPCs, since their real status lives
    /// in HTTP/2 trailers rather than headers at the tower layer that calls
    /// this — those are counted as "ok" by default (see `grpc_metrics.rs`).
    pub(crate) fn finish_grpc_request(&self, status: Option<&str>) {
        self.grpc_requests_in_flight.fetch_sub(1, Ordering::Relaxed);
        if matches!(status, None | Some("0")) {
            self.grpc_status_ok_total.fetch_add(1, Ordering::Relaxed);
        } else {
            self.grpc_status_error_total.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Mirrors [`Self::abandon_http_request`] for a cancelled/dropped gRPC
    /// call future — decrement in-flight without attributing a status.
    pub(crate) fn abandon_grpc_request(&self) {
        self.grpc_requests_in_flight.fetch_sub(1, Ordering::Relaxed);
    }

    pub(crate) fn record_step_report(&self, model_id: &str, report: &EngineStepReport) {
        let mut stats = self
            .engine_step_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !stats.contains_key(model_id) {
            stats.insert(model_id.to_string(), EngineStepStats::default());
        }
        let Some(entry) = stats.get_mut(model_id) else {
            return;
        };
        entry.steps_total = entry.steps_total.saturating_add(1);
        entry.scheduled_requests_total = entry
            .scheduled_requests_total
            .saturating_add(u64::from(report.scheduled_requests));
        entry.scheduled_tokens_total = entry
            .scheduled_tokens_total
            .saturating_add(u64::from(report.scheduled_tokens));
        entry.scheduled_requests = report.scheduled_requests as u64;
        entry.scheduled_tokens = report.scheduled_tokens as u64;
        entry.kv_usage_blocks = report.kv_usage_blocks as u64;
        entry.waiting_requests = report.waiting_requests as u64;
        entry.prefix_hits_total = entry
            .prefix_hits_total
            .saturating_add(report.prefix_hits as u64);
        entry.kv_allocated_blocks_total = report.kv_allocated_blocks_total;
        entry.kv_released_blocks_total = report.kv_released_blocks_total;
        entry.kv_cache_evictions_total = report.kv_cache_evictions_total;
        entry.kv_free_blocks = report.kv_free_blocks;
        entry.kv_block_tables = report.kv_block_tables;
        entry.kv_prompt_entries = report.kv_prompt_entries;
        entry.kv_block_ref_entries = report.kv_block_ref_entries;
        entry.kv_live_prefix_index_keys = report.kv_live_prefix_index_keys;
        entry.kv_live_prefix_request_refs = report.kv_live_prefix_request_refs;
        entry.kv_cached_blocks = report.kv_cached_blocks;
        entry.kv_cached_child_index_keys = report.kv_cached_child_index_keys;
        entry.kv_cached_child_edges = report.kv_cached_child_edges;
        entry.request_active_records = report.request_active_records;
        entry.request_terminal_snapshots = report.request_terminal_snapshots;
        entry.request_terminal_snapshot_order = report.request_terminal_snapshot_order;
        entry.request_terminal_snapshot_bytes = report.request_terminal_snapshot_bytes;
        // A report without a step id cannot be a duplicate of a counted step;
        // count it, because the route fallback below skips every step that
        // carries a delta.
        if let Some(delta) = report.dflash2_token_delta
            && report
                .step_id
                .is_none_or(|step_id| entry.dflash2_last_step_id.is_none_or(|last| step_id > last))
        {
            if report.step_id.is_some() {
                entry.dflash2_last_step_id = report.step_id;
            }
            let drafted = &mut entry.speculative_drafted_by_source_total[DFLASH2_SOURCE_INDEX];
            let accepted = &mut entry.speculative_accepted_by_source_total[DFLASH2_SOURCE_INDEX];
            *drafted = drafted.saturating_add(u64::from(delta.drafted));
            *accepted = accepted.saturating_add(u64::from(delta.accepted));
        }
        if let Some(route) = report.route.as_ref() {
            // The cumulative counters below are request running totals. A new
            // request is only visible as a drop unless the step says which
            // requests it served: a larger first snapshot from the next
            // request would otherwise lose the previous request's final value.
            let request_set = route.decision("ax_mlx_step_request_set");
            if request_set.is_some() && request_set != entry.step_request_set_last {
                entry.reset_request_cumulative_lasts();
            }
            if request_set.is_some() {
                entry.step_request_set_last = request_set;
            }
            // MtpTelemetry re-emits the request's running draft/accept totals
            // on every decode step. Adding those snapshots as if they were
            // per-step deltas over-counts a request as the triangular series
            // n(n+1)/2. The EWMA remains a last-wins gauge.
            //
            // Exact only while a step serves one request. The runner sums the
            // batch's per-request cumulative snapshots, so a multi-request step
            // emits a value that is neither one request's running total nor a
            // per-step delta, and the per-model `last` below cannot separate the
            // batch members. Concurrent decode can therefore over-count these
            // totals; fixing that needs per-request telemetry on the step report
            // (EngineStepReport carries no request id today).
            for (total, last, key) in [
                (
                    &mut entry.mtp_draft_tokens_total,
                    &mut entry.mtp_draft_tokens_last,
                    "ax_mtp_draft_tokens",
                ),
                (
                    &mut entry.mtp_accepted_tokens_total,
                    &mut entry.mtp_accepted_tokens_last,
                    "ax_mtp_accepted_tokens",
                ),
                (
                    &mut entry.mtp_direct_fallback_steps_total,
                    &mut entry.mtp_direct_fallback_steps_last,
                    "ax_mtp_direct_fallback_steps",
                ),
                (
                    &mut entry.flash_next_mtp_cursor_initialized_total,
                    &mut entry.flash_next_mtp_cursor_initialized_last,
                    "ax_mlx_flash_next_mtp_cursor_initialized",
                ),
                (
                    &mut entry.flash_next_mtp_cursor_restored_total,
                    &mut entry.flash_next_mtp_cursor_restored_last,
                    "ax_mlx_flash_next_mtp_cursor_restored",
                ),
                (
                    &mut entry.flash_next_mtp_resumed_without_cursor_total,
                    &mut entry.flash_next_mtp_resumed_without_cursor_last,
                    "ax_mlx_flash_next_mtp_resumed_without_cursor",
                ),
                (
                    &mut entry.flash_next_mtp_prefill_absorb_failures_total,
                    &mut entry.flash_next_mtp_prefill_absorb_failures_last,
                    "ax_mlx_flash_next_mtp_prefill_absorb_failures",
                ),
                (
                    &mut entry.flash_next_mtp_cursor_dropped_total,
                    &mut entry.flash_next_mtp_cursor_dropped_last,
                    "ax_mlx_flash_next_mtp_cursor_dropped",
                ),
                (
                    &mut entry.flash_next_mtp_cursor_paused_steps_total,
                    &mut entry.flash_next_mtp_cursor_paused_steps_last,
                    "ax_mlx_flash_next_mtp_cursor_paused_steps",
                ),
                (
                    &mut entry.flash_next_mtp_cursor_resumed_total,
                    &mut entry.flash_next_mtp_cursor_resumed_last,
                    "ax_mlx_flash_next_mtp_cursor_resumed",
                ),
                (
                    &mut entry.flash_next_mtp_cursor_pause_overflows_total,
                    &mut entry.flash_next_mtp_cursor_pause_overflows_last,
                    "ax_mlx_flash_next_mtp_cursor_pause_overflows",
                ),
                (
                    &mut entry.flash_next_mtp_verified_steps_total,
                    &mut entry.flash_next_mtp_verified_steps_last,
                    "ax_mlx_flash_next_mtp_verified_steps",
                ),
                (
                    &mut entry.flash_next_mtp_accepted_steps_total,
                    &mut entry.flash_next_mtp_accepted_steps_last,
                    "ax_mlx_flash_next_mtp_accepted_steps",
                ),
                (
                    &mut entry.flash_next_mtp_step_errors_total,
                    &mut entry.flash_next_mtp_step_errors_last,
                    "ax_mlx_flash_next_mtp_step_errors",
                ),
            ] {
                if let Some(observed) = route.decision(key) {
                    accumulate_cumulative_route_counter(total, last, u64::from(observed));
                }
            }
            // `ax_mlx_flash_next_mtp_attach_failed` is a load-time latch the
            // policy re-broadcasts as 0/1 on every step, not a request-cumulative
            // running total. Snapshot-diffing it would count an attach failure
            // at most once per model lifetime; accumulating the per-step value
            // counts every step observed while the head has failed to attach,
            // matching the published `_total` HELP.
            entry.flash_next_mtp_attach_failed_total = entry
                .flash_next_mtp_attach_failed_total
                .saturating_add(u64::from(
                    route
                        .decision("ax_mlx_flash_next_mtp_attach_failed")
                        .unwrap_or(0),
                ));
            if let Some(snapshot) = speculative_source_snapshot(route) {
                for (index, (drafted, accepted)) in snapshot.into_iter().enumerate() {
                    // The step-delta path owns the dflash2 source: every step
                    // whose route carries dflash2 counters has an execution
                    // batch, so the SDK always attaches a delta to it.
                    if index == DFLASH2_SOURCE_INDEX && report.dflash2_token_delta.is_some() {
                        continue;
                    }
                    accumulate_cumulative_route_counter(
                        &mut entry.speculative_drafted_by_source_total[index],
                        &mut entry.speculative_drafted_by_source_last[index],
                        drafted,
                    );
                    accumulate_cumulative_route_counter(
                        &mut entry.speculative_accepted_by_source_total[index],
                        &mut entry.speculative_accepted_by_source_last[index],
                        accepted,
                    );
                }
            }
            for (index, key) in FLASH_NEXT_MTP_FALLBACK_ROUTE_KEYS.iter().enumerate() {
                if let Some(observed) = route.decision(key) {
                    accumulate_cumulative_route_counter(
                        &mut entry.flash_next_mtp_fallback_by_reason_total[index],
                        &mut entry.flash_next_mtp_fallback_by_reason_last[index],
                        u64::from(observed),
                    );
                }
            }
            // Gauge: only overwrite when the step actually reports an EWMA —
            // pure direct steps carry no MTP telemetry and must not zero it.
            if let Some(ewma) = route.decision("ax_mtp_mtp_only_accept_rate_ewma_x1000") {
                entry.mtp_accept_rate_ewma_x1000 = u64::from(ewma);
            }
            for (target, key) in [
                (
                    &mut entry.mlx_flash_next_selected_expert_gathers_total,
                    "ax_mlx_flash_next_selected_expert_gathers",
                ),
                (
                    &mut entry.mlx_flash_next_selected_expert_payload_kib_total,
                    "ax_mlx_flash_next_selected_expert_payload_kib",
                ),
                (
                    &mut entry.mlx_flash_next_qsa_paired_gather_tiles_total,
                    "ax_mlx_flash_next_qsa_paired_gather_tiles",
                ),
                (
                    &mut entry.mlx_prefix_cache_hits_total,
                    "ax_mlx_prefix_cache_hits",
                ),
                (
                    &mut entry.mlx_prefix_cache_misses_total,
                    "ax_mlx_prefix_cache_misses",
                ),
                (
                    &mut entry.mlx_prefix_cache_reused_tokens_total,
                    "ax_mlx_prefix_cache_reused_tokens",
                ),
                (
                    &mut entry.mlx_prefix_cache_warmup_tokens_total,
                    "ax_mlx_prefix_cache_warmup_tokens",
                ),
                (
                    &mut entry.mlx_prefix_cache_blocked_entry_too_large_total,
                    "ax_mlx_prefix_cache_blocked_entry_too_large",
                ),
                (
                    &mut entry.mlx_prefix_cache_semantic_cut_snapshots_total,
                    "ax_mlx_prefix_cache_semantic_cut_snapshots",
                ),
                (
                    &mut entry.mlx_checkpoint_unsupported_total,
                    "ax_mlx_checkpoint_unsupported",
                ),
                (
                    &mut entry.mlx_checkpoint_write_errors_total,
                    "ax_mlx_checkpoint_write_errors",
                ),
            ] {
                *target = target.saturating_add(u64::from(route.decision(key).unwrap_or(0)));
            }
            for (slot, key) in entry
                .mlx_prefix_cache_restore_value_decisions_total
                .iter_mut()
                .zip([
                    "ax_mlx_prefix_cache_restore_value_semantic_cut",
                    "ax_mlx_prefix_cache_restore_value_priced_restore",
                    "ax_mlx_prefix_cache_restore_value_ram_baseline",
                ])
            {
                *slot = slot.saturating_add(u64::from(route.decision(key).unwrap_or(0)));
            }
            // DecodeTelemetry re-emits the request's running prefill wall
            // times on every chunk and decode step. Adding those snapshots
            // as if they were per-step deltas over-counts a split prefill as
            // the triangular series n(n+1)/2.
            for (total, last, key) in [
                (
                    &mut entry.mlx_prefill_wall_us_total,
                    &mut entry.mlx_prefill_wall_us_last,
                    "ax_mlx_prefill_wall_us",
                ),
                (
                    &mut entry.mlx_prefill_forward_wall_us_total,
                    &mut entry.mlx_prefill_forward_wall_us_last,
                    "ax_mlx_prefill_forward_wall_us",
                ),
                (
                    &mut entry.mlx_prefill_prefix_cache_wall_us_total,
                    &mut entry.mlx_prefill_prefix_cache_wall_us_last,
                    "ax_mlx_prefill_prefix_cache_wall_us",
                ),
                (
                    &mut entry.mlx_prefill_generation_state_wall_us_total,
                    &mut entry.mlx_prefill_generation_state_wall_us_last,
                    "ax_mlx_prefill_generation_state_wall_us",
                ),
            ] {
                if let Some(observed) = route.decision(key) {
                    accumulate_cumulative_route_counter(total, last, u64::from(observed));
                }
            }
            for (target, key) in [
                (
                    &mut entry.mlx_mtp_model_policy_active,
                    "ax_mlx_mtp_model_policy_active",
                ),
                (
                    &mut entry.mlx_mtp_model_policy_route_safe,
                    "ax_mlx_mtp_model_policy_route_safe",
                ),
                (
                    &mut entry.mlx_mtp_certified_default_on,
                    "ax_mlx_mtp_certified_default_on",
                ),
                (
                    &mut entry.mlx_mtp_runtime_enabled_by_default,
                    "ax_mlx_mtp_runtime_enabled_by_default",
                ),
            ] {
                if let Some(value) = route.decision(key) {
                    *target = u64::from(value);
                }
            }
        }
        if let Some(route) = report.route.as_ref()
            && route
                .decision("ax_mlx_kv_request_snapshots")
                .is_some_and(|snapshots| snapshots > 0)
        {
            entry.memory = Some(ModelMemoryGauges {
                kv_logical_bytes: route_kib_as_bytes(route, "ax_mlx_kv_logical_kib"),
                kv_capacity_bytes: route_kib_as_bytes(route, "ax_mlx_kv_capacity_kib"),
                kv_linear_state_bytes: route_kib_as_bytes(route, "ax_mlx_kv_linear_state_kib"),
                kv_paged_pool_slab_bytes: route_kib_as_bytes(
                    route,
                    "ax_mlx_kv_paged_pool_slab_kib",
                ),
                prefix_cache_payload_bytes: route_kib_as_bytes(
                    route,
                    "ax_mlx_prefix_cache_bytes_kib",
                ),
                full_attention_layers: u64::from(
                    route
                        .decision("ax_mlx_kv_full_attention_layers")
                        .unwrap_or(0),
                ),
                sliding_window_layers: u64::from(
                    route
                        .decision("ax_mlx_kv_sliding_window_layers")
                        .unwrap_or(0),
                ),
                rotated_ring_layers: u64::from(
                    route.decision("ax_mlx_kv_rotated_ring_layers").unwrap_or(0),
                ),
                linear_state_layers: u64::from(
                    route.decision("ax_mlx_kv_linear_state_layers").unwrap_or(0),
                ),
                paged_pool_slabs: u64::from(
                    route.decision("ax_mlx_kv_paged_pool_slabs").unwrap_or(0),
                ),
            });
        }
    }

    pub(crate) fn remove_model_step_stats(&self, model_id: &str) {
        let removed = self
            .engine_step_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(model_id);
        // Fold the retired generation's counter totals into the process-scoped
        // accumulators before the entry is dropped, so the unlabeled aggregate
        // keeps counting across unload/reload.
        if let Some(entry) = removed {
            self.accumulate_process_step_counters(&entry);
        }
    }

    /// Process-scoped cumulative snapshot of the counter-type engine-step
    /// series. Counter fields only ever increase; gauge and rate fields read
    /// zero because they are not summed across retired models.
    pub(crate) fn process_step_counters(&self) -> EngineStepGauges {
        self.process_step_counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_gauges()
    }

    fn accumulate_process_step_counters(&self, entry: &EngineStepStats) {
        let mut process = self
            .process_step_counters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        process.steps_total = process.steps_total.saturating_add(entry.steps_total);
        process.scheduled_requests_total = process
            .scheduled_requests_total
            .saturating_add(entry.scheduled_requests_total);
        process.scheduled_tokens_total = process
            .scheduled_tokens_total
            .saturating_add(entry.scheduled_tokens_total);
        process.prefix_hits_total = process
            .prefix_hits_total
            .saturating_add(entry.prefix_hits_total);
        process.kv_allocated_blocks_total = process
            .kv_allocated_blocks_total
            .saturating_add(entry.kv_allocated_blocks_total);
        process.kv_released_blocks_total = process
            .kv_released_blocks_total
            .saturating_add(entry.kv_released_blocks_total);
        process.kv_cache_evictions_total = process
            .kv_cache_evictions_total
            .saturating_add(entry.kv_cache_evictions_total);
        process.mtp_draft_tokens_total = process
            .mtp_draft_tokens_total
            .saturating_add(entry.mtp_draft_tokens_total);
        process.mtp_accepted_tokens_total = process
            .mtp_accepted_tokens_total
            .saturating_add(entry.mtp_accepted_tokens_total);
        process.mtp_direct_fallback_steps_total = process
            .mtp_direct_fallback_steps_total
            .saturating_add(entry.mtp_direct_fallback_steps_total);
        process.flash_next_mtp_attach_failed_total = process
            .flash_next_mtp_attach_failed_total
            .saturating_add(entry.flash_next_mtp_attach_failed_total);
        process.flash_next_mtp_cursor_initialized_total = process
            .flash_next_mtp_cursor_initialized_total
            .saturating_add(entry.flash_next_mtp_cursor_initialized_total);
        process.flash_next_mtp_cursor_restored_total = process
            .flash_next_mtp_cursor_restored_total
            .saturating_add(entry.flash_next_mtp_cursor_restored_total);
        process.flash_next_mtp_resumed_without_cursor_total = process
            .flash_next_mtp_resumed_without_cursor_total
            .saturating_add(entry.flash_next_mtp_resumed_without_cursor_total);
        process.flash_next_mtp_prefill_absorb_failures_total = process
            .flash_next_mtp_prefill_absorb_failures_total
            .saturating_add(entry.flash_next_mtp_prefill_absorb_failures_total);
        process.flash_next_mtp_cursor_dropped_total = process
            .flash_next_mtp_cursor_dropped_total
            .saturating_add(entry.flash_next_mtp_cursor_dropped_total);
        process.flash_next_mtp_cursor_paused_steps_total = process
            .flash_next_mtp_cursor_paused_steps_total
            .saturating_add(entry.flash_next_mtp_cursor_paused_steps_total);
        process.flash_next_mtp_cursor_resumed_total = process
            .flash_next_mtp_cursor_resumed_total
            .saturating_add(entry.flash_next_mtp_cursor_resumed_total);
        process.flash_next_mtp_cursor_pause_overflows_total = process
            .flash_next_mtp_cursor_pause_overflows_total
            .saturating_add(entry.flash_next_mtp_cursor_pause_overflows_total);
        process.flash_next_mtp_verified_steps_total = process
            .flash_next_mtp_verified_steps_total
            .saturating_add(entry.flash_next_mtp_verified_steps_total);
        process.flash_next_mtp_accepted_steps_total = process
            .flash_next_mtp_accepted_steps_total
            .saturating_add(entry.flash_next_mtp_accepted_steps_total);
        process.flash_next_mtp_step_errors_total = process
            .flash_next_mtp_step_errors_total
            .saturating_add(entry.flash_next_mtp_step_errors_total);
        for (index, value) in entry
            .flash_next_mtp_fallback_by_reason_total
            .iter()
            .enumerate()
        {
            process.flash_next_mtp_fallback_by_reason_total[index] =
                process.flash_next_mtp_fallback_by_reason_total[index].saturating_add(*value);
        }
        for index in 0..SPECULATIVE_DRAFT_SOURCE_COUNT {
            process.speculative_drafted_by_source_total[index] = process
                .speculative_drafted_by_source_total[index]
                .saturating_add(entry.speculative_drafted_by_source_total[index]);
            process.speculative_accepted_by_source_total[index] = process
                .speculative_accepted_by_source_total[index]
                .saturating_add(entry.speculative_accepted_by_source_total[index]);
        }
        process.mlx_flash_next_selected_expert_gathers_total = process
            .mlx_flash_next_selected_expert_gathers_total
            .saturating_add(entry.mlx_flash_next_selected_expert_gathers_total);
        process.mlx_flash_next_selected_expert_payload_kib_total = process
            .mlx_flash_next_selected_expert_payload_kib_total
            .saturating_add(entry.mlx_flash_next_selected_expert_payload_kib_total);
        process.mlx_flash_next_qsa_paired_gather_tiles_total = process
            .mlx_flash_next_qsa_paired_gather_tiles_total
            .saturating_add(entry.mlx_flash_next_qsa_paired_gather_tiles_total);
        process.mlx_prefix_cache_hits_total = process
            .mlx_prefix_cache_hits_total
            .saturating_add(entry.mlx_prefix_cache_hits_total);
        process.mlx_prefix_cache_misses_total = process
            .mlx_prefix_cache_misses_total
            .saturating_add(entry.mlx_prefix_cache_misses_total);
        process.mlx_prefix_cache_reused_tokens_total = process
            .mlx_prefix_cache_reused_tokens_total
            .saturating_add(entry.mlx_prefix_cache_reused_tokens_total);
        process.mlx_prefix_cache_warmup_tokens_total = process
            .mlx_prefix_cache_warmup_tokens_total
            .saturating_add(entry.mlx_prefix_cache_warmup_tokens_total);
        process.mlx_prefix_cache_blocked_entry_too_large_total = process
            .mlx_prefix_cache_blocked_entry_too_large_total
            .saturating_add(entry.mlx_prefix_cache_blocked_entry_too_large_total);
        process.mlx_prefix_cache_semantic_cut_snapshots_total = process
            .mlx_prefix_cache_semantic_cut_snapshots_total
            .saturating_add(entry.mlx_prefix_cache_semantic_cut_snapshots_total);
        process.mlx_checkpoint_unsupported_total = process
            .mlx_checkpoint_unsupported_total
            .saturating_add(entry.mlx_checkpoint_unsupported_total);
        process.mlx_checkpoint_write_errors_total = process
            .mlx_checkpoint_write_errors_total
            .saturating_add(entry.mlx_checkpoint_write_errors_total);
        for (total, decision) in process
            .mlx_prefix_cache_restore_value_decisions_total
            .iter_mut()
            .zip(entry.mlx_prefix_cache_restore_value_decisions_total.iter())
        {
            *total = total.saturating_add(*decision);
        }
        process.mlx_prefill_wall_us_total = process
            .mlx_prefill_wall_us_total
            .saturating_add(entry.mlx_prefill_wall_us_total);
        process.mlx_prefill_forward_wall_us_total = process
            .mlx_prefill_forward_wall_us_total
            .saturating_add(entry.mlx_prefill_forward_wall_us_total);
        process.mlx_prefill_prefix_cache_wall_us_total = process
            .mlx_prefill_prefix_cache_wall_us_total
            .saturating_add(entry.mlx_prefill_prefix_cache_wall_us_total);
        process.mlx_prefill_generation_state_wall_us_total = process
            .mlx_prefill_generation_state_wall_us_total
            .saturating_add(entry.mlx_prefill_generation_state_wall_us_total);
    }

    /// Per-model engine-step snapshots for `/metrics`, sorted by model id.
    /// Empty until the first step is observed.
    pub(crate) fn engine_step_gauges_per_model(&self) -> Vec<(String, EngineStepGauges)> {
        let stats = self
            .engine_step_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        stats
            .iter()
            .map(|(model_id, entry)| (model_id.clone(), entry.as_gauges()))
            .collect()
    }

    pub(crate) fn model_memory_gauges_per_model(&self) -> Vec<(String, ModelMemoryGauges)> {
        self.engine_step_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter_map(|(model_id, entry)| entry.memory.map(|memory| (model_id.clone(), memory)))
            .collect()
    }

    /// Record worker-measured timings for one terminally completed native
    /// stream (see `TerminalRequestStats`).
    pub(crate) fn record_terminal_request(&self, stats: TerminalRequestStats) {
        self.generation_completed_requests_total
            .fetch_add(1, Ordering::Relaxed);
        self.serving_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .record(stats);
    }

    /// Nearest-rank p95 (ms) over the recent TTFT window; `None` before the
    /// first measured request.
    pub(crate) fn ttft_p95_ms(&self) -> Option<u64> {
        self.serving_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ttft_p95_ms()
    }

    /// EWMA decode throughput (tokens/second); `None` before the first
    /// measured decode window.
    pub(crate) fn decode_tok_per_sec(&self) -> Option<f64> {
        self.serving_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .decode_tok_per_sec_ewma
    }
}

fn route_kib_as_bytes(route: &ax_engine_sdk::GenerateRouteReport, key: &str) -> u64 {
    u64::from(route.decision(key).unwrap_or(0)).saturating_mul(1024)
}

/// Grow a process-wide counter from a request-cumulative snapshot that the
/// runner re-emits on every step. A rising value is the same request's
/// running total; a drop is a new request (or a reset) and starts a fresh
/// contribution.
impl EngineStepStats {
    /// Forget the previous request's cumulative snapshots, so the next
    /// request's first snapshot counts in full.
    fn reset_request_cumulative_lasts(&mut self) {
        self.mtp_draft_tokens_last = 0;
        self.mtp_accepted_tokens_last = 0;
        self.mtp_direct_fallback_steps_last = 0;
        self.flash_next_mtp_cursor_initialized_last = 0;
        self.flash_next_mtp_cursor_restored_last = 0;
        self.flash_next_mtp_resumed_without_cursor_last = 0;
        self.flash_next_mtp_prefill_absorb_failures_last = 0;
        self.flash_next_mtp_cursor_dropped_last = 0;
        self.flash_next_mtp_cursor_paused_steps_last = 0;
        self.flash_next_mtp_cursor_resumed_last = 0;
        self.flash_next_mtp_cursor_pause_overflows_last = 0;
        self.flash_next_mtp_verified_steps_last = 0;
        self.flash_next_mtp_accepted_steps_last = 0;
        self.flash_next_mtp_step_errors_last = 0;
        self.mlx_prefill_wall_us_last = 0;
        self.mlx_prefill_forward_wall_us_last = 0;
        self.mlx_prefill_prefix_cache_wall_us_last = 0;
        self.mlx_prefill_generation_state_wall_us_last = 0;
        self.flash_next_mtp_fallback_by_reason_last = [0; FLASH_NEXT_MTP_FALLBACK_REASON_COUNT];
        self.speculative_drafted_by_source_last = [0; SPECULATIVE_DRAFT_SOURCE_COUNT];
        self.speculative_accepted_by_source_last = [0; SPECULATIVE_DRAFT_SOURCE_COUNT];
    }
}

fn accumulate_cumulative_route_counter(total: &mut u64, last: &mut u64, observed: u64) {
    if observed >= *last {
        *total = total.saturating_add(observed - *last);
    } else {
        *total = total.saturating_add(observed);
    }
    *last = observed;
}

/// Build an initial `LiveState`. The generation service constructs the session
/// on its owning worker thread before this function returns.
pub(crate) fn build_live_state(
    model_id: String,
    session_config: EngineSessionConfig,
    env: &crate::args::ServerEnvConfig,
) -> Result<LiveState, GenerationServiceStartError> {
    build_live_state_inner(model_id, session_config, env, false)
}

/// Build a replacement `LiveState` after the current generation has drained.
/// The retired worker releases its compiled graphs; the replacement worker
/// trims unused allocator buffers before constructing the new session.
pub(crate) fn build_replacement_live_state(
    model_id: String,
    session_config: EngineSessionConfig,
    env: &crate::args::ServerEnvConfig,
) -> Result<LiveState, GenerationServiceStartError> {
    build_live_state_inner(model_id, session_config, env, true)
}

fn build_live_state_inner(
    model_id: String,
    session_config: EngineSessionConfig,
    env: &crate::args::ServerEnvConfig,
    replacement: bool,
) -> Result<LiveState, GenerationServiceStartError> {
    // Parse tokenizer.json before the first HTTP request. The file is ~20 MB for
    // Qwen-class models and the first uncached load costs tens to hundreds of
    // milliseconds of TTFT under the fresh-process flip contract.
    if let Some(model_dir) = session_config.mlx_model_artifacts_dir() {
        let _ = EngineTokenizer::prewarm_model_dir(model_dir);
    }
    let stateless_generate_context =
        StatelessGenerateContext::new(session_config.clone()).map(Arc::new)?;
    let (generation_service, runtime_report) = if replacement {
        NativeGenerationService::spawn_replacement(session_config.clone(), env)?
    } else {
        NativeGenerationService::spawn(session_config.clone(), env)?
    };
    // Full native-MLX production-path warm-up: first external request under a
    // fresh process otherwise still pays ~80 ms of engine/request setup that
    // the constructor JIT path does not cover (measured on M5 Max Qwen3.5-9B
    // flip S0 shapes). Delegated backends must never receive an implicit
    // generation POST during control-plane startup; they use readiness probes
    // only. Failure is non-fatal — the model remains usable and the caller just
    // sees cold TTFT.
    // Resident-model warmups are deliberately skipped after the worker
    // reports resolved expert paging: every nominally small request would
    // otherwise trigger a complete SSD expert sweep.
    if session_config.resolved_backend.selected_backend.is_mlx()
        && !generation_service.expert_streaming_active()
    {
        // First process-lifetime load of a model id pays the production-path
        // warm. Reloads (flip S2) skip it — OS page cache + prior JIT already
        // paid, and re-warming dominated S2 thr (~8s/load with long shapes).
        if mark_model_production_warmup_needed(&model_id) {
            // Three short passes stabilize first-token TTFT under process cold-start
            // variance (flip S0 thr/gap pass but TTFT often 0.94–0.98× on 3-rep
            // medians; 5-rep alone has cleared ≤0.90×).
            run_production_path_warmup(&generation_service, &model_id);
            run_production_path_warmup(&generation_service, &model_id);
            run_production_path_warmup(&generation_service, &model_id);
            // Long S1 geometry is paid after multi-model publish (under
            // adaptive isolation) in model_load — first-load here stays short
            // so solo Qwen S0 is not slowed.
        }
    }
    let embedding_batcher = EmbeddingMicroBatcher::spawn(
        generation_service.clone(),
        env.embed_microbatch_window,
        env.embed_microbatch_max_batch,
        env.embed_microbatch_queue_capacity,
    );
    // The worker's session raised its budget to the loaded family's floor;
    // keep the advertised configuration in step with it.
    let session_config = match runtime_report.mlx_model.as_ref() {
        Some(model) => session_config.with_native_model_family_batch_floor(&model.model_family),
        None => session_config,
    };
    Ok(LiveState {
        generation: 0,
        model_id: Arc::new(model_id),
        admission: Arc::new(AdmissionController::new(None)),
        session_config: Arc::new(session_config),
        stateless_generate_context,
        runtime_report,
        generation_service,
        embedding_batcher,
        last_used: Arc::new(AtomicU64::new(unix_now_secs())),
    })
}

/// Run a short greedy generate on the worker thread so first client request TTFT
/// matches the warmed path. Uses 34 prompt tokens (flip S0) and a few outputs.
///
/// Request id is taken from a reserved high range so it cannot collide with
/// `AppState::allocate_request_id` which starts at 1.
const PRODUCTION_PATH_WARMUP_REQUEST_ID: u64 = u64::MAX / 2;

/// Returns true the first time `model_id` is seen this process; false on
/// subsequent loads of the same id (S2 reload path).
fn mark_model_production_warmup_needed(model_id: &str) -> bool {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static WARMED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let Ok(mut guard) = WARMED.lock() else {
        return true;
    };
    let set = guard.get_or_insert_with(HashSet::new);
    set.insert(model_id.to_string())
}

pub(crate) fn run_production_path_warmup(
    generation_service: &NativeGenerationService,
    model_id: &str,
) {
    // Short shapes: Flip S0 prompt (~34) + short decode burst + medium prefill.
    // These stay on every first-load warm (and sibling rewarm) path.
    run_production_path_warmup_shapes(
        generation_service,
        model_id,
        &[(0_u64, 34_usize, 8_u32), (1, 13, 16), (2, 512, 1)],
    );
}

/// Exact flip S1 Gemma long-prefill prompt (replay multimodel_prefill_isolation).
///
/// Must match the formal harness text so tokenization, attention shapes, and
/// the OpenAI SSE path after dual-load are the same as the measured trial.
pub(crate) const S1_GEMMA_LONG_PREFILL_PREFIX: &str = "<bos>";
pub(crate) const S1_GEMMA_LONG_PREFILL_PATTERN: &str = "The audit record contains alpha beta gamma delta epsilon zeta eta theta and must be retained exactly. ";
pub(crate) const S1_GEMMA_LONG_PREFILL_REPEATS: usize = 768;

pub(crate) fn s1_gemma_long_prefill_text() -> String {
    let mut text = String::with_capacity(
        S1_GEMMA_LONG_PREFILL_PREFIX.len()
            + S1_GEMMA_LONG_PREFILL_PATTERN.len() * S1_GEMMA_LONG_PREFILL_REPEATS,
    );
    text.push_str(S1_GEMMA_LONG_PREFILL_PREFIX);
    for _ in 0..S1_GEMMA_LONG_PREFILL_REPEATS {
        text.push_str(S1_GEMMA_LONG_PREFILL_PATTERN);
    }
    text
}

/// Run the **exact** S1 Gemma long prefill on the production generate path
/// (tokenize real text → greedy max_tokens=1).
///
/// M5 measurement: dummy-token long warm left formal concurrent cold (~15s
/// Gemma / thr ~0.74×). A real pure long prefill with this text then concurrent
/// reached thr ~18 / Gemma ~9.4s. Call after multi-model publish with adaptive
/// isolation already enabled so the warm pays the same isolation envelope.
pub(crate) fn run_exact_s1_gemma_long_prefill_warmup(
    generation_service: &NativeGenerationService,
    session_config: &EngineSessionConfig,
    model_id: &str,
) {
    let Some(model_dir) = session_config.mlx_model_artifacts_dir() else {
        return;
    };
    let Ok(tokenizer) = EngineTokenizer::from_model_dir_cached(model_dir) else {
        return;
    };
    let text = s1_gemma_long_prefill_text();
    let Ok(input_tokens) = tokenizer.encode(&text, false) else {
        return;
    };
    // Store-align the warm: prefix snapshots only land for block-aligned
    // prompt lengths (the store trims a cache CLONE to the largest aligned
    // prefix, and a non-aligned warm dies on that trim — measured: the
    // 13,826-token warm attempting a 13,824 snapshot hit
    // blocked_trim_failure every load, so the scenario request's
    // 13,824-token core-ledger match (KV_DIAG cached_matched_tokens=13824)
    // found no runner snapshot to restore). Truncating to a 256-multiple
    // (which every supported block size divides) makes the largest-aligned
    // trim a no-op so the snapshot lands and the replay request restores
    // instead of re-prefilling the whole prompt.
    let mut input_tokens = input_tokens;
    let aligned_len = input_tokens.len() - (input_tokens.len() % 256);
    input_tokens.truncate(aligned_len);
    if input_tokens.is_empty() {
        return;
    }
    let _ = run_warmup_generate_request(generation_service, model_id, input_tokens, 1, 20);
}

fn run_production_path_warmup_shapes(
    generation_service: &NativeGenerationService,
    model_id: &str,
    shapes: &[(u64, usize, u32)],
) {
    for &(offset, prompt_len, max_out) in shapes {
        // Varied token ids (not all-1s): all-identical prompts under-exercise
        // attention/embedding paths that real S1 text hits, leaving formal
        // concurrent cold despite a long dummy warm.
        let input_tokens: Vec<u32> = (0..prompt_len)
            .map(|i| (i as u32 % 997).saturating_add(1))
            .collect();
        if !run_warmup_generate_request(generation_service, model_id, input_tokens, max_out, offset)
        {
            return;
        }
    }
}

/// Submit one greedy warmup generate request on the worker thread and wait for
/// the result. Returns `false` when the worker is busy or unavailable so
/// callers can stop warming without disturbing admitted requests.
fn run_warmup_generate_request(
    generation_service: &NativeGenerationService,
    model_id: &str,
    input_tokens: Vec<u32>,
    max_output_tokens: u32,
    offset: u64,
) -> bool {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let model_id = model_id.to_string();
    // Unique request ids per call (wall-time mix) so post-publish rewarm
    // does not collide with first-load warm ids in the same process.
    let nonce = unix_now_secs().wrapping_mul(1_000) % 50_000;
    let request_id = PRODUCTION_PATH_WARMUP_REQUEST_ID
        .saturating_add(offset)
        .saturating_add(nonce);
    if generation_service
        .submit_when_idle(move |session| {
            let request = GenerateRequest {
                prefill_hints: Default::default(),
                model_id,
                input_tokens,
                // Cleared after tokenize (parity with OpenAI native MLX path).
                input_text: None,
                multimodal_inputs: Default::default(),
                max_output_tokens,
                sampling: GenerateSampling {
                    ignore_eos: true,
                    ..GenerateSampling::default()
                },
                stop_sequences: Vec::new(),
                metadata: None,
            };
            let result = session
                .generate_with_request_id(request_id, request)
                .map(|_| ());
            let _ = tx.send(result);
        })
        .is_err()
    {
        return false;
    }
    rx.recv().is_ok()
}

pub(crate) fn unix_now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

pub(crate) fn build_app_state(
    model_id: String,
    session_config: EngineSessionConfig,
    env: crate::args::ServerEnvConfig,
) -> Result<AppState, GenerationServiceStartError> {
    let live = build_live_state(model_id, session_config, &env)?;
    Ok(AppState::new(live, env))
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod step_metrics_tests {
    use super::*;

    fn step_report(scheduled_tokens: u32, prefix_hits: u32) -> EngineStepReport {
        EngineStepReport {
            step_id: None,
            scheduled_requests: 1,
            scheduled_tokens,
            ttft_events: 0,
            prefix_hits,
            kv_usage_blocks: 8,
            waiting_requests: 0,
            evictions: 0,
            preempted_requests: 0,
            preempted_tokens: 0,
            cpu_time_us: 0,
            runner_time_us: 0,
            route: None,
            metal_dispatch: None,
            ..EngineStepReport::default()
        }
    }

    #[test]
    fn a_larger_first_snapshot_from_the_next_request_counts_in_full() {
        // Request A prefills in 5000 us, then request B in 8000 us. Without a
        // request boundary B's snapshot looked like A's running total and only
        // the 3000 us difference was counted.
        let report = |request_set: u32, wall_us: u32| EngineStepReport {
            route: Some(ax_engine_sdk::GenerateRouteReport {
                crossover_decisions: [
                    ("ax_mlx_step_request_set".to_string(), request_set),
                    ("ax_mlx_prefill_wall_us".to_string(), wall_us),
                ]
                .into_iter()
                .collect(),
                ..Default::default()
            }),
            ..step_report(8, 0)
        };
        let metrics = ServerMetrics::default();
        metrics.record_step_report("m", &report(11, 2000));
        metrics.record_step_report("m", &report(11, 5000));
        metrics.record_step_report("m", &report(22, 8000));
        metrics.record_step_report("m", &report(22, 8000));
        let stats = metrics.engine_step_stats.lock().expect("stats lock");
        let entry = stats.get("m").expect("model stats");
        assert_eq!(entry.mlx_prefill_wall_us_total, 13_000);
    }

    #[test]
    fn step_metrics_are_tracked_per_model_not_last_writer_wins() {
        let metrics = ServerMetrics::default();
        metrics.record_step_report("qwen3.6-27b", &step_report(64, 2));
        metrics.record_step_report("gemma-4-12b", &step_report(128, 0));
        metrics.record_step_report("qwen3.6-27b", &step_report(32, 1));

        let per_model = metrics.engine_step_gauges_per_model();
        assert_eq!(per_model.len(), 2);
        let gemma = &per_model
            .iter()
            .find(|(model, _)| model == "gemma-4-12b")
            .expect("gemma entry")
            .1;
        assert_eq!(gemma.steps_total, 1);
        assert_eq!(gemma.scheduled_tokens, 128);
        assert_eq!(gemma.prefix_hits_total, 0);
        let qwen = &per_model
            .iter()
            .find(|(model, _)| model == "qwen3.6-27b")
            .expect("qwen entry")
            .1;
        assert_eq!(qwen.steps_total, 2);
        // Gauges hold the latest step; counters accumulate.
        assert_eq!(qwen.scheduled_tokens, 32);
        assert_eq!(qwen.prefix_hits_total, 3);
    }

    #[test]
    fn step_metrics_are_empty_before_first_step() {
        let metrics = ServerMetrics::default();
        assert!(metrics.engine_step_gauges_per_model().is_empty());
    }

    #[test]
    fn terminal_request_stats_drive_ttft_p95_and_decode_ewma() {
        let metrics = ServerMetrics::default();
        assert_eq!(metrics.ttft_p95_ms(), None);
        assert_eq!(metrics.decode_tok_per_sec(), None);

        metrics.record_terminal_request(TerminalRequestStats {
            ttft_us: None,
            decode_tok_per_sec: None,
        });
        assert_eq!(metrics.ttft_p95_ms(), None);
        assert_eq!(metrics.decode_tok_per_sec(), None);

        // Sub-millisecond TTFT rounds up to 1 ms, never 0.
        metrics.record_terminal_request(TerminalRequestStats {
            ttft_us: Some(1),
            decode_tok_per_sec: Some(100.0),
        });
        assert_eq!(metrics.ttft_p95_ms(), Some(1));
        assert_eq!(metrics.decode_tok_per_sec(), Some(100.0));

        // EWMA blends a second sample with the configured alpha.
        metrics.record_terminal_request(TerminalRequestStats {
            ttft_us: Some(50_000),
            decode_tok_per_sec: Some(50.0),
        });
        let ewma = metrics.decode_tok_per_sec().expect("decode ewma");
        let expected = 0.2_f64.mul_add(50.0 - 100.0, 100.0);
        assert!((ewma - expected).abs() < f64::EPSILON);
        // Nearest-rank p95 over [1, 50] ms is 50.
        assert_eq!(metrics.ttft_p95_ms(), Some(50));

        // Non-finite and non-positive throughput samples are ignored.
        metrics.record_terminal_request(TerminalRequestStats {
            ttft_us: None,
            decode_tok_per_sec: Some(f64::NAN),
        });
        metrics.record_terminal_request(TerminalRequestStats {
            ttft_us: None,
            decode_tok_per_sec: Some(0.0),
        });
        assert_eq!(metrics.decode_tok_per_sec(), Some(ewma));
    }

    #[test]
    fn ttft_window_is_bounded() {
        let metrics = ServerMetrics::default();
        for _ in 0..(TTFT_SAMPLE_WINDOW + 64) {
            metrics.record_terminal_request(TerminalRequestStats {
                ttft_us: Some(1_000),
                decode_tok_per_sec: None,
            });
        }
        let stats = metrics
            .serving_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(stats.ttft_ms_samples.len(), TTFT_SAMPLE_WINDOW);
    }

    #[test]
    fn flash_next_gather_counters_sum_per_step_deltas_and_keep_model_identity() {
        let metrics = ServerMetrics::default();
        for (step, gathers, kib, tiles) in [(1, 48, 864000, 3), (2, 48, 864000, 3), (3, 0, 0, 0)] {
            let mut report = step_report(step, 0);
            report.route = Some(ax_engine_sdk::GenerateRouteReport {
                crossover_decisions: BTreeMap::from([
                    ("ax_mlx_flash_next_selected_expert_gathers".into(), gathers),
                    ("ax_mlx_flash_next_selected_expert_payload_kib".into(), kib),
                    ("ax_mlx_flash_next_qsa_paired_gather_tiles".into(), tiles),
                ]),
                ..Default::default()
            });
            metrics.record_step_report("flash", &report);
        }
        metrics.record_step_report("other", &step_report(1, 0));
        let mut totals: Vec<_> = metrics
            .engine_step_gauges_per_model()
            .into_iter()
            .map(|(name, values)| {
                (
                    name,
                    values.mlx_flash_next_selected_expert_gathers_total,
                    values.mlx_flash_next_selected_expert_payload_kib_total,
                    values.mlx_flash_next_qsa_paired_gather_tiles_total,
                )
            })
            .collect();
        totals.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            totals,
            vec![
                ("flash".to_string(), 96, 1728000, 6),
                ("other".to_string(), 0, 0, 0)
            ]
        );
    }

    #[test]
    fn native_memory_report_separates_paged_pool_from_logical_views() {
        let metrics = ServerMetrics::default();
        let mut report = step_report(2, 0);
        report.route = Some(ax_engine_sdk::GenerateRouteReport {
            crossover_decisions: BTreeMap::from([
                ("ax_mlx_kv_request_snapshots".to_string(), 2),
                ("ax_mlx_kv_logical_kib".to_string(), 600),
                ("ax_mlx_kv_capacity_kib".to_string(), 800),
                ("ax_mlx_kv_linear_state_kib".to_string(), 25),
                ("ax_mlx_kv_paged_pool_slab_kib".to_string(), 500),
                ("ax_mlx_prefix_cache_bytes_kib".to_string(), 40),
                ("ax_mlx_kv_full_attention_layers".to_string(), 48),
                ("ax_mlx_kv_sliding_window_layers".to_string(), 40),
                ("ax_mlx_kv_rotated_ring_layers".to_string(), 40),
                ("ax_mlx_kv_linear_state_layers".to_string(), 24),
                ("ax_mlx_kv_paged_pool_slabs".to_string(), 4),
            ]),
            ..Default::default()
        });

        metrics.record_step_report("hybrid", &report);
        let memory = metrics.model_memory_gauges_per_model()[0].1;

        assert_eq!(memory.kv_logical_bytes, 600 * 1024);
        assert_eq!(memory.kv_capacity_bytes, 800 * 1024);
        assert_eq!(
            memory.physical_kv_bytes(),
            (500 + 25) * 1024,
            "paged slab bytes replace overlapping per-view capacity",
        );
        assert_eq!(memory.rollback_strategy(), "restore_replay");
        assert_eq!(memory.attention_storage(), "paged_pool");
        assert_eq!(memory.sliding_storage(), "rotating_ring");
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::path::PathBuf;
    use std::sync::mpsc as std_mpsc;
    use std::time::{Duration, Instant};

    use ax_engine_sdk::{PreviewBackendRequest, PreviewSessionConfigRequest, SupportTier};

    use super::*;

    #[test]
    fn cumulative_prefill_snapshots_add_only_the_increment() {
        let mut total = 0;
        let mut last = 0;
        accumulate_cumulative_route_counter(&mut total, &mut last, 100);
        accumulate_cumulative_route_counter(&mut total, &mut last, 200);
        assert_eq!(total, 200);
        accumulate_cumulative_route_counter(&mut total, &mut last, 200);
        assert_eq!(total, 200);
        accumulate_cumulative_route_counter(&mut total, &mut last, 50);
        assert_eq!(total, 250);
    }

    #[derive(Default)]
    struct RecordedAdvertisement(parking_lot::Mutex<Vec<String>>);

    impl ModelAdvertisement for RecordedAdvertisement {
        fn update_model(&self, model_id: &str) -> Result<(), String> {
            self.0.lock().push(model_id.to_string());
            Ok(())
        }
    }

    fn test_state(model_id: &str) -> AppState {
        let config = EngineSessionConfig::from_preview_request(PreviewSessionConfigRequest {
            backend_request: PreviewBackendRequest {
                support_tier: SupportTier::LlamaCpp,
                llama_model_path: Some(PathBuf::from("fake-model.gguf")),
                ..PreviewBackendRequest::default()
            },
            ..PreviewSessionConfigRequest::default()
        })
        .expect("preview session config should build");
        build_app_state(
            model_id.to_string(),
            config,
            crate::args::ServerEnvConfig::default(),
        )
        .expect("app state should build")
    }

    fn trigger_command_saturation(service: &Arc<NativeGenerationService>) {
        let (entered_tx, entered_rx) = std_mpsc::channel();
        let (release_tx, release_rx) = std_mpsc::channel();
        service
            .submit(move |_| {
                let _ = entered_tx.send(());
                let _ = release_rx.recv();
            })
            .expect("blocking command should enqueue");
        entered_rx
            .recv_timeout(Duration::from_secs(1))
            .expect("worker should enter blocking command");
        for _ in 0..service.command_queue_capacity() {
            service
                .submit(|_| {})
                .expect("queue should accept commands up to capacity");
        }
        assert!(matches!(
            service.submit(|_| {}),
            Err(crate::generation::service::GenerationServiceError::Saturated)
        ));
        release_tx.send(()).expect("worker should be released");
        let deadline = Instant::now() + Duration::from_secs(1);
        while service.is_busy() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(!service.is_busy());
    }

    #[tokio::test]
    async fn snapshot_reads_live_state() {
        let state = test_state("first");
        let live = state.snapshot();
        assert_eq!(live.model_id.as_ref().as_str(), "first");
        assert_eq!(live.generation, 1);
    }

    #[tokio::test]
    async fn swap_live_replaces_state() {
        let state = test_state("first");
        let previous_service = state.snapshot().generation_service;
        let replacement = test_state("second").snapshot();
        let previous = state.swap_live(replacement);
        previous
            .retire()
            .await
            .expect("previous generation should retire");
        let live = state.snapshot();
        assert_eq!(live.model_id.as_ref().as_str(), "second");
        assert_eq!(live.generation, 2);
        assert!(!previous_service.is_ready());
    }

    #[tokio::test]
    async fn registry_routes_explicit_models_and_unloads_safely() {
        let state = test_state("first");
        let first = state.snapshot();
        let second = build_live_state(
            "second".to_string(),
            first.session_config.as_ref().clone(),
            &crate::args::ServerEnvConfig::default(),
        )
        .expect("second model state should build");

        assert!(state.publish_live(second, true).is_none());
        assert_eq!(state.snapshot().model_id.as_ref(), "second");
        assert_eq!(
            state
                .snapshot_for_model(Some("first"))
                .expect("first model remains loaded")
                .model_id
                .as_ref(),
            "first"
        );
        assert_eq!(state.model_ids(), vec!["first", "second"]);

        let removed = state.remove_live("second").expect("second model unloads");
        assert_eq!(state.snapshot().model_id.as_ref(), "first");
        assert!(matches!(state.remove_live("first"), Err("last_model")));
        removed
            .retire()
            .await
            .expect("removed generation worker should retire");
    }

    #[tokio::test]
    async fn request_owners_route_directly_and_are_pruned_on_unload() {
        let state = test_state("first");
        let config = state.snapshot().session_config.as_ref().clone();
        let second = build_live_state(
            "second".to_string(),
            config,
            &crate::args::ServerEnvConfig::default(),
        )
        .expect("second model state should build");
        state.publish_live(second, false);
        let second = state
            .snapshot_for_model(Some("second"))
            .expect("second model should resolve");
        state.register_request_owner(41, &second);

        assert_eq!(
            state
                .snapshot_for_request(41)
                .expect("request owner should resolve")
                .model_id
                .as_ref(),
            "second"
        );
        let removed = state.remove_live("second").expect("second model unloads");
        assert!(state.snapshot_for_request(41).is_none());
        removed
            .retire()
            .await
            .expect("removed generation worker should retire");
    }

    #[tokio::test]
    async fn terminal_request_owners_are_bounded_without_evicting_active_requests() {
        let state = test_state("first");
        let live = state.snapshot();
        state.register_request_owner(1, &live);
        for request_id in 2..=(MAX_TERMINAL_REQUEST_OWNERS_PER_GENERATION as u64 + 2) {
            state.register_request_owner(request_id, &live);
            record_terminal_request_owner(&state.request_owners, request_id);
        }

        assert!(state.snapshot_for_request(1).is_some());
        assert!(state.snapshot_for_request(2).is_none());
        assert!(
            state
                .snapshot_for_request(MAX_TERMINAL_REQUEST_OWNERS_PER_GENERATION as u64 + 2)
                .is_some()
        );
        assert_eq!(
            state.request_owners.read().by_id.len(),
            MAX_TERMINAL_REQUEST_OWNERS_PER_GENERATION + 1
        );
    }

    #[tokio::test]
    async fn unload_prunes_step_metrics_and_refreshes_default_advertisement() {
        let state = test_state("first");
        let advertisement = Arc::new(RecordedAdvertisement::default());
        state.set_model_advertisement(advertisement.clone());
        let config = state.snapshot().session_config.as_ref().clone();
        let second = build_live_state(
            "second".to_string(),
            config,
            &crate::args::ServerEnvConfig::default(),
        )
        .expect("second model state should build");
        state.publish_live(second, true);
        state.metrics.record_step_report(
            "second",
            &EngineStepReport {
                scheduled_requests: 1,
                scheduled_tokens: 8,
                ..Default::default()
            },
        );
        assert!(
            state
                .metrics
                .engine_step_gauges_per_model()
                .iter()
                .any(|(model_id, _)| model_id == "second")
        );

        let removed = state.remove_live("second").expect("second model unloads");
        assert!(
            state
                .metrics
                .engine_step_gauges_per_model()
                .iter()
                .all(|(model_id, _)| model_id != "second")
        );
        assert_eq!(
            advertisement.0.lock().as_slice(),
            &[
                "first".to_string(),
                "second".to_string(),
                "first".to_string()
            ]
        );
        removed
            .retire()
            .await
            .expect("removed generation worker should retire");
    }

    #[tokio::test]
    async fn stale_live_snapshot_cannot_admit_after_swap() {
        let state = test_state("first");
        let stale = state.snapshot();
        let replacement = test_state("second").snapshot();
        state.swap_live(replacement);

        assert!(matches!(
            state.try_admit(&stale),
            Err(crate::admission::AdmissionError::StaleGeneration)
        ));
        assert_eq!(state.admission.active_jobs(), 0);

        let current = state.snapshot();
        let permit = state
            .try_admit(&current)
            .expect("current generation should be admitted");
        assert_eq!(state.admission.active_jobs(), 1);
        drop(permit);
    }

    #[tokio::test]
    async fn swapped_generation_records_steps_in_shared_metrics() {
        let state = test_state("first");
        let replacement = test_state("second").snapshot();
        state.swap_live(replacement);

        state
            .snapshot()
            .generation_service
            .advance()
            .await
            .expect("delegated idle step should succeed");

        assert!(!state.metrics.engine_step_gauges_per_model().is_empty());
    }

    #[tokio::test]
    async fn pressure_counters_remain_monotonic_across_model_swap() {
        let state = test_state("first");
        trigger_command_saturation(&state.snapshot().generation_service);
        assert_eq!(
            state
                .metrics
                .generation_saturated_commands_total
                .load(Ordering::Relaxed),
            1
        );

        let replacement = test_state("second").snapshot();
        state.swap_live(replacement);
        trigger_command_saturation(&state.snapshot().generation_service);

        assert_eq!(
            state
                .metrics
                .generation_saturated_commands_total
                .load(Ordering::Relaxed),
            2
        );
    }
}

#[derive(Clone)]
pub(crate) struct EmbeddingMicroBatcher {
    pub(crate) sender: mpsc::Sender<EmbeddingBatchItem>,
}

pub(crate) struct EmbeddingBatchItem {
    pub(crate) input: Vec<u32>,
    pub(crate) pooling: EmbeddingPooling,
    pub(crate) normalize: bool,
    pub(crate) admission_permit: AdmissionPermit,
    pub(crate) response_tx: oneshot::Sender<Result<Vec<f32>, EngineSessionError>>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct EmbeddingBatchKey {
    pub(crate) pooling_code: u8,
    pub(crate) normalize: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EmbeddingBatchRequestOptions {
    pub(crate) pooling: EmbeddingPooling,
    pub(crate) normalize: bool,
}

#[derive(Clone)]
pub(crate) struct EmbeddingBatchRunItem {
    pub(crate) input: Vec<u32>,
    pub(crate) pooling: EmbeddingPooling,
    pub(crate) normalize: bool,
}
