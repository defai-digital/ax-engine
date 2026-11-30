#![allow(
    clippy::collapsible_if,
    clippy::needless_update,
    clippy::too_many_arguments,
    clippy::unnecessary_lazy_evaluations
)]

//! Rust SDK facade for AX Engine runtimes.
//!
//! Most callers should build an [`EngineSessionConfig`] and use
//! [`EngineSession`] or [`StatelessGenerateContext`] from the crate root. The
//! root re-exports are the compatibility surface used by the server, Python
//! bindings, CLI tools, and downstream integrations.
//!
//! Backend-specific modules such as [`llama_cpp`] and [`mlx_lm`] remain public
//! for advanced configuration and delegated runtime wiring. Prefer the session
//! facade unless the integration needs backend-native request or stream types.
//! The internal `session/*` module tree owns lifecycle details while preserving
//! the existing crate-root exports.

pub use ax_engine_core::gemma4_unified::{
    Gemma4UnifiedAudioInput, Gemma4UnifiedAudioProcessor, Gemma4UnifiedAudioRuntimeInput,
    Gemma4UnifiedError, Gemma4UnifiedImageInput, Gemma4UnifiedImageRuntimeInput,
    Gemma4UnifiedModality, Gemma4UnifiedProcessorConfig, Gemma4UnifiedRuntimeInputError,
    Gemma4UnifiedRuntimeInputs, Gemma4UnifiedSoftTokenRange, Gemma4UnifiedTokenSpan,
    Gemma4UnifiedVideoInput, Gemma4UnifiedVideoRuntimeInput, Gemma4UnifiedVisionProcessor,
    is_standard_gemma4_encoder_model_type,
};
pub use ax_engine_core::presence_frequency_penalty_active;
pub use ax_engine_core::qwen3_vl::{
    Qwen3VlImageRuntimeInput, Qwen3VlRuntimeInputError, Qwen3VlRuntimeInputs,
};
pub use ax_engine_core::{
    CacheGroupId, EmbeddingMatrix, EmbeddingPooling, KvManagerConfig, NativeDiffusionConfig,
    NativeLinearAttentionConfig, NativeMlaAttentionConfig, RequestMultimodalInputError,
    RequestMultimodalInputs, RequestWorkloadHints, UNLIMITED_OCR_BASE_SOFT_TOKEN_COUNT,
    UnlimitedOcrImageRuntimeInput, UnlimitedOcrRuntimeInputError, UnlimitedOcrRuntimeInputs,
};
pub use ax_engine_core::{
    MiniCpmV46ImageRuntimeInput, MiniCpmV46RuntimeInputError, MiniCpmV46RuntimeInputs,
};
pub use ax_engine_core::{
    NemotronOmniAudioRuntimeInput, NemotronOmniImageRuntimeInput, NemotronOmniRuntimeInputError,
    NemotronOmniRuntimeInputs,
};
#[cfg(feature = "mlx-native")]
pub use ax_engine_mlx::MlxPrefixCacheStore;
#[cfg(feature = "mlx-native")]
pub use ax_engine_mlx::idle_residency::{
    IdleResidencyConfig, IdleResidencyPolicy, IdleStopReason, IdleTickContext, IdleTickDecision,
};

pub mod backend;
mod delegated_http;
pub mod generate;
mod host;
pub mod llama_cpp;
pub mod mlx_lm;
#[cfg(feature = "mlx-native")]
pub mod ncm;
pub mod request;
pub mod session;
#[cfg(feature = "tokenizer")]
pub mod tokenizer;
#[cfg(feature = "tokenizer")]
pub use tokenizer::{EngineTokenizer, EngineTokenizerError};

pub use backend::{
    BackendContractError, BackendPolicy, CapabilityLevel, CapabilityReport, DelegatedReadiness,
    DelegatedRuntimeReport, HostReport, MetalToolchainReport, NativeModelArtifactsSource,
    NativeModelReport, NativeRunnerKind, NativeRuntimeArtifactsSource, NativeRuntimeReport,
    NativeRuntimeStatus, NativeSourceQuantization, PreviewBackendMode, PreviewBackendRequest,
    PreviewBackendResolution, PreviewBackendResolutionError, RedactedEndpoint, ResolutionPolicy,
    ResolvedBackend, RuntimeReport, SelectedBackend, SupportTier, ToolStatusReport,
    current_host_report, current_metal_toolchain_report, preview_support_tier_from_label,
    resolve_preview_backend,
};
pub use delegated_http::{
    DEFAULT_DELEGATED_HTTP_CONNECT_TIMEOUT_SECS, DEFAULT_DELEGATED_HTTP_IO_TIMEOUT_SECS,
    DelegatedHttpTimeouts,
};
pub use generate::{
    GenerateFinishReason, GenerateMtpReport, GeneratePerformanceReport, GenerateRequest,
    GenerateResponse, GenerateRouteReport, GenerateSampling, GenerateStatus, GenerateStreamEvent,
    GenerateStreamRequestEvent, GenerateStreamResponseEvent, GenerateStreamStepEvent,
    JsonConstraintStatus, PreparedJsonConstraint,
};
pub use llama_cpp::{
    LlamaCppBackendError, LlamaCppChatGenerateRequest, LlamaCppChatMessage, LlamaCppCliConfig,
    LlamaCppConfig, LlamaCppServerCompletionConfig, LlamaCppStreamChunk, LlamaCppStreamHandle,
    run_blocking_chat_generate as run_blocking_llama_cpp_chat_generate,
    start_streaming_chat_generate as start_streaming_llama_cpp_chat_generate,
};
pub use mlx_lm::{
    MlxLmBackendError, MlxLmChatGenerateRequest, MlxLmChatMessage, MlxLmConfig,
    MlxLmServerCompletionConfig, MlxLmStreamChunkResult, MlxLmStreamHandle,
    finish_reason_from_mlx_lm, run_blocking_chat_generate,
    run_blocking_chat_generate_with_reasoning, start_streaming_chat_generate,
};
pub use request::{
    Dflash2TokenDelta, EngineStepReport, MetalDispatchKernelStepReport,
    MetalDispatchNumericStepReport, MetalDispatchStepReport, MetalDispatchValidationStepReport,
    SessionRequestReport, SessionRequestState,
};
pub use session::{
    EngineSession, EngineSessionConfig, EngineSessionError, GenerateStream,
    GenerateStreamPerformance, GenerateStreamState, MlxMtpPolicy, MlxNumericsMode,
    MlxStreamExpertsMode, PreviewSessionConfigError, PreviewSessionConfigRequest,
    ResolvedSessionConfigRequest, SpeechTranscription, StatelessGenerateContext,
    UNLIMITED_OCR2_MIN_MAX_BATCH_TOKENS, install_mlx_numerics_mode, installed_mlx_numerics_name,
};
