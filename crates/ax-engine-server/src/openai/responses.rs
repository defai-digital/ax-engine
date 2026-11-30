use ax_engine_sdk::{EngineTokenizer, GenerateFinishReason, GenerateResponse, GenerateRouteReport};
use axum::Json;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use serde_json::Value;

use super::requests::{OpenAiResponseOptions, OpenAiToolContract};
use super::schema::{
    OpenAiChatCompletionChoice, OpenAiChatCompletionResponse, OpenAiChatLogprobs,
    OpenAiChatMessageResponse, OpenAiChatTokenLogprob, OpenAiCompletionChoice,
    OpenAiCompletionLogprobs, OpenAiCompletionResponse, OpenAiCompletionTokensDetails,
    OpenAiFunctionCall, OpenAiInferencePerformance, OpenAiPromptTokensDetails, OpenAiStreamKind,
    OpenAiToolCall, OpenAiUsage,
};
use super::tool_names;
use super::validation::unix_timestamp_secs;
use crate::app_state::LiveState;
use crate::errors::{ErrorResponse, error_response};

impl OpenAiStreamKind {
    pub(crate) fn response_id(self, request_id: u64) -> String {
        match self {
            Self::Completion => format!("cmpl-{request_id}"),
            Self::ChatCompletion => format!("chatcmpl-{request_id}"),
        }
    }

    pub(crate) fn stream_chunk_object(self) -> &'static str {
        match self {
            Self::Completion => "text_completion.chunk",
            Self::ChatCompletion => "chat.completion.chunk",
        }
    }

    pub(crate) fn build_non_stream_response(
        self,
        response: &GenerateResponse,
        request_id: u64,
        options: OpenAiResponseOptions,
        native_reasoning: Option<String>,
        tokenizer: Option<EngineTokenizer>,
    ) -> axum::response::Response {
        let id = self.response_id(request_id);
        match self {
            Self::Completion => Json(openai_completion_response(
                response,
                id,
                options,
                tokenizer.as_ref(),
            ))
            .into_response(),
            Self::ChatCompletion => Json(openai_chat_completion_response(
                response,
                id,
                options,
                native_reasoning,
                tokenizer.as_ref(),
            ))
            .into_response(),
        }
    }
}

/// Best-effort tokenizer for building non-stream OpenAI responses: logprob
/// blocks decode sampled token ids into token text through it. Routes
/// without a local tokenizer (delegated text-only backends) get `None`, and
/// their logprob blocks are omitted instead of emitting token-id strings.
pub(crate) fn response_decode_tokenizer(live: &LiveState) -> Option<EngineTokenizer> {
    let model_dir = live.session_config.mlx_model_artifacts_dir()?;
    EngineTokenizer::from_model_dir_cached(model_dir).ok()
}

pub(crate) fn openai_completion_response(
    response: &GenerateResponse,
    id: String,
    options: OpenAiResponseOptions,
    tokenizer: Option<&EngineTokenizer>,
) -> OpenAiCompletionResponse {
    let mut text = response.output_text.clone().unwrap_or_default();
    let stop_hit = crate::openai::stop::truncate_at_stop(&mut text, &options.client_stop_sequences);
    OpenAiCompletionResponse {
        id,
        object: "text_completion",
        created: unix_timestamp_secs(),
        model: response.model_id.clone(),
        system_fingerprint: None,
        choices: vec![OpenAiCompletionChoice {
            index: 0,
            text,
            // Sampled logprobs cover the full generation; a stop truncation
            // would misalign them with the returned text, so omit the block.
            logprobs: if stop_hit {
                None
            } else {
                openai_completion_logprobs(response, options, tokenizer)
            },
            finish_reason: if stop_hit {
                Some("stop")
            } else {
                openai_finish_reason(response.finish_reason)
            },
        }],
        usage: openai_usage(response),
    }
}

pub(crate) fn openai_chat_completion_response(
    response: &GenerateResponse,
    id: String,
    options: OpenAiResponseOptions,
    native_reasoning: Option<String>,
    tokenizer: Option<&EngineTokenizer>,
) -> OpenAiChatCompletionResponse {
    let mut raw_content = response.output_text.clone().unwrap_or_default();
    // Response building has no manifest access, so the framing hint is
    // unresolved and the model-id heuristic decides (ADR-025 Phase 2); the
    // native decode path already applied the contract-resolved sanitize.
    if !options.include_reasoning && crate::chat::deepseek_v4_framing_for(&response.model_id, None)
    {
        raw_content = crate::chat::sanitize_deepseek_non_thinking_output(&raw_content);
    }
    // The native MLX decode extracts Gemma 4 thinking channels at the token
    // level, so their framing never survives into `output_text`; when the
    // decode supplied reasoning, use it instead of re-scanning text markers.
    let (content, reasoning_content) = match native_reasoning {
        Some(reasoning) if options.include_reasoning => (raw_content, Some(reasoning)),
        _ => split_reasoning_content(&raw_content, options.include_reasoning),
    };
    // Qwen thinking prompts pre-fill `<think>`, so a generation cut off before
    // `</think>` is entirely reasoning (the streaming scanner already routes it
    // that way). Other families may legitimately answer without any marker.
    // Native MLX only: delegated servers (llama-server, mlx_lm.server) return
    // the answer with their own reasoning already split out.
    let (mut content, reasoning_content) = if options.include_reasoning
        && response.runtime.selected_backend == ax_engine_sdk::SelectedBackend::Mlx
        && reasoning_content.is_none()
        && !content.trim().is_empty()
        && !content.contains("<think>")
        && !content.contains("</think>")
        && (options.prompt_opens_think || crate::chat::is_qwen_thinking_model(&response.model_id))
    {
        (String::new(), Some(content.trim().to_string()))
    } else {
        (content, reasoning_content)
    };
    // A client stop that occurs before any tool-call opener ends the turn
    // there: the stream stops on it, and the call after it would never have
    // been generated. A stop inside a call (opener already started) still
    // loses to the call, as on the stream.
    let stop_precedes_tool_call = options.parse_tool_calls
        && crate::openai::stop::find_earliest_stop(&content, &options.client_stop_sequences)
            .is_some_and(|(index, _)| {
                let mut scanner =
                    crate::openai::tool_stream::ToolCallStreamScanner::with_incremental(
                        options.tool_contract.clone(),
                        false,
                    );
                let events = scanner.push(&content[..index]);
                !scanner.has_withheld_text()
                    && !events.iter().any(|event| {
                        !matches!(event, crate::openai::tool_stream::ToolScanEvent::Content(_))
                    })
            });
    let (tool_calls, preserve_tool_content) =
        if options.parse_tool_calls && !stop_precedes_tool_call {
            match extract_tool_calls(&mut content, options.tool_contract.as_deref()) {
                Some((calls, preserve)) => (Some(calls), preserve),
                None => (None, false),
            }
        } else {
            (None, false)
        };
    let has_tool_calls = tool_calls.as_ref().is_some_and(|calls| !calls.is_empty());
    if has_tool_calls && !preserve_tool_content {
        content.clear();
    }
    // Client stops match visible assistant content only (ADR-040 D2): tool
    // calls were already extracted above, so a stop string occurring inside
    // call arguments can never truncate a call.
    let stop_match = if has_tool_calls {
        None
    } else {
        crate::openai::stop::truncate_at_stop_matched(&mut content, &options.client_stop_sequences)
    };
    let stop_hit = stop_match.is_some();
    let finish_reason = if !tool_call_finish_allowed(response.finish_reason) {
        openai_finish_reason(response.finish_reason)
    } else if has_tool_calls {
        Some("tool_calls")
    } else if stop_hit {
        Some("stop")
    } else {
        openai_finish_reason(response.finish_reason)
    };
    OpenAiChatCompletionResponse {
        id,
        object: "chat.completion",
        created: unix_timestamp_secs(),
        model: response.model_id.clone(),
        system_fingerprint: None,
        choices: vec![OpenAiChatCompletionChoice {
            index: 0,
            message: OpenAiChatMessageResponse {
                role: "assistant",
                content,
                reasoning_content,
                tool_calls,
            },
            // Sampled logprobs cover the full generation; a stop truncation
            // would misalign them with the returned content, so omit them.
            logprobs: if stop_hit {
                None
            } else {
                openai_chat_logprobs(response, &options, tokenizer)
            },
            stop_reason: stop_match.filter(|_| finish_reason == Some("stop")),
            finish_reason,
        }],
        usage: chat_usage(response, &options, tokenizer),
    }
}

fn chat_usage(
    response: &GenerateResponse,
    options: &OpenAiResponseOptions,
    tokenizer: Option<&EngineTokenizer>,
) -> Option<OpenAiUsage> {
    let mut usage = openai_usage(response)?;
    if options.api_polish.0 && options.include_reasoning {
        if let Some(tokenizer) = tokenizer {
            if let Some(count) = reasoning_token_count(tokenizer, &response.output_tokens) {
                // A count larger than the completion would mean the reasoning
                // tokens were added on top of the completion. Drop it.
                if count <= usage.completion_tokens {
                    usage.completion_tokens_details = Some(OpenAiCompletionTokensDetails {
                        reasoning_tokens: count,
                    });
                }
            }
        }
    }
    Some(usage)
}

fn openai_completion_logprobs(
    response: &GenerateResponse,
    options: OpenAiResponseOptions,
    tokenizer: Option<&EngineTokenizer>,
) -> Option<OpenAiCompletionLogprobs> {
    if !options.include_logprobs || response.output_tokens.is_empty() {
        return None;
    }
    let token_logprobs = sampled_token_logprobs(response)?;
    // Legacy completions logprobs carry the decoded token text plus
    // cumulative byte offsets into the completion text. Without a tokenizer
    // handle the block is omitted rather than emitting opaque token-id
    // strings.
    let tokenizer = tokenizer?;
    let mut tokens = Vec::with_capacity(response.output_tokens.len());
    let mut text_offset = Vec::with_capacity(response.output_tokens.len());
    let mut logprobs = Vec::with_capacity(response.output_tokens.len());
    // Decode the prefix `tokens[..=i]` incrementally and take the delta, so
    // each token renders exactly as the tokenizer renders it in context: a
    // leading-space token decoded alone can render without its space, and
    // summing per-token decode lengths would then misalign the offsets with
    // the completion text. Offsets therefore index the running decoded output.
    let mut decoded_prefix = String::new();
    let token_count = response.output_tokens.len();
    for (i, logprob) in token_logprobs.into_iter().enumerate() {
        text_offset.push(u32::try_from(decoded_prefix.len()).unwrap_or(u32::MAX));
        // Skip special tokens exactly as the completion text decode does
        // (generation.rs): a special token counted in `tokens`/`text_offset`
        // but absent from `text` would misalign the byte offsets.
        match tokenizer.decode(&response.output_tokens[..=i], true) {
            Ok(prefix) => {
                // A byte-fallback token that ends inside a multi-byte character
                // decodes to a trailing U+FFFD the completion text never
                // contains. Hold it back until a later token completes the
                // character, so offsets stay on character boundaries and the
                // tokens join to the text; the last token keeps everything.
                let stable = if i + 1 == token_count {
                    prefix.as_str()
                } else {
                    prefix.trim_end_matches('\u{FFFD}')
                };
                // The delta is the token's in-context rendering; `strip_prefix`
                // degrades to an empty token if the decode is non-monotonic
                // instead of panicking on a slice.
                let token_text = stable.strip_prefix(decoded_prefix.as_str()).unwrap_or("");
                tokens.push(token_text.to_string());
                logprobs.push(logprob);
                decoded_prefix = stable.to_string();
            }
            Err(_) => {
                // A single decode failure no longer drops the whole block: emit
                // an empty token with a null logprob for this entry.
                tokens.push(String::new());
                logprobs.push(None);
            }
        }
    }
    Some(OpenAiCompletionLogprobs {
        tokens,
        text_offset,
        top_logprobs: vec![None; response.output_tokens.len()],
        token_logprobs: logprobs,
    })
}

fn openai_chat_logprobs(
    response: &GenerateResponse,
    options: &OpenAiResponseOptions,
    tokenizer: Option<&EngineTokenizer>,
) -> Option<OpenAiChatLogprobs> {
    if !options.include_logprobs || response.output_tokens.is_empty() {
        return None;
    }
    let token_logprobs = sampled_token_logprobs(response)?;
    // Each entry carries the decoded token text and its UTF-8 bytes; the
    // raw token id is never exposed to clients.
    let tokenizer = tokenizer?;
    let content = response
        .output_tokens
        .iter()
        .zip(token_logprobs)
        .map(|(token, logprob)| {
            let decoded = tokenizer.decode(std::slice::from_ref(token), false).ok()?;
            Some(OpenAiChatTokenLogprob {
                token: decoded.clone(),
                logprob: logprob.unwrap_or_default(),
                bytes: (!decoded.is_empty()).then(|| decoded.into_bytes()),
                top_logprobs: Vec::new(),
            })
        })
        .collect::<Option<Vec<_>>>()?;
    (!content.is_empty()).then_some(OpenAiChatLogprobs { content })
}

/// Sampled logprobs are all-or-nothing: a partially populated vector would
/// force misaligned (or fabricated) entries in the OpenAI logprob arrays, so
/// any gap omits the whole block.
fn sampled_token_logprobs(response: &GenerateResponse) -> Option<Vec<Option<f32>>> {
    if response.output_token_logprobs.len() != response.output_tokens.len() {
        return None;
    }
    (!response.output_token_logprobs.is_empty()
        && response.output_token_logprobs.iter().all(Option::is_some))
    .then(|| response.output_token_logprobs.clone())
}

pub(crate) fn split_reasoning_content(
    text: &str,
    include_reasoning: bool,
) -> (String, Option<String>) {
    if !include_reasoning {
        return (text.to_string(), None);
    }
    if let Some((content, reasoning)) = split_tagged_reasoning(text, "<think>", "</think>") {
        return (content, Some(reasoning));
    }
    // Thinking prompts pre-fill the opener, so the decoded output may carry
    // only the close tag: everything before it is the reasoning body.
    if let Some(close_at) = text.find("</think>")
        && !text[..close_at].contains("<think>")
    {
        let reasoning = text[..close_at].trim().to_string();
        let content = text[close_at + "</think>".len()..].trim().to_string();
        return (content, Some(reasoning));
    }
    if let Some((content, reasoning)) =
        split_tagged_reasoning(text, "<|channel>thought\n", "<channel|>")
    {
        return (content, Some(reasoning));
    }
    (text.to_string(), None)
}

fn split_tagged_reasoning(text: &str, start: &str, end: &str) -> Option<(String, String)> {
    let start_index = text.find(start)?;
    let reasoning_start = start_index + start.len();
    let relative_end = text[reasoning_start..].find(end)?;
    let end_index = reasoning_start + relative_end;
    let reasoning = text[reasoning_start..end_index].trim().to_string();
    let content = format!("{}{}", &text[..start_index], &text[end_index + end.len()..])
        .trim()
        .to_string();
    Some((content, reasoning))
}

// Only explicit `<tool_call>` markers are parsed. Treating any bare JSON
// object in the content as a tool call misfires when tools are offered but
// the model legitimately answers with JSON; bare-JSON parser families can be
// added per model family once their templates are rendered server-side.
fn extract_tool_calls(
    content: &mut String,
    tool_contract: Option<&OpenAiToolContract>,
) -> Option<(Vec<OpenAiToolCall>, bool)> {
    // DeepSeek DSML stanzas are self-delimiting and unambiguous; parse them
    // whole and preserve the assistant text outside the stanzas (ds4 keeps
    // pre/post stanza content alongside the calls). The gate is lenient like
    // the parser: stray whitespace / duplicated bars in the open marker
    // still engage DSML extraction.
    if super::dsml::contains_dsml_tool_calls(content) {
        let (functions, leftover) = super::dsml::parse_dsml_tool_calls(content)?;
        let calls = functions
            .into_iter()
            .enumerate()
            .map(|(index, mut function)| {
                if let Some(contract) = tool_contract {
                    function.name = contract.canonical_tool_name(&function.name);
                    function.arguments =
                        contract.canonical_arguments(&function.name, function.arguments);
                }
                OpenAiToolCall {
                    id: format!("call_{index}"),
                    tool_type: "function",
                    function,
                }
            })
            .collect();
        *content = leftover;
        return Some((calls, true));
    }

    let mut remaining = content.clone();
    let mut calls = Vec::new();
    while let Some((mut function, next_remaining)) = extract_tool_call_payload(&remaining) {
        if let Some(contract) = tool_contract {
            function.name = contract.canonical_tool_name(&function.name);
            function.arguments = contract.canonical_arguments(&function.name, function.arguments);
        }
        calls.push(OpenAiToolCall {
            id: format!("call_{}", calls.len()),
            tool_type: "function",
            function,
        });
        remaining = next_remaining;
    }
    if calls.is_empty() {
        return None;
    }
    *content = remaining.trim().to_string();
    Some((calls, false))
}

fn extract_tool_call_payload(content: &str) -> Option<(OpenAiFunctionCall, String)> {
    #[derive(Clone, Copy)]
    enum ToolCallSyntax {
        Xml,
        Gemma4,
        BareGemma4,
    }

    let mut candidates = Vec::new();
    collect_tool_call_markers(content, "<tool_call>", ToolCallSyntax::Xml, &mut candidates);
    collect_tool_call_markers(
        content,
        "<|tool_call>call:",
        ToolCallSyntax::Gemma4,
        &mut candidates,
    );
    if let Some(index) = find_bare_gemma4_call(content) {
        candidates.push((index, ToolCallSyntax::BareGemma4));
    }
    candidates.sort_by_key(|(index, _)| *index);

    candidates
        .into_iter()
        .find_map(|(index, syntax)| match syntax {
            ToolCallSyntax::Xml => extract_xml_tool_call_payload_at(content, index),
            ToolCallSyntax::Gemma4 => extract_gemma4_tool_call_payload_at(content, index),
            ToolCallSyntax::BareGemma4 => extract_bare_gemma4_tool_call_payload_at(content, index),
        })
}

fn collect_tool_call_markers<T: Copy>(
    content: &str,
    marker: &str,
    syntax: T,
    candidates: &mut Vec<(usize, T)>,
) {
    let mut offset = 0usize;
    while let Some(relative) = content[offset..].find(marker) {
        let index = offset + relative;
        candidates.push((index, syntax));
        offset = index + marker.len();
    }
}

pub(crate) fn extract_xml_tool_call_payload_at(
    content: &str,
    start: usize,
) -> Option<(OpenAiFunctionCall, String)> {
    extract_xml_tool_call_payload(content, start, true)
}

/// Streaming input must have a real closing marker outside the parsed body.
/// The permissive EOF fallback belongs only to completed output.
pub(crate) fn extract_closed_xml_tool_call_payload_at(
    content: &str,
    start: usize,
) -> Option<(OpenAiFunctionCall, String)> {
    extract_xml_tool_call_payload(content, start, false)
}

fn extract_xml_tool_call_payload(
    content: &str,
    start: usize,
    allow_unterminated: bool,
) -> Option<(OpenAiFunctionCall, String)> {
    if !content[start..].starts_with("<tool_call>") {
        return None;
    }
    let body_start = start + "<tool_call>".len();
    // An argument string may legitimately contain the closing marker, so
    // try each successive closer and keep the first body that parses. A
    // Qwen `<function=` body that has not reached its `</function>` parses
    // leniently (models do omit it), but the closer it stopped at may sit
    // inside an argument: it is kept only as a fallback when no later closer,
    // and no completed body at EOF, gives a closed body.
    let mut lenient: Option<(OpenAiFunctionCall, usize)> = None;
    let mut search = body_start;
    while let Some(relative) = content[search..].find("</tool_call>") {
        let end = search + relative;
        let body = content[body_start..end].trim();
        if let Some(function) = parse_tool_call_body(body) {
            if !qwen_function_body_is_unclosed(body) {
                return Some(tool_call_with_remaining(content, start, end, function));
            }
            if lenient.is_none() {
                lenient = Some((function, end));
            }
        }
        search = end + "</tool_call>".len();
    }
    if !allow_unterminated {
        // Streaming: more text may still close the function; wait for it.
        return None;
    }
    // Unterminated call: the body runs to the end of the content.
    let tail = content[body_start..].trim();
    let unterminated = parse_tool_call_body(tail);
    if let Some(function) = unterminated.as_ref()
        && !qwen_function_body_is_unclosed(tail)
    {
        return Some((function.clone(), content[..start].to_string()));
    }
    if let Some((function, end)) = lenient {
        return Some(tool_call_with_remaining(content, start, end, function));
    }
    unterminated.map(|function| (function, content[..start].to_string()))
}

fn tool_call_with_remaining(
    content: &str,
    start: usize,
    end: usize,
    function: OpenAiFunctionCall,
) -> (OpenAiFunctionCall, String) {
    let suffix_start = end + "</tool_call>".len();
    let remaining = format!("{}{}", &content[..start], &content[suffix_start..]);
    (function, remaining)
}

/// A Qwen `<function=NAME>` body that has not reached its `</function>`.
fn qwen_function_body_is_unclosed(body: &str) -> bool {
    body.starts_with("<function=") && !body.contains("</function>")
}

/// Whether the text after an unterminated `<tool_call>` opener is the start
/// of a call payload (the JSON, Qwen `<function=` or GLM `<arg_key>` bodies
/// `parse_tool_call_body` accepts) rather than prose that quotes the marker.
pub(crate) fn is_tool_call_payload_start(body: &str) -> bool {
    let body = body.trim_start();
    body.is_empty()
        || body.starts_with('{')
        || body.starts_with("<function=")
        || body.contains("<arg_key>")
}

/// A natural stop inside a `<tool_call>` that never closed and does not
/// parse: the agent asked for a call the model never finished. Reported as
/// an error so clients retry instead of reading the markup as a final
/// answer with `finish_reason: "stop"`. A length cut keeps its `length`
/// finish and partial text.
pub(crate) fn incomplete_tool_call_response() -> (StatusCode, Json<ErrorResponse>) {
    error_response(
        StatusCode::BAD_GATEWAY,
        "incomplete_tool_call",
        "model output ended inside an unterminated tool call".to_string(),
    )
}

pub(crate) fn incomplete_tool_call_error() -> ErrorResponse {
    incomplete_tool_call_response().1.0
}

/// Non-streaming twin of `ToolCallStreamScanner::ended_in_incomplete_call`,
/// evaluated on the content the chat response would expose.
pub(crate) fn output_ends_in_incomplete_tool_call(
    response: &GenerateResponse,
    options: &OpenAiResponseOptions,
) -> bool {
    if !options.parse_tool_calls
        || response.runtime.selected_backend != ax_engine_sdk::SelectedBackend::Mlx
        || !tool_call_finish_allowed(response.finish_reason)
    {
        return false;
    }
    let (content, reasoning) = split_reasoning_content(
        response.output_text.as_deref().unwrap_or(""),
        options.include_reasoning,
    );
    // Marker-less output after a prompt-opened `<think>` is reasoning (see
    // `openai_chat_completion_response`), so a call written there is not one.
    if options.include_reasoning
        && reasoning.is_none()
        && !content.trim().is_empty()
        && !content.contains("<think>")
        && !content.contains("</think>")
        && (options.prompt_opens_think || crate::chat::is_qwen_thinking_model(&response.model_id))
    {
        return false;
    }
    let Some(opener) = content.rfind("<tool_call>") else {
        return false;
    };
    let body = &content[opener + "<tool_call>".len()..];
    if body.contains("</tool_call>") || !is_tool_call_payload_start(body) {
        return false;
    }
    if crate::openai::stop::find_earliest_stop(&content, &options.client_stop_sequences)
        .is_some_and(|(index, _)| index < opener)
    {
        return false;
    }
    let mut probe = content;
    extract_tool_calls(&mut probe, options.tool_contract.as_deref()).is_none()
}

pub(crate) fn extract_gemma4_tool_call_payload_at(
    content: &str,
    start: usize,
) -> Option<(OpenAiFunctionCall, String)> {
    if !content[start..].starts_with("<|tool_call>call:") {
        return None;
    }
    let name_start = start + "<|tool_call>call:".len();
    let name_end = name_start + content[name_start..].find('{')?;
    let name = content[name_start..name_end].trim().to_string();
    if !tool_names::is_valid(&name) {
        return None;
    }
    let body_start = name_end + 1;
    let body_end = find_matching_gemma4_object_end(content, body_start)?;
    let marker_start = body_end + 1;
    let marker = "<tool_call|>";
    if !content[marker_start..].starts_with(marker) {
        return None;
    }
    let arguments = parse_gemma4_arguments(&content[body_start..body_end])?;
    let remaining = format!(
        "{}{}",
        &content[..start],
        &content[marker_start + marker.len()..]
    );
    Some((OpenAiFunctionCall { name, arguments }, remaining))
}

pub(crate) fn find_bare_gemma4_call(content: &str) -> Option<usize> {
    let start = content.find("call:")?;
    if content[..start].trim().is_empty() {
        Some(start)
    } else {
        None
    }
}

pub(crate) fn extract_bare_gemma4_tool_call_payload_at(
    content: &str,
    start: usize,
) -> Option<(OpenAiFunctionCall, String)> {
    if find_bare_gemma4_call(content)? != start {
        return None;
    }
    let name_start = start + "call:".len();
    let name_end = name_start + content[name_start..].find('{')?;
    let name = content[name_start..name_end].trim().to_string();
    if !tool_names::is_valid(&name) {
        return None;
    }
    let body_start = name_end + 1;
    let body_end = find_matching_gemma4_object_end(content, body_start)?;
    let arguments = parse_gemma4_arguments(&content[body_start..body_end])?;
    let remaining = format!("{}{}", &content[..start], &content[body_end + 1..]);
    Some((OpenAiFunctionCall { name, arguments }, remaining))
}

/// One-shot form of [`scan_gemma4_object_body`]: `None` when the object never
/// completes within `content` (including an unterminated `<|"|>` escape).
fn find_matching_gemma4_object_end(content: &str, body_start: usize) -> Option<usize> {
    match scan_gemma4_object_body(content, body_start, 1) {
        Gemma4ObjectScan::Complete(end) => Some(end),
        Gemma4ObjectScan::Incomplete { .. } => None,
    }
}

/// Resumable result of brace-matching a bare Gemma4 object body.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Gemma4ObjectScan {
    /// The matching close brace was found at `end` (byte index of the `}`).
    Complete(usize),
    /// The object is not complete yet; resume scanning at `from` with `depth`.
    Incomplete { from: usize, depth: usize },
}

/// Incrementally brace-match a bare Gemma4 object body, resuming at byte
/// offset `from` of `content` with the given brace `depth`. This scanner owns
/// the brace and `<|"|>` escape rules; the one-shot
/// `find_matching_gemma4_object_end` is a thin wrapper over it.
pub(crate) fn scan_gemma4_object_body(
    content: &str,
    mut from: usize,
    mut depth: usize,
) -> Gemma4ObjectScan {
    while from < content.len() {
        if content[from..].starts_with("<|\"|>") {
            let open_at = from;
            from += "<|\"|>".len();
            let Some(relative_end) = content[from..].find("<|\"|>") else {
                return Gemma4ObjectScan::Incomplete {
                    from: open_at,
                    depth,
                };
            };
            from += relative_end + "<|\"|>".len();
            continue;
        }
        let Some(ch) = content[from..].chars().next() else {
            break;
        };
        match ch {
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Gemma4ObjectScan::Complete(from);
                }
            }
            _ => {}
        }
        from += ch.len_utf8();
    }
    Gemma4ObjectScan::Incomplete { from, depth }
}

fn parse_tool_call_body(body: &str) -> Option<OpenAiFunctionCall> {
    if let Ok(value) = serde_json::from_str::<Value>(body) {
        return parse_tool_call_function(&value);
    }
    // Qwen emits `<function=NAME>...</function>` inside the `<tool_call>` markers.
    if body.contains("<function=") {
        return parse_qwen_function_tool_call(body);
    }
    // GLM 4.x emits `NAME<arg_key>k</arg_key><arg_value>v</arg_value>...` inside
    // the shared `<tool_call>` delimiters (see its `chat_template.jinja`), which
    // is neither JSON nor the Qwen `<function=>` form. A GLM call with no
    // arguments is just the bare `NAME` (no `<arg_key>` blocks), so route any
    // remaining non-JSON, non-Qwen body here rather than gating on `<arg_key>`;
    // `parse_glm_tool_call_body` handles both the no-arg and with-args shapes.
    parse_glm_tool_call_body(body)
}

/// Parse a GLM tool-call body of the form
/// `NAME<arg_key>k1</arg_key><arg_value>v1</arg_value><arg_key>k2</arg_key>...`.
/// Each argument value is JSON-decoded when it parses as JSON (numbers, bools,
/// objects, arrays); otherwise it is kept as a raw string, matching GLM's
/// `tojson if not string else raw` encoding.
fn parse_glm_tool_call_body(body: &str) -> Option<OpenAiFunctionCall> {
    let name_end = body.find("<arg_key>").unwrap_or(body.len());
    let name = body[..name_end].trim().to_string();
    if !tool_names::is_valid(&name) {
        return None;
    }
    let mut arguments = serde_json::Map::new();
    let mut rest = &body[name_end..];
    while let Some(key_open) = rest.find("<arg_key>") {
        let key_start = key_open + "<arg_key>".len();
        let key_len = rest[key_start..].find("</arg_key>")?;
        let key = rest[key_start..key_start + key_len].trim().to_string();
        let after_key = key_start + key_len + "</arg_key>".len();
        let value_rel = rest[after_key..].find("<arg_value>")?;
        let value_start = after_key + value_rel + "<arg_value>".len();
        let value_len = rest[value_start..].find("</arg_value>")?;
        let raw = rest[value_start..value_start + value_len].trim();
        let value =
            serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.to_string()));
        if !key.is_empty() {
            arguments.insert(key, value);
        }
        rest = &rest[value_start + value_len + "</arg_value>".len()..];
    }
    let arguments = serde_json::to_string(&Value::Object(arguments)).ok()?;
    Some(OpenAiFunctionCall { name, arguments })
}

fn parse_tool_call_function(value: &Value) -> Option<OpenAiFunctionCall> {
    let object = value.as_object()?;
    if let Some(function) = object.get("function").and_then(Value::as_object) {
        let name = function.get("name")?.as_str()?.to_string();
        if !tool_names::is_valid(&name) {
            return None;
        }
        let arguments = serialize_tool_arguments(function.get("arguments"));
        return Some(OpenAiFunctionCall { name, arguments });
    }
    let name = object.get("name")?.as_str()?.to_string();
    if !tool_names::is_valid(&name) {
        return None;
    }
    let arguments = serialize_tool_arguments(object.get("arguments"));
    Some(OpenAiFunctionCall { name, arguments })
}

fn parse_qwen_function_tool_call(body: &str) -> Option<OpenAiFunctionCall> {
    let function_marker = "<function=";
    let function_start = body.find(function_marker)?;
    // An opener or closer before the function opener means this body spans
    // another call's tags: the scan tries the later opener on its own, and a
    // closed earlier call must not be bridged into this one.
    if body[..function_start].contains("<tool_call>")
        || body[..function_start].contains("</tool_call>")
    {
        return None;
    }
    let name_start = function_start + function_marker.len();
    let name_end = name_start + body[name_start..].find('>')?;
    let name = unescape_xml_text(body[name_start..name_end].trim());
    if !tool_names::is_valid(&name) {
        return None;
    }

    let body_start = name_end + 1;
    let body_end = body[body_start..]
        .find("</function>")
        .map(|offset| body_start + offset)
        .unwrap_or(body.len());
    let inner = body[body_start..body_end].trim();
    let parameters = parse_qwen_tool_parameters(inner);
    let arguments = if parameters.is_empty() && !inner.is_empty() {
        serde_json::from_str::<Value>(inner)
            .ok()
            .map(|value| serialize_tool_arguments(Some(&value)))?
    } else {
        serde_json::to_string(&Value::Object(parameters)).ok()?
    };
    Some(OpenAiFunctionCall { name, arguments })
}

fn parse_gemma4_arguments(body: &str) -> Option<String> {
    let mut parser = Gemma4DslParser::new(body);
    let value = parser.parse_object_body()?;
    serde_json::to_string(&value).ok()
}

/// Nesting cap for model-written Gemma 4 arguments: the parser recurses per
/// `{` / `[`, so unbounded model output could otherwise overflow the worker
/// stack. Matches the streaming JSON and schema depth caps.
const GEMMA4_ARGUMENT_MAX_DEPTH: usize = 64;

struct Gemma4DslParser<'a> {
    input: &'a str,
    index: usize,
    depth: usize,
}

impl<'a> Gemma4DslParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            index: 0,
            depth: 0,
        }
    }

    /// Parse one nested `{...}` or `[...]` body under the depth cap.
    fn parse_nested(&mut self, parse: fn(&mut Self) -> Option<Value>) -> Option<Value> {
        if self.depth >= GEMMA4_ARGUMENT_MAX_DEPTH {
            return None;
        }
        self.depth += 1;
        let value = parse(self);
        self.depth -= 1;
        value
    }

    fn parse_object_body(&mut self) -> Option<Value> {
        let mut object = serde_json::Map::new();
        loop {
            self.skip_ws();
            if self.index >= self.input.len() {
                break;
            }
            let key = self.parse_key()?;
            self.skip_ws();
            self.consume_char(':')?;
            let value = self.parse_value()?;
            object.insert(key, value);
            self.skip_ws();
            if self.peek_char() == Some(',') {
                self.index += 1;
            }
        }
        Some(Value::Object(object))
    }

    fn parse_value(&mut self) -> Option<Value> {
        self.skip_ws();
        if self.input[self.index..].starts_with("<|\"|>") {
            return self.parse_quoted_string().map(Value::String);
        }
        match self.peek_char()? {
            '{' => {
                self.index += 1;
                let value = self.parse_nested(Self::parse_braced_object)?;
                self.consume_char('}')?;
                Some(value)
            }
            '[' => {
                self.index += 1;
                self.parse_nested(Self::parse_array_items)
            }
            _ => self.parse_atom(),
        }
    }

    /// Items after an opening `[`, through the closing `]`.
    fn parse_array_items(&mut self) -> Option<Value> {
        let mut values = Vec::new();
        loop {
            self.skip_ws();
            if self.peek_char() == Some(']') {
                self.index += 1;
                break;
            }
            values.push(self.parse_value()?);
            self.skip_ws();
            match self.peek_char()? {
                ',' => self.index += 1,
                ']' => {
                    self.index += 1;
                    break;
                }
                _ => return None,
            }
        }
        Some(Value::Array(values))
    }

    fn parse_braced_object(&mut self) -> Option<Value> {
        let mut object = serde_json::Map::new();
        loop {
            self.skip_ws();
            if self.peek_char() == Some('}') {
                break;
            }
            let key = self.parse_key()?;
            self.skip_ws();
            self.consume_char(':')?;
            let value = self.parse_value()?;
            object.insert(key, value);
            self.skip_ws();
            match self.peek_char()? {
                ',' => self.index += 1,
                '}' => break,
                _ => return None,
            }
        }
        Some(Value::Object(object))
    }

    fn parse_key(&mut self) -> Option<String> {
        self.skip_ws();
        if self.input[self.index..].starts_with("<|\"|>") {
            return self.parse_quoted_string();
        }
        let start = self.index;
        while let Some(ch) = self.peek_char() {
            if matches!(ch, ':' | ',' | '}' | ']') || ch.is_whitespace() {
                break;
            }
            self.index += ch.len_utf8();
        }
        (self.index > start).then(|| self.input[start..self.index].to_string())
    }

    fn parse_quoted_string(&mut self) -> Option<String> {
        let marker = "<|\"|>";
        if !self.input[self.index..].starts_with(marker) {
            return None;
        }
        self.index += marker.len();
        let relative_end = self.input[self.index..].find(marker)?;
        let value = self.input[self.index..self.index + relative_end].to_string();
        self.index += relative_end + marker.len();
        Some(value)
    }

    fn parse_atom(&mut self) -> Option<Value> {
        let start = self.index;
        while let Some(ch) = self.peek_char() {
            if matches!(ch, ',' | '}' | ']') {
                break;
            }
            self.index += ch.len_utf8();
        }
        let atom = self.input[start..self.index].trim();
        if atom.is_empty() {
            return None;
        }
        match atom {
            "true" => Some(Value::Bool(true)),
            "false" => Some(Value::Bool(false)),
            "null" => Some(Value::Null),
            value => serde_json::from_str::<Value>(value)
                .ok()
                .or_else(|| Some(Value::String(value.to_string()))),
        }
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.peek_char() {
            if !ch.is_whitespace() {
                break;
            }
            self.index += ch.len_utf8();
        }
    }

    fn consume_char(&mut self, expected: char) -> Option<()> {
        self.skip_ws();
        if self.peek_char()? != expected {
            return None;
        }
        self.index += expected.len_utf8();
        Some(())
    }

    fn peek_char(&self) -> Option<char> {
        self.input[self.index..].chars().next()
    }
}

fn unescape_xml_text(value: &str) -> String {
    value
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn parse_qwen_tool_parameters(body: &str) -> serde_json::Map<String, Value> {
    let mut parameters = serde_json::Map::new();
    let parameter_marker = "<parameter=";
    let mut offset = 0;
    while let Some(relative_start) = body[offset..].find(parameter_marker) {
        let name_start = offset + relative_start + parameter_marker.len();
        let Some(relative_name_end) = body[name_start..].find('>') else {
            break;
        };
        let name_end = name_start + relative_name_end;
        let name = unescape_xml_text(body[name_start..name_end].trim());
        if name.is_empty() {
            offset = name_end + 1;
            continue;
        }

        let value_start = name_end + 1;
        let value_end = qwen_parameter_value_end(body, value_start);
        let raw_value = unescape_xml_text(body[value_start..value_end].trim());
        let value =
            serde_json::from_str(&raw_value).unwrap_or_else(|_| Value::String(raw_value.clone()));
        parameters.insert(name, value);
        offset = value_end;
    }
    parameters
}

/// End index (exclusive) of a `<parameter=>` value, matching the reference
/// `qwen3_coder_xml` parser's alternation: an explicit `</parameter>` close is
/// preferred, but a missing close is treated as an implicit terminator at the
/// next `<parameter=`, `</function>`, or end of body. Qwen3-Coder models
/// frequently truncate or omit the closing tag, and the earlier `break`-on-
/// missing dropped the entire parameter (and, because the residual XML body is
/// not bare JSON, the whole tool call) — surfacing it as plain text that the
/// guard then blocks as `unexecutable_tool_text`.
fn qwen_parameter_value_end(body: &str, value_start: usize) -> usize {
    let next_param = body[value_start..]
        .find("<parameter=")
        .map(|relative| value_start + relative);
    let function_end = body[value_start..]
        .find("</function>")
        .map(|relative| value_start + relative);
    let next_implicit = match (next_param, function_end) {
        (Some(param), Some(func)) => param.min(func),
        (Some(only), None) | (None, Some(only)) => only,
        (None, None) => body.len(),
    };
    // Prefer the explicit `</parameter>` close only when it belongs to *this*
    // parameter, i.e. it precedes the next parameter / function close. An
    // explicit close that lands past the next delimiter belongs to a later
    // parameter, so this one was truncated and must end at the implicit
    // delimiter instead of greedily absorbing the following parameter.
    if let Some(relative) = body[value_start..].find("</parameter>") {
        let explicit = value_start + relative;
        if explicit <= next_implicit {
            return explicit;
        }
    }
    next_implicit
}

fn serialize_tool_arguments(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(value)) => value.clone(),
        Some(value) => serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string()),
        None => "{}".to_string(),
    }
}

pub(crate) fn openai_usage(response: &GenerateResponse) -> Option<OpenAiUsage> {
    let (prompt_tokens, completion_tokens) = response.known_usage()?;
    // Prefix-cache reuse recorded by the engine for this request (the number
    // of prompt tokens whose KV state was served from cache). Reported in the
    // OpenAI prompt-caching shape; omitted when zero/unknown, matching how
    // other local engines expose it.
    let cached_tokens = served_prefix_reused_tokens(&response.route).unwrap_or(0);
    Some(OpenAiUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
        prompt_tokens_details: (cached_tokens > 0)
            .then_some(OpenAiPromptTokensDetails { cached_tokens }),
        ax_engine: inference_performance(response, prompt_tokens),
        completion_tokens_details: None,
    })
}

fn inference_performance(
    response: &GenerateResponse,
    prompt_tokens: u32,
) -> Option<OpenAiInferencePerformance> {
    let timing = &response.performance;
    // Only version 2 has native evaluation denominators. Block diffusion has
    // no separate autoregressive prefill/decode phases, so do not relabel it.
    if timing.metrics_version != 2 || response.route.decision("ax_mlx_generation_kind") == Some(1) {
        return None;
    }
    let prefill_time_us = timing.prompt_eval_time_us.filter(|time| *time > 0);
    let decode_time_us = timing.model_eval_time_us.filter(|time| *time > 0);
    if prefill_time_us.is_none() && decode_time_us.is_none() {
        return None;
    }
    Some(OpenAiInferencePerformance {
        metrics_version: 1,
        prefill_tokens: response
            .route
            .decision("ax_mlx_prefix_cache_reused_tokens")
            .and_then(|cached| prompt_tokens.checked_sub(cached)),
        prefill_time_us,
        decode_tokens: timing.model_eval_token_count,
        decode_time_us,
    })
}

/// Count output tokens that fall inside a separated reasoning body.
///
/// Returns `None` when the token ids cannot be aligned to a monotonic
/// decode (the count would be a guess). Returns `Some(0)` when alignment
/// succeeds and no reasoning body is present. Gemma 4 channel bodies are
/// counted from the token slices themselves; a channel body served as the
/// answer fallback is not reasoning. The count is a subset of the
/// completion tokens.
pub(crate) fn reasoning_token_count(
    tokenizer: &EngineTokenizer,
    output_tokens: &[u32],
) -> Option<u32> {
    if output_tokens.is_empty() {
        return None;
    }
    if let Some(ids) = crate::chat::Gemma4ChannelIds::from_tokenizer(tokenizer) {
        return Some(count_gemma4_reasoning_tokens(output_tokens, ids));
    }
    count_tagged_reasoning_tokens(tokenizer, output_tokens)
}

fn count_gemma4_reasoning_tokens(tokens: &[u32], ids: crate::chat::Gemma4ChannelIds) -> u32 {
    let (kept, bodies) = crate::chat::split_gemma4_channels(tokens, ids);
    let reasoning = if kept.is_empty() && !bodies.is_empty() {
        &bodies[..bodies.len() - 1]
    } else {
        bodies.as_slice()
    };
    reasoning
        .iter()
        .map(|body| body.len() as u32)
        .fold(0u32, u32::saturating_add)
}

/// One incremental decode step. `Some(None)` holds an unfinished codepoint.
/// `None` means the decode is not a monotonic extension of the prefix.
fn incremental_decode_step(
    tokenizer: &EngineTokenizer,
    token: u32,
    ids: &mut Vec<u32>,
    prefix: &mut String,
    prefix_index: &mut usize,
) -> Option<Option<String>> {
    if prefix.is_empty() && !ids.is_empty() {
        let new_prefix = tokenizer.decode(ids, false).ok()?;
        if !new_prefix.ends_with('\u{FFFD}') {
            *prefix = new_prefix;
            *prefix_index = ids.len();
        }
    }
    ids.push(token);
    let string = tokenizer.decode(ids, false).ok()?;
    if string.len() > prefix.len() && !string.ends_with('\u{FFFD}') {
        if !string.starts_with(prefix.as_str()) {
            return None;
        }
        let new_text = string[prefix.len()..].to_string();
        let kept = ids.len().saturating_sub(*prefix_index);
        ids.drain(..*prefix_index);
        *prefix = tokenizer.decode(ids, false).ok()?;
        *prefix_index = kept;
        return Some(Some(new_text));
    }
    Some(None)
}

fn count_tagged_reasoning_tokens(
    tokenizer: &EngineTokenizer,
    output_tokens: &[u32],
) -> Option<u32> {
    // Decode each token against a bounded window (the same state a streaming
    // decoder keeps) and record byte spans once. A full-prefix decode per
    // token is quadratic.
    let mut ids = Vec::new();
    let mut prefix = String::new();
    let mut prefix_index = 0usize;
    let mut text = String::new();
    let mut spans = Vec::with_capacity(output_tokens.len());
    for &token in output_tokens {
        let start = text.len();
        if let Some(delta) =
            incremental_decode_step(tokenizer, token, &mut ids, &mut prefix, &mut prefix_index)?
        {
            text.push_str(&delta);
        }
        spans.push((start, text.len()));
    }
    let full = tokenizer.decode(output_tokens, false).ok()?;
    if text != full {
        if full.starts_with(&text) {
            if let Some(last) = spans.last_mut() {
                last.1 = full.len();
            }
            text = full;
        } else {
            return None;
        }
    }
    let Some(ranges) = reasoning_body_byte_ranges(&text) else {
        return Some(0);
    };
    let mut count = 0u32;
    for (start, end) in spans {
        if token_span_is_reasoning(&text, start, end, &ranges) {
            count = count.saturating_add(1);
        }
    }
    Some(count)
}

/// A token counts when its decoded span lies inside a reasoning body, or
/// when the overlap contains a non-whitespace byte. A tag token whose only
/// overlap is a decoder-inserted leading space does not count.
fn token_span_is_reasoning(
    text: &str,
    start: usize,
    end: usize,
    ranges: &[(usize, usize)],
) -> bool {
    if start >= end || end > text.len() {
        return false;
    }
    ranges.iter().any(|(range_start, range_end)| {
        let overlap_start = start.max(*range_start);
        let overlap_end = end.min(*range_end);
        if overlap_start >= overlap_end {
            return false;
        }
        let fully_inside = start >= *range_start && end <= *range_end;
        fully_inside
            || text[overlap_start..overlap_end]
                .chars()
                .any(|ch| !ch.is_whitespace())
    })
}

/// Byte ranges of reasoning bodies only (the tags themselves are not
/// reasoning tokens). `None` when the text has no reasoning framing.
fn reasoning_body_byte_ranges(text: &str) -> Option<Vec<(usize, usize)>> {
    let mut ranges = Vec::new();
    let mut saw = false;
    let mut cursor = 0usize;
    if let Some(close) = text.find("</think>")
        && !text[..close].contains("<think>")
    {
        saw = true;
        if close > 0 {
            ranges.push((0, close));
        }
        cursor = close + "</think>".len();
    }
    while let Some(relative) = text[cursor..].find("<think>") {
        saw = true;
        let body_start = cursor + relative + "<think>".len();
        if let Some(end_rel) = text[body_start..].find("</think>") {
            let body_end = body_start + end_rel;
            if body_end > body_start {
                ranges.push((body_start, body_end));
            }
            cursor = body_end + "</think>".len();
        } else {
            if body_start < text.len() {
                ranges.push((body_start, text.len()));
            }
            break;
        }
    }
    const CHANNEL_OPEN: &str = "<|channel>thought\n";
    const CHANNEL_CLOSE: &str = "<channel|>";
    let mut scan = 0usize;
    while let Some(relative) = text[scan..].find(CHANNEL_OPEN) {
        saw = true;
        let body_start = scan + relative + CHANNEL_OPEN.len();
        if let Some(end_rel) = text[body_start..].find(CHANNEL_CLOSE) {
            let body_end = body_start + end_rel;
            if body_end > body_start {
                ranges.push((body_start, body_end));
            }
            scan = body_end + CHANNEL_CLOSE.len();
        } else {
            if body_start < text.len() {
                ranges.push((body_start, text.len()));
            }
            break;
        }
    }
    saw.then_some(ranges)
}

/// Returns the prompt tokens physically restored by the backend. MLX emits an
/// explicit zero on a miss, which must override scheduler-level prefix affinity.
/// Older and non-MLX routes retain the scheduler decision as a compatibility
/// fallback when no physical-backend measurement exists.
pub(crate) fn served_prefix_reused_tokens(route: &GenerateRouteReport) -> Option<u32> {
    if let Some(actual) = route.decision("ax_mlx_prefix_cache_reused_tokens") {
        return Some(actual);
    }
    // An MLX route without the physical reuse field is an older or partial
    // report. Do not relabel scheduler affinity as a physical cache hit.
    if route
        .crossover_decisions
        .keys()
        .any(|key| key.starts_with("ax_mlx_"))
    {
        return Some(0);
    }
    route.decision("prefix_reused_tokens")
}

/// Parsed calls cannot turn an interrupted generation into a successful call.
pub(crate) fn tool_call_finish_allowed(reason: Option<GenerateFinishReason>) -> bool {
    matches!(reason, None | Some(GenerateFinishReason::Stop))
}

pub(crate) fn openai_finish_reason(
    finish_reason: Option<GenerateFinishReason>,
) -> Option<&'static str> {
    match finish_reason {
        Some(GenerateFinishReason::Stop) => Some("stop"),
        Some(GenerateFinishReason::Cancelled) => Some("cancel"),
        Some(GenerateFinishReason::MaxOutputTokens) => Some("length"),
        Some(GenerateFinishReason::ContentFilter) => Some("content_filter"),
        Some(GenerateFinishReason::Error) | None => None,
    }
}

pub(crate) fn finish_reason_from_llama_cpp_chat(
    value: Option<&str>,
) -> Option<GenerateFinishReason> {
    match value {
        Some("stop") => Some(GenerateFinishReason::Stop),
        Some("length") => Some(GenerateFinishReason::MaxOutputTokens),
        Some("content_filter") => Some(GenerateFinishReason::ContentFilter),
        Some(_) | None => None,
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod xml_tool_call_tests {
    use super::extract_xml_tool_call_payload_at;

    #[test]
    fn xml_tool_call_survives_a_closing_marker_inside_an_argument_string() {
        let content = "<tool_call>{\"name\":\"echo\",\"arguments\":{\"text\":\"a </tool_call> b\"}}</tool_call> tail";
        let (function, remaining) =
            extract_xml_tool_call_payload_at(content, 0).expect("call must be extracted");
        assert_eq!(function.name, "echo");
        assert!(
            function.arguments.contains("a </tool_call> b"),
            "{}",
            function.arguments
        );
        assert_eq!(remaining, " tail");
    }

    const QWEN_CALL_WITH_INNER_CLOSER: &str = "<tool_call>\n<function=echo>\n<parameter=text>\na </tool_call> b\n</parameter>\n</function>\n</tool_call> tail";

    #[test]
    fn qwen_xml_tool_call_survives_a_closing_marker_inside_a_parameter() {
        let (function, remaining) =
            extract_xml_tool_call_payload_at(QWEN_CALL_WITH_INNER_CLOSER, 0)
                .expect("call must be extracted");
        assert_eq!(function.name, "echo");
        assert_eq!(function.arguments, r#"{"text":"a </tool_call> b"}"#);
        assert_eq!(remaining, " tail");
    }

    #[test]
    fn qwen_xml_tool_call_without_function_close_still_parses() {
        let content =
            "<tool_call>\n<function=echo>\n<parameter=text>\nhi\n</parameter>\n</tool_call> tail";
        let (function, remaining) =
            extract_xml_tool_call_payload_at(content, 0).expect("lenient call must be extracted");
        assert_eq!(function.arguments, r#"{"text":"hi"}"#);
        assert_eq!(remaining, " tail");
    }

    #[test]
    fn qwen_xml_tool_call_does_not_bridge_an_earlier_closed_call() {
        // The invalid first call ends at its own closer; its opener must not
        // swallow the prose and the later function into one call.
        let content =
            "Example <tool_call>{bad</tool_call> STOP <function=lookup></function></tool_call>";
        assert!(extract_xml_tool_call_payload_at(content, 8).is_none());
        // A stray opener before a real call is left as text; the inner
        // opener parses on its own (the scan tries every opener).
        let nested = "<tool_call><tool_call><function=lookup></function></tool_call>";
        assert!(extract_xml_tool_call_payload_at(nested, 0).is_none());
        let (function, remaining) = extract_xml_tool_call_payload_at(nested, "<tool_call>".len())
            .expect("inner call must be extracted");
        assert_eq!(function.name, "lookup");
        assert_eq!(remaining, "<tool_call>");
    }
}
