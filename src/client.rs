use std::collections::BTreeMap;
use std::fmt;
use std::sync::LazyLock;

use futures_util::stream::{BoxStream, StreamExt};
use laravel::http::client::{Client, Response};
use laravel::http::sse::EventStream;
use laravel::stream::stream;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::catalog::{
    AiProviderId, IntelligenceLevel, ProviderThinkingOptions, default_model_for_provider,
    provider_options_for_intelligence, resolve_intelligence_for_model,
};
use crate::config::AiGatewayConfig;
use crate::error::AiGatewayError;
use crate::resolver::{ProviderKeyResolver, ProviderSelection, ResolvedProvider, resolve_provider};
use crate::sse::{UiMessageChunk, into_ui_message_event_stream};

static HTTP_CLIENT: LazyLock<Client> = LazyLock::new(Client::for_provider);

const ANTHROPIC_VERSION: &str = "2023-06-01";
const DEFAULT_ANTHROPIC_MAX_TOKENS: u32 = 4_096;
const MAX_STREAM_ERROR_BYTES: usize = 4 * 1024;

/// Role of a message in a provider chat completion conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// A function/tool definition exposed to the language model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    /// JSON Schema object describing tool arguments.
    pub parameters: Value,
    /// Marks destructive tools (delete, remove, reset, clear) that require explicit user approval
    /// before execution.
    #[serde(default)]
    pub requires_approval: bool,
}

/// A tool invocation requested by the language model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// A single turn in a [`ChatCompletionRequest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatCompletionMessage {
    pub role: ChatRole,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    /// Optional provider-native continuation blocks (e.g. Anthropic `thinking` with `signature`
    /// and `redacted_thinking` blocks) replayed verbatim when continuing tool-use turns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub provider_content_blocks: Vec<Value>,
}

impl ChatCompletionMessage {
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            provider_content_blocks: Vec::new(),
        }
    }

    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            provider_content_blocks: Vec::new(),
        }
    }

    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            provider_content_blocks: Vec::new(),
        }
    }

    #[must_use]
    pub fn tool_result(
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: ChatRole::Tool,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
            tool_name: Some(tool_name.into()),
            provider_content_blocks: Vec::new(),
        }
    }

    /// Attaches provider-native continuation blocks (such as signed Anthropic thinking blocks)
    /// to an assistant turn.
    #[must_use]
    pub fn with_provider_content_blocks(mut self, blocks: Vec<Value>) -> Self {
        self.provider_content_blocks = blocks;
        self
    }

    /// Converts an assistant [`ChatCompletionResponse`] into a [`ChatCompletionMessage`]
    /// preserving text, tool calls, and provider-native continuation blocks.
    #[must_use]
    pub fn from_response(response: &ChatCompletionResponse) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: response.text.clone(),
            tool_calls: response.tool_calls.clone(),
            tool_call_id: None,
            tool_name: None,
            provider_content_blocks: response.provider_content_blocks.clone(),
        }
    }
}

/// Unified chat completion / streaming request across all 5 supported providers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatCompletionRequest {
    pub provider: AiProviderId,
    pub model: String,
    #[serde(default)]
    pub intelligence: IntelligenceLevel,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    pub messages: Vec<ChatCompletionMessage>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDefinition>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

impl ChatCompletionRequest {
    /// Creates a request using the provider's curated default model and `Standard` intelligence.
    #[must_use]
    pub fn new(provider: AiProviderId, messages: Vec<ChatCompletionMessage>) -> Self {
        Self {
            provider,
            model: default_model_for_provider(provider).to_owned(),
            intelligence: IntelligenceLevel::Standard,
            system: None,
            messages,
            tools: Vec::new(),
            temperature: None,
            max_tokens: None,
        }
    }

    /// Creates a request from a [`ResolvedProvider`] returned by [`resolve_provider`].
    #[must_use]
    pub fn from_resolved(
        resolved: &ResolvedProvider,
        messages: Vec<ChatCompletionMessage>,
    ) -> Self {
        Self {
            provider: resolved.provider,
            model: resolved.model_id.clone(),
            intelligence: resolved.intelligence,
            system: None,
            messages,
            tools: Vec::new(),
            temperature: None,
            max_tokens: None,
        }
    }

    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    #[must_use]
    pub fn with_intelligence(mut self, intelligence: IntelligenceLevel) -> Self {
        self.intelligence = intelligence;
        self
    }

    #[must_use]
    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.system = Some(system.into());
        self
    }

    #[must_use]
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    #[must_use]
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }
}

/// Token usage metrics reported by an upstream provider.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
}

/// Unified non-streaming chat completion response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatCompletionResponse {
    pub provider: AiProviderId,
    pub model: String,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Provider-native continuation blocks (e.g. signed Anthropic `thinking` and
    /// `redacted_thinking` blocks) needed to faithfully replay assistant tool turns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub provider_content_blocks: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<TokenUsage>,
}

/// Incremental deltas emitted by [`AiGatewayClient::stream`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum StreamDelta {
    Text { delta: String },
    Reasoning { delta: String },
    ToolCall { call: ToolCall },
    /// Provider-native continuation block (e.g. completed Anthropic `thinking` with `signature`
    /// or `redacted_thinking` block) for multi-turn tool continuation.
    ProviderBlock { block: Value },
    Usage { usage: TokenUsage },
    Finish { finish_reason: Option<String> },
}

/// Unified async chat completion and streaming client for OpenAI, Anthropic, Gemini, Mistral, and
/// Groq.
///
/// Built on `laravel::http::client::Client::for_provider()` so `laravel::http::client::fake()`
/// works deterministically in unit and integration tests for both buffered and SSE responses.
#[derive(Clone)]
pub struct AiGatewayClient {
    config: AiGatewayConfig,
}

impl fmt::Debug for AiGatewayClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AiGatewayClient")
            .field("config", &self.config)
            .finish()
    }
}

impl AiGatewayClient {
    /// Creates a new gateway client from [`AiGatewayConfig`].
    #[must_use]
    pub fn new(config: AiGatewayConfig) -> Self {
        Self { config }
    }

    /// Returns a reference to the active [`AiGatewayConfig`].
    #[must_use]
    pub fn config(&self) -> &AiGatewayConfig {
        &self.config
    }

    /// Resolves a provider, model, intelligence level, and API key using `resolver`.
    pub async fn resolve(
        &self,
        resolver: &dyn ProviderKeyResolver,
        user_id: Option<&str>,
        selection: &ProviderSelection,
    ) -> Result<ResolvedProvider, AiGatewayError> {
        resolve_provider(resolver, &self.config, user_id, selection).await
    }

    /// Executes a non-streaming chat completion against the selected provider.
    pub async fn complete(
        &self,
        request: &ChatCompletionRequest,
        api_key: &str,
    ) -> Result<ChatCompletionResponse, AiGatewayError> {
        let (model, api_key) = validate_request(request, api_key)?;

        let url = self.endpoint_url(request.provider, model, false);
        let payload = build_provider_payload(request, false);
        let response = self
            .build_http_request(request.provider, &url, api_key, payload)
            .send()
            .await
            .map_err(|err| AiGatewayError::Http(err.to_string()))?;

        check_response_ok(request.provider, &response)?;
        let body: Value = response.json().map_err(|err| AiGatewayError::ProviderApi {
            provider: request.provider.as_str().to_owned(),
            status_code: response.status().as_u16(),
            message: format!("invalid JSON response: {err}"),
        })?;

        parse_completion_response(request.provider, model, &body)
    }

    /// Executes a streaming chat completion, yielding normalized [`StreamDelta`] items as SSE
    /// frames arrive from the upstream provider.
    pub async fn stream(
        &self,
        request: &ChatCompletionRequest,
        api_key: &str,
    ) -> Result<BoxStream<'static, Result<StreamDelta, AiGatewayError>>, AiGatewayError> {
        let (model, api_key) = validate_request(request, api_key)?;

        let provider = request.provider;
        let url = self.endpoint_url(provider, model, true);
        let payload = build_provider_payload(request, true);
        let streamed = self
            .build_http_request(provider, &url, api_key, payload)
            .stream()
            .await
            .map_err(|err| AiGatewayError::Http(err.to_string()))?;

        if !streamed.successful() {
            let status = streamed.status().as_u16();
            let mut prefix = Vec::with_capacity(MAX_STREAM_ERROR_BYTES.min(1024));
            let mut chunks = streamed.chunks();
            while let Some(chunk_res) = chunks.next().await {
                let Ok(chunk) = chunk_res else {
                    break;
                };
                let remaining = MAX_STREAM_ERROR_BYTES.saturating_sub(prefix.len());
                if remaining == 0 {
                    break;
                }
                let take = chunk.len().min(remaining);
                prefix.extend_from_slice(&chunk[..take]);
                if prefix.len() >= MAX_STREAM_ERROR_BYTES {
                    break;
                }
            }
            let text = String::from_utf8_lossy(&prefix);
            return Err(AiGatewayError::ProviderApi {
                provider: provider.as_str().to_owned(),
                status_code: status,
                message: truncate_body(&text),
            });
        }

        let mut events = streamed.events();
        let output = stream! {
            let mut openai_tools: BTreeMap<usize, PartialToolCall> = BTreeMap::new();
            let mut anthropic_tools: BTreeMap<usize, PartialToolCall> = BTreeMap::new();
            let mut anthropic_thinking: BTreeMap<usize, PartialThinkingBlock> = BTreeMap::new();
            let mut anthropic_input_tokens: u64 = 0;
            let mut last_finish_reason: Option<String> = None;
            let mut saw_any_frame = false;
            let mut stream_completed = false;

            while let Some(item) = events.next().await {
                let event = match item {
                    Ok(ev) => ev,
                    Err(err) => {
                        yield Err(AiGatewayError::Http(err.to_string()));
                        return;
                    }
                };
                let data = event.data().trim();
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    if matches!(
                        provider,
                        AiProviderId::OpenAi | AiProviderId::Mistral | AiProviderId::Groq
                    ) && saw_any_frame
                    {
                        stream_completed = true;
                    }
                    break;
                }

                let value = match serde_json::from_str::<Value>(data) {
                    Ok(v) => v,
                    Err(err) => {
                        yield Err(AiGatewayError::ProviderApi {
                            provider: provider.as_str().to_owned(),
                            status_code: 502,
                            message: format!("malformed SSE JSON frame: {err}"),
                        });
                        return;
                    }
                };
                saw_any_frame = true;

                if let Some(err_msg) = extract_sse_error(provider, &value) {
                    yield Err(AiGatewayError::ProviderApi {
                        provider: provider.as_str().to_owned(),
                        status_code: 502,
                        message: truncate_body(&err_msg),
                    });
                    return;
                }

                match provider {
                    AiProviderId::OpenAi | AiProviderId::Mistral | AiProviderId::Groq => {
                        for delta in parse_openai_sse_chunk(
                            &value,
                            &mut openai_tools,
                            &mut last_finish_reason,
                            &mut stream_completed,
                        ) {
                            yield Ok(delta);
                        }
                    }
                    AiProviderId::Anthropic => {
                        match parse_anthropic_sse_chunk(
                            &value,
                            &mut anthropic_tools,
                            &mut anthropic_thinking,
                            &mut anthropic_input_tokens,
                            &mut last_finish_reason,
                            &mut stream_completed,
                        ) {
                            Ok(deltas) => {
                                for delta in deltas {
                                    yield Ok(delta);
                                }
                            }
                            Err(err) => {
                                yield Err(err);
                                return;
                            }
                        }
                    }
                    AiProviderId::Gemini => {
                        for delta in parse_gemini_sse_chunk(
                            &value,
                            &mut last_finish_reason,
                            &mut stream_completed,
                        ) {
                            yield Ok(delta);
                        }
                    }
                }
            }

            if !stream_completed {
                yield Err(AiGatewayError::ProviderApi {
                    provider: provider.as_str().to_owned(),
                    status_code: 502,
                    message: "upstream SSE stream terminated before completion".into(),
                });
                return;
            }

            // Flush any pending OpenAI-style streamed tool calls once the stream ends.
            for (_, pending) in openai_tools {
                match pending.finish(provider) {
                    Ok(call) => yield Ok(StreamDelta::ToolCall { call }),
                    Err(err) => {
                        yield Err(err);
                        return;
                    }
                }
            }
            for (_, pending) in anthropic_tools {
                match pending.finish(provider) {
                    Ok(call) => yield Ok(StreamDelta::ToolCall { call }),
                    Err(err) => {
                        yield Err(err);
                        return;
                    }
                }
            }

            yield Ok(StreamDelta::Finish { finish_reason: last_finish_reason });
        };

        Ok(output.boxed())
    }

    /// Streams Vercel AI SDK [`UiMessageChunk`] events (`start`, `start-step`, `reasoning-delta`,
    /// `text-delta`, `tool-input-available`, `tool-approval-request`, `finish-step`, `finish`).
    pub async fn stream_ui_chunks(
        &self,
        request: &ChatCompletionRequest,
        api_key: &str,
        message_id: impl Into<String>,
    ) -> Result<BoxStream<'static, UiMessageChunk>, AiGatewayError> {
        let mut deltas = self.stream(request, api_key).await?;
        let message_id = message_id.into();
        let approval_tools: Vec<String> = request
            .tools
            .iter()
            .filter(|t| t.requires_approval)
            .map(|t| t.name.clone())
            .collect();

        let chunks = stream! {
            yield UiMessageChunk::Start {
                message_id: Some(message_id),
                message_metadata: None,
            };
            yield UiMessageChunk::StartStep;

            let mut active_reasoning_id: Option<String> = None;
            let mut active_text_id: Option<String> = None;
            let mut next_reasoning_idx: usize = 0;
            let mut next_text_idx: usize = 0;
            let mut errored = false;
            let mut saw_finish = false;
            let mut finish_reason: Option<String> = None;
            let mut usage_meta: Option<TokenUsage> = None;

            while let Some(item) = deltas.next().await {
                match item {
                    Ok(StreamDelta::Reasoning { delta }) if !delta.is_empty() => {
                        if let Some(id) = active_text_id.take() {
                            yield UiMessageChunk::TextEnd { id };
                        }
                        let id = if let Some(ref existing) = active_reasoning_id {
                            existing.clone()
                        } else {
                            let fresh = format!("reasoning-{next_reasoning_idx}");
                            next_reasoning_idx += 1;
                            yield UiMessageChunk::ReasoningStart { id: fresh.clone() };
                            active_reasoning_id = Some(fresh.clone());
                            fresh
                        };
                        yield UiMessageChunk::ReasoningDelta { id, delta };
                    }
                    Ok(StreamDelta::Text { delta }) if !delta.is_empty() => {
                        if let Some(id) = active_reasoning_id.take() {
                            yield UiMessageChunk::ReasoningEnd { id };
                        }
                        let id = if let Some(ref existing) = active_text_id {
                            existing.clone()
                        } else {
                            let fresh = format!("text-{next_text_idx}");
                            next_text_idx += 1;
                            yield UiMessageChunk::TextStart { id: fresh.clone() };
                            active_text_id = Some(fresh.clone());
                            fresh
                        };
                        yield UiMessageChunk::TextDelta { id, delta };
                    }
                    Ok(StreamDelta::ToolCall { call }) => {
                        if let Some(id) = active_reasoning_id.take() {
                            yield UiMessageChunk::ReasoningEnd { id };
                        }
                        if let Some(id) = active_text_id.take() {
                            yield UiMessageChunk::TextEnd { id };
                        }
                        let requires_approval = approval_tools.iter().any(|name| name == &call.name);
                        let call_id = call.id.clone();
                        let tool_name = call.name.clone();
                        yield UiMessageChunk::ToolInputAvailable {
                            tool_call_id: call.id,
                            tool_name: call.name,
                            input: call.arguments,
                            provider_executed: None,
                            dynamic: None,
                            title: None,
                        };
                        if requires_approval {
                            yield UiMessageChunk::ToolApprovalRequest {
                                approval_id: format!("appr_{}", Uuid::new_v4().simple()),
                                tool_call_id: call_id,
                                reason: Some(format!(
                                    "Tool `{tool_name}` requires user approval before executing."
                                )),
                            };
                        }
                    }
                    Ok(StreamDelta::Usage { usage }) => {
                        usage_meta = Some(usage);
                    }
                    Ok(StreamDelta::Finish { finish_reason: reason }) => {
                        saw_finish = true;
                        if reason.is_some() {
                            finish_reason = reason;
                        }
                    }
                    Ok(_) => {}
                    Err(err) => {
                        tracing::warn!(error = %err, "AI gateway UI stream error");
                        errored = true;
                        yield UiMessageChunk::Error {
                            error_text: sanitize_ui_error(&err),
                        };
                        break;
                    }
                }
            }

            if !errored {
                if let Some(id) = active_reasoning_id.take() {
                    yield UiMessageChunk::ReasoningEnd { id };
                }
                if let Some(id) = active_text_id.take() {
                    yield UiMessageChunk::TextEnd { id };
                }
            }

            let normalized_finish = if errored || !saw_finish {
                Some("error".to_owned())
            } else {
                Some(
                    finish_reason
                        .as_deref()
                        .map(normalize_ui_finish_reason)
                        .unwrap_or("stop")
                        .to_owned(),
                )
            };

            yield UiMessageChunk::FinishStep;
            yield UiMessageChunk::Finish {
                finish_reason: normalized_finish,
                message_metadata: usage_meta.map(|usage| json!({ "usage": usage })),
            };
        };

        Ok(chunks.boxed())
    }

    /// Streams a chat completion directly as a Laravel [`EventStream`] response formatted for
    /// Vercel AI SDK `useChat` (`x-vercel-ai-ui-message-stream: v1` + `data: [DONE]`).
    pub async fn stream_ui_response(
        &self,
        request: &ChatCompletionRequest,
        api_key: &str,
        message_id: impl Into<String>,
    ) -> Result<EventStream, AiGatewayError> {
        let chunks = self.stream_ui_chunks(request, api_key, message_id).await?;
        Ok(into_ui_message_event_stream(chunks))
    }

    fn endpoint_url(&self, provider: AiProviderId, model: &str, stream: bool) -> String {
        let base = self.config.base_url(provider);
        match provider {
            AiProviderId::OpenAi | AiProviderId::Mistral | AiProviderId::Groq => {
                format!("{base}/chat/completions")
            }
            AiProviderId::Anthropic => format!("{base}/messages"),
            AiProviderId::Gemini => {
                if stream {
                    format!("{base}/models/{model}:streamGenerateContent?alt=sse")
                } else {
                    format!("{base}/models/{model}:generateContent")
                }
            }
        }
    }

    fn build_http_request(
        &self,
        provider: AiProviderId,
        url: &str,
        api_key: &str,
        payload: Value,
    ) -> laravel::http::client::PendingRequest {
        let req = HTTP_CLIENT
            .post(url)
            .timeout(self.config.timeout())
            .json(payload);

        match provider {
            AiProviderId::OpenAi | AiProviderId::Mistral | AiProviderId::Groq => req.token(api_key),
            AiProviderId::Anthropic => req
                .header("x-api-key", api_key)
                .header("anthropic-version", ANTHROPIC_VERSION),
            // Pass Gemini API key via header rather than URL query param so keys never leak in logs.
            AiProviderId::Gemini => req.header("x-goog-api-key", api_key),
        }
    }
}

fn validate_request<'a>(
    request: &'a ChatCompletionRequest,
    api_key: &'a str,
) -> Result<(&'a str, &'a str), AiGatewayError> {
    let trimmed_key = api_key.trim();
    if trimmed_key.is_empty() {
        return Err(AiGatewayError::MissingApiKey(
            request.provider.as_str().to_owned(),
        ));
    }
    if !trimmed_key.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return Err(AiGatewayError::InvalidRequest(
            "api_key must contain only visible ASCII characters without whitespace or control bytes"
                .into(),
        ));
    }

    let trimmed_model = request.model.trim();
    if trimmed_model.is_empty() || trimmed_model.len() > 128 {
        return Err(AiGatewayError::InvalidRequest(
            "model must be 1..=128 bytes".into(),
        ));
    }
    if trimmed_model.contains("..")
        || trimmed_model.contains('?')
        || trimmed_model.contains('#')
        || trimmed_model.contains('\\')
        || trimmed_model
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(AiGatewayError::InvalidRequest(
            "model contains invalid characters".into(),
        ));
    }
    if request.provider == AiProviderId::Gemini
        && !trimmed_model
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(AiGatewayError::InvalidRequest(
            "Gemini model ID must contain only ASCII alphanumeric, '.', '_', or '-' characters"
                .into(),
        ));
    }
    if request.messages.is_empty() {
        return Err(AiGatewayError::InvalidRequest(
            "messages must contain at least one message".into(),
        ));
    }
    if matches!(
        request.provider,
        AiProviderId::Anthropic | AiProviderId::Gemini
    ) && !request
        .messages
        .iter()
        .any(|m| m.role != ChatRole::System)
    {
        return Err(AiGatewayError::InvalidRequest(format!(
            "{} requires at least one non-system message",
            request.provider.display_name()
        )));
    }
    if request.provider == AiProviderId::Anthropic
        && let Some(max_tokens) = request.max_tokens
    {
        let clamped = resolve_intelligence_for_model(
            request.provider,
            trimmed_model,
            request.intelligence,
        );
        if let Some(ProviderThinkingOptions::Anthropic { budget_tokens }) =
            provider_options_for_intelligence(request.provider, trimmed_model, clamped)
            && max_tokens <= budget_tokens
        {
            return Err(AiGatewayError::InvalidRequest(format!(
                "max_tokens ({max_tokens}) must exceed Anthropic thinking budget_tokens ({budget_tokens})"
            )));
        }
    }
    Ok((trimmed_model, trimmed_key))
}

fn check_response_ok(provider: AiProviderId, response: &Response) -> Result<(), AiGatewayError> {
    let status = response.status().as_u16();
    if (200..300).contains(&status) {
        return Ok(());
    }
    Err(AiGatewayError::ProviderApi {
        provider: provider.as_str().to_owned(),
        status_code: status,
        message: truncate_body(&response.text()),
    })
}

/// Builds the upstream JSON request body for `request.provider` with normalized thinking/reasoning
/// options attached.
#[must_use]
pub fn build_provider_payload(request: &ChatCompletionRequest, stream: bool) -> Value {
    let model = request.model.trim();
    let clamped_intelligence =
        resolve_intelligence_for_model(request.provider, model, request.intelligence);
    let thinking =
        provider_options_for_intelligence(request.provider, model, clamped_intelligence);

    match request.provider {
        AiProviderId::OpenAi | AiProviderId::Mistral | AiProviderId::Groq => {
            build_openai_payload(request, model, stream, thinking.as_ref())
        }
        AiProviderId::Anthropic => {
            build_anthropic_payload(request, model, stream, thinking.as_ref())
        }
        AiProviderId::Gemini => build_gemini_payload(request, thinking.as_ref()),
    }
}

fn build_openai_payload(
    request: &ChatCompletionRequest,
    model: &str,
    stream: bool,
    thinking: Option<&ProviderThinkingOptions>,
) -> Value {
    let mut messages = Vec::new();
    if let Some(system) = request
        .system
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        messages.push(json!({ "role": "system", "content": system }));
    }
    for msg in &request.messages {
        let mut obj = Map::new();
        obj.insert("role".into(), json!(msg.role.as_str()));
        obj.insert("content".into(), json!(msg.content));
        if let Some(call_id) = &msg.tool_call_id {
            obj.insert("tool_call_id".into(), json!(call_id));
        }
        if !msg.tool_calls.is_empty() {
            let calls: Vec<Value> = msg
                .tool_calls
                .iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into()),
                        }
                    })
                })
                .collect();
            obj.insert("tool_calls".into(), Value::Array(calls));
        }
        messages.push(Value::Object(obj));
    }

    let mut payload = Map::new();
    payload.insert("model".into(), json!(model));
    payload.insert("messages".into(), Value::Array(messages));
    payload.insert("stream".into(), json!(stream));
    if stream {
        payload.insert("stream_options".into(), json!({ "include_usage": true }));
    }
    if let Some(temp) = request.temperature {
        payload.insert("temperature".into(), json!(temp));
    }
    if let Some(max) = request.max_tokens {
        let uses_max_completion_tokens = request.provider == AiProviderId::OpenAi
            && (model.starts_with('o') || model.starts_with("gpt-5"));
        let key = if uses_max_completion_tokens {
            "max_completion_tokens"
        } else {
            "max_tokens"
        };
        payload.insert(key.into(), json!(max));
    }
    if !request.tools.is_empty() {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    }
                })
            })
            .collect();
        payload.insert("tools".into(), Value::Array(tools));
    }
    if let Some(ProviderThinkingOptions::OpenAi {
        reasoning_effort, ..
    }) = thinking
    {
        payload.insert("reasoning_effort".into(), json!(reasoning_effort.as_str()));
    }

    Value::Object(payload)
}

fn build_anthropic_payload(
    request: &ChatCompletionRequest,
    model: &str,
    stream: bool,
    thinking: Option<&ProviderThinkingOptions>,
) -> Value {
    let mut system_parts = Vec::new();
    if let Some(system) = request
        .system
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        system_parts.push(system.to_owned());
    }

    let mut messages = Vec::new();
    for msg in &request.messages {
        match msg.role {
            ChatRole::System => {
                if !msg.content.trim().is_empty() {
                    system_parts.push(msg.content.clone());
                }
            }
            ChatRole::User => {
                messages.push(json!({ "role": "user", "content": msg.content }));
            }
            ChatRole::Assistant => {
                if msg.tool_calls.is_empty() && msg.provider_content_blocks.is_empty() {
                    messages.push(json!({ "role": "assistant", "content": msg.content }));
                } else {
                    let mut blocks = msg.provider_content_blocks.clone();
                    if !msg.content.is_empty() {
                        blocks.push(json!({ "type": "text", "text": msg.content }));
                    }
                    for tc in &msg.tool_calls {
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }));
                    }
                    messages.push(json!({ "role": "assistant", "content": blocks }));
                }
            }
            ChatRole::Tool => {
                messages.push(json!({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id.as_deref().unwrap_or(""),
                        "content": msg.content,
                    }]
                }));
            }
        }
    }

    let budget = match thinking {
        Some(ProviderThinkingOptions::Anthropic { budget_tokens }) => *budget_tokens,
        _ => 0,
    };
    let max_tokens = match request.max_tokens {
        Some(explicit) => explicit.max(1),
        None if budget > 0 => budget.saturating_add(1_024),
        None => DEFAULT_ANTHROPIC_MAX_TOKENS,
    };

    let mut payload = Map::new();
    payload.insert("model".into(), json!(model));
    payload.insert("max_tokens".into(), json!(max_tokens));
    payload.insert("messages".into(), Value::Array(messages));
    payload.insert("stream".into(), json!(stream));
    if !system_parts.is_empty() {
        payload.insert("system".into(), json!(system_parts.join("\n\n")));
    }
    if let Some(temp) = request.temperature
        && budget == 0
    {
        payload.insert("temperature".into(), json!(temp));
    }
    if budget > 0 {
        payload.insert(
            "thinking".into(),
            json!({
                "type": "enabled",
                "budget_tokens": budget,
            }),
        );
    }
    if !request.tools.is_empty() {
        let tools: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                })
            })
            .collect();
        payload.insert("tools".into(), Value::Array(tools));
    }

    Value::Object(payload)
}

fn build_gemini_payload(
    request: &ChatCompletionRequest,
    thinking: Option<&ProviderThinkingOptions>,
) -> Value {
    let mut system_parts = Vec::new();
    if let Some(system) = request
        .system
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        system_parts.push(system.to_owned());
    }

    let mut contents = Vec::new();
    for msg in &request.messages {
        match msg.role {
            ChatRole::System => {
                if !msg.content.trim().is_empty() {
                    system_parts.push(msg.content.clone());
                }
            }
            ChatRole::User => {
                contents.push(json!({
                    "role": "user",
                    "parts": [{ "text": msg.content }],
                }));
            }
            ChatRole::Assistant => {
                let mut parts = Vec::new();
                if !msg.content.is_empty() {
                    parts.push(json!({ "text": msg.content }));
                }
                for tc in &msg.tool_calls {
                    let mut fc = Map::new();
                    if !tc.id.is_empty() && !tc.id.starts_with("call_") {
                        fc.insert("id".into(), json!(tc.id));
                    }
                    fc.insert("name".into(), json!(tc.name));
                    fc.insert("args".into(), tc.arguments.clone());
                    parts.push(json!({ "functionCall": Value::Object(fc) }));
                }
                contents.push(json!({ "role": "model", "parts": parts }));
            }
            ChatRole::Tool => {
                // Gemini requires `functionResponse.response` to be a JSON object.
                let response_value = match serde_json::from_str::<Value>(&msg.content) {
                    Ok(val @ Value::Object(_)) => val,
                    Ok(other) => json!({ "result": other }),
                    Err(_) => json!({ "result": msg.content }),
                };
                let mut fr = Map::new();
                if let Some(call_id) = msg.tool_call_id.as_deref()
                    && !call_id.is_empty()
                    && !call_id.starts_with("call_")
                {
                    fr.insert("id".into(), json!(call_id));
                }
                fr.insert(
                    "name".into(),
                    json!(msg.tool_name.as_deref().unwrap_or("tool")),
                );
                fr.insert("response".into(), response_value);
                contents.push(json!({
                    "role": "user",
                    "parts": [{ "functionResponse": Value::Object(fr) }]
                }));
            }
        }
    }

    let mut payload = Map::new();
    payload.insert("contents".into(), Value::Array(contents));
    if !system_parts.is_empty() {
        payload.insert(
            "systemInstruction".into(),
            json!({ "parts": [{ "text": system_parts.join("\n\n") }] }),
        );
    }

    let mut gen_cfg = Map::new();
    if let Some(temp) = request.temperature {
        gen_cfg.insert("temperature".into(), json!(temp));
    }
    if let Some(max) = request.max_tokens {
        gen_cfg.insert("maxOutputTokens".into(), json!(max));
    }
    if let Some(ProviderThinkingOptions::Gemini {
        thinking_budget,
        include_thoughts,
    }) = thinking
    {
        gen_cfg.insert(
            "thinkingConfig".into(),
            json!({
                "includeThoughts": include_thoughts,
                "thinkingBudget": thinking_budget,
            }),
        );
    }
    if !gen_cfg.is_empty() {
        payload.insert("generationConfig".into(), Value::Object(gen_cfg));
    }

    if !request.tools.is_empty() {
        let decls: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                })
            })
            .collect();
        payload.insert("tools".into(), json!([{ "functionDeclarations": decls }]));
    }

    Value::Object(payload)
}

fn parse_completion_response(
    provider: AiProviderId,
    model: &str,
    body: &Value,
) -> Result<ChatCompletionResponse, AiGatewayError> {
    match provider {
        AiProviderId::OpenAi | AiProviderId::Mistral | AiProviderId::Groq => {
            let Some(choice) = body
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
                .filter(|c| c.is_object())
            else {
                return Err(AiGatewayError::ProviderApi {
                    provider: provider.as_str().to_owned(),
                    status_code: 502,
                    message: "missing choices[0] object in completion response".into(),
                });
            };
            let Some(message) = choice.get("message").filter(|m| m.is_object()) else {
                return Err(AiGatewayError::ProviderApi {
                    provider: provider.as_str().to_owned(),
                    status_code: 502,
                    message: "missing choices[0].message object in completion response".into(),
                });
            };
            let text = match message.get("content") {
                None | Some(Value::Null) => String::new(),
                Some(content) => extract_openai_content_text(provider, content)?,
            };
            let reasoning = message
                .get("reasoning_content")
                .or_else(|| message.get("reasoning"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let mut tool_calls = Vec::new();
            if let Some(arr) = message.get("tool_calls").and_then(Value::as_array) {
                for item in arr {
                    let Some(id) = item.get("id").and_then(Value::as_str) else {
                        continue;
                    };
                    let Some(func) = item.get("function") else {
                        continue;
                    };
                    let Some(name) = func.get("name").and_then(Value::as_str) else {
                        continue;
                    };
                    let arguments = parse_tool_arguments_value(provider, func.get("arguments"))?;
                    tool_calls.push(ToolCall {
                        id: id.to_owned(),
                        name: name.to_owned(),
                        arguments,
                    });
                }
            }
            let finish_reason = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let usage = body.get("usage").map(|u| {
                let input = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
                let output = u
                    .get("completion_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let total = u
                    .get("total_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or_else(|| input.saturating_add(output));
                TokenUsage {
                    input_tokens: input,
                    output_tokens: output,
                    total_tokens: total,
                }
            });

            Ok(ChatCompletionResponse {
                provider,
                model: body
                    .get("model")
                    .and_then(Value::as_str)
                    .unwrap_or(model)
                    .to_owned(),
                text,
                reasoning,
                tool_calls,
                provider_content_blocks: Vec::new(),
                finish_reason,
                usage,
            })
        }
        AiProviderId::Anthropic => {
            let Some(blocks) = body.get("content").and_then(Value::as_array) else {
                return Err(AiGatewayError::ProviderApi {
                    provider: provider.as_str().to_owned(),
                    status_code: 502,
                    message: "missing content array in Anthropic response".into(),
                });
            };
            let mut text = String::new();
            let mut reasoning = String::new();
            let mut tool_calls = Vec::new();
            let mut provider_content_blocks = Vec::new();
            for block in blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = block.get("text").and_then(Value::as_str) {
                            text.push_str(t);
                        }
                    }
                    Some("thinking") => {
                        if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                            reasoning.push_str(t);
                        }
                        provider_content_blocks.push(block.clone());
                    }
                    Some("redacted_thinking") => {
                        provider_content_blocks.push(block.clone());
                    }
                    Some("tool_use") => {
                        if let (Some(id), Some(name)) = (
                            block.get("id").and_then(Value::as_str),
                            block.get("name").and_then(Value::as_str),
                        ) {
                            tool_calls.push(ToolCall {
                                id: id.to_owned(),
                                name: name.to_owned(),
                                arguments: block
                                    .get("input")
                                    .cloned()
                                    .unwrap_or_else(|| json!({})),
                            });
                        }
                    }
                    _ => {}
                }
            }
            let usage = body.get("usage").map(|u| {
                let input = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                let output = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
                TokenUsage {
                    input_tokens: input,
                    output_tokens: output,
                    total_tokens: input.saturating_add(output),
                }
            });
            Ok(ChatCompletionResponse {
                provider,
                model: body
                    .get("model")
                    .and_then(Value::as_str)
                    .unwrap_or(model)
                    .to_owned(),
                text,
                reasoning: (!reasoning.is_empty()).then_some(reasoning),
                tool_calls,
                provider_content_blocks,
                finish_reason: body
                    .get("stop_reason")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned),
                usage,
            })
        }
        AiProviderId::Gemini => {
            let block_reason = body
                .get("promptFeedback")
                .and_then(|pf| pf.get("blockReason"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            let candidate = body
                .get("candidates")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
                .filter(|c| c.is_object());

            if candidate.is_none() && block_reason.is_none() {
                return Err(AiGatewayError::ProviderApi {
                    provider: provider.as_str().to_owned(),
                    status_code: 502,
                    message: "missing candidates or promptFeedback.blockReason in Gemini response"
                        .into(),
                });
            }

            let mut text = String::new();
            let mut reasoning = String::new();
            let mut tool_calls = Vec::new();
            if let Some(parts) = candidate
                .and_then(|c| c.get("content"))
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
            {
                for part in parts {
                    if part.get("thought").and_then(Value::as_bool) == Some(true) {
                        if let Some(t) = part.get("text").and_then(Value::as_str) {
                            reasoning.push_str(t);
                        }
                    } else if let Some(t) = part.get("text").and_then(Value::as_str) {
                        text.push_str(t);
                    } else if let Some(fc) = part.get("functionCall")
                        && let Some(name) = fc.get("name").and_then(Value::as_str)
                    {
                        let id = fc
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(ToOwned::to_owned)
                            .unwrap_or_else(|| format!("call_{}", Uuid::new_v4().simple()));
                        tool_calls.push(ToolCall {
                            id,
                            name: name.to_owned(),
                            arguments: fc.get("args").cloned().unwrap_or_else(|| json!({})),
                        });
                    }
                }
            }
            let usage = body.get("usageMetadata").map(|u| {
                let input = u
                    .get("promptTokenCount")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let output = u
                    .get("candidatesTokenCount")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let total = u
                    .get("totalTokenCount")
                    .and_then(Value::as_u64)
                    .unwrap_or_else(|| input.saturating_add(output));
                TokenUsage {
                    input_tokens: input,
                    output_tokens: output,
                    total_tokens: total,
                }
            });
            let finish_reason = candidate
                .and_then(|c| c.get("finishReason"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .or(block_reason);
            Ok(ChatCompletionResponse {
                provider,
                model: model.to_owned(),
                text,
                reasoning: (!reasoning.is_empty()).then_some(reasoning),
                tool_calls,
                provider_content_blocks: Vec::new(),
                finish_reason,
                usage,
            })
        }
    }
}

fn extract_openai_content_text(
    provider: AiProviderId,
    content: &Value,
) -> Result<String, AiGatewayError> {
    match content {
        Value::String(s) => Ok(s.clone()),
        Value::Null => Ok(String::new()),
        Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                } else if let Some(obj) = item.as_object()
                    && obj.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(t) = obj.get("text").and_then(Value::as_str)
                {
                    out.push_str(t);
                }
            }
            Ok(out)
        }
        _ => Err(AiGatewayError::ProviderApi {
            provider: provider.as_str().to_owned(),
            status_code: 502,
            message: "unsupported message content type in completion response".into(),
        }),
    }
}

fn extract_openai_delta_text(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                } else if let Some(obj) = item.as_object()
                    && obj.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(t) = obj.get("text").and_then(Value::as_str)
                {
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

enum PartialThinkingBlock {
    Thinking { thinking: String, signature: String },
    Redacted { data: String },
}

impl PartialThinkingBlock {
    fn into_value(self) -> Value {
        match self {
            Self::Thinking {
                thinking,
                signature,
            } => {
                let mut obj = Map::new();
                obj.insert("type".into(), json!("thinking"));
                obj.insert("thinking".into(), json!(thinking));
                if !signature.is_empty() {
                    obj.insert("signature".into(), json!(signature));
                }
                Value::Object(obj)
            }
            Self::Redacted { data } => json!({
                "type": "redacted_thinking",
                "data": data,
            }),
        }
    }
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments_json: String,
}

impl PartialToolCall {
    fn finish(self, provider: AiProviderId) -> Result<ToolCall, AiGatewayError> {
        let id = if self.id.is_empty() {
            format!("call_{}", Uuid::new_v4().simple())
        } else {
            self.id
        };
        let arguments = parse_tool_arguments(provider, &self.arguments_json)?;
        Ok(ToolCall {
            id,
            name: self.name,
            arguments,
        })
    }
}

fn parse_tool_arguments_value(
    provider: AiProviderId,
    raw: Option<&Value>,
) -> Result<Value, AiGatewayError> {
    match raw {
        None | Some(Value::Null) => Ok(json!({})),
        Some(Value::String(s)) => parse_tool_arguments(provider, s),
        Some(obj @ Value::Object(_)) => Ok(obj.clone()),
        Some(_) => Err(AiGatewayError::ProviderApi {
            provider: provider.as_str().to_owned(),
            status_code: 502,
            message: "tool call arguments must be a JSON string or JSON object".into(),
        }),
    }
}

fn parse_tool_arguments(provider: AiProviderId, raw: &str) -> Result<Value, AiGatewayError> {
    if raw.trim().is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_str(raw).map_err(|err| AiGatewayError::ProviderApi {
        provider: provider.as_str().to_owned(),
        status_code: 502,
        message: format!("invalid tool call arguments JSON: {err}"),
    })
}

fn extract_sse_error(provider: AiProviderId, value: &Value) -> Option<String> {
    if provider == AiProviderId::Anthropic
        && value.get("type").and_then(Value::as_str) == Some("error")
    {
        let err = value.get("error");
        let msg = err
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
            .or_else(|| err.and_then(|e| e.get("type")).and_then(Value::as_str))
            .unwrap_or("Anthropic stream error");
        return Some(msg.to_owned());
    }
    if let Some(err) = value.get("error")
        && !err.is_null()
    {
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .or_else(|| err.as_str())
            .unwrap_or("upstream provider stream error");
        return Some(msg.to_owned());
    }
    None
}

fn sanitize_ui_error(err: &AiGatewayError) -> String {
    match err {
        AiGatewayError::ProviderApi {
            provider,
            status_code,
            ..
        } => format!("AI provider `{provider}` request failed (HTTP {status_code})."),
        AiGatewayError::Http(_) => "AI provider transport error.".to_owned(),
        other => other.to_string(),
    }
}

fn normalize_ui_finish_reason(raw: &str) -> &'static str {
    match raw.trim() {
        "stop" | "end_turn" | "stop_sequence" | "STOP" => "stop",
        "tool_calls" | "tool_use" | "tool-calls" => "tool-calls",
        "length" | "max_tokens" | "MAX_TOKENS" => "length",
        "content_filter"
        | "content-filter"
        | "SAFETY"
        | "RECITATION"
        | "BLOCKLIST"
        | "PROHIBITED_CONTENT"
        | "SPII"
        | "IMAGE_SAFETY"
        | "BLOCK_REASON_UNSPECIFIED" => "content-filter",
        "error" => "error",
        _ => "other",
    }
}

fn parse_openai_sse_chunk(
    value: &Value,
    pending_tools: &mut BTreeMap<usize, PartialToolCall>,
    last_finish_reason: &mut Option<String>,
    stream_completed: &mut bool,
) -> Vec<StreamDelta> {
    let mut out = Vec::new();
    if let Some(usage) = value.get("usage")
        && !usage.is_null()
    {
        let input = usage
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let output = usage
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let total = usage
            .get("total_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| input.saturating_add(output));
        out.push(StreamDelta::Usage {
            usage: TokenUsage {
                input_tokens: input,
                output_tokens: output,
                total_tokens: total,
            },
        });
    }

    let Some(choice) = value.get("choices").and_then(|c| c.get(0)) else {
        return out;
    };
    if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
        *last_finish_reason = Some(reason.to_owned());
        *stream_completed = true;
    }
    let Some(delta) = choice.get("delta") else {
        return out;
    };
    if let Some(reasoning) = delta
        .get("reasoning_content")
        .or_else(|| delta.get("reasoning"))
        .and_then(Value::as_str)
        && !reasoning.is_empty()
    {
        out.push(StreamDelta::Reasoning {
            delta: reasoning.to_owned(),
        });
    }
    if let Some(content) = delta.get("content") {
        let text = extract_openai_delta_text(content);
        if !text.is_empty() {
            out.push(StreamDelta::Text { delta: text });
        }
    }
    if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            let idx = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            let entry = pending_tools.entry(idx).or_default();
            if let Some(id) = call.get("id").and_then(Value::as_str) {
                entry.id = id.to_owned();
            }
            if let Some(func) = call.get("function") {
                if let Some(name) = func.get("name").and_then(Value::as_str) {
                    entry.name.push_str(name);
                }
                match func.get("arguments") {
                    Some(Value::String(args)) => entry.arguments_json.push_str(args),
                    Some(obj @ Value::Object(_)) => {
                        if let Ok(serialized) = serde_json::to_string(obj) {
                            entry.arguments_json = serialized;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

fn parse_anthropic_sse_chunk(
    value: &Value,
    pending_tools: &mut BTreeMap<usize, PartialToolCall>,
    pending_thinking: &mut BTreeMap<usize, PartialThinkingBlock>,
    input_tokens: &mut u64,
    last_finish_reason: &mut Option<String>,
    stream_completed: &mut bool,
) -> Result<Vec<StreamDelta>, AiGatewayError> {
    let mut out = Vec::new();
    match value.get("type").and_then(Value::as_str) {
        Some("message_start") => {
            if let Some(inp) = value
                .get("message")
                .and_then(|m| m.get("usage"))
                .and_then(|u| u.get("input_tokens"))
                .and_then(Value::as_u64)
            {
                *input_tokens = inp;
            }
        }
        Some("content_block_start") => {
            let idx = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            if let Some(block) = value.get("content_block") {
                match block.get("type").and_then(Value::as_str) {
                    Some("tool_use") => {
                        let entry = pending_tools.entry(idx).or_default();
                        if let Some(id) = block.get("id").and_then(Value::as_str) {
                            entry.id = id.to_owned();
                        }
                        if let Some(name) = block.get("name").and_then(Value::as_str) {
                            entry.name = name.to_owned();
                        }
                    }
                    Some("thinking") => {
                        pending_thinking.insert(
                            idx,
                            PartialThinkingBlock::Thinking {
                                thinking: block
                                    .get("thinking")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_owned(),
                                signature: block
                                    .get("signature")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_owned(),
                            },
                        );
                    }
                    Some("redacted_thinking") => {
                        pending_thinking.insert(
                            idx,
                            PartialThinkingBlock::Redacted {
                                data: block
                                    .get("data")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_owned(),
                            },
                        );
                    }
                    _ => {}
                }
            }
        }
        Some("content_block_delta") => {
            let idx = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            if let Some(delta) = value.get("delta") {
                match delta.get("type").and_then(Value::as_str) {
                    Some("text_delta") => {
                        if let Some(text) = delta.get("text").and_then(Value::as_str)
                            && !text.is_empty()
                        {
                            out.push(StreamDelta::Text {
                                delta: text.to_owned(),
                            });
                        }
                    }
                    Some("thinking_delta") => {
                        if let Some(thinking) = delta.get("thinking").and_then(Value::as_str)
                            && !thinking.is_empty()
                        {
                            if let Some(PartialThinkingBlock::Thinking {
                                thinking: buf, ..
                            }) = pending_thinking.get_mut(&idx)
                            {
                                buf.push_str(thinking);
                            }
                            out.push(StreamDelta::Reasoning {
                                delta: thinking.to_owned(),
                            });
                        }
                    }
                    Some("signature_delta") => {
                        if let Some(sig) = delta.get("signature").and_then(Value::as_str)
                            && let Some(PartialThinkingBlock::Thinking { signature, .. }) =
                                pending_thinking.get_mut(&idx)
                        {
                            signature.push_str(sig);
                        }
                    }
                    Some("input_json_delta") => {
                        if let Some(partial) = delta.get("partial_json").and_then(Value::as_str)
                            && let Some(entry) = pending_tools.get_mut(&idx)
                        {
                            entry.arguments_json.push_str(partial);
                        }
                    }
                    _ => {}
                }
            }
        }
        Some("content_block_stop") => {
            let idx = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
            if let Some(completed) = pending_tools.remove(&idx) {
                out.push(StreamDelta::ToolCall {
                    call: completed.finish(AiProviderId::Anthropic)?,
                });
            }
            if let Some(thinking_block) = pending_thinking.remove(&idx) {
                out.push(StreamDelta::ProviderBlock {
                    block: thinking_block.into_value(),
                });
            }
        }
        Some("message_delta") => {
            if let Some(reason) = value
                .get("delta")
                .and_then(|d| d.get("stop_reason"))
                .and_then(Value::as_str)
            {
                *last_finish_reason = Some(reason.to_owned());
            }
            if let Some(usage) = value.get("usage") {
                let output = usage
                    .get("output_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let input = usage
                    .get("input_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(*input_tokens);
                out.push(StreamDelta::Usage {
                    usage: TokenUsage {
                        input_tokens: input,
                        output_tokens: output,
                        total_tokens: input.saturating_add(output),
                    },
                });
            }
        }
        Some("message_stop") => {
            *stream_completed = true;
        }
        _ => {}
    }
    Ok(out)
}

fn parse_gemini_sse_chunk(
    value: &Value,
    last_finish_reason: &mut Option<String>,
    stream_completed: &mut bool,
) -> Vec<StreamDelta> {
    let mut out = Vec::new();
    if let Some(block_reason) = value
        .get("promptFeedback")
        .and_then(|pf| pf.get("blockReason"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        *last_finish_reason = Some(block_reason.to_owned());
        *stream_completed = true;
    }
    let candidate = value.get("candidates").and_then(|c| c.get(0));
    if let Some(reason) = candidate
        .and_then(|c| c.get("finishReason"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        *last_finish_reason = Some(reason.to_owned());
        *stream_completed = true;
    }
    if let Some(parts) = candidate
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array)
    {
        for part in parts {
            if part.get("thought").and_then(Value::as_bool) == Some(true) {
                if let Some(t) = part.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    out.push(StreamDelta::Reasoning {
                        delta: t.to_owned(),
                    });
                }
            } else if let Some(t) = part.get("text").and_then(Value::as_str)
                && !t.is_empty()
            {
                out.push(StreamDelta::Text {
                    delta: t.to_owned(),
                });
            } else if let Some(fc) = part.get("functionCall")
                && let Some(name) = fc.get("name").and_then(Value::as_str)
            {
                let id = fc
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| format!("call_{}", Uuid::new_v4().simple()));
                out.push(StreamDelta::ToolCall {
                    call: ToolCall {
                        id,
                        name: name.to_owned(),
                        arguments: fc.get("args").cloned().unwrap_or_else(|| json!({})),
                    },
                });
            }
        }
    }
    if let Some(u) = value.get("usageMetadata") {
        let input = u
            .get("promptTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let output = u
            .get("candidatesTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let total = u
            .get("totalTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| input.saturating_add(output));
        out.push(StreamDelta::Usage {
            usage: TokenUsage {
                input_tokens: input,
                output_tokens: output,
                total_tokens: total,
            },
        });
    }
    out
}

fn truncate_body(body: &str) -> String {
    const LIMIT: usize = 300;
    let trimmed = body.trim();
    let mut chars = trimmed.chars();
    let mut out: String = chars.by_ref().take(LIMIT).collect();
    if chars.next().is_some() {
        out.push('…');
    }
    out
}
