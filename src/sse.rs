use std::collections::{BTreeMap, BTreeSet};

use futures_util::{Stream, StreamExt};
use laravel::http::sse::{Event, EventStream};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::AiGatewayError;
use crate::models::{ToolApprovalMetadata, ToolApprovalStatus};

/// Response header expected by Vercel AI SDK `DefaultChatTransport` / React `useChat`.
pub const UI_MESSAGE_STREAM_HEADER: &str = "x-vercel-ai-ui-message-stream";

/// Protocol version value for [`UI_MESSAGE_STREAM_HEADER`].
pub const UI_MESSAGE_STREAM_VERSION: &str = "v1";

/// Terminal SSE payload sent at the end of a Vercel AI SDK UIMessage stream.
pub const UI_MESSAGE_STREAM_DONE_PAYLOAD: &str = "[DONE]";

/// Terminal SSE wire frame (`"data: [DONE]\n\n"`).
pub const UI_MESSAGE_STREAM_DONE_FRAME: &str = "data: [DONE]\n\n";

/// Vercel AI SDK UIMessage SSE stream chunks (`x-vercel-ai-ui-message-stream: v1`).
///
/// Serializes identically to Vercel AI SDK `UIMessageChunk` (`type` tag in kebab-case, payload
/// fields in camelCase) so `@ai-sdk/react` `useChat` works out of the box over Inertia/Laravel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum UiMessageChunk {
    #[serde(rename_all = "camelCase")]
    Start {
        #[serde(skip_serializing_if = "Option::is_none")]
        message_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        message_metadata: Option<Value>,
    },
    StartStep,
    #[serde(rename_all = "camelCase")]
    ReasoningStart {
        id: String,
    },
    #[serde(rename_all = "camelCase")]
    ReasoningDelta {
        id: String,
        delta: String,
    },
    #[serde(rename_all = "camelCase")]
    ReasoningEnd {
        id: String,
    },
    #[serde(rename_all = "camelCase")]
    TextStart {
        id: String,
    },
    #[serde(rename_all = "camelCase")]
    TextDelta {
        id: String,
        delta: String,
    },
    #[serde(rename_all = "camelCase")]
    TextEnd {
        id: String,
    },
    #[serde(rename_all = "camelCase")]
    ToolInputStart {
        tool_call_id: String,
        tool_name: String,
    },
    #[serde(rename_all = "camelCase")]
    ToolInputDelta {
        tool_call_id: String,
        input_text_delta: String,
    },
    #[serde(rename_all = "camelCase")]
    ToolInputAvailable {
        tool_call_id: String,
        tool_name: String,
        input: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        dynamic: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    #[serde(rename_all = "camelCase")]
    ToolInputError {
        tool_call_id: String,
        tool_name: String,
        input: Value,
        error_text: String,
    },
    #[serde(rename_all = "camelCase")]
    ToolApprovalRequest {
        approval_id: String,
        tool_call_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    #[serde(rename_all = "camelCase")]
    ToolApprovalResponse {
        approval_id: String,
        approved: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    #[serde(rename_all = "camelCase")]
    ToolOutputAvailable {
        tool_call_id: String,
        output: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        provider_executed: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        preliminary: Option<bool>,
    },
    #[serde(rename_all = "camelCase")]
    ToolOutputError {
        tool_call_id: String,
        error_text: String,
    },
    #[serde(rename_all = "camelCase")]
    ToolOutputDenied {
        tool_call_id: String,
    },
    #[serde(rename_all = "camelCase")]
    Error {
        error_text: String,
    },
    FinishStep,
    #[serde(rename_all = "camelCase")]
    Finish {
        #[serde(skip_serializing_if = "Option::is_none")]
        finish_reason: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        message_metadata: Option<Value>,
    },
    #[serde(rename_all = "camelCase")]
    Abort {
        #[serde(skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
}

impl UiMessageChunk {
    /// Formats this chunk as a single Vercel AI SDK SSE wire frame (`"data: {...}\n\n"`).
    #[must_use]
    pub fn to_sse_frame(&self) -> String {
        let json = serde_json::to_string(self).unwrap_or_else(|_| {
            r#"{"type":"error","errorText":"Failed to serialize UI message chunk."}"#.to_owned()
        });
        format!("data: {json}\n\n")
    }

    /// Converts this chunk into a Laravel [`Event`] (`Event::message(json)` with no custom event
    /// name, matching `JsonToSseTransformStream`).
    pub fn to_laravel_event(&self) -> Event {
        let json = serde_json::to_string(self).unwrap_or_else(|_| {
            r#"{"type":"error","errorText":"Failed to serialize UI message chunk."}"#.to_owned()
        });
        Event::message(json)
    }
}

/// Formats a complete slice of [`UiMessageChunk`]s into a full Vercel AI SDK SSE body ending with
/// `data: [DONE]\n\n`.
#[must_use]
pub fn format_ui_message_sse_stream(chunks: &[UiMessageChunk]) -> String {
    let mut out = String::new();
    for chunk in chunks {
        out.push_str(&chunk.to_sse_frame());
    }
    out.push_str(UI_MESSAGE_STREAM_DONE_FRAME);
    out
}

/// Wraps an async stream of [`UiMessageChunk`]s into a Laravel [`EventStream`] response carrying
/// `x-vercel-ai-ui-message-stream: v1`, `cache-control: no-cache`, and terminal `data: [DONE]`.
pub fn into_ui_message_event_stream<S>(chunks: S) -> EventStream
where
    S: Stream<Item = UiMessageChunk> + Send + 'static,
{
    EventStream::new(chunks.map(|chunk| chunk.to_laravel_event()))
        .end_with(Event::message(UI_MESSAGE_STREAM_DONE_PAYLOAD))
        .with_header(UI_MESSAGE_STREAM_HEADER, UI_MESSAGE_STREAM_VERSION)
        .with_header("cache-control", "no-cache")
}

/// Wraps a fallible stream of [`UiMessageChunk`]s into a Laravel [`EventStream`], translating any
/// mid-stream [`AiGatewayError`] into a safe `{"type":"error","errorText":"..."}` SSE chunk.
pub fn into_fallible_ui_message_event_stream<S>(chunks: S) -> EventStream
where
    S: Stream<Item = Result<UiMessageChunk, AiGatewayError>> + Send + 'static,
{
    let mapped = chunks.map(|item| match item {
        Ok(chunk) => chunk.to_laravel_event(),
        Err(err) => UiMessageChunk::Error {
            error_text: err.to_string(),
        }
        .to_laravel_event(),
    });

    EventStream::new(mapped)
        .end_with(Event::message(UI_MESSAGE_STREAM_DONE_PAYLOAD))
        .with_header(UI_MESSAGE_STREAM_HEADER, UI_MESSAGE_STREAM_VERSION)
        .with_header("cache-control", "no-cache")
}

/// Accumulates streamed [`UiMessageChunk`]s into persistent UIMessage `parts` JSON and tool
/// approval metadata ready for [`crate::ChatRepository::upsert_message`].
#[derive(Debug, Default, Clone)]
pub struct UiMessageAccumulator {
    pub message_id: Option<String>,
    pub finish_reason: Option<String>,
    pub error_text: Option<String>,
    pub aborted: bool,
    pub abort_reason: Option<String>,
    part_order: Vec<AccumulatedPartRef>,
    reasoning_buffers: BTreeMap<String, String>,
    closed_reasoning: BTreeSet<String>,
    text_buffers: BTreeMap<String, String>,
    closed_text: BTreeSet<String>,
    tools: BTreeMap<String, AccumulatedToolPart>,
    approvals: Vec<ToolApprovalMetadata>,
    step_count: usize,
    completed_steps: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum AccumulatedPartRef {
    Reasoning(String),
    Tool(String),
    Text(String),
}

#[derive(Debug, Clone)]
struct AccumulatedToolPart {
    tool_call_id: String,
    tool_name: String,
    input: Value,
    output: Option<Value>,
    error_text: Option<String>,
    denied: bool,
    approval_id: Option<String>,
    approval_decision: Option<(bool, Option<String>)>,
}

impl UiMessageAccumulator {
    /// Creates an empty accumulator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds one [`UiMessageChunk`] into the accumulator.
    pub fn push(&mut self, chunk: &UiMessageChunk) {
        match chunk {
            UiMessageChunk::Start { message_id, .. } => {
                if message_id.is_some() {
                    self.message_id = message_id.clone();
                }
            }
            UiMessageChunk::StartStep => {
                self.step_count += 1;
            }
            UiMessageChunk::FinishStep => {
                self.completed_steps += 1;
            }
            UiMessageChunk::ReasoningStart { id } => {
                if !self.reasoning_buffers.contains_key(id) {
                    self.part_order.push(AccumulatedPartRef::Reasoning(id.clone()));
                    self.reasoning_buffers.insert(id.clone(), String::new());
                }
            }
            UiMessageChunk::ReasoningDelta { id, delta } => {
                if !self.reasoning_buffers.contains_key(id) {
                    self.part_order.push(AccumulatedPartRef::Reasoning(id.clone()));
                    self.reasoning_buffers.insert(id.clone(), String::new());
                }
                if let Some(buf) = self.reasoning_buffers.get_mut(id) {
                    buf.push_str(delta);
                }
            }
            UiMessageChunk::ReasoningEnd { id } => {
                self.closed_reasoning.insert(id.clone());
            }
            UiMessageChunk::TextStart { id } => {
                if !self.text_buffers.contains_key(id) {
                    self.part_order.push(AccumulatedPartRef::Text(id.clone()));
                    self.text_buffers.insert(id.clone(), String::new());
                }
            }
            UiMessageChunk::TextDelta { id, delta } => {
                if !self.text_buffers.contains_key(id) {
                    self.part_order.push(AccumulatedPartRef::Text(id.clone()));
                    self.text_buffers.insert(id.clone(), String::new());
                }
                if let Some(buf) = self.text_buffers.get_mut(id) {
                    buf.push_str(delta);
                }
            }
            UiMessageChunk::TextEnd { id } => {
                self.closed_text.insert(id.clone());
            }
            UiMessageChunk::ToolInputAvailable {
                tool_call_id,
                tool_name,
                input,
                ..
            } => {
                if !self.tools.contains_key(tool_call_id) {
                    self.part_order
                        .push(AccumulatedPartRef::Tool(tool_call_id.clone()));
                }
                self.tools.insert(
                    tool_call_id.clone(),
                    AccumulatedToolPart {
                        tool_call_id: tool_call_id.clone(),
                        tool_name: tool_name.clone(),
                        input: input.clone(),
                        output: None,
                        error_text: None,
                        denied: false,
                        approval_id: None,
                        approval_decision: None,
                    },
                );
            }
            UiMessageChunk::ToolInputError {
                tool_call_id,
                tool_name,
                input,
                error_text,
            } => {
                if !self.tools.contains_key(tool_call_id) {
                    self.part_order
                        .push(AccumulatedPartRef::Tool(tool_call_id.clone()));
                }
                self.tools.insert(
                    tool_call_id.clone(),
                    AccumulatedToolPart {
                        tool_call_id: tool_call_id.clone(),
                        tool_name: tool_name.clone(),
                        input: input.clone(),
                        output: None,
                        error_text: Some(error_text.clone()),
                        denied: false,
                        approval_id: None,
                        approval_decision: None,
                    },
                );
            }
            UiMessageChunk::ToolApprovalRequest {
                approval_id,
                tool_call_id,
                reason,
            } => {
                let tool_name = self
                    .tools
                    .get_mut(tool_call_id)
                    .map(|tool| {
                        tool.approval_id = Some(approval_id.clone());
                        tool.tool_name.clone()
                    })
                    .unwrap_or_default();
                self.approvals.push(ToolApprovalMetadata {
                    approval_id: approval_id.clone(),
                    tool_call_id: tool_call_id.clone(),
                    tool_name,
                    status: ToolApprovalStatus::Pending,
                    reason: reason.clone(),
                    decided_by: None,
                });
            }
            UiMessageChunk::ToolApprovalResponse {
                approval_id,
                approved,
                reason,
            } => {
                if let Some(meta) = self
                    .approvals
                    .iter_mut()
                    .find(|item| item.approval_id == *approval_id)
                {
                    meta.status = if *approved {
                        ToolApprovalStatus::Approved
                    } else {
                        ToolApprovalStatus::Denied
                    };
                    if reason.is_some() {
                        meta.reason = reason.clone();
                    }
                }
                for tool in self.tools.values_mut() {
                    if tool.approval_id.as_deref() == Some(approval_id.as_str()) {
                        tool.approval_decision = Some((*approved, reason.clone()));
                    }
                }
            }
            UiMessageChunk::ToolOutputAvailable {
                tool_call_id,
                output,
                ..
            } => {
                if let Some(tool) = self.tools.get_mut(tool_call_id) {
                    tool.output = Some(output.clone());
                }
            }
            UiMessageChunk::ToolOutputError {
                tool_call_id,
                error_text,
            } => {
                if let Some(tool) = self.tools.get_mut(tool_call_id) {
                    tool.error_text = Some(error_text.clone());
                }
            }
            UiMessageChunk::ToolOutputDenied { tool_call_id } => {
                if let Some(tool) = self.tools.get_mut(tool_call_id) {
                    tool.denied = true;
                }
            }
            UiMessageChunk::Error { error_text } => {
                self.error_text = Some(error_text.clone());
            }
            UiMessageChunk::Abort { reason } => {
                self.aborted = true;
                self.abort_reason = reason.clone();
            }
            UiMessageChunk::Finish { finish_reason, .. } => {
                self.finish_reason = finish_reason.clone();
            }
            _ => {}
        }
    }

    /// Builds Vercel AI SDK compatible UIMessage `parts` JSON array ready to persist in
    /// `chat_messages.parts`, preserving original streaming part order.
    #[must_use]
    pub fn to_ui_parts(&self) -> Vec<Value> {
        let mut parts = Vec::new();
        for part_ref in &self.part_order {
            match part_ref {
                AccumulatedPartRef::Reasoning(id) => {
                    if let Some(text) = self.reasoning_buffers.get(id)
                        && !text.is_empty()
                    {
                        let state = if self.closed_reasoning.contains(id) {
                            "done"
                        } else {
                            "streaming"
                        };
                        parts.push(json!({
                            "type": "reasoning",
                            "text": text,
                            "state": state,
                        }));
                    }
                }
                AccumulatedPartRef::Tool(id) => {
                    if let Some(tool) = self.tools.get(id) {
                        let state = if tool.denied {
                            "output-denied"
                        } else if tool.error_text.is_some() {
                            "output-error"
                        } else if tool.output.is_some() {
                            "output-available"
                        } else if tool.approval_decision.is_some() {
                            "approval-responded"
                        } else if tool.approval_id.is_some() {
                            "approval-requested"
                        } else {
                            "input-available"
                        };
                        let mut part = json!({
                            "type": format!("tool-{}", tool.tool_name),
                            "toolCallId": tool.tool_call_id,
                            "toolName": tool.tool_name,
                            "state": state,
                            "input": tool.input,
                        });
                        if let Some(output) = &tool.output {
                            part["output"] = output.clone();
                        }
                        if let Some(error_text) = &tool.error_text {
                            part["errorText"] = json!(error_text);
                        }
                        if let Some(approval_id) = &tool.approval_id {
                            let mut approval = json!({ "id": approval_id });
                            if let Some((approved, reason)) = &tool.approval_decision {
                                approval["approved"] = json!(approved);
                                if let Some(r) = reason {
                                    approval["reason"] = json!(r);
                                }
                            }
                            part["approval"] = approval;
                        }
                        parts.push(part);
                    }
                }
                AccumulatedPartRef::Text(id) => {
                    if let Some(text) = self.text_buffers.get(id)
                        && !text.is_empty()
                    {
                        parts.push(json!({
                            "type": "text",
                            "text": text,
                        }));
                    }
                }
            }
        }
        parts
    }

    /// Returns accumulated destructive-tool approval metadata entries, if any.
    #[must_use]
    pub fn approvals(&self) -> &[ToolApprovalMetadata] {
        &self.approvals
    }

    /// Returns `true` when the stream emitted a terminal [`UiMessageChunk::Error`].
    #[must_use]
    pub const fn has_error(&self) -> bool {
        self.error_text.is_some()
    }

    /// Returns `true` when the stream emitted a terminal [`UiMessageChunk::Abort`].
    #[must_use]
    pub const fn is_aborted(&self) -> bool {
        self.aborted
    }

    /// Returns `true` when the stream finished cleanly without error or abort and all opened
    /// reasoning and text parts received matching end events.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.finish_reason.is_some()
            && !self.has_error()
            && !self.aborted
            && self.finish_reason.as_deref() != Some("error")
            && self
                .reasoning_buffers
                .keys()
                .all(|id| self.closed_reasoning.contains(id))
            && self
                .text_buffers
                .keys()
                .all(|id| self.closed_text.contains(id))
    }

    /// Returns the number of steps started and finished during this stream.
    #[must_use]
    pub const fn step_counts(&self) -> (usize, usize) {
        (self.step_count, self.completed_steps)
    }
}
