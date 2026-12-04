#![forbid(unsafe_code)]
//! Multi-provider AI gateway for Laravel for Rust.
//!
//! Provides:
//! - Curated model catalog for `OpenAI`, `Anthropic`, `Gemini`, `Mistral`, and `Groq`.
//! - Normalized [`IntelligenceLevel`] mapping cleanly to OpenAI `reasoning_effort`, Anthropic
//!   `thinking.budget_tokens`, and Gemini `thinkingConfig`.
//! - [`ProviderKeyResolver`] trait for seamless BYOK integration with `laravel-rust-user-secrets`
//!   plus environment fallbacks.
//! - Unified async chat completion & streaming [`AiGatewayClient`] + Vercel AI SDK UIMessage SSE
//!   formatter (`x-vercel-ai-ui-message-stream: v1`) so React `useChat` works out of the box.
//! - SQL migrations & [`ChatRepository`] for `chat_folders`, `chats`, and `chat_messages` with
//!   strict user ownership enforcement and destructive-tool approval metadata.

pub mod catalog;
pub mod client;
pub mod config;
pub mod error;
pub mod models;
pub mod repository;
pub mod resolver;
pub mod sse;

use laravel::config::{Config, Env};
use laravel::container::Registrar;
use laravel::foundation::ServiceProvider;

pub use crate::catalog::{
    AiCapability, AiProviderId, IntelligenceLevel, ProviderCatalogEntry, ProviderModelDefinition,
    ProviderModelGroup, ProviderThinkingOptions, default_model_for_provider, find_model,
    format_composer_model_label, full_catalog, grouped_models_for_provider,
    intelligence_levels_for_model, model_short_label, models_for_provider,
    provider_options_for_intelligence, resolve_intelligence_for_model,
};
pub use crate::client::{
    AiGatewayClient, ChatCompletionMessage, ChatCompletionRequest, ChatCompletionResponse,
    ChatRole, StreamDelta, TokenUsage, ToolCall, ToolDefinition, build_provider_payload,
};
pub use crate::config::{AiGatewayConfig, DEFAULT_AI_TIMEOUT_SECS};
pub use crate::error::AiGatewayError;
pub use crate::models::{Chat, ChatFolder, ChatMessage, ToolApprovalMetadata, ToolApprovalStatus};
pub use crate::repository::{
    ChatRepository, CreateChat, DEFAULT_CHAT_TITLE, UpsertChatMessage, derive_chat_title,
    extract_text_from_parts,
};
pub use crate::resolver::{
    ChainedProviderKeyResolver, EnvProviderKeyResolver, FnProviderKeyResolver, ProviderKeyResolver,
    ProviderSelection, ResolvedProvider, StaticProviderKeyResolver, list_configured_providers,
    resolve_provider,
};
pub use crate::sse::{
    UI_MESSAGE_STREAM_DONE_FRAME, UI_MESSAGE_STREAM_DONE_PAYLOAD, UI_MESSAGE_STREAM_HEADER,
    UI_MESSAGE_STREAM_VERSION, UiMessageAccumulator, UiMessageChunk, format_ui_message_sse_stream,
    into_fallible_ui_message_event_stream, into_ui_message_event_stream,
};

laravel::db::migrations!(fn migrations = "database/migrations");

/// Registers AI chat migrations, [`AiGatewayClient`], [`EnvProviderKeyResolver`], and
/// [`ChatRepository`] singletons.
pub struct AiGatewayServiceProvider;

impl ServiceProvider for AiGatewayServiceProvider {
    fn config(&self, config: &mut Config, env: &Env) {
        config.discover(env!("CARGO_CRATE_NAME"), env);
    }

    fn register(&self, app: &mut Registrar) {
        app.migrations().add(migrations());

        app.singleton(async |app| {
            let cfg = app.config().section::<AiGatewayConfig>().clone();
            Ok(AiGatewayClient::new(cfg))
        });

        app.singleton(async |app| {
            let cfg = app.config().section::<AiGatewayConfig>().clone();
            Ok(EnvProviderKeyResolver::new(cfg))
        });

        app.singleton(async |_| Ok(ChatRepository::new()));
    }
}
