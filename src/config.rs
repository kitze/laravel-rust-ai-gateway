use std::fmt;
use std::time::Duration;

use laravel::config::Section;

use crate::catalog::{AiProviderId, default_model_for_provider};

/// Default per-request / stream idle timeout in seconds.
pub const DEFAULT_AI_TIMEOUT_SECS: u64 = 120;

/// Environment-backed configuration for `laravel-rust-ai-gateway`.
///
/// Server-level provider API keys serve as fallbacks when a user has no BYOK key configured.
/// Custom base URLs let apps route through gateways, proxies, or local test servers.
#[derive(Clone, Section)]
#[non_exhaustive]
pub struct AiGatewayConfig {
    /// Fallback OpenAI API key (`OPENAI_API_KEY`).
    #[env("OPENAI_API_KEY")]
    pub openai_api_key: Option<String>,

    /// Fallback Anthropic API key (`ANTHROPIC_API_KEY`).
    #[env("ANTHROPIC_API_KEY")]
    pub anthropic_api_key: Option<String>,

    /// Fallback Google Gemini API key (`GEMINI_API_KEY`).
    #[env("GEMINI_API_KEY")]
    pub gemini_api_key: Option<String>,

    /// Alternate Vercel AI SDK Google Gemini key env (`GOOGLE_GENERATIVE_AI_API_KEY`).
    #[env("GOOGLE_GENERATIVE_AI_API_KEY")]
    pub google_generative_ai_api_key: Option<String>,

    /// Fallback Mistral API key (`MISTRAL_API_KEY`).
    #[env("MISTRAL_API_KEY")]
    pub mistral_api_key: Option<String>,

    /// Fallback Groq API key (`GROQ_API_KEY`).
    #[env("GROQ_API_KEY")]
    pub groq_api_key: Option<String>,

    /// Optional OpenAI-compatible base URL override (default: `https://api.openai.com/v1`).
    #[env("OPENAI_BASE_URL")]
    pub openai_base_url: Option<String>,

    /// Optional Anthropic base URL override (default: `https://api.anthropic.com/v1`).
    #[env("ANTHROPIC_BASE_URL")]
    pub anthropic_base_url: Option<String>,

    /// Optional Gemini base URL override.
    #[env("GEMINI_BASE_URL")]
    pub gemini_base_url: Option<String>,

    /// Optional Mistral base URL override (default: `https://api.mistral.ai/v1`).
    #[env("MISTRAL_BASE_URL")]
    pub mistral_base_url: Option<String>,

    /// Optional Groq base URL override (default: `https://api.groq.com/openai/v1`).
    #[env("GROQ_BASE_URL")]
    pub groq_base_url: Option<String>,

    /// Optional preferred default provider (`openai`, `anthropic`, `gemini`, `mistral`, `groq`).
    #[env("AI_DEFAULT_PROVIDER")]
    pub default_provider: Option<String>,

    /// Optional preferred default model ID.
    #[env("AI_DEFAULT_MODEL")]
    pub default_model: Option<String>,

    /// Request and stream chunk idle timeout in seconds (default: `120`).
    #[env("AI_GATEWAY_TIMEOUT_SECS", default = 120)]
    pub timeout_secs: u64,
}

impl AiGatewayConfig {
    /// Returns the configured environment fallback API key for `provider`, if present and non-empty.
    #[must_use]
    pub fn env_api_key(&self, provider: AiProviderId) -> Option<&str> {
        let candidate = match provider {
            AiProviderId::OpenAi => self.openai_api_key.as_deref(),
            AiProviderId::Anthropic => self.anthropic_api_key.as_deref(),
            AiProviderId::Gemini => self
                .gemini_api_key
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .or(self.google_generative_ai_api_key.as_deref()),
            AiProviderId::Mistral => self.mistral_api_key.as_deref(),
            AiProviderId::Groq => self.groq_api_key.as_deref(),
        };
        candidate.map(str::trim).filter(|s| !s.is_empty())
    }

    /// Returns the base URL for `provider` (without trailing slash).
    #[must_use]
    pub fn base_url(&self, provider: AiProviderId) -> String {
        let override_url = match provider {
            AiProviderId::OpenAi => self.openai_base_url.as_deref(),
            AiProviderId::Anthropic => self.anthropic_base_url.as_deref(),
            AiProviderId::Gemini => self.gemini_base_url.as_deref(),
            AiProviderId::Mistral => self.mistral_base_url.as_deref(),
            AiProviderId::Groq => self.groq_base_url.as_deref(),
        };

        override_url
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| provider.default_base_url())
            .trim_end_matches('/')
            .to_owned()
    }

    /// Returns the default model ID for `provider`, honoring `AI_DEFAULT_MODEL` when matching the
    /// default provider.
    #[must_use]
    pub fn default_model(&self, provider: AiProviderId) -> String {
        if let Some(configured_default) = self
            .default_provider
            .as_deref()
            .and_then(|p| p.parse::<AiProviderId>().ok())
            && configured_default == provider
            && let Some(model) = self
                .default_model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            return model.to_owned();
        }
        default_model_for_provider(provider).to_owned()
    }

    /// Returns the configured request / stream idle timeout.
    #[must_use]
    pub fn timeout(&self) -> Duration {
        Duration::from_secs(self.timeout_secs.max(1))
    }
}

impl fmt::Debug for AiGatewayConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AiGatewayConfig")
            .field("openai_api_key", &redact_opt(&self.openai_api_key))
            .field("anthropic_api_key", &redact_opt(&self.anthropic_api_key))
            .field("gemini_api_key", &redact_opt(&self.gemini_api_key))
            .field(
                "google_generative_ai_api_key",
                &redact_opt(&self.google_generative_ai_api_key),
            )
            .field("mistral_api_key", &redact_opt(&self.mistral_api_key))
            .field("groq_api_key", &redact_opt(&self.groq_api_key))
            .field("openai_base_url", &self.openai_base_url)
            .field("anthropic_base_url", &self.anthropic_base_url)
            .field("gemini_base_url", &self.gemini_base_url)
            .field("mistral_base_url", &self.mistral_base_url)
            .field("groq_base_url", &self.groq_base_url)
            .field("default_provider", &self.default_provider)
            .field("default_model", &self.default_model)
            .field("timeout_secs", &self.timeout_secs)
            .finish()
    }
}

fn redact_opt(value: &Option<String>) -> Option<&'static str> {
    value
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|_| "[REDACTED]")
}
