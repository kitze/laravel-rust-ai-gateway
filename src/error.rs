use laravel::errors::Status;

/// Errors returned by [`crate::AiGatewayClient`], [`crate::ProviderKeyResolver`], and
/// [`crate::ChatRepository`].
#[derive(Debug, thiserror::Error, Status)]
#[non_exhaustive]
pub enum AiGatewayError {
    /// Requested provider is unknown or disabled.
    #[error("Unsupported AI provider: {0}")]
    #[status(400)]
    UnsupportedProvider(String),

    /// No API key was found for the requested provider (neither BYOK nor environment fallback).
    #[error("AI provider `{0}` is missing an API key. Configure it in Settings or environment.")]
    #[status(400)]
    MissingApiKey(String),

    /// No AI provider is configured at all.
    #[error("No AI provider is configured. Enable a provider and add an API key in Settings.")]
    #[status(400)]
    NoProviderConfigured,

    /// Invalid input parameters (empty message, invalid ID, invalid role, etc.).
    #[error("Invalid AI gateway request: {0}")]
    #[status(422)]
    InvalidRequest(String),

    /// Chat, folder, or message not found (or not owned by the authenticated user).
    #[error("{0} not found.")]
    #[status(404)]
    NotFound(String),

    /// Upstream HTTP transport error.
    #[error("AI provider transport error: {0}")]
    #[status(502)]
    Http(String),

    /// Upstream provider returned a non-2xx status code or unparseable response.
    #[error("AI provider `{provider}` error (HTTP {status_code}): {message}")]
    #[status(502)]
    ProviderApi {
        provider: String,
        status_code: u16,
        message: String,
    },

    /// Key resolver backend failure (e.g. secret vault decryption or DB failure).
    #[error("Failed to resolve AI provider key: {0}")]
    #[status(500)]
    KeyResolver(String),
}
