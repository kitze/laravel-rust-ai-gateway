use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::sync::Arc;

use futures_util::future::BoxFuture;

use crate::catalog::{AiProviderId, IntelligenceLevel, find_model, resolve_intelligence_for_model};
use crate::config::AiGatewayConfig;
use crate::error::AiGatewayError;

/// Async key resolver trait enabling seamless BYOK integration (e.g. with
/// `laravel-rust-user-secrets::UserSecretsStore`) plus environment fallbacks.
pub trait ProviderKeyResolver: Send + Sync + 'static {
    /// Resolves an API key for `(user_id, provider)`. Return `Ok(None)` when no key is available
    /// so chained resolvers can fall back cleanly.
    fn resolve_key<'a>(
        &'a self,
        user_id: Option<&'a str>,
        provider: AiProviderId,
    ) -> BoxFuture<'a, Result<Option<String>, AiGatewayError>>;
}

/// Resolves provider keys from [`AiGatewayConfig`] environment variables (`OPENAI_API_KEY`, etc.).
#[derive(Debug, Clone)]
pub struct EnvProviderKeyResolver {
    config: AiGatewayConfig,
}

impl EnvProviderKeyResolver {
    #[must_use]
    pub fn new(config: AiGatewayConfig) -> Self {
        Self { config }
    }
}

impl ProviderKeyResolver for EnvProviderKeyResolver {
    fn resolve_key<'a>(
        &'a self,
        _user_id: Option<&'a str>,
        provider: AiProviderId,
    ) -> BoxFuture<'a, Result<Option<String>, AiGatewayError>> {
        let key = self.config.env_api_key(provider).map(ToOwned::to_owned);
        Box::pin(async move { Ok(key) })
    }
}

/// Static in-memory key resolver (useful for tests or preloaded per-request BYOK maps).
#[derive(Clone, Default)]
pub struct StaticProviderKeyResolver {
    keys: BTreeMap<AiProviderId, String>,
}

impl fmt::Debug for StaticProviderKeyResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let providers: Vec<AiProviderId> = self.keys.keys().copied().collect();
        f.debug_struct("StaticProviderKeyResolver")
            .field("configured_providers", &providers)
            .finish()
    }
}

impl StaticProviderKeyResolver {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_key(mut self, provider: AiProviderId, key: impl Into<String>) -> Self {
        let trimmed = key.into().trim().to_owned();
        if !trimmed.is_empty() {
            self.keys.insert(provider, trimmed);
        }
        self
    }

    #[must_use]
    pub fn from_map(keys: BTreeMap<AiProviderId, String>) -> Self {
        let filtered = keys
            .into_iter()
            .filter_map(|(k, v)| {
                let trimmed = v.trim().to_owned();
                (!trimmed.is_empty()).then_some((k, trimmed))
            })
            .collect();
        Self { keys: filtered }
    }
}

impl ProviderKeyResolver for StaticProviderKeyResolver {
    fn resolve_key<'a>(
        &'a self,
        _user_id: Option<&'a str>,
        provider: AiProviderId,
    ) -> BoxFuture<'a, Result<Option<String>, AiGatewayError>> {
        let key = self.keys.get(&provider).cloned();
        Box::pin(async move { Ok(key) })
    }
}

/// Chains a primary resolver (typically BYOK `UserSecretsStore`) with a fallback resolver
/// (typically [`EnvProviderKeyResolver`]).
pub struct ChainedProviderKeyResolver {
    primary: Arc<dyn ProviderKeyResolver>,
    fallback: Arc<dyn ProviderKeyResolver>,
}

impl fmt::Debug for ChainedProviderKeyResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChainedProviderKeyResolver")
            .finish_non_exhaustive()
    }
}

impl ChainedProviderKeyResolver {
    /// Creates a resolver that checks `primary` first and falls back to `fallback` when `primary`
    /// returns `Ok(None)`.
    #[must_use]
    pub fn new(primary: impl ProviderKeyResolver, fallback: impl ProviderKeyResolver) -> Self {
        Self {
            primary: Arc::new(primary),
            fallback: Arc::new(fallback),
        }
    }
}

impl ProviderKeyResolver for ChainedProviderKeyResolver {
    fn resolve_key<'a>(
        &'a self,
        user_id: Option<&'a str>,
        provider: AiProviderId,
    ) -> BoxFuture<'a, Result<Option<String>, AiGatewayError>> {
        Box::pin(async move {
            if let Some(key) = self.primary.resolve_key(user_id, provider).await? {
                let trimmed = key.trim();
                if !trimmed.is_empty() {
                    return Ok(Some(trimmed.to_owned()));
                }
            }
            self.fallback.resolve_key(user_id, provider).await
        })
    }
}

/// Closure-backed [`ProviderKeyResolver`] adapter, making it effortless to wire in
/// `laravel-rust-user-secrets::UserSecretsStore` (or any custom async secret source).
pub struct FnProviderKeyResolver<F> {
    resolver: F,
}

impl<F> fmt::Debug for FnProviderKeyResolver<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FnProviderKeyResolver")
            .finish_non_exhaustive()
    }
}

impl<F, Fut> FnProviderKeyResolver<F>
where
    F: Fn(Option<String>, AiProviderId) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Option<String>, AiGatewayError>> + Send + 'static,
{
    /// Wraps an async closure `(user_id, provider) -> Result<Option<String>, AiGatewayError>`.
    #[must_use]
    pub fn new(resolver: F) -> Self {
        Self { resolver }
    }
}

impl<F, Fut> ProviderKeyResolver for FnProviderKeyResolver<F>
where
    F: Fn(Option<String>, AiProviderId) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Option<String>, AiGatewayError>> + Send + 'static,
{
    fn resolve_key<'a>(
        &'a self,
        user_id: Option<&'a str>,
        provider: AiProviderId,
    ) -> BoxFuture<'a, Result<Option<String>, AiGatewayError>> {
        let user_owned = user_id.map(ToOwned::to_owned);
        Box::pin((self.resolver)(user_owned, provider))
    }
}

/// Fully resolved provider, model, clamped intelligence level, and API key ready for execution.
///
/// `Debug` intentionally redacts `api_key`.
#[derive(Clone, PartialEq, Eq)]
pub struct ResolvedProvider {
    pub provider: AiProviderId,
    pub model_id: String,
    pub intelligence: IntelligenceLevel,
    pub api_key: String,
}

impl fmt::Debug for ResolvedProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedProvider")
            .field("provider", &self.provider)
            .field("model_id", &self.model_id)
            .field("intelligence", &self.intelligence)
            .field("api_key", &"[REDACTED]")
            .finish()
    }
}

/// Optional user/chat selection hints passed to [`resolve_provider`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProviderSelection {
    pub provider: Option<AiProviderId>,
    pub model_id: Option<String>,
    pub intelligence: IntelligenceLevel,
}

/// Resolves an active [`ResolvedProvider`] using `resolver` and `config`.
///
/// Matches ZTS `resolveUserAiProvider`:
/// - When `selection.provider` is set, requires a key for that provider (otherwise returns
///   [`AiGatewayError::MissingApiKey`]).
/// - When `selection.provider` is `None`, checks `config.default_provider` first (if set), then
///   walks [`AiProviderId::ALL`] in priority order, picking the first provider with an API key.
/// - Clamps `selection.intelligence` to levels supported by the chosen model.
pub async fn resolve_provider(
    resolver: &dyn ProviderKeyResolver,
    config: &AiGatewayConfig,
    user_id: Option<&str>,
    selection: &ProviderSelection,
) -> Result<ResolvedProvider, AiGatewayError> {
    if let Some(provider) = selection.provider {
        let api_key = resolver
            .resolve_key(user_id, provider)
            .await?
            .map(|k| k.trim().to_owned())
            .filter(|k| !k.is_empty())
            .ok_or_else(|| AiGatewayError::MissingApiKey(provider.as_str().to_owned()))?;

        let model_id = selection
            .model_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| config.default_model(provider));
        let intelligence =
            resolve_intelligence_for_model(provider, &model_id, selection.intelligence);

        return Ok(ResolvedProvider {
            provider,
            model_id,
            intelligence,
            api_key,
        });
    }

    let mut search_order: Vec<AiProviderId> = Vec::with_capacity(AiProviderId::ALL.len());
    if let Some(preferred) = config
        .default_provider
        .as_deref()
        .and_then(|p| p.parse::<AiProviderId>().ok())
    {
        search_order.push(preferred);
    }
    for provider in AiProviderId::ALL {
        if !search_order.contains(&provider) {
            search_order.push(provider);
        }
    }

    for provider in search_order {
        if let Some(api_key) = resolver
            .resolve_key(user_id, provider)
            .await?
            .map(|k| k.trim().to_owned())
            .filter(|k| !k.is_empty())
        {
            let model_id = selection
                .model_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .filter(|candidate| {
                    // When auto-selecting a provider, do not send a curated model that explicitly
                    // belongs to a different provider (e.g. sending "gpt-5.4" to Anthropic).
                    find_model(provider, candidate).is_some()
                        || !AiProviderId::ALL
                            .iter()
                            .any(|&other| other != provider && find_model(other, candidate).is_some())
                })
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| config.default_model(provider));
            let intelligence =
                resolve_intelligence_for_model(provider, &model_id, selection.intelligence);
            return Ok(ResolvedProvider {
                provider,
                model_id,
                intelligence,
                api_key,
            });
        }
    }

    Err(AiGatewayError::NoProviderConfigured)
}

/// Lists every provider for which `resolver` currently resolves a non-empty API key.
pub async fn list_configured_providers(
    resolver: &dyn ProviderKeyResolver,
    user_id: Option<&str>,
) -> Result<Vec<AiProviderId>, AiGatewayError> {
    let mut configured = Vec::new();
    for provider in AiProviderId::ALL {
        if let Some(key) = resolver.resolve_key(user_id, provider).await?
            && !key.trim().is_empty()
        {
            configured.push(provider);
        }
    }
    Ok(configured)
}
