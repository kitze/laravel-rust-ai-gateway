use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Supported AI model providers in the curated catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AiProviderId {
    OpenAi,
    Anthropic,
    Gemini,
    Mistral,
    Groq,
}

impl AiProviderId {
    /// Canonical provider priority order when auto-selecting an available provider.
    pub const ALL: [Self; 5] = [
        Self::OpenAi,
        Self::Anthropic,
        Self::Gemini,
        Self::Mistral,
        Self::Groq,
    ];

    /// Canonical lowercase identifier (`"openai"`, `"anthropic"`, `"gemini"`, `"mistral"`, `"groq"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
            Self::Gemini => "gemini",
            Self::Mistral => "mistral",
            Self::Groq => "groq",
        }
    }

    /// Human-readable display name.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::OpenAi => "OpenAI",
            Self::Anthropic => "Anthropic",
            Self::Gemini => "Google Gemini",
            Self::Mistral => "Mistral AI",
            Self::Groq => "Groq",
        }
    }

    /// Canonical `UserSecret.kind` key for BYOK integration with `laravel-rust-user-secrets`.
    #[must_use]
    pub fn secret_kind(self) -> String {
        format!("ai-provider:{}", self.as_str())
    }

    /// Optional legacy ZTS `UserSecret.kind` alias (ZTS stored Groq Llama keys under `ai-provider:llama`).
    #[must_use]
    pub const fn legacy_secret_kind(self) -> Option<&'static str> {
        match self {
            Self::Groq => Some("ai-provider:llama"),
            _ => None,
        }
    }

    /// Primary environment variable holding the server fallback API key.
    #[must_use]
    pub const fn env_var_name(self) -> &'static str {
        match self {
            Self::OpenAi => "OPENAI_API_KEY",
            Self::Anthropic => "ANTHROPIC_API_KEY",
            Self::Gemini => "GEMINI_API_KEY",
            Self::Mistral => "MISTRAL_API_KEY",
            Self::Groq => "GROQ_API_KEY",
        }
    }

    /// Default upstream REST API base URL (without trailing slash).
    #[must_use]
    pub const fn default_base_url(self) -> &'static str {
        match self {
            Self::OpenAi => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com/v1",
            Self::Gemini => "https://generativelanguage.googleapis.com/v1beta",
            Self::Mistral => "https://api.mistral.ai/v1",
            Self::Groq => "https://api.groq.com/openai/v1",
        }
    }

    /// High-level capabilities supported by this provider.
    #[must_use]
    pub const fn capabilities(self) -> &'static [AiCapability] {
        match self {
            Self::OpenAi => &[
                AiCapability::ImageInput,
                AiCapability::ImageGeneration,
                AiCapability::ObjectGeneration,
                AiCapability::ToolUsage,
                AiCapability::ToolStreaming,
                AiCapability::CodeGeneration,
                AiCapability::FunctionCalling,
                AiCapability::VisionAnalysis,
                AiCapability::Reasoning,
            ],
            Self::Anthropic => &[
                AiCapability::ImageInput,
                AiCapability::ObjectGeneration,
                AiCapability::ToolUsage,
                AiCapability::ToolStreaming,
                AiCapability::CodeGeneration,
                AiCapability::FunctionCalling,
                AiCapability::VisionAnalysis,
                AiCapability::Reasoning,
            ],
            Self::Gemini => &[
                AiCapability::ImageInput,
                AiCapability::ImageGeneration,
                AiCapability::ObjectGeneration,
                AiCapability::ToolUsage,
                AiCapability::ToolStreaming,
                AiCapability::VisionAnalysis,
                AiCapability::Reasoning,
            ],
            Self::Mistral => &[
                AiCapability::ObjectGeneration,
                AiCapability::ToolUsage,
                AiCapability::ToolStreaming,
                AiCapability::CodeGeneration,
                AiCapability::FunctionCalling,
            ],
            Self::Groq => &[
                AiCapability::ObjectGeneration,
                AiCapability::ToolUsage,
                AiCapability::ToolStreaming,
                AiCapability::CodeGeneration,
                AiCapability::FunctionCalling,
            ],
        }
    }
}

impl fmt::Display for AiProviderId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AiProviderId {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "openai" => Ok(Self::OpenAi),
            "anthropic" => Ok(Self::Anthropic),
            "gemini" | "google" => Ok(Self::Gemini),
            "mistral" => Ok(Self::Mistral),
            "groq" | "llama" => Ok(Self::Groq),
            other => Err(format!("unsupported AI provider `{other}`")),
        }
    }
}

/// Capabilities exposed by providers and models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AiCapability {
    ImageInput,
    ImageGeneration,
    ObjectGeneration,
    ToolUsage,
    ToolStreaming,
    CodeGeneration,
    FunctionCalling,
    VisionAnalysis,
    Reasoning,
}

/// Normalized reasoning / thinking intensity level across OpenAI, Anthropic, and Gemini.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IntelligenceLevel {
    #[default]
    Standard,
    Low,
    Medium,
    High,
}

impl IntelligenceLevel {
    /// Canonical lowercase identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    /// Standard display label (`"Standard"`, `"Low"`, `"Medium"`, `"High"`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
        }
    }

    /// Compact chat composer label matching ZTS (`"Standard"`, `"Low"`, `"High"`, `"Extra High"`).
    #[must_use]
    pub const fn composer_label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::Low => "Low",
            Self::Medium => "High",
            Self::High => "Extra High",
        }
    }

    /// Token budget used for Anthropic `thinking.budget_tokens` and Gemini `thinkingConfig.thinkingBudget`.
    #[must_use]
    pub const fn thinking_budget_tokens(self) -> u32 {
        match self {
            Self::Standard => 0,
            Self::Low => 2_000,
            Self::Medium => 6_000,
            Self::High => 12_000,
        }
    }
}

impl fmt::Display for IntelligenceLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for IntelligenceLevel {
    type Err = String;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "standard" => Ok(Self::Standard),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            other => Err(format!("invalid intelligence level `{other}`")),
        }
    }
}

/// Curated model metadata entry serialized cleanly for Inertia / React model pickers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderModelDefinition {
    pub id: String,
    pub label: String,
    pub group: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub supports_thinking: bool,
    pub intelligence_levels: Vec<IntelligenceLevel>,
}

/// Models grouped by tier (`"Flagship"`, `"Fast"`, `"Reasoning"`, `"Legacy"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderModelGroup {
    pub label: String,
    pub models: Vec<ProviderModelDefinition>,
}

/// Provider metadata + default model + curated models for UI hydration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderCatalogEntry {
    pub id: AiProviderId,
    pub name: String,
    pub default_model_id: String,
    pub capabilities: Vec<AiCapability>,
    pub models: Vec<ProviderModelDefinition>,
}

/// Provider-specific wire options produced from a normalized [`IntelligenceLevel`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "provider", rename_all = "lowercase")]
pub enum ProviderThinkingOptions {
    /// OpenAI reasoning parameters (`reasoning_effort` + `reasoning.summary = "auto"`).
    OpenAi {
        reasoning_effort: IntelligenceLevel,
        reasoning_summary: String,
    },
    /// Anthropic extended thinking parameters (`thinking: { type: "enabled", budget_tokens }`).
    Anthropic { budget_tokens: u32 },
    /// Google Gemini thinking config (`thinkingConfig: { includeThoughts: true, thinkingBudget }`).
    Gemini {
        thinking_budget: u32,
        include_thoughts: bool,
    },
}

impl ProviderThinkingOptions {
    /// Serializes into the provider-native JSON snippet attached to upstream Chat Completions /
    /// Messages / GenerateContent API payloads (matching [`crate::build_provider_payload`]).
    #[must_use]
    pub fn to_provider_json(&self) -> Value {
        match self {
            Self::OpenAi {
                reasoning_effort, ..
            } => json!({
                "reasoning_effort": reasoning_effort.as_str(),
            }),
            Self::Anthropic { budget_tokens } => json!({
                "thinking": {
                    "type": "enabled",
                    "budget_tokens": budget_tokens,
                }
            }),
            Self::Gemini {
                thinking_budget,
                include_thoughts,
            } => json!({
                "thinkingConfig": {
                    "includeThoughts": include_thoughts,
                    "thinkingBudget": thinking_budget,
                }
            }),
        }
    }

    /// Serializes into the OpenAI Responses API JSON snippet when targeting `/responses` rather
    /// than `/chat/completions` (falls back to [`Self::to_provider_json`] for other providers).
    #[must_use]
    pub fn to_responses_api_json(&self) -> Value {
        match self {
            Self::OpenAi {
                reasoning_effort,
                reasoning_summary,
            } => json!({
                "reasoning": {
                    "effort": reasoning_effort.as_str(),
                    "summary": reasoning_summary,
                }
            }),
            other => other.to_provider_json(),
        }
    }
}

/// Maps `(provider, model_id, intelligence)` to provider-native reasoning/thinking options,
/// matching ZTS `packages/ai/src/provider-options.ts`.
#[must_use]
pub fn provider_options_for_intelligence(
    provider: AiProviderId,
    model_id: &str,
    intelligence: IntelligenceLevel,
) -> Option<ProviderThinkingOptions> {
    if intelligence == IntelligenceLevel::Standard {
        return None;
    }

    match provider {
        AiProviderId::OpenAi => {
            if let Some(model) = find_model(provider, model_id)
                && !model.supports_thinking
            {
                return None;
            }
            // Non-reasoning OpenAI models (e.g. gpt-4.1, gpt-4o) reject `reasoning_effort`.
            let supports_reasoning = model_id.starts_with('o') || model_id.starts_with("gpt-5");
            if !supports_reasoning {
                return None;
            }
            Some(ProviderThinkingOptions::OpenAi {
                reasoning_effort: intelligence,
                reasoning_summary: "auto".to_owned(),
            })
        }
        AiProviderId::Anthropic => {
            if let Some(model) = find_model(provider, model_id)
                && !model.supports_thinking
            {
                return None;
            }
            let budget = intelligence.thinking_budget_tokens();
            (budget > 0).then_some(ProviderThinkingOptions::Anthropic {
                budget_tokens: budget,
            })
        }
        AiProviderId::Gemini => {
            if let Some(model) = find_model(provider, model_id)
                && !model.supports_thinking
            {
                return None;
            }
            let budget = intelligence.thinking_budget_tokens();
            (budget > 0).then_some(ProviderThinkingOptions::Gemini {
                thinking_budget: budget,
                include_thoughts: true,
            })
        }
        AiProviderId::Mistral | AiProviderId::Groq => None,
    }
}

/// Returns the default curated model ID for `provider`.
#[must_use]
pub const fn default_model_for_provider(provider: AiProviderId) -> &'static str {
    match provider {
        AiProviderId::OpenAi => "gpt-5.4",
        AiProviderId::Anthropic => "claude-sonnet-4-20250514",
        AiProviderId::Gemini => "gemini-2.5-flash-preview-05-20",
        AiProviderId::Mistral => "mistral-small-latest",
        AiProviderId::Groq => "llama-3.3-70b-versatile",
    }
}

fn def(
    group: &str,
    id: &str,
    label: &str,
    supports_thinking: bool,
    levels: &[IntelligenceLevel],
) -> ProviderModelDefinition {
    ProviderModelDefinition {
        id: id.to_owned(),
        label: label.to_owned(),
        group: group.to_owned(),
        description: None,
        supports_thinking,
        intelligence_levels: levels.to_vec(),
    }
}

/// Returns the curated model list for `provider`, grounded in ZTS `model-catalog-data.ts`.
#[must_use]
pub fn models_for_provider(provider: AiProviderId) -> Vec<ProviderModelDefinition> {
    use IntelligenceLevel::{High, Low, Medium, Standard};

    match provider {
        AiProviderId::OpenAi => vec![
            def(
                "Flagship",
                "gpt-5.5",
                "GPT-5.5",
                true,
                &[Standard, Medium, High],
            ),
            def(
                "Flagship",
                "gpt-5.4",
                "GPT-5.4",
                true,
                &[Standard, Medium, High],
            ),
            def(
                "Fast",
                "gpt-5.4-mini",
                "GPT-5.4 Mini",
                true,
                &[Standard, Low, Medium],
            ),
            def("Fast", "gpt-5.4-nano", "GPT-5.4 Nano", false, &[Standard]),
            def("Fast", "gpt-4.1-mini", "GPT-4.1 Mini", false, &[Standard]),
            def("Reasoning", "o3", "o3", true, &[Low, Medium, High]),
            def(
                "Reasoning",
                "o4-mini",
                "o4-mini",
                true,
                &[Low, Medium, High],
            ),
            def(
                "Reasoning",
                "o3-mini",
                "o3-mini",
                true,
                &[Low, Medium, High],
            ),
            def("Legacy", "gpt-4.1", "GPT-4.1", false, &[Standard]),
            def("Legacy", "gpt-4o", "GPT-4o", false, &[Standard]),
        ],
        AiProviderId::Anthropic => vec![
            def(
                "Flagship",
                "claude-sonnet-4-20250514",
                "Claude Sonnet 4",
                true,
                &[Standard, Low, Medium, High],
            ),
            def(
                "Fast",
                "claude-3-5-haiku-20241022",
                "Claude 3.5 Haiku",
                false,
                &[Standard],
            ),
        ],
        AiProviderId::Gemini => vec![
            def(
                "Flagship",
                "gemini-2.5-pro-preview-05-06",
                "Gemini 2.5 Pro",
                true,
                &[Standard, Medium, High],
            ),
            def(
                "Fast",
                "gemini-2.5-flash-preview-05-20",
                "Gemini 2.5 Flash",
                true,
                &[Standard, Low, Medium, High],
            ),
            def(
                "Legacy",
                "gemini-2.0-flash",
                "Gemini 2.0 Flash",
                false,
                &[Standard],
            ),
        ],
        AiProviderId::Mistral => vec![
            def(
                "Flagship",
                "mistral-large-latest",
                "Mistral Large",
                false,
                &[Standard],
            ),
            def(
                "Fast",
                "mistral-small-latest",
                "Mistral Small",
                false,
                &[Standard],
            ),
        ],
        AiProviderId::Groq => vec![
            def(
                "Flagship",
                "llama-3.3-70b-versatile",
                "Llama 3.3 70B",
                false,
                &[Standard],
            ),
            def(
                "Fast",
                "llama-3.1-8b-instant",
                "Llama 3.1 8B Instant",
                false,
                &[Standard],
            ),
        ],
    }
}

/// Returns curated models for `provider` grouped by tier while preserving display order.
#[must_use]
pub fn grouped_models_for_provider(provider: AiProviderId) -> Vec<ProviderModelGroup> {
    let mut groups: Vec<ProviderModelGroup> = Vec::new();
    for model in models_for_provider(provider) {
        if let Some(existing) = groups.iter_mut().find(|g| g.label == model.group) {
            existing.models.push(model);
        } else {
            let label = model.group.clone();
            groups.push(ProviderModelGroup {
                label,
                models: vec![model],
            });
        }
    }
    groups
}

/// Returns the complete multi-provider catalog ready to pass as Inertia props.
#[must_use]
pub fn full_catalog() -> Vec<ProviderCatalogEntry> {
    AiProviderId::ALL
        .into_iter()
        .map(|id| ProviderCatalogEntry {
            id,
            name: id.display_name().to_owned(),
            default_model_id: default_model_for_provider(id).to_owned(),
            capabilities: id.capabilities().to_vec(),
            models: models_for_provider(id),
        })
        .collect()
}

/// Looks up a curated model definition by provider and model ID.
#[must_use]
pub fn find_model(provider: AiProviderId, model_id: &str) -> Option<ProviderModelDefinition> {
    models_for_provider(provider)
        .into_iter()
        .find(|entry| entry.id == model_id)
}

/// Returns allowed [`IntelligenceLevel`] values for `(provider, model_id)`.
#[must_use]
pub fn intelligence_levels_for_model(
    provider: AiProviderId,
    model_id: &str,
) -> Vec<IntelligenceLevel> {
    find_model(provider, model_id)
        .map(|entry| entry.intelligence_levels)
        .unwrap_or_else(|| vec![IntelligenceLevel::Standard])
}

/// Clamps `requested` to the allowed intelligence levels for `(provider, model_id)`, falling back
/// to [`IntelligenceLevel::Standard`] (or the first allowed level if `Standard` isn't supported).
#[must_use]
pub fn resolve_intelligence_for_model(
    provider: AiProviderId,
    model_id: &str,
    requested: IntelligenceLevel,
) -> IntelligenceLevel {
    let allowed = intelligence_levels_for_model(provider, model_id);
    if allowed.contains(&requested) {
        requested
    } else if allowed.contains(&IntelligenceLevel::Standard) {
        IntelligenceLevel::Standard
    } else {
        allowed
            .first()
            .copied()
            .unwrap_or(IntelligenceLevel::Standard)
    }
}

/// Formats a compact model label for chat composer UI pills (matching ZTS `getModelShortLabel`).
#[must_use]
pub fn model_short_label(provider: AiProviderId, model_id: &str) -> String {
    let Some(model) = find_model(provider, model_id) else {
        return model_id.to_owned();
    };

    if provider == AiProviderId::OpenAi {
        if model.id.starts_with("gpt-5.5") {
            return "5.5".to_owned();
        }
        if model.id.starts_with("gpt-5.4-mini") {
            return "5.4 Mini".to_owned();
        }
        if model.id.starts_with("gpt-5.4-nano") {
            return "5.4 Nano".to_owned();
        }
        if model.id.starts_with("gpt-5.4") {
            return "5.4".to_owned();
        }
    }

    model
        .label
        .strip_prefix("GPT-")
        .or_else(|| model.label.strip_prefix("Claude "))
        .unwrap_or(&model.label)
        .to_owned()
}

/// Formats the chat composer pill label including intelligence suffix (e.g. `"5.4 Extra High"`).
#[must_use]
pub fn format_composer_model_label(
    provider: AiProviderId,
    model_id: &str,
    intelligence: IntelligenceLevel,
) -> String {
    let short = model_short_label(provider, model_id);
    if intelligence == IntelligenceLevel::Standard {
        short
    } else {
        format!("{short} {}", intelligence.composer_label())
    }
}
