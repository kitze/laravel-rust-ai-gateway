use laravel::db::{FromRow, Json as DbJson};
use laravel::time::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Lifecycle state of a destructive-tool approval request attached to a chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolApprovalStatus {
    Pending,
    Approved,
    Denied,
}

/// Structured destructive-tool approval metadata stored in `chat_messages.approval_metadata`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolApprovalMetadata {
    pub approval_id: String,
    pub tool_call_id: String,
    pub tool_name: String,
    pub status: ToolApprovalStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decided_by: Option<String>,
}

/// Persisted `chat_folders` row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, FromRow)]
#[serde(rename_all = "camelCase")]
pub struct ChatFolder {
    pub id: String,
    pub user_id: String,
    pub name: String,
    pub sort_order: i32,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
}

/// Persisted `chats` row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, FromRow)]
#[serde(rename_all = "camelCase")]
pub struct Chat {
    pub id: String,
    pub user_id: String,
    pub folder_id: Option<String>,
    pub title: String,
    pub pinned: bool,
    pub provider_id: Option<String>,
    pub model_id: Option<String>,
    pub intelligence: String,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
}

/// Persisted `chat_messages` row storing Vercel AI SDK UIMessage `parts` and optional
/// destructive-tool approval metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, FromRow)]
#[serde(rename_all = "camelCase")]
pub struct ChatMessage {
    pub id: String,
    pub chat_id: String,
    pub role: String,
    pub parts: DbJson<Vec<Value>>,
    pub approval_metadata: Option<DbJson<Vec<ToolApprovalMetadata>>>,
    pub created_at: Timestamp,
}
