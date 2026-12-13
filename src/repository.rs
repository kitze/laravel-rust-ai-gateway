use laravel::db::{self, Json as DbJson};
use serde_json::Value;
use uuid::Uuid;

use crate::catalog::{AiProviderId, IntelligenceLevel};
use crate::error::AiGatewayError;
use crate::models::{Chat, ChatFolder, ChatMessage, ToolApprovalMetadata, ToolApprovalStatus};

/// Default title assigned to newly created chats (matches ZTS `"New chat"`).
pub const DEFAULT_CHAT_TITLE: &str = "New chat";

const MAX_ID_BYTES: usize = 64;
const MAX_USER_ID_BYTES: usize = 128;
const MAX_NAME_BYTES: usize = 160;
const MAX_TITLE_BYTES: usize = 200;

/// Derives a concise chat title from the first user message (matching ZTS `deriveChatTitle`),
/// respecting both the 60-character cap and `MAX_TITLE_BYTES` (200 UTF-8 bytes) so derived titles
/// are always accepted by [`ChatRepository::update_chat_title`].
#[must_use]
pub fn derive_chat_title(text: &str) -> String {
    const MAX_TITLE_CHARS: usize = 60;
    const ELLIPSIS: &str = "...";

    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return DEFAULT_CHAT_TITLE.to_owned();
    }

    if normalized.chars().count() <= MAX_TITLE_CHARS && normalized.len() <= MAX_TITLE_BYTES {
        return normalized;
    }

    let max_prefix_chars = MAX_TITLE_CHARS - ELLIPSIS.len();
    let max_prefix_bytes = MAX_TITLE_BYTES - ELLIPSIS.len();
    let mut prefix = String::new();
    for (count, ch) in normalized.chars().enumerate() {
        if count >= max_prefix_chars || prefix.len() + ch.len_utf8() > max_prefix_bytes {
            break;
        }
        prefix.push(ch);
    }
    format!("{prefix}{ELLIPSIS}")
}

/// Extracts concatenated plain text from a Vercel AI SDK UIMessage `parts` array.
#[must_use]
pub fn extract_text_from_parts(parts: &[Value]) -> String {
    parts
        .iter()
        .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_owned()
}

/// Input for creating a new chat conversation.
#[derive(Debug, Clone, Default)]
pub struct CreateChat {
    pub id: Option<String>,
    pub folder_id: Option<String>,
    pub title: Option<String>,
    pub provider: Option<AiProviderId>,
    pub model_id: Option<String>,
    pub intelligence: IntelligenceLevel,
}

/// Input for upserting a persisted chat message.
#[derive(Debug, Clone)]
pub struct UpsertChatMessage {
    pub id: String,
    pub role: String,
    pub parts: Vec<Value>,
    pub approval_metadata: Option<Vec<ToolApprovalMetadata>>,
}

impl UpsertChatMessage {
    #[must_use]
    pub fn new(id: impl Into<String>, role: impl Into<String>, parts: Vec<Value>) -> Self {
        Self {
            id: id.into(),
            role: role.into(),
            parts,
            approval_metadata: None,
        }
    }

    #[must_use]
    pub fn with_approvals(mut self, approvals: Vec<ToolApprovalMetadata>) -> Self {
        self.approval_metadata = (!approvals.is_empty()).then_some(approvals);
        self
    }
}

/// SQL repository for `chat_folders`, `chats`, and `chat_messages` with strict per-user ownership
/// enforcement and destructive-tool approval metadata tracking.
#[derive(Debug, Clone, Default)]
pub struct ChatRepository;

impl ChatRepository {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    // ── Folders ───────────────────────────────────────────────────────────

    /// Creates a new chat folder owned by `user_id`.
    pub async fn create_folder(
        &self,
        user_id: &str,
        name: &str,
        sort_order: i32,
    ) -> laravel::Result<ChatFolder> {
        let user_id = validate_user_id(user_id)?;
        let name = validate_bounded("folder name", name, MAX_NAME_BYTES)?;
        let id = new_id("fld");
        let now = laravel::now().timestamp();

        db::query!(
            "INSERT INTO chat_folders (id, user_id, name, sort_order, created_at, updated_at)
             VALUES ({id}, {user_id}, {name}, {sort_order}, {now}, {now})"
        )
        .insert()
        .await?;

        Ok(ChatFolder {
            id,
            user_id: user_id.to_owned(),
            name: name.to_owned(),
            sort_order,
            created_at: now,
            updated_at: now,
        })
    }

    /// Lists all folders owned by `user_id`, ordered by `sort_order ASC, created_at ASC`.
    pub async fn list_folders(&self, user_id: &str) -> laravel::Result<Vec<ChatFolder>> {
        let user_id = validate_user_id(user_id)?;
        db::query!(
            "SELECT id, user_id, name, sort_order, created_at, updated_at
             FROM chat_folders
             WHERE user_id = {user_id}
             ORDER BY sort_order ASC, created_at ASC"
        )
        .select_as::<ChatFolder>()
        .await
    }

    /// Renames a folder owned by `user_id`. Returns `NotFound` if the folder belongs to another user.
    pub async fn rename_folder(
        &self,
        folder_id: &str,
        user_id: &str,
        name: &str,
    ) -> laravel::Result<ChatFolder> {
        let folder_id = validate_id("folder_id", folder_id)?;
        let user_id = validate_user_id(user_id)?;
        let name = validate_bounded("folder name", name, MAX_NAME_BYTES)?;
        let now = laravel::now().timestamp();

        let updated = db::query!(
            "UPDATE chat_folders
             SET name = {name}, updated_at = {now}
             WHERE id = {folder_id} AND user_id = {user_id}"
        )
        .update()
        .await?;

        if updated == 0 {
            return Err(AiGatewayError::NotFound("Chat folder".into()).into());
        }

        db::query!(
            "SELECT id, user_id, name, sort_order, created_at, updated_at
             FROM chat_folders
             WHERE id = {folder_id} AND user_id = {user_id}"
        )
        .select_one_as::<ChatFolder>()
        .await?
        .ok_or_else(|| AiGatewayError::NotFound("Chat folder".into()).into())
    }

    /// Deletes a folder owned by `user_id`, unassigning any of that user's chats in the folder.
    pub async fn delete_folder(&self, folder_id: &str, user_id: &str) -> laravel::Result<()> {
        let folder_id = validate_id("folder_id", folder_id)?.to_owned();
        let user_id = validate_user_id(user_id)?.to_owned();
        let now = laravel::now().timestamp();

        db::transaction(async move |tx| {
            let deleted = db::query!(
                tx,
                "DELETE FROM chat_folders WHERE id = {folder_id} AND user_id = {user_id}"
            )
            .delete()
            .await?;

            if deleted == 0 {
                return Err(AiGatewayError::NotFound("Chat folder".into()).into());
            }

            db::query!(
                tx,
                "UPDATE chats
                 SET folder_id = NULL, updated_at = {now}
                 WHERE user_id = {user_id} AND folder_id = {folder_id}"
            )
            .update()
            .await?;

            Ok(())
        })
        .await
    }

    // ── Chats ─────────────────────────────────────────────────────────────

    /// Creates a new chat owned by `user_id`. If `input.folder_id` is supplied, atomically
    /// verifies and locks the folder inside a transaction so concurrent folder deletion cannot
    /// leave a dangling reference.
    pub async fn create_chat(&self, user_id: &str, input: CreateChat) -> laravel::Result<Chat> {
        let user_id = validate_user_id(user_id)?.to_owned();
        let id = match input.id {
            Some(custom) => validate_id("chat_id", &custom)?.to_owned(),
            None => new_id("chat"),
        };

        let folder_id = match input.folder_id.as_deref() {
            Some(fid) => Some(validate_id("folder_id", fid)?.to_owned()),
            None => None,
        };

        let title = match input
            .title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(t) => validate_bounded("chat title", t, MAX_TITLE_BYTES)?.to_owned(),
            None => DEFAULT_CHAT_TITLE.to_owned(),
        };

        let provider_id = input.provider.map(|p| p.as_str().to_owned());
        let model_id = match input
            .model_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(m) => Some(validate_bounded("model_id", m, 128)?.to_owned()),
            None => None,
        };
        let intelligence = input.intelligence.as_str().to_owned();

        db::transaction(async move |tx| {
            let now = laravel::now().timestamp();
            if let Some(ref fid) = folder_id {
                let exists = db::query!(
                    tx,
                    "UPDATE chat_folders
                     SET updated_at = updated_at
                     WHERE id = {fid} AND user_id = {user_id}"
                )
                .update()
                .await?;
                if exists == 0 {
                    return Err(AiGatewayError::NotFound("Chat folder".into()).into());
                }
            }

            let inserted = db::query!(
                tx,
                "INSERT INTO chats
                 (id, user_id, folder_id, title, pinned, provider_id, model_id, intelligence, created_at, updated_at)
                 VALUES ({id}, {user_id}, {folder_id}, {title}, false, {provider_id}, {model_id}, {intelligence}, {now}, {now})
                 ON CONFLICT (id) DO NOTHING"
            )
            .insert()
            .await?;

            if inserted.rows_affected() == 0 {
                return Err(AiGatewayError::InvalidRequest("chat ID already exists".into()).into());
            }

            Ok(Chat {
                id,
                user_id,
                folder_id,
                title,
                pinned: false,
                provider_id,
                model_id,
                intelligence,
                created_at: now,
                updated_at: now,
            })
        })
        .await
    }

    /// Finds a chat strictly scoped to `user_id`.
    pub async fn find_chat(&self, chat_id: &str, user_id: &str) -> laravel::Result<Option<Chat>> {
        let chat_id = validate_id("chat_id", chat_id)?;
        let user_id = validate_user_id(user_id)?;

        db::query!(
            "SELECT id, user_id, folder_id, title, pinned, provider_id, model_id, intelligence, created_at, updated_at
             FROM chats
             WHERE id = {chat_id} AND user_id = {user_id}"
        )
        .select_one_as::<Chat>()
        .await
    }

    /// Lists chats owned by `user_id`, pinned first then most recently updated. Optionally filters
    /// by `folder_id`.
    pub async fn list_chats(
        &self,
        user_id: &str,
        folder_id: Option<&str>,
    ) -> laravel::Result<Vec<Chat>> {
        let user_id = validate_user_id(user_id)?;

        match folder_id {
            Some(fid) => {
                let fid = validate_id("folder_id", fid)?;
                db::query!(
                    "SELECT id, user_id, folder_id, title, pinned, provider_id, model_id, intelligence, created_at, updated_at
                     FROM chats
                     WHERE user_id = {user_id} AND folder_id = {fid}
                     ORDER BY pinned DESC, updated_at DESC"
                )
                .select_as::<Chat>()
                .await
            }
            None => {
                db::query!(
                    "SELECT id, user_id, folder_id, title, pinned, provider_id, model_id, intelligence, created_at, updated_at
                     FROM chats
                     WHERE user_id = {user_id}
                     ORDER BY pinned DESC, updated_at DESC"
                )
                .select_as::<Chat>()
                .await
            }
        }
    }

    /// Updates a chat's title (scoped to `user_id`).
    pub async fn update_chat_title(
        &self,
        chat_id: &str,
        user_id: &str,
        title: &str,
    ) -> laravel::Result<Chat> {
        let chat_id = validate_id("chat_id", chat_id)?;
        let user_id = validate_user_id(user_id)?;
        let title = validate_bounded("chat title", title, MAX_TITLE_BYTES)?;
        let now = laravel::now().timestamp();

        let affected = db::query!(
            "UPDATE chats SET title = {title}, updated_at = {now}
             WHERE id = {chat_id} AND user_id = {user_id}"
        )
        .update()
        .await?;

        if affected == 0 {
            return Err(AiGatewayError::NotFound("Chat".into()).into());
        }

        self.find_chat(chat_id, user_id)
            .await?
            .ok_or_else(|| AiGatewayError::NotFound("Chat".into()).into())
    }

    /// Pins or unpins a chat (scoped to `user_id`).
    pub async fn set_chat_pinned(
        &self,
        chat_id: &str,
        user_id: &str,
        pinned: bool,
    ) -> laravel::Result<Chat> {
        let chat_id = validate_id("chat_id", chat_id)?;
        let user_id = validate_user_id(user_id)?;
        let now = laravel::now().timestamp();

        let affected = db::query!(
            "UPDATE chats SET pinned = {pinned}, updated_at = {now}
             WHERE id = {chat_id} AND user_id = {user_id}"
        )
        .update()
        .await?;

        if affected == 0 {
            return Err(AiGatewayError::NotFound("Chat".into()).into());
        }

        self.find_chat(chat_id, user_id)
            .await?
            .ok_or_else(|| AiGatewayError::NotFound("Chat".into()).into())
    }

    /// Moves a chat into `folder_id` (or removes it from its folder when `None`), atomically
    /// verifying both chat and destination folder belong to `user_id` inside a transaction.
    pub async fn move_chat_to_folder(
        &self,
        chat_id: &str,
        user_id: &str,
        folder_id: Option<&str>,
    ) -> laravel::Result<Chat> {
        let chat_id = validate_id("chat_id", chat_id)?.to_owned();
        let user_id = validate_user_id(user_id)?.to_owned();
        let validated_folder = match folder_id {
            Some(fid) => Some(validate_id("folder_id", fid)?.to_owned()),
            None => None,
        };

        db::transaction(async move |tx| {
            if let Some(ref fid) = validated_folder {
                let exists = db::query!(
                    tx,
                    "UPDATE chat_folders
                     SET updated_at = updated_at
                     WHERE id = {fid} AND user_id = {user_id}"
                )
                .update()
                .await?;
                if exists == 0 {
                    return Err(AiGatewayError::NotFound("Chat folder".into()).into());
                }
            }

            let now = laravel::now().timestamp();
            let affected = db::query!(
                tx,
                "UPDATE chats SET folder_id = {validated_folder}, updated_at = {now}
                 WHERE id = {chat_id} AND user_id = {user_id}"
            )
            .update()
            .await?;

            if affected == 0 {
                return Err(AiGatewayError::NotFound("Chat".into()).into());
            }

            db::query!(
                tx,
                "SELECT id, user_id, folder_id, title, pinned, provider_id, model_id, intelligence, created_at, updated_at
                 FROM chats
                 WHERE id = {chat_id} AND user_id = {user_id}"
            )
            .select_one_as::<Chat>()
            .await?
            .ok_or_else(|| AiGatewayError::NotFound("Chat".into()).into())
        })
        .await
    }

    /// Persists the active provider, model, and intelligence selection on a chat owned by `user_id`.
    pub async fn update_chat_model(
        &self,
        chat_id: &str,
        user_id: &str,
        provider: AiProviderId,
        model_id: &str,
        intelligence: IntelligenceLevel,
    ) -> laravel::Result<Chat> {
        let chat_id = validate_id("chat_id", chat_id)?;
        let user_id = validate_user_id(user_id)?;
        let model_id = validate_bounded("model_id", model_id, 128)?;
        let provider_str = provider.as_str();
        let intelligence_str = intelligence.as_str();
        let now = laravel::now().timestamp();

        let affected = db::query!(
            "UPDATE chats
             SET provider_id = {provider_str},
                 model_id = {model_id},
                 intelligence = {intelligence_str},
                 updated_at = {now}
             WHERE id = {chat_id} AND user_id = {user_id}"
        )
        .update()
        .await?;

        if affected == 0 {
            return Err(AiGatewayError::NotFound("Chat".into()).into());
        }

        self.find_chat(chat_id, user_id)
            .await?
            .ok_or_else(|| AiGatewayError::NotFound("Chat".into()).into())
    }

    /// Deletes a chat and all of its messages atomically after verifying `user_id` ownership.
    pub async fn delete_chat(&self, chat_id: &str, user_id: &str) -> laravel::Result<()> {
        let chat_id = validate_id("chat_id", chat_id)?.to_owned();
        let user_id = validate_user_id(user_id)?.to_owned();

        db::transaction(async move |tx| {
            let deleted = db::query!(
                tx,
                "DELETE FROM chats WHERE id = {chat_id} AND user_id = {user_id}"
            )
            .delete()
            .await?;

            if deleted == 0 {
                return Err(AiGatewayError::NotFound("Chat".into()).into());
            }

            db::query!(tx, "DELETE FROM chat_messages WHERE chat_id = {chat_id}")
                .delete()
                .await?;

            Ok(())
        })
        .await
    }

    // ── Messages & Destructive-Tool Approval Metadata ────────────────────

    /// Lists messages in chronological order after enforcing `user_id` ownership of the chat.
    pub async fn list_messages(
        &self,
        chat_id: &str,
        user_id: &str,
    ) -> laravel::Result<Vec<ChatMessage>> {
        let chat_id = validate_id("chat_id", chat_id)?;
        let user_id = validate_user_id(user_id)?;

        if self.find_chat(chat_id, user_id).await?.is_none() {
            return Err(AiGatewayError::NotFound("Chat".into()).into());
        }

        db::query!(
            "SELECT id, chat_id, role, parts, approval_metadata, created_at
             FROM chat_messages
             WHERE chat_id = {chat_id}
             ORDER BY sequence ASC, created_at ASC, id ASC"
        )
        .select_as::<ChatMessage>()
        .await
    }

    /// Upserts a chat message atomically after enforcing `user_id` ownership of `chat_id`.
    ///
    /// Automatically derives the chat title from the first user message when the chat still carries
    /// `"New chat"` and touches `chats.updated_at`.
    pub async fn upsert_message(
        &self,
        chat_id: &str,
        user_id: &str,
        input: UpsertChatMessage,
    ) -> laravel::Result<ChatMessage> {
        let chat_id = validate_id("chat_id", chat_id)?.to_owned();
        let user_id = validate_user_id(user_id)?.to_owned();
        let message_id = validate_id("message_id", &input.id)?.to_owned();
        let role = validate_role(&input.role)?.to_owned();
        let derived_title = (role == "user")
            .then(|| derive_chat_title(&extract_text_from_parts(&input.parts)));
        let parts_json = DbJson(input.parts);
        let approval_json = input.approval_metadata.map(DbJson);

        db::transaction(async move |tx| {
            // Lock & verify the owned parent chat first inside the transaction so concurrent
            // `delete_chat` cannot race and leave orphaned messages under a reusable chat ID,
            // and message sequence allocation is strictly serialized per chat.
            let now = laravel::now().timestamp();
            let chat_touched = db::query!(
                tx,
                "UPDATE chats SET updated_at = {now} WHERE id = {chat_id} AND user_id = {user_id}"
            )
            .update()
            .await?;

            if chat_touched == 0 {
                return Err(AiGatewayError::NotFound("Chat".into()).into());
            }

            let next_sequence: i64 = db::query!(
                tx,
                "SELECT COALESCE(MAX(sequence), 0) + 1 FROM chat_messages WHERE chat_id = {chat_id}"
            )
            .scalar::<i64>()
            .await?
            .unwrap_or(1);

            // Guard `ON CONFLICT (id) DO UPDATE` with `WHERE chat_messages.chat_id = excluded.chat_id`
            // so concurrent upserts with colliding client message IDs can NEVER overwrite another chat.
            // Existing `sequence` is preserved on updates so message order never shifts on edit.
            let inserted = db::query!(
                tx,
                "INSERT INTO chat_messages (id, chat_id, role, parts, approval_metadata, sequence, created_at)
                 VALUES ({message_id}, {chat_id}, {role}, {parts_json}, {approval_json}, {next_sequence}, {now})
                 ON CONFLICT (id)
                 DO UPDATE SET
                   parts = excluded.parts,
                   approval_metadata = COALESCE(excluded.approval_metadata, chat_messages.approval_metadata)
                 WHERE chat_messages.chat_id = excluded.chat_id"
            )
            .insert()
            .await?;

            if inserted.rows_affected() == 0 {
                return Err(AiGatewayError::InvalidRequest(
                    "message ID belongs to another chat".into(),
                )
                .into());
            }

            if let Some(derived) = derived_title {
                let default_title = DEFAULT_CHAT_TITLE;
                db::query!(
                    tx,
                    "UPDATE chats SET title = {derived}, updated_at = {now}
                     WHERE id = {chat_id} AND user_id = {user_id} AND title = {default_title}"
                )
                .update()
                .await?;
            }

            db::query!(
                tx,
                "SELECT id, chat_id, role, parts, approval_metadata, created_at
                 FROM chat_messages
                 WHERE id = {message_id} AND chat_id = {chat_id}"
            )
            .select_one_as::<ChatMessage>()
            .await?
            .ok_or_else(|| AiGatewayError::NotFound("Chat message".into()).into())
        })
        .await
    }

    /// Records or updates a destructive-tool approval decision atomically on a persisted chat
    /// message after verifying `user_id` owns the parent chat.
    pub async fn record_tool_approval(
        &self,
        chat_id: &str,
        user_id: &str,
        message_id: &str,
        approval_id: &str,
        approved: bool,
        reason: Option<String>,
    ) -> laravel::Result<ChatMessage> {
        let chat_id = validate_id("chat_id", chat_id)?.to_owned();
        let user_id = validate_user_id(user_id)?.to_owned();
        let message_id = validate_id("message_id", message_id)?.to_owned();
        let approval_id = approval_id.to_owned();
        let now = laravel::now().timestamp();

        db::transaction(async move |tx| {
            // Serialize concurrent approval decisions on this chat by locking the parent chat row
            // before reading and updating `chat_messages.approval_metadata`.
            let chat_touched = db::query!(
                tx,
                "UPDATE chats SET updated_at = {now} WHERE id = {chat_id} AND user_id = {user_id}"
            )
            .update()
            .await?;

            if chat_touched == 0 {
                return Err(AiGatewayError::NotFound("Chat".into()).into());
            }

            let Some(mut msg) = db::query!(
                tx,
                "SELECT id, chat_id, role, parts, approval_metadata, created_at
                 FROM chat_messages
                 WHERE id = {message_id} AND chat_id = {chat_id}"
            )
            .select_one_as::<ChatMessage>()
            .await?
            else {
                return Err(AiGatewayError::NotFound("Chat message".into()).into());
            };

            let mut approvals = msg
                .approval_metadata
                .take()
                .map(|j| j.0)
                .unwrap_or_default();

            let status = if approved {
                ToolApprovalStatus::Approved
            } else {
                ToolApprovalStatus::Denied
            };

            if let Some(existing) = approvals
                .iter_mut()
                .find(|item| item.approval_id == approval_id)
            {
                existing.status = status;
                existing.decided_by = Some(user_id.clone());
                if reason.is_some() {
                    existing.reason = reason;
                }
            } else {
                return Err(AiGatewayError::NotFound("Tool approval request".into()).into());
            }

            let updated_json = Some(DbJson(approvals));
            db::query!(
                tx,
                "UPDATE chat_messages SET approval_metadata = {updated_json}
                 WHERE id = {message_id} AND chat_id = {chat_id}"
            )
            .update()
            .await?;

            db::query!(
                tx,
                "SELECT id, chat_id, role, parts, approval_metadata, created_at
                 FROM chat_messages
                 WHERE id = {message_id} AND chat_id = {chat_id}"
            )
            .select_one_as::<ChatMessage>()
            .await?
            .ok_or_else(|| AiGatewayError::NotFound("Chat message".into()).into())
        })
        .await
    }
}

fn new_id(prefix: &str) -> String {
    format!("{prefix}_{}", Uuid::new_v4().simple())
}

fn validate_user_id(raw: &str) -> Result<&str, AiGatewayError> {
    validate_bounded("user_id", raw, MAX_USER_ID_BYTES)
}

fn validate_id<'a>(field: &str, raw: &'a str) -> Result<&'a str, AiGatewayError> {
    validate_bounded(field, raw, MAX_ID_BYTES)
}

fn validate_bounded<'a>(
    field: &str,
    raw: &'a str,
    max_bytes: usize,
) -> Result<&'a str, AiGatewayError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > max_bytes {
        return Err(AiGatewayError::InvalidRequest(format!(
            "{field} must be 1..={max_bytes} bytes"
        )));
    }
    Ok(trimmed)
}

fn validate_role(raw: &str) -> Result<&str, AiGatewayError> {
    let trimmed = raw.trim();
    if matches!(trimmed, "system" | "user" | "assistant" | "tool") {
        Ok(trimmed)
    } else {
        Err(AiGatewayError::InvalidRequest(format!(
            "invalid message role `{trimmed}`"
        )))
    }
}
