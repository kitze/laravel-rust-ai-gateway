use futures_util::StreamExt;
use laravel::http::client;
use laravel::prelude::*;
use laravel::testing::prelude::*;
use laravel_rust_ai_gateway::{
    AiGatewayClient, AiGatewayConfig, AiGatewayError, AiGatewayServiceProvider, AiProviderId,
    ChainedProviderKeyResolver, ChatCompletionMessage, ChatCompletionRequest, ChatRepository,
    CreateChat, EnvProviderKeyResolver, FnProviderKeyResolver, IntelligenceLevel,
    ProviderSelection, ProviderThinkingOptions, StaticProviderKeyResolver, StreamDelta,
    ToolApprovalStatus, ToolDefinition, UI_MESSAGE_STREAM_DONE_FRAME, UI_MESSAGE_STREAM_HEADER,
    UI_MESSAGE_STREAM_VERSION, UiMessageAccumulator, UiMessageChunk, UpsertChatMessage,
    build_provider_payload, default_model_for_provider, derive_chat_title,
    format_composer_model_label, format_ui_message_sse_stream, full_catalog,
    grouped_models_for_provider, list_configured_providers, provider_options_for_intelligence,
    resolve_intelligence_for_model, resolve_provider,
};
use serde_json::json;

fn create_app() -> Application {
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_envs([
            ("DB_CONNECTION", "sqlite"),
            ("DATABASE_URL", "sqlite::memory:"),
            ("OPENAI_API_KEY", "sk-env-openai-key"),
            ("ANTHROPIC_API_KEY", "sk-ant-env-key"),
            ("GEMINI_API_KEY", "gemini-env-key"),
        ])
        .with_providers(|providers| {
            providers.add(AiGatewayServiceProvider);
        })
        .with_routing(|routing, _| {
            routing.api(|route| {
                route.post(
                    "/chat/stream",
                    |gateway: Inject<AiGatewayClient>| async move {
                        let req = ChatCompletionRequest::new(
                            AiProviderId::OpenAi,
                            vec![ChatCompletionMessage::user("Explain Rust")],
                        )
                        .with_model("gpt-5.4")
                        .with_intelligence(IntelligenceLevel::High);

                        gateway
                            .stream_ui_response(&req, "sk-route-key", "msg_assistant_1")
                            .await
                            .map_err(laravel::Error::from)
                    },
                );
            });
        })
        .refresh_database()
        .create()
}

#[test]
fn curated_catalog_and_intelligence_level_mapping_match_zts() {
    let catalog = full_catalog();
    assert_eq!(catalog.len(), 5);
    assert_eq!(default_model_for_provider(AiProviderId::OpenAi), "gpt-5.4");
    assert_eq!(
        default_model_for_provider(AiProviderId::Anthropic),
        "claude-sonnet-4-20250514"
    );
    assert_eq!(
        default_model_for_provider(AiProviderId::Gemini),
        "gemini-2.5-flash-preview-05-20"
    );
    assert_eq!(
        default_model_for_provider(AiProviderId::Mistral),
        "mistral-small-latest"
    );
    assert_eq!(
        default_model_for_provider(AiProviderId::Groq),
        "llama-3.3-70b-versatile"
    );
    assert_eq!("llama".parse::<AiProviderId>().unwrap(), AiProviderId::Groq);

    let openai_groups = grouped_models_for_provider(AiProviderId::OpenAi);
    assert_eq!(openai_groups[0].label, "Flagship");
    assert!(openai_groups.iter().any(|g| g.label == "Reasoning"));

    assert_eq!(
        format_composer_model_label(AiProviderId::OpenAi, "gpt-5.4", IntelligenceLevel::High),
        "5.4 Extra High"
    );
    assert_eq!(
        format_composer_model_label(
            AiProviderId::Anthropic,
            "claude-sonnet-4-20250514",
            IntelligenceLevel::Standard
        ),
        "Sonnet 4"
    );

    // Clamping: gpt-5.4-nano only allows Standard; o3 does not allow Standard (clamps to Low).
    assert_eq!(
        resolve_intelligence_for_model(
            AiProviderId::OpenAi,
            "gpt-5.4-nano",
            IntelligenceLevel::High
        ),
        IntelligenceLevel::Standard
    );
    assert_eq!(
        resolve_intelligence_for_model(AiProviderId::OpenAi, "o3", IntelligenceLevel::Standard),
        IntelligenceLevel::Low
    );

    // Provider thinking options:
    // - OpenAI gpt-5.4 High -> reasoning_effort: high, summary: auto
    // - OpenAI gpt-4.1 High -> None (non-reasoning model rejects reasoning_effort!)
    assert_eq!(
        provider_options_for_intelligence(AiProviderId::OpenAi, "gpt-5.4", IntelligenceLevel::High),
        Some(ProviderThinkingOptions::OpenAi {
            reasoning_effort: IntelligenceLevel::High,
            reasoning_summary: "auto".into(),
        })
    );
    assert_eq!(
        provider_options_for_intelligence(AiProviderId::OpenAi, "gpt-4.1", IntelligenceLevel::High),
        None
    );

    // - Anthropic High -> budget_tokens: 12_000
    assert_eq!(
        provider_options_for_intelligence(
            AiProviderId::Anthropic,
            "claude-sonnet-4-20250514",
            IntelligenceLevel::High
        ),
        Some(ProviderThinkingOptions::Anthropic {
            budget_tokens: 12_000,
        })
    );

    // - Gemini Medium -> thinkingConfig { includeThoughts: true, thinkingBudget: 6000 }
    let gemini_opt = provider_options_for_intelligence(
        AiProviderId::Gemini,
        "gemini-2.5-pro-preview-05-06",
        IntelligenceLevel::Medium,
    )
    .expect("gemini thinking");
    assert_eq!(
        gemini_opt.to_provider_json()["thinkingConfig"]["thinkingBudget"],
        6_000
    );
    assert_eq!(
        gemini_opt.to_provider_json()["thinkingConfig"]["includeThoughts"],
        true
    );

    // Payload builders attach provider-native thinking config cleanly.
    let anthropic_payload = build_provider_payload(
        &ChatCompletionRequest::new(
            AiProviderId::Anthropic,
            vec![ChatCompletionMessage::user("hi")],
        )
        .with_intelligence(IntelligenceLevel::Medium),
        false,
    );
    assert_eq!(anthropic_payload["thinking"]["type"], "enabled");
    assert_eq!(anthropic_payload["thinking"]["budget_tokens"], 6_000);
    assert!(anthropic_payload["max_tokens"].as_u64().unwrap() > 6_000);

    // Chat title derivation matches ZTS 60-char rule.
    assert_eq!(derive_chat_title("   "), "New chat");
    assert_eq!(derive_chat_title("  Build   a   SaaS "), "Build a SaaS");
    let long = "a".repeat(80);
    assert_eq!(derive_chat_title(&long).len(), 60);
    assert!(derive_chat_title(&long).ends_with("..."));
}

#[tokio::test]
async fn provider_key_resolver_supports_byok_precedence_and_env_fallback() {
    let mut cfg = AiGatewayConfig::default();
    cfg.openai_api_key = Some("sk-env-fallback-openai".into());
    cfg.groq_api_key = Some("gsk-env-fallback-groq".into());
    let env_resolver = EnvProviderKeyResolver::new(cfg.clone());

    // Simulate BYOK store (e.g. laravel-rust-user-secrets) giving user_1 an Anthropic key and
    // overriding OpenAI, while user_2 has no BYOK keys.
    let byok = FnProviderKeyResolver::new(|user_id, provider| async move {
        match (user_id.as_deref(), provider) {
            (Some("user_1"), AiProviderId::Anthropic) => Ok(Some("sk-ant-byok-user1".into())),
            (Some("user_1"), AiProviderId::OpenAi) => Ok(Some("sk-openai-byok-user1".into())),
            _ => Ok(None),
        }
    });

    let chained = ChainedProviderKeyResolver::new(byok, env_resolver);

    // user_1 gets BYOK OpenAI key instead of env fallback.
    let r1 = resolve_provider(
        &chained,
        &cfg,
        Some("user_1"),
        &ProviderSelection {
            provider: Some(AiProviderId::OpenAi),
            model_id: None,
            intelligence: IntelligenceLevel::High,
        },
    )
    .await
    .unwrap();
    assert_eq!(r1.api_key, "sk-openai-byok-user1");
    assert_eq!(r1.model_id, "gpt-5.4");
    assert_eq!(r1.intelligence, IntelligenceLevel::High);
    assert!(!format!("{r1:?}").contains("sk-openai-byok-user1"));

    // user_2 falls back to env key for OpenAI and cannot access user_1's Anthropic key.
    let r2 = resolve_provider(
        &chained,
        &cfg,
        Some("user_2"),
        &ProviderSelection::default(),
    )
    .await
    .unwrap();
    assert_eq!(r2.provider, AiProviderId::OpenAi);
    assert_eq!(r2.api_key, "sk-env-fallback-openai");

    let missing = resolve_provider(
        &chained,
        &cfg,
        Some("user_2"),
        &ProviderSelection {
            provider: Some(AiProviderId::Anthropic),
            ..Default::default()
        },
    )
    .await;
    assert!(matches!(missing, Err(AiGatewayError::MissingApiKey(_))));

    let configured_u1 = list_configured_providers(&chained, Some("user_1"))
        .await
        .unwrap();
    assert_eq!(
        configured_u1,
        vec![
            AiProviderId::OpenAi,
            AiProviderId::Anthropic,
            AiProviderId::Groq
        ]
    );

    // Empty resolver fails with NoProviderConfigured.
    let empty = StaticProviderKeyResolver::new();
    let none = resolve_provider(
        &empty,
        &AiGatewayConfig::default(),
        None,
        &ProviderSelection::default(),
    )
    .await;
    assert!(matches!(none, Err(AiGatewayError::NoProviderConfigured)));
}

#[test]
fn vercel_ai_sdk_ui_message_sse_format_and_accumulator_work() {
    let chunks = vec![
        UiMessageChunk::Start {
            message_id: Some("msg_1".into()),
            message_metadata: None,
        },
        UiMessageChunk::StartStep,
        UiMessageChunk::ReasoningStart { id: "r-0".into() },
        UiMessageChunk::ReasoningDelta {
            id: "r-0".into(),
            delta: "Thinking... ".into(),
        },
        UiMessageChunk::ReasoningEnd { id: "r-0".into() },
        UiMessageChunk::ToolInputAvailable {
            tool_call_id: "tc_1".into(),
            tool_name: "delete_project".into(),
            input: json!({ "projectId": "proj_7" }),
            provider_executed: None,
            dynamic: None,
            title: None,
        },
        UiMessageChunk::ToolApprovalRequest {
            approval_id: "appr_1".into(),
            tool_call_id: "tc_1".into(),
            reason: Some("Destructive action".into()),
        },
        UiMessageChunk::ToolOutputAvailable {
            tool_call_id: "tc_1".into(),
            output: json!({ "deleted": true }),
            provider_executed: None,
            preliminary: None,
        },
        UiMessageChunk::TextStart { id: "t-0".into() },
        UiMessageChunk::TextDelta {
            id: "t-0".into(),
            delta: "Done!".into(),
        },
        UiMessageChunk::TextEnd { id: "t-0".into() },
        UiMessageChunk::FinishStep,
        UiMessageChunk::Finish {
            finish_reason: Some("stop".into()),
            message_metadata: None,
        },
    ];

    let sse = format_ui_message_sse_stream(&chunks);
    assert!(sse.contains(r#"data: {"type":"reasoning-delta","id":"r-0","delta":"Thinking... "}"#));
    assert!(sse.contains(
        r#"data: {"type":"tool-input-available","toolCallId":"tc_1","toolName":"delete_project""#
    ));
    assert!(sse.contains(
        r#"data: {"type":"tool-output-available","toolCallId":"tc_1","output":{"deleted":true}}"#
    ));
    assert!(sse.contains(r#"data: {"type":"text-delta","id":"t-0","delta":"Done!"}"#));
    assert!(sse.contains(r#"data: {"type":"finish","finishReason":"stop"}"#));
    assert!(sse.ends_with(UI_MESSAGE_STREAM_DONE_FRAME));

    let mut acc = UiMessageAccumulator::new();
    for chunk in &chunks {
        acc.push(chunk);
    }
    let parts = acc.to_ui_parts();
    assert_eq!(parts.len(), 3);
    assert_eq!(parts[0]["type"], "reasoning");
    assert_eq!(parts[1]["type"], "tool-delete_project");
    assert_eq!(parts[1]["state"], "output-available");
    assert_eq!(parts[2]["type"], "text");
    assert_eq!(parts[2]["text"], "Done!");
    assert_eq!(acc.approvals().len(), 1);
    assert_eq!(acc.approvals()[0].status, ToolApprovalStatus::Pending);
}

#[laravel::test(app = create_app)]
async fn complete_stream_and_vercel_sse_route_work_across_providers(
    app: Application,
) -> laravel::Result<()> {
    let openai_sse = concat!(
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Let me check. \"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"Rust!\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\n",
        "data: [DONE]\n\n"
    );

    let anthropic_sse = concat!(
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Step 1.\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Claude reply\"}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"delete_user\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"id\\\":\\\"u1\\\"}\"}}\n\n",
        "event: content_block_stop\n",
        "data: {\"type\":\"content_block_stop\",\"index\":2}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":22}}\n\n"
    );

    let gemini_body = json!({
        "candidates": [{
            "content": {
                "parts": [
                    { "thought": true, "text": "Considering options..." },
                    { "text": "Gemini answer!" }
                ]
            },
            "finishReason": "STOP"
        }],
        "usageMetadata": {
            "promptTokenCount": 8,
            "candidatesTokenCount": 12,
            "totalTokenCount": 20
        }
    });

    let _http = client::fake()
        .with(
            "https://api.openai.com/v1/chat/completions",
            client::response()
                .status(200)
                .header("content-type", "text/event-stream")
                .body(openai_sse),
        )
        .with(
            "https://api.anthropic.com/v1/messages",
            client::response()
                .status(200)
                .header("content-type", "text/event-stream")
                .body(anthropic_sse),
        )
        .with(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent",
            client::response().status(200).json(gemini_body),
        );

    let gateway = app.resolve::<AiGatewayClient>().await;

    // 1. Gemini non-streaming completion parses thoughts + text + usage.
    let gemini_res = gateway
        .complete(
            &ChatCompletionRequest::new(
                AiProviderId::Gemini,
                vec![ChatCompletionMessage::user("Hello Gemini")],
            )
            .with_intelligence(IntelligenceLevel::Low),
            "gemini-test-key",
        )
        .await?;
    assert_eq!(gemini_res.text, "Gemini answer!");
    assert_eq!(
        gemini_res.reasoning.as_deref(),
        Some("Considering options...")
    );
    assert_eq!(gemini_res.usage.unwrap().total_tokens, 20);

    // 2. Anthropic SSE stream emits reasoning, text, destructive tool call + approval request!
    let anthropic_req = ChatCompletionRequest::new(
        AiProviderId::Anthropic,
        vec![ChatCompletionMessage::user("Remove user u1")],
    )
    .with_intelligence(IntelligenceLevel::Medium)
    .with_tools(vec![ToolDefinition {
        name: "delete_user".into(),
        description: "Delete a user account".into(),
        parameters: json!({ "type": "object", "properties": { "id": { "type": "string" } } }),
        requires_approval: true,
    }]);

    let chunks: Vec<UiMessageChunk> = gateway
        .stream_ui_chunks(&anthropic_req, "sk-ant-test", "msg_ant_1")
        .await?
        .collect()
        .await;

    assert!(
        chunks.iter().any(
            |c| matches!(c, UiMessageChunk::ReasoningDelta { delta, .. } if delta == "Step 1.")
        )
    );
    assert!(
        chunks.iter().any(
            |c| matches!(c, UiMessageChunk::TextDelta { delta, .. } if delta == "Claude reply")
        )
    );
    assert!(chunks.iter().any(|c| matches!(c, UiMessageChunk::ToolInputAvailable { tool_name, .. } if tool_name == "delete_user")));
    assert!(chunks.iter().any(|c| matches!(c, UiMessageChunk::ToolApprovalRequest { tool_call_id, .. } if tool_call_id == "toolu_1")));
    assert!(
        chunks
            .iter()
            .any(|c| matches!(c, UiMessageChunk::Finish { .. }))
    );

    // 3. OpenAI low-level StreamDelta stream works cleanly.
    let openai_deltas: Vec<StreamDelta> = gateway
        .stream(
            &ChatCompletionRequest::new(
                AiProviderId::OpenAi,
                vec![ChatCompletionMessage::user("Hi")],
            ),
            "sk-openai-test",
        )
        .await?
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    assert!(
        openai_deltas
            .iter()
            .any(|d| matches!(d, StreamDelta::Reasoning { delta } if delta == "Let me check. "))
    );
    assert!(
        openai_deltas
            .iter()
            .any(|d| matches!(d, StreamDelta::Text { delta } if delta == "Rust!"))
    );

    // 4. End-to-end Laravel HTTP SSE route emits Vercel AI SDK headers + frames + [DONE]!
    let resp = app.post("/api/chat/stream").await;
    resp.assert_ok();
    assert_eq!(
        resp.header(UI_MESSAGE_STREAM_HEADER),
        Some(UI_MESSAGE_STREAM_VERSION)
    );
    let body = resp.text();
    assert!(body.contains(r#""type":"reasoning-delta""#));
    assert!(body.contains(r#""type":"text-delta""#));
    assert!(body.contains(r#""delta":"Rust!""#));
    assert!(body.contains(r#""type":"finish""#));
    assert!(body.contains("data: [DONE]"));

    Ok(())
}

#[laravel::test(app = create_app)]
async fn chat_repository_enforces_user_ownership_folders_messages_and_tool_approvals(
    app: Application,
) -> laravel::Result<()> {
    let repo = app.resolve::<ChatRepository>().await;

    // Folders CRUD + ownership isolation.
    let folder = repo.create_folder("user_a", "Work", 0).await?;
    assert_eq!(folder.name, "Work");
    assert_eq!(repo.list_folders("user_a").await?.len(), 1);
    assert!(repo.list_folders("user_b").await?.is_empty());
    assert!(
        repo.rename_folder(&folder.id, "user_b", "Hacked")
            .await
            .is_err()
    );

    let renamed = repo
        .rename_folder(&folder.id, "user_a", "Engineering")
        .await?;
    assert_eq!(renamed.name, "Engineering");

    // Cross-user cannot create a chat inside user_a's folder!
    assert!(
        repo.create_chat(
            "user_b",
            CreateChat {
                folder_id: Some(folder.id.clone()),
                ..Default::default()
            }
        )
        .await
        .is_err()
    );

    // Create chat in folder for user_a.
    let chat = repo
        .create_chat(
            "user_a",
            CreateChat {
                folder_id: Some(folder.id.clone()),
                provider: Some(AiProviderId::OpenAi),
                model_id: Some("gpt-5.4".into()),
                intelligence: IntelligenceLevel::Medium,
                ..Default::default()
            },
        )
        .await?;
    assert_eq!(chat.title, "New chat");

    // user_b cannot read, update, pin, or delete user_a's chat!
    assert!(repo.find_chat(&chat.id, "user_b").await?.is_none());
    assert!(repo.list_messages(&chat.id, "user_b").await.is_err());
    assert!(
        repo.update_chat_title(&chat.id, "user_b", "No")
            .await
            .is_err()
    );
    assert!(repo.delete_chat(&chat.id, "user_b").await.is_err());

    // First user message auto-derives chat title!
    repo.upsert_message(
        &chat.id,
        "user_a",
        UpsertChatMessage::new(
            "msg_u1",
            "user",
            vec![
                json!({ "type": "text", "text": "Help me configure PostgreSQL connection pools" }),
            ],
        ),
    )
    .await?;
    let updated_chat = repo.find_chat(&chat.id, "user_a").await?.unwrap();
    assert_eq!(
        updated_chat.title,
        "Help me configure PostgreSQL connection pools"
    );

    // Save assistant message with pending destructive-tool approval metadata.
    let approval = laravel_rust_ai_gateway::ToolApprovalMetadata {
        approval_id: "appr_drop_1".into(),
        tool_call_id: "tc_drop_1".into(),
        tool_name: "delete_old_backups".into(),
        status: ToolApprovalStatus::Pending,
        reason: Some("Deletes 14 expired backups".into()),
        decided_by: None,
    };
    repo.upsert_message(
        &chat.id,
        "user_a",
        UpsertChatMessage::new(
            "msg_a1",
            "assistant",
            vec![json!({ "type": "text", "text": "May I delete the old backups?" })],
        )
        .with_approvals(vec![approval]),
    )
    .await?;

    // Cross-user cannot approve user_a's destructive tool!
    assert!(
        repo.record_tool_approval(&chat.id, "user_b", "msg_a1", "appr_drop_1", true, None)
            .await
            .is_err()
    );

    // Owner approves the destructive tool.
    let approved_msg = repo
        .record_tool_approval(
            &chat.id,
            "user_a",
            "msg_a1",
            "appr_drop_1",
            true,
            Some("Confirmed by owner".into()),
        )
        .await?;
    let meta = approved_msg.approval_metadata.unwrap().0;
    assert_eq!(meta[0].status, ToolApprovalStatus::Approved);
    assert_eq!(meta[0].decided_by.as_deref(), Some("user_a"));

    // Pinning, model update, folder delete unassigns chats cleanly.
    let pinned = repo.set_chat_pinned(&chat.id, "user_a", true).await?;
    assert!(pinned.pinned);
    let model_updated = repo
        .update_chat_model(
            &chat.id,
            "user_a",
            AiProviderId::Anthropic,
            "claude-sonnet-4-20250514",
            IntelligenceLevel::High,
        )
        .await?;
    assert_eq!(model_updated.provider_id.as_deref(), Some("anthropic"));
    assert_eq!(model_updated.intelligence, "high");

    repo.delete_folder(&folder.id, "user_a").await?;
    let unassigned = repo.find_chat(&chat.id, "user_a").await?.unwrap();
    assert!(unassigned.folder_id.is_none());

    // Deleting chat cleans up its messages too.
    assert_eq!(repo.list_messages(&chat.id, "user_a").await?.len(), 2);
    repo.delete_chat(&chat.id, "user_a").await?;
    assert!(repo.find_chat(&chat.id, "user_a").await?.is_none());

    Ok(())
}

#[test]
fn config_debug_redacts_provider_keys() {
    let env = laravel::config::Env::from_iter([
        ("OPENAI_API_KEY", "sk-secret-openai-999"),
        ("ANTHROPIC_API_KEY", "sk-ant-secret-888"),
        ("GEMINI_API_KEY", "AIza-secret-777"),
    ]);
    let cfg = AiGatewayConfig::from_env(&env);
    let dbg = format!("{cfg:?}");
    assert!(!dbg.contains("sk-secret-openai-999"));
    assert!(!dbg.contains("sk-ant-secret-888"));
    assert!(!dbg.contains("AIza-secret-777"));
    assert!(dbg.contains("[REDACTED]"));
}

#[test]
fn payload_builders_catalog_and_accumulator_security_regressions() {
    // 1. gemini-2.0-flash does not support thinking; must clamp to Standard and emit no thinkingConfig.
    assert_eq!(
        resolve_intelligence_for_model(
            AiProviderId::Gemini,
            "gemini-2.0-flash",
            IntelligenceLevel::High
        ),
        IntelligenceLevel::Standard
    );
    assert_eq!(
        provider_options_for_intelligence(
            AiProviderId::Gemini,
            "gemini-2.0-flash",
            IntelligenceLevel::High
        ),
        None
    );

    // 2. OpenAI reasoning models use max_completion_tokens; Mistral/Groq keep max_tokens.
    let o3_payload = build_provider_payload(
        &ChatCompletionRequest::new(AiProviderId::OpenAi, vec![ChatCompletionMessage::user("hi")])
            .with_model("o3")
            .with_max_tokens(512),
        false,
    );
    assert_eq!(o3_payload["max_completion_tokens"], 512);
    assert!(o3_payload.get("max_tokens").is_none());

    let mistral_payload = build_provider_payload(
        &ChatCompletionRequest::new(
            AiProviderId::Mistral,
            vec![ChatCompletionMessage::user("hi")],
        )
        .with_max_tokens(512),
        false,
    );
    assert_eq!(mistral_payload["max_tokens"], 512);

    // 3. Anthropic non-thinking respects explicit small max_tokens (< 4096).
    let ant_payload = build_provider_payload(
        &ChatCompletionRequest::new(
            AiProviderId::Anthropic,
            vec![ChatCompletionMessage::user("hi")],
        )
        .with_max_tokens(64),
        false,
    );
    assert_eq!(ant_payload["max_tokens"], 64);

    // 4. Gemini tool result wraps non-object JSON (e.g. scalar "42") in an object.
    let gemini_tool = build_provider_payload(
        &ChatCompletionRequest::new(
            AiProviderId::Gemini,
            vec![ChatCompletionMessage::tool_result("c1", "count", "42")],
        ),
        false,
    );
    assert_eq!(
        gemini_tool["contents"][0]["parts"][0]["functionResponse"]["response"],
        json!({ "result": 42 })
    );

    // 5. UiMessageAccumulator preserves interleaving order, ToolApprovalResponse, and ToolInputError.
    let mut acc = UiMessageAccumulator::new();
    acc.push(&UiMessageChunk::TextStart { id: "t-0".into() });
    acc.push(&UiMessageChunk::TextDelta {
        id: "t-0".into(),
        delta: "Checking...".into(),
    });
    acc.push(&UiMessageChunk::ToolInputAvailable {
        tool_call_id: "tc_1".into(),
        tool_name: "delete_item".into(),
        input: json!({ "id": 1 }),
        provider_executed: None,
        dynamic: None,
        title: None,
    });
    acc.push(&UiMessageChunk::ToolApprovalRequest {
        approval_id: "appr_1".into(),
        tool_call_id: "tc_1".into(),
        reason: Some("Confirm?".into()),
    });
    acc.push(&UiMessageChunk::ToolApprovalResponse {
        approval_id: "appr_1".into(),
        approved: true,
        reason: Some("OK".into()),
    });
    acc.push(&UiMessageChunk::ToolInputError {
        tool_call_id: "tc_bad".into(),
        tool_name: "broken_tool".into(),
        input: json!({}),
        error_text: "invalid JSON".into(),
    });
    acc.push(&UiMessageChunk::TextStart { id: "t-1".into() });
    acc.push(&UiMessageChunk::TextDelta {
        id: "t-1".into(),
        delta: "Done!".into(),
    });

    let parts = acc.to_ui_parts();
    assert_eq!(parts.len(), 4);
    assert_eq!(parts[0]["type"], "text");
    assert_eq!(parts[0]["text"], "Checking...");
    assert_eq!(parts[1]["type"], "tool-delete_item");
    assert_eq!(parts[1]["state"], "approval-responded");
    assert_eq!(parts[1]["approval"]["approved"], true);
    assert_eq!(parts[2]["type"], "tool-broken_tool");
    assert_eq!(parts[2]["state"], "output-error");
    assert_eq!(parts[2]["errorText"], "invalid JSON");
    assert_eq!(parts[3]["type"], "text");
    assert_eq!(parts[3]["text"], "Done!");
}

#[laravel::test(app = create_app)]
async fn client_validation_sse_errors_usage_and_repository_isolation_regressions(
    app: Application,
) -> laravel::Result<()> {
    let gateway = app.resolve::<AiGatewayClient>().await;

    // 1. Rejects Gemini model path traversal and CRLF in BYOK API key.
    let bad_model_req = ChatCompletionRequest::new(
        AiProviderId::Gemini,
        vec![ChatCompletionMessage::user("hi")],
    )
    .with_model("../../v1/evil?x=1#");
    assert!(matches!(
        gateway.complete(&bad_model_req, "valid-key").await,
        Err(AiGatewayError::InvalidRequest(_))
    ));

    let bad_key_req = ChatCompletionRequest::new(
        AiProviderId::OpenAi,
        vec![ChatCompletionMessage::user("hi")],
    );
    assert!(matches!(
        gateway
            .complete(&bad_key_req, "sk-bad\r\nX-Injected: 1")
            .await,
        Err(AiGatewayError::InvalidRequest(_))
    ));

    // 2. Auto-select provider does not send foreign catalog model (gpt-5.4) to Anthropic.
    let ant_only = StaticProviderKeyResolver::new().with_key(AiProviderId::Anthropic, "sk-ant-1");
    let resolved = resolve_provider(
        &ant_only,
        &AiGatewayConfig::default(),
        None,
        &ProviderSelection {
            provider: None,
            model_id: Some("gpt-5.4".into()),
            intelligence: IntelligenceLevel::Standard,
        },
    )
    .await?;
    assert_eq!(resolved.provider, AiProviderId::Anthropic);
    assert_eq!(resolved.model_id, "claude-sonnet-4-20250514");

    // 3. Streaming: Anthropic message_start input_tokens merged, normalized finishReason,
    //    provider SSE error emits Error + finishReason:"error" (not "stop"),
    //    and overflowing token totals do not panic.
    let anthropic_with_usage = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":100}}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi\"}}\n\n",
        "event: message_delta\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":25}}\n\n"
    );
    let anthropic_err_sse = concat!(
        "event: error\n",
        "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"secret upstream stack\"}}\n\n"
    );
    let openai_overflow_json = json!({
        "choices": [{ "message": { "content": "ok" }, "finish_reason": "stop" }],
        "usage": { "prompt_tokens": u64::MAX, "completion_tokens": 1 }
    });
    let openai_bad_tool_json = json!({
        "choices": [{
            "message": {
                "content": "",
                "tool_calls": [{ "id": "tc_1", "function": { "name": "rm", "arguments": "{\"path\":" } }]
            },
            "finish_reason": "tool_calls"
        }]
    });

    let _http = client::fake()
        .with(
            "https://api.anthropic.com/v1/messages",
            client::sequence()
                .push(
                    client::response()
                        .status(200)
                        .header("content-type", "text/event-stream")
                        .body(anthropic_with_usage),
                )
                .push(
                    client::response()
                        .status(200)
                        .header("content-type", "text/event-stream")
                        .body(anthropic_err_sse),
                ),
        )
        .with(
            "https://api.openai.com/v1/chat/completions",
            client::sequence()
                .push(client::response().status(200).json(openai_overflow_json))
                .push(client::response().status(200).json(openai_bad_tool_json)),
        );

    let ant_req = ChatCompletionRequest::new(
        AiProviderId::Anthropic,
        vec![ChatCompletionMessage::user("hi")],
    );
    let ok_chunks: Vec<UiMessageChunk> = gateway
        .stream_ui_chunks(&ant_req, "sk-ant-ok", "m1")
        .await?
        .collect()
        .await;
    let finish_chunk = ok_chunks
        .iter()
        .find_map(|c| match c {
            UiMessageChunk::Finish {
                finish_reason,
                message_metadata,
            } => Some((finish_reason.as_deref(), message_metadata.clone())),
            _ => None,
        })
        .expect("finish chunk present");
    assert_eq!(finish_chunk.0, Some("stop"));
    let usage = &finish_chunk.1.unwrap()["usage"];
    assert_eq!(usage["inputTokens"], 100);
    assert_eq!(usage["outputTokens"], 25);
    assert_eq!(usage["totalTokens"], 125);

    let err_chunks: Vec<UiMessageChunk> = gateway
        .stream_ui_chunks(&ant_req, "sk-ant-ok", "m2")
        .await?
        .collect()
        .await;
    assert!(err_chunks.iter().any(|c| matches!(
        c,
        UiMessageChunk::Error { error_text } if !error_text.contains("secret upstream stack")
    )));
    assert!(err_chunks.iter().any(|c| matches!(
        c,
        UiMessageChunk::Finish { finish_reason: Some(r), .. } if r == "error"
    )));

    // Overflowing OpenAI usage saturates cleanly without panicking.
    let overflow_res = gateway.complete(&bad_key_req, "sk-ok").await?;
    assert_eq!(overflow_res.usage.unwrap().total_tokens, u64::MAX);

    // Malformed OpenAI tool call arguments JSON fails explicitly instead of returning `{}`.
    assert!(matches!(
        gateway.complete(&bad_key_req, "sk-ok").await,
        Err(AiGatewayError::ProviderApi { .. })
    ));

    // 4. Repository: colliding message ID cannot overwrite another user's chat message!
    let repo = app.resolve::<ChatRepository>().await;
    let chat_a = repo.create_chat("alice", CreateChat::default()).await?;
    let chat_b = repo.create_chat("bob", CreateChat::default()).await?;
    repo.upsert_message(
        &chat_a.id,
        "alice",
        UpsertChatMessage::new(
            "shared_msg_id",
            "user",
            vec![json!({ "type": "text", "text": "Alice secret" })],
        ),
    )
    .await?;
    assert!(
        repo.upsert_message(
            &chat_b.id,
            "bob",
            UpsertChatMessage::new(
                "shared_msg_id",
                "user",
                vec![json!({ "type": "text", "text": "Bob overwrite" })],
            ),
        )
        .await
        .is_err()
    );
    let alice_msgs = repo.list_messages(&chat_a.id, "alice").await?;
    assert_eq!(alice_msgs.len(), 1);
    assert_eq!(alice_msgs[0].parts.0[0]["text"], "Alice secret");

    Ok(())
}
