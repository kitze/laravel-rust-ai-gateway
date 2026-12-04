use laravel::db::AnyTransaction;

pub async fn migrate(tx: &mut AnyTransaction<'_>) -> laravel::Result<()> {
    tx.schema()
        .create("chat_folders", |table| {
            table.string("id").length(64).primary();
            table.string("user_id").length(128).index();
            table.string("name").length(160);
            table.integer("sort_order").default(0);
            table.timestamps();
        })
        .await?;

    tx.schema()
        .create("chats", |table| {
            table.string("id").length(64).primary();
            table.string("user_id").length(128).index();
            table.string("folder_id").length(64).nullable().index();
            table.string("title").length(200).default("New chat");
            table.boolean("pinned").default(false);
            table.string("provider_id").length(32).nullable();
            table.string("model_id").length(128).nullable();
            table.string("intelligence").length(32).default("standard");
            table.timestamps();

            table.index(["user_id", "pinned"]).name("chats_user_id_pinned_idx");
        })
        .await?;

    tx.schema()
        .create("chat_messages", |table| {
            table.string("id").length(64).primary();
            table.string("chat_id").length(64).index();
            table.string("role").length(32);
            table.json("parts");
            table.json("approval_metadata").nullable();
            table.timestamp("created_at");
        })
        .await
}
