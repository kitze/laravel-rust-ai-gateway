use laravel::db::Transaction;

pub async fn migrate(tx: &mut Transaction<'_>) -> laravel::Result<()> {
    tx.schema()
        .alter("chat_messages", |table| {
            table.big_integer("sequence").default(0);
            table
                .index(["chat_id", "sequence"])
                .name("chat_messages_chat_sequence_idx");
        })
        .await
}
