use crate::{AssetRow, StoreError, TaskRow, TaskStore, TASK_COLS};
use rusqlite::{params, OptionalExtension};

#[derive(Debug, Clone)]
pub struct GenerationBatchRow {
    pub id: String,
    pub title: String,
    pub operation: String,
    pub plan_json: String,
    pub seed_policy: String,
    pub retry_of: Option<String>,
    pub created_at: String,
}

#[derive(Debug, Clone)]
pub struct NewGenerationBatch {
    pub id: String,
    pub title: String,
    pub operation: String,
    pub plan_json: String,
    pub seed_policy: String,
    pub retry_of: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ProductionTaskSpec {
    pub id: String,
    pub kind: String,
    pub model_id: String,
    pub params: String,
    pub priority: i64,
}

#[derive(Debug, Clone)]
pub struct NewGenerationBatchTask {
    pub task: ProductionTaskSpec,
    pub batch_index: i64,
}

impl TaskStore {
    pub fn create_generation_batch(
        &mut self,
        batch: &NewGenerationBatch,
        tasks: &[NewGenerationBatchTask],
    ) -> Result<(), StoreError> {
        if tasks.is_empty() {
            return Err(StoreError::Message(
                "a generation batch needs at least one task".into(),
            ));
        }
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO generation_batches
             (id, title, operation, plan_json, seed_policy, retry_of, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, datetime('now'))",
            params![
                batch.id,
                batch.title,
                batch.operation,
                batch.plan_json,
                batch.seed_policy,
                batch.retry_of,
            ],
        )?;
        for row in tasks {
            let task = &row.task;
            tx.execute(
                "INSERT INTO tasks
                 (id, kind, model_id, status, priority, progress, params, created_at, batch_id, batch_index)
                 VALUES (?1, ?2, ?3, 'queued', ?4, 0, ?5, datetime('now'), ?6, ?7)",
                params![
                    task.id,
                    task.kind,
                    task.model_id,
                    task.priority,
                    task.params,
                    batch.id,
                    row.batch_index,
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn get_generation_batch(&self, id: &str) -> Result<Option<GenerationBatchRow>, StoreError> {
        self.conn
            .query_row(
                "SELECT id, title, operation, plan_json, seed_policy, retry_of, created_at
                 FROM generation_batches WHERE id=?1",
                [id],
                read_generation_batch,
            )
            .optional()
            .map_err(StoreError::from)
    }

    pub fn list_generation_batches(
        &self,
        limit: i64,
        offset: i64,
    ) -> Result<Vec<GenerationBatchRow>, StoreError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, title, operation, plan_json, seed_policy, retry_of, created_at
             FROM generation_batches ORDER BY created_at DESC, id DESC LIMIT ?1 OFFSET ?2",
        )?;
        let rows = stmt.query_map([limit, offset], read_generation_batch)?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(StoreError::from)
    }

    pub fn list_batch_tasks(&self, batch_id: &str) -> Result<Vec<TaskRow>, StoreError> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {TASK_COLS} FROM tasks WHERE batch_id=?1 ORDER BY batch_index ASC, created_at ASC"
        ))?;
        let rows = stmt.query_map([batch_id], crate::read_task)?;
        rows.collect::<Result<Vec<_>, _>>()
            .map_err(StoreError::from)
    }

    pub fn set_asset_favorite(
        &self,
        id: &str,
        favorite: bool,
    ) -> Result<Option<AssetRow>, StoreError> {
        let updated = self.conn.execute(
            "UPDATE assets SET metadata=json_set(COALESCE(metadata, '{}'), '$.favorite', json(?2))
             WHERE id=?1",
            params![id, if favorite { "true" } else { "false" }],
        )?;
        if updated == 0 {
            return Ok(None);
        }
        self.get_asset(id)
    }
}

fn read_generation_batch(row: &rusqlite::Row<'_>) -> rusqlite::Result<GenerationBatchRow> {
    Ok(GenerationBatchRow {
        id: row.get(0)?,
        title: row.get(1)?,
        operation: row.get(2)?,
        plan_json: row.get(3)?,
        seed_policy: row.get(4)?,
        retry_of: row.get(5)?,
        created_at: row.get(6)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AssetRow;
    use std::path::PathBuf;

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "danmo-production-{name}-{}-{}.db",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    fn batch(id: &str) -> NewGenerationBatch {
        NewGenerationBatch {
            id: id.into(),
            title: "Product shots".into(),
            operation: "create".into(),
            plan_json: "{}".into(),
            seed_policy: "increment".into(),
            retry_of: None,
        }
    }

    fn task(id: &str, index: i64) -> NewGenerationBatchTask {
        NewGenerationBatchTask {
            batch_index: index,
            task: ProductionTaskSpec {
                id: id.into(),
                kind: "image.generation".into(),
                model_id: "z-image-turbo".into(),
                params: format!(r#"{{"task_id":"{id}","request":{{"n":2}}}}"#),
                priority: 100,
            },
        }
    }

    #[test]
    fn batch_insert_is_atomic_and_preserves_order() {
        let path = temp_path("atomic");
        let mut store = TaskStore::open(&path).unwrap();
        store
            .create_generation_batch(&batch("btx_1"), &[task("tsk_1", 0), task("tsk_2", 1)])
            .unwrap();
        let rows = store.list_batch_tasks("btx_1").unwrap();
        assert_eq!(
            rows.iter().map(|row| row.id.as_str()).collect::<Vec<_>>(),
            ["tsk_1", "tsk_2"]
        );
        assert_eq!(rows[1].batch_id.as_deref(), Some("btx_1"));
        assert_eq!(rows[1].batch_index, Some(1));

        let error =
            store.create_generation_batch(&batch("btx_2"), &[task("tsk_3", 0), task("tsk_1", 1)]);
        assert!(error.is_err());
        assert!(store.get_generation_batch("btx_2").unwrap().is_none());
        assert!(store.get("tsk_3").unwrap().is_none());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn favorite_updates_only_favorite_metadata() {
        let path = temp_path("favorite");
        let store = TaskStore::open(&path).unwrap();
        store
            .insert_asset(&AssetRow {
                id: "ast_1".into(),
                kind: "image".into(),
                mime_type: "image/png".into(),
                file_path: "ast_1.png".into(),
                thumbnail_path: None,
                width: Some(64),
                height: Some(64),
                duration_seconds: None,
                source_task_id: None,
                source_action: Some("create".into()),
                metadata: r#"{"prompt":"keep me"}"#.into(),
                created_at: String::new(),
                parent_asset_id: None,
                relation_type: None,
                group_id: None,
            })
            .unwrap();
        let row = store.set_asset_favorite("ast_1", true).unwrap().unwrap();
        let metadata: serde_json::Value = serde_json::from_str(&row.metadata).unwrap();
        assert_eq!(metadata["favorite"], true);
        assert_eq!(metadata["prompt"], "keep me");
        let row = store.set_asset_favorite("ast_1", false).unwrap().unwrap();
        let metadata: serde_json::Value = serde_json::from_str(&row.metadata).unwrap();
        assert_eq!(metadata["favorite"], false);
        assert_eq!(metadata["prompt"], "keep me");
        let _ = std::fs::remove_file(path);
    }
}
