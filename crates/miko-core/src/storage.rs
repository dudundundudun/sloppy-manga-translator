use crate::models::{CanonOverride, GlossaryEntry, TextBlock};
use rusqlite::{params, Connection};
use std::path::Path;
use std::sync::Mutex;
use thiserror::Error;
pub mod memory;
mod migration;
pub mod operations;
pub mod workflow;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("Формат или целостность базы не подтверждены. Запись запрещена. Проверьте отдельную резервную копию.")]
    Incompatible,
    #[error("Не удалось подготовить согласованную копию базы")]
    File(#[from] std::io::Error),
    #[error("Не удалось подтвердить владение операцией устройства")]
    Conflict,
    #[error("Ошибка SQLite: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("Ошибка JSON сериализации: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Блокировка БД повреждена")]
    LockPoisoned,
}

#[derive(Debug, Clone, Default)]
pub struct StorageMetrics {
    pub translation_cache_rows: usize,
    pub glossary_rows: usize,
    pub page_state_rows: usize,
    pub canon_override_rows: usize,
}

/// Потокобезопасное локальное хранилище состояния, глоссария и кэша переводов на SQLite WAL.
pub struct StudioDb {
    conn: Mutex<Connection>,
    pub operations: std::sync::Arc<operations::Journal>,
}

impl StudioDb {
    pub fn open(db_path: &Path) -> Result<Self, StorageError> {
        let conn = migration::open(db_path)?;
        let journal = operations::Journal::persistent(db_path)?;
        Self::init_conn(conn, journal)
    }

    pub fn open_in_memory() -> Result<Self, StorageError> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(SCHEMA)?;
        Self::init_conn(conn, operations::Journal::memory()?)
    }

    fn init_conn(conn: Connection, journal: operations::Journal) -> Result<Self, StorageError> {
        conn.execute_batch("PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;")?;
        Ok(Self {
            conn: Mutex::new(conn),
            operations: std::sync::Arc::new(journal),
        })
    }
}

const SCHEMA: &str = "CREATE TABLE IF NOT EXISTS translation_cache (
                 cache_key TEXT PRIMARY KEY,
                 source_text TEXT NOT NULL,
                 target_lang TEXT NOT NULL,
                 translated_text TEXT NOT NULL,
                 model_id TEXT NOT NULL DEFAULT '',
                 updated_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS glossary_entries (
                 scope TEXT NOT NULL,
                 src TEXT NOT NULL,
                 dst TEXT NOT NULL,
                 note TEXT NOT NULL DEFAULT '',
                 PRIMARY KEY (scope, src)
             );
             CREATE TABLE IF NOT EXISTS folder_recovery (
                 slot INTEGER PRIMARY KEY CHECK(slot=1),
                 run_id TEXT NOT NULL, request TEXT NOT NULL,
                 done INTEGER NOT NULL, total INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS page_states (
                 page_key TEXT PRIMARY KEY,
                 clean_state_hash TEXT NOT NULL DEFAULT '',
                 blocks_json TEXT NOT NULL,
                 updated_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS canon_overrides (
                 lang TEXT NOT NULL DEFAULT 'en',
                 id TEXT NOT NULL,
                 json TEXT NOT NULL,
                 enabled INTEGER NOT NULL DEFAULT 1,
                 updated_at INTEGER NOT NULL,
                 PRIMARY KEY (lang, id)
             );
             CREATE TABLE IF NOT EXISTS cache_maintenance (
                name TEXT PRIMARY KEY, version INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS ai_operation (
                id TEXT PRIMARY KEY NOT NULL CHECK(length(id)=32),
                kind TEXT NOT NULL CHECK(kind IN ('gguf','ollama','onnx','load','verify')),
                state TEXT NOT NULL CHECK(state IN ('running','unknown','done','http','oom','failed','stopped')),
                pid INTEGER NOT NULL, started INTEGER NOT NULL, updated INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS ai_device (
                slot INTEGER PRIMARY KEY CHECK(slot=1),
                operation_id TEXT UNIQUE NOT NULL REFERENCES ai_operation(id)
             );
             CREATE TABLE IF NOT EXISTS ai_series (
                id TEXT PRIMARY KEY NOT NULL CHECK(length(id)=32),
                title TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS ai_series_chapter (
                id TEXT PRIMARY KEY NOT NULL CHECK(length(id)=32),
                series_id TEXT NOT NULL REFERENCES ai_series(id) ON DELETE CASCADE,
                order_index INTEGER NOT NULL,
                title TEXT NOT NULL,
                folder_path TEXT NOT NULL,
                target_lang TEXT NOT NULL,
                snapshot_version TEXT NOT NULL DEFAULT '',
                source_rev_digest TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','stale','detached')),
                updated_at INTEGER NOT NULL,
                UNIQUE(series_id, folder_path, target_lang)
             );
             CREATE TABLE IF NOT EXISTS ai_fact (
                id TEXT PRIMARY KEY NOT NULL CHECK(length(id)=32),
                series_id TEXT NOT NULL REFERENCES ai_series(id) ON DELETE CASCADE,
                chapter_binding_id TEXT REFERENCES ai_series_chapter(id) ON DELETE SET NULL,
                kind TEXT NOT NULL CHECK(kind IN ('name','alias','speech','address','term','relation','event','open_thread')),
                entity_key TEXT NOT NULL,
                subject TEXT NOT NULL,
                value TEXT NOT NULL,
                target_lang TEXT NOT NULL DEFAULT 'ru',
                origin TEXT NOT NULL CHECK(origin IN ('extracted','manual','imported')),
                confirmed INTEGER NOT NULL DEFAULT 0 CHECK(confirmed IN (0,1)),
                confidence REAL NOT NULL DEFAULT 0.8,
                status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','needs_review','stale','revoked')),
                manual_note TEXT NOT NULL DEFAULT '',
                version INTEGER NOT NULL DEFAULT 1,
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS ai_fact_source (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact_id TEXT NOT NULL REFERENCES ai_fact(id) ON DELETE CASCADE,
                chapter_binding_id TEXT NOT NULL REFERENCES ai_series_chapter(id) ON DELETE CASCADE,
                chapter_order INTEGER NOT NULL,
                page_name TEXT NOT NULL,
                page_index INTEGER NOT NULL,
                page_revision INTEGER NOT NULL,
                source_fingerprint TEXT NOT NULL DEFAULT '',
                block_id INTEGER,
                quote TEXT NOT NULL DEFAULT '',
                evidence_type TEXT NOT NULL CHECK(evidence_type IN ('original','ocr','translation','observation','user_assertion')),
                snapshot_version TEXT NOT NULL DEFAULT '',
                stale INTEGER NOT NULL DEFAULT 0 CHECK(stale IN (0,1))
             );
             CREATE TABLE IF NOT EXISTS ai_workflow (
                id TEXT PRIMARY KEY NOT NULL CHECK(length(id)=32),
                operation_key TEXT UNIQUE NOT NULL,
                schema_version INTEGER NOT NULL DEFAULT 1,
                preset TEXT NOT NULL,
                title TEXT NOT NULL,
                entry_point TEXT NOT NULL CHECK(entry_point IN ('chat','button')),
                owner_tab TEXT NOT NULL,
                folder_path TEXT NOT NULL,
                target_lang TEXT NOT NULL,
                scope_json TEXT NOT NULL,
                plan_json TEXT NOT NULL,
                plan_hash TEXT NOT NULL,
                options_json TEXT NOT NULL,
                state TEXT NOT NULL CHECK(state IN ('queued','running','waiting_choice','partial','done','stopped','failed')),
                subphase TEXT NOT NULL DEFAULT '',
                uncertain_reason TEXT NOT NULL DEFAULT '',
                folder_run_id TEXT NOT NULL DEFAULT '',
                report_json TEXT NOT NULL DEFAULT '{}',
                created_at INTEGER NOT NULL,
                updated_at INTEGER NOT NULL
             );
             CREATE TABLE IF NOT EXISTS ai_step (
                id TEXT PRIMARY KEY NOT NULL CHECK(length(id)=32),
                workflow_id TEXT NOT NULL REFERENCES ai_workflow(id) ON DELETE CASCADE,
                step_key TEXT NOT NULL,
                phase INTEGER NOT NULL CHECK(phase BETWEEN 1 AND 6),
                action_kind TEXT NOT NULL,
                depends_on_json TEXT NOT NULL DEFAULT '[]',
                enabled INTEGER NOT NULL DEFAULT 1 CHECK(enabled IN (0,1)),
                params_json TEXT NOT NULL DEFAULT '{}',
                input_version_hash TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL CHECK(state IN ('queued','running','waiting_choice','partial','done','stopped','failed','skipped','unavailable')),
                child_operation_id TEXT NOT NULL DEFAULT '',
                checkpoint_json TEXT NOT NULL DEFAULT '{}',
                result_json TEXT NOT NULL DEFAULT '{}',
                error_text TEXT NOT NULL DEFAULT '',
                started_at INTEGER NOT NULL DEFAULT 0,
                updated_at INTEGER NOT NULL DEFAULT 0,
                UNIQUE(workflow_id, step_key)
             );
             CREATE INDEX IF NOT EXISTS idx_ai_series_chapter_series_order ON ai_series_chapter(series_id, order_index);
             CREATE INDEX IF NOT EXISTS idx_ai_series_chapter_folder ON ai_series_chapter(folder_path, target_lang);
             CREATE INDEX IF NOT EXISTS idx_ai_fact_series_status ON ai_fact(series_id, status, target_lang);
             CREATE INDEX IF NOT EXISTS idx_ai_fact_subject ON ai_fact(series_id, subject);
             CREATE INDEX IF NOT EXISTS idx_ai_fact_source_fact ON ai_fact_source(fact_id);
             CREATE INDEX IF NOT EXISTS idx_ai_fact_source_chapter ON ai_fact_source(chapter_binding_id, chapter_order);
             CREATE INDEX IF NOT EXISTS idx_ai_workflow_folder ON ai_workflow(folder_path, target_lang, updated_at);
             CREATE INDEX IF NOT EXISTS idx_ai_workflow_state ON ai_workflow(state, updated_at);
             CREATE INDEX IF NOT EXISTS idx_ai_step_workflow_phase ON ai_step(workflow_id, phase);
             PRAGMA user_version=3;";

impl StudioDb {
    pub fn begin_folder(
        &self,
        id: &str,
        request: &serde_json::Value,
        total: usize,
    ) -> Result<(), StorageError> {
        self.conn.lock().map_err(|_|StorageError::LockPoisoned)?.execute(
            "INSERT OR REPLACE INTO folder_recovery(slot,run_id,request,done,total) VALUES(1,?1,?2,0,?3)",
            params![id,request.to_string(),total])?;
        Ok(())
    }

    pub fn update_folder_progress(&self, id: &str, done: usize) -> Result<(), StorageError> {
        self.conn
            .lock()
            .map_err(|_| StorageError::LockPoisoned)?
            .execute(
                "UPDATE folder_recovery SET done=max(done,?2) WHERE run_id=?1",
                params![id, done],
            )?;
        Ok(())
    }

    pub fn folder_recovery(&self) -> Result<Option<serde_json::Value>, StorageError> {
        use rusqlite::OptionalExtension;
        let row = self
            .conn
            .lock()
            .map_err(|_| StorageError::LockPoisoned)?
            .query_row(
                "SELECT run_id,request,done,total FROM folder_recovery WHERE slot=1",
                [],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, usize>(2)?,
                        r.get::<_, usize>(3)?,
                    ))
                },
            )
            .optional()?;
        let Some((id, request, done, total)) = row else {
            return Ok(None);
        };
        let request: serde_json::Value = serde_json::from_str(&request)?;
        Ok(Some(
            serde_json::json!({"run_id":id,"request":request,"done":done,"total":total}),
        ))
    }

    pub fn finish_folder(&self, id: &str) -> Result<(), StorageError> {
        self.conn
            .lock()
            .map_err(|_| StorageError::LockPoisoned)?
            .execute("DELETE FROM folder_recovery WHERE run_id=?1", [id])?;
        Ok(())
    }

    fn unix_ts() -> i64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    }

    pub fn get_cached_translation(&self, cache_key: &str) -> Result<Option<String>, StorageError> {
        Ok(self
            .get_cached_translation_with_model(cache_key)?
            .map(|(text, _)| text))
    }

    pub fn get_cached_translation_with_model(
        &self,
        cache_key: &str,
    ) -> Result<Option<(String, String)>, StorageError> {
        let guard = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = guard.prepare(
            "SELECT translated_text, model_id FROM translation_cache WHERE cache_key = ?1",
        )?;
        let mut rows = stmt.query(params![cache_key])?;
        if let Some(row) = rows.next()? {
            Ok(Some((row.get(0)?, row.get(1)?)))
        } else {
            Ok(None)
        }
    }

    pub fn put_cached_translation(
        &self,
        cache_key: &str,
        source_text: &str,
        target_lang: &str,
        translated_text: &str,
        model_id: &str,
    ) -> Result<(), StorageError> {
        let guard = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        guard.execute(
            "INSERT INTO translation_cache (cache_key, source_text, target_lang, translated_text, model_id, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(cache_key) DO UPDATE SET
               translated_text = excluded.translated_text,
               model_id = excluded.model_id,
               updated_at = excluded.updated_at",
            params![
                cache_key,
                source_text,
                target_lang,
                translated_text,
                model_id,
                Self::unix_ts()
            ],
        )?;
        Ok(())
    }

    pub fn replace_glossary(
        &self,
        scope: &str,
        entries: &[GlossaryEntry],
    ) -> Result<(), StorageError> {
        let mut guard = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = guard.transaction()?;
        tx.execute(
            "DELETE FROM glossary_entries WHERE scope = ?1",
            params![scope],
        )?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO glossary_entries (scope, src, dst, note) VALUES (?1, ?2, ?3, ?4)",
            )?;
            for e in entries {
                let s = e.src.trim();
                let d = e.dst.trim();
                if s.is_empty() || d.is_empty() {
                    continue;
                }
                stmt.execute(params![scope, s, d, e.note.trim()])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn load_glossary(&self, scope: &str) -> Result<Vec<GlossaryEntry>, StorageError> {
        let guard = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = guard.prepare(
            "SELECT src, dst, note FROM glossary_entries WHERE scope = ?1 ORDER BY rowid ASC",
        )?;
        let mut rows = stmt.query(params![scope])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(GlossaryEntry {
                src: row.get(0)?,
                dst: row.get(1)?,
                note: row.get(2)?,
            });
        }
        Ok(out)
    }

    pub fn save_page_state(
        &self,
        page_key: &str,
        clean_state_hash: &str,
        blocks: &[TextBlock],
    ) -> Result<(), StorageError> {
        let blocks_json = serde_json::to_string(blocks)?;
        let guard = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        guard.execute(
            "INSERT INTO page_states (page_key, clean_state_hash, blocks_json, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(page_key) DO UPDATE SET
               clean_state_hash = excluded.clean_state_hash,
               blocks_json = excluded.blocks_json,
               updated_at = excluded.updated_at",
            params![page_key, clean_state_hash, blocks_json, Self::unix_ts()],
        )?;
        Ok(())
    }

    pub fn load_page_state(
        &self,
        page_key: &str,
    ) -> Result<Option<(String, Vec<TextBlock>)>, StorageError> {
        let guard = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = guard
            .prepare("SELECT clean_state_hash, blocks_json FROM page_states WHERE page_key = ?1")?;
        let mut rows = stmt.query(params![page_key])?;
        if let Some(row) = rows.next()? {
            let hash: String = row.get(0)?;
            let raw_json: String = row.get(1)?;
            let blocks: Vec<TextBlock> = serde_json::from_str(&raw_json)?;
            Ok(Some((hash, blocks)))
        } else {
            Ok(None)
        }
    }

    /// Run a policy migration once. A failed pass leaves its old version in place.
    /// New translations are also checked by the client on both lookup and insertion.
    pub fn purge_refusal_cache<F: Fn(&str) -> bool>(
        &self,
        is_bad: F,
    ) -> Result<usize, StorageError> {
        const POLICY: i64 = 2;
        let mut guard = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = guard.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS cache_maintenance (
            name TEXT PRIMARY KEY, version INTEGER NOT NULL
        )",
        )?;
        let applied: i64 = tx.query_row(
            "SELECT COALESCE(MAX(version),0) FROM cache_maintenance WHERE name='refusals'",
            [],
            |row| row.get(0),
        )?;
        if applied >= POLICY {
            return Ok(0);
        }
        let mut removed = 0;
        {
            let mut scan=tx.prepare("SELECT rowid, translated_text FROM translation_cache WHERE rowid > ?1 ORDER BY rowid LIMIT 512")?;
            let mut delete = tx.prepare("DELETE FROM translation_cache WHERE rowid=?1")?;
            let mut cursor = i64::MIN;
            loop {
                let mut reject = Vec::new();
                let mut seen = 0;
                {
                    let mut rows = scan.query([cursor])?;
                    while let Some(row) = rows.next()? {
                        cursor = row.get(0)?;
                        let text = row.get_ref(1)?.as_str().map_err(|e| {
                            rusqlite::Error::FromSqlConversionFailure(
                                1,
                                rusqlite::types::Type::Text,
                                Box::new(e),
                            )
                        })?;
                        if text.trim().is_empty() || is_bad(text) {
                            reject.push(cursor);
                        }
                        seen += 1;
                    }
                }
                for rowid in reject {
                    removed += delete.execute([rowid])?;
                }
                if seen < 512 {
                    break;
                }
            }
        }
        tx.execute(
            "INSERT OR REPLACE INTO cache_maintenance(name,version) VALUES('refusals',?1)",
            [POLICY],
        )?;
        tx.commit()?;
        Ok(removed)
    }

    pub fn load_canon_overrides(&self, lang: &str) -> Result<Vec<CanonOverride>, StorageError> {
        let lang_norm = lang.trim().to_ascii_lowercase();
        let guard = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let mut stmt = guard.prepare(
            "SELECT id, json, enabled FROM canon_overrides WHERE lang = ?1 ORDER BY rowid ASC",
        )?;
        let mut rows = stmt.query(params![lang_norm])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let id: String = row.get(0)?;
            let raw_json: String = row.get(1)?;
            let enabled_i: i64 = row.get(2)?;
            if let Ok(mut parsed) = serde_json::from_str::<CanonOverride>(&raw_json) {
                parsed.id = id;
                parsed.enabled = enabled_i != 0;
                out.push(parsed);
            }
        }
        Ok(out)
    }

    pub fn replace_canon_overrides(
        &self,
        lang: &str,
        overrides: &[CanonOverride],
    ) -> Result<(), StorageError> {
        let lang_norm = lang.trim().to_ascii_lowercase();
        let mut guard = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let tx = guard.transaction()?;
        tx.execute(
            "DELETE FROM canon_overrides WHERE lang = ?1",
            params![lang_norm],
        )?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO canon_overrides (lang, id, json, enabled, updated_at) VALUES (?1, ?2, ?3, ?4, ?5)",
            )?;
            let ts = Self::unix_ts();
            for ov in overrides {
                let id = ov.id.trim();
                if id.is_empty() {
                    continue;
                }
                let raw_json = serde_json::to_string(ov)?;
                let en_flag = if ov.enabled { 1i64 } else { 0i64 };
                stmt.execute(params![lang_norm, id, raw_json, en_flag, ts])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn metrics(&self) -> Result<StorageMetrics, StorageError> {
        let guard = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        let t_rows: i64 =
            guard.query_row("SELECT COUNT(*) FROM translation_cache", [], |r| r.get(0))?;
        let g_rows: i64 =
            guard.query_row("SELECT COUNT(*) FROM glossary_entries", [], |r| r.get(0))?;
        let p_rows: i64 = guard.query_row("SELECT COUNT(*) FROM page_states", [], |r| r.get(0))?;
        let c_rows: i64 =
            guard.query_row("SELECT COUNT(*) FROM canon_overrides", [], |r| r.get(0))?;
        Ok(StorageMetrics {
            translation_cache_rows: t_rows.max(0) as usize,
            glossary_rows: g_rows.max(0) as usize,
            page_state_rows: p_rows.max(0) as usize,
            canon_override_rows: c_rows.max(0) as usize,
        })
    }
}

#[cfg(test)]
mod maintenance_tests {
    use super::*;
    #[test]
    fn refusal_cleanup_is_paged_and_versioned() {
        let db = StudioDb::open_in_memory().unwrap();
        for i in 0..1031 {
            db.put_cached_translation(
                &i.to_string(),
                "src",
                "en",
                if i % 3 == 0 { "bad" } else { "ok" },
                "model",
            )
            .unwrap();
        }
        assert_eq!(db.purge_refusal_cache(|s| s == "bad").unwrap(), 344);
        assert_eq!(
            db.purge_refusal_cache(|_| panic!("old rows scanned twice"))
                .unwrap(),
            0
        );
        assert!(db.get_cached_translation("1029").unwrap().is_none());
        assert_eq!(
            db.get_cached_translation("1030").unwrap().as_deref(),
            Some("ok")
        );
    }
}
