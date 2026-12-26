//! MA-09 Series Memory persistence over SQLite WAL (`ai_series`,
//! `ai_series_chapter`, `ai_fact`, `ai_fact_source`).
//!
//! Enforces strict series isolation, explicit chapter binding/order (never
//! auto-merging by folder or title), R07 source evidence, manual precedence
//! with explicit manual-conflict reporting, spoiler boundary filtering before
//! search, and deterministic R07 signature computation.
use super::{StorageError, StudioDb};
use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    time::Instant,
};

pub const FACT_KINDS: [&str; 8] = [
    "name",
    "alias",
    "speech",
    "address",
    "term",
    "relation",
    "event",
    "open_thread",
];

pub const FACT_ORIGINS: [&str; 3] = ["extracted", "manual", "imported"];

pub const EVIDENCE_TYPES: [&str; 5] = [
    "original",
    "ocr",
    "translation",
    "observation",
    "user_assertion",
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeriesRecord {
    pub id: String,
    pub title: String,
    pub notes: String,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeriesChapterRecord {
    pub id: String,
    pub series_id: String,
    pub order_index: i64,
    pub title: String,
    pub folder_path: String,
    pub target_lang: String,
    pub snapshot_version: String,
    pub source_rev_digest: String,
    pub status: String,
    pub updated_at: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemorySourceRecord {
    pub id: i64,
    pub fact_id: String,
    pub chapter_binding_id: String,
    pub chapter_order: i64,
    pub page_name: String,
    pub page_index: i64,
    pub page_revision: i64,
    pub source_fingerprint: String,
    pub block_id: Option<i64>,
    pub quote: String,
    pub evidence_type: String,
    pub snapshot_version: String,
    pub stale: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemorySourceInput {
    pub chapter_binding_id: String,
    pub chapter_order: i64,
    pub page_name: String,
    pub page_index: i64,
    pub page_revision: i64,
    pub source_fingerprint: String,
    pub block_id: Option<i64>,
    pub quote: String,
    pub evidence_type: String,
    pub snapshot_version: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryFactRecord {
    pub id: String,
    pub series_id: String,
    pub chapter_binding_id: Option<String>,
    pub kind: String,
    pub entity_key: String,
    pub subject: String,
    pub value: String,
    pub target_lang: String,
    pub origin: String,
    pub confirmed: bool,
    pub confidence: f64,
    pub status: String,
    pub manual_note: String,
    pub version: i64,
    pub created_at: i64,
    pub updated_at: i64,
    pub sources: Vec<MemorySourceRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpsertFactInput {
    pub id: Option<String>,
    pub series_id: String,
    pub chapter_binding_id: Option<String>,
    pub kind: String,
    pub entity_key: String,
    pub subject: String,
    pub value: String,
    pub target_lang: String,
    pub origin: String,
    pub confirmed: bool,
    pub confidence: f64,
    pub manual_note: String,
    pub sources: Vec<MemorySourceInput>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ManualConflict {
    pub entity_key: String,
    pub kind: String,
    pub subject: String,
    pub versions: Vec<MemoryFactRecord>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MemoryQueryParams {
    pub series_id: String,
    pub target_lang: Option<String>,
    /// Inclusive spoiler boundary: only facts evidenced at `chapter_order <= max_order_index`.
    pub max_order_index: Option<i64>,
    pub query: Option<String>,
    pub kinds: Vec<String>,
    pub include_unconfirmed: bool,
    pub limit: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryQueryResult {
    pub series_id: String,
    pub max_order_index: Option<i64>,
    pub facts: Vec<MemoryFactRecord>,
    pub conflicts: Vec<ManualConflict>,
    pub query_ms: u64,
    pub total_active_in_series: usize,
    pub empty_reason: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MemoryStats {
    pub series_count: usize,
    pub chapters_count: usize,
    pub facts_count: usize,
    pub sources_count: usize,
    pub approx_bytes: usize,
}

fn new_hex_id() -> Result<String, StorageError> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|_| StorageError::Incompatible)?;
    Ok(hex::encode(bytes))
}

pub fn validate_fact_kind(kind: &str) -> bool {
    FACT_KINDS.contains(&kind)
}

pub fn validate_fact_origin(origin: &str) -> bool {
    FACT_ORIGINS.contains(&origin)
}

pub fn validate_evidence_type(ev: &str) -> bool {
    EVIDENCE_TYPES.contains(&ev)
}

/// R07.6 deterministic signature covering sorted allowed fact IDs, versions,
/// contents, target language, order boundary, name_lock policy, and prompt version.
pub fn compute_r07_memory_signature(
    series_id: &str,
    target_lang: &str,
    max_order_index: Option<i64>,
    name_lock: bool,
    prompt_version: &str,
    facts: &[MemoryFactRecord],
) -> String {
    if facts.is_empty() {
        return String::new();
    }
    let mut ordered: Vec<&MemoryFactRecord> = facts.iter().collect();
    ordered.sort_by(|a, b| a.id.cmp(&b.id).then_with(|| a.version.cmp(&b.version)));
    let mut hasher = Sha256::new();
    hasher.update(b"miko-r07-mem-v1|");
    hasher.update(series_id.as_bytes());
    hasher.update(b"|");
    hasher.update(target_lang.trim().to_ascii_lowercase().as_bytes());
    hasher.update(b"|");
    hasher.update(
        max_order_index
            .map(|n| n.to_string())
            .unwrap_or_else(|| "all".into())
            .as_bytes(),
    );
    hasher.update(if name_lock { b"|nl1|" } else { b"|nl0|" });
    hasher.update(prompt_version.as_bytes());
    for f in ordered {
        hasher.update(b"\n");
        hasher.update(f.id.as_bytes());
        hasher.update(b":");
        hasher.update(f.version.to_string().as_bytes());
        hasher.update(b":");
        hasher.update(f.kind.as_bytes());
        hasher.update(b":");
        hasher.update(f.entity_key.as_bytes());
        hasher.update(b":");
        hasher.update(f.subject.as_bytes());
        hasher.update(b"=");
        hasher.update(f.value.as_bytes());
        hasher.update(b":");
        hasher.update(f.origin.as_bytes());
    }
    hex::encode(hasher.finalize())[..32].to_owned()
}

/// Formats verified facts compactly for local-only translation prompts (R07.6).
pub fn format_memory_prompt_block(facts: &[MemoryFactRecord]) -> String {
    if facts.is_empty() {
        return String::new();
    }
    let mut lines = Vec::with_capacity(facts.len().min(32));
    for f in facts.iter().take(32) {
        let src_tag = f
            .sources
            .first()
            .map(|s| format!("ch#{}:{}", s.chapter_order, s.page_name))
            .unwrap_or_else(|| "manual".into());
        let mark = if f.origin == "manual" {
            "manual"
        } else {
            "verified"
        };
        lines.push(format!(
            "- [{}|{}|{}] {} => {}",
            f.kind, mark, src_tag, f.subject, f.value
        ));
    }
    lines.join("\n")
}

impl StudioDb {
    pub fn memory_stats(&self) -> Result<MemoryStats, StorageError> {
        let conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let series_count: usize = conn
            .query_row("SELECT COUNT(*) FROM ai_series", [], |r| r.get(0))
            .unwrap_or(0);
        let chapters_count: usize = conn
            .query_row("SELECT COUNT(*) FROM ai_series_chapter", [], |r| r.get(0))
            .unwrap_or(0);
        let facts_count: usize = conn
            .query_row("SELECT COUNT(*) FROM ai_fact", [], |r| r.get(0))
            .unwrap_or(0);
        let sources_count: usize = conn
            .query_row("SELECT COUNT(*) FROM ai_fact_source", [], |r| r.get(0))
            .unwrap_or(0);
        let approx_bytes: usize = conn
            .query_row(
                "SELECT COALESCE(SUM(length(subject)+length(value)+length(manual_note)+64),0) FROM ai_fact",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        Ok(MemoryStats {
            series_count,
            chapters_count,
            facts_count,
            sources_count,
            approx_bytes,
        })
    }

    pub fn create_series(&self, title: &str, notes: &str) -> Result<SeriesRecord, StorageError> {
        let title = title.trim();
        if title.is_empty() || title.len() > 200 {
            return Err(StorageError::Conflict);
        }
        let id = new_hex_id()?;
        let now = Self::unix_ts();
        let conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        conn.execute(
            "INSERT INTO ai_series(id, title, notes, created_at, updated_at) VALUES(?1,?2,?3,?4,?5)",
            params![id, title, notes.trim(), now, now],
        )?;
        Ok(SeriesRecord {
            id,
            title: title.to_owned(),
            notes: notes.trim().to_owned(),
            created_at: now,
            updated_at: now,
        })
    }

    pub fn get_series(&self, series_id: &str) -> Result<Option<SeriesRecord>, StorageError> {
        let conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        conn.query_row(
            "SELECT id, title, notes, created_at, updated_at FROM ai_series WHERE id=?1",
            [series_id],
            |r| {
                Ok(SeriesRecord {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    notes: r.get(2)?,
                    created_at: r.get(3)?,
                    updated_at: r.get(4)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    pub fn list_series(&self) -> Result<Vec<SeriesRecord>, StorageError> {
        let conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            "SELECT id, title, notes, created_at, updated_at FROM ai_series ORDER BY created_at ASC, id ASC",
        )?;
        let rows = stmt
            .query_map([], |r| {
                Ok(SeriesRecord {
                    id: r.get(0)?,
                    title: r.get(1)?,
                    notes: r.get(2)?,
                    created_at: r.get(3)?,
                    updated_at: r.get(4)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn list_series_chapters(
        &self,
        series_id: &str,
    ) -> Result<Vec<SeriesChapterRecord>, StorageError> {
        let conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            "SELECT id, series_id, order_index, title, folder_path, target_lang,
                    snapshot_version, source_rev_digest, status, updated_at
             FROM ai_series_chapter
             WHERE series_id=?1
             ORDER BY order_index ASC, id ASC",
        )?;
        let rows = stmt
            .query_map([series_id], |r| {
                Ok(SeriesChapterRecord {
                    id: r.get(0)?,
                    series_id: r.get(1)?,
                    order_index: r.get(2)?,
                    title: r.get(3)?,
                    folder_path: r.get(4)?,
                    target_lang: r.get(5)?,
                    snapshot_version: r.get(6)?,
                    source_rev_digest: r.get(7)?,
                    status: r.get(8)?,
                    updated_at: r.get(9)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn find_chapter_binding_by_folder(
        &self,
        folder_path: &str,
        target_lang: &str,
    ) -> Result<Vec<SeriesChapterRecord>, StorageError> {
        let conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            "SELECT id, series_id, order_index, title, folder_path, target_lang,
                    snapshot_version, source_rev_digest, status, updated_at
             FROM ai_series_chapter
             WHERE folder_path=?1 AND target_lang=?2 AND status!='detached'
             ORDER BY order_index ASC, id ASC",
        )?;
        let rows = stmt
            .query_map(params![folder_path, target_lang], |r| {
                Ok(SeriesChapterRecord {
                    id: r.get(0)?,
                    series_id: r.get(1)?,
                    order_index: r.get(2)?,
                    title: r.get(3)?,
                    folder_path: r.get(4)?,
                    target_lang: r.get(5)?,
                    snapshot_version: r.get(6)?,
                    source_rev_digest: r.get(7)?,
                    status: r.get(8)?,
                    updated_at: r.get(9)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Explicitly binds a chapter to a series, or updates its order/folder path
    /// (rebind after move). Keeps `ai_fact_source.chapter_order` synchronized.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_or_update_chapter(
        &self,
        binding_id: Option<&str>,
        series_id: &str,
        order_index: i64,
        title: &str,
        folder_path: &str,
        target_lang: &str,
        snapshot_version: &str,
        source_rev_digest: &str,
    ) -> Result<SeriesChapterRecord, StorageError> {
        let now = Self::unix_ts();
        let mut conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let tx = conn.transaction()?;
        let id = if let Some(bid) = binding_id {
            let exists: i64 = tx.query_row(
                "SELECT COUNT(*) FROM ai_series_chapter WHERE id=?1 AND series_id=?2",
                params![bid, series_id],
                |r| r.get(0),
            )?;
            if exists == 0 {
                return Err(StorageError::Conflict);
            }
            tx.execute(
                "UPDATE ai_series_chapter
                 SET order_index=?1, title=?2, folder_path=?3, target_lang=?4,
                     snapshot_version=?5, source_rev_digest=?6, status='active', updated_at=?7
                 WHERE id=?8 AND series_id=?9",
                params![
                    order_index,
                    title.trim(),
                    folder_path,
                    target_lang,
                    snapshot_version,
                    source_rev_digest,
                    now,
                    bid,
                    series_id
                ],
            )?;
            // Keep denormalized chapter_order synchronized for spoiler queries.
            tx.execute(
                "UPDATE ai_fact_source SET chapter_order=?1 WHERE chapter_binding_id=?2",
                params![order_index, bid],
            )?;
            bid.to_owned()
        } else {
            let new_id = new_hex_id()?;
            tx.execute(
                "INSERT INTO ai_series_chapter(
                    id, series_id, order_index, title, folder_path, target_lang,
                    snapshot_version, source_rev_digest, status, updated_at
                 ) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,'active',?9)",
                params![
                    new_id,
                    series_id,
                    order_index,
                    title.trim(),
                    folder_path,
                    target_lang,
                    snapshot_version,
                    source_rev_digest,
                    now
                ],
            )?;
            new_id
        };
        tx.execute(
            "UPDATE ai_series SET updated_at=?1 WHERE id=?2",
            params![now, series_id],
        )?;
        tx.commit()?;
        Ok(SeriesChapterRecord {
            id,
            series_id: series_id.to_owned(),
            order_index,
            title: title.trim().to_owned(),
            folder_path: folder_path.to_owned(),
            target_lang: target_lang.to_owned(),
            snapshot_version: snapshot_version.to_owned(),
            source_rev_digest: source_rev_digest.to_owned(),
            status: "active".into(),
            updated_at: now,
        })
    }

    /// Detaches a chapter binding and invalidates dependent facts:
    /// - extracted facts tied to this chapter become `stale` (excluded from queries)
    /// - manual facts tied to this chapter become `needs_review` (preserved for human check!)
    pub fn unbind_chapter(
        &self,
        series_id: &str,
        binding_id: &str,
    ) -> Result<(usize, usize), StorageError> {
        let now = Self::unix_ts();
        let mut conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let tx = conn.transaction()?;
        let changed = tx.execute(
            "UPDATE ai_series_chapter SET status='detached', updated_at=?1
             WHERE id=?2 AND series_id=?3",
            params![now, binding_id, series_id],
        )?;
        if changed == 0 {
            return Err(StorageError::Conflict);
        }
        tx.execute(
            "UPDATE ai_fact_source SET stale=1 WHERE chapter_binding_id=?1",
            [binding_id],
        )?;
        let stale_extracted = tx.execute(
            "UPDATE ai_fact SET status='stale', version=version+1, updated_at=?1
             WHERE series_id=?2 AND origin!='manual' AND status='active'
               AND (chapter_binding_id=?3 OR id IN (SELECT fact_id FROM ai_fact_source WHERE chapter_binding_id=?3))",
            params![now, series_id, binding_id],
        )?;
        let manual_review = tx.execute(
            "UPDATE ai_fact SET status='needs_review', version=version+1, updated_at=?1
             WHERE series_id=?2 AND origin='manual' AND status='active'
               AND (chapter_binding_id=?3 OR id IN (SELECT fact_id FROM ai_fact_source WHERE chapter_binding_id=?3))",
            params![now, series_id, binding_id],
        )?;
        tx.execute(
            "UPDATE ai_series SET updated_at=?1 WHERE id=?2",
            params![now, series_id],
        )?;
        tx.commit()?;
        Ok((stale_extracted, manual_review))
    }

    /// Marks a chapter and its dependent facts stale when source bytes or
    /// snapshot version drift (X03), keeping manual notes as `needs_review`.
    pub fn mark_chapter_stale(
        &self,
        series_id: &str,
        binding_id: &str,
    ) -> Result<(usize, usize), StorageError> {
        let now = Self::unix_ts();
        let mut conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let tx = conn.transaction()?;
        tx.execute(
            "UPDATE ai_series_chapter SET status='stale', updated_at=?1
             WHERE id=?2 AND series_id=?3",
            params![now, binding_id, series_id],
        )?;
        tx.execute(
            "UPDATE ai_fact_source SET stale=1 WHERE chapter_binding_id=?1",
            [binding_id],
        )?;
        let stale_extracted = tx.execute(
            "UPDATE ai_fact SET status='stale', version=version+1, updated_at=?1
             WHERE series_id=?2 AND origin!='manual' AND status='active'
               AND (chapter_binding_id=?3 OR id IN (SELECT fact_id FROM ai_fact_source WHERE chapter_binding_id=?3))",
            params![now, series_id, binding_id],
        )?;
        let manual_review = tx.execute(
            "UPDATE ai_fact SET status='needs_review', version=version+1, updated_at=?1
             WHERE series_id=?2 AND origin='manual' AND status='active'
               AND (chapter_binding_id=?3 OR id IN (SELECT fact_id FROM ai_fact_source WHERE chapter_binding_id=?3))",
            params![now, series_id, binding_id],
        )?;
        tx.commit()?;
        Ok((stale_extracted, manual_review))
    }

    pub fn upsert_memory_fact(
        &self,
        input: &UpsertFactInput,
    ) -> Result<MemoryFactRecord, StorageError> {
        if !validate_fact_kind(&input.kind) || !validate_fact_origin(&input.origin) {
            return Err(StorageError::Conflict);
        }
        for s in &input.sources {
            if !validate_evidence_type(&s.evidence_type) {
                return Err(StorageError::Conflict);
            }
        }
        let subject = input.subject.trim();
        let value = input.value.trim();
        let entity_key = input.entity_key.trim();
        if subject.is_empty() || value.is_empty() || entity_key.is_empty() {
            return Err(StorageError::Conflict);
        }
        let now = Self::unix_ts();
        let mut conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let tx = conn.transaction()?;
        let (fact_id, version, created_at) = if let Some(ref fid) = input.id {
            let prev: Option<(i64, i64)> = tx
                .query_row(
                    "SELECT version, created_at FROM ai_fact WHERE id=?1 AND series_id=?2",
                    params![fid, input.series_id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            let Some((old_ver, old_created)) = prev else {
                return Err(StorageError::Conflict);
            };
            let new_ver = old_ver + 1;
            tx.execute(
                "UPDATE ai_fact
                 SET chapter_binding_id=?1, kind=?2, entity_key=?3, subject=?4, value=?5,
                     target_lang=?6, origin=?7, confirmed=?8, confidence=?9, status='active',
                     manual_note=?10, version=?11, updated_at=?12
                 WHERE id=?13 AND series_id=?14",
                params![
                    input.chapter_binding_id,
                    input.kind,
                    entity_key,
                    subject,
                    value,
                    input.target_lang,
                    input.origin,
                    i64::from(input.confirmed),
                    input.confidence.clamp(0.0, 1.0),
                    input.manual_note.trim(),
                    new_ver,
                    now,
                    fid,
                    input.series_id
                ],
            )?;
            if !input.sources.is_empty() {
                tx.execute("DELETE FROM ai_fact_source WHERE fact_id=?1", [fid])?;
            }
            (fid.clone(), new_ver, old_created)
        } else {
            let new_id = new_hex_id()?;
            tx.execute(
                "INSERT INTO ai_fact(
                    id, series_id, chapter_binding_id, kind, entity_key, subject, value,
                    target_lang, origin, confirmed, confidence, status, manual_note,
                    version, created_at, updated_at
                 ) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,'active',?12,1,?13,?14)",
                params![
                    new_id,
                    input.series_id,
                    input.chapter_binding_id,
                    input.kind,
                    entity_key,
                    subject,
                    value,
                    input.target_lang,
                    input.origin,
                    i64::from(input.confirmed),
                    input.confidence.clamp(0.0, 1.0),
                    input.manual_note.trim(),
                    now,
                    now
                ],
            )?;
            (new_id, 1, now)
        };

        for s in &input.sources {
            tx.execute(
                "INSERT INTO ai_fact_source(
                    fact_id, chapter_binding_id, chapter_order, page_name, page_index,
                    page_revision, source_fingerprint, block_id, quote, evidence_type,
                    snapshot_version, stale
                 ) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,0)",
                params![
                    fact_id,
                    s.chapter_binding_id,
                    s.chapter_order,
                    s.page_name,
                    s.page_index,
                    s.page_revision,
                    s.source_fingerprint,
                    s.block_id,
                    s.quote,
                    s.evidence_type,
                    s.snapshot_version
                ],
            )?;
        }

        let mut sources = Vec::new();
        {
            let mut stmt = tx.prepare(
                "SELECT id, fact_id, chapter_binding_id, chapter_order, page_name, page_index,
                        page_revision, source_fingerprint, block_id, quote, evidence_type,
                        snapshot_version, stale
                 FROM ai_fact_source WHERE fact_id=?1 ORDER BY chapter_order ASC, page_index ASC, id ASC",
            )?;
            let rows = stmt
                .query_map([&fact_id], |r| {
                    Ok(MemorySourceRecord {
                        id: r.get(0)?,
                        fact_id: r.get(1)?,
                        chapter_binding_id: r.get(2)?,
                        chapter_order: r.get(3)?,
                        page_name: r.get(4)?,
                        page_index: r.get(5)?,
                        page_revision: r.get(6)?,
                        source_fingerprint: r.get(7)?,
                        block_id: r.get(8)?,
                        quote: r.get(9)?,
                        evidence_type: r.get(10)?,
                        snapshot_version: r.get(11)?,
                        stale: r.get::<_, i64>(12)? != 0,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;
            sources.extend(rows);
        }

        tx.execute(
            "UPDATE ai_series SET updated_at=?1 WHERE id=?2",
            params![now, input.series_id],
        )?;
        tx.commit()?;

        Ok(MemoryFactRecord {
            id: fact_id,
            series_id: input.series_id.clone(),
            chapter_binding_id: input.chapter_binding_id.clone(),
            kind: input.kind.clone(),
            entity_key: entity_key.to_owned(),
            subject: subject.to_owned(),
            value: value.to_owned(),
            target_lang: input.target_lang.clone(),
            origin: input.origin.clone(),
            confirmed: input.confirmed,
            confidence: input.confidence.clamp(0.0, 1.0),
            status: "active".into(),
            manual_note: input.manual_note.trim().to_owned(),
            version,
            created_at,
            updated_at: now,
            sources,
        })
    }

    /// Spoiler-safe indexed SQLite query (MA-09.3):
    /// 1. Restricts strictly to `series_id`, `status='active'`, `target_lang`, and
    ///    `chapter_order <= max_order_index` BEFORE text matching.
    /// 2. Enforces manual precedence over extracted facts for the same `(entity_key, kind, subject)`.
    /// 3. Detects and returns BOTH versions when two manual facts conflict!
    pub fn query_memory(
        &self,
        params_in: &MemoryQueryParams,
    ) -> Result<MemoryQueryResult, StorageError> {
        let t0 = Instant::now();
        let limit = if params_in.limit == 0 {
            32
        } else {
            params_in.limit.clamp(1, 64)
        };
        let conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;

        let total_active_in_series: usize = conn
            .query_row(
                "SELECT COUNT(*) FROM ai_fact WHERE series_id=?1 AND status='active'",
                [&params_in.series_id],
                |r| r.get(0),
            )
            .unwrap_or(0);

        // Fetch candidate active facts in this series strictly respecting spoiler boundary
        // BEFORE any text search (uses idx_ai_fact_series_status & idx_ai_fact_source_fact).
        let mut stmt = conn.prepare(
            "SELECT f.id, f.series_id, f.chapter_binding_id, f.kind, f.entity_key, f.subject,
                    f.value, f.target_lang, f.origin, f.confirmed, f.confidence, f.status,
                    f.manual_note, f.version, f.created_at, f.updated_at
             FROM ai_fact f
             WHERE f.series_id = ?1
               AND f.status = 'active'
               AND (?2 IS NULL OR f.target_lang = ?2)
               AND (?3 = 1 OR f.confirmed = 1 OR f.origin = 'manual')
               AND (
                    ?4 IS NULL
                    OR EXISTS (
                        SELECT 1 FROM ai_fact_source s
                        JOIN ai_series_chapter c ON c.id = s.chapter_binding_id
                        WHERE s.fact_id = f.id
                          AND s.stale = 0
                          AND c.status = 'active'
                          AND c.order_index <= ?4
                    )
                    OR (
                        f.origin = 'manual'
                        AND NOT EXISTS (SELECT 1 FROM ai_fact_source s WHERE s.fact_id = f.id)
                        AND (
                            f.chapter_binding_id IS NULL
                            OR EXISTS (
                                SELECT 1 FROM ai_series_chapter c
                                WHERE c.id = f.chapter_binding_id
                                  AND c.status = 'active'
                                  AND c.order_index <= ?4
                            )
                        )
                    )
               )
             ORDER BY (CASE WHEN f.origin = 'manual' THEN 0 ELSE 1 END) ASC,
                      f.confirmed DESC,
                      f.updated_at DESC,
                      f.id ASC",
        )?;

        let mut raw_facts = stmt
            .query_map(
                params![
                    params_in.series_id,
                    params_in.target_lang,
                    i64::from(params_in.include_unconfirmed),
                    params_in.max_order_index
                ],
                |r| {
                    Ok(MemoryFactRecord {
                        id: r.get(0)?,
                        series_id: r.get(1)?,
                        chapter_binding_id: r.get(2)?,
                        kind: r.get(3)?,
                        entity_key: r.get(4)?,
                        subject: r.get(5)?,
                        value: r.get(6)?,
                        target_lang: r.get(7)?,
                        origin: r.get(8)?,
                        confirmed: r.get::<_, i64>(9)? != 0,
                        confidence: r.get(10)?,
                        status: r.get(11)?,
                        manual_note: r.get(12)?,
                        version: r.get(13)?,
                        created_at: r.get(14)?,
                        updated_at: r.get(15)?,
                        sources: Vec::new(),
                    })
                },
            )?
            .collect::<Result<Vec<_>, _>>()?;

        // Load strictly in-boundary, non-stale sources for each candidate fact.
        let mut src_stmt = conn.prepare(
            "SELECT s.id, s.fact_id, s.chapter_binding_id, c.order_index, s.page_name,
                    s.page_index, s.page_revision, s.source_fingerprint, s.block_id,
                    s.quote, s.evidence_type, s.snapshot_version, s.stale
             FROM ai_fact_source s
             JOIN ai_series_chapter c ON c.id = s.chapter_binding_id
             WHERE s.fact_id = ?1
               AND s.stale = 0
               AND c.status = 'active'
               AND (?2 IS NULL OR c.order_index <= ?2)
             ORDER BY c.order_index ASC, s.page_index ASC, s.id ASC",
        )?;
        for fact in &mut raw_facts {
            fact.sources = src_stmt
                .query_map(params![fact.id, params_in.max_order_index], |r| {
                    Ok(MemorySourceRecord {
                        id: r.get(0)?,
                        fact_id: r.get(1)?,
                        chapter_binding_id: r.get(2)?,
                        chapter_order: r.get(3)?,
                        page_name: r.get(4)?,
                        page_index: r.get(5)?,
                        page_revision: r.get(6)?,
                        source_fingerprint: r.get(7)?,
                        block_id: r.get(8)?,
                        quote: r.get(9)?,
                        evidence_type: r.get(10)?,
                        snapshot_version: r.get(11)?,
                        stale: r.get::<_, i64>(12)? != 0,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;
        }

        // Apply kind and query filters AFTER spoiler boundary filter.
        let needle = params_in
            .query
            .as_deref()
            .map(|q| q.trim().to_lowercase())
            .filter(|q| !q.is_empty());
        raw_facts.retain(|f| {
            if !params_in.kinds.is_empty() && !params_in.kinds.iter().any(|k| k == &f.kind) {
                return false;
            }
            if let Some(ref q) = needle {
                let hay = format!(
                    "{} {} {} {} {}",
                    f.subject,
                    f.value,
                    f.entity_key,
                    f.manual_note,
                    f.sources
                        .iter()
                        .map(|s| s.quote.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                )
                .to_lowercase();
                if !hay.contains(q) {
                    return false;
                }
            }
            true
        });

        // Group by (entity_key, kind, subject) to apply manual precedence and detect manual conflicts.
        let mut grouped: BTreeMap<(String, String, String), Vec<MemoryFactRecord>> =
            BTreeMap::new();
        for f in raw_facts {
            let key = (
                f.entity_key.to_lowercase(),
                f.kind.clone(),
                f.subject.to_lowercase(),
            );
            grouped.entry(key).or_default().push(f);
        }

        let mut resolved = Vec::new();
        let mut conflicts = Vec::new();
        for (_, items) in grouped {
            let manuals: Vec<MemoryFactRecord> = items
                .iter()
                .filter(|f| f.origin == "manual")
                .cloned()
                .collect();
            if !manuals.is_empty() {
                // Check for conflicting distinct values among manual sources (MA-09.2).
                let mut distinct_vals: HashMap<String, MemoryFactRecord> = HashMap::new();
                for m in &manuals {
                    distinct_vals
                        .entry(m.value.trim().to_lowercase())
                        .or_insert_with(|| m.clone());
                }
                if distinct_vals.len() > 1 {
                    let first = &manuals[0];
                    conflicts.push(ManualConflict {
                        entity_key: first.entity_key.clone(),
                        kind: first.kind.clone(),
                        subject: first.subject.clone(),
                        versions: manuals.clone(),
                    });
                    // Include BOTH conflicting manual versions in output so nothing is silently dropped.
                    for v in manuals {
                        resolved.push(v);
                    }
                } else {
                    // Manual takes precedence over extracted facts.
                    resolved.push(manuals[0].clone());
                }
            } else {
                for item in items {
                    resolved.push(item);
                }
            }
        }

        resolved.sort_by(|a, b| {
            let am = a.origin != "manual";
            let bm = b.origin != "manual";
            am.cmp(&bm)
                .then_with(|| b.confirmed.cmp(&a.confirmed))
                .then_with(|| a.kind.cmp(&b.kind))
                .then_with(|| a.subject.cmp(&b.subject))
                .then_with(|| a.id.cmp(&b.id))
        });
        resolved.truncate(limit);

        let empty_reason = if resolved.is_empty() {
            Some(
                if total_active_in_series == 0 {
                    "В этой серии пока нет подтверждённых фактов памяти."
                } else {
                    "В разрешённых главах до выбранной границы подходящих подтверждённых фактов не найдено."
                }
                .to_owned(),
            )
        } else {
            None
        };

        Ok(MemoryQueryResult {
            series_id: params_in.series_id.clone(),
            max_order_index: params_in.max_order_index,
            facts: resolved,
            conflicts,
            query_ms: t0.elapsed().as_millis() as u64,
            total_active_in_series,
            empty_reason,
        })
    }

    pub fn list_all_series_facts(
        &self,
        series_id: &str,
    ) -> Result<Vec<MemoryFactRecord>, StorageError> {
        let conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            "SELECT id, series_id, chapter_binding_id, kind, entity_key, subject, value,
                    target_lang, origin, confirmed, confidence, status, manual_note,
                    version, created_at, updated_at
             FROM ai_fact
             WHERE series_id=?1
             ORDER BY status ASC, kind ASC, subject ASC, id ASC",
        )?;
        let mut facts = stmt
            .query_map([series_id], |r| {
                Ok(MemoryFactRecord {
                    id: r.get(0)?,
                    series_id: r.get(1)?,
                    chapter_binding_id: r.get(2)?,
                    kind: r.get(3)?,
                    entity_key: r.get(4)?,
                    subject: r.get(5)?,
                    value: r.get(6)?,
                    target_lang: r.get(7)?,
                    origin: r.get(8)?,
                    confirmed: r.get::<_, i64>(9)? != 0,
                    confidence: r.get(10)?,
                    status: r.get(11)?,
                    manual_note: r.get(12)?,
                    version: r.get(13)?,
                    created_at: r.get(14)?,
                    updated_at: r.get(15)?,
                    sources: Vec::new(),
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        let mut src_stmt = conn.prepare(
            "SELECT id, fact_id, chapter_binding_id, chapter_order, page_name, page_index,
                    page_revision, source_fingerprint, block_id, quote, evidence_type,
                    snapshot_version, stale
             FROM ai_fact_source WHERE fact_id=?1 ORDER BY chapter_order ASC, page_index ASC, id ASC",
        )?;
        for f in &mut facts {
            f.sources = src_stmt
                .query_map([&f.id], |r| {
                    Ok(MemorySourceRecord {
                        id: r.get(0)?,
                        fact_id: r.get(1)?,
                        chapter_binding_id: r.get(2)?,
                        chapter_order: r.get(3)?,
                        page_name: r.get(4)?,
                        page_index: r.get(5)?,
                        page_revision: r.get(6)?,
                        source_fingerprint: r.get(7)?,
                        block_id: r.get(8)?,
                        quote: r.get(9)?,
                        evidence_type: r.get(10)?,
                        snapshot_version: r.get(11)?,
                        stale: r.get::<_, i64>(12)? != 0,
                    })
                })?
                .collect::<Result<Vec<_>, _>>()?;
        }
        Ok(facts)
    }

    /// Clears facts and source links for a series (and optionally removes the series row).
    /// Never touches manga pages, manifests, exports, or `.miko/pre-ai-*` backups.
    pub fn clear_series_memory(
        &self,
        series_id: &str,
        delete_series: bool,
    ) -> Result<(usize, usize), StorageError> {
        let mut conn = self.conn.lock().map_err(|_| StorageError::LockPoisoned)?;
        let tx = conn.transaction()?;
        let deleted_sources = tx.execute(
            "DELETE FROM ai_fact_source WHERE fact_id IN (SELECT id FROM ai_fact WHERE series_id=?1)",
            [series_id],
        )?;
        let deleted_facts = tx.execute("DELETE FROM ai_fact WHERE series_id=?1", [series_id])?;
        if delete_series {
            tx.execute(
                "DELETE FROM ai_series_chapter WHERE series_id=?1",
                [series_id],
            )?;
            tx.execute("DELETE FROM ai_series WHERE id=?1", [series_id])?;
        } else {
            let now = Self::unix_ts();
            tx.execute(
                "UPDATE ai_series SET updated_at=?1 WHERE id=?2",
                params![now, series_id],
            )?;
        }
        tx.commit()?;
        Ok((deleted_facts, deleted_sources))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn series_isolation_spoiler_boundary_manual_precedence_and_conflicts() {
        let db = StudioDb::open_in_memory().unwrap();
        let s_harbor = db.create_series("Harbor", "Main series").unwrap();
        let s_orchard = db.create_series("Orchard", "Other series").unwrap();

        let ch1 = db
            .bind_or_update_chapter(
                None,
                &s_harbor.id,
                1,
                "Ch 1",
                "C:/harbor/01",
                "ru",
                "v1",
                "d1",
            )
            .unwrap();
        let ch2 = db
            .bind_or_update_chapter(
                None,
                &s_harbor.id,
                2,
                "Ch 2",
                "C:/harbor/02",
                "ru",
                "v2",
                "d2",
            )
            .unwrap();
        let ch_other = db
            .bind_or_update_chapter(
                None,
                &s_orchard.id,
                1,
                "Orchard 1",
                "C:/orchard/01",
                "ru",
                "v3",
                "d3",
            )
            .unwrap();

        // Extracted event in ch1
        db.upsert_memory_fact(&UpsertFactInput {
            id: None,
            series_id: s_harbor.id.clone(),
            chapter_binding_id: Some(ch1.id.clone()),
            kind: "event".into(),
            entity_key: "lighthouse_trip".into(),
            subject: "Маяк".into(),
            value: "Рин позвала к маяку".into(),
            target_lang: "ru".into(),
            origin: "extracted".into(),
            confirmed: true,
            confidence: 0.9,
            manual_note: String::new(),
            sources: vec![MemorySourceInput {
                chapter_binding_id: ch1.id.clone(),
                chapter_order: 1,
                page_name: "1.png".into(),
                page_index: 1,
                page_revision: 2,
                source_fingerprint: "fp1".into(),
                block_id: Some(7),
                quote: "Рин, к маяку!".into(),
                evidence_type: "translation".into(),
                snapshot_version: "v1".into(),
            }],
        })
        .unwrap();

        // Secret event in ch2 (MUST NOT leak when querying with max_order_index=1!)
        db.upsert_memory_fact(&UpsertFactInput {
            id: None,
            series_id: s_harbor.id.clone(),
            chapter_binding_id: Some(ch2.id.clone()),
            kind: "event".into(),
            entity_key: "key_secret".into(),
            subject: "Ключ".into(),
            value: "Ключ спрятала Рин".into(),
            target_lang: "ru".into(),
            origin: "extracted".into(),
            confirmed: true,
            confidence: 0.95,
            manual_note: String::new(),
            sources: vec![MemorySourceInput {
                chapter_binding_id: ch2.id.clone(),
                chapter_order: 2,
                page_name: "1.png".into(),
                page_index: 1,
                page_revision: 1,
                source_fingerprint: "fp2".into(),
                block_id: Some(1),
                quote: "Ключ спрятала Рин.".into(),
                evidence_type: "translation".into(),
                snapshot_version: "v2".into(),
            }],
        })
        .unwrap();

        // Homonym Rin in Orchard series (MUST NOT leak into Harbor!)
        db.upsert_memory_fact(&UpsertFactInput {
            id: None,
            series_id: s_orchard.id.clone(),
            chapter_binding_id: Some(ch_other.id.clone()),
            kind: "name".into(),
            entity_key: "char_rin_orchard".into(),
            subject: "Рин".into(),
            value: "Рин — садовник".into(),
            target_lang: "ru".into(),
            origin: "manual".into(),
            confirmed: true,
            confidence: 1.0,
            manual_note: String::new(),
            sources: vec![MemorySourceInput {
                chapter_binding_id: ch_other.id.clone(),
                chapter_order: 1,
                page_name: "1.png".into(),
                page_index: 1,
                page_revision: 1,
                source_fingerprint: "fp3".into(),
                block_id: Some(1),
                quote: "Рин — садовник.".into(),
                evidence_type: "translation".into(),
                snapshot_version: "v3".into(),
            }],
        })
        .unwrap();

        // Query Harbor at chapter 1: sees ch1 event, excludes ch2 secret and Orchard homonym!
        let q1 = db
            .query_memory(&MemoryQueryParams {
                series_id: s_harbor.id.clone(),
                target_lang: Some("ru".into()),
                max_order_index: Some(1),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(q1.facts.len(), 1);
        assert_eq!(q1.facts[0].subject, "Маяк");

        // Query Harbor at chapter 2: sees both ch1 and ch2, still excludes Orchard!
        let q2 = db
            .query_memory(&MemoryQueryParams {
                series_id: s_harbor.id.clone(),
                target_lang: Some("ru".into()),
                max_order_index: Some(2),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(q2.facts.len(), 2);
        assert!(q2.facts.iter().all(|f| !f.value.contains("садовник")));

        // Manual conflict detection: two distinct manual facts for same (entity, kind, subject)
        for val in ["Рин (обращение на ты)", "Рин (обращение на вы)"]
        {
            db.upsert_memory_fact(&UpsertFactInput {
                id: None,
                series_id: s_harbor.id.clone(),
                chapter_binding_id: Some(ch1.id.clone()),
                kind: "address".into(),
                entity_key: "char_rin_harbor".into(),
                subject: "リン".into(),
                value: val.into(),
                target_lang: "ru".into(),
                origin: "manual".into(),
                confirmed: true,
                confidence: 1.0,
                manual_note: "manual check".into(),
                sources: vec![MemorySourceInput {
                    chapter_binding_id: ch1.id.clone(),
                    chapter_order: 1,
                    page_name: "1.png".into(),
                    page_index: 1,
                    page_revision: 2,
                    source_fingerprint: "fp1".into(),
                    block_id: Some(7),
                    quote: "Рин, к маяку!".into(),
                    evidence_type: "user_assertion".into(),
                    snapshot_version: "v1".into(),
                }],
            })
            .unwrap();
        }
        let qc = db
            .query_memory(&MemoryQueryParams {
                series_id: s_harbor.id.clone(),
                target_lang: Some("ru".into()),
                max_order_index: Some(1),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(qc.conflicts.len(), 1);
        assert_eq!(qc.conflicts[0].versions.len(), 2);

        // Novelization / guess origins are strictly rejected!
        assert!(db
            .upsert_memory_fact(&UpsertFactInput {
                id: None,
                series_id: s_harbor.id.clone(),
                chapter_binding_id: None,
                kind: "event".into(),
                entity_key: "guess".into(),
                subject: "X".into(),
                value: "Y".into(),
                target_lang: "ru".into(),
                origin: "novelization".into(),
                confirmed: true,
                confidence: 0.5,
                manual_note: String::new(),
                sources: vec![],
            })
            .is_err());

        // Detaching ch1 marks extracted ch1 facts stale and manual ch1 facts needs_review!
        let (stale_ext, man_rev) = db.unbind_chapter(&s_harbor.id, &ch1.id).unwrap();
        assert_eq!(stale_ext, 1);
        assert_eq!(man_rev, 2);
    }
}
