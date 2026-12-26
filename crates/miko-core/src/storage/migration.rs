//! Version zero has no AI-owned external artifacts. Never dereference paths from
//! the page mirror or recovery request. The manifests remain independently owned.
use super::{StorageError as Error, SCHEMA};
use rusqlite::{Connection, DatabaseName, OpenFlags, TransactionBehavior};
use sha2::{Digest, Sha256};
use std::{fs, io::Write, path::Path};

pub(super) fn nonce() -> Result<String, Error> {
    let mut bytes = [0; 16];
    getrandom::fill(&mut bytes).map_err(|_| Error::Incompatible)?;
    Ok(hex::encode(bytes))
}

pub(super) fn version(c: &Connection) -> Result<i64, Error> {
    Ok(c.pragma_query_value(None, "user_version", |r| r.get(0))?)
}

pub(super) const CURRENT_SCHEMA_VERSION: i64 = 3;

fn check(c: &Connection) -> Result<i64, Error> {
    let v = version(c)?;
    if !matches!(v, 0..=3) {
        return Err(Error::Incompatible);
    }
    // Compare table layouts before any CREATE IF NOT EXISTS can conceal a missing table.
    let expected = Connection::open_in_memory()?;
    expected.execute_batch(SCHEMA)?;
    let mut objects =
        c.prepare("SELECT name,type FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%'")?;
    let names = objects
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
        .collect::<Result<Vec<_>, _>>()?;
    let columns =
        |db: &Connection, table: &str| -> rusqlite::Result<Vec<(String, String, i32, i32)>> {
            let mut s = db.prepare("SELECT name,type,\"notnull\",pk FROM pragma_table_info(?1)")?;
            let result = s
                .query_map([table], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
                })?
                .collect();
            result
        };
    let mut table_count = 0usize;
    let mut index_count = 0usize;
    for (name, kind) in &names {
        if kind == "table" {
            table_count += 1;
            if (v == 0 && name.starts_with("ai_"))
                || (v == 1
                    && matches!(
                        name.as_str(),
                        "ai_series"
                            | "ai_series_chapter"
                            | "ai_fact"
                            | "ai_fact_source"
                            | "ai_workflow"
                            | "ai_step"
                    ))
                || (v == 2 && matches!(name.as_str(), "ai_workflow" | "ai_step"))
                || columns(c, name)? != columns(&expected, name)?
            {
                return Err(Error::Incompatible);
            }
        } else if kind == "index" {
            index_count += 1;
            if v < 2 || !name.starts_with("idx_ai_") {
                return Err(Error::Incompatible);
            }
            if v == 2
                && matches!(
                    name.as_str(),
                    "idx_ai_workflow_folder"
                        | "idx_ai_workflow_state"
                        | "idx_ai_step_workflow_phase"
                )
            {
                return Err(Error::Incompatible);
            }
        } else {
            return Err(Error::Incompatible);
        }
    }
    if !names
        .iter()
        .any(|(n, k)| k == "table" && n == "translation_cache")
        || (v == 1 && table_count != 8)
        || (v == 2 && (table_count != 12 || index_count != 6))
        || (v == 3 && (table_count != 14 || index_count != 9))
    {
        return Err(Error::Incompatible);
    }
    if v >= 1 {
        let broken: i64 = c.query_row(
            "SELECT count(*) FROM ai_operation a LEFT JOIN ai_device d ON d.operation_id=a.id
            WHERE (a.state IN ('running','unknown')) != (d.slot IS NOT NULL)",
            [],
            |r| r.get(0),
        )?;
        if broken != 0 {
            return Err(Error::Incompatible);
        }
    }
    if c.query_row("PRAGMA quick_check(1)", [], |r| r.get::<_, String>(0))? != "ok"
        || c.prepare("PRAGMA foreign_key_check")?.exists([])?
    {
        return Err(Error::Incompatible);
    }
    Ok(v)
}

fn readonly(path: &Path) -> Result<Connection, Error> {
    let c = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    c.execute_batch("PRAGMA trusted_schema=OFF; PRAGMA query_only=ON;")?;
    Ok(c)
}

// try_exists follows dangling links. Inspect the directory entry itself before
// SQLite can open the database, a journal sidecar or a manifest for backup.
pub(super) fn local_entry(path: &Path) -> Result<Option<fs::Metadata>, Error> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const REPARSE_POINT: u32 = 0x400;
        if meta.file_attributes() & REPARSE_POINT != 0 {
            return Err(Error::Incompatible);
        }
    }
    if meta.is_symlink() {
        return Err(Error::Incompatible);
    }
    Ok(Some(meta))
}

fn save(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let mut f = fs::File::create_new(path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    if fs::read(path)? != bytes {
        return Err(Error::Incompatible);
    }
    Ok(())
}

fn backup(path: &Path, from_version: i64) -> Result<(), Error> {
    let parent = path.parent().ok_or(Error::Incompatible)?;
    let dir = parent.join(format!("pre-ai-v{from_version}-{}", nonce()?));
    fs::create_dir(&dir)?;
    let file = dir.join("miko_studio.db");
    // A separate read connection includes committed WAL frames while BEGIN
    // IMMEDIATE on the migration connection excludes any intervening writers.
    readonly(path)?.backup(DatabaseName::Main, &file, None)?;
    fs::OpenOptions::new().write(true).open(&file)?.sync_all()?;
    let old = readonly(&file)?;
    if check(&old)? != from_version {
        return Err(Error::Incompatible);
    }
    let mut inventory = serde_json::json!({"schema":from_version,"ai_files":[],"manifests":{}});
    if let Some(base) = parent.parent().filter(|_| parent.ends_with(".miko")) {
        for name in [".translation_state.json", ".translation_state.json.bak"] {
            let src = base.join(name);
            let Some(m) = local_entry(&src)? else {
                continue;
            };
            if !m.is_file() || m.len() > 128 * 1024 * 1024 {
                return Err(Error::Incompatible);
            }
            let bytes = fs::read(&src)?;
            let doc: serde_json::Value =
                serde_json::from_slice(&bytes).map_err(|_| Error::Incompatible)?;
            if !doc.is_object() {
                return Err(Error::Incompatible);
            }
            save(&dir.join(name), &bytes)?;
            inventory["manifests"][name] = serde_json::json!({"sha256":hex::encode(Sha256::digest(&bytes)),"version":doc.get("version").and_then(|v|v.as_u64())});
            if fs::read(&src)? != bytes {
                return Err(Error::Incompatible);
            }
        }
    }
    let trial = dir.join("trial.db");
    old.backup(DatabaseName::Main, &trial, None)?;
    {
        let mut copy = Connection::open(&trial)?;
        let tx = copy.transaction()?;
        tx.execute_batch(SCHEMA)?;
        check(&tx)?;
        tx.commit()?;
    }
    check(&readonly(&trial)?)?;
    fs::remove_file(trial)?;
    save(
        &dir.join("inventory.json"),
        &serde_json::to_vec_pretty(&inventory)?,
    )
}

pub(super) fn open(path: &Path) -> Result<Connection, Error> {
    let parent = path.parent().ok_or(Error::Incompatible)?;
    if local_entry(parent)?.is_some_and(|m| !m.is_dir()) {
        return Err(Error::Incompatible);
    }
    let existing = local_entry(path)?;
    for suffix in ["-wal", "-shm", "-journal"] {
        let mut name = path.as_os_str().to_owned();
        name.push(suffix);
        let side = Path::new(&name);
        if local_entry(side)?.is_some_and(|m| existing.is_none() || !m.is_file()) {
            return Err(Error::Incompatible);
        }
    }
    let v = if let Some(meta) = &existing {
        if !meta.is_file() || meta.len() < 100 {
            return Err(Error::Incompatible);
        }
        check(&readonly(path)?)?
    } else {
        fs::create_dir_all(parent)?;
        fs::File::create_new(path)?;
        0
    };
    let mut c = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
    c.execute_batch("PRAGMA trusted_schema=OFF; PRAGMA synchronous=FULL; PRAGMA foreign_keys=ON;")?;
    if v < CURRENT_SCHEMA_VERSION {
        let tx = c.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let cur = version(&tx)?;
        if cur != v {
            return Err(Error::Incompatible);
        }
        if existing.is_some() {
            check(&tx)?;
            backup(path, cur)?;
        }
        tx.execute_batch(SCHEMA)?;
        check(&tx)?;
        tx.commit()?;
        check(&readonly(path)?)?;
    }
    if version(&c)? != CURRENT_SCHEMA_VERSION
        || !c
            .query_row("PRAGMA journal_mode=WAL", [], |r| r.get::<_, String>(0))?
            .eq_ignore_ascii_case("wal")
    {
        return Err(Error::Incompatible);
    }
    Ok(c)
}
