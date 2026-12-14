//! Stage writes next to the destination. Never unlink the previous good file first.
use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub struct StagedFile {
    path: PathBuf,
    target: PathBuf,
}
impl StagedFile {
    pub fn new(target: &Path, bytes: &[u8]) -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        for _ in 0..64 {
            let path = target.with_file_name(format!(
                ".miko-{}-{}.tmp",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let mut f = match OpenOptions::new().create_new(true).write(true).open(&path) {
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                other => other?,
            };
            let staged = Self {
                path,
                target: target.to_owned(),
            };
            let result = f.write_all(bytes).and_then(|_| f.sync_all());
            drop(f);
            result?;
            return Ok(staged);
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "Не удалось создать временный файл",
        ))
    }
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn commit(mut self) -> io::Result<()> {
        fs::rename(&self.path, &self.target)?;
        self.path.clear();
        Ok(())
    }
}
impl Drop for StagedFile {
    fn drop(&mut self) {
        if !self.path.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.path);
        }
    }
}
pub fn atomic_write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    StagedFile::new(path, bytes)?.commit()
}
