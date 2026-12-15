//! Staging and rollback for the local model installers.
use std::{
    fs, io,
    path::{Path, PathBuf},
};

#[cfg(windows)]
fn available(dir: &Path) -> io::Result<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(
            dir: *const u16,
            available: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut bytes = 0;
    // SAFETY: nul-terminated path, writable caller quota, both optional outputs omitted.
    if unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut bytes,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(bytes)
}

#[cfg(not(windows))]
fn available(dir: &Path) -> io::Result<u64> {
    let out = std::process::Command::new("df")
        .arg("-Pk")
        .arg(dir)
        .output()?;
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .nth(1)
        .and_then(|s| s.split_whitespace().nth(3))
        .and_then(|s| s.parse::<u64>().ok())
        .map(|kb| kb.saturating_mul(1024))
        .ok_or_else(|| io::Error::other("df"))
}

pub fn check_space(dir: &Path, required: u64) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let free = available(dir).map_err(|e| format!("Проверка места на диске: {e}"))?;
    if free < required.saturating_add(32 * 1024 * 1024) {
        return Err(format!(
            "Недостаточно места на диске. Свободно {} МиБ, нужно {} МиБ и резерв 32 МиБ",
            free >> 20,
            required >> 20
        ));
    }
    Ok(())
}

/// Private, empty directory on the destination volume. Only this instance cleans it up.
pub struct Stage(pub PathBuf);
impl Stage {
    pub fn new(parent: &Path) -> Result<Self, String> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = parent.join(format!(
            ".miko-stage-{}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        fs::create_dir(&path).map_err(|e| e.to_string())?;
        Ok(Self(path))
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn link_or_copy(from: &Path, to: &Path) -> io::Result<()> {
    fs::hard_link(from, to).or_else(|_| fs::copy(from, to).map(|_| ()))
}

/// Keep one previous version outside model discovery. Roll back an incomplete batch
/// in reverse order, including on cancellation of an async smoke test.
#[derive(Default)]
pub struct Update {
    installed: Vec<(PathBuf, Option<PathBuf>)>,
}
impl Update {
    pub fn publish(files: &[(PathBuf, PathBuf)]) -> Result<Self, String> {
        let mut update = Self::default();
        for (src, dest) in files {
            if !src.is_file() || src == dest || update.installed.iter().any(|(d, _)| d == dest) {
                return Err(format!("Неверный файл обновления {}", src.display()));
            }
            let parent = dest.parent().ok_or("Нет каталога")?;
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            let old = if dest.try_exists().map_err(|e| e.to_string())? {
                if !dest.is_file() || dest.is_symlink() {
                    return Err(format!("Некорректная цель {}", dest.display()));
                }
                let dir = parent.join(".miko-backup");
                fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                let mut name = dest.file_name().ok_or("Нет имени файла")?.to_owned();
                name.push(".bak");
                let backup = dir.join(name);
                let mut tmp = backup.clone();
                tmp.set_extension(format!("{}-tmp", std::process::id()));
                if tmp.exists() {
                    fs::remove_file(&tmp).map_err(|e| e.to_string())?;
                }
                link_or_copy(dest, &tmp)
                    .map_err(|e| format!("Резервная копия {}: {e}", dest.display()))?;
                fs::rename(&tmp, &backup).map_err(|e| format!("Резервная копия: {e}"))?;
                Some(backup)
            } else {
                None
            };
            fs::rename(src, dest).map_err(|e| format!("Замена {}: {e}", dest.display()))?;
            update.installed.push((dest.clone(), old));
        }
        Ok(update)
    }
    pub fn commit(mut self) {
        self.installed.clear();
    }
    pub fn rollback(&mut self) -> Result<(), String> {
        let mut errors = Vec::new();
        for (path, backup) in self.installed.drain(..).rev() {
            let result = match &backup {
                Some(old) => fs::rename(old, &path),
                None => fs::remove_file(&path),
            };
            if let Err(e) = result {
                errors.push(format!("Откат {} ({backup:?}): {e}", path.display()));
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors.join(" / "))
        }
    }
}
impl Drop for Update {
    fn drop(&mut self) {
        if let Err(err) = self.rollback() {
            tracing::error!("{err}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_publish_and_failed_probe_restore_originals() {
        let stage = Stage::new(&std::env::temp_dir()).unwrap();
        let d = &stage.0;
        assert!(check_space(d, u64::MAX).is_err());
        let dest = d.join("model.gguf");
        let new = d.join("candidate");
        fs::write(&dest, "working").unwrap();
        fs::write(&new, "bad").unwrap();
        let batch = [
            (new.clone(), dest.clone()),
            (d.join("missing"), d.join("extra")),
        ];
        assert!(Update::publish(&batch).is_err());
        assert_eq!(fs::read(&dest).unwrap(), b"working");
        fs::write(&new, "bad").unwrap();
        drop(Update::publish(&batch[..1]).unwrap());
        assert_eq!(fs::read(&dest).unwrap(), b"working");
        fs::write(&new, "valid").unwrap();
        Update::publish(&batch[..1]).unwrap().commit();
        assert_eq!(fs::read(&dest).unwrap(), b"valid");
        assert_eq!(
            fs::read(d.join(".miko-backup/model.gguf.bak")).unwrap(),
            b"working"
        );
    }
}
