use image::{ImageFormat, RgbImage};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

pub const DEFAULT_RAM_BYTES: usize = 128 * 1024 * 1024;

/// Гибридный RAM LRU + lossless WebP дисковый кэш очищенных страниц (чистый Rust `image-webp`).
pub struct CleanDiskCache {
    cache_dir: PathBuf,
    max_ram_entries: usize,
    max_disk_files: usize,
    ram: VecDeque<(String, Arc<RgbImage>)>,
    ram_bytes: usize,
    max_ram_bytes: usize,
}

impl CleanDiskCache {
    pub fn new(cache_dir: PathBuf, max_ram_entries: usize, max_disk_files: usize) -> Self {
        Self::with_budget(
            cache_dir,
            max_ram_entries,
            max_disk_files,
            DEFAULT_RAM_BYTES,
        )
    }

    pub fn with_budget(
        cache_dir: PathBuf,
        max_ram_entries: usize,
        max_disk_files: usize,
        max_ram_bytes: usize,
    ) -> Self {
        Self {
            cache_dir,
            ram_bytes: 0,
            max_ram_bytes,
            max_ram_entries: max_ram_entries.max(1),
            max_disk_files: max_disk_files.max(1),
            ram: VecDeque::new(),
        }
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    pub fn clear_ram(&mut self) {
        self.ram.clear();
        self.ram_bytes = 0;
    }

    fn entry_path(&self, key: &str) -> PathBuf {
        let safe: String = key
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        self.cache_dir.join(format!("clean_{safe}.webp"))
    }

    pub fn ram_bytes(&self) -> usize {
        self.ram_bytes
    }

    fn insert_ram(&mut self, key: String, img: Arc<RgbImage>) {
        if let Some(pos) = self.ram.iter().position(|(k, _)| k == &key) {
            if let Some((_, previous)) = self.ram.remove(pos) {
                self.ram_bytes -= previous.as_raw().capacity();
            }
        }
        let bytes = img.as_raw().capacity();
        if bytes > self.max_ram_bytes {
            return;
        }
        while self.ram.len() >= self.max_ram_entries || self.ram_bytes > self.max_ram_bytes - bytes
        {
            let Some((_, old)) = self.ram.pop_front() else {
                break;
            };
            self.ram_bytes -= old.as_raw().capacity();
        }
        self.ram_bytes += bytes;
        self.ram.push_back((key, img));
    }

    pub fn get(&mut self, key: &str) -> Option<Arc<RgbImage>> {
        if let Some(pos) = self.ram.iter().position(|(k, _)| k == key) {
            let (k, img) = self.ram.remove(pos)?;
            let cloned = img.clone();
            self.ram.push_back((k, img));
            return Some(cloned);
        }

        let path = self.entry_path(key);
        if !path.is_file() {
            return None;
        }
        let img = Arc::new(image::open(&path).ok()?.into_rgb8());
        self.insert_ram(key.to_string(), img.clone());
        Some(img)
    }

    pub fn put(&mut self, key: &str, img: &RgbImage) -> std::io::Result<()> {
        self.put_shared(key, Arc::new(img.clone()))
    }

    pub fn put_shared(&mut self, key: &str, img: Arc<RgbImage>) -> std::io::Result<()> {
        self.insert_ram(key.to_string(), Arc::clone(&img));
        std::fs::create_dir_all(&self.cache_dir)?;

        let final_path = self.entry_path(key);
        let mut bytes = std::io::Cursor::new(Vec::new());
        img.write_to(&mut bytes, ImageFormat::WebP)
            .map_err(std::io::Error::other)?;
        miko_core::atomic::atomic_write(&final_path, bytes.get_ref())?;

        self.prune_disk();
        Ok(())
    }

    fn prune_disk(&self) {
        let Ok(rd) = std::fs::read_dir(&self.cache_dir) else {
            return;
        };
        let mut files: Vec<(SystemTime, PathBuf)> = rd
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if !p.is_file() {
                    return None;
                }
                let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
                if !ext.eq_ignore_ascii_case("webp") {
                    return None;
                }
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if name.ends_with(".tmp.webp") || !name.starts_with("clean_") {
                    return None;
                }
                let mtime = e
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                Some((mtime, p))
            })
            .collect();

        if files.len() <= self.max_disk_files {
            return;
        }
        files.sort_by_key(|(t, _)| *t);
        let to_remove = files.len() - self.max_disk_files;
        for (_, p) in files.into_iter().take(to_remove) {
            let _ = std::fs::remove_file(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_pages_respect_the_byte_budget_and_replacement() {
        let root = std::env::temp_dir().join(format!("miko-lru-{}", std::process::id()));
        let mut cache = CleanDiskCache::with_budget(root.clone(), 48, 20, 24);
        let first = Arc::new(RgbImage::new(2, 2));
        cache.put_shared("first", first.clone()).unwrap();
        cache.put("second", &RgbImage::new(2, 2)).unwrap();
        assert!(Arc::ptr_eq(&first, &cache.get("first").unwrap()));
        cache.put("third", &RgbImage::new(2, 2)).unwrap();
        assert_eq!(cache.ram_bytes(), 24);
        assert_eq!(cache.ram[0].0, "first");
        cache.put("first", &RgbImage::new(3, 3)).unwrap();
        assert_eq!(cache.ram_bytes(), 12);
        assert_eq!(cache.get("first").unwrap().dimensions(), (3, 3));
        assert_eq!(cache.ram_bytes(), 12);
        assert_eq!(first.dimensions(), (2, 2));
        cache.clear_ram();
        assert_eq!(cache.ram_bytes(), 0);
        std::fs::remove_dir_all(root).unwrap();
    }
}
