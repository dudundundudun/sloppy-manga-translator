//! Optional, read-only telemetry. Never load a DLL from the model or working directory.
use serde::Serialize;

#[derive(Default, Serialize)]
pub struct Sample {
    // Never persist the machine-specific UUID in diagnostics.
    #[serde(skip)]
    pub device_id: Option<String>,
    pub commit_free_mib: Option<u64>,
    pub commit_total_mib: Option<u64>,
    pub name: Option<String>,
    pub total_mib: Option<u64>,
    pub free_mib: Option<u64>,
    pub load_pct: Option<u32>,
    pub temp_c: Option<u32>,
    pub watts: Option<u32>,
    pub ram_total_mib: Option<u64>,
    pub ram_used_mib: Option<u64>,
}

impl Sample {
    pub fn host_free(&self) -> Option<u64> {
        self.ram_total_mib?.checked_sub(self.ram_used_mib?)
    }
    pub fn permits_transition(&self, expected: Option<&str>) -> bool {
        self.device_id.is_some()
            && self.device_id.as_deref() == expected
            && self.free_mib.is_some_and(|m| m >= 1024)
            && self.host_free().is_some_and(|m| m >= 1536)
            && self.commit_free_mib.is_some_and(|m| m >= 1536)
    }

    /// Проверка для повторного использования УЖЕ загруженной в память модели (без новой аллокации):
    /// подтверждает ту же GPU, отсутствие дефицита VRAM и здоровый системный commit, не бракуя
    /// 21+ ГБ MoE-модель из-за того, что её собственные веса уже заняли большую часть ОЗУ.
    pub fn permits_reuse(&self, expected: Option<&str>) -> bool {
        self.device_id.is_some()
            && self.device_id.as_deref() == expected
            && self.free_mib.is_some_and(|m| m >= 1024)
            && self.host_free().is_some()
            && self.commit_free_mib.is_some_and(|m| m >= 1536)
    }
}

pub fn sample() -> Sample {
    #[cfg(windows)]
    return win::sample(true);
    #[cfg(not(windows))]
    Sample::default()
}

pub fn free_mib() -> Option<u64> {
    #[cfg(windows)]
    return win::sample(false).free_mib;
    #[cfg(not(windows))]
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Pressure {
    Unknown,
    Normal,
    Limited,
    Low,
    Critical,
}

pub fn pressure(free: Option<u64>) -> Pressure {
    match free {
        None => Pressure::Unknown,
        Some(0..=1023) => Pressure::Critical,
        Some(1024..=2047) => Pressure::Low,
        Some(2048..=4095) => Pressure::Limited,
        _ => Pressure::Normal,
    }
}

pub const LOW_MEMORY: &str =
    "Свободно менее 1 ГиБ видеопамяти. Закройте другие GPU-приложения и повторите операцию.";

#[cfg(windows)]
mod win {
    use super::Sample;
    use libloading::os::windows::{Library, LOAD_LIBRARY_SEARCH_SYSTEM32};
    use std::{ffi::c_void, sync::OnceLock};
    type Device = *mut c_void;
    #[repr(C)]
    #[derive(Default)]
    struct Memory {
        total: u64,
        free: u64,
        used: u64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct Util {
        gpu: u32,
        memory: u32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatus {
        length: u32,
        load: u32,
        total: u64,
        available: u64,
        total_page_file: u64,
        available_page_file: u64,
        other: [u64; 3],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(data: *mut MemoryStatus) -> i32;
    }

    // NVML C ABI. Keep the library and initialization alive for the process lifetime.
    fn library() -> Option<&'static Library> {
        static LIB: OnceLock<Option<Library>> = OnceLock::new();
        LIB.get_or_init(|| unsafe {
            let lib = Library::load_with_flags("nvml.dll", LOAD_LIBRARY_SEARCH_SYSTEM32).ok()?;
            let init = lib
                .get::<unsafe extern "C" fn() -> i32>("nvmlInit_v2")
                .ok()?;
            (init() == 0).then_some(lib)
        })
        .as_ref()
    }

    pub(super) fn sample(full: bool) -> Sample {
        let mut s = Sample::default();
        // Each query may fail independently, including on devices without power sensors.
        unsafe {
            if full {
                let mut m = MemoryStatus {
                    length: std::mem::size_of::<MemoryStatus>() as u32,
                    ..Default::default()
                };
                if GlobalMemoryStatusEx(&mut m) != 0 {
                    s.ram_total_mib = Some(m.total >> 20);
                    s.ram_used_mib = Some(m.total.saturating_sub(m.available) >> 20);
                    s.commit_total_mib = Some(m.total_page_file >> 20);
                    s.commit_free_mib = Some(m.available_page_file >> 20);
                }
            }
            let Some(lib) = library() else { return s };
            let Ok(handle) = lib.get::<unsafe extern "C" fn(u32, *mut Device) -> i32>(
                "nvmlDeviceGetHandleByIndex_v2",
            ) else {
                return s;
            };
            let mut device = std::ptr::null_mut();
            if handle(0, &mut device) != 0 || device.is_null() {
                return s;
            }
            let mut mem = Memory::default();
            if let Ok(read) = lib
                .get::<unsafe extern "C" fn(Device, *mut Memory) -> i32>("nvmlDeviceGetMemoryInfo")
            {
                if read(device, &mut mem) == 0 && mem.total > 0 && mem.free <= mem.total {
                    s.total_mib = Some(mem.total >> 20);
                    s.free_mib = Some(mem.free >> 20);
                }
            }
            if !full {
                return s;
            }
            // CUDA_VISIBLE_DEVICES may remap ordinal 0. Compare CUDA's actual
            // primary UUID to that of the NVML device used for the reading.
            if let Ok(uuid) =
                lib.get::<unsafe extern "C" fn(Device, *mut u8, u32) -> i32>(b"nvmlDeviceGetUUID")
            {
                let mut buf = [0u8; 96];
                if uuid(device, buf.as_mut_ptr(), 96) == 0 {
                    let value = String::from_utf8_lossy(&buf);
                    let id = value
                        .trim_end_matches('\0')
                        .trim_start_matches("GPU-")
                        .replace('-', "")
                        .to_ascii_lowercase();
                    if cuda_primary() == Some(id.as_str()) {
                        s.device_id = Some(id);
                    }
                }
            }
            let mut name = [0u8; 128];
            if let Ok(read) =
                lib.get::<unsafe extern "C" fn(Device, *mut u8, u32) -> i32>("nvmlDeviceGetName")
            {
                if read(device, name.as_mut_ptr(), name.len() as u32) == 0 {
                    s.name = Some(
                        String::from_utf8_lossy(&name)
                            .trim_end_matches('\0')
                            .to_owned(),
                    );
                }
            }
            let mut util = Util::default();
            if let Ok(read) = lib.get::<unsafe extern "C" fn(Device, *mut Util) -> i32>(
                "nvmlDeviceGetUtilizationRates",
            ) {
                s.load_pct = (read(device, &mut util) == 0).then_some(util.gpu);
            }
            let mut value = 0;
            if let Ok(read) = lib.get::<unsafe extern "C" fn(Device, u32, *mut u32) -> i32>(
                "nvmlDeviceGetTemperature",
            ) {
                s.temp_c = (read(device, 0, &mut value) == 0).then_some(value);
            }
            if let Ok(read) =
                lib.get::<unsafe extern "C" fn(Device, *mut u32) -> i32>("nvmlDeviceGetPowerUsage")
            {
                s.watts = (read(device, &mut value) == 0).then_some(value / 1000);
            }
        }
        s
    }

    fn cuda_primary() -> Option<&'static str> {
        static ID: OnceLock<Option<String>> = OnceLock::new();
        ID.get_or_init(|| unsafe {
            let lib = Library::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32).ok()?;
            let init = lib
                .get::<unsafe extern "system" fn(u32) -> i32>(b"cuInit")
                .ok()?;
            let get = lib
                .get::<unsafe extern "system" fn(*mut i32, i32) -> i32>(b"cuDeviceGet")
                .ok()?;
            let uuid = lib
                .get::<unsafe extern "system" fn(*mut u8, i32) -> i32>(b"cuDeviceGetUuid")
                .ok()?;
            let mut ordinal = 0;
            let mut bytes = [0u8; 16];
            (init(0) == 0 && get(&mut ordinal, 0) == 0 && uuid(bytes.as_mut_ptr(), ordinal) == 0)
                .then(|| hex::encode(bytes))
        })
        .as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permits_reuse_allows_resident_heavy_moe_when_commit_and_vram_are_healthy() {
        let s = Sample {
            device_id: Some("GPU-RTX5070TI".into()),
            free_mib: Some(2358),
            ram_total_mib: Some(31_863),
            ram_used_mib: Some(31_371), // 492 MiB physical RAM left because 21 GB MoE is resident
            commit_free_mib: Some(54_404),
            ..Default::default()
        };
        assert!(!s.permits_transition(Some("GPU-RTX5070TI")));
        assert!(s.permits_reuse(Some("GPU-RTX5070TI")));
        // Must still block on mismatched GPU, critical VRAM, or exhausted commit
        assert!(!s.permits_reuse(Some("GPU-OTHER")));
        assert!(!Sample {
            free_mib: Some(512),
            ..s
        }
        .permits_reuse(Some("GPU-RTX5070TI")));
    }
    #[test]
    fn pressure_boundaries_and_missing_sensor() {
        assert_eq!(pressure(None), Pressure::Unknown);
        assert_eq!(pressure(Some(1023)), Pressure::Critical);
        for free in [1024, 1792, 1793, 1910, 2047] {
            assert_eq!(pressure(Some(free)), Pressure::Low);
        }
        assert_eq!(pressure(Some(4095)), Pressure::Limited);
        assert_eq!(pressure(Some(1024)), Pressure::Low);
        assert_eq!(pressure(Some(2048)), Pressure::Limited);
        assert_eq!(pressure(Some(4096)), Pressure::Normal);
    }
    #[test]
    fn lost_sensor_wrong_device_or_no_commit_blocks_transition() {
        let mut s = Sample {
            device_id: Some("a".into()),
            free_mib: Some(1300),
            ram_total_mib: Some(8192),
            ram_used_mib: Some(4096),
            commit_free_mib: Some(4096),
            ..Default::default()
        };
        assert!(s.permits_transition(Some("a")));
        assert!(!s.permits_transition(Some("b")));
        s.free_mib = None;
        assert!(!s.permits_transition(Some("a")));
        s.free_mib = Some(4096);
        s.commit_free_mib = Some(10);
        assert!(!s.permits_transition(Some("a")));
    }
}
