//! Optional, read-only telemetry. Never load a DLL from the model or working directory.
use serde::Serialize;

#[derive(Default, Serialize)]
pub struct Sample {
    pub name: Option<String>,
    pub total_mib: Option<u64>,
    pub free_mib: Option<u64>,
    pub load_pct: Option<u32>,
    pub temp_c: Option<u32>,
    pub watts: Option<u32>,
    pub ram_total_mib: Option<u64>,
    pub ram_used_mib: Option<u64>,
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
        other: [u64; 5],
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
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pressure_boundaries_and_missing_sensor() {
        assert_eq!(pressure(None), Pressure::Unknown);
        assert_eq!(pressure(Some(1023)), Pressure::Critical);
        assert_eq!(pressure(Some(1024)), Pressure::Low);
        assert_eq!(pressure(Some(2048)), Pressure::Limited);
        assert_eq!(pressure(Some(4096)), Pressure::Normal);
    }
}
