//! Process-level reservation for the desktop server and standalone compute modes.
//! A staged ONNX test inherits the actual reservation as stdin. A CLI flag or a
//! PID alone must never opt a second process out of the exclusion.
use std::{io, process::Command, sync::OnceLock};
const BUSY: &str = "Устройство занято другой студией или CLI. Дождитесь завершения.";
static OWNER: OnceLock<platform::Guard> = OnceLock::new();

pub fn reserve(verification: bool) -> io::Result<bool> {
    let (guard, delegated) = platform::acquire(verification)?;
    OWNER.set(guard).map_err(|_| io::Error::other(BUSY))?;
    Ok(delegated)
}
pub(crate) fn delegate(command: &mut Command) -> Result<(), String> {
    if let Some(owner) = OWNER.get() {
        command.stdin(owner.try_clone().map_err(|_| BUSY.to_owned())?);
    }
    Ok(())
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::{
        ffi::c_void,
        os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    };
    pub type Guard = OwnedHandle;
    #[link(name = "kernel32")]
    extern "system" {
        fn CreateEventW(
            sa: *mut c_void,
            manual: i32,
            initial: i32,
            name: *const u16,
        ) -> *mut c_void;
        fn GetLastError() -> u32;
    }
    #[link(name = "kernelbase", kind = "raw-dylib")]
    extern "system" {
        fn CompareObjectHandles(a: *mut c_void, b: *mut c_void) -> i32;
    }
    pub fn acquire(verification: bool) -> io::Result<(Guard, bool)> {
        // All current providers use one primary device. Fail closed across
        // profiles, ports and Windows sessions, even if NVML is unavailable.
        acquire_named(verification, "Global\\MikoStudio.PrimaryDevice.v1")
    }
    fn acquire_named(verification: bool, name: &str) -> io::Result<(Guard, bool)> {
        let name: Vec<u16> = name.encode_utf16().chain([0]).collect();
        unsafe {
            let raw = CreateEventW(std::ptr::null_mut(), 1, 0, name.as_ptr());
            let code = GetLastError();
            if raw.is_null() {
                return Err(io::Error::from_raw_os_error(code as i32));
            }
            let handle = OwnedHandle::from_raw_handle(raw);
            if code == 183 {
                if !verification || CompareObjectHandles(raw, io::stdin().as_raw_handle()) == 0 {
                    return Err(io::Error::other(BUSY));
                }
                return Ok((handle, true));
            }
            Ok((handle, false))
        }
    }

    #[test]
    fn staged_verification_inherits_only_its_parent_reservation() {
        const KEY: &str = "MIKO_TEST_PARENT_EVENT";
        if let Ok(name) = std::env::var(KEY) {
            assert!(acquire_named(false, &name).is_err());
            assert!(acquire_named(true, &name).unwrap().1);
            return;
        }
        let name = format!("Local\\MikoStudio.Test.{}", std::process::id());
        let (owner, delegated) = acquire_named(false, &name).unwrap();
        assert!(!delegated);
        assert!(acquire_named(true, &name).is_err());
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "device_process::platform::staged_verification_inherits_only_its_parent_reservation"])
            .env(KEY, name)
            .stdin(owner.try_clone().unwrap())
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && log.contains("1 passed"), "{log}");
    }
}
#[cfg(not(windows))]
mod platform {
    use super::*;
    pub type Guard = std::fs::File;
    pub fn acquire(verification: bool) -> io::Result<(Guard, bool)> {
        use std::os::fd::AsFd;
        use std::os::unix::fs::MetadataExt;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(std::env::temp_dir().join("miko-primary-device-v1.lock"))?;
        if file.try_lock().is_ok() {
            return Ok((file, false));
        }
        if verification {
            let inherited = Guard::from(io::stdin().as_fd().try_clone_to_owned()?);
            let a = file.metadata()?;
            let b = inherited.metadata()?;
            if a.dev() == b.dev() && a.ino() == b.ino() && inherited.try_lock().is_ok() {
                return Ok((inherited, true));
            }
        }
        Err(io::Error::other(BUSY))
    }
}
