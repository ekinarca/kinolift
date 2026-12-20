//! NVIDIA Management Library, loaded at run time.
//!
//! NVML ships with the driver (`nvml.dll` in System32 on Windows,
//! `libnvidia-ml.so.1` on Linux), so no CUDA toolkit is needed. It is the
//! authoritative source for compute capability, which gates every NVIDIA
//! stack decision. Declarations follow `nvml.h` (NVIDIA's go-nvml mirror,
//! `gen/nvml/nvml.h`, read 2026-12-20): `nvmlPciInfo_t`, `nvmlMemory_t`,
//! `nvmlMemory_v2_t` and the `_v2`/`_v3` entry points the header maps the
//! unversioned names to.

#![allow(
    unsafe_code,
    reason = "NVML is a C library loaded at run time; its functions are called through raw pointers"
)]

use crate::observe::{NvmlDevice, NvmlSnapshot};
use crate::pci::normalize_uuid;
use crate::report::{ProbeWarning, SourceKind, WarningCode};
use libloading::Library;
use std::ffi::{CStr, c_char, c_int, c_uint, c_ulonglong, c_void};

type NvmlReturn = c_int;
type NvmlDeviceT = *mut c_void;

const NVML_SUCCESS: NvmlReturn = 0;
const NVML_ERROR_DRIVER_NOT_LOADED: NvmlReturn = 9;
const NVML_ERROR_LIB_RM_VERSION_MISMATCH: NvmlReturn = 18;

/// `nvmlPciInfo_t`.
#[repr(C)]
struct PciInfo {
    #[allow(dead_code, reason = "present for the C layout")]
    bus_id_legacy: [c_char; 16],
    domain: c_uint,
    bus: c_uint,
    device: c_uint,
    pci_device_id: c_uint,
    pci_sub_system_id: c_uint,
    bus_id: [c_char; 32],
}

/// `nvmlMemory_t`.
#[repr(C)]
struct MemoryV1 {
    total: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

/// `nvmlMemory_v2_t`.
#[repr(C)]
struct MemoryV2 {
    version: c_uint,
    total: c_ulonglong,
    reserved: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

/// `NVML_STRUCT_VERSION(Memory, 2)` = `sizeof(nvmlMemory_v2_t) | 2 << 24`.
fn memory_v2_version() -> c_uint {
    let size = c_uint::try_from(size_of::<MemoryV2>()).unwrap_or(0);
    size | (2 << 24)
}

type FnVoid = unsafe extern "C" fn() -> NvmlReturn;
type FnStr = unsafe extern "C" fn(*mut c_char, c_uint) -> NvmlReturn;
type FnInt = unsafe extern "C" fn(*mut c_int) -> NvmlReturn;
type FnCount = unsafe extern "C" fn(*mut c_uint) -> NvmlReturn;
type FnHandle = unsafe extern "C" fn(c_uint, *mut NvmlDeviceT) -> NvmlReturn;
type FnDevStr = unsafe extern "C" fn(NvmlDeviceT, *mut c_char, c_uint) -> NvmlReturn;
type FnPci = unsafe extern "C" fn(NvmlDeviceT, *mut PciInfo) -> NvmlReturn;
type FnCc = unsafe extern "C" fn(NvmlDeviceT, *mut c_int, *mut c_int) -> NvmlReturn;
type FnMem1 = unsafe extern "C" fn(NvmlDeviceT, *mut MemoryV1) -> NvmlReturn;
type FnMem2 = unsafe extern "C" fn(NvmlDeviceT, *mut MemoryV2) -> NvmlReturn;
type FnErr = unsafe extern "C" fn(NvmlReturn) -> *const c_char;

/// Resolved entry points. The function pointers stay valid while `_lib`
/// is alive, which this struct guarantees by owning it.
struct Api {
    shutdown: FnVoid,
    driver_version: Option<FnStr>,
    cuda_version: Option<FnInt>,
    count: FnCount,
    handle: FnHandle,
    name: Option<FnDevStr>,
    uuid: Option<FnDevStr>,
    pci: Option<FnPci>,
    cc: Option<FnCc>,
    mem1: Option<FnMem1>,
    mem2: Option<FnMem2>,
    error_string: Option<FnErr>,
    _lib: Library,
}

fn candidates() -> Vec<std::path::PathBuf> {
    #[cfg(windows)]
    {
        let mut v = vec![std::path::PathBuf::from("nvml.dll")];
        if let Some(pf) =
            std::env::var_os("ProgramW6432").or_else(|| std::env::var_os("ProgramFiles"))
        {
            v.push(
                std::path::PathBuf::from(pf)
                    .join("NVIDIA Corporation")
                    .join("NVSMI")
                    .join("nvml.dll"),
            );
        }
        v
    }
    #[cfg(not(windows))]
    {
        vec!["libnvidia-ml.so.1".into(), "libnvidia-ml.so".into()]
    }
}

fn open_library() -> Result<Library, String> {
    let mut errors = Vec::new();
    for c in candidates() {
        #[cfg(windows)]
        let r = {
            use libloading::os::windows::{
                LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_SYSTEM32,
            };
            // Bare names resolve from System32 only (no current-directory
            // DLL planting); absolute paths load as given.
            let flags = if c.is_absolute() {
                LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
            } else {
                LOAD_LIBRARY_SEARCH_SYSTEM32
            };
            // SAFETY: loading NVIDIA's own driver library; its DllMain does
            // not depend on any state of ours.
            unsafe { libloading::os::windows::Library::load_with_flags(&c, flags) }
                .map(Library::from)
        };
        #[cfg(not(windows))]
        // SAFETY: loading NVIDIA's own driver library; its initialisers do
        // not depend on any state of ours.
        let r = unsafe { Library::new(&c) };
        match r {
            Ok(l) => return Ok(l),
            Err(e) => errors.push(format!("{}: {e}", c.display())),
        }
    }
    Err(errors.join("; "))
}

/// Look up a symbol and copy the function pointer out.
///
/// # Safety
///
/// `T` must be the exact C signature of `name`.
unsafe fn sym<T: Copy>(lib: &Library, name: &[u8]) -> Option<T> {
    // SAFETY: the caller guarantees `T` matches the symbol's signature; the
    // pointer is only used while `lib` lives (see `Api`).
    unsafe { lib.get::<T>(name).ok().map(|s| *s) }
}

impl Api {
    fn load() -> Result<(Self, FnVoid), String> {
        let lib = open_library()?;
        // SAFETY (all `sym` calls): each type alias above is the signature
        // declared for that entry point in nvml.h.
        unsafe {
            let init: FnVoid = sym(&lib, b"nvmlInit_v2\0").ok_or("nvmlInit_v2 missing")?;
            let api = Self {
                shutdown: sym(&lib, b"nvmlShutdown\0").ok_or("nvmlShutdown missing")?,
                driver_version: sym(&lib, b"nvmlSystemGetDriverVersion\0"),
                cuda_version: sym(&lib, b"nvmlSystemGetCudaDriverVersion_v2\0")
                    .or_else(|| sym(&lib, b"nvmlSystemGetCudaDriverVersion\0")),
                count: sym(&lib, b"nvmlDeviceGetCount_v2\0")
                    .ok_or("nvmlDeviceGetCount_v2 missing")?,
                handle: sym(&lib, b"nvmlDeviceGetHandleByIndex_v2\0")
                    .ok_or("nvmlDeviceGetHandleByIndex_v2 missing")?,
                name: sym(&lib, b"nvmlDeviceGetName\0"),
                uuid: sym(&lib, b"nvmlDeviceGetUUID\0"),
                pci: sym(&lib, b"nvmlDeviceGetPciInfo_v3\0"),
                cc: sym(&lib, b"nvmlDeviceGetCudaComputeCapability\0"),
                mem1: sym(&lib, b"nvmlDeviceGetMemoryInfo\0"),
                mem2: sym(&lib, b"nvmlDeviceGetMemoryInfo_v2\0"),
                error_string: sym(&lib, b"nvmlErrorString\0"),
                _lib: lib,
            };
            Ok((api, init))
        }
    }

    fn error(&self, rc: NvmlReturn) -> String {
        if let Some(f) = self.error_string {
            // SAFETY: nvmlErrorString returns a pointer to a static,
            // NUL-terminated string (or NULL) for any input.
            let p = unsafe { f(rc) };
            if !p.is_null() {
                // SAFETY: non-null, NUL-terminated, static lifetime.
                return format!(
                    "{} (NVML {rc})",
                    unsafe { CStr::from_ptr(p) }.to_string_lossy()
                );
            }
        }
        format!("NVML error {rc}")
    }
}

/// Read a NUL-terminated string an NVML call wrote into `buf`.
fn buf_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|c| **c != 0)
        .map(|c| u8::from_ne_bytes(c.to_ne_bytes()))
        .collect();
    String::from_utf8_lossy(&bytes).trim().to_owned()
}

/// Calls `nvmlShutdown` when dropped, after a successful `nvmlInit_v2`.
struct Session<'a>(&'a Api);

impl Drop for Session<'_> {
    fn drop(&mut self) {
        // SAFETY: paired with the successful nvmlInit_v2 that created the
        // session; NVML reference-counts init/shutdown.
        unsafe {
            (self.0.shutdown)();
        }
    }
}

/// Why NVML produced nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvmlFailure {
    /// The library is not installed (no NVIDIA driver): not an error.
    pub unavailable: bool,
    /// The warning to report.
    pub warning: ProbeWarning,
}

/// Query NVML.
///
/// # Errors
///
/// [`NvmlFailure`] when the library is missing or initialisation fails.
/// Per-device query failures are returned as warnings next to the data.
pub fn collect() -> Result<(NvmlSnapshot, Vec<ProbeWarning>), NvmlFailure> {
    let (api, init) = Api::load().map_err(|e| NvmlFailure {
        unavailable: true,
        warning: ProbeWarning::new(SourceKind::Nvml, WarningCode::LibraryNotFound, e),
    })?;
    // SAFETY: nvmlInit_v2 takes no arguments and may be called from any
    // thread.
    let rc = unsafe { init() };
    if rc != NVML_SUCCESS {
        let code = match rc {
            NVML_ERROR_LIB_RM_VERSION_MISMATCH => WarningCode::DriverVersionMismatch,
            _ => WarningCode::InitFailed,
        };
        return Err(NvmlFailure {
            // Library present but no driver loaded: treat as unavailable.
            unavailable: rc == NVML_ERROR_DRIVER_NOT_LOADED,
            warning: ProbeWarning::new(
                SourceKind::Nvml,
                code,
                format!("nvmlInit_v2: {}", api.error(rc)),
            ),
        });
    }
    let session = Session(&api);
    let mut warnings = Vec::new();
    let mut snap = NvmlSnapshot::default();

    if let Some(f) = api.driver_version {
        let mut buf = [0 as c_char; 128];
        // SAFETY: buffer and its length describe valid writable memory.
        let rc = unsafe { f(buf.as_mut_ptr(), 128) };
        if rc == NVML_SUCCESS {
            snap.driver_version = Some(buf_string(&buf)).filter(|s| !s.is_empty());
        }
    }
    if let Some(f) = api.cuda_version {
        let mut v: c_int = 0;
        // SAFETY: `v` is a valid out pointer.
        if unsafe { f(&raw mut v) } == NVML_SUCCESS {
            snap.cuda_driver_version = u32::try_from(v).ok().filter(|v| *v > 0);
        }
    }

    let mut count: c_uint = 0;
    // SAFETY: `count` is a valid out pointer.
    let rc = unsafe { (api.count)(&raw mut count) };
    if rc != NVML_SUCCESS {
        warnings.push(ProbeWarning::new(
            SourceKind::Nvml,
            WarningCode::QueryFailed,
            format!("nvmlDeviceGetCount_v2: {}", api.error(rc)),
        ));
        count = 0;
    }
    // A sane bound: NVML caps at 64 GPUs per node.
    for i in 0..count.min(64) {
        let mut h: NvmlDeviceT = std::ptr::null_mut();
        // SAFETY: `h` is a valid out pointer; `i < count`.
        let rc = unsafe { (api.handle)(i, &raw mut h) };
        if rc != NVML_SUCCESS || h.is_null() {
            warnings.push(ProbeWarning::new(
                SourceKind::Nvml,
                WarningCode::QueryFailed,
                format!("nvmlDeviceGetHandleByIndex_v2({i}): {}", api.error(rc)),
            ));
            continue;
        }
        snap.devices.push(device(&api, h, i));
    }
    drop(session);
    Ok((snap, warnings))
}

fn device(api: &Api, h: NvmlDeviceT, index: u32) -> NvmlDevice {
    let mut d = NvmlDevice {
        index,
        ..NvmlDevice::default()
    };
    let dev_str = |f: Option<FnDevStr>| -> Option<String> {
        let f = f?;
        let mut buf = [0 as c_char; 256];
        // SAFETY: valid handle from nvmlDeviceGetHandleByIndex_v2, buffer
        // and length describe writable memory.
        (unsafe { f(h, buf.as_mut_ptr(), 256) } == NVML_SUCCESS).then(|| buf_string(&buf))
    };
    d.name = dev_str(api.name).unwrap_or_default();
    d.uuid = dev_str(api.uuid).as_deref().and_then(normalize_uuid);
    if let Some(f) = api.pci {
        // SAFETY: PciInfo is plain old data; all-zero is a valid value.
        let mut p: PciInfo = unsafe { std::mem::zeroed() };
        // SAFETY: valid handle and out pointer.
        if unsafe { f(h, &raw mut p) } == NVML_SUCCESS {
            d.bus_id = buf_string(&p.bus_id).parse().ok().or_else(|| {
                Some(crate::pci::PciAddress {
                    domain: p.domain,
                    bus: u8::try_from(p.bus).ok()?,
                    device: u8::try_from(p.device).ok()?,
                    function: 0,
                })
            });
            d.pci_device_id = p.pci_device_id;
            d.pci_subsystem_id = p.pci_sub_system_id;
        }
    }
    if let Some(f) = api.cc {
        let (mut major, mut minor): (c_int, c_int) = (0, 0);
        // SAFETY: valid handle and out pointers.
        if unsafe { f(h, &raw mut major, &raw mut minor) } == NVML_SUCCESS {
            d.cc_major = u32::try_from(major).ok();
            d.cc_minor = u32::try_from(minor).ok();
        }
    }
    let mut got_mem = false;
    if let Some(f) = api.mem2 {
        let mut m = MemoryV2 {
            version: memory_v2_version(),
            total: 0,
            reserved: 0,
            free: 0,
            used: 0,
        };
        // SAFETY: valid handle; `m` carries the version NVML checks.
        if unsafe { f(h, &raw mut m) } == NVML_SUCCESS {
            d.memory_total = Some(m.total);
            d.memory_free = Some(m.free);
            d.memory_used = Some(m.used.saturating_add(m.reserved));
            got_mem = true;
        }
    }
    if !got_mem && let Some(f) = api.mem1 {
        let mut m = MemoryV1 {
            total: 0,
            free: 0,
            used: 0,
        };
        // SAFETY: valid handle and out pointer.
        if unsafe { f(h, &raw mut m) } == NVML_SUCCESS {
            d.memory_total = Some(m.total);
            d.memory_free = Some(m.free);
            d.memory_used = Some(m.used);
        }
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn struct_layouts_match_nvml_h() {
        // 16 + 5 * 4 + 32 bytes, 4-byte aligned.
        assert_eq!(size_of::<PciInfo>(), 68);
        assert_eq!(size_of::<MemoryV1>(), 24);
        assert_eq!(size_of::<MemoryV2>(), 40);
        assert_eq!(memory_v2_version(), 0x28 | (2 << 24));
    }

    #[test]
    fn strings_stop_at_nul() {
        let mut buf = [0 as c_char; 8];
        for (i, b) in b"580.9".iter().enumerate() {
            buf[i] = c_char::from_ne_bytes([*b]);
        }
        assert_eq!(buf_string(&buf), "580.9");
    }
}
