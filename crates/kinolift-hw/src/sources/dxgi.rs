//! Windows adapters via DXGI.
//!
//! `IDXGIFactory6::EnumAdapterByGpuPreference(HIGH_PERFORMANCE)` lists
//! adapters with the high-performance GPU first (falling back to
//! `IDXGIFactory1::EnumAdapters1` before Windows 10 1803). Per adapter:
//! `DXGI_ADAPTER_DESC1` (description, PCI ids, memory sizes, LUID, software
//! flag), the user-mode driver version (`CheckInterfaceSupport` with
//! `IDXGIDevice`) and, through `IDXGIAdapter3::QueryVideoMemoryInfo`, the
//! OS memory budget that reveals the NVIDIA system-memory fallback. The
//! classification of this data lives in [`crate::merge`] and is tested on
//! recorded adapters.

#![allow(
    unsafe_code,
    reason = "DXGI is a COM API: every call goes through raw interface pointers"
)]

use crate::observe::DxgiAdapter;
use crate::pci::Luid;
use crate::report::{ProbeWarning, SourceKind, WarningCode};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_NOT_FOUND,
    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter1,
    IDXGIAdapter3, IDXGIDevice, IDXGIFactory1, IDXGIFactory6,
};
use windows::core::Interface as _;

/// Why DXGI produced nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxgiFailure {
    /// The warning to report.
    pub warning: ProbeWarning,
}

fn describe(adapter: &IDXGIAdapter1, order: u32) -> Result<DxgiAdapter, windows::core::Error> {
    // SAFETY: valid COM interface obtained from the factory.
    let desc = unsafe { adapter.GetDesc1() }?;
    let len = desc
        .Description
        .iter()
        .position(|c| *c == 0)
        .unwrap_or(desc.Description.len());
    let description = String::from_utf16_lossy(&desc.Description[..len])
        .trim()
        .to_owned();
    // SAFETY: valid interface; IDXGIDevice's IID is a static GUID.
    let umd_version = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
        .ok()
        .map(crate::driver::umd_parts);
    let mut a = DxgiAdapter {
        order,
        description,
        vendor_id: desc.VendorId,
        device_id: desc.DeviceId,
        subsys_id: desc.SubSysId,
        revision: desc.Revision,
        dedicated_video_memory: u64::try_from(desc.DedicatedVideoMemory).unwrap_or(u64::MAX),
        dedicated_system_memory: u64::try_from(desc.DedicatedSystemMemory).unwrap_or(u64::MAX),
        shared_system_memory: u64::try_from(desc.SharedSystemMemory).unwrap_or(u64::MAX),
        luid: Some(Luid {
            low: desc.AdapterLuid.LowPart,
            high: desc.AdapterLuid.HighPart,
        }),
        software: desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0.cast_unsigned()) != 0,
        umd_version,
        ..DxgiAdapter::default()
    };
    if let Ok(a3) = adapter.cast::<IDXGIAdapter3>() {
        let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: node 0 always exists; `local` is a valid out pointer.
        if unsafe { a3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &raw mut local) }
            .is_ok()
        {
            a.local_budget = Some(local.Budget);
            a.local_usage = Some(local.CurrentUsage);
        }
        let mut non_local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: as above.
        if unsafe {
            a3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &raw mut non_local)
        }
        .is_ok()
        {
            a.non_local_budget = Some(non_local.Budget);
            a.non_local_usage = Some(non_local.CurrentUsage);
        }
    }
    Ok(a)
}

/// Enumerate DXGI adapters.
///
/// # Errors
///
/// [`DxgiFailure`] when no factory can be created.
pub fn collect() -> Result<(Vec<DxgiAdapter>, Vec<ProbeWarning>), DxgiFailure> {
    // SAFETY: plain factory creation; COM initialisation is not required
    // for DXGI.
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.map_err(|e| DxgiFailure {
        warning: ProbeWarning::new(
            SourceKind::Dxgi,
            WarningCode::InitFailed,
            format!("CreateDXGIFactory1: {e}"),
        ),
    })?;
    let f6 = factory.cast::<IDXGIFactory6>().ok();
    let mut out = Vec::new();
    let mut warnings = Vec::new();
    // DXGI never exposes more than a handful of adapters; 32 bounds a
    // misbehaving driver.
    for i in 0..32u32 {
        let adapter: Result<IDXGIAdapter1, _> = match &f6 {
            // SAFETY: valid factory; index past the end yields NOT_FOUND.
            Some(f6) => unsafe {
                f6.EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
            },
            // SAFETY: as above.
            None => unsafe { factory.EnumAdapters1(i) },
        };
        match adapter {
            Ok(a) => match describe(&a, i) {
                Ok(d) => out.push(d),
                Err(e) => warnings.push(ProbeWarning::new(
                    SourceKind::Dxgi,
                    WarningCode::QueryFailed,
                    format!("adapter {i}: GetDesc1: {e}"),
                )),
            },
            Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(e) => {
                warnings.push(ProbeWarning::new(
                    SourceKind::Dxgi,
                    WarningCode::QueryFailed,
                    format!("adapter {i}: {e}"),
                ));
                break;
            }
        }
    }
    Ok((out, warnings))
}
