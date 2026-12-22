//! Driver version decoding.
//!
//! Vulkan's `driverVersion` is vendor-defined. The packings below are the
//! ones the drivers actually use (the same table the Vulkan hardware
//! database, gpuinfo.org, applies):
//!
//! - NVIDIA: 10.8.8.6 bits (`580.95.05`).
//! - Intel on Windows: 18.14 bits, printed as Intel's short driver number
//!   (`101.6130`).
//! - `MoltenVK`: `major * 10000 + minor * 100 + patch`
//!   (`MVK_MAKE_VERSION` in `mvk_private_api.h`).
//! - Everyone else (Mesa, AMD, Intel on Linux, Qualcomm, Arm): the Vulkan
//!   `VK_MAKE_VERSION` packing, 10.10.12 bits.
//!
//! On Windows DXGI exposes the user-mode driver version as four 16-bit
//! fields (`IDXGIAdapter::CheckInterfaceSupport`), e.g. `32.0.15.8157`. NVIDIA's
//! public number is the last five digits (`581.57`); Intel's is the last two
//! fields (`101.6130`).

use crate::pci::vendor_id;
use crate::report::{OsFamily, VulkanDriverId};

/// Decode a Vulkan `driverVersion` for display.
pub fn decode_vulkan_driver_version(
    vendor: u32,
    driver_id: Option<VulkanDriverId>,
    raw: u32,
    os: OsFamily,
) -> String {
    let id = driver_id.unwrap_or(VulkanDriverId(0));
    if id == VulkanDriverId::MOLTENVK {
        return format!("{}.{}.{}", raw / 10_000, (raw / 100) % 100, raw % 100);
    }
    let nvidia_blob = vendor == vendor_id::NVIDIA
        && (id == VulkanDriverId::NVIDIA_PROPRIETARY || driver_id.is_none());
    if nvidia_blob {
        let major = (raw >> 22) & 0x3FF;
        let minor = (raw >> 14) & 0xFF;
        let sub = (raw >> 6) & 0xFF;
        return if sub == 0 {
            format!("{major}.{minor:02}")
        } else {
            format!("{major}.{minor:02}.{sub:02}")
        };
    }
    let intel_windows = vendor == vendor_id::INTEL
        && (id == VulkanDriverId::INTEL_PROPRIETARY_WINDOWS
            || (driver_id.is_none() && os == OsFamily::Windows));
    if intel_windows {
        return format!("{}.{}", raw >> 14, raw & 0x3FFF);
    }
    format!("{}.{}.{}", raw >> 22, (raw >> 12) & 0x3FF, raw & 0xFFF)
}

/// Decode a Vulkan `apiVersion` (`VK_MAKE_API_VERSION`, the variant bits are
/// dropped).
pub fn decode_vulkan_api_version(raw: u32) -> String {
    format!(
        "{}.{}.{}",
        (raw >> 22) & 0x7F,
        (raw >> 12) & 0x3FF,
        raw & 0xFFF
    )
}

/// Split DXGI's packed user-mode driver version into its four fields.
pub fn umd_parts(packed: i64) -> [u16; 4] {
    let v = packed.cast_unsigned();
    let field = |shift: u32| u16::try_from((v >> shift) & 0xFFFF).unwrap_or(0);
    [field(48), field(32), field(16), field(0)]
}

/// Format the four UMD fields as Windows shows them (`32.0.15.8157`).
pub fn umd_string(parts: [u16; 4]) -> String {
    format!("{}.{}.{}.{}", parts[0], parts[1], parts[2], parts[3])
}

/// NVIDIA's public driver number from the Windows UMD version:
/// `32.0.15.8157` → `581.57`.
pub fn nvidia_version_from_umd(parts: [u16; 4]) -> String {
    let digits = format!("{}{:04}", parts[2] % 10, parts[3]);
    let (major, minor) = digits.split_at(digits.len() - 2);
    format!("{major}.{minor}")
}

/// Intel's public driver number from the Windows UMD version:
/// `32.0.101.6130` → `101.6130`.
pub fn intel_version_from_umd(parts: [u16; 4]) -> String {
    format!("{}.{}", parts[2], parts[3])
}

/// The vendor-notation driver version for a DXGI adapter.
pub fn dxgi_driver_version(vendor: u32, parts: [u16; 4]) -> String {
    match vendor {
        vendor_id::NVIDIA => nvidia_version_from_umd(parts),
        vendor_id::INTEL => intel_version_from_umd(parts),
        _ => umd_string(parts),
    }
}

/// Major number of an NVIDIA driver version (`"580.95.05"` → 580).
pub fn nvidia_driver_major(version: &str) -> Option<u32> {
    let t = version.trim();
    let end = t.find(|c: char| !c.is_ascii_digit()).unwrap_or(t.len());
    t[..end].parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn nv_pack(major: u32, minor: u32, sub: u32) -> u32 {
        (major << 22) | (minor << 14) | (sub << 6)
    }

    #[test]
    fn nvidia_vulkan() {
        let raw = nv_pack(580, 95, 5);
        assert_eq!(
            decode_vulkan_driver_version(
                0x10DE,
                Some(VulkanDriverId::NVIDIA_PROPRIETARY),
                raw,
                OsFamily::Linux
            ),
            "580.95.05"
        );
        assert_eq!(
            decode_vulkan_driver_version(0x10DE, None, nv_pack(581, 57, 0), OsFamily::Windows),
            "581.57"
        );
        // NVK uses the Mesa packing.
        let mesa = (25 << 22) | (3 << 12) | 1;
        assert_eq!(
            decode_vulkan_driver_version(
                0x10DE,
                Some(VulkanDriverId::MESA_NVK),
                mesa,
                OsFamily::Linux
            ),
            "25.3.1"
        );
    }

    #[test]
    fn intel_vulkan() {
        let raw = (101 << 14) | 0x17F2;
        assert_eq!(
            decode_vulkan_driver_version(
                0x8086,
                Some(VulkanDriverId::INTEL_PROPRIETARY_WINDOWS),
                raw,
                OsFamily::Windows
            ),
            "101.6130"
        );
        let anv = (25 << 22) | (2 << 12) | 4;
        assert_eq!(
            decode_vulkan_driver_version(
                0x8086,
                Some(VulkanDriverId::INTEL_OPEN_SOURCE_MESA),
                anv,
                OsFamily::Linux
            ),
            "25.2.4"
        );
    }

    #[test]
    fn moltenvk() {
        assert_eq!(
            decode_vulkan_driver_version(
                0x106B,
                Some(VulkanDriverId::MOLTENVK),
                10403,
                OsFamily::Macos
            ),
            "1.4.3"
        );
    }

    #[test]
    fn api_version() {
        // VK_MAKE_API_VERSION(0, 1, 3, 281)
        let raw = (1 << 22) | (3 << 12) | 0x119;
        assert_eq!(decode_vulkan_api_version(raw), "1.3.281");
    }

    #[test]
    fn dxgi_umd() {
        let packed: i64 = (32 << 48) | (15 << 16) | 0x1FDD;
        let parts = umd_parts(packed);
        assert_eq!(parts, [32, 0, 15, 8157]);
        assert_eq!(umd_string(parts), "32.0.15.8157");
        assert_eq!(dxgi_driver_version(0x10DE, parts), "581.57");
        assert_eq!(dxgi_driver_version(0x10DE, [32, 0, 15, 6094]), "560.94");
        assert_eq!(dxgi_driver_version(0x8086, [32, 0, 101, 6130]), "101.6130");
        assert_eq!(
            dxgi_driver_version(0x1002, [32, 0, 21025, 1024]),
            "32.0.21025.1024"
        );
    }

    #[test]
    fn majors() {
        assert_eq!(nvidia_driver_major("580.95.05"), Some(580));
        assert_eq!(nvidia_driver_major("566.36"), Some(566));
        assert_eq!(nvidia_driver_major("x"), None);
    }

    proptest! {
        #[test]
        fn decoding_never_panics(vendor: u32, id in proptest::option::of(0u32..64), raw: u32, packed: i64) {
            for os in [OsFamily::Linux, OsFamily::Windows, OsFamily::Macos] {
                let _ = decode_vulkan_driver_version(vendor, id.map(VulkanDriverId), raw, os);
            }
            let parts = umd_parts(packed);
            let _ = dxgi_driver_version(vendor, parts);
            let _ = decode_vulkan_api_version(raw);
        }
    }
}
