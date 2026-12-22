//! Identifiers that tie one physical GPU together across APIs: PCI bus
//! addresses (Linux sysfs, NVML, `VK_EXT_pci_bus_info`), Windows adapter
//! LUIDs (DXGI, `VkPhysicalDeviceIDProperties`) and device UUIDs (NVML,
//! Vulkan).
//!
//! All three serialise as strings so recorded reports stay readable and
//! diffable.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::fmt::Write as _;
use std::str::FromStr;

/// PCI vendor ids that matter to the probe.
///
/// Sources: the PCI ID repository (<https://pci-ids.ucw.cz/>), the Vulkan
/// registry for the non-PCI vendor ids (`VkVendorId`), and Microsoft's
/// DXGI documentation for the ACPI-style `QCOM` id used by Snapdragon
/// adapters on Windows.
pub mod vendor_id {
    /// NVIDIA Corporation.
    pub const NVIDIA: u32 = 0x10DE;
    /// Advanced Micro Devices (ATI legacy id, used by every Radeon).
    pub const AMD: u32 = 0x1002;
    /// Intel Corporation.
    pub const INTEL: u32 = 0x8086;
    /// Apple Inc. (`MoltenVK` and Metal report Apple GPUs with it).
    pub const APPLE: u32 = 0x106B;
    /// Qualcomm, as reported by Vulkan drivers for Adreno.
    pub const QUALCOMM: u32 = 0x5143;
    /// Qualcomm, as reported by DXGI on Windows on Arm (`"QCOM"` in ASCII).
    pub const QUALCOMM_ACPI: u32 = 0x4D4F_4351;
    /// Arm Ltd. (Mali).
    pub const ARM: u32 = 0x13B5;
    /// Microsoft (Basic Render Driver, Hyper-V synthetic adapters).
    pub const MICROSOFT: u32 = 0x1414;
    /// `VK_VENDOR_ID_MESA`: llvmpipe / lavapipe software rasteriser.
    pub const MESA: u32 = 0x10005;
    /// Google (`SwiftShader` software Vulkan).
    pub const GOOGLE: u32 = 0x1AE0;
    /// `VMware` SVGA adapters.
    pub const VMWARE: u32 = 0x15AD;
    /// Oracle `VirtualBox` graphics adapter.
    pub const VIRTUALBOX: u32 = 0x80EE;
    /// Red Hat / virtio-gpu.
    pub const REDHAT_VIRTIO: u32 = 0x1AF4;
    /// QEMU standard VGA (bochs).
    pub const QEMU: u32 = 0x1234;
    /// Parallels display adapter.
    pub const PARALLELS: u32 = 0x1AB8;
    /// `DeviceId` of the Microsoft Basic Render Driver (WARP).
    pub const MICROSOFT_BASIC_RENDER_DEVICE: u32 = 0x008C;
}

/// A PCI function address: `domain:bus:device.function`, as Linux prints
/// it (`0000:01:00.0`).
///
/// Parsing accepts the 8-digit domain NVML and `nvidia-smi` print
/// (`00000000:01:00.0`) and a bare `bus:device.function` (domain 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct PciAddress {
    /// PCI segment (domain).
    pub domain: u32,
    /// Bus number.
    pub bus: u8,
    /// Device (slot) number, 0–31.
    pub device: u8,
    /// Function number, 0–7.
    pub function: u8,
}

impl PciAddress {
    /// Address from a KFD topology node's `domain` and `location_id`
    /// (`location_id = bus << 8 | device << 3 | function`, see
    /// `drivers/gpu/drm/amd/amdkfd/kfd_topology.c`).
    pub fn from_kfd(domain: u32, location_id: u32) -> Self {
        let devfn = location_id & 0xFF;
        Self {
            domain,
            bus: u8::try_from((location_id >> 8) & 0xFF).unwrap_or(0),
            device: u8::try_from(devfn >> 3).unwrap_or(0),
            function: u8::try_from(devfn & 0x7).unwrap_or(0),
        }
    }
}

impl fmt::Display for PciAddress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:04x}:{:02x}:{:02x}.{:x}",
            self.domain, self.bus, self.device, self.function
        )
    }
}

/// Why a string is not a PCI address.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("not a PCI address: {0:?}")]
pub struct ParsePciAddressError(pub String);

impl FromStr for PciAddress {
    type Err = ParsePciAddressError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let err = || ParsePciAddressError(s.to_owned());
        let t = s.trim();
        let (head, function) = t.rsplit_once('.').ok_or_else(err)?;
        let mut parts: Vec<&str> = head.split(':').collect();
        let device = parts.pop().ok_or_else(err)?;
        let bus = parts.pop().ok_or_else(err)?;
        let domain = match parts.as_slice() {
            [] => "0",
            [d] => d,
            _ => return Err(err()),
        };
        let hex = |v: &str, max_len: usize| -> Result<u32, ParsePciAddressError> {
            if v.is_empty() || v.len() > max_len || !v.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(err());
            }
            u32::from_str_radix(v, 16).map_err(|_| err())
        };
        let domain = hex(domain, 8)?;
        let bus = u8::try_from(hex(bus, 2)?).map_err(|_| err())?;
        let device = u8::try_from(hex(device, 2)?).map_err(|_| err())?;
        let function = u8::try_from(hex(function, 1)?).map_err(|_| err())?;
        if device > 31 || function > 7 {
            return Err(err());
        }
        Ok(Self {
            domain,
            bus,
            device,
            function,
        })
    }
}

impl TryFrom<String> for PciAddress {
    type Error = ParsePciAddressError;
    fn try_from(s: String) -> Result<Self, Self::Error> {
        s.parse()
    }
}

impl From<PciAddress> for String {
    fn from(a: PciAddress) -> Self {
        a.to_string()
    }
}

/// A Windows adapter LUID (locally unique identifier).
///
/// DXGI reports it as `LUID { LowPart, HighPart }`; Vulkan reports the same
/// value as the 8-byte memory image of that struct in
/// `VkPhysicalDeviceIDProperties::deviceLUID`. Both convert to this type, so
/// equal LUIDs mean the same adapter. Serialised as `"0x<high><low>"` in hex.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Luid {
    /// `LUID::LowPart`.
    pub low: u32,
    /// `LUID::HighPart`.
    pub high: i32,
}

impl Luid {
    /// From the 8-byte image Vulkan and D3D12 interop use (little endian,
    /// `LowPart` first).
    pub fn from_bytes(b: [u8; 8]) -> Self {
        Self {
            low: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            high: i32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        }
    }

    /// The 8-byte image (inverse of [`Luid::from_bytes`]).
    pub fn to_bytes(self) -> [u8; 8] {
        let l = self.low.to_le_bytes();
        let h = self.high.to_le_bytes();
        [l[0], l[1], l[2], l[3], h[0], h[1], h[2], h[3]]
    }

    /// The LUID as one 64-bit value (`HighPart << 32 | LowPart`).
    pub fn as_u64(self) -> u64 {
        (u64::from(self.high.cast_unsigned()) << 32) | u64::from(self.low)
    }
}

impl fmt::Display for Luid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:016x}", self.as_u64())
    }
}

/// Why a string is not a LUID.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("not a LUID: {0:?}")]
pub struct ParseLuidError(pub String);

impl FromStr for Luid {
    type Err = ParseLuidError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let t = s.trim();
        let digits = t
            .strip_prefix("0x")
            .or_else(|| t.strip_prefix("0X"))
            .unwrap_or(t);
        if digits.is_empty() || digits.len() > 16 {
            return Err(ParseLuidError(s.to_owned()));
        }
        let v = u64::from_str_radix(digits, 16).map_err(|_| ParseLuidError(s.to_owned()))?;
        Ok(Self {
            low: u32::try_from(v & 0xFFFF_FFFF).unwrap_or(0),
            high: u32::try_from(v >> 32).unwrap_or(0).cast_signed(),
        })
    }
}

impl TryFrom<String> for Luid {
    type Error = ParseLuidError;
    fn try_from(s: String) -> Result<Self, Self::Error> {
        s.parse()
    }
}

impl From<Luid> for String {
    fn from(l: Luid) -> Self {
        l.to_string()
    }
}

/// Normalise a GPU UUID to lowercase `8-4-4-4-12` form.
///
/// Accepts NVML / `nvidia-smi` strings (`GPU-1b2c...`), dashed or plain hex.
/// Returns `None` for anything that is not 16 bytes of hex, and for the
/// all-zero UUID drivers report when they have none.
pub fn normalize_uuid(s: &str) -> Option<String> {
    let t = s.trim();
    let t = t
        .strip_prefix("GPU-")
        .or_else(|| t.strip_prefix("gpu-"))
        .unwrap_or(t);
    let hex: String = t.chars().filter(|c| *c != '-').collect();
    if hex.len() != 32 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    if hex.bytes().all(|b| b == b'0') {
        return None;
    }
    let h = hex.to_ascii_lowercase();
    Some(format!(
        "{}-{}-{}-{}-{}",
        &h[0..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    ))
}

/// Format 16 raw UUID bytes (Vulkan `deviceUUID`) in normalised form.
pub fn uuid_from_bytes(b: &[u8; 16]) -> Option<String> {
    let hex = b.iter().fold(String::with_capacity(32), |mut s, x| {
        let _ = write!(s, "{x:02x}");
        s
    });
    normalize_uuid(&hex)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn pci_address_forms() {
        let a: PciAddress = "0000:01:00.0".parse().unwrap();
        assert_eq!(a.to_string(), "0000:01:00.0");
        let b: PciAddress = "00000000:01:00.0".parse().unwrap();
        assert_eq!(a, b);
        let c: PciAddress = "0A:1f.7".parse().unwrap();
        assert_eq!(c.to_string(), "0000:0a:1f.7");
        let d: PciAddress = "10000:e1:00.0".parse().unwrap();
        assert_eq!(d.domain, 0x10000);
        assert_eq!(d.to_string(), "10000:e1:00.0");
        for bad in [
            "",
            "01:00",
            "0000:01:20.0",
            "0000:01:00.8",
            "zz:00.0",
            "0:0:0:0.0",
        ] {
            assert!(bad.parse::<PciAddress>().is_err(), "{bad}");
        }
    }

    #[test]
    fn kfd_location_id() {
        // 0000:03:00.0 -> location_id 0x300 = 768.
        assert_eq!(PciAddress::from_kfd(0, 768).to_string(), "0000:03:00.0");
        // c5:00.1 -> 0xc501
        assert_eq!(PciAddress::from_kfd(0, 0xc501).to_string(), "0000:c5:00.1");
    }

    #[test]
    fn luid_bytes_match_dxgi_fields() {
        let l = Luid {
            low: 0x0001_2345,
            high: 0,
        };
        let bytes = l.to_bytes();
        assert_eq!(bytes, [0x45, 0x23, 0x01, 0, 0, 0, 0, 0]);
        assert_eq!(Luid::from_bytes(bytes), l);
        assert_eq!(l.to_string(), "0x0000000000012345");
        assert_eq!("0x0000000000012345".parse::<Luid>().unwrap(), l);
    }

    #[test]
    fn uuid_normalisation() {
        assert_eq!(
            normalize_uuid("GPU-1B2C3D4E-0000-1111-2222-333344445555").as_deref(),
            Some("1b2c3d4e-0000-1111-2222-333344445555")
        );
        assert_eq!(normalize_uuid("00000000-0000-0000-0000-000000000000"), None);
        assert_eq!(normalize_uuid("GPU-xyz"), None);
        let b = [0xabu8; 16];
        assert_eq!(
            uuid_from_bytes(&b).as_deref(),
            Some("abababab-abab-abab-abab-abababababab")
        );
    }

    proptest! {
        #[test]
        fn pci_roundtrip(domain in 0u32..0x10_0000, bus: u8, device in 0u8..32, function in 0u8..8) {
            let a = PciAddress { domain, bus, device, function };
            prop_assert_eq!(a.to_string().parse::<PciAddress>().unwrap(), a);
        }

        #[test]
        fn luid_roundtrip(low: u32, high: i32) {
            let l = Luid { low, high };
            prop_assert_eq!(Luid::from_bytes(l.to_bytes()), l);
            prop_assert_eq!(l.to_string().parse::<Luid>().unwrap(), l);
        }

        #[test]
        fn parsers_never_panic(s in "\\PC{0,40}") {
            let _ = s.parse::<PciAddress>();
            let _ = s.parse::<Luid>();
            let _ = normalize_uuid(&s);
        }
    }
}
