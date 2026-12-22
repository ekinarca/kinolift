//! Apple Metal devices via `objc2-metal`.
//!
//! `MTLCopyAllDevices` lists every GPU (Apple Silicon has one; Intel Macs
//! may have an iGPU, a dGPU and eGPUs). Feature families are probed with
//! `supportsFamily:`, which answers `NO` for families the OS does not know,
//! so asking for `Apple10` / `Metal4` on older systems is safe.
//! `architecture` exists from macOS 14 and is only called when the device
//! responds to it.

#![allow(
    unsafe_code,
    reason = "Metal is reached through Objective-C message sends"
)]

use super::macos::RegistryEntry;
use crate::observe::MetalDevice;
use objc2::rc::Retained;
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::sel;
use objc2_metal::{MTLCopyAllDevices, MTLDevice, MTLGPUFamily};

const APPLE_FAMILIES: [(u32, MTLGPUFamily); 10] = [
    (10, MTLGPUFamily::Apple10),
    (9, MTLGPUFamily::Apple9),
    (8, MTLGPUFamily::Apple8),
    (7, MTLGPUFamily::Apple7),
    (6, MTLGPUFamily::Apple6),
    (5, MTLGPUFamily::Apple5),
    (4, MTLGPUFamily::Apple4),
    (3, MTLGPUFamily::Apple3),
    (2, MTLGPUFamily::Apple2),
    (1, MTLGPUFamily::Apple1),
];

fn describe(dev: &Retained<ProtocolObject<dyn MTLDevice>>) -> MetalDevice {
    let name = dev.name().to_string();
    let registry_id = dev.registryID();
    let apple_family = APPLE_FAMILIES
        .iter()
        .find(|(_, f)| dev.supportsFamily(*f))
        .map(|(n, _)| *n);
    let architecture = if dev.respondsToSelector(sel!(architecture)) {
        Some(dev.architecture().name().to_string()).filter(|s| !s.is_empty())
    } else {
        None
    };
    let entry = RegistryEntry::from_id(registry_id);
    let apple = name.starts_with("Apple ");
    let gpu_cores = entry
        .as_ref()
        .filter(|_| apple)
        .and_then(|e| e.property_u64("gpu-core-count"))
        .and_then(|v| u32::try_from(v).ok())
        .filter(|v| *v > 0);
    let (pci_vendor_id, pci_device_id) = match entry.as_ref().filter(|_| !apple) {
        Some(e) => (
            e.search_parents_u64("vendor-id")
                .and_then(|v| u32::try_from(v & 0xFFFF).ok()),
            e.search_parents_u64("device-id")
                .and_then(|v| u32::try_from(v & 0xFFFF).ok()),
        ),
        None => (None, None),
    };
    MetalDevice {
        name,
        registry_id,
        unified_memory: dev.hasUnifiedMemory(),
        recommended_working_set: dev.recommendedMaxWorkingSetSize(),
        current_allocated: u64::try_from(dev.currentAllocatedSize()).unwrap_or(0),
        low_power: dev.isLowPower(),
        removable: dev.isRemovable(),
        headless: dev.isHeadless(),
        apple_family,
        mac2: dev.supportsFamily(MTLGPUFamily::Mac2),
        metal3: dev.supportsFamily(MTLGPUFamily::Metal3),
        metal4: dev.supportsFamily(MTLGPUFamily::Metal4),
        architecture,
        gpu_cores,
        pci_vendor_id,
        pci_device_id,
    }
}

/// Every Metal device on this Mac.
pub fn collect() -> Vec<MetalDevice> {
    objc2::rc::autoreleasepool(|_| {
        let devices = MTLCopyAllDevices();
        devices.iter().map(|d| describe(&d)).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_metal_finds_a_gpu() {
        let devs = collect();
        assert!(!devs.is_empty(), "every supported Mac has a Metal GPU");
        for d in &devs {
            assert!(!d.name.is_empty());
            assert!(d.recommended_working_set > 0);
        }
    }
}
