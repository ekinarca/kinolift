//! Cross-API merge edge cases on synthetic machines: identities that agree on
//! one key and disagree on another must never fold two GPUs into one.

mod common;

use common::{GIB, dxgi, linux_host, nvml, sysfs_gpu, vulkan, windows_host, with_sysfs};
use kinolift_hw::observe::NvmlDevice;
use kinolift_hw::{
    Arch, DeviceTarget, FastBackend, HardwareReport, MatchConfidence, SourceKind, VulkanDeviceType,
    VulkanDriverId, WarningCode, assemble, recommend,
};

const UUID: &str = "8086e20b-0000-0000-0000-000000000001";

fn bus(g: &kinolift_hw::GpuInfo) -> Option<String> {
    g.bus_id.map(|b| b.to_string())
}

fn conflicts(report: &HardwareReport) -> Vec<&str> {
    report
        .warnings
        .iter()
        .filter(|w| w.code == WarningCode::ConflictingIdentity)
        .map(|w| w.message.as_str())
        .collect()
}

/// Two Arc B580 cards whose Vulkan driver reports one device UUID for both
/// (Mesa's ANV derived it from the PCI device id, not the slot, for years).
/// The UUID would chain sysfs GPU 0 → Vulkan 0 → Vulkan 1 → sysfs GPU 1 into
/// a single "GPU" and drop the second card.
#[test]
fn shared_vulkan_uuid_never_merges_gpus_at_different_addresses() {
    let mut obs = with_sysfs(vec![
        sysfs_gpu("0000:03:00.0", 0x8086, 0xE20B, "xe"),
        sysfs_gpu("0000:04:00.0", 0x8086, 0xE20B, "xe"),
    ]);
    for (index, addr) in [(0, "0000:03:00.0"), (1, "0000:04:00.0")] {
        let mut v = vulkan(
            index,
            "Intel(R) Arc(tm) B580 Graphics (BMG G21)",
            0x8086,
            0xE20B,
            VulkanDeviceType::DiscreteGpu,
            Some(addr),
            VulkanDriverId::INTEL_OPEN_SOURCE_MESA,
            12 * GIB,
        );
        v.device_uuid = Some(UUID.to_owned());
        obs.vulkan.push(v);
    }
    let report = assemble(linux_host(32 * GIB), &obs);
    assert_eq!(report.gpus.len(), 2, "{:#?}", report.gpus);
    for (g, (addr, index)) in report
        .gpus
        .iter()
        .zip([("0000:03:00.0", 0), ("0000:04:00.0", 1)])
    {
        assert_eq!(bus(g).as_deref(), Some(addr));
        assert_eq!(g.vulkan.as_ref().map(|v| v.index), Some(index));
        assert!(g.vulkan_alternates.is_empty(), "{g:#?}");
        assert_eq!(g.match_confidence, MatchConfidence::Exact);
        assert!(g.sources.contains(&SourceKind::Sysfs));
    }
    assert!(
        !report
            .warnings
            .iter()
            .any(|w| w.code == WarningCode::DuplicateVulkanDriver),
        "{:?}",
        report.warnings
    );
    // Named by source and index only: warnings never carry identifiers.
    assert_eq!(
        conflicts(&report),
        vec![
            "Vulkan device 0 and Vulkan device 1 share a device UUID but have different PCI \
             addresses, so they are kept as separate GPUs"
        ]
    );

    // Each card is offered on its own Vulkan device.
    let rec = recommend(&report);
    let indices: Vec<Option<u32>> = rec
        .devices
        .iter()
        .filter(|d| matches!(d.device, DeviceTarget::Gpu { .. }))
        .map(|d| match d.fast.backend {
            FastBackend::NcnnVulkan { vulkan_index } => Some(vulkan_index),
            FastBackend::NcnnCpu => None,
        })
        .collect();
    assert_eq!(indices, vec![Some(0), Some(1)]);
}

/// Without sysfs the Vulkan addresses alone must keep the cards apart.
#[test]
fn shared_vulkan_uuid_without_sysfs_still_gives_two_gpus() {
    let mut obs = kinolift_hw::Observations::default();
    for (index, addr) in [(0, "0000:03:00.0"), (1, "0000:04:00.0")] {
        let mut v = vulkan(
            index,
            "Intel(R) Arc(tm) B580 Graphics (BMG G21)",
            0x8086,
            0xE20B,
            VulkanDeviceType::DiscreteGpu,
            Some(addr),
            VulkanDriverId::INTEL_OPEN_SOURCE_MESA,
            12 * GIB,
        );
        v.device_uuid = Some(UUID.to_owned());
        obs.vulkan.push(v);
    }
    let report = assemble(linux_host(32 * GIB), &obs);
    assert_eq!(report.gpus.len(), 2, "{:#?}", report.gpus);
    assert_eq!(conflicts(&report).len(), 1, "{:?}", report.warnings);
}

/// On Windows the LUID separates adapters the same way.
#[test]
fn shared_vulkan_uuid_never_merges_adapters_with_different_luids() {
    let mut obs = kinolift_hw::Observations {
        dxgi: vec![
            dxgi(
                0,
                "Intel(R) Arc(TM) B580 Graphics",
                0x8086,
                0xE20B,
                12 * GIB,
                16 * GIB,
                0x100,
            ),
            dxgi(
                1,
                "Intel(R) Arc(TM) B580 Graphics",
                0x8086,
                0xE20B,
                12 * GIB,
                16 * GIB,
                0x200,
            ),
        ],
        ..kinolift_hw::Observations::default()
    };
    for (index, luid) in [(0, 0x100), (1, 0x200)] {
        let mut v = vulkan(
            index,
            "Intel(R) Arc(TM) B580 Graphics",
            0x8086,
            0xE20B,
            VulkanDeviceType::DiscreteGpu,
            None,
            VulkanDriverId::INTEL_PROPRIETARY_WINDOWS,
            12 * GIB,
        );
        v.device_uuid = Some(UUID.to_owned());
        v.luid = Some(kinolift_hw::Luid { low: luid, high: 0 });
        obs.vulkan.push(v);
    }
    let report = assemble(windows_host(26_100, Arch::X86_64, 32 * GIB), &obs);
    assert_eq!(report.gpus.len(), 2, "{:#?}", report.gpus);
    for (g, (low, index)) in report.gpus.iter().zip([(0x100, 0), (0x200, 1)]) {
        assert_eq!(g.luid.map(|l| l.low), Some(low));
        assert_eq!(g.vulkan.as_ref().map(|v| v.index), Some(index));
        assert_eq!(g.match_confidence, MatchConfidence::Exact);
    }
    assert_eq!(conflicts(&report).len(), 1, "{:?}", report.warnings);
}

/// A Vulkan device that claims an NVML GPU's UUID while sitting at another
/// GPU's address belongs to the GPU at its address.
#[test]
fn address_outranks_a_contradicting_uuid() {
    let mut obs = with_sysfs(vec![
        sysfs_gpu("0000:01:00.0", 0x10DE, 0x2684, "nvidia"),
        sysfs_gpu("0000:02:00.0", 0x10DE, 0x2684, "nvidia"),
    ]);
    let mut snap = nvml(
        "0000:01:00.0",
        0x2684,
        "NVIDIA GeForce RTX 4090",
        Some((8, 9)),
        24 * GIB,
        Some("580.95.05"),
    );
    // UUIDs as every source stores them, normalised (`pci::normalize_uuid`).
    snap.devices[0].uuid = Some("aaaaaaaa-0000-0000-0000-000000000001".to_owned());
    snap.devices.push(NvmlDevice {
        index: 1,
        uuid: Some("bbbbbbbb-0000-0000-0000-000000000002".to_owned()),
        bus_id: Some("0000:02:00.0".parse().expect("pci address")),
        ..snap.devices[0].clone()
    });
    obs.nvml = Some(snap);
    for (index, addr) in [(0, "0000:01:00.0"), (1, "0000:02:00.0")] {
        let mut v = vulkan(
            index,
            "NVIDIA GeForce RTX 4090",
            0x10DE,
            0x2684,
            VulkanDeviceType::DiscreteGpu,
            Some(addr),
            VulkanDriverId::NVIDIA_PROPRIETARY,
            24 * GIB,
        );
        // Both claim the first GPU's UUID.
        v.device_uuid = Some("aaaaaaaa-0000-0000-0000-000000000001".to_owned());
        obs.vulkan.push(v);
    }
    let report = assemble(linux_host(64 * GIB), &obs);
    assert_eq!(report.gpus.len(), 2, "{:#?}", report.gpus);
    for (g, (addr, index)) in report
        .gpus
        .iter()
        .zip([("0000:01:00.0", 0), ("0000:02:00.0", 1)])
    {
        assert_eq!(bus(g).as_deref(), Some(addr));
        assert_eq!(g.vulkan.as_ref().map(|v| v.index), Some(index));
        assert!(g.sources.contains(&SourceKind::Nvml), "{g:#?}");
        assert!(g.vulkan_alternates.is_empty(), "{g:#?}");
    }
    assert!(!conflicts(&report).is_empty(), "{:?}", report.warnings);
}
