//! Property tests: `recommend` and `assemble` never panic and keep their
//! invariants for arbitrary input, and the live probe is total and bounded.

mod common;

use kinolift_hw::observe::{
    DxgiAdapter, MetalDevice, NvmlDevice, NvmlSnapshot, SmiGpu, SysfsPciGpu, SysfsSnapshot,
};
use kinolift_hw::{
    AmdDetails, AmdFamily, AppleDetails, Arch, ComputeCapability, CpuInfo, DeviceTarget,
    DriverInfo, FastBackend, GpuInfo, GpuKind, GpuMemory, GpuVendor, HardwareReport, HostInfo,
    IntelDetails, IntelFamily, KfdAccess, Luid, MatchConfidence, MemoryInfo, MetalSupport,
    NvidiaDetails, Observations, OsFamily, OsInfo, PciAddress, ProbeOptions, QualityTier,
    SourceKind, SourceOutcome, SourceReport, Version, VulkanDevice, VulkanDeviceType,
    VulkanDriverId, assemble, recommend,
};
use proptest::prelude::*;
use std::time::{Duration, Instant};

fn os_strategy() -> impl Strategy<Value = OsInfo> {
    (
        prop_oneof![
            Just(OsFamily::Linux),
            Just(OsFamily::Windows),
            Just(OsFamily::Macos),
            Just(OsFamily::Other)
        ],
        proptest::option::of((0u32..40, 0u32..10)),
        proptest::option::of(0u32..40_000),
        prop_oneof![
            Just(Arch::X86_64),
            Just(Arch::Aarch64),
            Just(Arch::X86),
            Just(Arch::Other)
        ],
        any::<bool>(),
    )
        .prop_map(|(family, version, build, arch, translated)| OsInfo {
            family,
            name: "os".to_owned(),
            version: version.map(|(a, b)| Version::new(a, b, 0)),
            build,
            kernel: None,
            process_arch: arch,
            machine_arch: arch,
            translated,
        })
}

fn memory_strategy() -> impl Strategy<Value = MemoryInfo> {
    (
        any::<u64>(),
        any::<u64>(),
        proptest::option::of(any::<u64>()),
    )
        .prop_map(|(t, a, c)| MemoryInfo {
            total_bytes: t,
            available_bytes: a,
            swap_total_bytes: 0,
            cgroup_limit_bytes: c,
        })
}

fn vulkan_strategy() -> impl Strategy<Value = Option<VulkanDevice>> {
    proptest::option::of(
        (0u32..8, 0u32..40, any::<bool>(), 0i32..5, any::<u64>()).prop_map(
            |(index, driver, compute, dtype, local)| VulkanDevice {
                index,
                name: "vk".to_owned(),
                driver_id: Some(VulkanDriverId(driver)),
                has_compute_queue: compute,
                device_type: VulkanDeviceType::from_raw(dtype),
                device_local_bytes: local,
                ..VulkanDevice::default()
            },
        ),
    )
}

#[allow(
    clippy::too_many_lines,
    reason = "one strategy per field, read top to bottom"
)]
fn gpu_strategy() -> impl Strategy<Value = GpuInfo> {
    let vendor = prop_oneof![
        Just(GpuVendor::Nvidia),
        Just(GpuVendor::Amd),
        Just(GpuVendor::Intel),
        Just(GpuVendor::Apple),
        Just(GpuVendor::Qualcomm),
        Just(GpuVendor::Arm),
        Just(GpuVendor::MicrosoftSoftware),
        Just(GpuVendor::Other),
    ];
    let kind = prop_oneof![
        Just(GpuKind::Discrete),
        Just(GpuKind::Integrated),
        Just(GpuKind::Unified),
        Just(GpuKind::Virtual),
        Just(GpuKind::Software),
        Just(GpuKind::Unknown),
    ];
    let amd_family = prop_oneof![
        Just(AmdFamily::Gcn),
        Just(AmdFamily::Polaris),
        Just(AmdFamily::Vega),
        Just(AmdFamily::Cdna),
        Just(AmdFamily::Rdna1),
        Just(AmdFamily::Rdna2),
        Just(AmdFamily::Rdna3),
        Just(AmdFamily::Rdna3_5),
        Just(AmdFamily::Rdna4),
        Just(AmdFamily::Unknown),
    ];
    let intel_family = prop_oneof![
        Just(IntelFamily::ArcAlchemist),
        Just(IntelFamily::ArcBattlemage),
        Just(IntelFamily::XeLpgMeteorLake),
        Just(IntelFamily::ArrowLake),
        Just(IntelFamily::LunarLake),
        Just(IntelFamily::PantherLake),
        Just(IntelFamily::WildcatLake),
        Just(IntelFamily::NovaLake),
        Just(IntelFamily::DataCenter),
        Just(IntelFamily::XeLegacy),
        Just(IntelFamily::PreXe),
        Just(IntelFamily::Unknown),
    ];
    (
        (
            vendor,
            kind,
            proptest::option::of((0u32..20, 0u32..10)),
            any::<bool>(),
        ),
        (
            amd_family,
            any::<bool>(),
            intel_family,
            proptest::option::of(any::<bool>()),
            any::<bool>(),
        ),
        (
            proptest::option::of(any::<u64>()),
            proptest::option::of(any::<u64>()),
            proptest::option::of(any::<u64>()),
            prop_oneof![
                Just(KfdAccess::Granted),
                Just(KfdAccess::Denied),
                Just(KfdAccess::Missing),
                Just(KfdAccess::Unknown),
            ],
        ),
        (
            proptest::option::of("[0-9.]{0,12}"),
            vulkan_strategy(),
            proptest::collection::vec(vulkan_strategy(), 0..2),
        ),
    )
        .prop_map(
            |(
                (vendor, kind, cc, turing16),
                (fam, apu, ifam, xmx, listed),
                (ded, shared, rws, kfd_access),
                (driver, vk, alts),
            )| {
                GpuInfo {
                    name: "gpu".to_owned(),
                    vendor,
                    vendor_id: None,
                    kind,
                    pci: None,
                    bus_id: None,
                    luid: None,
                    uuid: None,
                    boot_display: None,
                    memory: GpuMemory {
                        dedicated_bytes: ded,
                        shared_bytes: shared,
                        unified: kind == GpuKind::Unified,
                        recommended_working_set_bytes: rws,
                        ..GpuMemory::default()
                    },
                    driver: DriverInfo {
                        kernel_module: None,
                        version: driver,
                        cuda_driver_version: None,
                    },
                    nvidia: (vendor == GpuVendor::Nvidia).then(|| NvidiaDetails {
                        compute_capability: cc.map(|(a, b)| ComputeCapability::new(a, b)),
                        architecture: None,
                        turing_without_tensor_cores: turing16,
                    }),
                    amd: (vendor == GpuVendor::Amd).then_some(AmdDetails {
                        gfx_target: None,
                        family: fam,
                        chip: None,
                        apu,
                        kfd_node: None,
                        kfd_access,
                    }),
                    intel: (vendor == GpuVendor::Intel).then_some(IntelDetails {
                        family: ifam,
                        platform: None,
                        xmx,
                        xpu_listed: listed,
                    }),
                    apple: (vendor == GpuVendor::Apple).then(|| AppleDetails {
                        chip: None,
                        generation: None,
                        variant: None,
                        gpu_cores: None,
                        architecture: None,
                        metal: MetalSupport::default(),
                        registry_id: None,
                    }),
                    vulkan: vk,
                    vulkan_alternates: alts.into_iter().flatten().collect(),
                    sources: Vec::new(),
                    match_confidence: MatchConfidence::SingleSource,
                }
            },
        )
}

fn report_strategy() -> impl Strategy<Value = HardwareReport> {
    (
        os_strategy(),
        memory_strategy(),
        proptest::collection::vec(gpu_strategy(), 0..5),
        any::<bool>(),
    )
        .prop_map(|(os, memory, gpus, vulkan_skipped)| HardwareReport {
            schema_version: 1,
            cpu: CpuInfo {
                brand: "cpu".to_owned(),
                vendor: None,
                arch: os.machine_arch,
                physical_cores: None,
                logical_cores: 1,
                performance_cores: None,
                efficiency_cores: None,
                frequency_mhz: None,
                features: Vec::new(),
            },
            os,
            memory,
            gpus,
            sources: vec![SourceReport {
                source: SourceKind::Vulkan,
                outcome: if vulkan_skipped {
                    SourceOutcome::Skipped
                } else {
                    SourceOutcome::Ok
                },
                duration_ms: 0,
                devices: 0,
            }],
            warnings: Vec::new(),
            vulkan_library: None,
            redacted: false,
        })
}

// Small pools make collisions between records likely, which is what the
// merge has to survive.
fn luid() -> impl Strategy<Value = Option<Luid>> {
    proptest::option::of((0u32..4).prop_map(|low| Luid { low, high: 0 }))
}

fn pci() -> impl Strategy<Value = Option<PciAddress>> {
    proptest::option::of((0u8..4).prop_map(|bus| PciAddress {
        domain: 0,
        bus,
        device: 0,
        function: 0,
    }))
}

fn uuid() -> impl Strategy<Value = Option<String>> {
    proptest::option::of((0u8..4).prop_map(|n| format!("00000000-0000-0000-0000-00000000000{n}")))
}

fn vendor() -> impl Strategy<Value = u32> {
    prop_oneof![
        Just(0x10DE),
        Just(0x1002),
        Just(0x8086),
        Just(0x106B),
        Just(0x10005),
        Just(0x1414),
        any::<u32>()
    ]
}

fn device() -> impl Strategy<Value = u32> {
    prop_oneof![
        Just(0x2684),
        Just(0x744C),
        Just(0x1586),
        Just(0xE20B),
        Just(0x8C),
        0u32..0x10000
    ]
}

#[allow(
    clippy::too_many_lines,
    reason = "one strategy per field, read top to bottom"
)]
fn observations_strategy() -> impl Strategy<Value = Observations> {
    let sysfs = proptest::collection::vec(
        (
            pci(),
            vendor(),
            device(),
            proptest::option::of(any::<u64>()),
        )
            .prop_map(|(address, vendor_id, device_id, vram)| SysfsPciGpu {
                address,
                class: 0x03_0000,
                vendor_id,
                device_id,
                vram_total: vram,
                vram_used: vram.map(|v| v / 3),
                ..SysfsPciGpu::default()
            }),
        0..3,
    );
    let dxgi = proptest::collection::vec(
        (
            luid(),
            vendor(),
            device(),
            any::<u64>(),
            any::<bool>(),
            proptest::option::of(any::<[u16; 4]>()),
        )
            .prop_map(
                |(luid, vendor_id, device_id, ded, software, umd)| DxgiAdapter {
                    description: "dxgi".to_owned(),
                    vendor_id,
                    device_id,
                    dedicated_video_memory: ded,
                    luid,
                    software,
                    umd_version: umd,
                    ..DxgiAdapter::default()
                },
            ),
        0..3,
    );
    let nvml = proptest::option::of(proptest::collection::vec(
        (
            pci(),
            uuid(),
            device(),
            proptest::option::of((0u32..14, 0u32..10)),
        )
            .prop_map(|(bus_id, uuid, dev, cc)| NvmlDevice {
                name: "nvml".to_owned(),
                uuid,
                bus_id,
                pci_device_id: (dev << 16) | 0x10DE,
                cc_major: cc.map(|c| c.0),
                cc_minor: cc.map(|c| c.1),
                memory_total: Some(8 << 30),
                ..NvmlDevice::default()
            }),
        0..3,
    ));
    let smi = proptest::collection::vec(
        (pci(), uuid()).prop_map(|(bus_id, uuid)| SmiGpu {
            name: "smi".to_owned(),
            bus_id,
            uuid,
            ..SmiGpu::default()
        }),
        0..2,
    );
    let vulkan = proptest::collection::vec(
        (
            luid(),
            pci(),
            uuid(),
            vendor(),
            device(),
            0u32..40,
            0i32..5,
            any::<bool>(),
            any::<u32>(),
        )
            .prop_map(
                |(luid, pci_bus, device_uuid, vendor_id, device_id, drv, dtype, compute, raw)| {
                    VulkanDevice {
                        name: "vk (RADV X)".to_owned(),
                        vendor_id,
                        device_id,
                        luid,
                        pci_bus,
                        device_uuid,
                        driver_id: Some(VulkanDriverId(drv)),
                        driver_version_raw: raw,
                        device_type: VulkanDeviceType::from_raw(dtype),
                        has_compute_queue: compute,
                        ..VulkanDevice::default()
                    }
                },
            ),
        0..5,
    );
    let metal = proptest::collection::vec(
        (
            prop_oneof![
                Just("Apple M3 Ultra"),
                Just("vk (RADV X)"),
                Just("AMD Radeon Pro 5500M")
            ],
            any::<bool>(),
        )
            .prop_map(|(name, unified)| MetalDevice {
                name: name.to_owned(),
                unified_memory: unified,
                recommended_working_set: 1 << 33,
                ..MetalDevice::default()
            }),
        0..2,
    );
    (sysfs, dxgi, nvml, smi, vulkan, metal).prop_map(
        |(pci, dxgi, nvml, nvidia_smi, vulkan, metal)| {
            let mut vulkan = vulkan;
            for (i, v) in vulkan.iter_mut().enumerate() {
                v.index = u32::try_from(i).unwrap_or(u32::MAX);
            }
            Observations {
                sysfs: Some(SysfsSnapshot {
                    pci,
                    ..SysfsSnapshot::default()
                }),
                dxgi,
                nvml: nvml.map(|devices| NvmlSnapshot {
                    driver_version: Some("580.95.05".to_owned()),
                    cuda_driver_version: Some(13_000),
                    devices,
                }),
                nvidia_smi,
                vulkan,
                metal,
                ..Observations::default()
            }
        },
    )
}

fn host(os: OsInfo) -> HostInfo {
    HostInfo {
        cpu: CpuInfo {
            brand: "cpu".to_owned(),
            vendor: None,
            arch: os.machine_arch,
            physical_cores: None,
            logical_cores: 1,
            performance_cores: None,
            efficiency_cores: None,
            frequency_mhz: None,
            features: Vec::new(),
        },
        os,
        memory: MemoryInfo {
            total_bytes: 32 << 30,
            available_bytes: 16 << 30,
            swap_total_bytes: 0,
            cgroup_limit_bytes: None,
        },
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2_000))]

    /// Redaction removes every identifier and never changes the
    /// recommendation.
    #[test]
    fn redaction_keeps_the_recommendation(report in report_strategy()) {
        let redacted = report.redacted_with(&kinolift_hw::Redactor::new(
            Some(std::path::Path::new("/home/tester")),
            None,
        ));
        prop_assert!(redacted.redacted);
        for g in &redacted.gpus {
            prop_assert!(g.uuid.is_none() && g.bus_id.is_none() && g.luid.is_none());
            for v in g.vulkan.iter().chain(&g.vulkan_alternates) {
                prop_assert!(v.device_uuid.is_none() && v.pci_bus.is_none() && v.luid.is_none());
            }
        }
        prop_assert_eq!(recommend(&redacted), recommend(&report));
    }

    #[test]
    fn recommend_never_panics(report in report_strategy()) {
        let rec = recommend(&report);
        prop_assert_eq!(rec.devices.len(), report.gpus.len() + 1);
        prop_assert!(rec.primary < rec.devices.len());
        prop_assert!(rec.fast_default < rec.devices.len());
        let is_cpu = matches!(rec.devices.last().map(|d| &d.device), Some(DeviceTarget::Cpu { .. }));
        prop_assert!(is_cpu);
        if let Some(q) = rec.quality_default {
            let o = rec.devices[q].quality.offer();
            prop_assert!(o.is_some_and(|o| !o.opt_in));
        }
        for d in &rec.devices {
            if let FastBackend::NcnnVulkan { vulkan_index } = d.fast.backend {
                let DeviceTarget::Gpu { gpu_index, .. } = d.device else {
                    return Err(TestCaseError::fail("CPU entry with a Vulkan backend"));
                };
                prop_assert_eq!(report.gpus[gpu_index].vulkan.as_ref().map(|v| v.index), Some(vulkan_index));
            }
            if let QualityTier::Offered(o) = &d.quality {
                let cpu = matches!(d.device, DeviceTarget::Cpu { .. });
                prop_assert_eq!(o.opt_in, cpu);
            }
        }
        // The JSON form always round-trips.
        let json = serde_json::to_string(&rec).map_err(|e| TestCaseError::fail(e.to_string()))?;
        let back: kinolift_hw::Recommendation = serde_json::from_str(&json).map_err(|e| TestCaseError::fail(e.to_string()))?;
        prop_assert_eq!(back, rec);
    }

    #[test]
    fn assemble_never_panics_and_keeps_every_vulkan_device_once(
        obs in observations_strategy(),
        os in os_strategy(),
    ) {
        let report = assemble(host(os), &obs);
        let mut seen: Vec<u32> = report
            .gpus
            .iter()
            .flat_map(|g| g.vulkan.iter().chain(g.vulkan_alternates.iter()))
            .map(|v| v.index)
            .collect();
        seen.sort_unstable();
        let expected: Vec<u32> = (0..u32::try_from(obs.vulkan.len()).unwrap_or(0)).collect();
        prop_assert_eq!(seen, expected);
        for g in &report.gpus {
            prop_assert!(!g.sources.is_empty());
            prop_assert!(!g.name.is_empty());
        }
        let _ = recommend(&report);
    }

    /// sysfs, DXGI, Metal, NVML and `nvidia-smi` list each GPU at most once,
    /// so no merged GPU may hold two records of one of them, whatever keys
    /// the records share: each record lands in a GPU of its own.
    #[test]
    fn assemble_never_folds_two_listed_gpus_into_one(
        obs in observations_strategy(),
        os in os_strategy(),
    ) {
        let report = assemble(host(os), &obs);
        let holding = |k: SourceKind| report.gpus.iter().filter(|g| g.sources.contains(&k)).count();
        prop_assert_eq!(holding(SourceKind::Sysfs), obs.sysfs.as_ref().map_or(0, |s| s.pci.len()));
        prop_assert_eq!(holding(SourceKind::Dxgi), obs.dxgi.len());
        prop_assert_eq!(holding(SourceKind::Metal), obs.metal.len());
        prop_assert_eq!(holding(SourceKind::Nvml), obs.nvml.as_ref().map_or(0, |n| n.devices.len()));
        prop_assert_eq!(holding(SourceKind::NvidiaSmi), obs.nvidia_smi.len());
    }
}

#[test]
fn live_probe_is_total_and_bounded() {
    for quick in [true, false] {
        let opts = ProbeOptions {
            quick,
            ..ProbeOptions::default()
        };
        let started = Instant::now();
        let report = kinolift_hw::probe(&opts);
        // Every source has its own deadline; with slack for a loaded CI box.
        assert!(started.elapsed() < opts.source_timeout + Duration::from_secs(2));
        assert!(report.memory.total_bytes > 0);
        assert!(report.source(SourceKind::Host).is_some());
        let rec = recommend(&report);
        assert!(rec.primary < rec.devices.len());
        if quick {
            assert_eq!(
                report.source(SourceKind::Vulkan).map(|s| s.outcome),
                Some(SourceOutcome::Skipped)
            );
        }
        // A system too busy to answer in time is reported as that.
        #[cfg(target_os = "macos")]
        assert!(
            report.gpus.iter().any(|g| g.vendor == GpuVendor::Apple
                || g.vendor == GpuVendor::Amd
                || g.vendor == GpuVendor::Intel)
                || report
                    .source(SourceKind::Metal)
                    .is_some_and(|s| s.outcome == SourceOutcome::TimedOut)
        );
    }
}

#[test]
fn explicit_missing_vulkan_loader_is_a_warning() {
    let opts = ProbeOptions {
        vulkan_loader: Some("/nonexistent/libMoltenVK.dylib".into()),
        ..ProbeOptions::default()
    };
    let report = kinolift_hw::probe(&opts);
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.source == SourceKind::Vulkan
                && w.message.contains("/nonexistent/libMoltenVK.dylib")),
        "{:?}",
        report.warnings
    );
}

/// Apple silicon, as on the machine this crate was developed on, or a macOS
/// virtual machine running on it (GitHub's macOS runners), whose GPU Metal
/// calls "Apple Paravirtual device".
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn live_probe_finds_apple_gpu_and_ram() {
    // Patient: on a machine busy with other work the system can take longer
    // to list the GPUs than a user's probe waits for it.
    let report = kinolift_hw::probe(&ProbeOptions {
        source_timeout: Duration::from_secs(60),
        ..ProbeOptions::default()
    });
    let apple = report
        .gpus
        .iter()
        .find(|g| g.vendor == GpuVendor::Apple)
        .expect("an Apple GPU");
    assert_eq!(apple.kind, GpuKind::Unified);
    let details = apple.apple.as_ref().expect("apple details");
    if apple.name.contains("Paravirtual") {
        // A virtual machine's GPU names no chip, and none is made up.
        assert_eq!(details.chip, None, "{apple:?}");
        assert!(report.memory.total_bytes > 0);
        return;
    }
    assert!(
        details.chip.as_deref().is_some_and(|c| c.starts_with('M')),
        "{apple:?}"
    );
    assert!(details.gpu_cores.is_some_and(|c| c >= 7));
    assert!(details.metal.apple_family.is_some_and(|f| f >= 7));
    // hw.memsize is an exact power-of-two multiple of 1 GiB on Apple Silicon.
    assert_eq!(report.memory.total_bytes % (1 << 30), 0);
    if details.chip.as_deref() == Some("M3 Ultra") && report.memory.total_bytes == 256 << 30 {
        assert_eq!(details.gpu_cores, Some(80));
        let rec = recommend(&report);
        assert_eq!(
            rec.devices[0].row,
            kinolift_hw::MatrixRow::AppleSiliconMacos15
        );
    }
}
