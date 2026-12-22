//! One test per row of the support matrix (`docs/ARCHITECTURE.md` §7),
//! built from synthetic observations that run through the same merge as a
//! live probe.

mod common;

use common::{
    GIB, MIB, apple_silicon, dxgi, has_note, linux_host, mac_host, nvidia_linux, offer, reason,
    sysfs_gpu, vulkan, windows_host, with_sysfs,
};
use kinolift_hw::{
    Arch, DeviceRecommendation, DeviceTarget, FastBackend, GpuVendor, KfdAccess, MatrixRow,
    ModelSize, Note, NoteCode, Observations, Precision, ProbeWarning, Recommendation, Severity,
    SourceKind, Stack, SupportStatus, UnavailableReason, Version, VulkanDeviceType, VulkanDriverId,
    WarningCode, Weights, assemble, recommend,
};

fn note(d: &DeviceRecommendation, code: NoteCode) -> &Note {
    d.notes
        .iter()
        .find(|n| n.code == code)
        .unwrap_or_else(|| panic!("no {code:?} note in {:#?}", d.notes))
}

fn arg<'a>(n: &'a Note, key: &str) -> Option<&'a str> {
    n.args.get(key).map(String::as_str)
}

fn apple(version: Option<Version>, ram: u64) -> Recommendation {
    let obs = Observations {
        metal: vec![apple_silicon("Apple M2 Pro", 8)],
        ..Observations::default()
    };
    recommend(&assemble(mac_host(version, ram, Arch::Aarch64), &obs))
}

fn sizing(rec: &Recommendation) -> (ModelSize, Weights) {
    let o = offer(&rec.devices[0]);
    (o.max_model, o.weights)
}

// ---------------------------------------------------------------- Apple

#[test]
fn apple_silicon_macos15() {
    let rec = apple(Some(Version::new(15, 2, 0)), 32 * GIB);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::AppleSiliconMacos15, SupportStatus::Supported)
    );
    let o = offer(d);
    assert_eq!((o.stack, o.precision), (Stack::Mps, Precision::Fp16));
    assert!(!o.requires_self_test);
    // 16 GB quantised, 24 GB+ fp16, 64 GB+ 7B.
    assert_eq!(
        sizing(&apple(Some(Version::new(15, 0, 0)), 16 * GIB)),
        (ModelSize::B3, Weights::Quantised)
    );
    assert_eq!(
        sizing(&apple(Some(Version::new(15, 0, 0)), 18 * GIB)),
        (ModelSize::B3, Weights::Quantised)
    );
    assert_eq!(
        sizing(&apple(Some(Version::new(15, 0, 0)), 24 * GIB)),
        (ModelSize::B3, Weights::Fp16)
    );
    assert_eq!(
        sizing(&apple(Some(Version::new(15, 0, 0)), 48 * GIB)),
        (ModelSize::B3, Weights::Fp16)
    );
    assert_eq!(
        sizing(&apple(Some(Version::new(15, 0, 0)), 64 * GIB)),
        (ModelSize::B7, Weights::Fp16)
    );
    assert_eq!(
        sizing(&apple(Some(Version::new(26, 4, 1)), 512 * GIB)),
        (ModelSize::B7, Weights::Fp16)
    );
    assert!(has_note(
        &apple(Some(Version::new(15, 0, 0)), 16 * GIB).devices[0],
        NoteCode::QuantisedWeights
    ));
}

#[test]
fn apple_silicon_macos14() {
    let rec = apple(Some(Version::new(14, 7, 0)), 32 * GIB);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::AppleSiliconMacos14, SupportStatus::Experimental)
    );
    let o = offer(d);
    assert_eq!(
        (o.stack, o.status),
        (Stack::MpsLegacy, SupportStatus::Experimental)
    );
    assert!(o.requires_self_test);
    assert!(has_note(d, NoteCode::LegacyStack));
}

#[test]
fn apple_silicon_8gb() {
    for version in [Version::new(15, 0, 0), Version::new(14, 0, 0)] {
        let rec = apple(Some(version), 8 * GIB);
        let d = &rec.devices[0];
        assert_eq!(
            (d.row, d.status),
            (MatrixRow::AppleSilicon8gb, SupportStatus::FastOnly)
        );
        assert_eq!(reason(d), UnavailableReason::DeviceMemorySmall);
        assert!(has_note(d, NoteCode::EstimateOnly));
        assert_eq!(rec.quality_default, None);
    }
}

#[test]
fn apple_silicon_edge_cases() {
    let d = &apple(Some(Version::new(13, 6, 0)), 32 * GIB).devices[0];
    assert_eq!(reason(d), UnavailableReason::MacosTooOld);
    assert_eq!(d.status, SupportStatus::FastOnly);
    let d = &apple(None, 32 * GIB).devices[0];
    assert_eq!(offer(d).status, SupportStatus::Experimental);
    assert!(has_note(d, NoteCode::OsVersionUnknown));
}

/// The Intel build under Rosetta 2 has no torch (current torch has no macOS
/// Intel builds): the quality tier is not offered and the user is told to
/// start the Apple Silicon build. The hardware row and the fast tier stay.
#[test]
fn apple_silicon_under_rosetta() {
    let rosetta = |ram: u64| {
        let mut host = mac_host(Some(Version::new(15, 0, 0)), ram, Arch::Aarch64);
        host.os.translated = true;
        host.os.process_arch = Arch::X86_64;
        let obs = Observations {
            metal: vec![apple_silicon("Apple M1 Max", 7)],
            vulkan: vec![vulkan(
                0,
                "Apple M1 Max",
                0x106B,
                0x1A02_0209,
                VulkanDeviceType::IntegratedGpu,
                None,
                VulkanDriverId::MOLTENVK,
                0,
            )],
            ..Observations::default()
        };
        recommend(&assemble(host, &obs))
    };
    let rec = rosetta(32 * GIB);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::AppleSiliconMacos15, SupportStatus::Supported)
    );
    assert_eq!(reason(d), UnavailableReason::RosettaTranslated);
    assert_eq!(
        note(d, NoteCode::RosettaTranslated).severity,
        Severity::ActionRequired
    );
    assert!(matches!(
        d.fast.backend,
        FastBackend::NcnnVulkan { vulkan_index: 0 }
    ));
    assert_eq!(rec.quality_default, None);
    assert_eq!(rec.primary, 0, "the GPU still runs the fast tier");
    // The CPU has no torch in an Intel process on macOS either.
    assert_eq!(
        reason(rec.devices.last().expect("cpu entry")),
        UnavailableReason::RosettaTranslated
    );
    // On an 8 GB Mac the tier is out of reach anyway: memory is the reason,
    // and Rosetta is only worth a warning.
    let rec = rosetta(8 * GIB);
    let d = &rec.devices[0];
    assert_eq!(reason(d), UnavailableReason::DeviceMemorySmall);
    assert_eq!(
        note(d, NoteCode::RosettaTranslated).severity,
        Severity::Warning
    );
}

#[test]
fn intel_mac() {
    let mut obs = Observations::default();
    let mut m = apple_silicon("Intel(R) Iris(TM) Plus Graphics", 0);
    m.apple_family = None;
    m.low_power = true;
    m.pci_vendor_id = Some(0x8086);
    m.pci_device_id = Some(0x8A52);
    obs.metal = vec![m];
    let rec = recommend(&assemble(
        mac_host(Some(Version::new(15, 0, 0)), 16 * GIB, Arch::X86_64),
        &obs,
    ));
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::IntelMac, SupportStatus::FastOnly)
    );
    assert_eq!(reason(d), UnavailableReason::IntelMac);
    // No torch for the CPU either: the matrix's "no modern torch".
    let cpu = rec.devices.last().expect("cpu entry");
    assert_eq!(reason(cpu), UnavailableReason::IntelMac);
    assert!(!has_note(cpu, NoteCode::CpuOptIn));
}

// ---------------------------------------------------------------- NVIDIA

#[test]
fn nvidia_cc_7_5_to_12_0() {
    // Ada: bf16.
    let rec = recommend(&nvidia_linux(
        0x2704,
        "NVIDIA GeForce RTX 4080",
        Some((8, 9)),
        16_376 * MIB,
        Some("580.95.05"),
    ));
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::NvidiaCc75To120, SupportStatus::Supported)
    );
    let o = offer(d);
    assert_eq!(
        (o.stack, o.precision, o.max_model, o.weights),
        (Stack::Cu13, Precision::Bf16, ModelSize::B3, Weights::Fp16)
    );
    // Blackwell consumer, CC 12.0, 32 GB: 7B.
    let rec = recommend(&nvidia_linux(
        0x2B85,
        "NVIDIA GeForce RTX 5090",
        Some((12, 0)),
        32_607 * MIB,
        Some("590.44.01"),
    ));
    let o = offer(&rec.devices[0]);
    assert_eq!(
        (o.stack, o.precision, o.status, o.max_model),
        (
            Stack::Cu13,
            Precision::Bf16,
            SupportStatus::Supported,
            ModelSize::B7
        )
    );
    // Turing with tensor cores: fp16.
    let rec = recommend(&nvidia_linux(
        0x1E87,
        "NVIDIA GeForce RTX 2080",
        Some((7, 5)),
        8 * GIB,
        Some("580.95.05"),
    ));
    let d = &rec.devices[0];
    assert_eq!(offer(d).precision, Precision::Fp16);
    assert!(has_note(d, NoteCode::TuringFp16));
    assert!(!has_note(d, NoteCode::FlashvsrEligible));
    // GTX 16xx (TU116): fp32.
    let rec = recommend(&nvidia_linux(
        0x21C4,
        "NVIDIA GeForce GTX 1660 SUPER",
        Some((7, 5)),
        6 * GIB,
        Some("580.95.05"),
    ));
    let d = &rec.devices[0];
    assert_eq!(offer(d).precision, Precision::Fp32);
    assert!(has_note(d, NoteCode::Gtx16Fp32));
    // Below 580: update the driver first; the row stays the same.
    let rec = recommend(&nvidia_linux(
        0x2684,
        "NVIDIA GeForce RTX 4090",
        Some((8, 9)),
        24 * GIB,
        Some("575.64.05"),
    ));
    let d = &rec.devices[0];
    assert_eq!(d.row, MatrixRow::NvidiaCc75To120);
    assert_eq!(reason(d), UnavailableReason::DriverTooOld);
    // Unknown driver version: offered with a warning.
    let rec = recommend(&nvidia_linux(
        0x2684,
        "NVIDIA GeForce RTX 4090",
        Some((8, 9)),
        24 * GIB,
        None,
    ));
    let d = &rec.devices[0];
    assert_eq!(offer(d).stack, Stack::Cu13);
    assert!(has_note(d, NoteCode::DriverVersionUnknown));
    // A 4 GB card reporting a little less is still a 4 GB card...
    let rec = recommend(&nvidia_linux(
        0x1F99,
        "NVIDIA GeForce GTX 1650",
        Some((7, 5)),
        4 * GIB - 200 * MIB,
        Some("580.95.05"),
    ));
    assert_eq!(offer(&rec.devices[0]).weights, Weights::Quantised);
    // ...but 2 GB is too little.
    let rec = recommend(&nvidia_linux(
        0x1F97,
        "NVIDIA GeForce MX450",
        Some((7, 5)),
        2 * GIB,
        Some("580.95.05"),
    ));
    assert_eq!(
        reason(&rec.devices[0]),
        UnavailableReason::DeviceMemorySmall
    );
    assert!(has_note(&rec.devices[0], NoteCode::EstimateOnly));
}

#[test]
fn nvidia_cc_5_0_to_7_0() {
    // Maxwell: fp32. The legacy stack needs R525 (CUDA 12) or newer.
    let rec = recommend(&nvidia_linux(
        0x13C2,
        "NVIDIA GeForce GTX 970",
        Some((5, 2)),
        4 * GIB,
        Some("535.274.02"),
    ));
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::NvidiaCc50To70, SupportStatus::Experimental)
    );
    let o = offer(d);
    assert_eq!(
        (o.stack, o.precision, o.weights),
        (Stack::Cu126Legacy, Precision::Fp32, Weights::Quantised)
    );
    assert!(o.requires_self_test);
    // Pascal and Volta: fp16.
    let rec = recommend(&nvidia_linux(
        0x1B80,
        "NVIDIA GeForce GTX 1080",
        Some((6, 1)),
        8 * GIB,
        Some("580.95.05"),
    ));
    assert_eq!(offer(&rec.devices[0]).precision, Precision::Fp16);
    let rec = recommend(&nvidia_linux(
        0x1DB4,
        "Tesla V100-PCIE-16GB",
        Some((7, 0)),
        16 * GIB,
        Some("580.95.05"),
    ));
    let o = offer(&rec.devices[0]);
    assert_eq!(
        (o.stack, o.precision, o.weights),
        (Stack::Cu126Legacy, Precision::Fp16, Weights::Fp16)
    );
}

/// torch cu126 needs a CUDA 12 driver: R525 or newer (CUDA minor-version
/// compatibility). Older drivers (the R470 and R390 legacy branches that
/// many Maxwell and Pascal machines still run) must be updated first.
#[test]
fn nvidia_cc_5_0_to_7_0_needs_r525() {
    for (driver, cc, name) in [
        ("470.256.02", (6, 1), "NVIDIA GeForce GTX 1080"),
        ("390.157", (5, 2), "NVIDIA GeForce GTX 970"),
        ("522.25", (6, 1), "NVIDIA GeForce GTX 1080"),
    ] {
        let rec = recommend(&nvidia_linux(0x1B80, name, Some(cc), 8 * GIB, Some(driver)));
        let d = &rec.devices[0];
        assert_eq!(
            (d.row, d.status),
            (MatrixRow::NvidiaCc50To70, SupportStatus::Experimental),
            "{driver}"
        );
        assert_eq!(reason(d), UnavailableReason::DriverTooOld, "{driver}");
        let n = note(d, NoteCode::DriverTooOld);
        assert_eq!(n.severity, Severity::ActionRequired);
        assert_eq!(
            (arg(n, "installed"), arg(n, "required")),
            (Some(driver), Some("525"))
        );
        assert!(has_note(d, NoteCode::LegacyStack));
        assert_eq!(rec.quality_default, None, "{driver}");
    }
    // The first CUDA 12 branch is enough.
    let rec = recommend(&nvidia_linux(
        0x1B80,
        "NVIDIA GeForce GTX 1080",
        Some((6, 1)),
        8 * GIB,
        Some("525.147.05"),
    ));
    assert_eq!(offer(&rec.devices[0]).stack, Stack::Cu126Legacy);
    // Unknown version: offered, with a warning that names the requirement.
    let rec = recommend(&nvidia_linux(
        0x1B80,
        "NVIDIA GeForce GTX 1080",
        Some((6, 1)),
        8 * GIB,
        None,
    ));
    let d = &rec.devices[0];
    assert_eq!(offer(d).stack, Stack::Cu126Legacy);
    let n = note(d, NoteCode::DriverVersionUnknown);
    assert!(n.message.contains("cu126-legacy") && n.message.contains("525"));
    // When only NVML's CUDA version is known, it decides.
    let mut report = nvidia_linux(
        0x1B80,
        "NVIDIA GeForce GTX 1080",
        Some((6, 1)),
        8 * GIB,
        None,
    );
    report.gpus[0].driver.cuda_driver_version = Some(kinolift_hw::CudaVersion {
        major: 11,
        minor: 4,
    });
    let d = &recommend(&report).devices[0];
    assert_eq!(reason(d), UnavailableReason::DriverTooOld);
    assert_eq!(
        arg(note(d, NoteCode::DriverTooOld), "installed"),
        Some("CUDA 11.4")
    );
}

#[test]
fn nvidia_newer_cc() {
    let rec = recommend(&nvidia_linux(
        0x3001,
        "NVIDIA Future GPU",
        Some((13, 0)),
        48 * GIB,
        Some("610.10"),
    ));
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::NvidiaNewerCc, SupportStatus::Experimental)
    );
    let o = offer(d);
    assert_eq!(
        (o.stack, o.precision, o.status),
        (Stack::Cu13, Precision::Bf16, SupportStatus::Experimental)
    );
    assert!(o.requires_self_test);
    assert!(has_note(d, NoteCode::SelfTestRequired));
}

#[test]
fn nvidia_kepler_or_older() {
    for cc in [(3, 5), (3, 0), (2, 1)] {
        let rec = recommend(&nvidia_linux(
            0x100A,
            "NVIDIA GeForce GTX 780 Ti",
            Some(cc),
            3 * GIB,
            Some("470.256.02"),
        ));
        let d = &rec.devices[0];
        assert_eq!(
            (d.row, d.status),
            (MatrixRow::NvidiaKeplerOrOlder, SupportStatus::FastOnly)
        );
        assert_eq!(reason(d), UnavailableReason::ArchitectureTooOld);
        assert!(matches!(
            d.fast.backend,
            FastBackend::NcnnVulkan { vulkan_index: 0 }
        ));
    }
}

#[test]
fn nvidia_without_compute_capability() {
    let rec = recommend(&nvidia_linux(
        0x2684,
        "NVIDIA GeForce RTX 4090",
        None,
        24 * GIB,
        Some("580.95.05"),
    ));
    let d = &rec.devices[0];
    assert_eq!(reason(d), UnavailableReason::ComputeCapabilityUnknown);
    assert_eq!(d.status, SupportStatus::FastOnly);
    assert_eq!(
        note(d, NoteCode::NvmlUnavailable).severity,
        Severity::Warning
    );
}

/// An RTX 4090 that sysfs sees bound to `driver`, with no NVML data, plus
/// the given probe warnings.
fn nvidia_without_nvml(driver: &str, warnings: Vec<ProbeWarning>) -> Recommendation {
    let mut obs = with_sysfs(vec![sysfs_gpu("0000:01:00.0", 0x10DE, 0x2684, driver)]);
    let vk_driver = if driver == "nouveau" {
        VulkanDriverId::MESA_NVK
    } else {
        VulkanDriverId::NVIDIA_PROPRIETARY
    };
    obs.vulkan = vec![vulkan(
        0,
        "NVIDIA GeForce RTX 4090",
        0x10DE,
        0x2684,
        VulkanDeviceType::DiscreteGpu,
        Some("0000:01:00.0"),
        vk_driver,
        24 * GIB,
    )];
    obs.warnings = warnings;
    recommend(&assemble(linux_host(64 * GIB), &obs))
}

/// Why the compute capability is unknown decides what the user must do.
#[test]
fn nvidia_without_compute_capability_says_why() {
    // NVML: kernel module and library differ after a driver update.
    let mismatch = ProbeWarning::new(
        SourceKind::Nvml,
        WarningCode::DriverVersionMismatch,
        "nvmlInit_v2: RM has detected an NVML/RM version mismatch",
    );
    let rec = nvidia_without_nvml("nvidia", vec![mismatch.clone()]);
    let d = &rec.devices[0];
    assert_eq!(reason(d), UnavailableReason::DriverRestartRequired);
    assert_eq!(
        note(d, NoteCode::DriverRestartRequired).severity,
        Severity::ActionRequired
    );
    // nvidia-smi reports the same mismatch when it is the fallback.
    let smi = ProbeWarning {
        source: SourceKind::NvidiaSmi,
        ..mismatch
    };
    let d = &nvidia_without_nvml("nvidia", vec![smi]).devices[0];
    assert_eq!(reason(d), UnavailableReason::DriverRestartRequired);

    // nouveau: CUDA needs NVIDIA's driver; NVK still runs the fast tier.
    let rec = nvidia_without_nvml("nouveau", Vec::new());
    let d = &rec.devices[0];
    assert_eq!(reason(d), UnavailableReason::ComputeDriverMissing);
    let n = note(d, NoteCode::ComputeDriverNotLoaded);
    assert_eq!(n.severity, Severity::ActionRequired);
    assert_eq!(
        (arg(n, "kernel_module"), arg(n, "required")),
        (Some("nouveau"), Some("nvidia"))
    );
    assert!(matches!(
        d.fast.backend,
        FastBackend::NcnnVulkan { vulkan_index: 0 }
    ));

    // Reserved for a virtual machine.
    let d = &nvidia_without_nvml("vfio-pci", Vec::new()).devices[0];
    assert_eq!(reason(d), UnavailableReason::ComputeDriverMissing);
    assert_eq!(
        arg(note(d, NoteCode::ComputeDriverNotLoaded), "kernel_module"),
        Some("vfio-pci")
    );

    // NVIDIA's module is loaded but NVML could not be read.
    let d = &nvidia_without_nvml("nvidia", Vec::new()).devices[0];
    assert_eq!(reason(d), UnavailableReason::ComputeCapabilityUnknown);
    assert!(has_note(d, NoteCode::NvmlUnavailable));
}

/// An NVIDIA GPU and an Intel iGPU that sysfs sees, neither with a Vulkan
/// device, plus the given probe warnings: (NVIDIA's, Intel's) recommendation.
fn nvidia_and_intel_without_vulkan(
    warnings: Vec<ProbeWarning>,
) -> (DeviceRecommendation, DeviceRecommendation) {
    let mut obs = with_sysfs(vec![
        sysfs_gpu("0000:00:02.0", 0x8086, 0xA780, "i915"),
        sysfs_gpu("0000:01:00.0", 0x10DE, 0x2684, "nvidia"),
    ]);
    obs.warnings = warnings;
    let report = assemble(linux_host(64 * GIB), &obs);
    let rec = recommend(&report);
    let of = |vendor: GpuVendor| {
        rec.devices
            .iter()
            .find(|d| {
                matches!(d.device, DeviceTarget::Gpu { gpu_index, .. }
                    if report.gpus[gpu_index].vendor == vendor)
            })
            .unwrap_or_else(|| panic!("no {vendor:?} GPU in {:#?}", rec.devices))
            .clone()
    };
    (of(GpuVendor::Nvidia), of(GpuVendor::Intel))
}

/// Until the restart that finishes an NVIDIA driver update, NVIDIA's Vulkan
/// driver fails along with CUDA: the notes say so for both tiers, and the
/// fast tier's note names the cause, on the NVIDIA GPU only.
#[test]
fn pending_nvidia_restart_explains_both_tiers() {
    let mismatch = ProbeWarning::new(
        SourceKind::Nvml,
        WarningCode::DriverVersionMismatch,
        "nvmlInit_v2: RM has detected an NVML/RM version mismatch",
    );
    let (nvidia, intel) = nvidia_and_intel_without_vulkan(vec![mismatch]);
    assert_eq!(reason(&nvidia), UnavailableReason::DriverRestartRequired);
    let restart = note(&nvidia, NoteCode::DriverRestartRequired);
    assert!(
        restart.message.contains("CUDA") && restart.message.contains("Vulkan"),
        "{}",
        restart.message
    );
    assert!(!restart.message.contains("quality tier"));
    assert_eq!(nvidia.fast.backend, FastBackend::NcnnCpu);
    let no_vulkan = note(&nvidia, NoteCode::NoVulkan);
    assert_eq!(no_vulkan.severity, Severity::ActionRequired);
    assert_eq!(arg(no_vulkan, "cause"), Some("driver_restart_required"));
    assert!(
        no_vulkan.message.contains("restart"),
        "{}",
        no_vulkan.message
    );
    // The Intel GPU's missing Vulkan has nothing to do with NVIDIA.
    let plain = note(&intel, NoteCode::NoVulkan);
    assert_eq!(plain.severity, Severity::Warning);
    assert_eq!(arg(plain, "cause"), None);

    // Without the mismatch, NVIDIA's note is the plain one too.
    let (nvidia, _) = nvidia_and_intel_without_vulkan(Vec::new());
    let plain = note(&nvidia, NoteCode::NoVulkan);
    assert_eq!(plain.severity, Severity::Warning);
    assert_eq!(arg(plain, "cause"), None);
}

/// ncnn does not start with more than 32 Vulkan devices, so no GPU runs the
/// fast tier, and every GPU's note says why.
#[test]
fn too_many_vulkan_devices_are_explained() {
    let too_many = ProbeWarning::new(
        SourceKind::Vulkan,
        WarningCode::TooManyVulkanDevices,
        "libvulkan.so.1 lists 40 Vulkan devices",
    );
    let (nvidia, intel) = nvidia_and_intel_without_vulkan(vec![too_many]);
    for d in [&nvidia, &intel] {
        assert_eq!(d.fast.backend, FastBackend::NcnnCpu);
        let n = note(d, NoteCode::NoVulkan);
        assert_eq!(n.severity, Severity::ActionRequired);
        assert_eq!(arg(n, "cause"), Some("too_many_vulkan_devices"));
        assert!(n.message.contains("more than 32"), "{}", n.message);
    }
}

// ---------------------------------------------------------------- AMD

/// An AMD GPU on a Linux machine where `ROCm` can run: amdgpu drives it and
/// this user may open `/dev/kfd`.
fn amd_linux(device: u32, name: &str, vram: u64) -> Recommendation {
    recommend(&amd_linux_report(device, name, vram, |_| {}))
}

fn amd_linux_report(
    device: u32,
    name: &str,
    vram: u64,
    adjust: impl FnOnce(&mut Observations),
) -> kinolift_hw::HardwareReport {
    let mut g = sysfs_gpu("0000:03:00.0", 0x1002, device, "amdgpu");
    g.vram_total = Some(vram);
    let mut obs = with_sysfs(vec![g]);
    if let Some(s) = obs.sysfs.as_mut() {
        s.kfd_present = true;
        s.kfd_accessible = Some(true);
    }
    obs.vulkan = vec![vulkan(
        0,
        name,
        0x1002,
        device,
        VulkanDeviceType::DiscreteGpu,
        Some("0000:03:00.0"),
        VulkanDriverId::MESA_RADV,
        vram,
    )];
    adjust(&mut obs);
    assemble(linux_host(64 * GIB), &obs)
}

fn amd_windows(device: u32, name: &str, dedicated: u64, build: u32) -> Recommendation {
    let obs = Observations {
        dxgi: vec![dxgi(0, name, 0x1002, device, dedicated, 16 * GIB, 0x1234)],
        ..Observations::default()
    };
    recommend(&assemble(windows_host(build, Arch::X86_64, 32 * GIB), &obs))
}

#[test]
fn amd_rdna3_to_4_linux() {
    let rec = amd_linux(0x7550, "AMD Radeon RX 9070 XT (RADV GFX1201)", 16 * GIB);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::AmdRdna3To4Linux, SupportStatus::Supported)
    );
    let o = offer(d);
    assert_eq!(
        (o.stack, o.precision, o.weights),
        (Stack::RocmLinux, Precision::Bf16, Weights::Fp16)
    );
    let rec = amd_linux(0x7480, "AMD Radeon RX 7600 (RADV NAVI33)", 8 * GIB);
    assert_eq!(offer(&rec.devices[0]).weights, Weights::Quantised);
}

#[test]
fn amd_rdna1_to_2_linux() {
    let rec = amd_linux(0x73BF, "AMD Radeon RX 6800 XT (RADV NAVI21)", 16 * GIB);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::AmdRdna1To2Linux, SupportStatus::Experimental)
    );
    let o = offer(d);
    assert_eq!((o.stack, o.precision), (Stack::RocmLinux, Precision::Fp16));
}

/// `ROCm` computes through `/dev/kfd`: without access to it the quality
/// tier cannot run, and the user is told how to get access.
#[test]
fn amd_linux_rocm_needs_kfd() {
    let name = "AMD Radeon RX 7900 XTX (RADV NAVI31)";
    let report = amd_linux_report(0x744C, name, 24 * GIB, |obs| {
        if let Some(s) = obs.sysfs.as_mut() {
            s.kfd_accessible = Some(false);
        }
    });
    assert_eq!(
        report.gpus[0].amd.as_ref().map(|a| a.kfd_access),
        Some(KfdAccess::Denied)
    );
    let rec = recommend(&report);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::AmdRdna3To4Linux, SupportStatus::Supported)
    );
    assert_eq!(reason(d), UnavailableReason::GpuAccessDenied);
    let n = note(d, NoteCode::RocmAccessDenied);
    assert_eq!(n.severity, Severity::ActionRequired);
    assert_eq!(
        (arg(n, "device"), arg(n, "groups")),
        (Some("/dev/kfd"), Some("render,video"))
    );
    assert!(matches!(
        d.fast.backend,
        FastBackend::NcnnVulkan { vulkan_index: 0 }
    ));
    assert_eq!(rec.quality_default, None);

    // No /dev/kfd at all (no compute support, or a container without it).
    let report = amd_linux_report(0x744C, name, 24 * GIB, |obs| {
        if let Some(s) = obs.sysfs.as_mut() {
            s.kfd_present = false;
            s.kfd_accessible = None;
        }
    });
    let d = &recommend(&report).devices[0];
    assert_eq!(reason(d), UnavailableReason::ComputeDriverMissing);
    assert_eq!(
        note(d, NoteCode::RocmDeviceMissing).severity,
        Severity::ActionRequired
    );

    // Bound to vfio-pci for a virtual machine.
    let report = amd_linux_report(0x744C, name, 24 * GIB, |obs| {
        if let Some(s) = obs.sysfs.as_mut() {
            s.pci[0].driver = Some("vfio-pci".to_owned());
        }
    });
    let d = &recommend(&report).devices[0];
    assert_eq!(reason(d), UnavailableReason::ComputeDriverMissing);
    let n = note(d, NoteCode::ComputeDriverNotLoaded);
    assert_eq!(
        (arg(n, "kernel_module"), arg(n, "required")),
        (Some("vfio-pci"), Some("amdgpu"))
    );

    // A GPU sysfs does not list (WSL reaches it through /dev/dxg): /dev/kfd
    // says nothing about it, so the tier is offered as before.
    let report = amd_linux_report(0x744C, name, 24 * GIB, |obs| {
        obs.sysfs = None;
    });
    assert_eq!(
        report.gpus[0].amd.as_ref().map(|a| a.kfd_access),
        Some(KfdAccess::Unknown)
    );
    assert_eq!(
        offer(&recommend(&report).devices[0]).stack,
        Stack::RocmLinux
    );
}

#[test]
fn amd_rdna3_to_4_windows11() {
    let rec = amd_windows(
        0x744C,
        "AMD Radeon RX 7900 XTX",
        24 * GIB - 300 * MIB,
        26_100,
    );
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::AmdRdna3To4Windows11, SupportStatus::Beta)
    );
    let o = offer(d);
    assert_eq!(
        (o.stack, o.precision, o.status, o.max_model),
        (
            Stack::RocmWin,
            Precision::Bf16,
            SupportStatus::Beta,
            ModelSize::B7
        )
    );
}

#[test]
fn amd_rdna1_to_2_or_apu_windows() {
    let rec = amd_windows(
        0x73DF,
        "AMD Radeon RX 6700 XT",
        12 * GIB - 100 * MIB,
        26_100,
    );
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (
            MatrixRow::AmdRdna1To2OrApuWindows,
            SupportStatus::Experimental
        )
    );
    assert_eq!(
        (offer(d).stack, offer(d).precision),
        (Stack::RocmWin, Precision::Fp16)
    );
    // An RDNA3.5 APU on Windows falls under the APU row.
    let rec = amd_windows(0x1586, "AMD Radeon(TM) 8060S Graphics", 64 * GIB, 26_100);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, offer(d).precision),
        (MatrixRow::AmdRdna1To2OrApuWindows, Precision::Bf16)
    );
}

#[test]
fn amd_gcn_polaris() {
    for (dev, name) in [
        (0x67DF, "AMD Radeon RX 580 (RADV POLARIS10)"),
        (0x687F, "AMD Radeon RX Vega (RADV VEGA10)"),
        (0x7300, "AMD Radeon R9 Fury (RADV FIJI)"),
    ] {
        let rec = amd_linux(dev, name, 8 * GIB);
        let d = &rec.devices[0];
        assert_eq!(
            (d.row, d.status),
            (MatrixRow::AmdGcnPolaris, SupportStatus::FastOnly),
            "{name}"
        );
        assert_eq!(reason(d), UnavailableReason::ArchitectureTooOld);
        assert!(matches!(d.fast.backend, FastBackend::NcnnVulkan { .. }));
    }
}

// ---------------------------------------------------------------- Intel

fn intel_windows(device: u32, name: &str, dedicated: u64) -> Recommendation {
    let obs = Observations {
        dxgi: vec![dxgi(0, name, 0x8086, device, dedicated, 16 * GIB, 0x2222)],
        ..Observations::default()
    };
    recommend(&assemble(
        windows_host(26_100, Arch::X86_64, 32 * GIB),
        &obs,
    ))
}

#[test]
fn intel_arc_b_or_core_ultra() {
    let rec = intel_windows(0xE20B, "Intel(R) Arc(TM) B580 Graphics", 12 * GIB);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::IntelArcBOrCoreUltra, SupportStatus::Supported)
    );
    assert_eq!(
        (offer(d).stack, offer(d).precision),
        (Stack::Xpu, Precision::Bf16)
    );
    // Lunar Lake (listed by PyTorch) on a 32 GB laptop: Supported, shared memory.
    let rec = intel_windows(0x64A0, "Intel(R) Arc(TM) 140V GPU (16GB)", 128 * MIB);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::IntelArcBOrCoreUltra, SupportStatus::Supported)
    );
    assert_eq!(offer(d).weights, Weights::Quantised);
    assert!(has_note(d, NoteCode::SharedMemory));
    // Meteor Lake-U is Core Ultra but not listed: Experimental.
    let rec = intel_windows(0x7D45, "Intel(R) Graphics", 128 * MIB);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::IntelArcBOrCoreUltra, SupportStatus::Experimental)
    );
    assert!(has_note(d, NoteCode::XpuUnlistedVariant));
}

#[test]
fn intel_arc_a() {
    let rec = intel_windows(0x56A0, "Intel(R) Arc(TM) A770 Graphics", 16 * GIB);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::IntelArcA, SupportStatus::Experimental)
    );
    assert_eq!(
        (offer(d).stack, offer(d).weights),
        (Stack::Xpu, Weights::Fp16)
    );
}

#[test]
fn intel_xe_or_uhd() {
    for (dev, name) in [
        (0x9A49, "Intel(R) Iris(R) Xe Graphics"),
        (0x3E92, "Intel(R) UHD Graphics 630"),
    ] {
        let rec = intel_windows(dev, name, 128 * MIB);
        let d = &rec.devices[0];
        assert_eq!(
            (d.row, d.status),
            (MatrixRow::IntelXeOrUhd, SupportStatus::FastOnly),
            "{name}"
        );
        assert_eq!(reason(d), UnavailableReason::ArchitectureTooOld);
    }
}

// ---------------------------------------------------------------- Others

#[test]
fn windows_on_arm() {
    let obs = Observations {
        dxgi: vec![dxgi(
            0,
            "Snapdragon(R) X Elite - X1E80100 - Qualcomm(R) Adreno(TM) GPU",
            0x4D4F_4351,
            0x3633_4330,
            512 * MIB,
            16 * GIB,
            0x3333,
        )],
        vulkan: vec![{
            let mut v = vulkan(
                0,
                "Qualcomm(R) Adreno(TM) X1-85 GPU",
                0x5143,
                0x3633_4330,
                VulkanDeviceType::IntegratedGpu,
                None,
                VulkanDriverId::QUALCOMM_PROPRIETARY,
                16 * GIB,
            );
            v.luid = Some(kinolift_hw::Luid {
                low: 0x3333,
                high: 0,
            });
            v
        }],
        ..Observations::default()
    };
    let report = assemble(windows_host(26_100, Arch::Aarch64, 32 * GIB), &obs);
    assert_eq!(report.gpus.len(), 1);
    let rec = recommend(&report);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::WindowsOnArm, SupportStatus::FastOnly)
    );
    assert_eq!(reason(d), UnavailableReason::WindowsOnArm);
    assert!(matches!(
        d.fast.backend,
        FastBackend::NcnnVulkan { vulkan_index: 0 }
    ));
}

#[test]
fn cpu_only_or_vm() {
    // No GPU at all.
    let rec = recommend(&assemble(linux_host(32 * GIB), &Observations::default()));
    assert_eq!(rec.devices.len(), 1);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::CpuOnlyOrVm, SupportStatus::LastResort)
    );
    assert_eq!(d.fast.backend, FastBackend::NcnnCpu);
    let o = offer(d);
    assert_eq!(
        (o.stack, o.precision, o.status, o.opt_in),
        (Stack::Cpu, Precision::Fp32, SupportStatus::LastResort, true)
    );
    assert!(has_note(d, NoteCode::CpuOptIn));
    assert_eq!(
        (rec.primary, rec.fast_default, rec.quality_default),
        (0, 0, None)
    );
    let rec = recommend(&assemble(linux_host(8 * GIB), &Observations::default()));
    assert_eq!(reason(&rec.devices[0]), UnavailableReason::RamTooSmall);
    // A VMware SVGA adapter.
    let obs = with_sysfs(vec![sysfs_gpu("0000:00:0f.0", 0x15AD, 0x0405, "vmwgfx")]);
    let rec = recommend(&assemble(linux_host(16 * GIB), &obs));
    let d = &rec.devices[0];
    assert_eq!(d.row, MatrixRow::CpuOnlyOrVm);
    assert_eq!(reason(d), UnavailableReason::VirtualGpu);
    assert_eq!(d.fast.backend, FastBackend::NcnnCpu);
}

#[test]
fn software_renderer() {
    let obs = Observations {
        vulkan: vec![vulkan(
            0,
            "llvmpipe (LLVM 19.1.1, 256 bits)",
            0x10005,
            0,
            VulkanDeviceType::Cpu,
            None,
            VulkanDriverId::MESA_LLVMPIPE,
            16 * GIB,
        )],
        ..Observations::default()
    };
    let rec = recommend(&assemble(linux_host(16 * GIB), &obs));
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::SoftwareRenderer, SupportStatus::FastOnly)
    );
    assert_eq!(reason(d), UnavailableReason::SoftwareRenderer);
    assert_eq!(d.fast.backend, FastBackend::NcnnCpu);
    assert_eq!(
        rec.fast_default,
        rec.devices.len() - 1,
        "the CPU entry runs the fast tier"
    );
}

#[test]
fn unlisted_hardware() {
    // CDNA3 on Linux: not in the matrix, Experimental at best.
    let rec = amd_linux(0x74A1, "AMD Instinct MI300X (RADV GFX942)", 192 * GIB);
    let d = &rec.devices[0];
    assert_eq!(
        (d.row, d.status),
        (MatrixRow::Unlisted, SupportStatus::Experimental)
    );
    assert!(has_note(d, NoteCode::ArchitectureUnlisted));
    // An AMD id not in the table.
    let rec = amd_linux(0x7FFF, "AMD Radeon Future (RADV)", 16 * GIB);
    assert_eq!(
        reason(&rec.devices[0]),
        UnavailableReason::UnknownArchitecture
    );
    // A vendor with no stack.
    let obs = with_sysfs(vec![sysfs_gpu("0000:01:00.0", 0x1A03, 0x2000, "ast")]);
    let rec = recommend(&assemble(linux_host(16 * GIB), &obs));
    assert_eq!(
        reason(&rec.devices[0]),
        UnavailableReason::UnsupportedVendor
    );
}

#[test]
fn quick_probe_without_vulkan_says_so() {
    let mut report = nvidia_linux(
        0x2684,
        "NVIDIA GeForce RTX 4090",
        Some((8, 9)),
        24 * GIB,
        Some("580.95.05"),
    );
    for g in &mut report.gpus {
        g.vulkan = None;
    }
    report.sources.push(kinolift_hw::SourceReport {
        source: kinolift_hw::SourceKind::Vulkan,
        outcome: kinolift_hw::SourceOutcome::Skipped,
        duration_ms: 0,
        devices: 0,
    });
    let rec = recommend(&report);
    let d = &rec.devices[0];
    assert_eq!(d.fast.backend, FastBackend::NcnnCpu);
    assert!(has_note(d, NoteCode::VulkanNotProbed));
    assert_eq!(
        offer(d).stack,
        Stack::Cu13,
        "the quality tier does not depend on Vulkan"
    );
}

#[test]
fn dozen_vulkan_is_experimental() {
    let mut obs = Observations {
        dxgi: vec![dxgi(
            0,
            "Intel(R) Arc(TM) B580 Graphics",
            0x8086,
            0xE20B,
            12 * GIB,
            16 * GIB,
            0x4444,
        )],
        ..Observations::default()
    };
    let mut v = vulkan(
        0,
        "Microsoft Direct3D12 (Intel(R) Arc(TM) B580 Graphics)",
        0x8086,
        0xE20B,
        VulkanDeviceType::DiscreteGpu,
        None,
        VulkanDriverId::MESA_DOZEN,
        12 * GIB,
    );
    v.luid = Some(kinolift_hw::Luid {
        low: 0x4444,
        high: 0,
    });
    obs.vulkan = vec![v];
    let rec = recommend(&assemble(
        windows_host(26_100, Arch::X86_64, 32 * GIB),
        &obs,
    ));
    let d = &rec.devices[0];
    assert_eq!(d.fast.status, SupportStatus::Experimental);
    assert!(has_note(d, NoteCode::VulkanLayeredDriver));
}

// ------------------------------------------------------- device choice

/// Core Ultra (Meteor Lake-H, XPU-listed) next to an 8 GB RTX laptop GPU:
/// both quality offers are Supported and quantised 3B, and the iGPU can
/// address more (shared) memory. The default must still be the discrete
/// GPU: it is an order of magnitude faster for diffusion.
#[test]
fn hybrid_laptop_defaults_to_the_discrete_gpu() {
    use kinolift_hw::observe::NvmlDevice;
    for ram in [32 * GIB, 64 * GIB] {
        let mut nv = dxgi(
            0,
            "NVIDIA GeForce RTX 4070 Laptop GPU",
            0x10DE,
            0x2860,
            8 * GIB,
            ram / 2,
            0x2_0001,
        );
        nv.umd_version = Some([32, 0, 15, 8157]);
        let igpu = dxgi(
            1,
            "Intel(R) Arc(TM) Graphics",
            0x8086,
            0x7D55,
            128 * MIB,
            ram / 2,
            0x2_0002,
        );
        let obs = Observations {
            dxgi: vec![nv, igpu],
            nvml: Some(kinolift_hw::observe::NvmlSnapshot {
                driver_version: Some("581.57".to_owned()),
                cuda_driver_version: Some(13_000),
                devices: vec![NvmlDevice {
                    name: "NVIDIA GeForce RTX 4070 Laptop GPU".to_owned(),
                    pci_device_id: (0x2860 << 16) | 0x10DE,
                    cc_major: Some(8),
                    cc_minor: Some(9),
                    memory_total: Some(8 * GIB),
                    ..NvmlDevice::default()
                }],
            }),
            ..Observations::default()
        };
        let report = assemble(windows_host(26_100, Arch::X86_64, ram), &obs);
        let rec = recommend(&report);
        assert_eq!(rec.devices.len(), 3, "dGPU, iGPU, CPU");
        let nv = &rec.devices[0];
        assert_eq!(nv.row, MatrixRow::NvidiaCc75To120);
        assert_eq!(offer(nv).stack, Stack::Cu13);
        let ig = &rec.devices[1];
        assert_eq!(ig.row, MatrixRow::IntelArcBOrCoreUltra);
        assert_eq!(offer(ig).status, SupportStatus::Supported);
        assert_eq!(rec.quality_default, Some(0), "{ram}: {rec:#?}");
        assert_eq!(rec.primary, 0);
    }
}
