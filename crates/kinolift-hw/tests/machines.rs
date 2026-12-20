//! Recorded machines, end to end: sysfs tree → parser, observations →
//! merge → report → recommendation.

mod common;

use common::{GIB, MIB, has_note, load, machine, offer, reason};
use kinolift_hw::sources::nvidia_smi;
use kinolift_hw::{
    AmdFamily, ComputeCapability, FastBackend, GpuKind, GpuVendor, IntelFamily, KfdAccess,
    MatchConfidence, MatrixRow, ModelSize, NoteCode, NvidiaArch, Precision, Severity, SourceKind,
    Stack, SupportStatus, UnavailableReason, VulkanDriverId, Weights, assemble, recommend,
};

fn vk_index(d: &kinolift_hw::DeviceRecommendation) -> Option<u32> {
    match d.fast.backend {
        FastBackend::NcnnVulkan { vulkan_index } => Some(vulkan_index),
        FastBackend::NcnnCpu => None,
    }
}

#[test]
fn linux_rtx4090() {
    let (report, rec) = machine("linux_rtx4090");
    assert_eq!(report.gpus.len(), 2, "{:#?}", report.gpus);
    let g = &report.gpus[0];
    assert_eq!(g.name, "NVIDIA GeForce RTX 4090");
    assert_eq!((g.vendor, g.kind), (GpuVendor::Nvidia, GpuKind::Discrete));
    assert_eq!(
        g.bus_id.map(|b| b.to_string()).as_deref(),
        Some("0000:01:00.0")
    );
    assert_eq!(g.match_confidence, MatchConfidence::Exact);
    for s in [
        SourceKind::Sysfs,
        SourceKind::ProcNvidia,
        SourceKind::Nvml,
        SourceKind::Vulkan,
    ] {
        assert!(g.sources.contains(&s), "{s:?} missing from {:?}", g.sources);
    }
    let nv = g.nvidia.as_ref().expect("nvidia details");
    assert_eq!(nv.compute_capability, Some(ComputeCapability::new(8, 9)));
    assert_eq!(nv.architecture, Some(NvidiaArch::Ada));
    assert_eq!(g.driver.version.as_deref(), Some("580.95.05"));
    assert_eq!(g.driver.kernel_module.as_deref(), Some("nvidia"));
    assert_eq!(
        g.driver.cuda_driver_version.map(|c| (c.major, c.minor)),
        Some((13, 0))
    );
    assert_eq!(g.memory.dedicated_bytes, Some(24_564 * MIB));
    assert_eq!(g.boot_display, Some(true));
    assert_eq!(g.vulkan.as_ref().map(|v| v.index), Some(0));
    assert_eq!(
        g.vulkan.as_ref().map(|v| v.driver_version.as_str()),
        Some("580.95.05")
    );
    assert_eq!(
        g.uuid.as_deref(),
        Some("6f2a9c1e-4b7d-8e30-a1f2-3c4d5e6f7a8b")
    );
    // lavapipe is reported, last, as a software device.
    assert_eq!(report.gpus[1].kind, GpuKind::Software);

    let d = &rec.devices[0];
    assert_eq!(d.row, MatrixRow::NvidiaCc75To120);
    assert_eq!(vk_index(d), Some(0));
    assert_eq!(d.fast.status, SupportStatus::Supported);
    let o = offer(d);
    assert_eq!(
        (o.stack, o.precision, o.status),
        (Stack::Cu13, Precision::Bf16, SupportStatus::Supported)
    );
    assert_eq!((o.max_model, o.weights), (ModelSize::B7, Weights::Fp16));
    assert!(has_note(d, NoteCode::FlashvsrEligible));
    assert_eq!(rec.devices[1].row, MatrixRow::SoftwareRenderer);
    assert_eq!(rec.primary, 0);
    assert_eq!(rec.fast_default, 0);
    assert_eq!(rec.quality_default, Some(0));
    assert!(matches!(
        rec.devices.last().map(|d| &d.device),
        Some(kinolift_hw::DeviceTarget::Cpu { .. })
    ));
}

#[test]
fn rtx4090_with_nvidia_smi_instead_of_nvml() {
    let (host, mut obs) = load("linux_rtx4090");
    obs.nvml = None;
    let text =
        std::fs::read_to_string(common::fixtures().join("nvidia_smi/rtx4090.csv")).expect("csv");
    let (rows, bad) = nvidia_smi::parse(&text, true);
    assert!(bad.is_empty());
    obs.nvidia_smi = rows;
    let report = assemble(host, &obs);
    assert_eq!(report.gpus.len(), 2);
    let g = &report.gpus[0];
    assert!(g.sources.contains(&SourceKind::NvidiaSmi));
    assert_eq!(
        g.nvidia.as_ref().and_then(|n| n.compute_capability),
        Some(ComputeCapability::new(8, 9))
    );
    assert_eq!(g.driver.version.as_deref(), Some("580.95.05"));
    assert_eq!(g.memory.dedicated_bytes, Some(24_564 * MIB));
    let rec = recommend(&report);
    assert_eq!(offer(&rec.devices[0]).stack, Stack::Cu13);
}

#[test]
fn nvidia_smi_legacy_query_without_compute_cap() {
    let text = std::fs::read_to_string(common::fixtures().join("nvidia_smi/dual_legacy.csv"))
        .expect("csv");
    let (rows, bad) = nvidia_smi::parse(&text, false);
    assert!(bad.is_empty(), "{bad:?}");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].name, "NVIDIA GeForce GTX 780 Ti");
    assert_eq!(rows[1].memory_total, Some(11_264 * MIB));
    assert!(rows.iter().all(|r| r.compute_cap.is_none()));
    // Without a compute capability no stack is guessed.
    let mut obs = kinolift_hw::Observations {
        nvidia_smi: rows,
        ..Default::default()
    };
    obs.sysfs = None;
    let report = assemble(common::linux_host(32 * GIB), &obs);
    let rec = recommend(&report);
    assert_eq!(report.gpus.len(), 2);
    for d in &rec.devices[..2] {
        assert_eq!(reason(d), UnavailableReason::ComputeCapabilityUnknown);
    }
}

#[test]
fn linux_rx7900xtx_with_igpu_and_two_vulkan_drivers() {
    let (report, rec) = machine("linux_rx7900xtx");
    assert_eq!(report.gpus.len(), 2, "{:#?}", report.gpus);
    let d = &report.gpus[0];
    assert_eq!(d.kind, GpuKind::Discrete);
    let amd = d.amd.as_ref().expect("amd details");
    assert_eq!(amd.gfx_target.as_deref(), Some("gfx1100"));
    assert_eq!(amd.family, AmdFamily::Rdna3);
    assert_eq!(amd.kfd_node, Some(1));
    assert_eq!(amd.kfd_access, KfdAccess::Granted);
    assert!(d.sources.contains(&SourceKind::Kfd));
    assert_eq!(d.name, "AMD Radeon RX 7900 XTX");
    assert_eq!(d.memory.dedicated_bytes, Some(25_753_026_560));
    assert_eq!(d.memory.free_bytes, Some(25_753_026_560 - 1_310_720_000));
    // RADV is preferred over AMDVLK; AMDVLK is kept as an alternate.
    let v = d.vulkan.as_ref().expect("vulkan");
    assert_eq!((v.index, v.driver_id), (0, Some(VulkanDriverId::MESA_RADV)));
    assert_eq!(d.vulkan_alternates.len(), 1);
    assert_eq!(d.vulkan_alternates[0].index, 2);
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.code == kinolift_hw::WarningCode::DuplicateVulkanDriver)
    );

    let i = &report.gpus[1];
    assert_eq!(i.kind, GpuKind::Integrated);
    let iamd = i.amd.as_ref().expect("amd details");
    assert_eq!(iamd.gfx_target.as_deref(), Some("gfx1036"));
    assert_eq!(
        (iamd.family, iamd.apu, iamd.kfd_node),
        (AmdFamily::Rdna2, true, Some(2))
    );
    assert_eq!(i.vulkan.as_ref().map(|v| v.index), Some(1));

    let rd = &rec.devices[0];
    assert_eq!(rd.row, MatrixRow::AmdRdna3To4Linux);
    let o = offer(rd);
    assert_eq!(
        (o.stack, o.precision, o.status),
        (Stack::RocmLinux, Precision::Bf16, SupportStatus::Supported)
    );
    assert_eq!((o.max_model, o.weights), (ModelSize::B7, Weights::Fp16));
    let ri = &rec.devices[1];
    assert_eq!(ri.row, MatrixRow::AmdRdna1To2Linux);
    let oi = offer(ri);
    assert_eq!(
        (oi.precision, oi.status, oi.weights),
        (
            Precision::Fp16,
            SupportStatus::Experimental,
            Weights::Quantised
        )
    );
    assert!(has_note(ri, NoteCode::SharedMemory));
    assert_eq!(rec.primary, 0);
}

/// The recorded RX 7900 XTX machine with `/dev/kfd` closed to this user,
/// or absent: from the sysfs tree through the merge to the recommendation.
#[test]
fn linux_rx7900xtx_without_kfd_access() {
    let tree = common::fixtures().join("machines/linux_rx7900xtx.sysfs.tree");
    let text = std::fs::read_to_string(&tree).expect("read tree");
    assert!(text.contains("@access dev/kfd rw\n"));
    let denied = text.replace("@access dev/kfd rw\n", "@access dev/kfd denied\n");
    let missing = text
        .replace("@file dev/kfd\n", "")
        .replace("@access dev/kfd rw\n", "");
    for (variant, access, reason_wanted, note_wanted) in [
        (
            denied,
            KfdAccess::Denied,
            UnavailableReason::GpuAccessDenied,
            NoteCode::RocmAccessDenied,
        ),
        (
            missing,
            KfdAccess::Missing,
            UnavailableReason::ComputeDriverMissing,
            NoteCode::RocmDeviceMissing,
        ),
    ] {
        let (host, mut obs) = common::load("linux_rx7900xtx");
        let parsed = kinolift_hw::sources::fsview::TreeFs::parse(&variant).expect("parse tree");
        let (snap, warnings) = kinolift_hw::sources::sysfs::read_sysfs(&parsed);
        assert!(warnings.is_empty(), "{warnings:?}");
        obs.sysfs = Some(snap);
        let report = assemble(host, &obs);
        let rec = recommend(&report);
        for (gpu, device) in report.gpus.iter().zip(&rec.devices) {
            assert_eq!(gpu.amd.as_ref().map(|a| a.kfd_access), Some(access));
            assert_eq!(reason(device), reason_wanted, "{access:?}");
            let note = device
                .notes
                .iter()
                .find(|n| n.code == note_wanted)
                .expect("note");
            assert_eq!(note.severity, Severity::ActionRequired);
            // The fast tier is untouched: ncnn runs through Vulkan.
            assert!(vk_index(device).is_some());
        }
        assert_eq!(rec.quality_default, None, "{access:?}");
    }
}

#[test]
fn linux_strix_halo() {
    let (report, rec) = machine("linux_strix_halo");
    assert_eq!(report.gpus.len(), 1);
    let g = &report.gpus[0];
    assert_eq!(g.kind, GpuKind::Integrated);
    let amd = g.amd.as_ref().expect("amd");
    assert_eq!(
        (amd.gfx_target.as_deref(), amd.family, amd.apu),
        (Some("gfx1151"), AmdFamily::Rdna3_5, true)
    );
    assert_eq!(g.name, "Radeon 8060S Graphics");
    let d = &rec.devices[0];
    assert_eq!(d.row, MatrixRow::AmdRdna3To4Linux);
    let o = offer(d);
    assert_eq!(
        (o.stack, o.status),
        (Stack::RocmLinux, SupportStatus::Supported)
    );
    // 64 GB carve-out: the GPU addresses more than the OS sees as RAM.
    assert_eq!((o.max_model, o.weights), (ModelSize::B7, Weights::Fp16));
    assert_eq!(o.sizing_memory_bytes, Some(64 * GIB));
    assert_eq!(vk_index(d), Some(0));
}

#[test]
fn linux_arc_b580_with_arrow_lake_igpu() {
    let (report, rec) = machine("linux_arc_b580");
    assert_eq!(report.gpus.len(), 2);
    let b = &report.gpus[0];
    assert_eq!(b.kind, GpuKind::Discrete);
    let intel = b.intel.as_ref().expect("intel");
    assert_eq!(
        (intel.family, intel.xmx, intel.xpu_listed),
        (IntelFamily::ArcBattlemage, Some(true), true)
    );
    assert_eq!(b.driver.kernel_module.as_deref(), Some("xe"));
    assert_eq!(b.memory.dedicated_bytes, Some(12_809_404_416));
    assert_eq!(b.name, "Intel(R) Arc(tm) B580 Graphics");
    let igpu = &report.gpus[1];
    assert_eq!(igpu.kind, GpuKind::Integrated);
    assert_eq!(
        igpu.intel.as_ref().map(|i| i.family),
        Some(IntelFamily::ArrowLake)
    );

    let d = &rec.devices[0];
    assert_eq!(d.row, MatrixRow::IntelArcBOrCoreUltra);
    assert_eq!(vk_index(d), Some(1), "the dGPU keeps its own Vulkan index");
    let o = offer(d);
    assert_eq!(
        (o.stack, o.precision, o.status),
        (Stack::Xpu, Precision::Bf16, SupportStatus::Supported)
    );
    assert_eq!((o.max_model, o.weights), (ModelSize::B3, Weights::Fp16));
    // Arrow Lake-S is Core Ultra but not in PyTorch's XPU list.
    let i = &rec.devices[1];
    assert_eq!(i.row, MatrixRow::IntelArcBOrCoreUltra);
    assert_eq!(i.status, SupportStatus::Experimental);
    assert!(has_note(i, NoteCode::XpuUnlistedVariant));
    assert_eq!(vk_index(i), Some(0));
    assert_eq!(rec.primary, 0);
}

#[test]
fn linux_optimus_driver_too_old() {
    let (report, rec) = machine("linux_optimus");
    assert_eq!(report.gpus.len(), 2, "hybrid laptops stay two entries");
    let nv = &report.gpus[0];
    assert_eq!((nv.vendor, nv.kind), (GpuVendor::Nvidia, GpuKind::Discrete));
    assert_eq!(nv.boot_display, None, "3D controllers have no boot_vga");
    assert_eq!(nv.vulkan.as_ref().map(|v| v.index), Some(1));
    let ig = &report.gpus[1];
    assert_eq!(
        (ig.vendor, ig.kind),
        (GpuVendor::Intel, GpuKind::Integrated)
    );
    assert_eq!(ig.boot_display, Some(true));
    assert_eq!(ig.vulkan.as_ref().map(|v| v.index), Some(0));
    assert_eq!(
        ig.intel.as_ref().map(|i| i.family),
        Some(IntelFamily::XeLegacy)
    );

    let d = &rec.devices[0];
    assert_eq!(d.row, MatrixRow::NvidiaCc75To120);
    assert_eq!(reason(d), UnavailableReason::DriverTooOld);
    let n = d
        .notes
        .iter()
        .find(|n| n.code == NoteCode::DriverTooOld)
        .expect("driver note");
    assert_eq!(n.severity, Severity::ActionRequired);
    assert_eq!(n.args.get("installed").map(String::as_str), Some("550.120"));
    assert_eq!(n.args.get("required").map(String::as_str), Some("580"));
    assert_eq!(vk_index(d), Some(1));
    assert_eq!(rec.devices[1].row, MatrixRow::IntelXeOrUhd);
    assert_eq!(vk_index(&rec.devices[1]), Some(0));
    assert_eq!(rec.quality_default, None);
    assert_eq!(rec.fast_default, 0, "the dGPU runs the fast tier");
}

#[test]
fn windows_optimus() {
    let (report, rec) = machine("windows_optimus");
    assert_eq!(report.gpus.len(), 3);
    let nv = &report.gpus[0];
    assert_eq!(nv.match_confidence, MatchConfidence::Exact);
    for s in [SourceKind::Dxgi, SourceKind::Nvml, SourceKind::Vulkan] {
        assert!(nv.sources.contains(&s));
    }
    assert_eq!(nv.luid.map(kinolift_hw::Luid::as_u64), Some(0x13b4f));
    assert_eq!(nv.driver.version.as_deref(), Some("581.57"));
    assert_eq!(nv.memory.budget_bytes, Some(5_878_000_000));
    assert_eq!(report.gpus[1].vendor, GpuVendor::Intel);
    assert_eq!(report.gpus[1].driver.version.as_deref(), Some("101.6130"));
    assert_eq!(report.gpus[1].vulkan.as_ref().map(|v| v.index), Some(1));
    assert_eq!(report.gpus[2].kind, GpuKind::Software);

    let d = &rec.devices[0];
    let o = offer(d);
    assert_eq!(
        (o.stack, o.precision, o.status),
        (Stack::Cu13, Precision::Bf16, SupportStatus::Supported)
    );
    assert_eq!(
        (o.max_model, o.weights),
        (ModelSize::B3, Weights::Quantised)
    );
    assert!(has_note(d, NoteCode::NvidiaSysmemFallback));
    assert!(has_note(d, NoteCode::QuantisedWeights));
    assert_eq!(vk_index(d), Some(0));
    assert_eq!(rec.devices[1].row, MatrixRow::IntelXeOrUhd);
    assert_eq!(rec.devices[2].row, MatrixRow::SoftwareRenderer);
    assert_eq!(rec.devices[2].fast.backend, FastBackend::NcnnCpu);
}

#[test]
fn windows_amd() {
    let (report, rec) = machine("windows_amd");
    assert_eq!(report.gpus.len(), 3);
    let g = &report.gpus[0];
    assert_eq!(
        g.amd.as_ref().map(|a| (a.family, a.gfx_target.as_deref())),
        Some((AmdFamily::Rdna4, Some("gfx1201")))
    );
    assert_eq!(g.driver.version.as_deref(), Some("32.0.21013.1000"));
    assert_eq!(
        g.bus_id.map(|b| b.to_string()).as_deref(),
        Some("0000:03:00.0")
    );
    let d = &rec.devices[0];
    assert_eq!(d.row, MatrixRow::AmdRdna3To4Windows11);
    let o = offer(d);
    assert_eq!(
        (o.stack, o.precision, o.status),
        (Stack::RocmWin, Precision::Bf16, SupportStatus::Beta)
    );
    assert_eq!((o.max_model, o.weights), (ModelSize::B3, Weights::Fp16));
    let i = &rec.devices[1];
    assert_eq!(i.row, MatrixRow::AmdRdna1To2OrApuWindows);
    assert_eq!(offer(i).status, SupportStatus::Experimental);
    assert_eq!(rec.primary, 0);
}

#[test]
fn windows_10_rdna3_is_experimental() {
    let (mut host, obs) = load("windows_amd");
    host.os.build = Some(19_045);
    let rec = recommend(&assemble(host, &obs));
    let d = &rec.devices[0];
    assert_eq!(d.row, MatrixRow::Unlisted);
    assert_eq!(offer(d).status, SupportStatus::Experimental);
    assert!(has_note(d, NoteCode::WindowsVersionUnverified));
}

#[test]
fn windows_arc_a770() {
    let (report, rec) = machine("windows_arc");
    assert_eq!(
        report.gpus[0].intel.as_ref().map(|i| i.family),
        Some(IntelFamily::ArcAlchemist)
    );
    assert_eq!(report.gpus[0].driver.version.as_deref(), Some("101.8136"));
    let d = &rec.devices[0];
    assert_eq!(d.row, MatrixRow::IntelArcA);
    let o = offer(d);
    assert_eq!(
        (o.stack, o.precision, o.status),
        (Stack::Xpu, Precision::Bf16, SupportStatus::Experimental)
    );
    assert_eq!((o.max_model, o.weights), (ModelSize::B3, Weights::Fp16));
    assert!(o.requires_self_test);
    assert_eq!(rec.devices[1].row, MatrixRow::IntelXeOrUhd);
}

#[test]
fn macos_m3_ultra_live_capture() {
    let (report, rec) = machine("macos_m3_ultra");
    assert_eq!(report.gpus.len(), 1);
    let g = &report.gpus[0];
    assert_eq!((g.vendor, g.kind), (GpuVendor::Apple, GpuKind::Unified));
    let a = g.apple.as_ref().expect("apple");
    assert_eq!(a.chip.as_deref(), Some("M3 Ultra"));
    assert_eq!(a.gpu_cores, Some(80));
    assert_eq!(a.generation, Some(3));
    assert_eq!(report.memory.total_bytes, 256 * GIB);
    let d = &rec.devices[0];
    assert_eq!(d.row, MatrixRow::AppleSiliconMacos15);
    let o = offer(d);
    assert_eq!(
        (o.stack, o.precision, o.status),
        (Stack::Mps, Precision::Fp16, SupportStatus::Supported)
    );
    assert_eq!((o.max_model, o.weights), (ModelSize::B7, Weights::Fp16));
    // No MoltenVK was installed when this was captured.
    assert_eq!(d.fast.backend, FastBackend::NcnnCpu);
    assert!(has_note(d, NoteCode::NoVulkan));
}

#[test]
fn macos_m3_ultra_with_moltenvk() {
    let (host, mut obs) = load("macos_m3_ultra");
    obs.vulkan = vec![common::vulkan(
        0,
        "Apple M3 Ultra",
        0x106B,
        0x1A05_020A,
        kinolift_hw::VulkanDeviceType::IntegratedGpu,
        None,
        VulkanDriverId::MOLTENVK,
        239_143_780_352,
    )];
    let report = assemble(host, &obs);
    assert_eq!(
        report.gpus.len(),
        1,
        "Metal and MoltenVK records merge by name"
    );
    assert_eq!(report.gpus[0].match_confidence, MatchConfidence::Exact);
    let rec = recommend(&report);
    assert_eq!(vk_index(&rec.devices[0]), Some(0));
    assert_eq!(rec.devices[0].fast.status, SupportStatus::Supported);
    assert_eq!(rec.fast_default, 0);
}

#[test]
fn macos_m1_8gb() {
    let (_, rec) = machine("macos_m1_8gb");
    let d = &rec.devices[0];
    assert_eq!(d.row, MatrixRow::AppleSilicon8gb);
    assert_eq!(d.status, SupportStatus::FastOnly);
    assert_eq!(reason(d), UnavailableReason::DeviceMemorySmall);
    assert!(has_note(d, NoteCode::EstimateOnly));
}

#[test]
fn macos_intel() {
    let (report, rec) = machine("macos_intel");
    assert_eq!(report.gpus.len(), 2);
    assert_eq!(
        (report.gpus[0].vendor, report.gpus[0].kind),
        (GpuVendor::Amd, GpuKind::Discrete)
    );
    assert_eq!(
        report.gpus[0].amd.as_ref().map(|a| a.family),
        Some(AmdFamily::Rdna1)
    );
    assert_eq!(
        (report.gpus[1].vendor, report.gpus[1].kind),
        (GpuVendor::Intel, GpuKind::Integrated)
    );
    for d in &rec.devices[..2] {
        assert_eq!(d.row, MatrixRow::IntelMac);
        assert_eq!(reason(d), UnavailableReason::IntelMac);
    }
    assert_eq!(rec.quality_default, None);
}

#[test]
fn every_fixture_round_trips_through_json() {
    let dir = common::fixtures().join("machines");
    let mut n = 0;
    for entry in std::fs::read_dir(&dir).expect("fixtures") {
        let path = entry.expect("entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("name")
            .to_owned();
        let (report, rec) = machine(&name);
        let json = serde_json::to_string(&report).expect("report json");
        let back: kinolift_hw::HardwareReport = serde_json::from_str(&json).expect("report parses");
        assert_eq!(back, report, "{name}");
        let json = serde_json::to_string(&rec).expect("rec json");
        let back: kinolift_hw::Recommendation = serde_json::from_str(&json).expect("rec parses");
        assert_eq!(back, rec, "{name}");
        n += 1;
    }
    assert!(n >= 11, "expected all machine fixtures, found {n}");
}

/// The materialised tree fixtures are shared by every test that reads the
/// same fixture, and the tests run in parallel. Reading one from many
/// threads at once must always give exactly what parsing the tree in memory
/// gives: a reader must never see a file that another test is rewriting.
#[test]
fn tree_fixtures_read_identically_under_concurrency() {
    use kinolift_hw::sources::fsview::TreeFs;
    use kinolift_hw::sources::sysfs::read_sysfs;
    for name in ["linux_rx7900xtx", "linux_optimus"] {
        let path = common::fixtures().join(format!("machines/{name}.sysfs.tree"));
        let text = std::fs::read_to_string(&path).expect("read tree fixture");
        let (expected, warnings) = read_sysfs(&TreeFs::parse(&text).expect("parse tree fixture"));
        assert!(warnings.is_empty(), "{warnings:?}");
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..20 {
                        assert_eq!(common::sysfs_from_tree(&path), expected, "{name}");
                    }
                });
            }
        });
    }
}

/// Every recorded tree, redacted for sharing: no GPU UUID is left, and the
/// parser reads the same machine apart from the UUIDs, which stay distinct.
#[test]
fn redacted_tree_fixtures_read_the_same_machine() {
    use kinolift_hw::sources::fsview::TreeFs;
    use kinolift_hw::sources::sysfs::read_sysfs;
    let dir = common::fixtures().join("machines");
    let mut trees = 0;
    for entry in std::fs::read_dir(&dir).expect("list machine fixtures") {
        let path = entry.expect("fixture entry").path();
        if !path.to_string_lossy().ends_with(".sysfs.tree") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("read tree fixture");
        let tree = TreeFs::parse(&text).expect("parse tree fixture");
        let redacted = tree.redacted();
        let shared = redacted.to_text().to_ascii_lowercase();
        let (mut original, _) = read_sysfs(&tree);
        let (mut copy, _) = read_sysfs(&redacted);
        let uuids = |s: &mut kinolift_hw::observe::SysfsSnapshot| -> Vec<Option<String>> {
            s.nvidia_gpus.iter_mut().map(|g| g.uuid.take()).collect()
        };
        let (before, after) = (uuids(&mut original), uuids(&mut copy));
        for u in before.iter().flatten() {
            assert!(
                !shared.contains(u.as_str()),
                "{}: {u} is left",
                path.display()
            );
        }
        assert_eq!(
            before.iter().map(Option::is_some).collect::<Vec<_>>(),
            after.iter().map(Option::is_some).collect::<Vec<_>>(),
            "{}",
            path.display()
        );
        let mut distinct: Vec<_> = after.iter().flatten().collect();
        distinct.sort();
        distinct.dedup();
        assert_eq!(distinct.len(), after.iter().flatten().count());
        assert_eq!(original, copy, "{}", path.display());
        trees += 1;
    }
    assert!(trees >= 5, "expected every tree fixture, found {trees}");
}
