//! Shared helpers for the integration tests: fixture loading and small
//! builders for synthetic observations.

#![allow(dead_code, reason = "each test binary uses a different subset")]

use kinolift_hw::observe::{
    DxgiAdapter, MetalDevice, NvmlDevice, NvmlSnapshot, SysfsPciGpu, SysfsSnapshot,
};
use kinolift_hw::sources::fsview::TreeFs;
use kinolift_hw::sources::sysfs::read_sysfs;
use kinolift_hw::{
    Arch, CpuInfo, DeviceRecommendation, HardwareReport, HostInfo, Luid, MemoryInfo, Observations,
    OsFamily, OsInfo, QualityOffer, QualityTier, Recommendation, UnavailableReason, Version,
    VulkanDevice, VulkanDeviceType, VulkanDriverId, VulkanHeap, assemble, recommend,
};
use serde::Deserialize;
use std::path::{Path, PathBuf};

pub const GIB: u64 = 1 << 30;
pub const MIB: u64 = 1 << 20;

#[derive(Deserialize)]
struct Fixture {
    host: HostInfo,
    observations: Observations,
}

pub fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// Parse a `.tree` fixture. On Unix it is written out as real directories
/// and read through `RealFs`, which is the code path the live probe uses; on
/// Windows, whose filesystems cannot hold `:` in names, it is read from
/// memory.
pub fn sysfs_from_tree(path: &Path) -> SysfsSnapshot {
    let text = std::fs::read_to_string(path).expect("read tree fixture");
    let tree = TreeFs::parse(&text).expect("parse tree fixture");
    #[cfg(unix)]
    let (snap, warnings) = {
        let dir = published_tree(path, &text, &tree);
        read_sysfs(&kinolift_hw::sources::fsview::RealFs::new(dir))
    };
    #[cfg(not(unix))]
    let (snap, warnings) = read_sysfs(&tree);
    assert!(warnings.is_empty(), "{}: {warnings:?}", path.display());
    snap
}

/// The directory holding the materialised `tree`, written on first use.
///
/// Every test (in every test process) that reads the same fixture text
/// shares one directory, and tests run in parallel, so a directory must
/// never change once anyone can read it. It is therefore materialised into
/// a private staging directory and published with a single `rename`, which
/// is atomic: readers see either no tree or the complete one, and a
/// published tree is only ever read. The loser of a publishing race keeps
/// its identical staging copy (nothing is deleted; it lives under
/// `CARGO_TARGET_TMPDIR`).
#[cfg(unix)]
fn published_tree(path: &Path, text: &str, tree: &TreeFs) -> PathBuf {
    use std::hash::{DefaultHasher, Hash, Hasher};
    use std::sync::atomic::{AtomicUsize, Ordering};
    static STAGING: AtomicUsize = AtomicUsize::new(0);

    let mut h = DefaultHasher::new();
    text.hash(&mut h);
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("tree");
    let name = format!("{stem}-{:016x}", h.finish());
    // Not the directory the earlier helper rewrote in place, so a tree it
    // left half-written is never mistaken for a published one.
    let root = Path::new(env!("CARGO_TARGET_TMPDIR")).join("kinolift-hw-published-trees");
    let published = root.join(&name);
    if published.is_dir() {
        return published;
    }
    let staging = root.join(format!(
        ".staging-{name}-{}-{}",
        std::process::id(),
        STAGING.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&staging).expect("create staging directory");
    tree.materialize(&staging)
        .expect("materialise tree fixture");
    match std::fs::rename(&staging, &published) {
        Ok(()) => published,
        // Another test published the same text first: its tree is identical.
        Err(_) if published.is_dir() => published,
        Err(e) => panic!("publish {}: {e}", published.display()),
    }
}

/// Host facts and observations of a recorded machine, with its sysfs tree
/// parsed when it has one.
pub fn load(name: &str) -> (HostInfo, Observations) {
    let dir = fixtures().join("machines");
    let json =
        std::fs::read_to_string(dir.join(format!("{name}.json"))).expect("read machine fixture");
    let f: Fixture = serde_json::from_str(&json).expect("parse machine fixture");
    let mut obs = f.observations;
    let tree = dir.join(format!("{name}.sysfs.tree"));
    if tree.exists() {
        obs.sysfs = Some(sysfs_from_tree(&tree));
    }
    (f.host, obs)
}

pub fn machine(name: &str) -> (HardwareReport, Recommendation) {
    let (host, obs) = load(name);
    let report = assemble(host, &obs);
    let rec = recommend(&report);
    (report, rec)
}

pub fn offer(d: &DeviceRecommendation) -> &QualityOffer {
    match &d.quality {
        QualityTier::Offered(o) => o,
        QualityTier::Unavailable { reason } => {
            panic!("quality tier not offered: {reason:?} ({d:#?})")
        }
    }
}

pub fn reason(d: &DeviceRecommendation) -> UnavailableReason {
    match &d.quality {
        QualityTier::Unavailable { reason } => *reason,
        QualityTier::Offered(o) => panic!("quality tier unexpectedly offered: {o:?}"),
    }
}

pub fn has_note(d: &DeviceRecommendation, code: kinolift_hw::NoteCode) -> bool {
    d.notes.iter().any(|n| n.code == code)
}

fn cpu(arch: Arch) -> CpuInfo {
    CpuInfo {
        brand: "Test CPU".to_owned(),
        vendor: None,
        arch,
        physical_cores: Some(8),
        logical_cores: 16,
        performance_cores: None,
        efficiency_cores: None,
        frequency_mhz: None,
        features: Vec::new(),
    }
}

fn memory(ram: u64) -> MemoryInfo {
    MemoryInfo {
        total_bytes: ram,
        available_bytes: ram / 2,
        swap_total_bytes: 0,
        cgroup_limit_bytes: None,
    }
}

pub fn linux_host(ram: u64) -> HostInfo {
    HostInfo {
        os: OsInfo {
            family: OsFamily::Linux,
            name: "Test Linux".to_owned(),
            version: Some(Version::new(24, 4, 0)),
            build: None,
            kernel: Some("6.14.0".to_owned()),
            process_arch: Arch::X86_64,
            machine_arch: Arch::X86_64,
            translated: false,
        },
        cpu: cpu(Arch::X86_64),
        memory: memory(ram),
    }
}

pub fn windows_host(build: u32, arch: Arch, ram: u64) -> HostInfo {
    HostInfo {
        os: OsInfo {
            family: OsFamily::Windows,
            name: "Test Windows".to_owned(),
            version: Some(Version::new(if build >= 22_000 { 11 } else { 10 }, 0, 0)),
            build: Some(build),
            kernel: Some(build.to_string()),
            process_arch: arch,
            machine_arch: arch,
            translated: false,
        },
        cpu: cpu(arch),
        memory: memory(ram),
    }
}

pub fn mac_host(version: Option<Version>, ram: u64, arch: Arch) -> HostInfo {
    HostInfo {
        os: OsInfo {
            family: OsFamily::Macos,
            name: "Test macOS".to_owned(),
            version,
            build: None,
            kernel: None,
            process_arch: arch,
            machine_arch: arch,
            translated: false,
        },
        cpu: cpu(arch),
        memory: memory(ram),
    }
}

pub fn sysfs_gpu(addr: &str, vendor: u32, device: u32, driver: &str) -> SysfsPciGpu {
    SysfsPciGpu {
        address: Some(addr.parse().expect("pci address")),
        class: 0x03_0000,
        vendor_id: vendor,
        device_id: device,
        driver: Some(driver.to_owned()),
        ..SysfsPciGpu::default()
    }
}

pub fn with_sysfs(gpus: Vec<SysfsPciGpu>) -> Observations {
    Observations {
        sysfs: Some(SysfsSnapshot {
            pci: gpus,
            ..SysfsSnapshot::default()
        }),
        ..Observations::default()
    }
}

/// The CUDA version a driver branch supports, as NVML encodes it
/// (`1000 * major + 10 * minor`), so synthetic snapshots stay consistent.
pub fn cuda_for_driver(driver: &str) -> Option<u32> {
    let branch = kinolift_hw::driver::nvidia_driver_major(driver)?;
    Some(match branch {
        580.. => 13_000,
        575..=579 => 12_090,
        570..=574 => 12_080,
        560..=569 => 12_060,
        550..=559 => 12_040,
        535..=549 => 12_020,
        525..=534 => 12_000,
        520..=524 => 11_080,
        470..=519 => 11_040,
        450..=469 => 11_000,
        418..=449 => 10_010,
        _ => 9_010,
    })
}

/// An NVIDIA GPU as NVML reports it.
pub fn nvml(
    bus: &str,
    device_id: u32,
    name: &str,
    cc: Option<(u32, u32)>,
    mem: u64,
    driver: Option<&str>,
) -> NvmlSnapshot {
    NvmlSnapshot {
        driver_version: driver.map(ToOwned::to_owned),
        cuda_driver_version: driver.and_then(cuda_for_driver),
        devices: vec![NvmlDevice {
            index: 0,
            name: name.to_owned(),
            uuid: None,
            bus_id: Some(bus.parse().expect("pci address")),
            pci_device_id: (device_id << 16) | 0x10DE,
            pci_subsystem_id: 0,
            cc_major: cc.map(|c| c.0),
            cc_minor: cc.map(|c| c.1),
            memory_total: Some(mem),
            memory_free: Some(mem),
            memory_used: Some(0),
        }],
    }
}

/// A Linux machine with one NVIDIA GPU seen by sysfs, NVML and Vulkan.
pub fn nvidia_linux(
    device_id: u32,
    name: &str,
    cc: Option<(u32, u32)>,
    mem: u64,
    driver: Option<&str>,
) -> HardwareReport {
    let mut obs = with_sysfs(vec![sysfs_gpu("0000:01:00.0", 0x10DE, device_id, "nvidia")]);
    obs.nvml = Some(nvml("0000:01:00.0", device_id, name, cc, mem, driver));
    obs.vulkan = vec![vulkan(
        0,
        name,
        0x10DE,
        device_id,
        VulkanDeviceType::DiscreteGpu,
        Some("0000:01:00.0"),
        VulkanDriverId::NVIDIA_PROPRIETARY,
        mem,
    )];
    assemble(linux_host(64 * GIB), &obs)
}

#[allow(clippy::too_many_arguments, reason = "test builder")]
pub fn vulkan(
    index: u32,
    name: &str,
    vendor: u32,
    device: u32,
    device_type: VulkanDeviceType,
    pci: Option<&str>,
    driver: VulkanDriverId,
    local: u64,
) -> VulkanDevice {
    VulkanDevice {
        index,
        name: name.to_owned(),
        api_version: "1.4.312".to_owned(),
        vendor_id: vendor,
        device_id: device,
        device_type,
        driver_id: Some(driver),
        pci_bus: pci.map(|p| p.parse().expect("pci address")),
        has_compute_queue: true,
        device_local_bytes: local,
        heaps: vec![VulkanHeap {
            size_bytes: local,
            device_local: true,
            budget_bytes: None,
            usage_bytes: None,
        }],
        ..VulkanDevice::default()
    }
}

pub fn dxgi(
    order: u32,
    description: &str,
    vendor: u32,
    device: u32,
    dedicated: u64,
    shared: u64,
    luid: u32,
) -> DxgiAdapter {
    DxgiAdapter {
        order,
        description: description.to_owned(),
        vendor_id: vendor,
        device_id: device,
        dedicated_video_memory: dedicated,
        shared_system_memory: shared,
        luid: Some(Luid { low: luid, high: 0 }),
        ..DxgiAdapter::default()
    }
}

pub fn apple_silicon(name: &str, family: u32) -> MetalDevice {
    MetalDevice {
        name: name.to_owned(),
        registry_id: 0x1_0000_0001,
        unified_memory: true,
        recommended_working_set: 10 * GIB,
        apple_family: Some(family),
        mac2: true,
        metal3: true,
        ..MetalDevice::default()
    }
}
