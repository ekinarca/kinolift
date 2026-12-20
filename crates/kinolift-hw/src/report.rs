//! The hardware report: what the probe found, merged into one entry per
//! physical GPU.
//!
//! Every type here serialises to stable `snake_case` JSON. The desktop app and
//! the CLI `doctor` command render it, the recommendation reads it, and
//! recorded reports are test fixtures. Fields that may be unknown are
//! `Option`s and serialise as `null` (never omitted), so consumers see one
//! fixed shape. Add fields only at the end of a struct and bump
//! [`REPORT_SCHEMA_VERSION`] when a meaning changes.

use crate::pci::{Luid, PciAddress};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Version of the JSON shape of [`HardwareReport`].
pub const REPORT_SCHEMA_VERSION: u32 = 1;

/// Everything the probe learned about this machine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HardwareReport {
    /// [`REPORT_SCHEMA_VERSION`] at the time of writing.
    pub schema_version: u32,
    /// Operating system.
    pub os: OsInfo,
    /// Host CPU.
    pub cpu: CpuInfo,
    /// Host memory.
    pub memory: MemoryInfo,
    /// One entry per physical GPU (plus software renderers), merged across
    /// every API that saw it. Order: the probe's preference (discrete first,
    /// then integrated, then virtual and software).
    pub gpus: Vec<GpuInfo>,
    /// Each probe source and how it went.
    pub sources: Vec<SourceReport>,
    /// Everything that went wrong or looked odd, as structured warnings. The
    /// probe never fails: problems land here.
    pub warnings: Vec<ProbeWarning>,
    /// The Vulkan library the devices were enumerated through: the one ncnn
    /// (the fast tier) loads, found by the same search. `None` when none
    /// loaded or Vulkan was not probed.
    #[serde(default)]
    pub vulkan_library: Option<VulkanLibrary>,
    /// Hardware identifiers and the user's paths were removed
    /// ([`HardwareReport::redacted`]): a `null` identifier was not
    /// necessarily unknown.
    #[serde(default)]
    pub redacted: bool,
}

/// The Vulkan library that answered the probe.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanLibrary {
    /// The file that was loaded, as the dynamic linker reports it, or else
    /// the name it was opened by (`vulkan-1.dll`).
    pub path: String,
    /// A Vulkan loader, or a driver used directly.
    pub kind: VulkanLibraryKind,
    /// Which step of ncnn's search found it.
    pub found_by: VulkanSearchStep,
}

/// What kind of Vulkan library answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VulkanLibraryKind {
    /// The Khronos loader (`libvulkan.so.1`, `vulkan-1.dll`), which reaches
    /// every installed driver.
    Loader,
    /// A driver (ICD) used directly, through `vk_icdGetInstanceProcAddr`:
    /// only its own devices are listed.
    Icd,
    /// Not known to this version.
    #[serde(other)]
    Unknown,
}

/// The steps of ncnn's Vulkan library search (`simplevk.cpp`), in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VulkanSearchStep {
    /// The driver the caller named (the one the fast tier was given).
    Explicit,
    /// The driver named by the ICD manifest in `VK_ICD_FILENAMES` or
    /// `VK_DRIVER_FILES`.
    IcdManifest,
    /// `NCNN_VULKAN_DRIVER`.
    NcnnEnv,
    /// The system loader.
    System,
    /// A well-known driver library (NVIDIA, RADV, ANV, `MoltenVK`, ...).
    WellKnownDriver,
    /// ncnn's last resort (`momoten`).
    LastResort,
    /// Not known to this version.
    #[serde(other)]
    Unknown,
}

impl HardwareReport {
    /// The status of one probe source, if it is listed.
    pub fn source(&self, kind: SourceKind) -> Option<&SourceReport> {
        self.sources.iter().find(|s| s.source == kind)
    }
}

/// Operating system family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsFamily {
    /// macOS.
    Macos,
    /// Microsoft Windows.
    Windows,
    /// Linux (any distribution, including WSL).
    Linux,
    /// Anything else.
    #[serde(other)]
    Other,
}

impl OsFamily {
    /// The family this binary was compiled for.
    pub fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::Macos
        } else if cfg!(windows) {
            Self::Windows
        } else if cfg!(target_os = "linux") {
            Self::Linux
        } else {
            Self::Other
        }
    }
}

/// CPU instruction-set architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Arch {
    /// x86-64 / AMD64.
    X86_64,
    /// 64-bit Arm (Apple Silicon, Snapdragon, Graviton).
    Aarch64,
    /// 32-bit x86.
    X86,
    /// 32-bit Arm.
    Arm,
    /// 64-bit RISC-V.
    Riscv64,
    /// Anything else.
    #[serde(other)]
    Other,
}

impl Arch {
    /// The architecture this binary was compiled for.
    pub fn current() -> Self {
        Self::from_name(std::env::consts::ARCH)
    }

    /// Parse a Rust / uname style architecture name.
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "x86_64" | "amd64" | "x64" => Self::X86_64,
            "aarch64" | "arm64" | "arm64e" => Self::Aarch64,
            "x86" | "i386" | "i586" | "i686" => Self::X86,
            "arm" | "armv7" | "armv7l" => Self::Arm,
            "riscv64" | "riscv64gc" => Self::Riscv64,
            _ => Self::Other,
        }
    }
}

/// A dotted version number, compared numerically.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Version {
    /// Major component.
    pub major: u32,
    /// Minor component.
    pub minor: u32,
    /// Patch component.
    pub patch: u32,
}

impl Version {
    /// A version from its parts.
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// Parse the leading `a[.b[.c]]` of a string (`"15.2"`, `"580.95.05"`,
    /// `"6.8.0-45-generic"`). Returns `None` without a leading number.
    pub fn parse_lenient(s: &str) -> Option<Self> {
        let t = s.trim();
        let start = t.find(|c: char| c.is_ascii_digit())?;
        let t = &t[start..];
        let end = t
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap_or(t.len());
        let mut parts = t[..end].split('.').filter(|p| !p.is_empty());
        let major = parts.next()?.parse().ok()?;
        let minor = parts.next().and_then(|p| p.parse().ok()).unwrap_or(0);
        let patch = parts.next().and_then(|p| p.parse().ok()).unwrap_or(0);
        Some(Self::new(major, minor, patch))
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Operating system details.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OsInfo {
    /// OS family.
    pub family: OsFamily,
    /// Human-readable name (`"macOS 26.4.1"`, `"Windows 11 Pro"`,
    /// `"Ubuntu 24.04.1 LTS"`).
    pub name: String,
    /// Marketing / product version (`"26.4.1"`, `"11"`, `"24.04"`).
    pub version: Option<Version>,
    /// Windows build number (`22000` and up is Windows 11).
    pub build: Option<u32>,
    /// Kernel version string.
    pub kernel: Option<String>,
    /// Architecture of this process.
    pub process_arch: Arch,
    /// Architecture of the machine (differs from `process_arch` under
    /// Rosetta 2 or Windows x64 emulation on Arm).
    pub machine_arch: Arch,
    /// The process runs translated (Rosetta 2, Windows on Arm emulation).
    pub translated: bool,
}

impl OsInfo {
    /// Windows 11 or later (build 22000+).
    pub fn is_windows_11_or_later(&self) -> bool {
        self.family == OsFamily::Windows && self.build.is_some_and(|b| b >= 22_000)
    }
}

/// An optional CPU feature that changes what the CPU paths can do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CpuFeature {
    /// SSE4.2.
    Sse4_2,
    /// AVX.
    Avx,
    /// AVX2 (ncnn's fast x86 path).
    Avx2,
    /// FMA3.
    Fma,
    /// F16C half-precision conversions.
    F16c,
    /// AVX-512 Foundation.
    Avx512f,
    /// AVX-512 Byte and Word.
    Avx512bw,
    /// AVX-512 Vector Length.
    Avx512vl,
    /// AVX-512 VNNI.
    Avx512vnni,
    /// AVX-512 BF16.
    Avx512bf16,
    /// AVX-512 FP16.
    Avx512fp16,
    /// AVX-VNNI (VEX encoded).
    AvxVnni,
    /// Arm Advanced SIMD.
    Neon,
    /// Arm half-precision arithmetic.
    Fp16,
    /// Arm dot product.
    Dotprod,
    /// Arm int8 matrix multiply.
    I8mm,
    /// Arm `BFloat16`.
    Bf16,
    /// Arm SVE.
    Sve,
    /// Arm SVE2.
    Sve2,
}

/// Host CPU.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CpuInfo {
    /// Brand string (`"Apple M3 Ultra"`, `"AMD Ryzen 9 7950X 16-Core Processor"`).
    pub brand: String,
    /// Vendor id (`"GenuineIntel"`, `"AuthenticAMD"`, `"Apple"`).
    pub vendor: Option<String>,
    /// Architecture of the machine's CPU.
    pub arch: Arch,
    /// Physical cores.
    pub physical_cores: Option<u32>,
    /// Logical processors visible to this process.
    pub logical_cores: u32,
    /// Performance cores on hybrid designs (Apple `hw.perflevel0`).
    pub performance_cores: Option<u32>,
    /// Efficiency cores on hybrid designs (Apple `hw.perflevel1`).
    pub efficiency_cores: Option<u32>,
    /// Nominal frequency in MHz, when reported.
    pub frequency_mhz: Option<u64>,
    /// Detected optional features, sorted.
    pub features: Vec<CpuFeature>,
}

impl CpuInfo {
    /// Whether a feature was detected.
    pub fn has(&self, f: CpuFeature) -> bool {
        self.features.contains(&f)
    }
}

/// Host memory, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryInfo {
    /// Physical RAM.
    pub total_bytes: u64,
    /// RAM the OS reports as available to new allocations.
    pub available_bytes: u64,
    /// Swap / page file size.
    pub swap_total_bytes: u64,
    /// Memory limit of the cgroup this process runs in (Linux containers).
    pub cgroup_limit_bytes: Option<u64>,
}

/// GPU vendor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVendor {
    /// NVIDIA.
    Nvidia,
    /// AMD.
    Amd,
    /// Intel.
    Intel,
    /// Apple.
    Apple,
    /// Qualcomm (Adreno).
    Qualcomm,
    /// Arm (Mali).
    Arm,
    /// Microsoft software or synthetic adapters (WARP, Hyper-V).
    MicrosoftSoftware,
    /// Anything else; see [`GpuInfo::vendor_id`] for the raw id.
    #[serde(other)]
    Other,
}

impl GpuVendor {
    /// Classify a PCI or Vulkan vendor id.
    pub fn from_id(id: u32) -> Self {
        use crate::pci::vendor_id as v;
        match id {
            v::NVIDIA => Self::Nvidia,
            v::AMD => Self::Amd,
            v::INTEL => Self::Intel,
            v::APPLE => Self::Apple,
            v::QUALCOMM | v::QUALCOMM_ACPI => Self::Qualcomm,
            v::ARM => Self::Arm,
            v::MICROSOFT => Self::MicrosoftSoftware,
            _ => Self::Other,
        }
    }
}

/// What kind of GPU this is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuKind {
    /// Its own memory on a card or module.
    Discrete,
    /// Shares system memory with the CPU (iGPU, APU).
    Integrated,
    /// Apple Silicon: one memory pool, GPU-first design.
    Unified,
    /// A virtual or paravirtual adapter (VM, remote display).
    Virtual,
    /// A CPU rasteriser (WARP, llvmpipe, `SwiftShader`).
    Software,
    /// Could not tell.
    #[serde(other)]
    Unknown,
}

/// PCI identity of a GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PciIds {
    /// PCI vendor id.
    pub vendor_id: u32,
    /// PCI device id.
    pub device_id: u32,
    /// Subsystem (board) vendor id.
    pub subsystem_vendor_id: Option<u32>,
    /// Subsystem (board) device id.
    pub subsystem_device_id: Option<u32>,
    /// Revision id.
    pub revision: Option<u32>,
}

/// GPU memory as far as it is known, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GpuMemory {
    /// Dedicated VRAM (or the BIOS carve-out on APUs).
    pub dedicated_bytes: Option<u64>,
    /// System memory the GPU may use (DXGI shared memory, Linux GTT).
    pub shared_bytes: Option<u64>,
    /// One pool shared with the CPU (Apple Silicon).
    pub unified: bool,
    /// Metal `recommendedMaxWorkingSetSize` (Apple).
    pub recommended_working_set_bytes: Option<u64>,
    /// OS budget for this process on the local segment (DXGI
    /// `QueryVideoMemoryInfo`, `VK_EXT_memory_budget`).
    pub budget_bytes: Option<u64>,
    /// Device memory in use, system wide where the source reports it.
    pub used_bytes: Option<u64>,
    /// Device memory free right now.
    pub free_bytes: Option<u64>,
}

/// CUDA driver API version (`nvmlSystemGetCudaDriverVersion_v2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CudaVersion {
    /// Major version (13 for CUDA 13.0).
    pub major: u32,
    /// Minor version.
    pub minor: u32,
}

/// Driver details.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DriverInfo {
    /// Kernel module or driver name (`"nvidia"`, `"amdgpu"`, `"xe"`).
    pub kernel_module: Option<String>,
    /// Driver version in the vendor's own notation (`"580.95.05"` for NVIDIA,
    /// `"101.6130"` for Intel on Windows, the DXGI UMD version otherwise).
    pub version: Option<String>,
    /// Highest CUDA version the driver supports (NVIDIA only).
    pub cuda_driver_version: Option<CudaVersion>,
}

/// CUDA compute capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ComputeCapability {
    /// Major version (8 for Ampere).
    pub major: u32,
    /// Minor version.
    pub minor: u32,
}

impl ComputeCapability {
    /// A compute capability from its parts.
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }
}

impl fmt::Display for ComputeCapability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// NVIDIA GPU architecture, from the compute capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NvidiaArch {
    /// Fermi and older (CC < 3.0).
    PreKepler,
    /// Kepler (CC 3.x).
    Kepler,
    /// Maxwell (CC 5.x).
    Maxwell,
    /// Pascal (CC 6.x).
    Pascal,
    /// Volta (CC 7.0, 7.2).
    Volta,
    /// Turing (CC 7.5).
    Turing,
    /// Ampere (CC 8.0, 8.6, 8.7).
    Ampere,
    /// Ada Lovelace (CC 8.9).
    Ada,
    /// Hopper (CC 9.0).
    Hopper,
    /// Blackwell (CC 10.x, 11.x, 12.x).
    Blackwell,
    /// Newer than this table knows.
    #[serde(other)]
    Unknown,
}

/// NVIDIA-specific details.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NvidiaDetails {
    /// CUDA compute capability (NVML or `nvidia-smi`).
    pub compute_capability: Option<ComputeCapability>,
    /// Architecture derived from the compute capability.
    pub architecture: Option<NvidiaArch>,
    /// A Turing part without tensor cores (TU116/TU117: GTX 16xx, MX450/550,
    /// T400–T1200), on which fp16 is unreliable.
    pub turing_without_tensor_cores: bool,
}

/// AMD GPU family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AmdFamily {
    /// GCN 1–3 (gfx6, gfx7, gfx8 before Polaris).
    Gcn,
    /// Polaris (GCN 4, gfx803/gfx804 Radeon RX 400/500).
    Polaris,
    /// Vega (GCN 5, gfx9 consumer and APUs).
    Vega,
    /// CDNA Instinct accelerators (gfx908, gfx90a, gfx942, gfx950).
    Cdna,
    /// RDNA 1 (gfx101x).
    Rdna1,
    /// RDNA 2 (gfx103x).
    Rdna2,
    /// RDNA 3 (gfx110x).
    Rdna3,
    /// RDNA 3.5 APUs (gfx115x: Strix Point, Strix Halo, Krackan).
    #[serde(rename = "rdna3_5")]
    Rdna3_5,
    /// RDNA 4 (gfx120x).
    Rdna4,
    /// Not in the table.
    #[serde(other)]
    Unknown,
}

/// AMD-specific details.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmdDetails {
    /// LLVM target (`"gfx1100"`), from KFD on Linux or the device table.
    pub gfx_target: Option<String>,
    /// Family.
    pub family: AmdFamily,
    /// Chip codename from the device table (`"Navi 31"`).
    pub chip: Option<String>,
    /// An APU (integrated graphics).
    pub apu: bool,
    /// KFD topology node, when `ROCm`'s kernel driver exposes one.
    pub kfd_node: Option<u32>,
    /// Whether this user can reach the GPU through `/dev/kfd` (Linux).
    #[serde(default)]
    pub kfd_access: KfdAccess,
}

/// Whether this user can reach a GPU through `/dev/kfd`, the Linux kernel
/// interface `ROCm` computes through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KfdAccess {
    /// `/dev/kfd` exists and this user may open it.
    Granted,
    /// `/dev/kfd` exists but this user may not open it: the user is not in
    /// the `render` group (on some distributions `video`).
    Denied,
    /// `/dev/kfd` does not exist: amdgpu runs without compute support, or
    /// the device was not passed into this container.
    Missing,
    /// Not known: not Linux, the GPU is not a PCI device of this kernel (WSL
    /// reaches it through `/dev/dxg`), or `/dev` was not read.
    #[default]
    #[serde(other)]
    Unknown,
}

/// Intel GPU family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntelFamily {
    /// Arc A-series discrete (DG2 / Alchemist).
    ArcAlchemist,
    /// Arc B-series discrete (Battlemage).
    ArcBattlemage,
    /// Meteor Lake (Xe-LPG), Core Ultra series 1.
    XeLpgMeteorLake,
    /// Arrow Lake (Xe-LPG / Xe-LPG+), Core Ultra 200H/U/S.
    ArrowLake,
    /// Lunar Lake (Xe2), Core Ultra 200V.
    LunarLake,
    /// Panther Lake (Xe3), Core Ultra series 3.
    PantherLake,
    /// Wildcat Lake (Xe3).
    WildcatLake,
    /// Nova Lake (Xe3 / `Xe3P`).
    NovaLake,
    /// Data-centre GPUs (Ponte Vecchio, Flex, Crescent Island).
    DataCenter,
    /// Gen12 Xe-LP integrated and DG1 (Tiger Lake to Raptor Lake, Iris Xe).
    XeLegacy,
    /// Gen11 and older UHD / HD / Iris graphics.
    PreXe,
    /// Not in the table.
    #[serde(other)]
    Unknown,
}

/// Intel-specific details.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntelDetails {
    /// Family.
    pub family: IntelFamily,
    /// Platform name from the device table (`"BMG-G21"`, `"MTL-H"`).
    pub platform: Option<String>,
    /// Has XMX matrix engines (bf16/int8 DPAS).
    pub xmx: Option<bool>,
    /// Listed by `PyTorch`'s XPU hardware prerequisites.
    pub xpu_listed: bool,
}

/// Apple Silicon chip variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AppleVariant {
    /// The base chip (`M3`).
    Base,
    /// Pro.
    Pro,
    /// Max.
    Max,
    /// Ultra.
    Ultra,
    /// Unrecognised suffix.
    #[serde(other)]
    Other,
}

/// Metal feature support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MetalSupport {
    /// Highest `MTLGPUFamilyAppleN` supported (7 = M1, 8 = M2, 9 = M3/M4,
    /// 10 = M5).
    pub apple_family: Option<u32>,
    /// `MTLGPUFamilyMac2` supported.
    pub mac2: bool,
    /// `MTLGPUFamilyMetal3` supported.
    pub metal3: bool,
    /// `MTLGPUFamilyMetal4` supported (macOS 26+).
    pub metal4: bool,
}

/// Apple-GPU details.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppleDetails {
    /// Chip name without the vendor (`"M3 Ultra"`).
    pub chip: Option<String>,
    /// M-series generation (3 for M3).
    pub generation: Option<u32>,
    /// Chip variant.
    pub variant: Option<AppleVariant>,
    /// GPU cores (`IORegistry` `gpu-core-count`).
    pub gpu_cores: Option<u32>,
    /// Metal `MTLArchitecture.name` (`"applegpu_g15d"`), macOS 14+.
    pub architecture: Option<String>,
    /// Metal feature families.
    pub metal: MetalSupport,
    /// `IORegistry` id of the Metal device.
    pub registry_id: Option<u64>,
}

/// Vulkan physical-device type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VulkanDeviceType {
    /// `VK_PHYSICAL_DEVICE_TYPE_OTHER`.
    #[default]
    Other,
    /// `VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`.
    IntegratedGpu,
    /// `VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU`.
    DiscreteGpu,
    /// `VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU`.
    VirtualGpu,
    /// `VK_PHYSICAL_DEVICE_TYPE_CPU`.
    Cpu,
}

impl VulkanDeviceType {
    /// From the raw `VkPhysicalDeviceType` value.
    pub fn from_raw(v: i32) -> Self {
        match v {
            1 => Self::IntegratedGpu,
            2 => Self::DiscreteGpu,
            3 => Self::VirtualGpu,
            4 => Self::Cpu,
            _ => Self::Other,
        }
    }
}

/// A Vulkan driver identity (`VkDriverId`). Serialised as a `snake_case` name
/// (`"mesa_radv"`); ids newer than this table serialise as `"id_<n>"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct VulkanDriverId(pub u32);

/// `VkDriverId` names, from the Vulkan registry
/// (<https://github.com/KhronosGroup/Vulkan-Docs/blob/main/xml/vk.xml>,
/// read 2026-12-20). Index = id.
const VK_DRIVER_NAMES: &[&str] = &[
    "unknown",
    "amd_proprietary",
    "amd_open_source",
    "mesa_radv",
    "nvidia_proprietary",
    "intel_proprietary_windows",
    "intel_open_source_mesa",
    "imagination_proprietary",
    "qualcomm_proprietary",
    "arm_proprietary",
    "google_swiftshader",
    "ggp_proprietary",
    "broadcom_proprietary",
    "mesa_llvmpipe",
    "moltenvk",
    "coreavi_proprietary",
    "juice_proprietary",
    "verisilicon_proprietary",
    "mesa_turnip",
    "mesa_v3dv",
    "mesa_panvk",
    "samsung_proprietary",
    "mesa_venus",
    "mesa_dozen",
    "mesa_nvk",
    "imagination_open_source_mesa",
    "mesa_honeykrisp",
    "vulkan_sc_emulation_on_vulkan",
    "mesa_kosmickrisp",
    "mesa_gfxstream",
];

impl VulkanDriverId {
    /// `VK_DRIVER_ID_AMD_PROPRIETARY`.
    pub const AMD_PROPRIETARY: Self = Self(1);
    /// `VK_DRIVER_ID_AMD_OPEN_SOURCE` (AMDVLK, discontinued in 2025).
    pub const AMD_OPEN_SOURCE: Self = Self(2);
    /// `VK_DRIVER_ID_MESA_RADV`.
    pub const MESA_RADV: Self = Self(3);
    /// `VK_DRIVER_ID_NVIDIA_PROPRIETARY`.
    pub const NVIDIA_PROPRIETARY: Self = Self(4);
    /// `VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS`.
    pub const INTEL_PROPRIETARY_WINDOWS: Self = Self(5);
    /// `VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA` (ANV).
    pub const INTEL_OPEN_SOURCE_MESA: Self = Self(6);
    /// `VK_DRIVER_ID_QUALCOMM_PROPRIETARY`.
    pub const QUALCOMM_PROPRIETARY: Self = Self(8);
    /// `VK_DRIVER_ID_GOOGLE_SWIFTSHADER`.
    pub const GOOGLE_SWIFTSHADER: Self = Self(10);
    /// `VK_DRIVER_ID_MESA_LLVMPIPE` (lavapipe).
    pub const MESA_LLVMPIPE: Self = Self(13);
    /// `VK_DRIVER_ID_MOLTENVK`.
    pub const MOLTENVK: Self = Self(14);
    /// `VK_DRIVER_ID_MESA_VENUS` (virtio-gpu).
    pub const MESA_VENUS: Self = Self(22);
    /// `VK_DRIVER_ID_MESA_DOZEN` (Vulkan on D3D12).
    pub const MESA_DOZEN: Self = Self(23);
    /// `VK_DRIVER_ID_MESA_NVK`.
    pub const MESA_NVK: Self = Self(24);
    /// `VK_DRIVER_ID_MESA_HONEYKRISP` (Asahi).
    pub const MESA_HONEYKRISP: Self = Self(26);
    /// `VK_DRIVER_ID_MESA_KOSMICKRISP` (Vulkan on Metal).
    pub const MESA_KOSMICKRISP: Self = Self(28);

    /// The registry name, or `None` for ids this table does not know.
    pub fn name(self) -> Option<&'static str> {
        usize::try_from(self.0)
            .ok()
            .and_then(|i| VK_DRIVER_NAMES.get(i))
            .copied()
    }

    /// A CPU rasteriser.
    pub fn is_software(self) -> bool {
        self == Self::MESA_LLVMPIPE || self == Self::GOOGLE_SWIFTSHADER
    }

    /// A layered driver that runs on top of another API (Dozen on D3D12,
    /// `MoltenVK` / `KosmicKrisp` on Metal, Venus on a host driver).
    pub fn is_layered(self) -> bool {
        matches!(self.0, 14 | 22 | 23 | 28)
    }
}

impl From<VulkanDriverId> for String {
    fn from(d: VulkanDriverId) -> Self {
        d.name()
            .map_or_else(|| format!("id_{}", d.0), ToOwned::to_owned)
    }
}

/// Why a string is not a Vulkan driver id.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("not a Vulkan driver id: {0:?}")]
pub struct ParseDriverIdError(pub String);

impl TryFrom<String> for VulkanDriverId {
    type Error = ParseDriverIdError;
    fn try_from(s: String) -> Result<Self, Self::Error> {
        if let Some(i) = VK_DRIVER_NAMES.iter().position(|n| *n == s) {
            return Ok(Self(u32::try_from(i).unwrap_or(0)));
        }
        s.strip_prefix("id_")
            .and_then(|n| n.parse().ok())
            .map(Self)
            .ok_or(ParseDriverIdError(s))
    }
}

/// One Vulkan memory heap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanHeap {
    /// Heap size in bytes.
    pub size_bytes: u64,
    /// `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT`.
    pub device_local: bool,
    /// `VK_EXT_memory_budget` budget for this process.
    pub budget_bytes: Option<u64>,
    /// `VK_EXT_memory_budget` current usage by this process.
    pub usage_bytes: Option<u64>,
}

/// A Vulkan physical device: the fast tier's view of a GPU.
///
/// Deserialisation fills missing fields with defaults so recorded fixtures
/// stay short.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent capability flags"
)]
pub struct VulkanDevice {
    /// Index in `vkEnumeratePhysicalDevices` order: what ncnn's
    /// `gpu_device` index means.
    pub index: u32,
    /// `deviceName`.
    pub name: String,
    /// Device `apiVersion` as `major.minor.patch`.
    pub api_version: String,
    /// `vendorID`.
    pub vendor_id: u32,
    /// `deviceID`.
    pub device_id: u32,
    /// Device type.
    pub device_type: VulkanDeviceType,
    /// Raw `driverVersion`.
    pub driver_version_raw: u32,
    /// `driverVersion` decoded with the vendor's packing.
    pub driver_version: String,
    /// `VkDriverId` (`VK_KHR_driver_properties`).
    pub driver_id: Option<VulkanDriverId>,
    /// `driverName` (`VK_KHR_driver_properties`).
    pub driver_name: Option<String>,
    /// `driverInfo` (`VK_KHR_driver_properties`).
    pub driver_info: Option<String>,
    /// `deviceUUID`, normalised.
    pub device_uuid: Option<String>,
    /// `deviceLUID` when `deviceLUIDValid` (Windows).
    pub luid: Option<Luid>,
    /// PCI address (`VK_EXT_pci_bus_info`).
    pub pci_bus: Option<PciAddress>,
    /// Some queue family supports compute (ncnn needs one).
    pub has_compute_queue: bool,
    /// Sum of device-local heap sizes.
    pub device_local_bytes: u64,
    /// Memory heaps.
    pub heaps: Vec<VulkanHeap>,
    /// `VK_EXT_memory_budget` is supported.
    pub memory_budget: bool,
    /// `VK_KHR_portability_subset` is exposed (`MoltenVK`, `KosmicKrisp`).
    pub portability_subset: bool,
    /// `shaderFloat16` is supported (ncnn's fp16 arithmetic path).
    pub shader_float16: Option<bool>,
    /// `shaderInt8` is supported.
    pub shader_int8: Option<bool>,
}

impl VulkanDevice {
    /// A CPU implementation (lavapipe, `SwiftShader`).
    pub fn is_software(&self) -> bool {
        self.device_type == VulkanDeviceType::Cpu
            || self.driver_id.is_some_and(VulkanDriverId::is_software)
    }

    /// Budget minus usage summed over device-local heaps, when the driver
    /// reports a budget.
    pub fn device_local_budget_free(&self) -> Option<u64> {
        let mut any = false;
        let mut free = 0u64;
        for h in self.heaps.iter().filter(|h| h.device_local) {
            if let Some(b) = h.budget_bytes {
                any = true;
                free = free.saturating_add(b.saturating_sub(h.usage_bytes.unwrap_or(0)));
            }
        }
        any.then_some(free)
    }

    /// Sum of device-local budgets, when reported.
    pub fn device_local_budget(&self) -> Option<u64> {
        let budgets: Vec<u64> = self
            .heaps
            .iter()
            .filter(|h| h.device_local)
            .filter_map(|h| h.budget_bytes)
            .collect();
        (!budgets.is_empty()).then(|| budgets.iter().fold(0u64, |a, b| a.saturating_add(*b)))
    }
}

/// Which API reported something.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    /// OS, CPU and RAM (sysinfo, sysctl).
    Host,
    /// Linux `/sys/bus/pci` and DRM attributes.
    Sysfs,
    /// Linux KFD topology (`/sys/class/kfd`).
    Kfd,
    /// Linux `/proc/driver/nvidia`.
    ProcNvidia,
    /// Windows DXGI.
    Dxgi,
    /// NVIDIA NVML.
    Nvml,
    /// The `nvidia-smi` fallback.
    NvidiaSmi,
    /// Vulkan.
    Vulkan,
    /// Apple Metal.
    Metal,
    /// Apple `IORegistry`.
    Iokit,
    /// Cross-API merge.
    Merge,
}

/// How one probe source went.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceOutcome {
    /// Ran and returned data (possibly zero devices).
    Ok,
    /// The API or library is not present (not an error).
    Unavailable,
    /// Present but failed.
    Failed,
    /// Did not finish within its time limit.
    TimedOut,
    /// Not run (option or not applicable to this OS).
    Skipped,
}

/// Status of one probe source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceReport {
    /// Source.
    pub source: SourceKind,
    /// Outcome.
    pub outcome: SourceOutcome,
    /// Wall time spent, in milliseconds.
    pub duration_ms: u64,
    /// Devices it reported.
    pub devices: u32,
}

/// Stable machine-readable warning codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarningCode {
    /// A library (Vulkan loader, NVML) could not be loaded.
    LibraryNotFound,
    /// An API failed to initialise.
    InitFailed,
    /// A query on an initialised API failed.
    QueryFailed,
    /// A source exceeded its time limit.
    TimedOut,
    /// A source panicked (a bug; the probe carried on).
    Panicked,
    /// Data could not be parsed.
    ParseError,
    /// Access denied (permissions).
    PermissionDenied,
    /// A device could not be matched across APIs unambiguously.
    AmbiguousMatch,
    /// Two Vulkan drivers expose the same GPU.
    DuplicateVulkanDriver,
    /// A subprocess fallback failed.
    SubprocessFailed,
    /// NVIDIA kernel driver and user-space library versions differ.
    DriverVersionMismatch,
    /// A device did not match any table entry.
    UnknownDevice,
    /// Records agree on one identity (a device UUID, say) but contradict each
    /// other on another (their PCI addresses, LUIDs or GPU UUIDs, or one
    /// source lists them as two GPUs); they were kept apart.
    ConflictingIdentity,
    /// A library search would have reached the current directory, which
    /// holds a file of that name; the probe did not load it.
    UnsafeLibrarySearch,
    /// Vulkan lists more physical devices than ncnn starts with
    /// ([`NCNN_MAX_GPU_COUNT`](crate::sources::vulkan::NCNN_MAX_GPU_COUNT)),
    /// so the fast tier has no GPU and the probe lists no Vulkan device.
    TooManyVulkanDevices,
}

/// A structured problem found while probing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbeWarning {
    /// Where it happened.
    pub source: SourceKind,
    /// What happened.
    pub code: WarningCode,
    /// Human-readable detail (English, for logs and bug reports).
    pub message: String,
}

impl ProbeWarning {
    /// A warning.
    pub fn new(source: SourceKind, code: WarningCode, message: impl Into<String>) -> Self {
        Self {
            source,
            code,
            message: message.into(),
        }
    }
}

/// How confidently records from different APIs were merged into one GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchConfidence {
    /// Only one API saw it.
    SingleSource,
    /// Matched by LUID, PCI address or UUID.
    Exact,
    /// Matched by vendor and device id; unique, so safe.
    ByDeviceId,
    /// Matched by vendor and device id among identical GPUs, in enumeration
    /// order; the pairing may be wrong.
    Ambiguous,
}

/// One physical GPU (or software renderer), merged across APIs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuInfo {
    /// Best available marketing name.
    pub name: String,
    /// Vendor.
    pub vendor: GpuVendor,
    /// Raw vendor id (PCI, or Vulkan for non-PCI devices).
    pub vendor_id: Option<u32>,
    /// Kind.
    pub kind: GpuKind,
    /// PCI identity.
    pub pci: Option<PciIds>,
    /// PCI bus address (Linux sysfs, NVML, `VK_EXT_pci_bus_info`).
    pub bus_id: Option<PciAddress>,
    /// Windows adapter LUID (DXGI, Vulkan).
    pub luid: Option<Luid>,
    /// Device UUID (NVML, Vulkan).
    pub uuid: Option<String>,
    /// The firmware's boot display device (Linux `boot_vga`).
    pub boot_display: Option<bool>,
    /// Memory.
    pub memory: GpuMemory,
    /// Driver.
    pub driver: DriverInfo,
    /// NVIDIA details.
    pub nvidia: Option<NvidiaDetails>,
    /// AMD details.
    pub amd: Option<AmdDetails>,
    /// Intel details.
    pub intel: Option<IntelDetails>,
    /// Apple details.
    pub apple: Option<AppleDetails>,
    /// The Vulkan device the fast tier should use for this GPU.
    pub vulkan: Option<VulkanDevice>,
    /// Other Vulkan drivers exposing the same GPU (RADV next to AMDVLK,
    /// Dozen next to a native driver).
    pub vulkan_alternates: Vec<VulkanDevice>,
    /// APIs that reported this GPU.
    pub sources: Vec<SourceKind>,
    /// How the records were matched.
    pub match_confidence: MatchConfidence,
}

impl GpuInfo {
    /// The PCI device id, when known.
    pub fn device_id(&self) -> Option<u32> {
        self.pci.map(|p| p.device_id)
    }

    /// Whether the fast tier can run on this GPU through Vulkan.
    pub fn vulkan_usable(&self) -> bool {
        self.vulkan
            .as_ref()
            .is_some_and(|v| v.has_compute_queue && !v.is_software())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_parsing() {
        assert_eq!(Version::parse_lenient("15.2"), Some(Version::new(15, 2, 0)));
        assert_eq!(
            Version::parse_lenient("580.95.05"),
            Some(Version::new(580, 95, 5))
        );
        assert_eq!(
            Version::parse_lenient("6.8.0-45-generic"),
            Some(Version::new(6, 8, 0))
        );
        assert_eq!(
            Version::parse_lenient("Ubuntu 24.04.1 LTS"),
            Some(Version::new(24, 4, 1))
        );
        assert_eq!(Version::parse_lenient("n/a"), None);
        assert!(Version::new(15, 0, 0) > Version::new(14, 9, 9));
    }

    #[test]
    fn driver_id_names_roundtrip() {
        for (i, name) in VK_DRIVER_NAMES.iter().enumerate() {
            let id = VulkanDriverId(u32::try_from(i).unwrap());
            let s: String = id.into();
            assert_eq!(&s, name);
            assert_eq!(VulkanDriverId::try_from(s).unwrap(), id);
        }
        let s: String = VulkanDriverId(99).into();
        assert_eq!(s, "id_99");
        assert_eq!(VulkanDriverId::try_from(s).unwrap(), VulkanDriverId(99));
        assert_eq!(VulkanDriverId::MOLTENVK.name(), Some("moltenvk"));
        assert_eq!(
            VulkanDriverId::MESA_KOSMICKRISP.name(),
            Some("mesa_kosmickrisp")
        );
    }

    #[test]
    fn enums_serialise_snake_case() {
        assert_eq!(
            serde_json::to_string(&AmdFamily::Rdna3_5).unwrap(),
            "\"rdna3_5\""
        );
        assert_eq!(
            serde_json::to_string(&GpuVendor::MicrosoftSoftware).unwrap(),
            "\"microsoft_software\""
        );
        assert_eq!(
            serde_json::to_string(&IntelFamily::XeLpgMeteorLake).unwrap(),
            "\"xe_lpg_meteor_lake\""
        );
        assert_eq!(
            serde_json::to_string(&CpuFeature::Sse4_2).unwrap(),
            "\"sse4_2\""
        );
        // Unknown values from newer writers degrade instead of failing.
        assert_eq!(
            serde_json::from_str::<GpuVendor>("\"moore_threads\"").unwrap(),
            GpuVendor::Other
        );
    }

    #[test]
    fn vendor_ids() {
        assert_eq!(GpuVendor::from_id(0x10DE), GpuVendor::Nvidia);
        assert_eq!(GpuVendor::from_id(0x4D4F_4351), GpuVendor::Qualcomm);
        assert_eq!(GpuVendor::from_id(0x1ED5), GpuVendor::Other);
    }
}
