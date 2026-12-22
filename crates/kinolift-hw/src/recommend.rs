//! Torch stack and tier recommendation: `docs/ARCHITECTURE.md` §7 as code.
//!
//! [`recommend`] maps every GPU of a [`HardwareReport`] to one row of the
//! support matrix, then derives the fast tier (ncnn on Vulkan, or ncnn on the
//! CPU) and the quality tier (a torch stack, precision, model size and
//! weight format, or a coded reason why it is not offered). A CPU entry is
//! always appended last: its quality tier is the opt-in last resort.
//!
//! The NVIDIA rows are chosen by compute capability, never by the driver:
//! the driver only decides whether the user must update first. A CUDA stack
//! needs a driver whose CUDA version covers it: R580 (CUDA 13) for `cu13`,
//! R525 (CUDA 12, through minor-version compatibility) for `cu126-legacy`.
//!
//! | Compute capability | Stack | Precision | Status |
//! |---|---|---|---|
//! | 7.5–12.0, driver ≥ 580 | `cu13` | bf16; fp16 on Turing; fp32 on GTX 16xx | Supported |
//! | 7.5–12.0, driver < 580 | not offered (`driver_too_old`) | | Supported |
//! | 5.0–7.x below 7.5, driver ≥ 525 | `cu126-legacy` | fp32 on Maxwell, fp16 after | Experimental |
//! | 5.0–7.x below 7.5, driver < 525 | not offered (`driver_too_old`) | | Experimental |
//! | above 12.0 | `cu13` after its self-test | bf16 | Experimental |
//! | below 5.0 (Kepler and older) | none | | Fast only |
//! | unknown | none; the reason says why (a restart, the driver, NVML) | | Fast only |
//!
//! A stack is only offered when the machine can run it: on Linux, `ROCm`
//! needs the amdgpu driver and a `/dev/kfd` this user may open, and CUDA
//! needs NVIDIA's driver rather than nouveau. An Intel process on macOS (an
//! Intel Mac, or the Intel build under Rosetta 2) has no torch at all.
//!
//! Memory sizing uses the nominal sizes of the matrix with 0.5 GiB of slack,
//! because tools report "24 GB" cards as 23.6–24.0 GiB and Macs report exact
//! powers of two:
//!
//! - Discrete GPUs (dedicated memory): below 4 GB not offered; 4–12 GB
//!   quantised 3B; 12–24 GB fp16 3B; 24 GB and more fp16 with 7B allowed.
//! - Unified and integrated GPUs (Apple: RAM; others: what the GPU can
//!   address): 8 GB or less not offered (the estimate is still shown); below
//!   24 GB quantised 3B; 24 GB and more fp16; 64 GB and more 7B allowed.

use crate::driver::nvidia_driver_major;
use crate::report::{
    AmdFamily, Arch, ComputeCapability, GpuInfo, GpuKind, GpuVendor, HardwareReport, IntelFamily,
    KfdAccess, MatchConfidence, OsFamily, SourceKind, SourceOutcome, VulkanDriverId, WarningCode,
};
use crate::sources::vulkan::NCNN_MAX_GPU_COUNT;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// Version of the recommendation JSON layout.
pub const RECOMMENDATION_SCHEMA_VERSION: u32 = 1;

/// Oldest NVIDIA driver branch whose CUDA 13 user-mode driver runs the
/// `cu13` stack.
pub const NVIDIA_CU13_MIN_DRIVER: u32 = 580;

/// Oldest NVIDIA driver branch that runs the `cu126-legacy` stack: CUDA
/// minor-version compatibility covers every CUDA 12 release from R525 on.
pub const NVIDIA_CU126_MIN_DRIVER: u32 = 525;

const GIB: u64 = 1 << 30;
const SLACK: u64 = GIB / 2;

/// `n` GiB minus the reporting slack.
const fn at_least(n: u64) -> u64 {
    n * GIB - SLACK
}

/// A torch runtime stack (one acceleration pack, ARCHITECTURE.md §6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Stack {
    /// torch with MPS, current release (macOS 15+).
    #[serde(rename = "mps")]
    Mps,
    /// torch 2.14 with MPS (macOS 14).
    #[serde(rename = "mps-legacy")]
    MpsLegacy,
    /// torch built against CUDA 13 (compute capability 7.5+).
    #[serde(rename = "cu13")]
    Cu13,
    /// torch 2.14.1 built against CUDA 12.6 (compute capability 5.0–7.x).
    #[serde(rename = "cu126-legacy")]
    Cu126Legacy,
    /// `ROCm` torch on Linux.
    #[serde(rename = "rocm-linux")]
    RocmLinux,
    /// `TheRock` `ROCm` torch on Windows.
    #[serde(rename = "rocm-win")]
    RocmWin,
    /// torch XPU (Intel).
    #[serde(rename = "xpu")]
    Xpu,
    /// torch on the CPU.
    #[serde(rename = "cpu")]
    Cpu,
}

impl Stack {
    /// The stack name used for runtime directories and `stacks.json`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mps => "mps",
            Self::MpsLegacy => "mps-legacy",
            Self::Cu13 => "cu13",
            Self::Cu126Legacy => "cu126-legacy",
            Self::RocmLinux => "rocm-linux",
            Self::RocmWin => "rocm-win",
            Self::Xpu => "xpu",
            Self::Cpu => "cpu",
        }
    }
}

impl fmt::Display for Stack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Support status, from the matrix's status column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupportStatus {
    /// Tested and supported.
    Supported,
    /// Works, still being hardened.
    Beta,
    /// May work; not covered by testing.
    Experimental,
    /// Only the fast tier is available.
    FastOnly,
    /// Works, slowly; only on request.
    LastResort,
}

/// Compute precision of the quality tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    /// bfloat16.
    Bf16,
    /// float16.
    Fp16,
    /// float32.
    Fp32,
}

/// Format of the downloaded weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Weights {
    /// Quantised weights for small memory.
    Quantised,
    /// Full fp16 weights.
    Fp16,
}

/// Largest `SeedVR2` model the device may run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ModelSize {
    /// SeedVR2-3B.
    #[serde(rename = "3b")]
    B3,
    /// SeedVR2-7B.
    #[serde(rename = "7b")]
    B7,
}

/// The support matrix row a device falls under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatrixRow {
    /// Apple Silicon, macOS 15 or later.
    AppleSiliconMacos15,
    /// Apple Silicon, macOS 14.
    AppleSiliconMacos14,
    /// Apple Silicon with 8 GB.
    AppleSilicon8gb,
    /// Intel Mac.
    IntelMac,
    /// NVIDIA compute capability 7.5–12.0.
    NvidiaCc75To120,
    /// NVIDIA compute capability 5.0–7.0.
    NvidiaCc50To70,
    /// NVIDIA compute capability newer than any known.
    NvidiaNewerCc,
    /// NVIDIA Kepler and older.
    NvidiaKeplerOrOlder,
    /// AMD RDNA3/4 on Linux.
    AmdRdna3To4Linux,
    /// AMD RDNA1/2 on Linux.
    AmdRdna1To2Linux,
    /// AMD RDNA3/4 on Windows 11.
    AmdRdna3To4Windows11,
    /// AMD RDNA1/2 and APUs on Windows.
    AmdRdna1To2OrApuWindows,
    /// AMD GCN / Polaris.
    AmdGcnPolaris,
    /// Intel Arc B / Core Ultra.
    IntelArcBOrCoreUltra,
    /// Intel Arc A.
    IntelArcA,
    /// Intel Iris Xe / UHD.
    IntelXeOrUhd,
    /// Windows on ARM.
    WindowsOnArm,
    /// CPU only / VM.
    CpuOnlyOrVm,
    /// A software rasteriser (llvmpipe, WARP, `SwiftShader`).
    SoftwareRenderer,
    /// Hardware the matrix does not list.
    Unlisted,
}

impl MatrixRow {
    /// The status the matrix gives this row.
    pub const fn status(self) -> SupportStatus {
        match self {
            Self::AppleSiliconMacos15
            | Self::NvidiaCc75To120
            | Self::AmdRdna3To4Linux
            | Self::IntelArcBOrCoreUltra => SupportStatus::Supported,
            Self::AmdRdna3To4Windows11 => SupportStatus::Beta,
            Self::AppleSiliconMacos14
            | Self::NvidiaCc50To70
            | Self::NvidiaNewerCc
            | Self::AmdRdna1To2Linux
            | Self::AmdRdna1To2OrApuWindows
            | Self::IntelArcA
            | Self::Unlisted => SupportStatus::Experimental,
            Self::AppleSilicon8gb
            | Self::IntelMac
            | Self::NvidiaKeplerOrOlder
            | Self::AmdGcnPolaris
            | Self::IntelXeOrUhd
            | Self::WindowsOnArm
            | Self::SoftwareRenderer => SupportStatus::FastOnly,
            Self::CpuOnlyOrVm => SupportStatus::LastResort,
        }
    }
}

/// The fast-tier backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "snake_case")]
pub enum FastBackend {
    /// ncnn on this Vulkan physical device.
    NcnnVulkan {
        /// Index in `vkEnumeratePhysicalDevices` order (ncnn's GPU index).
        vulkan_index: u32,
    },
    /// ncnn on the CPU.
    NcnnCpu,
}

/// The fast tier of one device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FastTier {
    /// Backend and device.
    #[serde(flatten)]
    pub backend: FastBackend,
    /// Support status.
    pub status: SupportStatus,
}

/// Why the quality tier is not offered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnavailableReason {
    /// Too little device (or unified) memory.
    DeviceMemorySmall,
    /// Too little system RAM (CPU tier).
    RamTooSmall,
    /// macOS 13 or older.
    MacosTooOld,
    /// Intel Macs have no modern torch.
    IntelMac,
    /// The NVIDIA compute capability could not be read.
    ComputeCapabilityUnknown,
    /// The NVIDIA driver must be updated first.
    DriverTooOld,
    /// The architecture is too old for any stack.
    ArchitectureTooOld,
    /// The architecture is not known.
    UnknownArchitecture,
    /// No stack exists for this vendor.
    UnsupportedVendor,
    /// No stack exists for this device on this OS.
    UnsupportedPlatform,
    /// Windows on ARM has no GPU torch.
    WindowsOnArm,
    /// Software rasteriser.
    SoftwareRenderer,
    /// Virtual GPU.
    VirtualGpu,
    /// The engine runs as an Intel app under Rosetta 2, which has no torch;
    /// the Apple Silicon build runs the quality tier.
    RosettaTranslated,
    /// The GPU is not driven by the vendor's compute driver (NVIDIA's driver;
    /// amdgpu with `/dev/kfd` on Linux).
    ComputeDriverMissing,
    /// This user may not open the GPU's compute device (`/dev/kfd`).
    GpuAccessDenied,
    /// The GPU driver was updated but the previous version is still loaded.
    DriverRestartRequired,
}

/// An offered quality tier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QualityOffer {
    /// Torch stack to install.
    pub stack: Stack,
    /// Compute precision.
    pub precision: Precision,
    /// Support status.
    pub status: SupportStatus,
    /// Largest model allowed.
    pub max_model: ModelSize,
    /// Weight format.
    pub weights: Weights,
    /// Shown only after the user opts in to an estimate.
    pub opt_in: bool,
    /// The runtime's self-test must pass before this stack is used.
    pub requires_self_test: bool,
    /// Memory the sizing was based on, in bytes.
    pub sizing_memory_bytes: Option<u64>,
}

/// The quality tier of one device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "availability", rename_all = "snake_case")]
pub enum QualityTier {
    /// Offered.
    Offered(QualityOffer),
    /// Not offered.
    Unavailable {
        /// Why.
        reason: UnavailableReason,
    },
}

impl QualityTier {
    /// The offer, if any.
    pub fn offer(&self) -> Option<&QualityOffer> {
        match self {
            Self::Offered(o) => Some(o),
            Self::Unavailable { .. } => None,
        }
    }
}

/// Stable note codes for the UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoteCode {
    /// Update the NVIDIA driver (`installed`, `required`).
    DriverTooOld,
    /// The driver version could not be read.
    DriverVersionUnknown,
    /// An older torch build is used for this GPU.
    LegacyStack,
    /// The stack is used only after its self-test passes.
    SelfTestRequired,
    /// Turing: fp16 instead of bf16.
    TuringFp16,
    /// GTX 16xx: fp32 (fp16 is unreliable on these chips).
    Gtx16Fp32,
    /// The experimental `FlashVSR` tier is available behind a flag.
    FlashvsrEligible,
    /// No Vulkan device: the fast tier runs on the CPU (`cause`, when the
    /// report shows why: `driver_restart_required` or
    /// `too_many_vulkan_devices`).
    NoVulkan,
    /// Vulkan was not probed (quick mode).
    VulkanNotProbed,
    /// Vulkan runs through a translation layer.
    VulkanLayeredDriver,
    /// A Core Ultra variant `PyTorch` does not list.
    XpuUnlistedVariant,
    /// Windows 10: the stack is verified on Windows 11 only.
    WindowsVersionUnverified,
    /// The OS version could not be read.
    OsVersionUnknown,
    /// Memory allows only quantised weights.
    QuantisedWeights,
    /// The GPU shares system memory.
    SharedMemory,
    /// Device memory could not be read; sizing is conservative.
    MemoryUnknown,
    /// Not offered by default; an estimate is still shown.
    EstimateOnly,
    /// CPU quality tier: opt-in after an estimate.
    CpuOptIn,
    /// The engine runs under Rosetta 2.
    RosettaTranslated,
    /// Windows NVIDIA drivers can spill to system memory; it is detected.
    NvidiaSysmemFallback,
    /// Identical GPUs were matched across APIs in enumeration order.
    AmbiguousDeviceMatch,
    /// The device is not in the matrix.
    ArchitectureUnlisted,
    /// A cgroup limit below physical RAM applies.
    CgroupLimited,
    /// The GPU is not driven by the vendor's compute driver
    /// (`kernel_module` when one is bound, `required`).
    ComputeDriverNotLoaded,
    /// `/dev/kfd` does not exist, so `ROCm` cannot run (`device`).
    RocmDeviceMissing,
    /// This user may not open `/dev/kfd` (`device`, `groups`).
    RocmAccessDenied,
    /// Restart the computer to finish an NVIDIA driver update.
    DriverRestartRequired,
    /// NVML and `nvidia-smi` gave no compute capability for the GPU.
    NvmlUnavailable,
}

/// Note severity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// For information.
    Info,
    /// Worth knowing before a job.
    Warning,
    /// The user must act to unlock a tier.
    ActionRequired,
}

/// A coded, human-readable note.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Note {
    /// Stable code.
    pub code: NoteCode,
    /// Severity.
    pub severity: Severity,
    /// English message (the UI localises by `code` and `args`).
    pub message: String,
    /// Values for the message.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub args: BTreeMap<String, String>,
}

impl Note {
    fn new(code: NoteCode, severity: Severity, message: impl Into<String>) -> Self {
        Self {
            code,
            severity,
            message: message.into(),
            args: BTreeMap::new(),
        }
    }

    fn arg(mut self, k: &str, v: &dyn fmt::Display) -> Self {
        self.args.insert(k.to_owned(), v.to_string());
        self
    }
}

/// What a recommendation is for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DeviceTarget {
    /// `HardwareReport::gpus[gpu_index]`.
    Gpu {
        /// Index into [`HardwareReport::gpus`].
        gpu_index: usize,
        /// GPU name.
        name: String,
    },
    /// The CPU.
    Cpu {
        /// CPU brand.
        name: String,
    },
}

/// The recommendation for one device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceRecommendation {
    /// The device.
    pub device: DeviceTarget,
    /// Matrix row.
    pub row: MatrixRow,
    /// Effective status (the row's, lowered for unlisted variants).
    pub status: SupportStatus,
    /// Fast tier.
    pub fast: FastTier,
    /// Quality tier.
    pub quality: QualityTier,
    /// Notes for this device.
    pub notes: Vec<Note>,
}

/// The full recommendation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Recommendation {
    /// JSON layout version.
    pub schema_version: u32,
    /// One entry per GPU, in report order, then the CPU.
    pub devices: Vec<DeviceRecommendation>,
    /// Index into `devices` of the device to use by default.
    pub primary: usize,
    /// Index into `devices` for the fast tier.
    pub fast_default: usize,
    /// Index into `devices` for the quality tier, when one is offered
    /// without opt-in.
    pub quality_default: Option<usize>,
    /// Notes about the whole machine.
    pub notes: Vec<Note>,
}

impl Recommendation {
    /// The primary device.
    pub fn primary_device(&self) -> &DeviceRecommendation {
        &self.devices[self.primary]
    }
}

struct Ctx<'a> {
    report: &'a HardwareReport,
}

impl Ctx<'_> {
    fn os(&self) -> OsFamily {
        self.report.os.family
    }

    fn os_major(&self) -> Option<u32> {
        self.report.os.version.map(|v| v.major)
    }

    fn ram(&self) -> u64 {
        let total = self.report.memory.total_bytes;
        match self.report.memory.cgroup_limit_bytes {
            Some(l) if l > 0 && l < total => l,
            _ => total,
        }
    }

    fn vulkan_skipped(&self) -> bool {
        self.report
            .source(SourceKind::Vulkan)
            .is_some_and(|s| s.outcome == SourceOutcome::Skipped)
    }

    /// Whether one of `sources` reported `code`.
    fn warned(&self, sources: &[SourceKind], code: WarningCode) -> bool {
        self.report
            .warnings
            .iter()
            .any(|w| w.code == code && sources.contains(&w.source))
    }

    /// Whether an NVIDIA driver update waits for a restart: the kernel
    /// module still loaded is older than the libraries, so neither CUDA nor
    /// NVIDIA's Vulkan driver works.
    fn nvidia_restart_pending(&self) -> bool {
        self.warned(
            &[SourceKind::Nvml, SourceKind::NvidiaSmi],
            WarningCode::DriverVersionMismatch,
        )
    }

    /// On Linux, what a GPU that sysfs lists is bound to when that is not the
    /// `expected` driver; `None` when it is, or when it cannot be told.
    fn foreign_driver<'g>(&self, gpu: &'g GpuInfo, expected: &str) -> Option<Bound<'g>> {
        if self.os() != OsFamily::Linux || !gpu.sources.contains(&SourceKind::Sysfs) {
            return None;
        }
        match gpu.driver.kernel_module.as_deref() {
            Some(m) if m == expected => None,
            Some(m) => Some(Bound::Other(m)),
            None => Some(Bound::Nothing),
        }
    }
}

/// What a GPU is bound to instead of its vendor's compute driver.
#[derive(Debug, Clone, Copy)]
enum Bound<'g> {
    /// No driver.
    Nothing,
    /// Another kernel driver (`nouveau`, `vfio-pci`).
    Other(&'g str),
}

struct Decision {
    row: MatrixRow,
    status: SupportStatus,
    quality: QualityTier,
    notes: Vec<Note>,
}

impl Decision {
    fn fast_only(row: MatrixRow, reason: UnavailableReason) -> Self {
        Self {
            row,
            status: row.status(),
            quality: QualityTier::Unavailable { reason },
            notes: Vec::new(),
        }
    }
}

/// Memory class for sizing.
enum Sizing {
    /// Dedicated device memory.
    Discrete(Option<u64>),
    /// Memory shared with the system (unified or integrated).
    Shared(u64),
}

/// Model, weights and the memory used, or `None` when too small.
fn size(sizing: &Sizing, notes: &mut Vec<Note>) -> Option<(ModelSize, Weights, Option<u64>)> {
    let pick = match *sizing {
        Sizing::Discrete(None) => {
            notes.push(Note::new(
                NoteCode::MemoryUnknown,
                Severity::Warning,
                "Device memory could not be read; quantised weights are used until a probe run measures it",
            ));
            Some((ModelSize::B3, Weights::Quantised, None))
        }
        Sizing::Discrete(Some(m)) => {
            if m < at_least(4) {
                None
            } else if m < at_least(12) {
                Some((ModelSize::B3, Weights::Quantised, Some(m)))
            } else if m < at_least(24) {
                Some((ModelSize::B3, Weights::Fp16, Some(m)))
            } else {
                Some((ModelSize::B7, Weights::Fp16, Some(m)))
            }
        }
        Sizing::Shared(m) => {
            if m <= 8 * GIB + SLACK {
                None
            } else if m < at_least(24) {
                Some((ModelSize::B3, Weights::Quantised, Some(m)))
            } else if m < at_least(64) {
                Some((ModelSize::B3, Weights::Fp16, Some(m)))
            } else {
                Some((ModelSize::B7, Weights::Fp16, Some(m)))
            }
        }
    };
    if let Some((_, Weights::Quantised, Some(m))) = pick {
        notes.push(
            Note::new(
                NoteCode::QuantisedWeights,
                Severity::Info,
                "Memory allows the quality tier with quantised weights",
            )
            .arg("memory_gib", &format!("{:.1}", gib(m))),
        );
    }
    pick
}

#[allow(clippy::cast_precision_loss, reason = "display only")]
fn gib(b: u64) -> f64 {
    b as f64 / GIB as f64
}

/// Sizing for a GPU: dedicated memory for discrete GPUs, addressable
/// memory for the others.
fn gpu_sizing(ctx: &Ctx<'_>, gpu: &GpuInfo, notes: &mut Vec<Note>) -> Sizing {
    match gpu.kind {
        GpuKind::Unified => Sizing::Shared(ctx.report.memory.total_bytes),
        GpuKind::Integrated => {
            let shared = gpu
                .memory
                .shared_bytes
                .map(|s| s.min(ctx.report.memory.total_bytes));
            let addressable = gpu
                .memory
                .dedicated_bytes
                .into_iter()
                .chain(shared)
                .max()
                .unwrap_or(ctx.report.memory.total_bytes / 2);
            notes.push(
                Note::new(
                    NoteCode::SharedMemory,
                    Severity::Info,
                    "This GPU shares system memory; jobs reserve RAM for it",
                )
                .arg("addressable_gib", &format!("{:.1}", gib(addressable))),
            );
            Sizing::Shared(addressable)
        }
        _ => Sizing::Discrete(gpu.memory.dedicated_bytes.or_else(|| {
            gpu.vulkan
                .as_ref()
                .map(|v| v.device_local_bytes)
                .filter(|b| *b > 0)
        })),
    }
}

fn offer_sized(
    ctx: &Ctx<'_>,
    gpu: &GpuInfo,
    row: MatrixRow,
    status: SupportStatus,
    stack: Stack,
    precision: Precision,
    mut notes: Vec<Note>,
) -> Decision {
    let sizing = gpu_sizing(ctx, gpu, &mut notes);
    if let Some((max_model, weights, sizing_memory_bytes)) = size(&sizing, &mut notes) {
        Decision {
            row,
            status,
            quality: QualityTier::Offered(QualityOffer {
                stack,
                precision,
                status,
                max_model,
                weights,
                opt_in: false,
                requires_self_test: status == SupportStatus::Experimental,
                sizing_memory_bytes,
            }),
            notes,
        }
    } else {
        notes.push(Note::new(
            NoteCode::EstimateOnly,
            Severity::Info,
            "The quality tier needs more memory than this device has; an estimate is shown instead",
        ));
        Decision {
            row,
            status,
            quality: QualityTier::Unavailable {
                reason: UnavailableReason::DeviceMemorySmall,
            },
            notes,
        }
    }
}

/// The Intel build of Kinolift under Rosetta 2. Current torch has no macOS
/// Intel builds, so the quality tier needs the Apple Silicon build; when the
/// tier is out of reach anyway, the note only says the native build is faster.
fn rosetta_note(blocks_quality: bool) -> Note {
    if blocks_quality {
        Note::new(
            NoteCode::RosettaTranslated,
            Severity::ActionRequired,
            "Kinolift runs as an Intel app under Rosetta 2, which has no torch for the quality tier; start the Apple Silicon build to enable it",
        )
    } else {
        Note::new(
            NoteCode::RosettaTranslated,
            Severity::Warning,
            "Kinolift runs as an Intel app under Rosetta 2; the Apple Silicon build is faster",
        )
    }
}

fn apple(ctx: &Ctx<'_>, gpu: &GpuInfo) -> Decision {
    let mut notes = Vec::new();
    let translated = ctx.report.os.translated;
    if ctx.report.memory.total_bytes <= 8 * GIB + SLACK {
        let mut d = Decision::fast_only(
            MatrixRow::AppleSilicon8gb,
            UnavailableReason::DeviceMemorySmall,
        );
        notes.push(Note::new(
            NoteCode::EstimateOnly,
            Severity::Info,
            "8 GB Macs run the fast tier; the quality tier is not offered, an estimate is shown instead",
        ));
        if translated {
            notes.push(rosetta_note(false));
        }
        d.notes = notes;
        return d;
    }
    let (row, status, stack) = match ctx.os_major() {
        Some(m) if m >= 15 => (
            MatrixRow::AppleSiliconMacos15,
            MatrixRow::AppleSiliconMacos15.status(),
            Stack::Mps,
        ),
        Some(14) => {
            notes.push(Note::new(
                NoteCode::LegacyStack,
                Severity::Info,
                "macOS 14 uses torch 2.14 with MPS",
            ));
            (
                MatrixRow::AppleSiliconMacos14,
                MatrixRow::AppleSiliconMacos14.status(),
                Stack::MpsLegacy,
            )
        }
        Some(_) => {
            let mut d = Decision::fast_only(MatrixRow::Unlisted, UnavailableReason::MacosTooOld);
            d.status = SupportStatus::FastOnly;
            if translated {
                notes.push(rosetta_note(false));
            }
            d.notes = notes;
            return d;
        }
        None => {
            notes.push(Note::new(
                NoteCode::OsVersionUnknown,
                Severity::Warning,
                "The macOS version could not be read; the current MPS stack is tried after its self-test",
            ));
            (MatrixRow::Unlisted, SupportStatus::Experimental, Stack::Mps)
        }
    };
    if translated {
        notes.push(rosetta_note(true));
        return Decision {
            row,
            status,
            quality: QualityTier::Unavailable {
                reason: UnavailableReason::RosettaTranslated,
            },
            notes,
        };
    }
    offer_sized(ctx, gpu, row, status, stack, Precision::Fp16, notes)
}

/// The note asking for the vendor's compute driver, for a GPU that is bound
/// to something else.
fn compute_driver_note(bound: Bound<'_>, required: &str) -> Note {
    let wanted = if required == "nvidia" {
        "NVIDIA's driver"
    } else {
        "the amdgpu driver"
    };
    let message = match bound {
        Bound::Nothing => format!("No driver is bound to this GPU; the quality tier needs {wanted}"),
        Bound::Other("nouveau") => {
            "This GPU uses the open-source nouveau driver; install NVIDIA's driver to enable the quality tier"
                .to_owned()
        }
        Bound::Other(m) => {
            format!("This GPU is bound to the {m} driver; the quality tier needs {wanted}")
        }
    };
    let note = Note::new(
        NoteCode::ComputeDriverNotLoaded,
        Severity::ActionRequired,
        message,
    )
    .arg("required", &required);
    match bound {
        Bound::Other(m) => note.arg("kernel_module", &m),
        Bound::Nothing => note,
    }
}

/// An NVIDIA GPU whose compute capability could not be read. Why decides
/// what the user must do, and the reason says so.
fn nvidia_unknown_cc(ctx: &Ctx<'_>, gpu: &GpuInfo) -> Decision {
    let (reason, note) = if ctx.nvidia_restart_pending() {
        (
            UnavailableReason::DriverRestartRequired,
            Note::new(
                NoteCode::DriverRestartRequired,
                Severity::ActionRequired,
                "The NVIDIA driver was updated but the previous version is still loaded; restart the computer to finish the update. Until then neither CUDA nor NVIDIA's Vulkan driver works",
            ),
        )
    } else if let Some(bound) = ctx.foreign_driver(gpu, "nvidia") {
        (
            UnavailableReason::ComputeDriverMissing,
            compute_driver_note(bound, "nvidia"),
        )
    } else {
        (
            UnavailableReason::ComputeCapabilityUnknown,
            Note::new(
                NoteCode::NvmlUnavailable,
                Severity::Warning,
                "NVIDIA's management library (NVML) and nvidia-smi gave no compute capability for this GPU; reinstall the NVIDIA driver if the quality tier should be available",
            ),
        )
    };
    Decision {
        row: MatrixRow::Unlisted,
        status: SupportStatus::FastOnly,
        quality: QualityTier::Unavailable { reason },
        notes: vec![note],
    }
}

/// Whether the installed NVIDIA driver runs a stack built against CUDA
/// `cuda_major`.x: its branch must be `min_branch` or newer, and so must the
/// CUDA version it supports, when NVML reported one.
enum DriverCheck {
    Ok,
    TooOld,
    Unknown,
}

fn nvidia_driver_check(gpu: &GpuInfo, min_branch: u32, cuda_major: u32) -> DriverCheck {
    let branch = gpu.driver.version.as_deref().and_then(nvidia_driver_major);
    let cuda = gpu.driver.cuda_driver_version;
    if branch.is_some_and(|b| b < min_branch) || cuda.is_some_and(|c| c.major < cuda_major) {
        DriverCheck::TooOld
    } else if branch.is_none() && cuda.is_none() {
        DriverCheck::Unknown
    } else {
        DriverCheck::Ok
    }
}

/// Gate a CUDA stack on the driver. Returns `true`, after a note asking for
/// the update, when the driver must be updated first; an unknown version
/// only adds a warning.
fn nvidia_driver_too_old(
    gpu: &GpuInfo,
    stack: Stack,
    min_branch: u32,
    cuda_major: u32,
    notes: &mut Vec<Note>,
) -> bool {
    match nvidia_driver_check(gpu, min_branch, cuda_major) {
        DriverCheck::TooOld => {
            let installed = gpu
                .driver
                .version
                .clone()
                .filter(|v| !v.trim().is_empty())
                .or_else(|| {
                    gpu.driver
                        .cuda_driver_version
                        .map(|c| format!("CUDA {}.{}", c.major, c.minor))
                })
                .unwrap_or_default();
            notes.push(
                Note::new(
                    NoteCode::DriverTooOld,
                    Severity::ActionRequired,
                    format!(
                        "Update the NVIDIA driver to {min_branch} or newer to enable the quality tier"
                    ),
                )
                .arg("installed", &installed)
                .arg("required", &min_branch),
            );
            true
        }
        DriverCheck::Unknown => {
            notes.push(Note::new(
                NoteCode::DriverVersionUnknown,
                Severity::Warning,
                format!(
                    "The NVIDIA driver version could not be read; the {stack} stack needs {min_branch} or newer"
                ),
            ));
            false
        }
        DriverCheck::Ok => false,
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "the NVIDIA rows read top to bottom like the matrix"
)]
fn nvidia(ctx: &Ctx<'_>, gpu: &GpuInfo) -> Decision {
    let details = gpu.nvidia.as_ref();
    let Some(cc) = details.and_then(|d| d.compute_capability) else {
        return nvidia_unknown_cc(ctx, gpu);
    };
    let mut notes = Vec::new();
    if ctx.os() == OsFamily::Windows {
        notes.push(Note::new(
            NoteCode::NvidiaSysmemFallback,
            Severity::Info,
            "The Windows NVIDIA driver can spill to system memory instead of failing; Kinolift detects and reports it",
        ));
    }
    let v = (cc.major, cc.minor);
    if v < (5, 0) {
        return Decision::fast_only(
            MatrixRow::NvidiaKeplerOrOlder,
            UnavailableReason::ArchitectureTooOld,
        );
    }
    if v < (7, 5) {
        let row = MatrixRow::NvidiaCc50To70;
        notes.push(Note::new(
            NoteCode::LegacyStack,
            Severity::Info,
            "This GPU uses torch 2.14.1 built against CUDA 12.6",
        ));
        let precision = if cc.major < 6 {
            Precision::Fp32
        } else {
            Precision::Fp16
        };
        if nvidia_driver_too_old(
            gpu,
            Stack::Cu126Legacy,
            NVIDIA_CU126_MIN_DRIVER,
            12,
            &mut notes,
        ) {
            return Decision {
                row,
                status: row.status(),
                quality: QualityTier::Unavailable {
                    reason: UnavailableReason::DriverTooOld,
                },
                notes,
            };
        }
        return offer_sized(
            ctx,
            gpu,
            row,
            row.status(),
            Stack::Cu126Legacy,
            precision,
            notes,
        );
    }
    let newer = v > (12, 0);
    let row = if newer {
        MatrixRow::NvidiaNewerCc
    } else {
        MatrixRow::NvidiaCc75To120
    };
    let precision = if details.is_some_and(|d| d.turing_without_tensor_cores) {
        notes.push(Note::new(
            NoteCode::Gtx16Fp32,
            Severity::Info,
            "GTX 16 series: fp16 is unreliable on these chips, so fp32 is used",
        ));
        Precision::Fp32
    } else if cc.major == 7 {
        notes.push(Note::new(
            NoteCode::TuringFp16,
            Severity::Info,
            "Turing has no bf16; fp16 is used",
        ));
        Precision::Fp16
    } else {
        Precision::Bf16
    };
    if newer {
        notes.push(
            Note::new(
                NoteCode::SelfTestRequired,
                Severity::Warning,
                "This compute capability is newer than any tested; the newest stack is used if its self-test passes",
            )
            .arg("compute_capability", &cc),
        );
    }
    if v >= (8, 0) {
        notes.push(Note::new(
            NoteCode::FlashvsrEligible,
            Severity::Info,
            "The experimental FlashVSR tier can be enabled for this GPU",
        ));
    }
    if nvidia_driver_too_old(gpu, Stack::Cu13, NVIDIA_CU13_MIN_DRIVER, 13, &mut notes) {
        return Decision {
            row,
            status: row.status(),
            quality: QualityTier::Unavailable {
                reason: UnavailableReason::DriverTooOld,
            },
            notes,
        };
    }
    offer_sized(ctx, gpu, row, row.status(), Stack::Cu13, precision, notes)
}

#[allow(
    clippy::too_many_lines,
    reason = "the AMD rows read top to bottom like the matrix"
)]
fn amd(ctx: &Ctx<'_>, gpu: &GpuInfo) -> Decision {
    let details = gpu.amd.as_ref();
    let family = details.map_or(AmdFamily::Unknown, |d| d.family);
    let apu = details.is_some_and(|d| d.apu) || gpu.kind == GpuKind::Integrated;
    let rdna34 = matches!(
        family,
        AmdFamily::Rdna3 | AmdFamily::Rdna3_5 | AmdFamily::Rdna4
    );
    let rdna12 = matches!(family, AmdFamily::Rdna1 | AmdFamily::Rdna2);
    let precision = if rdna12 {
        Precision::Fp16
    } else {
        Precision::Bf16
    };
    match family {
        AmdFamily::Gcn | AmdFamily::Polaris | AmdFamily::Vega => {
            return Decision::fast_only(
                MatrixRow::AmdGcnPolaris,
                UnavailableReason::ArchitectureTooOld,
            );
        }
        AmdFamily::Unknown => {
            let mut d =
                Decision::fast_only(MatrixRow::Unlisted, UnavailableReason::UnknownArchitecture);
            d.status = SupportStatus::FastOnly;
            return d;
        }
        _ => {}
    }
    let unlisted_note = || {
        Note::new(
            NoteCode::ArchitectureUnlisted,
            Severity::Warning,
            "This GPU is not in the support matrix; the stack is used if its self-test passes",
        )
    };
    match ctx.os() {
        OsFamily::Linux => {
            let (row, status, mut notes) = if rdna34 {
                (
                    MatrixRow::AmdRdna3To4Linux,
                    SupportStatus::Supported,
                    Vec::new(),
                )
            } else if rdna12 {
                (
                    MatrixRow::AmdRdna1To2Linux,
                    SupportStatus::Experimental,
                    Vec::new(),
                )
            } else {
                // CDNA accelerators.
                (
                    MatrixRow::Unlisted,
                    SupportStatus::Experimental,
                    vec![unlisted_note()],
                )
            };
            if let Some((reason, note)) = rocm_linux_blocker(ctx, gpu) {
                notes.push(note);
                return Decision {
                    row,
                    status,
                    quality: QualityTier::Unavailable { reason },
                    notes,
                };
            }
            offer_sized(ctx, gpu, row, status, Stack::RocmLinux, precision, notes)
        }
        OsFamily::Windows => {
            if rdna34 && !apu {
                if ctx.report.os.is_windows_11_or_later() {
                    offer_sized(
                        ctx,
                        gpu,
                        MatrixRow::AmdRdna3To4Windows11,
                        SupportStatus::Beta,
                        Stack::RocmWin,
                        precision,
                        Vec::new(),
                    )
                } else {
                    let note = Note::new(
                        NoteCode::WindowsVersionUnverified,
                        Severity::Warning,
                        "TheRock torch is verified on Windows 11; on this Windows version it is experimental",
                    )
                    .arg("build", &ctx.report.os.build.map_or_else(|| "unknown".to_owned(), |b| b.to_string()));
                    offer_sized(
                        ctx,
                        gpu,
                        MatrixRow::Unlisted,
                        SupportStatus::Experimental,
                        Stack::RocmWin,
                        precision,
                        vec![note],
                    )
                }
            } else if rdna12 || (apu && rdna34) {
                offer_sized(
                    ctx,
                    gpu,
                    MatrixRow::AmdRdna1To2OrApuWindows,
                    SupportStatus::Experimental,
                    Stack::RocmWin,
                    precision,
                    Vec::new(),
                )
            } else {
                Decision::fast_only(MatrixRow::Unlisted, UnavailableReason::UnsupportedPlatform)
                    .with_status(SupportStatus::FastOnly)
            }
        }
        _ => Decision::fast_only(MatrixRow::Unlisted, UnavailableReason::UnsupportedPlatform)
            .with_status(SupportStatus::FastOnly),
    }
}

/// What keeps `ROCm` from this GPU on Linux, if anything: the GPU must be
/// driven by amdgpu, and this user must be able to open `/dev/kfd`.
fn rocm_linux_blocker(ctx: &Ctx<'_>, gpu: &GpuInfo) -> Option<(UnavailableReason, Note)> {
    if let Some(bound) = ctx.foreign_driver(gpu, "amdgpu") {
        return Some((
            UnavailableReason::ComputeDriverMissing,
            compute_driver_note(bound, "amdgpu"),
        ));
    }
    match gpu.amd.as_ref().map_or(KfdAccess::Unknown, |a| a.kfd_access) {
        KfdAccess::Denied => Some((
            UnavailableReason::GpuAccessDenied,
            Note::new(
                NoteCode::RocmAccessDenied,
                Severity::ActionRequired,
                "This user may not open /dev/kfd, which ROCm needs: add the user to the render group (on some distributions also video), then log out and back in",
            )
            .arg("device", &"/dev/kfd")
            .arg("groups", &"render,video"),
        )),
        KfdAccess::Missing => Some((
            UnavailableReason::ComputeDriverMissing,
            Note::new(
                NoteCode::RocmDeviceMissing,
                Severity::ActionRequired,
                "ROCm needs /dev/kfd, which does not exist here: the amdgpu driver runs without compute support, or Kinolift runs in a container that was not given /dev/kfd and /dev/dri",
            )
            .arg("device", &"/dev/kfd"),
        )),
        KfdAccess::Granted | KfdAccess::Unknown => None,
    }
}

impl Decision {
    fn with_status(mut self, s: SupportStatus) -> Self {
        self.status = s;
        self
    }
}

fn intel(ctx: &Ctx<'_>, gpu: &GpuInfo) -> Decision {
    let details = gpu.intel.as_ref();
    let family = details.map_or(IntelFamily::Unknown, |d| d.family);
    let listed = details.is_some_and(|d| d.xpu_listed);
    let precision = if details.and_then(|d| d.xmx).unwrap_or(false) {
        Precision::Bf16
    } else {
        Precision::Fp16
    };
    if !matches!(ctx.os(), OsFamily::Linux | OsFamily::Windows) {
        return Decision::fast_only(MatrixRow::Unlisted, UnavailableReason::UnsupportedPlatform)
            .with_status(SupportStatus::FastOnly);
    }
    match family {
        IntelFamily::ArcBattlemage
        | IntelFamily::XeLpgMeteorLake
        | IntelFamily::ArrowLake
        | IntelFamily::LunarLake
        | IntelFamily::PantherLake
        | IntelFamily::WildcatLake
        | IntelFamily::NovaLake => {
            let row = MatrixRow::IntelArcBOrCoreUltra;
            if listed {
                offer_sized(
                    ctx,
                    gpu,
                    row,
                    SupportStatus::Supported,
                    Stack::Xpu,
                    precision,
                    Vec::new(),
                )
            } else {
                let note = Note::new(
                    NoteCode::XpuUnlistedVariant,
                    Severity::Warning,
                    "PyTorch does not list this variant for XPU; it is used if its self-test passes",
                )
                .arg("platform", &details.and_then(|d| d.platform.clone()).unwrap_or_default());
                offer_sized(
                    ctx,
                    gpu,
                    row,
                    SupportStatus::Experimental,
                    Stack::Xpu,
                    precision,
                    vec![note],
                )
            }
        }
        IntelFamily::ArcAlchemist => offer_sized(
            ctx,
            gpu,
            MatrixRow::IntelArcA,
            SupportStatus::Experimental,
            Stack::Xpu,
            precision,
            Vec::new(),
        ),
        IntelFamily::DataCenter => {
            if ctx.os() == OsFamily::Linux {
                let note = Note::new(
                    NoteCode::ArchitectureUnlisted,
                    Severity::Warning,
                    "Intel data-centre GPUs are not in the support matrix; XPU is used if its self-test passes",
                );
                offer_sized(
                    ctx,
                    gpu,
                    MatrixRow::Unlisted,
                    SupportStatus::Experimental,
                    Stack::Xpu,
                    precision,
                    vec![note],
                )
            } else {
                Decision::fast_only(MatrixRow::Unlisted, UnavailableReason::UnsupportedPlatform)
                    .with_status(SupportStatus::FastOnly)
            }
        }
        IntelFamily::XeLegacy | IntelFamily::PreXe => Decision::fast_only(
            MatrixRow::IntelXeOrUhd,
            UnavailableReason::ArchitectureTooOld,
        ),
        IntelFamily::Unknown => {
            Decision::fast_only(MatrixRow::Unlisted, UnavailableReason::UnknownArchitecture)
                .with_status(SupportStatus::FastOnly)
        }
    }
}

fn decide_gpu(ctx: &Ctx<'_>, gpu: &GpuInfo) -> Decision {
    match gpu.kind {
        GpuKind::Software => {
            return Decision::fast_only(
                MatrixRow::SoftwareRenderer,
                UnavailableReason::SoftwareRenderer,
            );
        }
        GpuKind::Virtual => {
            return Decision::fast_only(MatrixRow::CpuOnlyOrVm, UnavailableReason::VirtualGpu)
                .with_status(SupportStatus::FastOnly);
        }
        _ => {}
    }
    let os = ctx.os();
    if os == OsFamily::Macos
        && (gpu.vendor != GpuVendor::Apple || ctx.report.os.machine_arch != Arch::Aarch64)
    {
        return Decision::fast_only(MatrixRow::IntelMac, UnavailableReason::IntelMac);
    }
    if os == OsFamily::Windows && ctx.report.os.machine_arch == Arch::Aarch64 {
        return Decision::fast_only(MatrixRow::WindowsOnArm, UnavailableReason::WindowsOnArm);
    }
    match gpu.vendor {
        GpuVendor::Apple => apple(ctx, gpu),
        GpuVendor::Nvidia => nvidia(ctx, gpu),
        GpuVendor::Amd => amd(ctx, gpu),
        GpuVendor::Intel => intel(ctx, gpu),
        GpuVendor::MicrosoftSoftware => Decision::fast_only(
            MatrixRow::SoftwareRenderer,
            UnavailableReason::SoftwareRenderer,
        ),
        GpuVendor::Qualcomm | GpuVendor::Arm | GpuVendor::Other => {
            Decision::fast_only(MatrixRow::Unlisted, UnavailableReason::UnsupportedVendor)
                .with_status(SupportStatus::FastOnly)
        }
    }
}

fn fast_for_gpu(ctx: &Ctx<'_>, gpu: &GpuInfo, row: MatrixRow, notes: &mut Vec<Note>) -> FastTier {
    let vm_or_software = matches!(row, MatrixRow::CpuOnlyOrVm | MatrixRow::SoftwareRenderer);
    if let Some(v) = gpu
        .vulkan
        .as_ref()
        .filter(|_| gpu.vulkan_usable() && !vm_or_software)
    {
        let translated = v
            .driver_id
            .is_some_and(super::report::VulkanDriverId::is_layered)
            && !matches!(
                v.driver_id,
                Some(VulkanDriverId::MOLTENVK | VulkanDriverId::MESA_KOSMICKRISP)
            );
        let status = if translated {
            notes.push(
                Note::new(
                    NoteCode::VulkanLayeredDriver,
                    Severity::Warning,
                    "Vulkan runs through a translation layer on this GPU; the fast tier may be slow or unstable",
                )
                .arg("driver", &v.driver_name.clone().unwrap_or_else(|| v.name.clone())),
            );
            SupportStatus::Experimental
        } else {
            SupportStatus::Supported
        };
        return FastTier {
            backend: FastBackend::NcnnVulkan {
                vulkan_index: v.index,
            },
            status,
        };
    }
    if !vm_or_software {
        if ctx.vulkan_skipped() {
            notes.push(Note::new(
                NoteCode::VulkanNotProbed,
                Severity::Info,
                "Vulkan was not probed (quick mode); run a full probe to enable the GPU fast tier",
            ));
        } else {
            notes.push(no_vulkan_note(ctx, gpu));
        }
    }
    FastTier {
        backend: FastBackend::NcnnCpu,
        status: SupportStatus::LastResort,
    }
}

/// The fast tier found no Vulkan device for `gpu`: why, as far as the
/// report tells, and what to do about it.
fn no_vulkan_note(ctx: &Ctx<'_>, gpu: &GpuInfo) -> Note {
    if ctx.warned(&[SourceKind::Vulkan], WarningCode::TooManyVulkanDevices) {
        return Note::new(
            NoteCode::NoVulkan,
            Severity::ActionRequired,
            format!(
                "Vulkan lists more than {NCNN_MAX_GPU_COUNT} devices on this computer, and the fast tier's engine (ncnn) does not start with that many, so the fast tier runs on the CPU; naming one driver's ICD manifest in VK_ICD_FILENAMES limits the list to that driver's devices"
            ),
        )
        .arg("cause", &"too_many_vulkan_devices");
    }
    if gpu.vendor == GpuVendor::Nvidia && ctx.nvidia_restart_pending() {
        return Note::new(
            NoteCode::NoVulkan,
            Severity::ActionRequired,
            "NVIDIA's Vulkan driver does not work until the computer is restarted to finish the driver update; until then the fast tier runs on the CPU",
        )
        .arg("cause", &"driver_restart_required");
    }
    Note::new(
        NoteCode::NoVulkan,
        Severity::Warning,
        "No usable Vulkan driver was found for this GPU; the fast tier runs on the CPU",
    )
}

fn cpu_entry(ctx: &Ctx<'_>) -> DeviceRecommendation {
    let ram = ctx.ram();
    let mut notes = Vec::new();
    if ctx
        .report
        .memory
        .cgroup_limit_bytes
        .is_some_and(|l| l > 0 && l < ctx.report.memory.total_bytes)
    {
        notes.push(
            Note::new(
                NoteCode::CgroupLimited,
                Severity::Info,
                "A container memory limit below physical RAM applies",
            )
            .arg("limit_gib", &format!("{:.1}", gib(ram))),
        );
    }
    let weights = if ram >= at_least(32) {
        Some(Weights::Fp16)
    } else if ram >= at_least(16) {
        Some(Weights::Quantised)
    } else {
        None
    };
    // torch has no macOS Intel builds any more, so an Intel process on macOS
    // (an Intel Mac, or the Intel build under Rosetta 2) has no CPU stack
    // either.
    let intel_macos = ctx.os() == OsFamily::Macos
        && matches!(ctx.report.os.process_arch, Arch::X86_64 | Arch::X86);
    let quality = match weights {
        _ if intel_macos => QualityTier::Unavailable {
            reason: if ctx.report.os.translated {
                UnavailableReason::RosettaTranslated
            } else {
                UnavailableReason::IntelMac
            },
        },
        Some(weights) => {
            notes.push(Note::new(
                NoteCode::CpuOptIn,
                Severity::Info,
                "The quality tier can run on the CPU after you accept a time estimate; it is very slow",
            ));
            QualityTier::Offered(QualityOffer {
                stack: Stack::Cpu,
                precision: Precision::Fp32,
                status: SupportStatus::LastResort,
                max_model: ModelSize::B3,
                weights,
                opt_in: true,
                requires_self_test: false,
                sizing_memory_bytes: Some(ram),
            })
        }
        None => QualityTier::Unavailable {
            reason: UnavailableReason::RamTooSmall,
        },
    };
    DeviceRecommendation {
        device: DeviceTarget::Cpu {
            name: ctx.report.cpu.brand.clone(),
        },
        row: MatrixRow::CpuOnlyOrVm,
        status: SupportStatus::LastResort,
        fast: FastTier {
            backend: FastBackend::NcnnCpu,
            status: SupportStatus::LastResort,
        },
        quality,
        notes,
    }
}

fn status_rank(s: SupportStatus) -> u8 {
    match s {
        SupportStatus::Supported => 0,
        SupportStatus::Beta => 1,
        SupportStatus::Experimental => 2,
        SupportStatus::FastOnly => 3,
        SupportStatus::LastResort => 4,
    }
}

fn kind_rank(k: GpuKind) -> u8 {
    match k {
        GpuKind::Discrete => 0,
        GpuKind::Unified => 1,
        GpuKind::Integrated => 2,
        GpuKind::Unknown => 3,
        GpuKind::Virtual => 4,
        GpuKind::Software => 5,
    }
}

/// Recommend tiers for every device. Never panics, for any report.
pub fn recommend(report: &HardwareReport) -> Recommendation {
    let ctx = Ctx { report };
    let mut devices: Vec<DeviceRecommendation> = Vec::with_capacity(report.gpus.len() + 1);
    for (i, gpu) in report.gpus.iter().enumerate() {
        let d = decide_gpu(&ctx, gpu);
        let mut notes = d.notes;
        let fast = fast_for_gpu(&ctx, gpu, d.row, &mut notes);
        notes.sort_by_key(|n| (std::cmp::Reverse(n.severity), n.code));
        devices.push(DeviceRecommendation {
            device: DeviceTarget::Gpu {
                gpu_index: i,
                name: gpu.name.clone(),
            },
            row: d.row,
            status: d.status,
            fast,
            quality: d.quality,
            notes,
        });
    }
    devices.push(cpu_entry(&ctx));
    let cpu_index = devices.len() - 1;

    let gpu_of = |d: &DeviceRecommendation| match d.device {
        DeviceTarget::Gpu { gpu_index, .. } => report.gpus.get(gpu_index),
        DeviceTarget::Cpu { .. } => None,
    };
    let kind_of = |d: &DeviceRecommendation| gpu_of(d).map_or(GpuKind::Unknown, |g| g.kind);

    // Best quality offer that needs no opt-in: the best-supported device,
    // then dedicated memory before shared memory (a discrete GPU runs the
    // diffusion model many times faster than an iGPU that can merely
    // address more RAM, so a hybrid laptop's dGPU wins even when the iGPU
    // could hold larger weights), then the largest model and weights.
    let quality_default = devices
        .iter()
        .enumerate()
        .filter_map(|(i, d)| d.quality.offer().filter(|o| !o.opt_in).map(|o| (i, d, o)))
        .min_by_key(|(i, d, o)| {
            (
                status_rank(o.status),
                kind_rank(kind_of(d)),
                std::cmp::Reverse(o.max_model),
                std::cmp::Reverse(o.weights),
                std::cmp::Reverse(o.sizing_memory_bytes.unwrap_or(0)),
                *i,
            )
        })
        .map(|(i, _, _)| i);

    let fast_default = devices
        .iter()
        .enumerate()
        .filter(|(_, d)| matches!(d.fast.backend, FastBackend::NcnnVulkan { .. }))
        .min_by_key(|(i, d)| {
            let preferred = quality_default != Some(*i);
            let mem = gpu_of(d).map_or(0, |g| {
                g.memory
                    .dedicated_bytes
                    .or(g.memory.recommended_working_set_bytes)
                    .or(g.memory.shared_bytes)
                    .unwrap_or(0)
            });
            (
                preferred,
                status_rank(d.fast.status),
                kind_rank(kind_of(d)),
                std::cmp::Reverse(mem),
                *i,
            )
        })
        .map_or(cpu_index, |(i, _)| i);

    let primary = quality_default.unwrap_or(fast_default);

    let mut notes = Vec::new();
    if report
        .gpus
        .iter()
        .any(|g| g.match_confidence == MatchConfidence::Ambiguous)
    {
        notes.push(Note::new(
            NoteCode::AmbiguousDeviceMatch,
            Severity::Warning,
            "Several identical GPUs were matched across APIs in enumeration order; pick the device explicitly if results look wrong",
        ));
    }
    Recommendation {
        schema_version: RECOMMENDATION_SCHEMA_VERSION,
        devices,
        primary,
        fast_default,
        quality_default,
        notes,
    }
}

/// Convenience for callers holding only a compute capability (for
/// example `stacks.json` tooling): the stack the matrix assigns.
pub fn nvidia_stack_for(cc: ComputeCapability) -> Option<Stack> {
    let v = (cc.major, cc.minor);
    if v < (5, 0) {
        None
    } else if v < (7, 5) {
        Some(Stack::Cu126Legacy)
    } else {
        Some(Stack::Cu13)
    }
}
