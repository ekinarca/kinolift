//! The process-wide Vulkan instance and GPU enumeration.
//!
//! ncnn keeps one global `VkInstance` (and one `VulkanDevice` per GPU) for the whole process. It
//! creates it lazily from many entry points with whatever driver its search finds first, and
//! destroying it while any network still uses a device is undefined behaviour. [`GpuInstance`]
//! turns that global into a reference-counted guard:
//!
//! - the first [`GpuInstance::new`] loads the driver and creates the instance;
//! - clones and later calls share it (asking for a *different* driver while it is alive is an
//!   [`Error::InstanceConflict`], never a silent switch);
//! - every Vulkan [`crate::Net`] holds a clone, so the instance outlives all networks;
//! - dropping the last guard destroys the instance, which is also how a lost device is
//!   recovered: drop everything, create a new instance.
//!
//! Nothing in this crate calls into ncnn's GPU functions without holding a guard, so ncnn's lazy
//! creation path is never taken.
//!
//! ## Choosing the Vulkan driver
//!
//! ncnn is built with `NCNN_SIMPLEVK`: no Vulkan SDK at build time, the driver is `dlopen`ed at
//! run time. [`VulkanDriver`] decides which file. On macOS there is no system Vulkan; Kinolift
//! ships `MoltenVK` next to the executable (or in an app bundle's `Contents/Frameworks`), where
//! [`VulkanDriver::Auto`] finds it. Development builds use `tools/moltenvk/fetch.sh` and point
//! [`KINOLIFT_VULKAN_DRIVER`](DRIVER_ENV) at the dylib it prints.
//!
//! An explicit driver is exactly that driver: it is loaded and checked before ncnn sees it, a
//! failure is reported as [`Error::DriverLoad`] with the operating system's reason, and nothing
//! else is tried in its place (Kinolift's ncnn patch 0003 removed ncnn's silent fallback to
//! whatever else is installed).
//!
//! ## Choosing the device
//!
//! [`GpuInstance::preferred_device`] picks a hardware GPU (discrete, then integrated, then
//! virtual) and never a software rasteriser (`lavapipe`, `llvmpipe`, `SwiftShader`), which runs
//! ncnn's shaders on the CPU far slower than ncnn's own CPU path. `None` means "use the CPU".

#![allow(unsafe_code, reason = "FFI to ncnn's GPU instance and device queries")]

use std::ffi::{CString, OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

use kinolift_ncnn_sys as sys;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::native_log::DeferLogs;

/// Environment variable naming the Vulkan driver (`libMoltenVK.dylib`, `vulkan-1.dll`, an ICD
/// library, ...) that [`VulkanDriver::Auto`] loads. Read by this crate, not by ncnn.
pub const DRIVER_ENV: &str = "KINOLIFT_VULKAN_DRIVER";

/// Which Vulkan driver ncnn loads.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "path")]
pub enum VulkanDriver {
    /// Kinolift's search for a driver it can trust.
    ///
    /// kinolift-fast resolves it (its `FastUpscaler` whenever the GPU may be used, and
    /// `kinolift_fast::locate_vulkan_driver` for everyone else), loading only a driver that
    /// passes its checks:
    ///
    /// 1. [`DRIVER_ENV`], if set, is the only driver considered, and must be an absolute path;
    /// 2. on macOS, `libMoltenVK.dylib` next to the executable (symbolic links resolved: never
    ///    beside a link to it), then in `Contents/Frameworks`
    ///    only inside an `.app` bundle, or in `<prefix>/lib` only for an executable in
    ///    `<prefix>/bin`; then (debug builds) the source tree's `third_party/moltenvk`, then the
    ///    Vulkan SDK's and Homebrew's `lib` directories. A candidate that lies in a directory
    ///    every user can write to must belong to root, the current user or the executable's
    ///    owner;
    /// 3. on Windows, `vulkan-1.dll` next to the executable (symbolic links resolved), then in
    ///    the system directory;
    /// 4. on Linux and the other Unix systems, the system's Vulkan loader ([`Self::System`]).
    ///
    /// [`GpuInstance::new`] given `Auto` itself applies rule 1 (a relative value is
    /// [`Error::RelativeDriverEnv`]) and, on macOS, the places of rule 2 that belong to the
    /// executable's own install, without the ownership rule; anything else is left to ncnn's own
    /// search, [`Self::System`].
    #[default]
    Auto,
    /// ncnn's own search only (as Kinolift's patch 0003 leaves it): the driver named by the ICD
    /// manifest in `VK_ICD_FILENAMES` (else `VK_DRIVER_FILES`), else by `NCNN_VULKAN_DRIVER`; when
    /// there is none, or it fails to load, the system loader (`libvulkan.so`, then
    /// `libvulkan.so.1`; `vulkan-1.dll`; on Apple `libvulkan.1.dylib` in `/usr/local/lib`, then
    /// `/opt/homebrew/lib`, where the file exists), then well-known drivers (on Apple
    /// `libMoltenVK.dylib` and `libvulkan_kosmickrisp.dylib` in those two directories, where the
    /// file exists), then `momoten` (not on Apple).
    ///
    /// On Windows the loader and `momoten` are opened by their bare names, `vulkan-1.dll` and
    /// `momoten.dll`, which Windows also looks for in the current directory: on a machine
    /// without a Vulkan loader installed, a library planted next to the videos being processed
    /// would be loaded. Where the current directory is not trusted, name the driver with
    /// [`Self::Path`] (kinolift-fast's search does).
    System,
    /// Exactly this file (it must exist). It is loaded and checked for a Vulkan entry point
    /// before ncnn sees it; if that fails the instance is not created ([`Error::DriverLoad`]) and
    /// no other driver is tried.
    Path(PathBuf),
}

impl VulkanDriver {
    /// The path handed to `ncnn::create_gpu_instance`, or `None` for ncnn's default search.
    ///
    /// # Errors
    ///
    /// - [`Error::DriverNotFound`] when an explicit path (or [`DRIVER_ENV`]) names a missing
    ///   file;
    /// - [`Error::RelativeDriverEnv`] when [`DRIVER_ENV`] holds a relative path.
    pub fn resolve(&self) -> Result<Option<PathBuf>> {
        // The file itself, never a link to it: a driver beside a link is not part of the
        // install. (Only macOS reads it, where canonical paths are plain.)
        let exe = std::env::current_exe()
            .ok()
            .map(|exe| exe.canonicalize().unwrap_or(exe));
        self.resolve_with(std::env::var_os(DRIVER_ENV), exe.as_deref(), &|p: &Path| {
            p.is_file()
        })
    }

    /// [`Self::resolve`] with its environment injected, for tests.
    fn resolve_with(
        &self,
        env: Option<OsString>,
        exe: Option<&Path>,
        is_file: &dyn Fn(&Path) -> bool,
    ) -> Result<Option<PathBuf>> {
        let explicit = |path: PathBuf| {
            if is_file(&path) {
                Ok(Some(path))
            } else {
                Err(Error::DriverNotFound { path })
            }
        };
        match self {
            Self::System => Ok(None),
            Self::Path(path) => explicit(path.clone()),
            Self::Auto => {
                if let Some(env) = env.filter(|v| !v.is_empty()) {
                    let path = PathBuf::from(env);
                    if !path.is_absolute() {
                        return Err(Error::RelativeDriverEnv { value: path });
                    }
                    return explicit(path);
                }
                // A relative directory would be looked up in the current one.
                if cfg!(target_os = "macos")
                    && let Some(dir) = exe.and_then(Path::parent).filter(|d| d.is_absolute())
                    && let Some(found) = bundled_moltenvk(dir).into_iter().find(|c| is_file(c))
                {
                    return Ok(Some(found));
                }
                Ok(None)
            }
        }
    }
}

/// Where an executable in `dir` keeps the `MoltenVK` it ships, in the order
/// [`VulkanDriver::Auto`] tries them: next to it; then in `Contents/Frameworks` when `dir` is an
/// app bundle's `Contents/MacOS`, or in `<prefix>/lib` when `dir` is `<prefix>/bin`. A
/// `Frameworks` or `lib` directory beside any other folder, such as the folder a release archive
/// was unpacked in, does not belong to the executable's install and is not searched.
fn bundled_moltenvk(dir: &Path) -> Vec<PathBuf> {
    const MOLTENVK: &str = "libMoltenVK.dylib";
    let mut places = vec![dir.join(MOLTENVK)];
    if let Some(up) = dir.parent() {
        let name = dir.file_name();
        let in_app_bundle = name == Some(OsStr::new("MacOS"))
            && up.file_name() == Some(OsStr::new("Contents"))
            && up
                .parent()
                .and_then(Path::extension)
                .is_some_and(|e| e.eq_ignore_ascii_case("app"));
        if in_app_bundle {
            places.push(up.join("Frameworks").join(MOLTENVK));
        } else if name == Some(OsStr::new("bin")) {
            places.push(up.join("lib").join(MOLTENVK));
        }
    }
    places
}

/// How to create the GPU instance.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuConfig {
    /// Which Vulkan driver to load.
    pub driver: VulkanDriver,
}

/// Physical device category, as Vulkan reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceType {
    /// A separate GPU with its own memory.
    Discrete,
    /// A GPU sharing memory with the CPU (Apple Silicon, iGPUs, APUs).
    Integrated,
    /// A GPU exposed by a hypervisor.
    Virtual,
    /// A software rasteriser (`lavapipe`, `SwiftShader`).
    Cpu,
    /// Anything else.
    Other,
}

impl DeviceType {
    fn from_ncnn(code: i32) -> Self {
        // ncnn GpuInfo::type(): 0 discrete, 1 integrated, 2 virtual, 3 cpu (gpu.h).
        match code {
            0 => Self::Discrete,
            1 => Self::Integrated,
            2 => Self::Virtual,
            3 => Self::Cpu,
            _ => Self::Other,
        }
    }
}

/// GPU vendor from the PCI vendor id (or Khronos `VkVendorId` for vendors without one).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Vendor {
    /// 0x1002
    Amd,
    /// 0x10DE
    Nvidia,
    /// 0x8086
    Intel,
    /// 0x106B
    Apple,
    /// 0x13B5
    Arm,
    /// 0x5143
    Qualcomm,
    /// 0x1010
    Imagination,
    /// 0x14E4
    Broadcom,
    /// 0x144D
    Samsung,
    /// 0x10005 (`VK_VENDOR_ID_MESA`: lavapipe, and other Mesa software drivers)
    Mesa,
    /// 0x1AE0 (`SwiftShader`)
    Google,
    /// 0x1414 (Microsoft, e.g. the Dozen/WARP stack)
    Microsoft,
    /// Not in the table.
    Unknown,
}

impl Vendor {
    /// Classify a Vulkan `vendorID`.
    ///
    /// Sources: PCI-SIG vendor ids as used in `VkPhysicalDeviceProperties::vendorID`, and the
    /// Khronos `VkVendorId` enum (`vulkan_core.h`, Vulkan-Headers main @ b32b336, header 372:
    /// `VK_VENDOR_ID_MESA = 0x10005`). ncnn's own vendor checks use the same ids
    /// (gpu.cpp: 0x5143 Qualcomm, 0x13b5 ARM, 0x1002 AMD, 0x106b Apple).
    pub fn from_id(id: u32) -> Self {
        match id {
            0x1002 => Self::Amd,
            0x10DE => Self::Nvidia,
            0x8086 => Self::Intel,
            0x106B => Self::Apple,
            0x13B5 => Self::Arm,
            0x5143 => Self::Qualcomm,
            0x1010 => Self::Imagination,
            0x14E4 => Self::Broadcom,
            0x144D => Self::Samsung,
            0x10005 => Self::Mesa,
            0x1AE0 => Self::Google,
            0x1414 => Self::Microsoft,
            _ => Self::Unknown,
        }
    }
}

/// The operating system whose driver produced a version number (Intel encodes it differently on
/// Windows).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverOs {
    /// Windows.
    Windows,
    /// Anything else.
    Other,
}

impl DriverOs {
    /// The OS this binary runs on.
    pub const fn current() -> Self {
        if cfg!(windows) {
            Self::Windows
        } else {
            Self::Other
        }
    }
}

/// Decode a Vulkan `apiVersion` (`VK_API_VERSION_MAJOR/MINOR/PATCH`) as `major.minor.patch`.
pub fn format_api_version(v: u32) -> String {
    format!("{}.{}.{}", (v >> 22) & 0x7F, (v >> 12) & 0x3FF, v & 0xFFF)
}

/// Decode a vendor-specific `driverVersion` the way the vendor's own tools print it.
///
/// The packing belongs to the *driver*, not to the hardware vendor: NVIDIA hardware also runs
/// Mesa's NVK, Intel hardware on Windows also runs Mesa's Dozen, and both use Mesa's standard
/// packing. So the `VkDriverId` decides whenever the device reports one, and the vendor id (plus
/// the OS, for Intel) is only the fallback for drivers without `VK_KHR_driver_properties`:
///
/// - NVIDIA proprietary (`VkDriverId` 4, or vendor 0x10DE without a driver id): 10.8.8.6 bits
///   (`major.minor.secondary.tertiary`), as decoded by Sascha Willems' Vulkan Hardware Capability
///   Viewer (`vulkanDeviceInfo.cpp`, `getDriverVersion`, master @ 14ea1bd).
/// - Intel proprietary Windows (`VkDriverId` 5, or vendor 0x8086 on Windows without a driver
///   id): `major = v >> 14`, `minor = v & 0x3FFF` (Intel's published driver version scheme,
///   printed as e.g. `101.6083`; same viewer, same function).
/// - `MoltenVK` (`VkDriverId` 14): plain decimal `major * 10000 + minor * 100 + patch`
///   (`MVK_VERSION`, `MoltenVK` v1.4.2 `MVKDevice.mm`: `_properties.driverVersion = MVK_VERSION`;
///   macro in `mvk_private_api.h`). Recorded live: 10402 on `MoltenVK` 1.4.2.
/// - Every other driver (AMD, all Mesa drivers including NVK, Dozen and `KosmicKrisp`, ARM,
///   Qualcomm, ...): the standard `VK_MAKE_VERSION` packing.
pub fn format_driver_version(
    vendor_id: u32,
    driver_id: Option<u32>,
    raw: u32,
    os: DriverOs,
) -> String {
    // VkDriverId values (vulkan_core.h, see `driver_id_name`).
    const NVIDIA_PROPRIETARY: u32 = 4;
    const INTEL_PROPRIETARY_WINDOWS: u32 = 5;
    const MOLTENVK: u32 = 14;
    enum Packing {
        Nvidia,
        IntelWindows,
        Decimal,
        Standard,
    }
    let packing = match driver_id {
        Some(NVIDIA_PROPRIETARY) => Packing::Nvidia,
        Some(INTEL_PROPRIETARY_WINDOWS) => Packing::IntelWindows,
        Some(MOLTENVK) => Packing::Decimal,
        Some(_) => Packing::Standard,
        None => match (Vendor::from_id(vendor_id), os) {
            (Vendor::Nvidia, _) => Packing::Nvidia,
            (Vendor::Intel, DriverOs::Windows) => Packing::IntelWindows,
            _ => Packing::Standard,
        },
    };
    match packing {
        Packing::Nvidia => format!(
            "{}.{}.{}.{}",
            (raw >> 22) & 0x3FF,
            (raw >> 14) & 0xFF,
            (raw >> 6) & 0xFF,
            raw & 0x3F
        ),
        Packing::IntelWindows => format!("{}.{}", raw >> 14, raw & 0x3FFF),
        Packing::Decimal => format!("{}.{}.{}", raw / 10_000, raw / 100 % 100, raw % 100),
        Packing::Standard => format!("{}.{}.{}", raw >> 22, (raw >> 12) & 0x3FF, raw & 0xFFF),
    }
}

/// Name of a `VkDriverId` (from `vulkan_core.h`, Vulkan-Headers main @ b32b336, header 372).
pub fn driver_id_name(id: u32) -> Option<&'static str> {
    const NAMES: [&str; 37] = [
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
        "ape_soft",
        "reserved_31",
        "apex",
        "nikki",
        "momoten",
        "aurora_borealis",
        "mesa_doraji",
        "mesa_etnavk",
    ];
    let index = usize::try_from(id).ok()?.checked_sub(1)?;
    NAMES.get(index).copied()
}

/// One Vulkan physical device as ncnn sees it.
#[allow(
    clippy::struct_excessive_bools,
    reason = "a flat record of independent Vulkan capability flags, serialised as-is"
)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDevice {
    /// ncnn device index (what [`crate::DeviceSelection::Vulkan`] takes).
    pub index: u32,
    /// `VkPhysicalDeviceProperties::deviceName`.
    pub name: String,
    /// PCI vendor id.
    pub vendor_id: u32,
    /// Vendor classified from [`Self::vendor_id`].
    pub vendor: Vendor,
    /// PCI device id (vendor-specific meaning).
    pub device_id: u32,
    /// Discrete, integrated, ...
    pub device_type: DeviceType,
    /// Vulkan API version the device supports, `major.minor.patch`.
    pub api_version: String,
    /// Raw `driverVersion`.
    pub driver_version_raw: u32,
    /// [`Self::driver_version_raw`] decoded per vendor.
    pub driver_version: String,
    /// `VkDriverId` when `VK_KHR_driver_properties` is present.
    pub driver_id: Option<u32>,
    /// `VkDriverId` name, e.g. `"moltenvk"`, `"nvidia_proprietary"`.
    pub driver_kind: Option<String>,
    /// `VkPhysicalDeviceDriverProperties::driverName`, e.g. `"MoltenVK"`.
    pub driver_name: String,
    /// Largest `DEVICE_LOCAL` heap, MiB (for unified memory this is system RAM shared with the
    /// CPU, not free memory).
    pub device_local_heap_mb: u64,
    /// `VK_EXT_memory_budget` is supported, so the heap budget is live rather than estimated.
    pub supports_memory_budget: bool,
    /// ncnn's current heap budget for this device, MiB (`VulkanDevice::get_heap_budget()`); only
    /// filled by [`GpuInstance::devices_with_budget`].
    pub heap_budget_mb: Option<u32>,
    /// Packed fp16 storage.
    pub fp16_packed: bool,
    /// fp16 storage buffers.
    pub fp16_storage: bool,
    /// fp16 arithmetic in shaders.
    pub fp16_arithmetic: bool,
    /// int8 storage buffers.
    pub int8_storage: bool,
    /// int8 arithmetic in shaders.
    pub int8_arithmetic: bool,
    /// bf16 storage buffers.
    pub bf16_storage: bool,
    /// Cooperative matrix (tensor core style) support.
    pub cooperative_matrix: bool,
    /// Compute queues ncnn can use.
    pub compute_queue_count: u32,
    /// Default subgroup size.
    pub subgroup_size: u32,
    /// `maxComputeWorkGroupInvocations`.
    pub max_workgroup_invocations: u32,
    /// ncnn's rough performance score (above 75 high end, below 10 low end).
    pub rough_score: u32,
    /// `pipelineCacheUUID` as 32 lowercase hex digits (keys an on-disk pipeline cache).
    pub pipeline_cache_uuid: String,
}

impl GpuDevice {
    /// Convert the shim's raw record. Pure, so recorded fixtures from other platforms can be
    /// tested anywhere.
    pub fn from_raw(raw: &sys::kl_gpu_info, os: DriverOs) -> Self {
        use std::fmt::Write as _;
        let uuid = raw
            .pipeline_cache_uuid
            .iter()
            .fold(String::with_capacity(32), |mut s, b| {
                let _ = write!(s, "{b:02x}");
                s
            });
        let driver_id = (raw.driver_id != 0).then_some(raw.driver_id);
        Self {
            index: u32::try_from(raw.device_index).unwrap_or(0),
            name: c_chars_to_string(&raw.device_name),
            vendor_id: raw.vendor_id,
            vendor: Vendor::from_id(raw.vendor_id),
            device_id: raw.device_id,
            device_type: DeviceType::from_ncnn(raw.device_type),
            api_version: format_api_version(raw.api_version),
            driver_version_raw: raw.driver_version,
            driver_version: format_driver_version(raw.vendor_id, driver_id, raw.driver_version, os),
            driver_id,
            driver_kind: driver_id.and_then(driver_id_name).map(str::to_string),
            driver_name: c_chars_to_string(&raw.driver_name),
            device_local_heap_mb: raw.device_local_heap_bytes / (1024 * 1024),
            supports_memory_budget: raw.support_memory_budget != 0,
            heap_budget_mb: None,
            fp16_packed: raw.support_fp16_packed != 0,
            fp16_storage: raw.support_fp16_storage != 0,
            fp16_arithmetic: raw.support_fp16_arithmetic != 0,
            int8_storage: raw.support_int8_storage != 0,
            int8_arithmetic: raw.support_int8_arithmetic != 0,
            bf16_storage: raw.support_bf16_storage != 0,
            cooperative_matrix: raw.support_cooperative_matrix != 0,
            compute_queue_count: raw.compute_queue_count,
            subgroup_size: raw.subgroup_size,
            max_workgroup_invocations: raw.max_workgroup_invocations,
            rough_score: raw.rough_score,
            pipeline_cache_uuid: uuid,
        }
    }
}

/// Read a fixed C char buffer up to its first NUL, replacing invalid UTF-8.
fn c_chars_to_string(buf: &[std::os::raw::c_char]) -> String {
    // c_char is i8 or u8 depending on the target; reinterpret each as a byte.
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c.to_ne_bytes()[0])
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Result of probing a device after a failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "status", content = "code")]
pub enum DeviceStatus {
    /// `vkDeviceWaitIdle` returned `VK_SUCCESS`.
    Ok,
    /// `VK_ERROR_DEVICE_LOST`.
    Lost,
    /// Another `VkResult` (e.g. `VK_ERROR_OUT_OF_DEVICE_MEMORY` = -2).
    Error(i32),
}

impl DeviceStatus {
    /// `VK_ERROR_DEVICE_LOST` from `vulkan_core.h`.
    pub const VK_ERROR_DEVICE_LOST: i32 = -4;

    fn from_vk(result: i32) -> Self {
        match result {
            0 => Self::Ok,
            Self::VK_ERROR_DEVICE_LOST => Self::Lost,
            other => Self::Error(other),
        }
    }
}

/// Held across every call in the process that may be the first into a Vulkan driver; see
/// [`vulkan_first_use`].
static FIRST_USE: Mutex<()> = Mutex::new(());

/// A hold on the process-wide lock over first calls into a Vulkan driver, from
/// [`vulkan_first_use`]. The lock is released when this drops.
#[derive(Debug)]
#[must_use = "the lock is released as soon as the hold drops"]
pub struct VulkanFirstUse {
    _guard: MutexGuard<'static, ()>,
}

/// Wait for, and take, the process-wide lock over first calls into a Vulkan driver.
///
/// A driver may set itself up on the first call into it without a lock of its own: MoltenVK
/// 1.4.2 marks its settings as read before it has read them, so a thread that calls in meanwhile
/// gets settings of zero, an instance on Vulkan 0.0 without `vkEnumeratePhysicalDevices`, and
/// ncnn calls a null pointer. [`GpuInstance::new`] creates its instance under this lock. Any
/// other code in the process that loads a Vulkan driver and calls into it (a driver check, a
/// hardware probe with its own instance) must hold it for that call too, so that the first call
/// into a driver finishes before another thread can make one. The lock is not re-entrant: do not
/// create a [`GpuInstance`] while holding it.
pub fn vulkan_first_use() -> VulkanFirstUse {
    // The lock guards no data, so a holder that panicked leaves nothing to repair.
    VulkanFirstUse {
        _guard: FIRST_USE.lock().unwrap_or_else(PoisonError::into_inner),
    }
}

/// Process-wide state behind every [`GpuInstance`].
struct Global {
    refs: usize,
    driver: Option<PathBuf>,
    devices: Vec<GpuDevice>,
}

static GLOBAL: Mutex<Global> = Mutex::new(Global {
    refs: 0,
    driver: None,
    devices: Vec::new(),
});

fn global() -> MutexGuard<'static, Global> {
    // The state is updated only after each FFI call has returned, so a panic in another thread
    // cannot leave it half-written; continuing after poisoning is sound.
    GLOBAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A reference-counted handle on ncnn's process-wide Vulkan instance. See the module docs.
///
/// `GpuInstance` is `Send + Sync`: it carries no data of its own, and every access to ncnn's
/// global instance state goes through one process-wide mutex.
#[derive(Debug)]
pub struct GpuInstance {
    _private: (),
}

impl GpuInstance {
    /// Create (or join) the process-wide Vulkan instance.
    ///
    /// # Errors
    ///
    /// - [`Error::DriverNotFound`] if an explicit driver path does not exist;
    /// - [`Error::RelativeDriverEnv`] if [`VulkanDriver::Auto`] meets a relative [`DRIVER_ENV`];
    /// - [`Error::DriverLoad`] if an explicit driver exists but cannot be loaded or is not a
    ///   Vulkan driver (with the operating system's reason);
    /// - [`Error::InstanceConflict`] if an instance with a different driver is alive;
    /// - [`Error::VulkanUnavailable`] if no driver loads or instance creation fails;
    /// - [`Error::NoVulkanDevice`] if the instance has no physical device;
    /// - [`Error::OutOfMemory`] / [`Error::NativeException`] if ncnn ran out of memory or threw
    ///   while setting up the instance.
    ///
    /// A failed attempt leaves no instance behind, so it can be retried with another driver.
    pub fn new(config: &GpuConfig) -> Result<Self> {
        let requested = config.driver.resolve()?;
        // Dropped after `g` and `_first_use`: ncnn logs the device table while the instance is
        // created, and the handler gets it once the locks are released (it may call back into
        // this crate).
        let _logs = DeferLogs::new();
        // Taken before `g`, always in this order. Creating the instance may be the first call
        // into the driver.
        let _first_use = vulkan_first_use();
        let mut g = global();
        if g.refs > 0 {
            // `System` and an `Auto` that resolved to "ncnn search" both mean "whatever ncnn
            // found"; an explicit path must match what the live instance was created with.
            if requested.is_some() && requested != g.driver {
                return Err(Error::InstanceConflict {
                    active: g.driver.clone(),
                    requested,
                });
            }
            g.refs += 1;
            return Ok(Self { _private: () });
        }

        let c_path = requested.as_deref().map(path_to_cstring).transpose()?;
        let ptr = c_path.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
        let mut reason: [std::os::raw::c_char; 512] = [0; 512];
        // SAFETY: ptr is null or a NUL-terminated string that outlives the call, and reason is a
        // writable buffer of the length passed. The global mutex is held, so no other thread
        // creates or destroys ncnn's instance concurrently, and refs == 0 means no GpuInstance
        // (hence no Vulkan net) exists.
        let ret = unsafe { sys::kl_gpu_instance_create_ex(ptr, reason.as_mut_ptr(), reason.len()) };
        match ret {
            sys::KL_OK => {}
            sys::KL_ERR_DRIVER_LOAD => {
                let reason = c_chars_to_string(&reason);
                return Err(Error::DriverLoad {
                    path: requested.unwrap_or_default(),
                    reason: if reason.is_empty() {
                        "the operating system gave no reason".to_string()
                    } else {
                        reason
                    },
                });
            }
            sys::KL_ERR_EXCEPTION => {
                return Err(Error::NativeException {
                    context: "creating the Vulkan instance",
                });
            }
            sys::KL_ERR_OUT_OF_MEMORY => {
                return Err(Error::OutOfMemory {
                    context: "creating the Vulkan instance",
                });
            }
            _ => return Err(Error::VulkanUnavailable { driver: requested }),
        }

        let devices = match query_devices() {
            Ok(devices) if !devices.is_empty() => devices,
            other => {
                // SAFETY: the instance was just created under the lock and nothing uses it.
                unsafe { sys::kl_gpu_instance_destroy() };
                return Err(other.err().unwrap_or(Error::NoVulkanDevice));
            }
        };
        g.refs = 1;
        g.driver = requested;
        g.devices = devices;
        Ok(Self { _private: () })
    }

    /// True while any guard is alive in this process.
    pub fn is_active() -> bool {
        global().refs > 0
    }

    /// The driver path the instance was created with (`None` = ncnn's default search).
    pub fn driver_path(&self) -> Option<PathBuf> {
        global().driver.clone()
    }

    /// Number of Vulkan devices.
    pub fn device_count(&self) -> u32 {
        u32::try_from(global().devices.len()).unwrap_or(u32::MAX)
    }

    /// Static description of every device (no heap budget; cheap, creates nothing).
    pub fn devices(&self) -> Vec<GpuDevice> {
        global().devices.clone()
    }

    /// One device's static description.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidDeviceIndex`] if `index` is out of range.
    pub fn device(&self, index: u32) -> Result<GpuDevice> {
        let g = global();
        usize::try_from(index)
            .ok()
            .and_then(|i| g.devices.get(i))
            .cloned()
            .ok_or_else(|| Error::InvalidDeviceIndex {
                index,
                count: u32::try_from(g.devices.len()).unwrap_or(u32::MAX),
            })
    }

    /// Every device with its current heap budget filled in. This creates each device's
    /// `VkDevice` (ncnn caches it for later networks), which can wake an idle discrete GPU on a
    /// hybrid laptop; use [`Self::devices`] when the budget is not needed.
    ///
    /// # Errors
    ///
    /// As [`Self::heap_budget_mb`].
    pub fn devices_with_budget(&self) -> Result<Vec<GpuDevice>> {
        let mut devices = self.devices();
        for d in &mut devices {
            d.heap_budget_mb = Some(self.heap_budget_mb(d.index)?);
        }
        Ok(devices)
    }

    /// ncnn's current heap budget for `index`, MiB: live `heapBudget` with
    /// `VK_EXT_memory_budget`, otherwise 70 % (heaps ≥ 4 GB) or 50 % of the device-local heap.
    /// This is the number Real-ESRGAN-ncnn-vulkan picks its tile size from.
    ///
    /// The first call for a device creates its `VkDevice`; that runs without holding this
    /// crate's process-wide lock, so other threads are not held up.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidDeviceIndex`], [`Error::NoVulkanDevice`] if the device cannot be opened, or
    /// [`Error::OutOfMemory`].
    pub fn heap_budget_mb(&self, index: u32) -> Result<u32> {
        let i = self.checked_index(index)?;
        let _logs = DeferLogs::new();
        let mut mb = 0u32;
        // SAFETY: the instance is alive: self is a counted guard, and the instance is destroyed
        // only when the count drops to zero, which cannot happen while &self exists. The index
        // is in range, ncnn creates devices under its own lock, and the out pointer is a valid
        // u32 for the duration of the call.
        let ret = unsafe { sys::kl_gpu_heap_budget_mb(i, &raw mut mb) };
        match ret {
            sys::KL_OK => Ok(mb),
            code => Err(shim_error(
                code,
                index,
                || self.device_count(),
                "querying the heap budget",
            )),
        }
    }

    /// The device [`crate::Backend::Vulkan`] should use when the user did not choose one:
    /// [`Self::preferred_device`], else ncnn's own choice (the first discrete GPU, else the first
    /// integrated, else device 0). Unlike [`Self::preferred_device`] this always names a device,
    /// which can be a software rasteriser; use [`Self::preferred_device`] to decide between the
    /// GPU and the CPU.
    pub fn default_device_index(&self) -> u32 {
        if let Some(index) = self.preferred_device() {
            return index;
        }
        let _logs = DeferLogs::new();
        let _g = global();
        // SAFETY: the instance is alive (self exists); the call only reads ncnn's device table.
        let ret = unsafe { sys::kl_gpu_default_index() };
        u32::try_from(ret).unwrap_or(0)
    }

    /// The hardware GPU worth running on, if any: the first discrete GPU, else the first
    /// integrated one, else the first virtual one. Software rasterisers ([`DeviceType::Cpu`]:
    /// `lavapipe`, `llvmpipe`, `SwiftShader`) and devices of unknown type are never chosen, so
    /// `None` means the CPU tier is the better choice. An explicit device index can still select
    /// any device.
    pub fn preferred_device(&self) -> Option<u32> {
        preferred_device_in(&global().devices)
    }

    /// Probe a device with `vkDeviceWaitIdle`, typically after a failed extraction.
    ///
    /// Safe while other threads run networks on the same device: the shim first takes every
    /// queue of the device from ncnn's queue pool (the external synchronisation Vulkan requires
    /// for `vkDeviceWaitIdle`), so the call waits for their in-flight submissions to finish. It
    /// waits without holding this crate's process-wide lock, so model loads and status queries
    /// on other threads and other devices go on meanwhile.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidDeviceIndex`], [`Error::NoVulkanDevice`], [`Error::OutOfMemory`] or
    /// [`Error::NativeException`].
    pub fn device_status(&self, index: u32) -> Result<DeviceStatus> {
        let i = self.checked_index(index)?;
        let _logs = DeferLogs::new();
        // SAFETY: the instance is alive (see heap_budget_mb) and the index is in range.
        let ret = unsafe { sys::kl_gpu_device_status(i) };
        device_status_from(ret, index, || self.device_count())
    }

    /// Validate `index` against the device table, holding the lock only for the lookup.
    fn checked_index(&self, index: u32) -> Result<i32> {
        let count = self.device_count();
        if index >= count {
            return Err(Error::InvalidDeviceIndex { index, count });
        }
        i32::try_from(index).map_err(|_| Error::InvalidDeviceIndex { index, count })
    }
}

/// Map a shim `KL_ERR_*` code from a device query; `count` gives the device count for
/// [`Error::InvalidDeviceIndex`] (only asked for that error, so the lock is not taken otherwise).
fn shim_error(code: i32, index: u32, count: impl FnOnce() -> u32, context: &'static str) -> Error {
    match code {
        sys::KL_ERR_NO_DEVICE => Error::NoVulkanDevice,
        sys::KL_ERR_INVALID_ARGUMENT => Error::InvalidDeviceIndex {
            index,
            count: count(),
        },
        sys::KL_ERR_OUT_OF_MEMORY => Error::OutOfMemory { context },
        sys::KL_ERR_EXCEPTION => Error::NativeException { context },
        code => Error::Native { code, context },
    }
}

/// What `kl_gpu_device_status` returned: a `VkResult` from `vkDeviceWaitIdle`, or a shim code
/// for a probe that could not run (which is an error, never a [`DeviceStatus`]).
fn device_status_from(ret: i32, index: u32, count: impl FnOnce() -> u32) -> Result<DeviceStatus> {
    if is_shim_code(ret) {
        return Err(shim_error(ret, index, count, "probing the device"));
    }
    Ok(DeviceStatus::from_vk(ret))
}

/// True for the shim's own codes (`KL_ERR_*`, -1001 to -1999), which no `VkResult` uses: core
/// results are above -100 and extension results below -1 000 000 000.
fn is_shim_code(code: i32) -> bool {
    (-1999..=-1001).contains(&code)
}

/// [`GpuInstance::preferred_device`] over a device table: by type (discrete, integrated,
/// virtual), then by index.
fn preferred_device_in(devices: &[GpuDevice]) -> Option<u32> {
    let rank = |t: DeviceType| match t {
        DeviceType::Discrete => Some(0),
        DeviceType::Integrated => Some(1),
        DeviceType::Virtual => Some(2),
        DeviceType::Cpu | DeviceType::Other => None,
    };
    devices
        .iter()
        .filter_map(|d| rank(d.device_type).map(|r| (r, d.index)))
        .min()
        .map(|(_, index)| index)
}

impl Clone for GpuInstance {
    fn clone(&self) -> Self {
        global().refs += 1;
        Self { _private: () }
    }
}

impl Drop for GpuInstance {
    fn drop(&mut self) {
        let _logs = DeferLogs::new();
        let mut g = global();
        g.refs = g.refs.saturating_sub(1);
        if g.refs == 0 {
            // SAFETY: this was the last guard. Every Vulkan Net owns a guard, so no network,
            // extractor or GPU-backed mat is alive; the lock keeps new guards from racing in.
            unsafe { sys::kl_gpu_instance_destroy() };
            g.driver = None;
            g.devices.clear();
        }
    }
}

/// Query every device's static info. Requires a live instance.
fn query_devices() -> Result<Vec<GpuDevice>> {
    // SAFETY: called with a live instance under the global lock.
    let count = unsafe { sys::kl_gpu_count() };
    if count < 0 {
        return Err(Error::Native {
            code: count,
            context: "counting Vulkan devices",
        });
    }
    let os = DriverOs::current();
    (0..count)
        .map(|i| {
            // SAFETY: kl_gpu_info is plain old data (integers and char arrays); all-zero is valid.
            let mut raw: sys::kl_gpu_info = unsafe { std::mem::zeroed() };
            // SAFETY: i is in 0..count and raw is a valid, writable kl_gpu_info.
            let ret = unsafe { sys::kl_gpu_info_get(i, &raw mut raw) };
            if ret == sys::KL_OK {
                Ok(GpuDevice::from_raw(&raw, os))
            } else {
                Err(Error::Native {
                    code: ret,
                    context: "reading GPU info",
                })
            }
        })
        .collect()
}

/// A driver path as the shim takes it: the raw bytes on Unix, UTF-8 elsewhere (the shim and
/// ncnn convert it to UTF-16 for `LoadLibraryW` on Windows, so any Unicode path works).
pub(crate) fn path_to_cstring(path: &Path) -> Result<CString> {
    let unusable = |reason: &str| Error::DriverLoad {
        path: path.to_path_buf(),
        reason: reason.to_string(),
    };
    #[cfg(unix)]
    let bytes = {
        use std::os::unix::ffi::OsStrExt as _;
        path.as_os_str().as_bytes().to_vec()
    };
    #[cfg(not(unix))]
    let bytes = path
        .to_str()
        .ok_or_else(|| unusable("the path is not valid Unicode"))?
        .as_bytes()
        .to_vec();
    CString::new(bytes).map_err(|_| unusable("the path contains a NUL character"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(
        clippy::too_many_arguments,
        reason = "one argument per recorded field keeps fixtures readable"
    )]
    fn raw_fixture(
        name: &str,
        vendor_id: u32,
        device_id: u32,
        device_type: i32,
        api: u32,
        driver: u32,
        driver_id: u32,
        driver_name: &str,
        heap: u64,
    ) -> sys::kl_gpu_info {
        // SAFETY: plain old data; all-zero is a valid value.
        let mut raw: sys::kl_gpu_info = unsafe { std::mem::zeroed() };
        raw.device_index = 0;
        raw.vendor_id = vendor_id;
        raw.device_id = device_id;
        raw.device_type = device_type;
        raw.api_version = api;
        raw.driver_version = driver;
        raw.driver_id = driver_id;
        raw.device_local_heap_bytes = heap;
        raw.support_memory_budget = 1;
        raw.support_fp16_storage = 1;
        for (dst, src) in raw.device_name.iter_mut().zip(name.bytes()) {
            *dst = std::os::raw::c_char::from_ne_bytes([src]);
        }
        for (dst, src) in raw.driver_name.iter_mut().zip(driver_name.bytes()) {
            *dst = std::os::raw::c_char::from_ne_bytes([src]);
        }
        raw.pipeline_cache_uuid = [0xAB; 16];
        raw
    }

    const fn vk_version(major: u32, minor: u32, patch: u32) -> u32 {
        (major << 22) | (minor << 12) | patch
    }

    #[test]
    fn nvidia_windows_fixture() {
        // Recorded shape of an RTX 4090 on Windows with driver 566.36 (encoded 10.8.8.6 bits).
        let driver = (566 << 22) | (36 << 14);
        let raw = raw_fixture(
            "NVIDIA GeForce RTX 4090",
            0x10DE,
            0x2684,
            0,
            vk_version(1, 4, 303),
            driver,
            4,
            "NVIDIA",
            24 << 30,
        );
        let d = GpuDevice::from_raw(&raw, DriverOs::Windows);
        assert_eq!(d.vendor, Vendor::Nvidia);
        assert_eq!(d.device_type, DeviceType::Discrete);
        assert_eq!(d.api_version, "1.4.303");
        assert_eq!(d.driver_version, "566.36.0.0");
        assert_eq!(d.driver_kind.as_deref(), Some("nvidia_proprietary"));
        assert_eq!(d.device_local_heap_mb, 24 * 1024);
        assert_eq!(d.pipeline_cache_uuid, "ab".repeat(16));
    }

    #[test]
    fn intel_windows_and_linux_fixtures() {
        let win = (101 << 14) | 0x17C3; // 101.6083
        let raw = raw_fixture(
            "Intel(R) Arc(TM) B580 Graphics",
            0x8086,
            0xE20B,
            0,
            vk_version(1, 4, 0),
            win,
            5,
            "Intel Corporation",
            12 << 30,
        );
        assert_eq!(
            GpuDevice::from_raw(&raw, DriverOs::Windows).driver_version,
            "101.6083"
        );
        // The same vendor on Linux (Mesa ANV) uses the standard packing.
        let mesa = vk_version(25, 2, 1);
        let raw = raw_fixture(
            "Intel(R) Graphics (BMG G21)",
            0x8086,
            0xE20B,
            0,
            vk_version(1, 4, 318),
            mesa,
            6,
            "Intel open-source Mesa driver",
            12 << 30,
        );
        let d = GpuDevice::from_raw(&raw, DriverOs::Other);
        assert_eq!(d.driver_version, "25.2.1");
        assert_eq!(d.driver_kind.as_deref(), Some("intel_open_source_mesa"));
    }

    #[test]
    fn amd_radv_lavapipe_and_moltenvk_fixtures() {
        let raw = raw_fixture(
            "AMD Radeon RX 7900 XTX (RADV NAVI31)",
            0x1002,
            0x744C,
            0,
            vk_version(1, 4, 318),
            vk_version(25, 2, 3),
            3,
            "radv",
            24 << 30,
        );
        let d = GpuDevice::from_raw(&raw, DriverOs::Other);
        assert_eq!(
            (d.vendor, d.driver_version.as_str()),
            (Vendor::Amd, "25.2.3")
        );

        let raw = raw_fixture(
            "llvmpipe (LLVM 19.1.7, 256 bits)",
            0x10005,
            0,
            3,
            vk_version(1, 4, 318),
            vk_version(0, 0, 1),
            13,
            "llvmpipe",
            0,
        );
        let d = GpuDevice::from_raw(&raw, DriverOs::Other);
        assert_eq!((d.vendor, d.device_type), (Vendor::Mesa, DeviceType::Cpu));
        assert_eq!(d.driver_kind.as_deref(), Some("mesa_llvmpipe"));

        // Recorded live on an Apple M3 Ultra Mac with MoltenVK 1.4.2 from tools/moltenvk/fetch.sh.
        let raw = raw_fixture(
            "Apple M3 Ultra",
            0x106B,
            0x1A04_0209,
            1,
            vk_version(1, 4, 357),
            10_402,
            14,
            "MoltenVK",
            256 << 30,
        );
        let d = GpuDevice::from_raw(&raw, DriverOs::Other);
        assert_eq!(
            (d.vendor, d.device_type),
            (Vendor::Apple, DeviceType::Integrated)
        );
        assert_eq!(
            (d.api_version.as_str(), d.driver_version.as_str()),
            ("1.4.357", "1.4.2")
        );
        assert_eq!(d.device_local_heap_mb, 262_144);
        assert_eq!(d.driver_kind.as_deref(), Some("moltenvk"));
        assert_eq!(d.name, "Apple M3 Ultra");
        assert_eq!(d.driver_name, "MoltenVK");
    }

    #[test]
    fn packing_follows_the_driver_not_the_hardware_vendor() {
        let mesa = vk_version(25, 2, 3);
        // NVK (Mesa) on an RTX 4090 under Linux: Mesa packing, not NVIDIA's 10.8.8.6 bits
        // (which would print "25.0.128.3").
        let raw = raw_fixture(
            "NVIDIA GeForce RTX 4090 (NVK AD102)",
            0x10DE,
            0x2684,
            0,
            vk_version(1, 4, 318),
            mesa,
            24,
            "NVK",
            24 << 30,
        );
        let d = GpuDevice::from_raw(&raw, DriverOs::Other);
        assert_eq!(d.driver_version, "25.2.3");
        assert_eq!(d.driver_kind.as_deref(), Some("mesa_nvk"));
        // Dozen (Mesa over D3D12) on Intel hardware under Windows: Mesa packing, not Intel's
        // 18.14 scheme.
        let raw = raw_fixture(
            "Microsoft Direct3D12 (Intel(R) Arc(TM) B580 Graphics)",
            0x8086,
            0xE20B,
            0,
            vk_version(1, 2, 0),
            mesa,
            23,
            "Dozen",
            12 << 30,
        );
        assert_eq!(
            GpuDevice::from_raw(&raw, DriverOs::Windows).driver_version,
            "25.2.3"
        );
        // Without VK_KHR_driver_properties the vendor (and OS) decide, as before.
        let nv = (566 << 22) | (36 << 14);
        assert_eq!(
            format_driver_version(0x10DE, None, nv, DriverOs::Other),
            "566.36.0.0"
        );
        let intel = (101 << 14) | 0x17C3; // 101.6083
        assert_eq!(
            format_driver_version(0x8086, None, intel, DriverOs::Windows),
            "101.6083"
        );
        assert_eq!(
            format_driver_version(0x8086, None, mesa, DriverOs::Other),
            "25.2.3"
        );
        // The proprietary driver ids win regardless of the OS the record was made on.
        assert_eq!(
            format_driver_version(0x8086, Some(5), intel, DriverOs::Other),
            "101.6083"
        );
    }

    #[test]
    fn driver_ids_cover_the_registry() {
        assert_eq!(driver_id_name(0), None);
        assert_eq!(driver_id_name(1), Some("amd_proprietary"));
        assert_eq!(driver_id_name(14), Some("moltenvk"));
        assert_eq!(driver_id_name(37), Some("mesa_etnavk"));
        assert_eq!(driver_id_name(38), None);
        assert_eq!(driver_id_name(u32::MAX), None);
    }

    #[test]
    fn names_stop_at_nul_and_tolerate_bad_utf8() {
        let mut buf = [0 as std::os::raw::c_char; 8];
        buf[0] = std::os::raw::c_char::from_ne_bytes([b'A']);
        buf[1] = std::os::raw::c_char::from_ne_bytes([0xFF]);
        buf[3] = std::os::raw::c_char::from_ne_bytes([b'Z']);
        assert_eq!(c_chars_to_string(&buf), "A\u{FFFD}");
    }

    #[test]
    fn driver_resolution() {
        let exists = |p: &Path| {
            p.ends_with("Kinolift.app/Contents/Frameworks/libMoltenVK.dylib")
                || p.ends_with("custom.so")
        };
        let exe = Path::new("/Applications/Kinolift.app/Contents/MacOS/kl-worker-native");

        assert_eq!(
            VulkanDriver::System
                .resolve_with(Some("x".into()), Some(exe), &exists)
                .unwrap(),
            None
        );
        assert_eq!(
            VulkanDriver::Path("/opt/custom.so".into())
                .resolve_with(None, None, &exists)
                .unwrap(),
            Some(PathBuf::from("/opt/custom.so"))
        );
        assert!(matches!(
            VulkanDriver::Path("/missing.so".into()).resolve_with(None, None, &exists),
            Err(Error::DriverNotFound { .. })
        ));
        // The environment wins over the bundle, and must exist. (An absolute path on every
        // system: on Windows `/missing.dylib` is relative to the current drive.)
        let missing = std::env::temp_dir().join("missing.dylib");
        assert!(matches!(
            VulkanDriver::Auto.resolve_with(Some(missing.into()), Some(exe), &exists),
            Err(Error::DriverNotFound { .. })
        ));
        // Empty env is ignored.
        let auto = VulkanDriver::Auto
            .resolve_with(Some(OsString::new()), Some(exe), &exists)
            .unwrap();
        if cfg!(target_os = "macos") {
            assert_eq!(
                auto,
                Some(PathBuf::from(
                    "/Applications/Kinolift.app/Contents/Frameworks/libMoltenVK.dylib"
                ))
            );
        } else {
            assert_eq!(auto, None);
        }
        assert_eq!(
            VulkanDriver::Auto
                .resolve_with(None, None, &exists)
                .unwrap(),
            None
        );
    }

    /// A relative `KINOLIFT_VULKAN_DRIVER` would be looked up in the current directory: it is
    /// refused before anything is looked up, even where a file of that name exists, as
    /// kinolift-fast's search refuses it.
    #[test]
    fn a_relative_driver_variable_is_refused() {
        let everything = |_: &Path| true;
        let exe = Path::new("/Applications/Kinolift.app/Contents/MacOS/kinolift");
        for value in [
            "vulkan-1.dll",
            "libMoltenVK.dylib",
            "drivers/libvulkan.so.1",
        ] {
            let refused =
                VulkanDriver::Auto.resolve_with(Some(value.into()), Some(exe), &everything);
            assert!(
                matches!(&refused, Err(Error::RelativeDriverEnv { value: v }) if v == Path::new(value)),
                "{value}: {refused:?}"
            );
        }
        // An absolute one is still taken as it is.
        let absolute = std::env::temp_dir().join("libMoltenVK.dylib");
        assert_eq!(
            VulkanDriver::Auto
                .resolve_with(Some(absolute.clone().into()), Some(exe), &everything)
                .unwrap(),
            Some(absolute)
        );
    }

    /// The `MoltenVK` an executable ships is looked for only where its install puts it: next
    /// to it, in its app bundle, or in the `lib` of its prefix; never in a `Frameworks` or
    /// `lib` folder beside an unpacked archive, nor through a relative executable path.
    #[test]
    fn bundled_moltenvk_belongs_to_the_install() {
        let mvk = "libMoltenVK.dylib";
        assert_eq!(
            bundled_moltenvk(Path::new("/Applications/Kinolift.app/Contents/MacOS")),
            [
                PathBuf::from("/Applications/Kinolift.app/Contents/MacOS").join(mvk),
                PathBuf::from("/Applications/Kinolift.app/Contents/Frameworks").join(mvk),
            ]
        );
        assert_eq!(
            bundled_moltenvk(Path::new("/opt/homebrew/Cellar/kinolift/0.1.0/bin")),
            [
                PathBuf::from("/opt/homebrew/Cellar/kinolift/0.1.0/bin").join(mvk),
                PathBuf::from("/opt/homebrew/Cellar/kinolift/0.1.0/lib").join(mvk),
            ]
        );
        // An unpacked release archive, and a `MacOS` folder that is not in an app bundle.
        for dir in [
            "/Users/me/Downloads/kinolift-0.1.0-macos-arm64",
            "/Users/me/Downloads/Contents/MacOS",
        ] {
            assert_eq!(bundled_moltenvk(Path::new(dir)), [Path::new(dir).join(mvk)]);
        }
        // Next to the executable wins over the bundle's copy.
        let both = |p: &Path| p.ends_with(mvk);
        let exe = Path::new("/Applications/Kinolift.app/Contents/MacOS/kinolift");
        let found = VulkanDriver::Auto
            .resolve_with(None, Some(exe), &both)
            .unwrap();
        if cfg!(target_os = "macos") {
            assert_eq!(found, Some(exe.with_file_name(mvk)));
        } else {
            assert_eq!(found, None);
        }
        // A relative executable path is never searched: it would be the current directory.
        assert_eq!(
            VulkanDriver::Auto
                .resolve_with(None, Some(Path::new("kinolift")), &both)
                .unwrap(),
            None
        );
        assert_eq!(
            VulkanDriver::Auto
                .resolve_with(None, Some(Path::new("bin/kinolift")), &both)
                .unwrap(),
            None
        );
    }

    #[test]
    fn driver_config_serde() {
        let cfg = GpuConfig {
            driver: VulkanDriver::Path("/x/libMoltenVK.dylib".into()),
        };
        let json = serde_json::to_string(&cfg).unwrap();
        assert_eq!(
            json,
            r#"{"driver":{"kind":"path","path":"/x/libMoltenVK.dylib"}}"#
        );
        assert_eq!(serde_json::from_str::<GpuConfig>(&json).unwrap(), cfg);
        assert_eq!(
            serde_json::from_str::<GpuConfig>("{}").unwrap(),
            GpuConfig::default()
        );
    }

    #[test]
    fn status_codes() {
        assert_eq!(DeviceStatus::from_vk(0), DeviceStatus::Ok);
        assert_eq!(DeviceStatus::from_vk(-4), DeviceStatus::Lost);
        assert_eq!(DeviceStatus::from_vk(-2), DeviceStatus::Error(-2));
        // Shim codes never reach DeviceStatus; real VkResults always do.
        for code in [
            sys::KL_ERR_INVALID_ARGUMENT,
            sys::KL_ERR_EXCEPTION,
            sys::KL_ERR_OUT_OF_MEMORY,
            sys::KL_ERR_NO_DEVICE,
            sys::KL_ERR_DRIVER_LOAD,
        ] {
            assert!(is_shim_code(code), "{code}");
        }
        // VK_ERROR_DEVICE_LOST, VK_ERROR_UNKNOWN, VK_ERROR_OUT_OF_POOL_MEMORY.
        for vk in [0, -4, -13, -1_000_069_000] {
            assert!(!is_shim_code(vk), "{vk}");
        }
    }

    /// A probe or budget query the shim could not run is an error of the right kind; only real
    /// `VkResult`s become a [`DeviceStatus`]. Running out of host memory in the shim used to come
    /// back as `Ok(DeviceStatus::Error(-1003))` from `device_status` and as `Error::Native` from
    /// `heap_budget_mb`, so the recovery ladder never saw an out-of-memory condition.
    #[test]
    fn device_queries_map_shim_failures_to_errors() {
        let count = || 2;
        let oom = device_status_from(sys::KL_ERR_OUT_OF_MEMORY, 1, count).unwrap_err();
        assert!(matches!(oom, Error::OutOfMemory { .. }), "{oom:?}");
        assert_eq!(oom.kind(), crate::ErrorKind::OutOfMemory);
        let oom = shim_error(
            sys::KL_ERR_OUT_OF_MEMORY,
            1,
            count,
            "querying the heap budget",
        );
        assert_eq!(oom.kind(), crate::ErrorKind::OutOfMemory);

        assert!(matches!(
            device_status_from(sys::KL_ERR_NO_DEVICE, 1, count),
            Err(Error::NoVulkanDevice)
        ));
        assert!(matches!(
            device_status_from(sys::KL_ERR_INVALID_ARGUMENT, 7, count),
            Err(Error::InvalidDeviceIndex { index: 7, count: 2 })
        ));
        assert!(matches!(
            device_status_from(sys::KL_ERR_EXCEPTION, 1, count),
            Err(Error::NativeException { .. })
        ));
        assert!(matches!(
            device_status_from(sys::KL_ERR_DRIVER_LOAD, 1, count),
            Err(Error::Native {
                code: sys::KL_ERR_DRIVER_LOAD,
                ..
            })
        ));
        // The device count is only looked up for the error that reports it.
        let no_count = || -> u32 { panic!("the device count was not needed") };
        assert!(device_status_from(sys::KL_ERR_OUT_OF_MEMORY, 1, no_count).is_err());

        assert_eq!(device_status_from(0, 1, count).unwrap(), DeviceStatus::Ok);
        assert_eq!(
            device_status_from(-4, 1, count).unwrap(),
            DeviceStatus::Lost
        );
        assert_eq!(
            device_status_from(-1_000_069_000, 1, count).unwrap(),
            DeviceStatus::Error(-1_000_069_000)
        );
    }

    fn device_of(index: u32, device_type: DeviceType) -> GpuDevice {
        let mut d = GpuDevice::from_raw(
            &raw_fixture("x", 0x10005, 0, 3, 0, 0, 13, "x", 0),
            DriverOs::Other,
        );
        d.index = index;
        d.device_type = device_type;
        d
    }

    #[test]
    fn software_rasterisers_are_never_preferred() {
        use DeviceType::{Cpu, Discrete, Integrated, Other, Virtual};
        let pick = |types: &[DeviceType]| {
            let devices: Vec<GpuDevice> =
                (0u32..).zip(types).map(|(i, &t)| device_of(i, t)).collect();
            preferred_device_in(&devices)
        };
        // lavapipe alone (a CI runner, a VM, a container with mesa-vulkan-drivers): the CPU.
        assert_eq!(pick(&[Cpu]), None);
        assert_eq!(pick(&[Cpu, Other]), None);
        assert_eq!(pick(&[]), None);
        // ncnn's own choice for these would be device 0, the software rasteriser.
        assert_eq!(pick(&[Cpu, Virtual]), Some(1));
        assert_eq!(pick(&[Cpu, Integrated]), Some(1));
        // Discrete beats integrated beats virtual, then the lowest index wins.
        assert_eq!(pick(&[Integrated, Cpu, Discrete, Discrete]), Some(2));
        assert_eq!(pick(&[Virtual, Integrated, Integrated]), Some(1));
        assert_eq!(pick(&[Virtual, Virtual]), Some(0));
    }

    /// Creating the instance may be the first call into a driver, so it waits for whoever holds
    /// the first-use lock (a driver check, a hardware probe) before it calls in.
    #[test]
    fn instance_creation_waits_for_other_first_uses() {
        let not_a_driver = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(not_a_driver.path(), b"not a library").unwrap();
        let held = vulkan_first_use();
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let created = GpuInstance::new(&GpuConfig {
                    driver: VulkanDriver::Path(not_a_driver.path().to_path_buf()),
                });
                done.send(created.map(|_| ())).unwrap();
            });
            let early = finished.recv_timeout(std::time::Duration::from_millis(400));
            assert!(
                early.is_err(),
                "the instance was created under the lock: {early:?}"
            );
            drop(held);
            let created = finished
                .recv_timeout(std::time::Duration::from_secs(30))
                .expect("the creation went on once the lock was free");
            // Nothing loads it; a live instance of another test refuses another driver.
            assert!(
                matches!(
                    created,
                    Err(Error::DriverLoad { .. } | Error::InstanceConflict { .. })
                ),
                "{created:?}"
            );
        });
    }

    #[test]
    fn unusable_driver_paths_are_load_errors() {
        let err = path_to_cstring(Path::new("/opt/x\0y/libvulkan.so")).unwrap_err();
        assert!(
            matches!(&err, Error::DriverLoad { reason, .. } if reason.contains("NUL")),
            "{err:?}"
        );
        // Non-ASCII paths pass through unchanged (UTF-8), for LoadLibraryW on Windows.
        let c = path_to_cstring(Path::new("/Users/Çağrı/Vulkan/vulkan-1.dll")).unwrap();
        assert_eq!(c.to_str().unwrap(), "/Users/Çağrı/Vulkan/vulkan-1.dll");
    }
}
