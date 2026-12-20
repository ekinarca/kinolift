//! Vulkan enumeration through `ash`, with the library opened at run time.
//!
//! The fast tier (ncnn) runs on Vulkan, and `--device gpu:N` is an index into
//! ncnn's device list, so the probe enumerates through the library ncnn's
//! `simplevk` loads, found by the same search (`load_vulkan_driver` in ncnn's
//! `src/simplevk.cpp`, as Kinolift's patch 0003 in `tools/ncnn/patches`
//! leaves it; the build applies it):
//!
//! 1. the driver the caller names ([`enumerate`]'s `explicit`), and nothing
//!    else: when it does not load, ncnn reports that instead of searching
//!    on (an empty name counts as none);
//! 2. without one, the driver named by the ICD manifest in
//!    `VK_ICD_FILENAMES` (else `VK_DRIVER_FILES`), else
//!    `NCNN_VULKAN_DRIVER`; when it does not load, the search goes on;
//! 3. the system loader: `libvulkan.so`, then `libvulkan.so.1` when that
//!    fails to open; `vulkan-1.dll`; on Apple `libvulkan.1.dylib`, only in
//!    `/usr/local/lib` (the Vulkan SDK), then `/opt/homebrew/lib`, and only
//!    where the file exists;
//! 4. well-known driver libraries, used directly: NVIDIA, RADV, ANV, Mali
//!    and `PowerVR` on Linux, `MoltenVK` and `KosmicKrisp` on Apple (again
//!    only in those two directories, and only where the file exists: dyld
//!    would look for a missing one's name elsewhere). ncnn lists NVIDIA, AMD, Intel and
//!    Qualcomm drivers for Windows too, but loads one only after
//!    `FindFirstFileA` finds it under
//!    `%SystemRoot%\System32\DriverStore\FileRepository`, and that path is
//!    never expanded: it names a directory called `%SystemRoot%` under the
//!    current directory, so the step loads nothing and the probe skips it;
//! 5. `momoten`, except on Apple, where ncnn stops at the static
//!    `vkGetInstanceProcAddr` that Kinolift's shim defines (it reports no
//!    driver).
//!
//! The caller's driver is the one the fast tier is configured with: the
//! file `kinolift_fast::catalog::locate_vulkan_driver` found, or, when it
//! found none, the path that is not a file which `kinolift_fast::vulkan_driver`
//! puts in its place. `kinolift_ncnn` refuses a path that is not a file
//! before ncnn sees it, and the fast tier then has no Vulkan at all; the
//! probe reports such a path and loads nothing either. Without a caller's
//! driver the probe runs ncnn's own search, which is what the fast tier
//! does when the lookup leaves the choice to the system (Linux and the
//! other Unix systems, without `KINOLIFT_VULKAN_DRIVER`); a driver the
//! lookup finds (a bundled `MoltenVK`, `KINOLIFT_VULKAN_DRIVER`) is only
//! seen when the caller passes it.
//!
//! Libraries are opened as ncnn opens them: with `RTLD_NOW | RTLD_LOCAL` on
//! Unix, so a library with an unresolvable symbol fails to open instead of
//! failing when it is called, and by their UTF-16 names on Windows, as
//! ncnn's `LoadLibraryW` opens the UTF-8 path it is given. A library that exports
//! `vk_icdGetInstanceProcAddr` is used as an ICD after negotiating loader
//! interface version 5; otherwise its `vkGetInstanceProcAddr` is used. The
//! first library that loads is used even if creating an instance on it then
//! fails. ncnn fails to start when Vulkan lists more than
//! [`NCNN_MAX_GPU_COUNT`] physical devices, or when one of them cannot list
//! its extensions, so the probe then lists no device and says why; ncnn
//! skips no other device, so the probe's index is the fast tier's. The
//! tests check these rules against the ncnn source the build uses, when it
//! is present.
//!
//! The probe does not follow ncnn into the current directory. On Apple,
//! ncnn's own search names no bare library, but the environment can (an
//! ICD manifest or `NCNN_VULKAN_DRIVER`): a bare name is opened (and
//! searched by dyld: `DYLD_LIBRARY_PATH`, `LC_RPATH`, the current
//! directory, the fallback paths) only when the current directory holds no
//! file of that name; otherwise it is skipped with a
//! [`WarningCode::UnsafeLibrarySearch`] warning. On Windows, bare names are
//! searched in the application directory and System32
//! (`LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`) rather than `LoadLibraryW`'s full
//! order, so a library that only the current directory or `PATH` provides
//! is missed. Linux never searches the current directory.
//!
//! Two guards keep a driver from taking the process down. Enumerations in
//! one process are serialised: when the first two instances in a process
//! are created by two threads at once, `MoltenVK` 1.4.2 returns no
//! instance commands at all for one of them. That lock is this crate's own:
//! a program that also loads Vulkan drivers or creates instances elsewhere
//! must not do so while a probe runs (Kinolift's CLI holds kinolift-ncnn's
//! lock over first calls into a driver across each probe). And every command is looked up
//! before it is called, because `ash` stands in for a missing command with
//! a stub that panics inside an `extern "system"` function, which aborts the
//! process: a driver without a required command is reported, and one
//! without the Vulkan 1.1 or `VK_KHR_get_physical_device_properties2`
//! commands is queried with Vulkan 1.0 commands only.
//!
//! Queried per physical device, each only when the device supports it:
//! core properties, `VkPhysicalDeviceIDProperties` (UUID, LUID; core 1.1),
//! `VK_KHR_driver_properties` (core 1.2), `VK_EXT_pci_bus_info`,
//! `VK_EXT_memory_budget`, `shaderFloat16` / `shaderInt8`, and whether a
//! queue family supports compute. A missing loader or a loader without
//! drivers is reported as "unavailable", never as an error.

#![allow(
    unsafe_code,
    reason = "the Vulkan loader is a C library loaded at run time; its functions are called through raw pointers"
)]

use crate::driver::{decode_vulkan_api_version, decode_vulkan_driver_version};
use crate::pci::{Luid, PciAddress, uuid_from_bytes};
use crate::report::{
    OsFamily, ProbeWarning, SourceKind, VulkanDevice, VulkanDeviceType, VulkanDriverId, VulkanHeap,
    VulkanLibrary, VulkanLibraryKind, VulkanSearchStep, WarningCode,
};
use ash::vk;
use libloading::Library;
use std::collections::BTreeMap;
use std::ffi::{CStr, OsStr, OsString, c_char, c_void};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

/// ncnn's device limit (`NCNN_MAX_GPU_COUNT` in `gpu.cpp`). With more
/// devices than this, ncnn does not list the first 32: it asks Vulkan for
/// 32, gets `VK_INCOMPLETE`, and fails to start, so the fast tier has no GPU
/// at all. The probe then lists no device either.
pub const NCNN_MAX_GPU_COUNT: usize = 32;

/// The loader interface version ncnn offers an ICD it loads directly.
const ICD_INTERFACE_VERSION: u32 = 5;

/// ICD manifests are a few hundred bytes; read no more than this of one.
const MANIFEST_LIMIT: u64 = 1 << 20;

/// Serialises [`enumerate`] within the process (see the module docs).
static ENUMERATION: Mutex<()> = Mutex::new(());

/// Global commands every enumeration calls.
const GLOBAL_COMMANDS: [&CStr; 2] = [
    c"vkCreateInstance",
    c"vkEnumerateInstanceExtensionProperties",
];

/// Instance commands every enumeration calls.
const REQUIRED_COMMANDS: [&CStr; 6] = [
    c"vkDestroyInstance",
    c"vkEnumeratePhysicalDevices",
    c"vkGetPhysicalDeviceProperties",
    c"vkEnumerateDeviceExtensionProperties",
    c"vkGetPhysicalDeviceMemoryProperties",
    c"vkGetPhysicalDeviceQueueFamilyProperties",
];

/// The Vulkan 1.1 commands behind the extended queries.
const CORE11_COMMANDS: [&CStr; 3] = [
    c"vkGetPhysicalDeviceProperties2",
    c"vkGetPhysicalDeviceMemoryProperties2",
    c"vkGetPhysicalDeviceFeatures2",
];

/// The same from `VK_KHR_get_physical_device_properties2`.
const KHR2_COMMANDS: [&CStr; 3] = [
    c"vkGetPhysicalDeviceProperties2KHR",
    c"vkGetPhysicalDeviceMemoryProperties2KHR",
    c"vkGetPhysicalDeviceFeatures2KHR",
];

/// Why Vulkan produced nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanFailure {
    /// No loader or no driver: Vulkan simply is not there.
    pub unavailable: bool,
    /// The warning to report.
    pub warning: ProbeWarning,
    /// Warnings raised on the way (a named driver that did not load, a
    /// library that was skipped), to report before [`Self::warning`].
    pub earlier_warnings: Vec<ProbeWarning>,
    /// The library that loaded, when the failure came after loading one.
    pub library: Option<VulkanLibrary>,
}

/// What [`enumerate`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct VulkanEnumeration {
    /// Physical devices in ncnn's order, so `index` is the fast tier's
    /// device index. None when ncnn would fail to start (more than
    /// [`NCNN_MAX_GPU_COUNT`] devices, or one that cannot list its
    /// extensions); a warning says so.
    pub devices: Vec<VulkanDevice>,
    /// Problems that did not stop the enumeration.
    pub warnings: Vec<ProbeWarning>,
    /// The library the devices came from.
    pub library: VulkanLibrary,
}

/// The library names of one platform's search, as ncnn's `simplevk.cpp`
/// lists them (with Kinolift's patch 0003; see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchNames {
    /// The system loader, opened when no driver is named and after a
    /// driver from the environment fails: one name, or on Apple the paths
    /// ncnn tries in order (it opens no bare name there).
    pub system: &'static [&'static str],
    /// What ncnn opens when the system loader fails to open (Linux only).
    pub open_fallback: Option<&'static str>,
    /// Driver libraries tried, in order, when no loader loads. None on
    /// Windows, where ncnn's check before this step never passes (see the
    /// module docs).
    pub well_known: &'static [&'static str],
    /// The last resort (`momoten`). None on Apple: see the module docs.
    pub last_resort: Option<&'static str>,
    /// Whether ncnn tries the system loader and the well-known drivers only
    /// where a file exists at their path (`access(path, F_OK)`), as on
    /// Apple; a missing one is passed over, not opened.
    pub present_only: bool,
}

impl SearchNames {
    /// Linux and the other Unix systems but Apple's.
    pub const LINUX: Self = Self {
        system: &["libvulkan.so"],
        open_fallback: Some("libvulkan.so.1"),
        well_known: &[
            "libGLX_nvidia.so.0",
            "libEGL_nvidia.so.0",
            "libvulkan_radeon.so",
            "libvulkan_intel.so",
            "libMaliVulkan.so.1",
            "libVK_IMG.so",
        ],
        last_resort: Some("libmomoten.so"),
        present_only: false,
    };
    /// macOS (any Apple platform): absolute paths only, where the Vulkan
    /// SDK and Homebrew install the loader and the drivers.
    pub const APPLE: Self = Self {
        system: &[
            "/usr/local/lib/libvulkan.1.dylib",
            "/opt/homebrew/lib/libvulkan.1.dylib",
        ],
        open_fallback: None,
        well_known: &[
            "/usr/local/lib/libMoltenVK.dylib",
            "/opt/homebrew/lib/libMoltenVK.dylib",
            "/usr/local/lib/libvulkan_kosmickrisp.dylib",
            "/opt/homebrew/lib/libvulkan_kosmickrisp.dylib",
        ],
        last_resort: None,
        present_only: true,
    };
    /// Windows, on every architecture: ncnn's per-architecture driver lists
    /// are never loaded (see the module docs).
    pub const WINDOWS: Self = Self {
        system: &["vulkan-1.dll"],
        open_fallback: None,
        well_known: &[],
        last_resort: Some("momoten.dll"),
        present_only: false,
    };

    /// The names for the platform this was built for.
    pub const fn current() -> Self {
        if cfg!(target_vendor = "apple") {
            Self::APPLE
        } else if cfg!(windows) {
            Self::WINDOWS
        } else {
            Self::LINUX
        }
    }
}

/// One library to open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attempt {
    /// A bare file name, which the platform's library search resolves, or a
    /// path.
    pub library: PathBuf,
    /// The step of the search it belongs to.
    pub step: VulkanSearchStep,
    /// Tried only where a file exists at this path (see
    /// [`SearchNames::present_only`]).
    pub if_present: bool,
}

/// ncnn's search for a Vulkan library, in order. A driver the caller names
/// is the whole plan: ncnn tries nothing else when it fails. ncnn's habit of
/// opening [`SearchNames::open_fallback`] when the system loader fails to
/// open is applied by [`first_usable`], not listed here; attempts marked
/// [`Attempt::if_present`] are listed whether or not their file exists
/// ([`present`] passes over the missing ones).
///
/// `env` reads an environment variable and `read` a file (an ICD manifest),
/// so the plan can be computed for any environment.
pub fn search_plan(
    explicit: Option<&Path>,
    names: SearchNames,
    env: &dyn Fn(&str) -> Option<OsString>,
    read: &dyn Fn(&Path) -> Option<Vec<u8>>,
) -> Vec<Attempt> {
    if let Some(library) = explicit.filter(|p| !p.as_os_str().is_empty()) {
        return vec![Attempt {
            library: library.to_path_buf(),
            step: VulkanSearchStep::Explicit,
            if_present: false,
        }];
    }
    let driver = icd_env_driver(env, read)
        .map(|p| (p, VulkanSearchStep::IcdManifest))
        .or_else(|| {
            env("NCNN_VULKAN_DRIVER")
                .filter(|v| !v.is_empty())
                .map(|v| (PathBuf::from(v), VulkanSearchStep::NcnnEnv))
        });
    let mut plan: Vec<Attempt> = driver
        .into_iter()
        .map(|(library, step)| Attempt {
            library,
            step,
            if_present: false,
        })
        .collect();
    plan.extend(names.system.iter().map(|n| Attempt {
        library: PathBuf::from(n),
        step: VulkanSearchStep::System,
        if_present: names.present_only,
    }));
    plan.extend(names.well_known.iter().map(|n| Attempt {
        library: PathBuf::from(n),
        step: VulkanSearchStep::WellKnownDriver,
        if_present: names.present_only,
    }));
    plan.extend(names.last_resort.map(|n| Attempt {
        library: PathBuf::from(n),
        step: VulkanSearchStep::LastResort,
        if_present: false,
    }));
    plan
}

/// `plan` split as ncnn goes through it: the attempts it makes, in order,
/// and those it passes over because they are marked
/// [`Attempt::if_present`] and `exists` finds no file at their path.
pub fn present(plan: Vec<Attempt>, exists: &dyn Fn(&Path) -> bool) -> (Vec<Attempt>, Vec<Attempt>) {
    plan.into_iter()
        .partition(|a| !a.if_present || exists(&a.library))
}

/// The libraries [`enumerate`] tries for `explicit` in this process's
/// environment and file system, in order (without the open fallback):
/// `explicit` alone when it is given. When `explicit` is not a file,
/// [`enumerate`] tries none of them.
pub fn loader_candidates(explicit: Option<&Path>) -> Vec<PathBuf> {
    let plan = search_plan(
        explicit,
        SearchNames::current(),
        &|k| std::env::var_os(k),
        &read_manifest,
    );
    present(plan, &|p: &Path| p.exists())
        .0
        .into_iter()
        .map(|a| a.library)
        .collect()
}

fn read_manifest(path: &Path) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .ok()?
        .take(MANIFEST_LIMIT)
        .read_to_end(&mut bytes)
        .ok()?;
    Some(bytes)
}

/// The driver that the ICD manifest named by `VK_ICD_FILENAMES` (else
/// `VK_DRIVER_FILES`) points at, read the way ncnn reads it: the variable is
/// one file (a list of several opens nothing), and the first
/// `"library_path"` line wins.
fn icd_env_driver(
    env: &dyn Fn(&str) -> Option<OsString>,
    read: &dyn Fn(&Path) -> Option<Vec<u8>>,
) -> Option<PathBuf> {
    let manifest = env("VK_ICD_FILENAMES").or_else(|| env("VK_DRIVER_FILES"))?;
    let text = read(Path::new(&manifest))?;
    let library = manifest_library_path(&text)?;
    Some(resolve_manifest_library(&os_bytes(&manifest), &library))
}

/// ncnn's manifest parser: the file in `fgets(line, 256)` pieces, each
/// matched against `sscanf(" \"library_path\" : \"%255[^\"]\"")`.
fn manifest_library_path(text: &[u8]) -> Option<Vec<u8>> {
    let mut rest = text;
    while !rest.is_empty() {
        let limit = rest.len().min(255);
        let end = rest[..limit]
            .iter()
            .position(|b| *b == b'\n')
            .map_or(limit, |i| i + 1);
        let (line, tail) = rest.split_at(end);
        rest = tail;
        if let Some(path) = scan_library_path(line) {
            return Some(path);
        }
    }
    None
}

fn skip_space(s: &[u8]) -> &[u8] {
    let n = s
        .iter()
        .take_while(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\x0b' | b'\x0c' | b'\r'))
        .count();
    &s[n..]
}

/// `sscanf(line, " \"library_path\" : \"%255[^\"]\"", path) == 1`.
fn scan_library_path(line: &[u8]) -> Option<Vec<u8>> {
    // A C string ends at the first NUL.
    let line = line.split(|b| *b == 0).next().unwrap_or_default();
    let s = skip_space(line).strip_prefix(b"\"library_path\"")?;
    let s = skip_space(s).strip_prefix(b":")?;
    let s = skip_space(s).strip_prefix(b"\"")?;
    let n = s.iter().take(255).take_while(|b| **b != b'"').count();
    (n > 0).then(|| s[..n].to_vec())
}

/// A manifest's `library_path` as ncnn resolves it: relative to the
/// manifest's directory when it starts with `.`, or when it holds a
/// directory separator but is neither absolute nor drive-qualified; used as
/// it is otherwise (a file name the platform searches, or an absolute path).
fn resolve_manifest_library(manifest: &[u8], library: &[u8]) -> PathBuf {
    let first = library.first().copied().unwrap_or_default();
    let relative = first == b'.'
        || (first != b'/'
            && !library.contains(&b':')
            && library.iter().any(|b| matches!(b, b'/' | b'\\')));
    if !relative {
        return path_from_bytes(library.to_vec());
    }
    let dir = manifest
        .iter()
        .rposition(|b| matches!(b, b'/' | b'\\'))
        .map_or_else(|| b"./".to_vec(), |i| manifest[..=i].to_vec());
    path_from_bytes([dir.as_slice(), library].concat())
}

#[cfg(unix)]
fn os_bytes(s: &OsStr) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt as _;
    s.as_bytes().to_vec()
}

#[cfg(not(unix))]
fn os_bytes(s: &OsStr) -> Vec<u8> {
    s.to_string_lossy().into_owned().into_bytes()
}

#[cfg(unix)]
fn path_from_bytes(bytes: Vec<u8>) -> PathBuf {
    use std::os::unix::ffi::OsStringExt as _;
    PathBuf::from(OsString::from_vec(bytes))
}

#[cfg(not(unix))]
fn path_from_bytes(bytes: Vec<u8>) -> PathBuf {
    let text = String::from_utf8(bytes)
        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
    PathBuf::from(text)
}

/// Why one library could not be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TryError {
    /// It could not be opened (the dynamic linker's message).
    Open(String),
    /// It was not opened: its search would reach the current directory,
    /// which holds a file of that name.
    Refused(String),
    /// It opened, but is not a usable Vulkan library (no entry point, or
    /// the ICD refused the loader interface).
    Unusable(String),
}

/// How a search through a plan went.
#[derive(Debug)]
pub struct SearchOutcome<T> {
    /// The first usable library, with the attempt that found it.
    pub found: Option<(T, Attempt)>,
    /// Every failure on the way, in order.
    pub failures: Vec<(Attempt, TryError)>,
}

/// Try `plan` in order, with ncnn's rules: when the system loader fails to
/// open (but not when it opened and proved unusable), `open_fallback` is
/// tried next; a library that failed once is not tried again, since ncnn
/// would fail on it the same way; the first usable library ends the
/// search.
pub fn first_usable<T>(
    plan: &[Attempt],
    open_fallback: Option<&str>,
    try_one: &mut dyn FnMut(&Path) -> Result<T, TryError>,
) -> SearchOutcome<T> {
    // Each library that failed, and whether it opened before it failed.
    let mut failed: BTreeMap<PathBuf, bool> = BTreeMap::new();
    let mut failures = Vec::new();
    for attempt in plan {
        let opened = if let Some(&opened) = failed.get(&attempt.library) {
            opened
        } else {
            match try_one(&attempt.library) {
                Ok(found) => {
                    return SearchOutcome {
                        found: Some((found, attempt.clone())),
                        failures,
                    };
                }
                Err(e) => {
                    let opened = matches!(e, TryError::Unusable(_));
                    failed.insert(attempt.library.clone(), opened);
                    failures.push((attempt.clone(), e));
                    opened
                }
            }
        };
        if opened || attempt.step != VulkanSearchStep::System {
            continue;
        }
        let Some(fallback) = open_fallback.map(PathBuf::from) else {
            continue;
        };
        if failed.contains_key(&fallback) {
            continue;
        }
        let next = Attempt {
            library: fallback,
            step: VulkanSearchStep::System,
            if_present: false,
        };
        match try_one(&next.library) {
            Ok(found) => {
                return SearchOutcome {
                    found: Some((found, next)),
                    failures,
                };
            }
            Err(e) => {
                failed.insert(next.library.clone(), matches!(e, TryError::Unusable(_)));
                failures.push((next, e));
            }
        }
    }
    SearchOutcome {
        found: None,
        failures,
    }
}

/// A library that loaded, with its entry point.
struct Opened {
    lib: Library,
    gipa: vk::PFN_vkGetInstanceProcAddr,
    kind: VulkanLibraryKind,
}

/// Open `library` the way the module docs describe. `cwd` is the current
/// directory (Apple refuses bare names it holds).
fn open(library: &Path, cwd: Option<&Path>) -> Result<Library, TryError> {
    let bare = library.parent().is_some_and(|p| p.as_os_str().is_empty());
    if cfg!(target_vendor = "apple")
        && bare
        && let Some(dir) = cwd
        && dir.join(library).exists()
    {
        return Err(TryError::Refused(format!(
            "{} was not loaded by name: the current directory holds a file of that name, \
             which a search by name (ncnn's included) can load. If it is the Vulkan driver to \
             use, set KINOLIFT_VULKAN_DRIVER to its full path; if not, run Kinolift from a \
             directory that does not hold it",
            library.display()
        )));
    }
    // A relative path is relative to the current directory, for dlopen and
    // LoadLibrary alike; make that explicit.
    let target = if bare || library.is_absolute() {
        library.to_path_buf()
    } else {
        std::path::absolute(library).unwrap_or_else(|_| library.to_path_buf())
    };
    open_os(&target).map_err(|e| TryError::Open(e.to_string()))
}

fn open_os(path: &Path) -> Result<Library, libloading::Error> {
    #[cfg(windows)]
    {
        use libloading::os::windows::{LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, Library as WinLib};
        // SAFETY: loading a Vulkan loader or driver, whose DllMain only
        // initialises its own state.
        unsafe { WinLib::load_with_flags(path, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) }
            .map(Library::from)
    }
    #[cfg(not(windows))]
    {
        use libloading::os::unix::{Library as UnixLib, RTLD_LOCAL, RTLD_NOW};
        // ncnn's flags. `Library::new` binds lazily, which would load a
        // library with an unresolvable symbol that ncnn refuses, and crash
        // the probe when that symbol is first called.
        // SAFETY: loading a Vulkan loader or driver; its initialisers only
        // set up its own state.
        unsafe { UnixLib::open(Some(path), RTLD_NOW | RTLD_LOCAL) }.map(Library::from)
    }
}

/// The library's entry point, chosen as ncnn chooses it.
fn entry_point(
    lib: &Library,
) -> Result<(vk::PFN_vkGetInstanceProcAddr, VulkanLibraryKind), TryError> {
    type NegotiateIcdVersion = unsafe extern "system" fn(*mut u32) -> vk::Result;
    // SAFETY: `vk_icdGetInstanceProcAddr` has the `PFN_vkGetInstanceProcAddr`
    // signature in every ICD (Vulkan loader-driver interface).
    let icd = unsafe { lib.get::<vk::PFN_vkGetInstanceProcAddr>(b"vk_icdGetInstanceProcAddr\0") }
        .map(|s| *s);
    if let Ok(gipa) = icd {
        // SAFETY: as above, for `vk_icdNegotiateLoaderICDInterfaceVersion`.
        let negotiate = unsafe {
            lib.get::<NegotiateIcdVersion>(b"vk_icdNegotiateLoaderICDInterfaceVersion\0")
        }
        .map(|s| *s);
        if let Ok(negotiate) = negotiate {
            let mut version = ICD_INTERFACE_VERSION;
            // SAFETY: `version` is a valid `u32` for the duration of the call.
            let result = unsafe { negotiate(&raw mut version) };
            if result != vk::Result::SUCCESS {
                return Err(TryError::Unusable(format!(
                    "vk_icdNegotiateLoaderICDInterfaceVersion({ICD_INTERFACE_VERSION}): {result}"
                )));
            }
        }
        return Ok((gipa, VulkanLibraryKind::Icd));
    }
    // SAFETY: `vkGetInstanceProcAddr` has exactly the
    // `PFN_vkGetInstanceProcAddr` signature in every Vulkan loader.
    unsafe { lib.get::<vk::PFN_vkGetInstanceProcAddr>(b"vkGetInstanceProcAddr\0") }
        .map(|s| (*s, VulkanLibraryKind::Loader))
        .map_err(|_| {
            TryError::Unusable(
                "exports neither vk_icdGetInstanceProcAddr nor vkGetInstanceProcAddr".to_owned(),
            )
        })
}

fn try_library(library: &Path, cwd: Option<&Path>) -> Result<Opened, TryError> {
    let lib = open(library, cwd)?;
    let (gipa, kind) = entry_point(&lib)?;
    Ok(Opened { lib, gipa, kind })
}

/// The file the dynamic linker loaded `symbol` from.
#[cfg(unix)]
fn image_path(symbol: *const c_void) -> Option<String> {
    // SAFETY: an all-zero `Dl_info` is valid (null pointers, which dladdr
    // overwrites or leaves).
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    // SAFETY: dladdr only reads the address and writes `info`.
    if unsafe { libc::dladdr(symbol, &raw mut info) } == 0 || info.dli_fname.is_null() {
        return None;
    }
    // SAFETY: `dli_fname` is a NUL-terminated string owned by the dynamic
    // linker, valid while the image stays loaded, which it does (the caller
    // holds the library).
    Some(
        unsafe { CStr::from_ptr(info.dli_fname) }
            .to_string_lossy()
            .into_owned(),
    )
}

#[cfg(not(unix))]
fn image_path(_symbol: *const c_void) -> Option<String> {
    None
}

/// An opened library. `entry`'s function pointers come from `_lib` and stay
/// valid as long as this struct lives.
struct Loader {
    entry: ash::Entry,
    library: VulkanLibrary,
    _lib: Library,
}

/// The warnings a search's failures deserve: every failure of a library
/// the caller or the environment named, every refusal, and every library
/// that opened but proved unusable. Libraries that are simply absent are
/// expected and only listed if nothing loads.
fn failure_warnings(failures: &[(Attempt, TryError)]) -> Vec<ProbeWarning> {
    failures
        .iter()
        .filter_map(|(a, e)| {
            let path = a.library.display();
            let named = match a.step {
                VulkanSearchStep::Explicit => Some("explicit Vulkan loader".to_owned()),
                VulkanSearchStep::IcdManifest => {
                    Some("Vulkan driver named by the ICD manifest in VK_ICD_FILENAMES or VK_DRIVER_FILES".to_owned())
                }
                VulkanSearchStep::NcnnEnv => Some("Vulkan driver named by NCNN_VULKAN_DRIVER".to_owned()),
                _ => None,
            };
            match (e, named) {
                (TryError::Refused(m), _) => Some(ProbeWarning::new(
                    SourceKind::Vulkan,
                    WarningCode::UnsafeLibrarySearch,
                    m.clone(),
                )),
                (TryError::Open(m), Some(what)) => Some(ProbeWarning::new(
                    SourceKind::Vulkan,
                    WarningCode::LibraryNotFound,
                    format!("{what} {path} could not be loaded: {m}"),
                )),
                (TryError::Unusable(m), Some(what)) => Some(ProbeWarning::new(
                    SourceKind::Vulkan,
                    WarningCode::InitFailed,
                    format!("{what} {path} is not a usable Vulkan library: {m}"),
                )),
                (TryError::Unusable(m), None) => Some(ProbeWarning::new(
                    SourceKind::Vulkan,
                    WarningCode::InitFailed,
                    format!("{path} is not a usable Vulkan library: {m}"),
                )),
                (TryError::Open(_), None) => None,
            }
        })
        .collect()
}

/// What a search that loaded nothing went through: the libraries it tried,
/// each once, and those it passed over because no file was there.
fn nothing_loaded(failures: &[(Attempt, TryError)], absent: &[Attempt]) -> String {
    let mut tried: Vec<String> = Vec::new();
    for (a, _) in failures {
        let name = a.library.display().to_string();
        if !tried.contains(&name) {
            tried.push(name);
        }
    }
    let missing: Vec<String> = absent
        .iter()
        .map(|a| a.library.display().to_string())
        .collect();
    match (tried.is_empty(), missing.is_empty()) {
        (true, true) => "no Vulkan library could be loaded: there was nothing to try".to_owned(),
        (true, false) => format!(
            "no Vulkan library was found (looked for {})",
            missing.join(", ")
        ),
        (false, true) => format!(
            "no Vulkan library could be loaded (tried {})",
            tried.join(", ")
        ),
        (false, false) => format!(
            "no Vulkan library could be loaded (tried {}; not present: {})",
            tried.join(", "),
            missing.join(", ")
        ),
    }
}

/// The failure for a caller's driver that is not a file: `kinolift_ncnn`
/// refuses it before ncnn searches, so the fast tier has no Vulkan.
fn missing_driver(path: &Path) -> VulkanFailure {
    VulkanFailure {
        unavailable: true,
        warning: ProbeWarning::new(
            SourceKind::Vulkan,
            WarningCode::LibraryNotFound,
            format!(
                "the Vulkan driver the fast tier is configured with, {}, is not a file, so the \
                 fast tier cannot use Vulkan",
                path.display()
            ),
        ),
        earlier_warnings: Vec::new(),
        library: None,
    }
}

fn load(explicit: Option<&Path>) -> Result<(Loader, Vec<ProbeWarning>), VulkanFailure> {
    if let Some(path) = explicit.filter(|p| !p.is_file()) {
        return Err(missing_driver(path));
    }
    let names = SearchNames::current();
    let plan = search_plan(explicit, names, &|k| std::env::var_os(k), &read_manifest);
    let (plan, absent) = present(plan, &|p: &Path| p.exists());
    let cwd = std::env::current_dir().ok();
    let SearchOutcome { found, failures } =
        first_usable(&plan, names.open_fallback, &mut |library| {
            try_library(library, cwd.as_deref())
        });
    let warnings = failure_warnings(&failures);
    let Some((opened, attempt)) = found else {
        return Err(VulkanFailure {
            unavailable: true,
            warning: ProbeWarning::new(
                SourceKind::Vulkan,
                WarningCode::LibraryNotFound,
                nothing_loaded(&failures, &absent),
            ),
            earlier_warnings: warnings,
            library: None,
        });
    };
    let path = image_path(opened.gipa as *const c_void)
        .unwrap_or_else(|| attempt.library.display().to_string());
    // SAFETY: `gipa` comes from `opened.lib`, which the returned `Loader`
    // keeps alive for as long as `entry` exists.
    let entry = unsafe {
        ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: opened.gipa,
        })
    };
    Ok((
        Loader {
            entry,
            library: VulkanLibrary {
                path,
                kind: opened.kind,
                found_by: attempt.step,
            },
            _lib: opened.lib,
        },
        warnings,
    ))
}

/// Destroys the instance when dropped.
struct InstanceGuard(ash::Instance);

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        // SAFETY: the instance was created by us, every child object
        // (physical devices) is implicitly owned by it, and nothing uses it
        // after this point.
        unsafe { self.0.destroy_instance(None) };
    }
}

fn c_str(bytes: &[c_char]) -> String {
    let raw: Vec<u8> = bytes
        .iter()
        .take_while(|c| **c != 0)
        .map(|c| u8::from_ne_bytes(c.to_ne_bytes()))
        .collect();
    String::from_utf8_lossy(&raw).trim().to_owned()
}

fn api(major: u32, minor: u32) -> u32 {
    vk::make_api_version(0, major, minor, 0)
}

/// Enumerate Vulkan physical devices through the library ncnn loads.
///
/// `explicit` is the driver the fast tier is configured with: the file
/// `kinolift_fast::catalog::locate_vulkan_driver` found, or the path that is
/// not a file which `kinolift_fast::vulkan_driver` returns when it found
/// none. `None` runs ncnn's own search, which is right only when the lookup
/// leaves the choice to the system (see the module docs). A driver that is
/// named but does not load ends the search, as it does in ncnn.
///
/// # Errors
///
/// [`VulkanFailure`] when `explicit` is not a file, when no library loads,
/// or when no instance can be created.
pub fn enumerate(
    explicit: Option<&Path>,
    os: OsFamily,
) -> Result<VulkanEnumeration, VulkanFailure> {
    let _serial = ENUMERATION.lock().unwrap_or_else(PoisonError::into_inner);
    let (loader, warnings) = load(explicit)?;
    // `loader` keeps the library mapped until the enumeration is done.
    enumerate_with(&loader.entry, &loader.library, warnings, os)
}

/// The names in `commands` that `gipa` returns no function for.
fn missing_commands(
    gipa: vk::PFN_vkGetInstanceProcAddr,
    instance: vk::Instance,
    commands: &[&CStr],
) -> Vec<String> {
    commands
        .iter()
        // SAFETY: `gipa` is a loaded entry point, `instance` is null or a
        // live instance of it, and every name is NUL-terminated.
        .filter(|c| unsafe { gipa(instance, c.as_ptr()) }.is_none())
        .map(|c| c.to_string_lossy().into_owned())
        .collect()
}

fn incomplete_driver(
    library: &VulkanLibrary,
    missing: &[String],
    scope: &str,
    earlier_warnings: Vec<ProbeWarning>,
) -> VulkanFailure {
    VulkanFailure {
        unavailable: false,
        warning: ProbeWarning::new(
            SourceKind::Vulkan,
            WarningCode::InitFailed,
            format!("{} returned no {}{scope}", library.path, missing.join(", ")),
        ),
        earlier_warnings,
        library: Some(library.clone()),
    }
}

/// [`enumerate`] once `library` is loaded as `entry`.
fn enumerate_with(
    entry: &ash::Entry,
    library: &VulkanLibrary,
    mut warnings: Vec<ProbeWarning>,
    os: OsFamily,
) -> Result<VulkanEnumeration, VulkanFailure> {
    let gipa = entry.static_fn().get_instance_proc_addr;
    let missing = missing_commands(gipa, vk::Instance::null(), &GLOBAL_COMMANDS);
    if !missing.is_empty() {
        return Err(incomplete_driver(library, &missing, "", warnings));
    }
    // SAFETY: valid entry; these global queries have no preconditions, and
    // `vkEnumerateInstanceVersion` is looked up before it is called.
    let instance_version = unsafe { entry.try_enumerate_instance_version() }
        .ok()
        .flatten()
        .unwrap_or(vk::API_VERSION_1_0);
    // SAFETY: as above; the command was checked.
    let exts = unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
    let has_ext = |n: &CStr| exts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));

    let mut enabled: Vec<*const c_char> = Vec::new();
    let mut flags = vk::InstanceCreateFlags::empty();
    if has_ext(vk::KHR_PORTABILITY_ENUMERATION_NAME) {
        enabled.push(vk::KHR_PORTABILITY_ENUMERATION_NAME.as_ptr());
        flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
    }
    let core11 = instance_version >= api(1, 1);
    let props2_khr = !core11 && has_ext(vk::KHR_GET_PHYSICAL_DEVICE_PROPERTIES2_NAME);
    if props2_khr {
        enabled.push(vk::KHR_GET_PHYSICAL_DEVICE_PROPERTIES2_NAME.as_ptr());
    }
    let api_version = if core11 {
        instance_version.min(api(1, 3))
    } else {
        vk::API_VERSION_1_0
    };
    let app = vk::ApplicationInfo::default()
        .application_name(c"kinolift-hw")
        .engine_name(c"kinolift")
        .api_version(api_version);
    let info = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .enabled_extension_names(&enabled)
        .flags(flags);
    // SAFETY: `info` and everything it points to outlive the call.
    let instance = match unsafe { entry.create_instance(&info, None) } {
        Ok(i) => i,
        Err(e) => {
            return Err(VulkanFailure {
                unavailable: e == vk::Result::ERROR_INCOMPATIBLE_DRIVER,
                warning: ProbeWarning::new(
                    SourceKind::Vulkan,
                    WarningCode::InitFailed,
                    format!("vkCreateInstance via {}: {e}", library.path),
                ),
                earlier_warnings: warnings,
                library: Some(library.clone()),
            });
        }
    };
    let missing = missing_commands(gipa, instance.handle(), &REQUIRED_COMMANDS);
    if !missing.is_empty() {
        if !missing.iter().any(|c| c == "vkDestroyInstance") {
            // SAFETY: the instance has no child objects yet.
            unsafe { instance.destroy_instance(None) };
        }
        return Err(incomplete_driver(
            library,
            &missing,
            " for its instance",
            warnings,
        ));
    }
    let has_all =
        |commands: &[&CStr]| missing_commands(gipa, instance.handle(), commands).is_empty();
    let core11 = core11 && has_all(&CORE11_COMMANDS);
    let props2_khr = props2_khr && has_all(&KHR2_COMMANDS);
    let instance = InstanceGuard(instance);
    let khr = props2_khr
        .then(|| ash::khr::get_physical_device_properties2::Instance::new(entry, &instance.0));
    let ctx = Ctx {
        instance: &instance.0,
        khr: khr.as_ref(),
        core11,
        app_api: api_version,
        os,
    };

    // SAFETY: valid instance.
    let pds = match unsafe { instance.0.enumerate_physical_devices() } {
        Ok(p) => p,
        Err(e) => {
            warnings.push(ProbeWarning::new(
                SourceKind::Vulkan,
                WarningCode::QueryFailed,
                format!("vkEnumeratePhysicalDevices: {e}"),
            ));
            Vec::new()
        }
    };
    let devices = describe_all(&ctx, &pds, library).unwrap_or_else(|w| {
        warnings.push(w);
        Vec::new()
    });
    Ok(VulkanEnumeration {
        devices,
        warnings,
        library: library.clone(),
    })
}

/// Describe `pds` as ncnn lists them, or say why ncnn lists none: it fails
/// to start when there are too many devices or when one of them cannot list
/// its extensions.
fn describe_all(
    ctx: &Ctx<'_>,
    pds: &[vk::PhysicalDevice],
    library: &VulkanLibrary,
) -> Result<Vec<VulkanDevice>, ProbeWarning> {
    if pds.len() > NCNN_MAX_GPU_COUNT {
        return Err(ProbeWarning::new(
            SourceKind::Vulkan,
            WarningCode::TooManyVulkanDevices,
            format!(
                "{} lists {} Vulkan devices, and ncnn fails to start with more than \
                 {NCNN_MAX_GPU_COUNT}, so the fast tier cannot use any of them; naming one \
                 driver's ICD manifest in VK_ICD_FILENAMES limits the list to that driver's \
                 devices",
                library.path,
                pds.len()
            ),
        ));
    }
    let extensions = pds
        .iter()
        .enumerate()
        .map(|(i, pd)| {
            // SAFETY: `pd` was returned by vkEnumeratePhysicalDevices on this
            // live instance.
            unsafe { ctx.instance.enumerate_device_extension_properties(*pd) }.map_err(|e| {
                ProbeWarning::new(
                    SourceKind::Vulkan,
                    WarningCode::QueryFailed,
                    format!(
                        "vkEnumerateDeviceExtensionProperties failed for Vulkan device {i} \
                         ({e}), and ncnn fails to start when it does, so the fast tier cannot \
                         use any device"
                    ),
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(pds
        .iter()
        .zip(&extensions)
        .zip(0..)
        .map(|((pd, exts), index)| ctx.describe(*pd, index, exts))
        .collect())
}

/// [`enumerate`] without the library record.
///
/// # Errors
///
/// As [`enumerate`].
pub fn collect(
    explicit: Option<&Path>,
    os: OsFamily,
) -> Result<(Vec<VulkanDevice>, Vec<ProbeWarning>), VulkanFailure> {
    enumerate(explicit, os).map(|e| (e.devices, e.warnings))
}

struct Ctx<'a> {
    instance: &'a ash::Instance,
    khr: Option<&'a ash::khr::get_physical_device_properties2::Instance>,
    core11: bool,
    /// `VkApplicationInfo::apiVersion` the instance was created with.
    app_api: u32,
    os: OsFamily,
}

impl Ctx<'_> {
    #[allow(
        clippy::too_many_lines,
        reason = "one linear query sequence per device"
    )]
    /// Describe `pd`, the device at `index`, which lists `dev_exts`.
    fn describe(
        &self,
        pd: vk::PhysicalDevice,
        index: u32,
        dev_exts: &[vk::ExtensionProperties],
    ) -> VulkanDevice {
        let inst = self.instance;
        // SAFETY (every query below): `pd` was returned by
        // vkEnumeratePhysicalDevices on this live instance, and each output
        // structure chain only contains structures whose extension (or core
        // version) the device reports, as the spec requires.
        let props = unsafe { inst.get_physical_device_properties(pd) };
        let has = |n: &CStr| {
            dev_exts
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(n))
        };
        // Core structures are usable up to the effective version, the
        // lower of the device's and the one the instance asked for (spec
        // "Extending Physical Device Core Functionality").
        let effective = props.api_version.min(self.app_api);
        let dev11 = effective >= api(1, 1);
        let dev12 = effective >= api(1, 2);
        let core_p2 = self.core11 && dev11;
        let can_p2 = core_p2 || self.khr.is_some();

        let want_driver = dev12 || has(vk::KHR_DRIVER_PROPERTIES_NAME);
        let want_pci = has(vk::EXT_PCI_BUS_INFO_NAME);
        let want_budget = has(vk::EXT_MEMORY_BUDGET_NAME);
        let want_f16 = dev12 || has(vk::KHR_SHADER_FLOAT16_INT8_NAME);

        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut got_ext_props = false;
        if can_p2 {
            let mut p2 = vk::PhysicalDeviceProperties2::default();
            if core_p2 {
                p2 = p2.push_next(&mut id);
            }
            if want_driver {
                p2 = p2.push_next(&mut drv);
            }
            if want_pci {
                p2 = p2.push_next(&mut pci);
            }
            if core_p2 {
                unsafe { inst.get_physical_device_properties2(pd, &mut p2) };
            } else if let Some(k) = self.khr {
                unsafe { k.get_physical_device_properties2(pd, &mut p2) };
            }
            got_ext_props = true;
        }

        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mem = if can_p2 && want_budget {
            let mut m2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            if core_p2 {
                unsafe { inst.get_physical_device_memory_properties2(pd, &mut m2) };
            } else if let Some(k) = self.khr {
                unsafe { k.get_physical_device_memory_properties2(pd, &mut m2) };
            }
            m2.memory_properties
        } else {
            unsafe { inst.get_physical_device_memory_properties(pd) }
        };
        let budget_valid = can_p2 && want_budget;

        let (mut shader_float16, mut shader_int8) = (None, None);
        if can_p2 && want_f16 {
            let mut f16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f16);
            if core_p2 {
                unsafe { inst.get_physical_device_features2(pd, &mut f2) };
            } else if let Some(k) = self.khr {
                unsafe { k.get_physical_device_features2(pd, &mut f2) };
            }
            shader_float16 = Some(f16.shader_float16 == vk::TRUE);
            shader_int8 = Some(f16.shader_int8 == vk::TRUE);
        }

        let queues = unsafe { inst.get_physical_device_queue_family_properties(pd) };
        let has_compute_queue = queues
            .iter()
            .any(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && q.queue_count > 0);

        let heap_count = usize::try_from(mem.memory_heap_count)
            .unwrap_or(0)
            .min(vk::MAX_MEMORY_HEAPS);
        let heaps: Vec<VulkanHeap> = (0..heap_count)
            .map(|i| {
                let h = mem.memory_heaps[i];
                VulkanHeap {
                    size_bytes: h.size,
                    device_local: h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                    budget_bytes: budget_valid
                        .then(|| budget.heap_budget[i])
                        .filter(|b| *b > 0),
                    usage_bytes: budget_valid.then(|| budget.heap_usage[i]),
                }
            })
            .collect();
        let device_local_bytes = heaps
            .iter()
            .filter(|h| h.device_local)
            .fold(0u64, |a, h| a.saturating_add(h.size_bytes));

        // 0 is not a valid VkDriverId: the driver left the structure alone.
        let driver_id = (got_ext_props && want_driver)
            .then(|| VulkanDriverId(drv.driver_id.as_raw().cast_unsigned()))
            .filter(|d| d.0 != 0);
        let name = props.device_name_as_c_str().map_or_else(
            |_| c_str(&props.device_name),
            |c| c.to_string_lossy().trim().to_owned(),
        );

        VulkanDevice {
            index,
            name,
            api_version: decode_vulkan_api_version(props.api_version),
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            device_type: VulkanDeviceType::from_raw(props.device_type.as_raw()),
            driver_version_raw: props.driver_version,
            driver_version: decode_vulkan_driver_version(
                props.vendor_id,
                driver_id,
                props.driver_version,
                self.os,
            ),
            driver_id,
            driver_name: driver_id
                .map(|_| c_str(&drv.driver_name))
                .filter(|s| !s.is_empty()),
            driver_info: driver_id
                .map(|_| c_str(&drv.driver_info))
                .filter(|s| !s.is_empty()),
            device_uuid: (got_ext_props && core_p2)
                .then(|| uuid_from_bytes(&id.device_uuid))
                .flatten(),
            luid: (got_ext_props && core_p2 && id.device_luid_valid == vk::TRUE)
                .then(|| Luid::from_bytes(id.device_luid)),
            pci_bus: (got_ext_props && want_pci)
                .then(|| {
                    Some(PciAddress {
                        domain: pci.pci_domain,
                        bus: u8::try_from(pci.pci_bus).ok()?,
                        device: u8::try_from(pci.pci_device).ok().filter(|d| *d < 32)?,
                        function: u8::try_from(pci.pci_function).ok().filter(|f| *f < 8)?,
                    })
                })
                .flatten(),
            has_compute_queue,
            device_local_bytes,
            heaps,
            memory_budget: budget_valid,
            portability_subset: has(vk::KHR_PORTABILITY_SUBSET_NAME),
            shader_float16,
            shader_int8,
        }
    }
}

#[cfg(test)]
mod ncnn_source;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// A Vulkan driver in a few functions: `DEVICES` Vulkan 1.1 physical
    /// devices (handles from `0x2000` up), each with a compute queue and a
    /// 4 GiB device-local heap; the one whose handle is `BROKEN` cannot list
    /// its extensions. It hands out only the commands the calling thread
    /// lists in `PROVIDED`.
    mod fake {
        use ash::vk::{self, Handle as _};
        use std::cell::{Cell, RefCell};
        use std::ffi::{CStr, c_char};

        thread_local! {
            pub static PROVIDED: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
            pub static DESTROYED: Cell<usize> = const { Cell::new(0) };
            pub static DEVICES: Cell<u32> = const { Cell::new(1) };
            pub static BROKEN: Cell<u64> = const { Cell::new(0) };
        }

        type Void = unsafe extern "system" fn();

        pub unsafe extern "system" fn gipa(
            _instance: vk::Instance,
            name: *const c_char,
        ) -> vk::PFN_vkVoidFunction {
            // SAFETY: Vulkan passes NUL-terminated command names.
            let name = unsafe { CStr::from_ptr(name) }.to_str().unwrap_or_default();
            if !PROVIDED.with_borrow(|p| p.contains(&name)) {
                return None;
            }
            // SAFETY: every arm casts a function to the type-erased pointer
            // `vkGetInstanceProcAddr` returns; callers cast it back to the
            // command's own type before calling it.
            let f = unsafe {
                match name {
                    "vkCreateInstance" => {
                        std::mem::transmute::<vk::PFN_vkCreateInstance, Void>(create_instance)
                    }
                    "vkEnumerateInstanceVersion" => std::mem::transmute::<
                        vk::PFN_vkEnumerateInstanceVersion,
                        Void,
                    >(instance_version),
                    "vkEnumerateInstanceExtensionProperties" => {
                        std::mem::transmute::<vk::PFN_vkEnumerateInstanceExtensionProperties, Void>(
                            instance_extensions,
                        )
                    }
                    "vkDestroyInstance" => {
                        std::mem::transmute::<vk::PFN_vkDestroyInstance, Void>(destroy_instance)
                    }
                    "vkEnumeratePhysicalDevices" => std::mem::transmute::<
                        vk::PFN_vkEnumeratePhysicalDevices,
                        Void,
                    >(physical_devices),
                    "vkGetPhysicalDeviceProperties" => std::mem::transmute::<
                        vk::PFN_vkGetPhysicalDeviceProperties,
                        Void,
                    >(properties),
                    "vkEnumerateDeviceExtensionProperties" => {
                        std::mem::transmute::<vk::PFN_vkEnumerateDeviceExtensionProperties, Void>(
                            device_extensions,
                        )
                    }
                    "vkGetPhysicalDeviceMemoryProperties" => std::mem::transmute::<
                        vk::PFN_vkGetPhysicalDeviceMemoryProperties,
                        Void,
                    >(memory),
                    "vkGetPhysicalDeviceQueueFamilyProperties" => std::mem::transmute::<
                        vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties,
                        Void,
                    >(queues),
                    _ => return None,
                }
            };
            Some(f)
        }

        unsafe extern "system" fn create_instance(
            _info: *const vk::InstanceCreateInfo<'_>,
            _allocator: *const vk::AllocationCallbacks<'_>,
            instance: *mut vk::Instance,
        ) -> vk::Result {
            // SAFETY: Vulkan passes a writable handle.
            unsafe { *instance = vk::Instance::from_raw(0x1000) };
            vk::Result::SUCCESS
        }

        unsafe extern "system" fn instance_version(version: *mut u32) -> vk::Result {
            // SAFETY: as above.
            unsafe { *version = vk::API_VERSION_1_1 };
            vk::Result::SUCCESS
        }

        unsafe extern "system" fn instance_extensions(
            _layer: *const c_char,
            count: *mut u32,
            _properties: *mut vk::ExtensionProperties,
        ) -> vk::Result {
            // SAFETY: as above.
            unsafe { *count = 0 };
            vk::Result::SUCCESS
        }

        unsafe extern "system" fn destroy_instance(
            _instance: vk::Instance,
            _allocator: *const vk::AllocationCallbacks<'_>,
        ) {
            DESTROYED.with(|d| d.set(d.get() + 1));
        }

        unsafe extern "system" fn physical_devices(
            _instance: vk::Instance,
            count: *mut u32,
            devices: *mut vk::PhysicalDevice,
        ) -> vk::Result {
            let total = DEVICES.with(Cell::get);
            // SAFETY: Vulkan's two-call idiom: a writable count, and a
            // buffer of `*count` devices unless null.
            unsafe {
                if devices.is_null() {
                    *count = total;
                    return vk::Result::SUCCESS;
                }
                let written = (*count).min(total);
                let out =
                    std::slice::from_raw_parts_mut(devices, usize::try_from(written).unwrap_or(0));
                for (slot, raw) in out.iter_mut().zip(0x2000_u64..) {
                    *slot = vk::PhysicalDevice::from_raw(raw);
                }
                *count = written;
                if written < total {
                    vk::Result::INCOMPLETE
                } else {
                    vk::Result::SUCCESS
                }
            }
        }

        unsafe extern "system" fn properties(
            _device: vk::PhysicalDevice,
            properties: *mut vk::PhysicalDeviceProperties,
        ) {
            let mut p = vk::PhysicalDeviceProperties {
                api_version: vk::API_VERSION_1_1,
                vendor_id: 0x10de,
                device_id: 0x2684,
                device_type: vk::PhysicalDeviceType::DISCRETE_GPU,
                ..Default::default()
            };
            for (d, s) in p.device_name.iter_mut().zip(b"Fake GPU") {
                *d = c_char::from_ne_bytes([*s]);
            }
            // SAFETY: Vulkan passes a writable structure.
            unsafe { *properties = p };
        }

        unsafe extern "system" fn device_extensions(
            device: vk::PhysicalDevice,
            _layer: *const c_char,
            count: *mut u32,
            _properties: *mut vk::ExtensionProperties,
        ) -> vk::Result {
            if device.as_raw() == BROKEN.with(Cell::get) {
                return vk::Result::ERROR_INITIALIZATION_FAILED;
            }
            // SAFETY: as above.
            unsafe { *count = 0 };
            vk::Result::SUCCESS
        }

        unsafe extern "system" fn memory(
            _device: vk::PhysicalDevice,
            memory: *mut vk::PhysicalDeviceMemoryProperties,
        ) {
            let mut m = vk::PhysicalDeviceMemoryProperties {
                memory_heap_count: 1,
                ..Default::default()
            };
            m.memory_heaps[0] = vk::MemoryHeap {
                size: 4 << 30,
                flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
            };
            // SAFETY: as above.
            unsafe { *memory = m };
        }

        unsafe extern "system" fn queues(
            _device: vk::PhysicalDevice,
            count: *mut u32,
            families: *mut vk::QueueFamilyProperties,
        ) {
            // SAFETY: the two-call idiom, as for `physical_devices`.
            unsafe {
                if !families.is_null() && *count >= 1 {
                    *families = vk::QueueFamilyProperties {
                        queue_flags: vk::QueueFlags::COMPUTE,
                        queue_count: 1,
                        ..Default::default()
                    };
                }
                *count = 1;
            }
        }
    }

    /// Every command [`fake`] has.
    const FAKE_COMMANDS: [&str; 9] = [
        "vkCreateInstance",
        "vkEnumerateInstanceVersion",
        "vkEnumerateInstanceExtensionProperties",
        "vkDestroyInstance",
        "vkEnumeratePhysicalDevices",
        "vkGetPhysicalDeviceProperties",
        "vkEnumerateDeviceExtensionProperties",
        "vkGetPhysicalDeviceMemoryProperties",
        "vkGetPhysicalDeviceQueueFamilyProperties",
    ];

    /// Enumerate through [`fake`] with `provided` commands; also returns how
    /// many instances the driver destroyed.
    fn enumerate_fake(
        provided: &[&'static str],
    ) -> (Result<VulkanEnumeration, VulkanFailure>, usize) {
        enumerate_fake_devices(provided, 1, 0)
    }

    /// [`enumerate_fake`] with `devices` physical devices, of which the one
    /// with handle `broken` (0: none) cannot list its extensions.
    fn enumerate_fake_devices(
        provided: &[&'static str],
        devices: u32,
        broken: u64,
    ) -> (Result<VulkanEnumeration, VulkanFailure>, usize) {
        fake::PROVIDED.with_borrow_mut(|p| *p = provided.to_vec());
        fake::DESTROYED.with(|d| d.set(0));
        fake::DEVICES.with(|d| d.set(devices));
        fake::BROKEN.with(|b| b.set(broken));
        // SAFETY: `fake::gipa` is a function of this program; no library has
        // to stay loaded for it.
        let entry = unsafe {
            ash::Entry::from_static_fn(ash::StaticFn {
                get_instance_proc_addr: fake::gipa,
            })
        };
        let library = VulkanLibrary {
            path: "fake-vulkan".to_owned(),
            kind: VulkanLibraryKind::Icd,
            found_by: VulkanSearchStep::Explicit,
        };
        let result = enumerate_with(&entry, &library, Vec::new(), OsFamily::Linux);
        (result, fake::DESTROYED.with(std::cell::Cell::get))
    }

    /// The fake reports Vulkan 1.1 but has none of the 1.1 commands, so it
    /// is queried with Vulkan 1.0 commands only; calling a missing command
    /// would abort the process.
    #[test]
    fn drivers_are_queried_only_through_commands_they_provide() {
        let (result, destroyed) = enumerate_fake(&FAKE_COMMANDS);
        let e = result.expect("the fake enumerates");
        assert_eq!(e.devices.len(), 1);
        let d = &e.devices[0];
        assert_eq!((d.name.as_str(), d.vendor_id), ("Fake GPU", 0x10de));
        assert!(d.has_compute_queue);
        assert_eq!(d.device_local_bytes, 4 << 30);
        assert_eq!(destroyed, 1, "the instance is destroyed");
        // Without vkEnumerateInstanceVersion: a Vulkan 1.0 instance.
        let without: Vec<_> = FAKE_COMMANDS
            .into_iter()
            .filter(|c| *c != "vkEnumerateInstanceVersion")
            .collect();
        assert_eq!(enumerate_fake(&without).0.expect("1.0").devices.len(), 1);
    }

    #[test]
    fn a_driver_without_a_required_command_is_reported() {
        for missing in FAKE_COMMANDS {
            if missing == "vkEnumerateInstanceVersion" {
                continue;
            }
            let provided: Vec<_> = FAKE_COMMANDS
                .into_iter()
                .filter(|c| *c != missing)
                .collect();
            let (result, destroyed) = enumerate_fake(&provided);
            let f = result.expect_err(missing);
            assert_eq!(f.warning.code, WarningCode::InitFailed, "{missing}");
            assert!(
                f.warning.message.starts_with("fake-vulkan returned no ")
                    && f.warning.message.contains(missing),
                "{}",
                f.warning.message
            );
            assert_eq!(f.library.map(|l| l.path).as_deref(), Some("fake-vulkan"));
            // An instance that was created is destroyed, when it can be.
            let created = !matches!(
                missing,
                "vkCreateInstance" | "vkEnumerateInstanceExtensionProperties"
            );
            let can_destroy = missing != "vkDestroyInstance";
            assert_eq!(destroyed, usize::from(created && can_destroy), "{missing}");
        }
    }

    /// ncnn asks Vulkan for at most 32 devices and fails to start when it
    /// gets `VK_INCOMPLETE`, so with 33 the fast tier has no GPU: the probe
    /// lists none and says why. With 32 every device is listed, in order.
    #[test]
    fn more_devices_than_ncnn_starts_with_are_not_listed() {
        let limit = u32::try_from(NCNN_MAX_GPU_COUNT).expect("small");
        let (result, destroyed) = enumerate_fake_devices(&FAKE_COMMANDS, limit, 0);
        let e = result.expect("32 devices enumerate");
        assert_eq!(e.devices.len(), NCNN_MAX_GPU_COUNT);
        assert!(
            e.devices
                .iter()
                .enumerate()
                .all(|(i, d)| d.index as usize == i)
        );
        assert!(e.warnings.is_empty(), "{:?}", e.warnings);
        assert_eq!(destroyed, 1);

        let (result, destroyed) = enumerate_fake_devices(&FAKE_COMMANDS, limit + 1, 0);
        let e = result.expect("the library and instance are fine");
        assert!(e.devices.is_empty(), "{} listed", e.devices.len());
        assert_eq!(e.library.path, "fake-vulkan");
        assert_eq!(e.warnings.len(), 1, "{:?}", e.warnings);
        assert_eq!(e.warnings[0].code, WarningCode::TooManyVulkanDevices);
        assert!(
            e.warnings[0].message.contains("33 Vulkan devices"),
            "{}",
            e.warnings[0].message
        );
        assert_eq!(destroyed, 1, "the instance is destroyed");
    }

    /// ncnn fails to start when any device cannot list its extensions, so
    /// the fast tier has no GPU, not even the devices that can.
    #[test]
    fn a_device_without_extensions_stops_ncnn() {
        let (result, destroyed) = enumerate_fake_devices(&FAKE_COMMANDS, 3, 0x2001);
        let e = result.expect("the library and instance are fine");
        assert!(e.devices.is_empty(), "{} listed", e.devices.len());
        assert_eq!(e.warnings.len(), 1, "{:?}", e.warnings);
        assert_eq!(e.warnings[0].code, WarningCode::QueryFailed);
        assert!(
            e.warnings[0].message.contains("Vulkan device 1"),
            "{}",
            e.warnings[0].message
        );
        assert_eq!(destroyed, 1, "the instance is destroyed");
        // Every device answers: all of them are listed.
        let (result, _) = enumerate_fake_devices(&FAKE_COMMANDS, 3, 0);
        assert_eq!(result.expect("three devices").devices.len(), 3);
    }

    fn libs(plan: &[Attempt]) -> Vec<String> {
        plan.iter()
            .map(|a| a.library.display().to_string())
            .collect()
    }

    fn plan_with(
        explicit: Option<&str>,
        names: SearchNames,
        vars: &[(&str, &str)],
        files: &[(&str, &str)],
    ) -> Vec<Attempt> {
        let vars: BTreeMap<String, OsString> = vars
            .iter()
            .map(|(k, v)| ((*k).to_owned(), OsString::from(v)))
            .collect();
        let files: BTreeMap<PathBuf, Vec<u8>> = files
            .iter()
            .map(|(k, v)| (PathBuf::from(k), v.as_bytes().to_vec()))
            .collect();
        search_plan(
            explicit.map(Path::new),
            names,
            &|k| vars.get(k).cloned(),
            &|p| files.get(p).cloned(),
        )
    }

    /// ncnn tries the caller's driver and nothing else.
    #[test]
    fn an_explicit_loader_is_the_only_one_tried() {
        let c = loader_candidates(Some(Path::new("/opt/app/libMoltenVK.dylib")));
        assert_eq!(c, [PathBuf::from("/opt/app/libMoltenVK.dylib")]);
    }

    /// The order of `load_vulkan_driver` in ncnn's `simplevk.cpp`.
    #[test]
    fn plan_follows_ncnn_order() {
        let linux = plan_with(None, SearchNames::LINUX, &[], &[]);
        assert_eq!(
            libs(&linux),
            [
                "libvulkan.so",
                "libGLX_nvidia.so.0",
                "libEGL_nvidia.so.0",
                "libvulkan_radeon.so",
                "libvulkan_intel.so",
                "libMaliVulkan.so.1",
                "libVK_IMG.so",
                "libmomoten.so",
            ]
        );
        assert_eq!(linux[0].step, VulkanSearchStep::System);
        assert_eq!(linux[1].step, VulkanSearchStep::WellKnownDriver);
        assert_eq!(linux[7].step, VulkanSearchStep::LastResort);
        // Apple: no bare name, so nothing is looked for in the current
        // directory.
        let apple = plan_with(None, SearchNames::APPLE, &[], &[]);
        assert_eq!(
            libs(&apple),
            [
                "/usr/local/lib/libvulkan.1.dylib",
                "/opt/homebrew/lib/libvulkan.1.dylib",
                "/usr/local/lib/libMoltenVK.dylib",
                "/opt/homebrew/lib/libMoltenVK.dylib",
                "/usr/local/lib/libvulkan_kosmickrisp.dylib",
                "/opt/homebrew/lib/libvulkan_kosmickrisp.dylib",
            ]
        );
        assert_eq!(apple[1].step, VulkanSearchStep::System);
        assert_eq!(apple[2].step, VulkanSearchStep::WellKnownDriver);
        // Absolute paths only (dyld looks for a bare name in the current
        // directory), each tried only where its file exists.
        for a in &apple {
            assert!(a.library.to_string_lossy().starts_with('/'), "{a:?}");
            assert!(a.if_present, "{a:?}");
        }
        assert!(linux.iter().chain(&windows_plan()).all(|a| !a.if_present));
        // ncnn never loads its Windows driver lists (see the module docs).
        let windows = windows_plan();
        assert_eq!(libs(&windows), ["vulkan-1.dll", "momoten.dll"]);
        assert_eq!(windows[1].step, VulkanSearchStep::LastResort);
        // A named driver is the whole plan, whatever the environment says.
        let explicit = plan_with(
            Some("/app/Frameworks/libMoltenVK.dylib"),
            SearchNames::APPLE,
            &[
                ("VK_ICD_FILENAMES", "/x.json"),
                ("NCNN_VULKAN_DRIVER", "/y"),
            ],
            &[("/x.json", "\"library_path\": \"/z\"")],
        );
        assert_eq!(libs(&explicit), ["/app/Frameworks/libMoltenVK.dylib"]);
        assert_eq!(explicit[0].step, VulkanSearchStep::Explicit);
        // An empty name is no name.
        assert_eq!(
            libs(&plan_with(Some(""), SearchNames::WINDOWS, &[], &[])),
            ["vulkan-1.dll", "momoten.dll"]
        );
        // A driver from the environment comes first, and the search goes on
        // after it.
        let from_env = plan_with(
            None,
            SearchNames::LINUX,
            &[("NCNN_VULKAN_DRIVER", "/opt/vk/libvk.so")],
            &[],
        );
        assert_eq!(libs(&from_env)[..2], ["/opt/vk/libvk.so", "libvulkan.so"]);
        assert_eq!(from_env[0].step, VulkanSearchStep::NcnnEnv);
        assert_eq!(from_env.len(), linux.len() + 1);
    }

    fn windows_plan() -> Vec<Attempt> {
        plan_with(None, SearchNames::WINDOWS, &[], &[])
    }

    /// On Apple ncnn passes over a loader or driver path where no file
    /// exists, rather than open it (dyld would look for its name in other
    /// directories); the probe does the same, and says what it looked for.
    #[test]
    fn apple_paths_are_tried_only_where_a_file_exists() {
        let apple = plan_with(None, SearchNames::APPLE, &[], &[]);
        let there = |p: &Path| p == Path::new("/opt/homebrew/lib/libMoltenVK.dylib");
        let (tried, absent) = present(apple.clone(), &there);
        assert_eq!(libs(&tried), ["/opt/homebrew/lib/libMoltenVK.dylib"]);
        assert_eq!(absent.len(), apple.len() - 1);
        // A driver the environment names is opened whether or not its file
        // exists: ncnn checks only its own paths.
        let from_env = plan_with(
            None,
            SearchNames::APPLE,
            &[("NCNN_VULKAN_DRIVER", "/opt/vk/libvk.dylib")],
            &[],
        );
        let (tried, _) = present(from_env, &|_: &Path| false);
        assert_eq!(libs(&tried), ["/opt/vk/libvk.dylib"]);
        // Elsewhere nothing is checked first.
        let linux = plan_with(None, SearchNames::LINUX, &[], &[]);
        assert_eq!(present(linux.clone(), &|_: &Path| false).0, linux);

        // What a search that loaded nothing reports.
        let (_, absent) = present(apple, &|_: &Path| false);
        let message = nothing_loaded(&[], &absent);
        assert!(
            message.starts_with(
                "no Vulkan library was found (looked for /usr/local/lib/libvulkan.1.dylib, "
            ),
            "{message}"
        );
        let failures = [(
            Attempt {
                library: PathBuf::from("/opt/vk/libvk.dylib"),
                step: VulkanSearchStep::NcnnEnv,
                if_present: false,
            },
            TryError::Open("not found".into()),
        )];
        let message = nothing_loaded(&failures, &absent[..1]);
        assert_eq!(
            message,
            "no Vulkan library could be loaded (tried /opt/vk/libvk.dylib; \
             not present: /usr/local/lib/libvulkan.1.dylib)"
        );
    }

    #[test]
    fn environment_names_the_driver_like_ncnn() {
        let manifest = "{\n    \"file_format_version\" : \"1.0.0\",\n    \"ICD\": {\n        \"library_path\": \"LIB\",\n        \"api_version\" : \"1.4.0\"\n    }\n}\n";
        let first = |vars: &[(&str, &str)], lib: &str| {
            let text = manifest.replace("LIB", lib);
            let plan = plan_with(
                None,
                SearchNames::LINUX,
                vars,
                &[("/etc/vk/icd.json", &text), ("vk/icd.json", &text)],
            );
            (plan[0].library.display().to_string(), plan[0].step)
        };
        let icd = [("VK_ICD_FILENAMES", "/etc/vk/icd.json")];
        let manifest_step = VulkanSearchStep::IcdManifest;
        // A file name is searched; an absolute path is used as it is.
        assert_eq!(
            first(&icd, "libvulkan_radeon.so"),
            ("libvulkan_radeon.so".to_owned(), manifest_step)
        );
        assert_eq!(
            first(&icd, "/usr/lib/libvulkan_intel.so"),
            ("/usr/lib/libvulkan_intel.so".to_owned(), manifest_step)
        );
        // Relative paths are relative to the manifest's directory.
        assert_eq!(
            first(&icd, "./libMoltenVK.dylib"),
            ("/etc/vk/./libMoltenVK.dylib".to_owned(), manifest_step)
        );
        assert_eq!(
            first(&icd, "lib/x.so"),
            ("/etc/vk/lib/x.so".to_owned(), manifest_step)
        );
        assert_eq!(
            first(&[("VK_ICD_FILENAMES", "vk/icd.json")], "../x.so"),
            ("vk/../x.so".to_owned(), manifest_step)
        );
        // A drive-qualified path is not relative.
        assert_eq!(
            first(&icd, "C:\\\\drivers\\\\x.dll"),
            ("C:\\\\drivers\\\\x.dll".to_owned(), manifest_step)
        );
        // VK_DRIVER_FILES only when VK_ICD_FILENAMES is unset.
        assert_eq!(
            first(&[("VK_DRIVER_FILES", "/etc/vk/icd.json")], "a.so"),
            ("a.so".to_owned(), manifest_step)
        );
        assert_eq!(
            first(
                &[
                    ("VK_ICD_FILENAMES", "/missing.json"),
                    ("VK_DRIVER_FILES", "/etc/vk/icd.json"),
                    ("NCNN_VULKAN_DRIVER", "/opt/ncnn/libvk.so"),
                ],
                "a.so"
            ),
            ("/opt/ncnn/libvk.so".to_owned(), VulkanSearchStep::NcnnEnv)
        );
        // A list of manifests is one unreadable path to ncnn.
        assert_eq!(
            first(
                &[("VK_ICD_FILENAMES", "/etc/vk/icd.json:/etc/vk/other.json")],
                "a.so"
            ),
            ("libvulkan.so".to_owned(), VulkanSearchStep::System)
        );
        // An empty NCNN_VULKAN_DRIVER is ignored.
        assert_eq!(
            first(&[("NCNN_VULKAN_DRIVER", "")], "a.so"),
            ("libvulkan.so".to_owned(), VulkanSearchStep::System)
        );
    }

    /// `sscanf(line, " \"library_path\" : \"%255[^\"]\"")` on `fgets` pieces.
    #[test]
    fn manifest_parser_matches_ncnn() {
        let parse =
            |t: &str| manifest_library_path(t.as_bytes()).map(|v| String::from_utf8(v).unwrap());
        assert_eq!(
            parse("  \"library_path\" : \"a.so\",\n"),
            Some("a.so".into())
        );
        assert_eq!(parse("\t\"library_path\":\"a.so\"\n"), Some("a.so".into()));
        // The key must start its line; one-line JSON is not read.
        assert_eq!(parse("{\"ICD\": {\"library_path\": \"a.so\"}}\n"), None);
        assert_eq!(parse("\"library_path\": \"\"\n"), None);
        assert_eq!(
            parse("\"library_path\": \"a.so\"\n\"library_path\": \"b.so\"\n"),
            Some("a.so".into())
        );
        // A missing closing quote still counts; the value runs to the end of
        // the piece.
        assert_eq!(parse("\"library_path\": \"a.so"), Some("a.so".into()));
        // At most 255 bytes are taken.
        let long = format!("\"library_path\": \"{}\"\n", "x".repeat(300));
        assert_eq!(parse(&long).map(|p| p.len()), Some(255 - 17));
        // Pieces end after 255 bytes: a key that starts a later piece is read.
        let late = format!("{}\"library_path\": \"a.so\"\n", " ".repeat(300));
        assert_eq!(parse(&late), Some("a.so".into()));
        // The line ends at a NUL, as a C string does.
        assert_eq!(parse("\"library_path\": \"a\0b.so\"\n"), Some("a".into()));
    }

    /// Runs `first_usable` against a fake file system: `present` libraries
    /// load, `unusable` ones open but have no entry point.
    fn run(
        plan: &[Attempt],
        names: SearchNames,
        present: &[&str],
        unusable: &[&str],
    ) -> (Option<(String, VulkanSearchStep)>, Vec<String>) {
        let mut calls = Vec::new();
        let found = first_usable(plan, names.open_fallback, &mut |lib: &Path| {
            let name = lib.display().to_string();
            calls.push(name.clone());
            if present.contains(&name.as_str()) {
                Ok(name)
            } else if unusable.contains(&name.as_str()) {
                Err(TryError::Unusable("no entry point".into()))
            } else {
                Err(TryError::Open("not found".into()))
            }
        })
        .found;
        (found.map(|(n, a)| (n, a.step)), calls)
    }

    #[test]
    fn first_usable_follows_ncnn_fallbacks() {
        let names = SearchNames::LINUX;
        let explicit = plan_with(Some("/app/libvk.so"), names, &[], &[]);
        // The caller's driver, whether it does not open or proves unusable,
        // is all there is: nothing is tried after it.
        for unusable in [&[][..], &["/app/libvk.so"][..]] {
            let (found, calls) = run(&explicit, names, &["libvulkan.so"], unusable);
            assert_eq!(found, None);
            assert_eq!(calls, ["/app/libvk.so"]);
        }
        // A driver from the environment that does not open: the system
        // loader is next, and libvulkan.so.1 when that does not open either.
        let from_env = plan_with(
            None,
            names,
            &[("NCNN_VULKAN_DRIVER", "/opt/vk/libvk.so")],
            &[],
        );
        let (found, calls) = run(&from_env, names, &["libvulkan.so.1"], &[]);
        assert_eq!(
            found,
            Some(("libvulkan.so.1".into(), VulkanSearchStep::System))
        );
        assert_eq!(
            calls,
            ["/opt/vk/libvk.so", "libvulkan.so", "libvulkan.so.1"]
        );
        // One that opens but is unusable: the system loader is next.
        let (found, calls) = run(&from_env, names, &["libvulkan.so"], &["/opt/vk/libvk.so"]);
        assert_eq!(
            found,
            Some(("libvulkan.so".into(), VulkanSearchStep::System))
        );
        assert_eq!(calls, ["/opt/vk/libvk.so", "libvulkan.so"]);
        // The environment naming the system loader: it is not opened twice,
        // but its fallback still follows it.
        let system_by_env = plan_with(None, names, &[("NCNN_VULKAN_DRIVER", "libvulkan.so")], &[]);
        let (found, calls) = run(&system_by_env, names, &["libvulkan.so.1"], &[]);
        assert_eq!(
            found,
            Some(("libvulkan.so.1".into(), VulkanSearchStep::System))
        );
        assert_eq!(calls, ["libvulkan.so", "libvulkan.so.1"]);
        // A system loader that opens but is unusable has no fallback: the
        // well-known drivers are next.
        let plain = plan_with(None, names, &[], &[]);
        let (found, calls) = run(
            &plain,
            names,
            &["libvulkan.so.1", "libGLX_nvidia.so.0"],
            &["libvulkan.so"],
        );
        assert_eq!(
            found,
            Some((
                "libGLX_nvidia.so.0".into(),
                VulkanSearchStep::WellKnownDriver
            ))
        );
        assert_eq!(calls, ["libvulkan.so", "libGLX_nvidia.so.0"]);
        // No loader: the NVIDIA driver is used directly.
        let (found, calls) = run(&plain, names, &["libGLX_nvidia.so.0"], &[]);
        assert_eq!(
            found,
            Some((
                "libGLX_nvidia.so.0".into(),
                VulkanSearchStep::WellKnownDriver
            ))
        );
        assert_eq!(
            calls,
            ["libvulkan.so", "libvulkan.so.1", "libGLX_nvidia.so.0"]
        );
        // Nothing at all: every library is tried once.
        let (found, calls) = run(&plain, names, &[], &[]);
        assert_eq!(found, None);
        let mut unique = calls.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), calls.len(), "{calls:?}");
        assert_eq!(calls.len(), plain.len() + 1);
        // Windows has no open fallback.
        let windows = plan_with(Some("C:\\vk\\icd.dll"), SearchNames::WINDOWS, &[], &[]);
        let (_, calls) = run(&windows, SearchNames::WINDOWS, &[], &[]);
        assert_eq!(calls, ["C:\\vk\\icd.dll"]);
        let windows = plan_with(None, SearchNames::WINDOWS, &[], &[]);
        let (_, calls) = run(&windows, SearchNames::WINDOWS, &[], &[]);
        assert_eq!(calls, ["vulkan-1.dll", "momoten.dll"]);
        // Apple neither: each loader and driver path is tried once, in
        // order.
        let apple = plan_with(None, SearchNames::APPLE, &[], &[]);
        let (found, calls) = run(
            &apple,
            SearchNames::APPLE,
            &["/opt/homebrew/lib/libvulkan.1.dylib"],
            &[],
        );
        assert_eq!(
            found,
            Some((
                "/opt/homebrew/lib/libvulkan.1.dylib".into(),
                VulkanSearchStep::System
            ))
        );
        assert_eq!(
            calls,
            [
                "/usr/local/lib/libvulkan.1.dylib",
                "/opt/homebrew/lib/libvulkan.1.dylib"
            ]
        );
        let (_, calls) = run(&apple, SearchNames::APPLE, &[], &[]);
        assert_eq!(calls, libs(&apple));
    }

    #[test]
    fn named_driver_failures_are_reported() {
        let names = SearchNames::LINUX;
        let plan = plan_with(
            None,
            names,
            &[("NCNN_VULKAN_DRIVER", "/opt/vk/libbroken.so")],
            &[],
        );
        let failures = first_usable(&plan, names.open_fallback, &mut |lib: &Path| {
            if lib == Path::new("libvulkan.so.1") {
                Ok(())
            } else {
                Err(TryError::Open("not found".into()))
            }
        })
        .failures;
        let warnings = failure_warnings(&failures);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert_eq!(warnings[0].code, WarningCode::LibraryNotFound);
        assert!(warnings[0].message.contains("NCNN_VULKAN_DRIVER"));
        assert!(warnings[0].message.contains("/opt/vk/libbroken.so"));
    }

    /// `kinolift_ncnn` refuses a driver path that is not a file before ncnn
    /// searches anything, so the fast tier has no Vulkan; neither does the
    /// probe, even where a system loader exists.
    #[test]
    fn a_missing_driver_ends_the_search() {
        let missing = std::env::temp_dir()
            .join(format!("kinolift-hw-missing-{}", std::process::id()))
            .join("libvulkan.so");
        let f = enumerate(Some(&missing), OsFamily::current()).expect_err("no driver");
        assert!(f.unavailable);
        assert_eq!(f.warning.code, WarningCode::LibraryNotFound);
        assert!(
            f.warning.message.contains(&missing.display().to_string()),
            "{}",
            f.warning.message
        );
        assert!(f.earlier_warnings.is_empty(), "{:?}", f.earlier_warnings);
        assert_eq!(f.library, None);
        // A directory is not a driver either.
        let dir = std::env::temp_dir();
        assert!(enumerate(Some(&dir), OsFamily::current()).is_err());
    }

    /// A driver that exists but does not load is reported, and nothing
    /// else is used in its place: ncnn tries nothing after the caller's
    /// driver, so the fast tier has no Vulkan, even where a system loader
    /// exists.
    #[test]
    fn an_unloadable_driver_is_reported() {
        let dir =
            std::env::temp_dir().join(format!("kinolift-hw-unloadable-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let broken = dir.join("libbroken-vulkan.so");
        std::fs::write(&broken, b"not a library").expect("write");
        let r = enumerate(Some(&broken), OsFamily::current());
        std::fs::remove_file(&broken).expect("remove the file");
        std::fs::remove_dir(&dir).expect("remove the temp dir");
        let f = r.expect_err("nothing loads in place of the named driver");
        assert!(f.unavailable, "{f:?}");
        assert_eq!(f.library, None);
        let path = broken.display().to_string();
        assert!(
            f.earlier_warnings
                .iter()
                .any(|w| w.code == WarningCode::LibraryNotFound && w.message.contains(&path)),
            "{:?}",
            f.earlier_warnings
        );
    }

    /// The library sources [`rtld_now_refuses_unresolvable_symbols`] builds:
    /// an entry point that calls a function nothing defines, and one that
    /// works but resolves nothing.
    #[cfg(unix)]
    const UNRESOLVED_C: &str = "extern void kinolift_hw_missing_symbol(void);\n\
        typedef void (*pfn)(void);\n\
        pfn vkGetInstanceProcAddr(void *instance, const char *name) {\n\
        (void)instance; (void)name; kinolift_hw_missing_symbol(); return 0; }\n";
    #[cfg(unix)]
    const RESOLVES_NOTHING_C: &str = "typedef void (*pfn)(void);\n\
        pfn vkGetInstanceProcAddr(void *instance, const char *name) {\n\
        (void)instance; (void)name; return 0; }\n";

    /// Build `source` into a shared library in `dir` with the C compiler
    /// (`$CC`, else `cc`); `None` when there is none.
    #[cfg(unix)]
    fn build_library(dir: &Path, name: &str, source: &str) -> Option<PathBuf> {
        let c = dir.join(format!("{name}.c"));
        std::fs::write(&c, source).expect("write the C source");
        let lib = dir.join(if cfg!(target_vendor = "apple") {
            format!("lib{name}.dylib")
        } else {
            format!("lib{name}.so")
        });
        let cc = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
        let mut cmd = std::process::Command::new(&cc);
        if cfg!(target_vendor = "apple") {
            cmd.args(["-dynamiclib", "-undefined", "dynamic_lookup"]);
        } else {
            // Lazy binding, in case the toolchain links with `-z now`.
            cmd.args(["-shared", "-fPIC", "-Wl,-z,lazy"]);
        }
        let out = cmd.arg("-o").arg(&lib).arg(&c).output();
        std::fs::remove_file(&c).expect("remove the C source");
        match out {
            Ok(o) if o.status.success() => Some(lib),
            Ok(o) => panic!(
                "{} could not build {name}: {}",
                cc.to_string_lossy(),
                String::from_utf8_lossy(&o.stderr)
            ),
            Err(e) => {
                eprintln!("skipped: no C compiler ({}: {e})", cc.to_string_lossy());
                None
            }
        }
    }

    /// ncnn opens libraries with `RTLD_NOW`, so one with a symbol nothing
    /// defines does not load, and the search moves on. Opened lazily, it
    /// would load, and calling its entry point would crash the process.
    #[cfg(unix)]
    #[test]
    fn rtld_now_refuses_unresolvable_symbols() {
        let dir = std::env::temp_dir().join(format!("kinolift-hw-rtld-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let Some(unresolved) = build_library(&dir, "unresolved", UNRESOLVED_C) else {
            std::fs::remove_dir(&dir).expect("remove the temp dir");
            return;
        };
        let working = build_library(&dir, "nothing", RESOLVES_NOTHING_C).expect("built");

        let refused = try_library(&unresolved, None).map(|o| o.kind);
        let opened = try_library(&working, None).map(|o| o.kind);
        // As the system loader: one that fails to open is followed by the
        // open fallback.
        let plan = [Attempt {
            library: unresolved.clone(),
            step: VulkanSearchStep::System,
            if_present: false,
        }];
        let fallback = working.to_str().expect("a UTF-8 temp path");
        let outcome = first_usable(&plan, Some(fallback), &mut |l| {
            try_library(l, None).map(|o| o.kind)
        });

        for f in [&unresolved, &working] {
            std::fs::remove_file(f).expect("remove a built library");
        }
        std::fs::remove_dir(&dir).expect("remove the temp dir");

        assert!(
            matches!(&refused, Err(TryError::Open(m)) if m.contains("kinolift_hw_missing_symbol")),
            "{refused:?}"
        );
        assert_eq!(opened, Ok(VulkanLibraryKind::Loader));
        let (kind, attempt) = outcome.found.expect("the fallback loads");
        assert_eq!(kind, VulkanLibraryKind::Loader);
        assert_eq!(attempt.library, working);
        assert_eq!(attempt.step, VulkanSearchStep::System);
        assert!(
            matches!(&outcome.failures[..], [(a, TryError::Open(_))] if a.library == unresolved),
            "{:?}",
            outcome.failures
        );
    }

    /// dyld searches the current directory for bare names; the probe does
    /// not load what it would find there.
    #[cfg(target_vendor = "apple")]
    #[test]
    fn bare_names_in_the_current_directory_are_refused() {
        let dir = std::env::temp_dir().join(format!("kinolift-hw-cwd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let planted = dir.join("libvulkan.dylib");
        std::fs::write(&planted, b"not a library").expect("write");
        let refused = open(Path::new("libvulkan.dylib"), Some(&dir));
        let elsewhere = open(Path::new("libvulkan.dylib"), Some(Path::new("/")));
        // A path is not searched, so it is not refused (it just fails).
        let by_path = open(&planted, Some(&dir));
        std::fs::remove_file(&planted).expect("remove planted file");
        std::fs::remove_dir(&dir).expect("remove temp dir");
        assert!(matches!(refused, Err(TryError::Refused(_))), "{refused:?}");
        assert!(!matches!(elsewhere, Err(TryError::Refused(_))));
        assert!(matches!(by_path, Err(TryError::Open(_))), "{by_path:?}");
    }

    /// With the `MoltenVK` that `tools/moltenvk/fetch.sh` installs, the
    /// probe uses it the way ncnn does: as an ICD, through
    /// `vk_icdGetInstanceProcAddr`.
    #[cfg(target_os = "macos")]
    #[test]
    fn moltenvk_is_used_as_an_icd() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party/moltenvk");
        let Some(lib) = std::fs::read_dir(root).ok().and_then(|d| {
            d.filter_map(Result::ok)
                .map(|e| e.path().join("libMoltenVK.dylib"))
                .find(|p| p.is_file())
        }) else {
            return;
        };
        let e = enumerate(Some(&lib), OsFamily::Macos).expect("MoltenVK enumerates");
        assert_eq!(e.library.kind, VulkanLibraryKind::Icd);
        assert_eq!(e.library.found_by, VulkanSearchStep::Explicit);
        assert!(
            e.library.path.ends_with("libMoltenVK.dylib"),
            "{}",
            e.library.path
        );
        assert!(!e.devices.is_empty());
        assert!(e.devices.iter().all(|d| d.vendor_id == 0x106B));
        assert!(
            e.devices
                .iter()
                .enumerate()
                .all(|(i, d)| d.index as usize == i)
        );
    }
}
