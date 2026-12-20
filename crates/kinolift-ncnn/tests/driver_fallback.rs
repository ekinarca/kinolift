//! Creating the Vulkan instance when it cannot work: ncnn's driver search with nothing
//! configured, an explicit driver that does not load, and a relative `KINOLIFT_VULKAN_DRIVER`.
//! Each must fail cleanly, leave nothing behind, and never stand in another driver for an
//! explicit one; afterwards the configured driver still works.
//!
//! The Vulkan instance is process-wide, so this cannot share a binary with tests that hold one.
//! The default search runs in a child process with every driver variable removed, so the test
//! means the same wherever it runs (CI sets `KINOLIFT_VULKAN_DRIVER` on Windows, a developer may
//! have `VK_ICD_FILENAMES` set). On a Mac without a system Vulkan loader the search walks ncnn's
//! whole list, including the shim's Apple "no statically linked driver" entry points.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use kinolift_ncnn::{Error, GpuConfig, GpuInstance, VulkanDriver};

/// Variables that make ncnn's default search (or Kinolift's `Auto`) find a driver.
const DRIVER_VARS: [&str; 4] = [
    "VK_ICD_FILENAMES",
    "VK_DRIVER_FILES",
    "NCNN_VULKAN_DRIVER",
    kinolift_ncnn::DRIVER_ENV,
];

/// Set in the child process that runs the default search.
const CHILD_ENV: &str = "KINOLIFT_TEST_DRIVER_SEARCH_CHILD";

/// The explicit driver the child recovers with, resolved by the parent from its own
/// configuration (the child cannot: its driver variables are removed).
const RECOVERY_ENV: &str = "KINOLIFT_TEST_RECOVERY_DRIVER";

/// Set in the child process that meets a relative driver variable.
const RELATIVE_CHILD_ENV: &str = "KINOLIFT_TEST_RELATIVE_DRIVER_CHILD";

/// What that variable says: the name of a file planted in the child's working directory.
const PLANTED: &str = "planted-vulkan-driver";

/// The configured driver as an explicit path, if it is one.
fn configured_driver_path() -> Option<PathBuf> {
    match common::gpu_config().driver.resolve() {
        Ok(path) => path,
        Err(e) => {
            common::skip(&format!("the configured Vulkan driver is unusable: {e}"));
            None
        }
    }
}

#[test]
fn default_search_then_explicit_driver() {
    if std::env::var_os(CHILD_ENV).is_some() {
        return;
    }
    let mut child = Command::new(std::env::current_exe().unwrap());
    child
        .args([
            "--exact",
            "default_search_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, "1");
    for var in DRIVER_VARS {
        child.env_remove(var);
    }
    match configured_driver_path() {
        Some(path) => child.env(RECOVERY_ENV, path),
        None => child.env_remove(RECOVERY_ENV),
    };
    let out = child.output().expect("start the child test process");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    eprintln!("child stdout:\n{stdout}\nchild stderr:\n{stderr}");
    assert!(out.status.success(), "the default-search child failed");
    assert!(stdout.contains("1 passed"), "the child test did not run");
}

/// Runs only in the child process started by [`default_search_then_explicit_driver`].
#[test]
fn default_search_child() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    for var in DRIVER_VARS {
        assert!(std::env::var_os(var).is_none(), "{var} reached the child");
    }

    let system = GpuInstance::new(&GpuConfig {
        driver: VulkanDriver::System,
    });
    match &system {
        Ok(gpu) => eprintln!(
            "system search found a driver: {:?}",
            gpu.devices().first().map(|d| &d.driver_name)
        ),
        Err(e) => {
            eprintln!("system search: {e}");
            assert!(
                matches!(
                    e,
                    Error::VulkanUnavailable { driver: None } | Error::NoVulkanDevice
                ),
                "{e:?}"
            );
            assert!(
                !GpuInstance::is_active(),
                "a failed creation must not leave an instance"
            );
        }
    }
    let system_found = system.is_ok();
    drop(system);
    assert!(!GpuInstance::is_active());

    // After the attempt, an explicit driver must still initialise (ncnn's create-once flag was
    // reset by the shim).
    let recovery = match std::env::var_os(RECOVERY_ENV) {
        Some(path) => VulkanDriver::Path(path.into()),
        None if system_found => VulkanDriver::System,
        None => {
            return common::skip(
                "no Vulkan driver configured for the recovery half (macOS: run tools/moltenvk/fetch.sh)",
            );
        }
    };
    let gpu = GpuInstance::new(&GpuConfig {
        driver: recovery.clone(),
    })
    .unwrap_or_else(|e| panic!("{recovery:?} after the default search: {e}"));
    assert!(gpu.device_count() > 0);
    eprintln!(
        "recovered with {:?}: {}",
        gpu.driver_path(),
        gpu.devices()[0].name
    );
}

/// A relative `KINOLIFT_VULKAN_DRIVER` is refused before anything is loaded, even when the
/// working directory holds a file of that name: the system would look the name up there, where
/// whoever can put a file next to the videos being processed could plant a library. The child
/// process runs in a directory holding such a file.
#[test]
fn a_relative_driver_variable_loads_nothing() {
    if std::env::var_os(CHILD_ENV).is_some() || std::env::var_os(RELATIVE_CHILD_ENV).is_some() {
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "kinolift-ncnn-relative-driver-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let planted = dir.join(PLANTED);
    std::fs::write(&planted, b"not a shared library\n").unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap());
    child
        .args([
            "--exact",
            "relative_driver_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .current_dir(&dir)
        .env(RELATIVE_CHILD_ENV, "1");
    for var in DRIVER_VARS {
        child.env_remove(var);
    }
    child.env(kinolift_ncnn::DRIVER_ENV, PLANTED);
    let out = child.output();
    std::fs::remove_file(&planted).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    let out = out.expect("start the child test process");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    eprintln!("child stdout:\n{stdout}\nchild stderr:\n{stderr}");
    assert!(out.status.success(), "the relative-driver child failed");
    assert!(stdout.contains("1 passed"), "the child test did not run");
}

/// Runs only in the child process started by [`a_relative_driver_variable_loads_nothing`].
#[test]
fn relative_driver_child() {
    if std::env::var_os(RELATIVE_CHILD_ENV).is_none() {
        return;
    }
    assert!(
        Path::new(PLANTED).is_file(),
        "the planted file is not in the working directory"
    );
    let gpu = GpuInstance::new(&GpuConfig {
        driver: VulkanDriver::Auto,
    });
    assert!(
        matches!(&gpu, Err(Error::RelativeDriverEnv { value }) if value == Path::new(PLANTED)),
        "{gpu:?}"
    );
    assert!(
        !GpuInstance::is_active(),
        "a refused driver must not leave an instance"
    );
}

/// A driver that does not exist, or exists but is not a loadable library, is an error naming
/// it; ncnn does not go on to whatever else is installed.
///
/// The fake driver lives in a directory whose name no single ANSI code page can spell. On Windows
/// the shim checks a named driver before ncnn sees it, converting the UTF-8 path to UTF-16 for
/// `LoadLibraryW` the way ncnn patch 0003 does: the file is then found and rejected as not a DLL
/// (`ERROR_BAD_EXE_FORMAT`, 193). Through `LoadLibraryA` the name would be mangled into one that
/// does not exist (`ERROR_MOD_NOT_FOUND`, 126); without the check, unpatched ncnn went on to the
/// system loader and this test got an instance.
#[test]
fn an_explicit_driver_is_that_driver_or_an_error() {
    if std::env::var_os(CHILD_ENV).is_some() {
        return;
    }
    let missing = GpuInstance::new(&GpuConfig {
        driver: VulkanDriver::Path("/nonexistent/libvulkan.so".into()),
    });
    assert!(
        matches!(missing, Err(Error::DriverNotFound { .. })),
        "{missing:?}"
    );
    assert!(!GpuInstance::is_active());

    let dir = std::env::temp_dir().join(format!(
        "kinolift-ncnn-driver-\u{c7}a\u{11f}r\u{131}-\u{6587}\u{5b57}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let fake = dir.join(if cfg!(windows) {
        "vulkan-fake.dll"
    } else if cfg!(target_os = "macos") {
        "libvulkan-fake.dylib"
    } else {
        "libvulkan-fake.so"
    });
    std::fs::write(&fake, b"not a shared library\n").unwrap();
    let broken = GpuInstance::new(&GpuConfig {
        driver: VulkanDriver::Path(fake.clone()),
    });
    std::fs::remove_file(&fake).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    match broken {
        Err(Error::DriverLoad { path, reason }) => {
            assert_eq!(path, fake);
            assert!(!reason.trim().is_empty());
            #[cfg(windows)]
            assert!(
                reason.contains("error 193"),
                "the fake driver must be found and rejected as not a DLL (ERROR_BAD_EXE_FORMAT), \
                 which needs its Unicode path intact: {reason}"
            );
            eprintln!("the fake driver was refused: {reason}");
        }
        Ok(gpu) => panic!(
            "a fake driver produced an instance with {:?}",
            gpu.devices()
        ),
        Err(e) => panic!("{e:?}"),
    }
    assert!(
        !GpuInstance::is_active(),
        "a refused driver must not leave an instance"
    );

    // The configured driver still works afterwards.
    let explicit = configured_driver_path().is_some();
    match GpuInstance::new(&common::gpu_config()) {
        Ok(gpu) => assert!(gpu.device_count() > 0),
        Err(e) if !explicit => common::skip(&format!("no Vulkan through the system search: {e}")),
        Err(e) => panic!("the configured driver after a refused one: {e}"),
    }
}
