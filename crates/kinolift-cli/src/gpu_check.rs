//! Opening a GPU in a process of its own before a job opens it in its own.
//!
//! Some Vulkan drivers crash the program that opens a device they cannot
//! drive: `MoltenVK` on a macOS virtual machine's "Apple Paravirtual device"
//! (UTM, Parallels, Tart, GitHub's runners) lists it like any GPU, and the
//! process then dies with a segmentation fault while ncnn sets the device
//! up. In the job's own process that would end the job, its event stream
//! and its cleanup with it, whatever was asked.
//!
//! So before a job runs a model on a GPU, `kinolift check-gpu` (a hidden
//! command) opens that device the same way in a child: ncnn creates the
//! `VkDevice`, runs its first commands on it and waits for them. A child
//! that dies of a signal, or does not finish in time, marks the device
//! unusable: `--device auto` then runs on the CPU and says why, an explicit
//! `--device gpu` or `gpu:N` fails with `gpu_unusable`. A child that ends
//! with an ordinary error changes nothing: the job meets the same error in
//! its own process, where it is handled and reported as before.
//!
//! Each driver and device is checked once per process.

use kinolift_ncnn::{GpuConfig, GpuInstance, VulkanDriver};
use std::collections::HashMap;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// How long opening a device may take in the child. Drivers compile and
/// cache shaders on first use, which can take seconds on a cold start.
const TIMEOUT: Duration = Duration::from_secs(60);

/// The child's exit code when ncnn reported an ordinary error. Not 3, which
/// is what `abort` exits with on Windows.
const EXIT_ERROR: u8 = 64;

/// What opening a device apart showed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Opened {
    /// It opened, or failed in a way the job's own process handles as well.
    Fine,
    /// The driver took the process down or hung: never open it in the job's
    /// own process. Says what happened.
    Unusable(String),
}

/// How a device is opened apart: [`in_child`] in the product, a stand-in in
/// tests.
pub type Check = dyn Fn(&VulkanDriver, u32) -> Opened;

/// Open device `index` through `driver` in a `kinolift check-gpu` child,
/// once per process for each driver and device.
pub fn in_child(driver: &VulkanDriver, index: u32) -> Opened {
    static CHECKED: Mutex<Option<HashMap<(String, u32), Opened>>> = Mutex::new(None);
    let key = (format!("{driver:?}"), index);
    if let Some(known) = CHECKED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .and_then(|m| m.get(&key))
    {
        return known.clone();
    }
    let opened = run_child(driver, index);
    if let Opened::Unusable(why) = &opened {
        tracing::warn!(index, why, "the GPU cannot be opened safely");
    }
    CHECKED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get_or_insert_with(HashMap::new)
        .insert(key, opened.clone());
    opened
}

fn run_child(driver: &VulkanDriver, index: u32) -> Opened {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        // Nothing to run the check with: the job opens the device itself,
        // as it did before this check existed.
        Err(e) => {
            tracing::debug!("cannot find kinolift itself to check the GPU: {e}");
            return Opened::Fine;
        }
    };
    let mut cmd = Command::new(exe);
    cmd.arg("check-gpu").args(["--index", &index.to_string()]);
    match driver {
        VulkanDriver::Path(path) => {
            cmd.arg("--driver").arg(path);
        }
        VulkanDriver::System => {
            cmd.arg("--system-driver");
        }
        // The job resolves Auto before it gets here; the child resolves it
        // the same way if not.
        VulkanDriver::Auto => {}
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => {
            tracing::debug!("cannot start the GPU check: {e}");
            return Opened::Fine;
        }
    };
    // The driver's messages, kept for the explanation.
    let mut stderr = child.stderr.take();
    let reader = std::thread::spawn(move || {
        let mut text = Vec::new();
        if let Some(err) = stderr.as_mut() {
            let _ = err.read_to_end(&mut text);
        }
        String::from_utf8_lossy(&text).into_owned()
    });
    let deadline = Instant::now() + TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(e) => {
                tracing::debug!("cannot wait for the GPU check: {e}");
                let _ = child.kill();
                let _ = child.wait();
                return Opened::Fine;
            }
        }
    };
    let said = reader.join().unwrap_or_default();
    let Some(status) = status else {
        return Opened::Unusable(format!(
            "opening it did not finish within {} s",
            TIMEOUT.as_secs()
        ));
    };
    judge(status, &said)
}

/// What `status` of a child that opened a device says about the device;
/// `said` is what the child wrote on stderr.
fn judge(status: ExitStatus, said: &str) -> Opened {
    if status.success() || status.code() == Some(i32::from(EXIT_ERROR)) {
        return Opened::Fine;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            // Stopped from outside (Ctrl-C reaches the whole process group):
            // nothing is known about the device, and the job stops anyway.
            if matches!(
                signal,
                libc_signals::SIGINT | libc_signals::SIGTERM | libc_signals::SIGHUP
            ) {
                return Opened::Fine;
            }
            return Opened::Unusable(crash_text(&signal_name(signal), said));
        }
    }
    let what = status.code().map_or_else(
        || "an unknown way".to_string(),
        |code| {
            // Windows reports a crash as an NTSTATUS error code
            // (0xC0000005 for an access violation).
            #[allow(clippy::cast_sign_loss, reason = "the bits of an NTSTATUS code")]
            let bits = code as u32;
            if bits >= 0xC000_0000 {
                format!("exception 0x{bits:08X}")
            } else {
                format!("exit code {code}")
            }
        },
    );
    Opened::Unusable(crash_text(&what, said))
}

/// "the driver crashed (SIGSEGV) …", with the last thing it said.
fn crash_text(what: &str, said: &str) -> String {
    let last = said
        .lines()
        .map(str::trim)
        .rfind(|l| !l.is_empty())
        .map(|l| format!("; its last message: {l}"))
        .unwrap_or_default();
    format!("the driver crashed ({what}) while setting the device up{last}")
}

#[cfg(unix)]
mod libc_signals {
    pub const SIGHUP: i32 = 1;
    pub const SIGINT: i32 = 2;
    pub const SIGTERM: i32 = 15;
}

#[cfg(unix)]
fn signal_name(signal: i32) -> String {
    match signal {
        4 => "SIGILL".into(),
        6 => "SIGABRT".into(),
        // SIGBUS is 7 on Linux and 10 on macOS and the BSDs.
        7 if cfg!(target_os = "linux") => "SIGBUS".into(),
        10 if !cfg!(target_os = "linux") => "SIGBUS".into(),
        8 => "SIGFPE".into(),
        9 => "SIGKILL".into(),
        11 => "SIGSEGV".into(),
        other => format!("signal {other}"),
    }
}

/// `kinolift check-gpu`: open device `index` through `driver` (ncnn's own
/// search when `None` and `system`, Kinolift's otherwise) as a job would,
/// and exit 0, or [`EXIT_ERROR`] with ncnn's error on stderr.
pub fn child_main(driver: Option<PathBuf>, system: bool, index: u32) -> u8 {
    #[cfg(debug_assertions)]
    test_faults();
    let driver = match (driver, system) {
        (Some(path), _) => VulkanDriver::Path(path),
        (None, true) => VulkanDriver::System,
        (None, false) => match kinolift_fast::catalog::locate_vulkan_driver() {
            Ok(found) => found.driver,
            Err(e) => {
                eprintln!("{e}");
                return EXIT_ERROR;
            }
        },
    };
    let opened = GpuInstance::new(&GpuConfig { driver }).and_then(|gpu| {
        // The first use creates the VkDevice and runs ncnn's first commands
        // on it; then wait for the device to be idle.
        gpu.heap_budget_mb(index)?;
        gpu.device_status(index)
    });
    match opened {
        Ok(_) => 0,
        Err(e) => {
            eprintln!("{e}");
            EXIT_ERROR
        }
    }
}

/// Debug builds only: `KINOLIFT_TEST_GPU_CHECK=crash` makes the child die
/// (it aborts) as a broken driver would, for the tests of what the job then
/// does.
#[cfg(debug_assertions)]
fn test_faults() {
    if std::env::var("KINOLIFT_TEST_GPU_CHECK").as_deref() == Ok("crash") {
        std::process::abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    fn status_of(script: &str) -> ExitStatus {
        Command::new("sh").args(["-c", script]).status().unwrap()
    }

    #[cfg(windows)]
    fn status_of(code: u32) -> ExitStatus {
        use std::os::windows::process::ExitStatusExt;
        ExitStatus::from_raw(code)
    }

    #[cfg(unix)]
    #[test]
    fn a_child_that_dies_of_a_signal_marks_the_device_unusable() {
        let opened = judge(
            status_of("kill -SEGV $$"),
            "[mvk-info] Created VkDevice\n\n",
        );
        assert_eq!(
            opened,
            Opened::Unusable(
                "the driver crashed (SIGSEGV) while setting the device up; its last message: \
                 [mvk-info] Created VkDevice"
                    .into()
            )
        );
        assert!(
            matches!(judge(status_of("kill -ABRT $$"), ""), Opened::Unusable(w) if w.contains("SIGABRT"))
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_child_that_dies_of_an_exception_marks_the_device_unusable() {
        assert_eq!(
            judge(status_of(0xC000_0005), "vkCreateDevice\n"),
            Opened::Unusable(
                "the driver crashed (exception 0xC0000005) while setting the device up; its last \
                 message: vkCreateDevice"
                    .into()
            )
        );
    }

    #[cfg(unix)]
    #[test]
    fn ordinary_errors_and_interruptions_are_left_to_the_job() {
        assert_eq!(judge(status_of("exit 0"), ""), Opened::Fine);
        assert_eq!(judge(status_of("exit 64"), "no such device"), Opened::Fine);
        assert_eq!(judge(status_of("kill -INT $$"), ""), Opened::Fine);
        assert_eq!(judge(status_of("kill -TERM $$"), ""), Opened::Fine);
        // A panic, or anything else unexpected, is no ordinary error.
        assert!(
            matches!(judge(status_of("exit 101"), ""), Opened::Unusable(w) if w.contains("exit code 101"))
        );
    }

    #[cfg(windows)]
    #[test]
    fn ordinary_errors_are_left_to_the_job() {
        assert_eq!(judge(status_of(0), ""), Opened::Fine);
        assert_eq!(judge(status_of(64), "no such device"), Opened::Fine);
        assert!(
            matches!(judge(status_of(101), ""), Opened::Unusable(w) if w.contains("exit code 101"))
        );
    }
}
