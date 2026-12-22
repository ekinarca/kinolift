//! Stopping on Ctrl-C, `SIGTERM` and `SIGHUP`, and when the console closes.
//!
//! The first signal asks the job to stop: it winds down within a fraction
//! of a second, removes everything it wrote, and reports `cancelled` (exit
//! code 130), so a service manager stopping Kinolift or a closed terminal
//! is handled like Ctrl-C.
//!
//! A second signal quits at once, for a job that does not stop quickly
//! enough (a long frame on a slow device): it removes the files every
//! running job registered (partial output, working directory, output
//! lock), reports, and leaves the process without running exit handlers
//! (see [`exit_now`]). An output already written in full is kept and
//! reported as a stop during its check is: `cancelled`, with the output's
//! report. When the job reported how it ended just before, nothing more is
//! said, and the exit code is the one for that report.
//!
//! On Windows, closing the console window, logging off and shutting down
//! stop the job too (see [`console`]).

use crate::exit;
use crate::run_cmd;
use crate::term::errln;
use crate::ui::Ui;
use kinolift_media::CancelToken;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

/// How long an immediate exit waits for its cleanup and its final event.
/// A blocked reader or a hung network drive must not keep the process.
const QUIT_GRACE: Duration = Duration::from_secs(2);

/// How long an immediate exit keeps trying to remove a file that cannot be
/// removed yet. On Windows a file stays locked while the FFmpeg writing
/// it is still ending after it was killed. Shorter than [`QUIT_GRACE`],
/// which also covers the report.
const REMOVE_PATIENCE: Duration = Duration::from_millis(1500);

/// Handle the signals for the job `cancel` stops; `json` says whether an
/// NDJSON stream must be ended.
pub fn install(cancel: &CancelToken, json: bool, ui: &Ui) {
    static SIGNALS: AtomicUsize = AtomicUsize::new(0);
    let token = cancel.clone();
    let message = ui.warn("Stopping… (press Ctrl-C again to quit at once)");
    let quit_ui = ui.clone();
    let installed = ctrlc::set_handler(move || {
        if SIGNALS.fetch_add(1, Ordering::SeqCst) == 0 {
            token.cancel();
            // Printed from its own thread: a stuck terminal must not keep
            // this handler from seeing a second signal.
            let message = message.clone();
            let _ = thread::Builder::new()
                .name("kinolift-stopping".into())
                .spawn(move || errln!("\n{message}"));
        } else {
            quit_now(json, &quit_ui);
        }
    });
    if let Err(e) = installed {
        errln!("kinolift: Ctrl-C will not stop jobs cleanly here ({e})");
    }
    // After ctrlc's handler, because Windows asks the newest handler first.
    #[cfg(windows)]
    console::install(cancel, json, ui);
}

/// Clean up after every running job, report, and exit: with 130, or with
/// the exit code for what the job reported if it got there first.
fn quit_now(json: bool, ui: &Ui) -> ! {
    let ui = ui.clone();
    let (done_tx, done_rx) = mpsc::channel();
    let worker = thread::Builder::new()
        .name("kinolift-quit".into())
        .spawn(move || {
            let cleanup = kinolift_engine::emergency_cleanup(REMOVE_PATIENCE);
            let _ = done_tx.send(run_cmd::report_quit(&cleanup, json, &ui));
        });
    let code = match worker {
        Ok(_) => done_rx.recv_timeout(QUIT_GRACE).unwrap_or(exit::CANCELLED),
        Err(_) => exit::CANCELLED,
    };
    exit_now(code)
}

/// Stop every FFmpeg this process started, remove the files every running
/// job and preview registered (partial outputs, working directories, output
/// locks), and leave the process at once with `code`: for a server whose
/// work did not stop in time, which must not leave its temporary files
/// behind any more than a second Ctrl-C does. Waits at most
/// [`QUIT_GRACE`] for the cleanup.
pub(crate) fn clean_up_and_exit_now(code: u8) -> ! {
    let (done_tx, done_rx) = mpsc::channel();
    let worker = thread::Builder::new()
        .name("kinolift-quit".into())
        .spawn(move || {
            let _ = done_tx.send(kinolift_engine::emergency_cleanup(REMOVE_PATIENCE));
        });
    match worker.map(|_| done_rx.recv_timeout(QUIT_GRACE)) {
        Ok(Ok(cleanup)) => {
            for path in &cleanup.left {
                errln!("kinolift: could not remove {}", path.display());
            }
        }
        Ok(Err(_)) => errln!("kinolift: removing the temporary files took too long"),
        Err(e) => errln!("kinolift: cannot remove the temporary files: {e}"),
    }
    exit_now(code)
}

/// Leave the process at once, without running any code on the way out.
///
/// Model inference may be running on other threads, inside ncnn and the
/// GPU driver, so nothing that tears down shared state may run.
///
/// On Unix, `std::process::exit` runs the C library's exit handlers, and
/// ncnn registers one that destroys its Vulkan devices. The inference
/// threads then use freed memory and the process crashes (`SIGSEGV`, exit
/// 139) instead of exiting. `_exit` skips the handlers.
///
/// On Windows, `std::process::exit` is `ExitProcess`: it stops the other
/// threads wherever they are and then runs the unload code of every
/// library (the Vulkan loader and the GPU driver among them), which hangs
/// if a stopped thread held a lock that code needs. Windows' documentation
/// recommends `TerminateProcess` when the state of the other threads is
/// unknown; it runs no code in the process at all, as `_exit` does here.
///
/// Either way the system still frees the memory, closes every file (which
/// also releases the output lock) and tears down the GPU contexts. Nothing
/// is flushed: the event stream flushes every line as it writes it, and
/// waiting for a lock on a blocked stdout could keep the process alive.
pub(crate) fn exit_now(code: u8) -> ! {
    #[cfg(unix)]
    {
        // SAFETY: `_exit` takes no pointers, is async-signal-safe and does
        // not return; skipping the exit handlers is the point.
        #[allow(
            unsafe_code,
            reason = "_exit skips the exit handlers that would destroy ncnn's GPU state under running inference threads"
        )]
        unsafe {
            libc::_exit(i32::from(code))
        }
    }
    #[cfg(not(unix))]
    {
        #[cfg(windows)]
        terminate(code);
        std::process::exit(i32::from(code))
    }
}

/// End this process as `TerminateProcess` does: no library is told, no
/// exit handler runs (see [`exit_now`]).
#[cfg(windows)]
fn terminate(code: u8) {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
    // SAFETY: `GetCurrentProcess` returns a pseudo-handle that is always
    // valid and needs no closing; `TerminateProcess` takes it and a number.
    // Ending this process from any thread is what the call is for.
    #[allow(
        unsafe_code,
        reason = "TerminateProcess skips the library unload code that ExitProcess runs while inference threads hold driver locks"
    )]
    unsafe {
        TerminateProcess(GetCurrentProcess(), u32::from(code));
    }
}

/// Closing the console window, logging off and shutting down, on Windows.
///
/// Windows tells a console process about these with a console control
/// event, and ends the process as soon as a handler returns `TRUE` for it,
/// or after about five seconds. The `ctrlc` crate takes every event as a
/// Ctrl-C and returns `TRUE` at once, so the process would end before the
/// job could stop: the partial output and the working directory would
/// stay, and the event stream would end without its final event.
///
/// The handler here is registered after `ctrlc`'s, so Windows asks it
/// first. It passes Ctrl-C and Ctrl-Break on to `ctrlc`. For the three
/// events that end the process it does not return: it asks the job to stop
/// and gives it [`JOB_GRACE`] to clean up and report, after which the
/// process ends as usual; a job still running then is ended as a second
/// Ctrl-C ends it. Both fit in the five seconds. FFmpeg does not get the
/// event: it runs in its own process group with its own hidden console.
/// The job stops it, and a killed FFmpeg may keep its output open for a
/// moment, which the cleanup waits for (see
/// [`REMOVE_PATIENCE`](crate::interrupt::REMOVE_PATIENCE)).
#[cfg(any(windows, test))]
mod console {
    use std::time::Duration;

    /// How long the job has to stop by itself before the process quits as
    /// on a second Ctrl-C. With [`QUIT_GRACE`](crate::interrupt::QUIT_GRACE)
    /// it stays well inside the five seconds Windows allows.
    pub(super) const JOB_GRACE: Duration = Duration::from_secs(2);

    /// `CTRL_C_EVENT` (wincon.h).
    const CTRL_C_EVENT: u32 = 0;
    /// `CTRL_BREAK_EVENT`.
    const CTRL_BREAK_EVENT: u32 = 1;
    /// `CTRL_CLOSE_EVENT`: the console window is closing.
    const CTRL_CLOSE_EVENT: u32 = 2;
    /// `CTRL_LOGOFF_EVENT` (services only).
    const CTRL_LOGOFF_EVENT: u32 = 5;
    /// `CTRL_SHUTDOWN_EVENT` (services only).
    const CTRL_SHUTDOWN_EVENT: u32 = 6;

    /// What a console control event means for a job.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Request {
        /// Ctrl-C or Ctrl-Break: a signal, for `ctrlc`'s handler.
        Interrupt,
        /// The process ends within seconds, whatever it does.
        Ending,
    }

    /// What `event` means, or `None` for an event this version does not
    /// know.
    pub(super) fn request(event: u32) -> Option<Request> {
        match event {
            CTRL_C_EVENT | CTRL_BREAK_EVENT => Some(Request::Interrupt),
            CTRL_CLOSE_EVENT | CTRL_LOGOFF_EVENT | CTRL_SHUTDOWN_EVENT => Some(Request::Ending),
            _ => None,
        }
    }

    #[cfg(windows)]
    pub(super) use imp::install;

    #[cfg(windows)]
    mod imp {
        use super::{JOB_GRACE, Request, request};
        use crate::exit;
        use crate::interrupt::{exit_now, quit_now};
        use crate::term::errln;
        use crate::ui::Ui;
        use kinolift_media::CancelToken;
        use std::sync::OnceLock;
        use windows_sys::Win32::Foundation::{FALSE, TRUE};
        use windows_sys::Win32::System::Console::SetConsoleCtrlHandler;
        use windows_sys::core::BOOL;

        /// The job the handler stops.
        struct Job {
            cancel: CancelToken,
            json: bool,
            ui: Ui,
        }

        static JOB: OnceLock<Job> = OnceLock::new();

        /// Handle the console events for the job `cancel` stops.
        pub(in crate::interrupt) fn install(cancel: &CancelToken, json: bool, ui: &Ui) {
            let job = Job {
                cancel: cancel.clone(),
                json,
                ui: ui.clone(),
            };
            if JOB.set(job).is_err() {
                return;
            }
            let handler: unsafe extern "system" fn(u32) -> BOOL = on_event;
            // SAFETY: `on_event` is a function that lives as long as the
            // process, of the type `PHANDLER_ROUTINE` names; Windows calls
            // it on a thread of its own.
            #[allow(
                unsafe_code,
                reason = "SetConsoleCtrlHandler is the only way to learn that the console is closing"
            )]
            let added = unsafe { SetConsoleCtrlHandler(Some(handler), TRUE) };
            if added == FALSE {
                errln!(
                    "kinolift: closing the console will not stop jobs cleanly here ({})",
                    std::io::Error::last_os_error()
                );
            }
        }

        /// Called by Windows for every console event; `FALSE` passes the
        /// event on to the next handler, `ctrlc`'s.
        extern "system" fn on_event(event: u32) -> BOOL {
            match request(event) {
                Some(Request::Ending) => ending(),
                Some(Request::Interrupt) | None => FALSE,
            }
        }

        /// The process ends within seconds: stop the job and let it report
        /// and end the process by itself, else quit at once.
        fn ending() -> ! {
            let Some(job) = JOB.get() else {
                exit_now(exit::CANCELLED)
            };
            job.cancel.cancel();
            std::thread::sleep(JOB_GRACE);
            quit_now(job.json, &job.ui)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::console::{JOB_GRACE, Request, request};
    use super::*;

    /// Windows' event numbers (wincon.h): Ctrl-C and Ctrl-Break stay with
    /// the signal handler; the three that end the process are taken.
    #[test]
    fn console_events_are_told_apart() {
        assert_eq!(request(0), Some(Request::Interrupt));
        assert_eq!(request(1), Some(Request::Interrupt));
        for ending in [2, 5, 6] {
            assert_eq!(request(ending), Some(Request::Ending), "{ending}");
        }
        assert_eq!(request(3), None);
        assert_eq!(request(7), None);
    }

    /// Everything must fit in the five seconds Windows allows after the
    /// console closes, with room to spare for a slow machine.
    #[test]
    fn a_closing_console_is_handled_in_time() {
        assert!(REMOVE_PATIENCE < QUIT_GRACE);
        assert!(JOB_GRACE + QUIT_GRACE <= Duration::from_secs(4));
    }
}
