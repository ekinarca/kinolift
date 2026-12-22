//! Child-process plumbing: bounded runs, stderr capture, kill-on-drop and
//! kill-from-any-thread, so an abandoned or stalled FFmpeg never outlives
//! the job that started it.
//!
//! Children start in a process group of their own (see [`isolate`]), so
//! the terminal's Ctrl-C reaches Kinolift alone, and Kinolift stops them
//! through the job's cancel token. A stop kills the child with everything
//! it started (see [`Proc::kill_tree`]): `ffmpeg` on the `PATH` is often a
//! launcher (a shell wrapper, a Chocolatey or Scoop shim) that runs the
//! real FFmpeg as its own child.
//!
//! Every child is held behind a mutex, so another thread (a cancel hook, an
//! emergency stop) can kill it while its owner is blocked writing to or
//! reading from it. The owner never blocks in `wait()` while holding that
//! lock: it polls, so a kill can always get in. Because the standard
//! library remembers a reaped child's status, a late kill can never hit a
//! reused process id.

use crate::control::{CancelHook, CancelToken, EmergencyStop};
use crate::error::{MediaError, Result};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Lines of stderr kept for error reports.
const STDERR_TAIL_LINES: usize = 40;

/// How long a kill waits for the process to go away before giving up on
/// reaping it (a process stuck in uninterruptible I/O cannot be reaped).
const REAP_DEADLINE: Duration = Duration::from_secs(5);

/// How long a reader of a child's output may take to see the end of it once
/// the child has ended (see [`join_within`]).
pub(crate) const READER_PATIENCE: Duration = Duration::from_secs(5);

/// The result of the thread `reader`, once it ends, or `None` when it has
/// not ended within `patience`; the thread is then left to end on its own.
///
/// A reader of a child's pipe ends when every process holding the other
/// end has closed it. A process the child started outside its process
/// group (or its job object) survives the child's end and can keep the
/// pipe open for ever: waiting for the reader then would hang the caller,
/// whatever the child's time limit or a cancel said.
pub(crate) fn join_within<T>(reader: JoinHandle<T>, patience: Duration) -> Option<T> {
    let deadline = Instant::now() + patience;
    let mut sleep = Duration::from_millis(1);
    while !reader.is_finished() {
        let now = Instant::now();
        if now >= deadline {
            tracing::debug!(
                "a reader of a child's output did not end {} s after the child; left behind",
                patience.as_secs()
            );
            return None;
        }
        std::thread::sleep(sleep.min(deadline - now));
        sleep = (sleep * 2).min(Duration::from_millis(25));
    }
    reader.join().ok()
}

/// Collects what a child writes to a pipe, on a thread of its own so that
/// the child never blocks on a full pipe.
///
/// What has been read is shared, not handed over by the thread at the end:
/// after the child's end the pipe can stay open, held by a process that
/// inherited it (one the child left behind or, on macOS, one this program
/// was starting on another thread as the pipe was made), and the output the
/// child did write must not be taken for no output then.
pub(crate) struct Collector<T> {
    seen: Arc<Mutex<T>>,
    reader: JoinHandle<()>,
}

impl<T: Default + Send + 'static> Collector<T> {
    /// Run `read` on a thread called `name`; it adds what it reads to the
    /// value it is given, and locks it only to do so.
    pub(crate) fn spawn(
        name: &str,
        read: impl FnOnce(&Mutex<T>) + Send + 'static,
    ) -> std::io::Result<Self> {
        let seen = Arc::new(Mutex::new(T::default()));
        let shared = Arc::clone(&seen);
        let reader = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || read(&shared))?;
        Ok(Self { seen, reader })
    }

    /// Everything read, once the pipe has closed or, after the child has
    /// ended, has stayed open for [`READER_PATIENCE`].
    pub(crate) fn finish(self) -> T {
        let _ = join_within(self.reader, READER_PATIENCE);
        std::mem::take(&mut *self.seen.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

/// Collect the bytes of `pipe`.
pub(crate) fn collect_bytes(
    name: &str,
    mut pipe: impl Read + Send + 'static,
) -> std::io::Result<Collector<Vec<u8>>> {
    Collector::spawn(name, move |seen: &Mutex<Vec<u8>>| {
        let mut chunk = [0u8; 16 * 1024];
        loop {
            match pipe.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => seen
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
    })
}

/// Start a child in a process group of its own, and on Windows without a
/// console window when Kinolift runs inside a GUI process
/// (`CREATE_NEW_PROCESS_GROUP` and `CREATE_NO_WINDOW`).
///
/// A terminal sends Ctrl-C to its foreground process group, and a shell
/// passes the hang-up of a closing terminal on to its jobs' groups. In a
/// group of its own, FFmpeg gets neither: Kinolift alone does, and stops
/// FFmpeg through the job's cancel token. Otherwise FFmpeg could die of the
/// same keystroke a moment before the job heard of the stop, and the job
/// would fail as `ffmpeg_failed` instead of ending as cancelled. Kinolift's
/// own handlers (Ctrl-C, `SIGTERM`, `SIGHUP`, and Windows' console close,
/// logoff and shutdown events) are untouched, and an emergency stop kills
/// the children by process id, whatever their group.
///
/// No child reads from or writes to the terminal (their standard streams
/// are pipes or null), so a group outside the terminal's foreground is
/// never stopped for touching it.
pub(crate) fn isolate(cmd: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    }
    #[cfg(not(any(unix, windows)))]
    let _ = cmd;
}

fn lock(child: &Mutex<Proc>) -> MutexGuard<'_, Proc> {
    child.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A child and, on Windows, the job object that holds it and everything it
/// starts.
pub(crate) struct Proc {
    child: Child,
    /// Closed when the child is dropped, which ends whatever it left
    /// running (the job kills its processes when its last handle closes).
    #[cfg(windows)]
    job: Option<std::os::windows::io::OwnedHandle>,
}

impl Proc {
    fn new(child: Child) -> Self {
        #[cfg(windows)]
        let job = job::contain(&child);
        Self {
            child,
            #[cfg(windows)]
            job,
        }
    }

    /// [`Child::try_wait`].
    fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
        self.child.try_wait()
    }

    /// Kill the child and every process it started. Call it only after
    /// seeing the child run ([`Proc::try_wait`] gave `Ok(None)`): until it is
    /// reaped, its process id cannot be reused.
    ///
    /// On Unix the child leads a process group of its own (see
    /// [`isolate`]), whose id is its process id: the whole group is killed,
    /// so a launcher's FFmpeg goes with it. On Windows the job object that
    /// holds it is ended. Where neither is possible, the child alone is
    /// killed.
    fn kill_tree(&mut self) {
        #[cfg(unix)]
        {
            use rustix::process::{Pid, Signal, kill_process_group};
            let group = i32::try_from(self.child.id()).ok().and_then(Pid::from_raw);
            if let Some(group) = group
                && kill_process_group(group, Signal::KILL).is_ok()
            {
                return;
            }
        }
        #[cfg(windows)]
        if self.job.as_ref().is_some_and(job::terminate) {
            return;
        }
        let _ = self.child.kill();
    }
}

/// Job objects: a child and every process it starts, ended together.
#[cfg(windows)]
mod job {
    #![allow(
        unsafe_code,
        reason = "job objects are only reachable through the Win32 API"
    )]
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::process::Child;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject, TerminateJobObject,
    };

    /// A new job object that holds `child`, and from now on every process
    /// it starts, and that ends them all when its last handle closes;
    /// `None` when Windows refuses (the child is then killed on its own).
    ///
    /// The child is added just after it starts, so a process it started in
    /// that instant would escape; a launcher has not got that far yet.
    pub(super) fn contain(child: &Child) -> Option<OwnedHandle> {
        // SAFETY: both pointers may be null (default security, no name);
        // the call has no other inputs.
        let raw = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if raw.is_null() {
            return None;
        }
        // SAFETY: `raw` is a handle that was just opened and nothing else
        // owns; `OwnedHandle` closes it exactly once.
        let job = unsafe { OwnedHandle::from_raw_handle(raw) };
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let size = u32::try_from(size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>()).ok()?;
        // SAFETY: `job` is open; the pointer and size describe `limits`,
        // which outlives the call, as the information class requires.
        let set = unsafe {
            SetInformationJobObject(
                job.as_raw_handle(),
                JobObjectExtendedLimitInformation,
                (&raw const limits).cast(),
                size,
            )
        };
        if set == 0 {
            return None;
        }
        // SAFETY: both handles are open for the duration of the call: the
        // job is owned here and `child` owns its process handle.
        let assigned =
            unsafe { AssignProcessToJobObject(job.as_raw_handle(), child.as_raw_handle()) };
        (assigned != 0).then_some(job)
    }

    /// End every process in `job`; whether Windows did.
    pub(super) fn terminate(job: &OwnedHandle) -> bool {
        // SAFETY: `job` is an open job object handle.
        unsafe { TerminateJobObject(job.as_raw_handle(), 1) != 0 }
    }
}

// ---- registry of live children -------------------------------------------

struct Live {
    id: u64,
    child: Weak<Mutex<Proc>>,
    /// An encoder's unfinished output, removed by an emergency stop.
    partial: Option<PathBuf>,
    /// Shared with the child's owner: set when an emergency stop took the
    /// child.
    taken: Arc<AtomicBool>,
}

static LIVE: Mutex<Vec<Live>> = Mutex::new(Vec::new());
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Set by an emergency stop, under the registry lock; never cleared.
static STOPPED: AtomicBool = AtomicBool::new(false);

fn live() -> MutexGuard<'static, Vec<Live>> {
    LIVE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether an emergency stop has run: after one, this process starts no
/// more children, and jobs still running end as cancelled.
pub(crate) fn stopped() -> bool {
    STOPPED.load(Ordering::SeqCst)
}

/// Wait (bounded) for a killed child to be reaped.
fn reap(child: &Mutex<Proc>) {
    let deadline = Instant::now() + REAP_DEADLINE;
    let mut sleep = Duration::from_millis(1);
    loop {
        match lock(child).try_wait() {
            Ok(None) if Instant::now() < deadline => {}
            _ => return,
        }
        std::thread::sleep(sleep);
        sleep = (sleep * 2).min(Duration::from_millis(25));
    }
}

/// Kill `child` and wait (bounded) for it to be reaped. Returns whether it
/// was still running.
fn kill_and_reap(child: &Mutex<Proc>) -> bool {
    let mut guard = lock(child);
    let running = matches!(guard.try_wait(), Ok(None));
    if running {
        guard.kill_tree();
    }
    drop(guard);
    reap(child);
    running
}

/// A registry entry, as an emergency stop found it.
struct Entry {
    child: Weak<Mutex<Proc>>,
    partial: Option<PathBuf>,
    taken: Arc<AtomicBool>,
}

impl From<&Live> for Entry {
    fn from(l: &Live) -> Self {
        Self {
            child: l.child.clone(),
            partial: l.partial.clone(),
            taken: Arc::clone(&l.taken),
        }
    }
}

pub(crate) fn emergency_stop() -> EmergencyStop {
    // Set under the registry lock: a child that starts from now on sees the
    // flag when it registers and stops itself, so every child is either in
    // this list or never runs (see `ManagedChild::spawn`).
    let entries: Vec<Entry> = {
        let live = live();
        STOPPED.store(true, Ordering::SeqCst);
        live.iter().map(Entry::from).collect()
    };
    stop_entries(entries)
}

/// Take every child in `entries` that has not finished successfully: kill
/// it if it is still running, even while it writes the end of its file
/// (a file cut off there is unreadable), and remove its unfinished file.
/// A child that exited successfully is left to its owner, which moves its
/// complete file into place. So is one whose owner has dropped it: the
/// owner waited for it or killed it, and dealt with its file.
fn stop_entries(entries: Vec<Entry>) -> EmergencyStop {
    let mut report = EmergencyStop::default();
    for entry in entries {
        let Some(child) = entry.child.upgrade() else {
            continue;
        };
        // Decided under the child's lock, which its owner takes to read the
        // exit status: an owner that sees the child end also sees `taken`.
        let mut guard = lock(&child);
        let running = match guard.try_wait() {
            Ok(Some(status)) if status.success() => continue,
            Ok(Some(_)) => false,
            Ok(None) | Err(_) => {
                guard.kill_tree();
                true
            }
        };
        entry.taken.store(true, Ordering::SeqCst);
        // Looked at under the lock too: once it is released, the owner may
        // see the child end and remove the file first. It is gone either
        // way, and reported.
        let partial = entry.partial.filter(|path| path.exists());
        drop(guard);
        if running {
            reap(&child);
            report.killed += 1;
        }
        if let Some(path) = partial {
            match std::fs::remove_file(&path) {
                Ok(()) => report.removed.push(path),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => report.removed.push(path),
                Err(_) => {}
            }
        }
    }
    report
}

/// Kills a child from any thread.
#[derive(Clone)]
pub(crate) struct KillHandle(Weak<Mutex<Proc>>);

impl KillHandle {
    /// Kill the child if it is still running.
    pub(crate) fn kill(&self) {
        if let Some(child) = self.0.upgrade() {
            let mut guard = lock(&child);
            if matches!(guard.try_wait(), Ok(None)) {
                guard.kill_tree();
            }
        }
    }
}

// ---- stderr ----------------------------------------------------------------

/// Collects the last lines a child writes to stderr, on its own thread so
/// the child never blocks on a full pipe.
pub(crate) struct StderrTail {
    lines: Option<Collector<VecDeque<String>>>,
}

impl StderrTail {
    pub(crate) fn spawn(stderr: ChildStderr) -> Self {
        let lines = Collector::spawn("ffmpeg-stderr", move |tail: &Mutex<VecDeque<String>>| {
            for line in BufReader::new(stderr).split(b'\n') {
                let Ok(line) = line else { break };
                let text = String::from_utf8_lossy(&line).trim_end().to_string();
                if text.is_empty() {
                    continue;
                }
                tracing::trace!(target: "kinolift_media::ffmpeg", "{text}");
                let mut tail = tail.lock().unwrap_or_else(PoisonError::into_inner);
                if tail.len() == STDERR_TAIL_LINES {
                    tail.pop_front();
                }
                tail.push_back(text);
            }
        })
        .ok();
        Self { lines }
    }

    /// Wait for the child to close stderr and return the collected lines.
    /// Called once the child has ended: waits no longer than
    /// [`READER_PATIENCE`] for a pipe that stays open, and returns the lines
    /// read by then (see [`Collector`]).
    pub(crate) fn join(self) -> Vec<String> {
        self.lines
            .map(|lines| lines.finish().into())
            .unwrap_or_default()
    }
}

/// Describe an exit status for humans.
pub(crate) fn describe(status: ExitStatus) -> String {
    match status.code() {
        Some(code) => format!("exit code {code}"),
        None => crate::error::KILLED.to_string(),
    }
}

// ---- bounded runs ----------------------------------------------------------

/// Output of a bounded run.
pub(crate) struct Captured {
    pub stdout: Vec<u8>,
    /// The last lines the tool wrote to stderr.
    pub stderr: Vec<String>,
}

/// Run `cmd` to completion, capturing stdout and the stderr tail. Kills the
/// child if it exceeds `timeout`.
pub(crate) fn run_capture(tool: &str, cmd: Command, timeout: Duration) -> Result<Captured> {
    run_capture_until(tool, cmd, timeout, None)
}

/// [`run_capture`], also killing the child as soon as `cancel` fires, which
/// then ends the call with [`MediaError::Cancelled`].
pub(crate) fn run_capture_until(
    tool: &str,
    mut cmd: Command,
    timeout: Duration,
    cancel: Option<&CancelToken>,
) -> Result<Captured> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = ManagedChild::spawn(tool, cmd)?;
    if let Some(token) = cancel {
        child.kill_on_cancel(token);
    }
    let Some(stdout) = child.stdout.take() else {
        return Err(MediaError::Spawn {
            tool: tool.to_string(),
            source: std::io::Error::other("the output pipe was not created"),
        });
    };
    let output = collect_bytes("tool-stdout", stdout).map_err(|source| MediaError::Spawn {
        tool: tool.to_string(),
        source,
    })?;
    let status = child.wait_until(Instant::now() + timeout);
    if !matches!(status, Ok(Some(_))) {
        child.kill();
    }
    let stdout = output.finish();
    let stderr = child.stderr_tail();
    if child.taken() || cancel.is_some_and(CancelToken::is_cancelled) {
        return Err(MediaError::Cancelled);
    }
    let status = match status {
        Ok(Some(status)) => status,
        Ok(None) => {
            return Err(MediaError::Timeout {
                tool: tool.to_string(),
                seconds: timeout.as_secs(),
            });
        }
        Err(source) => {
            return Err(MediaError::Spawn {
                tool: tool.to_string(),
                source,
            });
        }
    };
    if !status.success() {
        return Err(MediaError::tool_failed(
            tool,
            describe(status),
            stderr.join("\n"),
        ));
    }
    Ok(Captured { stdout, stderr })
}

/// Run an ffmpeg command that writes `-progress pipe:1` to stdout, reporting
/// progress and stopping it when `cancel` fires. Returns the stderr tail.
pub(crate) fn run_with_progress(
    tool: &str,
    cmd: Command,
    cancel: Option<&CancelToken>,
    on_progress: &mut dyn FnMut(&crate::control::Progress),
) -> Result<Vec<String>> {
    run_with_progress_writing(tool, cmd, cancel, on_progress, None)
}

/// [`run_with_progress`] for a command that writes the unfinished file
/// `partial`, which an emergency stop removes while the command runs.
pub(crate) fn run_with_progress_writing(
    tool: &str,
    mut cmd: Command,
    cancel: Option<&CancelToken>,
    on_progress: &mut dyn FnMut(&crate::control::Progress),
    partial: Option<&Path>,
) -> Result<Vec<String>> {
    use std::sync::mpsc;
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = ManagedChild::spawn(tool, cmd)?;
    child.set_partial(partial.map(Path::to_path_buf));
    if let Some(token) = cancel {
        child.kill_on_cancel(token);
    }
    let Some(stdout) = child.stdout.take() else {
        return Err(MediaError::Spawn {
            tool: tool.to_string(),
            source: std::io::Error::other("the progress pipe was not created"),
        });
    };
    let (tx, rx) = mpsc::channel::<String>();
    let reader = std::thread::Builder::new()
        .name("ffmpeg-progress".into())
        .spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        })
        .map_err(|source| MediaError::Spawn {
            tool: tool.to_string(),
            source,
        })?;

    let mut progress = crate::control::Progress::default();
    loop {
        if cancel.is_some_and(CancelToken::is_cancelled) {
            child.kill();
            let _ = join_within(reader, READER_PATIENCE);
            return Err(MediaError::Cancelled);
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => {
                if progress.absorb(&line) {
                    on_progress(&progress);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let _ = reader.join();
    if cancel.is_some_and(CancelToken::is_cancelled) {
        child.kill();
        return Err(MediaError::Cancelled);
    }
    child.finish()
}

// ---- managed children ------------------------------------------------------

/// A running child that is killed if dropped before it was waited on, and
/// that other threads can kill through a [`KillHandle`].
pub(crate) struct ManagedChild {
    child: Arc<Mutex<Proc>>,
    id: u64,
    /// Set when an emergency stop took the child (see [`stop_entries`]).
    taken: Arc<AtomicBool>,
    /// The child's stdin, when piped.
    pub(crate) stdin: Option<ChildStdin>,
    /// The child's stdout, when piped.
    pub(crate) stdout: Option<ChildStdout>,
    pub(crate) tool: String,
    stderr: Option<StderrTail>,
    status: Option<ExitStatus>,
    hook: Option<CancelHook>,
}

impl ManagedChild {
    /// Start `cmd`. Fails as [`MediaError::Cancelled`] once an emergency
    /// stop has run: nothing may outlive the exit that follows it.
    pub(crate) fn spawn(tool: &str, cmd: Command) -> Result<Self> {
        Self::start(tool, cmd, true).map(|(child, _)| child)
    }

    /// Start `cmd` like [`ManagedChild::spawn`], but hand its stderr pipe
    /// (when piped) to the caller instead of collecting its last lines, for
    /// runs that read every line themselves. [`ManagedChild::stderr_tail`]
    /// is then empty.
    pub(crate) fn spawn_reading_stderr(
        tool: &str,
        cmd: Command,
    ) -> Result<(Self, Option<ChildStderr>)> {
        Self::start(tool, cmd, false)
    }

    /// Start `cmd` and register it for emergency stops. Its stderr tail is
    /// collected when `tail_stderr` is set; otherwise the stderr pipe is
    /// returned.
    fn start(
        tool: &str,
        mut cmd: Command,
        tail_stderr: bool,
    ) -> Result<(Self, Option<ChildStderr>)> {
        if stopped() {
            return Err(MediaError::Cancelled);
        }
        isolate(&mut cmd);
        let mut child = cmd.spawn().map_err(|source| MediaError::Spawn {
            tool: tool.to_string(),
            source,
        })?;
        let (stderr, stderr_pipe) = match child.stderr.take() {
            Some(pipe) if tail_stderr => (Some(StderrTail::spawn(pipe)), None),
            pipe => (None, pipe),
        };
        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let child = Arc::new(Mutex::new(Proc::new(child)));
        let taken = Arc::new(AtomicBool::new(false));
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let mut registry = live();
        if stopped() {
            // An emergency stop ran while the child started, and did not
            // see it: stop it here.
            drop(registry);
            kill_and_reap(&child);
            return Err(MediaError::Cancelled);
        }
        registry.push(Live {
            id,
            child: Arc::downgrade(&child),
            partial: None,
            taken: Arc::clone(&taken),
        });
        drop(registry);
        let managed = Self {
            child,
            id,
            taken,
            stdin,
            stdout,
            tool: tool.to_string(),
            stderr,
            status: None,
            hook: None,
        };
        Ok((managed, stderr_pipe))
    }

    /// A handle that kills this child from any thread.
    pub(crate) fn kill_handle(&self) -> KillHandle {
        KillHandle(Arc::downgrade(&self.child))
    }

    /// Kill the child as soon as `token` is cancelled.
    pub(crate) fn kill_on_cancel(&mut self, token: &CancelToken) {
        let handle = self.kill_handle();
        self.hook = Some(token.on_cancel(move || handle.kill()));
    }

    /// Name the unfinished output this child writes, so an emergency stop
    /// that takes the child removes it.
    pub(crate) fn set_partial(&self, partial: Option<PathBuf>) {
        if let Some(entry) = live().iter_mut().find(|l| l.id == self.id) {
            entry.partial = partial;
        }
    }

    /// Poll for exit until `deadline`; `Ok(None)` if still running then.
    pub(crate) fn wait_until(&mut self, deadline: Instant) -> std::io::Result<Option<ExitStatus>> {
        if let Some(status) = self.status {
            return Ok(Some(status));
        }
        let mut sleep = Duration::from_millis(1);
        loop {
            if let Some(status) = lock(&self.child).try_wait()? {
                self.status = Some(status);
                return Ok(Some(status));
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(None);
            }
            std::thread::sleep(sleep.min(deadline - now));
            sleep = (sleep * 2).min(Duration::from_millis(25));
        }
    }

    /// Wait for the child to exit. Polls, so a kill from another thread is
    /// never locked out.
    pub(crate) fn wait(&mut self) -> std::io::Result<ExitStatus> {
        loop {
            if let Some(status) = self.wait_until(Instant::now() + Duration::from_secs(3600))? {
                return Ok(status);
            }
        }
    }

    /// Whether an emergency stop took the child: killed it (or found it
    /// failed) and removed its unfinished file. Final once the child's exit
    /// has been seen.
    pub(crate) fn taken(&self) -> bool {
        self.taken.load(Ordering::SeqCst)
    }

    /// The last lines the child wrote to stderr (waits for it to close).
    pub(crate) fn stderr_tail(&mut self) -> Vec<String> {
        self.stderr.take().map(StderrTail::join).unwrap_or_default()
    }

    /// Wait for exit and describe how the child failed, for when a pipe to
    /// it broke. Never blocks on a child that does not exit: it is killed
    /// if it is still running. [`MediaError::Cancelled`] if an emergency
    /// stop took it.
    pub(crate) fn failure(&mut self) -> MediaError {
        self.stdin = None;
        let status =
            if let Ok(Some(status)) = self.wait_until(Instant::now() + Duration::from_secs(10)) {
                Some(status)
            } else {
                self.kill();
                self.status
            };
        let tail = self.stderr_tail();
        if self.taken() {
            return MediaError::Cancelled;
        }
        MediaError::tool_failed(
            &self.tool,
            status.map_or_else(|| "did not exit".to_string(), describe),
            tail.join("\n"),
        )
    }

    /// Wait for exit and turn failure into an error carrying the stderr
    /// tail; [`MediaError::Cancelled`] if an emergency stop took the child,
    /// whatever its exit status.
    pub(crate) fn finish(mut self) -> Result<Vec<String>> {
        self.stdin = None;
        let status = self.wait().map_err(|source| MediaError::Spawn {
            tool: self.tool.clone(),
            source,
        })?;
        let tail = self.stderr_tail();
        if self.taken() {
            return Err(MediaError::Cancelled);
        }
        if status.success() {
            Ok(tail)
        } else {
            Err(MediaError::tool_failed(
                &self.tool,
                describe(status),
                tail.join("\n"),
            ))
        }
    }

    /// Kill the child now (used when a job is cancelled or abandoned).
    pub(crate) fn kill(&mut self) {
        if self.status.is_none() {
            kill_and_reap(&self.child);
            self.status = lock(&self.child).try_wait().ok().flatten();
        }
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        self.hook = None;
        self.kill();
        live().retain(|l| l.id != self.id);
    }
}

#[cfg(all(test, unix))]
impl ManagedChild {
    /// This child's registry entry, as an emergency stop sees it.
    fn entry(&self) -> Entry {
        live()
            .iter()
            .find(|l| l.id == self.id)
            .map(Entry::from)
            .expect("a running child is registered")
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// An emergency stop takes every child that has not finished
    /// successfully: it kills one still writing the end of its file and
    /// removes that file, and removes the file of one that failed. A child
    /// that exited successfully keeps its file, and so does one its owner
    /// has dropped. Owners of taken children see them cancelled, whatever
    /// their exit status. (Run on chosen children: the real stop is final
    /// for the process.)
    #[test]
    fn an_emergency_stop_takes_only_what_has_not_finished() {
        let dir = tempfile::tempdir().unwrap();
        let start = |name: &str, script: &str| {
            let path = dir.path().join(name);
            let mut cmd = Command::new("/bin/sh");
            cmd.args(["-c", script, "sh"])
                .arg(&path)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped());
            let child = ManagedChild::spawn("sh", cmd).unwrap();
            child.set_partial(Some(path.clone()));
            (child, path)
        };
        let (mut done, done_file) = start("done", r#"printf done > "$1""#);
        let (finishing, finishing_file) =
            start("finishing", r#"printf part > "$1"; exec sleep 30"#);
        let (mut failed, failed_file) = start("failed", r#"printf part > "$1"; exit 3"#);
        let (dropped, dropped_file) = start("dropped", r#"printf part > "$1"; exec sleep 30"#);
        let deadline = Instant::now() + Duration::from_secs(10);
        assert!(done.wait_until(deadline).unwrap().unwrap().success());
        assert!(!failed.wait_until(deadline).unwrap().unwrap().success());
        while !(finishing_file.exists() && dropped_file.exists()) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        let entries = [&done, &finishing, &failed, &dropped].map(ManagedChild::entry);
        drop(dropped);

        let report = stop_entries(entries.into());
        assert_eq!(report.killed, 1, "{report:?}");
        assert_eq!(
            report.removed,
            [finishing_file.clone(), failed_file.clone()],
            "{report:?}"
        );
        assert!(done_file.exists() && dropped_file.exists());
        assert!(!finishing_file.exists() && !failed_file.exists());
        assert!(!done.taken());
        assert!(done.finish().is_ok());
        assert!(matches!(finishing.finish(), Err(MediaError::Cancelled)));
        assert!(matches!(failed.failure(), MediaError::Cancelled));
    }

    /// Set in the process [`a_terminal_interrupt_reaches_kinolift_alone`]
    /// starts.
    const INTERRUPTED_JOB: &str = "KINOLIFT_TEST_INTERRUPTED_JOB";

    /// What the interrupted job prints once its child runs.
    const CHILD_RUNNING: &str = "child running";

    /// A terminal's Ctrl-C goes to its foreground process group: here a
    /// process standing in for Kinolift, in a group of its own as a shell
    /// job is, that catches the signal as the CLI does. The child it started
    /// the way every FFmpeg starts must still be running once the signal is
    /// caught, so that the job, not the signal, stops it. Twenty times, as a
    /// race would show itself.
    #[test]
    fn a_terminal_interrupt_reaches_kinolift_alone() {
        if std::env::var_os(INTERRUPTED_JOB).is_some() {
            return interrupted_job();
        }
        let this_test = "process::tests::a_terminal_interrupt_reaches_kinolift_alone";
        for run in 1..=20 {
            let mut job = Command::new(std::env::current_exe().unwrap());
            job.args(["--exact", this_test, "--nocapture", "--test-threads=1"])
                .env(INTERRUPTED_JOB, "1")
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            std::os::unix::process::CommandExt::process_group(&mut job, 0);
            let mut job = job.spawn().unwrap();
            let mut out = BufReader::new(job.stdout.take().unwrap());
            let mut seen = String::new();
            let mut line = String::new();
            // The test harness writes the test's name on the same line.
            while !line.trim_end().ends_with(CHILD_RUNNING) {
                line.clear();
                if out.read_line(&mut line).unwrap() == 0 {
                    break;
                }
                seen.push_str(&line);
            }
            // Ctrl-C, to the job's whole group.
            let pressed = Command::new("kill")
                .args(["-s", "INT", "--", &format!("-{}", job.id())])
                .status()
                .unwrap();
            assert!(pressed.success(), "run {run}: kill failed");
            out.read_to_string(&mut seen).unwrap();
            let status = job.wait().unwrap();
            let mut errors = String::new();
            job.stderr
                .take()
                .unwrap()
                .read_to_string(&mut errors)
                .unwrap();
            assert!(status.success(), "run {run}: {status}\n{seen}{errors}");
        }
    }

    /// The job [`a_terminal_interrupt_reaches_kinolift_alone`] interrupts.
    fn interrupted_job() {
        let token = CancelToken::new();
        let caught = token.clone();
        ctrlc::set_handler(move || caught.cancel()).unwrap();
        // `sleep` dies of an interrupt, as FFmpeg stops on one.
        let mut cmd = Command::new("sleep");
        cmd.arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let mut child = ManagedChild::spawn("sleep", cmd).unwrap();
        println!("{CHILD_RUNNING}");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !token.is_cancelled() {
            assert!(Instant::now() < deadline, "the interrupt never came");
            std::thread::sleep(Duration::from_millis(1));
        }
        // A child that got the interrupt as well has died of it by now.
        let ended = child
            .wait_until(Instant::now() + Duration::from_millis(200))
            .unwrap();
        assert_eq!(ended, None, "the child got the interrupt too");
        child.kill();
    }

    /// Whether the process `pid` still runs (a zombie counts as gone).
    fn alive(pid: &str) -> bool {
        Command::new("ps")
            .args(["-o", "stat=", "-p", pid])
            .output()
            .is_ok_and(|o| {
                let stat = String::from_utf8_lossy(&o.stdout);
                o.status.success() && !stat.trim().is_empty() && !stat.trim().starts_with('Z')
            })
    }

    /// The process id `script` wrote to `file`, once it has.
    fn written_pid(file: &Path) -> String {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok(text) = std::fs::read_to_string(file)
                && !text.trim().is_empty()
            {
                return text.trim().to_string();
            }
            assert!(Instant::now() < deadline, "no pid in {}", file.display());
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Run `script` (`$1` names a file for a pid) with [`run_capture`] and a
    /// one-second limit, on a thread, and return the result once it comes,
    /// with how long it took; `None` after `patience`.
    fn capture_script(
        script: &str,
        pid_file: &Path,
        patience: Duration,
    ) -> Option<(Result<Captured>, Duration)> {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", script, "sh"]).arg(pid_file);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let started = Instant::now();
            let result = run_capture("ffmpeg", cmd, Duration::from_secs(1));
            let _ = tx.send((result, started.elapsed()));
        });
        rx.recv_timeout(patience).ok()
    }

    /// FFmpeg on the `PATH` is often a launcher that runs the real one as
    /// its child (a wrapper script that does not `exec`). A time limit, like
    /// a cancel, ends both, and the call returns at once instead of waiting
    /// for the real FFmpeg to close the output it inherited.
    #[test]
    fn a_kill_ends_what_the_child_started() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("pid");
        let result = capture_script(
            r#"sleep 100000 & echo $! > "$1"; wait"#,
            &pid_file,
            Duration::from_secs(15),
        );
        let grandchild = written_pid(&pid_file);
        let deadline = Instant::now() + Duration::from_secs(5);
        while alive(&grandchild) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        let survived = alive(&grandchild);
        if survived {
            let _ = Command::new("kill").args(["-9", &grandchild]).status();
        }
        let (result, took) = result.expect("the call returns despite the launcher's child");
        assert!(
            matches!(result, Err(MediaError::Timeout { .. })),
            "{:?}",
            result.err()
        );
        assert!(took < Duration::from_secs(4), "took {took:?}");
        assert!(!survived, "the launcher's child outlived the kill");
    }

    /// A process the child moved out of its process group survives the
    /// kill and keeps the output pipe open; the call still returns soon
    /// after the child's end.
    #[test]
    fn an_escaped_process_holding_the_output_does_not_hang_the_call() {
        if Command::new("perl").arg("-v").output().is_err() {
            eprintln!("SKIP: perl, which moves the test's process out of its group, is missing");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("pid");
        let result = capture_script(
            r#"perl -e 'setpgrp(0, 0); exec "sleep", "100000"' & echo $! > "$1"; wait"#,
            &pid_file,
            Duration::from_secs(30),
        );
        let escaped = written_pid(&pid_file);
        let _ = Command::new("kill").args(["-9", &escaped]).status();
        let (result, took) = result.expect("the call returns despite the open pipe");
        assert!(
            matches!(result, Err(MediaError::Timeout { .. })),
            "{:?}",
            result.err()
        );
        let limit = Duration::from_secs(1) + REAP_DEADLINE + READER_PATIENCE * 2;
        assert!(took < limit, "took {took:?}");
    }

    /// Output is not lost when the pipes stay open after the child's end,
    /// held by a process it left behind: a probe that printed its answer is
    /// never read as one that printed nothing.
    #[test]
    fn output_is_kept_when_the_pipes_stay_open() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("pid");
        let result = capture_script(
            r#"sleep 100000 & echo $! > "$1"; echo answer; echo warning >&2"#,
            &pid_file,
            Duration::from_secs(60),
        );
        let _ = Command::new("kill")
            .args(["-9", &written_pid(&pid_file)])
            .status();
        let (result, _) = result.expect("the call returns despite the open pipes");
        let captured = result.unwrap();
        assert_eq!(captured.stdout, b"answer\n");
        assert_eq!(captured.stderr, ["warning"]);
    }

    #[test]
    fn a_blocked_reader_is_released_by_a_kill_from_another_thread() {
        // `sleep` stands in for an FFmpeg that stopped reading its input.
        let mut cmd = Command::new("sleep");
        cmd.arg("30").stdin(Stdio::piped()).stdout(Stdio::piped());
        let mut child = ManagedChild::spawn("sleep", cmd).unwrap();
        let token = CancelToken::new();
        child.kill_on_cancel(&token);
        let mut stdout = child.stdout.take().unwrap();
        let started = Instant::now();
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            token.cancel();
        });
        let mut buf = [0u8; 16];
        // Blocks until the child dies and its end of the pipe closes.
        assert_eq!(stdout.read(&mut buf).unwrap(), 0);
        canceller.join().unwrap();
        assert!(started.elapsed() < Duration::from_secs(10));
        assert!(!child.wait().unwrap().success());
    }
}
