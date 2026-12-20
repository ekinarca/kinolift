//! The output file: checking the paths, and reserving the output name for
//! one job at a time.
//!
//! Two jobs writing one output would share the encoder's partial file and
//! leave a corrupt mix of both encodes behind, reported as verified. So a
//! job holds an exclusive lock on a small hidden file next to the output,
//! `.<name>.kinolift-lock`, from before the probe until its last check, and
//! a second job for the same output fails with `output_busy`. It tries for
//! [`LOCK_PATIENCE`] first: a lock can stay held for a moment after its job
//! let it go (on Unix a child process another thread is starting holds a
//! copy of every open file until it runs its program, and the lock with
//! it), and two jobs run one after the other must not be refused for that.
//!
//! - **Unix**: an `flock` on the lock file. The kernel releases it when the
//!   process ends, however it ends, so a crash never leaves a stale lock.
//!   The file is deleted while the lock is still held; a job that opened
//!   the old file just before must not believe it holds the lock on a name
//!   that now points elsewhere, so after locking, a job checks that the
//!   name still refers to the file it locked, and starts over if not.
//! - **Windows**: the lock file is opened with no sharing at all and marked
//!   delete-on-close: a second opener gets a sharing violation, and the
//!   system deletes the file when the job's handle closes, including when
//!   the process is killed.
//!
//! Locks are advisory between Kinolift jobs: other programs are not stopped
//! from writing the output.
//!
//! On a file system that cannot lock files (some network shares), a job
//! runs unprotected and says so with an `output_unlocked` warning. It then
//! touches no file it cannot be sure is its own: an unfinished file next to
//! the output may belong to another job that is running right now.

use crate::cleanup::Registration;
use crate::error::EngineError;
use kinolift_media::encode::Container;
use kinolift_proto::{Finding, Severity};
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

/// How often to start over when the lock file is replaced under us (another
/// job finished and deleted it at that moment). Two would do; more covers a
/// burst of jobs.
const LOCK_ATTEMPTS: u32 = 8;

/// How long a job waits for a lock that is held: much longer than a lock
/// stays held after its job let it go, much shorter than any job.
const LOCK_PATIENCE: std::time::Duration = std::time::Duration::from_millis(1500);

/// How often a job looks again at a lock that is held.
const LOCK_POLL: std::time::Duration = std::time::Duration::from_millis(25);

/// The checked paths of a job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Paths {
    /// The output container, from the extension.
    pub container: Container,
    /// The input, canonical.
    pub input: PathBuf,
    /// The output, in its canonical folder.
    pub output: PathBuf,
}

/// The input's canonical path, once it is known to be a non-empty file.
pub(crate) fn check_input(input: &Path) -> Result<PathBuf, EngineError> {
    let cannot_open = |source| {
        EngineError::Media(kinolift_media::MediaError::Io {
            action: "cannot open",
            path: input.to_path_buf(),
            source,
        })
    };
    let canonical = input.canonicalize().map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            EngineError::InputNotFound(input.to_path_buf())
        } else {
            cannot_open(e)
        }
    })?;
    let meta = std::fs::metadata(&canonical).map_err(cannot_open)?;
    if meta.is_dir() {
        return Err(EngineError::InvalidJob(format!(
            "{} is a folder, not a video file",
            input.display()
        )));
    }
    if meta.len() == 0 {
        return Err(EngineError::InputUnreadable {
            path: input.to_path_buf(),
            detail: "the file is empty".into(),
        });
    }
    Ok(canonical)
}

/// Validate the input and output paths before any work starts.
pub(crate) fn check_paths(
    input: &Path,
    output: &Path,
    overwrite: bool,
) -> Result<Paths, EngineError> {
    let container = Container::from_path(output).ok_or_else(|| {
        EngineError::InvalidJob(format!(
            "cannot tell the container from {}; use .mkv, .mp4 or .mov",
            output.display()
        ))
    })?;
    let canonical_input = check_input(input)?;
    let parent = match output.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let dir = match parent.canonicalize() {
        Ok(dir) => dir,
        Err(e)
            if matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            return Err(EngineError::OutputFolderMissing(parent));
        }
        Err(source) => {
            return Err(EngineError::OutputNotWritable {
                dir: parent,
                source,
            });
        }
    };
    if !dir.is_dir() {
        return Err(EngineError::InvalidJob(format!(
            "{} is not a folder",
            parent.display()
        )));
    }
    let name = output.file_name().ok_or_else(|| {
        EngineError::InvalidJob(format!("{} is not a file name", output.display()))
    })?;
    let output = dir.join(name);
    let canonical_output = output.canonicalize().unwrap_or_else(|_| output.clone());
    if canonical_output == canonical_input {
        return Err(EngineError::OutputIsInput);
    }
    check_existing(&canonical_input, &output, overwrite)?;
    Ok(Paths {
        container,
        input: canonical_input,
        output,
    })
}

/// Refuse an output that is the input under another name, a folder, or an
/// existing file that may not be replaced.
pub(crate) fn check_existing(
    input: &Path,
    output: &Path,
    overwrite: bool,
) -> Result<(), EngineError> {
    let Ok(meta) = std::fs::metadata(output) else {
        return Ok(());
    };
    if let Ok(input_meta) = std::fs::metadata(input)
        && same_file(&input_meta, &meta)
    {
        // A hard link, or a name that differs only in case on a file system
        // that ignores case (exFAT, NTFS, CIFS on Linux keep the typed
        // spelling, so the path comparison alone misses it).
        return Err(EngineError::OutputIsInput);
    }
    if meta.is_dir() {
        return Err(EngineError::InvalidJob(format!(
            "{} is a folder; choose a file name for the output",
            output.display()
        )));
    }
    if !overwrite {
        return Err(EngineError::OutputExists(output.to_path_buf()));
    }
    Ok(())
}

/// Whether two files' metadata describe the same file.
#[cfg(unix)]
fn same_file(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    (a.dev(), a.ino()) == (b.dev(), b.ino())
}

/// Whether two files' metadata describe the same file. Windows'
/// `canonicalize` already returns the name as stored on disk, which the
/// path comparison catches; std does not expose the file index here.
#[cfg(not(unix))]
fn same_file(_: &std::fs::Metadata, _: &std::fs::Metadata) -> bool {
    false
}

/// A hidden sibling of `output`: `.<name><suffix>`, with the output's name
/// as the operating system holds it. Like the partial file, it maps every
/// output to a name of its own, also when the output's name is not valid
/// Unicode, so one lock covers exactly the outputs that share one partial
/// file: one.
fn sibling(output: &Path, suffix: &str) -> PathBuf {
    let mut name = std::ffi::OsString::from(".");
    name.push(output.file_name().unwrap_or_else(|| "output".as_ref()));
    name.push(suffix);
    output.with_file_name(name)
}

/// The partial file the encoder writes before moving it into place:
/// `<name>.kinolift-partial`, visible. kinolift-media names it; this only
/// asks, so the emergency exit and the sweep of stale files find the very
/// file the encoder writes.
pub(crate) fn partial_path(output: &Path) -> PathBuf {
    kinolift_media::encode::partial_path(output)
}

/// The folder an unfinished job for `output` keeps its work in:
/// `.<name>.kinolift` next to it, hidden (see [`crate::job`]).
pub(crate) fn job_dir_path(output: &Path) -> PathBuf {
    sibling(output, ".kinolift")
}

/// The lock file of `output`: `.<name>.kinolift-lock`, hidden.
pub(crate) fn lock_path(output: &Path) -> PathBuf {
    sibling(output, ".kinolift-lock")
}

fn not_writable(output: &Path, source: io::Error) -> EngineError {
    let dir = output
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    EngineError::OutputNotWritable { dir, source }
}

/// The exclusive right to write one output, held for a whole job.
#[derive(Debug)]
pub(crate) struct OutputLock {
    path: PathBuf,
    /// The locked file; `None` when the file system cannot lock.
    file: Option<File>,
    /// Whether this job created the lock file (and so may delete it when
    /// it could not lock it).
    created: bool,
}

impl OutputLock {
    /// A lock file that could not be locked (the file system cannot): it
    /// protects nothing. `created` says whether this job created the file.
    #[cfg_attr(
        windows,
        allow(
            dead_code,
            reason = "Windows holds every lock file it can open; only tests need an unlocked one there"
        )
    )]
    fn unlocked(path: PathBuf, created: bool) -> Self {
        Self {
            path,
            file: None,
            created,
        }
    }

    /// What [`OutputLock::acquire`] returns for `output` on a file system
    /// that cannot lock files, for tests on file systems that can.
    #[cfg(test)]
    pub(crate) fn unlocked_for_test(output: &Path) -> Self {
        Self::unlocked(lock_path(output), false)
    }

    /// Lock `output` for this job, registering the lock file for an
    /// emergency exit. Also returns a finding when the file system cannot
    /// lock files, in which case the job runs unprotected.
    ///
    /// # Errors
    ///
    /// [`EngineError::OutputBusy`] when another job holds it, and
    /// [`EngineError::OutputNotWritable`] when the lock file cannot be
    /// created (which proves the folder is not writable).
    pub(crate) fn acquire(
        output: &Path,
        registration: &Registration,
    ) -> Result<(Self, Option<Finding>), EngineError> {
        let path = lock_path(output);
        let started = std::time::Instant::now();
        let (lock, finding) = loop {
            match imp::acquire(output, &path) {
                Err(EngineError::OutputBusy(_)) if started.elapsed() < LOCK_PATIENCE => {
                    std::thread::sleep(LOCK_POLL);
                }
                other => break other?,
            }
        };
        if lock.file.is_some() || lock.created {
            registration.lock(&path);
        }
        Ok((lock, finding))
    }

    /// Whether the lock is really held: `false` on a file system that
    /// cannot lock files, where another job may be writing the same output.
    pub(crate) fn is_held(&self) -> bool {
        self.file.is_some()
    }

    /// Clear the way for this job's partial file: deal with a file an
    /// earlier job left under that name next to `output`, the output this
    /// lock is for. Only a held lock proves that no running job owns that
    /// file, so without one nothing is touched (the encoder then replaces a
    /// stale file when it starts writing).
    ///
    /// Such a file is not always rubbish. A job whose finished video could
    /// not be given a name of its own (the folder turned read-only, another
    /// program held the file) reported it there, so it may be the only copy
    /// of a finished video. It is moved to a visible name that no job uses
    /// ([`kinolift_media::encode::set_aside`]), with a notice. Only a file
    /// that is just a second name of another (Unix tells: a moved file whose
    /// old name could not be removed) is removed.
    ///
    /// # Errors
    ///
    /// [`EngineError::OutputNotWritable`] when the file is there and can be
    /// neither moved nor removed: the encoder would overwrite it.
    pub(crate) fn sweep_stale_partial(
        &self,
        output: &Path,
    ) -> Result<Option<Finding>, EngineError> {
        if !self.is_held() {
            return Ok(None);
        }
        let partial = partial_path(output);
        let Ok(meta) = std::fs::symlink_metadata(&partial) else {
            return Ok(None);
        };
        if !meta.is_file() {
            return Ok(None);
        }
        let name = |p: &Path| {
            p.file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
        };
        if second_name(&meta) {
            std::fs::remove_file(&partial).map_err(|e| not_writable(output, e))?;
            return Ok(Some(Finding {
                code: "stale_partial_removed".into(),
                severity: Severity::Info,
                message: format!(
                    "Removed {}, a second name an earlier job left on a file that has another.",
                    name(&partial)
                ),
            }));
        }
        let kept = kinolift_media::encode::set_aside(&partial, output)
            .map_err(|e| not_writable(output, e))?;
        Ok(Some(Finding {
            code: "stale_partial_kept".into(),
            severity: Severity::Notice,
            message: format!(
                "{} ({} bytes), which an earlier job left behind, is now {}: it may be a finished video that could not be renamed, or the start of an interrupted one. Play it to check; delete it if it is not needed.",
                name(&partial),
                meta.len(),
                name(&kept)
            ),
        }))
    }
}

impl Drop for OutputLock {
    fn drop(&mut self) {
        imp::release(self);
    }
}

/// Whether `meta` describes a file with another name too, so removing this
/// one loses nothing.
#[cfg(unix)]
fn second_name(meta: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    meta.nlink() > 1
}

/// Whether `meta` describes a file with another name too. std does not
/// expose the link count on Windows, so it is never assumed there.
#[cfg(not(unix))]
fn second_name(_: &std::fs::Metadata) -> bool {
    false
}

/// The finding for a file system without locks. A warning: two jobs that
/// write one output at once both report success for a corrupt file.
#[cfg(unix)]
fn unlocked_finding(output: &Path, error: &io::Error) -> Finding {
    Finding {
        code: "output_unlocked".into(),
        severity: Severity::Warning,
        message: format!(
            "The file system holding {} cannot lock files ({error}), so Kinolift cannot stop two jobs from writing it at once; run one job per output.",
            output.display()
        ),
    }
}

#[cfg(unix)]
mod imp {
    use super::{EngineError, LOCK_ATTEMPTS, OutputLock, not_writable, unlocked_finding};
    use kinolift_proto::Finding;
    use std::fs::{File, OpenOptions, TryLockError};
    use std::io;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    use std::path::Path;

    /// Open options for the lock file: write access (so that locking works
    /// on every file system), never through a symbolic link.
    fn options() -> OpenOptions {
        let mut options = OpenOptions::new();
        options.write(true).custom_flags(libc::O_NOFOLLOW);
        options
    }

    /// One attempt to open the lock file, creating it if needed. Says
    /// whether this job created it; `None` when it vanished in between
    /// (its holder finished).
    fn open(path: &Path) -> io::Result<Option<(File, bool)>> {
        match options().create_new(true).open(path) {
            Ok(f) => return Ok(Some((f, true))),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
        match options().open(path) {
            Ok(f) => Ok(Some((f, false))),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Whether `path` still names the open `file` (not a newer file).
    fn still_named(file: &File, path: &Path) -> bool {
        match (file.metadata(), std::fs::symlink_metadata(path)) {
            (Ok(held), Ok(named)) => (held.dev(), held.ino()) == (named.dev(), named.ino()),
            _ => false,
        }
    }

    pub(super) fn acquire(
        output: &Path,
        path: &Path,
    ) -> Result<(OutputLock, Option<Finding>), EngineError> {
        // A link or a pipe in the lock file's place is not ours to open.
        if let Ok(meta) = std::fs::symlink_metadata(path)
            && !meta.is_file()
        {
            return Err(EngineError::InvalidJob(format!(
                "{} is not a regular file; Kinolift keeps its lock file there. Remove it and try again.",
                path.display()
            )));
        }
        for _ in 0..LOCK_ATTEMPTS {
            let Some((file, created)) = open(path).map_err(|e| not_writable(output, e))? else {
                continue;
            };
            match file.try_lock() {
                Ok(()) => {}
                Err(TryLockError::WouldBlock) => {
                    return Err(EngineError::OutputBusy(output.to_path_buf()));
                }
                Err(TryLockError::Error(e)) => {
                    let finding = unlocked_finding(output, &e);
                    return Ok((
                        OutputLock::unlocked(path.to_path_buf(), created),
                        Some(finding),
                    ));
                }
            }
            if still_named(&file, path) {
                let lock = OutputLock {
                    path: path.to_path_buf(),
                    file: Some(file),
                    created,
                };
                return Ok((lock, None));
            }
            // The holder deleted the file between our open and our lock:
            // the lock we got is on a file nobody else will look at.
        }
        // The file kept changing hands: other jobs are busy with it.
        Err(EngineError::OutputBusy(output.to_path_buf()))
    }

    pub(super) fn release(lock: &mut OutputLock) {
        // Delete while still holding the lock, then unlock by closing. A job
        // that opened the old file meanwhile sees the name gone and retries.
        if lock.file.is_some() || lock.created {
            let _ = std::fs::remove_file(&lock.path);
        }
        lock.file = None;
    }
}

#[cfg(windows)]
mod imp {
    use super::{EngineError, LOCK_ATTEMPTS, OutputLock, not_writable};
    use kinolift_proto::Finding;
    use std::fs::OpenOptions;
    use std::io;
    use std::os::windows::fs::OpenOptionsExt;
    use std::path::Path;
    use std::time::Duration;

    /// `FILE_FLAG_DELETE_ON_CLOSE` (winbase.h).
    const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
    /// `GENERIC_READ | GENERIC_WRITE | DELETE` (winnt.h): delete-on-close
    /// needs the right to delete.
    const ACCESS: u32 = 0x8000_0000 | 0x4000_0000 | 0x0001_0000;
    /// `FILE_ATTRIBUTE_HIDDEN` (winnt.h).
    const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
    /// `ERROR_SHARING_VIOLATION` (winerror.h).
    const ERROR_SHARING_VIOLATION: i32 = 32;

    pub(super) fn acquire(
        output: &Path,
        path: &Path,
    ) -> Result<(OutputLock, Option<Finding>), EngineError> {
        let mut last = None;
        for _ in 0..LOCK_ATTEMPTS {
            let opened = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .access_mode(ACCESS)
                .share_mode(0)
                .custom_flags(FILE_FLAG_DELETE_ON_CLOSE)
                .attributes(FILE_ATTRIBUTE_HIDDEN)
                .open(path);
            match opened {
                Ok(file) => {
                    let lock = OutputLock {
                        path: path.to_path_buf(),
                        file: Some(file),
                        created: true,
                    };
                    return Ok((lock, None));
                }
                Err(e) if e.raw_os_error() == Some(ERROR_SHARING_VIOLATION) => {
                    return Err(EngineError::OutputBusy(output.to_path_buf()));
                }
                // A lock file whose holder just closed it is "delete
                // pending" for a moment, and opening it is denied: retry
                // before calling the folder unwritable.
                Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
                    last = Some(e);
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(e) => return Err(not_writable(output, e)),
            }
        }
        Err(not_writable(
            output,
            last.unwrap_or_else(|| io::Error::from(io::ErrorKind::PermissionDenied)),
        ))
    }

    pub(super) fn release(lock: &mut OutputLock) {
        // Closing the handle deletes the file (delete-on-close). Should a
        // network file system ignore that flag, delete it by name: a file
        // another job holds open (without sharing) cannot be deleted, so
        // this never removes a newer job's lock.
        lock.file = None;
        let _ = std::fs::remove_file(&lock.path);
    }
}

#[cfg(not(any(unix, windows)))]
mod imp {
    use super::{EngineError, OutputLock};
    use kinolift_proto::Finding;
    use std::path::Path;

    pub(super) fn acquire(
        _output: &Path,
        path: &Path,
    ) -> Result<(OutputLock, Option<Finding>), EngineError> {
        Ok((OutputLock::unlocked(path.to_path_buf(), false), None))
    }

    pub(super) fn release(_: &mut OutputLock) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn output_paths_are_checked_first() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.mp4");
        std::fs::write(&input, b"x").unwrap();
        let same = check_paths(&input, &dir.path().join("./in.mp4"), false);
        assert!(matches!(
            same,
            Err(EngineError::InvalidJob(_) | EngineError::OutputIsInput)
        ));
        std::fs::write(dir.path().join("in.mkv"), b"x").unwrap();
        assert!(matches!(
            check_paths(&dir.path().join("in.mkv"), &dir.path().join("in.mkv"), true),
            Err(EngineError::OutputIsInput)
        ));
        assert!(matches!(
            check_paths(&input, &dir.path().join("in.mkv"), false),
            Err(EngineError::OutputExists(_))
        ));
        let bad_ext = check_paths(&input, &dir.path().join("out.avi"), false);
        assert_eq!(bad_ext.unwrap_err().code(), "invalid_job");
        let ok = check_paths(&input, &dir.path().join("out.mkv"), false).unwrap();
        assert_eq!(ok.container, Container::Matroska);
        assert_eq!(ok.output.file_name().unwrap(), "out.mkv");
    }

    #[test]
    fn bad_inputs_and_output_folders_have_their_own_codes() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.mp4");
        std::fs::write(&input, b"x").unwrap();
        let empty = dir.path().join("empty.mp4");
        std::fs::write(&empty, b"").unwrap();
        let code = |r: Result<Paths, EngineError>| r.unwrap_err().code().to_string();
        assert_eq!(
            code(check_paths(&empty, &dir.path().join("o.mkv"), false)),
            "input_unreadable"
        );
        assert_eq!(
            code(check_paths(dir.path(), &dir.path().join("o.mkv"), false)),
            "invalid_job"
        );
        assert_eq!(
            code(check_paths(&input, &dir.path().join("nope/o.mkv"), false)),
            "output_folder_missing"
        );
        std::fs::create_dir(dir.path().join("taken.mkv")).unwrap();
        assert_eq!(
            code(check_paths(&input, &dir.path().join("taken.mkv"), true)),
            "invalid_job",
            "a folder in the way is refused even with overwrite"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_hard_link_to_the_input_is_the_input() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("clip.mkv");
        std::fs::write(&input, b"x").unwrap();
        let alias = dir.path().join("alias.mkv");
        std::fs::hard_link(&input, &alias).unwrap();
        assert!(matches!(
            check_paths(&input, &alias, true),
            Err(EngineError::OutputIsInput)
        ));
    }

    #[test]
    fn one_job_at_a_time_per_output() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("out.mkv");
        let registration = Registration::new();
        let (first, finding) = OutputLock::acquire(&output, &registration).unwrap();
        assert!(finding.is_none(), "{finding:?}");
        let second = OutputLock::acquire(&output, &registration);
        assert!(
            matches!(second, Err(EngineError::OutputBusy(_))),
            "{second:?}"
        );
        drop(first);
        assert!(files(dir.path()).is_empty(), "{:?}", files(dir.path()));
        let (again, _) = OutputLock::acquire(&output, &registration).unwrap();
        drop(again);
        assert!(files(dir.path()).is_empty());
    }

    /// A lock held for a moment longer than its job (as by a child process
    /// another thread is starting, which holds a copy of every open file
    /// until it runs its program) does not turn the next job away.
    #[test]
    fn a_lock_held_for_a_moment_is_waited_for() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("out.mkv");
        let registration = Registration::new();
        let (first, _) = OutputLock::acquire(&output, &registration).unwrap();
        let release = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            drop(first);
        });
        let started = std::time::Instant::now();
        let second = OutputLock::acquire(&output, &registration);
        release.join().unwrap();
        assert!(second.is_ok(), "{second:?}");
        assert!(started.elapsed() >= std::time::Duration::from_millis(250));
    }

    #[cfg(unix)]
    #[test]
    fn a_stale_lock_file_is_taken_over() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("out.mkv");
        // A job killed with SIGKILL leaves the file but no lock.
        std::fs::write(lock_path(&output), b"").unwrap();
        let (lock, _) = OutputLock::acquire(&output, &Registration::new()).unwrap();
        drop(lock);
        assert!(files(dir.path()).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn a_read_only_folder_is_found_before_any_work() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let ro = dir.path().join("ro");
        std::fs::create_dir(&ro).unwrap();
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555)).unwrap();
        let result = OutputLock::acquire(&ro.join("out.mkv"), &Registration::new());
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755)).unwrap();
        // Root may write anywhere; the check only means something otherwise.
        if let Err(e) = result {
            assert_eq!(e.code(), "output_not_writable", "{e}");
        }
    }

    /// The emergency exit and the stale-file sweep must find the very file
    /// the encoder writes: kinolift-media's `<name>.kinolift-partial`.
    #[test]
    fn the_partial_file_is_named_as_the_encoder_names_it() {
        let name = |p: PathBuf| p.file_name().unwrap().to_string_lossy().into_owned();
        let output = Path::new("films").join("out.mp4");
        assert_eq!(name(partial_path(&output)), "out.mp4.kinolift-partial");
        assert_eq!(
            partial_path(&output),
            kinolift_media::encode::partial_path(&output)
        );
        assert_eq!(name(lock_path(&output)), ".out.mp4.kinolift-lock");
        assert_eq!(partial_path(&output).parent(), output.parent());
    }

    /// A name that is not valid Unicode: the engine finds the encoder's
    /// file, and two such outputs get two partial files and two locks.
    #[cfg(unix)]
    #[test]
    fn a_name_that_is_not_unicode_maps_one_to_one() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        let a = Path::new("films").join(OsStr::from_bytes(b"film\xff.mkv"));
        let b = Path::new("films").join(OsStr::from_bytes(b"film\xfe.mkv"));
        assert_eq!(partial_path(&a), kinolift_media::encode::partial_path(&a));
        assert_ne!(partial_path(&a), partial_path(&b));
        assert_ne!(lock_path(&a), lock_path(&b));
        assert_eq!(
            lock_path(&a).file_name().unwrap().as_bytes(),
            b".film\xff.mkv.kinolift-lock"
        );
    }

    /// A file an earlier job left under the partial name may be the only
    /// copy of a finished video it reported there: it is set aside under a
    /// name no job writes, not removed.
    #[test]
    fn stale_partials_are_set_aside_and_reported() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("film.mkv");
        let (lock, _) = OutputLock::acquire(&output, &Registration::new()).unwrap();
        assert!(lock.is_held());
        assert!(lock.sweep_stale_partial(&output).unwrap().is_none());
        // The name the encoder gives its file, spelled out.
        std::fs::write(
            dir.path().join("film.mkv.kinolift-partial"),
            b"a whole film",
        )
        .unwrap();
        let finding = lock.sweep_stale_partial(&output).unwrap().unwrap();
        assert_eq!(finding.code, "stale_partial_kept");
        assert_eq!(finding.severity, Severity::Notice);
        assert!(
            finding.message.contains("film.mkv.kinolift-partial")
                && finding.message.contains("film.kinolift-unfinished.mkv"),
            "{}",
            finding.message
        );
        drop(lock);
        assert_eq!(files(dir.path()), ["film.kinolift-unfinished.mkv"]);
        let kept = std::fs::read(dir.path().join("film.kinolift-unfinished.mkv")).unwrap();
        assert_eq!(kept, b"a whole film");
    }

    /// A partial name that is only a second name of a file kept elsewhere
    /// (its old name could not be removed after the move) goes.
    #[cfg(unix)]
    #[test]
    fn a_second_name_of_a_kept_file_is_removed() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("film.mkv");
        let kept = dir.path().join("film.kinolift-unfinished.mkv");
        std::fs::write(&kept, b"a whole film").unwrap();
        std::fs::hard_link(&kept, partial_path(&output)).unwrap();
        let (lock, _) = OutputLock::acquire(&output, &Registration::new()).unwrap();
        let finding = lock.sweep_stale_partial(&output).unwrap().unwrap();
        assert_eq!(finding.code, "stale_partial_removed");
        assert_eq!(finding.severity, Severity::Info);
        drop(lock);
        assert_eq!(files(dir.path()), ["film.kinolift-unfinished.mkv"]);
        assert_eq!(std::fs::read(&kept).unwrap(), b"a whole film");
    }

    /// A kept file that cannot be moved aside stops the job before the
    /// encoder could overwrite it.
    #[cfg(unix)]
    #[test]
    fn a_kept_file_that_cannot_be_moved_stops_the_job() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("film.mkv");
        let partial = partial_path(&output);
        std::fs::write(&partial, b"a whole film").unwrap();
        let (lock, _) = OutputLock::acquire(&output, &Registration::new()).unwrap();
        let mode = |m| std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(m));
        mode(0o555).unwrap();
        let result = lock.sweep_stale_partial(&output);
        mode(0o755).unwrap();
        let err = result.unwrap_err();
        assert_eq!(err.code(), "output_not_writable", "{err}");
        assert_eq!(std::fs::read(&partial).unwrap(), b"a whole film");
    }

    /// Without a lock, an unfinished file next to the output may be another
    /// running job's: it is left alone.
    #[test]
    fn without_a_lock_another_jobs_partial_is_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("out.mkv");
        let partial = partial_path(&output);
        std::fs::write(&partial, b"frames of a job that is running").unwrap();
        let lock = OutputLock::unlocked(lock_path(&output), false);
        assert!(!lock.is_held());
        assert!(lock.sweep_stale_partial(&output).unwrap().is_none());
        assert!(partial.exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_file_system_without_locks_is_a_warning() {
        let error = io::Error::from(io::ErrorKind::Unsupported);
        let finding = unlocked_finding(Path::new("/share/out.mkv"), &error);
        assert_eq!(finding.code, "output_unlocked");
        assert_eq!(finding.severity, Severity::Warning);
    }
}
