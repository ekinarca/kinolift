//! What running jobs must not leave behind when the process has to stop at
//! once, and what they must not lose.
//!
//! Normally a job cleans up after itself as it unwinds: the encoder removes
//! its partial file, the working directory removes itself, the output lock
//! is released. A process that must quit immediately (a second Ctrl-C, a
//! closed console window, a GUI's "quit now") cannot wait for that, and
//! destructors do not run when it exits. Every job therefore registers the
//! files it creates here, and [`emergency_cleanup`] stops every FFmpeg the
//! process started and removes those files for all running jobs in a
//! fraction of a second.
//!
//! A job also registers its output once the output is written in full:
//! from then on it is the user's result, which a quit keeps and reports
//! (unchecked) rather than calling the job undone.

use kinolift_proto::JobReport;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// How often a removal that failed is tried again.
const RETRY_EVERY: Duration = Duration::from_millis(50);

/// What a registered path is, in the order they are removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    /// A partial output file, or a file of a finished job's folder.
    Partial,
    /// A finished job's folder, removed once empty (never with what it
    /// holds: the files Kinolift made there are registered one by one).
    JobFolder,
    /// The job's working directory (only ever one Kinolift created).
    WorkDir,
    /// The output's lock file, removed last so no other job can claim the
    /// output while the files above still exist.
    Lock,
}

#[derive(Debug)]
enum Item {
    /// A file or folder to remove.
    Remove(Kind, PathBuf),
    /// An output written in full: its report with the check not done, and
    /// when the job started.
    Kept(Box<JobReport>, Instant),
}

#[derive(Debug)]
struct Entry {
    job: u64,
    item: Item,
}

fn registry() -> MutexGuard<'static, Vec<Entry>> {
    static ENTRIES: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
    // A panic while holding the lock cannot leave the list half-changed
    // (pushes and retains only), so a poisoned lock is still usable.
    ENTRIES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One job's registered paths and kept output; they are forgotten when it
/// drops (the job has then cleaned up and reported by itself).
#[derive(Debug)]
pub(crate) struct Registration {
    job: u64,
}

impl Registration {
    pub(crate) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            job: NEXT.fetch_add(1, Ordering::Relaxed),
        }
    }

    fn add(&self, item: Item) {
        registry().push(Entry {
            job: self.job,
            item,
        });
    }

    fn remove(&self, kind: Kind, path: &Path) {
        self.add(Item::Remove(kind, path.to_path_buf()));
    }

    /// A partial output file the job's encoder writes.
    pub(crate) fn partial(&self, path: &Path) {
        self.remove(Kind::Partial, path);
    }

    /// The folder of a job whose output is in place, with the files
    /// Kinolift made in it: no longer needed, so an emergency exit removes
    /// them, and then the folder if that leaves it empty.
    pub(crate) fn finished_job(&self, folder: &Path, files: &[PathBuf]) {
        for file in files {
            self.remove(Kind::Partial, file);
        }
        self.remove(Kind::JobFolder, folder);
    }

    /// The folder of a job whose output failed its check: it keeps its
    /// segments after all, so an emergency exit leaves it and what it holds.
    pub(crate) fn keep_job_folder(&self, folder: &Path) {
        registry().retain(|e| {
            e.job != self.job
                || !matches!(&e.item, Item::Remove(Kind::Partial | Kind::JobFolder, path)
                    if path == folder || path.parent() == Some(folder))
        });
    }

    /// The job's working directory.
    pub(crate) fn work_dir(&self, path: &Path) {
        self.remove(Kind::WorkDir, path);
    }

    /// The output's lock file.
    pub(crate) fn lock(&self, path: &Path) {
        self.remove(Kind::Lock, path);
    }

    /// The job's output, now written in full: an emergency exit keeps it,
    /// and reports it as `report` says (its check not done), with the job's
    /// time counted from `started`.
    ///
    /// The partial file is no longer the job's to remove: it has moved to
    /// the output, or it is the finished video itself, kept under that name
    /// when it could not be given another.
    pub(crate) fn kept(&self, report: &JobReport, started: Instant) {
        registry()
            .retain(|e| e.job != self.job || !matches!(e.item, Item::Remove(Kind::Partial, _)));
        self.add(Item::Kept(Box::new(report.clone()), started));
    }

    /// Forget the files the job registered: it removed them, or they may
    /// now belong to the next job for the same output. A kept output stays
    /// registered until the registration drops.
    pub(crate) fn forget_files(&self) {
        registry().retain(|e| e.job != self.job || matches!(e.item, Item::Kept(..)));
    }

    /// The files the job registered, for tests.
    #[cfg(test)]
    pub(crate) fn files(&self) -> Vec<PathBuf> {
        registry()
            .iter()
            .filter(|e| e.job == self.job)
            .filter_map(|e| match &e.item {
                Item::Remove(_, path) => Some(path.clone()),
                Item::Kept(..) => None,
            })
            .collect()
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        registry().retain(|e| e.job != self.job);
    }
}

/// What [`emergency_cleanup`] did.
#[derive(Debug, Default)]
pub struct EmergencyCleanup {
    /// How many FFmpeg processes were still running and were killed.
    pub killed: usize,
    /// How many files and folders were removed.
    pub removed: usize,
    /// Partial files and working directories that could not be removed in
    /// the time allowed (still open in another program, or in a folder
    /// that cannot be written).
    pub left: Vec<PathBuf>,
    /// Outputs that were written in full and are kept, as each job would
    /// have reported them, with their check marked as interrupted.
    pub kept: Vec<JobReport>,
}

/// Stop every FFmpeg this process started, remove the partial files,
/// working directories and output locks of every job running in it, and
/// list the finished outputs they keep, for a process that is about to exit
/// without unwinding.
///
/// Their FFmpeg processes are killed first
/// ([`kinolift_media::control::emergency_stop`]), and the unfinished files
/// they were writing removed: left running, an encoder would finalise a
/// truncated file when its input closes, and on Windows it would hold the
/// partial file open so that it cannot be removed. That stop is final:
/// the process starts no FFmpeg or ffprobe afterwards, and the jobs still
/// running fail. Call this only right before the process exits.
///
/// A partial file or working directory that cannot be removed is tried
/// again every 50 ms for up to `patience` (on Windows a killed FFmpeg can
/// take a moment to close its files, and an open file cannot be deleted),
/// then left in place and listed in [`EmergencyCleanup::left`]; the next
/// job for the same output removes a partial file left this way. The lock
/// files go last and are tried once: Windows deletes a job's lock file by
/// itself when the process ends, and on Unix an open file is no reason to
/// wait.
pub fn emergency_cleanup(patience: Duration) -> EmergencyCleanup {
    let stopped = kinolift_media::control::emergency_stop();
    let mut cleanup = clean_up(|_| true, patience);
    cleanup.killed = stopped.killed;
    // The files FFmpeg was writing are registered here too; those it
    // removed are gone when `clean_up` comes to them, and not counted
    // twice.
    cleanup.removed += stopped.removed.len();
    cleanup
}

/// [`emergency_cleanup`] for the jobs `select` picks.
fn clean_up(select: impl Fn(u64) -> bool, patience: Duration) -> EmergencyCleanup {
    let mut files = Vec::new();
    let mut locks = Vec::new();
    let mut kept = Vec::new();
    for e in registry().iter().filter(|e| select(e.job)) {
        match &e.item {
            Item::Remove(Kind::Lock, path) => locks.push(path.clone()),
            Item::Remove(kind, path) => files.push((*kind, path.clone())),
            Item::Kept(report, started) => {
                let mut report = (**report).clone();
                report.elapsed_s = started.elapsed().as_secs_f64();
                kept.push(report);
            }
        }
    }
    // Partial files before the folders that hold them, and before working
    // directories; a stable sort keeps the order of registration within
    // each kind.
    files.sort_by_key(|(kind, _)| *kind);
    let deadline = Instant::now() + patience;
    let mut removed = 0;
    loop {
        let mut failed = Vec::new();
        for (kind, path) in files {
            match remove(kind, &path) {
                Ok(true) => removed += 1,
                Ok(false) => {}
                Err(_) => failed.push((kind, path)),
            }
        }
        files = failed;
        let now = Instant::now();
        if files.is_empty() || now >= deadline {
            break;
        }
        std::thread::sleep(RETRY_EVERY.min(deadline - now));
    }
    for lock in locks {
        removed += usize::from(matches!(remove(Kind::Lock, &lock), Ok(true)));
    }
    EmergencyCleanup {
        killed: 0,
        removed,
        left: files.into_iter().map(|(_, path)| path).collect(),
        kept,
    }
}

/// Remove `path`; `Ok(false)` when it is not there.
fn remove(kind: Kind, path: &Path) -> io::Result<bool> {
    let result = match kind {
        Kind::Partial | Kind::Lock => std::fs::remove_file(path),
        Kind::JobFolder => std::fs::remove_dir(path),
        Kind::WorkDir => std::fs::remove_dir_all(path),
    };
    match result {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kinolift_proto::VerifySummary;

    fn report(output: &Path) -> JobReport {
        JobReport {
            output: output.to_path_buf(),
            size_bytes: 1,
            frames: 1,
            elapsed_s: 0.0,
            render_s: 0.0,
            flush_s: 0.0,
            steady_fps: None,
            source_duration_s: None,
            output_duration_s: None,
            encoder: "ffv1".into(),
            verify: VerifySummary {
                ok: false,
                frames: 0,
                expected_frames: 1,
                max_pts_error_ms: f64::NAN,
                tolerance_ms: f64::NAN,
                problems: vec!["not checked".into()],
                incomplete: Vec::new(),
                decoded_frames: None,
            },
        }
    }

    #[test]
    fn registered_files_go_and_finished_jobs_are_forgotten() {
        let dir = tempfile::tempdir().unwrap();
        let partial = dir.path().join("out.mkv.kinolift-partial");
        let work = dir.path().join("work");
        let kept = dir.path().join("finished.mkv");
        std::fs::write(&partial, b"x").unwrap();
        std::fs::create_dir(&work).unwrap();
        std::fs::write(work.join("timeline.nut"), b"x").unwrap();
        std::fs::write(&kept, b"x").unwrap();

        let finished = Registration::new();
        finished.partial(&kept);
        drop(finished);

        let running = Registration::new();
        running.partial(&partial);
        running.work_dir(&work);
        running.partial(&dir.path().join("never-written"));
        // Only this test's job: other tests run jobs in parallel.
        let done = clean_up(|job| job == running.job, Duration::ZERO);
        assert_eq!(done.removed, 2);
        assert!(done.left.is_empty() && done.kept.is_empty(), "{done:?}");
        assert!(!partial.exists() && !work.exists());
        assert!(kept.exists(), "a finished job's files are not touched");
    }

    /// A finished video the encoder could not rename stays under the
    /// partial file's name: an emergency exit must not remove it.
    #[test]
    fn a_video_kept_under_the_partial_name_survives_an_emergency_exit() {
        let dir = tempfile::tempdir().unwrap();
        let partial = dir.path().join("out.mkv.kinolift-partial");
        let work = dir.path().join("work");
        std::fs::write(&partial, b"a whole film").unwrap();
        std::fs::create_dir(&work).unwrap();
        let job = Registration::new();
        job.partial(&partial);
        job.work_dir(&work);
        job.kept(&report(&partial), Instant::now());
        assert_eq!(job.files(), std::slice::from_ref(&work));
        let done = clean_up(|j| j == job.job, Duration::ZERO);
        assert_eq!(done.removed, 1, "{done:?}");
        assert!(partial.exists(), "the kept video is never removed");
        assert!(!work.exists());
        assert_eq!(done.kept[0].output, partial);
    }

    /// A finished job's folder goes with the files Kinolift made in it, and
    /// only when that leaves it empty: anything else in it stays.
    #[test]
    fn a_finished_jobs_folder_goes_only_when_empty() {
        let dir = tempfile::tempdir().unwrap();
        for foreign in [false, true] {
            let folder = dir.path().join(format!(".out-{foreign}.mkv.kinolift"));
            std::fs::create_dir(&folder).unwrap();
            let files = [folder.join("job.json"), folder.join("seg-00000.nut")];
            for file in &files {
                std::fs::write(file, b"x").unwrap();
            }
            if foreign {
                std::fs::write(folder.join("notes.txt"), b"mine").unwrap();
            }
            let job = Registration::new();
            job.finished_job(&folder, &files);
            let done = clean_up(|j| j == job.job, Duration::ZERO);
            assert!(files.iter().all(|f| !f.exists()), "{foreign}");
            if foreign {
                assert!(folder.join("notes.txt").exists());
                assert_eq!(done.left, std::slice::from_ref(&folder));
            } else {
                assert!(!folder.exists());
                assert_eq!(done.removed, 3);
            }
        }
    }

    #[test]
    fn a_finished_output_is_kept_and_reported_until_the_job_has_reported() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("out.mkv");
        let lock = dir.path().join(".out.mkv.kinolift-lock");
        std::fs::write(&output, b"a whole film").unwrap();
        std::fs::write(&lock, b"").unwrap();
        let job = Registration::new();
        job.lock(&lock);
        job.kept(&report(&output), Instant::now());

        // Once the job lets go of its output, its files are someone else's.
        job.forget_files();
        assert!(job.files().is_empty());
        let done = clean_up(|j| j == job.job, Duration::ZERO);
        assert_eq!(done.removed, 0, "{done:?}");
        assert!(lock.exists());
        assert_eq!(done.kept.len(), 1);
        assert_eq!(done.kept[0].output, output);
        assert!(output.exists(), "a finished output is never removed");

        let id = job.job;
        drop(job);
        assert!(clean_up(|j| j == id, Duration::ZERO).kept.is_empty());
    }

    /// On Windows a file FFmpeg still has open cannot be deleted until
    /// FFmpeg lets go of it; here a folder that becomes writable stands in.
    #[cfg(unix)]
    #[test]
    fn removals_that_fail_are_tried_again_while_there_is_time() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let held = dir.path().join("held");
        std::fs::create_dir(&held).unwrap();
        let partial = held.join("out.mkv.kinolift-partial");
        std::fs::write(&partial, b"x").unwrap();
        let mode = |m| std::fs::set_permissions(&held, std::fs::Permissions::from_mode(m));
        mode(0o555).unwrap();
        if std::fs::write(held.join("probe"), b"").is_ok() {
            mode(0o755).unwrap();
            eprintln!("SKIP: permissions do not apply to this user");
            return;
        }
        let job = Registration::new();
        job.partial(&partial);

        let at_once = clean_up(|j| j == job.job, Duration::ZERO);
        assert_eq!(at_once.left, std::slice::from_ref(&partial));

        let released = std::thread::spawn({
            let held = held.clone();
            move || {
                std::thread::sleep(Duration::from_millis(150));
                std::fs::set_permissions(&held, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
        });
        let started = Instant::now();
        let patient = clean_up(|j| j == job.job, Duration::from_secs(5));
        released.join().unwrap();
        assert_eq!(patient.removed, 1, "{patient:?}");
        assert!(patient.left.is_empty());
        assert!(!partial.exists());
        let waited = started.elapsed();
        assert!(
            waited < Duration::from_secs(2),
            "it stops trying once done: {waited:?}"
        );
    }
}
