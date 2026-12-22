//! Locating FFmpeg and learning what the build can do.
//!
//! Kinolift does not include FFmpeg: users install FFmpeg 7.1 or newer, and
//! Kinolift drives its `ffmpeg` and `ffprobe` executables. They are looked
//! for in `KINOLIFT_FFMPEG_DIR` when it is set (and only there), else next
//! to the Kinolift executable (where a packager may place a build), else on
//! the `PATH`; both tools are taken from the same folder whenever one holds
//! both. Whatever is found is checked before any job runs: that `ffmpeg`
//! and `ffprobe` are one build, that it is new enough by its capabilities
//! (development snapshots carry no usable version number), that every
//! filter and option Kinolift relies on is present, and its licence (GPL
//! builds are flagged so a release never bundles one by mistake).

use crate::control::{CancelToken, Progress};
use crate::error::{MediaError, Result};
use crate::process::{
    Collector, ManagedChild, READER_PATIENCE, collect_bytes, describe, join_within, run_capture,
    run_capture_until,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsStr;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, mpsc};
use std::time::{Duration, Instant};

/// Oldest FFmpeg with every feature the pipeline uses (`-stats_enc_pre`,
/// `-fps_mode`, `-display_rotation`, modern `scale` colour options).
pub const MIN_VERSION: (u32, u32) = (7, 1);
const MIN_VERSION_TEXT: &str = "7.1";

/// Filters a job may use: deinterlacing and inverse telecine, analysis,
/// orientation, colour conversion and tagging.
pub const REQUIRED_FILTERS: &[&str] = &[
    "bwdif",
    "decimate",
    "fieldmatch",
    "format",
    "hflip",
    "idet",
    "metadata",
    "scale",
    "scdet",
    "setparams",
    "setpts",
    "transpose",
    "vflip",
];

/// Filter options Kinolift relies on that arrived with FFmpeg 7.1. A build
/// without them is too old, whatever its version string says.
const REQUIRED_OPTIONS: &[(&str, &str)] =
    &[("scale", "in_chroma_loc"), ("setparams", "chroma_location")];

/// How long a quick query of the build (`-version`, `-filters`, ...) may
/// take; slow network shares and cold disks get a second, longer try.
const QUERY_TIMEOUT: Duration = Duration::from_secs(20);

/// Where to look for FFmpeg, in priority order after `explicit_dir`.
#[derive(Debug, Clone, Default)]
pub struct LocateOptions {
    /// Directory containing `ffmpeg` and `ffprobe`; when set, it is the
    /// only place searched.
    pub explicit_dir: Option<PathBuf>,
    /// Locations next to the Kinolift executable (inside an app bundle,
    /// beside the binary), where a packager may place a build.
    pub bundled_dirs: Vec<PathBuf>,
    /// Whether to fall back to the `PATH`.
    pub allow_path: bool,
    /// Stops the checks of what was found (each runs FFmpeg, which can hang
    /// or be slow to start) with [`MediaError::Cancelled`] when it fires.
    pub cancel: Option<CancelToken>,
}

impl LocateOptions {
    /// The standard search: `KINOLIFT_FFMPEG_DIR` when set (exclusively),
    /// otherwise the directories next to the running executable (and the
    /// macOS bundle's `Resources`), then the `PATH`.
    pub fn standard() -> Self {
        let explicit_dir = std::env::var_os("KINOLIFT_FFMPEG_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let mut bundled_dirs = Vec::new();
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            bundled_dirs.push(dir.join("ffmpeg"));
            bundled_dirs.push(dir.to_path_buf());
            bundled_dirs.push(dir.join("../Resources/ffmpeg"));
            bundled_dirs.push(dir.join("../lib/kinolift/ffmpeg"));
        }
        Self {
            explicit_dir,
            bundled_dirs,
            allow_path: true,
            cancel: None,
        }
    }
}

/// Parsed `ffmpeg -version` facts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuildInfo {
    /// Version string as printed (e.g. `8.1`, `n9.1-3-gabc`, `N-12345-g...`).
    pub version: String,
    /// Major and minor version when the build is a release; `None` for
    /// development snapshots, whose capabilities are checked instead.
    pub release: Option<(u32, u32)>,
    /// Built with `--enable-gpl`: may not be bundled with Apache-2.0 code.
    pub gpl: bool,
    /// Built with `--enable-nonfree`: may not be redistributed at all.
    pub nonfree: bool,
    /// External libraries enabled with `--enable-lib*`.
    pub libraries: BTreeSet<String>,
    /// The full configure line, for diagnostics bundles.
    pub configuration: String,
}

/// What FFmpeg's pixel format descriptor says about a format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelFormatInfo {
    /// Largest bit depth of any component (`nv12` 8, `y210le` 10,
    /// `gbrpf32le` 32).
    pub bit_depth: u8,
    /// Carries an alpha channel (palette formats report the palette's).
    pub alpha: bool,
    /// Stores indices into a palette.
    pub palette: bool,
    /// Stores RGB (or Bayer) samples rather than YUV.
    pub rgb: bool,
    /// How coarsely colour is stored against brightness, as powers of two
    /// across and down (`yuv420p` `[1, 1]`, `yuv422p` `[1, 0]`, `yuv444p`
    /// and RGB `[0, 0]`). `None` for formats with no colour (grey).
    #[serde(default)]
    pub chroma_shift: Option<[u8; 2]>,
}

/// A located FFmpeg installation.
#[derive(Debug)]
pub struct FfmpegTools {
    /// Absolute path to `ffmpeg`.
    pub ffmpeg: PathBuf,
    /// Absolute path to `ffprobe`.
    pub ffprobe: PathBuf,
    /// What the build is and contains.
    pub build: BuildInfo,
    filters: OnceLock<BTreeSet<String>>,
    encoders: OnceLock<BTreeSet<String>>,
    pixel_formats: OnceLock<BTreeMap<String, PixelFormatInfo>>,
}

fn exe_name(tool: &str) -> String {
    if cfg!(windows) {
        format!("{tool}.exe")
    } else {
        tool.to_string()
    }
}

/// `tool` in `dir`, as an absolute path. Children are spawned with their
/// own working directory, where a relative program path would no longer
/// resolve (on Unix it is resolved after the change of directory).
fn find_in(dir: &Path, tool: &str) -> Option<PathBuf> {
    let candidate = std::path::absolute(dir.join(exe_name(tool))).ok()?;
    candidate.is_file().then_some(candidate)
}

/// The folders of a `PATH` value that are searched, in order: only
/// absolute ones.
///
/// An empty entry (a doubled or trailing separator, common in Windows
/// `PATH`s that installers edited) or a relative one (`.`, `bin`) would
/// mean the current directory, which is usually the folder that holds the
/// user's videos: a program planted there must never run. Rust's own
/// Windows program search drops empty entries for the same reason; on Unix
/// the shell would search them, but Kinolift never runs code from the
/// working directory on any platform.
fn search_dirs(path: &OsStr) -> Vec<PathBuf> {
    std::env::split_paths(path)
        .filter(|dir| !dir.as_os_str().is_empty() && dir.is_absolute())
        .collect()
}

fn path_dirs() -> Vec<PathBuf> {
    std::env::var_os("PATH")
        .map(|p| search_dirs(&p))
        .unwrap_or_default()
}

fn find_on_path(tool: &str) -> Option<PathBuf> {
    path_dirs().iter().find_map(|dir| find_in(dir, tool))
}

/// Make a program path absolute: a bare name is looked up in the `PATH`'s
/// absolute folders (and is `None` when none holds it: spawning it by name
/// would let the system search the current directory), anything else is
/// taken relative to the current directory now, before children change
/// theirs.
fn resolve_program(path: PathBuf) -> Option<PathBuf> {
    if path.is_absolute() {
        return Some(path);
    }
    let bare = path.components().count() == 1 && path.parent() == Some(Path::new(""));
    if bare {
        return path.to_str().and_then(find_on_path);
    }
    Some(std::path::absolute(&path).unwrap_or(path))
}

/// Where a search without an explicit folder looked, as the end of the
/// sentence `ffmpeg was not found in ...`. The folders are named as folders,
/// so that `DIR/ffmpeg`, a folder a packager may fill, does not read as the
/// program itself.
fn searched_text(dirs: &[PathBuf], allow_path: bool) -> String {
    let listed = dirs
        .iter()
        .map(|d| d.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    match (dirs.len(), allow_path) {
        (0, true) => "the PATH".to_string(),
        (0, false) => "no folder (none was given)".to_string(),
        (1, true) => format!("the folder {listed} or on the PATH"),
        (1, false) => format!("the folder {listed}"),
        (_, true) => format!("the folders {listed} or on the PATH"),
        (_, false) => format!("the folders {listed}"),
    }
}

/// `error` from asking `tool` at `program` for its version, as the error of
/// a tool that does not run: it cannot start, fails, or does not answer.
/// Typically a package-manager FFmpeg whose libraries were replaced under
/// it. Any other error (a cancel) stays as it is.
fn unusable(tool: &'static str, program: &Path, error: MediaError) -> MediaError {
    let detail = match error {
        MediaError::ToolFailed { status, stderr, .. } => {
            let said: Vec<&str> = stderr
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .take(3)
                .collect();
            if said.is_empty() {
                format!("{status}; it printed nothing")
            } else {
                format!("{status}: {}", said.join(" / "))
            }
        }
        MediaError::Timeout { seconds, .. } => {
            format!("it did not answer within {seconds} s")
        }
        MediaError::Spawn { source, .. } => format!("it cannot be started: {source}"),
        other => return other,
    };
    MediaError::ToolUnusable {
        tool,
        path: program.to_path_buf(),
        detail,
    }
}

/// The file `path` as an input on FFmpeg's command line (after `-i`, or
/// last on ffprobe's).
///
/// FFmpeg reads a name as a protocol when everything before its first `:`
/// could be a URL scheme (`2024-01-01T10:30:00.mp4`, `a:b.mp4`,
/// `pipe:0.mp4`), and as an option when it starts with `-`. An absolute
/// path starts with `/` (or a drive or `\\` on Windows, which FFmpeg
/// knows as a path), so it is always the file. When the current directory
/// cannot be read, the name is marked as a file with FFmpeg's `file:`
/// protocol instead.
pub(crate) fn input_arg(path: &Path) -> std::ffi::OsString {
    if path.is_absolute() {
        return path.as_os_str().to_os_string();
    }
    match std::path::absolute(path) {
        Ok(absolute) if absolute.is_absolute() => absolute.into_os_string(),
        _ => {
            let mut marked = std::ffi::OsString::from("file:");
            marked.push(path);
            marked
        }
    }
}

/// Parse the first line and configuration line of `ffmpeg -version`.
pub fn parse_version_output(text: &str) -> Option<BuildInfo> {
    let first = text.lines().next()?;
    let rest = first.strip_prefix("ffmpeg version ")?;
    let version = rest.split_whitespace().next()?.to_string();
    let release = parse_release(&version);
    let configuration = text
        .lines()
        .find_map(|l| l.trim().strip_prefix("configuration:"))
        .unwrap_or("")
        .trim()
        .to_string();
    let flags: Vec<&str> = configuration.split_whitespace().collect();
    let libraries = flags
        .iter()
        .filter_map(|f| f.strip_prefix("--enable-lib"))
        .map(str::to_string)
        .collect();
    Some(BuildInfo {
        gpl: flags.contains(&"--enable-gpl"),
        nonfree: flags.contains(&"--enable-nonfree"),
        version,
        release,
        libraries,
        configuration,
    })
}

/// The version token of `ffprobe -version` (or `ffmpeg -version`).
fn version_token(text: &str, tool: &str) -> Option<String> {
    let first = text.lines().next()?;
    let rest = first.strip_prefix(&format!("{tool} version "))?;
    rest.split_whitespace().next().map(str::to_string)
}

/// The libraries a tool runs with, from `-version` (`libavcodec 62. 28.100
/// / 62. 28.100`): name → the runtime version after the slash.
fn library_versions(text: &str) -> BTreeMap<String, String> {
    text.lines()
        .filter_map(|l| {
            let l = l.trim();
            let (name, rest) = l.split_once(char::is_whitespace)?;
            if !name.starts_with("lib") {
                return None;
            }
            let runtime = rest.rsplit_once('/').map_or(rest, |(_, r)| r);
            Some((name.to_string(), runtime.split_whitespace().collect()))
        })
        .collect()
}

/// `8.1` → (8, 1); `n9.1-3-gabc` → (9, 1); `7.0.2-static` → (7, 0);
/// development snapshots (`N-...`, git hashes, dated builds such as
/// `2025-01-01-git-...`) → `None`.
fn parse_release(version: &str) -> Option<(u32, u32)> {
    if version.starts_with('N') {
        return None;
    }
    let v = version.strip_prefix('n').unwrap_or(version);
    let mut parts = v.split(|c: char| !c.is_ascii_digit());
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next().and_then(|m| m.parse().ok()).unwrap_or(0);
    // Dated snapshot builds start with a year, not a major version.
    if major >= 1000 {
        return None;
    }
    Some((major, minor))
}

fn parse_name_list(text: &str) -> BTreeSet<String> {
    // Lines look like " TSC zscale            V->V       Apply resizing ..."
    // or " V....D libx264              libx264 H.264 ...". Skip the legend,
    // which ends at a line of dashes.
    let body = text.split_once("------").map_or(text, |(_, rest)| rest);
    body.lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            let _flags = words.next()?;
            words.next().map(str::to_string)
        })
        .collect()
}

/// Whether `ffmpeg -h filter=NAME` output documents option `option`.
fn documents_option(help: &str, option: &str) -> bool {
    help.lines()
        .any(|l| l.split_whitespace().next() == Some(option))
}

#[derive(Deserialize)]
struct FfPixelFormats {
    #[serde(default)]
    pixel_formats: Vec<FfPixelFormat>,
}

#[derive(Deserialize)]
struct FfPixelFormat {
    name: String,
    #[serde(default)]
    flags: BTreeMap<String, i64>,
    #[serde(default)]
    components: Vec<FfComponent>,
    nb_components: Option<u32>,
    #[serde(default)]
    log2_chroma_w: u8,
    #[serde(default)]
    log2_chroma_h: u8,
}

#[derive(Deserialize)]
struct FfComponent {
    bit_depth: Option<u32>,
}

/// Parse `ffprobe -show_pixel_formats -of json`.
fn parse_pixel_formats(json: &[u8]) -> Option<BTreeMap<String, PixelFormatInfo>> {
    let parsed: FfPixelFormats = serde_json::from_slice(json).ok()?;
    let flag = |f: &BTreeMap<String, i64>, k: &str| f.get(k).copied().unwrap_or(0) != 0;
    let table: BTreeMap<String, PixelFormatInfo> = parsed
        .pixel_formats
        .into_iter()
        .filter(|p| !flag(&p.flags, "hwaccel"))
        .map(|p| {
            let depth = p
                .components
                .iter()
                .filter_map(|c| c.bit_depth)
                .max()
                .unwrap_or(8);
            let info = PixelFormatInfo {
                bit_depth: u8::try_from(depth).unwrap_or(u8::MAX),
                alpha: flag(&p.flags, "alpha"),
                palette: flag(&p.flags, "palette"),
                rgb: flag(&p.flags, "rgb"),
                // Grey, with or without alpha, has one or two components.
                chroma_shift: (p.nb_components.unwrap_or(3) >= 3)
                    .then_some([p.log2_chroma_w, p.log2_chroma_h]),
            };
            (p.name, info)
        })
        .collect();
    (!table.is_empty()).then_some(table)
}

/// Run `cmd` to completion and return its standard output, like a plain
/// bounded run but also stopped (and reported as cancelled) when `cancel`
/// fires. The child never outlives the call.
pub(crate) fn capture(
    tool: &str,
    mut cmd: Command,
    timeout: Duration,
    cancel: Option<&CancelToken>,
) -> Result<Vec<u8>> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = ManagedChild::spawn(tool, cmd)?;
    let Some(stdout) = child.stdout.take() else {
        child.kill();
        return Err(MediaError::Spawn {
            tool: tool.to_string(),
            source: std::io::Error::other("the output pipe was not created"),
        });
    };
    let output = collect_bytes("ffprobe-stdout", stdout).map_err(|source| MediaError::Spawn {
        tool: tool.to_string(),
        source,
    })?;
    let deadline = Instant::now() + timeout;
    let mut slice = Duration::from_millis(2);
    let status = loop {
        if cancel.is_some_and(CancelToken::is_cancelled) {
            child.kill();
            let _ = output.finish();
            return Err(MediaError::Cancelled);
        }
        match child.wait_until((Instant::now() + slice).min(deadline)) {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= deadline => {
                child.kill();
                let _ = output.finish();
                return Err(MediaError::Timeout {
                    tool: tool.to_string(),
                    seconds: timeout.as_secs(),
                });
            }
            Ok(None) => slice = (slice * 2).min(Duration::from_millis(50)),
            Err(source) => {
                child.kill();
                let _ = output.finish();
                return Err(MediaError::Spawn {
                    tool: tool.to_string(),
                    source,
                });
            }
        }
    };
    let stdout = output.finish();
    let tail = child.stderr_tail();
    if child.taken() {
        // An emergency stop killed it.
        return Err(MediaError::Cancelled);
    }
    if status.success() {
        Ok(stdout)
    } else {
        Err(MediaError::tool_failed(
            tool,
            describe(status),
            tail.join("\n"),
        ))
    }
}

/// Lines of FFmpeg's error output a [`RunLog`] keeps for reports.
const ERROR_LINES_KEPT: usize = 40;

/// What an ffmpeg run reported. Commands from
/// [`FfmpegTools::ffmpeg_command`] log at the `error` level, so every line
/// on the error output is an error (a damaged input makes FFmpeg log and
/// carry on, not fail).
#[derive(Debug, Default)]
pub(crate) struct RunLog {
    /// Lines written on the error output.
    pub(crate) errors: u64,
    /// The first few lines.
    pub(crate) first: Vec<String>,
    /// The last lines, for failure reports.
    pub(crate) tail: VecDeque<String>,
    /// FFmpeg's output position (seconds) when the first line came.
    pub(crate) first_at_s: Option<f64>,
    /// FFmpeg's output position when the last line came.
    pub(crate) last_at_s: Option<f64>,
    /// The last progress report.
    pub(crate) progress: Progress,
}

/// Count and keep FFmpeg's error lines on a thread, noting the output
/// position (shared as `f64` bits) when each arrives.
fn read_errors(
    stderr: std::process::ChildStderr,
    position: Arc<AtomicU64>,
) -> std::io::Result<Collector<RunLog>> {
    Collector::spawn("ffmpeg-errors", move |log: &Mutex<RunLog>| {
        for line in BufReader::new(stderr).split(b'\n') {
            let Ok(line) = line else { break };
            let text = String::from_utf8_lossy(&line).trim().to_string();
            if text.is_empty() {
                continue;
            }
            tracing::trace!(target: "kinolift_media::ffmpeg", "{text}");
            let at = f64::from_bits(position.load(Ordering::Relaxed));
            let at = at.is_finite().then_some(at);
            let mut log = log.lock().unwrap_or_else(PoisonError::into_inner);
            log.errors += 1;
            log.first_at_s = log.first_at_s.or(at);
            log.last_at_s = at.or(log.last_at_s);
            if log.first.len() < 3 {
                log.first.push(text.clone());
            }
            if log.tail.len() == ERROR_LINES_KEPT {
                log.tail.pop_front();
            }
            log.tail.push_back(text);
        }
    })
}

/// Run an ffmpeg command that writes `-progress pipe:1`: report progress,
/// stop it when `cancel` fires or when its reports show no progress for
/// `stall`, and keep account of every error line. The child never outlives
/// the call.
///
/// # Errors
///
/// `ffmpeg_failed` when FFmpeg exits with an error (see
/// [`run_logged_status`] to keep the log then), and the errors of
/// [`run_logged_status`].
pub(crate) fn run_logged(
    cmd: Command,
    cancel: Option<&CancelToken>,
    stall: Option<Duration>,
    on_progress: &mut dyn FnMut(&Progress),
) -> Result<RunLog> {
    let (log, failure) = run_logged_status(cmd, cancel, stall, on_progress)?;
    match failure {
        None => Ok(log),
        Some(status) => Err(MediaError::tool_failed(
            "ffmpeg",
            status,
            log.tail.iter().cloned().collect::<Vec<_>>().join("\n"),
        )),
    }
}

/// How following FFmpeg's progress reports ended.
#[derive(Debug, PartialEq)]
enum Watched {
    /// FFmpeg closed its progress output (it is exiting); its last report.
    Closed(Progress),
    /// The job was cancelled.
    Cancelled,
    /// The reports showed no progress for the stall limit.
    Stalled,
}

/// Follow FFmpeg's `-progress` lines until it closes them, `cancel` fires,
/// or for `stall` no report reaches a frame count or output time that an
/// earlier one had not. FFmpeg goes on printing reports at every
/// `-stats_period` while its input is stuck, so their mere arrival says
/// nothing.
fn watch_progress(
    lines: &mpsc::Receiver<String>,
    cancel: Option<&CancelToken>,
    stall: Option<Duration>,
    position: &AtomicU64,
    on_progress: &mut dyn FnMut(&Progress),
) -> Watched {
    let mut progress = Progress::default();
    let (mut frames, mut out_time) = (0u64, 0.0f64);
    let mut moved = Instant::now();
    loop {
        if cancel.is_some_and(CancelToken::is_cancelled) {
            return Watched::Cancelled;
        }
        if stall.is_some_and(|limit| moved.elapsed() > limit) {
            return Watched::Stalled;
        }
        match lines.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => {
                if progress.absorb(&line) {
                    if progress.frames > frames || progress.out_time_s > out_time {
                        frames = frames.max(progress.frames);
                        out_time = out_time.max(progress.out_time_s);
                        moved = Instant::now();
                    }
                    position.store(progress.out_time_s.to_bits(), Ordering::Relaxed);
                    on_progress(&progress);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return Watched::Closed(progress),
        }
    }
}

/// [`run_logged`], handing back the log however FFmpeg exits, with its exit
/// status described when it failed.
///
/// # Errors
///
/// `ffmpeg_spawn_failed` when FFmpeg cannot be started or waited for,
/// `cancelled`, and `ffmpeg_timeout` when it stalls.
pub(crate) fn run_logged_status(
    mut cmd: Command,
    cancel: Option<&CancelToken>,
    stall: Option<Duration>,
    on_progress: &mut dyn FnMut(&Progress),
) -> Result<(RunLog, Option<String>)> {
    let spawn_error = |source| MediaError::Spawn {
        tool: "ffmpeg".into(),
        source,
    };
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // Killed if this function returns early.
    let (mut child, stderr) = ManagedChild::spawn_reading_stderr("ffmpeg", cmd)?;
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), stderr) else {
        child.kill();
        return Err(spawn_error(std::io::Error::other(
            "the pipes were not created",
        )));
    };
    let position = Arc::new(AtomicU64::new(f64::NAN.to_bits()));
    let errors = read_errors(stderr, Arc::clone(&position)).map_err(spawn_error)?;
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
        .map_err(spawn_error)?;

    let progress = match watch_progress(&rx, cancel, stall, &position, on_progress) {
        Watched::Closed(progress) => progress,
        stopped => {
            child.kill();
            let _ = join_within(reader, READER_PATIENCE);
            let _ = errors.finish();
            return Err(match stopped {
                Watched::Stalled => MediaError::Timeout {
                    tool: "ffmpeg".into(),
                    seconds: stall.map_or(0, |limit| limit.as_secs()),
                },
                _ => MediaError::Cancelled,
            });
        }
    };
    let _ = join_within(reader, READER_PATIENCE);
    let status = child.wait().map_err(spawn_error)?;
    let mut log = errors.finish();
    if child.taken() {
        // An emergency stop killed it.
        return Err(MediaError::Cancelled);
    }
    log.progress = progress;
    let failure = (!status.success()).then(|| describe(status));
    Ok((log, failure))
}

impl FfmpegTools {
    /// Find FFmpeg using `opts` and check it is usable.
    ///
    /// Both tools are taken from the first directory that holds both;
    /// only when none does are they taken from separate places, and then
    /// they must still be one build.
    ///
    /// # Errors
    ///
    /// Fails when either tool is missing or cannot run, when they come
    /// from different builds, or when the build is too old or lacks a
    /// filter Kinolift needs.
    pub fn locate(opts: &LocateOptions) -> Result<Self> {
        let both = |dir: &Path| Some((find_in(dir, "ffmpeg")?, find_in(dir, "ffprobe")?));
        let missing = |dir: &Path| {
            if find_in(dir, "ffmpeg").is_none() {
                "ffmpeg"
            } else {
                "ffprobe"
            }
        };
        if let Some(dir) = &opts.explicit_dir {
            let (ffmpeg, ffprobe) = both(dir).ok_or_else(|| MediaError::ToolNotFound {
                tool: missing(dir),
                searched: format!("the folder {}", dir.display()),
            })?;
            return Self::from_paths_until(ffmpeg, ffprobe, opts.cancel.as_ref());
        }
        let mut dirs: Vec<PathBuf> = opts.bundled_dirs.clone();
        if opts.allow_path {
            dirs.extend(path_dirs());
        }
        if let Some((ffmpeg, ffprobe)) = dirs.iter().find_map(|d| both(d)) {
            return Self::from_paths_until(ffmpeg, ffprobe, opts.cancel.as_ref());
        }
        // No folder holds both (some distributions split them): take the
        // first of each; `from_paths` still insists they are one build.
        let first = |tool: &'static str| dirs.iter().find_map(|d| find_in(d, tool));
        let searched = searched_text(&opts.bundled_dirs, opts.allow_path);
        let not_found = |tool| MediaError::ToolNotFound {
            tool,
            searched: searched.clone(),
        };
        let ffmpeg = first("ffmpeg").ok_or_else(|| not_found("ffmpeg"))?;
        let ffprobe = first("ffprobe").ok_or_else(|| not_found("ffprobe"))?;
        Self::from_paths_until(ffmpeg, ffprobe, opts.cancel.as_ref())
    }

    /// Use explicit executables. Relative paths are made absolute against
    /// the current directory; bare names are looked up in the absolute
    /// folders on the `PATH`, never in the current directory.
    ///
    /// # Errors
    ///
    /// Fails when the tools cannot run (`ffmpeg_unusable`), come from
    /// different builds, are too old, or lack a filter or option Kinolift
    /// needs.
    pub fn from_paths(ffmpeg: PathBuf, ffprobe: PathBuf) -> Result<Self> {
        Self::from_paths_until(ffmpeg, ffprobe, None)
    }

    /// [`FfmpegTools::from_paths`], stopped with [`MediaError::Cancelled`]
    /// as soon as `cancel` fires.
    fn from_paths_until(
        ffmpeg: PathBuf,
        ffprobe: PathBuf,
        cancel: Option<&CancelToken>,
    ) -> Result<Self> {
        let resolve = |path: PathBuf, tool: &'static str| {
            resolve_program(path).ok_or_else(|| MediaError::ToolNotFound {
                tool,
                searched: searched_text(&[], true),
            })
        };
        let ffmpeg = resolve(ffmpeg, "ffmpeg")?;
        let ffprobe = resolve(ffprobe, "ffprobe")?;
        // The first thing either tool is asked: a failure here means it
        // does not run at all, whatever it would have been asked.
        let version_text = |program: &Path, tool: &'static str| -> Result<String> {
            let mut cmd = Command::new(program);
            cmd.args(["-hide_banner", "-version"]);
            let out = run_capture_until(tool, cmd, QUERY_TIMEOUT, cancel)
                .map_err(|e| unusable(tool, program, e))?;
            Ok(String::from_utf8_lossy(&out.stdout).into_owned())
        };
        let text = version_text(&ffmpeg, "ffmpeg")?;
        let build = parse_version_output(&text).ok_or_else(|| MediaError::Parse {
            tool: "ffmpeg",
            detail: format!(
                "cannot read the version from {:?}",
                text.lines().next().unwrap_or("")
            ),
        })?;
        if let Some(release) = build.release
            && release < MIN_VERSION
        {
            return Err(MediaError::ToolTooOld {
                tool: "ffmpeg",
                found: build.version,
                needed: MIN_VERSION_TEXT,
            });
        }
        // ffprobe must be the same build: its JSON and the libraries it
        // decodes with must match what ffmpeg does with the same file.
        let probe_text = version_text(&ffprobe, "ffprobe")?;
        let probe_version =
            version_token(&probe_text, "ffprobe").ok_or_else(|| MediaError::Parse {
                tool: "ffprobe",
                detail: format!(
                    "cannot read the version from {:?}",
                    probe_text.lines().next().unwrap_or("")
                ),
            })?;
        let (libs, probe_libs) = (library_versions(&text), library_versions(&probe_text));
        let libs_differ = libs
            .iter()
            .any(|(name, v)| probe_libs.get(name).is_some_and(|p| p != v));
        if probe_version != build.version || libs_differ {
            return Err(MediaError::ToolMismatch {
                ffmpeg: build.version,
                ffprobe: probe_version,
            });
        }
        let tools = Self {
            ffmpeg,
            ffprobe,
            build,
            filters: OnceLock::new(),
            encoders: OnceLock::new(),
            pixel_formats: OnceLock::new(),
        };
        tools.check_capabilities(cancel)?;
        Ok(tools)
    }

    /// Check the filters and options every job relies on. Version strings
    /// cannot be trusted for development snapshots, so this is the gate
    /// that decides whether a build is new enough.
    fn check_capabilities(&self, cancel: Option<&CancelToken>) -> Result<()> {
        let filters = self.filter_set_until(cancel)?;
        let missing: Vec<&str> = REQUIRED_FILTERS
            .iter()
            .copied()
            .filter(|f| !filters.contains(*f))
            .collect();
        if !missing.is_empty() {
            return Err(MediaError::ToolIncomplete {
                tool: "ffmpeg",
                version: self.build.version.clone(),
                missing: format!("the {} filter(s)", missing.join(", ")),
                needed: MIN_VERSION_TEXT,
            });
        }
        for (filter, option) in REQUIRED_OPTIONS {
            let help =
                self.query_until(&["-hide_banner", "-h", &format!("filter={filter}")], cancel)?;
            if !documents_option(&String::from_utf8_lossy(&help), option) {
                return Err(MediaError::ToolTooOld {
                    tool: "ffmpeg",
                    found: format!(
                        "{} (its {filter} filter has no {option} option)",
                        self.build.version
                    ),
                    needed: MIN_VERSION_TEXT,
                });
            }
        }
        Ok(())
    }

    /// Ask ffmpeg something quick; a slow first try (cold disk, network
    /// share) gets one more, longer chance.
    fn query(&self, args: &[&str]) -> Result<Vec<u8>> {
        self.query_until(args, None)
    }

    /// [`FfmpegTools::query`], stopped when `cancel` fires.
    fn query_until(&self, args: &[&str], cancel: Option<&CancelToken>) -> Result<Vec<u8>> {
        let run = |timeout| {
            let mut cmd = Command::new(&self.ffmpeg);
            cmd.args(args);
            run_capture_until("ffmpeg", cmd, timeout, cancel).map(|o| o.stdout)
        };
        match run(QUERY_TIMEOUT) {
            Err(MediaError::Timeout { .. }) => run(QUERY_TIMEOUT * 3),
            other => other,
        }
    }

    /// The filter list, read once; a failed read is not remembered.
    fn filter_set(&self) -> Result<&BTreeSet<String>> {
        self.filter_set_until(None)
    }

    /// [`FfmpegTools::filter_set`], stopped when `cancel` fires.
    fn filter_set_until(&self, cancel: Option<&CancelToken>) -> Result<&BTreeSet<String>> {
        if let Some(set) = self.filters.get() {
            return Ok(set);
        }
        let text = self.query_until(&["-hide_banner", "-filters"], cancel)?;
        let set = parse_name_list(&String::from_utf8_lossy(&text));
        Ok(self.filters.get_or_init(|| set))
    }

    /// The encoder list, read once; a failed read is not remembered.
    fn encoder_set(&self) -> Result<&BTreeSet<String>> {
        if let Some(set) = self.encoders.get() {
            return Ok(set);
        }
        let text = self.query(&["-hide_banner", "-encoders"])?;
        let set = parse_name_list(&String::from_utf8_lossy(&text));
        Ok(self.encoders.get_or_init(|| set))
    }

    /// Whether this build contains the filter `name` (`false` when the
    /// list cannot be read right now; the next call asks again).
    pub fn has_filter(&self, name: &str) -> bool {
        self.filter_set().is_ok_and(|s| s.contains(name))
    }

    /// Whether this build contains the encoder `name`. Being compiled in
    /// does not mean it works on this machine; see `encode::probe_encoder`.
    /// `false` when the list cannot be read right now; the next call asks
    /// again.
    pub fn has_encoder(&self, name: &str) -> bool {
        self.encoder_set().is_ok_and(|s| s.contains(name))
    }

    /// FFmpeg's description of the pixel format `name`, from the build's
    /// own descriptor table (read once). `None` when the format is unknown
    /// or the table cannot be read.
    pub fn pixel_format(&self, name: &str) -> Option<PixelFormatInfo> {
        if self.pixel_formats.get().is_none() {
            let mut cmd = self.ffprobe_command();
            cmd.args(["-show_pixel_formats", "-of", "json=compact=1"]);
            let table = run_capture("ffprobe", cmd, QUERY_TIMEOUT)
                .ok()
                .and_then(|o| parse_pixel_formats(&o.stdout))?;
            let _ = self.pixel_formats.set(table);
        }
        self.pixel_formats.get()?.get(name).copied()
    }

    /// A `Command` for ffmpeg with the flags every Kinolift run uses.
    pub fn ffmpeg_command(&self) -> Command {
        let mut cmd = Command::new(&self.ffmpeg);
        cmd.args(["-hide_banner", "-nostdin", "-nostats", "-loglevel", "error"]);
        cmd
    }

    /// A `Command` for ffprobe with quiet logging.
    pub fn ffprobe_command(&self) -> Command {
        let mut cmd = Command::new(&self.ffprobe);
        cmd.args(["-hide_banner", "-loglevel", "error"]);
        cmd
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOMEBREW: &str = "ffmpeg version 8.1 Copyright (c) 2000-2026 the FFmpeg developers
built with Apple clang version 17.0.0 (clang-1700.6.3.2)
configuration: --prefix=/opt/homebrew/Cellar/ffmpeg/8.1 --enable-shared --enable-pthreads --enable-version3 --enable-gpl --enable-libsvtav1 --enable-libx264 --enable-libx265 --enable-videotoolbox
libavutil      60. 26.100 / 60. 26.100
";

    #[test]
    fn parses_homebrew_build() {
        let b = parse_version_output(HOMEBREW).unwrap();
        assert_eq!(b.version, "8.1");
        assert_eq!(b.release, Some((8, 1)));
        assert!(b.gpl && !b.nonfree);
        assert!(b.libraries.contains("x265") && b.libraries.contains("svtav1"));
    }

    #[test]
    fn parses_release_variants() {
        assert_eq!(parse_release("n9.1-3-gabc123"), Some((9, 1)));
        assert_eq!(parse_release("7.0.2-static"), Some((7, 0)));
        assert_eq!(parse_release("7.0.2-Jellyfin"), Some((7, 0)));
        assert_eq!(parse_release("9"), Some((9, 0)));
        assert_eq!(parse_release("N-118000-g1234abcd"), None);
        // Dated snapshots (gyan.dev "git" builds) carry no release number:
        // their capabilities decide, not a misread "2025.1".
        assert_eq!(parse_release("2025-01-01-git-1234abcd"), None);
    }

    #[test]
    fn same_build_check_reads_library_versions() {
        let ffprobe = "ffprobe version 8.1 Copyright (c) 2007-2026 the FFmpeg developers
libavutil      60. 26.100 / 60. 26.100
libavcodec     62. 28.100 / 62. 28.100
";
        assert_eq!(version_token(ffprobe, "ffprobe").as_deref(), Some("8.1"));
        assert_eq!(version_token(HOMEBREW, "ffmpeg").as_deref(), Some("8.1"));
        assert_eq!(version_token(HOMEBREW, "ffprobe"), None);
        let libs = library_versions(ffprobe);
        assert_eq!(
            libs.get("libavcodec").map(String::as_str),
            Some("62.28.100")
        );
        let older = library_versions("libavutil      59. 39.100 / 59. 39.100\n");
        assert_ne!(libs.get("libavutil"), older.get("libavutil"));
    }

    #[test]
    fn filter_help_lists_options() {
        let help = "Filter scale
  AVOptions:
   in_color_matrix   <int>        ..FV....... set input YCbCr type (from -1 to 17) (default auto)
   in_chroma_loc     <int>        ..FV....... set input chroma sample location (from 0 to 6) (default auto)
";
        assert!(documents_option(help, "in_chroma_loc"));
        assert!(!documents_option(help, "chroma_location"));
        assert!(!documents_option(help, "chroma"));
    }

    #[test]
    fn pixel_format_table() {
        let json = br#"{"pixel_formats": [
            {"name": "nv12", "nb_components": 3, "log2_chroma_w": 1, "log2_chroma_h": 1,
             "flags": {"palette": 0, "rgb": 0, "alpha": 0, "hwaccel": 0},
             "components": [{"index": 1, "bit_depth": 8}, {"index": 2, "bit_depth": 8}]},
            {"name": "y210le", "nb_components": 3, "log2_chroma_w": 1, "flags": {"palette": 0, "rgb": 0, "alpha": 0},
             "components": [{"index": 1, "bit_depth": 10}]},
            {"name": "pal8", "flags": {"palette": 1, "rgb": 0, "alpha": 1},
             "components": [{"index": 1, "bit_depth": 8}]},
            {"name": "ya8", "nb_components": 2, "flags": {"alpha": 1},
             "components": [{"index": 1, "bit_depth": 8}]},
            {"name": "gbrpf32le", "nb_components": 3, "flags": {"palette": 0, "rgb": 1, "alpha": 0},
             "components": [{"index": 1, "bit_depth": 32}]},
            {"name": "videotoolbox_vld", "flags": {"hwaccel": 1}}
        ]}"#;
        let table = parse_pixel_formats(json).expect("a table");
        assert_eq!(table["nv12"].bit_depth, 8);
        assert_eq!(table["y210le"].bit_depth, 10);
        assert!(table["pal8"].palette && table["pal8"].alpha);
        assert!(table["gbrpf32le"].rgb && table["gbrpf32le"].bit_depth == 32);
        assert_eq!(table["nv12"].chroma_shift, Some([1, 1]));
        assert_eq!(table["y210le"].chroma_shift, Some([1, 0]));
        assert_eq!(table["gbrpf32le"].chroma_shift, Some([0, 0]));
        assert_eq!(table["ya8"].chroma_shift, None);
        assert!(!table.contains_key("videotoolbox_vld"));
        assert!(parse_pixel_formats(b"{}").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn found_tools_are_absolute() {
        // A relative folder, as typed after --ffmpeg-dir: the result must
        // not depend on the working directory children are started in.
        let tmp = tempfile::tempdir().unwrap();
        let bin = tmp.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        std::fs::write(bin.join("ffmpeg"), b"").unwrap();
        let cwd = std::env::current_dir().unwrap();
        let up: PathBuf = cwd.components().skip(1).map(|_| "..").collect();
        let relative = up.join(bin.strip_prefix("/").unwrap());
        assert!(relative.is_relative());
        let found = find_in(&relative, "ffmpeg").expect("found");
        assert!(found.is_absolute(), "{}", found.display());
        assert!(found.is_file());
        assert!(find_in(&relative, "ffprobe").is_none());
        let resolved = resolve_program(PathBuf::from("some/where/ffmpeg")).unwrap();
        assert!(resolved.is_absolute());
    }

    /// A folder with an `ffmpeg` and an `ffprobe` that run `script`.
    #[cfg(unix)]
    fn fake_tools(dir: &Path, script: &str) -> LocateOptions {
        use std::io::Write as _;
        for tool in ["ffmpeg", "ffprobe"] {
            // Written by a child process: a file this process held open
            // for writing could be inherited by a child another test
            // starts meanwhile, and Linux runs no file open for writing
            // ("Text file busy").
            let mut sh = Command::new("/bin/sh")
                .args(["-c", "cat > \"$1\" && chmod 755 \"$1\"", "sh"])
                .arg(dir.join(tool))
                .stdin(Stdio::piped())
                .spawn()
                .unwrap();
            let mut input = sh.stdin.take().unwrap();
            input
                .write_all(format!("#!/bin/sh\n{script}\n").as_bytes())
                .unwrap();
            drop(input);
            assert!(sh.wait().unwrap().success());
        }
        LocateOptions {
            explicit_dir: Some(dir.to_path_buf()),
            ..LocateOptions::default()
        }
    }

    /// An FFmpeg that cannot even say its version (its libraries were
    /// replaced under it by a package update) is called broken, with what
    /// it printed, not a failed job that points at the disk or the source.
    #[cfg(unix)]
    #[test]
    fn an_ffmpeg_that_does_not_run_is_called_unusable() {
        let tmp = tempfile::tempdir().unwrap();
        let dyld =
            "echo 'dyld[4242]: Library not loaded: /opt/lib/libx265.215.dylib' >&2; kill -ABRT $$";
        for (script, said) in [
            ("exit 1", "exit code 1; it printed nothing"),
            (dyld, "killed by a signal: dyld[4242]: Library not loaded"),
        ] {
            let opts = fake_tools(tmp.path(), script);
            let e = FfmpegTools::locate(&opts).expect_err(script);
            assert_eq!(e.code(), "ffmpeg_unusable", "{script}: {e}");
            let text = e.to_string();
            assert!(text.starts_with("the ffmpeg at "), "{text}");
            assert!(text.contains(said), "{text}");
            assert!(e.hint().is_some_and(|h| h.contains("Reinstall FFmpeg")));
        }
    }

    /// The checks of a found FFmpeg end as soon as the cancel fires, even
    /// while one of them hangs (a launcher whose FFmpeg never answers).
    #[cfg(unix)]
    #[test]
    fn a_cancel_stops_the_checks_of_a_hanging_ffmpeg() {
        let tmp = tempfile::tempdir().unwrap();
        let pid_file = tmp.path().join("pid");
        let script = format!("sleep 100000 & echo $! > '{}'; wait", pid_file.display());
        let mut opts = fake_tools(tmp.path(), &script);
        let cancel = CancelToken::new();
        opts.cancel = Some(cancel.clone());
        let started = Instant::now();
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            cancel.cancel();
        });
        let e = FfmpegTools::locate(&opts).expect_err("cancelled");
        stopper.join().unwrap();
        assert!(matches!(e, MediaError::Cancelled), "{e:?}");
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{:?}",
            started.elapsed()
        );
        let pid = std::fs::read_to_string(&pid_file).unwrap_or_default();
        let alive = |pid: &str| {
            Command::new("ps")
                .args(["-o", "stat=", "-p", pid.trim()])
                .output()
                .is_ok_and(|o| {
                    let stat = String::from_utf8_lossy(&o.stdout);
                    !stat.trim().is_empty() && !stat.trim().starts_with('Z')
                })
        };
        let deadline = Instant::now() + Duration::from_secs(5);
        while alive(&pid) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!alive(&pid), "the hanging FFmpeg outlived the cancel");
    }

    /// Empty and relative `PATH` entries name the current directory, where
    /// a program planted next to the user's videos would run.
    #[test]
    fn the_path_search_skips_entries_that_mean_the_current_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let (a, b) = (tmp.path().join("a"), tmp.path().join("b"));
        let sep = if cfg!(windows) { ";" } else { ":" };
        let mut value = std::ffi::OsString::new();
        // Leading empty entry, a doubled separator, `.`, a relative folder,
        // and a trailing separator, between two real folders.
        for part in [
            OsStr::new(""),
            a.as_os_str(),
            OsStr::new(""),
            OsStr::new("."),
            OsStr::new("bin"),
            b.as_os_str(),
        ] {
            value.push(part);
            value.push(sep);
        }
        assert_eq!(search_dirs(&value), vec![a, b], "{value:?}");
        assert!(search_dirs(OsStr::new("")).is_empty());
    }

    #[test]
    fn lgpl_build_is_not_gpl() {
        let text = "ffmpeg version n9.1 Copyright\nconfiguration: --enable-shared --disable-gpl --enable-libsvtav1\n";
        let b = parse_version_output(text).unwrap();
        assert!(!b.gpl);
    }

    #[test]
    fn parses_filter_list() {
        let text = "Filters:\n  T.. = Timeline support\n  ------\n TSC bwdif             V->V       Deinterlace\n ... idet              V->V       Interlace detect\n";
        let names = parse_name_list(text);
        assert!(names.contains("bwdif") && names.contains("idet"));
        assert!(!names.contains("Timeline"));
    }

    /// Send FFmpeg-style progress blocks every 20 ms, `frame(i)` frames in
    /// block `i`, until `blocks` have gone or the receiver hangs up.
    fn progress_feed(blocks: u64, frame: fn(u64) -> u64) -> mpsc::Receiver<String> {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for i in 0..blocks {
                let block = [
                    format!("frame={}", frame(i)),
                    "out_time_us=4000000".to_string(),
                    "progress=continue".to_string(),
                ];
                for line in block {
                    if tx.send(line).is_err() {
                        return;
                    }
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        });
        rx
    }

    #[test]
    fn reports_that_repeat_the_same_position_are_a_stall() {
        // A stuck input: FFmpeg keeps printing the same frame count.
        let rx = progress_feed(200, |_| 256);
        let position = AtomicU64::new(0);
        let mut reports = 0;
        let watched = watch_progress(
            &rx,
            None,
            Some(Duration::from_millis(300)),
            &position,
            &mut |_| reports += 1,
        );
        assert_eq!(watched, Watched::Stalled);
        // Reports kept coming (one every 20 ms, fewer on a busy machine), but
        // they repeated the same position.
        assert!(reports >= 2, "{reports}");
    }

    #[test]
    fn advancing_reports_are_progress() {
        let rx = progress_feed(30, |i| i * 10);
        let position = AtomicU64::new(0);
        let watched = watch_progress(
            &rx,
            None,
            Some(Duration::from_millis(300)),
            &position,
            &mut |_| {},
        );
        let Watched::Closed(last) = watched else {
            panic!("{watched:?}");
        };
        assert_eq!(last.frames, 290);
        assert!((f64::from_bits(position.load(Ordering::Relaxed)) - 4.0).abs() < 1e-9);
    }

    #[test]
    fn cancelling_stops_the_watch() {
        let rx = progress_feed(200, |i| i);
        let cancel = CancelToken::new();
        cancel.cancel();
        let position = AtomicU64::new(0);
        let watched = watch_progress(&rx, Some(&cancel), None, &position, &mut |_| {});
        assert_eq!(watched, Watched::Cancelled);
    }

    /// The error names the folders it searched as folders, so that a
    /// folder called `ffmpeg` next to Kinolift does not read as the program,
    /// and says when the PATH was searched too.
    #[test]
    fn a_missing_ffmpeg_names_the_folders_searched() {
        let tmp = tempfile::tempdir().unwrap();
        let (a, b) = (tmp.path().join("ffmpeg"), tmp.path().join("bin"));
        let locate = |bundled_dirs: Vec<PathBuf>, explicit_dir: Option<PathBuf>| {
            let opts = LocateOptions {
                explicit_dir,
                bundled_dirs,
                allow_path: false,
                cancel: None,
            };
            match FfmpegTools::locate(&opts) {
                Err(e @ MediaError::ToolNotFound { .. }) => e.to_string(),
                other => panic!("{other:?}"),
            }
        };
        let two = locate(vec![a.clone(), b.clone()], None);
        assert_eq!(
            two,
            format!(
                "ffmpeg was not found in the folders {}, {}",
                a.display(),
                b.display()
            )
        );
        let explicit = locate(Vec::new(), Some(b.clone()));
        assert_eq!(
            explicit,
            format!("ffmpeg was not found in the folder {}", b.display())
        );
        assert_eq!(
            searched_text(std::slice::from_ref(&a), true),
            format!("the folder {} or on the PATH", a.display())
        );
        assert_eq!(searched_text(&[], true), "the PATH");
    }
}
