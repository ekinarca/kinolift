//! Errors with stable codes the UI and CLI can map to remedies.

use std::path::PathBuf;

/// Anything that can go wrong while driving FFmpeg.
#[derive(Debug, thiserror::Error)]
pub enum MediaError {
    /// A required executable could not be found.
    #[error("{tool} was not found in {searched}")]
    ToolNotFound {
        /// `ffmpeg` or `ffprobe`.
        tool: &'static str,
        /// Where we looked, as the end of a sentence: `the folder DIR`,
        /// `the folders A, B or on the PATH`, `the PATH`.
        searched: String,
    },
    /// The executable is older than the features Kinolift relies on.
    #[error("{tool} {found} is too old; Kinolift needs FFmpeg {needed} or newer")]
    ToolTooOld {
        /// `ffmpeg` or `ffprobe`.
        tool: &'static str,
        /// Version that was found.
        found: String,
        /// Minimum version.
        needed: &'static str,
    },
    /// The executable found does not run at all: it cannot start, fails or
    /// hangs when asked for its version (typically a package-manager
    /// FFmpeg whose libraries were replaced under it).
    #[error("the {tool} at {} does not run ({detail})", .path.display())]
    ToolUnusable {
        /// `ffmpeg` or `ffprobe`.
        tool: &'static str,
        /// The executable.
        path: PathBuf,
        /// How it failed, with what it printed.
        detail: String,
    },
    /// The executable could not be started.
    #[error("could not start {tool}: {source}")]
    Spawn {
        /// Program that failed to start.
        tool: String,
        /// Underlying error.
        #[source]
        source: std::io::Error,
    },
    /// The executable ran and reported failure.
    #[error("{tool} failed ({status}): {stderr}")]
    ToolFailed {
        /// Program that failed.
        tool: String,
        /// Exit status description.
        status: String,
        /// Last lines of its error output.
        stderr: String,
    },
    /// A disk FFmpeg was writing to ran out of space (FFmpeg said so).
    #[error("{}", disk_full_text(.path.as_deref(), *.written, .said))]
    DiskFull {
        /// The file being written, when known.
        path: Option<PathBuf>,
        /// How much of it had been written when FFmpeg stopped, when known.
        written: Option<u64>,
        /// FFmpeg's line that says so.
        said: String,
    },
    /// The executable did not finish in time.
    #[error("{tool} did not finish within {seconds} s")]
    Timeout {
        /// Program that hung.
        tool: String,
        /// Time limit.
        seconds: u64,
    },
    /// A file could not be read or written.
    #[error("{action} {path}: {source}")]
    Io {
        /// What we were doing.
        action: &'static str,
        /// File involved.
        path: PathBuf,
        /// Underlying error.
        #[source]
        source: std::io::Error,
    },
    /// Output from a tool could not be understood.
    #[error("unexpected output from {tool}: {detail}")]
    Parse {
        /// Program whose output was malformed.
        tool: &'static str,
        /// What was wrong.
        detail: String,
    },
    /// The input has no usable video stream.
    #[error("{0} has no video stream")]
    NoVideo(PathBuf),
    /// The decoder stopped in the middle of a frame.
    #[error("video stream ended in the middle of frame {frame} ({got} of {expected} bytes)")]
    TruncatedFrame {
        /// Index of the incomplete frame.
        frame: u64,
        /// Bytes received.
        got: usize,
        /// Bytes in a frame.
        expected: usize,
    },
    /// A request that cannot be satisfied with the given input or tools.
    #[error("{0}")]
    Unsupported(String),
    /// The operation was cancelled.
    #[error("cancelled")]
    Cancelled,
    /// The NUT frame transport failed.
    #[error("frame transport: {0}")]
    Transport(#[from] crate::nut::NutError),
    /// Decoded frames disagree with the analysed timeline.
    #[error("frame {frame} has timestamp {got}, the timeline expects {expected}")]
    TimelineMismatch {
        /// Frame index.
        frame: u64,
        /// Timestamp the decoder produced.
        got: i64,
        /// Timestamp the timeline holds.
        expected: i64,
    },
    // ---- input, analysis and tool checks (probe, analyze, tools) ----
    /// The input file holds no data at all. Its code is
    /// `input_unreadable`, as for [`MediaError::UnreadableInput`]: it is one
    /// kind of file that cannot be read as video, with its own advice.
    #[error("{0} is empty (0 bytes)")]
    EmptyInput(PathBuf),
    /// FFmpeg cannot read the input as media (code `input_unreadable`).
    #[error("{path} cannot be read as video: {detail}")]
    UnreadableInput {
        /// The input.
        path: PathBuf,
        /// What ffprobe said.
        detail: String,
    },
    /// The video stream asked for does not exist.
    #[error("{path} has no video stream with index {index}")]
    VideoStreamNotFound {
        /// The input.
        path: PathBuf,
        /// The stream index asked for.
        index: u32,
    },
    /// The source's timestamps jump, so the frames cannot be placed in
    /// time faithfully (typically recordings joined end to end).
    #[error(
        "the video's timestamps jump {} by {:.3} s after {at_s:.3} s (frame {frame})",
        if .gap_s.is_sign_negative() { "back" } else { "forward" },
        .gap_s.abs()
    )]
    TimestampDiscontinuity {
        /// Index of the first frame after the jump, in decoding order.
        frame: u64,
        /// Source time of the frame before the jump, seconds.
        at_s: f64,
        /// Size of the jump in seconds: positive forward, negative back.
        gap_s: f64,
    },
    /// The picture size, pixel aspect ratio, pixel format or colour
    /// description changes partway through the stream, which one output
    /// stream cannot represent faithfully (as in broadcast recordings that
    /// alternate 4:3 and 16:9, or recordings joined end to end).
    #[error(
        "the video changes its picture size or format partway through (at about {at_s:.3} s: {detail})"
    )]
    StreamFormatChanges {
        /// Source time of the change, seconds from the start; `detail` says
        /// which change it is when there are several.
        at_s: f64,
        /// What changes there.
        detail: String,
    },
    /// Dolby Vision whose base layer only Dolby Vision processing can show.
    #[error(
        "Dolby Vision profile {profile} has no base layer that can be shown without Dolby Vision processing"
    )]
    DolbyVisionNoBaseLayer {
        /// Dolby Vision profile, as `5` or `10.0`.
        profile: String,
    },
    /// A colour matrix FFmpeg's scaler cannot convert to RGB.
    #[error("the {matrix} colour matrix cannot be converted to RGB by FFmpeg's scaler")]
    UnsupportedColorMatrix {
        /// FFmpeg's name for the matrix.
        matrix: String,
    },
    /// The FFmpeg build lacks a filter or option Kinolift relies on.
    #[error("{tool} {version} lacks {missing}; Kinolift needs a complete FFmpeg {needed} or newer")]
    ToolIncomplete {
        /// `ffmpeg` or `ffprobe`.
        tool: &'static str,
        /// Version that was found.
        version: String,
        /// What is missing.
        missing: String,
        /// Minimum version.
        needed: &'static str,
    },
    /// `ffmpeg` and `ffprobe` come from different FFmpeg builds.
    #[error("ffmpeg {ffmpeg} and ffprobe {ffprobe} come from different FFmpeg builds")]
    ToolMismatch {
        /// ffmpeg's version.
        ffmpeg: String,
        /// ffprobe's version.
        ffprobe: String,
    },
    // ---- outputs, shape checks and resume segments (encode, decode, segment) ----
    /// Every frame was encoded, but the file could not be finished or moved
    /// into place. It was kept, never deleted.
    #[error("the encoded video was kept as {kept}: {reason}")]
    OutputKept {
        /// Where the file is now.
        kept: PathBuf,
        /// What went wrong, and what to do.
        reason: String,
    },
    /// A resume segment is missing or does not hold what it should.
    #[error("segment {path}: {detail}")]
    SegmentInvalid {
        /// The segment file.
        path: PathBuf,
        /// What is wrong with it.
        detail: String,
    },
}

impl MediaError {
    /// Stable machine-readable code, used by the CLI's JSON output, the MCP
    /// server and the desktop app to pick a remedy.
    pub fn code(&self) -> &'static str {
        match self {
            MediaError::ToolNotFound { .. } => "ffmpeg_not_found",
            MediaError::ToolTooOld { .. } => "ffmpeg_too_old",
            MediaError::ToolUnusable { .. } => "ffmpeg_unusable",
            MediaError::Spawn { .. } => "ffmpeg_spawn_failed",
            MediaError::ToolFailed { .. } => "ffmpeg_failed",
            MediaError::DiskFull { .. } => "output_disk_full",
            MediaError::Timeout { .. } => "ffmpeg_timeout",
            MediaError::Io { .. } => "io_error",
            MediaError::Parse { .. } => "ffmpeg_output_unreadable",
            MediaError::NoVideo(_) => "no_video_stream",
            MediaError::TruncatedFrame { .. } => "truncated_frame",
            MediaError::Unsupported(_) => "unsupported",
            MediaError::Cancelled => "cancelled",
            MediaError::Transport(_) => "frame_transport_failed",
            MediaError::TimelineMismatch { .. } => "timeline_mismatch",
            // One condition, one code, as the engine reports it too: an
            // empty file is one kind of file that cannot be read as video.
            MediaError::EmptyInput(_) | MediaError::UnreadableInput { .. } => "input_unreadable",
            MediaError::VideoStreamNotFound { .. } => "video_stream_not_found",
            MediaError::TimestampDiscontinuity { .. } => "timestamp_discontinuity",
            MediaError::StreamFormatChanges { .. } => "stream_format_changes",
            MediaError::DolbyVisionNoBaseLayer { .. } => "dolby_vision_no_base_layer",
            MediaError::UnsupportedColorMatrix { .. } => "unsupported_color_matrix",
            MediaError::ToolIncomplete { .. } => "ffmpeg_incomplete",
            MediaError::ToolMismatch { .. } => "ffmpeg_mismatch",
            MediaError::OutputKept { .. } => "output_kept",
            MediaError::SegmentInvalid { .. } => "segment_invalid",
        }
    }

    /// What the user can do about it, when there is something to do.
    pub fn hint(&self) -> Option<&'static str> {
        Some(match self {
            MediaError::ToolNotFound { .. } => {
                "Install FFmpeg 7.1 or newer (Kinolift does not include FFmpeg), or set KINOLIFT_FFMPEG_DIR to the folder that holds ffmpeg and ffprobe."
            }
            MediaError::ToolTooOld { .. } | MediaError::ToolIncomplete { .. } => {
                "Install a complete FFmpeg 7.1 or newer build (Kinolift does not include FFmpeg), or set KINOLIFT_FFMPEG_DIR to the folder that holds one."
            }
            MediaError::ToolUnusable { .. } => {
                "This FFmpeg is broken (a system update can leave it so). Reinstall FFmpeg 7.1 or newer, or set KINOLIFT_FFMPEG_DIR to the folder of a working build."
            }
            MediaError::ToolMismatch { .. } => {
                "Use ffmpeg and ffprobe from the same FFmpeg build: put both in one folder and set KINOLIFT_FFMPEG_DIR to it."
            }
            MediaError::Timeout { .. } => {
                "FFmpeg stopped making progress. Check that the file is on a disk that responds, then try again."
            }
            MediaError::EmptyInput(_) => {
                "The file holds no data. Check that it finished copying or downloading."
            }
            MediaError::UnreadableInput { .. } => {
                "The file is damaged, incomplete or not a video. If a media player can play it, remux its video and sound first (ffmpeg -i input -map 0:v -map \"0:a?\" -c copy fixed.mkv) and restore the result."
            }
            MediaError::VideoStreamNotFound { .. } => {
                "List the file's streams with kinolift probe and choose the index of a video stream."
            }
            MediaError::TimestampDiscontinuity { .. } => {
                "The timestamps jump, usually because recordings were joined end to end. Remux its video and sound so FFmpeg joins the pieces (ffmpeg -i input -map 0:v -map \"0:a?\" -c copy fixed.mkv) and restore the result, or split the file at the jump."
            }
            MediaError::StreamFormatChanges { .. } => {
                "Split the file where the picture changes and restore each part, or convert it to one size and format first."
            }
            MediaError::DolbyVisionNoBaseLayer { .. } => {
                "Convert the video to HDR10 or SDR first with a Dolby Vision-aware tool (for example FFmpeg's libplacebo filter with apply_dolbyvision), then restore the result."
            }
            MediaError::UnsupportedColorMatrix { .. } => {
                "Convert the video to a BT.709 or BT.2020 matrix first with a tool that supports this one (for example FFmpeg's zscale filter), then restore the result."
            }
            MediaError::TimelineMismatch { .. } => {
                "The file decodes differently from one pass to the next, which points to damage. Remux its video and sound first (ffmpeg -i input -map 0:v -map \"0:a?\" -c copy fixed.mkv) and restore the result."
            }
            MediaError::Parse { .. } => {
                "FFmpeg printed something Kinolift did not expect. Check that ffmpeg and ffprobe are 7.1 or newer from the same build; if they are, please report this with the input's probe details."
            }
            MediaError::OutputKept { .. } => {
                "Nothing was deleted: the finished video is kept under the name in the message, which says why it was not put in place."
            }
            MediaError::SegmentInvalid { .. } => {
                "The saved progress of this job no longer matches its files; run the job again from the start."
            }
            MediaError::Spawn { .. } => {
                "Check that ffmpeg and ffprobe can be run (security software can block them), or set KINOLIFT_FFMPEG_DIR to a folder that holds a working FFmpeg 7.1 or newer."
            }
            MediaError::DiskFull { .. } => {
                "Free space on that disk, or write the output to a disk with more room. A restored video is often several times the size of its source; for a smaller file, choose a more compact quality."
            }
            MediaError::ToolFailed { .. } => {
                "FFmpeg stopped with an error; the message ends with what it said. Check that the output disk has free space and that the source plays in a video player; if it does, please report this with the source's probe details."
            }
            MediaError::Io { .. } => {
                "Check that the file exists, that you may read it (and write to its folder, for outputs), and that the disk has free space."
            }
            MediaError::NoVideo(_) => "Choose a file that contains a video stream.",
            MediaError::TruncatedFrame { .. } | MediaError::Transport(_) => {
                "FFmpeg stopped sending frames partway, which points to a damaged source or an FFmpeg failure. Remux its video and sound first (ffmpeg -i input -map 0:v -map \"0:a?\" -c copy fixed.mkv) and restore the result; if that fails too, please report it with the source's probe details."
            }
            MediaError::Unsupported(_) => {
                "Kinolift cannot do this with this source or these settings; the message says what to change where it can. If it names nothing to change, please report it with the source's probe details."
            }
            // A stop the user asked for: nothing to advise.
            MediaError::Cancelled => return None,
        })
    }
}

/// How [`MediaError::ToolFailed`] describes the end of a program that a
/// signal killed.
pub(crate) const KILLED: &str = "killed by a signal";

impl MediaError {
    /// Whether a signal killed the program that failed (never on Windows,
    /// which has none): somebody stopped it, or it crashed. That says
    /// nothing about the file it was reading.
    pub fn tool_killed(&self) -> bool {
        matches!(self, MediaError::ToolFailed { status, .. } if status == KILLED)
    }

    /// The error for `tool` failing with `status` after writing `stderr`:
    /// [`MediaError::DiskFull`] when FFmpeg says a disk is full (on POSIX
    /// systems and Windows), else [`MediaError::ToolFailed`].
    pub(crate) fn tool_failed(tool: &str, status: String, stderr: String) -> Self {
        const FULL: [&str; 2] = [
            "No space left on device",
            "There is not enough space on the disk",
        ];
        if let Some(line) = stderr
            .lines()
            .find(|l| FULL.iter().any(|full| l.contains(full)))
        {
            return MediaError::DiskFull {
                path: None,
                written: None,
                said: line.trim().to_string(),
            };
        }
        MediaError::ToolFailed {
            tool: tool.to_string(),
            status,
            stderr,
        }
    }

    /// This error, with `path` (of which `written` bytes had been written)
    /// named as the file on the full disk when it names none yet.
    #[must_use]
    pub(crate) fn writing(self, path: &std::path::Path, written: Option<u64>) -> Self {
        match self {
            MediaError::DiskFull {
                path: None,
                written: None,
                said,
            } => MediaError::DiskFull {
                path: Some(path.to_path_buf()),
                written,
                said,
            },
            other => other,
        }
    }
}

/// The message of [`MediaError::DiskFull`].
fn disk_full_text(path: Option<&std::path::Path>, written: Option<u64>, said: &str) -> String {
    match (path, written) {
        (Some(path), Some(bytes)) => format!(
            "the disk that holds {} is full: FFmpeg had written {} of it when it stopped ({said})",
            path.display(),
            size_text(bytes)
        ),
        (Some(path), None) => format!("the disk that holds {} is full ({said})", path.display()),
        (None, _) => format!("a disk FFmpeg was writing to is full ({said})"),
    }
}

/// `1.2 GB`, `340 MB`, `12 kB`, `512 B`: decimal units, as file managers
/// show them.
fn size_text(bytes: u64) -> String {
    const UNITS: [(u64, &str); 4] = [
        (1_000_000_000_000, "TB"),
        (1_000_000_000, "GB"),
        (1_000_000, "MB"),
        (1_000, "kB"),
    ];
    for (unit, name) in UNITS {
        if bytes >= unit {
            let (bytes, unit) = (u128::from(bytes), u128::from(unit));
            let tenths = (bytes * 10 + unit / 2) / unit;
            return if tenths < 100 {
                format!("{}.{} {name}", tenths / 10, tenths % 10)
            } else {
                format!("{} {name}", (bytes + unit / 2) / unit)
            };
        }
    }
    format!("{bytes} B")
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, MediaError>;

#[cfg(test)]
mod tests {
    use super::*;

    /// Which variant `e` is. No wildcard arm: a new variant does not compile
    /// until it gets a number here, and then [`VARIANTS`] and the list in
    /// [`one_of_each`] must grow with it.
    fn variant(e: &MediaError) -> usize {
        match e {
            MediaError::ToolNotFound { .. } => 0,
            MediaError::ToolTooOld { .. } => 1,
            MediaError::Spawn { .. } => 2,
            MediaError::ToolFailed { .. } => 3,
            MediaError::Timeout { .. } => 4,
            MediaError::Io { .. } => 5,
            MediaError::Parse { .. } => 6,
            MediaError::NoVideo(_) => 7,
            MediaError::TruncatedFrame { .. } => 8,
            MediaError::Unsupported(_) => 9,
            MediaError::Cancelled => 10,
            MediaError::Transport(_) => 11,
            MediaError::TimelineMismatch { .. } => 12,
            MediaError::EmptyInput(_) => 13,
            MediaError::UnreadableInput { .. } => 14,
            MediaError::VideoStreamNotFound { .. } => 15,
            MediaError::TimestampDiscontinuity { .. } => 16,
            MediaError::StreamFormatChanges { .. } => 17,
            MediaError::DolbyVisionNoBaseLayer { .. } => 18,
            MediaError::UnsupportedColorMatrix { .. } => 19,
            MediaError::ToolIncomplete { .. } => 20,
            MediaError::ToolMismatch { .. } => 21,
            MediaError::OutputKept { .. } => 22,
            MediaError::SegmentInvalid { .. } => 23,
            MediaError::ToolUnusable { .. } => 24,
            MediaError::DiskFull { .. } => 25,
        }
    }

    /// How many variants [`variant`] numbers.
    const VARIANTS: usize = 26;

    /// One value of every variant, listed by hand.
    fn one_of_each() -> Vec<MediaError> {
        let io = || std::io::Error::from(std::io::ErrorKind::PermissionDenied);
        vec![
            MediaError::ToolNotFound {
                tool: "ffmpeg",
                searched: "the PATH".into(),
            },
            MediaError::ToolTooOld {
                tool: "ffmpeg",
                found: "6.0".into(),
                needed: "7.1",
            },
            MediaError::Spawn {
                tool: "ffmpeg".into(),
                source: io(),
            },
            MediaError::ToolFailed {
                tool: "ffmpeg".into(),
                status: "exit code 1".into(),
                stderr: "No space left on device".into(),
            },
            MediaError::Timeout {
                tool: "ffprobe".into(),
                seconds: 60,
            },
            MediaError::Io {
                action: "cannot open",
                path: "in.mkv".into(),
                source: io(),
            },
            MediaError::Parse {
                tool: "ffprobe",
                detail: "garbage".into(),
            },
            MediaError::NoVideo("song.flac".into()),
            MediaError::TruncatedFrame {
                frame: 7,
                got: 10,
                expected: 20,
            },
            MediaError::Unsupported("frames have no pixels".into()),
            MediaError::Cancelled,
            MediaError::Transport(crate::nut::NutError::Invalid("bad header".into())),
            MediaError::TimelineMismatch {
                frame: 3,
                got: 1,
                expected: 2,
            },
            MediaError::EmptyInput("in.mkv".into()),
            MediaError::UnreadableInput {
                path: "in.mkv".into(),
                detail: "moov atom not found".into(),
            },
            MediaError::VideoStreamNotFound {
                path: "in.mkv".into(),
                index: 4,
            },
            MediaError::TimestampDiscontinuity {
                frame: 100,
                at_s: 4.0,
                gap_s: -3.0,
            },
            MediaError::StreamFormatChanges {
                at_s: 2.0,
                detail: "the pixel aspect ratio switches from 16:15 to 64:45".into(),
            },
            MediaError::DolbyVisionNoBaseLayer {
                profile: "5".into(),
            },
            MediaError::UnsupportedColorMatrix {
                matrix: "ycgco-re".into(),
            },
            MediaError::ToolIncomplete {
                tool: "ffmpeg",
                version: "7.1".into(),
                missing: "the bwdif filter".into(),
                needed: "7.1",
            },
            MediaError::ToolMismatch {
                ffmpeg: "7.1".into(),
                ffprobe: "8.0".into(),
            },
            MediaError::OutputKept {
                kept: "out.kinolift-unfinished.mkv".into(),
                reason: "a file appeared at the output".into(),
            },
            MediaError::SegmentInvalid {
                path: "seg-3.nut".into(),
                detail: "holds no video".into(),
            },
            MediaError::DiskFull {
                path: Some("out.mkv".into()),
                written: Some(12_345_678),
                said: "No space left on device".into(),
            },
            MediaError::ToolUnusable {
                tool: "ffmpeg",
                path: "/opt/ffmpeg/bin/ffmpeg".into(),
                detail: "exit code 1; it printed nothing".into(),
            },
        ]
    }

    /// The engine and the CLI pick their handling and their advice by code,
    /// so one code means one condition, and every error a job can end with
    /// tells the user what to do. Only a stop the user asked for has
    /// nothing to add. The one condition with two variants is a file that
    /// cannot be read as video: an empty one has its own advice.
    #[test]
    fn every_error_a_job_can_return_has_advice() {
        let all = one_of_each();
        let mut seen = [false; VARIANTS];
        for e in &all {
            seen[variant(e)] = true;
            let code = e.code();
            assert!(
                !code.is_empty() && code.chars().all(|c| c.is_ascii_lowercase() || c == '_'),
                "{code}"
            );
            if matches!(e, MediaError::Cancelled) {
                assert_eq!(e.hint(), None, "nothing to advise on a stop");
            } else {
                assert!(e.hint().is_some(), "{e:?} has no advice");
            }
        }
        let missing: Vec<usize> = (0..VARIANTS).filter(|&i| !seen[i]).collect();
        assert!(missing.is_empty(), "variants not listed: {missing:?}");

        // One code, one variant, except for the two kinds of unreadable
        // input, which share the code the engine reports for both.
        let mut codes: Vec<&str> = all
            .iter()
            .filter(|e| !matches!(e, MediaError::EmptyInput(_)))
            .map(MediaError::code)
            .collect();
        codes.sort_unstable();
        let before = codes.len();
        codes.dedup();
        assert_eq!(codes.len(), before, "two variants share a code");
    }

    /// Library users and job users see one code for a file that is not a
    /// readable video, whichever way it is unreadable.
    #[test]
    fn unreadable_inputs_share_the_engines_code() {
        let empty = MediaError::EmptyInput("in.mkv".into());
        let unreadable = MediaError::UnreadableInput {
            path: "in.mkv".into(),
            detail: "moov atom not found".into(),
        };
        assert_eq!(empty.code(), "input_unreadable");
        assert_eq!(unreadable.code(), "input_unreadable");
        assert_ne!(
            empty.hint(),
            unreadable.hint(),
            "an empty file has its own advice"
        );
    }

    /// FFmpeg's words for a full disk, on POSIX systems and on Windows,
    /// make a disk-full error that says how much was written.
    #[test]
    fn a_full_disk_is_told_apart_from_other_failures() {
        for said in [
            "Error writing trailer: No space left on device",
            "av_interleaved_write_frame(): There is not enough space on the disk.",
        ] {
            let e = MediaError::tool_failed(
                "ffmpeg",
                "exit code 228".into(),
                format!("[out#0/matroska @ 0x1] Error muxing a packet\n{said}"),
            );
            assert_eq!(e.code(), "output_disk_full", "{e}");
            let e = e.writing(std::path::Path::new("/films/out.mkv"), Some(31_457_280));
            assert_eq!(
                e.to_string(),
                format!(
                    "the disk that holds /films/out.mkv is full: FFmpeg had written 31 MB of it when it stopped ({said})"
                )
            );
        }
        let other =
            MediaError::tool_failed("ffmpeg", "exit code 1".into(), "Invalid argument".into());
        assert_eq!(other.code(), "ffmpeg_failed");
        assert_eq!(size_text(999), "999 B");
        assert_eq!(size_text(1_250_000), "1.3 MB");
        assert_eq!(size_text(77_400_000), "77 MB");
        assert_eq!(size_text(31_457_280), "31 MB");
        assert_eq!(size_text(9_960_000), "10 MB");
        assert_eq!(size_text(2_000_000_000), "2.0 GB");
    }

    #[test]
    fn a_format_change_says_where_and_what() {
        let e = MediaError::StreamFormatChanges {
            at_s: 2.5,
            detail: "the picture size changes from 640×360 to 480×360".into(),
        };
        assert_eq!(
            e.to_string(),
            "the video changes its picture size or format partway through (at about 2.500 s: the picture size changes from 640×360 to 480×360)"
        );
    }
}
