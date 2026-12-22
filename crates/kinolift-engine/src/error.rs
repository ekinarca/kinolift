//! Why a job stopped, with stable codes and advice for the user.

use crate::processor::ProcessorError;
use kinolift_media::MediaError;
use kinolift_proto::{ErrorInfo, JobReport};
use std::path::PathBuf;

/// Why a job stopped.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// FFmpeg, the frame transport or the file system failed.
    #[error(transparent)]
    Media(MediaError),
    /// The job cannot be run as specified.
    #[error("{0}")]
    InvalidJob(String),
    /// The request cannot work as given (an encoder Kinolift does not know,
    /// a codec the container cannot hold), found before any work starts.
    #[error("{message}")]
    InvalidRequest {
        /// Stable code (`unknown_encoder`, `encoder_codec_mismatch`,
        /// `container_codec_mismatch`).
        code: &'static str,
        /// What is wrong.
        message: String,
        /// What would work instead.
        hint: String,
    },
    /// No file has the input's name.
    #[error("{} does not exist", .0.display())]
    InputNotFound(PathBuf),
    /// The input cannot be read as a video: it is empty, incomplete or
    /// damaged, or not a video at all.
    #[error("{} could not be read as a video: {detail}", .path.display())]
    InputUnreadable {
        /// The input.
        path: PathBuf,
        /// What the reader said.
        detail: String,
    },
    /// The output exists and overwriting was not allowed.
    #[error("{} already exists", .0.display())]
    OutputExists(PathBuf),
    /// The output path names the input.
    #[error("the output would replace the input")]
    OutputIsInput,
    /// Another job is writing the same output right now.
    #[error("another Kinolift job is writing {} right now", .0.display())]
    OutputBusy(PathBuf),
    /// The output's folder does not exist.
    #[error("the folder {} does not exist", .0.display())]
    OutputFolderMissing(PathBuf),
    /// The output's folder cannot be written to.
    #[error("cannot write into {}: {source}", .dir.display())]
    OutputNotWritable {
        /// The folder.
        dir: PathBuf,
        /// Why.
        #[source]
        source: std::io::Error,
    },
    /// The folder for temporary files cannot hold the job's working
    /// folder: it is missing, full or read-only, or its drive is gone.
    #[error("cannot create a working folder in {}: {source}", .dir.display())]
    WorkDirUnavailable {
        /// The folder for temporary files.
        dir: PathBuf,
        /// Why.
        #[source]
        source: std::io::Error,
    },
    /// No video encoder works for the request.
    #[error("{0}")]
    NoEncoder(String),
    /// The frame processor could not be prepared (a model failed to load).
    #[error("cannot prepare frame processing: {0}")]
    ProcessorSetup(ProcessorError),
    /// The frame processor failed.
    #[error("frame processing failed: {0}")]
    Processor(ProcessorError),
    /// The output was written but does not match the source. The file is
    /// kept for inspection.
    #[error("the output failed verification: {}", .0.verify.problems.join("; "))]
    VerifyFailed(Box<JobReport>),
    /// The job was cancelled after the output was written in full, while it
    /// was being checked. The file is kept, unchecked.
    #[error("cancelled while checking the output; {} was kept but not checked", .0.output.display())]
    VerifyInterrupted(Box<JobReport>),
    /// The output was written in full but could not be put in place (a
    /// file appeared at the output, the move failed, or FFmpeg's close
    /// failed after every frame was written). Nothing was deleted: the
    /// video is kept under the name in the report, unchecked, and the
    /// message says why.
    #[error("{reason}")]
    OutputKept {
        /// The job's report, for the file as it was kept.
        report: Box<JobReport>,
        /// Why the video was not put in place.
        reason: String,
    },
    /// The job was cancelled.
    #[error("cancelled")]
    Cancelled,
    /// A bug: a worker thread panicked or an invariant broke.
    #[error("internal error: {0}")]
    Internal(String),
}

impl From<MediaError> for EngineError {
    /// Media errors as the engine reports them. A file that is empty or not
    /// a readable video is [`EngineError::InputUnreadable`] whichever step
    /// found it (the probe, the scan, or reading back the output), with
    /// FFmpeg's reason condensed as for the probe. An ffprobe or FFmpeg run
    /// killed by the same stop signal as the job ends up here too, so it
    /// must stay an error that a cancelled job reports as a cancel.
    fn from(e: MediaError) -> Self {
        match e {
            MediaError::Cancelled => EngineError::Cancelled,
            MediaError::UnreadableInput { path, detail } => EngineError::InputUnreadable {
                detail: crate::condense_stderr(&detail, &path).unwrap_or(detail),
                path,
            },
            MediaError::EmptyInput(path) => EngineError::InputUnreadable {
                path,
                detail: "the file is empty".into(),
            },
            other => EngineError::Media(other),
        }
    }
}

impl From<ProcessorError> for EngineError {
    fn from(e: ProcessorError) -> Self {
        EngineError::Processor(e)
    }
}

impl EngineError {
    /// Stable code for interfaces and scripts.
    pub fn code(&self) -> &str {
        match self {
            EngineError::Media(e) => e.code(),
            EngineError::InvalidJob(_) => "invalid_job",
            EngineError::InvalidRequest { code, .. } => code,
            EngineError::InputNotFound(_) => "input_not_found",
            EngineError::InputUnreadable { .. } => "input_unreadable",
            EngineError::OutputExists(_) => "output_exists",
            EngineError::OutputIsInput => "output_is_input",
            EngineError::OutputBusy(_) => "output_busy",
            EngineError::OutputFolderMissing(_) => "output_folder_missing",
            EngineError::OutputNotWritable { .. } => "output_not_writable",
            EngineError::WorkDirUnavailable { .. } => "work_dir_unavailable",
            EngineError::NoEncoder(_) => "no_encoder",
            EngineError::Processor(e) | EngineError::ProcessorSetup(e) => &e.code,
            EngineError::VerifyFailed(_) => "verify_failed",
            EngineError::OutputKept { .. } => "output_kept",
            EngineError::VerifyInterrupted(_) | EngineError::Cancelled => "cancelled",
            EngineError::Internal(_) => "internal_error",
        }
    }

    /// What the user can do about it. The advice names no command-line
    /// options, since the desktop app shows it too; the CLI adds its own.
    pub fn hint(&self) -> Option<String> {
        let text = match self {
            EngineError::Media(MediaError::Io {
                action: "cannot open",
                ..
            }) => "Check the path, and that you may read the file.",
            // The media layer advises on everything else it reports.
            EngineError::Media(e) => return e.hint().map(str::to_string),
            EngineError::InvalidRequest { hint, .. } => return Some(hint.clone()),
            EngineError::InputNotFound(_) => {
                "Check the name and the folder: a relative path starts at the folder Kinolift runs in."
            }
            EngineError::InputUnreadable { .. } => {
                "Kinolift could not read this file as a video. It may be incomplete (still downloading or recording) or damaged; try playing it in a video player."
            }
            EngineError::OutputExists(_) => "Choose another output name, or allow overwriting.",
            EngineError::OutputIsInput => {
                "Write the result to a new file; the source is never modified."
            }
            EngineError::OutputBusy(_) => {
                "Wait for the other job to finish, or choose another output name."
            }
            EngineError::OutputFolderMissing(_) => {
                "Create the folder, or choose another output path."
            }
            EngineError::OutputNotWritable { .. } => {
                "Choose an output folder you can write to (not a read-only disk or share)."
            }
            EngineError::WorkDirUnavailable { .. } => {
                "Kinolift needs a writable folder with free space for temporary files: free space in the folder named, or set TMPDIR (TMP or TEMP on Windows) to another folder."
            }
            EngineError::NoEncoder(_) => {
                "Leave the encoder to Kinolift, or choose another encoder, codec or output container."
            }
            EngineError::VerifyFailed(_) => {
                "The file was kept so you can inspect it. Please report this together with the source's details."
            }
            EngineError::VerifyInterrupted(_) => {
                "The file was written in full; only the final check was skipped. Run the job again to get a checked result."
            }
            EngineError::OutputKept { .. } => {
                "Nothing was deleted: the finished video is kept under the name shown; the message says why it was not put in place."
            }
            EngineError::Internal(_) => "This is a bug in Kinolift. Please report it.",
            EngineError::Processor(e) | EngineError::ProcessorSetup(e) => {
                return e
                    .hint
                    .clone()
                    .or_else(|| processor_advice(&e.code).map(str::to_string));
            }
            _ => return None,
        };
        Some(text.to_string())
    }

    /// The output that was written and kept although the job did not
    /// succeed, with its measurements.
    pub fn kept_report(&self) -> Option<&JobReport> {
        match self {
            EngineError::VerifyFailed(r)
            | EngineError::VerifyInterrupted(r)
            | EngineError::OutputKept { report: r, .. } => Some(r),
            _ => None,
        }
    }

    /// Whether this error is what a cancellation typically causes on its
    /// way: FFmpeg or ffprobe killed by the same stop signal (a service
    /// manager sends it to every process of the service), a test encode cut
    /// short, a processor stopped mid-frame. Such an error is reported as [`EngineError::Cancelled`]
    /// when the job was cancelled. Errors that describe the request or a
    /// kept output keep their own identity.
    pub(crate) fn may_follow_cancel(&self) -> bool {
        matches!(
            self,
            EngineError::Media(
                MediaError::ToolFailed { .. }
                    | MediaError::Transport(_)
                    | MediaError::TruncatedFrame { .. }
                    | MediaError::Parse { .. }
                    | MediaError::Io { .. }
                    | MediaError::TimelineMismatch { .. }
            ) | EngineError::InputUnreadable { .. }
                | EngineError::NoEncoder(_)
                | EngineError::Processor(_)
                | EngineError::ProcessorSetup(_)
        )
    }

    /// The error as a protocol message, with the kept output's report when
    /// there is one.
    pub fn info(&self) -> ErrorInfo {
        ErrorInfo {
            code: self.code().to_string(),
            message: self.to_string(),
            hint: self.hint(),
            report: self.kept_report().cloned().map(Box::new),
        }
    }
}

/// The advice every processor error with `code` gets, unless the processor
/// gave its own ([`ProcessorError::hint`]); `None` for a code without any.
pub fn processor_advice(code: &str) -> Option<&'static str> {
    Some(match code {
        "out_of_memory" => {
            "Try smaller tiles or a lighter model, or close other programs that use the graphics card."
        }
        "does_not_fit" => {
            "The model does not fit in the graphics card's memory even with the smallest tiles. Choose a lighter model, close other programs that use the graphics card, or run on the CPU."
        }
        "device_lost" => {
            "The graphics driver reset, also after Kinolift restarted the work on it. Update the driver, use smaller tiles, or run on the CPU."
        }
        "internal_error" => "This is a bug in Kinolift. Please report it.",
        "vulkan_unavailable" => {
            "No working Vulkan driver was found. Install your graphics card's current driver, or run on the CPU."
        }
        "bad_model" => {
            "The model's files are damaged or do not match its description. Reinstall the model."
        }
        "model_not_found" => "Check the model's name, or install it.",
        "invalid_request" => "Check the device and tile settings.",
        "inference_failed" => "Try another device or smaller tiles.",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A processor's advice for this very failure comes first; without it,
    /// the error gets the advice for its code.
    #[test]
    fn a_processors_own_advice_comes_first() {
        let general =
            EngineError::ProcessorSetup(ProcessorError::new("vulkan_unavailable", "no GPU"));
        assert_eq!(
            general.hint().as_deref(),
            processor_advice("vulkan_unavailable")
        );
        let own = EngineError::Processor(
            ProcessorError::new("vulkan_unavailable", "no GPU").with_hint("Fix the driver path."),
        );
        assert_eq!(own.hint().as_deref(), Some("Fix the driver path."));
        assert_eq!(own.info().hint.as_deref(), Some("Fix the driver path."));
    }

    #[test]
    fn every_error_has_a_snake_case_code() {
        assert_eq!(EngineError::InvalidJob("x".into()).code(), "invalid_job");
        assert_eq!(EngineError::Cancelled.code(), "cancelled");
        assert_eq!(EngineError::Cancelled.hint(), None, "nothing to advise");
        let errors = [
            EngineError::InputUnreadable {
                path: "a.mp4".into(),
                detail: "moov atom not found".into(),
            },
            EngineError::OutputBusy("o.mkv".into()),
            EngineError::OutputFolderMissing("d".into()),
            EngineError::WorkDirUnavailable {
                dir: "t".into(),
                source: std::io::Error::from(std::io::ErrorKind::NotFound),
            },
            EngineError::OutputNotWritable {
                dir: "d".into(),
                source: std::io::Error::from(std::io::ErrorKind::PermissionDenied),
            },
        ];
        for e in &errors {
            let code = e.code();
            assert!(
                !code.is_empty() && code.chars().all(|c| c.is_ascii_lowercase() || c == '_'),
                "{code}"
            );
            assert!(e.hint().is_some(), "{e:?} has advice");
        }
    }

    /// The media layer's advice reaches the user for every error it
    /// reports, such as the remux command for timestamps that jump.
    #[test]
    fn media_errors_keep_their_advice() {
        let jump = EngineError::Media(MediaError::TimestampDiscontinuity {
            frame: 120,
            at_s: 4.8,
            gap_s: 3600.0,
        });
        let hint = jump.hint().expect("advice");
        assert!(hint.contains("ffmpeg -i"), "{hint}");
        let missing = EngineError::Media(MediaError::ToolNotFound {
            tool: "ffmpeg",
            searched: "the PATH".into(),
        });
        let hint = missing.hint().expect("advice");
        assert!(hint.contains("does not include FFmpeg"), "{hint}");
        // The engine's own words where it has them.
        let unopened = EngineError::Media(MediaError::Io {
            action: "cannot open",
            path: "a.mp4".into(),
            source: std::io::Error::from(std::io::ErrorKind::NotFound),
        });
        assert_eq!(
            unopened.hint().as_deref(),
            Some("Check the path, and that you may read the file.")
        );
        assert_eq!(EngineError::Media(MediaError::Cancelled).hint(), None);
    }

    #[test]
    fn processor_errors_have_advice_by_code() {
        for code in [
            "out_of_memory",
            "does_not_fit",
            "device_lost",
            "vulkan_unavailable",
            "bad_model",
            "model_not_found",
            "invalid_request",
            "inference_failed",
            "internal_error",
        ] {
            let e = EngineError::Processor(ProcessorError::new(code, "x"));
            assert!(e.hint().is_some(), "{code}");
        }
        let lost = EngineError::Processor(ProcessorError::new("device_lost", "x"));
        assert!(lost.hint().unwrap().contains("smaller tiles"));
    }

    /// A video kept under another name is the job's result in all but
    /// its place: its report goes with the error, and a stop never causes
    /// it.
    #[test]
    fn a_kept_output_carries_its_report() {
        let report = JobReport {
            output: "out.kinolift-unfinished.mkv".into(),
            size_bytes: 10,
            frames: 1,
            elapsed_s: 1.0,
            render_s: 1.0,
            flush_s: 0.0,
            steady_fps: None,
            source_duration_s: None,
            output_duration_s: None,
            encoder: "ffv1".into(),
            verify: kinolift_proto::VerifySummary {
                ok: false,
                frames: 0,
                expected_frames: 1,
                max_pts_error_ms: f64::NAN,
                tolerance_ms: f64::NAN,
                problems: vec!["a file appeared at out.mkv".into()],
                incomplete: Vec::new(),
                decoded_frames: None,
            },
        };
        let e = EngineError::OutputKept {
            report: Box::new(report),
            reason: "a file appeared at out.mkv".into(),
        };
        assert_eq!(e.code(), "output_kept");
        assert_eq!(e.to_string(), "a file appeared at out.mkv");
        assert!(
            e.hint()
                .is_some_and(|h| h.starts_with("Nothing was deleted"))
        );
        let info = e.info();
        assert_eq!(
            info.report.map(|r| r.output),
            Some("out.kinolift-unfinished.mkv".into())
        );
        assert!(!e.may_follow_cancel());
    }

    #[test]
    fn only_knock_on_failures_turn_into_cancelled() {
        let killed = EngineError::Media(MediaError::ToolFailed {
            tool: "ffprobe".into(),
            status: "killed by a signal".into(),
            stderr: String::new(),
        });
        assert!(killed.may_follow_cancel());
        assert!(!EngineError::OutputExists("o.mkv".into()).may_follow_cancel());
        assert!(!EngineError::Internal("bug".into()).may_follow_cancel());
    }

    /// kinolift-media and jobs name a file that is not a readable video with
    /// one code, `input_unreadable`, whether it is empty or damaged. Jobs
    /// remove FFmpeg's prefixes and the repeated path from the reason, and
    /// an ffprobe killed by the job's own stop signal (which ends up as
    /// such an error) still counts as a knock-on of the cancel.
    #[test]
    fn media_reports_of_unreadable_files_keep_the_engine_code() {
        let path = std::path::Path::new("/films/notes.mp4");
        let unreadable = EngineError::from(MediaError::UnreadableInput {
            path: path.into(),
            detail: "/films/notes.mp4: Invalid data found when processing input".into(),
        });
        let media_unreadable = MediaError::UnreadableInput {
            path: path.into(),
            detail: "x".into(),
        };
        let media_empty = MediaError::EmptyInput(path.into());
        assert_eq!(media_unreadable.code(), unreadable.code(), "one code");
        assert_eq!(unreadable.code(), "input_unreadable");
        assert!(
            matches!(&unreadable, EngineError::InputUnreadable { detail, .. }
                if detail == "Invalid data found when processing input"),
            "{unreadable:?}"
        );
        assert!(unreadable.hint().is_some_and(|h| h.contains("incomplete")));
        assert!(unreadable.may_follow_cancel());

        let prefixed = EngineError::from(MediaError::UnreadableInput {
            path: path.into(),
            detail: "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x7f8a] moov atom not found".into(),
        });
        assert!(!prefixed.to_string().contains(" @ 0x"), "{prefixed}");

        let empty = EngineError::from(MediaError::EmptyInput(path.into()));
        assert_eq!(media_empty.code(), empty.code(), "one code");
        assert_eq!(empty.code(), "input_unreadable");
        assert!(empty.to_string().ends_with("the file is empty"), "{empty}");
    }
}
