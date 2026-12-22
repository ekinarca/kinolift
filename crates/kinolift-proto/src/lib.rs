//! Messages shared by everything that drives or watches a Kinolift job: the
//! engine emits them, the CLI prints them as NDJSON, the MCP server keeps
//! them in its jobs' state, and the planned desktop app will forward them.
//!
//! The types are plain data with no dependencies beyond `serde`, so they can
//! be mirrored in TypeScript and kept stable. Adding a field, an event or a
//! [`Stage`] is compatible; renaming or removing one bumps
//! [`PROTOCOL_VERSION`].
//!
//! # Reading a stream
//!
//! A stream of events (the CLI's `run --json`) starts with
//! [`Event::Hello`], which carries [`PROTOCOL_VERSION`] and the Kinolift
//! version, and ends with [`Event::Done`] or [`Event::Failed`]. Readers must
//! skip events and fields they do not know, and accept stage names they do
//! not know: a newer Kinolift may send them. In Rust, an unknown event
//! deserialises as [`Event::Unknown`], an unknown stage as
//! [`Stage::Unknown`], and unknown fields are ignored.
//!
//! Paths are sent as text; a path that is not valid Unicode has its invalid
//! bytes replaced with U+FFFD, so a line is always valid JSON. Numbers that
//! are not finite (which Kinolift never produces on purpose) are sent as
//! `null`.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Version of the event format. Consumers should ignore events and fields
/// they do not know.
///
/// [`Stage::Mux`] joined the stages within version 1: no Kinolift release
/// had sent version 1 before it, and from it on a reader takes a stage it
/// does not know as [`Stage::Unknown`], so a new stage needs no new
/// version.
pub const PROTOCOL_VERSION: u32 = 1;

/// The steps of a job, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Reading the container and streams.
    Probe,
    /// Loading the model onto its device.
    Prepare,
    /// Sampling the picture structure (interlaced, telecined, progressive).
    Scan,
    /// Decoding the whole stream once to record every frame's timestamp.
    Analyze,
    /// Picking and test-driving a video encoder.
    Encoder,
    /// Decoding, restoring and encoding, in segments that a stopped job
    /// resumes from.
    Render,
    /// Joining the rendered segments into the output file, with the
    /// source's audio, subtitles, chapters and metadata.
    Mux,
    /// Checking the output against the source.
    Verify,
    /// A stage this version does not know (sent by a newer Kinolift).
    /// Never sent; readers show it without a name of its own.
    #[serde(other)]
    Unknown,
}

impl Stage {
    /// A short label for people.
    pub fn label(self) -> &'static str {
        match self {
            Stage::Probe => "Reading",
            Stage::Prepare => "Loading model",
            Stage::Scan => "Checking interlacing",
            Stage::Analyze => "Analysing",
            Stage::Encoder => "Choosing encoder",
            Stage::Render => "Rendering",
            Stage::Mux => "Assembling",
            Stage::Verify => "Verifying",
            Stage::Unknown => "Working",
        }
    }
}

/// How much a finding matters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// Good to know; handled automatically.
    Info,
    /// Handled automatically, but changes what the user gets.
    Notice,
    /// Needs the user's attention.
    Warning,
}

/// Something about the input or the job that the user should know.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Finding {
    /// Stable code; interfaces key icons and help pages on it.
    pub code: String,
    /// How much it matters.
    pub severity: Severity,
    /// One sentence for people.
    pub message: String,
}

/// The first event of a stream: who is talking, and in which format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hello {
    /// The event format, [`PROTOCOL_VERSION`] for this crate. A reader that
    /// knows an older version can still read the stream (changes within a
    /// version only add events and fields); a reader that sees a larger
    /// number than it knows may refuse the stream.
    pub protocol: u32,
    /// The Kinolift version sending the stream (`0.1.0`).
    pub kinolift: String,
}

impl Hello {
    /// A greeting for this protocol version from Kinolift `version`.
    pub fn new(version: impl Into<String>) -> Self {
        Self {
            protocol: PROTOCOL_VERSION,
            kinolift: version.into(),
        }
    }
}

/// The source as the user would describe it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceSummary {
    /// Input file.
    #[serde(serialize_with = "path_text")]
    pub path: PathBuf,
    /// Size in bytes.
    pub size_bytes: u64,
    /// Container format (FFmpeg's name).
    pub container: String,
    /// Video codec.
    pub codec: String,
    /// Coded width.
    pub width: u32,
    /// Coded height.
    pub height: u32,
    /// Width shown after rotation and pixel aspect ratio.
    pub display_width: u32,
    /// Height shown after rotation.
    pub display_height: u32,
    /// Bits per sample.
    pub bit_depth: u8,
    /// Average frame rate.
    pub frame_rate: Option<f64>,
    /// Duration in seconds.
    pub duration_s: Option<f64>,
    /// Whether the picture is HDR (PQ or HLG).
    pub hdr: bool,
    /// Audio streams.
    pub audio_streams: usize,
    /// Subtitle streams.
    pub subtitle_streams: usize,
}

/// What the job is about to do, decided before rendering starts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderPlan {
    /// Final output file.
    #[serde(serialize_with = "path_text")]
    pub output: PathBuf,
    /// Output container (`matroska`, `mp4`, `mov`).
    pub container: String,
    /// FFmpeg encoder name.
    pub encoder: String,
    /// Codec family (`hevc`, `h264`, `av1`, `prores`, `ffv1`).
    pub codec: String,
    /// Whether the encoder runs on a GPU or media engine.
    pub hardware_encoder: bool,
    /// Bits per sample written.
    pub bit_depth: u8,
    /// What processes each frame.
    pub processor: String,
    /// Frames to render.
    pub frames: u64,
    /// Average output frame rate.
    pub frame_rate: Option<f64>,
    /// Frame size entering the processor.
    pub input_width: u32,
    /// Frame size entering the processor.
    pub input_height: u32,
    /// Frame size written.
    pub output_width: u32,
    /// Frame size written.
    pub output_height: u32,
    /// Deinterlacing applied, if any (`bwdif` settings).
    pub deinterlace: Option<String>,
    /// One line per audio stream: copied, or converted to what (losslessly,
    /// or at what bit rate).
    pub audio: Vec<String>,
    /// One line per subtitle stream.
    pub subtitles: Vec<String>,
    /// Streams that cannot be carried into this container, with the reason.
    pub dropped: Vec<String>,
}

/// Progress through a stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgressInfo {
    /// The stage.
    pub stage: Stage,
    /// Frames done.
    pub done: u64,
    /// Frames in total, when known.
    pub total: Option<u64>,
    /// Recent speed in frames per second.
    pub rate: Option<f64>,
    /// Estimated seconds left in this stage.
    pub eta_s: Option<f64>,
}

/// The result of checking the output against the source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifySummary {
    /// Whether every check passed.
    pub ok: bool,
    /// Video frames in the output.
    pub frames: u64,
    /// Video frames the source timeline has.
    pub expected_frames: u64,
    /// Largest timestamp difference against the source, in milliseconds
    /// (`null` when it could not be measured).
    #[serde(with = "lenient_f64")]
    pub max_pts_error_ms: f64,
    /// Allowed timestamp difference, in milliseconds.
    #[serde(with = "lenient_f64")]
    pub tolerance_ms: f64,
    /// What is wrong, if anything.
    pub problems: Vec<String>,
    /// Checks that could not run to the end, and why (this FFmpeg has no
    /// decoder for a stream, the decode stalled). They do not fail the
    /// output, which is checked but not fully verified. Absent from (and
    /// empty for) reports written by earlier versions.
    #[serde(default)]
    pub incomplete: Vec<String>,
    /// Video frames that decoded when the output was decoded in full;
    /// `None` when it was not.
    #[serde(default)]
    pub decoded_frames: Option<u64>,
}

/// A finished job.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobReport {
    /// Output file.
    #[serde(serialize_with = "path_text")]
    pub output: PathBuf,
    /// Size of the output in bytes.
    pub size_bytes: u64,
    /// Frames rendered.
    pub frames: u64,
    /// Wall-clock seconds for the whole job.
    #[serde(with = "lenient_f64")]
    pub elapsed_s: f64,
    /// Wall-clock seconds from the start of rendering until the encoder
    /// accepted the last frame. The encoder's final flush is not included;
    /// it is [`JobReport::flush_s`].
    #[serde(with = "lenient_f64")]
    pub render_s: f64,
    /// Wall-clock seconds the encoder took to finish after the last frame
    /// (flushing its look-ahead, writing the index, moving the file into
    /// place).
    #[serde(default, with = "lenient_f64")]
    pub flush_s: f64,
    /// Frames per second from the first frame written to the last, which
    /// leaves out start-up (model warm-up, the decoder's first seek) and the
    /// final flush. `None` for fewer than two frames.
    #[serde(default)]
    pub steady_fps: Option<f64>,
    /// How long the source says its video is, in seconds, when it says:
    /// the video stream's own length, or the file's when nothing else in
    /// the file accounts for it. `None` when the source does not say, and
    /// when the file's length is an audio or other stream's that runs on
    /// past the video.
    #[serde(default)]
    pub source_duration_s: Option<f64>,
    /// How long the output's video is, in seconds: the decodable part of the
    /// source.
    #[serde(default)]
    pub output_duration_s: Option<f64>,
    /// Encoder used.
    pub encoder: String,
    /// Output verification.
    pub verify: VerifySummary,
}

/// Why a job stopped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ErrorInfo {
    /// Stable code (`output_exists`, `ffmpeg_failed`, `cancelled`, ...).
    pub code: String,
    /// What happened, for people.
    pub message: String,
    /// What the user can do about it, when there is something.
    pub hint: Option<String>,
    /// When an output file was written and kept although the job did not
    /// succeed (verification failed, or was interrupted), what it is and how
    /// it measured. Absent when nothing was kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report: Option<Box<JobReport>>,
}

/// One thing that happened during a job. Serialized with an `event` tag:
/// `{"event":"progress","stage":"render","done":120,...}`.
///
/// New kinds of events will be added; a reader matches the ones it knows
/// and skips the rest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
#[non_exhaustive]
pub enum Event {
    /// The stream starts: protocol and Kinolift versions. Sent by the stream
    /// writer (the CLI), not by the engine.
    Hello(Hello),
    /// A stage started.
    Stage {
        /// The stage.
        stage: Stage,
    },
    /// The source was read.
    Source(SourceSummary),
    /// Something the user should know.
    Finding(Finding),
    /// The render plan is fixed.
    Plan(RenderPlan),
    /// Progress through the current stage.
    Progress(ProgressInfo),
    /// The job finished and the output passed verification.
    Done(JobReport),
    /// The job stopped.
    Failed(ErrorInfo),
    /// An event this version does not know (sent by a newer Kinolift).
    /// Never sent; readers skip it.
    #[serde(other)]
    Unknown,
}

impl Event {
    /// The first event of a stream, from Kinolift `version`.
    pub fn hello(version: impl Into<String>) -> Self {
        Event::Hello(Hello::new(version))
    }

    /// Whether this event ends a job's stream.
    pub fn is_final(&self) -> bool {
        matches!(self, Event::Done(_) | Event::Failed(_))
    }
}

/// Serialise a path as text, replacing bytes that are not valid Unicode,
/// so that serialisation cannot fail half-way through a line.
fn path_text<S: serde::Serializer>(path: &Path, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&path.to_string_lossy())
}

/// An `f64` sent as `null` when it is not finite (JSON has no NaN or
/// infinity) and read back from `null` as NaN, so the round trip never
/// fails.
mod lenient_f64 {
    use serde::{Deserialize, Deserializer, Serializer};

    #[allow(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde's `with` calls this with a reference"
    )]
    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        if value.is_finite() {
            serializer.serialize_f64(*value)
        } else {
            serializer.serialize_none()
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        Ok(Option::<f64>::deserialize(deserializer)?.unwrap_or(f64::NAN))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report() -> JobReport {
        JobReport {
            output: PathBuf::from("out.mkv"),
            size_bytes: 10,
            frames: 2,
            elapsed_s: 1.5,
            render_s: 1.0,
            flush_s: 0.25,
            steady_fps: Some(30.0),
            source_duration_s: Some(2.0),
            output_duration_s: Some(2.0),
            encoder: "ffv1".into(),
            verify: VerifySummary {
                ok: true,
                frames: 2,
                expected_frames: 2,
                max_pts_error_ms: 0.0,
                tolerance_ms: 1.0,
                problems: Vec::new(),
                incomplete: Vec::new(),
                decoded_frames: Some(2),
            },
        }
    }

    #[test]
    fn events_serialize_flat_with_a_tag() {
        let e = Event::Progress(ProgressInfo {
            stage: Stage::Render,
            done: 120,
            total: Some(300),
            rate: Some(24.5),
            eta_s: Some(7.3),
        });
        let json = serde_json::to_string(&e).unwrap();
        assert_eq!(
            json,
            r#"{"event":"progress","stage":"render","done":120,"total":300,"rate":24.5,"eta_s":7.3}"#
        );
        assert_eq!(serde_json::from_str::<Event>(&json).unwrap(), e);
        let stage = serde_json::to_string(&Event::Stage {
            stage: Stage::Verify,
        })
        .unwrap();
        assert_eq!(stage, r#"{"event":"stage","stage":"verify"}"#);
    }

    #[test]
    fn a_stream_starts_with_the_versions() {
        let json = serde_json::to_string(&Event::hello("0.1.0")).unwrap();
        assert_eq!(
            json,
            format!(r#"{{"event":"hello","protocol":{PROTOCOL_VERSION},"kinolift":"0.1.0"}}"#)
        );
        assert_eq!(
            serde_json::from_str::<Event>(&json).unwrap(),
            Event::hello("0.1.0")
        );
        assert!(!Event::hello("x").is_final());
    }

    #[test]
    fn unknown_fields_are_ignored() {
        let json =
            r#"{"event":"failed","code":"cancelled","message":"stopped","hint":null,"future":1}"#;
        let Event::Failed(info) = serde_json::from_str(json).unwrap() else {
            panic!()
        };
        assert_eq!(info.code, "cancelled");
        assert_eq!(info.report, None);
    }

    /// A stage added after a reader was written reads as an unknown stage,
    /// not as a broken event; the stages this version knows keep their
    /// names.
    #[test]
    fn unknown_stages_are_readable() {
        let e: Event = serde_json::from_str(r#"{"event":"stage","stage":"denoise"}"#).unwrap();
        assert_eq!(
            e,
            Event::Stage {
                stage: Stage::Unknown
            }
        );
        let p: Event = serde_json::from_str(
            r#"{"event":"progress","stage":"upload","done":1,"total":null,"rate":null,"eta_s":null}"#,
        )
        .unwrap();
        assert!(matches!(
            p,
            Event::Progress(ProgressInfo {
                stage: Stage::Unknown,
                ..
            })
        ));
        let mux = serde_json::to_string(&Event::Stage { stage: Stage::Mux }).unwrap();
        assert_eq!(mux, r#"{"event":"stage","stage":"mux"}"#);
        assert_eq!(Stage::Mux.label(), "Assembling");
        assert_eq!(Stage::Unknown.label(), "Working");
    }

    #[test]
    fn unknown_events_are_skippable() {
        let e: Event = serde_json::from_str(r#"{"event":"chunk_done","chunk":3}"#).unwrap();
        assert_eq!(e, Event::Unknown);
        assert!(!e.is_final());
    }

    #[test]
    fn reports_from_older_versions_still_read() {
        // A done event from before the timing fields existed.
        let json = r#"{"event":"done","output":"o.mkv","size_bytes":1,"frames":1,
            "elapsed_s":1.0,"render_s":0.5,"encoder":"ffv1","verify":{"ok":true,
            "frames":1,"expected_frames":1,"max_pts_error_ms":0.0,"tolerance_ms":1.0,
            "problems":[]}}"#;
        let Event::Done(r) = serde_json::from_str(json).unwrap() else {
            panic!()
        };
        assert!(r.flush_s.abs() < f64::EPSILON);
        assert_eq!((r.steady_fps, r.source_duration_s), (None, None));
        // ... and from before a check could be incomplete.
        assert!(r.verify.incomplete.is_empty());
        assert_eq!(r.verify.decoded_frames, None);
    }

    #[test]
    fn an_incomplete_check_travels_with_the_report() {
        let mut r = report();
        r.verify.incomplete = vec!["the decode stalled".into()];
        let json = serde_json::to_string(&Event::Done(r.clone())).unwrap();
        assert!(
            json.contains(r#""incomplete":["the decode stalled"],"decoded_frames":2"#),
            "{json}"
        );
        assert_eq!(
            serde_json::from_str::<Event>(&json).unwrap(),
            Event::Done(r)
        );
    }

    #[test]
    fn numbers_that_are_not_finite_round_trip_as_null() {
        let mut r = report();
        r.verify.max_pts_error_ms = f64::NAN;
        r.render_s = f64::INFINITY;
        let json = serde_json::to_string(&Event::Done(r)).unwrap();
        assert!(json.contains(r#""max_pts_error_ms":null"#), "{json}");
        assert!(json.contains(r#""render_s":null"#), "{json}");
        let Event::Done(back) = serde_json::from_str(&json).unwrap() else {
            panic!()
        };
        assert!(back.verify.max_pts_error_ms.is_nan() && back.render_s.is_nan());
    }

    #[test]
    fn a_kept_output_travels_with_the_failure() {
        let mut r = report();
        r.verify.ok = false;
        let info = ErrorInfo {
            code: "verify_failed".into(),
            message: "the output failed verification".into(),
            hint: None,
            report: Some(Box::new(r.clone())),
        };
        let json = serde_json::to_string(&Event::Failed(info)).unwrap();
        let Event::Failed(back) = serde_json::from_str(&json).unwrap() else {
            panic!()
        };
        assert_eq!(back.report.as_deref(), Some(&r));
        // Without a kept file the field is left out entirely.
        let plain = ErrorInfo {
            code: "cancelled".into(),
            message: "cancelled".into(),
            hint: None,
            report: None,
        };
        assert!(!serde_json::to_string(&plain).unwrap().contains("report"));
    }

    #[cfg(unix)]
    #[test]
    fn paths_that_are_not_unicode_still_make_valid_json() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        let mut r = report();
        r.output = PathBuf::from(OsStr::from_bytes(b"caf\xe9.mkv"));
        let json = serde_json::to_string(&Event::Done(r)).unwrap();
        let back: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(back["output"], "caf\u{fffd}.mkv");
    }

    #[test]
    fn severities_order_by_importance() {
        assert!(Severity::Warning > Severity::Notice && Severity::Notice > Severity::Info);
    }
}
