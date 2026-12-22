//! Resumable jobs: the job folder next to the output, what it records, and
//! when it is reused.
//!
//! Every job renders its video in segments of about ten seconds, each a
//! file of its own, and joins them into the output at the end. A job keeps
//! them in a hidden folder next to the output, `.<output name>.kinolift/`,
//! with a record of what the job is and how far it got. A job that stops,
//! however it stops (a stop request, a failure, a crash, `kill -9`, a
//! power cut), leaves that folder behind, and the same job run again picks
//! up from its first unfinished segment.
//!
//! The folder holds only these files, and nothing else is ever removed
//! from it:
//!
//! - `job.json`: the record ([`Record`]): the job's identity, its segment
//!   plan and which segments are done. Written whole to `job.json.tmp`,
//!   flushed to the disk and renamed over the old record, so a crash leaves
//!   the old record or the new one, never half of one.
//! - `timeline.json`: the analysis ([`StoredAnalysis`]): every frame's
//!   timestamp and the deinterlacing decision, so a resumed job skips the
//!   scan and the analysis, which read the whole source.
//! - `seg-00000.nut`, `seg-00001.nut`, …: the finished segments, video only.
//!   A segment is written under an unfinished name of this run's own,
//!   `seg-00000.<run>.partial.nut`, and renamed once its encoder has
//!   finished and the file holds every frame; only then, and after it is
//!   flushed to the disk, does the record call it done, with its size and
//!   modification time. A run never writes another run's unfinished file:
//!   the FFmpeg of a killed run is not killed with it, and may still be
//!   writing one.
//! - `segments.ffconcat`: the list the final join reads, while it runs.
//!
//! A job is the same job when its identity ([`Identity`]) is: the source
//! file (its path, size, modification time and a hash of its first and
//! last mebibyte), the output, the request (codec, encoder, quality,
//! deinterlacing), the processor ([`crate::FrameProcessor::identity`]: the
//! model and its settings, not the device it runs on), the encoder chosen
//! and the video it writes, and the revision of Kinolift's rendering
//! ([`PIPELINE`]). A run whose identity differs from a job with finished
//! segments fails with `job_mismatch` (`job_version_changed` for the
//! revision) before it does any work, and leaves the folder alone; the
//! restart option discards it. A folder with nothing reusable yet (no
//! finished segment) is replaced without asking.
//!
//! The Kinolift and FFmpeg versions are not part of the identity: an update
//! of either (a package manager updates FFmpeg on its own) does not throw a
//! stopped job away. Each segment records the versions that made it; the
//! join refuses segments that do not fit together (other codec settings),
//! and those made with the other tools are then rendered again.
//!
//! A kept segment is trusted on a resume when its size and modification
//! time are still those recorded. Should the joined output then fail its
//! check anyway (a file damaged on the disk without either changing), each
//! segment is decoded, the damaged ones are rendered again by the next run,
//! and the next run of the same job may replace the output that failed.

use crate::error::EngineError;
use crate::{DeinterlaceMode, JobSpec, output};
use kinolift_media::analyze::Deinterlace;
use kinolift_media::color::OutputColor;
use kinolift_media::encode::{Codec, Container, Quality, VideoEncoder};
use kinolift_media::probe::{HdrMetadata, Rational};
use kinolift_media::timeline::Timeline;
use kinolift_media::{FfmpegTools, MediaError};
use kinolift_proto::{Finding, Severity};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::fs::File;
use std::io::{self, Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

/// Version of the files in the job folder. A Kinolift that finds a higher
/// one refuses the job: a newer version started it.
pub(crate) const FORMAT: u32 = 1;

/// The job's record.
pub(crate) const RECORD: &str = "job.json";

/// The job's stored analysis.
pub(crate) const ANALYSIS: &str = "timeline.json";

/// Appended to a file's name while it is written.
const TEMP_SUFFIX: &str = ".tmp";

/// Segments hold about this much of the source.
const SEGMENT_SECONDS: f64 = 10.0;

/// The fewest frames a planned segment holds, so that a fast job does not
/// spend its time starting encoders.
pub(crate) const MIN_SEGMENT_FRAMES: u64 = 48;

/// The most frames a planned segment holds, so that a slow job (a large
/// model on 4K) loses little to a crash.
pub(crate) const MAX_SEGMENT_FRAMES: u64 = 600;

/// The bytes hashed at each end of the source for its fingerprint.
const FINGERPRINT_BYTES: u64 = 1 << 20;

/// The version of this Kinolift.
const KINOLIFT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// The revision of how Kinolift renders a segment from a source: the
/// decoding, the colour conversion and the encoder's filter chain. Bump it
/// with any change that makes a segment's pixels or bitstream differ from
/// what the version before made of the same frames, so that a job stopped
/// by an older Kinolift is not finished with segments that do not match.
/// Releases that leave rendering alone keep it, and resume older jobs.
pub(crate) const PIPELINE: u32 = 1;

/// What makes a job the job it is (see the module documentation). Built in
/// stages as the job learns it: the request and the source before any
/// work, the processor once it is prepared, the video once the encoder is
/// chosen.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Identity {
    /// The revision of Kinolift's rendering ([`PIPELINE`]).
    #[serde(default)]
    pub pipeline: u32,
    /// The source file.
    pub source: Source,
    /// What was asked for.
    pub request: Request,
    /// The processor's identity ([`crate::FrameProcessor::identity`]).
    #[serde(default)]
    pub processor: Option<String>,
    /// The video the job writes.
    #[serde(default)]
    pub video: Option<Video>,
}

/// The source file, as a fingerprint that changes when the file does.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Source {
    /// Canonical path.
    pub path: String,
    /// The video stream restored, when the request names one.
    pub video_stream: Option<u32>,
    /// Size in bytes.
    pub size: u64,
    /// Last modification, in nanoseconds since 1970, when the file system
    /// keeps it.
    pub modified_ns: Option<u64>,
    /// SHA-256 of the first mebibyte, in hex.
    pub head_sha256: String,
    /// SHA-256 of the last mebibyte, in hex.
    pub tail_sha256: String,
}

/// What a job was asked for.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Request {
    /// The output's path.
    pub output: String,
    /// The output's container.
    pub container: Container,
    /// The codec asked for.
    pub codec: Option<Codec>,
    /// The encoder asked for.
    pub encoder: Option<String>,
    /// The quality asked for.
    pub quality: Quality,
    /// Deinterlacing.
    pub deinterlace: DeinterlaceMode,
}

/// The video a job writes: everything that makes its segments fit
/// together.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Video {
    /// The encoder and its settings.
    pub encoder: VideoEncoder,
    /// Frame width.
    pub width: u32,
    /// Frame height.
    pub height: u32,
    /// Pixel aspect ratio.
    pub sar: Rational,
    /// Colour tags and conversion.
    pub color: OutputColor,
    /// Time base of the timestamps.
    pub time_base: Rational,
    /// The frame rate declared.
    pub frame_rate: Option<Rational>,
    /// HDR metadata written.
    pub hdr: Option<HdrMetadata>,
}

impl Identity {
    /// The identity a job's request and source give it, before any work:
    /// the processor and the video are learnt later.
    ///
    /// # Errors
    ///
    /// The source cannot be read.
    pub fn of_request(
        spec: &JobSpec,
        input: &Path,
        output: &Path,
        container: Container,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            pipeline: PIPELINE,
            source: fingerprint(input, spec.video_stream)?,
            request: Request {
                output: output.to_string_lossy().into_owned(),
                container,
                codec: spec.codec,
                encoder: spec.encoder.clone(),
                quality: spec.quality,
                deinterlace: spec.deinterlace,
            },
            processor: None,
            video: None,
        })
    }

    /// SHA-256 of the identity's JSON, in hex: the same identity always
    /// gives the same hash, as its fields are written in a fixed order.
    fn hash(&self) -> String {
        hex(&Sha256::digest(
            serde_json::to_vec(self).unwrap_or_default().as_slice(),
        ))
    }

    /// What the analysis depends on: the tools (`ffmpeg`, this Kinolift),
    /// the source and the deinterlacing request. Two jobs that share it
    /// share an analysis.
    fn analysis_key(&self, ffmpeg: &str) -> String {
        let key = (
            KINOLIFT_VERSION,
            ffmpeg,
            &self.source,
            self.request.deinterlace,
        );
        hex(&Sha256::digest(
            serde_json::to_vec(&key).unwrap_or_default().as_slice(),
        ))
    }

    /// How `self`, an earlier job's identity, differs from `now` in what
    /// both know, for people; empty when it does not.
    /// The revision of rendering is not among them: see
    /// [`version_changed`].
    fn differences(&self, now: &Identity) -> Vec<String> {
        let mut out = Vec::new();
        let (a, b) = (&self.source, &now.source);
        if a.path != b.path {
            out.push(format!("its source was {}", a.path));
        } else if a != b {
            if a.video_stream == b.video_stream {
                out.push("the source file has changed since it was started".into());
            } else {
                out.push(format!(
                    "it restores {}",
                    a.video_stream.map_or_else(
                        || "the video stream Kinolift chose".into(),
                        |s| { format!("video stream {s}") }
                    )
                ));
            }
        }
        let (a, b) = (&self.request, &now.request);
        if a.output != b.output || a.container != b.container {
            out.push(format!("it was started for {}", a.output));
        }
        if a.codec != b.codec {
            out.push(format!(
                "it was started with {}",
                a.codec.map_or_else(
                    || "the codec Kinolift chose".into(),
                    |c| format!("the {} codec", crate::select::codec_label(c))
                )
            ));
        }
        if a.encoder != b.encoder {
            out.push(format!(
                "it was started with {}",
                a.encoder.as_deref().map_or_else(
                    || "the encoder Kinolift chose".into(),
                    |e| format!("the encoder {e}")
                )
            ));
        }
        if a.quality != b.quality {
            out.push(format!(
                "it was started at {} quality",
                quality_name(a.quality)
            ));
        }
        if a.deinterlace != b.deinterlace {
            out.push(match a.deinterlace {
                DeinterlaceMode::Auto => "it was started with deinterlacing on".into(),
                DeinterlaceMode::Off => "it was started with deinterlacing off".into(),
            });
        }
        if let (Some(a), Some(b)) = (&self.processor, &now.processor)
            && a != b
        {
            out.push(format!("it restores with {a}, this run with {b}"));
        }
        if let (Some(a), Some(b)) = (&self.video, &now.video)
            && a != b
        {
            out.push(if a.encoder.name == b.encoder.name {
                format!(
                    "its video is {}×{} from {} with other settings",
                    a.width, a.height, a.encoder.name
                )
            } else {
                format!(
                    "its video is encoded by {}, this run's by {}",
                    a.encoder.name, b.encoder.name
                )
            });
        }
        out
    }
}

/// The quality's name, as requests spell it.
fn quality_name(q: Quality) -> String {
    serde_json::to_value(q)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| format!("{q:?}").to_lowercase())
}

/// A job's record, `job.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Record {
    /// [`FORMAT`] when written.
    pub format: u32,
    /// The Kinolift that wrote it.
    pub kinolift_version: String,
    /// The FFmpeg of the run that wrote it.
    #[serde(default)]
    pub ffmpeg_version: String,
    /// What the job is.
    pub identity: Identity,
    /// [`Identity::hash`] of `identity`.
    pub identity_hash: String,
    /// The segment plan, fixed when the job first renders, in order.
    #[serde(default)]
    pub segments: Vec<SegmentRecord>,
    /// The joined output, recorded just before it takes the output's name:
    /// a job found with an output of this size and time has finished, and
    /// only its folder was left.
    #[serde(default)]
    pub muxed: Option<Stamp>,
    /// The joined output that failed its check, as it was left at the
    /// output: the next run of the same job may replace it.
    #[serde(default)]
    pub rejected: Option<Stamp>,
}

/// One segment of a job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SegmentRecord {
    /// Its first frame, as an index into the timeline.
    pub start: u64,
    /// How many frames it holds.
    pub frames: u64,
    /// Its file's name in the job folder.
    pub file: String,
    /// Whether it is finished, stored and flushed to the disk.
    pub done: bool,
    /// Its file's size, once done.
    #[serde(default)]
    pub bytes: Option<u64>,
    /// Its file's modification time, once done, in nanoseconds since 1970.
    #[serde(default)]
    pub modified_ns: Option<u64>,
    /// The encoder that wrote it.
    #[serde(default)]
    pub encoder: Option<String>,
    /// How its frames were processed (the processor's description: model,
    /// device, tile size, precision). It may differ between segments: a
    /// job can be resumed on another device.
    #[serde(default)]
    pub processor: Option<String>,
    /// The FFmpeg version that made it.
    #[serde(default)]
    pub ffmpeg: Option<String>,
    /// The Kinolift version that made it.
    #[serde(default)]
    pub kinolift: Option<String>,
}

impl SegmentRecord {
    /// Whether this run's tools (FFmpeg `ffmpeg`, this Kinolift) made it.
    fn made_with(&self, ffmpeg: &str) -> bool {
        self.ffmpeg.as_deref() == Some(ffmpeg) && self.kinolift.as_deref() == Some(KINOLIFT_VERSION)
    }

    /// Forget that it is done: it is rendered again.
    fn redo(&mut self) {
        self.done = false;
        self.bytes = None;
        self.modified_ns = None;
    }
}

/// A file's size and modification time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Stamp {
    /// Size in bytes.
    pub bytes: u64,
    /// Modification time, nanoseconds since 1970.
    pub modified_ns: Option<u64>,
}

impl Stamp {
    /// The stamp of the file at `path`.
    pub fn of(path: &Path) -> io::Result<Self> {
        let meta = std::fs::metadata(path)?;
        Ok(Self {
            bytes: meta.len(),
            modified_ns: modified_ns(&meta),
        })
    }
}

/// The analysis a job stores, `timeline.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct StoredAnalysis {
    /// [`FORMAT`] when written.
    pub format: u32,
    /// [`Identity::analysis_key`] of the job that made it.
    pub key: String,
    /// How the job deinterlaces.
    pub deinterlace: Option<Deinterlace>,
    /// Every frame's timestamp.
    pub timeline: Timeline,
    /// What the scan and the analysis reported, to report again.
    pub findings: Vec<Finding>,
}

/// How the sentence that ends a stopped job's advice begins, when running
/// the job again picks up the work it kept (the rest says how). Interfaces
/// may put it in their own words: "the same command", "the same task".
pub const RESUME_ADVICE: &str = "Run the same job again";

/// What a stopped job keeps for the next run, for people.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resumable {
    /// The job folder.
    pub dir: PathBuf,
    /// Segments finished.
    pub done_segments: usize,
    /// Segments planned; 0 when the job stopped before planning them.
    pub segments: usize,
    /// Frames in the finished segments.
    pub done_frames: u64,
    /// Frames in the whole job, once planned.
    pub frames: u64,
    /// Bytes the folder holds.
    pub bytes: u64,
    /// After the joined output failed its check: how many segments were
    /// found damaged, and are rendered again by the next run.
    pub damaged: Option<usize>,
}

impl Resumable {
    /// The folder's name, and its size.
    fn folder(&self) -> String {
        let name = self.dir.file_name().map_or_else(
            || self.dir.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        format!("{name} ({})", crate::size_for_people(self.bytes))
    }

    /// What is kept, as a finding.
    pub fn finding(&self) -> Finding {
        let folder = self.folder();
        let discard = "To discard it instead, delete that folder, next to the output.";
        let message = match self.damaged {
            Some(0) => format!(
                "The segments are kept in {folder}, and each of them decodes cleanly: the failure is not theirs. Running the same job again joins and checks them again. {discard}"
            ),
            Some(damaged) => format!(
                "{damaged} of the {} segments kept in {folder} {} damaged; running the same job again renders {} again and replaces the output that failed its check. {discard}",
                self.done_segments + damaged,
                if damaged == 1 { "is" } else { "are" },
                if damaged == 1 { "it" } else { "them" },
            ),
            None if self.segments > 0 && self.done_segments == self.segments => format!(
                "Every segment is rendered and kept in {folder}; running the same job again only joins them into the output. {discard}"
            ),
            None if self.done_segments > 0 => format!(
                "{} of {} segments ({} of {} frames) are rendered and kept in {folder}; running the same job again continues from there. {discard}",
                self.done_segments, self.segments, self.done_frames, self.frames
            ),
            None => format!(
                "The analysis of the source is kept in {folder} for the next run of this job. {discard}"
            ),
        };
        Finding {
            code: "resumable".into(),
            severity: Severity::Notice,
            message,
        }
    }

    /// The sentence that ends a stopped job's advice. It starts with
    /// [`RESUME_ADVICE`] only when running the job again gets past where it
    /// stopped.
    pub fn hint(&self) -> String {
        match self.damaged {
            Some(0) => "The segments are kept; running the same job again only joins and checks them again.".into(),
            Some(damaged) => format!(
                "{RESUME_ADVICE} to render {} again and replace the output that failed its check.",
                if damaged == 1 {
                    "the damaged segment".to_string()
                } else {
                    format!("the {damaged} damaged segments")
                }
            ),
            None if self.segments > 0 && self.done_segments == self.segments => {
                format!("{RESUME_ADVICE} to join the rendered segments; nothing is rendered again.")
            }
            None if self.done_segments > 0 => format!(
                "{RESUME_ADVICE} to resume ({} of {} segments done).",
                self.done_segments, self.segments
            ),
            None => "The analysis of the source is kept for the next run.".into(),
        }
    }
}

/// A job's folder and record while the job runs.
///
/// When it drops without [`Job::complete`], the folder is kept if it holds
/// something a later run can reuse (the analysis or a finished segment),
/// and removed otherwise; what was kept is left in `kept` for the job's
/// final report.
pub(crate) struct Job<'k> {
    /// The job folder.
    dir: PathBuf,
    /// Whether the folder exists.
    exists: bool,
    /// This run's FFmpeg version.
    ffmpeg: String,
    /// This run's mark in the names of its unfinished files.
    run: String,
    /// The record as this run builds it. Behind a lock: the thread that
    /// finishes segments marks them done while the render goes on.
    record: Mutex<Record>,
    /// The record an earlier run left, while it may still be reused.
    previous: Option<Record>,
    /// The analysis an earlier run stored for the same source, if any.
    analysis: Option<StoredAnalysis>,
    /// Whether the folder holds this job's analysis.
    analysis_stored: bool,
    /// After the joined output failed its check: the segments found
    /// damaged.
    damaged: Option<usize>,
    /// Whether the job is complete and its folder removed.
    completed: bool,
    /// Where to leave what a stopped job kept.
    kept: &'k Mutex<Option<Resumable>>,
}

impl std::fmt::Debug for Job<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Job")
            .field("dir", &self.dir)
            .field("exists", &self.exists)
            .finish_non_exhaustive()
    }
}

/// A finished segment's details, for its record.
#[derive(Debug, Clone)]
pub(crate) struct SegmentDone {
    /// Its index in the plan.
    pub index: usize,
    /// The encoder that wrote it.
    pub encoder: String,
    /// How its frames were processed.
    pub processor: String,
}

impl<'k> Job<'k> {
    /// Open the job for `output`, whose identity so far is `identity`,
    /// before any work, with the FFmpeg of version `ffmpeg`: refuse a
    /// folder that is not safely this user's, and a job that differs from
    /// the one the folder holds when that one has finished segments. With
    /// `restart`, discard what the folder holds first.
    ///
    /// # Errors
    ///
    /// `job_folder_unsafe`, `job_mismatch`, `job_version_changed`,
    /// `job_newer`, or the folder cannot be read or cleared.
    pub fn open(
        output: &Path,
        identity: Identity,
        ffmpeg: &str,
        restart: bool,
        kept: &'k Mutex<Option<Resumable>>,
        emit: &mut dyn FnMut(kinolift_proto::Event),
    ) -> Result<Self, EngineError> {
        let dir = output::job_dir_path(output);
        let exists = inspect(&dir)?;
        let mut previous = None;
        let mut analysis = None;
        if exists && restart {
            let done = read_record(&dir)
                .ok()
                .flatten()
                .map_or(0, |r| r.segments.iter().filter(|s| s.done).count());
            clear(&dir).map_err(|e| io_error("cannot clear the job folder", &dir, e))?;
            emit(kinolift_proto::Event::Finding(Finding {
                code: "job_restarted".into(),
                severity: Severity::Info,
                message: if done > 0 {
                    format!(
                        "The unfinished job for this output was discarded with its {done} finished segments; the job starts over."
                    )
                } else {
                    "The unfinished job for this output was discarded; the job starts over.".into()
                },
            }));
        } else if exists {
            match read_record(&dir) {
                Ok(Some(record)) if record.identity.pipeline != identity.pipeline => {
                    if has_work(&record) {
                        return Err(version_changed(output, &record));
                    }
                }
                Ok(Some(record)) => {
                    let differences = record.identity.differences(&identity);
                    if !differences.is_empty() && has_work(&record) {
                        return Err(mismatch(output, &record, &differences));
                    }
                    if differences.is_empty() {
                        previous = Some(record);
                    }
                }
                Ok(None) => {}
                Err(ReadError::Newer(format)) => return Err(newer(output, format)),
                Err(ReadError::Unreadable(why)) => {
                    emit(kinolift_proto::Event::Finding(Finding {
                        code: "job_record_unreadable".into(),
                        severity: Severity::Notice,
                        message: format!(
                            "The record of an unfinished job for this output could not be read ({why}); the job starts over."
                        ),
                    }));
                }
            }
            analysis = read_analysis(&dir).filter(|a| a.key == identity.analysis_key(ffmpeg));
        }
        let record = Record {
            format: FORMAT,
            kinolift_version: KINOLIFT_VERSION.to_string(),
            ffmpeg_version: ffmpeg.to_string(),
            identity_hash: identity.hash(),
            identity,
            segments: Vec::new(),
            muxed: None,
            // The output a failed check left stays this job's to replace.
            rejected: previous.as_ref().and_then(|p| p.rejected),
        };
        Ok(Self {
            dir,
            exists,
            ffmpeg: ffmpeg.to_string(),
            run: run_mark(),
            analysis_stored: analysis.is_some(),
            record: Mutex::new(record),
            previous,
            analysis,
            damaged: None,
            completed: false,
            kept,
        })
    }

    /// The job folder.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The analysis an earlier run of this job stored.
    pub fn stored_analysis(&self) -> Option<&StoredAnalysis> {
        self.analysis.as_ref()
    }

    /// Store the analysis, for a later run of the job to skip it.
    ///
    /// # Errors
    ///
    /// The folder cannot be created, or the file written.
    pub fn store_analysis(
        &mut self,
        deinterlace: Option<Deinterlace>,
        timeline: &Timeline,
        findings: Vec<Finding>,
    ) -> Result<(), EngineError> {
        let key = self.lock().identity.analysis_key(&self.ffmpeg);
        let stored = StoredAnalysis {
            format: FORMAT,
            key,
            deinterlace,
            timeline: timeline.clone(),
            findings,
        };
        self.create()?;
        let bytes = serde_json::to_vec(&stored)
            .map_err(|e| EngineError::Internal(format!("cannot record the analysis: {e}")))?;
        // Lost to a power cut, the analysis is made again.
        write_atomic(&self.dir, ANALYSIS, &bytes, Durability::Light)
            .map_err(|e| io_error("cannot store the analysis", &self.dir.join(ANALYSIS), e))?;
        self.analysis_stored = true;
        Ok(())
    }

    /// Learn the processor's identity, and check it against the job the
    /// folder holds.
    ///
    /// # Errors
    ///
    /// `job_mismatch` when the folder holds finished segments made with
    /// another processor.
    pub fn set_processor(&mut self, identity: String, output: &Path) -> Result<(), EngineError> {
        self.lock().identity.processor = Some(identity);
        self.recheck(output)
    }

    /// Learn the video the job writes, and check it against the job the
    /// folder holds.
    ///
    /// # Errors
    ///
    /// `job_mismatch` when the folder holds finished segments of another
    /// video.
    pub fn set_video(&mut self, video: Video, output: &Path) -> Result<(), EngineError> {
        self.lock().identity.video = Some(video);
        self.recheck(output)
    }

    /// The encoder the job the folder holds was started with, when it has
    /// finished segments: a resumed job uses it again.
    pub fn resumed_encoder(&self) -> Option<&str> {
        self.previous
            .as_ref()
            .filter(|r| has_work(r))
            .and_then(|r| r.identity.video.as_ref())
            .map(|v| v.encoder.name.as_str())
    }

    /// Check the identity learnt so far against the earlier job's: a job
    /// with finished segments must match; one without is forgotten.
    fn recheck(&mut self, output: &Path) -> Result<(), EngineError> {
        let Some(previous) = &self.previous else {
            return Ok(());
        };
        let differences = previous.identity.differences(&self.lock().identity);
        if differences.is_empty() {
            return Ok(());
        }
        if has_work(previous) {
            return Err(mismatch(output, previous, &differences));
        }
        self.previous = None;
        self.lock().rejected = None;
        Ok(())
    }

    /// Fix the segment plan for `timeline`: the earlier run's, with its
    /// finished segments, when this is the same job and they are still
    /// there as stored; otherwise a new one of `segment_frames` frames each
    /// (about ten seconds when `None`). Returns findings about segments
    /// that are rendered again, and about kept segments made with other
    /// tools.
    pub fn plan(&mut self, timeline: &Timeline, segment_frames: Option<u32>) -> Vec<Finding> {
        let total = timeline.len() as u64;
        let mut findings = Vec::new();
        let reused = self.previous.as_ref().and_then(|p| {
            if plan_fits(&p.segments, total) {
                Some(p.segments.clone())
            } else {
                if has_work(p) {
                    findings.push(Finding {
                        code: "job_replanned".into(),
                        severity: Severity::Notice,
                        message: "The unfinished job's segments do not fit the source's frames any more; they are rendered again.".into(),
                    });
                }
                None
            }
        });
        let segments = match reused {
            Some(mut segments) => {
                for s in segments.iter_mut().filter(|s| s.done) {
                    if !self.segment_intact(s) {
                        findings.push(Finding {
                            code: "segment_redone".into(),
                            severity: Severity::Notice,
                            message: format!(
                                "The finished segment {} is missing or has changed since it was stored; it is rendered again.",
                                s.file
                            ),
                        });
                        s.redo();
                    }
                }
                findings.extend(tools_changed(&segments, &self.ffmpeg));
                segments
            }
            None => plan_segments(timeline, segment_frames),
        };
        self.lock().segments = segments;
        findings
    }

    /// Whether a segment the record calls done is still there as stored:
    /// the same size and modification time.
    fn segment_intact(&self, s: &SegmentRecord) -> bool {
        valid_segment_name(&s.file)
            && s.modified_ns.is_some()
            && std::fs::symlink_metadata(self.dir.join(&s.file)).is_ok_and(|m| {
                m.is_file() && Some(m.len()) == s.bytes && modified_ns(&m) == s.modified_ns
            })
    }

    /// The segments, as planned.
    pub fn segments(&self) -> Vec<SegmentRecord> {
        self.lock().segments.clone()
    }

    /// Every file Kinolift may have made in the folder: the record, the
    /// analysis, the segments, and this run's unfinished files.
    pub fn files(&self) -> Vec<PathBuf> {
        let mut files = vec![self.dir.join(RECORD), self.dir.join(ANALYSIS)];
        files.extend(self.lock().segments.iter().map(|s| self.dir.join(&s.file)));
        files.extend(self.unfinished_files());
        files
    }

    /// The files this run may leave unfinished in the folder: the
    /// unfinished name of every segment still to render, the join's list
    /// and the record's temporary file. None of them is finished work.
    pub fn unfinished_files(&self) -> Vec<PathBuf> {
        let mut files: Vec<PathBuf> = self
            .lock()
            .segments
            .iter()
            .filter(|s| !s.done)
            .map(|s| self.partial_path(&s.file))
            .collect();
        files.push(self.dir.join(kinolift_media::mux::CONCAT_LIST));
        files.push(self.dir.join(format!("{RECORD}{TEMP_SUFFIX}")));
        files
    }

    /// The path of the segment file `name`.
    pub fn segment_path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    /// Where this run writes the segment file `name` until it is finished:
    /// `seg-00001.nut` as `seg-00001.<run>.partial.nut`.
    pub fn partial_path(&self, name: &str) -> PathBuf {
        let stem = name.strip_suffix(".nut").unwrap_or(name);
        self.dir.join(format!("{stem}.{}.partial.nut", self.run))
    }

    /// Start rendering: the identity is complete and the plan fixed. The
    /// record is written, so that from now on a stop keeps what is done.
    /// Unfinished files that earlier runs left are removed: none of them is
    /// finished work (an FFmpeg of a killed run that still writes one
    /// writes on where nobody reads).
    ///
    /// # Errors
    ///
    /// The folder cannot be created, or the record written.
    pub fn begin(&mut self) -> Result<(), EngineError> {
        self.previous = None;
        self.create()?;
        sweep_partials(&self.dir);
        let mut record = self.lock();
        record.identity_hash = record.identity.hash();
        record.muxed = None;
        // It replaces a record of finished segments only when it lists them
        // itself; a power cut may lose a record that lists none.
        let durability = if has_work(&record) {
            Durability::Durable
        } else {
            Durability::Light
        };
        write_record(&self.dir, &record, durability)
    }

    /// Record a finished segment as done, with its file's size and time.
    /// Its file is flushed to the disk first, so the record never calls a
    /// segment done that a power cut could still lose.
    ///
    /// # Errors
    ///
    /// The segment cannot be flushed, or the record written.
    pub fn segment_done(&self, done: &SegmentDone) -> Result<(), EngineError> {
        let mut record = self.lock();
        let Some(segment) = record.segments.get_mut(done.index) else {
            return Err(EngineError::Internal(format!(
                "segment {} is not in the plan",
                done.index
            )));
        };
        let path = self.dir.join(&segment.file);
        sync_file(&path).map_err(|e| io_error("cannot store the segment", &path, e))?;
        let stamp = Stamp::of(&path).map_err(|e| io_error("cannot store the segment", &path, e))?;
        segment.done = true;
        segment.bytes = Some(stamp.bytes);
        segment.modified_ns = stamp.modified_ns;
        segment.encoder = Some(done.encoder.clone());
        segment.processor = Some(done.processor.clone());
        segment.ffmpeg = Some(self.ffmpeg.clone());
        segment.kinolift = Some(KINOLIFT_VERSION.to_string());
        // The folder is flushed once, after the record's rename, which also
        // makes the segment's own rename last. Should a power cut keep the
        // record and lose that rename, the next run finds the segment
        // missing and renders it again (see `plan`).
        write_record(&self.dir, &record, Durability::Durable)
    }

    /// The error of a failed join. A segment the join found unusable (a
    /// file damaged after it was stored, or encoded unlike the others) is
    /// no longer called done, so the next run renders it again; so are the
    /// segments made with other tools than this run's (an FFmpeg updated
    /// since the job started), which do not fit with the new ones. The
    /// other segments stay done.
    pub fn join_failed(&self, e: MediaError) -> EngineError {
        if let MediaError::SegmentInvalid { path, .. } = &e {
            let mut record = self.lock();
            let mut changed = false;
            for segment in &mut record.segments {
                let bad = self.dir.join(&segment.file) == *path
                    || (segment.done && !segment.made_with(&self.ffmpeg));
                if bad && segment.done {
                    segment.redo();
                    changed = true;
                }
            }
            if changed {
                // The error at hand is the one to report; a record that
                // cannot be written leaves the segments to the next run's
                // own checks.
                let _ = write_record(&self.dir, &record, Durability::Durable);
            }
        }
        e.into()
    }

    /// Record the joined output at `joined`, about to take the output's
    /// name (which keeps its size and time), so that a later run that finds
    /// it at the output knows the job finished. Flushed to the disk: a
    /// stamp lost to a power cut would leave the folder behind for good.
    ///
    /// # Errors
    ///
    /// The file cannot be read, or the record written.
    pub fn record_muxed(&self, joined: &Path) -> Result<(), EngineError> {
        let stamp = Stamp::of(joined).map_err(|e| io_error("cannot read", joined, e))?;
        let mut record = self.lock();
        record.muxed = Some(stamp);
        write_record(&self.dir, &record, Durability::Durable)
    }

    /// The joined output, now at `output`, failed its check. Decode every
    /// segment to find those damaged since they were stored (the check
    /// stops at once when `cancel` fires), mark them to be rendered again,
    /// and keep the folder, recording the output as this job's to replace
    /// on the next run. Returns how many segments were damaged.
    pub fn check_failed(
        &mut self,
        tools: &FfmpegTools,
        output: &Path,
        cancel: &kinolift_media::CancelToken,
    ) -> usize {
        let segments = self.segments();
        let mut damaged = Vec::new();
        for (index, s) in segments.iter().enumerate().filter(|(_, s)| s.done) {
            match kinolift_media::segment::check_segment_decodes(
                tools,
                &self.dir.join(&s.file),
                Some(cancel),
            ) {
                Ok(()) => {}
                Err(MediaError::SegmentInvalid { .. }) => damaged.push(index),
                // Stopped, or FFmpeg cannot run: the rest stays as it is.
                Err(_) => break,
            }
        }
        let rejected = Stamp::of(output).ok();
        let mut record = self.lock();
        for &index in &damaged {
            if let Some(s) = record.segments.get_mut(index) {
                s.redo();
            }
        }
        record.muxed = None;
        record.rejected = rejected;
        // The record the folder holds may still call the output finished;
        // if this write fails, the folder goes with the output's stamp.
        let written = write_record(&self.dir, &record, Durability::Durable).is_ok();
        drop(record);
        if written {
            self.damaged = Some(damaged.len());
        } else {
            self.completed = true;
            let _ = remove_folder(&self.dir);
        }
        damaged.len()
    }

    /// The job is complete: remove its folder. Returns a finding when the
    /// folder had to stay (it holds files Kinolift did not make).
    pub fn complete(mut self) -> Option<Finding> {
        self.completed = true;
        remove_folder(&self.dir)
    }

    /// What a stop now keeps, if anything.
    /// Until this run fixes its plan, the earlier run's segments are the
    /// job's.
    fn resumable(&self) -> Option<Resumable> {
        let record = self.lock();
        let segments = match &self.previous {
            Some(previous) if record.segments.is_empty() => &previous.segments,
            _ => &record.segments,
        };
        let done: Vec<&SegmentRecord> = segments.iter().filter(|s| s.done).collect();
        if done.is_empty() && !self.analysis_stored && self.damaged.is_none() {
            return None;
        }
        Some(Resumable {
            dir: self.dir.clone(),
            done_segments: done.len(),
            segments: segments.len(),
            done_frames: done.iter().map(|s| s.frames).sum(),
            frames: segments.iter().map(|s| s.frames).sum(),
            bytes: folder_bytes(&self.dir),
            damaged: self.damaged,
        })
    }

    /// Create the folder, readable by its owner only.
    fn create(&mut self) -> Result<(), EngineError> {
        if self.exists {
            return Ok(());
        }
        // Elsewhere the folder inherits its parent's access rules.
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt as _;
            let mut builder = std::fs::DirBuilder::new();
            builder.mode(0o700);
            builder
        };
        #[cfg(not(unix))]
        let builder = std::fs::DirBuilder::new();
        match builder.create(&self.dir) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(source) => {
                return Err(EngineError::OutputNotWritable {
                    dir: self
                        .dir
                        .parent()
                        .map_or_else(PathBuf::new, Path::to_path_buf),
                    source,
                });
            }
        }
        // Whatever is there now must be a folder of this user's.
        inspect(&self.dir)?;
        self.exists = true;
        Ok(())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Record> {
        self.record.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for Job<'_> {
    fn drop(&mut self) {
        if self.completed || !self.exists {
            return;
        }
        if let Some(kept) = self.resumable() {
            *self.kept.lock().unwrap_or_else(PoisonError::into_inner) = Some(kept);
        } else {
            let _ = remove_folder(&self.dir);
        }
    }
}

/// A notice when kept segments were made with other tools than this run's.
fn tools_changed(segments: &[SegmentRecord], ffmpeg: &str) -> Option<Finding> {
    let other: Vec<&SegmentRecord> = segments
        .iter()
        .filter(|s| s.done && !s.made_with(ffmpeg))
        .collect();
    let first = other.first()?;
    let unknown = || "an unknown version".to_string();
    Some(Finding {
        code: "job_tools_changed".into(),
        severity: Severity::Notice,
        message: format!(
            "{} of the kept segments were made with FFmpeg {} and Kinolift {}; this run uses FFmpeg {ffmpeg} and Kinolift {KINOLIFT_VERSION}. They are kept and joined with the new ones; should they not fit together, they are rendered again.",
            other.len(),
            first.ffmpeg.clone().unwrap_or_else(unknown),
            first.kinolift.clone().unwrap_or_else(unknown),
        ),
    })
}

/// A mark that tells this run's unfinished files from any other run's.
fn run_mark() -> String {
    use std::hash::{BuildHasher as _, Hasher as _};
    // Seeded at random for each process, and mixed with the time, so two
    // runs, even of one process, get different marks.
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u32(std::process::id());
    if let Ok(now) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        hasher.write_u128(now.as_nanos());
    }
    format!("{:08x}", hasher.finish() & 0xffff_ffff)
}

/// Remove every unfinished segment file in `dir`, of any run; best effort.
fn sweep_partials(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name.to_str().is_some_and(is_partial_segment)
            && entry.file_type().is_ok_and(|t| !t.is_dir())
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Bytes in the job files of `dir`.
fn folder_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir).map_or(0, |entries| {
        entries
            .flatten()
            .filter(|e| e.file_name().to_str().is_some_and(is_job_file))
            .filter_map(|e| std::fs::symlink_metadata(e.path()).ok())
            .filter(std::fs::Metadata::is_file)
            .map(|m| m.len())
            .sum()
    })
}

/// Whether a record has work a new run would throw away.
fn has_work(record: &Record) -> bool {
    record.segments.iter().any(|s| s.done)
}

/// Whether `segments` cover `total` frames from the first, one after the
/// other, with valid names.
fn plan_fits(segments: &[SegmentRecord], total: u64) -> bool {
    let mut next = 0u64;
    for s in segments {
        if s.start != next || s.frames == 0 || !valid_segment_name(&s.file) {
            return false;
        }
        next += s.frames;
    }
    !segments.is_empty() && next == total
}

/// Split `timeline` into segments of `frames` each, or of about
/// [`SEGMENT_SECONDS`] of the source within
/// [`MIN_SEGMENT_FRAMES`]..=[`MAX_SEGMENT_FRAMES`]. The last segment takes
/// the rest; a rest under half a segment joins the one before it.
pub(crate) fn plan_segments(timeline: &Timeline, frames: Option<u32>) -> Vec<SegmentRecord> {
    let total = timeline.len() as u64;
    let length = frames
        .map_or_else(|| natural_length(timeline), u64::from)
        .max(1);
    let mut starts = Vec::new();
    let mut start = 0;
    while start < total {
        starts.push(start);
        start += length;
    }
    // A short rest joins the segment before it.
    if starts.len() > 1 {
        let last = starts[starts.len() - 1];
        if (total - last) * 2 < length {
            starts.pop();
        }
    }
    starts
        .iter()
        .enumerate()
        .map(|(i, &start)| {
            let end = starts.get(i + 1).copied().unwrap_or(total);
            SegmentRecord {
                start,
                frames: end - start,
                file: segment_name(i),
                done: false,
                bytes: None,
                modified_ns: None,
                encoder: None,
                processor: None,
                ffmpeg: None,
                kinolift: None,
            }
        })
        .collect()
}

/// Frames in about [`SEGMENT_SECONDS`] of `timeline`, within the bounds.
fn natural_length(timeline: &Timeline) -> u64 {
    let total = timeline.len() as u64;
    let span = timeline.span_seconds();
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a frame count from a rate in frames per second; both are small and positive"
    )]
    let frames = if span.is_finite() && span > 0.0 {
        (SEGMENT_SECONDS * total as f64 / span).round() as u64
    } else {
        MAX_SEGMENT_FRAMES
    };
    frames.clamp(MIN_SEGMENT_FRAMES, MAX_SEGMENT_FRAMES)
}

/// The file name of segment `index`.
pub(crate) fn segment_name(index: usize) -> String {
    format!("seg-{index:05}.nut")
}

/// Whether `name` is a segment's file name as [`segment_name`] makes them
/// (a record is read from disk: it must not name other files).
fn valid_segment_name(name: &str) -> bool {
    name.strip_prefix("seg-")
        .and_then(|rest| rest.strip_suffix(".nut"))
        .is_some_and(|digits| digits.len() >= 5 && digits.bytes().all(|b| b.is_ascii_digit()))
}

/// Whether `name` is one of the files a job folder holds.
fn is_job_file(name: &str) -> bool {
    let plain = name.strip_suffix(TEMP_SUFFIX).unwrap_or(name);
    if plain == RECORD || plain == ANALYSIS || name == kinolift_media::mux::CONCAT_LIST {
        return true;
    }
    valid_segment_name(name) || is_partial_segment(name)
}

/// Whether `name` is an unfinished segment's: `seg-00001.<run>.partial.nut`
/// ([`Job::partial_path`]), or `seg-00001.partial.nut`
/// ([`kinolift_media::segment::segment_partial`]).
fn is_partial_segment(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".partial.nut") else {
        return false;
    };
    let stem = match stem.rsplit_once('.') {
        Some((stem, run))
            if (1..=16).contains(&run.len()) && run.bytes().all(|b| b.is_ascii_hexdigit()) =>
        {
            stem
        }
        _ => stem,
    };
    valid_segment_name(&format!("{stem}.nut"))
}

/// Remove the job files in `dir`, and nothing else; never descends.
fn clear(dir: &Path) -> io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !is_job_file(name) {
            continue;
        }
        let path = entry.path();
        // A file or a link (removing a link leaves its target alone); a
        // folder of that name is not Kinolift's.
        if std::fs::symlink_metadata(&path).is_ok_and(|m| !m.is_dir()) {
            match std::fs::remove_file(&path) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                _ => {}
            }
        }
    }
    Ok(())
}

/// Remove the job folder: its job files, then the folder if it is empty.
/// Returns a finding when the folder stays (it holds other files).
fn remove_folder(dir: &Path) -> Option<Finding> {
    let cleared = clear(dir);
    match (cleared, std::fs::remove_dir(dir)) {
        (_, Ok(())) => None,
        (_, Err(e)) if e.kind() == io::ErrorKind::NotFound => None,
        (Err(e), _) | (Ok(()), Err(e)) => Some(Finding {
            code: "job_folder_left".into(),
            severity: Severity::Info,
            message: format!(
                "The job's folder {} was left in place: {e}. It can be deleted.",
                dir.display()
            ),
        }),
    }
}

/// If the job folder for `output` holds a finished job whose output is
/// the file now at `output` (a job stopped between putting its output in
/// place and removing its folder), remove the folder. Call with the
/// output's lock held.
pub(crate) fn clear_finished(output: &Path) {
    let dir = output::job_dir_path(output);
    if !matches!(inspect(&dir), Ok(true)) {
        return;
    }
    let Ok(Some(record)) = read_record(&dir) else {
        return;
    };
    if record.muxed.is_some() && record.muxed == Stamp::of(output).ok() {
        let _ = remove_folder(&dir);
    }
}

/// Whether the file at `output` is the joined output of the job in the
/// folder for it that failed its check, untouched since: the next run of
/// that job may replace it. Call with the output's lock held.
pub(crate) fn rejected_output(output: &Path) -> bool {
    let dir = output::job_dir_path(output);
    if !matches!(inspect(&dir), Ok(true)) {
        return false;
    }
    let Ok(Some(record)) = read_record(&dir) else {
        return false;
    };
    record.rejected.is_some() && record.rejected == Stamp::of(output).ok()
}

/// Why a record could not be read.
enum ReadError {
    /// A newer Kinolift wrote it, in this format.
    Newer(u32),
    /// It is damaged.
    Unreadable(String),
}

/// The record in `dir`, if there is one.
fn read_record(dir: &Path) -> Result<Option<Record>, ReadError> {
    let path = dir.join(RECORD);
    let bytes = match read_file(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(ReadError::Unreadable(e.to_string())),
    };
    let value: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|e| ReadError::Unreadable(e.to_string()))?;
    let format = value
        .get("format")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| ReadError::Unreadable("it has no format".into()))?;
    if format > u64::from(FORMAT) {
        return Err(ReadError::Newer(u32::try_from(format).unwrap_or(u32::MAX)));
    }
    serde_json::from_value(value)
        .map(Some)
        .map_err(|e| ReadError::Unreadable(e.to_string()))
}

/// The stored analysis in `dir`, if it is there and readable.
fn read_analysis(dir: &Path) -> Option<StoredAnalysis> {
    let bytes = read_file(&dir.join(ANALYSIS)).ok()?;
    let stored: StoredAnalysis = serde_json::from_slice(&bytes).ok()?;
    (stored.format == FORMAT && !stored.timeline.is_empty()).then_some(stored)
}

/// Whether a write must survive a power cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Durability {
    /// Flushed to the disk (see [`flush`]) before and after the rename:
    /// the record of finished segments, whose loss would lose them.
    Durable,
    /// Renamed into place without waiting for the disk: what a power cut
    /// may lose without losing finished work (the analysis, which is made
    /// again; a record that lists no finished segment).
    Light,
}

/// Write `record` to `dir`.
fn write_record(dir: &Path, record: &Record, durability: Durability) -> Result<(), EngineError> {
    let bytes = serde_json::to_vec_pretty(record)
        .map_err(|e| EngineError::Internal(format!("cannot record the job: {e}")))?;
    write_atomic(dir, RECORD, &bytes, durability)
        .map_err(|e| io_error("cannot save the job's progress", &dir.join(RECORD), e))
}

/// Read a job file, refusing to follow a link.
fn read_file(path: &Path) -> io::Result<Vec<u8>> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    no_follow(&mut options);
    let mut bytes = Vec::new();
    options.open(path)?.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Replace `dir/name` with `bytes`: written to a temporary file, renamed
/// over the old file, so a crash of the process leaves the old file or the
/// new one. A [`Durability::Durable`] write is also flushed to the disk
/// before the rename and the rename after it, so that holds for a power cut
/// too.
fn write_atomic(dir: &Path, name: &str, bytes: &[u8], durability: Durability) -> io::Result<()> {
    let durable = durability == Durability::Durable;
    let temp = dir.join(format!("{name}{TEMP_SUFFIX}"));
    let result = (|| {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        no_follow(&mut options);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = options.open(&temp)?;
        file.write_all(bytes)?;
        if durable {
            flush(&file)?;
        }
        drop(file);
        std::fs::rename(&temp, dir.join(name))
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    result?;
    if durable {
        sync_dir(dir);
    }
    Ok(())
}

/// Make `options` refuse to open a link (Unix; Windows opens the link's
/// target only for symbolic links, which need privileges to create).
fn no_follow(options: &mut std::fs::OpenOptions) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(not(unix))]
    let _ = options;
}

/// Flush the file at `path` to the disk (see [`flush`]).
fn sync_file(path: &Path) -> io::Result<()> {
    // Windows flushes only a handle opened for writing.
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(cfg!(windows))
        .open(path)?;
    flush(&file)
}

/// Flush the folder's entries (a rename) to the disk, where the system
/// allows it; best effort.
fn sync_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(d) = File::open(dir) {
        let _ = flush(&d);
    }
    #[cfg(not(unix))]
    let _ = dir;
}

/// Flush `file` so that a power cut never undoes it while keeping what is
/// written after: a record never calls a segment done whose data is lost.
///
/// That is an ordering, and on Apple systems it costs far less than
/// making the data durable at once: `F_BARRIERFSYNC` hands the data to the
/// drive and puts a barrier behind it, where `F_FULLFSYNC` (what
/// `sync_all` does there) waits for the drive to empty its cache, about
/// 10 ms each time. Losing the last updates to a power cut costs only the
/// segment they recorded, which is rendered again. Elsewhere, and on a file
/// system that does not take the barrier, `sync_all`.
fn flush(file: &File) -> io::Result<()> {
    #[cfg(target_vendor = "apple")]
    {
        use std::os::fd::AsRawFd as _;
        #[allow(unsafe_code, reason = "fcntl is a system call std does not wrap")]
        // SAFETY: the descriptor is open for the call's duration, and
        // F_BARRIERFSYNC takes no argument.
        let done = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_BARRIERFSYNC) } != -1;
        if done {
            return Ok(());
        }
    }
    file.sync_all()
}

/// What is at `dir`: nothing (`false`), or a folder this user owns
/// (`true`).
///
/// # Errors
///
/// `job_folder_unsafe` for a link, a file, or another user's folder: the
/// job would write where it should not, or remove what is not its own.
fn inspect(dir: &Path) -> Result<bool, EngineError> {
    let meta = match std::fs::symlink_metadata(dir) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(io_error("cannot open the job folder", dir, e)),
    };
    let unsafe_folder = |what: &str| EngineError::InvalidRequest {
        code: "job_folder_unsafe",
        message: format!(
            "{} {what}; Kinolift keeps an unfinished job there and will not use it",
            dir.display()
        ),
        hint: format!(
            "Move {} out of the way, or choose another output name.",
            dir.file_name().map_or_else(
                || dir.display().to_string(),
                |n| n.to_string_lossy().into_owned()
            )
        ),
    };
    if meta.file_type().is_symlink() {
        return Err(unsafe_folder("is a link"));
    }
    if !meta.is_dir() {
        return Err(unsafe_folder("is not a folder"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if meta.uid() != effective_uid() {
            return Err(unsafe_folder("belongs to another user"));
        }
    }
    Ok(true)
}

/// The user this process runs as.
#[cfg(unix)]
#[allow(
    unsafe_code,
    reason = "geteuid is a plain system call std does not wrap"
)]
fn effective_uid() -> u32 {
    // SAFETY: geteuid has no preconditions and cannot fail.
    unsafe { libc::geteuid() }
}

/// The `job_mismatch` error for a run that differs from `record`'s job.
fn mismatch(output: &Path, record: &Record, differences: &[String]) -> EngineError {
    let done = record.segments.iter().filter(|s| s.done).count();
    EngineError::InvalidRequest {
        code: "job_mismatch",
        message: format!(
            "an unfinished job for {} was started with other settings: {} ({done} of {} segments are done)",
            output.display(),
            differences.join("; "),
            record.segments.len()
        ),
        hint: format!(
            "Run the job with the settings it was started with to resume it, or restart it to start over, which discards its {done} finished segments."
        ),
    }
}

/// The `job_version_changed` error for a job with finished segments that a
/// Kinolift which renders differently started.
fn version_changed(output: &Path, record: &Record) -> EngineError {
    let done = record.segments.iter().filter(|s| s.done).count();
    EngineError::InvalidRequest {
        code: "job_version_changed",
        message: format!(
            "the unfinished job for {} was started by Kinolift {}, which renders differently from this version ({done} of {} segments are done); its segments would not match the new ones",
            output.display(),
            record.kinolift_version,
            record.segments.len()
        ),
        hint: format!(
            "Finish it with Kinolift {}, or restart it to start over with this version, which discards its {done} finished segments.",
            record.kinolift_version
        ),
    }
}

/// The error for a job folder written by a newer Kinolift.
fn newer(output: &Path, format: u32) -> EngineError {
    EngineError::InvalidRequest {
        code: "job_newer",
        message: format!(
            "the unfinished job for {} was started by a newer Kinolift (job format {format}; this version reads {FORMAT})",
            output.display()
        ),
        hint: "Finish it with the Kinolift that started it, or restart it to start over with this one."
            .into(),
    }
}

/// An I/O error about a job file.
fn io_error(action: &'static str, path: &Path, source: io::Error) -> EngineError {
    EngineError::Media(MediaError::Io {
        action,
        path: path.to_path_buf(),
        source,
    })
}

/// The fingerprint of the source at `path`.
fn fingerprint(path: &Path, video_stream: Option<u32>) -> Result<Source, EngineError> {
    let cannot = |e| io_error("cannot open", path, e);
    let mut file = File::open(path).map_err(cannot)?;
    let meta = file.metadata().map_err(cannot)?;
    let size = meta.len();
    let mut head = vec![0; usize::try_from(size.min(FINGERPRINT_BYTES)).unwrap_or(0)];
    file.read_exact(&mut head).map_err(cannot)?;
    let tail_start = size.saturating_sub(FINGERPRINT_BYTES);
    file.seek(SeekFrom::Start(tail_start)).map_err(cannot)?;
    let mut tail = Vec::with_capacity(head.len());
    file.read_to_end(&mut tail).map_err(cannot)?;
    Ok(Source {
        path: path.to_string_lossy().into_owned(),
        video_stream,
        size,
        modified_ns: modified_ns(&meta),
        head_sha256: hex(&Sha256::digest(&head)),
        tail_sha256: hex(&Sha256::digest(&tail)),
    })
}

/// A file's modification time in nanoseconds since 1970.
fn modified_ns(meta: &std::fs::Metadata) -> Option<u64> {
    let since = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    u64::try_from(since.as_nanos()).ok()
}

/// Bytes as lowercase hex.
fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

/// Bytes free for this user on the drive that holds `dir`, when the system
/// says.
pub(crate) fn free_space(dir: &Path) -> Option<u64> {
    free_space_impl(dir)
}

#[cfg(target_vendor = "apple")]
#[allow(unsafe_code, reason = "statfs is a system call std does not wrap")]
fn free_space_impl(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt as _;
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut stats = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: `path` is a valid C string and `stats` is a buffer of the
    // right type; statfs fills it on success.
    let stats = unsafe {
        if libc::statfs(path.as_ptr(), stats.as_mut_ptr()) != 0 {
            return None;
        }
        stats.assume_init()
    };
    stats.f_bavail.checked_mul(u64::from(stats.f_bsize))
}

#[cfg(all(unix, not(target_vendor = "apple")))]
#[allow(unsafe_code, reason = "statvfs is a system call std does not wrap")]
fn free_space_impl(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt as _;
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut stats = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `path` is a valid C string and `stats` is a buffer of the
    // right type; statvfs fills it on success.
    let stats = unsafe {
        if libc::statvfs(path.as_ptr(), stats.as_mut_ptr()) != 0 {
            return None;
        }
        stats.assume_init()
    };
    #[allow(
        clippy::useless_conversion,
        reason = "the field types differ between Unix systems"
    )]
    u64::from(stats.f_bavail).checked_mul(u64::from(stats.f_frsize))
}

#[cfg(windows)]
#[allow(
    unsafe_code,
    reason = "GetDiskFreeSpaceExW is a system call std does not wrap"
)]
fn free_space_impl(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt as _;
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut available = 0u64;
    // SAFETY: `wide` is a NUL-terminated wide string; the other outputs
    // may be null.
    let ok = unsafe {
        windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &raw mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(available)
}

#[cfg(not(any(unix, windows)))]
fn free_space_impl(_: &Path) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use kinolift_media::timeline::Origin;

    fn timeline(frames: usize, rate: i64) -> Timeline {
        Timeline {
            time_base: Rational::new(1, rate),
            pts: (0..i64::try_from(frames).unwrap()).collect(),
            origin: Origin::Decoded,
            repaired: 0,
        }
    }

    fn lengths(plan: &[SegmentRecord]) -> Vec<u64> {
        plan.iter().map(|s| s.frames).collect()
    }

    /// About ten seconds a segment, within the bounds; a short rest joins
    /// the last segment, a longer one is a segment of its own.
    #[test]
    fn segments_hold_about_ten_seconds() {
        assert_eq!(
            lengths(&plan_segments(&timeline(1000, 25), None)),
            [250, 250, 250, 250]
        );
        assert_eq!(
            lengths(&plan_segments(&timeline(1100, 25), None)),
            [250, 250, 250, 350]
        );
        assert_eq!(
            lengths(&plan_segments(&timeline(1150, 25), None)),
            [250, 250, 250, 250, 150]
        );
        // Bounds: 2 fps would give 20, 240 fps 2400.
        assert_eq!(
            plan_segments(&timeline(200, 2), None)[0].frames,
            MIN_SEGMENT_FRAMES
        );
        assert_eq!(
            plan_segments(&timeline(5000, 240), None)[0].frames,
            MAX_SEGMENT_FRAMES
        );
        // Short sources are one segment.
        assert_eq!(lengths(&plan_segments(&timeline(30, 25), None)), [30]);
        assert_eq!(lengths(&plan_segments(&timeline(1, 25), None)), [1]);
        // An explicit length.
        assert_eq!(lengths(&plan_segments(&timeline(9, 25), Some(4))), [4, 5]);
        assert_eq!(
            lengths(&plan_segments(&timeline(10, 25), Some(4))),
            [4, 4, 2]
        );
        assert_eq!(
            lengths(&plan_segments(&timeline(11, 25), Some(4))),
            [4, 4, 3]
        );
        let plan = plan_segments(&timeline(11, 25), Some(4));
        assert!(plan_fits(&plan, 11));
        assert!(!plan_fits(&plan, 12));
        assert_eq!(plan[2].file, "seg-00002.nut");
        assert_eq!(plan[2].start, 8);
    }

    #[test]
    fn only_job_files_are_recognised() {
        for name in [
            "job.json",
            "job.json.tmp",
            "timeline.json",
            "timeline.json.tmp",
            "segments.ffconcat",
            "seg-00000.nut",
            "seg-123456.nut",
            "seg-00007.partial.nut",
            "seg-00007.1a2b3c4d.partial.nut",
        ] {
            assert!(is_job_file(name), "{name}");
        }
        for name in [
            "seg-1.nut",
            "seg-0000a.nut",
            "notes.txt",
            "seg-00000.mkv",
            "../seg-00000.nut",
            "job.json.bak",
            "seg-00000.partial.partial.nut",
            "seg-00000.xyz.partial.nut",
            "seg-00000..partial.nut",
            "seg-1.1a2b.partial.nut",
        ] {
            assert!(!is_job_file(name), "{name}");
        }
    }

    #[test]
    fn hashes_are_hex() {
        assert_eq!(
            hex(&Sha256::digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    /// Clearing removes the job's files and nothing else, and never goes
    /// into a folder; a folder with other files stays.
    #[test]
    fn clearing_removes_only_job_files() {
        let dir = tempfile::tempdir().unwrap();
        let job = dir.path().join(".out.mkv.kinolift");
        std::fs::create_dir(&job).unwrap();
        for name in [
            "job.json",
            "seg-00000.nut",
            "seg-00001.partial.nut",
            "mine.txt",
        ] {
            std::fs::write(job.join(name), b"x").unwrap();
        }
        std::fs::create_dir(job.join("seg-00002.nut")).unwrap();
        std::fs::write(job.join("seg-00002.nut").join("inner"), b"x").unwrap();
        let left = remove_folder(&job).expect("the folder stays");
        assert_eq!(left.code, "job_folder_left");
        let mut names: Vec<String> = std::fs::read_dir(&job)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["mine.txt", "seg-00002.nut"]);
        assert!(job.join("seg-00002.nut").join("inner").is_file());
    }

    #[test]
    fn records_are_written_whole() {
        let dir = tempfile::tempdir().unwrap();
        write_atomic(dir.path(), RECORD, b"{\"format\":1}", Durability::Durable).unwrap();
        write_atomic(dir.path(), RECORD, b"{\"format\":2}", Durability::Light).unwrap();
        assert_eq!(
            std::fs::read(dir.path().join(RECORD)).unwrap(),
            b"{\"format\":2}"
        );
        assert!(!dir.path().join("job.json.tmp").exists());
        assert!(matches!(read_record(dir.path()), Err(ReadError::Newer(2))));
        std::fs::write(dir.path().join(RECORD), b"{\"format\":1,").unwrap();
        assert!(matches!(
            read_record(dir.path()),
            Err(ReadError::Unreadable(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn links_are_not_job_folders() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("elsewhere");
        std::fs::create_dir(&target).unwrap();
        let link = dir.path().join(".out.mkv.kinolift");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let err = inspect(&link).unwrap_err();
        assert_eq!(err.code(), "job_folder_unsafe");
        std::fs::write(dir.path().join(".file.kinolift"), b"x").unwrap();
        let err = inspect(&dir.path().join(".file.kinolift")).unwrap_err();
        assert_eq!(err.code(), "job_folder_unsafe");
        assert!(!inspect(&dir.path().join("absent")).unwrap());
        assert!(inspect(&target).unwrap());
    }

    #[test]
    fn free_space_is_measured() {
        let dir = tempfile::tempdir().unwrap();
        assert!(free_space(dir.path()).is_some_and(|b| b > 0));
    }
}
