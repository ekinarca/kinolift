//! Resumable rendering, encoder side: a run of frames encoded into a
//! video-only segment file with exactly the filter chain, encoder settings
//! and frame shaping of a single-pass [`Encoder`], ready for
//! [`crate::mux`] to join.
//!
//! Each segment is a fresh encoder, so it starts with a keyframe and can be
//! made again on its own after an interruption; for deterministic encoders
//! (libx264, libx265, libsvtav1, FFV1, ProRes) the same frames give the
//! same bytes. Segments are NUT files, which keep any time base exactly and
//! hold every codec Kinolift writes.
//!
//! Timestamps in a segment are the timeline's own, plus a fixed offset
//! (see [`segment_offset`]) that keeps them, and the encoder's decode
//! timestamps before the first frame, clear of zero, so no muxer shifts
//! them. [`crate::mux`] removes the offset exactly.
//!
//! # Wiring a resumable job
//!
//! `timeline_start` is the timeline's first timestamp (`timeline.pts[0]`)
//! in every call below, and the job (encoder, settings, size, streams)
//! must be the one stored with the segment plan: segments made with other
//! settings do not join.
//!
//! 1. Before rendering: refuse a source whose pixel aspect ratio changes
//!    ([`crate::decode::check_constant_aspect`]); plan the other streams
//!    with [`crate::encode::plan_streams_checked`], which tries each in the
//!    output container; choose the encoder for the real output size with
//!    [`crate::encode::choose_encoder_at`] and keep the encoder it returns.
//! 2. For each segment of the plan that is not done: decode from its first
//!    frame ([`crate::decode::DecodeOptions::start_frame`]), start a
//!    [`SegmentEncoder`] with a [`SegmentSpec`] (path, first timestamp,
//!    frame count), write its frames in order and
//!    [`finish`](SegmentEncoder::finish) it; store the returned
//!    [`FinishedSegment`] in the job file. Give the decoder and the encoder
//!    the job's cancel token
//!    ([`crate::encode::EncodeOptions::with_cancel`]), so a cancel stops a
//!    stalled FFmpeg at once; a cancelled or failed segment leaves no file.
//!    A killed process's FFmpeg is not killed with it and may go on writing
//!    its unfinished segment: give each run unfinished names of its own
//!    ([`SegmentSpec::partial`]).
//! 3. On a resume, check each kept segment before trusting it, with
//!    [`check_segment`], or by a record of its size and modification time,
//!    and make it again if that fails.
//! 4. Join with [`crate::mux::mux_segments`], verify
//!    [`Muxed::path`](crate::mux::Muxed::path) with
//!    [`crate::verify::verify`], then [`place`](crate::mux::Muxed::place)
//!    it, or [`discard`](crate::mux::Muxed::discard) it if verification
//!    fails (the segments stay, so a re-run only joins again;
//!    [`check_segment_decodes`] finds a segment damaged on the disk, to
//!    make again). The same segments always join into the same bytes.
//! 5. Report the encoders' and the join's
//!    [`EncodeNote`]s as findings, and a
//!    [`MediaError::OutputKept`] with the path it names.
//! 6. On a hard exit (a second Ctrl-C), call
//!    [`crate::control::emergency_stop`] before exiting: it kills every
//!    FFmpeg and removes unfinished files; finished segments stay.

use crate::encode::{
    EncodeJob, EncodeNote, EncodeOptions, Encoder, Target, add_video_encoding, check_job,
    replace_file,
};
use crate::error::{MediaError, Result};
use crate::probe::Rational;
use crate::process::{run_capture, run_capture_until};
use crate::tools::FfmpegTools;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

/// A run of frames to encode into one segment file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentSpec {
    /// Where the finished segment is stored.
    pub path: PathBuf,
    /// Where it is written while it is encoded, and renamed from once it is
    /// finished. [`SegmentSpec::new`] puts it next to `path` as
    /// `<stem>.partial.<ext>` ([`segment_partial`]). A job that may run
    /// while an FFmpeg of an earlier, killed run of it still writes its
    /// unfinished segment (nothing stops that FFmpeg when its parent is
    /// killed) should give each run names of its own, so that the two never
    /// write the same file.
    pub partial: PathBuf,
    /// Timestamp of the segment's first frame, in timeline ticks.
    pub first_pts: i64,
    /// Number of frames the segment holds.
    pub frames: u64,
}

impl SegmentSpec {
    /// The segment stored at `path`, written as [`segment_partial`] of it
    /// while it is encoded.
    pub fn new(path: impl Into<PathBuf>, first_pts: i64, frames: u64) -> Self {
        let path = path.into();
        Self {
            partial: segment_partial(&path),
            path,
            first_pts,
            frames,
        }
    }
}

/// A segment that was encoded completely and checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinishedSegment {
    /// The segment file.
    pub path: PathBuf,
    /// Timestamp of its first frame, in timeline ticks.
    pub first_pts: i64,
    /// Frames it holds.
    pub frames: u64,
}

/// Ticks added to every timestamp in segment files for a timeline that
/// starts at `timeline_start` in `time_base`.
///
/// The offset is a whole number of seconds, so FFmpeg's concat demuxer,
/// which counts in microseconds, converts it exactly; and it is at least an
/// hour plus the timeline's most negative timestamp, so no timestamp in a
/// segment is negative, not even the decode timestamps an encoder with
/// B-frames puts before the first frame.
///
/// # Errors
///
/// [`MediaError::Unsupported`] for an invalid time base or a timeline so
/// far out that the offset would overflow.
pub fn segment_offset(time_base: Rational, timeline_start: i64) -> Result<i64> {
    let invalid = || {
        MediaError::Unsupported(format!(
            "cannot place segments for a timeline starting at {timeline_start} in {time_base}"
        ))
    };
    if time_base.num <= 0 || time_base.den <= 0 {
        return Err(invalid());
    }
    // B = den · m ticks = m · num seconds.
    let behind = timeline_start.checked_neg().ok_or_else(invalid)?.max(0);
    // Both operands are non-negative here (`i64::div_ceil` is unstable).
    let ceil_div = |a: i64, b: i64| a / b + i64::from(a % b != 0);
    let m = ceil_div(behind, time_base.den)
        .checked_add(ceil_div(3600, time_base.num))
        .ok_or_else(invalid)?;
    time_base.den.checked_mul(m).ok_or_else(invalid)
}

/// The unfinished name of a segment: `seg-00001.nut` is written as
/// `seg-00001.partial.nut`. Whoever cleans up after a job that stopped at
/// once (an emergency exit) must use this function to find the file.
pub fn segment_partial(path: &Path) -> PathBuf {
    let stem = path
        .file_stem()
        .map_or_else(|| "segment".into(), |s| s.to_string_lossy().into_owned());
    let ext = path
        .extension()
        .map(|e| format!(".{}", e.to_string_lossy()))
        .unwrap_or_default();
    path.with_file_name(format!("{stem}.partial{ext}"))
}

/// Encodes one segment.
#[derive(Debug)]
pub struct SegmentEncoder {
    encoder: Encoder,
    spec: SegmentSpec,
    time_base: Rational,
    offset: i64,
    written: u64,
}

impl SegmentEncoder {
    /// Start FFmpeg for the segment `spec` of `job` (whose `output`,
    /// `streams` and `overwrite` are not used here), on a timeline that
    /// starts at `timeline_start`. An unfinished file from an earlier
    /// attempt is removed first, so FFmpeg writes a new file rather than
    /// into one that a stray FFmpeg may still hold open.
    ///
    /// # Errors
    ///
    /// Fails if the job is inconsistent or FFmpeg cannot start.
    pub fn spawn(
        tools: &FfmpegTools,
        job: &EncodeJob,
        timeline_start: i64,
        spec: SegmentSpec,
        opts: &EncodeOptions,
    ) -> Result<Self> {
        check_job(job)?;
        if spec.frames == 0 {
            return Err(MediaError::Unsupported("a segment needs frames".into()));
        }
        if spec.first_pts < timeline_start {
            return Err(MediaError::Unsupported(format!(
                "segment starts at {} before the timeline's start {timeline_start}",
                spec.first_pts
            )));
        }
        let offset = segment_offset(job.time_base, timeline_start)?;
        let partial = spec.partial.clone();
        if partial == spec.path {
            return Err(MediaError::Unsupported(format!(
                "segment {} must be written under another name first",
                spec.path.display()
            )));
        }
        // Unlinked, a file a stray FFmpeg still writes goes on being written
        // where nobody reads it; FFmpeg's own `-y` would truncate and share it.
        match std::fs::remove_file(&partial) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(MediaError::Io {
                    action: "cannot replace the unfinished segment",
                    path: partial,
                    source: e,
                });
            }
            _ => {}
        }
        let mut cmd = tools.ffmpeg_command();
        cmd.arg("-y").arg("-copyts");
        cmd.args(["-thread_queue_size", "4", "-f", "nut", "-i", "pipe:0"]);
        cmd.args(["-map", "0:v:0"]);
        // The frames arrive already offset, so the chain shifts nothing.
        add_video_encoding(&mut cmd, job, 0);
        // No version strings: the same frames make the same bytes.
        cmd.args(["-fflags", "+bitexact", "-f", "nut"])
            .arg(&partial)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let encoder = Encoder::start(
            cmd,
            job,
            Target::Segment { partial },
            offset,
            Vec::new(),
            opts,
        )?;
        Ok(Self {
            encoder,
            spec,
            time_base: job.time_base,
            offset,
            written: 0,
        })
    }

    /// Bytes expected per frame.
    pub fn frame_bytes(&self) -> usize {
        self.encoder.frame_bytes()
    }

    /// Things the user should know about how the video is made.
    pub fn notes(&self) -> &[EncodeNote] {
        self.encoder.notes()
    }

    /// The segment being written.
    pub fn spec(&self) -> &SegmentSpec {
        &self.spec
    }

    /// Write the next `rgb48le` frame, stamped `pts` (timeline ticks). The
    /// first must be the segment's first frame.
    ///
    /// # Errors
    ///
    /// Fails on a frame that does not belong to the segment, or as
    /// [`Encoder::write_frame`] does.
    pub fn write_frame(&mut self, pts: i64, rgb48: &[u8]) -> Result<()> {
        if self.written == 0 && pts != self.spec.first_pts {
            return Err(MediaError::Unsupported(format!(
                "segment {} starts at {}, not {pts}",
                self.spec.path.display(),
                self.spec.first_pts
            )));
        }
        if self.written == self.spec.frames {
            return Err(MediaError::Unsupported(format!(
                "segment {} holds {} frames",
                self.spec.path.display(),
                self.spec.frames
            )));
        }
        self.encoder.write_frame(pts, rgb48)?;
        self.written += 1;
        Ok(())
    }

    /// Wait for FFmpeg, check the segment holds every frame and starts with
    /// a keyframe at the right time, and move it into place.
    ///
    /// # Errors
    ///
    /// Fails if fewer frames than planned were written, FFmpeg failed, or
    /// the file does not hold what it should; the unfinished file is
    /// removed.
    pub fn finish(mut self, tools: &FfmpegTools) -> Result<FinishedSegment> {
        let partial = self.spec.partial.clone();
        if self.written != self.spec.frames {
            let detail = format!(
                "only {} of {} frames were written",
                self.written, self.spec.frames
            );
            self.encoder.abort();
            return Err(MediaError::SegmentInvalid {
                path: self.spec.path,
                detail,
            });
        }
        if let Err((e, _)) = self.encoder.close() {
            // A segment is cheap to make again; nothing is kept.
            let _ = std::fs::remove_file(&partial);
            return Err(e);
        }
        let first = self.spec.first_pts + self.offset;
        if let Err(e) = check_file(tools, &partial, self.time_base, first, self.spec.frames) {
            let _ = std::fs::remove_file(&partial);
            return Err(match e {
                MediaError::SegmentInvalid { detail, .. } => MediaError::SegmentInvalid {
                    path: self.spec.path,
                    detail,
                },
                other => other,
            });
        }
        if let Err(source) = replace_file(&partial, &self.spec.path) {
            let _ = std::fs::remove_file(&partial);
            return Err(MediaError::Io {
                action: "cannot store the segment",
                path: self.spec.path,
                source,
            });
        }
        Ok(FinishedSegment {
            path: self.spec.path,
            first_pts: self.spec.first_pts,
            frames: self.spec.frames,
        })
    }

    /// Stop now and remove the unfinished file.
    pub fn abort(self) {
        self.encoder.abort();
    }
}

/// Check a finished segment file from an earlier run before reusing it: it
/// must hold `frames` packets, start with a keyframe, and its first frame
/// must be at `first_pts` on a timeline starting at `timeline_start`.
///
/// # Errors
///
/// [`MediaError::SegmentInvalid`] if it does not; ffprobe's error if it
/// cannot be read.
pub fn check_segment(
    tools: &FfmpegTools,
    path: &Path,
    time_base: Rational,
    timeline_start: i64,
    first_pts: i64,
    frames: u64,
) -> Result<()> {
    let offset = segment_offset(time_base, timeline_start)?;
    check_file(tools, path, time_base, first_pts + offset, frames)
}

/// Decode the whole of the segment file at `path`, as a check after the
/// joined output failed to decode cleanly: which segment is damaged (a file
/// changed on the disk after it was stored)? `cancel` stops it at once.
///
/// # Errors
///
/// [`MediaError::SegmentInvalid`] when FFmpeg reports an error decoding it
/// or it cannot be read; [`MediaError::Cancelled`].
pub fn check_segment_decodes(
    tools: &FfmpegTools,
    path: &Path,
    cancel: Option<&crate::CancelToken>,
) -> Result<()> {
    let invalid = |detail: String| MediaError::SegmentInvalid {
        path: path.to_path_buf(),
        detail,
    };
    if !path.is_file() {
        return Err(invalid("the file is missing".into()));
    }
    let mut cmd = tools.ffmpeg_command();
    cmd.arg("-i")
        .arg(path)
        .args(["-map", "0:v:0", "-f", "null", "-"]);
    match run_capture_until("ffmpeg", cmd, DECODE_TIMEOUT, cancel) {
        Ok(out) => match out.stderr.iter().find(|l| !l.trim().is_empty()) {
            Some(first) => Err(invalid(format!("does not decode cleanly: {first}"))),
            None => Ok(()),
        },
        Err(MediaError::ToolFailed { stderr, .. }) => Err(invalid(format!(
            "cannot be decoded: {}",
            stderr.lines().last().unwrap_or("")
        ))),
        Err(e) => Err(e),
    }
}

/// The longest a segment's decode check may take: a segment holds at most
/// a few hundred frames.
const DECODE_TIMEOUT: Duration = Duration::from_secs(600);

/// Check that `path` holds `frames` video packets, the first a keyframe,
/// and that its earliest timestamp is `first` ticks of `time_base`.
fn check_file(
    tools: &FfmpegTools,
    path: &Path,
    time_base: Rational,
    first: i64,
    frames: u64,
) -> Result<()> {
    let invalid = |detail: String| MediaError::SegmentInvalid {
        path: path.to_path_buf(),
        detail,
    };
    if !path.is_file() {
        return Err(invalid("the file is missing".into()));
    }
    let mut cmd = tools.ffprobe_command();
    cmd.args(["-select_streams", "v:0"])
        .args([
            "-show_entries",
            "stream=time_base:packet=pts,flags",
            "-of",
            "compact=p=0:nk=1",
        ])
        .arg(path);
    let out = run_capture("ffprobe", cmd, Duration::from_secs(120))?;
    let text = String::from_utf8_lossy(&out.stdout);
    // Packets print as `pts|flags`, the stream as its time base alone.
    let mut tb = None;
    let mut count = 0u64;
    let mut min_pts: Option<i64> = None;
    let mut first_key = None;
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        match line.split_once('|') {
            Some((pts, flags)) => {
                count += 1;
                if first_key.is_none() {
                    first_key = Some(flags.contains('K'));
                }
                if let Ok(p) = pts.parse::<i64>() {
                    min_pts = Some(min_pts.map_or(p, |m| m.min(p)));
                }
            }
            None => tb = Rational::parse(line),
        }
    }
    if count != frames {
        return Err(invalid(format!("holds {count} frames, expected {frames}")));
    }
    if first_key != Some(true) {
        return Err(invalid("does not start with a keyframe".into()));
    }
    let (Some(tb), Some(min_pts)) = (tb, min_pts) else {
        return Err(invalid("has no timestamps".into()));
    };
    // Same instant in both time bases, compared exactly.
    let same = i128::from(min_pts) * i128::from(tb.num) * i128::from(time_base.den)
        == i128::from(first) * i128::from(time_base.num) * i128::from(tb.den);
    if !same {
        return Err(invalid(format!(
            "starts at {min_pts} × {tb}, expected {first} × {time_base}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_are_whole_seconds_and_clear_an_hour() {
        let r = Rational::new;
        // 1/90000: an hour exactly.
        assert_eq!(segment_offset(r(1, 90_000), 0).unwrap(), 3600 * 90_000);
        // A negative start adds whole seconds until it is covered.
        assert_eq!(
            segment_offset(r(1, 1000), -1500).unwrap(),
            (2 + 3600) * 1000
        );
        // 1001/30000: m · 1001 seconds, at least an hour.
        let b = segment_offset(r(1001, 30_000), 0).unwrap();
        assert_eq!(b % 30_000, 0);
        assert!(b / 30_000 * 1001 >= 3600);
        assert!(segment_offset(r(0, 1), 0).is_err());
        assert!(segment_offset(r(1, i64::MAX), -1).is_err());
    }

    #[test]
    fn partial_names_keep_the_extension() {
        assert_eq!(
            segment_partial(Path::new("/j/seg-00003.nut")),
            PathBuf::from("/j/seg-00003.partial.nut")
        );
    }
}
