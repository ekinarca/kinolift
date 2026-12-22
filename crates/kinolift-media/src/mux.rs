//! Resumable rendering, final step: join the video segments made by
//! [`crate::segment`] and add the source's audio, subtitles, chapters,
//! attachments and metadata, in one FFmpeg process.
//!
//! The segments are joined with FFmpeg's concat demuxer and copied, never
//! re-encoded. Every packet lands at exactly the timestamp the single-pass
//! [`crate::encode::Encoder`] gives it: each segment's `duration` in the
//! concat list is the distance between the segments' start times as the
//! demuxer itself computes them (in microseconds), which makes the
//! demuxer's shift the same for every segment, and `-itsoffset` removes
//! that shift together with the segment offset. The other streams, the
//! stream metadata and the output options come from the same code the
//! single-pass encoder uses.
//!
//! Both shifts are counted in microseconds and rounded to the time base
//! separately. For any time base no finer than a microsecond (every
//! common one: 1/1000, 1/90000, 1001/30000, audio sample rates) the two
//! roundings cancel exactly, because a start time computed from whole ticks
//! is never halfway between two ticks. A time base finer than that (some
//! Windows tools write 1/10000000) can only be placed to the nearest
//! microsecond: the whole video moves by at most half a microsecond, the
//! same for every frame.

use crate::control::Progress;
use crate::encode::{
    EncodeJob, EncodeNote, EncodeOptions, Placement, add_output, add_stream_codecs,
    add_stream_maps, audio_notes, check_job, partial_path, plan_timecode, video_chain,
};
use crate::error::{MediaError, Result};
use crate::nut::NutReader;
use crate::probe::{ProbeCard, Rational};
use crate::process::run_with_progress_writing;
use crate::segment::{FinishedSegment, segment_offset};
use crate::tools::FfmpegTools;
use std::io::BufReader;
use std::path::{Path, PathBuf};

/// The name of the concat list [`mux_segments`] writes next to the first
/// segment while it joins, and removes afterwards.
pub const CONCAT_LIST: &str = "segments.ffconcat";

/// `value · num / den` rounded to the nearest integer, halves away from
/// zero: FFmpeg's `av_rescale_rnd` with `AV_ROUND_NEAR_INF`, which its
/// demuxers use to express start times in microseconds.
fn rescale_near_inf(value: i64, num: i64, den: i64) -> Option<i64> {
    let (v, n, d) = (i128::from(value), i128::from(num), i128::from(den));
    if d <= 0 {
        return None;
    }
    let product = v.checked_mul(n)?;
    let half = d / 2;
    let rounded = if product >= 0 {
        (product + half) / d
    } else {
        -((-product + half) / d)
    };
    i64::try_from(rounded).ok()
}

/// Microseconds of `ticks` in `tb`, as FFmpeg rounds them.
fn micros(ticks: i64, tb: Rational) -> Option<i64> {
    rescale_near_inf(ticks, tb.num.checked_mul(1_000_000)?, tb.den)
}

/// A path's bytes as FFmpeg opens a file name it reads from a list: the
/// bytes themselves on Unix, where a name need not be Unicode (a Linux
/// file name is any bytes); UTF-8 elsewhere, which is what FFmpeg takes on
/// Windows (a name that is not Unicode cannot reach it in any form).
fn path_bytes(path: &Path) -> Vec<u8> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        path.as_os_str().as_bytes().to_vec()
    }
    #[cfg(not(unix))]
    {
        path.to_string_lossy().into_owned().into_bytes()
    }
}

/// Quote a path for an ffconcat `file` line: single quotes, with any single
/// quote in the path closed, escaped and reopened. Bytes, not text: the
/// path is written as it is, whatever its encoding.
fn quote(path: &Path) -> Vec<u8> {
    let mut quoted = vec![b'\''];
    for &b in &path_bytes(path) {
        if b == b'\'' {
            quoted.extend_from_slice(br"'\''");
        } else {
            quoted.push(b);
        }
    }
    quoted.push(b'\'');
    quoted
}

/// The concat list for `segments` (canonical paths), and the `-itsoffset`
/// in microseconds that puts the joined packets back on the timeline.
fn concat_list(
    segments: &[(PathBuf, i64)],
    time_base: Rational,
    offset: i64,
) -> Result<(Vec<u8>, i64)> {
    let overflow =
        || MediaError::Unsupported("segment timestamps are out of range for joining".into());
    // Each segment's start time as the concat demuxer computes it.
    let starts = segments
        .iter()
        .map(|(_, first)| {
            first
                .checked_add(offset)
                .and_then(|t| micros(t, time_base))
                .ok_or_else(overflow)
        })
        .collect::<Result<Vec<i64>>>()?;
    let mut list = b"ffconcat version 1.0\n".to_vec();
    for (i, (path, _)) in segments.iter().enumerate() {
        list.extend_from_slice(b"file ");
        list.extend(quote(path));
        list.push(b'\n');
        if let Some(next) = starts.get(i + 1) {
            list.extend_from_slice(format!("duration {}us\n", next - starts[i]).as_bytes());
        }
    }
    // The demuxer shifts every packet by −starts[0] (rounded to ticks);
    // −starts[0] and starts[0] − offset round symmetrically, and the offset
    // itself is a whole number of seconds, exact in microseconds.
    let offset_us = micros(offset, time_base).ok_or_else(overflow)?;
    Ok((list, starts[0] - offset_us))
}

/// Check the segments line up and were encoded alike, and return their
/// canonical paths with their first timestamps.
fn check_segments(segments: &[FinishedSegment]) -> Result<Vec<(PathBuf, i64)>> {
    let Some(first) = segments.first() else {
        return Err(MediaError::Unsupported(
            "there are no segments to join".into(),
        ));
    };
    let mut reference = None;
    let mut out = Vec::with_capacity(segments.len());
    let mut previous: Option<&FinishedSegment> = None;
    for s in segments {
        let invalid = |detail: String| MediaError::SegmentInvalid {
            path: s.path.clone(),
            detail,
        };
        if let Some(p) = previous
            && s.first_pts <= p.first_pts
        {
            return Err(invalid(format!(
                "starts at {}, not after the previous segment ({})",
                s.first_pts, p.first_pts
            )));
        }
        previous = Some(s);
        let path = std::fs::canonicalize(&s.path)
            .map_err(|e| invalid(format!("cannot be opened: {e}")))?;
        let file =
            std::fs::File::open(&path).map_err(|e| invalid(format!("cannot be opened: {e}")))?;
        let reader = NutReader::new(BufReader::new(file))
            .map_err(|e| invalid(format!("is not a readable segment: {e}")))?;
        let Some((_, video)) = reader.video() else {
            return Err(invalid("holds no video".into()));
        };
        // Containers with global headers keep the first segment's codec
        // data for the whole stream, so every segment must have the same.
        let key = (
            video.fourcc.clone(),
            video.width,
            video.height,
            video.time_base,
            video.codec_data.clone(),
        );
        match &reference {
            None => reference = Some(key),
            Some(r) if *r != key => {
                return Err(invalid(format!(
                    "was encoded with different settings than {}; encode it again",
                    first.path.display()
                )));
            }
            Some(_) => {}
        }
        out.push((path, s.first_pts));
    }
    Ok(out)
}

/// A joined output that has not been moved into place yet, so it can be
/// verified first. Dropping it removes the file (the segments remain).
#[derive(Debug)]
pub struct Muxed {
    partial: PathBuf,
    placement: Placement,
    notes: Vec<EncodeNote>,
    settled: bool,
}

impl Muxed {
    /// The joined file, under its unfinished name: verify this one.
    pub fn path(&self) -> &Path {
        &self.partial
    }

    /// Where [`Muxed::place`] puts it.
    pub fn output(&self) -> &Path {
        &self.placement.output
    }

    /// Things the user should know about how the output was made.
    pub fn notes(&self) -> &[EncodeNote] {
        &self.notes
    }

    /// Move the joined file to the output path. A file there is replaced
    /// only with [`EncodeJob::overwrite`], and never when it is the source
    /// itself.
    ///
    /// # Errors
    ///
    /// [`MediaError::OutputKept`] if it cannot or may not be moved there
    /// (a file appeared at the output during the job, and the job may not
    /// replace it): the file is kept under a visible name next to the
    /// output.
    pub fn place(mut self) -> Result<PathBuf> {
        self.settled = true;
        self.placement.publish(&self.partial)
    }

    /// Remove the joined file (when it failed verification); the segments
    /// remain for another attempt.
    pub fn discard(mut self) {
        self.settled = true;
        let _ = std::fs::remove_file(&self.partial);
    }
}

impl Drop for Muxed {
    fn drop(&mut self) {
        if !self.settled {
            let _ = std::fs::remove_file(&self.partial);
        }
    }
}

/// Join `segments` (in order, covering the whole timeline that starts at
/// `timeline_start`) into `job.output`, with `source`'s other streams
/// exactly as [`crate::encode::Encoder`] would add them.
///
/// The result is written next to the output under an unfinished name and
/// returned as [`Muxed`], to be verified and then placed. The concat list
/// is written next to the first segment as [`CONCAT_LIST`] and removed
/// afterwards: in the folder that holds the job's own files, whose cleanup
/// knows the name, so a process killed while it joins leaves nothing
/// unknown next to the output. `on_progress` gets FFmpeg's progress
/// reports.
///
/// A file at the output does not stop the join: a job checks the output
/// before it starts, so a file there now appeared while its segments were
/// rendered, and [`Muxed::place`] keeps the joined video under another
/// name rather than replace it (unless the job may overwrite), as a
/// single-pass [`crate::encode::Encoder`] does.
///
/// # Errors
///
/// [`MediaError::SegmentInvalid`] for a missing, misplaced or mismatched
/// segment; FFmpeg's error if it fails; [`MediaError::Cancelled`]. The
/// segments are never touched.
pub fn mux_segments(
    tools: &FfmpegTools,
    source: &ProbeCard,
    job: &EncodeJob,
    timeline_start: i64,
    segments: &[FinishedSegment],
    opts: &EncodeOptions,
    on_progress: &mut dyn FnMut(&Progress),
) -> Result<Muxed> {
    check_job(job)?;
    if job.output.is_dir() {
        return Err(MediaError::Unsupported(format!(
            "{} is a folder; choose a file name for the output",
            job.output.display()
        )));
    }
    let source_path = std::fs::canonicalize(&source.path).map_err(|e| MediaError::Io {
        action: "cannot open",
        path: source.path.clone(),
        source: e,
    })?;
    let offset = segment_offset(job.time_base, timeline_start)?;
    let files = check_segments(segments)?;
    let (list, itsoffset_us) = concat_list(&files, job.time_base, offset)?;

    let list_path = files[0].0.with_file_name(CONCAT_LIST);
    std::fs::write(&list_path, list).map_err(|e| MediaError::Io {
        action: "cannot write",
        path: list_path.clone(),
        source: e,
    })?;
    let partial = partial_path(&job.output);
    let mut notes = Vec::new();
    let timecode = plan_timecode(tools, source, job, &mut notes);
    audio_notes(source, job, &mut notes);

    let mut cmd = tools.ffmpeg_command();
    cmd.arg("-y").arg("-copyts");
    cmd.args(["-progress", "pipe:1", "-stats_period", "0.5", "-nostats"]);
    // Input 0: the joined segments, put back on the source's clock.
    cmd.args(["-itsoffset", &format!("{itsoffset_us}us")])
        .args(["-f", "concat", "-safe", "0", "-i"])
        .arg(&list_path);
    // Input 1: the source, for everything else, opened with the analysis
    // window the probe used (see `probe`): a copy needs what the probe saw.
    cmd.arg("-i").arg(&source_path);
    add_stream_maps(&mut cmd, job, source, &timecode);
    let (_, color) = video_chain(job, 0);
    cmd.args(["-c:v", "copy"]).args(color.tag_args());
    add_stream_codecs(&mut cmd, job);
    // The same segments must join into the same bytes, so that a resumed
    // job writes exactly the file an uninterrupted one does: no random
    // Matroska segment, track and attachment UIDs, and no version strings.
    cmd.args(["-fflags", "+bitexact"]);
    add_output(&mut cmd, job, source, &partial);
    tracing::debug!(target: "kinolift_media::mux", ?cmd, "joining segments");
    let result = run_with_progress_writing(
        "ffmpeg",
        cmd,
        opts.cancel.as_ref(),
        on_progress,
        Some(&partial),
    );
    let _ = std::fs::remove_file(&list_path);
    if let Err(e) = result {
        let written = std::fs::metadata(&partial).ok().map(|m| m.len());
        let _ = std::fs::remove_file(&partial);
        return Err(e.writing(&job.output, written));
    }
    Ok(Muxed {
        partial,
        placement: Placement::new(job, &source_path),
        notes,
        settled: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rescaling_rounds_like_ffmpeg() {
        // 1/90000 ticks to microseconds.
        assert_eq!(micros(1, Rational::new(1, 90_000)), Some(11));
        assert_eq!(micros(9, Rational::new(1, 90_000)), Some(100));
        // Halves go away from zero, symmetrically.
        assert_eq!(rescale_near_inf(5, 1, 10), Some(1));
        assert_eq!(rescale_near_inf(-5, 1, 10), Some(-1));
        assert_eq!(rescale_near_inf(4, 1, 10), Some(0));
        assert_eq!(rescale_near_inf(1, 1, 0), None);
    }

    /// FFmpeg moves each packet by the concat demuxer's shift and by
    /// `-itsoffset`, each rounded from microseconds to ticks on its own;
    /// together they must remove exactly the segment offset.
    #[test]
    fn the_two_shifts_cancel_to_the_tick() {
        let to_ticks = |us: i64, tb: Rational| rescale_near_inf(us, tb.den, tb.num * 1_000_000);
        for tb in [
            Rational::new(1, 1000),
            Rational::new(1, 90_000),
            Rational::new(1001, 30_000),
            Rational::new(1001, 24_000),
            Rational::new(1, 48_000),
            Rational::new(1, 44_100),
            Rational::new(1, 600),
            Rational::new(1, 25),
            Rational::new(1, 1_000_000),
        ] {
            for first in (-90_007..90_007).step_by(13).chain([i64::from(i32::MAX)]) {
                let offset = segment_offset(tb, first.min(0)).unwrap();
                let segments = [(PathBuf::from("/s.nut"), first)];
                let (_, itsoffset) = concat_list(&segments, tb, offset).unwrap();
                let start = micros(first + offset, tb).unwrap();
                let shift = to_ticks(-start, tb).unwrap() + to_ticks(itsoffset, tb).unwrap();
                assert_eq!(shift, -offset, "{first} in {tb}");
            }
        }
    }

    #[test]
    fn concat_lists_place_segments_exactly() {
        let tb = Rational::new(1, 90_000);
        let offset = 3600 * 90_000;
        let segments = vec![
            (PathBuf::from("/j/seg-0.nut"), 1000),
            (PathBuf::from("/j/it's seg-1.nut"), 1000 + 3003 * 10 + 7),
        ];
        let (list, itsoffset) = concat_list(&segments, tb, offset).unwrap();
        let s0 = micros(1000 + offset, tb).unwrap();
        let s1 = micros(1000 + 3003 * 10 + 7 + offset, tb).unwrap();
        assert_eq!(
            String::from_utf8(list).unwrap(),
            format!(
                "ffconcat version 1.0\nfile '/j/seg-0.nut'\nduration {}us\nfile '/j/it'\\''s seg-1.nut'\n",
                s1 - s0
            )
        );
        // Shift −s0 by the demuxer, then +itsoffset: −offset exactly.
        assert_eq!(itsoffset - s0, -3600 * 1_000_000);
    }

    /// A Linux file name is bytes, not text: the job folder of an output
    /// named so, and the segments in it, are listed with their very bytes,
    /// never with replacement characters that name no file.
    #[cfg(unix)]
    #[test]
    fn concat_lists_keep_names_that_are_not_unicode() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt as _;
        let tb = Rational::new(1, 1000);
        let segments = vec![(
            PathBuf::from(OsStr::from_bytes(b"/j/.caf\xe9.mkv.kinolift/seg-00000.nut")),
            0,
        )];
        let (list, _) = concat_list(&segments, tb, 0).unwrap();
        assert_eq!(
            list,
            b"ffconcat version 1.0\nfile '/j/.caf\xe9.mkv.kinolift/seg-00000.nut'\n"
        );
    }
}
