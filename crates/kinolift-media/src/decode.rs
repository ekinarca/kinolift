//! Decoding to lossless 16-bit RGB, frame by frame, with verified
//! timestamps.
//!
//! FFmpeg decodes, deinterlaces and converts to full-range `rgb48le` with
//! an explicit colour matrix, then hands frames over NUT. Every frame's
//! timestamp is checked against the analysed [`Timeline`], so a dropped,
//! duplicated or reordered frame is caught at the frame it happens, and a
//! resumed job can prove it restarted at exactly the right frame.

use crate::analyze::Deinterlace;
use crate::color::{self, ColorInfo};
use crate::control::CancelToken;
use crate::error::{MediaError, Result};
use crate::nut::{FOURCC_RGB48LE, NutReader};
use crate::probe::{ProbeCard, Rational};
use crate::process::ManagedChild;
use crate::timeline::{Origin, Timeline, rescale};
use crate::tools::FfmpegTools;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{ChildStdout, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Bytes per pixel of `rgb48le`.
pub const RGB48_BYTES_PER_PIXEL: usize = 6;

/// How to decode.
#[derive(Debug, Clone)]
pub struct DecodeOptions {
    /// Deinterlacing; must match what the timeline was analysed with.
    pub deinterlace: Option<Deinterlace>,
    /// Colour of the source, for the YUV → RGB conversion.
    pub color: ColorInfo,
    /// Timeline index of the first frame to deliver (for resuming).
    pub start_frame: usize,
    /// Decoder threads (`None` lets FFmpeg choose).
    pub threads: Option<u32>,
    /// Cancellation. FFmpeg is killed as soon as it is cancelled, so a
    /// read blocked on a stalled decoder returns at once.
    pub cancel: Option<CancelToken>,
}

/// A decoded frame's place in the timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    /// Timeline index.
    pub index: usize,
    /// Presentation timestamp in the timeline's time base.
    pub pts: i64,
}

/// A running decoder.
pub struct Decoder {
    child: ManagedChild,
    reader: NutReader<BufReader<ChildStdout>>,
    stream: usize,
    nut_tb: Rational,
    timeline: Arc<Timeline>,
    offset: i64,
    width: u32,
    height: u32,
    sar: Rational,
    frame_bytes: usize,
    next_index: usize,
    start_frame: usize,
    /// Frames a resumed decode must deliver before the start frame (see
    /// [`history_frames`]).
    history: usize,
    /// A decoder of this source can start at a later frame by seeking.
    seekable: bool,
    cancel: Option<CancelToken>,
    /// A frame read ahead while checking where a resumed decode landed:
    /// its timestamp (timeline ticks) and pixels.
    pending: Option<(i64, Vec<u8>)>,
}

/// Seconds of lead-in decoded before a resume point, so the deinterlacer
/// has the same history it had in an uninterrupted run. When a seek lands
/// after the resume point anyway (inexact demuxer seeking, long GOPs), it
/// is retried with the longer lead-ins, then without seeking at all.
const RESUME_LEAD_INS_S: [f64; 4] = [2.0, 4.0, 8.0, 16.0];

/// The decoder's filter chain: deinterlace on the stored field structure,
/// shift timestamps into the transport's range, convert to RGB with the
/// source's own chroma siting, and only then turn the picture upright. A
/// rotation or mirror before the conversion would move subsampled chroma
/// away from where its siting tag says it is (and FFmpeg's transpose
/// cannot take 4:2:2 at all, so it would insert a lower-quality
/// conversion of its own).
fn decode_chain(card: &ProbeCard, opts: &DecodeOptions, offset: i64, tb: Rational) -> String {
    let mut chain: Vec<String> = Vec::new();
    if let Some(d) = opts.deinterlace {
        chain.push(d.filter());
    }
    if offset > 0 {
        chain.push(shift_filter(offset, tb));
    }
    chain.push(color::to_rgb_filter(&opts.color, "rgb48le"));
    if let Some(turn) = card.video.orientation.filter() {
        chain.push(turn.to_string());
    }
    chain.join(",")
}

/// The filter that moves every frame `offset` ticks of `tb` (the
/// timeline's time base) later. The deinterlacer before it can change the
/// time base of the frames it passes on (`bwdif` at field rate halves it,
/// `decimate` sets its own), so the shift is written in seconds and
/// converted to whatever time base the frames have there. `setpts` cuts
/// its result to an integer, so the sum is rounded first: a shift that is
/// a whole number of ticks there stays exact.
fn shift_filter(offset: i64, tb: Rational) -> String {
    format!("setpts=round(PTS+({offset}*{}/{})/TB)", tb.num, tb.den)
}

/// Whether a decoder of `card`'s video can start at a later frame of
/// `timeline` by seeking. Not with inverse telecine: which frames
/// `decimate` drops, and how it numbers the rest, depends on where decoding
/// starts, and the timeline's timestamps are placed from the source rather
/// than taken from the filter. Not in a raw elementary stream (H.264, HEVC
/// or MPEG-2 video without a container): it has no timestamps, FFmpeg
/// seeks it by a guessed byte position and numbers the frames from where
/// it lands, so the frames a seek delivers are not the ones the timeline
/// numbers.
fn can_seek(card: &ProbeCard, timeline: &Timeline) -> bool {
    timeline.origin != Origin::Retimed
        && !crate::analyze::duration_is_estimated(&card.container.format)
}

/// How many frames a resumed decode must deliver before the start frame
/// for the start frame to come out exactly as in an uninterrupted run.
///
/// Without deinterlacing, none: every frame decodes on its own once the
/// decoder has a keyframe. `bwdif` builds each frame from the source frame
/// before it as well, and a run has none before its first source frame.
/// A seek into a file without an index (MPEG-TS, MPEG-PS) can land right
/// on a keyframe, so a whole source frame must go by first: one frame at
/// frame rate. At field rate a source frame gives two frames, and one
/// more is required, so that it does not matter which field the first
/// delivered frame is.
fn history_frames(deinterlace: Option<Deinterlace>) -> usize {
    match deinterlace {
        None => 0,
        Some(d) if d.field_rate => 3,
        Some(_) => 1,
    }
}

/// Where a freshly started decoder's first frame landed.
enum Landing {
    /// Early enough: the start frame will come out exactly as in an
    /// uninterrupted run.
    Ready,
    /// Too late: the seek went past the start frame, or too close to it
    /// for the deinterlacer's history.
    Overshot,
}

impl Decoder {
    /// Start decoding `card`'s video stream.
    ///
    /// # Errors
    ///
    /// Fails if FFmpeg cannot start or its output is not what was asked.
    pub fn spawn(
        tools: &FfmpegTools,
        card: &ProbeCard,
        timeline: Arc<Timeline>,
        opts: &DecodeOptions,
    ) -> Result<Self> {
        if opts.start_frame >= timeline.len() {
            return Err(MediaError::Unsupported(format!(
                "start frame {} is past the end ({} frames)",
                opts.start_frame,
                timeline.len()
            )));
        }
        // The name the user gave, made absolute: canonicalising would swap
        // a link for its target's name and give Windows `\\?\` paths.
        let input = crate::analyze::absolute(&card.path)?;
        if opts.start_frame == 0 {
            return Self::start(tools, card, &input, timeline, opts, None);
        }
        if !can_seek(card, &timeline) {
            // No seek lands on the frames the timeline numbers: decode from
            // the start, and `next_frame` passes over the frames before the
            // start frame.
            return Self::start(tools, card, &input, timeline, opts, None);
        }
        // Resume: seek to a keyframe before the start frame, by absolute
        // timestamp (the timeline's own clock), then skip to the start
        // frame by timestamp. FFmpeg's accurate seeking is off: it trims
        // relative to the file's start time, which differs from the
        // timeline's clock for MPEG-TS and offset files, and the skipping
        // here is exact anyway.
        //
        // Files without an index (MPEG-TS and -PS) seek to any packet, not
        // to a keyframe, and nothing decodes until the next keyframe. That
        // can lie after the start frame, or too close before it for the
        // deinterlacer (see `history_frames`), or, past a file's last
        // keyframe, never come, in which case FFmpeg delivers no frame at
        // all. All of them retry with a longer lead-in, and finally from
        // the beginning, which is the attempt whose errors count.
        let start_s = timeline.seconds(opts.start_frame);
        let first_s = timeline.seconds(0);
        for lead_in in RESUME_LEAD_INS_S {
            let target = start_s - lead_in;
            if target <= first_s {
                break;
            }
            let attempt = Self::start(tools, card, &input, timeline.clone(), opts, Some(target))
                .and_then(|mut decoder| decoder.land(true).map(|landing| (decoder, landing)));
            match attempt {
                Ok((decoder, Landing::Ready)) => return Ok(decoder),
                Ok((_, Landing::Overshot)) => {
                    tracing::debug!(
                        target: "kinolift_media::decode",
                        lead_in,
                        "seek landed after the resume point; retrying with a longer lead-in"
                    );
                }
                Err(MediaError::Cancelled) => return Err(MediaError::Cancelled),
                Err(error) => {
                    tracing::debug!(
                        target: "kinolift_media::decode",
                        lead_in,
                        %error,
                        "no frame after the seek; retrying with a longer lead-in"
                    );
                }
            }
        }
        // From the beginning: slow but certain.
        let mut decoder = Self::start(tools, card, &input, timeline, opts, None)?;
        match decoder.land(false)? {
            Landing::Ready => Ok(decoder),
            Landing::Overshot => {
                let (pts, _) = decoder.pending.take().unwrap_or_default();
                Err(MediaError::TimelineMismatch {
                    frame: opts.start_frame as u64,
                    got: pts,
                    expected: decoder.timeline.pts[opts.start_frame],
                })
            }
        }
    }

    /// Whether a decoder of this source can start at a later frame by
    /// seeking, rather than by decoding every frame before it: not with
    /// inverse telecine, whose frames depend on where decoding starts, nor
    /// in a raw elementary stream, which has no timestamps to seek by. A
    /// caller that wants a frame far ahead does better to read on than to
    /// start another decoder when it cannot.
    pub fn can_seek(&self) -> bool {
        self.seekable
    }

    /// Start FFmpeg, seeking to `seek` seconds (absolute) if given.
    fn start(
        tools: &FfmpegTools,
        card: &ProbeCard,
        input: &Path,
        timeline: Arc<Timeline>,
        opts: &DecodeOptions,
        seek: Option<f64>,
    ) -> Result<Self> {
        let tb = timeline.time_base;
        // NUT cannot carry negative timestamps; shift into range exactly,
        // in the timeline's own ticks, and shift back on receipt.
        let offset = (-timeline.pts[0]).max(0);
        let mut cmd = tools.ffmpeg_command();
        if let Some(t) = opts.threads {
            cmd.args(["-threads", &t.to_string()]);
        }
        cmd.arg("-copyts");
        if let Some(target) = seek {
            cmd.args(["-seek_timestamp", "1", "-noaccurate_seek"])
                .args(["-ss", &format!("{target:.6}")]);
        }
        cmd.args(["-noautorotate", "-i"])
            .arg(input)
            .args([
                "-map",
                &format!("0:{}", card.video.index),
                "-an",
                "-sn",
                "-dn",
            ])
            .args(["-vf", &decode_chain(card, opts, offset, tb)])
            .args(["-fps_mode", "passthrough"])
            // A picture that changes size partway must not be scaled to the
            // first frame's size without a word (FFmpeg's default): its
            // frames come through at their own size, and are refused.
            .arg("-noautoscale")
            .args(["-enc_time_base", &format!("{}:{}", tb.num, tb.den)])
            .args([
                "-c:v", "rawvideo", "-pix_fmt", "rgb48le", "-f", "nut", "pipe:1",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = ManagedChild::spawn("ffmpeg", cmd)?;
        if let Some(token) = &opts.cancel {
            child.kill_on_cancel(token);
        }
        let Some(stdout) = child.stdout.take() else {
            child.kill();
            return Err(MediaError::Spawn {
                tool: "ffmpeg".into(),
                source: std::io::Error::other("the decoder's output pipe was not created"),
            });
        };
        let reader = match NutReader::new(BufReader::with_capacity(1 << 20, stdout)) {
            Ok(r) => r,
            Err(e) => {
                if opts.cancel.as_ref().is_some_and(CancelToken::is_cancelled) {
                    return Err(MediaError::Cancelled);
                }
                // FFmpeg most likely failed before writing anything; its
                // error message is the useful one.
                return Err(child.finish().err().unwrap_or(MediaError::Transport(e)));
            }
        };
        let (stream, info) = reader
            .video()
            .ok_or_else(|| MediaError::Unsupported("decoder produced no video stream".into()))?;
        if info.fourcc != FOURCC_RGB48LE {
            return Err(MediaError::Unsupported(format!(
                "decoder produced pixel format tag {:?}, expected rgb48le",
                info.fourcc
            )));
        }
        let (width, height) = (info.width, info.height);
        let sar = info.sar.unwrap_or(Rational::new(1, 1));
        let frame_bytes = width as usize * height as usize * RGB48_BYTES_PER_PIXEL;
        let nut_tb = info.time_base;
        let seekable = can_seek(card, &timeline);
        Ok(Self {
            child,
            reader,
            stream,
            nut_tb,
            timeline,
            offset,
            width,
            height,
            sar,
            frame_bytes,
            next_index: 0,
            start_frame: opts.start_frame,
            history: history_frames(opts.deinterlace),
            seekable,
            cancel: opts.cancel.clone(),
            pending: None,
        })
    }

    /// Read the first frame and keep it for [`Decoder::next_frame`]; say
    /// whether it lies early enough before the start frame. A decode that
    /// did not seek, or whose seek landed on the timeline's first frame,
    /// starts exactly where an uninterrupted run does, so only a seeked
    /// one needs the deinterlacer's history.
    fn land(&mut self, seeked: bool) -> Result<Landing> {
        let mut buf = Vec::new();
        let Some(pts) = self.read_raw(&mut buf)? else {
            return Err(self.ended_early());
        };
        let idx = self.timeline.index_at_or_after(pts);
        self.pending = Some((pts, buf));
        let history = if seeked && idx > 0 { self.history } else { 0 };
        Ok(if idx.saturating_add(history) > self.start_frame {
            Landing::Overshot
        } else {
            Landing::Ready
        })
    }

    /// Frame width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Frame height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Sample aspect ratio of the delivered frames (after any rotation,
    /// which inverts it).
    pub fn sar(&self) -> Rational {
        self.sar
    }

    /// Bytes in one frame.
    pub fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }

    /// The timeline frames are checked against.
    pub fn timeline(&self) -> &Arc<Timeline> {
        &self.timeline
    }

    fn strict(&self) -> bool {
        self.timeline.origin == Origin::Decoded && self.timeline.repaired == 0
    }

    fn cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(CancelToken::is_cancelled)
    }

    /// The next frame of our stream into `buf`, with its timestamp in
    /// timeline ticks; `None` at the end of the stream.
    fn read_raw(&mut self, buf: &mut Vec<u8>) -> Result<Option<i64>> {
        if let Some((pts, data)) = self.pending.take() {
            *buf = data;
            return Ok(Some(pts));
        }
        loop {
            if self.cancelled() {
                self.child.kill();
                return Err(MediaError::Cancelled);
            }
            let meta = match self.reader.read_frame(buf) {
                Ok(Some(m)) => m,
                Ok(None) => return Ok(None),
                Err(e) => {
                    if self.cancelled() {
                        return Err(MediaError::Cancelled);
                    }
                    // A stream cut short mid-frame: FFmpeg's own error, if
                    // it failed, says why.
                    if let Ok(Some(status)) = self
                        .child
                        .wait_until(Instant::now() + Duration::from_secs(2))
                        && !status.success()
                    {
                        return Err(self.child.failure());
                    }
                    self.child.kill();
                    return Err(e.into());
                }
            };
            if meta.stream != self.stream {
                continue;
            }
            if buf.len() != self.frame_bytes {
                // NUT frames arrive whole, so a frame of another size is a
                // picture whose size or format changed. Where: seconds from
                // the first frame, as the analysis says it.
                let (pts, _) = rescale(meta.pts, self.nut_tb, self.timeline.time_base);
                let first = self.timeline.pts.first().copied().unwrap_or(0);
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "a time shown to the millisecond"
                )]
                let at_s = (pts.saturating_sub(self.offset).saturating_sub(first) as f64
                    * self.timeline.time_base.as_f64())
                .max(0.0);
                return Err(MediaError::StreamFormatChanges {
                    at_s,
                    detail: format!(
                        "frame {} decodes to {} bytes where the {}×{} frames before it had {}",
                        self.next_index,
                        buf.len(),
                        self.width,
                        self.height,
                        self.frame_bytes
                    ),
                });
            }
            let (shifted, exact) = rescale(meta.pts, self.nut_tb, self.timeline.time_base);
            if !exact {
                return Err(MediaError::Parse {
                    tool: "ffmpeg",
                    detail: format!(
                        "timestamp {} in {} is not exact in {}",
                        meta.pts, self.nut_tb, self.timeline.time_base
                    ),
                });
            }
            return Ok(Some(shifted - self.offset));
        }
    }

    /// The error for a stream that ended before the timeline did.
    fn ended_early(&mut self) -> MediaError {
        if self.cancelled() {
            return MediaError::Cancelled;
        }
        // Prefer FFmpeg's own explanation if it failed.
        if let Ok(Some(status)) = self
            .child
            .wait_until(Instant::now() + Duration::from_secs(10))
            && !status.success()
        {
            return self.child.failure();
        }
        MediaError::Unsupported(format!(
            "decoder stopped after {} of {} frames",
            self.next_index.max(self.start_frame),
            self.timeline.len()
        ))
    }

    /// Decode the next frame into `buf` (`rgb48le`, `frame_bytes` long).
    /// Returns `None` after the last frame of the timeline.
    ///
    /// # Errors
    ///
    /// Fails if the decoder dies, a frame does not match the timeline, or
    /// the job is cancelled.
    pub fn next_frame(&mut self, buf: &mut Vec<u8>) -> Result<Option<Frame>> {
        loop {
            let Some(pts) = self.read_raw(buf)? else {
                if self.next_index < self.timeline.len() {
                    return Err(self.ended_early());
                }
                return Ok(None);
            };

            // A resumed film timeline is decoded from the start (see
            // `spawn`): its frames before the start frame are those of an
            // uninterrupted run, counted.
            if self.next_index < self.start_frame && self.timeline.origin == Origin::Retimed {
                self.next_index += 1;
                continue;
            }

            // On a resume, find our place by timestamp and skip the lead-in.
            if self.next_index == 0 && self.start_frame > 0 {
                let idx = self.timeline.index_at_or_after(pts);
                if self.timeline.pts.get(idx) != Some(&pts) && self.strict() {
                    return Err(MediaError::TimelineMismatch {
                        frame: idx as u64,
                        got: pts,
                        expected: self.timeline.pts.get(idx).copied().unwrap_or(-1),
                    });
                }
                if idx < self.start_frame {
                    continue;
                }
                if idx > self.start_frame {
                    return Err(MediaError::TimelineMismatch {
                        frame: self.start_frame as u64,
                        got: pts,
                        expected: self.timeline.pts[self.start_frame],
                    });
                }
                self.next_index = self.start_frame;
            }

            let index = self.next_index;
            let Some(&expected) = self.timeline.pts.get(index) else {
                return Err(MediaError::Unsupported(format!(
                    "decoder produced more frames than the {} analysed",
                    self.timeline.len()
                )));
            };
            if self.strict() && pts != expected {
                return Err(MediaError::TimelineMismatch {
                    frame: index as u64,
                    got: pts,
                    expected,
                });
            }
            self.next_index += 1;
            // Repaired or synthesized timelines are the truth for output.
            return Ok(Some(Frame {
                index,
                pts: expected,
            }));
        }
    }

    /// Wait for FFmpeg to exit after the last frame.
    ///
    /// # Errors
    ///
    /// Fails if frames are left over or FFmpeg reports an error.
    pub fn finish(mut self) -> Result<()> {
        let mut scratch = Vec::new();
        if let Some(extra) = self.read_raw(&mut scratch)? {
            self.child.kill();
            return Err(MediaError::Unsupported(format!(
                "decoder produced an extra frame at {extra} after the timeline ended"
            )));
        }
        self.child.finish().map(|_| ())
    }
}

// ---- pixel aspect changes --------------------------------------------------

/// A point where the stored frames' pixel aspect ratio changes, as in
/// broadcast recordings that switch between 4:3 and 16:9 programmes, or DV
/// tapes that mix both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AspectChange {
    /// Timestamp of the first frame with the new ratio, in the stream's
    /// time base.
    pub pts: i64,
    /// Ratio before the change (1:1 when unspecified).
    pub from: Rational,
    /// Ratio from this frame on.
    pub to: Rational,
}

fn reduced_sar(text: &str) -> Rational {
    let parsed = Rational::parse(text).filter(|r| r.num > 0 && r.den > 0);
    let Some(r) = parsed else {
        return Rational::new(1, 1);
    };
    let (mut a, mut b) = (r.num, r.den);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    Rational::new(r.num / a, r.den / a)
}

/// Find every change of the video stream's pixel aspect ratio.
///
/// Only keyframes are decoded: codecs change the ratio in sequence-level
/// headers, which come with a keyframe. One output stream has a single
/// ratio, so frames after a change would be shown stretched or squeezed.
///
/// # Errors
///
/// Fails if ffprobe fails or the job is cancelled.
pub fn scan_aspect_changes(
    tools: &FfmpegTools,
    card: &ProbeCard,
    cancel: Option<&CancelToken>,
) -> Result<Vec<AspectChange>> {
    let mut cmd = tools.ffprobe_command();
    // In an intra-only video (ProRes, DV, MJPEG) every frame is a
    // keyframe, so the scan decodes the whole video: on all cores, which
    // ffprobe does not use unless asked (13 times faster for 1080p ProRes
    // on a 24-core machine).
    cmd.args(["-v", "error", "-skip_frame", "nokey", "-threads", "0"])
        .args(["-select_streams", &card.video.index.to_string()])
        .args([
            "-show_entries",
            "frame=best_effort_timestamp,sample_aspect_ratio",
            "-of",
            "csv=p=0",
        ])
        .arg(crate::tools::input_arg(&card.path))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = ManagedChild::spawn("ffprobe", cmd)?;
    if let Some(token) = cancel {
        child.kill_on_cancel(token);
    }
    let Some(stdout) = child.stdout.take() else {
        child.kill();
        return Err(MediaError::Spawn {
            tool: "ffprobe".into(),
            source: std::io::Error::other("the output pipe was not created"),
        });
    };
    let mut changes = Vec::new();
    let mut current: Option<Rational> = None;
    for line in BufReader::new(stdout).lines() {
        let Ok(line) = line else { break };
        let mut fields = line.trim().split(',');
        let (Some(pts), Some(sar)) = (fields.next(), fields.next()) else {
            continue;
        };
        let Ok(pts) = pts.parse::<i64>() else {
            continue;
        };
        let sar = reduced_sar(sar);
        match current {
            Some(from) if from != sar => {
                changes.push(AspectChange { pts, from, to: sar });
                current = Some(sar);
            }
            Some(_) => {}
            None => current = Some(sar),
        }
    }
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return Err(MediaError::Cancelled);
    }
    child.finish()?;
    Ok(changes)
}

/// Refuse a video whose pixel aspect ratio changes part-way through, with a
/// [`MediaError::StreamFormatChanges`] that says where. Squeezing every
/// frame into the first ratio would distort the parts that differ, and
/// letterboxing them is a creative choice, not a restoration.
///
/// # Errors
///
/// [`MediaError::StreamFormatChanges`] at the first change; whatever
/// [`scan_aspect_changes`] fails with.
pub fn check_constant_aspect(
    tools: &FfmpegTools,
    card: &ProbeCard,
    cancel: Option<&CancelToken>,
) -> Result<()> {
    let changes = scan_aspect_changes(tools, card, cancel)?;
    match changes.first() {
        None => Ok(()),
        Some(first) => Err(aspect_change_error(card, first, changes.len())),
    }
}

fn aspect_change_error(card: &ProbeCard, first: &AspectChange, count: usize) -> MediaError {
    let tb = card.video.time_base;
    let start = card.container.start_time_s.unwrap_or(0.0);
    #[allow(
        clippy::cast_precision_loss,
        reason = "timestamps in ticks stay far below 2^53 (millennia at any real time base), where f64 is exact"
    )]
    let at_s = (first.pts as f64 * tb.as_f64() - start).max(0.0);
    let more = match count {
        1 => String::new(),
        2 => " and changes once more later".to_string(),
        n => format!(" and changes {} more times later", n - 1),
    };
    MediaError::StreamFormatChanges {
        at_s,
        detail: format!(
            "the pixel aspect ratio switches from {}:{} to {}:{}{more}, and one output can have only one",
            first.from.num, first.from.den, first.to.num, first.to.den
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A resumed deinterlaced decode must start a whole source frame
    /// before the frame asked for.
    #[test]
    fn deinterlacing_needs_a_source_frame_of_history() {
        use crate::analyze::Parity;
        let bwdif = |field_rate| {
            Some(Deinterlace {
                field_rate,
                parity: Parity::Tff,
                only_flagged: false,
                inverse_telecine: false,
            })
        };
        assert_eq!(history_frames(None), 0);
        assert_eq!(history_frames(bwdif(false)), 1);
        assert_eq!(history_frames(bwdif(true)), 3);
    }

    /// The shift is in the timeline's ticks whatever the time base after
    /// the deinterlacer: bwdif at field rate halves 1/25 to 1/50, where 3
    /// ticks of 1/25 are 6. Adding 3 there, as the filter once did, moved
    /// the frames half as far, and negative timestamps stayed negative.
    #[test]
    fn the_shift_is_counted_in_the_timelines_ticks() {
        assert_eq!(
            shift_filter(3, Rational::new(1, 25)),
            "setpts=round(PTS+(3*1/25)/TB)"
        );
        let Ok(tools) = FfmpegTools::locate(&crate::tools::LocateOptions::standard()) else {
            return eprintln!("skipped: no FFmpeg");
        };
        let graph = format!(
            "testsrc=size=64x48:rate=25:duration=0.2,setfield=tff,\
             bwdif=mode=send_field:parity=tff,{}",
            shift_filter(3, Rational::new(1, 25))
        );
        let mut cmd = tools.ffprobe_command();
        cmd.args(["-v", "error", "-f", "lavfi", "-i", &graph])
            .args(["-show_entries", "frame=pts", "-of", "csv=p=0"]);
        let out = crate::process::run_capture("ffprobe", cmd, Duration::from_secs(60)).unwrap();
        let pts: Vec<i64> = String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter_map(|l| l.trim().trim_end_matches(',').parse().ok())
            .collect();
        assert_eq!(pts[..4], [6, 7, 8, 9], "{pts:?}");
    }

    #[test]
    fn sample_aspect_ratios_are_compared_reduced() {
        assert_eq!(reduced_sar("32:30"), Rational::new(16, 15));
        assert_eq!(reduced_sar("64:45"), Rational::new(64, 45));
        // Unspecified means square to every player.
        assert_eq!(reduced_sar("0:1"), Rational::new(1, 1));
        assert_eq!(reduced_sar("N/A"), Rational::new(1, 1));
    }
}
