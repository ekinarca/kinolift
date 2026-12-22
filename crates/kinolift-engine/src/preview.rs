//! A still preview: one frame of a video through a frame processor, next to
//! the same frame as the source has it, with the time it took and what the
//! whole job would take.
//!
//! The frame goes through exactly what a job does to it: the job's probe,
//! its deinterlacing decision (the same scan of the whole file), the job's
//! decoder with the source's colour conversion and orientation, and the
//! processor the job would build. Only the analysis differs: a job decodes
//! the whole video once to time every frame, which takes minutes for a long
//! film. A preview copies a few seconds around the chosen moment out of the
//! source, packets as they are (no re-encoding), and analyses and decodes
//! only those. The copy starts at a keyframe, so every frame in it decodes
//! as it does in the full video, and it holds enough frames before the
//! chosen one for the deinterlacer's history.
//!
//! [`write_png`] writes a frame (or a [`side_by_side`] or [`split`]
//! comparison) as a PNG with FFmpeg: 16 bits per channel at full size, or 8
//! bits fitted into a width for a chat window, with square pixels and the
//! source's colour description.

use crate::cleanup::Registration;
use crate::output;
use crate::processor::{FrameProcessor, Prepare, ProcessorError, frame_bytes};
use crate::{DeinterlaceMode, Engine, EngineError, JobSpec, caused_by_cancel, check_cancel};
use kinolift_media::analyze::{self, AnalyzeOptions, Deinterlace};
use kinolift_media::color::ColorInfo;
use kinolift_media::decode::{DecodeOptions, Decoder};
use kinolift_media::probe::{ProbeOptions, Rational};
use kinolift_media::timeline::Timeline;
use kinolift_media::{CancelToken, FfmpegTools, MediaError, ProbeCard};
use kinolift_proto::{Event, Finding, SourceSummary, Stage};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::io::{Read, Write as _};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Where the default preview frame sits, as a share of the video's length:
/// past opening titles and black, in the programme itself.
pub const DEFAULT_POSITION: f64 = 0.10;

/// Seconds copied after the chosen frame: the deinterlacer reads the next
/// field, inverse telecine a whole five-frame cycle.
const TAIL_S: f64 = 1.0;

/// Seconds copied before the chosen frame, first try, for files with an
/// index (MP4, MOV, Matroska): the copy starts at the keyframe before this
/// point anyway.
const LEAD_S: [f64; 3] = [2.0, 8.0, 30.0];

/// The same for files without an index (MPEG-TS, MPEG-PS), where a seek
/// lands on any packet and nothing decodes until the next keyframe.
const LEAD_UNINDEXED_S: [f64; 2] = [8.0, 30.0];

/// A first frame faster than this is timed again on a few more frames, so
/// the estimate leaves out the warm-up (shader compilation, first
/// allocations); a slower one is taken as it is.
const STEADY_BUDGET: Duration = Duration::from_secs(2);

/// How long a PNG write may take before FFmpeg counts as stuck.
const PNG_TIMEOUT: Duration = Duration::from_secs(300);

/// The latest moment a preview takes, seconds: about 116 days, past any
/// real video, and small enough to print and compute with.
const LATEST_MOMENT_S: f64 = 1e7;

/// A window's frame rate that differs from the rate the file states by
/// more than this share means the source's rate varies.
const RATE_TOLERANCE: f64 = 0.03;

/// Frames copied beyond the moment's in a raw stream, besides
/// [`TAIL_S`]: room for pictures stored ahead of their display (B-frames).
const REORDER_FRAMES: u64 = 16;

/// Which frame to preview.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreviewAt {
    /// [`DEFAULT_POSITION`] into the video (its start when the length is
    /// unknown).
    #[default]
    Default,
    /// This many seconds after the video's first frame.
    Seconds(f64),
    /// The frame with this index, counted from 0 at the source's frame
    /// rate.
    Frame(u64),
}

/// What to preview.
#[derive(Debug, Clone, PartialEq)]
pub struct PreviewSpec {
    /// The source video.
    pub input: PathBuf,
    /// The video stream, as [`JobSpec::video_stream`].
    pub video_stream: Option<u32>,
    /// Which frame.
    pub at: PreviewAt,
    /// Deinterlacing, as [`JobSpec::deinterlace`].
    pub deinterlace: DeinterlaceMode,
}

impl PreviewSpec {
    /// A preview of the default frame of `input`, with default settings.
    pub fn new(input: impl Into<PathBuf>) -> Self {
        Self {
            input: input.into(),
            video_stream: None,
            at: PreviewAt::Default,
            deinterlace: DeinterlaceMode::Auto,
        }
    }
}

/// A frame as processors see it: packed RGB, 16 bits per channel, little
/// endian (`rgb48le`), full range, in the source's colour space.
#[derive(Clone, PartialEq, Eq)]
pub struct Rgb48Image {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The pixels' aspect ratio (1:1 for square pixels).
    pub sar: Rational,
    /// `width` × `height` × 6 bytes.
    pub data: Vec<u8>,
}

impl std::fmt::Debug for Rgb48Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rgb48Image")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("sar", &self.sar)
            .finish_non_exhaustive()
    }
}

impl Rgb48Image {
    /// The size the picture is shown at: its width stretched or squeezed
    /// by the pixel aspect ratio, never fewer lines (what players do).
    pub fn display_size(&self) -> (u32, u32) {
        display_size(self.width, self.height, self.sar)
    }

    /// The 16-bit sample at `x`, `y`, channel `c` (0 red, 1 green, 2 blue).
    #[cfg(test)]
    fn sample(&self, x: u32, y: u32, c: usize) -> u16 {
        let at = (y as usize * self.width as usize + x as usize) * 6 + c * 2;
        u16::from_le_bytes([self.data[at], self.data[at + 1]])
    }
}

/// `width` × `height` pixels of aspect `sar`, as shown.
fn display_size(width: u32, height: u32, sar: Rational) -> (u32, u32) {
    if sar.num <= 0 || sar.den <= 0 || sar.num == sar.den {
        return (width, height);
    }
    let shown = (i64::from(width) * sar.num + sar.den / 2) / sar.den;
    (u32::try_from(shown.max(1)).unwrap_or(width), height)
}

/// How long the preview took, and the time per frame its estimate uses.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreviewTiming {
    /// Building the processor (loading the model), seconds.
    pub prepare_s: f64,
    /// Finding the frame: the deinterlacing scan, copying and analysing
    /// the window around it, decoding it; seconds.
    pub decode_s: f64,
    /// The first frame through the processor, warm-up included, seconds.
    pub first_frame_s: f64,
    /// Seconds per frame once the processor runs, as the estimate uses it.
    pub per_frame_s: f64,
    /// How many frames after the first `per_frame_s` was measured on; 0
    /// when it is the first frame's time (a slow processor, timed once).
    pub timed_frames: u32,
    /// The whole preview, seconds.
    pub total_s: f64,
}

/// What the whole job would take, from the preview's measurements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobEstimate {
    /// Frames the job would produce: the container's count, or its length
    /// times its frame rate, after deinterlacing (twice as many at field
    /// rate, four in five after inverse telecine).
    pub frames: u64,
    /// Whether the source's frame rate varies, so that `frames` (and with
    /// it the time) comes from the higher of the rate the file states and
    /// the rate measured around the preview's frame: the job may well have
    /// fewer frames and take less time.
    pub rate_varies: bool,
    /// The model's share: `frames` × [`PreviewTiming::per_frame_s`],
    /// seconds.
    pub render_s: f64,
    /// The job's analysis, a full decode of the source, at the decoding
    /// speed measured on the preview's window; seconds. `None` when the
    /// window was too short to measure it.
    pub analysis_s: Option<f64>,
    /// `render_s` plus `analysis_s`, seconds.
    pub total_s: f64,
    /// How the numbers above were computed, in words.
    pub method: String,
}

/// One frame before and after processing.
#[derive(Debug, Clone)]
pub struct Preview {
    /// The source.
    pub source: SourceSummary,
    /// When the frame is shown, seconds after the video's first frame.
    pub time_s: f64,
    /// Its index among the frames the job would produce.
    pub frame: u64,
    /// Whether `frame` is exact: it is near the start of the video, where
    /// the frames before it are counted, or the frame rate is constant.
    /// Otherwise it is the time times the frame rate the file states.
    pub frame_exact: bool,
    /// The source's frame, resized to the processed frame's size with a
    /// Lanczos filter, for a side-by-side comparison at equal size.
    pub before: Rgb48Image,
    /// The processed frame.
    pub after: Rgb48Image,
    /// The size of the decoded frame (upright, after deinterlacing).
    pub input_size: (u32, u32),
    /// The source's colour description, which both frames are in.
    pub color: ColorInfo,
    /// What the processor does (as in the job's plan).
    pub processor: String,
    /// The deinterlacing filter applied, when one is.
    pub deinterlace: Option<String>,
    /// How long each step took.
    pub timing: PreviewTiming,
    /// What the whole job would take; `None` when the video's length is
    /// not known.
    pub estimate: Option<JobEstimate>,
    /// What the user should know: the processor's setup and what it
    /// noticed, the deinterlacing decision, the probe's findings.
    pub findings: Vec<Finding>,
}

impl Engine {
    /// Render one frame of `spec`'s video through the processor `prepare`
    /// builds, as a job would.
    ///
    /// Emits [`Event::Stage`] events as it goes ([`Stage::Probe`],
    /// [`Stage::Prepare`], [`Stage::Scan`], [`Stage::Analyze`] for the
    /// window, [`Stage::Render`]), the source and the findings; no final
    /// event.
    ///
    /// # Errors
    ///
    /// As a job's probe, processor setup and decode; `time_out_of_range`
    /// when the moment asked for is not in the video; `cancelled`.
    pub fn preview(
        &self,
        spec: &PreviewSpec,
        prepare: Prepare<'_>,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Preview, EngineError> {
        let registration = Registration::new();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            self.make_preview(spec, prepare, &registration, cancel, emit)
        }));
        let result = match outcome {
            Ok(result) => result,
            Err(payload) => Err(EngineError::Internal(format!(
                "panic: {}",
                crate::render::panic_message(payload.as_ref())
            ))),
        };
        result.map_err(|e| {
            if caused_by_cancel(&e, cancel) {
                EngineError::Cancelled
            } else {
                e
            }
        })
    }

    fn make_preview(
        &self,
        spec: &PreviewSpec,
        prepare: Prepare<'_>,
        registration: &Registration,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Preview, EngineError> {
        let started = Instant::now();
        let mut findings = Vec::new();
        // Every event goes out as it comes; the findings are kept for the
        // result too.
        let mut note = |e: Event| {
            if let Event::Finding(f) = &e {
                findings.push(f.clone());
            }
            emit(e);
        };
        // The job's own steps take a job's request; only these fields count.
        let job = JobSpec {
            video_stream: spec.video_stream,
            deinterlace: spec.deinterlace,
            ..JobSpec::new(&spec.input, PathBuf::new())
        };
        output::check_input(&spec.input)?;
        let card = self.probe(&job, cancel, &mut note)?;
        card.check_supported()?;
        let moment = Moment::of(&card, spec.at)?;
        check_cancel(cancel)?;

        let prepare_started = Instant::now();
        let mut processor = build(prepare, &card, cancel, &mut note)?;
        let prepare_s = prepare_started.elapsed().as_secs_f64();

        let decode_started = Instant::now();
        let work = crate::work_dir(registration)?;
        let deinterlace = self.decide_deinterlace(&job, &card, work.path(), cancel, &mut note)?;
        note(Event::Stage {
            stage: Stage::Analyze,
        });
        let window = Window::find(
            &self.tools,
            &card,
            &moment,
            deinterlace,
            work.path(),
            cancel,
        )?;
        let (source_frame, (out_w, out_h)) = decode_frame(
            &self.tools,
            &window,
            deinterlace,
            &card.video.color,
            processor.as_ref(),
            cancel,
        )?;
        let decode_s = decode_started.elapsed().as_secs_f64();
        check_cancel(cancel)?;

        note(Event::Stage {
            stage: Stage::Render,
        });
        let (in_w, in_h) = (source_frame.width, source_frame.height);
        let timed = time_processor(
            processor.as_mut(),
            &source_frame.data,
            (in_w, in_h),
            frame_bytes(out_w, out_h),
        )?;
        for f in processor.finish() {
            note(Event::Finding(f));
        }
        check_cancel(cancel)?;
        // Both at the output's size and pixel shape, for comparison: the
        // shape the processor planned, as a job writes it.
        let sar = crate::output_sar(
            processor.as_ref(),
            source_frame.sar,
            (in_w, in_h),
            (out_w, out_h),
        );
        let before = Rgb48Image {
            sar,
            ..resample(&source_frame, out_w, out_h)
        };
        let after = Rgb48Image {
            width: out_w,
            height: out_h,
            sar,
            data: timed.output,
        };
        let timing = PreviewTiming {
            prepare_s,
            decode_s,
            first_frame_s: timed.first_s,
            per_frame_s: timed.per_frame_s,
            timed_frames: timed.frames,
            total_s: started.elapsed().as_secs_f64(),
        };
        let estimate = estimate(&card, deinterlace, &timing, &window);
        Ok(Preview {
            source: crate::summary::source(&card),
            time_s: window.time_s,
            frame: window.frame,
            frame_exact: window.frame_exact,
            before,
            after,
            input_size: (in_w, in_h),
            color: card.video.color,
            processor: processor.describe(),
            deinterlace: deinterlace.map(|d| d.filter()),
            timing,
            estimate,
            findings,
        })
    }
}

/// Build the processor as a job does, reporting its setup.
fn build(
    prepare: Prepare<'_>,
    card: &ProbeCard,
    cancel: &CancelToken,
    note: &mut dyn FnMut(Event),
) -> Result<Box<dyn FrameProcessor>, EngineError> {
    note(Event::Stage {
        stage: Stage::Prepare,
    });
    let mut processor = prepare(card).map_err(EngineError::ProcessorSetup)?;
    for f in processor.setup_findings() {
        note(Event::Finding(f));
    }
    processor.bind_cancel(cancel.clone());
    check_cancel(cancel)?;
    Ok(processor)
}

/// Decode the window's frame to preview, as the job's decoder would; with
/// the size `processor` makes of it.
fn decode_frame(
    tools: &FfmpegTools,
    window: &Window,
    deinterlace: Option<Deinterlace>,
    color: &ColorInfo,
    processor: &dyn FrameProcessor,
    cancel: &CancelToken,
) -> Result<(Rgb48Image, (u32, u32)), EngineError> {
    let options = DecodeOptions {
        deinterlace,
        color: *color,
        start_frame: if window.seekable { window.index } else { 0 },
        threads: None,
        cancel: Some(cancel.clone()),
    };
    let mut decoder = Decoder::spawn(tools, &window.card, Arc::clone(&window.timeline), &options)?;
    let output = crate::output_size(&decoder, processor)?;
    let mut data = Vec::new();
    if !window.seekable {
        // Decoded from the first frame: pass over the ones before.
        for _ in 0..window.index {
            check_cancel(cancel)?;
            if decoder.next_frame(&mut data)?.is_none() {
                break;
            }
        }
    }
    match decoder.next_frame(&mut data)? {
        Some(frame) if frame.index == window.index => {}
        Some(frame) => {
            return Err(EngineError::Internal(format!(
                "the preview decoder delivered frame {} for frame {}",
                frame.index, window.index
            )));
        }
        None => {
            return Err(EngineError::Internal(
                "the preview decoder delivered no frame".into(),
            ));
        }
    }
    let image = Rgb48Image {
        width: decoder.width(),
        height: decoder.height(),
        sar: decoder.sar(),
        data,
    };
    Ok((image, output))
}

/// The moment to preview, on the source's clock.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(
    clippy::struct_field_names,
    reason = "every field is in seconds, and says so"
)]
struct Moment {
    /// Seconds after the video's first frame.
    offset_s: f64,
    /// The video's first frame on the source's clock, seconds.
    start_s: f64,
    /// The video's length, when known.
    duration_s: Option<f64>,
}

impl Moment {
    /// Where `at` is in `card`'s video.
    fn of(card: &ProbeCard, at: PreviewAt) -> Result<Self, EngineError> {
        let v = &card.video;
        #[allow(clippy::cast_precision_loss, reason = "a timestamp in seconds")]
        let start_s = v
            .start_pts
            .map(|p| p as f64 * v.time_base.as_f64())
            .or(card.container.start_time_s)
            .filter(|s| s.is_finite())
            .unwrap_or(0.0);
        let duration_s = v
            .duration_s
            .or(card.container.duration_s)
            .filter(|d| d.is_finite() && *d > 0.0);
        let rate = v
            .avg_frame_rate
            .or(v.frame_rate)
            .map(Rational::as_f64)
            .filter(|r| r.is_finite() && *r > 0.0);
        let offset_s = match at {
            PreviewAt::Default => duration_s.map_or(0.0, |d| d * DEFAULT_POSITION),
            PreviewAt::Seconds(s) => s,
            #[allow(clippy::cast_precision_loss, reason = "a frame index")]
            PreviewAt::Frame(n) => match rate {
                Some(rate) => n as f64 / rate,
                None => {
                    return Err(out_of_range(
                        format!("frame {n} cannot be found: the video does not state a frame rate"),
                        "Choose the frame by its time instead.",
                    ));
                }
            },
        };
        if !offset_s.is_finite() || offset_s < 0.0 {
            return Err(out_of_range(
                format!("{offset_s} s is not a time in the video"),
                "Give a time of 0 seconds or more.",
            ));
        }
        if offset_s > LATEST_MOMENT_S {
            return Err(out_of_range(
                format!("{} is not a time in any video", seconds_text(offset_s)),
                "Give the time in seconds after the first frame, or as h:mm:ss.",
            ));
        }
        if let Some(d) = duration_s
            && offset_s >= d
        {
            return Err(out_of_range(
                format!(
                    "{} is past the end of the video, which is {} long",
                    seconds_text(offset_s),
                    seconds_text(d)
                ),
                "Choose a time before the end; leave the time out for a frame a tenth of the way in.",
            ));
        }
        Ok(Self {
            offset_s,
            start_s,
            duration_s,
        })
    }

    /// The moment on the source's clock, seconds.
    fn absolute_s(&self) -> f64 {
        self.start_s + self.offset_s
    }

    /// Whether the window after the moment reaches the video's end.
    fn near_end(&self) -> bool {
        self.duration_s.is_some_and(|d| self.offset_s + TAIL_S >= d)
    }
}

fn out_of_range(message: String, hint: &str) -> EngineError {
    EngineError::InvalidRequest {
        code: "time_out_of_range",
        message,
        hint: hint.to_string(),
    }
}

/// Seconds as people read them: `12.5 s`, `1:02:03.5`.
fn seconds_text(s: f64) -> String {
    if !s.is_finite() || s > LATEST_MOMENT_S {
        // Hours and minutes of such a number help nobody.
        return format!("{s:.3e} s");
    }
    if s < 60.0 {
        return format!("{} s", trimmed(s, 3));
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "whole minutes of a finite, positive time"
    )]
    let minutes = (s / 60.0).floor() as u64;
    #[allow(clippy::cast_precision_loss, reason = "whole minutes")]
    let rest = s - minutes as f64 * 60.0;
    let secs = trimmed(rest, 3);
    let pad = if rest < 10.0 { "0" } else { "" };
    if minutes >= 60 {
        format!("{}:{:02}:{pad}{secs}", minutes / 60, minutes % 60)
    } else {
        format!("{minutes}:{pad}{secs}")
    }
}

/// `x` with at most `places` decimals and no trailing zeros.
fn trimmed(x: f64, places: usize) -> String {
    let text = format!("{x:.places$}");
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        text
    }
}

/// A few seconds of the source around the moment, copied, analysed, and
/// the place of the frame to preview in them.
struct Window {
    /// The copy, probed, with the source's colour description, orientation
    /// and field order (which the decoder and the analysis read from it).
    card: ProbeCard,
    /// Every frame of the copy, after deinterlacing.
    timeline: Arc<Timeline>,
    /// The frame to preview.
    index: usize,
    /// When it is shown, seconds after the video's first frame.
    time_s: f64,
    /// Its index among the whole video's frames.
    frame: u64,
    /// Whether `frame` is the job's own index: always for a window that
    /// starts at the file's beginning; for one that seeks, when the frame
    /// rate is constant.
    frame_exact: bool,
    /// Frames the analysis decoded per second, for the estimate; `None`
    /// when the window was too short to tell.
    decode_fps: Option<f64>,
    /// The window's own frame rate (after deinterlacing), when it differs
    /// from the rate the file states: the source's rate varies.
    varying_rate: Option<f64>,
    /// Whether the decoder may seek in the copy to reach the frame; a raw
    /// stream's times are guesses, so it is decoded from its first frame.
    seekable: bool,
}

/// Where a copy of the window begins.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Start {
    /// At the keyframe before this time on the source's clock.
    Seek(f64),
    /// At the beginning of the file, up to a second after the moment.
    Beginning,
    /// A raw stream's first this many packets, in the stream's own raw
    /// format: its packets carry no timestamps to cut at.
    Packets(u64),
    /// The source itself, not copied: a raw stream whose first packets did
    /// not reach the moment.
    Whole,
}

impl Start {
    /// Whether the window starts where the file does, so that its frames
    /// are numbered as the job's.
    fn starts_the_file(self) -> bool {
        !matches!(self, Start::Seek(_))
    }
}

impl Window {
    /// Copy the window around `moment` and find the frame in it, trying
    /// longer lead-ins when a copy turns out not to hold it (a long group
    /// of pictures, a file without an index), and finally the file from
    /// its beginning, which always does.
    fn find(
        tools: &FfmpegTools,
        card: &ProbeCard,
        moment: &Moment,
        deinterlace: Option<Deinterlace>,
        work: &Path,
        cancel: &CancelToken,
    ) -> Result<Self, EngineError> {
        let (starts, mut container) = starts(card, moment);
        let mut copies = Copies {
            tools,
            card,
            moment,
            work,
            cancel,
            made: 0,
        };
        let count = starts.len();
        for (n, start) in starts.into_iter().enumerate() {
            check_cancel(cancel)?;
            let mut last = n + 1 == count;
            if start == Start::Beginning {
                // Copying from the beginning of a video of unknown length
                // would copy all of it for a moment past its end: find its
                // end first, reading packets only.
                check_end(tools, card, moment, cancel)?;
            }
            let clip = copies.make(start, &mut container)?;
            if let Start::Packets(_) = start
                && same_size(&clip, &card.path)
            {
                // The packets copied are all there are: this is the file.
                last = true;
            }
            let found = Self::analyse(
                tools,
                card,
                &clip,
                moment,
                start,
                last,
                deinterlace,
                work,
                cancel,
            );
            let remove = |clip: &Path| {
                if start != Start::Whole {
                    let _ = std::fs::remove_file(clip);
                }
            };
            match found {
                Ok(Some(window)) => return Ok(window),
                Ok(None) if !last => {
                    tracing::debug!(
                        target: "kinolift_engine::preview",
                        ?start,
                        "the copied window does not hold the frame; copying more"
                    );
                    remove(&clip);
                }
                Ok(None) => break,
                Err(e) if last => return Err(unreadable_window(card, moment, e)),
                Err(e) => {
                    tracing::debug!(
                        target: "kinolift_engine::preview",
                        ?start,
                        error = %e,
                        "the copied window could not be analysed; copying more"
                    );
                    check_cancel(cancel)?;
                    remove(&clip);
                }
            }
            if last {
                break;
            }
        }
        Err(EngineError::InputUnreadable {
            path: card.path.clone(),
            detail: format!(
                "no frame could be decoded at {}",
                seconds_text(moment.offset_s)
            ),
        })
    }

    /// Analyse the copy `clip` and find the frame; `None` when the copy
    /// does not hold it with the frames around it that decoding needs. With
    /// `last` (no longer copy follows), a moment past the copy's last frame
    /// is past the video's end.
    #[allow(
        clippy::too_many_arguments,
        reason = "the window's inputs, all different"
    )]
    fn analyse(
        tools: &FfmpegTools,
        card: &ProbeCard,
        clip: &Path,
        moment: &Moment,
        start: Start,
        last: bool,
        deinterlace: Option<Deinterlace>,
        work: &Path,
        cancel: &CancelToken,
    ) -> Result<Option<Self>, EngineError> {
        let copy = if start == Start::Whole {
            card.clone()
        } else {
            let copy = kinolift_media::probe::probe_until(
                tools,
                clip,
                &ProbeOptions::default(),
                Some(cancel),
            )?;
            like_source(copy, card)
        };
        // A copy from the beginning may have been moved to start at 0 (the
        // muxer does that with negative timestamps); one that seeks keeps
        // the source's clock.
        let shift = match start {
            Start::Seek(_) => 0.0,
            _ => start_s(&copy) - start_s(card),
        };
        let target = moment.absolute_s() + shift;
        if start == Start::Beginning
            && last
            && let Some(end) = copy.video.duration_s.or(copy.container.duration_s)
            && target > start_s(&copy) + end + 1.0
        {
            // The copy holds the whole video and its length says the moment
            // is well past it: no need to decode it to tell.
            return Err(past_the_end(moment, end));
        }
        let started = Instant::now();
        let analysis = analyze::analyze(
            tools,
            &copy,
            work,
            &AnalyzeOptions {
                deinterlace,
                scene_scores: false,
                cancel: Some(cancel),
                ..AnalyzeOptions::default()
            },
            &mut |_| {},
        )?;
        let analysed_s = started.elapsed().as_secs_f64();
        let timeline = analysis.timeline;
        if timeline.is_empty() {
            return Ok(None);
        }
        let final_frame = timeline.len() - 1;
        #[allow(clippy::cast_precision_loss, reason = "a timestamp in seconds")]
        let end = timeline.end_pts().map_or_else(
            || timeline.seconds(final_frame),
            |p| p as f64 * timeline.time_base.as_f64(),
        );
        if target >= end {
            // Past the copy's last frame: past the video's end when nothing
            // longer is left to copy.
            return if last {
                Err(past_the_end(moment, end - shift - moment.start_s))
            } else {
                Ok(None)
            };
        }
        if matches!(start, Start::Packets(_))
            && !last
            && timeline.seconds(final_frame) < target + TAIL_S / 2.0
        {
            // Cut too soon after the moment for the deinterlacer's next
            // fields or pictures stored ahead: take more.
            return Ok(None);
        }
        // The frame on screen at the moment: the last one shown at or
        // before it (half a millisecond allows for Matroska's rounding).
        let shown = (0..timeline.len())
            .rev()
            .find(|&i| timeline.seconds(i) <= target + 0.0005);
        let index = match (shown, start) {
            (Some(i), _) => i,
            (None, Start::Seek(_)) => return Ok(None),
            // Before the first decodable frame of the file: that frame.
            (None, _) => 0,
        };
        if let Start::Seek(_) = start {
            let history = history_frames(deinterlace);
            let after_needed = !moment.near_end() && deinterlace.is_some();
            // Decoding started at or before the moment only if the frame
            // found is close to it; a copy that decoded nothing until well
            // after the moment finds an early frame of the wrong scene.
            let gap = target - timeline.seconds(index);
            if index < history || (after_needed && index + 1 >= timeline.len()) || gap > 1.0 {
                return Ok(None);
            }
        }
        #[allow(clippy::cast_precision_loss, reason = "a frame count")]
        let decode_fps =
            (timeline.len() >= 24 && analysed_s > 0.0).then(|| timeline.len() as f64 / analysed_s);
        let time_s = (timeline.seconds(index) - shift - moment.start_s).max(0.0);
        let Numbering {
            frame,
            frame_exact,
            varying_rate,
        } = Numbering::of(&timeline, card, deinterlace, start, index, time_s);
        Ok(Some(Self {
            card: copy,
            timeline: Arc::new(timeline),
            index,
            time_s,
            frame,
            frame_exact,
            decode_fps,
            varying_rate,
            seekable: !matches!(start, Start::Packets(_) | Start::Whole),
        }))
    }
}

/// Where the window's frame is among the whole video's frames.
struct Numbering {
    frame: u64,
    frame_exact: bool,
    varying_rate: Option<f64>,
}

impl Numbering {
    /// The number of frame `index` of `timeline`, shown `time_s` after the
    /// video's first frame, in a window that began at `start`; and whether
    /// the window's rate says the source's varies.
    fn of(
        timeline: &Timeline,
        card: &ProbeCard,
        deinterlace: Option<Deinterlace>,
        start: Start,
        index: usize,
        time_s: f64,
    ) -> Self {
        let stated_fps = stated_rate(card, deinterlace);
        let measured_fps = (timeline.len() >= 8)
            .then(|| timeline.average_rate())
            .flatten()
            .map(Rational::as_f64)
            .filter(|r| r.is_finite() && *r > 0.0);
        let varying_rate = match (stated_fps, measured_fps) {
            (Some(s), Some(m)) if (m / s - 1.0).abs() > RATE_TOLERANCE => Some(m),
            _ => None,
        };
        if start.starts_the_file() {
            return Self {
                frame: index as u64,
                frame_exact: true,
                varying_rate,
            };
        }
        let rate = stated_fps.or_else(|| {
            timeline
                .nominal_rate()
                .or_else(|| timeline.average_rate())
                .map(Rational::as_f64)
                .filter(|r| r.is_finite() && *r > 0.0)
        });
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a non-negative frame number"
        )]
        let frame = rate.map_or(0, |r| (time_s * r).round().max(0.0) as u64);
        Self {
            frame,
            frame_exact: rate.is_some() && varying_rate.is_none(),
            varying_rate,
        }
    }
}

/// The copies a window may take, in order, and the container the first is
/// made in.
fn starts(card: &ProbeCard, moment: &Moment) -> (Vec<Start>, Container) {
    let raw = analyze::duration_is_estimated(&card.container.format);
    if raw && let Some(muxer) = raw_muxer(&card.video.codec) {
        // A raw stream's times are guesses from its bit rate, and seeking
        // in one guesses too; its packets carry no timestamps, so a copy is
        // cut by count, and a copy that ends too early is followed by the
        // file itself.
        let mut starts: Vec<Start> = raw_packets(card, moment)
            .map(Start::Packets)
            .into_iter()
            .collect();
        starts.push(Start::Whole);
        return (starts, Container::Raw(muxer));
    }
    let mut starts = Vec::new();
    if !raw {
        let leads: &[f64] = if unindexed(&card.container.format) {
            &LEAD_UNINDEXED_S
        } else {
            &LEAD_S
        };
        for lead in leads {
            // Within a lead-in of the start, the beginning is as quick.
            if moment.offset_s > lead + 1.0 {
                starts.push(Start::Seek(moment.absolute_s() - lead));
            }
        }
    }
    starts.push(Start::Beginning);
    (starts, Container::Matroska)
}

/// Makes the copies of one window, numbered in the work folder.
struct Copies<'a> {
    tools: &'a FfmpegTools,
    card: &'a ProbeCard,
    moment: &'a Moment,
    work: &'a Path,
    cancel: &'a CancelToken,
    made: u32,
}

impl Copies<'_> {
    /// The copy for `start` in `container` (Matroska turns into NUT for a
    /// codec Matroska cannot hold); the source itself for [`Start::Whole`].
    fn make(&mut self, start: Start, container: &mut Container) -> Result<PathBuf, EngineError> {
        if start == Start::Whole {
            return Ok(self.card.path.clone());
        }
        let clip = self.next(*container);
        let copied = copy_window(
            self.tools,
            self.card,
            self.moment,
            start,
            &clip,
            *container,
            self.cancel,
        );
        match copied {
            Ok(()) => Ok(clip),
            // Matroska takes nearly every codec; NUT takes the rest.
            Err(EngineError::Media(MediaError::ToolFailed { .. }))
                if *container == Container::Matroska =>
            {
                let _ = std::fs::remove_file(&clip);
                *container = Container::Nut;
                let clip = self.next(*container);
                copy_window(
                    self.tools,
                    self.card,
                    self.moment,
                    start,
                    &clip,
                    *container,
                    self.cancel,
                )?;
                Ok(clip)
            }
            Err(e) => Err(e),
        }
    }

    fn next(&mut self, container: Container) -> PathBuf {
        let clip = self.work.join(format!(
            "window-{}.{}",
            self.made,
            container.extension(&self.card.path)
        ));
        self.made += 1;
        clip
    }
}

/// The frame rate the file states, after deinterlacing, frames per
/// second.
fn stated_rate(card: &ProbeCard, deinterlace: Option<Deinterlace>) -> Option<f64> {
    let v = &card.video;
    let rate = v
        .avg_frame_rate
        .or(v.frame_rate)
        .filter(|r| r.num > 0 && r.den > 0)?;
    let rate = deinterlace.map_or(rate, |d| d.output_rate(rate)).as_f64();
    (rate.is_finite() && rate > 0.0).then_some(rate)
}

/// `time_out_of_range` for a moment past a video that ends `end_s` after
/// its first frame.
fn past_the_end(moment: &Moment, end_s: f64) -> EngineError {
    out_of_range(
        format!(
            "{} is past the end of the video, which is {} long",
            seconds_text(moment.offset_s),
            seconds_text(end_s.max(0.0))
        ),
        "Choose a time before the end; leave the time out for a frame a tenth of the way in.",
    )
}

/// A window that could not be read, said of the source (never of the
/// preview's own copy, which the user has never heard of).
fn unreadable_window(card: &ProbeCard, moment: &Moment, error: EngineError) -> EngineError {
    match error {
        EngineError::Cancelled
        | EngineError::InvalidRequest {
            code: "time_out_of_range",
            ..
        } => error,
        other => {
            tracing::debug!(
                target: "kinolift_engine::preview",
                error = %other,
                "the preview's window could not be read"
            );
            EngineError::InputUnreadable {
                path: card.path.clone(),
                detail: format!(
                    "the frames up to {} could not be read for the preview ({})",
                    seconds_text(moment.offset_s),
                    other.code()
                ),
            }
        }
    }
}

/// When the video's length is unknown, check that the moment is before the
/// end of its packets, reading their timestamps only (no decoding, nothing
/// written).
fn check_end(
    tools: &FfmpegTools,
    card: &ProbeCard,
    moment: &Moment,
    cancel: &CancelToken,
) -> Result<(), EngineError> {
    if moment.duration_s.is_some() || moment.offset_s <= 0.0 {
        return Ok(());
    }
    let Some(end) = packets_end(tools, card, cancel)? else {
        return Ok(());
    };
    if moment.absolute_s() >= end {
        return Err(past_the_end(moment, end - moment.start_s));
    }
    Ok(())
}

/// The end of the video stream's last packet on the source's clock,
/// seconds; `None` when the packets carry no timestamps.
fn packets_end(
    tools: &FfmpegTools,
    card: &ProbeCard,
    cancel: &CancelToken,
) -> Result<Option<f64>, EngineError> {
    check_cancel(cancel)?;
    let mut cmd = tools.ffprobe_command();
    cmd.args(["-select_streams", &card.video.index.to_string()])
        .args(["-show_entries", "packet=pts_time,duration_time"])
        .args(["-of", "csv=p=0"])
        .arg(&card.path);
    isolate(&mut cmd);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut child = cmd.spawn().map_err(|source| {
        EngineError::Media(MediaError::Spawn {
            tool: "ffprobe".into(),
            source,
        })
    })?;
    let stdout = child.stdout.take();
    let child = Arc::new(Mutex::new(child));
    let _hook = {
        let child = Arc::clone(&child);
        cancel.on_cancel(move || kill(&child))
    };
    let mut end: Option<f64> = None;
    if let Some(stdout) = stdout {
        use std::io::BufRead as _;
        for line in std::io::BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            let mut fields = line.split(',');
            let pts = fields.next().and_then(|f| f.trim().parse::<f64>().ok());
            let duration = fields
                .next()
                .and_then(|f| f.trim().parse::<f64>().ok())
                .unwrap_or(0.0);
            if let Some(pts) = pts.filter(|p| p.is_finite()) {
                let stop = pts + duration.max(0.0);
                end = Some(end.map_or(stop, |e: f64| e.max(stop)));
            }
        }
    }
    let _ = lock(&child).wait();
    check_cancel(cancel)?;
    Ok(end)
}

/// The packets to copy of a raw stream for the frame at `moment`: those up
/// to a second after it at the highest rate the stream states, and a few
/// more for pictures stored ahead of their display; `None` when the
/// stream states no rate.
fn raw_packets(card: &ProbeCard, moment: &Moment) -> Option<u64> {
    let v = &card.video;
    let rate = [v.frame_rate, v.avg_frame_rate]
        .into_iter()
        .flatten()
        .filter(|r| r.num > 0 && r.den > 0)
        .map(Rational::as_f64)
        .fold(None, |best: Option<f64>, r| {
            Some(best.map_or(r, |b| b.max(r)))
        })?;
    let frames = ((moment.offset_s + TAIL_S) * rate).ceil();
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a positive frame count, checked finite"
    )]
    (frames.is_finite() && frames >= 0.0).then(|| frames as u64 + REORDER_FRAMES)
}

/// Whether two files are the same size (a raw copy of every packet is the
/// file again, byte for byte).
fn same_size(a: &Path, b: &Path) -> bool {
    match (std::fs::metadata(a), std::fs::metadata(b)) {
        (Ok(a), Ok(b)) => a.len() >= b.len(),
        _ => false,
    }
}

/// The video's first frame on `card`'s clock, seconds.
fn start_s(card: &ProbeCard) -> f64 {
    let v = &card.video;
    #[allow(clippy::cast_precision_loss, reason = "a timestamp in seconds")]
    v.start_pts
        .map(|p| p as f64 * v.time_base.as_f64())
        .or(card.container.start_time_s)
        .filter(|s| s.is_finite())
        .unwrap_or(0.0)
}

/// Whether files of this container have no index, so a seek lands on any
/// packet rather than on a keyframe.
fn unindexed(format: &str) -> bool {
    format
        .split(',')
        .any(|f| matches!(f.trim(), "mpegts" | "mpeg" | "mpegvideo" | "vob" | "dvd"))
}

/// The FFmpeg muxer that writes a raw elementary stream of `codec` as the
/// raw demuxers read it.
fn raw_muxer(codec: &str) -> Option<&'static str> {
    Some(match codec {
        "h264" => "h264",
        "hevc" => "hevc",
        "vvc" => "vvc",
        "mpeg1video" => "mpeg1video",
        "mpeg2video" => "mpeg2video",
        "mpeg4" => "m4v",
        "cavs" => "cavsvideo",
        _ => return None,
    })
}

/// Frames that must come before the previewed one for the deinterlacer to
/// make it as in a job: none without deinterlacing, one source frame at
/// frame rate (two output frames' worth at field rate, plus one), and a
/// whole five-frame cycle for inverse telecine.
fn history_frames(deinterlace: Option<Deinterlace>) -> usize {
    match deinterlace {
        None => 0,
        Some(d) if d.inverse_telecine => 5,
        Some(d) if d.field_rate => 3,
        Some(_) => 1,
    }
}

/// The copy's card with what the copy may have lost taken from the
/// source's: the colour description (a container can drop tags, and
/// untagged colour is inferred from the source), the orientation (the
/// display matrix), the field order and the HDR description.
fn like_source(mut copy: ProbeCard, card: &ProbeCard) -> ProbeCard {
    let (v, s) = (&mut copy.video, &card.video);
    v.color = s.color;
    v.orientation = s.orientation;
    v.rotation_ccw = s.rotation_ccw;
    v.field_order = s.field_order;
    v.hdr.clone_from(&s.hdr);
    v.dolby_vision.clone_from(&s.dolby_vision);
    v.hdr10_plus = s.hdr10_plus;
    copy
}

/// The container a window is copied into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Container {
    Matroska,
    Nut,
    /// A raw elementary stream, by this muxer, as the source is.
    Raw(&'static str),
}

impl Container {
    /// The copy's file extension; a raw copy keeps the source's, which the
    /// raw demuxers recognise it by.
    fn extension(self, source: &Path) -> String {
        match self {
            Container::Matroska => "mkv".into(),
            Container::Nut => "nut".into(),
            Container::Raw(muxer) => source
                .extension()
                .and_then(|e| e.to_str())
                .filter(|e| !e.is_empty() && e.chars().all(|c| c.is_ascii_alphanumeric()))
                .map_or_else(|| muxer.to_string(), str::to_ascii_lowercase),
        }
    }

    fn muxer(self) -> &'static str {
        match self {
            Container::Matroska => "matroska",
            Container::Nut => "nut",
            Container::Raw(muxer) => muxer,
        }
    }
}

/// Copy the video stream's packets from `start` to a second after the
/// moment into `clip`, keeping the source's timestamps (a raw stream has
/// none: its first packets are copied by count).
fn copy_window(
    tools: &FfmpegTools,
    card: &ProbeCard,
    moment: &Moment,
    start: Start,
    clip: &Path,
    container: Container,
    cancel: &CancelToken,
) -> Result<(), EngineError> {
    let input = std::path::absolute(&card.path).map_err(|source| {
        EngineError::Media(MediaError::Io {
            action: "cannot open",
            path: card.path.clone(),
            source,
        })
    })?;
    let mut cmd = tools.ffmpeg_command();
    let mut packets = None;
    match start {
        Start::Seek(at) => {
            // Absolute, on the source's clock, as the job's decoder seeks.
            cmd.args([
                "-copyts",
                "-seek_timestamp",
                "1",
                "-ss",
                &format!("{at:.6}"),
            ]);
            let length = moment.absolute_s() - at + TAIL_S;
            cmd.args(["-t", &format!("{:.6}", length.max(TAIL_S))]);
        }
        Start::Beginning => {
            let file_start = card
                .container
                .start_time_s
                .unwrap_or(0.0)
                .min(moment.start_s);
            let length = moment.absolute_s() - file_start + TAIL_S;
            cmd.args(["-copyts", "-t", &format!("{:.6}", length.max(TAIL_S))]);
        }
        Start::Packets(n) => packets = Some(n),
        Start::Whole => {
            return Err(EngineError::Internal(
                "the source itself is not copied".into(),
            ));
        }
    }
    cmd.arg("-i")
        .arg(&input)
        .args(["-map", &format!("0:{}", card.video.index)])
        .args(["-c", "copy", "-an", "-sn", "-dn", "-map_chapters", "-1"]);
    if let Some(n) = packets {
        cmd.args(["-frames:v", &n.to_string()]);
    }
    cmd.args(["-f", container.muxer(), "-y"]).arg(clip);
    run_tool(cmd, None, cancel, None)
}

/// A processed frame and how long processing took.
struct Timed {
    output: Vec<u8>,
    first_s: f64,
    per_frame_s: f64,
    frames: u32,
}

/// Run `input` through `processor`, timing it: once, and when that was
/// quick, on a few more copies of the frame, so the time per frame leaves
/// out the warm-up and, for a pipelined processor, counts frames in flight
/// together as a job does.
fn time_processor(
    processor: &mut dyn FrameProcessor,
    input: &[u8],
    (width, height): (u32, u32),
    expected: usize,
) -> Result<Timed, EngineError> {
    let depth = processor.depth().max(1);
    let mut output = Vec::new();
    let first = Instant::now();
    if depth > 1 {
        processor.submit(input.to_vec(), width, height)?;
        processor.receive(&mut output)?;
    } else {
        processor.process(input, width, height, &mut output)?;
    }
    let first_s = first.elapsed().as_secs_f64();
    check_size(processor, &output, expected)?;
    if first.elapsed() >= STEADY_BUDGET {
        return Ok(Timed {
            output,
            first_s,
            per_frame_s: first_s,
            frames: 0,
        });
    }
    let more = depth.clamp(2, 4);
    let mut scratch = Vec::new();
    let steady = Instant::now();
    if depth > 1 {
        for _ in 0..more {
            processor.submit(input.to_vec(), width, height)?;
        }
        for _ in 0..more {
            processor.receive(&mut scratch)?;
            check_size(processor, &scratch, expected)?;
        }
    } else {
        for _ in 0..more {
            processor.process(input, width, height, &mut scratch)?;
            check_size(processor, &scratch, expected)?;
        }
    }
    #[allow(clippy::cast_precision_loss, reason = "a handful of frames")]
    let per_frame_s = steady.elapsed().as_secs_f64() / more as f64;
    Ok(Timed {
        output,
        first_s,
        per_frame_s,
        frames: u32::try_from(more).unwrap_or(u32::MAX),
    })
}

fn check_size(
    processor: &dyn FrameProcessor,
    output: &[u8],
    expected: usize,
) -> Result<(), EngineError> {
    if output.len() == expected {
        return Ok(());
    }
    Err(EngineError::Processor(ProcessorError::new(
        "processor_output_size",
        format!(
            "{} produced {} bytes for the preview frame, expected {expected}",
            processor.describe(),
            output.len()
        ),
    )))
}

/// The whole job's time from the preview's, when the video's length is
/// known.
fn estimate(
    card: &ProbeCard,
    deinterlace: Option<Deinterlace>,
    timing: &PreviewTiming,
    window: &Window,
) -> Option<JobEstimate> {
    let decode_fps = window.decode_fps;
    let source_frames = crate::estimated_frames(card)?;
    let mut frames = deinterlace.map_or(source_frames, |d| {
        crate::scale_frames(source_frames, d.output_rate(Rational::new(1, 1)))
    });
    let counted = card.video.frames_hint.is_some_and(|n| n > 0);
    let duration = card
        .video
        .duration_s
        .or(card.container.duration_s)
        .filter(|d| d.is_finite() && *d > 0.0);
    let mut rate_varies = false;
    let count_note = match (counted, window.varying_rate, duration) {
        (true, _, _) => "The frame count is the file's own.".to_string(),
        (false, Some(measured), Some(duration)) => {
            rate_varies = true;
            let at_measured = (duration * measured).round();
            if at_measured.is_finite() && at_measured > 0.0 {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "a positive frame count, checked finite"
                )]
                let at_measured = at_measured as u64;
                frames = frames.max(at_measured);
            }
            let stated = stated_rate(card, deinterlace).unwrap_or(0.0);
            format!(
                "The frame count is at most this: the video's length × its frame rate, which \
                 varies (the file states {} fps, the frames around the preview run at {} fps, and \
                 the higher is taken), so the job may well have fewer frames and take less time.",
                trimmed(stated, 3),
                trimmed(measured, 3)
            )
        }
        (false, _, _) => "The frame count is the video's length × its frame rate: the file \
                          states no frame count."
            .to_string(),
    };
    #[allow(clippy::cast_precision_loss, reason = "a frame count")]
    let count = frames as f64;
    let render_s = count * timing.per_frame_s;
    let analysis_s = decode_fps.map(|fps| count / fps);
    let measured = if timing.timed_frames == 0 {
        "the first frame, which includes the warm-up, so the estimate is on the high side"
            .to_string()
    } else {
        format!(
            "{} more frames after the first, which leaves out the warm-up",
            timing.timed_frames
        )
    };
    let mut method = format!(
        "{frames} frames × {} s per frame, measured on {measured}",
        trimmed(timing.per_frame_s, 4)
    );
    match decode_fps {
        Some(fps) => {
            let _ = write!(
                method,
                ", plus one decode of the whole source for the analysis at {} frames per second, as fast as the preview's window decoded",
                trimmed(fps, 1)
            );
        }
        None => method.push_str("; the analysis (one decode of the whole source) is not included"),
    }
    method.push_str(
        ". Decoding and encoding run alongside the model, but a slow encoder can set the pace, and the final check decodes the output once more; neither is included. ",
    );
    method.push_str(&count_note);
    Some(JobEstimate {
        frames,
        rate_varies,
        render_s,
        analysis_s,
        total_s: render_s + analysis_s.unwrap_or(0.0),
        method,
    })
}

// ---- resampling ---------------------------------------------------------

/// The Lanczos-3 kernel.
fn lanczos3(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if x.abs() >= 3.0 {
        return 0.0;
    }
    let px = std::f64::consts::PI * x;
    3.0 * px.sin() * (px / 3.0).sin() / (px * px)
}

/// The source samples and weights of each output sample along one axis.
struct Taps {
    /// For each output sample: the first source sample it reads.
    first: Vec<usize>,
    /// For each output sample: its weights, from `first` on.
    weights: Vec<Vec<f32>>,
}

/// Lanczos-3 taps from `src` samples to `dst`, with the kernel widened by
/// the ratio when shrinking (no aliasing), the edges repeated, and the
/// weights of every output sample summing to one.
fn taps(src: u32, dst: u32) -> Taps {
    let ratio = f64::from(src) / f64::from(dst);
    let stretch = ratio.max(1.0);
    let support = 3.0 * stretch;
    let last = i64::from(src) - 1;
    let mut first = Vec::with_capacity(dst as usize);
    let mut weights = Vec::with_capacity(dst as usize);
    for x in 0..dst {
        let center = (f64::from(x) + 0.5) * ratio - 0.5;
        #[allow(
            clippy::cast_possible_truncation,
            reason = "a sample position within the image"
        )]
        let (lo, hi) = (
            (center - support).ceil() as i64,
            (center + support).floor() as i64,
        );
        let (from, to) = (lo.clamp(0, last), hi.clamp(0, last));
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped to the image"
        )]
        let mut w = vec![0.0f64; (to - from + 1) as usize];
        for i in lo..=hi {
            #[allow(clippy::cast_precision_loss, reason = "a sample position")]
            let weight = lanczos3((i as f64 - center) / stretch);
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped to the image"
            )]
            let at = (i.clamp(from, to) - from) as usize;
            w[at] += weight;
        }
        let sum: f64 = w.iter().sum();
        #[allow(clippy::cast_possible_truncation, reason = "weights near 1")]
        let w: Vec<f32> = w
            .iter()
            .map(|v| if sum == 0.0 { 0.0 } else { (v / sum) as f32 })
            .collect();
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped to the image"
        )]
        first.push(from as usize);
        weights.push(w);
    }
    Taps { first, weights }
}

/// Rows each thread of a resampling pass takes at least.
const MIN_ROWS_PER_THREAD: usize = 16;

/// `image` resized to `width` × `height` with a separable Lanczos-3 filter
/// in its own (gamma-encoded) values, on every core.
pub fn resample(image: &Rgb48Image, width: u32, height: u32) -> Rgb48Image {
    if (image.width, image.height) == (width, height) || image.width == 0 || image.height == 0 {
        return Rgb48Image {
            width,
            height,
            sar: image.sar,
            data: if (image.width, image.height) == (width, height) {
                image.data.clone()
            } else {
                vec![0; frame_bytes(width, height)]
            },
        };
    }
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    // Across: every source row to the new width, as floats.
    let across = taps(image.width, width);
    let (src_w, out_w) = (image.width as usize, width as usize);
    let mut wide = vec![0.0f32; image.height as usize * out_w * 3];
    let band = (image.height as usize)
        .div_ceil(threads)
        .max(MIN_ROWS_PER_THREAD);
    std::thread::scope(|scope| {
        for (n, rows) in wide.chunks_mut(band * out_w * 3).enumerate() {
            let across = &across;
            let data = &image.data;
            scope.spawn(move || {
                for (r, row) in rows.chunks_mut(out_w * 3).enumerate() {
                    let y = n * band + r;
                    let line = &data[y * src_w * 6..(y + 1) * src_w * 6];
                    for (x, out) in row.chunks_mut(3).enumerate() {
                        let first = across.first[x];
                        let mut acc = [0.0f32; 3];
                        for (k, w) in across.weights[x].iter().enumerate() {
                            let at = (first + k) * 6;
                            for (c, a) in acc.iter_mut().enumerate() {
                                let v =
                                    u16::from_le_bytes([line[at + c * 2], line[at + c * 2 + 1]]);
                                *a += w * f32::from(v);
                            }
                        }
                        out.copy_from_slice(&acc);
                    }
                }
            });
        }
    });
    // Down: the new rows from those.
    let down = taps(image.height, height);
    let mut data = vec![0u8; frame_bytes(width, height)];
    let band = (height as usize).div_ceil(threads).max(MIN_ROWS_PER_THREAD);
    std::thread::scope(|scope| {
        for (n, rows) in data.chunks_mut(band * out_w * 6).enumerate() {
            let down = &down;
            let wide = &wide;
            scope.spawn(move || {
                for (r, row) in rows.chunks_mut(out_w * 6).enumerate() {
                    let y = n * band + r;
                    let first = down.first[y];
                    for x in 0..out_w {
                        let mut acc = [0.0f32; 3];
                        for (k, w) in down.weights[y].iter().enumerate() {
                            let at = ((first + k) * out_w + x) * 3;
                            for (c, a) in acc.iter_mut().enumerate() {
                                *a += w * wide[at + c];
                            }
                        }
                        for (c, a) in acc.iter().enumerate() {
                            #[allow(
                                clippy::cast_possible_truncation,
                                clippy::cast_sign_loss,
                                reason = "rounded and clamped to 16 bits"
                            )]
                            let v = a.round().clamp(0.0, 65535.0) as u16;
                            row[x * 6 + c * 2..x * 6 + c * 2 + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            });
        }
    });
    Rgb48Image {
        width,
        height,
        sar: image.sar,
        data,
    }
}

// ---- comparisons --------------------------------------------------------

/// The value of the line between the halves of a [`split`] comparison:
/// light grey, visible on dark and bright pictures alike.
const DIVIDER: u16 = 0xD000;

/// Checks that two images can be compared.
fn comparable(before: &Rgb48Image, after: &Rgb48Image) -> Result<(), EngineError> {
    if (before.width, before.height) != (after.width, after.height) || before.sar != after.sar {
        return Err(EngineError::Internal(format!(
            "cannot compare a {}×{} frame with a {}×{} frame",
            before.width, before.height, after.width, after.height
        )));
    }
    Ok(())
}

/// `before` and `after` next to each other, `before` on the left.
///
/// # Errors
///
/// When the two differ in size or pixel aspect (a bug: a preview's frames
/// never do).
pub fn side_by_side(before: &Rgb48Image, after: &Rgb48Image) -> Result<Rgb48Image, EngineError> {
    comparable(before, after)?;
    let row = before.width as usize * 6;
    let mut data = Vec::with_capacity(before.data.len() * 2);
    for (left, right) in before.data.chunks(row).zip(after.data.chunks(row)) {
        data.extend_from_slice(left);
        data.extend_from_slice(right);
    }
    Ok(Rgb48Image {
        width: before.width * 2,
        height: before.height,
        sar: before.sar,
        data,
    })
}

/// One picture: the left half from `before`, the right half from `after`,
/// with a thin light line between them.
///
/// # Errors
///
/// As [`side_by_side`].
pub fn split(before: &Rgb48Image, after: &Rgb48Image) -> Result<Rgb48Image, EngineError> {
    comparable(before, after)?;
    let (w, h) = (before.width as usize, before.height as usize);
    let middle = w / 2;
    // Two pixels wide on pictures large enough, centred on the cut.
    let line = if w >= 64 { 2 } else { 0 };
    let mut data = Vec::with_capacity(before.data.len());
    for y in 0..h {
        let row = y * w * 6;
        data.extend_from_slice(&before.data[row..row + middle * 6]);
        data.extend_from_slice(&after.data[row + middle * 6..row + w * 6]);
        let start = row + (middle - line / 2) * 6;
        for px in data[start..start + line * 6].chunks_mut(2) {
            px.copy_from_slice(&DIVIDER.to_le_bytes());
        }
    }
    Ok(Rgb48Image {
        width: before.width,
        height: before.height,
        sar: before.sar,
        data,
    })
}

// ---- PNG ------------------------------------------------------------------

/// Bits per channel of a PNG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PngDepth {
    /// 8 bits: small files, for showing.
    Eight,
    /// 16 bits: every bit the processor produced.
    Sixteen,
}

/// How to write a PNG.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PngOptions {
    /// Bits per channel.
    pub depth: PngDepth,
    /// Fit the picture into this width (keeping its shape), when it is
    /// wider.
    pub max_width: Option<u32>,
    /// The colour description the pixels are in, written into the file
    /// (PNG's `cICP`), so that viewers show BT.709, BT.2020 and HDR
    /// pictures as they are.
    pub color: Option<ColorInfo>,
    /// Replace a file of that name.
    pub overwrite: bool,
}

/// Write `image` to `path` as a PNG, with square pixels (stretched or
/// squeezed by its pixel aspect ratio, as players show it) and fitted into
/// [`PngOptions::max_width`]. Returns the size written.
///
/// The file is written under a temporary name next to `path` and moved
/// into place only when complete; without [`PngOptions::overwrite`] an
/// existing file is never replaced.
///
/// # Errors
///
/// `output_exists`, FFmpeg failing, the folder not writable, `cancelled`.
pub fn write_png(
    tools: &FfmpegTools,
    image: &Rgb48Image,
    path: &Path,
    options: &PngOptions,
    cancel: &CancelToken,
) -> Result<(u32, u32), EngineError> {
    if !options.overwrite && path.exists() {
        return Err(EngineError::OutputExists(path.to_path_buf()));
    }
    let (shown_w, shown_h) = image.display_size();
    let (width, height) = match options.max_width {
        Some(max) if max > 0 && shown_w > max => {
            let h =
                (u64::from(shown_h) * u64::from(max) + u64::from(shown_w) / 2) / u64::from(shown_w);
            (max, u32::try_from(h.max(1)).unwrap_or(shown_h))
        }
        _ => (shown_w, shown_h),
    };
    let mut chain = Vec::new();
    if (width, height) != (image.width, image.height) {
        chain.push(format!(
            "scale={width}:{height}:flags=lanczos+accurate_rnd+full_chroma_int"
        ));
    }
    chain.push("setsar=1".to_string());
    if let Some(color) = options.color {
        chain.push(format!(
            "setparams=range=pc:color_primaries={}:color_trc={}:colorspace=gbr",
            color.primaries.value.ffmpeg_name(),
            color.transfer.value.ffmpeg_name()
        ));
    }
    let pix_fmt = match options.depth {
        PngDepth::Eight => "rgb24",
        PngDepth::Sixteen => "rgb48be",
    };
    chain.push(format!("format={pix_fmt}"));
    let partial = partial_png(path);
    let mut cmd = tools.ffmpeg_command();
    cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb48le"])
        .args(["-s", &format!("{}x{}", image.width, image.height)])
        .args(["-i", "pipe:0"])
        .args(["-vf", &chain.join(",")])
        .args(["-frames:v", "1", "-c:v", "png", "-pix_fmt", pix_fmt])
        .args(["-f", "image2", "-update", "1", "-y"])
        .arg(&partial);
    let written = run_tool(cmd, Some(&image.data), cancel, Some(PNG_TIMEOUT));
    if let Err(e) = written {
        let _ = std::fs::remove_file(&partial);
        return Err(e);
    }
    place(&partial, path, options.overwrite)?;
    Ok((width, height))
}

/// Check, before any work, that a preview of `input` can be written at
/// `output`: the input is a file, the PNG's folder exists and takes new
/// files, the name is neither a folder nor
/// the input (under any name, hard links included), and an existing file
/// is replaced only with `overwrite`. Returns the path in its folder's
/// canonical form.
///
/// # Errors
///
/// The input's errors (`input_not_found`, ...), then
/// `output_folder_missing`, `output_not_writable`, `invalid_job` (a
/// folder, or no file name), `output_is_input`, `output_exists`.
pub fn check_png_output(
    input: &Path,
    output: &Path,
    overwrite: bool,
) -> Result<PathBuf, EngineError> {
    let canonical_input = output::check_input(input)?;
    let parent = match output.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let dir = match crate::paths::canonicalize(&parent) {
        Ok(dir) if dir.is_dir() => dir,
        Ok(_) => return Err(EngineError::OutputFolderMissing(parent)),
        Err(e)
            if matches!(
                e.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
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
    let name = output.file_name().ok_or_else(|| {
        EngineError::InvalidJob(format!("{} is not a file name", output.display()))
    })?;
    let path = dir.join(name);
    if crate::paths::canonicalize(&path).is_ok_and(|p| p == canonical_input) {
        return Err(EngineError::OutputIsInput);
    }
    output::check_existing(&canonical_input, &path, overwrite)?;
    // The folder takes files: try the name the PNG is written under.
    let partial = partial_png(&path);
    match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&partial)
    {
        Ok(file) => {
            drop(file);
            let _ = std::fs::remove_file(&partial);
        }
        // Left by a preview that was killed; the PNG writer replaces it.
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(source) => return Err(EngineError::OutputNotWritable { dir, source }),
    }
    Ok(path)
}

/// The name a PNG is written under until it is complete: hidden, next to
/// it, on the same file system.
fn partial_png(path: &Path) -> PathBuf {
    let mut name = std::ffi::OsString::from(".");
    name.push(path.file_name().unwrap_or_else(|| "preview".as_ref()));
    name.push(".kinolift-partial.png");
    path.with_file_name(name)
}

/// Move the complete file `partial` to `path`; without `overwrite`, never
/// over an existing file, even one that appeared meanwhile.
fn place(partial: &Path, path: &Path, overwrite: bool) -> Result<(), EngineError> {
    let io = |action: &'static str, source| {
        EngineError::Media(MediaError::Io {
            action,
            path: path.to_path_buf(),
            source,
        })
    };
    if overwrite {
        return std::fs::rename(partial, path).map_err(|e| {
            let _ = std::fs::remove_file(partial);
            io("cannot write", e)
        });
    }
    // A hard link fails when the name is taken; file systems without hard
    // links (FAT) fall back to a check just before the move.
    let linked = std::fs::hard_link(partial, path);
    let result = match linked {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(EngineError::OutputExists(path.to_path_buf()))
        }
        Err(_) if path.exists() => Err(EngineError::OutputExists(path.to_path_buf())),
        Err(_) => {
            return std::fs::rename(partial, path).map_err(|e| {
                let _ = std::fs::remove_file(partial);
                io("cannot write", e)
            });
        }
    };
    let _ = std::fs::remove_file(partial);
    result
}

// ---- running FFmpeg -----------------------------------------------------

/// Start a child in a process group of its own, as the media crate starts
/// FFmpeg: a terminal's Ctrl-C reaches Kinolift alone, which stops the
/// child through the cancel token.
fn isolate(cmd: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    }
    #[cfg(not(any(unix, windows)))]
    let _ = cmd;
}

/// Run FFmpeg to the end, feeding it `stdin` when given; killed at once
/// when `cancel` is, or after `timeout`.
fn run_tool(
    mut cmd: Command,
    stdin: Option<&[u8]>,
    cancel: &CancelToken,
    timeout: Option<Duration>,
) -> Result<(), EngineError> {
    check_cancel(cancel)?;
    isolate(&mut cmd);
    cmd.stdin(if stdin.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(Stdio::null())
    .stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|source| {
        EngineError::Media(MediaError::Spawn {
            tool: "ffmpeg".into(),
            source,
        })
    })?;
    let mut feed = child.stdin.take();
    let mut stderr = child.stderr.take();
    let child = Arc::new(Mutex::new(child));
    let _hook = {
        let child = Arc::clone(&child);
        cancel.on_cancel(move || kill(&child))
    };
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        if let Some(stderr) = stderr.as_mut() {
            let _ = stderr.read_to_string(&mut text);
        }
        text
    });
    if let (Some(data), Some(mut pipe)) = (stdin, feed.take()) {
        // A failed write means FFmpeg stopped reading: its own error says
        // why, below.
        let _ = pipe.write_all(data);
    }
    let deadline = timeout.map(|t| Instant::now() + t);
    let status = loop {
        let polled = lock(&child).try_wait();
        match polled {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(source) => {
                kill(&child);
                return Err(EngineError::Media(MediaError::Spawn {
                    tool: "ffmpeg".into(),
                    source,
                }));
            }
        }
        if deadline.is_some_and(|d| Instant::now() >= d) {
            kill(&child);
            return Err(EngineError::Media(MediaError::Unsupported(
                "FFmpeg did not finish writing the picture in time".into(),
            )));
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let text = reader.join().unwrap_or_default();
    check_cancel(cancel)?;
    if status.success() {
        return Ok(());
    }
    let tail: Vec<&str> = text.lines().rev().take(10).collect();
    let tail: Vec<&str> = tail.into_iter().rev().collect();
    Err(EngineError::Media(MediaError::ToolFailed {
        tool: "ffmpeg".into(),
        status: status
            .code()
            .map_or_else(|| "killed by a signal".into(), |c| format!("exit code {c}")),
        stderr: tail.join("\n"),
    }))
}

fn lock(child: &Mutex<Child>) -> std::sync::MutexGuard<'_, Child> {
    child.lock().unwrap_or_else(PoisonError::into_inner)
}

fn kill(child: &Mutex<Child>) {
    let mut child = lock(child);
    if matches!(child.try_wait(), Ok(None)) {
        let _ = child.kill();
        let _ = child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(width: u32, height: u32, f: impl Fn(u32, u32, usize) -> u16) -> Rgb48Image {
        let mut data = Vec::with_capacity(frame_bytes(width, height));
        for y in 0..height {
            for x in 0..width {
                for c in 0..3 {
                    data.extend_from_slice(&f(x, y, c).to_le_bytes());
                }
            }
        }
        Rgb48Image {
            width,
            height,
            sar: Rational::new(1, 1),
            data,
        }
    }

    #[test]
    fn the_taps_of_every_sample_sum_to_one() {
        for (src, dst) in [(7, 21), (21, 7), (640, 2560), (1920, 1280), (1, 4), (5, 5)] {
            let t = taps(src, dst);
            assert_eq!(t.first.len(), dst as usize);
            for (first, w) in t.first.iter().zip(&t.weights) {
                let sum: f32 = w.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5, "{src}→{dst}: {sum}");
                assert!(first + w.len() <= src as usize);
            }
        }
    }

    /// A flat picture stays flat at any size, to the last bit: no ringing,
    /// no darkened edges.
    #[test]
    fn a_flat_picture_stays_flat() {
        let flat = image(37, 23, |_, _, c| [1000, 30_000, 65_535][c]);
        for (w, h) in [(148, 92), (19, 11), (37, 23), (300, 7)] {
            let out = resample(&flat, w, h);
            assert_eq!(out.data.len(), frame_bytes(w, h));
            for y in 0..h {
                for x in 0..w {
                    assert_eq!(
                        [
                            out.sample(x, y, 0),
                            out.sample(x, y, 1),
                            out.sample(x, y, 2)
                        ],
                        [1000, 30_000, 65_535],
                        "{w}×{h} at {x},{y}"
                    );
                }
            }
        }
    }

    /// An upscale by an integer factor keeps a smooth ramp's values in
    /// order and in range, and the channels apart.
    #[test]
    fn a_ramp_stays_a_ramp() {
        let ramp = image(16, 4, |x, _, c| {
            u16::try_from(x * 4000).unwrap() + u16::try_from(c).unwrap()
        });
        let out = resample(&ramp, 64, 16);
        let mut last = 0;
        for x in 4..60 {
            let v = out.sample(x, 8, 0);
            assert!(v >= last, "x {x}: {v} after {last}");
            last = v;
            assert!(
                out.sample(x, 8, 2).abs_diff(v) <= 3,
                "the channels stay apart"
            );
        }
        assert!(out.sample(2, 3, 0) < 2000 && out.sample(61, 3, 0) > 58_000);
    }

    #[test]
    fn comparisons_put_the_source_on_the_left() {
        let before = image(64, 2, |_, _, _| 100);
        let after = image(64, 2, |_, _, _| 60_000);
        let wide = side_by_side(&before, &after).unwrap();
        assert_eq!((wide.width, wide.height), (128, 2));
        assert_eq!(wide.sample(0, 1, 0), 100);
        assert_eq!(wide.sample(127, 1, 0), 60_000);
        let one = split(&before, &after).unwrap();
        assert_eq!((one.width, one.height), (64, 2));
        assert_eq!(one.sample(0, 0, 1), 100);
        assert_eq!(one.sample(63, 0, 1), 60_000);
        assert_eq!(one.sample(31, 0, 0), DIVIDER);
        assert_eq!(one.sample(32, 1, 2), DIVIDER);
        assert_eq!(one.sample(30, 0, 0), 100);
        assert_eq!(one.sample(33, 0, 0), 60_000);
        let other = image(32, 2, |_, _, _| 0);
        assert!(side_by_side(&before, &other).is_err());
    }

    #[test]
    fn pictures_are_shown_with_square_pixels() {
        let mut dv = image(720, 480, |_, _, _| 0);
        dv.sar = Rational::new(8, 9);
        assert_eq!(dv.display_size(), (640, 480));
        dv.sar = Rational::new(32, 27);
        assert_eq!(dv.display_size(), (853, 480));
    }

    #[test]
    fn times_read_well() {
        assert_eq!(seconds_text(12.5), "12.5 s");
        assert_eq!(seconds_text(62.25), "1:02.25");
        assert_eq!(seconds_text(3723.5), "1:02:03.5");
        assert_eq!(trimmed(2.0, 3), "2");
        // Absurd times stay short and readable.
        assert_eq!(seconds_text(1e300), "1.000e300 s");
        assert_eq!(seconds_text(f64::INFINITY), "inf s");
    }

    #[test]
    fn files_without_an_index_are_recognised() {
        assert!(unindexed("mpegts"));
        assert!(unindexed("mpeg"));
        assert!(!unindexed("mov,mp4,m4a,3gp,3g2,mj2"));
        assert!(!unindexed("matroska,webm"));
    }

    // ---- whole previews, against the job's own decode --------------------

    fn tools() -> &'static Arc<FfmpegTools> {
        static TOOLS: std::sync::OnceLock<Arc<FfmpegTools>> = std::sync::OnceLock::new();
        TOOLS.get_or_init(|| {
            Arc::new(
                FfmpegTools::locate(&kinolift_media::LocateOptions::standard())
                    .expect("FFmpeg 7.1+ is required to run these tests"),
            )
        })
    }

    /// A 12-second, 25 fps clip whose every frame differs (a moving test
    /// pattern with a frame counter), in `name`'s container, encoded by
    /// `codec` with a keyframe every `gop` frames.
    fn clip(dir: &Path, name: &str, codec: &str, gop: &str) -> PathBuf {
        let path = dir.join(name);
        let status = Command::new(&tools().ffmpeg)
            .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-y"])
            .args([
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x96:rate=25:duration=12",
            ])
            .args(["-c:v", codec, "-g", gop, "-pix_fmt", "yuv420p"])
            .arg(&path)
            .status()
            .expect("ffmpeg runs");
        assert!(status.success(), "making {name}");
        path
    }

    /// Frame `n` of `path` as a job decodes it: the whole file analysed,
    /// decoded from its first frame.
    fn job_frame(path: &Path, n: usize) -> Vec<u8> {
        let card = kinolift_media::probe::probe_with(tools(), path, &ProbeOptions::default())
            .expect("probe");
        let work = tempfile::tempdir().unwrap();
        let deinterlace = analyze::detect_scan(
            tools(),
            &card,
            work.path(),
            crate::SCAN_FRAMES_PER_WINDOW,
            None,
        )
        .expect("scan")
        .scan
        .deinterlace();
        let analysis = analyze::analyze(
            tools(),
            &card,
            work.path(),
            &AnalyzeOptions {
                deinterlace,
                scene_scores: false,
                ..AnalyzeOptions::default()
            },
            &mut |_| {},
        )
        .expect("analysis");
        let options = DecodeOptions {
            deinterlace,
            color: card.video.color,
            start_frame: 0,
            threads: None,
            cancel: None,
        };
        let mut decoder =
            Decoder::spawn(tools(), &card, Arc::new(analysis.timeline), &options).unwrap();
        let mut buf = Vec::new();
        for i in 0..=n {
            let frame = decoder.next_frame(&mut buf).unwrap().expect("a frame");
            assert_eq!(frame.index, i);
        }
        buf
    }

    fn preview(path: &Path, at: PreviewAt) -> Result<(Preview, Vec<Event>), EngineError> {
        let engine = Engine::new(Arc::clone(tools()));
        let spec = PreviewSpec {
            at,
            ..PreviewSpec::new(path)
        };
        let mut events = Vec::new();
        let prepare: Prepare<'_> =
            Box::new(|_| Ok(Box::new(crate::Identity) as Box<dyn FrameProcessor>));
        engine
            .preview(&spec, prepare, &CancelToken::new(), &mut |e| events.push(e))
            .map(|p| (p, events))
    }

    /// The previewed frame is the very frame a job would put at that
    /// moment, bit for bit: in an indexed file reached by a seek, in an
    /// MPEG transport stream (no index, a start time of its own) and near
    /// the start, where the copy begins at the file's beginning.
    #[test]
    fn the_preview_is_the_frame_the_job_renders() {
        let dir = tempfile::tempdir().unwrap();
        let mp4 = clip(dir.path(), "a.mp4", "libx264", "48");
        let ts = clip(dir.path(), "a.ts", "mpeg2video", "15");
        for (path, at, frame) in [
            (&mp4, PreviewAt::Seconds(7.3), 182),
            (&ts, PreviewAt::Seconds(7.3), 182),
            (&mp4, PreviewAt::Seconds(0.5), 12),
            (&ts, PreviewAt::Frame(250), 250),
            (&mp4, PreviewAt::Default, 30),
        ] {
            let (p, events) = preview(path, at).unwrap();
            assert_eq!(p.frame, frame as u64, "{path:?} at {at:?}");
            assert_eq!(p.after.data, job_frame(path, frame), "{path:?} at {at:?}");
            assert_eq!(p.before.data, p.after.data, "identity keeps the frame");
            assert_eq!((p.after.width, p.after.height), (160, 96));
            #[allow(clippy::cast_precision_loss, reason = "a frame number")]
            let shown = frame as f64 / 25.0;
            assert!((p.time_s - shown).abs() < 0.002, "{} for {shown}", p.time_s);
            let estimate = p.estimate.expect("the length is known");
            assert_eq!(estimate.frames, 300);
            assert!(
                estimate.method.contains("300 frames"),
                "{}",
                estimate.method
            );
            assert!(events.contains(&Event::Stage {
                stage: Stage::Render
            }));
            // The copy of the window stays in the job's work folder, which
            // is gone with the preview.
            let left: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
            assert_eq!(left.len(), 2, "{left:?}");
        }
    }

    /// Interlaced video is deinterlaced as in the job, with the fields
    /// before the frame that the deinterlacer reads: the field-rate frame
    /// matches the job's to the bit.
    #[test]
    fn an_interlaced_preview_is_the_frame_the_job_renders() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("i.ts");
        let status = Command::new(&tools().ffmpeg)
            .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-y"])
            .args([
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=360x120:rate=60000/1001:duration=14",
            ])
            .args(["-vf", "weave=first_field=top,setfield=tff"])
            .args(["-c:v", "mpeg2video", "-flags", "+ilme+ildct", "-g", "15"])
            .args(["-b:v", "4M"])
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        // Past the lead-in a transport stream needs, so the copy seeks.
        for at in [11.0, 3.0] {
            let (p, _) = preview(&path, PreviewAt::Seconds(at)).unwrap();
            assert!(p.deinterlace.is_some(), "the scan finds interlacing");
            assert!((p.time_s - at).abs() < 1.0 / 59.94 + 0.002, "{}", p.time_s);
            let frame = usize::try_from(p.frame).unwrap();
            assert_eq!(p.after.data, job_frame(&path, frame), "frame {frame}");
            assert_eq!((p.after.width, p.after.height), (360, 240));
        }
    }

    #[test]
    fn a_moment_outside_the_video_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let mp4 = clip(dir.path(), "a.mp4", "libx264", "48");
        for at in [
            PreviewAt::Seconds(12.0),
            PreviewAt::Seconds(-1.0),
            PreviewAt::Seconds(f64::NAN),
            PreviewAt::Seconds(1e300),
            PreviewAt::Frame(300),
            PreviewAt::Frame(u64::MAX),
        ] {
            let err = preview(&mp4, at).unwrap_err();
            assert_eq!(err.code(), "time_out_of_range", "{at:?}: {err}");
            assert!(err.hint().is_some_and(|h| !h.is_empty()));
            assert!(err.to_string().len() < 200, "{err}");
        }
    }

    /// Raw elementary streams (an H.264 or MPEG-2 file with no container)
    /// have no timestamps to cut a copy at: the preview copies their first
    /// packets in their own format, or reads the file itself, and shows
    /// the job's frame, numbered as the job numbers it.
    #[test]
    fn a_raw_stream_previews_as_the_job_renders_it() {
        let dir = tempfile::tempdir().unwrap();
        for (name, codec, gop) in [("a.h264", "libx264", "48"), ("a.m2v", "mpeg2video", "15")] {
            let path = clip(dir.path(), name, codec, gop);
            for (at, frame) in [
                (PreviewAt::Seconds(7.3), 182),
                (PreviewAt::Seconds(0.5), 12),
                (PreviewAt::Seconds(11.97), 299),
                (PreviewAt::Frame(250), 250),
            ] {
                let (p, _) = preview(&path, at).unwrap_or_else(|e| panic!("{name} at {at:?}: {e}"));
                assert_eq!(p.frame, frame, "{name} at {at:?}");
                assert!(p.frame_exact);
                assert_eq!(
                    p.after.data,
                    job_frame(&path, usize::try_from(frame).unwrap()),
                    "{name} at {at:?}"
                );
            }
            let err = preview(&path, PreviewAt::Seconds(30.0)).unwrap_err();
            assert_eq!(err.code(), "time_out_of_range", "{name}: {err}");
            assert!(err.to_string().contains("past the end"), "{err}");
            // Nothing is left of the copies, and the error names the
            // source, never a copy.
            let left: Vec<_> = std::fs::read_dir(dir.path()).unwrap().collect();
            assert_eq!(left.len(), if name == "a.h264" { 1 } else { 2 }, "{left:?}");
        }
        // An interlaced DVD-style stream, deinterlaced at field rate.
        let path = dir.path().join("i.m2v");
        let status = Command::new(&tools().ffmpeg)
            .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-y"])
            .args([
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=360x120:rate=60000/1001:duration=8",
            ])
            .args(["-vf", "weave=first_field=top,setfield=tff"])
            .args(["-c:v", "mpeg2video", "-flags", "+ilme+ildct"])
            .args(["-g", "15", "-b:v", "4M"])
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        for at in [3.0, 7.9] {
            let (p, _) = preview(&path, PreviewAt::Seconds(at)).unwrap();
            assert!(p.deinterlace.is_some(), "the scan finds interlacing");
            let frame = usize::try_from(p.frame).unwrap();
            assert_eq!(p.after.data, job_frame(&path, frame), "i.m2v frame {frame}");
        }
    }

    /// A Matroska file written to a pipe states no length. A moment within
    /// it previews as usual; one past its end is refused as in a file that
    /// states its length, found from its packets, before anything is
    /// copied or decoded.
    #[test]
    fn a_moment_past_the_end_of_a_video_of_unknown_length_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pipe.mkv");
        let out = Command::new(&tools().ffmpeg)
            .args(["-hide_banner", "-nostdin", "-loglevel", "error"])
            .args([
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x96:rate=25:duration=4",
            ])
            .args(["-c:v", "libx264", "-g", "48", "-pix_fmt", "yuv420p"])
            .args(["-f", "matroska", "-"])
            .output()
            .unwrap();
        assert!(out.status.success());
        std::fs::write(&path, out.stdout).unwrap();
        let card =
            kinolift_media::probe::probe_with(tools(), &path, &ProbeOptions::default()).unwrap();
        assert!(
            card.video
                .duration_s
                .or(card.container.duration_s)
                .is_none(),
            "the test needs a file without a length"
        );
        let (p, _) = preview(&path, PreviewAt::Seconds(3.5)).unwrap();
        assert_eq!(p.frame, 87);
        assert_eq!(p.after.data, job_frame(&path, 87));
        assert!(p.estimate.is_none(), "no length, no estimate");
        for at in [PreviewAt::Seconds(100.0), PreviewAt::Seconds(4.5)] {
            let started = Instant::now();
            let err = preview(&path, at).unwrap_err();
            assert_eq!(err.code(), "time_out_of_range", "{at:?}: {err}");
            assert!(err.to_string().contains("4 s long"), "{err}");
            assert!(started.elapsed() < Duration::from_secs(20));
        }
    }

    /// A source whose frame rate varies (a screen recording) states one
    /// rate but has fewer frames: the estimate says so and counts at the
    /// higher rate, and a frame found by seeking is not claimed to be the
    /// job's exact index; the frame itself is still the job's.
    #[test]
    fn a_varying_frame_rate_is_said_in_the_estimate() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("vfr.mkv");
        // 4 s at 30 fps, then every fourth frame: 195 frames in 14 s.
        let status = Command::new(&tools().ffmpeg)
            .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-y"])
            .args([
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x96:rate=30:duration=14",
            ])
            .args(["-vf", "select='lt(t,4)+not(mod(n,4))'", "-fps_mode", "vfr"])
            .args(["-c:v", "libx264", "-g", "30", "-pix_fmt", "yuv420p"])
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        let (p, _) = preview(&path, PreviewAt::Seconds(10.0)).unwrap();
        assert_eq!(
            p.after.data,
            job_frame(&path, 165),
            "the job's frame at 10 s"
        );
        assert!(!p.frame_exact, "frame {} is a guess", p.frame);
        let estimate = p.estimate.expect("the length is known");
        assert!(estimate.rate_varies);
        assert!(estimate.frames >= 195, "{}", estimate.frames);
        assert!(estimate.method.contains("varies"), "{}", estimate.method);
        assert!(
            estimate.method.contains("fewer frames"),
            "{}",
            estimate.method
        );
        let (p, _) = preview(&path, PreviewAt::Seconds(2.0)).unwrap();
        assert!(p.frame_exact);
        assert_eq!(p.frame, 60);
        assert_eq!(p.after.data, job_frame(&path, 60));
        // A constant rate is said plainly.
        let mp4 = clip(dir.path(), "a.ts", "mpeg2video", "15");
        let estimate = preview(&mp4, PreviewAt::Default)
            .unwrap()
            .0
            .estimate
            .unwrap();
        assert!(!estimate.rate_varies);
        assert!(
            estimate.method.contains("states no frame count"),
            "{}",
            estimate.method
        );
    }

    #[test]
    fn a_cancelled_preview_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let mp4 = clip(dir.path(), "a.mp4", "libx264", "48");
        let engine = Engine::new(Arc::clone(tools()));
        let cancel = CancelToken::new();
        cancel.cancel();
        let prepare: Prepare<'_> =
            Box::new(|_| Ok(Box::new(crate::Identity) as Box<dyn FrameProcessor>));
        let err = engine
            .preview(&PreviewSpec::new(&mp4), prepare, &cancel, &mut |_| {})
            .unwrap_err();
        assert_eq!(err.code(), "cancelled");
    }

    /// A 16-bit PNG keeps every bit; an 8-bit one fits the width asked for
    /// and is shown with square pixels; neither replaces a file unasked.
    #[test]
    fn pngs_are_written_whole_and_never_over_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let mut picture = image(72, 48, |x, y, c| {
            u16::try_from((x * 900 + y * 300 + u32::try_from(c).unwrap() * 7) % 65_536).unwrap()
        });
        picture.sar = Rational::new(4, 3);
        let full = dir.path().join("full.png");
        let options = PngOptions {
            depth: PngDepth::Sixteen,
            max_width: None,
            color: None,
            overwrite: false,
        };
        let size = write_png(tools(), &picture, &full, &options, &CancelToken::new()).unwrap();
        assert_eq!(size, (96, 48));
        let err = write_png(tools(), &picture, &full, &options, &CancelToken::new()).unwrap_err();
        assert_eq!(err.code(), "output_exists");
        let small = dir.path().join("small.png");
        let size = write_png(
            tools(),
            &picture,
            &small,
            &PngOptions {
                depth: PngDepth::Eight,
                max_width: Some(64),
                ..options
            },
            &CancelToken::new(),
        )
        .unwrap();
        assert_eq!(size, (64, 32));
        let mut names: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["full.png", "small.png"]);
        // Square pixels, 16 bits, every sample back as written.
        let out = Command::new(&tools().ffmpeg)
            .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-i"])
            .arg(dir.path().join("square.png").with_file_name("full.png"))
            .args(["-f", "rawvideo", "-pix_fmt", "rgb48le", "-"])
            .output()
            .unwrap();
        assert!(out.status.success());
        assert_eq!(out.stdout.len(), frame_bytes(96, 48));
        let flat = image(10, 10, |_, _, c| [513, 40_000, 65_535][c]);
        let flat_path = dir.path().join("flat.png");
        write_png(tools(), &flat, &flat_path, &options, &CancelToken::new()).unwrap();
        let out = Command::new(&tools().ffmpeg)
            .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-i"])
            .arg(&flat_path)
            .args(["-f", "rawvideo", "-pix_fmt", "rgb48le", "-"])
            .output()
            .unwrap();
        assert_eq!(out.stdout, flat.data, "16 bits survive");
    }

    /// Where a PNG cannot go is found before any work, with the job's
    /// codes for the same problems.
    #[test]
    fn a_png_that_cannot_be_written_is_refused_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.mkv");
        std::fs::write(&input, b"video").unwrap();
        let check = |output: &Path, overwrite| {
            check_png_output(&input, output, overwrite).map_err(|e| e.code().to_string())
        };
        assert_eq!(
            check(&dir.path().join("x.png"), false),
            Ok(crate::paths::canonicalize(dir.path())
                .unwrap()
                .join("x.png"))
        );
        assert_eq!(
            check(&dir.path().join("nope/x.png"), false),
            Err("output_folder_missing".to_string())
        );
        assert_eq!(
            check(&input.join("x.png"), false),
            Err("output_folder_missing".to_string())
        );
        assert_eq!(check(&input, true), Err("output_is_input".to_string()));
        let link = dir.path().join("link.png");
        std::fs::hard_link(&input, &link).unwrap();
        assert_eq!(
            check(&link, true),
            Err("output_is_input".to_string()),
            "a hard link"
        );
        std::fs::create_dir(dir.path().join("folder.png")).unwrap();
        assert_eq!(
            check(&dir.path().join("folder.png"), true),
            Err("invalid_job".to_string())
        );
        std::fs::write(dir.path().join("taken.png"), b"mine").unwrap();
        assert_eq!(
            check(&dir.path().join("taken.png"), false),
            Err("output_exists".to_string())
        );
        assert!(check(&dir.path().join("taken.png"), true).is_ok());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let locked = dir.path().join("locked");
            std::fs::create_dir(&locked).unwrap();
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
            // A superuser writes anywhere; the check means nothing then.
            if std::fs::write(locked.join("probe"), b"").is_err() {
                assert_eq!(
                    check(&locked.join("x.png"), false),
                    Err("output_not_writable".to_string())
                );
            }
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let mut left = names_in(dir.path());
        left.retain(|n| n.contains("partial"));
        assert!(left.is_empty(), "{left:?}");
    }

    fn names_in(dir: &Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn the_partial_png_is_hidden_next_to_the_output() {
        assert_eq!(
            partial_png(Path::new("/x/frame.png")),
            PathBuf::from("/x/.frame.png.kinolift-partial.png")
        );
    }
}
