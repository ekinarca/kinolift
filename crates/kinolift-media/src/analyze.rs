//! The analysis pass.
//!
//! Two runs happen before any restoration:
//!
//! 1. [`detect_scan`] samples a few windows of the video with `idet` and the
//!    decoder's own field flags to decide whether, and how, to deinterlace.
//! 2. [`analyze`] decodes the whole stream once, through exactly the
//!    deinterlacer the job will use, and records every output frame's
//!    timestamp (read from FFmpeg itself, in the time base its filters
//!    produce) and scene-change score. The decoder later checks each frame
//!    against this timeline, so a frame can never silently go missing.
//!
//! The analysis also refuses what cannot be restored faithfully (timestamps
//! that jump, a picture whose size or format changes partway) and reports
//! what the user should know (decoding errors, a source shorter than its
//! container says, variable frame rate).

use crate::control::{CancelToken, Progress};
use crate::error::{MediaError, Result};
use crate::probe::{FieldOrder, Finding, ProbeCard, Rational, Severity};
use crate::process::run_with_progress;
use crate::timeline::{
    Cadence, DISCONTINUITY_THRESHOLD_S, Origin, Timeline, film_timeline,
    has_discontinuous_timestamps, inspect_timestamps,
};
use crate::tools::{FfmpegTools, RunLog, capture, run_logged_status};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;

// ---- deinterlacing -------------------------------------------------------

/// Which field comes first in time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Parity {
    /// Top field first.
    Tff,
    /// Bottom field first.
    Bff,
    /// Follow each frame's flags.
    Auto,
}

impl Parity {
    fn ffmpeg_name(self) -> &'static str {
        match self {
            Parity::Tff => "tff",
            Parity::Bff => "bff",
            Parity::Auto => "auto",
        }
    }
}

/// How the job deinterlaces (always `bwdif`, FFmpeg's best LGPL
/// deinterlacer, preceded by field matching and followed by decimation for
/// inverse telecine).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Deinterlace {
    /// One output frame per field (50i → 50p), keeping all motion. When
    /// false, one frame per frame (50i → 25p).
    pub field_rate: bool,
    /// Field order.
    pub parity: Parity,
    /// Only deinterlace frames the decoder flags as interlaced.
    pub only_flagged: bool,
    /// Undo 3:2 pulldown: match fields back into the original film frames,
    /// deinterlace only frames that stay combed, and drop the duplicate in
    /// every five (29.97 → 23.976 fps).
    #[serde(default)]
    pub inverse_telecine: bool,
}

impl Deinterlace {
    /// The filter, for an FFmpeg filter chain.
    pub fn filter(&self) -> String {
        let parity = self.parity.ffmpeg_name();
        if self.inverse_telecine {
            return format!(
                "fieldmatch=order={parity}:combmatch=full,bwdif=mode=send_frame:parity={parity}:deint=interlaced,decimate"
            );
        }
        format!(
            "bwdif=mode={}:parity={parity}:deint={}",
            if self.field_rate {
                "send_field"
            } else {
                "send_frame"
            },
            if self.only_flagged {
                "interlaced"
            } else {
                "all"
            },
        )
    }

    /// Time base of `bwdif`'s output for a source time base `tb`. `bwdif`
    /// halves the time base in every mode (it may place a frame between two
    /// source frames), whether it sends fields or frames.
    ///
    /// With inverse telecine, `decimate` then retimes the frames from the
    /// input frame rate (23.976 fps from 29.97, time base 1001/24000), which
    /// the time base alone cannot predict; [`analyze`] reads the real time
    /// base from FFmpeg in every case.
    pub fn output_time_base(&self, tb: Rational) -> Rational {
        if tb.num % 2 == 0 {
            Rational::new(tb.num / 2, tb.den)
        } else {
            Rational::new(tb.num, tb.den * 2)
        }
    }

    /// Frame rate of the output for a source frame rate: doubled at field
    /// rate, four fifths after inverse telecine, unchanged otherwise.
    pub fn output_rate(&self, rate: Rational) -> Rational {
        if self.inverse_telecine {
            Rational::new(rate.num * 4, rate.den * 5)
        } else if self.field_rate {
            Rational::new(rate.num * 2, rate.den)
        } else {
            rate
        }
    }
}

// ---- scan detection ------------------------------------------------------

/// How much more combing one field pairing must show than the other before
/// `idet` calls a frame interlaced. FFmpeg's default (1.04) calls sharp,
/// fast-moving progressive footage interlaced; measured on synthetic and
/// real captures, 1.5 keeps every progressive clip progressive while woven
/// and broadcast interlaced material still scores 100 % interlaced.
const IDET_INTERLACE_THRESHOLD: f64 = 1.5;

/// Frames per chunk when measuring how regular repeated fields are: six
/// 3:2 cycles, enough that random repeats cannot look periodic.
const PULLDOWN_CHUNK: usize = 30;

/// Counts of `idet` decisions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldStats {
    /// Detected top field first.
    pub tff: u64,
    /// Detected bottom field first.
    pub bff: u64,
    /// Detected progressive.
    pub progressive: u64,
    /// Could not tell.
    pub undetermined: u64,
}

impl FieldStats {
    fn add(&mut self, decision: &str) {
        match decision {
            "tff" => self.tff += 1,
            "bff" => self.bff += 1,
            "progressive" => self.progressive += 1,
            _ => self.undetermined += 1,
        }
    }

    fn decided(&self) -> u64 {
        self.tff + self.bff + self.progressive
    }

    #[allow(
        clippy::cast_precision_loss,
        reason = "frame and packet counts are far below 2^53, where f64 is exact"
    )]
    fn interlaced_ratio(&self) -> f64 {
        let d = self.decided();
        if d == 0 {
            0.0
        } else {
            (self.tff + self.bff) as f64 / d as f64
        }
    }
}

/// What the picture structure is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScanType {
    /// Progressive frames (including soft-telecined film, which decodes as
    /// progressive).
    Progressive,
    /// Interlaced throughout.
    Interlaced {
        /// Field order.
        top_field_first: bool,
    },
    /// Film hard-telecined to video (3:2 pulldown baked into the frames).
    Telecined {
        /// Field order.
        top_field_first: bool,
    },
    /// Interlaced and progressive sections mixed.
    Mixed {
        /// Field order of the interlaced parts.
        top_field_first: bool,
        /// Whether the decoder's per-frame flags tell the sections apart.
        flags_reliable: bool,
    },
}

impl ScanType {
    /// The deinterlacing this scan type calls for. Hard telecine gets
    /// inverse telecine, which restores the original film frames.
    pub fn deinterlace(&self) -> Option<Deinterlace> {
        let parity = |tff: bool| if tff { Parity::Tff } else { Parity::Bff };
        match *self {
            ScanType::Progressive => None,
            ScanType::Interlaced { top_field_first } => Some(Deinterlace {
                field_rate: true,
                parity: parity(top_field_first),
                only_flagged: false,
                inverse_telecine: false,
            }),
            ScanType::Telecined { top_field_first } => Some(Deinterlace {
                field_rate: false,
                parity: parity(top_field_first),
                only_flagged: false,
                inverse_telecine: true,
            }),
            ScanType::Mixed {
                top_field_first,
                flags_reliable,
            } => Some(Deinterlace {
                field_rate: false,
                parity: if flags_reliable {
                    Parity::Auto
                } else {
                    parity(top_field_first)
                },
                only_flagged: flags_reliable,
                inverse_telecine: false,
            }),
        }
    }
}

/// Result of [`detect_scan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanReport {
    /// Frames examined.
    pub sampled_frames: u64,
    /// `idet` single-frame decisions.
    pub single: FieldStats,
    /// `idet` multi-frame decisions (more reliable for plain interlacing,
    /// but sticky: on 3:2 pulldown it calls nearly every frame interlaced).
    pub multi: FieldStats,
    /// Frames where a field repeats the previous frame's (pulldown).
    pub repeated_fields: u64,
    /// Frames the decoder flagged as interlaced.
    pub flagged_interlaced: u64,
    /// Flagged frames that were top field first.
    pub flagged_tff: u64,
    /// Frames with repeat-field flags (soft telecine).
    pub repeat_flagged: u64,
    /// How strictly repeated fields follow a five-frame cycle: the share
    /// of repeats that fall on the two busiest positions of the cycle (1.0
    /// for clean 3:2 pulldown, about 0.5 for repeats at random).
    #[serde(default)]
    pub pulldown_regularity: f64,
    /// The source's frame rate, when known (pulldown only makes 29.97 or
    /// 30 fps video).
    #[serde(default)]
    pub source_rate: Option<Rational>,
    /// The verdict.
    pub scan: ScanType,
}

/// Whether a frame rate is NTSC video's 29.97 or 30 fps (within 1 %).
fn is_ntsc_video_rate(rate: Option<Rational>) -> bool {
    rate.is_some_and(|r| {
        let fps = r.as_f64();
        (fps - 30_000.0 / 1001.0).abs() < 0.3 || (fps - 30.0).abs() < 0.3
    })
}

/// Decide the picture structure from sampled statistics.
#[allow(
    clippy::cast_precision_loss,
    reason = "frame and packet counts are far below 2^53, where f64 is exact"
)]
pub fn classify(report: &ScanReport, signalled: FieldOrder) -> ScanType {
    let m = &report.multi;
    let frames = report.sampled_frames.max(1) as f64;
    let content = m.interlaced_ratio();
    let repeated = report.repeated_fields as f64 / frames;
    let flagged = report.flagged_interlaced as f64 / frames;
    let tff = if m.tff + m.bff > 0 {
        m.tff >= m.bff
    } else if report.flagged_interlaced > 0 {
        report.flagged_tff * 2 >= report.flagged_interlaced
    } else {
        !matches!(signalled, FieldOrder::Bff | FieldOrder::Bt)
    };
    if m.decided() == 0 {
        // idet could not decide anything (tiny or static clip): trust flags.
        return if signalled.is_interlaced() || flagged > 0.5 {
            ScanType::Interlaced {
                top_field_first: tff,
            }
        } else {
            ScanType::Progressive
        };
    }
    // Real interlacing has one consistent field order. Fine detail and
    // sharp synthetic edges fool idet into combing votes, but those split
    // roughly evenly between TFF and BFF; treat a split vote as progressive
    // unless the stream itself is flagged interlaced.
    let ordered = m.tff + m.bff;
    #[allow(
        clippy::cast_precision_loss,
        reason = "frame and packet counts are far below 2^53, where f64 is exact"
    )]
    let dominance = if ordered == 0 {
        1.0
    } else {
        m.tff.max(m.bff) as f64 / ordered as f64
    };
    if dominance < 0.75 {
        return if flagged > 0.5 && content >= 0.3 {
            ScanType::Interlaced {
                top_field_first: report.flagged_tff * 2 >= report.flagged_interlaced,
            }
        } else {
            ScanType::Progressive
        };
    }
    if content < 0.05 {
        return ScanType::Progressive;
    }
    // 3:2 pulldown, decided before plain interlacing: idet's multi-frame
    // vote calls nearly all of it interlaced, so the evidence is the
    // pulldown signature itself. Two frames in five repeat a field from
    // the previous frame, on a five-frame cycle; per frame, about half the
    // pictures are combed; and only 29.97/30 fps video carries it.
    let single = report.single.interlaced_ratio();
    if is_ntsc_video_rate(report.source_rate)
        && (0.2..=0.55).contains(&repeated)
        && (0.2..=0.8).contains(&single)
        && report.pulldown_regularity >= 0.8
    {
        return ScanType::Telecined {
            top_field_first: tff,
        };
    }
    if content >= 0.6 || (content >= 0.3 && flagged > 0.9) {
        return ScanType::Interlaced {
            top_field_first: tff,
        };
    }
    ScanType::Mixed {
        top_field_first: tff,
        flags_reliable: (0.05..0.95).contains(&flagged),
    }
}

/// How strictly repeated fields follow a five-frame cycle: in chunks of
/// [`PULLDOWN_CHUNK`] frames with enough repeats to judge, how many fall on
/// the two busiest positions of the cycle, and how many were judged. A
/// cadence break (an edit) only disturbs the chunk it falls in.
fn pulldown_regularity(repeats: &[bool]) -> (u64, u64) {
    let (mut on_cycle, mut total) = (0u64, 0u64);
    for (c, chunk) in repeats.chunks(PULLDOWN_CHUNK).enumerate() {
        let mut phase = [0u64; 5];
        for (i, r) in chunk.iter().enumerate() {
            if *r {
                phase[(c * PULLDOWN_CHUNK + i) % 5] += 1;
            }
        }
        let n: u64 = phase.iter().sum();
        if n < 4 {
            continue;
        }
        phase.sort_unstable();
        on_cycle += phase[4] + phase[3];
        total += n;
    }
    (on_cycle, total)
}

/// The input as an absolute path, checked to exist. Children run in the
/// work folder, so relative paths must be resolved first; unlike
/// `canonicalize`, this keeps the name the user gave (no symlinks resolved,
/// no `\\?\` prefix on Windows).
pub(crate) fn absolute(path: &Path) -> Result<PathBuf> {
    let io = |source| MediaError::Io {
        action: "cannot open",
        path: path.to_path_buf(),
        source,
    };
    std::fs::metadata(path).map_err(io)?;
    std::path::absolute(path).map_err(io)
}

/// Start positions (seconds after the file's start) of the sample windows.
fn sample_starts(duration_s: Option<f64>) -> Vec<f64> {
    match duration_s {
        Some(d) if d > 60.0 => vec![d * 0.1, d * 0.45, d * 0.8],
        _ => vec![0.0],
    }
}

/// Sample the video to decide how to deinterlace.
///
/// # Errors
///
/// Fails if the source cannot be converted faithfully (see
/// [`ProbeCard::check_supported`]), FFmpeg cannot decode the samples, the
/// picture changes size or format within a sample (`stream_format_changes`,
/// which the full pass would refuse too), or the run is cancelled.
pub fn detect_scan(
    tools: &FfmpegTools,
    card: &ProbeCard,
    work_dir: &Path,
    frames_per_window: u32,
    cancel: Option<&CancelToken>,
) -> Result<ScanReport> {
    card.check_supported()?;
    let input = absolute(&card.path)?;
    let duration = card.video.duration_s.or(card.container.duration_s);
    let mut report = ScanReport {
        sampled_frames: 0,
        single: FieldStats::default(),
        multi: FieldStats::default(),
        repeated_fields: 0,
        flagged_interlaced: 0,
        flagged_tff: 0,
        repeat_flagged: 0,
        pulldown_regularity: 0.0,
        source_rate: card.video.avg_frame_rate.or(card.video.frame_rate),
        scan: ScanType::Progressive,
    };
    let (mut on_cycle, mut repeats_judged) = (0u64, 0u64);
    for (k, start) in sample_starts(duration).into_iter().enumerate() {
        let window = Window {
            index: k,
            start,
            frames: frames_per_window,
        };
        let repeats = idet_window(tools, card, &input, work_dir, &window, cancel, &mut report)?;
        let (a, b) = pulldown_regularity(&repeats);
        on_cycle += a;
        repeats_judged += b;
        flags_window(tools, card, &input, &window, cancel, &mut report)?;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "frame and packet counts are far below 2^53, where f64 is exact"
    )]
    if repeats_judged > 0 {
        report.pulldown_regularity = on_cycle as f64 / repeats_judged as f64;
    }
    report.scan = classify(&report, card.video.field_order);
    Ok(report)
}

/// One sample window of [`detect_scan`].
struct Window {
    index: usize,
    /// Seconds after the file's start.
    start: f64,
    frames: u32,
}

/// Run `idet` over one window and add its decisions to `report`. Returns
/// whether each frame repeated a field, in order.
///
/// # Errors
///
/// Besides FFmpeg failing, refuses a window in which the picture changes
/// size or format (`stream_format_changes`), as the full pass would: the
/// filter graph is rebuilt there, which empties the metadata file.
fn idet_window(
    tools: &FfmpegTools,
    card: &ProbeCard,
    input: &Path,
    work_dir: &Path,
    window: &Window,
    cancel: Option<&CancelToken>,
    report: &mut ScanReport,
) -> Result<Vec<bool>> {
    let meta_name = format!("scan-{}.txt", window.index);
    let mut cmd = tools.ffmpeg_command();
    cmd.current_dir(work_dir).args(["-progress", "pipe:1"]);
    // No seek at all for the first window: raw elementary streams cannot
    // seek, not even to 0.
    if window.start > 0.0 {
        cmd.args(["-ss", &format!("{:.6}", window.start)]);
    }
    cmd.arg("-i")
        .arg(input)
        .args([
            "-map",
            &format!("0:{}", card.video.index),
            "-an",
            "-sn",
            "-dn",
        ])
        .args(["-frames:v", &window.frames.to_string()])
        .args([
            "-vf",
            &format!(
                "idet=intl_thres={IDET_INTERLACE_THRESHOLD},metadata=mode=print:file={meta_name}"
            ),
        ])
        .args(["-f", "null", "-"]);
    let mut encoded = 0u64;
    run_with_progress("ffmpeg", cmd, cancel, &mut |p| encoded = p.frames)?;
    let text = read_work_file(work_dir, &meta_name)?;
    // Every frame FFmpeg encoded passed the print first (a few more may
    // have been filtered before it stopped), unless a rebuilt graph
    // reopened the file: then it starts at the last change.
    let printed = text.lines().filter(|l| l.starts_with("frame:")).count();
    if (printed as u64) < encoded {
        let since_window = text
            .lines()
            .find_map(parse_frame_header)
            .and_then(|r| r.pts_time)
            .unwrap_or(0.0);
        return Err(MediaError::StreamFormatChanges {
            at_s: window.start + since_window.max(0.0),
            detail: "the decoded frames change size or format here, the last such change among the frames sampled there".into(),
        });
    }
    let mut repeats = Vec::new();
    for line in text.lines() {
        if line.starts_with("frame:") {
            report.sampled_frames += 1;
            repeats.push(false);
        } else if let Some(v) = line.strip_prefix("lavfi.idet.single.current_frame=") {
            report.single.add(v.trim());
        } else if let Some(v) = line.strip_prefix("lavfi.idet.multiple.current_frame=") {
            report.multi.add(v.trim());
        } else if let Some(v) = line.strip_prefix("lavfi.idet.repeated.current_frame=")
            && v.trim() != "neither"
        {
            report.repeated_fields += 1;
            if let Some(last) = repeats.last_mut() {
                *last = true;
            }
        }
    }
    Ok(repeats)
}

/// The `-read_intervals` value that makes ffprobe read the frames `idet`
/// sees in `window`. ffprobe's intervals are absolute timestamps, while
/// ffmpeg's `-ss` counts from the file's start time, so the two are
/// aligned. At the start, ffprobe reads without seeking (raw streams
/// cannot seek, not even to 0).
fn flags_interval(start_time_s: Option<f64>, window: &Window) -> String {
    let frames = window.frames;
    if window.start > 0.0 {
        let base = start_time_s.unwrap_or(0.0);
        format!("{:.6}%+#{frames}", base + window.start)
    } else {
        format!("%+#{frames}")
    }
}

/// Read the decoder's own field flags for the same window. A secondary
/// signal: if ffprobe cannot read the window, the flags stay unknown.
fn flags_window(
    tools: &FfmpegTools,
    card: &ProbeCard,
    input: &Path,
    window: &Window,
    cancel: Option<&CancelToken>,
    report: &mut ScanReport,
) -> Result<()> {
    let interval = flags_interval(card.container.start_time_s, window);
    let mut cmd = tools.ffprobe_command();
    cmd.args(["-select_streams", &card.video.index.to_string()])
        .args(["-read_intervals", &interval])
        .args([
            "-show_entries",
            "frame=interlaced_frame,top_field_first,repeat_pict",
            "-of",
            "csv=p=0",
        ])
        .arg(input);
    let out = match capture("ffprobe", cmd, Duration::from_secs(600), cancel) {
        Ok(out) => out,
        Err(MediaError::Cancelled) => return Err(MediaError::Cancelled),
        Err(e) => {
            tracing::debug!(error = %e, "the decoder's field flags could not be read");
            return Ok(());
        }
    };
    for line in String::from_utf8_lossy(&out).lines() {
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        if f.len() < 3 {
            continue;
        }
        if f[0] == "1" {
            report.flagged_interlaced += 1;
            if f[1] == "1" {
                report.flagged_tff += 1;
            }
        }
        if f[2] != "0" && !f[2].is_empty() {
            report.repeat_flagged += 1;
        }
    }
    Ok(())
}

// ---- full analysis -------------------------------------------------------

/// What the full pass measures.
#[derive(Debug, Clone)]
pub struct AnalyzeOptions<'a> {
    /// Deinterlacing the job will apply (the timeline is measured after it).
    pub deinterlace: Option<Deinterlace>,
    /// Whether to score scene changes.
    pub scene_scores: bool,
    /// Width scene detection runs at (smaller is faster).
    pub scene_width: u32,
    /// Cancellation.
    pub cancel: Option<&'a CancelToken>,
}

impl Default for AnalyzeOptions<'_> {
    fn default() -> Self {
        Self {
            deinterlace: None,
            scene_scores: true,
            scene_width: 480,
            cancel: None,
        }
    }
}

/// Result of [`analyze`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Analysis {
    /// Timestamps of every frame the decoder will produce.
    pub timeline: Timeline,
    /// Scene-change score (0–100) per frame; empty when not measured.
    pub scene_scores: Vec<f32>,
    /// The deinterlacing the timeline was measured through.
    pub deinterlace: Option<Deinterlace>,
    /// What the user should know about the source's timing and integrity:
    /// `decode_errors`, `source_truncated`, `timestamp_gap`,
    /// `timestamps_repaired`, `timestamps_synthesized`,
    /// `variable_frame_rate`.
    #[serde(default)]
    pub findings: Vec<Finding>,
}

#[derive(Default)]
struct FrameRecord {
    number: Option<u64>,
    pts: Option<i64>,
    pts_time: Option<f64>,
    score: Option<f32>,
}

fn parse_frame_header(line: &str) -> Option<FrameRecord> {
    // "frame:30   pts:15360   pts_time:1"
    let rest = line.strip_prefix("frame:")?;
    let mut fields = rest.split_whitespace();
    let mut rec = FrameRecord {
        number: fields.next().and_then(|n| n.parse().ok()),
        ..FrameRecord::default()
    };
    for field in fields {
        if let Some(v) = field.strip_prefix("pts:") {
            rec.pts = v.parse().ok();
        } else if let Some(v) = field.strip_prefix("pts_time:") {
            rec.pts_time = v.parse().ok();
        }
    }
    Some(rec)
}

/// One frame as FFmpeg handed it to the (null) encoder, from
/// `-stats_enc_pre` in [`STATS_FORMAT`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StatsLine {
    /// Time base of `pts`: the filter graph's own output time base.
    tb: Rational,
    /// The frame's timestamp; `None` when it had none.
    pts: Option<i64>,
    /// The decoded frame it was made from, as its index in decoding output
    /// order and the decoder's time base; `None` when FFmpeg did not track
    /// it.
    source: Option<(u64, Rational)>,
}

/// What `-stats_enc_pre` writes per frame: its number, time base and
/// timestamp, then the index and time base of the decoded frame it was made
/// from (FFmpeg carries them through every filter with the frame).
const STATS_FORMAT: &str = "{n} {tb} {pts} {ni} {tbi}";

fn parse_stats_line(line: &str) -> Option<StatsLine> {
    let mut fields = line.split_whitespace();
    let _n: u64 = fields.next()?.parse().ok()?;
    let tb = Rational::parse(fields.next()?)?;
    let pts: i64 = fields.next()?.parse().ok()?;
    // Without the decoder's record of a frame, FFmpeg prints the index as
    // u64::MAX and the time base as 0/1 (which `Rational::parse` refuses).
    let index = fields
        .next()
        .and_then(|f| f.parse::<u64>().ok())
        .filter(|&i| i != u64::MAX);
    let source_tb = fields
        .next()
        .and_then(Rational::parse)
        .filter(|r| r.num > 0 && r.den > 0);
    Some(StatsLine {
        tb,
        // FFmpeg prints AV_NOPTS_VALUE as the raw integer.
        pts: (pts != i64::MIN).then_some(pts),
        source: index.zip(source_tb),
    })
}

const STATS_NAME: &str = "frames.txt";
const META_NAME: &str = "analysis.txt";
/// Every decoded frame's timestamp, recorded ahead of inverse telecine.
const SOURCE_NAME: &str = "source.txt";

/// Decode the whole stream once and measure it.
///
/// With inverse telecine, the film frames are timed from the decoded frames
/// they were made from (see [`film_timeline`]), and the decoded frames'
/// own timestamps go through the same checks as any other source's.
///
/// # Errors
///
/// Fails if the source cannot be converted faithfully (see
/// [`ProbeCard::check_supported`]), FFmpeg fails partway through, the
/// stream decodes to no frames (`input_unreadable`), its picture size or
/// format changes partway (`stream_format_changes`), its timestamps jump
/// (`timestamp_discontinuity`), or the run is cancelled.
pub fn analyze(
    tools: &FfmpegTools,
    card: &ProbeCard,
    work_dir: &Path,
    opts: &AnalyzeOptions<'_>,
    on_progress: &mut dyn FnMut(&Progress),
) -> Result<Analysis> {
    card.check_supported()?;
    let input = absolute(&card.path)?;
    let film = opts.deinterlace.is_some_and(|d| d.inverse_telecine);
    // Files left by an earlier, interrupted run must not pass for this
    // run's: FFmpeg creates them only once it gets that far.
    for name in [STATS_NAME, META_NAME, SOURCE_NAME] {
        remove_work_file(work_dir, name);
    }
    let mut cmd = tools.ffmpeg_command();
    cmd.current_dir(work_dir)
        .args(["-progress", "pipe:1", "-stats_period", "0.5"])
        .args(["-copyts", "-noautorotate", "-i"])
        .arg(&input)
        .args([
            "-map",
            &format!("0:{}", card.video.index),
            "-an",
            "-sn",
            "-dn",
        ])
        .args(["-vf", &analysis_filters(opts, film)])
        .args(["-fps_mode", "passthrough"])
        // Timestamps exactly as the filters produce them, in the filter
        // graph's own time base (bwdif halves it, decimate retimes it).
        .args(["-enc_time_base", "filter"])
        .args(["-stats_enc_pre", STATS_NAME])
        .args(["-stats_enc_pre_fmt", STATS_FORMAT])
        .args(["-f", "null", "-"]);
    let (errors, failure) = run_logged_status(cmd, opts.cancel, None, on_progress)?;

    // FFmpeg writes the frame list only once a frame reaches the encoder.
    let frames: Vec<StatsLine> = read_work_file_if_any(work_dir, STATS_NAME)?
        .lines()
        .filter_map(parse_stats_line)
        .collect();
    let Some(&StatsLine { tb, .. }) = frames.first() else {
        remove_work_file(work_dir, META_NAME);
        remove_work_file(work_dir, SOURCE_NAME);
        return Err(MediaError::UnreadableInput {
            path: card.path.clone(),
            detail: errors.first.first().map_or_else(
                || "its video stream decodes to no frames".to_string(),
                |e| format!("its video stream decodes to no frames ({e})"),
            ),
        });
    };
    if let Some(status) = failure {
        remove_work_file(work_dir, META_NAME);
        remove_work_file(work_dir, SOURCE_NAME);
        return Err(MediaError::tool_failed(
            "ffmpeg",
            status,
            errors.tail.iter().cloned().collect::<Vec<_>>().join("\n"),
        )
        .writing(work_dir, None));
    }
    let records = read_frame_records(work_dir)?;
    let source = if film {
        Some(read_source_times(work_dir)?)
    } else {
        None
    };

    if let Some(other) = frames.iter().map(|f| f.tb).find(|t| *t != tb) {
        return Err(MediaError::Parse {
            tool: "ffmpeg",
            detail: format!("the frame time base changed from {tb} to {other}"),
        });
    }
    let pts: Vec<Option<i64>> = frames.iter().map(|f| f.pts).collect();
    let start_s = pts.iter().flatten().next().map_or(0.0, |&p| seconds(p, tb));
    if records.len() != frames.len() {
        let at_s = records
            .first()
            .and_then(|r| r.pts_time)
            .map_or(0.0, |t| (t - start_s).max(0.0));
        return Err(MediaError::StreamFormatChanges {
            at_s,
            detail:
                "the decoded frames change size or format here, the last such change in the video"
                    .into(),
        });
    }

    let mut findings = Vec::new();
    let timeline = match source {
        Some(source) => {
            build_film_timeline(card, opts.deinterlace, &frames, &source, &mut findings)?
        }
        None => build_timeline(card, opts.deinterlace, tb, &pts, &mut findings)?,
    };
    integrity_findings(card, &timeline, &errors, start_s, &mut findings);
    let scene_scores = if opts.scene_scores {
        records.iter().map(|r| r.score.unwrap_or(0.0)).collect()
    } else {
        Vec::new()
    };
    Ok(Analysis {
        timeline,
        scene_scores,
        deinterlace: opts.deinterlace,
        findings,
    })
}

/// The filters of the analysis pass: the deinterlacer, scene scoring when
/// asked for, and the records of every frame. For inverse telecine, the
/// timestamp of every decoded frame is recorded first, since `decimate`
/// numbers the film frames it keeps instead of timing them.
fn analysis_filters(opts: &AnalyzeOptions<'_>, film: bool) -> String {
    let mut chain: Vec<String> = Vec::new();
    if film {
        chain.push("metadata=mode=add:key=kinolift.source:value=1".into());
        chain.push(format!(
            "metadata=mode=print:key=kinolift.source:file={SOURCE_NAME}"
        ));
    }
    if let Some(d) = opts.deinterlace {
        chain.push(d.filter());
    }
    if opts.scene_scores {
        chain.push(format!(
            "scale=w='min({w},iw)':h=-2:flags=area",
            w = opts.scene_width.max(16)
        ));
        chain.push("scdet=threshold=10".into());
    }
    // `metadata=print` writes only frames that carry metadata. Tag every
    // frame first so each one is recorded, whatever the filters before
    // it (or the decoder) attached. The print file is reopened, and so
    // emptied, whenever FFmpeg rebuilds the filter graph (a size or format
    // change), which is how such changes are detected.
    chain.push("metadata=mode=add:key=kinolift.frame:value=1".into());
    chain.push(format!("metadata=mode=print:file={META_NAME}"));
    chain.join(",")
}

/// Every frame the analysis pass recorded, with its scene score.
fn read_frame_records(work_dir: &Path) -> Result<Vec<FrameRecord>> {
    let meta = read_work_file(work_dir, META_NAME)?;
    let mut records: Vec<FrameRecord> = Vec::new();
    for line in meta.lines() {
        if let Some(rec) = parse_frame_header(line) {
            records.push(rec);
        } else if let Some(v) = line.strip_prefix("lavfi.scd.score=")
            && let Some(last) = records.last_mut()
        {
            last.score = v.trim().parse().ok();
        }
    }
    Ok(records)
}

/// The timestamp of every decoded frame, in decoding output order, as the
/// inverse telecine pass recorded it before its filters.
fn read_source_times(work_dir: &Path) -> Result<Vec<Option<i64>>> {
    let text = read_work_file(work_dir, SOURCE_NAME)?;
    let records: Vec<FrameRecord> = text.lines().filter_map(parse_frame_header).collect();
    // Film frames name the decoded frame they were made from by its number,
    // which must be its place in this list.
    if let Some((at, number)) = records
        .iter()
        .enumerate()
        .find(|(i, r)| r.number != u64::try_from(*i).ok())
    {
        return Err(MediaError::Parse {
            tool: "ffmpeg",
            detail: format!(
                "decoded frame {at} was recorded as frame {}",
                number
                    .number
                    .map_or_else(|| "?".to_string(), |n| n.to_string())
            ),
        });
    }
    Ok(records.iter().map(|r| r.pts).collect())
}

/// Read and remove a file FFmpeg wrote into the work folder.
fn read_work_file(work_dir: &Path, name: &str) -> Result<String> {
    let path = work_dir.join(name);
    let text = std::fs::read_to_string(&path).map_err(|source| MediaError::Io {
        action: "cannot read",
        path: path.clone(),
        source,
    })?;
    remove_work_file(work_dir, name);
    Ok(text)
}

/// [`read_work_file`], for a file FFmpeg may not have created: empty when
/// it is missing.
fn read_work_file_if_any(work_dir: &Path, name: &str) -> Result<String> {
    match read_work_file(work_dir, name) {
        Err(MediaError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
            Ok(String::new())
        }
        other => other,
    }
}

/// Remove a work file, if it is there. A file that cannot be removed is
/// overwritten by the next run, so failing here would help nobody.
fn remove_work_file(work_dir: &Path, name: &str) {
    let _ = std::fs::remove_file(work_dir.join(name));
}

#[allow(
    clippy::cast_precision_loss,
    reason = "timestamps in ticks stay far below 2^53 (millennia at any real time base), where f64 is exact"
)]
fn seconds(pts: i64, tb: Rational) -> f64 {
    pts as f64 * tb.as_f64()
}

/// The frame rate the stream declares, after `deinterlace`.
fn nominal_rate(card: &ProbeCard, deinterlace: Option<Deinterlace>) -> Rational {
    let rate = card
        .video
        .avg_frame_rate
        .or(card.video.frame_rate)
        .unwrap_or(Rational::new(25, 1));
    deinterlace.map_or(rate, |d| d.output_rate(rate))
}

/// Frames timed at the stream's nominal rate (in `tb`, from its first
/// timestamp), for a stream whose own timestamps are unusable; `why` says
/// what is wrong with them.
fn synthesize(
    card: &ProbeCard,
    deinterlace: Option<Deinterlace>,
    tb: Rational,
    pts: &[Option<i64>],
    why: &str,
    findings: &mut Vec<Finding>,
) -> Timeline {
    let rate = nominal_rate(card, deinterlace);
    let start = pts.iter().flatten().next().copied().unwrap_or(0);
    findings.push(Finding::new(
        "timestamps_synthesized",
        Severity::Notice,
        format!(
            "The video {why}; frames are timed at its nominal {:.3} fps.",
            rate.as_f64()
        ),
    ));
    Timeline::synthesized(tb, rate, pts.len(), start)
}

/// The timeline from the raw decoded timestamps, refusing timestamps that
/// jump and noting anything repaired or synthesized.
fn build_timeline(
    card: &ProbeCard,
    deinterlace: Option<Deinterlace>,
    tb: Rational,
    pts: &[Option<i64>],
    findings: &mut Vec<Finding>,
) -> Result<Timeline> {
    if pts.iter().any(Option::is_none) {
        let why = "has frames without timestamps";
        return Ok(synthesize(card, deinterlace, tb, pts, why, findings));
    }
    let raw: Vec<i64> = pts.iter().flatten().copied().collect();
    if !check_timestamps(card, tb, &raw, findings)? {
        let why = "gives every frame the same timestamp";
        return Ok(synthesize(card, deinterlace, tb, pts, why, findings));
    }
    let timeline = Timeline::from_decoded(tb, raw);
    timing_findings(&timeline, findings);
    Ok(timeline)
}

/// The film frames' timeline after inverse telecine: the decoded frames'
/// timestamps go through [`check_timestamps`] like any source's, then the
/// film frames are timed from the decoded frames they were made from
/// ([`film_timeline`]). `frames` is what reached the encoder, `source` the
/// timestamp of every decoded frame.
fn build_film_timeline(
    card: &ProbeCard,
    deinterlace: Option<Deinterlace>,
    frames: &[StatsLine],
    source: &[Option<i64>],
    findings: &mut Vec<Finding>,
) -> Result<Timeline> {
    let unexpected = |detail: String| MediaError::Parse {
        tool: "ffmpeg",
        detail,
    };
    let mut made_from: Vec<usize> = Vec::with_capacity(frames.len());
    let mut source_tb: Option<Rational> = None;
    for (k, frame) in frames.iter().enumerate() {
        let Some((index, tb)) = frame.source else {
            return Err(unexpected(format!(
                "FFmpeg did not say which decoded frame film frame {k} was made from"
            )));
        };
        let first_tb = *source_tb.get_or_insert(tb);
        if tb != first_tb {
            return Err(unexpected(format!(
                "the decoded frames' time base changed from {first_tb} to {tb}"
            )));
        }
        let in_order = usize::try_from(index)
            .ok()
            .filter(|&i| i < source.len() && made_from.last().is_none_or(|&last| last < i));
        let Some(index) = in_order else {
            return Err(unexpected(format!(
                "film frame {k} was made from decoded frame {index}, out of order or past the {} decoded frames",
                source.len()
            )));
        };
        made_from.push(index);
    }
    let tb = frames.first().map_or(Rational::new(1, 1), |f| f.tb);
    let pts: Vec<Option<i64>> = frames.iter().map(|f| f.pts).collect();
    let Some(source_tb) = source_tb else {
        return Ok(Timeline::from_decoded(tb, Vec::new()));
    };
    if source.iter().any(Option::is_none) {
        let why = "has frames without timestamps";
        return Ok(synthesize(card, deinterlace, tb, &pts, why, findings));
    }
    let raw: Vec<i64> = source.iter().flatten().copied().collect();
    if !check_timestamps(card, source_tb, &raw, findings)? {
        let why = "gives every frame the same timestamp";
        return Ok(synthesize(card, deinterlace, tb, &pts, why, findings));
    }
    let decoded = Timeline::from_decoded(source_tb, raw);
    let mut timeline = film_timeline(source_tb, &decoded.pts, &made_from);
    timeline.repaired = timeline.repaired.saturating_add(decoded.repaired);
    timing_findings(&timeline, findings);
    Ok(timeline)
}

/// The rules for the raw decoded timestamps `raw` (in `tb`), before
/// anything is repaired: a repair that would move frames by more than a
/// frame or two is a restart, and in MPEG-TS/PS a forward jump of more than
/// 10 s is a splice, not a pause; both are refused. Shorter pauses are
/// reported. Returns `false` when the timestamps never move forward (every
/// frame has the same one).
fn check_timestamps(
    card: &ProbeCard,
    tb: Rational,
    raw: &[i64],
    findings: &mut Vec<Finding>,
) -> Result<bool> {
    let typical_s = seconds(inspect_timestamps(tb, raw, f64::INFINITY).typical_delta, tb);
    let gap_threshold = (typical_s * 50.0).max(1.0);
    let inspection = inspect_timestamps(tb, raw, gap_threshold);
    if raw.len() > 1 && inspection.typical_delta == 0 {
        return Ok(false);
    }
    let first_s = raw.first().map_or(0.0, |&p| seconds(p, tb));
    if let Some(jump) = inspection.restart {
        return Err(MediaError::TimestampDiscontinuity {
            frame: jump.frame as u64,
            at_s: jump.at_s - first_s,
            gap_s: jump.delta_s,
        });
    }
    let discontinuous = has_discontinuous_timestamps(&card.container.format);
    if discontinuous
        && let Some(i) = raw
            .windows(2)
            .position(|w| seconds(w[1].saturating_sub(w[0]), tb) > DISCONTINUITY_THRESHOLD_S)
    {
        return Err(MediaError::TimestampDiscontinuity {
            frame: (i + 1) as u64,
            at_s: seconds(raw[i], tb) - first_s,
            gap_s: seconds(raw[i + 1].saturating_sub(raw[i]), tb),
        });
    }
    if let Some(f) = gap_finding(&inspection, discontinuous, first_s) {
        findings.push(f);
    }
    Ok(true)
}

/// Pauses in the video that are kept as they are.
fn gap_finding(
    inspection: &crate::timeline::TimestampInspection,
    discontinuous: bool,
    first_s: f64,
) -> Option<Finding> {
    let longest = inspection
        .gaps
        .iter()
        .max_by(|a, b| a.delta_s.total_cmp(&b.delta_s))?;
    let severity = if discontinuous {
        Severity::Warning
    } else if longest.delta_s > DISCONTINUITY_THRESHOLD_S {
        Severity::Notice
    } else {
        Severity::Info
    };
    Some(Finding::new(
        "timestamp_gap",
        severity,
        format!(
            "The video holds a frame for {:.1} s at {:.1} s ({} such pause{} in all); the output keeps the pauses, as the source plays them.",
            longest.delta_s,
            longest.at_s - first_s,
            inspection.gap_count,
            if inspection.gap_count == 1 { "" } else { "s" },
        ),
    ))
}

/// Repaired timestamps and a variable frame rate.
fn timing_findings(timeline: &Timeline, findings: &mut Vec<Finding>) {
    if timeline.repaired > 0 {
        findings.push(Finding::new(
            "timestamps_repaired",
            Severity::Notice,
            format!(
                "{} frame{} had a timestamp that did not move forward; each was placed one tick after the frame before it.",
                timeline.repaired,
                if timeline.repaired == 1 { "" } else { "s" },
            ),
        ));
    }
    if let Cadence::Variable {
        min_s,
        max_s,
        average_fps,
    } = timeline.cadence()
    {
        let kept = if timeline.origin == Origin::Retimed {
            "film frames keep the film's cadence between the source's pauses, and play where the source plays them"
        } else {
            "every frame keeps its original timestamp"
        };
        findings.push(Finding::new(
            "variable_frame_rate",
            Severity::Info,
            format!(
                "The frame rate varies from {:.2} to {:.2} fps (average {average_fps:.3}); {kept}.",
                1.0 / max_s.max(1e-9),
                1.0 / min_s.max(1e-9),
            ),
        ));
    }
}

/// Whether ffprobe estimates the durations of a file in container format
/// `format` (as [`crate::probe::ContainerInfo::format`] gives it) from its
/// size and a bit rate: raw elementary streams and image sequences. Both
/// the file's and the video stream's are then too rough to judge
/// truncation by (two joined MPEG-2 streams of 2 and 12 Mbit/s, 4 s in
/// all, declare 13.4 s).
pub fn duration_is_estimated(format: &str) -> bool {
    format.split(',').any(|f| {
        matches!(
            f.trim(),
            "h264" | "hevc" | "vvc" | "mpegvideo" | "m4v" | "cavsvideo" | "rawvideo" | "image2"
        )
    })
}

/// How long the video should last, in seconds, and by how much less it may
/// decode before the source counts as cut short. The video stream's own
/// duration is exact. The container's covers every stream, and sound or
/// subtitles may rightly run on after the picture ends (a 10 s video with
/// 12 s of sound is whole), so it stands for the video's only in a file
/// that holds nothing else, and otherwise only a shortfall that no such
/// overhang explains is counted.
fn expected_video_duration(card: &ProbeCard) -> Option<(f64, f64)> {
    let exact = |e: f64| (0.02 * e).max(1.0);
    if let Some(e) = card.video.duration_s {
        return Some((e, exact(e)));
    }
    let e = card.container.duration_s?;
    let video_only = card.audio.is_empty()
        && card.subtitles.is_empty()
        && card
            .others
            .iter()
            .all(|o| o.attached_pic || o.kind == "attachment");
    Some((
        e,
        if video_only {
            exact(e)
        } else {
            (0.25 * e).max(10.0)
        },
    ))
}

/// Decoding errors, and a source that ends before its container says.
fn integrity_findings(
    card: &ProbeCard,
    timeline: &Timeline,
    errors: &RunLog,
    start_s: f64,
    findings: &mut Vec<Finding>,
) {
    let decoded_s = timeline.span_seconds();
    let missing = expected_video_duration(card)
        .filter(|_| !duration_is_estimated(&card.container.format))
        .filter(|&(e, slack)| e - decoded_s > slack)
        .map(|(e, _)| e);
    if let Some(expected) = missing {
        findings.push(Finding::new(
            "source_truncated",
            Severity::Warning,
            format!(
                "Only {decoded_s:.1} s of the video could be decoded, but the file says it lasts {expected:.1} s; it may be cut short or damaged. The output holds what could be decoded."
            ),
        ));
    }
    if errors.errors > 0 {
        let at = |t: Option<f64>| t.map(|t| (t - start_s).max(0.0));
        let when = match (at(errors.first_at_s), at(errors.last_at_s)) {
            (Some(a), Some(b)) if b - a > 1.0 => format!(" between about {a:.1} s and {b:.1} s"),
            (Some(a), _) => format!(" at about {a:.1} s"),
            _ => String::new(),
        };
        let severity = if errors.errors > 10 || missing.is_some() {
            Severity::Warning
        } else {
            Severity::Info
        };
        findings.push(Finding::new(
            "decode_errors",
            severity,
            format!(
                "FFmpeg reported {} decoding error{}{when}, starting with: {}. Pictures it could not decode are skipped or concealed, as in a player.",
                errors.errors,
                if errors.errors == 1 { "" } else { "s" },
                errors.first.first().map_or("", String::as_str),
            ),
        ));
    }
}

/// Pick scene cuts from per-frame scores: frames scoring at least
/// `threshold` that are the local maximum within two frames, at least
/// `min_gap` frames after the previous cut. Frame 0 is never a cut.
pub fn scene_cuts(scores: &[f32], threshold: f32, min_gap: usize) -> Vec<usize> {
    let mut cuts = Vec::new();
    let mut last: Option<usize> = None;
    for i in 1..scores.len() {
        let s = scores[i];
        if s < threshold {
            continue;
        }
        let lo = i.saturating_sub(2);
        let hi = (i + 2).min(scores.len() - 1);
        // A local maximum; on a tie the earliest frame wins.
        let is_peak = (lo..=hi).all(|j| match j.cmp(&i) {
            std::cmp::Ordering::Less => scores[j] < s,
            std::cmp::Ordering::Equal => true,
            std::cmp::Ordering::Greater => scores[j] <= s,
        });
        if !is_peak {
            continue;
        }
        if last.is_some_and(|l| i - l < min_gap) {
            continue;
        }
        cuts.push(i);
        last = Some(i);
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(multi: FieldStats, repeated: u64, flagged: u64, frames: u64) -> ScanReport {
        ScanReport {
            sampled_frames: frames,
            single: multi,
            multi,
            repeated_fields: repeated,
            flagged_interlaced: flagged,
            flagged_tff: flagged,
            repeat_flagged: 0,
            pulldown_regularity: 0.0,
            source_rate: Some(Rational::new(30_000, 1001)),
            scan: ScanType::Progressive,
        }
    }

    fn stats(tff: u64, bff: u64, progressive: u64) -> FieldStats {
        FieldStats {
            tff,
            bff,
            progressive,
            undetermined: 0,
        }
    }

    #[test]
    fn classifies() {
        // Progressive content in an interlaced-flagged stream (PsF).
        let r = report(stats(2, 0, 298), 0, 300, 300);
        assert_eq!(classify(&r, FieldOrder::Tff), ScanType::Progressive);
        // Real interlaced video.
        let r = report(stats(280, 5, 15), 0, 300, 300);
        assert_eq!(
            classify(&r, FieldOrder::Tff),
            ScanType::Interlaced {
                top_field_first: true
            }
        );
        let r = report(stats(3, 270, 27), 0, 300, 300);
        assert_eq!(
            classify(&r, FieldOrder::Unknown),
            ScanType::Interlaced {
                top_field_first: false
            }
        );
        // Mixed with reliable flags.
        let r = report(stats(100, 0, 200), 0, 100, 300);
        assert_eq!(
            classify(&r, FieldOrder::Tff),
            ScanType::Mixed {
                top_field_first: true,
                flags_reliable: true
            }
        );
        // Detail that fools idet: votes split between field orders.
        let r = report(stats(53, 52, 10), 0, 0, 115);
        assert_eq!(classify(&r, FieldOrder::Progressive), ScanType::Progressive);
        // ...but a flagged-interlaced stream with split votes stays interlaced.
        let r = report(stats(60, 55, 5), 0, 120, 120);
        assert_eq!(
            classify(&r, FieldOrder::Tff),
            ScanType::Interlaced {
                top_field_first: true
            }
        );
        // Nothing decided: trust the stream.
        let r = report(stats(0, 0, 0), 0, 0, 3);
        assert_eq!(
            classify(&r, FieldOrder::Bff),
            ScanType::Interlaced {
                top_field_first: false
            }
        );
        assert_eq!(classify(&r, FieldOrder::Progressive), ScanType::Progressive);
    }

    #[test]
    fn hard_telecine_is_recognised() {
        // What idet reports on 3:2 hard telecine (measured on an MPEG-2
        // telecine=pattern=23 clip): the multi-frame vote calls 98 % of
        // frames interlaced, the single-frame vote about 58 %, and two
        // frames in five repeat a field, on a five-frame cycle.
        let mut r = report(stats(197, 0, 4), 80, 201, 201);
        r.single = stats(117, 0, 84);
        r.pulldown_regularity = 0.97;
        let telecined = ScanType::Telecined {
            top_field_first: true,
        };
        assert_eq!(classify(&r, FieldOrder::Tff), telecined);
        let d = telecined.deinterlace().unwrap();
        assert!(d.inverse_telecine && !d.field_rate);
        assert_eq!(
            d.output_rate(Rational::new(30_000, 1001)),
            Rational::new(120_000, 5005)
        );

        // The same statistics without a five-frame cycle are not pulldown.
        let mut irregular = r.clone();
        irregular.pulldown_regularity = 0.55;
        assert_eq!(
            classify(&irregular, FieldOrder::Tff),
            ScanType::Interlaced {
                top_field_first: true
            }
        );
        // Nor at PAL rates, where film runs 2:2 and has no repeated fields.
        let mut pal = r.clone();
        pal.source_rate = Some(Rational::new(25, 1));
        assert_ne!(classify(&pal, FieldOrder::Tff), telecined);
        // Nor with no repeated fields at all (mixed content).
        let mut mixed = r;
        mixed.repeated_fields = 0;
        assert_ne!(classify(&mixed, FieldOrder::Tff), telecined);
    }

    #[test]
    fn pulldown_cycles_are_measured() {
        // Clean 3:2: frames 2 and 4 of every five repeat a field.
        let clean: Vec<bool> = (0..120).map(|i| i % 5 == 2 || i % 5 == 4).collect();
        let (on, total) = pulldown_regularity(&clean);
        assert_eq!(on, total);
        assert_eq!(total, 48);
        // An edit shifts the cadence once: only one chunk is disturbed.
        let mut edited = clean[..63].to_vec();
        edited.extend((0..57).map(|i| i % 5 == 0 || i % 5 == 2));
        let (on, total) = pulldown_regularity(&edited);
        #[allow(clippy::cast_precision_loss, reason = "small test values")]
        let share = on as f64 / total as f64;
        assert!(share > 0.85, "{share}");
        // Repeats spread evenly over the cycle are not pulldown.
        let spread: Vec<bool> = (0..120).map(|i| i % 3 == 0).collect();
        let (on, total) = pulldown_regularity(&spread);
        #[allow(clippy::cast_precision_loss, reason = "small test values")]
        let share = on as f64 / total as f64;
        assert!(share < 0.5, "{share}");
        assert_eq!(pulldown_regularity(&[false; 40]), (0, 0));
    }

    #[test]
    fn deinterlace_filters_and_time_bases() {
        let d = ScanType::Interlaced {
            top_field_first: true,
        }
        .deinterlace()
        .unwrap();
        assert_eq!(d.filter(), "bwdif=mode=send_field:parity=tff:deint=all");
        assert_eq!(
            d.output_time_base(Rational::new(1, 90_000)),
            Rational::new(1, 180_000)
        );
        assert_eq!(
            d.output_time_base(Rational::new(2, 50)),
            Rational::new(1, 50)
        );
        assert_eq!(d.output_rate(Rational::new(25, 1)), Rational::new(50, 1));
        let m = ScanType::Mixed {
            top_field_first: false,
            flags_reliable: true,
        }
        .deinterlace()
        .unwrap();
        assert_eq!(
            m.filter(),
            "bwdif=mode=send_frame:parity=auto:deint=interlaced"
        );
        // bwdif halves the time base in send_frame mode too (it can place a
        // frame between two source frames); the frame rate is unchanged.
        assert_eq!(
            m.output_time_base(Rational::new(1, 90_000)),
            Rational::new(1, 180_000)
        );
        assert_eq!(m.output_rate(Rational::new(25, 1)), Rational::new(25, 1));
        let t = ScanType::Telecined {
            top_field_first: false,
        }
        .deinterlace()
        .unwrap();
        assert_eq!(
            t.filter(),
            "fieldmatch=order=bff:combmatch=full,bwdif=mode=send_frame:parity=bff:deint=interlaced,decimate"
        );
        assert!(ScanType::Progressive.deinterlace().is_none());
        // Older serialized jobs have no inverse_telecine field.
        let old: Deinterlace =
            serde_json::from_str(r#"{"field_rate":true,"parity":"tff","only_flagged":false}"#)
                .unwrap();
        assert!(!old.inverse_telecine);
    }

    #[test]
    fn flag_windows_line_up_with_the_idet_windows() {
        let at = |start| Window {
            index: 0,
            start,
            frames: 200,
        };
        // An MPEG-TS clock starting at 1000 s: ten seconds in is 1010 s.
        assert_eq!(flags_interval(Some(1000.0), &at(10.0)), "1010.000000%+#200");
        assert_eq!(flags_interval(None, &at(10.0)), "10.000000%+#200");
        // The first window never seeks.
        assert_eq!(flags_interval(Some(1000.0), &at(0.0)), "%+#200");
    }

    #[test]
    fn frame_headers() {
        let r = parse_frame_header("frame:30   pts:15360   pts_time:1").unwrap();
        assert_eq!(r.pts, Some(15360));
        assert_eq!(r.pts_time, Some(1.0));
        let r = parse_frame_header("frame:0    pts:NOPTS   pts_time:NOPTS").unwrap();
        assert_eq!(r.pts, None);
        assert!(parse_frame_header("lavfi.scd.score=1").is_none());
    }

    #[test]
    fn stats_lines() {
        // A film frame made from decoded frame 9 of a 90 kHz stream.
        assert_eq!(
            parse_stats_line("7 1001/24000 13 9 1/90000"),
            Some(StatsLine {
                tb: Rational::new(1001, 24000),
                pts: Some(13),
                source: Some((9, Rational::new(1, 90_000))),
            })
        );
        // No timestamp, and no record of the decoded frame.
        assert_eq!(
            parse_stats_line("7 1/1200000 -9223372036854775808 18446744073709551615 0/1"),
            Some(StatsLine {
                tb: Rational::new(1, 1_200_000),
                pts: None,
                source: None,
            })
        );
        // The three fields older formats wrote still parse.
        assert_eq!(
            parse_stats_line("0 1001/24000 13").map(|s| (s.pts, s.source)),
            Some((Some(13), None))
        );
        assert_eq!(parse_stats_line("garbage"), None);
        assert_eq!(parse_stats_line(""), None);
    }

    #[test]
    fn estimated_durations() {
        assert!(duration_is_estimated("h264"));
        assert!(duration_is_estimated("hevc"));
        assert!(!duration_is_estimated("mov,mp4,m4a,3gp,3g2,mj2"));
        assert!(!duration_is_estimated("mpegts"));
    }

    #[test]
    fn cuts() {
        let mut s = vec![0.5f32; 100];
        s[30] = 18.0;
        s[31] = 12.0; // shoulder of the same cut
        s[60] = 40.0;
        s[62] = 25.0; // within two frames of a bigger peak
        s[90] = 11.0;
        assert_eq!(scene_cuts(&s, 10.0, 4), vec![30, 60, 90]);
        assert_eq!(scene_cuts(&s, 10.0, 40), vec![30, 90]);
        assert!(scene_cuts(&[50.0], 10.0, 1).is_empty());
    }

    /// The container's duration covers every stream: sound that runs on
    /// after the picture is not a sign that the video was cut short.
    #[test]
    fn the_container_duration_is_the_videos_only_in_a_video_only_file() {
        let card = |streams: &str| {
            let json = format!(
                r#"{{"streams":[
                  {{"index":0,"codec_name":"h264","codec_type":"video","width":160,"height":120,
                   "time_base":"1/1000","disposition":{{"default":1}}}}{streams}
                ],"format":{{"format_name":"matroska,webm","duration":"120.0"}}}}"#
            );
            crate::probe::card_from_json(Path::new("m.mkv"), 0, &json, None).unwrap()
        };
        // Nothing else in the file: the container's is the video's.
        assert_eq!(expected_video_duration(&card("")), Some((120.0, 2.4)));
        let cover = r#",{"index":1,"codec_name":"png","codec_type":"video","width":600,"height":600,"disposition":{"attached_pic":1}}"#;
        assert_eq!(expected_video_duration(&card(cover)), Some((120.0, 2.4)));
        // Sound, subtitles or data may run on after the picture: only a
        // shortfall no such overhang explains counts.
        for other in [
            r#",{"index":1,"codec_name":"aac","codec_type":"audio","sample_rate":"48000","channels":2,"disposition":{}}"#,
            r#",{"index":1,"codec_name":"subrip","codec_type":"subtitle","disposition":{}}"#,
            r#",{"index":1,"codec_type":"data","codec_tag_string":"tmcd","disposition":{}}"#,
        ] {
            assert_eq!(
                expected_video_duration(&card(other)),
                Some((120.0, 30.0)),
                "{other}"
            );
        }
        // The video's own duration is exact, whatever else the file holds.
        let mut tagged = card(
            r#",{"index":1,"codec_name":"aac","codec_type":"audio","sample_rate":"48000","channels":2,"disposition":{}}"#,
        );
        tagged.video.duration_s = Some(100.0);
        assert_eq!(expected_video_duration(&tagged), Some((100.0, 2.0)));
        tagged.video.duration_s = None;
        tagged.container.duration_s = None;
        assert_eq!(expected_video_duration(&tagged), None);
    }
}
