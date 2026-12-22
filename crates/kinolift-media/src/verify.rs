//! Checking a finished output against its source.
//!
//! Every job ends here. The output must hold one video frame per timeline
//! frame, each within half a frame of its source time, and its video must
//! last as long as the timeline, within a frame. Each audio stream must
//! read back under a codec FFmpeg knows, sit against the video where it sat
//! in the source (within half a frame) and last as long as the source's.
//! The video and every audio stream the job encoded must decode without a
//! single error (a copied stream holds the source's own packets, damage
//! and all), and the picture must carry the size, pixel aspect ratio and
//! colour tags the job wrote, with no rotation flag. A failed check is a
//! precise problem in the report, never a silent "done".
//!
//! The cost is bounded. The output is demuxed once for all its streams and
//! decoded once; of the source, only the first and last seconds of its
//! audio are read (all of it only when those do not show where a stream
//! starts and ends). Reads time out in proportion to the file size and the
//! decode only when FFmpeg stops making progress. A check that cannot
//! finish is listed in [`VerifyReport::incomplete`] instead of failing a
//! finished output.

use crate::color::{self, Matrix, OutputColor, Primaries, Provenance, Range, Tagged, Transfer};
use crate::control::{CancelToken, Progress};
use crate::error::{MediaError, Result};
use crate::probe::{self, ProbeCard, ProbeOptions, Rational};
use crate::stream_check::unknown_codec;
use crate::timeline::{DISCONTINUITY_THRESHOLD_S, Origin, Timeline, has_discontinuous_timestamps};
use crate::tools::{FfmpegTools, capture, run_logged};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

/// How one audio stream compares.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioCheck {
    /// Output stream position among the output's audio streams.
    pub output_position: usize,
    /// Source stream index.
    pub source_index: u32,
    /// Source duration in seconds.
    pub source_s: f64,
    /// Output duration in seconds.
    pub output_s: f64,
    /// Whether the stream was copied bit for bit (otherwise re-encoded).
    #[serde(default)]
    pub copied: bool,
    /// How much later (positive) or earlier the audio plays against the
    /// video than in the source, in seconds; `None` when it could not be
    /// measured.
    #[serde(default)]
    pub offset_error_s: Option<f64>,
}

/// The result of verifying an output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifyReport {
    /// Video packets in the output.
    pub video_packets: usize,
    /// Frames the timeline says there should be.
    pub expected_frames: usize,
    /// Largest difference between an output frame time and its source
    /// time, both measured from the first frame, in seconds.
    pub max_pts_error_s: f64,
    /// Allowed timestamp error (half the typical frame duration).
    pub tolerance_s: f64,
    /// Audio streams compared, in output order.
    pub audio: Vec<AudioCheck>,
    /// Everything that is wrong; empty when the output is good.
    pub problems: Vec<String>,
    /// How much longer (positive) or shorter the output's video lasts than
    /// the timeline, in seconds.
    #[serde(default)]
    pub duration_error_s: f64,
    /// Video frames that decoded, when the output was decoded.
    #[serde(default)]
    pub decoded_frames: Option<u64>,
    /// Checks that could not run to the end, and why. They do not fail the
    /// output ([`VerifyReport::ok`] ignores them), but it is not fully
    /// verified ([`VerifyReport::fully_verified`]).
    #[serde(default)]
    pub incomplete: Vec<String>,
}

impl VerifyReport {
    /// Whether the output passed every check that ran.
    pub fn ok(&self) -> bool {
        self.problems.is_empty()
    }

    /// Whether every check ran to the end and passed.
    pub fn fully_verified(&self) -> bool {
        self.problems.is_empty() && self.incomplete.is_empty()
    }
}

/// The frames the job wrote: their size and pixel aspect ratio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameGeometry {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Sample (pixel) aspect ratio.
    pub sar: Rational,
}

/// What [`verify_with`] checks beyond the timeline.
#[derive(Debug, Clone)]
pub struct VerifyOptions<'a> {
    /// Source index of each audio stream the output carries, in output
    /// order.
    pub audio_sources: &'a [u32],
    /// The colour the job tagged the output with (for an RGB encoder, the
    /// matrix and range it writes follow from the pixel format).
    pub color: Option<OutputColor>,
    /// The frames the job wrote.
    pub geometry: Option<FrameGeometry>,
    /// Decode the whole output and require a clean decode (on by default;
    /// when off, the report lists the check as incomplete).
    pub decode: bool,
    /// Cancellation.
    pub cancel: Option<&'a CancelToken>,
}

impl Default for VerifyOptions<'_> {
    fn default() -> Self {
        Self {
            audio_sources: &[],
            color: None,
            geometry: None,
            decode: true,
            cancel: None,
        }
    }
}

/// Copied audio streams may differ by this much (container rounding).
/// Re-encoded streams may also gain up to one packet of end padding.
const AUDIO_TOLERANCE_S: f64 = 0.05;

/// Seconds of the source's audio read from its start, and from its end,
/// to find where each stream starts and ends.
const SOURCE_WINDOW_S: f64 = 10.0;

/// How long decoding the output may go without any progress report
/// before the clean-decode check gives up.
const DECODE_STALL: Duration = Duration::from_secs(120);

/// Slowest read speed a demux pass is allowed for (bytes per second): a
/// slow USB 2 disk or network share. Reads take time in proportion to the
/// file size, so their timeouts do too.
const SLOWEST_READ: u64 = 8 << 20;

fn read_timeout(bytes: u64) -> Duration {
    Duration::from_secs(60 + bytes / SLOWEST_READ)
}

#[allow(
    clippy::cast_precision_loss,
    reason = "timestamps in ticks stay far below 2^53 (millennia at any real time base), where f64 is exact"
)]
fn seconds(ticks: i64, tb: Rational) -> f64 {
    ticks as f64 * tb.as_f64()
}

// ---- packet tables -------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Packet {
    pts: i64,
    duration: i64,
    /// Samples the decoder drops from the start of this packet (priming).
    skip: i64,
}

#[derive(Debug, Default)]
struct StreamPackets {
    /// The codec as ffprobe names it (`unknown` for a codec tag it does not
    /// know), when it listed the stream.
    codec: Option<String>,
    time_base: Option<Rational>,
    sample_rate: Option<u32>,
    /// Packets with a timestamp, in file order.
    packets: Vec<Packet>,
    /// Packets without one.
    missing_pts: usize,
}

/// Where a stream starts and ends, in seconds.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Span {
    /// Timestamp of the earliest packet.
    first: f64,
    /// Priming the decoder drops from that packet.
    skip: f64,
    /// Where the last packet ends.
    end: f64,
    /// Typical packet duration.
    packet: f64,
    /// One tick of the stream's time base.
    tick: f64,
}

impl Span {
    /// Where the first sample that is played (not priming) starts.
    fn content_start(&self) -> f64 {
        self.first + self.skip
    }
}

impl StreamPackets {
    fn span(&self) -> Option<Span> {
        let tb = self.time_base?;
        let first = self.packets.iter().min_by_key(|p| p.pts)?;
        let end = self
            .packets
            .iter()
            .map(|p| p.pts.saturating_add(p.duration.max(0)))
            .max()?;
        let mut durations: Vec<i64> = self
            .packets
            .iter()
            .map(|p| p.duration)
            .filter(|d| *d > 0)
            .collect();
        let packet = if durations.is_empty() {
            0
        } else {
            let mid = durations.len() / 2;
            *durations.select_nth_unstable(mid).1
        };
        #[allow(
            clippy::cast_precision_loss,
            reason = "an encoder's priming is a few thousand samples"
        )]
        let skip_s = match self.sample_rate {
            Some(rate) if rate > 0 && first.skip > 0 => first.skip as f64 / f64::from(rate),
            _ => 0.0,
        };
        Some(Span {
            first: seconds(first.pts, tb),
            skip: skip_s,
            end: seconds(end, tb),
            packet: seconds(packet, tb),
            tick: tb.as_f64(),
        })
    }

    /// The longest step between consecutive timestamps (the first, if
    /// several are as long): where it starts, in seconds after the first
    /// timestamp, and how long it is, in seconds.
    fn longest_step(&self) -> Option<(f64, f64)> {
        self.steps_over(f64::NEG_INFINITY).into_iter().fold(
            None,
            |longest: Option<(f64, f64)>, (at, step)| {
                if longest.is_none_or(|(_, l)| step > l) {
                    Some((at, step))
                } else {
                    longest
                }
            },
        )
    }

    /// Every step between consecutive timestamps longer than `threshold_s`,
    /// in order: where it starts, in seconds after the first timestamp, and
    /// how long it is, in seconds.
    fn steps_over(&self, threshold_s: f64) -> Vec<(f64, f64)> {
        let Some(tb) = self.time_base else {
            return Vec::new();
        };
        let mut pts: Vec<i64> = self.packets.iter().map(|p| p.pts).collect();
        pts.sort_unstable();
        let Some(&first) = pts.first() else {
            return Vec::new();
        };
        pts.windows(2)
            .map(|w| {
                (
                    seconds(w[0] - first, tb),
                    seconds(w[1].saturating_sub(w[0]), tb),
                )
            })
            .filter(|&(_, step)| step > threshold_s)
            .collect()
    }
}

type PacketTable = BTreeMap<u32, StreamPackets>;

/// Parse ffprobe's `compact` packet and stream listing, for example
/// `packet|stream_index=1|pts=-21|duration=21|side_datum/skip_samples:skip_samples=1024`
/// and `stream|index=1|codec_name=aac|sample_rate=48000|time_base=1/1000`.
fn parse_packet_table(text: &str) -> PacketTable {
    let mut table = PacketTable::new();
    for line in text.lines() {
        let mut fields = line.split('|');
        let section = fields.next();
        let pairs = fields.filter_map(|f| f.split_once('='));
        match section {
            Some("packet") => {
                let (mut index, mut pts, mut duration, mut skip) = (None, None, 0, 0);
                for (key, value) in pairs {
                    match key {
                        "stream_index" => index = value.parse::<u32>().ok(),
                        "pts" => pts = value.parse::<i64>().ok(),
                        "duration" => duration = value.parse().unwrap_or(0),
                        _ if key.ends_with("skip_samples") => skip = value.parse().unwrap_or(0),
                        _ => {}
                    }
                }
                let Some(index) = index else { continue };
                let stream = table.entry(index).or_default();
                match pts {
                    Some(pts) => stream.packets.push(Packet {
                        pts,
                        duration,
                        skip,
                    }),
                    None => stream.missing_pts += 1,
                }
            }
            Some("stream") => {
                let (mut index, mut codec, mut time_base, mut sample_rate) =
                    (None, None, None, None);
                for (key, value) in pairs {
                    match key {
                        "index" => index = value.parse::<u32>().ok(),
                        "codec_name" => codec = Some(value.to_string()),
                        "time_base" => time_base = Rational::parse(value),
                        "sample_rate" => sample_rate = value.parse::<u32>().ok(),
                        _ => {}
                    }
                }
                if let Some(index) = index {
                    let stream = table.entry(index).or_default();
                    stream.codec = codec;
                    stream.time_base = time_base;
                    stream.sample_rate = sample_rate;
                }
            }
            _ => {}
        }
    }
    table
}

/// Every packet's timestamp, duration and priming, for the selected
/// streams and intervals, in one demux pass.
fn read_packets(
    tools: &FfmpegTools,
    path: &Path,
    select: Option<&str>,
    intervals: Option<&str>,
    timeout: Duration,
    cancel: Option<&CancelToken>,
) -> Result<PacketTable> {
    let mut cmd = tools.ffprobe_command();
    if let Some(select) = select {
        cmd.args(["-select_streams", select]);
    }
    if let Some(intervals) = intervals {
        cmd.args(["-read_intervals", intervals]);
    }
    cmd.args([
        "-show_entries",
        "packet=stream_index,pts,duration:packet_side_data=skip_samples:stream=index,codec_name,time_base,sample_rate",
        "-of",
        "compact=p=1",
    ])
    .arg(path);
    let out = capture("ffprobe", cmd, timeout, cancel)?;
    Ok(parse_packet_table(&String::from_utf8_lossy(&out)))
}

/// Where each wanted stream of the source starts and ends: audio streams,
/// and the video stream when it is wanted too. Reads the first and last
/// seconds of the source; reads all of it only when those do not show a
/// stream's start and end.
fn source_spans(
    tools: &FfmpegTools,
    source: &ProbeCard,
    wanted: &[u32],
    cancel: Option<&CancelToken>,
) -> Result<BTreeMap<u32, Span>> {
    let spans = |table: &PacketTable| -> BTreeMap<u32, Span> {
        wanted
            .iter()
            .filter_map(|&i| Some((i, table.get(&i)?.span()?)))
            .collect()
    };
    // Only the audio, unless the video is wanted too.
    let select = (!wanted.contains(&source.video.index)).then_some("a");
    let timeout = read_timeout(source.size_bytes);
    if let Some(duration) = source
        .container
        .duration_s
        .filter(|d| *d > 2.0 * SOURCE_WINDOW_S)
    {
        // Intervals are absolute timestamps.
        let tail = source.container.start_time_s.unwrap_or(0.0) + duration - SOURCE_WINDOW_S;
        let window = format!("%+{SOURCE_WINDOW_S},{tail:.6}%");
        let table = read_packets(tools, &source.path, select, Some(&window), timeout, cancel)?;
        let found = spans(&table);
        let head_end = found
            .values()
            .map(|s| s.first)
            .fold(f64::INFINITY, f64::min)
            + SOURCE_WINDOW_S
            - 0.5;
        let complete = wanted.iter().all(|i| {
            found
                .get(i)
                .is_some_and(|s| s.first < head_end && s.end >= tail)
        });
        if complete {
            return Ok(found);
        }
        tracing::debug!(
            "the first and last seconds of the source do not show where every stream starts and ends; reading all of them"
        );
    }
    let table = read_packets(tools, &source.path, select, None, timeout, cancel)?;
    Ok(spans(&table))
}

/// Whether the source's stream `index` pauses about as long as `step_s`
/// near `at_s` (an absolute source time, seconds), reading only a few
/// seconds around it.
fn source_pauses_too(
    tools: &FfmpegTools,
    source: &ProbeCard,
    index: u32,
    at_s: f64,
    step_s: f64,
    cancel: Option<&CancelToken>,
) -> Result<bool> {
    const MARGIN_S: f64 = 2.0;
    let window = format!("{:.6}%{:.6}", at_s - MARGIN_S, at_s + step_s + MARGIN_S);
    let table = read_packets(
        tools,
        &source.path,
        Some(&index.to_string()),
        Some(&window),
        read_timeout(source.size_bytes),
        cancel,
    )?;
    let Some(stream) = table.get(&index) else {
        return Ok(false);
    };
    let Some(tb) = stream.time_base else {
        return Ok(false);
    };
    let mut pts: Vec<i64> = stream.packets.iter().map(|p| p.pts).collect();
    pts.sort_unstable();
    // A copy keeps the step exactly; allow a second for a re-encode.
    Ok(pts.windows(2).any(|w| {
        let start = seconds(w[0], tb);
        let step = seconds(w[1].saturating_sub(w[0]), tb);
        (start - at_s).abs() <= MARGIN_S && (step - step_s).abs() <= 1.0
    }))
}

/// Whether output audio stream `position` holds the very packets of the
/// source stream it came from (the same codec: copied, not re-encoded).
fn audio_is_copied(
    source: &ProbeCard,
    out: &ProbeCard,
    audio_sources: &[u32],
    position: usize,
) -> bool {
    let (Some(out_info), Some(&source_index)) =
        (out.audio.get(position), audio_sources.get(position))
    else {
        return false;
    };
    source
        .audio
        .iter()
        .find(|a| a.index == source_index)
        .is_some_and(|a| a.codec == out_info.codec)
}

// ---- the checks ----------------------------------------------------------

/// Verify `output` against `source` and the `timeline` the job rendered:
/// frame timing, duration, audio codecs, sync and length, and a clean
/// decode.
///
/// `audio_sources` lists, in output order, the source index of each audio
/// stream the output carries. [`verify_with`] also checks the picture's
/// size, aspect ratio and colour tags, reports progress and can be
/// cancelled.
///
/// # Errors
///
/// Fails only if the output cannot be read at all, or FFmpeg cannot be
/// run; everything else is reported in [`VerifyReport::problems`].
pub fn verify(
    tools: &FfmpegTools,
    source: &ProbeCard,
    timeline: &Timeline,
    output: &Path,
    audio_sources: &[u32],
) -> Result<VerifyReport> {
    let opts = VerifyOptions {
        audio_sources,
        ..VerifyOptions::default()
    };
    verify_with(tools, source, timeline, output, &opts, &mut |_| {})
}

/// Verify `output` against `source`, the `timeline` the job rendered and
/// what `opts` says the job wrote. `on_progress` follows the decode of the
/// output, the longest step.
///
/// # Errors
///
/// Fails if the output cannot be read at all, FFmpeg cannot be run, or the
/// run is cancelled; everything else is reported in
/// [`VerifyReport::problems`] or, for checks that could not finish,
/// [`VerifyReport::incomplete`].
pub fn verify_with(
    tools: &FfmpegTools,
    source: &ProbeCard,
    timeline: &Timeline,
    output: &Path,
    opts: &VerifyOptions<'_>,
    on_progress: &mut dyn FnMut(&Progress),
) -> Result<VerifyReport> {
    let out = probe::probe_until(tools, output, &ProbeOptions::default(), opts.cancel)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "timestamps in ticks stay far below 2^53 (millennia at any real time base), where f64 is exact"
    )]
    let tolerance_s = 0.5 * timeline.median_delta() as f64 * timeline.time_base.as_f64();
    let mut report = VerifyReport {
        video_packets: 0,
        expected_frames: timeline.len(),
        max_pts_error_s: 0.0,
        tolerance_s,
        audio: Vec::new(),
        problems: Vec::new(),
        duration_error_s: 0.0,
        decoded_frames: None,
        incomplete: Vec::new(),
    };
    check_picture(&out, opts, &mut report);
    // Output audio streams under no codec FFmpeg knows, by position.
    let mut unplayable = vec![false; out.audio.len()];
    match read_packets(
        tools,
        output,
        None,
        None,
        read_timeout(out.size_bytes),
        opts.cancel,
    ) {
        Ok(table) => {
            let discontinuous = has_discontinuous_timestamps(&source.container.format);
            check_video(timeline, &out, &table, discontinuous, &mut report);
            unplayable = check_audio_codecs(&out, &table, &mut report);
            if !opts.audio_sources.is_empty() {
                check_audio(tools, source, timeline, &out, &table, opts, &mut report)?;
            }
        }
        Err(MediaError::Timeout { seconds, .. }) => report.incomplete.push(format!(
            "the output's timestamps could not be read within {seconds} s, so frame timing, duration and audio were not checked"
        )),
        Err(e) => return Err(e),
    }
    if opts.decode {
        // Copied audio holds the source's own packets, damage and all; its
        // placement and length are checked above. Audio under no codec
        // FFmpeg knows has no decoder, and is a problem already: decoding
        // it would stop the decode of everything else.
        let decode_audio: Vec<bool> = (0..out.audio.len())
            .map(|position| {
                !unplayable[position]
                    && !audio_is_copied(source, &out, opts.audio_sources, position)
            })
            .collect();
        check_decode(
            tools,
            output,
            &out,
            &decode_audio,
            opts.cancel,
            on_progress,
            &mut report,
        )?;
    } else {
        report
            .incomplete
            .push("the output was not decoded (the clean-decode check was turned off)".into());
    }
    Ok(report)
}

/// Frame count, per-frame timing, duration and jumps of the video.
fn check_video(
    timeline: &Timeline,
    out: &ProbeCard,
    table: &PacketTable,
    discontinuous_source: bool,
    report: &mut VerifyReport,
) {
    let Some(stream) = table.get(&out.video.index) else {
        report
            .problems
            .push("the output has no video packets".into());
        return;
    };
    let tb = stream.time_base.unwrap_or(out.video.time_base);
    let mut video: Vec<(i64, i64)> = stream.packets.iter().map(|p| (p.pts, p.duration)).collect();
    video.sort_unstable();
    report.video_packets = video.len() + stream.missing_pts;
    if stream.missing_pts > 0 {
        report.problems.push(format!(
            "{} of the output's video frames have no timestamp",
            stream.missing_pts
        ));
    }
    let expected = timeline.len();
    if report.video_packets != expected {
        report.problems.push(format!(
            "the output has {} video frames, the source timeline {expected}",
            report.video_packets
        ));
    }

    let mut listed = 0;
    if let (Some(&(first_out, _)), Some(&first_src)) = (video.first(), timeline.pts.first()) {
        for (i, ((pts, _), &src)) in video.iter().zip(&timeline.pts).enumerate() {
            let out_s = seconds(pts - first_out, tb);
            let src_s = seconds(src - first_src, timeline.time_base);
            let err = (out_s - src_s).abs();
            report.max_pts_error_s = report.max_pts_error_s.max(err);
            if err > report.tolerance_s && listed < 8 {
                listed += 1;
                report.problems.push(format!(
                    "frame {i} is shown at {out_s:.4} s instead of {src_s:.4} s"
                ));
            }
        }
    }

    // A single frame has no duration of its own to compare.
    if timeline.len() > 1
        && let (Some(&(first, _)), Some(&(last, last_duration))) = (video.first(), video.last())
    {
        let last_duration = if last_duration > 0 {
            last_duration
        } else {
            timeline_ticks_in(timeline, tb)
        };
        let out_span = seconds(last + last_duration - first, tb);
        let src_span = timeline.span_seconds();
        report.duration_error_s = out_span - src_span;
        let frame = 2.0 * report.tolerance_s + tb.as_f64() + timeline.time_base.as_f64();
        if report.duration_error_s.abs() > frame {
            report.problems.push(format!(
                "the output's video lasts {out_span:.3} s, the source's {src_span:.3} s"
            ));
        }
    }

    // MPEG-TS/PS timestamps restart at splices; the analysis refuses such
    // sources, so a long step in the output means one slipped through.
    if discontinuous_source
        && let Some((at, step)) = stream.longest_step()
        && step > DISCONTINUITY_THRESHOLD_S
    {
        report.problems.push(format!(
            "the output's video jumps by {step:.1} s at {at:.1} s"
        ));
    }
}

/// The timeline's typical frame duration, in ticks of `tb`.
fn timeline_ticks_in(timeline: &Timeline, tb: Rational) -> i64 {
    let frame_s = seconds(timeline.median_delta(), timeline.time_base);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a frame's length in the output's ticks is small"
    )]
    let ticks = (frame_s / tb.as_f64()).round() as i64;
    ticks.max(1)
}

/// How far the timeline's first timestamp may be from the source's, in
/// seconds: nothing when it was read from the source, half a tick when the
/// analysis made it (rounded, as film frames are placed).
fn start_slack(timeline: &Timeline) -> f64 {
    if timeline.origin == Origin::Decoded {
        0.0
    } else {
        0.5 * timeline.time_base.as_f64()
    }
}

/// Report output audio stream `position` if it starts `error_s` seconds
/// later (or, negative, earlier) against the video than in the source, and
/// that is more than `slack_s`.
fn note_audio_offset(position: usize, error_s: f64, slack_s: f64, report: &mut VerifyReport) {
    if error_s.abs() > slack_s {
        report.problems.push(format!(
            "audio stream {position} plays {:.0} ms {} against the video than in the source",
            error_s.abs() * 1000.0,
            if error_s > 0.0 { "later" } else { "earlier" },
        ));
    }
}

/// Every audio stream of the output must read back under a codec FFmpeg
/// knows: one a muxer wrote under a tag nothing reads back (Blu-ray LPCM
/// copied into MOV) cannot be played. Returns which streams, by position,
/// cannot.
fn check_audio_codecs(
    out: &ProbeCard,
    table: &PacketTable,
    report: &mut VerifyReport,
) -> Vec<bool> {
    out.audio
        .iter()
        .enumerate()
        .map(|(position, a)| {
            let Some(codec) = table.get(&a.index).and_then(|s| s.codec.as_deref()) else {
                return false;
            };
            let Some(why) = unknown_codec(Some(codec)) else {
                return false;
            };
            report.problems.push(format!(
                "audio stream {position} of the output cannot be played: {why} ({})",
                a.codec
            ));
            true
        })
        .collect()
}

/// Audio streams: present, as long as the source's, in sync with the
/// video as in the source, and without jumps.
///
/// A source stream with no packets at all (an empty track the stream plan
/// could not tell apart, in a source longer than its first read) has no
/// sound to keep: the output's stream may be empty too, or left out by the
/// muxer (MP4 and MOV leave empty tracks out), and that is no problem.
fn check_audio(
    tools: &FfmpegTools,
    source: &ProbeCard,
    timeline: &Timeline,
    out: &ProbeCard,
    table: &PacketTable,
    opts: &VerifyOptions<'_>,
    report: &mut VerifyReport,
) -> Result<()> {
    // Film frames are timed by the analysis rather than read from the
    // source, so where the source's own video ends is read too.
    let film = timeline.origin == Origin::Retimed;
    let mut wanted = opts.audio_sources.to_vec();
    if film {
        wanted.push(source.video.index);
    }
    let source_spans = match source_spans(tools, source, &wanted, opts.cancel) {
        Ok(spans) => spans,
        Err(MediaError::Cancelled) => return Err(MediaError::Cancelled),
        Err(e) => {
            if aligned_audio(out, opts.audio_sources, None).is_none() {
                report.problems.push(count_problem(out, opts.audio_sources));
            }
            let note = format!(
                "the source's audio could not be read ({e}), so audio sync and length were not checked"
            );
            report.incomplete.push(note);
            return Ok(());
        }
    };
    let empty_in_source = |index: &u32| !source_spans.contains_key(index);
    let aligned =
        aligned_audio(out, opts.audio_sources, Some(&source_spans)).unwrap_or_else(|| {
            report.problems.push(count_problem(out, opts.audio_sources));
            opts.audio_sources.to_vec()
        });
    // Where the video starts: in the output, its earliest frame; in the
    // source, the timeline's first frame (the frame the output starts
    // with, after any undecodable leading pictures).
    let video = table.get(&out.video.index).and_then(StreamPackets::span);
    let source_video_s = (!timeline.is_empty()).then(|| timeline.seconds(0));
    let discontinuous = has_discontinuous_timestamps(&source.container.format);
    let timeline_slack = start_slack(timeline);
    // Where the sound starts against the source's and the output's
    // picture ends, for the first audio stream measured on both sides.
    let mut ends: Option<(f64, f64, f64)> = None;

    for (position, &source_index) in aligned.iter().enumerate() {
        let Some(out_info) = out.audio.get(position) else {
            continue;
        };
        let stream = table.get(&out_info.index);
        let Some(o) = stream.and_then(StreamPackets::span) else {
            if !empty_in_source(&source_index) {
                report.problems.push(format!(
                    "audio stream {position} of the output has no packets"
                ));
            }
            continue;
        };
        let Some(s) = source_spans.get(&source_index).copied() else {
            report.incomplete.push(format!(
                "the source's audio stream {source_index} has no packets to compare with"
            ));
            continue;
        };
        // A copied stream holds the very same packets, priming included;
        // a re-encoded one has the new encoder's priming, which its
        // container signals, so compare where the sound itself starts.
        let copied = audio_is_copied(source, out, &aligned, position);
        let (src_start, out_start) = if copied {
            (s.first, o.first)
        } else {
            (s.content_start(), o.content_start())
        };
        let source_s = s.end - src_start;
        let output_s = o.end - out_start;
        let length_slack = AUDIO_TOLERANCE_S + if copied { 0.0 } else { o.packet };
        if (source_s - output_s).abs() > length_slack {
            report.problems.push(format!(
                "audio stream {position} lasts {output_s:.3} s, the source {source_s:.3} s"
            ));
        }
        let offset_error_s = video.zip(source_video_s).map(|(v, source_video)| {
            // Each of the four timestamps may be off by a tick.
            let slack = report.tolerance_s + o.tick + s.tick + v.tick + timeline_slack;
            let error = (out_start - v.first) - (src_start - source_video);
            note_audio_offset(position, error, slack, report);
            error
        });
        if ends.is_none() {
            ends = Some((src_start, out_start, o.tick + s.tick));
        }
        if discontinuous && let Some(stream) = stream {
            check_audio_jumps(
                tools,
                source,
                (source_index, s.first),
                (position, stream),
                opts.cancel,
                report,
            )?;
        }
        report.audio.push(AudioCheck {
            output_position: position,
            source_index,
            source_s,
            output_s,
            copied,
            offset_error_s,
        });
    }
    if film
        && let (Some(v), Some(&source_video), Some(sound)) =
            (video, source_spans.get(&source.video.index), ends)
    {
        check_film_end(timeline, v, source_video, sound, report);
    }
    Ok(())
}

/// The source stream of each audio stream of `out`, in output order:
/// `written` (what the job wrote), less the streams the source holds no
/// packets of when the muxer left those out (MP4 and MOV leave empty
/// tracks out), as far as `source_spans` shows them. `None` when the
/// output's streams cannot be matched to them.
fn aligned_audio(
    out: &ProbeCard,
    written: &[u32],
    source_spans: Option<&BTreeMap<u32, Span>>,
) -> Option<Vec<u32>> {
    if out.audio.len() == written.len() {
        return Some(written.to_vec());
    }
    let spans = source_spans?;
    let kept: Vec<u32> = written
        .iter()
        .copied()
        .filter(|i| spans.contains_key(i))
        .collect();
    (kept.len() == out.audio.len()).then_some(kept)
}

/// The problem of an output whose audio streams do not match the `written`
/// ones.
fn count_problem(out: &ProbeCard, written: &[u32]) -> String {
    format!(
        "the output has {} audio streams, the job wrote {}",
        out.audio.len(),
        written.len()
    )
}

/// Film frames are timed by the analysis, not read from the source, so the
/// output is held against the source's own video too, independently of
/// the timeline: its picture must end where the source's does, against the
/// sound. `sound` is where the first audio stream starts in the source and
/// in the output, and their ticks. The film's last frame and the source's
/// may differ by up to a frame of each.
fn check_film_end(
    timeline: &Timeline,
    video: Span,
    source_video: Span,
    (src_start, out_start, ticks): (f64, f64, f64),
    report: &mut VerifyReport,
) {
    let frame = seconds(timeline.median_delta(), timeline.time_base);
    let error = (video.end - out_start) - (source_video.end - src_start);
    let slack = report.tolerance_s + frame + source_video.packet.max(frame) + video.tick + ticks;
    if error.abs() > slack {
        report.problems.push(format!(
            "the output's picture ends {:.3} s {} against its sound than the source's",
            error.abs(),
            if error > 0.0 { "later" } else { "earlier" },
        ));
    }
}

/// Most long steps in one output audio stream that are looked up in the
/// source, each with a small read.
const MAX_JUMPS_CHECKED: usize = 16;

/// Steps of more than 10 s in an audio stream of an output made from an
/// MPEG-TS/PS source, where the clock can jump: the analysis refuses video
/// whose clock jumps, so a jump in the output is a problem, unless the
/// source's stream pauses there too (an audio description or second
/// language track that stops between programmes is copied as it is).
fn check_audio_jumps(
    tools: &FfmpegTools,
    source: &ProbeCard,
    (source_index, source_first): (u32, f64),
    (position, stream): (usize, &StreamPackets),
    cancel: Option<&CancelToken>,
    report: &mut VerifyReport,
) -> Result<()> {
    let steps = stream.steps_over(DISCONTINUITY_THRESHOLD_S);
    for &(at, step) in steps.iter().take(MAX_JUMPS_CHECKED) {
        match source_pauses_too(tools, source, source_index, source_first + at, step, cancel) {
            Ok(true) => {}
            Ok(false) => report.problems.push(format!(
                "audio stream {position} of the output jumps by {step:.1} s at {at:.1} s, where the source's does not"
            )),
            Err(MediaError::Cancelled) => return Err(MediaError::Cancelled),
            Err(e) => report.incomplete.push(format!(
                "the source's audio stream {source_index} could not be read around {at:.1} s ({e}), so a {step:.1} s jump in the output's was not checked"
            )),
        }
    }
    if steps.len() > MAX_JUMPS_CHECKED {
        report.incomplete.push(format!(
            "audio stream {position} of the output has {} pauses longer than {DISCONTINUITY_THRESHOLD_S:.0} s; only the first {MAX_JUMPS_CHECKED} were checked against the source",
            steps.len()
        ));
    }
    Ok(())
}

/// Rotation flag, frame size, pixel aspect ratio and colour tags.
fn check_picture(out: &ProbeCard, opts: &VerifyOptions<'_>, report: &mut VerifyReport) {
    let v = &out.video;
    if v.rotation_ccw != 0 {
        report.problems.push(format!(
            "the output is flagged to be shown rotated by {}°, but its frames are already upright",
            v.rotation_ccw
        ));
    }
    if let Some(g) = opts.geometry {
        // Odd sizes are padded by one pixel for subsampled chroma.
        let fits = |actual: u32, wanted: u32| actual == wanted || actual == wanted + wanted % 2;
        if !fits(v.width, g.width) || !fits(v.height, g.height) {
            report.problems.push(format!(
                "the output's frames are {}x{}, the job wrote {}x{}",
                v.width, v.height, g.width, g.height
            ));
        }
        if !same_ratio(v.sar, g.sar) && !shown_alike(v.width, v.sar, g.sar) {
            report.problems.push(format!(
                "the output's pixels have an aspect ratio of {} instead of {}",
                v.sar, g.sar
            ));
        }
    }
    if let Some(color) = opts.color {
        check_color(&v.color, &v.pix_fmt, color, report);
    }
}

/// The colour tags the output records against the ones the job wrote.
fn check_color(
    recorded: &color::ColorInfo,
    pix_fmt: &str,
    written: OutputColor,
    report: &mut VerifyReport,
) {
    let expected = if color::is_rgb_format(pix_fmt) {
        OutputColor {
            matrix: Matrix::Rgb,
            range: Range::Full,
            ..written
        }
    } else {
        written
    };
    let checks = [
        (
            "matrix",
            name_if_tagged(recorded.matrix, Matrix::ffmpeg_name),
            expected.matrix.ffmpeg_name(),
        ),
        (
            "primaries",
            name_if_tagged(recorded.primaries, Primaries::ffmpeg_name),
            expected.primaries.ffmpeg_name(),
        ),
        (
            "transfer",
            name_if_tagged(recorded.transfer, Transfer::ffmpeg_name),
            expected.transfer.ffmpeg_name(),
        ),
        (
            "range",
            name_if_tagged(recorded.range, Range::ffmpeg_name),
            expected.range.ffmpeg_name(),
        ),
    ];
    let mut wrong = Vec::new();
    let mut untagged = Vec::new();
    for (what, recorded, wanted) in checks {
        match recorded {
            Some(name) if name != wanted => {
                wrong.push(format!("{what} {name} instead of {wanted}"));
            }
            Some(_) => {}
            None => untagged.push(what),
        }
    }
    if !wrong.is_empty() {
        report.problems.push(format!(
            "the output is tagged with the wrong colour: {}",
            wrong.join(", ")
        ));
    }
    if !untagged.is_empty() {
        report.incomplete.push(format!(
            "the output does not record its colour {}, so {} not checked",
            untagged.join(", "),
            if untagged.len() == 1 {
                "it was"
            } else {
                "they were"
            },
        ));
    }
}

/// The FFmpeg name of a colour property the stream actually records.
fn name_if_tagged<T: Copy>(tagged: Tagged<T>, name: fn(T) -> &'static str) -> Option<&'static str> {
    (tagged.source != Provenance::Inferred).then(|| name(tagged.value))
}

/// Whether frames `width` pixels wide with pixels of aspect `a` are shown
/// as wide, to the pixel, as with `b`. A container that records the shown
/// size rather than the ratio cannot tell such ratios apart: Matroska, as
/// FFmpeg writes it, records nothing when the shown width rounds to the
/// frame's own, and the file reads back with square pixels. A source whose
/// pixels are that close to square is then written as well as the
/// container allows, and is not a failure.
fn shown_alike(width: u32, a: Rational, b: Rational) -> bool {
    let shown = |r: Rational| {
        let (num, den) = if r.num <= 0 || r.den <= 0 {
            (1, 1)
        } else {
            (i128::from(r.num), i128::from(r.den))
        };
        (2 * i128::from(width) * num + den) / (2 * den)
    };
    shown(a) == shown(b)
}

/// Whether two ratios are equal (an unset ratio counts as square pixels).
fn same_ratio(a: Rational, b: Rational) -> bool {
    let norm = |r: Rational| {
        if r.num <= 0 || r.den <= 0 {
            (1, 1)
        } else {
            (i128::from(r.num), i128::from(r.den))
        }
    };
    let (an, ad) = norm(a);
    let (bn, bd) = norm(b);
    an * bd == bn * ad
}

/// Decode the whole output's video, and the audio streams `decode_audio`
/// marks by position (those the job encoded, not copies, whose packets are
/// the source's own, damage and all); FFmpeg must report nothing.
fn check_decode(
    tools: &FfmpegTools,
    output: &Path,
    out: &ProbeCard,
    decode_audio: &[bool],
    cancel: Option<&CancelToken>,
    on_progress: &mut dyn FnMut(&Progress),
    report: &mut VerifyReport,
) -> Result<()> {
    let mut cmd = tools.ffmpeg_command();
    cmd.args(["-progress", "pipe:1", "-stats_period", "1", "-i"])
        .arg(output)
        .args(["-map", &format!("0:{}", out.video.index)]);
    for (position, a) in out.audio.iter().enumerate() {
        if decode_audio.get(position).copied().unwrap_or(false) {
            cmd.args(["-map", &format!("0:{}", a.index)]);
        }
    }
    // Frames keep their own timestamps, in the stream's own time base: the
    // default (one tick per nominal frame) would make FFmpeg report frames
    // that share a tick whenever the nominal rate is lower than the real one.
    cmd.args(["-fps_mode", "passthrough", "-enc_time_base:v", "demux"])
        .args(["-f", "null", "-"]);
    let cannot_decode = |why: &str| {
        format!(
            "this FFmpeg cannot decode the output's {} video ({why}), so the clean-decode check did not run",
            out.video.codec
        )
    };
    match run_logged(cmd, cancel, Some(DECODE_STALL), on_progress) {
        Ok(log) => {
            let first = log.first.first().map_or("", String::as_str);
            if log.errors > 0 && is_missing_decoder(first) {
                report.incomplete.push(cannot_decode(first));
                return Ok(());
            }
            let decoded = log.progress.frames;
            report.decoded_frames = Some(decoded);
            if log.errors > 0 {
                report.problems.push(format!(
                    "the output does not decode cleanly: FFmpeg reported {} error{}, starting with: {first}",
                    log.errors,
                    if log.errors == 1 { "" } else { "s" },
                ));
            }
            if report.video_packets > 0 && decoded != report.video_packets as u64 {
                report.problems.push(format!(
                    "{decoded} of the output's {} video frames decode",
                    report.video_packets
                ));
            }
        }
        Err(MediaError::Timeout { seconds, .. }) => report.incomplete.push(format!(
            "decoding the output made no progress for {seconds} s, so the clean-decode check did not finish"
        )),
        Err(MediaError::ToolFailed { stderr, .. }) => {
            let last = stderr.lines().last().unwrap_or("").to_string();
            if is_missing_decoder(&stderr) {
                report.incomplete.push(cannot_decode(&last));
            } else {
                report
                    .problems
                    .push(format!("the output cannot be decoded: {last}"));
            }
        }
        Err(e) => return Err(e),
    }
    Ok(())
}

/// Whether FFmpeg's error text says it has no software decoder for the
/// codec (a build that can encode AV1 but decode it only in hardware).
fn is_missing_decoder(text: &str) -> bool {
    let t = text.to_ascii_lowercase();
    t.contains("no decoder found") || t.contains("support hardware accelerated")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_tables_are_parsed() {
        let text = "packet|stream_index=0|pts=0|duration=40\n\
                    packet|stream_index=1|pts=-21|duration=21|side_datum/skip_samples:skip_samples=1024\n\
                    packet|stream_index=0|pts=80|duration=40\n\
                    packet|stream_index=0|pts=40|duration=40|\n\
                    packet|stream_index=1|pts=0|duration=21\n\
                    packet|stream_index=1|pts=N/A|duration=N/A\n\
                    stream|index=0|codec_name=h264|time_base=1/1000\n\
                    stream|index=1|codec_name=unknown|sample_rate=48000|time_base=1/1000\n";
        let table = parse_packet_table(text);
        let video = &table[&0];
        assert_eq!(video.codec.as_deref(), Some("h264"));
        assert_eq!(table[&1].codec.as_deref(), Some("unknown"));
        assert_eq!(video.packets.len(), 3);
        assert_eq!(video.time_base, Some(Rational::new(1, 1000)));
        let (at, step) = video.longest_step().unwrap();
        assert!(at.abs() < 1e-12 && (step - 0.04).abs() < 1e-12);
        let v = video.span().unwrap();
        assert!((v.end - 0.12).abs() < 1e-9);
        let audio = &table[&1];
        assert_eq!(audio.missing_pts, 1);
        let a = audio.span().unwrap();
        assert!((a.first + 0.021).abs() < 1e-9);
        assert!((a.skip - 1024.0 / 48_000.0).abs() < 1e-12);
        assert!((a.content_start() - (1024.0 / 48_000.0 - 0.021)).abs() < 1e-12);
        assert!((a.end - 0.021).abs() < 1e-9);
        assert!((a.packet - 0.021).abs() < 1e-9);
        // Older builds name the side data section differently.
        let old = parse_packet_table(
            "packet|stream_index=2|pts=-1024|duration=1024|side_data|skip_samples=1024\nstream|index=2|sample_rate=44100|time_base=1/44100\n",
        );
        assert_eq!(old[&2].packets[0].skip, 1024);
        assert!(parse_packet_table("garbage\n\n").is_empty());
        // Without a time base nothing can be measured.
        assert!(
            parse_packet_table("packet|stream_index=3|pts=5|duration=1\n")[&3]
                .span()
                .is_none()
        );
    }

    #[test]
    fn ratios_compare_by_value() {
        assert!(same_ratio(Rational::new(16, 15), Rational::new(32, 30)));
        assert!(same_ratio(Rational::new(0, 1), Rational::new(1, 1)));
        assert!(!same_ratio(Rational::new(16, 15), Rational::new(1, 1)));
    }

    /// Ratios a few parts in ten thousand from square show a frame at its
    /// own width, as square pixels do; a real difference shows otherwise.
    #[test]
    fn ratios_that_show_alike_are_alike() {
        let square = Rational::new(1, 1);
        assert!(shown_alike(320, Rational::new(1001, 1000), square));
        assert!(shown_alike(1080, Rational::new(5760, 5759), square));
        assert!(!shown_alike(320, Rational::new(101, 100), square));
        assert!(!shown_alike(720, Rational::new(8, 9), square));
        assert!(shown_alike(720, Rational::new(8, 9), Rational::new(16, 18)));
    }

    #[test]
    fn timeouts_follow_the_file_size() {
        assert_eq!(read_timeout(0), Duration::from_secs(60));
        // 50 GB on a slow disk: well over the old fixed 600 s.
        assert!(read_timeout(50_000_000_000) > Duration::from_secs(5000));
    }

    #[test]
    fn missing_decoders_are_recognised() {
        assert!(is_missing_decoder(
            "Decoding requested, but no decoder found for: av1"
        ));
        assert!(is_missing_decoder(
            "Your platform doesn't support hardware accelerated AV1 decoding."
        ));
        assert!(!is_missing_decoder(
            "[h264 @ 0x1] Invalid NAL unit size (1234 > 99)."
        ));
    }
}
