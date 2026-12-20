//! Trial runs of single streams in the output's real muxer, for
//! [`crate::encode::plan_streams_checked`].
//!
//! A trial copies or converts a few packets of one stream into a file of
//! the output's container and reads that file back. Trials count packets,
//! not seconds: a stream that starts late (audio delayed by a few seconds,
//! subtitles whose first cue comes minutes in) gives a trial of the first
//! half second nothing to write, and then Matroska writes a file no tool
//! can open, while MP4 and MOV leave the empty track out without a word.
//!
//! One bounded read of the source first finds where each stream's first
//! packets lie. A trial of a stream that starts far in seeks to a little
//! before its first packet, so it reads seconds, not the whole film. A
//! stream with no packet in that read is not tried at all, and nothing a
//! trial cannot find out counts against a stream: the plan then keeps the
//! choice its tables made, as an unchecked plan would.

use crate::control::CancelToken;
use crate::encode::{AudioPlan, Container, SubtitlePlan};
use crate::error::{MediaError, Result};
use crate::probe::{AudioInfo, ProbeCard};
use crate::process::{ManagedChild, run_capture_until};
use crate::tools::FfmpegTools;
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// How much of the source (seconds of its content) the first-packet read
/// covers. A stream with no packet in it is not tried.
const SCAN_WINDOW_S: u32 = 300;

/// The longest the first-packet read may take; streams it has not reached
/// by then are not tried.
const SCAN_BUDGET: Duration = Duration::from_secs(30);

/// A stream whose first packet lies further than this past the start of
/// the source is tried from a seek, not from the start.
const SEEK_AFTER_S: f64 = 10.0;

/// How far before a stream's first packet such a trial seeks, so that a
/// seek which lands a little late still finds it.
const SEEK_PREROLL_S: f64 = 5.0;

/// Packets of audio a trial writes: enough to read back and decode, few
/// enough to be quick. A copy writes no more than the first read saw.
const AUDIO_PACKETS: usize = 8;

/// Output packets of an audio conversion a trial writes. Encoders buffer
/// a little before their first packet, so this asks for less than
/// [`AUDIO_PACKETS`] of input.
const ENCODED_AUDIO_PACKETS: usize = 4;

/// Longest any single trial run may take. After one run takes this long
/// the remaining trials are not made: the source (or the drive it is on)
/// is too slow for the check to be worth its wait.
const RUN_TIMEOUT: Duration = Duration::from_secs(60);

/// What a trial found out about one way of carrying a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// It was written, read back as it should, and (audio) decodes.
    Works,
    /// It does not work, and why.
    Fails(String),
    /// It could not be tried, and why: nothing is known against it.
    Untested(String),
}

/// What the first-packet read found for one stream.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Seen {
    /// Time of its first packet, in seconds on the source's clock.
    first_s: f64,
    /// Packets seen, counted up to what a trial needs.
    packets: usize,
}

/// A stream the first-packet read looks for.
#[derive(Debug, Clone, Copy)]
struct Wanted {
    index: u32,
    /// Packets a trial needs; the read stops once every stream has them.
    packets: usize,
    /// Packets smaller than this carry nothing: `mov_text` fills the gaps
    /// between cues with 2-byte empty samples.
    min_size: u64,
}

/// Result of a trial run that read its file back.
enum Trial {
    /// `key=value` pairs ffprobe reports for the trial file's stream.
    Written(Vec<(String, String)>),
    /// Nothing of the stream reached the file.
    NoData,
    /// FFmpeg refused it, and why.
    Failed(String),
    /// It could not be found out, and why.
    Untested(String),
}

/// Why a stream is not tried once the job is stopped.
const CANCELLED: &str = "the job was stopped";

/// Trial runs of single streams in the output's muxer.
pub(crate) struct StreamCheck<'a> {
    tools: &'a FfmpegTools,
    card: &'a ProbeCard,
    container: Container,
    path: PathBuf,
    /// Stops the read and the trial running when it fires; no further
    /// trial is made.
    cancel: Option<&'a CancelToken>,
    /// Where the first packets of the streams to try lie.
    seen: HashMap<u32, Seen>,
    /// Why a stream the first-packet read did not see is not tried.
    unseen: String,
    /// Whether the first-packet read went through the whole source: a
    /// stream it did not see then holds no packets at all.
    whole: bool,
    /// Set once a run timed out or FFmpeg could not be started: no further
    /// trial is made, and this says why.
    gave_up: RefCell<Option<String>>,
    /// The channels each audio stream had when a trial read it back.
    channels: RefCell<HashMap<u32, u32>>,
}

impl<'a> StreamCheck<'a> {
    /// Prepare trials into `container` in `work_dir`, of the audio streams
    /// and the subtitle streams `subtitles` of `card`. Once `cancel` fires,
    /// the FFmpeg running is stopped and no stream is tried.
    ///
    /// # Errors
    ///
    /// Fails if `work_dir` cannot hold the trial file. Nothing else fails:
    /// what cannot be found out leaves streams untested.
    pub(crate) fn new(
        tools: &'a FfmpegTools,
        card: &'a ProbeCard,
        container: Container,
        work_dir: &Path,
        subtitles: &[u32],
        cancel: Option<&'a CancelToken>,
    ) -> Result<Self> {
        let path = work_dir.join(format!("kinolift-stream-check.{}", container.extension()));
        // FFmpeg failing to create the file would look like every stream
        // failing; find out here instead.
        std::fs::write(&path, b"").map_err(|source| MediaError::Io {
            action: "create a stream check file in",
            path: work_dir.to_path_buf(),
            source,
        })?;
        let mut wanted: Vec<Wanted> = card
            .audio
            .iter()
            .map(|a| Wanted {
                index: a.index,
                packets: AUDIO_PACKETS,
                min_size: 1,
            })
            .collect();
        wanted.extend(subtitles.iter().map(|&index| {
            let mov_text = card
                .subtitles
                .iter()
                .any(|s| s.index == index && s.codec == "mov_text");
            Wanted {
                index,
                packets: 1,
                min_size: if mov_text { 3 } else { 1 },
            }
        }));
        let Scan {
            seen,
            unseen,
            whole,
        } = scan(tools, card, &wanted, cancel);
        Ok(Self {
            tools,
            card,
            container,
            path,
            cancel,
            seen,
            unseen,
            whole,
            gave_up: RefCell::new(None),
            channels: RefCell::new(HashMap::new()),
        })
    }

    /// Whether stream `index` (one of the streams to try) holds no packets
    /// at all: the first-packet read went through the whole source without
    /// finding one. Recorders with an unplugged second device and files
    /// whose header lists streams the data never reaches have such streams.
    /// `false` when that is not known (the source is longer than the read).
    pub(crate) fn is_empty(&self, index: u32) -> bool {
        self.whole && !self.seen.contains_key(&index)
    }

    /// The channels audio stream `index` had when a trial read it back,
    /// if one did.
    pub(crate) fn channels(&self, index: u32) -> Option<u32> {
        self.channels.borrow().get(&index).copied()
    }

    /// Whether audio stream `a` carried as `plan` reads back with its
    /// channels and sample rate, and decodes without an error.
    pub(crate) fn audio(&self, a: &AudioInfo, plan: &AudioPlan) -> Verdict {
        let mut args = vec!["-map".to_string(), format!("0:{}", a.index)];
        let packets = match plan {
            AudioPlan::Copy { .. } => {
                args.extend(["-c:a".into(), "copy".into()]);
                AUDIO_PACKETS
            }
            AudioPlan::Encode { codec, bitrate, .. } => {
                args.extend(["-c:a".into(), codec.clone()]);
                if let Some(b) = bitrate {
                    args.extend(["-b:a".into(), b.clone()]);
                }
                ENCODED_AUDIO_PACKETS
            }
        };
        let copy = matches!(plan, AudioPlan::Copy { .. });
        let fields = match self.trial(a.index, &args, "-frames:a", packets, copy) {
            Trial::Written(fields) => fields,
            Trial::NoData => {
                return Verdict::Untested("no packet of it reached the trial file".into());
            }
            Trial::Failed(why) => return Verdict::Fails(why),
            Trial::Untested(why) => return Verdict::Untested(why),
        };
        let field = |key: &str| {
            fields
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
        };
        if let Some(why) = unknown_codec(field("codec_name")) {
            return Verdict::Fails(why);
        }
        // ffprobe reports 0 for what it did not find out, as the probe card
        // reports `None`: a stream that starts after the stretch of the
        // source FFmpeg reads (late audio in MPEG-TS) has no known channels
        // or rate.
        let number = |key: &str| {
            field(key)
                .and_then(|v| v.parse::<u32>().ok())
                .filter(|&v| v > 0)
        };
        if let Some(got) = number("channels") {
            self.channels.borrow_mut().insert(a.index, got);
        }
        if let (Some(want), Some(got)) = (a.channels, number("channels"))
            && want != got
        {
            return Verdict::Fails(format!("{got} channels instead of {want}"));
        }
        if let (Some(want), Some(got)) = (a.sample_rate, number("sample_rate"))
            && want != got
        {
            return Verdict::Fails(format!("{got} Hz instead of {want} Hz"));
        }
        let mut cmd = self.tools.ffmpeg_command();
        cmd.args(["-xerror", "-i"])
            .arg(&self.path)
            .args(["-map", "0:a:0", "-f", "null", "-"]);
        match run_capture_until("ffmpeg", cmd, RUN_TIMEOUT, self.cancel) {
            Ok(out) if out.stderr.iter().all(|l| l.trim().is_empty()) => Verdict::Works,
            Ok(out) => Verdict::Fails(format!(
                "it does not decode cleanly: {}",
                out.stderr.join(" ")
            )),
            Err(MediaError::ToolFailed { stderr, .. }) => {
                Verdict::Fails(format!("it does not decode: {}", ffmpeg_reason(&stderr)))
            }
            Err(MediaError::Cancelled) => Verdict::Untested(CANCELLED.into()),
            Err(e) => Verdict::Untested(self.give_up(&e)),
        }
    }

    /// Whether subtitles carried as `plan` read back under a codec FFmpeg
    /// recognises. One cue is enough: the muxer refuses or mislabels a
    /// codec when it writes the header.
    pub(crate) fn subtitles(&self, plan: &SubtitlePlan) -> Verdict {
        let (SubtitlePlan::Copy { index } | SubtitlePlan::Convert { index, .. }) = plan;
        let codec = match plan {
            SubtitlePlan::Copy { .. } => "copy",
            SubtitlePlan::Convert { codec, .. } => codec.as_str(),
        };
        let args = [
            "-map".to_string(),
            format!("0:{index}"),
            "-c:s".into(),
            codec.into(),
        ];
        let copy = matches!(plan, SubtitlePlan::Copy { .. });
        match self.trial(*index, &args, "-frames:s", 1, copy) {
            Trial::Written(fields) => match unknown_codec(
                fields
                    .iter()
                    .find(|(k, _)| k == "codec_name")
                    .map(|(_, v)| v.as_str()),
            ) {
                Some(why) => Verdict::Fails(why),
                None => Verdict::Works,
            },
            Trial::NoData => Verdict::Untested("no cue of it reached the trial file".into()),
            Trial::Failed(why) => Verdict::Fails(why),
            Trial::Untested(why) => Verdict::Untested(why),
        }
    }

    /// Write `packets` packets (`frames` names the option that counts them)
    /// of stream `index` with `args` into the trial file and read it back.
    /// A copy writes no more packets than the first-packet read saw, so it
    /// ends without reading on to the end of the source. A trial that
    /// seeked and found nothing is made again from the start, in case the
    /// seek landed past the stream's only packets.
    fn trial(
        &self,
        index: u32,
        args: &[String],
        frames: &str,
        packets: usize,
        copy: bool,
    ) -> Trial {
        if self.cancel.is_some_and(CancelToken::is_cancelled) {
            return Trial::Untested(CANCELLED.into());
        }
        if let Some(why) = self.gave_up.borrow().clone() {
            return Trial::Untested(why);
        }
        let Some(seen) = self.seen.get(&index).copied() else {
            return Trial::Untested(self.unseen.clone());
        };
        let packets = if copy {
            packets.min(seen.packets).max(1)
        } else {
            packets
        };
        let origin = self.card.container.start_time_s.unwrap_or(0.0);
        let target =
            (seen.first_s - origin > SEEK_AFTER_S).then_some(seen.first_s - SEEK_PREROLL_S);
        match self.trial_from(target, args, frames, packets) {
            Trial::NoData if target.is_some() => self.trial_from(None, args, frames, packets),
            other => other,
        }
    }

    fn trial_from(
        &self,
        seek: Option<f64>,
        args: &[String],
        frames: &str,
        packets: usize,
    ) -> Trial {
        let mut cmd = self.tools.ffmpeg_command();
        cmd.arg("-y");
        if let Some(t) = seek {
            // An absolute time on the source's clock, which is where the
            // first-packet read's times lie (MPEG-TS does not start at 0).
            cmd.args(["-seek_timestamp", "1", "-ss", &format!("{t:.6}")]);
        }
        cmd.arg("-i")
            .arg(crate::tools::input_arg(&self.card.path))
            .args(args)
            .args([frames, &packets.to_string(), "-f", self.container.muxer()])
            .arg(&self.path);
        match run_capture_until("ffmpeg", cmd, RUN_TIMEOUT, self.cancel) {
            Ok(_) => {}
            Err(MediaError::ToolFailed { stderr, .. }) => {
                return Trial::Failed(format!(
                    "FFmpeg cannot write it: {}",
                    ffmpeg_reason(&stderr)
                ));
            }
            Err(MediaError::Cancelled) => return Trial::Untested(CANCELLED.into()),
            Err(e) => return Trial::Untested(self.give_up(&e)),
        }
        let mut cmd = self.tools.ffprobe_command();
        cmd.args([
            "-count_packets",
            "-show_entries",
            "stream=codec_name,channels,sample_rate,nb_read_packets",
            "-of",
            "default=nw=1",
        ])
        .arg(&self.path);
        match run_capture_until("ffprobe", cmd, RUN_TIMEOUT, self.cancel) {
            Ok(out) => {
                let fields: Vec<(String, String)> = String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .filter_map(|l| l.split_once('='))
                    .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                    .collect();
                let read = fields
                    .iter()
                    .find(|(k, _)| k == "nb_read_packets")
                    .and_then(|(_, v)| v.parse::<u64>().ok());
                if read.unwrap_or(0) == 0 {
                    // MP4 and MOV leave out a track without packets;
                    // Matroska writes one ffprobe reads as having none.
                    Trial::NoData
                } else {
                    Trial::Written(fields)
                }
            }
            // Matroska without a single packet is not a valid file.
            Err(MediaError::ToolFailed { .. }) => Trial::NoData,
            Err(MediaError::Cancelled) => Trial::Untested(CANCELLED.into()),
            Err(e) => Trial::Untested(self.give_up(&e)),
        }
    }

    /// Make no further trial after `e` (a run that timed out, or a tool
    /// that could not be started); returns why.
    fn give_up(&self, e: &MediaError) -> String {
        let why = format!("the stream check stopped: {e}");
        tracing::warn!(target: "kinolift_media::encode", "{why}");
        *self.gave_up.borrow_mut() = Some(why.clone());
        why
    }
}

impl Drop for StreamCheck<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// The ffprobe run of [`scan`]: every packet of the first
/// [`SCAN_WINDOW_S`] seconds of the source.
fn scan_command(tools: &FfmpegTools, card: &ProbeCard) -> std::process::Command {
    let mut cmd = tools.ffprobe_command();
    cmd.args([
        "-read_intervals",
        &format!("%+{SCAN_WINDOW_S}"),
        "-show_entries",
        "packet=stream_index,pts_time,dts_time,size",
        "-of",
        "compact=p=0",
    ])
    .arg(crate::tools::input_arg(&card.path))
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    cmd
}

/// What the first-packet read found.
struct Scan {
    /// Where the first packets of the streams seen lie.
    seen: HashMap<u32, Seen>,
    /// Why the streams not seen were not.
    unseen: String,
    /// Whether the read went through the whole source.
    whole: bool,
}

/// Read the source from its start, at most [`SCAN_WINDOW_S`] seconds of
/// it and for at most [`SCAN_BUDGET`], until every stream in `wanted` has
/// shown the packets its trial needs, or `cancel` fires.
fn scan(
    tools: &FfmpegTools,
    card: &ProbeCard,
    wanted: &[Wanted],
    cancel: Option<&CancelToken>,
) -> Scan {
    let mut seen: HashMap<u32, Seen> = HashMap::new();
    let window = format!(
        "it has no packet in the first {} minutes of the source",
        SCAN_WINDOW_S / 60
    );
    let partial = |seen, unseen| Scan {
        seen,
        unseen,
        whole: false,
    };
    if wanted.is_empty() {
        return partial(seen, window);
    }
    let mut child = match ManagedChild::spawn("ffprobe", scan_command(tools, card)) {
        Ok(child) => child,
        Err(e) => return partial(seen, format!("the source could not be read: {e}")),
    };
    // A kill closes ffprobe's output, which ends the read below.
    if let Some(token) = cancel {
        child.kill_on_cancel(token);
    }
    let Some(stdout) = child.stdout.take() else {
        return partial(seen, "the source could not be read".into());
    };
    let (tx, rx) = mpsc::channel::<String>();
    let reader = std::thread::Builder::new()
        .name("ffprobe-packets".into())
        .spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
    if reader.is_err() {
        return partial(seen, "the source could not be read".into());
    }
    let deadline = Instant::now() + SCAN_BUDGET;
    let start_s = card.container.start_time_s.unwrap_or(0.0);
    let mut last_s = start_s;
    let mut cut_short = None;
    // Whether ffprobe ended by itself, having read all it was asked to.
    let mut finished = false;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(line) => {
                if let Some(packet) = parse_packet(&line)
                    && record(&mut seen, wanted, &packet, &mut last_s)
                {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                cut_short = Some(format!(
                    "the source could not be read that far within {} s",
                    SCAN_BUDGET.as_secs()
                ));
                break;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                match child.wait_until(Instant::now() + Duration::from_secs(5)) {
                    Ok(Some(status)) if status.success() => finished = true,
                    Ok(Some(_)) => {
                        let tail = child.stderr_tail().join("\n");
                        cut_short = Some(format!(
                            "the source could not be read that far: {}",
                            ffmpeg_reason(&tail)
                        ));
                    }
                    _ => {}
                }
                break;
            }
        }
    }
    // Ends ffprobe if it is still reading, which closes the pipe and so
    // ends the reader thread.
    child.kill();
    drop(rx);
    if let Ok(reader) = reader {
        let _ = crate::process::join_within(reader, crate::process::READER_PATIENCE);
    }
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return partial(seen, CANCELLED.into());
    }
    // ffprobe stops at the end of the window as it does at the end of the
    // file: only packets that end well before the window does show that
    // the file ended first.
    let whole = finished && last_s - start_s < f64::from(SCAN_WINDOW_S) - 1.0;
    Scan {
        seen,
        unseen: cut_short.unwrap_or(window),
        whole,
    }
}

/// Count `packet` for the stream of `wanted` it belongs to; `last_s` is the
/// time of the last packet that had one, for packets without. Returns
/// whether every stream has now shown the packets its trial needs.
fn record(
    seen: &mut HashMap<u32, Seen>,
    wanted: &[Wanted],
    packet: &Packet,
    last_s: &mut f64,
) -> bool {
    if let Some(t) = packet.time_s {
        *last_s = t;
    }
    let Some(w) = wanted.iter().find(|w| w.index == packet.stream) else {
        return false;
    };
    if packet.size < w.min_size {
        return false;
    }
    let entry = seen.entry(w.index).or_insert(Seen {
        first_s: packet.time_s.unwrap_or(*last_s),
        packets: 0,
    });
    entry.packets = (entry.packets + 1).min(w.packets);
    wanted
        .iter()
        .all(|w| seen.get(&w.index).is_some_and(|s| s.packets >= w.packets))
}

/// One packet line of the first-packet read.
#[derive(Debug, PartialEq)]
struct Packet {
    stream: u32,
    time_s: Option<f64>,
    size: u64,
}

/// Parse `stream_index=1|pts_time=3.000000|dts_time=3.000000|size=384`.
fn parse_packet(line: &str) -> Option<Packet> {
    let (mut stream, mut pts, mut dts, mut size) = (None, None, None, 0);
    for field in line.trim().split('|') {
        let Some((key, value)) = field.split_once('=') else {
            continue;
        };
        match key {
            "stream_index" => stream = value.parse().ok(),
            "pts_time" => pts = value.parse::<f64>().ok().filter(|t| t.is_finite()),
            "dts_time" => dts = value.parse::<f64>().ok().filter(|t| t.is_finite()),
            "size" => size = value.parse().unwrap_or(0),
            _ => {}
        }
    }
    Some(Packet {
        stream: stream?,
        time_s: pts.or(dts),
        size,
    })
}

/// Why a stream that read back as `codec` is unusable, if it is.
pub(crate) fn unknown_codec(codec: Option<&str>) -> Option<String> {
    match codec {
        Some(c) if !c.is_empty() && c != "unknown" && c != "none" => None,
        _ => Some("it reads back under a codec tag no player can decode".into()),
    }
}

/// FFmpeg's first message, which names the cause (later lines report the
/// consequences), without the `[muxer @ 0x…]` prefix.
fn ffmpeg_reason(stderr: &str) -> &str {
    let line = stderr
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("no message");
    match line.strip_prefix('[').and_then(|l| l.split_once("] ")) {
        Some((context, rest)) if context.contains(" @ ") => rest,
        _ => line,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::plan_streams_checked;
    use crate::process::run_capture;
    use crate::tools::LocateOptions;

    fn tools() -> Option<FfmpegTools> {
        let tools = FfmpegTools::locate(&LocateOptions::standard()).ok();
        if tools.is_none() {
            eprintln!("skipped: no FFmpeg");
        }
        tools
    }

    fn ffmpeg(tools: &FfmpegTools, args: &[&str]) {
        let mut cmd = tools.ffmpeg_command();
        cmd.arg("-y").args(args);
        run_capture("ffmpeg", cmd, Duration::from_secs(120)).unwrap();
    }

    #[test]
    fn packet_lines_are_read() {
        assert_eq!(
            parse_packet("stream_index=1|pts_time=3.000000|dts_time=2.960000|size=384"),
            Some(Packet {
                stream: 1,
                time_s: Some(3.0),
                size: 384
            })
        );
        assert_eq!(
            parse_packet("stream_index=0|pts_time=N/A|dts_time=1.5|size=2"),
            Some(Packet {
                stream: 0,
                time_s: Some(1.5),
                size: 2
            })
        );
        assert_eq!(
            parse_packet("stream_index=2|pts_time=N/A|dts_time=N/A|size=N/A"),
            Some(Packet {
                stream: 2,
                time_s: None,
                size: 0
            })
        );
        assert_eq!(parse_packet("pts_time=1.0|size=3"), None);
        assert_eq!(parse_packet(""), None);
    }

    #[test]
    fn ffmpeg_reasons_name_the_cause() {
        let stderr = "[mov @ 0x7fec18280] Could not find tag for codec pcm_dvd in stream #0, \
                      codec not currently supported in container\n\
                      [out#0/mov @ 0x7fec086c0] Could not write header: Invalid argument\n";
        assert_eq!(
            ffmpeg_reason(stderr),
            "Could not find tag for codec pcm_dvd in stream #0, codec not currently supported in container"
        );
        assert_eq!(ffmpeg_reason("\n  plain message \n"), "plain message");
        assert_eq!(ffmpeg_reason("[note] kept"), "[note] kept");
        assert_eq!(ffmpeg_reason(""), "no message");
    }

    /// The check catches both kinds of failure the tables once let
    /// through: a codec the muxer refuses (DVD LPCM in MOV) and one it
    /// writes under a tag no player reads (Blu-ray LPCM in MOV). It does so
    /// for audio that starts with the video and for audio that starts 15 s
    /// in, whose trials seek (and whose channels the probe did not find).
    #[test]
    fn the_stream_check_catches_unplayable_copies() {
        let Some(tools) = tools() else { return };
        let dir = tempfile::tempdir().unwrap();
        for (codec, muxer, ext) in [("pcm_bluray", "mpegts", "m2ts"), ("pcm_dvd", "vob", "vob")] {
            for offset in [0_u32, 15] {
                let label = format!("{codec} from {offset} s");
                let src = dir.path().join(format!("lpcm-{offset}.{ext}"));
                let video = format!("testsrc2=size=64x48:rate=25:duration={}", offset + 2);
                let offset_arg = offset.to_string();
                ffmpeg(
                    &tools,
                    &[
                        "-f",
                        "lavfi",
                        "-i",
                        &video,
                        "-itsoffset",
                        &offset_arg,
                        "-f",
                        "lavfi",
                        "-i",
                        "sine=frequency=440:duration=2:sample_rate=48000",
                        "-c:v",
                        "mpeg2video",
                        "-c:a",
                        codec,
                        "-ac",
                        "2",
                        "-f",
                        muxer,
                        src.to_str().unwrap(),
                    ],
                );
                let card = crate::probe::probe(&tools, &src).unwrap();
                let a = &card.audio[0];
                assert_eq!(a.codec, codec);
                {
                    let check =
                        StreamCheck::new(&tools, &card, Container::Mov, dir.path(), &[], None)
                            .unwrap();
                    let seen = check.seen[&a.index];
                    assert!(seen.first_s >= f64::from(offset) - 0.5, "{label}: {seen:?}");
                    let verdict = check.audio(a, &AudioPlan::Copy { index: a.index });
                    assert!(matches!(verdict, Verdict::Fails(_)), "{label}: {verdict:?}");
                    let pcm = AudioPlan::Encode {
                        index: a.index,
                        codec: "pcm_s24le".into(),
                        bitrate: None,
                    };
                    assert_eq!(check.audio(a, &pcm), Verdict::Works, "{label}");
                }
                // The planned conversion works and keeps the channels.
                let planned =
                    plan_streams_checked(&tools, &card, Container::Mov, dir.path(), None).unwrap();
                assert_eq!(
                    planned.audio,
                    [AudioPlan::Encode {
                        index: a.index,
                        codec: "pcm_s24le".into(),
                        bitrate: None
                    }],
                    "{label}"
                );
            }
        }
        // The check leaves nothing behind.
        assert!(!dir.path().join("kinolift-stream-check.mov").exists());
    }

    /// Streams that start late are tried with their first packets, from
    /// the start or from a seek; a stream without packets is not tried.
    #[test]
    fn late_and_empty_streams() {
        let Some(tools) = tools() else { return };
        let dir = tempfile::tempdir().unwrap();
        let srt = dir.path().join("cues.srt");
        std::fs::write(
            &srt,
            "1\n00:00:04,000 --> 00:00:05,000\nEarly enough.\n\n\
             2\n00:00:30,000 --> 00:00:31,000\nLate.\n",
        )
        .unwrap();
        let late = dir.path().join("cues-late.srt");
        std::fs::write(&late, "1\n00:00:25,000 --> 00:00:26,000\nLate.\n").unwrap();
        let empty = dir.path().join("cues-empty.srt");
        std::fs::write(&empty, "1\n00:05:00,000 --> 00:05:01,000\nAfter the end.\n").unwrap();
        let src = dir.path().join("late.mkv");
        ffmpeg(
            &tools,
            &[
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x48:rate=25:duration=32",
                "-itsoffset",
                "3",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=29:sample_rate=48000",
                "-itsoffset",
                "20",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=880:duration=12:sample_rate=48000",
                "-i",
                srt.to_str().unwrap(),
                "-i",
                late.to_str().unwrap(),
                "-i",
                empty.to_str().unwrap(),
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-map",
                "2:a",
                "-map",
                "3:s",
                "-map",
                "4:s",
                "-map",
                "5:s",
                "-c:v",
                "mpeg2video",
                "-c:a",
                "ac3",
                "-c:s",
                "srt",
                "-t",
                "32",
                src.to_str().unwrap(),
            ],
        );
        let card = crate::probe::probe(&tools, &src).unwrap();
        let subtitles: Vec<u32> = card.subtitles.iter().map(|s| s.index).collect();
        assert_eq!((card.audio.len(), subtitles.len()), (2, 3));
        for container in [Container::Matroska, Container::Mp4, Container::Mov] {
            let check =
                StreamCheck::new(&tools, &card, container, dir.path(), &subtitles, None).unwrap();
            for a in &card.audio {
                let copy = AudioPlan::Copy { index: a.index };
                assert_eq!(check.audio(a, &copy), Verdict::Works, "{container:?} {a:?}");
            }
            let text = match container {
                Container::Matroska => "srt",
                Container::Mp4 | Container::Mov => "mov_text",
            };
            for (k, &index) in subtitles.iter().enumerate() {
                let plan = SubtitlePlan::Convert {
                    index,
                    codec: text.into(),
                };
                let verdict = check.subtitles(&plan);
                if k < 2 {
                    assert_eq!(verdict, Verdict::Works, "{container:?} subtitles {k}");
                } else {
                    assert!(
                        matches!(&verdict, Verdict::Untested(why) if why.contains("no packet")),
                        "{container:?}: {verdict:?}"
                    );
                }
            }
        }
    }
}
