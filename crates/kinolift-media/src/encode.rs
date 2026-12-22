//! Encoding restored frames and muxing them with the source's other
//! streams, in one FFmpeg process.
//!
//! Frames arrive over NUT stamped with the source's own timestamps, and the
//! same FFmpeg process reads the source file for audio, subtitles, chapters,
//! attachments and metadata. Both inputs keep their original clocks
//! (`-copyts`), so audio stays in sync with video by construction, including
//! variable frame rate and offset starts.
//!
//! Output is written to a partial file next to the destination and renamed
//! into place only after FFmpeg succeeds, so a crash or cancel never leaves
//! a truncated file under the name the user asked for. Once every frame has
//! been accepted the result is never deleted: if FFmpeg fails while
//! finishing, or the file cannot be moved into place, it is kept under a
//! visible name and [`MediaError::OutputKept`] says where.
//!
//! The same building blocks drive resumable jobs: [`crate::segment`]
//! encodes runs of frames into video-only segment files with exactly the
//! encoder settings used here, and [`crate::mux`] joins them and adds the
//! source's other streams the way this module does.

use crate::color::{Matrix, OutputColor, Range};
use crate::control::CancelToken;
use crate::error::{MediaError, Result};
use crate::nut::{FOURCC_RGB48LE, NutError, NutWriter, RawVideoStream};
use crate::probe::{HdrMetadata, ProbeCard, Rational};
use crate::process::{ManagedChild, run_capture};
use crate::stream_check::{StreamCheck, Verdict};
use crate::tools::FfmpegTools;
use serde::{Deserialize, Serialize};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::time::Duration;

// ---- containers ----------------------------------------------------------

/// Output container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Container {
    /// Matroska: the widest choice of codecs.
    Matroska,
    /// MP4: the most compatible.
    Mp4,
    /// `QuickTime`: for ProRes and editing workflows.
    Mov,
}

impl Container {
    /// FFmpeg muxer name.
    pub fn muxer(self) -> &'static str {
        match self {
            Container::Matroska => "matroska",
            Container::Mp4 => "mp4",
            Container::Mov => "mov",
        }
    }

    /// Usual file extension.
    pub fn extension(self) -> &'static str {
        match self {
            Container::Matroska => "mkv",
            Container::Mp4 => "mp4",
            Container::Mov => "mov",
        }
    }

    /// Container implied by a file name.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "mkv" | "mka" => Some(Container::Matroska),
            "mp4" | "m4v" => Some(Container::Mp4),
            "mov" | "qt" => Some(Container::Mov),
            _ => None,
        }
    }

    /// The natural output for a source: MP4 family stays MP4 family,
    /// everything else (MKV, AVI, MPEG-PS/TS, VOB, FLV, WMV) becomes MKV,
    /// which takes the widest range of codecs. Streams MKV cannot hold
    /// either (some LPCM flavours, teletext, TTML) are converted or dropped
    /// by [`plan_streams`], with a reason.
    pub fn default_for(card: &ProbeCard) -> Self {
        let f = &card.container.format;
        if f.contains("mov") || f.contains("mp4") {
            let ext = card
                .path
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase);
            if ext.as_deref() == Some("mov") {
                Container::Mov
            } else {
                Container::Mp4
            }
        } else {
            Container::Matroska
        }
    }

    /// Whether this container can carry `codec` video. FFmpeg's `QuickTime`
    /// muxer refuses AV1 ("only supported in MP4 and AVIF").
    pub fn holds_video(self, codec: Codec) -> bool {
        match self {
            Container::Matroska => true,
            Container::Mp4 => matches!(codec, Codec::Hevc | Codec::H264 | Codec::Av1),
            Container::Mov => !matches!(codec, Codec::Ffv1 | Codec::Av1),
        }
    }

    /// The containers that can carry `codec`, for error messages
    /// ("MKV or MOV").
    pub fn names_holding(codec: Codec) -> String {
        let names: Vec<&str> = [Container::Matroska, Container::Mp4, Container::Mov]
            .into_iter()
            .filter(|c| c.holds_video(codec))
            .map(|c| match c {
                Container::Matroska => "MKV",
                Container::Mp4 => "MP4",
                Container::Mov => "MOV",
            })
            .collect();
        match names.as_slice() {
            [] => String::new(),
            [one] => (*one).to_string(),
            [init @ .., last] => format!("{} or {last}", init.join(", ")),
        }
    }
}

// ---- video encoders ------------------------------------------------------

/// Video codec family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Codec {
    /// H.265 / HEVC, 10-bit.
    Hevc,
    /// H.264 / AVC, 8-bit for compatibility.
    H264,
    /// AV1, 10-bit.
    Av1,
    /// Apple ProRes 422 HQ, 10-bit, for editing.
    ProRes,
    /// FFV1, lossless 16-bit RGB, for archiving.
    Ffv1,
}

impl Codec {
    /// The encoders Kinolift drives for this codec, best first. Software
    /// encoders lead where they are both better and LGPL-compatible; GPL
    /// ones (x264, x265) are only present in user-supplied or opt-in builds.
    /// Every one has settings ([`VideoEncoder::new`] knows it), so each is a
    /// real choice: for the automatic pick, for `doctor`, and in advice.
    pub fn candidates(self) -> &'static [&'static str] {
        match self {
            Codec::Hevc => &[
                "libx265",
                "hevc_videotoolbox",
                "hevc_nvenc",
                "hevc_amf",
                "hevc_qsv",
                "hevc_mf",
            ],
            Codec::H264 => &[
                "libx264",
                "h264_videotoolbox",
                "h264_nvenc",
                "h264_amf",
                "h264_qsv",
                "h264_mf",
                "libopenh264",
            ],
            Codec::Av1 => &["libsvtav1", "av1_nvenc", "av1_qsv", "av1_amf", "libaom-av1"],
            Codec::ProRes => &["prores_ks", "prores_videotoolbox"],
            Codec::Ffv1 => &["ffv1"],
        }
    }

    /// Encoders of this codec that FFmpeg builds have but Kinolift does
    /// not drive yet: VAAPI needs a device and an upload step. Known so
    /// that naming one says so, rather than that the name is unknown.
    pub fn not_driven(self) -> &'static [&'static str] {
        match self {
            Codec::Hevc => &["hevc_vaapi"],
            Codec::H264 => &["h264_vaapi"],
            Codec::Av1 => &["av1_vaapi"],
            Codec::ProRes | Codec::Ffv1 => &[],
        }
    }

    /// The codec an FFmpeg encoder writes, for the encoders Kinolift knows:
    /// those it drives and those it does not drive yet.
    pub fn of_encoder(name: &str) -> Option<Self> {
        [
            Codec::Hevc,
            Codec::H264,
            Codec::Av1,
            Codec::ProRes,
            Codec::Ffv1,
        ]
        .into_iter()
        .find(|c| c.candidates().contains(&name) || c.not_driven().contains(&name))
    }
}

/// How hard to compress.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quality {
    /// Visually lossless; large files.
    Archival,
    /// Excellent quality at sensible sizes.
    #[default]
    High,
    /// Smaller files, still clean.
    Compact,
}

/// A fully specified video encoder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoEncoder {
    /// Codec family.
    pub codec: Codec,
    /// FFmpeg encoder name.
    pub name: String,
    /// Pixel format fed to the encoder.
    pub pix_fmt: String,
    /// Encoder options. Options that depend on the frame size are completed
    /// by [`VideoEncoder::sized_for`] when the encoder starts.
    pub args: Vec<String>,
    /// Whether the encoder takes RGB (no YUV matrix).
    pub rgb: bool,
    /// The quality tier the options were chosen for.
    #[serde(default)]
    pub quality: Quality,
    /// Rate control by bit rate instead of constant quality, with the rate
    /// derived from the frame size and frame rate when the encoder starts.
    /// Used for `VideoToolbox` where FFmpeg offers no constant quality
    /// (every Mac without Apple Silicon, and x86-64 FFmpeg under Rosetta).
    #[serde(default)]
    pub bitrate_mode: bool,
}

fn args(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_string()).collect()
}

/// Smallest FFV1 slice count (at least 16, for threading) whose slices FFV1
/// version 3 can code at `width`×`height` 16-bit RGB. `ffv1enc` accepts a
/// count only if some grid of `v` rows by `h` columns (`v ≤ h < 2v`) keeps
/// each slice under its context limit,
/// `ceil(W/h)·ceil(H/v)·(16+1)·3 ≤ 8·2²⁴`; a fixed 16 fails above about
/// 42 megapixels.
fn ffv1_slices(width: u32, height: u32) -> Option<u64> {
    let (w, h) = (u64::from(width), u64::from(height));
    let mut best: Option<u64> = None;
    for rows in 2..32u64 {
        for cols in rows..2 * rows {
            let count = rows * cols;
            if count < 16 || cols > w || rows > h {
                continue;
            }
            let fits = w.div_ceil(cols) * h.div_ceil(rows) * 17 * 3 <= 8 << 24;
            if fits && best.is_none_or(|b| count < b) {
                best = Some(count);
            }
        }
    }
    best
}

/// Replace the value after `key` in `args`, or append `key value`.
fn set_arg(args: &mut Vec<String>, key: &str, value: String) {
    if let Some(pos) = args.iter().position(|a| a == key)
        && let Some(slot) = args.get_mut(pos + 1)
    {
        *slot = value;
        return;
    }
    args.push(key.to_string());
    args.push(value);
}

/// Remove `key` and its value from `args`.
fn remove_arg(args: &mut Vec<String>, key: &str) {
    if let Some(pos) = args.iter().position(|a| a == key) {
        let end = (pos + 2).min(args.len());
        args.drain(pos..end);
    }
}

/// Picks a setting by quality tier.
#[derive(Clone, Copy)]
struct Tier(Quality);

impl Tier {
    fn pick(
        self,
        archival: &'static str,
        high: &'static str,
        compact: &'static str,
    ) -> &'static str {
        match self.0 {
            Quality::Archival => archival,
            Quality::High => high,
            Quality::Compact => compact,
        }
    }
}

/// Pixel format, options, and whether the encoder takes RGB.
type Settings = (&'static str, Vec<String>, bool);

/// Settings of the software encoders.
///
/// x265 spends the time only for Archival (`slow`). For High and Compact it
/// uses `medium`, which needs a half to a third of the CPU per frame, CPU
/// that decoding and CPU inference compete for: x265 `slow` alone held
/// 1440p jobs to 4-6 fps on a 32-core machine. Measured on 60 frames of
/// 2560x1440 camera footage and of a flat-shaded animation, against the
/// encoder's input:
///
/// - x265 High, `medium` CRF 16 against `slow` CRF 18: PSNR within 0.3 dB,
///   VMAF 95.9 and 96.5 against 96.3 and 96.7 (transparent), 12-14 %
///   larger, 0.44 and 0.24 CPU-seconds per frame against 0.91 and 0.70.
/// - x265 Compact, `medium` CRF 22 against `slow` CRF 23: the same size,
///   VMAF 0.6-1.0 lower, 2.4-2.9 times less CPU.
/// - x264 stays `slow`: it needs only 0.21 CPU-seconds per frame there, and
///   `medium` saves a quarter of that but makes flat animation up to 18 %
///   larger at the same quality.
/// - SVT-AV1 keeps its presets: one step faster saves 10-17 % of its 0.27
///   CPU-seconds per frame but makes flat animation 21 % larger.
fn software_settings(name: &str, t: Tier) -> Option<Settings> {
    Some(match name {
        "libx265" => (
            "yuv420p10le",
            args(&[
                "-crf",
                t.pick("14", "16", "22"),
                "-preset",
                t.pick("slow", "medium", "medium"),
                "-x265-params",
                "log-level=error",
            ]),
            false,
        ),
        "libx264" => (
            "yuv420p",
            args(&["-crf", t.pick("12", "16", "21"), "-preset", "slow"]),
            false,
        ),
        "libsvtav1" => (
            "yuv420p10le",
            args(&[
                "-crf",
                t.pick("18", "24", "32"),
                "-preset",
                t.pick("4", "5", "7"),
                "-svtav1-params",
                "tune=0",
            ]),
            false,
        ),
        "libaom-av1" => (
            "yuv420p10le",
            args(&[
                "-crf",
                t.pick("18", "24", "32"),
                "-b:v",
                "0",
                "-cpu-used",
                "4",
                "-row-mt",
                "1",
            ]),
            false,
        ),
        "libopenh264" => (
            "yuv420p",
            args(&["-b:v", t.pick("40M", "20M", "8M")]),
            false,
        ),
        "prores_ks" => (
            "yuv422p10le",
            args(&["-profile:v", t.pick("3", "3", "2"), "-vendor", "apl0"]),
            false,
        ),
        "ffv1" => (
            "gbrp16le",
            args(&["-level", "3", "-g", "1", "-slicecrc", "1", "-slices", "16"]),
            true,
        ),
        _ => return None,
    })
}

/// Settings of the hardware encoders. VAAPI (which needs a device and an
/// upload step) is not driven yet.
fn hardware_settings(name: &str, t: Tier) -> Option<Settings> {
    let nvenc = |cq: &'static str| {
        args(&[
            "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", cq, "-b:v", "0",
        ])
    };
    Some(match name {
        "hevc_videotoolbox" => (
            "p010le",
            args(&["-profile:v", "main10", "-q:v", t.pick("80", "68", "55")]),
            false,
        ),
        "h264_videotoolbox" => ("nv12", args(&["-q:v", t.pick("80", "68", "55")]), false),
        "prores_videotoolbox" => ("p210le", args(&["-profile:v", "hq"]), false),
        "hevc_nvenc" => {
            let mut list = nvenc(t.pick("16", "20", "25"));
            list.extend(args(&["-profile:v", "main10"]));
            ("p010le", list, false)
        }
        "h264_nvenc" => ("yuv420p", nvenc(t.pick("16", "20", "25")), false),
        "av1_nvenc" => ("p010le", nvenc(t.pick("20", "26", "32")), false),
        "hevc_amf" | "h264_amf" | "av1_amf" => (
            if name == "h264_amf" { "nv12" } else { "p010le" },
            args(&[
                "-quality",
                "quality",
                "-rc",
                "cqp",
                "-qp_i",
                t.pick("16", "20", "25"),
                "-qp_p",
                t.pick("18", "22", "27"),
            ]),
            false,
        ),
        "hevc_qsv" | "h264_qsv" | "av1_qsv" => (
            if name == "h264_qsv" { "nv12" } else { "p010le" },
            args(&[
                "-preset",
                "slower",
                "-global_quality",
                t.pick("16", "20", "25"),
            ]),
            false,
        ),
        "hevc_mf" | "h264_mf" => (
            "nv12",
            args(&[
                "-rate_control",
                "quality",
                "-quality",
                t.pick("90", "75", "60"),
            ]),
            false,
        ),
        _ => return None,
    })
}

impl VideoEncoder {
    /// Settings for encoder `name` at `quality`, or `None` if Kinolift does
    /// not know how to drive it.
    pub fn new(codec: Codec, name: &str, quality: Quality) -> Option<Self> {
        let tier = Tier(quality);
        let (pix_fmt, list, rgb) =
            software_settings(name, tier).or_else(|| hardware_settings(name, tier))?;
        Some(Self {
            codec,
            name: name.to_string(),
            pix_fmt: pix_fmt.to_string(),
            args: list,
            rgb,
            quality,
            bitrate_mode: false,
        })
    }

    /// Bits per sample the encoder writes.
    pub fn bit_depth(&self) -> u8 {
        match self.pix_fmt.as_str() {
            "gbrp16le" => 16,
            "yuv420p10le" | "yuv422p10le" | "p010le" | "p210le" => 10,
            _ => 8,
        }
    }

    /// Whether chroma is subsampled horizontally and vertically, which
    /// requires an even width or height.
    pub fn chroma_subsampling(&self) -> (bool, bool) {
        if self.rgb {
            return (false, false);
        }
        let f = self.pix_fmt.as_str();
        if f.starts_with("yuv420") || f.starts_with("yuvj420") || matches!(f, "nv12" | "p010le") {
            (true, true)
        } else if f.starts_with("yuv422") || f.starts_with("yuvj422") || f == "p210le" {
            (true, false)
        } else {
            (false, false)
        }
    }

    /// Whether Kinolift dithers the frames it sends to this encoder.
    ///
    /// FFmpeg rounds 16-bit RGB to 10-bit YUV without dither, so Kinolift
    /// adds its own fixed pattern for 10-bit encoders that keep it. Measured
    /// on a clean 16-bit ramp and on 1440p camera footage: lossless coding,
    /// x265 at every tier and ProRes HQ (`prores_ks` above Compact,
    /// `prores_videotoolbox`) keep the pattern, which cuts the ramp's
    /// column error from 0.29 to 0.17–0.24 codes for 0.02–0.9 % more bytes
    /// on footage. SVT-AV1 removes it and still spends 6 % more bytes on
    /// footage, ProRes Standard (Compact) removes it, and the noise of the
    /// hardware HEVC encoder is larger than the pattern, so those encoders,
    /// libaom (same coding tools as SVT-AV1) and the other hardware encoders
    /// get plain rounding. Outputs of 8 bits or fewer are dithered by
    /// FFmpeg, and 16-bit RGB needs none.
    pub fn dithers(&self) -> bool {
        if self.rgb || self.bit_depth() != 10 {
            return false;
        }
        match self.name.as_str() {
            "libx265" | "prores_videotoolbox" | "ffv1" => true,
            "prores_ks" => self.quality != Quality::Compact,
            _ => false,
        }
    }

    /// Whether this encoder runs on a GPU or media engine.
    pub fn is_hardware(&self) -> bool {
        ["_videotoolbox", "_nvenc", "_amf", "_qsv", "_vaapi", "_mf"]
            .iter()
            .any(|suffix| self.name.ends_with(suffix))
    }

    /// Whether this encoder can write HDR10 static metadata (mastering
    /// display, content light level). Hardware encoders in FFmpeg only take
    /// it from frame side data, which raw frames over a pipe do not carry.
    pub fn carries_hdr_metadata(&self) -> bool {
        matches!(self.name.as_str(), "libx265" | "libsvtav1")
    }

    /// Copy with the HDR10 static metadata of `hdr` written into the
    /// encoder's own parameters. Unchanged for encoders that cannot carry it.
    #[must_use]
    pub fn with_hdr(&self, hdr: &HdrMetadata) -> Self {
        let mut extra = Vec::new();
        match self.name.as_str() {
            // x265 turns on its HDR10 SEI by itself once either is given.
            "libx265" => {
                if let Some(md) = &hdr.mastering_display {
                    extra.push(format!("master-display={}", md.x265()));
                }
                if let (Some(cll), fall) = (hdr.max_cll, hdr.max_fall) {
                    extra.push(format!("max-cll={cll},{}", fall.unwrap_or(0)));
                }
                self.with_params("-x265-params", &extra)
            }
            "libsvtav1" => {
                if let Some(md) = &hdr.mastering_display {
                    extra.push(format!("mastering-display={}", md.svt_av1()));
                }
                if let (Some(cll), fall) = (hdr.max_cll, hdr.max_fall) {
                    extra.push(format!("content-light={cll},{}", fall.unwrap_or(0)));
                }
                self.with_params("-svtav1-params", &extra)
            }
            _ => self.clone(),
        }
    }

    /// Append `extra` to the `key` parameter list (`a=1:b=2`), adding the
    /// option if absent.
    fn with_params(&self, key: &str, extra: &[String]) -> Self {
        let mut out = self.clone();
        if extra.is_empty() {
            return out;
        }
        let joined = extra.join(":");
        if let Some(pos) = out.args.iter().position(|a| a == key)
            && let Some(value) = out.args.get_mut(pos + 1)
        {
            *value = format!("{value}:{joined}");
            return out;
        }
        out.args.push(key.to_string());
        out.args.push(joined);
        out
    }

    /// The same encoder with bit-rate control instead of constant quality,
    /// for `VideoToolbox` builds that reject `-q:v` ("qscale not available
    /// for encoder"). `None` for encoders that have no such fallback.
    pub fn in_bitrate_mode(&self) -> Option<Self> {
        if !matches!(
            self.name.as_str(),
            "hevc_videotoolbox" | "h264_videotoolbox"
        ) {
            return None;
        }
        let mut out = self.clone();
        remove_arg(&mut out.args, "-q:v");
        out.bitrate_mode = true;
        Some(out)
    }

    /// The options for frames of `width`×`height` at `rate` frames per
    /// second: FFV1 gets a slice count it can code at that size, and an
    /// encoder in bit-rate mode gets its rate. Applied automatically when
    /// an encoder starts; idempotent.
    #[must_use]
    pub fn sized_for(&self, width: u32, height: u32, rate: Option<Rational>) -> Self {
        let mut out = self.clone();
        if out.name == "ffv1" {
            match ffv1_slices(width, height) {
                Some(n) => set_arg(&mut out.args, "-slices", n.to_string()),
                // Too small for 16 slices: let FFV1 choose.
                None => remove_arg(&mut out.args, "-slices"),
            }
        }
        if out.bitrate_mode {
            let bits = bitrate_for(width, height, rate, out.quality);
            set_arg(&mut out.args, "-b:v", bits.to_string());
            set_arg(&mut out.args, "-maxrate", (bits / 2 * 3).to_string());
            set_arg(&mut out.args, "-bufsize", (bits / 2 * 3).to_string());
        }
        out
    }

    /// Why this encoder cannot take frames of `size`: they exceed a limit
    /// it is known to have, where a test encode at that size would cost too
    /// much (SVT-AV1 at 16K needs over 24 GB). `None` within its limits or
    /// when none is known; [`probe_encoder_at`] finds hardware encoders'
    /// limits by a test encode at the real size.
    pub fn size_refusal(&self, size: FrameSize) -> Option<String> {
        let (max_w, max_h) = self.size_limit()?;
        (size.width > max_w || size.height > max_h).then(|| {
            format!(
                "{} encodes at most {max_w}×{max_h}; these frames are {}×{}",
                self.name, size.width, size.height
            )
        })
    }

    /// The largest frame this encoder is known to handle, where that is
    /// fixed and a real-size test encode would be too costly to run.
    fn size_limit(&self) -> Option<(u32, u32)> {
        match self.name.as_str() {
            // SVT-AV1's documented maxima (source_width, source_height in
            // EbSvtAv1Enc.h). A test encode at 16K needs over 24 GB.
            "libsvtav1" => Some((16_384, 8_704)),
            _ => None,
        }
    }
}

/// Bit rate for an encoder in bit-rate mode: bits per pixel per frame by
/// tier, times the pixel rate.
fn bitrate_for(width: u32, height: u32, rate: Option<Rational>, quality: Quality) -> u64 {
    let bpp = match quality {
        Quality::Archival => 0.12,
        Quality::High => 0.08,
        Quality::Compact => 0.05,
    };
    let fps = rate
        .map(Rational::as_f64)
        .filter(|f| f.is_finite() && *f > 0.0)
        .unwrap_or(30.0)
        .min(1000.0);
    let bits = f64::from(width) * f64::from(height) * fps * bpp;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a positive bit rate of a real picture size, far below u64::MAX; the cast only drops the fraction"
    )]
    let bits = bits.round() as u64;
    bits.max(500_000)
}

/// Size and rate of the frames an encoder will get.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameSize {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Nominal frame rate, if known.
    pub rate: Option<Rational>,
}

/// Environment for FFmpeg commands that use `encoder`: SVT-AV1 prints a
/// 20-line banner to stderr whatever FFmpeg's log level, which would fill
/// error reports; level 2 keeps its warnings and errors. A level the user
/// set is respected.
pub(crate) fn quiet_encoder(cmd: &mut Command, encoder: &VideoEncoder) {
    if encoder.name == "libsvtav1" && std::env::var_os("SVT_LOG").is_none() {
        cmd.env("SVT_LOG", "2");
    }
}

/// One test encode of two frames at `width`×`height`.
fn test_encode(tools: &FfmpegTools, encoder: &VideoEncoder, width: u32, height: u32) -> Result<()> {
    let sized = encoder.sized_for(width, height, Some(Rational::new(25, 1)));
    let mut cmd = tools.ffmpeg_command();
    cmd.args([
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=size={width}x{height}:rate=25"),
    ])
    .args(["-frames:v", "2"])
    .args(["-vf", &format!("format={}", sized.pix_fmt)])
    .args(["-c:v", &sized.name])
    .args(&sized.args)
    .args(["-f", "null", "-"]);
    quiet_encoder(&mut cmd, &sized);
    run_capture("ffmpeg", cmd, Duration::from_secs(120)).map(|_| ())
}

fn qscale_unavailable(e: &MediaError) -> bool {
    matches!(e, MediaError::ToolFailed { stderr, .. } if stderr.contains("qscale not available"))
}

/// Check that `encoder` really works on this machine by encoding a few
/// frames (being compiled in proves nothing: hardware encoders need the
/// hardware and a driver).
///
/// This tests the encoder exactly as given, at a small size. Prefer
/// [`probe_encoder_at`], which tests at the real frame size and adapts the
/// settings where a build needs it.
///
/// # Errors
///
/// Returns FFmpeg's complaint if the test encode fails.
pub fn probe_encoder(tools: &FfmpegTools, encoder: &VideoEncoder) -> Result<()> {
    test_encode(tools, encoder, 320, 240)
}

/// Check that `encoder` works on this machine for frames of `size`, and
/// return the settings to use.
///
/// Hardware encoders are tested at the real size, because their limits
/// vary by chip and driver (`VideoToolbox` H.264 stops at 4096 pixels per
/// side, HEVC below 16K). Software encoders are tested small and checked
/// against their known limits, because a full-size test can cost many
/// gigabytes (SVT-AV1 at 16K needs over 24 GB). A `VideoToolbox` encoder
/// whose build has no constant-quality mode comes back in bit-rate mode.
///
/// # Errors
///
/// Fails with FFmpeg's complaint, or [`MediaError::Unsupported`] for a
/// frame size beyond the encoder's limits.
pub fn probe_encoder_at(
    tools: &FfmpegTools,
    encoder: &VideoEncoder,
    size: Option<FrameSize>,
) -> Result<VideoEncoder> {
    if let Some(why) = size.and_then(|s| encoder.size_refusal(s)) {
        return Err(MediaError::Unsupported(why));
    }
    let (width, height) = match size {
        Some(s) if encoder.is_hardware() => (s.width.max(2), s.height.max(2)),
        _ => (320, 240),
    };
    match test_encode(tools, encoder, width, height) {
        Ok(()) => Ok(encoder.clone()),
        Err(e) if qscale_unavailable(&e) => {
            let Some(fallback) = encoder.in_bitrate_mode() else {
                return Err(e);
            };
            test_encode(tools, &fallback, width, height)?;
            Ok(fallback)
        }
        Err(e) => Err(e),
    }
}

/// A candidate encoder [`choose_encoder_reporting`] passed over: compiled
/// in and acceptable, but failing for these frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PassedOver {
    /// The encoder's FFmpeg name.
    pub encoder: String,
    /// Why it was passed over.
    pub reason: String,
    /// Whether the frames are beyond the encoder's known size limits (as
    /// opposed to a test encode failing, for any reason).
    pub too_large: bool,
}

/// The first encoder for `codec` that is compiled in, known, accepted by
/// `accept`, and passes a test encode.
///
/// # Errors
///
/// Fails when no candidate works, listing why each was rejected.
pub fn choose_encoder(
    tools: &FfmpegTools,
    codec: Codec,
    quality: Quality,
    accept: &dyn Fn(&VideoEncoder) -> bool,
) -> Result<VideoEncoder> {
    choose_encoder_at(tools, codec, quality, accept, None)
}

/// Like [`choose_encoder`], testing each candidate for frames of `size`
/// (see [`probe_encoder_at`]), so an encoder that cannot handle the real
/// size falls through to the next candidate instead of failing at the
/// first frame.
///
/// # Errors
///
/// Fails when no candidate works, listing why each was rejected.
pub fn choose_encoder_at(
    tools: &FfmpegTools,
    codec: Codec,
    quality: Quality,
    accept: &dyn Fn(&VideoEncoder) -> bool,
    size: Option<FrameSize>,
) -> Result<VideoEncoder> {
    choose_encoder_reporting(tools, codec, quality, accept, size).map(|(enc, _)| enc)
}

/// Like [`choose_encoder_at`], also returning the candidates tried before
/// the one chosen, and why each failed: what the choice cost, for people.
///
/// # Errors
///
/// Fails when no candidate works, listing why each was rejected.
pub fn choose_encoder_reporting(
    tools: &FfmpegTools,
    codec: Codec,
    quality: Quality,
    accept: &dyn Fn(&VideoEncoder) -> bool,
    size: Option<FrameSize>,
) -> Result<(VideoEncoder, Vec<PassedOver>)> {
    let mut passed_over = Vec::new();
    for &name in codec.candidates() {
        if !tools.has_encoder(name) {
            continue;
        }
        let Some(enc) = VideoEncoder::new(codec, name, quality) else {
            continue;
        };
        if !accept(&enc) {
            continue;
        }
        match probe_encoder_at(tools, &enc, size) {
            Ok(enc) => return Ok((enc, passed_over)),
            Err(e) => passed_over.push(PassedOver {
                encoder: name.to_string(),
                too_large: size.is_some_and(|s| enc.size_refusal(s).is_some()),
                reason: e.to_string(),
            }),
        }
    }
    Err(MediaError::Unsupported(if passed_over.is_empty() {
        format!("this FFmpeg has no encoder for {codec:?}")
    } else {
        let reasons: Vec<String> = passed_over
            .iter()
            .map(|p| format!("{}: {}", p.encoder, p.reason))
            .collect();
        format!("no working encoder for {codec:?}: {}", reasons.join("; "))
    }))
}

// ---- stream plan ---------------------------------------------------------

/// What happens to one audio stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum AudioPlan {
    /// Copied bit for bit.
    Copy {
        /// Source stream index.
        index: u32,
    },
    /// Re-encoded: the container cannot hold the original codec, or FFmpeg
    /// cannot copy the stream, as it does not learn its channels and sample
    /// rate when it opens the source. FFmpeg keeps the source's sample rate
    /// and channel layout; lossless targets (FLAC, ALAC, PCM) keep every
    /// sample exactly.
    Encode {
        /// Source stream index.
        index: u32,
        /// Encoder name.
        codec: String,
        /// Bit rate for lossy encoders. `None` leaves the encoder's own:
        /// for AAC, FFmpeg's rate for the channel layout it finds.
        bitrate: Option<String>,
    },
}

/// What happens to one subtitle stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum SubtitlePlan {
    /// Copied as is.
    Copy {
        /// Source stream index.
        index: u32,
    },
    /// Converted to a text format the container supports.
    Convert {
        /// Source stream index.
        index: u32,
        /// Target codec.
        codec: String,
    },
}

/// A stream left out, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dropped {
    /// Source stream index.
    pub index: u32,
    /// Why it cannot be carried.
    pub reason: String,
    /// Left out because the source holds no packets of it: nothing is
    /// lost.
    #[serde(default)]
    pub empty: bool,
}

/// Every non-video stream's fate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamPlan {
    /// Audio streams, in source order.
    pub audio: Vec<AudioPlan>,
    /// Subtitle streams, in source order.
    pub subtitles: Vec<SubtitlePlan>,
    /// Copy attachments (fonts for styled subtitles).
    pub attachments: bool,
    /// Copy chapters.
    pub chapters: bool,
    /// Streams that cannot be carried.
    pub dropped: Vec<Dropped>,
}

impl StreamPlan {
    /// Source index of each audio stream, in output order.
    pub fn audio_sources(&self) -> Vec<u32> {
        self.audio
            .iter()
            .map(|a| match a {
                AudioPlan::Copy { index } | AudioPlan::Encode { index, .. } => *index,
            })
            .collect()
    }
}

/// PCM flavours FFmpeg's Matroska muxer stores (`A_PCM/INT/LIT`,
/// `A_PCM/INT/BIG`, `A_PCM/FLOAT/IEEE`, or a WAVE format tag). Blu-ray and
/// DVD LPCM, signed 8-bit, big-endian float and the planar variants have
/// no Matroska ID.
const MKV_PCM: &[&str] = &[
    "pcm_s16le",
    "pcm_s16be",
    "pcm_s24le",
    "pcm_s24be",
    "pcm_s32le",
    "pcm_s32be",
    "pcm_f32le",
    "pcm_f64le",
    "pcm_u8",
    "pcm_alaw",
    "pcm_mulaw",
];

/// Other audio codecs Matroska holds and common players decode.
const MKV_AUDIO: &[&str] = &[
    "aac",
    "aac_latm",
    "ac3",
    "eac3",
    "dts",
    "truehd",
    "mlp",
    "mp2",
    "mp3",
    "flac",
    "alac",
    "opus",
    "vorbis",
    "wavpack",
    "tta",
    "adpcm_ima_wav",
    "adpcm_ms",
    "wmav1",
    "wmav2",
    "wmapro",
];

/// PCM flavours `QuickTime` stores natively (each has a sample entry).
const MOV_PCM: &[&str] = &[
    "pcm_s16le",
    "pcm_s16be",
    "pcm_s24le",
    "pcm_s24be",
    "pcm_s32le",
    "pcm_s32be",
    "pcm_f32le",
    "pcm_f32be",
    "pcm_f64le",
    "pcm_f64be",
    "pcm_u8",
    "pcm_s8",
    "pcm_alaw",
    "pcm_mulaw",
];

fn audio_fits(container: Container, codec: &str) -> bool {
    match container {
        Container::Matroska => MKV_PCM.contains(&codec) || MKV_AUDIO.contains(&codec),
        Container::Mp4 => matches!(
            codec,
            "aac" | "mp3" | "ac3" | "eac3" | "opus" | "flac" | "alac"
        ),
        Container::Mov => {
            matches!(codec, "aac" | "mp3" | "ac3" | "eac3" | "alac") || MOV_PCM.contains(&codec)
        }
    }
}

/// Whether the audio codec `codec` (an FFmpeg codec or encoder name) keeps
/// every sample exactly: PCM, FLAC, ALAC and the other lossless formats.
pub fn is_lossless_audio(codec: &str) -> bool {
    codec.starts_with("pcm_")
        || matches!(
            codec,
            "flac" | "alac" | "truehd" | "mlp" | "wavpack" | "tta" | "ape" | "shorten" | "ralf"
        )
}

/// PCM that carries floating-point samples. FLAC and ALAC are integer-only:
/// FFmpeg would convert such audio and cut off what lies above full scale
/// (the headroom 32-bit float recorders are bought for), so it stays PCM
/// where the container allows.
fn float_pcm(codec: &str) -> Option<&'static str> {
    match codec {
        "pcm_f64le" | "pcm_f64be" => Some("pcm_f64le"),
        c if c.starts_with("pcm_f") => Some("pcm_f32le"),
        _ => None,
    }
}

/// Native PCM wide enough for an integer PCM flavour a container cannot
/// store (Blu-ray and DVD LPCM carry up to 24 bits). FLAC and ALAC, by
/// contrast, keep at most 24 bits: 32-bit integer PCM loses its lowest 8
/// (144 dB below full scale) in either.
fn integer_pcm_for(codec: &str) -> &'static str {
    if codec.contains("32") {
        "pcm_s32le"
    } else if codec.contains("16") || codec.contains("s8") || codec.contains("u8") {
        "pcm_s16le"
    } else {
        "pcm_s24le"
    }
}

fn encode(index: u32, codec: &str) -> AudioPlan {
    AudioPlan::Encode {
        index,
        codec: codec.to_string(),
        bitrate: None,
    }
}

/// Most channels FFmpeg's FLAC and AAC encoders take (AAC refuses more;
/// FLAC has no way to store them).
const FLAC_AAC_MAX_CHANNELS: u32 = 8;

/// Most channels ALAC keeps: FFmpeg turns every 8-channel layout into
/// 6.1, and more than 8 into 5.1, without a word.
const ALAC_MAX_CHANNELS: u32 = 7;

/// Highest sample rate AAC keeps: FFmpeg resamples anything above it.
const AAC_MAX_RATE: u32 = 96_000;

/// AAC at a rate that keeps it transparent: 128 kb/s per channel, at least
/// 192 and at most 640 kb/s. With the channels unknown, FFmpeg's own rate
/// for the layout it finds (128 kb/s for stereo, 341 kb/s for 5.1).
fn aac(index: u32, channels: Option<u32>) -> AudioPlan {
    AudioPlan::Encode {
        index,
        codec: "aac".into(),
        bitrate: channels.map(|c| format!("{}k", (c.max(1) * 128).clamp(192, 640))),
    }
}

/// Every way to carry audio stream `a` into `container`, best first: a copy
/// when the container stores the codec and FFmpeg knows the stream's
/// channels and sample rate, then conversions that keep them. Lossless
/// audio stays lossless, except floating-point PCM in MP4 (see
/// [`float_pcm`]), which becomes AAC. Empty when no format the container
/// offers keeps the channels (more than 8 in MP4).
fn audio_candidates(container: Container, a: &crate::probe::AudioInfo) -> Vec<AudioPlan> {
    let (index, codec) = (a.index, a.codec.as_str());
    // Unknown (`None`) when the stream first appears after the stretch
    // FFmpeg reads when it opens a source (late audio in MPEG-TS and
    // program streams). They rule out no conversion then; the stream check
    // finds them out.
    let (channels, rate) = (a.channels, a.sample_rate);
    let at_most = |limit: u32| channels.is_none_or(|c| c <= limit);
    // Each conversion, if it can keep the channels and the sample rate.
    let flac = at_most(FLAC_AAC_MAX_CHANNELS).then(|| encode(index, "flac"));
    let apple_lossless = at_most(ALAC_MAX_CHANNELS).then(|| encode(index, "alac"));
    let lossy = (at_most(FLAC_AAC_MAX_CHANNELS) && rate.is_none_or(|r| r <= AAC_MAX_RATE))
        .then(|| aac(index, channels));
    let mut out = Vec::new();
    // A copy needs them, though: the encoder opens the source as the probe
    // did, so FFmpeg would not know them either, and no muxer writes the
    // header of a copied stream without them. A conversion works, as the
    // decoder finds them in the stream itself.
    if channels.is_some() && rate.is_some() && audio_fits(container, codec) {
        out.push(AudioPlan::Copy { index });
    }
    match container {
        // Matroska takes anything once it is FLAC or little-endian PCM, so
        // even odd lossy codecs keep their decoded samples exactly. PCM is
        // the fallback for what FLAC cannot hold (more than 8 channels).
        Container::Matroska => {
            if let Some(float) = float_pcm(codec) {
                out.push(encode(index, float));
            } else {
                out.extend(flac);
                out.push(encode(index, integer_pcm_for(codec)));
            }
        }
        // QuickTime editing workflows expect uncompressed PCM.
        Container::Mov if codec.starts_with("pcm_") => {
            out.push(encode(
                index,
                float_pcm(codec).unwrap_or_else(|| integer_pcm_for(codec)),
            ));
        }
        // Lossless stays lossless: ALAC, else PCM.
        Container::Mov if is_lossless_audio(codec) => {
            out.extend(apple_lossless);
            out.push(encode(index, integer_pcm_for(codec)));
        }
        // Other lossy audio MOV cannot copy: AAC plays everywhere; ALAC and
        // then PCM keep what AAC cannot hold (more than 8 channels, sample
        // rates above 96 kHz), decoded exactly.
        Container::Mov => {
            out.extend(lossy);
            out.extend(apple_lossless);
            out.push(encode(index, "pcm_f32le"));
        }
        // MP4 has no PCM players read. Lossless integer audio becomes FLAC,
        // which keeps up to 8 channels and every sample rate and plays in
        // browsers, phones and Apple's players alike; ALAC is the fallback.
        // AAC comes last: lossy, and only when neither works.
        Container::Mp4 if is_lossless_audio(codec) && float_pcm(codec).is_none() => {
            out.extend(flac);
            out.extend(apple_lossless);
            out.extend(lossy);
        }
        // Lossy audio MP4 cannot copy, and floating-point PCM: AAC plays
        // everywhere and keeps headroom above full scale. FLAC and ALAC
        // keep what AAC cannot hold (sample rates above 96 kHz).
        Container::Mp4 => {
            out.extend(lossy);
            out.extend(flac);
            out.extend(apple_lossless);
        }
    }
    out.dedup();
    out
}

/// Why audio stream `a` cannot go into `container` at all, when
/// [`audio_candidates`] has nothing for it.
fn no_audio_candidate(container: Container, a: &crate::probe::AudioInfo) -> String {
    let name = container.extension().to_uppercase();
    match a.channels {
        Some(c) if c > FLAC_AAC_MAX_CHANNELS => format!(
            "audio ({}) has {c} channels, and no format {name} players read holds more than {FLAC_AAC_MAX_CHANNELS}; choose MKV or MOV to keep it",
            a.codec
        ),
        _ => format!("audio ({}) cannot be stored in {name}", a.codec),
    }
}

/// Subtitle codecs with a Matroska codec ID.
const MKV_SUBTITLES: &[&str] = &[
    "subrip",
    "ass",
    "ssa",
    "webvtt",
    "text",
    "dvd_subtitle",
    "dvb_subtitle",
    "hdmv_pgs_subtitle",
    "hdmv_text_subtitle",
    "arib_caption",
];

/// Image-based subtitle codecs.
const BITMAP_SUBTITLES: &[&str] = &["dvd_subtitle", "dvb_subtitle", "hdmv_pgs_subtitle", "xsub"];

/// Text subtitle codecs FFmpeg can decode and re-encode as text.
const TEXT_SUBTITLES: &[&str] = &[
    "subrip",
    "ass",
    "ssa",
    "webvtt",
    "text",
    "mov_text",
    "eia_608",
    "microdvd",
    "subviewer",
    "subviewer1",
    "jacosub",
    "realtext",
    "sami",
    "stl",
    "pjs",
    "vplayer",
    "mpl2",
    "hdmv_text_subtitle",
];

fn plan_subtitle(container: Container, s: &crate::probe::SubtitleInfo, plan: &mut StreamPlan) {
    let name = container.extension().to_uppercase();
    let codec = s.codec.as_str();
    let drop = |plan: &mut StreamPlan, reason: String| {
        plan.dropped.push(Dropped {
            index: s.index,
            reason,
            empty: false,
        });
    };
    if codec == "dvb_teletext" {
        // Teletext pages are neither text nor bitmaps FFmpeg can convert
        // without libzvbi, and no output container stores them.
        return drop(
            plan,
            format!(
                "teletext subtitles (dvb_teletext) cannot be stored in {name} and cannot be converted"
            ),
        );
    }
    match container {
        Container::Matroska => {
            if MKV_SUBTITLES.contains(&codec) {
                plan.subtitles.push(SubtitlePlan::Copy { index: s.index });
            } else if TEXT_SUBTITLES.contains(&codec) {
                plan.subtitles.push(SubtitlePlan::Convert {
                    index: s.index,
                    codec: "srt".into(),
                });
            } else if codec == "ttml" {
                drop(
                    plan,
                    "TTML subtitles cannot be stored in MKV and FFmpeg cannot convert them; choose MP4 or MOV to keep them".into(),
                );
            } else if s.bitmap || BITMAP_SUBTITLES.contains(&codec) {
                drop(
                    plan,
                    format!("image-based subtitles ({codec}) cannot be stored in MKV"),
                );
            } else {
                drop(plan, format!("subtitles ({codec}) cannot be stored in MKV"));
            }
        }
        Container::Mp4 | Container::Mov => {
            if codec == "mov_text" || codec == "ttml" {
                plan.subtitles.push(SubtitlePlan::Copy { index: s.index });
            } else if s.bitmap || BITMAP_SUBTITLES.contains(&codec) {
                let hint = if MKV_SUBTITLES.contains(&codec) {
                    "; choose MKV to keep them"
                } else {
                    ""
                };
                drop(
                    plan,
                    format!("image-based subtitles ({codec}) cannot be stored in {name}{hint}"),
                );
            } else if TEXT_SUBTITLES.contains(&codec) {
                plan.subtitles.push(SubtitlePlan::Convert {
                    index: s.index,
                    codec: "mov_text".into(),
                });
            } else {
                drop(
                    plan,
                    format!("subtitles ({codec}) cannot be stored in {name}"),
                );
            }
        }
    }
}

/// Decide what to do with each non-video stream for `container`.
///
/// Every copied stream is one the container stores with a codec ID that
/// players decode; anything else is converted or dropped with a reason.
/// Conversions keep the channels and the sample rate. Lossless audio stays
/// lossless (MKV: FLAC or PCM; MOV: PCM or ALAC; MP4: FLAC or ALAC), with
/// one exception: MP4 has no format for floating-point samples, so such
/// PCM becomes AAC there, and the encoder says so in an
/// `audio_made_lossy` note. Audio whose channels or sample rate the probe
/// did not find (it first appears after the stretch FFmpeg reads when it
/// opens the source, as late audio in MPEG-TS can) is converted, not
/// copied: FFmpeg cannot write a copy of it. Nothing is planned that would
/// make FFmpeg fail at the first frame or write a track no player reads.
pub fn plan_streams(card: &ProbeCard, container: Container) -> StreamPlan {
    let mut plan = StreamPlan {
        audio: Vec::new(),
        subtitles: Vec::new(),
        attachments: false,
        chapters: !card.chapters.is_empty(),
        dropped: Vec::new(),
    };
    for a in &card.audio {
        match audio_candidates(container, a).into_iter().next() {
            Some(best) => plan.audio.push(best),
            None => plan.dropped.push(Dropped {
                index: a.index,
                reason: no_audio_candidate(container, a),
                empty: false,
            }),
        }
    }
    for s in &card.subtitles {
        plan_subtitle(container, s, &mut plan);
    }
    for o in &card.others {
        if o.kind == "attachment" && container == Container::Matroska {
            plan.attachments = true;
        } else if o.attached_pic {
            plan.dropped.push(Dropped {
                index: o.index,
                reason: "cover art is not carried over".into(),
                empty: false,
            });
        } else if o.codec == "tmcd" {
            plan.dropped.push(Dropped {
                index: o.index,
                reason: "the timecode track is not copied; the start timecode is written to the new video stream when the frame rate is unchanged".into(),
                empty: false,
            });
        } else {
            plan.dropped.push(Dropped {
                index: o.index,
                reason: format!("{} stream ({}) is not carried over", o.kind, o.codec),
                empty: false,
            });
        }
    }
    plan
}

/// [`plan_streams`], with every planned audio and subtitle stream tried in
/// the output container's real muxer first.
///
/// A few packets of each stream are written into a file of the output's
/// container in `work_dir` and read back. The stream must come back under a
/// codec FFmpeg recognises, and audio must keep its channels and sample
/// rate and decode without an error. A stream that fails moves on to its
/// next conversion (MKV: FLAC, then PCM; MOV: ALAC or AAC, then PCM; MP4:
/// FLAC, ALAC, then AAC for lossless audio, AAC first for the rest; text
/// subtitles: the container's text format) and is dropped, with the
/// reasons, when none works. This catches what no table can: muxers that
/// refuse a codec only at the first packet, codec tags that turn into a
/// track no player reads, and encoders that cannot take a channel layout or
/// sample rate. It costs one short read of the source and a few short
/// FFmpeg runs per stream, before hours of rendering start.
///
/// An audio or subtitle stream the source holds no packet of at all (a
/// recorder's unplugged second input, a header that lists streams the data
/// never reaches) is left out, marked [`Dropped::empty`]: Matroska would
/// keep an empty track, MP4 and MOV leave it out by themselves, and this
/// way every container agrees. That is known only when the source's first
/// minutes hold all of it; in a longer source such a stream is kept.
///
/// Trials count packets, not seconds, so streams that start late (delayed
/// audio, subtitles whose first cue comes minutes in) are tried with their
/// first packets. A stream that cannot be tried (it has no packet in the
/// first minutes of the source, or the source reads too slowly) keeps the
/// table's choice, as in [`plan_streams`]: only what a trial shows to fail
/// changes the plan.
///
/// When `cancel` fires, the FFmpeg running is stopped at once and no
/// further trial is made.
///
/// # Errors
///
/// [`MediaError::Cancelled`] when `cancel` fired; otherwise fails only if
/// `work_dir` cannot hold the trial file. FFmpeg failing or hanging in a
/// trial is not an error: it leaves the stream untested.
pub fn plan_streams_checked(
    tools: &FfmpegTools,
    card: &ProbeCard,
    container: Container,
    work_dir: &Path,
    cancel: Option<&CancelToken>,
) -> Result<StreamPlan> {
    let cancelled = || cancel.is_some_and(CancelToken::is_cancelled);
    if cancelled() {
        return Err(MediaError::Cancelled);
    }
    let mut plan = plan_streams(card, container);
    let name = container.extension().to_uppercase();
    let planned_subtitles: Vec<u32> = plan
        .subtitles
        .iter()
        .map(|(SubtitlePlan::Copy { index } | SubtitlePlan::Convert { index, .. })| *index)
        .collect();
    let check = StreamCheck::new(tools, card, container, work_dir, &planned_subtitles, cancel)?;
    plan.audio.clear();
    // A stream the source holds no packet of: an empty track in MKV, left
    // out by the MP4 and MOV muxers. Left out everywhere, and said so.
    let empty = |index: u32, what: &str| Dropped {
        index,
        reason: format!("{what} holds no data in the source and is left out"),
        empty: true,
    };
    for a in &card.audio {
        if check.is_empty(a.index) {
            plan.dropped
                .push(empty(a.index, &format!("audio ({})", a.codec)));
            continue;
        }
        match checked_audio(&check, container, a) {
            // Nothing can carry it; plan_streams dropped it and said why.
            None => {}
            Some(Ok(chosen)) => plan.audio.push(chosen),
            Some(Err(failures)) => plan.dropped.push(Dropped {
                index: a.index,
                reason: format!(
                    "audio ({}) cannot be stored in {name} ({failures})",
                    a.codec
                ),
                empty: false,
            }),
        }
    }
    for planned in std::mem::take(&mut plan.subtitles) {
        let (SubtitlePlan::Copy { index } | SubtitlePlan::Convert { index, .. }) = planned;
        let codec = card
            .subtitles
            .iter()
            .find(|s| s.index == index)
            .map_or("", |s| s.codec.as_str());
        if check.is_empty(index) {
            plan.dropped
                .push(empty(index, &format!("subtitles ({codec})")));
            continue;
        }
        match checked_subtitles(&check, container, &planned, codec) {
            Ok(chosen) => plan.subtitles.push(chosen),
            Err(failures) => plan.dropped.push(Dropped {
                index,
                reason: format!("subtitles ({codec}) cannot be stored in {name} ({failures})"),
                empty: false,
            }),
        }
    }
    if cancelled() {
        return Err(MediaError::Cancelled);
    }
    plan.dropped.sort_by_key(|d| d.index);
    Ok(plan)
}

/// The first way to carry audio stream `a` into `container` that works in
/// a trial, or that could not be tried; otherwise why each way failed.
/// `None` when there is no way at all.
fn checked_audio(
    check: &StreamCheck<'_>,
    container: Container,
    a: &crate::probe::AudioInfo,
) -> Option<std::result::Result<AudioPlan, String>> {
    let candidates = audio_candidates(container, a);
    if candidates.is_empty() {
        return None;
    }
    let mut failures = Vec::new();
    for candidate in candidates {
        let chosen = match check.audio(a, &candidate) {
            Verdict::Works => candidate,
            Verdict::Untested(why) => {
                tracing::info!(
                    target: "kinolift_media::encode",
                    "audio stream {} not tried as {}: {why}; keeping that plan",
                    a.index,
                    audio_plan_label(&candidate)
                );
                candidate
            }
            Verdict::Fails(why) => {
                failures.push(format!("as {}: {why}", audio_plan_label(&candidate)));
                continue;
            }
        };
        // AAC for audio whose channels the probe did not find gets the
        // rate for the channels the trial found.
        if let AudioPlan::Encode {
            codec,
            bitrate: None,
            ..
        } = &chosen
            && codec == "aac"
            && let Some(channels) = check.channels(a.index)
        {
            return Some(Ok(aac(a.index, Some(channels))));
        }
        return Some(Ok(chosen));
    }
    Some(Err(failures.join("; ")))
}

/// The first way to carry subtitles `planned` (of `codec`) into
/// `container` that works in a trial, or that could not be tried: the plan
/// itself, then, for a text copy, the container's own text format.
/// Otherwise why each way failed.
fn checked_subtitles(
    check: &StreamCheck<'_>,
    container: Container,
    planned: &SubtitlePlan,
    codec: &str,
) -> std::result::Result<SubtitlePlan, String> {
    let (SubtitlePlan::Copy { index } | SubtitlePlan::Convert { index, .. }) = *planned;
    let mut candidates = vec![planned.clone()];
    if matches!(planned, SubtitlePlan::Copy { .. }) && TEXT_SUBTITLES.contains(&codec) {
        candidates.push(SubtitlePlan::Convert {
            index,
            codec: text_subtitles_for(container).into(),
        });
    }
    let mut failures = Vec::new();
    for candidate in candidates {
        match check.subtitles(&candidate) {
            Verdict::Works => return Ok(candidate),
            Verdict::Untested(why) => {
                tracing::info!(
                    target: "kinolift_media::encode",
                    "subtitle stream {index} not tried: {why}; keeping that plan"
                );
                return Ok(candidate);
            }
            Verdict::Fails(why) => failures.push(why),
        }
    }
    Err(failures.join("; "))
}

/// The text subtitle format each container stores.
fn text_subtitles_for(container: Container) -> &'static str {
    match container {
        Container::Matroska => "srt",
        Container::Mp4 | Container::Mov => "mov_text",
    }
}

fn audio_plan_label(plan: &AudioPlan) -> String {
    match plan {
        AudioPlan::Copy { .. } => "a copy".into(),
        AudioPlan::Encode { codec, .. } => codec.clone(),
    }
}

// ---- timecode ------------------------------------------------------------

/// The source's start timecode (`HH:MM:SS:FF`, `;` before the frames for
/// drop-frame): the video stream's tag, else a timecode track's, else the
/// file's.
///
/// # Errors
///
/// Fails if ffprobe cannot read the file.
pub fn source_timecode(tools: &FfmpegTools, card: &ProbeCard) -> Result<Option<String>> {
    let mut cmd = tools.ffprobe_command();
    cmd.args([
        "-v",
        "error",
        "-show_entries",
        "stream=index,codec_type,codec_tag_string:stream_tags:format_tags",
        "-of",
        "json",
    ])
    .arg(crate::tools::input_arg(&card.path));
    let out = run_capture("ffprobe", cmd, Duration::from_secs(60))?;
    let json: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|e| MediaError::Parse {
            tool: "ffprobe",
            detail: e.to_string(),
        })?;
    let tag = |v: &serde_json::Value| -> Option<String> {
        v.get("tags")?
            .as_object()?
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("timecode"))
            .and_then(|(_, v)| v.as_str())
            .map(str::trim)
            .filter(|tc| parse_timecode(tc).is_some())
            .map(str::to_string)
    };
    let streams = json
        .get("streams")
        .and_then(|s| s.as_array())
        .cloned()
        .unwrap_or_default();
    let video = streams.iter().find(|s| {
        s.get("index").and_then(serde_json::Value::as_u64) == Some(u64::from(card.video.index))
    });
    let tmcd = streams
        .iter()
        .find(|s| s.get("codec_tag_string").and_then(|t| t.as_str()) == Some("tmcd"));
    Ok(video
        .and_then(tag)
        .or_else(|| tmcd.and_then(tag))
        .or_else(|| json.get("format").and_then(tag)))
}

/// Split `HH:MM:SS:FF` (or `;`/`.` before the frames) into its fields and
/// the frame separator.
fn parse_timecode(tc: &str) -> Option<([u32; 4], char)> {
    let sep = tc
        .chars()
        .rev()
        .find(|c| matches!(c, ':' | ';' | '.' | ','))?;
    let mut fields = [0u32; 4];
    let mut n = 0;
    for part in tc.split([':', ';', '.', ',']) {
        if n == 4 || part.is_empty() || part.len() > 3 {
            return None;
        }
        fields[n] = part.parse().ok()?;
        n += 1;
    }
    (n == 4 && fields[1] < 60 && fields[2] < 60).then_some((fields, sep))
}

/// The start timecode for an output whose frames come at `output_rate`,
/// from a source timecode counted at `source_rate`. The same rate keeps it
/// as is; exactly double (field-rate deinterlacing) doubles the frame
/// count, which keeps drop-frame numbering valid. Anything else has no
/// faithful timecode.
fn output_timecode(
    tc: &str,
    source_rate: Option<Rational>,
    output_rate: Option<Rational>,
) -> Option<String> {
    use crate::timeline::snap_rate;
    let (fields, sep) = parse_timecode(tc)?;
    let (src, out) = (snap_rate(source_rate?), snap_rate(output_rate?));
    let same = |a: Rational, b: Rational| {
        i128::from(a.num) * i128::from(b.den) == i128::from(b.num) * i128::from(a.den)
    };
    if same(src, out) {
        return Some(tc.to_string());
    }
    if same(Rational::new(src.num * 2, src.den), out) {
        let frames = fields[3] * 2;
        if f64::from(frames) >= out.as_f64().ceil() {
            return None;
        }
        return Some(format!(
            "{:02}:{:02}:{:02}{sep}{frames:02}",
            fields[0], fields[1], fields[2]
        ));
    }
    None
}

// ---- frame shaping: dither and even sizes --------------------------------

/// 8×8 Bayer threshold matrix.
const BAYER8: [[u8; 8]; 8] = [
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
];

/// What happens to each frame between the caller and the encoder's pipe.
///
/// - **Dither.** `swscale` rounds 16-bit RGB to 10-bit YUV without dither
///   (it dithers only outputs of 8 bits or fewer), which bands smooth
///   gradients. For the 10-bit encoders that keep it
///   ([`VideoEncoder::dithers`]) a fixed 8×8 ordered pattern of ±½ code
///   value of the output's luma is added to R, G and B alike. Equal offsets
///   move Y' by exactly the pattern and leave Cb and Cr untouched, so the
///   quantiser dithers luma without adding chroma noise. The pattern
///   depends only on the pixel position, so the same frame always encodes
///   to the same bytes (a resumed job matches an uninterrupted one) and
///   still pictures stay still.
/// - **Even sizes.** Encoders with subsampled chroma need even dimensions.
///   An odd last column or row is repeated, instead of padding with black.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Shaping {
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    /// Signed offsets in 16-bit RGB units, indexed `[y % 8][x % 8]`.
    dither: Option<[[i32; 8]; 8]>,
}

impl Shaping {
    fn for_job(job: &EncodeJob) -> Self {
        let (sub_x, sub_y) = job.encoder.chroma_subsampling();
        let (w, h) = (job.width as usize, job.height as usize);
        let out_w = if sub_x && w % 2 == 1 { w + 1 } else { w };
        let out_h = if sub_y && h % 2 == 1 { h + 1 } else { h };
        let dither = job.encoder.dithers().then(|| {
            // One 10-bit luma code in 16-bit RGB units. swscale, which
            // converts in both directions, puts white at 255·256 = 65280 in
            // 16-bit RGB (the decoder turns 10-bit white into 65283, and
            // 65280 encodes back to exactly 940), so a code is 1/876 of that
            // in limited range and 1/1023 in full range.
            let code = match job.color.range {
                Range::Limited => 65_280.0 / 876.0,
                Range::Full => 65_280.0 / 1_023.0,
            };
            let mut table = [[0i32; 8]; 8];
            for (row, thresholds) in table.iter_mut().zip(BAYER8) {
                for (cell, t) in row.iter_mut().zip(thresholds) {
                    let offset = ((f64::from(t) + 0.5) / 64.0 - 0.5) * code;
                    #[allow(clippy::cast_possible_truncation, reason = "the offset is a fraction of one 16-bit code value, so it fits in i32")]
                    {
                        *cell = offset.round() as i32;
                    }
                }
            }
            table
        });
        Self {
            in_w: w,
            in_h: h,
            out_w,
            out_h,
            dither,
        }
    }

    fn is_identity(&self) -> bool {
        self.dither.is_none() && self.in_w == self.out_w && self.in_h == self.out_h
    }

    fn out_bytes(&self) -> usize {
        self.out_w * self.out_h * crate::decode::RGB48_BYTES_PER_PIXEL
    }

    /// Shape rows `first..` of the output into `out` (whole rows).
    fn shape_rows(&self, src: &[u8], first: usize, out: &mut [u8]) {
        const PX: usize = crate::decode::RGB48_BYTES_PER_PIXEL;
        let in_stride = self.in_w * PX;
        let out_stride = self.out_w * PX;
        for (i, row) in out.chunks_exact_mut(out_stride).enumerate() {
            let y = first + i;
            let sy = y.min(self.in_h - 1);
            let src_row = &src[sy * in_stride..(sy + 1) * in_stride];
            match &self.dither {
                None => {
                    row[..in_stride].copy_from_slice(src_row);
                    if self.out_w > self.in_w {
                        let last = &src_row[in_stride - PX..];
                        row[in_stride..].copy_from_slice(last);
                    }
                }
                Some(table) => {
                    let offsets = &table[y % 8];
                    for (x, px) in row.as_chunks_mut::<PX>().0.iter_mut().enumerate() {
                        let sx = x.min(self.in_w - 1);
                        let s = &src_row[sx * PX..sx * PX + PX];
                        let off = offsets[x % 8];
                        for c in 0..3 {
                            let v = i32::from(u16::from_le_bytes([s[2 * c], s[2 * c + 1]]));
                            #[allow(
                                clippy::cast_possible_truncation,
                                clippy::cast_sign_loss,
                                reason = "clamped to the u16 range on the same line"
                            )]
                            let d = (v + off).clamp(0, 65_535) as u16;
                            px[2 * c..2 * c + 2].copy_from_slice(&d.to_le_bytes());
                        }
                    }
                }
            }
        }
    }

    /// Shape a whole frame into `out`, on several threads for big frames.
    fn shape(&self, src: &[u8], out: &mut Vec<u8>) {
        out.resize(self.out_bytes(), 0);
        let stride = self.out_w * crate::decode::RGB48_BYTES_PER_PIXEL;
        let threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(8);
        if threads < 2 || self.out_w * self.out_h < 1 << 20 {
            self.shape_rows(src, 0, out);
            return;
        }
        let rows_per = self.out_h.div_ceil(threads);
        std::thread::scope(|scope| {
            for (i, chunk) in out.chunks_mut(rows_per * stride).enumerate() {
                scope.spawn(move || self.shape_rows(src, i * rows_per, chunk));
            }
        });
    }
}

/// Size of the frames the encoder actually codes for `job`: an odd width
/// or height becomes even (by repeating the last column or row) for
/// encoders with subsampled chroma.
pub fn coded_size(job: &EncodeJob) -> (u32, u32) {
    let s = Shaping::for_job(job);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the coded size is the frame size rounded up to even, and frame sizes are u32"
    )]
    (s.out_w as u32, s.out_h as u32)
}

// ---- the encoder process -------------------------------------------------

/// Everything the encoder needs to know.
#[derive(Debug, Clone)]
pub struct EncodeJob {
    /// Final output path.
    pub output: PathBuf,
    /// Container (must agree with what the user asked for).
    pub container: Container,
    /// Video encoder.
    pub encoder: VideoEncoder,
    /// Colour tags and conversion for the output.
    pub color: OutputColor,
    /// Width of the frames that will be written.
    pub width: u32,
    /// Height of the frames that will be written.
    pub height: u32,
    /// Time base of the timestamps that will be written.
    pub time_base: Rational,
    /// Nominal frame rate (rate-control hint only). Best given as a base
    /// rate (for example the median frame duration, snapped to a standard
    /// rate); the frame transport bounds it to what FFmpeg reads exactly.
    pub frame_rate: Option<Rational>,
    /// Sample aspect ratio of the frames.
    pub sar: Rational,
    /// The source's other streams.
    pub streams: StreamPlan,
    /// Replace an existing file at `output`.
    pub overwrite: bool,
    /// HDR10 static metadata to write, for encoders that can.
    pub hdr: Option<HdrMetadata>,
}

/// Optional behaviour of an [`Encoder`].
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct EncodeOptions {
    /// When cancelled, FFmpeg is killed at once, so a write blocked on a
    /// stalled encoder (a hung GPU session, an unresponsive network drive)
    /// returns [`MediaError::Cancelled`] instead of waiting.
    pub cancel: Option<CancelToken>,
}

impl EncodeOptions {
    /// Options with `cancel` set.
    #[must_use]
    pub fn with_cancel(mut self, cancel: CancelToken) -> Self {
        self.cancel = Some(cancel);
        self
    }
}

/// Something the user should know about how the output was made.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodeNote {
    /// Stable code (`size_rounded_up`, `timecode_kept`, `timecode_dropped`,
    /// `stale_partial_replaced`, `audio_made_lossy`, `audio_not_copied`).
    pub code: String,
    /// One sentence for people.
    pub message: String,
}

/// Where an encoder's output goes.
#[derive(Debug, Clone)]
pub(crate) enum Target {
    /// The final output: written as `partial`, then moved into place as
    /// `placement` allows.
    Output {
        placement: Placement,
        partial: PathBuf,
    },
    /// A video-only resume segment: written as `partial`, renamed to `path`
    /// by its owner after the frame count is checked.
    Segment { partial: PathBuf },
}

/// Where a finished output goes, and what it may replace there.
#[derive(Debug, Clone)]
pub(crate) struct Placement {
    /// The output's path.
    pub(crate) output: PathBuf,
    /// Whether a file at the output may be replaced (the job's
    /// [`EncodeJob::overwrite`]). Without it, a file that appeared there
    /// during the job is left alone and the finished video is kept under
    /// another name.
    pub(crate) overwrite: bool,
    /// The device and inode of the source file (Unix): a file with them at
    /// the output is the source itself, and is never replaced.
    pub(crate) source: Option<(u64, u64)>,
}

impl Placement {
    /// Where `job`'s output goes; `source` is the source file.
    pub(crate) fn new(job: &EncodeJob, source: &Path) -> Self {
        Self {
            output: job.output.clone(),
            overwrite: job.overwrite,
            source: file_id(source),
        }
    }

    /// Move the finished `partial` to the output. When it may not or cannot
    /// take that name, keep it next to it under a visible name that
    /// replaces nothing (see [`keep_unfinished`]).
    ///
    /// # Errors
    ///
    /// [`MediaError::OutputKept`], naming where the finished file is and
    /// why it is not at the output.
    pub(crate) fn publish(&self, partial: &Path) -> Result<PathBuf> {
        match self.place(partial) {
            Ok(()) => Ok(self.output.clone()),
            Err(why) => {
                let kept = keep_unfinished(partial, &self.output);
                Err(MediaError::OutputKept {
                    reason: why.reason(&kept, &self.output),
                    kept,
                })
            }
        }
    }

    /// Move `partial` to the output: replacing a file there with
    /// `overwrite` (never the source), and otherwise only if nothing is
    /// there. On Windows a replaced or moved file that a player, a preview
    /// pane, a virus scanner or a sync client has open can refuse for a
    /// moment, so the move is tried again briefly.
    fn place(&self, partial: &Path) -> std::result::Result<(), Unplaced> {
        let attempts = if cfg!(windows) { 5 } else { 1 };
        let mut last = None;
        for attempt in 0..attempts {
            if attempt > 0 {
                std::thread::sleep(Duration::from_millis(200));
            }
            let moved = if self.overwrite {
                if self.source.is_some() && file_id(&self.output) == self.source {
                    return Err(Unplaced::IsSource);
                }
                std::fs::rename(partial, &self.output)
            } else {
                move_noclobber(partial, &self.output)
            };
            match moved {
                Ok(()) => return Ok(()),
                Err(e) if !self.overwrite && e.kind() == std::io::ErrorKind::AlreadyExists => {
                    return Err(Unplaced::Taken);
                }
                Err(e) => last = Some(e),
            }
        }
        Err(Unplaced::Failed(last.unwrap_or_else(|| {
            std::io::Error::other("the move was not attempted")
        })))
    }
}

/// Why a finished file did not take the output's name.
#[derive(Debug)]
enum Unplaced {
    /// Something appeared at the output during the job, which the job may
    /// not replace.
    Taken,
    /// The output is the source file itself.
    IsSource,
    /// The move failed.
    Failed(std::io::Error),
}

impl Unplaced {
    /// Why the finished file is at `kept` rather than at `output`, and what
    /// to do about it.
    fn reason(&self, kept: &Path, output: &Path) -> String {
        match self {
            Unplaced::Taken => format!(
                "a file appeared at {} during the job, and the job may not replace it. Nothing \
                 was replaced: the finished video is complete, and kept under this name instead",
                output.display()
            ),
            Unplaced::IsSource => format!(
                "{} is the source video itself, which is never replaced. The finished video is \
                 complete, and kept under this name instead",
                output.display()
            ),
            Unplaced::Failed(source) => unplaced_reason(source, kept, output),
        }
    }
}

/// The device and inode of the file at `path`, following links: two names
/// with the same are one file. `None` where safe code cannot read them
/// (outside Unix) or the file cannot be read.
fn file_id(path: &Path) -> Option<(u64, u64)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(path).ok().map(|m| (m.dev(), m.ino()))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

impl Target {
    fn partial(&self) -> &Path {
        match self {
            Target::Output { partial, .. } | Target::Segment { partial } => partial,
        }
    }

    /// The file to name when its disk fills: the output the user asked for,
    /// or the segment.
    fn named(&self) -> &Path {
        match self {
            Target::Output { placement, .. } => &placement.output,
            Target::Segment { partial } => partial,
        }
    }

    /// `error`, naming this target and how much of it was written when it
    /// is a full disk. Call it before the partial file is removed.
    fn explain(&self, error: MediaError) -> MediaError {
        let written = std::fs::metadata(self.partial()).ok().map(|m| m.len());
        error.writing(self.named(), written)
    }
}

/// A running encoder.
pub struct Encoder {
    child: Option<ManagedChild>,
    writer: Option<NutWriter<BufWriter<ChildStdin>>>,
    pub(crate) target: Target,
    offset: i64,
    frame_bytes: usize,
    shaping: Shaping,
    scratch: Vec<u8>,
    pub(crate) frames: u64,
    notes: Vec<EncodeNote>,
    cancel: Option<CancelToken>,
    /// ffprobe, to check a file FFmpeg failed to finish before it is kept
    /// (absent for segments, which are never kept).
    ffprobe: Option<PathBuf>,
}

/// How long checking a kept file may take: ffprobe reads its header and,
/// for MP4 and MOV, walks its top-level boxes looking for the index.
const KEPT_FILE_CHECK_TIMEOUT: Duration = Duration::from_secs(30);

/// The visible file an output is written to until it is complete:
/// `<name>.kinolift-partial` next to it. Visible, so a file left by a hard
/// exit is easy to find, and with an extension no player claims.
///
/// The name is built from the output's name as the operating system holds
/// it, so every output has its own partial file, also when its name is not
/// valid Unicode. Whoever cleans up after a job (the engine's emergency
/// exit, its sweep of files an interrupted job left) must use this
/// function to find the file.
pub fn partial_path(output: &Path) -> PathBuf {
    let mut name = output
        .file_name()
        .map_or_else(|| "output".into(), std::ffi::OsStr::to_os_string);
    name.push(".kinolift-partial");
    output.with_file_name(name)
}

/// Video filter for the encoder: shift timestamps by `shift` ticks, convert
/// RGB to the encoder's format and stamp the colour description. Returns
/// the chain and the colour actually written.
pub(crate) fn video_chain(job: &EncodeJob, shift: i64) -> (String, OutputColor) {
    let mut chain = Vec::new();
    if shift != 0 {
        chain.push(format!("setpts=PTS{shift:+}"));
    }
    let color = if job.encoder.rgb {
        OutputColor {
            matrix: Matrix::Rgb,
            range: Range::Full,
            ..job.color
        }
    } else {
        job.color
    };
    if job.encoder.rgb {
        chain.push(format!("format={}", job.encoder.pix_fmt));
    } else {
        chain.push(color.from_rgb_filter(&job.encoder.pix_fmt));
    }
    chain.push(color.setparams_filter());
    (chain.join(","), color)
}

/// Open our frames, sent as NUT on standard input, as the next input.
/// Shared by the single-pass encoder and the segment encoder.
///
/// No input options beyond the format: every FFmpeg Kinolift runs on (7.1
/// and later) must accept them. `-thread_queue_size` in particular was
/// once given here; FFmpeg's threaded rewrite (7.0) stopped reading it for
/// inputs, so it changed nothing, and FFmpeg 9.1 refuses it before an input
/// (it now sets only a muxer's queue).
pub(crate) fn add_frames_input(cmd: &mut Command) {
    cmd.args(["-f", "nut", "-i", "pipe:0"]);
}

/// Video encoding options: filter chain, encoder and its settings, colour
/// tags and timestamp handling. Shared by the single-pass encoder and the
/// segment encoder, so both produce the same video.
pub(crate) fn add_video_encoding(cmd: &mut Command, job: &EncodeJob, shift: i64) {
    let (chain, color) = video_chain(job, shift);
    let (w, h) = coded_size(job);
    let encoder = job
        .hdr
        .as_ref()
        .map_or_else(|| job.encoder.clone(), |hdr| job.encoder.with_hdr(hdr))
        .sized_for(w, h, job.frame_rate);
    cmd.args(["-vf", &chain])
        .args(["-c:v", &encoder.name])
        .args(&encoder.args)
        .args(["-pix_fmt", &encoder.pix_fmt])
        .args(color.tag_args())
        .args(["-fps_mode", "passthrough"])
        .args(["-enc_time_base:v", &ratio(job.time_base)]);
    quiet_encoder(cmd, &encoder);
}

/// Which streams go into the output, and their metadata. Video comes from
/// input 0, everything else from input 1 (the source).
pub(crate) fn add_stream_maps(
    cmd: &mut Command,
    job: &EncodeJob,
    source: &ProbeCard,
    timecode: &TimecodePlan,
) {
    cmd.args(["-map", "0:v:0"]);
    for a in &job.streams.audio {
        let (AudioPlan::Copy { index } | AudioPlan::Encode { index, .. }) = a;
        cmd.args(["-map", &format!("1:{index}")]);
    }
    for s in &job.streams.subtitles {
        let (SubtitlePlan::Copy { index } | SubtitlePlan::Convert { index, .. }) = s;
        cmd.args(["-map", &format!("1:{index}")]);
    }
    if job.streams.attachments {
        cmd.args(["-map", "1:t?"]);
    }
    // Global metadata from the source. Per-stream metadata of audio,
    // subtitle and attachment streams follows its stream by default (a
    // per-stream -map_metadata would switch that off for all of them); the
    // new video stream only gets the tags that still describe it.
    cmd.args(["-map_metadata", "1"]);
    if let Some(lang) = &source.video.language {
        cmd.args(["-metadata:s:v:0", &format!("language={lang}")]);
    }
    if let Some(title) = &source.video.title {
        cmd.args(["-metadata:s:v:0", &format!("title={title}")]);
    }
    add_timecode(cmd, timecode);
    cmd.args(["-disposition:v:0", "default"]);
    if matches!(job.container, Container::Mp4 | Container::Mov) && job.encoder.codec == Codec::Hevc
    {
        // Apple players only accept the hvc1 tag.
        cmd.args(["-tag:v", "hvc1"]);
    }
    cmd.args([
        "-map_chapters",
        if job.streams.chapters { "1" } else { "-1" },
    ]);
}

/// Write the output's timecode as `timecode` says.
///
/// The video stream's tag gives MOV and MP4 a timecode track and Matroska
/// a TIMECODE tag. The file's own tags are copied from the source, and MXF
/// and Matroska keep a timecode there; the MOV muxer builds its timecode
/// track from a file-level timecode before the video's. So the file's is
/// set too, or removed. A source's audio and subtitle streams can carry a
/// timecode as well (a MOV track that refers to the timecode track): one
/// counted at the source's rate would contradict the output's, and a
/// dropped one must not survive anywhere, so theirs is removed.
fn add_timecode(cmd: &mut Command, timecode: &TimecodePlan) {
    let tag = match timecode {
        TimecodePlan::Absent => return,
        TimecodePlan::Keep(tc) => format!("timecode={tc}"),
        TimecodePlan::Drop => "timecode=".to_string(),
    };
    cmd.args(["-metadata", &tag, "-metadata:s:v:0", &tag]);
    cmd.args(["-metadata:s:a", "timecode=", "-metadata:s:s", "timecode="]);
}

/// Codecs for the audio, subtitle and attachment streams, by output index.
pub(crate) fn add_stream_codecs(cmd: &mut Command, job: &EncodeJob) {
    for (i, a) in job.streams.audio.iter().enumerate() {
        let sel = format!("-c:a:{i}");
        match a {
            AudioPlan::Copy { .. } => {
                cmd.args([&sel, "copy"]);
            }
            AudioPlan::Encode { codec, bitrate, .. } => {
                cmd.args([&sel, codec.as_str()]);
                if let Some(b) = bitrate {
                    cmd.args([&format!("-b:a:{i}"), b.as_str()]);
                }
                clear_statistics(cmd, &format!("a:{i}"));
            }
        }
    }
    for (i, s) in job.streams.subtitles.iter().enumerate() {
        let sel = format!("-c:s:{i}");
        match s {
            SubtitlePlan::Copy { .. } => {
                cmd.args([&sel, "copy"]);
            }
            SubtitlePlan::Convert { codec, .. } => {
                cmd.args([&sel, codec.as_str()]);
                clear_statistics(cmd, &format!("s:{i}"));
            }
        }
    }
    if job.streams.attachments {
        cmd.args(["-c:t", "copy"]);
    }
}

/// Output options shared by the single-pass encoder and the final mux:
/// start offset, MP4/MOV flags and the muxer.
pub(crate) fn add_output(cmd: &mut Command, job: &EncodeJob, source: &ProbeCard, path: &Path) {
    // Start the output where a plain FFmpeg remux would (-copyts keeps the
    // source's absolute timestamps otherwise, e.g. an MPEG-TS clock).
    if let Some(start) = source.container.start_time_s.filter(|s| *s != 0.0) {
        cmd.args(["-output_ts_offset", &format!("{:.6}", -start)]);
    }
    match job.container {
        // Moving the index to the front rewrites the whole file after the
        // last frame, without progress or a way to cancel. Only delivery
        // codecs in MP4, which are streamed from the start, are worth it.
        Container::Mp4 if matches!(job.encoder.codec, Codec::H264 | Codec::Hevc | Codec::Av1) => {
            cmd.args(["-movflags", "+faststart+write_colr"]);
        }
        Container::Mp4 | Container::Mov => {
            cmd.args(["-movflags", "+write_colr"]);
        }
        Container::Matroska => {}
    }
    cmd.args(["-f", job.container.muxer()]).arg(path);
}

/// A note for each audio stream the plan converts although the container
/// stores its codec (FFmpeg cannot copy it), and for each lossless audio
/// stream the plan stores in a lossy format (floating-point PCM in MP4, or
/// lossless audio neither FLAC nor ALAC could take there).
pub(crate) fn audio_notes(source: &ProbeCard, job: &EncodeJob, notes: &mut Vec<EncodeNote>) {
    for plan in &job.streams.audio {
        let AudioPlan::Encode {
            index,
            codec,
            bitrate,
        } = plan
        else {
            continue;
        };
        let Some(a) = source.audio.iter().find(|a| a.index == *index) else {
            continue;
        };
        if (a.channels.is_none() || a.sample_rate.is_none()) && audio_fits(job.container, &a.codec)
        {
            notes.push(EncodeNote {
                code: "audio_not_copied".into(),
                message: format!(
                    "Audio stream {index} ({}) is stored as {}, not copied: it starts late in the source, after the stretch FFmpeg reads when it opens it, so FFmpeg does not know its channels and sample rate in time to copy it.",
                    a.codec,
                    codec.to_uppercase()
                ),
            });
        }
        if is_lossless_audio(codec) || !is_lossless_audio(&a.codec) {
            continue;
        }
        let why = if float_pcm(&a.codec).is_some() {
            "its formats for lossless audio, FLAC and ALAC, hold whole-number samples only and would cut off what lies above full scale"
        } else {
            "neither FLAC nor ALAC could take it"
        };
        let at = bitrate
            .as_deref()
            .map(|b| format!(" at {b}b/s"))
            .unwrap_or_default();
        notes.push(EncodeNote {
            code: "audio_made_lossy".into(),
            message: format!(
                "Audio stream {index} ({}) is lossless, but {} stores it as {}{at}, which is not: {why}. Choose MKV or MOV to keep it exact.",
                a.codec,
                job.container.extension().to_uppercase(),
                codec.to_uppercase()
            ),
        });
    }
}

/// What becomes of the source's start timecode on the output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TimecodePlan {
    /// The source has none.
    Absent,
    /// Written on the output: the source's, counted at the output's rate.
    Keep(String),
    /// The source has one (or may have: it could not be read) that cannot
    /// number the output's frames: removed wherever it would be copied.
    Drop,
}

/// What to do with the source's timecode, and a note about it.
pub(crate) fn plan_timecode(
    tools: &FfmpegTools,
    source: &ProbeCard,
    job: &EncodeJob,
    notes: &mut Vec<EncodeNote>,
) -> TimecodePlan {
    let tc = match source_timecode(tools, source) {
        Ok(Some(tc)) => tc,
        Ok(None) => return TimecodePlan::Absent,
        Err(e) => {
            tracing::warn!(target: "kinolift_media::encode", "cannot read the source timecode: {e}");
            notes.push(EncodeNote {
                code: "timecode_dropped".into(),
                message: format!(
                    "The source's start timecode could not be read ({e}), so the output has none."
                ),
            });
            return TimecodePlan::Drop;
        }
    };
    // The average rate first: interlaced H.264 often reports the field rate
    // as its nominal rate while its timecode counts frames.
    let source_rate = source.video.avg_frame_rate.or(source.video.frame_rate);
    let Some(out) = output_timecode(&tc, source_rate, job.frame_rate) else {
        notes.push(EncodeNote {
            code: "timecode_dropped".into(),
            message: format!(
                "The source's start timecode {tc} was not written: the output's frame rate differs from the source's, so its frames cannot be numbered the same way."
            ),
        });
        return TimecodePlan::Drop;
    };
    notes.push(EncodeNote {
        code: "timecode_kept".into(),
        message: format!("The source's start timecode {tc} is kept on the output (as {out})."),
    });
    TimecodePlan::Keep(out)
}

/// The complete single-pass encoder command line.
fn build_command(
    tools: &FfmpegTools,
    source: &ProbeCard,
    job: &EncodeJob,
    source_path: &Path,
    partial: &Path,
    offset: i64,
    timecode: &TimecodePlan,
) -> Command {
    let mut cmd = tools.ffmpeg_command();
    cmd.arg("-y").arg("-copyts");
    // Input 0: our frames, already upright (the decoder applied any display
    // rotation), so no rotation flag is written.
    add_frames_input(&mut cmd);
    // Input 1: the source, for everything else, opened with the analysis
    // window the probe used (see `probe`): a copy needs what the probe saw.
    cmd.arg("-i").arg(source_path);
    add_stream_maps(&mut cmd, job, source, timecode);
    add_video_encoding(&mut cmd, job, -offset);
    add_stream_codecs(&mut cmd, job);
    add_output(&mut cmd, job, source, partial);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    cmd
}

/// Track statistics written by mkvmerge describe the original packets;
/// they are wrong once a stream is re-encoded, and players show them.
const STATISTICS_TAGS: [&str; 7] = [
    "BPS",
    "DURATION",
    "NUMBER_OF_FRAMES",
    "NUMBER_OF_BYTES",
    "_STATISTICS_WRITING_APP",
    "_STATISTICS_WRITING_DATE_UTC",
    "_STATISTICS_TAGS",
];

fn clear_statistics(cmd: &mut std::process::Command, stream: &str) {
    for tag in STATISTICS_TAGS {
        for key in [tag.to_string(), format!("{tag}-eng")] {
            cmd.args([format!("-metadata:s:{stream}"), format!("{key}=")]);
        }
    }
}

pub(crate) fn ratio(r: Rational) -> String {
    format!("{}:{}", r.num, r.den)
}

/// Refuse a job FFmpeg could only fail at the first frame or at the end.
pub(crate) fn check_job(job: &EncodeJob) -> Result<()> {
    if !job.container.holds_video(job.encoder.codec) {
        return Err(MediaError::Unsupported(format!(
            "{:?} video cannot be stored in {}; use {}",
            job.encoder.codec,
            job.container.extension().to_uppercase(),
            Container::names_holding(job.encoder.codec)
        )));
    }
    if job.width == 0 || job.height == 0 {
        return Err(MediaError::Unsupported("frames have no pixels".into()));
    }
    Ok(())
}

/// Note about an odd frame size rounded up for the encoder.
fn size_note(job: &EncodeJob, shaping: &Shaping) -> Option<EncodeNote> {
    (shaping.out_w != shaping.in_w || shaping.out_h != shaping.in_h).then(|| EncodeNote {
        code: "size_rounded_up".into(),
        message: format!(
            "{} needs even dimensions, so the {}×{} frames are coded as {}×{} by repeating the last {}.",
            job.encoder.name,
            shaping.in_w,
            shaping.in_h,
            shaping.out_w,
            shaping.out_h,
            match (shaping.out_w != shaping.in_w, shaping.out_h != shaping.in_h) {
                (true, true) => "column and row",
                (true, false) => "column",
                _ => "row",
            }
        ),
    })
}

impl std::fmt::Debug for Encoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Encoder")
            .field("target", &self.target)
            .field("frames", &self.frames)
            .field("frame_bytes", &self.frame_bytes)
            .field("running", &self.child.is_some())
            .finish_non_exhaustive()
    }
}

impl Encoder {
    /// Start FFmpeg for `job`, muxing in `source`'s other streams.
    ///
    /// `first_pts` is the first timestamp that will be written; negative
    /// timelines are shifted into range for the transport and back inside
    /// FFmpeg, exactly.
    ///
    /// # Errors
    ///
    /// Fails if the request is inconsistent or FFmpeg cannot start.
    pub fn spawn(
        tools: &FfmpegTools,
        source: &ProbeCard,
        job: &EncodeJob,
        first_pts: i64,
    ) -> Result<Self> {
        Self::spawn_with(tools, source, job, first_pts, &EncodeOptions::default())
    }

    /// [`Encoder::spawn`] with options (cancellation).
    ///
    /// # Errors
    ///
    /// Fails if the request is inconsistent or FFmpeg cannot start.
    pub fn spawn_with(
        tools: &FfmpegTools,
        source: &ProbeCard,
        job: &EncodeJob,
        first_pts: i64,
        opts: &EncodeOptions,
    ) -> Result<Self> {
        check_job(job)?;
        if job.output.is_dir() {
            return Err(MediaError::Unsupported(format!(
                "{} is a folder; choose a file name for the output",
                job.output.display()
            )));
        }
        if job.output.exists() && !job.overwrite {
            return Err(MediaError::Unsupported(format!(
                "{} already exists (pass overwrite to replace it)",
                job.output.display()
            )));
        }
        let source_path = std::fs::canonicalize(&source.path).map_err(|e| MediaError::Io {
            action: "cannot open",
            path: source.path.clone(),
            source: e,
        })?;
        let partial = partial_path(&job.output);
        let mut notes = Vec::new();
        if let Ok(meta) = std::fs::metadata(&partial)
            && meta.is_file()
        {
            notes.push(EncodeNote {
                code: "stale_partial_replaced".into(),
                message: format!(
                    "An unfinished file from an earlier run ({}, {} bytes) is being replaced.",
                    partial.display(),
                    meta.len()
                ),
            });
        }
        let timecode = plan_timecode(tools, source, job, &mut notes);
        audio_notes(source, job, &mut notes);
        let offset = (-first_pts).max(0);
        let cmd = build_command(
            tools,
            source,
            job,
            &source_path,
            &partial,
            offset,
            &timecode,
        );
        let mut encoder = Self::start(
            cmd,
            job,
            Target::Output {
                placement: Placement::new(job, &source_path),
                partial,
            },
            offset,
            notes,
            opts,
        )?;
        encoder.ffprobe = Some(tools.ffprobe.clone());
        Ok(encoder)
    }

    /// Start FFmpeg with `cmd` reading frames for `job` on stdin.
    pub(crate) fn start(
        cmd: Command,
        job: &EncodeJob,
        target: Target,
        offset: i64,
        mut notes: Vec<EncodeNote>,
        opts: &EncodeOptions,
    ) -> Result<Self> {
        let shaping = Shaping::for_job(job);
        notes.extend(size_note(job, &shaping));
        tracing::debug!(target: "kinolift_media::encode", ?cmd, "starting encoder");
        let mut child = ManagedChild::spawn("ffmpeg", cmd)?;
        child.set_partial(Some(target.partial().to_path_buf()));
        if let Some(token) = &opts.cancel {
            child.kill_on_cancel(token);
        }
        let Some(stdin) = child.stdin.take() else {
            child.kill();
            return Err(MediaError::Spawn {
                tool: "ffmpeg".into(),
                source: std::io::Error::other("the encoder's input pipe was not created"),
            });
        };
        let frame_bytes = shaping.in_w * shaping.in_h * crate::decode::RGB48_BYTES_PER_PIXEL;
        #[allow(
            clippy::cast_possible_truncation,
            reason = "the coded size is the frame size rounded up to even, and frame sizes are u32"
        )]
        let stream = RawVideoStream {
            fourcc: FOURCC_RGB48LE,
            width: shaping.out_w as u32,
            height: shaping.out_h as u32,
            frame_bytes: shaping.out_bytes(),
            time_base: job.time_base,
            // Signal square pixels explicitly too: "unspecified" is not 1:1
            // to every player.
            sar: (job.sar.num > 0 && job.sar.den > 0).then_some(job.sar),
            frame_rate: job.frame_rate,
        };
        let writer = match NutWriter::new(BufWriter::with_capacity(1 << 20, stdin), stream) {
            Ok(w) => w,
            Err(e) => {
                child.kill();
                return Err(e.into());
            }
        };
        Ok(Self {
            child: Some(child),
            writer: Some(writer),
            target,
            offset,
            frame_bytes,
            shaping,
            scratch: Vec::new(),
            frames: 0,
            notes,
            cancel: opts.cancel.clone(),
            ffprobe: None,
        })
    }

    /// Bytes expected per frame.
    pub fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }

    /// Size of the frames as coded (see [`coded_size`]).
    pub fn coded_size(&self) -> (u32, u32) {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "the coded size is the frame size rounded up to even, and frame sizes are u32"
        )]
        (self.shaping.out_w as u32, self.shaping.out_h as u32)
    }

    /// Things the user should know about how the output is made (frame
    /// size rounded up, timecode kept or not, lossless audio made lossy,
    /// an old partial replaced).
    pub fn notes(&self) -> &[EncodeNote] {
        &self.notes
    }

    /// Whether the job was cancelled, or an emergency stop has run: either
    /// way, nothing more is sent, finished or kept.
    fn cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(CancelToken::is_cancelled) || crate::process::stopped()
    }

    /// Write one `rgb48le` frame stamped `pts` (timeline ticks).
    ///
    /// # Errors
    ///
    /// Fails if FFmpeg has stopped (its own error is returned), the job was
    /// cancelled, or the frame is malformed.
    pub fn write_frame(&mut self, pts: i64, rgb48: &[u8]) -> Result<()> {
        if self.cancelled() {
            self.abandon();
            return Err(MediaError::Cancelled);
        }
        if self.writer.is_none() {
            return Err(MediaError::Unsupported("encoder already finished".into()));
        }
        if rgb48.len() != self.frame_bytes {
            return Err(NutError::BadInput(format!(
                "frame {} has {} bytes, expected {}",
                self.frames,
                rgb48.len(),
                self.frame_bytes
            ))
            .into());
        }
        let data: &[u8] = if self.shaping.is_identity() {
            rgb48
        } else {
            self.shaping.shape(rgb48, &mut self.scratch);
            &self.scratch
        };
        let Some(writer) = self.writer.as_mut() else {
            return Err(MediaError::Unsupported("encoder already finished".into()));
        };
        match writer.write_frame(pts + self.offset, data) {
            Ok(()) => {
                self.frames += 1;
                Ok(())
            }
            Err(NutError::Io(_)) => {
                // FFmpeg went away: cancelled, or its stderr says why.
                let err = if self.cancelled() {
                    MediaError::Cancelled
                } else {
                    self.writer = None;
                    let err = self
                        .child
                        .as_mut()
                        .map_or(MediaError::Cancelled, ManagedChild::failure);
                    self.target.explain(err)
                };
                self.abandon();
                Err(err)
            }
            Err(e) => Err(e.into()),
        }
    }

    /// Kill FFmpeg, discard unwritten data and remove the partial file.
    /// Kills first, so dropping the pipe can never block on a stalled
    /// encoder.
    fn abandon(&mut self) {
        if let Some(child) = self.child.as_mut() {
            child.kill();
        }
        if let Some(writer) = self.writer.take() {
            // Discard the buffered bytes instead of flushing them.
            drop(writer.into_inner().into_parts());
        }
        self.child = None;
        self.remove_partial();
    }

    fn remove_partial(&self) {
        // Only ever the partial file this encoder created.
        let _ = std::fs::remove_file(self.target.partial());
    }

    /// Close the input and wait for FFmpeg. `Ok` when FFmpeg succeeded;
    /// `Err((error, complete))` otherwise, where `complete` says whether it
    /// had accepted every frame.
    pub(crate) fn close(&mut self) -> std::result::Result<(), (MediaError, bool)> {
        if let Some(writer) = self.writer.take() {
            // Dropping the flushed pipe tells FFmpeg the stream has ended.
            if writer.finish().is_err() {
                // FFmpeg stopped before it had every frame.
                let err = if self.cancelled() {
                    MediaError::Cancelled
                } else {
                    let err = self
                        .child
                        .as_mut()
                        .map_or(MediaError::Cancelled, ManagedChild::failure);
                    self.target.explain(err)
                };
                return Err((err, false));
            }
        }
        let Some(child) = self.child.take() else {
            return Ok(());
        };
        // The file stays registered while FFmpeg writes its end (an MP4's
        // index, the faststart rewrite): an emergency stop then kills FFmpeg
        // and removes the file, which would be unreadable. Once FFmpeg has
        // exited successfully, the stop leaves the file to be moved into
        // place.
        match child.finish() {
            Ok(_) => Ok(()),
            Err(MediaError::Cancelled) => Err((MediaError::Cancelled, false)),
            Err(_) if self.cancelled() => Err((MediaError::Cancelled, false)),
            Err(e) => Err((self.target.explain(e), true)),
        }
    }

    /// Close the stream, wait for FFmpeg, and move the result into place.
    ///
    /// Once every frame has been accepted, the encoded file is never
    /// deleted. If FFmpeg fails while finishing it (a trailer write error,
    /// a full disk), or it cannot be moved into place (a locked or
    /// read-only target), it is kept under a visible name next to the
    /// output (`<stem>.kinolift-unfinished.<ext>`) or, if even that fails,
    /// left as the partial file; [`MediaError::OutputKept`] names it. When
    /// FFmpeg failed, the error also says whether the file can still be
    /// opened (and its index rebuilt) or not (an MP4 or MOV cut off before
    /// its index, which nothing plays).
    ///
    /// Without [`EncodeJob::overwrite`], a file that appeared at the
    /// output while the video was encoded is never replaced: the finished
    /// video is kept under the visible name instead. With it, a file there
    /// is replaced, unless it is the source itself.
    ///
    /// # Errors
    ///
    /// [`MediaError::OutputKept`] as above; FFmpeg's error if it stopped
    /// before taking every frame (nothing complete exists then, and the
    /// partial file is removed); [`MediaError::Cancelled`].
    pub fn finish(mut self) -> Result<PathBuf> {
        let (placement, partial) = match &self.target {
            Target::Output { placement, partial } => (placement.clone(), partial.clone()),
            Target::Segment { .. } => {
                return Err(MediaError::Unsupported(
                    "a segment encoder is finished by its segment".into(),
                ));
            }
        };
        match self.close() {
            Ok(()) => {}
            Err((e, complete)) => {
                let has_data = std::fs::metadata(&partial).is_ok_and(|m| m.len() > 0);
                if !complete || !has_data {
                    self.remove_partial();
                    return Err(e);
                }
                let kept = keep_unfinished(&partial, &placement.output);
                let opens = self.ffprobe.as_deref().and_then(|p| opens(p, &kept));
                return Err(MediaError::OutputKept {
                    reason: unfinished_reason(&e, &kept, opens),
                    kept,
                });
            }
        }
        placement.publish(&partial)
    }

    /// Stop now and remove the partial output.
    pub fn abort(mut self) {
        self.abandon();
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        if self.writer.is_some() || self.child.is_some() {
            // Dropped mid-stream: kill FFmpeg and clean up our partial file.
            self.abandon();
        }
    }
}

/// Move a finished work file `partial` to `path`, replacing a file there:
/// for files only Kinolift writes, such as resume segments. On Windows a
/// replaced file that a virus scanner or an indexer has open can refuse
/// for a moment, so the move is tried again briefly.
pub(crate) fn replace_file(partial: &Path, path: &Path) -> std::io::Result<()> {
    let attempts = if cfg!(windows) { 5 } else { 1 };
    let mut last = None;
    for attempt in 0..attempts {
        if attempt > 0 {
            std::thread::sleep(Duration::from_millis(200));
        }
        match std::fs::rename(partial, path) {
            Ok(()) => return Ok(()),
            Err(e) => last = Some(e),
        }
    }
    Err(last.unwrap_or_else(|| std::io::Error::other("rename was not attempted")))
}

/// Move `from` to `to` without replacing anything: when a file, folder or
/// link is at `to`, fail with [`std::io::ErrorKind::AlreadyExists`] and
/// change nothing.
///
/// 1. A hard link, then the old name removed: an atomic create-if-absent
///    on POSIX file systems and NTFS.
/// 2. Where hard links are not supported (FAT, exFAT, some network
///    shares), an exclusive rename: `renameat2` with `RENAME_NOREPLACE` on
///    Linux, `renameatx_np` with `RENAME_EXCL` on Apple systems,
///    `MoveFileExW` without `MOVEFILE_REPLACE_EXISTING` on Windows.
/// 3. Where neither works: look, then rename. A file that appears between
///    the two is replaced; such a file system offers nothing better.
pub(crate) fn move_noclobber(from: &Path, to: &Path) -> std::io::Result<()> {
    use std::io::ErrorKind;
    match std::fs::hard_link(from, to) {
        Ok(()) => {
            remove_old_name(from);
            return Ok(());
        }
        Err(e) if e.kind() == ErrorKind::AlreadyExists => return Err(e),
        Err(_) => {}
    }
    match rename_exclusive(from, to) {
        Ok(()) => return Ok(()),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => return Err(e),
        Err(_) => {}
    }
    match std::fs::symlink_metadata(to) {
        Ok(_) => Err(std::io::Error::new(
            ErrorKind::AlreadyExists,
            format!("{} already exists", to.display()),
        )),
        Err(e) if e.kind() == ErrorKind::NotFound => std::fs::rename(from, to),
        Err(e) => Err(e),
    }
}

/// Rename `from` to `to` in one step that fails if anything is at `to`,
/// where the operating system and the file system can (see
/// [`move_noclobber`]). The `tempfile` crate wraps the system calls for
/// every platform in safe code; its `TempPath` would remove the file when
/// dropped, so after a failure the file is always kept.
fn rename_exclusive(from: &Path, to: &Path) -> std::io::Result<()> {
    let path = tempfile::TempPath::try_from_path(from)?;
    path.persist_noclobber(to).map_err(|failed| {
        let tempfile::PathPersistError { error, path } = failed;
        // On Windows a failed move leaves the file marked as temporary;
        // keeping it clears the mark.
        if let Err(still) = path.keep() {
            let mut path = still.path;
            path.disable_cleanup(true);
        }
        error
    })
}

/// Remove `path`, the old name of a file that now also has its new one.
/// On Windows a scanner or an indexer that has just opened the file can
/// refuse for a moment, so the removal is tried again briefly. If the name
/// stays, it is only a second name of the finished file, which the next
/// job for the same output removes where it can tell (Unix), and otherwise
/// sets aside under a visible name.
fn remove_old_name(path: &Path) {
    let attempts = if cfg!(windows) { 5 } else { 1 };
    for attempt in 0..attempts {
        if attempt > 0 {
            std::thread::sleep(Duration::from_millis(200));
        }
        match std::fs::remove_file(path) {
            Ok(()) => return,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
            Err(e) if attempt + 1 == attempts => {
                tracing::warn!(
                    target: "kinolift_media::encode",
                    path = %path.display(),
                    error = %e,
                    "could not remove the old name of a moved file"
                );
            }
            Err(_) => {}
        }
    }
}

/// Whether FFmpeg can open `path` and finds a stream in it; `None` when
/// that could not be found out (ffprobe did not run or answer in time).
fn opens(ffprobe: &Path, path: &Path) -> Option<bool> {
    let mut cmd = Command::new(ffprobe);
    cmd.args(["-hide_banner", "-loglevel", "error"])
        .args(["-show_entries", "stream=index", "-of", "csv=p=0"])
        .arg(path);
    match run_capture("ffprobe", cmd, KEPT_FILE_CHECK_TIMEOUT) {
        Ok(out) => Some(!out.stdout.trim_ascii().is_empty()),
        Err(MediaError::ToolFailed { .. }) => Some(false),
        Err(_) => None,
    }
}

/// Why a file FFmpeg failed to finish was kept, and what to do with it,
/// given whether FFmpeg [`opens`] it. Kinolift knows it sent every frame,
/// not that FFmpeg read them all (the last few kilobytes can sit in the
/// pipe), so it says no more than that.
fn unfinished_reason(error: &MediaError, kept: &Path, opens: Option<bool>) -> String {
    if opens == Some(false) {
        return format!(
            "FFmpeg failed after it was sent every frame ({error}), before the file was \
             complete. FFmpeg cannot open what it wrote (an MP4 or MOV cut off before its \
             index), so it cannot be played, and rebuilding the index cannot repair it. Free \
             disk space or fix the cause and run the job again; the file can be deleted"
        );
    }
    format!(
        "FFmpeg failed after it was sent every frame ({error}). The file may lack its last \
         frames or its index: play it to check, or let FFmpeg rebuild the index with \
         `ffmpeg -i \"{}\" -map 0 -c copy <new name>`. Free disk space or fix the cause and \
         run the job again for a clean file",
        kept.display()
    )
}

/// Why a finished file that could not take the output's name was kept,
/// and what to do with it.
fn unplaced_reason(source: &std::io::Error, kept: &Path, output: &Path) -> String {
    format!(
        "it is complete but could not be moved to {} ({source}). Close any program that has \
         that file open, then rename {} to it yourself",
        output.display(),
        kept.display()
    )
}

/// Give a complete file that cannot take the output's name a visible name
/// next to it that does not replace anything (see [`set_aside`]). Returns
/// where the file is: the partial path itself if it cannot be renamed at
/// all, for example in a read-only folder.
pub(crate) fn keep_unfinished(partial: &Path, output: &Path) -> PathBuf {
    set_aside(partial, output).unwrap_or_else(|e| {
        tracing::warn!(
            target: "kinolift_media::encode",
            path = %partial.display(),
            error = %e,
            "could not give the kept file a name of its own"
        );
        partial.to_path_buf()
    })
}

/// Move `partial`, the partial file of `output` (see [`partial_path`]), to
/// a visible name next to the output that replaces nothing:
/// `<stem>.kinolift-unfinished.<ext>`, then `-2`, `-3`, … (built from the
/// output's name as the system holds it). Returns the new name.
///
/// A file kept there is never taken for an encoder's partial file, so no
/// later job for the same output replaces or removes it. On Windows a
/// scanner, an indexer or a preview pane that has just opened the file can
/// refuse the move for a moment, so it is tried again briefly.
///
/// # Errors
///
/// The error of the last attempt when the file cannot be moved (a
/// read-only folder, a file another program holds open), or when a
/// hundred names are taken.
pub fn set_aside(partial: &Path, output: &Path) -> std::io::Result<PathBuf> {
    let stem = output
        .file_stem()
        .unwrap_or_else(|| std::ffi::OsStr::new("output"));
    let attempts = if cfg!(windows) { 5 } else { 1 };
    let mut last = None;
    for n in 1..100 {
        let mut name = stem.to_os_string();
        name.push(".kinolift-unfinished");
        if n > 1 {
            name.push(format!("-{n}"));
        }
        if let Some(ext) = output.extension() {
            name.push(".");
            name.push(ext);
        }
        let candidate = output.with_file_name(name);
        for attempt in 0..attempts {
            if attempt > 0 {
                std::thread::sleep(Duration::from_millis(200));
            }
            match move_noclobber(partial, &candidate) {
                Ok(()) => return Ok(candidate),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    last = Some(e);
                    break;
                }
                Err(e) => last = Some(e),
            }
        }
        if last
            .as_ref()
            .is_some_and(|e| e.kind() != std::io::ErrorKind::AlreadyExists)
        {
            break;
        }
    }
    Err(last.unwrap_or_else(|| std::io::Error::other("the move was not attempted")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::card_from_json;

    fn card(json: &str, path: &str) -> ProbeCard {
        card_from_json(Path::new(path), 0, json, None).unwrap()
    }

    const MKV: &str = r#"{"streams":[
      {"index":0,"codec_name":"h264","codec_type":"video","width":1920,"height":1080,"pix_fmt":"yuv420p","time_base":"1/1000"},
      {"index":1,"codec_name":"dts","codec_type":"audio","channels":6,"sample_rate":"48000"},
      {"index":2,"codec_name":"truehd","codec_type":"audio","channels":8,"sample_rate":"48000"},
      {"index":3,"codec_name":"aac","codec_type":"audio","channels":2,"sample_rate":"48000"},
      {"index":4,"codec_name":"hdmv_pgs_subtitle","codec_type":"subtitle"},
      {"index":5,"codec_name":"subrip","codec_type":"subtitle"},
      {"index":6,"codec_name":"ttf","codec_type":"attachment","tags":{"filename":"a.ttf"}}
    ],"format":{"format_name":"matroska,webm"},"chapters":[{"start_time":"0","end_time":"10"}]}"#;

    #[test]
    fn mkv_to_mkv_copies_everything() {
        let c = card(MKV, "film.mkv");
        assert_eq!(Container::default_for(&c), Container::Matroska);
        let p = plan_streams(&c, Container::Matroska);
        assert_eq!(p.audio.len(), 3);
        assert!(p.audio.iter().all(|a| matches!(a, AudioPlan::Copy { .. })));
        assert_eq!(p.subtitles.len(), 2);
        assert!(p.attachments && p.chapters && p.dropped.is_empty());
    }

    #[test]
    fn mkv_to_mp4_converts_and_drops() {
        let c = card(MKV, "film.mkv");
        let p = plan_streams(&c, Container::Mp4);
        assert_eq!(
            p.audio[0],
            AudioPlan::Encode {
                index: 1,
                codec: "aac".into(),
                bitrate: Some("640k".into())
            }
        );
        // TrueHD 7.1 stays lossless, as FLAC, which MP4 players read.
        assert_eq!(
            p.audio[1],
            AudioPlan::Encode {
                index: 2,
                codec: "flac".into(),
                bitrate: None
            }
        );
        assert_eq!(p.audio[2], AudioPlan::Copy { index: 3 });
        assert_eq!(
            p.subtitles,
            vec![SubtitlePlan::Convert {
                index: 5,
                codec: "mov_text".into()
            }]
        );
        assert_eq!(p.dropped.len(), 2); // PGS and the font
        assert!(p.dropped[0].reason.ends_with("choose MKV to keep them"));
        assert!(!p.attachments);
    }

    /// One stream of each kind that some container cannot hold as it is.
    const AWKWARD: &str = r#"{"streams":[
      {"index":0,"codec_name":"mpeg2video","codec_type":"video","width":720,"height":576,"pix_fmt":"yuv420p","time_base":"1/90000"},
      {"index":1,"codec_name":"pcm_bluray","codec_type":"audio","channels":6,"sample_rate":"48000"},
      {"index":2,"codec_name":"pcm_dvd","codec_type":"audio","channels":2,"sample_rate":"48000"},
      {"index":3,"codec_name":"pcm_f32be","codec_type":"audio","channels":2,"sample_rate":"48000"},
      {"index":4,"codec_name":"adpcm_ima_qt","codec_type":"audio","channels":1,"sample_rate":"48000"},
      {"index":5,"codec_name":"pcm_s8","codec_type":"audio","channels":1,"sample_rate":"48000"},
      {"index":6,"codec_name":"pcm_s24le","codec_type":"audio","channels":2,"sample_rate":"48000"},
      {"index":7,"codec_name":"dvb_teletext","codec_type":"subtitle"},
      {"index":8,"codec_name":"ttml","codec_type":"subtitle"},
      {"index":9,"codec_name":"eia_608","codec_type":"subtitle"},
      {"index":10,"codec_name":"mov_text","codec_type":"subtitle"},
      {"index":11,"codec_name":"dvd_subtitle","codec_type":"subtitle"},
      {"index":12,"codec_name":"xsub","codec_type":"subtitle"},
      {"index":13,"codec_tag_string":"tmcd","codec_type":"data"}
    ],"format":{"format_name":"mpegts"}}"#;

    fn audio_codec(p: &StreamPlan, index: u32) -> String {
        p.audio
            .iter()
            .find_map(|a| match a {
                AudioPlan::Copy { index: i } if *i == index => Some("copy".to_string()),
                AudioPlan::Encode {
                    index: i, codec, ..
                } if *i == index => Some(codec.clone()),
                _ => None,
            })
            .unwrap()
    }

    fn subtitle_action(p: &StreamPlan, index: u32) -> String {
        p.subtitles
            .iter()
            .find_map(|s| match s {
                SubtitlePlan::Copy { index: i } if *i == index => Some("copy".to_string()),
                SubtitlePlan::Convert { index: i, codec } if *i == index => Some(codec.clone()),
                _ => None,
            })
            .or_else(|| {
                p.dropped
                    .iter()
                    .any(|d| d.index == index)
                    .then(|| "dropped".to_string())
            })
            .unwrap()
    }

    #[test]
    fn every_container_gets_streams_it_can_store() {
        let c = card(AWKWARD, "rec.ts");
        let mkv = plan_streams(&c, Container::Matroska);
        let mp4 = plan_streams(&c, Container::Mp4);
        let mov = plan_streams(&c, Container::Mov);
        // (stream, MKV, MP4, MOV). Lossless audio stays lossless, except
        // floating-point PCM in MP4, which has no format for it; lossy
        // audio MP4 and MOV cannot copy becomes AAC.
        let audio = [
            (1, "flac", "flac", "pcm_s24le"),
            (2, "flac", "flac", "pcm_s24le"),
            (3, "pcm_f32le", "aac", "copy"),
            (4, "flac", "aac", "aac"),
            (5, "flac", "flac", "copy"),
            (6, "copy", "flac", "copy"),
        ];
        for (i, k, m4, mo) in audio {
            assert_eq!(audio_codec(&mkv, i), k, "MKV stream {i}");
            assert_eq!(audio_codec(&mp4, i), m4, "MP4 stream {i}");
            assert_eq!(audio_codec(&mov, i), mo, "MOV stream {i}");
        }
        let subtitles = [
            (7, "dropped", "dropped", "dropped"),
            (8, "dropped", "copy", "copy"),
            (9, "srt", "mov_text", "mov_text"),
            (10, "srt", "copy", "copy"),
            (11, "copy", "dropped", "dropped"),
            (12, "dropped", "dropped", "dropped"),
        ];
        for (i, k, m4, mo) in subtitles {
            assert_eq!(subtitle_action(&mkv, i), k, "MKV subtitle {i}");
            assert_eq!(subtitle_action(&mp4, i), m4, "MP4 subtitle {i}");
            assert_eq!(subtitle_action(&mov, i), mo, "MOV subtitle {i}");
        }
        let teletext = mp4.dropped.iter().find(|d| d.index == 7).unwrap();
        assert!(
            !teletext.reason.contains("choose MKV"),
            "{}",
            teletext.reason
        );
        let xsub = mp4.dropped.iter().find(|d| d.index == 12).unwrap();
        assert!(!xsub.reason.contains("choose MKV"), "{}", xsub.reason);
        let tmcd = mkv.dropped.iter().find(|d| d.index == 13).unwrap();
        assert!(tmcd.reason.contains("timecode"), "{}", tmcd.reason);
    }

    /// The fallbacks the checked plan tries, in order.
    #[test]
    fn audio_conversions_are_tried_best_first() {
        use Container::{Matroska, Mov, Mp4};
        // 0 stands for what the probe did not find out, which it reports as
        // `None`.
        let info = |codec: &str, channels: u32, rate: u32| crate::probe::AudioInfo {
            index: 1,
            codec: codec.into(),
            channels: Some(channels).filter(|&c| c > 0),
            layout: None,
            sample_rate: Some(rate).filter(|&r| r > 0),
            language: None,
            title: None,
            default: true,
        };
        let names = |container, codec, channels, rate| -> Vec<String> {
            audio_candidates(container, &info(codec, channels, rate))
                .iter()
                .map(|p| match p {
                    AudioPlan::Copy { .. } => "copy".to_string(),
                    AudioPlan::Encode { codec, bitrate, .. } => {
                        format!("{codec}{}", bitrate.as_deref().unwrap_or_default())
                    }
                })
                .collect()
        };
        let k48 = 48_000;
        // MP4: lossless integer audio becomes FLAC, else ALAC (up to 7
        // channels), and AAC only last; lossy audio and float PCM get AAC
        // first. AAC never takes more than 96 kHz, nothing more than 8
        // channels.
        assert_eq!(
            names(Mp4, "pcm_bluray", 6, k48),
            ["flac", "alac", "aac640k"]
        );
        assert_eq!(names(Mp4, "truehd", 8, k48), ["flac", "aac640k"]);
        assert_eq!(names(Mp4, "pcm_s24le", 2, 192_000), ["flac", "alac"]);
        assert_eq!(names(Mp4, "pcm_f32le", 2, k48), ["aac256k", "flac", "alac"]);
        assert_eq!(names(Mp4, "pcm_f32le", 2, 192_000), ["flac", "alac"]);
        assert_eq!(
            names(Mp4, "aac", 2, k48),
            ["copy", "aac256k", "flac", "alac"]
        );
        assert_eq!(
            names(Mp4, "opus", 1, k48),
            ["copy", "aac192k", "flac", "alac"]
        );
        assert!(names(Mp4, "pcm_s16le", 10, k48).is_empty());
        // A channel count or rate the probe did not find rules out no
        // conversion (AAC gets FFmpeg's rate for the layout it finds), but
        // rules out a copy, which FFmpeg cannot write without them.
        assert_eq!(names(Mp4, "pcm_bluray", 0, 0), ["flac", "alac", "aac"]);
        assert_eq!(names(Mp4, "ac3", 0, 0), ["aac", "flac", "alac"]);
        assert_eq!(
            names(Mp4, "ac3", 6, k48),
            ["copy", "aac640k", "flac", "alac"]
        );
        // MOV: PCM stays PCM; other lossless audio becomes ALAC (up to 7
        // channels) or PCM; lossy audio becomes AAC, ALAC, or float PCM.
        assert_eq!(names(Mov, "pcm_dvd", 2, k48), ["pcm_s24le"]);
        assert_eq!(names(Mov, "pcm_s16le", 2, k48), ["copy", "pcm_s16le"]);
        assert_eq!(names(Mov, "truehd", 7, k48), ["alac", "pcm_s24le"]);
        assert_eq!(names(Mov, "truehd", 8, k48), ["pcm_s24le"]);
        assert_eq!(names(Mov, "dts", 6, k48), ["aac640k", "alac", "pcm_f32le"]);
        assert_eq!(names(Mov, "opus", 10, k48), ["pcm_f32le"]);
        assert_eq!(names(Mov, "ac3", 2, 0), ["aac256k", "alac", "pcm_f32le"]);
        // MKV: FLAC (up to 8 channels), else PCM.
        assert_eq!(names(Matroska, "pcm_bluray", 6, k48), ["flac", "pcm_s24le"]);
        assert_eq!(names(Matroska, "pcm_f32be", 2, k48), ["pcm_f32le"]);
        assert_eq!(names(Matroska, "pcm_s16le", 10, k48), ["copy", "pcm_s16le"]);
        assert_eq!(names(Matroska, "pcm_bluray", 10, k48), ["pcm_s24le"]);
        assert_eq!(
            names(Matroska, "ac3", 6, k48),
            ["copy", "flac", "pcm_s24le"]
        );
        assert_eq!(names(Matroska, "ac3", 0, 0), ["flac", "pcm_s24le"]);
    }

    /// Audio nothing in the container can carry is dropped with a reason
    /// that says what would keep it, not left out without a word.
    #[test]
    fn audio_no_format_can_carry_is_dropped_with_a_reason() {
        let json = r#"{"streams":[
          {"index":0,"codec_name":"h264","codec_type":"video","width":64,"height":48,"pix_fmt":"yuv420p","time_base":"1/1000"},
          {"index":1,"codec_name":"pcm_s24le","codec_type":"audio","channels":10,"sample_rate":"48000"}
        ],"format":{"format_name":"matroska,webm"}}"#;
        let c = card(json, "ten.mkv");
        let mp4 = plan_streams(&c, Container::Mp4);
        assert!(mp4.audio.is_empty());
        assert_eq!(mp4.dropped.len(), 1);
        let reason = &mp4.dropped[0].reason;
        assert!(
            reason.contains("10 channels") && reason.contains("choose MKV or MOV"),
            "{reason}"
        );
        for container in [Container::Matroska, Container::Mov] {
            let p = plan_streams(&c, container);
            assert_eq!(p.audio, [AudioPlan::Copy { index: 1 }], "{container:?}");
            assert!(p.dropped.is_empty(), "{container:?}");
        }
    }

    /// Floating-point PCM made AAC in MP4 is reported; lossless audio kept
    /// lossless, and lossy audio made AAC, are not.
    #[test]
    fn audio_made_lossy_is_noted() {
        let json = r#"{"streams":[
          {"index":0,"codec_name":"h264","codec_type":"video","width":64,"height":48,"pix_fmt":"yuv420p","time_base":"1/1000"},
          {"index":1,"codec_name":"pcm_f32le","codec_type":"audio","channels":2,"sample_rate":"48000"},
          {"index":2,"codec_name":"pcm_s24le","codec_type":"audio","channels":2,"sample_rate":"48000"},
          {"index":3,"codec_name":"dts","codec_type":"audio","channels":6,"sample_rate":"48000"}
        ],"format":{"format_name":"matroska,webm"}}"#;
        let c = card(json, "camera.mkv");
        let job = |container| EncodeJob {
            output: PathBuf::from("out"),
            container,
            encoder: VideoEncoder::new(Codec::H264, "libx264", Quality::High).unwrap(),
            color: OutputColor::for_output(&c.video.color, 48),
            width: 64,
            height: 48,
            time_base: Rational::new(1, 1000),
            frame_rate: None,
            sar: Rational::new(1, 1),
            streams: plan_streams(&c, container),
            overwrite: false,
            hdr: None,
        };
        let mut notes = Vec::new();
        audio_notes(&c, &job(Container::Mp4), &mut notes);
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert_eq!(notes[0].code, "audio_made_lossy");
        assert!(
            notes[0].message.contains("stream 1") && notes[0].message.contains("AAC at 256kb/s"),
            "{}",
            notes[0].message
        );
        for container in [Container::Matroska, Container::Mov] {
            let mut notes = Vec::new();
            audio_notes(&c, &job(container), &mut notes);
            assert!(notes.is_empty(), "{container:?}: {notes:?}");
        }
    }

    #[test]
    fn containers() {
        assert_eq!(
            Container::from_path(Path::new("a.MP4")),
            Some(Container::Mp4)
        );
        assert_eq!(
            Container::from_path(Path::new("a.mkv")),
            Some(Container::Matroska)
        );
        assert_eq!(Container::from_path(Path::new("a.avi")), None);
        assert!(!Container::Mp4.holds_video(Codec::ProRes));
        assert!(Container::Mov.holds_video(Codec::ProRes));
        assert!(!Container::Mov.holds_video(Codec::Ffv1));
        assert!(!Container::Mov.holds_video(Codec::Av1));
        assert!(Container::Mp4.holds_video(Codec::Av1));
        assert_eq!(Container::names_holding(Codec::Av1), "MKV or MP4");
        assert_eq!(Container::names_holding(Codec::ProRes), "MKV or MOV");
        assert_eq!(Container::names_holding(Codec::Hevc), "MKV, MP4 or MOV");
    }

    #[test]
    fn encoder_settings() {
        let e = VideoEncoder::new(Codec::Hevc, "libx265", Quality::High).unwrap();
        assert_eq!(e.pix_fmt, "yuv420p10le");
        assert!(e.args.contains(&"16".to_string()));
        assert!(VideoEncoder::new(Codec::Hevc, "hevc_vaapi", Quality::High).is_none());
        assert!(
            VideoEncoder::new(Codec::Ffv1, "ffv1", Quality::High)
                .unwrap()
                .rgb
        );
        for codec in [
            Codec::Hevc,
            Codec::H264,
            Codec::Av1,
            Codec::ProRes,
            Codec::Ffv1,
        ] {
            assert!(!codec.candidates().is_empty());
            // A candidate is an encoder Kinolift can drive: FFmpeg builds
            // list VAAPI encoders on machines without a VAAPI device, and
            // anything that walks the candidates would trip on them.
            for name in codec.candidates() {
                assert!(
                    VideoEncoder::new(codec, name, Quality::High).is_some(),
                    "{name}"
                );
                assert_eq!(Codec::of_encoder(name), Some(codec), "{name}");
            }
            for name in codec.not_driven() {
                assert!(
                    VideoEncoder::new(codec, name, Quality::High).is_none(),
                    "{name}"
                );
                assert_eq!(Codec::of_encoder(name), Some(codec), "{name}");
            }
        }
    }

    fn preset(e: &VideoEncoder) -> &str {
        let pos = e.args.iter().position(|a| a == "-preset").unwrap();
        &e.args[pos + 1]
    }

    #[test]
    fn presets_follow_the_quality_tier() {
        let x265 = |q| VideoEncoder::new(Codec::Hevc, "libx265", q).unwrap();
        assert_eq!(preset(&x265(Quality::Archival)), "slow");
        assert_eq!(preset(&x265(Quality::High)), "medium");
        assert_eq!(preset(&x265(Quality::Compact)), "medium");
        // x264 is cheap enough to spend the time at every tier.
        for q in [Quality::Archival, Quality::High, Quality::Compact] {
            let x264 = VideoEncoder::new(Codec::H264, "libx264", q).unwrap();
            assert_eq!(preset(&x264), "slow", "{q:?}");
        }
        let svt = |q| VideoEncoder::new(Codec::Av1, "libsvtav1", q).unwrap();
        assert_eq!(preset(&svt(Quality::Archival)), "4");
        assert_eq!(preset(&svt(Quality::High)), "5");
        assert_eq!(preset(&svt(Quality::Compact)), "7");
    }

    #[test]
    fn ffv1_slices_fit_the_frame() {
        let slices = |w, h| {
            VideoEncoder::new(Codec::Ffv1, "ffv1", Quality::High)
                .unwrap()
                .sized_for(w, h, None)
                .args
                .iter()
                .skip_while(|a| *a != "-slices")
                .nth(1)
                .cloned()
        };
        // Up to about 42 megapixels, 16 slices.
        assert_eq!(slices(1920, 1080).as_deref(), Some("16"));
        assert_eq!(slices(7680, 5480).as_deref(), Some("16"));
        // Beyond, more (FFV1 refuses 16 there).
        assert_eq!(slices(7680, 5488).as_deref(), Some("20"));
        assert_eq!(slices(11_520, 6_480).as_deref(), Some("30"));
        let n: u64 = slices(16_384, 16_384).unwrap().parse().unwrap();
        assert!((64..=256).contains(&n), "{n}");
        // Tiny frames: as many as fit, else FFV1's own choice.
        assert_eq!(slices(6, 6).as_deref(), Some("16"));
        assert_eq!(slices(3, 3), None);
    }

    #[test]
    fn videotoolbox_falls_back_to_a_bit_rate() {
        let vt = VideoEncoder::new(Codec::Hevc, "hevc_videotoolbox", Quality::High).unwrap();
        assert!(vt.args.contains(&"-q:v".to_string()));
        let fallback = vt.in_bitrate_mode().unwrap();
        assert!(!fallback.args.contains(&"-q:v".to_string()));
        let sized = fallback.sized_for(1920, 1080, Some(Rational::new(25, 1)));
        let value = |key: &str| {
            let pos = sized.args.iter().position(|a| a == key).unwrap();
            sized.args[pos + 1].parse::<u64>().unwrap()
        };
        // 1920 × 1080 × 25 × 0.08 bits per pixel.
        assert_eq!(value("-b:v"), 4_147_200);
        assert_eq!(value("-maxrate"), 6_220_800);
        assert_eq!(value("-bufsize"), 6_220_800);
        // Idempotent.
        assert_eq!(
            sized.sized_for(1920, 1080, Some(Rational::new(25, 1))),
            sized
        );
        assert!(
            VideoEncoder::new(Codec::Hevc, "libx265", Quality::High)
                .unwrap()
                .in_bitrate_mode()
                .is_none()
        );
    }

    #[test]
    fn hdr10_metadata_goes_into_encoder_params() {
        use crate::probe::MasteringDisplay;
        let hdr = HdrMetadata {
            mastering_display: Some(MasteringDisplay {
                green: (8500, 39850),
                blue: (6550, 2300),
                red: (35400, 14600),
                white_point: (15635, 16450),
                max_luminance: 10_000_000,
                min_luminance: 50,
            }),
            max_cll: Some(1000),
            max_fall: Some(400),
            dolby_vision: false,
        };
        let x265 = VideoEncoder::new(Codec::Hevc, "libx265", Quality::High)
            .unwrap()
            .with_hdr(&hdr);
        let params = &x265.args[x265.args.iter().position(|a| a == "-x265-params").unwrap() + 1];
        assert_eq!(
            params,
            "log-level=error:master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,50):max-cll=1000,400"
        );
        let svt = VideoEncoder::new(Codec::Av1, "libsvtav1", Quality::High)
            .unwrap()
            .with_hdr(&hdr);
        let params = &svt.args[svt.args.iter().position(|a| a == "-svtav1-params").unwrap() + 1];
        assert!(
            params.starts_with("tune=0:mastering-display=G(0.17000,0.79700)"),
            "{params}"
        );
        assert!(params.ends_with(":content-light=1000,400"), "{params}");
        let vt = VideoEncoder::new(Codec::Hevc, "hevc_videotoolbox", Quality::High).unwrap();
        assert!(!vt.carries_hdr_metadata());
        assert!(vt.is_hardware() && !x265.is_hardware());
        assert_eq!((vt.bit_depth(), x265.bit_depth()), (10, 10));
        let h264 = VideoEncoder::new(Codec::H264, "h264_videotoolbox", Quality::High).unwrap();
        assert_eq!(h264.bit_depth(), 8);
        assert_eq!(Codec::of_encoder("av1_nvenc"), Some(Codec::Av1));
        assert_eq!(Codec::of_encoder("mpeg4"), None);
        assert_eq!(vt.with_hdr(&hdr), vt);
    }

    #[test]
    fn partial_is_a_visible_sibling() {
        assert_eq!(
            partial_path(Path::new("/x/y/out.mp4")),
            PathBuf::from("/x/y/out.mp4.kinolift-partial")
        );
    }

    /// Two outputs whose names differ only in bytes that are not valid
    /// Unicode get two partial files, each named after its own output byte
    /// for byte.
    #[cfg(unix)]
    #[test]
    fn a_name_that_is_not_unicode_keeps_its_bytes() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;
        let a = Path::new("/x").join(OsStr::from_bytes(b"film\xff.mkv"));
        let b = Path::new("/x").join(OsStr::from_bytes(b"film\xfe.mkv"));
        assert_ne!(partial_path(&a), partial_path(&b));
        assert_eq!(
            partial_path(&a).file_name().unwrap().as_bytes(),
            b"film\xff.mkv.kinolift-partial"
        );
        assert_eq!(partial_path(&a).parent(), Some(Path::new("/x")));
    }

    #[test]
    fn timecodes_follow_the_frame_rate() {
        let r = |n, d| Some(Rational::new(n, d));
        assert_eq!(
            output_timecode("01:02:03:04", r(25, 1), r(25, 1)).as_deref(),
            Some("01:02:03:04")
        );
        // A measured average that snaps to the source rate keeps it.
        assert_eq!(
            output_timecode("01:02:03;04", r(30000, 1001), r(2_997_003, 100_000)).as_deref(),
            Some("01:02:03;04")
        );
        // Field-rate deinterlacing doubles the frame number.
        assert_eq!(
            output_timecode("10:00:00:12", r(25, 1), r(50, 1)).as_deref(),
            Some("10:00:00:24")
        );
        assert_eq!(
            output_timecode("10:00:00;29", r(30000, 1001), r(60000, 1001)).as_deref(),
            Some("10:00:00;58")
        );
        // Anything else has no faithful timecode.
        assert_eq!(output_timecode("01:02:03:04", r(25, 1), r(24, 1)), None);
        assert_eq!(output_timecode("01:02:03:04", None, r(25, 1)), None);
        assert_eq!(output_timecode("garbage", r(25, 1), r(25, 1)), None);
        assert_eq!(output_timecode("01:61:03:04", r(25, 1), r(25, 1)), None);
    }

    fn job_for(encoder: &str, width: u32, height: u32) -> EncodeJob {
        let codec = Codec::of_encoder(encoder).unwrap();
        EncodeJob {
            output: PathBuf::from("out.mkv"),
            container: Container::Matroska,
            encoder: VideoEncoder::new(codec, encoder, Quality::High).unwrap(),
            color: OutputColor {
                matrix: Matrix::Bt709,
                primaries: crate::color::Primaries::Bt709,
                transfer: crate::color::Transfer::Bt709,
                range: Range::Limited,
                chroma_location: crate::color::ChromaLocation::Left,
            },
            width,
            height,
            time_base: Rational::new(1, 25),
            frame_rate: Some(Rational::new(25, 1)),
            sar: Rational::new(1, 1),
            streams: StreamPlan {
                audio: Vec::new(),
                subtitles: Vec::new(),
                attachments: false,
                chapters: false,
                dropped: Vec::new(),
            },
            overwrite: false,
            hdr: None,
        }
    }

    fn rgb(width: usize, height: usize, f: impl Fn(usize, usize) -> [u16; 3]) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height * 6);
        for y in 0..height {
            for x in 0..width {
                for v in f(x, y) {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        out
    }

    fn pixel(frame: &[u8], width: usize, x: usize, y: usize) -> [u16; 3] {
        let at = (y * width + x) * 6;
        let v = |c: usize| u16::from_le_bytes([frame[at + 2 * c], frame[at + 2 * c + 1]]);
        [v(0), v(1), v(2)]
    }

    #[test]
    fn odd_sizes_repeat_the_last_column_and_row() {
        let job = job_for("libx264", 5, 3);
        assert_eq!(coded_size(&job), (6, 4));
        let shaping = Shaping::for_job(&job);
        assert!(
            shaping.dither.is_none(),
            "8-bit output is dithered by swscale"
        );
        let src = rgb(5, 3, |x, y| {
            #[allow(clippy::cast_possible_truncation, reason = "small test values")]
            let v = (1000 * (y * 5 + x)) as u16;
            [v, v + 1, v + 2]
        });
        let mut out = Vec::new();
        shaping.shape(&src, &mut out);
        assert_eq!(out.len(), 6 * 4 * 6);
        for y in 0..4 {
            for x in 0..6 {
                assert_eq!(
                    pixel(&out, 6, x, y),
                    pixel(&src, 5, x.min(4), y.min(2)),
                    "({x}, {y})"
                );
            }
        }
        // 4:2:2 only needs an even width; RGB and 4:4:4 need nothing.
        assert_eq!(coded_size(&job_for("prores_ks", 5, 3)), (6, 3));
        assert_eq!(coded_size(&job_for("ffv1", 5, 3)), (5, 3));
    }

    #[test]
    fn ten_bit_output_is_dithered_in_luma_only() {
        let job = job_for("libx265", 16, 16);
        let shaping = Shaping::for_job(&job);
        let table = shaping.dither.unwrap();
        // ±½ code value of 10-bit limited-range luma (65280/876 ≈ 74.5).
        let (min, max) = table
            .iter()
            .flatten()
            .fold((i32::MAX, i32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        assert!(
            (-37..=-36).contains(&min) && (36..=37).contains(&max),
            "{min} {max}"
        );
        let sum: i32 = table.iter().flatten().sum();
        assert!(sum.abs() <= 64, "the pattern is unbiased: {sum}");
        let src = rgb(16, 16, |_, _| [30_000, 20_000, 10_000]);
        let mut out = Vec::new();
        shaping.shape(&src, &mut out);
        for y in 0..16 {
            for x in 0..16 {
                let [r, g, b] = pixel(&out, 16, x, y);
                let off = table[y % 8][x % 8];
                // The same offset on every channel: chroma does not move.
                assert_eq!(
                    [i32::from(r), i32::from(g), i32::from(b)],
                    [30_000 + off, 20_000 + off, 10_000 + off]
                );
            }
        }
        // Deterministic: the same frame shapes to the same bytes.
        let mut again = Vec::new();
        shaping.shape(&src, &mut again);
        assert_eq!(out, again);
        // Clamped at the ends of the range.
        let extremes = rgb(16, 16, |_, _| [65_535, 0, 65_535]);
        shaping.shape(&extremes, &mut out);
        for y in 0..16 {
            for x in 0..16 {
                let off = table[y % 8][x % 8];
                #[allow(
                    clippy::cast_sign_loss,
                    clippy::cast_possible_truncation,
                    reason = "clamped to the u16 range on the same lines"
                )]
                let expected = [
                    (65_535 + off).min(65_535) as u16,
                    off.max(0) as u16,
                    (65_535 + off).min(65_535) as u16,
                ];
                assert_eq!(pixel(&out, 16, x, y), expected, "({x}, {y})");
            }
        }
        // Lossless RGB is never dithered.
        assert!(Shaping::for_job(&job_for("ffv1", 8, 8)).dither.is_none());
    }

    /// Only the 10-bit encoders measured to keep the pattern get it.
    #[test]
    fn only_encoders_that_keep_the_dither_get_it() {
        let enc = |name: &str, quality| {
            VideoEncoder::new(Codec::of_encoder(name).unwrap(), name, quality).unwrap()
        };
        for quality in [Quality::Archival, Quality::High, Quality::Compact] {
            assert!(enc("libx265", quality).dithers(), "{quality:?}");
            assert!(enc("prores_videotoolbox", quality).dithers(), "{quality:?}");
            for name in [
                "libsvtav1",
                "libaom-av1",
                "hevc_videotoolbox",
                "hevc_nvenc",
                "av1_qsv",
                "libx264",
                "h264_videotoolbox",
                "ffv1",
            ] {
                assert!(!enc(name, quality).dithers(), "{name} {quality:?}");
            }
        }
        assert!(enc("prores_ks", Quality::Archival).dithers());
        assert!(enc("prores_ks", Quality::High).dithers());
        assert!(!enc("prores_ks", Quality::Compact).dithers());
        // Lossless 10-bit Y'CbCr keeps every pattern exactly.
        let mut lossless = enc("ffv1", Quality::Archival);
        lossless.pix_fmt = "yuv422p10le".into();
        lossless.rgb = false;
        assert!(lossless.dithers());
        // The shaping follows the encoder.
        assert!(
            Shaping::for_job(&job_for("libsvtav1", 8, 8))
                .dither
                .is_none()
        );
        assert!(
            Shaping::for_job(&job_for("prores_ks", 8, 8))
                .dither
                .is_some()
        );
    }

    #[test]
    fn big_frames_shape_the_same_on_many_threads() {
        let job = job_for("prores_ks", 1921, 1081);
        let shaping = Shaping::for_job(&job);
        #[allow(
            clippy::cast_possible_truncation,
            reason = "every value of this 1921x1081 test pattern fits in u16"
        )]
        let src = rgb(1921, 1081, |x, y| {
            [(x * 17) as u16, (y * 31) as u16, ((x ^ y) * 7) as u16]
        });
        let mut threaded = Vec::new();
        shaping.shape(&src, &mut threaded);
        let mut single = vec![0u8; shaping.out_bytes()];
        shaping.shape_rows(&src, 0, &mut single);
        assert_eq!(threaded, single);
    }

    /// An encoder whose "FFmpeg" is the shell `script`, run with the
    /// partial file as `$1` and `extra` after it, writing `size`x`size`
    /// frames to `name` in `dir`. It checks a kept file with the installed
    /// ffprobe, if there is one.
    #[cfg(unix)]
    fn fake_encoder(
        dir: &Path,
        name: &str,
        script: &str,
        extra: &[&Path],
        size: u32,
    ) -> (Encoder, PathBuf, PathBuf) {
        let output = dir.join(name);
        let partial = partial_path(&output);
        let mut job = job_for("libx264", size, size);
        job.output.clone_from(&output);
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", script, "sh"])
            .arg(&partial)
            .args(extra)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let target = Target::Output {
            placement: Placement {
                output: output.clone(),
                overwrite: false,
                source: None,
            },
            partial: partial.clone(),
        };
        let mut enc =
            Encoder::start(cmd, &job, target, 0, Vec::new(), &EncodeOptions::default()).unwrap();
        enc.ffprobe = installed_tools().map(|t| t.ffprobe);
        (enc, output, partial)
    }

    #[cfg(unix)]
    fn installed_tools() -> Option<FfmpegTools> {
        let tools = FfmpegTools::locate(&crate::tools::LocateOptions::standard()).ok();
        if tools.is_none() {
            eprintln!("no FFmpeg: kept files are not checked");
        }
        tools
    }

    /// FFmpeg took every frame, then failed writing the end of the file (a
    /// full disk): the file is kept under a visible name, and the error
    /// says where it is and, as FFmpeg can still open it, how to rebuild
    /// its index.
    #[cfg(unix)]
    #[test]
    fn a_file_ffmpeg_fails_to_finish_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let (mut enc, output, partial) = fake_encoder(
            dir.path(),
            "film.mkv",
            r#"cat > "$1"; echo "Error writing trailer: No space left on device" >&2; exit 1"#,
            &[],
            16,
        );
        let frame = vec![0u8; enc.frame_bytes()];
        for pts in 0..3 {
            enc.write_frame(pts, &frame).unwrap();
        }
        let err = enc.finish().unwrap_err();
        assert_eq!(err.code(), "output_kept", "{err}");
        let message = err.to_string();
        let MediaError::OutputKept { kept, reason } = err else {
            unreachable!()
        };
        assert_eq!(kept, dir.path().join("film.kinolift-unfinished.mkv"));
        // Everything FFmpeg wrote is still there.
        let size = std::fs::metadata(&kept).unwrap().len();
        assert!(size > 3 * frame.len() as u64, "{size}");
        assert!(!partial.exists() && !output.exists());
        assert!(reason.contains("No space left on device"), "{reason}");
        assert!(reason.contains("after it was sent every frame"), "{reason}");
        assert!(reason.contains("-c copy"), "{reason}");
        assert!(
            message.contains("film.kinolift-unfinished.mkv"),
            "{message}"
        );
    }

    /// The output's disk fills partway: the error says so, names the
    /// output and how much was written, and the partial file is removed.
    #[cfg(unix)]
    #[test]
    fn a_full_disk_partway_is_named_with_what_was_written() {
        let dir = tempfile::tempdir().unwrap();
        let (mut enc, output, partial) = fake_encoder(
            dir.path(),
            "film.mkv",
            r#"head -c 70000 > "$1"; echo "[out#0/matroska @ 0x1] Error muxing a packet" >&2; echo "Error writing trailer: No space left on device" >&2; exit 228"#,
            &[],
            64,
        );
        let frame = vec![0u8; enc.frame_bytes()];
        let err = (0..1000)
            .find_map(|pts| enc.write_frame(pts, &frame).err())
            .expect("the encoder stops");
        assert_eq!(err.code(), "output_disk_full", "{err}");
        let MediaError::DiskFull {
            path: Some(path),
            written: Some(written),
            ..
        } = &err
        else {
            panic!("{err:?}")
        };
        assert_eq!(path, &output);
        assert_eq!(*written, 70_000);
        assert!(err.to_string().contains("written 70 kB"), "{err}");
        assert!(!partial.exists() && !output.exists());
    }

    /// FFmpeg failed before it wrote an MP4's index, which comes last:
    /// nothing opens what it wrote, so the error says the file cannot be
    /// played or repaired, instead of advising a remux that would fail.
    #[cfg(unix)]
    #[test]
    fn a_kept_file_ffmpeg_cannot_open_is_called_unrepairable() {
        let Some(tools) = installed_tools() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let whole = dir.path().join("whole.mp4");
        let mut cmd = tools.ffmpeg_command();
        cmd.args([
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x64:rate=25:duration=2",
        ])
        .args(["-c:v", "mpeg4", "-f", "mp4"])
        .arg(&whole);
        run_capture("ffmpeg", cmd, Duration::from_secs(60)).unwrap();
        assert!(std::fs::metadata(&whole).unwrap().len() > 8192);
        let (mut enc, output, partial) = fake_encoder(
            dir.path(),
            "film.mp4",
            r#"cat > /dev/null; head -c 4096 "$2" > "$1"; echo "Error writing trailer: No space left on device" >&2; exit 1"#,
            &[&whole],
            16,
        );
        let frame = vec![0u8; enc.frame_bytes()];
        for pts in 0..3 {
            enc.write_frame(pts, &frame).unwrap();
        }
        let err = enc.finish().unwrap_err();
        let MediaError::OutputKept { kept, reason } = err else {
            panic!("{err}")
        };
        assert_eq!(kept, dir.path().join("film.kinolift-unfinished.mp4"));
        assert!(kept.exists() && !partial.exists() && !output.exists());
        assert!(reason.contains("No space left on device"), "{reason}");
        assert!(reason.contains("cannot be played"), "{reason}");
        assert!(!reason.contains("-c copy"), "{reason}");
    }

    /// FFmpeg stopped before it had every frame: nothing complete exists,
    /// so the partial file goes and FFmpeg's own error is returned. The
    /// frames (384 KiB each) are larger than any pipe buffer, so the early
    /// exit shows when they are sent.
    #[cfg(unix)]
    #[test]
    fn a_file_ffmpeg_abandons_early_is_removed() {
        let dir = tempfile::tempdir().unwrap();
        let (mut enc, output, partial) = fake_encoder(
            dir.path(),
            "film.mkv",
            r#"head -c 10 > "$1"; echo "Invalid data found" >&2; exit 1"#,
            &[],
            256,
        );
        let frame = vec![0u8; enc.frame_bytes()];
        let mut failed = None;
        for pts in 0..3 {
            if let Err(e) = enc.write_frame(pts, &frame) {
                failed = Some(e);
                break;
            }
        }
        let err = match failed {
            Some(e) => {
                drop(enc);
                e
            }
            None => enc.finish().unwrap_err(),
        };
        assert_eq!(err.code(), "ffmpeg_failed", "{err}");
        assert!(err.to_string().contains("Invalid data found"), "{err}");
        assert!(!partial.exists() && !output.exists());
        assert!(!dir.path().join("film.kinolift-unfinished.mkv").exists());
    }

    /// The exclusive move leaves whatever is at the target as it is, and
    /// moves the file only to a free name.
    #[test]
    fn an_exclusive_move_replaces_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let from = dir.path().join("film.mkv.kinolift-partial");
        let to = dir.path().join("film.mkv");
        std::fs::write(&from, b"finished").unwrap();
        std::fs::write(&to, b"theirs").unwrap();
        let err = move_noclobber(&from, &to).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists, "{err}");
        assert_eq!(std::fs::read(&to).unwrap(), b"theirs");
        assert_eq!(std::fs::read(&from).unwrap(), b"finished");
        let folder = dir.path().join("folder");
        std::fs::create_dir(&folder).unwrap();
        let err = move_noclobber(&from, &folder).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists, "{err}");
        let free = dir.path().join("free.mkv");
        move_noclobber(&from, &free).unwrap();
        assert_eq!(std::fs::read(&free).unwrap(), b"finished");
        assert!(!from.exists(), "the old name is gone");
    }

    /// The exclusive rename alone, as on file systems without hard links.
    #[test]
    fn an_exclusive_rename_keeps_the_file_when_it_fails() {
        let dir = tempfile::tempdir().unwrap();
        let from = dir.path().join("a");
        let to = dir.path().join("b");
        std::fs::write(&from, b"finished").unwrap();
        std::fs::write(&to, b"theirs").unwrap();
        let err = rename_exclusive(&from, &to).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists, "{err}");
        assert_eq!(std::fs::read(&from).unwrap(), b"finished", "still there");
        assert_eq!(std::fs::read(&to).unwrap(), b"theirs");
        std::fs::remove_file(&to).unwrap();
        rename_exclusive(&from, &to).unwrap();
        assert_eq!(std::fs::read(&to).unwrap(), b"finished");
        assert!(!from.exists());
    }

    #[test]
    fn unfinished_files_get_a_visible_name_that_replaces_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("film.mkv");
        let partial = partial_path(&output);
        std::fs::write(&partial, b"one").unwrap();
        let kept = keep_unfinished(&partial, &output);
        assert_eq!(kept, dir.path().join("film.kinolift-unfinished.mkv"));
        assert_eq!(std::fs::read(&kept).unwrap(), b"one");
        assert!(!partial.exists());
        std::fs::write(&partial, b"two").unwrap();
        let kept = keep_unfinished(&partial, &output);
        assert_eq!(kept, dir.path().join("film.kinolift-unfinished-2.mkv"));
        assert_eq!(
            std::fs::read(dir.path().join("film.kinolift-unfinished.mkv")).unwrap(),
            b"one"
        );
    }

    fn args_of(cmd: &Command) -> Vec<String> {
        cmd.get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    /// Options FFmpeg 9 removed from its command line, which it refuses
    /// (`-top`, `-vsync`, ...), and `-thread_queue_size`, which it now
    /// refuses before an input.
    const REFUSED_BY_FFMPEG_9: [&str; 7] = [
        "-thread_queue_size",
        "-top",
        "-vsync",
        "-filter_script",
        "-filter_complex_script",
        "-qphist",
        "-adrift_threshold",
    ];

    #[test]
    fn encoder_commands_suit_every_supported_ffmpeg() {
        let codecs = [
            Codec::Hevc,
            Codec::H264,
            Codec::Av1,
            Codec::ProRes,
            Codec::Ffv1,
        ];
        let mut checked = 0;
        for codec in codecs {
            for &name in codec.candidates() {
                if VideoEncoder::new(codec, name, Quality::High).is_none() {
                    continue;
                }
                let job = job_for(name, 64, 64);
                let mut cmd = Command::new("ffmpeg");
                add_frames_input(&mut cmd);
                add_video_encoding(&mut cmd, &job, 3);
                add_output(&mut cmd, &job, &card(MKV, "film.mkv"), Path::new("out.mkv"));
                let args = args_of(&cmd);
                // The frames come in with no input option but their format.
                assert_eq!(args[..4], ["-f", "nut", "-i", "pipe:0"], "{name}");
                for arg in &args {
                    let option = arg.split(':').next().unwrap_or(arg);
                    assert!(
                        !REFUSED_BY_FFMPEG_9.contains(&option),
                        "{name}: {arg} in {args:?}"
                    );
                }
                checked += 1;
            }
        }
        assert!(checked >= 10, "only {checked} encoders checked");
    }

    #[test]
    fn only_mp4_delivery_files_move_the_index_to_the_front() {
        let source = card(MKV, "film.mkv");
        let flags = |encoder: &str, container: Container| {
            let mut job = job_for(encoder, 64, 64);
            job.container = container;
            let mut cmd = Command::new("ffmpeg");
            add_output(&mut cmd, &job, &source, Path::new("out"));
            let args = args_of(&cmd);
            args.iter()
                .position(|a| a == "-movflags")
                .map(|i| args[i + 1].clone())
        };
        assert_eq!(
            flags("libx264", Container::Mp4).as_deref(),
            Some("+faststart+write_colr")
        );
        assert_eq!(
            flags("libx265", Container::Mp4).as_deref(),
            Some("+faststart+write_colr")
        );
        // Archival files are not rewritten after the last frame, but keep
        // their colour atoms.
        assert_eq!(
            flags("libx265", Container::Mov).as_deref(),
            Some("+write_colr")
        );
        assert_eq!(
            flags("prores_ks", Container::Mov).as_deref(),
            Some("+write_colr")
        );
        assert_eq!(flags("libx265", Container::Matroska), None);
    }

    #[test]
    fn svt_av1_is_quiet_unless_the_user_asks() {
        let svt = VideoEncoder::new(Codec::Av1, "libsvtav1", Quality::High).unwrap();
        let mut cmd = Command::new("ffmpeg");
        quiet_encoder(&mut cmd, &svt);
        let level = cmd
            .get_envs()
            .find(|(k, _)| *k == "SVT_LOG")
            .and_then(|(_, v)| v.map(|v| v.to_string_lossy().into_owned()));
        if std::env::var_os("SVT_LOG").is_some() {
            // The user's own level is inherited untouched.
            assert_eq!(level, None);
        } else {
            assert_eq!(level.as_deref(), Some("2"));
        }
        let x265 = VideoEncoder::new(Codec::Hevc, "libx265", Quality::High).unwrap();
        let mut cmd = Command::new("ffmpeg");
        quiet_encoder(&mut cmd, &x265);
        assert_eq!(cmd.get_envs().count(), 0);
    }
}
