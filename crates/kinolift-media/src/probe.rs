//! The probe card: everything Kinolift needs to know about an input before
//! planning a job, and the findings the UI shows on import (interlacing,
//! HDR and Dolby Vision, rotation, anamorphic pixels, guessed colour,
//! transparency, streams that will need conversion).

use crate::CancelToken;
use crate::color::{self, ColorInfo, InferenceHints, RawColor};
use crate::error::{MediaError, Result};
use crate::process::run_capture_until;
use crate::tools::{FfmpegTools, PixelFormatInfo, input_arg};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// A rational number as FFmpeg prints it (`30000/1001`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rational {
    /// Numerator.
    pub num: i64,
    /// Denominator.
    pub den: i64,
}

impl Rational {
    /// Construct a rational.
    pub const fn new(num: i64, den: i64) -> Self {
        Self { num, den }
    }

    /// Parse `a/b` or `a:b`; `None` for `0/0`, `N/A` or garbage.
    pub fn parse(text: &str) -> Option<Self> {
        let (n, d) = text.split_once(['/', ':'])?;
        let num: i64 = n.trim().parse().ok()?;
        let den: i64 = d.trim().parse().ok()?;
        (den != 0 && num != 0).then_some(Self { num, den })
    }

    /// The value as a float.
    #[allow(
        clippy::cast_precision_loss,
        reason = "container time bases and rates are far below 2^53 in numerator and denominator, where f64 is exact"
    )]
    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

impl std::fmt::Display for Rational {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

/// Field order of the coded pictures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldOrder {
    /// Progressive frames.
    Progressive,
    /// Interlaced, top field first.
    Tff,
    /// Interlaced, bottom field first.
    Bff,
    /// Interlaced, top coded first, bottom displayed first.
    Tb,
    /// Interlaced, bottom coded first, top displayed first.
    Bt,
    /// Not signalled.
    Unknown,
}

impl FieldOrder {
    fn parse(text: Option<&str>) -> Self {
        match text {
            Some("progressive") => FieldOrder::Progressive,
            Some("tt") => FieldOrder::Tff,
            Some("bb") => FieldOrder::Bff,
            Some("tb") => FieldOrder::Tb,
            Some("bt") => FieldOrder::Bt,
            _ => FieldOrder::Unknown,
        }
    }

    /// Whether the stream says it is interlaced.
    pub fn is_interlaced(self) -> bool {
        matches!(
            self,
            FieldOrder::Tff | FieldOrder::Bff | FieldOrder::Tb | FieldOrder::Bt
        )
    }
}

/// HDR10 static metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct HdrMetadata {
    /// Mastering display colour volume (SMPTE ST 2086).
    pub mastering_display: Option<MasteringDisplay>,
    /// Maximum content light level (cd/m²).
    pub max_cll: Option<u32>,
    /// Maximum frame-average light level (cd/m²).
    pub max_fall: Option<u32>,
    /// Whether a Dolby Vision configuration or RPU is present.
    pub dolby_vision: bool,
}

/// A Dolby Vision stream's configuration, from its configuration record
/// (MP4, MKV, TS) or, for raw HEVC, from the RPU found on its frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct DolbyVision {
    /// Profile (`dv_profile`), when a configuration record says.
    pub profile: Option<u8>,
    /// Level (`dv_level`).
    pub level: Option<u8>,
    /// Base layer signal compatibility (`dv_bl_signal_compatibility_id`):
    /// 0 none (profiles 5 and 10.0), 1 HDR10, 2 SDR, 4 HLG, 6 Blu-ray HDR10.
    pub compatibility_id: Option<u8>,
    /// A base layer is present (`bl_present_flag`).
    pub base_layer: bool,
    /// An enhancement layer is present (`el_present_flag`, profile 7).
    pub enhancement_layer: bool,
    /// A configuration record was found (otherwise only RPUs were seen).
    pub configured: bool,
}

impl DolbyVision {
    /// Profile as Dolby writes it: `5`, `8.1`, `10.0`; `unknown` when only
    /// RPUs were seen.
    pub fn profile_name(&self) -> String {
        match (self.profile, self.compatibility_id) {
            (None, _) => "unknown".into(),
            (Some(p @ (8 | 10)), Some(c)) => format!("{p}.{c}"),
            (Some(p), _) => p.to_string(),
        }
    }

    /// What the base layer is without Dolby Vision processing: `None` when
    /// it cannot be shown at all (`IPTPQc2` in profiles 5 and 10.0).
    ///
    /// `tagged_transfer` is the stream's own transfer tag, used when there
    /// is no configuration record: a raw stream whose VUI says nothing is
    /// a profile 5 stream, which never signals a colour description.
    pub fn base_layer_kind(
        &self,
        tagged_transfer: Option<color::Transfer>,
    ) -> Option<&'static str> {
        if !self.configured {
            return match tagged_transfer {
                Some(color::Transfer::Pq) => Some("HDR10"),
                Some(color::Transfer::Hlg) => Some("HLG"),
                Some(_) => Some("SDR"),
                None => None,
            };
        }
        if !self.base_layer {
            return None;
        }
        match self.compatibility_id {
            Some(1 | 6) => Some("HDR10"),
            Some(2) => Some("SDR"),
            Some(4) => Some("HLG"),
            Some(0) => None,
            // Unknown ids: the base layer follows its own VUI.
            _ => match tagged_transfer {
                Some(color::Transfer::Pq) => Some("HDR10"),
                Some(color::Transfer::Hlg) => Some("HLG"),
                Some(_) => Some("SDR"),
                None => None,
            },
        }
    }
}

/// SMPTE ST 2086 mastering display colour volume, in the units HEVC and
/// AV1 carry: chromaticities in 1/50000, luminance in 1/10000 cd/m².
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MasteringDisplay {
    /// Green primary (x, y).
    pub green: (u32, u32),
    /// Blue primary (x, y).
    pub blue: (u32, u32),
    /// Red primary (x, y).
    pub red: (u32, u32),
    /// White point (x, y).
    pub white_point: (u32, u32),
    /// Maximum luminance.
    pub max_luminance: u32,
    /// Minimum luminance.
    pub min_luminance: u32,
}

impl MasteringDisplay {
    /// x265's `master-display` value.
    pub fn x265(&self) -> String {
        let p = |(x, y): (u32, u32)| format!("({x},{y})");
        format!(
            "G{}B{}R{}WP{}L({},{})",
            p(self.green),
            p(self.blue),
            p(self.red),
            p(self.white_point),
            self.max_luminance,
            self.min_luminance
        )
    }

    /// SVT-AV1's `mastering-display` value (CIE 1931 coordinates and cd/m²).
    pub fn svt_av1(&self) -> String {
        let p = |(x, y): (u32, u32)| {
            format!(
                "({:.5},{:.5})",
                f64::from(x) / 50_000.0,
                f64::from(y) / 50_000.0
            )
        };
        format!(
            "G{}B{}R{}WP{}L({:.4},{:.4})",
            p(self.green),
            p(self.blue),
            p(self.red),
            p(self.white_point),
            f64::from(self.max_luminance) / 10_000.0,
            f64::from(self.min_luminance) / 10_000.0
        )
    }
}

/// The primary video stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoInfo {
    /// Absolute stream index in the container.
    pub index: u32,
    /// Codec name (`h264`, `mpeg2video`, ...).
    pub codec: String,
    /// Codec profile, if any.
    pub profile: Option<String>,
    /// Pixel format (`yuv420p`, `yuv420p10le`, ...).
    pub pix_fmt: String,
    /// Bits per sample.
    pub bit_depth: u8,
    /// Width in stored pixels (before SAR or rotation).
    pub width: u32,
    /// Height in stored pixels.
    pub height: u32,
    /// Sample (pixel) aspect ratio; 1/1 for square pixels.
    pub sar: Rational,
    /// Display aspect ratio of the whole frame.
    pub dar: Rational,
    /// Nominal frame rate (`r_frame_rate`).
    pub frame_rate: Option<Rational>,
    /// Average frame rate over the stream.
    pub avg_frame_rate: Option<Rational>,
    /// Stream time base; source timestamps are in these units.
    pub time_base: Rational,
    /// Frame count from the container, when it states one (often missing or
    /// wrong; the analysis pass counts exactly).
    pub frames_hint: Option<u64>,
    /// Duration in seconds, when known: the stream's own, or its Matroska
    /// `DURATION` tag. Not the container's, which covers every stream.
    pub duration_s: Option<f64>,
    /// First timestamp, in `time_base` units.
    pub start_pts: Option<i64>,
    /// Signalled field order.
    pub field_order: FieldOrder,
    /// Display rotation in degrees counter-clockwise (FFmpeg convention),
    /// one of 0, 90, 180, -90.
    pub rotation_ccw: i32,
    /// How stored frames are turned to appear as intended.
    pub orientation: Orientation,
    /// Colour description, with provenance.
    pub color: ColorInfo,
    /// HDR metadata, if the stream is HDR or carries any.
    pub hdr: Option<HdrMetadata>,
    /// Stream language tag.
    pub language: Option<String>,
    /// Stream title tag.
    pub title: Option<String>,
    /// Dolby Vision configuration, when the stream carries Dolby Vision.
    #[serde(default)]
    pub dolby_vision: Option<DolbyVision>,
    /// Frames carry HDR10+ (SMPTE ST 2094-40) dynamic metadata.
    #[serde(default)]
    pub hdr10_plus: bool,
    /// The stream carries an alpha (transparency) channel.
    #[serde(default)]
    pub alpha: bool,
    /// Video streams that could have been chosen (not cover art or
    /// thumbnails), this one included.
    #[serde(default = "one")]
    pub candidates: u32,
}

fn one() -> u32 {
    1
}

/// The transform that turns stored frames upright, derived from the
/// stream's display matrix exactly as FFmpeg's own autorotation does.
///
/// Kinolift applies it while decoding (after deinterlacing, which needs the
/// stored field structure) so that restoration models see the picture the
/// right way up, and writes the result upright with no rotation flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Orientation {
    /// Stored as displayed.
    #[default]
    Upright,
    /// Turn 90° clockwise.
    Clockwise,
    /// Turn 90° counter-clockwise.
    CounterClockwise,
    /// Turn 90° clockwise and mirror vertically.
    ClockwiseFlip,
    /// Turn 90° counter-clockwise and mirror vertically.
    CounterClockwiseFlip,
    /// Turn 180°.
    HalfTurn,
    /// Mirror left to right.
    MirrorHorizontal,
    /// Mirror top to bottom.
    MirrorVertical,
    /// A rotation that is not a multiple of 90°; left as stored.
    Unsupported,
}

impl Orientation {
    /// FFmpeg filter that applies the transform, if one is needed.
    pub fn filter(self) -> Option<&'static str> {
        match self {
            Orientation::Upright | Orientation::Unsupported => None,
            Orientation::Clockwise => Some("transpose=clock"),
            Orientation::CounterClockwise => Some("transpose=cclock"),
            Orientation::ClockwiseFlip => Some("transpose=clock_flip"),
            Orientation::CounterClockwiseFlip => Some("transpose=cclock_flip"),
            Orientation::HalfTurn => Some("hflip,vflip"),
            Orientation::MirrorHorizontal => Some("hflip"),
            Orientation::MirrorVertical => Some("vflip"),
        }
    }

    /// Whether width and height trade places.
    pub fn swaps_dimensions(self) -> bool {
        matches!(
            self,
            Orientation::Clockwise
                | Orientation::CounterClockwise
                | Orientation::ClockwiseFlip
                | Orientation::CounterClockwiseFlip
        )
    }

    /// Derive from a display matrix (16.16 fixed point, row-major), with
    /// the same decisions as FFmpeg's `ffmpeg_filter.c`.
    pub fn from_matrix(m: &[i32; 9]) -> Self {
        let fp = |v: i32| f64::from(v) / 65536.0;
        let scale0 = fp(m[0]).hypot(fp(m[3]));
        let scale1 = fp(m[1]).hypot(fp(m[4]));
        if scale0 == 0.0 || scale1 == 0.0 {
            return Orientation::Unsupported;
        }
        // av_display_rotation_get() is the negated atan2; FFmpeg negates
        // again and normalises to [0, 360).
        let rotation_get = -(fp(m[1]) / scale1).atan2(fp(m[0]) / scale0).to_degrees();
        let mut theta = -rotation_get.round();
        theta -= 360.0 * (theta / 360.0 + 0.9 / 360.0).floor();
        if (theta - 90.0).abs() < 1.0 {
            if m[3] > 0 {
                Orientation::CounterClockwiseFlip
            } else {
                Orientation::Clockwise
            }
        } else if (theta - 180.0).abs() < 1.0 {
            match (m[0] < 0, m[4] < 0) {
                (true, true) => Orientation::HalfTurn,
                (true, false) => Orientation::MirrorHorizontal,
                (false, true) => Orientation::MirrorVertical,
                (false, false) => Orientation::Upright,
            }
        } else if (theta - 270.0).abs() < 1.0 {
            if m[3] < 0 {
                Orientation::ClockwiseFlip
            } else {
                Orientation::CounterClockwise
            }
        } else if theta.abs() < 1.0 || (theta - 360.0).abs() < 1.0 {
            if m[4] < 0 {
                Orientation::MirrorVertical
            } else {
                Orientation::Upright
            }
        } else {
            Orientation::Unsupported
        }
    }

    /// From a plain counter-clockwise rotation, when no matrix is readable.
    pub fn from_rotation_ccw(deg: i32) -> Self {
        match deg.rem_euclid(360) {
            0 => Orientation::Upright,
            90 => Orientation::CounterClockwise,
            180 => Orientation::HalfTurn,
            270 => Orientation::Clockwise,
            _ => Orientation::Unsupported,
        }
    }
}

/// Parse ffprobe's printed display matrix (three lines of three integers,
/// each prefixed by an offset and a colon).
fn parse_display_matrix(text: &str) -> Option<[i32; 9]> {
    let values: Vec<i32> = text
        .lines()
        .filter_map(|l| l.split_once(':').map(|(_, rest)| rest))
        .flat_map(str::split_whitespace)
        .map(str::parse::<i32>)
        .collect::<std::result::Result<_, _>>()
        .ok()?;
    values.try_into().ok()
}

fn orientation_of(side_data: &[serde_json::Value]) -> Orientation {
    let Some(sd) = side_data
        .iter()
        .find(|sd| side_type(sd).eq_ignore_ascii_case("Display Matrix"))
    else {
        return Orientation::Upright;
    };
    if let Some(m) = sd
        .get("displaymatrix")
        .and_then(serde_json::Value::as_str)
        .and_then(parse_display_matrix)
    {
        return Orientation::from_matrix(&m);
    }
    sd.get("rotation")
        .and_then(serde_json::Value::as_f64)
        .map_or(Orientation::Upright, |r| {
            Orientation::from_rotation_ccw(normalise_rotation(r))
        })
}

impl VideoInfo {
    /// Nominal frames per second, preferring the average rate.
    pub fn fps(&self) -> Option<f64> {
        self.avg_frame_rate
            .or(self.frame_rate)
            .map(Rational::as_f64)
    }

    /// Whether pixels are not square.
    pub fn is_anamorphic(&self) -> bool {
        self.sar.num != self.sar.den
    }
}

/// An audio stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioInfo {
    /// Absolute stream index.
    pub index: u32,
    /// Codec name.
    pub codec: String,
    /// Channel count; `None` when the probe did not find it out (see
    /// [`AudioInfo::sample_rate`]).
    pub channels: Option<u32>,
    /// Channel layout name.
    pub layout: Option<String>,
    /// Sample rate in Hz; `None` when the probe did not find it out.
    ///
    /// ffprobe reports 0 for both when a stream's first packet lies past
    /// the stretch of the file it reads before it answers (late audio in
    /// MPEG-TS and program streams). The probe reports `None` then, never
    /// 0. Copying such a stream fails ("sample rate not set"), since the
    /// encoder opens the source the same way and knows no more; a
    /// conversion works, as the decoder finds both in the stream itself.
    pub sample_rate: Option<u32>,
    /// Language tag.
    pub language: Option<String>,
    /// Title tag.
    pub title: Option<String>,
    /// Marked as default.
    pub default: bool,
}

/// A subtitle stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubtitleInfo {
    /// Absolute stream index.
    pub index: u32,
    /// Codec name.
    pub codec: String,
    /// Whether the subtitles are images (PGS, DVD, DVB) rather than text.
    pub bitmap: bool,
    /// Language tag.
    pub language: Option<String>,
    /// Title tag.
    pub title: Option<String>,
    /// Marked as default.
    pub default: bool,
    /// Marked as forced.
    pub forced: bool,
}

/// Any other stream (attachments, data, timecode, cover art, extra video).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OtherStreamInfo {
    /// Absolute stream index.
    pub index: u32,
    /// Stream type (`video`, `data`, `attachment`).
    pub kind: String,
    /// Codec or tag name.
    pub codec: String,
    /// Whether it is cover art.
    pub attached_pic: bool,
}

/// A chapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChapterInfo {
    /// Start in seconds.
    pub start_s: f64,
    /// End in seconds.
    pub end_s: f64,
    /// Title tag.
    pub title: Option<String>,
}

/// Container facts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContainerInfo {
    /// Demuxer names (`mov,mp4,m4a,3gp,3g2,mj2`, `matroska,webm`, ...).
    pub format: String,
    /// Human name.
    pub long_name: Option<String>,
    /// Duration in seconds.
    pub duration_s: Option<f64>,
    /// Start time in seconds.
    pub start_time_s: Option<f64>,
    /// Overall bit rate.
    pub bit_rate: Option<u64>,
    /// Container tags.
    pub tags: BTreeMap<String, String>,
}

/// How much a finding matters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// Good to know; handled automatically.
    Info,
    /// Handled automatically, but changes what the user gets.
    Notice,
    /// Needs the user's attention.
    Warning,
}

/// Something about the input that changes how it is processed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Finding {
    /// Stable code (the UI keys icons and help pages on it).
    pub code: String,
    /// How much it matters.
    pub severity: Severity,
    /// One sentence for humans.
    pub message: String,
}

impl Finding {
    pub(crate) fn new(code: &str, severity: Severity, message: impl Into<String>) -> Self {
        Self {
            code: code.to_string(),
            severity,
            message: message.into(),
        }
    }
}

/// Everything known about an input before analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeCard {
    /// The probed file.
    pub path: PathBuf,
    /// File size in bytes.
    pub size_bytes: u64,
    /// Container facts.
    pub container: ContainerInfo,
    /// The primary video stream.
    pub video: VideoInfo,
    /// Audio streams, in container order.
    pub audio: Vec<AudioInfo>,
    /// Subtitle streams, in container order.
    pub subtitles: Vec<SubtitleInfo>,
    /// Everything else.
    pub others: Vec<OtherStreamInfo>,
    /// Chapters.
    pub chapters: Vec<ChapterInfo>,
    /// Findings for the UI.
    pub findings: Vec<Finding>,
}

impl ProbeCard {
    /// Refuse sources whose pictures Kinolift cannot convert faithfully,
    /// before any work is done on them: Dolby Vision without a base layer
    /// that can be shown on its own, and colour matrices FFmpeg's scaler
    /// cannot convert. Analysis and scene detection call this first.
    ///
    /// # Errors
    ///
    /// `dolby_vision_no_base_layer` or `unsupported_color_matrix`.
    pub fn check_supported(&self) -> Result<()> {
        let v = &self.video;
        if let Some(dv) = &v.dolby_vision
            && dv.base_layer_kind(tagged_transfer(&v.color)).is_none()
        {
            return Err(MediaError::DolbyVisionNoBaseLayer {
                profile: dv.profile_name(),
            });
        }
        if !v.color.matrix.value.is_convertible() {
            return Err(MediaError::UnsupportedColorMatrix {
                matrix: v.color.matrix.value.ffmpeg_name().to_string(),
            });
        }
        Ok(())
    }
}

/// The transfer the stream signals itself, `None` when it was inferred.
fn tagged_transfer(c: &ColorInfo) -> Option<color::Transfer> {
    (c.transfer.source != color::Provenance::Inferred).then_some(c.transfer.value)
}

/// Looks up FFmpeg's description of a pixel format by name.
type PixelLookup<'a> = &'a dyn Fn(&str) -> Option<PixelFormatInfo>;

/// Options for [`probe_with`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ProbeOptions {
    /// Restore this stream (absolute index) instead of the one Kinolift
    /// would choose.
    pub video_stream: Option<u32>,
}

// ---- ffprobe JSON -------------------------------------------------------

#[derive(Debug, Deserialize)]
struct FfProbe {
    #[serde(default)]
    streams: Vec<FfStream>,
    format: Option<FfFormat>,
    #[serde(default)]
    chapters: Vec<FfChapter>,
}

#[derive(Debug, Deserialize)]
struct FfFrames {
    #[serde(default)]
    frames: Vec<FfFrame>,
}

#[derive(Debug, Default, Deserialize)]
struct FfStream {
    index: u32,
    codec_type: Option<String>,
    codec_name: Option<String>,
    codec_tag_string: Option<String>,
    profile: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    sample_aspect_ratio: Option<String>,
    display_aspect_ratio: Option<String>,
    pix_fmt: Option<String>,
    color_range: Option<String>,
    color_space: Option<String>,
    color_transfer: Option<String>,
    color_primaries: Option<String>,
    chroma_location: Option<String>,
    field_order: Option<String>,
    r_frame_rate: Option<String>,
    avg_frame_rate: Option<String>,
    time_base: Option<String>,
    start_pts: Option<i64>,
    start_time: Option<String>,
    duration: Option<String>,
    nb_frames: Option<String>,
    bits_per_raw_sample: Option<String>,
    sample_rate: Option<String>,
    channels: Option<u32>,
    channel_layout: Option<String>,
    #[serde(default)]
    disposition: BTreeMap<String, i64>,
    #[serde(default)]
    tags: BTreeMap<String, String>,
    #[serde(default)]
    side_data_list: Vec<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct FfFormat {
    format_name: Option<String>,
    format_long_name: Option<String>,
    duration: Option<String>,
    start_time: Option<String>,
    size: Option<String>,
    bit_rate: Option<String>,
    #[serde(default)]
    tags: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct FfChapter {
    start_time: Option<String>,
    end_time: Option<String>,
    #[serde(default)]
    tags: BTreeMap<String, String>,
}

#[derive(Debug, Default, Deserialize)]
struct FfFrame {
    chroma_location: Option<String>,
    color_range: Option<String>,
    color_space: Option<String>,
    color_primaries: Option<String>,
    color_transfer: Option<String>,
    #[serde(default)]
    side_data_list: Vec<serde_json::Value>,
}

fn known(v: Option<&String>) -> Option<String> {
    v.filter(|s| !s.is_empty() && *s != "unknown" && *s != "N/A" && *s != "reserved")
        .cloned()
}

fn num<T: std::str::FromStr>(v: Option<&String>) -> Option<T> {
    v.and_then(|s| s.trim().parse().ok())
}

fn tag(tags: &BTreeMap<String, String>, key: &str) -> Option<String> {
    tags.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.clone())
}

/// A stream's duration in seconds: the one the container states for it,
/// else the `DURATION` statistics tag Matroska and `WebM` muxers write for
/// each stream (`DURATION-eng` when the tag carries a language), which
/// ffprobe shows in place of a stream duration.
fn stream_duration(duration: Option<&String>, tags: &BTreeMap<String, String>) -> Option<f64> {
    let stated = num::<f64>(duration).filter(|d| d.is_finite() && *d >= 0.0);
    stated.or_else(|| {
        tags.iter()
            .filter(|(key, _)| is_duration_tag(key))
            .find_map(|(_, value)| parse_clock(value))
    })
}

/// Whether the lengths a Matroska file states are where it ends rather
/// than how long it lasts: FFmpeg's Matroska muxer (writing app `Lavf…`)
/// writes the end timestamp of each stream as its `DURATION` tag and of
/// the whole file as the segment's duration, which only equal the lengths
/// when the timestamps start at 0 (a file made with `-output_ts_offset` or
/// `-copyts` starts later).
fn ends_are_timestamps(format: &FfFormat) -> bool {
    format
        .format_name
        .as_deref()
        .is_some_and(|name| name.split(',').any(|n| n == "matroska"))
        && tag(&format.tags, "encoder").is_some_and(|writer| writer.starts_with("Lavf"))
}

/// How long something that ends at `end` seconds lasts when it starts at
/// `start` (no less than 0); `end` itself when the start is unknown or not
/// positive.
fn since_start(end: f64, start: Option<f64>) -> f64 {
    match start {
        Some(start) if start.is_finite() && start > 0.0 => (end - start).max(0.0),
        _ => end,
    }
}

/// `DURATION`, or `DURATION-` and a language code, in any case.
fn is_duration_tag(key: &str) -> bool {
    let Some(prefix) = key.get(..8) else {
        return false;
    };
    if !prefix.eq_ignore_ascii_case("duration") {
        return false;
    }
    match &key[8..] {
        "" => true,
        rest => rest.strip_prefix('-').is_some_and(|language| {
            !language.is_empty() && language.chars().all(|c| c.is_ascii_alphabetic())
        }),
    }
}

/// Seconds from a clock time, `HH:MM:SS` with an optional fraction
/// (`00:23:40.003000000`), as Matroska's `DURATION` tag holds it.
fn parse_clock(text: &str) -> Option<f64> {
    let mut parts = text.trim().split(':');
    let (hours, minutes, seconds) = (parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() {
        return None;
    }
    let digits = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
    let (whole, fraction) = seconds.split_once('.').unwrap_or((seconds, "0"));
    if !digits(hours) || !digits(minutes) || !digits(whole) || !digits(fraction) {
        return None;
    }
    let hours: f64 = hours.parse().ok()?;
    let minutes: f64 = minutes.parse().ok()?;
    let seconds: f64 = seconds.parse().ok()?;
    (minutes < 60.0 && seconds < 60.0).then_some(hours * 3600.0 + minutes * 60.0 + seconds)
}

fn flag(disposition: &BTreeMap<String, i64>, key: &str) -> bool {
    disposition.get(key).copied().unwrap_or(0) != 0
}

/// Bits per sample: the coded depth (`bits_per_raw_sample`) when the
/// stream states it, else FFmpeg's own descriptor of the pixel format, else
/// a reading of the format's name.
fn bit_depth(raw: Option<&String>, pix_fmt: &str, descriptor: Option<PixelFormatInfo>) -> u8 {
    if let Some(b) = num::<u8>(raw).filter(|b| (1..=32).contains(b)) {
        return b;
    }
    if let Some(d) = descriptor.filter(|d| d.bit_depth > 0) {
        return d.bit_depth;
    }
    bit_depth_from_name(pix_fmt)
}

/// Bit depth from a pixel format's name, for when FFmpeg's descriptor table
/// is unavailable. The number in a name is not always a depth: `nv12` is
/// 8-bit, `y210` 10-bit, `rgba64` 16-bit, `gbrpf32` 32-bit float.
fn bit_depth_from_name(pix_fmt: &str) -> u8 {
    let base = pix_fmt.trim_end_matches("le").trim_end_matches("be");
    let digits: String = base
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let n: u32 = digits.parse().unwrap_or(0);
    let stem = &base[..base.len() - digits.len()];
    match stem {
        // Semi-planar 8-bit families: the number names the layout.
        "nv" if n != 20 => 8,
        "nv" => 10,
        // p010/p210/p410, y210/y212, the last two digits are the depth.
        "p" | "y" | "v" => u8::try_from(n % 100).unwrap_or(8).clamp(8, 16),
        "xv" => match n {
            30 => 10,
            36 => 12,
            48 => 16,
            _ => 8,
        },
        // Floating point: the number is the sample size.
        s if s.ends_with('f') => u8::try_from(n).unwrap_or(32),
        // Packed formats named by bits per pixel.
        "rgb" | "bgr" if n == 48 => 16,
        "rgba" | "bgra" | "ayuv" if n == 64 => 16,
        "ya" if n == 16 => 16,
        _ => u8::try_from(n)
            .ok()
            .filter(|b| (9..=16).contains(b))
            .unwrap_or(8),
    }
}

/// Normalise any rotation to one of 0, 90, 180, -90 (counter-clockwise).
fn normalise_rotation(deg: f64) -> i32 {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a quarter-turn count from a rotation in degrees is small"
    )]
    let r = ((deg / 90.0).round() as i64).rem_euclid(4);
    match r {
        1 => 90,
        2 => 180,
        3 => -90,
        _ => 0,
    }
}

fn rotation_of(side_data: &[serde_json::Value]) -> i32 {
    side_data
        .iter()
        .filter(|sd| {
            sd.get("side_data_type")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|t| t.eq_ignore_ascii_case("Display Matrix"))
        })
        .find_map(|sd| sd.get("rotation").and_then(serde_json::Value::as_f64))
        .map_or(0, normalise_rotation)
}

fn side_type(sd: &serde_json::Value) -> &str {
    sd.get("side_data_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
}

fn json_str(v: &serde_json::Value, key: &str) -> Option<String> {
    match v.get(key)? {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// Scale an ffprobe rational string (`"34000/50000"`) to integer units.
fn scaled(v: &serde_json::Value, key: &str, unit: i64) -> Option<i64> {
    let text = json_str(v, key)?;
    let r =
        Rational::parse(&text).or_else(|| text.parse::<i64>().ok().map(|n| Rational::new(n, 1)))?;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "HDR metadata values scaled to their units are small; an out-of-range value saturates"
    )]
    let out = (r.as_f64() * f64::from(u32::try_from(unit).ok()?)).round() as i64;
    Some(out)
}

fn hdr_from(side_data: &[serde_json::Value], hdr: &mut HdrMetadata) {
    for sd in side_data {
        let kind = side_type(sd).to_ascii_lowercase();
        if kind.contains("mastering display") {
            let unit =
                |k: &str, scale: i64| scaled(sd, k, scale).and_then(|v| u32::try_from(v).ok());
            let xy = |name: &str| {
                Some((
                    unit(&format!("{name}_x"), 50_000)?,
                    unit(&format!("{name}_y"), 50_000)?,
                ))
            };
            if let (
                Some(green),
                Some(blue),
                Some(red),
                Some(white_point),
                Some(max_luminance),
                Some(min_luminance),
            ) = (
                xy("green"),
                xy("blue"),
                xy("red"),
                xy("white_point"),
                unit("max_luminance", 10_000),
                unit("min_luminance", 10_000),
            ) {
                hdr.mastering_display = Some(MasteringDisplay {
                    green,
                    blue,
                    red,
                    white_point,
                    max_luminance,
                    min_luminance,
                });
            }
        } else if kind.contains("content light level") {
            hdr.max_cll = json_str(sd, "max_content").and_then(|s| s.parse().ok());
            hdr.max_fall = json_str(sd, "max_average").and_then(|s| s.parse().ok());
        } else if kind.contains("dovi") || kind.contains("dolby vision") {
            hdr.dolby_vision = true;
        }
    }
}

/// Dolby Vision configuration from stream side data (the configuration
/// record), or from frame side data (an RPU) when there is no record.
fn dolby_vision_from(
    stream: &[serde_json::Value],
    frames: &[&serde_json::Value],
) -> Option<DolbyVision> {
    let small =
        |sd: &serde_json::Value, key: &str| json_str(sd, key).and_then(|v| v.parse::<u8>().ok());
    if let Some(sd) = stream.iter().find(|sd| {
        side_type(sd)
            .to_ascii_lowercase()
            .contains("dovi configuration")
    }) {
        return Some(DolbyVision {
            profile: small(sd, "dv_profile"),
            level: small(sd, "dv_level"),
            compatibility_id: small(sd, "dv_bl_signal_compatibility_id"),
            // Absent flags in hand-written fixtures mean the usual case.
            base_layer: small(sd, "bl_present_flag").is_none_or(|f| f != 0),
            enhancement_layer: small(sd, "el_present_flag").is_some_and(|f| f != 0),
            configured: true,
        });
    }
    let rpu = stream.iter().chain(frames.iter().copied()).any(|sd| {
        let kind = side_type(sd).to_ascii_lowercase();
        kind.contains("dovi") || kind.contains("dolby vision")
    });
    rpu.then(|| DolbyVision {
        base_layer: true,
        ..DolbyVision::default()
    })
}

/// Whether any frame carries HDR10+ (SMPTE ST 2094-40) dynamic metadata.
fn has_hdr10_plus(side_data: &[&serde_json::Value]) -> bool {
    side_data.iter().any(|sd| {
        let kind = side_type(sd).to_ascii_lowercase();
        kind.contains("2094-40") || kind.contains("hdr10+")
    })
}

fn is_bitmap_subtitle(codec: &str) -> bool {
    matches!(
        codec,
        "hdmv_pgs_subtitle" | "dvd_subtitle" | "dvb_subtitle" | "xsub" | "dvb_teletext"
    )
}

/// The primary video stream's description. `frames` are the probed frames
/// in decoding order (colour from the first, side data from any);
/// `descriptor` looks up FFmpeg's pixel format table.
fn video_info(
    primary: &FfStream,
    frames: &[FfFrame],
    descriptor: Option<PixelLookup<'_>>,
) -> VideoInfo {
    let default_frame = FfFrame::default();
    let first_frame = frames.first().unwrap_or(&default_frame);
    let frame_side_data: Vec<&serde_json::Value> = frames
        .iter()
        .flat_map(|f| f.side_data_list.iter())
        .collect();
    let pix_fmt = primary.pix_fmt.clone().unwrap_or_else(|| "unknown".into());
    let width = primary.width.unwrap_or(0);
    let height = primary.height.unwrap_or(0);
    let frame_rate = primary.r_frame_rate.as_deref().and_then(Rational::parse);
    let avg_frame_rate = primary.avg_frame_rate.as_deref().and_then(Rational::parse);
    let sar = primary
        .sample_aspect_ratio
        .as_deref()
        .and_then(Rational::parse)
        .unwrap_or(Rational::new(1, 1));
    let dar = primary
        .display_aspect_ratio
        .as_deref()
        .and_then(Rational::parse)
        .unwrap_or(Rational::new(
            i64::from(width) * sar.num,
            i64::from(height.max(1)) * sar.den,
        ));
    let raw = RawColor {
        stream_matrix: known(primary.color_space.as_ref()),
        stream_primaries: known(primary.color_primaries.as_ref()),
        stream_transfer: known(primary.color_transfer.as_ref()),
        stream_range: known(primary.color_range.as_ref()),
        frame_matrix: known(first_frame.color_space.as_ref()),
        frame_primaries: known(first_frame.color_primaries.as_ref()),
        frame_transfer: known(first_frame.color_transfer.as_ref()),
        frame_range: known(first_frame.color_range.as_ref()),
        stream_chroma_location: known(primary.chroma_location.as_ref()),
        frame_chroma_location: known(first_frame.chroma_location.as_ref()),
    };
    let fps_hint = avg_frame_rate.or(frame_rate).map(Rational::as_f64);
    let color = color::resolve(
        &raw,
        InferenceHints {
            width,
            height,
            codec: primary.codec_name.as_deref().unwrap_or(""),
            fps: fps_hint,
            pix_fmt: &pix_fmt,
        },
    );

    let hdr = stream_hdr(primary, frames, &color);
    let dolby_vision = dolby_vision_from(&primary.side_data_list, &frame_side_data);
    let pixel = descriptor.and_then(|lookup| lookup(&pix_fmt));
    let alpha = has_alpha(primary, &pix_fmt, pixel);

    let rotation_ccw = rotation_of(&primary.side_data_list);
    VideoInfo {
        index: primary.index,
        codec: primary
            .codec_name
            .clone()
            .unwrap_or_else(|| "unknown".into()),
        profile: primary.profile.clone(),
        bit_depth: bit_depth(primary.bits_per_raw_sample.as_ref(), &pix_fmt, pixel),
        pix_fmt,
        width,
        height,
        sar,
        dar,
        frame_rate,
        avg_frame_rate,
        time_base: primary
            .time_base
            .as_deref()
            .and_then(Rational::parse)
            .unwrap_or(Rational::new(1, 90_000)),
        frames_hint: num(primary.nb_frames.as_ref()),
        duration_s: stream_duration(primary.duration.as_ref(), &primary.tags),
        start_pts: primary.start_pts,
        field_order: FieldOrder::parse(primary.field_order.as_deref()),
        rotation_ccw,
        orientation: orientation_of(&primary.side_data_list),
        color,
        hdr,
        language: tag(&primary.tags, "language"),
        title: tag(&primary.tags, "title"),
        dolby_vision,
        hdr10_plus: has_hdr10_plus(&frame_side_data),
        alpha,
        candidates: 1,
    }
}

/// HDR metadata from the stream and the probed frames. Side data can sit
/// on any probed frame (HDR10 SEI only on keyframes); the first occurrence
/// of each kind wins, stream side data first.
fn stream_hdr(primary: &FfStream, frames: &[FfFrame], color: &ColorInfo) -> Option<HdrMetadata> {
    let mut hdr = HdrMetadata::default();
    hdr_from(&primary.side_data_list, &mut hdr);
    for f in frames {
        let mut from_frame = HdrMetadata::default();
        hdr_from(&f.side_data_list, &mut from_frame);
        hdr.mastering_display = hdr.mastering_display.or(from_frame.mastering_display);
        if hdr.max_cll.is_none() && hdr.max_fall.is_none() {
            hdr.max_cll = from_frame.max_cll;
            hdr.max_fall = from_frame.max_fall;
        }
        hdr.dolby_vision |= from_frame.dolby_vision;
    }
    (color.is_hdr() || hdr != HdrMetadata::default()).then_some(hdr)
}

/// Whether the stream carries transparency. Palette formats are flagged as
/// alpha-capable whether or not the palette uses it; only a real alpha
/// plane (or the side-channel alpha of `WebM`) counts.
fn has_alpha(primary: &FfStream, pix_fmt: &str, pixel: Option<PixelFormatInfo>) -> bool {
    pixel.is_some_and(|p| p.alpha && !p.palette)
        || (pixel.is_none() && (has_alpha_name(pix_fmt) || pix_fmt.starts_with("yuva")))
        || tag(&primary.tags, "alpha_mode").is_some_and(|m| m.trim() == "1")
}

/// Whether an RGB format name carries alpha (`rgba`, `bgra`, `argb`,
/// `gbrap`, ...), for when the descriptor table is unavailable.
fn has_alpha_name(pix_fmt: &str) -> bool {
    pix_fmt.starts_with("rgba")
        || pix_fmt.starts_with("bgra")
        || pix_fmt.starts_with("argb")
        || pix_fmt.starts_with("abgr")
        || pix_fmt.starts_with("gbrap")
}

/// Streams that can be restored: video with a picture size that is not
/// cover art, a still image or a thumbnail track.
fn is_candidate(s: &FfStream) -> bool {
    s.codec_type.as_deref() == Some("video")
        && s.width.unwrap_or(0) > 0
        && !flag(&s.disposition, "attached_pic")
        && !flag(&s.disposition, "still_image")
        && !flag(&s.disposition, "timed_thumbnails")
}

/// The stream to restore: the default-flagged candidate, then the largest
/// picture, then the lowest index. Single-frame streams (an untagged
/// thumbnail track) count only when nothing else is there.
fn choose_video(streams: &[FfStream]) -> (Option<&FfStream>, u32) {
    let candidates: Vec<&FfStream> = streams.iter().filter(|s| is_candidate(s)).collect();
    let moving: Vec<&FfStream> = candidates
        .iter()
        .copied()
        .filter(|s| num::<u64>(s.nb_frames.as_ref()) != Some(1))
        .collect();
    let pool = if moving.is_empty() {
        &candidates
    } else {
        &moving
    };
    let best = pool.iter().copied().max_by(|a, b| {
        let key = |s: &FfStream| {
            (
                flag(&s.disposition, "default"),
                u64::from(s.width.unwrap_or(0)) * u64::from(s.height.unwrap_or(0)),
                std::cmp::Reverse(s.index),
            )
        };
        key(a).cmp(&key(b))
    });
    (best, u32::try_from(pool.len()).unwrap_or(u32::MAX))
}

/// Every stream but the primary video, sorted into audio, subtitles and the
/// rest.
fn other_streams(
    streams: &[FfStream],
    video_index: u32,
) -> (Vec<AudioInfo>, Vec<SubtitleInfo>, Vec<OtherStreamInfo>) {
    let mut audio = Vec::new();
    let mut subtitles = Vec::new();
    let mut others = Vec::new();
    for s in streams {
        if s.index == video_index {
            continue;
        }
        let codec = s
            .codec_name
            .clone()
            .or_else(|| s.codec_tag_string.clone())
            .unwrap_or_else(|| "unknown".into());
        match s.codec_type.as_deref() {
            // ffprobe's 0 means it did not find out.
            Some("audio") => audio.push(AudioInfo {
                index: s.index,
                codec,
                channels: s.channels.filter(|&c| c > 0),
                layout: s.channel_layout.clone(),
                sample_rate: num(s.sample_rate.as_ref()).filter(|&r: &u32| r > 0),
                language: tag(&s.tags, "language"),
                title: tag(&s.tags, "title"),
                default: flag(&s.disposition, "default"),
            }),
            Some("subtitle") => subtitles.push(SubtitleInfo {
                index: s.index,
                bitmap: is_bitmap_subtitle(&codec),
                codec,
                language: tag(&s.tags, "language"),
                title: tag(&s.tags, "title"),
                default: flag(&s.disposition, "default"),
                forced: flag(&s.disposition, "forced"),
            }),
            other => others.push(OtherStreamInfo {
                index: s.index,
                kind: other.unwrap_or("unknown").to_string(),
                codec,
                attached_pic: flag(&s.disposition, "attached_pic"),
            }),
        }
    }
    (audio, subtitles, others)
}

/// Build a probe card from ffprobe's stream/format JSON and first-frame JSON.
///
/// # Errors
///
/// Fails when the JSON is malformed or there is no video stream.
pub fn card_from_json(
    path: &Path,
    size_bytes: u64,
    streams_json: &str,
    frame_json: Option<&str>,
) -> Result<ProbeCard> {
    let frames = frame_json.map(parse_frames).unwrap_or_default();
    card_from_parts(
        path,
        size_bytes,
        streams_json,
        &frames,
        &CardOptions::default(),
    )
}

/// How a card is put together beyond the JSON itself.
#[derive(Default)]
struct CardOptions<'a> {
    /// The stream the user chose.
    video_stream: Option<u32>,
    /// FFmpeg's pixel format table.
    descriptor: Option<PixelLookup<'a>>,
}

fn parse_frames(json: &str) -> Vec<FfFrame> {
    serde_json::from_str::<FfFrames>(json)
        .map(|f| f.frames)
        .unwrap_or_default()
}

fn card_from_parts(
    path: &Path,
    size_bytes: u64,
    streams_json: &str,
    frames: &[FfFrame],
    opts: &CardOptions<'_>,
) -> Result<ProbeCard> {
    let parsed: FfProbe = serde_json::from_str(streams_json).map_err(|e| MediaError::Parse {
        tool: "ffprobe",
        detail: e.to_string(),
    })?;

    let (best, candidates) = choose_video(&parsed.streams);
    let primary = if let Some(index) = opts.video_stream {
        parsed
            .streams
            .iter()
            .find(|s| {
                s.index == index
                    && s.codec_type.as_deref() == Some("video")
                    && s.width.unwrap_or(0) > 0
            })
            .ok_or_else(|| MediaError::VideoStreamNotFound {
                path: path.to_path_buf(),
                index,
            })?
    } else {
        best.ok_or_else(|| MediaError::NoVideo(path.to_path_buf()))?
    };
    let candidates = candidates.max(1);

    let mut video = video_info(primary, frames, opts.descriptor);
    video.candidates = candidates;
    let (audio, subtitles, others) = other_streams(&parsed.streams, primary.index);

    let fmt = parsed.format.as_ref();
    let start_time_s = fmt.and_then(|f| num(f.start_time.as_ref()));
    let mut duration_s = fmt.and_then(|f| num(f.duration.as_ref()));
    if fmt.is_some_and(ends_are_timestamps) {
        duration_s = duration_s.map(|end| since_start(end, start_time_s));
        // The stream's own duration, when the container states none, comes
        // from its `DURATION` tag, which holds its end too.
        if num::<f64>(primary.duration.as_ref()).is_none() {
            let start = num(primary.start_time.as_ref());
            video.duration_s = video.duration_s.map(|end| since_start(end, start));
        }
    }
    let container = ContainerInfo {
        format: fmt
            .and_then(|f| f.format_name.clone())
            .unwrap_or_else(|| "unknown".into()),
        long_name: fmt.and_then(|f| f.format_long_name.clone()),
        duration_s,
        start_time_s,
        bit_rate: fmt.and_then(|f| num(f.bit_rate.as_ref())),
        tags: fmt.map(|f| f.tags.clone()).unwrap_or_default(),
    };
    let size_bytes = fmt
        .and_then(|f| num::<u64>(f.size.as_ref()))
        .unwrap_or(size_bytes);
    let chapters = parsed
        .chapters
        .iter()
        .map(|c| ChapterInfo {
            start_s: num(c.start_time.as_ref()).unwrap_or(0.0),
            end_s: num(c.end_time.as_ref()).unwrap_or(0.0),
            title: tag(&c.tags, "title"),
        })
        .collect();

    let mut card = ProbeCard {
        path: path.to_path_buf(),
        size_bytes,
        container,
        video,
        audio,
        subtitles,
        others,
        chapters,
        findings: Vec::new(),
    };
    card.findings = findings(&card);
    Ok(card)
}

fn findings(card: &ProbeCard) -> Vec<Finding> {
    let mut out = Vec::new();
    scan_and_stream_findings(card, &mut out);
    hdr_findings(&card.video, &mut out);
    picture_findings(&card.video, &mut out);
    if card.subtitles.iter().any(|s| s.bitmap) {
        out.push(Finding::new(
            "bitmap_subtitles",
            Severity::Notice,
            "Image-based subtitles are kept in MKV output; MP4 cannot hold them.",
        ));
    }
    if card
        .others
        .iter()
        .any(|o| o.codec == "tmcd" || o.kind == "data")
    {
        out.push(Finding::new(
            "data_streams",
            Severity::Info,
            "Timecode or data streams are present and will be carried over where the output container allows.",
        ));
    }
    out
}

fn scan_and_stream_findings(card: &ProbeCard, out: &mut Vec<Finding>) {
    let v = &card.video;
    if v.field_order.is_interlaced() {
        out.push(Finding::new(
            "interlaced",
            Severity::Notice,
            "The video is interlaced; it will be deinterlaced before restoration so combing is not mistaken for detail.",
        ));
    }
    if v.candidates > 1 {
        out.push(Finding::new(
            "video_stream_chosen",
            Severity::Info,
            format!(
                "The file has {} video streams; stream {} ({}x{}, {}) is restored. Choose another with its stream index.",
                v.candidates, v.index, v.width, v.height, v.codec
            ),
        ));
    }
}

fn hdr_findings(v: &VideoInfo, out: &mut Vec<Finding>) {
    if v.color.is_hdr() {
        out.push(Finding::new(
            "hdr",
            Severity::Warning,
            format!(
                "HDR video ({}); restoration models are trained on SDR material, so results on HDR are experimental. HDR signalling is kept, and the HDR10 mastering and light-level metadata too with the x265 and SVT-AV1 encoders.",
                v.color.transfer.value.ffmpeg_name()
            ),
        ));
        let static_missing = v
            .hdr
            .as_ref()
            .is_none_or(|h| h.mastering_display.is_none() && h.max_cll.is_none());
        if v.color.transfer.value == color::Transfer::Pq && static_missing {
            out.push(Finding::new(
                "hdr_metadata_missing",
                Severity::Notice,
                "No HDR10 mastering display or light-level metadata was found near the start of the video, so the output carries none; displays fall back to their own tone mapping.",
            ));
        }
    }
    if let Some(dv) = &v.dolby_vision {
        match dv.base_layer_kind(tagged_transfer(&v.color)) {
            Some(kind) => {
                let el = if dv.enhancement_layer {
                    " The enhancement layer is dropped too."
                } else {
                    ""
                };
                out.push(Finding::new(
                    "dolby_vision",
                    Severity::Notice,
                    format!(
                        "Dolby Vision (profile {}) metadata cannot survive restoration and will be dropped; the {kind} base layer is restored.{el}",
                        dv.profile_name()
                    ),
                ));
            }
            None => out.push(Finding::new(
                "dolby_vision_no_base_layer",
                Severity::Warning,
                format!(
                    "Dolby Vision profile {} has no base layer that can be shown without Dolby Vision processing; convert it to HDR10 or SDR first.",
                    dv.profile_name()
                ),
            )),
        }
    }
    if v.hdr10_plus {
        out.push(Finding::new(
            "hdr10plus_dropped",
            Severity::Notice,
            "HDR10+ dynamic metadata cannot survive restoration and will be dropped; the output is plain HDR10.",
        ));
    }
}

fn picture_findings(v: &VideoInfo, out: &mut Vec<Finding>) {
    match v.orientation {
        Orientation::Upright => {}
        Orientation::Unsupported => out.push(Finding::new(
            "rotation_unsupported",
            Severity::Warning,
            "The video carries a display transform that is not a right-angle rotation; it is restored as stored and the transform is not kept.",
        )),
        o => out.push(Finding::new(
            "rotation",
            Severity::Info,
            format!(
                "The video is stored {}; frames are turned upright before restoring, so the models see the picture as intended, and the result is written upright.",
                match o {
                    Orientation::MirrorHorizontal | Orientation::MirrorVertical => "mirrored".to_string(),
                    _ => format!("rotated (displayed at {}°)", v.rotation_ccw),
                }
            ),
        )),
    }
    if v.is_anamorphic() {
        out.push(Finding::new(
            "anamorphic",
            Severity::Info,
            format!(
                "Pixels are not square (SAR {}); the aspect ratio is preserved.",
                v.sar
            ),
        ));
    }
    if !v.color.matrix.value.is_convertible() {
        out.push(Finding::new(
            "unsupported_color_matrix",
            Severity::Warning,
            format!(
                "The video uses the {} colour matrix, which FFmpeg's scaler cannot convert; convert it to BT.709 or BT.2020 first.",
                v.color.matrix.value.ffmpeg_name()
            ),
        ));
    } else if v.color.any_inferred() {
        out.push(Finding::new(
            "color_inferred",
            Severity::Info,
            format!(
                "Some colour tags are missing; assuming {} matrix, {} primaries, {} range.",
                v.color.matrix.value.ffmpeg_name(),
                v.color.primaries.value.ffmpeg_name(),
                v.color.range.value.ffmpeg_name()
            ),
        ));
    }
    if v.alpha {
        out.push(Finding::new(
            "alpha_dropped",
            Severity::Notice,
            "The video has an alpha (transparency) channel; restoration works on the colour channels only, so the output is opaque.",
        ));
    }
    if v.width % 2 == 1 || v.height % 2 == 1 {
        out.push(Finding::new(
            "odd_dimensions",
            Severity::Info,
            "Odd frame dimensions; the output is padded to even dimensions for 4:2:0 encoding.",
        ));
    }
}

/// Probe `path`: streams, format, chapters, and the colour and HDR side
/// data of the first decodable frames.
///
/// # Errors
///
/// `input_unreadable` for a 0-byte file ([`MediaError::EmptyInput`]) and
/// when FFmpeg cannot read it as media ([`MediaError::UnreadableInput`]),
/// `no_video_stream` when it has no video.
pub fn probe(tools: &FfmpegTools, path: &Path) -> Result<ProbeCard> {
    probe_with(tools, path, &ProbeOptions::default())
}

/// [`probe`], restoring the stream `opts` names instead of the one Kinolift
/// would choose.
///
/// # Errors
///
/// As [`probe`], and `video_stream_not_found` when the chosen stream is not
/// a video stream of the file.
pub fn probe_with(tools: &FfmpegTools, path: &Path, opts: &ProbeOptions) -> Result<ProbeCard> {
    probe_until(tools, path, opts, None)
}

/// [`probe_with`], stopped at once when `cancel` fires: a file on a slow
/// or hung drive can keep ffprobe busy for minutes.
///
/// # Errors
///
/// As [`probe_with`], and [`MediaError::Cancelled`].
pub fn probe_until(
    tools: &FfmpegTools,
    path: &Path,
    opts: &ProbeOptions,
    cancel: Option<&CancelToken>,
) -> Result<ProbeCard> {
    let meta = std::fs::metadata(path).map_err(|source| MediaError::Io {
        action: "cannot read",
        path: path.to_path_buf(),
        source,
    })?;
    if meta.is_dir() {
        return Err(MediaError::UnreadableInput {
            path: path.to_path_buf(),
            detail: "it is a folder, not a file".into(),
        });
    }
    if meta.len() == 0 {
        return Err(MediaError::EmptyInput(path.to_path_buf()));
    }
    let mut cmd = tools.ffprobe_command();
    // FFmpeg's default analysis window (-analyzeduration, -probesize), the
    // one the encoder (`Encoder::spawn_with`) and `mux_segments` open the
    // source with to copy its other streams. Widen it here and they must
    // open the source with the same window: audio the probe then finds the
    // channels and rate of would be planned as a copy, which fails with
    // "sample rate not set" in an FFmpeg that cannot see them (a copy of
    // late MPEG-TS audio works with -analyzeduration 120M -probesize 1G on
    // both sides).
    cmd.args([
        "-print_format",
        "json=compact=1",
        "-show_format",
        "-show_streams",
        "-show_chapters",
    ])
    .arg(input_arg(path));
    let out = match run_capture_until("ffprobe", cmd, Duration::from_secs(120), cancel) {
        Ok(out) => out,
        Err(e) if e.tool_killed() => return Err(e),
        Err(MediaError::ToolFailed { stderr, .. }) => {
            return Err(MediaError::UnreadableInput {
                path: path.to_path_buf(),
                detail: unreadable_detail(&stderr),
            });
        }
        Err(e) => return Err(e),
    };
    let streams_json = String::from_utf8_lossy(&out.stdout).into_owned();
    let lookup = |name: &str| tools.pixel_format(name);
    let card_opts = CardOptions {
        video_stream: opts.video_stream,
        descriptor: Some(&lookup),
    };

    // The primary stream index is needed for the frame probe; build the
    // card once without frames, then probe that stream's first frames.
    let first_pass = card_from_parts(path, meta.len(), &streams_json, &[], &card_opts)?;
    let frames = probe_frames(tools, path, &first_pass, cancel);
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return Err(MediaError::Cancelled);
    }
    card_from_parts(path, meta.len(), &streams_json, &frames, &card_opts)
}

/// The most useful line of ffprobe's complaint about an unreadable file.
fn unreadable_detail(stderr: &str) -> String {
    let lines: Vec<&str> = stderr
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    lines
        .iter()
        .rev()
        .find(|l| l.contains("Invalid data") || l.contains("moov atom") || l.contains("not found"))
        .or_else(|| lines.last())
        .map_or_else(
            || "FFmpeg does not recognise it".to_string(),
            |l| (*l).to_string(),
        )
}

/// Colour and side data of the primary stream's first decodable frames.
///
/// One packet is enough for most files. A file that starts mid-GOP (cut
/// MPEG-TS, HLS segments) decodes nothing from it, and HDR10 static
/// metadata in TS and raw HEVC rides only on keyframes; then the first
/// keyframes within 600 packets are read, decoding nothing else. Failures
/// leave the card without frame data (logged, not fatal).
fn probe_frames(
    tools: &FfmpegTools,
    path: &Path,
    card: &ProbeCard,
    cancel: Option<&CancelToken>,
) -> Vec<FfFrame> {
    let index = card.video.index.to_string();
    let run = |keyframes_only: bool| -> Vec<FfFrame> {
        let mut cmd = tools.ffprobe_command();
        cmd.args(["-print_format", "json=compact=1", "-select_streams", &index]);
        if keyframes_only {
            cmd.args(["-skip_frame", "nokey", "-read_intervals", "%+#600"]);
        } else {
            cmd.args(["-read_intervals", "%+#1"]);
        }
        // `frame_side_data_list` is what returns the side data's contents;
        // `frame=...,side_data_list` yields empty objects in FFmpeg 8.
        cmd.args([
            "-show_entries",
            "frame=color_range,color_space,color_primaries,color_transfer,chroma_location:frame_side_data_list",
        ])
        .arg(input_arg(path));
        match run_capture_until("ffprobe", cmd, Duration::from_secs(120), cancel) {
            Ok(out) => parse_frames(&String::from_utf8_lossy(&out.stdout)),
            Err(e) => {
                tracing::debug!(error = %e, keyframes_only, "frame probe failed");
                Vec::new()
            }
        }
    };
    let frames = run(false);
    let pq = card.video.color.transfer.value == color::Transfer::Pq;
    let has_static = |frames: &[FfFrame]| {
        frames.iter().any(|f| {
            f.side_data_list.iter().any(|sd| {
                let kind = side_type(sd).to_ascii_lowercase();
                kind.contains("mastering display") || kind.contains("content light level")
            })
        })
    };
    let stream_static = card
        .video
        .hdr
        .as_ref()
        .is_some_and(|h| h.mastering_display.is_some() || h.max_cll.is_some());
    if frames.is_empty() || (pq && !stream_static && !has_static(&frames)) {
        let keyframes = run(true);
        if !keyframes.is_empty() {
            // Colour from the first decodable frame, side data from all.
            let mut all = frames;
            all.extend(keyframes);
            return all;
        }
    }
    frames
}

#[cfg(test)]
mod tests {
    use super::*;

    const IPHONE: &str = r#"{"streams":[
      {"index":0,"codec_name":"hevc","profile":"Main 10","codec_type":"video","width":1920,"height":1080,
       "sample_aspect_ratio":"1:1","display_aspect_ratio":"16:9","pix_fmt":"yuv420p10le","color_range":"tv",
       "color_space":"bt2020nc","color_transfer":"arib-std-b67","color_primaries":"bt2020","field_order":"progressive",
       "r_frame_rate":"30/1","avg_frame_rate":"2997/100","time_base":"1/600","start_pts":0,"duration":"12.5",
       "nb_frames":"375","disposition":{"default":1,"attached_pic":0},"tags":{"language":"und"},
       "side_data_list":[{"side_data_type":"Display Matrix","displaymatrix":"\n00000000:            0       65536           0\n00000001:       -65536           0           0\n00000002:            0           0  1073741824\n","rotation":-90},
                         {"side_data_type":"DOVI configuration record","dv_profile":8}]},
      {"index":1,"codec_name":"aac","codec_type":"audio","sample_rate":"44100","channels":2,"channel_layout":"stereo",
       "disposition":{"default":1},"tags":{"language":"eng"}},
      {"index":2,"codec_type":"data","codec_tag_string":"mebx","disposition":{}},
      {"index":3,"codec_name":"mjpeg","codec_type":"video","width":320,"height":240,"disposition":{"attached_pic":1}}
    ],"format":{"format_name":"mov,mp4,m4a,3gp,3g2,mj2","duration":"12.512","size":"23456789","bit_rate":"15000000",
      "tags":{"com.apple.quicktime.make":"Apple"}},"chapters":[]}"#;

    #[test]
    fn iphone_hlg_portrait() {
        let card = card_from_json(Path::new("a.mov"), 0, IPHONE, None).unwrap();
        let v = &card.video;
        assert_eq!((v.width, v.height, v.bit_depth), (1920, 1080, 10));
        assert_eq!(v.rotation_ccw, -90);
        assert_eq!(v.orientation, Orientation::Clockwise);
        assert!(v.orientation.swaps_dimensions());
        assert!(v.color.is_hdr());
        assert!(v.hdr.as_ref().unwrap().dolby_vision);
        assert_eq!(card.audio.len(), 1);
        assert_eq!(card.audio[0].language.as_deref(), Some("eng"));
        assert_eq!(card.others.len(), 2);
        assert!(card.others.iter().any(|o| o.attached_pic));
        assert_eq!(card.size_bytes, 23_456_789);
        let codes: Vec<&str> = card.findings.iter().map(|f| f.code.as_str()).collect();
        for c in ["hdr", "dolby_vision", "rotation", "data_streams"] {
            assert!(codes.contains(&c), "missing {c} in {codes:?}");
        }
        // Frame-rate fields disagreeing is not evidence of variable frame
        // rate (raw and field-coded H.264 report r = 2 × avg); the
        // analysis measures the real cadence.
        assert!(!codes.contains(&"maybe_vfr"));
        let dv = v.dolby_vision.expect("a configuration record");
        assert_eq!((dv.profile, dv.configured), (Some(8), true));
        assert!(card.check_supported().is_ok());
    }

    fn dv_card(record: &str, color: &str) -> ProbeCard {
        let json = format!(
            r#"{{"streams":[{{"index":0,"codec_name":"hevc","codec_type":"video","width":3840,"height":2160,
              "pix_fmt":"yuv420p10le",{color}"r_frame_rate":"24000/1001","avg_frame_rate":"24000/1001","time_base":"1/1000",
              "side_data_list":[{record}]}}],"format":{{"format_name":"matroska,webm"}}}}"#
        );
        card_from_json(Path::new("dv.mkv"), 0, &json, None).unwrap()
    }

    fn message<'a>(card: &'a ProbeCard, code: &str) -> &'a str {
        card.findings
            .iter()
            .find(|f| f.code == code)
            .map_or("", |f| f.message.as_str())
    }

    #[test]
    fn dolby_vision_profiles() {
        // Profile 5: IPTPQc2 base layer, no colour description. Refused
        // before any work, never decoded as BT.709.
        let p5 = dv_card(
            r#"{"side_data_type":"DOVI configuration record","dv_version_major":1,"dv_version_minor":0,"dv_profile":5,"dv_level":6,"rpu_present_flag":1,"el_present_flag":0,"bl_present_flag":1,"dv_bl_signal_compatibility_id":0}"#,
            "",
        );
        let err = p5.check_supported().unwrap_err();
        assert_eq!(err.code(), "dolby_vision_no_base_layer");
        assert!(err.to_string().contains("profile 5 "), "{err}");
        assert!(err.hint().is_some());
        assert!(message(&p5, "dolby_vision_no_base_layer").contains("profile 5"));
        assert!(message(&p5, "dolby_vision").is_empty());

        // Profile 8.1: HDR10 base layer.
        let p81 = dv_card(
            r#"{"side_data_type":"DOVI configuration record","dv_profile":8,"dv_level":6,"rpu_present_flag":1,"el_present_flag":0,"bl_present_flag":1,"dv_bl_signal_compatibility_id":1}"#,
            r#""color_transfer":"smpte2084","color_primaries":"bt2020","color_space":"bt2020nc","#,
        );
        assert!(p81.check_supported().is_ok());
        let m = message(&p81, "dolby_vision");
        assert!(
            m.contains("profile 8.1") && m.contains("HDR10 base layer"),
            "{m}"
        );

        // Profile 8.4: HLG base layer, not HDR10.
        let p84 = dv_card(
            r#"{"side_data_type":"DOVI configuration record","dv_profile":8,"bl_present_flag":1,"dv_bl_signal_compatibility_id":4}"#,
            r#""color_transfer":"arib-std-b67","color_primaries":"bt2020","color_space":"bt2020nc","#,
        );
        assert!(p84.check_supported().is_ok());
        let m = message(&p84, "dolby_vision");
        assert!(m.contains("8.4") && m.contains("HLG base layer"), "{m}");

        // Profile 7: the enhancement layer is lost as well.
        let p7 = dv_card(
            r#"{"side_data_type":"DOVI configuration record","dv_profile":7,"bl_present_flag":1,"el_present_flag":1,"dv_bl_signal_compatibility_id":6}"#,
            r#""color_transfer":"smpte2084","color_primaries":"bt2020","color_space":"bt2020nc","#,
        );
        assert!(message(&p7, "dolby_vision").contains("enhancement layer"));

        // Profile 10.0: AV1 with no compatible base layer.
        let p10 = dv_card(
            r#"{"side_data_type":"DOVI configuration record","dv_profile":10,"bl_present_flag":1,"dv_bl_signal_compatibility_id":0}"#,
            "",
        );
        assert!(
            p10.check_supported()
                .unwrap_err()
                .to_string()
                .contains("10.0")
        );
    }

    #[test]
    fn raw_dolby_vision_without_a_record() {
        // Raw HEVC carries no configuration record; an RPU on the frames and
        // no colour description is profile 5.
        let streams = r#"{"streams":[{"index":0,"codec_name":"hevc","codec_type":"video","width":1920,"height":1080,
          "pix_fmt":"yuv420p10le","r_frame_rate":"24/1","avg_frame_rate":"24/1","time_base":"1/1200000"}],
          "format":{"format_name":"hevc"}}"#;
        let frames = r#"{"frames":[{"side_data_list":[{"side_data_type":"Dolby Vision RPU Data"},{"side_data_type":"Dolby Vision Metadata"}]}]}"#;
        let card = card_from_json(Path::new("dv.hevc"), 0, streams, Some(frames)).unwrap();
        let dv = card.video.dolby_vision.unwrap();
        assert!(!dv.configured);
        assert_eq!(
            card.check_supported().unwrap_err().code(),
            "dolby_vision_no_base_layer"
        );
        // The same RPUs on a stream that signals PQ: a profile 8 HDR10 base.
        let tagged = streams.replace(
            r#""pix_fmt":"yuv420p10le","#,
            r#""pix_fmt":"yuv420p10le","color_transfer":"smpte2084","color_primaries":"bt2020","color_space":"bt2020nc","#,
        );
        let card = card_from_json(Path::new("dv.hevc"), 0, &tagged, Some(frames)).unwrap();
        assert!(card.check_supported().is_ok());
        assert!(message(&card, "dolby_vision").contains("HDR10"));
    }

    #[test]
    fn unconvertible_matrices_are_refused() {
        for m in [
            "ycgco",
            "bt2020c",
            "ictcp",
            "ipt-c2",
            "chroma-derived-nc",
            "ycgco-re",
        ] {
            let json = format!(
                r#"{{"streams":[{{"index":0,"codec_name":"hevc","codec_type":"video","width":1920,"height":1080,
                  "pix_fmt":"yuv444p","color_space":"{m}","time_base":"1/1000"}}],"format":{{}}}}"#
            );
            let card = card_from_json(Path::new("m.mkv"), 0, &json, None).unwrap();
            let err = card.check_supported().unwrap_err();
            assert_eq!(err.code(), "unsupported_color_matrix", "{m}");
            assert!(err.to_string().contains(m));
            let codes: Vec<&str> = card.findings.iter().map(|f| f.code.as_str()).collect();
            assert!(
                codes.contains(&"unsupported_color_matrix"),
                "{m}: {codes:?}"
            );
        }
    }

    #[test]
    fn the_default_and_largest_stream_is_restored() {
        // A small preview track first, the real video second.
        let json = r#"{"streams":[
          {"index":0,"codec_name":"h264","codec_type":"video","width":320,"height":240,"disposition":{"default":0}},
          {"index":1,"codec_name":"h264","codec_type":"video","width":1280,"height":720,"disposition":{"default":1}},
          {"index":2,"codec_name":"mjpeg","codec_type":"video","width":1920,"height":1080,"nb_frames":"1","disposition":{"default":0}},
          {"index":3,"codec_name":"png","codec_type":"video","width":3000,"height":3000,"disposition":{"attached_pic":1}}
        ],"format":{}}"#;
        let card = card_from_json(Path::new("p.mkv"), 0, json, None).unwrap();
        assert_eq!(card.video.index, 1);
        assert_eq!(card.video.candidates, 2);
        assert!(message(&card, "video_stream_chosen").contains("stream 1"));
        assert!(card.others.iter().any(|o| o.index == 0));

        // Without a default flag the largest picture wins.
        let json2 = json.replace(r#""default":1"#, r#""default":0"#);
        let card = card_from_json(Path::new("p.mkv"), 0, &json2, None).unwrap();
        assert_eq!(card.video.index, 1);

        // The user's choice wins; a non-video index is refused.
        let opts = CardOptions {
            video_stream: Some(0),
            descriptor: None,
        };
        let card = card_from_parts(Path::new("p.mkv"), 0, json, &[], &opts).unwrap();
        assert_eq!(card.video.index, 0);
        let opts = CardOptions {
            video_stream: Some(7),
            descriptor: None,
        };
        let err = card_from_parts(Path::new("p.mkv"), 0, json, &[], &opts).unwrap_err();
        assert_eq!(err.code(), "video_stream_not_found");

        // A lone single-frame stream is still a video.
        let still = r#"{"streams":[{"index":0,"codec_name":"png","codec_type":"video","width":64,"height":64,"nb_frames":"1"}],"format":{}}"#;
        assert_eq!(
            card_from_json(Path::new("s.mkv"), 0, still, None)
                .unwrap()
                .video
                .index,
            0
        );
    }

    #[test]
    fn transparency_and_hdr10_plus_are_reported() {
        let prores = r#"{"streams":[{"index":0,"codec_name":"prores","codec_type":"video","width":1920,"height":1080,
          "pix_fmt":"yuva444p12le","time_base":"1/24000"}],"format":{}}"#;
        let card = card_from_json(Path::new("a.mov"), 0, prores, None).unwrap();
        assert!(card.video.alpha);
        assert!(!message(&card, "alpha_dropped").is_empty());
        let webm = r#"{"streams":[{"index":0,"codec_name":"vp9","codec_type":"video","width":640,"height":360,
          "pix_fmt":"yuv420p","tags":{"alpha_mode":"1"}}],"format":{}}"#;
        assert!(
            card_from_json(Path::new("a.webm"), 0, webm, None)
                .unwrap()
                .video
                .alpha
        );
        let gif = r#"{"streams":[{"index":0,"codec_name":"smc","codec_type":"video","width":320,"height":240,
          "pix_fmt":"pal8"}],"format":{}}"#;
        let card = card_from_json(Path::new("a.mov"), 0, gif, None).unwrap();
        assert!(!card.video.alpha);
        assert_eq!(card.video.color.matrix.value, crate::color::Matrix::Rgb);

        let hdr = r#"{"streams":[{"index":0,"codec_name":"hevc","codec_type":"video","width":3840,"height":2160,
          "pix_fmt":"yuv420p10le","color_transfer":"smpte2084","color_primaries":"bt2020","color_space":"bt2020nc"}],
          "format":{"format_name":"mpegts"}}"#;
        let plus = r#"{"frames":[{"side_data_list":[{"side_data_type":"HDR Dynamic Metadata SMPTE2094-40 (HDR10+)"}]}]}"#;
        let card = card_from_json(Path::new("h.ts"), 0, hdr, Some(plus)).unwrap();
        assert!(card.video.hdr10_plus);
        let codes: Vec<&str> = card.findings.iter().map(|f| f.code.as_str()).collect();
        assert!(codes.contains(&"hdr10plus_dropped"));
        // PQ with no static metadata anywhere: the user is told.
        assert!(codes.contains(&"hdr_metadata_missing"), "{codes:?}");
    }

    #[test]
    fn hdr10_metadata_from_a_later_keyframe() {
        // A mid-GOP start: the first decodable frame has colour but no SEI;
        // a later keyframe carries the mastering display.
        let streams = r#"{"streams":[{"index":0,"codec_name":"hevc","codec_type":"video","width":3840,"height":2160,
          "pix_fmt":"yuv420p10le","color_transfer":"smpte2084","color_primaries":"bt2020","color_space":"bt2020nc"}],
          "format":{"format_name":"mpegts"}}"#;
        let frames = r#"{"frames":[{"color_range":"tv"},{"side_data_list":[
          {"side_data_type":"Mastering display metadata","red_x":"35400/50000","red_y":"14600/50000",
           "green_x":"8500/50000","green_y":"39850/50000","blue_x":"6550/50000","blue_y":"2300/50000",
           "white_point_x":"15635/50000","white_point_y":"16450/50000","min_luminance":"50/10000","max_luminance":"10000000/10000"},
          {"side_data_type":"Content light level metadata","max_content":1000,"max_average":400}]}]}"#;
        let card = card_from_json(Path::new("h.ts"), 0, streams, Some(frames)).unwrap();
        let hdr = card.video.hdr.as_ref().unwrap();
        assert!(hdr.mastering_display.is_some());
        assert_eq!(hdr.max_cll, Some(1000));
        assert_eq!(
            card.video.color.range.source,
            crate::color::Provenance::Frame
        );
        assert!(message(&card, "hdr_metadata_missing").is_empty());
    }

    #[test]
    fn unreadable_detail_names_the_cause() {
        let stderr = "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x1] moov atom not found\n/x/garbage.mp4: Invalid data found when processing input";
        assert!(unreadable_detail(stderr).contains("Invalid data"));
        assert!(unreadable_detail("").contains("does not recognise"));
    }

    #[test]
    fn dvd_anamorphic_interlaced_untagged() {
        let json = r#"{"streams":[{"index":0,"codec_name":"mpeg2video","codec_type":"video","width":720,"height":480,
          "sample_aspect_ratio":"32:27","display_aspect_ratio":"16:9","pix_fmt":"yuv420p","field_order":"tt",
          "r_frame_rate":"30000/1001","avg_frame_rate":"30000/1001","time_base":"1/90000"},
          {"index":1,"codec_name":"dvd_subtitle","codec_type":"subtitle","disposition":{"forced":1}}],
          "format":{"format_name":"mpeg"}}"#;
        let card = card_from_json(Path::new("dvd.vob"), 9, json, None).unwrap();
        let v = &card.video;
        assert!(v.is_anamorphic());
        assert!(v.field_order.is_interlaced());
        assert_eq!(v.color.matrix.value, crate::color::Matrix::Smpte170m);
        assert!(card.subtitles[0].bitmap && card.subtitles[0].forced);
        let codes: Vec<&str> = card.findings.iter().map(|f| f.code.as_str()).collect();
        for c in [
            "interlaced",
            "anamorphic",
            "color_inferred",
            "bitmap_subtitles",
        ] {
            assert!(codes.contains(&c), "missing {c}");
        }
        assert!(!codes.contains(&"maybe_vfr"));
    }

    #[test]
    fn hdr10_side_data_from_first_frame() {
        let streams = r#"{"streams":[{"index":0,"codec_name":"hevc","codec_type":"video","width":3840,"height":2160,
          "pix_fmt":"yuv420p10le","color_transfer":"smpte2084","color_primaries":"bt2020","color_space":"bt2020nc",
          "color_range":"tv","r_frame_rate":"24000/1001","avg_frame_rate":"24000/1001","time_base":"1/1000"}],
          "format":{"format_name":"matroska,webm"}}"#;
        let frame = r#"{"frames":[{"side_data_list":[
          {"side_data_type":"Mastering display metadata","red_x":"35400/50000","red_y":"14600/50000",
           "green_x":"8500/50000","green_y":"39850/50000","blue_x":"6550/50000","blue_y":"2300/50000",
           "white_point_x":"15635/50000","white_point_y":"16450/50000","min_luminance":"50/10000","max_luminance":"10000000/10000"},
          {"side_data_type":"Content light level metadata","max_content":1000,"max_average":400}]}]}"#;
        let card = card_from_json(Path::new("hdr.mkv"), 0, streams, Some(frame)).unwrap();
        let hdr = card.video.hdr.unwrap();
        let md = hdr.mastering_display.unwrap();
        assert_eq!(
            md.x265(),
            "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,50)"
        );
        assert_eq!(
            md.svt_av1(),
            "G(0.17000,0.79700)B(0.13100,0.04600)R(0.70800,0.29200)WP(0.31270,0.32900)L(1000.0000,0.0050)"
        );
        assert_eq!((hdr.max_cll, hdr.max_fall), (Some(1000), Some(400)));
    }

    #[test]
    fn no_video_is_an_error() {
        let json =
            r#"{"streams":[{"index":0,"codec_type":"audio","codec_name":"flac"}],"format":{}}"#;
        let err = card_from_json(Path::new("a.flac"), 0, json, None).unwrap_err();
        assert_eq!(err.code(), "no_video_stream");
    }

    #[test]
    fn helpers() {
        assert_eq!(
            Rational::parse("30000/1001"),
            Some(Rational::new(30000, 1001))
        );
        assert_eq!(Rational::parse("0/0"), None);
        assert_eq!(Rational::parse("N/A"), None);
        assert_eq!(bit_depth(None, "yuv420p10le", None), 10);
        assert_eq!(bit_depth(None, "p010le", None), 10);
        assert_eq!(bit_depth(None, "yuv420p", None), 8);
        assert_eq!(bit_depth(Some(&"12".to_string()), "yuv420p", None), 12);
        // The descriptor table beats the name.
        let ten = PixelFormatInfo {
            bit_depth: 10,
            alpha: false,
            palette: false,
            rgb: false,
            chroma_shift: Some([1, 0]),
        };
        assert_eq!(bit_depth(None, "y210le", Some(ten)), 10);
        // Names whose number is not a depth.
        for (name, depth) in [
            ("nv12", 8),
            ("nv16", 8),
            ("nv21", 8),
            ("nv20le", 10),
            ("p210le", 10),
            ("p412le", 12),
            ("p016le", 16),
            ("y210le", 10),
            ("y212le", 12),
            ("xv30le", 10),
            ("xv36le", 12),
            ("ayuv64le", 16),
            ("bgra64le", 16),
            ("rgba64be", 16),
            ("rgb48le", 16),
            ("gbrpf32le", 32),
            ("grayf32le", 32),
            ("rgbaf16le", 16),
            ("gray10le", 10),
            ("yuv444p12le", 12),
            ("gbrp", 8),
            ("rgb24", 8),
            ("pal8", 8),
        ] {
            assert_eq!(bit_depth_from_name(name), depth, "{name}");
        }
        assert_eq!(normalise_rotation(-90.0), -90);
        assert_eq!(normalise_rotation(270.0), -90);
        assert_eq!(normalise_rotation(-180.0), 180);
        assert_eq!(normalise_rotation(89.6), 90);
    }

    #[test]
    fn orientation_matches_ffmpeg() {
        let q = 65536;
        // `-display_rotation 90` (counter-clockwise), as ffprobe prints it.
        let text = "\n00000000:            0      -65536           0\n00000001:        65536           0           0\n00000002:            0           0  1073741824\n";
        let m = parse_display_matrix(text).unwrap();
        assert_eq!(m, [0, -q, 0, q, 0, 0, 0, 0, 1 << 30]);
        assert_eq!(Orientation::from_matrix(&m), Orientation::CounterClockwise);
        // Clockwise.
        assert_eq!(
            Orientation::from_matrix(&[0, q, 0, -q, 0, 0, 0, 0, 1 << 30]),
            Orientation::Clockwise
        );
        // Half turn, and mirrors.
        assert_eq!(
            Orientation::from_matrix(&[-q, 0, 0, 0, -q, 0, 0, 0, 1 << 30]),
            Orientation::HalfTurn
        );
        assert_eq!(
            Orientation::from_matrix(&[-q, 0, 0, 0, q, 0, 0, 0, 1 << 30]),
            Orientation::MirrorHorizontal
        );
        assert_eq!(
            Orientation::from_matrix(&[q, 0, 0, 0, -q, 0, 0, 0, 1 << 30]),
            Orientation::MirrorVertical
        );
        assert_eq!(
            Orientation::from_matrix(&[q, 0, 0, 0, q, 0, 0, 0, 1 << 30]),
            Orientation::Upright
        );
        // A pure transpose (mirror across the diagonal) is FFmpeg's
        // `cclock_flip`; the anti-diagonal mirror is `clock_flip`.
        assert_eq!(
            Orientation::from_matrix(&[0, q, 0, q, 0, 0, 0, 0, 1 << 30]),
            Orientation::CounterClockwiseFlip
        );
        assert_eq!(
            Orientation::from_matrix(&[0, -q, 0, -q, 0, 0, 0, 0, 1 << 30]),
            Orientation::ClockwiseFlip
        );
        // 45° is not something we can turn without cropping.
        let c = 46341; // cos 45° in 16.16
        assert_eq!(
            Orientation::from_matrix(&[c, -c, 0, c, c, 0, 0, 0, 1 << 30]),
            Orientation::Unsupported
        );
        assert_eq!(Orientation::from_rotation_ccw(-90), Orientation::Clockwise);
        assert_eq!(Orientation::HalfTurn.filter(), Some("hflip,vflip"));
    }

    /// Matroska and `WebM` state no stream duration; their muxers write a
    /// `DURATION` tag for each stream instead, which is the video's own
    /// length (the container's covers the longer sound too).
    #[test]
    fn matroska_duration_tags_give_the_video_its_own_duration() {
        let json = |video_tags: &str| {
            format!(
                r#"{{"streams":[
                  {{"index":0,"codec_name":"h264","codec_type":"video","width":160,"height":120,
                   "time_base":"1/1000","disposition":{{"default":1}},"tags":{video_tags}}},
                  {{"index":1,"codec_name":"aac","codec_type":"audio","sample_rate":"48000","channels":1,
                   "disposition":{{"default":1}},"tags":{{"DURATION":"00:00:12.023000000"}}}}
                ],"format":{{"format_name":"matroska,webm","duration":"12.023000"}}}}"#
            )
        };
        let duration = |tags: &str| {
            card_from_json(Path::new("m.mkv"), 0, &json(tags), None)
                .unwrap()
                .video
                .duration_s
        };
        assert_eq!(duration(r#"{"DURATION":"00:00:10.000000000"}"#), Some(10.0));
        // mkvmerge's statistics tags carry the track's language.
        assert_eq!(
            duration(r#"{"ENCODER":"x","DURATION-eng":"01:02:03.500000000"}"#),
            Some(3723.5)
        );
        assert_eq!(duration(r#"{"duration":"00:00:10"}"#), Some(10.0));
        // Not a duration tag, or not a clock time: unknown, not a guess.
        for tags in [
            r#"{"DURATION_X":"00:00:10"}"#,
            r#"{"DURATION-":"00:00:10"}"#,
            r#"{"DURATION":"10.5"}"#,
            r#"{"DURATION":"00:61:00.0"}"#,
            r#"{"DURATION":"00:00:1e1"}"#,
            r#"{"DURATION":"-1:00:00"}"#,
            r#"{"DURATION":"00:00:00:10"}"#,
            r#"{"DURATION":""}"#,
        ] {
            assert_eq!(duration(tags), None, "{tags}");
        }
        // A duration the stream states itself comes first.
        let stated = json(r#"{"DURATION":"00:00:10.000000000"}"#).replace(
            r#""time_base":"1/1000","#,
            r#""time_base":"1/1000","duration":"9.5","#,
        );
        let card = card_from_json(Path::new("m.mkv"), 0, &stated, None).unwrap();
        assert_eq!(card.video.duration_s, Some(9.5));
    }
}
