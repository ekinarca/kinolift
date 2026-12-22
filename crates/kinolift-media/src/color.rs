//! Colour description, inference for untagged video, and the exact FFmpeg
//! arguments that keep colour correct through RGB and back.
//!
//! FFmpeg's automatic conversion assumes BT.601 limited range when it does
//! not know better, which silently shifts colour on HD and HDR video. Every
//! conversion Kinolift asks for names its matrix and range explicitly.

use serde::{Deserialize, Serialize};

/// Where a colour property came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provenance {
    /// Tagged on the stream.
    Stream,
    /// Tagged on the first decoded frame (bitstream VUI).
    Frame,
    /// Not tagged; inferred from resolution, frame rate and format.
    Inferred,
}

macro_rules! ffmpeg_enum {
    ($(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident => $ff:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum $name {
            $($(#[$vmeta])* $variant),+
        }

        impl $name {
            /// FFmpeg's name, as used by `-colorspace`, `-color_primaries`,
            /// `-color_trc` and ffprobe output.
            pub fn ffmpeg_name(self) -> &'static str {
                match self { $($name::$variant => $ff),+ }
            }

            /// Parse FFmpeg's name; `None` for unknown or unspecified.
            pub fn from_ffmpeg(name: &str) -> Option<Self> {
                match name { $($ff => Some($name::$variant),)+ _ => None }
            }
        }
    };
}

ffmpeg_enum! {
    /// YUV ↔ RGB matrix coefficients.
    Matrix {
        /// RGB data (no matrix).
        Rgb => "gbr",
        /// BT.709 (HD).
        Bt709 => "bt709",
        /// BT.601, 625-line variant (PAL).
        Bt470bg => "bt470bg",
        /// BT.601, 525-line variant (NTSC); numerically identical to bt470bg.
        Smpte170m => "smpte170m",
        /// SMPTE 240M (early HDTV).
        Smpte240m => "smpte240m",
        /// FCC (ancient NTSC).
        Fcc => "fcc",
        /// YCgCo.
        Ycgco => "ycgco",
        /// BT.2020 non-constant luminance.
        Bt2020nc => "bt2020nc",
        /// BT.2020 constant luminance.
        Bt2020c => "bt2020c",
        /// SMPTE ST 2085 (Y'D'zD'x).
        Smpte2085 => "smpte2085",
        /// Chromaticity-derived, non-constant luminance.
        ChromaDerivedNc => "chroma-derived-nc",
        /// Chromaticity-derived, constant luminance.
        ChromaDerivedC => "chroma-derived-c",
        /// ICtCp (BT.2100).
        Ictcp => "ictcp",
        /// IPT-C2 (Dolby Vision profile 5).
        IptC2 => "ipt-c2",
        /// YCgCo-R, even addition of bits.
        YcgcoRe => "ycgco-re",
        /// YCgCo-R, odd addition of bits.
        YcgcoRo => "ycgco-ro",
    }
}

ffmpeg_enum! {
    /// Colour primaries (the gamut).
    Primaries {
        /// BT.709 / sRGB.
        Bt709 => "bt709",
        /// BT.470 M.
        Bt470m => "bt470m",
        /// BT.601 625-line (PAL).
        Bt470bg => "bt470bg",
        /// BT.601 525-line (NTSC).
        Smpte170m => "smpte170m",
        /// SMPTE 240M.
        Smpte240m => "smpte240m",
        /// Generic film.
        Film => "film",
        /// BT.2020.
        Bt2020 => "bt2020",
        /// DCI-P3.
        Smpte431 => "smpte431",
        /// Display P3.
        Smpte432 => "smpte432",
    }
}

ffmpeg_enum! {
    /// Transfer characteristics (the gamma curve).
    Transfer {
        /// BT.709.
        Bt709 => "bt709",
        /// BT.470 M (gamma 2.2).
        Gamma22 => "bt470m",
        /// BT.470 BG (gamma 2.8).
        Gamma28 => "bt470bg",
        /// BT.601.
        Smpte170m => "smpte170m",
        /// SMPTE 240M.
        Smpte240m => "smpte240m",
        /// Linear light.
        Linear => "linear",
        /// sRGB.
        Srgb => "iec61966-2-1",
        /// xvYCC.
        Xvycc => "iec61966-2-4",
        /// BT.2020 10-bit (same curve as BT.709).
        Bt2020_10 => "bt2020-10",
        /// BT.2020 12-bit (same curve as BT.709).
        Bt2020_12 => "bt2020-12",
        /// PQ (HDR10, Dolby Vision).
        Pq => "smpte2084",
        /// HLG.
        Hlg => "arib-std-b67",
    }
}

impl Matrix {
    /// Name accepted by FFmpeg's `-colorspace` option, which differs from
    /// the name ffprobe prints for RGB (`gbr` vs `rgb`).
    pub fn option_name(self) -> &'static str {
        match self {
            Matrix::Rgb => "rgb",
            other => other.ffmpeg_name(),
        }
    }

    /// Whether FFmpeg's scaler (swscale, the only converter every build
    /// has) can convert this matrix to and from RGB. Since FFmpeg 7.1 the
    /// `scale` filter refuses the others outright; before, it silently
    /// used BT.601.
    pub fn is_convertible(self) -> bool {
        matches!(
            self,
            Matrix::Rgb
                | Matrix::Bt709
                | Matrix::Bt470bg
                | Matrix::Smpte170m
                | Matrix::Smpte240m
                | Matrix::Fcc
                | Matrix::Bt2020nc
        )
    }
}

impl Transfer {
    /// Name accepted by FFmpeg's `-color_trc` option, which differs from
    /// the name ffprobe prints for the BT.470 gamma curves.
    pub fn option_name(self) -> &'static str {
        match self {
            Transfer::Gamma22 => "gamma22",
            Transfer::Gamma28 => "gamma28",
            other => other.ffmpeg_name(),
        }
    }

    /// Whether the curve is an HDR curve.
    pub fn is_hdr(self) -> bool {
        matches!(self, Transfer::Pq | Transfer::Hlg)
    }
}

/// Quantisation range of YUV samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Range {
    /// 16–235 (limited, "tv", "mpeg").
    Limited,
    /// 0–255 (full, "pc", "jpeg").
    Full,
}

impl Range {
    /// FFmpeg's name for `-color_range`.
    pub fn ffmpeg_name(self) -> &'static str {
        match self {
            Range::Limited => "tv",
            Range::Full => "pc",
        }
    }

    /// Parse ffprobe's name.
    pub fn from_ffmpeg(name: &str) -> Option<Self> {
        match name {
            "tv" | "mpeg" | "limited" => Some(Range::Limited),
            "pc" | "jpeg" | "full" => Some(Range::Full),
            _ => None,
        }
    }
}

/// Where chroma samples sit relative to luma in subsampled YUV.
///
/// Getting this wrong shifts colour against detail by up to half a luma
/// pixel on every frame the models see.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChromaLocation {
    /// Co-sited horizontally, between lines (MPEG-2, H.264, HEVC default).
    Left,
    /// Between samples both ways (MPEG-1, JPEG).
    Center,
    /// Co-sited both ways (BT.2020 4:2:0 recommendation, DV PAL).
    TopLeft,
    /// Co-sited vertically, between samples horizontally.
    Top,
    /// Below-left.
    BottomLeft,
    /// Below.
    Bottom,
}

impl ChromaLocation {
    /// FFmpeg's name (ffprobe, `scale` filter and `-chroma_sample_location`).
    pub fn ffmpeg_name(self) -> &'static str {
        match self {
            ChromaLocation::Left => "left",
            ChromaLocation::Center => "center",
            ChromaLocation::TopLeft => "topleft",
            ChromaLocation::Top => "top",
            ChromaLocation::BottomLeft => "bottomleft",
            ChromaLocation::Bottom => "bottom",
        }
    }

    /// Parse ffprobe's name.
    pub fn from_ffmpeg(name: &str) -> Option<Self> {
        Some(match name {
            "left" => ChromaLocation::Left,
            "center" => ChromaLocation::Center,
            "topleft" => ChromaLocation::TopLeft,
            "top" => ChromaLocation::Top,
            "bottomleft" => ChromaLocation::BottomLeft,
            "bottom" => ChromaLocation::Bottom,
            _ => return None,
        })
    }

    /// The siting a codec's specification implies when the stream does not
    /// say.
    pub fn default_for(codec: &str, pix_fmt: &str, height: u32) -> Self {
        match codec {
            "mjpeg" | "jpeg2000" | "jpegls" | "mpeg1video" | "theora" | "vp8" | "png" => {
                ChromaLocation::Center
            }
            // IEC 61834: 625-line 4:2:0 DV co-sites chroma with the top line.
            "dvvideo" if height == 576 && pix_fmt.starts_with("yuv420") => ChromaLocation::TopLeft,
            _ => ChromaLocation::Left,
        }
    }
}

/// A colour property and where it came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tagged<T> {
    /// The value.
    pub value: T,
    /// Its provenance.
    pub source: Provenance,
}

/// Complete colour description of a video stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorInfo {
    /// Matrix coefficients.
    pub matrix: Tagged<Matrix>,
    /// Primaries.
    pub primaries: Tagged<Primaries>,
    /// Transfer curve.
    pub transfer: Tagged<Transfer>,
    /// Sample range.
    pub range: Tagged<Range>,
    /// Chroma siting (irrelevant for 4:4:4 and RGB).
    pub chroma_location: Tagged<ChromaLocation>,
}

impl ColorInfo {
    /// Whether any property had to be guessed.
    pub fn any_inferred(&self) -> bool {
        self.matrix.source == Provenance::Inferred
            || self.primaries.source == Provenance::Inferred
            || self.transfer.source == Provenance::Inferred
            || self.range.source == Provenance::Inferred
    }

    /// Whether the stream is HDR (PQ or HLG).
    pub fn is_hdr(&self) -> bool {
        self.transfer.value.is_hdr()
    }
}

/// Raw colour tags as read from the stream and the first frame.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RawColor {
    /// Stream-level `color_space`.
    pub stream_matrix: Option<String>,
    /// Stream-level `color_primaries`.
    pub stream_primaries: Option<String>,
    /// Stream-level `color_transfer`.
    pub stream_transfer: Option<String>,
    /// Stream-level `color_range`.
    pub stream_range: Option<String>,
    /// First-frame `color_space`.
    pub frame_matrix: Option<String>,
    /// First-frame `color_primaries`.
    pub frame_primaries: Option<String>,
    /// First-frame `color_transfer`.
    pub frame_transfer: Option<String>,
    /// First-frame `color_range`.
    pub frame_range: Option<String>,
    /// Stream-level `chroma_location`.
    pub stream_chroma_location: Option<String>,
    /// First-frame `chroma_location`.
    pub frame_chroma_location: Option<String>,
}

/// Facts about the stream used to infer missing tags.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InferenceHints<'a> {
    /// Coded width in pixels (0 when unknown).
    pub width: u32,
    /// Coded height in pixels.
    pub height: u32,
    /// Codec name, for codec-specific defaults.
    pub codec: &'a str,
    /// Nominal frame rate in frames per second, if known.
    pub fps: Option<f64>,
    /// FFmpeg pixel format name (e.g. `yuvj420p`, `gbrp10le`).
    pub pix_fmt: &'a str,
}

fn pick<T>(
    stream: Option<&str>,
    frame: Option<&str>,
    parse: impl Fn(&str) -> Option<T>,
) -> Option<Tagged<T>> {
    if let Some(v) = stream.and_then(&parse) {
        return Some(Tagged {
            value: v,
            source: Provenance::Stream,
        });
    }
    frame.and_then(&parse).map(|v| Tagged {
        value: v,
        source: Provenance::Frame,
    })
}

fn inferred<T>(value: T) -> Tagged<T> {
    Tagged {
        value,
        source: Provenance::Inferred,
    }
}

/// Whether a pixel format stores RGB rather than YUV: planar and packed
/// RGB, and palette formats, whose palette entries are RGB.
pub fn is_rgb_format(pix_fmt: &str) -> bool {
    let f = pix_fmt;
    f == "pal8"
        || f.starts_with("gbr")
        || f.starts_with("rgb")
        || f.starts_with("bgr")
        || f.starts_with("argb")
        || f.starts_with("abgr")
        || f.starts_with("rgba")
        || f.starts_with("bgra")
        || f.starts_with("0rgb")
        || f.starts_with("x2rgb")
        || f.starts_with("x2bgr")
}

/// Whether video of this size counts as HD, the way players decide when
/// a file carries no colour tags (mpv's rule): at least 1280 pixels wide or
/// more than 576 lines, so a 1280x536 "scope" crop of 720p is HD.
pub fn is_hd_size(width: u32, height: u32) -> bool {
    width >= 1280 || height > 576
}

/// Resolve the colour of a stream: tags win (stream before frame), the rest
/// is inferred the way broadcast, disc and web video is actually made.
///
/// - PQ/HLG transfer: BT.2020 matrix and primaries.
/// - HD (at least 1280 wide or more than 576 lines): BT.709.
/// - SD: BT.601 matrix. Primaries follow the broadcast system: 625-line
///   (PAL) for 576/288-line or 25/50 fps video of a broadcast size,
///   525-line (NTSC) for 480/486/240-line video, BT.709 for other sizes,
///   which come from computers rather than broadcast chains.
/// - RGB and palette formats: sRGB.
/// - Range: full for RGB and `yuvj*` (JPEG/MJPEG) formats, limited otherwise.
pub fn resolve(raw: &RawColor, hints: InferenceHints<'_>) -> ColorInfo {
    let transfer = pick(
        raw.stream_transfer.as_deref(),
        raw.frame_transfer.as_deref(),
        Transfer::from_ffmpeg,
    );
    let hdr = transfer.is_some_and(|t| t.value.is_hdr());
    let rgb = is_rgb_format(hints.pix_fmt);
    let sd = !is_hd_size(hints.width, hints.height);
    let pal_rate = hints
        .fps
        .is_some_and(|f| (f - 25.0).abs() < 0.01 || (f - 50.0).abs() < 0.01);
    let pal = matches!(hints.height, 576 | 288) || pal_rate;
    // Sizes a broadcast or disc chain produces; anything else that is SD
    // was made on a computer, where BT.709 primaries are the norm.
    let broadcast = matches!(hints.height, 576 | 288 | 480 | 486 | 240);

    let matrix = pick(
        raw.stream_matrix.as_deref(),
        raw.frame_matrix.as_deref(),
        Matrix::from_ffmpeg,
    )
    .unwrap_or_else(|| {
        inferred(if rgb {
            Matrix::Rgb
        } else if hdr {
            Matrix::Bt2020nc
        } else if sd {
            if pal {
                Matrix::Bt470bg
            } else {
                Matrix::Smpte170m
            }
        } else {
            Matrix::Bt709
        })
    });
    let primaries = pick(
        raw.stream_primaries.as_deref(),
        raw.frame_primaries.as_deref(),
        Primaries::from_ffmpeg,
    )
    .unwrap_or_else(|| {
        inferred(if hdr {
            Primaries::Bt2020
        } else if sd && !rgb && broadcast {
            if pal {
                Primaries::Bt470bg
            } else {
                Primaries::Smpte170m
            }
        } else {
            Primaries::Bt709
        })
    });
    let transfer = transfer.unwrap_or_else(|| {
        inferred(if rgb {
            Transfer::Srgb
        } else if sd && broadcast {
            Transfer::Smpte170m
        } else {
            Transfer::Bt709
        })
    });
    let range = pick(
        raw.stream_range.as_deref(),
        raw.frame_range.as_deref(),
        Range::from_ffmpeg,
    )
    .unwrap_or_else(|| {
        inferred(if rgb || hints.pix_fmt.starts_with("yuvj") {
            Range::Full
        } else {
            Range::Limited
        })
    });
    let chroma_location = pick(
        raw.stream_chroma_location.as_deref(),
        raw.frame_chroma_location.as_deref(),
        ChromaLocation::from_ffmpeg,
    )
    .unwrap_or_else(|| {
        inferred(ChromaLocation::default_for(
            hints.codec,
            hints.pix_fmt,
            hints.height,
        ))
    });
    ColorInfo {
        matrix,
        primaries,
        transfer,
        range,
        chroma_location,
    }
}

/// Name of a matrix for the `scale` filter's `in_color_matrix` /
/// `out_color_matrix` options, which use their own vocabulary.
///
/// A matrix the scaler cannot convert (see [`Matrix::is_convertible`]) keeps
/// its own name, which `scale` rejects: a loud failure instead of a silent
/// conversion with a different matrix. Callers refuse such sources first
/// (`unsupported_color_matrix`).
pub fn scale_matrix_name(m: Matrix) -> &'static str {
    match m {
        // RGB input needs no matrix; callers skip the option.
        Matrix::Rgb | Matrix::Bt709 => "bt709",
        Matrix::Bt470bg | Matrix::Smpte170m => "bt601",
        Matrix::Smpte240m => "smpte240m",
        Matrix::Fcc => "fcc",
        Matrix::Bt2020nc => "bt2020",
        other => other.ffmpeg_name(),
    }
}

/// `scale` flags for conversions where quality matters more than speed.
pub const SCALE_FLAGS: &str = "accurate_rnd+full_chroma_int+full_chroma_inp+bitexact+spline";

/// Filter that converts the decoded stream to full-range RGB for a model,
/// gamma-encoded (models are trained on gamma-encoded images).
pub fn to_rgb_filter(color: &ColorInfo, rgb_pix_fmt: &str) -> String {
    if color.matrix.value == Matrix::Rgb {
        return format!("scale=flags={SCALE_FLAGS},format={rgb_pix_fmt}");
    }
    format!(
        "scale=in_color_matrix={m}:in_range={r}:in_chroma_loc={c}:out_range=pc:flags={SCALE_FLAGS},format={rgb_pix_fmt}",
        m = scale_matrix_name(color.matrix.value),
        c = color.chroma_location.value.ffmpeg_name(),
        r = if color.range.value == Range::Full {
            "pc"
        } else {
            "tv"
        },
    )
}

/// Colour tags for an encoded output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputColor {
    /// Matrix used for RGB → YUV.
    pub matrix: Matrix,
    /// Primaries tag (the RGB data keeps the source gamut).
    pub primaries: Primaries,
    /// Transfer tag.
    pub transfer: Transfer,
    /// Range of the encoded samples.
    pub range: Range,
    /// Chroma siting written (the MPEG-2/H.264/HEVC default, which every
    /// player assumes when a file does not say).
    pub chroma_location: ChromaLocation,
}

impl OutputColor {
    /// Tags for restored output of `source` at `output_height` lines. Use
    /// [`OutputColor::for_output_size`] when the width is known: a 1280x536
    /// output is HD although it has fewer than 577 lines.
    pub fn for_output(source: &ColorInfo, output_height: u32) -> Self {
        Self::for_output_size(source, 0, output_height)
    }

    /// Tags for restored output of `source` at `width` x `height`.
    ///
    /// The gamut and curve are kept (the model never changes them), so the
    /// primaries and transfer tags are carried over. SD material that becomes
    /// HD switches to the BT.709 matrix, because players assume BT.709 for HD
    /// and some ignore tags. A matrix the scaler cannot write is never
    /// tagged. Output is always limited range, which every player and
    /// editor handles.
    pub fn for_output_size(source: &ColorInfo, width: u32, height: u32) -> Self {
        let hd = is_hd_size(width, height);
        let matrix = match source.matrix.value {
            Matrix::Rgb => Matrix::Bt709,
            Matrix::Bt470bg | Matrix::Smpte170m | Matrix::Fcc | Matrix::Smpte240m if hd => {
                Matrix::Bt709
            }
            m if m.is_convertible() => m,
            // Not convertible (such sources are refused before decoding):
            // tag the matrix the RGB data would be encoded with.
            _ if source.transfer.value.is_hdr() => Matrix::Bt2020nc,
            _ if hd => Matrix::Bt709,
            _ => Matrix::Smpte170m,
        };
        Self {
            matrix,
            primaries: source.primaries.value,
            transfer: source.transfer.value,
            range: Range::Limited,
            chroma_location: ChromaLocation::Left,
        }
    }

    /// Filter that converts full-range RGB to the encoded YUV format.
    pub fn from_rgb_filter(&self, yuv_pix_fmt: &str) -> String {
        format!(
            "scale=out_color_matrix={m}:out_range={r}:out_chroma_loc={c}:flags={SCALE_FLAGS},format={yuv_pix_fmt}",
            m = scale_matrix_name(self.matrix),
            r = self.range.ffmpeg_name(),
            c = self.chroma_location.ffmpeg_name(),
        )
    }

    /// Filter that stamps these properties on every frame. FFmpeg's CLI
    /// takes an encoder's colour description from its frames (overriding
    /// `-color_primaries` and friends), and raw RGB frames arriving over a
    /// pipe carry no primaries or transfer of their own.
    pub fn setparams_filter(&self) -> String {
        let chroma = if self.matrix == Matrix::Rgb {
            "unspecified"
        } else {
            self.chroma_location.ffmpeg_name()
        };
        format!(
            "setparams=range={r}:color_primaries={p}:color_trc={t}:colorspace={m}:chroma_location={chroma}",
            r = self.range.ffmpeg_name(),
            p = self.primaries.ffmpeg_name(),
            t = self.transfer.ffmpeg_name(),
            m = self.matrix.ffmpeg_name(),
        )
    }

    /// Encoder arguments that tag the stream.
    ///
    /// RGB has no chroma to site, so its streams get no chroma location, as
    /// [`setparams_filter`](Self::setparams_filter) stamps none on its
    /// frames. Asking for one anyway would make FFmpeg disagree with itself:
    /// FFmpeg 8 writes the tag as given, while FFmpeg 9 negotiates the
    /// location through the filter graph and drops it for RGB, so a stream
    /// copied in the final join (tagged here) would differ from one encoded
    /// in a single pass.
    pub fn tag_args(&self) -> Vec<String> {
        let mut args: Vec<String> = vec![
            "-colorspace".into(),
            self.matrix.option_name().into(),
            "-color_primaries".into(),
            self.primaries.ffmpeg_name().into(),
            "-color_trc".into(),
            self.transfer.option_name().into(),
            "-color_range".into(),
            self.range.ffmpeg_name().into(),
        ];
        if self.matrix != Matrix::Rgb {
            args.extend([
                "-chroma_sample_location".into(),
                self.chroma_location.ffmpeg_name().into(),
            ]);
        }
        args
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hints(height: u32, fps: f64, pix_fmt: &str) -> InferenceHints<'_> {
        InferenceHints {
            width: height * 4 / 3,
            height,
            codec: "h264",
            fps: Some(fps),
            pix_fmt,
        }
    }

    #[test]
    fn untagged_dvd_ntsc_is_bt601_525() {
        let c = resolve(&RawColor::default(), hints(480, 29.97, "yuv420p"));
        assert_eq!(c.matrix.value, Matrix::Smpte170m);
        assert_eq!(c.primaries.value, Primaries::Smpte170m);
        assert_eq!(c.range.value, Range::Limited);
        assert!(c.any_inferred());
    }

    #[test]
    fn chroma_siting_follows_the_codec() {
        let c = resolve(&RawColor::default(), hints(1080, 25.0, "yuv420p"));
        assert_eq!(c.chroma_location.value, ChromaLocation::Left);
        assert_eq!(c.chroma_location.source, Provenance::Inferred);
        assert!(to_rgb_filter(&c, "rgb48le").contains("in_chroma_loc=left"));
        let jpeg = resolve(
            &RawColor::default(),
            InferenceHints {
                width: 640,
                height: 480,
                codec: "mjpeg",
                fps: None,
                pix_fmt: "yuvj420p",
            },
        );
        assert_eq!(jpeg.chroma_location.value, ChromaLocation::Center);
        let dv = resolve(
            &RawColor::default(),
            InferenceHints {
                width: 720,
                height: 576,
                codec: "dvvideo",
                fps: Some(25.0),
                pix_fmt: "yuv420p",
            },
        );
        assert_eq!(dv.chroma_location.value, ChromaLocation::TopLeft);
        let tagged = resolve(
            &RawColor {
                stream_chroma_location: Some("topleft".into()),
                ..RawColor::default()
            },
            hints(2160, 24.0, "yuv420p10le"),
        );
        assert_eq!(tagged.chroma_location.value, ChromaLocation::TopLeft);
        assert_eq!(tagged.chroma_location.source, Provenance::Stream);
        let out = OutputColor::for_output(&tagged, 2160);
        assert!(
            out.from_rgb_filter("yuv420p10le")
                .contains("out_chroma_loc=left")
        );
        assert!(
            out.tag_args()
                .contains(&"-chroma_sample_location".to_string())
        );
        assert_eq!(
            out.setparams_filter(),
            "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709:chroma_location=left"
        );
    }

    #[test]
    fn untagged_pal_is_bt601_625() {
        let c = resolve(&RawColor::default(), hints(576, 25.0, "yuv420p"));
        assert_eq!(c.matrix.value, Matrix::Bt470bg);
        assert_eq!(c.primaries.value, Primaries::Bt470bg);
    }

    fn sized(width: u32, height: u32, fps: f64) -> InferenceHints<'static> {
        InferenceHints {
            width,
            height,
            codec: "h264",
            fps: Some(fps),
            pix_fmt: "yuv420p",
        }
    }

    #[test]
    fn scope_crops_of_hd_are_hd() {
        // 720p cropped to 2.39:1: HD for every player, whatever its height.
        let c = resolve(&RawColor::default(), sized(1280, 536, 23.976));
        assert_eq!(c.matrix.value, Matrix::Bt709);
        assert_eq!(c.primaries.value, Primaries::Bt709);
        assert_eq!(c.transfer.value, Transfer::Bt709);
        assert!(to_rgb_filter(&c, "rgb48le").contains("in_color_matrix=bt709"));
        let out = OutputColor::for_output_size(&c, 1280, 536);
        assert_eq!(out.matrix, Matrix::Bt709);
        // Widescreen PAL stays PAL.
        let pal = resolve(&RawColor::default(), sized(1024, 576, 25.0));
        assert_eq!(pal.matrix.value, Matrix::Bt470bg);
        assert_eq!(pal.primaries.value, Primaries::Bt470bg);
        // SD output of an SD source that is not broadcast-sized: BT.601
        // matrix, BT.709 primaries (mpv's choice for computer-made video).
        let web = resolve(&RawColor::default(), sized(640, 360, 30.0));
        assert_eq!(web.matrix.value, Matrix::Smpte170m);
        assert_eq!(web.primaries.value, Primaries::Bt709);
        // An SD source restored to 1280x536 becomes HD.
        let sd = resolve(&RawColor::default(), sized(720, 480, 29.97));
        assert_eq!(
            OutputColor::for_output_size(&sd, 1280, 536).matrix,
            Matrix::Bt709
        );
        assert_eq!(
            OutputColor::for_output_size(&sd, 720, 480).matrix,
            Matrix::Smpte170m
        );
    }

    #[test]
    fn palette_sources_are_rgb() {
        let c = resolve(&RawColor::default(), hints(240, 15.0, "pal8"));
        assert_eq!(c.matrix.value, Matrix::Rgb);
        assert_eq!(c.primaries.value, Primaries::Bt709);
        assert_eq!(c.transfer.value, Transfer::Srgb);
        assert_eq!(c.range.value, Range::Full);
        assert!(to_rgb_filter(&c, "rgb48le").starts_with("scale=flags="));
    }

    #[test]
    fn rgb_streams_are_given_no_chroma_location() {
        let yuv = OutputColor {
            matrix: Matrix::Bt709,
            primaries: Primaries::Bt709,
            transfer: Transfer::Bt709,
            range: Range::Limited,
            chroma_location: ChromaLocation::Left,
        };
        let rgb = OutputColor {
            matrix: Matrix::Rgb,
            range: Range::Full,
            ..yuv
        };
        let tags = |c: &OutputColor| c.tag_args().join(" ");
        assert!(tags(&yuv).ends_with("-chroma_sample_location left"));
        assert_eq!(
            tags(&rgb),
            "-colorspace rgb -color_primaries bt709 -color_trc bt709 -color_range pc"
        );
        // What the tags say, the frames say too.
        assert!(
            rgb.setparams_filter()
                .ends_with("chroma_location=unspecified")
        );
        assert!(yuv.setparams_filter().ends_with("chroma_location=left"));
    }

    #[test]
    fn unconvertible_matrices_are_never_substituted() {
        for name in [
            "ycgco",
            "bt2020c",
            "smpte2085",
            "chroma-derived-nc",
            "chroma-derived-c",
            "ictcp",
            "ipt-c2",
            "ycgco-re",
            "ycgco-ro",
        ] {
            let m = Matrix::from_ffmpeg(name).expect(name);
            assert!(!m.is_convertible(), "{name}");
            // The scaler is never told a different matrix.
            assert_eq!(scale_matrix_name(m), name);
            let raw = RawColor {
                stream_matrix: Some(name.into()),
                ..RawColor::default()
            };
            let c = resolve(&raw, hints(1080, 24.0, "yuv420p10le"));
            assert_eq!(
                c.matrix.source,
                Provenance::Stream,
                "{name} is tagged, not missing"
            );
            let out = OutputColor::for_output_size(&c, 1920, 1080);
            assert!(
                out.matrix.is_convertible(),
                "{name} is never written as a tag"
            );
        }
        for m in [
            Matrix::Bt709,
            Matrix::Bt2020nc,
            Matrix::Smpte170m,
            Matrix::Rgb,
        ] {
            assert!(m.is_convertible());
        }
    }

    #[test]
    fn untagged_hd_is_bt709() {
        let c = resolve(&RawColor::default(), hints(1080, 23.976, "yuv420p10le"));
        assert_eq!(c.matrix.value, Matrix::Bt709);
        assert_eq!(c.transfer.value, Transfer::Bt709);
    }

    #[test]
    fn pq_implies_bt2020() {
        let raw = RawColor {
            stream_transfer: Some("smpte2084".into()),
            ..RawColor::default()
        };
        let c = resolve(&raw, hints(2160, 24.0, "yuv420p10le"));
        assert!(c.is_hdr());
        assert_eq!(c.matrix.value, Matrix::Bt2020nc);
        assert_eq!(c.primaries.value, Primaries::Bt2020);
    }

    #[test]
    fn mjpeg_is_full_range() {
        let c = resolve(&RawColor::default(), hints(720, 30.0, "yuvj422p"));
        assert_eq!(c.range.value, Range::Full);
    }

    #[test]
    fn stream_tags_beat_frame_tags_beat_inference() {
        let raw = RawColor {
            stream_matrix: Some("bt709".into()),
            frame_matrix: Some("bt470bg".into()),
            frame_range: Some("pc".into()),
            ..RawColor::default()
        };
        let c = resolve(&raw, hints(480, 29.97, "yuv420p"));
        assert_eq!(
            c.matrix,
            Tagged {
                value: Matrix::Bt709,
                source: Provenance::Stream
            }
        );
        assert_eq!(
            c.range,
            Tagged {
                value: Range::Full,
                source: Provenance::Frame
            }
        );
        assert_eq!(c.primaries.source, Provenance::Inferred);
    }

    #[test]
    fn sd_to_hd_output_switches_matrix_keeps_gamut() {
        let c = resolve(&RawColor::default(), hints(480, 29.97, "yuv420p"));
        let out = OutputColor::for_output(&c, 1440);
        assert_eq!(out.matrix, Matrix::Bt709);
        assert_eq!(out.primaries, Primaries::Smpte170m);
        let same = OutputColor::for_output(&c, 480);
        assert_eq!(same.matrix, Matrix::Smpte170m);
    }

    #[test]
    fn filters_name_everything() {
        let c = resolve(&RawColor::default(), hints(480, 29.97, "yuv420p"));
        let f = to_rgb_filter(&c, "rgb48le");
        assert!(
            f.contains("in_color_matrix=bt601")
                && f.contains("in_range=tv")
                && f.contains("out_range=pc")
        );
        let out = OutputColor::for_output(&c, 1440);
        let g = out.from_rgb_filter("yuv420p10le");
        assert!(g.contains("out_color_matrix=bt709") && g.contains("out_range=tv"));
    }

    #[test]
    fn option_names_differ_where_ffmpeg_differs() {
        assert_eq!(Matrix::Rgb.option_name(), "rgb");
        assert_eq!(Matrix::Bt709.option_name(), "bt709");
        assert_eq!(Transfer::Gamma22.option_name(), "gamma22");
        assert_eq!(Transfer::Pq.option_name(), "smpte2084");
    }

    #[test]
    fn names_round_trip() {
        for m in [
            Matrix::Bt709,
            Matrix::Bt2020nc,
            Matrix::Smpte170m,
            Matrix::Rgb,
        ] {
            assert_eq!(Matrix::from_ffmpeg(m.ffmpeg_name()), Some(m));
        }
        for t in [Transfer::Pq, Transfer::Hlg, Transfer::Srgb] {
            assert_eq!(Transfer::from_ffmpeg(t.ffmpeg_name()), Some(t));
        }
        assert_eq!(Matrix::from_ffmpeg("unknown"), None);
    }
}
