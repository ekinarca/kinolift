//! Which video encoder a job uses.
//!
//! The policy, in order of importance:
//! 1. An encoder the user named is used as is, or the job stops.
//! 2. HDR stays HDR: at least 10 bits per sample, and an encoder that writes
//!    the mastering display and light level metadata when the source has it.
//! 3. The requested codec, or HEVC, AV1 and H.264 in that order, then the
//!    lossless and editing codecs, limited to what the container can hold.
//! 4. Within a codec, the candidate order of [`Codec::candidates`]: the
//!    better encoder first, software where it is better.
//! 5. Every encoder is tested for the job's frame size: one that cannot
//!    code it is passed over (or, when named, the job stops), and a
//!    `VideoToolbox` build without constant quality is used at a bit rate.
//!
//! Every compromise becomes a finding.

use crate::error::EngineError;
use kinolift_media::encode::{
    self, Codec, Container, FrameSize, PassedOver, Quality, VideoEncoder,
};
use kinolift_media::tools::PixelFormatInfo;
use kinolift_media::{FfmpegTools, ProbeCard};
use kinolift_proto::{Finding, Severity};

/// What the source needs from an encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Needs {
    /// Minimum bits per sample.
    pub bit_depth: u8,
    /// Whether HDR10 static metadata should be written.
    pub hdr_metadata: bool,
}

impl Needs {
    /// What `card`'s video needs.
    pub fn of(card: &ProbeCard) -> Self {
        let hdr = card.video.color.is_hdr();
        let metadata = card
            .video
            .hdr
            .as_ref()
            .is_some_and(|h| h.mastering_display.is_some() || h.max_cll.is_some());
        Self {
            bit_depth: if hdr || card.video.bit_depth > 8 {
                10
            } else {
                8
            },
            hdr_metadata: hdr && metadata,
        }
    }

    fn met_by(self, e: &VideoEncoder) -> bool {
        e.bit_depth() >= self.bit_depth && (!self.hdr_metadata || e.carries_hdr_metadata())
    }
}

/// The codecs tried when none is requested, best first.
const AUTO_CODECS: [Codec; 5] = [
    Codec::Hevc,
    Codec::Av1,
    Codec::H264,
    Codec::ProRes,
    Codec::Ffv1,
];

/// Every codec, in the order people meet them.
const ALL_CODECS: [Codec; 5] = [
    Codec::Hevc,
    Codec::H264,
    Codec::Av1,
    Codec::ProRes,
    Codec::Ffv1,
];

/// Every container.
const ALL_CONTAINERS: [Container; 3] = [Container::Matroska, Container::Mp4, Container::Mov];

/// A codec's name for people (`HEVC`, `H.264`).
pub fn codec_label(codec: Codec) -> &'static str {
    match codec {
        Codec::Hevc => "HEVC",
        Codec::H264 => "H.264",
        Codec::Av1 => "AV1",
        Codec::ProRes => "ProRes",
        Codec::Ffv1 => "FFV1",
    }
}

/// `a, b and c`.
fn and_list(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [init @ .., last] => format!("{} and {last}", init.join(", ")),
    }
}

/// `a, b or c`.
fn or_list(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [init @ .., last] => format!("{} or {last}", init.join(", ")),
    }
}

/// Edit distance, for "did you mean".
fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = (above + 1)
                .min(row[j] + 1)
                .min(diagonal + usize::from(ca != cb));
            diagonal = above;
        }
    }
    row[b.len()]
}

fn invalid(code: &'static str, message: String, hint: String) -> EngineError {
    EngineError::InvalidRequest {
        code,
        message,
        hint,
    }
}

/// The encoders Kinolift drives for `codec`, as a list for people.
fn encoder_names(codec: Codec) -> String {
    and_list(
        &codec
            .candidates()
            .iter()
            .map(|n| (*n).to_string())
            .collect::<Vec<_>>(),
    )
}

/// The containers that hold `codec`, as `.mkv or .mov`.
fn containers_for(codec: Codec) -> String {
    or_list(
        &ALL_CONTAINERS
            .into_iter()
            .filter(|c| c.holds_video(codec))
            .map(|c| format!(".{}", c.extension()))
            .collect::<Vec<_>>(),
    )
}

/// Check what the request alone decides, before any media is read: that
/// a named encoder exists and writes the requested codec, that the
/// container can hold the codec, and that this FFmpeg has the encoder. A
/// typo then fails in a second, not after a long analysis. The encoder is
/// test-driven later, in [`select`].
///
/// # Errors
///
/// [`EngineError::InvalidRequest`] (`unknown_encoder`,
/// `encoder_codec_mismatch`, `container_codec_mismatch`) or
/// [`EngineError::NoEncoder`], each with advice that lists what would work.
pub fn validate_request(
    tools: &FfmpegTools,
    container: Container,
    codec: Option<Codec>,
    named: Option<&str>,
) -> Result<(), EngineError> {
    let family = match named {
        Some(name) => {
            let Some(family) = Codec::of_encoder(name) else {
                let known: Vec<String> = ALL_CODECS
                    .into_iter()
                    .map(|c| format!("{} ({})", encoder_names(c), codec_label(c)))
                    .collect();
                let closest = ALL_CODECS
                    .into_iter()
                    .flat_map(|c| c.candidates().iter().copied())
                    .map(|n| (distance(name, n), n))
                    .min();
                let suggestion = match closest {
                    Some((d, n)) if d <= 2 => format!("Did you mean {n}? "),
                    _ => String::new(),
                };
                return Err(invalid(
                    "unknown_encoder",
                    format!("Kinolift does not know the encoder {name}"),
                    format!("{suggestion}Kinolift drives {}.", known.join("; ")),
                ));
            };
            if let Some(requested) = codec
                && requested != family
            {
                return Err(invalid(
                    "encoder_codec_mismatch",
                    format!(
                        "{name} writes {}, not {}",
                        codec_label(family),
                        codec_label(requested)
                    ),
                    format!(
                        "Leave the encoder to Kinolift, or name one that writes {}: {}.",
                        codec_label(requested),
                        encoder_names(requested)
                    ),
                ));
            }
            Some(family)
        }
        None => codec,
    };
    if let Some(family) = family
        && !container.holds_video(family)
    {
        let fitting: Vec<String> = ALL_CODECS
            .into_iter()
            .filter(|&c| container.holds_video(c))
            .map(|c| codec_label(c).to_string())
            .collect();
        return Err(invalid(
            "container_codec_mismatch",
            format!(
                "a .{} file cannot hold {} video",
                container.extension(),
                codec_label(family)
            ),
            format!(
                "{} fits in {}; a .{} file holds {}.",
                codec_label(family),
                containers_for(family),
                container.extension(),
                or_list(&fitting)
            ),
        ));
    }
    if let (Some(name), Some(family)) = (named, family) {
        let driven = VideoEncoder::new(family, name, Quality::default()).is_some();
        if !driven || !tools.has_encoder(name) {
            let present: Vec<String> = family
                .candidates()
                .iter()
                .filter(|n| tools.has_encoder(n))
                .map(|n| (*n).to_string())
                .collect();
            let alternatives = if present.is_empty() {
                format!(
                    "This FFmpeg has no {} encoder Kinolift drives",
                    codec_label(family)
                )
            } else {
                format!(
                    "{} encoders in this FFmpeg that Kinolift drives: {}",
                    codec_label(family),
                    and_list(&present)
                )
            };
            // An encoder FFmpeg lists but Kinolift does not drive is no
            // more usable than one FFmpeg lacks: the job needs another.
            let why = if driven {
                format!("this FFmpeg has no {name} encoder")
            } else {
                format!("Kinolift does not drive {name} yet")
            };
            return Err(EngineError::NoEncoder(format!("{why}. {alternatives}")));
        }
    }
    Ok(())
}

/// Pick the encoder for a job whose frames are `size`: the size the
/// encoder is given, each side rounded up to even (the most any encoder
/// codes). The rate is used for encoders in bit-rate mode.
///
/// Each candidate is tested for frames of that size
/// ([`encode::probe_encoder_at`]), and the encoder returned is the one to
/// use: a `VideoToolbox` build without constant quality comes back in
/// bit-rate mode. A candidate that fails is passed over for the next, and
/// the compromises say why. Without a size, encoders are tested at a small
/// one only.
///
/// # Errors
///
/// Fails when the named encoder is unknown, broken or cannot code frames
/// of `size`, or nothing works.
pub fn select(
    tools: &FfmpegTools,
    card: &ProbeCard,
    container: Container,
    codec: Option<Codec>,
    named: Option<&str>,
    quality: Quality,
    size: Option<FrameSize>,
) -> Result<(VideoEncoder, Vec<Finding>), EngineError> {
    let needs = Needs::of(card);
    let mut passed_over = Vec::new();
    let chosen = if let Some(name) = named {
        validate_request(tools, container, codec, Some(name))?;
        let family = Codec::of_encoder(name).ok_or_else(|| {
            EngineError::InvalidJob(format!("Kinolift does not know the encoder {name}"))
        })?;
        let enc = VideoEncoder::new(family, name, quality)
            .ok_or_else(|| EngineError::NoEncoder(format!("Kinolift does not drive {name} yet")))?;
        if let Some(why) = size.and_then(|s| enc.size_refusal(s)) {
            return Err(EngineError::NoEncoder(why));
        }
        encode::probe_encoder_at(tools, &enc, size)
            .map_err(|e| EngineError::NoEncoder(format!("{name} does not work here: {e}")))?
    } else {
        let codecs: Vec<Codec> = match codec {
            Some(c) => {
                validate_request(tools, container, Some(c), None)?;
                vec![c]
            }
            None => AUTO_CODECS
                .into_iter()
                .filter(|&c| container.holds_video(c))
                .collect(),
        };
        let strict = |e: &VideoEncoder| needs.met_by(e);
        let depth_only = |e: &VideoEncoder| e.bit_depth() >= needs.bit_depth;
        let anything = |_: &VideoEncoder| true;
        let passes: [&dyn Fn(&VideoEncoder) -> bool; 3] = [&strict, &depth_only, &anything];
        let mut errors = Vec::new();
        let mut found = None;
        'search: for pass in passes {
            for &c in &codecs {
                match encode::choose_encoder_reporting(tools, c, quality, pass, size) {
                    Ok((e, skipped)) => {
                        found = Some(e);
                        passed_over = skipped;
                        break 'search;
                    }
                    Err(e) => errors.push(e.to_string()),
                }
            }
        }
        found.ok_or_else(|| {
            errors.dedup();
            EngineError::NoEncoder(format!("no working video encoder: {}", errors.join("; ")))
        })?
    };
    let mut findings = compromises(card, needs, &chosen);
    let source = tools.pixel_format(&card.video.pix_fmt);
    findings.extend(chroma_reduced(source, &chosen));
    findings.extend(passed_over.iter().map(|p| passed_over_finding(p, &chosen)));
    Ok((chosen, findings))
}

/// What passing over `skipped` for `chosen` means for people: a notice when
/// the job's frames rule it out (the output differs from what the same
/// request makes of smaller video), information when it failed its test
/// encode (it fails for every job on this machine; `kinolift doctor` shows
/// the same).
fn passed_over_finding(skipped: &PassedOver, chosen: &VideoEncoder) -> Finding {
    Finding {
        code: "encoder_passed_over".into(),
        severity: if skipped.too_large {
            Severity::Notice
        } else {
            Severity::Info
        },
        message: format!(
            "{} encodes the video instead of {}: {}.",
            chosen.name,
            skipped.encoder,
            skipped.reason.trim_end_matches('.')
        ),
    }
}

fn compromises(card: &ProbeCard, needs: Needs, enc: &VideoEncoder) -> Vec<Finding> {
    let mut out = Vec::new();
    let hdr = card.video.color.is_hdr();
    if hdr && enc.bit_depth() < 10 {
        out.push(Finding {
            code: "hdr_8bit".into(),
            severity: Severity::Warning,
            message: format!(
                "{} writes 8 bits per sample; HDR video will show banding. Choose HEVC or AV1 to keep 10 bits.",
                enc.name
            ),
        });
    } else if !hdr && card.video.bit_depth > 8 && enc.bit_depth() < 10 {
        out.push(Finding {
            code: "bit_depth_reduced".into(),
            severity: Severity::Notice,
            message: format!(
                "The source has {} bits per sample; {} writes 8.",
                card.video.bit_depth, enc.name
            ),
        });
    }
    if needs.hdr_metadata && !enc.carries_hdr_metadata() {
        out.push(Finding {
            code: "hdr_metadata_dropped".into(),
            severity: Severity::Warning,
            message: format!(
                "{} cannot write the HDR10 mastering display and light level metadata, so displays will fall back to defaults. libx265 and SVT-AV1 keep it.",
                enc.name
            ),
        });
    }
    out
}

/// A notice when `enc` stores colour more coarsely than the source does
/// (`source`, its pixel format), which loses colour detail for good:
/// 4:2:2 or 4:4:4 (or RGB) written as 4:2:0. Formats with as many colour
/// samples, laid out otherwise (4:1:1 as 4:2:0), are not reductions.
fn chroma_reduced(source: Option<PixelFormatInfo>, enc: &VideoEncoder) -> Option<Finding> {
    let source = source?;
    let [w, h] = source.chroma_shift?;
    let (sub_x, sub_y) = enc.chroma_subsampling();
    let written = u8::from(sub_x) + u8::from(sub_y);
    if written <= w + h {
        return None;
    }
    let had = if source.rgb {
        "RGB, with colour at every pixel".to_string()
    } else {
        format!("{} colour", sampling_name([w, h]))
    };
    let writes = sampling_name([u8::from(sub_x), u8::from(sub_y)]);
    let keeps = if written > 1 {
        " ProRes keeps 4:2:2, FFV1 every colour sample."
    } else {
        " FFV1 keeps every colour sample."
    };
    Some(Finding {
        code: "chroma_reduced".into(),
        severity: Severity::Notice,
        message: format!(
            "The source stores {had}; {} writes {writes}, so fine colour detail is lost.{keeps}",
            enc.name
        ),
    })
}

/// The usual name of a colour sampling given as powers of two across and
/// down.
fn sampling_name(shift: [u8; 2]) -> String {
    match shift {
        [0, 0] => "4:4:4".into(),
        [1, 0] => "4:2:2".into(),
        [1, 1] => "4:2:0".into(),
        [2, 0] => "4:1:1".into(),
        [0, 1] => "4:4:0".into(),
        [2, 2] => "4:1:0".into(),
        [w, h] => format!("1/{} × 1/{}", 1u32 << w.min(8), 1u32 << h.min(8)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coarser_colour_is_a_notice_and_the_same_amount_is_not() {
        let format = |shift: Option<[u8; 2]>, rgb: bool| PixelFormatInfo {
            bit_depth: 10,
            alpha: false,
            palette: false,
            rgb,
            chroma_shift: shift,
        };
        let x264 = enc("libx264");
        let prores = enc("prores_ks");
        let finding = chroma_reduced(Some(format(Some([1, 0]), false)), &x264).expect("4:2:2");
        assert_eq!(finding.code, "chroma_reduced");
        assert_eq!(finding.severity, Severity::Notice);
        assert!(
            finding
                .message
                .contains("4:2:2 colour; libx264 writes 4:2:0"),
            "{}",
            finding.message
        );
        assert!(finding.message.contains("ProRes keeps 4:2:2"));
        let rgb = chroma_reduced(Some(format(Some([0, 0]), true)), &prores).expect("RGB");
        assert!(rgb.message.contains("RGB") && rgb.message.contains("writes 4:2:2"));
        assert!(!rgb.message.contains("ProRes keeps"), "{}", rgb.message);
        // As much colour, or more, or none at all: nothing to say.
        assert!(chroma_reduced(Some(format(Some([1, 1]), false)), &x264).is_none());
        assert!(chroma_reduced(Some(format(Some([2, 0]), false)), &x264).is_none());
        assert!(chroma_reduced(Some(format(Some([1, 0]), false)), &prores).is_none());
        assert!(chroma_reduced(Some(format(Some([0, 0]), false)), &enc("ffv1")).is_none());
        assert!(chroma_reduced(Some(format(None, false)), &x264).is_none());
        assert!(chroma_reduced(None, &x264).is_none());
    }

    fn enc(name: &str) -> VideoEncoder {
        VideoEncoder::new(Codec::of_encoder(name).unwrap(), name, Quality::High).unwrap()
    }

    #[test]
    fn lists_read_like_english() {
        let s = |v: &[&str]| v.iter().map(|x| (*x).to_string()).collect::<Vec<_>>();
        assert_eq!(and_list(&s(&["a"])), "a");
        assert_eq!(and_list(&s(&["a", "b", "c"])), "a, b and c");
        assert_eq!(or_list(&s(&["a", "b"])), "a or b");
        assert_eq!(containers_for(Codec::ProRes), ".mkv or .mov");
        assert_eq!(distance("hevc_nvec", "hevc_nvenc"), 1);
        assert_eq!(distance("", "abc"), 3);
    }

    #[test]
    fn hdr_needs_rank_encoders() {
        let hdr10 = Needs {
            bit_depth: 10,
            hdr_metadata: true,
        };
        assert!(hdr10.met_by(&enc("libx265")));
        assert!(hdr10.met_by(&enc("libsvtav1")));
        assert!(!hdr10.met_by(&enc("hevc_videotoolbox")));
        assert!(!hdr10.met_by(&enc("libx264")));
        let sdr = Needs {
            bit_depth: 8,
            hdr_metadata: false,
        };
        assert!(sdr.met_by(&enc("h264_videotoolbox")));
    }
}
