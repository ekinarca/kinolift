//! Media facts turned into protocol messages.

use kinolift_media::encode::{self, AudioPlan, StreamPlan, SubtitlePlan};
use kinolift_media::probe::{self, ProbeCard};
use kinolift_proto::{Finding, Severity, SourceSummary};
use std::fmt::Write as _;

/// A probe finding as a protocol finding.
pub fn finding(f: &probe::Finding) -> Finding {
    Finding {
        code: f.code.clone(),
        severity: match f.severity {
            probe::Severity::Info => Severity::Info,
            probe::Severity::Notice => Severity::Notice,
            probe::Severity::Warning => Severity::Warning,
        },
        message: f.message.clone(),
    }
}

/// The display size of the video: upright, square pixels.
pub fn display_size(card: &ProbeCard) -> (u32, u32) {
    let v = &card.video;
    let (w, h, sar) = if v.orientation.swaps_dimensions() {
        (v.height, v.width, (v.sar.den, v.sar.num))
    } else {
        (v.width, v.height, (v.sar.num, v.sar.den))
    };
    if sar.0 <= 0 || sar.1 <= 0 || sar.0 == sar.1 {
        return (w, h);
    }
    // Widen or narrow, never shrink lines: what players do.
    let width = (i64::from(w) * sar.0 + sar.1 / 2) / sar.1;
    (u32::try_from(width).unwrap_or(w), h)
}

/// The source as the user would describe it.
pub fn source(card: &ProbeCard) -> SourceSummary {
    let v = &card.video;
    let (display_width, display_height) = display_size(card);
    SourceSummary {
        path: card.path.clone(),
        size_bytes: card.size_bytes,
        container: card.container.format.clone(),
        codec: v.codec.clone(),
        width: v.width,
        height: v.height,
        display_width,
        display_height,
        bit_depth: v.bit_depth,
        frame_rate: v
            .avg_frame_rate
            .or(v.frame_rate)
            .map(probe::Rational::as_f64),
        duration_s: v.duration_s.or(card.container.duration_s),
        hdr: v.color.is_hdr(),
        audio_streams: card.audio.len(),
        subtitle_streams: card.subtitles.len(),
    }
}

fn audio_name(card: &ProbeCard, index: u32) -> String {
    card.audio.iter().find(|a| a.index == index).map_or_else(
        || format!("#{index}"),
        |a| {
            let mut name = format!("#{index} {}", a.codec);
            if let Some(lang) = a.language.as_deref().filter(|l| *l != "und") {
                let _ = write!(name, " ({lang})");
            }
            name
        },
    )
}

fn subtitle_name(card: &ProbeCard, index: u32) -> String {
    card.subtitles
        .iter()
        .find(|s| s.index == index)
        .map_or_else(
            || format!("#{index}"),
            |s| {
                let mut name = format!("#{index} {}", s.codec);
                if let Some(lang) = s.language.as_deref().filter(|l| *l != "und") {
                    let _ = write!(name, " ({lang})");
                }
                name
            },
        )
}

/// One line per audio stream: copied, or converted to what (losslessly,
/// or at what bit rate). Why a stream is converted is a finding of its own
/// where it matters (lossless audio made lossy, audio FFmpeg cannot copy).
pub fn audio_lines(card: &ProbeCard, plan: &StreamPlan) -> Vec<String> {
    plan.audio
        .iter()
        .map(|a| match a {
            AudioPlan::Copy { index } => format!("{} copied", audio_name(card, *index)),
            AudioPlan::Encode { index, codec, .. } if encode::is_lossless_audio(codec) => {
                format!(
                    "{} converted losslessly to {codec}",
                    audio_name(card, *index)
                )
            }
            AudioPlan::Encode {
                index,
                codec,
                bitrate,
            } => {
                let mut line = format!("{} converted to {codec}", audio_name(card, *index));
                if let Some(b) = bitrate {
                    let _ = write!(line, " at {b}");
                }
                line
            }
        })
        .collect()
}

/// One line per subtitle stream.
pub fn subtitle_lines(card: &ProbeCard, plan: &StreamPlan) -> Vec<String> {
    plan.subtitles
        .iter()
        .map(|s| match s {
            SubtitlePlan::Copy { index } => format!("{} copied", subtitle_name(card, *index)),
            SubtitlePlan::Convert { index, codec } => {
                format!("{} converted to {codec}", subtitle_name(card, *index))
            }
        })
        .collect()
}

/// One line per dropped stream.
pub fn dropped_lines(plan: &StreamPlan) -> Vec<String> {
    plan.dropped
        .iter()
        .map(|d| format!("#{}: {}", d.index, d.reason))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use kinolift_media::probe::card_from_json;
    use std::path::Path;

    fn plan(audio: Vec<AudioPlan>) -> StreamPlan {
        StreamPlan {
            audio,
            subtitles: Vec::new(),
            attachments: false,
            chapters: false,
            dropped: Vec::new(),
        }
    }

    #[test]
    fn audio_lines_say_what_the_audio_becomes() {
        let card = card_from_json(
            Path::new("film.m2ts"),
            0,
            r#"{"streams":[
                {"index":0,"codec_name":"h264","codec_type":"video","width":1920,"height":1080,"pix_fmt":"yuv420p","r_frame_rate":"24/1","avg_frame_rate":"24/1","time_base":"1/90000"},
                {"index":1,"codec_name":"pcm_bluray","codec_type":"audio","channels":6,"sample_rate":"48000"},
                {"index":2,"codec_name":"ac3","codec_type":"audio","channels":2,"sample_rate":"48000","tags":{"language":"eng"}}],
              "format":{"format_name":"mpegts"}}"#,
            None,
        )
        .unwrap();
        let encode = |index, codec: &str, bitrate: Option<&str>| AudioPlan::Encode {
            index,
            codec: codec.into(),
            bitrate: bitrate.map(str::to_string),
        };
        let lines = audio_lines(
            &card,
            &plan(vec![
                AudioPlan::Copy { index: 1 },
                encode(1, "pcm_s24le", None),
                encode(1, "flac", None),
                encode(2, "aac", Some("256k")),
                encode(2, "aac", None),
            ]),
        );
        assert_eq!(
            lines,
            [
                "#1 pcm_bluray copied",
                "#1 pcm_bluray converted losslessly to pcm_s24le",
                "#1 pcm_bluray converted losslessly to flac",
                "#2 ac3 (eng) converted to aac at 256k",
                "#2 ac3 (eng) converted to aac",
            ]
        );
    }
}
