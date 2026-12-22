//! `kinolift probe`: what is in a file and how Kinolift will treat it.

use crate::exit;
use crate::fmt;
use crate::hints;
use crate::output;
use crate::term::outln;
use crate::ui::{Ui, severity_mark};
use kinolift_engine::{EngineError, probe_source_with, summary};
use kinolift_media::FfmpegTools;
use kinolift_media::probe::{Orientation, ProbeCard, ProbeOptions};
use std::fmt::Write as _;
use std::path::Path;

/// Probe `path`, describing `video_stream` when one is named, and print the
/// card (as JSON with `json`); returns the exit code. Errors are printed
/// too: as a JSON document on stdout with `json`.
pub fn run(
    tools: Result<FfmpegTools, EngineError>,
    path: &Path,
    video_stream: Option<u32>,
    json: bool,
) -> u8 {
    let options = ProbeOptions { video_stream };
    let card = tools.and_then(|tools| probe_source_with(&tools, path, &options));
    match card {
        Ok(card) if json => output::json(&card),
        Ok(card) => {
            print_card(&card, &Ui::stdout());
            exit::OK
        }
        Err(e) => output::error(e.info(), json),
    }
}

fn orientation_text(o: Orientation) -> Option<&'static str> {
    Some(match o {
        Orientation::Upright => return None,
        Orientation::Clockwise => "rotated 90° clockwise",
        Orientation::CounterClockwise => "rotated 90° counter-clockwise",
        Orientation::HalfTurn => "upside down",
        Orientation::ClockwiseFlip => "rotated 90° clockwise and mirrored",
        Orientation::CounterClockwiseFlip => "rotated 90° counter-clockwise and mirrored",
        Orientation::MirrorHorizontal => "mirrored left to right",
        Orientation::MirrorVertical => "mirrored top to bottom",
        Orientation::Unsupported => "rotated by an angle that is not a quarter turn",
    })
}

fn print_card(card: &ProbeCard, ui: &Ui) {
    let v = &card.video;
    let s = summary::source(card);
    outln!(
        "{}  {}",
        ui.bold(&card.path.display().to_string()),
        ui.dim(&format!(
            "{} · {}",
            fmt::size(card.size_bytes),
            card.container.format
        ))
    );

    // The stream's index, as for the other streams: what --video-stream
    // takes.
    let mut line = format!(
        "#{} {} {}",
        v.index,
        v.codec,
        v.profile.as_deref().unwrap_or("")
    )
    .trim()
    .to_string();
    let _ = write!(line, " · {}×{} · {}-bit", v.width, v.height, v.bit_depth);
    if let Some(r) = s.frame_rate {
        let _ = write!(line, " · {} fps", fmt::rate(r));
    }
    if let Some(d) = s.duration_s {
        let _ = write!(line, " · {}", fmt::duration(d));
    }
    if let Some(n) = v.frames_hint {
        let _ = write!(line, " · {n} frames");
    }
    outln!("{}  {line}", ui.label("Video   "));
    outln!("          {}", colour_line(card));
    if (s.display_width, s.display_height) != (v.width, v.height)
        || v.orientation != Orientation::Upright
    {
        let mut shown = format!("shown as {}×{}", s.display_width, s.display_height);
        if let Some(o) = orientation_text(v.orientation) {
            let _ = write!(shown, " ({o})");
        }
        if v.sar.num != v.sar.den {
            let _ = write!(shown, ", pixel aspect {}:{}", v.sar.num, v.sar.den);
        }
        outln!("          {shown}");
    }

    for a in &card.audio {
        let mut line = format!("#{} {}", a.index, a.codec);
        if let Some(rate) = a.sample_rate {
            let _ = write!(line, " · {} kHz", f64::from(rate) / 1000.0);
        }
        match (a.layout.as_deref().filter(|l| !l.is_empty()), a.channels) {
            (Some(layout), _) => {
                let _ = write!(line, " · {layout}");
            }
            (None, Some(ch)) => {
                let _ = write!(line, " · {ch} ch");
            }
            (None, None) => {}
        }
        push_lang(&mut line, a.language.as_deref(), a.title.as_deref());
        outln!("{}  {line}", ui.label("Audio   "));
    }
    for t in &card.subtitles {
        let mut line = format!("#{} {}", t.index, t.codec);
        if t.bitmap {
            line.push_str(" (bitmap)");
        }
        if t.forced {
            line.push_str(" · forced");
        }
        push_lang(&mut line, t.language.as_deref(), t.title.as_deref());
        outln!("{}  {line}", ui.label("Subtitle"));
    }
    for o in &card.others {
        outln!(
            "{}  #{} {} {}",
            ui.label("Other   "),
            o.index,
            o.kind,
            o.codec
        );
    }
    if !card.chapters.is_empty() {
        outln!("{}  {}", ui.label("Chapters"), card.chapters.len());
    }
    if !card.findings.is_empty() {
        outln!();
        for f in &card.findings {
            let f = summary::finding(f);
            outln!("{} {}", severity_mark(ui, f.severity), f.message);
            if let Some(advice) = hints::for_finding(&f.code) {
                outln!("    {}", ui.dim(advice));
            }
        }
    }
}

/// Colour description and HDR metadata.
fn colour_line(card: &ProbeCard) -> String {
    let v = &card.video;
    let c = &v.color;
    let mut colour = format!(
        "{} / {} / {}, {} range",
        c.primaries.value.ffmpeg_name(),
        c.transfer.value.ffmpeg_name(),
        c.matrix.value.ffmpeg_name(),
        c.range.value.ffmpeg_name()
    );
    if c.any_inferred() {
        colour.push_str(" (partly inferred)");
    }
    if let Some(hdr) = &v.hdr {
        if let Some(md) = &hdr.mastering_display {
            let _ = write!(colour, " · mastered at {} nits", md.max_luminance / 10_000);
        }
        if let Some(cll) = hdr.max_cll {
            let _ = write!(colour, " · MaxCLL {cll}");
        }
        if hdr.dolby_vision {
            colour.push_str(" · Dolby Vision");
        }
    }
    colour
}

fn push_lang(line: &mut String, lang: Option<&str>, title: Option<&str>) {
    if let Some(l) = lang.filter(|l| *l != "und") {
        let _ = write!(line, " · {l}");
    }
    if let Some(t) = title {
        let _ = write!(line, " · “{t}”");
    }
}
