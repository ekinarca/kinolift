//! `kinolift preview`: one frame before and after, with what the whole job
//! would take.

use crate::exit;
use crate::fmt;
use crate::output;
use crate::run_cmd::{self, RunOptions};
use crate::term::{errln, outln};
use crate::ui::{Ui, severity_mark};
use kinolift_engine::preview::{self, PngDepth, PngOptions, Preview, PreviewAt, PreviewSpec};
use kinolift_engine::{Engine, EngineError, Rgb48Image};
use kinolift_fast::Catalog;
use kinolift_media::{CancelToken, FfmpegTools};
use kinolift_proto::{Event, Finding, Stage};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Render one frame of a video as `kinolift run` would, and write it as a
/// PNG.
///
/// The frame is decoded, deinterlaced and upscaled exactly as in a job,
/// without analysing the whole video first. Prints how long the frame took
/// and an estimate of the whole job's time.
#[derive(Debug, clap::Args)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "command-line switches, each its own flag"
)]
pub struct PreviewArgs {
    /// The video to preview.
    input: PathBuf,
    /// The moment to show: seconds (`12.5`) or minutes and seconds
    /// (`1:02.5`, `1:02:03`) after the video's first frame. Default: a tenth
    /// of the way in.
    #[arg(long, value_name = "TIME", value_parser = parse_time)]
    at: Option<f64>,
    /// The PNG to write. Default: <input name>.kinolift-preview.png next to
    /// the input.
    #[arg(short, long, value_name = "FILE")]
    output: Option<PathBuf>,
    /// The source on the left and the result on the right, at the same
    /// size.
    #[arg(long, conflicts_with = "split")]
    side_by_side: bool,
    /// One picture: the source's left half, the result's right half.
    #[arg(long)]
    split: bool,
    /// Preview the video stream with this index, as `kinolift run` takes
    /// it.
    #[arg(long, value_name = "INDEX")]
    video_stream: Option<u32>,
    /// Never deinterlace, as `kinolift run` takes it.
    #[arg(long)]
    no_deinterlace: bool,
    /// What is done to the frame: the model and size options of
    /// `kinolift run`, which they mean here as they do there.
    #[command(flatten)]
    restore: crate::ModelArgs,
    /// Replace the PNG if it exists.
    #[arg(long)]
    overwrite: bool,
    /// Print the result as one JSON document on stdout (an error as
    /// {"error": {...}}).
    #[arg(long)]
    json: bool,
}

impl PreviewArgs {
    /// The model and size options, as `kinolift run` takes them.
    pub(crate) fn restore(&self) -> &crate::ModelArgs {
        &self.restore
    }
}

/// Seconds from `12.5`, `1:02.5` or `1:02:03.5`.
fn parse_time(text: &str) -> Result<f64, String> {
    let bad = || format!("{text:?} is not a time: give seconds (12.5) or minutes:seconds (1:02.5)");
    let parts: Vec<&str> = text.trim().split(':').collect();
    if parts.len() > 3 || parts.iter().any(|p| p.trim().is_empty()) {
        return Err(bad());
    }
    let mut seconds = 0.0;
    for (i, part) in parts.iter().enumerate() {
        let last = i + 1 == parts.len();
        let value: f64 = part.trim().parse().map_err(|_| bad())?;
        if !value.is_finite() || value < 0.0 || (!last && value.fract() != 0.0) {
            return Err(bad());
        }
        if i > 0 && value >= 60.0 {
            return Err(bad());
        }
        seconds = seconds * 60.0 + value;
    }
    Ok(seconds)
}

/// What the PNG shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    /// The processed frame.
    Restored,
    /// Source left, result right.
    SideBySide,
    /// Source's left half, result's right half.
    Split,
}

/// The picture `layout` asks for, from a preview's two frames.
///
/// # Errors
///
/// Only when the frames differ in size, which a preview's never do.
pub fn compose(preview: &Preview, layout: Layout) -> Result<Rgb48Image, EngineError> {
    match layout {
        Layout::Restored => Ok(preview.after.clone()),
        Layout::SideBySide => preview::side_by_side(&preview.before, &preview.after),
        Layout::Split => preview::split(&preview.before, &preview.after),
    }
}

/// `NAME.kinolift-preview.png` next to the input `NAME.ext`.
fn default_output(input: &Path) -> PathBuf {
    let mut name = input
        .file_stem()
        .map_or_else(|| "preview".into(), std::ffi::OsStr::to_os_string);
    name.push(".kinolift-preview.png");
    input.with_file_name(name)
}

/// Checks the PNG's name: it ends in `.png`.
fn check_png_name(output: &Path) -> Result<(), EngineError> {
    let png = output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("png"));
    if !png {
        return Err(EngineError::InvalidRequest {
            code: "invalid_option",
            message: format!("{} is not a .png file name", output.display()),
            hint: "The preview is written as PNG: give a file name that ends in .png.".into(),
        });
    }
    Ok(())
}

/// The result, as `--json` prints it.
#[derive(Debug, Serialize)]
struct Document<'a> {
    /// The PNG written.
    output: &'a Path,
    /// What it shows.
    layout: Layout,
    /// Its size in pixels (square pixels).
    width: u32,
    height: u32,
    /// The moment shown, seconds after the first frame.
    time_s: f64,
    /// The frame's index in the job's output.
    frame: u64,
    /// Whether `frame` is exact (otherwise the source's frame rate varies,
    /// and it is the time × the rate the file states).
    frame_exact: bool,
    /// The decoded frame's size.
    input_width: u32,
    input_height: u32,
    /// The processed frame's size.
    output_width: u32,
    output_height: u32,
    /// What processed it.
    processor: &'a str,
    /// The deinterlacing filter, when one runs.
    deinterlace: Option<&'a str>,
    timing: &'a preview::PreviewTiming,
    estimate: Option<&'a preview::JobEstimate>,
    findings: &'a [Finding],
    source: &'a kinolift_proto::SourceSummary,
}

/// What happens now, for people watching a slow step.
fn stage_text(stage: Stage) -> Option<&'static str> {
    Some(match stage {
        Stage::Probe => "Reading the video…",
        Stage::Prepare => "Loading the model…",
        Stage::Scan => "Checking for interlacing…",
        Stage::Analyze => "Finding the frame…",
        Stage::Render => "Rendering the frame…",
        _ => return None,
    })
}

/// `kinolift preview`; returns the exit code.
pub fn run(args: PreviewArgs, tools: Result<FfmpegTools, EngineError>, catalog: Catalog) -> u8 {
    let json = args.json;
    let ui = Ui::stderr();
    let cancel = CancelToken::new();
    // Not as a stream of events: a second Ctrl-C says so on stderr, and
    // stdout keeps one JSON document or none.
    crate::interrupt::install(&cancel, false, &ui);
    match preview(args, tools, catalog, &cancel, &ui) {
        Ok(code) => code,
        Err(e) if matches!(e, EngineError::Cancelled) => {
            output::error(e.info(), json);
            exit::CANCELLED
        }
        Err(e) => output::error(e.info(), json),
    }
}

fn preview(
    args: PreviewArgs,
    tools: Result<FfmpegTools, EngineError>,
    catalog: Catalog,
    cancel: &CancelToken,
    ui: &Ui,
) -> Result<u8, EngineError> {
    let layout = if args.side_by_side {
        Layout::SideBySide
    } else if args.split {
        Layout::Split
    } else {
        Layout::Restored
    };
    let png = args
        .output
        .clone()
        .unwrap_or_else(|| default_output(&args.input));
    check_png_name(&png)?;
    // Where the PNG goes is checked before the model loads and the frame
    // renders, as a job checks its output.
    preview::check_png_output(&args.input, &png, args.overwrite)?;
    let mut options = RunOptions {
        video_stream: args.video_stream,
        no_deinterlace: args.no_deinterlace,
        ..RunOptions::new(&args.input)
    };
    args.restore.apply(&mut options);
    let prepared = run_cmd::prepare(options, catalog)?;
    let engine = Engine::new(tools?);
    let spec = PreviewSpec {
        input: prepared.spec.input.clone(),
        video_stream: prepared.spec.video_stream,
        at: args.at.map_or(PreviewAt::Default, PreviewAt::Seconds),
        deinterlace: prepared.spec.deinterlace,
    };
    let chatty = !args.json && console::Term::stderr().is_term();
    let result = engine.preview(
        &spec,
        prepared.frames.into_prepare(),
        cancel,
        &mut |event| {
            if let Event::Stage { stage } = event
                && chatty
                && let Some(text) = stage_text(stage)
            {
                errln!("{}", ui.dim(text));
            }
        },
    )?;
    let picture = compose(&result, layout)?;
    let (width, height) = preview::write_png(
        engine.tools(),
        &picture,
        &png,
        &PngOptions {
            depth: PngDepth::Sixteen,
            max_width: None,
            color: Some(result.color),
            overwrite: args.overwrite,
        },
        cancel,
    )?;
    if args.json {
        return Ok(output::json(&Document {
            output: &png,
            layout,
            width,
            height,
            time_s: result.time_s,
            frame: result.frame,
            frame_exact: result.frame_exact,
            input_width: result.input_size.0,
            input_height: result.input_size.1,
            output_width: result.after.width,
            output_height: result.after.height,
            processor: &result.processor,
            deinterlace: result.deinterlace.as_deref(),
            timing: &result.timing,
            estimate: result.estimate.as_ref(),
            findings: &result.findings,
            source: &result.source,
        }));
    }
    print(&result, &png, layout, (width, height), &Ui::stdout());
    Ok(exit::OK)
}

fn print(result: &Preview, png: &Path, layout: Layout, (width, height): (u32, u32), ui: &Ui) {
    let shows = match layout {
        Layout::Restored => "the result",
        Layout::SideBySide => "source left, result right",
        Layout::Split => "source left half, result right half",
    };
    outln!(
        "{} {}  {}",
        ui.good("Wrote"),
        ui.bold(&png.display().to_string()),
        ui.dim(&format!("{width}×{height}, {shows}, 16-bit"))
    );
    outln!(
        "  {}  {} ({}frame {}) · {}×{} → {}×{}",
        ui.label("Frame     "),
        moment(result.time_s),
        if result.frame_exact { "" } else { "about " },
        fmt::count(result.frame),
        result.input_size.0,
        result.input_size.1,
        result.after.width,
        result.after.height
    );
    outln!("  {}  {}", ui.label("Processor "), result.processor);
    if let Some(filter) = &result.deinterlace {
        outln!("  {}  {}", ui.label("Deinterlace"), filter);
    }
    let t = &result.timing;
    let steady = if t.timed_frames == 0 {
        String::new()
    } else {
        format!(", then {} s per frame", trimmed(t.per_frame_s, 3))
    };
    outln!(
        "  {}  set up in {} s · frame found in {} s · first frame {} s{steady}",
        ui.label("Timing    "),
        trimmed(t.prepare_s, 2),
        trimmed(t.decode_s, 2),
        trimmed(t.first_frame_s, 3),
    );
    match &result.estimate {
        Some(e) => {
            outln!(
                "  {}  {}about {} for the whole video ({} for the model, {} for the analysis)",
                ui.label("Estimate  "),
                if e.rate_varies { "at most " } else { "" },
                fmt::duration(e.total_s),
                fmt::duration(e.render_s),
                e.analysis_s.map_or_else(|| "?".into(), fmt::duration),
            );
            outln!(
                "  {}  {}",
                ui.label("          "),
                ui.dim(&format!("How it is estimated: {}", e.method))
            );
        }
        None => outln!(
            "  {}  none: the video does not state its length",
            ui.label("Estimate  ")
        ),
    }
    for f in &result.findings {
        outln!("  {} {}", severity_mark(ui, f.severity), f.message);
    }
}

/// A moment to the millisecond: `12.48 s`, or `1:02:03 (3723.48 s)`.
fn moment(seconds: f64) -> String {
    let exact = format!("{} s", trimmed(seconds, 3));
    if seconds < 60.0 {
        exact
    } else {
        format!("{} ({exact})", fmt::duration(seconds))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_are_read_as_people_write_them() {
        assert_eq!(parse_time("12.5"), Ok(12.5));
        assert_eq!(parse_time("0"), Ok(0.0));
        assert_eq!(parse_time("1:02.5"), Ok(62.5));
        assert_eq!(parse_time("1:02:03"), Ok(3723.0));
        for bad in [
            "", "-1", "1:60", "1.5:00", "a", "1::2", "1:2:3:4", "inf", "NaN",
        ] {
            assert!(parse_time(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_default_png_sits_next_to_the_input() {
        assert_eq!(
            default_output(Path::new("films/a.b.mkv")),
            PathBuf::from("films/a.b.kinolift-preview.png")
        );
    }

    #[test]
    fn only_png_names_are_taken() {
        assert!(check_png_name(Path::new("a.PNG")).is_ok());
        let err = check_png_name(Path::new("a.jpg")).unwrap_err();
        assert_eq!(err.code(), "invalid_option");
    }
}
