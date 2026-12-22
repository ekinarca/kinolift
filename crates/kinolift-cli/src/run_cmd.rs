//! `kinolift run`: process one video, with live progress or NDJSON events.

use crate::device::Device;
use crate::exit;
use crate::fmt;
use crate::hints;
use crate::stream;
use crate::term::{self, errln};
use crate::ui::{Ui, severity_mark};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use kinolift_engine::{
    DeinterlaceMode, EmergencyCleanup, Engine, EngineError, FrameProcessor, Identity, JobSpec,
    Prepare, ProcessorError, RESUME_ADVICE, with_setup_findings,
};
use kinolift_fast::request::{self, SizePlan};
use kinolift_fast::{
    Catalog, DEFAULT_ALIAS, FastConfig, FastUpscaler, FitBox, Resampler, SizeRequest,
};
use kinolift_media::CancelToken;
use kinolift_media::encode::{Codec, Quality};
use kinolift_media::probe::ProbeCard;
use kinolift_ncnn::Precision;
use kinolift_proto::{ErrorInfo, Event, JobReport, ProgressInfo, RenderPlan, SourceSummary, Stage};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// `--model none`: no restoration.
pub const NO_MODEL: &str = "none";

/// What happens to the frames: what [`prepare`] makes of a job's model and
/// size options.
#[derive(Debug)]
pub enum Frames {
    /// Nothing: the video is re-encoded at its own size (`--model none`).
    Kept,
    /// Resized without a model (`--model none` with `--scale` or `--to`).
    Resized(SizeRequest),
    /// Restored and resized by a model.
    Restored(Upscale),
}

impl Frames {
    /// The job's prepare stage: the processor these frames go through,
    /// built once the source is probed. A job ([`execute`]) and a preview
    /// build it alike, so that a preview shows the frame the job renders.
    pub fn into_prepare(self) -> Prepare<'static> {
        match self {
            Frames::Restored(upscale) => Box::new(move |card| upscale.load(card)),
            Frames::Resized(size) => Box::new(move |card| resampler(card, size)),
            Frames::Kept => Box::new(|_| Ok(Box::new(Identity) as Box<dyn FrameProcessor>)),
        }
    }
}

/// Restoration settings of a job.
#[derive(Debug)]
pub struct Upscale {
    /// A family name, a model name or a sidecar path.
    pub model: String,
    /// How big the output should be.
    pub size: SizeRequest,
    /// Denoise strength for a model with a weak-denoise twin.
    pub denoise: Option<f32>,
    /// Where models are looked up.
    pub catalog: Catalog,
    /// Device.
    pub device: Device,
    /// Tile side override.
    pub tile: Option<u32>,
    /// Tiles at the same time; `None` lets the fast tier choose.
    pub concurrency: Option<usize>,
    /// Precision; `None` lets the fast tier choose for the device.
    pub precision: Option<Precision>,
}

impl Upscale {
    /// Choose the output size and the model for `card`'s video, and load
    /// the model; runs inside the job's prepare stage.
    fn load(self, card: &ProbeCard) -> Result<Box<dyn FrameProcessor>, ProcessorError> {
        let plan = SizePlan::for_card(card, self.size)?;
        let choice = request::choose_model(&self.catalog, &self.model, &plan)?;
        // Only now, with the model found, is the Vulkan driver looked for
        // (and loaded), and only when the GPU may be used.
        let chosen = self.device.choose()?;
        let config = FastConfig {
            device: chosen.choice,
            driver: chosen.driver,
            precision: self.precision,
            tile: self.tile,
            concurrency: self.concurrency,
            denoise: self.denoise,
            resize: Some(plan.resize()),
            label: choice.alias.map(str::to_string),
            sar: Some(plan.size.sar),
            ..FastConfig::new(choice.sidecar)
        };
        let upscaler = FastUpscaler::new(&config).map_err(ProcessorError::from)?;
        // ncnn's device list stayed open until the upscaler joined it.
        drop(chosen.instance);
        let mut findings = chosen.findings;
        findings.extend(plan.findings());
        Ok(with_setup_findings(Box::new(upscaler), findings))
    }
}

/// The processor that resizes `card`'s video to `size` without a model:
/// none at all when the frames stay as they are.
fn resampler(
    card: &ProbeCard,
    size: SizeRequest,
) -> Result<Box<dyn FrameProcessor>, ProcessorError> {
    let plan = SizePlan::for_card(card, size)?;
    if plan.is_unchanged() {
        return Ok(Box::new(Identity));
    }
    Ok(Box::new(
        Resampler::new(plan.resize()).with_sar(plan.size.sar),
    ))
}

/// Run `spec` with its frames processed as `frames` says; every event goes
/// to `emit`.
///
/// # Errors
///
/// As [`Engine::run_prepared`].
pub fn execute(
    engine: &Engine,
    spec: &JobSpec,
    frames: Frames,
    cancel: &CancelToken,
    emit: &mut dyn FnMut(Event),
) -> Result<JobReport, EngineError> {
    match frames {
        Frames::Kept => engine.run(spec, cancel, emit),
        frames => engine.run_prepared(spec, frames.into_prepare(), cancel, emit),
    }
}

/// A job's options as every front end takes them: `kinolift run` and
/// `kinolift preview` from their command lines, the MCP server's
/// `start_job` and `preview_frame` from their arguments. [`prepare`] turns
/// them into what the engine runs, the same way for all of them.
#[derive(Debug, Clone, PartialEq)]
pub struct RunOptions {
    /// The video to process.
    pub input: PathBuf,
    /// The video stream to restore; `None` for the default one.
    pub video_stream: Option<u32>,
    /// The output file; `None` for `<input name>.kinolift.mkv` next to the
    /// input.
    pub output: Option<PathBuf>,
    /// The video codec; `None` for the best that works here.
    pub codec: Option<Codec>,
    /// A specific FFmpeg encoder.
    pub encoder: Option<String>,
    /// How hard to compress.
    pub quality: Quality,
    /// Never deinterlace.
    pub no_deinterlace: bool,
    /// Replace an existing output.
    pub overwrite: bool,
    /// The model: a family, a name or a sidecar path; [`NO_MODEL`] for
    /// none; `None` for the default family ([`DEFAULT_ALIAS`]).
    pub model: Option<String>,
    /// Where the model runs; `None` for auto.
    pub device: Option<Device>,
    /// Largest tile side in pixels, 48 to 8192.
    pub tile: Option<u32>,
    /// Tiles at the same time, 1 to 8.
    pub concurrency: Option<u8>,
    /// Number format inside the model; `None` lets the device choose.
    pub precision: Option<Precision>,
    /// Make the picture this many times larger, 1 to 4 (`--scale`).
    pub scale: Option<u32>,
    /// Make the picture as large as fits this box (`--to`).
    pub to: Option<FitBox>,
    /// How much noise and grain to remove, 0 to 1 (`--denoise`), for a
    /// model with a weak-denoise twin.
    pub denoise: Option<f32>,
    /// Start over instead of resuming an interrupted job (`--restart`).
    pub restart: bool,
}

impl RunOptions {
    /// The options of `kinolift run INPUT` with no flags.
    pub fn new(input: impl Into<PathBuf>) -> Self {
        Self {
            input: input.into(),
            video_stream: None,
            output: None,
            codec: None,
            encoder: None,
            quality: Quality::High,
            no_deinterlace: false,
            overwrite: false,
            model: None,
            device: None,
            tile: None,
            concurrency: None,
            precision: None,
            scale: None,
            to: None,
            denoise: None,
            restart: false,
        }
    }

    /// The size these options ask for; `None` when they leave it to the
    /// default.
    fn size(&self) -> Option<SizeRequest> {
        match (self.scale, self.to) {
            (Some(n), _) => Some(SizeRequest::Scale(n)),
            (None, Some(fit)) => Some(SizeRequest::Fit(fit)),
            (None, None) => None,
        }
    }
}

/// What [`prepare`] makes of [`RunOptions`].
#[derive(Debug)]
pub struct Prepared {
    /// The engine's request.
    pub spec: JobSpec,
    /// What happens to the frames.
    pub frames: Frames,
}

/// Valid sides for `tile`, as `--tile` takes them.
pub const TILE_RANGE: std::ops::RangeInclusive<u32> = 48..=8192;

/// Valid counts for `concurrency`, as `--concurrency` takes them.
pub const CONCURRENCY_RANGE: std::ops::RangeInclusive<u8> = 1..=8;

/// Valid factors for `scale`, as `--scale` takes them.
pub const SCALE_RANGE: std::ops::RangeInclusive<u32> = 1..=4;

fn invalid(code: &'static str, message: String, hint: &str) -> EngineError {
    EngineError::InvalidRequest {
        code,
        message,
        hint: hint.to_string(),
    }
}

/// The models that take a denoise strength, for a message that refuses
/// one: `none` when nothing installed does.
pub fn denoise_models_text(catalog: &Catalog) -> String {
    let able = request::denoise_models(catalog);
    if able.is_empty() {
        "none is installed; the general model's pack includes its twin".to_string()
    } else {
        format!("models that can: {}", able.join(", "))
    }
}

/// Check the values of `options` that the command line's parser checks
/// for the CLI but nothing checks for the MCP server's arguments.
fn check_values(options: &RunOptions) -> Result<(), EngineError> {
    if let Some(tile) = options.tile
        && !TILE_RANGE.contains(&tile)
    {
        return Err(invalid(
            "invalid_option",
            format!("a tile side of {tile} pixels is out of range"),
            "Give a tile side from 48 to 8192 pixels, or leave it out to size tiles from the device's memory.",
        ));
    }
    if let Some(n) = options.concurrency
        && !CONCURRENCY_RANGE.contains(&n)
    {
        return Err(invalid(
            "invalid_option",
            format!("{n} tiles at the same time is out of range"),
            "Give 1 to 8 tiles at the same time, or leave it out.",
        ));
    }
    if let Some(n) = options.scale
        && !SCALE_RANGE.contains(&n)
    {
        return Err(invalid(
            "invalid_option",
            format!("a scale of {n} is out of range"),
            "Give a scale from 1 to 4, or a size to fit (720p, 1080p, 4k or WxH), or neither for twice the size within 4K.",
        ));
    }
    if options.scale.is_some() && options.to.is_some() {
        return Err(invalid(
            "invalid_option",
            "a scale and a size to fit both choose the output size".into(),
            "Give one of them, or neither for twice the size within 4K.",
        ));
    }
    if let Some(d) = options.denoise
        && !(d.is_finite() && (0.0..=1.0).contains(&d))
    {
        return Err(invalid(
            "invalid_option",
            format!("a denoise strength of {d} is out of range"),
            "Give a strength from 0 (keeps the most grain) to 1 (removes the most).",
        ));
    }
    Ok(())
}

/// Turn `options` into the job the engine runs, with models looked up in
/// `catalog`. The command line has checked its flags already (and words
/// its own usage errors); options from elsewhere (the MCP server) are
/// checked here the same way.
///
/// # Errors
///
/// `invalid_option` for a value out of range, two sizes, or a denoise
/// strength for a model that takes none; `option_needs_model` for a model
/// setting with the model `none`.
pub fn prepare(options: RunOptions, catalog: Catalog) -> Result<Prepared, EngineError> {
    check_values(&options)?;
    let model = options
        .model
        .clone()
        .unwrap_or_else(|| DEFAULT_ALIAS.to_string());
    let size = options.size();
    if model == NO_MODEL {
        let given: Vec<&str> = [
            ("denoise", options.denoise.is_some()),
            ("device", options.device.is_some()),
            ("tile", options.tile.is_some()),
            ("concurrency", options.concurrency.is_some()),
            ("precision", options.precision.is_some()),
        ]
        .iter()
        .filter(|g| g.1)
        .map(|g| g.0)
        .collect();
        if !given.is_empty() {
            return Err(invalid(
                "option_needs_model",
                format!(
                    "{} {} a model, and the model none restores nothing",
                    given.join(", "),
                    if given.len() == 1 {
                        "sets up"
                    } else {
                        "set up"
                    }
                ),
                "Name a model, or leave these settings out.",
            ));
        }
    } else if options.denoise.is_some() && request::takes_denoise(&catalog, &model) == Some(false) {
        return Err(invalid(
            "invalid_option",
            format!(
                "a denoise strength needs a model that blends in a weak-denoise twin, and {model} has none; {}",
                denoise_models_text(&catalog)
            ),
            "Leave the denoise strength out, or choose the general model.",
        ));
    }
    let output = options
        .output
        .unwrap_or_else(|| crate::default_output(&options.input));
    let spec = JobSpec {
        input: options.input,
        video_stream: options.video_stream,
        output,
        codec: options.codec,
        encoder: options.encoder,
        quality: options.quality,
        deinterlace: if options.no_deinterlace {
            DeinterlaceMode::Off
        } else {
            DeinterlaceMode::Auto
        },
        overwrite: options.overwrite,
        restart: options.restart,
        segment_frames: None,
    };
    let frames = if model == NO_MODEL {
        size.map_or(Frames::Kept, Frames::Resized)
    } else {
        Frames::Restored(Upscale {
            model,
            size: size.unwrap_or_default(),
            denoise: options.denoise,
            catalog,
            device: options.device.unwrap_or_default(),
            tile: options.tile,
            concurrency: options.concurrency.map(usize::from),
            precision: options.precision,
        })
    };
    Ok(Prepared { spec, frames })
}

/// The event with the CLI's advice in it; `named_encoder` says whether the
/// job names its encoder with `--encoder`.
fn advised(event: Event, named_encoder: bool) -> Event {
    match event {
        Event::Failed(info) => Event::Failed(advice_for_job(info, named_encoder)),
        Event::Finding(mut f) if f.code == RESUMABLE => {
            f.message = for_the_command(&f.message);
            Event::Finding(f)
        }
        other => other,
    }
}

/// The finding of a stopped job that kept work for the next run.
const RESUMABLE: &str = "resumable";

/// The CLI's advice for a job's failure. The engine ends a stopped job's
/// advice by saying how to resume it; the CLI's own advice for the code
/// replaces the engine's, so that sentence is set aside and put back, in
/// the CLI's words.
fn advice_for_job(mut info: ErrorInfo, named_encoder: bool) -> ErrorInfo {
    let resume = info.hint.as_deref().and_then(|hint| {
        hint.find(RESUME_ADVICE)
            .map(|at| (hint[..at].trim_end().to_string(), hint[at..].to_string()))
    });
    if let Some((rest, _)) = &resume {
        info.hint = (!rest.is_empty()).then(|| rest.clone());
    }
    let mut info = hints::apply_to_job(info, named_encoder);
    match info.code.as_str() {
        // The engine's advice speaks of the job's settings in general.
        "job_mismatch" => info.hint = Some(JOB_MISMATCH_ADVICE.into()),
        // The engine's advice is the right one; only restarting is said in
        // this command line's words.
        "job_newer" | "job_version_changed" | "job_encoder_gone" => {
            info.hint = info.hint.as_deref().map(restart_for_the_command);
        }
        _ => {}
    }
    if let Some((_, sentence)) = resume {
        let sentence = for_the_command(&sentence);
        info.hint = Some(match info.hint {
            Some(hint) => format!("{hint} {sentence}"),
            None => sentence,
        });
    }
    info
}

/// What to do about a job that differs from the unfinished one.
const JOB_MISMATCH_ADVICE: &str = "Run the command with the settings the job was started with to resume it, or add --restart to start over, which discards the work it kept.";

/// The engine's words for restarting a job, as this command line says
/// them.
fn restart_for_the_command(text: &str) -> String {
    text.replace(
        "Restart the job to start over",
        "Add --restart to start over",
    )
    .replace("restart it to start over", "add --restart to start over")
}

/// The engine's words for running a job again, as this command line says
/// them.
fn for_the_command(text: &str) -> String {
    let lower = RESUME_ADVICE.to_lowercase();
    text.replace(RESUME_ADVICE, "Run the same command again")
        .replace(&lower, "run the same command again")
        .replace(
            "running the same job again",
            "running the same command again",
        )
        .replace(
            "Running the same job again",
            "Running the same command again",
        )
}

/// The exit code for how the job ended, once that has been reported. The
/// job's events and an immediate exit's own report all go out under this
/// lock: only the first report of how the job ended appears, nothing
/// follows it, and an immediate exit after the job reported exits with the
/// code for that report.
static REPORTED: Mutex<Option<u8>> = Mutex::new(None);

/// The exit code a job's last event stands for; `None` for other events.
fn exit_code(event: &Event) -> Option<u8> {
    match event {
        Event::Done(_) => Some(exit::OK),
        Event::Failed(info) => Some(match info.code.as_str() {
            "cancelled" => exit::CANCELLED,
            "verify_failed" => exit::VERIFY_FAILED,
            _ => exit::FAILED,
        }),
        _ => None,
    }
}

/// Show `event` with `show`, unless how the job ended has been reported.
fn report(event: &Event, show: impl FnOnce(&Event)) {
    let mut reported = REPORTED.lock().unwrap_or_else(PoisonError::into_inner);
    if reported.is_some() {
        return;
    }
    show(event);
    *reported = exit_code(event);
}

/// Run `spec`, printing events as NDJSON (`json`) or for people. Either way
/// the outcome has been reported when this returns.
pub fn run(
    engine: &Engine,
    spec: &JobSpec,
    frames: Frames,
    cancel: &CancelToken,
    json: bool,
    ui: &Ui,
) -> Result<JobReport, EngineError> {
    let named_encoder = spec.encoder.is_some();
    if json {
        execute(engine, spec, frames, cancel, &mut |event| {
            report(&advised(event, named_encoder), stream::send);
        })
    } else {
        let mut view = HumanView::new(ui.clone());
        let result = execute(engine, spec, frames, cancel, &mut |event| {
            report(&advised(event, named_encoder), |e| view.show(e));
        });
        view.close();
        result
    }
}

/// Report a failure that happened before the job could start (no FFmpeg).
pub fn report_early(info: ErrorInfo, json: bool, ui: &Ui) {
    report(&Event::Failed(hints::apply(info)), |event| {
        if json {
            stream::send(event);
        } else if let Event::Failed(info) = event {
            HumanView::new(ui.clone()).failed(info);
        }
    });
}

/// Report a job that an immediate exit stopped, after `cleanup`: the output
/// it kept, written in full but not checked, as a stop during the check is
/// reported; else that it was stopped; and the unfinished files that could
/// not be removed. Nothing is reported when the job has reported how it
/// ended already. Returns the exit code for what was reported.
pub fn report_quit(cleanup: &EmergencyCleanup, json: bool, ui: &Ui) -> u8 {
    let mut reported = REPORTED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(code) = *reported {
        return code;
    }
    // One job per process here; the engine allows for more.
    let kept = cleanup.kept.first();
    let left = (!cleanup.left.is_empty()).then(|| {
        let left: Vec<String> = cleanup.left.iter().map(|p| shown(p)).collect();
        left.join(", ")
    });
    if json {
        let error = match kept {
            Some(report) => EngineError::VerifyInterrupted(Box::new(report.clone())),
            None => EngineError::Cancelled,
        };
        let mut info = hints::apply(error.info());
        if let Some(left) = &left {
            let _ = write!(
                info.message,
                "; these unfinished files could not be removed: {left}"
            );
        }
        stream::end_with(info);
    } else {
        term::clear_bar();
        let stopped = ui.warn("Stopped at once:");
        match (kept, &left) {
            (Some(report), _) => errln!(
                "{stopped} {} was written in full, but not checked.",
                shown(&report.output)
            ),
            (None, None) => errln!("{stopped} unfinished files were removed."),
            (None, Some(_)) => errln!("{stopped} not every unfinished file could be removed."),
        }
        if let Some(left) = &left {
            errln!("  Remove them yourself: {left}");
        }
    }
    *reported = Some(exit::CANCELLED);
    exit::CANCELLED
}

/// How often lines report progress when stderr is not a terminal.
const PLAIN_EVERY: Duration = Duration::from_secs(30);

/// The least time between two progress lines.
const PLAIN_GAP: Duration = Duration::from_secs(1);

/// Events drawn as progress bars and summary lines.
struct HumanView {
    ui: Ui,
    bar: Option<ProgressBar>,
    stage: Option<Stage>,
    /// When stderr is not a terminal: the last progress line and its tenth.
    plain: Option<(Instant, Option<u64>)>,
    /// The engine warned that the source ends early.
    truncated: bool,
    /// The engine said the job kept work for the next run.
    resumable: bool,
}

impl HumanView {
    fn new(ui: Ui) -> Self {
        Self {
            ui,
            bar: None,
            stage: None,
            plain: None,
            truncated: false,
            resumable: false,
        }
    }

    fn close(&mut self) {
        term::set_bar(None);
        if let Some(bar) = self.bar.take() {
            bar.finish_and_clear();
        }
    }

    fn start(&mut self, stage: Stage) {
        self.close();
        self.stage = Some(stage);
        self.plain = None;
        if !self.ui.interactive {
            errln!("{}…", stage.label());
            return;
        }
        let bar = ProgressBar::with_draw_target(None, ProgressDrawTarget::stderr_with_hz(8));
        bar.set_style(spinner_style());
        bar.set_prefix(stage.label());
        bar.enable_steady_tick(Duration::from_millis(120));
        term::set_bar(Some(bar.clone()));
        self.bar = Some(bar);
    }

    fn progress(&mut self, p: &ProgressInfo) {
        if Some(p.stage) != self.stage {
            return;
        }
        if !self.ui.interactive {
            self.plain_progress(p);
            return;
        }
        let Some(bar) = &self.bar else { return };
        if let Some(total) = p.total
            && bar.length() != Some(total)
        {
            bar.set_style(bar_style());
            bar.set_length(total);
        }
        bar.set_position(p.done);
        bar.set_message(rate_and_eta(p));
    }

    /// A progress line now and then, for logs.
    fn plain_progress(&mut self, p: &ProgressInfo) {
        let tenth = p.total.filter(|t| *t > 0).map(|t| p.done * 10 / t);
        let now = Instant::now();
        let due = match self.plain {
            None => true,
            Some((at, last)) => {
                let since = now.duration_since(at);
                since >= PLAIN_EVERY || (tenth != last && since >= PLAIN_GAP)
            }
        };
        if !due {
            return;
        }
        self.plain = Some((now, tenth));
        let mut line = format!("  {} {}", p.stage.label(), fmt::count(p.done));
        if let Some(total) = p.total.filter(|t| *t > 0) {
            let _ = write!(
                line,
                "/{} frames ({}%)",
                fmt::count(total),
                p.done * 100 / total
            );
        } else {
            line.push_str(" frames");
        }
        let extra = rate_and_eta(p);
        if !extra.is_empty() {
            line.push_str(" · ");
            line.push_str(&extra);
        }
        errln!("{line}");
    }

    fn show(&mut self, event: &Event) {
        match event {
            Event::Stage { stage } => self.start(*stage),
            Event::Source(s) => errln!("{}", source_line(&self.ui, s)),
            Event::Finding(f) => {
                self.truncated |= f.code == SOURCE_TRUNCATED;
                self.resumable |= f.code == RESUMABLE;
                errln!("{} {}", severity_mark(&self.ui, f.severity), f.message);
                if let Some(advice) = hints::for_finding(&f.code) {
                    errln!("    {}", self.ui.dim(advice));
                }
            }
            Event::Plan(p) => {
                for line in plan_lines(&self.ui, p) {
                    errln!("{line}");
                }
            }
            Event::Progress(p) => self.progress(p),
            Event::Done(r) => {
                self.close();
                for line in done_lines(&self.ui, r, self.truncated) {
                    errln!("{line}");
                }
            }
            Event::Failed(info) => {
                self.close();
                self.failed(info);
            }
            _ => {}
        }
    }

    fn failed(&self, info: &ErrorInfo) {
        let ui = &self.ui;
        match (&info.report, info.code.as_str()) {
            (Some(r), "cancelled") => {
                errln!(
                    "{} {} was written in full, but not checked.",
                    ui.warn("Stopped while checking:"),
                    shown(&r.output)
                );
            }
            (None, "cancelled") if self.resumable => {
                errln!("{} the work done so far is kept.", ui.warn("Stopped:"));
                if let Some(hint) = &info.hint {
                    errln!("        {}", ui.dim(hint));
                }
            }
            (None, "cancelled") => errln!("{} nothing was written.", ui.warn("Stopped:")),
            (report, _) => {
                errln!("{} {}", ui.bad("Failed:"), info.message);
                if let Some(r) = report {
                    for problem in &r.verify.problems {
                        errln!("        - {problem}");
                    }
                    errln!(
                        "        {} {} ({})",
                        ui.bold("Kept:"),
                        shown(&r.output),
                        fmt::size(r.size_bytes)
                    );
                }
                if let Some(hint) = &info.hint {
                    errln!("        {}", ui.dim(hint));
                }
                errln!("        {}", ui.dim(&format!("code: {}", info.code)));
            }
        }
    }
}

fn rate_and_eta(p: &ProgressInfo) -> String {
    let mut parts = Vec::new();
    if let Some(rate) = p.rate.filter(|r| r.is_finite() && *r > 0.0) {
        parts.push(format!("{rate:.1} fps"));
    }
    if let Some(eta) = p.eta_s.filter(|e| e.is_finite() && *e > 0.5) {
        parts.push(format!("{} left", fmt::duration(eta)));
    }
    parts.join(" · ")
}

fn spinner_style() -> ProgressStyle {
    ProgressStyle::with_template("{prefix:>20.cyan} {spinner} {msg}")
        .unwrap_or_else(|_| ProgressStyle::default_spinner())
        .tick_chars("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏ ")
}

fn bar_style() -> ProgressStyle {
    ProgressStyle::with_template("{prefix:>20.cyan} [{bar:32}] {human_pos}/{human_len}  {msg}")
        .unwrap_or_else(|_| ProgressStyle::default_bar())
        .progress_chars("=> ")
}

/// `path` as people would type it: relative to the current folder when it
/// is inside it.
fn shown(path: &Path) -> String {
    let relative = std::env::current_dir()
        .ok()
        .and_then(|cwd| kinolift_engine::paths::canonicalize(&cwd).ok())
        .and_then(|cwd| path.strip_prefix(cwd).ok().map(PathBuf::from));
    relative
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| path.to_path_buf())
        .display()
        .to_string()
}

fn source_line(ui: &Ui, s: &SourceSummary) -> String {
    let mut parts = vec![format!(
        "{} {}×{}",
        s.codec, s.display_width, s.display_height
    )];
    if let Some(r) = s.frame_rate {
        parts.push(format!("{} fps", fmt::rate(r)));
    }
    if let Some(d) = s.duration_s {
        parts.push(fmt::duration(d));
    }
    if s.hdr {
        parts.push("HDR".into());
    }
    if s.audio_streams > 0 {
        parts.push(format!("{} audio", s.audio_streams));
    }
    if s.subtitle_streams > 0 {
        parts.push(format!("{} subtitle", s.subtitle_streams));
    }
    format!("{}  {}", ui.label("Source  "), parts.join(" · "))
}

fn plan_lines(ui: &Ui, p: &RenderPlan) -> Vec<String> {
    let kind = if p.hardware_encoder {
        "hardware"
    } else {
        "software"
    };
    let mut lines = vec![format!(
        "{}  {} → {}×{} · {} ({kind}, {}-bit {}) · {}",
        ui.label("Plan    "),
        p.processor,
        p.output_width,
        p.output_height,
        p.encoder,
        p.bit_depth,
        p.container,
        fmt::plural(p.frames, "frame", "frames")
    )];
    if let Some(filter) = &p.deinterlace {
        lines.push(format!(
            "          {}",
            ui.dim(&format!("deinterlaced ({filter})"))
        ));
    }
    for a in &p.audio {
        lines.push(format!("          {}", ui.dim(&format!("audio {a}"))));
    }
    for s in &p.subtitles {
        lines.push(format!("          {}", ui.dim(&format!("subtitle {s}"))));
    }
    lines.push(format!("{}  {}", ui.label("Output  "), shown(&p.output)));
    lines
}

/// The engine's warning for a source that ends before the length it
/// declares; the summary repeats it next to the result.
const SOURCE_TRUNCATED: &str = "source_truncated";

/// The summary of a finished job; `truncated` when the engine warned that
/// the source ends early. A check that could not run in full says which
/// parts did not, and is not called verified.
fn done_lines(ui: &Ui, r: &JobReport, truncated: bool) -> Vec<String> {
    let v = &r.verify;
    let timing = if v.max_pts_error_ms.is_finite() {
        format!(", timing within {:.2} ms of the source", v.max_pts_error_ms)
    } else {
        String::new()
    };
    let frames = fmt::plural(v.frames, "frame", "frames");
    let mut lines = if v.incomplete.is_empty() {
        vec![format!("{} {frames}{timing}", ui.good("✓ Verified:"))]
    } else {
        vec![
            format!(
                "{} {}",
                ui.good("✓ Checked, not fully verified:"),
                v.incomplete.join("; ")
            ),
            format!("     {}", ui.dim(&format!("{frames}{timing}"))),
        ]
    };
    if truncated
        && let (Some(output), Some(source)) = (r.output_duration_s, r.source_duration_s)
        && output.is_finite()
        && source.is_finite()
    {
        lines.push(format!(
            "{} The output is {} long; the source says {}, but the rest could not be decoded.",
            ui.warn("  !"),
            fmt::duration(output),
            fmt::duration(source)
        ));
    }
    lines.push(format!(
        "{} in {} → {} ({})",
        ui.bold("Done"),
        fmt::duration(r.elapsed_s),
        shown(&r.output),
        fmt::size(r.size_bytes)
    ));
    let mut detail = format!("rendering took {}", fmt::duration(r.render_s));
    if let Some(fps) = r.steady_fps.filter(|f| f.is_finite() && *f > 0.0) {
        let _ = write!(detail, " ({fps:.1} fps once running)");
    }
    if r.flush_s.is_finite() && r.flush_s >= 0.05 {
        let _ = write!(detail, ", finishing the file {}", fmt::duration(r.flush_s));
    }
    lines.push(format!("     {}", ui.dim(&detail)));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use kinolift_proto::VerifySummary;

    /// Every front end's options become the same job: the default family
    /// at the default size, a size and a strength passed on to the model,
    /// `none` keeping or only resizing the frames, and `restart` reaching
    /// the engine.
    #[test]
    fn options_become_the_job_the_engine_runs() {
        let catalog = || Catalog::standard(&[]);
        let prepared = prepare(RunOptions::new("in.mp4"), catalog()).unwrap();
        assert_eq!(prepared.spec.output, PathBuf::from("in.kinolift.mkv"));
        assert!(!prepared.spec.restart);
        let Frames::Restored(upscale) = prepared.frames else {
            panic!("{:?}", prepared.frames)
        };
        assert_eq!(upscale.model, DEFAULT_ALIAS);
        assert_eq!(upscale.size, SizeRequest::Default);
        assert_eq!(upscale.denoise, None);

        let options = RunOptions {
            model: Some("general".into()),
            scale: Some(4),
            denoise: Some(0.2),
            restart: true,
            ..RunOptions::new("in.mp4")
        };
        let prepared = prepare(options, catalog()).unwrap();
        assert!(prepared.spec.restart);
        let Frames::Restored(upscale) = prepared.frames else {
            panic!("{:?}", prepared.frames)
        };
        assert_eq!(upscale.size, SizeRequest::Scale(4));
        assert_eq!(upscale.denoise, Some(0.2));

        let none = |to: Option<FitBox>| RunOptions {
            model: Some(NO_MODEL.into()),
            to,
            ..RunOptions::new("in.mp4")
        };
        let prepared = prepare(none(None), catalog()).unwrap();
        assert!(matches!(prepared.frames, Frames::Kept));
        let prepared = prepare(none(Some(FitBox::lines(720))), catalog()).unwrap();
        assert!(matches!(
            prepared.frames,
            Frames::Resized(SizeRequest::Fit(f)) if f == FitBox::lines(720)
        ));
    }

    /// What the command line's parser refuses, `prepare` refuses for the
    /// MCP server's arguments, with stable codes and advice.
    #[test]
    fn options_out_of_range_or_in_conflict_are_refused() {
        let refused = |options: RunOptions| {
            prepare(options, Catalog::standard(&[]))
                .map(|_| ())
                .unwrap_err()
                .info()
        };
        let base = || RunOptions::new("in.mp4");
        for options in [
            RunOptions {
                scale: Some(5),
                ..base()
            },
            RunOptions {
                scale: Some(0),
                ..base()
            },
            RunOptions {
                scale: Some(2),
                to: Some(FitBox::UHD),
                ..base()
            },
            RunOptions {
                denoise: Some(f32::NAN),
                ..base()
            },
            RunOptions {
                denoise: Some(1.5),
                ..base()
            },
            RunOptions {
                tile: Some(8),
                ..base()
            },
            RunOptions {
                concurrency: Some(9),
                ..base()
            },
        ] {
            let info = refused(options.clone());
            assert_eq!(info.code, "invalid_option", "{options:?}");
            assert!(info.hint.is_some(), "{options:?}");
        }
        let info = refused(RunOptions {
            model: Some(NO_MODEL.into()),
            denoise: Some(0.5),
            device: Some(Device::Cpu),
            ..base()
        });
        assert_eq!(info.code, "option_needs_model");
        assert!(
            info.message.starts_with("denoise, device set up a model"),
            "{}",
            info.message
        );
    }

    fn report() -> JobReport {
        JobReport {
            output: PathBuf::from("/nowhere/out.mkv"),
            size_bytes: 1_200_000,
            frames: 1,
            elapsed_s: 4.0,
            render_s: 3.0,
            flush_s: 0.5,
            steady_fps: None,
            source_duration_s: Some(6.0),
            output_duration_s: Some(3.0),
            encoder: "libx265".into(),
            verify: VerifySummary {
                ok: true,
                frames: 1,
                expected_frames: 1,
                max_pts_error_ms: f64::NAN,
                tolerance_ms: 1.0,
                problems: Vec::new(),
                incomplete: Vec::new(),
                decoded_frames: Some(1),
            },
        }
    }

    #[test]
    fn the_summary_reads_well_with_missing_numbers() {
        let ui = Ui::stderr();
        let text = done_lines(&ui, &report(), true).join("\n");
        assert!(text.contains("1 frame"), "{text}");
        assert!(!text.contains("NaN") && !text.contains("timing"), "{text}");
        assert!(text.contains("could not be decoded"), "{text}");
        assert!(text.contains("finishing the file 0.5 s"), "{text}");
    }

    /// A check that could not run in full is not called verified, and says
    /// what did not run.
    #[test]
    fn a_check_that_could_not_finish_is_not_called_verified() {
        let ui = Ui::stderr();
        let mut r = report();
        let text = done_lines(&ui, &r, false).join("\n");
        assert!(text.contains("✓ Verified:"), "{text}");
        r.verify.incomplete = vec![
            "this FFmpeg cannot decode the output's truehd audio".into(),
            "the decode stalled".into(),
        ];
        let lines = done_lines(&ui, &r, false);
        assert!(
            lines[0].contains("✓ Checked, not fully verified:")
                && lines[0].ends_with(
                    " this FFmpeg cannot decode the output's truehd audio; the decode stalled"
                ),
            "{lines:?}"
        );
        let text = lines.join("\n");
        assert!(!text.contains("Verified:"), "{text}");
        assert!(text.contains("1 frame"), "{text}");
    }

    /// Only the engine decides that a source was cut short: a container
    /// that declares a little more than its video (audio that runs on) is
    /// not a damaged file.
    #[test]
    fn the_summary_repeats_only_the_engines_truncation_warning() {
        let ui = Ui::stderr();
        let text = done_lines(&ui, &report(), false).join("\n");
        assert!(!text.contains("could not be decoded"), "{text}");
    }

    /// The stream's last event and the exit code agree, whoever reports.
    #[test]
    fn final_events_stand_for_the_exit_codes_of_their_errors() {
        for error in [
            EngineError::Cancelled,
            EngineError::VerifyInterrupted(Box::new(report())),
            EngineError::VerifyFailed(Box::new(report())),
            EngineError::NoEncoder("none works".into()),
        ] {
            let event = Event::Failed(error.info());
            assert_eq!(
                exit_code(&event),
                Some(crate::failure_code(&error)),
                "{error}"
            );
        }
        assert_eq!(exit_code(&Event::Done(report())), Some(exit::OK));
        let verify = Event::Stage {
            stage: Stage::Verify,
        };
        assert_eq!(exit_code(&verify), None);
    }

    /// An immediate exit after the job reported how it ended adds nothing,
    /// and exits with the code for that report; no other event follows the
    /// report either. (The only test that reports outcomes: the record of
    /// them is the process's.)
    #[test]
    fn only_the_first_report_of_how_the_job_ended_appears() {
        let verify = Event::Stage {
            stage: Stage::Verify,
        };
        let mut shown = Vec::new();
        super::report(&verify, |e| shown.push(e.clone()));
        super::report(&Event::Done(report()), |e| shown.push(e.clone()));
        super::report(&verify, |e| shown.push(e.clone()));
        assert_eq!(shown.len(), 2, "{shown:?}");
        let quit = EmergencyCleanup {
            kept: vec![report()],
            ..EmergencyCleanup::default()
        };
        assert_eq!(report_quit(&quit, true, &Ui::stderr()), exit::OK);
    }

    /// Each refusal of a stopped job keeps the engine's advice for it, in
    /// this command line's words; only a job with other settings gets the
    /// advice about settings.
    #[test]
    fn refusals_of_a_stopped_job_keep_their_own_advice() {
        let refusal = |code: &str, hint: &str| ErrorInfo {
            code: code.into(),
            message: "refused".into(),
            hint: Some(hint.into()),
            report: None,
        };
        let newer = advice_for_job(
            refusal(
                "job_newer",
                "Finish it with the Kinolift that started it, or restart it to start over with this one.",
            ),
            false,
        );
        assert_eq!(
            newer.hint.as_deref(),
            Some(
                "Finish it with the Kinolift that started it, or add --restart to start over with this one."
            )
        );
        let gone = advice_for_job(
            refusal(
                "job_encoder_gone",
                "Restart the job to start over with an encoder that works, which discards its finished segments.",
            ),
            false,
        );
        assert_eq!(
            gone.hint.as_deref(),
            Some(
                "Add --restart to start over with an encoder that works, which discards its finished segments."
            )
        );
        let changed = advice_for_job(
            refusal(
                "job_version_changed",
                "Finish it with Kinolift 0.0.9, or restart it to start over with this version.",
            ),
            false,
        );
        assert!(
            changed
                .hint
                .as_deref()
                .is_some_and(|h| h.contains("Kinolift 0.0.9") && h.contains("--restart")),
            "{changed:?}"
        );
        let mismatch = advice_for_job(refusal("job_mismatch", "restart it"), false);
        assert_eq!(mismatch.hint.as_deref(), Some(JOB_MISMATCH_ADVICE));
    }
}
