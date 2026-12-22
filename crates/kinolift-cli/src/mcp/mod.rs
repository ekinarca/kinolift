//! `kinolift mcp`: Kinolift as a Model Context Protocol server on stdio.
//!
//! The server speaks MCP through the official Rust SDK (rmcp), which
//! handles every revision of the protocol a client may use: the stateless
//! 2026-07-28 revision (no handshake, `server/discover`) and the earlier
//! ones with an `initialize` handshake. Its tools are the CLI's commands:
//! `system_info` (`doctor`), `list_models` (`models`), `probe_media`
//! (`probe`), `preview_frame` (`preview`), and `start_job`, `get_job`,
//! `wait_job`, `cancel_job` and `list_jobs` for `run`, which takes minutes
//! to hours and so runs in the background.
//!
//! Only protocol messages reach stdout (see [`stdio`]); logs go to stderr.
//! One job renders at a time and others queue (see [`jobs`]). Paths are
//! resolved against the folder the server started in and checked (see
//! [`paths`]). A tool's failure is a result marked as an error whose text
//! is `{"error": {"code", "message", "hint"}}`, with the engine's stable
//! code and its advice.

mod jobs;
mod paths;
mod stdio;
mod tools;

use crate::exit;
use crate::run_cmd;
use crate::term::errln;
use crate::ui::Ui;
use base64::Engine as _;
use jobs::{JobSnapshot, Jobs};
use kinolift_engine::preview::{PngDepth, PngOptions, PreviewAt, PreviewSpec};
use kinolift_engine::{Engine, EngineError, Preview, Rgb48Image, probe_source_with};
use kinolift_fast::{Catalog, Speed};
use kinolift_media::encode::Container;
use kinolift_media::probe::ProbeOptions;
use kinolift_media::{CancelToken, FfmpegTools};
use kinolift_proto::{ErrorInfo, Finding, Severity};
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
    JsonObject, ListToolsResult, PaginatedRequestParams, ProgressNotificationParam,
    ServerCapabilities, ServerConfig, Tool, ToolAnnotations,
};
use rmcp::schemars::JsonSchema;
use rmcp::service::RequestContext;
use rmcp::{ErrorData as McpError, RoleServer, ServerHandler};
use serde::Serialize;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, ReadBuf};
use tools::{
    JobArgs, JobList, ModelEntry, ModelList, NoArgs, PreviewArgs, PreviewFiles, PreviewMoment,
    PreviewResult, ProbeArgs, StartJobArgs, View, WaitArgs,
};

/// What the server tells clients about itself, for the model using it.
const INSTRUCTIONS: &str = "\
Kinolift restores and upscales video on this computer's own GPU.
Without options a job restores with the general model (real footage) at twice the \
size, kept within 4K; model anime suits drawn content, model none only re-encodes; \
scale (1 to 4) or to (1080p, 4k, WxH) sets the size, denoise (0 to 1) the grain removed.
A good sequence: probe_media to see what a file is; preview_frame to see one frame \
before and after with the chosen model, and an estimate of how long the whole job \
would take; tell the user that estimate and get their go-ahead before starting a \
long job; start_job; then wait_job (or get_job) until it is done, and report the \
output and any findings. A stopped or failed job keeps its finished work next to \
the output: start_job with the same arguments resumes it, restart: true starts over. \
Paths are absolute or relative to the server's working \
folder (system_info shows it). A failed call returns {\"error\": {code, message, \
hint}}: the code is stable, the hint says what to do.";

/// Widest image a preview puts in a chat.
const CHAT_WIDTH: u32 = 1280;

/// Tallest detail crop a preview puts in a chat.
const DETAIL_HEIGHT: u32 = 720;

/// How many previews' full-size files are kept; older ones are removed.
const KEPT_PREVIEWS: usize = 8;

/// How long `system_info` waits for the doctor's report.
const DOCTOR_TIMEOUT: Duration = Duration::from_secs(180);

/// How long `cancel_job` waits for a running job to stop.
const CANCEL_PATIENCE: Duration = Duration::from_secs(20);

/// How long the server waits for a running job to stop when it quits.
const SHUTDOWN_PATIENCE: Duration = Duration::from_secs(15);

/// Default wait of `wait_job`: well within the request timeout clients
/// commonly use (60 s in the official TypeScript SDK).
const WAIT_DEFAULT: f64 = 25.0;

/// Longest wait of `wait_job`, for clients that allow long requests (with
/// a longer timeout, or one that restarts on each progress notification).
const WAIT_LONGEST: f64 = 600.0;

/// How the server was started.
#[derive(Debug, Clone)]
pub struct Options {
    /// `--ffmpeg-dir`.
    pub ffmpeg_dir: Option<PathBuf>,
    /// `--models-dir`, in order.
    pub models_dirs: Vec<PathBuf>,
}

/// The full-size images of recent previews.
struct Previews {
    /// The server's temporary folder for them; [`run`] owns it and removes
    /// it when the server stops, whatever work may still hold the state.
    dir: PathBuf,
    next: AtomicU64,
    /// One preview at a time: each loads a model onto the GPU.
    busy: Mutex<()>,
    kept: Mutex<VecDeque<PathBuf>>,
}

struct State {
    cwd: PathBuf,
    options: Options,
    /// The engine, or why FFmpeg could not be used (kept as reported, with
    /// its own code: not found, too old, incomplete...).
    engine: Result<Arc<Engine>, ErrorInfo>,
    jobs: Option<Arc<Jobs>>,
    previews: Previews,
    /// Cancelled when the server stops (the client closes its end, or a
    /// signal); stops previews and the system check.
    stopping: CancelToken,
    /// Work running on threads of its own (previews, the system check),
    /// which the server waits for before it exits.
    work: Arc<InFlight>,
    tools: Vec<Tool>,
}

impl State {
    /// Stop everything: no new jobs, every job cancelled, previews and the
    /// system check stopped. Returns at once; [`run`] waits for the work
    /// to end.
    fn begin_stop(&self) {
        self.stopping.cancel();
        if let Some(jobs) = &self.jobs {
            jobs.close();
        }
    }
}

/// Counts the blocking work in flight, so that the server exits only once
/// it has ended: GPU work cut off by the process's exit handlers crashes
/// it, and leaves its temporary files behind.
#[derive(Default)]
struct InFlight {
    count: Mutex<usize>,
    idle: Condvar,
}

/// One piece of work in flight; dropping it ends it.
struct Busy(Arc<InFlight>);

impl InFlight {
    fn enter(self: &Arc<Self>) -> Busy {
        *self.count.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        Busy(Arc::clone(self))
    }

    /// Wait up to `patience` for every piece of work to end; whether all
    /// did.
    fn wait_idle(&self, patience: Duration) -> bool {
        let count = self.count.lock().unwrap_or_else(PoisonError::into_inner);
        let (count, _) = self
            .idle
            .wait_timeout_while(count, patience, |n| *n > 0)
            .unwrap_or_else(PoisonError::into_inner);
        *count == 0
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        let mut count = self.0.count.lock().unwrap_or_else(PoisonError::into_inner);
        *count = count.saturating_sub(1);
        if *count == 0 {
            self.0.idle.notify_all();
        }
    }
}

/// Why a tool call failed.
enum Failure {
    /// What the engine reported.
    Engine(EngineError),
    /// An error kept from the server's start (FFmpeg not usable), as it
    /// was reported then.
    Kept(ErrorInfo),
}

impl From<EngineError> for Failure {
    fn from(e: EngineError) -> Self {
        Failure::Engine(e)
    }
}

impl Failure {
    fn info(self) -> ErrorInfo {
        match self {
            Failure::Engine(e) => e.info(),
            Failure::Kept(info) => info,
        }
    }
}

/// Advice for errors that come without any, so that every error a client
/// sees says what to do.
fn hint_for(code: &str) -> &'static str {
    match code {
        "invalid_job" => {
            "Check the request: the input must be a video file, and the output a new file name ending in .mkv, .mp4 or .mov; the message says what is wrong."
        }
        "cancelled" => {
            "The job was stopped by cancel_job or because the server stopped. Its finished work is kept next to the output: call start_job again with the same arguments to resume it, or with restart: true to start over."
        }
        "ffmpeg_not_found" | "ffmpeg_too_old" | "ffmpeg_incomplete" | "ffmpeg_mismatch" => {
            "Install FFmpeg 7.1 or newer (ffmpeg and ffprobe from one build), then restart the server; `kinolift --ffmpeg-dir DIR mcp` names its folder."
        }
        _ => "The message says what went wrong; system_info shows what this computer can do.",
    }
}

/// The engine's words for running a stopped job again and for restarting
/// one, as an agent does both through this server: `start_job` with the
/// same arguments, or with `restart: true`.
pub(crate) fn for_the_server(text: &str) -> String {
    let again = "call start_job again with the same arguments";
    text.replace(
        kinolift_engine::RESUME_ADVICE,
        "Call start_job again with the same arguments",
    )
    .replace(&kinolift_engine::RESUME_ADVICE.to_lowercase(), again)
    .replace(
        "Running the same job again",
        "Calling start_job again with the same arguments",
    )
    .replace(
        "running the same job again",
        "calling start_job again with the same arguments",
    )
    .replace(
        "Restart the job to start over",
        "Pass restart: true to start over",
    )
    .replace(
        "restart it to start over",
        "pass restart: true to start over",
    )
}

/// `info`, with advice when it has none, in this server's words.
fn with_hint(mut info: ErrorInfo) -> ErrorInfo {
    if info.hint.as_deref().is_none_or(|h| h.trim().is_empty()) {
        info.hint = Some(hint_for(&info.code).to_string());
    }
    info.hint = info.hint.as_deref().map(for_the_server);
    info
}

/// The MCP service.
#[derive(Clone)]
struct Server {
    state: Arc<State>,
}

fn tool<T: JsonSchema + 'static>(name: &'static str, description: &'static str) -> Tool {
    Tool::new(name, description, JsonObject::new()).with_input_schema::<T>()
}

fn annotations(read_only: bool, destructive: bool, idempotent: bool) -> ToolAnnotations {
    ToolAnnotations::new()
        .read_only(read_only)
        .destructive(destructive)
        .idempotent(idempotent)
        .open_world(false)
}

/// Every tool, as `tools/list` describes them.
fn tool_list() -> Vec<Tool> {
    vec![
        tool::<NoArgs>(
            "system_info",
            "What this computer can do: FFmpeg and its working encoders, the GPUs (with \
             their gpu:N numbers), the models found, and the server's working folder. \
             Takes a few seconds: it test-drives the encoders.",
        )
        .with_annotations(annotations(true, false, true)),
        tool::<NoArgs>(
            "list_models",
            "The restoration models Kinolift can use: the families model takes by name \
             (general, the default; anime; general-hq and anime-hq for stills) and every \
             installed model with its upscale factor, speed class (fast or slow), weight \
             size, licence and whether it takes a denoise strength.",
        )
        .with_output_schema::<ModelList>()
        .with_annotations(annotations(true, false, true)),
        tool::<ProbeArgs>(
            "probe_media",
            "Read a video file's streams and how Kinolift will treat it: size, frame rate, \
             duration, colour, HDR, interlacing, audio and subtitles, and findings worth \
             telling the user. Quick; reads only the file's headers.",
        )
        .with_annotations(annotations(true, false, true)),
        tool::<PreviewArgs>(
            "preview_frame",
            "Render one frame exactly as start_job would (same decoding, deinterlacing \
             and model) and return it before and after as two images, with the time it \
             took and an estimate of the whole job's time (with how it is computed). \
             Seconds, not minutes: it never analyses the whole file. Use it to choose a \
             model and to tell the user what a job will take before starting it. Full-size \
             16-bit PNGs are written to a temporary folder named in the result.",
        )
        .with_output_schema::<PreviewResult>()
        .with_annotations(annotations(true, false, true)),
        tool::<StartJobArgs>(
            "start_job",
            "Start restoring a video in the background and return its job id at once. \
             Jobs run one at a time; later ones queue. A job takes minutes to hours: \
             preview first and confirm with the user before starting a long one. The \
             output is a new file (never the input); an existing output is replaced only \
             with overwrite. A job stopped earlier for the same output resumes from its \
             finished work (restart: true starts over). Follow it with wait_job or get_job.",
        )
        .with_output_schema::<JobSnapshot>()
        .with_annotations(annotations(false, true, false)),
        tool::<JobArgs>(
            "get_job",
            "A job's state now: queued, running, done, failed or cancelled; its stage and \
             progress (frames, fps, time left), findings, and when done its report, or \
             when it failed the error with a hint.",
        )
        .with_output_schema::<JobSnapshot>()
        .with_annotations(annotations(true, false, true)),
        tool::<WaitArgs>(
            "wait_job",
            "Wait until a job ends or timeout_s passes, then return its state as get_job \
             does; call it again while the job runs. Keep timeout_s below the client's \
             request timeout (often 60 s): the default is 25. Up to 600 when the client \
             allows long requests; with a progress token the server sends progress \
             notifications while it waits.",
        )
        .with_output_schema::<JobSnapshot>()
        .with_annotations(annotations(true, false, true)),
        tool::<JobArgs>(
            "cancel_job",
            "Stop a job: a queued job leaves the queue; a running job stops within moments \
             (FFmpeg and the GPU work stop, unfinished files are removed; finished work \
             is kept so that start_job with the same arguments resumes it). Returns its \
             final state.",
        )
        .with_output_schema::<JobSnapshot>()
        .with_annotations(annotations(false, false, true)),
        tool::<NoArgs>(
            "list_jobs",
            "Every job this server has run or queued since it started, oldest first.",
        )
        .with_output_schema::<JobList>()
        .with_annotations(annotations(true, false, true)),
    ]
}

/// A failure as a tool result: an error, whose text is
/// `{"error": {code, message, hint}}`.
fn failure(info: ErrorInfo) -> CallToolResult {
    let text = serde_json::json!({ "error": with_hint(info) }).to_string();
    CallToolResult::error(vec![ContentBlock::text(text)])
}

/// A result as structured content, with the same JSON as text for clients
/// that read only text.
fn structured<T: Serialize>(value: &T) -> Result<CallToolResult, EngineError> {
    let value = serde_json::to_value(value)
        .map_err(|e| EngineError::Internal(format!("cannot encode the result: {e}")))?;
    Ok(CallToolResult::structured(value))
}

/// A result as JSON text only (for results without an output schema).
fn text<T: Serialize>(value: &T) -> Result<CallToolResult, EngineError> {
    let text = serde_json::to_string(value)
        .map_err(|e| EngineError::Internal(format!("cannot encode the result: {e}")))?;
    Ok(CallToolResult::success(vec![ContentBlock::text(text)]))
}

impl Server {
    /// Run blocking work off the protocol's thread, counted as in flight
    /// until it ends (also when the request is dropped meanwhile).
    async fn blocking<T: Send + 'static>(
        &self,
        work: impl FnOnce() -> Result<T, EngineError> + Send + 'static,
    ) -> Result<T, EngineError> {
        let busy = self.state.work.enter();
        tokio::task::spawn_blocking(move || {
            let _busy = busy;
            work()
        })
        .await
        .map_err(|e| EngineError::Internal(format!("a worker thread failed: {e}")))?
    }

    /// The engine, or the error FFmpeg's location gave at start, with its
    /// own code.
    fn engine(&self) -> Result<Arc<Engine>, Failure> {
        self.state.engine.clone().map_err(Failure::Kept)
    }

    fn jobs(&self) -> Result<Arc<Jobs>, Failure> {
        self.engine()?;
        self.state.jobs.clone().ok_or_else(|| {
            Failure::Engine(EngineError::Internal("the job queue is not running".into()))
        })
    }

    fn catalog(&self) -> Catalog {
        Catalog::standard(&self.state.options.models_dirs)
    }

    fn schema(&self, name: &str) -> JsonObject {
        self.state
            .tools
            .iter()
            .find(|t| t.name == name)
            .map(|t| t.input_schema.as_ref().clone())
            .unwrap_or_default()
    }

    async fn call(
        &self,
        request: CallToolRequestParams,
        context: &RequestContext<RoleServer>,
    ) -> Result<CallToolResult, Failure> {
        let schema = self.schema(&request.name);
        let args = request.arguments;
        match request.name.as_ref() {
            "system_info" => {
                tools::parse::<NoArgs>(args, &schema)?;
                self.system_info().await
            }
            "list_models" => {
                tools::parse::<NoArgs>(args, &schema)?;
                self.list_models().await
            }
            "probe_media" => self.probe(tools::parse(args, &schema)?).await,
            "preview_frame" => self.preview(tools::parse(args, &schema)?, context).await,
            "start_job" => self.start_job(tools::parse(args, &schema)?),
            "get_job" => {
                let args: JobArgs = tools::parse(args, &schema)?;
                Ok(structured(&self.jobs()?.get(&args.job_id)?)?)
            }
            "wait_job" => self.wait_job(tools::parse(args, &schema)?, context).await,
            "cancel_job" => {
                let args: JobArgs = tools::parse(args, &schema)?;
                let jobs = self.jobs()?;
                jobs.cancel(&args.job_id)?;
                Ok(structured(
                    &jobs.wait(&args.job_id, CANCEL_PATIENCE, |_| {}).await?,
                )?)
            }
            "list_jobs" => {
                tools::parse::<NoArgs>(args, &schema)?;
                let jobs = self
                    .state
                    .jobs
                    .as_ref()
                    .map(|j| j.list())
                    .unwrap_or_default();
                Ok(structured(&JobList { jobs })?)
            }
            other => Err(Failure::Engine(EngineError::InvalidRequest {
                code: "unknown_tool",
                message: format!("there is no tool {other:?}"),
                hint: "tools/list names the tools.".into(),
            })),
        }
    }

    async fn system_info(&self) -> Result<CallToolResult, Failure> {
        let options = self.state.options.clone();
        let stopping = self.state.stopping.clone();
        let doctor = self
            .blocking(move || doctor_report(&options, &stopping))
            .await?;
        Ok(text(&serde_json::json!({
            "server": {
                "name": "kinolift",
                "version": env!("CARGO_PKG_VERSION"),
                "working_folder": self.state.cwd,
                "preview_folder": self.state.previews.dir,
                "ffmpeg": self.state.engine.as_ref().map_or_else(
                    |info| serde_json::json!({ "error": info }),
                    |e| serde_json::json!({
                        "ffmpeg": e.tools().ffmpeg,
                        "ffprobe": e.tools().ffprobe,
                    }),
                ),
            },
            "doctor": doctor,
        }))?)
    }

    async fn list_models(&self) -> Result<CallToolResult, Failure> {
        let catalog = self.catalog();
        let list = self
            .blocking(move || {
                let report = catalog.report();
                let aliases = crate::models_cmd::families(&report.models)
                    .iter()
                    .filter_map(|f| serde_json::to_value(f).ok())
                    .collect();
                let models = report
                    .models
                    .into_iter()
                    .map(|m| ModelEntry {
                        speed: match m.speed {
                            Speed::Fast => "fast",
                            Speed::Slow => "slow",
                            Speed::Unknown => "unknown",
                        },
                        denoise: m.denoise,
                        name: m.name,
                        scale: m.scale,
                        weight_bytes: m.weight_bytes,
                        license: m.license,
                        sidecar: m.sidecar,
                    })
                    .collect();
                let problems = report
                    .problems
                    .iter()
                    .filter_map(|p| serde_json::to_value(p).ok())
                    .collect();
                Ok(ModelList {
                    models,
                    aliases,
                    dirs: catalog.dirs().to_vec(),
                    problems,
                })
            })
            .await?;
        Ok(structured(&list)?)
    }

    async fn probe(&self, args: ProbeArgs) -> Result<CallToolResult, Failure> {
        let engine = self.engine()?;
        let path = paths::input(&self.state.cwd, &args.path)?;
        let card = self
            .blocking(move || {
                probe_source_with(
                    engine.tools(),
                    &path,
                    &ProbeOptions {
                        video_stream: args.video_stream,
                    },
                )
            })
            .await?;
        Ok(text(&card)?)
    }

    async fn preview(
        &self,
        args: PreviewArgs,
        context: &RequestContext<RoleServer>,
    ) -> Result<CallToolResult, Failure> {
        let engine = self.engine()?;
        let path = paths::input(&self.state.cwd, &args.path)?;
        let view = args.view.unwrap_or_default();
        let (options, moment) = args.options(path)?;
        let prepared = run_cmd::prepare(options, self.catalog())?;
        let spec = PreviewSpec {
            input: prepared.spec.input.clone(),
            video_stream: prepared.spec.video_stream,
            at: match moment {
                PreviewMoment::Default => PreviewAt::Default,
                PreviewMoment::Seconds(s) => PreviewAt::Seconds(s),
                PreviewMoment::Frame(n) => PreviewAt::Frame(n),
            },
            deinterlace: prepared.spec.deinterlace,
        };
        // Stops with the request (notifications/cancelled) or the server.
        let cancel = CancelToken::new();
        let _stopping = {
            let cancel = cancel.clone();
            self.state.stopping.on_cancel(move || cancel.cancel())
        };
        let watcher = {
            let cancel = cancel.clone();
            let ct = context.ct.clone();
            tokio::spawn(async move {
                ct.cancelled().await;
                cancel.cancel();
            })
        };
        let state = Arc::clone(&self.state);
        let shared = self.state.jobs.as_ref().is_some_and(|j| j.busy());
        let rendered = self
            .blocking(move || {
                let _one = state
                    .previews
                    .busy
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let preview = engine.preview(
                    &spec,
                    prepared.frames.into_prepare(),
                    &cancel,
                    &mut |event| {
                        if let kinolift_proto::Event::Stage { stage } = event {
                            tracing::debug!("preview stage: {}", jobs::stage_name(stage));
                        }
                    },
                )?;
                let images = state.previews.write(&engine, &preview, view, &cancel)?;
                Ok((preview, images))
            })
            .await;
        watcher.abort();
        let (preview, images) = rendered?;
        let mut findings = preview.findings.clone();
        if shared {
            findings.push(Finding {
                code: "gpu_shared".into(),
                severity: Severity::Notice,
                message: "A job was rendering while this preview ran, so its timing and \
                          estimate are on the slow side."
                    .into(),
            });
        }
        let result = PreviewResult {
            time_s: preview.time_s,
            frame: preview.frame,
            frame_exact: preview.frame_exact,
            input_size: [preview.input_size.0, preview.input_size.1],
            output_size: [preview.after.width, preview.after.height],
            view,
            processor: preview.processor.clone(),
            deinterlace: preview.deinterlace.clone(),
            timing: preview.timing,
            estimate: preview.estimate.clone(),
            findings,
            files: images.files,
        };
        let mut call = structured(&result)?;
        call.content
            .push(ContentBlock::image(images.source, "image/png"));
        call.content
            .push(ContentBlock::image(images.restored, "image/png"));
        Ok(call)
    }

    fn start_job(&self, args: StartJobArgs) -> Result<CallToolResult, Failure> {
        let engine = self.engine()?;
        let jobs = self.jobs()?;
        let cwd = &self.state.cwd;
        let input = paths::input(cwd, &args.input)?;
        let output = args
            .output
            .as_deref()
            .map(|o| paths::output(cwd, o))
            .transpose()?;
        let options = args.options(input, output)?;
        let prepared = run_cmd::prepare(options, self.catalog())?;
        let spec = prepared.spec;
        // The engine checks all of these again when the job starts; here
        // they fail at once rather than when the job's turn comes, which
        // may be hours later behind another job.
        if paths::same_file(&spec.input, &spec.output) {
            return Err(EngineError::OutputIsInput.into());
        }
        if !spec.overwrite && spec.output.exists() {
            return Err(EngineError::OutputExists(spec.output).into());
        }
        let container =
            Container::from_path(&spec.output).ok_or_else(|| EngineError::InvalidRequest {
                code: "invalid_job",
                message: format!("cannot tell the container from {}", spec.output.display()),
                hint: "Name the output with .mkv (any codec), .mp4 or .mov, or leave output out \
                       for <input name>.kinolift.mkv."
                    .into(),
            })?;
        kinolift_engine::select::validate_request(
            engine.tools(),
            container,
            spec.codec,
            spec.encoder.as_deref(),
        )?;
        Ok(structured(&jobs.enqueue(spec, prepared.frames)?)?)
    }

    async fn wait_job(
        &self,
        args: WaitArgs,
        context: &RequestContext<RoleServer>,
    ) -> Result<CallToolResult, Failure> {
        let jobs = self.jobs()?;
        let timeout = args
            .timeout_s
            .filter(|t| t.is_finite())
            .unwrap_or(WAIT_DEFAULT)
            .clamp(1.0, WAIT_LONGEST);
        let token = context.meta.get_progress_token();
        let (send, mut receive) = tokio::sync::mpsc::unbounded_channel::<(f64, String)>();
        let forward = token.map(|token| {
            let peer = context.peer.clone();
            tokio::spawn(async move {
                while let Some((percent, message)) = receive.recv().await {
                    let note = ProgressNotificationParam::new(token.clone(), percent)
                        .with_total(100.0)
                        .with_message(message);
                    if peer.notify_progress(note).await.is_err() {
                        break;
                    }
                }
            })
        });
        let mut last = -1.0;
        let snapshot = jobs
            .wait(&args.job_id, Duration::from_secs_f64(timeout), |s| {
                // Progress must grow: equal values are not sent again.
                if s.percent > last {
                    last = s.percent;
                    let _ = send.send((s.percent, progress_message(s)));
                }
            })
            .await;
        drop(send);
        // Every notification goes out before the response.
        if let Some(forward) = forward {
            let _ = forward.await;
        }
        Ok(structured(&snapshot?)?)
    }
}

/// One line on where a job is, for progress notifications.
fn progress_message(s: &JobSnapshot) -> String {
    let mut text = format!("{:?}", s.state).to_lowercase();
    if let Some(stage) = &s.stage {
        text = format!("{text}: {stage}");
    }
    if let Some(p) = &s.progress {
        if let Some(total) = p.total {
            let _ = write!(text, " {}/{total}", p.done);
        }
        if let Some(fps) = p.fps {
            let _ = write!(text, ", {fps:.1} fps");
        }
        if let Some(eta) = p.eta_s {
            let _ = write!(text, ", {} left", crate::fmt::duration(eta));
        }
    }
    text
}

/// The images of one preview.
struct PreviewImages {
    /// The source frame for the chat, base64 PNG.
    source: String,
    /// The processed frame for the chat, base64 PNG.
    restored: String,
    files: PreviewFiles,
}

impl Previews {
    /// Write `preview`'s full-size files and its chat images.
    fn write(
        &self,
        engine: &Engine,
        preview: &Preview,
        view: View,
        cancel: &CancelToken,
    ) -> Result<PreviewImages, EngineError> {
        let n = self.next.fetch_add(1, Ordering::Relaxed) + 1;
        let file = |what: &str| self.dir.join(format!("preview-{n}-{what}.png"));
        let files = PreviewFiles {
            source_png: file("source"),
            restored_png: file("restored"),
        };
        let (chat_source, chat_restored) = (file("chat-source"), file("chat-restored"));
        let full = PngOptions {
            depth: PngDepth::Sixteen,
            max_width: None,
            color: Some(preview.color),
            overwrite: false,
        };
        let chat = PngOptions {
            depth: PngDepth::Eight,
            max_width: Some(CHAT_WIDTH),
            ..full
        };
        let (before, after) = match view {
            View::Whole => (preview.before.clone(), preview.after.clone()),
            View::Detail => (detail(&preview.before), detail(&preview.after)),
        };
        let tools = engine.tools();
        let written: [Result<(u32, u32), EngineError>; 4] = std::thread::scope(|scope| {
            let jobs = [
                (&preview.before, &files.source_png, &full),
                (&preview.after, &files.restored_png, &full),
                (&before, &chat_source, &chat),
                (&after, &chat_restored, &chat),
            ]
            .map(|(image, path, options)| {
                scope.spawn(move || {
                    kinolift_engine::preview::write_png(tools, image, path, options, cancel)
                })
            });
            jobs.map(|j| {
                j.join()
                    .unwrap_or_else(|_| Err(EngineError::Internal("a PNG writer panicked".into())))
            })
        });
        let result = written
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .and_then(|_| {
                Ok(PreviewImages {
                    source: base64_file(&chat_source)?,
                    restored: base64_file(&chat_restored)?,
                    files: PreviewFiles {
                        source_png: files.source_png.clone(),
                        restored_png: files.restored_png.clone(),
                    },
                })
            });
        for path in [&chat_source, &chat_restored] {
            let _ = std::fs::remove_file(path);
        }
        match &result {
            Ok(_) => self.keep(&[files.source_png, files.restored_png]),
            Err(_) => {
                for path in [&files.source_png, &files.restored_png] {
                    let _ = std::fs::remove_file(path);
                }
            }
        }
        result
    }

    /// Keep `paths`, removing the files of the oldest previews beyond
    /// [`KEPT_PREVIEWS`].
    fn keep(&self, paths: &[PathBuf]) {
        let mut kept = self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        kept.extend(paths.iter().cloned());
        while kept.len() > KEPT_PREVIEWS * 2 {
            if let Some(old) = kept.pop_front() {
                let _ = std::fs::remove_file(old);
            }
        }
    }
}

/// The middle of `image`, at most [`CHAT_WIDTH`] × [`DETAIL_HEIGHT`] as
/// shown (pixels stretched by their aspect ratio).
fn detail(image: &Rgb48Image) -> Rgb48Image {
    let sar = image.sar;
    let stretch = if sar.num > 0 && sar.den > 0 {
        #[allow(clippy::cast_precision_loss, reason = "a pixel aspect ratio")]
        let s = sar.num as f64 / sar.den as f64;
        s
    } else {
        1.0
    };
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a positive width within the image"
    )]
    let max_w = (f64::from(CHAT_WIDTH) / stretch).floor().max(1.0) as u32;
    let w = image.width.min(max_w);
    let h = image.height.min(DETAIL_HEIGHT);
    let (x0, y0) = ((image.width - w) / 2, (image.height - h) / 2);
    let row = image.width as usize * 6;
    let mut data = Vec::with_capacity(w as usize * h as usize * 6);
    for y in y0..y0 + h {
        let start = y as usize * row + x0 as usize * 6;
        data.extend_from_slice(&image.data[start..start + w as usize * 6]);
    }
    Rgb48Image {
        width: w,
        height: h,
        sar,
        data,
    }
}

fn base64_file(path: &Path) -> Result<String, EngineError> {
    let bytes = std::fs::read(path).map_err(|source| {
        EngineError::Media(kinolift_media::MediaError::Io {
            action: "cannot read",
            path: path.to_path_buf(),
            source,
        })
    })?;
    Ok(base64::engine::general_purpose::STANDARD.encode(bytes))
}

/// `kinolift doctor --json`, run as a child: the GPU checks load drivers,
/// which is best kept out of the server's own process, and the report is
/// exactly the command's. Stopped when `stopping` is cancelled.
fn doctor_report(
    options: &Options,
    stopping: &CancelToken,
) -> Result<serde_json::Value, EngineError> {
    let internal = |what: String| EngineError::Internal(what);
    let exe = std::env::current_exe()
        .map_err(|e| internal(format!("cannot find kinolift itself: {e}")))?;
    let mut cmd = Command::new(exe);
    if let Some(dir) = &options.ffmpeg_dir {
        cmd.arg("--ffmpeg-dir").arg(dir);
    }
    for dir in &options.models_dirs {
        cmd.arg("--models-dir").arg(dir);
    }
    cmd.args(["doctor", "--json"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let mut child = cmd
        .spawn()
        .map_err(|e| internal(format!("cannot run kinolift doctor: {e}")))?;
    let mut stdout = child.stdout.take();
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        if let Some(out) = stdout.as_mut() {
            let _ = out.read_to_string(&mut text);
        }
        text
    });
    let deadline = Instant::now() + DOCTOR_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if stopping.is_cancelled() => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader.join();
                return Err(EngineError::Cancelled);
            }
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(25)),
            Ok(None) | Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(EngineError::InvalidRequest {
                    code: "doctor_timeout",
                    message: "the system check did not finish in time".into(),
                    hint: "Run `kinolift doctor` in a terminal to see where it stops.".into(),
                });
            }
        }
    }
    let text = reader.join().unwrap_or_default();
    serde_json::from_str(&text)
        .map_err(|e| internal(format!("kinolift doctor printed no report ({e})")))
}

impl ServerHandler for Server {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(
                Implementation::new("kinolift", env!("CARGO_PKG_VERSION"))
                    .with_title("Kinolift")
                    .with_description("Local video restoration and upscaling, on any GPU."),
            )
            .with_instructions(INSTRUCTIONS)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult::with_all_items(self.state.tools.clone()))
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        self.state.tools.iter().find(|t| t.name == name).cloned()
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        stdio::test_noise("before a tool call");
        let name = request.name.to_string();
        if self.get_tool(&name).is_none() {
            return Err(McpError::invalid_params(
                format!("there is no tool {name:?}"),
                None,
            ));
        }
        let result = match self.call(request, &context).await {
            Ok(result) => result,
            Err(e) => {
                let info = e.info();
                tracing::debug!(tool = %name, code = %info.code, "tool failed: {}", info.message);
                failure(info)
            }
        };
        stdio::test_noise("after a tool call");
        Ok(result.into())
    }
}

/// `kinolift mcp`; returns the exit code.
pub fn run(options: Options, tools: Result<FfmpegTools, EngineError>) -> u8 {
    let protocol = match stdio::take() {
        Ok(protocol) => protocol,
        Err(e) => {
            errln!("kinolift mcp: cannot take stdin and stdout for the protocol: {e}");
            return exit::FAILED;
        }
    };
    stdio::test_noise("at start");
    let cwd =
        match std::env::current_dir().and_then(|cwd| kinolift_engine::paths::canonicalize(&cwd)) {
            Ok(cwd) => cwd,
            Err(e) => {
                errln!("kinolift mcp: cannot read the working folder: {e}");
                return exit::FAILED;
            }
        };
    // Owned here, not by the state that running work may still hold, so
    // that it is removed whenever the server stops.
    let preview_dir = match tempfile::Builder::new().prefix("kinolift-mcp-").tempdir() {
        Ok(dir) => dir,
        Err(e) => {
            errln!("kinolift mcp: cannot make a temporary folder for previews: {e}");
            return exit::FAILED;
        }
    };
    let previews = Previews {
        dir: preview_dir.path().to_path_buf(),
        next: AtomicU64::new(0),
        busy: Mutex::new(()),
        kept: Mutex::new(VecDeque::new()),
    };
    let engine = tools
        .map(|t| Arc::new(Engine::new(t)))
        .map_err(|e| e.info());
    let jobs = engine.as_ref().ok().map(|e| Jobs::start(Arc::clone(e)));
    let state = Arc::new(State {
        cwd,
        options,
        engine,
        jobs,
        previews,
        stopping: CancelToken::new(),
        work: Arc::new(InFlight::default()),
        tools: tool_list(),
    });
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(e) => {
            errln!("kinolift mcp: cannot start: {e}");
            return exit::FAILED;
        }
    };
    // Ctrl-C, SIGTERM or SIGHUP: stop the jobs and the server; a second
    // signal quits at once, removing unfinished files.
    let stop = Arc::new(tokio::sync::Notify::new());
    let signal = CancelToken::new();
    crate::interrupt::install(&signal, false, &Ui::stderr());
    let _on_signal = {
        let stop = Arc::clone(&stop);
        let state = Arc::clone(&state);
        signal.on_cancel(move || {
            state.begin_stop();
            stop.notify_one();
        })
    };
    tracing::info!(folder = %state.cwd.display(), "kinolift mcp serving on stdio");
    let served = runtime.block_on(serve(
        Server {
            state: Arc::clone(&state),
        },
        protocol,
        &stop,
    ));
    state.begin_stop();
    let deadline = Instant::now() + SHUTDOWN_PATIENCE;
    let jobs_stopped = state
        .jobs
        .as_ref()
        .is_none_or(|jobs| jobs.shutdown(SHUTDOWN_PATIENCE));
    let idle = state
        .work
        .wait_idle(deadline.saturating_duration_since(Instant::now()));
    // A blocked read of the client's input must not keep the process.
    runtime.shutdown_timeout(Duration::from_millis(500));
    let code = match served {
        Ok(()) if signal.is_cancelled() => exit::CANCELLED,
        Ok(()) => exit::OK,
        Err(e) => {
            errln!("kinolift mcp: {e}");
            exit::FAILED
        }
    };
    if let Err(e) = preview_dir.close() {
        tracing::warn!("cannot remove the previews' temporary folder: {e}");
    }
    if !(jobs_stopped && idle) {
        // Work did not stop in time (a model running a tile that cannot be
        // cut short, on a slow device). Leaving through the exit handlers
        // would destroy ncnn's GPU state under its threads and crash; quit
        // without running them, but not without removing the files that
        // work registered, which its own unwinding would have removed.
        errln!("kinolift mcp: the work in flight did not stop in time; quitting without it");
        crate::interrupt::clean_up_and_exit_now(code);
    }
    code
}

/// The client's messages, telling `ended` the moment they end (the client
/// closed its end, or reading failed): the server then stops its work at
/// once rather than after answering the requests in flight.
struct Input<R> {
    inner: R,
    ended: Option<Box<dyn FnOnce() + Send>>,
}

impl<R: AsyncRead + Unpin> AsyncRead for Input<R> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        let before = buf.filled().len();
        let room = buf.remaining() > 0;
        let polled = Pin::new(&mut self.inner).poll_read(cx, buf);
        let ended = match &polled {
            Poll::Ready(Ok(())) => room && buf.filled().len() == before,
            Poll::Ready(Err(_)) => true,
            Poll::Pending => false,
        };
        if ended && let Some(ended) = self.ended.take() {
            ended();
        }
        polled
    }
}

/// Serve until the client leaves or `stop` is notified.
async fn serve(
    server: Server,
    protocol: stdio::Protocol,
    stop: &tokio::sync::Notify,
) -> Result<(), String> {
    let state = Arc::clone(&server.state);
    let input = Input {
        inner: tokio::fs::File::from_std(protocol.input),
        // Off the protocol's thread: stopping kills FFmpeg processes.
        ended: Some(Box::new(move || {
            let stopper = Arc::clone(&state);
            let spawned = std::thread::Builder::new()
                .name("kinolift-mcp-stop".into())
                .spawn(move || stopper.begin_stop());
            if spawned.is_err() {
                state.begin_stop();
            }
        })),
    };
    let output = tokio::fs::File::from_std(protocol.output);
    let running = tokio::select! {
        running = rmcp::serve_server(server, (input, output)) => running,
        () = stop.notified() => return Ok(()),
    };
    let running = match running {
        Ok(running) => running,
        // A client that leaves before its first message is no failure.
        Err(rmcp::service::ServerInitializeError::ConnectionClosed(_)) => return Ok(()),
        Err(e) => return Err(format!("the session could not start: {e}")),
    };
    let token = running.cancellation_token();
    let waiting = running.waiting();
    tokio::pin!(waiting);
    tokio::select! {
        quit = &mut waiting => {
            tracing::info!("the client left: {quit:?}");
        }
        () = stop.notified() => {
            token.cancel();
            let _ = waiting.await;
        }
    }
    Ok(())
}
