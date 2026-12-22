//! Kinolift's job engine.
//!
//! A job turns one input video into one output video:
//!
//! 1. **Probe** the container and streams, then **prepare** the frame
//!    processor (load the model) when it is built for the job.
//! 2. **Scan** a few hundred frames to decide whether to deinterlace.
//! 3. **Analyse** the whole stream once, recording every frame's timestamp,
//!    so the output can be checked frame by frame.
//! 4. **Choose an encoder** that works on this machine and keeps what the
//!    source has (bit depth, HDR metadata).
//! 5. **Render**: decode to 16-bit RGB, run a [`FrameProcessor`], encode,
//!    in segments of about ten seconds each.
//! 6. **Mux**: join the segments into the output, with the source's audio,
//!    subtitles, chapters and metadata.
//! 7. **Verify** the output against the source, then put it in place.
//!
//! Every step reports [`Event`]s; the last event is always
//! [`Event::Done`] or [`Event::Failed`], even when a stage panics.
//!
//! Before any work, a job checks the request alone (paths, encoder names,
//! codec and container) and takes an exclusive lock on its output, so a
//! typo fails in a second and two jobs can never write the same file.
//!
//! Jobs are resumable. A job keeps its analysis and its finished segments
//! in a folder next to the output, `.<output name>.kinolift/`, until the
//! output is in place. A job that stops, however it stops (cancelled,
//! failed, killed, or the machine lost power), leaves them there, and the
//! same job run again continues from its first unfinished segment: the
//! result is the same as if it had never stopped, to the byte with a
//! deterministic encoder. A run whose settings differ fails with
//! `job_mismatch` instead of mixing two jobs; [`JobSpec::restart`] starts
//! over. The folder holds about the output's size in segments, and the
//! join needs as much again for a moment.

mod cleanup;
mod error;
mod job;
mod meter;
mod output;
pub mod paths;
pub mod preview;
pub mod processor;
mod render;
pub mod select;
pub mod summary;

use cleanup::Registration;
pub use cleanup::{EmergencyCleanup, emergency_cleanup};
pub use error::{EngineError, processor_advice};
pub use job::RESUME_ADVICE;
use job::{Job, Resumable, SegmentDone, SegmentRecord};
pub use meter::Meter;
use output::OutputLock;
pub use preview::{
    JobEstimate, PngDepth, PngOptions, Preview, PreviewAt, PreviewSpec, PreviewTiming, Rgb48Image,
};
pub use processor::{FrameProcessor, Identity, Prepare, ProcessorError, with_setup_findings};

use kinolift_media::analyze::{self, AnalyzeOptions, Deinterlace, ScanType};
use kinolift_media::color::OutputColor;
use kinolift_media::decode::{DecodeOptions, Decoder};
use kinolift_media::encode::{
    self, Codec, EncodeJob, EncodeNote, EncodeOptions, FrameSize, Quality, VideoEncoder,
};
use kinolift_media::mux;
use kinolift_media::probe::{ProbeOptions, Rational};
use kinolift_media::segment::FinishedSegment;
use kinolift_media::timeline::Timeline;
use kinolift_media::verify::{self, FrameGeometry, VerifyOptions};
use kinolift_media::{CancelToken, FfmpegTools, MediaError, ProbeCard};
use kinolift_proto::{Event, Finding, JobReport, RenderPlan, Severity, Stage, VerifySummary};
use render::{Rendered, Segments, Stored, Todo};
use serde::{Deserialize, Serialize};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Frames sampled at each of the scan's positions.
const SCAN_FRAMES_PER_WINDOW: u32 = 200;

/// Largest frame side a processor may produce (the H.264/HEVC level limits
/// sit at 8192; FFV1 and ProRes go to 16384).
const MAX_SIDE: u32 = 16_384;

/// A source counts as cut short when the decodable video ends this many
/// seconds, or [`TRUNCATION_SHARE`] of its declared length, before the
/// length it declares, whichever is more.
const TRUNCATION_SECONDS: f64 = 1.0;

/// See [`TRUNCATION_SECONDS`].
const TRUNCATION_SHARE: f64 = 0.02;

/// Why an output is not checked when the job was stopped before its check.
const CHECK_SKIPPED: &str = "the check was skipped because the job was cancelled";

/// Why an output is not checked when the job was stopped during its check.
const CHECK_INTERRUPTED: &str = "the check was interrupted when the job was cancelled";

/// The restoration tiers of the product plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    /// Fast restoration with small convolutional models (ncnn, Vulkan or
    /// the CPU).
    Fast,
    /// Diffusion restoration (`SeedVR2`); planned.
    Quality,
}

/// The tiers this version can run. Interfaces must not offer, or call
/// supported, a tier missing here, whatever the hardware could do.
pub const IMPLEMENTED_TIERS: &[Tier] = &[Tier::Fast];

impl Tier {
    /// Whether this version can run the tier.
    pub fn is_implemented(self) -> bool {
        IMPLEMENTED_TIERS.contains(&self)
    }
}

/// Whether to deinterlace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeinterlaceMode {
    /// Measure the picture structure and deinterlace when it is interlaced.
    #[default]
    Auto,
    /// Never deinterlace.
    Off,
}

/// What to do.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobSpec {
    /// Source video.
    pub input: PathBuf,
    /// The video stream to restore, by its index among all the file's
    /// streams (as `ffprobe` numbers them), or `None` for the one Kinolift
    /// chooses: the default-flagged one, else the largest picture.
    #[serde(default)]
    pub video_stream: Option<u32>,
    /// Output file; its extension picks the container.
    pub output: PathBuf,
    /// Video codec, or `None` to choose the best that works.
    pub codec: Option<Codec>,
    /// A specific FFmpeg encoder, overriding the automatic choice.
    pub encoder: Option<String>,
    /// How hard to compress.
    pub quality: Quality,
    /// Deinterlacing.
    pub deinterlace: DeinterlaceMode,
    /// Replace an existing output file. An unfinished job for the output
    /// is still resumed; only the finished file is replaced. Without it, a
    /// job replaces only its own output that failed its check, as long as
    /// that file is untouched.
    pub overwrite: bool,
    /// Discard the unfinished job for this output, if there is one, and
    /// start over. Without it a stopped job resumes where it stopped, and
    /// a job with other settings is refused with `job_mismatch`.
    #[serde(default)]
    pub restart: bool,
    /// How many frames each segment holds, or `None` for about ten seconds
    /// of the source (within 48 and 600 frames), which is right for real
    /// jobs: a crash loses at most one segment, and the encoder restarts
    /// cost nothing measurable. Smaller segments exist for tests, which
    /// resume short clips. A resumed job keeps the plan it started with.
    #[serde(default)]
    pub segment_frames: Option<u32>,
}

impl JobSpec {
    /// A job with default settings.
    pub fn new(input: impl Into<PathBuf>, output: impl Into<PathBuf>) -> Self {
        Self {
            input: input.into(),
            video_stream: None,
            output: output.into(),
            codec: None,
            encoder: None,
            quality: Quality::default(),
            deinterlace: DeinterlaceMode::default(),
            overwrite: false,
            restart: false,
            segment_frames: None,
        }
    }
}

/// Runs jobs with one set of FFmpeg tools. Cheap to clone and share
/// between threads.
#[derive(Debug, Clone)]
pub struct Engine {
    tools: Arc<FfmpegTools>,
}

/// Settle a job's outcome and report it as its last event.
///
/// A panic anywhere in the job becomes an internal error. An error that a
/// cancellation causes on its way (FFmpeg stopped by the same stop signal)
/// is reported as the cancellation it is, even when it comes a moment
/// before the stop request does (see [`CANCEL_GRACE`]). When the job kept
/// work for a later run (`kept`), a `resumable` finding says what, and the
/// error's advice ends by saying how to resume. Reporting cannot panic the
/// caller: the most likely panic is the event callback itself (a closed
/// terminal), and calling it again would only panic again.
fn conclude(
    outcome: std::thread::Result<Result<JobReport, EngineError>>,
    kept: Option<Resumable>,
    cancel: &CancelToken,
    emit: &mut dyn FnMut(Event),
) -> Result<JobReport, EngineError> {
    let result = match outcome {
        Ok(result) => result,
        Err(payload) => Err(EngineError::Internal(format!(
            "panic: {}",
            render::panic_message(payload.as_ref())
        ))),
    };
    let result = result.map_err(|e| {
        if caused_by_cancel(&e, cancel) {
            EngineError::Cancelled
        } else {
            e
        }
    });
    let last = match &result {
        Ok(report) => Event::Done(report.clone()),
        Err(e) => {
            let mut info = e.info();
            if let Some(kept) = kept.filter(|_| resumes_after(e)) {
                let _ = catch_unwind(AssertUnwindSafe(|| {
                    emit(Event::Finding(kept.finding()));
                }));
                info.hint = Some(match info.hint {
                    Some(hint) => format!("{hint} {}", kept.hint()),
                    None => kept.hint(),
                });
            }
            Event::Failed(info)
        }
    };
    let _ = catch_unwind(AssertUnwindSafe(|| emit(last)));
    result
}

/// Whether running the same job again after `e` resumes it: not when the
/// run was refused because it is not that job, or cannot use its folder.
fn resumes_after(e: &EngineError) -> bool {
    !matches!(
        e,
        EngineError::InvalidRequest {
            code: "job_mismatch"
                | "job_folder_unsafe"
                | "job_newer"
                | "job_version_changed"
                | "job_encoder_gone",
            ..
        }
    )
}

/// How long a failure that a stop request can cause waits for that request.
/// A stop signal can reach FFmpeg as well as Kinolift: not the terminal's
/// Ctrl-C (FFmpeg runs in a process group of its own), but a service
/// manager's, which goes to every process of the service at once. FFmpeg
/// can then stop, and the job fail, before the caller's signal thread has
/// cancelled the job; a busy machine can delay that thread. Only such
/// failures wait, and only when no stop request has arrived yet.
const CANCEL_GRACE: Duration = Duration::from_millis(250);

/// [`CANCEL_GRACE`] for a failure whose cause is a signal that killed FFmpeg
/// or ffprobe: a stop request is then the likely reason, and a machine busy
/// with many more programs than it has cores can delay the signal thread
/// for longer than [`CANCEL_GRACE`].
const KILLED_GRACE: Duration = Duration::from_secs(3);

/// Whether `cancel` is set, now or within `grace`.
fn cancelled_soon(cancel: &CancelToken, grace: Duration) -> bool {
    let deadline = Instant::now() + grace;
    while !cancel.is_cancelled() {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    true
}

/// Whether `e` is the job's cancellation, or what a cancellation causes on
/// its way (see [`EngineError::may_follow_cancel`]) with the stop request
/// arriving now or within [`CANCEL_GRACE`] ([`KILLED_GRACE`] when a signal
/// killed the tool).
fn caused_by_cancel(e: &EngineError, cancel: &CancelToken) -> bool {
    let grace = match e {
        EngineError::Media(e) if e.tool_killed() => KILLED_GRACE,
        _ => CANCEL_GRACE,
    };
    matches!(e, EngineError::Cancelled) || (e.may_follow_cancel() && cancelled_soon(cancel, grace))
}

/// Where a job's frame processor comes from.
enum Processing<'a> {
    /// Built by the caller.
    Ready(Box<dyn FrameProcessor>),
    /// Built inside the job, after the probe.
    Prepare(Prepare<'a>),
}

impl Engine {
    /// An engine using `tools`.
    pub fn new(tools: impl Into<Arc<FfmpegTools>>) -> Self {
        Self {
            tools: tools.into(),
        }
    }

    /// The FFmpeg tools in use.
    pub fn tools(&self) -> &FfmpegTools {
        &self.tools
    }

    /// Run `spec` without restoring the pixels (a verified round trip).
    ///
    /// # Errors
    ///
    /// See [`Engine::run_with`].
    pub fn run(
        &self,
        spec: &JobSpec,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<JobReport, EngineError> {
        self.run_with(spec, Box::new(Identity), cancel, emit)
    }

    /// Run `spec`, passing every frame through `processor`.
    ///
    /// Emits events as the job goes; the last one is [`Event::Done`] or
    /// [`Event::Failed`], matching the result.
    ///
    /// # Errors
    ///
    /// Any failure of a stage, a failed output verification (the output is
    /// kept), or cancellation ([`EngineError::VerifyInterrupted`] when the
    /// output was already complete, which keeps it). Partial output is never
    /// left behind. Another job writing the same output makes this one fail
    /// at once with [`EngineError::OutputBusy`].
    pub fn run_with(
        &self,
        spec: &JobSpec,
        processor: Box<dyn FrameProcessor>,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<JobReport, EngineError> {
        self.run_job(spec, Processing::Ready(processor), cancel, emit)
    }

    /// Run `spec`, building the processor with `prepare` once the source is
    /// probed (the [`Stage::Prepare`] stage). Loading a model this way puts
    /// its failures in the job's own report, and spares the user a long
    /// analysis when the model cannot run.
    ///
    /// # Errors
    ///
    /// As [`Engine::run_with`], plus [`EngineError::ProcessorSetup`].
    pub fn run_prepared(
        &self,
        spec: &JobSpec,
        prepare: Prepare<'_>,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<JobReport, EngineError> {
        self.run_job(spec, Processing::Prepare(prepare), cancel, emit)
    }

    /// Run a job and report its outcome. What the job registers for an
    /// emergency exit outlives the job's own work until its last event is
    /// out: a quit in between still finds the output the job kept.
    fn run_job(
        &self,
        spec: &JobSpec,
        processing: Processing<'_>,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<JobReport, EngineError> {
        let registration = Registration::new();
        let kept = Mutex::new(None);
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            self.execute(spec, processing, &registration, &kept, cancel, emit)
        }));
        let kept = kept.into_inner().unwrap_or_else(PoisonError::into_inner);
        conclude(outcome, kept, cancel, emit)
    }

    fn execute(
        &self,
        spec: &JobSpec,
        processing: Processing<'_>,
        registration: &Registration,
        kept: &Mutex<Option<Resumable>>,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<JobReport, EngineError> {
        let started = Instant::now();
        let tools = &self.tools;

        // The request alone: fails in a second, before any media is read.
        if spec.segment_frames == Some(0) {
            return Err(EngineError::InvalidJob(
                "a segment must hold at least one frame".into(),
            ));
        }
        // An output that failed its check is the job's own to replace when
        // the same job runs again.
        let (paths, overwrite) =
            match output::check_paths(&spec.input, &spec.output, spec.overwrite) {
                Err(EngineError::OutputExists(output)) => {
                    if !leftover_of_job(&output, registration) {
                        return Err(EngineError::OutputExists(output));
                    }
                    (output::check_paths(&spec.input, &output, true)?, true)
                }
                paths => (paths?, spec.overwrite),
            };
        select::validate_request(tools, paths.container, spec.codec, spec.encoder.as_deref())?;
        // Everything the job creates is registered for an emergency exit.
        let _claim = reserve_output(&paths, registration, overwrite, emit)?;
        // A job for this output that finished, but stopped before it
        // removed its folder, is forgotten (an output it would replace).
        job::clear_finished(&paths.output);
        check_cancel(cancel)?;
        // An unfinished job for this output is resumed, unless it was for
        // something else; that is known before any work.
        let identity =
            job::Identity::of_request(spec, &paths.input, &paths.output, paths.container)?;
        let mut job = Job::open(
            &paths.output,
            identity,
            &tools.build.version,
            spec.restart,
            kept,
            emit,
        )?;
        check_cancel(cancel)?;

        let card = self.probe(spec, cancel, emit)?;
        check_cancel(cancel)?;
        check_source(tools, &card, cancel)?;
        let mut processor = build_processor(processing, &card, cancel, emit)?;
        job.set_processor(processor.identity(), &paths.output)?;

        let work = work_dir(registration)?;
        let (deinterlace, timeline, lengths) =
            self.analysis(spec, &card, work.path(), &mut job, cancel, emit)?;
        emit_all(emit, job.plan(&timeline, spec.segment_frames));
        let source = Analysed {
            card: &card,
            timeline: &timeline,
            deinterlace,
        };
        let (decoder, encode_job) = self.choose_encoder(
            spec,
            overwrite,
            &paths,
            &source,
            processor.as_ref(),
            &mut job,
            work.path(),
            cancel,
            emit,
        )?;
        // From here on a stop keeps every finished segment. The files still
        // to be written go on an emergency exit, which leaves the folder
        // holding finished work only.
        job.begin()?;
        for unfinished in job.unfinished_files() {
            registration.partial(&unfinished);
        }
        let mut space = Space::new(job.dir(), timeline.len() as u64, &job.segments());
        let rendered = self.render_segments(
            &job,
            &encode_job,
            &source,
            decoder,
            processor.as_mut(),
            &mut space,
            cancel,
            emit,
        )?;
        drop(processor);
        let finished = Finished {
            rendered,
            lengths,
            started,
        };
        self.deliver(
            job,
            &source,
            &encode_job,
            finished,
            &mut space,
            registration,
            cancel,
            emit,
        )
    }

    /// Choose the encoder for the job's frames (the [`Stage::Encoder`]
    /// stage), plan the other streams, and report the plan. Starts the
    /// decoder at the first segment to render: its frame size is the
    /// processor's input. A resumed job uses the encoder it started with.
    ///
    /// # Errors
    ///
    /// No encoder works, the streams cannot be planned, or the video
    /// differs from the unfinished job's (`job_mismatch`).
    #[allow(
        clippy::too_many_arguments,
        reason = "the parts of a job, each used once"
    )]
    fn choose_encoder(
        &self,
        spec: &JobSpec,
        overwrite: bool,
        paths: &output::Paths,
        source: &Analysed<'_>,
        processor: &dyn FrameProcessor,
        job: &mut Job<'_>,
        work: &Path,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<(Decoder, EncodeJob), EngineError> {
        let tools = &self.tools;
        let Analysed {
            card,
            timeline,
            deinterlace,
        } = *source;
        emit(Event::Stage {
            stage: Stage::Encoder,
        });
        // The decoder first: the frame size the encoder must code is known
        // from it. Its FFmpeg waits on the pipe until the render reads.
        let first_todo = job
            .segments()
            .iter()
            .find(|s| !s.done)
            .map_or(0, |s| s.start);
        let decoder = spawn_decoder(tools, card, timeline, deinterlace, first_todo, cancel)?;
        let (width, height) = output_size(&decoder, processor)?;
        let resumed_encoder = job.resumed_encoder().map(str::to_string);
        let (encoder, compromises) = select::select(
            tools,
            card,
            paths.container,
            spec.codec,
            resumed_encoder.as_deref().or(spec.encoder.as_deref()),
            spec.quality,
            Some(FrameSize {
                // Odd sides are padded to even for the encoder.
                width: width + (width & 1),
                height: height + (height & 1),
                rate: job_rate(timeline, card),
            }),
        )
        .map_err(|e| match &resumed_encoder {
            Some(name) => encoder_gone(name, &e),
            None => e,
        })?;
        emit_all(emit, compromises);
        check_cancel(cancel)?;
        // Each audio and subtitle stream as the output's container takes
        // it, tried with a few packets in a file of that container.
        let streams =
            encode::plan_streams_checked(tools, card, paths.container, work, Some(cancel))?;
        let video = OutputVideo {
            encoder,
            width,
            height,
            sar: output_sar(
                processor,
                decoder.sar(),
                (decoder.width(), decoder.height()),
                (width, height),
            ),
        };
        let encode_job = encode_job(paths, card, video, timeline, streams, overwrite);
        job.set_video(video_identity(&encode_job), &paths.output)?;
        announce_plan(
            card,
            &encode_job,
            timeline,
            &decoder,
            processor,
            deinterlace,
            emit,
        );
        check_cancel(cancel)?;
        Ok((decoder, encode_job))
    }

    /// Render the segments not done yet (the [`Stage::Render`] stage),
    /// recording each as it is stored. `None` when an earlier run rendered
    /// them all.
    ///
    /// # Errors
    ///
    /// Any stage of the render failed, or the job was cancelled; the
    /// segments stored stay.
    #[allow(
        clippy::too_many_arguments,
        reason = "the parts of a job, each used once"
    )]
    fn render_segments(
        &self,
        job: &Job<'_>,
        encode_job: &EncodeJob,
        source: &Analysed<'_>,
        decoder: Decoder,
        processor: &mut dyn FrameProcessor,
        space: &mut Space,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Option<Rendered>, EngineError> {
        let timeline = source.timeline;
        let segments = job.segments();
        emit_all(emit, resumed_finding(job, &segments));
        emit_all(emit, space.check());
        emit(Event::Stage {
            stage: Stage::Render,
        });
        let todo = segments
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.done)
            .map(|(index, s)| {
                Ok(Todo {
                    index,
                    start: s.start,
                    frames: s.frames,
                    path: job.segment_path(&s.file),
                    partial: job.partial_path(&s.file),
                    first_pts: pts_at(timeline, s.start)?,
                })
            })
            .collect::<Result<Vec<Todo>, EngineError>>()?;
        if todo.is_empty() {
            return Ok(None);
        }
        let plan = Segments {
            tools: &self.tools,
            job: encode_job,
            timeline_start: timeline.pts[0],
            // A stop kills every encoder's FFmpeg at once, also while it
            // finishes its file, rather than waiting on it.
            options: EncodeOptions::default().with_cancel(cancel.clone()),
            todo,
            done_before: segments.iter().filter(|s| s.done).map(|s| s.frames).sum(),
            total: timeline.len() as u64,
        };
        // What each segment records about how it was made.
        let encoder_name = encode_job.encoder.name.clone();
        let processed_by = processor.describe();
        let on_done = |s: &Stored| {
            job.segment_done(&SegmentDone {
                index: s.index,
                encoder: encoder_name.clone(),
                processor: processed_by.clone(),
            })
        };
        let mut on_stored = |s: &Stored| {
            space.stored(s.segment.frames, s.bytes);
            space.check().into_iter().collect()
        };
        let tools = &self.tools;
        let respawn = |start: u64| {
            Decoder::spawn(
                tools,
                source.card,
                Arc::clone(timeline),
                &decode_options(source.card, source.deinterlace, start, cancel)?,
            )
        };
        render::render(
            decoder,
            &respawn,
            processor,
            &plan,
            &on_done,
            &mut on_stored,
            cancel,
            emit,
        )
        .map(Some)
    }

    /// Join the segments into the output (the [`Stage::Mux`] stage), check
    /// it (the [`Stage::Verify`] stage), put it in place, remove the job
    /// folder, and report.
    ///
    /// # Errors
    ///
    /// The join failed (the segments stay, and the next run only joins
    /// them), or the output failed its check, or was kept under another
    /// name.
    #[allow(
        clippy::too_many_arguments,
        reason = "the parts of a job, each used once"
    )]
    fn deliver(
        &self,
        mut job: Job<'_>,
        source: &Analysed<'_>,
        encode_job: &EncodeJob,
        finished: Finished,
        space: &mut Space,
        registration: &Registration,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<JobReport, EngineError> {
        let Finished {
            rendered,
            lengths,
            started,
        } = finished;
        let (card, timeline) = (source.card, source.timeline);
        let total = timeline.len() as u64;
        emit(Event::Stage { stage: Stage::Mux });
        let joining = Instant::now();
        let segments = job
            .segments()
            .iter()
            .map(|s| {
                Ok(FinishedSegment {
                    path: job.segment_path(&s.file),
                    first_pts: pts_at(timeline, s.start)?,
                    frames: s.frames,
                })
            })
            .collect::<Result<Vec<FinishedSegment>, EngineError>>()?;
        emit_all(emit, space.check_join());
        // The joined file is written under the unfinished name; before, a
        // file of that name was not this job's (see `reserve_output`).
        registration.partial(&output::partial_path(&encode_job.output));
        let mut meter = Meter::new(Stage::Mux, Some(total));
        let muxed = mux::mux_segments(
            &self.tools,
            card,
            encode_job,
            timeline.pts[0],
            &segments,
            &EncodeOptions::default().with_cancel(cancel.clone()),
            &mut |p| {
                if let Some(info) = meter.tick(p.frames) {
                    emit(Event::Progress(info));
                }
            },
        )
        .map_err(|e| job.join_failed(e))?;
        emit(Event::Progress(meter.finish(total)));
        emit_all(emit, muxed.notes().iter().map(note_finding));
        emit_all(
            emit,
            rendered
                .as_ref()
                .map(|r| r.findings.clone())
                .into_iter()
                .flatten(),
        );

        // The joined video is complete: it takes the output's name before
        // its check, so that a stop or a crash during the check (which reads
        // the whole file) leaves the user's result in place, unchecked, as
        // a single-pass job did. A file that appeared at the output is never
        // replaced: the video is kept under another name, and not checked.
        // The record says first that the job is finished (a rename keeps
        // the file's size and time), so that a later run that finds this
        // file at the output knows, should this one stop before its folder
        // is removed. Without the record (it could not be written), the
        // folder is still removed at the end.
        let recorded = job.record_muxed(muxed.path()).is_ok();
        let flush = rendered.as_ref().map_or(Duration::ZERO, |r| r.flush) + joining.elapsed();
        let (output, kept_as) = match muxed.place() {
            Ok(output) => (output, None),
            Err(MediaError::OutputKept { kept, reason }) => (kept, Some(reason)),
            Err(e) => return Err(e.into()),
        };
        let written = Written {
            frames: total,
            elapsed: rendered.as_ref().map_or(Duration::ZERO, |r| r.elapsed),
            flush,
            steady_fps: rendered.as_ref().and_then(|r| r.steady_fps),
        };
        let why = kept_as.clone().unwrap_or_else(|| CHECK_INTERRUPTED.into());
        let mut report = written_report(
            output,
            &written,
            lengths,
            encode_job,
            unchecked(timeline, why),
            started,
        );
        registration.kept(&report, started);
        if let Some(reason) = kept_as {
            emit_all(emit, job.complete());
            return Err(EngineError::OutputKept {
                report: Box::new(report),
                reason,
            });
        }
        // The output is in place: an emergency exit removes the folder now.
        if recorded {
            registration.finished_job(job.dir(), &job.files());
        }

        emit(Event::Stage {
            stage: Stage::Verify,
        });
        let check = self.check_output(card, timeline, encode_job, &report.output, cancel, emit);
        emit_all(emit, lengths.late_finding(&check.audio_s));
        report.source_duration_s = lengths.source_duration_s(&check.audio_s);
        report.verify = check.summary;
        report.elapsed_s = started.elapsed().as_secs_f64();
        if report.verify.ok {
            emit_all(emit, job.complete());
            Ok(report)
        } else if check.interrupted {
            emit_all(emit, job.complete());
            Err(EngineError::VerifyInterrupted(Box::new(report)))
        } else {
            // The segments stay, the damaged ones marked to be rendered
            // again; the folder is no longer for an emergency exit to
            // remove.
            registration.keep_job_folder(job.dir());
            job.check_failed(&self.tools, &report.output, cancel);
            Err(EngineError::VerifyFailed(Box::new(report)))
        }
    }

    /// The deinterlacing decision, the timeline and the source's lengths:
    /// as an earlier run of the job stored them, with what it reported
    /// about them reported again, or measured now (the scan and analysis
    /// stages) and stored for a later run.
    ///
    /// # Errors
    ///
    /// The scan or the analysis failed, or the analysis cannot be stored.
    fn analysis(
        &self,
        spec: &JobSpec,
        card: &ProbeCard,
        work: &Path,
        job: &mut Job<'_>,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<(Option<Deinterlace>, Arc<Timeline>, Lengths), EngineError> {
        if let Some(stored) = job.stored_analysis() {
            emit_all(emit, stored.findings.iter().cloned());
            let timeline = Arc::new(stored.timeline.clone());
            let lengths = Lengths::of(card, &timeline);
            return Ok((stored.deinterlace, timeline, lengths));
        }
        let mut findings = Vec::new();
        let mut tap = |e: Event| {
            if let Event::Finding(f) = &e {
                findings.push(f.clone());
            }
            emit(e);
        };
        let deinterlace = self.decide_deinterlace(spec, card, work, cancel, &mut tap)?;
        let (timeline, lengths) = self.measure(spec, card, work, deinterlace, cancel, &mut tap)?;
        job.store_analysis(deinterlace, &timeline, findings)?;
        Ok((deinterlace, timeline, lengths))
    }

    /// Analyse the source (the [`Stage::Analyze`] stage): when each frame
    /// the decoder will produce is shown, and how long the source says it
    /// is against what can be decoded. Reports what the analysis found.
    ///
    /// # Errors
    ///
    /// The analysis failed, or the video has no decodable frame.
    fn measure(
        &self,
        spec: &JobSpec,
        card: &ProbeCard,
        work: &Path,
        deinterlace: Option<Deinterlace>,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<(Arc<Timeline>, Lengths), EngineError> {
        emit(Event::Stage {
            stage: Stage::Analyze,
        });
        let analysis = self.analyze(card, work, deinterlace, cancel, emit)?;
        // What the analysis found about the source's timing and integrity
        // (decoding errors, gaps, repaired timestamps, a variable rate).
        // A source cut short is the lengths' to tell, below and after the
        // check, once and with the file's own length in mind.
        for f in analysis
            .findings
            .iter()
            .filter(|f| f.code != "source_truncated")
        {
            emit(Event::Finding(summary::finding(f)));
        }
        let timeline = Arc::new(analysis.timeline);
        if timeline.is_empty() {
            return Err(EngineError::InputUnreadable {
                path: spec.input.clone(),
                detail: "the video stream has no decodable frames".into(),
            });
        }
        let lengths = Lengths::of(card, &timeline);
        emit_all(emit, lengths.finding());
        Ok((timeline, lengths))
    }

    /// Check the finished output against the source and against what the
    /// job wrote: the frames as coded (odd sides rounded up), their pixel
    /// shape and colour tags, and a decode of the whole file, reported as
    /// [`Stage::Verify`] progress. A stop ends the check at once.
    fn check_output(
        &self,
        card: &ProbeCard,
        timeline: &Timeline,
        job: &EncodeJob,
        output: &Path,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Check {
        if cancel.is_cancelled() {
            return Check::not_done(timeline, CHECK_SKIPPED.into(), true);
        }
        let (width, height) = encode::coded_size(job);
        let audio_sources = job.streams.audio_sources();
        let options = VerifyOptions {
            audio_sources: &audio_sources,
            color: Some(job.color),
            geometry: Some(FrameGeometry {
                width,
                height,
                sar: job.sar,
            }),
            decode: true,
            cancel: Some(cancel),
        };
        let expected = timeline.len() as u64;
        let mut meter = Meter::new(Stage::Verify, Some(expected));
        let result = verify::verify_with(&self.tools, card, timeline, output, &options, &mut |p| {
            if let Some(info) = meter.tick(p.frames) {
                emit(Event::Progress(info));
            }
        });
        if let Ok(report) = &result {
            let decoded = report.decoded_frames.unwrap_or(expected);
            emit(Event::Progress(meter.finish(decoded)));
        }
        Check::settle(result, expected, cancel)
    }

    /// Probe the source, with the video stream the job names, and report
    /// what it holds.
    fn probe(
        &self,
        spec: &JobSpec,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<ProbeCard, EngineError> {
        emit(Event::Stage {
            stage: Stage::Probe,
        });
        let options = ProbeOptions {
            video_stream: spec.video_stream,
        };
        let card =
            kinolift_media::probe::probe_until(&self.tools, &spec.input, &options, Some(cancel))
                .map_err(|e| unreadable(&spec.input, e))?;
        emit(Event::Source(summary::source(&card)));
        // The probe's interlacing note only reads the flags; the scan
        // measures the picture and reports what is actually done.
        for f in card.findings.iter().filter(|f| f.code != "interlaced") {
            emit(Event::Finding(summary::finding(f)));
        }
        Ok(card)
    }

    /// Decide how to deinterlace: measure the picture, or honour "off".
    fn decide_deinterlace(
        &self,
        spec: &JobSpec,
        card: &ProbeCard,
        work: &Path,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Option<Deinterlace>, EngineError> {
        // Only a stream that signals a field order is flagged: most formats
        // that never signal one (PNG, MJPEG, many AVIs) are progressive.
        let flagged = card.video.field_order.is_interlaced();
        match spec.deinterlace {
            DeinterlaceMode::Off => {
                if flagged {
                    emit(Event::Finding(Finding {
                        code: "deinterlace_disabled".into(),
                        severity: Severity::Warning,
                        message: "The source is flagged as interlaced but deinterlacing is off; combing will remain."
                            .into(),
                    }));
                }
                Ok(None)
            }
            DeinterlaceMode::Auto => {
                emit(Event::Stage { stage: Stage::Scan });
                let report = analyze::detect_scan(
                    &self.tools,
                    card,
                    work,
                    SCAN_FRAMES_PER_WINDOW,
                    Some(cancel),
                )?;
                let rate = card.video.avg_frame_rate.or(card.video.frame_rate);
                if let Some(f) = scan_finding(report.scan, flagged, rate) {
                    emit(Event::Finding(f));
                }
                Ok(report.scan.deinterlace())
            }
        }
    }

    fn analyze(
        &self,
        card: &ProbeCard,
        work: &Path,
        deinterlace: Option<Deinterlace>,
        cancel: &CancelToken,
        emit: &mut dyn FnMut(Event),
    ) -> Result<analyze::Analysis, EngineError> {
        // The analysis counts the frames it measures, which are the
        // deinterlacer's: twice the source's at field rate, four in five
        // after inverse telecine.
        let estimate = estimated_frames(card).map(|n| {
            deinterlace.map_or(n, |d| scale_frames(n, d.output_rate(Rational::new(1, 1))))
        });
        let mut meter = Meter::new(Stage::Analyze, estimate);
        let analysis = analyze::analyze(
            &self.tools,
            card,
            work,
            &AnalyzeOptions {
                deinterlace,
                scene_scores: false,
                cancel: Some(cancel),
                ..AnalyzeOptions::default()
            },
            &mut |p| {
                if let Some(info) = meter.tick(p.frames) {
                    emit(Event::Progress(info));
                }
            },
        )?;
        emit(Event::Progress(
            meter.finish(analysis.timeline.len() as u64),
        ));
        Ok(analysis)
    }
}

/// Lock the output for this job, and clear what an interrupted job left
/// there. The lock is released when the returned guard drops.
fn reserve_output<'r>(
    paths: &output::Paths,
    registration: &'r Registration,
    overwrite: bool,
    emit: &mut dyn FnMut(Event),
) -> Result<Claim<'r>, EngineError> {
    let (lock, finding) = OutputLock::acquire(&paths.output, registration)?;
    claim(paths, registration, lock, finding, overwrite, emit)
}

/// Take the output with `lock`, which `finding` describes when it cannot
/// protect the output. The job's partial file is registered only once its
/// encoder starts: until then a file of that name is a stale one, removed
/// here under a held lock, or, without a lock, possibly another running
/// job's, which an emergency exit must not remove.
fn claim<'r>(
    paths: &output::Paths,
    registration: &'r Registration,
    lock: OutputLock,
    finding: Option<Finding>,
    overwrite: bool,
    emit: &mut dyn FnMut(Event),
) -> Result<Claim<'r>, EngineError> {
    // Another job may have finished this output just before.
    output::check_existing(&paths.input, &paths.output, overwrite)?;
    emit_all(emit, finding);
    emit_all(emit, lock.sweep_stale_partial(&paths.output)?);
    Ok(Claim {
        registration,
        _lock: lock,
    })
}

/// A job's hold on its output while it works on it. When it drops, the
/// job forgets the files it registered for an emergency exit and only then
/// releases the output's lock: from then on files of those names may belong
/// to the next job for the same output, and an emergency exit in this
/// process must leave them alone. A kept output stays registered until the
/// job has reported it.
struct Claim<'r> {
    registration: &'r Registration,
    _lock: OutputLock,
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        // Runs before the fields drop, so while the lock is still held.
        self.registration.forget_files();
    }
}

/// A working directory for the job's temporary files, removed when the
/// returned guard drops.
fn work_dir(registration: &Registration) -> Result<tempfile::TempDir, EngineError> {
    let work = tempfile::Builder::new()
        .prefix("kinolift-")
        .tempdir()
        .map_err(|source| EngineError::WorkDirUnavailable {
            dir: std::env::temp_dir(),
            source,
        })?;
    registration.work_dir(work.path());
    Ok(work)
}

/// For an output that exists: when a job for it finished but was stopped
/// before it removed its folder, remove that folder now; and whether the
/// output is the joined output of the job in that folder that failed its
/// check, which the job may replace. Only with the output's lock held, so
/// a job writing the output right now is left alone, and never on a file
/// system without locks.
fn leftover_of_job(output: &Path, registration: &Registration) -> bool {
    let Ok((lock, None)) = OutputLock::acquire(output, registration) else {
        return false;
    };
    let _claim = Claim {
        registration,
        _lock: lock,
    };
    job::clear_finished(output);
    job::rejected_output(output)
}

/// The error for a resumed job whose encoder no longer works here.
fn encoder_gone(name: &str, e: &EngineError) -> EngineError {
    EngineError::InvalidRequest {
        code: "job_encoder_gone",
        message: format!(
            "the unfinished job for this output was started with the encoder {name}, which does not work now: {e}"
        ),
        hint: "Restart the job to start over with an encoder that works, which discards its finished segments.".into(),
    }
}

/// What the segments of `job`'s video must share, for its identity.
fn video_identity(job: &EncodeJob) -> job::Video {
    job::Video {
        encoder: job.encoder.clone(),
        width: job.width,
        height: job.height,
        sar: job.sar,
        color: job.color,
        time_base: job.time_base,
        frame_rate: job.frame_rate,
        hdr: job.hdr.clone(),
    }
}

/// The timestamp of frame `index` of `timeline`.
///
/// # Errors
///
/// The frame is not in the timeline (a plan that does not fit it).
fn pts_at(timeline: &Timeline, index: u64) -> Result<i64, EngineError> {
    usize::try_from(index)
        .ok()
        .and_then(|i| timeline.pts.get(i))
        .copied()
        .ok_or_else(|| {
            EngineError::Internal(format!(
                "frame {index} is past the timeline's {} frames",
                timeline.len()
            ))
        })
}

/// What a resumed job reuses, for people.
fn resumed_finding(job: &Job<'_>, segments: &[SegmentRecord]) -> Option<Finding> {
    let done: Vec<&SegmentRecord> = segments.iter().filter(|s| s.done).collect();
    let message = if !done.is_empty() {
        let frames: u64 = segments.iter().map(|s| s.frames).sum();
        let done_frames: u64 = done.iter().map(|s| s.frames).sum();
        format!(
            "Resuming: {} of {} segments ({done_frames} of {frames} frames) were rendered by an earlier run of this job and are kept.",
            done.len(),
            segments.len()
        )
    } else if job.stored_analysis().is_some() {
        "Resuming: the analysis an earlier run of this job made is reused.".into()
    } else {
        return None;
    };
    Some(Finding {
        code: "resumed".into(),
        severity: Severity::Info,
        message,
    })
}

/// Whether the output's drive has room for the rest of the job: the
/// segments still to render and the joined output, which for a moment sits
/// beside the segments (about twice the output's size in all). Estimated
/// from the segments done, so known once the first is stored; each check
/// warns once.
#[derive(Debug)]
struct Space {
    /// The job folder, on the output's drive.
    dir: PathBuf,
    /// Frames in the job.
    total: u64,
    /// Frames in the segments done.
    done_frames: u64,
    /// Bytes in the segments done.
    done_bytes: u64,
    /// Whether the render was warned about.
    warned: bool,
}

impl Space {
    fn new(dir: &Path, total: u64, segments: &[SegmentRecord]) -> Self {
        let done = segments.iter().filter(|s| s.done);
        Self {
            dir: dir.to_path_buf(),
            total,
            done_frames: done.clone().map(|s| s.frames).sum(),
            done_bytes: done.filter_map(|s| s.bytes).sum(),
            warned: false,
        }
    }

    /// A segment of `frames` frames and `bytes` bytes was stored.
    fn stored(&mut self, frames: u64, bytes: u64) {
        self.done_frames += frames;
        self.done_bytes += bytes;
    }

    /// The bytes the job's output is expected to take, from the segments
    /// done so far.
    fn expected_output(&self) -> Option<u64> {
        if self.done_frames == 0 {
            return None;
        }
        let per_frame = u128::from(self.done_bytes) / u128::from(self.done_frames);
        u64::try_from(per_frame * u128::from(self.total)).ok()
    }

    /// A warning, once, when the rest of the render and the join need more
    /// than the drive has free.
    fn check(&mut self) -> Option<Finding> {
        if self.warned {
            return None;
        }
        let output = self.expected_output()?;
        let segments = output.saturating_sub(self.done_bytes);
        let need = segments.saturating_add(output);
        let free = job::free_space(&self.dir)?;
        // A margin: the estimate comes from the first segments, and the
        // output carries the audio as well.
        if free >= need.saturating_add(need / 10) {
            return None;
        }
        self.warned = true;
        Some(Finding {
            code: "disk_space_low".into(),
            severity: Severity::Warning,
            message: format!(
                "The output's drive may run out of space: it has {} free, and this job needs about {} more: {} for the segments still to render, and {} for the finished file, which is written next to the segments before they are removed. A job stopped for lack of space resumes once there is room.",
                size_for_people(free),
                size_for_people(need),
                size_for_people(segments),
                size_for_people(output)
            ),
        })
    }

    /// Before the join: a warning when the drive cannot hold the joined
    /// output next to the segments.
    fn check_join(&mut self) -> Option<Finding> {
        let output = self.done_bytes;
        let free = job::free_space(&self.dir)?;
        if free >= output.saturating_add(output / 10) {
            return None;
        }
        Some(Finding {
            code: "disk_space_low".into(),
            severity: Severity::Warning,
            message: format!(
                "The output's drive may run out of space: joining the segments needs about {} for the finished file, and {} is free. The segments are kept if it fails, and running the job again only joins them.",
                size_for_people(output),
                size_for_people(free)
            ),
        })
    }
}

/// `bytes` for people, in gigabytes (or megabytes when small).
#[allow(clippy::cast_precision_loss, reason = "a size for people")]
pub(crate) fn size_for_people(bytes: u64) -> String {
    let gb = bytes as f64 / 1e9;
    if gb >= 1.0 {
        format!("{gb:.1} GB")
    } else {
        format!("{:.0} MB", bytes as f64 / 1e6)
    }
}

/// Refuse a source the job cannot restore faithfully, before a model is
/// loaded for it (which takes seconds to minutes): Dolby Vision without a
/// base layer that can be shown on its own, a colour matrix FFmpeg cannot
/// convert, or a picture whose pixel aspect ratio changes part-way through
/// (a broadcast switching between 4:3 and 16:9), which only a scan of the
/// keyframes finds.
fn check_source(
    tools: &FfmpegTools,
    card: &ProbeCard,
    cancel: &CancelToken,
) -> Result<(), EngineError> {
    card.check_supported()?;
    kinolift_media::decode::check_constant_aspect(tools, card, Some(cancel))?;
    Ok(())
}

/// The job's frame processor, built now if the caller left that to the
/// job, with its setup findings reported and the cancel token bound.
fn build_processor(
    processing: Processing<'_>,
    card: &ProbeCard,
    cancel: &CancelToken,
    emit: &mut dyn FnMut(Event),
) -> Result<Box<dyn FrameProcessor>, EngineError> {
    let mut processor = match processing {
        Processing::Ready(p) => p,
        Processing::Prepare(prepare) => {
            emit(Event::Stage {
                stage: Stage::Prepare,
            });
            prepare(card).map_err(EngineError::ProcessorSetup)?
        }
    };
    emit_all(emit, processor.setup_findings());
    processor.bind_cancel(cancel.clone());
    check_cancel(cancel)?;
    Ok(processor)
}

/// Start decoding the source's video for the render, from frame
/// `start_frame`, stoppable by `cancel`.
///
/// # Errors
///
/// FFmpeg cannot start.
fn spawn_decoder(
    tools: &FfmpegTools,
    card: &ProbeCard,
    timeline: &Arc<Timeline>,
    deinterlace: Option<Deinterlace>,
    start_frame: u64,
    cancel: &CancelToken,
) -> Result<Decoder, EngineError> {
    let options = decode_options(card, deinterlace, start_frame, cancel)?;
    Ok(Decoder::spawn(tools, card, Arc::clone(timeline), &options)?)
}

/// How the render decodes the source, from frame `start_frame`.
///
/// # Errors
///
/// The frame is out of range.
fn decode_options(
    card: &ProbeCard,
    deinterlace: Option<Deinterlace>,
    start_frame: u64,
    cancel: &CancelToken,
) -> Result<DecodeOptions, MediaError> {
    Ok(DecodeOptions {
        deinterlace,
        color: card.video.color,
        start_frame: usize::try_from(start_frame)
            .map_err(|_| MediaError::Unsupported(format!("frame {start_frame} is out of range")))?,
        threads: None,
        cancel: Some(cancel.clone()),
    })
}

/// The size of the frames `processor` makes of the decoder's.
///
/// # Errors
///
/// [`EngineError::InvalidJob`] when a side would be empty or longer than
/// [`MAX_SIDE`].
fn output_size(
    decoder: &Decoder,
    processor: &dyn FrameProcessor,
) -> Result<(u32, u32), EngineError> {
    let (out_w, out_h) = processor.output_size(decoder.width(), decoder.height());
    if out_w == 0 || out_h == 0 || out_w > MAX_SIDE || out_h > MAX_SIDE {
        return Err(EngineError::InvalidJob(format!(
            "{} would produce {out_w}×{out_h} frames; the limit is {MAX_SIDE} per side",
            processor.describe()
        )));
    }
    Ok((out_w, out_h))
}

/// The frame rate the output declares: the rate the video is made at, as
/// an average over pauses would announce a slower film than the frames
/// show.
fn job_rate(timeline: &Timeline, card: &ProbeCard) -> Option<Rational> {
    timeline
        .nominal_rate()
        .or_else(|| timeline.average_rate())
        .or(card.video.avg_frame_rate)
}

/// The source as the job analysed it.
#[derive(Clone, Copy)]
struct Analysed<'a> {
    /// What the probe found.
    card: &'a ProbeCard,
    /// Every frame's timestamp.
    timeline: &'a Arc<Timeline>,
    /// How it is deinterlaced.
    deinterlace: Option<Deinterlace>,
}

/// How the render ended, for the report.
struct Finished {
    /// This run's render; `None` when an earlier run rendered every
    /// segment.
    rendered: Option<Rendered>,
    /// How long the source is.
    lengths: Lengths,
    /// When the job started.
    started: Instant,
}

/// The video a job writes: its encoder, and the size of its frames.
struct OutputVideo {
    /// The encoder.
    encoder: VideoEncoder,
    /// Frame width, in pixels.
    width: u32,
    /// Frame height, in pixels.
    height: u32,
    /// The pixel aspect ratio of its frames.
    sar: Rational,
}

/// The encoder's instructions for this job, with its audio and subtitles
/// carried as `streams` plans.
fn encode_job(
    paths: &output::Paths,
    card: &ProbeCard,
    video: OutputVideo,
    timeline: &Timeline,
    streams: encode::StreamPlan,
    overwrite: bool,
) -> EncodeJob {
    let OutputVideo {
        encoder,
        width,
        height,
        sar,
    } = video;
    EncodeJob {
        output: paths.output.clone(),
        container: paths.container,
        encoder,
        // Judged by width as well as height, as players judge an untagged
        // file: a 1280×544 frame is HD.
        color: OutputColor::for_output_size(&card.video.color, width, height),
        width,
        height,
        time_base: timeline.time_base,
        frame_rate: job_rate(timeline, card),
        sar,
        streams,
        overwrite,
        hdr: card.video.hdr.clone(),
    }
}

/// Report the render plan and the streams that will not be kept.
fn announce_plan(
    card: &ProbeCard,
    job: &EncodeJob,
    timeline: &Timeline,
    decoder: &Decoder,
    processor: &dyn FrameProcessor,
    deinterlace: Option<Deinterlace>,
    emit: &mut dyn FnMut(Event),
) {
    emit(Event::Plan(render_plan(
        card,
        job,
        timeline,
        decoder,
        processor,
        deinterlace,
    )));
    for (dropped, line) in job
        .streams
        .dropped
        .iter()
        .zip(summary::dropped_lines(&job.streams))
    {
        // An empty stream loses nothing, but the output has one stream
        // fewer than the source, which people should know.
        let code = if dropped.empty {
            "empty_stream_dropped"
        } else {
            "stream_dropped"
        };
        emit(Event::Finding(Finding {
            code: code.into(),
            severity: Severity::Notice,
            message: format!("Stream {line}"),
        }));
    }
}

/// What the job is about to do, for people.
fn render_plan(
    card: &ProbeCard,
    job: &EncodeJob,
    timeline: &Timeline,
    decoder: &Decoder,
    processor: &dyn FrameProcessor,
    deinterlace: Option<Deinterlace>,
) -> RenderPlan {
    RenderPlan {
        output: job.output.clone(),
        container: job.container.muxer().to_string(),
        encoder: job.encoder.name.clone(),
        codec: codec_name(job.encoder.codec).to_string(),
        hardware_encoder: job.encoder.is_hardware(),
        bit_depth: job.encoder.bit_depth(),
        processor: processor.describe(),
        frames: timeline.len() as u64,
        frame_rate: job.frame_rate.map(Rational::as_f64),
        input_width: decoder.width(),
        input_height: decoder.height(),
        output_width: job.width,
        output_height: job.height,
        deinterlace: deinterlace.map(|d| d.filter()),
        audio: summary::audio_lines(card, &job.streams),
        subtitles: summary::subtitle_lines(card, &job.streams),
        dropped: summary::dropped_lines(&job.streams),
    }
}

fn check_cancel(cancel: &CancelToken) -> Result<(), EngineError> {
    if cancel.is_cancelled() {
        Err(EngineError::Cancelled)
    } else {
        Ok(())
    }
}

/// What the encoder says about how the output is made, for people: a
/// notice where the output loses something the source has (lossless audio
/// made lossy, the start timecode dropped), information otherwise (odd
/// sides rounded up, the timecode kept, audio converted because FFmpeg
/// cannot copy it, an old partial file replaced).
fn note_finding(note: &EncodeNote) -> Finding {
    Finding {
        code: note.code.clone(),
        severity: match note.code.as_str() {
            "audio_made_lossy" | "timecode_dropped" => Severity::Notice,
            _ => Severity::Info,
        },
        message: note.message.clone(),
    }
}

/// Emit each finding.
fn emit_all(emit: &mut dyn FnMut(Event), findings: impl IntoIterator<Item = Finding>) {
    for f in findings {
        emit(Event::Finding(f));
    }
}

/// How the render went, once the output was joined.
struct Written {
    /// Frames in the output.
    frames: u64,
    /// From the start of rendering until the encoder accepted the last
    /// frame (zero when every segment was rendered by an earlier run).
    elapsed: Duration,
    /// From the last frame until the output was joined: the last segments
    /// flushed and stored, and the join.
    flush: Duration,
    /// Frames per second from the first frame written to the last.
    steady_fps: Option<f64>,
}

/// The report of a job whose output is written in full to `output`, before
/// its check: `verify` says why there is none yet.
fn written_report(
    output: PathBuf,
    written: &Written,
    lengths: Lengths,
    job: &EncodeJob,
    verify: VerifySummary,
    started: Instant,
) -> JobReport {
    JobReport {
        size_bytes: std::fs::metadata(&output).map_or(0, |m| m.len()),
        output,
        frames: written.frames,
        elapsed_s: started.elapsed().as_secs_f64(),
        render_s: written.elapsed.as_secs_f64(),
        flush_s: written.flush.as_secs_f64(),
        steady_fps: written.steady_fps,
        source_duration_s: lengths.source_duration_s(&[]),
        output_duration_s: Some(lengths.decoded_s),
        encoder: job.encoder.name.clone(),
        verify,
    }
}

/// The verification results of a check that ran, for the report. Checks
/// that could not finish are carried as `incomplete`; they leave the output
/// good (`ok`), checked but not fully verified.
fn checked(check: verify::VerifyReport) -> VerifySummary {
    VerifySummary {
        ok: check.ok(),
        frames: check.video_packets as u64,
        expected_frames: check.expected_frames as u64,
        max_pts_error_ms: check.max_pts_error_s * 1000.0,
        tolerance_ms: check.tolerance_s * 1000.0,
        problems: check.problems,
        incomplete: check.incomplete,
        decoded_frames: check.decoded_frames,
    }
}

/// A verification that did not happen, with the reason.
fn unchecked(timeline: &Timeline, problem: String) -> VerifySummary {
    unchecked_frames(timeline.len() as u64, problem)
}

/// A verification of an output of `expected_frames` that did not happen.
fn unchecked_frames(expected_frames: u64, problem: String) -> VerifySummary {
    VerifySummary {
        ok: false,
        frames: 0,
        expected_frames,
        max_pts_error_ms: f64::NAN,
        tolerance_ms: f64::NAN,
        problems: vec![problem],
        incomplete: Vec::new(),
        decoded_frames: None,
    }
}

/// What checking the output found.
#[derive(Debug)]
struct Check {
    /// The result, for the report.
    summary: VerifySummary,
    /// Whether a stop request cut the check short.
    interrupted: bool,
    /// How long each source audio stream the output carries lasts, as the
    /// check measured it, in seconds.
    audio_s: Vec<f64>,
}

impl Check {
    /// A check that did not happen, with the reason.
    fn not_done(timeline: &Timeline, problem: String, interrupted: bool) -> Self {
        Self {
            summary: unchecked(timeline, problem),
            interrupted,
            audio_s: Vec::new(),
        }
    }

    /// Settle the result of reading back an output of `expected_frames`. A
    /// failure that a stop request causes on its way (ffprobe killed by the
    /// same stop signal) is an interrupted check, even when it comes a
    /// moment before the request does (see [`CANCEL_GRACE`]); the output
    /// stays a kept, unchecked file.
    fn settle(
        result: Result<verify::VerifyReport, MediaError>,
        expected_frames: u64,
        cancel: &CancelToken,
    ) -> Self {
        match result {
            Ok(report) => Self {
                audio_s: report.audio.iter().map(|a| a.source_s).collect(),
                summary: checked(report),
                interrupted: false,
            },
            Err(e) => {
                let e = EngineError::from(e);
                let interrupted = caused_by_cancel(&e, cancel);
                let problem = if interrupted {
                    CHECK_INTERRUPTED.to_string()
                } else {
                    format!("the output could not be read back: {e}")
                };
                Self {
                    summary: unchecked_frames(expected_frames, problem),
                    interrupted,
                    audio_s: Vec::new(),
                }
            }
        }
    }
}

/// Probe `input` as a job does: a file that is not a readable video is
/// [`EngineError::InputUnreadable`], with FFmpeg's reason condensed, and a
/// folder or an empty file is refused before FFmpeg runs.
///
/// # Errors
///
/// When the file cannot be opened, or read as a video.
pub fn probe_source(tools: &FfmpegTools, input: &Path) -> Result<ProbeCard, EngineError> {
    probe_source_with(tools, input, &ProbeOptions::default())
}

/// [`probe_source`], describing the video stream `options` names (as
/// [`JobSpec::video_stream`] does for a job) instead of the one Kinolift
/// chooses.
///
/// # Errors
///
/// As [`probe_source`], and `video_stream_not_found` when the file has no
/// video stream with that index.
pub fn probe_source_with(
    tools: &FfmpegTools,
    input: &Path,
    options: &ProbeOptions,
) -> Result<ProbeCard, EngineError> {
    output::check_input(input)?;
    kinolift_media::probe::probe_with(tools, input, options).map_err(|e| unreadable(input, e))
}

/// A probe that fails on an existing, non-empty file means the file is not
/// a readable video (incomplete, damaged, or something else entirely).
fn unreadable(input: &Path, e: MediaError) -> EngineError {
    match e {
        // Stopped, or crashed: no word on the file.
        e if e.tool_killed() => e.into(),
        MediaError::ToolFailed { ref stderr, .. } => EngineError::InputUnreadable {
            path: input.to_path_buf(),
            detail: condense_stderr(stderr, input).unwrap_or_else(|| e.to_string()),
        },
        MediaError::Parse { .. } => EngineError::InputUnreadable {
            path: input.to_path_buf(),
            detail: e.to_string(),
        },
        other => other.into(),
    }
}

/// FFmpeg's error lines without the `[mov,mp4 @ 0x7f…]` prefixes and the
/// repeated file name, at most three, joined into one line.
fn condense_stderr(stderr: &str, input: &Path) -> Option<String> {
    let shown = input.display().to_string();
    let mut lines: Vec<&str> = Vec::new();
    for line in stderr.lines() {
        let mut line = line.trim();
        if line.starts_with('[')
            && let Some(end) = line.find("] ")
            && line[..end].contains(" @ ")
        {
            line = line[end + 2..].trim();
        }
        if let Some(rest) = line.strip_prefix(shown.as_str()) {
            line = rest.trim_start_matches(':').trim();
        }
        if !line.is_empty() && !lines.contains(&line) {
            lines.push(line);
        }
    }
    let start = lines.len().saturating_sub(3);
    let text = lines[start..].join("; ");
    (!text.is_empty()).then_some(text)
}

/// What a source declares about its length.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Declared {
    /// The video's own length, in seconds: the video stream's, or the
    /// file's when nothing else in the file could make it longer.
    Video(f64),
    /// The file's length, in seconds, when audio, subtitles or other
    /// streams could make the file longer than its video (an audio track
    /// that runs on): until those are measured it says nothing certain
    /// about the video.
    File(f64),
    /// No length, or only one estimated from a bit rate (a raw stream).
    Unknown,
}

/// How long the source says it is, against what could be decoded.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Lengths {
    /// What the source declares.
    declared: Declared,
    /// From the first decodable frame to the end of the last, seconds.
    decoded_s: f64,
}

impl Lengths {
    #[allow(
        clippy::cast_precision_loss,
        reason = "timestamps in ticks stay far below 2^53 (millennia at any real time base), where f64 is exact"
    )]
    fn of(card: &ProbeCard, timeline: &Timeline) -> Self {
        let span = match (timeline.pts.first(), timeline.end_pts()) {
            (Some(&first), Some(end)) => (end - first) as f64 * timeline.time_base.as_f64(),
            _ => 0.0,
        };
        let length = |d: Option<f64>| d.filter(|d| d.is_finite() && *d > 0.0);
        let declared = match (
            length(card.video.duration_s),
            length(card.container.duration_s),
        ) {
            // A raw stream's lengths, the video's as much as the file's,
            // are ffprobe's guesses from a bit rate.
            _ if analyze::duration_is_estimated(&card.container.format) => Declared::Unknown,
            (Some(video), _) => Declared::Video(video),
            (None, Some(file)) if others_may_run_longer(card) => Declared::File(file),
            (None, Some(file)) => Declared::Video(file),
            (None, None) => Declared::Unknown,
        };
        Self {
            declared,
            decoded_s: span,
        }
    }

    /// Before the render: a warning when the video ends well before the
    /// length it declares (a damaged file, or a copy that stopped early).
    fn finding(self) -> Option<Finding> {
        let Declared::Video(declared) = self.declared else {
            return None;
        };
        truncation(declared, self.decoded_s).then(|| {
            truncated_finding(&format!(
                "only {:.1} s of the {declared:.1} s it declares can be read. It may be damaged or incomplete; the result will be {:.1} s long.",
                self.decoded_s, self.decoded_s
            ))
        })
    }

    /// After the check, when only the file declares a length: a warning
    /// when no stream reaches that length either, so the file itself ends
    /// early. `audio_s` are the measured lengths of the source's audio
    /// streams; with none measured, nothing can be told.
    fn late_finding(self, audio_s: &[f64]) -> Option<Finding> {
        let reach = self.file_cut_short(audio_s)?;
        let Declared::File(declared) = self.declared else {
            return None;
        };
        Some(truncated_finding(&format!(
            "only {reach:.1} s of the {declared:.1} s it declares can be read. It may be damaged or incomplete; the result is {:.1} s long.",
            self.decoded_s
        )))
    }

    /// When only the file declares a length and the streams measured fall
    /// short of it: the longest of them, in seconds.
    fn file_cut_short(self, audio_s: &[f64]) -> Option<f64> {
        let Declared::File(declared) = self.declared else {
            return None;
        };
        if audio_s.is_empty() {
            return None;
        }
        let reach = audio_s
            .iter()
            .copied()
            .filter(|s| s.is_finite())
            .fold(self.decoded_s, f64::max);
        truncation(declared, reach).then_some(reach)
    }

    /// The length the source declares for its video, for the report: the
    /// file's length only once the file is known to end early (`audio_s`
    /// as for [`Lengths::late_finding`]).
    fn source_duration_s(self, audio_s: &[f64]) -> Option<f64> {
        match self.declared {
            Declared::Video(d) => Some(d),
            Declared::File(d) => self.file_cut_short(audio_s).map(|_| d),
            Declared::Unknown => None,
        }
    }
}

/// Whether reading only `read_s` of a source that declares `declared_s`
/// means the source is cut short, rather than rounding at its end.
fn truncation(declared_s: f64, read_s: f64) -> bool {
    declared_s - read_s > TRUNCATION_SECONDS.max(declared_s * TRUNCATION_SHARE)
}

/// The warning for a source that ends early; `detail` says by how much.
fn truncated_finding(detail: &str) -> Finding {
    Finding {
        code: "source_truncated".into(),
        severity: Severity::Warning,
        message: format!("The source ends early: {detail}"),
    }
}

/// Whether streams other than the video could make the file longer than
/// its video: audio, subtitles, another video or a data stream (fonts and
/// cover art have no length).
fn others_may_run_longer(card: &ProbeCard) -> bool {
    !card.audio.is_empty()
        || !card.subtitles.is_empty()
        || card
            .others
            .iter()
            .any(|o| o.kind != "attachment" && !o.attached_pic)
}

/// Frames expected from the container's numbers, for progress before the
/// timeline exists.
fn estimated_frames(card: &ProbeCard) -> Option<u64> {
    let v = &card.video;
    if let Some(n) = v.frames_hint.filter(|&n| n > 0) {
        return Some(n);
    }
    let duration = v.duration_s.or(card.container.duration_s)?;
    let rate = v.avg_frame_rate.or(v.frame_rate)?.as_f64();
    let frames = (duration * rate).round();
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "finite and positive (checked on the same line), so the cast only drops the fraction"
    )]
    (frames.is_finite() && frames > 0.0).then_some(frames as u64)
}

/// The pixel aspect ratio of the frames `processor` makes, `to` large, of
/// frames `from` large with pixels of `source_sar`: the processor's own when
/// it planned one (a valid ratio), else what keeps the picture's display
/// shape. A job and a preview both take it from here.
fn output_sar(
    processor: &dyn FrameProcessor,
    source_sar: Rational,
    from: (u32, u32),
    to: (u32, u32),
) -> Rational {
    match processor.output_sar() {
        Some((num, den)) if num > 0 && den > 0 => {
            let g = gcd(i128::from(num), i128::from(den)).max(1);
            let reduce = |v: u32| i64::try_from(i128::from(v) / g).unwrap_or(1);
            Rational::new(reduce(num), reduce(den))
        }
        _ => scaled_sar(source_sar, from, to),
    }
}

/// The pixel aspect ratio after resizing `from` to `to`, keeping the
/// picture's display shape.
fn scaled_sar(sar: Rational, from: (u32, u32), to: (u32, u32)) -> Rational {
    if from == to {
        return sar;
    }
    let num = i128::from(sar.num) * i128::from(from.0) * i128::from(to.1);
    let den = i128::from(sar.den) * i128::from(from.1) * i128::from(to.0);
    let g = gcd(num.abs(), den.abs()).max(1);
    match (i64::try_from(num / g), i64::try_from(den / g)) {
        (Ok(n), Ok(d)) if n > 0 && d > 0 => Rational::new(n, d),
        _ => sar,
    }
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn codec_name(c: Codec) -> &'static str {
    match c {
        Codec::Hevc => "hevc",
        Codec::H264 => "h264",
        Codec::Av1 => "av1",
        Codec::ProRes => "prores",
        Codec::Ffv1 => "ffv1",
    }
}

/// `frames` frames of a source as many frames at `ratio` times its rate
/// (the deinterlacer's output rate for a rate of 1), rounded down.
fn scale_frames(frames: u64, ratio: Rational) -> u64 {
    if ratio.num <= 0 || ratio.den <= 0 {
        return frames;
    }
    let scaled = i128::from(frames) * i128::from(ratio.num) / i128::from(ratio.den);
    u64::try_from(scaled).unwrap_or(frames)
}

/// A frame rate as people write it: `29.97`, `23.976`, `25`.
fn rate_text(rate: Rational) -> String {
    let text = format!("{:.3}", rate.as_f64());
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// What the scan found and what is done about it; `rate` is the source's
/// frame rate, when known.
fn scan_finding(scan: ScanType, flagged: bool, rate: Option<Rational>) -> Option<Finding> {
    let (code, severity, message) = match scan {
        ScanType::Progressive if flagged => (
            "interlace_flag_ignored",
            Severity::Info,
            "The source is flagged as interlaced, but the picture is progressive; it is left as is."
                .to_string(),
        ),
        ScanType::Progressive => return None,
        ScanType::Interlaced { .. } => (
            "deinterlaced",
            Severity::Notice,
            "The video is interlaced; each field becomes a full frame, doubling the frame rate and keeping all motion."
                .to_string(),
        ),
        ScanType::Telecined { .. } => {
            let rates = match (rate, scan.deinterlace()) {
                (Some(r), Some(d)) if r.num > 0 && r.den > 0 => format!(
                    "{} to {} fps",
                    rate_text(r),
                    rate_text(d.output_rate(r))
                ),
                _ => "four frames for every five".to_string(),
            };
            (
                "inverse_telecine",
                Severity::Notice,
                format!(
                    "The video is film converted to video with 3:2 pulldown; the original film frames are restored ({rates})."
                ),
            )
        }
        ScanType::Mixed {
            flags_reliable: true,
            ..
        } => (
            "mixed_scan",
            Severity::Notice,
            "Parts of the video are interlaced; those frames are deinterlaced and the rest left alone."
                .to_string(),
        ),
        ScanType::Mixed {
            flags_reliable: false,
            ..
        } => (
            "mixed_scan",
            Severity::Notice,
            "Parts of the video are interlaced and the file does not mark which; every frame is deinterlaced, which slightly softens the progressive parts."
                .to_string(),
        ),
    };
    Some(Finding {
        code: code.into(),
        severity,
        message,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A job written before it could name a video stream still reads, as
    /// the stream Kinolift chooses.
    #[test]
    fn a_job_without_a_video_stream_lets_kinolift_choose() {
        let mut value = serde_json::to_value(JobSpec::new("in.mkv", "out.mkv")).unwrap();
        assert_eq!(value["video_stream"], serde_json::Value::Null);
        value.as_object_mut().unwrap().remove("video_stream");
        let spec: JobSpec = serde_json::from_value(value).unwrap();
        assert_eq!(spec.video_stream, None);
        assert_eq!(spec, JobSpec::new("in.mkv", "out.mkv"));
    }

    fn lost_gpu() -> Result<JobReport, EngineError> {
        Err(EngineError::Processor(ProcessorError::new(
            "gpu_lost",
            "the GPU stopped answering",
        )))
    }

    /// FFmpeg, stopped by the same stop signal, can fail the job a moment
    /// before the signal thread cancels it.
    #[test]
    fn a_failure_just_before_the_stop_request_is_a_cancellation() {
        let cancel = CancelToken::default();
        let signal_thread = cancel.clone();
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            signal_thread.cancel();
        });
        let mut last = None;
        let result = conclude(Ok(lost_gpu()), None, &cancel, &mut |e| last = Some(e));
        stopper.join().unwrap();
        assert!(matches!(result, Err(EngineError::Cancelled)), "{result:?}");
        assert!(matches!(last, Some(Event::Failed(info)) if info.code == "cancelled"));
    }

    /// ffprobe killed by a signal, as a service manager's stop kills it.
    fn killed_ffprobe() -> MediaError {
        MediaError::ToolFailed {
            tool: "ffprobe".into(),
            status: "killed by a signal".into(),
            stderr: String::new(),
        }
    }

    /// The same race during the check: the output is complete, so the job
    /// keeps it, unchecked, rather than calling it a failed verification.
    #[test]
    fn a_check_killed_just_before_the_stop_request_is_interrupted() {
        let cancel = CancelToken::default();
        let signal_thread = cancel.clone();
        let stopper = std::thread::spawn(move || {
            std::thread::sleep(CANCEL_GRACE * 2);
            signal_thread.cancel();
        });
        let check = Check::settle(Err(killed_ffprobe()), 100, &cancel);
        stopper.join().unwrap();
        assert!(check.interrupted, "{check:?}");
        assert!(!check.summary.ok);
        assert_eq!(check.summary.problems, [CHECK_INTERRUPTED]);
        assert_eq!(check.summary.expected_frames, 100);
        let cancelled = Check::settle(Err(MediaError::Cancelled), 100, &cancel);
        assert!(cancelled.interrupted);
    }

    #[test]
    fn a_check_that_fails_by_itself_is_a_failed_check() {
        let cancel = CancelToken::default();
        let started = Instant::now();
        let check = Check::settle(Err(killed_ffprobe()), 100, &cancel);
        assert!(started.elapsed() >= KILLED_GRACE, "it waited for a stop");
        assert!(!check.interrupted);
        assert!(
            check.summary.problems[0].starts_with("the output could not be read back"),
            "{check:?}"
        );
        let unreadable = MediaError::Parse {
            tool: "ffprobe",
            detail: "garbage".into(),
        };
        let parse = Check::settle(Err(unreadable), 100, &cancel);
        assert!(!parse.interrupted);
    }

    #[test]
    fn a_failure_with_no_stop_request_stays_a_failure() {
        let cancel = CancelToken::default();
        let mut last = None;
        let result = conclude(Ok(lost_gpu()), None, &cancel, &mut |e| last = Some(e));
        assert!(
            matches!(result, Err(EngineError::Processor(_))),
            "{result:?}"
        );
        assert!(matches!(last, Some(Event::Failed(info)) if info.code == "gpu_lost"));
        // Failures a stop request cannot cause do not wait for one.
        let started = Instant::now();
        let refused = Err(EngineError::OutputExists(PathBuf::from("out.mkv")));
        assert!(conclude(Ok(refused), None, &cancel, &mut |_| {}).is_err());
        assert!(started.elapsed() < CANCEL_GRACE);
    }

    /// A job that kept work says so before it fails, and its advice ends
    /// with how to resume; a run refused as another job does neither.
    #[test]
    fn a_stopped_job_says_how_to_resume() {
        let cancel = CancelToken::default();
        let kept = Resumable {
            dir: PathBuf::from("/videos/.out.mkv.kinolift"),
            done_segments: 3,
            segments: 6,
            done_frames: 750,
            frames: 1500,
            bytes: 412_000_000,
            damaged: None,
        };
        let mut events = Vec::new();
        let result = conclude(
            Ok(Err(EngineError::Cancelled)),
            Some(kept.clone()),
            &cancel,
            &mut |e| events.push(e),
        );
        assert!(matches!(result, Err(EngineError::Cancelled)));
        let [Event::Finding(f), Event::Failed(info)] = events.as_slice() else {
            panic!("{events:?}");
        };
        assert_eq!(f.code, "resumable");
        assert!(
            f.message.contains("3 of 6 segments (750 of 1500 frames)"),
            "{}",
            f.message
        );
        assert!(
            f.message.contains(".out.mkv.kinolift (412 MB)"),
            "{}",
            f.message
        );
        assert!(f.message.contains("To discard it"), "{}", f.message);
        assert_eq!(
            info.hint.as_deref(),
            Some("Run the same job again to resume (3 of 6 segments done).")
        );
        assert!(
            info.hint
                .as_deref()
                .is_some_and(|h| h.starts_with(RESUME_ADVICE))
        );
        // Advice of its own comes first.
        let mut events = Vec::new();
        let memory = Err(EngineError::Processor(ProcessorError::new(
            "out_of_memory",
            "the GPU ran out of memory",
        )));
        let _ = conclude(Ok(memory), Some(kept.clone()), &cancel, &mut |e| {
            events.push(e);
        });
        let Some(Event::Failed(info)) = events.last() else {
            panic!("{events:?}");
        };
        let hint = info.hint.as_deref().unwrap_or_default();
        assert!(
            hint.ends_with("Run the same job again to resume (3 of 6 segments done)."),
            "{hint}"
        );
        assert!(
            hint.starts_with(processor_advice("out_of_memory").unwrap_or("?")),
            "{hint}"
        );
        // Every segment done: only the join is left.
        let all = Resumable {
            done_segments: 6,
            done_frames: 1500,
            ..kept.clone()
        };
        assert!(all.hint().contains("join"), "{}", all.hint());
    }

    /// The advice ends with running the job again only when that gets past
    /// where it stopped; a run refused as another job gets none.
    #[test]
    fn a_stopped_job_is_advised_to_run_again_only_when_that_helps() {
        let cancel = CancelToken::default();
        let kept = Resumable {
            dir: PathBuf::from("/videos/.out.mkv.kinolift"),
            done_segments: 3,
            segments: 6,
            done_frames: 750,
            frames: 1500,
            bytes: 412_000_000,
            damaged: None,
        };
        // Only the analysis: running the job again does not get past a
        // failure, so the hint is a note, not advice to run it again.
        let analysis = Resumable {
            done_segments: 0,
            segments: 0,
            done_frames: 0,
            frames: 0,
            ..kept.clone()
        };
        assert!(
            !analysis.hint().contains(RESUME_ADVICE),
            "{}",
            analysis.hint()
        );
        assert!(analysis.hint().contains("analysis"), "{}", analysis.hint());
        let no_encoder = Err(EngineError::InvalidRequest {
            code: "no_encoder",
            message: "nothing encodes this".into(),
            hint: "Name another encoder.".into(),
        });
        let mut events = Vec::new();
        let _ = conclude(Ok(no_encoder), Some(analysis), &cancel, &mut |e| {
            events.push(e);
        });
        let Some(Event::Failed(info)) = events.last() else {
            panic!("{events:?}");
        };
        let hint = info.hint.as_deref().unwrap_or_default();
        assert!(!hint.contains(RESUME_ADVICE), "{hint}");
        // After a failed check: the damaged segments are rendered again, or
        // none was damaged and running again only joins them again.
        let damaged = Resumable {
            damaged: Some(2),
            ..kept.clone()
        };
        assert!(
            damaged.hint().starts_with(RESUME_ADVICE),
            "{}",
            damaged.hint()
        );
        assert!(damaged.finding().message.contains("2 of the 5 segments"));
        let sound = Resumable {
            damaged: Some(0),
            ..kept.clone()
        };
        assert!(!sound.hint().contains(RESUME_ADVICE), "{}", sound.hint());
        // A run that is not the job resumes nothing.
        for code in [
            "job_mismatch",
            "job_newer",
            "job_version_changed",
            "job_encoder_gone",
            "job_folder_unsafe",
        ] {
            let refused = EngineError::InvalidRequest {
                code,
                message: "not this job".into(),
                hint: "restart".into(),
            };
            let mut events = Vec::new();
            let _ = conclude(Ok(Err(refused)), Some(kept.clone()), &cancel, &mut |e| {
                events.push(e);
            });
            let [Event::Failed(info)] = events.as_slice() else {
                panic!("{code}: {events:?}");
            };
            assert_eq!(info.hint.as_deref(), Some("restart"), "{code}");
        }
    }

    #[test]
    fn resizing_keeps_the_display_shape() {
        let sar = Rational::new(8, 9);
        assert_eq!(scaled_sar(sar, (720, 480), (2880, 1920)), sar);
        assert_eq!(scaled_sar(sar, (720, 480), (720, 480)), sar);
        // Squeezing to square pixels: 720×480 at 8:9 shows as 640×480.
        assert_eq!(scaled_sar(sar, (720, 480), (640, 480)), Rational::new(1, 1));
    }

    #[test]
    fn ffmpeg_noise_is_condensed() {
        let input = Path::new("/videos/cut.mp4");
        let stderr = "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x7f8b1c004a00] moov atom not found\n/videos/cut.mp4: Invalid data found when processing input\n";
        assert_eq!(
            condense_stderr(stderr, input).unwrap(),
            "moov atom not found; Invalid data found when processing input"
        );
        assert_eq!(condense_stderr("\n  \n", input), None);
    }

    /// What the scan reports matches what the deinterlacer does with it.
    #[test]
    fn scan_findings_say_what_is_done() {
        let ntsc = Some(Rational::new(30_000, 1001));
        let film = scan_finding(
            ScanType::Telecined {
                top_field_first: true,
            },
            true,
            ntsc,
        )
        .unwrap();
        assert_eq!(film.code, "inverse_telecine");
        assert_eq!(film.severity, Severity::Notice);
        assert_eq!(
            film.message,
            "The video is film converted to video with 3:2 pulldown; the original film frames are restored (29.97 to 23.976 fps)."
        );
        let thirty = scan_finding(
            ScanType::Telecined {
                top_field_first: false,
            },
            false,
            Some(Rational::new(30, 1)),
        )
        .unwrap();
        assert!(
            thirty.message.ends_with("(30 to 24 fps)."),
            "{}",
            thirty.message
        );
        let unknown = scan_finding(
            ScanType::Telecined {
                top_field_first: true,
            },
            true,
            None,
        )
        .unwrap();
        assert!(
            unknown.message.ends_with("(four frames for every five)."),
            "{}",
            unknown.message
        );

        let mixed = |flags_reliable| {
            scan_finding(
                ScanType::Mixed {
                    top_field_first: true,
                    flags_reliable,
                },
                true,
                ntsc,
            )
            .unwrap()
        };
        let (marked, unmarked) = (mixed(true), mixed(false));
        assert_eq!(
            (marked.code.as_str(), unmarked.code.as_str()),
            ("mixed_scan", "mixed_scan")
        );
        assert!(
            marked.message.contains("the rest left alone"),
            "{}",
            marked.message
        );
        assert!(
            unmarked.message.contains("every frame is deinterlaced"),
            "{}",
            unmarked.message
        );
        // Each says what the deinterlacer is set to do.
        let only_flagged = |flags_reliable| {
            ScanType::Mixed {
                top_field_first: true,
                flags_reliable,
            }
            .deinterlace()
            .unwrap()
            .only_flagged
        };
        assert!(only_flagged(true) && !only_flagged(false));
    }

    #[test]
    fn the_analysis_estimate_follows_the_deinterlacer() {
        let d = |scan: ScanType| scan.deinterlace().unwrap().output_rate(Rational::new(1, 1));
        let tff = true;
        let telecined = d(ScanType::Telecined {
            top_field_first: tff,
        });
        let interlaced = d(ScanType::Interlaced {
            top_field_first: tff,
        });
        assert_eq!(scale_frames(300, telecined), 240);
        assert_eq!(scale_frames(301, telecined), 240, "rounded down");
        assert_eq!(scale_frames(250, interlaced), 500);
        assert_eq!(scale_frames(u64::MAX, interlaced), u64::MAX, "no overflow");
        assert_eq!(scale_frames(7, Rational::new(1, 0)), 7);
    }

    #[test]
    fn a_short_source_is_noticed() {
        let lengths = |declared, decoded_s| Lengths {
            declared,
            decoded_s,
        };
        let cut = lengths(Declared::Video(20.0), 11.8);
        let f = cut.finding().unwrap();
        assert_eq!(f.code, "source_truncated");
        assert_eq!(f.severity, Severity::Warning);
        assert!(f.message.contains("11.8 s of the 20.0 s"), "{}", f.message);
        assert!(cut.late_finding(&[11.8]).is_none(), "said once, before");
        assert_eq!(cut.source_duration_s(&[]), Some(20.0));
        // Rounding at the end, a missing last GOP: not worth a warning.
        assert!(lengths(Declared::Video(20.0), 19.5).finding().is_none());
        let long = lengths(Declared::Video(7200.0), 7140.0);
        assert!(long.finding().is_none(), "within 2 % of a long film");
        let unknown = lengths(Declared::Unknown, 3.0);
        assert!(unknown.finding().is_none());
        assert!(unknown.late_finding(&[9.0]).is_none());
        assert_eq!(unknown.source_duration_s(&[]), None);
    }

    /// A check that could not finish leaves a good output good, and the
    /// report says what did not run.
    #[test]
    fn an_incomplete_check_is_carried_and_passes() {
        let report = verify::VerifyReport {
            video_packets: 48,
            expected_frames: 48,
            max_pts_error_s: 0.0,
            tolerance_s: 0.02,
            audio: Vec::new(),
            problems: Vec::new(),
            duration_error_s: 0.0,
            decoded_frames: None,
            incomplete: vec!["this FFmpeg cannot decode the output's truehd audio".into()],
        };
        let summary = checked(report);
        assert!(summary.ok);
        assert_eq!(
            summary.incomplete,
            ["this FFmpeg cannot decode the output's truehd audio"]
        );
        assert_eq!((summary.frames, summary.decoded_frames), (48, None));
    }

    /// A raw elementary stream's lengths are ffprobe's guesses from a bit
    /// rate, the video stream's included: two joined MPEG-2 streams of 2
    /// and 12 Mbit/s, 4 s in all, declare 13.4 s. They say nothing about
    /// truncation; a real container's do.
    #[test]
    fn an_estimated_length_is_no_length() {
        let card = |format: &str| {
            let json = format!(
                r#"{{"streams":[{{"index":0,"codec_name":"mpeg2video","codec_type":"video","width":320,"height":240,
                  "pix_fmt":"yuv420p","r_frame_rate":"25/1","avg_frame_rate":"25/1","time_base":"1/1200000",
                  "duration":"13.400992"}}],"format":{{"format_name":"{format}","duration":"13.400992"}}}}"#
            );
            kinolift_media::probe::card_from_json(Path::new("joined.m2v"), 3_350_248, &json, None)
                .unwrap()
        };
        let timeline = Timeline {
            time_base: Rational::new(1, 25),
            pts: (0..100).collect(),
            origin: kinolift_media::timeline::Origin::Decoded,
            repaired: 0,
        };
        let raw = Lengths::of(&card("mpegvideo"), &timeline);
        assert_eq!(raw.declared, Declared::Unknown);
        assert!(raw.finding().is_none());
        assert_eq!(raw.source_duration_s(&[]), None);
        let muxed = Lengths::of(&card("mpeg"), &timeline);
        assert_eq!(muxed.declared, Declared::Video(13.400_992));
        assert!(muxed.finding().is_some());
    }

    /// A Matroska file declares only its own length, which is its longest
    /// stream's: audio that runs on past the video is no damage.
    #[test]
    fn audio_that_runs_on_is_not_a_cut_file() {
        let runs_on = Lengths {
            declared: Declared::File(12.0),
            decoded_s: 10.0,
        };
        assert!(runs_on.finding().is_none(), "nothing is certain yet");
        assert!(runs_on.late_finding(&[12.0]).is_none());
        assert_eq!(runs_on.source_duration_s(&[12.0]), None);
        assert!(runs_on.late_finding(&[]).is_none(), "nothing measured");
        assert_eq!(runs_on.source_duration_s(&[]), None);

        // Cut in half, audio and all.
        let cut = Lengths {
            declared: Declared::File(6.0),
            decoded_s: 3.0,
        };
        let f = cut.late_finding(&[3.1, f64::NAN]).unwrap();
        assert_eq!(f.code, "source_truncated");
        assert!(
            f.message.contains("only 3.1 s of the 6.0 s") && f.message.contains("is 3.0 s long"),
            "{}",
            f.message
        );
        assert_eq!(cut.source_duration_s(&[3.1]), Some(6.0));
    }

    /// Without a lock, a partial file next to the output may be another
    /// running job's: the job neither removes it now nor registers it for
    /// an emergency exit, and warns.
    #[test]
    fn an_unlocked_output_leaves_other_jobs_files_alone() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.mkv");
        std::fs::write(&input, b"x").unwrap();
        let paths = output::check_paths(&input, &dir.path().join("out.mkv"), false).unwrap();
        let partial = output::partial_path(&paths.output);
        std::fs::write(&partial, b"frames of a job that is running").unwrap();

        let registration = Registration::new();
        let lock = OutputLock::unlocked_for_test(&paths.output);
        let warning = Finding {
            code: "output_unlocked".into(),
            severity: Severity::Warning,
            message: "cannot lock".into(),
        };
        let mut events = Vec::new();
        let claimed = claim(
            &paths,
            &registration,
            lock,
            Some(warning),
            false,
            &mut |e| events.push(e),
        )
        .unwrap();
        assert!(partial.exists(), "not swept");
        assert!(registration.files().is_empty(), "not registered");
        assert!(
            matches!(&events[..], [Event::Finding(f)] if f.code == "output_unlocked"),
            "{events:?}"
        );
        drop(claimed);
        assert!(partial.exists());
    }

    #[test]
    fn only_the_fast_tier_is_implemented() {
        assert!(Tier::Fast.is_implemented());
        assert!(!Tier::Quality.is_implemented());
    }
}
