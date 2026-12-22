//! The MCP server's jobs: a queue, one worker, and what each job reported.
//!
//! One job renders at a time, on a thread of its own: two jobs on one GPU
//! would each run at half speed and need twice the memory. Jobs started
//! meanwhile wait in order. Every event a job emits updates its entry, so
//! that `get_job` and `wait_job` answer at once, and wakes whoever waits.

use crate::mcp::paths::same_file;
use crate::run_cmd::{self, Frames};
use kinolift_engine::{Engine, EngineError, JobSpec};
use kinolift_media::CancelToken;
use kinolift_proto::{
    ErrorInfo, Event, Finding, JobReport, ProgressInfo, RenderPlan, SourceSummary, Stage,
};
use rmcp::schemars::{self, JsonSchema};
use serde::Serialize;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio::sync::watch;

/// Where a job is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum JobState {
    /// Waiting for the job before it to finish.
    Queued,
    /// Running.
    Running,
    /// Finished; the output passed verification.
    Done,
    /// Stopped with an error; `error` says why.
    Failed,
    /// Stopped by `cancel_job` or by the server shutting down.
    Cancelled,
}

impl JobState {
    /// Whether the job has ended.
    pub fn is_final(self) -> bool {
        matches!(
            self,
            JobState::Done | JobState::Failed | JobState::Cancelled
        )
    }
}

/// Progress through the job's current stage.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct StageProgress {
    /// The stage: probe, prepare, scan, analyze, encoder, render, verify.
    pub stage: String,
    /// Frames done in this stage.
    pub done: u64,
    /// Frames in this stage, when known.
    pub total: Option<u64>,
    /// Recent speed, frames per second.
    pub fps: Option<f64>,
    /// Estimated seconds left in this stage.
    pub eta_s: Option<f64>,
}

/// A job as `get_job`, `wait_job`, `cancel_job` and `list_jobs` report it.
#[derive(Debug, Clone, Serialize, JsonSchema)]
pub struct JobSnapshot {
    /// The job's id.
    pub job_id: String,
    /// Where the job is.
    pub state: JobState,
    /// The source video.
    pub input: PathBuf,
    /// The output file.
    pub output: PathBuf,
    /// Jobs before this one in the queue (0: next), while queued.
    pub queue_position: Option<usize>,
    /// The stage running now (or last).
    pub stage: Option<String>,
    /// Progress through the stage.
    pub progress: Option<StageProgress>,
    /// The whole job's progress, 0 to 100: a rough share of the work by
    /// stage, which only ever grows.
    pub percent: f64,
    /// Seconds since the job started running.
    pub elapsed_s: Option<f64>,
    /// The source, once read.
    #[schemars(with = "Option<serde_json::Value>")]
    pub source: Option<SourceSummary>,
    /// The render plan, once fixed.
    #[schemars(with = "Option<serde_json::Value>")]
    pub plan: Option<RenderPlan>,
    /// What the user should know, as the job found it.
    #[schemars(with = "Vec<serde_json::Value>")]
    pub findings: Vec<Finding>,
    /// The output's report, when done.
    #[schemars(with = "Option<serde_json::Value>")]
    pub report: Option<JobReport>,
    /// Why the job stopped, when it failed or was cancelled: a stable
    /// `code`, a `message` and a `hint` saying what to do.
    #[schemars(with = "Option<serde_json::Value>")]
    pub error: Option<ErrorInfo>,
}

/// The share of the whole job each stage stands for, as the start and end
/// of its span in percent. Rough on purpose: the render dominates any job
/// with a model, the analysis one without. A stage this version does not
/// know moves nothing.
fn span(stage: Stage) -> (f64, f64) {
    match stage {
        Stage::Probe => (0.0, 1.0),
        Stage::Prepare => (1.0, 3.0),
        Stage::Scan => (3.0, 5.0),
        Stage::Analyze => (5.0, 20.0),
        Stage::Encoder => (20.0, 22.0),
        Stage::Render => (22.0, 93.0),
        Stage::Mux => (93.0, 96.0),
        Stage::Verify => (96.0, 100.0),
        Stage::Unknown => (0.0, 0.0),
    }
}

/// A stage's name as the protocol writes it.
pub fn stage_name(stage: Stage) -> String {
    serde_json::to_value(stage)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| format!("{stage:?}").to_lowercase())
}

struct Job {
    id: u64,
    input: PathBuf,
    output: PathBuf,
    state: JobState,
    stage: Option<Stage>,
    progress: Option<ProgressInfo>,
    percent: f64,
    source: Option<SourceSummary>,
    plan: Option<RenderPlan>,
    findings: Vec<Finding>,
    report: Option<JobReport>,
    error: Option<ErrorInfo>,
    cancel: CancelToken,
    /// What the worker runs; taken when it starts.
    work: Option<(JobSpec, Frames)>,
    started: Option<Instant>,
    finished: Option<Instant>,
}

impl Job {
    fn apply(&mut self, event: Event) {
        match event {
            Event::Stage { stage } => {
                self.stage = Some(stage);
                self.progress = None;
                self.percent = self.percent.max(span(stage).0);
            }
            Event::Progress(p) => {
                let (start, end) = span(p.stage);
                if let Some(total) = p.total.filter(|t| *t > 0) {
                    #[allow(clippy::cast_precision_loss, reason = "a share of frames")]
                    let share = (p.done as f64 / total as f64).clamp(0.0, 1.0);
                    self.percent = self.percent.max(start + (end - start) * share);
                }
                self.stage = Some(p.stage);
                self.progress = Some(p);
            }
            Event::Source(s) => self.source = Some(s),
            Event::Finding(mut f) => {
                f.message = super::for_the_server(&f.message);
                self.findings.push(f);
            }
            Event::Plan(p) => self.plan = Some(p),
            Event::Done(report) => {
                self.report = Some(report);
                self.percent = 100.0;
                self.finish(JobState::Done);
            }
            Event::Failed(info) => {
                let state = if info.code == "cancelled" {
                    JobState::Cancelled
                } else {
                    JobState::Failed
                };
                self.error = Some(info);
                self.finish(state);
            }
            _ => {}
        }
    }

    fn finish(&mut self, state: JobState) {
        if !self.state.is_final() {
            self.state = state;
            self.finished = Some(Instant::now());
        }
    }

    fn snapshot(&self, queue: &VecDeque<u64>) -> JobSnapshot {
        JobSnapshot {
            job_id: job_name(self.id),
            state: self.state,
            input: self.input.clone(),
            output: self.output.clone(),
            queue_position: queue.iter().position(|id| *id == self.id),
            stage: self.stage.map(stage_name),
            progress: self.progress.as_ref().map(|p| StageProgress {
                stage: stage_name(p.stage),
                done: p.done,
                total: p.total,
                fps: p.rate,
                eta_s: p.eta_s,
            }),
            percent: (self.percent * 10.0).round() / 10.0,
            elapsed_s: self.started.map(|s| {
                self.finished
                    .unwrap_or_else(Instant::now)
                    .duration_since(s)
                    .as_secs_f64()
            }),
            source: self.source.clone(),
            plan: self.plan.clone(),
            findings: self.findings.clone(),
            report: self.report.clone(),
            error: self.error.clone().map(super::with_hint),
        }
    }

    fn active(&self) -> bool {
        !self.state.is_final()
    }
}

/// `job-N`.
fn job_name(id: u64) -> String {
    format!("job-{id}")
}

#[derive(Default)]
struct Registry {
    next: u64,
    jobs: Vec<Job>,
    queue: VecDeque<u64>,
    closed: bool,
}

impl Registry {
    fn find(&mut self, name: &str) -> Option<&mut Job> {
        let id: u64 = name.strip_prefix("job-")?.parse().ok()?;
        self.jobs.iter_mut().find(|j| j.id == id)
    }
}

/// What runs a job: [`run_cmd::execute`] on the server's engine (tests
/// put their own in).
pub type Runner = dyn Fn(&JobSpec, Frames, &CancelToken, &mut dyn FnMut(Event)) -> Result<JobReport, EngineError>
    + Send
    + Sync;

/// Every job of this server.
pub struct Jobs {
    registry: Mutex<Registry>,
    /// Wakes the worker.
    work: Condvar,
    /// Counts changes, for whoever waits on a job.
    changed: watch::Sender<u64>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

fn unknown_job(name: &str) -> EngineError {
    EngineError::InvalidRequest {
        code: "unknown_job",
        message: format!("there is no job {name:?}"),
        hint: "list_jobs shows this server's jobs; jobs do not outlive the server.".into(),
    }
}

fn in_use(code: &'static str, message: String) -> EngineError {
    EngineError::InvalidRequest {
        code,
        message,
        hint: "Wait for that job to finish, cancel it, or choose another output.".into(),
    }
}

impl Jobs {
    /// The registry, with a worker that runs queued jobs on `engine`.
    pub fn start(engine: Arc<Engine>) -> Arc<Self> {
        Self::with_runner(Box::new(move |spec, frames, cancel, emit| {
            run_cmd::execute(&engine, spec, frames, cancel, emit)
        }))
    }

    /// The registry, with a worker that runs queued jobs with `runner`,
    /// one at a time.
    pub fn with_runner(runner: Box<Runner>) -> Arc<Self> {
        let jobs = Arc::new(Self {
            registry: Mutex::new(Registry {
                next: 1,
                ..Registry::default()
            }),
            work: Condvar::new(),
            changed: watch::Sender::new(0),
            worker: Mutex::new(None),
        });
        let worker = {
            let jobs = Arc::clone(&jobs);
            std::thread::Builder::new()
                .name("kinolift-mcp-jobs".into())
                .spawn(move || jobs.work(runner.as_ref()))
        };
        match worker {
            Ok(handle) => *lock(&jobs.worker) = Some(handle),
            Err(e) => {
                tracing::error!("cannot start the job worker: {e}");
                lock(&jobs.registry).closed = true;
            }
        }
        jobs
    }

    fn registry(&self) -> MutexGuard<'_, Registry> {
        lock(&self.registry)
    }

    fn bump(&self) {
        self.changed.send_modify(|n| *n = n.wrapping_add(1));
    }

    /// Wait for changes to any job.
    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.changed.subscribe()
    }

    /// Queue `spec`, its frames processed as `frames` says; returns its
    /// snapshot.
    ///
    /// # Errors
    ///
    /// `output_in_use` when another job that has not ended writes or reads
    /// the same file; `input_in_use` when the input is another such job's
    /// output; `server_stopping` when the server is shutting down.
    pub fn enqueue(&self, spec: JobSpec, frames: Frames) -> Result<JobSnapshot, EngineError> {
        let mut registry = self.registry();
        if registry.closed {
            return Err(EngineError::InvalidRequest {
                code: "server_stopping",
                message: "the server is shutting down and takes no more jobs".into(),
                hint: "Start the job again once the server has restarted.".into(),
            });
        }
        for job in registry.jobs.iter().filter(|j| j.active()) {
            let name = job_name(job.id);
            if same_file(&spec.output, &job.output) {
                return Err(in_use(
                    "output_in_use",
                    format!("{name} writes {} already", job.output.display()),
                ));
            }
            if same_file(&spec.output, &job.input) {
                return Err(in_use(
                    "output_in_use",
                    format!("{} is the input of {name}", job.input.display()),
                ));
            }
            if same_file(&spec.input, &job.output) {
                return Err(in_use(
                    "input_in_use",
                    format!("{} is being written by {name}", job.output.display()),
                ));
            }
        }
        let id = registry.next;
        registry.next += 1;
        registry.jobs.push(Job {
            id,
            input: spec.input.clone(),
            output: spec.output.clone(),
            state: JobState::Queued,
            stage: None,
            progress: None,
            percent: 0.0,
            source: None,
            plan: None,
            findings: Vec::new(),
            report: None,
            error: None,
            cancel: CancelToken::new(),
            work: Some((spec, frames)),
            started: None,
            finished: None,
        });
        registry.queue.push_back(id);
        let snapshot = registry
            .jobs
            .last()
            .map(|j| j.snapshot(&registry.queue))
            .ok_or_else(|| EngineError::Internal("a job vanished from the queue".into()))?;
        drop(registry);
        self.work.notify_all();
        self.bump();
        Ok(snapshot)
    }

    /// The job named `name`.
    ///
    /// # Errors
    ///
    /// `unknown_job`.
    pub fn get(&self, name: &str) -> Result<JobSnapshot, EngineError> {
        let mut registry = self.registry();
        let queue = registry.queue.clone();
        registry
            .find(name)
            .map(|j| j.snapshot(&queue))
            .ok_or_else(|| unknown_job(name))
    }

    /// Every job, oldest first.
    pub fn list(&self) -> Vec<JobSnapshot> {
        let registry = self.registry();
        registry
            .jobs
            .iter()
            .map(|j| j.snapshot(&registry.queue))
            .collect()
    }

    /// Whether a job is running now.
    pub fn busy(&self) -> bool {
        self.registry()
            .jobs
            .iter()
            .any(|j| j.state == JobState::Running)
    }

    /// Ask job `name` to stop: a queued job leaves the queue at once; a
    /// running one is cancelled and stops within moments (its FFmpeg
    /// processes are killed and the processor stops between tiles).
    ///
    /// # Errors
    ///
    /// `unknown_job`.
    pub fn cancel(&self, name: &str) -> Result<(), EngineError> {
        let mut registry = self.registry();
        let job = registry.find(name).ok_or_else(|| unknown_job(name))?;
        let id = job.id;
        match job.state {
            JobState::Queued => {
                job.work = None;
                job.error = Some(EngineError::Cancelled.info());
                job.finish(JobState::Cancelled);
                registry.queue.retain(|q| *q != id);
            }
            JobState::Running => job.cancel.cancel(),
            _ => {}
        }
        drop(registry);
        self.bump();
        Ok(())
    }

    /// Wait until job `name` has ended or `timeout` has passed, calling
    /// `seen` with every new state; returns the last.
    ///
    /// # Errors
    ///
    /// `unknown_job`.
    pub async fn wait(
        &self,
        name: &str,
        timeout: Duration,
        mut seen: impl FnMut(&JobSnapshot),
    ) -> Result<JobSnapshot, EngineError> {
        let deadline = tokio::time::Instant::now() + timeout;
        let mut changes = self.subscribe();
        loop {
            changes.mark_unchanged();
            let snapshot = self.get(name)?;
            seen(&snapshot);
            if snapshot.state.is_final() {
                return Ok(snapshot);
            }
            tokio::select! {
                outcome = changes.changed() => {
                    if outcome.is_err() {
                        return Ok(snapshot);
                    }
                }
                () = tokio::time::sleep_until(deadline) => return self.get(name),
            }
        }
    }

    /// Stop taking jobs and cancel every job; returns at once.
    pub fn close(&self) {
        {
            let mut registry = self.registry();
            registry.closed = true;
            let queued: Vec<u64> = registry.queue.drain(..).collect();
            for job in &mut registry.jobs {
                if queued.contains(&job.id) {
                    job.work = None;
                    job.error = Some(EngineError::Cancelled.info());
                    job.finish(JobState::Cancelled);
                } else if job.state == JobState::Running {
                    job.cancel.cancel();
                }
            }
        }
        self.work.notify_all();
        self.bump();
    }

    /// [`Jobs::close`], then wait up to `patience` for the running job to
    /// stop; whether the worker has stopped.
    pub fn shutdown(&self, patience: Duration) -> bool {
        self.close();
        let Some(worker) = lock(&self.worker).take() else {
            return true;
        };
        let deadline = Instant::now() + patience;
        while !worker.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        if worker.is_finished() {
            let _ = worker.join();
            true
        } else {
            tracing::warn!("a job did not stop in time; quitting without it");
            false
        }
    }

    /// The worker: run queued jobs one at a time until the server stops.
    fn work(&self, runner: &Runner) {
        loop {
            let next = {
                let mut registry = self.registry();
                loop {
                    if let Some(id) = registry.queue.pop_front() {
                        let job = registry.jobs.iter_mut().find(|j| j.id == id);
                        if let Some(job) = job
                            && let Some(work) = job.work.take()
                        {
                            job.state = JobState::Running;
                            job.started = Some(Instant::now());
                            break Some((id, work, job.cancel.clone()));
                        }
                        continue;
                    }
                    if registry.closed {
                        break None;
                    }
                    registry = self
                        .work
                        .wait(registry)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            };
            let Some((id, (spec, frames), cancel)) = next else {
                return;
            };
            self.bump();
            self.run(id, &spec, frames, &cancel, runner);
        }
    }

    fn run(&self, id: u64, spec: &JobSpec, frames: Frames, cancel: &CancelToken, runner: &Runner) {
        let update = |event: Event| {
            let mut registry = self.registry();
            if let Some(job) = registry.jobs.iter_mut().find(|j| j.id == id) {
                job.apply(event);
            }
            drop(registry);
            self.bump();
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runner(spec, frames, cancel, &mut |e| update(e))
        }));
        // The job's last event ended it; this covers a job that ended
        // without one.
        let failure = match result {
            Ok(Ok(_)) => None,
            Ok(Err(e)) => Some(e.info()),
            Err(_) => Some(EngineError::Internal("the job panicked".into()).info()),
        };
        let mut registry = self.registry();
        if let Some(job) = registry.jobs.iter_mut().find(|j| j.id == id)
            && !job.state.is_final()
        {
            match failure {
                Some(info) => job.apply(Event::Failed(info)),
                None => job.finish(JobState::Done),
            }
        }
        drop(registry);
        self.bump();
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    /// A stopped job's advice reaches an agent in this server's words:
    /// `start_job` with the same arguments resumes it, `restart: true`
    /// starts it over; nothing speaks of commands or of "the same job".
    #[test]
    fn a_stopped_jobs_advice_names_what_an_agent_calls() {
        assert_eq!(
            super::super::for_the_server(
                "1 of 6 segments are kept; running the same job again continues from there."
            ),
            "1 of 6 segments are kept; calling start_job again with the same arguments continues from there."
        );
        let info = super::super::with_hint(ErrorInfo {
            code: "job_mismatch".into(),
            message: "other settings".into(),
            hint: Some(format!(
                "{}: run the job with the settings it was started with to resume it, or restart it to start over. {} to resume (1 of 6 segments done).",
                "Note",
                kinolift_engine::RESUME_ADVICE
            )),
            report: None,
        });
        let hint = info.hint.unwrap();
        assert!(hint.contains("pass restart: true to start over"), "{hint}");
        assert!(
            hint.contains("Call start_job again with the same arguments to resume"),
            "{hint}"
        );
        assert!(!hint.contains("same job"), "{hint}");
    }

    /// A runner whose jobs each wait for a word on a channel, and that
    /// counts the jobs running at once.
    #[allow(
        clippy::type_complexity,
        reason = "a test fixture: the runner, its release and its counters"
    )]
    fn held_runner() -> (Box<Runner>, mpsc::Sender<()>, Arc<Mutex<(usize, usize)>>) {
        let (release, released) = mpsc::channel::<()>();
        let released = Mutex::new(released);
        let counts = Arc::new(Mutex::new((0usize, 0usize)));
        let seen = Arc::clone(&counts);
        let runner: Box<Runner> = Box::new(move |_spec, _frames, cancel, _emit| {
            {
                let mut c = lock(&seen);
                c.0 += 1;
                c.1 = c.1.max(c.0);
            }
            let outcome = loop {
                if cancel.is_cancelled() {
                    break Err(EngineError::Cancelled);
                }
                match lock(&released).recv_timeout(Duration::from_millis(10)) {
                    Ok(()) => break Err(EngineError::Internal("released".into())),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        break Err(EngineError::Cancelled);
                    }
                }
            };
            lock(&seen).0 -= 1;
            outcome
        });
        (runner, release, counts)
    }

    fn until(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !done() {
            assert!(Instant::now() < deadline, "{what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// The second job waits, at the head of the queue, while the first
    /// runs, and starts only when the first has ended: never two at once.
    #[test]
    fn one_job_runs_at_a_time() {
        let (runner, release, counts) = held_runner();
        let jobs = Jobs::with_runner(runner);
        let first = jobs
            .enqueue(JobSpec::new("a.mkv", "a.out.mkv"), Frames::Kept)
            .unwrap();
        let second = jobs
            .enqueue(JobSpec::new("b.mkv", "b.out.mkv"), Frames::Kept)
            .unwrap();
        until("the first job starts", || {
            jobs.get(&first.job_id).unwrap().state == JobState::Running
        });
        // Long enough for a worker that ran jobs side by side to start it.
        std::thread::sleep(Duration::from_millis(200));
        let waiting = jobs.get(&second.job_id).unwrap();
        assert_eq!(waiting.state, JobState::Queued);
        assert_eq!(waiting.queue_position, Some(0));
        assert_eq!(lock(&counts).0, 1);
        release.send(()).unwrap();
        until("the second job starts", || {
            jobs.get(&second.job_id).unwrap().state == JobState::Running
        });
        assert_eq!(jobs.get(&first.job_id).unwrap().state, JobState::Failed);
        release.send(()).unwrap();
        until("the second job ends", || {
            jobs.get(&second.job_id).unwrap().state.is_final()
        });
        assert_eq!(lock(&counts).1, 1, "never two jobs at once");
        assert!(jobs.shutdown(Duration::from_secs(5)));
    }

    /// Closing cancels the running job and empties the queue at once, and
    /// every error a job reports says what to do.
    #[test]
    fn closing_stops_every_job() {
        let (runner, _release, _counts) = held_runner();
        let jobs = Jobs::with_runner(runner);
        let first = jobs
            .enqueue(JobSpec::new("a.mkv", "a.out.mkv"), Frames::Kept)
            .unwrap();
        let second = jobs
            .enqueue(JobSpec::new("b.mkv", "b.out.mkv"), Frames::Kept)
            .unwrap();
        until("the first job starts", || {
            jobs.get(&first.job_id).unwrap().state == JobState::Running
        });
        jobs.close();
        let queued = jobs.get(&second.job_id).unwrap();
        assert_eq!(queued.state, JobState::Cancelled);
        assert!(
            queued
                .error
                .as_ref()
                .and_then(|e| e.hint.as_ref())
                .is_some()
        );
        assert!(jobs.shutdown(Duration::from_secs(5)));
        let ended = jobs.get(&first.job_id).unwrap();
        assert_eq!(ended.state, JobState::Cancelled);
        assert!(ended.error.and_then(|e| e.hint).is_some());
        let refused = jobs
            .enqueue(JobSpec::new("c.mkv", "c.out.mkv"), Frames::Kept)
            .unwrap_err();
        assert_eq!(refused.code(), "server_stopping");
    }

    #[test]
    fn progress_only_grows() {
        let mut job = Job {
            id: 1,
            input: PathBuf::new(),
            output: PathBuf::new(),
            state: JobState::Running,
            stage: None,
            progress: None,
            percent: 0.0,
            source: None,
            plan: None,
            findings: Vec::new(),
            report: None,
            error: None,
            cancel: CancelToken::new(),
            work: None,
            started: None,
            finished: None,
        };
        let progress = |stage, done, total| {
            Event::Progress(ProgressInfo {
                stage,
                done,
                total: Some(total),
                rate: None,
                eta_s: None,
            })
        };
        job.apply(Event::Stage {
            stage: Stage::Analyze,
        });
        assert!((job.percent - 5.0).abs() < 1e-9);
        job.apply(progress(Stage::Analyze, 50, 100));
        assert!((job.percent - 12.5).abs() < 1e-9);
        job.apply(progress(Stage::Analyze, 10, 100));
        assert!((job.percent - 12.5).abs() < 1e-9, "never goes back");
        job.apply(Event::Stage {
            stage: Stage::Render,
        });
        job.apply(progress(Stage::Render, 100, 100));
        assert!((job.percent - 93.0).abs() < 1e-9);
        job.apply(Event::Stage { stage: Stage::Mux });
        job.apply(progress(Stage::Mux, 100, 100));
        assert!((job.percent - 96.0).abs() < 1e-9);
        // A stage a newer engine might add moves nothing.
        job.apply(Event::Stage {
            stage: Stage::Unknown,
        });
        assert!((job.percent - 96.0).abs() < 1e-9);
        job.apply(Event::Failed(EngineError::Cancelled.info()));
        assert_eq!(job.state, JobState::Cancelled);
        assert_eq!(stage_name(Stage::Analyze), "analyze");
    }
}
