//! The worker threads that run tiles: created once per upscaler, fed from
//! one queue in order, each tile answered with exactly one [`Done`].

use crate::FastError;
use crate::faults::{Fault, Faults};
use crate::resample::{Placed, resample};
use crate::tiles::{Grid, Window, read_window};
use kinolift_media::CancelToken;
use kinolift_ncnn::{ModelSpec, PlanarImage, UpscaleModel};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// What every tile of every frame shares, for the upscaler's lifetime.
#[derive(Debug)]
pub(crate) struct Shared {
    /// The model's spec with its padding taken off: tiles arrive padded.
    pub spec: ModelSpec,
    /// The model's own window; a grid that resamples reaches further
    /// ([`Grid::window`]).
    pub window: Window,
    /// Threads the tiles resampling at one moment share.
    resample_cores: usize,
    /// Tiles resampling at this moment.
    resampling: AtomicUsize,
    pub faults: Faults,
    pub clock: Clock,
    pub cancel: Mutex<Option<CancelToken>>,
    /// Model output buffers of tiles already blended, for the next tiles to
    /// run into: a fresh one is an allocation the size of the tile's output
    /// and a page of zeros for each of its pages.
    spare_outputs: Mutex<Spares>,
    /// Resampled tile buffers, kept the same way.
    spare_resampled: Mutex<Spares>,
    /// Tiles handed to the model so far.
    #[cfg(test)]
    pub tiles_run: std::sync::atomic::AtomicUsize,
    /// Output buffers made because none was kept.
    #[cfg(test)]
    pub outputs_made: std::sync::atomic::AtomicUsize,
}

impl Shared {
    pub(crate) fn new(
        spec: ModelSpec,
        window: Window,
        faults: Faults,
        resample_cores: usize,
    ) -> Self {
        Self {
            spec,
            window,
            resample_cores: resample_cores.max(1),
            resampling: AtomicUsize::new(0),
            faults,
            clock: Clock::default(),
            cancel: Mutex::new(None),
            spare_outputs: Mutex::new(Spares::default()),
            spare_resampled: Mutex::new(Spares::default()),
            #[cfg(test)]
            tiles_run: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            outputs_made: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// The threads a tile's resampling may use, held until the share is
    /// dropped: every core when it resamples alone, the cores split among
    /// the tiles resampling when it starts. A tile mostly resamples while
    /// the other workers wait on the GPU, so it gets the whole CPU rather
    /// than a fixed slice of it. (How many threads resample a tile never
    /// changes its pixels.)
    pub(crate) fn resample_share(&self) -> ResampleShare<'_> {
        let active = self.resampling.fetch_add(1, Ordering::AcqRel) + 1;
        ResampleShare {
            threads: (self.resample_cores / active).max(1),
            active: &self.resampling,
        }
    }

    /// A buffer for a tile's model output: one a blended tile gave back, or
    /// a new one.
    ///
    /// A buffer is made only when none is kept, and no more are kept than
    /// tiles may be out ([`Self::keep_outputs`]), so there are never more
    /// buffers than the most tiles out at one moment, which the flow plans
    /// memory for.
    pub(crate) fn output_buffer(&self) -> Vec<f32> {
        let kept = lock(&self.spare_outputs).buffers.pop();
        kept.unwrap_or_else(|| {
            #[cfg(test)]
            self.outputs_made
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Vec::new()
        })
    }

    /// Keep a blended tile's output buffer for a tile to come, if there is
    /// room.
    pub(crate) fn recycle_output(&self, buffer: Vec<f32>) {
        lock(&self.spare_outputs).keep(buffer);
    }

    /// A buffer for a tile's resampled output, like [`Self::output_buffer`].
    pub(crate) fn resampled_buffer(&self) -> Vec<f32> {
        lock(&self.spare_resampled)
            .buffers
            .pop()
            .unwrap_or_default()
    }

    /// Keep a blended tile's resampled buffer for a tile to come, if there
    /// is room.
    pub(crate) fn recycle_resampled(&self, buffer: Vec<f32>) {
        lock(&self.spare_resampled).keep(buffer);
    }

    /// Keep at most `limit` buffers of each kind from now on: as many as
    /// tiles may be out.
    pub(crate) fn keep_outputs(&self, limit: usize) {
        for spares in [&self.spare_outputs, &self.spare_resampled] {
            let mut spares = lock(spares);
            spares.limit = limit;
            spares.buffers.truncate(limit);
        }
    }

    /// Let go of the kept buffers, after running out of memory: the tiles
    /// are about to get smaller.
    pub(crate) fn drop_spare_outputs(&self) {
        for spares in [&self.spare_outputs, &self.spare_resampled] {
            let buffers = std::mem::take(&mut lock(spares).buffers);
            drop(buffers);
        }
    }

    pub(crate) fn cancelled(&self) -> bool {
        self.cancel
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .is_some_and(CancelToken::is_cancelled)
    }
}

/// Output buffers kept for the next tiles, and how many may be kept.
#[derive(Debug, Default)]
struct Spares {
    buffers: Vec<Vec<f32>>,
    limit: usize,
}

impl Spares {
    fn keep(&mut self, buffer: Vec<f32>) {
        if buffer.capacity() > 0 && self.buffers.len() < self.limit {
            self.buffers.push(buffer);
        }
    }
}

fn lock(spares: &Mutex<Spares>) -> std::sync::MutexGuard<'_, Spares> {
    spares.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A frame's input, kept until the frame leaves the upscaler.
#[derive(Debug)]
pub(crate) struct FrameInput {
    /// Submission order, from 0.
    pub id: u64,
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// One attempt at a frame: the grid and network its tiles run with. A frame
/// gets a new attempt when recovery changes the grid or the network.
#[derive(Debug)]
pub(crate) struct Attempt {
    pub frame: Arc<FrameInput>,
    pub number: u32,
    pub grid: Arc<Grid>,
    pub model: Arc<UpscaleModel>,
    /// Set when the attempt is abandoned: its remaining tiles are skipped.
    pub abort: AtomicBool,
}

/// A tile to run.
#[derive(Debug)]
pub(crate) struct Job {
    pub attempt: Arc<Attempt>,
    pub tile: usize,
}

/// A tile's output pixels and what making them took.
#[derive(Debug)]
pub(crate) struct TileRun {
    /// The model's output, or with a grid that resamples exactly the tile's
    /// output pixels.
    pub image: PlanarImage,
    /// Where the tile starts inside `image` (past its context), in output
    /// pixels.
    pub offset: (u32, u32),
    /// `image` is resampled (its buffer goes back to the resampled spares).
    pub resampled: bool,
    /// Wall time resampling the tile took.
    pub resample: Duration,
    pub clamped: u64,
    /// Wall time inside the model.
    pub took: Duration,
    /// The device time the tile used: its wall time shared out among the
    /// tiles running at the same moment.
    pub work: Duration,
}

/// How a tile ended.
#[derive(Debug)]
pub(crate) enum Outcome {
    Ran(TileRun),
    /// Not run: its attempt was abandoned.
    Skipped,
    Failed(FastError),
}

/// The answer to one [`Job`], sent after the worker let go of the job.
#[derive(Debug)]
pub(crate) struct Done {
    pub frame: u64,
    pub attempt: u32,
    pub tile: usize,
    pub outcome: Outcome,
}

/// Device time per tile, without counting time spent waiting behind the
/// other tiles in flight.
///
/// Tiles share the device: while `n` run, each advances at about `1/n` of
/// wall speed (processor sharing). The clock advances a virtual time by
/// `dt / n` and charges each tile the virtual time between its start and
/// end, so one tile alone is charged its wall time and three tiles running
/// side by side a third of theirs each.
#[derive(Debug)]
pub(crate) struct Clock(Mutex<ClockState>);

#[derive(Debug)]
struct ClockState {
    last: Instant,
    virtual_time: Duration,
    active: u32,
}

/// When a tile started, in wall and virtual time.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Started {
    at: Instant,
    virtual_time: Duration,
}

impl Default for Clock {
    fn default() -> Self {
        Self(Mutex::new(ClockState {
            last: Instant::now(),
            virtual_time: Duration::ZERO,
            active: 0,
        }))
    }
}

impl ClockState {
    fn advance(&mut self, now: Instant) {
        if self.active > 0 {
            self.virtual_time += now.saturating_duration_since(self.last) / self.active;
        }
        self.last = self.last.max(now);
    }
}

impl Clock {
    /// A tile starts.
    pub(crate) fn enter(&self) -> Started {
        self.enter_at(Instant::now())
    }

    /// The tile that started at `started` ends; returns its wall time and
    /// its device time.
    pub(crate) fn leave(&self, started: Started) -> (Duration, Duration) {
        self.leave_at(started, Instant::now())
    }

    /// Tiles running now.
    #[cfg(test)]
    pub(crate) fn active(&self) -> u32 {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).active
    }

    fn enter_at(&self, now: Instant) -> Started {
        let mut s = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        s.advance(now);
        s.active += 1;
        Started {
            at: now,
            virtual_time: s.virtual_time,
        }
    }

    fn leave_at(&self, started: Started, now: Instant) -> (Duration, Duration) {
        let mut s = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        s.advance(now);
        s.active = s.active.saturating_sub(1);
        (
            now.saturating_duration_since(started.at),
            s.virtual_time.saturating_sub(started.virtual_time),
        )
    }
}

/// The worker threads and their two queues.
#[derive(Debug)]
pub(crate) struct Pool {
    jobs: Option<Sender<Job>>,
    done: Receiver<Done>,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    /// Start `workers` threads that run jobs with `shared`.
    ///
    /// # Errors
    ///
    /// The operating system refused a thread.
    pub(crate) fn new(workers: usize, shared: &Arc<Shared>) -> std::io::Result<Self> {
        let (jobs, queue) = channel::<Job>();
        let (done_tx, done) = channel();
        let queue = Arc::new(Mutex::new(queue));
        let mut handles = Vec::with_capacity(workers);
        for i in 0..workers {
            let (shared, queue, done_tx) =
                (Arc::clone(shared), Arc::clone(&queue), done_tx.clone());
            let handle = std::thread::Builder::new()
                .name(format!("kinolift-tile-{i}"))
                .spawn(move || work(&shared, &queue, &done_tx))?;
            handles.push(handle);
        }
        Ok(Self {
            jobs: Some(jobs),
            done,
            workers: handles,
        })
    }

    /// Queue a tile.
    pub(crate) fn send(&self, job: Job) -> Result<(), FastError> {
        self.jobs
            .as_ref()
            .and_then(|jobs| jobs.send(job).ok())
            .ok_or(FastError::Panicked)
    }

    /// The next finished tile, waiting for one.
    pub(crate) fn recv(&self) -> Result<Done, FastError> {
        // Workers answer every job they take and only stop when the pool is
        // dropped, so the channel can only close if every worker died.
        self.done.recv().map_err(|_| FastError::Panicked)
    }

    /// The next finished tile, if one is ready.
    pub(crate) fn try_recv(&self) -> Option<Done> {
        self.done.try_recv().ok()
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // Closing the queue stops each worker once it has answered its
        // current tile.
        drop(self.jobs.take());
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn work(shared: &Shared, queue: &Mutex<Receiver<Job>>, done: &Sender<Done>) {
    // The model input buffer, reused for every tile this worker runs.
    let mut buf = Vec::new();
    loop {
        let next = queue.lock().unwrap_or_else(PoisonError::into_inner).recv();
        let Ok(job) = next else { return };
        let (frame, attempt, tile) = (job.attempt.frame.id, job.attempt.number, job.tile);
        let outcome = if job.attempt.abort.load(Ordering::Acquire) {
            Outcome::Skipped
        } else if shared.cancelled() {
            Outcome::Failed(FastError::Cancelled)
        } else {
            match catch_unwind(AssertUnwindSafe(|| run(shared, &job, &mut buf))) {
                Ok(Ok(run)) => Outcome::Ran(run),
                Ok(Err(e)) => Outcome::Failed(e),
                Err(_) => {
                    buf = Vec::new();
                    Outcome::Failed(FastError::Panicked)
                }
            }
        };
        if matches!(outcome, Outcome::Failed(_)) {
            // The attempt cannot succeed: skip its remaining tiles now rather
            // than when the collector gets to this answer.
            job.attempt.abort.store(true, Ordering::Release);
        }
        // Let go of the frame before answering, so that once every answer
        // is in, the collector holds the only reference to its input.
        drop(job);
        let answer = Done {
            frame,
            attempt,
            tile,
            outcome,
        };
        if done.send(answer).is_err() {
            return;
        }
    }
}

/// Threads one tile's resampling may use ([`Shared::resample_share`]).
pub(crate) struct ResampleShare<'a> {
    pub threads: usize,
    active: &'a AtomicUsize,
}

impl Drop for ResampleShare<'_> {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Upscale one tile, seen through its window of the frame.
fn run(shared: &Shared, job: &Job, buf: &mut Vec<f32>) -> Result<TileRun, FastError> {
    let attempt = &job.attempt;
    let frame = &attempt.frame;
    let grid = &attempt.grid;
    let tile = &grid.tiles[job.tile];
    let place = grid.window.place(tile, frame.width, frame.height);
    read_window(&frame.data, frame.width, frame.height, &place, buf);
    let image = PlanarImage::new(place.width, place.height, 3, std::mem::take(buf))?;
    let fault = shared.faults.take(frame.id, job.tile);
    let injected = match fault {
        Some(Fault::OutOfMemory) => Some(FastError::Ncnn(kinolift_ncnn::Error::OutOfMemory {
            context: "running an injected fault",
        })),
        Some(Fault::DeviceLost) => Some(FastError::Ncnn(kinolift_ncnn::Error::DeviceLost {
            device_index: 0,
        })),
        Some(Fault::Cancel) => {
            if let Some(token) = shared
                .cancel
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .as_ref()
            {
                token.cancel();
            }
            Some(FastError::Cancelled)
        }
        Some(Fault::Stall(wait)) => {
            std::thread::sleep(wait);
            None
        }
        Some(Fault::Panic | Fault::Slow(_)) | None => None,
    };
    if let Some(e) = injected {
        *buf = image.into_data();
        return Err(e);
    }
    #[cfg(test)]
    shared
        .tiles_run
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // A failed tile's buffer is dropped with it: failures are rare, and
    // most are the memory running out.
    let mut out = shared.output_buffer();
    let started = shared.clock.enter();
    // The clock must hear that the tile left even if the model panics, or
    // it would charge every later tile for a tile that is not running.
    let result = catch_unwind(AssertUnwindSafe(|| {
        assert!(
            fault != Some(Fault::Panic),
            "injected fault: the model panicked"
        );
        kinolift_ncnn::run_tile_into(attempt.model.net(), &shared.spec, &image, &mut out)
    }));
    let (mut took, mut work) = shared.clock.leave(started);
    let result = result.unwrap_or_else(|panic| std::panic::resume_unwind(panic));
    *buf = image.into_data();
    let stats = result?;
    if let Some(Fault::Slow(extra)) = fault {
        took += extra;
        work += extra;
    }
    let s = shared.spec.scale;
    let image = PlanarImage::new(place.width * s, place.height * s, 3, out)?;
    let clamped = u64::try_from(stats.clamped).unwrap_or(u64::MAX);
    let Some(resize) = &grid.resize else {
        return Ok(TileRun {
            image,
            offset: (place.inset.0 * s, place.inset.1 * s),
            resampled: false,
            resample: Duration::ZERO,
            clamped,
            took,
            work,
        });
    };
    let resampling = Instant::now();
    let (x, y) = grid.out_spans(job.tile);
    let mut pixels = shared.resampled_buffer();
    let placed = Placed {
        image: &image,
        origin: (place.x * i64::from(s), place.y * i64::from(s)),
    };
    let share = shared.resample_share();
    let resampled = resample(
        placed,
        (&resize.x, &resize.y),
        (x.start..x.end(), y.start..y.end()),
        share.threads,
        &mut pixels,
    );
    drop(share);
    // The model's output is no longer needed: the next tile can run into it.
    shared.recycle_output(image.into_data());
    resampled?;
    Ok(TileRun {
        image: PlanarImage::new(x.len, y.len, 3, pixels)?,
        offset: (0, 0),
        resampled: true,
        resample: resampling.elapsed(),
        clamped,
        took,
        work,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_time_is_shared_among_tiles_in_flight() {
        let clock = Clock::default();
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        // A runs alone for 100 ms, then B joins for 100 ms, then B runs
        // alone for 50 ms.
        let a = clock.enter_at(t0);
        let b = clock.enter_at(t0 + ms(100));
        let (wall_a, work_a) = clock.leave_at(a, t0 + ms(200));
        let (wall_b, work_b) = clock.leave_at(b, t0 + ms(250));
        assert_eq!((wall_a, work_a), (ms(200), ms(150)));
        assert_eq!((wall_b, work_b), (ms(150), ms(100)));
        // Device time adds up to the time the device was busy.
        assert_eq!(work_a + work_b, ms(250));
    }

    /// A tile resampling alone gets every core; tiles resampling together
    /// split them, and give them back when done.
    #[test]
    fn resampling_tiles_share_the_cores() {
        let spec = ModelSpec::from_json(
            r#"{"schema": 1, "name": "m", "param": "m.param", "bin": "m.bin", "scale": 2,
                "input_blob": "data", "output_blob": "output", "license": "MIT"}"#,
        )
        .unwrap();
        let window = Window {
            context: 0,
            border: 0,
        };
        let shared = Shared::new(spec, window, Faults::default(), 12);
        let first = shared.resample_share();
        assert_eq!(first.threads, 12);
        let second = shared.resample_share();
        assert_eq!(second.threads, 6);
        drop(first);
        drop(second);
        assert_eq!(shared.resample_share().threads, 12);
        assert_eq!(
            Shared::new(shared.spec.clone(), window, Faults::default(), 0)
                .resample_share()
                .threads,
            1
        );
    }

    #[test]
    fn one_tile_alone_is_charged_its_wall_time() {
        let clock = Clock::default();
        let t0 = Instant::now();
        let a = clock.enter_at(t0);
        assert_eq!(
            clock.leave_at(a, t0 + Duration::from_millis(1700)),
            (Duration::from_millis(1700), Duration::from_millis(1700))
        );
    }
}
