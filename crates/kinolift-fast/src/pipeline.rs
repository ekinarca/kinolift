//! Frames on their way through the upscaler: cut into tiles for the
//! workers, blended in tile order as the tiles come back, packed, and handed
//! out in submission order; and what happens when tiles fail.
//!
//! Tiles go to the workers in frame order and grid order, and only a few at
//! a time: at most [`Flow::tiles`] are out (queued, running, or back and
//! waiting to be blended), and at most [`Flow::frames`] frames are started
//! and not packed. So the memory the frames in flight hold is bounded,
//! whatever the caller does between two calls.
//!
//! Every tile sent to the workers is answered exactly once, and recovery
//! waits for every answer before it changes anything. So answers always
//! belong to a frame's running attempt, and once a frame's answers are in,
//! the upscaler holds the only reference to its input.
//!
//! Recovery starts again from the first frame that failed. The frames before
//! it keep their tiles and finish with them: their tiles all went out before
//! the failed frame's (tiles go out in order), so every one of them has been
//! answered by the time recovery acts. The tiles therefore change exactly at
//! the first failed frame, whatever the timing and however many frames are
//! in flight.

use crate::cost;
use crate::pool::{Attempt, Done, FrameInput, Job, Outcome, TileRun};
use crate::tiles::{Grid, accumulate, pack, pack_tile};
use crate::{
    Failure, FastError, FastStats, FastUpscaler, MIN_TILE, SLOW_TILE, check_factors, worse,
};
use kinolift_engine::processor::frame_bytes;
use kinolift_ncnn::{Backend, GpuConfig, GpuInstance, UpscaleModel};
use kinolift_plan::{TileSize, shrink};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// How much work may be out at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Flow {
    /// Frames started and not packed yet. Each one cut into several tiles
    /// holds an fp32 accumulator the size of its output.
    pub frames: usize,
    /// Tiles handed to the workers and not blended yet. Each holds its
    /// model output once it has run.
    pub tiles: usize,
}

/// Accumulators kept for the next frame once their own frame is packed.
const SPARE_ACCUMULATORS: usize = 1;

/// Packed outputs kept for the next frames.
const SPARE_OUTPUTS: usize = 2;

/// A frame between submit and receive.
#[derive(Debug)]
pub(crate) struct InFlight {
    input: Arc<FrameInput>,
    /// The running attempt: from the frame's first tile until it is packed.
    attempt: Option<Arc<Attempt>>,
    /// Attempts so far.
    number: u32,
    /// Tiles of the running attempt handed to the workers.
    sent: usize,
    /// Tiles handed to the workers and not answered yet.
    outstanding: usize,
    /// The next tile to blend, in grid order.
    next: usize,
    /// Tiles that came back before their turn.
    pending: BTreeMap<usize, TileRun>,
    /// The blended output, planar fp32; empty until the first tile lands.
    acc: Vec<f32>,
    /// The finished frame, packed.
    packed: Option<Vec<u8>>,
    /// The worst failure among the running attempt's tiles.
    error: Option<FastError>,
    /// The running attempt's totals, counted once the frame is received.
    stats: FastStats,
}

impl InFlight {
    fn new(input: FrameInput) -> Self {
        Self {
            input: Arc::new(input),
            attempt: None,
            number: 0,
            sent: 0,
            outstanding: 0,
            next: 0,
            pending: BTreeMap::new(),
            acc: Vec::new(),
            packed: None,
            error: None,
            stats: FastStats::default(),
        }
    }

    /// Tiles handed out and not blended yet.
    fn unblended(&self) -> usize {
        if self.attempt.is_some() {
            self.sent - self.next
        } else {
            0
        }
    }
}

impl FastUpscaler {
    /// Take a frame and start its tiles, as far as the flow allows.
    pub(crate) fn submit_frame(
        &mut self,
        input: Vec<u8>,
        width: u32,
        height: u32,
    ) -> Result<(), FastError> {
        if self.shared.cancelled() {
            return Err(FastError::Cancelled);
        }
        let expected = frame_bytes(width, height);
        if input.len() != expected {
            return Err(FastError::FrameSize {
                width,
                height,
                expected,
                got: input.len(),
            });
        }
        let s = self.spec.scale;
        if width.checked_mul(s).is_none() || height.checked_mul(s).is_none() {
            return Err(FastError::Invalid(format!(
                "a {width}×{height} frame is too large to upscale ×{s}"
            )));
        }
        if let Some(resize) = &self.resize {
            let (ow, oh) = resize.apply(width, height);
            check_factors((width, height), (ow, oh), s)?;
        }
        if self.frames.len() >= self.depth {
            return Err(FastError::Pipeline(
                "more frames were submitted than the upscaler's depth allows",
            ));
        }
        let id = self.next_frame;
        self.next_frame += 1;
        self.frames.push_back(InFlight::new(FrameInput {
            id,
            data: input,
            width,
            height,
        }));
        if let Err(e) = self.pump() {
            return self.fail(e);
        }
        self.poll()
    }

    /// Hand out the oldest frame, packed, and give back its input buffer.
    pub(crate) fn receive_frame(&mut self, out: &mut Vec<u8>) -> Result<Vec<u8>, FastError> {
        loop {
            match self.frames.front() {
                None => return Err(FastError::Pipeline("no frame was submitted")),
                Some(frame) if frame.packed.is_some() => break,
                Some(_) => {}
            }
            let done = self.pool.recv()?;
            self.handle(done)?;
        }
        let InFlight {
            input,
            packed,
            mut stats,
            ..
        } = self
            .frames
            .pop_front()
            .ok_or(FastError::Pipeline("no frame was submitted"))?;
        let old = std::mem::replace(out, packed.unwrap_or_default());
        self.recycle_output(old);
        stats.frames = 1;
        self.stats.add(&stats);
        // A frame now waits for room no longer.
        if let Err(e) = self.pump() {
            return self.fail(e);
        }
        Ok(Arc::try_unwrap(input).map_or_else(|shared| shared.data.clone(), |frame| frame.data))
    }

    /// Stop every frame in flight: skip their queued tiles, wait for the
    /// running ones, and drop the frames.
    pub(crate) fn abandon_all(&mut self) {
        for frame in &self.frames {
            if let Some(attempt) = &frame.attempt {
                attempt.abort.store(true, Ordering::Release);
            }
        }
        // Answers stop coming only if every worker died, and then there is
        // nothing left to wait for.
        while self.frames.iter().any(|f| f.outstanding > 0) {
            let Ok(done) = self.pool.recv() else { break };
            if let Some(index) = self.position(done.frame, done.attempt) {
                self.frames[index].outstanding -= 1;
            }
        }
        self.frames.clear();
    }

    fn fail<T>(&mut self, error: FastError) -> Result<T, FastError> {
        self.abandon_all();
        Err(error)
    }

    /// Blend every tile that is back, without waiting.
    fn poll(&mut self) -> Result<(), FastError> {
        while let Some(done) = self.pool.try_recv() {
            self.handle(done)?;
        }
        Ok(())
    }

    /// The frame and attempt an answer belongs to.
    fn position(&self, frame: u64, attempt: u32) -> Option<usize> {
        let first = self.frames.front()?.input.id;
        let index = usize::try_from(frame.checked_sub(first)?).ok()?;
        let f = self.frames.get(index)?;
        (f.number == attempt && f.attempt.is_some()).then_some(index)
    }

    /// Take one tile's answer, then hand out what it made room for; recover
    /// once a failed attempt has answered every tile.
    fn handle(&mut self, done: Done) -> Result<(), FastError> {
        if self.take(done) {
            return self.settle();
        }
        if let Err(e) = self.pump() {
            return self.fail(e);
        }
        Ok(())
    }

    /// Take one tile's answer: blend what is ready, or note the failure.
    /// True when the answer completes a failed attempt.
    fn take(&mut self, done: Done) -> bool {
        let index = self.position(done.frame, done.attempt);
        debug_assert!(index.is_some(), "an answer for no running attempt");
        let Some(index) = index else { return false };
        let frame = &mut self.frames[index];
        frame.outstanding -= 1;
        match done.outcome {
            Outcome::Ran(run) if frame.error.is_none() => {
                frame.pending.insert(done.tile, run);
            }
            Outcome::Ran(_) | Outcome::Skipped => {}
            Outcome::Failed(e) => {
                frame.error = Some(worse(frame.error.take(), e));
                frame.pending.clear();
            }
        }
        if frame.error.is_some() {
            // The worker that failed has stopped the attempt's other tiles;
            // act once they have all answered.
            return frame.outstanding == 0;
        }
        self.blend_ready(index);
        false
    }

    /// Hand the workers the next tiles, in frame and grid order, while the
    /// flow has room and no frame has failed.
    fn pump(&mut self) -> Result<(), FastError> {
        let mut out: usize = self.frames.iter().map(InFlight::unblended).sum();
        let mut started = self.frames.iter().filter(|f| f.attempt.is_some()).count();
        for index in 0..self.frames.len() {
            let frame = &self.frames[index];
            if frame.error.is_some() || out >= self.flow.tiles.max(1) {
                break;
            }
            if frame.packed.is_some() {
                continue;
            }
            let attempt = match &frame.attempt {
                Some(attempt) => Arc::clone(attempt),
                None if started < self.flow.frames.clamp(1, self.depth.max(1)) => {
                    started += 1;
                    self.start(index)?
                }
                None => break,
            };
            // Starting a frame of a new size may have changed the flow.
            let room = self.flow.tiles.max(1);
            let frame = &mut self.frames[index];
            let tiles = attempt.grid.tiles.len();
            while frame.sent < tiles && out < room {
                self.pool.send(Job {
                    attempt: Arc::clone(&attempt),
                    tile: frame.sent,
                })?;
                frame.sent += 1;
                frame.outstanding += 1;
                out += 1;
            }
            if frame.sent < tiles {
                break;
            }
        }
        #[cfg(test)]
        {
            self.most_out.tiles = self.most_out.tiles.max(out);
            self.most_out.frames = self.most_out.frames.max(started);
        }
        Ok(())
    }

    /// Start (or restart) a frame: a new attempt with the current tile and
    /// network, none of its tiles handed out yet.
    fn start(&mut self, index: usize) -> Result<Arc<Attempt>, FastError> {
        let (width, height) = {
            let input = &self.frames[index].input;
            (input.width, input.height)
        };
        let grid = self.grid_for(width, height)?;
        let model = self
            .model
            .clone()
            .ok_or(FastError::Pipeline("the network is not loaded"))?;
        let frame = &mut self.frames[index];
        debug_assert_eq!(frame.outstanding, 0, "a frame restarted with tiles out");
        frame.number += 1;
        let attempt = Arc::new(Attempt {
            frame: Arc::clone(&frame.input),
            number: frame.number,
            grid,
            model,
            abort: AtomicBool::new(false),
        });
        frame.attempt = Some(Arc::clone(&attempt));
        frame.sent = 0;
        frame.next = 0;
        frame.pending.clear();
        frame.error = None;
        frame.stats = FastStats::default();
        let acc = std::mem::take(&mut frame.acc);
        self.recycle_acc(acc);
        Ok(attempt)
    }

    /// Blend the frame's tiles that are next in grid order; pack the frame
    /// once its last tile is in.
    fn blend_ready(&mut self, index: usize) {
        let frame = &mut self.frames[index];
        let Some(attempt) = frame.attempt.clone() else {
            return;
        };
        let grid = &attempt.grid;
        let (ow, oh) = grid.out_size;
        let mut packed = None;
        while let Some(run) = frame.pending.remove(&frame.next) {
            if grid.whole {
                // Blending the only tile would copy it: pack it as it is.
                let mut out = self.spare_outputs.pop().unwrap_or_default();
                pack_tile(&run.image, run.offset, ow, oh, &mut out);
                packed = Some(out);
            } else {
                if frame.acc.is_empty() {
                    let mut acc = self.spare_accs.pop().unwrap_or_default();
                    acc.clear();
                    acc.resize(3 * ow as usize * oh as usize, 0.0);
                    frame.acc = acc;
                }
                accumulate(
                    &mut frame.acc,
                    ow,
                    &run.image,
                    run.offset,
                    grid.out_spans(frame.next),
                    grid.weights_of(frame.next),
                );
            }
            let stats = &mut frame.stats;
            stats.tiles += 1;
            stats.model_time += run.took;
            stats.model_work += run.work;
            stats.slowest_tile = stats.slowest_tile.max(run.work);
            stats.slow_tiles += u64::from(run.work > SLOW_TILE);
            stats.clamped += run.clamped;
            stats.resample_time += run.resample;
            frame.next += 1;
            if run.resampled {
                self.shared.recycle_resampled(run.image.into_data());
            } else {
                self.shared.recycle_output(run.image.into_data());
            }
        }
        if frame.next == grid.tiles.len() {
            let out = packed.unwrap_or_else(|| {
                let mut out = self.spare_outputs.pop().unwrap_or_default();
                pack(&frame.acc, ow, oh, &mut out);
                out
            });
            frame.packed = Some(out);
            frame.attempt = None;
            let acc = std::mem::take(&mut frame.acc);
            self.recycle_acc(acc);
        }
    }

    /// Keep an accumulator for the next frame, if none is kept yet.
    fn recycle_acc(&mut self, acc: Vec<f32>) {
        if acc.capacity() > 0 && self.spare_accs.len() < SPARE_ACCUMULATORS {
            self.spare_accs.push(acc);
        }
    }

    /// Keep an output buffer for the next frames, if there is room.
    fn recycle_output(&mut self, out: Vec<u8>) {
        if out.capacity() > 0 && self.spare_outputs.len() < SPARE_OUTPUTS {
            self.spare_outputs.push(out);
        }
    }

    /// The grid for `width × height` frames at the current tile side.
    fn grid_for(&mut self, width: u32, height: u32) -> Result<Arc<Grid>, FastError> {
        if let Some(grid) = &self.grid
            && (grid.plan.width, grid.plan.height, grid.tile) == (width, height, self.tile)
        {
            return Ok(Arc::clone(grid));
        }
        let grid = Arc::new(self.grid_with(width, height, self.tile)?);
        self.grid = Some(Arc::clone(&grid));
        self.fit_flow(&grid);
        Ok(grid)
    }

    /// The grid for `width × height` frames cut in tiles of `tile`.
    pub(crate) fn grid_with(&self, width: u32, height: u32, tile: u32) -> Result<Grid, FastError> {
        let out = self.resize.map(|r| r.apply(width, height));
        Ok(Grid::new(
            (width, height),
            tile,
            self.spec.align,
            self.spec.scale,
            self.crossfade,
            self.shared.window,
            out,
        )?)
    }

    /// Set how much may be out at once for frames cut by `grid`, from what
    /// the machine had free when the job started.
    pub(crate) fn fit_flow(&mut self, grid: &Grid) {
        let (width, height) = (grid.plan.width, grid.plan.height);
        let window = grid
            .tiles
            .iter()
            .map(|tile| {
                let placed = grid.window.place(tile, width, height);
                f64::from(placed.width) * f64::from(placed.height)
            })
            .fold(0.0, f64::max);
        let frame = cost::FrameSize {
            pixels: f64::from(width) * f64::from(height),
            outputs: f64::from(grid.out_size.0) * f64::from(grid.out_size.1),
            window,
            blended: !grid.whole,
        };
        let planning = &self.planning;
        let mut flow = cost::flow(
            &planning.device,
            &planning.model,
            frame,
            self.concurrency,
            self.depth,
            &planning.free,
        );
        if planning.fixed_concurrency {
            // What the caller asked for runs, short of memory or not.
            flow.tiles = flow.tiles.max(self.concurrency);
        }
        if flow != self.flow {
            tracing::debug!(
                width,
                height,
                tile = self.tile,
                frames = flow.frames,
                tiles = flow.tiles,
                "frames and tiles out at once"
            );
        }
        self.flow = flow;
        self.shared.keep_outputs(flow.tiles.max(1));
    }

    /// The first frame whose running attempt failed.
    fn first_failed(&self) -> Option<usize> {
        self.frames.iter().position(|f| f.error.is_some())
    }

    /// Skip the queued tiles of frame `first` and every later frame.
    fn abort_from(&self, first: usize) {
        for frame in self.frames.iter().skip(first) {
            if let Some(attempt) = &frame.attempt {
                attempt.abort.store(true, Ordering::Release);
            }
        }
    }

    /// An attempt failed and all its tiles have answered: stop it and every
    /// later frame, let the earlier frames finish with their own tiles (one
    /// of them may fail too, which moves the restart to it), then recover
    /// and start again from the first failed frame, or fail.
    fn settle(&mut self) -> Result<(), FastError> {
        let Some(mut first) = self.first_failed() else {
            return Ok(());
        };
        self.abort_from(first);
        while self.frames.iter().any(|f| f.outstanding > 0) {
            let done = match self.pool.recv() {
                Ok(done) => done,
                Err(e) => return self.fail(e),
            };
            self.take(done);
            if let Some(earlier) = self.first_failed().filter(|&i| i < first) {
                first = earlier;
                self.abort_from(first);
            }
        }
        debug_assert!(
            self.frames.iter().take(first).all(|f| f.packed.is_some()),
            "a frame before the first failed one did not finish"
        );
        // The worst failure decides; on a tie, the earlier frame's.
        let mut worst: Option<(usize, FastError)> = None;
        for (index, frame) in self.frames.iter_mut().enumerate().skip(first) {
            if let Some(e) = frame.error.take() {
                worst = Some(match worst {
                    Some((at, w)) if w.severity() >= e.severity() => (at, w),
                    _ => (index, e),
                });
            }
        }
        let Some((at, error)) = worst else {
            return self.restart_from(first);
        };
        let (width, height) = (self.frames[at].input.width, self.frames[at].input.height);
        let recovered = if self.shared.cancelled() {
            Err(FastError::Cancelled)
        } else {
            match error.severity() {
                Failure::OutOfMemory => self.shrink_after_oom(width, height),
                Failure::DeviceLost if self.stats.device_losses == 0 => {
                    self.restart_device(width, height)
                }
                Failure::DeviceLost => Err(FastError::DeviceLost {
                    device: self.device.clone(),
                    tile: self.tile,
                }),
                Failure::Cancelled | Failure::Other | Failure::Bug => Err(error),
            }
        };
        match recovered {
            Ok(()) => self.restart_from(first),
            Err(e) => self.fail(e),
        }
    }

    /// Start the frames again from `first`, finished or not, so that the
    /// tiles change at one frame and stay changed (a later frame may have
    /// finished with the old tiles before the failure came to light).
    fn restart_from(&mut self, first: usize) -> Result<(), FastError> {
        for index in first..self.frames.len() {
            let frame = &mut self.frames[index];
            debug_assert_eq!(frame.outstanding, 0, "a frame restarted with tiles out");
            frame.attempt = None;
            frame.error = None;
            frame.pending.clear();
            let (packed, acc) = (frame.packed.take(), std::mem::take(&mut frame.acc));
            if let Some(out) = packed {
                self.recycle_output(out);
            }
            self.recycle_acc(acc);
        }
        if let Err(e) = self.pump() {
            return self.fail(e);
        }
        Ok(())
    }

    /// Out of memory: the next smaller tile that cuts the frame differently.
    fn shrink_after_oom(&mut self, width: u32, height: u32) -> Result<(), FastError> {
        match self.smaller_tile(width, height, 1) {
            Some(tile) => {
                tracing::warn!(
                    from = self.tile,
                    to = tile,
                    "out of memory; redoing the frames in flight with smaller tiles"
                );
                self.tile = tile;
                self.stats.memory_shrinks += 1;
                self.shared.drop_spare_outputs();
                Ok(())
            }
            None => Err(FastError::DoesNotFit {
                device: self.device.clone(),
                tile: self.tile.min(width.max(height)),
                width,
                height,
            }),
        }
    }

    /// The device was lost: recreate the Vulkan instance and the network,
    /// and step the tile down twice (a lost device counts double: it may
    /// have been a submission too long for the watchdog).
    fn restart_device(&mut self, width: u32, height: u32) -> Result<(), FastError> {
        self.stats.device_losses += 1;
        tracing::warn!(device = self.device, "the device was lost; restarting it");
        // Every tile has answered and no frame keeps an attempt (the frames
        // before the first failed one are packed, the others start again),
        // so the upscaler holds the only reference to the network, and
        // dropping it and our instance guard destroys the instance (unless
        // something else in the process still holds one).
        for frame in &mut self.frames {
            frame.attempt = None;
        }
        self.model = None;
        self.gpu = None;
        // The very weights loaded first: read, verified and blended once.
        let model = match self.gpu_index {
            Some(index) => {
                let gpu = GpuInstance::new(&GpuConfig {
                    driver: self.driver.clone(),
                })?;
                let model = UpscaleModel::from_weights(
                    Backend::Vulkan {
                        gpu: &gpu,
                        device: index,
                    },
                    &self.options,
                    &self.weights,
                )?;
                self.gpu = Some(gpu);
                model
            }
            None => UpscaleModel::from_weights(Backend::Cpu, &self.options, &self.weights)?,
        };
        self.model = Some(Arc::new(model));
        if let Some(tile) = self.smaller_tile(width, height, 2) {
            self.tile = tile;
            self.shared.drop_spare_outputs();
        }
        Ok(())
    }

    /// The tile side `steps` steps down from the current one, each step the
    /// largest side that cuts a `width × height` frame differently from the
    /// step before; `None` if not even one step is possible.
    pub(crate) fn smaller_tile(&self, width: u32, height: u32, steps: u32) -> Option<u32> {
        let align = self.spec.align;
        let mut cut = self.grid_with(width, height, self.tile).ok()?;
        // A tile larger than the frame is the frame: shrink from there.
        let mut side = self.tile.min(width.max(height));
        let mut found = None;
        for _ in 0..steps {
            loop {
                // The last rung is the smallest tile itself.
                let next = shrink(
                    TileSize {
                        width: side,
                        height: side,
                    },
                    align,
                    MIN_TILE,
                )
                .map(|t| t.width.min(t.height))
                .or((side > MIN_TILE).then_some(MIN_TILE));
                match next {
                    Some(next) if next < side => side = next,
                    _ => return found,
                }
                let Ok(grid) = self.grid_with(width, height, side) else {
                    return found;
                };
                if !grid.same_cut(&cut) {
                    cut = grid;
                    found = Some(side);
                    break;
                }
            }
        }
        found
    }
}
