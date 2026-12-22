//! Kinolift's fast tier: Real-ESRGAN-class models on ncnn, on any Vulkan
//! GPU or the CPU.
//!
//! A frame rarely fits a model in one piece, so it is cut into equal,
//! overlapping tiles ([`kinolift_plan::plan_tiles`]). Each tile is fed to the
//! model as a window of the frame the model would see whole: real
//! neighbouring pixels around it inside the frame, the model's own mirror
//! padding only at the frame's true edges. The overlaps are blended with
//! raised-cosine weights, normalised to sum to one, and accumulated in fp32
//! in tile order, so the same settings give the same bytes, whatever the
//! concurrency and however many frames are in flight.
//!
//! Tiles run on a fixed set of worker threads created with the upscaler.
//! Frames can be pipelined ([`FrameProcessor::submit`] and
//! [`FrameProcessor::receive`]): the next frame's tiles run while the last
//! one is blended and packed, so the GPU does not wait for the CPU.
//!
//! The tile size is fixed for the whole job, so every frame is cut alike. It
//! changes only to recover from a failure, and then for every later frame:
//! - out of memory: the frame is redone with the next smaller tile that cuts
//!   it differently;
//! - device lost (a driver reset or watchdog): the GPU instance and the
//!   network are recreated and the frame is redone with tiles two steps
//!   smaller, once; a second loss ends the job.
//!
//! The tile follows from the model and the device alone: the largest side
//! on a fixed ladder whose model input (the tile and its context) fits a
//! share of the GPU's memory as many times as tiles run at once, within a
//! cap on the work one tile takes. The share is half a discrete GPU's
//! memory, or a quarter of the RAM a GPU shares with the system, the tiles'
//! host buffers included. So the same machine, model and settings cut frames
//! alike on every run (a job resumed after its tiles shrank should pass the
//! tile it ended with, [`FastUpscaler::tile`], back as [`FastConfig::tile`]).
//! What the machine has free when the job starts only limits how many tiles
//! and frames are out at once, which changes the speed, never the bytes. On
//! large GPUs light models run 720p frames as one tile and 1080p frames as
//! two.
//!
//! An output size other than the model's own scale ([`FastConfig::resize`])
//! is made by resampling each tile's model output to its pixels of the
//! output frame (Lanczos-3, see [`Resampler`]) before the tiles are
//! blended; each tile's window reaches as far as its resampling reads, so a
//! tiled frame is the whole frame's model output resampled. At the model's
//! own scale no resampling code runs.
//!
//! Timing never changes the tiles. ncnn submits a tile's work to the GPU in
//! pieces (it submits and waits whenever the recorded work passes a
//! per-device threshold), so each submission stays short whatever the tile;
//! on Apple GPUs the network options ask for a larger threshold than ncnn's
//! own, which waits after almost every layer there. Tiles that keep the GPU
//! busy longer than [`SLOW_TILE`] are reported at the end with a smaller tile
//! to try.

pub mod catalog;
mod cost;
mod device;
mod faults;
mod memory;
mod pipeline;
mod pool;
pub mod request;
mod resample;
mod tiles;

pub use catalog::{
    ALIASES, Alias, CandidateStatus, Catalog, CatalogError, CatalogReport, Choice, DEFAULT_ALIAS,
    DriverCandidate, DriverError, DriverLookup, DriverSource, ModelInfo, ShadowedModel, Speed,
    alias, locate_vulkan_driver, no_vulkan_driver, vulkan_driver,
};
pub use device::{auto_device, unsuited_device};
pub use kinolift_plan::{FitBox, FrameShape, OutputSize, PlanError, SizeRequest, output_size};
pub use resample::{Resampler, Resize};

use crate::device::CpuFallback;
use crate::faults::Faults;
use crate::pipeline::{Flow, InFlight};
use crate::pool::{Pool, Shared};
use crate::tiles::{Grid, Window};
use kinolift_engine::processor::{FrameProcessor, ProcessorError};
use kinolift_media::CancelToken;
use kinolift_ncnn::{
    Backend, DeviceType, ErrorKind, GpuConfig, GpuDevice, GpuInstance, ModelSpec, ModelWeights,
    NetOptions, Precision, UpscaleModel, Vendor, VulkanDriver,
};
use kinolift_plan::{Crossfade, Ramp};
use kinolift_proto::{Finding, Severity};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

/// Device time per tile above which the job reports that a smaller tile
/// may keep the system more responsive.
pub const SLOW_TILE: Duration = Duration::from_millis(1500);

/// Smallest tile side worth running.
const MIN_TILE: u32 = 48;

/// Frames a GPU upscaler keeps in flight: one being blended and packed while
/// the next ones' tiles run.
const GPU_DEPTH: usize = 3;

/// Most tiles that run at once.
const MAX_CONCURRENCY: usize = 8;

/// Which device runs the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "index")]
pub enum DeviceChoice {
    /// A discrete or integrated GPU, the one [`auto_device`] takes (ncnn's
    /// choice, else the first discrete GPU, else the first integrated one),
    /// or the CPU when there is none. Software renderers (`lavapipe`,
    /// `llvmpipe`, `SwiftShader`) and virtual GPUs are skipped
    /// ([`unsuited_device`]): ncnn's own CPU path is faster. Ending on the
    /// CPU is reported by [`FrameProcessor::setup_findings`] as
    /// `gpu_unavailable`, the code the command line reports it under.
    #[default]
    Auto,
    /// The CPU.
    Cpu,
    /// A Vulkan device by index.
    Gpu(u32),
    /// The best Vulkan device: the GPU [`DeviceChoice::Auto`] would take,
    /// else a virtual GPU, else a software renderer. Never falls back to the
    /// CPU.
    BestGpu,
}

/// How to build a [`FastUpscaler`].
#[derive(Debug, Clone, PartialEq)]
pub struct FastConfig {
    /// The model's JSON sidecar (`.param` and `.bin` next to it).
    pub model: PathBuf,
    /// Device.
    pub device: DeviceChoice,
    /// Vulkan driver to load. [`VulkanDriver::Auto`], the default, is
    /// resolved by [`locate_vulkan_driver`] when the upscaler is built, and
    /// only when the GPU may be used: [`DeviceChoice::Cpu`] searches and
    /// loads nothing.
    pub driver: VulkanDriver,
    /// Numeric precision; `None` picks one for the device: fp16 storage
    /// with fp32 arithmetic on a GPU, fp32 on the CPU.
    pub precision: Option<Precision>,
    /// Largest tile side in source pixels; `None` picks one from the
    /// model's cost, its context and the GPU's memory, the same on every run
    /// on the same machine (see the crate documentation).
    pub tile: Option<u32>,
    /// Tiles run at the same time, 1 to 8; `None` picks: on a GPU 3, or
    /// fewer when its memory would otherwise force tiles smaller than twice
    /// the model's context, and fewer still while the memory free when the
    /// job starts would not hold them; 1 on the CPU, where ncnn already uses
    /// every core.
    pub concurrency: Option<usize>,
    /// Check the model files against the sidecar's SHA-256 before loading.
    pub verify_hashes: bool,
    /// Denoise strength for a model with a weak-denoise twin (its sidecar's
    /// `denoise` field), `0..=1`: 1 is the model as it is, 0 the twin;
    /// `None` takes the sidecar's default. A strength for a model without a
    /// twin is an error (`invalid_request`).
    pub denoise: Option<f32>,
    /// The output size, when it is not the model's own scale: each tile's
    /// model output is resampled to it (see the crate documentation). No
    /// more than twice the model's scale on either axis; past the model's
    /// scale the job reports `upscale_past_model`. `None`, or a size that is
    /// the model's scale, resamples nothing.
    pub resize: Option<Resize>,
    /// What the model was asked for by, when that was a family name such as
    /// `general` ([`ALIASES`]): the description names both.
    pub label: Option<String>,
    /// The pixel aspect ratio of the output frames, `(num, den)`, when the
    /// size was planned with one ([`OutputSize::sar`]); `None` lets the job
    /// keep the picture's display shape from the sizes alone.
    pub sar: Option<(u32, u32)>,
}

impl FastConfig {
    /// Defaults for `model`.
    pub fn new(model: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            device: DeviceChoice::Auto,
            driver: VulkanDriver::Auto,
            precision: None,
            tile: None,
            concurrency: None,
            verify_hashes: true,
            denoise: None,
            resize: None,
            label: None,
            sar: None,
        }
    }
}

/// Why the fast tier failed.
#[derive(Debug, thiserror::Error)]
pub enum FastError {
    /// ncnn failed.
    #[error(transparent)]
    Ncnn(#[from] kinolift_ncnn::Error),
    /// A GPU was asked for, and Kinolift's search for
    /// [`VulkanDriver::Auto`] found no driver it can use.
    #[error(transparent)]
    Driver(#[from] DriverError),
    /// The frame or settings cannot be tiled.
    #[error("cannot tile the frame: {0}")]
    Plan(#[from] kinolift_plan::PlanError),
    /// The model does not fit in memory even with the smallest tile that
    /// still cuts the frame differently.
    #[error("{}", does_not_fit(.device, *.tile, *.width, *.height))]
    DoesNotFit {
        /// The device.
        device: String,
        /// The last tile side tried.
        tile: u32,
        /// Width of the frame that did not fit.
        width: u32,
        /// Height of the frame that did not fit.
        height: u32,
    },
    /// The device was lost a second time after being restarted.
    #[error(
        "{device} was lost twice (a driver reset or watchdog), the second time with {tile}×{tile} tiles"
    )]
    DeviceLost {
        /// The device.
        device: String,
        /// The tile side in use when it was lost again.
        tile: u32,
    },
    /// A frame of the wrong size arrived.
    #[error("expected {expected} bytes for a {width}×{height} frame, got {got}")]
    FrameSize {
        /// Frame width.
        width: u32,
        /// Frame height.
        height: u32,
        /// Bytes expected.
        expected: usize,
        /// Bytes received.
        got: usize,
    },
    /// A setting or frame the fast tier cannot work with.
    #[error("{0}")]
    Invalid(String),
    /// A worker thread panicked.
    #[error("a tile worker panicked")]
    Panicked,
    /// The worker threads could not be started.
    #[error("cannot start the tile workers: {0}")]
    Workers(#[source] std::io::Error),
    /// The job was cancelled.
    #[error("cancelled")]
    Cancelled,
    /// The upscaler was driven out of order (frames received before they
    /// were submitted, or more submitted than it holds).
    #[error("{0}")]
    Pipeline(&'static str),
}

fn does_not_fit(device: &str, tile: u32, width: u32, height: u32) -> String {
    if tile >= width.max(height) {
        format!(
            "the model does not fit in {device}'s memory, even for a {width}×{height} frame in one piece"
        )
    } else {
        format!(
            "the model does not fit in {device}'s memory, even cutting {width}×{height} frames into {tile}×{tile} tiles"
        )
    }
}

impl FastError {
    /// Stable code, as the engine's recovery acts on it.
    pub fn code(&self) -> &'static str {
        match self {
            FastError::Ncnn(e) => match e.kind() {
                ErrorKind::OutOfMemory => "out_of_memory",
                ErrorKind::DeviceLost => "device_lost",
                ErrorKind::BadModel => "bad_model",
                ErrorKind::VulkanUnavailable => "vulkan_unavailable",
                ErrorKind::InvalidRequest => "invalid_request",
                ErrorKind::Io => "io_error",
                _ => "inference_failed",
            },
            FastError::Driver(e) => e.code(),
            FastError::Plan(_) | FastError::FrameSize { .. } | FastError::Invalid(_) => {
                "invalid_request"
            }
            FastError::DoesNotFit { .. } => "does_not_fit",
            FastError::DeviceLost { .. } => "device_lost",
            FastError::Panicked | FastError::Workers(_) | FastError::Pipeline(_) => {
                "internal_error"
            }
            FastError::Cancelled => "cancelled",
        }
    }

    /// How bad the failure is, when several tiles fail at once: the worst
    /// decides what happens to the frame.
    fn severity(&self) -> Failure {
        match self {
            FastError::Ncnn(e) if e.kind() == ErrorKind::OutOfMemory => Failure::OutOfMemory,
            FastError::Cancelled => Failure::Cancelled,
            FastError::Ncnn(e) if e.kind() == ErrorKind::DeviceLost => Failure::DeviceLost,
            FastError::DeviceLost { .. } => Failure::DeviceLost,
            FastError::Panicked | FastError::Workers(_) | FastError::Pipeline(_) => Failure::Bug,
            _ => Failure::Other,
        }
    }
}

impl From<FastError> for ProcessorError {
    fn from(e: FastError) -> Self {
        let error = ProcessorError::new(e.code(), e.to_string());
        match &e {
            // What was searched, and what to do about that, is known here.
            FastError::Driver(driver) => error.with_hint(driver.hint()),
            _ => error,
        }
    }
}

/// Failure classes, least severe first. A lost device outranks the other
/// errors because it usually causes them (tiles that were running on it fail
/// in all sorts of ways).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Failure {
    /// Retry with smaller tiles.
    OutOfMemory,
    /// Stop.
    Cancelled,
    /// Stop with the error.
    Other,
    /// Restart the device, once.
    DeviceLost,
    /// Stop: a bug.
    Bug,
}

/// The worse of two failures; on a tie, the first.
fn worse(first: Option<FastError>, second: FastError) -> FastError {
    match first {
        Some(first) if first.severity() >= second.severity() => first,
        _ => second,
    }
}

/// Running totals, for logs and the job report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FastStats {
    /// Frames upscaled.
    pub frames: u64,
    /// Tiles run for those frames.
    pub tiles: u64,
    /// Wall time inside the model, summed over tiles (tiles running side
    /// by side each count in full).
    pub model_time: Duration,
    /// Device time the tiles used: their wall time shared out among the
    /// tiles running at the same moment.
    pub model_work: Duration,
    /// The most device time a single tile used.
    pub slowest_tile: Duration,
    /// Tiles whose device time exceeded [`SLOW_TILE`].
    pub slow_tiles: u64,
    /// Times the tile shrank after running out of memory.
    pub memory_shrinks: u32,
    /// Times the device was lost and restarted.
    pub device_losses: u32,
    /// Output samples the model pushed outside `0..=1` (clamped).
    pub clamped: u64,
    /// Wall time spent resampling tiles to the output size, summed over
    /// tiles (tiles resampled side by side each count in full).
    pub resample_time: Duration,
}

impl FastStats {
    fn add(&mut self, other: &FastStats) {
        self.frames += other.frames;
        self.tiles += other.tiles;
        self.model_time += other.model_time;
        self.model_work += other.model_work;
        self.slowest_tile = self.slowest_tile.max(other.slowest_tile);
        self.slow_tiles += other.slow_tiles;
        self.memory_shrinks += other.memory_shrinks;
        self.device_losses += other.device_losses;
        self.clamped += other.clamped;
        self.resample_time += other.resample_time;
    }
}

/// Upscales frames with one model on one device.
#[derive(Debug)]
pub struct FastUpscaler {
    // Declared first so it is dropped first: the workers stop before the
    // network goes.
    pool: Pool,
    shared: Arc<Shared>,
    model: Option<Arc<UpscaleModel>>,
    /// Our hold on the Vulkan instance, when on a GPU.
    gpu: Option<GpuInstance>,
    /// The Vulkan device index, when on a GPU.
    gpu_index: Option<u32>,
    // What was loaded, to load it again after a device loss (on a GPU, the
    // driver as `load` resolved it).
    weights: ModelWeights,
    options: NetOptions,
    driver: VulkanDriver,
    /// The model's spec as written (with its padding).
    spec: ModelSpec,
    /// The output size, when it is not the model's scale.
    resize: Option<Resize>,
    /// The family name the model was asked for by.
    label: Option<String>,
    /// The output's pixel aspect ratio, when the caller planned one.
    sar: Option<(u32, u32)>,
    device: String,
    tile: u32,
    concurrency: usize,
    depth: usize,
    /// What the tiles and the flow are planned from.
    planning: Planning,
    /// How much may be out at once for the frames of the current grid.
    flow: Flow,
    /// The most that was out at once.
    #[cfg(test)]
    most_out: Flow,
    crossfade: Crossfade,
    /// The grid of the last frame size seen.
    grid: Option<Arc<Grid>>,
    /// Frames submitted and not yet received, oldest first.
    frames: VecDeque<InFlight>,
    next_frame: u64,
    /// Recycled buffers: frame copies for [`FastUpscaler::upscale`],
    /// accumulators and packed outputs.
    spare_input: Vec<u8>,
    spare_accs: Vec<Vec<f32>>,
    spare_outputs: Vec<Vec<u8>>,
    setup: Vec<Finding>,
    stats: FastStats,
    /// What makes this upscaler's frames what they are
    /// ([`FrameProcessor::identity`]).
    identity: String,
}

/// What makes the frames of a model what they are: its name and scale, a
/// digest of the network and of the weights as loaded (after blending with
/// the weak-denoise twin, so the denoise strength is part of it), of every
/// sidecar setting that changes the picture, and of the size the frames
/// are resampled to (`resize`, `None` at the model's own scale). Not the
/// device, the tile size, the precision or how many tiles run at once,
/// which change how the frames are computed, not what they show: a job
/// stopped on a GPU may be finished on the CPU.
fn model_identity(weights: &ModelWeights, resize: Option<Resize>) -> String {
    let spec = &weights.spec;
    let settings = format!(
        "param {}\nweights {}\nscale {}\nchannels {:?}\ninput {:?}\noutput {:?}\nalign {}\npad {}\ncontext {:?}\nresize {:?}\n",
        kinolift_ncnn::spec::sha256_hex(weights.param.as_bytes()),
        kinolift_ncnn::spec::sha256_hex(&weights.weights),
        spec.scale,
        spec.channel_order,
        spec.input_range,
        spec.output_range,
        spec.align,
        spec.pad,
        spec.context,
        resize.map(|r| (r.from, r.to)),
    );
    let digest = kinolift_ncnn::spec::sha256_hex(settings.as_bytes());
    let denoise = weights
        .denoise
        .map(|d| format!(", denoise {d}"))
        .unwrap_or_default();
    let resized = resize
        .map(|r| format!(" to {}×{}", r.to.0, r.to.1))
        .unwrap_or_default();
    format!(
        "{} ×{}{resized}{denoise} (model {})",
        spec.name,
        spec.scale,
        digest.get(..16).unwrap_or(&digest)
    )
}

/// What loading the model on its device produced.
struct Loaded {
    model: UpscaleModel,
    gpu: Option<(GpuInstance, u32)>,
    /// The driver the GPU was set up with (unused on the CPU).
    driver: VulkanDriver,
    device: String,
    /// The GPU's memory, when on a GPU.
    memory: Option<GpuMemory>,
    options: NetOptions,
    fallback: Option<CpuFallback>,
}

/// A GPU's memory, as the plan needs it.
#[derive(Debug, Clone, Copy)]
struct GpuMemory {
    /// The GPU works in the machine's RAM.
    unified: bool,
    /// Its largest device-local heap in MiB: with unified memory, the RAM
    /// it shares.
    heap_mb: u64,
    /// What the driver says the GPU has free now, in MiB: ncnn's heap
    /// budget (on Apple GPUs, Metal's recommended working set).
    budget_mb: Option<u32>,
}

/// What the tiles and the flow are planned from.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Planning {
    /// The device, with its memory as its hardware fixes it.
    pub device: cost::Device,
    /// The model.
    pub model: cost::Model,
    /// What the machine had free when the job started.
    pub free: cost::Free,
    /// The caller fixed how many tiles run at once.
    pub fixed_concurrency: bool,
}

impl FastUpscaler {
    /// Load the model onto the chosen device.
    ///
    /// # Errors
    ///
    /// Model, driver or device problems. With [`DeviceChoice::Auto`], a
    /// machine without a usable GPU (no driver [`locate_vulkan_driver`] can
    /// use, no Vulkan instance or no hardware device) falls back to the CPU
    /// instead and says so in [`FrameProcessor::setup_findings`]; a GPU that
    /// cannot load the model is an error, so that the engine's recovery
    /// decides.
    pub fn new(config: &FastConfig) -> Result<Self, FastError> {
        Self::with_driver_search(config, &locate_vulkan_driver)
    }

    /// [`Self::new`] with the search that resolves [`VulkanDriver::Auto`]
    /// injected, for tests.
    fn with_driver_search(config: &FastConfig, locate: &Locate) -> Result<Self, FastError> {
        let files = ModelSpec::load(&config.model).map_err(kinolift_ncnn::Error::from)?;
        // Each file is read once, checked, and blended with the model's
        // weak-denoise twin if it has one; a lost device reloads these bytes.
        let weights = ModelWeights::read(&files, config.denoise, config.verify_hashes)?;
        let cost = cost::per_input_pixel(&weights.param).unwrap_or(cost::Cost::UNKNOWN);
        let faults = Faults::from_env().map_err(FastError::Invalid)?;
        let resize = resampling(config.resize, files.spec.scale)?;

        let loaded = load(config, &weights, locate)?;
        let on_gpu = loaded.gpu.is_some();
        let spec = loaded.model.spec().clone();
        let ram = memory::Ram::now();
        let mut planning = plan_from(&loaded, &spec, cost, ram, config.concurrency.is_some());
        if let Some(r) = &resize {
            plan_resampling(&mut planning.model, r);
        }
        let (tile, concurrency) = cost::plan(
            &planning.device,
            &planning.model,
            config.tile,
            config.concurrency.map(|n| n.clamp(1, MAX_CONCURRENCY)),
        );
        let tile = tile.max(MIN_TILE);
        let concurrency = concurrency.clamp(1, MAX_CONCURRENCY);
        let depth = if on_gpu { GPU_DEPTH } else { 1 };
        let shared = Arc::new(Shared::new(
            ModelSpec {
                pad: 0,
                ..spec.clone()
            },
            Window {
                context: spec.context(),
                border: spec.pad,
            },
            faults,
            resample::threads_per(1),
        ));
        let pool = Pool::new(concurrency, &shared).map_err(FastError::Workers)?;
        let mut setup: Vec<Finding> = loaded.fallback.iter().map(CpuFallback::finding).collect();
        setup.extend(memory_short(&planning, tile, &loaded.device));
        setup.extend(resize.and_then(|r| past_the_model(&r, &spec)));
        let (gpu, gpu_index) = loaded.gpu.map_or((None, None), |(g, i)| (Some(g), Some(i)));
        tracing::info!(
            device = loaded.device,
            precision = %loaded.options.precision,
            tile,
            concurrency,
            depth,
            macs_per_input_pixel = cost.macs.round(),
            largest_step = cost.elements,
            unified = planning.device.unified,
            memory_mb = planning.device.memory_mb,
            budget_mb = loaded.memory.and_then(|m| m.budget_mb),
            free_mb = (planning.free.host / 1_048_576.0).round(),
            model = %spec.name,
            denoise = loaded.model.denoise_strength(),
            resize = ?resize.map(|r| r.to),
            "fast tier ready"
        );
        Ok(Self {
            identity: model_identity(&weights, resize),
            pool,
            shared,
            model: Some(Arc::new(loaded.model)),
            gpu,
            gpu_index,
            weights,
            options: loaded.options,
            driver: loaded.driver,
            spec,
            resize,
            label: config.label.clone(),
            sar: config.sar,
            device: loaded.device,
            tile,
            concurrency,
            depth,
            planning,
            flow: Flow {
                frames: depth,
                tiles: 2 * concurrency,
            },
            #[cfg(test)]
            most_out: Flow {
                frames: 0,
                tiles: 0,
            },
            crossfade: Crossfade {
                ramp: Ramp::Cosine,
                trim: 0,
            },
            grid: None,
            frames: VecDeque::new(),
            next_frame: 0,
            spare_input: Vec::new(),
            spare_accs: Vec::new(),
            spare_outputs: Vec::new(),
            setup,
            stats: FastStats::default(),
        })
    }

    /// The model's integer scale.
    pub fn scale(&self) -> u32 {
        self.spec.scale
    }

    /// The model's name.
    pub fn model_name(&self) -> &str {
        &self.spec.name
    }

    /// The denoise strength the model's weights were blended at, when it
    /// has a weak-denoise twin.
    pub fn denoise(&self) -> Option<f32> {
        self.weights.denoise
    }

    /// The output size, when it is not the model's own scale (and the
    /// model's output is resampled to it).
    pub fn resize(&self) -> Option<Resize> {
        self.resize
    }

    /// The device, for people.
    pub fn device(&self) -> &str {
        &self.device
    }

    /// The precision the model runs at.
    pub fn precision(&self) -> Precision {
        self.options.precision
    }

    /// The current tile side: what [`FastConfig::tile`] takes to cut frames
    /// the same way again, for instance when a job resumes.
    pub fn tile(&self) -> u32 {
        self.tile
    }

    /// Tiles that run at the same time.
    pub fn concurrency(&self) -> usize {
        self.concurrency
    }

    /// Totals so far.
    pub fn stats(&self) -> FastStats {
        self.stats
    }

    /// Upscale one packed RGB48LE frame into `out`. Frames cannot be in
    /// flight through [`FrameProcessor::submit`] at the same time.
    ///
    /// # Errors
    ///
    /// ncnn failures that recovery cannot fix, a frame of the wrong size, a
    /// model that does not fit even in the smallest tiles, or cancellation.
    pub fn upscale(
        &mut self,
        input: &[u8],
        width: u32,
        height: u32,
        out: &mut Vec<u8>,
    ) -> Result<(), FastError> {
        if !self.frames.is_empty() {
            return Err(FastError::Pipeline(
                "a frame cannot be upscaled while submitted frames are in flight",
            ));
        }
        let mut copy = std::mem::take(&mut self.spare_input);
        copy.clear();
        copy.extend_from_slice(input);
        self.submit_frame(copy, width, height)?;
        self.spare_input = self.receive_frame(out)?;
        Ok(())
    }
}

/// The search that resolves [`VulkanDriver::Auto`]: [`locate_vulkan_driver`],
/// or a stand-in in tests.
type Locate = dyn Fn() -> Result<DriverLookup, DriverError>;

/// The driver to set the GPU up with: [`VulkanDriver::Auto`] resolved by
/// `locate`, any other driver as it is. Called only when the GPU may be
/// used, since the search loads the driver it chooses.
fn gpu_driver(driver: &VulkanDriver, locate: &Locate) -> Result<VulkanDriver, DriverError> {
    match driver {
        VulkanDriver::Auto => locate().map(|found| found.driver),
        named => Ok(named.clone()),
    }
}

/// The Vulkan instance for `driver`.
fn gpu_instance(driver: &VulkanDriver) -> Result<GpuInstance, kinolift_ncnn::Error> {
    GpuInstance::new(&GpuConfig {
        driver: driver.clone(),
    })
}

/// The resampling a model of `scale` needs to make `resize`'s size: none at
/// its own scale, where no resampling code runs.
///
/// # Errors
///
/// The size is past what the model and resampling can make
/// ([`check_factors`]).
fn resampling(resize: Option<Resize>, scale: u32) -> Result<Option<Resize>, FastError> {
    let resize = resize.filter(|r| !r.is_scale(scale));
    if let Some(r) = &resize {
        check_factors(r.from, r.to, scale)?;
    }
    Ok(resize)
}

/// The output size's factor on each axis may not pass twice the model's
/// scale: past that, resampling would be most of the picture.
pub(crate) fn check_factors(from: (u32, u32), to: (u32, u32), scale: u32) -> Result<(), FastError> {
    let limit = 2 * u64::from(scale);
    let over = |from: u32, to: u32| u64::from(to) > limit * u64::from(from);
    if from.0 == 0 || from.1 == 0 || to.0 == 0 || to.1 == 0 {
        return Err(FastError::Invalid(format!(
            "cannot make {}×{} frames from {}×{} ones",
            to.0, to.1, from.0, from.1
        )));
    }
    if over(from.0, to.0) || over(from.1, to.1) {
        return Err(FastError::Invalid(format!(
            "{}×{} from {}×{} is more than twice the model's own ×{scale}; choose a model with a \
             larger scale or a smaller output size",
            to.0, to.1, from.0, from.1
        )));
    }
    Ok(())
}

/// What resampling adds to a tile: the frame pixels past it that its
/// resampling reads, and the resampled output it holds.
fn plan_resampling(model: &mut cost::Model, resize: &Resize) {
    model.context += resampling_context(resize, model.scale);
    model.resampled = Some(
        f64::from(resize.to.0) * f64::from(resize.to.1)
            / (f64::from(resize.from.0.max(1)) * f64::from(resize.from.1.max(1))),
    );
}

/// Frame pixels past a tile that its resampling reads, at most: what the
/// plan adds to the model's context to size tiles. (Each frame size's grid
/// works out exactly what its tiles read.)
fn resampling_context(resize: &Resize, scale: u32) -> u32 {
    let ratio = |from: u32, to: u32| f64::from(scale) * f64::from(from) / f64::from(to.max(1));
    let r = ratio(resize.from.0, resize.to.0).max(ratio(resize.from.1, resize.to.1));
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a few pixels"
    )]
    let reach = (3.0 * r.max(1.0) / f64::from(scale)).ceil() as u32;
    reach + 1
}

/// A notice when the output is larger than the model makes on either axis:
/// the rest is resampling, which adds no detail.
fn past_the_model(resize: &Resize, spec: &ModelSpec) -> Option<Finding> {
    let s = u64::from(spec.scale);
    let (from, to) = (resize.from, resize.to);
    let past = u64::from(to.0) > s * u64::from(from.0) || u64::from(to.1) > s * u64::from(from.1);
    past.then(|| Finding {
        code: "upscale_past_model".into(),
        severity: Severity::Notice,
        message: format!(
            "{} makes ×{s} ({}×{}); the rest of the way to {}×{} is resampling, which adds no \
             detail. A model with a larger scale makes all of it.",
            spec.name,
            u64::from(from.0) * s,
            u64::from(from.1) * s,
            to.0,
            to.1
        ),
    })
}

/// Load the model on the device `config` asks for.
fn load(config: &FastConfig, weights: &ModelWeights, locate: &Locate) -> Result<Loaded, FastError> {
    let mut fallback = None;
    let mut driver = config.driver.clone();
    let chosen = match config.device {
        DeviceChoice::Cpu => None,
        DeviceChoice::Gpu(index) => {
            driver = gpu_driver(&config.driver, locate)?;
            Some((gpu_instance(&driver)?, index))
        }
        DeviceChoice::BestGpu => {
            driver = gpu_driver(&config.driver, locate)?;
            let gpu = gpu_instance(&driver)?;
            let index = best_device(&gpu, true).ok_or(kinolift_ncnn::Error::NoVulkanDevice)?;
            Some((gpu, index))
        }
        DeviceChoice::Auto => match gpu_driver(&config.driver, locate) {
            Err(e) => {
                fallback = Some(CpuFallback::NoVulkan(e.to_string()));
                None
            }
            Ok(found) => {
                driver = found;
                match gpu_instance(&driver) {
                    Ok(gpu) => {
                        let index = best_device(&gpu, false);
                        if index.is_none() {
                            let unsuited = gpu
                                .devices()
                                .into_iter()
                                .map(|d| {
                                    let what = device::unsuited_device(d.device_type)
                                        .unwrap_or("not usable for models");
                                    (d.index, d.name, what)
                                })
                                .collect();
                            fallback = Some(CpuFallback::Unsuited(unsuited));
                        }
                        index.map(|index| (gpu, index))
                    }
                    Err(e) if e.kind() == ErrorKind::VulkanUnavailable => {
                        fallback = Some(CpuFallback::NoVulkan(e.to_string()));
                        None
                    }
                    Err(e) => return Err(e.into()),
                }
            }
        },
    };
    if let Some((gpu, index)) = chosen {
        let info = gpu.device(index)?;
        let options = net_options(config.precision, Some(info.vendor));
        let backend = Backend::Vulkan {
            gpu: &gpu,
            device: index,
        };
        // A GPU that cannot load the model is an error even under Auto: the
        // engine's recovery decides what happens next, and says so.
        let model = if faults::gpu_load_fails() {
            Err(kinolift_ncnn::Error::OutOfMemory {
                context: "an injected fault",
            })
        } else {
            UpscaleModel::from_weights(backend, &options, weights)
        }?;
        let memory = GpuMemory {
            unified: info.device_type != DeviceType::Discrete,
            heap_mb: info.device_local_heap_mb,
            budget_mb: gpu.heap_budget_mb(index).ok(),
        };
        return Ok(Loaded {
            model,
            device: gpu_name(&info),
            gpu: Some((gpu, index)),
            driver,
            memory: Some(memory),
            options,
            fallback: None,
        });
    }
    let options = net_options(config.precision, None);
    let model = UpscaleModel::from_weights(Backend::Cpu, &options, weights)?;
    if let Some(reason) = &fallback {
        tracing::warn!(?reason, "the fast tier runs on the CPU");
    }
    Ok(Loaded {
        model,
        gpu: None,
        driver,
        device: "CPU".into(),
        memory: None,
        options,
        fallback,
    })
}

/// What to plan from: the model, the device's memory as its hardware fixes
/// it (with unified memory no more than the RAM), and what the machine has
/// free now.
fn plan_from(
    loaded: &Loaded,
    spec: &ModelSpec,
    cost: cost::Cost,
    ram: Option<memory::Ram>,
    fixed_concurrency: bool,
) -> Planning {
    const MIB: u64 = 1 << 20;
    let unified = loaded.memory.is_none_or(|m| m.unified);
    let memory_mb = loaded.memory.map(|m| {
        let heap = m.heap_mb;
        match ram {
            Some(ram) if m.unified && heap > 0 => heap.min(ram.total / MIB),
            Some(ram) if m.unified => ram.total / MIB,
            _ => heap,
        }
    });
    let device = cost::Device {
        on_gpu: loaded.gpu.is_some(),
        unified,
        memory_mb,
        // What the network really stores: ncnn turns fp16 storage off on a
        // GPU without it, and keeps fp32 blobs on the CPU whatever was asked.
        element_bytes: f64::from(loaded.model.net().element_bytes()),
    };
    let free = match (ram, loaded.memory) {
        (None, None) => cost::Free::UNKNOWN,
        (ram, memory) => cost::Free::new(
            ram.map(|r| r.available),
            unified,
            memory.and_then(|m| m.budget_mb),
        ),
    };
    Planning {
        device,
        model: cost::Model {
            cost,
            scale: spec.scale,
            context: spec.context(),
            resampled: None,
        },
        free,
        fixed_concurrency,
    }
}

/// A warning when the GPU shares the machine's memory and not even one tile
/// fits what was free when the job started: the system will swap.
fn memory_short(planning: &Planning, tile: u32, device: &str) -> Option<Finding> {
    let (d, m) = (&planning.device, &planning.model);
    if !(d.on_gpu && d.unified) {
        return None;
    }
    let need = cost::host_bytes(d, m, tile);
    let free = planning.free.host;
    if need <= free {
        return None;
    }
    let gb = |bytes: f64| bytes / f64::from(1u32 << 30);
    let smaller = cost::tile_within(d, m, free)
        .filter(|&t| t < tile)
        .map_or_else(String::new, |t| {
            format!(", or smaller tiles, for example --tile {t}")
        });
    Some(Finding {
        code: "memory_short".into(),
        severity: Severity::Warning,
        message: format!(
            "{device} shares the computer's memory, and only {:.1} GB of it was free for this \
             job when it started, while one {tile}×{tile} tile of this model takes about \
             {:.1} GB: the system may swap and slow down. Close other programs, or choose a \
             lighter model{smaller}.",
            gb(free),
            gb(need)
        ),
    })
}

/// The device [`DeviceChoice::Auto`] (or, with `any`,
/// [`DeviceChoice::BestGpu`]) runs on.
fn best_device(gpu: &GpuInstance, any: bool) -> Option<u32> {
    let devices: Vec<_> = gpu
        .devices()
        .iter()
        .map(|d| (d.index, d.device_type))
        .collect();
    let preferred = Some(gpu.default_device_index());
    if any {
        device::best_gpu_device(&devices, preferred)
    } else {
        device::auto_device(&devices, preferred)
    }
}

fn gpu_name(info: &GpuDevice) -> String {
    format!("Vulkan: {} ({})", info.name, info.driver_name)
}

/// ncnn options for a model on a GPU from `gpu` (or on the CPU).
fn net_options(precision: Option<Precision>, gpu: Option<Vendor>) -> NetOptions {
    NetOptions {
        precision: device::resolve_precision(precision, gpu.is_some()),
        pending_dispatch_threshold: gpu.and_then(device::pending_dispatch_threshold),
        ..NetOptions::default()
    }
}

impl Drop for FastUpscaler {
    fn drop(&mut self) {
        // Skip every queued tile so that the workers stop after the tiles
        // they are running.
        self.abandon_all();
    }
}

impl FrameProcessor for FastUpscaler {
    fn describe(&self) -> String {
        let resized = self
            .resize
            .map_or_else(String::new, |r| format!(" resampled to {}", factor_text(r)));
        let denoise = self.denoise().map(|d| format!("denoise {d}"));
        let name = match (&self.label, denoise) {
            (Some(label), Some(d)) => format!("{label} ({}, {d})", self.model_name()),
            (Some(label), None) => format!("{label} ({})", self.model_name()),
            (None, Some(d)) => format!("{} ({d})", self.model_name()),
            (None, None) => self.model_name().to_string(),
        };
        format!(
            "{name} ×{}{resized} ({}, tile {}) on {}",
            self.scale(),
            self.precision(),
            self.tile,
            self.device
        )
    }

    fn identity(&self) -> String {
        self.identity.clone()
    }

    fn output_sar(&self) -> Option<(u32, u32)> {
        self.sar
    }

    fn output_size(&self, width: u32, height: u32) -> (u32, u32) {
        match &self.resize {
            Some(r) => r.apply(width, height),
            None => (
                width.saturating_mul(self.scale()),
                height.saturating_mul(self.scale()),
            ),
        }
    }

    fn process(
        &mut self,
        input: &[u8],
        width: u32,
        height: u32,
        output: &mut Vec<u8>,
    ) -> Result<(), ProcessorError> {
        Ok(self.upscale(input, width, height, output)?)
    }

    fn depth(&self) -> usize {
        self.depth
    }

    fn submit(&mut self, input: Vec<u8>, width: u32, height: u32) -> Result<(), ProcessorError> {
        Ok(self.submit_frame(input, width, height)?)
    }

    fn receive(&mut self, output: &mut Vec<u8>) -> Result<Vec<u8>, ProcessorError> {
        Ok(self.receive_frame(output)?)
    }

    fn setup_findings(&mut self) -> Vec<Finding> {
        std::mem::take(&mut self.setup)
    }

    fn bind_cancel(&mut self, cancel: CancelToken) {
        *self
            .shared
            .cancel
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(cancel);
    }

    fn finish(&mut self) -> Vec<Finding> {
        let tile = self.tile;
        let device = &self.device;
        let mut findings = Vec::new();
        if self.stats.memory_shrinks > 0 {
            let same = if self.precision() == Precision::Fp32 {
                "the same"
            } else {
                "practically the same"
            };
            findings.push(Finding {
                code: "tiles_shrank_memory".into(),
                severity: Severity::Notice,
                message: format!(
                    "{device} ran out of memory, so Kinolift redid the frames from then on with \
                     {tile}×{tile} tiles. The picture is {same}, only slower."
                ),
            });
        }
        if self.stats.device_losses > 0 {
            findings.push(Finding {
                code: "device_restarted".into(),
                severity: Severity::Warning,
                message: format!(
                    "{device} stopped responding (a driver reset or watchdog); Kinolift restarted \
                     it and redid the frames from then on with {tile}×{tile} tiles. If this \
                     happens again the job stops: update the graphics driver, or use a smaller \
                     --tile or --device cpu."
                ),
            });
        }
        if self.gpu_index.is_some() && self.stats.slow_tiles > 0 {
            findings.push(Finding {
                code: "tiles_slow".into(),
                severity: Severity::Notice,
                message: format!(
                    "{} tiles each kept {device} busy for over {:.1} s (the slowest {:.1} s). \
                     Kinolift keeps one tile size for the whole job so every frame is cut \
                     alike; if the display stutters or the graphics driver resets during jobs \
                     like this, use smaller tiles, for example --tile {}.",
                    self.stats.slow_tiles,
                    SLOW_TILE.as_secs_f64(),
                    self.stats.slowest_tile.as_secs_f64(),
                    self.calmer_tile()
                ),
            });
        }
        findings
    }
}

/// A resize for people: `×2` when both axes scale alike by a whole number,
/// else the output size.
fn factor_text(resize: Resize) -> String {
    let (from, to) = (resize.from, resize.to);
    let whole = (1..=64).find(|&n| {
        u64::from(to.0) == u64::from(from.0) * n && u64::from(to.1) == u64::from(from.1) * n
    });
    whole.map_or_else(|| format!("{}×{}", to.0, to.1), |n| format!("×{n}"))
}

impl FastUpscaler {
    /// A tile side whose slowest tile would take about half of
    /// [`SLOW_TILE`], assuming device time grows with the model input's
    /// area (the tile plus its context on both sides).
    fn calmer_tile(&self) -> u32 {
        let context = f64::from(2 * self.shared.window.context);
        let input = f64::from(self.tile) + context;
        let slowest = self.stats.slowest_tile.as_secs_f64().max(1e-9);
        let ratio = (SLOW_TILE.as_secs_f64() / 2.0 / slowest).min(1.0);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a positive side well inside u32"
        )]
        let side = (input * ratio.sqrt() - context).max(0.0) as u32;
        side.clamp(MIN_TILE, self.tile)
    }
}

#[cfg(feature = "fault-injection")]
impl FastUpscaler {
    /// Replace the faults waiting to be injected with `rules`, written as
    /// for `KL_FAULT`; for tests of recovery on real devices.
    ///
    /// # Errors
    ///
    /// A rule that does not parse.
    #[doc(hidden)]
    pub fn inject_faults(&self, rules: &str) -> Result<(), String> {
        self.shared.faults.set(faults::parse(rules)?);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
