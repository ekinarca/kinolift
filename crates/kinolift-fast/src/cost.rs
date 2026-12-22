//! What a model costs per pixel, read from its ncnn network description;
//! what its tiles and frames hold in memory; and the tile side, tiles at
//! once and frames at once that follow on a device.
//!
//! The tile side decides the output's bytes (the grid, and so the blend,
//! follow from it), so it comes only from what stays the same from one run
//! to the next on a machine: the model, the precision and the GPU's memory
//! as its hardware fixes it. What the machine has free when a job starts
//! only lowers how much is out at once, which changes the speed but never
//! the bytes.

use crate::MIN_TILE;
use crate::pipeline::Flow;
use std::collections::HashMap;

/// Multiply-accumulates per output pixel above which a model counts as
/// heavy, which on the CPU means smaller tiles. The compact SRVGG models
/// measure 38.7 K (`realesr-animevideov3-x4`), 75.6 K
/// (`realesr-general-x4v3`) and 154.8 K (`realesr-animevideov3-x2`, a ×4
/// network scaled down by half), the RRDB models 356.7 K
/// (`realesrgan-x4plus-anime`) and 1.12 M (`realesrgan-x4plus`).
pub(crate) const HEAVY_MACS: f64 = 250_000.0;

/// What a network costs per pixel of its input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Cost {
    /// Multiply-accumulates.
    pub macs: f64,
    /// Elements of the network's largest step: one layer's inputs and
    /// outputs together. The bundled models measure 144 (SRVGG, whose
    /// largest step adds two images at four times the input's resolution)
    /// and 2048 (RRDB, whose last convolutions run there with 64 channels).
    pub elements: f64,
}

impl Cost {
    /// The cost assumed for a network whose description cannot be read: an
    /// RRDB ×4, the heaviest kind the fast tier runs.
    pub(crate) const UNKNOWN: Cost = Cost {
        macs: 18_000_000.0,
        elements: 2048.0,
    };
}

/// What a blob holds per input pixel.
#[derive(Debug, Clone, Copy)]
struct Blob {
    /// Positions (its resolution relative to the input's).
    area: f64,
    channels: f64,
}

impl Blob {
    fn elements(self) -> f64 {
        self.area * self.channels
    }
}

/// A count as a float (counts here are far below 2^32).
fn count(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// What the network costs per input pixel.
///
/// Every convolution costs its `weight_data_size` (param 6) at each position
/// it computes; positions are counted per input pixel by following the
/// resolution through the graph (interpolation scales, pixel shuffles,
/// strides). Other layers cost nothing here: convolutions dominate every
/// upscaling network. Channels are followed alongside, for the size of each
/// layer's inputs and outputs. `None` when the text is not an ncnn network
/// description.
pub(crate) fn per_input_pixel(param: &str) -> Option<Cost> {
    let mut lines = param.lines().map(str::trim).filter(|l| !l.is_empty());
    if lines.next()? != "7767517" {
        return None;
    }
    let layers: usize = lines.next()?.split_whitespace().next()?.parse().ok()?;
    let mut blobs: HashMap<&str, Blob> = HashMap::new();
    let (mut macs, mut elements) = (0.0, 0.0f64);
    for line in lines.take(layers) {
        let mut tokens = line.split_whitespace();
        let kind = tokens.next()?;
        let _name = tokens.next()?;
        let bottoms: usize = tokens.next()?.parse().ok()?;
        let tops: usize = tokens.next()?.parse().ok()?;
        let inputs: Vec<Blob> = (0..bottoms)
            .map(|_| {
                let name = tokens.next()?;
                Some(blobs.get(name).copied().unwrap_or(Blob {
                    area: 1.0,
                    channels: 3.0,
                }))
            })
            .collect::<Option<_>>()?;
        let outputs: Vec<&str> = (0..tops).map(|_| tokens.next()).collect::<Option<_>>()?;
        let params = Params::parse(tokens);
        let (output, layer_macs) = layer(kind, &inputs, &params, tops);
        macs += layer_macs;
        // A split hands its input on without copying it.
        let step = inputs.iter().map(|b| b.elements()).sum::<f64>()
            + if kind == "Split" {
                0.0
            } else {
                output.elements() * count(outputs.len())
            };
        elements = elements.max(step);
        for blob in outputs {
            blobs.insert(blob, output);
        }
    }
    Some(Cost { macs, elements })
}

/// What one layer of kind `kind` makes of `inputs`: its output blob (each
/// of its `tops` outputs alike) and the multiply-accumulates it spends.
fn layer(kind: &str, inputs: &[Blob], params: &Params, tops: usize) -> (Blob, f64) {
    let first = inputs.first().copied().unwrap_or(Blob {
        area: 1.0,
        channels: 3.0,
    });
    let num_output = params.value(0).unwrap_or(first.channels).max(1.0);
    let blob = match kind {
        "Input" => Blob {
            area: 1.0,
            channels: params.value(2).filter(|&c| c > 0.0).unwrap_or(3.0),
        },
        "Convolution" | "ConvolutionDepthWise" => {
            let area = first.area / params.stride(3, 13);
            let blob = Blob {
                area,
                channels: num_output,
            };
            return (blob, params.value(6).unwrap_or(0.0) * area);
        }
        "Deconvolution" | "DeconvolutionDepthWise" => {
            let blob = Blob {
                area: first.area * params.stride(3, 13),
                channels: num_output,
            };
            return (blob, params.value(6).unwrap_or(0.0) * first.area);
        }
        "Interp" => {
            let fixed =
                params.value(3).unwrap_or(0.0) > 0.0 || params.value(4).unwrap_or(0.0) > 0.0;
            // A fixed output size has no per-pixel meaning; upscaling
            // networks never use one.
            let factor = if fixed {
                1.0
            } else {
                params.value(1).unwrap_or(1.0) * params.value(2).unwrap_or(1.0)
            };
            Blob {
                area: first.area * factor,
                ..first
            }
        }
        "PixelShuffle" => {
            let r = params.value(0).unwrap_or(1.0).max(1.0);
            Blob {
                area: first.area * r * r,
                channels: first.channels / (r * r),
            }
        }
        "Reorg" => {
            let r = params.value(0).unwrap_or(1.0).max(1.0);
            Blob {
                area: first.area / (r * r),
                channels: first.channels * r * r,
            }
        }
        "Pooling" if params.value(4).unwrap_or(0.0) > 0.0 => Blob { area: 0.0, ..first },
        "Pooling" => Blob {
            area: first.area / params.stride(2, 12),
            ..first
        },
        "Concat" => Blob {
            area: first.area,
            channels: inputs.iter().map(|b| b.elements()).sum::<f64>()
                / first.area.max(f64::MIN_POSITIVE),
        },
        "Slice" => Blob {
            channels: first.channels / count(tops.max(1)),
            ..first
        },
        _ => first,
    };
    (blob, 0.0)
}

/// Bytes in a MiB.
const MIB: f64 = 1024.0 * 1024.0;

/// GPU memory one running tile takes, per element of the network's largest
/// step and per byte of a stored element: ncnn's blobs, the convolutions'
/// workspace and its allocator's slack. Measured through `MoltenVK` on an
/// Apple M3 Ultra from the peak memory of 1080p and 1440p frames in tiles
/// of 128 to 512 pixels: each tile at once beyond the first took 25.7 to 28.1 KB per pixel of
/// model input for `realesrgan-x4plus`, 1.6 to 1.9 KB for
/// `realesr-animevideov3-x2` and 2.6 KB for `realesr-general-x4v3`, host
/// buffers included. With this factor and [`tile_memory`]'s host buffers the
/// plan counts 29.3, 2.2 and 2.6 KB. One tile alone took a third to a half
/// more than each further one: the device's fixed costs.
const MEMORY_PER_ELEMENT: f64 = 7.0;

/// Share of a discrete GPU's memory its tiles may take: the rest is for the
/// weights, ncnn's staging buffers, the desktop and other programs.
const DISCRETE_SHARE: f64 = 0.5;

/// Share of the machine's RAM the tiles may take when the GPU works in it
/// (Apple GPUs, integrated GPUs, software renderers): the network's
/// pipelines and weights, the frames, the decoder, the encoder and every
/// other program need the rest, and running short there makes the machine
/// swap instead of failing an allocation.
const UNIFIED_SHARE: f64 = 0.25;

/// Most memory the tiles may take, in MiB, whatever the device: enough for
/// three tiles of `realesrgan-x4plus` at the side [`TILE_MACS`] allows (384
/// pixels, 21.4 GiB planned; a 1080p job peaked at 21.8 GiB on an M3
/// Ultra). Its context is so wide that those tiles ran it 30% faster than
/// tiles of 288 pixels, which take no less memory on 720p frames. Lighter
/// models are past 1500 pixels by then, where larger tiles gain them a few
/// percent at most.
const MEMORY_CAP_MB: f64 = 24_576.0;

/// Memory assumed for a GPU that reports none, in MiB: a small discrete
/// card's.
const UNKNOWN_MEMORY_MB: u64 = 4_096;

/// Share of the memory free when a job starts that the job may take, once
/// [`RESERVE_MB`] is set aside (`docs/ARCHITECTURE.md`, section 5).
const FREE_SHARE: f64 = 0.85;

/// Memory set aside for the rest of the system whatever the job needs, in
/// MiB.
const RESERVE_MB: f64 = 1_024.0;

/// Share of Metal's recommended working set (what `MoltenVK` reports as the
/// heap budget of Apple GPUs) a job may take (`docs/ARCHITECTURE.md`,
/// section 5).
const WORKING_SET_SHARE: f64 = 0.7;

/// Most multiply-accumulates one tile may take, context included: about one
/// to one and a half seconds on an Apple M3 Ultra. Light models stay below
/// it up to whole 1080p frames; `realesrgan-x4plus` reaches it at tiles of
/// about 400 pixels.
const TILE_MACS: f64 = 5e12;

/// Tiles a GPU runs at once when its memory allows: while one tile waits on
/// the GPU, the next is being recorded or read back.
pub(crate) const GPU_CONCURRENCY: usize = 3;

/// The largest default tile side: frames up to 2560 pixels a side run as one
/// tile when memory and the tile's cost allow. Measured on an Apple M3 Ultra
/// at 720p with three tiles at once and frames pipelined, one tile per frame
/// beat tiles of 1024 and 512: 13.1, 11.3 and 8.1 frames per second for
/// `realesr-animevideov3-x2`, 5.3, 5.1 and 3.5 for `realesr-general-x4v3`
/// (medians of three interleaved runs; 6.8 and 2.7 before pipelining).
pub(crate) const WHOLE_FRAME_TILE: u32 = 2560;

/// The tile sides a GPU plan picks from, smallest first: 11 to 25 % apart
/// (a third at the bottom), so that a GPU or a machine whose memory differs
/// a little, or a driver that reports it a little differently, seldom
/// changes the tile, and every side is easy to pass back with `--tile`.
const SIDES: [u32; 27] = [
    48, 64, 80, 96, 112, 128, 160, 192, 224, 256, 288, 320, 384, 448, 512, 576, 640, 768, 896,
    1024, 1152, 1280, 1536, 1792, 2048, 2304, 2560,
];

/// The largest side in [`SIDES`] no larger than `side`; the smallest when
/// none is.
fn ladder(side: f64) -> u32 {
    SIDES
        .iter()
        .rev()
        .copied()
        .find(|&s| f64::from(s) <= side)
        .unwrap_or(SIDES[0])
}

/// Where the model runs, as the plan needs it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Device {
    /// The model runs on a GPU, not on ncnn's CPU path.
    pub on_gpu: bool,
    /// The GPU works in the machine's RAM (Apple GPUs, integrated GPUs,
    /// software renderers): its tiles and the frames' buffers share one
    /// memory with every other program.
    pub unified: bool,
    /// The GPU's memory in MiB as its hardware fixes it: its largest
    /// device-local heap, and with unified memory no more than the machine's
    /// RAM. Never a live figure such as the driver's budget, which changes
    /// with what other programs hold: the tile follows from this, and the
    /// tile decides the output's bytes.
    pub memory_mb: Option<u64>,
    /// Bytes of one stored element: 2 with fp16 storage, 4 with fp32.
    pub element_bytes: f64,
}

/// The model, as the plan needs it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Model {
    /// What the network costs per input pixel.
    pub cost: Cost,
    /// The upscale factor.
    pub scale: u32,
    /// Real frame pixels shown around each tile.
    pub context: u32,
    /// Output pixels per input pixel when the model's output is resampled
    /// to another size; `None` when it is the output.
    pub resampled: Option<f64>,
}

impl Model {
    /// The pixels of the model input of a full tile of side `tile`: the tile
    /// and its context on every side.
    fn window(&self, tile: u32) -> f64 {
        (f64::from(tile) + 2.0 * f64::from(self.context)).powi(2)
    }
}

/// What a tile holds while it is out, in bytes per pixel of its model input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TileMemory {
    /// On the GPU while it runs: the network's blobs and workspace.
    pub device: f64,
    /// In host memory while it runs: its input as fp32 planes twice (the
    /// window and ncnn's copy), its output twice (ncnn's and the one
    /// handed back), and its resampled output when it is resampled.
    pub running: f64,
    /// In host memory once it has run and waits to be blended: its output,
    /// resampled when it is.
    pub waiting: f64,
}

/// What a tile of `model` holds while it is out on `device`.
pub(crate) fn tile_memory(device: &Device, model: &Model) -> TileMemory {
    // Planar fp32 RGB, per pixel.
    let plane = 3.0 * 4.0;
    let outputs = f64::from(model.scale.max(1)).powi(2);
    TileMemory {
        device: if device.on_gpu {
            MEMORY_PER_ELEMENT * model.cost.elements * device.element_bytes
        } else {
            0.0
        },
        running: plane * (2.0 * (1.0 + outputs) + model.resampled.unwrap_or(0.0)),
        waiting: plane * model.resampled.unwrap_or(outputs),
    }
}

/// The memory size a device or machine is sold with, in MiB, from what its
/// system reports: the smallest 1, 1.125, 1.25, 1.375, 1.5 or 1.75 times a
/// power of two that is at least `reported` (after 16 GiB: 18, 20, 22, 24,
/// 28 and 32 GiB). Systems report a little less than what is installed
/// (what the firmware, the kernel or the GPU driver keep), and not the same
/// amount everywhere, so the tile follows the nominal size.
fn nominal_mb(reported: u64) -> u64 {
    const EIGHTHS: [u64; 6] = [8, 9, 10, 11, 12, 14];
    // 14 × 2^60 still fits in a u64.
    (0..=60)
        .flat_map(|shift| EIGHTHS.map(|eighths| (1u64 << shift) * eighths / 8))
        .find(|&size| size >= reported)
        .unwrap_or(reported)
}

/// Memory the tiles may take, in bytes: a share of the device's memory as
/// its hardware fixes it.
fn capacity(device: &Device) -> f64 {
    let memory = device
        .memory_mb
        .filter(|&mb| mb > 0)
        .map_or(UNKNOWN_MEMORY_MB, nominal_mb);
    let memory = f64::from(u32::try_from(memory).unwrap_or(u32::MAX));
    let share = if device.unified {
        UNIFIED_SHARE
    } else {
        DISCRETE_SHARE
    };
    (memory * share).min(MEMORY_CAP_MB) * MIB
}

/// Bytes a running tile takes out of the memory [`capacity`] shares out,
/// per pixel of its model input. Tiles out are twice the tiles running
/// (see [`flow`]), so each running tile brings one waiting output along.
fn planned_bytes(device: &Device, model: &Model) -> f64 {
    let memory = tile_memory(device, model);
    if device.unified {
        memory.device + memory.running + memory.waiting
    } else {
        memory.device
    }
}

/// The largest model input side, tile and context together, that `n` tiles
/// at once allow on `device`: within the memory the tiles may take and
/// [`TILE_MACS`].
fn input_side(device: &Device, model: &Model, n: usize) -> f64 {
    let per_pixel = planned_bytes(device, model);
    let memory_side = if per_pixel > 0.0 {
        (capacity(device) / (count(n) * per_pixel)).sqrt()
    } else {
        f64::INFINITY
    };
    let compute_side = if model.cost.macs > 0.0 {
        (TILE_MACS / model.cost.macs).sqrt()
    } else {
        f64::INFINITY
    };
    memory_side.min(compute_side)
}

/// The tile side and the tiles at once a job starts with. What the caller
/// fixed is kept; the rest follows from the model and the device.
///
/// On the CPU tiles stay small and run one at a time: ncnn already spreads
/// one tile over every core. On a GPU a tile's model input is the tile plus
/// its context on every side, and its memory grows with that input's area.
/// The tile is the largest side in [`SIDES`] whose input fits a share of the
/// GPU's memory (as many times as tiles run at once) and stays within
/// [`TILE_MACS`], up to [`WHOLE_FRAME_TILE`]. The share is half a discrete
/// GPU's memory, and a quarter of the RAM a GPU shares with the system, its
/// tiles' host buffers included. Up to [`GPU_CONCURRENCY`] tiles run at
/// once, but fewer when that many would have to be smaller than twice the
/// context: by then the model's input would be more than four times the
/// tile, and three quarters of the work would go into the context.
///
/// Nothing here depends on what the machine has free at the moment, so the
/// same machine, model and settings always cut frames alike.
pub(crate) fn plan(
    device: &Device,
    model: &Model,
    tile: Option<u32>,
    concurrency: Option<usize>,
) -> (u32, usize) {
    if !device.on_gpu {
        let scale = f64::from(model.scale.max(1));
        let heavy = model.cost.macs / (scale * scale) > HEAVY_MACS;
        return (
            tile.unwrap_or(if heavy { 192 } else { 256 }),
            concurrency.unwrap_or(1),
        );
    }
    let context = 2.0 * f64::from(model.context);
    // The largest tile `n` tiles at once allow.
    let fit = |n: usize| -> u32 {
        let side = (input_side(device, model, n) - context)
            .clamp(f64::from(MIN_TILE), f64::from(WHOLE_FRAME_TILE));
        ladder(side)
    };
    match (tile, concurrency) {
        (Some(tile), Some(n)) => (tile, n),
        (None, Some(n)) => (fit(n), n),
        (Some(tile), None) => {
            let bytes = planned_bytes(device, model) * model.window(tile);
            let n = (1..=GPU_CONCURRENCY)
                .rev()
                .find(|&n| count(n) * bytes <= capacity(device))
                .unwrap_or(1);
            (tile, n)
        }
        (None, None) => {
            let floor = (2 * model.context).max(MIN_TILE).min(fit(1));
            let n = (1..=GPU_CONCURRENCY)
                .rev()
                .find(|&n| fit(n) >= floor)
                .unwrap_or(1);
            (fit(n), n)
        }
    }
}

/// What the machine has free for a job, in bytes, as the system reports it
/// when the job starts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Free {
    /// Host memory; with unified memory, the GPU's too.
    pub host: f64,
    /// A discrete GPU's memory; `None` with unified memory or when unknown.
    pub device: Option<f64>,
}

impl Free {
    /// Nothing known: nothing held back.
    pub(crate) const UNKNOWN: Self = Self {
        host: f64::INFINITY,
        device: None,
    };

    /// From `available` bytes of RAM (`None` when unknown) and, on a GPU,
    /// its live budget in MiB (ncnn's heap budget): a share of each once a
    /// reserve is set aside (`docs/ARCHITECTURE.md`, section 5). A GPU that
    /// shares the RAM takes no more than a share of its budget, which on
    /// Apple GPUs is Metal's recommended working set.
    pub(crate) fn new(available: Option<u64>, unified: bool, budget_mb: Option<u32>) -> Self {
        let share = |bytes: f64| FREE_SHARE * (bytes - RESERVE_MB * MIB).max(0.0);
        #[allow(
            clippy::cast_precision_loss,
            reason = "memory sizes are far below 2^52 bytes"
        )]
        let host = available.map_or(f64::INFINITY, |bytes| share(bytes as f64));
        let budget = budget_mb.map(|mb| f64::from(mb) * MIB);
        if unified {
            Self {
                host: budget.map_or(host, |b| host.min(WORKING_SET_SHARE * b)),
                device: None,
            }
        } else {
            Self {
                host,
                device: budget.map(share),
            }
        }
    }
}

/// Bytes one running tile of side `tile` holds outside a discrete GPU: its
/// host buffers, and with unified memory its network's memory too.
pub(crate) fn host_bytes(device: &Device, model: &Model, tile: u32) -> f64 {
    let memory = tile_memory(device, model);
    let device_part = if device.unified { memory.device } else { 0.0 };
    model.window(tile) * (memory.running + device_part)
}

/// The largest side in [`SIDES`] one running tile of which fits in `bytes`
/// outside a discrete GPU, if any does.
pub(crate) fn tile_within(device: &Device, model: &Model, bytes: f64) -> Option<u32> {
    SIDES
        .iter()
        .rev()
        .copied()
        .find(|&side| host_bytes(device, model, side) <= bytes)
}

/// A frame size as the flow needs it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrameSize {
    /// Input pixels.
    pub pixels: f64,
    /// Output pixels.
    pub outputs: f64,
    /// Pixels of the largest model input among the frame's tiles.
    pub window: f64,
    /// The frame is cut into several tiles, so it is blended in an fp32
    /// accumulator the size of its output.
    pub blended: bool,
}

/// How much may be out at once for frames of `frame`'s size: up to `depth`
/// frames started and twice `concurrency` tiles out (one waiting to be
/// blended for each one running), fewer when what the machine has free
/// would not hold them.
///
/// A started frame holds its packed output, and an accumulator when it is
/// blended; a tile out holds its model input and output, and on the GPU its
/// network's memory while it runs (and as many as are out may run at once).
/// A discrete GPU's free memory bounds the tiles out; host memory bounds the
/// frames first (the GPU stays busy with fewer frames started), then the
/// tiles. At least one of each goes out, however little is free. Neither
/// changes the output's bytes.
pub(crate) fn flow(
    device: &Device,
    model: &Model,
    frame: FrameSize,
    concurrency: usize,
    depth: usize,
    free: &Free,
) -> Flow {
    let memory = tile_memory(device, model);
    // Packed RGB48, and fp32 RGB to blend in.
    let per_frame = frame.outputs * (6.0 + if frame.blended { 12.0 } else { 0.0 });
    // The frames in flight hold their inputs whether started or not.
    let inputs = count(depth) * frame.pixels * 6.0;
    let concurrency = concurrency.max(1);
    let running = |tiles: usize| tiles.min(concurrency);
    let on_device = |tiles: usize| frame.window * count(running(tiles)) * memory.device;
    let on_host = |frames: usize, tiles: usize| {
        let (running, waiting) = (running(tiles), tiles - running(tiles));
        let mut tile_bytes = count(running) * memory.running + count(waiting) * memory.waiting;
        if device.unified {
            tile_bytes += count(running) * memory.device;
        }
        inputs + count(frames) * per_frame + frame.window * tile_bytes
    };
    let mut tiles = 2 * concurrency;
    if let Some(free) = free.device {
        while tiles > 1 && on_device(tiles) > free {
            tiles -= 1;
        }
    }
    let mut frames = depth.max(1);
    while on_host(frames, tiles) > free.host {
        if frames > 1 {
            frames -= 1;
        } else if tiles > 1 {
            tiles -= 1;
        } else {
            break;
        }
    }
    Flow { frames, tiles }
}

/// A layer's `key=value` parameters (array parameters, with negative keys,
/// are skipped).
struct Params(HashMap<i32, f64>);

impl Params {
    fn parse<'a>(tokens: impl Iterator<Item = &'a str>) -> Self {
        Self(
            tokens
                .filter_map(|t| {
                    let (key, value) = t.split_once('=')?;
                    let key: i32 = key.parse().ok()?;
                    if key < 0 {
                        return None;
                    }
                    Some((key, value.parse().ok()?))
                })
                .collect(),
        )
    }

    fn value(&self, key: i32) -> Option<f64> {
        self.0.get(&key).copied()
    }

    /// `stride_w × stride_h` from the keys ncnn uses for them; `stride_h`
    /// defaults to `stride_w`, which defaults to 1.
    fn stride(&self, w_key: i32, h_key: i32) -> f64 {
        let w = self.value(w_key).unwrap_or(1.0).max(1.0);
        let h = self.value(h_key).unwrap_or(w).max(1.0);
        w * h
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "the costs compared are sums of products of small integers, exact in f64"
)]
mod tests {
    use super::*;

    const SRVGG_X4: &str = "7767517
4 4
Input            data             0 1 data
Convolution      conv0            1 1 data c0 0=64 1=3 11=3 2=1 12=1 3=1 13=1 4=1 5=1 6=1728
Convolution      conv1            1 1 c0 c1 0=48 1=3 11=3 3=1 4=1 5=1 6=27648
PixelShuffle     up               1 1 c1 output 0=4
";

    /// The tail of an RRDB ×4: a dense block's concatenation, then two
    /// nearest ×2 steps and full-width convolutions at four times the
    /// input's resolution.
    const RRDB_TAIL: &str = "7767517
9 12
Input            data             0 1 data
Convolution      first            1 1 data f 0=64 1=3 6=1728
Split            split            1 3 f f0 f1 f2
Convolution      grow             1 1 f0 g 0=32 1=3 6=18432
Concat           cat              2 1 f1 g c
Convolution      fuse             1 1 c x 0=64 1=3 6=55296
Interp           up1              1 1 x u1 0=1 1=2.000000e+00 2=2.000000e+00
Interp           up2              1 1 u1 u2 0=1 1=2.000000e+00 2=2.000000e+00
Convolution      hr               1 1 u2 output 0=64 1=3 6=36864
";

    fn cost(param: &str) -> Cost {
        per_input_pixel(param).unwrap()
    }

    #[test]
    fn convolutions_cost_their_weights_per_position() {
        assert_eq!(cost(SRVGG_X4).macs, 1728.0 + 27648.0);
    }

    #[test]
    fn resolution_changes_scale_later_layers() {
        let param = "7767517
6 7
Input            data             0 1 data
Split            split            1 2 data a b
Convolution      down             1 1 a d 0=8 1=3 3=2 6=216
Interp           up               1 1 d u 0=1 1=4.000000e+00 2=4.000000e+00
Convolution      after            1 1 u o 0=3 1=3 6=216 -23310=2,1.0,2.0
Deconvolution    deconv           1 1 b x 0=3 1=4 3=2 13=2 6=48
";
        // down: 216 at 1/4 of the positions = 54; after: 216 at 1/4 × 16 = 4
        // positions = 864; deconv: 48 per input position = 48.
        assert_eq!(cost(param).macs, 54.0 + 864.0 + 48.0);
    }

    #[test]
    fn the_largest_step_counts_its_inputs_and_outputs() {
        // conv1 reads 64 channels and writes 48: 112. The pixel shuffle
        // moves 48 to 3 × 16 = 48 positions: 96.
        assert_eq!(cost(SRVGG_X4).elements, 112.0);
        // The concatenation reads 64 + 32 and writes 96 (192), the split
        // copies nothing, and the last convolution reads and writes 64
        // channels at 16 positions: 2048.
        let rrdb = cost(RRDB_TAIL);
        assert_eq!(rrdb.elements, 2048.0);
        assert_eq!(
            rrdb.macs,
            1728.0 + 18432.0 + 55296.0 + 36864.0 * 16.0,
            "the last convolution runs at 16 positions per input pixel"
        );
    }

    #[test]
    fn non_ncnn_text_has_no_cost() {
        assert_eq!(per_input_pixel(""), None);
        assert_eq!(per_input_pixel("{\"schema\": 1}"), None);
        assert_eq!(per_input_pixel("7767517\n1 1\nConvolution c 1"), None);
    }

    /// The bundled models, when they are there: the numbers the constants
    /// above are documented with.
    #[test]
    fn the_bundled_models_cost_what_the_docs_say() {
        // Where the live tests find the dev models; `realesr-general-x4v3`
        // comes from elsewhere and is checked only when it is there.
        let models =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party/models");
        let dev = std::env::var_os("KINOLIFT_DEV_MODELS").map_or_else(
            || models.join("realesrgan-ncnn-vulkan-20220424"),
            std::path::PathBuf::from,
        );
        let general = models.join("realesr-general-x4v3");
        let cases = [
            (&dev, "realesr-animevideov3-x2", 2.0, 154_800.0, 144.0),
            (&dev, "realesr-animevideov3-x4", 4.0, 38_700.0, 144.0),
            (&general, "realesr-general-x4v3", 4.0, 75_600.0, 144.0),
            (&dev, "realesrgan-x4plus-anime", 4.0, 356_700.0, 2048.0),
            (&dev, "realesrgan-x4plus", 4.0, 1_120_400.0, 2048.0),
        ];
        for (dir, name, scale, macs_per_output, elements) in cases {
            let path = dir.join(format!("{name}.param"));
            let Ok(param) = std::fs::read_to_string(&path) else {
                assert!(
                    std::env::var("KINOLIFT_REQUIRE_LIVE").as_deref() != Ok("1") || dir == &general,
                    "KINOLIFT_REQUIRE_LIVE=1 but {} is missing",
                    path.display()
                );
                eprintln!("SKIP: {} missing", path.display());
                continue;
            };
            let c = cost(&param);
            let per_output = c.macs / (scale * scale);
            assert!(
                (per_output / macs_per_output - 1.0).abs() < 0.01,
                "{name}: {per_output} multiply-accumulates per output pixel"
            );
            assert_eq!(c.elements, elements, "{name}");
        }
    }

    const GIB: u64 = 1024;

    /// `mb` MiB in bytes.
    fn bytes(mb: u64) -> f64 {
        f64::from(u32::try_from(mb).unwrap()) * MIB
    }

    fn discrete(memory_mb: u64) -> Device {
        Device {
            on_gpu: true,
            unified: false,
            memory_mb: Some(memory_mb),
            element_bytes: 2.0,
        }
    }

    fn unified(memory_mb: u64) -> Device {
        Device {
            unified: true,
            ..discrete(memory_mb)
        }
    }

    /// `realesr-animevideov3-x2`, `realesr-general-x4v3` and
    /// `realesrgan-x4plus` as the plan sees them.
    const LIGHT: Model = Model {
        cost: Cost {
            macs: 619_200.0,
            elements: 144.0,
        },
        scale: 2,
        context: 18,
        resampled: None,
    };
    const GENERAL: Model = Model {
        cost: Cost {
            macs: 1_209_600.0,
            elements: 144.0,
        },
        scale: 4,
        context: 34,
        resampled: None,
    };
    const HEAVY: Model = Model {
        cost: Cost {
            macs: 17_926_400.0,
            elements: 2048.0,
        },
        scale: 4,
        context: 64,
        resampled: None,
    };

    /// Bytes `n` tiles of side `tile` take out of the memory the plan
    /// shares out.
    fn planned(device: &Device, model: &Model, tile: u32, n: usize) -> f64 {
        count(n) * model.window(tile) * planned_bytes(device, model)
    }

    #[test]
    fn a_large_gpu_runs_light_frames_whole_and_heavy_ones_in_tiles() {
        for big in [unified(256 * GIB), discrete(24 * GIB)] {
            let (tile, n) = plan(&big, &LIGHT, None, None);
            assert!(tile >= 1280, "720p in one tile: {tile}");
            assert!(tile * 2 >= 1920, "1080p in two: {tile}");
            assert_eq!(n, GPU_CONCURRENCY);
        }
        // The heaviest model takes the largest tiles its share allows, up to
        // the side its work per tile allows, which the cap leaves room for.
        assert_eq!(
            plan(&discrete(24 * GIB), &HEAVY, None, None),
            (256, GPU_CONCURRENCY)
        );
        assert_eq!(
            plan(&unified(64 * GIB), &HEAVY, None, None),
            (288, GPU_CONCURRENCY)
        );
        for big in [unified(96 * GIB), unified(256 * GIB), discrete(48 * GIB)] {
            assert_eq!(plan(&big, &HEAVY, None, None), (384, GPU_CONCURRENCY));
        }
        assert!(planned(&unified(256 * GIB), &HEAVY, 384, 3) <= MEMORY_CAP_MB * MIB);
        // Whatever the memory, the tiles stay within the cap.
        for model in [LIGHT, GENERAL, HEAVY] {
            let (tile, n) = plan(&unified(u64::MAX), &model, None, None);
            assert_eq!((tile, n), plan(&unified(96 * GIB), &model, None, None));
            assert!(planned(&unified(u64::MAX), &model, tile, n) <= MEMORY_CAP_MB * MIB);
        }
    }

    /// The tiles of a Mac with 8 or 16 GB, whose GPU shares the RAM, take a
    /// quarter of it at most, their host buffers included. Planning from
    /// the heap budget instead (two thirds of the RAM there) gave
    /// `realesr-animevideov3-x2` tiles of 874 and 1251 pixels, three at
    /// once: half the RAM.
    #[test]
    fn tiles_take_a_quarter_of_unified_memory_at_most() {
        for ram in [8 * GIB, 16 * GIB, 32 * GIB] {
            let device = unified(ram);
            for model in [LIGHT, GENERAL, HEAVY] {
                let (tile, n) = plan(&device, &model, None, None);
                let share = planned(&device, &model, tile, n) / bytes(ram);
                assert!(
                    share <= UNIFIED_SHARE,
                    "{ram} MiB, {model:?}: {tile} × {n} take {share:.2}"
                );
                // Not much less either: the next side up would not fit.
                let next = SIDES.iter().copied().find(|&s| s > tile).unwrap();
                let over = planned(&device, &model, next, n) / bytes(ram);
                assert!(
                    over > UNIFIED_SHARE || n < GPU_CONCURRENCY,
                    "{ram} MiB, {model:?}: {next} would fit"
                );
            }
        }
        assert_eq!(plan(&unified(8 * GIB), &LIGHT, None, None), (512, 3));
        assert_eq!(plan(&unified(16 * GIB), &LIGHT, None, None), (768, 3));
        assert_eq!(plan(&unified(8 * GIB), &HEAVY, None, None), (128, 1));
    }

    #[test]
    fn a_discrete_gpu_gives_its_tiles_half_its_memory() {
        let device = discrete(8 * GIB);
        for model in [LIGHT, GENERAL, HEAVY] {
            let (tile, n) = plan(&device, &model, None, None);
            let share = planned(&device, &model, tile, n) / bytes(8 * GIB);
            assert!(
                share <= DISCRETE_SHARE,
                "{model:?}: {tile} × {n} take {share:.2}"
            );
        }
        // Host buffers do not count against a discrete GPU's memory.
        assert!(planned_bytes(&device, &HEAVY) < planned_bytes(&unified(8 * GIB), &HEAVY));
    }

    #[test]
    fn the_tile_follows_fixed_figures_only() {
        // A machine reporting a little less memory (RAM the firmware keeps,
        // a driver's rounding) cuts frames alike.
        for (a, b) in [
            (8192, 7900),
            (16384, 15_872),
            (18_432, 18_000),
            (24_576, 24_564),
            (262_144, 260_000),
        ] {
            for model in [LIGHT, GENERAL, HEAVY] {
                assert_eq!(
                    plan(&unified(a), &model, None, None),
                    plan(&unified(b), &model, None, None),
                    "{a} vs {b} MiB, {model:?}"
                );
            }
        }
        for side in [47.0, 48.0, 100.0, 300.0, 1000.0, 5000.0] {
            let tile = ladder(side);
            assert!(SIDES.contains(&tile));
            assert!(f64::from(tile) <= side.max(48.0), "{side} → {tile}");
        }
    }

    #[test]
    fn memory_counts_at_its_nominal_size() {
        for (reported, nominal) in [
            (1, 1),
            (3, 3),
            (1000, 1024),
            (7_900, 8192),
            (8192, 8192),
            (8193, 9216),
            (11_264, 11_264),
            (15_872, 16_384),
            (18_432, 18_432),
            (24_564, 24_576),
            (36_000, 36_864),
            (98_000, 98_304),
            (196_608, 196_608),
            (262_144, 262_144),
        ] {
            assert_eq!(nominal_mb(reported), nominal, "{reported}");
        }
        assert_eq!(nominal_mb(u64::MAX), u64::MAX);
    }

    #[test]
    fn the_context_counts_against_the_tile() {
        let device = discrete(8 * GIB);
        let narrow = Model {
            context: 16,
            ..HEAVY
        };
        let (wide_tile, _) = plan(&device, &HEAVY, None, Some(1));
        let (narrow_tile, _) = plan(&device, &narrow, None, Some(1));
        // The model input is what has to fit: the tile gives back what the
        // context takes.
        assert!(narrow_tile > wide_tile, "{narrow_tile} vs {wide_tile}");
        for (model, tile) in [(HEAVY, wide_tile), (narrow, narrow_tile)] {
            assert!(planned(&device, &model, tile, 1) <= capacity(&device));
        }
    }

    #[test]
    fn small_gpus_run_fewer_heavy_tiles_rather_than_tiny_ones() {
        let small = discrete(6 * GIB);
        let (tile, n) = plan(&small, &HEAVY, None, None);
        assert!(n < GPU_CONCURRENCY, "{n} tiles at once");
        assert!(tile >= 2 * HEAVY.context, "{tile}");
        // Told how many to run, the plan fits the tile to them.
        let (three, _) = plan(&small, &HEAVY, None, Some(3));
        let (one, _) = plan(&small, &HEAVY, None, Some(1));
        assert!(three < one, "{three} vs {one}");
        // A light model keeps three, with far larger tiles.
        let (tile, n) = plan(&small, &LIGHT, None, None);
        assert_eq!(n, GPU_CONCURRENCY);
        assert!(tile > 512, "{tile}");
    }

    #[test]
    fn fp32_storage_takes_twice_the_memory() {
        let half = discrete(4 * GIB);
        let full = Device {
            element_bytes: 4.0,
            ..half
        };
        let (fp16, fp32) = (tile_memory(&half, &LIGHT), tile_memory(&full, &LIGHT));
        assert_eq!(fp32.device, 2.0 * fp16.device);
        assert_eq!((fp32.running, fp32.waiting), (fp16.running, fp16.waiting));
        let (fp16, _) = plan(&half, &LIGHT, None, Some(3));
        let (fp32, _) = plan(&full, &LIGHT, None, Some(3));
        assert!(fp32 < fp16, "{fp32} vs {fp16}");
    }

    #[test]
    fn what_the_caller_fixes_is_kept() {
        let small = discrete(6 * GIB);
        assert_eq!(plan(&small, &HEAVY, Some(300), Some(2)), (300, 2));
        // A fixed tile runs as many at once as fit, at least one.
        assert_eq!(plan(&small, &HEAVY, Some(1000), None), (1000, 1));
        assert_eq!(
            plan(&small, &LIGHT, Some(256), None),
            (256, GPU_CONCURRENCY)
        );
    }

    #[test]
    fn tiles_stay_within_their_bounds() {
        let (tiny, _) = plan(&discrete(1), &HEAVY, None, None);
        assert_eq!(tiny, MIN_TILE);
        let free = Model {
            cost: Cost {
                macs: 0.0,
                elements: 0.0,
            },
            ..LIGHT
        };
        let unknown = Device {
            memory_mb: None,
            ..discrete(0)
        };
        assert_eq!(plan(&unknown, &free, None, None), (WHOLE_FRAME_TILE, 3));
        // An unknown memory is a modest one.
        assert_eq!(
            plan(&unknown, &HEAVY, None, None),
            plan(&discrete(UNKNOWN_MEMORY_MB), &HEAVY, None, None)
        );
    }

    #[test]
    fn the_cpu_keeps_small_tiles_one_at_a_time() {
        let cpu = Device {
            on_gpu: false,
            unified: true,
            memory_mb: None,
            element_bytes: 4.0,
        };
        assert_eq!(plan(&cpu, &LIGHT, None, None), (256, 1));
        assert_eq!(plan(&cpu, &HEAVY, None, None), (192, 1));
        assert_eq!(plan(&cpu, &HEAVY, Some(100), Some(2)), (100, 2));
        assert_eq!(tile_memory(&cpu, &HEAVY).device, 0.0);
    }

    #[test]
    fn free_memory_keeps_a_reserve_and_a_share() {
        let gib = |n: u64| n << 30;
        let mib = |n: f64| n * MIB;
        // 0.85 × (5 GiB − 1 GiB).
        let free = Free::new(Some(gib(5)), false, Some(8192));
        assert_eq!(free.host, 0.85 * mib(4096.0));
        assert_eq!(free.device, Some(0.85 * mib(7168.0)));
        // Unified: no more than 0.7 × the working set either.
        let free = Free::new(Some(gib(64)), true, Some(5461));
        assert_eq!(free.host, 0.7 * mib(5461.0));
        assert_eq!(free.device, None);
        // Less than the reserve leaves nothing.
        assert_eq!(Free::new(Some(gib(1) / 2), true, None).host, 0.0);
        assert_eq!(Free::new(None, true, None), Free::UNKNOWN);
    }

    /// 1080p frames of `model` cut into tiles of `tile`.
    fn hd(model: &Model, tile: u32) -> FrameSize {
        FrameSize {
            pixels: 1920.0 * 1080.0,
            outputs: 1920.0 * 1080.0 * f64::from(model.scale).powi(2),
            window: model.window(tile),
            blended: true,
        }
    }

    #[test]
    fn plenty_of_memory_lets_every_frame_and_tile_out() {
        let device = unified(16 * GIB);
        let flow = flow(&device, &LIGHT, hd(&LIGHT, 768), 3, 3, &Free::UNKNOWN);
        assert_eq!(
            flow,
            Flow {
                frames: 3,
                tiles: 6
            }
        );
    }

    #[test]
    fn short_memory_holds_frames_back_before_tiles() {
        let device = unified(16 * GIB);
        let frame = hd(&GENERAL, 768);
        let all = flow(&device, &GENERAL, frame, 3, 3, &Free::UNKNOWN);
        assert_eq!(
            all,
            Flow {
                frames: 3,
                tiles: 6
            }
        );
        // What every step down needs: find the memory at which each count
        // just fits.
        let fits = |frames: usize, tiles: usize| -> f64 {
            let mut bytes = 1.0;
            while flow(
                &device,
                &GENERAL,
                frame,
                3,
                3,
                &Free {
                    host: bytes,
                    device: None,
                },
            ) != (Flow { frames, tiles })
            {
                bytes *= 1.01;
                assert!(bytes < 1e12, "{frames} frames and {tiles} tiles never fit");
            }
            bytes
        };
        let (three, two, one) = (fits(3, 6), fits(2, 6), fits(1, 6));
        assert!(one < two && two < three, "{one} {two} {three}");
        let (five, single) = (fits(1, 5), fits(1, 1));
        assert!(single < five && five < one, "{single} {five} {one}");
        // However little is free, one tile of one frame goes out.
        let none = Free {
            host: 0.0,
            device: None,
        };
        assert_eq!(
            flow(&device, &GENERAL, frame, 3, 3, &none),
            Flow {
                frames: 1,
                tiles: 1
            }
        );
    }

    #[test]
    fn a_discrete_gpu_lets_out_the_tiles_its_free_memory_holds() {
        let device = discrete(8 * GIB);
        let (tile, n) = plan(&device, &HEAVY, None, None);
        let frame = hd(&HEAVY, tile);
        let one = HEAVY.window(tile) * tile_memory(&device, &HEAVY).device;
        let free = |tiles: f64| Free {
            host: f64::INFINITY,
            device: Some(tiles * one),
        };
        let all = count(n);
        assert_eq!(flow(&device, &HEAVY, frame, n, 3, &free(all)).tiles, 2 * n);
        assert_eq!(flow(&device, &HEAVY, frame, n, 3, &free(1.0)).tiles, 1);
        // Frames stay: they live in host memory.
        assert_eq!(flow(&device, &HEAVY, frame, n, 3, &free(1.0)).frames, 3);
    }

    #[test]
    fn the_tile_within_some_memory_is_on_the_ladder() {
        let device = unified(8 * GIB);
        let fits = tile_within(&device, &HEAVY, host_bytes(&device, &HEAVY, 200)).unwrap();
        assert_eq!(fits, 192);
        assert_eq!(tile_within(&device, &HEAVY, 0.0), None);
    }

    #[test]
    fn host_bytes_count_the_network_only_with_unified_memory() {
        let tile = 256;
        let window = HEAVY.window(tile);
        let running = tile_memory(&discrete(GIB), &HEAVY).running;
        assert_eq!(host_bytes(&discrete(GIB), &HEAVY, tile), window * running);
        assert!(host_bytes(&unified(GIB), &HEAVY, tile) > 50.0 * window * running);
    }
}
