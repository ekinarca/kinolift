//! Whole-frame throughput of the fast tier.
//!
//! ```text
//! cargo run --release -p kinolift-fast --example frame_bench -- \
//!     realesr-animevideov3-x2 1280x720 [tile|whole|auto] [concurrency|auto] [frames] \
//!     [--serial] [--cpu] [--scale N] [--denoise S] [--max-resample-share P]
//! ```
//!
//! A release build looks for models and for `MoltenVK` only where an
//! installed Kinolift keeps them, never in the source tree, so name the
//! ones the fetch scripts put there. From the workspace root:
//!
//! ```text
//! KINOLIFT_MODELS=third_party/models \
//! KINOLIFT_VULKAN_DRIVER="$PWD/third_party/moltenvk/<version>/libMoltenVK.dylib" \
//! cargo run --release -p kinolift-fast --example frame_bench -- realesr-general-x4v3 1280x720
//! ```
//!
//! The driver's path must be absolute. On Windows and Linux the system's
//! Vulkan driver is found without it. A debug build finds both by itself.
//!
//! Frames go through the upscaler the way the engine feeds it: pipelined
//! (`submit` and `receive`, as many frames in flight as the upscaler takes),
//! or one at a time with `--serial`. Prints frames per second, tiles per
//! frame, the wall time a tile spends in the model, and the device time it
//! uses (its wall time shared with the tiles running beside it). With
//! `--cpu` the model runs on the CPU, and no Vulkan driver is loaded.
//!
//! `--scale N` makes frames N times larger whatever the model's own scale:
//! tiles past the model are resampled (Lanczos-3, on the CPU), and the
//! resampling's wall time per frame is printed next to the device time the
//! model takes per frame.
//! `--denoise S` sets the denoise strength of a model with a twin.
//! `--max-resample-share P` fails the run (exit status 1) when the
//! resampling's wall time per frame is more than the fraction `P` of the
//! model's device time per frame: the check that resampling stays cheap
//! next to the model, `0.05` for the default size of the general model:
//!
//! ```text
//! frame_bench realesr-general-x4v3 1280x720 auto auto 24 --scale 2 --denoise 0.5 \
//!     --max-resample-share 0.05
//! ```

use kinolift_engine::processor::FrameProcessor;
use kinolift_fast::{Catalog, DeviceChoice, FastConfig, FastUpscaler, Resize, no_vulkan_driver};
use std::error::Error;
use std::time::{Duration, Instant};

fn main() -> Result<(), Box<dyn Error>> {
    let mut serial = false;
    let mut device = DeviceChoice::Auto;
    let mut scale: Option<u32> = None;
    let mut denoise: Option<f32> = None;
    let mut max_share: Option<f64> = None;
    let mut args = Vec::new();
    let mut given = std::env::args().skip(1);
    while let Some(arg) = given.next() {
        match arg.as_str() {
            "--serial" => serial = true,
            "--cpu" => device = DeviceChoice::Cpu,
            "--scale" => scale = Some(given.next().ok_or("--scale needs N")?.parse()?),
            "--denoise" => denoise = Some(given.next().ok_or("--denoise needs S")?.parse()?),
            "--max-resample-share" => {
                max_share = Some(
                    given
                        .next()
                        .ok_or("--max-resample-share needs P")?
                        .parse()?,
                );
            }
            _ => args.push(arg),
        }
    }
    let model = args
        .first()
        .map_or("realesr-animevideov3-x2", String::as_str);
    let (width, height) = args
        .get(1)
        .and_then(|s| s.split_once('x'))
        .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
        .unwrap_or((1280u32, 720u32));
    let tile = match args.get(2).map(String::as_str) {
        None | Some("" | "auto") => None,
        Some("whole") => Some(width.max(height)),
        Some(s) => Some(s.parse()?),
    };
    let concurrency = match args.get(3).map(String::as_str) {
        None | Some("" | "auto") => None,
        Some(s) => Some(s.parse()?),
    };
    let frames: u32 = match args.get(4).map(String::as_str) {
        None | Some("") => 8,
        Some(s) => s.parse()?,
    };

    let sidecar = Catalog::standard(&[]).resolve(model)?;
    let mut config = FastConfig {
        device,
        tile,
        concurrency,
        denoise,
        resize: scale.map(|n| Resize {
            from: (width, height),
            to: (width * n, height * n),
        }),
        ..FastConfig::new(sidecar)
    };
    if device == DeviceChoice::Cpu {
        // Otherwise the upscaler finds the driver itself, and loads it only
        // for the GPU.
        config.driver = no_vulkan_driver();
    }
    let mut upscaler = FastUpscaler::new(&config)?;
    let depth = if serial { 1 } else { upscaler.depth() };
    #[allow(clippy::cast_possible_truncation, reason = "a level below 65536")]
    let frame: Vec<u8> = (0..width as usize * height as usize * 3)
        .flat_map(|i| (((i * 7919) % 65_536) as u16).to_le_bytes())
        .collect();

    // Warm up (pipelines, allocations), then measure.
    run(&mut upscaler, &frame, (width, height), depth, 2)?;
    let before = upscaler.stats();
    let started = Instant::now();
    run(&mut upscaler, &frame, (width, height), depth, frames)?;
    let wall = started.elapsed().as_secs_f64();
    let stats = upscaler.stats();

    let tiles = stats.tiles - before.tiles;
    let per_tile = |total: Duration, before: Duration| {
        let ms = total.saturating_sub(before).as_secs_f64() * 1000.0;
        #[allow(clippy::cast_precision_loss, reason = "tile counts are far below 2^52")]
        let tiles = tiles.max(1) as f64;
        ms / tiles
    };
    let per_frame = |total: Duration, before: Duration| {
        total.saturating_sub(before).as_secs_f64() * 1000.0 / f64::from(frames.max(1))
    };
    let model_frame = per_frame(stats.model_work, before.model_work);
    let resample_frame = per_frame(stats.resample_time, before.resample_time);
    println!(
        "{model_name} {width}x{height} tile {tile} x{concurrency} depth {depth}: {fps:.2} fps, \
         {tiles_per_frame} tiles/frame, {wall_ms:.1} ms wall/tile in the model, {work_ms:.1} ms \
         device/tile, on {device}; per frame: {model_frame:.1} ms device in the model, \
         {resample_frame:.2} ms wall resampling ({share:.1} % of the model)",
        share = 100.0 * resample_frame / model_frame.max(f64::MIN_POSITIVE),
        model_name = upscaler.model_name(),
        tile = upscaler.tile(),
        concurrency = upscaler.concurrency(),
        fps = f64::from(frames) / wall,
        tiles_per_frame = tiles / u64::from(frames.max(1)),
        wall_ms = per_tile(stats.model_time, before.model_time),
        work_ms = per_tile(stats.model_work, before.model_work),
        device = upscaler.device(),
    );
    check_share(max_share, resample_frame, model_frame)
}

/// Fail when resampling takes more than the fraction `max_share` (if
/// given) of the model's time per frame.
fn check_share(
    max_share: Option<f64>,
    resample_frame: f64,
    model_frame: f64,
) -> Result<(), Box<dyn Error>> {
    match max_share {
        Some(most) if resample_frame > most * model_frame => Err(format!(
            "resampling takes {resample_frame:.2} ms a frame, more than {:.1} % of the model's \
             {model_frame:.1} ms",
            most * 100.0
        )
        .into()),
        _ => Ok(()),
    }
}

/// Upscale `frames` copies of `frame`, keeping up to `depth` in flight.
fn run(
    upscaler: &mut FastUpscaler,
    frame: &[u8],
    (width, height): (u32, u32),
    depth: usize,
    frames: u32,
) -> Result<(), Box<dyn Error>> {
    let mut out = Vec::new();
    if depth <= 1 {
        for _ in 0..frames {
            upscaler.upscale(frame, width, height, &mut out)?;
        }
        return Ok(());
    }
    let depth = u32::try_from(depth).unwrap_or(u32::MAX);
    let mut spare = Vec::new();
    let (mut submitted, mut received) = (0, 0);
    while received < frames {
        while submitted < frames && submitted - received < depth {
            let mut input: Vec<u8> = spare.pop().unwrap_or_default();
            input.clear();
            input.extend_from_slice(frame);
            upscaler.submit(input, width, height)?;
            submitted += 1;
        }
        spare.push(upscaler.receive(&mut out)?);
        received += 1;
    }
    Ok(())
}
