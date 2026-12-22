//! The upscaler end to end on the CPU, with a tiny model written into a
//! temporary directory: pipelining, recovery and cancellation, with faults
//! injected before the model runs.

use super::*;
use crate::faults::parse;
use kinolift_engine::processor::{BYTES_PER_PIXEL, frame_bytes};
use kinolift_ncnn::PlanarImage;
use kinolift_plan::{Span, Tile, TileSpec, plan_tiles};
use std::path::Path;
use std::sync::atomic::Ordering;

/// One 3 × 3 convolution (every output pixel sees its neighbours, like a
/// real model's receptive field) and a bilinear ×2.
const PARAM: &str = "7767517
3 3
Input            data             0 1 data
Convolution      conv             1 1 data c 0=3 1=3 11=3 4=1 5=1 6=81
Interp           up               1 1 c output 0=2 1=2.0 2=2.0
";

fn tiny_model(dir: &Path) -> PathBuf {
    let mut bin = Vec::new();
    // ncnn's weight blob: a zero flag, then raw fp32 weights; the bias
    // follows without a flag.
    bin.extend_from_slice(&0u32.to_le_bytes());
    for i in 0..81u32 {
        let (out_c, in_c, k) = (i / 27, (i % 27) / 9, i % 9);
        #[allow(clippy::cast_precision_loss, reason = "small integers")]
        let w = if out_c == in_c && k == 4 {
            0.7
        } else {
            0.04 * ((i * 7919 % 13) as f32 / 13.0)
        };
        bin.extend_from_slice(&w.to_le_bytes());
    }
    for b in [0.01f32, -0.02, 0.03] {
        bin.extend_from_slice(&b.to_le_bytes());
    }
    std::fs::write(dir.join("tiny.param"), PARAM).unwrap();
    std::fs::write(dir.join("tiny.bin"), bin).unwrap();
    let sidecar = dir.join("tiny.json");
    std::fs::write(
        &sidecar,
        r#"{
  "schema": 1,
  "name": "tiny",
  "param": "tiny.param",
  "bin": "tiny.bin",
  "scale": 2,
  "input_blob": "data",
  "output_blob": "output",
  "channel_order": "rgb",
  "input_range": "unit",
  "output_range": "unit",
  "align": 1,
  "pad": 1,
  "context": 2
}"#,
    )
    .unwrap();
    sidecar
}

struct Fixture {
    _dir: tempfile::TempDir,
    model: PathBuf,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());
    Fixture { _dir: dir, model }
}

fn upscaler(fx: &Fixture, tile: u32, concurrency: usize) -> FastUpscaler {
    FastUpscaler::new(&FastConfig {
        device: DeviceChoice::Cpu,
        tile: Some(tile),
        concurrency: Some(concurrency),
        verify_hashes: false,
        ..FastConfig::new(&fx.model)
    })
    .unwrap()
}

fn with_faults(up: &FastUpscaler, spec: &str) {
    up.shared.faults.set(parse(spec).unwrap());
}

/// A frame with gradients, edges and texture, different for every `seed`.
fn frame(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(frame_bytes(width, height));
    for y in 0..height {
        for x in 0..width {
            for c in 0..3u32 {
                let v = (x * 517 + y * 311 + c * 1031 + seed * 7919) % 4096 * 16
                    + u32::from(!(x / 7 + y / 5 + seed).is_multiple_of(2));
                #[allow(clippy::cast_possible_truncation, reason = "below 65536")]
                out.extend_from_slice(&(v as u16).to_le_bytes());
            }
        }
    }
    out
}

fn one_at_a_time(
    up: &mut FastUpscaler,
    frames: &[Vec<u8>],
    width: u32,
    height: u32,
) -> Vec<Vec<u8>> {
    frames
        .iter()
        .map(|f| {
            let mut out = Vec::new();
            up.upscale(f, width, height, &mut out).unwrap();
            out
        })
        .collect()
}

/// Feed every frame through submit and receive, keeping `depth` in flight.
fn pipelined(up: &mut FastUpscaler, frames: &[Vec<u8>], width: u32, height: u32) -> Vec<Vec<u8>> {
    let depth = up.depth();
    let mut outs = Vec::new();
    let mut fed = 0;
    while outs.len() < frames.len() {
        while fed < frames.len() && fed - outs.len() < depth {
            up.submit(frames[fed].clone(), width, height).unwrap();
            fed += 1;
        }
        let mut out = Vec::new();
        let input = up.receive(&mut out).unwrap();
        assert_eq!(
            input,
            frames[outs.len()],
            "the frame's own input comes back"
        );
        outs.push(out);
    }
    outs
}

/// The algorithm written out plainly: every tile in order, the window
/// copied and then mirrored, raw (unnormalised) weights.
fn reference(up: &FastUpscaler, input: &[u8], width: u32, height: u32) -> Vec<u8> {
    let scale = up.scale();
    let model = up.model.as_ref().unwrap();
    let window = up.shared.window;
    let plan = plan_tiles(
        width,
        height,
        &TileSpec {
            width: up.tile(),
            height: up.tile(),
            overlap: tiles::overlap(up.tile()),
            align: 1,
        },
    )
    .unwrap();
    let (ow, oh) = (width * scale, height * scale);
    let mut acc = vec![0.0f32; 3 * (ow * oh) as usize];
    let cf = Crossfade {
        ramp: Ramp::Cosine,
        trim: 0,
    };
    for tile in plan.tiles() {
        let left = window.reach(tile.x.start);
        let right = window.reach(width - tile.x.end());
        let top = window.reach(tile.y.start);
        let bottom = window.reach(height - tile.y.end());
        let (x0, y0) = (tile.x.start - left.real, tile.y.start - top.real);
        let cols = tile.x.len + left.real + right.real;
        let rows = tile.y.len + top.real + bottom.real;
        let plane = (cols * rows) as usize;
        let mut data = vec![0.0f32; plane * 3];
        for row in 0..rows as usize {
            for col in 0..cols as usize {
                let at =
                    ((y0 as usize + row) * width as usize + x0 as usize + col) * BYTES_PER_PIXEL;
                for c in 0..3 {
                    let level = u16::from_le_bytes([input[at + 2 * c], input[at + 2 * c + 1]]);
                    data[c * plane + row * cols as usize + col] = f32::from(level) / 65_535.0;
                }
            }
        }
        let image = PlanarImage::new(cols, rows, 3, data)
            .unwrap()
            .pad_reflect(top.mirrored, bottom.mirrored, left.mirrored, right.mirrored)
            .unwrap();
        let out = kinolift_ncnn::run_tile(model.net(), &up.shared.spec, &image).unwrap();
        let (across, down) = (tile.x.scaled(scale), tile.y.scaled(scale));
        tiles::accumulate(
            &mut acc,
            ow,
            &out.image,
            (left.total() * scale, top.total() * scale),
            (across, down),
            (&across.weights(&cf), &down.weights(&cf)),
        );
    }
    let mut out = Vec::new();
    tiles::pack(&acc, ow, oh, &mut out);
    out
}

#[test]
fn pipelined_frames_match_one_at_a_time_and_the_plain_algorithm() {
    let fx = fixture();
    let (w, h) = (150, 97);
    let frames: Vec<_> = (0..5).map(|seed| frame(w, h, seed)).collect();
    for tile in [48, 64, 100, 512] {
        let mut plain = upscaler(&fx, tile, 1);
        let want = one_at_a_time(&mut plain, &frames, w, h);
        assert_eq!(want[0], reference(&plain, &frames[0], w, h), "tile {tile}");
        assert_eq!(want[3], reference(&plain, &frames[3], w, h), "tile {tile}");
        for concurrency in [1, 2, 4] {
            for depth in [1, 2, 3] {
                let mut up = upscaler(&fx, tile, concurrency);
                up.depth = depth;
                let got = pipelined(&mut up, &frames, w, h);
                assert!(
                    got == want,
                    "tile {tile}, concurrency {concurrency}, depth {depth} changed the bytes"
                );
                assert_eq!(up.stats().frames, 5);
            }
        }
    }
}

#[test]
fn tiles_run_into_the_buffers_of_tiles_already_blended() {
    let fx = fixture();
    let (w, h) = (400, 300);
    let frames: Vec<_> = (0..4).map(|seed| frame(w, h, seed)).collect();
    let mut up = upscaler(&fx, 48, 2);
    up.depth = 3;
    up.planning.free = cost::Free::UNKNOWN;
    let got = pipelined(&mut up, &frames, w, h);
    for (input, out) in frames.iter().zip(&got) {
        assert!(out == &reference(&up, input, w, h), "the bytes changed");
    }
    let ran = up.shared.tiles_run.load(Ordering::Relaxed);
    let made = up.shared.outputs_made.load(Ordering::Relaxed);
    assert!(ran >= 100, "{ran} tiles");
    // A buffer is made only while more tiles are out than ever before.
    assert!(
        made <= up.most_out.tiles,
        "{made} output buffers made for {ran} tiles, with at most {} out at once",
        up.most_out.tiles
    );
}

#[test]
fn frames_that_are_one_tile_skip_the_accumulator() {
    let fx = fixture();
    let (w, h) = (150, 97);
    let frames: Vec<_> = (0..4).map(|seed| frame(w, h, seed)).collect();
    let mut up = upscaler(&fx, 512, 2);
    up.depth = 3;
    let got = pipelined(&mut up, &frames, w, h);
    for (input, out) in frames.iter().zip(&got) {
        assert!(out == &reference(&up, input, w, h), "the bytes changed");
    }
    assert!(
        up.spare_accs.is_empty(),
        "a frame that is one tile needs no accumulator"
    );
}

#[test]
fn frames_of_different_sizes_share_the_pipeline() {
    let fx = fixture();
    let mut up = upscaler(&fx, 64, 3);
    up.depth = 3;
    let sizes = [(90, 70), (33, 129), (90, 70), (1, 1), (2, 1)];
    let mut outs = Vec::new();
    let receive = |up: &mut FastUpscaler, outs: &mut Vec<Vec<u8>>| {
        let mut out = Vec::new();
        up.receive(&mut out).unwrap();
        outs.push(out);
    };
    for (seed, &(w, h)) in (0..).zip(&sizes) {
        if up.frames.len() == up.depth() {
            receive(&mut up, &mut outs);
        }
        up.submit(frame(w, h, seed), w, h).unwrap();
    }
    while outs.len() < sizes.len() {
        receive(&mut up, &mut outs);
    }
    let mut plain = upscaler(&fx, 64, 1);
    for ((seed, &(w, h)), out) in (0..).zip(&sizes).zip(&outs) {
        let mut want = Vec::new();
        plain.upscale(&frame(w, h, seed), w, h, &mut want).unwrap();
        assert_eq!(out, &want, "{w}x{h}");
    }
}

#[test]
fn the_pipeline_is_driven_in_order() {
    let fx = fixture();
    let mut up = upscaler(&fx, 64, 2);
    let mut out = Vec::new();
    let e = up.receive(&mut out).unwrap_err();
    assert_eq!(e.code, "internal_error");
    up.submit(frame(10, 10, 0), 10, 10).unwrap();
    // The CPU keeps one frame at a time.
    assert_eq!(up.depth(), 1);
    let e = up.submit(frame(10, 10, 0), 10, 10).unwrap_err();
    assert_eq!(e.code, "internal_error", "{e}");
    assert!(up.upscale(&frame(10, 10, 0), 10, 10, &mut out).is_err());
    let e = up.submit(vec![0; 5], 10, 10).unwrap_err();
    assert_eq!(e.code, "invalid_request");
}

#[test]
fn wrong_sizes_are_refused() {
    let fx = fixture();
    let mut up = upscaler(&fx, 64, 1);
    let mut out = Vec::new();
    let e = up.upscale(&[0; 12], 3, 3, &mut out).unwrap_err();
    assert_eq!(e.code(), "invalid_request");
    let e = up.upscale(&[], 0, 0, &mut out).unwrap_err();
    assert_eq!(e.code(), "invalid_request", "{e}");
    // Still usable afterwards.
    up.upscale(&frame(8, 8, 1), 8, 8, &mut out).unwrap();
    assert_eq!(out.len(), frame_bytes(16, 16));
}

#[test]
fn out_of_memory_redoes_the_frame_with_the_next_smaller_cut() {
    let fx = fixture();
    let (w, h) = (150, 97);
    let frames: Vec<_> = (0..3).map(|seed| frame(w, h, seed)).collect();
    let mut up = upscaler(&fx, 100, 2);
    up.depth = 3;
    with_faults(&up, "oom@frame0:tile1");
    let got = pipelined(&mut up, &frames, w, h);
    let stats = up.stats();
    assert_eq!(stats.memory_shrinks, 1);
    let smaller = up.tile();
    assert!(smaller < 100, "{smaller}");
    // Every frame, the failed one and those after it, uses the new grid,
    // and failed attempts are not counted.
    let mut fresh = upscaler(&fx, smaller, 1);
    assert_eq!(got, one_at_a_time(&mut fresh, &frames, w, h));
    assert_eq!(stats.tiles, fresh.stats().tiles);
    let findings = up.finish();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert_eq!(findings[0].code, "tiles_shrank_memory");
    assert!(findings[0].message.contains("the same, only slower"));
}

#[test]
fn out_of_memory_on_a_frame_smaller_than_the_tile_cuts_it_at_once() {
    let fx = fixture();
    let mut up = upscaler(&fx, 512, 1);
    with_faults(&up, "oom@frame0");
    let mut out = Vec::new();
    up.upscale(&frame(64, 48, 0), 64, 48, &mut out).unwrap();
    // 512 → 396 → … would repeat the one-tile cut nine times; shrinking
    // starts from the frame instead and takes the first different cut.
    assert_eq!(up.stats().memory_shrinks, 1);
    assert_eq!(up.tile(), 49);
    assert_eq!(up.stats().tiles, 2);
}

#[test]
fn a_model_that_never_fits_says_so() {
    let fx = fixture();
    let mut up = upscaler(&fx, 64, 2);
    with_faults(&up, &["oom"; 40].join(","));
    let mut out = Vec::new();
    let e = up
        .upscale(&frame(130, 70, 0), 130, 70, &mut out)
        .unwrap_err();
    assert_eq!(e.code(), "does_not_fit", "{e}");
    assert!(e.to_string().contains("130×70"), "{e}");
    // Small frames say they failed whole rather than naming a tile.
    let mut up = upscaler(&fx, 64, 1);
    with_faults(&up, "oom");
    let e = up.upscale(&frame(40, 30, 0), 40, 30, &mut out).unwrap_err();
    assert_eq!(e.code(), "does_not_fit");
    assert!(e.to_string().contains("in one piece"), "{e}");
}

#[test]
fn a_panicking_tile_fails_the_frame_without_running_the_rest() {
    let fx = fixture();
    let (w, h) = (400, 300);
    let mut up = upscaler(&fx, 48, 2);
    let total = {
        let grid = up.grid_with(w, h, 48).unwrap();
        grid.tiles.len()
    };
    with_faults(&up, "panic@frame0:tile2");
    let mut out = Vec::new();
    let e = up.upscale(&frame(w, h, 0), w, h, &mut out).unwrap_err();
    assert!(matches!(e, FastError::Panicked), "{e}");
    assert_eq!(e.code(), "internal_error");
    let ran = up.shared.tiles_run.load(Ordering::Relaxed);
    assert!(
        ran < total / 2,
        "{ran} of {total} tiles ran after the panic"
    );
    assert_eq!(
        up.shared.clock.active(),
        0,
        "the panicked tile left the clock"
    );
    // The workers survive: the next frame goes through.
    up.upscale(&frame(w, h, 1), w, h, &mut out).unwrap();
    assert_eq!(out.len(), frame_bytes(2 * w, 2 * h));
}

#[test]
fn the_worst_failure_decides() {
    let oom = || FastError::Ncnn(kinolift_ncnn::Error::OutOfMemory { context: "a test" });
    let lost = || FastError::Ncnn(kinolift_ncnn::Error::DeviceLost { device_index: 0 });
    let other = || FastError::Ncnn(kinolift_ncnn::Error::NonFiniteOutput { count: 1 });
    // A lost device outranks what it causes, a bug outranks everything,
    // and running out of memory is the mildest.
    assert_eq!(worse(Some(oom()), lost()).severity(), Failure::DeviceLost);
    assert_eq!(worse(Some(lost()), oom()).severity(), Failure::DeviceLost);
    assert_eq!(worse(Some(other()), lost()).severity(), Failure::DeviceLost);
    assert_eq!(
        worse(Some(lost()), FastError::Panicked).severity(),
        Failure::Bug
    );
    assert_eq!(
        worse(Some(oom()), FastError::Cancelled).severity(),
        Failure::Cancelled
    );
    assert_eq!(
        worse(Some(FastError::Cancelled), other()).severity(),
        Failure::Other
    );
    assert_eq!(worse(None, oom()).severity(), Failure::OutOfMemory);
    // On a tie the first stays.
    let first = worse(Some(other()), FastError::Invalid("second".into()));
    assert!(matches!(first, FastError::Ncnn(_)), "{first}");
}

#[test]
fn a_lost_device_is_restarted_once_with_smaller_tiles() {
    let fx = fixture();
    let (w, h) = (150, 97);
    let frames: Vec<_> = (0..3).map(|seed| frame(w, h, seed)).collect();
    let mut up = upscaler(&fx, 100, 2);
    up.depth = 3;
    with_faults(&up, "devlost@frame1:tile0");
    let got = pipelined(&mut up, &frames, w, h);
    assert_eq!(up.stats().device_losses, 1);
    let two_down = up.tile();
    let one_down = {
        let probe = upscaler(&fx, 100, 1);
        probe.smaller_tile(w, h, 1).unwrap()
    };
    assert!(
        two_down < one_down && one_down < 100,
        "{two_down} {one_down}"
    );
    // Frame 0 keeps the tiles it started with, whatever the timing: its
    // tiles all went out before frame 1's. Frames 1 and 2 are redone with
    // the new ones.
    let mut old = upscaler(&fx, 100, 1);
    let mut fresh = upscaler(&fx, two_down, 1);
    let (before, after) = (
        one_at_a_time(&mut old, &frames, w, h),
        one_at_a_time(&mut fresh, &frames, w, h),
    );
    assert!(got[0] == before[0], "frame 0 was redone");
    assert!(got[1..] == after[1..], "frames 1 and 2 kept the old tiles");
    let findings = up.finish();
    assert!(
        findings
            .iter()
            .any(|f| f.code == "device_restarted" && f.severity == Severity::Warning),
        "{findings:?}"
    );
}

/// A frame that is still out when a later one fails finishes with the
/// tiles it started with: the tiles change at the frame that failed. Frame
/// 0's last tile is held up until frame 1's first tile has failed, which is
/// when recovery used to restart every frame not yet packed.
#[test]
fn recovery_starts_again_at_the_frame_that_failed() {
    let fx = fixture();
    let (big, small) = ((400, 300), (100, 90));
    let sizes = [big, small, small];
    let inputs: Vec<_> = (0..)
        .zip(&sizes)
        .map(|(seed, &(w, h))| frame(w, h, seed))
        .collect();
    for fault in ["oom", "devlost"] {
        let mut up = upscaler(&fx, 64, 2);
        up.depth = 3;
        let last = up.grid_with(big.0, big.1, 64).unwrap().tiles.len() - 1;
        with_faults(
            &up,
            &format!("stall@frame0:tile{last}:300ms,{fault}@frame1:tile0"),
        );
        for (input, &(w, h)) in inputs.iter().zip(&sizes) {
            up.submit(input.clone(), w, h).unwrap();
        }
        let got: Vec<_> = sizes
            .iter()
            .map(|_| {
                let mut out = Vec::new();
                up.receive(&mut out).unwrap();
                out
            })
            .collect();
        let stats = up.stats();
        assert_eq!(stats.memory_shrinks + stats.device_losses, 1, "{fault}");
        assert!(up.tile() < 64, "{fault}: {}", up.tile());
        let mut old = upscaler(&fx, 64, 1);
        let mut new = upscaler(&fx, up.tile(), 1);
        for (i, ((input, &(w, h)), got)) in inputs.iter().zip(&sizes).zip(&got).enumerate() {
            let mut want = Vec::new();
            let with = if i == 0 { &mut old } else { &mut new };
            with.upscale(input, w, h, &mut want).unwrap();
            assert!(got == &want, "{fault}: frame {i} has the wrong tiles");
        }
    }
}

#[test]
fn only_a_few_tiles_and_frames_are_out_at_once() {
    let fx = fixture();
    let (w, h) = (400, 300);
    let frames: Vec<_> = (0..4).map(|seed| frame(w, h, seed)).collect();
    let mut plenty = upscaler(&fx, 48, 2);
    plenty.depth = 3;
    plenty.planning.free = cost::Free::UNKNOWN;
    let want = pipelined(&mut plenty, &frames, w, h);
    assert_eq!(
        plenty.flow,
        Flow {
            frames: 3,
            tiles: 4
        }
    );
    assert!(plenty.most_out.tiles <= 4, "{:?}", plenty.most_out);
    assert!(plenty.most_out.frames <= 3, "{:?}", plenty.most_out);
    // With no memory to spare one frame is started at a time, and the
    // tiles the caller asked to run at once still run; the bytes stay.
    let mut short = upscaler(&fx, 48, 2);
    short.depth = 3;
    short.planning.free = cost::Free {
        host: 0.0,
        device: None,
    };
    let got = pipelined(&mut short, &frames, w, h);
    assert_eq!(
        short.flow,
        Flow {
            frames: 1,
            tiles: 2
        }
    );
    assert_eq!(short.most_out.frames, 1);
    assert!(short.most_out.tiles <= 2, "{:?}", short.most_out);
    assert!(got == want, "the flow changed the bytes");
    // Left to the plan, the tiles at once give way too.
    let mut planned = FastUpscaler::new(&FastConfig {
        device: DeviceChoice::Cpu,
        tile: Some(48),
        verify_hashes: false,
        ..FastConfig::new(&fx.model)
    })
    .unwrap();
    planned.planning.free = short.planning.free;
    pipelined(&mut planned, &frames, w, h);
    assert_eq!(
        planned.flow,
        Flow {
            frames: 1,
            tiles: 1
        }
    );
    assert_eq!(planned.most_out.tiles, 1);
}

#[test]
fn a_gpu_short_of_shared_memory_is_reported() {
    let model = cost::Model {
        cost: cost::Cost {
            macs: 17_926_400.0,
            elements: 2048.0,
        },
        scale: 4,
        context: 64,
        resampled: None,
    };
    let device = cost::Device {
        on_gpu: true,
        unified: true,
        memory_mb: Some(8192),
        element_bytes: 2.0,
    };
    let planning = |host: f64, device: cost::Device| Planning {
        device,
        model,
        free: cost::Free { host, device: None },
        fixed_concurrency: false,
    };
    let finding = memory_short(&planning(1.5e9, device), 128, "Vulkan: Test GPU").unwrap();
    assert_eq!(finding.code, "memory_short");
    assert_eq!(finding.severity, Severity::Warning);
    assert!(finding.message.contains("--tile 96"), "{}", finding.message);
    assert!(finding.message.contains("1.4 GB"), "{}", finding.message);
    // Enough free, a discrete GPU or the CPU: nothing to say.
    assert_eq!(memory_short(&planning(4e9, device), 128, "GPU"), None);
    let discrete = cost::Device {
        unified: false,
        ..device
    };
    assert_eq!(memory_short(&planning(1.5e9, discrete), 128, "GPU"), None);
    let cpu = cost::Device {
        on_gpu: false,
        ..device
    };
    assert_eq!(memory_short(&planning(0.0, cpu), 128, "CPU"), None);
}

/// The Vulkan driver the GPU tests use, or `None` (after saying so) when
/// there is no Vulkan device; with `KINOLIFT_REQUIRE_LIVE=1` that fails the
/// test instead. A hardware GPU is needed only when `hardware` is set.
fn vulkan(hardware: bool) -> Option<VulkanDriver> {
    let driver = vulkan_driver();
    let require = std::env::var("KINOLIFT_REQUIRE_LIVE").as_deref() == Ok("1");
    let gpu = match GpuInstance::new(&GpuConfig {
        driver: driver.clone(),
    }) {
        Ok(gpu) => gpu,
        Err(e) => {
            assert!(
                !require,
                "KINOLIFT_REQUIRE_LIVE=1 but there is no Vulkan: {e}"
            );
            eprintln!("SKIP: no Vulkan ({e})");
            return None;
        }
    };
    if hardware && best_device(&gpu, false).is_none() {
        eprintln!("SKIP: no hardware GPU");
        return None;
    }
    Some(driver)
}

/// After a lost device the Vulkan instance and the network are built again
/// and the job goes on, on the GPU, with smaller tiles. Runs wherever there
/// is Vulkan (on CI, lavapipe and MoltenVK), without the `fault-injection`
/// feature.
#[test]
fn a_lost_gpu_is_rebuilt_and_the_job_goes_on() {
    let Some(driver) = vulkan(false) else {
        return;
    };
    let fx = fixture();
    let config = FastConfig {
        device: DeviceChoice::BestGpu,
        driver,
        tile: Some(64),
        concurrency: Some(2),
        verify_hashes: false,
        ..FastConfig::new(&fx.model)
    };
    let (w, h) = (150, 97);
    let frames: Vec<_> = (0..4).map(|seed| frame(w, h, seed)).collect();
    let mut up = FastUpscaler::new(&config).unwrap();
    assert!(up.device().starts_with("Vulkan: "), "{}", up.device());
    with_faults(&up, "devlost@frame1:tile1");
    let got = pipelined(&mut up, &frames, w, h);
    assert_eq!(up.stats().device_losses, 1);
    assert!(up.gpu.is_some(), "the job left the GPU");
    let tile = up.tile();
    assert!(tile < 64, "{tile}");
    let mut old = FastUpscaler::new(&config).unwrap();
    let mut new = FastUpscaler::new(&FastConfig {
        tile: Some(tile),
        ..config.clone()
    })
    .unwrap();
    let before = pipelined(&mut old, &frames, w, h);
    let after = pipelined(&mut new, &frames, w, h);
    assert!(got[0] == before[0], "frame 0 was redone");
    assert!(got[1..] == after[1..], "the rebuilt network differs");
}

/// Under Auto a GPU that cannot load the model is an error with its own
/// code, for the engine's recovery to act on, not a quiet switch to the
/// CPU.
#[test]
fn auto_reports_a_gpu_that_cannot_load_the_model() {
    let Some(driver) = vulkan(true) else {
        return;
    };
    let fx = fixture();
    let config = FastConfig {
        device: DeviceChoice::Auto,
        driver,
        verify_hashes: false,
        ..FastConfig::new(&fx.model)
    };
    faults::FAIL_GPU_LOAD.with(|fail| fail.set(true));
    let e = FastUpscaler::new(&config).unwrap_err();
    assert_eq!(e.code(), "out_of_memory", "{e}");
    let mut up = FastUpscaler::new(&config).unwrap();
    assert!(up.device().starts_with("Vulkan: "), "{}", up.device());
    let findings = up.setup_findings();
    assert!(
        findings.iter().all(|f| f.code != "gpu_unavailable"),
        "{findings:?}"
    );
}

#[test]
fn a_second_lost_device_ends_the_job() {
    let fx = fixture();
    let mut up = upscaler(&fx, 64, 1);
    with_faults(&up, "devlost@frame0,devlost@frame0");
    let mut out = Vec::new();
    let e = up
        .upscale(&frame(150, 97, 0), 150, 97, &mut out)
        .unwrap_err();
    assert_eq!(e.code(), "device_lost", "{e}");
    assert!(e.to_string().contains("lost twice"), "{e}");
}

#[test]
fn cancelling_stops_between_tiles() {
    let fx = fixture();
    let (w, h) = (400, 300);
    let mut up = upscaler(&fx, 48, 2);
    let token = CancelToken::new();
    up.bind_cancel(token.clone());
    with_faults(&up, "cancel@frame0:tile3");
    let mut out = Vec::new();
    let e = up.process(&frame(w, h, 0), w, h, &mut out).unwrap_err();
    assert_eq!(e.code, "cancelled");
    assert!(token.is_cancelled());
    let ran = up.shared.tiles_run.load(Ordering::Relaxed);
    assert!(ran < 10, "{ran} tiles ran after the cancel");
    // A cancelled job takes no new frames.
    let e = up.process(&frame(w, h, 0), w, h, &mut out).unwrap_err();
    assert_eq!(e.code, "cancelled");
}

#[test]
fn slow_tiles_never_change_the_grid() {
    let fx = fixture();
    let (w, h) = (150, 97);
    let frames: Vec<_> = (0..3).map(|seed| frame(w, h, seed)).collect();
    let mut up = upscaler(&fx, 64, 2);
    // Judge it as a GPU would be judged (the old policy shrank tiles on
    // GPUs only).
    up.gpu_index = Some(0);
    with_faults(&up, "slow@frame0:tile0:3000ms,slow@frame1:tile2:2000ms");
    let got = one_at_a_time(&mut up, &frames, w, h);
    assert_eq!(up.tile(), 64);
    let mut calm = upscaler(&fx, 64, 2);
    assert_eq!(got, one_at_a_time(&mut calm, &frames, w, h));
    let stats = up.stats();
    assert_eq!(stats.slow_tiles, 2);
    assert!(stats.slowest_tile >= Duration::from_secs(3));
    let findings = up.finish();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert_eq!(findings[0].code, "tiles_slow");
    assert_eq!(findings[0].severity, Severity::Notice);
    assert!(
        findings[0].message.contains("--tile 48"),
        "{}",
        findings[0].message
    );
    // On the CPU slow tiles are expected and not reported.
    let mut cpu = upscaler(&fx, 64, 1);
    with_faults(&cpu, "slow@frame0:tile0:3000ms");
    one_at_a_time(&mut cpu, &frames[..1], w, h);
    assert_eq!(cpu.stats().slow_tiles, 1);
    assert!(cpu.finish().is_empty());
}

#[test]
fn a_calmer_tile_halves_the_slowest_tile() {
    let fx = fixture();
    let mut up = upscaler(&fx, 512, 1);
    up.stats.slowest_tile = Duration::from_secs(3);
    // Context 2 on both sides: (512 + 4)² × 0.25 → (258 - 4).
    assert_eq!(up.calmer_tile(), 254);
    up.stats.slowest_tile = Duration::from_millis(100);
    assert_eq!(up.calmer_tile(), 512, "never larger than the tile in use");
    up.stats.slowest_tile = Duration::from_secs(1000);
    assert_eq!(up.calmer_tile(), MIN_TILE);
}

#[test]
fn auto_without_vulkan_runs_on_the_cpu_and_says_so() {
    let fx = fixture();
    let dir = tempfile::tempdir().unwrap();
    let mut up = FastUpscaler::new(&FastConfig {
        driver: VulkanDriver::Path(dir.path().join("no-such-vulkan-driver")),
        verify_hashes: false,
        ..FastConfig::new(&fx.model)
    })
    .unwrap();
    assert_eq!(up.device(), "CPU");
    assert_eq!(up.precision(), Precision::Fp32, "fp32 is the CPU's default");
    let findings = up.setup_findings();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert_eq!(findings[0].code, "gpu_unavailable");
    assert_eq!(findings[0].severity, Severity::Warning);
    assert!(up.setup_findings().is_empty(), "reported once");
    // Asking for a GPU explicitly fails instead.
    let e = FastUpscaler::new(&FastConfig {
        driver: VulkanDriver::Path(dir.path().join("no-such-vulkan-driver")),
        device: DeviceChoice::BestGpu,
        verify_hashes: false,
        ..FastConfig::new(&fx.model)
    })
    .unwrap_err();
    assert_eq!(e.code(), "vulkan_unavailable");
}

/// A driver search that finds nothing it can use.
fn no_driver_found() -> Result<DriverLookup, DriverError> {
    Err(DriverError::NotFound {
        searched: vec![DriverCandidate {
            path: std::env::temp_dir()
                .join("no-such-folder")
                .join("libMoltenVK.dylib"),
            source: DriverSource::Bundled,
            status: CandidateStatus::Missing,
        }],
    })
}

/// `Auto` is resolved by Kinolift's search, and only when the GPU may be
/// used: a run on the CPU searches (and loads) nothing, `Auto` falls back to
/// the CPU saying what was searched, a GPU that was asked for is an error
/// that says the same, and a named driver is never replaced by the search.
#[test]
fn the_driver_search_runs_only_when_the_gpu_may_be_used() {
    let fx = fixture();
    let config = |device| FastConfig {
        device,
        verify_hashes: false,
        ..FastConfig::new(&fx.model)
    };
    let mut cpu = FastUpscaler::with_driver_search(&config(DeviceChoice::Cpu), &|| {
        panic!("a run on the CPU searched for a Vulkan driver")
    })
    .unwrap();
    assert_eq!(cpu.device(), "CPU");
    assert!(cpu.setup_findings().is_empty());

    let mut auto =
        FastUpscaler::with_driver_search(&config(DeviceChoice::Auto), &no_driver_found).unwrap();
    assert_eq!(auto.device(), "CPU");
    let findings = auto.setup_findings();
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert_eq!(findings[0].code, "gpu_unavailable");
    assert!(
        findings[0]
            .message
            .contains("no usable Vulkan driver was found; looked for "),
        "{}",
        findings[0].message
    );

    for device in [DeviceChoice::BestGpu, DeviceChoice::Gpu(0)] {
        let e = FastUpscaler::with_driver_search(&config(device), &no_driver_found).unwrap_err();
        assert!(matches!(e, FastError::Driver(_)), "{device:?}: {e:?}");
        assert_eq!(e.code(), "vulkan_unavailable");
        assert!(e.to_string().contains("libMoltenVK.dylib (missing)"), "{e}");
    }

    let dir = tempfile::tempdir().unwrap();
    let named = dir.path().join("no-such-vulkan-driver");
    let e = FastUpscaler::with_driver_search(
        &FastConfig {
            driver: VulkanDriver::Path(named.clone()),
            ..config(DeviceChoice::BestGpu)
        },
        &|| panic!("a named driver was replaced by the search"),
    )
    .unwrap_err();
    assert!(
        matches!(&e, FastError::Ncnn(kinolift_ncnn::Error::DriverNotFound { path }) if *path == named),
        "{e:?}"
    );
}

/// Left at its default, the driver of a GPU run is the one Kinolift's search
/// finds, as the command line's: ncnn's own search does not know where
/// Kinolift keeps `MoltenVK` on macOS, and opens a bare library name on
/// Windows.
#[test]
fn the_default_driver_is_the_one_kinolift_finds() {
    let Some(driver) = vulkan(false) else {
        return;
    };
    let fx = fixture();
    let up = FastUpscaler::new(&FastConfig {
        device: DeviceChoice::BestGpu,
        verify_hashes: false,
        ..FastConfig::new(&fx.model)
    })
    .unwrap();
    assert!(up.device().starts_with("Vulkan: "), "{}", up.device());
    assert_eq!(up.driver, driver, "a lost device is set up again with it");
}

#[test]
fn the_description_names_model_precision_tile_and_device() {
    let fx = fixture();
    let up = upscaler(&fx, 64, 1);
    let text = up.describe();
    // The tile, so that a run can be repeated with `--tile`.
    assert_eq!(text, "tiny ×2 (fp32, tile 64) on CPU");
    // Release smoke tests check where a run happened by this suffix.
    assert!(text.ends_with(" on CPU"));
    let up = FastUpscaler::new(&FastConfig {
        device: DeviceChoice::Cpu,
        precision: Some(Precision::Fp16),
        verify_hashes: false,
        ..FastConfig::new(&fx.model)
    })
    .unwrap();
    assert_eq!(
        up.describe(),
        "tiny ×2 (fp16, tile 256) on CPU",
        "an explicit choice wins"
    );
    assert_eq!(up.concurrency(), 1);
}

/// Tiles are planned from the bytes the network really stores per element:
/// on the CPU ncnn keeps fp32 blobs even when fp16 is asked for, and a plan
/// at 2 bytes would make tiles twice too large for the memory there is.
#[test]
#[allow(clippy::float_cmp, reason = "whole numbers of bytes, exact in f64")]
fn the_cpu_plan_counts_four_bytes_per_element() {
    let fx = fixture();
    for precision in [None, Some(Precision::Fp16Storage), Some(Precision::Fp16)] {
        let up = FastUpscaler::new(&FastConfig {
            device: DeviceChoice::Cpu,
            precision,
            verify_hashes: false,
            ..FastConfig::new(&fx.model)
        })
        .unwrap();
        assert!(!up.planning.device.on_gpu);
        assert_eq!(
            up.planning.device.element_bytes, 4.0,
            "{precision:?} on the CPU"
        );
    }
}

/// On a GPU with fp16 storage the network stores 2 bytes per element, and
/// the plan counts 2; on one without it, or at fp32, 4.
#[test]
#[allow(clippy::float_cmp, reason = "whole numbers of bytes, exact in f64")]
fn a_gpu_plan_counts_what_the_device_stores() {
    let Some(driver) = vulkan(false) else {
        return;
    };
    let fx = fixture();
    let plan = |precision| {
        let up = FastUpscaler::new(&FastConfig {
            device: DeviceChoice::BestGpu,
            driver: driver.clone(),
            precision: Some(precision),
            verify_hashes: false,
            ..FastConfig::new(&fx.model)
        })
        .unwrap();
        assert!(up.planning.device.on_gpu);
        let (gpu, index) = (up.gpu.as_ref().unwrap(), up.gpu_index.unwrap());
        let fp16_storage = gpu.device(index).unwrap().fp16_storage;
        (up.planning.device.element_bytes, fp16_storage)
    };
    let (planned, fp16_storage) = plan(Precision::Fp16Storage);
    assert_eq!(planned, if fp16_storage { 2.0 } else { 4.0 });
    assert_eq!(plan(Precision::Fp32).0, 4.0);
}

#[test]
fn network_options_follow_the_device() {
    let on_apple = net_options(None, Some(Vendor::Apple));
    assert_eq!(on_apple.precision, Precision::Fp16Storage);
    assert_eq!(on_apple.pending_dispatch_threshold, Some(1 << 20));
    assert_eq!(
        net_options(Some(Precision::Fp16), Some(Vendor::Nvidia)),
        NetOptions {
            precision: Precision::Fp16,
            ..NetOptions::default()
        }
    );
    let on_cpu = net_options(None, None);
    assert_eq!(on_cpu.precision, Precision::Fp32);
    assert_eq!(on_cpu.pending_dispatch_threshold, None);
}

#[test]
fn model_cost_decides_heavy_tiles() {
    // The tiny model costs 81 multiply-accumulates per input pixel, and its
    // largest step reads 3 channels and writes them at 4 positions.
    assert_eq!(
        cost::per_input_pixel(PARAM),
        Some(cost::Cost {
            macs: 81.0,
            elements: 15.0
        })
    );
    let fx = fixture();
    let up = FastUpscaler::new(&FastConfig {
        device: DeviceChoice::Cpu,
        verify_hashes: false,
        ..FastConfig::new(&fx.model)
    })
    .unwrap();
    assert_eq!(up.tile(), 256, "a light model's CPU tile");
}

#[test]
fn blend_weights_are_the_plain_ones_for_this_overlap_rule() {
    // The weights the grid caches are the per-tile raised-cosine weights
    // (normalising changes nothing while overlaps stay pairwise).
    let grid = Grid::new(
        (300, 200),
        96,
        1,
        2,
        Crossfade {
            ramp: Ramp::Cosine,
            trim: 0,
        },
        Window {
            context: 0,
            border: 0,
        },
        None,
    )
    .unwrap();
    let cf = Crossfade {
        ramp: Ramp::Cosine,
        trim: 0,
    };
    for (at, tile) in grid.tiles.iter().enumerate() {
        let (wx, wy) = grid.weights_of(at);
        let scaled = |s: Span| s.scaled(2).weights(&cf);
        assert_eq!(wx, &scaled(tile.x)[..]);
        assert_eq!(wy, &scaled(tile.y)[..]);
    }
}

/// A driver that cannot be used becomes a processor error that carries the
/// advice for that driver problem, not only the advice for its code.
#[test]
fn a_driver_error_keeps_its_advice() {
    let driver = catalog::DriverError::RelativeEnv {
        value: "libvulkan.so.1".into(),
    };
    let hint = driver.hint();
    let error = ProcessorError::from(FastError::Driver(driver));
    assert_eq!(error.code, "vulkan_unavailable");
    assert_eq!(error.hint.as_deref(), Some(hint));
    let other = ProcessorError::from(FastError::Cancelled);
    assert_eq!(other.hint, None);
}

/// The identity a stopped job is resumed by names the model and its
/// weights, and leaves out how the frames are computed: other tiles, other
/// concurrency or another precision is the same processor, other weights or
/// another sidecar setting that changes the picture is not.
#[test]
fn the_identity_is_the_model_not_how_it_runs() {
    let fx = fixture();
    let a = upscaler(&fx, 64, 1);
    let b = FastUpscaler::new(&FastConfig {
        device: DeviceChoice::Cpu,
        tile: Some(32),
        concurrency: Some(3),
        precision: Some(Precision::Fp16Storage),
        verify_hashes: false,
        ..FastConfig::new(&fx.model)
    })
    .unwrap();
    assert_ne!(a.describe(), b.describe());
    assert_eq!(a.identity(), b.identity());
    // Resampling to another size changes the picture; asking for the
    // model's own scale does not resample at all.
    let resized = resizing(&fx, 64, 1, (37, 23), (50, 30));
    assert_ne!(resized.identity(), a.identity());
    assert!(
        resized.identity().contains("to 50×30"),
        "{}",
        resized.identity()
    );
    assert_eq!(
        resizing(&fx, 32, 3, (37, 23), (74, 46)).identity(),
        a.identity()
    );
    assert!(
        a.identity().starts_with("tiny ×2 (model "),
        "{}",
        a.identity()
    );

    // New weights under the same name.
    let dir = fx.model.parent().unwrap();
    let mut bin = std::fs::read(dir.join("tiny.bin")).unwrap();
    bin[8] ^= 1;
    std::fs::write(dir.join("tiny.bin"), &bin).unwrap();
    assert_ne!(upscaler(&fx, 64, 1).identity(), a.identity());
    bin[8] ^= 1;
    std::fs::write(dir.join("tiny.bin"), &bin).unwrap();
    assert_eq!(upscaler(&fx, 64, 1).identity(), a.identity());

    // A sidecar setting that changes the picture.
    let sidecar = std::fs::read_to_string(&fx.model).unwrap();
    std::fs::write(&fx.model, sidecar.replace("\"pad\": 1", "\"pad\": 2")).unwrap();
    assert_ne!(upscaler(&fx, 64, 1).identity(), a.identity());
}

/// The bytes of native-scale output, pinned by SHA-256 before resampling to
/// other sizes existed: a job whose size is the model's own scale must not
/// run a single line of the resampler, so its output stays bit for bit what
/// it was.
#[test]
fn native_scale_output_is_pinned() {
    let fx = fixture();
    let mut all = Vec::new();
    for (w, h) in [(37, 23), (150, 97), (130, 70)] {
        for tile in [48, 64, 512] {
            for concurrency in [1, 3] {
                let mut up = upscaler(&fx, tile, concurrency);
                let frames: Vec<_> = (0..2).map(|seed| frame(w, h, seed)).collect();
                for out in pipelined(&mut up, &frames, w, h) {
                    assert_eq!(out.len(), frame_bytes(2 * w, 2 * h));
                    all.extend_from_slice(&out);
                }
            }
        }
    }
    let digest = kinolift_ncnn::spec::sha256_hex(&all);
    eprintln!("native-scale digest {digest}");
    // ncnn's CPU kernels differ by instruction set, so the bytes are pinned
    // where they were taken: Apple silicon. Elsewhere the tests against the
    // plain algorithm above stand in.
    if cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        assert_eq!(
            digest,
            "4ab0425fe9509c411118283fb33648b120239e22b84879174c54472968b3823b"
        );
    }
}

fn resizing(
    fx: &Fixture,
    tile: u32,
    concurrency: usize,
    from: (u32, u32),
    to: (u32, u32),
) -> FastUpscaler {
    FastUpscaler::new(&FastConfig {
        device: DeviceChoice::Cpu,
        tile: Some(tile),
        concurrency: Some(concurrency),
        verify_hashes: false,
        resize: Some(Resize { from, to }),
        ..FastConfig::new(&fx.model)
    })
    .unwrap()
}

/// The definition of a resized frame, in fp32: the whole frame through the
/// model in one window (mirrored by the model's own padding), and that
/// output resampled to `to` at once.
fn whole_frame_resampled(
    up: &FastUpscaler,
    input: &[u8],
    (w, h): (u32, u32),
    to: (u32, u32),
) -> Vec<f32> {
    let s = up.scale();
    let whole = Tile {
        index: 0,
        x: Span {
            start: 0,
            len: w,
            lead: 0,
            tail: 0,
        },
        y: Span {
            start: 0,
            len: h,
            lead: 0,
            tail: 0,
        },
    };
    let place = up.shared.window.place(&whole, w, h);
    let mut buf = Vec::new();
    tiles::read_window(input, w, h, &place, &mut buf);
    let image = PlanarImage::new(place.width, place.height, 3, buf).unwrap();
    let model = up.model.as_ref().unwrap();
    let out = kinolift_ncnn::run_tile(model.net(), &up.shared.spec, &image).unwrap();
    let taps = (
        resample::AxisTaps::new(w * s, to.0),
        resample::AxisTaps::new(h * s, to.1),
    );
    let mut pixels = Vec::new();
    resample::resample(
        resample::Placed {
            image: &out.image,
            origin: (place.x * i64::from(s), place.y * i64::from(s)),
        },
        (&taps.0, &taps.1),
        (0..to.0, 0..to.1),
        1,
        &mut pixels,
    )
    .unwrap();
    pixels
}

/// Tiled frames resized to sizes other than the model's scale are the whole
/// frame's model output resampled at once, to within one 16-bit level:
/// grids of one tile and of many, odd sizes, shrinking past the model's
/// scale (r > 1, down to below the source), enlarging past it (r < 1), and
/// anamorphic sizes that scale the two axes differently.
#[test]
fn tiled_resizes_are_the_whole_frame_resampled() {
    let fx = fixture();
    let cases = [
        ((130, 70), (195, 105)), // ×1.5: r = 4/3
        ((131, 71), (301, 99)),  // odd, and a different factor per axis
        ((150, 97), (390, 252)), // ×2.6, past the model's ×2: r < 1
        ((150, 97), (100, 64)),  // below the source
        ((120, 80), (240, 135)), // anamorphic: ×2 across, ×1.69 down
        ((37, 23), (55, 35)),    // one small tile
    ];
    for (from, to) in cases {
        let frames: Vec<_> = (0..3).map(|seed| frame(from.0, from.1, seed)).collect();
        for tile in [48, 64, 512] {
            for concurrency in [1, 3] {
                let mut up = resizing(&fx, tile, concurrency, from, to);
                assert_eq!(up.output_size(from.0, from.1), to);
                let got = pipelined(&mut up, &frames, from.0, from.1);
                for (input, out) in frames.iter().zip(&got) {
                    assert_eq!(out.len(), frame_bytes(to.0, to.1));
                    let want = whole_frame_resampled(&up, input, from, to);
                    let plane = (to.0 * to.1) as usize;
                    let mut worst = 0u16;
                    for (i, px) in out.chunks_exact(2).enumerate() {
                        let level = u16::from_le_bytes([px[0], px[1]]);
                        // Packed samples are pixel-interleaved RGB.
                        let (p, c) = (i / 3, i % 3);
                        let v = want[c * plane + p];
                        #[allow(
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss,
                            reason = "clamped"
                        )]
                        let exact = (v * 65_535.0).round().clamp(0.0, 65_535.0) as u16;
                        worst = worst.max(level.abs_diff(exact));
                    }
                    assert!(
                        worst <= 1,
                        "{from:?}→{to:?}, tile {tile}, concurrency {concurrency}: off by {worst} levels"
                    );
                }
                assert!(up.stats().resample_time > Duration::ZERO);
            }
        }
    }
}

/// A shrink so strong that some tiles cover less than one output pixel
/// still gives the whole frame resampled: those tiles add nothing and do
/// not run, and the context their neighbours see does not grow for them.
#[test]
fn tiles_smaller_than_an_output_pixel_are_left_out() {
    let fx = fixture();
    for (from, to, tile) in [
        ((400, 300), (6, 4), 48),
        ((400, 300), (3, 300), 48),
        ((97, 400), (97, 2), 48),
        ((1000, 60), (8, 8), 64),
    ] {
        let up = resizing(&fx, tile, 2, from, to);
        let grid = up.grid_with(from.0, from.1, tile).unwrap();
        assert!(grid.tiles.len() < grid.plan.len(), "{from:?}→{to:?}");
        for at in 0..grid.tiles.len() {
            let (x, y) = grid.out_spans(at);
            assert!(x.len > 0 && y.len > 0, "{from:?}→{to:?}: tile {at}");
        }
        // The window grows by what the taps of the kept tiles read: the
        // Lanczos-3 support, three output pixels each way, in frame pixels.
        let support = |from: u32, to: u32| 3 * from.div_ceil(to) + 2;
        let most = up.shared.window.context + support(from.0, to.0).max(support(from.1, to.1));
        assert!(
            grid.window.context <= most,
            "{from:?}→{to:?}: {:?}, at most {most}",
            grid.window
        );
        let mut up = up;
        let frames: Vec<_> = (0..2).map(|seed| frame(from.0, from.1, seed)).collect();
        let got = pipelined(&mut up, &frames, from.0, from.1);
        for (input, out) in frames.iter().zip(&got) {
            let want = whole_frame_resampled(&up, input, from, to);
            let plane = (to.0 * to.1) as usize;
            for (i, px) in out.chunks_exact(2).enumerate() {
                let level = u16::from_le_bytes([px[0], px[1]]);
                let v = want[(i % 3) * plane + i / 3];
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped"
                )]
                let exact = (v * 65_535.0).round().clamp(0.0, 65_535.0) as u16;
                assert!(level.abs_diff(exact) <= 1, "{from:?}→{to:?}: pixel {i}");
            }
        }
    }
}

/// Resizing keeps every property of the tiled pipeline: pipelined frames
/// give the bytes frames one at a time give, whatever the concurrency.
#[test]
fn resized_frames_do_not_depend_on_the_concurrency() {
    let fx = fixture();
    let (from, to) = ((150, 97), (225, 146));
    let frames: Vec<_> = (0..4).map(|seed| frame(from.0, from.1, seed)).collect();
    let mut plain = resizing(&fx, 48, 1, from, to);
    let want = one_at_a_time(&mut plain, &frames, from.0, from.1);
    for concurrency in [2, 4] {
        for depth in [1, 3] {
            let mut up = resizing(&fx, 48, concurrency, from, to);
            up.depth = depth;
            assert!(pipelined(&mut up, &frames, from.0, from.1) == want);
        }
    }
}

/// The model's own scale given as a size resamples nothing: the upscaler
/// keeps no resize, its grids none, and its bytes are the native ones.
#[test]
fn the_models_own_scale_runs_no_resampling() {
    let fx = fixture();
    let (w, h) = (150, 97);
    let frames: Vec<_> = (0..2).map(|seed| frame(w, h, seed)).collect();
    let mut native = upscaler(&fx, 64, 2);
    let mut same = resizing(&fx, 64, 2, (w, h), (2 * w, 2 * h));
    assert_eq!(same.resize(), None);
    assert!(pipelined(&mut same, &frames, w, h) == pipelined(&mut native, &frames, w, h));
    assert_eq!(same.stats().resample_time, Duration::ZERO);
    assert!(same.grid_with(w, h, 64).unwrap().resize.is_none());
    assert_eq!(same.describe(), native.describe());
}

/// Sizes past twice the model's scale are refused; past its scale they are
/// made, with a notice that the rest is resampling.
#[test]
fn sizes_past_the_model_are_reported_or_refused() {
    let fx = fixture();
    let config = |to| FastConfig {
        device: DeviceChoice::Cpu,
        verify_hashes: false,
        resize: Some(Resize {
            from: (100, 50),
            to,
        }),
        ..FastConfig::new(&fx.model)
    };
    let err = FastUpscaler::new(&config((401, 200))).unwrap_err();
    assert_eq!(err.code(), "invalid_request", "{err}");
    assert!(
        err.to_string().contains("twice the model's own ×2"),
        "{err}"
    );
    let mut past = FastUpscaler::new(&config((400, 200))).unwrap();
    let findings = past.setup_findings();
    let notice = findings
        .iter()
        .find(|f| f.code == "upscale_past_model")
        .unwrap();
    assert_eq!(notice.severity, Severity::Notice);
    assert!(
        notice.message.contains("200×100") && notice.message.contains("400×200"),
        "{}",
        notice.message
    );
    assert!(
        past.describe().starts_with("tiny ×2 resampled to ×4 ("),
        "{}",
        past.describe()
    );
    let mut within = FastUpscaler::new(&config((150, 75))).unwrap();
    assert!(
        within
            .setup_findings()
            .iter()
            .all(|f| f.code != "upscale_past_model")
    );
    assert!(
        within
            .describe()
            .starts_with("tiny ×2 resampled to 150×75 ("),
        "{}",
        within.describe()
    );
    // A frame of another size scales in proportion, within the same limit.
    assert_eq!(within.output_size(200, 100), (300, 150));
    let mut out = Vec::new();
    within.upscale(&frame(40, 20, 0), 40, 20, &mut out).unwrap();
    assert_eq!(out.len(), frame_bytes(60, 30));
}

/// A denoise strength needs a model with a weak-denoise twin.
#[test]
fn a_denoise_strength_needs_a_twin() {
    let fx = fixture();
    let err = FastUpscaler::new(&FastConfig {
        device: DeviceChoice::Cpu,
        denoise: Some(0.5),
        ..FastConfig::new(&fx.model)
    })
    .unwrap_err();
    assert_eq!(err.code(), "invalid_request", "{err}");
    let up = upscaler(&fx, 64, 1);
    assert_eq!(up.denoise(), None);
}
