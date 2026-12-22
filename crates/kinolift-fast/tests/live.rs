//! The fast tier with real models on a real device: the best Vulkan device
//! there is (MoltenVK on macOS; Mesa's lavapipe, a software renderer, on CI),
//! or the CPU on a machine without Vulkan. Skipped when the dev models are
//! missing, unless `KINOLIFT_REQUIRE_LIVE=1`, which also makes a missing
//! Vulkan device an error.
//!
//! The upscaler finds the Vulkan driver itself, as for any caller:
//! `KINOLIFT_VULKAN_DRIVER` if set, else (these are debug builds) the newest
//! `MoltenVK` that `tools/moltenvk/fetch.sh` installed, so a new `MoltenVK`
//! version keeps the tests on the GPU.

#[path = "../../kinolift-media/tests/common/mod.rs"]
mod media;

use kinolift_engine::processor::{BYTES_PER_PIXEL, FrameProcessor, frame_bytes};
use kinolift_engine::{Engine, JobSpec};
use kinolift_fast::{DeviceChoice, FastConfig, FastUpscaler};
use kinolift_media::{CancelToken, FfmpegTools, LocateOptions};
use kinolift_ncnn::Precision;
use std::path::{Path, PathBuf};

fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn require_live() -> bool {
    std::env::var("KINOLIFT_REQUIRE_LIVE").as_deref() == Ok("1")
}

/// A model of the dev pack (`tools/models/fetch-dev-ncnn.sh`).
fn model(name: &str) -> Option<PathBuf> {
    let dir = std::env::var_os("KINOLIFT_DEV_MODELS").map_or_else(
        || workspace().join("third_party/models/realesrgan-ncnn-vulkan-20220424"),
        PathBuf::from,
    );
    installed(&dir, name, "tools/models/fetch-dev-ncnn.sh")
}

/// A model of the general pack (`tools/models/fetch-general.sh`).
fn general_model(name: &str) -> Option<PathBuf> {
    let dir = workspace().join("third_party/models/realesr-general-x4v3");
    installed(&dir, name, "tools/models/fetch-general.sh")
}

/// `<dir>/<name>.json`, or `None` (after reporting) when it is missing.
fn installed(dir: &Path, name: &str, fetch: &str) -> Option<PathBuf> {
    let path = dir.join(format!("{name}.json"));
    if path.is_file() {
        Some(path)
    } else {
        assert!(
            !require_live(),
            "KINOLIFT_REQUIRE_LIVE=1 but {} is missing (run {fetch})",
            path.display()
        );
        eprintln!("SKIP: {} missing", path.display());
        None
    }
}

/// Settings for the best Vulkan device. Named explicitly: under
/// [`DeviceChoice::Auto`] a software renderer such as CI's lavapipe loses to
/// the CPU, and these tests are about Vulkan.
fn config(model: PathBuf, tile: Option<u32>, concurrency: usize) -> FastConfig {
    FastConfig {
        device: DeviceChoice::BestGpu,
        tile,
        concurrency: Some(concurrency),
        ..FastConfig::new(model)
    }
}

/// An upscaler for `config`; on the CPU instead when there is no Vulkan
/// device at all, unless live runs are required.
fn upscaler(config: &FastConfig) -> FastUpscaler {
    match FastUpscaler::new(config) {
        Ok(up) => up,
        Err(e) if e.code() == "vulkan_unavailable" && !require_live() => {
            eprintln!("no Vulkan device ({e}); running on the CPU");
            FastUpscaler::new(&FastConfig {
                device: DeviceChoice::Cpu,
                ..config.clone()
            })
            .unwrap()
        }
        Err(e) => panic!("{e}"),
    }
}

fn on_vulkan(up: &FastUpscaler) -> bool {
    up.device().starts_with("Vulkan")
}

/// A frame with smooth gradients, hard edges and fine texture: what seams
/// and tiling mistakes show up on.
fn test_frame(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(frame_bytes(width, height));
    for y in 0..height {
        for x in 0..width {
            let (fx, fy) = (
                f64::from(x) / f64::from(width),
                f64::from(y) / f64::from(height),
            );
            let ring = ((fx - 0.5).hypot(fy - 0.5) * 40.0).sin() * 0.5 + 0.5;
            let edge = if (x / 23 + y / 17) % 2 == 0 {
                0.85
            } else {
                0.15
            };
            let rgb = [
                fx,
                ring,
                if x > width / 3 && x < 2 * width / 3 {
                    edge
                } else {
                    fy
                },
            ];
            for v in rgb {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "v is in 0..=1"
                )]
                let q = (v * 65535.0).round() as u16;
                out.extend_from_slice(&q.to_le_bytes());
            }
        }
    }
    out
}

fn psnr16(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut sum = 0.0f64;
    for (x, y) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
        let d = f64::from(u16::from_le_bytes([x[0], x[1]]))
            - f64::from(u16::from_le_bytes([y[0], y[1]]));
        sum += d * d;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "sample counts are far below 2^52"
    )]
    let mse = sum / (a.len() / 2) as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (65535.0f64.powi(2) / mse).log10()
    }
}

/// How closely an image upscaled in tiles matches the image upscaled whole.
struct Seams {
    /// PSNR over the whole image, dB.
    overall: f64,
    /// PSNR of the worst single row, where a seam would show, dB.
    worst_row: f64,
    /// Measured on a Vulkan device rather than the CPU.
    vulkan: bool,
}

/// Upscale one frame whole and in small tiles, and compare the two.
fn seam_check(name: &str, precision: Precision, tile: u32) -> Option<Seams> {
    let model = model(name)?;
    let (width, height) = (300, 200);
    let frame = test_frame(width, height);
    let make = |tile| {
        upscaler(&FastConfig {
            precision: Some(precision),
            ..config(model.clone(), Some(tile), 1)
        })
    };
    let (mut whole, mut tiled) = (make(512), make(tile));
    let (mut one_piece, mut in_tiles) = (Vec::new(), Vec::new());
    whole
        .upscale(&frame, width, height, &mut one_piece)
        .unwrap();
    tiled.upscale(&frame, width, height, &mut in_tiles).unwrap();
    let scale = whole.scale();
    assert_eq!(one_piece.len(), frame_bytes(width * scale, height * scale));
    assert_eq!(whole.stats().tiles, 1);
    assert!(tiled.stats().tiles > 4, "{:?}", tiled.stats());
    let row_bytes = (width * scale) as usize * BYTES_PER_PIXEL;
    let worst_row = one_piece
        .chunks_exact(row_bytes)
        .zip(in_tiles.chunks_exact(row_bytes))
        .map(|(x, y)| psnr16(x, y))
        .fold(f64::INFINITY, f64::min);
    let overall = psnr16(&one_piece, &in_tiles);
    eprintln!(
        "{name} {precision:?}: whole vs {} tiles {overall:.1} dB, worst row {worst_row:.1} dB on {}",
        tiled.stats().tiles,
        tiled.device()
    );
    Some(Seams {
        overall,
        worst_row,
        vulkan: on_vulkan(&tiled),
    })
}

/// Check `seams` against the fp16 noise floor of the device they were
/// measured on: `gpu` and `cpu` give the least PSNR over the whole image and
/// in the worst row.
///
/// The floors differ by device. On the CPU, ncnn's fp16 kernels for ARMv8.2
/// (Apple silicon) also do their arithmetic in fp16, and split their sums
/// at a size taken from the CPU's cache, so the noise is larger than on a
/// GPU and varies between CPUs. A seam is no noise: the fp32 test below
/// shows tiling exact to fp32 rounding on every device.
fn assert_no_seams(seams: &Seams, gpu: (f64, f64), cpu: (f64, f64)) {
    let (overall, worst_row) = if seams.vulkan { gpu } else { cpu };
    assert!(
        seams.overall > overall,
        "tiling changed the picture: {:.1} dB",
        seams.overall
    );
    assert!(
        seams.worst_row > worst_row,
        "a seam is visible: worst row {:.1} dB",
        seams.worst_row
    );
}

#[test]
fn tiles_blend_without_seams() {
    // fp16 rounding differs with the tile's shape; that noise is all that
    // separates the two. Measured 55.7 / 52.6 dB on an Apple M3 Ultra's GPU;
    // on the CPU 52.7 / 46.4 dB there and 52.8 / 45.8 dB on GitHub's macOS
    // runner (a virtual machine without a usable GPU).
    let Some(seams) = seam_check("realesr-animevideov3-x2", Precision::Fp16, 96) else {
        return;
    };
    assert_no_seams(&seams, (53.0, 49.0), (50.0, 43.0));
}

#[test]
fn tiles_blend_without_seams_fp32() {
    // With context covering the receptive radius, tiling is exact up to
    // fp32 rounding (measured 122 / 117 dB on a GPU, 115 / 112 dB on the
    // CPU), on every device.
    let Some(seams) = seam_check("realesr-animevideov3-x2", Precision::Fp32, 96) else {
        return;
    };
    assert_no_seams(&seams, (100.0, 90.0), (100.0, 90.0));
}

#[test]
fn tiles_blend_without_seams_heavy_model() {
    // RRDBNet sees far; its measured context of 64 px reaches the fp16
    // noise floor. Measured 49.8 / 46.2 dB on an Apple M3 Ultra's GPU; on
    // the CPU 45.2 / 41.1 dB there and 45.3 / 38.7 dB on GitHub's macOS
    // runner.
    let Some(seams) = seam_check("realesrgan-x4plus", Precision::Fp16, 128) else {
        return;
    };
    assert_no_seams(&seams, (47.0, 43.0), (42.5, 36.0));
}

#[test]
fn results_do_not_depend_on_concurrency() {
    let Some(model) = model("realesr-animevideov3-x2") else {
        return;
    };
    let (width, height) = (256, 160);
    let frame = test_frame(width, height);
    let mut one = upscaler(&config(model.clone(), Some(96), 1));
    let mut many = upscaler(&config(model, Some(96), 4));
    let (mut first, mut second, mut third) = (Vec::new(), Vec::new(), Vec::new());
    one.upscale(&frame, width, height, &mut first).unwrap();
    many.upscale(&frame, width, height, &mut second).unwrap();
    many.upscale(&frame, width, height, &mut third).unwrap();
    assert!(
        first == second && second == third,
        "the same settings must give the same bytes"
    );
}

/// `frames` different frames: the test frame scrolled up a few rows more
/// each time.
fn moving_frames(width: u32, height: u32, frames: usize) -> Vec<Vec<u8>> {
    let first = test_frame(width, height);
    let row = width as usize * BYTES_PER_PIXEL;
    (0..frames)
        .map(|i| {
            let mut frame = first.clone();
            frame.rotate_left(i * 7 * row % first.len());
            frame
        })
        .collect()
}

#[test]
fn pipelined_frames_match_frames_one_at_a_time() {
    let Some(model) = model("realesr-animevideov3-x2") else {
        return;
    };
    let (width, height) = (256, 160);
    let frames = moving_frames(width, height, 5);
    let mut serial = upscaler(&config(model.clone(), Some(96), 1));
    let want: Vec<Vec<u8>> = frames
        .iter()
        .map(|frame| {
            let mut out = Vec::new();
            serial.upscale(frame, width, height, &mut out).unwrap();
            out
        })
        .collect();
    let mut piped = upscaler(&config(model, Some(96), 3));
    let depth = piped.depth();
    if on_vulkan(&piped) {
        assert!(depth > 1, "GPU upscalers take frames in a pipeline");
    }
    let mut got = Vec::new();
    let mut fed = 0;
    while got.len() < frames.len() {
        while fed < frames.len() && fed - got.len() < depth {
            piped.submit(frames[fed].clone(), width, height).unwrap();
            fed += 1;
        }
        let mut out = Vec::new();
        let input = piped.receive(&mut out).unwrap();
        assert!(input == frames[got.len()], "frames come back in order");
        got.push(out);
    }
    for (i, (got, want)) in got.iter().zip(&want).enumerate() {
        assert!(got == want, "frame {i} differs between the two paths");
    }
    assert_eq!(piped.stats().frames, 5);
    assert_eq!(piped.stats().tiles, serial.stats().tiles);
}

#[test]
fn cpu_and_gpu_agree() {
    let Some(model) = model("realesr-animevideov3-x2") else {
        return;
    };
    let (width, height) = (160, 120);
    let frame = test_frame(width, height);
    let mut gpu = upscaler(&FastConfig {
        precision: Some(Precision::Fp32),
        ..config(model.clone(), Some(512), 1)
    });
    if !on_vulkan(&gpu) {
        eprintln!("SKIP: no Vulkan device");
        return;
    }
    let mut cpu = upscaler(&FastConfig {
        device: DeviceChoice::Cpu,
        precision: Some(Precision::Fp32),
        ..config(model, Some(512), 1)
    });
    let (mut vulkan_out, mut reference) = (Vec::new(), Vec::new());
    gpu.upscale(&frame, width, height, &mut vulkan_out).unwrap();
    cpu.upscale(&frame, width, height, &mut reference).unwrap();
    let psnr = psnr16(&vulkan_out, &reference);
    assert!(psnr > 90.0, "fp32 GPU and CPU differ: {psnr:.1} dB");
}

/// Recovery on the real device: the network and (after a loss) the Vulkan
/// instance are rebuilt, and the frame comes out as a fresh upscaler with the
/// smaller tiles makes it.
#[cfg(feature = "fault-injection")]
#[test]
fn recovery_redoes_the_frame_with_smaller_tiles() {
    let Some(model) = model("realesr-animevideov3-x2") else {
        return;
    };
    let (width, height) = (256, 160);
    let frame = test_frame(width, height);
    for (rules, memory_shrinks, device_losses) in
        [("oom@frame0:tile1", 1, 0), ("devlost@frame0:tile2", 0, 1)]
    {
        let mut up = upscaler(&config(model.clone(), Some(128), 2));
        up.inject_faults(rules).unwrap();
        let mut got = Vec::new();
        up.upscale(&frame, width, height, &mut got).unwrap();
        let stats = up.stats();
        assert_eq!(
            (stats.memory_shrinks, stats.device_losses),
            (memory_shrinks, device_losses),
            "{rules}"
        );
        assert!(up.tile() < 128, "{rules}: {}", up.tile());
        let mut fresh = upscaler(&config(model.clone(), Some(up.tile()), 2));
        let mut want = Vec::new();
        fresh.upscale(&frame, width, height, &mut want).unwrap();
        assert!(got == want, "{rules}: the redone frame differs");
        // The rebuilt network keeps working.
        up.upscale(&frame, width, height, &mut got).unwrap();
        assert!(got == want, "{rules}: the next frame differs");
    }
}

#[test]
fn a_whole_job_upscales_and_verifies() {
    let Some(model) = model("realesr-animevideov3-x2") else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let src = media::rich_mkv(dir.path());
    let out = dir.path().join("x2.mkv");
    let engine = Engine::new(FfmpegTools::locate(&LocateOptions::standard()).unwrap());
    let processor = upscaler(&config(model, None, 2));
    let mut events = Vec::new();
    let report = engine
        .run_with(
            &JobSpec::new(&src, &out),
            Box::new(processor),
            &CancelToken::new(),
            &mut |e| events.push(e),
        )
        .unwrap();
    assert!(report.verify.ok, "{report:?}");
    let info = media::stream_info(&out, "v:0", "width,height");
    assert!(
        info.contains("width=640") && info.contains("height=480"),
        "{info}"
    );
    let subs = media::stream_info(&out, "s:0", "codec_name");
    assert!(subs.contains("subrip"), "subtitles must survive: {subs}");
    #[allow(
        clippy::cast_precision_loss,
        reason = "frame counts are far below 2^52"
    )]
    let fps = report.frames as f64 / report.render_s;
    eprintln!(
        "320×240 → 640×480: {} frames at {fps:.1} fps",
        report.frames
    );
}

/// The CPU the digests of [`native_scale_output_of_real_models_is_pinned`]
/// were taken on: ncnn's CPU kernels differ by instruction set, and its
/// fp32 convolutions split their sums at a size taken from the CPU's L2
/// cache (`convolution_im2col_gemm_get_optimal_tile_mnk`), so another CPU,
/// another Apple chip or a virtual machine included, rounds differently.
fn on_the_pinned_cpu() -> bool {
    if !cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        return false;
    }
    std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .is_ok_and(|out| String::from_utf8_lossy(&out.stdout).trim() == "Apple M3 Ultra")
}

/// Real models at their native scale on the CPU in fp32 (deterministic),
/// pinned by SHA-256 before resampling to other sizes existed: a native
/// scale runs no resampling, so the bytes must not change. The general model
/// is pinned at denoise strength 1, its own weights unblended, which is what
/// it ran before denoise strengths existed. Elsewhere than on the pinned
/// CPU the bytes are only required to repeat.
#[test]
fn native_scale_output_of_real_models_is_pinned() {
    let pinned = on_the_pinned_cpu();
    for (name, golden) in [
        (
            "realesr-animevideov3-x2",
            "f5544eec8c2a36985533ebb4983d95dd3226901074e670bcc7a719485f6f0af1",
        ),
        (
            "realesr-animevideov3-x4",
            "d8ffff509e4637656790c81fef33c6b1c60a1c635ca608760c3d3e84f2af9dbb",
        ),
        (
            "realesr-general-x4v3",
            "99e48746b94d29cc0b262bf2950932bb61c764b09cb4bee8547c569b3ab8f643",
        ),
    ] {
        let general = name.starts_with("realesr-general");
        let found = if general {
            general_model(name)
        } else {
            model(name)
        };
        let Some(model) = found else { return };
        let (width, height) = (96, 61);
        let frame = test_frame(width, height);
        let digest = || {
            let mut up = FastUpscaler::new(&FastConfig {
                device: DeviceChoice::Cpu,
                precision: Some(Precision::Fp32),
                tile: Some(48),
                concurrency: Some(2),
                denoise: general.then_some(1.0),
                ..FastConfig::new(model.clone())
            })
            .unwrap();
            assert_eq!(up.denoise(), general.then_some(1.0), "{name}");
            let mut out = Vec::new();
            up.upscale(&frame, width, height, &mut out).unwrap();
            kinolift_ncnn::spec::sha256_hex(&out)
        };
        let first = digest();
        eprintln!("{name} native digest {first}");
        if pinned {
            assert_eq!(first, golden, "{name}");
        } else {
            assert_eq!(digest(), first, "{name}: the same frame gave other bytes");
        }
    }
}

/// The general model blends in its weak-denoise twin at the sidecar's
/// default strength unless told otherwise, and a different strength gives
/// different bytes.
#[test]
fn the_general_model_denoises_by_default() {
    let Some(model) = general_model("realesr-general-x4v3") else {
        return;
    };
    let (width, height) = (64, 40);
    let frame = test_frame(width, height);
    let run = |denoise: Option<f32>| {
        let mut up = FastUpscaler::new(&FastConfig {
            device: DeviceChoice::Cpu,
            precision: Some(Precision::Fp32),
            tile: Some(64),
            concurrency: Some(1),
            denoise,
            ..FastConfig::new(model.clone())
        })
        .unwrap();
        let mut out = Vec::new();
        up.upscale(&frame, width, height, &mut out).unwrap();
        (up.denoise(), out)
    };
    let (default, by_default) = run(None);
    assert_eq!(default, Some(0.5));
    let (half, at_half) = run(Some(0.5));
    assert_eq!(half, Some(0.5));
    assert!(by_default == at_half);
    let (_, at_one) = run(Some(1.0));
    assert!(at_one != at_half);
}
