//! Shared helpers for the live tests and the benchmark: locating dev resources and making
//! deterministic synthetic images.

#![allow(dead_code, reason = "each consumer uses a subset")]

use std::path::{Path, PathBuf};

use kinolift_ncnn::{GpuConfig, GpuInstance, PlanarImage, VulkanDriver};

/// Workspace root (crates/kinolift-ncnn/../..).
pub fn workspace_root() -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    root.canonicalize().unwrap_or(root)
}

/// Directory of the Real-ESRGAN dev models (`tools/models/fetch-dev-ncnn.sh`), or
/// `KINOLIFT_DEV_MODELS`.
pub fn models_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("KINOLIFT_DEV_MODELS").map_or_else(
        || workspace_root().join("third_party/models/realesrgan-ncnn-vulkan-20220424"),
        PathBuf::from,
    );
    dir.join("realesr-animevideov3-x2.json")
        .is_file()
        .then_some(dir)
}

/// Directory of the Real-ESRGAN general models (`tools/models/fetch-general.sh`), or
/// `KINOLIFT_GENERAL_MODELS`.
pub fn general_models_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("KINOLIFT_GENERAL_MODELS").map_or_else(
        || workspace_root().join("third_party/models/realesr-general-x4v3"),
        PathBuf::from,
    );
    dir.join("realesr-general-x4v3.json")
        .is_file()
        .then_some(dir)
}

/// The Vulkan driver to use: `KINOLIFT_VULKAN_DRIVER` if set, else on macOS the `MoltenVK` from
/// `tools/moltenvk/fetch.sh` (passed through ncnn's explicit driver-path API, so no
/// `DYLD_LIBRARY_PATH` is needed), else the system loader.
pub fn gpu_config() -> GpuConfig {
    if std::env::var_os(kinolift_ncnn::DRIVER_ENV).is_some() {
        return GpuConfig {
            driver: VulkanDriver::Auto,
        };
    }
    if cfg!(target_os = "macos") {
        let mvk = workspace_root().join("third_party/moltenvk/1.4.2/libMoltenVK.dylib");
        if mvk.is_file() {
            return GpuConfig {
                driver: VulkanDriver::Path(mvk),
            };
        }
    }
    GpuConfig {
        driver: VulkanDriver::System,
    }
}

/// True when missing resources must fail the run instead of skipping (CI with resources).
pub fn require_live() -> bool {
    std::env::var("KINOLIFT_REQUIRE_LIVE").is_ok_and(|v| v == "1")
}

/// Skip (or fail under `KINOLIFT_REQUIRE_LIVE=1`) with a reason.
pub fn skip(reason: &str) {
    assert!(!require_live(), "KINOLIFT_REQUIRE_LIVE=1 but {reason}");
    eprintln!("SKIP: {reason}");
}

/// The GPU instance, or `None` (after reporting) when Vulkan is unavailable.
pub fn gpu() -> Option<GpuInstance> {
    match GpuInstance::new(&gpu_config()) {
        Ok(g) => Some(g),
        Err(e) => {
            skip(&format!(
                "no Vulkan: {e} (macOS: run tools/moltenvk/fetch.sh)"
            ));
            None
        }
    }
}

/// Deterministic xorshift64* noise in `0..1`.
pub struct Noise(u64);

impl Noise {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    #[allow(clippy::cast_precision_loss, reason = "24 random bits fit f32 exactly")]
    pub fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (v >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// A `w × h` RGB test card: horizontal/vertical/diagonal gradients per channel, a hard-edged
/// square (so the model has edges to sharpen) and ±4 % uniform noise.
#[allow(clippy::cast_precision_loss, reason = "image coordinates are small")]
pub fn test_card(w: u32, h: u32, seed: u64) -> PlanarImage {
    let mut img = PlanarImage::zeros(w, h, 3).unwrap();
    let mut noise = Noise::new(seed);
    let plane = w as usize * h as usize;
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            let in_square = x > w / 3 && x < 2 * w / 3 && y > h / 3 && y < 2 * h / 3;
            let square = f32::from(u8::from(in_square));
            let base = [fx, fy, 0.5 * (fx + fy)];
            let at = y as usize * w as usize + x as usize;
            for (channel, value) in base.iter().enumerate() {
                let jitter = (noise.next_f32() - 0.5) * 0.08;
                img.data_mut()[channel * plane + at] =
                    (0.8 * value + 0.2 * square + jitter).clamp(0.0, 1.0);
            }
        }
    }
    img
}

/// A `w × h` RGB crop of the Mandelbrot set's boundary, smoothly coloured, plus uniform grain of
/// `±grain / 2`: fine detail, soft gradients and texture at every scale, the content where reduced
/// precision costs the most (without grain, flat colours and hard edges like animation; with it,
/// closer to natural footage). Plain f64 arithmetic, so every platform draws the same image.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "image coordinates are small; colours are in 0..1"
)]
pub fn fractal_card(w: u32, h: u32, seed: u64, grain: f64) -> PlanarImage {
    const MAX_ITER: u32 = 256;
    let mut img = PlanarImage::zeros(w, h, 3).unwrap();
    let mut noise = Noise::new(seed);
    let plane = w as usize * h as usize;
    let (cx, cy, span) = (
        -0.743_643_887_037_158_7_f64,
        0.131_825_904_205_311_97_f64,
        0.006_f64,
    );
    for y in 0..h {
        for x in 0..w {
            let re = cx + span * (f64::from(x) / f64::from(w) - 0.5);
            let im = cy + span * (f64::from(y) / f64::from(w) - 0.5 * f64::from(h) / f64::from(w));
            let (mut zr, mut zi, mut n) = (0.0f64, 0.0f64, 0u32);
            while n < MAX_ITER && zr * zr + zi * zi <= 256.0 {
                let t = zr * zr - zi * zi + re;
                zi = 2.0 * zr * zi + im;
                zr = t;
                n += 1;
            }
            // Smooth iteration count, then a cosine palette; the set itself is dark.
            let smooth = if n == MAX_ITER {
                None
            } else {
                let log_zn = (zr * zr + zi * zi).ln() / 2.0;
                Some(
                    f64::from(n) + 1.0
                        - (log_zn / std::f64::consts::LN_2).ln() / std::f64::consts::LN_2,
                )
            };
            let at = y as usize * w as usize + x as usize;
            for (channel, phase) in [0.0f64, 0.33, 0.67].iter().enumerate() {
                let value = smooth.map_or(0.05, |t| {
                    0.5 + 0.45 * (std::f64::consts::TAU * (t / 24.0 + phase)).cos()
                });
                let jitter = f64::from(noise.next_f32() - 0.5) * grain;
                img.data_mut()[channel * plane + at] = (value + jitter).clamp(0.0, 1.0) as f32;
            }
        }
    }
    img
}

/// Samples of `b` that differ from `a` by more than `levels` steps of 8-bit output (`levels`/255).
pub fn count_off_by_more_than(a: &PlanarImage, b: &PlanarImage, levels: f32) -> usize {
    let threshold = levels / 255.0;
    a.data()
        .iter()
        .zip(b.data())
        .filter(|(x, y)| (*x - *y).abs() > threshold)
        .count()
}

/// (max abs diff, PSNR in dB with peak 1.0).
pub fn compare(a: &PlanarImage, b: &PlanarImage) -> (f32, f64) {
    assert_eq!(
        (a.width(), a.height(), a.channels()),
        (b.width(), b.height(), b.channels())
    );
    let mut max = 0.0f32;
    let mut se = 0.0f64;
    for (x, y) in a.data().iter().zip(b.data()) {
        let d = (x - y).abs();
        max = max.max(d);
        se += f64::from(d) * f64::from(d);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "sample counts are far below 2^52"
    )]
    let mse = se / a.data().len() as f64;
    let psnr = if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (1.0 / mse).log10()
    };
    (max, psnr)
}
