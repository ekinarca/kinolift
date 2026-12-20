//! Milliseconds per 256×256 tile with `realesr-animevideov3-x2` (and x4 and `realesrgan-x4plus`
//! when present), GPU vs CPU, at the default precision (fp16 storage on the GPU, fp32 on the CPU)
//! and with fp16 arithmetic for comparison.
//!
//! `cargo bench -p kinolift-ncnn --bench tile_throughput` (release build). Skips cleanly, with a
//! message, when the dev models or a Vulkan driver are missing. Environment:
//! `KINOLIFT_BENCH_ITERS` (default 10), `KINOLIFT_BENCH_TILE` (default 256).

#[path = "../tests/common/mod.rs"]
mod common;

use std::time::{Duration, Instant};

use kinolift_ncnn::{Backend, ModelSpec, NetOptions, Precision, UpscaleModel};

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

fn measure(model: &UpscaleModel, tile: u32, iters: u32) -> (f64, f64, f64) {
    let input = common::test_card(tile, tile, 7);
    // Warm-up: pipeline creation, shader compilation and allocator pools happen on first use.
    for _ in 0..2 {
        model.run_tile(&input).expect("warm-up");
    }
    let mut times: Vec<Duration> = (0..iters)
        .map(|_| {
            let t = Instant::now();
            std::hint::black_box(model.run_tile(&input).expect("run"));
            t.elapsed()
        })
        .collect();
    times.sort();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let mean = times.iter().map(|&d| ms(d)).sum::<f64>() / f64::from(iters);
    (ms(times[0]), ms(times[times.len() / 2]), mean)
}

fn main() {
    // `cargo test --benches` runs this with --bench absent; keep that fast.
    if !std::env::args().any(|a| a == "--bench") {
        eprintln!("tile_throughput: run with `cargo bench` to measure");
        return;
    }
    let Some(dir) = common::models_dir() else {
        eprintln!("SKIP: dev models missing (run tools/models/fetch-dev-ncnn.sh)");
        return;
    };
    let iters = env_u32("KINOLIFT_BENCH_ITERS", 10);
    let tile = env_u32("KINOLIFT_BENCH_TILE", 256);
    let gpu = kinolift_ncnn::GpuInstance::new(&common::gpu_config())
        .map_err(|e| eprintln!("no Vulkan ({e}); CPU only"))
        .ok();
    println!(
        "ncnn {} | tile {tile}x{tile} | {iters} iterations after 2 warm-up runs",
        kinolift_ncnn::ncnn_version()
    );
    if let Some(g) = &gpu {
        let d = g.device(g.default_device_index()).unwrap();
        println!(
            "gpu {}: {} ({}, driver {})",
            d.index, d.name, d.api_version, d.driver_name
        );
    }
    println!(
        "{:<28} {:<30} {:>9} {:>9} {:>9} {:>11}",
        "model", "backend", "min ms", "median", "mean", "Mpx/s out"
    );
    for name in [
        "realesr-animevideov3-x2",
        "realesr-animevideov3-x4",
        "realesrgan-x4plus",
    ] {
        let sidecar = dir.join(format!("{name}.json"));
        let Ok(files) = ModelSpec::load(&sidecar) else {
            continue;
        };
        // The default (Auto) and fp16 arithmetic, on the GPU and on the CPU; the label names the
        // precision the network actually runs at.
        let fp16 = NetOptions::default().with_precision(Precision::Fp16);
        let mut backends = Vec::new();
        if let Some(g) = &gpu {
            let device = g.default_device_index();
            for opts in [NetOptions::default(), fp16] {
                backends.push((
                    format!("vulkan:{device}"),
                    Backend::Vulkan { gpu: g, device },
                    opts,
                ));
            }
        }
        for opts in [NetOptions::default(), fp16] {
            backends.push(("cpu".to_string(), Backend::Cpu, opts));
        }
        for (backend_label, backend, opts) in backends {
            let model = UpscaleModel::from_files(backend, &opts, &files, false).expect("load");
            let label = format!(
                "{backend_label} {}{}",
                format!("{:?}", model.net().precision()).to_lowercase(),
                if opts.precision == Precision::Auto {
                    " (default)"
                } else {
                    ""
                }
            );
            // realesrgan-x4plus on the CPU is slow; fewer iterations keep the run bounded.
            let n = if name == "realesrgan-x4plus" && backend_label == "cpu" {
                iters.min(3)
            } else {
                iters
            };
            let (min, median, mean) = measure(&model, tile, n);
            let out_px = f64::from(tile * files.spec.scale).powi(2);
            println!(
                "{name:<28} {label:<30} {min:>9.2} {median:>9.2} {mean:>9.2} {:>11.2}",
                out_px / median / 1e3
            );
        }
    }
}
