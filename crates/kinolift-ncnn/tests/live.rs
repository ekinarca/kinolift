//! Live tests against the real ncnn build, real Real-ESRGAN models and a real Vulkan driver.
//!
//! Resources are found the way a developer sets them up:
//!
//! - ncnn: linked at build time (`tools/ncnn/build.sh`); if this test compiled, it is present.
//! - models: `tools/models/fetch-dev-ncnn.sh` (or `KINOLIFT_DEV_MODELS=<dir>`).
//! - Vulkan: `KINOLIFT_VULKAN_DRIVER`, else on macOS the `MoltenVK` from `tools/moltenvk/fetch.sh`,
//!   else the system loader.
//!
//! A missing resource skips the test with a `SKIP:` line on stderr; `KINOLIFT_REQUIRE_LIVE=1`
//! turns every skip into a failure (for machines that are supposed to have everything).
//!
//! Run with `--nocapture` to see the numbers (GPU/CPU agreement, timings, device table).

mod common;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use common::{compare, count_off_by_more_than, fractal_card, gpu, models_dir, skip, test_card};
use kinolift_ncnn::{
    Backend, DeviceSelection, Error, GpuInstance, ModelSpec, Net, NetOptions, PlanarImage,
    Precision, UpscaleModel,
};

const MODEL: &str = "realesr-animevideov3-x2";

fn sidecar(dir: &Path) -> std::path::PathBuf {
    dir.join(format!("{MODEL}.json"))
}

fn check_output(name: &str, input: &PlanarImage, out: &kinolift_ncnn::TileOutput) {
    assert_eq!(
        (out.image.width(), out.image.height(), out.image.channels()),
        (input.width() * 2, input.height() * 2, 3),
        "{name}: size"
    );
    assert!(
        out.image
            .data()
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "{name}: range"
    );
    // The model's raw output may overshoot slightly (GAN ringing), never wildly.
    assert!(
        out.stats.raw_min > -0.5 && out.stats.raw_max < 1.5,
        "{name}: raw range {:?}",
        out.stats
    );
    eprintln!(
        "{name}: raw output range [{:.4}, {:.4}], {} of {} samples clamped",
        out.stats.raw_min,
        out.stats.raw_max,
        out.stats.clamped,
        out.image.data().len()
    );
}

/// The upscaled image must still look like the input: a 2x box-downsample of the output against
/// the input, PSNR. A model that ran on garbage (wrong range, swapped channels, misaligned crop)
/// fails this long before it fails a NaN check.
fn fidelity_db(input: &PlanarImage, out: &PlanarImage) -> f64 {
    let (w, h) = (input.width(), input.height());
    let mut down = PlanarImage::zeros(w, h, 3).unwrap();
    for c in 0..3 {
        for y in 0..h {
            for x in 0..w {
                let s = out.get(c, 2 * y, 2 * x)
                    + out.get(c, 2 * y, 2 * x + 1)
                    + out.get(c, 2 * y + 1, 2 * x)
                    + out.get(c, 2 * y + 1, 2 * x + 1);
                down.plane_mut(c)[(y * w + x) as usize] = s / 4.0;
            }
        }
    }
    compare(input, &down).1
}

#[test]
fn enumerates_gpus() {
    let Some(gpu) = gpu() else { return };
    let devices = gpu.devices_with_budget().expect("heap budget");
    assert!(!devices.is_empty());
    eprintln!("driver path: {:?}", gpu.driver_path());
    for d in &devices {
        eprintln!(
            "gpu {}: {} | {:?} {:?} 0x{:04x}:0x{:04x} | Vulkan {} | driver {} {} ({}) | local heap {} MiB, budget {:?} MiB | fp16 p/s/a {}/{}/{} | subgroup {} | queues {}",
            d.index,
            d.name,
            d.vendor,
            d.device_type,
            d.vendor_id,
            d.device_id,
            d.api_version,
            d.driver_kind.as_deref().unwrap_or("?"),
            d.driver_version,
            d.driver_name,
            d.device_local_heap_mb,
            d.heap_budget_mb,
            d.fp16_packed,
            d.fp16_storage,
            d.fp16_arithmetic,
            d.subgroup_size,
            d.compute_queue_count
        );
        assert!(!d.name.is_empty());
        assert!(d.heap_budget_mb.is_some_and(|b| b > 0));
        assert_eq!(
            gpu.device_status(d.index).unwrap(),
            kinolift_ncnn::DeviceStatus::Ok
        );
    }
    assert!(gpu.default_device_index() < gpu.device_count());
    assert!(matches!(
        gpu.device(gpu.device_count()),
        Err(Error::InvalidDeviceIndex { .. })
    ));
    // Joining the live instance with the same driver works; JSON round trip of the table.
    let again = GpuInstance::new(&common::gpu_config()).expect("join");
    assert_eq!(again.device_count(), gpu.device_count());
    let json = serde_json::to_string(&devices).unwrap();
    assert!(json.contains("\"heap_budget_mb\""));
}

#[test]
fn gpu_and_cpu_agree_on_a_real_model() {
    let Some(dir) = models_dir() else {
        return skip("dev models missing (run tools/models/fetch-dev-ncnn.sh)");
    };
    let files = ModelSpec::load(&sidecar(&dir)).expect("sidecar");
    files.verify().expect("model hashes");
    let input = test_card(128, 96, 0x5eed);

    // CPU fp32 is the reference.
    let cpu = UpscaleModel::from_files(Backend::Cpu, &NetOptions::reference(), &files, false)
        .expect("cpu load");
    assert_eq!(cpu.net().device(), DeviceSelection::Cpu);
    let cpu_out = cpu.run_tile(&input).expect("cpu run");
    check_output("cpu fp32", &input, &cpu_out);
    let fid = fidelity_db(&input, &cpu_out.image);
    eprintln!("cpu fp32: fidelity (2x box-down vs input) {fid:.2} dB");
    assert!(
        fid > 25.0,
        "upscale does not resemble the input: {fid:.2} dB"
    );

    // The default precision on the CPU is fp32 (fp16 arithmetic there drifts badly).
    let auto = UpscaleModel::from_files(Backend::Cpu, &NetOptions::default(), &files, false)
        .expect("cpu auto load");
    assert_eq!(auto.net().precision(), Precision::Fp32);
    let cpu16 = UpscaleModel::from_files(
        Backend::Cpu,
        &NetOptions::default().with_precision(Precision::Fp16),
        &files,
        false,
    )
    .expect("cpu fp16 load");
    let cpu16_out = cpu16.run_tile(&input).expect("cpu fp16 run");
    let (max16, psnr16) = compare(&cpu_out.image, &cpu16_out.image);
    eprintln!("cpu fp16 vs cpu fp32: max abs diff {max16:.3e}, PSNR {psnr16:.2} dB");

    let Some(gpu) = gpu() else { return };
    let device = gpu.default_device_index();
    let mut storage_out = None;
    for precision in [
        Precision::Fp32,
        Precision::Fp16Storage,
        Precision::Fp16,
        Precision::Auto,
    ] {
        let opts = NetOptions::default().with_precision(precision);
        let model =
            UpscaleModel::from_files(Backend::Vulkan { gpu: &gpu, device }, &opts, &files, false)
                .expect("gpu load");
        assert_eq!(
            model.net().device(),
            DeviceSelection::Vulkan { index: device }
        );
        // fp16 storage halves the blobs, where the device has it.
        let fp16_storage = gpu.device(device).expect("device").fp16_storage;
        assert_eq!(
            model.net().element_bytes(),
            if precision == Precision::Fp32 || !fp16_storage {
                4
            } else {
                2
            },
            "{precision}"
        );
        let out = model.run_tile(&input).expect("gpu run");
        let name = format!("gpu {precision:?}");
        check_output(&name, &input, &out);
        let (max, psnr) = compare(&cpu_out.image, &out.image);
        eprintln!("{name} vs cpu fp32: max abs diff {max:.3e}, PSNR {psnr:.2} dB");
        // Tolerances: fp32 on both sides differs only by summation order and the GPU's fused
        // multiply-add; fp16 storage rounds every intermediate blob to 11 significant bits
        // (relative error 2^-11 ~ 4.9e-4 per layer, accumulating over the model's 18 layers).
        let (max_tol, psnr_tol) = if precision == Precision::Fp32 {
            (2e-3, 60.0)
        } else {
            (0.05, 40.0)
        };
        assert!(
            max <= max_tol && psnr >= psnr_tol,
            "{name}: max {max} (tol {max_tol}), PSNR {psnr} (tol {psnr_tol})"
        );
        match precision {
            Precision::Fp16Storage => storage_out = Some(out.image),
            Precision::Auto => {
                // Auto on Vulkan is fp16 storage with fp32 arithmetic, exactly.
                assert_eq!(model.net().precision(), Precision::Fp16Storage);
                let storage = storage_out.as_ref().expect("fp16 storage ran first");
                let (max, _) = compare(storage, &out.image);
                assert!(max == 0.0, "Auto differs from Fp16Storage by up to {max}");
            }
            _ => {}
        }
    }
}

/// One RRDB model and its fixture: a fractal card of `size`² with `grain`, and the bounds the
/// default precision must meet on the GPU against CPU fp32.
struct RrdbCase {
    name: &'static str,
    size: u32,
    seed: u64,
    grain: f64,
    /// Lowest PSNR, dB.
    min_psnr: f64,
    /// Largest share of output samples off by more than 2/255 and 8/255.
    max_off2: f64,
    max_off8: f64,
}

/// The RRDB models (`realesrgan-x4plus-anime`, `realesrgan-x4plus`): 6 and 23
/// residual-in-residual blocks, where reduced precision costs the most. The anime model gets a
/// clean card (flat colours, hard edges), the photo model a grainy one. The bounds sit between
/// fp16 storage and fp16 arithmetic as measured on an M3 Ultra (README, precision table), with
/// several times fp16 storage's share of off samples as margin for other GPUs:
///
/// | | fp16 storage: PSNR, > 2/255, > 8/255 | fp16 arithmetic (the old default) |
/// |---|---|---|
/// | x4plus-anime | 59.8 dB, 0.23 %, 0.006 % | 50.0 dB, 1.8 %, 0.11 % |
/// | x4plus | 53.0 dB, 1.6 %, 0.0025 % | 43.3 dB, 13.3 %, 0.67 % |
const RRDB: [RrdbCase; 2] = [
    RrdbCase {
        name: "realesrgan-x4plus-anime",
        size: 128,
        seed: 0xa11e,
        grain: 0.0,
        min_psnr: 55.0,
        max_off2: 0.008,
        max_off8: 0.0003,
    },
    RrdbCase {
        name: "realesrgan-x4plus",
        size: 96,
        seed: 0x4b1d,
        grain: 0.04,
        min_psnr: 49.0,
        max_off2: 0.05,
        max_off8: 0.0005,
    },
];

/// One run of `name` on `input` with `options` on `backend`.
fn rrdb_run(
    backend: Backend<'_>,
    options: &NetOptions,
    files: &kinolift_ncnn::ModelFiles,
    input: &PlanarImage,
) -> (Precision, PlanarImage) {
    let model = UpscaleModel::from_files(backend, options, files, false).expect("load");
    let precision = model.net().precision();
    (precision, model.run_tile(input).expect("run").image)
}

/// With the default options the CPU must compute exactly what fp32 computes (the old default,
/// fp16 arithmetic, was off by up to 141/255 on an ARM CPU here: `precision_table`), and the GPU
/// must stay within fp16 storage's rounding, which is what Real-ESRGAN-ncnn-vulkan runs.
#[test]
fn rrdb_models_keep_their_precision_by_default() {
    let Some(dir) = models_dir() else {
        return skip("dev models missing (run tools/models/fetch-dev-ncnn.sh)");
    };
    let gpu = gpu();
    for case in &RRDB {
        let (name, size) = (case.name, case.size);
        let files = ModelSpec::load(&dir.join(format!("{name}.json"))).expect("sidecar");
        let input = fractal_card(size, size, case.seed, case.grain);
        let (_, reference) = rrdb_run(Backend::Cpu, &NetOptions::reference(), &files, &input);

        // CPU: Auto is fp32. The default computes exactly what explicit fp32 computes, and
        // differs from the reference only by Winograd's rounding (the reference turns it off).
        let (precision, cpu) = rrdb_run(Backend::Cpu, &NetOptions::default(), &files, &input);
        assert_eq!(precision, Precision::Fp32, "{name}: CPU default");
        let fp32 = NetOptions::default().with_precision(Precision::Fp32);
        let (max, _) = compare(&rrdb_run(Backend::Cpu, &fp32, &files, &input).1, &cpu);
        assert!(
            max == 0.0,
            "{name}: the CPU default differs from fp32 by up to {max}"
        );
        let (max, psnr) = compare(&reference, &cpu);
        eprintln!(
            "{name} {size}x{size}, CPU default vs CPU fp32 reference: max {max:.2e}, PSNR {psnr:.1} dB"
        );
        assert!(
            max <= 1e-3,
            "{name}: the CPU default is off the reference by up to {max}"
        );

        let Some(gpu) = gpu.as_ref() else { continue };
        let device = gpu.default_device_index();
        let (precision, out) = rrdb_run(
            Backend::Vulkan { gpu, device },
            &NetOptions::default(),
            &files,
            &input,
        );
        assert_eq!(precision, Precision::Fp16Storage, "{name}: GPU default");
        let (max, psnr) = compare(&reference, &out);
        let off2 = count_off_by_more_than(&reference, &out, 2.0);
        let off8 = count_off_by_more_than(&reference, &out, 8.0);
        let samples = out.data().len();
        eprintln!(
            "{name} {size}x{size}, GPU default vs CPU fp32: max {max:.4} ({:.1}/255), \
             PSNR {psnr:.2} dB, {off2} of {samples} samples off by more than 2/255, {off8} by \
             more than 8/255",
            max * 255.0
        );
        #[allow(
            clippy::cast_precision_loss,
            reason = "sample counts are far below 2^52"
        )]
        let share = |n: usize| n as f64 / samples as f64;
        assert!(
            psnr >= case.min_psnr,
            "{name}: GPU default PSNR {psnr:.2} dB (at least {} expected)",
            case.min_psnr
        );
        assert!(
            share(off2) <= case.max_off2 && share(off8) <= case.max_off8,
            "{name}: {off2} (> 2/255) and {off8} (> 8/255) of {samples} samples off"
        );
    }
}

/// Prints the README's precision table: every precision on the CPU and the GPU against CPU fp32,
/// on the RRDB models and the fractal card. `cargo test -p kinolift-ncnn --test live -- --ignored
/// precision_table --nocapture`.
#[test]
#[ignore = "prints the README's precision table; slow on the CPU"]
fn precision_table() {
    let Some(dir) = models_dir() else {
        return skip("dev models missing (run tools/models/fetch-dev-ncnn.sh)");
    };
    let gpu = gpu();
    println!("| Model, input | Backend, precision | max abs diff | PSNR | > 2/255 | > 8/255 |");
    println!("|---|---|---|---|---|---|");
    for case in &RRDB {
        let (name, size) = (case.name, case.size);
        let files = ModelSpec::load(&dir.join(format!("{name}.json"))).expect("sidecar");
        let input = fractal_card(size, size, case.seed, case.grain);
        let (_, reference) = rrdb_run(Backend::Cpu, &NetOptions::reference(), &files, &input);
        let mut rows = Vec::new();
        for precision in [Precision::Fp16Storage, Precision::Fp16] {
            let options = NetOptions::default().with_precision(precision);
            rows.push((
                format!("CPU {precision:?}"),
                rrdb_run(Backend::Cpu, &options, &files, &input).1,
            ));
        }
        if let Some(gpu) = gpu.as_ref() {
            let device = gpu.default_device_index();
            for precision in [Precision::Fp32, Precision::Fp16Storage, Precision::Fp16] {
                let options = NetOptions::default().with_precision(precision);
                rows.push((
                    format!("GPU {precision:?}"),
                    rrdb_run(Backend::Vulkan { gpu, device }, &options, &files, &input).1,
                ));
            }
        }
        for (label, out) in rows {
            let (max, psnr) = compare(&reference, &out);
            println!(
                "| {name}, {size}×{size}, grain {} | {label} | {max:.2e} ({:.1}/255) | {psnr:.1} dB | {} | {} |",
                case.grain,
                max * 255.0,
                count_off_by_more_than(&reference, &out, 2.0),
                count_off_by_more_than(&reference, &out, 8.0),
            );
        }
    }
}

/// The submit threshold (Kinolift's ncnn patch 0001) only decides when recorded GPU work is
/// submitted and waited for; it must never change a result. Thresholds from "after every
/// workgroup" to "never in the middle of the network" give bit-identical tiles.
#[test]
fn pending_dispatch_threshold_never_changes_results() {
    let Some(dir) = models_dir() else {
        return skip("dev models missing");
    };
    let Some(gpu) = gpu() else { return };
    let files = ModelSpec::load(&sidecar(&dir)).unwrap();
    let device = gpu.default_device_index();
    let input = test_card(96, 64, 0x7e57);
    let run = |threshold: Option<u32>| {
        let opts = NetOptions::default().with_pending_dispatch_threshold(threshold);
        let model =
            UpscaleModel::from_files(Backend::Vulkan { gpu: &gpu, device }, &opts, &files, false)
                .expect("gpu load");
        model.run_tile(&input).expect("gpu run").image
    };
    let reference = run(None);
    for threshold in [Some(1), Some(1 << 20), Some(u32::MAX), Some(0)] {
        let (max, _) = compare(&reference, &run(threshold));
        assert!(
            max == 0.0,
            "threshold {threshold:?} changed the result by up to {max}"
        );
    }
    eprintln!("submit thresholds 1, 1<<20, u32::MAX and ncnn's own give identical tiles");
}

/// `run_tile_into` gives `run_tile`'s output bit for bit on real models, into whatever buffer it
/// is handed: with the sidecar's context padding (the tile is padded into a copy) and without it
/// (the tile goes to the model as it is, which is how the fast tier runs its tiles).
#[test]
fn run_tile_into_is_bit_identical_to_run_tile() {
    let Some(dir) = models_dir() else {
        return skip("dev models missing");
    };
    let mut sidecars = vec![sidecar(&dir)];
    match common::general_models_dir() {
        Some(general) => sidecars.push(general.join("realesr-general-x4v3.json")),
        None => skip("general models missing (run tools/models/fetch-general.sh)"),
    }
    let gpu = gpu();
    let mut backends = vec![Backend::Cpu];
    if let Some(g) = gpu.as_ref() {
        backends.push(Backend::Vulkan {
            gpu: g,
            device: g.default_device_index(),
        });
    }
    let input = test_card(96, 64, 0x7175);
    // One buffer for every run, dirty and of the wrong size to begin with.
    let mut buf = vec![f32::NAN; 7];
    for path in &sidecars {
        let files = ModelSpec::load(path).expect("sidecar");
        for &backend in &backends {
            let model = UpscaleModel::from_files(backend, &NetOptions::default(), &files, false)
                .expect("load");
            let padded = model.spec().clone();
            assert!(padded.pad > 0, "{}: the sidecar pads", padded.name);
            let unpadded = ModelSpec {
                pad: 0,
                ..padded.clone()
            };
            for spec in [&padded, &unpadded] {
                let case = format!(
                    "{} pad {} on {:?}",
                    spec.name,
                    spec.pad,
                    backend.selection()
                );
                let want = kinolift_ncnn::run_tile(model.net(), spec, &input).expect("run_tile");
                let stats = kinolift_ncnn::run_tile_into(model.net(), spec, &input, &mut buf)
                    .expect("run_tile_into");
                assert_eq!(stats, want.stats, "{case}");
                assert_eq!(buf.len(), want.image.data().len(), "{case}");
                let differing = buf
                    .iter()
                    .zip(want.image.data())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(differing, 0, "{case}: samples differ from run_tile");
                eprintln!("{case}: run_tile_into matches run_tile bit for bit");
            }
        }
    }
}

#[test]
fn a_shared_net_runs_concurrently() {
    let Some(dir) = models_dir() else {
        return skip("dev models missing");
    };
    let files = ModelSpec::load(&sidecar(&dir)).unwrap();
    let gpu = gpu();
    let mut backends = vec![Backend::Cpu];
    if let Some(g) = gpu.as_ref() {
        backends.push(Backend::Vulkan {
            gpu: g,
            device: g.default_device_index(),
        });
    }
    for backend in backends {
        let model = Arc::new(
            UpscaleModel::from_files(backend, &NetOptions::default(), &files, false).unwrap(),
        );
        let inputs: Vec<PlanarImage> = (0..4).map(|i| test_card(64, 48, 100 + i)).collect();
        let sequential: Vec<PlanarImage> = inputs
            .iter()
            .map(|i| model.run_tile(i).unwrap().image)
            .collect();
        let concurrent: Vec<PlanarImage> = std::thread::scope(|s| {
            let handles: Vec<_> = inputs
                .iter()
                .map(|i| s.spawn(|| model.run_tile(i).unwrap().image))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (k, (a, b)) in sequential.iter().zip(&concurrent).enumerate() {
            let (max, _) = compare(a, b);
            // Same network, same input, same device: bit-identical regardless of threads.
            assert!(
                max == 0.0,
                "{:?} tile {k}: concurrent result differs by {max}",
                backend.selection()
            );
        }
        eprintln!(
            "{}: 4 concurrent tiles on one Net match sequential runs exactly",
            backend.selection()
        );
    }
}

/// The device-lost probe runs `vkDeviceWaitIdle`, which Vulkan only allows while no other thread
/// touches the device's queues. The shim takes every queue from ncnn's pool first; this checks
/// that probing while other threads keep submitting neither deadlocks nor disturbs their results,
/// and that probes from two threads at once do not deadlock each other (on devices with several
/// queues, two probes could otherwise each hold some queues and wait for the rest).
#[test]
fn device_probe_is_safe_during_concurrent_inference() {
    // Workers run a fixed number of tiles; two threads probe for as long as any of them is still
    // running, so probes and submissions genuinely overlap.
    const WORKERS: u32 = 3;
    const RUNS: u32 = 6;
    let Some(dir) = models_dir() else {
        return skip("dev models missing");
    };
    let Some(gpu) = gpu() else { return };
    let files = ModelSpec::load(&sidecar(&dir)).unwrap();
    let device = gpu.default_device_index();
    let model = UpscaleModel::from_files(
        Backend::Vulkan { gpu: &gpu, device },
        &NetOptions::default(),
        &files,
        false,
    )
    .unwrap();
    let input = test_card(64, 48, 42);
    let reference = model.run_tile(&input).unwrap().image;
    let finished = AtomicU32::new(0);
    let probes = std::thread::scope(|s| {
        let workers: Vec<_> = (0..WORKERS)
            .map(|_| {
                s.spawn(|| {
                    for _ in 0..RUNS {
                        let out = model.run_tile(&input).unwrap().image;
                        assert!(compare(&reference, &out).0 == 0.0, "result changed");
                    }
                    finished.fetch_add(1, Ordering::SeqCst);
                })
            })
            .collect();
        let probe = || {
            let mut probes = 0u32;
            while finished.load(Ordering::SeqCst) < WORKERS {
                assert_eq!(
                    gpu.device_status(device).unwrap(),
                    kinolift_ncnn::DeviceStatus::Ok
                );
                probes += 1;
            }
            probes
        };
        let second = s.spawn(probe);
        let probes = probe();
        for w in workers {
            w.join().unwrap();
        }
        probes + second.join().unwrap()
    });
    eprintln!(
        "{probes} device probes interleaved with {} concurrent GPU tiles",
        WORKERS * RUNS
    );
    assert!(probes > 0);
}

#[test]
fn corrupt_models_fail_cleanly() {
    let Some(dir) = models_dir() else {
        return skip("dev models missing");
    };
    let files = ModelSpec::load(&sidecar(&dir)).unwrap();
    let param = std::fs::read_to_string(&files.param_path).unwrap();
    let bin = std::fs::read(&files.bin_path).unwrap();
    let gpu = gpu();
    let mut backends = vec![Backend::Cpu];
    if let Some(g) = gpu.as_ref() {
        backends.push(Backend::Vulkan {
            gpu: g,
            device: g.default_device_index(),
        });
    }
    let opts = NetOptions::default();

    // Corruptions of the real description: each must be a typed error, never a crash or a net
    // that loads and produces garbage.
    let lines: Vec<&str> = param.lines().collect();
    let mut cases: Vec<(&str, String)> = vec![
        ("truncated mid-file", param[..param.len() / 3].to_string()),
        ("bad magic", param.replacen("7767517", "1234567", 1)),
        ("layer count too high", {
            let mut l = lines.clone();
            let counts = format!(
                "{} {}",
                100_000,
                lines[1].split_whitespace().nth(1).unwrap()
            );
            l[1] = &counts;
            l.join("\n")
        }),
        (
            "unknown layer type",
            param.replacen("Convolution", "Convolutoin", 1),
        ),
        (
            "non-numeric parameter",
            param.replacen(" 0=", " 0=banana ", 1),
        ),
    ];
    // A description whose weights no longer line up: change the first conv's output channels.
    if let Some(pos) = param.find(" 0=64") {
        let mut p = param.clone();
        p.replace_range(pos..pos + 5, " 0=65");
        cases.push(("conv shape changed", p));
    }
    for backend in &backends {
        for (what, bad) in &cases {
            let res = Net::from_memory(*backend, &opts, bad, &bin);
            let err = res.expect_err(what);
            assert!(
                matches!(
                    err,
                    Error::ParamLoad { .. }
                        | Error::ModelLoad { .. }
                        | Error::ModelTrailingData { .. }
                ),
                "{} {what}: {err:?}",
                backend.selection()
            );
            eprintln!("{} corrupt param ({what}): {err}", backend.selection());
        }
        // Weights: truncated, empty, with trailing bytes.
        for (what, weights) in [("truncated", &bin[..bin.len() / 2]), ("empty", &bin[..0])] {
            let err = Net::from_memory(*backend, &opts, &param, weights).expect_err(what);
            assert!(matches!(err, Error::ModelLoad { .. }), "{what}: {err:?}");
        }
        let mut long = bin.clone();
        long.extend_from_slice(&[0u8; 16]);
        let err = Net::from_memory(*backend, &opts, &param, &long).expect_err("trailing");
        assert!(matches!(err, Error::ModelTrailingData { .. }), "{err:?}");
        // And the genuine model still loads afterwards (no poisoned global state).
        Net::from_memory(*backend, &opts, &param, &bin).expect("genuine model after failures");
    }
}

#[test]
fn tampered_files_fail_hash_verification() {
    let Some(dir) = models_dir() else {
        return skip("dev models missing");
    };
    let files = ModelSpec::load(&sidecar(&dir)).unwrap();
    let param = std::fs::read_to_string(&files.param_path).unwrap();
    let opts = NetOptions::default();
    // A tampered file is caught by the sidecar hash before ncnn parses it.
    let tmp = std::env::temp_dir().join(format!("kinolift-ncnn-live-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let json = std::fs::read_to_string(sidecar(&dir)).unwrap();
    std::fs::write(tmp.join(format!("{MODEL}.json")), json).unwrap();
    std::fs::write(
        tmp.join(&files.spec.param),
        param.replacen("Convolution", "Convolutoin", 1),
    )
    .unwrap();
    std::fs::copy(&files.bin_path, tmp.join(&files.spec.bin)).unwrap();
    let err = UpscaleModel::load(
        Backend::Cpu,
        &opts,
        &tmp.join(format!("{MODEL}.json")),
        true,
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            Error::Spec(kinolift_ncnn::SpecError::HashMismatch { .. })
        ),
        "{err:?}"
    );
    for f in [
        format!("{MODEL}.json"),
        files.spec.param.clone(),
        files.spec.bin.clone(),
    ] {
        std::fs::remove_file(tmp.join(f)).unwrap();
    }
    std::fs::remove_dir(&tmp).unwrap();
}

#[test]
fn bad_device_requests_are_rejected() {
    let Some(dir) = models_dir() else {
        return skip("dev models missing");
    };
    let Some(gpu) = gpu() else { return };
    let files = ModelSpec::load(&sidecar(&dir)).unwrap();
    let err = UpscaleModel::from_files(
        Backend::Vulkan {
            gpu: &gpu,
            device: 99,
        },
        &NetOptions::default(),
        &files,
        false,
    )
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidDeviceIndex { index: 99, .. }),
        "{err:?}"
    );
    // An explicit, different driver while the instance is alive is a conflict, not a switch.
    let other = kinolift_ncnn::GpuConfig {
        driver: kinolift_ncnn::VulkanDriver::Path(files.param_path.clone()),
    };
    if gpu.driver_path().as_deref() != Some(files.param_path.as_path()) {
        assert!(matches!(
            GpuInstance::new(&other),
            Err(Error::InstanceConflict { .. })
        ));
    }
}

/// No binary may carry a load command for a Vulkan library: the driver is always `dlopen`ed, so
/// Kinolift starts on machines without any Vulkan installed (and then falls back to the CPU).
/// On Apple this relies on the shim's weak `vkGetInstanceProcAddr` (see `shim/kl_shim.cpp`).
#[cfg(target_os = "macos")]
#[test]
fn binaries_do_not_link_any_vulkan_library() {
    let exe = std::env::current_exe().unwrap();
    let out = std::process::Command::new("otool")
        .arg("-L")
        .arg(&exe)
        .output()
        .expect("otool");
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    let offending: Vec<&str> = text
        .lines()
        .filter(|l| l.to_ascii_lowercase().contains("vulkan") || l.contains("MoltenVK"))
        .collect();
    assert!(
        offending.is_empty(),
        "unexpected Vulkan load commands: {offending:?}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn binaries_do_not_link_any_vulkan_library() {
    let exe = std::env::current_exe().unwrap();
    let out = std::process::Command::new("ldd")
        .arg(&exe)
        .output()
        .expect("ldd");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        !text.contains("libvulkan"),
        "unexpected DT_NEEDED on libvulkan: {text}"
    );
}
