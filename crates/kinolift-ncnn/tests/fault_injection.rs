//! GPU failures, injected through the shim's test hooks (the `fault-injection` feature of
//! `kinolift-ncnn-sys`, enabled for this crate's tests by its dev-dependency):
//!
//! - GPU memory that runs out while a model loads or runs must surface as
//!   [`Error::OutOfMemory`], never as a model that loads without some of its weights or as a tile
//!   of garbage, also when the run is retried while memory is still short. Upstream ncnn drops
//!   most failed Vulkan allocations on the floor; Kinolift's patch 0002 turns them into `-100`.
//!   The first allocations belong to the device itself, which ncnn creates while the model loads;
//!   upstream ncnn crashed when one of those failed, and patch 0002 makes the device unusable
//!   instead ([`Error::VulkanFallback`]).
//! - A driver that rejects the weight upload must be blamed, not the model: the load fails with
//!   [`Error::GpuLoad`] (kind `vulkan_unavailable`, so Auto falls back to the CPU) because the same
//!   files load on the CPU.
//! - A device probe that waits for a busy device must not hold up anything else.
//! - An extraction retried on the extractor whose extraction failed must run the network again:
//!   ncnn keeps the blobs of the failed run (recorded but never computed, or computed for an
//!   earlier picture), and used to hand them out as the result.
//!
//! The hooks and the Vulkan instance are process-wide, so the tests here run one at a time (see
//! [`serial`]), and every scenario runs on a Vulkan instance of its own: blob allocators keep
//! their memory once a tile has run, so only a new instance makes the allocation sequence repeat
//! exactly.

#![allow(unsafe_code, reason = "calls the shim's fault-injection hooks")]

mod common;

use std::sync::mpsc;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use common::{compare, gpu_config, models_dir, skip, test_card};
use kinolift_ncnn::{
    Backend, DeviceStatus, Error, ErrorKind, GpuInstance, Mat, ModelFiles, ModelSpec, NetOptions,
    PlanarImage, UpscaleModel,
};
use kinolift_ncnn_sys as sys;

/// The tests in this binary share the hooks and the Vulkan instance; each holds this for its whole
/// run.
fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    // A test that failed must not fail the others: its instance is gone (dropped while
    // unwinding) and the next scenario installs the hook afresh.
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// From now on, `vkAllocateMemory` calls `skip + 1 ..= skip + count` (counted from 1) fail.
fn fail_allocations(skip: u32, count: u32) {
    // SAFETY: the caller holds a live GPU instance and runs no Vulkan work on other threads.
    let ret = unsafe { sys::kl_test_fail_device_allocations(skip, count) };
    assert_eq!(ret, sys::KL_OK, "installing the allocation hook");
}

/// `vkAllocateMemory` calls since the hook was installed.
fn allocations() -> u32 {
    // SAFETY: reads an atomic counter.
    unsafe { sys::kl_test_device_allocation_count() }
}

/// From now on, `vkQueueSubmit` calls `skip + 1 ..= skip + count` (counted from 1) fail.
fn fail_submits(skip: u32, count: u32) {
    // SAFETY: as for fail_allocations.
    let ret = unsafe { sys::kl_test_fail_queue_submits(skip, count) };
    assert_eq!(ret, sys::KL_OK, "installing the submit hook");
}

/// `vkQueueSubmit` calls since the hook was installed.
fn submits() -> u32 {
    // SAFETY: reads an atomic counter.
    unsafe { sys::kl_test_queue_submit_count() }
}

/// Device probes inside the shim right now.
fn probes_in_flight() -> i32 {
    // SAFETY: reads an atomic counter.
    unsafe { sys::kl_test_device_probes_in_flight() }
}

/// A fresh Vulkan instance, or `None` (after reporting) when Vulkan is unavailable.
fn fresh_gpu() -> Option<GpuInstance> {
    assert!(
        !GpuInstance::is_active(),
        "each scenario needs an instance of its own"
    );
    match GpuInstance::new(&gpu_config()) {
        Ok(gpu) if gpu.device_count() > 0 => Some(gpu),
        Ok(_) => {
            skip("no Vulkan device");
            None
        }
        Err(e) => {
            skip(&format!(
                "no Vulkan: {e} (macOS: run tools/moltenvk/fetch.sh)"
            ));
            None
        }
    }
}

fn load(gpu: &GpuInstance, files: &ModelFiles) -> kinolift_ncnn::Result<UpscaleModel> {
    UpscaleModel::from_files(
        Backend::Vulkan {
            gpu,
            device: gpu.default_device_index(),
        },
        &NetOptions::default(),
        files,
        false,
    )
}

/// The dev model the scenarios run, or `None` (after reporting) when it is missing.
fn dev_model() -> Option<ModelFiles> {
    let Some(dir) = models_dir() else {
        skip("dev models missing (run tools/models/fetch-dev-ncnn.sh)");
        return None;
    };
    Some(ModelSpec::load(&dir.join("realesr-animevideov3-x2.json")).expect("sidecar"))
}

/// What one allocation scenario came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    /// Loading reported the shortage.
    LoadOutOfMemory,
    /// Loading reported that the device could not be set up at all.
    LoadDeviceUnusable,
    /// The model loaded, the first run reported the shortage.
    RunOutOfMemory,
    /// The failures were absorbed (ncnn retried elsewhere); the result is exact.
    Correct,
}

/// A run while allocations may fail: exact, or out of memory, never anything else.
fn checked_run(
    label: &str,
    model: &UpscaleModel,
    input: &PlanarImage,
    reference: &PlanarImage,
) -> Result<(), Error> {
    match model.run_tile(input) {
        Ok(out) => {
            let (max, _) = compare(reference, &out.image);
            assert!(
                max == 0.0,
                "{label}: the run reported success but its tile is off by up to {max}"
            );
            Ok(())
        }
        Err(e @ Error::OutOfMemory { .. }) => Err(e),
        Err(e) => panic!("{label}: the run failed with {e:?}, not as out of memory"),
    }
}

/// Fail allocations `skip + 1 ..= skip + count` on a fresh instance, load the model and run one
/// tile; whatever succeeds must be exact. Run a second tile while the failures still apply (what
/// the out-of-memory ladder does when memory stays short): it too must be exact or out of memory.
/// Then lift the failures: a model that loaded must run correctly again (no poisoned allocator or
/// pipeline state).
fn scenario(
    files: &ModelFiles,
    input: &PlanarImage,
    reference: &PlanarImage,
    skip: u32,
    count: u32,
) -> Outcome {
    let label = match count {
        1 => format!("allocation {} fails", skip + 1),
        u32::MAX => format!("allocations from {} on fail", skip + 1),
        n => format!("allocations {} to {} fail", skip + 1, skip + n),
    };
    let gpu = fresh_gpu().expect("Vulkan was available for the clean run");
    fail_allocations(skip, count);
    let model = match load(&gpu, files) {
        Ok(model) => model,
        Err(Error::OutOfMemory { .. }) => return Outcome::LoadOutOfMemory,
        // The device itself could not be created (its own small buffers failed; upstream ncnn
        // crashed here), or the GPU side of the load failed: reported as a device that cannot be
        // used, which sends Auto to the CPU.
        Err(e @ (Error::VulkanFallback { .. } | Error::GpuLoad { .. })) => {
            assert_eq!(e.kind(), ErrorKind::VulkanUnavailable, "{label}");
            return Outcome::LoadDeviceUnusable;
        }
        Err(e) => panic!("{label}: loading failed with {e:?}, not as out of memory"),
    };
    let outcome = match checked_run(&label, &model, input, reference) {
        Ok(()) => Outcome::Correct,
        Err(_) => Outcome::RunOutOfMemory,
    };
    // Upstream ncnn returned Ok with a black tile here once the first run had failed.
    let _ = checked_run(
        &format!("{label}, retried while the failures still apply"),
        &model,
        input,
        reference,
    );
    fail_allocations(0, 0);
    checked_run(
        &format!("{label}, after the failures stopped"),
        &model,
        input,
        reference,
    )
    .unwrap_or_else(|e| panic!("{label}: run after the failures stopped: {e:?}"));
    outcome
}

#[test]
fn gpu_allocation_failures_are_errors_never_garbage() {
    let _serial = serial();
    let Some(files) = dev_model() else { return };
    let input = test_card(64, 48, 0xfa11);

    // A clean run on a fresh instance: the reference tile, and how many allocations loading
    // (which also creates the VkDevice) and the first run make.
    let Some(gpu) = fresh_gpu() else { return };
    fail_allocations(0, 0);
    let model = load(&gpu, &files).expect("clean load");
    let at_load = allocations();
    let reference = model.run_tile(&input).expect("clean run").image;
    let at_run = allocations() - at_load;
    drop(model);
    drop(gpu);
    eprintln!("clean run: {at_load} device allocations while loading, {at_run} in the first run");
    assert!(
        at_load > 0 && at_run > 0,
        "the hook saw no allocations ({at_load} at load, {at_run} at run)"
    );
    let total = at_load + at_run;
    assert!(
        total <= 256,
        "{total} allocations; the sweep would take too long"
    );

    // Each allocation alone, a window of five (the reviewers' reproduction: the first run fails
    // cleanly, the retry used to come back black), and everything from there on.
    let mut seen = Vec::new();
    for k in 0..total {
        for count in [1, 5, u32::MAX] {
            let outcome = scenario(&files, &input, &reference, k, count);
            eprintln!(
                "allocation {} ({}), {}: {outcome:?}",
                k + 1,
                if k < at_load { "load" } else { "run" },
                match count {
                    1 => "alone",
                    u32::MAX => "and all later",
                    _ => "and the next four",
                }
            );
            seen.push((k, count, outcome));
        }
    }
    // Failing everything from the first run allocation on cannot be absorbed: the run must say
    // so. (Patch 0002 is what turns this from a garbage tile into an error.)
    assert!(
        seen.iter().any(|&(k, count, o)| k == at_load
            && count == u32::MAX
            && o == Outcome::RunOutOfMemory),
        "{seen:?}"
    );
    // Likewise for the weight upload: some load-time failure must be reported while loading.
    assert!(
        seen.iter().any(|&(_, _, o)| o == Outcome::LoadOutOfMemory),
        "{seen:?}"
    );
}

/// A driver that rejects a submission while a model loads (the buggy-driver case of the
/// review: `VK_ERROR_UNKNOWN` from `vkQueueSubmit`) makes ncnn's load fail with a bare `-1`. That
/// used to be reported as a damaged model ("reinstall the model"), which also stopped Auto from
/// trying the CPU. The model is fine (it loads on the CPU), so the device must be blamed.
#[test]
fn gpu_submit_failures_while_loading_are_blamed_on_the_device() {
    let _serial = serial();
    let Some(files) = dev_model() else { return };
    let input = test_card(64, 48, 0x5b);

    let Some(gpu) = fresh_gpu() else { return };
    fail_submits(0, 0);
    let model = load(&gpu, &files).expect("clean load");
    let at_load = submits();
    let reference = model.run_tile(&input).expect("clean run").image;
    drop(model);
    drop(gpu);
    eprintln!("clean run: {at_load} queue submissions while loading");
    assert!(
        (1..=64).contains(&at_load),
        "{at_load} submissions while loading"
    );

    let mut blamed_on_device = 0;
    for k in 0..at_load {
        let label = format!("submission {} fails", k + 1);
        let gpu = fresh_gpu().expect("Vulkan was available for the clean run");
        fail_submits(k, 1);
        match load(&gpu, &files) {
            // The weight upload: the device is at fault, and says so.
            Err(e @ Error::GpuLoad { .. }) => {
                assert_eq!(e.kind(), ErrorKind::VulkanUnavailable, "{label}");
                eprintln!("{label}: {e}");
                blamed_on_device += 1;
            }
            // The device's own setup: ncnn marks it unusable.
            Err(e @ Error::VulkanFallback { .. }) => {
                assert_eq!(e.kind(), ErrorKind::VulkanUnavailable, "{label}");
                eprintln!("{label}: {e}");
            }
            Ok(model) => {
                fail_submits(0, 0);
                let out = model
                    .run_tile(&input)
                    .expect("run after an absorbed failure");
                let (max, _) = compare(&reference, &out.image);
                assert!(
                    max == 0.0,
                    "{label}: loading reported success but the tile is off by up to {max}"
                );
            }
            Err(e) => panic!(
                "{label}: loading failed with {e:?} ({:?}); a driver failure must not be blamed on \
                 the model",
                e.kind()
            ),
        }
        fail_submits(0, 0);
    }
    assert!(
        blamed_on_device > 0,
        "no load-time submission failure was reported as Error::GpuLoad"
    );
}

/// The model's network run once on a new extractor, without the tile runner (no padding, no
/// checks): the output exactly as the network computed it.
fn extraction(model: &UpscaleModel, input: &PlanarImage) -> kinolift_ncnn::Result<PlanarImage> {
    let mut ex = model.net().extractor()?;
    ex.input(&model.spec().input_blob, Mat::from_image(input)?)?;
    ex.extract(&model.spec().output_blob)?.to_image()
}

/// Bit-for-bit the same picture (NaN included, which `compare` cannot see).
fn identical(a: &PlanarImage, b: &PlanarImage) -> bool {
    (a.width(), a.height(), a.channels()) == (b.width(), b.height(), b.channels())
        && a.data()
            .iter()
            .zip(b.data())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Which GPU calls fail while an extraction runs.
#[derive(Debug, Clone, Copy)]
enum Fault {
    /// `vkAllocateMemory` calls `skip + 1 ..= skip + count`.
    Allocations { skip: u32, count: u32 },
    /// `vkQueueSubmit` calls `skip + 1 ..= skip + count`.
    Submits { skip: u32, count: u32 },
}

impl Fault {
    fn install(self) {
        match self {
            Self::Allocations { skip, count } => fail_allocations(skip, count),
            Self::Submits { skip, count } => fail_submits(skip, count),
        }
    }

    fn lift(self) {
        match self {
            Self::Allocations { .. } => fail_allocations(0, 0),
            Self::Submits { .. } => fail_submits(0, 0),
        }
    }

    fn lasts(self) -> bool {
        match self {
            Self::Allocations { count, .. } | Self::Submits { count, .. } => count == u32::MAX,
        }
    }
}

/// On a fresh instance, optionally after a clean extraction of `warm_up` (so that the device's
/// pooled memory holds another picture's blobs, which a retry that does not recompute would hand
/// out), extract `input` on one extractor while `fault` applies. Whatever that extraction returns
/// must be an error or exact. When the fault lasts, extract again on the same extractor while it
/// still applies: an error or exact. Then lift the fault and extract once more on the same
/// extractor: that must succeed, exactly. Returns whether the first extraction failed.
fn retry_scenario(
    files: &ModelFiles,
    input: &PlanarImage,
    warm_up: Option<&PlanarImage>,
    reference: &PlanarImage,
    fault: Fault,
) -> bool {
    let label = format!("{fault:?}");
    let gpu = fresh_gpu().expect("Vulkan was available for the clean run");
    fail_allocations(0, 0);
    fail_submits(0, 0);
    let model = load(&gpu, files).expect("clean load");
    if let Some(picture) = warm_up {
        extraction(&model, picture).expect("warm-up");
    }
    let spec = model.spec();
    let mut ex = model.net().extractor().expect("extractor");
    ex.input(&spec.input_blob, Mat::from_image(input).expect("input"))
        .expect("input");

    let check = |what: &str, result: kinolift_ncnn::Result<Mat>| -> bool {
        match result {
            Ok(mat) => {
                let out = mat.to_image().expect("output");
                assert!(
                    identical(&out, reference),
                    "{label}, {what}: the extraction reported success but its output is off by \
                     up to {}",
                    compare(&out, reference).0
                );
                false
            }
            Err(e) => {
                if matches!(fault, Fault::Allocations { .. }) {
                    assert!(
                        matches!(e, Error::OutOfMemory { .. }),
                        "{label}, {what}: failed with {e:?}, not as out of memory"
                    );
                }
                eprintln!("{label}, {what}: {e}");
                true
            }
        }
    };

    fault.install();
    let failed = check("first extraction", ex.extract(&spec.output_blob));
    if fault.lasts() {
        check(
            "retried while the fault still applies",
            ex.extract(&spec.output_blob),
        );
    }
    fault.lift();
    let retry = ex.extract(&spec.output_blob).unwrap_or_else(|e| {
        panic!("{label}: the retry on the same extractor failed after the fault was lifted: {e:?}")
    });
    let retry = retry.to_image().expect("output");
    assert!(
        identical(&retry, reference),
        "{label}: the retry on the same extractor returned an output off by up to {} (blobs left \
         over from the failed extraction)",
        compare(&retry, reference).0
    );
    failed
}

/// ncnn's extractor caches every blob it has computed, or set up to compute: after a failed
/// extraction it keeps blobs whose GPU work was recorded but never ran, or whose memory could not
/// be allocated, and a second `extract` on the same extractor returned them as the result, with
/// `Ok`. Retried on the same extractor, an extraction must run the network again: on every
/// allocation and every submission of a run, failing alone or for good, the retry is an error or
/// exact, and exact once the failures stop.
#[test]
fn a_failed_extraction_is_redone_when_retried_on_the_same_extractor() {
    let _serial = serial();
    let Some(files) = dev_model() else { return };
    let input = test_card(64, 48, 0x7e7);
    let other = test_card(64, 48, 0x0dd);

    // The reference, and how many allocations a first extraction on a fresh instance makes and
    // how many submissions one makes once the device's pools hold another picture's blobs.
    let Some(gpu) = fresh_gpu() else { return };
    let model = load(&gpu, &files).expect("clean load");
    fail_allocations(0, 0);
    let reference = extraction(&model, &input).expect("clean extraction");
    let cold_allocations = allocations();
    let warm = extraction(&model, &other).expect("clean extraction of the other picture");
    fail_submits(0, 0);
    let again = extraction(&model, &input).expect("clean extraction after another picture");
    let warm_submits = submits();
    drop(model);
    drop(gpu);
    eprintln!(
        "clean extraction: {cold_allocations} device allocations on a fresh instance, \
         {warm_submits} queue submissions after another picture"
    );
    assert!(
        identical(&again, &reference),
        "extractions are not deterministic"
    );
    assert!(
        !identical(&warm, &reference),
        "the two pictures give the same output, so stale blobs would go unnoticed"
    );
    assert!(
        (1..=64).contains(&cold_allocations) && (1..=64).contains(&warm_submits),
        "{cold_allocations} allocations, {warm_submits} submissions"
    );

    let mut failures = (0, 0);
    for skip in 0..cold_allocations {
        for count in [1, u32::MAX] {
            let fault = Fault::Allocations { skip, count };
            failures.0 += usize::from(retry_scenario(&files, &input, None, &reference, fault));
        }
    }
    for skip in 0..warm_submits {
        for count in [1, u32::MAX] {
            let fault = Fault::Submits { skip, count };
            failures.1 += usize::from(retry_scenario(
                &files,
                &input,
                Some(&other),
                &reference,
                fault,
            ));
        }
    }
    // Otherwise the sweep never exercised a retry after a failure.
    assert!(
        failures.0 > 0 && failures.1 > 0,
        "first extractions that failed: {} on allocations, {} on submissions",
        failures.0,
        failures.1
    );
}

/// A device's queues, held by the test until dropped (also while a failed assertion unwinds).
struct HeldQueues;

impl HeldQueues {
    fn take(device: u32) -> Self {
        let index = i32::try_from(device).expect("device index");
        // SAFETY: the caller holds a live GPU instance; the device exists.
        let ret = unsafe { sys::kl_test_hold_device_queues(index) };
        assert_eq!(ret, sys::KL_OK, "holding the device's queues");
        Self
    }
}

impl Drop for HeldQueues {
    fn drop(&mut self) {
        // SAFETY: gives back what take() held; the instance outlives self (declared before it).
        unsafe { sys::kl_test_release_device_queues() };
    }
}

/// `device_status` waits for every queue of the device (the external synchronisation
/// `vkDeviceWaitIdle` needs), which can take as long as the GPU work in flight, or for ever on a
/// hung device. It must do that without holding this crate's process-wide lock: device queries,
/// heap budgets and instance guards on other threads go on meanwhile.
#[test]
fn a_waiting_device_probe_holds_up_nothing_else() {
    let _serial = serial();
    let Some(gpu) = fresh_gpu() else { return };
    let device = gpu.default_device_index();
    // Create the device's VkDevice (the hold and the probe both need it).
    gpu.heap_budget_mb(device).expect("heap budget");

    // Guards for the two threads, cloned now: from here on this thread must not take the
    // process-wide lock itself, or a regression would hang the test instead of failing it.
    let (prober_gpu, checker_gpu) = (gpu.clone(), gpu.clone());

    // Busy device: every queue taken. The probe waits for them inside the shim.
    let held = HeldQueues::take(device);
    let prober = thread::spawn(move || prober_gpu.device_status(device));
    let deadline = Instant::now() + Duration::from_secs(30);
    while probes_in_flight() == 0 {
        assert!(Instant::now() < deadline, "the probe never started");
        thread::sleep(Duration::from_millis(1));
    }

    // Everything that takes the process-wide lock, on another thread, with a deadline.
    let (tx, rx) = mpsc::channel();
    let checker = thread::spawn(move || {
        let gpu = checker_gpu;
        let devices = gpu.devices().len();
        let count = gpu.device_count();
        let named = gpu.device(device).map(|d| d.name);
        let _ = gpu.driver_path();
        let preferred = gpu.default_device_index();
        let budget = gpu.heap_budget_mb(device);
        let joined = GpuInstance::new(&gpu_config()).map(|g| g.device_count());
        drop(gpu.clone());
        let active = GpuInstance::is_active();
        let _ = tx.send((devices, count, named, preferred, budget, joined, active));
    });
    let answered = rx.recv_timeout(Duration::from_secs(20));
    let probe_was_waiting = probes_in_flight() == 1;

    // Let the probe finish, whatever happened, before asserting anything.
    drop(held);
    let status = prober.join().expect("probe thread");
    checker.join().expect("checker thread");

    let (devices, count, named, preferred, budget, joined, active) = answered.expect(
        "device queries waited for a device probe: device_status held the process-wide lock \
         across its blocking Vulkan call",
    );
    assert!(
        probe_was_waiting,
        "the probe returned while the queues were held"
    );
    assert_eq!(devices, usize::try_from(count).unwrap());
    assert!(named.is_ok() && preferred < count && active);
    assert!(budget.as_ref().is_ok_and(|&mb| mb > 0), "{budget:?}");
    assert_eq!(joined.expect("joining the instance"), count);
    assert_eq!(status.expect("probe"), DeviceStatus::Ok);
    drop(gpu);
}
