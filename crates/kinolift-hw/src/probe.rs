//! The live probe: run every source for this OS in parallel, each on its
//! own thread with a deadline, and turn whatever comes back into
//! [`Observations`].
//!
//! A source that panics, fails or misses its deadline becomes a
//! [`ProbeWarning`] and a [`SourceReport`]; it never fails the probe. A
//! source thread that misses its deadline is left to finish on its own
//! (Rust cannot kill a thread); its result is discarded.

use crate::merge::assemble;
use crate::observe::{HostInfo, Observations};
use crate::report::{
    Arch, CpuInfo, HardwareReport, MemoryInfo, OsFamily, OsInfo, ProbeWarning, SourceKind,
    SourceOutcome, SourceReport, WarningCode,
};
use crate::sources;
use serde::{Deserialize, Serialize};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Probe settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProbeOptions {
    /// The Vulkan driver the fast tier is configured with, so that the
    /// report's Vulkan devices and indices are the fast tier's. Find it the
    /// way the fast tier does, never by hand: for Kinolift, call
    /// `kinolift_fast::catalog::locate_vulkan_driver()` once and pass the
    /// file it found (`DriverLookup::path()`), or, when it found none, the
    /// path that is not a file which `DriverError::stand_in()` gives (the
    /// one `kinolift_fast::vulkan_driver()` hands the fast tier then). That
    /// leaves the report without Vulkan devices, as the fast tier is then
    /// left without Vulkan.
    ///
    /// `None` runs ncnn's own search, which is right only when the lookup
    /// leaves the choice to the system (it finds no file, on Linux and the
    /// other Unix systems without `KINOLIFT_VULKAN_DRIVER`): a driver the
    /// lookup finds, such as the `MoltenVK` bundled with the macOS app, is
    /// one ncnn's own search does not find. A named driver that exists but
    /// does not load is reported and ends the search, as it does in ncnn:
    /// no other library is tried in its place.
    pub vulkan_loader: Option<PathBuf>,
    /// Skip the slow probes (Vulkan instance creation and `nvidia-smi`).
    pub quick: bool,
    /// Deadline for each source.
    pub source_timeout: Duration,
    /// Deadline for each subprocess fallback.
    pub subprocess_timeout: Duration,
    /// Root of the filesystem that holds `sys/`, `proc/` and `dev/` (Linux).
    pub sysfs_root: PathBuf,
}

impl Default for ProbeOptions {
    fn default() -> Self {
        Self {
            vulkan_loader: None,
            quick: false,
            source_timeout: Duration::from_secs(5),
            subprocess_timeout: Duration::from_secs(3),
            sysfs_root: PathBuf::from("/"),
        }
    }
}

/// What a source thread sends back.
#[derive(Default)]
struct Outcome {
    obs: Observations,
    host: Option<HostInfo>,
}

type Job = Box<dyn FnOnce() -> Outcome + Send + 'static>;

fn report(
    source: SourceKind,
    outcome: SourceOutcome,
    started: Instant,
    devices: usize,
) -> SourceReport {
    SourceReport {
        source,
        outcome,
        duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        devices: u32::try_from(devices).unwrap_or(u32::MAX),
    }
}

fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_owned())
}

fn host_job() -> Outcome {
    let started = Instant::now();
    let (host, warnings) = sources::host::collect();
    let mut obs = Observations {
        warnings,
        ..Observations::default()
    };
    obs.sources
        .push(report(SourceKind::Host, SourceOutcome::Ok, started, 0));
    Outcome {
        obs,
        host: Some(host),
    }
}

#[cfg(target_os = "linux")]
fn sysfs_job(root: PathBuf) -> Outcome {
    let started = Instant::now();
    let fs = sources::fsview::RealFs::new(root);
    let (snap, warnings) = sources::sysfs::read_sysfs(&fs);
    let mut obs = Observations {
        warnings,
        ..Observations::default()
    };
    obs.sources.push(report(
        SourceKind::Sysfs,
        SourceOutcome::Ok,
        started,
        snap.pci.len(),
    ));
    let kfd = if snap.kfd_present || !snap.kfd_nodes.is_empty() {
        SourceOutcome::Ok
    } else {
        SourceOutcome::Unavailable
    };
    obs.sources
        .push(report(SourceKind::Kfd, kfd, started, snap.kfd_nodes.len()));
    let nv = if snap.nvidia_driver_version.is_some() {
        SourceOutcome::Ok
    } else {
        SourceOutcome::Unavailable
    };
    obs.sources.push(report(
        SourceKind::ProcNvidia,
        nv,
        started,
        snap.nvidia_gpus.len(),
    ));
    obs.sysfs = Some(snap);
    Outcome { obs, host: None }
}

/// NVML, then `nvidia-smi` when NVML gave nothing.
#[cfg(any(target_os = "linux", windows))]
fn nvidia_job(quick: bool, limit: Duration) -> Outcome {
    let mut obs = Observations::default();
    let started = Instant::now();
    let nvml_ok = match sources::nvml::collect() {
        Ok((snap, warnings)) => {
            obs.sources.push(report(
                SourceKind::Nvml,
                SourceOutcome::Ok,
                started,
                snap.devices.len(),
            ));
            obs.warnings.extend(warnings);
            let any = !snap.devices.is_empty();
            obs.nvml = Some(snap);
            any
        }
        Err(f) => {
            let outcome = if f.unavailable {
                SourceOutcome::Unavailable
            } else {
                SourceOutcome::Failed
            };
            obs.sources
                .push(report(SourceKind::Nvml, outcome, started, 0));
            // A missing NVML on a machine without NVIDIA hardware is normal
            // and not worth a warning.
            if !f.unavailable {
                obs.warnings.push(f.warning);
            }
            false
        }
    };
    let smi_started = Instant::now();
    // nvidia-smi only fills in for a missing NVML, and is slow.
    if nvml_ok || quick {
        obs.sources.push(report(
            SourceKind::NvidiaSmi,
            SourceOutcome::Skipped,
            smi_started,
            0,
        ));
    } else {
        match sources::nvidia_smi::query(limit) {
            Ok((gpus, warnings)) => {
                obs.sources.push(report(
                    SourceKind::NvidiaSmi,
                    SourceOutcome::Ok,
                    smi_started,
                    gpus.len(),
                ));
                obs.warnings.extend(warnings);
                obs.nvidia_smi = gpus;
            }
            Err(w) => {
                let outcome = match w.code {
                    WarningCode::LibraryNotFound => SourceOutcome::Unavailable,
                    WarningCode::TimedOut => SourceOutcome::TimedOut,
                    _ => SourceOutcome::Failed,
                };
                obs.sources
                    .push(report(SourceKind::NvidiaSmi, outcome, smi_started, 0));
                if outcome != SourceOutcome::Unavailable {
                    obs.warnings.push(w);
                }
            }
        }
    }
    Outcome { obs, host: None }
}

#[cfg(windows)]
fn dxgi_job() -> Outcome {
    let started = Instant::now();
    let mut obs = Observations::default();
    match sources::dxgi::collect() {
        Ok((adapters, warnings)) => {
            obs.sources.push(report(
                SourceKind::Dxgi,
                SourceOutcome::Ok,
                started,
                adapters.len(),
            ));
            obs.warnings.extend(warnings);
            obs.dxgi = adapters;
        }
        Err(f) => {
            obs.sources
                .push(report(SourceKind::Dxgi, SourceOutcome::Failed, started, 0));
            obs.warnings.push(f.warning);
        }
    }
    Outcome { obs, host: None }
}

#[cfg(target_os = "macos")]
fn metal_job() -> Outcome {
    let started = Instant::now();
    let metal = sources::metal::collect();
    let mut obs = Observations::default();
    let outcome = if metal.is_empty() {
        SourceOutcome::Unavailable
    } else {
        SourceOutcome::Ok
    };
    obs.sources
        .push(report(SourceKind::Metal, outcome, started, metal.len()));
    if metal
        .iter()
        .any(|m| m.gpu_cores.is_some() || m.pci_device_id.is_some())
    {
        obs.sources.push(report(
            SourceKind::Iokit,
            SourceOutcome::Ok,
            started,
            metal.len(),
        ));
    }
    obs.metal = metal;
    Outcome { obs, host: None }
}

fn vulkan_job(loader: Option<&Path>) -> Outcome {
    let started = Instant::now();
    let mut obs = Observations::default();
    match sources::vulkan::enumerate(loader, OsFamily::current()) {
        Ok(e) => {
            obs.sources.push(report(
                SourceKind::Vulkan,
                SourceOutcome::Ok,
                started,
                e.devices.len(),
            ));
            obs.warnings.extend(e.warnings);
            obs.vulkan = e.devices;
            obs.vulkan_library = Some(e.library);
        }
        Err(f) => {
            let outcome = if f.unavailable {
                SourceOutcome::Unavailable
            } else {
                SourceOutcome::Failed
            };
            obs.sources
                .push(report(SourceKind::Vulkan, outcome, started, 0));
            obs.warnings.extend(f.earlier_warnings);
            obs.warnings.push(f.warning);
            obs.vulkan_library = f.library;
        }
    }
    Outcome { obs, host: None }
}

/// The jobs for this OS: (the source reported if the job dies, job).
fn jobs(opts: &ProbeOptions) -> Vec<(SourceKind, Job)> {
    let mut v: Vec<(SourceKind, Job)> = vec![(SourceKind::Host, Box::new(host_job))];
    #[cfg(target_os = "linux")]
    {
        let root = opts.sysfs_root.clone();
        v.push((SourceKind::Sysfs, Box::new(move || sysfs_job(root))));
    }
    #[cfg(any(target_os = "linux", windows))]
    {
        let (quick, limit) = (opts.quick, opts.subprocess_timeout);
        v.push((SourceKind::Nvml, Box::new(move || nvidia_job(quick, limit))));
    }
    #[cfg(windows)]
    v.push((SourceKind::Dxgi, Box::new(dxgi_job)));
    #[cfg(target_os = "macos")]
    v.push((SourceKind::Metal, Box::new(metal_job)));
    if !opts.quick {
        let loader = opts.vulkan_loader.clone();
        v.push((
            SourceKind::Vulkan,
            Box::new(move || vulkan_job(loader.as_deref())),
        ));
    }
    v
}

/// Host facts that need no OS query, for when the host source dies.
fn fallback_host() -> HostInfo {
    let arch = Arch::current();
    HostInfo {
        os: OsInfo {
            family: OsFamily::current(),
            name: std::env::consts::OS.to_owned(),
            version: None,
            build: None,
            kernel: None,
            process_arch: arch,
            machine_arch: arch,
            translated: false,
        },
        cpu: CpuInfo {
            brand: "unknown CPU".to_owned(),
            vendor: None,
            arch,
            physical_cores: None,
            logical_cores: std::thread::available_parallelism()
                .ok()
                .and_then(|n| u32::try_from(n.get()).ok())
                .unwrap_or(1),
            performance_cores: None,
            efficiency_cores: None,
            frequency_mhz: None,
            features: sources::host::cpu_features(),
        },
        memory: MemoryInfo {
            total_bytes: 0,
            available_bytes: 0,
            swap_total_bytes: 0,
            cgroup_limit_bytes: None,
        },
    }
}

/// Run every source and return the raw observations. Never panics.
pub fn collect(opts: &ProbeOptions) -> (HostInfo, Observations) {
    let mut obs = Observations::default();
    let mut host = None;
    let started = Instant::now();
    let mut pending = Vec::new();
    for (kind, job) in jobs(opts) {
        let (tx, rx) = mpsc::sync_channel::<Result<Outcome, String>>(1);
        let spawned = std::thread::Builder::new()
            .name(format!("kinolift-hw-{kind:?}").to_ascii_lowercase())
            .spawn(move || {
                let r = catch_unwind(AssertUnwindSafe(job)).map_err(|p| panic_message(p.as_ref()));
                // The receiver may have given up on us; that is fine.
                let _ = tx.send(r);
            });
        match spawned {
            Ok(_) => pending.push((kind, rx)),
            Err(e) => {
                obs.sources
                    .push(report(kind, SourceOutcome::Failed, started, 0));
                obs.warnings.push(ProbeWarning::new(
                    kind,
                    WarningCode::InitFailed,
                    format!("could not start probe thread: {e}"),
                ));
            }
        }
    }
    if opts.quick {
        obs.sources.push(report(
            SourceKind::Vulkan,
            SourceOutcome::Skipped,
            started,
            0,
        ));
    }
    // `checked_add`: a deserialised `source_timeout` may be arbitrarily
    // large; `recv_timeout` itself waits without a deadline on overflow.
    let deadline = started.checked_add(opts.source_timeout);
    for (kind, rx) in pending {
        let left = deadline.map_or(opts.source_timeout, |d| {
            d.saturating_duration_since(Instant::now())
        });
        match rx.recv_timeout(left) {
            Ok(Ok(out)) => {
                let o = out.obs;
                if out.host.is_some() {
                    host = out.host;
                }
                if o.sysfs.is_some() {
                    obs.sysfs = o.sysfs;
                }
                if o.nvml.is_some() {
                    obs.nvml = o.nvml;
                }
                obs.dxgi.extend(o.dxgi);
                obs.nvidia_smi.extend(o.nvidia_smi);
                obs.vulkan.extend(o.vulkan);
                if o.vulkan_library.is_some() {
                    obs.vulkan_library = o.vulkan_library;
                }
                obs.metal.extend(o.metal);
                obs.sources.extend(o.sources);
                obs.warnings.extend(o.warnings);
            }
            Ok(Err(msg)) => {
                obs.sources
                    .push(report(kind, SourceOutcome::Failed, started, 0));
                obs.warnings.push(ProbeWarning::new(
                    kind,
                    WarningCode::Panicked,
                    format!("probe panicked: {msg}"),
                ));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                obs.sources
                    .push(report(kind, SourceOutcome::TimedOut, started, 0));
                obs.warnings.push(ProbeWarning::new(
                    kind,
                    WarningCode::TimedOut,
                    format!("no answer within {} ms", opts.source_timeout.as_millis()),
                ));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                obs.sources
                    .push(report(kind, SourceOutcome::Failed, started, 0));
                obs.warnings.push(ProbeWarning::new(
                    kind,
                    WarningCode::Panicked,
                    "probe thread ended without a result",
                ));
            }
        }
    }
    let host = host.unwrap_or_else(fallback_host);
    obs.sources.sort_by_key(|s| s.source);
    (host, obs)
}

/// Probe the machine. Never panics and never fails: every problem is a
/// warning in the report. Bounded by [`ProbeOptions::source_timeout`].
pub fn probe(opts: &ProbeOptions) -> HardwareReport {
    let (host, obs) = collect(opts);
    assemble(host, &obs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huge_timeouts_do_not_overflow() {
        let opts = ProbeOptions {
            quick: true,
            source_timeout: Duration::MAX,
            subprocess_timeout: Duration::MAX,
            ..ProbeOptions::default()
        };
        let report = probe(&opts);
        assert!(report.source(SourceKind::Host).is_some());
    }
}
