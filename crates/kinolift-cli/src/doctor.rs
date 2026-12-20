//! `kinolift doctor`: what this machine can do, and whether jobs can run.
//!
//! The hardware crate recommends devices for both restoration tiers of the
//! product plan. This version runs the fast tier only, so the report shows
//! the fast tier's half of the recommendation and lists the quality tier as
//! planned: nothing here may suggest it can be used today. (The hardware
//! report itself is complete, so the quality tier's assessment can still be
//! worked out from a shared report.)

use crate::exit;
use crate::fmt;
use crate::hints;
use crate::models_cmd::shadowed_text;
use crate::output;
use crate::redact::{self, Sharing};
use crate::term::outln;
use crate::ui::Ui;
use kinolift_engine::{EngineError, Tier};
use kinolift_fast::catalog::{
    CandidateStatus, CatalogProblem, DriverCandidate, DriverError, DriverLookup, DriverSource,
    ShadowedModel, locate_vulkan_driver,
};
use kinolift_fast::{Catalog, FastError, ModelInfo};
use kinolift_hw::{
    DeviceTarget, FastBackend, FastTier, GpuInfo, GpuKind, HardwareReport, Note, NoteCode,
    ProbeOptions, ProbeWarning, Recommendation, SourceKind, SupportStatus, VulkanLibraryKind,
    VulkanSearchStep, WarningCode,
};
use kinolift_media::FfmpegTools;
use kinolift_media::encode::{self, Codec, Quality, VideoEncoder};
use kinolift_ncnn::spec::{ModelSpec, sha256_file};
use kinolift_ncnn::{GpuConfig, GpuDevice, GpuInstance, VulkanDriver};
use kinolift_proto::ErrorInfo;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::thread;

/// How to report.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// One JSON document instead of text.
    pub json: bool,
    /// Leave out hardware identifiers and the home folder.
    pub redact: bool,
}

#[derive(Debug, Serialize)]
struct Report {
    kinolift: &'static str,
    os: &'static str,
    arch: &'static str,
    /// Whether identifiers and the home folder were left out.
    redacted: bool,
    /// The restoration tiers, and which of them this version runs.
    tiers: Tiers,
    ffmpeg: FfmpegCheck,
    encoders: Vec<EncoderCheck>,
    /// The Vulkan driver the fast tier loads, and how it was found.
    vulkan_driver: DriverCheck,
    /// What the hardware check found, through that same driver.
    hardware: HardwareReport,
    /// Whether ncnn lists the same Vulkan devices as the hardware check;
    /// `None` when no driver could be found.
    ncnn_devices: Option<NcnnDevices>,
    /// The devices the fast tier can run on.
    recommendation: FastRecommendation,
    models: Models,
}

#[derive(Debug, Serialize)]
struct TierState {
    /// Whether this version runs the tier.
    implemented: bool,
    /// Whether it is part of the plan but not in this version.
    planned: bool,
}

impl TierState {
    fn of(tier: Tier) -> Self {
        Self {
            implemented: tier.is_implemented(),
            planned: !tier.is_implemented(),
        }
    }
}

#[derive(Debug, Serialize)]
struct Tiers {
    fast: TierState,
    quality: TierState,
}

impl Tiers {
    fn of_this_version() -> Self {
        Self {
            fast: TierState::of(Tier::Fast),
            quality: TierState::of(Tier::Quality),
        }
    }
}

#[derive(Debug, Serialize)]
struct FfmpegCheck {
    /// Whether usable FFmpeg tools were found.
    ok: bool,
    #[serde(flatten)]
    found: Option<FfmpegFound>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<ErrorInfo>,
}

#[derive(Debug, Serialize)]
struct FfmpegFound {
    ffmpeg: String,
    ffprobe: String,
    version: String,
    gpl: bool,
    nonfree: bool,
}

#[derive(Debug, Serialize)]
struct EncoderCheck {
    codec: Codec,
    name: String,
    hardware: bool,
    bit_depth: u8,
    hdr_metadata: bool,
    works: bool,
    error: Option<String>,
}

/// The Vulkan driver the fast tier loads, as [`locate_vulkan_driver`] found
/// it.
#[derive(Debug, Serialize)]
struct DriverCheck {
    /// Whether a usable driver was found; without one, models run on the
    /// CPU.
    ok: bool,
    /// The driver file; `None` when the platform's own library search finds
    /// it (Linux and the other Unix systems), or when none can be used.
    path: Option<PathBuf>,
    /// Where the driver comes from; `None` when none can be used.
    source: Option<DriverSource>,
    /// The places looked at, in order, and what was found at each; the
    /// last is the driver used, when one is.
    searched: Vec<DriverCandidate>,
    /// Why no driver can be used, and what to do.
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<ErrorInfo>,
}

impl DriverCheck {
    fn of(located: &Result<DriverLookup, DriverError>) -> Self {
        match located {
            Ok(found) => Self {
                ok: true,
                path: found.path().map(Path::to_path_buf),
                source: Some(found.source),
                searched: found.searched.clone(),
                error: None,
            },
            Err(e) => Self {
                ok: false,
                path: None,
                source: None,
                searched: match e {
                    DriverError::NotFound { searched } => searched.clone(),
                    DriverError::EnvUnusable { candidate } => vec![candidate.clone()],
                    // A relative KINOLIFT_VULKAN_DRIVER: nothing was looked at.
                    _ => Vec::new(),
                },
                error: Some(ErrorInfo {
                    code: e.code().into(),
                    message: e.to_string(),
                    hint: Some(e.hint().into()),
                    report: None,
                }),
            },
        }
    }
}

/// Where a Vulkan driver comes from, for people.
fn source_text(source: DriverSource) -> String {
    match source {
        DriverSource::Environment => "named by KINOLIFT_VULKAN_DRIVER".into(),
        DriverSource::Bundled => "installed with Kinolift".into(),
        DriverSource::SourceTree => "from the source tree".into(),
        DriverSource::VulkanSdk => "from the Vulkan SDK".into(),
        DriverSource::System => "installed on the system".into(),
        DriverSource::Platform => "found by the system's library search".into(),
        other => tag(&other),
    }
}

/// One Vulkan device as ncnn and the hardware check both describe it: the
/// device `gpu:N` names in `kinolift doctor` must be the one `--device
/// gpu:N` runs on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct VulkanIdentity {
    /// What `gpu:N` takes.
    index: u32,
    name: String,
    vendor_id: u32,
    device_id: u32,
    /// `VkDriverId`, when the driver reports one.
    driver_id: Option<u32>,
}

impl VulkanIdentity {
    fn of_ncnn(device: &GpuDevice) -> Self {
        Self {
            index: device.index,
            name: device.name.clone(),
            vendor_id: device.vendor_id,
            device_id: device.device_id,
            driver_id: device.driver_id,
        }
    }

    fn of_check(device: &kinolift_hw::VulkanDevice) -> Self {
        Self {
            index: device.index,
            name: device.name.clone(),
            vendor_id: device.vendor_id,
            device_id: device.device_id,
            driver_id: device.driver_id.map(|id| id.0),
        }
    }

    /// Whether `self` and `other` are the same device. A driver id only one
    /// of them could read is no difference (the two read it through
    /// different paths), and neither is space around the name, which the
    /// hardware check trims.
    fn same_device(&self, other: &Self) -> bool {
        let driver_agrees = match (self.driver_id, other.driver_id) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        };
        self.index == other.index
            && self.vendor_id == other.vendor_id
            && self.device_id == other.device_id
            && self.name.trim() == other.name.trim()
            && driver_agrees
    }
}

/// An index at which ncnn and the hardware check list different devices,
/// or only one of them lists a device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct DeviceMismatch {
    index: u32,
    /// What ncnn lists there.
    ncnn: Option<VulkanIdentity>,
    /// What the hardware check lists there.
    hardware: Option<VulkanIdentity>,
}

/// The Vulkan devices ncnn, which runs the models, lists through the driver
/// jobs load, against those the hardware check lists through it.
#[derive(Debug, Serialize)]
struct NcnnDevices {
    /// Whether both list the same devices at the same indices.
    ok: bool,
    /// How many devices ncnn lists.
    listed: usize,
    /// Where they disagree, by index.
    mismatches: Vec<DeviceMismatch>,
    /// Why ncnn lists no device, when it could not start Vulkan.
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<ErrorInfo>,
}

/// Where `ncnn` and `checked` disagree, by index (each lists a device once
/// at most: the index is its place in Vulkan's enumeration).
fn compare_devices(ncnn: &[VulkanIdentity], checked: &[VulkanIdentity]) -> Vec<DeviceMismatch> {
    let indices: BTreeSet<u32> = ncnn.iter().chain(checked).map(|d| d.index).collect();
    let at = |list: &[VulkanIdentity], index: u32| list.iter().find(|d| d.index == index).cloned();
    indices
        .into_iter()
        .filter_map(|index| {
            let (ncnn, hardware) = (at(ncnn, index), at(checked, index));
            let agree = match (&ncnn, &hardware) {
                (Some(a), Some(b)) => a.same_device(b),
                (None, None) => true,
                _ => false,
            };
            (!agree).then_some(DeviceMismatch {
                index,
                ncnn,
                hardware,
            })
        })
        .collect()
}

/// Ask ncnn for its Vulkan devices through `driver`, and compare them with
/// those of `hardware`. Not while the hardware check runs: `MoltenVK` can
/// fail one of two first instances created at once.
fn ncnn_devices(driver: &VulkanDriver, hardware: &HardwareReport) -> NcnnDevices {
    let checked: Vec<VulkanIdentity> = hardware
        .gpus
        .iter()
        .filter_map(|g| g.vulkan.as_ref())
        .map(VulkanIdentity::of_check)
        .collect();
    let config = GpuConfig {
        driver: driver.clone(),
    };
    let (listed, error) = match GpuInstance::new(&config) {
        Ok(instance) => (
            instance
                .devices()
                .iter()
                .map(VulkanIdentity::of_ncnn)
                .collect(),
            None,
        ),
        // Vulkan without a device: nothing listed, nothing wrong.
        Err(kinolift_ncnn::Error::NoVulkanDevice) => (Vec::new(), None),
        Err(e) => {
            let e = FastError::from(e);
            let error = ErrorInfo {
                code: e.code().into(),
                message: e.to_string(),
                hint: None,
                report: None,
            };
            (Vec::new(), Some(error))
        }
    };
    let mismatches = compare_devices(&listed, &checked);
    NcnnDevices {
        ok: mismatches.is_empty(),
        listed: listed.len(),
        mismatches,
        error,
    }
}

#[derive(Debug, Serialize)]
struct Models {
    dirs: Vec<PathBuf>,
    found: Vec<ModelInfo>,
    problems: Vec<CatalogProblem>,
    /// Valid models not used because one of the same name comes first.
    shadowed: Vec<ShadowedModel>,
}

/// The fast tier's half of the hardware recommendation.
#[derive(Debug, Serialize)]
struct FastRecommendation {
    schema_version: u32,
    devices: Vec<FastDevice>,
    /// Index into `devices` of the device the fast tier prefers.
    fast_default: usize,
    notes: Vec<Note>,
}

#[derive(Debug, Serialize)]
struct FastDevice {
    device: DeviceTarget,
    /// The `--device` value that runs models on this device, when they can
    /// run on it.
    select: Option<String>,
    fast: FastTier,
    notes: Vec<Note>,
}

/// Whether a note concerns the fast tier (or every tier), rather than only
/// the quality tier.
fn fast_note(note: &Note) -> bool {
    matches!(
        note.code,
        NoteCode::NoVulkan
            | NoteCode::VulkanNotProbed
            | NoteCode::VulkanLayeredDriver
            | NoteCode::CgroupLimited
            | NoteCode::AmbiguousDeviceMatch
    )
}

/// The `--device` value for a device whose fast tier is `fast`.
fn select(device: &DeviceTarget, fast: &FastTier) -> Option<String> {
    match (device, fast.backend) {
        (DeviceTarget::Gpu { .. }, FastBackend::NcnnVulkan { vulkan_index }) => {
            Some(format!("gpu:{vulkan_index}"))
        }
        (DeviceTarget::Gpu { .. }, FastBackend::NcnnCpu) => None,
        (DeviceTarget::Cpu { .. }, _) => Some("cpu".into()),
    }
}

/// The fast tier's half of the recommendation.
fn fast_only(rec: Recommendation) -> FastRecommendation {
    let devices = rec
        .devices
        .into_iter()
        .map(|d| FastDevice {
            select: select(&d.device, &d.fast),
            device: d.device,
            fast: d.fast,
            notes: d.notes.into_iter().filter(fast_note).collect(),
        })
        .collect();
    FastRecommendation {
        schema_version: rec.schema_version,
        devices,
        fast_default: rec.fast_default,
        notes: rec.notes.into_iter().filter(fast_note).collect(),
    }
}

const CODECS: [(Codec, &str); 5] = [
    (Codec::Hevc, "HEVC"),
    (Codec::H264, "H.264"),
    (Codec::Av1, "AV1"),
    (Codec::ProRes, "ProRes"),
    (Codec::Ffv1, "FFV1"),
];

/// Test-drive every encoder Kinolift knows and this FFmpeg has.
fn check_encoders(tools: &FfmpegTools) -> Vec<EncoderCheck> {
    let candidates: Vec<VideoEncoder> = CODECS
        .iter()
        .flat_map(|&(codec, _)| codec.candidates().iter().map(move |&name| (codec, name)))
        .filter(|&(_, name)| tools.has_encoder(name))
        .filter_map(|(codec, name)| VideoEncoder::new(codec, name, Quality::High))
        .collect();
    // Test encodes take a fraction of a second each; run them side by side.
    thread::scope(|scope| {
        let handles: Vec<_> = candidates
            .iter()
            .map(|enc| scope.spawn(move || encode::probe_encoder(tools, enc)))
            .collect();
        candidates
            .iter()
            .zip(handles)
            .map(|(enc, handle)| {
                let result = handle.join().unwrap_or_else(|_| {
                    Err(kinolift_media::MediaError::Unsupported(
                        "the test encode panicked".into(),
                    ))
                });
                EncoderCheck {
                    codec: enc.codec,
                    name: enc.name.clone(),
                    hardware: enc.is_hardware(),
                    bit_depth: enc.bit_depth(),
                    hdr_metadata: enc.carries_hdr_metadata(),
                    works: result.is_ok(),
                    error: result.err().map(|e| last_line(&e.to_string())),
                }
            })
            .collect()
    })
}

/// The last non-empty line of `text`, shortened: FFmpeg ends with the cause.
fn last_line(text: &str) -> String {
    let line = text
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or(text);
    line.trim().chars().take(160).collect()
}

/// The hardware report and its recommendation, with the Vulkan driver the
/// fast tier loads, `vulkan_loader`: its file, `None` for the platform's own
/// search (Linux and the other Unix systems), or, when no driver can be
/// used, [`DriverError::stand_in`], so that the report lists no Vulkan
/// device, as the fast tier has none.
///
/// The probe loads that driver and creates a Vulkan instance on it, which may
/// be the first call into the driver in this process: it runs under
/// [`kinolift_ncnn::vulkan_first_use`], like the fast tier's driver checks
/// and ncnn's own instance, so that no two first calls into a driver overlap.
pub(crate) fn probe_hardware(vulkan_loader: Option<PathBuf>) -> (HardwareReport, Recommendation) {
    let options = ProbeOptions {
        vulkan_loader,
        ..ProbeOptions::default()
    };
    let report = {
        let _first_use = kinolift_ncnn::vulkan_first_use();
        kinolift_hw::probe(&options)
    };
    let recommendation = kinolift_hw::recommend(&report);
    (report, recommendation)
}

fn ffmpeg_check(tools: &Result<FfmpegTools, EngineError>) -> FfmpegCheck {
    match tools {
        Ok(tools) => FfmpegCheck {
            ok: true,
            found: Some(FfmpegFound {
                ffmpeg: tools.ffmpeg.display().to_string(),
                ffprobe: tools.ffprobe.display().to_string(),
                version: tools.build.version.clone(),
                gpl: tools.build.gpl,
                nonfree: tools.build.nonfree,
            }),
            error: None,
        },
        Err(e) => FfmpegCheck {
            ok: false,
            found: None,
            error: Some(hints::apply(e.info())),
        },
    }
}

/// Run the checks and print them; returns the exit code: a failure when no
/// job could run here (no usable FFmpeg, or no encoder that works).
pub fn run(tools: &Result<FfmpegTools, EngineError>, catalog: &Catalog, options: Options) -> u8 {
    // Looked for once: the hardware check probes the driver the fast tier
    // loads, and the report says how it was found.
    let located = locate_vulkan_driver();
    let loader = match &located {
        Ok(found) => found.path().map(Path::to_path_buf),
        Err(e) => Some(e.stand_in()),
    };
    // The hardware probe and the test encodes take a second or two each.
    let ((hardware, recommendation), encoders) = thread::scope(|scope| {
        let hw = scope.spawn(|| probe_hardware(loader.clone()));
        let encoders = tools.as_ref().map(check_encoders).unwrap_or_default();
        (
            hw.join().unwrap_or_else(|_| probe_hardware(loader.clone())),
            encoders,
        )
    });
    let recommendation = fast_only(recommendation);
    // After the hardware check, and before its report is redacted.
    let ncnn_devices = located
        .as_ref()
        .ok()
        .map(|found| ncnn_devices(&found.driver, &hardware));
    // A report to be shared leaves out what identifies the machine or the
    // user, in JSON and text alike; the hardware report knows its own.
    let sharing = options.redact.then(Sharing::for_current_user);
    let hardware = match &sharing {
        Some(sharing) => hardware.redacted_with(sharing.redactor()),
        None => hardware,
    };
    let catalog_report = catalog.report();
    let report = Report {
        kinolift: env!("CARGO_PKG_VERSION"),
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        redacted: options.redact,
        tiers: Tiers::of_this_version(),
        ffmpeg: ffmpeg_check(tools),
        encoders,
        vulkan_driver: DriverCheck::of(&located),
        hardware,
        ncnn_devices,
        recommendation,
        models: Models {
            dirs: catalog.dirs().to_vec(),
            found: catalog_report.models,
            problems: catalog_report.problems,
            shadowed: catalog_report.shadowed,
        },
    };
    let ready = report.ffmpeg.ok && report.encoders.iter().any(|e| e.works);
    let code = match (&sharing, options.json) {
        (Some(sharing), true) => match serde_json::to_value(&report) {
            Ok(mut value) => {
                identify_models(&mut value, &report.models.found);
                redact::redact(&mut value, sharing);
                output::json(&value)
            }
            Err(e) => output::unencodable(&e),
        },
        (None, true) => output::json(&report),
        (sharing, false) => {
            print_report(&report, sharing.as_ref(), &Ui::stdout());
            exit::OK
        }
    };
    if code == exit::OK && !ready {
        exit::FAILED
    } else {
        code
    }
}

/// For a report to be shared: name each model's sidecar by its file name
/// alone, and add the SHA-256 of the model's two weight files, which say
/// which model it is without saying where it is.
fn identify_models(report: &mut Value, found: &[ModelInfo]) {
    let Some(entries) = report
        .pointer_mut("/models/found")
        .and_then(Value::as_array_mut)
    else {
        return;
    };
    for (entry, model) in entries.iter_mut().zip(found) {
        let Some(entry) = entry.as_object_mut() else {
            continue;
        };
        let name = model
            .sidecar
            .file_name()
            .map(|n| n.to_string_lossy().into_owned());
        let (param, bin) = weight_hashes(&model.sidecar);
        entry.insert("sidecar".into(), name.into());
        entry.insert("param_sha256".into(), param.into());
        entry.insert("bin_sha256".into(), bin.into());
    }
}

/// The SHA-256 of a model's `.param` and `.bin` files as they are, or as
/// its sidecar records them when a file cannot be read.
fn weight_hashes(sidecar: &Path) -> (Option<String>, Option<String>) {
    let Ok(files) = ModelSpec::load(sidecar) else {
        return (None, None);
    };
    let hash = |path: &Path, recorded: Option<String>| sha256_file(path).ok().or(recorded);
    (
        hash(&files.param_path, files.spec.param_sha256),
        hash(&files.bin_path, files.spec.bin_sha256),
    )
}

/// A serialised enum's name, for people (`last_resort` → `last resort`).
fn tag<T: Serialize>(value: &T) -> String {
    serde_json::to_value(value)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| "unknown".into())
        .replace('_', " ")
}

/// The report for people; `sharing` when it is to be shared.
fn print_report(report: &Report, sharing: Option<&Sharing>, ui: &Ui) {
    // Text is for reading and pasting: the home folder is always `~`, and
    // in a report to be shared every path keeps only its last name.
    let homes = redact::home_dirs();
    let path = |text: &str| match sharing {
        Some(sharing) => sharing.text(text),
        None => redact::home_to_tilde(text, &homes),
    };
    outln!(
        "{} {}  {}",
        ui.bold("Kinolift"),
        report.kinolift,
        ui.dim(&format!("{} {}", report.os, report.arch))
    );
    print_ffmpeg(report, ui, &path);
    outln!();
    print_devices(report, ui, &path);
    outln!();
    print_models(&report.models, ui, &path);
    outln!();
    outln!(
        "{}",
        ui.dim("To share this report in an issue: kinolift doctor --json --redact")
    );
}

fn print_ffmpeg(report: &Report, ui: &Ui, path: &dyn Fn(&str) -> String) {
    let ff = &report.ffmpeg;
    let Some(found) = &ff.found else {
        if let Some(error) = &ff.error {
            outln!(
                "{}  {} {}",
                ui.label("FFmpeg  "),
                ui.bad("✗"),
                path(&error.message)
            );
            if let Some(hint) = &error.hint {
                outln!("          {}", ui.dim(hint));
            }
        }
        outln!(
            "          {}",
            ui.bad("No job can run until a working FFmpeg is found.")
        );
        return;
    };
    let licence = match (found.gpl, found.nonfree) {
        (_, true) => "non-free build",
        (true, false) => "GPL build",
        (false, false) => "LGPL build",
    };
    outln!(
        "{}  {} at {} {}",
        ui.label("FFmpeg  "),
        found.version,
        path(&found.ffmpeg),
        ui.dim(&format!("({licence})"))
    );
    for (codec, label) in CODECS {
        let encoders: Vec<_> = report
            .encoders
            .iter()
            .filter(|e| e.codec == codec)
            .collect();
        let text = if encoders.is_empty() {
            ui.dim("none in this FFmpeg")
        } else {
            encoders
                .iter()
                .map(|e| encoder_text(e, ui))
                .collect::<Vec<_>>()
                .join("   ")
        };
        outln!("{}  {text}", ui.label(&format!("{label:<8}")));
    }
    for e in report.encoders.iter().filter(|e| !e.works) {
        outln!(
            "{} {} does not work here: {}",
            ui.warn("  !"),
            e.name,
            path(e.error.as_deref().unwrap_or("unknown error"))
        );
    }
    if !report.encoders.iter().any(|e| e.works) {
        outln!(
            "          {}",
            ui.bad("No encoder works, so no job can run here.")
        );
    }
}

fn encoder_text(e: &EncoderCheck, ui: &Ui) -> String {
    let mark = if e.works {
        ui.good("✓")
    } else {
        ui.bad("✗")
    };
    let mut tags = Vec::new();
    if e.hardware {
        tags.push("hardware");
    }
    if e.hdr_metadata {
        tags.push("HDR10 metadata");
    }
    let tags = if tags.is_empty() {
        String::new()
    } else {
        ui.dim(&format!(" ({})", tags.join(", ")))
    };
    format!("{mark} {}{tags}", e.name)
}

/// `gpu` for people: its name, memory and Vulkan device. `cause` is why
/// the fast tier found no Vulkan device for it, when the recommendation
/// knows (its `no_vulkan` note's `cause`).
fn gpu_line(gpu: &GpuInfo, cause: Option<&str>, ui: &Ui) -> String {
    let memory = match gpu.kind {
        GpuKind::Unified | GpuKind::Integrated => gpu
            .memory
            .recommended_working_set_bytes
            .or(gpu.memory.shared_bytes)
            .map(|b| format!("{}, {} usable", tag(&gpu.kind), fmt::memory(b))),
        _ => gpu
            .memory
            .dedicated_bytes
            .map(|b| format!("{}, {}", tag(&gpu.kind), fmt::memory(b))),
    }
    .unwrap_or_else(|| tag(&gpu.kind));
    // A software renderer has a working Vulkan device too; the device's
    // marks say whether models use it.
    let vulkan = match &gpu.vulkan {
        Some(v) if v.has_compute_queue => format!(
            "{} Vulkan {} ({})",
            ui.good("✓"),
            v.api_version,
            v.driver_name.as_deref().unwrap_or("driver")
        ),
        Some(_) => format!("{} Vulkan has no compute queue", ui.bad("✗")),
        None => {
            let why = match cause {
                Some(TOO_MANY_VULKAN_DEVICES) => "Vulkan lists too many devices",
                Some(DRIVER_RESTART_REQUIRED) => "Vulkan needs a restart",
                _ => "no Vulkan driver",
            };
            format!("{} {why}", ui.bad("✗"))
        }
    };
    format!("{} {}  {vulkan}", gpu.name, ui.dim(&format!("({memory})")))
}

/// The `cause` of a `no_vulkan` note, and of the warning it comes from,
/// when Vulkan lists more devices than ncnn starts with.
const TOO_MANY_VULKAN_DEVICES: &str = "too_many_vulkan_devices";

/// The `cause` of a `no_vulkan` note when an NVIDIA driver update waits
/// for a restart.
const DRIVER_RESTART_REQUIRED: &str = "driver_restart_required";

/// What kind of Vulkan library the hardware check listed the GPUs
/// through, for people.
fn library_kind_text(kind: VulkanLibraryKind) -> &'static str {
    match kind {
        VulkanLibraryKind::Loader => "the Vulkan loader",
        VulkanLibraryKind::Icd => "a driver used directly",
        VulkanLibraryKind::Unknown => "a Vulkan library",
    }
}

/// How ncnn's search found that library, for people.
fn search_step_text(step: VulkanSearchStep) -> &'static str {
    match step {
        VulkanSearchStep::Explicit => "named by Kinolift",
        VulkanSearchStep::IcdManifest => {
            "named by the ICD manifest in VK_ICD_FILENAMES or VK_DRIVER_FILES"
        }
        VulkanSearchStep::NcnnEnv => "named by NCNN_VULKAN_DRIVER",
        VulkanSearchStep::System => "found by the system's library search",
        VulkanSearchStep::WellKnownDriver => "found by its well-known name",
        VulkanSearchStep::LastResort => "ncnn's last resort",
        VulkanSearchStep::Unknown => "found by a search step this version does not know",
    }
}

/// Whether the library the hardware check loaded, as the dynamic linker
/// names it (`loaded`), is the driver file that was `found`, which may be
/// named through a link.
fn same_file(found: &Path, loaded: &str) -> bool {
    let loaded = Path::new(loaded);
    found == loaded
        || matches!(
            (found.canonicalize(), loaded.canonicalize()),
            (Ok(a), Ok(b)) if a == b
        )
}

/// Whether the hardware check's `warning` is shown under Vulkan: a Vulkan
/// library it could not load, a library it would not load from the current
/// directory, or more Vulkan devices than ncnn starts with. When the
/// driver could not be found (`driver_failed`), its error already says what
/// the check could not load.
fn vulkan_warning(warning: &ProbeWarning, driver_failed: bool) -> bool {
    match warning.code {
        WarningCode::LibraryNotFound => warning.source == SourceKind::Vulkan && !driver_failed,
        WarningCode::UnsafeLibrarySearch | WarningCode::TooManyVulkanDevices => true,
        _ => false,
    }
}

/// The Vulkan driver the fast tier loads (or why there is none), the
/// library the hardware check listed the GPUs through, and what that check
/// found wrong with Vulkan.
fn vulkan_text(
    driver: &DriverCheck,
    hw: &HardwareReport,
    ncnn: Option<&NcnnDevices>,
    ui: &Ui,
    path: &dyn Fn(&str) -> String,
) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(error) = &driver.error {
        lines.push(format!(
            "{}  {} {}",
            ui.label("Vulkan  "),
            ui.bad("✗"),
            path(&error.message)
        ));
        if let Some(hint) = &error.hint {
            lines.push(format!("          {}", ui.dim(hint)));
        }
        lines.push(format!(
            "          {}",
            ui.dim("Until then, models run on the CPU, which is much slower.")
        ));
    } else {
        let what = match (&driver.path, driver.source) {
            (Some(file), Some(source)) => format!(
                "{} {}",
                path(&file.display().to_string()),
                ui.dim(&format!("({})", source_text(source)))
            ),
            _ => "the system's Vulkan loader".into(),
        };
        lines.push(format!("{}  {} {what}", ui.label("Vulkan  "), ui.good("✓")));
        let passed: Vec<String> = driver
            .searched
            .iter()
            .filter(|c| c.status != CandidateStatus::Usable)
            .map(|c| path(&c.to_string()))
            .collect();
        if !passed.is_empty() {
            lines.push(format!(
                "          {}",
                ui.dim(&format!("passed over: {}", passed.join(", ")))
            ));
        }
    }
    if let Some(library) = &hw.vulkan_library {
        let through = match &driver.path {
            Some(found) if same_file(found, &library.path) => "it".to_string(),
            _ => path(&library.path),
        };
        lines.push(format!(
            "          {}",
            ui.dim(&format!(
                "GPUs listed through {through} ({}, {})",
                library_kind_text(library.kind),
                search_step_text(library.found_by)
            ))
        ));
    }
    let driver_failed = driver.error.is_some();
    for warning in hw
        .warnings
        .iter()
        .filter(|w| vulkan_warning(w, driver_failed))
    {
        lines.push(format!("{} {}", ui.warn("  !"), path(&warning.message)));
    }
    if let Some(ncnn) = ncnn.filter(|n| !n.ok) {
        lines.push(format!(
            "{} ncnn, which runs the models, lists other Vulkan devices than the hardware check, so a gpu:N below may not be the device --device gpu:N runs on:",
            ui.warn("  !")
        ));
        for m in &ncnn.mismatches {
            lines.push(format!(
                "          gpu:{}: {} for ncnn, {} for the hardware check",
                m.index,
                identity_text(m.ncnn.as_ref()),
                identity_text(m.hardware.as_ref())
            ));
        }
        if let Some(error) = &ncnn.error {
            lines.push(format!("          ncnn: {}", path(&error.message)));
        }
    }
    lines
}

/// A Vulkan device in a mismatch, for people: its name and identifiers, or
/// "nothing".
fn identity_text(device: Option<&VulkanIdentity>) -> String {
    let Some(d) = device else {
        return "nothing".into();
    };
    let driver = d.driver_id.map_or_else(
        || "unknown driver".to_string(),
        |id| {
            let id = kinolift_hw::VulkanDriverId(id);
            id.name()
                .map_or_else(|| format!("driver {}", id.0), str::to_string)
        },
    );
    format!(
        "{} ({:04x}:{:04x}, {driver})",
        d.name, d.vendor_id, d.device_id
    )
}

/// The devices models can run on, as `--device` names them.
///
/// Every Vulkan device has its `gpu:N`, also one models are not run on
/// unless `--device` names it (a software renderer, a virtual GPU). A GPU
/// without a Vulkan device has none; its line says why.
fn devices_text(hw: &HardwareReport, rec: &FastRecommendation, ui: &Ui) -> Vec<String> {
    // The warning under Vulkan explains a list too long for ncnn once, for
    // every GPU; each GPU's line names the cause.
    let too_many_shown = hw
        .warnings
        .iter()
        .any(|w| w.code == WarningCode::TooManyVulkanDevices);
    let mut lines = vec![format!(
        "{}  {}",
        ui.label("Devices "),
        ui.dim("models run on the default one, or on the one --device names")
    )];
    for (i, device) in rec.devices.iter().enumerate() {
        let gpu = match &device.device {
            DeviceTarget::Gpu { gpu_index, .. } => hw.gpus.get(*gpu_index),
            DeviceTarget::Cpu { .. } => None,
        };
        let cause = device
            .notes
            .iter()
            .find(|n| n.code == NoteCode::NoVulkan)
            .and_then(|n| n.args.get("cause"))
            .map(String::as_str);
        let line = match (&device.device, gpu) {
            (DeviceTarget::Gpu { .. }, Some(gpu)) => gpu_line(gpu, cause, ui),
            (DeviceTarget::Gpu { name, .. } | DeviceTarget::Cpu { name }, _) => name.clone(),
        };
        let vulkan = gpu.and_then(|g| g.vulkan.as_ref());
        let label = device
            .select
            .clone()
            .or_else(|| vulkan.map(|v| format!("gpu:{}", v.index)))
            .unwrap_or_else(|| "-".into());
        let mut marks = Vec::new();
        if i == rec.fast_default {
            marks.push("default".to_string());
        }
        match (&device.device, &device.select, vulkan) {
            (DeviceTarget::Gpu { .. }, None, Some(v)) if v.has_compute_queue => {
                marks.push("not used for models unless --device names it".into());
            }
            (DeviceTarget::Gpu { .. }, None, Some(_)) => marks.push("cannot run models".into()),
            // No Vulkan device: the line says why.
            (DeviceTarget::Gpu { .. }, None, None) => {}
            _ if device.fast.status != SupportStatus::Supported => {
                marks.push(tag(&device.fast.status));
            }
            _ => {}
        }
        let marks = if marks.is_empty() {
            String::new()
        } else {
            ui.dim(&format!("  [{}]", marks.join(", ")))
        };
        lines.push(format!(
            "  {}  {line}{marks}",
            ui.bold(&format!("{label:<6}"))
        ));
        for note in &device.notes {
            let explained = too_many_shown
                && note.code == NoteCode::NoVulkan
                && note.args.get("cause").map(String::as_str) == Some(TOO_MANY_VULKAN_DEVICES);
            if !explained {
                lines.push(format!("          {} {}", ui.warn("!"), note.message));
            }
        }
    }
    for note in &rec.notes {
        lines.push(format!("{} {}", ui.warn("  !"), note.message));
    }
    lines
}

fn print_devices(report: &Report, ui: &Ui, path: &dyn Fn(&str) -> String) {
    let hw = &report.hardware;
    let os = match hw.os.version {
        Some(v) if !hw.os.name.contains(&format!("{}.{}", v.major, v.minor)) => {
            format!("{} {}.{}.{}", hw.os.name, v.major, v.minor, v.patch)
        }
        _ => hw.os.name.clone(),
    };
    let cores = hw.cpu.physical_cores.unwrap_or(hw.cpu.logical_cores);
    outln!(
        "{}  {} · {cores} cores · {} RAM · {os}",
        ui.label("Machine "),
        hw.cpu.brand,
        fmt::memory(hw.memory.total_bytes),
    );
    let text = [
        vulkan_text(
            &report.vulkan_driver,
            hw,
            report.ncnn_devices.as_ref(),
            ui,
            path,
        ),
        devices_text(hw, &report.recommendation, ui),
    ];
    for line in text.iter().flatten() {
        outln!("{line}");
    }
    outln!(
        "{}  fast {} · quality {}",
        ui.label("Tiers   "),
        ui.good("✓"),
        ui.dim("planned, not in this version")
    );
}

fn print_models(models: &Models, ui: &Ui, path: &dyn Fn(&str) -> String) {
    if models.found.is_empty() {
        outln!(
            "{}  {}",
            ui.label("Models  "),
            ui.warn("none found; put model packs in a models folder or set KINOLIFT_MODELS")
        );
    } else {
        for (i, m) in models.found.iter().enumerate() {
            let label = if i == 0 { "Models  " } else { "        " };
            outln!(
                "{}  {} ×{} {}",
                ui.label(label),
                m.name,
                m.scale,
                ui.dim(&format!(
                    "({}, {})",
                    fmt::size(m.weight_bytes),
                    m.license.as_deref().unwrap_or("licence not recorded")
                ))
            );
        }
    }
    for p in &models.problems {
        outln!(
            "{} {} cannot be used: {}",
            ui.warn("  !"),
            path(&p.sidecar.display().to_string()),
            p.reason
        );
    }
    for s in &models.shadowed {
        outln!(
            "{} {}",
            ui.dim("  ·"),
            shadowed_text(s, &|p: &Path| path(&p.display().to_string()))
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hardware probe loads the Vulkan driver it is given and creates an
    /// instance on it, so it waits for any other first call into a driver
    /// (a driver check, ncnn's instance) to finish before it starts.
    #[test]
    fn the_hardware_probe_waits_for_other_first_uses() {
        let nowhere = std::env::temp_dir()
            .join("kinolift-no-such-dir")
            .join("no-driver");
        // Held for three times as long as a probe takes here, so that a probe
        // that did not wait would have finished meanwhile.
        let started = std::time::Instant::now();
        probe_hardware(Some(nowhere.clone()));
        let patience = (started.elapsed() * 3).max(std::time::Duration::from_secs(1));
        let held = kinolift_ncnn::vulkan_first_use();
        let (done, finished) = std::sync::mpsc::channel();
        thread::scope(|scope| {
            scope.spawn(|| {
                let (report, _) = probe_hardware(Some(nowhere.clone()));
                done.send(report.gpus.len()).unwrap();
            });
            let early = finished.recv_timeout(patience);
            assert!(early.is_err(), "the probe ran while the lock was held");
            drop(held);
            finished
                .recv_timeout(std::time::Duration::from_secs(60))
                .expect("the probe ran once the lock was free");
        });
    }

    #[test]
    fn the_quality_tier_is_shown_as_planned() {
        assert!(
            !Tier::Quality.is_implemented(),
            "doctor calls the quality tier planned; change it when the tier ships"
        );
        let tiers = serde_json::to_value(Tiers::of_this_version()).unwrap();
        assert_eq!(tiers["fast"]["implemented"], true);
        assert_eq!(tiers["quality"]["implemented"], false);
        assert_eq!(tiers["quality"]["planned"], true);
    }

    #[test]
    fn every_device_is_named_as_device_takes_it() {
        let gpu = DeviceTarget::Gpu {
            gpu_index: 1,
            name: "GPU".into(),
        };
        let vulkan = FastTier {
            backend: FastBackend::NcnnVulkan { vulkan_index: 2 },
            status: SupportStatus::Supported,
        };
        let cpu_only = FastTier {
            backend: FastBackend::NcnnCpu,
            status: SupportStatus::Supported,
        };
        assert_eq!(select(&gpu, &vulkan).as_deref(), Some("gpu:2"));
        assert_eq!(select(&gpu, &cpu_only), None);
        let cpu = DeviceTarget::Cpu { name: "CPU".into() };
        assert_eq!(select(&cpu, &cpu_only).as_deref(), Some("cpu"));
    }

    /// A model pack in `dir`; `bin_sha256` is recorded in the sidecar when
    /// given.
    fn model_pack(dir: &Path, name: &str, bin_sha256: Option<&str>) -> PathBuf {
        std::fs::write(dir.join(format!("{name}.param")), b"7767517\n0 0\n").unwrap();
        std::fs::write(dir.join(format!("{name}.bin")), [0u8; 16]).unwrap();
        let recorded = bin_sha256.map_or_else(String::new, |h| format!(r#""bin_sha256": "{h}","#));
        let sidecar = dir.join(format!("{name}.json"));
        std::fs::write(
            &sidecar,
            format!(
                r#"{{"schema": 1, "name": "{name}", "param": "{name}.param", "bin": "{name}.bin",
                   {recorded} "scale": 2, "input_blob": "data", "output_blob": "output"}}"#
            ),
        )
        .unwrap();
        sidecar
    }

    #[test]
    fn a_shared_report_names_models_by_file_and_content() {
        let dir = tempfile::tempdir().unwrap();
        let recorded = "ab".repeat(32);
        let alpha = model_pack(dir.path(), "alpha-x2", None);
        let beta = model_pack(dir.path(), "beta-x2", Some(&recorded));
        // A file that cannot be read keeps the hash its sidecar records.
        std::fs::remove_file(dir.path().join("beta-x2.bin")).unwrap();
        let info = |sidecar: &PathBuf, name: &str| ModelInfo {
            name: name.into(),
            scale: 2,
            sidecar: sidecar.clone(),
            license: None,
            weight_bytes: 16,
            speed: kinolift_fast::Speed::Unknown,
            denoise: false,
        };
        let found = vec![info(&alpha, "alpha-x2"), info(&beta, "beta-x2")];
        let mut report = serde_json::json!({ "models": { "found": &found } });
        identify_models(&mut report, &found);

        let first = &report["models"]["found"][0];
        assert_eq!(first["sidecar"], "alpha-x2.json");
        let param = sha256_file(&dir.path().join("alpha-x2.param")).unwrap();
        let bin = sha256_file(&dir.path().join("alpha-x2.bin")).unwrap();
        assert_eq!(first["param_sha256"], param.as_str());
        assert_eq!(first["bin_sha256"], bin.as_str());
        assert_eq!(first["name"], "alpha-x2", "the rest stays");
        let second = &report["models"]["found"][1];
        assert_eq!(second["sidecar"], "beta-x2.json");
        assert_eq!(second["bin_sha256"], recorded.as_str());
        assert!(second["param_sha256"].is_string());
    }

    /// A recorded machine (from kinolift-hw's fixtures): an RTX 4090 and
    /// llvmpipe, Mesa's software renderer, both listed by Vulkan; `vulkan`
    /// false leaves the Vulkan devices out. `warnings` are added to what
    /// the probe raised.
    fn rtx4090(vulkan: bool, warnings: Vec<ProbeWarning>) -> HardwareReport {
        let recorded: Value = serde_json::from_str(include_str!(
            "../../kinolift-hw/tests/fixtures/machines/linux_rtx4090.json"
        ))
        .unwrap();
        let host: kinolift_hw::HostInfo = serde_json::from_value(recorded["host"].clone()).unwrap();
        let mut obs: kinolift_hw::Observations =
            serde_json::from_value(recorded["observations"].clone()).unwrap();
        if !vulkan {
            obs.vulkan.clear();
        }
        obs.warnings.extend(warnings);
        kinolift_hw::assemble(host, &obs)
    }

    fn driver_found(path: Option<&str>) -> DriverCheck {
        DriverCheck {
            ok: true,
            path: path.map(PathBuf::from),
            source: path.map(|_| DriverSource::Environment),
            searched: Vec::new(),
            error: None,
        }
    }

    fn driver_missing() -> DriverCheck {
        DriverCheck {
            ok: false,
            path: None,
            source: None,
            searched: Vec::new(),
            error: Some(ErrorInfo {
                code: "vulkan_unavailable".into(),
                message: "KINOLIFT_VULKAN_DRIVER names /home/alice/vk.so (missing)".into(),
                hint: None,
                report: None,
            }),
        }
    }

    fn warning(source: SourceKind, code: WarningCode, message: &str) -> ProbeWarning {
        ProbeWarning::new(source, code, message)
    }

    /// The home folder as `~`, as the report for people writes it.
    fn tilde(text: &str) -> String {
        text.replace("/home/alice", "~")
    }

    #[test]
    fn vulkan_shows_the_library_that_listed_the_gpus_and_what_went_wrong() {
        let mut hw = rtx4090(
            true,
            vec![
                warning(
                    SourceKind::Vulkan,
                    WarningCode::LibraryNotFound,
                    "Vulkan driver named by NCNN_VULKAN_DRIVER /home/alice/vk.so could not be loaded",
                ),
                warning(
                    SourceKind::Vulkan,
                    WarningCode::UnsafeLibrarySearch,
                    "libvulkan.so.1 was not loaded by name: the current directory holds a file of that name",
                ),
                warning(
                    SourceKind::Vulkan,
                    WarningCode::TooManyVulkanDevices,
                    "/usr/lib/libvulkan.so.1 lists 18 Vulkan devices",
                ),
                // Not about Vulkan, or not the user's to act on.
                warning(SourceKind::Nvml, WarningCode::LibraryNotFound, "no NVML"),
                warning(
                    SourceKind::Merge,
                    WarningCode::AmbiguousMatch,
                    "two of a kind",
                ),
            ],
        );
        hw.vulkan_library = Some(kinolift_hw::VulkanLibrary {
            path: "/usr/lib/libvulkan.so.1".into(),
            kind: VulkanLibraryKind::Loader,
            found_by: VulkanSearchStep::System,
        });
        let ui = Ui::plain();

        let text = vulkan_text(&driver_found(None), &hw, None, &ui, &tilde);
        assert_eq!(
            text,
            [
                "Vulkan    ✓ the system's Vulkan loader",
                "          GPUs listed through /usr/lib/libvulkan.so.1 (the Vulkan loader, found by the system's library search)",
                "  ! Vulkan driver named by NCNN_VULKAN_DRIVER ~/vk.so could not be loaded",
                "  ! libvulkan.so.1 was not loaded by name: the current directory holds a file of that name",
                "  ! /usr/lib/libvulkan.so.1 lists 18 Vulkan devices",
            ]
        );

        // The driver Kinolift found is the one that listed them.
        let found = vulkan_text(
            &driver_found(Some("/usr/lib/libvulkan.so.1")),
            &hw,
            None,
            &ui,
            &tilde,
        );
        assert_eq!(
            found[1],
            "          GPUs listed through it (the Vulkan loader, found by the system's library search)"
        );

        // Without a driver, its error says what could not be loaded.
        hw.vulkan_library = None;
        let text = vulkan_text(&driver_missing(), &hw, None, &ui, &tilde);
        assert_eq!(
            text[0],
            "Vulkan    ✗ KINOLIFT_VULKAN_DRIVER names ~/vk.so (missing)"
        );
        assert!(
            !text.iter().any(|l| l.contains("could not be loaded")),
            "{text:#?}"
        );
        assert!(
            text.iter().any(|l| l.contains("current directory")),
            "{text:#?}"
        );
        assert!(
            text.iter().any(|l| l.contains("18 Vulkan devices")),
            "{text:#?}"
        );
    }

    #[test]
    fn every_vulkan_device_is_named_as_device_takes_it() {
        let hw = rtx4090(true, Vec::new());
        let rec = fast_only(kinolift_hw::recommend(&hw));
        let text = devices_text(&hw, &rec, &Ui::plain());
        let line = |name: &str| {
            text.iter()
                .find(|l| l.contains(name))
                .unwrap_or_else(|| panic!("no {name}: {text:#?}"))
                .clone()
        };
        let nvidia = line("RTX 4090");
        assert!(nvidia.starts_with("  gpu:0 "), "{nvidia}");
        assert!(nvidia.ends_with("[default]"), "{nvidia}");
        // The software renderer runs models only when --device names it.
        let software = line("llvmpipe");
        assert!(software.starts_with("  gpu:1 "), "{software}");
        assert!(
            software.contains("✓ Vulkan 1.4.305 (llvmpipe)"),
            "{software}"
        );
        assert!(
            software.ends_with("[not used for models unless --device names it]"),
            "{software}"
        );
        assert!(line("i9-13900KF").starts_with("  cpu "), "{text:#?}");
    }

    #[test]
    fn a_gpu_without_vulkan_says_why() {
        let line = |hw: &HardwareReport| {
            let rec = fast_only(kinolift_hw::recommend(hw));
            devices_text(hw, &rec, &Ui::plain())
        };

        let text = line(&rtx4090(false, Vec::new()));
        assert_eq!(text[1].split_whitespace().next(), Some("-"), "{text:#?}");
        assert!(text[1].contains("NVIDIA GeForce RTX 4090"), "{text:#?}");
        assert!(text[1].contains("✗ no Vulkan driver"), "{text:#?}");
        assert!(
            !text[1].contains('['),
            "no mark: the line says why: {text:#?}"
        );

        // Too many devices: the warning under Vulkan explains it once.
        let too_many = rtx4090(
            false,
            vec![warning(
                SourceKind::Vulkan,
                WarningCode::TooManyVulkanDevices,
                "lists 18 Vulkan devices",
            )],
        );
        let text = line(&too_many);
        assert!(
            text[1].contains("✗ Vulkan lists too many devices"),
            "{text:#?}"
        );
        assert!(!text.iter().any(|l| l.contains("more than")), "{text:#?}");

        // A driver update that waits for a restart: the note says so.
        let restart = rtx4090(
            false,
            vec![warning(
                SourceKind::Nvml,
                WarningCode::DriverVersionMismatch,
                "the kernel module is 575.64, the library 580.95",
            )],
        );
        let text = line(&restart);
        assert!(text[1].contains("✗ Vulkan needs a restart"), "{text:#?}");
        assert!(text.iter().any(|l| l.contains("restarted")), "{text:#?}");
    }

    fn identity(index: u32, name: &str, driver_id: Option<u32>) -> VulkanIdentity {
        VulkanIdentity {
            index,
            name: name.into(),
            vendor_id: 0x10de,
            device_id: 0x2684,
            driver_id,
        }
    }

    #[test]
    fn ncnn_and_the_hardware_check_must_list_the_same_devices() {
        let nvidia = identity(0, "NVIDIA GeForce RTX 4090", Some(4));
        let software = identity(1, "llvmpipe", Some(13));
        let both = [nvidia.clone(), software.clone()];
        assert_eq!(compare_devices(&both, &both), []);
        assert_eq!(compare_devices(&[], &[]), []);

        // A driver id only one of them read, or space around the name, is
        // no difference.
        let unread = identity(1, "llvmpipe ", None);
        assert_eq!(
            compare_devices(&[nvidia.clone(), unread.clone()], &both),
            []
        );
        assert_eq!(compare_devices(&both, &[nvidia.clone(), unread]), []);

        // Another device at an index, told apart by any of its identifiers.
        for other in [
            identity(1, "lavapipe", Some(13)),
            identity(1, "llvmpipe", Some(14)),
            VulkanIdentity {
                device_id: 0x2685,
                ..software.clone()
            },
            VulkanIdentity {
                vendor_id: 0x1002,
                ..software.clone()
            },
        ] {
            assert_eq!(
                compare_devices(&[nvidia.clone(), other.clone()], &both),
                [DeviceMismatch {
                    index: 1,
                    ncnn: Some(other),
                    hardware: Some(software.clone()),
                }]
            );
        }
        // A device only one of them lists.
        assert_eq!(
            compare_devices(&both, std::slice::from_ref(&nvidia)),
            [DeviceMismatch {
                index: 1,
                ncnn: Some(software.clone()),
                hardware: None,
            }]
        );
        assert_eq!(
            compare_devices(&[], std::slice::from_ref(&nvidia)),
            [DeviceMismatch {
                index: 0,
                ncnn: None,
                hardware: Some(nvidia.clone()),
            }]
        );
        // The same devices in another order.
        assert_eq!(
            compare_devices(&[software.clone(), nvidia.clone()], &both),
            []
        );
        // Swapped indices are two mismatches.
        let swapped = [
            VulkanIdentity {
                index: 0,
                ..software.clone()
            },
            VulkanIdentity {
                index: 1,
                ..nvidia.clone()
            },
        ];
        assert_eq!(compare_devices(&swapped, &both).len(), 2);
    }

    #[test]
    fn a_disagreement_with_ncnn_is_shown_under_vulkan() {
        let hw = rtx4090(true, Vec::new());
        let ui = Ui::plain();
        let agreed = NcnnDevices {
            ok: true,
            listed: 2,
            mismatches: Vec::new(),
            error: None,
        };
        let text = vulkan_text(&driver_found(None), &hw, Some(&agreed), &ui, &tilde);
        assert!(!text.iter().any(|l| l.contains("ncnn")), "{text:#?}");

        let failed = NcnnDevices {
            ok: false,
            listed: 0,
            mismatches: vec![DeviceMismatch {
                index: 0,
                ncnn: None,
                hardware: Some(identity(0, "NVIDIA GeForce RTX 4090", Some(4))),
            }],
            error: Some(ErrorInfo {
                code: "vulkan_unavailable".into(),
                message: "ncnn could not load /home/alice/vk.so".into(),
                hint: None,
                report: None,
            }),
        };
        let text = vulkan_text(&driver_found(None), &hw, Some(&failed), &ui, &tilde);
        let at = text
            .iter()
            .position(|l| l.contains("lists other Vulkan devices than the hardware check"))
            .unwrap_or_else(|| panic!("{text:#?}"));
        assert_eq!(
            text[at + 1..],
            [
                "          gpu:0: nothing for ncnn, NVIDIA GeForce RTX 4090 (10de:2684, nvidia_proprietary) for the hardware check",
                "          ncnn: ncnn could not load ~/vk.so",
            ]
        );
    }

    #[test]
    fn only_fast_tier_notes_stay_with_the_devices() {
        let note = |code| Note {
            code,
            severity: kinolift_hw::Severity::Info,
            message: String::new(),
            args: std::collections::BTreeMap::new(),
        };
        assert!(fast_note(&note(NoteCode::NoVulkan)));
        assert!(!fast_note(&note(NoteCode::RosettaTranslated)));
        assert!(!fast_note(&note(NoteCode::SharedMemory)));
    }
}
