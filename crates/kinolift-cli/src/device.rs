//! Which device runs a model.
//!
//! `--device auto` runs the model where `kinolift doctor` says it should:
//! on the GPU the hardware check marks as the default, when ncnn lists that
//! very device. Otherwise it leaves out the devices the hardware check does
//! not use for models and takes what the fast tier's own `auto` takes among
//! the rest ([`kinolift_fast::auto_device`]): the GPU ncnn prefers, or the
//! best other one, but never a software renderer (llvmpipe, `SwiftShader`)
//! or a virtual GPU ([`kinolift_fast::unsuited_device`]), since ncnn's own
//! CPU code is faster than a renderer that emulates a GPU on the CPU. With
//! no GPU left, the model runs on the CPU and the job says why, under the
//! code the fast tier uses too, `gpu_unavailable`.
//!
//! The CLI settles this itself, rather than passing `auto` on to the fast
//! tier, because only it has the hardware check's advice, and so that a job
//! that falls back to the CPU can say what the check found.
//!
//! The Vulkan driver is looked for only when the GPU may be used: looking
//! loads it, and `--device cpu` loads none at all.

use crate::doctor;
use crate::gpu_check::{self, Check, Opened};
use kinolift_engine::ProcessorError;
use kinolift_fast::catalog::{DriverError, locate_vulkan_driver, no_vulkan_driver};
use kinolift_fast::{DeviceChoice, FastError};
use kinolift_hw::{
    DeviceTarget, FastBackend, GpuKind, HardwareReport, MatrixRow, Recommendation, VulkanDevice,
};
use kinolift_ncnn::{DeviceType, ErrorKind, GpuConfig, GpuInstance, VulkanDriver};
use kinolift_proto::{Finding, Severity};
use std::path::Path;

/// Which device runs the model, as asked for on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Device {
    /// The GPU `kinolift doctor` marks as the default, else the CPU with a
    /// warning.
    #[default]
    Auto,
    /// The CPU.
    Cpu,
    /// The default GPU, or an error without one (`--device gpu`).
    DefaultGpu,
    /// A Vulkan device by index (`--device gpu:N`).
    Gpu(u32),
}

/// The device a job runs its model on.
pub struct Chosen {
    /// The fast tier's setting.
    pub choice: DeviceChoice,
    /// The Vulkan driver for the fast tier: the one that was found for a
    /// GPU, or for the CPU one that is never loaded.
    pub driver: VulkanDriver,
    /// What the job reports about the choice.
    pub findings: Vec<Finding>,
    /// ncnn's device list, kept open until the model is loaded so that it
    /// cannot change in between.
    pub instance: Option<GpuInstance>,
}

impl Device {
    /// Settle on a device, and on the Vulkan driver the fast tier loads.
    ///
    /// `--device cpu` looks for no driver and loads none. Every other choice
    /// looks for one first, with [`locate_vulkan_driver`], which loads it.
    /// When none can be used, `auto` runs on the CPU with a warning that
    /// says why and what to do, and `gpu` or `gpu:N` fails with the same.
    ///
    /// # Errors
    ///
    /// When `--device gpu` or `gpu:N` finds no usable Vulkan driver, when
    /// `--device gpu` finds no GPU, or when the driver fails in a way that
    /// falling back to the CPU would hide.
    pub fn choose(self) -> Result<Chosen, ProcessorError> {
        if self == Device::Cpu {
            return Ok(Chosen::on_the_cpu());
        }
        match locate_vulkan_driver() {
            Ok(found) => {
                let chosen = self.choose_with(&found.driver, found.path())?;
                self.confirmed(chosen, &gpu_check::in_child)
            }
            Err(e) => self.without_driver(&e),
        }
    }

    /// When no Vulkan driver can be used: `auto` runs on the CPU and says
    /// why, `gpu` and `gpu:N` fail. Either way the message says what was
    /// searched and what to do.
    fn without_driver(self, e: &DriverError) -> Result<Chosen, ProcessorError> {
        let hint = e.hint();
        // An error carries the advice for this driver problem, in place of
        // the general advice for its code.
        let advice = format!(
            "{hint} To run on the CPU instead, pass --device cpu; `kinolift doctor` shows where Kinolift looked."
        );
        match self {
            Device::Cpu => Ok(Chosen::on_the_cpu()),
            Device::Auto => Ok(Chosen::cpu(&format!(
                "No usable GPU, so the model runs on the CPU, which is much slower: {e}. {hint}"
            ))),
            Device::DefaultGpu => Err(ProcessorError::new(
                e.code(),
                format!("no GPU to run the model on: {e}"),
            )
            .with_hint(advice)),
            Device::Gpu(index) => Err(ProcessorError::new(
                e.code(),
                format!("cannot run the model on gpu:{index}: {e}"),
            )
            .with_hint(advice)),
        }
    }

    /// Settle on a device with the Vulkan `driver` that was found; `located`
    /// is its file, `None` when the platform's own search finds it.
    fn choose_with(
        self,
        driver: &VulkanDriver,
        located: Option<&Path>,
    ) -> Result<Chosen, ProcessorError> {
        let open = || {
            GpuInstance::new(&GpuConfig {
                driver: driver.clone(),
            })
        };
        let on = |choice, instance| Chosen::plain(choice, driver.clone(), instance);
        match self {
            Device::Cpu => Ok(Chosen::on_the_cpu()),
            Device::Gpu(index) => Ok(on(DeviceChoice::Gpu(index), None)),
            Device::DefaultGpu => {
                let gpu = open().map_err(|e| {
                    let message = format!("no GPU to run the model on: {e}");
                    ProcessorError::new(FastError::from(e).code(), message)
                })?;
                let listed = listed(&gpu);
                if listed.is_empty() {
                    return Err(ProcessorError::new(
                        "vulkan_unavailable",
                        "no GPU to run the model on: the Vulkan driver lists no GPU",
                    ));
                }
                let preferred = gpu.default_device_index();
                match pick(&listed, preferred, &advice_here(located)) {
                    Pick::Gpu(index) => Ok(on(DeviceChoice::Gpu(index), Some(gpu))),
                    // Asked for a GPU: run on the one the driver prefers,
                    // and say what it is.
                    Pick::Cpu(unsuited) => {
                        let findings = unsuited
                            .iter()
                            .find(|u| u.index == preferred)
                            .map(|u| vec![not_recommended(u)])
                            .unwrap_or_default();
                        Ok(Chosen {
                            findings,
                            ..on(DeviceChoice::Gpu(preferred), Some(gpu))
                        })
                    }
                }
            }
            Device::Auto => match open() {
                Ok(gpu) => {
                    let listed = listed(&gpu);
                    if listed.is_empty() {
                        return Ok(Chosen::cpu(&format!(
                            "No usable GPU (the Vulkan driver lists none), so {ON_THE_CPU}"
                        )));
                    }
                    match pick(&listed, gpu.default_device_index(), &advice_here(located)) {
                        Pick::Gpu(index) => Ok(on(DeviceChoice::Gpu(index), Some(gpu))),
                        Pick::Cpu(unsuited) => Ok(Chosen::cpu(&only_unsuited(&unsuited))),
                    }
                }
                Err(e) if e.kind() == ErrorKind::VulkanUnavailable => Ok(Chosen::cpu(&format!(
                    "No usable GPU ({e}), so {ON_THE_CPU}"
                ))),
                Err(e) => {
                    let e = FastError::from(e);
                    Err(ProcessorError::new(e.code(), e.to_string()))
                }
            },
        }
    }
}

impl Device {
    /// `chosen`, once its GPU has been opened apart by `check` (see
    /// [`gpu_check`]): a GPU whose driver crashes or hangs there is never
    /// opened in the job's own process. `auto` then runs on the CPU and says
    /// why; `gpu` and `gpu:N` fail with `gpu_unusable`.
    ///
    /// # Errors
    ///
    /// The GPU `--device gpu` or `gpu:N` names cannot be used.
    fn confirmed(self, chosen: Chosen, check: &Check) -> Result<Chosen, ProcessorError> {
        let DeviceChoice::Gpu(index) = chosen.choice else {
            return Ok(chosen);
        };
        let why = match check(&chosen.driver, index) {
            Opened::Fine => return Ok(chosen),
            Opened::Unusable(why) => why,
        };
        let what = format!("when Kinolift opened gpu:{index} in a separate process, {why}");
        if self == Device::Auto {
            return Ok(Chosen::cpu(&format!(
                "No usable GPU: {what}. So {ON_THE_CPU}"
            )));
        }
        Err(ProcessorError::new(
            "gpu_unusable",
            format!("cannot run the model on gpu:{index}: {what}"),
        )
        .with_hint(
            "Updating the graphics driver may help. To run on the CPU instead, pass --device cpu; \
             `kinolift doctor` shows the GPUs Kinolift sees.",
        ))
    }
}

/// How the warning ends when the Vulkan driver is missing, fails, or lists
/// no device.
const ON_THE_CPU: &str = "the model runs on the CPU, which is much slower. `kinolift doctor` shows what the GPU check found.";

impl Chosen {
    fn plain(choice: DeviceChoice, driver: VulkanDriver, instance: Option<GpuInstance>) -> Self {
        Self {
            choice,
            driver,
            findings: Vec::new(),
            instance,
        }
    }

    /// The CPU, as asked for: with a driver that is never loaded.
    fn on_the_cpu() -> Self {
        Self::plain(DeviceChoice::Cpu, no_vulkan_driver(), None)
    }

    /// The CPU, because no GPU can be used: `message` says why.
    fn cpu(message: &str) -> Self {
        Self {
            findings: vec![Finding {
                code: "gpu_unavailable".into(),
                severity: Severity::Warning,
                message: message.to_string(),
            }],
            ..Self::on_the_cpu()
        }
    }
}

/// A Vulkan device as ncnn and the hardware check both name it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Identity {
    /// ncnn's index, what `--device gpu:N` takes.
    index: u32,
    vendor_id: u32,
    device_id: u32,
    name: String,
}

impl Identity {
    fn of(v: &VulkanDevice) -> Self {
        Self {
            index: v.index,
            vendor_id: v.vendor_id,
            device_id: v.device_id,
            name: v.name.clone(),
        }
    }
}

/// A Vulkan device as ncnn lists it.
#[derive(Debug, Clone)]
struct Listed {
    id: Identity,
    kind: DeviceType,
}

/// What the hardware check says about the Vulkan devices.
#[derive(Debug, Default)]
struct Advice {
    /// The device it marks as the default for models.
    default: Option<Identity>,
    /// Devices it does not use for models, and what they are.
    unsuited: Vec<(Identity, &'static str)>,
}

/// A device that `auto` leaves out.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Unsuited {
    index: u32,
    name: String,
    /// What it is ("a software renderer").
    what: &'static str,
}

/// Where `auto` runs the model.
#[derive(Debug, PartialEq, Eq)]
enum Pick {
    /// This Vulkan device.
    Gpu(u32),
    /// The CPU: every listed device is one of these.
    Cpu(Vec<Unsuited>),
}

/// The device `auto` runs the model on, out of `listed`; `preferred` is
/// ncnn's choice.
fn pick(listed: &[Listed], preferred: u32, advice: &Advice) -> Pick {
    if let Some(default) = &advice.default {
        if listed.iter().any(|d| d.id == *default) {
            return Pick::Gpu(default.index);
        }
        tracing::warn!(
            index = default.index,
            preferred,
            "the GPU the hardware check recommends is not where ncnn lists it"
        );
    }
    // What the hardware check advises against, then the fast tier's rule.
    let unsuited = |d: &Listed| -> Option<&'static str> {
        advice
            .unsuited
            .iter()
            .find(|(id, _)| *id == d.id)
            .map(|(_, what)| *what)
            .or_else(|| kinolift_fast::unsuited_device(d.kind))
    };
    let usable: Vec<(u32, DeviceType)> = listed
        .iter()
        .filter(|d| unsuited(d).is_none())
        .map(|d| (d.id.index, d.kind))
        .collect();
    if let Some(index) = kinolift_fast::auto_device(&usable, Some(preferred)) {
        return Pick::Gpu(index);
    }
    Pick::Cpu(
        listed
            .iter()
            .filter_map(|d| {
                unsuited(d).map(|what| Unsuited {
                    index: d.id.index,
                    name: d.id.name.clone(),
                    what,
                })
            })
            .collect(),
    )
}

/// ncnn's devices.
fn listed(gpu: &GpuInstance) -> Vec<Listed> {
    gpu.devices()
        .into_iter()
        .map(|d| Listed {
            id: Identity {
                index: d.index,
                vendor_id: d.vendor_id,
                device_id: d.device_id,
                name: d.name,
            },
            kind: d.device_type,
        })
        .collect()
}

/// The hardware check's advice on this machine, with the Vulkan driver the
/// job loads (`located`; `None` for the platform's own search), so that its
/// device indices are the ones ncnn uses.
fn advice_here(located: Option<&Path>) -> Advice {
    let (report, recommendation) = doctor::probe_hardware(located.map(Path::to_path_buf));
    advice(&report, &recommendation)
}

/// The hardware check's advice, from its report and recommendation.
fn advice(report: &HardwareReport, rec: &Recommendation) -> Advice {
    let default = match rec.devices.get(rec.fast_default).map(|d| d.fast.backend) {
        Some(FastBackend::NcnnVulkan { vulkan_index }) => report
            .gpus
            .iter()
            .flat_map(|g| g.vulkan.iter().chain(&g.vulkan_alternates))
            .find(|v| v.index == vulkan_index)
            .map(Identity::of),
        _ => None,
    };
    let unsuited = rec
        .devices
        .iter()
        .filter(|d| d.fast.backend == FastBackend::NcnnCpu)
        .filter_map(|d| {
            let DeviceTarget::Gpu { gpu_index, .. } = &d.device else {
                return None;
            };
            let gpu = report.gpus.get(*gpu_index)?;
            let vulkan = gpu.vulkan.as_ref()?;
            let what = if gpu.kind == GpuKind::Software
                || d.row == MatrixRow::SoftwareRenderer
                || vulkan.is_software()
            {
                "a software renderer"
            } else if gpu.kind == GpuKind::Virtual || d.row == MatrixRow::CpuOnlyOrVm {
                "a virtual GPU"
            } else {
                "not usable for models here"
            };
            Some((Identity::of(vulkan), what))
        })
        .collect();
    Advice { default, unsuited }
}

/// The warning for `auto` when every GPU is one it leaves out.
fn only_unsuited(unsuited: &[Unsuited]) -> String {
    let list: Vec<String> = unsuited
        .iter()
        .map(|u| format!("gpu:{} ({}) is {}", u.index, u.name, u.what))
        .collect();
    format!(
        "No GPU to run the model on: {}. The model runs on the CPU, which is much slower than a GPU but faster than a renderer that emulates one; --device gpu:N uses such a device anyway, and `kinolift doctor` shows what the GPU check found.",
        list.join("; ")
    )
}

/// The note for `--device gpu` running on a device `auto` would leave out.
fn not_recommended(u: &Unsuited) -> Finding {
    Finding {
        code: "gpu_not_recommended".into(),
        severity: Severity::Notice,
        message: format!(
            "gpu:{} ({}) is {}, which `kinolift doctor` does not use for models; it runs the model because --device gpu asks for a GPU. --device cpu is usually faster.",
            u.index, u.name, u.what
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CPU chosen as `auto` would choose it after a GPU was opened
    /// apart with the result `opened`, and what `gpu:0` would do.
    fn after(opened: Opened) -> (Chosen, Result<Chosen, ProcessorError>) {
        let gpu = || Chosen::plain(DeviceChoice::Gpu(0), VulkanDriver::System, None);
        let check = move |driver: &VulkanDriver, index: u32| {
            assert_eq!((driver, index), (&VulkanDriver::System, 0));
            opened.clone()
        };
        let auto = Device::Auto.confirmed(gpu(), &check).unwrap();
        (auto, Device::Gpu(0).confirmed(gpu(), &check))
    }

    #[test]
    fn a_gpu_whose_driver_crashes_is_left_for_the_cpu() {
        let why = "the driver crashed (SIGSEGV) while setting the device up".to_string();
        let (auto, explicit) = after(Opened::Unusable(why.clone()));
        assert_eq!(auto.choice, DeviceChoice::Cpu);
        assert!(auto.instance.is_none());
        let [finding] = &auto.findings[..] else {
            panic!("{:?}", auto.findings)
        };
        assert_eq!(finding.code, "gpu_unavailable");
        assert!(finding.message.contains("gpu:0"), "{}", finding.message);
        assert!(finding.message.contains(&why), "{}", finding.message);
        let e = explicit.err().expect("gpu:0 is an error");
        assert_eq!(e.code, "gpu_unusable");
        assert!(e.message.contains(&why), "{}", e.message);
    }

    #[test]
    fn a_gpu_that_opens_is_kept() {
        let (auto, explicit) = after(Opened::Fine);
        assert_eq!(auto.choice, DeviceChoice::Gpu(0));
        assert!(auto.findings.is_empty());
        assert_eq!(explicit.ok().map(|c| c.choice), Some(DeviceChoice::Gpu(0)));
        // The CPU is never checked.
        let cpu = Device::Auto
            .confirmed(Chosen::on_the_cpu(), &|_: &VulkanDriver, _| {
                panic!("checked the CPU")
            })
            .unwrap();
        assert_eq!(cpu.choice, DeviceChoice::Cpu);
    }
    /// Asking for a GPU without a usable driver fails with what is wrong in
    /// the message and, as its advice, what to do about that driver, once,
    /// plus how to run on the CPU instead.
    #[test]
    fn a_gpu_without_a_driver_says_what_to_do_once() {
        let e = DriverError::RelativeEnv {
            value: "libvulkan.so.1".into(),
        };
        for device in [Device::DefaultGpu, Device::Gpu(1)] {
            let Err(error) = device.without_driver(&e) else {
                panic!("{device:?} needs a driver");
            };
            assert_eq!(error.code, "vulkan_unavailable");
            assert!(
                error.message.contains("must be an absolute path"),
                "{error:?}"
            );
            assert!(!error.message.contains(e.hint()), "{error:?}");
            let hint = error.hint.unwrap();
            assert!(hint.starts_with(e.hint()), "{hint}");
            assert!(hint.contains("--device cpu"), "{hint}");
        }
    }

    fn device(index: u32, name: &str, kind: DeviceType) -> Listed {
        Listed {
            id: Identity {
                index,
                vendor_id: 0x10de,
                device_id: 0x2684 + index,
                name: name.into(),
            },
            kind,
        }
    }

    #[test]
    fn the_hardware_checks_default_wins_when_ncnn_lists_it() {
        let listed = [
            device(0, "iGPU", DeviceType::Integrated),
            device(1, "dGPU", DeviceType::Discrete),
        ];
        let advice = Advice {
            default: Some(listed[0].id.clone()),
            unsuited: Vec::new(),
        };
        assert_eq!(pick(&listed, 1, &advice), Pick::Gpu(0));

        // The same index naming another device is not a match.
        let mut elsewhere = listed[0].id.clone();
        elsewhere.name = "another".into();
        let advice = Advice {
            default: Some(elsewhere),
            unsuited: Vec::new(),
        };
        assert_eq!(pick(&listed, 1, &advice), Pick::Gpu(1));
    }

    #[test]
    fn software_renderers_and_virtual_gpus_are_left_out() {
        let lavapipe = device(0, "llvmpipe (LLVM 17.0.6, 256 bits)", DeviceType::Cpu);
        let virtio = device(1, "Virtio-GPU Venus", DeviceType::Virtual);
        let dgpu = device(2, "dGPU", DeviceType::Discrete);
        let none = Advice::default();

        // ncnn falls back to index 0 when nothing is discrete or integrated.
        assert_eq!(
            pick(&[lavapipe.clone(), dgpu.clone()], 0, &none),
            Pick::Gpu(2)
        );
        let Pick::Cpu(unsuited) = pick(&[lavapipe.clone(), virtio], 0, &none) else {
            panic!("only a renderer and a virtual GPU: the CPU");
        };
        assert_eq!(unsuited.len(), 2);
        assert_eq!(unsuited[0].what, "a software renderer");
        assert_eq!(unsuited[1].what, "a virtual GPU");
        let warning = only_unsuited(&unsuited);
        assert!(
            warning.contains("gpu:0 (llvmpipe (LLVM 17.0.6, 256 bits)) is a software renderer"),
            "{warning}"
        );
        assert!(warning.contains("--device gpu:N"), "{warning}");
    }

    #[test]
    fn devices_the_hardware_check_refuses_are_left_out() {
        let dgpu = device(0, "dGPU", DeviceType::Discrete);
        let igpu = device(1, "iGPU", DeviceType::Integrated);
        let advice = Advice {
            default: None,
            unsuited: vec![(dgpu.id.clone(), "not usable for models here")],
        };
        assert_eq!(pick(&[dgpu.clone(), igpu], 0, &advice), Pick::Gpu(1));
        assert_eq!(
            pick(&[dgpu], 0, &advice),
            Pick::Cpu(vec![Unsuited {
                index: 0,
                name: "dGPU".into(),
                what: "not usable for models here",
            }])
        );
    }

    #[test]
    fn ncnns_choice_stands_among_usable_gpus() {
        let listed = [
            device(0, "dGPU", DeviceType::Discrete),
            device(1, "iGPU", DeviceType::Integrated),
        ];
        assert_eq!(pick(&listed, 1, &Advice::default()), Pick::Gpu(1));
        // An index ncnn does not list falls to the best usable device.
        assert_eq!(pick(&listed, 7, &Advice::default()), Pick::Gpu(0));
    }

    /// Without advice from the hardware check, `--device auto` runs the model
    /// where the fast tier's own `DeviceChoice::Auto` would, for every kind
    /// of device list and every index ncnn may prefer, and ends on the CPU
    /// exactly when the fast tier does, naming every device it left out.
    #[test]
    fn without_hardware_advice_auto_is_the_fast_tiers_rule() {
        use DeviceType::{Cpu, Discrete, Integrated, Other, Virtual};
        let lists: [&[DeviceType]; 12] = [
            &[Discrete],
            &[Integrated],
            &[Virtual],
            &[Cpu],
            &[Other],
            &[Integrated, Discrete],
            &[Discrete, Discrete],
            &[Cpu, Integrated],
            &[Virtual, Cpu],
            &[Virtual, Integrated, Discrete],
            &[Other, Cpu, Virtual],
            &[Cpu, Integrated, Virtual, Integrated],
        ];
        for kinds in lists {
            let listed: Vec<Listed> = (0u32..)
                .zip(kinds)
                .map(|(index, &kind)| device(index, "GPU", kind))
                .collect();
            let devices: Vec<(u32, DeviceType)> =
                listed.iter().map(|d| (d.id.index, d.kind)).collect();
            for preferred in 0..=u32::try_from(kinds.len()).unwrap() {
                let fast = kinolift_fast::auto_device(&devices, Some(preferred));
                match pick(&listed, preferred, &Advice::default()) {
                    Pick::Gpu(index) => {
                        assert_eq!(Some(index), fast, "{kinds:?}, ncnn prefers {preferred}");
                    }
                    Pick::Cpu(left_out) => {
                        assert_eq!(fast, None, "{kinds:?}, ncnn prefers {preferred}");
                        assert_eq!(left_out.len(), kinds.len(), "{kinds:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn asking_for_a_gpu_that_auto_leaves_out_is_a_notice() {
        let note = not_recommended(&Unsuited {
            index: 0,
            name: "llvmpipe".into(),
            what: "a software renderer",
        });
        assert_eq!(note.severity, Severity::Notice);
        assert!(note.message.contains("--device cpu"), "{}", note.message);
    }
}
