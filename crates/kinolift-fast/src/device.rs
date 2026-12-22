//! Which device runs the model, at which precision, with which ncnn options.

use kinolift_ncnn::{DeviceType, Precision, Vendor};
use kinolift_proto::{Finding, Severity};

/// Why [`crate::DeviceChoice::Auto`] does not run models on a Vulkan device
/// of type `kind` ("a software renderer"), or `None` for the discrete and
/// integrated GPUs it runs them on.
///
/// A software renderer (`lavapipe`, `llvmpipe`, `SwiftShader`) emulates a GPU
/// on the CPU, slower than ncnn's own CPU code runs the same model; the
/// hardware check (`kinolift doctor`) runs models on the CPU in a virtual
/// machine; and a device of unknown type is not trusted with them. The
/// command line's `--device auto` applies this rule too, after the hardware
/// check's own advice.
pub fn unsuited_device(kind: DeviceType) -> Option<&'static str> {
    match kind {
        DeviceType::Discrete | DeviceType::Integrated => None,
        DeviceType::Virtual => Some("a virtual GPU"),
        DeviceType::Cpu => Some("a software renderer"),
        DeviceType::Other => Some("not a kind of GPU Kinolift knows"),
    }
}

/// The device [`crate::DeviceChoice::Auto`] runs models on, out of `devices`
/// (ncnn's index and type for each): `preferred`, ncnn's own choice, when it
/// is suited (see [`unsuited_device`]), else the first discrete GPU, else the
/// first integrated one. `None` when no device is suited, and the model runs
/// on the CPU.
///
/// The command line's `--device auto` takes this decision among the devices
/// the hardware check does not advise against, unless the hardware check
/// names its own default.
pub fn auto_device(devices: &[(u32, DeviceType)], preferred: Option<u32>) -> Option<u32> {
    let suited = || {
        devices
            .iter()
            .filter(|&&(_, kind)| unsuited_device(kind).is_none())
    };
    if let Some(preferred) = preferred
        && suited().any(|&(index, _)| index == preferred)
    {
        return Some(preferred);
    }
    suited()
        .min_by_key(|&&(index, kind)| (kind != DeviceType::Discrete, index))
        .map(|&(index, _)| index)
}

/// The device [`crate::DeviceChoice::BestGpu`] runs on: the one
/// [`auto_device`] takes, else the first virtual GPU, else the first
/// software renderer or device of unknown type; `None` only without any
/// device.
pub(crate) fn best_gpu_device(
    devices: &[(u32, DeviceType)],
    preferred: Option<u32>,
) -> Option<u32> {
    auto_device(devices, preferred).or_else(|| {
        devices
            .iter()
            .filter_map(|&(index, kind)| match kind {
                DeviceType::Virtual => Some((0, index)),
                DeviceType::Cpu | DeviceType::Other => Some((1, index)),
                DeviceType::Discrete | DeviceType::Integrated => None,
            })
            .min()
            .map(|(_, index)| index)
    })
}

/// The precision a model runs at: the one asked for, else what
/// [`Precision::Auto`] means on the device ([`Precision::resolve`]): fp16
/// storage with fp32 arithmetic on a GPU, and fp32 on the CPU.
///
/// On the GPUs measured, fp16 storage runs as fast as fp16 arithmetic and is
/// about 10 dB closer to fp32 (it is also what Real-ESRGAN-ncnn-vulkan
/// runs). On the CPU, fp16 arithmetic is 3.5 to 6 times less accurate than
/// on a GPU (isolated pixels off by up to 50 of 255 levels) and fp16 storage
/// is the slowest of the three, so fp32 is the one worth its time there.
pub(crate) fn resolve_precision(requested: Option<Precision>, on_gpu: bool) -> Precision {
    requested.unwrap_or_default().resolve(on_gpu)
}

/// How many workgroups ncnn may record on a GPU from `vendor` before it submits them
/// and waits for the GPU, or `None` for ncnn's own choice.
///
/// ncnn scores every Apple GPU as weak and waits after every 32 K
/// workgroups, about 37 times per 512 × 512 tile; through MoltenVK each wait
/// costs more than the work it bounds. 1 M workgroups cut the waits to one
/// or two per tile (measured 7.6 → 9.6 frames per second at 720p → 1440p on
/// an M3 Ultra) while each submission stays far below the macOS GPU
/// watchdog. Other GPUs keep ncnn's thresholds, which ncnn tunes per device
/// score to keep submissions inside the Windows and Linux watchdogs.
pub(crate) fn pending_dispatch_threshold(vendor: Vendor) -> Option<u32> {
    (vendor == Vendor::Apple).then_some(1 << 20)
}

/// The code of the warning that a model runs on the CPU because no GPU can
/// run it, the same as the command line's `--device auto` reports.
const GPU_UNAVAILABLE: &str = "gpu_unavailable";

/// Why [`crate::DeviceChoice::Auto`] ended on the CPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CpuFallback {
    /// No Vulkan driver, instance or device.
    NoVulkan(String),
    /// Every Vulkan device is one models do not run on: its index, its name
    /// and what it is (see [`unsuited_device`]).
    Unsuited(Vec<(u32, String, &'static str)>),
}

impl CpuFallback {
    /// The warning that tells people, with what to do about it.
    pub(crate) fn finding(&self) -> Finding {
        let message = match self {
            CpuFallback::NoVulkan(error) => format!(
                "No working Vulkan driver was found ({error}), so the model runs on the CPU, \
                 which is much slower. Install or update your graphics card's driver \
                 (`kinolift doctor` shows what Kinolift sees), or choose a device with \
                 --device gpu:N."
            ),
            CpuFallback::Unsuited(devices) => {
                let list: Vec<String> = devices
                    .iter()
                    .map(|(index, name, what)| format!("gpu:{index} ({name}) is {what}"))
                    .collect();
                format!(
                    "No GPU to run the model on: {}. The model runs on ncnn's own CPU path, \
                     which is much slower than a GPU but faster than a renderer that emulates \
                     one. Install your graphics card's Vulkan driver to use it, or pass \
                     --device gpu:N to use such a device anyway.",
                    list.join("; ")
                )
            }
        };
        Finding {
            code: GPU_UNAVAILABLE.into(),
            severity: Severity::Warning,
            message,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use DeviceType::{Cpu, Discrete, Integrated, Other, Virtual};

    /// Devices as ncnn lists them, the index ncnn prefers, and the device
    /// `auto` runs on.
    type Case<'a> = (&'a [(u32, DeviceType)], Option<u32>, Option<u32>);

    /// The rule `--device auto` shares, pinned: which device runs the model
    /// for each kind of device list, with and without ncnn's preference.
    #[test]
    fn auto_runs_on_discrete_or_integrated_gpus_only() {
        let table: [Case<'_>; 14] = [
            (&[], None, None),
            (&[(0, Discrete)], None, Some(0)),
            (&[(0, Integrated)], None, Some(0)),
            (&[(0, Integrated), (1, Discrete)], None, Some(1)),
            (&[(0, Discrete), (1, Discrete)], None, Some(0)),
            (&[(3, Virtual), (2, Integrated)], None, Some(2)),
            (&[(0, Cpu), (1, Integrated)], Some(0), Some(1)),
            // ncnn's choice stands among suited devices.
            (&[(0, Discrete), (1, Integrated)], Some(1), Some(1)),
            (&[(0, Discrete), (1, Discrete)], Some(1), Some(1)),
            // An index ncnn does not list falls to the best suited device.
            (&[(0, Integrated), (1, Discrete)], Some(7), Some(1)),
            // Software renderers, virtual GPUs and unknown devices: the CPU.
            (&[(0, Cpu)], Some(0), None),
            (&[(0, Virtual)], Some(0), None),
            (&[(0, Virtual), (1, Cpu)], Some(0), None),
            (&[(0, Other), (1, Cpu), (2, Virtual)], Some(2), None),
        ];
        for (devices, preferred, expected) in table {
            assert_eq!(
                auto_device(devices, preferred),
                expected,
                "{devices:?}, ncnn prefers {preferred:?}"
            );
        }
        assert_eq!(unsuited_device(Discrete), None);
        assert_eq!(unsuited_device(Integrated), None);
        assert_eq!(unsuited_device(Virtual), Some("a virtual GPU"));
        assert_eq!(unsuited_device(Cpu), Some("a software renderer"));
        assert_eq!(
            unsuited_device(Other),
            Some("not a kind of GPU Kinolift knows")
        );
    }

    #[test]
    fn best_gpu_takes_what_auto_takes_else_any_device() {
        assert_eq!(
            best_gpu_device(&[(0, Cpu), (1, Integrated)], Some(0)),
            Some(1)
        );
        assert_eq!(best_gpu_device(&[(0, Cpu)], Some(0)), Some(0));
        assert_eq!(best_gpu_device(&[(0, Other), (1, Cpu)], None), Some(0));
        // A virtual GPU before a software renderer.
        assert_eq!(best_gpu_device(&[(0, Cpu), (1, Virtual)], Some(0)), Some(1));
        assert_eq!(best_gpu_device(&[], None), None);
    }

    #[test]
    fn precision_follows_the_device_unless_chosen() {
        // `Auto` asked for is no choice: the device decides, as for `None`.
        for auto in [None, Some(Precision::Auto)] {
            assert_eq!(resolve_precision(auto, true), Precision::Fp16Storage);
            assert_eq!(resolve_precision(auto, false), Precision::Fp32);
        }
        for p in [Precision::Fp32, Precision::Fp16Storage, Precision::Fp16] {
            assert_eq!(resolve_precision(Some(p), true), p);
            assert_eq!(resolve_precision(Some(p), false), p);
        }
        // Names come from the preset itself.
        assert_eq!(
            resolve_precision(Some(Precision::Auto), true).to_string(),
            "fp16 storage"
        );
        assert_eq!(resolve_precision(None, false).to_string(), "fp32");
    }

    #[test]
    fn only_apple_gpus_get_a_larger_dispatch_threshold() {
        assert_eq!(
            pending_dispatch_threshold(Vendor::from_id(0x106B)),
            Some(1 << 20)
        );
        // NVIDIA, AMD, Intel, Mesa's software renderer: ncnn's own limits.
        for id in [0x10DE, 0x1002, 0x8086, 0x10005] {
            assert_eq!(
                pending_dispatch_threshold(Vendor::from_id(id)),
                None,
                "{id:#x}"
            );
        }
    }

    #[test]
    fn fallback_findings_are_warnings_with_a_way_out() {
        for reason in [
            CpuFallback::NoVulkan("no driver".into()),
            CpuFallback::Unsuited(vec![
                (
                    0,
                    "llvmpipe (LLVM 17.0.6, 256 bits)".into(),
                    "a software renderer",
                ),
                (1, "Virtio-GPU Venus".into(), "a virtual GPU"),
            ]),
        ] {
            let f = reason.finding();
            // The code the command line's `--device auto` reports.
            assert_eq!(f.code, "gpu_unavailable");
            assert_eq!(f.severity, Severity::Warning);
            assert!(f.message.contains("--device gpu:N"), "{}", f.message);
        }
        let f = CpuFallback::Unsuited(vec![
            (0, "llvmpipe".into(), "a software renderer"),
            (1, "Virtio-GPU Venus".into(), "a virtual GPU"),
        ])
        .finding();
        assert!(
            f.message.starts_with(
                "No GPU to run the model on: gpu:0 (llvmpipe) is a software renderer; \
                 gpu:1 (Virtio-GPU Venus) is a virtual GPU."
            ),
            "{}",
            f.message
        );
    }
}
