//! NVIDIA architecture facts keyed on compute capability.
//!
//! Sources: CUDA C Programming Guide, "Compute Capabilities" table; CUDA 13
//! release notes (Thor renumbered from 10.1 to 11.0); the PCI ID repository
//! (<https://github.com/pciutils/pciids/blob/master/pci.ids>, vendor 10de)
//! for the TU116/TU117 device ids; `ComfyUI` `comfy/model_management.py`
//! (`should_use_fp16`, `nvidia_16_series`) for the boards on which fp16 is
//! unreliable. All read 2026-12-20.

use crate::report::{ComputeCapability, NvidiaArch};

/// Architecture of a compute capability.
pub fn arch(cc: ComputeCapability) -> NvidiaArch {
    match (cc.major, cc.minor) {
        (0..=2, _) => NvidiaArch::PreKepler,
        (3, _) => NvidiaArch::Kepler,
        (5, _) => NvidiaArch::Maxwell,
        (6, _) => NvidiaArch::Pascal,
        (7, 0..=4) => NvidiaArch::Volta,
        (7, _) => NvidiaArch::Turing,
        (8, 9) => NvidiaArch::Ada,
        (8, _) => NvidiaArch::Ampere,
        (9, _) => NvidiaArch::Hopper,
        (10..=12, _) => NvidiaArch::Blackwell,
        _ => NvidiaArch::Unknown,
    }
}

/// TU116 and TU117 device ids (GTX 1630/1650/1660, MX450/550, T400–T2000):
/// Turing without tensor cores.
const TU116_TU117: &[(u32, u32)] = &[(0x1F81, 0x1FFF), (0x2182, 0x21D1)];

/// Board names `ComfyUI` treats as fp16-broken (`nvidia_16_series`), for
/// boards whose id is not in [`TU116_TU117`] (for example GTX 1650 on TU106).
const FP16_BROKEN_NAMES: &[&str] = &[
    "1660", "1650", "1630", "T500", "T550", "T600", "MX550", "MX450", "CMP 30HX", "T2000", "T1000",
    "T1200",
];

/// Whether a Turing board lacks tensor cores (and so runs fp16 badly).
/// `device_id` and `name` are both optional evidence; either is enough.
pub fn turing_without_tensor_cores(
    cc: Option<ComputeCapability>,
    device_id: Option<u32>,
    name: &str,
) -> bool {
    if cc.is_some_and(|c| arch(c) != NvidiaArch::Turing) {
        return false;
    }
    if let Some(id) = device_id
        && TU116_TU117.iter().any(|(a, b)| (*a..=*b).contains(&id))
    {
        return true;
    }
    // Only trust the name when the compute capability says Turing, so that
    // "RTX A1000" or a future "T1000" never matches by accident.
    cc.is_some() && FP16_BROKEN_NAMES.iter().any(|n| name.contains(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cc(a: u32, b: u32) -> ComputeCapability {
        ComputeCapability::new(a, b)
    }

    #[test]
    fn archs() {
        assert_eq!(arch(cc(3, 5)), NvidiaArch::Kepler);
        assert_eq!(arch(cc(6, 1)), NvidiaArch::Pascal);
        assert_eq!(arch(cc(7, 0)), NvidiaArch::Volta);
        assert_eq!(arch(cc(7, 2)), NvidiaArch::Volta);
        assert_eq!(arch(cc(7, 5)), NvidiaArch::Turing);
        assert_eq!(arch(cc(8, 6)), NvidiaArch::Ampere);
        assert_eq!(arch(cc(8, 9)), NvidiaArch::Ada);
        assert_eq!(arch(cc(9, 0)), NvidiaArch::Hopper);
        assert_eq!(arch(cc(12, 0)), NvidiaArch::Blackwell);
        assert_eq!(arch(cc(13, 0)), NvidiaArch::Unknown);
    }

    #[test]
    fn gtx16() {
        assert!(turing_without_tensor_cores(
            Some(cc(7, 5)),
            Some(0x2184),
            "NVIDIA GeForce GTX 1660"
        ));
        assert!(turing_without_tensor_cores(None, Some(0x1F82), ""));
        assert!(turing_without_tensor_cores(
            Some(cc(7, 5)),
            Some(0x1F0A),
            "NVIDIA GeForce GTX 1650"
        ));
        assert!(!turing_without_tensor_cores(
            Some(cc(7, 5)),
            Some(0x1E04),
            "NVIDIA GeForce RTX 2080 Ti"
        ));
        assert!(!turing_without_tensor_cores(
            Some(cc(8, 6)),
            Some(0x2507),
            "NVIDIA RTX A1000 T1000"
        ));
        assert!(!turing_without_tensor_cores(None, None, "GTX 1650"));
    }
}
