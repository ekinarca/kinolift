//! Intel PCI device id → platform and family.
//!
//! Sources, read 2026-12-20:
//! - Linux `include/drm/intel/pciids.h` (shared by i915 and xe):
//!   <https://github.com/torvalds/linux/blob/master/include/drm/intel/pciids.h>
//!   for every Gen12-and-newer id listed below;
//! - `PyTorch` 2.16 XPU hardware prerequisites
//!   (<https://docs.pytorch.org/docs/2.16/notes/get_start_xpu.html>) for
//!   `xpu_listed`: Data Center GPU Max (Ponte Vecchio), Arc A, Arc B,
//!   Meteor Lake-H, Arrow Lake-H, Lunar Lake, Panther Lake and Nova Lake-S.
//!   U and S variants of Meteor/Arrow Lake are not listed.
//!
//! Gen11 and older (Ice Lake, Coffee Lake, Skylake, ...) are not enumerated:
//! any Intel id not in this table that falls below the Gen12 ranges is
//! treated as [`IntelFamily::PreXe`]; anything else is unknown.

use crate::report::IntelFamily;

/// One platform's ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntelPlatform {
    /// Platform name (kernel macro spelling, `"BMG-G21"`).
    pub platform: &'static str,
    /// Family.
    pub family: IntelFamily,
    /// Discrete card.
    pub discrete: bool,
    /// XMX matrix engines.
    pub xmx: bool,
    /// Listed by `PyTorch`'s XPU prerequisites.
    pub xpu_listed: bool,
    /// Device ids.
    pub ids: &'static [u32],
}

use IntelFamily::{
    ArcAlchemist, ArcBattlemage, ArrowLake, DataCenter, LunarLake, NovaLake, PantherLake,
    WildcatLake, XeLegacy, XeLpgMeteorLake,
};

const fn p(
    platform: &'static str,
    family: IntelFamily,
    discrete: bool,
    xmx: bool,
    xpu_listed: bool,
    ids: &'static [u32],
) -> IntelPlatform {
    IntelPlatform {
        platform,
        family,
        discrete,
        xmx,
        xpu_listed,
        ids,
    }
}

/// The table.
pub const INTEL_PLATFORMS: &[IntelPlatform] = &[
    // Battlemage (Xe2-HPG). INTEL_BMG_G21_IDS + INTEL_BMG_IDS.
    p(
        "BMG-G21",
        ArcBattlemage,
        true,
        true,
        true,
        &[
            0xE202, 0xE209, 0xE20B, 0xE20C, 0xE20D, 0xE210, 0xE211, 0xE212, 0xE216,
        ],
    ),
    p(
        "BMG",
        ArcBattlemage,
        true,
        true,
        true,
        &[0xE220, 0xE221, 0xE222, 0xE223],
    ),
    // Alchemist (Xe-HPG, DG2). INTEL_DG2_G10/G11/G12_*_IDS.
    p(
        "DG2-G10",
        ArcAlchemist,
        true,
        true,
        true,
        &[
            0x56A0, 0x56A1, 0x56A2, 0x56BE, 0x56BF, 0x5690, 0x5691, 0x5692,
        ],
    ),
    p(
        "DG2-G11",
        ArcAlchemist,
        true,
        true,
        true,
        &[
            0x56A5, 0x56A6, 0x56B0, 0x56B1, 0x56BA, 0x56BB, 0x56BC, 0x56BD, 0x5693, 0x5694, 0x5695,
        ],
    ),
    p(
        "DG2-G12",
        ArcAlchemist,
        true,
        true,
        true,
        &[0x56A3, 0x56A4, 0x56B2, 0x56B3, 0x5696, 0x5697],
    ),
    // Arctic Sound-M (Flex 140/170): data centre DG2.
    p(
        "ATS-M",
        DataCenter,
        true,
        true,
        false,
        &[0x56C0, 0x56C1, 0x56C2],
    ),
    // Ponte Vecchio (Max series); on PyTorch's list (Linux only).
    p(
        "PVC",
        DataCenter,
        true,
        true,
        true,
        &[
            0x0B69, 0x0B6E, 0x0BD4, 0x0BD5, 0x0BD6, 0x0BD7, 0x0BD8, 0x0BD9, 0x0BDA, 0x0BDB, 0x0BE0,
            0x0BE1, 0x0BE5,
        ],
    ),
    // Crescent Island.
    p(
        "CRI",
        DataCenter,
        true,
        true,
        false,
        &[0x674C, 0x674D, 0x674E, 0x674F, 0x6750],
    ),
    // Meteor Lake (Xe-LPG, no XMX). INTEL_MTL_U_IDS / INTEL_MTL_IDS.
    p(
        "MTL-U",
        XeLpgMeteorLake,
        false,
        false,
        false,
        &[0x7D40, 0x7D45],
    ),
    p(
        "MTL-H",
        XeLpgMeteorLake,
        false,
        false,
        true,
        &[0x7D55, 0x7D60, 0x7DD5],
    ),
    // Arrow Lake. ARL-H carries Xe-LPG+ with XMX; U and S do not.
    p("ARL-H", ArrowLake, false, true, true, &[0x7D51, 0x7DD1]),
    p("ARL-U", ArrowLake, false, false, false, &[0x7D41]),
    p("ARL-S", ArrowLake, false, false, false, &[0x7D67, 0xB640]),
    // Lunar Lake (Xe2-LPG, XMX).
    p(
        "LNL",
        LunarLake,
        false,
        true,
        true,
        &[0x6420, 0x64A0, 0x64B0],
    ),
    // Panther Lake (Xe3).
    p(
        "PTL",
        PantherLake,
        false,
        true,
        true,
        &[
            0xB080, 0xB081, 0xB082, 0xB083, 0xB084, 0xB085, 0xB086, 0xB087, 0xB08F, 0xB090, 0xB0A0,
            0xB0A1, 0xB0B0,
        ],
    ),
    // Wildcat Lake (Xe3), not on PyTorch's list.
    p("WCL", WildcatLake, false, true, false, &[0xFD80, 0xFD81]),
    // Nova Lake: only the S parts are on PyTorch's list.
    p(
        "NVL-S",
        NovaLake,
        false,
        true,
        true,
        &[0xD740, 0xD741, 0xD742, 0xD743, 0xD745, 0xD74A, 0xD74B],
    ),
    p(
        "NVL-P",
        NovaLake,
        false,
        true,
        false,
        // pciids.h spells D754–D757 with an upper-case `0X` prefix.
        &[
            0xD750, 0xD751, 0xD752, 0xD753, 0xD754, 0xD755, 0xD756, 0xD757, 0xD75F,
        ],
    ),
    // Gen12 Xe-LP integrated and DG1 (Iris Xe, UHD 7xx).
    p(
        "TGL",
        XeLegacy,
        false,
        false,
        false,
        &[
            0x9A60, 0x9A68, 0x9A70, 0x9A40, 0x9A49, 0x9A59, 0x9A78, 0x9AC0, 0x9AC9, 0x9AD9, 0x9AF8,
        ],
    ),
    p(
        "RKL",
        XeLegacy,
        false,
        false,
        false,
        &[0x4C80, 0x4C8A, 0x4C8B, 0x4C8C, 0x4C90, 0x4C9A],
    ),
    p(
        "DG1",
        XeLegacy,
        true,
        false,
        false,
        &[0x4905, 0x4906, 0x4907, 0x4908, 0x4909],
    ),
    p(
        "ADL-S",
        XeLegacy,
        false,
        false,
        false,
        &[
            0x4680, 0x4682, 0x4688, 0x468A, 0x468B, 0x4690, 0x4692, 0x4693,
        ],
    ),
    p(
        "ADL-P",
        XeLegacy,
        false,
        false,
        false,
        &[
            0x46A0, 0x46A1, 0x46A2, 0x46A3, 0x46A6, 0x46A8, 0x46AA, 0x462A, 0x4626, 0x4628, 0x46B0,
            0x46B1, 0x46B2, 0x46B3, 0x46C0, 0x46C1, 0x46C2, 0x46C3,
        ],
    ),
    p(
        "ADL-N",
        XeLegacy,
        false,
        false,
        false,
        &[0x46D0, 0x46D1, 0x46D2, 0x46D3, 0x46D4],
    ),
    p(
        "RPL-S",
        XeLegacy,
        false,
        false,
        false,
        &[
            0xA780, 0xA781, 0xA782, 0xA783, 0xA788, 0xA789, 0xA78A, 0xA78B,
        ],
    ),
    p(
        "RPL-U",
        XeLegacy,
        false,
        false,
        false,
        &[0xA721, 0xA7A1, 0xA7A9, 0xA7AC, 0xA7AD],
    ),
    p(
        "RPL-P",
        XeLegacy,
        false,
        false,
        false,
        &[0xA720, 0xA7A0, 0xA7A8, 0xA7AA, 0xA7AB],
    ),
];

/// Look a PCI device id up.
pub fn lookup(device_id: u32) -> Option<&'static IntelPlatform> {
    INTEL_PLATFORMS.iter().find(|p| p.ids.contains(&device_id))
}

/// Family of a device id, including the "older than Gen12" fallback.
///
/// Every Gen9–Gen11 integrated id sits in the 0x0100–0x0FFF, 0x1600–0x1FFF,
/// 0x22xx, 0x3Exx, 0x5Axx, 0x87xx–0x8Axx, 0x9Bxx, 0x45xx and 0x4Exx blocks
/// (pciids.h `INTEL_SKL`..`INTEL_JSL` macros); those map to
/// [`IntelFamily::PreXe`].
pub fn family(device_id: u32) -> IntelFamily {
    if let Some(p) = lookup(device_id) {
        return p.family;
    }
    let hi = device_id >> 8;
    match hi {
        0x01..=0x0F
        | 0x16..=0x1F
        | 0x22
        | 0x31
        | 0x3E
        | 0x45
        | 0x4E
        | 0x59
        | 0x5A
        | 0x87
        | 0x8A
        | 0x9B => IntelFamily::PreXe,
        _ => IntelFamily::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_unique() {
        let mut all: Vec<u32> = INTEL_PLATFORMS
            .iter()
            .flat_map(|p| p.ids.iter().copied())
            .collect();
        let n = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), n, "an id appears in two platforms");
    }

    #[test]
    fn known_cards() {
        let b580 = lookup(0xE20B).unwrap();
        assert_eq!(b580.family, IntelFamily::ArcBattlemage);
        assert!(b580.discrete && b580.xpu_listed);
        assert_eq!(lookup(0x56A0).unwrap().family, IntelFamily::ArcAlchemist);
        assert!(lookup(0x7D55).unwrap().xpu_listed);
        assert!(!lookup(0x7D45).unwrap().xpu_listed);
        assert_eq!(lookup(0x64A0).unwrap().family, IntelFamily::LunarLake);
        assert_eq!(family(0xA7A0), IntelFamily::XeLegacy);
        // UHD 630 (Coffee Lake) and Iris Plus G7 (Ice Lake).
        assert_eq!(family(0x3E92), IntelFamily::PreXe);
        assert_eq!(family(0x8A52), IntelFamily::PreXe);
        assert_eq!(family(0xF00D), IntelFamily::Unknown);
        // Nova Lake-P ids written `0XD754`..`0XD757` in pciids.h.
        for id in 0xD754..=0xD757 {
            assert_eq!(family(id), IntelFamily::NovaLake, "{id:#06x}");
        }
        assert!(lookup(0x0BD5).unwrap().xpu_listed, "Ponte Vecchio");
    }
}
