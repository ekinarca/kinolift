//! AMD PCI device id → chip, LLVM gfx target and family.
//!
//! On Linux the KFD topology reports the gfx target directly, so this table
//! is the fallback there. On Windows it is the only source: amdsmi,
//! `rocm_smi` and `rocminfo` are unsupported (`TheRock`
//! `docs/development/windows_support.md`), so DXGI's PCI id is all we have.
//!
//! Sources, read 2026-12-20:
//! - device ids and codenames: the PCI ID repository,
//!   <https://github.com/pciutils/pciids/blob/master/pci.ids> (vendor 1002);
//! - codename → gfx target: LLVM `AMDGPUUsage.md` processor table
//!   (<https://github.com/llvm/llvm-project/blob/main/llvm/docs/AMDGPUUsage.md>)
//!   and Mesa `src/amd/common/ac_gpu_info.c`.
//!
//! Ranges only span ids that pci.ids lists for the same chip. Where a
//! pairing is not documented the gfx target is `None` and only the family
//! is claimed (the family is all the support matrix needs).

use crate::report::AmdFamily;

/// One table row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmdChip {
    /// First device id (inclusive).
    pub first: u32,
    /// Last device id (inclusive).
    pub last: u32,
    /// Codename as pci.ids spells it.
    pub chip: &'static str,
    /// LLVM gfx target, when the pairing is documented.
    pub gfx: Option<&'static str>,
    /// Family.
    pub family: AmdFamily,
    /// Integrated graphics.
    pub apu: bool,
}

const fn d(
    first: u32,
    last: u32,
    chip: &'static str,
    gfx: &'static str,
    family: AmdFamily,
) -> AmdChip {
    AmdChip {
        first,
        last,
        chip,
        gfx: Some(gfx),
        family,
        apu: false,
    }
}

const fn a(
    first: u32,
    last: u32,
    chip: &'static str,
    gfx: Option<&'static str>,
    family: AmdFamily,
) -> AmdChip {
    AmdChip {
        first,
        last,
        chip,
        gfx,
        family,
        apu: true,
    }
}

use AmdFamily::{Cdna, Gcn, Polaris, Rdna1, Rdna2, Rdna3, Rdna3_5, Rdna4, Vega};

/// The table, sorted by `first`, non-overlapping (checked by a test).
pub const AMD_CHIPS: &[AmdChip] = &[
    // RDNA 3.5 APUs.
    a(0x1114, 0x1114, "Krackan", Some("gfx1152"), Rdna3_5),
    // GCN 2 APU.
    a(0x1304, 0x131D, "Kaveri", Some("gfx700"), Gcn),
    // RDNA 2 desktop iGPU (Zen 5).
    a(0x13C0, 0x13C0, "Granite Ridge", Some("gfx1036"), Rdna2),
    // RDNA 1.x console-derived APU (BC-250); LLVM gfx1013.
    a(0x13DB, 0x13DB, "Cyan Skillfish", Some("gfx1013"), Rdna1),
    a(0x13FE, 0x13FE, "Cyan Skillfish", Some("gfx1013"), Rdna1),
    a(0x1506, 0x1506, "Mendocino", Some("gfx1037"), Rdna2),
    a(0x150E, 0x150E, "Strix Point", Some("gfx1150"), Rdna3_5),
    a(0x1586, 0x1586, "Strix Halo", Some("gfx1151"), Rdna3_5),
    a(0x15BF, 0x15BF, "Phoenix1", Some("gfx1103"), Rdna3),
    a(0x15C8, 0x15C8, "Phoenix2", Some("gfx1103"), Rdna3),
    // 0x15D8 covers Picasso (gfx902) and Raven 2 (gfx909) by revision.
    a(0x15D8, 0x15D8, "Picasso/Raven 2", None, Vega),
    a(0x15DD, 0x15DD, "Raven Ridge", Some("gfx902"), Vega),
    a(0x15E7, 0x15E7, "Barcelo", Some("gfx90c"), Vega),
    a(0x1636, 0x1636, "Renoir", Some("gfx90c"), Vega),
    a(0x1638, 0x1638, "Cezanne", Some("gfx90c"), Vega),
    a(0x163F, 0x163F, "Van Gogh", Some("gfx1033"), Rdna2),
    a(0x164C, 0x164C, "Lucienne", Some("gfx90c"), Vega),
    a(0x164D, 0x164D, "Rembrandt", Some("gfx1035"), Rdna2),
    a(0x164E, 0x164E, "Raphael", Some("gfx1036"), Rdna2),
    a(0x164F, 0x164F, "Phoenix", Some("gfx1103"), Rdna3),
    a(0x1681, 0x1681, "Rembrandt", Some("gfx1035"), Rdna2),
    // Hawk Point is a Phoenix refresh (same GC IP, gfx1103).
    a(0x1900, 0x1901, "Hawk Point", Some("gfx1103"), Rdna3),
    // pci.ids "Krackan2"; Mesa lists an unnamed CHIP_GFX1153, so the exact
    // target is not claimed.
    a(0x1902, 0x1902, "Krackan2", None, Rdna3_5),
    // GCN 1 (Southern Islands): Oland gfx602.
    d(0x6600, 0x6631, "Oland", "gfx602", Gcn),
    // GCN 2 (Sea Islands): Bonaire gfx704.
    d(0x6640, 0x665F, "Bonaire", "gfx704", Gcn),
    // Vega 20: Radeon VII, MI50/60.
    d(0x66A0, 0x66AF, "Vega 20", "gfx906", Vega),
    // GCN 1: Tahiti gfx600.
    d(0x6780, 0x679F, "Tahiti", "gfx600", Gcn),
    // GCN 2: Hawaii is gfx701 (FirePro) or gfx702 (R9 290/390) by board.
    AmdChip {
        first: 0x67A0,
        last: 0x67BE,
        chip: "Hawaii",
        gfx: None,
        family: Gcn,
        apu: false,
    },
    d(
        0x67C0,
        0x67DF,
        "Ellesmere (Polaris 10/20/30)",
        "gfx803",
        Polaris,
    ),
    d(0x67E0, 0x67FF, "Baffin (Polaris 11/21)", "gfx803", Polaris),
    d(0x6800, 0x6819, "Pitcairn", "gfx601", Gcn),
    d(0x6820, 0x683F, "Cape Verde", "gfx601", Gcn),
    d(0x6860, 0x687F, "Vega 10", "gfx900", Vega),
    // GCN 3: Topaz/Iceland, Tonga gfx802.
    d(0x6900, 0x690F, "Topaz", "gfx802", Gcn),
    d(0x6920, 0x693F, "Tonga", "gfx802", Gcn),
    // Polaris 22 (Kaby Lake-G "Vega M"), still gfx803.
    d(0x694C, 0x694F, "Polaris 22", "gfx803", Polaris),
    d(0x6980, 0x699F, "Lexa (Polaris 12)", "gfx803", Polaris),
    d(0x69A0, 0x69AF, "Vega 12", "gfx904", Vega),
    d(0x6FDF, 0x6FDF, "Polaris 20", "gfx803", Polaris),
    d(0x7300, 0x7300, "Fiji", "gfx803", Gcn),
    d(0x7310, 0x731F, "Navi 10", "gfx1010", Rdna1),
    d(0x7340, 0x734F, "Navi 14", "gfx1012", Rdna1),
    d(0x7360, 0x7362, "Navi 12", "gfx1011", Rdna1),
    d(0x7388, 0x738E, "Arcturus (MI100)", "gfx908", Cdna),
    d(0x73A0, 0x73BF, "Navi 21", "gfx1030", Rdna2),
    d(0x73C0, 0x73DF, "Navi 22", "gfx1031", Rdna2),
    d(0x73E0, 0x73EF, "Navi 23", "gfx1032", Rdna2),
    d(0x73F0, 0x73F0, "Navi 33", "gfx1102", Rdna3),
    d(0x73F1, 0x73FF, "Navi 23", "gfx1032", Rdna2),
    d(0x7408, 0x740F, "Aldebaran (MI200)", "gfx90a", Cdna),
    d(0x7420, 0x743F, "Navi 24", "gfx1034", Rdna2),
    d(0x7448, 0x745E, "Navi 31", "gfx1100", Rdna3),
    d(0x7460, 0x747E, "Navi 32", "gfx1101", Rdna3),
    d(0x7480, 0x749F, "Navi 33", "gfx1102", Rdna3),
    d(0x74A0, 0x74BD, "Aqua Vanjaram (MI300)", "gfx942", Cdna),
    d(0x7550, 0x7551, "Navi 48", "gfx1201", Rdna4),
    d(0x7590, 0x7590, "Navi 44", "gfx1200", Rdna4),
    d(0x75A0, 0x75A8, "MI350", "gfx950", Cdna),
    // GCN 2 low-power APUs.
    a(0x9830, 0x983F, "Kabini", Some("gfx703"), Gcn),
    a(0x9850, 0x985F, "Mullins", Some("gfx703"), Gcn),
    // GCN 3 APUs.
    a(0x9870, 0x9877, "Carrizo", Some("gfx801"), Gcn),
    a(0x98E4, 0x98E4, "Stoney", Some("gfx810"), Gcn),
];

/// Look a PCI device id up.
pub fn lookup(device_id: u32) -> Option<&'static AmdChip> {
    AMD_CHIPS
        .iter()
        .find(|c| (c.first..=c.last).contains(&device_id))
}

/// Family of an LLVM gfx target (`"gfx1100"`).
///
/// Follows LLVM's processor table: gfx6–gfx8 GCN (gfx803/gfx804 Polaris and
/// Fiji share gfx803, so gfx803 is reported as Polaris), gfx900–gfx90c Vega
/// except the CDNA accelerators, gfx101x RDNA1, gfx103x RDNA2, gfx110x
/// RDNA3, gfx115x RDNA3.5, gfx120x RDNA4.
pub fn family_from_gfx(gfx: &str) -> AmdFamily {
    let Some(rest) = gfx.trim().strip_prefix("gfx") else {
        return AmdFamily::Unknown;
    };
    let rest = rest.to_ascii_lowercase();
    match rest.as_str() {
        "908" | "90a" | "940" | "941" | "942" | "950" => return AmdFamily::Cdna,
        "803" | "804" => return AmdFamily::Polaris,
        _ => {}
    }
    if rest.len() == 3 {
        return match rest.as_bytes()[0] {
            b'6' | b'7' | b'8' => AmdFamily::Gcn,
            b'9' => AmdFamily::Vega,
            _ => AmdFamily::Unknown,
        };
    }
    if rest.len() == 4 {
        return match &rest[..3] {
            "101" => AmdFamily::Rdna1,
            "103" => AmdFamily::Rdna2,
            "110" => AmdFamily::Rdna3,
            "115" => AmdFamily::Rdna3_5,
            "120" => AmdFamily::Rdna4,
            _ => AmdFamily::Unknown,
        };
    }
    AmdFamily::Unknown
}

/// Turn KFD's `gfx_target_version` (`major * 10000 + minor * 100 +
/// stepping`, see `kfd_topology.c`) into an LLVM target name: 110000 →
/// `gfx1100`, 90010 → `gfx90a`, 110501 → `gfx1151`.
pub fn gfx_from_kfd_version(v: u32) -> Option<String> {
    if v == 0 {
        return None;
    }
    let major = v / 10_000;
    let minor = (v / 100) % 100;
    let stepping = v % 100;
    if minor > 15 || stepping > 15 {
        return None;
    }
    Some(format!("gfx{major}{minor:x}{stepping:x}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_sorted_and_disjoint() {
        for w in AMD_CHIPS.windows(2) {
            assert!(w[0].first <= w[0].last, "{:?}", w[0]);
            assert!(w[0].last < w[1].first, "{:?} overlaps {:?}", w[0], w[1]);
        }
    }

    #[test]
    fn gfx_and_family_agree() {
        for c in AMD_CHIPS {
            if let Some(g) = c.gfx {
                let f = family_from_gfx(g);
                // Fiji is gfx803 but GCN 3; everything else must agree.
                if c.chip != "Fiji" {
                    assert_eq!(f, c.family, "{c:?}");
                }
            }
        }
    }

    #[test]
    fn known_cards() {
        let xtx = lookup(0x744C).unwrap();
        assert_eq!(
            (xtx.gfx, xtx.family, xtx.apu),
            (Some("gfx1100"), AmdFamily::Rdna3, false)
        );
        assert_eq!(lookup(0x7550).unwrap().gfx, Some("gfx1201"));
        assert_eq!(lookup(0x73F0).unwrap().gfx, Some("gfx1102"));
        assert_eq!(lookup(0x73FF).unwrap().gfx, Some("gfx1032"));
        let halo = lookup(0x1586).unwrap();
        assert_eq!(
            (halo.gfx, halo.family, halo.apu),
            (Some("gfx1151"), AmdFamily::Rdna3_5, true)
        );
        assert_eq!(lookup(0x67DF).unwrap().family, AmdFamily::Polaris);
        assert!(lookup(0x0001).is_none());
    }

    #[test]
    fn kfd_versions() {
        assert_eq!(gfx_from_kfd_version(110_000).as_deref(), Some("gfx1100"));
        assert_eq!(gfx_from_kfd_version(90_010).as_deref(), Some("gfx90a"));
        assert_eq!(gfx_from_kfd_version(110_501).as_deref(), Some("gfx1151"));
        assert_eq!(gfx_from_kfd_version(100_300).as_deref(), Some("gfx1030"));
        assert_eq!(gfx_from_kfd_version(120_001).as_deref(), Some("gfx1201"));
        assert_eq!(gfx_from_kfd_version(90_402).as_deref(), Some("gfx942"));
        assert_eq!(gfx_from_kfd_version(0), None);
    }

    #[test]
    fn families() {
        assert_eq!(family_from_gfx("gfx1151"), AmdFamily::Rdna3_5);
        assert_eq!(family_from_gfx("gfx90c"), AmdFamily::Vega);
        assert_eq!(family_from_gfx("gfx90a"), AmdFamily::Cdna);
        assert_eq!(family_from_gfx("gfx1010"), AmdFamily::Rdna1);
        assert_eq!(family_from_gfx("gfx701"), AmdFamily::Gcn);
        assert_eq!(family_from_gfx("gfx1250"), AmdFamily::Unknown);
        assert_eq!(family_from_gfx("sm_90"), AmdFamily::Unknown);
    }
}
