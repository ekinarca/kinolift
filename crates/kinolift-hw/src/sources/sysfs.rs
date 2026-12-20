//! Linux GPU facts from sysfs and procfs.
//!
//! - `/sys/bus/pci/devices/*`: every PCI function; display controllers have
//!   class `0x03xxxx`. Per device: `vendor`, `device`, `subsystem_vendor`,
//!   `subsystem_device`, `revision`, `boot_vga`, `uevent` (`DRIVER=`), the
//!   amdgpu memory attributes `mem_info_{vram,vis_vram,gtt}_{total,used}`
//!   (<https://docs.kernel.org/gpu/amdgpu/driver-misc.html>) and the `drm/`
//!   card and render nodes. `/sys/class/drm/cardN/device` is a symlink to
//!   the same directory, so reading it here needs no symlinks in fixtures.
//! - `/sys/class/kfd/kfd/topology/nodes/*/properties`: `ROCm`'s view, with
//!   `gfx_target_version` and the PCI location of each GPU node.
//! - `/dev/kfd`: whether `ROCm` can open the device (render group).
//! - `/proc/driver/nvidia/version` and `/proc/driver/nvidia/gpus/*/information`:
//!   NVIDIA's kernel module version, model names and UUIDs, which work even
//!   when NVML cannot be loaded.
//! - `/sys/module/<driver>`: which GPU kernel modules are loaded.
//!
//! Everything goes through [`FsView`], so tests run on recorded trees.

use super::fsview::FsView;
use crate::observe::{KfdNode, ProcNvidiaGpu, SysfsPciGpu, SysfsSnapshot};
use crate::pci::{PciAddress, normalize_uuid};
use crate::report::{ProbeWarning, SourceKind, WarningCode};
use std::io;

const PCI_DEVICES: &str = "sys/bus/pci/devices";
const KFD_NODES: &str = "sys/class/kfd/kfd/topology/nodes";
const GPU_MODULES: &[&str] = &["amdgpu", "radeon", "nvidia", "nouveau", "i915", "xe"];

/// Parse `0x10de` / `10de`.
fn parse_hex(s: &str) -> Option<u32> {
    let t = s.trim();
    let t = t
        .strip_prefix("0x")
        .or_else(|| t.strip_prefix("0X"))
        .unwrap_or(t);
    if t.is_empty() {
        return None;
    }
    u32::from_str_radix(t, 16).ok()
}

fn parse_dec_u64(s: &str) -> Option<u64> {
    s.trim().parse().ok()
}

fn read_opt<F: FsView>(fs: &F, rel: &str) -> Option<String> {
    fs.read_to_string(rel).ok()
}

fn warn_io(source: SourceKind, what: &str, e: &io::Error) -> ProbeWarning {
    let code = if e.kind() == io::ErrorKind::PermissionDenied {
        WarningCode::PermissionDenied
    } else {
        WarningCode::QueryFailed
    };
    ProbeWarning::new(source, code, format!("{what}: {e}"))
}

fn read_pci_gpu<F: FsView>(fs: &F, name: &str) -> Option<SysfsPciGpu> {
    let base = format!("{PCI_DEVICES}/{name}");
    let class = parse_hex(&read_opt(fs, &format!("{base}/class"))?)?;
    if class >> 16 != 0x03 {
        return None;
    }
    let hex = |attr: &str| read_opt(fs, &format!("{base}/{attr}")).and_then(|s| parse_hex(&s));
    let dec = |attr: &str| read_opt(fs, &format!("{base}/{attr}")).and_then(|s| parse_dec_u64(&s));
    let uevent = read_opt(fs, &format!("{base}/uevent")).unwrap_or_default();
    let driver = uevent
        .lines()
        .find_map(|l| l.strip_prefix("DRIVER="))
        .map(|d| d.trim().to_owned())
        .filter(|d| !d.is_empty());
    let (mut drm_cards, mut render_nodes) = (Vec::new(), Vec::new());
    if let Ok(nodes) = fs.list_dir(&format!("{base}/drm")) {
        for n in nodes {
            if n.starts_with("renderD") {
                render_nodes.push(n);
            } else if n.starts_with("card") && !n.contains('-') {
                drm_cards.push(n);
            }
        }
    }
    Some(SysfsPciGpu {
        address: name.parse::<PciAddress>().ok(),
        class,
        vendor_id: hex("vendor").unwrap_or(0),
        device_id: hex("device").unwrap_or(0),
        subsystem_vendor_id: hex("subsystem_vendor"),
        subsystem_device_id: hex("subsystem_device"),
        revision: hex("revision"),
        boot_vga: read_opt(fs, &format!("{base}/boot_vga")).map(|s| s.trim() == "1"),
        driver,
        vram_total: dec("mem_info_vram_total"),
        vram_used: dec("mem_info_vram_used"),
        vis_vram_total: dec("mem_info_vis_vram_total"),
        gtt_total: dec("mem_info_gtt_total"),
        gtt_used: dec("mem_info_gtt_used"),
        drm_cards,
        render_nodes,
    })
}

/// Parse a KFD `properties` file (`key value` per line).
pub fn parse_kfd_properties(node: u32, text: &str) -> KfdNode {
    let mut n = KfdNode {
        node,
        ..KfdNode::default()
    };
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let (Some(k), Some(v)) = (it.next(), it.next()) else {
            continue;
        };
        let Ok(v) = v.parse::<u64>() else { continue };
        let v32 = u32::try_from(v).unwrap_or(u32::MAX);
        match k {
            "gfx_target_version" => n.gfx_target_version = v32,
            "vendor_id" => n.vendor_id = v32,
            "device_id" => n.device_id = v32,
            "domain" => n.domain = v32,
            "location_id" => n.location_id = v32,
            "simd_count" => n.simd_count = v32,
            "drm_render_minor" => n.drm_render_minor = Some(v32),
            _ => {}
        }
    }
    n
}

/// The version from `/proc/driver/nvidia/version`'s first line:
/// `NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.95.05  Release Build ...`.
pub fn parse_proc_nvidia_version(text: &str) -> Option<String> {
    let line = text.lines().find(|l| l.contains("NVRM"))?;
    line.split_whitespace()
        .find(|tok| {
            let parts: Vec<&str> = tok.split('.').collect();
            parts.len() >= 2
                && parts
                    .iter()
                    .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        })
        .map(ToOwned::to_owned)
}

/// Parse `/proc/driver/nvidia/gpus/<bus>/information`.
pub fn parse_proc_nvidia_information(text: &str) -> ProcNvidiaGpu {
    let mut g = ProcNvidiaGpu::default();
    for line in text.lines() {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let v = v.trim();
        match k.trim() {
            "Model" => g.model = Some(v.to_owned()).filter(|s| !s.is_empty()),
            "GPU UUID" => g.uuid = normalize_uuid(v),
            "Bus Location" => g.bus = v.parse().ok(),
            _ => {}
        }
    }
    g
}

/// Read every GPU fact this module knows from `fs`.
pub fn read_sysfs<F: FsView>(fs: &F) -> (SysfsSnapshot, Vec<ProbeWarning>) {
    let mut snap = SysfsSnapshot::default();
    let mut warnings = Vec::new();

    match fs.list_dir(PCI_DEVICES) {
        Ok(names) => {
            snap.pci = names.iter().filter_map(|n| read_pci_gpu(fs, n)).collect();
        }
        Err(e) => warnings.push(warn_io(SourceKind::Sysfs, PCI_DEVICES, &e)),
    }

    match fs.list_dir(KFD_NODES) {
        Ok(nodes) => {
            for n in nodes {
                let Ok(idx) = n.parse::<u32>() else { continue };
                match fs.read_to_string(&format!("{KFD_NODES}/{n}/properties")) {
                    Ok(text) => {
                        let node = parse_kfd_properties(idx, &text);
                        // CPU nodes have no SIMDs and no gfx target.
                        if node.simd_count > 0 || node.gfx_target_version > 0 {
                            snap.kfd_nodes.push(node);
                        }
                    }
                    Err(e) => warnings.push(warn_io(SourceKind::Kfd, &format!("KFD node {n}"), &e)),
                }
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => warnings.push(warn_io(SourceKind::Kfd, KFD_NODES, &e)),
    }
    snap.kfd_present = fs.exists("dev/kfd");
    snap.kfd_accessible = if snap.kfd_present {
        fs.rw_access("dev/kfd")
    } else {
        None
    };

    snap.nvidia_driver_version = read_opt(fs, "proc/driver/nvidia/version")
        .and_then(|t| parse_proc_nvidia_version(&t))
        .or_else(|| {
            read_opt(fs, "sys/module/nvidia/version")
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        });
    if let Ok(buses) = fs.list_dir("proc/driver/nvidia/gpus") {
        for b in buses {
            if let Some(text) = read_opt(fs, &format!("proc/driver/nvidia/gpus/{b}/information")) {
                let mut g = parse_proc_nvidia_information(&text);
                if g.bus.is_none() {
                    g.bus = b.parse().ok();
                }
                snap.nvidia_gpus.push(g);
            }
        }
    }

    snap.modules = GPU_MODULES
        .iter()
        .filter(|m| fs.exists(&format!("sys/module/{m}")))
        .map(|m| (*m).to_owned())
        .collect();

    (snap, warnings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sources::fsview::TreeFs;

    #[test]
    fn proc_nvidia_version_forms() {
        let open = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.95.05  Release Build  (dvs-builder@U16-I3-B13-4-1)  Thu Sep 18 20:41:01 UTC 2025\nGCC version:  gcc version 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04)\n";
        assert_eq!(
            parse_proc_nvidia_version(open).as_deref(),
            Some("580.95.05")
        );
        let closed = "NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.54.14  Thu Feb 22 01:44:30 UTC 2024\n";
        assert_eq!(
            parse_proc_nvidia_version(closed).as_deref(),
            Some("550.54.14")
        );
        assert_eq!(parse_proc_nvidia_version("garbage"), None);
    }

    #[test]
    fn proc_nvidia_information() {
        let t = "Model: \t\t NVIDIA GeForce RTX 4090\nIRQ:   \t\t 180\nGPU UUID: \t GPU-6c3a1d0e-8f4b-4d7e-9a21-0b5c7e9f1a23\nVideo BIOS: \t 95.02.18.80.5f\nBus Type: \t PCIe\nDMA Size: \t 47 bits\nDMA Mask: \t 0x7fffffffffff\nBus Location: \t 0000:01:00.0\nDevice Minor: \t 0\n";
        let g = parse_proc_nvidia_information(t);
        assert_eq!(g.model.as_deref(), Some("NVIDIA GeForce RTX 4090"));
        assert_eq!(
            g.uuid.as_deref(),
            Some("6c3a1d0e-8f4b-4d7e-9a21-0b5c7e9f1a23")
        );
        assert_eq!(g.bus.unwrap().to_string(), "0000:01:00.0");
    }

    #[test]
    fn kfd_properties() {
        let t = "cpu_cores_count 0\nsimd_count 192\ngfx_target_version 110000\nvendor_id 4098\ndevice_id 29772\nlocation_id 768\ndomain 0\ndrm_render_minor 128\n";
        let n = parse_kfd_properties(1, t);
        assert_eq!(n.gfx_target_version, 110_000);
        assert_eq!(n.device_id, 0x744C);
        assert_eq!(n.address().to_string(), "0000:03:00.0");
        assert_eq!(n.drm_render_minor, Some(128));
    }

    #[test]
    fn missing_tree_is_a_warning_not_a_panic() {
        let (snap, w) = read_sysfs(&TreeFs::default());
        assert!(snap.pci.is_empty());
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].source, SourceKind::Sysfs);
    }

    #[test]
    fn filters_non_display_functions() {
        let tree = TreeFs::parse(
            "@dir sys/bus/pci/devices\n0000:00:00.0\n0000:01:00.0\n0000:01:00.1\n\
             @file sys/bus/pci/devices/0000:00:00.0/class\n0x060000\n\
             @file sys/bus/pci/devices/0000:01:00.0/class\n0x030200\n\
             @file sys/bus/pci/devices/0000:01:00.0/vendor\n0x10de\n\
             @file sys/bus/pci/devices/0000:01:00.0/device\n0x2684\n\
             @file sys/bus/pci/devices/0000:01:00.0/uevent\nDRIVER=nvidia\nPCI_ID=10DE:2684\n\
             @file sys/bus/pci/devices/0000:01:00.1/class\n0x040300\n",
        )
        .unwrap();
        let (snap, w) = read_sysfs(&tree);
        assert!(w.is_empty(), "{w:?}");
        assert_eq!(snap.pci.len(), 1);
        let g = &snap.pci[0];
        assert_eq!(
            (g.vendor_id, g.device_id, g.class),
            (0x10DE, 0x2684, 0x03_0200)
        );
        assert_eq!(g.driver.as_deref(), Some("nvidia"));
        assert_eq!(g.boot_vga, None);
    }
}
