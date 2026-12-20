//! Cross-API merge: one [`GpuInfo`] per physical GPU.
//!
//! Every record from every source becomes a node. Nodes are joined:
//!
//! 1. **Exactly**, by equal PCI bus address (sysfs ↔ NVML ↔ `nvidia-smi` ↔
//!    `/proc/driver/nvidia` ↔ `VK_EXT_pci_bus_info`), equal Windows LUID
//!    (DXGI ↔ Vulkan), equal device UUID (NVML ↔ Vulkan; NVIDIA's Vulkan
//!    `deviceUUID` is the CUDA/NVML GPU UUID), or, on macOS, equal device
//!    name between a Metal device and a Vulkan-on-Metal device when the name
//!    is unique. Links are taken strongest first (the OS assigns addresses
//!    and LUIDs; drivers assign UUIDs), and a link is refused, with a
//!    [`WarningCode::ConflictingIdentity`] warning, when the two groups it
//!    would join contradict each other: different PCI addresses, LUIDs or
//!    vendor-tool GPU UUIDs, or two records of a source that lists every GPU
//!    once (sysfs, DXGI, Metal, NVML, `nvidia-smi`, `/proc/driver/nvidia`).
//!    So a device UUID that a driver reports for two identical cards (Mesa's
//!    ANV derived it from the PCI device id, not the slot) never folds them
//!    into one GPU.
//! 2. **By PCI vendor and device id** for whatever is left, between groups
//!    that share no source and have no conflicting LUID, address or UUID. A
//!    unique pairing is safe; a pairing among identical GPUs is made in
//!    enumeration order and flagged [`MatchConfidence::Ambiguous`] with a
//!    warning.
//!
//! On a hybrid laptop the iGPU and dGPU have different addresses, LUIDs
//! and ids, so they can never merge, and each keeps its own Vulkan index.
//! Several Vulkan drivers for one GPU (RADV next to AMDVLK, Dozen next to a
//! native driver) merge into one entry; the preferred driver becomes
//! [`GpuInfo::vulkan`] and the rest [`GpuInfo::vulkan_alternates`].

use crate::driver::{decode_vulkan_driver_version, dxgi_driver_version};
use crate::ids;
use crate::observe::{
    DxgiAdapter, HostInfo, KfdNode, MetalDevice, NvmlDevice, Observations, ProcNvidiaGpu, SmiGpu,
    SysfsPciGpu,
};
use crate::pci::{Luid, PciAddress, vendor_id};
use crate::report::{
    AmdDetails, AmdFamily, AppleDetails, ComputeCapability, CudaVersion, DriverInfo, GpuInfo,
    GpuKind, GpuMemory, GpuVendor, HardwareReport, IntelDetails, KfdAccess, MatchConfidence,
    MetalSupport, NvidiaDetails, OsFamily, PciIds, ProbeWarning, REPORT_SCHEMA_VERSION, SourceKind,
    VulkanDevice, VulkanDeviceType, VulkanDriverId, WarningCode,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Src {
    Sysfs(usize),
    Dxgi(usize),
    Metal(usize),
    Nvml(usize),
    Smi(usize),
    ProcNv(usize),
    Vulkan(usize),
}

impl Src {
    fn kind(self) -> SourceKind {
        match self {
            Self::Sysfs(_) => SourceKind::Sysfs,
            Self::Dxgi(_) => SourceKind::Dxgi,
            Self::Metal(_) => SourceKind::Metal,
            Self::Nvml(_) => SourceKind::Nvml,
            Self::Smi(_) => SourceKind::NvidiaSmi,
            Self::ProcNv(_) => SourceKind::ProcNvidia,
            Self::Vulkan(_) => SourceKind::Vulkan,
        }
    }

    /// Whether the source lists every GPU at most once. Vulkan does not: each
    /// installed driver for a GPU enumerates it again.
    fn listed_once(self) -> bool {
        !matches!(self, Self::Vulkan(_))
    }

    /// Whether the record's UUID is NVIDIA's GPU UUID from NVIDIA's own
    /// tools. Two of those that differ are two GPUs. A Vulkan `deviceUUID`
    /// only joins records: drivers derive it in their own ways, so two
    /// drivers for one GPU may disagree.
    fn uuid_is_gpu_uuid(self) -> bool {
        matches!(self, Self::Nvml(_) | Self::Smi(_) | Self::ProcNv(_))
    }

    /// Anchors (OS enumerations) sort first so GPU order follows them.
    fn order_key(self) -> (u8, usize) {
        match self {
            Self::Sysfs(i) => (0, i),
            Self::Dxgi(i) => (1, i),
            Self::Metal(i) => (2, i),
            Self::Nvml(i) => (3, i),
            Self::Smi(i) => (4, i),
            Self::ProcNv(i) => (5, i),
            Self::Vulkan(i) => (6, i),
        }
    }
}

#[derive(Debug, Clone)]
struct Node {
    src: Src,
    /// How warnings name the record: its source and index, no identifier.
    label: String,
    luid: Option<Luid>,
    pci: Option<PciAddress>,
    uuid: Option<String>,
    ids: Option<(u32, u32)>,
    metal_name: Option<String>,
}

/// Vendors whose Vulkan `vendorID`/`deviceID` are their PCI ids.
fn is_pci_vendor(v: u32) -> bool {
    matches!(v, vendor_id::NVIDIA | vendor_id::AMD | vendor_id::INTEL)
}

fn split_pci_id(combined: u32) -> (u32, u32) {
    (combined & 0xFFFF, combined >> 16)
}

fn nodes(obs: &Observations, os: OsFamily) -> Vec<Node> {
    let mut n = Vec::new();
    if let Some(s) = &obs.sysfs {
        for (i, g) in s.pci.iter().enumerate() {
            n.push(Node {
                src: Src::Sysfs(i),
                label: format!("sysfs GPU {i}"),
                luid: None,
                pci: g.address,
                uuid: None,
                ids: Some((g.vendor_id, g.device_id)),
                metal_name: None,
            });
        }
        for (i, g) in s.nvidia_gpus.iter().enumerate() {
            n.push(Node {
                src: Src::ProcNv(i),
                label: format!("/proc/driver/nvidia GPU {i}"),
                luid: None,
                pci: g.bus,
                uuid: g.uuid.clone(),
                ids: None,
                metal_name: None,
            });
        }
    }
    for (i, a) in obs.dxgi.iter().enumerate() {
        n.push(Node {
            src: Src::Dxgi(i),
            label: format!("DXGI adapter {i}"),
            luid: a.luid,
            pci: None,
            uuid: None,
            ids: Some((a.vendor_id, a.device_id)),
            metal_name: None,
        });
    }
    for (i, m) in obs.metal.iter().enumerate() {
        n.push(Node {
            src: Src::Metal(i),
            label: format!("Metal device {i}"),
            luid: None,
            pci: None,
            uuid: None,
            ids: m.pci_vendor_id.zip(m.pci_device_id),
            metal_name: Some(m.name.trim().to_ascii_lowercase()),
        });
    }
    if let Some(nv) = &obs.nvml {
        for (i, d) in nv.devices.iter().enumerate() {
            let (v, dev) = split_pci_id(d.pci_device_id);
            n.push(Node {
                src: Src::Nvml(i),
                label: format!("NVML device {}", d.index),
                luid: None,
                pci: d.bus_id,
                uuid: d.uuid.clone(),
                ids: (d.pci_device_id != 0).then_some((v, dev)),
                metal_name: None,
            });
        }
    }
    for (i, s) in obs.nvidia_smi.iter().enumerate() {
        n.push(Node {
            src: Src::Smi(i),
            label: format!("nvidia-smi GPU {}", s.index),
            luid: None,
            pci: s.bus_id,
            uuid: s.uuid.clone(),
            ids: s.pci_device_id.map(split_pci_id),
            metal_name: None,
        });
    }
    for (i, v) in obs.vulkan.iter().enumerate() {
        let on_metal = os == OsFamily::Macos
            || v.driver_id == Some(VulkanDriverId::MOLTENVK)
            || v.driver_id == Some(VulkanDriverId::MESA_KOSMICKRISP);
        n.push(Node {
            src: Src::Vulkan(i),
            label: format!("Vulkan device {}", v.index),
            luid: v.luid,
            pci: v.pci_bus,
            uuid: v.device_uuid.clone(),
            ids: is_pci_vendor(v.vendor_id).then_some((v.vendor_id, v.device_id)),
            metal_name: on_metal.then(|| v.name.trim().to_ascii_lowercase()),
        });
    }
    n
}

struct Dsu(Vec<usize>);

impl Dsu {
    fn find(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            self.0[x] = self.0[self.0[x]];
            x = self.0[x];
        }
        x
    }
    /// Join two roots; returns `(root, absorbed)`.
    fn union_roots(&mut self, ra: usize, rb: usize) -> (usize, usize) {
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.0[hi] = lo;
        (lo, hi)
    }
}

/// A key that joins records exactly, strongest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Link {
    Pci,
    Luid,
    Uuid,
    MetalName,
}

impl Link {
    fn what(self) -> &'static str {
        match self {
            Self::Pci => "a PCI address",
            Self::Luid => "a LUID",
            Self::Uuid => "a device UUID",
            Self::MetalName => "a device name",
        }
    }
}

/// Why two groups of records cannot be one GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Clash {
    Pci,
    Luid,
    GpuUuid,
    Listed(SourceKind),
}

impl Clash {
    fn what(self) -> String {
        match self {
            Self::Pci => "have different PCI addresses".to_owned(),
            Self::Luid => "have different LUIDs".to_owned(),
            Self::GpuUuid => "have different GPU UUIDs".to_owned(),
            Self::Listed(kind) => format!("{} lists them as separate GPUs", source_name(kind)),
        }
    }
}

fn source_name(kind: SourceKind) -> &'static str {
    match kind {
        SourceKind::Sysfs => "sysfs",
        SourceKind::Dxgi => "DXGI",
        SourceKind::Metal => "Metal",
        SourceKind::Nvml => "NVML",
        SourceKind::NvidiaSmi => "nvidia-smi",
        SourceKind::ProcNvidia => "/proc/driver/nvidia",
        SourceKind::Vulkan => "Vulkan",
        SourceKind::Host | SourceKind::Kfd | SourceKind::Iokit | SourceKind::Merge => "the probe",
    }
}

/// What an exactly joined group says about its GPU. Groups are only joined
/// when they agree, so each holds at most one PCI address, one LUID, one
/// GPU UUID and one record of every source that lists GPUs once.
#[derive(Debug, Clone, Default)]
struct Identity {
    pci: Option<PciAddress>,
    luid: Option<Luid>,
    gpu_uuid: Option<String>,
    listed: BTreeSet<SourceKind>,
}

impl Identity {
    fn of(n: &Node) -> Self {
        Self {
            pci: n.pci,
            luid: n.luid,
            gpu_uuid: n.uuid.clone().filter(|_| n.src.uuid_is_gpu_uuid()),
            listed: n
                .src
                .listed_once()
                .then(|| n.src.kind())
                .into_iter()
                .collect(),
        }
    }

    fn clash(&self, other: &Self) -> Option<Clash> {
        fn differ<T: PartialEq>(a: Option<&T>, b: Option<&T>) -> bool {
            matches!((a, b), (Some(x), Some(y)) if x != y)
        }
        if differ(self.pci.as_ref(), other.pci.as_ref()) {
            Some(Clash::Pci)
        } else if differ(self.luid.as_ref(), other.luid.as_ref()) {
            Some(Clash::Luid)
        } else if differ(self.gpu_uuid.as_ref(), other.gpu_uuid.as_ref()) {
            Some(Clash::GpuUuid)
        } else {
            self.listed
                .intersection(&other.listed)
                .next()
                .map(|k| Clash::Listed(*k))
        }
    }

    fn absorb(&mut self, other: Self) {
        self.pci = self.pci.or(other.pci);
        self.luid = self.luid.or(other.luid);
        self.gpu_uuid = self.gpu_uuid.take().or(other.gpu_uuid);
        self.listed.extend(other.listed);
    }
}

/// Every exact link between two records, strongest first, with the shared
/// value (used only to group warnings; it is never printed).
fn links(nodes: &[Node]) -> Vec<(Link, String, usize, usize)> {
    let metal_name_unique = |name: &str| {
        nodes
            .iter()
            .filter(|x| matches!(x.src, Src::Metal(_)) && x.metal_name.as_deref() == Some(name))
            .count()
            == 1
    };
    let mut out = Vec::new();
    for (i, left) in nodes.iter().enumerate() {
        for (j, right) in nodes.iter().enumerate().skip(i + 1) {
            if let Some(p) = left.pci.filter(|p| Some(*p) == right.pci) {
                out.push((Link::Pci, p.to_string(), i, j));
            }
            if let Some(l) = left.luid.filter(|l| Some(*l) == right.luid) {
                out.push((Link::Luid, l.to_string(), i, j));
            }
            if let Some(u) = left
                .uuid
                .as_ref()
                .filter(|u| Some(*u) == right.uuid.as_ref())
            {
                out.push((Link::Uuid, u.clone(), i, j));
            }
            if let (Some(name), Some(other)) = (&left.metal_name, &right.metal_name)
                && name == other
                && matches!(left.src, Src::Metal(_)) != matches!(right.src, Src::Metal(_))
                && metal_name_unique(name)
            {
                out.push((Link::MetalName, name.clone(), i, j));
            }
        }
    }
    out.sort_by_key(|(link, _, i, j)| (*link, *i, *j));
    out
}

#[derive(Debug, Clone)]
struct Group {
    members: Vec<usize>,
    confidence: MatchConfidence,
}

fn group_keys<T: Ord + Clone>(
    g: &Group,
    nodes: &[Node],
    f: impl Fn(&Node) -> Option<T>,
) -> BTreeSet<T> {
    g.members.iter().filter_map(|m| f(&nodes[*m])).collect()
}

fn conflicting<T: Ord>(a: &BTreeSet<T>, b: &BTreeSet<T>) -> bool {
    !a.is_empty() && !b.is_empty() && a.is_disjoint(b)
}

fn compatible(a: &Group, b: &Group, nodes: &[Node]) -> bool {
    let kinds_a: BTreeSet<SourceKind> = a.members.iter().map(|m| nodes[*m].src.kind()).collect();
    let kinds_b: BTreeSet<SourceKind> = b.members.iter().map(|m| nodes[*m].src.kind()).collect();
    if !kinds_a.is_disjoint(&kinds_b) {
        return false;
    }
    let luid = |n: &Node| n.luid;
    let pci = |n: &Node| n.pci;
    let uuid = |n: &Node| n.uuid.clone();
    !(conflicting(&group_keys(a, nodes, luid), &group_keys(b, nodes, luid))
        || conflicting(&group_keys(a, nodes, pci), &group_keys(b, nodes, pci))
        || conflicting(&group_keys(a, nodes, uuid), &group_keys(b, nodes, uuid)))
}

fn shares_ids(a: &Group, b: &Group, nodes: &[Node]) -> bool {
    let norm = |n: &Node| {
        n.ids.map(|(v, d)| {
            let v = if v == vendor_id::QUALCOMM_ACPI {
                vendor_id::QUALCOMM
            } else {
                v
            };
            (v, d)
        })
    };
    !group_keys(a, nodes, norm).is_disjoint(&group_keys(b, nodes, norm))
}

fn group(nodes: &[Node], warnings: &mut Vec<ProbeWarning>) -> Vec<Group> {
    let count = nodes.len();
    let mut dsu = Dsu((0..count).collect());
    let mut identity: Vec<Identity> = nodes.iter().map(Identity::of).collect();
    // Refused links, by what they shared: the records involved.
    let mut refused: BTreeMap<(Link, Clash, String), BTreeSet<usize>> = BTreeMap::new();
    for (link, shared, i, j) in links(nodes) {
        let (ri, rj) = (dsu.find(i), dsu.find(j));
        if ri == rj {
            continue;
        }
        if let Some(clash) = identity[ri].clash(&identity[rj]) {
            refused
                .entry((link, clash, shared))
                .or_default()
                .extend([i, j]);
            continue;
        }
        let (root, absorbed) = dsu.union_roots(ri, rj);
        let taken = std::mem::take(&mut identity[absorbed]);
        identity[root].absorb(taken);
    }
    for ((link, clash, _), records) in refused {
        let mut records: Vec<&Node> = records.iter().map(|r| &nodes[*r]).collect();
        records.sort_by_key(|n| n.src.order_key());
        let labels: Vec<String> = records.iter().map(|n| n.label.clone()).collect();
        warnings.push(ProbeWarning::new(
            SourceKind::Merge,
            WarningCode::ConflictingIdentity,
            format!(
                "{} share {} but {}, so they are kept as separate GPUs",
                join_names(&labels),
                link.what(),
                clash.what()
            ),
        ));
    }
    let mut groups: Vec<Group> = Vec::new();
    let mut root_of: Vec<Option<usize>> = vec![None; count];
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by_key(|i| nodes[*i].src.order_key());
    for i in order {
        let r = dsu.find(i);
        if let Some(g) = root_of[r] {
            groups[g].members.push(i);
        } else {
            root_of[r] = Some(groups.len());
            groups.push(Group {
                members: vec![i],
                confidence: MatchConfidence::SingleSource,
            });
        }
    }
    for g in &mut groups {
        if g.members.len() > 1 {
            g.confidence = MatchConfidence::Exact;
        }
    }
    weak_merge(groups, nodes, warnings)
}

/// `a`, `a and b`, `a, b and c`.
fn join_names(names: &[String]) -> String {
    match names {
        [] => String::new(),
        [one] => one.clone(),
        [head @ .., last] => format!("{} and {last}", head.join(", ")),
    }
}

fn weak_merge(
    mut groups: Vec<Group>,
    nodes: &[Node],
    warnings: &mut Vec<ProbeWarning>,
) -> Vec<Group> {
    let mut i = 0;
    while i < groups.len() {
        loop {
            let cands: Vec<usize> = ((i + 1)..groups.len())
                .filter(|j| {
                    shares_ids(&groups[i], &groups[*j], nodes)
                        && compatible(&groups[i], &groups[*j], nodes)
                })
                .collect();
            let Some(&j) = cands.first() else { break };
            let rivals = (0..groups.len())
                .filter(|k| *k != i && *k != j)
                .filter(|k| {
                    shares_ids(&groups[*k], &groups[j], nodes)
                        && compatible(&groups[*k], &groups[j], nodes)
                })
                .count();
            let ambiguous = cands.len() > 1 || rivals > 0;
            let other = groups.remove(j);
            let g = &mut groups[i];
            g.members.extend(other.members);
            // A join by device id is the weakest link of the group, even when
            // its pieces were matched exactly.
            g.confidence = if ambiguous
                || g.confidence == MatchConfidence::Ambiguous
                || other.confidence == MatchConfidence::Ambiguous
            {
                MatchConfidence::Ambiguous
            } else {
                MatchConfidence::ByDeviceId
            };
            if ambiguous {
                let ids = groups[i]
                    .members
                    .iter()
                    .find_map(|m| nodes[*m].ids)
                    .map_or_else(String::new, |(v, d)| format!("{v:04x}:{d:04x}"));
                warnings.push(ProbeWarning::new(
                    SourceKind::Merge,
                    WarningCode::AmbiguousMatch,
                    format!(
                        "several identical GPUs ({ids}); records were paired in enumeration order"
                    ),
                ));
            }
        }
        i += 1;
    }
    groups
}

/// Records of one group, by source. A group holds at most one record of
/// every source but Vulkan ([`Identity`] in the exact phase, disjoint
/// sources in the weak one).
#[derive(Default)]
struct Parts<'a> {
    sysfs: Option<&'a SysfsPciGpu>,
    dxgi: Option<&'a DxgiAdapter>,
    metal: Option<&'a MetalDevice>,
    nvml: Option<&'a NvmlDevice>,
    smi: Option<&'a SmiGpu>,
    procnv: Option<&'a ProcNvidiaGpu>,
    vulkan: Vec<&'a VulkanDevice>,
}

fn parts<'a>(g: &Group, nodes: &[Node], obs: &'a Observations) -> Parts<'a> {
    let mut p = Parts::default();
    for m in &g.members {
        match nodes[*m].src {
            Src::Sysfs(i) => {
                p.sysfs = p
                    .sysfs
                    .or_else(|| obs.sysfs.as_ref().and_then(|s| s.pci.get(i)));
            }
            Src::ProcNv(i) => {
                p.procnv = p
                    .procnv
                    .or_else(|| obs.sysfs.as_ref().and_then(|s| s.nvidia_gpus.get(i)));
            }
            Src::Dxgi(i) => p.dxgi = p.dxgi.or_else(|| obs.dxgi.get(i)),
            Src::Metal(i) => p.metal = p.metal.or_else(|| obs.metal.get(i)),
            Src::Nvml(i) => {
                p.nvml = p
                    .nvml
                    .or_else(|| obs.nvml.as_ref().and_then(|n| n.devices.get(i)));
            }
            Src::Smi(i) => p.smi = p.smi.or_else(|| obs.nvidia_smi.get(i)),
            Src::Vulkan(i) => {
                if let Some(v) = obs.vulkan.get(i) {
                    p.vulkan.push(v);
                }
            }
        }
    }
    p
}

/// Lower is better: hardware drivers over layered ones over software, RADV
/// over the discontinued AMDVLK, then enumeration order.
fn vulkan_rank(v: &VulkanDevice) -> (u8, u32) {
    let mut score = 0u8;
    if v.is_software() {
        score += 8;
    }
    if v.driver_id == Some(VulkanDriverId::MESA_DOZEN)
        || v.driver_id == Some(VulkanDriverId::MESA_VENUS)
    {
        score += 4;
    }
    if v.driver_id == Some(VulkanDriverId::AMD_OPEN_SOURCE) {
        score += 2;
    }
    if !v.has_compute_queue {
        score += 1;
    }
    (score, v.index)
}

/// Drop a Mesa driver's trailing `(RADV NAVI31)` / `(BMG G21)` decoration.
fn clean_vulkan_name(v: &VulkanDevice) -> String {
    let mesa = matches!(
        v.driver_id,
        Some(
            VulkanDriverId::MESA_RADV
                | VulkanDriverId::INTEL_OPEN_SOURCE_MESA
                | VulkanDriverId::MESA_NVK
        )
    );
    if mesa
        && v.name.ends_with(')')
        && let Some((head, _)) = v.name.rsplit_once(" (")
    {
        return head.trim().to_owned();
    }
    v.name.clone()
}

fn vendor_from_name(name: &str) -> Option<u32> {
    let l = name.to_ascii_lowercase();
    if l.starts_with("apple ") {
        Some(vendor_id::APPLE)
    } else if l.contains("nvidia") || l.contains("geforce") || l.contains("quadro") {
        Some(vendor_id::NVIDIA)
    } else if l.contains("amd") || l.contains("radeon") {
        Some(vendor_id::AMD)
    } else if l.contains("intel") {
        Some(vendor_id::INTEL)
    } else {
        None
    }
}

fn first<T>(opts: impl IntoIterator<Item = Option<T>>) -> Option<T> {
    opts.into_iter().flatten().next()
}

struct Built {
    gpu: GpuInfo,
    order: (u8, usize),
}

#[allow(
    clippy::too_many_lines,
    reason = "one precedence table per field, kept together for review"
)]
fn build(
    g: &Group,
    nodes: &[Node],
    obs: &Observations,
    os: OsFamily,
    warnings: &mut Vec<ProbeWarning>,
) -> Built {
    let p = parts(g, nodes, obs);
    let mut vulkans = p.vulkan.clone();
    vulkans.sort_by_key(|v| vulkan_rank(v));
    let selected = vulkans.first().copied();
    if vulkans.len() > 1 {
        let names: Vec<String> = vulkans
            .iter()
            .map(|v| {
                format!(
                    "#{} {}",
                    v.index,
                    v.driver_name.clone().unwrap_or_else(|| v.name.clone())
                )
            })
            .collect();
        warnings.push(ProbeWarning::new(
            SourceKind::Vulkan,
            WarningCode::DuplicateVulkanDriver,
            format!(
                "one GPU is exposed by several Vulkan drivers: {}",
                names.join(", ")
            ),
        ));
    }

    let nvml_ids = p
        .nvml
        .filter(|d| d.pci_device_id != 0)
        .map(|d| split_pci_id(d.pci_device_id));
    let smi_ids = p.smi.and_then(|s| s.pci_device_id).map(split_pci_id);
    let metal_vendor = p
        .metal
        .and_then(|m| m.pci_vendor_id.or_else(|| vendor_from_name(&m.name)));
    let vendor_id = first([
        p.sysfs.map(|s| s.vendor_id).filter(|v| *v != 0),
        p.dxgi.map(|d| d.vendor_id),
        nvml_ids.map(|i| i.0),
        p.nvml.map(|_| vendor_id::NVIDIA),
        smi_ids.map(|i| i.0),
        p.smi.map(|_| vendor_id::NVIDIA),
        p.procnv.map(|_| vendor_id::NVIDIA),
        metal_vendor,
        selected.map(|v| v.vendor_id),
    ]);
    let vendor = vendor_id.map_or(GpuVendor::Other, GpuVendor::from_id);

    let pci_ids = if let Some(s) = p.sysfs {
        Some(PciIds {
            vendor_id: s.vendor_id,
            device_id: s.device_id,
            subsystem_vendor_id: s.subsystem_vendor_id,
            subsystem_device_id: s.subsystem_device_id,
            revision: s.revision,
        })
    } else if let Some(d) = p.dxgi.filter(|d| !d.software) {
        Some(PciIds {
            vendor_id: d.vendor_id,
            device_id: d.device_id,
            subsystem_vendor_id: (d.subsys_id != 0).then_some(d.subsys_id & 0xFFFF),
            subsystem_device_id: (d.subsys_id != 0).then_some(d.subsys_id >> 16),
            revision: Some(d.revision),
        })
    } else if let Some((v, dev)) = nvml_ids {
        let sub = p.nvml.map(|n| n.pci_subsystem_id).filter(|s| *s != 0);
        Some(PciIds {
            vendor_id: v,
            device_id: dev,
            subsystem_vendor_id: sub.map(|s| s & 0xFFFF),
            subsystem_device_id: sub.map(|s| s >> 16),
            revision: None,
        })
    } else if let Some((v, dev)) = smi_ids {
        Some(PciIds {
            vendor_id: v,
            device_id: dev,
            subsystem_vendor_id: None,
            subsystem_device_id: None,
            revision: None,
        })
    } else if let Some((v, dev)) = p.metal.and_then(|m| m.pci_vendor_id.zip(m.pci_device_id)) {
        Some(PciIds {
            vendor_id: v,
            device_id: dev,
            subsystem_vendor_id: None,
            subsystem_device_id: None,
            revision: None,
        })
    } else {
        selected
            .filter(|v| is_pci_vendor(v.vendor_id))
            .map(|v| PciIds {
                vendor_id: v.vendor_id,
                device_id: v.device_id,
                subsystem_vendor_id: None,
                subsystem_device_id: None,
                revision: None,
            })
    };
    let device_id = pci_ids.map(|i| i.device_id);

    let bus_id = first([
        p.sysfs.and_then(|s| s.address),
        p.nvml.and_then(|n| n.bus_id),
        p.smi.and_then(|s| s.bus_id),
        p.procnv.and_then(|n| n.bus),
        vulkans.iter().find_map(|v| v.pci_bus),
    ]);
    let luid = first([
        p.dxgi.and_then(|d| d.luid),
        vulkans.iter().find_map(|v| v.luid),
    ]);
    let uuid = first([
        p.nvml.and_then(|n| n.uuid.clone()),
        p.smi.and_then(|s| s.uuid.clone()),
        p.procnv.and_then(|n| n.uuid.clone()),
        selected.and_then(|v| v.device_uuid.clone()),
    ]);

    // Name.
    let amd_chip = (vendor == GpuVendor::Amd)
        .then(|| device_id.and_then(ids::amd::lookup))
        .flatten();
    let intel_plat = (vendor == GpuVendor::Intel)
        .then(|| device_id.and_then(ids::intel::lookup))
        .flatten();
    let name = first([
        p.nvml.map(|n| n.name.clone()).filter(|s| !s.is_empty()),
        p.dxgi
            .map(|d| d.description.clone())
            .filter(|s| !s.is_empty()),
        p.metal.map(|m| m.name.clone()).filter(|s| !s.is_empty()),
        p.procnv.and_then(|n| n.model.clone()),
        selected.map(clean_vulkan_name).filter(|s| !s.is_empty()),
        p.smi.map(|s| s.name.clone()).filter(|s| !s.is_empty()),
        amd_chip.map(|c| format!("AMD Radeon ({})", c.chip)),
        intel_plat.map(|c| format!("Intel Graphics ({})", c.platform)),
    ])
    .unwrap_or_else(|| match (vendor_id, device_id) {
        (Some(v), Some(d)) => format!("GPU {v:04x}:{d:04x}"),
        _ => "Unknown GPU".to_owned(),
    });

    let apple_silicon = p
        .metal
        .is_some_and(|m| m.unified_memory && m.name.starts_with("Apple "));
    let kind = classify_kind(
        &p,
        vendor,
        vendor_id,
        device_id,
        apple_silicon,
        amd_chip,
        intel_plat,
    );

    // Memory.
    let sys_free = p
        .sysfs
        .and_then(|s| s.vram_total.zip(s.vram_used))
        .map(|(t, u)| t.saturating_sub(u));
    let dxgi_free = p
        .dxgi
        .and_then(|d| d.local_budget.zip(d.local_usage))
        .map(|(b, u)| b.saturating_sub(u));
    let selected_discrete = selected.filter(|v| v.device_type == VulkanDeviceType::DiscreteGpu);
    let memory = GpuMemory {
        dedicated_bytes: if apple_silicon {
            None
        } else {
            first([
                p.nvml.and_then(|n| n.memory_total),
                p.dxgi.map(|d| d.dedicated_video_memory).filter(|v| *v > 0),
                p.sysfs.and_then(|s| s.vram_total),
                p.smi.and_then(|s| s.memory_total),
                selected_discrete
                    .map(|v| v.device_local_bytes)
                    .filter(|v| *v > 0),
            ])
        },
        shared_bytes: first([
            p.dxgi.map(|d| d.shared_system_memory).filter(|v| *v > 0),
            p.sysfs.and_then(|s| s.gtt_total),
        ]),
        unified: apple_silicon,
        recommended_working_set_bytes: p
            .metal
            .map(|m| m.recommended_working_set)
            .filter(|v| *v > 0),
        budget_bytes: first([
            p.dxgi.and_then(|d| d.local_budget),
            selected.and_then(VulkanDevice::device_local_budget),
        ]),
        used_bytes: first([
            p.nvml.and_then(|n| n.memory_used),
            p.sysfs.and_then(|s| s.vram_used),
            p.smi.and_then(|s| s.memory_used),
            p.dxgi.and_then(|d| d.local_usage),
        ]),
        free_bytes: first([
            p.nvml.and_then(|n| n.memory_free),
            p.smi.and_then(|s| s.memory_free),
            sys_free,
            dxgi_free,
            selected.and_then(VulkanDevice::device_local_budget_free),
        ]),
    };

    // Driver.
    let sys = obs.sysfs.as_ref();
    let driver_version = if vendor == GpuVendor::Nvidia {
        first([
            obs.nvml
                .as_ref()
                .and_then(|n| n.driver_version.clone())
                .filter(|_| p.nvml.is_some()),
            p.smi.and_then(|s| s.driver_version.clone()),
            sys.and_then(|s| s.nvidia_driver_version.clone())
                .filter(|_| {
                    p.sysfs.and_then(|s| s.driver.as_deref()) == Some("nvidia")
                        || p.procnv.is_some()
                }),
            p.dxgi
                .and_then(|d| d.umd_version)
                .map(|u| dxgi_driver_version(vendor_id::NVIDIA, u)),
            selected
                .filter(|v| {
                    v.driver_id
                        .is_none_or(|d| d == VulkanDriverId::NVIDIA_PROPRIETARY)
                })
                .map(|v| v.driver_version.clone()),
        ])
    } else {
        first([
            p.dxgi
                .and_then(|d| d.umd_version.map(|u| dxgi_driver_version(d.vendor_id, u))),
            selected.map(|v| {
                decode_vulkan_driver_version(v.vendor_id, v.driver_id, v.driver_version_raw, os)
            }),
        ])
    };
    let cuda_driver_version = obs
        .nvml
        .as_ref()
        .filter(|_| p.nvml.is_some())
        .and_then(|n| n.cuda_driver_version)
        .map(|v| CudaVersion {
            major: v / 1000,
            minor: (v % 1000) / 10,
        });
    let driver = DriverInfo {
        kernel_module: p.sysfs.and_then(|s| s.driver.clone()),
        version: driver_version,
        cuda_driver_version,
    };

    // Vendor details.
    let nvidia = (vendor == GpuVendor::Nvidia).then(|| {
        let cc = first([
            p.nvml
                .and_then(|n| n.cc_major.zip(n.cc_minor))
                .filter(|(a, _)| *a > 0)
                .map(|(a, b)| ComputeCapability::new(a, b)),
            p.smi
                .and_then(|s| s.compute_cap)
                .map(|(a, b)| ComputeCapability::new(a, b)),
        ]);
        NvidiaDetails {
            compute_capability: cc,
            architecture: cc.map(ids::nvidia::arch),
            turing_without_tensor_cores: ids::nvidia::turing_without_tensor_cores(
                cc, device_id, &name,
            ),
        }
    });
    let amd = (vendor == GpuVendor::Amd).then(|| {
        let kfd = kfd_for(obs, bus_id, device_id);
        let gfx = first([
            kfd.and_then(|k| ids::amd::gfx_from_kfd_version(k.gfx_target_version)),
            amd_chip.and_then(|c| c.gfx.map(ToOwned::to_owned)),
        ]);
        let family = match gfx.as_deref().map(ids::amd::family_from_gfx) {
            Some(f) if f != AmdFamily::Unknown => f,
            _ => amd_chip.map_or(AmdFamily::Unknown, |c| c.family),
        };
        AmdDetails {
            gfx_target: gfx,
            family,
            chip: amd_chip.map(|c| c.chip.to_owned()),
            apu: amd_chip.is_some_and(|c| c.apu) || kind == GpuKind::Integrated,
            kfd_node: kfd.map(|k| k.node),
            kfd_access: kfd_access(obs, os, p.sysfs.is_some()),
        }
    });
    if let Some(a) = &amd
        && a.family == AmdFamily::Unknown
        && kind != GpuKind::Software
    {
        warnings.push(ProbeWarning::new(
            SourceKind::Merge,
            WarningCode::UnknownDevice,
            format!(
                "AMD device {} is not in the device table; its architecture is unknown",
                device_id.map_or_else(|| "?".to_owned(), |d| format!("0x{d:04x}"))
            ),
        ));
    }
    let intel = (vendor == GpuVendor::Intel).then(|| {
        let family = intel_plat.map_or_else(
            || device_id.map_or(crate::report::IntelFamily::Unknown, ids::intel::family),
            |p| p.family,
        );
        IntelDetails {
            family,
            platform: intel_plat.map(|p| p.platform.to_owned()),
            xmx: intel_plat.map(|p| p.xmx),
            xpu_listed: intel_plat.is_some_and(|p| p.xpu_listed),
        }
    });
    let apple = p.metal.filter(|_| vendor == GpuVendor::Apple).map(|m| {
        let chip = ids::apple::parse_chip(&m.name);
        AppleDetails {
            chip: chip.as_ref().map(|c| c.chip.clone()),
            generation: chip.as_ref().and_then(|c| c.generation).or_else(|| {
                m.architecture
                    .as_deref()
                    .and_then(ids::apple::generation_from_architecture)
            }),
            variant: chip.as_ref().map(|c| c.variant),
            gpu_cores: m.gpu_cores,
            architecture: m.architecture.clone(),
            metal: MetalSupport {
                apple_family: m.apple_family,
                mac2: m.mac2,
                metal3: m.metal3,
                metal4: m.metal4,
            },
            registry_id: Some(m.registry_id),
        }
    });

    let mut sources: BTreeSet<SourceKind> =
        g.members.iter().map(|m| nodes[*m].src.kind()).collect();
    if amd.as_ref().is_some_and(|a| a.kfd_node.is_some()) {
        sources.insert(SourceKind::Kfd);
    }
    let order = g
        .members
        .iter()
        .map(|m| nodes[*m].src.order_key())
        .min()
        .unwrap_or((u8::MAX, usize::MAX));

    let mut vulkan_iter = vulkans.into_iter().cloned();
    let vulkan = vulkan_iter.next();
    Built {
        gpu: GpuInfo {
            name,
            vendor,
            vendor_id,
            kind,
            pci: pci_ids,
            bus_id,
            luid,
            uuid,
            boot_display: p.sysfs.and_then(|s| s.boot_vga),
            memory,
            driver,
            nvidia,
            amd,
            intel,
            apple,
            vulkan,
            vulkan_alternates: vulkan_iter.collect(),
            sources: sources.into_iter().collect(),
            match_confidence: g.confidence,
        },
        order,
    }
}

/// `/dev/kfd` as this user sees it. Only a GPU that sysfs lists is a PCI
/// device of this kernel; under WSL, `ROCm` reaches the GPU through
/// `/dev/dxg` instead, so its absence there says nothing.
fn kfd_access(obs: &Observations, os: OsFamily, in_sysfs: bool) -> KfdAccess {
    let Some(s) = obs
        .sysfs
        .as_ref()
        .filter(|_| os == OsFamily::Linux && in_sysfs)
    else {
        return KfdAccess::Unknown;
    };
    match (s.kfd_present, s.kfd_accessible) {
        (false, _) => KfdAccess::Missing,
        (true, Some(true)) => KfdAccess::Granted,
        (true, Some(false)) => KfdAccess::Denied,
        (true, None) => KfdAccess::Unknown,
    }
}

fn kfd_for(
    obs: &Observations,
    bus: Option<PciAddress>,
    device_id: Option<u32>,
) -> Option<&KfdNode> {
    let nodes = &obs.sysfs.as_ref()?.kfd_nodes;
    if let Some(b) = bus
        && let Some(n) = nodes.iter().find(|n| n.address() == b)
    {
        return Some(n);
    }
    let d = device_id?;
    let mut it = nodes.iter().filter(|n| n.device_id == d);
    let only = it.next()?;
    it.next().is_none().then_some(only)
}

fn classify_kind(
    p: &Parts<'_>,
    vendor: GpuVendor,
    vendor_id: Option<u32>,
    device_id: Option<u32>,
    apple_silicon: bool,
    amd_chip: Option<&ids::amd::AmdChip>,
    intel_plat: Option<&ids::intel::IntelPlatform>,
) -> GpuKind {
    let vk = p.vulkan.iter().min_by_key(|v| vulkan_rank(v)).copied();
    let all_vk_software = !p.vulkan.is_empty() && p.vulkan.iter().all(|v| v.is_software());
    let only_vulkan = p.sysfs.is_none()
        && p.dxgi.is_none()
        && p.metal.is_none()
        && p.nvml.is_none()
        && p.smi.is_none();
    let warp = vendor_id == Some(vendor_id::MICROSOFT)
        && device_id == Some(vendor_id::MICROSOFT_BASIC_RENDER_DEVICE);
    if p.dxgi.is_some_and(|d| d.software) || warp || (all_vk_software && only_vulkan) {
        return GpuKind::Software;
    }
    let virtual_vendor = matches!(
        vendor_id,
        Some(
            vendor_id::VMWARE
                | vendor_id::VIRTUALBOX
                | vendor_id::REDHAT_VIRTIO
                | vendor_id::QEMU
                | vendor_id::PARALLELS
                | vendor_id::MICROSOFT
        )
    );
    if virtual_vendor
        || vk.is_some_and(|v| {
            v.device_type == VulkanDeviceType::VirtualGpu
                || v.driver_id == Some(VulkanDriverId::MESA_VENUS)
        })
    {
        return GpuKind::Virtual;
    }
    if apple_silicon {
        return GpuKind::Unified;
    }
    let vk_kind = vk.and_then(|v| match v.device_type {
        VulkanDeviceType::DiscreteGpu => Some(GpuKind::Discrete),
        VulkanDeviceType::IntegratedGpu => Some(GpuKind::Integrated),
        _ => None,
    });
    match vendor {
        GpuVendor::Amd => match amd_chip {
            Some(c) if c.apu => GpuKind::Integrated,
            Some(_) => GpuKind::Discrete,
            None => vk_kind.unwrap_or_else(|| {
                if p.dxgi.is_some_and(|d| d.dedicated_video_memory < 1 << 30) {
                    GpuKind::Integrated
                } else {
                    GpuKind::Discrete
                }
            }),
        },
        GpuVendor::Intel => match intel_plat {
            Some(pl) if pl.discrete => GpuKind::Discrete,
            Some(_) => GpuKind::Integrated,
            None => vk_kind.unwrap_or(GpuKind::Integrated),
        },
        GpuVendor::Nvidia => vk_kind.unwrap_or(GpuKind::Discrete),
        GpuVendor::Qualcomm | GpuVendor::Arm => GpuKind::Integrated,
        _ => {
            if let Some(m) = p.metal {
                if m.low_power {
                    GpuKind::Integrated
                } else {
                    GpuKind::Discrete
                }
            } else {
                vk_kind.unwrap_or(GpuKind::Unknown)
            }
        }
    }
}

fn kind_rank(k: GpuKind) -> u8 {
    match k {
        GpuKind::Discrete => 0,
        GpuKind::Unified => 1,
        GpuKind::Integrated => 2,
        GpuKind::Unknown => 3,
        GpuKind::Virtual => 4,
        GpuKind::Software => 5,
    }
}

/// Merge raw observations into a report. Pure: the same input always gives
/// the same report, so it runs unchanged on recorded fixtures.
pub fn assemble(host: HostInfo, obs: &Observations) -> HardwareReport {
    let mut warnings = obs.warnings.clone();
    let nodes = nodes(obs, host.os.family);
    let groups = group(&nodes, &mut warnings);
    let mut built: Vec<Built> = groups
        .iter()
        .map(|g| build(g, &nodes, obs, host.os.family, &mut warnings))
        .collect();
    built.sort_by_key(|b| (kind_rank(b.gpu.kind), b.order));
    if let Some(s) = &obs.sysfs
        && s.kfd_present
        && s.kfd_accessible == Some(false)
    {
        warnings.push(ProbeWarning::new(
            SourceKind::Kfd,
            WarningCode::PermissionDenied,
            "/dev/kfd exists but this user cannot open it; ROCm needs membership of the render (and on some \
             distributions video) group",
        ));
    }
    HardwareReport {
        schema_version: REPORT_SCHEMA_VERSION,
        os: host.os,
        cpu: host.cpu,
        memory: host.memory,
        gpus: built.into_iter().map(|b| b.gpu).collect(),
        sources: obs.sources.clone(),
        warnings,
        vulkan_library: obs.vulkan_library.clone(),
        redacted: false,
    }
}
