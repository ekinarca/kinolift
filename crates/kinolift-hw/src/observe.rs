//! Raw observations: what each API reported, before merging.
//!
//! [`crate::collect`] fills these from the live system; [`crate::assemble`]
//! turns them into a [`crate::HardwareReport`]. Keeping the two apart means
//! the merge and classification logic runs identically on recorded
//! fixtures from machines we do not have (an RTX 4090 box, an Optimus
//! laptop, a Windows Arc system), and `kinolift doctor --raw` can attach
//! them to bug reports.
//!
//! All types deserialise with defaults for missing fields, so hand-written
//! fixtures only need the fields that matter.

use crate::pci::{Luid, PciAddress};
use crate::report::{
    CpuInfo, MemoryInfo, OsInfo, ProbeWarning, SourceReport, VulkanDevice, VulkanLibrary,
};
use serde::{Deserialize, Serialize};

/// Host facts (OS, CPU, RAM).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostInfo {
    /// Operating system.
    pub os: OsInfo,
    /// CPU.
    pub cpu: CpuInfo,
    /// RAM.
    pub memory: MemoryInfo,
}

/// Everything every source reported.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Observations {
    /// Linux sysfs / procfs.
    pub sysfs: Option<SysfsSnapshot>,
    /// Windows DXGI adapters, in high-performance preference order.
    pub dxgi: Vec<DxgiAdapter>,
    /// NVIDIA NVML.
    pub nvml: Option<NvmlSnapshot>,
    /// `nvidia-smi` fallback rows.
    pub nvidia_smi: Vec<SmiGpu>,
    /// Vulkan physical devices.
    pub vulkan: Vec<VulkanDevice>,
    /// Apple Metal devices.
    pub metal: Vec<MetalDevice>,
    /// Status of each source.
    pub sources: Vec<SourceReport>,
    /// Warnings raised while collecting.
    pub warnings: Vec<ProbeWarning>,
    /// The Vulkan library the devices came from.
    pub vulkan_library: Option<VulkanLibrary>,
}

/// A display-class PCI function from `/sys/bus/pci/devices/*`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SysfsPciGpu {
    /// PCI address (directory name).
    pub address: Option<PciAddress>,
    /// `class` (0x03xxxx for display controllers).
    pub class: u32,
    /// `vendor`.
    pub vendor_id: u32,
    /// `device`.
    pub device_id: u32,
    /// `subsystem_vendor`.
    pub subsystem_vendor_id: Option<u32>,
    /// `subsystem_device`.
    pub subsystem_device_id: Option<u32>,
    /// `revision`.
    pub revision: Option<u32>,
    /// `boot_vga`.
    pub boot_vga: Option<bool>,
    /// Bound kernel driver (`uevent` `DRIVER=`).
    pub driver: Option<String>,
    /// `mem_info_vram_total` (amdgpu).
    pub vram_total: Option<u64>,
    /// `mem_info_vram_used` (amdgpu).
    pub vram_used: Option<u64>,
    /// `mem_info_vis_vram_total` (amdgpu, CPU-visible VRAM).
    pub vis_vram_total: Option<u64>,
    /// `mem_info_gtt_total` (amdgpu).
    pub gtt_total: Option<u64>,
    /// `mem_info_gtt_used` (amdgpu).
    pub gtt_used: Option<u64>,
    /// DRM card nodes under `drm/` (`card0`).
    pub drm_cards: Vec<String>,
    /// DRM render nodes under `drm/` (`renderD128`).
    pub render_nodes: Vec<String>,
}

/// A GPU node from `/sys/class/kfd/kfd/topology/nodes/*/properties`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct KfdNode {
    /// Node number (directory name).
    pub node: u32,
    /// `gfx_target_version`.
    pub gfx_target_version: u32,
    /// `vendor_id`.
    pub vendor_id: u32,
    /// `device_id`.
    pub device_id: u32,
    /// `domain`.
    pub domain: u32,
    /// `location_id`.
    pub location_id: u32,
    /// `simd_count`.
    pub simd_count: u32,
    /// `drm_render_minor`.
    pub drm_render_minor: Option<u32>,
}

impl KfdNode {
    /// PCI address of this node.
    pub fn address(&self) -> PciAddress {
        PciAddress::from_kfd(self.domain, self.location_id)
    }
}

/// `/proc/driver/nvidia/gpus/*/information`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ProcNvidiaGpu {
    /// `Bus Location`.
    pub bus: Option<PciAddress>,
    /// `Model`.
    pub model: Option<String>,
    /// `GPU UUID`, normalised.
    pub uuid: Option<String>,
}

/// Linux sysfs and procfs facts.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SysfsSnapshot {
    /// Display-class PCI functions.
    pub pci: Vec<SysfsPciGpu>,
    /// KFD GPU nodes (CPU-only nodes are dropped).
    pub kfd_nodes: Vec<KfdNode>,
    /// `/dev/kfd` exists.
    pub kfd_present: bool,
    /// `/dev/kfd` is readable and writable by this user (render group).
    pub kfd_accessible: Option<bool>,
    /// Driver version from `/proc/driver/nvidia/version` or
    /// `/sys/module/nvidia/version`.
    pub nvidia_driver_version: Option<String>,
    /// `/proc/driver/nvidia/gpus/*`.
    pub nvidia_gpus: Vec<ProcNvidiaGpu>,
    /// GPU kernel modules loaded (`/sys/module/{amdgpu,nvidia,i915,xe,nouveau,radeon}`).
    pub modules: Vec<String>,
}

/// One DXGI adapter (`DXGI_ADAPTER_DESC1/3` plus `QueryVideoMemoryInfo`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DxgiAdapter {
    /// Position in `EnumAdapterByGpuPreference(HIGH_PERFORMANCE)` order.
    pub order: u32,
    /// `Description`.
    pub description: String,
    /// `VendorId`.
    pub vendor_id: u32,
    /// `DeviceId`.
    pub device_id: u32,
    /// `SubSysId` (subsystem device id in the high 16 bits, vendor low).
    pub subsys_id: u32,
    /// `Revision`.
    pub revision: u32,
    /// `DedicatedVideoMemory`.
    pub dedicated_video_memory: u64,
    /// `DedicatedSystemMemory`.
    pub dedicated_system_memory: u64,
    /// `SharedSystemMemory`.
    pub shared_system_memory: u64,
    /// `AdapterLuid`.
    pub luid: Option<Luid>,
    /// `DXGI_ADAPTER_FLAG_SOFTWARE`.
    pub software: bool,
    /// User-mode driver version fields (`CheckInterfaceSupport`).
    pub umd_version: Option<[u16; 4]>,
    /// Local segment budget.
    pub local_budget: Option<u64>,
    /// Local segment usage.
    pub local_usage: Option<u64>,
    /// Non-local segment budget.
    pub non_local_budget: Option<u64>,
    /// Non-local segment usage.
    pub non_local_usage: Option<u64>,
}

/// One NVML device.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct NvmlDevice {
    /// NVML index.
    pub index: u32,
    /// `nvmlDeviceGetName`.
    pub name: String,
    /// `nvmlDeviceGetUUID`, normalised.
    pub uuid: Option<String>,
    /// `nvmlPciInfo_t::busId`.
    pub bus_id: Option<PciAddress>,
    /// `nvmlPciInfo_t::pciDeviceId` (device id high 16 bits, vendor low).
    pub pci_device_id: u32,
    /// `nvmlPciInfo_t::pciSubSystemId`.
    pub pci_subsystem_id: u32,
    /// Compute capability major.
    pub cc_major: Option<u32>,
    /// Compute capability minor.
    pub cc_minor: Option<u32>,
    /// Total memory.
    pub memory_total: Option<u64>,
    /// Free memory.
    pub memory_free: Option<u64>,
    /// Used memory.
    pub memory_used: Option<u64>,
}

/// NVML system and device facts.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct NvmlSnapshot {
    /// `nvmlSystemGetDriverVersion`.
    pub driver_version: Option<String>,
    /// `nvmlSystemGetCudaDriverVersion_v2` (`1000 * major + 10 * minor`).
    pub cuda_driver_version: Option<u32>,
    /// Devices.
    pub devices: Vec<NvmlDevice>,
}

/// One `nvidia-smi --query-gpu` row.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SmiGpu {
    /// `index`.
    pub index: u32,
    /// `name`.
    pub name: String,
    /// `pci.bus_id`.
    pub bus_id: Option<PciAddress>,
    /// `uuid`, normalised.
    pub uuid: Option<String>,
    /// `driver_version`.
    pub driver_version: Option<String>,
    /// `memory.total` in bytes.
    pub memory_total: Option<u64>,
    /// `memory.used` in bytes.
    pub memory_used: Option<u64>,
    /// `memory.free` in bytes.
    pub memory_free: Option<u64>,
    /// `compute_cap` as (major, minor).
    pub compute_cap: Option<(u32, u32)>,
    /// `pci.device_id` (device id high 16 bits, vendor low).
    pub pci_device_id: Option<u32>,
}

/// One Metal device (`MTLCopyAllDevices`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent Metal capability flags"
)]
pub struct MetalDevice {
    /// `name`.
    pub name: String,
    /// `registryID`.
    pub registry_id: u64,
    /// `hasUnifiedMemory`.
    pub unified_memory: bool,
    /// `recommendedMaxWorkingSetSize`.
    pub recommended_working_set: u64,
    /// `currentAllocatedSize`: memory this process has allocated on the
    /// device (not system-wide use).
    pub current_allocated: u64,
    /// `isLowPower`.
    pub low_power: bool,
    /// `isRemovable` (eGPU).
    pub removable: bool,
    /// `isHeadless`.
    pub headless: bool,
    /// Highest `MTLGPUFamilyAppleN`.
    pub apple_family: Option<u32>,
    /// `MTLGPUFamilyMac2`.
    pub mac2: bool,
    /// `MTLGPUFamilyMetal3`.
    pub metal3: bool,
    /// `MTLGPUFamilyMetal4`.
    pub metal4: bool,
    /// `architecture.name` (macOS 14+).
    pub architecture: Option<String>,
    /// `IORegistry` `gpu-core-count` (Apple Silicon).
    pub gpu_cores: Option<u32>,
    /// `IORegistry` `vendor-id` of the PCI parent (Intel Macs).
    pub pci_vendor_id: Option<u32>,
    /// `IORegistry` `device-id` of the PCI parent (Intel Macs).
    pub pci_device_id: Option<u32>,
}
