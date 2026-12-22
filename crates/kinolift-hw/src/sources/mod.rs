//! Probe sources. Each one talks to one API and returns raw
//! [`crate::observe`] records plus warnings; none of them can fail the probe.
//!
//! Pure parsers (sysfs, `nvidia-smi`) compile on every OS so their tests run
//! everywhere; FFI sources compile only where the API exists.

pub mod fsview;
pub mod host;
pub mod nvidia_smi;
// Compiled everywhere so its ABI layout tests run on every host; the probe
// only calls it on Linux and Windows (NVIDIA ships no NVML for macOS).
pub mod nvml;
pub mod subprocess;
pub mod sysfs;
pub mod vulkan;

#[cfg(windows)]
pub mod dxgi;
#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg(windows)]
pub mod windows_arch;
