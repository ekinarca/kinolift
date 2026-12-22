//! Safe Rust API over Tencent ncnn for Kinolift's fast tier.
//!
//! ncnn runs Real-ESRGAN-class models on any Vulkan GPU (NVIDIA, AMD, Intel, Apple through
//! `MoltenVK`, Qualcomm, software `lavapipe`) or on the CPU. This crate wraps the pinned, statically
//! linked build from [`kinolift_ncnn_sys`]:
//!
//! - [`GpuInstance`]: reference-counted guard over ncnn's process-wide Vulkan instance, with an
//!   explicit choice of Vulkan driver ([`VulkanDriver`]) and structured enumeration
//!   ([`GpuDevice`], including ncnn's heap budget).
//! - [`Net`] / [`Extractor`] / [`Mat`]: RAII handles; [`Backend`] picks the CPU or a Vulkan device
//!   by index, and a requested GPU is never silently replaced by the CPU.
//! - [`NetOptions`]: precision ([`Precision::Auto`] by default), threads, layout and the Vulkan
//!   submit threshold as a serialisable value.
//! - [`ModelSpec`] + [`run_tile`] / [`UpscaleModel`]: one tile of planar RGB `0..=1` in,
//!   `scale×` planar RGB out, with each model's range, channel order, alignment and context padding
//!   applied from a JSON sidecar; [`run_tile_into`] writes into a buffer the caller reuses.
//! - [`dni`]: Real-ESRGAN's denoise strength, by blending a model's weights with its weak-denoise
//!   twin's ([`UpscaleModel::from_files_denoised`]).
//! - [`Error`]: ncnn's integer codes mapped to causes ([`ErrorKind`]) the recovery ladder acts on:
//!   out of memory, device lost, bad model, Vulkan unavailable.
//! - [`set_native_log_handler`]: ncnn's own log lines, to the application's logger.
//!
//! # Example
//!
//! ```no_run
//! use kinolift_ncnn::{Backend, GpuConfig, GpuInstance, NetOptions, PlanarImage, UpscaleModel};
//! # fn main() -> Result<(), kinolift_ncnn::Error> {
//! let gpu = GpuInstance::new(&GpuConfig::default())?;
//! // A hardware GPU if there is one; with only a software rasteriser the CPU is faster.
//! let backend = match gpu.preferred_device() {
//!     Some(device) => Backend::Vulkan { gpu: &gpu, device },
//!     None => Backend::Cpu,
//! };
//! let model = UpscaleModel::load(
//!     backend,
//!     &NetOptions::default(),
//!     "third_party/models/realesrgan-ncnn-vulkan-20220424/realesr-animevideov3-x2.json".as_ref(),
//!     true,
//! )?;
//! let tile = PlanarImage::zeros(256, 256, 3)?;
//! let out = model.run_tile(&tile)?;
//! assert_eq!((out.image.width(), out.image.height()), (512, 512));
//! # Ok(()) }
//! ```
//!
//! # Unsafe code
//!
//! The crate denies `unsafe_code` except in the FFI modules (`gpu`, `mat`, `native_log`, `net`,
//! `options`), where every `unsafe` block carries a `SAFETY:` comment. `Send`/`Sync` are
//! implemented only for [`Mat`], [`Net`] (both) and [`Extractor`] (`Send`), each with the
//! reasoning on the type.

pub mod dni;
pub mod error;
pub mod gpu;
pub mod image;
pub mod mat;
pub mod native_log;
pub mod net;
pub mod options;
pub mod spec;
pub mod tile;

pub use dni::{DniError, blend_fp32_weights};
pub use error::{BlobRole, Error, ErrorKind, Result};
pub use gpu::{
    DRIVER_ENV, DeviceStatus, DeviceType, GpuConfig, GpuDevice, GpuInstance, Vendor, VulkanDriver,
    VulkanFirstUse, vulkan_first_use,
};
pub use image::PlanarImage;
pub use mat::Mat;
pub use native_log::{NativeLogLevel, reset_native_log_handler, set_native_log_handler};
pub use net::{Backend, DeviceSelection, Extractor, Net};
pub use options::{MAX_THREADS, NetOptions, Precision};
pub use spec::{ChannelOrder, DenoiseSpec, ModelFiles, ModelSpec, SpecError, ValueRange, WeakTwin};
pub use tile::{ModelWeights, TileOutput, TileStats, UpscaleModel, run_tile, run_tile_into};

/// The ncnn release this crate is built against.
pub const NCNN_TAG: &str = kinolift_ncnn_sys::NCNN_TAG;

/// The linked ncnn's version string, e.g. `"1.0.20261020"`.
#[allow(unsafe_code, reason = "reads a static C string from ncnn")]
pub fn ncnn_version() -> String {
    // SAFETY: ncnn_version returns a pointer to a static NUL-terminated string.
    unsafe { std::ffi::CStr::from_ptr(kinolift_ncnn_sys::ncnn_version()) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    #[test]
    fn version_is_pinned() {
        assert_eq!(super::ncnn_version(), format!("1.0.{}", super::NCNN_TAG));
    }
}
