//! Errors, with ncnn's return codes mapped to causes the recovery ladder can act on.
//!
//! ncnn reports failure as a bare integer. The conventions in ncnn 20261020 are:
//!
//! | Code | Meaning in ncnn |
//! |---|---|
//! | `0` | success |
//! | `-1` | generic failure: malformed param, missing blob, layer setup failure, Vulkan submit failure |
//! | `-100` | an allocation returned null inside a layer (`if (top_blob.empty()) return -100;`, 150+ sites) |
//!
//! Upstream ncnn drops most Vulkan memory allocation failures: an upload that cannot allocate is
//! skipped and a layer whose output could not be allocated runs against a dummy buffer, so a
//! model loads and a tile "succeeds" with garbage. Kinolift's patch 0002
//! (`tools/ncnn/patches/`) counts those failures and turns them into `-100` from
//! `Net::load_model` and `Extractor::extract`, which this crate reports as
//! [`Error::OutOfMemory`]. A failure while ncnn creates a device crashed the process upstream;
//! with the patch the device is unusable, which [`Error::VulkanFallback`] reports.
//!
//! The Kinolift shim adds its own codes (`KL_ERR_*`, far outside ncnn's range) for C++ exceptions,
//! `std::bad_alloc`, missing devices and an unusable Vulkan driver. A `-1` from extraction on a GPU
//! is ambiguous, so [`crate::Extractor::extract`] probes the device afterwards with
//! `vkDeviceWaitIdle`; `VK_ERROR_DEVICE_LOST` turns the failure into [`Error::DeviceLost`].
//!
//! After any of these errors, ncnn's extractor still holds the blobs of the failed run (GPU work
//! recorded but never submitted, outputs whose memory could not be allocated) and would return
//! them, with success, to a second `extract`. [`crate::Extractor`] discards its native extractor
//! after an error, so a retry runs the network again.

use std::path::PathBuf;

use kinolift_ncnn_sys as sys;
use serde::{Deserialize, Serialize};

use crate::dni::DniError;
use crate::spec::SpecError;

/// Result alias for this crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Which side of a network a blob name refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlobRole {
    /// A blob fed by `Input` layers.
    Input,
    /// A blob nothing in the network consumes.
    Output,
}

impl std::fmt::Display for BlobRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Input => "input",
            Self::Output => "output",
        })
    }
}

/// Everything that can go wrong in this crate.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The Vulkan driver could not be loaded or no `VkInstance` could be created.
    #[error("Vulkan is unavailable{}: ncnn could not load a driver or create an instance", driver_suffix(.driver.as_ref()))]
    VulkanUnavailable {
        /// The explicit driver path that was tried, if any.
        driver: Option<PathBuf>,
    },
    /// An explicitly requested Vulkan driver file does not exist.
    #[error("Vulkan driver {} does not exist or is not a file", .path.display())]
    DriverNotFound {
        /// The requested path.
        path: PathBuf,
    },
    /// [`DRIVER_ENV`](crate::DRIVER_ENV) holds a relative path. The system would look it up in
    /// the current directory, where whoever can put a file next to the videos being processed
    /// could plant a library, so nothing is loaded.
    #[error(
        "{} must be an absolute path, not \"{}\": a relative path would be looked up in the current directory",
        crate::DRIVER_ENV,
        .value.display()
    )]
    RelativeDriverEnv {
        /// The variable's value.
        value: PathBuf,
    },
    /// An explicitly requested Vulkan driver exists but cannot be used: the operating system
    /// refused to load it (wrong architecture, missing dependency, code-signing or quarantine),
    /// or it is not a Vulkan driver. Nothing else is tried in its place.
    #[error("cannot load the Vulkan driver {}: {reason}", .path.display())]
    DriverLoad {
        /// The requested path.
        path: PathBuf,
        /// The loader's explanation (`dlerror()` or the Windows error message).
        reason: String,
    },
    /// A Vulkan instance exists but enumerates no physical device.
    #[error("Vulkan loaded but reports no physical device")]
    NoVulkanDevice,
    /// A device index outside `0..count`.
    #[error("Vulkan device index {index} is out of range (this machine has {count})")]
    InvalidDeviceIndex {
        /// The requested index.
        index: u32,
        /// Devices available.
        count: u32,
    },
    /// The process already holds a Vulkan instance created with a different driver. ncnn keeps a
    /// single process-wide instance, so the existing one must be dropped first.
    #[error(
        "a Vulkan instance created with driver {} is still alive; drop it before requesting {}",
        display_driver(.active.as_ref()),
        display_driver(.requested.as_ref())
    )]
    InstanceConflict {
        /// Driver of the live instance (`None` = ncnn's default search).
        active: Option<PathBuf>,
        /// Driver that was requested.
        requested: Option<PathBuf>,
    },
    /// ncnn kept the network on the CPU although a Vulkan device was requested. ncnn does this
    /// silently when it could not set the device up: its queues, or the small buffers it
    /// allocates first, for instance when GPU memory has run out. ncnn keeps such a device for
    /// as long as the [`crate::GpuInstance`] lives, so it stays unusable until every handle is
    /// dropped. Kinolift never switches devices silently.
    #[error(
        "Vulkan device {device_index} could not be set up (out of GPU memory, or a driver problem), so ncnn would have run on the CPU"
    )]
    VulkanFallback {
        /// The device that was requested.
        device_index: u32,
    },
    /// The model could not be set up on a Vulkan device (pipeline creation or the weight upload
    /// failed), although the same files load on the CPU: a driver problem, not a damaged model.
    #[error(
        "Vulkan device {device_index} could not set up the model (ncnn code {code}), although it loads on the CPU; the GPU driver may not support it"
    )]
    GpuLoad {
        /// The device that was requested.
        device_index: u32,
        /// ncnn's return code from loading on the device.
        code: i32,
    },
    /// A model file could not be read.
    #[error("cannot read {}: {source}", .path.display())]
    Io {
        /// File that failed.
        path: PathBuf,
        /// Underlying error.
        #[source]
        source: std::io::Error,
    },
    /// ncnn rejected the network description (`.param`).
    #[error("ncnn rejected the network description: {detail} (code {code})")]
    ParamLoad {
        /// ncnn or shim return code.
        code: i32,
        /// What was being loaded.
        detail: String,
    },
    /// ncnn rejected the weights (`.bin`).
    #[error("ncnn rejected the weights: read {consumed} of {len} bytes (code {code})")]
    ModelLoad {
        /// ncnn or shim return code.
        code: i32,
        /// Bytes ncnn read before failing.
        consumed: usize,
        /// Bytes available.
        len: usize,
    },
    /// The weights loaded but bytes were left over, so they belong to a different network.
    #[error("weights do not match the network: it used {consumed} of {len} bytes")]
    ModelTrailingData {
        /// Bytes the network consumed.
        consumed: usize,
        /// Bytes in the weight blob.
        len: usize,
    },
    /// A blob name the model spec relies on is not in the network.
    #[error("the network has no {role} blob named {name:?} (it has {available:?})")]
    BlobNotFound {
        /// Name that was looked up.
        name: String,
        /// Input or output.
        role: BlobRole,
        /// Names the network does have.
        available: Vec<String>,
    },
    /// Inference failed inside ncnn.
    #[error("ncnn extraction failed with code {code}")]
    Extraction {
        /// ncnn return code.
        code: i32,
    },
    /// An allocation failed (host or device memory).
    #[error("out of memory while {context}")]
    OutOfMemory {
        /// What was being done.
        context: &'static str,
    },
    /// The GPU reported `VK_ERROR_DEVICE_LOST` (driver reset, TDR, watchdog). The whole Vulkan
    /// instance must be dropped and recreated before the device is usable again.
    #[error(
        "Vulkan device {device_index} was lost (driver reset or watchdog); recreate the GPU instance"
    )]
    DeviceLost {
        /// The device that was lost.
        device_index: u32,
    },
    /// A tensor or image has the wrong shape for the operation.
    #[error("invalid shape: {0}")]
    InvalidShape(String),
    /// The model produced NaN or infinite values.
    #[error("the model produced {count} non-finite values (NaN or infinity)")]
    NonFiniteOutput {
        /// Number of offending values.
        count: usize,
    },
    /// The model sidecar is invalid or does not match its files.
    #[error(transparent)]
    Spec(#[from] SpecError),
    /// Two weight files cannot be blended into one (Real-ESRGAN's denoise strength).
    #[error("cannot blend the denoise weights: {0}")]
    Dni(#[from] DniError),
    /// A C++ exception escaped ncnn and was caught by the shim.
    #[error("ncnn raised a C++ exception while {context}")]
    NativeException {
        /// What was being done.
        context: &'static str,
    },
    /// A shim call failed with an unexpected code.
    #[error("unexpected native error {code} while {context}")]
    Native {
        /// Return code.
        code: i32,
        /// What was being done.
        context: &'static str,
    },
}

/// Coarse, stable classification of an [`Error`], for logs, metrics and the worker protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ErrorKind {
    /// No usable Vulkan driver, instance or device: fall back to the CPU tier.
    VulkanUnavailable,
    /// Caller error: bad index, bad shape, conflicting instance.
    InvalidRequest,
    /// The model files or sidecar are broken or mismatched.
    BadModel,
    /// Memory ran out: shrink the tile and retry.
    OutOfMemory,
    /// The device was lost: recreate the instance; counts double in the recovery ladder.
    DeviceLost,
    /// Inference failed or produced garbage.
    Inference,
    /// File system error.
    Io,
}

impl Error {
    /// The stable classification of this error.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::VulkanUnavailable { .. }
            | Self::DriverNotFound { .. }
            | Self::RelativeDriverEnv { .. }
            | Self::DriverLoad { .. }
            | Self::NoVulkanDevice
            | Self::VulkanFallback { .. }
            | Self::GpuLoad { .. } => ErrorKind::VulkanUnavailable,
            Self::InvalidDeviceIndex { .. }
            | Self::InstanceConflict { .. }
            | Self::InvalidShape(_) => ErrorKind::InvalidRequest,
            Self::ParamLoad { .. }
            | Self::ModelLoad { .. }
            | Self::ModelTrailingData { .. }
            | Self::BlobNotFound { .. }
            | Self::Spec(_) => ErrorKind::BadModel,
            Self::Dni(e) => e.kind(),
            Self::OutOfMemory { .. } => ErrorKind::OutOfMemory,
            Self::DeviceLost { .. } => ErrorKind::DeviceLost,
            Self::Extraction { .. }
            | Self::NonFiniteOutput { .. }
            | Self::NativeException { .. }
            | Self::Native { .. } => ErrorKind::Inference,
            Self::Io { .. } => ErrorKind::Io,
        }
    }

    /// True when retrying with a smaller tile may succeed.
    pub fn is_out_of_memory(&self) -> bool {
        self.kind() == ErrorKind::OutOfMemory
    }

    /// True when the device was lost and the GPU instance must be recreated.
    pub fn is_device_lost(&self) -> bool {
        self.kind() == ErrorKind::DeviceLost
    }
}

fn driver_suffix(driver: Option<&PathBuf>) -> String {
    driver.map_or_else(String::new, |p| format!(" (driver {})", p.display()))
}

fn display_driver(driver: Option<&PathBuf>) -> String {
    driver.map_or_else(
        || "<default search>".to_string(),
        |p| p.display().to_string(),
    )
}

/// ncnn's "allocation failed" return code.
pub(crate) const NCNN_ALLOC_FAILED: i32 = -100;

/// Map a failed shim/ncnn code from extraction or input to an error. Device-lost detection is
/// done by the caller, which knows the device.
pub(crate) fn map_inference_code(code: i32, context: &'static str) -> Error {
    match code {
        NCNN_ALLOC_FAILED | sys::KL_ERR_OUT_OF_MEMORY => Error::OutOfMemory { context },
        sys::KL_ERR_EXCEPTION => Error::NativeException { context },
        _ => Error::Extraction { code },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inference_codes_map_to_causes() {
        assert!(map_inference_code(-100, "x").is_out_of_memory());
        assert!(map_inference_code(sys::KL_ERR_OUT_OF_MEMORY, "x").is_out_of_memory());
        assert!(matches!(
            map_inference_code(sys::KL_ERR_EXCEPTION, "x"),
            Error::NativeException { .. }
        ));
        assert!(matches!(
            map_inference_code(-1, "x"),
            Error::Extraction { code: -1 }
        ));
    }

    #[test]
    fn kinds_are_stable_snake_case() {
        let json = serde_json::to_string(&Error::DeviceLost { device_index: 0 }.kind()).unwrap();
        assert_eq!(json, "\"device_lost\"");
        assert!(Error::DeviceLost { device_index: 1 }.is_device_lost());
        assert_eq!(Error::NoVulkanDevice.kind(), ErrorKind::VulkanUnavailable);
        assert_eq!(
            Error::ModelTrailingData {
                consumed: 1,
                len: 2
            }
            .kind(),
            ErrorKind::BadModel
        );
    }

    #[test]
    fn gpu_side_failures_send_auto_to_the_cpu() {
        // A model that loads on the CPU but not on the device is a driver problem: the kind
        // that makes Auto fall back, not "reinstall the model".
        assert_eq!(
            Error::GpuLoad {
                device_index: 0,
                code: -1
            }
            .kind(),
            ErrorKind::VulkanUnavailable
        );
        let e = Error::DriverLoad {
            path: PathBuf::from("/x/libMoltenVK.dylib"),
            reason: "mach-o file, but is an incompatible architecture".into(),
        };
        assert_eq!(e.kind(), ErrorKind::VulkanUnavailable);
        assert!(e.to_string().contains("incompatible architecture"), "{e}");
        // A relative driver variable leaves Auto on the CPU too, and says what to change.
        let e = Error::RelativeDriverEnv {
            value: PathBuf::from("vulkan-1.dll"),
        };
        assert_eq!(e.kind(), ErrorKind::VulkanUnavailable);
        assert_eq!(
            e.to_string(),
            "KINOLIFT_VULKAN_DRIVER must be an absolute path, not \"vulkan-1.dll\": a relative \
             path would be looked up in the current directory"
        );
    }

    #[test]
    fn messages_name_the_driver() {
        let e = Error::InstanceConflict {
            active: None,
            requested: Some(PathBuf::from("/x/libMoltenVK.dylib")),
        };
        let s = e.to_string();
        assert!(
            s.contains("<default search>") && s.contains("libMoltenVK"),
            "{s}"
        );
    }
}
