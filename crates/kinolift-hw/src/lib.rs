//! Hardware probe and tier recommendation for Kinolift.
//!
//! [`probe()`] finds the CPU, RAM and every GPU through the APIs each OS
//! offers (Metal and `IORegistry` on macOS; DXGI on Windows; sysfs, DRM and
//! KFD on Linux; NVML and `nvidia-smi` for NVIDIA; Vulkan everywhere),
//! merges the records into one [`GpuInfo`] per physical GPU, and returns a
//! [`HardwareReport`]. It never panics and never fails: every problem is a
//! structured [`ProbeWarning`].
//!
//! [`recommend()`] turns a report into a [`Recommendation`]: for each device
//! the fast tier (ncnn on a Vulkan device index, or on the CPU) and the
//! quality tier (torch stack, precision, model size and weights), following
//! the support matrix in `docs/ARCHITECTURE.md` §7.
//!
//! ```no_run
//! let report = kinolift_hw::probe(&kinolift_hw::ProbeOptions::default());
//! let rec = kinolift_hw::recommend(&report);
//! let primary = rec.primary_device();
//! println!("{:?}: fast {:?}, quality {:?}", primary.device, primary.fast, primary.quality);
//! ```
//!
//! For tests and bug reports the two halves of [`probe()`] are public too:
//! [`collect`] gathers raw [`Observations`] and [`assemble`] merges them,
//! so recorded observations from any machine replay on any OS. To share a
//! report, [`HardwareReport::redacted`] removes hardware identifiers and the
//! user's home directory (see [`redact`]).

pub mod driver;
pub mod ids;
pub mod merge;
pub mod observe;
pub mod pci;
pub mod probe;
pub mod recommend;
pub mod redact;
pub mod report;
pub mod sources;

pub use merge::assemble;
pub use observe::{HostInfo, Observations};
pub use pci::{Luid, PciAddress};
pub use probe::{ProbeOptions, collect, probe};
pub use recommend::{
    DeviceRecommendation, DeviceTarget, FastBackend, FastTier, MatrixRow, ModelSize, Note,
    NoteCode, Precision, QualityOffer, QualityTier, Recommendation, Severity, Stack, SupportStatus,
    UnavailableReason, Weights, recommend,
};
pub use redact::Redactor;
pub use report::*;
