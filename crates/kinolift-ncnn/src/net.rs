//! Networks and extractors.

#![allow(unsafe_code, reason = "FFI to ncnn_net_t and ncnn_extractor_t")]

use std::ffi::{CStr, CString};
use std::path::Path;

use kinolift_ncnn_sys as sys;
use serde::{Deserialize, Serialize};

use crate::error::{BlobRole, Error, NCNN_ALLOC_FAILED, Result, map_inference_code};
use crate::gpu::{DeviceStatus, GpuInstance};
use crate::mat::Mat;
use crate::native_log::DeferLogs;
use crate::options::{NetOptions, Precision, RawOption};

/// Where a network runs, as plain data (for job plans and the worker protocol).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum DeviceSelection {
    /// ncnn's CPU path (NEON/AVX, multi-threaded).
    Cpu,
    /// A Vulkan device by ncnn index (see [`GpuInstance::devices`]).
    Vulkan {
        /// Device index.
        index: u32,
    },
}

impl std::fmt::Display for DeviceSelection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Vulkan { index } => write!(f, "vulkan:{index}"),
        }
    }
}

/// Where a network runs, with the GPU guard a Vulkan network needs.
#[derive(Debug, Clone, Copy)]
pub enum Backend<'a> {
    /// The CPU.
    Cpu,
    /// A Vulkan device of a live instance.
    Vulkan {
        /// The instance guard (the network keeps its own clone).
        gpu: &'a GpuInstance,
        /// Device index.
        device: u32,
    },
}

impl<'a> Backend<'a> {
    /// Combine a serialised selection with an optional instance.
    ///
    /// # Errors
    ///
    /// [`Error::VulkanUnavailable`] if Vulkan is selected but no instance is given.
    pub fn from_selection(
        selection: DeviceSelection,
        gpu: Option<&'a GpuInstance>,
    ) -> Result<Self> {
        match (selection, gpu) {
            (DeviceSelection::Cpu, _) => Ok(Self::Cpu),
            (DeviceSelection::Vulkan { index }, Some(gpu)) => {
                Ok(Self::Vulkan { gpu, device: index })
            }
            (DeviceSelection::Vulkan { .. }, None) => {
                Err(Error::VulkanUnavailable { driver: None })
            }
        }
    }

    /// The plain-data selection.
    pub fn selection(&self) -> DeviceSelection {
        match self {
            Self::Cpu => DeviceSelection::Cpu,
            Self::Vulkan { device, .. } => DeviceSelection::Vulkan { index: *device },
        }
    }
}

/// A named blob and its ncnn index.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Blob {
    name: String,
    index: i32,
}

/// A loaded, ready-to-run ncnn network.
///
/// Built in one step from a description (`.param`) and weights (`.bin`); there is no
/// half-loaded state.
///
/// # Thread safety
///
/// `Net` is `Send + Sync`. After loading, the safe API never mutates it, and ncnn supports
/// concurrent inference on one network through separate extractors: `Net::create_extractor` is
/// `const`, layer `forward` methods are `const` and no ncnn layer has `mutable` members (checked in
/// ncnn 20261020 `src/layer/**`); the default per-network blob and workspace allocators are
/// `PoolAllocator`, the locked variant (`net.cpp`, `use_local_pool_allocator`), and ncnn's
/// allocator guide lists "one network, concurrent inference" as a supported pattern
/// (`docs/developer-guide/custom-allocator.md`). On Vulkan, each extractor acquires its own
/// allocators and queue from the device under ncnn's locks; `simpleomp`'s shared CPU task queue is
/// mutex-protected.
#[derive(Debug)]
pub struct Net {
    raw: sys::ncnn_net_t,
    selection: DeviceSelection,
    precision: Precision,
    element_bytes: u32,
    inputs: Vec<Blob>,
    outputs: Vec<Blob>,
    // Dropped after `raw` is destroyed in Drop::drop (fields drop after the destructor body), so
    // the Vulkan instance outlives every VulkanDevice reference held by the network.
    gpu: Option<GpuInstance>,
}

// SAFETY: see the type-level documentation.
unsafe impl Send for Net {}
// SAFETY: see the type-level documentation.
unsafe impl Sync for Net {}

/// Owns a native net until it is handed to a `Net`, so every early return frees it.
struct RawNet(sys::ncnn_net_t);

impl Drop for RawNet {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: created by ncnn_net_create, destroyed exactly once.
            unsafe { sys::ncnn_net_destroy(self.0) };
        }
    }
}

impl Net {
    /// Load from files. The files are read by Rust (any path encoding works and I/O errors keep
    /// their cause) and handed to ncnn from memory.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] for unreadable files, otherwise as [`Net::from_memory`].
    pub fn from_files(
        backend: Backend<'_>,
        options: &NetOptions,
        param: &Path,
        bin: &Path,
    ) -> Result<Self> {
        let text = param_text(param, read_file(param)?)?;
        let weights = read_file(bin)?;
        Self::from_memory(backend, options, &text, &weights)
    }

    /// Load from a text description and a weight blob.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidDeviceIndex`] for a device the instance does not have;
    /// - [`Error::ParamLoad`] when ncnn rejects the description (corrupt, truncated, unknown
    ///   layer, contains NUL);
    /// - [`Error::ModelLoad`] / [`Error::ModelTrailingData`] when the weights are short or long;
    /// - on Vulkan, when loading fails for another reason (pipeline creation, weight upload): a
    ///   device probe first, so a device lost meanwhile is [`Error::DeviceLost`]; then the same
    ///   description and weights are loaded on the CPU, and if that works the failure was the
    ///   device's, [`Error::GpuLoad`]; otherwise the CPU's error describes the model's problem;
    /// - [`Error::VulkanFallback`] when ncnn would have run on the CPU instead of the requested
    ///   device;
    /// - [`Error::OutOfMemory`] when host or device memory runs out (including a weight upload
    ///   that cannot allocate GPU memory), [`Error::NativeException`] for other native failures.
    pub fn from_memory(
        backend: Backend<'_>,
        options: &NetOptions,
        param: &str,
        weights: &[u8],
    ) -> Result<Self> {
        let _logs = DeferLogs::new();
        let (gpu, device) = match backend {
            Backend::Cpu => (None, None),
            Backend::Vulkan { gpu, device } => {
                gpu.device(device)?;
                (Some(gpu.clone()), Some(device))
            }
        };

        // SAFETY: no preconditions; returns a fresh net (malloc'd wrapper + new Net).
        let net = RawNet(unsafe { sys::ncnn_net_create() });
        if net.0.is_null() {
            return Err(Error::OutOfMemory {
                context: "creating a network",
            });
        }
        let opt = RawOption::new(options, device.is_some()).ok_or(Error::OutOfMemory {
            context: "creating network options",
        })?;
        // SAFETY: both handles are live; ncnn copies the option into the net.
        unsafe { sys::ncnn_net_set_option(net.0, opt.as_ptr()) };
        drop(opt);
        if let Some(index) = device {
            // SAFETY: the net is live, the instance is alive (gpu guard held) and the index was
            // validated against it above, so get_gpu_device returns a real device.
            unsafe { sys::ncnn_net_set_vulkan_device(net.0, i32::try_from(index).unwrap_or(0)) };
        }

        load_param(&net, param)?;

        let mut consumed = 0usize;
        // SAFETY: net is live; weights is a live buffer of weights.len() bytes; the shim never
        // reads past it and copies what it needs (no reference to the buffer is retained).
        let ret = unsafe {
            sys::kl_net_load_model_memory(net.0, weights.as_ptr(), weights.len(), &raw mut consumed)
        };
        match ret {
            0 if consumed == weights.len() => {}
            0 => {
                return Err(Error::ModelTrailingData {
                    consumed,
                    len: weights.len(),
                });
            }
            // -100: ncnn (with Kinolift's patch 0002) reports device memory that could not be
            // allocated for the weights or the pipelines this way, as well as host allocations.
            sys::KL_ERR_OUT_OF_MEMORY | NCNN_ALLOC_FAILED => {
                return Err(Error::OutOfMemory {
                    context: if device.is_some() {
                        "loading the weights onto the GPU"
                    } else {
                        "loading the weights"
                    },
                });
            }
            code => {
                let model_error = Error::ModelLoad {
                    code,
                    consumed,
                    len: weights.len(),
                };
                let Some(index) = device else {
                    return Err(model_error);
                };
                // On Vulkan, load_model also builds pipelines and uploads the weights; ncnn
                // reports every failure there as -1, the same code as a short weight file. A
                // device lost meanwhile is a GPU event for the recovery ladder; otherwise the
                // CPU decides whether the model or the device is at fault.
                drop(net);
                let lost = probe_device_lost(gpu.as_ref(), device, model_error);
                if lost.is_device_lost() {
                    return Err(lost);
                }
                let cpu = Self::from_memory(Backend::Cpu, options, param, weights);
                return Err(gpu_load_failure(index, code, cpu.err()));
            }
        }

        if let Some(index) = device {
            // SAFETY: net is live.
            let uses = unsafe { sys::kl_net_uses_vulkan(net.0) };
            if uses != 1 {
                return Err(Error::VulkanFallback {
                    device_index: index,
                });
            }
        }

        let inputs = blobs(net.0, BlobRole::Input);
        let outputs = blobs(net.0, BlobRole::Output);
        let fp16_storage = device.map(|index| {
            gpu.as_ref()
                .and_then(|gpu| gpu.device(index).ok())
                .is_some_and(|info| info.fp16_storage)
        });
        let raw = net.0;
        std::mem::forget(net);
        Ok(Self {
            raw,
            selection: device.map_or(DeviceSelection::Cpu, |index| DeviceSelection::Vulkan {
                index,
            }),
            precision: options.precision.resolve(device.is_some()),
            element_bytes: element_bytes(options.precision, fp16_storage),
            inputs,
            outputs,
            gpu,
        })
    }

    /// Where this network runs.
    pub fn device(&self) -> DeviceSelection {
        self.selection
    }

    /// The precision the network was built with ([`Precision::Auto`] resolved for its backend).
    /// On Vulkan, ncnn may still drop fp16 features the device lacks.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Bytes one element of an intermediate blob takes in this network's memory, for sizing
    /// tiles against [`GpuInstance::heap_budget_mb`]: 2 where ncnn stores blobs as fp16 (fp16
    /// storage, or fp16, on a Vulkan device that supports fp16 storage), 4 otherwise. On the CPU
    /// this is an upper bound: there ncnn stores fp16 only when asked to, on CPUs with native
    /// fp16, in the layers that support it.
    pub fn element_bytes(&self) -> u32 {
        self.element_bytes
    }

    /// The GPU guard, for Vulkan networks.
    pub fn gpu(&self) -> Option<&GpuInstance> {
        self.gpu.as_ref()
    }

    /// Names of the network's input blobs.
    pub fn input_names(&self) -> Vec<&str> {
        self.inputs.iter().map(|b| b.name.as_str()).collect()
    }

    /// Names of the network's output blobs (blobs nothing consumes).
    pub fn output_names(&self) -> Vec<&str> {
        self.outputs.iter().map(|b| b.name.as_str()).collect()
    }

    /// Fail unless `name` is an input (or output) blob.
    ///
    /// # Errors
    ///
    /// [`Error::BlobNotFound`] listing the names that do exist.
    pub fn require_blob(&self, name: &str, role: BlobRole) -> Result<()> {
        self.blob_index(name, role).map(|_| ())
    }

    fn blob_index(&self, name: &str, role: BlobRole) -> Result<i32> {
        let list = match role {
            BlobRole::Input => &self.inputs,
            BlobRole::Output => &self.outputs,
        };
        list.iter()
            .find(|b| b.name == name)
            .map(|b| b.index)
            .ok_or_else(|| Error::BlobNotFound {
                name: name.to_string(),
                role,
                available: list.iter().map(|b| b.name.clone()).collect(),
            })
    }

    /// A fresh extractor (one inference).
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if ncnn cannot allocate it.
    pub fn extractor(&self) -> Result<Extractor<'_>> {
        Ok(Extractor {
            raw: self.native_extractor()?,
            net: self,
            inputs: Vec::new(),
            ran: false,
        })
    }

    /// A new native extractor, owned by the caller.
    fn native_extractor(&self) -> Result<sys::ncnn_extractor_t> {
        let _logs = DeferLogs::new();
        // SAFETY: self.raw is a fully loaded net; the caller destroys the extractor before the
        // net (Extractor borrows the net for its whole life).
        let raw = unsafe { sys::kl_extractor_create(self.raw) };
        if raw.is_null() {
            return Err(Error::OutOfMemory {
                context: "creating an extractor",
            });
        }
        Ok(raw)
    }

    fn probe_device_lost(&self, err: Error) -> Error {
        let device = match self.selection {
            DeviceSelection::Vulkan { index } => Some(index),
            DeviceSelection::Cpu => None,
        };
        probe_device_lost(self.gpu.as_ref(), device, err)
    }
}

/// Parse a network description into a new net.
fn load_param(net: &RawNet, param: &str) -> Result<()> {
    let text = CString::new(param).map_err(|_| Error::ParamLoad {
        code: sys::KL_ERR_INVALID_ARGUMENT,
        detail: "network description contains a NUL byte".to_string(),
    })?;
    // SAFETY: net is live; text is NUL-terminated and outlives the call.
    let ret = unsafe { sys::kl_net_load_param_memory(net.0, text.as_ptr()) };
    match ret {
        0 => Ok(()),
        sys::KL_ERR_OUT_OF_MEMORY => Err(Error::OutOfMemory {
            context: "parsing the network description",
        }),
        code => Err(Error::ParamLoad {
            code,
            detail: "parsing or layer setup failed; ncnn's log names the failing line or layer"
                .to_string(),
        }),
    }
}

/// The error for a Vulkan load that failed with `code` (device not lost), given how loading the
/// same files on the CPU went: if the CPU managed, the device is at fault ([`Error::GpuLoad`]);
/// otherwise the CPU's error describes what is wrong with the model.
fn gpu_load_failure(device_index: u32, code: i32, cpu_error: Option<Error>) -> Error {
    match cpu_error {
        None => Error::GpuLoad { device_index, code },
        Some(err) => err,
    }
}

/// [`Net::element_bytes`] for a network at `precision`, on a Vulkan device whose fp16 storage
/// support is `fp16_storage` (`None` on the CPU). ncnn turns fp16 storage off on a device that
/// lacks it (`Net::load_param`).
fn element_bytes(precision: Precision, fp16_storage: Option<bool>) -> u32 {
    let (_, storage, _) = precision.fp16_flags(fp16_storage.is_some());
    if storage && fp16_storage == Some(true) {
        2
    } else {
        4
    }
}

/// Read a model file, keeping the path in the error.
pub(crate) fn read_file(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// A `.param` file's bytes as text (ncnn's binary `.param.bin` format is not supported).
pub(crate) fn param_text(path: &Path, bytes: Vec<u8>) -> Result<String> {
    String::from_utf8(bytes).map_err(|_| Error::ParamLoad {
        code: sys::KL_ERR_INVALID_ARGUMENT,
        detail: format!(
            "{} is not UTF-8 text (binary .param.bin files are not supported)",
            path.display()
        ),
    })
}

/// Replace `err` by [`Error::DeviceLost`] when the Vulkan device it happened on reports
/// `VK_ERROR_DEVICE_LOST`; CPU failures (no device) pass through unchanged.
fn probe_device_lost(gpu: Option<&GpuInstance>, device: Option<u32>, err: Error) -> Error {
    if let (Some(gpu), Some(index)) = (gpu, device)
        && let Ok(DeviceStatus::Lost) = gpu.device_status(index)
    {
        return Error::DeviceLost {
            device_index: index,
        };
    }
    err
}

impl Drop for Net {
    fn drop(&mut self) {
        let _logs = DeferLogs::new();
        // SAFETY: self.raw is owned and destroyed exactly once; no extractor is alive (they
        // borrow self). The GPU guard field is dropped afterwards.
        unsafe { sys::ncnn_net_destroy(self.raw) };
    }
}

fn blobs(net: sys::ncnn_net_t, role: BlobRole) -> Vec<Blob> {
    // SAFETY: net is a loaded net; counts, names and indices are read-only queries, and each name
    // is a NUL-terminated string owned by the net, copied before returning.
    unsafe {
        let count = match role {
            BlobRole::Input => sys::ncnn_net_get_input_count(net),
            BlobRole::Output => sys::ncnn_net_get_output_count(net),
        };
        (0..count.max(0))
            .filter_map(|i| {
                let (name, index) = match role {
                    BlobRole::Input => (
                        sys::ncnn_net_get_input_name(net, i),
                        sys::ncnn_net_get_input_index(net, i),
                    ),
                    BlobRole::Output => (
                        sys::ncnn_net_get_output_name(net, i),
                        sys::ncnn_net_get_output_index(net, i),
                    ),
                };
                (!name.is_null()).then(|| Blob {
                    name: CStr::from_ptr(name).to_string_lossy().into_owned(),
                    index,
                })
            })
            .collect()
    }
}

/// One inference on a [`Net`]: feed inputs, pull outputs.
///
/// An extractor runs each layer at most once for its inputs: extracting several outputs, or the
/// same output again, reuses what earlier extractions computed. What it returns always reflects
/// the inputs fed so far:
///
/// - feeding an input after an extraction starts over: the next extraction runs the network again
///   on the inputs as they are then (an input fed twice to the same blob keeps the second);
/// - a failed extraction leaves nothing behind: the next extraction runs the network again from
///   the inputs. A retry after a GPU failure is exact or fails in turn; it never returns blobs of
///   the failed run (ncnn keeps those, including GPU work that was recorded but never ran, and
///   would hand them out as the result).
///
/// `Extractor` is `Send` (it can finish on another thread) but not `Sync`; all its methods take
/// `&mut self` anyway.
#[derive(Debug)]
pub struct Extractor<'n> {
    // The native extractor, or null once it has been discarded (after a failed extraction, or an
    // input fed after an extraction): the next extraction creates a new one and feeds it
    // `inputs`.
    raw: sys::ncnn_extractor_t,
    net: &'n Net,
    // The inputs by blob index, moved in and kept until the extractor is dropped: a new native
    // extractor is fed them again, and holding them keeps the refcount of ncnn's copy above 1,
    // so in-place layers clone instead of writing into them.
    inputs: Vec<(i32, Mat)>,
    // Whether `raw` has run (and so caches blobs computed from `inputs`).
    ran: bool,
}

// SAFETY: the extractor's native state (blob mats, allocators taken from the device) has no
// thread affinity; &'n Net is Send because Net is Sync.
unsafe impl Send for Extractor<'_> {}

impl Extractor<'_> {
    /// Feed `mat` to the input blob `name`, replacing what was fed to it before.
    ///
    /// # Errors
    ///
    /// [`Error::BlobNotFound`] if `name` is not an input; native errors otherwise.
    pub fn input(&mut self, name: &str, mat: Mat) -> Result<()> {
        let index = self.net.blob_index(name, BlobRole::Input)?;
        let _logs = DeferLogs::new();
        if self.ran {
            // Its blobs were computed from the earlier inputs.
            self.discard();
        }
        if !self.raw.is_null() {
            // SAFETY: extractor and mat are live; the index comes from the net's own input table.
            let ret = unsafe { sys::kl_extractor_input(self.raw, index, mat.as_raw()) };
            if ret != 0 {
                self.discard();
                return Err(map_inference_code(ret, "setting an input"));
            }
        }
        match self.inputs.iter_mut().find(|(i, _)| *i == index) {
            Some(slot) => slot.1 = mat,
            None => self.inputs.push((index, mat)),
        }
        Ok(())
    }

    /// Run the network as far as needed and return the output blob `name` as an fp32 CPU mat.
    ///
    /// # Errors
    ///
    /// [`Error::BlobNotFound`] if `name` is not an output; [`Error::OutOfMemory`] for allocation
    /// failures (ncnn code -100); [`Error::DeviceLost`] when the Vulkan device is gone;
    /// [`Error::Extraction`] otherwise. After an error the extractor can be used again: the next
    /// extraction runs the network again from the inputs.
    pub fn extract(&mut self, name: &str) -> Result<Mat> {
        let index = self.net.blob_index(name, BlobRole::Output)?;
        let _logs = DeferLogs::new();
        let raw = self.native()?;
        self.ran = true;
        let mut out: sys::ncnn_mat_t = std::ptr::null_mut();
        // SAFETY: extractor is live; out is a valid out-pointer the shim sets to null or a new mat.
        let ret = unsafe { sys::kl_extractor_extract(raw, index, &raw mut out) };
        if ret != 0 || out.is_null() {
            let code = if ret == 0 {
                sys::KL_ERR_OUT_OF_MEMORY
            } else {
                ret
            };
            // The probe waits until the device is idle (or lost), so no GPU work of this
            // extractor is in flight when it is destroyed.
            let err = self
                .net
                .probe_device_lost(map_inference_code(code, "running the network"));
            self.discard();
            return Err(err);
        }
        // SAFETY: out is a fresh mat from the shim that only this Mat will destroy.
        unsafe { Mat::from_raw(out) }
    }

    /// The native extractor, after creating it and feeding it the inputs if it was discarded.
    fn native(&mut self) -> Result<sys::ncnn_extractor_t> {
        if !self.raw.is_null() {
            return Ok(self.raw);
        }
        let _logs = DeferLogs::new();
        let raw = self.net.native_extractor()?;
        for (index, mat) in &self.inputs {
            // SAFETY: raw is the live extractor created above, mat is live, and the index came
            // from the net's own input table when the mat was fed.
            let ret = unsafe { sys::kl_extractor_input(raw, *index, mat.as_raw()) };
            if ret != 0 {
                // SAFETY: created above, not stored anywhere, destroyed exactly once.
                unsafe { sys::ncnn_extractor_destroy(raw) };
                return Err(map_inference_code(ret, "setting an input"));
            }
        }
        self.raw = raw;
        Ok(raw)
    }

    /// Destroy the native extractor and every blob it holds; the next extraction starts afresh.
    fn discard(&mut self) {
        let _logs = DeferLogs::new();
        let raw = std::mem::replace(&mut self.raw, std::ptr::null_mut());
        self.ran = false;
        if !raw.is_null() {
            // SAFETY: raw came from kl_extractor_create and is destroyed exactly once (self.raw
            // no longer holds it), while the net it borrows is still alive.
            unsafe { sys::ncnn_extractor_destroy(raw) };
        }
    }
}

impl Drop for Extractor<'_> {
    fn drop(&mut self) {
        // The input mats are dropped afterwards, once the native extractor no longer refers to
        // them.
        self.discard();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::PlanarImage;

    /// A tiny network that needs no files: y = 2x + 1 per channel via a 1x1 convolution.
    /// Weights: 9 fp32 (3x3x1x1, flag-prefixed) + 3 bias.
    fn affine_net() -> (String, Vec<u8>) {
        let param = "7767517\n2 2\nInput data 0 1 data 0=0 1=0 2=3\nConvolution conv 1 1 data output 0=3 1=1 5=1 6=9\n".to_string();
        let mut weights = Vec::new();
        // ncnn weight blobs for Convolution start with a 4-byte storage flag; 0 means raw fp32.
        weights.extend_from_slice(&0u32.to_le_bytes());
        for o in 0..3 {
            for i in 0..3 {
                let w: f32 = if o == i { 2.0 } else { 0.0 };
                weights.extend_from_slice(&w.to_le_bytes());
            }
        }
        for _ in 0..3 {
            weights.extend_from_slice(&1.0f32.to_le_bytes());
        }
        (param, weights)
    }

    #[test]
    fn cpu_affine_network_runs() {
        let (param, weights) = affine_net();
        let net =
            Net::from_memory(Backend::Cpu, &NetOptions::reference(), &param, &weights).unwrap();
        assert_eq!(net.input_names(), vec!["data"]);
        assert_eq!(net.output_names(), vec!["output"]);
        assert_eq!(net.device(), DeviceSelection::Cpu);

        #[allow(clippy::cast_precision_loss, reason = "small test values")]
        let img = PlanarImage::new(7, 5, 3, (0..105).map(|i| i as f32 / 105.0).collect()).unwrap();
        let mut ex = net.extractor().unwrap();
        ex.input("data", Mat::from_image(&img).unwrap()).unwrap();
        let out = ex.extract("output").unwrap().to_image().unwrap();
        assert_eq!((out.width(), out.height(), out.channels()), (7, 5, 3));
        for (o, i) in out.data().iter().zip(img.data()) {
            assert!((o - (2.0 * i + 1.0)).abs() < 1e-6, "{o} vs {i}");
        }
    }

    /// ncnn's extractor keeps every blob it computed and returns the cached output even after
    /// its input is replaced; an extraction must reflect the inputs fed so far.
    #[test]
    fn an_input_fed_after_an_extraction_is_the_one_used() {
        let (param, weights) = affine_net();
        let net =
            Net::from_memory(Backend::Cpu, &NetOptions::reference(), &param, &weights).unwrap();
        let flat = |v: f32| Mat::from_image(&PlanarImage::new(5, 4, 3, vec![v; 60]).unwrap());
        let output = |ex: &mut Extractor<'_>| {
            let out = ex.extract("output").unwrap().to_image().unwrap();
            let first = out.data()[0];
            assert!(out.data().iter().all(|&v| (v - first).abs() < 1e-6));
            first
        };

        let mut ex = net.extractor().unwrap();
        ex.input("data", flat(0.25).unwrap()).unwrap();
        ex.input("data", flat(0.5).unwrap()).unwrap();
        assert!(
            (output(&mut ex) - 2.0).abs() < 1e-6,
            "the second input counts"
        );
        assert!((output(&mut ex) - 2.0).abs() < 1e-6, "extracting again");
        ex.input("data", flat(0.125).unwrap()).unwrap();
        assert!(
            (output(&mut ex) - 1.25).abs() < 1e-6,
            "an input after an extraction"
        );
        ex.input("data", flat(1.0).unwrap()).unwrap();
        ex.input("data", flat(0.0).unwrap()).unwrap();
        assert!((output(&mut ex) - 1.0).abs() < 1e-6, "two inputs after it");
    }

    #[test]
    fn unknown_blobs_are_reported_before_running() {
        let (param, weights) = affine_net();
        let net = Net::from_memory(Backend::Cpu, &NetOptions::default(), &param, &weights).unwrap();
        let mut ex = net.extractor().unwrap();
        let err = ex.input("in0", Mat::new(4, 4, 3).unwrap()).unwrap_err();
        match err {
            Error::BlobNotFound {
                name,
                role,
                available,
            } => {
                assert_eq!((name.as_str(), role), ("in0", BlobRole::Input));
                assert_eq!(available, vec!["data".to_string()]);
            }
            other => panic!("unexpected {other:?}"),
        }
        assert!(matches!(
            ex.extract("out0"),
            Err(Error::BlobNotFound {
                role: BlobRole::Output,
                ..
            })
        ));
    }

    #[test]
    fn corrupt_descriptions_fail_cleanly() {
        let (good, weights) = affine_net();
        let cases: Vec<(&str, String)> = vec![
            ("empty", String::new()),
            ("bad magic", good.replacen("7767517", "7767518", 1)),
            (
                "absurd counts",
                "7767517\n2147483647 2147483647\n".to_string(),
            ),
            ("negative counts", "7767517\n-5 3\n".to_string()),
            ("unknown layer", good.replace("Convolution", "NoSuchLayer")),
            ("truncated", good[..good.len() / 2].to_string()),
            (
                "garbage",
                "\u{1}\u{2}\u{3} not a network at all".to_string(),
            ),
            (
                "blob out of range",
                "7767517\n1 1\nInput data 0 3 a b c\n".to_string(),
            ),
            ("NUL byte", format!("{good}\0")),
        ];
        for (what, param) in cases {
            let res = Net::from_memory(Backend::Cpu, &NetOptions::default(), &param, &weights);
            assert!(
                matches!(
                    res,
                    Err(Error::ParamLoad { .. }
                        | Error::ModelLoad { .. }
                        | Error::ModelTrailingData { .. })
                ),
                "{what}: {res:?}"
            );
        }
    }

    #[test]
    fn mismatched_weights_fail_cleanly() {
        let (param, weights) = affine_net();
        let short = Net::from_memory(
            Backend::Cpu,
            &NetOptions::default(),
            &param,
            &weights[..weights.len() - 5],
        );
        assert!(matches!(short, Err(Error::ModelLoad { .. })), "{short:?}");
        let mut long = weights.clone();
        long.extend_from_slice(&[0; 8]);
        let long = Net::from_memory(Backend::Cpu, &NetOptions::default(), &param, &long);
        assert!(
            matches!(long, Err(Error::ModelTrailingData { consumed, len }) if len == consumed + 8),
            "{long:?}"
        );
        let empty = Net::from_memory(Backend::Cpu, &NetOptions::default(), &param, &[]);
        assert!(matches!(empty, Err(Error::ModelLoad { .. })), "{empty:?}");
    }

    #[test]
    fn vulkan_selection_needs_an_instance() {
        assert!(matches!(
            Backend::from_selection(DeviceSelection::Vulkan { index: 0 }, None),
            Err(Error::VulkanUnavailable { .. })
        ));
        assert_eq!(
            Backend::from_selection(DeviceSelection::Cpu, None)
                .unwrap()
                .selection(),
            DeviceSelection::Cpu
        );
        assert_eq!(
            serde_json::to_string(&DeviceSelection::Vulkan { index: 1 }).unwrap(),
            r#"{"kind":"vulkan","index":1}"#
        );
    }

    /// ncnn returns pass-through blobs (here both outputs of a Split, which are the input blob
    /// itself) by reference. Every Mat handed to safe code must own its storage alone, or a
    /// write through `plane_mut` would show up in another Mat that safe code reads.
    #[test]
    #[allow(clippy::float_cmp, reason = "the samples are copied, never computed")]
    fn extracted_mats_never_share_storage() {
        let param =
            "7767517\n2 3\nInput data 0 1 data 0=4 1=4 2=3\nSplit splitncnn_0 1 2 data out1 out2\n";
        let net = Net::from_memory(Backend::Cpu, &NetOptions::reference(), param, &[]).unwrap();
        let input = PlanarImage::new(4, 4, 3, vec![0.25; 48]).unwrap();
        let mut ex = net.extractor().unwrap();
        ex.input("data", Mat::from_image(&input).unwrap()).unwrap();
        let mut m1 = ex.extract("out1").unwrap();
        let m2 = ex.extract("out2").unwrap();
        let m3 = ex.extract("out1").unwrap();
        let ptrs = [
            m1.plane(0).as_ptr(),
            m2.plane(0).as_ptr(),
            m3.plane(0).as_ptr(),
        ];
        assert!(
            ptrs[0] != ptrs[1] && ptrs[0] != ptrs[2] && ptrs[1] != ptrs[2],
            "{ptrs:?}"
        );
        m1.plane_mut(0)[0] = 42.0;
        assert_eq!(m1.plane(0)[0], 42.0);
        assert_eq!(m2.plane(0)[0], 0.25);
        assert_eq!(m3.plane(0)[0], 0.25);
        // The extractor's own copy of the input is untouched: a later extraction still sees it.
        assert_eq!(ex.extract("out2").unwrap().plane(0)[0], 0.25);
    }

    #[test]
    fn gpu_load_failures_are_blamed_on_the_device_only_if_the_cpu_loads() {
        assert!(matches!(
            gpu_load_failure(1, -1, None),
            Error::GpuLoad {
                device_index: 1,
                code: -1
            }
        ));
        let cpu = Error::ModelLoad {
            code: -1,
            consumed: 4,
            len: 8,
        };
        assert!(matches!(
            gpu_load_failure(1, -1, Some(cpu)),
            Error::ModelLoad { consumed: 4, .. }
        ));
    }

    #[test]
    fn blob_elements_are_two_bytes_only_where_ncnn_stores_fp16() {
        let all = [
            Precision::Auto,
            Precision::Fp32,
            Precision::Fp16Storage,
            Precision::Fp16,
        ];
        for precision in all {
            assert_eq!(element_bytes(precision, None), 4, "{precision} on the CPU");
            assert_eq!(
                element_bytes(precision, Some(false)),
                4,
                "{precision} on a device without fp16 storage"
            );
        }
        assert_eq!(element_bytes(Precision::Fp32, Some(true)), 4);
        for precision in [Precision::Auto, Precision::Fp16Storage, Precision::Fp16] {
            assert_eq!(element_bytes(precision, Some(true)), 2, "{precision}");
        }
        let (param, weights) = affine_net();
        let net = Net::from_memory(
            Backend::Cpu,
            &NetOptions::default().with_precision(Precision::Fp16Storage),
            &param,
            &weights,
        )
        .unwrap();
        assert_eq!(net.element_bytes(), 4);
    }

    #[test]
    fn nets_report_their_effective_precision() {
        let (param, weights) = affine_net();
        let net = Net::from_memory(Backend::Cpu, &NetOptions::default(), &param, &weights).unwrap();
        assert_eq!(net.precision(), Precision::Fp32, "Auto on the CPU is fp32");
        let net = Net::from_memory(
            Backend::Cpu,
            &NetOptions::default().with_precision(Precision::Fp16Storage),
            &param,
            &weights,
        )
        .unwrap();
        assert_eq!(net.precision(), Precision::Fp16Storage);
    }

    #[test]
    fn nets_and_extractors_have_the_documented_auto_traits() {
        fn send_sync<T: Send + Sync>() {}
        fn send<T: Send>() {}
        send_sync::<Net>();
        send::<Extractor<'static>>();
    }
}
