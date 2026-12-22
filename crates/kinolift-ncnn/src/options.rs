//! Network options (`ncnn::Option`) as a plain, serialisable value.
//!
//! [`NetOptions`] is a value type rather than a wrapper around a live `ncnn_option_t`: ncnn copies
//! the option into the network (`ncnn_net_set_option` assigns `Net::opt`), so a long-lived handle
//! would buy nothing and could not be serialised into a job plan. The native option object is
//! created and destroyed by a private RAII guard (`RawOption`) for exactly as long as it is needed.

#![allow(unsafe_code, reason = "FFI to ncnn_option_t")]

use kinolift_ncnn_sys as sys;
use serde::{Deserialize, Serialize};

/// Numeric precision preset.
///
/// Measured with `realesrgan-x4plus` and `realesrgan-x4plus-anime` on 192x192 crops of real
/// footage against CPU fp32 (M3 Ultra, `MoltenVK` 1.4.2): fp16 storage with fp32 arithmetic stayed
/// within 0.034 of the reference (PSNR above 61 dB), while fp16 arithmetic reached 0.098 on the
/// GPU and 0.33 (84/255) on the ARM CPU, with no consistent speed gain on the Apple GPU. On the
/// fractal cards of the crate's precision test, harder than footage, fp16 storage keeps 53-60 dB
/// on the GPU while fp16 arithmetic falls to 43-50 dB, and to 33-41 dB on the CPU (the crate
/// README's precision table).
///
/// More presets may come (bf16, say), so other crates match with a catch-all arm; for names
/// and memory sizes there are [`Precision`]'s `Display` and [`crate::Net::element_bytes`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Precision {
    /// Chosen per backend when the network is built: [`Precision::Fp16Storage`] on Vulkan (what
    /// Real-ESRGAN-ncnn-vulkan runs), [`Precision::Fp32`] on the CPU (where fp16 storage is
    /// slower than fp32 and fp16 arithmetic is inaccurate). See [`Precision::resolve`].
    #[default]
    Auto,
    /// fp32 storage and arithmetic everywhere: the reference, slowest on GPUs.
    Fp32,
    /// fp16 storage (and packed fp16), fp32 arithmetic: Real-ESRGAN-ncnn-vulkan's setting
    /// (`use_fp16_packed`, `use_fp16_storage`, no `use_fp16_arithmetic`).
    Fp16Storage,
    /// fp16 storage and arithmetic where the device supports it (ncnn's own default). Faster on
    /// some GPUs, measurably less accurate; ncnn quietly drops whatever the device lacks.
    Fp16,
}

impl Precision {
    /// The concrete precision this preset means on a backend: [`Precision::Auto`] becomes
    /// [`Precision::Fp16Storage`] on Vulkan and [`Precision::Fp32`] on the CPU; the others are
    /// returned unchanged.
    #[must_use]
    pub fn resolve(self, vulkan: bool) -> Self {
        match self {
            Self::Auto if vulkan => Self::Fp16Storage,
            Self::Auto => Self::Fp32,
            other => other,
        }
    }

    /// The fp16 flags `(packed, storage, arithmetic)` this precision maps to on a backend.
    pub(crate) fn fp16_flags(self, vulkan: bool) -> (bool, bool, bool) {
        match self.resolve(vulkan) {
            Self::Fp32 | Self::Auto => (false, false, false),
            Self::Fp16Storage => (true, true, false),
            Self::Fp16 => (true, true, true),
        }
    }
}

/// The preset for people: `auto`, `fp32`, `fp16 storage` or `fp16`.
impl std::fmt::Display for Precision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::Fp32 => "fp32",
            Self::Fp16Storage => "fp16 storage",
            Self::Fp16 => "fp16",
        })
    }
}

/// Other crates cannot match [`Precision`] exhaustively (presets may be added):
///
/// ```compile_fail,E0004
/// fn name(precision: kinolift_ncnn::Precision) -> &'static str {
///     use kinolift_ncnn::Precision;
///     match precision {
///         Precision::Auto => "auto",
///         Precision::Fp32 => "fp32",
///         Precision::Fp16Storage => "fp16 storage",
///         Precision::Fp16 => "fp16",
///     }
/// }
/// ```
#[cfg(doctest)]
pub struct PrecisionIsNonExhaustive;

/// The most CPU threads a network is given ([`NetOptions::num_threads`] is clamped to it and to
/// the machine's parallelism). ncnn's `simpleomp` reserves stack space per thread on the calling
/// thread, so absurd counts would overflow it.
pub const MAX_THREADS: u32 = 256;

/// Options applied to a network before it loads.
#[allow(
    clippy::struct_excessive_bools,
    reason = "each flag maps 1:1 to an independent ncnn::Option switch"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NetOptions {
    /// Numeric precision ([`Precision::Auto`] by default).
    pub precision: Precision,
    /// CPU threads for CPU layers. 0 = ncnn's choice (the number of big cores); other values are
    /// clamped to the machine's available parallelism and to [`MAX_THREADS`].
    pub num_threads: u32,
    /// Recycle intermediate blobs during inference (lower peak memory). ncnn default: on.
    pub lightmode: bool,
    /// Winograd convolution on the CPU (faster, slightly different rounding).
    pub winograd_convolution: bool,
    /// im2col + GEMM convolution on the CPU.
    pub sgemm_convolution: bool,
    /// Packed (SIMD-friendly) memory layouts.
    pub packing_layout: bool,
    /// Vulkan only: how many workgroups ncnn may record before it submits the command buffer
    /// and waits for the GPU in the middle of a network. `None` keeps ncnn's own heuristic,
    /// which picks 32K workgroups for devices it scores as weak (every Apple GPU through
    /// MoltenVK, many integrated GPUs) and so waits after almost every layer. Larger values mean
    /// fewer, longer GPU submissions; each must stay well inside the OS GPU watchdog. `Some(0)`
    /// means the same as `None`. Results are bit-identical either way.
    pub pending_dispatch_threshold: Option<u32>,
}

impl Default for NetOptions {
    fn default() -> Self {
        Self {
            precision: Precision::Auto,
            num_threads: 0,
            lightmode: true,
            winograd_convolution: true,
            sgemm_convolution: true,
            packing_layout: true,
            pending_dispatch_threshold: None,
        }
    }
}

impl NetOptions {
    /// A bit-for-bit-stable fp32 reference configuration (CPU golden runs, parity checks).
    pub fn reference() -> Self {
        Self {
            precision: Precision::Fp32,
            winograd_convolution: false,
            ..Self::default()
        }
    }

    /// The same options with another precision.
    #[must_use]
    pub fn with_precision(self, precision: Precision) -> Self {
        Self { precision, ..self }
    }

    /// The same options with a thread count.
    #[must_use]
    pub fn with_threads(self, num_threads: u32) -> Self {
        Self {
            num_threads,
            ..self
        }
    }

    /// The same options with a Vulkan submit threshold (see
    /// [`NetOptions::pending_dispatch_threshold`]).
    #[must_use]
    pub fn with_pending_dispatch_threshold(self, threshold: Option<u32>) -> Self {
        Self {
            pending_dispatch_threshold: threshold,
            ..self
        }
    }
}

/// The thread count handed to ncnn for a request: 0 stays 0 (ncnn's choice), anything else is
/// clamped to `1..=min(available, MAX_THREADS)`.
fn effective_threads(requested: u32, available: usize) -> u32 {
    if requested == 0 {
        return 0;
    }
    let cap = u32::try_from(available)
        .unwrap_or(u32::MAX)
        .clamp(1, MAX_THREADS);
    requested.min(cap)
}

/// RAII owner of a native `ncnn_option_t`.
pub(crate) struct RawOption(sys::ncnn_option_t);

impl RawOption {
    /// Build a native option from `opts`.
    pub(crate) fn new(opts: &NetOptions, use_vulkan: bool) -> Option<Self> {
        // SAFETY: ncnn_option_create allocates a default-constructed ncnn::Option.
        let raw = unsafe { sys::ncnn_option_create() };
        if raw.is_null() {
            return None;
        }
        let this = Self(raw);
        let (packed, storage, arith) = opts.precision.fp16_flags(use_vulkan);
        let flag = i32::from;
        let available = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        let threads = effective_threads(opts.num_threads, available);
        // SAFETY: this.0 is a live option for every setter call below; setters only store values.
        unsafe {
            if threads > 0 {
                // At most MAX_THREADS, so the conversion cannot fail.
                sys::ncnn_option_set_num_threads(raw, i32::try_from(threads).unwrap_or(1));
            }
            sys::ncnn_option_set_use_vulkan_compute(raw, flag(use_vulkan));
            sys::ncnn_option_set_use_fp16_packed(raw, flag(packed));
            sys::ncnn_option_set_use_fp16_storage(raw, flag(storage));
            sys::ncnn_option_set_use_fp16_arithmetic(raw, flag(arith));
            sys::ncnn_option_set_use_winograd_convolution(raw, flag(opts.winograd_convolution));
            sys::ncnn_option_set_use_sgemm_convolution(raw, flag(opts.sgemm_convolution));
            sys::ncnn_option_set_use_packing_layout(raw, flag(opts.packing_layout));
        }
        // SAFETY: this.0 is a live ncnn::Option (c_api.cpp casts ncnn_option_t to Option*); the
        // setters only store values.
        unsafe {
            sys::kl_option_set_lightmode(raw, flag(opts.lightmode));
            sys::kl_option_set_pending_dispatch_threshold(
                raw,
                opts.pending_dispatch_threshold.unwrap_or(0),
            );
        }
        Some(this)
    }

    pub(crate) fn as_ptr(&self) -> sys::ncnn_option_t {
        self.0
    }
}

impl Drop for RawOption {
    fn drop(&mut self) {
        // SAFETY: self.0 came from ncnn_option_create and is destroyed exactly once.
        unsafe { sys::ncnn_option_destroy(self.0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precision_maps_to_ncnn_flags() {
        for vulkan in [false, true] {
            assert_eq!(Precision::Fp32.fp16_flags(vulkan), (false, false, false));
            assert_eq!(
                Precision::Fp16Storage.fp16_flags(vulkan),
                (true, true, false)
            );
            assert_eq!(Precision::Fp16.fp16_flags(vulkan), (true, true, true));
        }
        assert_eq!(NetOptions::reference().precision, Precision::Fp32);
    }

    /// The default is what Real-ESRGAN-ncnn-vulkan runs on a GPU (fp16 storage, fp32
    /// arithmetic) and the accurate fp32 path on a CPU, never fp16 arithmetic.
    #[test]
    fn auto_precision_depends_on_the_backend() {
        assert_eq!(NetOptions::default().precision, Precision::Auto);
        assert_eq!(Precision::Auto.resolve(true), Precision::Fp16Storage);
        assert_eq!(Precision::Auto.resolve(false), Precision::Fp32);
        assert_eq!(Precision::Fp16.resolve(false), Precision::Fp16);
        let gpu = RawOption::new(&NetOptions::default(), true).unwrap();
        let cpu = RawOption::new(&NetOptions::default(), false).unwrap();
        // SAFETY: both options are alive for these getter calls.
        unsafe {
            assert_eq!(sys::ncnn_option_get_use_fp16_storage(gpu.as_ptr()), 1);
            assert_eq!(sys::ncnn_option_get_use_fp16_arithmetic(gpu.as_ptr()), 0);
            assert_eq!(sys::ncnn_option_get_use_fp16_storage(cpu.as_ptr()), 0);
            assert_eq!(sys::ncnn_option_get_use_fp16_arithmetic(cpu.as_ptr()), 0);
        }
    }

    #[test]
    fn thread_counts_are_clamped() {
        assert_eq!(effective_threads(0, 8), 0, "0 keeps ncnn's choice");
        assert_eq!(effective_threads(3, 8), 3);
        assert_eq!(effective_threads(64, 8), 8);
        assert_eq!(effective_threads(u32::MAX, 10_000), MAX_THREADS);
        assert_eq!(effective_threads(5, 0), 1);
        // The value ncnn receives: never more than the machine has, never absurd.
        let raw = RawOption::new(&NetOptions::default().with_threads(u32::MAX), false).unwrap();
        // SAFETY: raw is alive for the getter call.
        let n = unsafe { sys::ncnn_option_get_num_threads(raw.as_ptr()) };
        let available = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        assert!(
            n >= 1 && n.unsigned_abs() <= MAX_THREADS && n.unsigned_abs() as usize <= available,
            "{n}"
        );
    }

    #[test]
    fn pending_dispatch_threshold_reaches_ncnn() {
        let raw = RawOption::new(
            &NetOptions::default().with_pending_dispatch_threshold(Some(1 << 20)),
            true,
        )
        .unwrap();
        // SAFETY: raw is alive for the getter call.
        assert_eq!(
            unsafe { sys::kl_option_get_pending_dispatch_threshold(raw.as_ptr()) },
            1 << 20
        );
        let raw = RawOption::new(&NetOptions::default(), true).unwrap();
        // SAFETY: raw is alive for the getter call.
        assert_eq!(
            unsafe { sys::kl_option_get_pending_dispatch_threshold(raw.as_ptr()) },
            0,
            "None keeps ncnn's rough-score choice"
        );
    }

    #[test]
    fn raw_option_carries_the_values() {
        let opts = NetOptions::reference().with_threads(3);
        let raw = RawOption::new(&opts, true).unwrap();
        // SAFETY: raw is alive for these getter calls.
        unsafe {
            assert_eq!(sys::ncnn_option_get_num_threads(raw.as_ptr()), 3);
            assert_eq!(sys::ncnn_option_get_use_vulkan_compute(raw.as_ptr()), 1);
            assert_eq!(sys::ncnn_option_get_use_fp16_storage(raw.as_ptr()), 0);
            assert_eq!(
                sys::ncnn_option_get_use_winograd_convolution(raw.as_ptr()),
                0
            );
            assert_eq!(sys::kl_option_get_lightmode(raw.as_ptr()), 1);
        }
        let raw = RawOption::new(
            &NetOptions {
                lightmode: false,
                ..NetOptions::default()
            },
            false,
        )
        .unwrap();
        // SAFETY: raw is alive for the getter call.
        assert_eq!(unsafe { sys::kl_option_get_lightmode(raw.as_ptr()) }, 0);
    }

    #[test]
    fn precisions_read_as_people_write_them() {
        let names: Vec<String> = [
            Precision::Auto,
            Precision::Fp32,
            Precision::Fp16Storage,
            Precision::Fp16,
        ]
        .iter()
        .map(ToString::to_string)
        .collect();
        assert_eq!(names, ["auto", "fp32", "fp16 storage", "fp16"]);
    }

    #[test]
    fn serde_defaults_and_names() {
        let o: NetOptions = serde_json::from_str(r#"{"precision":"fp16_storage"}"#).unwrap();
        assert_eq!(o.precision, Precision::Fp16Storage);
        assert!(o.lightmode);
        let json = serde_json::to_value(NetOptions::reference()).unwrap();
        assert_eq!(json["precision"], "fp32");
        let o: NetOptions = serde_json::from_str("{}").unwrap();
        assert_eq!(o.precision, Precision::Auto);
        assert_eq!(serde_json::to_value(Precision::Auto).unwrap(), "auto");
    }
}
