//! Run an image-to-image model on one tile.
//!
//! The tile pipeline (`kinolift-plan`) decides tile sizes, overlaps and seam blending; this module
//! runs exactly one tile: planar RGB in `0..=1` of `w × h` in, planar RGB in `0..=1` of
//! `(w·s) × (h·s)` out, with the model's own conventions (value range, channel order, alignment,
//! context padding) applied from its [`ModelSpec`].

use std::borrow::Cow;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::dni::{DniError, blend_fp32_weights};
use crate::error::{BlobRole, Error, Result};
use crate::image::PlanarImage;
use crate::mat::Mat;
use crate::net::{Backend, Net, param_text, read_file};
use crate::options::NetOptions;
use crate::spec::{ChannelOrder, ModelFiles, ModelSpec};

/// Numbers about one tile run, before clamping.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TileStats {
    /// Smallest output sample, in unit range, before clamping.
    pub raw_min: f32,
    /// Largest output sample, in unit range, before clamping.
    pub raw_max: f32,
    /// Samples that were clamped into `0..=1`.
    pub clamped: usize,
}

/// The result of [`run_tile`].
#[derive(Debug, Clone, PartialEq)]
pub struct TileOutput {
    /// Planar RGB, `0..=1`, `(w·scale) × (h·scale)`.
    pub image: PlanarImage,
    /// Pre-clamp statistics (overshoot is normal for GAN models; huge values indicate a fault).
    pub stats: TileStats,
}

/// Upscale one tile.
///
/// `input` must be 3-channel planar RGB with samples in `0..=1` (values outside are passed through
/// to the model unchanged). The tile is reflect-padded by `spec.pad` (plus up to `align - 1` on the
/// bottom/right), converted to the model's range and channel order, run, cropped back to exactly
/// `(w·scale) × (h·scale)`, converted back, and clamped to `0..=1`.
///
/// # Errors
///
/// - [`Error::Spec`] if `spec` fails [`ModelSpec::validate`] (its fields are public, so a spec
///   built or deserialised by hand is checked here rather than trusted);
/// - [`Error::InvalidShape`] if `input` is not 3-channel, the padded tile exceeds
///   [`crate::image::MAX_SIDE`], or the model's output size does not match `spec.scale` (a wrong
///   sidecar);
/// - [`Error::BlobNotFound`] if the spec's blob names are not in the network;
/// - [`Error::NonFiniteOutput`] if the model produced NaN or infinity;
/// - inference errors from [`crate::Extractor::extract`] ([`Error::OutOfMemory`],
///   [`Error::DeviceLost`], ...).
pub fn run_tile(net: &Net, spec: &ModelSpec, input: &PlanarImage) -> Result<TileOutput> {
    let mut data = Vec::new();
    let stats = run_tile_into(net, spec, input, &mut data)?;
    // run_tile_into checked the spec, so these products cannot overflow.
    let s = spec.scale;
    Ok(TileOutput {
        image: PlanarImage::new(input.width() * s, input.height() * s, 3, data)?,
        stats,
    })
}

/// Upscale one tile into a buffer the caller keeps, for callers that run many tiles.
///
/// `out` receives the planar RGB output in `0..=1`: `(w·scale) × (h·scale)` samples per plane,
/// red, green, then blue, bit for bit what [`run_tile`] returns as its image. Its allocation is
/// reused when it is large enough: a fresh buffer costs an allocation and a page of zeros
/// for every page of output, and a 1280 × 720 tile upscaled ×4 has 177 MB of it.
///
/// # Errors
///
/// As [`run_tile`]. After an error `out` keeps its allocation, but its contents are
/// unspecified.
pub fn run_tile_into(
    net: &Net,
    spec: &ModelSpec,
    input: &PlanarImage,
    out: &mut Vec<f32>,
) -> Result<TileStats> {
    // Bounds every product below: scale <= 16, align <= 64 and pad <= 256 with sides <=
    // MAX_SIDE (1 << 15) keep all u32 arithmetic far from overflow, and align >= 1 keeps
    // `next_multiple_of` from dividing by zero.
    spec.validate()?;
    if input.channels() != 3 {
        return Err(Error::InvalidShape(format!(
            "tile has {} channels; RGB (3) required",
            input.channels()
        )));
    }
    net.require_blob(&spec.input_blob, BlobRole::Input)?;
    net.require_blob(&spec.output_blob, BlobRole::Output)?;

    let (w, h) = (input.width(), input.height());
    let (top, bottom, left, right) = spec.padding_for(w, h);
    // A tile that needs no padding goes to the model as it is, without a copy.
    let model_in = if (top, bottom, left, right) == (0, 0, 0, 0) {
        Cow::Borrowed(input)
    } else {
        Cow::Owned(input.pad_reflect(top, bottom, left, right)?)
    };
    let (pw, ph) = (model_in.width(), model_in.height());
    let mut mat = Mat::new(pw, ph, 3)?;
    let (scale_in, offset_in) = spec.input_range.unit_to_range();
    for c in 0..3 {
        let dst = mat.plane_mut(model_plane(spec.channel_order, c));
        let src = model_in.plane(c);
        if (scale_in, offset_in) == (1.0, 0.0) {
            dst.copy_from_slice(src);
        } else {
            // A multiply and an add, not `mul_add`: without FMA in the target (x86-64's
            // baseline) `mul_add` is a library call per sample, which also keeps the output
            // loop from vectorising. For every range both give the same values; only a zero
            // can differ in sign (see `plain_arithmetic_gives_what_mul_add_gives`).
            for (d, &v) in dst.iter_mut().zip(src) {
                *d = v * scale_in + offset_in;
            }
        }
    }
    drop(model_in);

    let mut ex = net.extractor()?;
    ex.input(&spec.input_blob, mat)?;
    let model_out = ex.extract(&spec.output_blob)?;
    drop(ex);

    let s = spec.scale;
    let (ew, eh) = (pw * s, ph * s);
    if (model_out.width(), model_out.height(), model_out.channels()) != (ew, eh, 3) {
        return Err(Error::InvalidShape(format!(
            "model {} produced {}x{}x{} for a {pw}x{ph} input; scale {s} implies {ew}x{eh}x3 (check the sidecar)",
            spec.name,
            model_out.width(),
            model_out.height(),
            model_out.channels()
        )));
    }

    let (ow, oh) = (w as usize * s as usize, h as usize * s as usize);
    let crop = Crop {
        x0: left as usize * s as usize,
        y0: top as usize * s as usize,
        width: ow,
        height: oh,
        stride: ew as usize,
    };
    let plane = ow * oh;
    if out.capacity() < 3 * plane {
        // Pages the allocator hands out zeroed, rather than zeros written over them.
        *out = vec![0.0; 3 * plane];
    } else {
        out.resize(3 * plane, 0.0);
    }
    let range = spec.output_range.range_to_unit();
    let mut gathered = Gathered::NONE;
    for (c, dst) in (0..3u32).zip(out.chunks_exact_mut(plane)) {
        let src = model_out.plane(model_plane(spec.channel_order, c));
        for (src_row, dst_row) in crop.rows(src).zip(dst.chunks_exact_mut(ow)) {
            gathered.add(&to_unit(src_row, dst_row, range));
        }
    }
    if gathered.non_finite {
        // Counted only now, off the path every tile takes.
        let count = (0..3u32)
            .flat_map(|c| crop.rows(model_out.plane(model_plane(spec.channel_order, c))))
            .flatten()
            .filter(|&&v| !(v * range.0 + range.1).is_finite())
            .count();
        return Err(Error::NonFiniteOutput { count });
    }
    Ok(TileStats {
        raw_min: gathered.lo,
        raw_max: gathered.hi,
        clamped: gathered.clamped,
    })
}

/// Where a tile's output lies in the model's output plane: past the context padding.
#[derive(Debug, Clone, Copy)]
struct Crop {
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
    /// The model output's row length.
    stride: usize,
}

impl Crop {
    /// The tile's rows in one plane of model output.
    fn rows(self, plane: &[f32]) -> impl Iterator<Item = &[f32]> {
        (0..self.height).map(move |row| {
            let start = (self.y0 + row) * self.stride + self.x0;
            &plane[start..start + self.width]
        })
    }
}

/// What [`TileStats`] reports about some output samples, and whether any was not finite.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Gathered {
    lo: f32,
    hi: f32,
    clamped: usize,
    non_finite: bool,
}

impl Gathered {
    /// No samples yet.
    const NONE: Self = Self {
        lo: f32::INFINITY,
        hi: f32::NEG_INFINITY,
        clamped: 0,
        non_finite: false,
    };

    fn add(&mut self, other: &Self) {
        self.lo = self.lo.min(other.lo);
        self.hi = self.hi.max(other.hi);
        self.clamped += other.clamped;
        self.non_finite |= other.non_finite;
    }
}

/// Map one row of model output to unit range, `v * scale + offset`, clamp it into `0..=1` in
/// `dst`, and gather the statistics from before the clamp.
///
/// Branch-free, so that the compiler vectorises it: the loop touches every output sample,
/// and with a branch per sample it took about a quarter of a worker's time. `f32::min` and
/// `f32::max` pass over NaN, and infinities and NaN only raise the flag: a row with either
/// fails its tile, so its other statistics are never reported.
fn to_unit(src: &[f32], dst: &mut [f32], (scale, offset): (f32, f32)) -> Gathered {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    // 32-bit, as wide as the samples, so that the counts vectorise with them; a row holds
    // at most MAX_SIDE × 16 samples.
    let mut clamped = 0u32;
    let mut non_finite = false;
    for (d, &v) in dst.iter_mut().zip(src) {
        let u = v * scale + offset;
        lo = lo.min(u);
        hi = hi.max(u);
        clamped += u32::from(u < 0.0) + u32::from(u > 1.0);
        non_finite |= !u.is_finite();
        *d = u.clamp(0.0, 1.0);
    }
    Gathered {
        lo,
        hi,
        clamped: clamped as usize,
        non_finite,
    }
}

/// The model-side plane holding RGB plane `c`.
fn model_plane(order: ChannelOrder, c: u32) -> u32 {
    match order {
        ChannelOrder::Rgb => c,
        ChannelOrder::Bgr => 2 - c,
    }
}

/// A model's network description and weights in memory, ready to load: read once from the
/// files a sidecar names, checked against its hashes, and blended with the model's weak-denoise
/// twin when the model has one.
#[derive(Clone, PartialEq)]
pub struct ModelWeights {
    /// The model's spec, as its sidecar gives it.
    pub spec: ModelSpec,
    /// The `.param` text.
    pub param: String,
    /// The weights, blended at [`Self::denoise`] when that is set.
    pub weights: Vec<u8>,
    /// The denoise strength the weights were blended at; `None` for a model without a twin.
    pub denoise: Option<f32>,
}

impl std::fmt::Debug for ModelWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Megabytes of weights say nothing in a log.
        f.debug_struct("ModelWeights")
            .field("model", &self.spec.name)
            .field("param_bytes", &self.param.len())
            .field("weight_bytes", &self.weights.len())
            .field("denoise", &self.denoise)
            .finish()
    }
}

impl ModelWeights {
    /// Read a model's `.param` and `.bin`; for a model with a weak-denoise twin
    /// ([`ModelFiles::weak`]) also the twin's `.bin`, and blend the two at `strength`
    /// (`None`: the sidecar's default) with [`crate::dni::blend_fp32_weights`]. Each file is
    /// read once; with `verify_hashes` the bytes read are checked against their own sidecar's
    /// SHA-256 before anything is blended or loaded, so a file replaced meanwhile cannot slip
    /// past the check.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] for unreadable files, [`Error::Spec`] for a hash mismatch, [`Error::Dni`]
    /// with [`DniError::NoTwin`] for a strength given to a model without a twin,
    /// [`DniError::Strength`] for one outside `0..=1`, or another [`DniError`] when the two
    /// weight files cannot be blended.
    pub fn read(files: &ModelFiles, strength: Option<f32>, verify_hashes: bool) -> Result<Self> {
        Self::read_by(files, strength, verify_hashes, &mut read_file)
    }

    /// [`Self::read`] with the file reader as a parameter, for tests.
    fn read_by(
        files: &ModelFiles,
        strength: Option<f32>,
        verify_hashes: bool,
        read: &mut dyn FnMut(&Path) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        let twin = match (&files.weak, &files.spec.denoise, strength) {
            (Some(weak), Some(denoise), _) => {
                let strength = strength.unwrap_or(denoise.default_strength);
                if !(0.0..=1.0).contains(&strength) {
                    return Err(DniError::Strength(strength).into());
                }
                Some((weak, strength))
            }
            (_, _, None) => None,
            (_, _, Some(_)) => {
                return Err(DniError::NoTwin {
                    model: files.spec.name.clone(),
                }
                .into());
            }
        };
        let param = read(&files.param_path)?;
        let bin = read(&files.bin_path)?;
        if verify_hashes {
            files.verify_contents(&param, &bin)?;
        }
        let text = param_text(&files.param_path, param)?;
        let Some((weak, strength)) = twin else {
            return Ok(Self {
                spec: files.spec.clone(),
                param: text,
                weights: bin,
                denoise: None,
            });
        };
        let weak_bin = read(&weak.bin_path)?;
        if verify_hashes {
            weak.verify_bin(&weak_bin)?;
        }
        let blended = blend_fp32_weights(&text, &bin, &weak_bin, strength)?;
        Ok(Self {
            spec: files.spec.clone(),
            param: text,
            weights: blended,
            denoise: Some(strength),
        })
    }
}

/// A network bundled with its spec: what a worker keeps per (model, device).
#[derive(Debug)]
pub struct UpscaleModel {
    net: Net,
    spec: ModelSpec,
    denoise: Option<f32>,
}

impl UpscaleModel {
    /// Load a model from its sidecar (`<model>.json`, with `param`/`bin` next to it): exactly
    /// the files it names, without blending in a weak-denoise twin (see
    /// [`Self::from_files_denoised`]).
    ///
    /// With `verify_hashes`, the files' contents are checked against the SHA-256 the sidecar
    /// records; the bytes checked are the bytes ncnn loads.
    ///
    /// # Errors
    ///
    /// [`Error::Spec`] for sidecar or hash problems, [`Error::BlobNotFound`] if the spec's blobs
    /// are missing from the network, otherwise as [`Net::from_files`].
    pub fn load(
        backend: Backend<'_>,
        options: &NetOptions,
        sidecar: &Path,
        verify_hashes: bool,
    ) -> Result<Self> {
        let files = ModelSpec::load(sidecar)?;
        Self::from_files(backend, options, &files, verify_hashes)
    }

    /// Load from an already parsed [`ModelFiles`]: exactly the `.param` and `.bin` it names.
    ///
    /// Each file is read once; with `verify_hashes` its hash is computed from the bytes read,
    /// which are then given to ncnn, so a file replaced meanwhile cannot slip past the check.
    ///
    /// # Errors
    ///
    /// As [`Self::load`].
    pub fn from_files(
        backend: Backend<'_>,
        options: &NetOptions,
        files: &ModelFiles,
        verify_hashes: bool,
    ) -> Result<Self> {
        Self::from_files_read_by(backend, options, files, verify_hashes, &mut read_file)
    }

    /// [`Self::from_files`] with the file reader as a parameter, for tests.
    fn from_files_read_by(
        backend: Backend<'_>,
        options: &NetOptions,
        files: &ModelFiles,
        verify_hashes: bool,
        read: &mut dyn FnMut(&Path) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        let param = read(&files.param_path)?;
        let bin = read(&files.bin_path)?;
        if verify_hashes {
            files.verify_contents(&param, &bin)?;
        }
        let text = param_text(&files.param_path, param)?;
        Self::from_memory(backend, options, files.spec.clone(), &text, &bin)
    }

    /// Load a model whose description and weights are already in memory, for example weights
    /// blended by [`crate::dni::blend_fp32_weights`].
    ///
    /// # Errors
    ///
    /// [`Error::Spec`] if `spec` fails [`ModelSpec::validate`], [`Error::BlobNotFound`] if its
    /// blobs are missing from the network, otherwise as [`Net::from_memory`].
    pub fn from_memory(
        backend: Backend<'_>,
        options: &NetOptions,
        spec: ModelSpec,
        param: &str,
        weights: &[u8],
    ) -> Result<Self> {
        spec.validate()?;
        let net = Net::from_memory(backend, options, param, weights)?;
        net.require_blob(&spec.input_blob, BlobRole::Input)?;
        net.require_blob(&spec.output_blob, BlobRole::Output)?;
        Ok(Self {
            net,
            spec,
            denoise: None,
        })
    }

    /// Load a model with a denoise strength: its weights blended with those of its weak-denoise
    /// twin ([`ModelFiles::weak`], from the sidecar's `denoise` field) by
    /// [`crate::dni::blend_fp32_weights`]. `strength` 1 is the model as it is, 0 is the twin;
    /// `None` takes the sidecar's default. A model without a twin loads as by
    /// [`Self::from_files`] when `strength` is `None`.
    ///
    /// The `.param`, the model's `.bin` and the twin's `.bin` are each read once, and with
    /// `verify_hashes` checked against their sidecars before blending (see
    /// [`ModelWeights::read`], which this is [`Self::from_weights`] of).
    ///
    /// # Errors
    ///
    /// [`Error::Dni`] with [`DniError::NoTwin`] if a strength is given for a model without a
    /// twin, [`DniError::Strength`] for a strength outside `0..=1`, or another [`DniError`] if the
    /// weights cannot be blended; otherwise as [`Self::from_files`].
    pub fn from_files_denoised(
        backend: Backend<'_>,
        options: &NetOptions,
        files: &ModelFiles,
        strength: Option<f32>,
        verify_hashes: bool,
    ) -> Result<Self> {
        let weights = ModelWeights::read(files, strength, verify_hashes)?;
        Self::from_weights(backend, options, &weights)
    }

    /// Load a model from weights already in memory ([`ModelWeights::read`]). The same weights
    /// can be loaded any number of times, on any device: after a lost device, say, the network
    /// is rebuilt from exactly the bytes that were checked and blended the first time.
    ///
    /// # Errors
    ///
    /// As [`Self::from_memory`].
    pub fn from_weights(
        backend: Backend<'_>,
        options: &NetOptions,
        weights: &ModelWeights,
    ) -> Result<Self> {
        let mut model = Self::from_memory(
            backend,
            options,
            weights.spec.clone(),
            &weights.param,
            &weights.weights,
        )?;
        model.denoise = weights.denoise;
        Ok(model)
    }

    /// Upscale one tile (see [`run_tile`]).
    ///
    /// # Errors
    ///
    /// As [`run_tile`].
    pub fn run_tile(&self, input: &PlanarImage) -> Result<TileOutput> {
        run_tile(&self.net, &self.spec, input)
    }

    /// Upscale one tile into a buffer the caller keeps (see [`run_tile_into`]).
    ///
    /// # Errors
    ///
    /// As [`run_tile_into`].
    pub fn run_tile_into(&self, input: &PlanarImage, out: &mut Vec<f32>) -> Result<TileStats> {
        run_tile_into(&self.net, &self.spec, input, out)
    }

    /// The network.
    pub fn net(&self) -> &Net {
        &self.net
    }

    /// The spec.
    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// The denoise strength the weights were blended at, if they were
    /// ([`Self::from_files_denoised`] with a twin).
    pub fn denoise_strength(&self) -> Option<f32> {
        self.denoise
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    use super::*;
    use crate::error::ErrorKind;
    use crate::spec::{DenoiseSpec, SpecError, ValueRange, sha256_hex};

    /// A 2x "model" made only of built-in layers: nearest-neighbour Interp, then a 1x1
    /// convolution computing `out = in * k + b` per channel. Lets the tile logic (padding,
    /// cropping, range and channel-order conversion) be tested exactly, without model files.
    fn interp_net(k: [f32; 3], b: [f32; 3]) -> (String, Vec<u8>) {
        let param = "7767517\n3 3\nInput data 0 1 data\nInterp up 1 1 data up 0=1 1=2.0 2=2.0\nConvolution conv 1 1 up output 0=3 1=1 5=1 6=9\n".to_string();
        let mut weights = 0u32.to_le_bytes().to_vec();
        for (o, &gain) in k.iter().enumerate() {
            for i in 0..3 {
                weights.extend_from_slice(&(if o == i { gain } else { 0.0f32 }).to_le_bytes());
            }
        }
        for bias in b {
            weights.extend_from_slice(&bias.to_le_bytes());
        }
        (param, weights)
    }

    fn spec(pad: u32, align: u32) -> ModelSpec {
        ModelSpec {
            schema: 1,
            name: "interp-x2".into(),
            param: "x.param".into(),
            bin: "x.bin".into(),
            param_sha256: None,
            bin_sha256: None,
            scale: 2,
            input_blob: "data".into(),
            output_blob: "output".into(),
            channel_order: ChannelOrder::Rgb,
            input_range: ValueRange::Unit,
            output_range: ValueRange::Unit,
            align,
            pad,
            context: None,
            denoise: None,
            license: None,
            source: None,
            notes: None,
        }
    }

    fn gradient(w: u32, h: u32) -> PlanarImage {
        let mut img = PlanarImage::zeros(w, h, 3).unwrap();
        for (c, offset) in (0..3).zip([0.0f32, 0.1, 0.2]) {
            for (i, v) in img.plane_mut(c).iter_mut().enumerate() {
                #[allow(clippy::cast_precision_loss, reason = "small test values")]
                let x = (i % w as usize) as f32 / w as f32;
                *v = (x + offset).min(1.0);
            }
        }
        img
    }

    fn net(k: [f32; 3], b: [f32; 3]) -> Net {
        let (p, w) = interp_net(k, b);
        Net::from_memory(Backend::Cpu, &NetOptions::reference(), &p, &w).unwrap()
    }

    #[test]
    fn nearest_upscale_is_exact_with_padding_and_alignment() {
        let n = net([1.0; 3], [0.0; 3]);
        let img = gradient(13, 7);
        for (pad, align) in [(0, 1), (10, 1), (3, 4), (0, 8)] {
            let out = run_tile(&n, &spec(pad, align), &img).unwrap();
            assert_eq!(
                (out.image.width(), out.image.height()),
                (26, 14),
                "pad {pad} align {align}"
            );
            for c in 0..3 {
                for y in 0..14 {
                    for x in 0..26 {
                        assert_eq!(
                            out.image.get(c, y, x).to_bits(),
                            img.get(c, y / 2, x / 2).to_bits(),
                            "c{c} y{y} x{x} pad {pad} align {align}"
                        );
                    }
                }
            }
            assert_eq!(out.stats.clamped, 0);
        }
    }

    #[test]
    fn ranges_and_channel_order_are_applied() {
        // A Byte-range model that also scales channel 0 by 2: in RGB order the red plane doubles.
        let n = net([2.0, 1.0, 1.0], [0.0; 3]);
        let img = gradient(8, 4);
        let mut s = spec(2, 1);
        s.input_range = ValueRange::Byte;
        s.output_range = ValueRange::Byte;
        let out = run_tile(&n, &s, &img).unwrap();
        for y in 0..8 {
            for x in 0..16 {
                let r = img.get(0, y / 2, x / 2);
                assert!((out.image.get(0, y, x) - (2.0 * r).min(1.0)).abs() < 1e-5);
                assert!((out.image.get(1, y, x) - img.get(1, y / 2, x / 2)).abs() < 1e-5);
            }
        }
        assert!(out.stats.clamped > 0 && out.stats.raw_max > 1.0);

        // BGR: the model's channel 0 is blue, so the blue plane doubles instead.
        s.channel_order = ChannelOrder::Bgr;
        let out = run_tile(&n, &s, &img).unwrap();
        let bl = img.get(2, 1, 3);
        assert!((out.image.get(2, 2, 6) - (2.0 * bl).min(1.0)).abs() < 1e-5);
        assert!((out.image.get(0, 2, 6) - img.get(0, 1, 3)).abs() < 1e-5);
    }

    #[test]
    fn wrong_scale_in_the_sidecar_is_caught() {
        let n = net([1.0; 3], [0.0; 3]);
        let mut s = spec(0, 1);
        s.scale = 4;
        assert!(matches!(
            run_tile(&n, &s, &gradient(4, 4)),
            Err(Error::InvalidShape(_))
        ));
    }

    #[test]
    fn unvalidated_specs_are_rejected_not_trusted() {
        let n = net([1.0; 3], [0.0; 3]);
        let img = gradient(4, 4);
        for (what, s) in [
            (
                "align 0",
                ModelSpec {
                    align: 0,
                    ..spec(0, 1)
                },
            ),
            (
                "scale 0",
                ModelSpec {
                    scale: 0,
                    ..spec(0, 1)
                },
            ),
            (
                "huge scale",
                ModelSpec {
                    scale: u32::MAX,
                    ..spec(0, 1)
                },
            ),
            (
                "huge pad",
                ModelSpec {
                    pad: u32::MAX / 2,
                    ..spec(0, 1)
                },
            ),
        ] {
            let err = run_tile(&n, &s, &img).unwrap_err();
            assert!(matches!(err, Error::Spec(_)), "{what}: {err:?}");
        }
    }

    #[test]
    fn non_finite_output_is_an_error() {
        let n = net([f32::INFINITY, 1.0, 1.0], [0.0; 3]);
        let err = run_tile(&n, &spec(0, 1), &gradient(4, 4)).unwrap_err();
        // Every red sample is 0 × ∞ (NaN) or more than 0 × ∞ (∞): all 8 × 8 of them count.
        assert!(
            matches!(err, Error::NonFiniteOutput { count: 64 }),
            "{err:?}"
        );
    }

    /// The output loop as it was before it was made branch-free: a branch per sample,
    /// non-finite samples counted and left out of the statistics.
    fn to_unit_with_branches(
        src: &[f32],
        dst: &mut [f32],
        (scale, offset): (f32, f32),
    ) -> (TileStats, usize) {
        let mut stats = TileStats {
            raw_min: f32::INFINITY,
            raw_max: f32::NEG_INFINITY,
            clamped: 0,
        };
        let mut non_finite = 0;
        for (d, &v) in dst.iter_mut().zip(src) {
            let u = v.mul_add(scale, offset);
            if !u.is_finite() {
                non_finite += 1;
                continue;
            }
            stats.raw_min = stats.raw_min.min(u);
            stats.raw_max = stats.raw_max.max(u);
            if !(0.0..=1.0).contains(&u) {
                stats.clamped += 1;
            }
            *d = u.clamp(0.0, 1.0);
        }
        (stats, non_finite)
    }

    /// Model output samples around and beyond every range's ends, with the awkward ones:
    /// signed zeros, subnormals, values a rounding step outside `0..=1`.
    fn awkward_samples() -> Vec<f32> {
        let mut samples = vec![
            0.0,
            -0.0,
            1.0,
            1.0 + f32::EPSILON,
            1.0 - f32::EPSILON / 2.0,
            -f32::EPSILON,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            255.0,
            255.000_03,
            -1.0,
            -1.000_000_1,
            1e30,
            -1e30,
        ];
        let mut x = 0x9e37_79b9_u32;
        for _ in 0..4096 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            #[allow(clippy::cast_precision_loss, reason = "a test pattern")]
            let unit = x as f32 / u32::MAX as f32;
            samples.push(unit.mul_add(320.0, -40.0));
            samples.push(unit.mul_add(3.0, -1.2));
        }
        samples
    }

    #[test]
    fn the_branch_free_output_loop_gives_what_the_branches_gave() {
        let samples = awkward_samples();
        for range in [ValueRange::Unit, ValueRange::Byte, ValueRange::Signed] {
            let conversion = range.range_to_unit();
            let mut want = vec![f32::NAN; samples.len()];
            let (stats, non_finite) = to_unit_with_branches(&samples, &mut want, conversion);
            assert_eq!(non_finite, 0);
            let mut got = vec![f32::NAN; samples.len()];
            let gathered = to_unit(&samples, &mut got, conversion);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    same_value(*g, *w),
                    "{range:?}: sample {}: {g} {w}",
                    samples[i]
                );
            }
            assert_eq!(
                gathered,
                Gathered {
                    lo: stats.raw_min,
                    hi: stats.raw_max,
                    clamped: stats.clamped,
                    non_finite: false,
                },
                "{range:?}"
            );
            assert!(gathered.clamped > 0, "{range:?}: the samples leave 0..=1");

            // A NaN or an infinity anywhere raises the flag.
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut row = samples.clone();
                row[1000] = bad;
                assert!(
                    to_unit(&row, &mut got, conversion).non_finite,
                    "{range:?} {bad}"
                );
                assert_eq!(to_unit_with_branches(&row, &mut want, conversion).1, 1);
            }
        }
    }

    /// Equal bit for bit, except that a zero may have either sign.
    fn same_value(a: f32, b: f32) -> bool {
        a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0)
    }

    #[test]
    fn plain_arithmetic_gives_what_mul_add_gives() {
        // Every 4099th bit pattern (all signs and exponents) and the awkward samples.
        let values = (0..=u32::MAX)
            .step_by(4099)
            .map(f32::from_bits)
            .chain(awkward_samples())
            .filter(|v| !v.is_nan());
        for v in values {
            for range in [ValueRange::Unit, ValueRange::Byte, ValueRange::Signed] {
                for (scale, offset) in [range.unit_to_range(), range.range_to_unit()] {
                    let (plain, fused) = (v * scale + offset, v.mul_add(scale, offset));
                    assert!(
                        same_value(plain, fused),
                        "{range:?}: {v:e} × {scale} + {offset}: {plain:e} {fused:e}"
                    );
                }
            }
        }
        // The zero that differs: a negative product too small for f32. Fused, it rounds to
        // −0 and stays there; plain, the product is −0 and adding +0 gives +0.
        let tiny = -f32::from_bits(1);
        let to_unit = ValueRange::Byte.range_to_unit();
        assert_eq!(
            tiny.mul_add(to_unit.0, to_unit.1).to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!((tiny * to_unit.0 + to_unit.1).to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn run_tile_into_reuses_any_buffer_and_matches_run_tile() {
        // Gain 2 on red overshoots, so clamping and the statistics are exercised too.
        let n = net([2.0, 1.0, 1.0], [0.0, -0.05, 0.0]);
        let img = gradient(13, 7);
        let len = 26 * 14 * 3;
        for (pad, align, range, order) in [
            (0, 1, ValueRange::Unit, ChannelOrder::Rgb),
            (10, 1, ValueRange::Unit, ChannelOrder::Bgr),
            (3, 4, ValueRange::Byte, ChannelOrder::Rgb),
            (0, 8, ValueRange::Signed, ChannelOrder::Bgr),
        ] {
            let mut s = spec(pad, align);
            (s.input_range, s.output_range, s.channel_order) = (range, range, order);
            let want = run_tile(&n, &s, &img).unwrap();
            let case = format!("pad {pad} align {align} {range:?} {order:?}");
            for mut buf in [
                Vec::new(),
                vec![f32::NAN; len],
                vec![f32::NAN; 2 * len],
                Vec::with_capacity(len),
                {
                    let mut short = vec![f32::NAN; len / 2];
                    short.reserve(len);
                    short
                },
            ] {
                let (reusable, at) = (buf.capacity() >= len, buf.as_ptr());
                let stats = run_tile_into(&n, &s, &img, &mut buf).unwrap();
                assert_eq!(stats, want.stats, "{case}");
                assert_eq!(buf.len(), len, "{case}");
                let same = buf
                    .iter()
                    .zip(want.image.data())
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{case}: differs from run_tile");
                if reusable {
                    assert_eq!(buf.as_ptr(), at, "{case}: the buffer was replaced");
                }
            }
        }
    }

    /// Output of a model on the 4x4 gradient, as a flat vector.
    fn output_of(model: &UpscaleModel) -> Vec<f32> {
        model
            .run_tile(&gradient(4, 4))
            .unwrap()
            .image
            .data()
            .to_vec()
    }

    fn assert_close(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}");
        let max = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max <= 1e-6, "{what}: off by up to {max}");
    }

    /// The bytes [`UpscaleModel::from_files`] verifies are the bytes it loads: each file is read
    /// once, so a file swapped between a check and a load cannot get through.
    #[test]
    fn from_files_reads_each_file_once() {
        let (param, genuine) = interp_net([1.0; 3], [0.0; 3]);
        let (_, swapped) = interp_net([5.0; 3], [0.25; 3]);
        let files = ModelFiles {
            spec: ModelSpec {
                param_sha256: Some(sha256_hex(param.as_bytes())),
                bin_sha256: Some(sha256_hex(&genuine)),
                ..spec(0, 1)
            },
            // Paths that do not exist: any read that bypasses the reader fails the test.
            param_path: PathBuf::from("/nonexistent/kinolift/x.param"),
            bin_path: PathBuf::from("/nonexistent/kinolift/x.bin"),
            weak: None,
        };
        // The genuine bytes on the first read of each file, a swapped file on any later read.
        let mut reads: BTreeMap<PathBuf, u32> = BTreeMap::new();
        let mut read = |path: &Path| {
            let n = reads.entry(path.to_path_buf()).or_default();
            *n += 1;
            Ok(match (path.extension().and_then(|e| e.to_str()), *n) {
                (Some("param"), _) => param.clone().into_bytes(),
                (_, 1) => genuine.clone(),
                _ => swapped.clone(),
            })
        };
        let model = UpscaleModel::from_files_read_by(
            Backend::Cpu,
            &NetOptions::reference(),
            &files,
            true,
            &mut read,
        )
        .unwrap();
        assert_eq!(reads.values().copied().collect::<Vec<_>>(), vec![1, 1]);
        let reference = UpscaleModel::from_memory(
            Backend::Cpu,
            &NetOptions::reference(),
            spec(0, 1),
            &param,
            &genuine,
        )
        .unwrap();
        assert_close(&output_of(&model), &output_of(&reference), "loaded bytes");

        // Bytes that do not match the sidecar are refused, naming the file they came from.
        let mut read_swapped = |path: &Path| {
            Ok(if path.extension().is_some_and(|e| e == "param") {
                param.clone().into_bytes()
            } else {
                swapped.clone()
            })
        };
        let err = UpscaleModel::from_files_read_by(
            Backend::Cpu,
            &NetOptions::reference(),
            &files,
            true,
            &mut read_swapped,
        )
        .unwrap_err();
        assert!(
            matches!(&err, Error::Spec(SpecError::HashMismatch { path, .. }) if path == &files.bin_path),
            "{err:?}"
        );
    }

    /// A model and its weak twin (gain 1, bias 0 and gain 0, bias 0.5) on disk.
    struct Twins {
        dir: PathBuf,
        files: ModelFiles,
        param: String,
        strong: Vec<u8>,
        weak: Vec<u8>,
    }

    impl Twins {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "kinolift-ncnn-denoise-{tag}-{}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let (param, strong) = interp_net([1.0; 3], [0.0; 3]);
            let (_, weak) = interp_net([0.0; 3], [0.5; 3]);
            let base = ModelSpec {
                param: "twins.param".into(),
                param_sha256: Some(sha256_hex(param.as_bytes())),
                ..spec(0, 1)
            };
            let strong_spec = ModelSpec {
                name: "twins".into(),
                bin: "twins.bin".into(),
                bin_sha256: Some(sha256_hex(&strong)),
                denoise: Some(DenoiseSpec {
                    weak: "twins-weak".into(),
                    default_strength: 0.25,
                }),
                ..base.clone()
            };
            let weak_spec = ModelSpec {
                name: "twins-weak".into(),
                bin: "twins-weak.bin".into(),
                bin_sha256: Some(sha256_hex(&weak)),
                ..base
            };
            std::fs::write(dir.join("twins.param"), &param).unwrap();
            std::fs::write(dir.join("twins.bin"), &strong).unwrap();
            std::fs::write(dir.join("twins-weak.bin"), &weak).unwrap();
            for s in [&strong_spec, &weak_spec] {
                std::fs::write(
                    dir.join(format!("{}.json", s.name)),
                    serde_json::to_string(s).unwrap(),
                )
                .unwrap();
            }
            let files = ModelSpec::load(&dir.join("twins.json")).unwrap();
            Self {
                dir,
                files,
                param,
                strong,
                weak,
            }
        }

        fn model(&self, weights: &[u8]) -> UpscaleModel {
            UpscaleModel::from_memory(
                Backend::Cpu,
                &NetOptions::reference(),
                spec(0, 1),
                &self.param,
                weights,
            )
            .unwrap()
        }

        fn denoised(&self, strength: Option<f32>) -> Result<UpscaleModel> {
            UpscaleModel::from_files_denoised(
                Backend::Cpu,
                &NetOptions::reference(),
                &self.files,
                strength,
                true,
            )
        }
    }

    impl Drop for Twins {
        fn drop(&mut self) {
            for f in [
                "twins.param",
                "twins.bin",
                "twins-weak.bin",
                "twins.json",
                "twins-weak.json",
            ] {
                let _ = std::fs::remove_file(self.dir.join(f));
            }
            let _ = std::fs::remove_dir(&self.dir);
        }
    }

    #[test]
    fn denoised_models_blend_the_twins_weights() {
        let twins = Twins::new("blend");
        let input: Vec<f32> = output_of(&twins.model(&twins.strong));
        // Default strength 0.25 from the sidecar: gain 0.25, bias 0.375.
        let model = twins.denoised(None).unwrap();
        assert_eq!(model.denoise_strength(), Some(0.25));
        let expected: Vec<f32> = input.iter().map(|v| v * 0.25 + 0.375).collect();
        assert_close(&output_of(&model), &expected, "strength 0.25");
        // The end points are the two models.
        assert_close(
            &output_of(&twins.denoised(Some(1.0)).unwrap()),
            &input,
            "strength 1",
        );
        assert_close(
            &output_of(&twins.denoised(Some(0.0)).unwrap()),
            &output_of(&twins.model(&twins.weak)),
            "strength 0",
        );
        // Out of range is the caller's mistake.
        let err = twins.denoised(Some(1.5)).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidRequest, "{err:?}");
        // Loading the model as it is ignores the twin.
        let plain =
            UpscaleModel::from_files(Backend::Cpu, &NetOptions::reference(), &twins.files, true)
                .unwrap();
        assert_eq!(plain.denoise_strength(), None);
        assert_close(&output_of(&plain), &input, "plain load");
    }

    /// Weights read once load as often as needed, each time the same network: what the fast
    /// tier rebuilds a lost device from. The bytes checked are the bytes blended and loaded.
    #[test]
    fn weights_read_once_load_again_alike() {
        let twins = Twins::new("weights");
        let weights = ModelWeights::read(&twins.files, Some(0.5), true).unwrap();
        assert_eq!(weights.denoise, Some(0.5));
        assert_eq!(weights.spec, twins.files.spec);
        assert_eq!(
            weights.weights,
            blend_fp32_weights(&twins.param, &twins.strong, &twins.weak, 0.5).unwrap()
        );
        let load = || {
            UpscaleModel::from_weights(Backend::Cpu, &NetOptions::reference(), &weights).unwrap()
        };
        let (first, second) = (load(), load());
        assert_eq!(first.denoise_strength(), Some(0.5));
        assert_eq!(output_of(&first), output_of(&second));
        let direct = twins.denoised(Some(0.5)).unwrap();
        assert_eq!(output_of(&first), output_of(&direct));
        // A model without a twin reads as it is.
        let mut alone = twins.files.clone();
        alone.weak = None;
        alone.spec.denoise = None;
        let plain = ModelWeights::read(&alone, None, true).unwrap();
        assert_eq!((plain.weights, plain.denoise), (twins.strong.clone(), None));
        // A twin whose bytes change between the check of the files and the read fails on the
        // bytes read.
        let mut swapped = |path: &Path| {
            if path.ends_with("twins-weak.bin") {
                Ok(twins.strong.clone())
            } else {
                read_file(path)
            }
        };
        let err = ModelWeights::read_by(&twins.files, Some(0.5), true, &mut swapped).unwrap_err();
        assert!(
            matches!(&err, Error::Spec(SpecError::HashMismatch { path, .. }) if path.ends_with("twins-weak.bin")),
            "{err:?}"
        );
        // Requests are checked before anything is read.
        let mut nothing = |path: &Path| -> Result<Vec<u8>> { panic!("read {}", path.display()) };
        for strength in [Some(1.5), Some(f32::NAN)] {
            let err =
                ModelWeights::read_by(&twins.files, strength, true, &mut nothing).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidRequest, "{err:?}");
        }
        let err = ModelWeights::read_by(&alone, Some(0.5), true, &mut nothing).unwrap_err();
        assert!(
            matches!(err, Error::Dni(DniError::NoTwin { .. })),
            "{err:?}"
        );
    }

    #[test]
    fn denoising_needs_a_twin_and_checks_it() {
        let twins = Twins::new("checks");
        // The twin's weights are verified against its own sidecar.
        std::fs::write(twins.dir.join("twins-weak.bin"), &twins.strong).unwrap();
        let err = twins.denoised(Some(0.5)).unwrap_err();
        assert!(
            matches!(&err, Error::Spec(SpecError::HashMismatch { path, .. }) if path.ends_with("twins-weak.bin")),
            "{err:?}"
        );
        // A model without a twin loads as it is, but cannot be given a strength.
        let mut alone = twins.files.clone();
        alone.weak = None;
        alone.spec.denoise = None;
        let model = UpscaleModel::from_files_denoised(
            Backend::Cpu,
            &NetOptions::reference(),
            &alone,
            None,
            true,
        )
        .unwrap();
        assert_eq!(model.denoise_strength(), None);
        let err = UpscaleModel::from_files_denoised(
            Backend::Cpu,
            &NetOptions::reference(),
            &alone,
            Some(0.5),
            true,
        )
        .unwrap_err();
        assert!(
            matches!(&err, Error::Dni(crate::dni::DniError::NoTwin { model }) if model == "twins"),
            "{err:?}"
        );
        assert_eq!(err.kind(), ErrorKind::InvalidRequest);
    }

    #[test]
    fn rejects_non_rgb_and_unknown_blobs() {
        let n = net([1.0; 3], [0.0; 3]);
        let gray = PlanarImage::zeros(4, 4, 1).unwrap();
        assert!(matches!(
            run_tile(&n, &spec(0, 1), &gray),
            Err(Error::InvalidShape(_))
        ));
        let mut s = spec(0, 1);
        s.output_blob = "out0".into();
        assert!(matches!(
            run_tile(&n, &s, &gradient(4, 4)),
            Err(Error::BlobNotFound { .. })
        ));
    }
}
