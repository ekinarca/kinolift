//! Model specifications: the JSON sidecar next to every ncnn model.
//!
//! An ncnn `.param` file names its blobs but says nothing about scale, value range, channel order
//! or the padding a model needs. A [`ModelSpec`] carries that, loaded from `<model>.json`:
//!
//! ```json
//! {
//!   "schema": 1,
//!   "name": "realesr-animevideov3-x2",
//!   "param": "realesr-animevideov3-x2.param",
//!   "bin": "realesr-animevideov3-x2.bin",
//!   "param_sha256": "b88ff4f0…",
//!   "bin_sha256": "548a36f9…",
//!   "scale": 2,
//!   "input_blob": "data",
//!   "output_blob": "output",
//!   "channel_order": "rgb",
//!   "input_range": "unit",
//!   "output_range": "unit",
//!   "align": 1,
//!   "pad": 10
//! }
//! ```
//!
//! The Real-ESRGAN sidecars in `tools/models/ncnn-dev/` were written from the `.param` files
//! themselves (every official Real-ESRGAN ncnn model uses `data` → `output`) and from
//! Real-ESRGAN-ncnn-vulkan's preprocessing (RGB scaled by 1/255, reflect prepadding of 10).
//!
//! A model can name a weak-denoise twin with the same network and weight layout, whose weights
//! blend with its own to give a denoise strength between the two (Real-ESRGAN's deep network
//! interpolation, see [`crate::dni`]):
//!
//! ```json
//! "denoise": { "weak": "realesr-general-wdn-x4v3", "default": 0.5 }
//! ```
//!
//! `weak` is the twin's model name; its sidecar `<weak>.json` must sit next to this one and
//! describe the same `.param` (same `param_sha256`) with the same scale, blobs, layout and
//! padding. `default` is the strength in `0..=1` to use when the user picks none (1 = this
//! model, 0 = the twin). [`ModelSpec::load`] resolves the twin into [`ModelFiles::weak`].

use std::io::Read as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

/// The sidecar schema version this crate reads.
pub const SCHEMA_VERSION: u32 = 1;

/// Order of the three colour planes the model expects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelOrder {
    /// Red, green, blue (Real-ESRGAN, `RealCUGAN`).
    #[default]
    Rgb,
    /// Blue, green, red (models converted from OpenCV-based pipelines).
    Bgr,
}

/// Numeric range of a model's samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValueRange {
    /// `0.0..=1.0`.
    #[default]
    Unit,
    /// `0.0..=255.0`.
    Byte,
    /// `-1.0..=1.0`.
    Signed,
}

impl ValueRange {
    /// `(scale, offset)` mapping a unit sample `u` into this range as `u * scale + offset`.
    pub fn unit_to_range(self) -> (f32, f32) {
        match self {
            Self::Unit => (1.0, 0.0),
            Self::Byte => (255.0, 0.0),
            Self::Signed => (2.0, -1.0),
        }
    }

    /// `(scale, offset)` mapping a sample in this range back to unit as `v * scale + offset`.
    pub fn range_to_unit(self) -> (f32, f32) {
        match self {
            Self::Unit => (1.0, 0.0),
            Self::Byte => (1.0 / 255.0, 0.0),
            Self::Signed => (0.5, 0.5),
        }
    }
}

/// Why a spec is unusable.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SpecError {
    /// The sidecar could not be read.
    #[error("cannot read {}: {source}", .path.display())]
    Io {
        /// The file.
        path: PathBuf,
        /// The cause.
        #[source]
        source: std::io::Error,
    },
    /// The sidecar is not valid JSON for this schema.
    #[error("invalid model sidecar: {0}")]
    Json(#[from] serde_json::Error),
    /// A field is out of range.
    #[error("invalid model sidecar field {field}: {reason}")]
    Invalid {
        /// The field.
        field: &'static str,
        /// What is wrong.
        reason: String,
    },
    /// A model file does not have the hash the sidecar records.
    #[error("{} has SHA-256 {actual}, the sidecar expects {expected}", .path.display())]
    HashMismatch {
        /// The file.
        path: PathBuf,
        /// Recorded hash.
        expected: String,
        /// Computed hash.
        actual: String,
    },
}

/// Everything needed to run an image-to-image ncnn model on a tile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    /// Sidecar schema version; must be [`SCHEMA_VERSION`].
    pub schema: u32,
    /// Model name, e.g. `realesr-animevideov3-x2`.
    pub name: String,
    /// `.param` file, relative to the sidecar.
    pub param: String,
    /// `.bin` file, relative to the sidecar.
    pub bin: String,
    /// Expected SHA-256 of the `.param` file (lowercase hex), if recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param_sha256: Option<String>,
    /// Expected SHA-256 of the `.bin` file (lowercase hex), if recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bin_sha256: Option<String>,
    /// Integer upscale factor: output is `(w·scale) × (h·scale)`.
    pub scale: u32,
    /// Input blob name.
    pub input_blob: String,
    /// Output blob name.
    pub output_blob: String,
    /// Colour plane order the model expects.
    #[serde(default)]
    pub channel_order: ChannelOrder,
    /// Range the model expects its input in.
    #[serde(default)]
    pub input_range: ValueRange,
    /// Range the model produces.
    #[serde(default)]
    pub output_range: ValueRange,
    /// Input width and height must be multiples of this (e.g. 2 or 4 for pixel-unshuffle models);
    /// the tile is reflect-padded up to it and the result cropped.
    #[serde(default = "one")]
    pub align: u32,
    /// Reflect padding added on every side of a tile before inference and cropped afterwards, so
    /// border pixels see context (Real-ESRGAN-ncnn-vulkan's `prepadding`).
    #[serde(default)]
    pub pad: u32,
    /// Real pixels a tile needs on every side to come out as it would in a whole frame: about the
    /// model's effective receptive radius, measured. Tiled executors read this much of the
    /// surrounding frame around each tile; absent (or below `pad`) means `pad`. See
    /// [`ModelSpec::context`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<u32>,
    /// A weak-denoise twin to blend with (see the module docs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denoise: Option<DenoiseSpec>,
    /// SPDX licence of the weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// Where the weights came from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Free-form notes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

const fn one() -> u32 {
    1
}

/// The `denoise` field of a sidecar: a weak-denoise twin and the default blend strength.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DenoiseSpec {
    /// The twin's model name; its sidecar is `<weak>.json` in the same directory.
    pub weak: String,
    /// Denoise strength used when none is requested, `0..=1`: 1 is this model's own weights, 0
    /// the twin's.
    #[serde(rename = "default")]
    pub default_strength: f32,
}

// Strengths compare by bit pattern, which makes equality total (validated specs hold no NaN).
impl PartialEq for DenoiseSpec {
    fn eq(&self, other: &Self) -> bool {
        self.weak == other.weak
            && self.default_strength.to_bits() == other.default_strength.to_bits()
    }
}

impl Eq for DenoiseSpec {}

/// A spec together with the directory its relative paths resolve against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFiles {
    /// The parsed spec.
    pub spec: ModelSpec,
    /// Absolute or caller-relative path of the `.param` file.
    pub param_path: PathBuf,
    /// Path of the `.bin` file.
    pub bin_path: PathBuf,
    /// The weak-denoise twin named by `spec.denoise`, resolved and checked against this spec.
    pub weak: Option<WeakTwin>,
}

/// A model's weak-denoise twin, as [`ModelSpec::load`] resolved it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeakTwin {
    /// The twin's sidecar.
    pub sidecar: PathBuf,
    /// The twin's parsed spec.
    pub spec: ModelSpec,
    /// Path of the twin's `.bin` file (its `.param` is the same as the model's).
    pub bin_path: PathBuf,
}

impl ModelSpec {
    /// Parse and validate a sidecar.
    ///
    /// # Errors
    ///
    /// [`SpecError::Json`] or [`SpecError::Invalid`].
    pub fn from_json(text: &str) -> Result<Self, SpecError> {
        let spec: Self = serde_json::from_str(text)?;
        spec.validate()?;
        Ok(spec)
    }

    /// Check every field's range.
    ///
    /// # Errors
    ///
    /// [`SpecError::Invalid`] naming the first bad field.
    pub fn validate(&self) -> Result<(), SpecError> {
        let invalid = |field, reason: &str| {
            Err(SpecError::Invalid {
                field,
                reason: reason.to_string(),
            })
        };
        if self.schema != SCHEMA_VERSION {
            return invalid(
                "schema",
                &format!(
                    "version {} is not supported (expected {SCHEMA_VERSION})",
                    self.schema
                ),
            );
        }
        if !(1..=16).contains(&self.scale) {
            return invalid("scale", "must be 1..=16");
        }
        if !(1..=64).contains(&self.align) {
            return invalid("align", "must be 1..=64");
        }
        if self.pad > 256 {
            return invalid("pad", "must be at most 256");
        }
        if self.context.is_some_and(|c| c > 512) {
            return invalid("context", "must be at most 512");
        }
        if let Some(d) = &self.denoise {
            if !is_model_name(&d.weak) {
                return invalid(
                    "denoise",
                    "weak must be a model name ([A-Za-z0-9._-], starting with a letter or digit, at most 128 characters)",
                );
            }
            if d.weak == self.name {
                return invalid("denoise", "weak must name another model");
            }
            if !(0.0..=1.0).contains(&d.default_strength) {
                return invalid("denoise", "default must be a number from 0 to 1");
            }
        }
        for (field, name) in [
            ("input_blob", &self.input_blob),
            ("output_blob", &self.output_blob),
            ("name", &self.name),
        ] {
            if name.is_empty() || name.len() > 255 || name.contains('\0') {
                return invalid(field, "must be 1..=255 bytes without NUL");
            }
        }
        for (field, file) in [("param", &self.param), ("bin", &self.bin)] {
            let p = Path::new(file);
            let plain = p.components().count() == 1
                && matches!(p.components().next(), Some(std::path::Component::Normal(_)));
            if !plain {
                return invalid(
                    field,
                    "must be a plain file name next to the sidecar (no directories)",
                );
            }
        }
        for (field, hash) in [
            ("param_sha256", &self.param_sha256),
            ("bin_sha256", &self.bin_sha256),
        ] {
            if let Some(h) = hash
                && (h.len() != 64
                    || !h
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
            {
                return invalid(field, "must be 64 lowercase hex digits");
            }
        }
        Ok(())
    }

    /// Load `<dir>/<name>.json` and resolve its file paths, and those of its weak-denoise twin
    /// if it names one.
    ///
    /// # Errors
    ///
    /// [`SpecError::Io`], [`SpecError::Json`] or [`SpecError::Invalid`], for this sidecar or the
    /// twin's; [`SpecError::Invalid`] (field `denoise`) if the twin does not match this model.
    pub fn load(sidecar: &Path) -> Result<ModelFiles, SpecError> {
        let spec = Self::read_sidecar(sidecar)?;
        let dir = sidecar.parent().unwrap_or_else(|| Path::new(""));
        let weak = match &spec.denoise {
            None => None,
            Some(denoise) => {
                let twin_sidecar = dir.join(format!("{}.json", denoise.weak));
                let twin = Self::read_sidecar(&twin_sidecar)?;
                spec.check_twin(&twin)?;
                Some(WeakTwin {
                    bin_path: dir.join(&twin.bin),
                    sidecar: twin_sidecar,
                    spec: twin,
                })
            }
        };
        Ok(ModelFiles {
            param_path: dir.join(&spec.param),
            bin_path: dir.join(&spec.bin),
            spec,
            weak,
        })
    }

    fn read_sidecar(path: &Path) -> Result<Self, SpecError> {
        let text = std::fs::read_to_string(path).map_err(|source| SpecError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_json(&text)
    }

    /// Check that `twin` can be the weak-denoise twin this spec names: one network, one weight
    /// layout, one way of running it.
    fn check_twin(&self, twin: &Self) -> Result<(), SpecError> {
        let invalid = |reason: String| {
            Err(SpecError::Invalid {
                field: "denoise",
                reason,
            })
        };
        let name = self.denoise.as_ref().map_or("", |d| d.weak.as_str());
        if twin.name != name {
            return invalid(format!(
                "the sidecar of weak twin {name} names its model {}",
                twin.name
            ));
        }
        if twin.denoise.is_some() {
            return invalid(format!(
                "weak twin {name} names a twin of its own; only one level is allowed"
            ));
        }
        match (&self.param_sha256, &twin.param_sha256) {
            (Some(a), Some(b)) if a == b => {}
            (Some(_), Some(_)) => {
                return invalid(format!(
                    "weak twin {name} has a different network description (param_sha256)"
                ));
            }
            _ => {
                return invalid(format!(
                    "{} and weak twin {name} must both record param_sha256, so their networks can be checked to be the same",
                    self.name
                ));
            }
        }
        let same = self.scale == twin.scale
            && self.input_blob == twin.input_blob
            && self.output_blob == twin.output_blob
            && self.channel_order == twin.channel_order
            && self.input_range == twin.input_range
            && self.output_range == twin.output_range
            && self.align == twin.align
            && self.pad == twin.pad
            && self.context() == twin.context();
        if !same {
            return invalid(format!(
                "weak twin {name} differs in scale, blobs, channel order, value ranges, align, pad or context"
            ));
        }
        Ok(())
    }

    /// The sidecar path for a `.param` file: `foo.param` → `foo.json`.
    pub fn sidecar_for(param: &Path) -> PathBuf {
        param.with_extension("json")
    }

    /// Output size for an input of `width × height`.
    pub fn output_size(&self, width: u32, height: u32) -> (u32, u32) {
        (
            width.saturating_mul(self.scale),
            height.saturating_mul(self.scale),
        )
    }

    /// Real frame pixels a tile should see on every side: `context`, never less than `pad`.
    pub fn context(&self) -> u32 {
        self.context.unwrap_or(self.pad).max(self.pad)
    }

    /// Padding `(top, bottom, left, right)` applied to a `width × height` tile: `pad` on every
    /// side plus whatever extra on the bottom/right makes both sides multiples of `align`.
    ///
    /// Defined for every spec, validated or not: `align` 0 counts as 1, and a side that would
    /// exceed `u32::MAX` saturates ([`ModelSpec::validate`] rejects such specs).
    pub fn padding_for(&self, width: u32, height: u32) -> (u32, u32, u32, u32) {
        let align = u64::from(self.align.max(1));
        let pad = u64::from(self.pad);
        // u64 cannot overflow here: every term is below 2^33 + 2^32.
        let side = |len: u32| {
            let padded = u64::from(len) + 2 * pad;
            let extra = padded.next_multiple_of(align) - padded;
            u32::try_from(pad + extra).unwrap_or(u32::MAX)
        };
        (self.pad, side(height), self.pad, side(width))
    }
}

/// A model name as sidecars use it (also a file stem): `[A-Za-z0-9][A-Za-z0-9._-]{0,127}`.
fn is_model_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes.next().is_some_and(|b| b.is_ascii_alphanumeric())
        && name.len() <= 128
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Fail unless `bytes` (the content of `path`) has the `expected` SHA-256; no expectation passes.
fn check_hash(path: &Path, expected: Option<&String>, bytes: &[u8]) -> Result<(), SpecError> {
    let Some(expected) = expected else {
        return Ok(());
    };
    let actual = sha256_hex(bytes);
    if &actual == expected {
        Ok(())
    } else {
        Err(SpecError::HashMismatch {
            path: path.to_path_buf(),
            expected: expected.clone(),
            actual,
        })
    }
}

impl ModelFiles {
    /// Verify both files against the recorded hashes (files without a recorded hash pass), and
    /// the weak twin's `.bin` against its sidecar. Reads the files; to verify bytes that are
    /// about to be loaded, use [`ModelFiles::verify_contents`] on those very bytes instead.
    ///
    /// # Errors
    ///
    /// [`SpecError::Io`] or [`SpecError::HashMismatch`].
    pub fn verify(&self) -> Result<(), SpecError> {
        let mut checks = vec![
            (&self.param_path, &self.spec.param_sha256),
            (&self.bin_path, &self.spec.bin_sha256),
        ];
        if let Some(weak) = &self.weak {
            checks.push((&weak.bin_path, &weak.spec.bin_sha256));
        }
        for (path, expected) in checks {
            if let Some(expected) = expected {
                let actual = sha256_file(path)?;
                if &actual != expected {
                    return Err(SpecError::HashMismatch {
                        path: path.clone(),
                        expected: expected.clone(),
                        actual,
                    });
                }
            }
        }
        Ok(())
    }

    /// Verify the contents of the `.param` and `.bin` files, already read into memory, against
    /// the recorded hashes. Hashing the bytes that are then loaded leaves no window in which the
    /// files could change between the check and the load.
    ///
    /// # Errors
    ///
    /// [`SpecError::HashMismatch`] naming the file the bytes came from.
    pub fn verify_contents(&self, param: &[u8], bin: &[u8]) -> Result<(), SpecError> {
        check_hash(&self.param_path, self.spec.param_sha256.as_ref(), param)?;
        check_hash(&self.bin_path, self.spec.bin_sha256.as_ref(), bin)
    }
}

impl WeakTwin {
    /// Verify the twin's `.bin`, already read into memory, against its sidecar's hash.
    ///
    /// # Errors
    ///
    /// [`SpecError::HashMismatch`].
    pub fn verify_bin(&self, bin: &[u8]) -> Result<(), SpecError> {
        check_hash(&self.bin_path, self.spec.bin_sha256.as_ref(), bin)
    }
}

/// SHA-256 of a byte string as lowercase hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn hex(digest: &[u8]) -> String {
    use std::fmt::Write as _;
    digest
        .iter()
        .fold(String::with_capacity(2 * digest.len()), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

/// SHA-256 of a file as lowercase hex, streamed.
///
/// # Errors
///
/// [`SpecError::Io`].
pub fn sha256_file(path: &Path) -> Result<String, SpecError> {
    let io = |source| SpecError::Io {
        path: path.to_path_buf(),
        source,
    };
    let mut file = std::fs::File::open(path).map_err(io)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = file.read(&mut buf).map_err(io)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const X2: &str = r#"{
      "schema": 1, "name": "realesr-animevideov3-x2",
      "param": "realesr-animevideov3-x2.param", "bin": "realesr-animevideov3-x2.bin",
      "param_sha256": "b88ff4f00ebf019a7fdac17fdd45a7fd3665d37509efc5baf2e4da2e24420a04",
      "scale": 2, "input_blob": "data", "output_blob": "output",
      "channel_order": "rgb", "input_range": "unit", "output_range": "unit", "align": 1, "pad": 10,
      "context": 18
    }"#;

    #[test]
    fn parses_the_dev_sidecar_shape() {
        let s = ModelSpec::from_json(X2).unwrap();
        assert_eq!(
            (
                s.scale,
                s.input_blob.as_str(),
                s.output_blob.as_str(),
                s.pad
            ),
            (2, "data", "output", 10)
        );
        assert_eq!(s.output_size(128, 96), (256, 192));
        assert_eq!(s.padding_for(128, 96), (10, 10, 10, 10));
        // Round trip.
        let back = ModelSpec::from_json(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back, s);
    }

    #[test]
    fn context_defaults_to_the_padding() {
        let s = ModelSpec::from_json(X2).unwrap();
        assert_eq!(s.context(), 18);
        let without = ModelSpec::from_json(&X2.replace(",\n      \"context\": 18", "")).unwrap();
        assert_eq!((without.context, without.context()), (None, 10));
        let below = ModelSpec::from_json(&X2.replace("\"context\": 18", "\"context\": 4")).unwrap();
        assert_eq!(
            below.context(),
            10,
            "never less than the model's own padding"
        );
    }

    #[test]
    fn checked_in_sidecars_are_valid() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/models/ncnn-dev");
        let mut n = 0;
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "json") {
                let files = ModelSpec::load(&path).unwrap();
                assert_eq!(files.spec.input_blob, "data", "{}", path.display());
                assert_eq!(files.spec.output_blob, "output", "{}", path.display());
                assert!(files.spec.bin_sha256.is_some() && files.spec.param_sha256.is_some());
                assert!(
                    files.spec.context.is_some(),
                    "{}: record the measured context",
                    path.display()
                );
                n += 1;
            }
        }
        assert_eq!(n, 5, "five dev models");
    }

    #[test]
    fn rejects_bad_fields() {
        let bad = |from: &str, to: &str| ModelSpec::from_json(&X2.replace(from, to)).unwrap_err();
        assert!(matches!(
            bad("\"scale\": 2", "\"scale\": 0"),
            SpecError::Invalid { field: "scale", .. }
        ));
        assert!(matches!(
            bad("\"schema\": 1", "\"schema\": 2"),
            SpecError::Invalid {
                field: "schema",
                ..
            }
        ));
        assert!(matches!(
            bad("\"align\": 1", "\"align\": 0"),
            SpecError::Invalid { field: "align", .. }
        ));
        assert!(matches!(
            bad("\"pad\": 10", "\"pad\": 1000"),
            SpecError::Invalid { field: "pad", .. }
        ));
        assert!(matches!(
            bad("\"context\": 18", "\"context\": 513"),
            SpecError::Invalid {
                field: "context",
                ..
            }
        ));
        assert!(matches!(
            bad("\"input_blob\": \"data\"", "\"input_blob\": \"\""),
            SpecError::Invalid {
                field: "input_blob",
                ..
            }
        ));
        assert!(matches!(
            bad("realesr-animevideov3-x2.bin", "../x.bin"),
            SpecError::Invalid { field: "bin", .. }
        ));
        assert!(matches!(
            bad("b88ff4f0", "B88FF4F0"),
            SpecError::Invalid {
                field: "param_sha256",
                ..
            }
        ));
        assert!(matches!(
            bad("\"pad\": 10", "\"pad\": 10, \"surprise\": 1"),
            SpecError::Json(_)
        ));
        assert!(matches!(
            bad("\"channel_order\": \"rgb\"", "\"channel_order\": \"rbg\""),
            SpecError::Json(_)
        ));
    }

    #[test]
    fn ranges_invert() {
        for r in [ValueRange::Unit, ValueRange::Byte, ValueRange::Signed] {
            let (a, b) = r.unit_to_range();
            let (c, d) = r.range_to_unit();
            for u in [0.0f32, 0.25, 1.0] {
                assert!(((u * a + b) * c + d - u).abs() < 1e-6, "{r:?}");
            }
        }
    }

    #[test]
    fn hashes_files() {
        let dir = std::env::temp_dir().join(format!("kinolift-ncnn-spec-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("abc.txt");
        std::fs::write(&f, b"abc").unwrap();
        // FIPS 180-2 test vector.
        assert_eq!(
            sha256_file(&f).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        std::fs::remove_file(&f).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    fn with_denoise(denoise: &str) -> String {
        X2.replace(
            "\"context\": 18",
            &format!("\"context\": 18, \"denoise\": {denoise}"),
        )
    }

    #[test]
    fn denoise_field_is_parsed_and_validated() {
        let s = ModelSpec::from_json(&with_denoise(
            r#"{"weak": "realesr-animevideov3-wdn-x2", "default": 0.5}"#,
        ))
        .unwrap();
        assert_eq!(
            s.denoise,
            Some(DenoiseSpec {
                weak: "realesr-animevideov3-wdn-x2".into(),
                default_strength: 0.5
            })
        );
        let back = ModelSpec::from_json(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back, s);
        assert!(
            serde_json::to_string(&s)
                .unwrap()
                .contains(r#""denoise":{"weak":"realesr-animevideov3-wdn-x2","default":0.5}"#)
        );
        for bad in [
            r#"{"weak": "../twin", "default": 0.5}"#,
            r#"{"weak": "", "default": 0.5}"#,
            r#"{"weak": ".hidden", "default": 0.5}"#,
            r#"{"weak": "realesr-animevideov3-x2", "default": 0.5}"#,
            r#"{"weak": "twin", "default": 1.5}"#,
            r#"{"weak": "twin", "default": -0.25}"#,
        ] {
            assert!(
                matches!(
                    ModelSpec::from_json(&with_denoise(bad)),
                    Err(SpecError::Invalid {
                        field: "denoise",
                        ..
                    })
                ),
                "{bad}"
            );
        }
        for bad in [
            r#"{"weak": "twin"}"#,
            r#"{"weak": "twin", "default": 0.5, "strength": 1}"#,
        ] {
            assert!(
                matches!(
                    ModelSpec::from_json(&with_denoise(bad)),
                    Err(SpecError::Json(_))
                ),
                "{bad}"
            );
        }
        let nan = ModelSpec {
            denoise: Some(DenoiseSpec {
                weak: "twin".into(),
                default_strength: f32::NAN,
            }),
            ..ModelSpec::from_json(X2).unwrap()
        };
        assert!(nan.validate().is_err());
    }

    /// One change to a twin's sidecar, for the rejection cases.
    type Edit = fn(&mut serde_json::Value);

    /// A model and its weak twin in a temporary directory; `twin` edits the twin's sidecar.
    fn twin_dir(tag: &str, twin: impl FnOnce(&mut serde_json::Value)) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("kinolift-ncnn-twin-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let strong: serde_json::Value = serde_json::from_str(&with_denoise(
            r#"{"weak": "realesr-animevideov3-wdn-x2", "default": 0.25}"#,
        ))
        .unwrap();
        let mut weak: serde_json::Value = serde_json::from_str(X2).unwrap();
        weak["name"] = "realesr-animevideov3-wdn-x2".into();
        weak["bin"] = "realesr-animevideov3-wdn-x2.bin".into();
        twin(&mut weak);
        std::fs::write(dir.join("strong.json"), strong.to_string()).unwrap();
        std::fs::write(
            dir.join("realesr-animevideov3-wdn-x2.json"),
            weak.to_string(),
        )
        .unwrap();
        dir
    }

    /// Remove the two sidecars [`twin_dir`] wrote (if still there) and its now empty directory.
    fn clean_twin_dir(dir: &Path) {
        for f in ["strong.json", "realesr-animevideov3-wdn-x2.json"] {
            let _ = std::fs::remove_file(dir.join(f));
        }
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn weak_twins_are_resolved_and_checked() {
        let dir = twin_dir("ok", |_| {});
        let files = ModelSpec::load(&dir.join("strong.json")).unwrap();
        let weak = files.weak.clone().expect("twin resolved");
        assert_eq!(weak.spec.name, "realesr-animevideov3-wdn-x2");
        assert_eq!(weak.sidecar, dir.join("realesr-animevideov3-wdn-x2.json"));
        assert_eq!(weak.bin_path, dir.join("realesr-animevideov3-wdn-x2.bin"));
        // Loading the twin itself works too, without a twin of its own.
        let twin = ModelSpec::load(&weak.sidecar).unwrap();
        assert!(twin.weak.is_none());
        clean_twin_dir(&dir);

        let rejected = |tag: &str, edit: Edit| {
            let dir = twin_dir(tag, edit);
            let err = ModelSpec::load(&dir.join("strong.json")).unwrap_err();
            clean_twin_dir(&dir);
            err
        };
        let edits: [(&str, Edit); 8] = [
            ("param", |w| w["param_sha256"] = "0".repeat(64).into()),
            ("nohash", |w| {
                w.as_object_mut().unwrap().remove("param_sha256");
            }),
            ("pad", |w| w["pad"] = 12.into()),
            ("context", |w| w["context"] = 20.into()),
            ("scale", |w| w["scale"] = 4.into()),
            ("blob", |w| w["output_blob"] = "out".into()),
            ("name", |w| w["name"] = "someone-else".into()),
            ("chain", |w| {
                w["denoise"] = serde_json::json!({"weak": "strong", "default": 0.5});
            }),
        ];
        for (tag, edit) in edits {
            assert!(
                matches!(
                    rejected(tag, edit),
                    SpecError::Invalid {
                        field: "denoise",
                        ..
                    }
                ),
                "{tag}"
            );
        }
        // A twin sidecar that is missing is an I/O error naming it.
        let dir = twin_dir("missing", |_| {});
        std::fs::remove_file(dir.join("realesr-animevideov3-wdn-x2.json")).unwrap();
        let err = ModelSpec::load(&dir.join("strong.json")).unwrap_err();
        assert!(
            matches!(&err, SpecError::Io { path, .. } if path.ends_with("realesr-animevideov3-wdn-x2.json")),
            "{err:?}"
        );
        clean_twin_dir(&dir);
    }

    #[test]
    fn padding_is_defined_for_any_spec() {
        let base = ModelSpec::from_json(X2).unwrap();
        // align 0 (rejected by validate) acts as 1 instead of dividing by zero.
        let spec = ModelSpec {
            align: 0,
            pad: 3,
            ..base.clone()
        };
        assert_eq!(spec.padding_for(10, 7), (3, 3, 3, 3));
        // Sides that would pass u32::MAX saturate instead of overflowing.
        let spec = ModelSpec {
            align: 64,
            pad: u32::MAX,
            ..base
        };
        assert_eq!(
            spec.padding_for(u32::MAX, 1),
            (u32::MAX, u32::MAX, u32::MAX, u32::MAX)
        );
    }

    #[test]
    fn contents_are_verified_in_memory() {
        // FIPS 180-2 test vector: SHA-256("abc").
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".to_string();
        assert_eq!(sha256_hex(b"abc"), abc);
        let files = ModelFiles {
            spec: ModelSpec {
                param_sha256: Some(abc.clone()),
                bin_sha256: Some(abc),
                ..ModelSpec::from_json(X2).unwrap()
            },
            param_path: PathBuf::from("m.param"),
            bin_path: PathBuf::from("m.bin"),
            weak: None,
        };
        files.verify_contents(b"abc", b"abc").unwrap();
        for (param, bin, bad) in [
            (&b"abd"[..], &b"abc"[..], "m.param"),
            (b"abc", b"ab", "m.bin"),
        ] {
            let err = files.verify_contents(param, bin).unwrap_err();
            assert!(
                matches!(&err, SpecError::HashMismatch { path, .. } if path == Path::new(bad)),
                "{err:?}"
            );
        }
    }

    proptest! {
        #[test]
        fn padding_aligns(w in 1u32..2000, h in 1u32..2000, align in 1u32..=64, pad in 0u32..=32) {
            let spec = ModelSpec { align, pad, ..ModelSpec::from_json(X2).unwrap() };
            let (t, b, l, r) = spec.padding_for(w, h);
            prop_assert_eq!((t, l), (pad, pad));
            prop_assert_eq!((w + l + r) % align, 0);
            prop_assert_eq!((h + t + b) % align, 0);
            prop_assert!(r - pad < align && b - pad < align);
        }
    }
}
