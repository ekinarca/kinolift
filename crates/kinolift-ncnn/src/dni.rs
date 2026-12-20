//! Deep network interpolation: blending the weights of two models that share one network.
//!
//! Real-ESRGAN's `realesr-general-x4v3` removes noise strongly; its twin
//! `realesr-general-wdn-x4v3` ("weak denoise") was trained on the same network to keep more
//! grain. Real-ESRGAN's `-dn` option interpolates every weight between the two
//! (`strength * strong + (1 - strength) * weak`), which gives a continuous denoise strength from
//! one pair of files. [`blend_fp32_weights`] does the same on the converted ncnn `.bin` files,
//! guided by the shared `.param` description, so the result loads like any other model.
//!
//! The `.bin` format has no index: it is the concatenation of what each layer's `load_model`
//! reads, in layer order. [`blend_fp32_weights`] therefore walks the description and accepts
//! only layers whose reads it knows exactly:
//!
//! | Layer | Reads |
//! |---|---|
//! | `Convolution` | a 4-byte storage tag, which must be 0 (plain fp32), then `6=` (`weight_data_size`) floats; then `0=` (`num_output`) bias floats if `5=` (`bias_term`) is set |
//! | `PReLU` | `0=` (`num_slope`) floats |
//! | `Input`, `Split`, `PixelShuffle`, `Interp`, `BinaryOp`, `ReLU`, `Sigmoid`, `TanH`, `Clip`, `Concat`, `Crop`, `Noop`, `Eltwise`, `Reshape`, `Permute`, `Flatten`, `Slice`, `Dropout` | nothing |
//!
//! Anything else (another layer type, fp16 or quantised weights, int8 convolutions, dynamic
//! weights) is refused rather than guessed at, and so is a pair of files whose size differs from
//! what the description implies. Storage tags are copied unchanged; only the floats are blended.

use std::collections::BTreeMap;

use crate::error::{ErrorKind, Result};

/// ncnn's storage tag for fp16 weights (`0x01306B47`).
const FP16_TAG: u32 = 0x0130_6B47;

/// Layer types that read nothing from the weight file (checked against ncnn 20261020: none of
/// them implements `load_model`).
const WEIGHTLESS: &[&str] = &[
    "Input",
    "Split",
    "PixelShuffle",
    "Interp",
    "BinaryOp",
    "ReLU",
    "Sigmoid",
    "TanH",
    "Clip",
    "Concat",
    "Crop",
    "Noop",
    "Eltwise",
    "Reshape",
    "Permute",
    "Flatten",
    "Slice",
    "Dropout",
];

/// Why two weight files cannot be blended.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum DniError {
    /// The blend strength is not a number from 0 to 1.
    #[error("denoise strength {0} is not a number from 0 to 1")]
    Strength(f32),
    /// A denoise strength was requested for a model whose sidecar names no weak-denoise twin.
    #[error(
        "model {model} has no weak-denoise twin (no \"denoise\" field in its sidecar), so its denoise strength cannot be set"
    )]
    NoTwin {
        /// The model's name.
        model: String,
    },
    /// The two weight files differ in length.
    #[error("the two weight files differ in length ({strong} and {weak} bytes)")]
    LengthMismatch {
        /// Length of the strong model's file.
        strong: usize,
        /// Length of the weak model's file.
        weak: usize,
    },
    /// A weight file is not a whole number of 4-byte words.
    #[error("a weight file of {len} bytes is not a whole number of 4-byte words")]
    Unaligned {
        /// The file's length.
        len: usize,
    },
    /// The network description cannot be read.
    #[error("the network description cannot be read: {0}")]
    Param(String),
    /// A layer whose weights cannot be blended.
    #[error(
        "layer {name} has type {kind}, whose weights cannot be blended (supported: Convolution, PReLU and layers without weights)"
    )]
    UnsupportedLayer {
        /// The layer type.
        kind: String,
        /// The layer name.
        name: String,
    },
    /// A convolution stores fp16 weights.
    #[error(
        "layer {layer} stores fp16 weights; blending needs a model converted with fp32 weights"
    )]
    Fp16Weights {
        /// The layer name.
        layer: String,
    },
    /// A convolution stores its weights in a format other than plain fp32.
    #[error(
        "layer {layer} stores its weights with storage tag {tag:#010x}; blending needs plain fp32 weights (tag 0)"
    )]
    UnsupportedStorage {
        /// The layer name.
        layer: String,
        /// The tag found.
        tag: u32,
    },
    /// The files are not as long as the description says.
    #[error("the network description implies {expected} bytes of weights, the files hold {actual}")]
    SizeMismatch {
        /// Bytes the description implies.
        expected: u64,
        /// Bytes in each file.
        actual: usize,
    },
}

impl DniError {
    /// The broad category: a strength out of range, or one for a model without a twin, is the
    /// caller's request; everything else is the model's files.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Strength(_) | Self::NoTwin { .. } => ErrorKind::InvalidRequest,
            _ => ErrorKind::BadModel,
        }
    }
}

/// One piece of a weight file, in file order.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Segment {
    /// A 4-byte storage tag in front of the named layer's weights.
    Tag(String),
    /// This many fp32 values.
    Floats(u64),
}

/// Blend two fp32 ncnn weight files of the network `param` describes:
/// `strength * strong + (1 - strength) * weak` for every weight, storage tags copied.
///
/// `strength` 1 returns `strong` and 0 returns `weak`, byte for byte; the files are still checked
/// against the description first, so every strength accepts and rejects the same files.
/// Each blended value is computed as `(s * a) + (t * b)` in fp32, with `s = strength` and `t` the
/// fp32 value nearest `1 - strength`, two separately rounded products and one rounded sum (no
/// fused multiply-add), so the output is the same on every platform.
///
/// # Errors
///
/// [`crate::Error::Dni`] with [`DniError::Strength`] for a strength outside `0..=1` or not a
/// number, and the other [`DniError`] variants when the files do not fit the description (see the
/// module documentation for what is supported).
pub fn blend_fp32_weights(
    param: &str,
    strong: &[u8],
    weak: &[u8],
    strength: f32,
) -> Result<Vec<u8>> {
    if !(0.0..=1.0).contains(&strength) {
        return Err(DniError::Strength(strength).into());
    }
    if strong.len() != weak.len() {
        return Err(DniError::LengthMismatch {
            strong: strong.len(),
            weak: weak.len(),
        }
        .into());
    }
    if !strong.len().is_multiple_of(4) {
        return Err(DniError::Unaligned { len: strong.len() }.into());
    }
    let segments = layout(param)?;
    let expected = segments.iter().try_fold(0u64, |total, s| {
        let bytes = match s {
            Segment::Tag(_) => Some(4),
            Segment::Floats(n) => n.checked_mul(4),
        };
        bytes.and_then(|b| total.checked_add(b))
    });
    if expected != u64::try_from(strong.len()).ok() {
        return Err(DniError::SizeMismatch {
            expected: expected.unwrap_or(u64::MAX),
            actual: strong.len(),
        }
        .into());
    }
    // Check every storage tag in both files before producing anything.
    let mut offset = 0usize;
    for segment in &segments {
        match segment {
            Segment::Tag(layer) => {
                for file in [strong, weak] {
                    check_tag(layer, word(file, offset))?;
                }
                offset += 4;
            }
            Segment::Floats(n) => offset += float_bytes(*n),
        }
    }
    // The end points are copies: blending would turn -0.0 weights into +0.0.
    if strength >= 1.0 {
        return Ok(strong.to_vec());
    }
    if strength <= 0.0 {
        return Ok(weak.to_vec());
    }
    let strong_weight = strength;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "rounding 1 - strength, computed exactly in f64, to the nearest f32 is the point"
    )]
    let weak_weight = (1.0 - f64::from(strength)) as f32;
    let mut out = Vec::with_capacity(strong.len());
    let mut offset = 0usize;
    for segment in &segments {
        match segment {
            Segment::Tag(_) => {
                out.extend_from_slice(&strong[offset..offset + 4]);
                offset += 4;
            }
            Segment::Floats(count) => {
                let end = offset + float_bytes(*count);
                for (strong_bytes, weak_bytes) in strong[offset..end]
                    .chunks_exact(4)
                    .zip(weak[offset..end].chunks_exact(4))
                {
                    let strong_value = f32::from_le_bytes([
                        strong_bytes[0],
                        strong_bytes[1],
                        strong_bytes[2],
                        strong_bytes[3],
                    ]);
                    let weak_value = f32::from_le_bytes([
                        weak_bytes[0],
                        weak_bytes[1],
                        weak_bytes[2],
                        weak_bytes[3],
                    ]);
                    // Two rounded products and a rounded sum; never a fused multiply-add.
                    let scaled_strong = strong_weight * strong_value;
                    let scaled_weak = weak_weight * weak_value;
                    out.extend_from_slice(&(scaled_strong + scaled_weak).to_le_bytes());
                }
                offset = end;
            }
        }
    }
    Ok(out)
}

/// Bytes of `n` floats; only called after the total size was checked against a file length, so
/// it fits in `usize`.
fn float_bytes(n: u64) -> usize {
    usize::try_from(n * 4).unwrap_or(usize::MAX)
}

/// The little-endian word at `offset` (in range: the layout was checked against the length).
fn word(file: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        file[offset],
        file[offset + 1],
        file[offset + 2],
        file[offset + 3],
    ])
}

fn check_tag(layer: &str, tag: u32) -> std::result::Result<(), DniError> {
    match tag {
        0 => Ok(()),
        FP16_TAG => Err(DniError::Fp16Weights {
            layer: layer.to_string(),
        }),
        tag => Err(DniError::UnsupportedStorage {
            layer: layer.to_string(),
            tag,
        }),
    }
}

/// What the network `param` reads from its weight file, in order.
///
/// ncnn reads a text description as whitespace-separated tokens, not lines: the magic number,
/// the layer and blob counts, then per layer its type, name, input and output counts, the blob
/// names, and `id=value` parameters for as long as the next token has that form (arrays are
/// `-233xx=n,v,...`). This walk reads it the same way.
fn layout(param: &str) -> std::result::Result<Vec<Segment>, DniError> {
    let mut tokens = param.split_whitespace().peekable();
    if header_int(&mut tokens, "magic number")? != 7_767_517 {
        return Err(DniError::Param(
            "it does not start with ncnn's magic number 7767517 (binary .param.bin files are not supported)"
                .into(),
        ));
    }
    let layer_count = header_int(&mut tokens, "layer count")?;
    header_int(&mut tokens, "blob count")?;
    let mut segments = Vec::new();
    for index in 0..layer_count {
        let layer = Layer::read(&mut tokens, index)?;
        match layer.kind.as_str() {
            "Convolution" => {
                if layer.int(19, 0)? != 0 {
                    return Err(layer.unsupported("Convolution with dynamic weights (19=1)"));
                }
                if layer.int(8, 0)? != 0 {
                    return Err(layer.unsupported("Convolution with int8 weights (8=)"));
                }
                segments.push(Segment::Tag(layer.name.clone()));
                segments.push(Segment::Floats(layer.positive(6, "weight_data_size")?));
                if layer.int(5, 0)? != 0 {
                    segments.push(Segment::Floats(layer.positive(0, "num_output")?));
                }
            }
            "PReLU" => segments.push(Segment::Floats(layer.positive(0, "num_slope")?)),
            kind if WEIGHTLESS.contains(&kind) => {}
            kind => return Err(layer.unsupported(kind)),
        }
    }
    if let Some(extra) = tokens.next() {
        return Err(DniError::Param(format!(
            "it continues after its {layer_count} layers (at {extra:?})"
        )));
    }
    Ok(segments)
}

type Tokens<'a> = std::iter::Peekable<std::str::SplitWhitespace<'a>>;

fn header_int(tokens: &mut Tokens<'_>, what: &str) -> std::result::Result<i64, DniError> {
    let t = tokens
        .next()
        .ok_or_else(|| DniError::Param(format!("it ends before the {what}")))?;
    t.parse()
        .map_err(|_| DniError::Param(format!("the {what} {t:?} is not an integer")))
}

/// One layer of a text description: what the weight walk needs of it.
struct Layer {
    kind: String,
    name: String,
    params: BTreeMap<i32, String>,
}

impl Layer {
    fn read(tokens: &mut Tokens<'_>, index: i64) -> std::result::Result<Self, DniError> {
        let mut field = |what: &str| {
            tokens.next().ok_or_else(|| {
                DniError::Param(format!(
                    "it ends inside layer {index} (its {what} is missing)"
                ))
            })
        };
        let kind = field("type")?.to_string();
        let name = field("name")?.to_string();
        let count = |t: &str, what: &str| {
            t.parse::<usize>()
                .ok()
                .filter(|&n| n <= 1 << 16)
                .ok_or_else(|| {
                    DniError::Param(format!("layer {name}: the {what} count {t:?} is not valid"))
                })
        };
        let inputs = count(field("input count")?, "input")?;
        let outputs = count(field("output count")?, "output")?;
        for _ in 0..inputs + outputs {
            field("blob names")?;
        }
        let mut params = BTreeMap::new();
        while let Some((id, value)) = tokens
            .peek()
            .and_then(|t| t.split_once('='))
            .and_then(|(id, value)| Some((id.parse::<i32>().ok()?, value)))
        {
            params.insert(id, value.to_string());
            tokens.next();
        }
        Ok(Self { kind, name, params })
    }

    /// Integer parameter `id`, `default` when absent.
    fn int(&self, id: i32, default: i64) -> std::result::Result<i64, DniError> {
        self.params.get(&id).map_or(Ok(default), |v| {
            v.parse().map_err(|_| {
                DniError::Param(format!(
                    "layer {}: parameter {id}={v} is not an integer",
                    self.name
                ))
            })
        })
    }

    /// A size parameter, which ncnn needs to be positive to load the layer.
    fn positive(&self, id: i32, what: &str) -> std::result::Result<u64, DniError> {
        let v = self.int(id, 0)?;
        u64::try_from(v).ok().filter(|&n| n > 0).ok_or_else(|| {
            DniError::Param(format!(
                "layer {}: {what} ({id}={v}) must be positive",
                self.name
            ))
        })
    }

    fn unsupported(&self, kind: &str) -> DniError {
        DniError::UnsupportedLayer {
            kind: kind.to_string(),
            name: self.name.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;

    /// `Input` → 3x3 `Convolution` (2 outputs, bias) → `PReLU` → 1x1 `Convolution` (no bias).
    const PARAM: &str = "7767517\n4 4\nInput data 0 1 data\n\
        Convolution c0 1 1 data a 0=2 1=3 4=1 5=1 6=54\n\
        PReLU p0 1 1 a b 0=2\n\
        Convolution c1 1 1 b output 0=3 1=1 6=6\n";

    /// A weight file for [`PARAM`]: floats from `f(i)` in order, tags 0.
    fn weights(f: impl Fn(usize) -> f32) -> Vec<u8> {
        let mut out = Vec::new();
        let mut i = 0;
        let mut floats = |out: &mut Vec<u8>, n: usize| {
            for _ in 0..n {
                out.extend_from_slice(&f(i).to_le_bytes());
                i += 1;
            }
        };
        out.extend_from_slice(&0u32.to_le_bytes());
        floats(&mut out, 54 + 2 + 2);
        out.extend_from_slice(&0u32.to_le_bytes());
        floats(&mut out, 6);
        out
    }

    fn dni(e: Error) -> DniError {
        match e {
            Error::Dni(d) => d,
            other => panic!("expected a DNI error, got {other:?}"),
        }
    }

    #[test]
    fn walks_the_layout() {
        let segments = layout(PARAM).unwrap();
        assert_eq!(
            segments,
            vec![
                Segment::Tag("c0".into()),
                Segment::Floats(54),
                Segment::Floats(2),
                Segment::Floats(2),
                Segment::Tag("c1".into()),
                Segment::Floats(6),
            ]
        );
    }

    #[test]
    fn blends_every_float_and_keeps_tags() {
        #[allow(clippy::cast_precision_loss, reason = "small test values")]
        let strong = weights(|i| i as f32);
        #[allow(clippy::cast_precision_loss, reason = "small test values")]
        let weak = weights(|i| -(i as f32) * 0.5);
        let out = blend_fp32_weights(PARAM, &strong, &weak, 0.25).unwrap();
        assert_eq!(out.len(), strong.len());
        let floats: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // Tags (words 0 and 59) are copied; floats are 0.25 * a + 0.75 * b.
        assert_eq!(floats[0].to_bits(), 0);
        assert_eq!(floats[59].to_bits(), 0);
        for (w, &v) in floats.iter().enumerate() {
            if w == 0 || w == 59 {
                continue;
            }
            let i = if w < 59 { w - 1 } else { w - 2 };
            #[allow(clippy::cast_precision_loss, reason = "small test values")]
            let expected = 0.25 * i as f32 + 0.75 * (-(i as f32) * 0.5);
            assert_eq!(v.to_bits(), expected.to_bits(), "word {w}");
        }
    }

    #[test]
    fn end_points_are_exact_copies() {
        // Signed zeros, a NaN payload and a subnormal survive bit for bit at 0 and 1.
        let specials = [-0.0f32, f32::from_bits(0x7fc0_1234), 1e-45, -3.5];
        let strong = weights(|i| specials[i % 4]);
        let weak = weights(|i| specials[(i + 1) % 4]);
        assert_eq!(
            blend_fp32_weights(PARAM, &strong, &weak, 1.0).unwrap(),
            strong
        );
        assert_eq!(
            blend_fp32_weights(PARAM, &strong, &weak, 0.0).unwrap(),
            weak
        );
        assert_eq!(
            blend_fp32_weights(PARAM, &strong, &weak, -0.0).unwrap(),
            weak
        );
    }

    #[test]
    fn rejects_bad_strengths() {
        let w = weights(|_| 1.0);
        for s in [f32::NAN, -0.01, 1.01, f32::INFINITY, f32::NEG_INFINITY] {
            let e = blend_fp32_weights(PARAM, &w, &w, s).unwrap_err();
            assert_eq!(e.kind(), ErrorKind::InvalidRequest, "{s}");
            assert!(matches!(dni(e), DniError::Strength(_)));
        }
    }

    #[test]
    fn rejects_files_that_do_not_fit() {
        let w = weights(|_| 1.0);
        let short = &w[..w.len() - 4];
        assert_eq!(
            dni(blend_fp32_weights(PARAM, &w, short, 0.5).unwrap_err()),
            DniError::LengthMismatch {
                strong: w.len(),
                weak: w.len() - 4
            }
        );
        assert_eq!(
            dni(blend_fp32_weights(PARAM, &w[..w.len() - 1], &w[..w.len() - 1], 0.5).unwrap_err()),
            DniError::Unaligned { len: w.len() - 1 }
        );
        assert_eq!(
            dni(blend_fp32_weights(PARAM, short, short, 0.5).unwrap_err()),
            DniError::SizeMismatch {
                expected: u64::try_from(w.len()).unwrap(),
                actual: w.len() - 4
            }
        );
        let mut long = w.clone();
        long.extend_from_slice(&[0; 4]);
        assert!(matches!(
            dni(blend_fp32_weights(PARAM, &long, &long, 0.5).unwrap_err()),
            DniError::SizeMismatch { .. }
        ));
        // The end points check the files too.
        assert!(matches!(
            dni(blend_fp32_weights(PARAM, short, short, 1.0).unwrap_err()),
            DniError::SizeMismatch { .. }
        ));
    }

    #[test]
    fn rejects_other_storage() {
        let w = weights(|_| 1.0);
        let mut fp16 = w.clone();
        fp16[..4].copy_from_slice(&FP16_TAG.to_le_bytes());
        assert_eq!(
            dni(blend_fp32_weights(PARAM, &w, &fp16, 0.5).unwrap_err()),
            DniError::Fp16Weights { layer: "c0".into() }
        );
        let mut quantised = w.clone();
        // Second tag, in front of c1: a 256-entry lookup table (any nonzero flag byte).
        quantised[59 * 4..60 * 4].copy_from_slice(&[0, 1, 0, 0]);
        assert_eq!(
            dni(blend_fp32_weights(PARAM, &quantised, &w, 0.0).unwrap_err()),
            DniError::UnsupportedStorage {
                layer: "c1".into(),
                tag: 0x100
            }
        );
    }

    #[test]
    fn rejects_layers_it_cannot_walk() {
        let w = weights(|_| 1.0);
        let unsupported = |param: &str| dni(blend_fp32_weights(param, &w, &w, 0.5).unwrap_err());
        assert!(matches!(
            unsupported(&PARAM.replace("PReLU p0", "BatchNorm p0")),
            DniError::UnsupportedLayer { kind, name } if kind == "BatchNorm" && name == "p0"
        ));
        assert!(matches!(
            unsupported(&PARAM.replace("Input data", "Padding data")),
            DniError::UnsupportedLayer { kind, .. } if kind == "Padding"
        ));
        assert!(matches!(
            unsupported(&PARAM.replace("6=6", "6=6 8=1")),
            DniError::UnsupportedLayer { kind, .. } if kind.contains("int8")
        ));
        assert!(matches!(
            unsupported(&PARAM.replace("6=6", "6=6 19=1")),
            DniError::UnsupportedLayer { kind, .. } if kind.contains("dynamic")
        ));
        for broken in [
            PARAM.replace("7767517", "7767518"),
            PARAM.replace("4 4\n", "5 4\n"),
            PARAM.replace("6=54", "6=-54"),
            PARAM.replace("6=54", "6=5.4e1"),
            PARAM.replace("0=2\n", "\n"),
            format!("{PARAM}Split extra 1 2 output o1 o2\n"),
            "7767517\n".to_string(),
        ] {
            assert!(
                matches!(unsupported(&broken), DniError::Param(_)),
                "{broken}"
            );
        }
    }

    #[test]
    fn array_parameters_and_free_layout_parse_like_ncnn() {
        // ncnn reads tokens, not lines; arrays are `-233xx=n,v,...`.
        let param = "7767517 3 3 Input data 0 1 data Interp up 1 1 data up 0=2 -23303=2,2.0,2.0 \
                     Convolution c 1 1 up output 0=1 1=1 6=3";
        assert_eq!(
            layout(param).unwrap(),
            vec![Segment::Tag("c".into()), Segment::Floats(3)]
        );
    }
}
