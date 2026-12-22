//! The output frame size: a whole-number scale, a box to fit, or the
//! default.
//!
//! Sizes follow from the frames as the decoder delivers them (upright, in
//! stored pixels) and from their pixel aspect ratio, so that a box is filled
//! by the picture's display shape: an anamorphic 720×480 DVD frame with 8:9
//! pixels shows 640×480, and fits a 1080p box as 1440×1080.
//!
//! - [`SizeRequest::Scale`] multiplies both sides by a whole number and keeps
//!   the pixel aspect ratio. Odd sides stay odd (the encoder pads them).
//! - [`SizeRequest::Fit`] gives the largest picture with the source's display
//!   shape that fits the box, in square pixels, with even sides. It may be
//!   smaller than the source.
//! - [`SizeRequest::Default`] is ×[`DEFAULT_SCALE`], unless that would not
//!   fit [`FitBox::UHD`] by display shape: then the largest factor that fits,
//!   never below ×1, with even sides. A source already larger than UHD keeps
//!   its size.
//!
//! The plan also says what the output's pixels are shaped like
//! ([`OutputSize::sar`]), so that no one has to work it out again from
//! sides rounded to whole (even) numbers, which would give ratios such as
//! 1215:1216 that containers cannot all store: a scale keeps the source's
//! pixel aspect ratio, a fitted size has square pixels. Either way the
//! display shape is the source's to within the rounding of a side.
//!
//! Named boxes (`1080p`, `4k`, ...) are landscape and turn upright for a
//! portrait picture, so a phone video fits `1080p` as 1080×1920; a box given
//! as `WxH` is taken as it is. Every computation is exact integer
//! arithmetic, so a size never depends on floating-point rounding.

use crate::PlanError;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// The scale [`SizeRequest::Default`] aims for.
pub const DEFAULT_SCALE: u32 = 2;

/// The longest side a box may have: the longest frame side Kinolift
/// encodes (the engine's limit).
pub const MAX_BOX_SIDE: u32 = 16_384;

/// The frames to be resized, as the decoder delivers them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameShape {
    /// Width in stored pixels.
    pub width: u32,
    /// Height in stored pixels.
    pub height: u32,
    /// Pixel aspect ratio: the width of one stored pixel over its height
    /// (`(1, 1)` for square pixels).
    pub sar: (u32, u32),
}

impl FrameShape {
    /// A shape; a pixel aspect ratio with a zero part (unknown) counts as
    /// square.
    pub fn new(width: u32, height: u32, sar: (u32, u32)) -> Self {
        let sar = if sar.0 == 0 || sar.1 == 0 {
            (1, 1)
        } else {
            sar
        };
        Self { width, height, sar }
    }

    /// Whether the picture shows taller than it is wide.
    pub fn is_portrait(&self) -> bool {
        // height > width × sar.0 / sar.1
        u64::from(self.height) * u64::from(self.sar.1)
            > u64::from(self.width) * u64::from(self.sar.0)
    }

    /// The display width as a fraction `(numerator, denominator)`.
    fn display_width(&self) -> Ratio {
        Ratio::new(
            u128::from(self.width) * u128::from(self.sar.0),
            u128::from(self.sar.1),
        )
    }
}

/// A box the output must fit in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitBox {
    /// Width in pixels (landscape for a named box).
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The box turns upright for a portrait picture (named boxes such as
    /// `1080p` and `4k`); a box given as `WxH` does not.
    pub turns: bool,
}

impl FitBox {
    /// Ultra HD, 3840×2160: what `4k` names, and the box
    /// [`SizeRequest::Default`] keeps within.
    pub const UHD: Self = Self {
        width: 3840,
        height: 2160,
        turns: true,
    };

    /// The 16:9 box `lines` high (`1080p` is 1920×1080; `480p` is 854×480,
    /// its width rounded to an even number).
    pub fn lines(lines: u32) -> Self {
        // 16/9 × lines, rounded to the nearest even number.
        let width = (u64::from(lines) * 16 + 9) / 18 * 2;
        Self {
            width: u32::try_from(width).unwrap_or(u32::MAX),
            height: lines,
            turns: true,
        }
    }

    /// A box taken as it is, whatever the picture's orientation.
    pub fn exact(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            turns: false,
        }
    }

    /// The box for `shape`: turned upright for a portrait picture when it
    /// turns.
    pub fn oriented(&self, shape: &FrameShape) -> (u32, u32) {
        if self.turns && shape.is_portrait() {
            (self.width.min(self.height), self.width.max(self.height))
        } else {
            (self.width, self.height)
        }
    }

    /// Whether a `width × height` picture of `shape`'s orientation fits.
    pub fn holds(&self, shape: &FrameShape, width: u32, height: u32) -> bool {
        let (bw, bh) = self.oriented(shape);
        width <= bw && height <= bh
    }
}

impl fmt::Display for FitBox {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}×{}", self.width, self.height)
    }
}

impl FromStr for FitBox {
    type Err = PlanError;

    /// `<H>p` (`720p`, `1080p`, `2160p`: the 16:9 box that many lines high),
    /// `4k` (or `uhd`, 3840×2160), `8k` (7680×4320), or `<W>x<H>` (also with
    /// `×`), case-insensitive. Sides from 2 to [`MAX_BOX_SIDE`].
    fn from_str(text: &str) -> Result<Self, PlanError> {
        let wrong = || {
            PlanError::Size(format!(
                "{text:?} is not a size: use 720p, 1080p, 1440p, 4k, 8k or WIDTHxHEIGHT (1920x1080)"
            ))
        };
        let lower = text.trim().to_ascii_lowercase();
        let named = match lower.as_str() {
            "4k" | "uhd" => Some(Self::UHD),
            "8k" => Some(Self::lines(4320)),
            _ => None,
        };
        let found = if let Some(named) = named {
            named
        } else if let Some(lines) = lower.strip_suffix('p') {
            Self::lines(lines.parse().map_err(|_| wrong())?)
        } else {
            let (w, h) = lower
                .split_once('x')
                .or_else(|| lower.split_once('×'))
                .ok_or_else(wrong)?;
            Self::exact(
                w.trim().parse().map_err(|_| wrong())?,
                h.trim().parse().map_err(|_| wrong())?,
            )
        };
        let side = |v: u32| (2..=MAX_BOX_SIDE).contains(&v);
        if side(found.width) && side(found.height) {
            Ok(found)
        } else {
            Err(PlanError::Size(format!(
                "{text:?} is {found}; each side must be from 2 to {MAX_BOX_SIDE} pixels"
            )))
        }
    }
}

/// How big the output should be.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "value")]
pub enum SizeRequest {
    /// ×[`DEFAULT_SCALE`], kept within [`FitBox::UHD`] by display shape and
    /// never below ×1.
    #[default]
    Default,
    /// Exactly this many times the source's size on both axes.
    Scale(u32),
    /// The largest picture with the source's display shape that fits the
    /// box: square pixels, even sides.
    Fit(FitBox),
}

/// The output size [`output_size`] chose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputSize {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// [`SizeRequest::Default`] lowered its ×[`DEFAULT_SCALE`] to stay within
    /// [`FitBox::UHD`].
    pub capped: bool,
    /// The pixel aspect ratio of the output, `(num, den)` in lowest terms:
    /// the source's for [`SizeRequest::Scale`] and [`SizeRequest::Default`],
    /// `(1, 1)` for [`SizeRequest::Fit`].
    pub sar: (u32, u32),
}

impl OutputSize {
    /// The scale from `shape` to this size along each axis.
    pub fn factors(&self, shape: &FrameShape) -> (f64, f64) {
        (
            f64::from(self.width) / f64::from(shape.width.max(1)),
            f64::from(self.height) / f64::from(shape.height.max(1)),
        )
    }

    /// The larger of the two factors: what a model must reach.
    pub fn factor(&self, shape: &FrameShape) -> f64 {
        let (x, y) = self.factors(shape);
        x.max(y)
    }

    /// Whether the picture, shown at its display shape, is larger than
    /// `fit` (oriented for `shape`) on either axis.
    pub fn exceeds(&self, shape: &FrameShape, fit: FitBox) -> bool {
        let shape = FrameShape::new(shape.width, shape.height, shape.sar);
        let (bw, bh) = fit.oriented(&shape);
        // Display width: the height times the source's display aspect,
        // `width × sar.0 / (height × sar.1)`.
        let across = u128::from(self.height) * u128::from(shape.width) * u128::from(shape.sar.0);
        self.height > bh
            || across > u128::from(bw) * u128::from(shape.height) * u128::from(shape.sar.1)
    }

    /// Whether this is exactly `n` times `shape` on both axes.
    pub fn is_scale(&self, shape: &FrameShape, n: u32) -> bool {
        u64::from(self.width) == u64::from(shape.width) * u64::from(n)
            && u64::from(self.height) == u64::from(shape.height) * u64::from(n)
    }
}

/// The output size for frames of `shape` (see the module documentation).
///
/// # Errors
///
/// [`PlanError::Empty`] for a frame without pixels, [`PlanError::Size`] for
/// a scale of 0 or a size too large to represent.
pub fn output_size(shape: FrameShape, request: SizeRequest) -> Result<OutputSize, PlanError> {
    if shape.width == 0 || shape.height == 0 {
        return Err(PlanError::Empty("a frame without pixels"));
    }
    let shape = FrameShape::new(shape.width, shape.height, shape.sar);
    let too_large = || {
        PlanError::Size(format!(
            "{}×{} cannot be scaled that far",
            shape.width, shape.height
        ))
    };
    let sar = lowest(shape.sar);
    let exact = |n: u32| -> Result<OutputSize, PlanError> {
        Ok(OutputSize {
            width: shape.width.checked_mul(n).ok_or_else(too_large)?,
            height: shape.height.checked_mul(n).ok_or_else(too_large)?,
            capped: false,
            sar,
        })
    };
    match request {
        SizeRequest::Scale(0) => Err(PlanError::Size("a scale of 0".into())),
        SizeRequest::Scale(n) => exact(n),
        SizeRequest::Default => {
            let k = fit_factor(&shape, FitBox::UHD);
            if k >= Ratio::whole(DEFAULT_SCALE) {
                return exact(DEFAULT_SCALE);
            }
            if k <= Ratio::whole(1) {
                return Ok(OutputSize {
                    width: shape.width,
                    height: shape.height,
                    capped: true,
                    sar,
                });
            }
            // Stored sides times k, each rounded down to an even number,
            // never below the source's own side.
            let side = |n: u32| {
                let scaled = k.times(u128::from(n)).floor_even();
                u32::try_from(scaled).unwrap_or(u32::MAX).max(n)
            };
            Ok(OutputSize {
                width: side(shape.width),
                height: side(shape.height),
                capped: true,
                sar,
            })
        }
        SizeRequest::Fit(fit) => {
            let (bw, bh) = fit.oriented(&shape);
            let k = fit_factor(&shape, fit);
            let side = |exact: Ratio, limit: u32| {
                let even = exact.round_even().max(2);
                let limit = u128::from(limit & !1).max(2);
                u32::try_from(even.min(limit)).unwrap_or(u32::MAX)
            };
            Ok(OutputSize {
                width: side(k.times_ratio(shape.display_width()), bw),
                height: side(k.times(u128::from(shape.height)), bh),
                capped: false,
                sar: (1, 1),
            })
        }
    }
}

/// `ratio` in lowest terms.
fn lowest((num, den): (u32, u32)) -> (u32, u32) {
    let g = u32::try_from(gcd(u128::from(num), u128::from(den)))
        .unwrap_or(1)
        .max(1);
    (num / g, den / g)
}

/// The largest factor by which `shape`'s display size fits `fit`.
fn fit_factor(shape: &FrameShape, fit: FitBox) -> Ratio {
    let (bw, bh) = fit.oriented(shape);
    let across = Ratio::whole(bw).over(shape.display_width());
    let down = Ratio::new(u128::from(bh), u128::from(shape.height));
    across.min(down)
}

/// A non-negative fraction, exact.
#[derive(Debug, Clone, Copy)]
struct Ratio {
    num: u128,
    den: u128,
}

impl Ratio {
    fn new(num: u128, den: u128) -> Self {
        let g = gcd(num, den).max(1);
        Self {
            num: num / g,
            den: (den / g).max(1),
        }
    }

    fn whole(n: u32) -> Self {
        Self::new(u128::from(n), 1)
    }

    /// `self / other`.
    fn over(self, other: Ratio) -> Self {
        Self::new(self.num * other.den, self.den * other.num.max(1))
    }

    fn times(self, n: u128) -> Self {
        Self::new(self.num * n, self.den)
    }

    fn times_ratio(self, other: Ratio) -> Self {
        Self::new(self.num * other.num, self.den * other.den)
    }

    fn min(self, other: Ratio) -> Self {
        if self <= other { self } else { other }
    }

    /// The largest even whole number not above the fraction.
    fn floor_even(self) -> u128 {
        self.num / (2 * self.den) * 2
    }

    /// The nearest even whole number (halves round up).
    fn round_even(self) -> u128 {
        (self.num + self.den) / (2 * self.den) * 2
    }
}

impl PartialEq for Ratio {
    fn eq(&self, other: &Self) -> bool {
        self.num * other.den == other.num * self.den
    }
}

impl PartialOrd for Ratio {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        (self.num * other.den).partial_cmp(&(other.num * self.den))
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn square(width: u32, height: u32) -> FrameShape {
        FrameShape::new(width, height, (1, 1))
    }

    fn size(shape: FrameShape, request: SizeRequest) -> (u32, u32, bool) {
        let s = output_size(shape, request).unwrap();
        (s.width, s.height, s.capped)
    }

    fn sar(shape: FrameShape, request: SizeRequest) -> (u32, u32) {
        output_size(shape, request).unwrap().sar
    }

    /// The plan says what the output's pixels are shaped like: the
    /// source's for a scale or the default, square for a fitted size, never
    /// the near-square ratio the rounded sides would give (1215:1216 for a
    /// portrait 360×640 in 1920x1080, 2026:2025 for DCI 2K in 4k), which
    /// Matroska cannot store.
    #[test]
    fn the_plan_chooses_the_pixel_aspect_ratio() {
        let fit = |b: &str| SizeRequest::Fit(b.parse().unwrap());
        let dvd = FrameShape::new(720, 480, (8, 9));
        assert_eq!(sar(dvd, SizeRequest::Scale(2)), (8, 9));
        assert_eq!(sar(dvd, SizeRequest::Default), (8, 9));
        assert_eq!(sar(dvd, fit("1080p")), (1, 1));
        // Kept in lowest terms.
        assert_eq!(
            sar(FrameShape::new(720, 480, (16, 18)), SizeRequest::Scale(1)),
            (8, 9)
        );
        // Sides rounded to even numbers still give square pixels.
        let phone = square(1080, 2340);
        assert_eq!(size(phone, fit("1080p")), (886, 1920, false));
        assert_eq!(sar(phone, fit("1080p")), (1, 1));
        assert_eq!(size(square(360, 640), fit("1920x1080")), (608, 1080, false));
        assert_eq!(sar(square(360, 640), fit("1920x1080")), (1, 1));
        let dci = square(2048, 1080);
        assert_eq!(sar(dci, fit("4k")), (1, 1));
        // The capped default keeps the source's pixels too.
        assert_eq!(size(dci, SizeRequest::Default), (3840, 2024, true));
        assert_eq!(sar(dci, SizeRequest::Default), (1, 1));
        let hdv = FrameShape::new(1440, 1080, (4, 3));
        assert_eq!(sar(hdv, SizeRequest::Default), (4, 3));
        // An unknown ratio counts as square.
        assert_eq!(
            sar(FrameShape::new(64, 48, (0, 0)), SizeRequest::Scale(2)),
            (1, 1)
        );
    }

    #[test]
    fn named_boxes_parse() {
        let parsed = |t: &str| t.parse::<FitBox>().unwrap();
        assert_eq!(parsed("1080p"), FitBox::lines(1080));
        assert_eq!(
            (parsed("1080P").width, parsed("1080p").height),
            (1920, 1080)
        );
        assert_eq!((parsed("720p").width, parsed("720p").height), (1280, 720));
        assert_eq!(
            (parsed("1440p").width, parsed("1440p").height),
            (2560, 1440)
        );
        assert_eq!((parsed("480p").width, parsed("480p").height), (854, 480));
        assert_eq!((parsed("576p").width, parsed("576p").height), (1024, 576));
        assert_eq!(parsed("2160p"), FitBox::UHD);
        assert_eq!(parsed("4k"), FitBox::UHD);
        assert_eq!(parsed(" 4K "), FitBox::UHD);
        assert_eq!(parsed("uhd"), FitBox::UHD);
        assert_eq!((parsed("8k").width, parsed("8k").height), (7680, 4320));
        assert_eq!(parsed("1920x800"), FitBox::exact(1920, 800));
        assert_eq!(parsed("1920X800"), FitBox::exact(1920, 800));
        assert_eq!(parsed("1920×800"), FitBox::exact(1920, 800));
        for wrong in [
            "",
            "p",
            "4",
            "1080",
            "x1080",
            "1920x",
            "1920x1080x3",
            "-1080p",
            "1.5kp",
            "1080i",
            "0x0",
            "1x1080",
            "20000x100",
            "16385p",
            "huge",
        ] {
            assert!(wrong.parse::<FitBox>().is_err(), "{wrong:?}");
        }
        let e = "1080i".parse::<FitBox>().unwrap_err().to_string();
        assert!(e.contains("1080p") && e.contains("WIDTHxHEIGHT"), "{e}");
    }

    #[test]
    fn scale_is_exact_and_keeps_odd_sides() {
        assert_eq!(
            size(square(1280, 720), SizeRequest::Scale(4)),
            (5120, 2880, false)
        );
        assert_eq!(
            size(square(321, 241), SizeRequest::Scale(3)),
            (963, 723, false)
        );
        // An explicit scale is honoured even far past UHD.
        assert_eq!(
            size(square(3840, 2160), SizeRequest::Scale(2)),
            (7680, 4320, false)
        );
        assert!(output_size(square(10, 10), SizeRequest::Scale(0)).is_err());
        assert!(output_size(square(u32::MAX, 1), SizeRequest::Scale(2)).is_err());
        assert!(output_size(square(0, 10), SizeRequest::Default).is_err());
    }

    #[test]
    fn the_default_is_twice_the_size_within_uhd() {
        assert_eq!(
            size(square(1280, 720), SizeRequest::Default),
            (2560, 1440, false)
        );
        // Exactly UHD at ×2 is not capped.
        assert_eq!(
            size(square(1920, 1080), SizeRequest::Default),
            (3840, 2160, false)
        );
        // 1440p fits UHD at ×1.5.
        assert_eq!(
            size(square(2560, 1440), SizeRequest::Default),
            (3840, 2160, true)
        );
        // DCI 2K: ×1.875, the height rounded down to an even number.
        assert_eq!(
            size(square(2048, 1080), SizeRequest::Default),
            (3840, 2024, true)
        );
        // Never below ×1: a 4K or larger source keeps its size.
        assert_eq!(
            size(square(3840, 2160), SizeRequest::Default),
            (3840, 2160, true)
        );
        assert_eq!(
            size(square(7680, 4320), SizeRequest::Default),
            (7680, 4320, true)
        );
        // Odd sides stay whole: at ×2 exactly, and never below ×1.
        assert_eq!(
            size(square(321, 241), SizeRequest::Default),
            (642, 482, false)
        );
    }

    #[test]
    fn the_default_judges_the_display_shape() {
        // A 1440×1080 HDV frame with 4:3 pixels shows 1920×1080: ×2 fits.
        let hdv = FrameShape::new(1440, 1080, (4, 3));
        assert_eq!(size(hdv, SizeRequest::Default), (2880, 2160, false));
        // 1920×1080 stored with 2:1 pixels shows 3840 wide: capped at ×1.
        let wide = FrameShape::new(1920, 1080, (2, 1));
        assert_eq!(size(wide, SizeRequest::Default), (1920, 1080, true));
        // A portrait phone video gets the upright UHD box.
        assert_eq!(
            size(square(1080, 1920), SizeRequest::Default),
            (2160, 3840, false)
        );
        assert_eq!(
            size(square(1440, 2560), SizeRequest::Default),
            (2160, 3840, true)
        );
    }

    #[test]
    fn fitting_keeps_the_display_shape_in_square_pixels() {
        let fit = |s: FrameShape, b: &str| size(s, SizeRequest::Fit(b.parse().unwrap()));
        assert_eq!(fit(square(1280, 720), "1080p"), (1920, 1080, false));
        assert_eq!(fit(square(1280, 720), "4k"), (3840, 2160, false));
        // 4:3 in a 16:9 box: the height decides.
        assert_eq!(fit(square(640, 480), "1080p"), (1440, 1080, false));
        // Scope 2.39:1: the width decides.
        assert_eq!(fit(square(1920, 804), "4k"), (3840, 1608, false));
        // Anamorphic DVDs fit by their display shape.
        assert_eq!(
            fit(FrameShape::new(720, 480, (8, 9)), "1080p"),
            (1440, 1080, false)
        );
        assert_eq!(
            fit(FrameShape::new(720, 480, (32, 27)), "1080p"),
            (1920, 1080, false)
        );
        assert_eq!(
            fit(FrameShape::new(720, 576, (16, 15)), "1080p"),
            (1440, 1080, false)
        );
        // Smaller than the source is allowed.
        assert_eq!(fit(square(3840, 2160), "720p"), (1280, 720, false));
        // A named box turns upright for a portrait picture; WxH does not.
        assert_eq!(fit(square(1080, 1920), "1080p"), (1080, 1920, false));
        assert_eq!(fit(square(1080, 1920), "1920x1080"), (608, 1080, false));
        // Odd boxes give even sides inside them.
        assert_eq!(fit(square(100, 100), "301x301"), (300, 300, false));
    }

    #[test]
    fn exceeding_a_box_goes_by_the_display_shape() {
        let size = |w, h| OutputSize {
            width: w,
            height: h,
            capped: false,
            sar: (1, 1),
        };
        let uhd = FitBox::UHD;
        assert!(!size(3840, 2160).exceeds(&square(1920, 1080), uhd));
        assert!(size(3842, 2162).exceeds(&square(1920, 1080), uhd));
        assert!(size(7680, 4320).exceeds(&square(7680, 4320), uhd));
        // 2880×2160 stored with 4:3 pixels shows 3840 wide: within.
        let hdv = FrameShape::new(1440, 1080, (4, 3));
        assert!(!size(2880, 2160).exceeds(&hdv, uhd));
        // 3840×2160 stored with 2:1 pixels shows 7680 wide.
        let wide = FrameShape::new(1920, 1080, (2, 1));
        assert!(size(3840, 2160).exceeds(&wide, uhd));
        // Portrait pictures are held against the upright box.
        assert!(!size(2160, 3840).exceeds(&square(1080, 1920), uhd));
    }

    #[test]
    fn spans_and_shapes_are_checked() {
        assert!(FrameShape::new(4, 3, (0, 1)) == FrameShape::new(4, 3, (1, 1)));
        assert!(square(9, 16).is_portrait());
        assert!(!square(16, 16).is_portrait());
        assert!(!FrameShape::new(10, 16, (2, 1)).is_portrait());
        let s = output_size(square(640, 360), SizeRequest::Default).unwrap();
        assert_eq!(s.factors(&square(640, 360)), (2.0, 2.0));
        assert!(s.is_scale(&square(640, 360), 2));
        assert!(!s.is_scale(&square(640, 360), 4));
        assert!(FitBox::UHD.holds(&square(1, 1), 3840, 2160));
        assert!(!FitBox::UHD.holds(&square(1, 1), 3842, 2160));
        assert!(FitBox::UHD.holds(&square(1, 2), 2160, 3840));
    }

    proptest! {
        /// A fitted picture never leaves its box, keeps its display shape to
        /// within the rounding of one side to an even number, and fills the
        /// box along one axis.
        #[test]
        fn fits_stay_inside_and_keep_the_shape(
            w in 16u32..4000, aspect in 0.25f64..4.0,
            sn in 1u32..5, sd in 1u32..5,
            bw in 64u32..8000, box_aspect in 0.25f64..4.0,
            turns: bool,
        ) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "small")]
            let (h, bh) = (
                ((f64::from(w) / aspect) as u32).max(16),
                ((f64::from(bw) / box_aspect) as u32).max(64),
            );
            let shape = FrameShape::new(w, h, (sn, sd));
            let fit = FitBox { width: bw, height: bh, turns };
            let out = output_size(shape, SizeRequest::Fit(fit)).unwrap();
            let (ow, oh) = fit.oriented(&shape);
            prop_assert!(out.width <= ow && out.height <= oh);
            prop_assert!(out.width.is_multiple_of(2) && out.height.is_multiple_of(2));
            prop_assert!(out.width + 2 > ow || out.height + 2 > oh);
            let want = f64::from(w) * f64::from(sn) / f64::from(sd) / f64::from(h);
            let got = f64::from(out.width) / f64::from(out.height);
            // Each side is within one pixel of its exact value.
            let slack = 1.0 / f64::from(out.width) + 1.0 / f64::from(out.height);
            prop_assert!((got / want - 1.0).abs() <= slack * 1.01, "{got} vs {want}");
        }

        /// The default is ×2 when that fits UHD, otherwise within UHD by
        /// display shape and never below ×1.
        #[test]
        fn the_default_stays_within_uhd_and_at_least_the_source(
            w in 1u32..9000, h in 1u32..9000, sn in 1u32..4, sd in 1u32..4,
        ) {
            let shape = FrameShape::new(w, h, (sn, sd));
            let out = output_size(shape, SizeRequest::Default).unwrap();
            prop_assert!(out.width >= w && out.height >= h);
            prop_assert!(out.width <= 2 * w && out.height <= 2 * h);
            let display = |width: u32| f64::from(width) * f64::from(sn) / f64::from(sd);
            let (bw, bh) = FitBox::UHD.oriented(&shape);
            if out.capped {
                let within = display(out.width) <= f64::from(bw) + 1e-6 && out.height <= bh;
                prop_assert!(within || (out.width, out.height) == (w, h));
            } else {
                prop_assert_eq!((out.width, out.height), (2 * w, 2 * h));
                prop_assert!(display(out.width) <= f64::from(bw) + 1e-6 && out.height <= bh);
            }
        }
    }
}
