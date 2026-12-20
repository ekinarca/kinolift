//! Planar f32 images (CHW), the currency between the tile pipeline and the model.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// A planar image: `channels` planes of `width × height` f32 samples, row-major, plane after
/// plane (CHW). Kinolift feeds models gamma-encoded RGB in `0.0..=1.0`.
///
/// Deserialisation goes through [`PlanarImage::new`], so a decoded image always satisfies the
/// same shape invariants as a constructed one (a mismatched sample count is a decode error, not
/// a later panic).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "PlanarImageFields")]
pub struct PlanarImage {
    width: u32,
    height: u32,
    channels: u32,
    data: Vec<f32>,
}

/// The serialised form of [`PlanarImage`], validated by `TryFrom` before it becomes one.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanarImageFields {
    width: u32,
    height: u32,
    channels: u32,
    data: Vec<f32>,
}

impl TryFrom<PlanarImageFields> for PlanarImage {
    type Error = Error;

    fn try_from(f: PlanarImageFields) -> Result<Self> {
        Self::new(f.width, f.height, f.channels, f.data)
    }
}

/// Largest side accepted anywhere in this crate. ncnn indexes with `int`; 1 << 15 keeps
/// `w * h * c` far from overflow and is larger than any tile a GPU should run (an 8K frame side is
/// 7680).
pub const MAX_SIDE: u32 = 1 << 15;

impl PlanarImage {
    /// Wrap CHW samples.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidShape`] if a dimension is zero or above [`MAX_SIDE`], `channels` is not
    /// 1..=4, or `data.len() != width * height * channels`.
    pub fn new(width: u32, height: u32, channels: u32, data: Vec<f32>) -> Result<Self> {
        let expected = checked_len(width, height, channels)?;
        if data.len() != expected {
            return Err(Error::InvalidShape(format!(
                "{width}x{height}x{channels} needs {expected} samples, got {}",
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            channels,
            data,
        })
    }

    /// A zero-filled image.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn zeros(width: u32, height: u32, channels: u32) -> Result<Self> {
        let len = checked_len(width, height, channels)?;
        Ok(Self {
            width,
            height,
            channels,
            data: vec![0.0; len],
        })
    }

    /// Width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Number of planes.
    pub fn channels(&self) -> u32 {
        self.channels
    }

    /// All samples, CHW.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// All samples, CHW, mutable.
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Consume into the CHW sample vector.
    pub fn into_data(self) -> Vec<f32> {
        self.data
    }

    /// Samples per plane.
    pub fn plane_len(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// One plane.
    ///
    /// # Panics
    ///
    /// If `c >= channels`.
    pub fn plane(&self, c: u32) -> &[f32] {
        assert!(c < self.channels, "plane {c} of {}", self.channels);
        let n = self.plane_len();
        &self.data[c as usize * n..(c as usize + 1) * n]
    }

    /// One plane, mutable.
    ///
    /// # Panics
    ///
    /// If `c >= channels`.
    pub fn plane_mut(&mut self, c: u32) -> &mut [f32] {
        assert!(c < self.channels, "plane {c} of {}", self.channels);
        let n = self.plane_len();
        &mut self.data[c as usize * n..(c as usize + 1) * n]
    }

    /// Sample at `(c, y, x)`.
    ///
    /// # Panics
    ///
    /// If out of bounds.
    pub fn get(&self, c: u32, y: u32, x: u32) -> f32 {
        assert!(
            x < self.width && y < self.height,
            "({x},{y}) outside {}x{}",
            self.width,
            self.height
        );
        self.plane(c)[y as usize * self.width as usize + x as usize]
    }

    /// Pad every side by reflection without repeating the edge sample (`OpenCV` `BORDER_REFLECT_101`,
    /// ncnn `copy_make_border(REFLECT)`, and the `abs()` mirroring in Real-ESRGAN-ncnn-vulkan's
    /// preprocessing shader). A side of length 1 repeats its only sample.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidShape`] if the padded size exceeds [`MAX_SIDE`].
    pub fn pad_reflect(&self, top: u32, bottom: u32, left: u32, right: u32) -> Result<Self> {
        let too_big = || {
            Error::InvalidShape(format!(
                "padding {}x{} by top {top}, bottom {bottom}, left {left}, right {right} exceeds {MAX_SIDE}",
                self.width, self.height
            ))
        };
        let w = self
            .width
            .checked_add(left)
            .and_then(|v| v.checked_add(right))
            .filter(|&v| v <= MAX_SIDE)
            .ok_or_else(too_big)?;
        let h = self
            .height
            .checked_add(top)
            .and_then(|v| v.checked_add(bottom))
            .filter(|&v| v <= MAX_SIDE)
            .ok_or_else(too_big)?;
        let mut out = Self::zeros(w, h, self.channels)?;
        let src_w = self.width as usize;
        for c in 0..self.channels {
            let src = self.plane(c);
            let dst = out.plane_mut(c);
            for y in 0..h as usize {
                let sy = reflect_101(to_i64(y) - i64::from(top), self.height);
                let src_row = &src[sy * src_w..(sy + 1) * src_w];
                let dst_row = &mut dst[y * w as usize..(y + 1) * w as usize];
                for (x, d) in dst_row.iter_mut().enumerate() {
                    *d = src_row[reflect_101(to_i64(x) - i64::from(left), self.width)];
                }
            }
        }
        Ok(out)
    }

    /// Copy out the `width × height` region whose top-left corner is `(x, y)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidShape`] if the region is empty or not inside the image.
    pub fn crop(&self, x: u32, y: u32, width: u32, height: u32) -> Result<Self> {
        if width == 0
            || height == 0
            || x.checked_add(width).is_none_or(|r| r > self.width)
            || y.checked_add(height).is_none_or(|b| b > self.height)
        {
            return Err(Error::InvalidShape(format!(
                "crop {width}x{height}+{x}+{y} outside {}x{}",
                self.width, self.height
            )));
        }
        let mut out = Self::zeros(width, height, self.channels)?;
        let (sw, w) = (self.width as usize, width as usize);
        for c in 0..self.channels {
            let src = self.plane(c);
            let dst = out.plane_mut(c);
            for row in 0..height as usize {
                let s = (y as usize + row) * sw + x as usize;
                dst[row * w..(row + 1) * w].copy_from_slice(&src[s..s + w]);
            }
        }
        Ok(out)
    }
}

/// Mirror index `i` into `0..n` without repeating the edge (reflect-101), for any offset.
fn reflect_101(i: i64, n: u32) -> usize {
    let n = i64::from(n);
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let m = i.rem_euclid(period);
    let r = if m < n { m } else { period - m };
    usize::try_from(r).unwrap_or(0)
}

/// Index to `i64`; indices here are bounded by `MAX_SIDE` squared, far below `i64::MAX`.
fn to_i64(i: usize) -> i64 {
    i64::try_from(i).unwrap_or(i64::MAX)
}

fn checked_len(width: u32, height: u32, channels: u32) -> Result<usize> {
    if width == 0 || height == 0 || width > MAX_SIDE || height > MAX_SIDE {
        return Err(Error::InvalidShape(format!(
            "size {width}x{height} must be within 1..={MAX_SIDE}"
        )));
    }
    if !(1..=4).contains(&channels) {
        return Err(Error::InvalidShape(format!(
            "{channels} channels; 1..=4 supported"
        )));
    }
    Ok(width as usize * height as usize * channels as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn ramp(w: u32, h: u32, c: u32) -> PlanarImage {
        let n = (w * h * c) as usize;
        #[allow(clippy::cast_precision_loss, reason = "small test values")]
        let data = (0..n).map(|i| i as f32).collect();
        PlanarImage::new(w, h, c, data).unwrap()
    }

    #[test]
    fn rejects_bad_shapes() {
        assert!(PlanarImage::new(0, 1, 3, vec![]).is_err());
        assert!(PlanarImage::new(2, 2, 5, vec![0.0; 20]).is_err());
        assert!(PlanarImage::new(2, 2, 3, vec![0.0; 11]).is_err());
        assert!(PlanarImage::zeros(MAX_SIDE + 1, 1, 1).is_err());
    }

    #[test]
    fn reflect_101_matches_opencv() {
        // OpenCV BORDER_REFLECT_101 of "abcd" with 3 on each side: dcb|abcd|cba
        let idx: Vec<usize> = (-3..7).map(|i| reflect_101(i, 4)).collect();
        assert_eq!(idx, vec![3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
        // Padding wider than the image keeps bouncing.
        assert_eq!(reflect_101(-7, 3), 1);
        assert_eq!(reflect_101(5, 1), 0);
    }

    #[test]
    fn pad_then_crop_is_identity() {
        let img = ramp(5, 3, 3);
        let padded = img.pad_reflect(2, 1, 4, 3).unwrap();
        assert_eq!((padded.width(), padded.height()), (12, 6));
        assert_eq!(padded.crop(4, 2, 5, 3).unwrap(), img);
        // Corner samples mirror both axes: padded(0,0) == img(row 2, col 4).
        assert_eq!(padded.get(1, 0, 0).to_bits(), img.get(1, 2, 4).to_bits());
    }

    #[test]
    fn oversized_padding_is_an_error_not_an_overflow() {
        let img = ramp(4, 4, 1);
        assert!(matches!(
            img.pad_reflect(0, 0, u32::MAX, 1),
            Err(Error::InvalidShape(_))
        ));
        assert!(matches!(
            img.pad_reflect(u32::MAX - 2, 3, 0, 0),
            Err(Error::InvalidShape(_))
        ));
        assert!(img.pad_reflect(0, 0, MAX_SIDE - 4, 0).is_ok());
        assert!(img.pad_reflect(0, 0, MAX_SIDE - 3, 0).is_err());
    }

    #[test]
    fn deserialisation_enforces_the_shape_invariants() {
        let img = ramp(3, 2, 2);
        let json = serde_json::to_string(&img).unwrap();
        assert_eq!(serde_json::from_str::<PlanarImage>(&json).unwrap(), img);
        for bad in [
            r#"{"width":3,"height":2,"channels":2,"data":[0.0]}"#,
            r#"{"width":0,"height":2,"channels":1,"data":[]}"#,
            r#"{"width":1,"height":1,"channels":9,"data":[0,0,0,0,0,0,0,0,0]}"#,
            r#"{"width":1,"height":1,"channels":1,"data":[0.0],"extra":1}"#,
        ] {
            assert!(serde_json::from_str::<PlanarImage>(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn crop_bounds() {
        let img = ramp(4, 4, 1);
        assert!(img.crop(1, 1, 3, 3).is_ok());
        assert!(img.crop(2, 0, 3, 1).is_err());
        assert!(img.crop(0, 0, 0, 1).is_err());
        assert!(img.crop(u32::MAX, 0, 2, 1).is_err());
    }

    proptest! {
        #[test]
        fn reflect_stays_in_range(i in -10_000i64..10_000, n in 1u32..500) {
            prop_assert!(reflect_101(i, n) < n as usize);
        }

        #[test]
        fn padding_preserves_the_interior(w in 1u32..9, h in 1u32..9, t in 0u32..12, b in 0u32..12, l in 0u32..12, r in 0u32..12) {
            let img = ramp(w, h, 2);
            let padded = img.pad_reflect(t, b, l, r).unwrap();
            prop_assert_eq!(padded.crop(l, t, w, h).unwrap(), img);
        }
    }
}
