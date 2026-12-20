//! An owned ncnn `Mat` of fp32 samples.
//!
//! The safe API only ever hands out mats whose storage ncnn allocated and reference-counts, and
//! that no other mat shares: [`Mat::new`] allocates fresh storage, and extraction
//! (`kl_extractor_extract` in the shim) copies any blob ncnn would otherwise return by reference
//! (the input, a `Split` output, another extracted output).
//! `ncnn_mat_create_external_*` is bound in the sys crate but not wrapped here, for two reasons:
//! ncnn pads every channel plane to a 16-byte boundary (`cstep`), so contiguous CHW data is only
//! laid out correctly when `w * h` is a multiple of 4; and ncnn may run in-place layers directly
//! on an input blob it believes it owns. Copying into an ncnn-owned mat costs one memcpy per tile,
//! which is negligible next to inference.

#![allow(unsafe_code, reason = "FFI to ncnn_mat_t")]

use kinolift_ncnn_sys as sys;

use crate::error::{Error, Result};
use crate::image::PlanarImage;

/// An owned, 3-D (`c × h × w`), fp32, elempack-1 ncnn mat.
///
/// # Thread safety
///
/// `Mat` is `Send` and `Sync`. Its storage is a heap block with an atomic reference count
/// (`NCNN_XADD`) that no other reachable mat shares (see the module docs); nothing in it is tied
/// to the creating thread, and every method that mutates samples takes `&mut self`, while
/// `&self` methods only read.
#[derive(Debug)]
pub struct Mat {
    raw: sys::ncnn_mat_t,
}

// SAFETY: see the type-level documentation: heap storage, atomic refcount, no thread affinity.
unsafe impl Send for Mat {}
// SAFETY: shared references only read the samples and the immutable shape fields.
unsafe impl Sync for Mat {}

impl Mat {
    /// Allocate a zero-filled `w × h × c` mat (padding between planes included). Prefer
    /// [`Mat::from_image`]; this exists for callers that fill planes themselves.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidShape`] for zero or oversized dimensions, [`Error::OutOfMemory`] when
    /// allocation fails.
    pub fn new(width: u32, height: u32, channels: u32) -> Result<Self> {
        // Validate through PlanarImage's rules without allocating a vector.
        let side_ok = |v: u32| (1..=crate::image::MAX_SIDE).contains(&v);
        if !side_ok(width) || !side_ok(height) || !(1..=4).contains(&channels) {
            return Err(Error::InvalidShape(format!(
                "mat {width}x{height}x{channels}"
            )));
        }
        let (w, h, c) = (to_i32(width), to_i32(height), to_i32(channels));
        // SAFETY: positive dimensions; the shim returns null instead of a storage-less mat.
        let raw = unsafe { sys::kl_mat_create_3d(w, h, c) };
        if raw.is_null() {
            return Err(Error::OutOfMemory {
                context: "allocating an input mat",
            });
        }
        let mut mat = Self { raw };
        // ncnn leaves the padding between planes uninitialised; zero everything so no
        // uninitialised memory is ever readable through the safe API.
        for ch in 0..channels {
            mat.plane_with_padding_mut(ch).fill(0.0);
        }
        Ok(mat)
    }

    /// Copy a planar image into a new mat.
    ///
    /// # Errors
    ///
    /// As [`Mat::new`].
    pub fn from_image(image: &PlanarImage) -> Result<Self> {
        let mut mat = Self::new(image.width(), image.height(), image.channels())?;
        for c in 0..image.channels() {
            mat.plane_mut(c).copy_from_slice(image.plane(c));
        }
        Ok(mat)
    }

    /// Take ownership of a mat returned by ncnn (for example from extraction).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidShape`] unless it is a non-empty 3-D fp32 mat with elempack 1 and at most
    /// four channels (extraction with type 0 always converts to that). The mat is destroyed on
    /// error.
    ///
    /// # Safety
    ///
    /// `raw` must be a live mat created by ncnn that nothing else will destroy.
    pub(crate) unsafe fn from_raw(raw: sys::ncnn_mat_t) -> Result<Self> {
        let mat = Self { raw };
        // SAFETY: raw is live per the caller's contract.
        let (dims, w, h, c, elemsize, elempack, data) = unsafe {
            (
                sys::ncnn_mat_get_dims(raw),
                sys::ncnn_mat_get_w(raw),
                sys::ncnn_mat_get_h(raw),
                sys::ncnn_mat_get_c(raw),
                sys::ncnn_mat_get_elemsize(raw),
                sys::ncnn_mat_get_elempack(raw),
                sys::ncnn_mat_get_data(raw),
            )
        };
        let side_ok = |v: i32| v > 0 && v.unsigned_abs() <= crate::image::MAX_SIDE;
        if dims != 3
            || elemsize != 4
            || elempack != 1
            || data.is_null()
            || !side_ok(w)
            || !side_ok(h)
            || !(1..=4).contains(&c)
        {
            return Err(Error::InvalidShape(format!(
                "ncnn returned dims={dims} w={w} h={h} c={c} elemsize={elemsize} elempack={elempack}; expected a 3-D fp32 image"
            )));
        }
        Ok(mat)
    }

    pub(crate) fn as_raw(&self) -> sys::ncnn_mat_t {
        self.raw
    }

    /// Width.
    pub fn width(&self) -> u32 {
        // SAFETY: self.raw is live.
        unsafe { sys::ncnn_mat_get_w(self.raw) }.unsigned_abs()
    }

    /// Height.
    pub fn height(&self) -> u32 {
        // SAFETY: self.raw is live.
        unsafe { sys::ncnn_mat_get_h(self.raw) }.unsigned_abs()
    }

    /// Channels.
    pub fn channels(&self) -> u32 {
        // SAFETY: self.raw is live.
        unsafe { sys::ncnn_mat_get_c(self.raw) }.unsigned_abs()
    }

    /// Samples between the starts of consecutive planes (≥ `w * h`, 16-byte aligned).
    pub fn cstep(&self) -> usize {
        // SAFETY: self.raw is live.
        unsafe { sys::ncnn_mat_get_cstep(self.raw) }
    }

    fn plane_len(&self) -> usize {
        self.width() as usize * self.height() as usize
    }

    fn channel_ptr(&self, c: u32) -> *mut f32 {
        assert!(c < self.channels(), "channel {c} of {}", self.channels());
        // SAFETY: self.raw is live and c is in range.
        unsafe { sys::ncnn_mat_get_channel_data(self.raw, to_i32(c)) }.cast::<f32>()
    }

    /// One plane's `w * h` samples.
    ///
    /// # Panics
    ///
    /// If `c >= channels`.
    pub fn plane(&self, c: u32) -> &[f32] {
        let ptr = self.channel_ptr(c);
        // SAFETY: ncnn guarantees each channel holds cstep >= w*h fp32 samples (elemsize 4,
        // elempack 1, checked at construction), suitably aligned; every sample was written
        // (zeroed in new(), produced by ncnn otherwise); the borrow of self keeps the storage
        // alive and prevents mutation through this Mat.
        unsafe { std::slice::from_raw_parts(ptr, self.plane_len()) }
    }

    /// One plane's `w * h` samples, mutable.
    ///
    /// # Panics
    ///
    /// If `c >= channels`.
    pub fn plane_mut(&mut self, c: u32) -> &mut [f32] {
        let len = self.plane_len();
        let ptr = self.channel_ptr(c);
        // SAFETY: as in plane(). &mut self gives exclusive access to this Mat, and no other Mat
        // reachable from safe code shares its storage: new() allocates fresh storage, the shim
        // hands out extracted mats that own theirs alone (kl_extractor_extract copies whatever
        // ncnn shares with the extractor, the input or another output), and a Mat given to an
        // extractor is moved into it, so safe code can no longer reach it while ncnn holds its
        // refcounted copy.
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }

    fn plane_with_padding_mut(&mut self, c: u32) -> &mut [f32] {
        let len = self.cstep();
        let ptr = self.channel_ptr(c);
        // SAFETY: each channel owns cstep samples; exclusive via &mut self.
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }

    /// Copy into a planar image.
    ///
    /// # Errors
    ///
    /// Never in practice (the shape was validated at construction); kept fallible for symmetry.
    pub fn to_image(&self) -> Result<PlanarImage> {
        let mut data = Vec::with_capacity(self.plane_len() * self.channels() as usize);
        for c in 0..self.channels() {
            data.extend_from_slice(self.plane(c));
        }
        PlanarImage::new(self.width(), self.height(), self.channels(), data)
    }
}

impl Drop for Mat {
    fn drop(&mut self) {
        // SAFETY: self.raw is owned by this Mat and destroyed exactly once; ncnn's refcount keeps
        // the storage alive for any extractor still holding a copy.
        unsafe { sys::ncnn_mat_destroy(self.raw) };
    }
}

fn to_i32(v: u32) -> i32 {
    // Callers validate against MAX_SIDE (1 << 15), far below i32::MAX.
    i32::try_from(v).unwrap_or(i32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_odd_sizes_despite_cstep_padding() {
        // 5x3 = 15 samples per plane, padded to cstep 16 by ncnn.
        #[allow(clippy::cast_precision_loss, reason = "small test values")]
        let img = PlanarImage::new(5, 3, 3, (0..45).map(|i| i as f32 * 0.5).collect()).unwrap();
        let mat = Mat::from_image(&img).unwrap();
        assert_eq!(mat.cstep(), 16);
        assert_eq!((mat.width(), mat.height(), mat.channels()), (5, 3, 3));
        assert_eq!(mat.to_image().unwrap(), img);
    }

    #[test]
    fn new_is_zeroed_and_validated() {
        let mat = Mat::new(3, 3, 1).unwrap();
        assert!(mat.plane(0).iter().all(|&v| v == 0.0));
        assert!(Mat::new(0, 3, 1).is_err());
        assert!(Mat::new(3, 3, 9).is_err());
        assert!(Mat::new(crate::image::MAX_SIDE + 1, 1, 1).is_err());
    }

    #[test]
    fn mats_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Mat>();
    }
}
