//! Weight curves that blend overlapping outputs (temporal chunks or spatial
//! tiles) without visible seams.
//!
//! Every overlap is described from the point of view of one segment: `lead`
//! samples at its start are shared with the previous segment and `tail`
//! samples at its end are shared with the next one. The weight of a sample is
//! the product of a rising curve over the lead and a falling curve over the
//! tail. Curves are sampled at sample centres, so inside an overlap a weight is
//! never exactly 0 or 1 (unless trimmed) and the rising and falling weights of
//! a shared sample always sum to exactly 1.
//!
//! Executors combine outputs as `sum(w_i * out_i) / sum(w_i)`. When overlaps
//! are pairwise (the usual case) the denominator is already 1; normalising
//! keeps the result correct when three or more segments overlap. For tile
//! grids, [`crate::TilePlan::blend_weights`] does the normalising up front,
//! per axis, so an executor can simply add `w_i * out_i`.

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Shape of the transition between two overlapping outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ramp {
    /// Straight line. Cheap, but its kinks at both ends can show as faint
    /// bands on smooth gradients.
    Linear,
    /// Raised cosine (half a Hann window). Zero slope at both ends, so the
    /// transition has no visible edge.
    #[default]
    Cosine,
}

impl Ramp {
    /// Weight of the incoming segment at sample `i` of a transition that is
    /// `len` samples long. The result lies strictly between 0 and 1.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `i >= len`.
    pub fn rise(self, i: u32, len: u32) -> f32 {
        debug_assert!(i < len, "sample {i} outside a transition of {len}");
        let x = (f64::from(i) + 0.5) / f64::from(len);
        let w = match self {
            Ramp::Linear => x,
            Ramp::Cosine => 0.5 - 0.5 * (PI * x).cos(),
        };
        #[allow(
            clippy::cast_possible_truncation,
            reason = "a weight between 0 and 1 needs no more than f32's precision"
        )]
        let w = w as f32;
        w
    }
}

/// How two overlapping outputs hand over to each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Crossfade {
    /// Curve used inside the transition.
    pub ramp: Ramp,
    /// Samples at each end of an overlap that are given entirely to the
    /// segment that has more context there. Models are least reliable at the
    /// edges of what they see, so trimming discards those samples instead of
    /// blending them in. Clamped to half the overlap.
    pub trim: u32,
}

impl Crossfade {
    /// Weight of the incoming (later) segment at sample `i` of an overlap of
    /// `len` samples. The outgoing segment gets `1.0 - incoming(i, len)`.
    pub fn incoming(&self, i: u32, len: u32) -> f32 {
        debug_assert!(i < len, "sample {i} outside an overlap of {len}");
        let trim = self.trim.min(len / 2);
        let core = len - 2 * trim;
        if i < trim {
            0.0
        } else if i >= trim + core {
            1.0
        } else {
            self.ramp.rise(i - trim, core)
        }
    }

    /// Weight of the outgoing (earlier) segment at sample `i` of an overlap.
    pub fn outgoing(&self, i: u32, len: u32) -> f32 {
        1.0 - self.incoming(i, len)
    }

    /// Weight of sample `i` of a segment that is `len` samples long and shares
    /// `lead` samples with its predecessor and `tail` samples with its
    /// successor.
    pub fn segment_weight(&self, i: u32, len: u32, lead: u32, tail: u32) -> f32 {
        debug_assert!(i < len);
        let mut w = 1.0;
        if i < lead {
            w *= self.incoming(i, lead);
        }
        let tail_start = len.saturating_sub(tail);
        if tail > 0 && i >= tail_start {
            w *= self.outgoing(i - tail_start, tail);
        }
        w
    }

    /// Weights of every sample of a segment, see [`Crossfade::segment_weight`].
    pub fn segment_weights(&self, len: u32, lead: u32, tail: u32) -> Vec<f32> {
        (0..len)
            .map(|i| self.segment_weight(i, len, lead, tail))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rise_is_symmetric_and_open() {
        for ramp in [Ramp::Linear, Ramp::Cosine] {
            for len in 1..40 {
                for i in 0..len {
                    let a = ramp.rise(i, len);
                    let b = ramp.rise(len - 1 - i, len);
                    assert!(a > 0.0 && a < 1.0, "{ramp:?} {i}/{len} = {a}");
                    assert!((a + b - 1.0).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn rise_is_monotonic() {
        for len in 2..64 {
            let w: Vec<f32> = (0..len).map(|i| Ramp::Cosine.rise(i, len)).collect();
            assert!(w.windows(2).all(|p| p[0] < p[1]));
        }
    }

    #[test]
    fn crossfade_sums_to_one_with_trim() {
        for trim in 0..6 {
            let cf = Crossfade {
                ramp: Ramp::Cosine,
                trim,
            };
            for len in 1..30 {
                for i in 0..len {
                    let s = cf.incoming(i, len) + cf.outgoing(i, len);
                    assert!((s - 1.0).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn trim_hands_edges_to_the_side_with_context() {
        let cf = Crossfade {
            ramp: Ramp::Cosine,
            trim: 2,
        };
        let w: Vec<f32> = (0..10).map(|i| cf.incoming(i, 10)).collect();
        assert_eq!(&w[..2], &[0.0, 0.0]);
        assert_eq!(&w[8..], &[1.0, 1.0]);
        assert!(w[2] > 0.0 && w[7] < 1.0);
    }

    #[test]
    fn full_trim_on_even_overlap_is_a_hard_cut_in_the_middle() {
        let cf = Crossfade {
            ramp: Ramp::Cosine,
            trim: 99,
        };
        let w: Vec<f32> = (0..4).map(|i| cf.incoming(i, 4)).collect();
        assert_eq!(w, vec![0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn segment_weights_are_one_in_the_interior() {
        let cf = Crossfade::default();
        let w = cf.segment_weights(20, 4, 6);
        assert!(w[4..14].iter().all(|&x| (x - 1.0).abs() < f32::EPSILON));
        assert!(w[..4].iter().all(|&x| x < 1.0));
        assert!(w[14..].iter().all(|&x| x < 1.0));
    }
}
