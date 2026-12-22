//! Memory budgeting: pick how many frames and how large a tile to process at
//! once so a job fits the memory the device actually has, and learn from
//! every run so the next estimate is tighter.
//!
//! The cost of one model call is modelled as `fixed + per_unit * width *
//! height * frames`: weights and workspace, plus activations that grow with
//! the pixels processed together. The coefficients start from a conservative
//! table and are corrected by measured peaks (see [`CostModel::observe`]).
//! An out-of-memory error is never fatal: the executor reports it, the
//! planner shrinks the work (see [`shrink`]) and the chunk is retried.

use crate::spatial::plan_axis;
use serde::{Deserialize, Serialize};

/// Estimated memory cost of one model call.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CostModel {
    /// Bytes that do not depend on the work size (weights, workspace).
    pub fixed_bytes: u64,
    /// Bytes per source pixel per frame processed together.
    pub bytes_per_unit: f64,
}

impl CostModel {
    /// Estimated peak bytes for `width` x `height` x `frames`.
    pub fn estimate(&self, width: u32, height: u32, frames: u32) -> u64 {
        let units = f64::from(width) * f64::from(height) * f64::from(frames);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a non-negative byte count far below u64::MAX for any real frame"
        )]
        let variable = (units * self.bytes_per_unit).ceil() as u64;
        self.fixed_bytes.saturating_add(variable)
    }

    /// Correct the model with a measured peak. Estimates only ever grow from
    /// observations, so a lucky run cannot talk the planner into an
    /// out-of-memory crash later; use a fresh model to forget old peaks.
    pub fn observe(&mut self, width: u32, height: u32, frames: u32, peak_bytes: u64) {
        let units = f64::from(width) * f64::from(height) * f64::from(frames);
        if units <= 0.0 || peak_bytes <= self.fixed_bytes {
            return;
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "memory sizes below 9 PB are exact in f64"
        )]
        let per_unit = (peak_bytes - self.fixed_bytes) as f64 / units;
        if per_unit > self.bytes_per_unit {
            self.bytes_per_unit = per_unit;
        }
    }

    /// Largest number of pixels (width x height) that fits `budget` bytes for
    /// `frames` frames, or 0 if not even the fixed cost fits.
    pub fn max_pixels(&self, budget: u64, frames: u32) -> u64 {
        if budget <= self.fixed_bytes || frames == 0 {
            return 0;
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "memory sizes below 9 PB are exact in f64"
        )]
        let room = (budget - self.fixed_bytes) as f64;
        let per_pixel = self.bytes_per_unit * f64::from(frames);
        if per_pixel <= 0.0 {
            return u64::MAX;
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "non-negative, and a pixel count fits in u64; the cast only drops the fraction"
        )]
        let pixels = (room / per_pixel).floor() as u64;
        pixels
    }
}

/// Size of the work unit chosen for a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileSize {
    /// Tile width in source pixels.
    pub width: u32,
    /// Tile height in source pixels.
    pub height: u32,
}

impl TileSize {
    /// Whether this covers a `w` x `h` frame in one piece.
    pub fn covers(&self, w: u32, h: u32) -> bool {
        self.width >= w && self.height >= h
    }
}

fn align_down(v: u64, align: u32) -> u64 {
    let a = u64::from(align.max(1));
    v / a * a
}

fn align_up(v: u32, align: u32) -> u64 {
    let a = u64::from(align.max(1));
    u64::from(v).div_ceil(a) * a
}

fn clamp_u32(v: u64) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

/// Pixels processed along one axis when `len` pixels are cut into spans of
/// at most `tile`, and the number of spans.
fn axis_work(len: u32, tile: u32, overlap: u32, align: u32) -> (u64, u64) {
    let spans = plan_axis(len, tile, overlap, align);
    let work = spans.iter().map(|s| u64::from(s.len)).sum();
    (work, spans.len() as u64)
}

/// Tile geometry a memory budget allows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitParams {
    /// Tile sides must be multiples of this unless they span the frame.
    pub align: u32,
    /// Pixels neighbouring tiles share.
    pub overlap: u32,
    /// Smallest tile side worth running; below it the job does not fit.
    pub min_side: u32,
}

/// The tile for a `width` x `height` frame that fits `budget` bytes for
/// `frames` frames and costs the least compute.
///
/// Candidates are the whole frame, full-height strips, full-width strips and
/// squares, each as large as the budget allows; the one that processes the
/// fewest pixels in total (overlap included) wins, ties going to fewer tiles.
/// Returns `None` when no candidate reaches `min_side`.
pub fn fit_tile(
    budget: u64,
    cost: &CostModel,
    width: u32,
    height: u32,
    frames: u32,
    params: FitParams,
) -> Option<TileSize> {
    let FitParams {
        align,
        overlap,
        min_side,
    } = params;
    let pixels = cost.max_pixels(budget, frames);
    // Sides that span a whole axis are padded up to the alignment by the
    // executor, so budget for the padded size.
    let (full_w, full_h) = (align_up(width, align), align_up(height, align));
    // Both sides can reach 2^32 after alignment, so their product needs u128.
    if u128::from(pixels) >= u128::from(full_w) * u128::from(full_h) {
        return Some(TileSize { width, height });
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "the square root of a u64 pixel count is non-negative and far below 2^53"
    )]
    let side = align_down((pixels as f64).sqrt().floor() as u64, align);
    let strip_w = align_down(pixels / full_h, align);
    let strip_h = align_down(pixels / full_w, align);
    let candidates = [
        (strip_w, u64::from(height)),
        (u64::from(width), strip_h),
        (side, side),
    ];

    // A side that tiles its axis must leave room for the overlap and be worth
    // running; a side that spans the whole axis is always fine.
    let usable = |s: u64, full: u32| -> bool {
        s >= u64::from(full) || (s >= u64::from(min_side.max(1)) && s > 2 * u64::from(overlap))
    };
    candidates
        .into_iter()
        .filter(|&(w, h)| w > 0 && h > 0 && usable(w, width) && usable(h, height))
        .map(|(w, h)| TileSize {
            width: clamp_u32(w.min(u64::from(width))),
            height: clamp_u32(h.min(u64::from(height))),
        })
        .min_by_key(|t| {
            let (work_x, n_x) = axis_work(width, t.width, overlap, align);
            let (work_y, n_y) = axis_work(height, t.height, overlap, align);
            (
                u128::from(work_x) * u128::from(work_y),
                u128::from(n_x) * u128::from(n_y),
            )
        })
}

/// The chosen frames-per-batch and tile size for a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchFit {
    /// Frames processed together.
    pub frames: u32,
    /// Tile processed per call.
    pub tile: TileSize,
}

/// Choose frames-per-batch and tile size together. Temporal context matters
/// more than tile size for temporal models (it is what removes flicker), so
/// the longest batch from `frame_options` whose tile is at least
/// `comfortable_side` (or the whole frame) wins. If none reaches that, the
/// option with the largest tile area wins, ties going to more frames.
///
/// `frame_options` lists acceptable batch lengths in any order.
pub fn fit_batch(
    budget: u64,
    cost: &CostModel,
    width: u32,
    height: u32,
    frame_options: &[u32],
    params: FitParams,
    comfortable_side: u32,
) -> Option<BatchFit> {
    let mut options: Vec<u32> = frame_options.iter().copied().filter(|&f| f > 0).collect();
    options.sort_unstable_by(|a, b| b.cmp(a));
    options.dedup();

    let fits: Vec<BatchFit> = options
        .iter()
        .filter_map(|&frames| {
            fit_tile(budget, cost, width, height, frames, params)
                .map(|tile| BatchFit { frames, tile })
        })
        .collect();

    let comfortable = |f: &BatchFit| {
        f.tile.covers(width, height)
            || f.tile.width.min(f.tile.height) >= comfortable_side.min(width).min(height)
    };
    if let Some(best) = fits.iter().find(|f| comfortable(f)) {
        return Some(*best);
    }
    fits.into_iter()
        .max_by_key(|f| (u64::from(f.tile.width) * u64::from(f.tile.height), f.frames))
}

/// The next smaller work unit after an out-of-memory error: about 60% of the
/// area, aligned. Returns `None` once the tile cannot shrink below
/// `min_side`, which means the job cannot run on this device at this
/// precision and the caller must say so clearly.
pub fn shrink(tile: TileSize, align: u32, min_side: u32) -> Option<TileSize> {
    let scale = |v: u32| -> u64 {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "three quarters of a u32 side is non-negative and fits in u64"
        )]
        let s = (f64::from(v) * 0.775).floor() as u64;
        align_down(s, align)
    };
    let (w, h) = (scale(tile.width), scale(tile.height));
    let min_side = u64::from(min_side.max(1));
    if w < min_side || h < min_side {
        return None;
    }
    Some(TileSize {
        width: clamp_u32(w),
        height: clamp_u32(h),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;
    const P: FitParams = FitParams {
        align: 16,
        overlap: 32,
        min_side: 128,
    };

    fn cost() -> CostModel {
        // About 6 GB of weights and 1 KB per pixel-frame of activations.
        CostModel {
            fixed_bytes: 6 * GB,
            bytes_per_unit: 1024.0,
        }
    }

    #[test]
    fn whole_frame_when_budget_allows() {
        let t = fit_tile(64 * GB, &cost(), 1920, 1080, 5, P).unwrap();
        assert_eq!(
            t,
            TileSize {
                width: 1920,
                height: 1080
            }
        );
    }

    #[test]
    fn strips_when_they_cost_less_than_squares() {
        // Budget for ~ 720 x 1088 pixels at 5 frames: full-height strips beat
        // 880 px squares (3 tiles instead of 6, half the pixels processed).
        let c = cost();
        let budget = c.estimate(720, 1088, 5);
        let t = fit_tile(budget, &c, 1920, 1080, 5, P).unwrap();
        assert_eq!(t.height, 1080);
        assert!(
            t.width <= 720 && t.width.is_multiple_of(16) && t.width >= 704,
            "{t:?}"
        );
        assert!(c.estimate(t.width, 1088, 5) <= budget);
    }

    #[test]
    fn squares_when_tight_and_none_when_impossible() {
        let c = cost();
        let budget = c.estimate(400, 400, 9);
        let t = fit_tile(budget, &c, 1920, 1080, 9, P).unwrap();
        assert!(c.estimate(t.width, t.height, 9) <= budget);
        assert!(t.width < 1920 && t.height < 1080);
        assert!(fit_tile(5 * GB, &c, 1920, 1080, 9, P).is_none());
    }

    #[test]
    fn every_fit_respects_the_budget() {
        let c = cost();
        for mb in (6200..40_000).step_by(733) {
            let budget = mb * (1 << 20);
            for (w, h) in [(1920, 1080), (720, 480), (3840, 2160), (640, 2000)] {
                for frames in [1, 5, 21, 81] {
                    if let Some(t) = fit_tile(budget, &c, w, h, frames, P) {
                        let pw = if t.width == w {
                            align_up(w, 16)
                        } else {
                            u64::from(t.width)
                        };
                        let ph = if t.height == h {
                            align_up(h, 16)
                        } else {
                            u64::from(t.height)
                        };
                        let need = c.estimate(clamp_u32(pw), clamp_u32(ph), frames);
                        assert!(
                            need <= budget,
                            "{w}x{h}x{frames}: {t:?} needs {need} > {budget}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn batch_prefers_temporal_context_when_tiles_stay_comfortable() {
        let c = cost();
        let budget = c.estimate(1024, 1024, 21);
        let fit = fit_batch(budget, &c, 1920, 1080, &[5, 9, 21, 41, 81], P, 512).unwrap();
        // 81 frames still leaves tiles of at least 512 px.
        assert_eq!(fit.frames, 81);
        assert!(fit.tile.width.min(fit.tile.height) >= 512, "{fit:?}");
        assert!(c.estimate(fit.tile.width, fit.tile.height, fit.frames) <= budget);
    }

    #[test]
    fn batch_falls_back_to_largest_area() {
        let c = cost();
        let budget = c.estimate(300, 300, 5);
        let fit = fit_batch(budget, &c, 1920, 1080, &[5, 9, 21], P, 512).unwrap();
        assert_eq!(fit.frames, 5);
    }

    #[test]
    fn observe_only_grows() {
        let mut c = cost();
        c.observe(512, 512, 5, 8 * GB);
        let grown = c.bytes_per_unit;
        assert!(grown > 1024.0);
        c.observe(512, 512, 5, 6 * GB + 1);
        assert!((c.bytes_per_unit - grown).abs() < f64::EPSILON);
    }

    #[test]
    fn fits_do_not_overflow_on_the_largest_frames() {
        // Aligned sides reach 2^32, whose square does not fit in u64.
        let free = CostModel {
            fixed_bytes: 0,
            bytes_per_unit: 0.0,
        };
        let t = fit_tile(u64::MAX, &free, u32::MAX, u32::MAX, 1, P).unwrap();
        assert_eq!((t.width, t.height), (u32::MAX, u32::MAX));
        // A real budget on the same frame tiles it instead.
        let t = fit_tile(64 * GB, &cost(), u32::MAX, u32::MAX, 1, P).unwrap();
        assert!(t.width < u32::MAX && t.height < u32::MAX, "{t:?}");
    }

    #[test]
    fn shrink_reduces_area_and_stops() {
        let t = TileSize {
            width: 1024,
            height: 1024,
        };
        let s = shrink(t, 16, 128).unwrap();
        assert!(s.width < 1024 && s.width.is_multiple_of(16));
        let mut cur = t;
        let mut steps = 0;
        while let Some(n) = shrink(cur, 16, 128) {
            cur = n;
            steps += 1;
            assert!(steps < 64);
        }
        assert!(cur.width >= 128);
    }
}
