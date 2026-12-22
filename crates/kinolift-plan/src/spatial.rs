//! Spatial planning: cover a frame with equally sized, overlapping tiles when
//! the whole frame does not fit in memory, and feather their edges so the
//! stitched result has no seams.

use crate::PlanError;
use crate::blend::Crossfade;
use serde::{Deserialize, Serialize};

/// A run of pixels along one axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    /// First pixel (inclusive), in source pixels.
    pub start: u32,
    /// Length in source pixels.
    pub len: u32,
    /// Pixels at the start shared with the previous span.
    pub lead: u32,
    /// Pixels at the end shared with the next span.
    pub tail: u32,
}

impl Span {
    /// End pixel (exclusive).
    pub fn end(&self) -> u32 {
        self.start + self.len
    }

    /// Blend weight of each pixel along this span.
    pub fn weights(&self, crossfade: &Crossfade) -> Vec<f32> {
        crossfade.segment_weights(self.len, self.lead, self.tail)
    }

    /// The same span in output pixels for an integer upscale `factor`.
    #[must_use]
    pub fn scaled(&self, factor: u32) -> Span {
        Span {
            start: self.start * factor,
            len: self.len * factor,
            lead: self.lead * factor,
            tail: self.tail * factor,
        }
    }
}

/// Requested tile geometry, in source pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileSpec {
    /// Tile width.
    pub width: u32,
    /// Tile height.
    pub height: u32,
    /// Minimum pixels two neighbouring tiles share. Must be less than half a
    /// tile so every tile contributes pixels of its own.
    pub overlap: u32,
    /// Tile sides the model accepts must be multiples of this (1 = any).
    /// Tiles at the frame edge that are shorter than this are padded by the
    /// executor (see [`TilePlan::padded`]).
    pub align: u32,
}

/// A grid of tiles covering a frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TilePlan {
    /// Frame width in source pixels.
    pub width: u32,
    /// Frame height in source pixels.
    pub height: u32,
    /// Alignment the model needs.
    pub align: u32,
    /// Column spans, left to right.
    pub columns: Vec<Span>,
    /// Row spans, top to bottom.
    pub rows: Vec<Span>,
}

/// One tile of a [`TilePlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tile {
    /// Row-major position in the plan.
    pub index: u32,
    /// Horizontal span.
    pub x: Span,
    /// Vertical span.
    pub y: Span,
}

impl TilePlan {
    /// Number of tiles.
    pub fn len(&self) -> usize {
        self.columns.len() * self.rows.len()
    }

    /// Whether the plan has no tiles (never true for a planned frame).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the frame is processed whole, without tiling.
    pub fn is_whole_frame(&self) -> bool {
        self.len() == 1
    }

    /// Tiles in row-major order.
    ///
    /// # Panics
    ///
    /// Panics if the plan has more than `u32::MAX` tiles, which no frame can.
    pub fn tiles(&self) -> impl Iterator<Item = Tile> + '_ {
        self.rows.iter().enumerate().flat_map(move |(r, y)| {
            self.columns.iter().enumerate().map(move |(c, x)| Tile {
                index: u32::try_from(r * self.columns.len() + c).expect("tile count fits u32"),
                x: *x,
                y: *y,
            })
        })
    }

    /// Size a tile must be padded to before it is fed to the model. A side
    /// whose padded length does not fit in `u32` (only possible for spans of
    /// nearly `u32::MAX` pixels) saturates at `u32::MAX`.
    pub fn padded(&self, tile: &Tile) -> (u32, u32) {
        let a = u64::from(self.align.max(1));
        let pad = |len: u32| u32::try_from(u64::from(len).div_ceil(a) * a).unwrap_or(u32::MAX);
        (pad(tile.x.len), pad(tile.y.len))
    }

    /// The blend weights of every column and row, in output pixels for an
    /// integer upscale `factor`, normalised so that the weights of all tiles
    /// covering a pixel sum to one (see [`normalized_weights`]).
    ///
    /// Tiles form a full grid and their weights are separable, so the weight
    /// of the tile in column `c` and row `r` at output pixel `(x, y)` is
    /// `columns[c][x - start] * rows[r][y - start]`, and the weights at any
    /// pixel sum to one because each axis does.
    pub fn blend_weights(&self, crossfade: &Crossfade, factor: u32) -> BlendWeights {
        let scaled =
            |spans: &[Span]| -> Vec<Span> { spans.iter().map(|s| s.scaled(factor)).collect() };
        BlendWeights {
            columns: normalized_weights(&scaled(&self.columns), crossfade),
            rows: normalized_weights(&scaled(&self.rows), crossfade),
        }
    }

    /// Source pixels the model processes, overlap and padding included,
    /// relative to the frame (1.0 means no overhead).
    pub fn overhead(&self) -> f64 {
        let work: u64 = self
            .tiles()
            .map(|t| {
                let (w, h) = self.padded(&t);
                u64::from(w) * u64::from(h)
            })
            .sum();
        let frame = u64::from(self.width) * u64::from(self.height);
        #[allow(
            clippy::cast_precision_loss,
            reason = "pixel counts of real frames are far below 2^53, where f64 is exact"
        )]
        let ratio = work as f64 / frame.max(1) as f64;
        ratio
    }
}

/// Per-axis blend weights of a [`TilePlan`], see [`TilePlan::blend_weights`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlendWeights {
    /// One weight per output pixel of each column span, left to right.
    pub columns: Vec<Vec<f32>>,
    /// One weight per output pixel of each row span, top to bottom.
    pub rows: Vec<Vec<f32>>,
}

/// The blend weights of every span of one axis ([`Span::weights`]), each
/// divided by the total weight all spans give that sample, so the weights
/// covering any sample sum to one.
///
/// With pairwise overlaps (no sample covered by three spans) the totals are
/// already exactly one in `f32`, and the weights come back unchanged, bit for
/// bit. Where three or more spans overlap (an overlap of more than half a
/// span), the raw weights sum to slightly more or less than one, and this
/// division is what keeps such a plan from brightening or darkening those
/// bands. Totals are summed in span order, so the result is deterministic.
///
/// Spans may come in any order and need not cover every sample; a sample no
/// span covers simply has no weight.
pub fn normalized_weights(spans: &[Span], crossfade: &Crossfade) -> Vec<Vec<f32>> {
    let raw: Vec<Vec<f32>> = spans.iter().map(|s| s.weights(crossfade)).collect();
    let end = spans.iter().map(|s| s.end() as usize).max().unwrap_or(0);
    let mut total = vec![0.0f32; end];
    for (span, weights) in spans.iter().zip(&raw) {
        let start = span.start as usize;
        for (t, &w) in total[start..start + weights.len()].iter_mut().zip(weights) {
            *t += w;
        }
    }
    spans
        .iter()
        .zip(raw)
        .map(|(span, mut weights)| {
            let start = span.start as usize;
            for (w, &t) in weights.iter_mut().zip(&total[start..]) {
                // Dividing by a total of exactly one (every pairwise overlap)
                // is exact. A covered sample always has a positive total;
                // the guard only keeps a malformed span list from making NaN.
                if t > 0.0 {
                    *w /= t;
                }
            }
            weights
        })
        .collect()
}

/// Evenly spaced, equally long spans covering `len` pixels with at least
/// `overlap` shared pixels between neighbours.
///
/// The span count is the fewest that tiles of at most `tile` pixels allow;
/// the span length is then shrunk to the shortest `align`-multiple that still
/// covers the axis with that count, so no compute is spent on needless
/// overlap (a 1080-pixel axis with 512-pixel tiles gets three 392-pixel
/// spans, not three 512-pixel ones).
pub(crate) fn plan_axis(len: u32, tile: u32, overlap: u32, align: u32) -> Vec<Span> {
    if len <= tile {
        return vec![Span {
            start: 0,
            len,
            lead: 0,
            tail: 0,
        }];
    }
    debug_assert!(
        u64::from(overlap) * 2 < u64::from(tile),
        "overlap {overlap} must be under half of tile {tile}"
    );
    // Computed in u64: `len + (n - 1) * overlap` can exceed u32 for axes
    // longer than 2^31 pixels.
    let (len64, tile64, overlap64) = (u64::from(len), u64::from(tile), u64::from(overlap));
    let align = u64::from(align.max(1));
    let n = (len64 - overlap64).div_ceil(tile64 - overlap64);
    let balanced = (len64 + (n - 1) * overlap64).div_ceil(n);
    let span = (balanced.div_ceil(align) * align).min(tile64);
    let room = len64 - span;
    let gaps = n - 1;
    let starts: Vec<u64> = (0..n)
        .map(|i| {
            // Rounded i * room / gaps, exact in integers; u128 because
            // `i * room` can pass 2^64 for long axes cut into tiny spans.
            let s =
                (2 * u128::from(i) * u128::from(room) + u128::from(gaps)) / (2 * u128::from(gaps));
            u64::try_from(s).expect("a start is at most room, below 2^32")
        })
        .collect();
    let to_u32 = |v: u64| u32::try_from(v).expect("spans lie inside an axis of u32 length");
    (0..starts.len())
        .map(|i| {
            let start = starts[i];
            let lead = if i == 0 {
                0
            } else {
                starts[i - 1] + span - start
            };
            let tail = if i + 1 == starts.len() {
                0
            } else {
                start + span - starts[i + 1]
            };
            Span {
                start: to_u32(start),
                len: to_u32(span),
                lead: to_u32(lead),
                tail: to_u32(tail),
            }
        })
        .collect()
}

/// Cover a `width` x `height` frame with tiles.
///
/// Tile sides are rounded down to multiples of `spec.align`.
///
/// # Errors
///
/// Fails on an empty frame, a tile smaller than one alignment step, or an
/// overlap of half a tile or more.
pub fn plan_tiles(width: u32, height: u32, spec: &TileSpec) -> Result<TilePlan, PlanError> {
    if width == 0 || height == 0 {
        return Err(PlanError::Empty("frame has no pixels"));
    }
    let align = spec.align.max(1);
    let tile_w = spec.width / align * align;
    let tile_h = spec.height / align * align;
    if tile_w == 0 || tile_h == 0 {
        return Err(PlanError::Empty("tile is smaller than one alignment step"));
    }
    for side in [tile_w, tile_h] {
        // Widened: `2 * overlap` overflows u32 for overlaps of 2^31 or more.
        if u64::from(spec.overlap) * 2 >= u64::from(side) {
            return Err(PlanError::OverlapTooLarge {
                overlap: spec.overlap,
                length: side,
            });
        }
    }
    Ok(TilePlan {
        width,
        height,
        align,
        columns: plan_axis(width, tile_w, spec.overlap, align),
        rows: plan_axis(height, tile_h, spec.overlap, align),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blend::Ramp;
    use proptest::prelude::*;

    #[test]
    fn whole_frame_when_it_fits() {
        let spec = TileSpec {
            width: 1024,
            height: 1024,
            overlap: 64,
            align: 8,
        };
        let plan = plan_tiles(720, 576, &spec).unwrap();
        assert!(plan.is_whole_frame());
        let t = plan.tiles().next().unwrap();
        assert_eq!(plan.padded(&t), (720, 576));
    }

    #[test]
    fn pads_edge_tiles_to_alignment() {
        let spec = TileSpec {
            width: 512,
            height: 512,
            overlap: 32,
            align: 64,
        };
        let plan = plan_tiles(500, 300, &spec).unwrap();
        let t = plan.tiles().next().unwrap();
        assert_eq!(plan.padded(&t), (512, 320));
    }

    #[test]
    fn tiles_are_uniform_and_reach_both_edges() {
        let spec = TileSpec {
            width: 512,
            height: 512,
            overlap: 48,
            align: 8,
        };
        let plan = plan_tiles(1920, 1080, &spec).unwrap();
        assert_eq!(plan.columns.first().unwrap().start, 0);
        assert_eq!(plan.columns.last().unwrap().end(), 1920);
        assert_eq!(plan.rows.last().unwrap().end(), 1080);
        // Five columns and three rows, each balanced to the shortest aligned
        // length that still covers the frame: 424 x 392 instead of 512 x 512.
        assert_eq!((plan.columns.len(), plan.rows.len()), (5, 3));
        assert!(plan.columns.iter().all(|s| s.len == 424));
        assert!(plan.rows.iter().all(|s| s.len == 392));
        assert!(
            plan.overhead() > 1.0 && plan.overhead() < 1.25,
            "{}",
            plan.overhead()
        );
    }

    #[test]
    fn rejects_bad_specs() {
        let ok = TileSpec {
            width: 64,
            height: 64,
            overlap: 8,
            align: 1,
        };
        assert!(plan_tiles(0, 10, &ok).is_err());
        assert!(plan_tiles(10, 10, &TileSpec { width: 0, ..ok }).is_err());
        assert!(plan_tiles(10, 10, &TileSpec { overlap: 32, ..ok }).is_err());
    }

    #[test]
    fn scaled_span_multiplies_everything() {
        let s = Span {
            start: 10,
            len: 64,
            lead: 8,
            tail: 4,
        };
        assert_eq!(
            s.scaled(4),
            Span {
                start: 40,
                len: 256,
                lead: 32,
                tail: 16
            }
        );
    }

    #[test]
    fn huge_overlaps_are_rejected_not_wrapped() {
        // `2 * overlap` used to wrap around for overlaps of 2^31 and more,
        // accepting a plan that left most of the frame uncovered.
        for overlap in [1 << 31, (1 << 31) + 7, u32::MAX] {
            let spec = TileSpec {
                width: 512,
                height: 512,
                overlap,
                align: 1,
            };
            assert!(
                matches!(
                    plan_tiles(1920, 1080, &spec),
                    Err(PlanError::OverlapTooLarge { .. })
                ),
                "overlap {overlap}"
            );
        }
    }

    #[test]
    fn padded_sizes_saturate_instead_of_wrapping() {
        // plan_tiles never makes such a span (sides are aligned or fit in an
        // aligned tile), but a plan's fields are public.
        let whole = |len| Span {
            start: 0,
            len,
            lead: 0,
            tail: 0,
        };
        let plan = TilePlan {
            width: u32::MAX,
            height: 1,
            align: 64,
            columns: vec![whole(u32::MAX)],
            rows: vec![whole(1)],
        };
        let tile = plan.tiles().next().unwrap();
        assert_eq!(plan.padded(&tile), (u32::MAX, 64));
    }

    fn sums(spans: &[Span], weights: &[Vec<f32>]) -> Vec<f64> {
        let end = spans.iter().map(|s| s.end() as usize).max().unwrap_or(0);
        let mut total = vec![0.0f64; end];
        for (s, w) in spans.iter().zip(weights) {
            for (i, &v) in w.iter().enumerate() {
                total[s.start as usize + i] += f64::from(v);
            }
        }
        total
    }

    #[test]
    fn normalised_weights_fix_three_way_overlaps() {
        // 17-pixel tiles with an 8-pixel overlap on a 27-pixel axis: the
        // middle tile shares pixels with both neighbours at once.
        let spans = plan_axis(27, 17, 8, 1);
        assert_eq!(spans.len(), 3);
        assert!(spans.iter().any(|s| s.lead + s.tail > s.len), "{spans:?}");
        let cf = Crossfade::default();
        let raw: Vec<Vec<f32>> = spans.iter().map(|s| s.weights(&cf)).collect();
        let worst_raw = sums(&spans, &raw)
            .iter()
            .fold(0.0f64, |m, t| m.max((t - 1.0).abs()));
        assert!(
            worst_raw > 1e-4,
            "raw weights already sum to one: {worst_raw}"
        );
        let normalised = normalized_weights(&spans, &cf);
        for (p, t) in sums(&spans, &normalised).iter().enumerate() {
            assert!((t - 1.0).abs() < 1e-6, "pixel {p}: {t}");
        }
    }

    #[test]
    fn blend_weights_cover_a_frame_with_one() {
        let plan = plan_tiles(
            300,
            200,
            &TileSpec {
                width: 96,
                height: 64,
                overlap: 30,
                align: 1,
            },
        )
        .unwrap();
        let factor = 2;
        let bw = plan.blend_weights(&Crossfade::default(), factor);
        let (w, h) = (300 * factor as usize, 200 * factor as usize);
        let mut total = vec![0.0f64; w * h];
        for tile in plan.tiles() {
            let (x, y) = (tile.x.scaled(factor), tile.y.scaled(factor));
            let col = &bw.columns[tile.index as usize % plan.columns.len()];
            let row = &bw.rows[tile.index as usize / plan.columns.len()];
            for (j, &wy) in row.iter().enumerate() {
                for (i, &wx) in col.iter().enumerate() {
                    total[(y.start as usize + j) * w + x.start as usize + i] +=
                        f64::from(wx) * f64::from(wy);
                }
            }
        }
        assert!(total.iter().all(|t| (t - 1.0).abs() < 1e-5));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(3000))]

        /// Every pixel is covered with positive total weight, tiles stay in
        /// the frame, neighbours share at least the requested overlap, and
        /// feathers only fall where the neighbour covers.
        #[test]
        fn axis_plans_cover_every_pixel(
            len in 1u32..5000,
            tile in 2u32..1200,
            overlap_frac in 0.0f64..0.49,
            trim in 0u32..8,
            align in 1u32..65,
        ) {
            let tile = tile / align * align;
            prop_assume!(tile > 0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a fraction of a u32 tile side")]
            let overlap = (f64::from(tile) * overlap_frac) as u32;
            prop_assume!(2 * overlap < tile);
            let spans = plan_axis(len, tile, overlap, align);
            if spans.len() > 1 {
                for s in &spans {
                    prop_assert!(s.len.is_multiple_of(align) && s.len <= tile, "len {} align {}", s.len, align);
                }
            }
            let cf = Crossfade { ramp: Ramp::Cosine, trim };
            let mut weight = vec![0.0f64; len as usize];
            for s in &spans {
                prop_assert!(s.end() <= len);
                for (i, w) in s.weights(&cf).into_iter().enumerate() {
                    weight[(s.start as usize) + i] += f64::from(w);
                }
            }
            prop_assert_eq!(spans[0].start, 0);
            prop_assert_eq!(spans.last().unwrap().end(), len);
            for pair in spans.windows(2) {
                prop_assert!(pair[1].start > pair[0].start);
                prop_assert_eq!(pair[0].tail, pair[1].lead);
                prop_assert_eq!(pair[0].end() - pair[1].start, pair[0].tail);
                prop_assert!(pair[0].tail >= overlap, "overlap {} < {}", pair[0].tail, overlap);
            }
            for (p, w) in weight.iter().enumerate() {
                prop_assert!(*w > 0.0, "pixel {p} uncovered");
            }
            // Normalising changes nothing, bit for bit, when every overlap
            // is pairwise, and makes every pixel sum to one otherwise.
            let normalised = normalized_weights(&spans, &cf);
            if spans.iter().all(|s| s.lead + s.tail <= s.len) {
                for (s, n) in spans.iter().zip(&normalised) {
                    prop_assert_eq!(&s.weights(&cf), n);
                }
            }
            for (p, t) in sums(&spans, &normalised).iter().enumerate() {
                prop_assert!((t - 1.0).abs() < 1e-5, "pixel {p}: {t}");
            }
        }

        /// The same invariants on axes and overlaps anywhere in the u32
        /// range (spans per axis kept small so the plan fits in memory):
        /// no arithmetic overflows and the spans tile the axis exactly.
        #[test]
        fn axis_plans_hold_across_the_u32_range(
            len in 1u32..=u32::MAX,
            parts in 1u32..48,
            jitter in 0u32..1000,
            overlap_frac in 0.0f64..0.4999,
            align in 1u32..65,
        ) {
            let tile = (len / parts).saturating_add(jitter).max(2);
            let tile = (tile / align * align).max(align).max(2);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a fraction of a u32 tile side")]
            let overlap = (f64::from(tile) * overlap_frac) as u32;
            prop_assume!(u64::from(overlap) * 2 < u64::from(tile));
            let spec = TileSpec { width: tile, height: tile, overlap, align };
            let plan = plan_tiles(len, 1, &spec);
            prop_assert!(plan.is_ok(), "{:?}", plan);
            let spans = plan_axis(len, tile, overlap, align);
            prop_assert_eq!(spans[0].start, 0);
            prop_assert_eq!(u64::from(spans.last().unwrap().start) + u64::from(spans.last().unwrap().len), u64::from(len));
            for s in &spans {
                prop_assert!(s.len <= tile.max(len.min(tile)));
                prop_assert!(u64::from(s.start) + u64::from(s.len) <= u64::from(len));
                prop_assert!(u64::from(s.lead) + u64::from(s.tail) <= 2 * u64::from(s.len));
            }
            for pair in spans.windows(2) {
                prop_assert!(pair[1].start > pair[0].start);
                prop_assert_eq!(pair[0].tail, pair[1].lead);
                prop_assert_eq!(pair[0].end() - pair[1].start, pair[0].tail);
                prop_assert!(pair[0].tail >= overlap);
            }
        }
    }
}
