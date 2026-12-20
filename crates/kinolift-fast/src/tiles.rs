//! Pixels on their way through a tile: from the packed RGB48LE frame into a
//! model window, from the model's output into the fp32 frame accumulator,
//! and from the accumulator back to packed RGB48LE.

use crate::resample::AxisTaps;
use kinolift_engine::processor::BYTES_PER_PIXEL;
use kinolift_ncnn::PlanarImage;
use kinolift_plan::{
    BlendWeights, Crossfade, PlanError, Span, Tile, TilePlan, TileSpec, normalized_weights,
    plan_tiles,
};

/// How far a tile's model input reaches past the tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Window {
    /// Real frame pixels shown around a tile.
    pub context: u32,
    /// Mirror padding at the frame's edges (the model's own `pad`).
    pub border: u32,
}

/// One side of a tile's model input: real pixels, then mirrored ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Reach {
    pub real: u32,
    pub mirrored: u32,
}

impl Reach {
    pub(crate) fn total(self) -> u32 {
        self.real + self.mirrored
    }
}

impl Window {
    /// The reach on one side of a tile with `available` frame pixels on that
    /// side: the tile's window of the frame mirror-padded by `border`,
    /// clipped to `context`.
    pub(crate) fn reach(self, available: u32) -> Reach {
        let real = available.min(self.context);
        let mirrored = if real < self.context {
            (self.context - real).min(self.border)
        } else {
            0
        };
        Reach { real, mirrored }
    }

    /// Where `tile`'s model input lies in a `width × height` frame.
    pub(crate) fn place(self, tile: &Tile, width: u32, height: u32) -> Placement {
        let left = self.reach(tile.x.start);
        let right = self.reach(width - tile.x.end());
        let top = self.reach(tile.y.start);
        let bottom = self.reach(height - tile.y.end());
        Placement {
            x: i64::from(tile.x.start) - i64::from(left.total()),
            y: i64::from(tile.y.start) - i64::from(top.total()),
            width: left.total() + tile.x.len + right.total(),
            height: top.total() + tile.y.len + bottom.total(),
            inset: (left.total(), top.total()),
        }
    }
}

/// A tile's model input as a rectangle of the frame that may reach past its
/// edges (where it is mirrored).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Placement {
    /// Left edge in frame pixels; negative past the frame's left edge.
    pub x: i64,
    /// Top edge in frame pixels; negative past the frame's top edge.
    pub y: i64,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Where the tile itself starts inside the window (left, top).
    pub inset: (u32, u32),
}

/// A tile grid for one frame size, with its blend weights in output pixels.
#[derive(Debug)]
pub(crate) struct Grid {
    pub plan: TilePlan,
    pub tiles: Vec<Tile>,
    /// Each column's and row's pixels in the output frame.
    pub out_columns: Vec<Span>,
    pub out_rows: Vec<Span>,
    /// Blend weights over `out_columns` and `out_rows`.
    pub weights: BlendWeights,
    /// The output frame's size.
    pub out_size: (u32, u32),
    /// How the model's output becomes the output frame when its size is not
    /// the model's scale; `None` when it is.
    pub resize: Option<Resampling>,
    /// How far a tile's model input reaches past the tile: the model's own
    /// context, and what resampling reads past the tile's output pixels.
    pub window: Window,
    /// The tile side the grid was planned with.
    pub tile: u32,
    /// One tile covers the frame with weight one everywhere, so blending
    /// would copy it unchanged: it can be packed straight from the model's
    /// output.
    pub whole: bool,
}

/// The taps that take the model's output to the output frame.
#[derive(Debug)]
pub(crate) struct Resampling {
    pub x: AxisTaps,
    pub y: AxisTaps,
}

/// Pixels two neighbouring tiles share: wide enough to hide the model's
/// edge behaviour, always under half a tile, and never so wide that three
/// tiles overlap (the blend still normalises if they ever do).
pub(crate) fn overlap(tile: u32) -> u32 {
    (tile / 8).clamp(8, 32)
}

/// The output pixel edge that frame pixel edge `x` of an axis `from` long
/// maps to on an axis `to` long, rounded to nearest.
fn map_edge(x: u32, from: u32, to: u32) -> u32 {
    let from = u64::from(from.max(1));
    let mapped = (2 * u64::from(x) * u64::from(to) + from) / (2 * from);
    u32::try_from(mapped).unwrap_or(u32::MAX)
}

/// `spans` of an axis `from` long, mapped onto an axis `to` long: each
/// edge to its nearest output edge, so neighbouring spans still meet and
/// overlap where they did.
fn map_spans(spans: &[Span], from: u32, to: u32) -> Vec<Span> {
    spans
        .iter()
        .map(|s| {
            let (start, end) = (map_edge(s.start, from, to), map_edge(s.end(), from, to));
            let lead = map_edge(s.start + s.lead, from, to) - start;
            let tail = end - map_edge(s.end() - s.tail, from, to);
            Span {
                start,
                len: end - start,
                lead,
                tail,
            }
        })
        .collect()
}

/// Frame pixels a tile's window must show past each of `spans` (on an axis
/// `len` long) for resampling to read only pixels the model saw with its
/// whole context: what the taps of the span's output pixels reach, in frame
/// pixels, beyond the span.
fn resampling_reach(spans: &[Span], out: &[Span], taps: &AxisTaps, scale: u32) -> u32 {
    spans
        .iter()
        .zip(out)
        // A span that maps to no output pixel reads nothing.
        .filter(|(_, out)| out.len > 0)
        .map(|(span, out)| {
            let reach = taps.reach(out.start..out.end());
            let first = reach.start / scale;
            let last = reach.end.div_ceil(scale);
            (span.start.saturating_sub(first)).max(last.saturating_sub(span.end()))
        })
        .max()
        .unwrap_or(0)
}

impl Grid {
    /// Plan `width × height` in tiles of at most `tile` pixels a side, for a
    /// model of `scale` read through `window`, into an output frame of
    /// `out_size` (`None`: the model's scale).
    pub(crate) fn new(
        (width, height): (u32, u32),
        tile: u32,
        align: u32,
        scale: u32,
        crossfade: Crossfade,
        window: Window,
        out_size: Option<(u32, u32)>,
    ) -> Result<Self, PlanError> {
        let plan = plan_tiles(
            width,
            height,
            &TileSpec {
                width: tile,
                height: tile,
                overlap: overlap(tile),
                align,
            },
        )?;
        let mut tiles: Vec<Tile> = plan.tiles().collect();
        let native = (width.saturating_mul(scale), height.saturating_mul(scale));
        let out_size = out_size.unwrap_or(native);
        let (out_columns, out_rows, resize, window) = if out_size == native {
            let scaled =
                |spans: &[Span]| -> Vec<Span> { spans.iter().map(|s| s.scaled(scale)).collect() };
            (scaled(&plan.columns), scaled(&plan.rows), None, window)
        } else {
            let resize = Resampling {
                x: AxisTaps::new(native.0, out_size.0),
                y: AxisTaps::new(native.1, out_size.1),
            };
            let out_columns = map_spans(&plan.columns, width, out_size.0);
            let out_rows = map_spans(&plan.rows, height, out_size.1);
            let extra = resampling_reach(&plan.columns, &out_columns, &resize.x, scale)
                .max(resampling_reach(&plan.rows, &out_rows, &resize.y, scale));
            let window = Window {
                context: window.context + extra,
                ..window
            };
            (out_columns, out_rows, Some(resize), window)
        };
        // A strong shrink can map a tile to no output pixel along an axis:
        // it adds nothing to the frame, and its neighbours' output spans
        // still meet (the mapping keeps the order of every edge), so it is
        // not run at all.
        let columns = plan.columns.len();
        tiles.retain(|t| {
            let i = t.index as usize;
            out_columns[i % columns].len > 0 && out_rows[i / columns].len > 0
        });
        let weights = BlendWeights {
            columns: normalized_weights(&out_columns, &crossfade),
            rows: normalized_weights(&out_rows, &crossfade),
        };
        // Exactly one, not nearly: `0 + v × 1 × 1` is `v` bit for bit only
        // then, which is what lets the blend be skipped.
        #[allow(clippy::float_cmp, reason = "an exact one is what is asked")]
        let whole = tiles.len() == 1
            && weights
                .columns
                .iter()
                .chain(&weights.rows)
                .flatten()
                .all(|&w| w == 1.0);
        Ok(Self {
            plan,
            tiles,
            out_columns,
            out_rows,
            weights,
            out_size,
            resize,
            window,
            tile,
            whole,
        })
    }

    /// Whether `other` cuts the frame exactly like this grid.
    pub(crate) fn same_cut(&self, other: &Grid) -> bool {
        self.plan.columns == other.plan.columns && self.plan.rows == other.plan.rows
    }

    /// The column and row of `self.tiles[at]` in the plan.
    fn cell(&self, at: usize) -> (usize, usize) {
        let columns = self.plan.columns.len().max(1);
        let index = self.tiles[at].index as usize;
        (index % columns, index / columns)
    }

    /// The pixels of `self.tiles[at]` in the output frame, along x and y.
    pub(crate) fn out_spans(&self, at: usize) -> (Span, Span) {
        let (column, row) = self.cell(at);
        (self.out_columns[column], self.out_rows[row])
    }

    /// The blend weights of `self.tiles[at]` along x and y.
    pub(crate) fn weights_of(&self, at: usize) -> (&[f32], &[f32]) {
        let (column, row) = self.cell(at);
        (&self.weights.columns[column], &self.weights.rows[row])
    }
}

/// Mirror `i` into `0..n` without repeating the edge sample (reflect-101,
/// the model padding's own convention), for any offset.
fn reflect_101(i: i64, n: u32) -> usize {
    let n = i64::from(n);
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let m = i.rem_euclid(period);
    let r = if m < n { m } else { period - m };
    usize::try_from(r).unwrap_or(0)
}

fn sample(lo: u8, hi: u8) -> f32 {
    f32::from(u16::from_le_bytes([lo, hi])) / 65_535.0
}

/// Read a tile's model input from a packed RGB48LE frame `width × height`
/// into `buf` as planar RGB in `0..=1` (`R` plane, then `G`, then `B`),
/// mirroring past the frame's edges. `buf` is resized to fit; its previous
/// contents are irrelevant, so one buffer serves every tile of a worker.
pub(crate) fn read_window(
    input: &[u8],
    width: u32,
    height: u32,
    window: &Placement,
    buf: &mut Vec<f32>,
) {
    let (ww, wh) = (window.width as usize, window.height as usize);
    let plane = ww * wh;
    buf.resize(plane * 3, 0.0);
    let (r_plane, rest) = buf.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);
    let stride = width as usize * BYTES_PER_PIXEL;
    // Columns inside the frame form one contiguous run; only the mirrored
    // columns on either side need an index each.
    let first_real = usize::try_from((-window.x).max(0)).unwrap_or(0).min(ww);
    let past_right = (window.x + i64::from(window.width) - i64::from(width)).max(0);
    let last_real = ww
        - usize::try_from(past_right)
            .unwrap_or(0)
            .min(ww - first_real);
    let real_x = usize::try_from(window.x.max(0)).unwrap_or(0);
    let mirrored: Vec<(usize, usize)> = (0..first_real)
        .chain(last_real..ww)
        .map(|j| {
            let x = window.x + i64::try_from(j).unwrap_or(i64::MAX);
            (j, reflect_101(x, width) * BYTES_PER_PIXEL)
        })
        .collect();
    for row in 0..wh {
        let y = window.y + i64::try_from(row).unwrap_or(i64::MAX);
        let src_row = &input[reflect_101(y, height) * stride..][..stride];
        let at = row * ww;
        let (r, g, b) = (
            &mut r_plane[at..at + ww],
            &mut g_plane[at..at + ww],
            &mut b_plane[at..at + ww],
        );
        let src =
            &src_row[real_x * BYTES_PER_PIXEL..][..(last_real - first_real) * BYTES_PER_PIXEL];
        for (((px, r), g), b) in src
            .chunks_exact(BYTES_PER_PIXEL)
            .zip(&mut r[first_real..last_real])
            .zip(&mut g[first_real..last_real])
            .zip(&mut b[first_real..last_real])
        {
            *r = sample(px[0], px[1]);
            *g = sample(px[2], px[3]);
            *b = sample(px[4], px[5]);
        }
        for &(j, offset) in &mirrored {
            let px = &src_row[offset..offset + BYTES_PER_PIXEL];
            r[j] = sample(px[0], px[1]);
            g[j] = sample(px[2], px[3]);
            b[j] = sample(px[4], px[5]);
        }
    }
}

/// Add a tile's model output, weighted by its blend weights, into the
/// frame accumulator `acc` (planar RGB, `ow` wide). `x` and `y` are the
/// tile's spans in output pixels; its pixels start at `offset` inside
/// `image` (past its context).
pub(crate) fn accumulate(
    acc: &mut [f32],
    ow: u32,
    image: &PlanarImage,
    offset: (u32, u32),
    (x, y): (Span, Span),
    (wx, wy): (&[f32], &[f32]),
) {
    let plane = acc.len() / 3;
    let (tw, th) = (x.len as usize, y.len as usize);
    let (ox, oy) = (offset.0 as usize, offset.1 as usize);
    let iw = image.width() as usize;
    for c in 0..3u32 {
        let src = image.plane(c);
        let dst = &mut acc[c as usize * plane..(c as usize + 1) * plane];
        for (row, &w_row) in wy.iter().enumerate().take(th) {
            let out_row = (y.start as usize + row) * ow as usize + x.start as usize;
            let at = (oy + row) * iw + ox;
            let src_row = &src[at..at + tw];
            for ((d, &v), &w_col) in dst[out_row..out_row + tw].iter_mut().zip(src_row).zip(wx) {
                *d += v * w_row * w_col;
            }
        }
    }
}

/// A sample in `0..=1` as a 16-bit level, rounded to nearest.
fn level(v: f32) -> [u8; 2] {
    // Clamped to 0..=65535 first, so the conversion is exact.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped into u16 range just before"
    )]
    let q = (v * 65_535.0).round().clamp(0.0, 65_535.0) as u16;
    q.to_le_bytes()
}

/// Planar fp32 RGB in `0..=1` (`width × height`) to packed RGB48LE in
/// `out`. Every byte of `out` is written, so a recycled buffer of the right
/// size is reused as it is.
pub(crate) fn pack(acc: &[f32], width: u32, height: u32, out: &mut Vec<u8>) {
    let plane = width as usize * height as usize;
    let (r, rest) = acc[..plane * 3].split_at(plane);
    let (g, b) = rest.split_at(plane);
    pack_planes([r, g, b], width as usize, (0, 0), (width, height), out);
}

/// The `width × height` pixels of a tile's model output that start at
/// `offset` (past its context), packed like [`pack`]. For a tile that covers
/// the frame with weight one this gives exactly the bytes that accumulating
/// it and packing the accumulator give, without the accumulator.
pub(crate) fn pack_tile(
    image: &PlanarImage,
    offset: (u32, u32),
    width: u32,
    height: u32,
    out: &mut Vec<u8>,
) {
    pack_planes(
        [image.plane(0), image.plane(1), image.plane(2)],
        image.width() as usize,
        (offset.0 as usize, offset.1 as usize),
        (width, height),
        out,
    );
}

/// Pack the `size` rectangle at `origin` of three planes `stride` samples
/// wide into `out`, every byte of which is written.
fn pack_planes(
    [r, g, b]: [&[f32]; 3],
    stride: usize,
    origin: (usize, usize),
    (width, height): (u32, u32),
    out: &mut Vec<u8>,
) {
    let (cols, rows) = (width as usize, height as usize);
    if out.len() != cols * rows * BYTES_PER_PIXEL {
        out.clear();
        out.resize(cols * rows * BYTES_PER_PIXEL, 0);
    }
    if cols == 0 {
        return;
    }
    for (row, dst) in out.chunks_exact_mut(cols * BYTES_PER_PIXEL).enumerate() {
        let at = (origin.1 + row) * stride + origin.0;
        let (r, g, b) = (&r[at..at + cols], &g[at..at + cols], &b[at..at + cols]);
        // Fixed slots per pixel instead of a growing buffer, so the loop
        // vectorises.
        for (((px, &r), &g), &b) in dst.chunks_exact_mut(BYTES_PER_PIXEL).zip(r).zip(g).zip(b) {
            px[0..2].copy_from_slice(&level(r));
            px[2..4].copy_from_slice(&level(g));
            px[4..6].copy_from_slice(&level(b));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NO_WINDOW: Window = Window {
        context: 0,
        border: 0,
    };

    fn frame(width: u32, height: u32, seed: u32) -> Vec<u8> {
        (0..width * height * 3)
            .flat_map(|i| {
                #[allow(clippy::cast_possible_truncation, reason = "wraps on purpose")]
                let v = (i
                    .wrapping_mul(7919)
                    .wrapping_add(seed.wrapping_mul(104_729))) as u16;
                v.to_le_bytes()
            })
            .collect()
    }

    /// The reference the one-pass reader replaces: copy the real pixels,
    /// then mirror the copy with ncnn's own reflect padding.
    fn reference(
        input: &[u8],
        width: u32,
        height: u32,
        window: Window,
        tile: &Tile,
    ) -> PlanarImage {
        let left = window.reach(tile.x.start);
        let right = window.reach(width - tile.x.end());
        let top = window.reach(tile.y.start);
        let bottom = window.reach(height - tile.y.end());
        let (x, y) = (tile.x.start - left.real, tile.y.start - top.real);
        let w = tile.x.len + left.real + right.real;
        let h = tile.y.len + top.real + bottom.real;
        let plane = (w * h) as usize;
        let mut data = vec![0.0f32; plane * 3];
        for row in 0..h as usize {
            for col in 0..w as usize {
                let at = ((y as usize + row) * width as usize + x as usize + col) * 6;
                for c in 0..3 {
                    data[c * plane + row * w as usize + col] =
                        sample(input[at + 2 * c], input[at + 2 * c + 1]);
                }
            }
        }
        PlanarImage::new(w, h, 3, data)
            .unwrap()
            .pad_reflect(top.mirrored, bottom.mirrored, left.mirrored, right.mirrored)
            .unwrap()
    }

    #[test]
    fn windows_match_copy_then_mirror() {
        // Frames down to one pixel, tiles at every edge and in the middle,
        // contexts wider than the frame: the one-pass reader must give
        // exactly what copying and then mirroring the copy gives.
        let mut buf = Vec::new();
        for (width, height) in [(1, 1), (2, 3), (5, 4), (37, 23), (130, 70)] {
            let input = frame(width, height, width + height);
            for window in [
                Window {
                    context: 0,
                    border: 0,
                },
                Window {
                    context: 3,
                    border: 2,
                },
                Window {
                    context: 18,
                    border: 10,
                },
            ] {
                for tile_side in [1, 4, 16, 64] {
                    let tile_side = tile_side.min(width.max(height)).max(1);
                    let plan = plan_tiles(
                        width,
                        height,
                        &TileSpec {
                            width: tile_side.max(2),
                            height: tile_side.max(2),
                            overlap: 0,
                            align: 1,
                        },
                    )
                    .unwrap();
                    for tile in plan.tiles() {
                        let place = window.place(&tile, width, height);
                        read_window(&input, width, height, &place, &mut buf);
                        let want = reference(&input, width, height, window, &tile);
                        assert_eq!((place.width, place.height), (want.width(), want.height()));
                        assert_eq!(
                            &buf[..],
                            want.data(),
                            "{width}x{height} {window:?} {tile:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_window_is_the_padded_frame_clipped_to_the_context() {
        let w = Window {
            context: 16,
            border: 10,
        };
        // Deep inside the frame: real pixels only.
        assert_eq!(
            w.reach(500),
            Reach {
                real: 16,
                mirrored: 0
            }
        );
        // At the frame edge: the model's own mirror padding, as whole.
        assert_eq!(
            w.reach(0),
            Reach {
                real: 0,
                mirrored: 10
            }
        );
        // Near the edge: what exists, then the mirror, never past the border.
        assert_eq!(
            w.reach(4),
            Reach {
                real: 4,
                mirrored: 10
            }
        );
        assert_eq!(
            w.reach(12),
            Reach {
                real: 12,
                mirrored: 4
            }
        );
    }

    #[test]
    fn packing_round_trips_every_level() {
        let width = 65_536 / 3 + 1;
        let input: Vec<u8> = (0..width * 3)
            .flat_map(|i| {
                #[allow(clippy::cast_possible_truncation, reason = "i < 65_538")]
                let v = i.min(65_535) as u16;
                v.to_le_bytes()
            })
            .collect();
        let tile = Tile {
            index: 0,
            x: Span {
                start: 0,
                len: width,
                lead: 0,
                tail: 0,
            },
            y: Span {
                start: 0,
                len: 1,
                lead: 0,
                tail: 0,
            },
        };
        let window = Window {
            context: 0,
            border: 0,
        };
        let mut buf = Vec::new();
        read_window(&input, width, 1, &window.place(&tile, width, 1), &mut buf);
        let image = PlanarImage::new(width, 1, 3, buf).unwrap();
        let mut acc = vec![0.0; 3 * width as usize];
        let ones = vec![1.0; width as usize];
        accumulate(
            &mut acc,
            width,
            &image,
            (0, 0),
            (tile.x, tile.y),
            (&ones, &[1.0]),
        );
        let mut out = vec![7; 3];
        pack(&acc, width, 1, &mut out);
        assert_eq!(
            out, input,
            "16-bit samples must survive the float round trip"
        );
    }

    #[test]
    fn packing_clamps_and_rounds() {
        let acc = [-0.5, 0.5 / 65_535.0, 1.5, 0.0, 1.0, 0.25];
        let mut out = Vec::new();
        pack(&acc, 2, 1, &mut out);
        let levels: Vec<u16> = out
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        // Pixel 0: R=-0.5, G=1.5, B=1.0; pixel 1: R=0.5/65535, G=0, B=0.25.
        assert_eq!(levels, vec![0, 65_535, 65_535, 1, 0, 16_384]);
    }

    #[test]
    fn a_whole_tile_packs_to_the_bytes_its_blend_would_give() {
        // Values a model can return, in range or not: the shortcut must give
        // exactly the accumulator's bytes, never just nearly.
        let special = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5 / 65_535.0,
            1.5 / 65_535.0,
            f32::MIN_POSITIVE / 2.0,
            1.0 + f32::EPSILON,
            65_535.5 / 65_535.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        let (w, h, ctx) = (37u32, 23u32, 5u32);
        let (iw, ih) = (w + 2 * ctx, h + 2 * ctx);
        #[allow(clippy::cast_precision_loss, reason = "small test indices")]
        let data: Vec<f32> = (0..iw * ih * 3)
            .map(|i| {
                special
                    .get(i as usize % 50)
                    .copied()
                    .unwrap_or((i as f32 * 0.618_034).fract() * 1.2 - 0.1)
            })
            .collect();
        let image = PlanarImage::new(iw, ih, 3, data).unwrap();
        let grid = Grid::new((w, h), 512, 1, 1, Crossfade::default(), NO_WINDOW, None).unwrap();
        assert!(grid.whole);
        let tile = &grid.tiles[0];
        let mut acc = vec![0.0; 3 * (w * h) as usize];
        accumulate(
            &mut acc,
            w,
            &image,
            (ctx, ctx),
            (tile.x, tile.y),
            grid.weights_of(0),
        );
        let (mut want, mut got) = (Vec::new(), vec![9; 4]);
        pack(&acc, w, h, &mut want);
        pack_tile(&image, (ctx, ctx), w, h, &mut got);
        assert_eq!(got, want);
    }

    #[test]
    fn only_one_tile_grids_skip_the_blend() {
        for (w, h) in [(1, 1), (2, 1), (47, 300), (300, 300), (2560, 1440)] {
            for tile in [48, 64, 300, 512, 2560] {
                let grid =
                    Grid::new((w, h), tile, 1, 4, Crossfade::default(), NO_WINDOW, None).unwrap();
                assert_eq!(
                    grid.whole,
                    grid.tiles.len() == 1,
                    "{w}x{h} in tiles of {tile}"
                );
            }
        }
    }

    #[test]
    fn overlapping_weights_sum_to_one() {
        let grid = Grid::new((300, 200), 128, 1, 2, Crossfade::default(), NO_WINDOW, None).unwrap();
        let (ow, oh) = (600u32, 400u32);
        let mut acc = vec![0.0f32; 3 * (ow * oh) as usize];
        for (at, tile) in grid.tiles.iter().enumerate() {
            let (x, y) = (tile.x.scaled(2), tile.y.scaled(2));
            let ones =
                PlanarImage::new(x.len, y.len, 3, vec![1.0; (x.len * y.len * 3) as usize]).unwrap();
            accumulate(&mut acc, ow, &ones, (0, 0), (x, y), grid.weights_of(at));
        }
        assert!(
            acc.iter().all(|v| (v - 1.0).abs() < 1e-5),
            "weights must sum to one everywhere"
        );
    }

    #[test]
    fn the_overlap_rule_keeps_overlaps_pairwise() {
        // Pins the fast tier's overlap rule: with it no pixel is ever covered
        // by three tiles, so the normalised weights are the raw ones and
        // every pixel's weights sum to one. (A rule like max(32, tile / 8)
        // would make three-way overlaps on short axes.)
        let cf = Crossfade::default();
        for tile in (48..=2048).step_by(7) {
            for len in (1..=4096)
                .step_by(13)
                .chain([tile - 1, tile, tile + 1, 2 * tile])
            {
                let plan = plan_tiles(
                    len,
                    1,
                    &TileSpec {
                        width: tile,
                        height: tile,
                        overlap: overlap(tile),
                        align: 1,
                    },
                )
                .unwrap();
                for s in &plan.columns {
                    assert!(s.lead + s.tail <= s.len, "tile {tile} len {len}: {s:?}");
                }
                let weights = kinolift_plan::normalized_weights(&plan.columns, &cf);
                let mut total = vec![0.0f64; len as usize];
                for (s, w) in plan.columns.iter().zip(&weights) {
                    assert_eq!(&s.weights(&cf), w, "normalising changed a pairwise plan");
                    for (i, v) in w.iter().enumerate() {
                        total[s.start as usize + i] += f64::from(*v);
                    }
                }
                assert!(
                    total.iter().all(|t| (t - 1.0).abs() < 1e-6),
                    "tile {tile} len {len}"
                );
            }
        }
    }
}
