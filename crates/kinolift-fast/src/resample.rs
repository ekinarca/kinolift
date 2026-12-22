//! Output sizes other than a model's own scale: Lanczos-3 resampling of the
//! model's output, separable, in fp32, deterministic.
//!
//! An output pixel `X` of an axis `n_out` long samples the model's output
//! (`n_in` long) at `u = (X + 0.5) · r − 0.5`, `r = n_in / n_out`, with a
//! Lanczos-3 kernel widened by `r` when it shrinks (`r > 1`), so that it
//! filters out what the smaller size cannot hold. Taps are cut at the
//! frame's edges and the rest renormalised to sum to one, so an edge pixel
//! is a weighted mean of real pixels only and a flat field stays flat.
//!
//! The weights of every output pixel are computed once per axis
//! ([`AxisTaps`]), in `f64`, and stored as `f32`. Rows are resampled
//! vertically, then horizontally, a block of output rows at a time. Both
//! passes run along contiguous memory, where they vectorise: the vertical
//! one along rows (a few output rows together, so that the input rows they
//! share are read once), the horizontal one along the block's rows turned
//! on their side. Each sum runs over its taps in order with plain
//! multiplies and adds, so a pixel's value never depends on which rectangle
//! it was computed in, how many threads computed it, or how rows were
//! grouped. The tiled fast tier relies on that: a tile resamples its own
//! part of the output from its own model output, and gets exactly what the
//! whole frame resampled at once gives there.

use crate::FastError;
use kinolift_engine::processor::{BYTES_PER_PIXEL, FrameProcessor, ProcessorError, frame_bytes};
use kinolift_ncnn::PlanarImage;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Lobes of the Lanczos kernel.
const LOBES: f64 = 3.0;

/// Bands each thread has on average to take from: small bands let the
/// threads that run (on a fast core, or not held up by other programs)
/// take over the work of those that do not, so the slowest thread does not
/// set the pace.
const BANDS_PER_THREAD: usize = 4;

/// `sin(πx)/(πx)`.
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// The Lanczos-3 kernel.
fn lanczos(x: f64) -> f64 {
    if x.abs() < LOBES {
        sinc(x) * sinc(x / LOBES)
    } else {
        0.0
    }
}

/// The resampling weights of every output pixel along one axis.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AxisTaps {
    /// Input length.
    from: u32,
    /// Output length.
    to: u32,
    /// The first input pixel each output pixel reads.
    first: Vec<u32>,
    /// How many input pixels each output pixel reads.
    count: Vec<u32>,
    /// Weights, `stride` per output pixel; those past `count` are zero.
    weights: Vec<f32>,
    stride: usize,
}

impl AxisTaps {
    /// The taps that take an axis `from` pixels long to `to` pixels.
    pub(crate) fn new(from: u32, to: u32) -> Self {
        let r = f64::from(from) / f64::from(to.max(1));
        let widen = r.max(1.0);
        let support = LOBES * widen;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a small positive tap count"
        )]
        let stride = (support.ceil() as usize) * 2 + 1;
        let mut first = Vec::with_capacity(to as usize);
        let mut count = Vec::with_capacity(to as usize);
        let mut weights = vec![0.0f32; stride * to as usize];
        let mut raw = vec![0.0f64; stride];
        for x in 0..to {
            let center = (f64::from(x) + 0.5) * r;
            #[allow(
                clippy::cast_possible_truncation,
                reason = "pixel positions of a u32 axis"
            )]
            let (lo, hi) = (
                ((center - support + 0.5).floor() as i64).max(0),
                ((center + support + 0.5).floor() as i64).min(i64::from(from)),
            );
            let n = usize::try_from(hi - lo).unwrap_or(0).min(stride);
            let mut total = 0.0;
            for (k, w) in raw.iter_mut().enumerate().take(n) {
                #[allow(clippy::cast_precision_loss, reason = "pixel positions")]
                let at = (lo as f64) + k as f64 + 0.5;
                *w = lanczos((at - center) / widen);
                total += *w;
            }
            let row = &mut weights[x as usize * stride..][..stride];
            for (dst, &w) in row.iter_mut().zip(&raw[..n]) {
                #[allow(clippy::cast_possible_truncation, reason = "f32 weights, as stored")]
                let v = (w / total) as f32;
                *dst = v;
            }
            first.push(u32::try_from(lo).unwrap_or(0));
            count.push(u32::try_from(n).unwrap_or(0));
        }
        Self {
            from,
            to,
            first,
            count,
            weights,
            stride,
        }
    }

    /// The input pixels output pixels `range` read.
    pub(crate) fn reach(&self, range: Range<u32>) -> Range<u32> {
        let (mut lo, mut hi) = (u32::MAX, 0);
        for x in range {
            let (f, n) = (self.first[x as usize], self.count[x as usize]);
            lo = lo.min(f);
            hi = hi.max(f + n);
        }
        if lo > hi { 0..0 } else { lo..hi }
    }

    /// The taps of output pixel `x`: its first input pixel and weights.
    fn of(&self, x: u32) -> (usize, &[f32]) {
        let at = x as usize * self.stride;
        (
            self.first[x as usize] as usize,
            &self.weights[at..at + self.count[x as usize] as usize],
        )
    }
}

/// Planar RGB placed on the model output's frame: its pixel `(0, 0)` is the
/// frame's pixel `origin` (negative past the frame's left or top edge, where
/// a tile's window is mirrored).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Placed<'a> {
    pub image: &'a PlanarImage,
    pub origin: (i64, i64),
}

/// Resample the output pixels `columns × rows` from `src` into `out`
/// (planar RGB, `columns.len()` wide), on up to `threads` threads.
///
/// # Errors
///
/// [`FastError::Pipeline`] if `src` does not hold every input pixel the
/// taps read, or the taps do not cover the rectangle: a bug in the caller.
pub(crate) fn resample(
    src: Placed<'_>,
    (tx, ty): (&AxisTaps, &AxisTaps),
    (columns, rows): (Range<u32>, Range<u32>),
    threads: usize,
    out: &mut Vec<f32>,
) -> Result<(), FastError> {
    const MISPLACED: FastError =
        FastError::Pipeline("a tile's model output does not cover what its resampling reads");
    if columns.end > tx.to || rows.end > ty.to || columns.is_empty() || rows.is_empty() {
        return Err(FastError::Pipeline(
            "resampling was asked for pixels outside the output",
        ));
    }
    let (reach_x, reach_y) = (tx.reach(columns.clone()), ty.reach(rows.clone()));
    let (sw, sh) = (src.image.width(), src.image.height());
    let inside = |reach: &Range<u32>, origin: i64, len: u32| {
        i64::from(reach.start) >= origin && i64::from(reach.end) <= origin + i64::from(len)
    };
    if !inside(&reach_x, src.origin.0, sw) || !inside(&reach_y, src.origin.1, sh) {
        return Err(MISPLACED);
    }
    let (ow, oh) = (columns.len(), rows.len());
    let plane = ow * oh;
    if out.len() != plane * 3 {
        out.clear();
        out.resize(plane * 3, 0.0);
    }
    let job = Job {
        src,
        tx,
        ty,
        columns: columns.clone(),
        reach_x,
    };
    // Bands of whole blocks, several per thread; the threads take them in
    // order as they finish the last, the calling thread too.
    let threads = threads.clamp(1, oh.div_ceil(BLOCK).max(1));
    let band = oh
        .div_ceil(threads * BANDS_PER_THREAD)
        .div_ceil(BLOCK)
        .max(1)
        * BLOCK;
    let (r, rest) = out.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    let bands: Vec<Mutex<Option<Band<'_>>>> = r
        .chunks_mut(band * ow)
        .zip(g.chunks_mut(band * ow))
        .zip(b.chunks_mut(band * ow))
        .enumerate()
        .map(|(i, ((r, g), b))| {
            let start = rows.start + u32::try_from(i * band).unwrap_or(u32::MAX);
            Mutex::new(Some((start, [r, g, b])))
        })
        .collect();
    let next = AtomicUsize::new(0);
    let work = || {
        let mut scratch = Scratch::new(job.reach_x.len(), ow);
        while let Some(slot) = bands.get(next.fetch_add(1, Ordering::Relaxed)) {
            let taken = slot.lock().unwrap_or_else(PoisonError::into_inner).take();
            if let Some((start, planes)) = taken {
                job.run(start, planes, &mut scratch);
            }
        }
    };
    let threads = threads.min(bands.len());
    if threads <= 1 {
        work();
        return Ok(());
    }
    std::thread::scope(|scope| {
        for _ in 1..threads {
            scope.spawn(work);
        }
        work();
    });
    Ok(())
}

/// Output rows from a first row, one slice per channel.
type Band<'a> = (u32, [&'a mut [f32]; 3]);

/// A thread's working rows: a block resampled vertically, the same turned
/// on its side (one `BLOCK` of rows per input column), and its output on
/// its side.
struct Scratch {
    down: Vec<f32>,
    side: Vec<[f32; BLOCK]>,
    out_side: Vec<[f32; BLOCK]>,
}

impl Scratch {
    fn new(wide: usize, ow: usize) -> Self {
        Self {
            down: vec![0.0; BLOCK * wide],
            side: vec![[0.0; BLOCK]; wide],
            out_side: vec![[0.0; BLOCK]; ow],
        }
    }
}

/// What every band of one [`resample`] call shares.
struct Job<'a> {
    src: Placed<'a>,
    tx: &'a AxisTaps,
    ty: &'a AxisTaps,
    columns: Range<u32>,
    reach_x: Range<u32>,
}

/// Output rows resampled together: the block the horizontal pass turns on
/// its side, so that it runs along `BLOCK` rows at once.
const BLOCK: usize = 16;

/// Columns the vertical pass sums at once, held in registers over all of
/// a row's taps.
const STRIP: usize = 16;

/// Output rows the vertical pass sums at once: each input row they share
/// is read once for all of them.
const GROUP: usize = 4;

/// Where the vertical pass reads: one channel of the model's output.
struct Input<'a> {
    plane: &'a [f32],
    /// Samples per row of `plane`.
    stride: usize,
    /// Where the first column the taps read is in a row.
    skip: usize,
    /// The output frame's row `plane`'s row 0 is.
    top: i64,
}

impl Input<'_> {
    /// Input row `y` of the frame, from the first column the taps read.
    fn row(&self, y: usize) -> &[f32] {
        let y = i64::try_from(y).unwrap_or(i64::MAX) - self.top;
        let y = usize::try_from(y).unwrap_or(0);
        &self.plane[y * self.stride + self.skip..]
    }
}

/// Up to `GROUP` output rows (`lines`, rows of `wide`) of the vertical pass,
/// from their taps (rows past those `lines` holds have none). Each row's
/// sum runs over its own taps in order, whatever rows share the group.
fn vertical(input: &Input<'_>, taps: &[(usize, &[f32]); GROUP], lines: &mut [f32], wide: usize) {
    // The input rows the group reads: its taps start no earlier than its
    // first row's.
    let lo = taps[0].0;
    let hi = taps.iter().map(|t| t.0 + t.1.len()).max().unwrap_or(lo);
    let weight = |p: usize, y: usize| -> Option<f32> {
        let (first, weights) = taps[p];
        weights.get(y.wrapping_sub(first)).copied()
    };
    let strips = wide / STRIP;
    for i in 0..strips {
        let mut acc = [[0.0f32; STRIP]; GROUP];
        for y in lo..hi {
            // Every strip below `strips` is whole.
            let Some(from) = input.row(y)[i * STRIP..].first_chunk::<STRIP>() else {
                continue;
            };
            for (p, sums) in acc.iter_mut().enumerate() {
                if let Some(w) = weight(p, y) {
                    for (a, &v) in sums.iter_mut().zip(from) {
                        *a += w * v;
                    }
                }
            }
        }
        for (line, sums) in lines.chunks_exact_mut(wide).zip(&acc) {
            line[i * STRIP..][..STRIP].copy_from_slice(sums);
        }
    }
    for x in strips * STRIP..wide {
        for (p, line) in lines.chunks_exact_mut(wide).enumerate() {
            let mut acc = 0.0f32;
            for y in lo..hi {
                if let Some(w) = weight(p, y) {
                    acc += w * input.row(y)[x];
                }
            }
            line[x] = acc;
        }
    }
}

impl Job<'_> {
    /// Resample the output rows from `start` that `planes` (one slice per
    /// channel, whole rows of `columns.len()`) hold, in `scratch` (made for
    /// this job).
    fn run(&self, start: u32, planes: [&mut [f32]; 3], scratch: &mut Scratch) {
        let ow = self.columns.len();
        let sw = self.src.image.width() as usize;
        // Where the first input column the taps read is in a source row.
        let skip = usize::try_from(i64::from(self.reach_x.start) - self.src.origin.0).unwrap_or(0);
        let wide = self.reach_x.len();
        let Scratch {
            down,
            side,
            out_side,
        } = scratch;
        for (c, dst) in planes.into_iter().enumerate() {
            let plane = self.src.image.plane(u32::try_from(c).unwrap_or(0));
            for (b, block) in dst.chunks_mut(BLOCK * ow).enumerate() {
                let rows = block.len() / ow;
                let first_row = start as usize + b * BLOCK;
                // Vertically, along rows: the block's rows over the columns
                // its output pixels read, `GROUP` rows at a time.
                for (g, lines) in down[..rows * wide].chunks_mut(GROUP * wide).enumerate() {
                    let y = u32::try_from(first_row + g * GROUP).unwrap_or(u32::MAX);
                    let taps: [(usize, &[f32]); GROUP] = std::array::from_fn(|p| {
                        let p = u32::try_from(p).unwrap_or(u32::MAX);
                        if (p as usize) < lines.len() / wide {
                            self.ty.of(y + p)
                        } else {
                            (0, &[][..])
                        }
                    });
                    let input = Input {
                        plane,
                        stride: sw,
                        skip,
                        top: self.src.origin.1,
                    };
                    vertical(&input, &taps, lines, wide);
                }
                onto_side(down, wide, side);
                // Horizontally, along the block's rows, one output column at
                // a time. Rows past `rows` hold stale values nobody reads.
                for (x, column_out) in (self.columns.start..).zip(out_side.iter_mut()) {
                    let (first, weights) = self.tx.of(x);
                    let at = first - self.reach_x.start as usize;
                    let mut acc = [0.0f32; BLOCK];
                    for (&w, column) in weights.iter().zip(&side[at..]) {
                        for (a, &v) in acc.iter_mut().zip(column) {
                            *a += w * v;
                        }
                    }
                    *column_out = acc;
                }
                off_side(out_side, block, ow);
            }
        }
    }
}

/// `rows` (`BLOCK` rows of `wide`) turned on its side: `side[x][j]` is
/// `rows[j · wide + x]`. A square of `BLOCK` columns at a time, so that
/// reads and writes both stay in a few cache lines.
fn onto_side(rows: &[f32], wide: usize, side: &mut [[f32; BLOCK]]) {
    for (piece, columns) in side.chunks_mut(BLOCK).enumerate() {
        let x = piece * BLOCK;
        let mut square = [[0.0f32; BLOCK]; BLOCK];
        for (j, line) in square.iter_mut().enumerate() {
            let from = &rows[j * wide + x..][..columns.len()];
            line[..from.len()].copy_from_slice(from);
        }
        for (i, column) in columns.iter_mut().enumerate() {
            *column = std::array::from_fn(|j| square[j][i]);
        }
    }
}

/// The block's output rows (`block`, rows of `ow`) from its output columns
/// on their side, a square at a time; only the rows `block` holds.
fn off_side(side: &[[f32; BLOCK]], block: &mut [f32], ow: usize) {
    let rows = block.len() / ow.max(1);
    for (piece, columns) in side.chunks(BLOCK).enumerate() {
        let x = piece * BLOCK;
        let square: [[f32; BLOCK]; BLOCK] =
            std::array::from_fn(|j| std::array::from_fn(|i| columns.get(i).map_or(0.0, |c| c[j])));
        for (j, line) in square.iter().enumerate().take(rows) {
            block[j * ow + x..][..columns.len()].copy_from_slice(&line[..columns.len()]);
        }
    }
}

/// Threads a resampling may use when `workers` resample at the same time.
pub(crate) fn threads_per(workers: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    (cores / workers.max(1)).max(1)
}

/// Frames of one size and the size they come out at: frames of `from` become
/// `to`, frames of any other size are scaled in proportion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resize {
    /// The frame size the output size was chosen for.
    pub from: (u32, u32),
    /// The output size for frames of `from`.
    pub to: (u32, u32),
}

impl Resize {
    /// The output size for `width × height` frames: [`Self::to`] for frames
    /// of [`Self::from`], else in proportion, at least one pixel a side.
    pub fn apply(&self, width: u32, height: u32) -> (u32, u32) {
        if (width, height) == self.from {
            return self.to;
        }
        let side = |n: u32, from: u32, to: u32| {
            let from = u64::from(from.max(1));
            let scaled = (2 * u64::from(n) * u64::from(to) + from) / (2 * from);
            u32::try_from(scaled).unwrap_or(u32::MAX).max(1)
        };
        (
            side(width, self.from.0, self.to.0),
            side(height, self.from.1, self.to.1),
        )
    }

    /// Whether frames of `from` come out exactly `scale` times their size.
    pub fn is_scale(&self, scale: u32) -> bool {
        u64::from(self.to.0) == u64::from(self.from.0) * u64::from(scale)
            && u64::from(self.to.1) == u64::from(self.from.1) * u64::from(scale)
    }
}

/// Resizes frames without a model: Lanczos-3 on the CPU, for a size change
/// with restoration turned off.
#[derive(Debug)]
pub struct Resampler {
    resize: Resize,
    /// The output's pixel aspect ratio, when the caller planned one.
    sar: Option<(u32, u32)>,
    threads: usize,
    /// Taps for the last frame size seen, and that size.
    taps: Option<((u32, u32), AxisTaps, AxisTaps)>,
    planes: Vec<f32>,
    out: Vec<f32>,
    /// Time spent resampling.
    took: Duration,
}

impl Resampler {
    /// A resampler that takes frames of `resize.from` to `resize.to`.
    pub fn new(resize: Resize) -> Self {
        Self {
            resize,
            sar: None,
            threads: threads_per(1),
            taps: None,
            planes: Vec::new(),
            out: Vec::new(),
            took: Duration::ZERO,
        }
    }

    /// The same, declaring its frames' pixel aspect ratio `(num, den)`, as
    /// a size plan chose it ([`crate::OutputSize::sar`]).
    #[must_use]
    pub fn with_sar(self, sar: (u32, u32)) -> Self {
        Self {
            sar: Some(sar),
            ..self
        }
    }

    /// Time spent resampling so far.
    pub fn time(&self) -> Duration {
        self.took
    }

    fn resize_frame(
        &mut self,
        input: &[u8],
        width: u32,
        height: u32,
        output: &mut Vec<u8>,
    ) -> Result<(), FastError> {
        let expected = frame_bytes(width, height);
        if input.len() != expected {
            return Err(FastError::FrameSize {
                width,
                height,
                expected,
                got: input.len(),
            });
        }
        let started = Instant::now();
        let (ow, oh) = self.resize.apply(width, height);
        if self
            .taps
            .as_ref()
            .is_none_or(|(size, _, _)| *size != (width, height))
        {
            self.taps = Some((
                (width, height),
                AxisTaps::new(width, ow),
                AxisTaps::new(height, oh),
            ));
        }
        let Some((_, tx, ty)) = &self.taps else {
            return Err(FastError::Pipeline("the taps were not made"));
        };
        unpack(input, width, height, &mut self.planes);
        let image = PlanarImage::new(width, height, 3, std::mem::take(&mut self.planes))?;
        let placed = Placed {
            image: &image,
            origin: (0, 0),
        };
        let result = resample(
            placed,
            (tx, ty),
            (0..ow, 0..oh),
            self.threads,
            &mut self.out,
        );
        self.planes = image.into_data();
        result?;
        crate::tiles::pack(&self.out, ow, oh, output);
        self.took += started.elapsed();
        Ok(())
    }
}

/// Packed RGB48LE to planar fp32 RGB in `0..=1`.
fn unpack(input: &[u8], width: u32, height: u32, planes: &mut Vec<f32>) {
    let plane = width as usize * height as usize;
    planes.clear();
    planes.resize(plane * 3, 0.0);
    let (r, rest) = planes.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    let level = |lo: u8, hi: u8| f32::from(u16::from_le_bytes([lo, hi])) / 65_535.0;
    for (((px, r), g), b) in input
        .chunks_exact(BYTES_PER_PIXEL)
        .zip(r.iter_mut())
        .zip(g.iter_mut())
        .zip(b.iter_mut())
    {
        *r = level(px[0], px[1]);
        *g = level(px[2], px[3]);
        *b = level(px[4], px[5]);
    }
}

impl FrameProcessor for Resampler {
    fn describe(&self) -> String {
        "Lanczos-3 resampling on the CPU".into()
    }

    /// The sizes, not the threads: the bits do not depend on them.
    fn identity(&self) -> String {
        let (from, to) = (self.resize.from, self.resize.to);
        format!(
            "Lanczos-3 resampling of {}×{} to {}×{}",
            from.0, from.1, to.0, to.1
        )
    }

    fn output_size(&self, width: u32, height: u32) -> (u32, u32) {
        self.resize.apply(width, height)
    }

    fn output_sar(&self) -> Option<(u32, u32)> {
        self.sar
    }

    fn process(
        &mut self,
        input: &[u8],
        width: u32,
        height: u32,
        output: &mut Vec<u8>,
    ) -> Result<(), ProcessorError> {
        Ok(self.resize_frame(input, width, height, output)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(width: u32, height: u32, seed: u32) -> PlanarImage {
        #[allow(clippy::cast_precision_loss, reason = "small test values")]
        let data = (0..width * height * 3)
            .map(|i| ((i.wrapping_mul(7919).wrapping_add(seed * 104_729)) % 1000) as f32 / 999.0)
            .collect();
        PlanarImage::new(width, height, 3, data).unwrap()
    }

    /// The definition, pixel by pixel, in `f64`: what the separable `f32`
    /// passes must come within rounding of.
    fn direct(src: &PlanarImage, ow: u32, oh: u32) -> Vec<f64> {
        let weights = |from: u32, to: u32, x: u32| -> Vec<(usize, f64)> {
            let r = f64::from(from) / f64::from(to);
            let widen = r.max(1.0);
            let center = (f64::from(x) + 0.5) * r;
            let mut taps: Vec<(usize, f64)> = (0..from)
                .map(|j| (j as usize, lanczos((f64::from(j) + 0.5 - center) / widen)))
                .filter(|&(_, w)| w != 0.0)
                .collect();
            let total: f64 = taps.iter().map(|t| t.1).sum();
            for t in &mut taps {
                t.1 /= total;
            }
            taps
        };
        let (sw, sh) = (src.width(), src.height());
        let mut out = Vec::new();
        for c in 0..3 {
            let plane = src.plane(c);
            for y in 0..oh {
                let wy = weights(sh, oh, y);
                for x in 0..ow {
                    let wx = weights(sw, ow, x);
                    let mut v = 0.0;
                    for &(j, a) in &wy {
                        for &(i, b) in &wx {
                            v += a * b * f64::from(plane[j * sw as usize + i]);
                        }
                    }
                    out.push(v);
                }
            }
        }
        out
    }

    #[test]
    fn taps_sum_to_one_and_stay_inside_the_axis() {
        for (from, to) in [
            (1, 1),
            (1, 7),
            (7, 1),
            (10, 10),
            (13, 7),
            (7, 13),
            (5120, 2560),
            (720, 1080),
            (3, 2000),
        ] {
            let taps = AxisTaps::new(from, to);
            for x in 0..to {
                let (first, w) = taps.of(x);
                assert!(first + w.len() <= from as usize, "{from}→{to} at {x}");
                assert!(!w.is_empty());
                let total: f64 = w.iter().map(|&v| f64::from(v)).sum();
                assert!((total - 1.0).abs() < 1e-6, "{from}→{to} at {x}: {total}");
            }
        }
    }

    #[test]
    fn the_same_size_is_the_identity() {
        let src = image(23, 17, 1);
        let taps = (AxisTaps::new(23, 23), AxisTaps::new(17, 17));
        let mut out = Vec::new();
        resample(
            Placed {
                image: &src,
                origin: (0, 0),
            },
            (&taps.0, &taps.1),
            (0..23, 0..17),
            1,
            &mut out,
        )
        .unwrap();
        // At r = 1 every tap but the centre one falls on a zero of the kernel.
        for (a, b) in out.iter().zip(src.data()) {
            assert!((a - b).abs() <= 1e-6, "{a} {b}");
        }
    }

    #[test]
    fn separable_passes_match_the_definition() {
        for (sw, sh, ow, oh) in [
            (40, 30, 20, 15),
            (40, 30, 61, 47),
            (33, 21, 50, 14),
            (17, 9, 8, 25),
        ] {
            let src = image(sw, sh, sw + sh);
            let taps = (AxisTaps::new(sw, ow), AxisTaps::new(sh, oh));
            let mut out = Vec::new();
            resample(
                Placed {
                    image: &src,
                    origin: (0, 0),
                },
                (&taps.0, &taps.1),
                (0..ow, 0..oh),
                3,
                &mut out,
            )
            .unwrap();
            let want = direct(&src, ow, oh);
            for (i, (a, b)) in out.iter().zip(&want).enumerate() {
                assert!(
                    (f64::from(*a) - b).abs() < 2e-6,
                    "{sw}x{sh}→{ow}x{oh} at {i}: {a} {b}"
                );
            }
        }
    }

    #[test]
    fn any_rectangle_on_any_threads_gives_the_whole_frames_bits() {
        let (sw, sh, ow, oh) = (90, 70, 61, 101);
        let src = image(sw, sh, 3);
        let taps = (AxisTaps::new(sw, ow), AxisTaps::new(sh, oh));
        let mut whole = Vec::new();
        resample(
            Placed {
                image: &src,
                origin: (0, 0),
            },
            (&taps.0, &taps.1),
            (0..ow, 0..oh),
            1,
            &mut whole,
        )
        .unwrap();
        for threads in [1, 2, 5, 16] {
            for (cols, rows) in [
                (0..ow, 0..oh),
                (7..40, 13..14),
                (0..1, 50..101),
                (60..61, 0..9),
            ] {
                // The source cropped to what the rectangle reads, placed
                // where it lies in the frame.
                let (rx, ry) = (taps.0.reach(cols.clone()), taps.1.reach(rows.clone()));
                let mut data = Vec::new();
                for c in 0..3 {
                    for y in ry.clone() {
                        let row = &src.plane(c)[(y * sw) as usize..][..sw as usize];
                        data.extend_from_slice(&row[rx.start as usize..rx.end as usize]);
                    }
                }
                let crop = PlanarImage::new(rx.end - rx.start, ry.end - ry.start, 3, data).unwrap();
                let mut part = vec![5.0; 3];
                resample(
                    Placed {
                        image: &crop,
                        origin: (i64::from(rx.start), i64::from(ry.start)),
                    },
                    (&taps.0, &taps.1),
                    (cols.clone(), rows.clone()),
                    threads,
                    &mut part,
                )
                .unwrap();
                let (pw, ph) = (cols.len(), rows.len());
                for c in 0..3 {
                    for (j, y) in rows.clone().enumerate() {
                        for (i, x) in cols.clone().enumerate() {
                            let got = part[c * pw * ph + j * pw + i];
                            let want = whole[c * (ow * oh) as usize + (y * ow + x) as usize];
                            assert_eq!(
                                got.to_bits(),
                                want.to_bits(),
                                "{threads} threads at {x},{y}"
                            );
                        }
                    }
                }
                // A crop one pixel short of what the taps read is refused.
                if rx.start > 0 {
                    let err = resample(
                        Placed {
                            image: &crop,
                            origin: (i64::from(rx.start) + 1, i64::from(ry.start)),
                        },
                        (&taps.0, &taps.1),
                        (cols.clone(), rows.clone()),
                        threads,
                        &mut part,
                    )
                    .unwrap_err();
                    assert_eq!(err.code(), "internal_error");
                }
            }
        }
    }

    #[test]
    fn flat_fields_stay_flat_and_levels_survive() {
        for v in [0u16, 1, 32_768, 65_534, 65_535] {
            let (w, h) = (37, 29);
            let input: Vec<u8> = (0..w * h * 3).flat_map(|_| v.to_le_bytes()).collect();
            for to in [(74, 58), (18, 14), (100, 29), (37, 70)] {
                let mut r = Resampler::new(Resize { from: (w, h), to });
                let mut out = Vec::new();
                r.process(&input, w, h, &mut out).unwrap();
                assert_eq!(out.len(), frame_bytes(to.0, to.1));
                assert!(
                    out.chunks_exact(2)
                        .all(|b| u16::from_le_bytes([b[0], b[1]]) == v),
                    "{v} at {to:?}"
                );
            }
        }
    }

    #[test]
    fn sizes_follow_the_frame() {
        let r = Resize {
            from: (1280, 720),
            to: (2560, 1440),
        };
        assert_eq!(r.apply(1280, 720), (2560, 1440));
        assert_eq!(r.apply(640, 360), (1280, 720));
        assert_eq!(r.apply(1, 1), (2, 2));
        assert!(r.is_scale(2) && !r.is_scale(4));
        let odd = Resize {
            from: (720, 480),
            to: (1440, 1080),
        };
        assert_eq!(odd.apply(720, 480), (1440, 1080));
        assert_eq!(odd.apply(360, 240), (720, 540));
        let mut resampler = Resampler::new(odd);
        assert_eq!(resampler.output_size(720, 480), (1440, 1080));
        let err = resampler
            .process(&[0; 6], 720, 480, &mut Vec::new())
            .unwrap_err();
        assert_eq!(err.code, "invalid_request");
    }
}
