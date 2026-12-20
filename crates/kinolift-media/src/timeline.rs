//! Per-frame presentation timestamps.
//!
//! The timeline is the contract that makes restored output line up with the
//! source: output frame `i` carries exactly the timestamp of source frame
//! `i`, whatever the frame rate does. Film frames restored by inverse
//! telecine have no source frame of their own; [`film_timeline`] places
//! them from the frames they were made from. The timeline also answers the
//! questions the UI and planner ask (is this variable frame rate? how long
//! is frame `i`?).

use crate::probe::Rational;
use serde::{Deserialize, Serialize};

/// Convert `val` from time base `from` to `to`, rounding to nearest with
/// ties away from zero (FFmpeg's `av_rescale_q`). Returns the value and
/// whether the conversion was exact.
pub fn rescale(val: i64, from: Rational, to: Rational) -> (i64, bool) {
    let num = i128::from(val) * i128::from(from.num) * i128::from(to.den);
    let den = i128::from(from.den) * i128::from(to.num);
    let (den, num) = if den < 0 { (-den, -num) } else { (den, num) };
    if den == 0 {
        // A zero time base has no answer; saturate as an overflow does.
        let out = match num.signum() {
            -1 => i64::MIN,
            0 => 0,
            _ => i64::MAX,
        };
        return (out, false);
    }
    // Round the magnitude, then restore the sign: halves move away from 0.
    let magnitude = num.unsigned_abs();
    let den_abs = den.unsigned_abs();
    let (q, r) = (magnitude / den_abs, magnitude % den_abs);
    let rounded_magnitude = if 2 * r >= den_abs { q + 1 } else { q };
    let rounded = i128::try_from(rounded_magnitude).unwrap_or(i128::MAX);
    let rounded = if num < 0 { -rounded } else { rounded };
    let out = i64::try_from(rounded).unwrap_or(if rounded < 0 { i64::MIN } else { i64::MAX });
    (out, r == 0)
}

/// FFmpeg's own threshold (`-dts_delta_threshold`, 10 s) beyond which a
/// timestamp jump in an MPEG-TS/PS stream is a discontinuity (a splice,
/// joined recordings) rather than a pause in the signal.
pub const DISCONTINUITY_THRESHOLD_S: f64 = 10.0;

/// Whether a demuxer (ffprobe's comma-separated `format_name`) marks its
/// timestamps as discontinuous (`AVFMT_TS_DISCONT`): there a forward jump
/// is not necessarily time that passed.
pub fn has_discontinuous_timestamps(format_name: &str) -> bool {
    format_name
        .split(',')
        .any(|f| matches!(f.trim(), "mpegts" | "mpegtsraw" | "mpeg" | "hls" | "dhav"))
}

/// A place where consecutive timestamps are far apart or go backwards.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Jump {
    /// Index of the frame after the jump.
    pub frame: usize,
    /// Time of the frame before the jump, seconds.
    pub at_s: f64,
    /// Distance from the frame before to the frame after, seconds:
    /// negative when the timestamps go back.
    pub delta_s: f64,
}

/// What [`inspect_timestamps`] found in raw decoded timestamps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimestampInspection {
    /// Typical frame duration in ticks (median of the forward steps); 0
    /// when there are none.
    pub typical_delta: i64,
    /// Forward steps longer than the gap threshold, in order (at most
    /// [`TimestampInspection::MAX_LISTED`]).
    pub gaps: Vec<Jump>,
    /// How many forward steps exceeded the gap threshold in all.
    pub gap_count: usize,
    /// The step back that starts the worst repair, when the repair would
    /// move a frame by more than two typical frame durations: the
    /// timestamps restart rather than wobble.
    pub restart: Option<Jump>,
    /// Frames whose timestamps do not increase and must be moved.
    pub repaired: u32,
    /// Largest distance a repaired frame moves, in ticks.
    pub max_repair: i64,
}

impl TimestampInspection {
    /// Most gaps listed individually.
    pub const MAX_LISTED: usize = 16;
}

/// Inspect raw decoded timestamps (presentation order, before any repair)
/// for gaps longer than `gap_threshold_s` and for steps back that a local
/// repair cannot absorb.
///
/// Repair here means what [`Timeline::from_decoded`] does: a timestamp
/// that does not increase is moved one tick past its predecessor. Moving a
/// frame by up to two typical frame durations keeps every later frame in
/// place (duplicated or overlapping timestamps at a splice); anything more
/// would squeeze a whole stretch of the video into a few ticks.
#[allow(
    clippy::cast_precision_loss,
    reason = "timestamps in ticks stay far below 2^53 (millennia at any real time base), where f64 is exact"
)]
pub fn inspect_timestamps(
    time_base: Rational,
    pts: &[i64],
    gap_threshold_s: f64,
) -> TimestampInspection {
    let tb = time_base.as_f64();
    let mut forward: Vec<i64> = pts
        .windows(2)
        .map(|w| w[1].saturating_sub(w[0]))
        .filter(|d| *d > 0)
        .collect();
    let typical_delta = if forward.is_empty() {
        0
    } else {
        let mid = forward.len() / 2;
        *forward.select_nth_unstable(mid).1
    };
    let mut out = TimestampInspection {
        typical_delta,
        gaps: Vec::new(),
        gap_count: 0,
        restart: None,
        repaired: 0,
        max_repair: 0,
    };
    let Some(&first) = pts.first() else {
        return out;
    };
    let limit = 2 * typical_delta.max(1);
    let mut last = first;
    let mut run_start: Option<Jump> = None;
    for i in 1..pts.len() {
        let (prev_raw, raw) = (pts[i - 1], pts[i]);
        let step = raw.saturating_sub(prev_raw);
        if step > 0 && step as f64 * tb > gap_threshold_s {
            out.gap_count += 1;
            if out.gaps.len() < TimestampInspection::MAX_LISTED {
                out.gaps.push(Jump {
                    frame: i,
                    at_s: prev_raw as f64 * tb,
                    delta_s: step as f64 * tb,
                });
            }
        }
        if raw <= last {
            let jump = Jump {
                frame: i,
                at_s: prev_raw as f64 * tb,
                delta_s: step as f64 * tb,
            };
            let start = *run_start.get_or_insert(jump);
            let moved = last + 1;
            let distance = moved.saturating_sub(raw);
            out.repaired += 1;
            if distance > out.max_repair {
                out.max_repair = distance;
                if distance > limit && out.restart.is_none() {
                    out.restart = Some(start);
                }
            }
            last = moved;
        } else {
            run_start = None;
            last = raw;
        }
    }
    out
}

/// Where the timestamps came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    /// Read from decoded frames.
    Decoded,
    /// The stream had no usable timestamps; generated from the frame rate.
    Synthesized,
    /// Film frames restored by inverse telecine, timed from the decoded
    /// frames they were made from: the film's own cadence, which starts
    /// again at the source time of the first frame after every pause.
    /// FFmpeg's `decimate` numbers its frames instead, so the decoder
    /// cannot match these timestamps; it checks the frame count.
    Retimed,
}

/// The largest time base in which both `a` and `b` are whole numbers of
/// ticks (their rational greatest common divisor), or `None` when either is
/// not positive or the result does not fit.
pub fn common_time_base(a: Rational, b: Rational) -> Option<Rational> {
    if a.num <= 0 || a.den <= 0 || b.num <= 0 || b.den <= 0 {
        return None;
    }
    let (an, ad) = (i128::from(a.num), i128::from(a.den));
    let (bn, bd) = (i128::from(b.num), i128::from(b.den));
    // a = an·bd / (ad·bd) and b = bn·ad / (ad·bd): the common tick is the
    // gcd of the two numerators over the shared denominator.
    let num = gcd(an.checked_mul(bd)?, bn.checked_mul(ad)?);
    let den = ad.checked_mul(bd)?;
    let g = gcd(num, den);
    Some(Rational::new(
        i64::try_from(num / g).ok()?,
        i64::try_from(den / g).ok()?,
    ))
}

/// How regularly frames are spaced.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Cadence {
    /// Every frame has the same duration (within one tick of rounding).
    Constant {
        /// Frames per second.
        rate: Rational,
    },
    /// Frame durations vary.
    Variable {
        /// Shortest frame duration, seconds.
        min_s: f64,
        /// Longest frame duration, seconds.
        max_s: f64,
        /// Average frames per second.
        average_fps: f64,
    },
    /// Fewer than two frames.
    Single,
}

/// Presentation timestamps of every frame, in presentation order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Timeline {
    /// Time base of `pts`.
    pub time_base: Rational,
    /// Timestamps, strictly increasing.
    pub pts: Vec<i64>,
    /// Where they came from.
    pub origin: Origin,
    /// How many timestamps had to be moved to make the sequence strictly
    /// increasing (damaged or oddly muxed sources).
    pub repaired: u32,
}

/// Frame rates that real video uses, for snapping measured averages.
const STANDARD_RATES: &[(i64, i64)] = &[
    (24_000, 1001),
    (24, 1),
    (25, 1),
    (30_000, 1001),
    (30, 1),
    (48, 1),
    (50, 1),
    (60_000, 1001),
    (60, 1),
    (90, 1),
    (100, 1),
    (120_000, 1001),
    (120, 1),
    (144, 1),
    (240, 1),
    (15, 1),
    (12, 1),
    (10, 1),
    (16, 1),
    (18, 1),
];

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs()
}

impl Timeline {
    /// Build a timeline from decoded timestamps, repairing any that do not
    /// strictly increase by moving them one tick past their predecessor.
    pub fn from_decoded(time_base: Rational, mut pts: Vec<i64>) -> Self {
        let mut repaired = 0;
        for i in 1..pts.len() {
            if pts[i] <= pts[i - 1] {
                pts[i] = pts[i - 1].saturating_add(1);
                repaired += 1;
            }
        }
        Self {
            time_base,
            pts,
            origin: Origin::Decoded,
            repaired,
        }
    }

    /// Generate `frames` timestamps at a constant `rate`, starting at
    /// `start` (in `time_base` units), for streams without timestamps.
    pub fn synthesized(time_base: Rational, rate: Rational, frames: usize, start: i64) -> Self {
        // pts_i = start + i * (1/rate) / time_base, computed exactly then rounded.
        let step = Rational::new(rate.den * time_base.den, rate.num * time_base.num);
        let pts = (0..frames)
            .map(|i| {
                let (v, _) = rescale(
                    i64::try_from(i).unwrap_or(i64::MAX),
                    step,
                    Rational::new(1, 1),
                );
                start + v
            })
            .collect();
        Self {
            time_base,
            pts,
            origin: Origin::Synthesized,
            repaired: 0,
        }
    }

    /// Number of frames.
    pub fn len(&self) -> usize {
        self.pts.len()
    }

    /// Whether there are no frames.
    pub fn is_empty(&self) -> bool {
        self.pts.is_empty()
    }

    /// Timestamp of frame `i` in seconds.
    #[allow(
        clippy::cast_precision_loss,
        reason = "timestamps in ticks stay far below 2^53 (millennia at any real time base), where f64 is exact"
    )]
    pub fn seconds(&self, i: usize) -> f64 {
        self.pts[i] as f64 * self.time_base.as_f64()
    }

    fn deltas(&self) -> impl Iterator<Item = i64> + '_ {
        self.pts.windows(2).map(|w| w[1] - w[0])
    }

    /// The typical frame duration in ticks (median of the deltas); 0 for
    /// fewer than two frames.
    pub fn median_delta(&self) -> i64 {
        let mut d: Vec<i64> = self.deltas().collect();
        if d.is_empty() {
            return 0;
        }
        let mid = d.len() / 2;
        *d.select_nth_unstable(mid).1
    }

    /// Duration of frame `i` in ticks: the gap to the next frame, or the
    /// median duration for the last frame.
    pub fn duration(&self, i: usize) -> i64 {
        if i + 1 < self.pts.len() {
            self.pts[i + 1].saturating_sub(self.pts[i])
        } else {
            self.median_delta().max(1)
        }
    }

    /// Timestamp just after the last frame ends.
    pub fn end_pts(&self) -> Option<i64> {
        self.pts
            .last()
            .map(|&p| p + self.duration(self.pts.len() - 1))
    }

    /// Seconds from the start of the first frame to the end of the last
    /// (the last frame lasts the median frame duration); 0 when empty.
    #[allow(
        clippy::cast_precision_loss,
        reason = "timestamps in ticks stay far below 2^53 (millennia at any real time base), where f64 is exact"
    )]
    pub fn span_seconds(&self) -> f64 {
        match (self.pts.first(), self.end_pts()) {
            (Some(&first), Some(end)) => (end - first) as f64 * self.time_base.as_f64(),
            _ => 0.0,
        }
    }

    /// Average frame rate over the whole timeline, exactly.
    pub fn average_rate(&self) -> Option<Rational> {
        let (first, last) = (*self.pts.first()?, *self.pts.last()?);
        let span = i128::from(last - first);
        if span <= 0 {
            return None;
        }
        // (n-1) frames over span·tb seconds.
        let num = i128::try_from(self.pts.len() - 1).ok()? * i128::from(self.time_base.den);
        let den = span * i128::from(self.time_base.num);
        let g = gcd(num, den);
        let (num, den) = (num / g, den / g);
        Some(Rational::new(
            i64::try_from(num).ok()?,
            i64::try_from(den).ok()?,
        ))
    }

    /// The frame rate the video is made at, as a container announces it and
    /// as encoders' rate control and levels expect it. Unlike
    /// [`Timeline::average_rate`], pauses and dropped frames do not lower
    /// it.
    ///
    /// It is the average over the gaps between frames that are not pauses.
    /// A pause is a gap of more than one and a half typical frame durations
    /// (the median gap): a dropped frame or a pause leaves at least two,
    /// while a 3:2 cadence alternates frames of two and three fields, one
    /// and a half apart, and time bases that do not divide the frame
    /// duration (Matroska's milliseconds) alternate durations a tick apart.
    /// Averaging those, rather than taking the median gap alone, gives the
    /// rate exactly. The result is snapped to a standard rate within
    /// 0.03 %, or else is the closest fraction whose terms are at most
    /// 1 001 000. `None` for fewer than two frames.
    pub fn nominal_rate(&self) -> Option<Rational> {
        /// The largest term of a nominal rate: generous for any real rate,
        /// and well within what every muxer and encoder accepts.
        const MAX_TERM: u128 = 1_001_000;
        let median = i128::from(self.median_delta());
        if median <= 0 {
            return None;
        }
        let tolerance = (median / 500).max(1);
        let pause = median.checked_mul(3)? / 2 + tolerance;
        let (mut sum, mut count) = (0i128, 0i128);
        for d in self.deltas().map(i128::from) {
            if d > 0 && d <= pause {
                sum = sum.checked_add(d)?;
                count += 1;
            }
        }
        // count frames over sum·tb seconds.
        let num = u128::try_from(count.checked_mul(i128::from(self.time_base.den))?).ok()?;
        let den = u128::try_from(sum.checked_mul(i128::from(self.time_base.num))?).ok()?;
        if num == 0 || den == 0 {
            return None;
        }
        let (num, den) = crate::nut::best_fraction(num, den, MAX_TERM);
        Some(snap_rate(Rational::new(
            i64::try_from(num).ok()?,
            i64::try_from(den).ok()?,
        )))
    }

    /// Classify the spacing of frames.
    #[allow(
        clippy::cast_precision_loss,
        reason = "timestamps in ticks stay far below 2^53 (millennia at any real time base), where f64 is exact"
    )]
    pub fn cadence(&self) -> Cadence {
        let (Some(min), Some(max)) = (self.deltas().min(), self.deltas().max()) else {
            return Cadence::Single;
        };
        let median = self.median_delta();
        // Containers with coarse time bases (Matroska's 1 ms) round frame
        // durations, so 23.976 fps alternates 41 and 42 ms. Allow one tick.
        let tolerance = 1.max(median / 500);
        let average = self.average_rate();
        if max - min <= tolerance
            && let Some(avg) = average
        {
            return Cadence::Constant {
                rate: snap_rate(avg),
            };
        }
        let tb = self.time_base.as_f64();
        Cadence::Variable {
            min_s: min as f64 * tb,
            max_s: max as f64 * tb,
            average_fps: average.map_or(0.0, Rational::as_f64),
        }
    }

    /// Index of the first frame at or after `pts`.
    pub fn index_at_or_after(&self, pts: i64) -> usize {
        self.pts.partition_point(|&p| p < pts)
    }
}

/// How long a film frame lasts, in the time base the film is timed in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FilmPeriod {
    /// Time base of the film timeline.
    time_base: Rational,
    /// Ticks of `time_base` in one tick of the source's time base.
    scale: i128,
    /// Film frame duration in ticks of `time_base`: `num / den`.
    num: i128,
    /// See `num`; 1 when the duration is exact.
    den: i128,
}

/// The film frame duration for a source whose unbroken stretches add up to
/// `sum` ticks of `source_tb` over `count` steps, the longest stretch being
/// `longest` steps. 3:2 pulldown turns four film frames into five video
/// frames, so a film frame lasts five quarters of a source frame.
///
/// When a standard rate fits the measured one closely enough that the
/// difference adds up to less than a quarter of a frame over the longest
/// stretch, the duration is that rate's, exactly (1001/24000 s from NTSC
/// video), in the largest time base that holds both it and the source's
/// ticks. Otherwise it is the measured average, in the source's ticks.
#[allow(
    clippy::cast_precision_loss,
    reason = "timestamps in ticks stay far below 2^53 (millennia at any real time base), where f64 is exact"
)]
fn film_period(source_tb: Rational, sum: i128, count: i128, longest: usize) -> FilmPeriod {
    let measured = FilmPeriod {
        time_base: source_tb,
        scale: 1,
        num: 5 * sum,
        den: 4 * count,
    };
    if source_tb.num <= 0 || source_tb.den <= 0 || count <= 0 {
        return measured;
    }
    let average = sum as f64 / count as f64;
    let ticks_per_second = source_tb.den as f64 / source_tb.num as f64;
    let best = STANDARD_RATES
        .iter()
        .map(|&(n, d)| {
            let period = d as f64 / n as f64 * ticks_per_second;
            ((n, d), (period - average).abs())
        })
        .filter(|(_, error)| error * longest as f64 <= 0.25 * average)
        .min_by(|a, b| a.1.total_cmp(&b.1));
    let Some(((rate_num, rate_den), _)) = best else {
        return measured;
    };
    // A film frame lasts 5/4 of a source frame: 5·den / (4·num) seconds.
    let (film_num, film_den) = (5 * i128::from(rate_den), 4 * i128::from(rate_num));
    let g = gcd(film_num, film_den);
    let (Ok(period_num), Ok(period_den)) =
        (i64::try_from(film_num / g), i64::try_from(film_den / g))
    else {
        return measured;
    };
    let film = Rational::new(period_num, period_den);
    let Some(q) = common_time_base(source_tb, film) else {
        return measured;
    };
    // FFmpeg keeps time bases in 32-bit integers.
    let limit = i64::from(i32::MAX);
    if q.num > limit || q.den > limit {
        return measured;
    }
    // Both are whole numbers of ticks by construction; check anyway.
    let ticks = |r: Rational| -> Option<i128> {
        let num = i128::from(r.num) * i128::from(q.den);
        let den = i128::from(r.den) * i128::from(q.num);
        (den != 0 && num % den == 0).then(|| num / den)
    };
    match (ticks(source_tb), ticks(film)) {
        (Some(scale), Some(frame)) if scale > 0 && frame > 0 => FilmPeriod {
            time_base: q,
            scale,
            num: frame,
            den: 1,
        },
        _ => measured,
    }
}

/// `a / b` rounded down, for `b > 0`.
fn div_floor(a: i128, b: i128) -> i128 {
    a.div_euclid(b)
}

/// Time the film frames restored by inverse telecine.
///
/// `source` holds the timestamp of every decoded frame in `source_tb`,
/// strictly increasing (repaired as [`Timeline::from_decoded`] does), and
/// `made_from[k]` the index in `source` of the decoded frame film frame `k`
/// was made from, strictly increasing and in range. FFmpeg's `decimate`
/// numbers its output frames instead of timing them: from its guess at the
/// source's frame rate (often 30 fps for 29.97 fps video), straight across
/// every pause in the source. This places them from the source's own
/// timestamps instead.
///
/// The film runs at four fifths of the source's frame rate, which is
/// measured from the source's timestamps and, when a standard rate fits it
/// (see `film_period`), taken exactly, so film frames get exact, even
/// durations: 1001/24000 s from NTSC video.
///
/// Wherever the source pauses (decoded frames more than one and a half
/// frames apart), the film's cadence starts again. Each unbroken stretch is
/// placed where its frames sit in the source on average, so the pictures
/// stay in step with the sound across every pause, and the output keeps the
/// pause as the source plays it. A stretch whose even cadence would put a
/// frame more than two source frames from where it sits in the source
/// (a rate that changes without a pause) keeps the source times of the
/// frames its film frames were made from.
///
/// Out-of-range indices are skipped rather than trusted; the caller checks
/// the map first.
pub fn film_timeline(source_tb: Rational, source: &[i64], made_from: &[usize]) -> Timeline {
    let made_from: Vec<usize> = made_from
        .iter()
        .copied()
        .filter(|&i| i < source.len())
        .collect();
    let steps: Vec<i128> = source
        .windows(2)
        .map(|w| i128::from(w[1]) - i128::from(w[0]))
        .collect();
    let typical = {
        let mut sorted: Vec<i128> = steps.iter().copied().filter(|&d| d > 0).collect();
        if sorted.is_empty() {
            0
        } else {
            let mid = sorted.len() / 2;
            *sorted.select_nth_unstable(mid).1
        }
    };
    // A step of more than one and a half typical frames is a pause.
    let is_pause = |d: i128| 2 * d > 3 * typical;
    let (mut sum, mut count, mut run, mut longest) = (0i128, 0i128, 0usize, 0usize);
    // pauses_up_to[j]: pauses among the steps that end at or before frame j.
    let mut pauses_up_to = Vec::with_capacity(source.len());
    pauses_up_to.push(0usize);
    for &d in &steps {
        let mut pauses = pauses_up_to.last().copied().unwrap_or(0);
        if is_pause(d) {
            pauses += 1;
            run = 0;
        } else {
            sum += d;
            count += 1;
            run += 1;
            longest = longest.max(run);
        }
        pauses_up_to.push(pauses);
    }
    if count == 0 {
        // Too few frames to measure a rate: keep the source times.
        return Timeline {
            time_base: source_tb,
            pts: made_from.iter().map(|&i| source[i]).collect(),
            origin: Origin::Retimed,
            repaired: 0,
        };
    }
    let period = film_period(source_tb, sum, count, longest);
    let source_at = |k: usize| i128::from(source[made_from[k]]) * period.scale;
    let clamp = |t: i128| i64::try_from(t).unwrap_or(if t < 0 { i64::MIN } else { i64::MAX });

    let mut pts: Vec<i64> = Vec::with_capacity(made_from.len());
    let mut repaired = 0u32;
    let mut start = 0;
    while start < made_from.len() {
        let mut end = start + 1;
        while end < made_from.len()
            && pauses_up_to[made_from[end]] == pauses_up_to[made_from[end - 1]]
        {
            end += 1;
        }
        let stretch: Vec<i128> = (start..end).map(source_at).collect();
        // A stretch that cannot keep an even cadence keeps its source times.
        let placed = place_stretch(&period, &stretch).unwrap_or(stretch);
        for t in placed {
            let mut t = clamp(t);
            if let Some(&last) = pts.last()
                && t <= last
            {
                t = last.saturating_add(1);
                repaired += 1;
            }
            pts.push(t);
        }
        start = end;
    }
    Timeline {
        time_base: period.time_base,
        pts,
        origin: Origin::Retimed,
        repaired,
    }
}

/// The film frames of one unbroken stretch, whose source times are
/// `source_at`, at an even cadence and at the phase that fits those times
/// best (least squares). `None` when that cadence strays more than two
/// source frames from them, or the arithmetic overflows.
fn place_stretch(period: &FilmPeriod, source_at: &[i128]) -> Option<Vec<i128>> {
    let len = i128::try_from(source_at.len()).ok()?;
    if len == 0 {
        return Some(Vec::new());
    }
    // Frame i lands at a + i·F with a = mean(S_i − i·F). In integers:
    // T_i = round((den·ΣS − num·Σi + i·num·len) / (den·len)), halves up,
    // so an exact duration gives exactly even steps.
    let sum_s = source_at
        .iter()
        .try_fold(0i128, |acc, &s| acc.checked_add(s))?;
    let sum_i = len.checked_mul(len - 1)? / 2;
    let d = period.den.checked_mul(len)?;
    let base = period
        .den
        .checked_mul(sum_s)?
        .checked_sub(period.num.checked_mul(sum_i)?)?;
    let step = period.num.checked_mul(len)?;
    let placed: Vec<i128> = (0..len)
        .map(|i| {
            let n = base.checked_add(i.checked_mul(step)?)?;
            Some(div_floor(
                n.checked_mul(2)?.checked_add(d)?,
                d.checked_mul(2)?,
            ))
        })
        .collect::<Option<_>>()?;
    // Two source frames are 8/5 of a film frame: |T − S|·5·den ≤ 8·num.
    let limit = period.num.checked_mul(8)?;
    for (&t, &s) in placed.iter().zip(source_at) {
        let off = t.checked_sub(s)?.checked_abs()?;
        if off.checked_mul(5)?.checked_mul(period.den)? > limit {
            return None;
        }
    }
    Some(placed)
}

/// Snap a measured rate to the nearest standard rate within 0.03 %, else
/// keep it. The tolerance must stay well under the 0.1 % that separates
/// NTSC rates from their integer neighbours (29.97 vs 30).
pub fn snap_rate(rate: Rational) -> Rational {
    let f = rate.as_f64();
    STANDARD_RATES
        .iter()
        .map(|&(n, d)| Rational::new(n, d))
        .map(|r| (r, (r.as_f64() - f).abs()))
        .filter(|(_, err)| *err <= f * 0.0003)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(rate, |(r, _)| r)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TB: Rational = Rational::new(1, 15360);

    #[test]
    fn rescale_exact_and_rounded() {
        assert_eq!(rescale(2048, Rational::new(1, 61440), TB), (512, true));
        assert_eq!(
            rescale(1, Rational::new(1, 30), Rational::new(1, 1000)),
            (33, false)
        );
        assert_eq!(
            rescale(2, Rational::new(1, 30), Rational::new(1, 1000)),
            (67, false)
        );
        assert_eq!(
            rescale(-1, Rational::new(1, 30), Rational::new(1, 1000)),
            (-33, false)
        );
        assert_eq!(
            rescale(1001, Rational::new(1, 30000), Rational::new(1, 60000)),
            (2002, true)
        );
    }

    #[test]
    fn rescale_ties_round_away_from_zero() {
        // FFmpeg's av_rescale_q: -1.5 becomes -2, as 1.5 becomes 2.
        let half = Rational::new(1, 2);
        let one = Rational::new(1, 1);
        assert_eq!(rescale(3, half, one), (2, false));
        assert_eq!(rescale(-3, half, one), (-2, false));
        assert_eq!(rescale(1, half, one), (1, false));
        assert_eq!(rescale(-1, half, one), (-1, false));
        assert_eq!(rescale(-5, Rational::new(1, 10), one), (-1, false));
        // Not a tie: nearest either way.
        assert_eq!(rescale(-7, Rational::new(1, 10), one), (-1, false));
        assert_eq!(rescale(-3, Rational::new(1, 10), one), (0, false));
        // A negative divisor flips the sign of the result, not the rounding.
        assert_eq!(rescale(3, half, Rational::new(-1, 1)), (-2, false));
        // A zero time base saturates instead of dividing by zero.
        let zero = Rational::new(1, 0);
        assert_eq!(rescale(5, zero, one), (i64::MAX, false));
        assert_eq!(rescale(-5, zero, one), (i64::MIN, false));
        assert_eq!(rescale(0, one, Rational::new(0, 1)), (0, false));
    }

    #[test]
    fn inspection_finds_gaps_and_restarts() {
        let tb = Rational::new(1, 90_000);
        // 25 fps with a 3 s pause after frame 4: a gap, nothing to repair.
        let mut pts: Vec<i64> = (0..5).map(|i| i * 3600).collect();
        pts.extend((0..5).map(|i| 14_400 + 270_000 + i * 3600));
        let r = inspect_timestamps(tb, &pts, 1.0);
        assert_eq!(r.typical_delta, 3600);
        assert_eq!(r.gap_count, 1);
        assert_eq!(r.gaps[0].frame, 5);
        assert!((r.gaps[0].delta_s - 3.0).abs() < 1e-9);
        assert!((r.gaps[0].at_s - 0.16).abs() < 1e-9);
        assert!(r.restart.is_none());
        assert_eq!(r.repaired, 0);

        // The clock restarts at 0 after 2 s: every later frame would have
        // to be squeezed, so this is a restart, not a repair.
        let mut pts: Vec<i64> = (0..50).map(|i| i * 3600).collect();
        pts.extend((0..50).map(|i| i * 3600));
        let r = inspect_timestamps(tb, &pts, 10.0);
        let restart = r.restart.expect("a restart");
        assert_eq!(restart.frame, 50);
        assert!((restart.delta_s + 1.96).abs() < 1e-9);
        assert_eq!(r.gap_count, 0);

        // A one-frame overlap at a splice and a duplicate timestamp are
        // local: repaired, no restart.
        let pts = vec![
            0,
            3600,
            7200,
            3600 * 3,
            3600 * 3,
            3600 * 5,
            3600 * 4,
            3600 * 7,
        ];
        let r = inspect_timestamps(tb, &pts, 10.0);
        assert!(r.restart.is_none(), "{r:?}");
        assert_eq!(r.repaired, 2);
        assert_eq!(r.max_repair, 3601);

        // No forward step at all.
        let r = inspect_timestamps(tb, &[5, 5, 5], 10.0);
        assert_eq!(r.typical_delta, 0);
        assert!(inspect_timestamps(tb, &[], 10.0).gaps.is_empty());
    }

    #[test]
    fn discontinuous_formats() {
        assert!(has_discontinuous_timestamps("mpegts"));
        assert!(has_discontinuous_timestamps("mpeg"));
        assert!(has_discontinuous_timestamps("hls"));
        assert!(!has_discontinuous_timestamps("mov,mp4,m4a,3gp,3g2,mj2"));
        assert!(!has_discontinuous_timestamps("matroska,webm"));
        assert!(!has_discontinuous_timestamps("mpegvideo"));
    }

    #[test]
    fn constant_rate_is_snapped() {
        let t = Timeline::from_decoded(TB, (0..100).map(|i| i * 512).collect());
        assert_eq!(
            t.cadence(),
            Cadence::Constant {
                rate: Rational::new(30, 1)
            }
        );
        // Matroska-style 1 ms rounding of 23.976 fps.
        let ms = Rational::new(1, 1000);
        let pts: Vec<i64> = (0..240).map(|i| (i * 1001 + 12) / 24).collect();
        let t = Timeline::from_decoded(ms, pts);
        assert_eq!(
            t.cadence(),
            Cadence::Constant {
                rate: Rational::new(24_000, 1001)
            }
        );
        // NTSC stays NTSC, integer stays integer.
        assert_eq!(
            snap_rate(Rational::new(2997, 100)),
            Rational::new(30_000, 1001)
        );
        assert_eq!(snap_rate(Rational::new(29_999, 1000)), Rational::new(30, 1));
        // Odd rates are kept as measured.
        assert_eq!(
            snap_rate(Rational::new(1234, 100)),
            Rational::new(1234, 100)
        );
    }

    #[test]
    fn variable_rate_is_detected() {
        // Every tenth frame lasts half as long again.
        let pts: Vec<i64> = (0..115).map(|n| n * 512 + (n / 10) * 256).collect();
        let t = Timeline::from_decoded(TB, pts);
        assert!(matches!(t.cadence(), Cadence::Variable { .. }));
        assert_eq!(t.repaired, 0);
    }

    #[test]
    fn repairs_non_increasing() {
        let t = Timeline::from_decoded(TB, vec![0, 512, 512, 400, 2048]);
        assert_eq!(t.pts, vec![0, 512, 513, 514, 2048]);
        assert_eq!(t.repaired, 2);
    }

    #[test]
    fn common_time_bases() {
        let film = Rational::new(1001, 24_000);
        // MPEG-TS/PS clock and film frames: a quarter of a 90 kHz tick.
        assert_eq!(
            common_time_base(Rational::new(1, 90_000), film),
            Some(Rational::new(1, 360_000))
        );
        // Matroska's milliseconds: 1001 ticks per film frame.
        assert_eq!(
            common_time_base(Rational::new(1, 1000), film),
            Some(Rational::new(1, 24_000))
        );
        // NTSC AVI, one tick per video frame.
        assert_eq!(
            common_time_base(Rational::new(1001, 30_000), film),
            Some(Rational::new(1001, 120_000))
        );
        assert_eq!(common_time_base(film, film), Some(film));
        assert_eq!(common_time_base(Rational::new(0, 1), film), None);
        assert_eq!(common_time_base(Rational::new(1, 0), film), None);
        assert_eq!(
            common_time_base(Rational::new(1, i64::MAX), Rational::new(1, i64::MAX - 1)),
            None
        );
    }

    /// Indices of the decoded frames 3:2 film frames are made from: one in
    /// every five is dropped, at `phase`.
    fn kept(frames: usize, phase: usize) -> Vec<usize> {
        (0..frames).filter(|i| i % 5 != phase).collect()
    }

    #[test]
    fn film_frames_follow_the_film_cadence() {
        let ts = Rational::new(1, 90_000);
        let source: Vec<i64> = (0..240).map(|i| 1_026_000 + i * 3003).collect();
        let t = film_timeline(ts, &source, &kept(240, 2));
        assert_eq!(t.origin, Origin::Retimed);
        assert_eq!(t.len(), 192);
        assert_eq!(t.repaired, 0);
        // Exactly 1001/24000 s per frame, in a quarter of a 90 kHz tick.
        assert_eq!(t.time_base, Rational::new(1, 360_000));
        assert!(t.pts.windows(2).all(|w| w[1] - w[0] == 15_015));
        assert_eq!(
            t.cadence(),
            Cadence::Constant {
                rate: Rational::new(24_000, 1001)
            }
        );
        // Placed where the film frames sit in the source on average: the
        // kept frames 0, 1, 3, 4 of each cycle sit 0, -1/4, +1/2, +1/4 of a
        // source frame from an even cadence, 1/8 of a frame on average.
        assert_eq!(t.pts[0], 1_026_000 * 4 + 1502);
    }

    #[test]
    fn film_frames_keep_the_pauses_of_the_source() {
        let ts = Rational::new(1, 90_000);
        // 120 frames, a 3 s pause, 120 more.
        let mut source: Vec<i64> = (0..120).map(|i| 1_026_000 + i * 3003).collect();
        let resume = source[119] + 3003 + 270_000;
        source.extend((0..120).map(|i| resume + i * 3003));
        let made_from = kept(240, 2);
        let t = film_timeline(ts, &source, &made_from);
        assert_eq!(t.len(), 192);
        let long: Vec<usize> = t
            .pts
            .windows(2)
            .enumerate()
            .filter(|(_, w)| w[1] - w[0] != 15_015)
            .map(|(i, _)| i)
            .collect();
        // The film's cadence everywhere but across the pause.
        assert_eq!(long, vec![95]);
        // The first film frame after the pause, made from the first decoded
        // frame after it, is shown where that frame is (1/8 frame later).
        assert_eq!(made_from[96], 120);
        assert_eq!(t.pts[96], source[120] * 4 + 1502);
        // So the film lasts as long as the source, pause included.
        let source_span =
            f64::from(u32::try_from(source[239] + 3003 - source[0]).unwrap()) / 90_000.0;
        assert!(
            (t.span_seconds() - source_span).abs() < 0.05,
            "{}",
            t.span_seconds()
        );
    }

    #[test]
    fn rounded_millisecond_timestamps_still_give_exact_film_frames() {
        // Matroska rounds 29.97 fps to whole milliseconds (33 or 34 ms).
        let ms = Rational::new(1, 1000);
        let source: Vec<i64> = (0..300).map(|i| (i * 1001 + 15) / 30).collect();
        let t = film_timeline(ms, &source, &kept(300, 4));
        assert_eq!(t.time_base, Rational::new(1, 24_000));
        assert!(t.pts.windows(2).all(|w| w[1] - w[0] == 1001));
    }

    #[test]
    fn an_unusual_rate_is_measured() {
        let tb = Rational::new(1, 90_000);
        let source: Vec<i64> = (0..200).map(|i| i * 3333).collect();
        let t = film_timeline(tb, &source, &kept(200, 0));
        assert_eq!(t.time_base, tb);
        // Five quarters of 3333 ticks is 4166.25: steps of 4166 and 4167.
        assert!(
            t.pts
                .windows(2)
                .all(|w| (4166..=4167).contains(&(w[1] - w[0])))
        );
    }

    #[test]
    fn a_rate_that_changes_without_a_pause_keeps_the_source_times() {
        let tb = Rational::new(1, 90_000);
        // 29.97 fps, then 25 fps: no step is a pause, but no one cadence
        // fits both halves.
        let mut source: Vec<i64> = (0..200).map(|i| i * 3003).collect();
        let last = source[199];
        source.extend((1..=200).map(|i| last + i * 3600));
        let made_from = kept(400, 1);
        let t = film_timeline(tb, &source, &made_from);
        assert_eq!(t.time_base, tb);
        let expected: Vec<i64> = made_from.iter().map(|&i| source[i]).collect();
        assert_eq!(t.pts, expected);
    }

    #[test]
    fn stretches_never_overlap() {
        let tb = Rational::new(1, 90_000);
        // Every decoded frame kept (no pulldown), so each stretch's even
        // film cadence runs ahead of its frames; the short pause between
        // the stretches is not enough to keep them apart.
        let mut source: Vec<i64> = (0..10).map(|i| i * 3003).collect();
        source.extend((0..10).map(|i| 9 * 3003 + 4600 + i * 3003));
        let all: Vec<usize> = (0..20).collect();
        let t = film_timeline(tb, &source, &all);
        assert!(t.pts.windows(2).all(|w| w[1] > w[0]), "{:?}", t.pts);
        assert_eq!(t.repaired, 1);
    }

    #[test]
    fn tiny_film_timelines() {
        let tb = Rational::new(1, 90_000);
        let t = film_timeline(tb, &[5000], &[0]);
        assert_eq!((t.time_base, t.pts.clone()), (tb, vec![5000]));
        assert!(film_timeline(tb, &[], &[]).is_empty());
        // Indices past the source are dropped, not trusted.
        assert_eq!(film_timeline(tb, &[0, 3003], &[0, 5]).len(), 1);
    }

    /// The nominal rate of `pts` in `tb`, as a decoded timeline.
    fn nominal(tb: Rational, pts: Vec<i64>) -> Option<Rational> {
        Timeline::from_decoded(tb, pts).nominal_rate()
    }

    #[test]
    fn pauses_do_not_change_the_nominal_rate() {
        let tb = Rational::new(1, 90_000);
        // 25 fps for 2 s, a 2 s pause, 25 fps for 2 s.
        let mut pts: Vec<i64> = (0..50).map(|i| i * 3600).collect();
        let resume = 49 * 3600 + 3600 + 180_000;
        pts.extend((0..50).map(|i| resume + i * 3600));
        let t = Timeline::from_decoded(tb, pts.clone());
        assert_eq!(t.nominal_rate(), Some(Rational::new(25, 1)));
        assert!(
            t.average_rate().unwrap().as_f64() < 20.0,
            "the average drops"
        );
        // A dropped frame is a short pause.
        pts.remove(10);
        assert_eq!(nominal(tb, pts), Some(Rational::new(25, 1)));
    }

    #[test]
    fn ntsc_rates_are_exact() {
        let tb = Rational::new(1, 90_000);
        let pts: Vec<i64> = (0..100).map(|i| 7000 + i * 3003).collect();
        assert_eq!(nominal(tb, pts), Some(Rational::new(30_000, 1001)));
    }

    /// Time bases that do not divide the frame duration alternate durations
    /// a tick apart; the median alone would be 1000/42 or 15360/641.
    #[test]
    fn rounded_durations_average_to_the_exact_rate() {
        let film = |tb: Rational| -> Vec<i64> {
            (0..240)
                .map(|i| (i * 1001 * tb.den + 12_000) / (24_000 * tb.num))
                .collect()
        };
        for tb in [Rational::new(1, 1000), Rational::new(1, 15_360)] {
            assert_eq!(
                nominal(tb, film(tb)),
                Some(Rational::new(24_000, 1001)),
                "{tb}"
            );
        }
    }

    /// Soft telecine decoded as it is coded: film frames shown for two and
    /// three fields in turn, 3003 and 4504 or 4505 ticks.
    #[test]
    fn a_3_2_cadence_is_film() {
        let tb = Rational::new(1, 90_000);
        let mut pts = vec![0i64];
        for i in 0..200 {
            let step = if i % 2 == 0 { 3003 } else { 4504 + (i / 2) % 2 };
            pts.push(pts[pts.len() - 1] + step);
        }
        assert_eq!(nominal(tb, pts), Some(Rational::new(24_000, 1001)));
    }

    /// Inverse telecine places film frames at the film cadence between
    /// pauses: the pause does not change the film's rate.
    #[test]
    fn a_film_timeline_with_a_pause_is_film() {
        let ts = Rational::new(1, 90_000);
        let mut source: Vec<i64> = (0..120).map(|i| 1_026_000 + i * 3003).collect();
        let resume = source[119] + 3003 + 270_000;
        source.extend((0..120).map(|i| resume + i * 3003));
        let t = film_timeline(ts, &source, &kept(240, 2));
        assert_eq!(t.origin, Origin::Retimed);
        assert_eq!(t.nominal_rate(), Some(Rational::new(24_000, 1001)));
    }

    /// Irregular variable-rate timing gives a rate with small terms, near
    /// the typical rate, never an unbounded fraction.
    #[test]
    fn irregular_timing_gives_a_bounded_rate() {
        let tb = Rational::new(1, 1_000_000);
        let mut pts = vec![0i64];
        let mut seed = 12_345u64;
        for _ in 0..5000 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let jitter = i64::try_from(seed >> 52).unwrap(); // 0..4096 µs
            pts.push(pts[pts.len() - 1] + 31_000 + jitter);
        }
        let rate = nominal(tb, pts).unwrap();
        assert!(rate.num <= 1_001_000 && rate.den <= 1_001_000, "{rate}");
        assert!((rate.as_f64() - 30.3).abs() < 1.0, "{rate}");
        assert_eq!(nominal(tb, vec![0]), None);
        assert_eq!(nominal(tb, vec![]), None);
    }

    #[test]
    fn synthesized_ntsc() {
        let t = Timeline::synthesized(Rational::new(1, 90_000), Rational::new(30_000, 1001), 4, 0);
        assert_eq!(t.pts, vec![0, 3003, 6006, 9009]);
        assert_eq!(t.origin, Origin::Synthesized);
    }

    #[test]
    fn durations_and_lookup() {
        let t = Timeline::from_decoded(TB, vec![0, 512, 1536, 2048]);
        assert_eq!(t.duration(1), 1024);
        assert_eq!(t.duration(3), 512);
        assert_eq!(t.end_pts(), Some(2560));
        assert!((t.span_seconds() - 2560.0 * TB.as_f64()).abs() < 1e-12);
        assert!(Timeline::from_decoded(TB, vec![]).span_seconds().abs() < f64::EPSILON);
        assert_eq!(t.index_at_or_after(513), 2);
        assert_eq!(t.index_at_or_after(0), 0);
        assert_eq!(t.index_at_or_after(9999), 4);
    }
}
