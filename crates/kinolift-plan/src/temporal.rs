//! Temporal planning: split a video into scene-aligned chunks whose lengths a
//! temporal model accepts, overlapping inside a shot so seams can be blended
//! away, and never crossing a cut.
//!
//! A chunk is also the unit of checkpointing: a finished chunk is written to
//! disk, so a crashed or paused job resumes at the first unfinished chunk.

use crate::PlanError;
use crate::blend::Crossfade;
use serde::{Deserialize, Serialize};

/// Frame-count rule a temporal model imposes on each batch it processes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LengthRule {
    /// Any length of at least one frame.
    Any,
    /// Lengths of the form `modulus * k + remainder` (k >= 0), at least one
    /// frame. `SeedVR2`'s causal video VAE needs `4k + 1`.
    Modular {
        /// Step between valid lengths.
        modulus: u32,
        /// Offset of the first valid length.
        remainder: u32,
    },
}

impl LengthRule {
    /// The `4k + 1` rule of causal video VAEs with 4x temporal compression.
    pub const FOUR_K_PLUS_ONE: Self = Self::Modular {
        modulus: 4,
        remainder: 1,
    };

    fn parts(self) -> (u32, u32) {
        match self {
            LengthRule::Any => (1, 0),
            LengthRule::Modular { modulus, remainder } => {
                let m = modulus.max(1);
                (m, remainder % m)
            }
        }
    }

    /// The shortest valid length.
    pub fn smallest(self) -> u32 {
        let (m, r) = self.parts();
        if r == 0 { m } else { r }
    }

    /// Whether `n` frames satisfy the rule.
    pub fn is_valid(self, n: u32) -> bool {
        let (m, r) = self.parts();
        n >= self.smallest() && n % m == r
    }

    /// The smallest valid length that is at least `n`, or `None` when that
    /// length does not fit in `u32` (`n` within one modulus of `u32::MAX`).
    pub fn ceil(self, n: u32) -> Option<u32> {
        let (m, r) = self.parts();
        let lo = self.smallest();
        if n <= lo {
            return Some(lo);
        }
        // n > lo >= r, so n - r does not underflow; the rest is computed in
        // u64 and checked, since rounding up can pass u32::MAX.
        let up = u64::from(r) + u64::from(n - r).div_ceil(u64::from(m)) * u64::from(m);
        u32::try_from(up).ok()
    }

    /// The largest valid length that is at most `n`, if there is one.
    pub fn floor(self, n: u32) -> Option<u32> {
        let (m, r) = self.parts();
        if n < self.smallest() {
            return None;
        }
        Some(r + (n - r) / m * m)
    }
}

/// How frames are invented when a scene is shorter than the shortest valid
/// chunk, or its length is not a valid length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PadMode {
    /// Repeat the edge frame. Reads as a freeze to a temporal model.
    Replicate,
    /// Mirror the motion back and forth (ping-pong) without repeating the
    /// edge frame. Keeps motion natural, which temporal models handle best.
    #[default]
    Reflect,
}

impl PadMode {
    /// Source offset (0-based, inside a scene of `len` frames) used for the
    /// out-of-range offset `offset`.
    fn resolve(self, offset: i64, len: u32) -> u32 {
        let len = i64::from(len);
        let idx = match self {
            PadMode::Replicate => offset.clamp(0, len - 1),
            PadMode::Reflect if len == 1 => 0,
            PadMode::Reflect => {
                let period = 2 * (len - 1);
                let m = offset.rem_euclid(period);
                if m >= len { period - m } else { m }
            }
        };
        u32::try_from(idx).expect("index lies inside the scene")
    }
}

/// What the model accepts and how chunks should overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalSpec {
    /// Frame-count rule of one model batch.
    pub rule: LengthRule,
    /// Longest chunk the memory budget allows, padding and overlap included.
    pub max_frames: u32,
    /// Frames two neighbouring chunks of one shot share. Extra overlap is
    /// added automatically when the rule forces longer chunks than needed;
    /// that is real context, better than padding with invented frames.
    pub overlap: u32,
    /// How missing frames are invented for short scenes.
    pub pad: PadMode,
}

impl TemporalSpec {
    /// The longest valid chunk length within `max_frames`.
    fn longest(&self) -> Result<u32, PlanError> {
        let longest = self
            .rule
            .floor(self.max_frames)
            .ok_or(PlanError::BudgetTooSmall {
                what: "frames per chunk",
                needed: u64::from(self.rule.smallest()),
                available: u64::from(self.max_frames),
            })?;
        // Widened: `2 * overlap` overflows u32 for overlaps of 2^31 or more.
        if self.overlap > 0 && u64::from(self.overlap) * 2 >= u64::from(longest) {
            return Err(PlanError::OverlapTooLarge {
                overlap: self.overlap,
                length: longest,
            });
        }
        Ok(longest)
    }
}

/// One unit of temporal work.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    /// Position of the chunk in the plan.
    pub index: u32,
    /// Scene the chunk belongs to.
    pub scene: u32,
    /// First source frame of the chunk's real frames (inclusive).
    pub start: u32,
    /// End of the chunk's real frames (exclusive).
    pub end: u32,
    /// Source frames fed before `start`, in order (invented by padding).
    pub pad_before: Vec<u32>,
    /// Source frames fed after `end`, in order (invented by padding).
    pub pad_after: Vec<u32>,
    /// Real frames at the start shared with the previous chunk.
    pub lead: u32,
    /// Real frames at the end shared with the next chunk.
    pub tail: u32,
}

impl Chunk {
    /// Number of real frames.
    pub fn len(&self) -> u32 {
        self.end - self.start
    }

    /// Whether the chunk has no real frames (never true for a planned chunk).
    pub fn is_empty(&self) -> bool {
        self.end == self.start
    }

    /// Number of frames fed to the model, padding included.
    ///
    /// # Panics
    ///
    /// Panics if the padding exceeds `u32::MAX` frames, which no plan makes.
    pub fn feed_len(&self) -> u32 {
        let pads = self.pad_before.len() + self.pad_after.len();
        self.len() + u32::try_from(pads).expect("padding is shorter than a chunk")
    }

    /// Source frame indices to feed the model, in order.
    pub fn feed(&self) -> impl Iterator<Item = u32> + '_ {
        self.pad_before
            .iter()
            .copied()
            .chain(self.start..self.end)
            .chain(self.pad_after.iter().copied())
    }

    /// Output position (within the model's output for this chunk) of the
    /// first real frame. Outputs before it belong to padding and are dropped.
    ///
    /// # Panics
    ///
    /// Panics if the padding exceeds `u32::MAX` frames, which no plan makes.
    pub fn output_offset(&self) -> u32 {
        u32::try_from(self.pad_before.len()).expect("padding is shorter than a chunk")
    }

    /// Blend weight of each real frame, in order.
    pub fn weights(&self, crossfade: &Crossfade) -> Vec<f32> {
        crossfade.segment_weights(self.len(), self.lead, self.tail)
    }
}

/// A shot: a run of frames between two cuts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Scene {
    /// First frame (inclusive).
    pub start: u32,
    /// End frame (exclusive).
    pub end: u32,
}

/// The temporal plan of a whole video.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TemporalPlan {
    /// Frames in the source.
    pub total_frames: u32,
    /// Shots, in order, covering every frame exactly once.
    pub scenes: Vec<Scene>,
    /// Chunks, in order.
    pub chunks: Vec<Chunk>,
}

impl TemporalPlan {
    /// Frames the model will process, padding and overlap included.
    pub fn work_frames(&self) -> u64 {
        self.chunks.iter().map(|c| u64::from(c.feed_len())).sum()
    }

    /// Work relative to the source length (1.0 means no overhead).
    pub fn overhead(&self) -> f64 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "frame and packet counts are far below 2^53, where f64 is exact"
        )]
        let ratio = self.work_frames() as f64 / f64::from(self.total_frames.max(1));
        ratio
    }
}

/// Normalise scene starts: sorted, unique, without frame 0.
fn normalise_cuts(total_frames: u32, cuts: &[u32]) -> Result<Vec<u32>, PlanError> {
    if let Some(&bad) = cuts.iter().find(|&&c| c >= total_frames) {
        return Err(PlanError::CutOutOfRange {
            cut: bad,
            total_frames,
        });
    }
    let mut cuts: Vec<u32> = cuts.iter().copied().filter(|&c| c > 0).collect();
    cuts.sort_unstable();
    cuts.dedup();
    Ok(cuts)
}

/// Split `total_frames` into chunks that respect the scene cuts (frames where
/// a new shot starts) and the model's [`TemporalSpec`].
///
/// # Errors
///
/// Fails when the video is empty, a cut lies outside the video, the budget
/// cannot hold the shortest valid chunk, or the overlap leaves no progress.
///
/// # Panics
///
/// Panics only on internal invariant violations (more scenes or chunks than
/// frames), which the property tests rule out.
pub fn plan_temporal(
    total_frames: u32,
    cuts: &[u32],
    spec: &TemporalSpec,
) -> Result<TemporalPlan, PlanError> {
    if total_frames == 0 {
        return Err(PlanError::Empty("video has no frames"));
    }
    let longest = spec.longest()?;
    let cuts = normalise_cuts(total_frames, cuts)?;

    let bounds: Vec<u32> = std::iter::once(0)
        .chain(cuts.iter().copied())
        .chain(std::iter::once(total_frames))
        .collect();
    let scenes: Vec<Scene> = bounds
        .windows(2)
        .map(|w| Scene {
            start: w[0],
            end: w[1],
        })
        .collect();

    let mut chunks = Vec::new();
    for (scene_index, scene) in scenes.iter().enumerate() {
        let scene_index = u32::try_from(scene_index).expect("fewer scenes than frames");
        plan_scene(*scene, scene_index, longest, spec, &mut chunks);
    }
    Ok(TemporalPlan {
        total_frames,
        scenes,
        chunks,
    })
}

fn plan_scene(
    scene: Scene,
    scene_index: u32,
    longest: u32,
    spec: &TemporalSpec,
    out: &mut Vec<Chunk>,
) {
    let len = scene.end - scene.start;
    let next_index = |out: &Vec<Chunk>| u32::try_from(out.len()).expect("fewer chunks than frames");

    if len <= longest {
        // One chunk; pad up to a valid length if needed. `longest` is valid
        // and at least `len`, so a valid length at or above `len` exists.
        let feed = spec.rule.ceil(len).map_or(longest, |f| f.min(longest));
        let pad = feed - len;
        let before = pad / 2;
        let after = pad - before;
        let pad_before = (1..=before)
            .rev()
            .map(|k| scene.start + spec.pad.resolve(-i64::from(k), len))
            .collect();
        let pad_after = (0..after)
            .map(|k| scene.start + spec.pad.resolve(i64::from(len + k), len))
            .collect();
        out.push(Chunk {
            index: next_index(out),
            scene: scene_index,
            start: scene.start,
            end: scene.end,
            pad_before,
            pad_after,
            lead: 0,
            tail: 0,
        });
        return;
    }

    // Several chunks of one uniform valid length. The fewest chunks that cover
    // the scene with at least `overlap` shared frames (in u64: the sums below
    // pass u32::MAX for scenes longer than about 2^31 frames):
    let (len64, o64) = (u64::from(len), u64::from(spec.overlap));
    let k = (len64 - o64).div_ceil(u64::from(longest) - o64);
    let target = u32::try_from((len64 + (k - 1) * o64).div_ceil(k))
        .expect("a balanced chunk is no longer than the longest one");
    // `target <= longest`, and `longest` is valid, so the ceiling exists.
    let chunk_len = spec.rule.ceil(target).map_or(longest, |c| c.min(longest));
    // Rounding up to a valid length leaves extra coverage; spend it as extra
    // overlap, spread evenly over the boundaries, instead of padding.
    let excess = k * u64::from(chunk_len) - (k - 1) * o64 - len64;
    let boundaries = k - 1;
    let overlaps: Vec<u32> = (0..boundaries)
        .map(|j| {
            let extra = excess / boundaries + u64::from(j < excess % boundaries);
            u32::try_from(o64 + extra).expect("an overlap is shorter than a chunk")
        })
        .collect();
    let k = u32::try_from(k).expect("fewer chunks than frames");

    let mut start = scene.start;
    for j in 0..k {
        let lead = if j == 0 {
            0
        } else {
            overlaps[(j - 1) as usize]
        };
        let tail = if j + 1 == k { 0 } else { overlaps[j as usize] };
        let end = start + chunk_len;
        out.push(Chunk {
            index: next_index(out),
            scene: scene_index,
            start,
            end,
            pad_before: Vec::new(),
            pad_after: Vec::new(),
            lead,
            tail,
        });
        start = end - tail;
    }
    debug_assert_eq!(out.last().map(|c| c.end), Some(scene.end));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blend::Ramp;
    use proptest::prelude::*;

    const SEEDVR2: LengthRule = LengthRule::FOUR_K_PLUS_ONE;

    fn spec(max_frames: u32, overlap: u32) -> TemporalSpec {
        TemporalSpec {
            rule: SEEDVR2,
            max_frames,
            overlap,
            pad: PadMode::Reflect,
        }
    }

    #[test]
    fn length_rule_arithmetic() {
        assert_eq!(SEEDVR2.smallest(), 1);
        assert_eq!(SEEDVR2.ceil(0), Some(1));
        assert_eq!(SEEDVR2.ceil(2), Some(5));
        assert_eq!(SEEDVR2.ceil(5), Some(5));
        assert_eq!(SEEDVR2.ceil(6), Some(9));
        assert_eq!(SEEDVR2.floor(8), Some(5));
        assert_eq!(SEEDVR2.floor(0), None);
        assert!(SEEDVR2.is_valid(81) && !SEEDVR2.is_valid(80));
        let even = LengthRule::Modular {
            modulus: 8,
            remainder: 0,
        };
        assert_eq!(even.smallest(), 8);
        assert_eq!(even.ceil(1), Some(8));
        assert_eq!(even.ceil(9), Some(16));
        assert_eq!(even.floor(7), None);
        assert_eq!(LengthRule::Any.ceil(7), Some(7));
    }

    #[test]
    fn length_rule_ceil_does_not_wrap_at_the_top_of_u32() {
        // 4294967293 = 4k + 1 is the largest valid length; past it there is
        // none (the old arithmetic wrapped around and answered 1).
        assert_eq!(SEEDVR2.ceil(u32::MAX - 2), Some(u32::MAX - 2));
        assert_eq!(SEEDVR2.ceil(u32::MAX - 1), None);
        assert_eq!(SEEDVR2.ceil(u32::MAX), None);
        assert_eq!(LengthRule::Any.ceil(u32::MAX), Some(u32::MAX));
        let even = LengthRule::Modular {
            modulus: 8,
            remainder: 0,
        };
        assert_eq!(even.ceil(u32::MAX), None);
        assert_eq!(even.ceil(u32::MAX - 7), Some(u32::MAX - 7));
    }

    #[test]
    fn huge_overlaps_are_rejected_not_wrapped() {
        for overlap in [1 << 31, u32::MAX] {
            assert!(
                matches!(
                    plan_temporal(100, &[], &spec(33, overlap)),
                    Err(PlanError::OverlapTooLarge { .. })
                ),
                "overlap {overlap}"
            );
        }
    }

    #[test]
    fn reflect_pads_short_scene_with_natural_motion() {
        let plan = plan_temporal(3, &[], &spec(81, 4)).unwrap();
        let c = &plan.chunks[0];
        assert_eq!(c.feed_len(), 5);
        // Scene 0..3 padded by one frame on each side: [1, 0, 1, 2, 1].
        assert_eq!(c.feed().collect::<Vec<_>>(), vec![1, 0, 1, 2, 1]);
        assert_eq!(c.output_offset(), 1);
    }

    #[test]
    fn single_frame_scene_is_replicated() {
        let plan = plan_temporal(10, &[9], &spec(81, 4)).unwrap();
        let last = plan.chunks.last().unwrap();
        assert_eq!((last.start, last.end), (9, 10));
        assert_eq!(last.feed().collect::<Vec<_>>(), vec![9]);
    }

    #[test]
    fn long_scene_splits_into_uniform_valid_chunks() {
        let plan = plan_temporal(300, &[], &spec(81, 8)).unwrap();
        assert!(plan.chunks.len() >= 4);
        for c in &plan.chunks {
            assert!(SEEDVR2.is_valid(c.feed_len()), "{c:?}");
            assert!(c.pad_before.is_empty() && c.pad_after.is_empty());
        }
        assert_eq!(plan.chunks.first().unwrap().start, 0);
        assert_eq!(plan.chunks.last().unwrap().end, 300);
    }

    #[test]
    fn chunks_never_cross_cuts() {
        let plan = plan_temporal(500, &[120, 121, 340], &spec(41, 4)).unwrap();
        for c in &plan.chunks {
            let s = plan.scenes[c.scene as usize];
            assert!(c.start >= s.start && c.end <= s.end, "{c:?} {s:?}");
            assert!(c.feed().all(|f| f >= s.start && f < s.end));
        }
    }

    #[test]
    fn rejects_bad_inputs() {
        assert!(matches!(
            plan_temporal(0, &[], &spec(81, 4)),
            Err(PlanError::Empty(_))
        ));
        assert!(matches!(
            plan_temporal(10, &[10], &spec(81, 4)),
            Err(PlanError::CutOutOfRange { .. })
        ));
        assert!(matches!(
            plan_temporal(10, &[], &spec(9, 5)),
            Err(PlanError::OverlapTooLarge { .. })
        ));
        let even = TemporalSpec {
            rule: LengthRule::Modular {
                modulus: 8,
                remainder: 0,
            },
            ..spec(7, 0)
        };
        assert!(matches!(
            plan_temporal(10, &[], &even),
            Err(PlanError::BudgetTooSmall { .. })
        ));
    }

    #[test]
    fn plan_serialises_round_trip() {
        let plan = plan_temporal(200, &[50], &spec(33, 4)).unwrap();
        let json = serde_json::to_string(&plan).unwrap();
        let back: TemporalPlan = serde_json::from_str(&json).unwrap();
        assert_eq!(plan, back);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2000))]

        /// Every frame of every scene is produced with positive total weight,
        /// chunks stay inside their scene, feeds have valid lengths, and
        /// pairwise overlaps hand over with weights that sum to one.
        #[test]
        fn plans_cover_every_frame(
            total in 1u32..3000,
            raw_cuts in proptest::collection::vec(0u32..3000, 0..12),
            max_frames in 5u32..200,
            overlap_frac in 0.0f64..0.45,
            modulus in 1u32..9,
            remainder in 0u32..9,
            trim in 0u32..4,
        ) {
            let rule = LengthRule::Modular { modulus, remainder: remainder % modulus };
            let Some(longest) = rule.floor(max_frames) else { return Ok(()) };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a fraction of a u32 frame count")]
            let overlap = (f64::from(longest) * overlap_frac) as u32;
            if overlap > 0 && 2 * overlap >= longest { return Ok(()); }
            let spec = TemporalSpec { rule, max_frames, overlap, pad: PadMode::Reflect };
            let cuts: Vec<u32> = raw_cuts.into_iter().filter(|&c| c < total).collect();
            let plan = plan_temporal(total, &cuts, &spec).unwrap();
            let cf = Crossfade { ramp: Ramp::Cosine, trim };

            let mut weight = vec![0.0f64; total as usize];
            for c in &plan.chunks {
                let s = plan.scenes[c.scene as usize];
                prop_assert!(c.start >= s.start && c.end <= s.end && c.start < c.end);
                prop_assert!(rule.is_valid(c.feed_len()), "feed {} invalid", c.feed_len());
                prop_assert!(c.feed_len() <= longest.max(rule.smallest()));
                prop_assert!(c.feed().all(|f| f >= s.start && f < s.end));
                for (i, w) in c.weights(&cf).into_iter().enumerate() {
                    weight[c.start as usize + i] += f64::from(w);
                }
            }
            for (f, w) in weight.iter().enumerate() {
                prop_assert!(*w > 0.0, "frame {f} uncovered");
            }
            // Neighbouring chunks of one scene share exactly lead/tail frames.
            for pair in plan.chunks.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                prop_assert!(b.start > a.start, "no progress: {:?} -> {:?}", a, b);
                if a.scene == b.scene {
                    prop_assert_eq!(a.tail, b.lead);
                    prop_assert_eq!(a.end - b.start, a.tail);
                    prop_assert!(a.tail >= overlap);
                } else {
                    prop_assert_eq!(a.end, b.start);
                    prop_assert_eq!(a.tail, 0);
                    prop_assert_eq!(b.lead, 0);
                }
            }
            // Where no three chunks overlap, weights sum to exactly one.
            let pairwise = plan.chunks.iter().all(|c| c.lead + c.tail <= c.len());
            if pairwise {
                for (f, w) in weight.iter().enumerate() {
                    prop_assert!((w - 1.0).abs() < 1e-5, "frame {f} weight {w}");
                }
            }
        }

        /// Videos, budgets and overlaps anywhere in the u32 range (chunks
        /// per scene kept small so the plan fits in memory): no arithmetic
        /// overflows, chunks tile every scene exactly with valid lengths.
        #[test]
        fn plans_hold_across_the_u32_range(
            total in 1u32..=u32::MAX,
            parts in 1u32..40,
            cut_fracs in proptest::collection::vec(0.0f64..1.0, 0..4),
            overlap_frac in 0.0f64..0.45,
            modulus in 1u32..9,
            remainder in 0u32..9,
        ) {
            let rule = LengthRule::Modular { modulus, remainder: remainder % modulus };
            let max_frames = (total / parts).max(rule.smallest()).max(5);
            let Some(longest) = rule.floor(max_frames) else { return Ok(()) };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a fraction of a u32 frame count")]
            let overlap = (f64::from(longest) * overlap_frac) as u32;
            if overlap > 0 && u64::from(overlap) * 2 >= u64::from(longest) { return Ok(()); }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "fractions of a u32 frame count")]
            let cuts: Vec<u32> = cut_fracs.iter().map(|f| (f64::from(total) * f) as u32).filter(|&c| c < total).collect();
            let spec = TemporalSpec { rule, max_frames, overlap, pad: PadMode::Reflect };
            let plan = plan_temporal(total, &cuts, &spec);
            prop_assert!(plan.is_ok(), "{:?}", plan);
            let plan = plan.unwrap();
            prop_assert_eq!(plan.chunks.first().unwrap().start, 0);
            prop_assert_eq!(plan.chunks.last().unwrap().end, total);
            for c in &plan.chunks {
                let s = plan.scenes[c.scene as usize];
                prop_assert!(c.start >= s.start && c.end <= s.end && c.start < c.end);
                prop_assert!(rule.is_valid(c.feed_len()), "feed {} invalid", c.feed_len());
                prop_assert!(c.feed_len() <= longest.max(rule.smallest()));
            }
            for pair in plan.chunks.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                prop_assert!(b.start > a.start);
                if a.scene == b.scene {
                    prop_assert_eq!(a.tail, b.lead);
                    prop_assert_eq!(a.end - b.start, a.tail);
                    prop_assert!(a.tail >= overlap);
                } else {
                    prop_assert_eq!(a.end, b.start);
                }
            }
        }
    }
}
