//! Planning algorithms for video restoration on memory-limited devices.
//!
//! - [`temporal`]: split a video into scene-aligned chunks with model-valid
//!   lengths and blendable overlaps.
//! - [`spatial`]: cover a frame with feathered tiles when it does not fit.
//! - [`budget`]: choose batch length and tile size from a memory budget and
//!   learn from measured peaks; shrink and retry on out-of-memory.
//! - [`blend`]: the weight curves that make seams invisible.
//! - [`size`]: the output frame size from a scale, a box to fit, or the
//!   default, by the picture's display shape.
//!
//! The crate is pure computation: no I/O, no GPU, no allocation beyond the
//! plans themselves. Plans serialise to JSON so an executor in any language
//! can run them.

pub mod blend;
pub mod budget;
pub mod size;
pub mod spatial;
pub mod temporal;

pub use blend::{Crossfade, Ramp};
pub use budget::{BatchFit, CostModel, FitParams, TileSize, fit_batch, fit_tile, shrink};
pub use size::{
    DEFAULT_SCALE, FitBox, FrameShape, MAX_BOX_SIDE, OutputSize, SizeRequest, output_size,
};
pub use spatial::{BlendWeights, Span, Tile, TilePlan, TileSpec, normalized_weights, plan_tiles};
pub use temporal::{Chunk, LengthRule, PadMode, Scene, TemporalPlan, TemporalSpec, plan_temporal};

/// Why a plan cannot be made.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PlanError {
    /// The input has nothing to plan.
    #[error("nothing to plan: {0}")]
    Empty(&'static str),
    /// A scene cut points past the end of the video.
    #[error("scene cut at frame {cut} is outside a video of {total_frames} frames")]
    CutOutOfRange {
        /// The offending cut.
        cut: u32,
        /// Frames in the video.
        total_frames: u32,
    },
    /// The overlap leaves no room for progress.
    #[error("overlap of {overlap} is too large for a length of {length} (must be under half)")]
    OverlapTooLarge {
        /// Requested overlap.
        overlap: u32,
        /// Length it has to fit in.
        length: u32,
    },
    /// An output size that cannot be made, or a size that does not parse.
    #[error("{0}")]
    Size(String),
    /// The budget cannot hold the smallest unit of work.
    #[error("{what}: need at least {needed}, budget allows {available}")]
    BudgetTooSmall {
        /// What ran out.
        what: &'static str,
        /// Smallest amount that works.
        needed: u64,
        /// Amount available.
        available: u64,
    },
}
