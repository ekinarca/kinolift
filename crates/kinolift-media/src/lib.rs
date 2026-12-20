//! FFmpeg orchestration for Kinolift.
//!
//! Kinolift never links FFmpeg. It drives the `ffmpeg` and `ffprobe`
//! executables as child processes, which keeps the LGPL boundary clean and
//! lets users swap in their own build. This crate owns everything that
//! touches them:
//!
//! - [`tools`]: finding FFmpeg and learning what the build can do;
//! - [`mod@probe`]: the probe card shown on import, with findings;
//! - [`color`]: colour tags, inference for untagged video, exact conversion
//!   filters;
//! - [`timeline`]: per-frame timestamps, variable frame rate detection;
//! - [`analyze`]: the analysis pass (frame count, timestamps, interlacing,
//!   scene changes);
//! - [`decode`] / [`encode`]: lossless 16-bit RGB frames out of and into
//!   FFmpeg, carried over [`nut`] so every frame keeps its exact timestamp;
//! - [`segment`] / [`mux`]: resumable rendering, as video segments joined
//!   into the final file with the source's other streams.

pub mod analyze;
pub mod color;
pub mod control;
pub mod decode;
pub mod encode;
pub mod error;
pub mod mux;
pub mod nut;
pub mod probe;
mod process;
pub mod segment;
mod stream_check;
pub mod timeline;
pub mod tools;
pub mod verify;

pub use control::{CancelToken, Progress};
pub use error::{MediaError, Result};
pub use probe::{ProbeCard, Rational, probe};
pub use tools::{FfmpegTools, LocateOptions};
