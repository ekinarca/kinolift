//! What happens to each frame between decoding and encoding.

use kinolift_media::{CancelToken, ProbeCard};
use kinolift_proto::Finding;
use serde::{Deserialize, Serialize};

/// Bytes per pixel of the frames processors see: packed RGB, 16 bits per
/// channel, little endian (`rgb48le`), full range, in the source's colour
/// space and transfer curve.
pub const BYTES_PER_PIXEL: usize = 6;

/// Bytes in one frame of `width` × `height`.
pub fn frame_bytes(width: u32, height: u32) -> usize {
    width as usize * height as usize * BYTES_PER_PIXEL
}

/// A failure inside a frame processor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[error("{message}")]
pub struct ProcessorError {
    /// Stable code (`out_of_memory`, `device_lost`, ...), which decides how
    /// the job recovers.
    pub code: String,
    /// What happened.
    pub message: String,
    /// What to do about this very failure, when the processor knows more
    /// than the advice every error with this code gets (which driver file
    /// to fix, say). `None` leaves the advice to the code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

impl ProcessorError {
    /// Construct an error, with the advice its code gets.
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            hint: None,
        }
    }

    /// This error with advice of its own, given in place of the advice its
    /// code gets.
    #[must_use]
    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }
}

/// Transforms frames one at a time, in order.
///
/// A processor runs on its own thread; frames arrive in display order and
/// leave in the same order, one out for every one in.
pub trait FrameProcessor: Send {
    /// What the processor does, for the render plan (`identity`,
    /// `realesr-general-x4v3 ×4 (Vulkan: Apple M3 Ultra)`).
    fn describe(&self) -> String;

    /// What makes the processor's frames what they are, for telling whether
    /// a stopped job may be resumed with it: the frames rendered before
    /// were made by a processor with the same identity.
    ///
    /// It names the model and its weights (by their hashes, so an updated
    /// file counts as another model), and every setting that changes the
    /// picture (scale, target size, denoising strength), but not how the
    /// work is done (device, tile size, precision), so that a job stopped
    /// on a graphics card can be finished on the CPU. It has no default:
    /// [`FrameProcessor::describe`] names the device, so a job stopped for
    /// lack of graphics memory could not be finished on the CPU, and a name
    /// alone would let an updated model mix its frames with the old one's.
    fn identity(&self) -> String;

    /// The size of the frames it produces from `width` × `height` input.
    fn output_size(&self, width: u32, height: u32) -> (u32, u32);

    /// Whether frames pass through unchanged, so the engine can skip the
    /// processing stage entirely.
    fn is_identity(&self) -> bool {
        false
    }

    /// The pixel aspect ratio of the frames it produces, `(num, den)`, when
    /// the processor's output size was planned with one: square pixels for
    /// a size fitted to a box, say, where the even sides leave the exact
    /// ratio a hair off one. `None` (the default) lets the engine work it
    /// out from the sizes, keeping the picture's display shape exactly.
    fn output_sar(&self) -> Option<(u32, u32)> {
        None
    }

    /// Process one frame. `input` holds `width` × `height` pixels as
    /// described at [`BYTES_PER_PIXEL`]; `output` must be filled with
    /// exactly [`FrameProcessor::output_size`] pixels in the same format.
    /// `output` may hold a previous frame's data and capacity.
    ///
    /// # Errors
    ///
    /// Any failure stops the job with the error's code.
    fn process(
        &mut self,
        input: &[u8],
        width: u32,
        height: u32,
        output: &mut Vec<u8>,
    ) -> Result<(), ProcessorError>;

    /// How many frames the processor can work on at once.
    ///
    /// `1` (the default) means frames go through [`FrameProcessor::process`]
    /// one at a time. A larger value means the engine drives the processor
    /// through [`FrameProcessor::submit`] and [`FrameProcessor::receive`]
    /// instead, keeping up to this many frames inside it, so a processor can
    /// start the next frame while the current one finishes (a GPU never
    /// waits for the CPU work between two frames).
    fn depth(&self) -> usize {
        1
    }

    /// Hand one frame to a pipelined processor (called only when
    /// [`FrameProcessor::depth`] is above 1, and never with more than
    /// `depth()` frames submitted and not yet received). The processor owns
    /// `input` until [`FrameProcessor::receive`] gives it back.
    ///
    /// # Errors
    ///
    /// Any failure stops the job with the error's code.
    fn submit(&mut self, input: Vec<u8>, width: u32, height: u32) -> Result<(), ProcessorError> {
        let _ = (input, width, height);
        Err(ProcessorError::new(
            "internal_error",
            format!("{} does not take frames in a pipeline", self.describe()),
        ))
    }

    /// Wait for the oldest submitted frame of a pipelined processor, write
    /// it into `output` (exactly [`FrameProcessor::output_size`] pixels,
    /// as for [`FrameProcessor::process`]) and give back that frame's input
    /// buffer for reuse. Frames come out in the order they were submitted.
    ///
    /// # Errors
    ///
    /// Any failure stops the job with the error's code.
    fn receive(&mut self, output: &mut Vec<u8>) -> Result<Vec<u8>, ProcessorError> {
        let _ = output;
        Err(ProcessorError::new(
            "internal_error",
            format!("{} does not take frames in a pipeline", self.describe()),
        ))
    }

    /// What the user should know about how the processor was set up, such
    /// as falling back to the CPU because no usable GPU was found, or a
    /// precision the device cannot run. The engine collects these once,
    /// right after the processor is built and before the first frame.
    fn setup_findings(&mut self) -> Vec<Finding> {
        Vec::new()
    }

    /// Give the processor the job's cancel token, before the first frame,
    /// so that it can stop inside a long frame (between tiles) rather than
    /// only between frames. A processor that sees the token cancelled
    /// returns an error with code `cancelled`.
    fn bind_cancel(&mut self, cancel: CancelToken) {
        let _ = cancel;
    }

    /// Called once after the last frame. Returns what the user should know
    /// about how processing went (tiles shrank after running out of
    /// memory, a model clipped many samples, ...).
    fn finish(&mut self) -> Vec<Finding> {
        Vec::new()
    }
}

/// Builds the processor once the job has probed its source, so that loading
/// a model happens inside the job: it is reported as a stage, its failures
/// end the job like any other, and it can look at the source.
pub type Prepare<'a> =
    Box<dyn FnOnce(&ProbeCard) -> Result<Box<dyn FrameProcessor>, ProcessorError> + 'a>;

/// `processor`, reporting `findings` before its own setup findings: for the
/// code that chose how the processor runs (a fallback to the CPU, say),
/// which the processor itself cannot know about. Everything else is the
/// processor's own.
#[must_use]
pub fn with_setup_findings(
    processor: Box<dyn FrameProcessor>,
    findings: Vec<Finding>,
) -> Box<dyn FrameProcessor> {
    if findings.is_empty() {
        processor
    } else {
        Box::new(Noted {
            inner: processor,
            findings,
        })
    }
}

/// A processor with setup findings added by [`with_setup_findings`].
struct Noted {
    inner: Box<dyn FrameProcessor>,
    findings: Vec<Finding>,
}

// Every method is forwarded, the provided ones too: one left out would
// silently run the trait's default instead of the wrapped processor's.
#[deny(clippy::missing_trait_methods)]
impl FrameProcessor for Noted {
    fn describe(&self) -> String {
        self.inner.describe()
    }

    fn identity(&self) -> String {
        self.inner.identity()
    }

    fn output_size(&self, width: u32, height: u32) -> (u32, u32) {
        self.inner.output_size(width, height)
    }

    fn is_identity(&self) -> bool {
        self.inner.is_identity()
    }

    fn output_sar(&self) -> Option<(u32, u32)> {
        self.inner.output_sar()
    }

    fn process(
        &mut self,
        input: &[u8],
        width: u32,
        height: u32,
        output: &mut Vec<u8>,
    ) -> Result<(), ProcessorError> {
        self.inner.process(input, width, height, output)
    }

    fn depth(&self) -> usize {
        self.inner.depth()
    }

    fn submit(&mut self, input: Vec<u8>, width: u32, height: u32) -> Result<(), ProcessorError> {
        self.inner.submit(input, width, height)
    }

    fn receive(&mut self, output: &mut Vec<u8>) -> Result<Vec<u8>, ProcessorError> {
        self.inner.receive(output)
    }

    fn setup_findings(&mut self) -> Vec<Finding> {
        let mut findings = std::mem::take(&mut self.findings);
        findings.extend(self.inner.setup_findings());
        findings
    }

    fn bind_cancel(&mut self, cancel: CancelToken) {
        self.inner.bind_cancel(cancel);
    }

    fn finish(&mut self) -> Vec<Finding> {
        self.inner.finish()
    }
}

/// Passes frames through unchanged: a pure decode → encode round trip,
/// used to check that everything except the pixels survives.
#[derive(Debug, Default, Clone, Copy)]
pub struct Identity;

impl FrameProcessor for Identity {
    fn describe(&self) -> String {
        "identity (no restoration)".to_string()
    }

    fn identity(&self) -> String {
        "identity".to_string()
    }

    fn output_size(&self, width: u32, height: u32) -> (u32, u32) {
        (width, height)
    }

    fn is_identity(&self) -> bool {
        true
    }

    fn process(
        &mut self,
        input: &[u8],
        _: u32,
        _: u32,
        output: &mut Vec<u8>,
    ) -> Result<(), ProcessorError> {
        output.clear();
        output.extend_from_slice(input);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kinolift_proto::Severity;

    fn finding(code: &str) -> Finding {
        Finding {
            code: code.into(),
            severity: Severity::Warning,
            message: code.into(),
        }
    }

    #[test]
    fn added_findings_come_first_and_the_rest_is_the_processor_s() {
        let mut p = with_setup_findings(Box::new(Identity), vec![finding("gpu_unavailable")]);
        assert!(p.is_identity());
        assert_eq!(p.describe(), Identity.describe());
        assert_eq!(p.output_size(4, 2), (4, 2));
        let codes: Vec<_> = p.setup_findings().into_iter().map(|f| f.code).collect();
        assert_eq!(codes, ["gpu_unavailable"]);
        assert!(p.setup_findings().is_empty(), "reported once");
        let mut out = Vec::new();
        p.process(&[1, 2, 3, 4, 5, 6], 1, 1, &mut out).unwrap();
        assert_eq!(out, [1, 2, 3, 4, 5, 6]);
    }
}
