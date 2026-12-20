//! The render loop: decode → process → encode, each on its own thread, into
//! the job's segments.
//!
//! The three stages are connected by short bounded queues, so FFmpeg keeps
//! decoding while a frame is being restored and the previous one is being
//! encoded. Buffers travel back upstream once used, so a long job allocates
//! a handful of frames and then none. A pipelined processor
//! ([`FrameProcessor::depth`] above 1) holds up to that many frames at once,
//! so a GPU starts the next frame while the CPU finishes the last one.
//!
//! One decoder runs from the first segment to render to the last, and one
//! processor: only the encoder changes at a segment's end. A resumed job
//! that has segments to render on both sides of kept ones starts a decoder
//! at the next segment to render rather than decode a long stretch for
//! nothing, and decoding stops once the last frame to render is out. The
//! next
//! segment's encoder is started while the current one is fed, so it is
//! ready when its first frame comes, and a finished segment's encoder
//! flushes, is checked and is recorded on a thread of its own while the
//! next segment is encoded. The render never waits for a segment to be
//! stored.
//!
//! Stopping is cooperative: when any stage fails or the job is cancelled,
//! the queues close and every stage winds down; the unfinished segment's
//! file is removed, never left looking finished, and the finished ones
//! stay. The cancel token is checked before every frame is processed and,
//! while the encoder waits, every tenth of a second, so a stop does not
//! wait for frames still queued.

use crate::error::EngineError;
use crate::meter::Meter;
use crate::processor::{FrameProcessor, ProcessorError, frame_bytes};
use kinolift_media::decode::{Decoder, Frame};
use kinolift_media::encode::{EncodeJob, EncodeNote, EncodeOptions};
use kinolift_media::segment::{FinishedSegment, SegmentEncoder, SegmentSpec};
use kinolift_media::{CancelToken, FfmpegTools, MediaError};
use kinolift_proto::{Event, Finding, Stage};
use std::any::Any;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{
    Receiver, RecvTimeoutError, Sender, SyncSender, TryRecvError, channel, sync_channel,
};
use std::thread;
use std::time::{Duration, Instant};

/// Frames that may wait between two stages. Two keeps every stage busy
/// while bounding memory to a few frames (a 4K RGB48 frame is 50 MB).
const QUEUE_DEPTH: usize = 2;

/// How often the encode loop looks at the cancel token while it waits for
/// the next frame.
const CANCEL_POLL: Duration = Duration::from_millis(100);

/// Frames of a stretch to pass over between two segments to render beyond
/// which a new decoder seeks to the next one, rather than the decoder
/// decoding them all (about ten seconds; a seek costs about a second).
const SEEK_GAP_FRAMES: u64 = 240;

/// Starts a decoder at a frame, the first it delivers.
pub(crate) type Respawn<'a> = dyn Fn(u64) -> Result<Decoder, MediaError> + Sync + 'a;

/// How a stage ended without an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    /// Every frame went through.
    Complete,
    /// The next stage stopped first, or the job was cancelled, so this one
    /// gave up.
    Abandoned,
}

/// A segment this run renders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Todo {
    /// Its index in the job's plan.
    pub index: usize,
    /// Its first frame, as an index into the timeline.
    pub start: u64,
    /// How many frames it holds.
    pub frames: u64,
    /// Where it is stored once finished.
    pub path: PathBuf,
    /// Where it is written until then.
    pub partial: PathBuf,
    /// The timestamp of its first frame.
    pub first_pts: i64,
}

/// What the segments are written with, and which ones.
pub(crate) struct Segments<'a> {
    /// FFmpeg.
    pub tools: &'a FfmpegTools,
    /// The encoder's instructions (the segments use its video settings).
    pub job: &'a EncodeJob,
    /// The timeline's first timestamp.
    pub timeline_start: i64,
    /// How the encoders run (stopped by the job's cancel token).
    pub options: EncodeOptions,
    /// The segments to render, in order.
    pub todo: Vec<Todo>,
    /// Frames the job rendered before this run.
    pub done_before: u64,
    /// Frames in the whole job.
    pub total: u64,
}

/// A segment stored in full, as the finishing thread reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Stored {
    /// Its index in the job's plan.
    pub index: usize,
    /// The segment.
    pub segment: FinishedSegment,
    /// Its file's size.
    pub bytes: u64,
}

/// A render whose every segment is stored.
#[derive(Debug)]
pub(crate) struct Rendered {
    /// From the start of rendering until the encoder accepted the last
    /// frame.
    pub elapsed: Duration,
    /// From the last frame accepted until the last segment was stored.
    pub flush: Duration,
    /// Frames per second from the first frame written to the last.
    pub steady_fps: Option<f64>,
    /// What the processor reported once the stream ended.
    pub findings: Vec<Finding>,
}

type Item = (Frame, Vec<u8>);

/// How the decode stage ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Decoded {
    /// How it ended.
    end: End,
    /// Frames it read from decoders, wanted or not.
    frames: u64,
}

/// Decode the frames of the segments to render (`want`: first frame and
/// count, in order) from `decoder`, which starts at or before the first of
/// them, passing them on and handing the others' buffers back. Over a long
/// stretch of frames not wanted, a decoder from `respawn` seeks to the next
/// wanted frame; once the last wanted frame is out, decoding stops (the
/// decoder is stopped, unless the timeline ends there).
#[allow(
    clippy::needless_pass_by_value,
    reason = "the stage runs on its own thread and owns its channels; dropping the sender when it returns tells the next stage it is done"
)]
fn decode_stage(
    decoder: Decoder,
    respawn: &Respawn<'_>,
    out: SyncSender<Item>,
    free: Receiver<Vec<u8>>,
    want: &[(u64, u64)],
) -> Result<Decoded, MediaError> {
    let mut decoder = decoder;
    let total = decoder.timeline().len() as u64;
    // A decoder that cannot seek (inverse telecine, a raw elementary
    // stream) would start again at the beginning: reading on is quicker.
    let can_seek = decoder.can_seek();
    let mut ranges = want.iter().copied().peekable();
    let mut spare: Option<Vec<u8>> = None;
    let mut frames = 0u64;
    while ranges.peek().is_some() {
        let mut buf = spare
            .take()
            .or_else(|| free.try_recv().ok())
            .unwrap_or_default();
        let Some(frame) = decoder.next_frame(&mut buf)? else {
            // The decoder ended before every wanted frame came; the encode
            // loop counts what is missing.
            decoder.finish()?;
            return Ok(Decoded {
                end: End::Complete,
                frames,
            });
        };
        frames += 1;
        let index = frame.index as u64;
        while ranges.next_if(|&(start, n)| index >= start + n).is_some() {}
        let Some(&(start, n)) = ranges.peek() else {
            break;
        };
        if index < start {
            // A frame of a segment that is already done.
            spare = Some(buf);
            if can_seek && start - index > SEEK_GAP_FRAMES {
                decoder = respawn(start)?;
            }
            continue;
        }
        if out.send((frame, buf)).is_err() {
            return Ok(Decoded {
                end: End::Abandoned,
                frames,
            });
        }
        if index + 1 == start + n {
            ranges.next();
        }
    }
    // Every wanted frame is out. At the timeline's end the decoder has
    // nothing left, and finishing checks how it ended; before it, the rest
    // is not needed, and dropping the decoder stops FFmpeg.
    if want.last().is_some_and(|&(start, n)| start + n >= total) {
        decoder.finish()?;
    }
    Ok(Decoded {
        end: End::Complete,
        frames,
    })
}

/// The processing thread's connections.
struct Lanes {
    /// Decoded frames.
    input: Receiver<Item>,
    /// Input buffers going back to the decoder.
    recycle_input: Sender<Vec<u8>>,
    /// Processed frames, to the encoder.
    out: SyncSender<Item>,
    /// Output buffers coming back from the encoder.
    free: Receiver<Vec<u8>>,
}

/// The size every processed frame must have, and the check.
struct Shape {
    width: u32,
    height: u32,
    expected: usize,
}

impl Shape {
    fn check(
        &self,
        processor: &dyn FrameProcessor,
        result: &[u8],
        frame: Frame,
    ) -> Result<(), ProcessorError> {
        if result.len() == self.expected {
            return Ok(());
        }
        Err(ProcessorError::new(
            "processor_output_size",
            format!(
                "{} produced {} bytes for frame {}, expected {}",
                processor.describe(),
                result.len(),
                frame.index,
                self.expected
            ),
        ))
    }
}

/// Frames through [`FrameProcessor::process`], one at a time.
fn one_by_one(
    processor: &mut dyn FrameProcessor,
    shape: &Shape,
    cancel: &CancelToken,
    lanes: &Lanes,
) -> Result<End, ProcessorError> {
    for (frame, buf) in &lanes.input {
        if cancel.is_cancelled() {
            return Ok(End::Abandoned);
        }
        let mut result = lanes.free.try_recv().unwrap_or_default();
        processor.process(&buf, shape.width, shape.height, &mut result)?;
        shape.check(processor, &result, frame)?;
        let _ = lanes.recycle_input.send(buf);
        if lanes.out.send((frame, result)).is_err() {
            return Ok(End::Abandoned);
        }
    }
    Ok(End::Complete)
}

/// Frames through [`FrameProcessor::submit`] and
/// [`FrameProcessor::receive`], keeping up to `depth` inside the processor.
/// Frames leave in the order they arrived.
fn pipelined(
    processor: &mut dyn FrameProcessor,
    depth: usize,
    shape: &Shape,
    cancel: &CancelToken,
    lanes: &Lanes,
) -> Result<End, ProcessorError> {
    let mut in_flight: VecDeque<Frame> = VecDeque::with_capacity(depth);
    let mut input_open = true;
    loop {
        if cancel.is_cancelled() {
            return Ok(End::Abandoned);
        }
        // Fill the pipeline first: a waiting decoder costs less than an
        // idle GPU.
        if input_open && in_flight.len() < depth {
            if let Ok((frame, buf)) = lanes.input.recv() {
                processor.submit(buf, shape.width, shape.height)?;
                in_flight.push_back(frame);
                continue;
            }
            input_open = false;
        }
        let Some(frame) = in_flight.pop_front() else {
            return Ok(End::Complete);
        };
        let mut result = lanes.free.try_recv().unwrap_or_default();
        let used = processor.receive(&mut result)?;
        shape.check(processor, &result, frame)?;
        let _ = lanes.recycle_input.send(used);
        if lanes.out.send((frame, result)).is_err() {
            return Ok(End::Abandoned);
        }
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "the stage runs on its own thread and owns what it is given; dropping its channels when it returns tells the other stages it is done"
)]
fn process_stage(
    processor: &mut dyn FrameProcessor,
    size: (u32, u32),
    cancel: CancelToken,
    lanes: Lanes,
) -> Result<(End, Vec<Finding>), ProcessorError> {
    let (width, height) = size;
    let shape = {
        let (w, h) = processor.output_size(width, height);
        Shape {
            width,
            height,
            expected: frame_bytes(w, h),
        }
    };
    let depth = processor.depth().max(1);
    let end = if depth == 1 {
        one_by_one(processor, &shape, &cancel, &lanes)?
    } else {
        pipelined(processor, depth, &shape, &cancel, &lanes)?
    };
    match end {
        // The input queue closed: either every frame was decoded, or the
        // decoder failed. The decoder's own result says which.
        End::Complete => Ok((End::Complete, processor.finish())),
        End::Abandoned => Ok((End::Abandoned, Vec::new())),
    }
}

/// The text of a panic, when it has one.
pub(crate) fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "no message".into())
}

/// Start a render thread named `kinolift-<name>` in `scope`.
fn spawn<'scope, T: Send + 'scope>(
    scope: &'scope thread::Scope<'scope, '_>,
    name: &str,
    f: impl FnOnce() -> T + Send + 'scope,
) -> Result<thread::ScopedJoinHandle<'scope, T>, EngineError> {
    thread::Builder::new()
        .name(format!("kinolift-{name}"))
        .spawn_scoped(scope, f)
        .map_err(|e| EngineError::Internal(format!("cannot start the {name} thread: {e}")))
}

fn joined<T, E>(
    handle: thread::ScopedJoinHandle<'_, Result<T, E>>,
    stage: &str,
) -> Result<Result<T, E>, EngineError> {
    handle.join().map_err(|payload| {
        EngineError::Internal(format!(
            "the {stage} thread panicked: {}",
            panic_message(payload.as_ref())
        ))
    })
}

/// Frames per second between the first and the last frame written.
fn steady_rate(frames: u64, first: Option<Instant>, last: Option<Instant>) -> Option<f64> {
    let span = last?.duration_since(first?).as_secs_f64();
    #[allow(
        clippy::cast_precision_loss,
        reason = "frame and packet counts are far below 2^53, where f64 is exact"
    )]
    (frames >= 2 && span > 0.0).then(|| (frames - 1) as f64 / span)
}

/// A segment being encoded.
struct Open {
    todo: Todo,
    encoder: SegmentEncoder,
    written: u64,
}

/// The encode loop's side of the segments: which one the next frame goes
/// to, and the encoders started for them.
struct Writer<'s, 'a> {
    segments: &'s Segments<'a>,
    /// Segments not started yet, in order.
    queue: VecDeque<Todo>,
    /// The segment being fed.
    current: Option<Open>,
    /// The next segment's encoder, started ahead.
    next: Option<Open>,
    /// What the first encoder said about the output, once.
    notes: Option<Vec<EncodeNote>>,
}

impl Writer<'_, '_> {
    fn spawn(&self, todo: Todo) -> Result<Open, EngineError> {
        let spec = SegmentSpec {
            path: todo.path.clone(),
            partial: todo.partial.clone(),
            first_pts: todo.first_pts,
            frames: todo.frames,
        };
        let encoder = SegmentEncoder::spawn(
            self.segments.tools,
            self.segments.job,
            self.segments.timeline_start,
            spec,
            &self.segments.options,
        )?;
        Ok(Open {
            todo,
            encoder,
            written: 0,
        })
    }

    /// The segment that frame `index` starts or continues: the current one,
    /// or the next in line, whose encoder is started ahead of it from now.
    fn segment_for(&mut self, index: u64) -> Result<&mut Open, EngineError> {
        if self.current.is_none() {
            let Some(todo) = self.queue.pop_front() else {
                return Err(EngineError::Internal(format!(
                    "frame {index} came after the last segment"
                )));
            };
            if todo.start != index {
                return Err(EngineError::Internal(format!(
                    "frame {index} came where segment {} starts at frame {}",
                    todo.index, todo.start
                )));
            }
            let open = match self.next.take() {
                Some(open) if open.todo == todo => open,
                _ => self.spawn(todo)?,
            };
            if self.notes.is_none() {
                self.notes = Some(open.encoder.notes().to_vec());
            }
            self.current = Some(open);
            if let Some(next) = self.queue.front().cloned() {
                self.next = Some(self.spawn(next)?);
            }
        }
        let open = self
            .current
            .as_mut()
            .ok_or_else(|| EngineError::Internal("no segment is open".into()))?;
        let expected = open.todo.start + open.written;
        if expected != index {
            return Err(EngineError::Internal(format!(
                "frame {index} came where segment {} expects frame {expected}",
                open.todo.index
            )));
        }
        Ok(open)
    }
}

/// What the encode loop did.
struct Written {
    frames: u64,
    first_at: Option<Instant>,
    last_at: Option<Instant>,
    error: Option<EngineError>,
}

/// The encode loop's connections and reporting.
struct Feed<'x> {
    frames: Receiver<Item>,
    recycle: Sender<Vec<u8>>,
    /// Finished segments, to the finishing thread.
    finish: SyncSender<Open>,
    /// Segments stored, from the finishing thread.
    stored: Receiver<Stored>,
    /// Set by the finishing thread when it fails.
    failed: &'x AtomicBool,
    /// Called on the caller's thread for each segment stored.
    on_stored: &'x mut dyn FnMut(&Stored) -> Vec<Finding>,
}

impl Feed<'_> {
    /// Report the segments stored since the last look.
    fn report_stored(&mut self, emit: &mut dyn FnMut(Event)) {
        loop {
            match self.stored.try_recv() {
                Ok(s) => {
                    for f in (self.on_stored)(&s) {
                        emit(Event::Finding(f));
                    }
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => return,
            }
        }
    }
}

/// Feed every frame that arrives to its segment's encoder, handing buffers
/// back upstream and finished segments to the finishing thread, until the
/// queue closes, an encoder fails or the job is cancelled.
fn encode_frames(
    feed: &mut Feed<'_>,
    writer: &mut Writer<'_, '_>,
    cancel: &CancelToken,
    meter: &mut Meter,
    emit: &mut dyn FnMut(Event),
) -> Written {
    let mut written = Written {
        frames: 0,
        first_at: None,
        last_at: None,
        error: None,
    };
    let done_before = writer.segments.done_before;
    loop {
        feed.report_stored(emit);
        if cancel.is_cancelled() {
            written.error = Some(EngineError::Cancelled);
            break;
        }
        if feed.failed.load(Ordering::SeqCst) {
            // The finishing thread's error is the one reported.
            break;
        }
        let (frame, buf) = match feed.frames.recv_timeout(CANCEL_POLL) {
            Ok(item) => item,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        let result = writer.segment_for(frame.index as u64).and_then(|open| {
            open.encoder.write_frame(frame.pts, &buf)?;
            open.written += 1;
            Ok(open.written == open.todo.frames)
        });
        let full = match result {
            Ok(full) => full,
            Err(e) => {
                written.error = Some(e);
                break;
            }
        };
        if full && let Some(open) = writer.current.take() {
            // Waits while the finishing thread is still on the segment
            // before; a stop kills that segment's encoder, so it does not
            // wait long.
            if feed.finish.send(open).is_err() {
                break;
            }
        }
        if !writer.notes.as_ref().is_none_or(Vec::is_empty) {
            for note in writer.notes.replace(Vec::new()).unwrap_or_default() {
                emit(Event::Finding(crate::note_finding(&note)));
            }
        }
        let now = Instant::now();
        written.first_at.get_or_insert(now);
        written.last_at = Some(now);
        written.frames += 1;
        let _ = feed.recycle.send(buf);
        if let Some(p) = meter.tick(done_before + written.frames) {
            emit(Event::Progress(p));
        }
    }
    written
}

/// Finish each segment the encode loop hands over, in order: flush its
/// encoder, check and store the file, and record it with `on_done`. Stops
/// at the first failure, setting `failed`.
fn finish_segments(
    tools: &FfmpegTools,
    segments: &Receiver<Open>,
    stored: &Sender<Stored>,
    failed: &AtomicBool,
    on_done: &(dyn Fn(&Stored) -> Result<(), EngineError> + Sync),
) -> Result<(), EngineError> {
    for open in segments {
        let index = open.todo.index;
        let result = open
            .encoder
            .finish(tools)
            .map_err(EngineError::from)
            .and_then(|segment| {
                let bytes = std::fs::metadata(&segment.path).map_or(0, |m| m.len());
                let s = Stored {
                    index,
                    segment,
                    bytes,
                };
                on_done(&s)?;
                Ok(s)
            });
        match result {
            Ok(s) => {
                let _ = stored.send(s);
            }
            Err(e) => {
                failed.store(true, Ordering::SeqCst);
                return Err(e);
            }
        }
    }
    Ok(())
}

/// Render the frames of `segments.todo` from `decoder` (started at the
/// first of them; `respawn` starts another at a later frame) through
/// `processor` into one segment file each. `on_done` records each segment
/// once it is stored, on the thread that finishes segments; `on_stored`
/// then reports it on the caller's thread.
///
/// # Errors
///
/// Returns the first real failure of any stage (not the knock-on failures
/// it causes upstream), or [`EngineError::Cancelled`]. Segments stored
/// before stay stored.
#[allow(
    clippy::too_many_arguments,
    reason = "the parts of a render, each used once"
)]
pub(crate) fn render(
    decoder: Decoder,
    respawn: &Respawn<'_>,
    processor: &mut dyn FrameProcessor,
    segments: &Segments<'_>,
    on_done: &(dyn Fn(&Stored) -> Result<(), EngineError> + Sync),
    on_stored: &mut dyn FnMut(&Stored) -> Vec<Finding>,
    cancel: &CancelToken,
    emit: &mut dyn FnMut(Event),
) -> Result<Rendered, EngineError> {
    let size = (decoder.width(), decoder.height());
    let identity = processor.is_identity();
    let started = Instant::now();
    let expected: u64 = segments.todo.iter().map(|t| t.frames).sum();
    let want: Vec<(u64, u64)> = segments.todo.iter().map(|t| (t.start, t.frames)).collect();
    let mut meter = Meter::resuming(Stage::Render, Some(segments.total), segments.done_before);
    let failed = AtomicBool::new(false);
    let mut writer = Writer {
        segments,
        queue: segments.todo.iter().cloned().collect(),
        current: None,
        next: None,
        notes: None,
    };

    let outcome = thread::scope(|scope| {
        let (decoded_tx, decoded_rx) = sync_channel::<Item>(QUEUE_DEPTH);
        let (decoder_free_tx, decoder_free_rx) = channel::<Vec<u8>>();
        let want = &want;
        let decode = spawn(scope, "decode", move || {
            decode_stage(decoder, respawn, decoded_tx, decoder_free_rx, want)
        })?;

        // With a pass-through processor the encoder reads straight from the
        // decoder and hands buffers back to it.
        let (frames, recycle, process) = if identity {
            (decoded_rx, decoder_free_tx, None)
        } else {
            let (processed_tx, processed_rx) = sync_channel::<Item>(QUEUE_DEPTH);
            let (processor_free_tx, processor_free_rx) = channel::<Vec<u8>>();
            let lanes = Lanes {
                input: decoded_rx,
                recycle_input: decoder_free_tx,
                out: processed_tx,
                free: processor_free_rx,
            };
            let cancel = cancel.clone();
            let handle = spawn(scope, "process", move || {
                process_stage(processor, size, cancel, lanes)
            })?;
            (processed_rx, processor_free_tx, Some(handle))
        };

        // One segment may wait while the one before is finished.
        let (finish_tx, finish_rx) = sync_channel::<Open>(1);
        let (stored_tx, stored_rx) = channel::<Stored>();
        let failed = &failed;
        let tools = segments.tools;
        let finisher = spawn(scope, "segments", move || {
            finish_segments(tools, &finish_rx, &stored_tx, failed, on_done)
        })?;

        let mut feed = Feed {
            frames,
            recycle,
            finish: finish_tx,
            stored: stored_rx,
            failed,
            on_stored,
        };
        let written = encode_frames(&mut feed, &mut writer, cancel, &mut meter, emit);
        let Feed {
            frames,
            finish,
            stored,
            on_stored,
            ..
        } = feed;
        // Closing the queue unblocks the upstream stages; an unfinished
        // segment's encoder and the one started ahead are stopped, and
        // their files removed.
        drop(frames);
        writer.current = None;
        writer.next = None;
        let last_frame = Instant::now();
        drop(finish);
        let finish = joined(finisher, "segment")?;
        for s in stored.try_iter() {
            for f in on_stored(&s) {
                emit(Event::Finding(f));
            }
        }
        let flush = last_frame.elapsed();
        let ends = Ends {
            written,
            finish,
            process: process.map(|h| joined(h, "processing")).transpose()?,
            decode: joined(decode, "decode")?,
        };
        Ok::<_, EngineError>((ends, flush))
    });
    let (ends, flush) = outcome?;
    let (written, findings) = settle(ends, expected, cancel)?;
    let elapsed = written
        .last_at
        .map_or_else(|| started.elapsed(), |t| t.duration_since(started));
    emit(Event::Progress(
        meter.finish(segments.done_before + written.frames),
    ));
    Ok(Rendered {
        findings,
        elapsed,
        flush,
        steady_fps: steady_rate(written.frames, written.first_at, written.last_at),
    })
}

/// How each part of the render ended.
struct Ends {
    /// The encode loop.
    written: Written,
    /// The thread that finished segments.
    finish: Result<(), EngineError>,
    /// The processing thread, when there was one.
    process: Option<Result<(End, Vec<Finding>), ProcessorError>>,
    /// The decode thread.
    decode: Result<Decoded, MediaError>,
}

/// The render's outcome from how its parts ended: the first real failure
/// (not the knock-on failures it caused), or the encode loop's account and
/// the processor's findings once all `expected` frames went through.
fn settle(
    ends: Ends,
    expected: u64,
    cancel: &CancelToken,
) -> Result<(Written, Vec<Finding>), EngineError> {
    let Ends {
        mut written,
        finish,
        process,
        decode,
    } = ends;
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    if let Some(e) = written.error.take() {
        return Err(e);
    }
    finish?;
    let (process_end, findings) = match process {
        Some(Err(e)) => return Err(e.into()),
        Some(Ok((end, findings))) => (Some(end), findings),
        None => (None, Vec::new()),
    };
    let decode_end = decode?.end;
    if decode_end != End::Complete || process_end == Some(End::Abandoned) {
        return Err(EngineError::Internal(
            "a render stage stopped without a reason".into(),
        ));
    }
    if written.frames != expected {
        return Err(EngineError::Internal(format!(
            "rendered {} frames, the segments hold {expected}",
            written.frames
        )));
    }
    Ok((written, findings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::processor::BYTES_PER_PIXEL;
    use std::collections::HashSet;

    const W: u32 = 4;
    const H: u32 = 2;

    /// A frame whose every byte is its index (modulo 256).
    fn frame_data(index: usize) -> Vec<u8> {
        let value = u8::try_from(index % 256).unwrap_or_default();
        vec![value; frame_bytes(W, H)]
    }

    /// A pipelined copy processor that checks the engine keeps to its
    /// contract: never more than `depth` frames inside, frames received in
    /// the order submitted.
    struct Pipeline {
        depth: usize,
        queue: VecDeque<Vec<u8>>,
        most: usize,
        fail_at: Option<usize>,
        cancel_at: Option<(usize, CancelToken)>,
        submitted: usize,
        finished: bool,
    }

    impl Pipeline {
        fn new(depth: usize) -> Self {
            Self {
                depth,
                queue: VecDeque::new(),
                most: 0,
                fail_at: None,
                cancel_at: None,
                submitted: 0,
                finished: false,
            }
        }
    }

    impl FrameProcessor for Pipeline {
        fn describe(&self) -> String {
            "pipelined copy (test)".into()
        }
        fn identity(&self) -> String {
            self.describe()
        }
        fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
            (w, h)
        }
        fn process(
            &mut self,
            _: &[u8],
            _: u32,
            _: u32,
            _: &mut Vec<u8>,
        ) -> Result<(), ProcessorError> {
            panic!("a pipelined processor is driven through submit and receive")
        }
        fn depth(&self) -> usize {
            self.depth
        }
        fn submit(&mut self, input: Vec<u8>, _: u32, _: u32) -> Result<(), ProcessorError> {
            if self.fail_at == Some(self.submitted) {
                return Err(ProcessorError::new("device_lost", "lost (test)"));
            }
            if let Some((at, cancel)) = &self.cancel_at
                && *at == self.submitted
            {
                cancel.cancel();
            }
            self.submitted += 1;
            self.queue.push_back(input);
            assert!(
                self.queue.len() <= self.depth,
                "more than depth frames inside"
            );
            self.most = self.most.max(self.queue.len());
            Ok(())
        }
        fn receive(&mut self, output: &mut Vec<u8>) -> Result<Vec<u8>, ProcessorError> {
            let input = self
                .queue
                .pop_front()
                .ok_or_else(|| ProcessorError::new("internal_error", "nothing submitted"))?;
            output.clear();
            output.extend_from_slice(&input);
            Ok(input)
        }
        fn finish(&mut self) -> Vec<Finding> {
            assert!(self.queue.is_empty(), "drained before finish");
            self.finished = true;
            vec![Finding {
                code: "most_in_flight".into(),
                severity: kinolift_proto::Severity::Info,
                message: self.most.to_string(),
            }]
        }
    }

    /// What [`drive`] saw.
    struct Driven {
        /// The stage's result.
        result: Result<(End, Vec<Finding>), ProcessorError>,
        /// The frames that came out, in order.
        out: Vec<Item>,
        /// Distinct input buffers the decoder side had to allocate.
        allocations: usize,
    }

    /// Run `frames` frames through `processor` on the processing stage, as
    /// the render loop does, recycling every output buffer.
    fn drive(processor: Box<dyn FrameProcessor>, frames: usize, cancel: &CancelToken) -> Driven {
        let (in_tx, in_rx) = sync_channel::<Item>(QUEUE_DEPTH);
        let (recycle_tx, recycle_rx) = channel::<Vec<u8>>();
        let (out_tx, out_rx) = sync_channel::<Item>(QUEUE_DEPTH);
        let (free_tx, free_rx) = channel::<Vec<u8>>();
        let lanes = Lanes {
            input: in_rx,
            recycle_input: recycle_tx,
            out: out_tx,
            free: free_rx,
        };
        let cancel_for_stage = cancel.clone();
        thread::scope(|scope| {
            let stage = scope.spawn(move || {
                let mut processor = processor;
                process_stage(processor.as_mut(), (W, H), cancel_for_stage, lanes)
            });
            let feeder = scope.spawn(move || {
                let mut allocations = HashSet::new();
                for index in 0..frames {
                    let mut buf = recycle_rx.try_recv().unwrap_or_default();
                    if buf.capacity() == 0 {
                        buf = Vec::with_capacity(frame_bytes(W, H));
                    }
                    allocations.insert(buf.as_ptr() as usize);
                    buf.clear();
                    buf.extend_from_slice(&frame_data(index));
                    #[allow(clippy::cast_possible_wrap, reason = "test frame indices are small")]
                    let frame = Frame {
                        index,
                        pts: index as i64,
                    };
                    if in_tx.send((frame, buf)).is_err() {
                        break;
                    }
                }
                allocations.len()
            });
            let mut out = Vec::new();
            for (frame, buf) in &out_rx {
                out.push((frame, buf.clone()));
                let _ = free_tx.send(buf);
            }
            let result = stage.join().unwrap();
            Driven {
                result,
                out,
                allocations: feeder.join().unwrap(),
            }
        })
    }

    fn assert_in_order(out: &[(Frame, Vec<u8>)]) {
        for (i, (frame, data)) in out.iter().enumerate() {
            assert_eq!(frame.index, i, "frames leave in order");
            assert_eq!(*data, frame_data(i), "frame {i} carries its own pixels");
        }
    }

    #[test]
    fn a_pipeline_keeps_order_and_recycles_buffers() {
        let Driven {
            result,
            out,
            allocations,
        } = drive(Box::new(Pipeline::new(3)), 40, &CancelToken::new());
        let (end, findings) = result.unwrap();
        assert_eq!(end, End::Complete);
        assert_eq!(out.len(), 40);
        assert_in_order(&out);
        assert_eq!(findings[0].message, "3", "the pipeline was kept full");
        // Buffers in flight: the queues on both sides plus the pipeline.
        assert!(
            allocations <= 3 + 2 * QUEUE_DEPTH + 2,
            "{allocations} input buffers for 40 frames"
        );
    }

    #[test]
    fn a_pipeline_deeper_than_the_video_drains_at_the_end() {
        let Driven { result, out, .. } = drive(Box::new(Pipeline::new(16)), 5, &CancelToken::new());
        assert_eq!(result.unwrap().0, End::Complete);
        assert_eq!(out.len(), 5);
        assert_in_order(&out);
    }

    #[test]
    fn a_pipeline_failure_stops_the_stage() {
        let mut p = Pipeline::new(2);
        p.fail_at = Some(7);
        let Driven { result, out, .. } = drive(Box::new(p), 20, &CancelToken::new());
        assert_eq!(result.unwrap_err().code, "device_lost");
        assert!(out.len() <= 7);
        assert_in_order(&out);
    }

    #[test]
    fn a_cancel_mid_stream_stops_without_finishing() {
        let cancel = CancelToken::new();
        let mut p = Pipeline::new(2);
        p.cancel_at = Some((5, cancel.clone()));
        let Driven { result, out, .. } = drive(Box::new(p), 50, &cancel);
        assert_eq!(result.unwrap(), (End::Abandoned, Vec::new()));
        assert!(out.len() < 50);
        assert_in_order(&out);
    }

    /// One frame at a time, cancelling the job inside frame `at`.
    struct Slow {
        at: usize,
        seen: usize,
        cancel: CancelToken,
    }

    impl FrameProcessor for Slow {
        fn describe(&self) -> String {
            "slow copy (test)".into()
        }
        fn identity(&self) -> String {
            self.describe()
        }
        fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
            (w, h)
        }
        fn process(
            &mut self,
            input: &[u8],
            _: u32,
            _: u32,
            out: &mut Vec<u8>,
        ) -> Result<(), ProcessorError> {
            if self.seen == self.at {
                self.cancel.cancel();
            }
            self.seen += 1;
            out.clear();
            out.extend_from_slice(input);
            Ok(())
        }
    }

    #[test]
    fn one_at_a_time_stops_before_the_next_frame_after_a_cancel() {
        let cancel = CancelToken::new();
        let slow = Slow {
            at: 3,
            seen: 0,
            cancel: cancel.clone(),
        };
        let Driven { result, out, .. } = drive(Box::new(slow), 30, &cancel);
        assert_eq!(result.unwrap().0, End::Abandoned);
        assert!(out.len() <= 4, "{} frames after the cancel", out.len());
        assert_in_order(&out);
    }

    #[test]
    fn frames_of_the_wrong_size_are_caught_in_a_pipeline_too() {
        struct Short(VecDeque<Vec<u8>>);
        impl FrameProcessor for Short {
            fn describe(&self) -> String {
                "short (test)".into()
            }
            fn identity(&self) -> String {
                self.describe()
            }
            fn output_size(&self, w: u32, h: u32) -> (u32, u32) {
                (w, h)
            }
            fn process(
                &mut self,
                _: &[u8],
                _: u32,
                _: u32,
                _: &mut Vec<u8>,
            ) -> Result<(), ProcessorError> {
                unreachable!()
            }
            fn depth(&self) -> usize {
                2
            }
            fn submit(&mut self, input: Vec<u8>, _: u32, _: u32) -> Result<(), ProcessorError> {
                self.0.push_back(input);
                Ok(())
            }
            fn receive(&mut self, output: &mut Vec<u8>) -> Result<Vec<u8>, ProcessorError> {
                let input = self.0.pop_front().unwrap();
                output.clear();
                output.extend_from_slice(&input[BYTES_PER_PIXEL..]);
                Ok(input)
            }
        }
        let Driven { result, .. } = drive(Box::new(Short(VecDeque::new())), 4, &CancelToken::new());
        assert_eq!(result.unwrap_err().code, "processor_output_size");
    }

    /// What the decode stage does with a 1000-frame intra-coded source
    /// and the segments `want`, started at their first frame: how many
    /// frames it decoded, and which it passed on.
    fn decode_only(want: &[(u64, u64)]) -> (Decoded, Vec<usize>) {
        use kinolift_media::analyze::{AnalyzeOptions, analyze};
        use kinolift_media::decode::DecodeOptions;
        use kinolift_media::probe::{ProbeOptions, probe_with};
        use kinolift_media::{FfmpegTools, LocateOptions};
        use std::sync::Arc;
        let tools = FfmpegTools::locate(&LocateOptions::standard()).expect("FFmpeg 7.1+");
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src.mkv");
        let made = tools
            .ffmpeg_command()
            .args([
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x48:rate=25:duration=40",
            ])
            .args(["-c:v", "ffv1"])
            .arg(&src)
            .status()
            .unwrap();
        assert!(made.success());
        let card = probe_with(&tools, &src, &ProbeOptions::default()).unwrap();
        let analysis = analyze(
            &tools,
            &card,
            dir.path(),
            &AnalyzeOptions::default(),
            &mut |_| {},
        )
        .unwrap();
        let timeline = Arc::new(analysis.timeline);
        assert_eq!(timeline.len(), 1000);
        let spawn = |start: u64| {
            let options = DecodeOptions {
                deinterlace: None,
                color: card.video.color,
                start_frame: usize::try_from(start).unwrap(),
                threads: None,
                cancel: None,
            };
            Decoder::spawn(&tools, &card, Arc::clone(&timeline), &options)
        };
        let (tx, rx) = sync_channel::<Item>(QUEUE_DEPTH);
        let (_free_tx, free_rx) = channel::<Vec<u8>>();
        let first = spawn(want[0].0).unwrap();
        thread::scope(|scope| {
            let stage = scope.spawn(|| decode_stage(first, &spawn, tx, free_rx, want));
            let passed: Vec<usize> = rx.iter().map(|(frame, _)| frame.index).collect();
            (stage.join().unwrap().unwrap(), passed)
        })
    }

    /// The decoder stops once the last frame to render is out, rather than
    /// decode the rest of the source for nothing; over a long stretch of
    /// kept segments, a new decoder seeks to the next frame to render.
    #[test]
    fn decoding_reads_only_what_the_segments_to_render_need() {
        let indices = |ranges: &[(u64, u64)]| -> Vec<usize> {
            ranges
                .iter()
                .flat_map(|&(s, n)| s..s + n)
                .map(|i| usize::try_from(i).unwrap())
                .collect()
        };
        let want = [(0, 50)];
        let (decoded, passed) = decode_only(&want);
        assert_eq!(passed, indices(&want));
        assert_eq!(decoded.end, End::Complete);
        assert!(decoded.frames <= 51, "{} frames decoded", decoded.frames);

        let want = [(0, 50), (900, 50)];
        let (decoded, passed) = decode_only(&want);
        assert_eq!(passed, indices(&want));
        assert!(decoded.frames <= 110, "{} frames decoded", decoded.frames);

        // Up to the timeline's end, and a short stretch decoded through.
        let want = [(800, 50), (900, 100)];
        let (decoded, passed) = decode_only(&want);
        assert_eq!(passed, indices(&want));
        assert_eq!(decoded.frames, 200);
    }

    #[test]
    fn the_steady_rate_leaves_out_start_and_end() {
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(2);
        let rate = steady_rate(61, Some(t0), Some(t1)).unwrap();
        assert!((rate - 30.0).abs() < 1e-9, "{rate}");
        assert_eq!(steady_rate(1, Some(t0), Some(t0)), None);
        assert_eq!(steady_rate(0, None, None), None);
    }

    #[test]
    fn panic_messages_are_kept() {
        let payload: Box<dyn Any + Send> = Box::new("boom at frame 6");
        assert_eq!(panic_message(payload.as_ref()), "boom at frame 6");
        let payload: Box<dyn Any + Send> = Box::new(String::from("formatted boom"));
        assert_eq!(panic_message(payload.as_ref()), "formatted boom");
        let payload: Box<dyn Any + Send> = Box::new(42);
        assert_eq!(panic_message(payload.as_ref()), "no message");
    }
}
