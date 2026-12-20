//! A cancel reaches a stalled FFmpeg: a hung GPU session, an unresponsive
//! network drive or a stalled source mount must not leave the job blocked
//! in a write or a read until something else kills the process.
//!
//! Its own test binary with a single test: it finds the FFmpeg it stops
//! among this process's children, so no other test may start one.
#![cfg(unix)]

mod common;

use common::{decode_all, encode_job, encoder};
use kinolift_media::CancelToken;
use kinolift_media::decode::{DecodeOptions, Decoder};
use kinolift_media::encode::{EncodeOptions, Encoder, Quality};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// The one FFmpeg this process is running.
fn only_ffmpeg_child() -> u32 {
    let out = Command::new("pgrep")
        .args(["-P", &std::process::id().to_string(), "ffmpeg"])
        .output()
        .expect("pgrep runs");
    let text = String::from_utf8_lossy(&out.stdout);
    let pids: Vec<u32> = text.lines().filter_map(|l| l.trim().parse().ok()).collect();
    assert_eq!(pids.len(), 1, "expected one FFmpeg child: {text}");
    pids[0]
}

/// A child frozen as a hung driver or a dead mount would freeze it.
struct Frozen(Arc<AtomicBool>);

impl Drop for Frozen {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// Freeze `pid`. (A kill still ends a stopped process.) If the test is
/// still waiting on it after 30 s, a watchdog kills it, so a regression
/// fails the test instead of hanging it.
fn stop(pid: u32) -> Frozen {
    let status = Command::new("kill")
        .args(["-STOP", &pid.to_string()])
        .status()
        .expect("kill runs");
    assert!(status.success());
    let done = Arc::new(AtomicBool::new(false));
    let watching = done.clone();
    std::thread::spawn(move || {
        for _ in 0..300 {
            std::thread::sleep(Duration::from_millis(100));
            if watching.load(Ordering::SeqCst) {
                return;
            }
        }
        let _ = Command::new("kill")
            .args(["-KILL", &pid.to_string()])
            .status();
    });
    Frozen(done)
}

/// Cancel `token` in half a second; returns when it did.
fn cancel_soon(token: CancelToken) -> std::thread::JoinHandle<Instant> {
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(500));
        let at = Instant::now();
        token.cancel();
        at
    })
}

#[test]
fn a_cancel_frees_a_job_stuck_on_a_stalled_ffmpeg() {
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let tools = common::tools();

    // Encoder: every frame (460 KB) is larger than the pipe and the write
    // buffer, so writes block soon after FFmpeg stops reading.
    let enc = encoder("ffv1", Quality::Archival).expect("ffv1 is always built in");
    let out = dir.path().join("stalled.mkv");
    let job = encode_job(&d, &out, &enc);
    let token = CancelToken::new();
    let mut encoder = Encoder::spawn_with(
        tools,
        &d.card,
        &job,
        d.timeline.pts[0],
        &EncodeOptions::default().with_cancel(token.clone()),
    )
    .unwrap();
    let frozen = stop(only_ffmpeg_child());
    let canceller = cancel_soon(token);
    let err = d
        .frames
        .iter()
        .enumerate()
        .find_map(|(i, frame)| encoder.write_frame(d.timeline.pts[i], frame).err())
        .expect("writes to a stopped encoder must end once cancelled");
    let cancelled_at = canceller.join().unwrap();
    assert_eq!(err.code(), "cancelled", "{err}");
    let waited = cancelled_at.elapsed();
    assert!(
        waited < Duration::from_secs(5),
        "returned {waited:?} after the cancel"
    );
    drop(encoder);
    drop(frozen);
    let partial = dir.path().join("stalled.mkv.kinolift-partial");
    assert!(!out.exists() && !partial.exists());

    // Decoder: each frame is larger than the pipe, so once FFmpeg stops,
    // the next read blocks.
    let token = CancelToken::new();
    let mut decoder = Decoder::spawn(
        tools,
        &d.card,
        d.timeline.clone(),
        &DecodeOptions {
            deinterlace: None,
            color: d.card.video.color,
            start_frame: 0,
            threads: None,
            cancel: Some(token.clone()),
        },
    )
    .unwrap();
    let mut buf = Vec::new();
    assert!(decoder.next_frame(&mut buf).unwrap().is_some());
    let frozen = stop(only_ffmpeg_child());
    let canceller = cancel_soon(token);
    let err = (0..d.frames.len())
        .find_map(|_| decoder.next_frame(&mut buf).err())
        .expect("reads from a stopped decoder must end once cancelled");
    let cancelled_at = canceller.join().unwrap();
    assert_eq!(err.code(), "cancelled", "{err}");
    let waited = cancelled_at.elapsed();
    assert!(
        waited < Duration::from_secs(5),
        "returned {waited:?} after the cancel"
    );
    drop(frozen);
    drop(decoder);

    // Finishing: every frame has been written, and FFmpeg stalls while
    // the encoder finishes the file. (The write buffer still holds the
    // last frames, so finish() blocks sending them; a stall while FFmpeg
    // writes the end of the file, such as an MP4's index move, is released
    // by the same kill.) The cancel stops it and leaves nothing behind.
    let out = dir.path().join("finishing.mp4");
    let job = encode_job(&d, &out, &enc_mp4());
    let token = CancelToken::new();
    let mut encoder = Encoder::spawn_with(
        tools,
        &d.card,
        &job,
        d.timeline.pts[0],
        &EncodeOptions::default().with_cancel(token.clone()),
    )
    .unwrap();
    for (i, frame) in d.frames.iter().enumerate() {
        encoder.write_frame(d.timeline.pts[i], frame).unwrap();
    }
    let frozen = stop(only_ffmpeg_child());
    let canceller = cancel_soon(token);
    let err = encoder.finish().expect_err("cancelled while finishing");
    let cancelled_at = canceller.join().unwrap();
    assert_eq!(err.code(), "cancelled", "{err}");
    let waited = cancelled_at.elapsed();
    assert!(
        waited < Duration::from_secs(5),
        "returned {waited:?} after the cancel"
    );
    drop(frozen);
    let partial = dir.path().join("finishing.mp4.kinolift-partial");
    let kept = dir.path().join("finishing.kinolift-unfinished.mp4");
    assert!(!out.exists() && !partial.exists() && !kept.exists());
}

/// H.264 when built in (an MP4 delivery file, whose index FFmpeg moves to
/// the front when finishing), else FFV1.
fn enc_mp4() -> kinolift_media::encode::VideoEncoder {
    encoder("libx264", Quality::High)
        .or_else(|| encoder("ffv1", Quality::Archival))
        .expect("ffv1 is always built in")
}
