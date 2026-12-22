//! A hard exit (a second Ctrl-C) runs no destructors. Without an emergency
//! stop, the encoder's FFmpeg would see the end of its input, finalise a
//! truncated file and leave it next to the output.
//!
//! Its own test binary with a single test: an emergency stop kills every
//! FFmpeg this process runs, and is final for the process.

mod common;

use common::{decode_all, encode_all, encode_job, encoder};
use kinolift_media::decode::{DecodeOptions, Decoder};
use kinolift_media::encode::{Encoder, Quality};
use std::time::{Duration, Instant};

#[test]
fn an_emergency_stop_kills_ffmpeg_and_removes_only_unfinished_files() {
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let tools = common::tools();
    let enc = encoder("ffv1", Quality::Archival).expect("ffv1 is always built in");

    // A finished output, which must stay.
    let done = dir.path().join("done.mkv");
    encode_all(&d, &encode_job(&d, &done, &enc));
    let done_len = std::fs::metadata(&done).unwrap().len();

    // A running encoder, part-way through its file...
    let out = dir.path().join("film.mkv");
    let partial = dir.path().join("film.mkv.kinolift-partial");
    let mut encoding = Encoder::spawn(
        tools,
        &d.card,
        &encode_job(&d, &out, &enc),
        d.timeline.pts[0],
    )
    .unwrap();
    // FFmpeg reads a few megabytes of its input before it opens the
    // output.
    let mut sent = 0;
    let deadline = Instant::now() + Duration::from_secs(10);
    while !partial.exists() && Instant::now() < deadline {
        if sent < 30 {
            encoding
                .write_frame(d.timeline.pts[sent], &d.frames[sent])
                .unwrap();
            sent += 1;
        } else {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    assert!(partial.exists(), "FFmpeg has not created its file");

    // ...and a running decoder.
    let mut decoding = Decoder::spawn(
        tools,
        &d.card,
        d.timeline.clone(),
        &DecodeOptions {
            deinterlace: None,
            color: d.card.video.color,
            start_frame: 0,
            threads: None,
            cancel: None,
        },
    )
    .unwrap();
    let mut buf = Vec::new();
    assert!(decoding.next_frame(&mut buf).unwrap().is_some());

    let report = kinolift_media::control::emergency_stop();
    assert_eq!(report.killed, 2, "{report:?}");
    assert_eq!(report.removed, std::slice::from_ref(&partial), "{report:?}");
    assert!(!partial.exists());
    assert_eq!(std::fs::metadata(&done).unwrap().len(), done_len);

    // What is left of the job fails cleanly and finalises nothing.
    let err = (sent..d.frames.len())
        .find_map(|i| encoding.write_frame(d.timeline.pts[i], &d.frames[i]).err());
    let err = err.unwrap_or_else(|| encoding.finish().expect_err("FFmpeg was killed"));
    assert_ne!(err.code(), "output_kept", "{err}");
    assert!(!out.exists() && !partial.exists());
    assert!(!dir.path().join("film.kinolift-unfinished.mkv").exists());
    let err = (0..d.frames.len()).find_map(|_| decoding.next_frame(&mut buf).err());
    assert!(err.is_some(), "the decoder kept delivering frames");
}
