//! An emergency stop while an encoder's FFmpeg writes the end of its file
//! (an MP4's index, a fast-start rewrite, the last frames of a long
//! lookahead): cut off there, the file is unreadable, so it must go, and
//! nothing may be renamed or kept.
//!
//! Its own test binary with a single test: an emergency stop is final for
//! the process.

#![cfg(unix)]

mod common;

use common::{decode_all, encode_job, encoder};
use kinolift_media::encode::{Encoder, Quality};
use kinolift_media::tools::FfmpegTools;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// An `ffmpeg` that runs the real one, then takes its time before it
/// exits when it writes an output: it creates `<script>.flushing` once the
/// file is written, and sleeps.
fn slow_to_finish(dir: &Path, real: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let script = dir.join("ffmpeg");
    let quoted = real.to_string_lossy().replace('\'', r"'\''");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\n'{quoted}' \"$@\" || exit $?\ncase \"$*\" in\n*kinolift-partial*) : > \"$0.flushing\"; exec sleep 60 ;;\nesac\n"
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    script
}

#[test]
fn an_emergency_stop_while_ffmpeg_finishes_leaves_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let real = common::tools();
    let bin = tempfile::tempdir().unwrap();
    let slow = slow_to_finish(bin.path(), &real.ffmpeg);
    let tools = FfmpegTools::from_paths(slow.clone(), real.ffprobe.clone()).unwrap();
    let enc = encoder("ffv1", Quality::Archival).expect("ffv1 is always built in");
    let out = dir.path().join("film.mkv");
    let partial = dir.path().join("film.mkv.kinolift-partial");
    let job = encode_job(&d, &out, &enc);
    let mut encoding = Encoder::spawn(&tools, &d.card, &job, d.timeline.pts[0]).unwrap();
    for (pts, frame) in d.timeline.pts.iter().zip(&d.frames) {
        encoding.write_frame(*pts, frame).unwrap();
    }

    // Stop once FFmpeg has every frame and is finishing the file.
    let flushing = slow.with_file_name("ffmpeg.flushing");
    let stopper = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(60);
        while !flushing.exists() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(flushing.exists(), "FFmpeg never got to the end of its file");
        kinolift_media::control::emergency_stop()
    });
    let err = encoding.finish().expect_err("FFmpeg was killed");
    let report = stopper.join().unwrap();
    assert_eq!(err.code(), "cancelled", "{err}");
    assert_eq!(report.killed, 1, "{report:?}");
    assert_eq!(report.removed, std::slice::from_ref(&partial), "{report:?}");
    assert!(!out.exists() && !partial.exists());
    assert!(!dir.path().join("film.kinolift-unfinished.mkv").exists());

    // The stop is final: no FFmpeg starts after it.
    let err = Encoder::spawn(real, &d.card, &job, d.timeline.pts[0])
        .expect_err("an encoder started after the stop");
    assert_eq!(err.code(), "cancelled", "{err}");
    assert!(!out.exists() && !partial.exists());
}
