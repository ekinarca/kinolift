//! Verification against real FFmpeg: faithful outputs pass every check,
//! and each kind of damage a muxing or encoding bug can do is caught.

mod common;

use kinolift_media::color::{OutputColor, Primaries};
use kinolift_media::probe::Rational;
use kinolift_media::verify::{FrameGeometry, VerifyOptions, VerifyReport, verify, verify_with};
use std::path::Path;

/// Verify `output` as the job that made `r` would, with `opts` changes.
fn check(r: &common::Restored, output: &Path, opts: &VerifyOptions<'_>) -> VerifyReport {
    verify_with(
        common::tools(),
        &r.card,
        &r.analysis.timeline,
        output,
        &VerifyOptions {
            audio_sources: &r.audio_sources,
            ..*opts
        },
        &mut |_| {},
    )
    .unwrap()
}

fn full(r: &common::Restored) -> VerifyOptions<'static> {
    VerifyOptions {
        color: Some(r.color),
        geometry: Some(r.geometry),
        ..VerifyOptions::default()
    }
}

fn prores() -> kinolift_media::encode::VideoEncoder {
    use kinolift_media::encode::{Codec, Quality, VideoEncoder};
    VideoEncoder::new(Codec::ProRes, "prores_ks", Quality::High).expect("prores_ks")
}

fn has_problem(report: &VerifyReport, needle: &str) -> bool {
    report.problems.iter().any(|p| p.contains(needle))
}

/// Copied audio keeps its priming packet; re-encoded audio gets the new
/// encoder's priming, which the container signals. Neither may be
/// mistaken for a shift, in Matroska or MP4.
#[test]
fn faithful_outputs_pass_every_check() {
    let dir = tempfile::tempdir().unwrap();
    let mp4 = common::cfr_mp4(dir.path());
    let ts = common::ts_segment(dir.path(), "broadcast.ts", 1000.0);
    let cases = [
        (&mp4, "copy.mkv", common::ffv1(), true),
        (&mp4, "copy.mp4", common::x264(), true),
        (&mp4, "copy.mov", prores(), true),
        // MP2 does not fit MP4: re-encoded to AAC.
        (&ts, "encoded.mp4", common::x264(), false),
    ];
    for (src, name, encoder, copied) in cases {
        let r = common::restore(src, &dir.path().join(name), None, &encoder);
        let report = check(&r, &r.output, &full(&r));
        assert!(report.fully_verified(), "{name}: {report:#?}");
        assert_eq!(report.audio.len(), 1, "{name}");
        let audio = &report.audio[0];
        assert_eq!(audio.copied, copied, "{name}");
        let offset = audio.offset_error_s.expect("measured");
        assert!(offset.abs() < 0.002, "{name}: {offset}");
        assert_eq!(report.decoded_frames, Some(report.video_packets as u64));
    }
}

/// A mux bug that moves the audio against the video (or the video against
/// the audio) used to verify as perfect.
#[test]
fn audio_moved_against_the_video_is_caught() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let r = common::restore(&src, &dir.path().join("good.mkv"), None, &common::ffv1());
    let good = r.output.to_str().unwrap();

    let late_audio = dir.path().join("late-audio.mkv");
    common::ffmpeg(&[
        "-i",
        good,
        "-itsoffset",
        "0.5",
        "-i",
        good,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c",
        "copy",
        late_audio.to_str().unwrap(),
    ]);
    let report = check(&r, &late_audio, &VerifyOptions::default());
    assert!(has_problem(&report, "plays 500 ms later"), "{report:#?}");

    let late_video = dir.path().join("late-video.mkv");
    common::ffmpeg(&[
        "-itsoffset",
        "0.7",
        "-i",
        good,
        "-i",
        good,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c",
        "copy",
        late_video.to_str().unwrap(),
    ]);
    let report = check(&r, &late_video, &VerifyOptions::default());
    assert!(has_problem(&report, "plays 700 ms earlier"), "{report:#?}");
}

/// Damage the packet timestamps cannot show is caught by decoding.
#[test]
fn a_damaged_output_fails_the_decode_check() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let r = common::restore(&src, &dir.path().join("good.mp4"), None, &common::x264());
    let damaged = dir.path().join("damaged.mp4");
    std::fs::copy(&r.output, &damaged).unwrap();
    common::damage_middle(&damaged, 4096);
    let report = check(&r, &damaged, &VerifyOptions::default());
    assert!(
        has_problem(&report, "does not decode cleanly")
            || has_problem(&report, "cannot be decoded"),
        "{report:#?}"
    );
    assert!(!report.ok());
}

/// The picture must be upright, at the size, pixel shape and colour the
/// job wrote.
#[test]
fn picture_properties_are_checked() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let r = common::restore(&src, &dir.path().join("good.mp4"), None, &common::x264());

    let rotated = dir.path().join("rotated.mp4");
    common::ffmpeg(&[
        "-display_rotation:v:0",
        "90",
        "-i",
        r.output.to_str().unwrap(),
        "-map",
        "0",
        "-c",
        "copy",
        rotated.to_str().unwrap(),
    ]);
    let report = check(&r, &rotated, &full(&r));
    assert!(has_problem(&report, "rotated by 90°"), "{report:#?}");

    // What the output carries against what a job would have written.
    let other_primaries = if r.color.primaries == Primaries::Bt470bg {
        Primaries::Bt709
    } else {
        Primaries::Bt470bg
    };
    let report = check(
        &r,
        &r.output,
        &VerifyOptions {
            color: Some(OutputColor {
                primaries: other_primaries,
                ..r.color
            }),
            geometry: Some(FrameGeometry {
                sar: Rational::new(16, 15),
                ..r.geometry
            }),
            ..VerifyOptions::default()
        },
    );
    assert!(
        has_problem(&report, "wrong colour: primaries"),
        "{report:#?}"
    );
    assert!(has_problem(&report, "aspect ratio of"), "{report:#?}");
}

/// A broadcast source's clock may never jump in the output, even if a
/// timeline slipped through with the jump in it.
#[test]
fn jumps_in_outputs_of_transport_streams_are_caught() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::ts_segment(dir.path(), "broadcast.ts", 1000.0);
    let r = common::restore(&src, &dir.path().join("good.mkv"), None, &common::ffv1());
    let jumped = dir.path().join("jumped.mkv");
    let shift = "setts=ts=if(gte(TS\\,2500)\\,TS+20000\\,TS)";
    common::ffmpeg(&[
        "-i",
        r.output.to_str().unwrap(),
        "-map",
        "0",
        "-c",
        "copy",
        "-bsf:v",
        shift,
        "-bsf:a",
        shift,
        jumped.to_str().unwrap(),
    ]);
    let report = check(&r, &jumped, &VerifyOptions::default());
    assert!(has_problem(&report, "video jumps by 20.0 s"), "{report:#?}");
    assert!(
        has_problem(&report, "audio stream 0 of the output jumps by 20.0 s"),
        "{report:#?}"
    );
}

/// A check that does not run leaves the output unfailed but not fully
/// verified.
#[test]
fn skipped_checks_are_listed() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let r = common::restore(&src, &dir.path().join("good.mkv"), None, &common::ffv1());
    let report = check(
        &r,
        &r.output,
        &VerifyOptions {
            decode: false,
            ..VerifyOptions::default()
        },
    );
    assert!(report.ok(), "{report:#?}");
    assert!(!report.fully_verified());
    assert!(report.incomplete.iter().any(|i| i.contains("not decoded")));
    assert_eq!(report.decoded_frames, None);
}

/// Only the first and last seconds of the source's audio are read; a
/// stream that ends early is then measured in full, not misjudged.
#[test]
fn a_source_stream_that_ends_early_is_measured_in_full() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("two-tracks.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=660:duration=12",
        "-map",
        "0",
        "-map",
        "1",
        "-map",
        "2",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        src.to_str().unwrap(),
    ]);
    let r = common::restore(&src, &dir.path().join("out.mkv"), None, &common::ffv1());
    let report = check(&r, &r.output, &full(&r));
    assert!(report.fully_verified(), "{report:#?}");
    let short = &report.audio[1];
    assert!((short.source_s - 12.0).abs() < 0.1, "{short:?}");
    assert!((short.output_s - short.source_s).abs() < 0.01, "{short:?}");
}

/// The original entry point still verifies (and now decodes) the output.
#[test]
fn the_plain_entry_point_checks_timing_audio_and_decoding() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let r = common::restore(&src, &dir.path().join("good.mkv"), None, &common::ffv1());
    let report = verify(
        common::tools(),
        &r.card,
        &r.analysis.timeline,
        &r.output,
        &r.audio_sources,
    )
    .unwrap();
    assert!(report.fully_verified(), "{report:#?}");
    assert!(report.duration_error_s.abs() < 0.002, "{report:#?}");
    assert_eq!(report.decoded_frames, Some(60));
}

/// A source track with no packets has no sound to keep: an empty track
/// in MKV, or none at all where the muxer leaves it out (MP4), verifies.
#[test]
fn an_audio_track_the_source_holds_nothing_of_verifies_empty_or_left_out() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::empty_audio_mkv(dir.path());
    for name in ["empty.mkv", "empty.mp4"] {
        let r = common::restore(&src, &dir.path().join(name), None, &common::x264());
        assert_eq!(r.audio_sources, [1, 2], "{name}: both tracks written");
        let report = check(&r, &r.output, &full(&r));
        assert!(report.problems.is_empty(), "{name}: {report:#?}");
        assert_eq!(report.audio.len(), 1, "{name}: the sine is measured");
        assert_eq!(report.audio[0].source_index, 1, "{name}");
    }
}

/// Blu-ray LPCM copied into MOV, which writes it without complaint, reads
/// back under a codec tag nothing decodes: the output's sound cannot be
/// played. Verification fails and names the stream, and the video is
/// decoded all the same.
#[test]
fn an_audio_copy_no_player_can_decode_fails_verification() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("disc.m2ts");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2:sample_rate=48000",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "mpeg2video",
        "-c:a",
        "pcm_bluray",
        "-ac",
        "2",
        "-sample_fmt",
        "s32",
        "-f",
        "mpegts",
        "-mpegts_m2ts_mode",
        "1",
        src.to_str().unwrap(),
    ]);
    let r = common::restore(&src, &dir.path().join("good.mov"), None, &prores());
    let report = check(&r, &r.output, &full(&r));
    assert!(report.fully_verified(), "{report:#?}");

    let broken = dir.path().join("broken.mov");
    common::ffmpeg(&[
        "-i",
        r.output.to_str().unwrap(),
        "-i",
        src.to_str().unwrap(),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c",
        "copy",
        broken.to_str().unwrap(),
    ]);
    let report = check(&r, &broken, &full(&r));
    assert!(
        report
            .problems
            .iter()
            .any(|p| p.starts_with("audio stream 0 of the output") && p.contains("no player")),
        "{report:#?}"
    );
    assert_eq!(
        report.decoded_frames,
        Some(report.video_packets as u64),
        "{report:#?}"
    );
}

/// Copied sound holds the source's own packets: damage that is already in
/// the source (a broadcast's CRC errors, a scratched disc) is not the
/// output's fault, and used to fail a faithful output after the render.
#[test]
fn damage_in_sound_copied_from_the_source_is_not_the_outputs() {
    let dir = tempfile::tempdir().unwrap();
    let sound = dir.path().join("sound.mp2");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=6",
        "-c:a",
        "mp2",
        "-b:a",
        "192k",
        sound.to_str().unwrap(),
    ]);
    common::damage_middle(&sound, 2000);
    let src = dir.path().join("src.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=6",
        "-i",
        sound.to_str().unwrap(),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-c:a",
        "copy",
        src.to_str().unwrap(),
    ]);
    // The source's own sound does not decode cleanly.
    let decoded = std::process::Command::new(&common::tools().ffmpeg)
        .args(["-hide_banner", "-nostdin", "-v", "error", "-i"])
        .arg(&src)
        .args(["-map", "0:a", "-f", "null", "-"])
        .output()
        .unwrap();
    assert!(!decoded.stderr.is_empty(), "the fixture is not damaged");

    let r = common::restore(&src, &dir.path().join("out.mkv"), None, &common::ffv1());
    let report = check(&r, &r.output, &full(&r));
    assert!(report.audio[0].copied, "{report:#?}");
    assert!(report.fully_verified(), "{report:#?}");
}

/// Broadcast recordings carry tracks that pause (audio description, a
/// second language between programmes). A copy keeps the pause; it is not
/// a jump in the output's clock.
#[test]
fn a_pause_in_a_broadcast_sound_track_is_copied_faithfully() {
    let dir = tempfile::tempdir().unwrap();
    // 18 s of sound whose timestamps jump forward by 12 s after 8 s.
    let sound = dir.path().join("pausing.mka");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=18",
        "-c:a",
        "mp2",
        "-bsf:a",
        "setts=ts=if(gte(TS\\,8*SR)\\,TS+12*SR\\,TS)",
        sound.to_str().unwrap(),
    ]);
    let src = dir.path().join("src.ts");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=30",
        "-i",
        sound.to_str().unwrap(),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "mpeg2video",
        "-b:v",
        "1M",
        "-c:a",
        "copy",
        "-f",
        "mpegts",
        src.to_str().unwrap(),
    ]);
    let r = common::restore(&src, &dir.path().join("out.mkv"), None, &common::ffv1());
    let report = check(&r, &r.output, &full(&r));
    assert!(report.fully_verified(), "{report:#?}");
}

/// A one-frame audio shift must be caught for sources whose time base is
/// one frame (AVI, DV and MJPEG captures): the check's slack used to add a
/// whole tick of it, about 1.5 frames in all.
#[test]
fn a_one_frame_audio_shift_is_caught_in_avi() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("capture.avi");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=4",
        "-c:v",
        "mjpeg",
        "-q:v",
        "5",
        "-c:a",
        "pcm_s16le",
        src.to_str().unwrap(),
    ]);
    let r = common::restore(&src, &dir.path().join("good.mkv"), None, &common::ffv1());
    assert_eq!(r.analysis.timeline.time_base, Rational::new(1, 25));
    let report = check(&r, &r.output, &full(&r));
    assert!(report.fully_verified(), "{report:#?}");

    let late = dir.path().join("late.mkv");
    let good = r.output.to_str().unwrap();
    common::ffmpeg(&[
        "-i",
        good,
        "-itsoffset",
        "0.040",
        "-i",
        good,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c",
        "copy",
        late.to_str().unwrap(),
    ]);
    let report = check(&r, &late, &VerifyOptions::default());
    assert!(has_problem(&report, "plays 40 ms later"), "{report:#?}");
}

/// Film frames restored by inverse telecine are timed by the analysis, so
/// the output is also checked against the source's own packets: had the
/// film run straight across a pause in the source (as FFmpeg's `decimate`
/// numbers it), the picture would end seconds early against the sound,
/// while matching that timeline frame for frame.
#[test]
fn film_that_ends_early_against_its_sound_is_caught() {
    let dir = tempfile::tempdir().unwrap();
    let a = common::telecined_ts(dir.path(), "a.ts", 10.0, 4);
    let b = common::telecined_ts(dir.path(), "b.ts", 17.0, 4);
    let src = common::join_files(&[&a, &b], &dir.path().join("gap.ts"));
    let deinterlace = kinolift_media::analyze::ScanType::Telecined {
        top_field_first: true,
    }
    .deinterlace();
    let r = common::restore(
        &src,
        &dir.path().join("film.mkv"),
        deinterlace,
        &common::ffv1(),
    );
    let report = check(&r, &r.output, &full(&r));
    assert!(report.fully_verified(), "{report:#?}");

    // The same film with the pause taken out of the picture only.
    let t = &r.analysis.timeline;
    let step = t.pts[1] - t.pts[0];
    let pause = t.pts[96] - t.pts[95] - step;
    let mut erased = t.clone();
    for p in &mut erased.pts[96..] {
        *p -= pause;
    }
    let ms = common::video_packet_pts(&r.output);
    let (resume_ms, pause_ms) = (ms[96], ms[96] - ms[95] - (ms[95] - ms[94]));
    let shifted = dir.path().join("erased.mkv");
    common::ffmpeg(&[
        "-i",
        r.output.to_str().unwrap(),
        "-map",
        "0",
        "-c",
        "copy",
        "-bsf:v",
        &format!("setts=ts=if(gte(TS\\,{resume_ms})\\,TS-{pause_ms}\\,TS)"),
        shifted.to_str().unwrap(),
    ]);
    let report = verify_with(
        common::tools(),
        &r.card,
        &erased,
        &shifted,
        &VerifyOptions {
            audio_sources: &r.audio_sources,
            ..VerifyOptions::default()
        },
        &mut |_| {},
    )
    .unwrap();
    // Frame for frame, the output matches that timeline.
    assert!(report.max_pts_error_s < 0.01, "{report:#?}");
    let early_s = report
        .problems
        .iter()
        .find_map(|p| {
            p.strip_prefix("the output's picture ends ")?
                .strip_suffix(" s earlier against its sound than the source's")?
                .parse::<f64>()
                .ok()
        })
        .unwrap_or_else(|| panic!("{report:#?}"));
    // The pause less the film frame it replaced, give or take the last
    // frame's length on each side.
    let erased_s = f64::from(i32::try_from(pause).unwrap()) * t.time_base.as_f64();
    assert!((early_s - erased_s).abs() < 0.05, "{early_s} {erased_s}");
}
