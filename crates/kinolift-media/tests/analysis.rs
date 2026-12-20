//! Probing and the analysis pass against real FFmpeg: every deinterlacing
//! mode end to end, inverse telecine, and sources that must be refused or
//! reported instead of silently producing a wrong or shorter output.

mod common;

use kinolift_media::analyze::{self, Analysis, AnalyzeOptions, ScanType};
use kinolift_media::color::{Matrix, Provenance};
use kinolift_media::probe::{ProbeOptions, Rational, Severity, probe_with};
use kinolift_media::timeline::{Cadence, Origin, Timeline};
use kinolift_media::{MediaError, ProbeCard, probe, verify};

fn analyse(
    card: &ProbeCard,
    deinterlace: Option<analyze::Deinterlace>,
) -> Result<Analysis, MediaError> {
    let work = tempfile::tempdir().unwrap();
    analyze::analyze(
        common::tools(),
        card,
        work.path(),
        &AnalyzeOptions {
            deinterlace,
            ..AnalyzeOptions::default()
        },
        &mut |_| {},
    )
}

fn finding<'a>(
    findings: &'a [kinolift_media::probe::Finding],
    code: &str,
) -> Option<&'a kinolift_media::probe::Finding> {
    findings.iter().find(|f| f.code == code)
}

/// Verify a restored output fully: timing, audio, decode, picture.
fn assert_verified(r: &common::Restored) {
    let report = verify::verify_with(
        common::tools(),
        &r.card,
        &r.analysis.timeline,
        &r.output,
        &verify::VerifyOptions {
            audio_sources: &r.audio_sources,
            color: Some(r.color),
            geometry: Some(r.geometry),
            ..verify::VerifyOptions::default()
        },
        &mut |_| {},
    )
    .unwrap();
    assert!(report.fully_verified(), "{report:#?}");
}

// ---- deinterlacing end to end ---------------------------------------------

/// bwdif halves the time base in `send_frame` mode too; mixed-content
/// deinterlacing used to fail at the analysis with a time base mismatch.
#[test]
fn mixed_content_deinterlacing_runs_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::interlaced_mpeg2(dir.path());
    for flags_reliable in [true, false] {
        let deinterlace = ScanType::Mixed {
            top_field_first: true,
            flags_reliable,
        }
        .deinterlace();
        let out = dir.path().join(format!("mixed-{flags_reliable}.mkv"));
        let r = common::restore(&src, &out, deinterlace, &common::ffv1());
        let t = &r.analysis.timeline;
        // One frame per frame: 2 s at 29.97 fps.
        assert_eq!(t.len(), 60);
        let rate = t.average_rate().unwrap().as_f64();
        assert!((rate - 30_000.0 / 1001.0).abs() < 0.05, "{rate}");
        assert_eq!(common::video_packet_pts(&out).len(), 60);
        assert_verified(&r);
    }
}

/// Interlaced MPEG-TS, with its 90 kHz clock, is analysed at field and at
/// frame rate, whole or only where the frames are flagged interlaced:
/// bwdif halves the time base in every mode, and the analysis takes the
/// one FFmpeg reports. (Halving it only at field rate failed such sources
/// with "frame time 1.483333 s does not match 267000 × 1/90000".)
#[test]
fn interlaced_transport_streams_are_analysed_in_every_mode() {
    let dir = tempfile::tempdir().unwrap();
    let interlaced = common::interlaced_ts(dir.path(), "interlaced.ts", 2);
    let mixed = common::mixed_scan_ts(dir.path(), "mixed.ts");
    let timeline = |src: &std::path::Path, field_rate: bool, only_flagged: bool| {
        let card = probe(common::tools(), src).unwrap();
        let deinterlace = analyze::Deinterlace {
            field_rate,
            parity: if only_flagged {
                analyze::Parity::Auto
            } else {
                analyze::Parity::Tff
            },
            only_flagged,
            inverse_telecine: false,
        };
        let name = src.file_name().unwrap().to_string_lossy().into_owned();
        analyse(&card, Some(deinterlace))
            .unwrap_or_else(|e| panic!("{name} at field rate {field_rate}: {e}"))
            .timeline
    };
    let rate = |t: &Timeline| t.average_rate().unwrap().as_f64();
    let ntsc = 30_000.0 / 1001.0;

    // 60 interlaced frames: one frame each, or one per field.
    for only_flagged in [false, true] {
        let frames = timeline(&interlaced, false, only_flagged);
        assert_eq!(frames.len(), 60);
        assert!((rate(&frames) - ntsc).abs() < 0.05, "{}", rate(&frames));
        let fields = timeline(&interlaced, true, only_flagged);
        assert_eq!(fields.len(), 120);
        assert!(
            (rate(&fields) - 2.0 * ntsc).abs() < 0.1,
            "{}",
            rate(&fields)
        );
    }

    // 30 progressive frames, then 30 interlaced ones. Every frame
    // deinterlaced: as above. Only the flagged ones: the progressive
    // frames pass once at field rate too.
    assert_eq!(timeline(&mixed, false, false).len(), 60);
    assert_eq!(timeline(&mixed, true, false).len(), 120);
    let flagged = timeline(&mixed, false, true);
    assert_eq!(flagged.len(), 60);
    assert!((rate(&flagged) - ntsc).abs() < 0.05, "{}", rate(&flagged));
    assert_eq!(timeline(&mixed, true, true).len(), 90);
}

/// Hard telecine is recognised by its pulldown cadence and restored to the
/// original film frames: 120 video frames become 96 film frames at 23.976.
#[test]
fn hard_telecine_is_restored_to_film_frames() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::telecined_mpeg2(dir.path());
    let tools = common::tools();
    let card = probe(tools, &src).unwrap();
    let work = tempfile::tempdir().unwrap();
    let scan = analyze::detect_scan(tools, &card, work.path(), 200, None).unwrap();
    assert_eq!(
        scan.scan,
        ScanType::Telecined {
            top_field_first: true
        },
        "{scan:#?}"
    );
    assert!(scan.pulldown_regularity > 0.9, "{scan:#?}");
    let deinterlace = scan.scan.deinterlace();
    assert!(deinterlace.is_some_and(|d| d.inverse_telecine));

    let out = dir.path().join("film.mkv");
    let r = common::restore(&src, &out, deinterlace, &common::ffv1());
    let t = &r.analysis.timeline;
    assert_eq!(t.len(), 96, "4 s of film at 23.976 fps");
    assert_eq!(t.origin, Origin::Retimed);
    assert_film_cadence(t);
    assert_eq!(
        t.cadence(),
        Cadence::Constant {
            rate: Rational::new(24_000, 1001)
        }
    );
    assert_eq!(common::video_packet_pts(&out).len(), 96);
    // The sound stays in sync with the film frames that remain.
    assert_eq!(r.audio_sources.len(), 1);
    assert_verified(&r);
}

/// How long frame `i` of `t` is shown, in seconds.
fn frame_seconds(t: &Timeline, i: usize) -> f64 {
    f64::from(i32::try_from(t.pts[i + 1] - t.pts[i]).unwrap()) * t.time_base.as_f64()
}

/// Every film frame but those before a pause lasts exactly 1001/24000 s;
/// returns the indices of the frames that are followed by a pause.
fn assert_film_cadence(t: &Timeline) -> Vec<usize> {
    let film = |step: i64| {
        i128::from(step) * i128::from(t.time_base.num) * 24_000
            == 1001 * i128::from(t.time_base.den)
    };
    let pauses: Vec<usize> = (0..t.len().saturating_sub(1))
        .filter(|&i| !film(t.pts[i + 1] - t.pts[i]))
        .collect();
    for &i in &pauses {
        assert!(
            t.pts[i + 1] - t.pts[i] > t.pts[1] - t.pts[0],
            "frame {i} is shorter than a film frame: {t:?}"
        );
    }
    pauses
}

/// A telecined recording with a 3 s pause in its clock (two segments of a
/// broadcast recorder's file): `decimate` numbers the film frames straight
/// across the pause, from a guessed 30 fps, so the picture ran 3 s ahead of
/// the sound after it and 0.1 % fast throughout, and still verified. Now
/// the film frames are timed from the decoded frames they were made from.
#[test]
fn a_pause_in_a_telecined_recording_stays_in_sync() {
    let dir = tempfile::tempdir().unwrap();
    let a = common::telecined_ts(dir.path(), "a.ts", 10.0, 4);
    let b = common::telecined_ts(dir.path(), "b.ts", 17.0, 4);
    let src = common::join_files(&[&a, &b], &dir.path().join("gap.ts"));
    let card = probe(common::tools(), &src).unwrap();
    // FFmpeg guesses 30 fps for this file, not 29.97.
    assert_eq!(card.video.frame_rate, Some(Rational::new(30, 1)));
    let deinterlace = ScanType::Telecined {
        top_field_first: true,
    }
    .deinterlace();
    let r = common::restore(
        &src,
        &dir.path().join("out.mkv"),
        deinterlace,
        &common::ffv1(),
    );
    let t = &r.analysis.timeline;
    assert_eq!(t.len(), 192);
    assert_eq!(t.origin, Origin::Retimed);
    assert_eq!(t.time_base, Rational::new(1, 360_000));
    // Exact film cadence on both sides of the pause.
    assert_eq!(assert_film_cadence(t), vec![95]);
    let pause_s = frame_seconds(t, 95);
    assert!((pause_s - 3.04).abs() < 0.05, "{pause_s}");
    // The film lasts as long as the recording, pause included.
    assert!(
        (t.span_seconds() - 11.0).abs() < 0.05,
        "{}",
        t.span_seconds()
    );
    let gap = finding(&r.analysis.findings, "timestamp_gap").expect("the pause is reported");
    assert_eq!(gap.severity, Severity::Warning);
    assert!(
        finding(&r.analysis.findings, "source_truncated").is_none(),
        "{:?}",
        r.analysis.findings
    );
    assert_verified(&r);
}

/// The same with a short pause, in Matroska (millisecond timestamps).
#[test]
fn a_short_pause_in_telecined_matroska_stays_in_sync() {
    let dir = tempfile::tempdir().unwrap();
    let a = common::telecined_ts(dir.path(), "a.ts", 10.0, 4);
    let b = common::telecined_ts(dir.path(), "b.ts", 14.8, 4);
    let joined = common::join_files(&[&a, &b], &dir.path().join("joined.ts"));
    let src = common::remux(&joined, &dir.path().join("pause.mkv"));
    let deinterlace = ScanType::Telecined {
        top_field_first: true,
    }
    .deinterlace();
    let r = common::restore(
        &src,
        &dir.path().join("out.mkv"),
        deinterlace,
        &common::ffv1(),
    );
    let t = &r.analysis.timeline;
    assert_eq!(t.len(), 192);
    assert_eq!(t.time_base, Rational::new(1, 24_000));
    assert_eq!(assert_film_cadence(t), vec![95]);
    let pause_s = frame_seconds(t, 95);
    assert!((pause_s - 0.84).abs() < 0.05, "{pause_s}");
    assert_verified(&r);
}

/// Joined recordings whose clock jumps far forward are refused with
/// inverse telecine too: decimate used to hide the jump from the analysis.
#[test]
fn joined_telecined_recordings_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let a = common::telecined_ts(dir.path(), "a.ts", 10.0, 2);
    let b = common::telecined_ts(dir.path(), "b.ts", 3000.0, 2);
    let src = common::join_files(&[&a, &b], &dir.path().join("joined.ts"));
    let card = probe(common::tools(), &src).unwrap();
    let deinterlace = ScanType::Telecined {
        top_field_first: true,
    }
    .deinterlace();
    let err = analyse(&card, deinterlace).expect_err("the jump must be refused");
    let MediaError::TimestampDiscontinuity { frame, gap_s, .. } = err else {
        panic!("{err}");
    };
    // The first decoded frame of the second recording.
    assert_eq!(frame, 60);
    assert!((gap_s - 2988.0).abs() < 1.0, "{gap_s}");
}

// ---- timestamps ------------------------------------------------------------

/// Recordings joined end to end make the timestamps jump: back in time
/// (which the MPEG-TS demuxer turns into a 26-hour forward jump) or far
/// forward. Both used to become a day-long output that passed
/// verification; now the analysis refuses them with a remedy.
#[test]
fn joined_recordings_are_refused_with_a_remedy() {
    let dir = tempfile::tempdir().unwrap();
    for (name, second_clock) in [("back.ts", 10.0), ("forward.ts", 3000.0)] {
        let src = common::spliced_ts(dir.path(), name, second_clock);
        let card = probe(common::tools(), &src).unwrap();
        let err = analyse(&card, None).expect_err("the jump must be refused");
        assert_eq!(err.code(), "timestamp_discontinuity", "{name}: {err}");
        let MediaError::TimestampDiscontinuity { frame, at_s, gap_s } = err else {
            unreachable!()
        };
        // The second recording starts after 5 s, at frame 125.
        assert!((124..=126).contains(&frame), "{name}: frame {frame}");
        assert!((at_s - 5.0).abs() < 0.2, "{name}: at {at_s}");
        assert!(gap_s > 10.0, "{name}: gap {gap_s}");
        let hint = MediaError::TimestampDiscontinuity { frame, at_s, gap_s }
            .hint()
            .unwrap();
        assert!(hint.contains("-c copy"), "{hint}");

        // The remedy works: remuxed, the pieces play back to back.
        let fixed = dir.path().join(format!("{name}.mkv"));
        common::ffmpeg(&[
            "-i",
            src.to_str().unwrap(),
            "-map",
            "0:v",
            "-map",
            "0:a?",
            "-c",
            "copy",
            fixed.to_str().unwrap(),
        ]);
        let card = probe(common::tools(), &fixed).unwrap();
        let a = analyse(&card, None).expect("the remuxed file analyses");
        assert_eq!(a.timeline.len(), 250, "{name}");
        assert!(
            finding(&a.findings, "timestamp_gap").is_none(),
            "{name}: {:?}",
            a.findings
        );
    }
}

/// A short pause in a broadcast recording (reception dropout) is kept as
/// it plays, and reported.
#[test]
fn short_pauses_in_recordings_are_kept_and_reported() {
    let dir = tempfile::tempdir().unwrap();
    // The second clock starts 3 s after the first recording ends.
    let src = common::spliced_ts(dir.path(), "pause.ts", 1008.0);
    let card = probe(common::tools(), &src).unwrap();
    let a = analyse(&card, None).unwrap();
    assert_eq!(a.timeline.len(), 250);
    let gap = finding(&a.findings, "timestamp_gap").expect("the pause is reported");
    assert_eq!(gap.severity, Severity::Warning, "{gap:?}");
    assert!(gap.message.contains("3.0 s"), "{}", gap.message);
}

/// Two recordings joined end to end: 2 s at 640×360, then 2 s at 480×360.
fn two_sizes_ts(dir: &std::path::Path) -> std::path::PathBuf {
    let first = dir.join("640.ts");
    let second = dir.join("480.ts");
    for (out, size, offset) in [(&first, "640x360", "0"), (&second, "480x360", "2")] {
        common::ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc2=size={size}:rate=25:duration=2"),
            "-c:v",
            "libx264",
            "-output_ts_offset",
            offset,
            "-f",
            "mpegts",
            out.to_str().unwrap(),
        ]);
    }
    common::join_files(&[&first, &second], &dir.join("sizes.ts"))
}

/// A picture that changes size partway rebuilds FFmpeg's filters; it used
/// to surface as an opaque timeline mismatch, or stretched frames.
#[test]
fn a_picture_that_changes_size_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let src = two_sizes_ts(dir.path());
    let card = probe(common::tools(), &src).unwrap();
    let err = analyse(&card, None).expect_err("the size change must be refused");
    assert_eq!(err.code(), "stream_format_changes", "{err}");
    let MediaError::StreamFormatChanges { at_s, detail } = &err else {
        unreachable!()
    };
    assert!((at_s - 2.0).abs() < 0.2, "{at_s}");
    assert!(detail.contains("size or format"), "{detail}");
    assert!(err.hint().is_some(), "{err}");

    // The scan, which runs first, refuses it too instead of measuring
    // only the frames after the change.
    let work = tempfile::tempdir().unwrap();
    let err = analyze::detect_scan(common::tools(), &card, work.path(), 200, None)
        .expect_err("the scan must refuse the size change");
    assert_eq!(err.code(), "stream_format_changes", "{err}");
    let MediaError::StreamFormatChanges { at_s, .. } = err else {
        unreachable!()
    };
    assert!((at_s - 2.0).abs() < 0.2, "scan: {at_s}");
}

/// The decoder refuses a size change too, should one reach it: FFmpeg
/// would scale every later frame to the first frame's size without a word
/// (its default), and the frames came out stretched.
#[test]
fn the_decoder_refuses_a_picture_that_changes_size() {
    use kinolift_media::decode::{DecodeOptions, Decoder};
    let dir = tempfile::tempdir().unwrap();
    let src = two_sizes_ts(dir.path());
    let tools = common::tools();
    let card = probe(tools, &src).unwrap();
    // The frames' own timestamps: the analysis refuses this file.
    let timeline = Timeline::from_decoded(card.video.time_base, common::video_packet_pts(&src));
    assert_eq!(timeline.len(), 100);
    let mut decoder = Decoder::spawn(
        tools,
        &card,
        std::sync::Arc::new(timeline),
        &DecodeOptions {
            deinterlace: None,
            color: card.video.color,
            start_frame: 0,
            threads: None,
            cancel: None,
        },
    )
    .unwrap();
    assert_eq!((decoder.width(), decoder.height()), (640, 360));
    let mut buf = Vec::new();
    let mut frames = 0;
    let err = loop {
        match decoder.next_frame(&mut buf) {
            Ok(Some(_)) => frames += 1,
            Ok(None) => panic!("all {frames} frames decoded at one size"),
            Err(e) => break e,
        }
    };
    assert_eq!(frames, 50, "every frame before the change");
    assert_eq!(err.code(), "stream_format_changes", "{err}");
    let MediaError::StreamFormatChanges { at_s, detail } = &err else {
        unreachable!()
    };
    assert!((at_s - 2.0).abs() < 0.05, "{at_s}");
    assert!(detail.contains("640×360"), "{detail}");
}

/// An input reached through a link is read under the name it was given:
/// FFmpeg's own messages name the link, not the file it points to.
#[cfg(unix)]
#[test]
fn a_linked_input_keeps_its_name() {
    use kinolift_media::decode::{DecodeOptions, Decoder};
    let dir = tempfile::tempdir().unwrap();
    let target = common::cfr_mp4(dir.path());
    let link = dir.path().join("my film.mp4");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let decoded = common::decode_all(&link);
    assert_eq!(decoded.frames.len(), 60);

    // The file behind the link is replaced by something no decoder takes.
    std::fs::write(&target, vec![0x5a_u8; 4096]).unwrap();
    let err = Decoder::spawn(
        common::tools(),
        &decoded.card,
        decoded.timeline.clone(),
        &DecodeOptions {
            deinterlace: None,
            color: decoded.card.video.color,
            start_frame: 0,
            threads: None,
            cancel: None,
        },
    )
    .and_then(|mut decoder| {
        let mut buf = Vec::new();
        while decoder.next_frame(&mut buf)?.is_some() {}
        decoder.finish()
    })
    .expect_err("the data is gone");
    let message = err.to_string();
    assert!(message.contains("my film.mp4"), "{message}");
    assert!(!message.contains("cfr.mp4"), "{message}");
}

/// Raw H.264 and HEVC cannot seek, not even to 0; the scan used to fail on
/// them.
#[test]
fn raw_elementary_streams_are_scanned_and_analysed() {
    let dir = tempfile::tempdir().unwrap();
    let tools = common::tools();
    for (name, encoder, format) in [
        ("raw.h264", "libx264", "h264"),
        ("raw.hevc", "libx265", "hevc"),
    ] {
        assert!(tools.has_encoder(encoder), "the tests need {encoder}");
        let src = dir.path().join(name);
        common::ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=25:duration=2",
            "-c:v",
            encoder,
            "-f",
            format,
            src.to_str().unwrap(),
        ]);
        let card = probe(tools, &src).unwrap();
        assert!(finding(&card.findings, "maybe_vfr").is_none(), "{name}");
        let work = tempfile::tempdir().unwrap();
        let scan = analyze::detect_scan(tools, &card, work.path(), 200, None).unwrap();
        assert_eq!(scan.scan, ScanType::Progressive, "{name}");
        assert_eq!(scan.sampled_frames, 50, "{name}");
        let a = analyse(&card, None).unwrap();
        assert_eq!(a.timeline.len(), 50, "{name}");
        // Constant rate, and no truncation guessed from an estimated
        // duration.
        for code in ["variable_frame_rate", "source_truncated", "decode_errors"] {
            assert!(
                finding(&a.findings, code).is_none(),
                "{name}: {code}: {:?}",
                a.findings
            );
        }
    }
}

/// The measured cadence of a variable-rate source is reported.
#[test]
fn variable_frame_rate_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let card = probe(common::tools(), &common::vfr_mp4(dir.path())).unwrap();
    let a = analyse(&card, None).unwrap();
    let vfr = finding(&a.findings, "variable_frame_rate").expect("reported");
    assert_eq!(vfr.severity, Severity::Info);
}

// ---- damaged and unusable inputs ------------------------------------------

/// A download cut short decodes to fewer frames than the file claims; the
/// job used to finish with a shorter output and no word about it.
#[test]
fn a_truncated_source_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let full = dir.path().join("full.mp4");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=25:duration=8",
        "-c:v",
        "libx264",
        "-g",
        "25",
        "-movflags",
        "+faststart",
        full.to_str().unwrap(),
    ]);
    let bytes = std::fs::read(&full).unwrap();
    let cut = dir.path().join("cut.mp4");
    std::fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
    let card = probe(common::tools(), &cut).unwrap();
    let a = analyse(&card, None).unwrap();
    assert!(a.timeline.len() < 150, "{}", a.timeline.len());
    let truncated = finding(&a.findings, "source_truncated").expect("reported");
    assert_eq!(truncated.severity, Severity::Warning);
}

/// Sound that runs on after the picture is not a cut. Matroska states no
/// stream durations, and the container's (the longest stream's) used to be
/// taken for the video's, so a whole file was reported cut short.
#[test]
fn sound_that_outlasts_the_picture_is_not_a_cut() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("long-sound.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=10",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=12",
        "-map",
        "0",
        "-map",
        "1",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
        src.to_str().unwrap(),
    ]);
    let card = probe(common::tools(), &src).unwrap();
    assert_eq!(card.video.duration_s, Some(10.0));
    let a = analyse(&card, None).unwrap();
    assert!(
        finding(&a.findings, "source_truncated").is_none(),
        "{:?}",
        a.findings
    );

    // The same file cut short still is: the tags are in its header.
    let bytes = std::fs::read(&src).unwrap();
    let cut = dir.path().join("cut.mkv");
    std::fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
    let card = probe(common::tools(), &cut).unwrap();
    let a = analyse(&card, None).unwrap();
    assert!(
        finding(&a.findings, "source_truncated").is_some(),
        "{:?}",
        a.findings
    );
}

/// A file whose video yields no picture at all is refused as unreadable,
/// with FFmpeg's own words, instead of a raw `ffmpeg_failed` without a
/// remedy (or a missing work file).
#[test]
fn video_that_yields_no_picture_is_unreadable() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    let sources = [
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-map",
        "0",
        "-map",
        "1",
        "-c:v",
        "libx264",
        "-c:a",
        "aac",
    ];

    // An interrupted download: the index at the front, the pictures cut
    // off 200 bytes in.
    let full = path("full.mp4");
    common::ffmpeg(
        &[
            &sources[..],
            &["-movflags", "+faststart", full.to_str().unwrap()],
        ]
        .concat(),
    );
    let bytes = std::fs::read(&full).unwrap();
    let mdat = bytes
        .windows(4)
        .position(|w| w == b"mdat")
        .expect("an mdat box");
    std::fs::write(path("cut.mp4"), &bytes[..mdat + 200]).unwrap();

    // A video track without a single packet, beside the sound.
    let empty = path("empty.mkv");
    common::ffmpeg(
        &[
            &sources[..],
            &["-bsf:v", "noise=drop=1", empty.to_str().unwrap()],
        ]
        .concat(),
    );

    for name in ["cut.mp4", "empty.mkv"] {
        let card = probe(common::tools(), &path(name)).unwrap();
        let err = analyse(&card, None).expect_err(name);
        assert!(
            matches!(err, kinolift_media::MediaError::UnreadableInput { .. }),
            "{name}: {err:?}"
        );
        assert_eq!(err.code(), "input_unreadable", "{name}: {err}");
        assert!(err.hint().is_some(), "{name}");
    }
}

/// Damage in the middle of a recording makes the decoder complain; the
/// analysis counts it and says where.
#[test]
fn decoding_errors_are_reported() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::ts_segment(dir.path(), "damaged.ts", 0.0);
    common::damage_middle(&src, 64 * 1024);
    let card = probe(common::tools(), &src).unwrap();
    let a = analyse(&card, None).unwrap();
    let errors = finding(&a.findings, "decode_errors").expect("reported");
    assert!(
        errors.message.contains("decoding error"),
        "{}",
        errors.message
    );
}

/// Empty files, folders and files that are not media get the unreadable
/// input code and its remedies instead of a generic FFmpeg failure; an
/// empty file is told apart by its own variant and advice.
#[test]
fn unusable_inputs_have_coded_errors() {
    let dir = tempfile::tempdir().unwrap();
    let tools = common::tools();
    let empty = dir.path().join("empty.mp4");
    std::fs::write(&empty, b"").unwrap();
    let garbage = dir.path().join("garbage.mp4");
    std::fs::write(&garbage, "this is not a video\n".repeat(400)).unwrap();
    for (path, is_empty) in [
        (empty.as_path(), true),
        (garbage.as_path(), false),
        (dir.path(), false),
    ] {
        let err = probe(tools, path).expect_err("must be refused");
        assert_eq!(err.code(), "input_unreadable", "{}: {err}", path.display());
        assert_eq!(
            matches!(err, kinolift_media::MediaError::EmptyInput(_)),
            is_empty,
            "{}: {err:?}",
            path.display()
        );
        assert!(err.hint().is_some(), "{} has a remedy", path.display());
    }
}

// ---- what the probe refuses or reports -------------------------------------

/// A matrix the scaler cannot convert (YCgCo here) is refused before any
/// decoding, instead of being decoded with the wrong matrix.
#[test]
fn unconvertible_matrices_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("ycgco.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=25:duration=1",
        "-c:v",
        "libx264",
        // Tag the bitstream only: FFmpeg itself would refuse to convert to
        // YCgCo, as Kinolift must.
        "-bsf:v",
        "h264_metadata=matrix_coefficients=8",
        src.to_str().unwrap(),
    ]);
    let tools = common::tools();
    let card = probe(tools, &src).unwrap();
    assert_eq!(card.video.color.matrix.value, Matrix::Ycgco);
    let err = card.check_supported().expect_err("refused");
    assert_eq!(err.code(), "unsupported_color_matrix");
    assert!(finding(&card.findings, "unsupported_color_matrix").is_some());
    let work = tempfile::tempdir().unwrap();
    let scan = analyze::detect_scan(tools, &card, work.path(), 50, None);
    assert_eq!(scan.unwrap_err().code(), "unsupported_color_matrix");
    assert_eq!(
        analyse(&card, None).unwrap_err().code(),
        "unsupported_color_matrix"
    );
}

/// An untagged 2.39:1 HD crop has fewer than 577 lines but is HD: BT.709.
#[test]
fn untagged_hd_crops_are_bt709() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("scope.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1280x536:rate=24:duration=0.5",
        "-c:v",
        "libx264",
        src.to_str().unwrap(),
    ]);
    let card = probe(common::tools(), &src).unwrap();
    let m = card.video.color.matrix;
    assert_eq!((m.value, m.source), (Matrix::Bt709, Provenance::Inferred));
}

/// The default, largest video stream is restored, not merely the first;
/// the user can choose another.
#[test]
fn the_main_video_stream_is_chosen() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("two.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=1",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=320x240:rate=25:duration=1",
        "-map",
        "0",
        "-map",
        "1",
        "-c:v",
        "libx264",
        "-disposition:v:0",
        "0",
        "-disposition:v:1",
        "default",
        src.to_str().unwrap(),
    ]);
    let tools = common::tools();
    let card = probe(tools, &src).unwrap();
    assert_eq!((card.video.index, card.video.width), (1, 320));
    assert_eq!(card.video.candidates, 2);
    assert!(finding(&card.findings, "video_stream_chosen").is_some());
    let chosen = probe_with(
        tools,
        &src,
        &ProbeOptions {
            video_stream: Some(0),
        },
    )
    .unwrap();
    assert_eq!((chosen.video.index, chosen.video.width), (0, 160));
    let missing = probe_with(
        tools,
        &src,
        &ProbeOptions {
            video_stream: Some(7),
        },
    );
    assert_eq!(missing.unwrap_err().code(), "video_stream_not_found");
}

/// Transparency cannot be carried; the user is told.
#[test]
fn transparency_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("alpha.mov");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=25:duration=0.5,format=yuva444p10le",
        "-c:v",
        "prores_ks",
        "-profile:v",
        "4444",
        "-pix_fmt",
        "yuva444p10le",
        src.to_str().unwrap(),
    ]);
    let card = probe(common::tools(), &src).unwrap();
    assert!(card.video.alpha);
    assert!(finding(&card.findings, "alpha_dropped").is_some());
}

/// HDR10 mastering metadata repeated on later keyframes is found when the
/// recording starts mid-GOP (the first packets do not decode).
#[test]
fn hdr10_metadata_is_found_after_a_cut_start() {
    assert!(
        common::tools().has_encoder("libx265"),
        "the tests need libx265"
    );
    let dir = tempfile::tempdir().unwrap();
    let full = dir.path().join("hdr.ts");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=24:duration=3",
        "-vf",
        "format=yuv420p10le",
        "-c:v",
        "libx265",
        "-preset",
        "fast",
        "-x265-params",
        "log-level=error:keyint=24:min-keyint=24:scenecut=0:repeat-headers=1:hdr10=1:\
         colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:\
         master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,50):max-cll=1000,400",
        "-color_primaries",
        "bt2020",
        "-color_trc",
        "smpte2084",
        "-colorspace",
        "bt2020nc",
        "-f",
        "mpegts",
        full.to_str().unwrap(),
    ]);
    // Start a fifth of the way in, on a transport packet boundary, inside
    // the first GOP.
    let bytes = std::fs::read(&full).unwrap();
    let cut = bytes.len() / 188 / 5 * 188;
    let src = dir.path().join("hdr-cut.ts");
    std::fs::write(&src, &bytes[cut..]).unwrap();
    let card = probe(common::tools(), &src).unwrap();
    let hdr = card.video.hdr.as_ref().expect("HDR metadata found");
    assert!(hdr.mastering_display.is_some(), "{hdr:?}");
    assert!(finding(&card.findings, "hdr_metadata_missing").is_none());
}

// ---- tools -----------------------------------------------------------------

/// A relative FFmpeg folder, as typed after `--ffmpeg-dir`, keeps working
/// although FFmpeg runs in the job's work folder; every job used to fail
/// to start FFmpeg there.
#[cfg(unix)]
#[test]
fn a_relative_ffmpeg_folder_works_from_any_working_directory() {
    use kinolift_media::{FfmpegTools, LocateOptions};
    use std::path::PathBuf;

    let real = common::tools();
    let dir = tempfile::tempdir().unwrap();
    let bin = dir.path().join("bin");
    std::fs::create_dir(&bin).unwrap();
    std::os::unix::fs::symlink(&real.ffmpeg, bin.join("ffmpeg")).unwrap();
    std::os::unix::fs::symlink(&real.ffprobe, bin.join("ffprobe")).unwrap();
    // The same folder, relative to the test's working directory.
    let cwd = std::env::current_dir().unwrap();
    let up: PathBuf = cwd.components().skip(1).map(|_| "..").collect();
    let relative = up.join(bin.strip_prefix("/").unwrap());
    assert!(relative.is_relative());

    let tools = FfmpegTools::locate(&LocateOptions {
        explicit_dir: Some(relative),
        bundled_dirs: Vec::new(),
        allow_path: false,
        cancel: None,
    })
    .unwrap();
    assert!(tools.ffmpeg.is_absolute() && tools.ffprobe.is_absolute());
    let card = probe(&tools, &common::cfr_mp4(dir.path())).unwrap();
    let work = tempfile::tempdir().unwrap();
    let a = analyze::analyze(
        &tools,
        &card,
        work.path(),
        &AnalyzeOptions::default(),
        &mut |_| {},
    )
    .expect("FFmpeg starts in the work folder");
    assert_eq!(a.timeline.len(), 60);
}
