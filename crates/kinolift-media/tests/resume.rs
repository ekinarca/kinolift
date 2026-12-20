//! Resuming and cancelling: a job restarted at frame N must see exactly the
//! frames an uninterrupted run saw from N on, and a cancel must stop at
//! once.

mod common;

use kinolift_media::analyze::{self, AnalyzeOptions, Deinterlace, Parity};
use kinolift_media::decode::{DecodeOptions, Decoder};
use kinolift_media::timeline::Timeline;
use kinolift_media::{CancelToken, ProbeCard, probe};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::Arc;

/// 10 s at 30 fps, keyframes every 2 s, B-frames: seeking lands between
/// keyframes and must decode forward to the exact frame.
fn long_clip(dir: &Path) -> std::path::PathBuf {
    let out = common::fixture(dir, "long.mp4");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=30:duration=10",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "60",
        "-bf",
        "3",
        out.to_str().unwrap(),
    ]);
    out
}

/// 10 s at 30 fps with a keyframe every `gop` frames and no others,
/// written with `muxer_args`.
fn gop_clip(dir: &Path, name: &str, gop: u32, muxer_args: &[&str]) -> std::path::PathBuf {
    let out = common::fixture(dir, name);
    let gop = gop.to_string();
    let mut args = vec![
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=30:duration=10",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-g",
        &gop,
        "-sc_threshold",
        "0",
        "-bf",
        "3",
    ];
    args.extend(muxer_args);
    args.push(out.to_str().unwrap());
    common::ffmpeg(&args);
    out
}

fn prepare(src: &Path) -> (ProbeCard, Arc<Timeline>) {
    let tools = common::tools();
    let card = probe(tools, src).unwrap();
    let work = tempfile::tempdir().unwrap();
    let analysis = analyze::analyze(
        tools,
        &card,
        work.path(),
        &AnalyzeOptions::default(),
        &mut |_| {},
    )
    .unwrap();
    (card, Arc::new(analysis.timeline))
}

fn options(card: &ProbeCard, start_frame: usize, cancel: Option<CancelToken>) -> DecodeOptions {
    DecodeOptions {
        deinterlace: None,
        color: card.video.color,
        start_frame,
        threads: None,
        cancel,
    }
}

/// (index, pts, hash of the RGB) of every frame from `start`.
fn decode_from(card: &ProbeCard, timeline: &Arc<Timeline>, start: usize) -> Vec<(usize, i64, u64)> {
    let mut dec = Decoder::spawn(
        common::tools(),
        card,
        timeline.clone(),
        &options(card, start, None),
    )
    .unwrap();
    let mut buf = Vec::new();
    let mut out = Vec::new();
    while let Some(f) = dec.next_frame(&mut buf).unwrap() {
        let mut h = DefaultHasher::new();
        buf.hash(&mut h);
        out.push((f.index, f.pts, h.finish()));
    }
    dec.finish().unwrap();
    out
}

#[test]
fn resume_delivers_exactly_the_remaining_frames() {
    let dir = tempfile::tempdir().unwrap();
    let src = long_clip(dir.path());
    let (card, timeline) = prepare(&src);
    assert_eq!(timeline.len(), 300);
    let full = decode_from(&card, &timeline, 0);
    assert_eq!(full.len(), 300);
    // Mid-GOP, right on a keyframe, just after one, and the last frame.
    for start in [251, 240, 61, 299] {
        let resumed = decode_from(&card, &timeline, start);
        assert_eq!(resumed.len(), 300 - start, "start {start}");
        assert_eq!(
            resumed[..],
            full[start..],
            "frames differ when resuming at {start}"
        );
    }
}

/// MPEG-TS starts near 1.4 s and has no index, so a seek lands on any
/// packet, and nothing decodes until the next keyframe. With keyframes
/// 5 s apart, the first seek lands after the resume point (start 140), or
/// after the last keyframe, where nothing decodes at all (start 251).
/// Matroska that starts 20 s in: FFmpeg adds a file's start time to a
/// plain seek, which would jump past the resume point. All of them resume
/// on exactly the frames an uninterrupted run delivers.
#[test]
fn resume_is_exact_on_offset_and_unindexed_sources() {
    struct Case {
        name: &'static str,
        gop: u32,
        muxer_args: &'static [&'static str],
        start_time: f64,
        starts: &'static [usize],
    }
    let dir = tempfile::tempdir().unwrap();
    let cases = [
        Case {
            name: "start.ts",
            gop: 60,
            muxer_args: &["-f", "mpegts"],
            start_time: 1.0,
            starts: &[30, 59, 61, 150, 179, 251, 299],
        },
        Case {
            name: "long-gop.ts",
            gop: 150,
            muxer_args: &["-f", "mpegts"],
            start_time: 1.0,
            starts: &[30, 140, 149, 150, 200, 251, 299],
        },
        Case {
            name: "late.mkv",
            gop: 60,
            muxer_args: &["-output_ts_offset", "20"],
            start_time: 20.0,
            starts: &[30, 59, 61, 150, 179, 251, 299],
        },
    ];
    for Case {
        name,
        gop,
        muxer_args,
        start_time,
        starts,
    } in cases
    {
        let src = gop_clip(dir.path(), name, gop, muxer_args);
        let (card, timeline) = prepare(&src);
        assert!(
            card.container.start_time_s.unwrap_or(0.0) >= start_time,
            "{name}"
        );
        assert_eq!(timeline.len(), 300, "{name}");
        let full = decode_from(&card, &timeline, 0);
        assert_eq!(full.len(), 300, "{name}");
        for &start in starts {
            let resumed = decode_from(&card, &timeline, start);
            assert!(
                resumed[..] == full[start..],
                "{name}: frames differ when resuming at {start}"
            );
        }
    }
}

/// 16 s of interlaced 352×288 MPEG-2 at 12.5 frames (25 fields) per
/// second in MPEG-TS, with a keyframe about every 4 s.
fn interlaced_ts(dir: &Path) -> std::path::PathBuf {
    let out = common::fixture(dir, "interlaced.ts");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=352x288:rate=25:duration=16",
        "-vf",
        "tinterlace=interleave_top,fieldorder=tff",
        "-c:v",
        "mpeg2video",
        "-flags",
        "+ilme+ildct",
        "-top",
        "1",
        "-g",
        "50",
        "-bf",
        "2",
        "-q:v",
        "3",
        "-f",
        "mpegts",
        out.to_str().unwrap(),
    ]);
    out
}

/// Times (seconds, the file's own clock) of the video keyframes after the
/// first.
fn later_keyframes(src: &Path) -> Vec<f64> {
    let text = common::ffprobe(&[
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts_time,flags",
        "-of",
        "csv=p=0",
        src.to_str().unwrap(),
    ]);
    let mut keys: Vec<f64> = text
        .lines()
        .filter_map(|l| l.trim().split_once(','))
        .filter(|(_, flags)| flags.starts_with('K'))
        .filter_map(|(t, _)| t.parse().ok())
        .collect();
    keys.sort_by(f64::total_cmp);
    keys.remove(0);
    keys
}

/// (index, pts, hash of the RGB) of every frame from `start`, deinterlaced
/// with `deinterlace`.
fn decode_deinterlaced(
    card: &ProbeCard,
    timeline: &Arc<Timeline>,
    deinterlace: Deinterlace,
    start: usize,
) -> Vec<(usize, i64, u64)> {
    let mut dec = Decoder::spawn(
        common::tools(),
        card,
        timeline.clone(),
        &DecodeOptions {
            deinterlace: Some(deinterlace),
            ..options(card, start, None)
        },
    )
    .unwrap();
    let mut buf = Vec::new();
    let mut out = Vec::new();
    while let Some(f) = dec.next_frame(&mut buf).unwrap() {
        let mut h = DefaultHasher::new();
        buf.hash(&mut h);
        out.push((f.index, f.pts, h.finish()));
    }
    dec.finish().unwrap();
    out
}

/// bwdif builds every frame from the source frame before it as well. A
/// seek into an MPEG-TS lands on a packet, and nothing decodes until the
/// next keyframe, so a resume at a keyframe can start the deinterlacer
/// right there, without the frame before it, and its first frames then
/// differ from an uninterrupted run's. Resuming on (and around) both
/// fields of each keyframe, and on each keyframe at frame rate, must still
/// deliver exactly the uninterrupted frames.
#[test]
fn deinterlaced_resume_is_exact_at_keyframes() {
    let dir = tempfile::tempdir().unwrap();
    let src = interlaced_ts(dir.path());
    let keys = later_keyframes(&src);
    assert!(keys.len() >= 3, "{keys:?}");
    let tools = common::tools();
    let card = probe(tools, &src).unwrap();
    let tff = |field_rate| Deinterlace {
        field_rate,
        parity: Parity::Tff,
        only_flagged: false,
        inverse_telecine: false,
    };
    let work = tempfile::tempdir().unwrap();
    let fields = analyze::analyze(
        tools,
        &card,
        work.path(),
        &AnalyzeOptions {
            deinterlace: Some(tff(true)),
            ..AnalyzeOptions::default()
        },
        &mut |_| {},
    )
    .unwrap()
    .timeline;
    // At frame rate bwdif keeps each frame's first field's timestamp, in
    // the same halved time base, so its timeline is every other entry of
    // the field-rate one.
    let frames = Timeline::from_decoded(
        fields.time_base,
        fields.pts.iter().step_by(2).copied().collect(),
    );
    for (field_rate, timeline) in [(true, fields), (false, frames)] {
        let deinterlace = tff(field_rate);
        let timeline = Arc::new(timeline);
        let full = decode_deinterlaced(&card, &timeline, deinterlace, 0);
        assert_eq!(full.len(), timeline.len());
        for &key_s in &keys {
            // The keyframe's (first) frame in the deinterlaced timeline.
            let key = (0..timeline.len())
                .find(|&i| (timeline.seconds(i) - key_s).abs() < 1e-6)
                .unwrap_or_else(|| panic!("no frame at keyframe {key_s} s"));
            let starts = if field_rate {
                vec![key - 1, key, key + 1, key + 2]
            } else {
                vec![key - 1, key, key + 1]
            };
            for start in starts {
                let resumed = decode_deinterlaced(&card, &timeline, deinterlace, start);
                assert!(
                    resumed[..] == full[start..],
                    "field rate {field_rate}: frames differ when resuming at {start} \
                     (keyframe at frame {key})"
                );
            }
        }
    }
}

/// Inverse telecine drops one frame in five, and which one depends on
/// where decoding starts, so a seek cannot resume a film timeline exactly.
/// A resume decodes from the start and counts frames: from any start
/// frame it delivers exactly the frames an uninterrupted run delivers
/// from there.
#[test]
fn inverse_telecine_resumes_exactly() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::telecined_ts(dir.path(), "film.ts", 10.0, 10);
    let tools = common::tools();
    let card = probe(tools, &src).unwrap();
    let deinterlace = analyze::ScanType::Telecined {
        top_field_first: true,
    }
    .deinterlace()
    .unwrap();
    assert!(deinterlace.inverse_telecine);
    let work = tempfile::tempdir().unwrap();
    let timeline = Arc::new(
        analyze::analyze(
            tools,
            &card,
            work.path(),
            &AnalyzeOptions {
                deinterlace: Some(deinterlace),
                ..AnalyzeOptions::default()
            },
            &mut |_| {},
        )
        .unwrap()
        .timeline,
    );
    assert_eq!(timeline.origin, kinolift_media::timeline::Origin::Retimed);
    assert_eq!(timeline.len(), 240, "10 s of film");
    let full = decode_deinterlaced(&card, &timeline, deinterlace, 0);
    assert_eq!(full.len(), 240);
    for start in (48..=200).step_by(8) {
        let resumed = decode_deinterlaced(&card, &timeline, deinterlace, start);
        assert_eq!(resumed.len(), 240 - start, "start {start}");
        assert!(
            resumed[..] == full[start..],
            "frames differ when resuming at {start}"
        );
    }
}

#[test]
fn resuming_past_the_end_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let (card, timeline) = prepare(&src);
    let err = Decoder::spawn(
        common::tools(),
        &card,
        timeline.clone(),
        &options(&card, timeline.len(), None),
    )
    .err()
    .expect("must refuse");
    assert_eq!(err.code(), "unsupported");
}

#[test]
fn cancel_stops_the_decoder() {
    let dir = tempfile::tempdir().unwrap();
    let src = long_clip(dir.path());
    let (card, timeline) = prepare(&src);
    let cancel = CancelToken::new();
    let mut dec = Decoder::spawn(
        common::tools(),
        &card,
        timeline,
        &options(&card, 0, Some(cancel.clone())),
    )
    .unwrap();
    let mut buf = Vec::new();
    assert!(dec.next_frame(&mut buf).unwrap().is_some());
    cancel.cancel();
    let err = dec.next_frame(&mut buf).expect_err("cancelled");
    assert_eq!(err.code(), "cancelled");
}

#[test]
fn analysis_can_be_cancelled() {
    let dir = tempfile::tempdir().unwrap();
    let src = long_clip(dir.path());
    let tools = common::tools();
    let card = probe(tools, &src).unwrap();
    let work = tempfile::tempdir().unwrap();
    let cancel = CancelToken::new();
    cancel.cancel();
    let opts = AnalyzeOptions {
        cancel: Some(&cancel),
        ..AnalyzeOptions::default()
    };
    let err =
        analyze::analyze(tools, &card, work.path(), &opts, &mut |_| {}).expect_err("cancelled");
    assert_eq!(err.code(), "cancelled");
}

#[test]
fn the_timeline_does_not_depend_on_scene_scoring() {
    let dir = tempfile::tempdir().unwrap();
    let tools = common::tools();
    for src in [
        common::vfr_mp4(dir.path()),
        common::interlaced_mpeg2(dir.path()),
    ] {
        let card = probe(tools, &src).unwrap();
        let work = tempfile::tempdir().unwrap();
        let scan = analyze::detect_scan(tools, &card, work.path(), 200, None).unwrap();
        let deinterlace = scan.scan.deinterlace();
        let with = analyze::analyze(
            tools,
            &card,
            work.path(),
            &AnalyzeOptions {
                deinterlace,
                ..AnalyzeOptions::default()
            },
            &mut |_| {},
        )
        .unwrap();
        let without = analyze::analyze(
            tools,
            &card,
            work.path(),
            &AnalyzeOptions {
                deinterlace,
                scene_scores: false,
                ..AnalyzeOptions::default()
            },
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(with.timeline, without.timeline, "{}", src.display());
        assert_eq!(with.scene_scores.len(), with.timeline.len());
        assert!(without.scene_scores.is_empty());
    }
}
