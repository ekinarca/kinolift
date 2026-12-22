//! Resumable rendering against real FFmpeg: video segments joined by the
//! final mux put every packet exactly where the single-pass encoder puts
//! it, with the same audio, decode cleanly, and come out byte for byte the
//! same when the same frames are encoded again.

mod common;

use common::{Decoded, assert_decodes_cleanly, decode_all, encode_all, encoder, exact_times};
use kinolift_media::encode::{EncodeJob, EncodeOptions, Quality, VideoEncoder};
use kinolift_media::mux::mux_segments;
use kinolift_media::segment::{
    FinishedSegment, SegmentEncoder, SegmentSpec, check_segment, check_segment_decodes,
};
use std::ops::Range;
use std::path::{Path, PathBuf};

fn ranges(cuts: &[usize], len: usize) -> Vec<Range<usize>> {
    let mut bounds = vec![0];
    bounds.extend_from_slice(cuts);
    bounds.push(len);
    bounds.windows(2).map(|w| w[0]..w[1]).collect()
}

fn encode_segment(
    d: &Decoded,
    job: &EncodeJob,
    range: Range<usize>,
    path: PathBuf,
) -> FinishedSegment {
    let tools = common::tools();
    let spec = SegmentSpec::new(path, d.timeline.pts[range.start], range.len() as u64);
    let mut enc = SegmentEncoder::spawn(
        tools,
        job,
        d.timeline.pts[0],
        spec,
        &EncodeOptions::default(),
    )
    .unwrap();
    for i in range {
        enc.write_frame(d.timeline.pts[i], &d.frames[i]).unwrap();
    }
    enc.finish(tools).unwrap()
}

/// Encode `d` in segments cut at `cuts` into `dir`, then join them into
/// `job.output`.
fn segmented(d: &Decoded, job: &EncodeJob, cuts: &[usize], dir: &Path) -> Vec<FinishedSegment> {
    let segments: Vec<FinishedSegment> = ranges(cuts, d.frames.len())
        .into_iter()
        .enumerate()
        .map(|(k, range)| encode_segment(d, job, range, dir.join(format!("seg-{k:05}.nut"))))
        .collect();
    let muxed = mux_segments(
        common::tools(),
        &d.card,
        job,
        d.timeline.pts[0],
        &segments,
        &EncodeOptions::default(),
        &mut |_| {},
    )
    .unwrap();
    let report = kinolift_media::verify::verify(
        common::tools(),
        &d.card,
        &d.timeline,
        muxed.path(),
        &job.streams.audio_sources(),
    )
    .unwrap();
    assert!(report.ok(), "verification failed: {report:#?}");
    muxed.place().unwrap();
    segments
}

/// Single-pass and segmented outputs of `d` in `ext`, compared.
fn compare(d: &Decoded, encoder: &VideoEncoder, ext: &str, cuts: &[usize], label: &str) {
    let dir = tempfile::tempdir().unwrap();
    let reference = dir.path().join(format!("single.{ext}"));
    encode_all(d, &common::encode_job(d, &reference, encoder));
    let joined = dir.path().join(format!("joined.{ext}"));
    // A folder name the concat list has to quote.
    let segment_dir = dir.path().join("it's segments");
    std::fs::create_dir(&segment_dir).unwrap();
    let segments = segmented(
        d,
        &common::encode_job(d, &joined, encoder),
        cuts,
        &segment_dir,
    );
    assert_eq!(segments.len(), cuts.len() + 1);
    let (a, b) = (exact_times(&reference, "v"), exact_times(&joined, "v"));
    assert_eq!(a.len(), d.frames.len(), "{label}: single-pass packets");
    assert_eq!(a, b, "{label}: video packets moved");
    if !d.card.audio.is_empty() {
        assert_eq!(
            exact_times(&reference, "a"),
            exact_times(&joined, "a"),
            "{label}: audio packets moved"
        );
    }
    assert_decodes_cleanly(&joined);
    // The other streams and the chapters are the same, in the same order.
    let layout = |p: &Path| {
        common::ffprobe(&[
            "-show_entries",
            "stream=codec_type,codec_name:stream_tags=language:chapter=start_time,end_time",
            "-of",
            "compact",
            p.to_str().unwrap(),
        ])
    };
    assert_eq!(
        layout(&reference),
        layout(&joined),
        "{label}: streams differ"
    );
    // No unfinished file or concat list is left behind.
    let leftovers: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .filter(|n| n.contains("kinolift") || n.contains("partial"))
        .collect();
    assert!(leftovers.is_empty(), "{label}: left behind {leftovers:?}");
}

fn sources() -> (tempfile::TempDir, Decoded, Decoded) {
    let dir = tempfile::tempdir().unwrap();
    let cfr = decode_all(&common::cfr_mp4(dir.path()));
    let vfr = decode_all(&common::vfr_mp4(dir.path()));
    assert_eq!((cfr.frames.len(), vfr.frames.len()), (60, 115));
    (dir, cfr, vfr)
}

/// B-frames reorder packets across segment boundaries; every container
/// must still place them exactly.
#[test]
fn x264_segments_join_exactly() {
    let Some(enc) = encoder("libx264", Quality::High) else {
        return eprintln!("skipped: libx264 not in this FFmpeg");
    };
    let (_dir, cfr, vfr) = sources();
    for ext in ["mkv", "mp4", "mov"] {
        compare(&cfr, &enc, ext, &[17, 40], &format!("x264 CFR {ext}"));
        compare(&vfr, &enc, ext, &[29, 71], &format!("x264 VFR {ext}"));
    }
}

#[test]
fn x265_segments_join_exactly() {
    let Some(enc) = encoder("libx265", Quality::High) else {
        return eprintln!("skipped: libx265 not in this FFmpeg");
    };
    let (_dir, cfr, vfr) = sources();
    for ext in ["mkv", "mp4", "mov"] {
        compare(&cfr, &enc, ext, &[17, 40], &format!("x265 CFR {ext}"));
        compare(&vfr, &enc, ext, &[29, 71], &format!("x265 VFR {ext}"));
    }
}

/// AV1 joins into the containers that hold it (MOV does not).
#[test]
fn av1_segments_join_exactly() {
    let Some(enc) = encoder("libsvtav1", Quality::Compact) else {
        return eprintln!("skipped: libsvtav1 not in this FFmpeg");
    };
    let (_dir, cfr, vfr) = sources();
    for ext in ["mkv", "mp4"] {
        compare(&cfr, &enc, ext, &[17, 40], &format!("AV1 CFR {ext}"));
        compare(&vfr, &enc, ext, &[29, 71], &format!("AV1 VFR {ext}"));
    }
}

/// MPEG-TS starting near 1.4 s in 1/90000, which the concat demuxer's
/// microseconds cannot express exactly.
fn transport_stream(dir: &Path) -> PathBuf {
    let out = common::fixture(dir, "start.ts");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=30000/1001:duration=3",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=3",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-bf",
        "2",
        "-g",
        "30",
        "-c:a",
        "aac",
        "-shortest",
        "-f",
        "mpegts",
        out.to_str().unwrap(),
    ]);
    out
}

/// Matroska whose timeline starts 20 s in.
fn late_mkv(dir: &Path) -> PathBuf {
    let out = common::fixture(dir, "late.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=25:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "libopus",
        "-shortest",
        "-output_ts_offset",
        "20",
        out.to_str().unwrap(),
    ]);
    out
}

/// Sources that do not start at zero, or start their video late, keep
/// every timestamp; subtitles and chapters come along as in a single pass.
#[test]
fn offset_sources_join_exactly() {
    let Some(enc) = encoder("libx264", Quality::High) else {
        return eprintln!("skipped: libx264 not in this FFmpeg");
    };
    let dir = tempfile::tempdir().unwrap();
    let ts = decode_all(&transport_stream(dir.path()));
    assert!(ts.card.container.start_time_s.unwrap_or(0.0) > 1.0);
    for ext in ["mkv", "mp4"] {
        compare(&ts, &enc, ext, &[13, 50], &format!("TS start {ext}"));
    }
    let late = decode_all(&late_mkv(dir.path()));
    assert!(late.card.container.start_time_s.unwrap_or(0.0) >= 20.0);
    for ext in ["mkv", "mov"] {
        compare(&late, &enc, ext, &[11, 30], &format!("MKV +20 s {ext}"));
    }
    let rotated = decode_all(&common::rotated_offset_mov(dir.path()));
    compare(&rotated, &enc, "mov", &[20, 41], "rotated MOV");
    let rich = decode_all(&common::rich_mkv(dir.path()));
    compare(
        &rich,
        &enc,
        "mkv",
        &[7, 19],
        "MKV with subtitles and chapters",
    );
}

/// Intra-only codecs, without B-frames.
#[test]
fn intra_segments_join_exactly() {
    let (_dir, cfr, vfr) = sources();
    if let Some(ffv1) = encoder("ffv1", Quality::Archival) {
        compare(&cfr, &ffv1, "mkv", &[17, 40], "FFV1 CFR mkv");
        compare(&vfr, &ffv1, "mkv", &[29, 71], "FFV1 VFR mkv");
    }
    if let Some(prores) = encoder("prores_ks", Quality::High) {
        for ext in ["mkv", "mov"] {
            compare(&cfr, &prores, ext, &[17, 40], &format!("ProRes CFR {ext}"));
            compare(&vfr, &prores, ext, &[29, 71], &format!("ProRes VFR {ext}"));
        }
    }
}

#[test]
fn the_same_frames_make_the_same_segment() {
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    for (name, quality) in [
        ("libx264", Quality::High),
        ("libx265", Quality::High),
        ("ffv1", Quality::Archival),
    ] {
        let Some(enc) = encoder(name, quality) else {
            continue;
        };
        if !common::byte_exact(name) {
            eprintln!("skipped {name}: not held to the same bytes here");
            continue;
        }
        let job = common::encode_job(&d, &dir.path().join("unused.mkv"), &enc);
        let a = encode_segment(&d, &job, 17..40, dir.path().join(format!("{name}-a.nut")));
        let b = encode_segment(&d, &job, 17..40, dir.path().join(format!("{name}-b.nut")));
        assert_eq!(a.frames, 23);
        assert!(
            std::fs::read(&a.path).unwrap() == std::fs::read(&b.path).unwrap(),
            "{name}: two encodes of the same frames differ: {}",
            common::byte_difference(&a.path, &b.path)
        );
        check_segment(
            common::tools(),
            &a.path,
            d.timeline.time_base,
            d.timeline.pts[0],
            d.timeline.pts[17],
            23,
        )
        .unwrap();
        // A segment checked against the wrong place is refused.
        let wrong = check_segment(
            common::tools(),
            &a.path,
            d.timeline.time_base,
            d.timeline.pts[0],
            d.timeline.pts[18],
            23,
        )
        .unwrap_err();
        assert_eq!(wrong.code(), "segment_invalid");
    }
}

/// A resumed job joins the segments it kept with the ones it made after
/// the interruption, and must produce the very file an uninterrupted run
/// produces: the same segments always join into the same bytes, whenever
/// the join runs.
#[test]
fn the_same_segments_join_into_the_same_file() {
    let Some(enc) = encoder("libx264", Quality::High) else {
        return eprintln!("skipped: libx264 not in this FFmpeg");
    };
    let dir = tempfile::tempdir().unwrap();
    let cfr = decode_all(&common::cfr_mp4(dir.path()));
    let rich = decode_all(&common::rich_mkv(dir.path()));
    for (d, ext) in [(&cfr, "mp4"), (&cfr, "mov"), (&rich, "mkv")] {
        let job = common::encode_job(d, &dir.path().join(format!("unused.{ext}")), &enc);
        let segments: Vec<FinishedSegment> = ranges(&[17], d.frames.len())
            .into_iter()
            .enumerate()
            .map(|(k, range)| {
                let path = dir.path().join(format!("{ext}-seg-{k}.nut"));
                encode_segment(d, &job, range, path)
            })
            .collect();
        let join = |name: &str| {
            let mut job = job.clone();
            job.output = dir.path().join(name);
            let muxed = mux_segments(
                common::tools(),
                &d.card,
                &job,
                d.timeline.pts[0],
                &segments,
                &EncodeOptions::default(),
                &mut |_| {},
            )
            .unwrap();
            std::fs::read(muxed.place().unwrap()).unwrap()
        };
        let first = join(&format!("first.{ext}"));
        // A clock that moved on must not change a byte.
        std::thread::sleep(std::time::Duration::from_millis(1100));
        let again = join(&format!("again.{ext}"));
        assert!(
            first == again,
            "{ext}: two joins of the same segments differ"
        );
    }
}

/// The joined file, like a single-pass output, never replaces a file that
/// appeared at the output while the job ran, unless the job may overwrite.
#[test]
fn the_join_never_replaces_a_file_that_appeared_at_the_output() {
    let Some(enc) = encoder("libx264", Quality::High) else {
        return eprintln!("skipped: libx264 not in this FFmpeg");
    };
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let out = dir.path().join("joined.mkv");
    let mut job = common::encode_job(&d, &out, &enc);
    let segments: Vec<FinishedSegment> = ranges(&[23], d.frames.len())
        .into_iter()
        .enumerate()
        .map(|(k, range)| encode_segment(&d, &job, range, dir.path().join(format!("s{k}.nut"))))
        .collect();
    let join = |job: &EncodeJob| {
        mux_segments(
            common::tools(),
            &d.card,
            job,
            d.timeline.pts[0],
            &segments,
            &EncodeOptions::default(),
            &mut |_| {},
        )
        .unwrap()
    };
    let muxed = join(&job);
    std::fs::write(&out, b"theirs").unwrap();
    let err = muxed.place().unwrap_err();
    let kinolift_media::MediaError::OutputKept { kept, reason } = err else {
        panic!("{err}")
    };
    assert!(reason.contains("appeared at"), "{reason}");
    assert_eq!(std::fs::read(&out).unwrap(), b"theirs");
    assert_eq!(kept, dir.path().join("joined.kinolift-unfinished.mkv"));
    assert_decodes_cleanly(&kept);

    // A file that appeared before the join (while the segments were
    // rendered) is not replaced either, and does not stop the join.
    std::fs::remove_file(&kept).unwrap();
    let muxed = join(&job);
    let Err(kinolift_media::MediaError::OutputKept { kept: again, .. }) = muxed.place() else {
        panic!("the file that appeared first is replaced");
    };
    assert_eq!(again, kept);
    assert_eq!(std::fs::read(&out).unwrap(), b"theirs");
    assert_decodes_cleanly(&again);

    job.overwrite = true;
    let muxed = join(&job);
    assert_eq!(muxed.place().unwrap(), out);
    assert_decodes_cleanly(&out);
}

#[test]
fn segments_encoded_differently_are_not_joined() {
    let Some(enc) = encoder("libx264", Quality::High) else {
        return eprintln!("skipped: libx264 not in this FFmpeg");
    };
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let out = dir.path().join("joined.mp4");
    let job_a = common::encode_job(&d, &out, &enc);
    let mut other = enc.clone();
    other
        .args
        .extend(["-profile:v".to_string(), "baseline".to_string()]);
    let job_b = common::encode_job(&d, &out, &other);
    let segments = vec![
        encode_segment(&d, &job_a, 0..30, dir.path().join("seg-0.nut")),
        encode_segment(&d, &job_b, 30..60, dir.path().join("seg-1.nut")),
    ];
    let err = mux_segments(
        common::tools(),
        &d.card,
        &job_a,
        d.timeline.pts[0],
        &segments,
        &EncodeOptions::default(),
        &mut |_| {},
    )
    .unwrap_err();
    assert_eq!(err.code(), "segment_invalid", "{err}");
    assert!(!out.exists());
    // Out of order is refused too.
    let reversed: Vec<FinishedSegment> = segments.iter().rev().cloned().collect();
    let err = mux_segments(
        common::tools(),
        &d.card,
        &job_a,
        d.timeline.pts[0],
        &reversed,
        &EncodeOptions::default(),
        &mut |_| {},
    )
    .unwrap_err();
    assert_eq!(err.code(), "segment_invalid", "{err}");
}

#[test]
fn an_incomplete_segment_is_not_kept() {
    let Some(enc) = encoder("libx264", Quality::High) else {
        return eprintln!("skipped: libx264 not in this FFmpeg");
    };
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let job = common::encode_job(&d, &dir.path().join("unused.mkv"), &enc);
    let path = dir.path().join("seg-00000.nut");
    let spec = SegmentSpec::new(&path, d.timeline.pts[0], 10);
    let mut seg = SegmentEncoder::spawn(
        common::tools(),
        &job,
        d.timeline.pts[0],
        spec,
        &EncodeOptions::default(),
    )
    .unwrap();
    // The first frame must be the segment's own.
    assert!(seg.write_frame(d.timeline.pts[1], &d.frames[1]).is_err());
    for i in 0..5 {
        seg.write_frame(d.timeline.pts[i], &d.frames[i]).unwrap();
    }
    let err = seg.finish(common::tools()).unwrap_err();
    assert_eq!(err.code(), "segment_invalid", "{err}");
    let names: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert!(
        !names
            .iter()
            .any(|n| n.to_string_lossy().starts_with("seg-")),
        "{names:?}"
    );
}

/// A killed job's FFmpeg is not killed with it: it goes on writing its
/// unfinished segment. A new encoder for the same file must not share that
/// file with it, or the stray writes end up in the segment that is stored.
#[cfg(unix)]
#[test]
fn a_stray_writer_of_the_unfinished_file_cannot_damage_the_segment() {
    use std::io::Write as _;
    let Some(enc) = encoder("libx264", Quality::High) else {
        return eprintln!("skipped: libx264 not in this FFmpeg");
    };
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let job = common::encode_job(&d, &dir.path().join("unused.mkv"), &enc);
    let path = dir.path().join("seg-00000.nut");
    let spec = SegmentSpec::new(&path, d.timeline.pts[0], 12);
    // The stray writer: the unfinished file, held open for writing.
    std::fs::write(&spec.partial, b"left by a killed run").unwrap();
    let mut stray = std::fs::OpenOptions::new()
        .write(true)
        .open(&spec.partial)
        .unwrap();
    let mut seg = SegmentEncoder::spawn(
        common::tools(),
        &job,
        d.timeline.pts[0],
        spec,
        &EncodeOptions::default(),
    )
    .unwrap();
    for i in 0..12 {
        seg.write_frame(d.timeline.pts[i], &d.frames[i]).unwrap();
    }
    let done = seg.finish(common::tools()).unwrap();
    let stored = std::fs::read(&done.path).unwrap();
    stray.write_all(&[0xA5; 4096]).unwrap();
    stray.flush().unwrap();
    assert!(
        std::fs::read(&done.path).unwrap() == stored,
        "the stray writer changed the stored segment"
    );
    check_segment(
        common::tools(),
        &done.path,
        d.timeline.time_base,
        d.timeline.pts[0],
        d.timeline.pts[0],
        12,
    )
    .unwrap();
}

/// A segment damaged on the disk after it was stored (its size unchanged)
/// still has every packet in place, so only decoding it tells.
#[test]
fn a_damaged_segment_does_not_decode_cleanly() {
    let Some(enc) = encoder("libx264", Quality::High) else {
        return eprintln!("skipped: libx264 not in this FFmpeg");
    };
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let job = common::encode_job(&d, &dir.path().join("unused.mkv"), &enc);
    let seg = encode_segment(&d, &job, 0..30, dir.path().join("seg-00000.nut"));
    check_segment_decodes(common::tools(), &seg.path, None).unwrap();
    let mut bytes = std::fs::read(&seg.path).unwrap();
    let middle = bytes.len() / 2;
    for b in &mut bytes[middle..middle + 2048] {
        *b ^= 0x5A;
    }
    std::fs::write(&seg.path, &bytes).unwrap();
    let err = check_segment_decodes(common::tools(), &seg.path, None).unwrap_err();
    assert_eq!(err.code(), "segment_invalid", "{err}");
    let missing = check_segment_decodes(common::tools(), &dir.path().join("none.nut"), None);
    assert_eq!(missing.unwrap_err().code(), "segment_invalid");
}

/// The final mux writes the timecode the way the single-pass encoder does:
/// a file-level source timecode (MXF), deinterlaced to field rate, comes
/// out doubled wherever the container keeps a timecode.
#[test]
fn the_final_mux_converts_a_file_level_timecode() {
    let Some(enc) = encoder("libx264", Quality::High) else {
        return eprintln!("skipped: libx264 not in this FFmpeg");
    };
    let dir = tempfile::tempdir().unwrap();
    let field_rate = kinolift_media::analyze::Deinterlace {
        field_rate: true,
        parity: kinolift_media::analyze::Parity::Tff,
        only_flagged: false,
        inverse_telecine: false,
    };
    let d = common::decode_all_deinterlaced(&common::timecoded_mxf(dir.path()), field_rate);
    for ext in ["mov", "mkv"] {
        let out = dir.path().join(format!("joined.{ext}"));
        let mut job = common::encode_job(&d, &out, &enc);
        job.frame_rate = Some(kinolift_media::Rational::new(50, 1));
        let segment_dir = dir.path().join(format!("segments-{ext}"));
        std::fs::create_dir(&segment_dir).unwrap();
        segmented(&d, &job, &[d.frames.len() / 2], &segment_dir);
        let timecodes = common::timecodes(&out);
        assert!(!timecodes.is_empty(), "{ext}: no timecode");
        assert!(
            timecodes.iter().all(|tc| tc == "10:00:00:24"),
            "{ext}: {timecodes:?}"
        );
    }
}

/// The final mux reports lossless audio it stores lossy, as the
/// single-pass encoder does: MP4 has no lossless format for float PCM.
#[test]
fn the_final_mux_notes_lossless_audio_made_lossy() {
    let Some(enc) = encoder("libx264", Quality::High) else {
        return eprintln!("skipped: libx264 not in this FFmpeg");
    };
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("float.mov");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x48:rate=25:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1:sample_rate=48000",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "pcm_f32le",
        src.to_str().unwrap(),
    ]);
    let d = decode_all(&src);
    let job = common::encode_job(&d, &dir.path().join("joined.mp4"), &enc);
    let segments: Vec<FinishedSegment> = ranges(&[d.frames.len() / 2], d.frames.len())
        .into_iter()
        .enumerate()
        .map(|(k, range)| encode_segment(&d, &job, range, dir.path().join(format!("seg-{k}.nut"))))
        .collect();
    let muxed = mux_segments(
        common::tools(),
        &d.card,
        &job,
        d.timeline.pts[0],
        &segments,
        &EncodeOptions::default(),
        &mut |_| {},
    )
    .unwrap();
    let notes = muxed.notes().to_vec();
    muxed.discard();
    let note = notes.iter().find(|n| n.code == "audio_made_lossy");
    assert!(
        note.is_some_and(|n| n.message.contains("MP4") && n.message.contains("MKV or MOV")),
        "{notes:?}"
    );
}
