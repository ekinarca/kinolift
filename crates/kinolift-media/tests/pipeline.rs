//! The identity pipeline end to end against real FFmpeg: whatever goes in
//! comes out with the same frames, timestamps, streams and metadata.

mod common;

use kinolift_media::analyze::{self, AnalyzeOptions};
use kinolift_media::color::OutputColor;
use kinolift_media::decode::{DecodeOptions, Decoder};
use kinolift_media::encode::{self, Codec, Container, EncodeJob, Encoder, Quality, VideoEncoder};
use kinolift_media::probe;
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct Outcome {
    frames: usize,
    width: u32,
    height: u32,
}

/// Decode `src` to RGB and encode it again with `encoder`, untouched.
fn identity(src: &Path, out: &Path, encoder: &VideoEncoder) -> Outcome {
    let tools = common::tools();
    let card = probe(tools, src).unwrap();
    let work = tempfile::tempdir().unwrap();
    let scan = analyze::detect_scan(tools, &card, work.path(), 200, None).unwrap();
    let deinterlace = scan.scan.deinterlace();
    let analysis = analyze::analyze(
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
    let timeline = Arc::new(analysis.timeline);
    let mut decoder = Decoder::spawn(
        tools,
        &card,
        timeline.clone(),
        &DecodeOptions {
            deinterlace,
            color: card.video.color,
            start_frame: 0,
            threads: None,
            cancel: None,
        },
    )
    .unwrap();
    let container = Container::from_path(out).unwrap();
    let job = EncodeJob {
        output: out.to_path_buf(),
        container,
        encoder: encoder.clone(),
        color: OutputColor::for_output(&card.video.color, decoder.height()),
        width: decoder.width(),
        height: decoder.height(),
        time_base: timeline.time_base,
        frame_rate: card.video.avg_frame_rate,
        sar: decoder.sar(),
        streams: encode::plan_streams(&card, container),
        overwrite: false,
        hdr: card.video.hdr.clone(),
    };
    let mut enc = Encoder::spawn(tools, &card, &job, timeline.pts[0]).unwrap();
    let mut buf = Vec::new();
    let mut frames = 0;
    while let Some(frame) = decoder.next_frame(&mut buf).unwrap() {
        assert_eq!(frame.index, frames);
        enc.write_frame(frame.pts, &buf).unwrap();
        frames += 1;
    }
    let (width, height) = (decoder.width(), decoder.height());
    decoder.finish().unwrap();
    enc.finish().unwrap();
    assert_eq!(frames, timeline.len());
    let report =
        kinolift_media::verify::verify(tools, &card, &timeline, out, &job.streams.audio_sources())
            .unwrap();
    assert!(report.ok(), "verification failed: {report:#?}");
    assert!(report.max_pts_error_s <= MKV_TOLERANCE, "{report:#?}");
    Outcome {
        frames,
        width,
        height,
    }
}

fn x265() -> Option<VideoEncoder> {
    let tools = common::tools();
    tools
        .has_encoder("libx265")
        .then(|| VideoEncoder::new(Codec::Hevc, "libx265", Quality::High).unwrap())
}

/// Matroska stores milliseconds; a relative time can be off by the rounding
/// of both ends.
const MKV_TOLERANCE: f64 = 0.0011;

fn assert_times_match(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len(), "packet counts differ");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tolerance, "packet {i}: {x} vs {y}");
    }
}

/// Same frames at the same moments relative to the start, and video and
/// audio as far apart as in the source. (Absolute times may move as a
/// whole: muxers normalise a negative start such as AAC priming, exactly as
/// a plain FFmpeg remux does.)
fn assert_same_timing(out: &Path, src: &Path, video_tolerance: f64) {
    let rel = |t: Vec<f64>| -> Vec<f64> {
        let first = t.first().copied().unwrap_or(0.0);
        t.into_iter().map(|x| x - first).collect()
    };
    let (ov, sv) = (
        common::packet_times(out, "v"),
        common::packet_times(src, "v"),
    );
    assert_times_match(&rel(ov.clone()), &rel(sv.clone()), video_tolerance);
    let (oa, sa) = (
        common::packet_times(out, "a"),
        common::packet_times(src, "a"),
    );
    if !sa.is_empty() {
        assert_times_match(
            &rel(oa.clone()),
            &rel(sa.clone()),
            video_tolerance.max(1e-6),
        );
        let (o, s) = (ov[0] - oa[0], sv[0] - sa[0]);
        assert!(
            (o - s).abs() < 0.0015,
            "A/V offset changed: {o:.4} s vs {s:.4} s in the source"
        );
    }
}

/// Encode `src` the same way in a single FFmpeg process, without Kinolift:
/// the reference our pipeline must match.
fn reference_encode(src: &Path, out: &Path, encoder: &VideoEncoder) {
    let card = probe(common::tools(), src).unwrap();
    let to_rgb = kinolift_media::color::to_rgb_filter(&card.video.color, "rgb48le");
    let color = OutputColor::for_output(&card.video.color, card.video.height);
    let mut args: Vec<String> = ["-y", "-i", src.to_str().unwrap(), "-map", "0:v", "-vf"]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    args.push(format!(
        "{to_rgb},{},{}",
        color.from_rgb_filter(&encoder.pix_fmt),
        color.setparams_filter()
    ));
    args.extend(["-c:v".into(), encoder.name.clone()]);
    // Rate control uses the nominal frame rate; give the reference the one
    // the pipeline signals (the average rate, which describes VFR best).
    let fps = card.video.avg_frame_rate.expect("fixture has a rate");
    args.extend(encoder.args.iter().map(|a| {
        if a == "log-level=error" {
            format!("log-level=error:fps={}/{}", fps.num, fps.den)
        } else {
            a.clone()
        }
    }));
    args.extend(color.tag_args());
    args.extend([
        "-pix_fmt".into(),
        encoder.pix_fmt.clone(),
        "-fps_mode".into(),
        "passthrough".into(),
    ]);
    args.push(out.to_str().unwrap().into());
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    common::ffmpeg(&refs);
}

#[test]
fn rgb_path_is_lossless() {
    // FFV1 stores our 16-bit RGB exactly, so decoding the output must give
    // back bit-identical RGB to decoding the source.
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("lossless.mkv");
    let ffv1 = VideoEncoder::new(Codec::Ffv1, "ffv1", Quality::Archival).unwrap();
    let o = identity(&src, &out, &ffv1);
    assert_eq!((o.frames, o.width, o.height), (60, 320, 240));

    let rgb = |p: &PathBuf, extra: &[&str]| {
        let mut args = vec![
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            p.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        args.extend_from_slice(&[
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb48le",
            "pipe:1",
        ]);
        std::process::Command::new(&common::tools().ffmpeg)
            .args(&args)
            .output()
            .unwrap()
            .stdout
    };
    let card = probe(common::tools(), &src).unwrap();
    let to_rgb = kinolift_media::color::to_rgb_filter(&card.video.color, "rgb48le");
    let source_rgb = rgb(&src, &["-vf", &to_rgb]);
    let output_rgb = rgb(&out, &[]);
    assert_eq!(source_rgb.len(), 60 * 320 * 240 * 6);
    assert!(source_rgb == output_rgb, "RGB differs after the round trip");
    // Matroska stores milliseconds.
    assert_same_timing(&out, &src, MKV_TOLERANCE);
}

#[test]
fn variable_frame_rate_timing_is_kept() {
    let Some(enc) = x265() else {
        return eprintln!("skipped: libx265 not in this FFmpeg");
    };
    let dir = tempfile::tempdir().unwrap();
    let src = common::vfr_mp4(dir.path());
    let out = dir.path().join("vfr-out.mp4");
    let o = identity(&src, &out, &enc);
    assert_eq!(o.frames, 115);
    // MP4 keeps the source time base: every irregular frame time is exact.
    assert_same_timing(&out, &src, 1e-9);

    // Kinolift adds nothing to the loss of the colour conversion and the
    // codec: the result is as faithful to the source as FFmpeg doing the
    // same work in one process. (Not bit-identical to it: Kinolift dithers
    // 16-bit RGB down to 10 bits, which FFmpeg's converter does not.)
    let reference = dir.path().join("vfr-reference.mp4");
    reference_encode(&src, &reference, &enc);
    if let Some(keep) = std::env::var_os("KINOLIFT_KEEP") {
        let keep = PathBuf::from(keep);
        std::fs::copy(&out, keep.join("vfr-out.mp4")).unwrap();
        std::fs::copy(&reference, keep.join("vfr-reference.mp4")).unwrap();
        std::fs::copy(&src, keep.join("vfr-src.mp4")).unwrap();
    }
    let ours = common::psnr(&out, &src);
    let theirs = common::psnr(&reference, &src);
    eprintln!("pipeline {ours:?}\nsingle process {theirs:?}");
    assert!(
        ours.y >= theirs.y - 0.1 && ours.average >= theirs.average - 0.1,
        "less faithful than the single-process reference: {ours:?} vs {theirs:?}"
    );
    // And it is a faithful copy of the source (the chroma planes carry the
    // unavoidable 4:2:0 → RGB → 4:2:0 resampling on a harsh test pattern).
    let tags = common::stream_info(
        &out,
        "v:0",
        "color_space,color_primaries,color_transfer,color_range",
    );
    for expected in [
        "color_space=smpte170m",
        "color_primaries=smpte170m",
        "color_transfer=smpte170m",
        "color_range=tv",
    ] {
        assert!(tags.contains(expected), "missing {expected} in\n{tags}");
    }
    let fidelity = common::psnr(&out, &src);
    assert!(
        fidelity.y > 42.0 && fidelity.u > 32.0 && fidelity.v > 30.0,
        "{fidelity:?}"
    );
}

#[test]
fn rotation_offset_start_and_audio_survive() {
    let Some(enc) = x265() else {
        return eprintln!("skipped: libx265 not in this FFmpeg");
    };
    let dir = tempfile::tempdir().unwrap();
    let src = common::rotated_offset_mov(dir.path());
    let out = dir.path().join("rotated-out.mov");
    identity(&src, &out, &enc);
    // Written upright: portrait pixels, no rotation flag left to apply.
    let info = common::stream_info(&out, "v:0", "width,height,codec_tag_string");
    assert!(
        info.contains("width=180") && info.contains("height=320"),
        "{info}"
    );
    assert!(info.contains("codec_tag_string=hvc1"), "{info}");
    assert!(
        !info.contains("rotation="),
        "a rotation flag would turn it twice:\n{info}"
    );
    // Video still starts half a second after the audio.
    assert_same_timing(&out, &src, 1e-6);
    let (v, a) = (
        common::packet_times(&out, "v"),
        common::packet_times(&out, "a"),
    );
    assert!(
        (v[0] - a[0] - 0.5).abs() < 0.03,
        "video should start 0.5 s after audio: {} vs {}",
        v[0],
        a[0]
    );
}

#[test]
fn subtitles_chapters_and_languages_survive_in_mkv() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::rich_mkv(dir.path());
    let out = dir.path().join("rich-out.mkv");
    let ffv1 = VideoEncoder::new(Codec::Ffv1, "ffv1", Quality::Archival).unwrap();
    identity(&src, &out, &ffv1);
    let streams = common::ffprobe(&[
        "-show_entries",
        "stream=codec_type,codec_name:stream_tags=language:format_tags=title",
        "-show_chapters",
        "-of",
        "default=nw=1",
        out.to_str().unwrap(),
    ]);
    for expected in [
        "codec_name=opus",
        "codec_name=subrip",
        "TAG:language=tur",
        "TAG:language=eng",
        "title=One",
        "title=Two",
        "TAG:title=Kinolift test",
    ] {
        assert!(
            streams.contains(expected),
            "missing {expected} in\n{streams}"
        );
    }
    assert_same_timing(&out, &src, MKV_TOLERANCE);
}

#[test]
fn interlaced_video_is_deinterlaced_at_field_rate() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::interlaced_mpeg2(dir.path());
    let tools = common::tools();
    let card = probe(tools, &src).unwrap();
    let work = tempfile::tempdir().unwrap();
    let scan = analyze::detect_scan(tools, &card, work.path(), 200, None).unwrap();
    assert!(
        matches!(
            scan.scan,
            analyze::ScanType::Interlaced {
                top_field_first: true
            }
        ),
        "{scan:?}"
    );
    let out = dir.path().join("deinterlaced.mkv");
    let ffv1 = VideoEncoder::new(Codec::Ffv1, "ffv1", Quality::Archival).unwrap();
    let o = identity(&src, &out, &ffv1);
    let source_frames = common::packet_times(&src, "v").len();
    assert_eq!(
        o.frames,
        source_frames * 2,
        "field-rate output doubles the frames"
    );
    assert_eq!((o.width, o.height), (720, 480));
    let info = common::stream_info(&out, "v:0", "sample_aspect_ratio,field_order");
    assert!(info.contains("sample_aspect_ratio=8:9"), "{info}");
    assert!(info.contains("field_order=progressive"), "{info}");
}

/// When the video ends: the latest packet end (time plus duration), in
/// seconds.
fn video_end(path: &Path) -> f64 {
    let text = common::ffprobe(&[
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts_time,duration_time",
        "-of",
        "csv=p=0",
        path.to_str().unwrap(),
    ]);
    text.lines()
        .filter_map(|l| {
            let (t, d) = l.trim().trim_end_matches(',').split_once(',')?;
            Some(t.parse::<f64>().ok()? + d.parse::<f64>().ok()?)
        })
        .fold(0.0, f64::max)
}

/// The engine hands the encoder the exact average rate of the timeline.
/// For a long variable-rate phone video its terms run to ten digits, and
/// FFmpeg used to misread it: the last frame then lasted 5.8 s (29.92 fps
/// read as 0.17 fps), or the MP4 muxer gave up on a duration of 143
/// million seconds. The video must end where the source's does.
#[test]
fn long_timeline_averages_do_not_stretch_the_video() {
    let Some(enc) = common::encoder("libx264", Quality::High) else {
        eprintln!("skipped: libx264 not in this FFmpeg");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let d = common::decode_all(&src);
    let end = video_end(&src);
    for (i, (num, den)) in [
        (4_319_910_000_i64, 144_369_283_i64),
        (4_294_967_297, 143_165_577),
    ]
    .into_iter()
    .enumerate()
    {
        for ext in ["mp4", "mkv"] {
            let out = dir.path().join(format!("out-{i}.{ext}"));
            let mut job = common::encode_job(&d, &out, &enc);
            job.frame_rate = Some(kinolift_media::Rational::new(num, den));
            common::encode_all(&d, &job);
            let got = video_end(&out);
            assert!(
                (got - end).abs() <= 1.0 / 30.0 + 0.002,
                "{num}/{den} to {ext}: the video ends at {got:.3} s, the source at {end:.3} s"
            );
        }
    }
}

#[test]
fn refuses_to_overwrite_and_leaves_no_partial_file() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("exists.mkv");
    std::fs::write(&out, b"keep me").unwrap();
    let tools = common::tools();
    let card = probe(tools, &src).unwrap();
    let ffv1 = VideoEncoder::new(Codec::Ffv1, "ffv1", Quality::Archival).unwrap();
    let job = EncodeJob {
        output: out.clone(),
        container: Container::Matroska,
        encoder: ffv1,
        color: OutputColor::for_output(&card.video.color, 240),
        width: 320,
        height: 240,
        time_base: card.video.time_base,
        frame_rate: None,
        sar: card.video.sar,
        streams: encode::plan_streams(&card, Container::Matroska),
        overwrite: false,
        hdr: None,
    };
    let err = Encoder::spawn(tools, &card, &job, 0).expect_err("must refuse");
    assert_eq!(err.code(), "unsupported");
    assert_eq!(std::fs::read(&out).unwrap(), b"keep me");

    // An encoder dropped mid-stream removes its partial file.
    let job = EncodeJob {
        output: dir.path().join("dropped.mkv"),
        ..job
    };
    let mut enc = Encoder::spawn(tools, &card, &job, 0).unwrap();
    enc.write_frame(0, &vec![0u8; 320 * 240 * 6]).unwrap();
    drop(enc);
    let leftovers: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(std::result::Result::ok)
        .filter(|e| e.file_name().to_string_lossy().contains("kinolift-partial"))
        .collect();
    assert!(leftovers.is_empty(), "partial files left: {leftovers:?}");
    assert!(!dir.path().join("dropped.mkv").exists());
}

#[test]
fn hdr10_signalling_and_metadata_survive() {
    let Some(enc) = x265() else {
        return eprintln!("skipped: libx265 not in this FFmpeg");
    };
    let dir = tempfile::tempdir().unwrap();
    let src = common::hdr10_mkv(dir.path());
    let card = probe(common::tools(), &src).unwrap();
    assert!(card.video.color.is_hdr());
    assert!(
        card.video
            .hdr
            .as_ref()
            .is_some_and(|h| h.mastering_display.is_some()),
        "{:?}",
        card.video.hdr
    );
    let out = dir.path().join("hdr-out.mkv");
    identity(&src, &out, &enc);
    let stream = common::stream_info(
        &out,
        "v:0",
        "pix_fmt,color_transfer,color_primaries,color_space,color_range",
    );
    for expected in [
        "pix_fmt=yuv420p10le",
        "color_transfer=smpte2084",
        "color_primaries=bt2020",
        "color_space=bt2020nc",
        "color_range=tv",
    ] {
        assert!(stream.contains(expected), "missing {expected} in\n{stream}");
    }
    let frame = common::ffprobe(&[
        "-select_streams",
        "v:0",
        "-read_intervals",
        "%+#1",
        "-show_entries",
        "frame_side_data_list",
        "-of",
        "default=nw=1",
        out.to_str().unwrap(),
    ]);
    for expected in [
        "max_luminance=10000000/10000",
        "min_luminance=50/10000",
        "red_x=35400/50000",
        "max_content=1000",
        "max_average=400",
    ] {
        assert!(frame.contains(expected), "missing {expected} in\n{frame}");
    }
}
