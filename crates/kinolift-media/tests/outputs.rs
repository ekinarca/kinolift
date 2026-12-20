//! What ends up on disk: a finished video is never lost, leftovers from a
//! crash are replaced and reported, timecodes carry over, odd sizes repeat
//! their edges, and 10-bit gradients do not band.

#![allow(
    clippy::cast_precision_loss,
    reason = "pixel coordinates and counts of a 512x64 test frame"
)]

mod common;

use common::{Decoded, assert_decodes_cleanly, decode_all, encode_all, encode_job, encoder};
use kinolift_media::MediaError;
use kinolift_media::encode::{Encoder, Quality};
use std::path::{Path, PathBuf};

fn x264() -> Option<kinolift_media::encode::VideoEncoder> {
    let e = encoder("libx264", Quality::High);
    if e.is_none() {
        eprintln!("skipped: libx264 not in this FFmpeg");
    }
    e
}

/// Start an encode of `d` into `output` and write every frame, without
/// finishing it.
fn encode_unfinished(d: &Decoded, output: &Path) -> Encoder {
    encode_unfinished_with(d, output, false)
}

/// [`encode_unfinished`], replacing a file at the output with `overwrite`.
fn encode_unfinished_with(d: &Decoded, output: &Path, overwrite: bool) -> Encoder {
    let mut job = encode_job(d, output, &x264().unwrap());
    job.overwrite = overwrite;
    let mut enc = Encoder::spawn(common::tools(), &d.card, &job, d.timeline.pts[0]).unwrap();
    for (i, frame) in d.frames.iter().enumerate() {
        enc.write_frame(d.timeline.pts[i], frame).unwrap();
    }
    enc
}

fn video_frames(path: &Path) -> usize {
    common::exact_times(path, "v").len()
}

#[test]
fn a_folder_at_the_output_path_is_refused_before_encoding() {
    let Some(enc) = x264() else { return };
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let out = dir.path().join("film.mkv");
    std::fs::create_dir(&out).unwrap();
    let mut job = encode_job(&d, &out, &enc);
    for overwrite in [false, true] {
        job.overwrite = overwrite;
        let err = Encoder::spawn(common::tools(), &d.card, &job, d.timeline.pts[0]).unwrap_err();
        assert_eq!(err.code(), "unsupported", "{err}");
        assert!(err.to_string().contains("is a folder"), "{err}");
    }
    assert!(out.is_dir());
}

/// A folder took the output's name while the video was being encoded,
/// and the job may replace files: a folder cannot be replaced by a file,
/// so the finished video stays next to it under a name that says what it
/// is.
#[test]
fn a_finished_video_that_cannot_be_moved_into_place_is_kept() {
    if x264().is_none() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let out = dir.path().join("film.mkv");
    let enc = encode_unfinished_with(&d, &out, true);
    std::fs::create_dir(&out).unwrap();
    let err = enc.finish().unwrap_err();
    assert_eq!(err.code(), "output_kept", "{err}");
    let MediaError::OutputKept { kept, reason } = err else {
        unreachable!()
    };
    assert_eq!(kept, dir.path().join("film.kinolift-unfinished.mkv"));
    assert!(reason.contains("could not be moved to"), "{reason}");
    assert_decodes_cleanly(&kept);
    assert_eq!(video_frames(&kept), d.frames.len());
    assert!(!dir.path().join("film.mkv.kinolift-partial").exists());
    assert!(out.is_dir());
}

/// A file appeared at the output while the video was being encoded, and
/// the job may not replace files: the file is left exactly as it is, and
/// the finished video is kept next to it, complete, under a name that says
/// what it is. So is a folder or a link that appeared there.
#[test]
fn a_file_that_appears_at_the_output_during_the_job_is_never_replaced() {
    if x264().is_none() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let out = dir.path().join("film.mkv");
    let enc = encode_unfinished(&d, &out);
    let theirs = b"someone else's film, saved while the job ran";
    std::fs::write(&out, theirs).unwrap();
    let err = enc.finish().unwrap_err();
    assert_eq!(err.code(), "output_kept", "{err}");
    let message = err.to_string();
    let MediaError::OutputKept { kept, reason } = err else {
        unreachable!()
    };
    assert_eq!(std::fs::read(&out).unwrap(), theirs, "the file was touched");
    assert_eq!(kept, dir.path().join("film.kinolift-unfinished.mkv"));
    assert!(
        reason.contains("appeared at") && reason.contains("Nothing was replaced"),
        "{reason}"
    );
    assert!(
        message.contains("film.kinolift-unfinished.mkv"),
        "{message}"
    );
    assert_decodes_cleanly(&kept);
    assert_eq!(video_frames(&kept), d.frames.len());
    assert!(!dir.path().join("film.mkv.kinolift-partial").exists());

    // A folder, and a link to nowhere (which `exists` does not see).
    let folder = dir.path().join("folder.mkv");
    let enc = encode_unfinished(&d, &folder);
    std::fs::create_dir(&folder).unwrap();
    let err = enc.finish().unwrap_err();
    assert!(matches!(err, MediaError::OutputKept { .. }), "{err}");
    assert!(folder.is_dir());
    #[cfg(unix)]
    {
        let link = dir.path().join("link.mkv");
        let enc = encode_unfinished(&d, &link);
        std::os::unix::fs::symlink(dir.path().join("nowhere.mkv"), &link).unwrap();
        let err = enc.finish().unwrap_err();
        let MediaError::OutputKept { kept, .. } = err else {
            panic!("{err}")
        };
        assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(kept, dir.path().join("link.kinolift-unfinished.mkv"));
    }
}

/// With overwrite, a file at the output is replaced by the finished video.
#[test]
fn with_overwrite_a_file_at_the_output_is_replaced() {
    if x264().is_none() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let out = dir.path().join("film.mkv");
    std::fs::write(&out, b"an older render").unwrap();
    let enc = encode_unfinished_with(&d, &out, true);
    std::fs::write(&out, b"an older render, saved again").unwrap();
    assert_eq!(enc.finish().unwrap(), out);
    assert_decodes_cleanly(&out);
    assert_eq!(video_frames(&out), d.frames.len());
    assert!(!dir.path().join("film.mkv.kinolift-partial").exists());
    assert!(!dir.path().join("film.kinolift-unfinished.mkv").exists());
}

/// Overwrite never replaces the source: a job whose output name came to
/// be a second name of the source file (a hard link) keeps its result
/// under another name, and the source stays intact.
#[cfg(unix)]
#[test]
fn overwrite_never_replaces_the_source() {
    if x264().is_none() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let before = std::fs::read(&src).unwrap();
    let d = decode_all(&src);
    let out = dir.path().join("film.mkv");
    let enc = encode_unfinished_with(&d, &out, true);
    std::fs::hard_link(&src, &out).unwrap();
    let err = enc.finish().unwrap_err();
    let MediaError::OutputKept { kept, reason } = err else {
        panic!("{err}")
    };
    assert!(reason.contains("is the source video itself"), "{reason}");
    assert_eq!(std::fs::read(&src).unwrap(), before);
    assert_eq!(std::fs::read(&out).unwrap(), before);
    assert_eq!(kept, dir.path().join("film.kinolift-unfinished.mkv"));
    assert_decodes_cleanly(&kept);
}

/// The folder became read-only while the video was encoded: nothing can be
/// renamed, so the finished video stays under its unfinished name, and the
/// error says where.
#[cfg(unix)]
#[test]
fn a_finished_video_in_a_folder_that_became_read_only_stays_where_it_is() {
    use std::os::unix::fs::PermissionsExt;
    if x264().is_none() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let folder = dir.path().join("renders");
    std::fs::create_dir(&folder).unwrap();
    let out = folder.join("film.mkv");
    let enc = encode_unfinished(&d, &out);
    let set_mode =
        |mode| std::fs::set_permissions(&folder, std::fs::Permissions::from_mode(mode)).unwrap();
    set_mode(0o555);
    // Permissions do not bind an administrator; nothing to test then.
    if std::fs::File::create(folder.join("probe")).is_ok() {
        set_mode(0o755);
        enc.abort();
        return eprintln!("skipped: running with permissions that ignore read-only folders");
    }
    let result = enc.finish();
    set_mode(0o755);
    let err = result.unwrap_err();
    let MediaError::OutputKept { kept, .. } = &err else {
        panic!("expected output_kept, got {err}")
    };
    assert_eq!(kept, &folder.join("film.mkv.kinolift-partial"));
    assert!(
        err.to_string().contains("film.mkv.kinolift-partial"),
        "{err}"
    );
    assert_decodes_cleanly(kept);
    assert_eq!(video_frames(kept), d.frames.len());
    assert!(!out.exists());
}

#[test]
fn a_leftover_unfinished_file_is_replaced_and_reported() {
    let Some(enc) = x264() else { return };
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let out = dir.path().join("film.mkv");
    let partial = dir.path().join("film.mkv.kinolift-partial");
    std::fs::write(&partial, b"left behind by a crash").unwrap();
    let notes = encode_all(&d, &encode_job(&d, &out, &enc));
    let note = notes
        .iter()
        .find(|n| n.code == "stale_partial_replaced")
        .expect("the leftover is reported");
    assert!(
        note.message.contains("film.mkv.kinolift-partial"),
        "{note:?}"
    );
    assert!(!partial.exists());
    assert_decodes_cleanly(&out);
    assert_eq!(video_frames(&out), d.frames.len());
}

/// A source with a start timecode, as cameras and editors write it.
fn timecoded_mov(dir: &Path) -> PathBuf {
    let out = common::fixture(dir, "timecode.mov");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=25:duration=1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-timecode",
        "01:02:03:04",
        out.to_str().unwrap(),
    ]);
    out
}

#[test]
fn the_start_timecode_is_carried_into_every_container() {
    let Some(enc) = x264() else { return };
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&timecoded_mov(dir.path()));
    for ext in ["mov", "mp4", "mkv"] {
        let out = dir.path().join(format!("out.{ext}"));
        let notes = encode_all(&d, &encode_job(&d, &out, &enc));
        assert!(
            notes.iter().any(|n| n.code == "timecode_kept"),
            "{ext}: {notes:?}"
        );
        let tags = common::stream_tags(&out);
        assert!(
            tags.iter()
                .any(|(_, k, v)| k == "timecode" && v == "01:02:03:04"),
            "{ext}: {tags:?}"
        );
        assert_decodes_cleanly(&out);
    }
}

/// A job that deinterlaces 25i to 50 frames per second counts twice as
/// many frames in a second: the timecode's frame number doubles. MXF keeps
/// the timecode on the file, not on a stream, and the file's own tags are
/// copied to the output; the MOV muxer prefers that file-level timecode
/// over the video's. Every timecode in the output, wherever the container
/// keeps it, must be the doubled one.
#[test]
fn a_file_level_timecode_is_converted_everywhere() {
    let Some(enc) = x264() else { return };
    let dir = tempfile::tempdir().unwrap();
    let field_rate = kinolift_media::analyze::Deinterlace {
        field_rate: true,
        parity: kinolift_media::analyze::Parity::Tff,
        only_flagged: false,
        inverse_telecine: false,
    };
    let d = common::decode_all_deinterlaced(&common::timecoded_mxf(dir.path()), field_rate);
    for ext in ["mov", "mp4", "mkv"] {
        let out = dir.path().join(format!("field-rate.{ext}"));
        let mut job = encode_job(&d, &out, &enc);
        job.frame_rate = Some(kinolift_media::Rational::new(50, 1));
        let notes = encode_all(&d, &job);
        assert!(
            notes.iter().any(|n| n.code == "timecode_kept"),
            "{ext}: {notes:?}"
        );
        let timecodes = common::timecodes(&out);
        assert!(!timecodes.is_empty(), "{ext}: no timecode");
        assert!(
            timecodes.iter().all(|tc| tc == "10:00:00:24"),
            "{ext}: {timecodes:?}"
        );
        assert_decodes_cleanly(&out);
    }
}

/// 0.4 s of 25 fps video with PCM audio in Matroska, with the start
/// timecode 10:00:00:12 tagged on both streams (as a MOV source whose
/// audio track also refers to its timecode track reads).
fn timecoded_tracks_mkv(dir: &Path) -> PathBuf {
    let out = common::fixture(dir, "tc-tracks.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x96:rate=25:duration=0.4",
        "-f",
        "lavfi",
        "-i",
        "sine=f=440:r=48000:d=0.4",
        "-c:v",
        "ffv1",
        "-c:a",
        "pcm_s16le",
        "-metadata:s:v:0",
        "timecode=10:00:00:12",
        "-metadata:s:a:0",
        "timecode=10:00:00:12",
        out.to_str().unwrap(),
    ]);
    out
}

/// A frame rate the source's timecode cannot be converted to drops it, and
/// then no timecode at all may reach the output: not the file's own, and
/// not one on a copied audio stream.
#[test]
fn a_dropped_timecode_leaves_none_behind() {
    let Some(enc) = x264() else { return };
    let dir = tempfile::tempdir().unwrap();
    for src in [
        common::timecoded_mxf(dir.path()),
        timecoded_tracks_mkv(dir.path()),
    ] {
        let d = decode_all(&src);
        for ext in ["mov", "mp4", "mkv"] {
            let out = dir.path().join(format!("retimed.{ext}"));
            let mut job = encode_job(&d, &out, &enc);
            job.frame_rate = Some(kinolift_media::Rational::new(24, 1));
            job.overwrite = true;
            let notes = encode_all(&d, &job);
            assert!(
                notes.iter().any(|n| n.code == "timecode_dropped"),
                "{ext}: {notes:?}"
            );
            let timecodes = common::timecodes(&out);
            assert!(timecodes.is_empty(), "{src:?} to {ext}: {timecodes:?}");
            assert_decodes_cleanly(&out);
        }
    }
}

/// A uniformly bright source of an odd size, which 4:2:0 cannot code.
fn odd_white(dir: &Path) -> PathBuf {
    let out = common::fixture(dir, "odd.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "color=c=white:size=321x241:rate=25:duration=0.2",
        "-c:v",
        "ffv1",
        "-pix_fmt",
        "bgr0",
        out.to_str().unwrap(),
    ]);
    out
}

/// The added column and row repeat the picture's edge instead of being
/// black, which would show as a dark line on every player that does not
/// crop.
#[test]
fn odd_sizes_repeat_the_edge_instead_of_adding_black() {
    let Some(enc) = x264() else { return };
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&odd_white(dir.path()));
    assert_eq!((d.width, d.height), (321, 241));
    let out = dir.path().join("out.mkv");
    let notes = encode_all(&d, &encode_job(&d, &out, &enc));
    assert!(
        notes.iter().any(|n| n.code == "size_rounded_up"),
        "{notes:?}"
    );
    let size = common::stream_info(&out, "v:0", "width,height");
    assert!(size.contains("322") && size.contains("242"), "{size}");
    for luma in common::first_plane_u16(&out, "gray16le", 322, 242) {
        let at = |x: usize, y: usize| luma[y * 322 + x];
        let interior = at(160, 120);
        assert!(interior > 60_000, "the source is white: {interior}");
        for y in 0..242 {
            assert!(at(321, y).abs_diff(interior) < 1500, "column 321, row {y}");
        }
        for x in 0..322 {
            assert!(at(x, 241).abs_diff(interior) < 1500, "row 241, column {x}");
        }
    }
}

/// Width and height of the grey ramp.
const RAMP: (usize, usize) = (512, 64);

/// Level of the ramp at column `x` in 16-bit RGB: 20000 to 24000, about 54
/// ten-bit codes over 512 columns.
fn ramp_level(x: usize) -> f64 {
    20_000.0 + 4_000.0 * x as f64 / (RAMP.0 - 1) as f64
}

/// The ten-bit luma code the ramp should have at column `x`. Grey has the
/// same Y' in every matrix, and swscale puts white at 255·256 = 65280 in
/// 16-bit RGB in both directions, so the level is 64 + 876·v/65280.
fn ramp_code(x: usize) -> f64 {
    64.0 + 876.0 * ramp_level(x) / 65_280.0
}

/// A smooth 16-bit grey ramp, the same on every row and in R, G and B, as
/// a decoded source of ten frames of the same picture, as in a still shot.
fn grey_ramp(dir: &Path) -> Decoded {
    let (w, h) = RAMP;
    let src = common::fixture(dir, "grey.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("color=c=gray:size={w}x{h}:rate=25:duration=0.4"),
        "-c:v",
        "ffv1",
        src.to_str().unwrap(),
    ]);
    let mut d = decode_all(&src);
    let mut frame = Vec::with_capacity(w * h * 6);
    for _ in 0..h {
        for x in 0..w {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a ramp level within the u16 range"
            )]
            let v = ramp_level(x).round() as u16;
            for _ in 0..3 {
                frame.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    for f in &mut d.frames {
        f.clone_from(&frame);
    }
    d
}

/// The three planes of every frame of `path`, decoded to its own 10-bit
/// format `pix_fmt` (4:2:0 or 4:2:2).
fn planes(path: &Path, pix_fmt: &str) -> Vec<[Vec<u16>; 3]> {
    let (w, h) = RAMP;
    let chroma = (w / 2) * if pix_fmt.contains("420") { h / 2 } else { h };
    let out = std::process::Command::new(&common::tools().ffmpeg)
        .args(["-hide_banner", "-nostdin", "-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let samples: Vec<u16> = out
        .stdout
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    samples
        .chunks_exact(w * h + 2 * chroma)
        .map(|f| {
            let (y, c) = f.split_at(w * h);
            let (cb, cr) = c.split_at(chroma);
            [y.to_vec(), cb.to_vec(), cr.to_vec()]
        })
        .collect()
}

/// How far a frame's luma is from the ramp.
#[derive(Debug)]
struct Banding {
    /// RMS over the columns of each column's mean error, in codes: the
    /// sawtooth that rounding leaves, the bands.
    columns: f64,
    /// The same after averaging eight neighbouring columns, which takes
    /// the pattern's own texture out and leaves the error a viewer sees.
    smoothed: f64,
    /// Mean error, in codes.
    bias: f64,
    /// Columns whose rows hold more than one code.
    mixed: usize,
}

impl Banding {
    fn of_errors(errors: &[f64], mixed: usize) -> Self {
        let rms = |v: &[f64]| (v.iter().map(|e| e * e).sum::<f64>() / v.len() as f64).sqrt();
        let smoothed: Vec<f64> = errors
            .windows(8)
            .map(|w| w.iter().sum::<f64>() / 8.0)
            .collect();
        Self {
            columns: rms(errors),
            smoothed: rms(&smoothed),
            bias: errors.iter().sum::<f64>() / errors.len() as f64,
            mixed,
        }
    }

    fn of_luma(luma: &[u16]) -> Self {
        let (w, h) = RAMP;
        let errors: Vec<f64> = (0..w)
            .map(|x| {
                (0..h).map(|y| f64::from(luma[y * w + x])).sum::<f64>() / h as f64 - ramp_code(x)
            })
            .collect();
        let mixed = (0..w)
            .filter(|&x| (1..h).any(|y| luma[y * w + x] != luma[x]))
            .count();
        Self::of_errors(&errors, mixed)
    }

    /// What plain rounding of every pixel gives.
    fn of_rounding() -> Self {
        let errors: Vec<f64> = (0..RAMP.0)
            .map(|x| ramp_code(x).round() - ramp_code(x))
            .collect();
        Self::of_errors(&errors, 0)
    }
}

/// The ramp encoded by Kinolift into `out` with `encoder`.
fn encode_ramp(d: &Decoded, out: &Path, encoder: &kinolift_media::encode::VideoEncoder) {
    let job = encode_job(d, out, encoder);
    assert_eq!(job.color.range, kinolift_media::color::Range::Limited);
    encode_all(d, &job);
}

/// What the encoder receives, captured losslessly: the 16-bit ramp turned
/// into 10-bit YUV with Kinolift's dither. Rounding every pixel would
/// turn it into flat bands with a sawtooth error; the dithered columns
/// follow the ramp, its level does not move, chroma gets no noise, and the
/// same frames always give the same picture.
#[test]
fn ten_bit_gradients_do_not_band() {
    let Some(mut lossless) = encoder("ffv1", Quality::Archival) else {
        return eprintln!("skipped: ffv1 not in this FFmpeg");
    };
    lossless.pix_fmt = "yuv422p10le".into();
    lossless.rgb = false;
    assert!(lossless.dithers());
    let dir = tempfile::tempdir().unwrap();
    let d = grey_ramp(dir.path());
    let rounding = Banding::of_rounding();
    assert!(
        rounding.columns > 0.28 && rounding.smoothed > 0.04,
        "{rounding:?}"
    );
    let mut pictures = Vec::new();
    for run in ["a", "b"] {
        let out = dir.path().join(format!("ramp-{run}.mkv"));
        encode_ramp(&d, &out, &lossless);
        pictures.push(planes(&out, "yuv422p10le"));
    }
    assert_eq!(
        pictures[0], pictures[1],
        "the same frames coded differently"
    );
    assert_eq!(pictures[0].len(), d.frames.len());
    for [luma, cb, cr] in &pictures[0] {
        let b = Banding::of_luma(luma);
        eprintln!("dithered: {b:?}; rounded: {rounding:?}");
        assert!(b.columns < rounding.columns * 0.6, "banding: {b:?}");
        assert!(b.smoothed < rounding.smoothed * 0.5, "banding: {b:?}");
        assert!(b.bias.abs() < 0.01, "the dither moves the level: {b:?}");
        assert!(b.mixed > RAMP.0 * 3 / 5, "too few columns dithered: {b:?}");
        assert!(
            cb.iter().chain(cr).all(|&c| c == 512),
            "grey got chroma noise"
        );
    }
}

/// The ramp coded by FFmpeg alone, with the conversion and encoder settings
/// Kinolift uses but rounded instead of dithered: what the encoder made of
/// the ramp before Kinolift dithered it.
fn encode_ramp_rounded(d: &Decoded, out: &Path, enc: &kinolift_media::encode::VideoEncoder) {
    let job = encode_job(d, out, enc);
    let raw = out.with_extension("rgb48");
    std::fs::write(&raw, d.frames.concat()).unwrap();
    let sized = enc.sized_for(job.width, job.height, job.frame_rate);
    let chain = format!(
        "{},{}",
        job.color.from_rgb_filter(&enc.pix_fmt),
        job.color.setparams_filter()
    );
    let size = format!("{}x{}", RAMP.0, RAMP.1);
    let mut args: Vec<String> = [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
        "-s",
        &size,
        "-framerate",
        "25",
        "-i",
    ]
    .iter()
    .map(ToString::to_string)
    .collect();
    args.push(raw.to_str().unwrap().to_string());
    args.extend([
        "-vf".to_string(),
        chain,
        "-c:v".to_string(),
        sized.name.clone(),
    ]);
    args.extend(sized.args.iter().cloned());
    args.extend(["-pix_fmt".to_string(), sized.pix_fmt.clone()]);
    args.extend(job.color.tag_args());
    args.push(out.to_str().unwrap().to_string());
    common::ffmpeg(&args.iter().map(String::as_str).collect::<Vec<_>>());
}

/// x265 and ProRes HQ keep enough of the pattern to break up the bands
/// they would otherwise code: Kinolift's output has clearly less column
/// error than the same encoder given the rounded ramp, on every frame.
/// ProRes Standard and SVT-AV1 remove the pattern, so they are not
/// dithered.
#[test]
fn delivery_and_master_codecs_keep_the_dither() {
    let dir = tempfile::tempdir().unwrap();
    let d = grey_ramp(dir.path());
    for (name, quality, ext) in [
        ("libx265", Quality::High, "mkv"),
        ("prores_ks", Quality::High, "mov"),
    ] {
        let Some(enc) = encoder(name, quality) else {
            eprintln!("skipped: {name} not in this FFmpeg");
            continue;
        };
        assert!(enc.dithers(), "{name}");
        let dithered = dir.path().join(format!("dithered-{name}.{ext}"));
        let rounded = dir.path().join(format!("rounded-{name}.{ext}"));
        encode_ramp(&d, &dithered, &enc);
        encode_ramp_rounded(&d, &rounded, &enc);
        let (a, b) = (
            planes(&dithered, &enc.pix_fmt),
            planes(&rounded, &enc.pix_fmt),
        );
        assert_eq!((a.len(), b.len()), (10, 10), "{name}");
        for ([on, ..], [off, ..]) in a.iter().zip(&b) {
            let (on, off) = (Banding::of_luma(on), Banding::of_luma(off));
            eprintln!("{name}: dithered {on:?}; rounded {off:?}");
            assert!(on.columns < off.columns * 0.85, "{name} bands: {on:?}");
            assert!(
                on.mixed > off.mixed + RAMP.0 / 4,
                "{name} lost the dither: {on:?}"
            );
            assert!(on.bias.abs() < 0.1, "{name} moves the level: {on:?}");
        }
    }
    for (name, quality) in [
        ("prores_ks", Quality::Compact),
        ("libsvtav1", Quality::High),
    ] {
        if let Some(enc) = encoder(name, quality) {
            assert!(!enc.dithers(), "{name} {quality:?}");
        }
    }
}
