//! Choosing the video encoder for the job's frame size, with an FFmpeg
//! that lists encoders this machine may lack: their test encodes are
//! faked, so what is tested is the choice.

#![cfg(unix)]

#[path = "../../kinolift-media/tests/common/mod.rs"]
mod common;

use kinolift_engine::select::select;
use kinolift_media::ProbeCard;
use kinolift_media::encode::{Codec, Container, FrameSize, Quality};
use kinolift_media::probe::{Rational, probe};
use kinolift_proto::Severity;
use std::path::Path;

/// A small 8-bit SDR source's card.
fn card(dir: &Path) -> ProbeCard {
    let src = dir.join("src.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x48:rate=25:duration=0.2",
        "-c:v",
        "ffv1",
        src.to_str().unwrap(),
    ]);
    probe(common::tools(), &src).unwrap()
}

fn size(width: u32, height: u32) -> FrameSize {
    FrameSize {
        width,
        height,
        rate: Some(Rational::new(25, 1)),
    }
}

/// SVT-AV1 codes at most 8704 rows: taller frames go to the next AV1
/// encoder, and the compromises say why. Within its limits it is chosen.
#[test]
fn an_encoder_that_cannot_take_the_frames_is_passed_over() {
    let dir = tempfile::tempdir().unwrap();
    let tools = common::tools_listing(
        dir.path(),
        &["libsvtav1", "av1_nvenc"],
        "  *libsvtav1*|*av1_nvenc*) exit 0 ;;\n",
    );
    let card = card(dir.path());
    let pick = |frames| {
        select(
            &tools,
            &card,
            Container::Matroska,
            Some(Codec::Av1),
            None,
            Quality::High,
            Some(frames),
        )
        .unwrap()
    };

    let (enc, findings) = pick(size(1920, 9000));
    assert_eq!(enc.name, "av1_nvenc", "{findings:?}");
    let passed: Vec<_> = findings
        .iter()
        .filter(|f| f.code == "encoder_passed_over")
        .collect();
    assert_eq!(passed.len(), 1, "{findings:?}");
    assert_eq!(passed[0].severity, Severity::Notice);
    assert_eq!(
        passed[0].message,
        "av1_nvenc encodes the video instead of libsvtav1: \
         libsvtav1 encodes at most 16384×8704; these frames are 1920×9000."
    );

    let (enc, findings) = pick(size(1920, 8704));
    assert_eq!(enc.name, "libsvtav1", "{findings:?}");
    assert!(
        findings.iter().all(|f| f.code != "encoder_passed_over"),
        "{findings:?}"
    );
}

/// An encoder the user named that cannot take the frames is refused, with
/// the reason, instead of failing at the first frame.
#[test]
fn a_named_encoder_that_cannot_take_the_frames_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let tools = common::tools_listing(dir.path(), &["libsvtav1"], "  *libsvtav1*) exit 0 ;;\n");
    let card = card(dir.path());
    let err = select(
        &tools,
        &card,
        Container::Matroska,
        None,
        Some("libsvtav1"),
        Quality::High,
        Some(size(1920, 9000)),
    )
    .unwrap_err();
    assert_eq!(err.code(), "no_encoder", "{err}");
    assert_eq!(
        err.to_string(),
        "libsvtav1 encodes at most 16384×8704; these frames are 1920×9000"
    );
}

/// A `VideoToolbox` build without constant quality ("qscale not available
/// for encoder", every Mac without Apple Silicon) is used at a bit rate
/// for the frames rather than refused.
#[test]
fn videotoolbox_without_constant_quality_is_used_at_a_bit_rate() {
    let dir = tempfile::tempdir().unwrap();
    let tools = common::tools_listing(
        dir.path(),
        &["h264_videotoolbox"],
        "  *h264_videotoolbox*-q:v*) echo 'qscale not available for encoder. Use -b:v bitrate instead.' >&2; exit 1 ;;\n  \
         *h264_videotoolbox*) exit 0 ;;\n",
    );
    let card = card(dir.path());
    let (enc, findings) = select(
        &tools,
        &card,
        Container::Mp4,
        None,
        Some("h264_videotoolbox"),
        Quality::High,
        Some(size(1280, 720)),
    )
    .unwrap();
    assert!(enc.bitrate_mode, "{enc:?} {findings:?}");
    assert!(!enc.args.iter().any(|a| a == "-q:v"), "{enc:?}");
}

/// FFmpeg builds list VAAPI encoders whether or not the machine has a
/// VAAPI device, and Kinolift does not drive them yet. Named, one is
/// refused as an encoder that cannot be used here (`no_encoder`, with the
/// H.264 encoders that can), not as a broken job; left to Kinolift, it is
/// never tried.
#[test]
fn an_encoder_kinolift_does_not_drive_is_refused_as_unusable() {
    let dir = tempfile::tempdir().unwrap();
    let tools = common::tools_listing(dir.path(), &["h264_vaapi"], "");
    let card = card(dir.path());
    let err = select(
        &tools,
        &card,
        Container::Matroska,
        None,
        Some("h264_vaapi"),
        Quality::High,
        Some(size(64, 48)),
    )
    .unwrap_err();
    assert_eq!(err.code(), "no_encoder", "{err}");
    let message = err.to_string();
    assert!(
        message.starts_with("Kinolift does not drive h264_vaapi yet. "),
        "{message}"
    );
    assert!(!message.contains("h264_vaapi,"), "{message}");

    let (enc, findings) = select(
        &tools,
        &card,
        Container::Matroska,
        Some(Codec::H264),
        None,
        Quality::High,
        Some(size(64, 48)),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_ne!(enc.name, "h264_vaapi");
    assert!(
        findings.iter().all(|f| !f.message.contains("vaapi")),
        "{findings:?}"
    );
}
