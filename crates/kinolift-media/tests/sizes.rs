//! Encoders at the frame sizes upscaling produces: what is chosen for a
//! size must encode frames of that size, instead of failing at the first
//! frame after analysis and model loading.

mod common;

use common::{assert_decodes_cleanly, decode_all, encode_job, encoder};
use kinolift_media::encode::{Encoder, Quality};

/// A 3x upscale of 4K is 75 megapixels; FFV1 refuses its usual 16 slices
/// above about 42 (each slice would exceed its context limit). The encoder
/// picks a slice count FFV1 accepts, and one frame goes through the real
/// pipeline. (About 450 MB per frame; one frame only.)
#[test]
fn ffv1_encodes_frames_beyond_its_sixteen_slice_limit() {
    let dir = tempfile::tempdir().unwrap();
    let d = decode_all(&common::cfr_mp4(dir.path()));
    let enc = encoder("ffv1", Quality::Archival).expect("ffv1 is always built in");
    let (width, height) = (11_520_u32, 6_480_u32);
    let out = dir.path().join("big.mkv");
    let mut job = encode_job(&d, &out, &enc);
    job.width = width;
    job.height = height;
    // Video only: the size is what is under test.
    job.streams.audio.clear();
    let mut encoding = Encoder::spawn(common::tools(), &d.card, &job, d.timeline.pts[0]).unwrap();
    let mut frame = vec![0u8; encoding.frame_bytes()];
    // A diagonal ramp, so every slice has something to code.
    for (i, px) in frame.chunks_exact_mut(6).enumerate() {
        let (x, y) = (i % width as usize, i / width as usize);
        #[allow(clippy::cast_possible_truncation, reason = "wraps on purpose")]
        let v = ((x + y) * 7) as u16;
        for c in px.chunks_exact_mut(2) {
            c.copy_from_slice(&v.to_le_bytes());
        }
    }
    encoding.write_frame(d.timeline.pts[0], &frame).unwrap();
    drop(frame);
    encoding.finish().unwrap();
    let info = common::stream_info(&out, "v:0", "codec_name,width,height");
    assert!(info.contains("codec_name=ffv1"), "{info}");
    assert!(
        info.contains("width=11520") && info.contains("height=6480"),
        "{info}"
    );
    assert_decodes_cleanly(&out);
}

/// Hardware encoders are tried at the real size: on Apple silicon,
/// VideoToolbox H.264 stops at 4096x2304, and a 5K job must not pick it.
/// Whatever this machine's limit, the choice agrees with a real encode at
/// that size.
#[cfg(target_os = "macos")]
#[test]
fn hardware_encoders_are_chosen_for_the_real_frame_size() {
    use kinolift_media::Rational;
    use kinolift_media::encode::{Codec, FrameSize, choose_encoder_at};
    let tools = common::tools();
    if !tools.has_encoder("h264_videotoolbox") {
        return eprintln!("skipped: no h264_videotoolbox in this FFmpeg");
    }
    let hardware_only = |e: &kinolift_media::encode::VideoEncoder| e.is_hardware();
    let size = |width, height| {
        Some(FrameSize {
            width,
            height,
            rate: Some(Rational::new(25, 1)),
        })
    };
    // No VideoToolbox session at all here (a virtual machine): nothing to
    // compare.
    let Ok(small) = choose_encoder_at(
        tools,
        Codec::H264,
        Quality::High,
        &hardware_only,
        size(1280, 720),
    ) else {
        return eprintln!("skipped: VideoToolbox is not available here");
    };
    assert_eq!(small.name, "h264_videotoolbox");
    for (width, height) in [(3840, 2160), (5120, 2880), (7680, 4320)] {
        let encodes = std::process::Command::new(&tools.ffmpeg)
            .args([
                "-hide_banner",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
            ])
            .arg(format!("testsrc2=size={width}x{height}:rate=25"))
            .args([
                "-frames:v",
                "2",
                "-c:v",
                "h264_videotoolbox",
                "-f",
                "null",
                "-",
            ])
            .output()
            .unwrap()
            .status
            .success();
        let chosen = choose_encoder_at(
            tools,
            Codec::H264,
            Quality::High,
            &hardware_only,
            size(width, height),
        );
        assert_eq!(
            chosen.is_ok(),
            encodes,
            "{width}x{height}: chosen {chosen:?}, but a real encode {}",
            if encodes { "works" } else { "fails" }
        );
        if let Err(e) = chosen {
            assert!(e.to_string().contains("h264_videotoolbox"), "{e}");
        }
    }
}
