//! Rotated and mirrored sources (portrait phone video, front cameras) are
//! turned after the conversion to RGB. Turned before, in subsampled YUV,
//! the chroma samples move away from the positions the converter assumes,
//! and every coloured edge fringes by half a pixel or more.

mod common;

use common::decode_all;
use std::path::{Path, PathBuf};

const W: usize = 320;
const H: usize = 180;
const FRAMES: usize = 5;

/// One `rgb48le` frame.
#[derive(PartialEq)]
struct Image {
    w: usize,
    h: usize,
    px: Vec<[u16; 3]>,
}

impl Image {
    fn from_rgb48(bytes: &[u8], w: usize, h: usize) -> Self {
        assert_eq!(bytes.len(), w * h * 6);
        let px = bytes
            .chunks_exact(6)
            .map(|p| {
                [
                    u16::from_le_bytes([p[0], p[1]]),
                    u16::from_le_bytes([p[2], p[3]]),
                    u16::from_le_bytes([p[4], p[5]]),
                ]
            })
            .collect();
        Self { w, h, px }
    }

    fn at(&self, x: usize, y: usize) -> [u16; 3] {
        self.px[y * self.w + x]
    }

    /// The image as displayed after `turn`.
    fn turned(&self, turn: Transform) -> Self {
        let (w, h) = match turn {
            Transform::Clockwise | Transform::CounterClockwise => (self.h, self.w),
            Transform::HalfTurn | Transform::Mirror => (self.w, self.h),
        };
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                px.push(match turn {
                    // The top left shows what was bottom left.
                    Transform::Clockwise => self.at(y, self.h - 1 - x),
                    // The top left shows what was top right.
                    Transform::CounterClockwise => self.at(self.w - 1 - y, x),
                    Transform::HalfTurn => self.at(self.w - 1 - x, self.h - 1 - y),
                    Transform::Mirror => self.at(self.w - 1 - x, y),
                });
            }
        }
        Self { w, h, px }
    }

    /// PSNR against `other`, in dB, over all three channels.
    fn psnr(&self, other: &Self) -> f64 {
        assert_eq!((self.w, self.h), (other.w, other.h));
        let sum: f64 = self
            .px
            .iter()
            .zip(&other.px)
            .flat_map(|(a, b)| a.iter().zip(b))
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum();
        #[allow(clippy::cast_precision_loss, reason = "a small test frame")]
        let mse = sum / (self.px.len() * 3) as f64;
        10.0 * (65_535.0_f64.powi(2) / mse.max(1e-12)).log10()
    }
}

#[derive(Debug, Clone, Copy)]
enum Transform {
    Clockwise,
    CounterClockwise,
    HalfTurn,
    Mirror,
}

/// The RGB master every source is made from: 5 frames of `testsrc2`.
fn master(dir: &Path) -> Vec<Image> {
    let raw = dir.join("master.rgb48");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=size={W}x{H}:rate=25"),
        "-frames:v",
        &FRAMES.to_string(),
        "-pix_fmt",
        "rgb48le",
        "-f",
        "rawvideo",
        raw.to_str().unwrap(),
    ]);
    let bytes = std::fs::read(&raw).unwrap();
    bytes
        .chunks_exact(W * H * 6)
        .map(|f| Image::from_rgb48(f, W, H))
        .collect()
}

/// The master coded losslessly in `pix_fmt` (so the only loss is the
/// chroma subsampling), stored upright. The chroma is sampled where H.264
/// puts it by default and the stream says so (left, BT.709), so the
/// upright decode is as faithful as 4:2:0 or 4:2:2 allows.
fn upright(dir: &Path, pix_fmt: &str) -> PathBuf {
    let out = dir.join(format!("upright-{pix_fmt}.mp4"));
    common::ffmpeg(&[
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
        "-video_size",
        &format!("{W}x{H}"),
        "-framerate",
        "25",
        "-i",
        dir.join("master.rgb48").to_str().unwrap(),
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv:out_chroma_loc=left",
        "-c:v",
        "libx264",
        "-qp",
        "0",
        "-pix_fmt",
        pix_fmt,
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-chroma_sample_location",
        "left",
        out.to_str().unwrap(),
    ]);
    out
}

/// `upright` with a display matrix (`-display_rotation` is
/// counter-clockwise), as phones and front cameras write it.
fn with_display_matrix(upright: &Path, name: &str, display: &[&str]) -> PathBuf {
    let out = upright.with_file_name(name);
    let mut args = display.to_vec();
    args.extend([
        "-i",
        upright.to_str().unwrap(),
        "-c",
        "copy",
        out.to_str().unwrap(),
    ]);
    common::ffmpeg(&args);
    out
}

/// Every frame of a turned source is exactly the upright source's frame
/// turned in RGB, so it is as close to the turned master as the upright
/// one is to the master (the verifier's criterion: within 0.1 dB).
#[test]
fn turned_sources_keep_their_chroma_in_place() {
    if !common::tools().has_encoder("libx264") {
        return eprintln!("skipped: libx264 not in this FFmpeg");
    }
    let dir = tempfile::tempdir().unwrap();
    let master = master(dir.path());
    let cases: [(&str, &[&str], Transform); 6] = [
        (
            "yuv420p",
            &["-display_rotation:v:0", "90"],
            Transform::CounterClockwise,
        ),
        (
            "yuv420p",
            &["-display_rotation:v:0", "-90"],
            Transform::Clockwise,
        ),
        (
            "yuv420p",
            &["-display_rotation:v:0", "180"],
            Transform::HalfTurn,
        ),
        ("yuv420p", &["-display_hflip:v:0"], Transform::Mirror),
        (
            "yuv422p10le",
            &["-display_rotation:v:0", "-90"],
            Transform::Clockwise,
        ),
        ("yuv422p10le", &["-display_hflip:v:0"], Transform::Mirror),
    ];
    for (i, (pix_fmt, display, turn)) in cases.into_iter().enumerate() {
        let plain = upright(dir.path(), pix_fmt);
        let shown = with_display_matrix(&plain, &format!("turned-{i}.mp4"), display);
        let base = decode_all(&plain);
        let turned = decode_all(&shown);
        assert_eq!(turned.frames.len(), FRAMES, "{pix_fmt} {turn:?}");
        let (w, h) = (turned.width as usize, turned.height as usize);
        for (n, truth) in master.iter().enumerate() {
            let upright = Image::from_rgb48(&base.frames[n], W, H);
            let got = Image::from_rgb48(&turned.frames[n], w, h);
            let baseline = upright.psnr(truth);
            let psnr = got.psnr(&truth.turned(turn));
            assert!(
                psnr >= baseline - 0.1,
                "{pix_fmt} {turn:?} frame {n}: {psnr:.2} dB, upright {baseline:.2} dB"
            );
            assert!(
                got == upright.turned(turn),
                "{pix_fmt} {turn:?} frame {n}: not the upright frame turned \
                 ({psnr:.2} dB against the master, upright {baseline:.2} dB)"
            );
        }
    }
}
