//! The NUT transport against real FFmpeg, in both directions.

mod common;

use kinolift_media::Rational;
use kinolift_media::nut::{FOURCC_RGB48LE, NutReader, NutWriter, RawVideoStream};
use std::io::Read;
use std::process::{Command, Stdio};

fn gradient(w: u32, h: u32, seed: u16) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 6) as usize);
    for y in 0..h {
        for x in 0..w {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "test patterns wrap on purpose"
            )]
            let px = [
                (x * 997 + u32::from(seed) * 31) as u16,
                (y * 1499 + u32::from(seed) * 7) as u16,
                ((x ^ y) * 263 + u32::from(seed)) as u16,
            ];
            for c in px {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    out
}

/// Pipe `bytes` into `program args...` and return (stdout, stderr).
fn pipe_through(program: &std::path::Path, args: &[&str], bytes: &[u8]) -> (Vec<u8>, String) {
    use std::io::Write;
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let input = bytes.to_vec();
    let feeder = std::thread::spawn(move || {
        // The reader may stop early (ffprobe); a broken pipe is fine then.
        let _ = stdin.write_all(&input);
    });
    let out = child.wait_with_output().unwrap();
    feeder.join().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    (
        out.stdout,
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn ffmpeg_reads_what_we_write() {
    let (w, h) = (64, 36);
    let stream = RawVideoStream {
        fourcc: FOURCC_RGB48LE,
        width: w,
        height: h,
        frame_bytes: (w * h * 6) as usize,
        time_base: Rational::new(1, 15360),
        sar: Some(Rational::new(4, 3)),
        frame_rate: Some(Rational::new(30, 1)),
    };
    // Irregular timestamps, including a long gap.
    let pts: Vec<i64> = vec![
        0, 512, 1024, 2048, 2560, 3072, 4096, 100_000, 100_512, 101_024,
    ];
    #[allow(clippy::cast_possible_truncation, reason = "small test values")]
    let frames: Vec<Vec<u8>> = (0..pts.len()).map(|i| gradient(w, h, i as u16)).collect();
    let mut writer = NutWriter::new(Vec::new(), stream).unwrap();
    for (p, f) in pts.iter().zip(&frames) {
        writer.write_frame(*p, f).unwrap();
    }
    let nut = writer.finish().unwrap();

    // ffprobe, reading a pipe exactly as the encoder will, sees our stream,
    // our timestamps and our aspect ratio.
    let tools = common::tools();
    let (info, _) = pipe_through(
        &tools.ffprobe,
        &[
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "nut",
            "-i",
            "pipe:0",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,sample_aspect_ratio,time_base,r_frame_rate:packet=pts",
            "-of",
            "default=nw=1",
        ],
        &nut,
    );
    let info = String::from_utf8(info).unwrap();
    for expected in [
        "codec_name=rawvideo",
        "pix_fmt=rgb48le",
        "width=64",
        "height=36",
        "sample_aspect_ratio=4:3",
        "time_base=1/15360",
        "r_frame_rate=30/1",
    ] {
        assert!(info.contains(expected), "missing {expected} in\n{info}");
    }
    let probed: Vec<i64> = info
        .lines()
        .filter_map(|l| l.strip_prefix("pts="))
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(probed, pts);

    // ffmpeg decodes exactly our pixels, frame for frame, without a word.
    let (pixels, stderr) = pipe_through(
        &tools.ffmpeg,
        &[
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "warning",
            "-f",
            "nut",
            "-i",
            "pipe:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb48le",
            "pipe:1",
        ],
        &nut,
    );
    assert!(stderr.is_empty(), "ffmpeg complained: {stderr}");
    assert_eq!(pixels, frames.concat());
}

#[test]
fn we_read_what_ffmpeg_writes() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::vfr_mp4(dir.path());
    let expected = common::video_packet_pts(&src);
    assert_eq!(expected.len(), 115);

    let mut child = Command::new(&common::tools().ffmpeg)
        .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-i"])
        .arg(&src)
        .args([
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-enc_time_base",
            "demux",
            "-c:v",
            "rawvideo",
            "-pix_fmt",
            "rgb48le",
            "-f",
            "nut",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = NutReader::new(std::io::BufReader::with_capacity(1 << 20, stdout)).unwrap();
    let (_, video) = reader.video().unwrap();
    assert_eq!((video.width, video.height), (320, 240));
    assert_eq!(video.fourcc, FOURCC_RGB48LE.to_vec());
    // FFmpeg's muxer may pick a finer time base than the source's; it only
    // ever divides it, so converting back is exact.
    let tb = video.time_base;
    let src_tb = Rational::new(1, 15360);
    let mut buf = Vec::new();
    let mut got = Vec::new();
    while let Some(meta) = reader.read_frame(&mut buf).unwrap() {
        assert_eq!(buf.len(), 320 * 240 * 6);
        let num = i128::from(meta.pts) * i128::from(tb.num) * i128::from(src_tb.den);
        let den = i128::from(tb.den) * i128::from(src_tb.num);
        assert_eq!(
            num % den,
            0,
            "timestamp {} is not exact in 1/15360",
            meta.pts
        );
        got.push(i64::try_from(num / den).unwrap());
    }
    let mut stderr = String::new();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr)
        .unwrap();
    assert!(child.wait().unwrap().success(), "{stderr}");
    assert_eq!(got, expected);
}

/// The exact average rate of a long variable-rate phone video has
/// ten-digit terms. FFmpeg reads the rate with a 32-bit `%d/%d`, so such a
/// rate used to wrap (29.92 fps became 0.17 fps, or 1/143165577 fps). What
/// FFmpeg reads now is the rate itself, to within a part in 10^12.
#[test]
fn long_variable_rate_averages_read_back_as_sent() {
    let tools = common::tools();
    for (num, den) in [(4_319_910_000, 144_369_283), (4_294_967_297, 143_165_577)] {
        let stream = RawVideoStream {
            fourcc: FOURCC_RGB48LE,
            width: 4,
            height: 4,
            frame_bytes: 4 * 4 * 6,
            time_base: Rational::new(1, 90_000),
            sar: None,
            frame_rate: Some(Rational::new(num, den)),
        };
        let mut writer = NutWriter::new(Vec::new(), stream).unwrap();
        for (i, pts) in [0, 3003, 6006, 9009].into_iter().enumerate() {
            #[allow(clippy::cast_possible_truncation, reason = "small test values")]
            writer.write_frame(pts, &gradient(4, 4, i as u16)).unwrap();
        }
        let nut = writer.finish().unwrap();
        let (info, _) = pipe_through(
            &tools.ffprobe,
            &[
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "nut",
                "-i",
                "pipe:0",
                "-show_entries",
                "stream=r_frame_rate",
                "-of",
                "csv=p=0",
            ],
            &nut,
        );
        let info = String::from_utf8(info).unwrap();
        let (n, d) = info.trim().split_once('/').expect("a fraction");
        let (n, d): (f64, f64) = (n.parse().unwrap(), d.parse().unwrap());
        #[allow(clippy::cast_precision_loss, reason = "small test values")]
        let exact = num as f64 / den as f64;
        assert!(
            ((n / d) - exact).abs() < 1e-12 * exact,
            "{num}/{den} was read as {}",
            info.trim()
        );
    }
}
