//! Shared helpers for tests that drive real FFmpeg processes.
//!
//! Fixtures are generated on the fly with lavfi sources, so the repository
//! carries no media files and every test documents exactly what it feeds in.

#![allow(
    dead_code,
    reason = "each test binary that includes these helpers uses only some of them"
)]

use kinolift_media::{FfmpegTools, LocateOptions};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// The FFmpeg used by every test. Fails loudly when missing: Kinolift
/// cannot be tested without it.
pub fn tools() -> &'static FfmpegTools {
    static TOOLS: OnceLock<FfmpegTools> = OnceLock::new();
    TOOLS.get_or_init(|| {
        FfmpegTools::locate(&LocateOptions::standard())
            .expect("FFmpeg 7.1+ is required to run these tests (set KINOLIFT_FFMPEG_DIR)")
    })
}

/// Whether `encoder` is held here to giving the same bytes for the same
/// frames, so that a test may compare its files byte for byte. On Windows,
/// two libx264 encodes of the same frames by Kinolift's test jobs have been
/// seen to differ (FFmpeg alone, run by hand on the same machine, does not:
/// the cause is not known yet), so there the tests that compare bytes use
/// FFV1, and libx264 is not promised the same bytes.
pub fn byte_exact(encoder: &str) -> bool {
    !(cfg!(windows) && encoder == "libx264")
}

/// libx264 where it is in this FFmpeg and [`byte_exact`], else FFV1: the
/// encoder for a test that compares a resumed job's bytes.
pub fn byte_exact_lossy_or_ffv1() -> &'static str {
    if tools().has_encoder("libx264") && byte_exact("libx264") {
        "libx264"
    } else {
        "ffv1"
    }
}

/// An `ffmpeg` in `dir` that runs the real one, except that its encoder
/// list also names `extra` (encoders this build may lack), and that runs
/// that match a `case` arm of `arms` (lines such as
/// `  *av1_nvenc*) exit 0 ;;`) do what the arm says instead. Returns the
/// tools with it; for testing choices that depend on the encoders present.
#[cfg(unix)]
pub fn tools_listing(dir: &Path, extra: &[&str], arms: &str) -> FfmpegTools {
    let real = tools();
    let quoted = real.ffmpeg.to_string_lossy().replace('\'', r"'\''");
    let listed: Vec<String> = extra
        .iter()
        .map(|name| format!(" V....D {name:<22} test listing\\n"))
        .collect();
    let listed = listed.concat();
    let script = dir.join("ffmpeg");
    write_script(
        &script,
        &format!(
            "#!/bin/sh\ncase \"$*\" in\n  *-encoders*) '{quoted}' \"$@\" || exit $?; printf '{listed}'; exit 0 ;;\n{arms}esac\nexec '{quoted}' \"$@\"\n"
        ),
    );
    FfmpegTools::from_paths(script, real.ffprobe.clone()).unwrap()
}

/// Write the executable script `text` at `path`, through a child process.
///
/// A test that writes the file itself races the other tests, which run on
/// threads of the same process: a child process one of them starts while
/// the file is open for writing inherits that descriptor until it runs its
/// own program, and Linux refuses to run a file that any process holds
/// open for writing ("Text file busy"). A file written by a child process
/// is open in that process only.
#[cfg(unix)]
pub fn write_script(path: &Path, text: &str) {
    use std::io::Write as _;
    let mut child = Command::new("/bin/sh")
        .args(["-c", "cat > \"$1\" && chmod 755 \"$1\"", "sh"])
        .arg(path)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .expect("sh runs");
    let mut input = child.stdin.take().expect("a pipe to sh");
    input
        .write_all(text.as_bytes())
        .expect("sh reads the script");
    drop(input);
    let status = child.wait().expect("sh ends");
    assert!(status.success(), "cannot write {}", path.display());
}

/// Run ffmpeg with `args` and panic with its stderr on failure.
pub fn ffmpeg(args: &[&str]) {
    let out = Command::new(&tools().ffmpeg)
        .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-y"])
        .args(args)
        .output()
        .expect("ffmpeg runs");
    assert!(
        out.status.success(),
        "ffmpeg {args:?} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Run ffprobe with `args` and return stdout.
pub fn ffprobe(args: &[&str]) -> String {
    let out = Command::new(&tools().ffprobe)
        .args(["-hide_banner", "-loglevel", "error"])
        .args(args)
        .output()
        .expect("ffprobe runs");
    assert!(
        out.status.success(),
        "ffprobe {args:?} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    // Windows builds end their lines with CRLF; the tests compare text
    // written with LF.
    String::from_utf8(out.stdout)
        .expect("utf-8")
        .replace("\r\n", "\n")
}

/// How two files that should hold the same bytes differ, for an assertion's
/// message: their sizes and first differing byte, the first video packet
/// whose data differs, whether the decoded pictures differ too, and the
/// x264 settings each records (which name its thread counts).
pub fn byte_difference(a: &Path, b: &Path) -> String {
    let (x, y) = (std::fs::read(a).unwrap(), std::fs::read(b).unwrap());
    let first = x
        .iter()
        .zip(&y)
        .position(|(p, q)| p != q)
        .unwrap_or(x.len().min(y.len()));
    let packets = |p: &Path| -> Vec<String> {
        ffprobe(&[
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts,dts,size,flags,data_hash",
            "-show_data_hash",
            "MD5",
            "-of",
            "csv=p=0",
            p.to_str().unwrap(),
        ])
        .lines()
        .map(str::to_string)
        .collect()
    };
    let (pa, pb) = (packets(a), packets(b));
    let packet = pa.iter().zip(&pb).position(|(p, q)| p != q).map_or_else(
        || {
            format!(
                "none of the first {} (of {} and {})",
                pa.len().min(pb.len()),
                pa.len(),
                pb.len()
            )
        },
        |i| format!("#{i}: {} against {}", pa[i], pb[i]),
    );
    let pictures = |p: &Path| {
        let out = Command::new(&tools().ffmpeg)
            .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-i"])
            .arg(p)
            .args(["-map", "0:v:0", "-f", "framemd5", "-"])
            .output()
            .expect("ffmpeg runs");
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| l.rsplit(',').next().unwrap_or("").trim().to_string())
            .collect::<Vec<_>>()
    };
    let same_pictures = pictures(a) == pictures(b);
    let x264 = |bytes: &[u8]| -> String {
        let needle = b"x264 - core";
        bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .map_or_else(String::new, |at| {
                let end = bytes[at..]
                    .iter()
                    .position(|&c| c == 0)
                    .map_or(bytes.len(), |n| at + n);
                String::from_utf8_lossy(&bytes[at..end.min(at + 2048)]).into_owned()
            })
    };
    let (ox, oy) = (x264(&x), x264(&y));
    let options = if ox == oy {
        "the same x264 settings".to_string()
    } else {
        format!("x264 settings {ox:?} against {oy:?}")
    };
    format!(
        "{} bytes against {}, first differing byte at {first}; first differing video packet {packet}; \
         decoded pictures {}; {options}",
        x.len(),
        y.len(),
        if same_pictures { "the same" } else { "differ" },
    )
}

/// Presentation timestamps of every packet of the first video stream,
/// sorted (packets come in decode order).
pub fn video_packet_pts(path: &Path) -> Vec<i64> {
    let text = ffprobe(&[
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts",
        "-of",
        "csv=p=0",
        path.to_str().unwrap(),
    ]);
    let mut pts: Vec<i64> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().trim_end_matches(',').parse().expect("integer pts"))
        .collect();
    pts.sort_unstable();
    pts
}

/// Where a fixture lives.
pub fn fixture(dir: &Path, name: &str) -> PathBuf {
    dir.join(name)
}

/// 2 s of 320×240 constant 30 fps H.264 with a 440 Hz AAC tone.
pub fn cfr_mp4(dir: &Path) -> PathBuf {
    let out = fixture(dir, "cfr.mp4");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=30:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-bf",
        "2",
        "-g",
        "15",
        "-c:a",
        "aac",
        "-shortest",
        out.to_str().unwrap(),
    ]);
    out
}

/// 4 s of variable frame rate H.264: every tenth frame lasts twice as long.
pub fn vfr_mp4(dir: &Path) -> PathBuf {
    let out = fixture(dir, "vfr.mp4");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=30:duration=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=4",
        "-vf",
        "setpts='(N+0.5*floor(N/10))/(30*TB)'",
        "-fps_mode",
        "passthrough",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-bf",
        "2",
        "-c:a",
        "aac",
        "-shortest",
        out.to_str().unwrap(),
    ]);
    out
}

/// Packet timestamps of the first stream of `kind` (`v` or `a`), in
/// seconds, sorted.
pub fn packet_times(path: &Path, kind: &str) -> Vec<f64> {
    let text = ffprobe(&[
        "-select_streams",
        &format!("{kind}:0"),
        "-show_entries",
        "packet=pts_time",
        "-of",
        "csv=p=0",
        path.to_str().unwrap(),
    ]);
    let mut t: Vec<f64> = text
        .lines()
        .map(|l| l.trim().trim_end_matches(','))
        .filter(|l| !l.is_empty() && *l != "N/A")
        .map(|l| l.parse().expect("seconds"))
        .collect();
    t.sort_by(f64::total_cmp);
    t
}

/// One stream entry from ffprobe as `key=value` text.
pub fn stream_info(path: &Path, selector: &str, entries: &str) -> String {
    ffprobe(&[
        "-select_streams",
        selector,
        "-show_entries",
        &format!("stream={entries}:stream_side_data=rotation"),
        "-of",
        "default=nw=1",
        path.to_str().unwrap(),
    ])
}

/// PSNR (dB) of `a` against `b` per plane and on average, with frames
/// paired by index (timestamps are checked separately) and both sides
/// compared in 10-bit 4:2:0.
#[derive(Debug, Clone, Copy)]
pub struct Psnr {
    pub y: f64,
    pub u: f64,
    pub v: f64,
    pub average: f64,
}

pub fn psnr(a: &Path, b: &Path) -> Psnr {
    let out = Command::new(&tools().ffmpeg)
        .args(["-hide_banner", "-nostdin", "-i"])
        .arg(a)
        .arg("-i")
        .arg(b)
        .args([
            "-lavfi",
            "[0:v]format=yuv420p10le,settb=1/30,setpts=N[a];\
             [1:v]format=yuv420p10le,settb=1/30,setpts=N[b];[a][b]psnr",
            "-f",
            "null",
            "-",
        ])
        .output()
        .expect("ffmpeg runs");
    let text = String::from_utf8_lossy(&out.stderr);
    let field = |name: &str| -> f64 {
        let v = text
            .rsplit(&format!(" {name}:"))
            .next()
            .and_then(|r| r.split_whitespace().next())
            .unwrap_or_else(|| panic!("no PSNR {name} in:\n{text}"));
        if v == "inf" {
            f64::INFINITY
        } else {
            v.parse().expect("number")
        }
    };
    Psnr {
        y: field("y"),
        u: field("u"),
        v: field("v"),
        average: field("average"),
    }
}

/// Interlaced 720×480 MPEG-2 built from 59.94 field-rate pictures woven
/// into frames (LGPL filters only).
///
/// Here and in the other interlaced recipes the encoder takes the field
/// order from the frames (`setfield`, `fieldorder`), as every FFmpeg does:
/// FFmpeg 9 removed `-top`, which only overrode it.
pub fn interlaced_mpeg2(dir: &Path) -> PathBuf {
    let out = fixture(dir, "interlaced.mkv");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=720x240:rate=60000/1001:duration=2",
        "-vf",
        "weave=first_field=top,setfield=tff,setsar=8/9",
        "-c:v",
        "mpeg2video",
        "-flags",
        "+ilme+ildct",
        "-b:v",
        "8M",
        out.to_str().unwrap(),
    ]);
    out
}

/// `secs` seconds of 720×480 NTSC video at 29.97 fps, woven from fields
/// top first and coded interlaced in MPEG-2 (the [`interlaced_mpeg2`]
/// recipe), in MPEG-TS with its 90 kHz clock, as `{name}` in `dir`.
pub fn interlaced_ts(dir: &Path, name: &str, secs: u32) -> PathBuf {
    let out = fixture(dir, name);
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=size=720x240:rate=60000/1001:duration={secs}"),
        "-vf",
        "weave=first_field=top,setfield=tff,setsar=8/9",
        "-c:v",
        "mpeg2video",
        "-flags",
        "+ilme+ildct",
        "-b:v",
        "8M",
        "-f",
        "mpegts",
        out.to_str().unwrap(),
    ]);
    out
}

/// One second of progressive 720×480 video at 29.97 fps followed by one
/// second of interlaced video ([`interlaced_ts`]), in one MPEG-TS, as
/// `{name}` in `dir`: the decoder flags only the second half interlaced.
/// Its parts and their list are left beside it, named after it.
pub fn mixed_scan_ts(dir: &Path, name: &str) -> PathBuf {
    let progressive = fixture(dir, &format!("{name}-progressive.ts"));
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=720x480:rate=30000/1001:duration=1",
        "-vf",
        "setsar=8/9",
        "-c:v",
        "mpeg2video",
        "-b:v",
        "8M",
        "-f",
        "mpegts",
        progressive.to_str().unwrap(),
    ]);
    let interlaced = interlaced_ts(dir, &format!("{name}-interlaced.ts"), 1);
    concat_ts(dir, name, &[progressive, interlaced])
}

/// Portrait phone-style clip: stored landscape, displayed rotated 90°
/// counter-clockwise, with video starting half a second after the audio.
/// (FFmpeg only writes a display matrix on stream copy, hence two steps.)
pub fn rotated_offset_mov(dir: &Path) -> PathBuf {
    let plain = fixture(dir, "rotated-plain.mov");
    ffmpeg(&[
        "-itsoffset",
        "0.5",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x180:rate=30:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=880:duration=3",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        plain.to_str().unwrap(),
    ]);
    let out = fixture(dir, "rotated.mov");
    ffmpeg(&[
        "-display_rotation:v:0",
        "90",
        "-i",
        plain.to_str().unwrap(),
        "-map",
        "0",
        "-c",
        "copy",
        out.to_str().unwrap(),
    ]);
    out
}

/// Matroska with Opus audio, SRT subtitles and chapters.
pub fn rich_mkv(dir: &Path) -> PathBuf {
    let srt = fixture(dir, "subs.srt");
    std::fs::write(
        &srt,
        "1\n00:00:00,200 --> 00:00:01,000\nHello\n\n2\n00:00:01,200 --> 00:00:01,900\nWorld\n",
    )
    .unwrap();
    let chapters = fixture(dir, "chapters.txt");
    std::fs::write(
        &chapters,
        ";FFMETADATA1\ntitle=Kinolift test\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1000\ntitle=One\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=1000\nEND=2000\ntitle=Two\n",
    )
    .unwrap();
    let out = fixture(dir, "rich.mkv");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=25:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=330:duration=2",
        "-i",
        srt.to_str().unwrap(),
        "-i",
        chapters.to_str().unwrap(),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:s",
        "-map_metadata",
        "3",
        "-map_chapters",
        "3",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "libopus",
        "-c:s",
        "srt",
        "-metadata:s:a:0",
        "language=tur",
        "-metadata:s:s:0",
        "language=eng",
        out.to_str().unwrap(),
    ]);
    out
}

/// HDR10 HEVC: PQ, BT.2020, with mastering display and light level SEI.
pub fn hdr10_mkv(dir: &Path) -> PathBuf {
    let out = fixture(dir, "hdr10.mkv");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=24:duration=1",
        "-vf",
        "format=yuv420p10le",
        "-c:v",
        "libx265",
        "-crf",
        "20",
        "-preset",
        "fast",
        "-x265-params",
        "log-level=error:hdr10=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:\
         master-display=G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,50):max-cll=1000,400",
        "-color_primaries",
        "bt2020",
        "-color_trc",
        "smpte2084",
        "-colorspace",
        "bt2020nc",
        "-color_range",
        "tv",
        out.to_str().unwrap(),
    ]);
    out
}

// ---- analysis and verification helpers -------------------------------------

/// What [`restore`] produced, with what the job wrote, for verification.
pub struct Restored {
    /// The source's probe card.
    pub card: kinolift_media::ProbeCard,
    /// The analysis the job rendered.
    pub analysis: kinolift_media::analyze::Analysis,
    /// The output file.
    pub output: PathBuf,
    /// Source index of each output audio stream, in output order.
    pub audio_sources: Vec<u32>,
    /// The colour the output was tagged with.
    pub color: kinolift_media::color::OutputColor,
    /// The frames the output holds.
    pub geometry: kinolift_media::verify::FrameGeometry,
}

/// Lossless FFV1, which every FFmpeg build has.
pub fn ffv1() -> kinolift_media::encode::VideoEncoder {
    use kinolift_media::encode::{Codec, Quality, VideoEncoder};
    VideoEncoder::new(Codec::Ffv1, "ffv1", Quality::Archival).expect("ffv1")
}

/// x264, for outputs in MP4 and MOV.
pub fn x264() -> kinolift_media::encode::VideoEncoder {
    use kinolift_media::encode::{Codec, Quality, VideoEncoder};
    assert!(tools().has_encoder("libx264"), "the tests need libx264");
    VideoEncoder::new(Codec::H264, "libx264", Quality::High).expect("libx264")
}

/// Run the whole pipeline without restoration (probe, analyse through
/// `deinterlace`, decode to RGB, encode with `encoder`) from `src` to
/// `out`, as the engine does, but leave verification to the caller.
pub fn restore(
    src: &Path,
    out: &Path,
    deinterlace: Option<kinolift_media::analyze::Deinterlace>,
    encoder: &kinolift_media::encode::VideoEncoder,
) -> Restored {
    use kinolift_media::analyze::{self, AnalyzeOptions};
    use kinolift_media::color::OutputColor;
    use kinolift_media::decode::{DecodeOptions, Decoder};
    use kinolift_media::encode::{self, Container, EncodeJob, Encoder};
    use kinolift_media::verify::FrameGeometry;

    let tools = tools();
    let card = kinolift_media::probe(tools, src).expect("the source probes");
    let work = tempfile::tempdir().unwrap();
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
    .expect("the source analyses");
    let timeline = std::sync::Arc::new(analysis.timeline.clone());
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
    .expect("the decoder starts");
    let container = Container::from_path(out).expect("a known container");
    let color = OutputColor::for_output_size(&card.video.color, decoder.width(), decoder.height());
    let geometry = FrameGeometry {
        width: decoder.width(),
        height: decoder.height(),
        sar: decoder.sar(),
    };
    let job = EncodeJob {
        output: out.to_path_buf(),
        container,
        encoder: encoder.clone(),
        color,
        width: decoder.width(),
        height: decoder.height(),
        time_base: timeline.time_base,
        frame_rate: timeline.average_rate(),
        sar: decoder.sar(),
        streams: encode::plan_streams(&card, container),
        overwrite: true,
        hdr: card.video.hdr.clone(),
    };
    let mut enc = Encoder::spawn(tools, &card, &job, timeline.pts[0]).expect("the encoder starts");
    let mut buf = Vec::new();
    while let Some(frame) = decoder.next_frame(&mut buf).expect("a frame decodes") {
        enc.write_frame(frame.pts, &buf).expect("a frame encodes");
    }
    decoder.finish().expect("the decoder finishes");
    enc.finish().expect("the encoder finishes");
    Restored {
        card,
        analysis,
        output: out.to_path_buf(),
        audio_sources: job.streams.audio_sources(),
        color,
        geometry,
    }
}

/// 2 s of 64×48 H.264 with a sine and, as stream 2, an AAC track that
/// holds no packet at all (a recorder's unplugged second input).
pub fn empty_audio_mkv(dir: &Path) -> PathBuf {
    let out = dir.join("emptyaudio.mkv");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x48:rate=25:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=duration=2",
        "-f",
        "lavfi",
        "-i",
        "anullsrc,atrim=end=0",
        "-map",
        "0",
        "-map",
        "1",
        "-map",
        "2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        out.to_str().unwrap(),
    ]);
    out
}

/// Join files byte for byte, as `cat a b > out` (or `copy /b`) does.
pub fn join_files(parts: &[&Path], out: &Path) -> PathBuf {
    let mut bytes = Vec::new();
    for part in parts {
        bytes.extend(std::fs::read(part).expect("part exists"));
    }
    std::fs::write(out, bytes).expect("joined file written");
    out.to_path_buf()
}

/// 5 s of 25 fps MPEG-2 video with MP2 audio in MPEG-TS, its clock
/// starting at `offset_s` (plus the muxer's usual 1.4 s delay), as a
/// broadcast recording has.
pub fn ts_segment(dir: &Path, name: &str, offset_s: f64) -> PathBuf {
    let out = fixture(dir, name);
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=5",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=5",
        "-c:v",
        "mpeg2video",
        "-b:v",
        "2M",
        "-c:a",
        "mp2",
        "-output_ts_offset",
        &offset_s.to_string(),
        "-f",
        "mpegts",
        out.to_str().unwrap(),
    ]);
    out
}

/// Two recordings joined end to end: the second one's clock starts at
/// `second_offset_s`, so the timestamps jump where they meet (back in
/// time, or far forward), as with `cat`-joined recordings.
pub fn spliced_ts(dir: &Path, name: &str, second_offset_s: f64) -> PathBuf {
    let first = ts_segment(dir, &format!("{name}-a.ts"), 1000.0);
    let second = ts_segment(dir, &format!("{name}-b.ts"), second_offset_s);
    join_files(&[&first, &second], &fixture(dir, name))
}

/// 4 s of 23.976 fps film, hard-telecined (3:2 pulldown baked into the
/// pictures) to 29.97 fps interlaced MPEG-2 with MP2 sound in a DVD-style
/// program stream.
pub fn telecined_mpeg2(dir: &Path) -> PathBuf {
    let out = fixture(dir, "telecined.mpg");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=720x480:rate=24000/1001:duration=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=4",
        "-vf",
        "telecine=first_field=top:pattern=23,setfield=tff",
        "-c:v",
        "mpeg2video",
        "-flags",
        "+ilme+ildct",
        "-b:v",
        "8M",
        "-c:a",
        "mp2",
        "-f",
        "mpeg",
        out.to_str().unwrap(),
    ]);
    out
}

/// Two seconds of PAL SD video at pixel aspect ratio `sar`, coded with
/// `codec_args`, in MPEG-TS.
pub fn sar_part(dir: &Path, name: &str, codec_args: &[&str], sar: &str) -> PathBuf {
    let out = fixture(dir, name);
    let mut args = vec![
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=720x576:rate=25:duration=2",
        "-vf",
    ];
    let filter = format!("setsar={sar}");
    args.push(&filter);
    args.extend(codec_args);
    args.extend(["-f", "mpegts", out.to_str().unwrap()]);
    ffmpeg(&args);
    out
}

/// `parts` joined into one transport stream without re-encoding, as a
/// recording that spans a programme change is.
pub fn concat_ts(dir: &Path, name: &str, parts: &[PathBuf]) -> PathBuf {
    let list = dir.join(format!("{name}.txt"));
    let lines: Vec<String> = parts
        .iter()
        .map(|p| format!("file '{}'", p.display()))
        .collect();
    std::fs::write(&list, lines.join("\n")).unwrap();
    let out = fixture(dir, name);
    ffmpeg(&[
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        list.to_str().unwrap(),
        "-c",
        "copy",
        "-f",
        "mpegts",
        out.to_str().unwrap(),
    ]);
    out
}

/// A PAL broadcast recording in MPEG-2 that switches from a 4:3 programme
/// (pixel aspect ratio 16:15) to a 16:9 film (64:45) two seconds in, as
/// `{name}` in `dir`. Its parts and their list are left beside it, named
/// after it.
pub fn aspect_switch_ts(dir: &Path, name: &str) -> PathBuf {
    let codec = ["-c:v", "mpeg2video", "-g", "12", "-q:v", "4"];
    let narrow = sar_part(dir, &format!("{name}-4x3.ts"), &codec, "16/15");
    let wide = sar_part(dir, &format!("{name}-16x9.ts"), &codec, "64/45");
    concat_ts(dir, name, &[narrow, wide])
}

/// Overwrite `len` bytes in the middle of `path` with a pattern no codec
/// accepts, as a bad sector or a broken download does.
pub fn damage_middle(path: &Path, len: usize) {
    let mut bytes = std::fs::read(path).expect("file exists");
    let start = bytes.len() / 2;
    let end = (start + len).min(bytes.len());
    for (i, b) in bytes[start..end].iter_mut().enumerate() {
        *b = if i % 2 == 0 { 0xFF } else { 0x00 };
    }
    std::fs::write(path, bytes).expect("damaged file written");
}

/// `secs` seconds of 23.976 fps film, hard-telecined to 29.97 fps
/// interlaced MPEG-2 (320×240) with MP2 sound in MPEG-TS, its clock
/// starting at `offset_s` (plus the muxer's usual 1.4 s delay), as an NTSC
/// broadcast recording of a film has.
pub fn telecined_ts(dir: &Path, name: &str, offset_s: f64, secs: u32) -> PathBuf {
    let out = fixture(dir, name);
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=size=320x240:rate=24000/1001:duration={secs}"),
        "-f",
        "lavfi",
        "-i",
        &format!("sine=frequency=440:sample_rate=48000:duration={secs}"),
        "-vf",
        "telecine=first_field=top:pattern=23,setfield=tff",
        "-c:v",
        "mpeg2video",
        "-flags",
        "+ilme+ildct",
        "-b:v",
        "4M",
        "-c:a",
        "mp2",
        "-output_ts_offset",
        &offset_s.to_string(),
        "-f",
        "mpegts",
        out.to_str().unwrap(),
    ]);
    out
}

/// Remux every stream of `src` into `out` without re-encoding.
pub fn remux(src: &Path, out: &Path) -> PathBuf {
    ffmpeg(&[
        "-i",
        src.to_str().unwrap(),
        "-map",
        "0",
        "-c",
        "copy",
        out.to_str().unwrap(),
    ]);
    out.to_path_buf()
}

/// A source decoded to 16-bit RGB once, for several encodes.
pub struct Decoded {
    /// The source's probe card.
    pub card: kinolift_media::ProbeCard,
    /// Its timeline.
    pub timeline: std::sync::Arc<kinolift_media::timeline::Timeline>,
    /// Every frame, `rgb48le`.
    pub frames: Vec<Vec<u8>>,
    /// Frame width after orientation.
    pub width: u32,
    /// Frame height after orientation.
    pub height: u32,
    /// Sample aspect ratio of the frames.
    pub sar: kinolift_media::Rational,
}

/// Probe, analyse and decode all of `src` (keep fixtures small).
pub fn decode_all(src: &Path) -> Decoded {
    use kinolift_media::analyze::{self, AnalyzeOptions};
    use kinolift_media::decode::{DecodeOptions, Decoder};
    let tools = tools();
    let card = kinolift_media::probe(tools, src).unwrap();
    let work = tempfile::tempdir().unwrap();
    let analysis = analyze::analyze(
        tools,
        &card,
        work.path(),
        &AnalyzeOptions::default(),
        &mut |_| {},
    )
    .unwrap();
    let timeline = std::sync::Arc::new(analysis.timeline);
    let mut decoder = Decoder::spawn(
        tools,
        &card,
        timeline.clone(),
        &DecodeOptions {
            deinterlace: None,
            color: card.video.color,
            start_frame: 0,
            threads: None,
            cancel: None,
        },
    )
    .unwrap();
    let mut frames = Vec::new();
    let mut buf = Vec::new();
    while decoder.next_frame(&mut buf).unwrap().is_some() {
        frames.push(buf.clone());
    }
    let (width, height, sar) = (decoder.width(), decoder.height(), decoder.sar());
    decoder.finish().unwrap();
    assert_eq!(frames.len(), timeline.len());
    Decoded {
        card,
        timeline,
        frames,
        width,
        height,
        sar,
    }
}

/// The job that encodes `d` into `output` with `encoder`, every other
/// stream planned for the output's container.
pub fn encode_job(
    d: &Decoded,
    output: &Path,
    encoder: &kinolift_media::encode::VideoEncoder,
) -> kinolift_media::encode::EncodeJob {
    use kinolift_media::encode::{self, Container, EncodeJob};
    let container = Container::from_path(output).unwrap();
    EncodeJob {
        output: output.to_path_buf(),
        container,
        encoder: encoder.clone(),
        color: kinolift_media::color::OutputColor::for_output(&d.card.video.color, d.height),
        width: d.width,
        height: d.height,
        time_base: d.timeline.time_base,
        frame_rate: d.card.video.avg_frame_rate,
        sar: d.sar,
        streams: encode::plan_streams(&d.card, container),
        overwrite: false,
        hdr: None,
    }
}

/// Encode every frame of `d` in one pass; returns the encoder's notes.
pub fn encode_all(
    d: &Decoded,
    job: &kinolift_media::encode::EncodeJob,
) -> Vec<kinolift_media::encode::EncodeNote> {
    use kinolift_media::encode::Encoder;
    let mut enc = Encoder::spawn(tools(), &d.card, job, d.timeline.pts[0]).unwrap();
    for (i, frame) in d.frames.iter().enumerate() {
        enc.write_frame(d.timeline.pts[i], frame).unwrap();
    }
    let notes = enc.notes().to_vec();
    enc.finish().unwrap();
    notes
}

/// The encoder `name` at `quality`, if this FFmpeg has it.
pub fn encoder(
    name: &str,
    quality: kinolift_media::encode::Quality,
) -> Option<kinolift_media::encode::VideoEncoder> {
    use kinolift_media::encode::{Codec, VideoEncoder};
    let codec = Codec::of_encoder(name)?;
    tools()
        .has_encoder(name)
        .then(|| VideoEncoder::new(codec, name, quality).unwrap())
}

/// FFmpeg decodes the video and audio of the file without a single
/// complaint. The frames keep the file's own timestamps: FFmpeg's default
/// for the null output re-times variable-rate video onto a frame-rate grid
/// and complains about its own rounding, which says nothing about the file.
pub fn assert_decodes_cleanly(path: &Path) {
    let out = Command::new(&tools().ffmpeg)
        .args(["-hide_banner", "-nostdin", "-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:v?", "-map", "0:a?", "-fps_mode", "passthrough"])
        .args(["-enc_time_base", "demux", "-f", "null", "-"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stderr.trim().is_empty(),
        "{} does not decode cleanly:\n{stderr}",
        path.display()
    );
}

/// Every packet timestamp of the first `kind` stream (`v` or `a`) as an
/// exact reduced fraction of a second, sorted.
pub fn exact_times(path: &Path, kind: &str) -> Vec<(i128, i128)> {
    let text = ffprobe(&[
        "-select_streams",
        &format!("{kind}:0"),
        "-show_entries",
        "stream=time_base:packet=pts",
        "-of",
        "compact=p=0:nk=1",
        path.to_str().unwrap(),
    ]);
    let mut tb = None;
    let mut pts = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if line.contains('/') {
            tb = kinolift_media::Rational::parse(line);
        } else if let Ok(p) = line.trim_end_matches('|').parse::<i64>() {
            pts.push(p);
        }
    }
    let tb = tb.expect("a time base");
    let gcd = |mut a: i128, mut b: i128| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a.abs().max(1)
    };
    let mut out: Vec<(i128, i128)> = pts
        .into_iter()
        .map(|p| {
            let (n, d) = (i128::from(p) * i128::from(tb.num), i128::from(tb.den));
            let g = gcd(n, d);
            (n / g, d / g)
        })
        .collect();
    out.sort_by(|a, b| (a.0 * b.1).cmp(&(b.0 * a.1)));
    out
}

/// Every tag of every stream, keys lower-cased, as `(stream index, key,
/// value)`. Read from ffprobe's plain output, so the crates that share
/// these helpers need no JSON parser.
pub fn stream_tags(path: &Path) -> Vec<(u64, String, String)> {
    let text = ffprobe(&[
        "-show_entries",
        "stream=index:stream_tags",
        "-of",
        "default",
        path.to_str().unwrap(),
    ]);
    let mut out = Vec::new();
    let mut index = u64::MAX;
    for line in text.lines().map(str::trim) {
        if line == "[STREAM]" {
            index = u64::MAX;
        } else if let Some(i) = line.strip_prefix("index=") {
            index = i.parse().unwrap_or(u64::MAX);
        } else if let Some((key, value)) = line.strip_prefix("TAG:").and_then(|t| t.split_once('='))
        {
            out.push((index, key.to_lowercase(), value.to_string()));
        }
    }
    out
}

/// The 16-bit samples of the first plane of every frame of `path`,
/// converted by FFmpeg to `pix_fmt` (a 16-bit-per-sample format).
pub fn first_plane_u16(path: &Path, pix_fmt: &str, width: u32, height: u32) -> Vec<Vec<u16>> {
    let out = Command::new(&tools().ffmpeg)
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
    let plane = (width * height) as usize;
    let frame_bytes = out.stdout.len()
        / ffprobe(&[
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "csv=p=0",
            path.to_str().unwrap(),
        ])
        .trim()
        .parse::<usize>()
        .unwrap();
    out.stdout
        .chunks_exact(frame_bytes)
        .map(|f| {
            f[..plane * 2]
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect()
        })
        .collect()
}

/// [`decode_all`] with the source deinterlaced by `deinterlace` (the
/// timeline is analysed with the same setting).
pub fn decode_all_deinterlaced(
    src: &Path,
    deinterlace: kinolift_media::analyze::Deinterlace,
) -> Decoded {
    use kinolift_media::analyze::{self, AnalyzeOptions};
    use kinolift_media::decode::{DecodeOptions, Decoder};
    let tools = tools();
    let card = kinolift_media::probe(tools, src).unwrap();
    let work = tempfile::tempdir().unwrap();
    let analysis = analyze::analyze(
        tools,
        &card,
        work.path(),
        &AnalyzeOptions {
            deinterlace: Some(deinterlace),
            ..AnalyzeOptions::default()
        },
        &mut |_| {},
    )
    .unwrap();
    let timeline = std::sync::Arc::new(analysis.timeline);
    let mut decoder = Decoder::spawn(
        tools,
        &card,
        timeline.clone(),
        &DecodeOptions {
            deinterlace: Some(deinterlace),
            color: card.video.color,
            start_frame: 0,
            threads: None,
            cancel: None,
        },
    )
    .unwrap();
    let mut frames = Vec::new();
    let mut buf = Vec::new();
    while decoder.next_frame(&mut buf).unwrap().is_some() {
        frames.push(buf.clone());
    }
    let (width, height, sar) = (decoder.width(), decoder.height(), decoder.sar());
    decoder.finish().unwrap();
    assert_eq!(frames.len(), timeline.len());
    Decoded {
        card,
        timeline,
        frames,
        width,
        height,
        sar,
    }
}

/// Every tag of the file itself (not of its streams), keys lower-cased.
pub fn format_tags(path: &Path) -> Vec<(String, String)> {
    let text = ffprobe(&[
        "-show_entries",
        "format_tags",
        "-of",
        "default",
        path.to_str().unwrap(),
    ]);
    text.lines()
        .map(str::trim)
        .filter_map(|l| l.strip_prefix("TAG:").and_then(|t| t.split_once('=')))
        .map(|(key, value)| (key.to_lowercase(), value.to_string()))
        .collect()
}

/// Every timecode `path` carries: its own, and those of its streams
/// (including a timecode track's).
pub fn timecodes(path: &Path) -> Vec<String> {
    format_tags(path)
        .into_iter()
        .chain(stream_tags(path).into_iter().map(|(_, k, v)| (k, v)))
        .filter(|(k, _)| k == "timecode")
        .map(|(_, v)| v)
        .collect()
}

/// 0.4 s of interlaced 25i MPEG-2 in MXF with PCM audio, whose start
/// timecode 10:00:00:12 is the file's own (MXF has no per-stream one).
pub fn timecoded_mxf(dir: &Path) -> PathBuf {
    let out = fixture(dir, "tc.mxf");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=352x288:rate=50:duration=0.4",
        "-f",
        "lavfi",
        "-i",
        "sine=f=440:r=48000:d=0.4",
        "-vf",
        "tinterlace=interleave_top,fieldorder=tff",
        "-c:v",
        "mpeg2video",
        "-flags",
        "+ilme+ildct",
        "-b:v",
        "4M",
        "-c:a",
        "pcm_s16le",
        "-timecode",
        "10:00:00:12",
        "-f",
        "mxf",
        out.to_str().unwrap(),
    ]);
    out
}
