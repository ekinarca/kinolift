//! `kinolift preview`: one frame as a PNG, the layouts, the estimate, and
//! the files it will not write.

#[path = "../../kinolift-media/tests/common/mod.rs"]
mod common;

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn command(dir: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_kinolift"));
    cmd.args(args)
        .current_dir(dir)
        .env("NO_COLOR", "1")
        .env_remove("KINOLIFT_LOG");
    cmd
}

fn kinolift(dir: &Path, args: &[&str]) -> Output {
    command(dir, args)
        .output()
        .expect("the kinolift binary runs")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Whether tests that need the dev models must run rather than skip.
fn live() -> bool {
    std::env::var("KINOLIFT_REQUIRE_LIVE").as_deref() == Ok("1")
}

/// The small dev model's sidecar, or `None` to skip.
fn dev_model() -> Option<PathBuf> {
    let models = std::env::var_os("KINOLIFT_DEV_MODELS").map_or_else(
        || {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../third_party/models/realesrgan-ncnn-vulkan-20220424")
        },
        PathBuf::from,
    );
    let model = models.join("realesr-animevideov3-x2.json");
    if model.is_file() {
        return Some(model);
    }
    assert!(
        !live(),
        "KINOLIFT_REQUIRE_LIVE=1 but {} is missing",
        model.display()
    );
    eprintln!("SKIP: {} missing", model.display());
    None
}

/// 20 s of 320×240 at 25 fps, with pixels twice as wide as tall (shown
/// 640×240), so that square-pixel output can be told apart.
fn clip(dir: &Path) -> PathBuf {
    let out = dir.join("clip.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=25:duration=20",
        "-vf",
        "setsar=2/1",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        out.to_str().unwrap(),
    ]);
    out
}

/// A PNG's size and bits per channel, from its header.
fn png(path: &Path) -> (u32, u32, u8) {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(
        &bytes[..8],
        b"\x89PNG\r\n\x1a\n",
        "{} is a PNG",
        path.display()
    );
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    (width, height, bytes[24])
}

fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// The layouts at their sizes, 16 bits, square pixels; the estimate
/// printed, labelled, and explained; the default name next to the input.
#[test]
fn a_preview_writes_the_frame_and_estimates_the_job() {
    let Some(model) = dev_model() else { return };
    let model = model.to_str().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let input = clip(dir.path());
    let before = std::fs::read(&input).unwrap();

    let out = kinolift(
        dir.path(),
        &["preview", "clip.mkv", "--at", "12.5", "-m", model],
    );
    assert!(out.status.success(), "{}", text(&out.stderr));
    let shown = text(&out.stdout);
    // 320×240 at 2:1 pixels, doubled: 640×480 stored, 1280×480 shown.
    assert_eq!(
        png(&dir.path().join("clip.kinolift-preview.png")),
        (1280, 480, 16)
    );
    assert!(shown.contains("12.48 s (frame 312)"), "{shown}");
    assert!(shown.contains("Estimate"), "{shown}");
    assert!(shown.contains("for the whole video"), "{shown}");
    assert!(
        shown.contains("How it is estimated: 500 frames × "),
        "says how: {shown}"
    );
    assert!(shown.contains("s per frame"), "{shown}");

    let out = kinolift(
        dir.path(),
        &[
            "preview",
            "clip.mkv",
            "--at",
            "0:03",
            "-m",
            model,
            "--side-by-side",
            "-o",
            "pair.png",
        ],
    );
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(png(&dir.path().join("pair.png")), (2560, 480, 16));
    assert!(text(&out.stdout).contains("source left, result right"));

    let out = kinolift(
        dir.path(),
        &[
            "preview",
            "clip.mkv",
            "-m",
            model,
            "--split",
            "-o",
            "split.png",
            "--json",
        ],
    );
    assert!(out.status.success(), "{}", text(&out.stderr));
    let doc: Value = serde_json::from_slice(&out.stdout).expect("one JSON document");
    assert_eq!(doc["layout"], "split");
    assert_eq!(doc["width"], 1280);
    assert_eq!(doc["height"], 480);
    // The default moment: a tenth of the way in.
    assert_eq!(doc["frame"], 50);
    assert_eq!(doc["output_width"], 640);
    assert!(
        doc["processor"]
            .as_str()
            .unwrap()
            .contains("realesr-animevideov3-x2")
    );
    assert_eq!(doc["estimate"]["frames"], 500);
    assert!(
        doc["estimate"]["method"]
            .as_str()
            .unwrap()
            .contains("per frame")
    );
    assert!(doc["timing"]["per_frame_s"].as_f64().unwrap() > 0.0);
    assert_eq!(png(&dir.path().join("split.png")), (1280, 480, 16));

    assert_eq!(
        std::fs::read(&input).unwrap(),
        before,
        "the input is untouched"
    );
    assert_eq!(
        names(dir.path()),
        [
            "clip.kinolift-preview.png",
            "clip.mkv",
            "pair.png",
            "split.png"
        ],
        "nothing else is left behind"
    );
}

/// Without a model (`-m none`), the preview shows the frame as a job
/// without one would write it: same size.
#[test]
fn a_preview_without_a_model_keeps_the_size() {
    let dir = tempfile::tempdir().unwrap();
    clip(dir.path());
    let out = kinolift(
        dir.path(),
        &[
            "preview",
            "clip.mkv",
            "--at",
            "1",
            "--side-by-side",
            "-m",
            "none",
        ],
    );
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(
        png(&dir.path().join("clip.kinolift-preview.png")),
        (1280, 240, 16)
    );
}

/// Raw elementary streams (H.264 and MPEG-2 video without a container),
/// which `kinolift run` restores, preview too, at a moment and near the
/// end, numbered as the job numbers them.
#[test]
fn a_raw_stream_previews() {
    let dir = tempfile::tempdir().unwrap();
    for (name, codec) in [("raw.h264", "libx264"), ("dvd.m2v", "mpeg2video")] {
        common::ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=25:duration=6",
            "-c:v",
            codec,
            "-pix_fmt",
            "yuv420p",
            dir.path().join(name).to_str().unwrap(),
        ]);
        for (at, frame) in [("2", 50), ("5.95", 148)] {
            let png_name = format!("{name}-{at}.png");
            let out = kinolift(
                dir.path(),
                &[
                    "preview", name, "--at", at, "-o", &png_name, "--json", "-m", "none",
                ],
            );
            assert!(
                out.status.success(),
                "{name} at {at}: {}",
                text(&out.stdout)
            );
            let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(doc["frame"], frame, "{name} at {at}: {doc}");
            assert_eq!(doc["frame_exact"], true);
            assert_eq!(png(&dir.path().join(&png_name)), (320, 240, 16));
        }
        let out = kinolift(
            dir.path(),
            &["preview", name, "--at", "9", "--json", "-m", "none"],
        );
        let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(doc["error"]["code"], "time_out_of_range", "{name}: {doc}");
        let message = doc["error"]["message"].as_str().unwrap();
        assert!(message.contains("past the end"), "{message}");
    }
}

/// What a preview refuses, with the stable codes and the exit code 1.
#[test]
fn a_preview_refuses_what_it_cannot_do() {
    let dir = tempfile::tempdir().unwrap();
    clip(dir.path());
    std::fs::write(dir.path().join("taken.png"), b"mine").unwrap();
    let cases: [(&[&str], &str); 6] = [
        (&["-o", "taken.png"], "output_exists"),
        (&["-o", "frame.jpg"], "invalid_option"),
        (&["-o", "nope/frame.png"], "output_folder_missing"),
        (&["-o", "clip.mkv/frame.png"], "output_folder_missing"),
        (&["--at", "20"], "time_out_of_range"),
        (&["--at", "1e300"], "time_out_of_range"),
    ];
    for (extra, code) in cases {
        let mut args = vec!["preview", "clip.mkv", "--json", "-m", "none"];
        args.extend_from_slice(extra);
        let out = kinolift(dir.path(), &args);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{extra:?}: {}",
            text(&out.stderr)
        );
        let doc: Value = serde_json::from_slice(&out.stdout)
            .unwrap_or_else(|e| panic!("{extra:?}: not JSON ({e}): {}", text(&out.stdout)));
        assert_eq!(doc["error"]["code"], code, "{extra:?}: {doc}");
        assert!(doc["error"]["hint"].is_string(), "{extra:?}: {doc}");
        let message = doc["error"]["message"].as_str().unwrap();
        assert!(
            message.len() < 200,
            "{extra:?}: a readable message: {message}"
        );
        assert!(!message.contains("partial"), "{extra:?}: {message}");
    }
    #[cfg(unix)]
    {
        // A folder that takes no files is found before the model loads,
        // with the job's code, not as FFmpeg failing at the end.
        use std::os::unix::fs::PermissionsExt;
        let other = tempfile::tempdir().unwrap();
        let locked = other.path().join("locked");
        std::fs::create_dir(&locked).unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).unwrap();
        // A superuser writes anywhere; the check means nothing then.
        if std::fs::write(locked.join("probe"), b"").is_err() {
            let png = locked.join("frame.png");
            let out = kinolift(
                dir.path(),
                &["preview", "clip.mkv", "-o", png.to_str().unwrap(), "--json"],
            );
            let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(doc["error"]["code"], "output_not_writable", "{doc}");
        }
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let out = kinolift(dir.path(), &["preview", "clip.mkv", "--at", "1:75"]);
    assert_eq!(
        out.status.code(),
        Some(2),
        "a malformed time is a usage error"
    );
    assert_eq!(
        std::fs::read(dir.path().join("taken.png")).unwrap(),
        b"mine"
    );
    assert_eq!(names(dir.path()), ["clip.mkv", "taken.png"]);
    let out = kinolift(
        dir.path(),
        &["preview", "clip.mkv", "-o", "taken.png", "--overwrite"],
    );
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert_eq!(png(&dir.path().join("taken.png")).2, 16);
}

/// A preview takes `run`'s size options and checks them as `run` does:
/// `--scale` and `--to` resize the frame (here without a model, through
/// the same resampler a job uses), and a model option with `--model none`
/// is a wrong command line.
#[test]
fn a_preview_takes_the_size_options_of_run() {
    let dir = tempfile::tempdir().unwrap();
    clip(dir.path());
    for (extra, size) in [
        // ×2 keeps the source's pixel shape (2:1), shown square: 1280×480.
        (&["--scale", "2"][..], (1280, 480)),
        // Fitted into 1000×1000 with square pixels, as a job writes it.
        (&["--to", "1000x1000"], (1000, 376)),
    ] {
        let mut args = vec![
            "preview",
            "clip.mkv",
            "--at",
            "1",
            "-m",
            "none",
            "--overwrite",
        ];
        args.extend_from_slice(extra);
        let out = kinolift(dir.path(), &args);
        assert!(out.status.success(), "{extra:?}: {}", text(&out.stderr));
        assert_eq!(
            png(&dir.path().join("clip.kinolift-preview.png")),
            (size.0, size.1, 16),
            "{extra:?}"
        );
    }
    let out = kinolift(
        dir.path(),
        &["preview", "clip.mkv", "-m", "none", "--denoise", "0.5"],
    );
    assert_eq!(out.status.code(), Some(2), "{}", text(&out.stderr));
    let err = text(&out.stderr);
    assert!(err.contains("--denoise sets up a model"), "{err}");
    let out = kinolift(
        dir.path(),
        &["preview", "clip.mkv", "--scale", "2", "--to", "4k"],
    );
    assert_eq!(out.status.code(), Some(2), "{}", text(&out.stderr));
}
