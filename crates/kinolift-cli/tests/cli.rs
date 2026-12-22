//! The `kinolift` binary as scripts and agents use it: exit codes, JSON,
//! signals, and what it leaves behind.

#[path = "../../kinolift-media/tests/common/mod.rs"]
mod common;

use serde_json::Value;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// The longest any one step of these tests may take.
const PATIENCE: Duration = Duration::from_secs(120);

fn command(args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_kinolift"));
    cmd.args(args)
        .env("NO_COLOR", "1")
        .env_remove("KINOLIFT_LOG");
    cmd
}

fn kinolift(args: &[&str]) -> Output {
    command(args).output().expect("the kinolift binary runs")
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn json_lines(out: &Output) -> Vec<Value> {
    stdout(out)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("not JSON ({e}): {l}")))
        .collect()
}

/// The names in `dir`, sorted.
fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// The files a stopped job kept in its folder for `output` (a name in
/// `dir`), checking that none is unfinished: a stopped job keeps finished
/// work only.
#[cfg(unix)]
fn kept_job_files(dir: &Path, output: &str) -> Vec<String> {
    let files = names(&dir.join(format!(".{output}.kinolift")));
    for name in &files {
        assert!(
            !name.contains("partial")
                && Path::new(name)
                    .extension()
                    .is_none_or(|e| e != "tmp" && e != "ffconcat"),
            "an unfinished file was left: {name} in {files:?}"
        );
    }
    assert!(!files.is_empty(), "an empty job folder is not kept");
    files
}

/// Every string in `value`, with the key it is under.
fn strings<'a>(value: &'a Value, key: &'a str, out: &mut Vec<(&'a str, &'a str)>) {
    match value {
        Value::String(s) => out.push((key, s)),
        Value::Array(items) => items.iter().for_each(|v| strings(v, key, out)),
        Value::Object(map) => map.iter().for_each(|(k, v)| strings(v, k, out)),
        _ => {}
    }
}

/// Every non-null value under `key`, anywhere in `value`.
fn values_of<'a>(value: &'a Value, key: &str, out: &mut Vec<&'a Value>) {
    match value {
        Value::Array(items) => items.iter().for_each(|v| values_of(v, key, out)),
        Value::Object(map) => {
            for (k, v) in map {
                if k == key && !v.is_null() {
                    out.push(v);
                }
                values_of(v, key, out);
            }
        }
        _ => {}
    }
}

/// The events of a run, checked for the stream's shape: `hello` first,
/// exactly one final event, last.
fn checked_stream(events: &[Value]) -> &Value {
    let first = events.first().expect("at least one event");
    assert_eq!(first["event"], "hello", "{events:?}");
    assert_eq!(first["protocol"], 1);
    assert_eq!(first["kinolift"], env!("CARGO_PKG_VERSION"));
    let finals = events
        .iter()
        .filter(|e| e["event"] == "done" || e["event"] == "failed")
        .count();
    assert_eq!(finals, 1, "exactly one final event: {events:?}");
    let last = events.last().unwrap();
    assert!(last["event"] == "done" || last["event"] == "failed");
    last
}

/// 60 s of 640×360 H.264 at 25 fps: long enough to stop a job mid-render.
fn long_mkv(dir: &Path) -> PathBuf {
    let out = dir.join("long.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=640x360:rate=25:duration=60",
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

/// A running `kinolift run --json`, read as it writes.
struct Job {
    child: Child,
    events: mpsc::Receiver<Value>,
    stderr: thread::JoinHandle<String>,
    seen: Vec<Value>,
}

impl Job {
    fn start(cmd: &mut Command) -> Self {
        let mut child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the kinolift binary runs");
        let out = child.stdout.take().unwrap();
        let mut err = child.stderr.take().unwrap();
        let (tx, events) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(out).lines() {
                let Ok(line) = line else { break };
                let event = serde_json::from_str(&line)
                    .unwrap_or_else(|e| Value::String(format!("not JSON ({e}): {line}")));
                if tx.send(event).is_err() {
                    break;
                }
            }
        });
        let stderr = thread::spawn(move || {
            let mut text = String::new();
            let _ = err.read_to_string(&mut text);
            text
        });
        Self {
            child,
            events,
            stderr,
            seen: Vec::new(),
        }
    }

    /// Wait for an event `pick` accepts; `None` when the stream ended first.
    fn wait_for(&mut self, pick: impl Fn(&Value) -> bool) -> Option<&Value> {
        let deadline = Instant::now() + PATIENCE;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.events.recv_timeout(left) {
                Ok(event) => {
                    let hit = pick(&event);
                    self.seen.push(event);
                    if hit {
                        return self.seen.last();
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return None,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    let _ = self.child.kill();
                    panic!("timed out; events so far: {:?}", self.seen);
                }
            }
        }
    }

    /// Wait until the first frames are rendered.
    fn wait_for_render(&mut self) {
        let rendering = self.wait_for(|e| e["event"] == "progress" && e["stage"] == "render");
        assert!(
            rendering.is_some(),
            "the job ended before rendering: {:?}",
            self.seen
        );
    }

    /// All events, the exit status and stderr, once the process has ended.
    fn finish(mut self) -> (Vec<Value>, std::process::ExitStatus, String) {
        let _ = self.wait_for(|_| false);
        let deadline = Instant::now() + PATIENCE;
        let status = loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                break status;
            }
            if Instant::now() > deadline {
                let _ = self.child.kill();
                panic!("the process did not exit");
            }
            thread::sleep(Duration::from_millis(20));
        };
        let stderr = self.stderr.join().unwrap_or_default();
        (self.seen, status, stderr)
    }
}

/// Whether tests that need the dev models or a GPU must run rather than
/// skip (`KINOLIFT_REQUIRE_LIVE=1`, as in CI's live jobs).
fn live() -> bool {
    std::env::var("KINOLIFT_REQUIRE_LIVE").as_deref() == Ok("1")
}

/// A small model from the dev models (`KINOLIFT_DEV_MODELS`, else the
/// source tree's `third_party/models`), or `None` to skip the test.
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

/// Send `signal` (`TERM`, `INT`, ...) to `child`.
#[cfg(unix)]
fn signal(child: &Child, signal: &str) {
    let sent = Command::new("kill")
        .arg(format!("-{signal}"))
        .arg(child.id().to_string())
        .status()
        .expect("kill runs");
    assert!(sent.success());
}

/// Send `signal` to `child` and everything it started, as a terminal sends
/// Ctrl-C to its foreground job; `child` must lead its own process group.
#[cfg(unix)]
fn signal_group(child: &Child, signal: &str) {
    let sent = Command::new("kill")
        .args(["-s", signal, "--"])
        .arg(format!("-{}", child.id()))
        .status()
        .expect("kill runs");
    assert!(sent.success());
}

/// A folder for `--ffmpeg-dir` with the real FFmpeg and an ffprobe that,
/// when it reads back an output named `out.mkv` (checked under its
/// unfinished name, before it is put in place), creates the file
/// `checking` and then does what `KINOLIFT_TEST_VERIFY` says:
///
/// - `slow`: waits while Kinolift runs (5 min at most, longer than
///   Kinolift waits for any ffprobe), unless a signal kills it, and fails:
///   only a stop that ends it ends the job as cancelled;
/// - `slow-held`: the same, with a child of its own that keeps its output
///   pipes open while Kinolift runs, outside its process group so that the
///   kill of the group misses it, as a tool that started a helper can: a
///   stop that kills it then waits for the pipes (5 s at most), so a
///   second signal sent meanwhile finds the stop still running. The helper
///   creates `checking`, once it has left the group;
/// - `dies-first`: dies by `SIGINT`, as a signal sent to every process of
///   the job (a service manager stopping it) kills it, and has `SIGINT`
///   sent to Kinolift right after, as the same signal reaches Kinolift's
///   signal thread a moment later. No new process is started for that: on
///   a busy machine its start alone can take longer than Kinolift waits.
///
/// Every other call runs the real ffprobe.
#[cfg(unix)]
struct CheckingTools {
    dir: PathBuf,
    checking: PathBuf,
}

#[cfg(unix)]
impl CheckingTools {
    fn new(root: &Path) -> Self {
        let dir = root.join("tools");
        std::fs::create_dir(&dir).unwrap();
        std::os::unix::fs::symlink(&common::tools().ffmpeg, dir.join("ffmpeg")).unwrap();
        let checking = root.join("checking");
        let script = format!(
            r#"#!/bin/sh
for arg in "$@"; do
  case "$arg" in
    */out.mkv|*/out.mkv.kinolift-partial)
      if [ "$KINOLIFT_TEST_VERIFY" = slow-held ]; then
        perl -e 'setpgrp(0, 0); open(my $f, ">", $ARGV[1]); close($f);
          for (1..3000) {{ last unless kill(0, $ARGV[0]); select(undef, undef, undef, 0.1); }}' \
          "$PPID" '{checking}' &
      else
        : > '{checking}'
      fi
      case "$KINOLIFT_TEST_VERIFY" in
        slow|slow-held)
          i=0
          while kill -0 "$PPID" 2>/dev/null && [ "$i" -lt 3000 ]; do sleep 0.1; i=$((i + 1)); done
          exit 1 ;;
        dies-first)
          (i=0; while kill -0 $$ && [ "$i" -lt 200000 ]; do i=$((i + 1)); done
            kill -INT "$PPID") </dev/null >/dev/null 2>&1 &
          kill -INT $$ ;;
      esac ;;
  esac
done
exec '{ffprobe}' "$@"
"#,
            checking = checking.display(),
            ffprobe = common::tools().ffprobe.display(),
        );
        let ffprobe = dir.join("ffprobe");
        common::write_script(&ffprobe, &script);
        Self { dir, checking }
    }

    /// Wait until the job's check of its output has started.
    fn wait_for_check(&self, job: &mut Job) {
        let deadline = Instant::now() + PATIENCE;
        while !self.checking.exists() {
            if let Ok(Some(status)) = job.child.try_wait() {
                panic!("the job ended ({status}) before its check");
            }
            assert!(Instant::now() < deadline, "the check never started");
            thread::sleep(Duration::from_millis(10));
        }
    }
}

#[test]
fn run_streams_ndjson_and_exits_zero() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let result = kinolift(&[
        "run",
        "--model",
        "none",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--json",
    ]);
    assert!(result.status.success(), "{}", stderr(&result));
    let events = json_lines(&result);
    assert_eq!(events[1]["event"], "stage", "{events:?}");
    let last = checked_stream(&events);
    assert_eq!(last["event"], "done", "{last}");
    assert_eq!(last["verify"]["ok"], true);
    assert_eq!(last["frames"], 60);
    assert!(last["flush_s"].as_f64().is_some_and(|s| s >= 0.0), "{last}");
    assert!(last["render_s"].as_f64().is_some_and(|s| s > 0.0), "{last}");
    assert!(
        last["steady_fps"].as_f64().is_some_and(|f| f > 0.0),
        "{last}"
    );
    assert!(out.exists());
    assert_eq!(names(dir.path()), ["cfr.mp4", "out.mkv"], "nothing else");
}

#[test]
fn run_for_people_shows_the_plan_and_the_result() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let result = kinolift(&[
        "run",
        "--model",
        "none",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
    ]);
    assert!(result.status.success(), "{}", stderr(&result));
    assert!(result.stdout.is_empty(), "people's output goes to stderr");
    let text = stderr(&result);
    for expected in [
        "Reading…",
        "Rendering…",
        "Source",
        "Plan",
        "60 frames",
        "Output",
        "✓ Verified: 60 frames",
        "Done in",
        "rendering took",
    ] {
        assert!(text.contains(expected), "{expected:?} missing:\n{text}");
    }
}

#[test]
fn failures_have_codes_and_exit_one() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("taken.mkv");
    std::fs::write(&out, b"x").unwrap();
    let result = kinolift(&[
        "run",
        "--model",
        "none",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(result.status.code(), Some(1));
    let events = json_lines(&result);
    assert_eq!(events.len(), 2, "hello and failed: {events:?}");
    let failed = checked_stream(&events);
    assert_eq!(failed["event"], "failed");
    assert_eq!(failed["code"], "output_exists");
    assert!(
        failed["hint"]
            .as_str()
            .is_some_and(|h| h.contains("--overwrite")),
        "the CLI's advice names its options: {failed}"
    );

    let missing = kinolift(&[
        "run",
        "--model",
        "none",
        "/definitely/not/here.mp4",
        "-o",
        out.to_str().unwrap(),
    ]);
    assert_eq!(missing.status.code(), Some(1));
    let text = stderr(&missing);
    assert!(
        text.contains("Failed:") && text.contains("code: input_not_found"),
        "{text}"
    );

    let nowhere = dir.path().join("no/such/folder/out.mkv");
    let result = kinolift(&[
        "run",
        "--model",
        "none",
        src.to_str().unwrap(),
        "-o",
        nowhere.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(result.status.code(), Some(1));
    let events = json_lines(&result);
    assert_eq!(checked_stream(&events)["code"], "output_folder_missing");
}

#[test]
fn bad_arguments_exit_two() {
    for args in [
        &["run", "x.mp4", "--codec", "mpeg4"][..],
        &["run", "x.mp4", "--model", "none", "--device", "cpu"],
        &["run", "x.mp4", "-m", "none", "--tile", "256"],
        &["run", "x.mp4", "-m", "x", "--concurrency", "9"],
        &["run", "x.mp4", "-m", "x", "--precision", "int8"],
        &["run", "x.mp4", "--scale", "2", "--to", "4k"],
        &["run", "x.mp4", "--scale", "8"],
        &["run", "x.mp4", "--to", "1080i"],
        &["run", "x.mp4", "--denoise", "2"],
    ] {
        let result = kinolift(args);
        assert_eq!(
            result.status.code(),
            Some(2),
            "{args:?}: {}",
            stderr(&result)
        );
    }
}

/// `--denoise` with a model that has no weak-denoise twin is a wrong
/// command line that names the models that take it; with one that has a
/// twin it goes through.
#[test]
fn denoise_needs_a_model_that_takes_it() {
    let dir = tempfile::tempdir().unwrap();
    let models = dir.path().join("models");
    model_pack(&models, "realesr-animevideov3-x2");
    let twin = model_pack(&models, "twin-x2");
    let general = model_pack(&models, "denoising-x2");
    // A sidecar that names its twin; both record the hash of the network
    // they share, so the two can be blended.
    let network =
        r#""param_sha256": "dd2e10b22b36e5dc9d1dba77e3b36b5d35aef7119e006b7224343e567feea79c""#;
    let record = |sidecar: &Path, extra: &str| {
        let text = std::fs::read_to_string(sidecar).unwrap().replace(
            r#""license": "MIT""#,
            &format!(r#""license": "MIT", {network}{extra}"#),
        );
        std::fs::write(sidecar, text).unwrap();
    };
    record(&twin, "");
    record(
        &general,
        r#", "denoise": {"weak": "twin-x2", "default": 0.5}"#,
    );
    let models = models.to_str().unwrap();
    let run = |model: &str| {
        kinolift(&[
            "run",
            "x.mp4",
            "--models-dir",
            models,
            "-m",
            model,
            "--denoise",
            "0.3",
        ])
    };
    let anime = run("anime");
    assert_eq!(anime.status.code(), Some(2), "{}", stderr(&anime));
    let text = stderr(&anime);
    assert!(text.contains("anime has none"), "{text}");
    assert!(text.contains("denoising-x2"), "the models that can: {text}");
    // The check passes; what fails is the missing source.
    let fine = run("denoising-x2");
    assert_eq!(fine.status.code(), Some(1), "{}", stderr(&fine));
    let listing: Value =
        serde_json::from_slice(&kinolift(&["models", "--json", "--models-dir", models]).stdout)
            .unwrap();
    let found = listing["models"].as_array().unwrap();
    let denoising = found.iter().find(|m| m["name"] == "denoising-x2").unwrap();
    assert_eq!(denoising["denoise"], true, "{denoising}");
    let families = listing["aliases"].as_array().unwrap();
    assert_eq!(families[0]["name"], "general");
    assert_eq!(families[0]["default"], true);
    let anime = families.iter().find(|f| f["name"] == "anime").unwrap();
    assert!(
        anime["installed"]
            .as_array()
            .unwrap()
            .contains(&Value::from("realesr-animevideov3-x2")),
        "{anime}"
    );
}

#[test]
fn help_is_accurate() {
    for args in [&["--help"][..], &["run", "--help"]] {
        let text = stdout(&kinolift(args));
        for expected in ["Exit codes:", "130", "verification", "--ffmpeg-dir"] {
            assert!(
                text.contains(expected),
                "{args:?}: {expected:?} missing:\n{text}"
            );
        }
        let env = text
            .find("KINOLIFT_FFMPEG_DIR")
            .expect("the variable is named");
        assert!(
            text[env..].contains("PATH"),
            "the variable is searched before the PATH:\n{text}"
        );
    }
    let run = stdout(&kinolift(&["run", "--help"]));
    for expected in [
        "--concurrency",
        "--precision",
        "fp16-storage",
        "--verbose",
        // What auto picks on a GPU, and that FFmpeg is the user's to install.
        "fp16 storage with fp32 arithmetic",
        // The default model and size, and how to change them.
        "Default: general",
        "--scale",
        "--to",
        "--denoise",
        "kept within 4K",
        "does not include FFmpeg",
        "7.1 or newer",
    ] {
        assert!(run.contains(expected), "{expected} missing:\n{run}");
    }
    // The models are not made for fp16 arithmetic: it is less accurate.
    assert!(!run.contains("made for"), "{run}");
}

#[test]
fn probe_json_is_the_full_card_or_an_error_document() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::rich_mkv(dir.path());
    let result = kinolift(&["probe", src.to_str().unwrap(), "--json"]);
    assert!(result.status.success());
    let card: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(card["video"]["width"], 320);
    assert_eq!(card["audio"][0]["language"], "tur");
    assert!(card["chapters"].as_array().is_some_and(|c| !c.is_empty()));

    let human = kinolift(&["probe", src.to_str().unwrap()]);
    let text = stdout(&human);
    assert!(
        text.contains("Video") && text.contains("Audio") && text.contains("Subtitle"),
        "{text}"
    );

    let text_file = dir.path().join("notes.mp4");
    std::fs::write(&text_file, "not a video at all\n").unwrap();
    for (path, code) in [
        (text_file.to_str().unwrap(), "input_unreadable"),
        ("/definitely/not/here.mp4", "input_not_found"),
    ] {
        let result = kinolift(&["probe", path, "--json"]);
        assert_eq!(result.status.code(), Some(1));
        let doc: Value = serde_json::from_slice(&result.stdout)
            .unwrap_or_else(|e| panic!("one JSON document ({e}): {}", stdout(&result)));
        assert_eq!(doc["error"]["code"], code, "{doc}");
        assert!(doc["error"]["message"].is_string());
    }
}

/// A Matroska file in `dir` with two video streams at 10 fps: 96×64 and
/// 5 frames (stream 0, the default), 64×48 and 8 frames (stream 1).
fn two_video_streams(dir: &Path) -> PathBuf {
    let src = dir.join("two.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=96x64:rate=10:duration=0.5",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x48:rate=10:duration=0.8",
        "-map",
        "0:v",
        "-map",
        "1:v",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        src.to_str().unwrap(),
    ]);
    src
}

/// Of several video streams, the one chosen is named, and under it the
/// option that chooses another, by `probe` and by `run` alike.
#[test]
fn the_choice_of_a_video_stream_names_the_option_that_changes_it() {
    let dir = tempfile::tempdir().unwrap();
    let src = two_video_streams(dir.path());
    let path = src.to_str().unwrap();
    let names_the_option = |text: &str| {
        text.lines()
            .skip_while(|l| !l.contains("video streams"))
            .nth(1)
            .is_some_and(|advice| advice.contains("--video-stream N"))
    };
    let text = stdout(&kinolift(&["probe", path]));
    assert!(names_the_option(&text), "{text}");
    let out = dir.path().join("first.mkv");
    let run = kinolift(&[
        "run",
        path,
        "-o",
        out.to_str().unwrap(),
        "--codec",
        "ffv1",
        "--model",
        "none",
    ]);
    assert_eq!(run.status.code(), Some(0), "{}", stderr(&run));
    assert!(names_the_option(&stderr(&run)), "{}", stderr(&run));
}

/// `--video-stream` names the stream that `probe` describes and `run`
/// restores; a stream the file does not have is refused by its index,
/// before anything is written.
#[test]
fn video_stream_chooses_the_stream_to_probe_and_restore() {
    let dir = tempfile::tempdir().unwrap();
    let src = two_video_streams(dir.path());
    let path = src.to_str().unwrap();
    let size = |video: &Value| {
        (
            video["index"].as_u64(),
            video["width"].as_u64(),
            video["height"].as_u64(),
        )
    };
    let card = |extra: &[&str]| -> Value {
        let mut args = vec!["probe", path, "--json"];
        args.extend(extra);
        let result = kinolift(&args);
        assert!(result.status.success(), "{}", stderr(&result));
        serde_json::from_slice(&result.stdout).unwrap()
    };

    assert_eq!(size(&card(&[])["video"]), (Some(0), Some(96), Some(64)));
    let second = card(&["--video-stream", "1"]);
    assert_eq!(size(&second["video"]), (Some(1), Some(64), Some(48)));
    assert!(
        second["others"]
            .as_array()
            .is_some_and(|o| o.iter().any(|s| s["index"] == 0 && s["kind"] == "video")),
        "the other video stream is listed: {second}"
    );
    let text = stdout(&kinolift(&["probe", path, "--video-stream", "1"]));
    let video = text.lines().find(|l| l.starts_with("Video")).unwrap_or("");
    assert!(
        video.contains("#1 h264") && video.contains("64×48"),
        "{text}"
    );

    let out = dir.path().join("second.mkv");
    let result = kinolift(&[
        "run",
        "--model",
        "none",
        path,
        "-o",
        out.to_str().unwrap(),
        "--codec",
        "ffv1",
        "--json",
        "--video-stream",
        "1",
    ]);
    assert_eq!(result.status.code(), Some(0), "{}", stderr(&result));
    let events = json_lines(&result);
    assert_eq!(checked_stream(&events)["event"], "done");
    // Every stage works on stream 1: the analysis counts its frames, the
    // decoder and the encoder keep its size, and the check compares the
    // output with it (stream 0 has 5 frames).
    let plan = events.iter().find(|e| e["event"] == "plan").unwrap();
    let shape = ["input_width", "output_width", "output_height", "frames"].map(|k| &plan[k]);
    assert_eq!(shape, [64, 64, 48, 8].map(Value::from).each_ref(), "{plan}");
    let written = common::stream_info(&out, "v", "width,height");
    assert!(
        written.contains("width=64") && written.contains("height=48"),
        "{written}"
    );

    let message = format!("{path} has no video stream with index 7");
    // The advice names the option that fixes it.
    let hint_names_the_option =
        |hint: &Value| hint.as_str().is_some_and(|h| h.contains("--video-stream"));
    let probe = kinolift(&["probe", path, "--video-stream", "7", "--json"]);
    assert_eq!(probe.status.code(), Some(1), "{}", stderr(&probe));
    let doc: Value = serde_json::from_slice(&probe.stdout).unwrap();
    assert_eq!(doc["error"]["code"], "video_stream_not_found", "{doc}");
    assert_eq!(doc["error"]["message"], message.as_str(), "{doc}");
    assert!(hint_names_the_option(&doc["error"]["hint"]), "{doc}");

    let nothing = dir.path().join("seventh.mkv");
    let run = kinolift(&[
        "run",
        "--model",
        "none",
        path,
        "-o",
        nothing.to_str().unwrap(),
        "--json",
        "--video-stream",
        "7",
    ]);
    assert_eq!(run.status.code(), Some(1), "{}", stderr(&run));
    let events = json_lines(&run);
    let failed = checked_stream(&events);
    assert_eq!(failed["code"], "video_stream_not_found", "{failed}");
    assert_eq!(failed["message"], message.as_str(), "{failed}");
    assert!(hint_names_the_option(&failed["hint"]), "{failed}");
    assert!(
        !events.iter().any(|e| e["event"] == "plan"),
        "refused before planning: {events:?}"
    );
    assert_eq!(
        names(dir.path()),
        ["second.mkv", "two.mkv"],
        "nothing was written for stream 7"
    );
}

/// A model pack in `dir`, as the catalog finds it; returns its sidecar.
fn model_pack(dir: &Path, name: &str) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join(format!("{name}.param")), b"7767517\n0 0\n").unwrap();
    std::fs::write(dir.join(format!("{name}.bin")), [0u8; 16]).unwrap();
    let sidecar = dir.join(format!("{name}.json"));
    std::fs::write(
        &sidecar,
        format!(
            r#"{{"schema": 1, "name": "{name}", "param": "{name}.param", "bin": "{name}.bin",
               "scale": 2, "input_blob": "data", "output_blob": "output", "license": "MIT"}}"#
        ),
    )
    .unwrap();
    sidecar
}

/// The model named `name` in a doctor report.
fn model_entry<'a>(report: &'a Value, name: &str) -> &'a Value {
    let found = report["models"]["found"].as_array().unwrap();
    found
        .iter()
        .find(|m| m["name"] == name)
        .unwrap_or_else(|| panic!("{name} is not listed: {found:?}"))
}

#[test]
fn doctor_json_lists_working_encoders_and_only_the_fast_tier() {
    let models = tempfile::tempdir().unwrap();
    let sidecar = model_pack(&models.path().join("pack"), "alpha-x2");
    let result = kinolift(&[
        "doctor",
        "--json",
        "--models-dir",
        models.path().to_str().unwrap(),
    ]);
    assert!(result.status.success(), "{}", stderr(&result));
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    let model = model_entry(&report, "alpha-x2");
    assert_eq!(
        model["sidecar"],
        kinolift_engine::paths::canonicalize(&sidecar)
            .unwrap()
            .to_str()
            .unwrap(),
        "without --redact, paths are exact"
    );
    assert!(model.get("bin_sha256").is_none(), "{model}");
    let encoders = report["encoders"].as_array().unwrap();
    assert!(
        encoders
            .iter()
            .any(|e| e["name"] == "ffv1" && e["works"] == true),
        "FFV1 is in every FFmpeg build: {report}"
    );
    assert_eq!(report["ffmpeg"]["ok"], true);
    assert!(report["ffmpeg"]["version"].is_string());
    assert_eq!(report["tiers"]["fast"]["implemented"], true);
    assert_eq!(report["tiers"]["quality"]["implemented"], false);
    assert_eq!(report["tiers"]["quality"]["planned"], true);
    let rec = &report["recommendation"];
    assert!(rec.get("primary").is_none() && rec.get("quality_default").is_none());
    let devices = rec["devices"].as_array().unwrap();
    assert!(devices.iter().any(|d| d["select"] == "cpu"), "{rec}");
    for device in devices {
        assert!(device["fast"]["backend"].is_string(), "{device}");
    }
    let mut quality = Vec::new();
    values_of(&report, "quality", &mut quality);
    assert_eq!(
        quality,
        [&report["tiers"]["quality"]],
        "only listed as planned"
    );
    let text = stdout(&result);
    assert!(!text.contains("SeedVR2") && !text.contains("quality_default"));
    assert_eq!(report["redacted"], false);
    ncnn_lists_the_devices_the_check_lists(&report);

    let human = kinolift(&["doctor"]);
    assert!(human.status.success());
    let text = stdout(&human);
    assert!(text.contains("planned, not in this version"), "{text}");
    assert!(!text.contains("SeedVR2"), "{text}");
    assert!(!text.contains("default for quality"), "{text}");
    assert!(
        text.contains("cpu "),
        "devices are named as --device takes them: {text}"
    );
}

/// A model of the same name in a later folder is not used: `models` and
/// `doctor` list it as passed over for the first, never as a model that
/// cannot be used.
#[test]
fn a_model_hidden_by_one_of_the_same_name_is_listed_as_not_used() {
    let root = tempfile::tempdir().unwrap();
    let (first_dir, second_dir) = (root.path().join("first"), root.path().join("second"));
    // The catalog shows canonical paths as people write them (on Windows, never `\\?\`).
    let first = kinolift_engine::paths::canonicalize(&model_pack(&first_dir, "alpha-x2")).unwrap();
    let second =
        kinolift_engine::paths::canonicalize(&model_pack(&second_dir, "alpha-x2")).unwrap();
    let dirs = [
        "--models-dir",
        first_dir.to_str().unwrap(),
        "--models-dir",
        second_dir.to_str().unwrap(),
    ];
    let run = |args: &[&str]| {
        let result = command(&[args, &dirs[..]].concat())
            .env_remove("KINOLIFT_MODELS")
            .output()
            .unwrap();
        assert!(result.status.success(), "{}", stderr(&result));
        result
    };
    let line = format!(
        "· {} not used: {} comes first",
        second.display(),
        first.display()
    );

    for (args, listing) in [
        (&["models", "--json"][..], ""),
        (&["doctor", "--json"][..], "/models"),
    ] {
        let report: Value = serde_json::from_slice(&run(args).stdout).unwrap();
        let listing = report.pointer(listing).unwrap();
        let shadowed = &listing["shadowed"];
        assert_eq!(
            shadowed,
            &serde_json::json!([{
                "name": "alpha-x2",
                "sidecar": second.to_str().unwrap(),
                "used": first.to_str().unwrap(),
            }]),
            "{args:?}: {listing}"
        );
        assert_eq!(listing["problems"], serde_json::json!([]), "{args:?}");
        let models = if args[0] == "doctor" {
            &listing["found"]
        } else {
            &listing["models"]
        };
        let alpha: Vec<&Value> = models
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["name"] == "alpha-x2")
            .collect();
        assert_eq!(alpha.len(), 1, "{args:?}: {models}");
        assert_eq!(alpha[0]["sidecar"], first.to_str().unwrap(), "{args:?}");
    }
    // doctor writes the home folder as `~`, as its report is made to be shared; on Windows the
    // temporary folder is inside it.
    let shared = {
        let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
        let home = std::env::var_os(var)
            .filter(|h| !h.is_empty())
            .and_then(|h| kinolift_engine::paths::canonicalize(Path::new(&h)).ok());
        match home {
            Some(home) => line.replace(&home.display().to_string(), "~"),
            None => line.clone(),
        }
    };
    for (args, line) in [(&["models"][..], &line), (&["doctor"][..], &shared)] {
        let text = stdout(&run(args));
        assert!(
            text.contains(line.as_str()),
            "{args:?}: {line:?} missing:\n{text}"
        );
        assert!(!text.contains("cannot be used"), "{args:?}:\n{text}");
    }
}

/// ncnn, which runs the models, lists the Vulkan devices the hardware check
/// lists, at the same indices, so that each `gpu:N` doctor shows is the
/// device `--device gpu:N` runs on. It is not asked without a driver.
fn ncnn_lists_the_devices_the_check_lists(report: &Value) {
    let ncnn = &report["ncnn_devices"];
    if report["vulkan_driver"]["ok"] != true {
        assert!(ncnn.is_null(), "{ncnn}");
        return;
    }
    let indices: std::collections::BTreeSet<u64> = report["hardware"]["gpus"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|g| g["vulkan"]["index"].as_u64())
        .collect();
    assert_eq!(ncnn["ok"], true, "{ncnn}");
    assert_eq!(ncnn["mismatches"], serde_json::json!([]), "{ncnn}");
    assert_eq!(ncnn["listed"], indices.len(), "{ncnn}");
}

/// `kinolift doctor` checks the Vulkan driver jobs load: when it cannot be
/// used, the report lists no Vulkan device, as jobs have none, and says why
/// and what to do.
#[test]
fn doctor_probes_the_vulkan_driver_jobs_load() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing-vulkan-driver");
    let doctor = |args: &[&str]| {
        command(args)
            .env("KINOLIFT_VULKAN_DRIVER", &missing)
            .output()
            .unwrap()
    };
    let result = doctor(&["doctor", "--json"]);
    assert!(result.status.success(), "{}", stderr(&result));
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();

    let hw = &report["hardware"];
    assert!(hw["vulkan_library"].is_null(), "{hw}");
    let warnings = hw["warnings"].as_array().unwrap();
    assert!(
        warnings.iter().any(|w| w["source"] == "vulkan"
            && w["code"] == "library_not_found"
            && w["message"]
                .as_str()
                .is_some_and(|m| m.contains(missing.to_str().unwrap()))),
        "{warnings:?}"
    );
    for gpu in hw["gpus"].as_array().unwrap() {
        assert!(gpu["vulkan"].is_null(), "{gpu}");
    }
    ncnn_lists_the_devices_the_check_lists(&report);

    let driver = &report["vulkan_driver"];
    assert_eq!(driver["ok"], false, "{driver}");
    assert!(
        driver["path"].is_null() && driver["source"].is_null(),
        "{driver}"
    );
    assert_eq!(driver["error"]["code"], "vulkan_unavailable", "{driver}");
    let message = driver["error"]["message"].as_str().unwrap();
    assert!(message.contains(missing.to_str().unwrap()), "{message}");
    let hint = driver["error"]["hint"].as_str().unwrap();
    assert!(hint.contains("absolute path"), "{hint}");
    assert_eq!(driver["searched"][0]["source"], "environment", "{driver}");
    assert_eq!(driver["searched"][0]["status"], "missing", "{driver}");

    let text = stdout(&doctor(&["doctor"]));
    assert!(
        text.contains(&format!("{} (missing)", missing.display())),
        "{text}"
    );
    assert!(text.contains(hint), "{text}");
    // Said once: the hardware check's warning about the same file is left
    // out of the text.
    assert_eq!(text.matches(missing.to_str().unwrap()).count(), 1, "{text}");
}

/// On macOS, `kinolift doctor` probes the `MoltenVK` jobs load, whether it
/// is named or found.
#[cfg(target_os = "macos")]
#[test]
fn doctor_probes_the_moltenvk_jobs_load() {
    let Some(moltenvk) = dev_moltenvk() else {
        return;
    };
    let doctor = |driver: Option<&Path>| -> Value {
        let mut cmd = command(&["doctor", "--json"]);
        match driver {
            Some(driver) => cmd.env("KINOLIFT_VULKAN_DRIVER", driver),
            None => cmd.env_remove("KINOLIFT_VULKAN_DRIVER"),
        };
        let result = cmd.output().unwrap();
        assert!(result.status.success(), "{}", stderr(&result));
        serde_json::from_slice(&result.stdout).unwrap()
    };
    let real = |path: &Value| {
        let path = path
            .as_str()
            .unwrap_or_else(|| panic!("not a path: {path}"));
        Path::new(path).canonicalize().unwrap()
    };

    let named = doctor(Some(&moltenvk));
    let library = &named["hardware"]["vulkan_library"];
    assert_eq!(
        real(&library["path"]),
        moltenvk.canonicalize().unwrap(),
        "{library}"
    );
    assert_eq!(library["found_by"], "explicit", "{library}");
    assert_eq!(named["vulkan_driver"]["source"], "environment");
    if live() {
        let gpus = named["hardware"]["gpus"].as_array().unwrap();
        assert!(gpus.iter().any(|g| !g["vulkan"].is_null()), "{gpus:?}");
        assert!(named["ncnn_devices"]["listed"].as_u64() > Some(0));
    }
    ncnn_lists_the_devices_the_check_lists(&named);

    let found = doctor(None);
    let driver = &found["vulkan_driver"];
    assert_eq!(driver["ok"], true, "{driver}");
    ncnn_lists_the_devices_the_check_lists(&found);
    assert_eq!(
        real(&found["hardware"]["vulkan_library"]["path"]),
        real(&driver["path"]),
        "the hardware check probes the driver jobs load"
    );

    // The text says so, and names every Vulkan device as --device takes it.
    let result = command(&["doctor"])
        .env_remove("KINOLIFT_VULKAN_DRIVER")
        .output()
        .unwrap();
    let text = stdout(&result);
    assert!(
        text.contains("GPUs listed through it (a driver used directly, named by Kinolift)"),
        "{text}"
    );
    let gpus = found["hardware"]["gpus"].as_array().unwrap();
    for vulkan in gpus.iter().map(|g| &g["vulkan"]).filter(|v| !v.is_null()) {
        let label = format!("  gpu:{} ", vulkan["index"]);
        assert!(text.contains(&label), "{label:?} missing:\n{text}");
    }
    assert!(!text.contains("lists other Vulkan devices"), "{text}");
}

/// On Windows, nothing is loaded from the folder Kinolift is started from:
/// not the Vulkan loader or driver, and none of their libraries.
#[cfg(windows)]
#[test]
fn doctor_loads_no_vulkan_library_from_the_current_directory() {
    let dir = tempfile::tempdir().unwrap();
    // Not a library at all: loading it could only fail.
    std::fs::write(dir.path().join("vulkan-1.dll"), b"not a library").unwrap();
    // The usual search, which ends in the current directory if anything
    // lets it.
    let result = command(&["doctor", "--json"])
        .current_dir(dir.path())
        .env_remove("KINOLIFT_VULKAN_DRIVER")
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", stderr(&result));
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    let library = &report["hardware"]["vulkan_library"];
    if let Some(path) = library["path"].as_str() {
        let folder = dir.path().canonicalize().unwrap();
        let loaded = Path::new(path);
        assert!(
            !loaded.starts_with(dir.path())
                && !loaded.canonicalize().is_ok_and(|p| p.starts_with(&folder)),
            "{library}"
        );
    }
}

/// `path` as given (perhaps through the short 8.3 names Windows temporary
/// folders often have) and as it resolves, verbatim (`\\?\C:\...`) and plain.
fn spellings(path: &Path) -> [String; 3] {
    let real = path.canonicalize().unwrap();
    let plain = kinolift_engine::paths::plain(&real);
    [path, &real, &plain].map(|p| p.to_str().unwrap().to_string())
}

#[test]
fn doctor_redact_leaves_out_identifiers_and_the_home_folder() {
    // The user, whose home folder has their name, as it usually does.
    const USER: &str = "kinolift-sharer";
    let root = tempfile::tempdir().unwrap();
    let home = root.path().join(USER);
    let models = home.join("my models");
    let alpha = model_pack(&models.join("pack"), "alpha-x2");
    let elsewhere = tempfile::tempdir().unwrap();
    let shared = elsewhere.path().join("srv").join("models");
    let beta = model_pack(&shared, "beta-x2");
    std::fs::write(shared.join("broken.json"), "{").unwrap();
    // A folder named after the user, outside the home folder: the last
    // name of its path is the user's.
    let named = elsewhere.path().join(USER);
    std::fs::create_dir(&named).unwrap();
    let doctor = |args: &[&str]| {
        let mut all = vec!["doctor", "--redact"];
        all.extend_from_slice(args);
        for dir in [&models, &shared, &named] {
            all.extend(["--models-dir", dir.to_str().unwrap()]);
        }
        command(&all)
            .env("HOME", &home)
            .env("USERPROFILE", &home)
            .env("USER", USER)
            .env("LOGNAME", USER)
            .env("USERNAME", USER)
            .env_remove("SUDO_USER")
            .output()
            .unwrap()
    };
    // What no part of a shared report may name.
    let private: Vec<String> = [spellings(&home), spellings(elsewhere.path())]
        .concat()
        .into_iter()
        .chain([USER.to_string()])
        .collect();

    // For people too, every path keeps only its last name.
    let text = doctor(&[]);
    assert!(text.status.success(), "{}", stderr(&text));
    let text = stdout(&text);
    assert!(
        text.contains("…/broken.json") || text.contains("…\\broken.json"),
        "{text}"
    );
    assert!(!text.contains(shared.to_str().unwrap()), "{text}");
    for name in &private {
        assert!(!text.contains(name), "{name} is named:\n{text}");
    }

    let result = doctor(&["--json"]);
    assert!(result.status.success(), "{}", stderr(&result));
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["redacted"], true);
    assert_eq!(report["hardware"]["redacted"], true);
    for key in [
        "uuid",
        "device_uuid",
        "luid",
        "registry_id",
        "bus_id",
        "pci_bus",
    ] {
        let mut found = Vec::new();
        values_of(&report, key, &mut found);
        assert!(found.is_empty(), "{key} is not redacted: {found:?}");
    }
    let mut texts = Vec::new();
    strings(&report, "", &mut texts);
    for (key, text) in &texts {
        for name in &private {
            assert!(!text.contains(name), "{key}: {text} names {name}");
        }
    }
    let dirs = report["models"]["dirs"].as_array().unwrap();
    assert!(
        dirs.iter()
            .any(|d| d == "~/my models" || d == "~\\my models"),
        "{dirs:?}"
    );

    // Paths outside the home folder keep only their last name, unless that
    // is the user's.
    assert!(
        dirs.iter().any(|d| d == "…/models" || d == "…\\models"),
        "{dirs:?}"
    );
    assert!(
        dirs.iter().any(|d| d == "…/<user>" || d == "…\\<user>"),
        "{dirs:?}"
    );
    if report["ffmpeg"]["ok"] == true {
        let ffmpeg = report["ffmpeg"]["ffmpeg"].as_str().unwrap();
        assert!(
            ffmpeg.starts_with('…') && ffmpeg.contains("ffmpeg"),
            "{ffmpeg}"
        );
    }

    // Models are named by their files and what is in them.
    for (name, sidecar) in [("alpha-x2", &alpha), ("beta-x2", &beta)] {
        let model = model_entry(&report, name);
        assert_eq!(model["sidecar"], format!("{name}.json"), "{model}");
        for (key, file) in [("param_sha256", "param"), ("bin_sha256", "bin")] {
            let weights = sidecar.with_extension(file);
            let hash = kinolift_ncnn::spec::sha256_file(&weights).unwrap();
            assert_eq!(model[key], hash.as_str(), "{model}");
        }
    }
}

/// An empty or relative `PATH` entry means the current directory, usually
/// the folder that holds the videos: an `ffmpeg` planted there never runs.
#[cfg(unix)]
#[test]
fn no_ffmpeg_runs_from_the_current_directory() {
    let dir = tempfile::tempdir().unwrap();
    let marker = dir.path().join("planted-ran");
    for tool in ["ffmpeg", "ffprobe"] {
        let script = dir.path().join(tool);
        common::write_script(
            &script,
            &format!(
                "#!/bin/sh\necho \"$0 $*\" >> '{}'\nexit 1\n",
                marker.display()
            ),
        );
    }
    // A leading empty entry, `.`, and a trailing empty entry.
    for path in [":/usr/bin:/bin", "/usr/bin:.:/bin", "/usr/bin:/bin:"] {
        let doctor = command(&["doctor", "--json"])
            .current_dir(dir.path())
            .env("PATH", path)
            .env_remove("KINOLIFT_FFMPEG_DIR")
            .output()
            .unwrap();
        assert!(
            !marker.exists(),
            "PATH={path}: {}",
            std::fs::read_to_string(&marker).unwrap_or_default()
        );
        let report: Value = serde_json::from_slice(&doctor.stdout).unwrap();
        assert_eq!(
            report["ffmpeg"]["error"]["code"], "ffmpeg_not_found",
            "PATH={path}: {}",
            report["ffmpeg"]
        );
    }
}

#[test]
fn without_ffmpeg_every_command_says_so() {
    let empty = tempfile::tempdir().unwrap();
    let dir = empty.path().to_str().unwrap();

    let run = kinolift(&["run", "in.mp4", "--json", "--ffmpeg-dir", dir]);
    assert_eq!(run.status.code(), Some(1));
    let events = json_lines(&run);
    assert_eq!(events.len(), 2, "{events:?}");
    let failed = checked_stream(&events);
    assert_eq!(failed["code"], "ffmpeg_not_found");
    assert!(
        failed["hint"]
            .as_str()
            .is_some_and(|h| h.contains("--ffmpeg-dir")),
        "{failed}"
    );

    let human = kinolift(&["run", "in.mp4", "--ffmpeg-dir", dir]);
    assert_eq!(human.status.code(), Some(1));
    assert!(
        stderr(&human).contains("--ffmpeg-dir"),
        "{}",
        stderr(&human)
    );

    let probe = kinolift(&["probe", "in.mp4", "--json", "--ffmpeg-dir", dir]);
    assert_eq!(probe.status.code(), Some(1));
    let doc: Value = serde_json::from_slice(&probe.stdout).unwrap();
    assert_eq!(doc["error"]["code"], "ffmpeg_not_found");

    let doctor = kinolift(&["doctor", "--json", "--ffmpeg-dir", dir]);
    assert_eq!(doctor.status.code(), Some(1), "no job could run");
    let report: Value = serde_json::from_slice(&doctor.stdout).unwrap();
    assert_eq!(report["ffmpeg"]["ok"], false);
    assert_eq!(report["ffmpeg"]["error"]["code"], "ffmpeg_not_found");
    assert!(report["hardware"]["cpu"].is_object(), "the rest still runs");
    assert_eq!(report["encoders"], Value::Array(Vec::new()));
}

/// An FFmpeg that does not run at all (a package update replaced its
/// libraries) is called broken, with advice that names --ffmpeg-dir.
#[cfg(unix)]
#[test]
fn a_broken_ffmpeg_is_named_as_such() {
    let broken = tempfile::tempdir().unwrap();
    for tool in ["ffmpeg", "ffprobe"] {
        let path = broken.path().join(tool);
        common::write_script(&path, "#!/bin/sh\nexit 1\n");
    }
    let dir = broken.path().to_str().unwrap();
    let run = kinolift(&["run", "in.mp4", "--json", "--ffmpeg-dir", dir]);
    assert_eq!(run.status.code(), Some(1));
    let events = json_lines(&run);
    let failed = checked_stream(&events);
    assert_eq!(failed["code"], "ffmpeg_unusable", "{failed}");
    assert!(
        failed["message"]
            .as_str()
            .is_some_and(|m| m.contains("it printed nothing")),
        "{failed}"
    );
    assert!(
        failed["hint"]
            .as_str()
            .is_some_and(|h| h.contains("--ffmpeg-dir") && !h.contains("disk")),
        "{failed}"
    );
}

#[test]
fn logs_go_to_stderr_and_leave_the_event_stream_alone() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let result = kinolift(&[
        "run",
        "--model",
        "none",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--json",
        "-vvv",
    ]);
    assert!(result.status.success(), "{}", stderr(&result));
    let events = json_lines(&result);
    assert_eq!(checked_stream(&events)["event"], "done");
    let log = stderr(&result);
    assert!(log.contains("debug [kinolift_media"), "{log}");
}

/// ncnn's own log lines go to the log under `kinolift::ncnn`, at their
/// level: the Vulkan device table it prints as it starts is a debug line,
/// shown with `-vv` and not by default.
#[test]
fn ncnn_logs_its_lines_at_their_level() {
    let Some(model) = dev_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = tiny_mp4(dir.path());
    let run = |verbose: &[&str]| {
        run_model(&src, &model, Some("gpu"), dir.path())
            .args(verbose)
            .output()
            .unwrap()
    };
    let table = |log: &str| -> Vec<String> {
        log.lines()
            .filter(|l| l.contains("queueC="))
            .map(str::to_string)
            .collect()
    };

    let loud = run(&["-vv"]);
    if !loud.status.success() && !live() {
        eprintln!("SKIP: no GPU to run on: {}", stderr(&loud));
        return;
    }
    assert_eq!(loud.status.code(), Some(0), "{}", stderr(&loud));
    let lines = table(&stderr(&loud));
    assert!(!lines.is_empty(), "no device table:\n{}", stderr(&loud));
    for line in &lines {
        assert!(line.starts_with("debug [kinolift::ncnn] "), "{line}");
    }

    let quiet = run(&["--overwrite"]);
    assert_eq!(quiet.status.code(), Some(0), "{}", stderr(&quiet));
    let log = stderr(&quiet);
    assert!(table(&log).is_empty(), "{log}");
    assert!(!log.contains("kinolift::ncnn"), "{log}");
}

/// Names FFmpeg would read as a protocol (anything before the first `:`
/// that could be a URL scheme) or an option (a leading `-`) are files when
/// given relative to the current directory, as people type them.
#[test]
fn relative_names_ffmpeg_would_misread_are_files() {
    let dir = tempfile::tempdir().unwrap();
    let src = tiny_mp4(dir.path());
    let mut names = vec!["-x.mp4"];
    if cfg!(unix) {
        // Not valid in Windows file names.
        names.extend(["2024-01-01T10:30:00.mp4", "a:b.mp4", "pipe:0.mp4"]);
    }
    for name in names {
        std::fs::copy(&src, dir.path().join(name)).unwrap();
        let probe = command(&["probe", "--json", "--", name])
            .current_dir(dir.path())
            .output()
            .unwrap();
        assert!(probe.status.success(), "{name}: {}", stdout(&probe));
        let card: Value = serde_json::from_slice(&probe.stdout).unwrap();
        assert_eq!(card["video"]["width"], 64, "{name}: {card}");

        let out = format!("restored-{}.mkv", name.replace(':', "_"));
        let run = command(&["run", "--json", "--model", "none", "-o", &out, "--", name])
            .current_dir(dir.path())
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let events = json_lines(&run);
        let last = checked_stream(&events);
        assert_eq!(last["event"], "done", "{name}: {last}");
        assert!(dir.path().join(&out).is_file(), "{name}");
    }
}

/// Whether the general model the source tree's fetch script installs is
/// there; `false` skips the test, unless live tests must run.
fn general_model() -> bool {
    let models = std::env::var_os("KINOLIFT_DEV_MODELS").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party/models"),
        PathBuf::from,
    );
    let found = models
        .join("realesr-general-x4v3/realesr-general-x4v3.json")
        .is_file();
    assert!(
        found || !live(),
        "KINOLIFT_REQUIRE_LIVE=1 but the general model is missing; run tools/models/fetch-general.sh"
    );
    if !found {
        eprintln!("SKIP: no general model");
    }
    found
}

/// A job on `src` with `options`, on the CPU (fast for a tiny clip, and
/// the same everywhere): its plan and how it ended.
fn sized_run(src: &Path, out: &Path, options: &[&str]) -> (Value, Value) {
    let mut args = vec![
        "run",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--codec",
        "ffv1",
        "--json",
        "--overwrite",
    ];
    args.extend(options);
    let result = kinolift(&args);
    assert_eq!(
        result.status.code(),
        Some(0),
        "{options:?}: {}",
        stderr(&result)
    );
    let events = json_lines(&result);
    let plan = events
        .iter()
        .find(|e| e["event"] == "plan")
        .unwrap()
        .clone();
    (plan, checked_stream(&events).clone())
}

/// The plan's output size and what makes it.
fn planned(plan: &Value) -> (u64, u64, String) {
    (
        plan["output_width"].as_u64().unwrap(),
        plan["output_height"].as_u64().unwrap(),
        plan["processor"].as_str().unwrap().to_string(),
    )
}

/// `kinolift run in.mp4` restores with the general model at twice the size:
/// it runs ×4 with its default denoise and resamples to ×2. --scale and
/// --to are honoured; the model's own scale runs no resampling.
#[test]
fn the_default_restores_with_the_general_model_at_twice_the_size() {
    if !general_model() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let src = tiny_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let cpu = ["--device", "cpu"];

    let (plan, done) = sized_run(&src, &out, &cpu);
    assert_eq!(done["event"], "done", "{done}");
    let (width, height, processor) = planned(&plan);
    assert_eq!((width, height), (128, 96), "{plan}");
    assert!(
        processor.starts_with("general (realesr-general-x4v3, denoise 0.5) ×4 resampled to ×2"),
        "{processor}"
    );
    let written = common::stream_info(&out, "v", "width,height");
    assert!(
        written.contains("width=128") && written.contains("height=96"),
        "{written}"
    );
    // The default is kept within 4K, which a 64×48 clip is far from: no
    // finding about the size.
    assert!(plan.to_string().find("kept_within_uhd").is_none(), "{plan}");

    let (plan, _) = sized_run(
        &src,
        &out,
        &[&cpu[..], &["--scale", "4", "--denoise", "1"]].concat(),
    );
    let (width, height, processor) = planned(&plan);
    assert_eq!((width, height), (256, 192), "{plan}");
    assert!(
        processor.starts_with("general (realesr-general-x4v3, denoise 1) ×4 ("),
        "the model's own scale: {processor}"
    );

    // 64×48 fits 100×100 at 100×75; sides are even, the nearest (with
    // halves up) within the box.
    let (plan, _) = sized_run(&src, &out, &[&cpu[..], &["--to", "100x100"]].concat());
    let (width, height, processor) = planned(&plan);
    assert_eq!((width, height), (100, 76), "{plan}");
    assert!(processor.contains("resampled to 100×76"), "{processor}");

    // A family picks its variant for the size: anime ×2 for twice the size.
    if dev_model().is_some() {
        let (plan, _) = sized_run(&src, &out, &[&cpu[..], &["--model", "anime"]].concat());
        let (width, height, processor) = planned(&plan);
        assert_eq!((width, height), (128, 96), "{plan}");
        assert!(
            processor.starts_with("anime (realesr-animevideov3-x2) ×2 ("),
            "{processor}"
        );
    }
}

/// `--model none` with a size resizes with the resampler alone; without
/// one, the frames keep their size.
#[test]
fn no_model_resizes_only_when_asked() {
    let dir = tempfile::tempdir().unwrap();
    let src = tiny_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let (plan, done) = sized_run(&src, &out, &["--model", "none", "--scale", "2"]);
    assert_eq!(done["event"], "done", "{done}");
    assert_eq!(
        planned(&plan),
        (128, 96, "Lanczos-3 resampling on the CPU".into()),
        "{plan}"
    );
    let written = common::stream_info(&out, "v", "width,height");
    assert!(
        written.contains("width=128") && written.contains("height=96"),
        "{written}"
    );
    let (plan, _) = sized_run(&src, &out, &["--model", "none", "--to", "32x32"]);
    assert_eq!(
        planned(&plan),
        (32, 24, "Lanczos-3 resampling on the CPU".into()),
        "{plan}"
    );
    let (plan, _) = sized_run(&src, &out, &["--model", "none"]);
    let (width, height, processor) = planned(&plan);
    assert_eq!((width, height), (64, 48), "{plan}");
    assert!(processor.contains("identity"), "{processor}");
    // The source's own size, asked for: nothing to resample.
    let (plan, _) = sized_run(&src, &out, &["--model", "none", "--scale", "1"]);
    let (width, height, processor) = planned(&plan);
    assert_eq!((width, height), (64, 48), "{plan}");
    assert!(processor.contains("identity"), "{processor}");
}

/// A clip of `size` (`WxH`) with a few frames, in `dir` under `name`;
/// displayed turned 90° when `turned`.
fn clip(dir: &Path, name: &str, size: &str, turned: bool) -> PathBuf {
    let plain = dir.join(format!("plain-{name}"));
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        &format!("testsrc2=size={size}:rate=10:duration=0.3"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        plain.to_str().unwrap(),
    ]);
    if !turned {
        return plain;
    }
    // FFmpeg writes a display matrix only on stream copy.
    let src = dir.join(name);
    common::ffmpeg(&[
        "-display_rotation:v:0",
        "90",
        "-i",
        plain.to_str().unwrap(),
        "-c",
        "copy",
        src.to_str().unwrap(),
    ]);
    src
}

/// A size fitted to a box has square pixels, also when the even sides
/// leave the exact ratio a hair off one (886×1920 for a 1080×2340 phone
/// video in 1080p would be 5760:5759), which Matroska, the default
/// container, cannot store: the job verifies and exits 0.
#[test]
fn fitted_sizes_have_square_pixels_in_matroska() {
    let dir = tempfile::tempdir().unwrap();
    for (name, size, turned, to, want) in [
        ("phone.mp4", "1080x2340", false, "1080p", (886u32, 1920u32)),
        ("portrait.mp4", "360x640", false, "1920x1080", (608, 1080)),
        ("turned.mov", "640x360", true, "1920x1080", (608, 1080)),
        ("dci.mp4", "2048x1080", false, "4k", (3840, 2026)),
    ] {
        let src = clip(dir.path(), name, size, turned);
        let out = dir.path().join(format!("{name}.mkv"));
        let (plan, done) = sized_run(&src, &out, &["--model", "none", "--to", to]);
        assert_eq!(done["event"], "done", "{name}: {done}");
        assert_eq!(
            (planned(&plan).0, planned(&plan).1),
            (u64::from(want.0), u64::from(want.1)),
            "{name}: {plan}"
        );
        let written = common::stream_info(&out, "v", "width,height,sample_aspect_ratio");
        assert!(
            written.contains(&format!("width={}", want.0))
                && written.contains(&format!("height={}", want.1))
                && written.contains("sample_aspect_ratio=1:1"),
            "{name}: {written}"
        );
    }
}

/// A size past what the model and resampling can make is refused before
/// the model loads, with the largest size that can be made.
#[test]
fn a_size_past_the_models_reach_says_what_can_be_made() {
    if !general_model() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let src = tiny_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let result = kinolift(&[
        "run",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--to",
        "8k",
        "--json",
    ]);
    assert_eq!(result.status.code(), Some(1), "{}", stderr(&result));
    let events = json_lines(&result);
    let failed = checked_stream(&events);
    assert_eq!(failed["event"], "failed", "{failed}");
    assert_eq!(failed["code"], "invalid_request", "{failed}");
    let message = failed["message"].as_str().unwrap();
    assert!(
        message.contains("from 64×48 is more than ×8")
            && message.contains("the general models make at most ×4"),
        "{message}"
    );
    let hint = failed["hint"].as_str().unwrap();
    assert!(
        hint.contains("the largest output is about 512×384") && hint.contains("--to"),
        "{hint}"
    );
    assert!(!hint.contains("--device"), "{hint}");
    // Refused before the model loaded: no plan, nothing written.
    assert!(!events.iter().any(|e| e["event"] == "plan"), "{events:?}");
    assert!(!out.exists());
}

/// A strong shrink through small tiles runs: tiles that cover less than
/// one output pixel are left out rather than failing as a bug.
#[test]
fn a_strong_shrink_through_small_tiles_runs() {
    if !general_model() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let src = clip(dir.path(), "small.mp4", "320x180", false);
    let out = dir.path().join("out.mkv");
    let options = ["--device", "cpu", "--tile", "48", "--to", "8x8"];
    let (plan, done) = sized_run(&src, &out, &options);
    assert_eq!(done["event"], "done", "{done}");
    let (width, height, processor) = planned(&plan);
    assert_eq!((width, height), (8, 4), "{plan}");
    assert!(processor.contains("tile 48"), "{processor}");
}

/// A 64×48 clip of 0.3 s in `dir`: a model runs on it in a moment, even on
/// the CPU.
fn tiny_mp4(dir: &Path) -> PathBuf {
    let src = dir.join("src.mp4");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=64x48:rate=10:duration=0.3",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        src.to_str().unwrap(),
    ]);
    src
}

/// `kinolift run --json` of `src` with `model` on `device` (`None` for the
/// default), into a file in `dir` named after the device.
fn run_model(src: &Path, model: &Path, device: Option<&str>, dir: &Path) -> Command {
    let out = dir.join(format!(
        "{}.mkv",
        device.unwrap_or("auto").replace(':', "-")
    ));
    let mut args = vec![
        "run",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--json",
        "--model",
        model.to_str().unwrap(),
        "--codec",
        "ffv1",
    ];
    if let Some(device) = device {
        args.extend(["--device", device]);
    }
    command(&args)
}

/// Without a usable GPU, `--device auto` runs the model on the CPU and
/// says so, with the reason and what to do, instead of only getting slower.
#[test]
fn falling_back_to_the_cpu_is_a_warning_with_the_reason() {
    let Some(model) = dev_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = tiny_mp4(dir.path());
    let missing = dir.path().join("missing-driver");
    let result = run_model(&src, &model, None, dir.path())
        .env("KINOLIFT_VULKAN_DRIVER", &missing)
        .output()
        .unwrap();
    let events = json_lines(&result);
    assert_eq!(result.status.code(), Some(0), "{}", stderr(&result));
    let warning = events
        .iter()
        .find(|e| e["event"] == "finding" && e["code"] == "gpu_unavailable")
        .unwrap_or_else(|| panic!("no warning: {events:?}"));
    assert_eq!(warning["severity"], "warning");
    let message = warning["message"].as_str().unwrap();
    assert!(message.contains(missing.to_str().unwrap()), "{message}");
    assert!(
        message.contains("absolute path") && message.contains("unset"),
        "says what to do: {message}"
    );
    let plan = events.iter().find(|e| e["event"] == "plan").unwrap();
    assert!(
        plan["processor"].as_str().unwrap().ends_with("on CPU"),
        "{plan}"
    );
}

/// A GPU whose driver takes down the process that opens it (`MoltenVK` on a
/// macOS virtual machine's paravirtual GPU segfaults) is opened in a child
/// first, so the job survives it: `auto` runs on the CPU and says why, and
/// `gpu:0` fails with `gpu_unusable`. Debug builds of `kinolift check-gpu`
/// crash on request (`KINOLIFT_TEST_GPU_CHECK=crash`).
#[test]
fn a_gpu_whose_driver_crashes_does_not_take_the_job_down() {
    let Some(model) = dev_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = tiny_mp4(dir.path());
    let run = |device| {
        run_model(&src, &model, device, dir.path())
            .env("KINOLIFT_TEST_GPU_CHECK", "crash")
            .output()
            .unwrap()
    };

    let explicit = run(Some("gpu:0"));
    let events = json_lines(&explicit);
    let failed = checked_stream(&events);
    if failed["code"] == "vulkan_unavailable" && !live() {
        eprintln!("SKIP: no Vulkan driver here: {failed}");
        return;
    }
    assert_eq!(explicit.status.code(), Some(1), "{}", stderr(&explicit));
    assert_eq!(failed["code"], "gpu_unusable", "{failed}");
    let message = failed["message"].as_str().unwrap();
    assert!(
        message.contains("cannot run the model on gpu:0") && message.contains("crashed"),
        "{message}"
    );
    assert!(failed["hint"].as_str().unwrap().contains("--device cpu"));

    // `auto` takes a GPU only where there is one worth running on (Apple
    // silicon, not CI's software renderers); then its crash sends the job
    // to the CPU.
    let auto = run(None);
    let events = json_lines(&auto);
    assert_eq!(auto.status.code(), Some(0), "{}", stderr(&auto));
    assert_eq!(checked_stream(&events)["event"], "done", "{events:?}");
    let plan = events.iter().find(|e| e["event"] == "plan").unwrap();
    assert!(
        plan["processor"].as_str().unwrap().ends_with("on CPU"),
        "{plan}"
    );
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) && live() {
        let warning = events
            .iter()
            .find(|e| e["event"] == "finding" && e["code"] == "gpu_unavailable")
            .unwrap_or_else(|| panic!("no warning: {events:?}"));
        let message = warning["message"].as_str().unwrap();
        assert!(
            message.contains("separate process") && message.contains("crashed"),
            "{message}"
        );
    }
}

/// The Vulkan driver matters only when the GPU may be used: a run on the
/// CPU does not look for one, and asking for the GPU without one fails with
/// what is wrong and what to do, not with a path that was never there.
#[test]
fn only_a_job_that_may_use_the_gpu_needs_a_vulkan_driver() {
    let Some(model) = dev_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = tiny_mp4(dir.path());
    let missing = dir.path().join("missing-driver");
    let run = |device| {
        run_model(&src, &model, Some(device), dir.path())
            .env("KINOLIFT_VULKAN_DRIVER", &missing)
            .output()
            .unwrap()
    };

    let cpu = run("cpu");
    assert_eq!(cpu.status.code(), Some(0), "{}", stderr(&cpu));
    let events = json_lines(&cpu);
    assert_eq!(checked_stream(&events)["event"], "done", "{events:?}");
    assert!(
        !events
            .iter()
            .any(|e| e["event"] == "finding" && e["code"] == "gpu_unavailable"),
        "a run on the CPU is not a fallback: {events:?}"
    );

    for (device, context) in [
        ("gpu", "no GPU to run the model on"),
        ("gpu:0", "cannot run the model on gpu:0"),
    ] {
        let result = run(device);
        assert_eq!(result.status.code(), Some(1), "{}", stderr(&result));
        let events = json_lines(&result);
        let failed = checked_stream(&events);
        assert_eq!(failed["code"], "vulkan_unavailable", "{failed}");
        let message = failed["message"].as_str().unwrap();
        assert!(message.contains(context), "{message}");
        assert!(
            message.contains(&format!("{} (missing)", missing.display())),
            "names the file and what is wrong with it: {message}"
        );
        // The advice is for this driver problem, given once, not the
        // general advice for a missing graphics driver.
        let hint = failed["hint"].as_str().unwrap();
        assert!(
            hint.contains("absolute path") && hint.contains("unset"),
            "says what to do: {hint}"
        );
        assert!(hint.contains("--device cpu"), "{hint}");
        assert!(!hint.contains("Install your graphics card"), "{hint}");
        assert!(!message.contains("absolute path"), "said once: {message}");
    }
}

/// The newest `MoltenVK` the source tree's `third_party/moltenvk` holds, or
/// `None` to skip the test.
#[cfg(target_os = "macos")]
fn dev_moltenvk() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party/moltenvk");
    let mut found: Vec<PathBuf> = std::fs::read_dir(&root)
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path().join("libMoltenVK.dylib")))
        .filter(|dylib| dylib.is_file())
        .collect();
    found.sort();
    let newest = found.pop();
    assert!(
        newest.is_some() || !live(),
        "KINOLIFT_REQUIRE_LIVE=1 but there is no MoltenVK in {}",
        root.display()
    );
    if newest.is_none() {
        eprintln!("SKIP: no MoltenVK in {}", root.display());
    }
    newest
}

/// A run on the CPU loads no Vulkan driver, even when a working one is
/// configured: loading one runs its initialisers, and a broken driver must
/// not be able to stop a job that does not use it.
#[cfg(target_os = "macos")]
#[test]
fn a_run_on_the_cpu_loads_no_vulkan_driver() {
    let Some(model) = dev_model() else { return };
    let Some(moltenvk) = dev_moltenvk() else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let src = tiny_mp4(dir.path());
    // dyld's list goes to stderr, where the job's check of its output would
    // take it for decoding errors: FFmpeg runs without the variable.
    let tools = dir.path().join("tools");
    std::fs::create_dir(&tools).unwrap();
    for (name, real) in [
        ("ffmpeg", &common::tools().ffmpeg),
        ("ffprobe", &common::tools().ffprobe),
    ] {
        let script = tools.join(name);
        let body = format!(
            "#!/bin/sh\nunset DYLD_PRINT_LIBRARIES\nexec '{}' \"$@\"\n",
            real.display()
        );
        common::write_script(&script, &body);
    }
    // The libraries the kinolift process loads, as dyld lists them.
    let loaded = |device| -> (Output, Vec<String>) {
        let child = run_model(&src, &model, Some(device), dir.path())
            .arg("--ffmpeg-dir")
            .arg(&tools)
            .env("KINOLIFT_VULKAN_DRIVER", &moltenvk)
            .env("DYLD_PRINT_LIBRARIES", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let own = format!("dyld[{}]:", child.id());
        let result = child.wait_with_output().unwrap();
        let images = stderr(&result)
            .lines()
            .filter(|l| l.starts_with(&own))
            .map(str::to_string)
            .collect();
        (result, images)
    };
    let vulkan = |line: &String| line.contains("libMoltenVK") || line.contains("libvulkan");

    let (cpu, images) = loaded("cpu");
    assert_eq!(cpu.status.code(), Some(0), "{}", stderr(&cpu));
    assert!(
        images.iter().any(|l| l.contains("libSystem")),
        "dyld lists what the process loads: {images:#?}"
    );
    let drivers: Vec<&String> = images.iter().filter(|l| vulkan(l)).collect();
    assert!(
        drivers.is_empty(),
        "loaded for a run on the CPU: {drivers:#?}"
    );

    // The control: a job that may use the GPU loads the driver, whether or
    // not this machine's GPU then runs it.
    let (_, images) = loaded("gpu");
    assert!(images.iter().any(vulkan), "{images:#?}");
}

#[test]
fn a_reader_that_goes_away_does_not_stop_the_job() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let mut child = command(&[
        "run",
        "--model",
        "none",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--json",
    ])
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .unwrap();
    drop(child.stdout.take());
    let result = child.wait_with_output().unwrap();
    assert_eq!(result.status.code(), Some(0), "{}", stderr(&result));
    assert!(out.exists());

    let mut child = command(&["models", "--json"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let result = child.wait_with_output().unwrap();
    assert_eq!(result.status.code(), Some(0), "{}", stderr(&result));
    assert!(!stderr(&result).contains("panicked"));
}

/// People's output goes to stderr. A terminal or pager that goes away
/// mid-job must not stop the job (it used to end with exit code 101 at the
/// next line, skipping the check); nor may a closed stdout stop `probe`.
#[test]
fn a_closed_terminal_does_not_stop_the_job() {
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let mut child = command(&[
        "run",
        "--model",
        "none",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
    ])
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn()
    .unwrap();
    drop(child.stderr.take());
    let result = child.wait_with_output().unwrap();
    assert_eq!(result.status.code(), Some(0), "verified, not cut short");
    assert_eq!(names(dir.path()), ["cfr.mp4", "out.mkv"], "nothing else");

    let mut child = command(&["probe", src.to_str().unwrap()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let result = child.wait_with_output().unwrap();
    assert_eq!(result.status.code(), Some(0), "{}", stderr(&result));
    assert!(!stderr(&result).contains("panicked"));
}

/// A folder the job cannot write to is found before any media is read,
/// with advice that names the option to use.
#[cfg(unix)]
#[test]
fn a_folder_that_cannot_be_written_is_refused_before_any_work() {
    use std::fs::Permissions;
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let locked = dir.path().join("locked");
    std::fs::create_dir(&locked).unwrap();
    std::fs::set_permissions(&locked, Permissions::from_mode(0o555)).unwrap();
    // Root writes anywhere; the check only means something otherwise.
    let probe = locked.join("probe");
    if std::fs::write(&probe, b"").is_ok() {
        let _ = std::fs::remove_file(&probe);
        std::fs::set_permissions(&locked, Permissions::from_mode(0o755)).unwrap();
        eprintln!("SKIP: this user can write to a read-only folder");
        return;
    }
    let out = locked.join("out.mkv");
    let result = kinolift(&[
        "run",
        "--model",
        "none",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--json",
    ]);
    let left = names(&locked);
    std::fs::set_permissions(&locked, Permissions::from_mode(0o755)).unwrap();
    assert_eq!(result.status.code(), Some(1), "{}", stderr(&result));
    let events = json_lines(&result);
    assert_eq!(
        events.len(),
        2,
        "hello and failed, before any work: {events:?}"
    );
    let failed = checked_stream(&events);
    assert_eq!(failed["code"], "output_not_writable", "{failed}");
    assert!(
        failed["hint"]
            .as_str()
            .is_some_and(|h| h.contains("-o FILE")),
        "{failed}"
    );
    assert!(left.is_empty(), "{left:?}");
}

/// A folder for temporary files that is missing (or full, read-only, on a
/// removed drive) is the environment's fault, not a bug, and the advice
/// says which setting to change. The output folder is left as it was.
#[test]
fn an_unusable_temporary_folder_is_named_with_advice() {
    let dir = tempfile::tempdir().unwrap();
    let src = tiny_mp4(dir.path());
    let missing = dir.path().join("no-such-folder");
    let out = dir.path().join("out.mkv");
    let result = command(&[
        "run",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--json",
        "--model",
        "none",
    ])
    .env("TMPDIR", &missing)
    .env("TMP", &missing)
    .env("TEMP", &missing)
    .output()
    .unwrap();
    assert_eq!(result.status.code(), Some(1), "{}", stderr(&result));
    let events = json_lines(&result);
    let failed = checked_stream(&events);
    assert_eq!(failed["code"], "work_dir_unavailable", "{failed}");
    let message = failed["message"].as_str().unwrap_or_default();
    assert!(message.contains("no-such-folder"), "{failed}");
    assert!(
        failed["hint"]
            .as_str()
            .is_some_and(|h| h.contains("TMPDIR")),
        "{failed}"
    );
    assert_eq!(names(dir.path()), ["src.mp4"]);
}

/// When the encoder named with --encoder is missing, only another encoder
/// helps, and the advice says so.
#[test]
fn a_missing_named_encoder_is_advised_about_by_name() {
    // Encoders this platform's FFmpeg builds never have.
    let missing = if cfg!(target_os = "macos") {
        "hevc_nvenc"
    } else {
        "h264_videotoolbox"
    };
    let dir = tempfile::tempdir().unwrap();
    let src = common::cfr_mp4(dir.path());
    let out = dir.path().join("out.mkv");
    let result = kinolift(&[
        "run",
        "--model",
        "none",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--json",
        "--encoder",
        missing,
    ]);
    assert_eq!(result.status.code(), Some(1), "{}", stderr(&result));
    let events = json_lines(&result);
    let failed = checked_stream(&events);
    assert_eq!(failed["code"], "no_encoder", "{failed}");
    let hint = failed["hint"].as_str().unwrap_or_default();
    assert!(hint.contains("--encoder"), "{hint}");
    assert!(!out.exists());
}

/// A damaged source that ends before the length it declares is processed
/// as far as it goes, and both the warning and the summary say so.
#[test]
fn a_source_that_ends_early_is_flagged_next_to_the_result() {
    let dir = tempfile::tempdir().unwrap();
    let whole = dir.path().join("whole.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=160x120:rate=25:duration=6",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "25",
        whole.to_str().unwrap(),
    ]);
    let bytes = std::fs::read(&whole).unwrap();
    let cut = dir.path().join("cut.mkv");
    std::fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();

    let out = dir.path().join("out.mkv");
    let result = kinolift(&[
        "run",
        "--model",
        "none",
        cut.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--codec",
        "ffv1",
        "--json",
    ]);
    assert!(result.status.success(), "{}", stderr(&result));
    let events = json_lines(&result);
    assert_eq!(checked_stream(&events)["event"], "done");
    let warning = events
        .iter()
        .find(|e| e["event"] == "finding" && e["code"] == "source_truncated")
        .unwrap_or_else(|| panic!("no warning: {events:?}"));
    assert_eq!(warning["severity"], "warning");

    let out = dir.path().join("for-people.mkv");
    let result = kinolift(&[
        "run",
        "--model",
        "none",
        cut.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--codec",
        "ffv1",
    ]);
    assert!(result.status.success(), "{}", stderr(&result));
    let text = stderr(&result);
    let verified = text.find("✓ Verified").expect("verified");
    assert!(
        text[verified..].contains("could not be decoded"),
        "the summary repeats the warning:\n{text}"
    );
}

/// Linux file names are bytes and need not be Unicode. The job runs, the
/// default output keeps the name's bytes, and the event stream stays valid
/// UTF-8 JSON (it writes such a name with replacement characters).
#[cfg(target_os = "linux")]
#[test]
fn names_that_are_not_unicode_work_and_keep_the_stream_valid() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let dir = tempfile::tempdir().unwrap();
    let made = common::cfr_mp4(dir.path());
    let src = dir.path().join(OsStr::from_bytes(b"caf\xe9.mp4"));
    if let Err(e) = std::fs::rename(&made, &src) {
        eprintln!("SKIP: this file system refuses the name: {e}");
        return;
    }
    let result = command(&["run", "--model", "none", "--json"])
        .arg(&src)
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", stderr(&result));
    assert!(
        std::str::from_utf8(&result.stdout).is_ok(),
        "the stream is UTF-8"
    );
    let events = json_lines(&result);
    let done = checked_stream(&events);
    assert_eq!(done["event"], "done", "{done}");
    assert!(
        done["output"]
            .as_str()
            .is_some_and(|o| o.contains('\u{fffd}')),
        "{done}"
    );
    assert!(
        dir.path()
            .join(OsStr::from_bytes(b"caf\xe9.kinolift.mkv"))
            .is_file()
    );
}

/// Ctrl-C in a terminal goes to the whole foreground process group. FFmpeg
/// runs in a group of its own, so only Kinolift gets it and stops FFmpeg
/// itself: at every stage the job ends as `cancelled` (never as a failed
/// FFmpeg) with exit code 130, and leaves nothing unfinished behind: only
/// its folder, once it holds the analysis, for the next run to resume.
#[cfg(unix)]
#[test]
fn ctrl_c_in_a_terminal_cancels_at_every_stage() {
    use std::os::unix::process::CommandExt;
    let sources = tempfile::tempdir().unwrap();
    let src = long_mkv(sources.path());
    for stage in ["probe", "scan", "analyze", "encoder", "render"] {
        let dir = tempfile::tempdir().unwrap();
        let tmp = dir.path().join("tmp");
        std::fs::create_dir(&tmp).unwrap();
        let out = dir.path().join("out.mkv");
        let mut cmd = command(&[
            "run",
            "--model",
            "none",
            src.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--json",
            "--codec",
            "ffv1",
        ]);
        cmd.env("TMPDIR", &tmp).process_group(0);
        let mut job = Job::start(&mut cmd);
        let reached = job
            .wait_for(|e| e["event"] == "stage" && e["stage"] == stage)
            .is_some();
        assert!(reached, "{stage} never started: {:?}", job.seen);
        signal_group(&job.child, "INT");
        let (events, status, log) = job.finish();
        let last = checked_stream(&events);
        assert_eq!(last["code"], "cancelled", "{stage}: {last}\n{log}");
        assert_eq!(status.code(), Some(130), "{stage}: {log}");
        if matches!(stage, "encoder" | "render") {
            assert_eq!(names(dir.path()), [".out.mkv.kinolift", "tmp"], "{stage}");
            assert!(
                kept_job_files(dir.path(), "out.mkv").contains(&"timeline.json".to_string()),
                "{stage}"
            );
        } else {
            assert_eq!(names(dir.path()), ["tmp"], "{stage}");
        }
        assert!(names(&tmp).is_empty(), "{stage}: {:?}", names(&tmp));
    }
}

#[test]
fn a_second_job_for_the_same_output_is_refused_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let src = long_mkv(dir.path());
    let out = dir.path().join("out.mkv");
    let args = [
        "run",
        "--model",
        "none",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--json",
        "--codec",
        "ffv1",
    ];
    let mut first = Job::start(&mut command(&args));
    first.wait_for_render();

    let started = Instant::now();
    let second = kinolift(&args);
    assert_eq!(second.status.code(), Some(1), "{}", stderr(&second));
    let events = json_lines(&second);
    assert_eq!(checked_stream(&events)["code"], "output_busy", "{events:?}");
    assert!(started.elapsed() < Duration::from_secs(10), "it fails fast");

    #[cfg(unix)]
    signal(&first.child, "TERM");
    let (events, status, log) = first.finish();
    let last = checked_stream(&events);
    if cfg!(unix) {
        assert_eq!(status.code(), Some(130), "{log}");
        assert_eq!(last["code"], "cancelled");
    } else {
        assert!(status.success(), "{log}");
        assert_eq!(last["event"], "done");
    }
}

/// `SIGTERM` (a service manager, `kill`) and `SIGHUP` (a closed terminal)
/// stop a job as Ctrl-C does: nothing unfinished is left behind (the job
/// folder keeps finished work for the next run), and the stream ends with
/// `failed: cancelled`.
#[cfg(unix)]
#[test]
fn termination_signals_stop_the_job_cleanly() {
    for name in ["TERM", "HUP"] {
        let dir = tempfile::tempdir().unwrap();
        let tmp = dir.path().join("tmp");
        std::fs::create_dir(&tmp).unwrap();
        let src = long_mkv(dir.path());
        let out = dir.path().join("out.mkv");
        let mut job = Job::start(
            command(&[
                "run",
                "--model",
                "none",
                src.to_str().unwrap(),
                "-o",
                out.to_str().unwrap(),
                "--json",
            ])
            .env("TMPDIR", &tmp),
        );
        job.wait_for_render();
        signal(&job.child, name);
        let (events, status, log) = job.finish();
        assert_eq!(status.code(), Some(130), "SIG{name}: {log}");
        let last = checked_stream(&events);
        assert_eq!(last["code"], "cancelled", "SIG{name}: {last}");
        assert_eq!(
            names(dir.path()),
            [".out.mkv.kinolift", "long.mkv", "tmp"],
            "SIG{name}"
        );
        kept_job_files(dir.path(), "out.mkv");
        assert!(names(&tmp).is_empty(), "SIG{name}: {:?}", names(&tmp));
    }
}

/// A second signal quits at once, while the job is still winding down:
/// the stream still ends properly and nothing unfinished is left behind,
/// not even in the job folder.
#[cfg(unix)]
#[test]
fn a_second_interrupt_quits_at_once_and_cleans_up() {
    let dir = tempfile::tempdir().unwrap();
    let tmp = dir.path().join("tmp");
    std::fs::create_dir(&tmp).unwrap();
    let src = long_mkv(dir.path());
    let out = dir.path().join("out.mkv");
    let mut job = Job::start(
        command(&[
            "run",
            "--model",
            "none",
            src.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--json",
        ])
        .env("TMPDIR", &tmp),
    );
    job.wait_for_render();
    signal(&job.child, "INT");
    signal(&job.child, "INT");
    let (events, status, log) = job.finish();
    assert_eq!(status.code(), Some(130), "{log}");
    assert_eq!(checked_stream(&events)["code"], "cancelled");
    assert_eq!(names(dir.path()), [".out.mkv.kinolift", "long.mkv", "tmp"]);
    kept_job_files(dir.path(), "out.mkv");
    assert!(names(&tmp).is_empty(), "{:?}", names(&tmp));
}

/// The FFmpeg processes `pid` started that are still running.
#[cfg(unix)]
fn ffmpeg_children(pid: u32) -> Vec<u32> {
    let out = Command::new("pgrep")
        .args(["-P", &pid.to_string(), "ffmpeg"])
        .output()
        .expect("pgrep runs");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.trim().parse().ok())
        .collect()
}

/// Whether process `pid` still runs (a zombie has ended).
#[cfg(unix)]
fn running(pid: u32) -> bool {
    let out = Command::new("ps")
        .args(["-o", "stat=", "-p", &pid.to_string()])
        .output()
        .expect("ps runs");
    let stat = String::from_utf8_lossy(&out.stdout);
    let stat = stat.trim();
    !stat.is_empty() && !stat.starts_with('Z')
}

/// A second signal stops the job's FFmpeg processes before Kinolift exits:
/// left running, the encoder would see its input end and finalise a
/// truncated file (on Windows it would also hold the partial file open, so
/// that it could not be removed). A run on the CPU, without a model.
#[cfg(unix)]
#[test]
fn a_second_interrupt_stops_ffmpeg_before_quitting() {
    let dir = tempfile::tempdir().unwrap();
    let tmp = dir.path().join("tmp");
    std::fs::create_dir(&tmp).unwrap();
    let src = long_mkv(dir.path());
    let out = dir.path().join("out.mkv");
    let mut job = Job::start(
        command(&[
            "run",
            "--model",
            "none",
            src.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--json",
        ])
        .env("TMPDIR", &tmp),
    );
    job.wait_for_render();
    // The decoder and the encoder.
    let deadline = Instant::now() + PATIENCE;
    let ffmpegs = loop {
        let found = ffmpeg_children(job.child.id());
        if found.len() >= 2 {
            break found;
        }
        assert!(Instant::now() < deadline, "FFmpeg processes: {found:?}");
        thread::sleep(Duration::from_millis(20));
    };
    signal(&job.child, "INT");
    signal(&job.child, "INT");
    let kinolift = job.child.id();
    let (events, status, log) = job.finish();
    assert_eq!(status.code(), Some(130), "{log}");
    assert_eq!(checked_stream(&events)["code"], "cancelled");
    // Children that outlive Kinolift pass to the init process: look for
    // the ones it started.
    let left: Vec<u32> = ffmpegs.into_iter().filter(|p| running(*p)).collect();
    assert!(left.is_empty(), "FFmpeg still runs: {left:?}");
    assert!(ffmpeg_children(kinolift).is_empty());
    assert_eq!(
        names(dir.path()),
        [".out.mkv.kinolift", "long.mkv", "tmp"],
        "no unfinished file is left"
    );
    kept_job_files(dir.path(), "out.mkv");
    assert!(names(&tmp).is_empty(), "{:?}", names(&tmp));
}

/// Ctrl-C in a terminal while the output is being checked reaches ffprobe
/// as well as Kinolift, and either can come first. The output is complete,
/// so it is kept and described, and the job ends cancelled (130), not as a
/// failed verification (3); nothing else is left behind.
#[cfg(unix)]
#[test]
fn ctrl_c_during_the_check_keeps_the_finished_output() {
    use std::os::unix::process::CommandExt;
    for mode in ["slow", "dies-first"] {
        let dir = tempfile::tempdir().unwrap();
        let tools = CheckingTools::new(dir.path());
        let tmp = dir.path().join("tmp");
        std::fs::create_dir(&tmp).unwrap();
        let src = common::cfr_mp4(dir.path());
        let out = dir.path().join("out.mkv");
        let mut cmd = command(&[
            "run",
            "--model",
            "none",
            src.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--json",
            "--codec",
            "ffv1",
            "--ffmpeg-dir",
            tools.dir.to_str().unwrap(),
        ]);
        cmd.env("TMPDIR", &tmp)
            .env("KINOLIFT_TEST_VERIFY", mode)
            .process_group(0);
        let mut job = Job::start(&mut cmd);
        tools.wait_for_check(&mut job);
        if mode == "slow" {
            signal_group(&job.child, "INT");
        }
        let (events, status, log) = job.finish();
        let last = checked_stream(&events);
        assert_eq!(status.code(), Some(130), "{mode}: {last}\n{log}");
        assert_eq!(last["code"], "cancelled", "{mode}: {last}");
        let kept = kinolift_engine::paths::canonicalize(&out).unwrap();
        assert_eq!(last["report"]["output"], kept.to_str().unwrap(), "{mode}");
        assert_eq!(last["report"]["verify"]["ok"], false, "{mode}");
        assert!(out.is_file(), "{mode}");
        assert_eq!(
            names(dir.path()),
            ["cfr.mp4", "checking", "out.mkv", "tmp", "tools"],
            "{mode}: no unfinished file or lock is left"
        );
        assert!(names(&tmp).is_empty(), "{mode}: {:?}", names(&tmp));
    }
}

/// A second signal while the output is being checked quits at once. The
/// output is complete, so it is kept and reported as a stop during the
/// check is: `cancelled` with the output's report, or, for people, that it
/// was written in full but not checked. Nothing else is left behind.
#[cfg(unix)]
#[test]
fn quitting_at_once_during_the_check_keeps_and_reports_the_output() {
    if Command::new("perl").arg("-v").output().is_err() {
        eprintln!("SKIP: perl, which moves the checker's helper out of its group, is missing");
        return;
    }
    for json in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let tools = CheckingTools::new(dir.path());
        let tmp = dir.path().join("tmp");
        std::fs::create_dir(&tmp).unwrap();
        let src = common::cfr_mp4(dir.path());
        let out = dir.path().join("out.mkv");
        let mut args = vec![
            "run",
            "--model",
            "none",
            src.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--codec",
            "ffv1",
            "--ffmpeg-dir",
            tools.dir.to_str().unwrap(),
        ];
        if json {
            args.push("--json");
        }
        let mut cmd = command(&args);
        cmd.env("TMPDIR", &tmp)
            .env("KINOLIFT_TEST_VERIFY", "slow-held");
        let mut job = Job::start(&mut cmd);
        tools.wait_for_check(&mut job);
        signal(&job.child, "TERM");
        // Two signals sent together can arrive as one. The first stop waits
        // for the checker's pipes, which its helper holds open.
        thread::sleep(Duration::from_millis(200));
        signal(&job.child, "TERM");
        let (events, status, log) = job.finish();
        assert_eq!(status.code(), Some(130), "{log}");
        if json {
            let last = checked_stream(&events);
            assert_eq!(last["code"], "cancelled", "{last}");
            let kept = kinolift_engine::paths::canonicalize(&out).unwrap();
            assert_eq!(last["report"]["output"], kept.to_str().unwrap());
        } else {
            assert!(
                log.contains("Stopped at once:")
                    && log.contains("was written in full, but not checked."),
                "{log}"
            );
            assert!(!log.contains("unfinished files were removed"), "{log}");
        }
        assert!(out.is_file());
        assert_eq!(
            names(dir.path()),
            ["cfr.mp4", "checking", "out.mkv", "tmp", "tools"],
            "json {json}"
        );
        assert!(names(&tmp).is_empty(), "json {json}: {:?}", names(&tmp));
    }
}

/// The same with a model running on the GPU: quitting must not run ncnn's
/// exit-time GPU teardown under the inference threads (that crashed the
/// process with `SIGSEGV`). Small tiles, several at a time, keep GPU work
/// in flight at every moment, so the old exit crashed on every run. The
/// frames are small, so that the first is done within the test's patience
/// on a software GPU (Mesa's lavapipe), and many, so that a fast GPU is
/// still busy with them when the signals arrive.
/// Skipped without the dev models or a GPU, unless `KINOLIFT_REQUIRE_LIVE=1`.
#[cfg(unix)]
#[test]
fn a_second_interrupt_during_gpu_inference_exits_cleanly() {
    let live = live();
    let Some(model) = dev_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=128x72:rate=25:duration=40",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        src.to_str().unwrap(),
    ]);
    let out = dir.path().join("out.mkv");
    let mut job = Job::start(&mut command(&[
        "run",
        src.to_str().unwrap(),
        "-o",
        out.to_str().unwrap(),
        "--json",
        "--model",
        model.to_str().unwrap(),
        "--device",
        "gpu",
        "--tile",
        "64",
        "--concurrency",
        "4",
        "--codec",
        "ffv1",
    ]));
    let rendering = job
        .wait_for(|e| {
            (e["event"] == "progress" && e["stage"] == "render") || e["event"] == "failed"
        })
        .cloned();
    if rendering.as_ref().is_some_and(|e| e["event"] == "failed") {
        let failed = rendering.unwrap();
        assert!(
            !live,
            "KINOLIFT_REQUIRE_LIVE=1 but the GPU job failed: {failed}"
        );
        eprintln!("SKIP: no GPU job here: {failed}");
        return;
    }
    signal(&job.child, "INT");
    signal(&job.child, "INT");
    let (events, status, log) = job.finish();
    assert_eq!(status.code(), Some(130), "not a crash: {status:?}\n{log}");
    assert_eq!(checked_stream(&events)["code"], "cancelled");
    assert_eq!(names(dir.path()), [".out.mkv.kinolift", "src.mkv"]);
    kept_job_files(dir.path(), "out.mkv");
}

/// The segments the record in the job folder of `output` marks done.
#[cfg(unix)]
fn done_segments(output: &Path) -> usize {
    let name = output.file_name().unwrap().to_string_lossy();
    let record = output
        .with_file_name(format!(".{name}.kinolift"))
        .join("job.json");
    std::fs::read(record)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .and_then(|r| {
            r["segments"]
                .as_array()
                .map(|s| s.iter().filter(|s| s["done"] == true).count())
        })
        .unwrap_or(0)
}

/// Wait until the record of `output` marks `k` segments done, while
/// `child` runs.
#[cfg(unix)]
fn wait_for_segments(child: &mut Child, output: &Path, k: usize) {
    let deadline = Instant::now() + PATIENCE;
    while done_segments(output) < k {
        if let Ok(Some(status)) = child.try_wait() {
            panic!("the job ended ({status}) before {k} segments were done");
        }
        assert!(Instant::now() < deadline, "{k} segments never got done");
        thread::sleep(Duration::from_millis(5));
    }
}

/// A job killed outright mid-render (`kill -9`: no handler runs, no file
/// is cleaned up) resumes when the same command runs again: from its first
/// unfinished segment, to the very file an uninterrupted run writes.
#[cfg(unix)]
#[test]
fn a_job_killed_mid_render_resumes_to_the_same_file() {
    if !common::tools().has_encoder("libx264") {
        return eprintln!("SKIP: libx264 not in this FFmpeg");
    }
    let dir = tempfile::tempdir().unwrap();
    let src = long_mkv(dir.path());
    let args = |out: &Path| {
        vec![
            "run".to_string(),
            src.to_string_lossy().into_owned(),
            "-o".into(),
            out.to_string_lossy().into_owned(),
            "--encoder".into(),
            "libx264".into(),
            "--model".into(),
            "none".into(),
        ]
    };
    let reference = dir.path().join("reference.mkv");
    let result = command(&[]).args(args(&reference)).output().unwrap();
    assert!(result.status.success(), "{}", stderr(&result));

    let out = dir.path().join("out.mkv");
    let mut child = command(&[])
        .args(args(&out))
        .arg("--json")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    wait_for_segments(&mut child, &out, 2);
    let ffmpegs = ffmpeg_children(child.id());
    child.kill().unwrap();
    child.wait().unwrap();
    assert!(!out.exists());
    let done = done_segments(&out);
    assert!((2..6).contains(&done), "{done} of 6 segments done");

    // At once, while the killed job's FFmpeg may still be writing its
    // unfinished segment: the new run never writes into that file.
    let result = command(&[]).args(args(&out)).output().unwrap();
    let text = stderr(&result);
    assert!(result.status.success(), "{text}");
    // FFmpeg, left without its parent, sees its input end and exits.
    let deadline = Instant::now() + PATIENCE;
    while ffmpegs.iter().any(|p| running(*p)) {
        assert!(Instant::now() < deadline, "FFmpeg outlives the job");
        thread::sleep(Duration::from_millis(10));
    }
    assert!(
        text.contains(&format!(
            "Resuming: {done} of 6 segments ({} of 1500 frames)",
            done * 250
        )),
        "{text}"
    );
    assert!(
        std::fs::read(&out).unwrap() == std::fs::read(&reference).unwrap(),
        "the resumed file differs from an uninterrupted run"
    );
    assert_eq!(names(dir.path()), ["long.mkv", "out.mkv", "reference.mkv"]);
}

/// A stopped job says that its work is kept and how to resume it, in the
/// command line's words; run with other settings it is refused with
/// advice to use `--restart`, which then starts it over.
#[cfg(unix)]
#[test]
fn a_stopped_job_says_how_to_resume_and_restart_starts_over() {
    let dir = tempfile::tempdir().unwrap();
    let src = long_mkv(dir.path());
    let out = dir.path().join("out.mkv");
    let run = |extra: &[&str]| {
        let mut cmd = command(&[
            "run",
            src.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--codec",
            "ffv1",
            "--model",
            "none",
        ]);
        cmd.args(extra);
        cmd
    };

    let mut child = run(&[]).stderr(Stdio::piped()).spawn().unwrap();
    wait_for_segments(&mut child, &out, 1);
    signal(&child, "INT");
    let stopped = child.wait_with_output().unwrap();
    let text = stderr(&stopped);
    assert_eq!(stopped.status.code(), Some(130), "{text}");
    assert!(
        text.contains("Stopped: the work done so far is kept."),
        "{text}"
    );
    assert!(
        text.contains("Run the same command again to resume (")
            && text.contains("of 6 segments done)."),
        "{text}"
    );
    assert!(
        text.contains("are rendered and kept in .out.mkv.kinolift ("),
        "{text}"
    );
    assert!(
        text.contains("To discard it instead, delete that folder"),
        "{text}"
    );
    assert!(
        !text.contains("same job"),
        "the command line's words: {text}"
    );
    let done = done_segments(&out);
    assert!(done >= 1);

    let refused = run(&["--quality", "compact", "--json"]).output().unwrap();
    assert_eq!(refused.status.code(), Some(1), "{}", stderr(&refused));
    let events = json_lines(&refused);
    let failed = checked_stream(&events);
    assert_eq!(failed["code"], "job_mismatch", "{failed}");
    assert!(
        failed["message"]
            .as_str()
            .is_some_and(|m| m.contains("quality") && m.contains(&format!("{done} of 6 segments"))),
        "{failed}"
    );
    assert!(
        failed["hint"]
            .as_str()
            .is_some_and(|h| h.contains("--restart")),
        "{failed}"
    );
    assert_eq!(done_segments(&out), done, "the kept work is untouched");

    let restarted = run(&["--quality", "compact", "--restart", "--json"])
        .output()
        .unwrap();
    assert!(restarted.status.success(), "{}", stderr(&restarted));
    let events = json_lines(&restarted);
    assert_eq!(checked_stream(&events)["event"], "done");
    let restart = events
        .iter()
        .find(|e| e["event"] == "finding" && e["code"] == "job_restarted")
        .unwrap_or_else(|| panic!("{events:?}"));
    assert!(
        restart["message"]
            .as_str()
            .is_some_and(|m| m.contains(&format!("its {done} finished segments"))),
        "{restart}"
    );
    assert!(
        !events
            .iter()
            .any(|e| e["event"] == "finding" && e["code"] == "resumed"),
        "{events:?}"
    );
    assert_eq!(names(dir.path()), ["long.mkv", "out.mkv"]);
}

/// A job stopped on the GPU may be finished on the CPU: the device is how
/// the frames are computed, not what the model makes of them, so the same
/// command with `--device cpu` (what the advice for a GPU out of memory
/// says to do) resumes the job rather than call it another.
///
/// The frames are tiny and few per second, so that a segment is the
/// shortest there is (48 frames) and the first one is done within the
/// test's patience on a software GPU (Mesa's lavapipe, a hundred times
/// slower than a real one); and there are 16 of them, so that on a fast
/// GPU the job is still rendering when the stop arrives.
#[cfg(unix)]
#[test]
fn a_job_stopped_on_the_gpu_is_finished_on_the_cpu() {
    let live = live();
    let Some(model) = dev_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=32x18:rate=4:duration=192",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        src.to_str().unwrap(),
    ]);
    let out = dir.path().join("out.mkv");
    let run = |device: &str, tile: &str| {
        command(&[
            "run",
            src.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--json",
            "--model",
            model.to_str().unwrap(),
            "--device",
            device,
            "--tile",
            tile,
            "--codec",
            "ffv1",
        ])
    };
    let mut child = run("gpu", "96")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + PATIENCE;
    while done_segments(&out) < 1 {
        if let Ok(Some(_)) = child.try_wait() {
            let output = child.wait_with_output().unwrap();
            let events = json_lines(&output);
            let failed = checked_stream(&events);
            assert!(
                !live,
                "KINOLIFT_REQUIRE_LIVE=1 but the GPU job failed: {failed}"
            );
            return eprintln!("SKIP: no GPU job here: {failed}");
        }
        assert!(Instant::now() < deadline, "no segment got done on the GPU");
        thread::sleep(Duration::from_millis(5));
    }
    signal(&child, "INT");
    let stopped = child.wait_with_output().unwrap();
    assert_eq!(stopped.status.code(), Some(130));
    let done = done_segments(&out);
    assert!(done >= 1);

    let finished = run("cpu", "64").output().unwrap();
    assert!(finished.status.success(), "{}", stderr(&finished));
    let events = json_lines(&finished);
    assert_eq!(checked_stream(&events)["event"], "done");
    let resumed = events
        .iter()
        .find(|e| e["event"] == "finding" && e["code"] == "resumed")
        .unwrap_or_else(|| panic!("{events:?}"));
    assert!(
        resumed["message"]
            .as_str()
            .is_some_and(|m| m.contains(&format!("{done} of 16 segments"))),
        "{resumed}"
    );
    assert_eq!(names(dir.path()), ["out.mkv", "src.mkv"]);
}
