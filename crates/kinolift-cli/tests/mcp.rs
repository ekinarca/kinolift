//! `kinolift mcp` as an MCP client drives it: the protocol in both of its
//! eras, every tool, jobs that queue, finish and stop, and a stdout that
//! carries nothing but protocol messages.

#[path = "../../kinolift-media/tests/common/mod.rs"]
mod common;

use base64::Engine as _;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// The longest any one step of these tests may take.
const PATIENCE: Duration = Duration::from_secs(180);

/// The protocol revision with a handshake that these tests speak first.
const LEGACY: &str = "2025-11-25";

/// The stateless revision, without a handshake.
const MODERN: &str = "2026-07-28";

/// Whether tests that need the dev models or a GPU must run rather than
/// skip (`KINOLIFT_REQUIRE_LIVE=1`).
fn live() -> bool {
    std::env::var("KINOLIFT_REQUIRE_LIVE").as_deref() == Ok("1")
}

/// The folder of the dev models (`KINOLIFT_DEV_MODELS`, else the source
/// tree's), or `None` to skip.
fn dev_models() -> Option<PathBuf> {
    let models = std::env::var_os("KINOLIFT_DEV_MODELS").map_or_else(
        || {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../third_party/models/realesrgan-ncnn-vulkan-20220424")
        },
        PathBuf::from,
    );
    if models.join("realesr-animevideov3-x2.json").is_file() {
        return Some(models);
    }
    assert!(
        !live(),
        "KINOLIFT_REQUIRE_LIVE=1 but {} has no realesr-animevideov3-x2",
        models.display()
    );
    eprintln!("SKIP: no dev models in {}", models.display());
    None
}

/// The small, fast model the tests use.
const MODEL: &str = "realesr-animevideov3-x2";

/// 2 s of 320×180 at 24 fps with a tone: a whole job takes seconds.
fn tiny(dir: &Path) -> PathBuf {
    let out = dir.join("tiny.mkv");
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x180:rate=24:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "flac",
        "-shortest",
        out.to_str().unwrap(),
    ]);
    out
}

/// 60 s of 640×360 at 25 fps: long enough to stop mid-render.
fn long(dir: &Path) -> PathBuf {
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

/// A stopped job's folder holds only what a later run resumes from: the
/// job record, the stored analysis and finished segments; never an
/// unfinished segment or the join's list.
fn assert_only_finished_work(job: &Path) {
    for name in names(job) {
        let finished = name == "job.json"
            || name == "timeline.json"
            || (name.starts_with("seg-")
                && Path::new(&name).extension().is_some_and(|e| e == "nut")
                && !name.contains("partial"));
        assert!(finished, "{name} is not finished work: {:?}", names(job));
    }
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

/// A `kinolift mcp` and the client side of its stdio.
struct Client {
    child: Child,
    input: Option<ChildStdin>,
    lines: mpsc::Receiver<String>,
    /// Every line the server wrote on stdout.
    stdout: Vec<String>,
    /// Notifications seen, in order.
    notifications: Vec<Value>,
    /// The server's stderr, line by line, as it comes.
    #[cfg_attr(not(unix), allow(dead_code, reason = "read by Unix-only tests"))]
    log: mpsc::Receiver<String>,
    stderr: Option<thread::JoinHandle<String>>,
    next: u64,
}

impl Client {
    /// Start `kinolift mcp` in `dir`, with `models` searched for models,
    /// as noisy below the protocol as it can be made: every log on, the
    /// Vulkan driver's chatter on, and (in debug builds) lines written to
    /// the process's stdout from Rust and with a raw write.
    fn start(dir: &Path, models: Option<&Path>) -> Self {
        Self::start_with(dir, models, |_| {})
    }

    /// [`Client::start`], with `adjust` adding to the command (before the
    /// `mcp` subcommand).
    fn start_with(dir: &Path, models: Option<&Path>, adjust: impl FnOnce(&mut Command)) -> Self {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_kinolift"));
        if let Some(models) = models {
            cmd.arg("--models-dir").arg(models);
        }
        adjust(&mut cmd);
        cmd.args(["-vvv", "mcp"])
            .current_dir(dir)
            .env("NO_COLOR", "1")
            .env("MVK_CONFIG_LOG_LEVEL", "4")
            .env("KINOLIFT_MCP_TEST_STDOUT_NOISE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().expect("the kinolift binary runs");
        let input = child.stdin.take();
        let out = child.stdout.take().unwrap();
        let mut err = child.stderr.take().unwrap();
        let (tx, lines) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(out).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let (log_tx, log) = mpsc::channel();
        let stderr = thread::spawn(move || {
            let mut text = String::new();
            for line in BufReader::new(&mut err).lines() {
                let Ok(line) = line else { break };
                let _ = log_tx.send(line.clone());
                text.push_str(&line);
                text.push('\n');
            }
            let _ = err.read_to_string(&mut text);
            text
        });
        Self {
            child,
            input,
            lines,
            stdout: Vec::new(),
            notifications: Vec::new(),
            log,
            stderr: Some(stderr),
            next: 0,
        }
    }

    /// Wait for a line of the server's log that contains `text`.
    #[cfg_attr(not(unix), allow(dead_code, reason = "used by Unix-only tests"))]
    fn wait_for_log(&mut self, text: &str) {
        let deadline = Instant::now() + PATIENCE;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.log.recv_timeout(left) {
                Ok(line) if line.contains(text) => return,
                Ok(_) => {}
                Err(e) => {
                    let _ = self.child.kill();
                    panic!("the log never said {text:?} ({e})");
                }
            }
        }
    }

    fn send(&mut self, message: &Value) {
        let input = self.input.as_mut().expect("stdin is open");
        writeln!(input, "{message}").unwrap();
        input.flush().unwrap();
    }

    /// The next message on stdout.
    fn receive(&mut self, deadline: Instant) -> Value {
        let left = deadline.saturating_duration_since(Instant::now());
        let line = match self.lines.recv_timeout(left) {
            Ok(line) => line,
            Err(e) => {
                let _ = self.child.kill();
                panic!("no message ({e}); stdout so far: {:?}", self.stdout);
            }
        };
        self.stdout.push(line.clone());
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("stdout is not JSON ({e}): {line}"))
    }

    /// Send a request and return its response (result or error).
    fn request(&mut self, method: &str, params: &Value) -> Value {
        self.next += 1;
        let id = self.next;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        let deadline = Instant::now() + PATIENCE;
        loop {
            let message = self.receive(deadline);
            if message["id"] == id {
                return message;
            }
            assert!(message.get("method").is_some(), "unexpected: {message}");
            self.notifications.push(message);
        }
    }

    /// The handshake of the revisions before 2026-07-28.
    fn initialize(&mut self) -> Value {
        let response = self.request(
            "initialize",
            &json!({
                "protocolVersion": LEGACY,
                "capabilities": {},
                "clientInfo": {"name": "kinolift-tests", "version": "0"},
            }),
        );
        self.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));
        response["result"].clone()
    }

    /// Call `tool`, with `meta` as the request's `_meta`.
    fn call_with(&mut self, tool: &str, arguments: &Value, meta: Option<&Value>) -> Value {
        let mut params = json!({"name": tool, "arguments": arguments});
        if let Some(meta) = meta {
            params["_meta"] = meta.clone();
        }
        let response = self.request("tools/call", &params);
        assert!(response.get("error").is_none(), "{tool}: {response}");
        response["result"].clone()
    }

    /// Call `tool` and return its JSON result; it must succeed.
    fn ok(&mut self, tool: &str, arguments: &Value) -> Value {
        let result = self.call_with(tool, arguments, None);
        result_json(tool, &result, false)
    }

    /// Call `tool` and return its error; it must fail as a tool error.
    fn err(&mut self, tool: &str, arguments: &Value) -> Value {
        let result = self.call_with(tool, arguments, None);
        let error = result_json(tool, &result, true)["error"].clone();
        assert!(error["code"].is_string(), "{tool}: {result}");
        assert!(error["message"].is_string(), "{tool}: {result}");
        assert!(
            error["hint"].is_string(),
            "every error says what to do: {result}"
        );
        error
    }

    /// Close stdin and wait for the server to exit; returns its exit code
    /// and stderr.
    fn close(mut self) -> (Option<i32>, String) {
        drop(self.input.take());
        let deadline = Instant::now() + PATIENCE;
        let status = loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                break status;
            }
            assert!(Instant::now() < deadline, "the server did not exit");
            thread::sleep(Duration::from_millis(20));
        };
        // Whatever is left on stdout must be protocol messages too.
        while let Ok(line) = self.lines.recv_timeout(Duration::from_secs(5)) {
            self.stdout.push(line);
        }
        check_protocol_only(&self.stdout);
        let stderr = self.stderr.take().unwrap().join().unwrap_or_default();
        (status.code(), stderr)
    }
}

/// The JSON a tool returned: its structured content, else its text.
fn result_json(tool: &str, result: &Value, error: bool) -> Value {
    assert_eq!(result["isError"], json!(error), "{tool}: {result}");
    if let Some(structured) = result.get("structuredContent") {
        // The same JSON is in the text, for clients that read only text.
        let text: Value =
            serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(&text, structured, "{tool}");
        return structured.clone();
    }
    let text = result["content"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("{tool}: {result}"));
    serde_json::from_str(text).unwrap_or_else(|e| panic!("{tool}: not JSON ({e}): {text}"))
}

/// Every line is one JSON-RPC 2.0 message.
fn check_protocol_only(lines: &[String]) {
    for line in lines {
        let message: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("a line on stdout is not a protocol message ({e}): {line}"));
        assert_eq!(message["jsonrpc"], "2.0", "{line}");
    }
}

/// Whether `pid` has a child process named `name` (Unix: `pgrep`).
#[cfg(unix)]
fn has_child(pid: u32, name: &str) -> bool {
    Command::new("pgrep")
        .args(["-P", &pid.to_string(), name])
        .output()
        .is_ok_and(|o| o.status.success())
}

fn decode_png(data: &str) -> (u32, u32) {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .expect("base64");
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "a PNG");
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    (width, height)
}

/// A whole agent session: discover the tools, check the machine, find a
/// model, probe, preview, run a job to the end while another waits, stop
/// that other one mid-render, and list them, with only protocol messages
/// on stdout throughout.
#[test]
fn an_agent_session_end_to_end() {
    let Some(models) = dev_models() else { return };
    let dir = tempfile::tempdir().unwrap();
    let folder = kinolift_engine::paths::canonicalize(dir.path()).unwrap();
    tiny(&folder);
    long(&folder);
    let mut client = Client::start(&folder, Some(&models));

    discover(&mut client);
    inspect(&mut client, &folder);
    preview(&mut client, &folder);
    run_jobs(&mut client, &folder);
    cancel_running(&mut client, &folder);
    let jobs = client.ok("list_jobs", &json!({}));
    let states: Vec<(&str, &str)> = jobs["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|j| (j["job_id"].as_str().unwrap(), j["state"].as_str().unwrap()))
        .collect();
    assert_eq!(states, [("job-1", "done"), ("job-2", "cancelled")]);

    // An unknown tool is a protocol error, not a tool error.
    let unknown = client.request("tools/call", &json!({"name": "nope", "arguments": {}}));
    assert_eq!(unknown["error"]["code"], -32602, "{unknown}");

    let (code, stderr) = client.close();
    assert_eq!(code, Some(0), "{stderr}");
    if cfg!(debug_assertions) {
        // The noise written to stdout went to stderr.
        assert!(stderr.contains("stdout noise at start"), "{stderr}");
        assert!(stderr.contains("stdout noise before a tool call"));
    }
}

/// The handshake, and the tools with their options.
fn discover(client: &mut Client) {
    let info = client.initialize();
    assert_eq!(info["protocolVersion"], LEGACY);
    assert_eq!(info["serverInfo"]["name"], "kinolift");
    assert!(info["capabilities"]["tools"].is_object());
    assert!(
        info["instructions"]
            .as_str()
            .unwrap()
            .contains("preview_frame")
    );
    let listed = client.request("tools/list", &json!({}))["result"]["tools"].clone();
    let tools: Vec<&str> = listed
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        tools,
        [
            "system_info",
            "list_models",
            "probe_media",
            "preview_frame",
            "start_job",
            "get_job",
            "wait_job",
            "cancel_job",
            "list_jobs",
        ]
    );
    for tool in listed.as_array().unwrap() {
        assert_eq!(tool["inputSchema"]["type"], "object", "{tool}");
        assert!(tool["description"].as_str().unwrap().len() > 40, "{tool}");
    }
    let start = &listed[4]["inputSchema"]["properties"];
    for option in [
        "input",
        "output",
        "model",
        "scale",
        "to",
        "denoise",
        "device",
        "restart",
        "overwrite",
    ] {
        assert!(
            start.get(option).is_some(),
            "start_job takes {option}: {start}"
        );
    }
    let preview = &listed[3]["inputSchema"]["properties"];
    for option in [
        "path", "time_s", "model", "scale", "to", "denoise", "device",
    ] {
        assert!(
            preview.get(option).is_some(),
            "preview_frame takes {option}: {preview}"
        );
    }
}

/// The machine, the models, a file, and errors that say what to do.
fn inspect(client: &mut Client, folder: &Path) {
    let system = client.ok("system_info", &json!({}));
    assert_eq!(system["server"]["working_folder"], json!(folder));
    assert!(system["doctor"].is_object(), "{system}");
    let models_listed = client.ok("list_models", &json!({}));
    let model = models_listed["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["name"] == MODEL)
        .unwrap_or_else(|| panic!("{MODEL} listed: {models_listed}"));
    assert_eq!(model["scale"], 2);
    assert_eq!(model["speed"], "fast");
    let card = client.ok("probe_media", &json!({"path": "tiny.mkv"}));
    assert_eq!(card["video"]["width"], 320);
    assert_eq!(card["path"], json!(folder.join("tiny.mkv")));
    let missing = client.err("probe_media", &json!({"path": "missing.mkv"}));
    assert_eq!(missing["code"], "input_not_found");
    let misspelt = client.err("probe_media", &json!({"file": "tiny.mkv"}));
    assert_eq!(misspelt["code"], "invalid_arguments");
    assert!(misspelt["hint"].as_str().unwrap().contains("path"));
}

/// A preview: two images, the full-size files, timing and an estimate.
fn preview(client: &mut Client, folder: &Path) {
    let result = client.call_with(
        "preview_frame",
        &json!({"path": "long.mkv", "time_s": 30, "model": MODEL}),
        None,
    );
    let content = result["content"].as_array().unwrap();
    assert_eq!(content.len(), 3, "{result}");
    assert_eq!(content[1]["type"], "image");
    assert_eq!(content[2]["type"], "image");
    assert_eq!(content[1]["mimeType"], "image/png");
    let source = decode_png(content[1]["data"].as_str().unwrap());
    let restored = decode_png(content[2]["data"].as_str().unwrap());
    assert_eq!(source, (1280, 720), "fitted into 1280 wide");
    assert_eq!(restored, source, "the same size, for comparison");
    let shown = result_json("preview_frame", &result, false);
    assert_eq!(shown["frame"], 750);
    assert_eq!(shown["output_size"], json!([1280, 720]));
    assert_eq!(shown["input_size"], json!([640, 360]));
    let estimate = &shown["estimate"];
    assert_eq!(estimate["frames"], 1500);
    assert!(estimate["total_s"].as_f64().unwrap() > 0.0);
    assert!(
        estimate["method"].as_str().unwrap().contains("per frame"),
        "{estimate}"
    );
    assert!(shown["timing"]["per_frame_s"].as_f64().unwrap() > 0.0);
    for file in ["source_png", "restored_png"] {
        let path = PathBuf::from(shown["files"][file].as_str().unwrap());
        assert!(path.is_file(), "{file}: {}", path.display());
        assert!(
            !path.starts_with(folder),
            "previews stay out of the user's folders"
        );
    }
    let detail = client.call_with(
        "preview_frame",
        &json!({"path": "long.mkv", "frame": 100, "view": "detail", "model": MODEL}),
        None,
    );
    assert_eq!(
        decode_png(detail["content"][2]["data"].as_str().unwrap()),
        (1280, 720),
        "the middle at full size"
    );
    // The size options of `kinolift run`: here without a model, through
    // the resampler a job uses.
    let sized = client.call_with(
        "preview_frame",
        &json!({"path": "tiny.mkv", "time_s": 1, "model": "none", "scale": 2}),
        None,
    );
    let shown = result_json("preview_frame", &sized, false);
    assert_eq!(shown["input_size"], json!([320, 180]), "{shown}");
    assert_eq!(shown["output_size"], json!([640, 360]), "{shown}");
    let fitted = client.call_with(
        "preview_frame",
        &json!({"path": "tiny.mkv", "time_s": 1, "model": "none", "to": "100x100"}),
        None,
    );
    let shown = result_json("preview_frame", &fitted, false);
    assert_eq!(shown["output_size"], json!([100, 56]), "{shown}");
    // What they refuse, as `kinolift run` does.
    for (option, code) in [
        (json!({"scale": 5}), "invalid_option"),
        (json!({"scale": 2, "to": "4k"}), "invalid_option"),
        (json!({"to": "huge"}), "invalid_arguments"),
        (json!({"denoise": 1.5}), "invalid_option"),
        (
            json!({"model": "none", "denoise": 0.5}),
            "option_needs_model",
        ),
        (json!({"model": "none", "tile": 64}), "option_needs_model"),
        (json!({"model": "anime", "denoise": 0.5}), "invalid_option"),
    ] {
        let mut args = json!({"path": "tiny.mkv"});
        args.as_object_mut()
            .unwrap()
            .extend(option.as_object().unwrap().clone());
        assert_eq!(client.err("preview_frame", &args)["code"], code, "{args}");
    }
    assert_eq!(
        client.err(
            "preview_frame",
            &json!({"path": "tiny.mkv", "time_s": 5, "model": "none"})
        )["code"],
        "time_out_of_range"
    );
}

/// Two jobs: the second waits while the first runs to the end, watched
/// with progress notifications; what `start_job` refuses.
fn run_jobs(client: &mut Client, folder: &Path) {
    let first = client.ok("start_job", &json!({"input": "tiny.mkv", "model": MODEL}));
    let second = client.ok("start_job", &json!({"input": "long.mkv", "model": MODEL}));
    assert_eq!(first["job_id"], "job-1");
    assert_eq!(first["output"], json!(folder.join("tiny.kinolift.mkv")));
    assert_eq!(second["state"], "queued", "one job at a time: {second}");
    assert_eq!(
        client.err("start_job", &json!({"input": "long.mkv"}))["code"],
        "output_in_use"
    );
    assert_eq!(
        client.err(
            "start_job",
            &json!({"input": "tiny.mkv", "output": "long.mkv", "overwrite": true})
        )["code"],
        "output_in_use",
        "an input is never overwritten"
    );
    assert_eq!(
        client.err(
            "start_job",
            &json!({"input": "tiny.mkv", "output": "tiny.mkv", "overwrite": true})
        )["code"],
        "output_is_input"
    );
    assert_eq!(
        client.err(
            "start_job",
            &json!({"input": "tiny.mkv", "model": "none", "denoise": 0.2})
        )["code"],
        "option_needs_model"
    );
    // What the engine would refuse when the job's turn comes is refused
    // now, with advice, and nothing is queued.
    for (args, code) in [
        (
            json!({"input": "tiny.mkv", "output": "out.png"}),
            "invalid_job",
        ),
        (
            json!({"input": "tiny.mkv", "output": "e.mkv", "encoder": "-y"}),
            "unknown_encoder",
        ),
        (
            json!({"input": "tiny.mkv", "output": "e.mkv", "encoder": "libx264", "codec": "hevc"}),
            "encoder_codec_mismatch",
        ),
        (
            json!({"input": "tiny.mkv", "output": "e.mp4", "codec": "ffv1"}),
            "container_codec_mismatch",
        ),
    ] {
        let error = client.err("start_job", &args);
        assert_eq!(error["code"], code, "{args}: {error}");
    }
    let listed = client.ok("list_jobs", &json!({}));
    let jobs = listed["jobs"].as_array().unwrap();
    assert_eq!(jobs.len(), 2, "nothing more was queued: {listed}");
    let running = jobs.iter().filter(|j| j["state"] == "running").count();
    assert!(running <= 1, "one job at a time: {listed}");

    // Wait for the first with a progress token: progress grows, and every
    // notification comes before the response.
    let before = client.notifications.len();
    let done = client.call_with(
        "wait_job",
        &json!({"job_id": "job-1", "timeout_s": 170}),
        Some(&json!({"progressToken": "tiny"})),
    );
    let done = result_json("wait_job", &done, false);
    assert_eq!(done["state"], "done", "{done}");
    assert_eq!(done["percent"], 100.0);
    let report = &done["report"];
    assert!(report.is_object(), "{done}");
    let output = folder.join("tiny.kinolift.mkv");
    assert!(output.is_file());
    let progress: Vec<f64> = client.notifications[before..]
        .iter()
        .filter(|n| n["method"] == "notifications/progress")
        .map(|n| {
            assert_eq!(n["params"]["progressToken"], "tiny");
            n["params"]["progress"].as_f64().unwrap()
        })
        .collect();
    assert!(progress.len() >= 3, "{progress:?}");
    assert!(
        progress.windows(2).all(|w| w[0] < w[1]),
        "progress grows: {progress:?}"
    );
    assert_eq!(
        client.err("start_job", &json!({"input": "tiny.mkv"}))["code"],
        "output_exists"
    );
}

/// The second job runs now: stop it mid-render.
fn cancel_running(client: &mut Client, folder: &Path) {
    let deadline = Instant::now() + PATIENCE;
    loop {
        let job = client.ok("get_job", &json!({"job_id": "job-2"}));
        if job["stage"] == "render" && job["progress"]["done"].as_u64().unwrap_or(0) > 0 {
            break;
        }
        assert!(
            job["state"] == "running" || job["state"] == "queued",
            "{job}"
        );
        assert!(Instant::now() < deadline, "job-2 never rendered: {job}");
        thread::sleep(Duration::from_millis(100));
    }
    #[cfg(unix)]
    assert!(
        has_child(client.child.id(), "ffmpeg"),
        "FFmpeg runs for the job"
    );
    let asked = Instant::now();
    let cancelled = client.ok("cancel_job", &json!({"job_id": "job-2"}));
    assert_eq!(cancelled["state"], "cancelled", "{cancelled}");
    assert_eq!(cancelled["error"]["code"], "cancelled");
    assert!(
        asked.elapsed() < Duration::from_secs(20),
        "{:?}",
        asked.elapsed()
    );
    #[cfg(unix)]
    {
        // FFmpeg is gone, and so is the unfinished output.
        let deadline = Instant::now() + Duration::from_secs(10);
        while has_child(client.child.id(), "ffmpeg") {
            assert!(
                Instant::now() < deadline,
                "FFmpeg still runs after cancel_job"
            );
            thread::sleep(Duration::from_millis(50));
        }
    }
    // The stopped job keeps its finished work (the analysis, and any
    // segment done) in its folder, to resume; nothing unfinished is left.
    assert_eq!(
        names(folder),
        [
            ".long.kinolift.mkv.kinolift",
            "long.mkv",
            "tiny.kinolift.mkv",
            "tiny.mkv"
        ]
    );
    assert_only_finished_work(&folder.join(".long.kinolift.mkv.kinolift"));
    assert_eq!(
        client.err("get_job", &json!({"job_id": "job-9"}))["code"],
        "unknown_job"
    );
}

/// A client that leaves while a preview renders on the GPU: the server
/// stops the preview at once, waits for its GPU work, removes every
/// temporary file, and exits cleanly (not killed by a crash in the exit
/// handlers under running GPU threads), at whatever point the preview was.
/// Where the CPU tile outlasts the server's patience (on a slow processor,
/// such as a CI runner's), the server quits without waiting for it, and
/// still removes the temporary files that work registered.
#[cfg(unix)]
#[test]
fn leaving_during_a_preview_stops_it_cleanly() {
    let Some(models) = dev_models() else { return };
    let dir = tempfile::tempdir().unwrap();
    let folder = kinolift_engine::paths::canonicalize(dir.path()).unwrap();
    // 1280×720 doubled: a preview that spends a while on the GPU.
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1280x720:rate=25:duration=10",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        folder.join("big.mkv").to_str().unwrap(),
    ]);
    // 1920×1080 in one tile on the CPU: several seconds that cannot stop.
    common::ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1920x1080:rate=25:duration=2",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        folder.join("huge.mkv").to_str().unwrap(),
    ]);
    // At points through the preview on the GPU; then once the model runs
    // on the CPU in one tile, which takes seconds and cannot stop midway:
    // the server must wait for it, not exit under it.
    let cases = [
        ("gpu", "", 300),
        ("gpu", "", 1600),
        ("gpu", "analyze", 0),
        ("gpu", "render", 0),
        ("cpu", "render", 300),
    ];
    for (device, stage, delay_ms) in cases {
        let what = format!("{device}, {delay_ms} ms after {stage:?}");
        let temp = tempfile::tempdir().unwrap();
        let mut client = Client::start_with(&folder, Some(&models), |cmd| {
            cmd.env("TMPDIR", temp.path());
        });
        client.initialize();
        client.next += 1;
        let id = client.next;
        let mut arguments = json!({"path": "big.mkv", "time_s": 5, "model": MODEL});
        if device == "cpu" {
            arguments = json!({"path": "huge.mkv", "time_s": 1, "model": MODEL});
            arguments["device"] = json!("cpu");
            arguments["tile"] = json!(8192);
        }
        client.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {"name": "preview_frame", "arguments": arguments},
        }));
        if !stage.is_empty() {
            client.wait_for_log(&format!("preview stage: {stage}"));
        }
        thread::sleep(Duration::from_millis(delay_ms));
        let left_at = Instant::now();
        let (code, stderr) = client.close();
        assert_eq!(
            code,
            Some(0),
            "{what}: a clean exit, not a signal: {stderr}"
        );
        assert!(
            left_at.elapsed() < Duration::from_secs(30),
            "{what}: {:?}",
            left_at.elapsed()
        );
        assert_eq!(
            names(temp.path()),
            Vec::<String>::new(),
            "{what}: no temporary file is left"
        );
    }
    assert_eq!(names(&folder), ["big.mkv", "huge.mkv"]);
}

/// An FFmpeg that is too old is reported as too old, with the engine's
/// code and advice, by every tool that needs it.
#[cfg(unix)]
#[test]
fn an_unusable_ffmpeg_keeps_its_own_code() {
    let dir = tempfile::tempdir().unwrap();
    let old = dir.path().join("old-ffmpeg");
    std::fs::create_dir(&old).unwrap();
    for tool in ["ffmpeg", "ffprobe"] {
        let path = old.join(tool);
        common::write_script(
            &path,
            &format!(
                "#!/bin/sh\necho \"{tool} version 4.4.2 Copyright (c) 2000-2021 the FFmpeg developers\"\necho \"libavutil      56. 70.100 / 56. 70.100\"\nexit 0\n"
            ),
        );
    }
    std::fs::write(dir.path().join("a.mkv"), b"not really").unwrap();
    let mut client = Client::start_with(dir.path(), None, |cmd| {
        cmd.arg("--ffmpeg-dir").arg(&old);
    });
    client.initialize();
    for (tool, args) in [
        ("probe_media", json!({"path": "a.mkv"})),
        ("preview_frame", json!({"path": "a.mkv"})),
        ("start_job", json!({"input": "a.mkv"})),
    ] {
        let error = client.err(tool, &args);
        assert_eq!(error["code"], "ffmpeg_too_old", "{tool}: {error}");
        assert!(
            error["message"].as_str().unwrap().contains("4.4.2"),
            "{tool}: {error}"
        );
    }
    let (code, _) = client.close();
    assert_eq!(code, Some(0));
}

/// The 2026-07-28 revision has no handshake: every request says which
/// revision it speaks.
#[test]
fn the_stateless_revision_needs_no_handshake() {
    let dir = tempfile::tempdir().unwrap();
    let mut client = Client::start(dir.path(), None);
    let meta = json!({
        "io.modelcontextprotocol/protocolVersion": MODERN,
        "io.modelcontextprotocol/clientInfo": {"name": "kinolift-tests", "version": "0"},
        "io.modelcontextprotocol/clientCapabilities": {},
    });
    let discovered = client.request("server/discover", &json!({"_meta": meta}));
    let versions = &discovered["result"]["supportedVersions"];
    assert!(
        versions.as_array().unwrap().contains(&json!(MODERN)),
        "{discovered}"
    );
    assert!(versions.as_array().unwrap().contains(&json!(LEGACY)));
    let listed = client.call_with("list_jobs", &json!({}), Some(&meta));
    assert_eq!(
        result_json("list_jobs", &listed, false),
        json!({"jobs": []})
    );
    let (code, _) = client.close();
    assert_eq!(code, Some(0));
}

/// When the client goes away, the server stops its job, removes what it
/// had written, and exits; Ctrl-C (SIGTERM, SIGINT) does the same with the
/// signal's exit code.
#[cfg(unix)]
#[test]
fn the_server_stops_its_jobs_when_it_stops() {
    let Some(models) = dev_models() else { return };
    for how in ["eof", "TERM"] {
        let dir = tempfile::tempdir().unwrap();
        let folder = kinolift_engine::paths::canonicalize(dir.path()).unwrap();
        long(&folder);
        let mut client = Client::start(&folder, Some(&models));
        client.initialize();
        client.ok("start_job", &json!({"input": "long.mkv", "model": MODEL}));
        let deadline = Instant::now() + PATIENCE;
        loop {
            let job = client.ok("get_job", &json!({"job_id": "job-1"}));
            if job["stage"] == "render" {
                break;
            }
            assert!(Instant::now() < deadline, "{job}");
            thread::sleep(Duration::from_millis(100));
        }
        let pid = client.child.id();
        if how == "TERM" {
            let sent = Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .status()
                .unwrap();
            assert!(sent.success());
        }
        let stopped = Instant::now();
        let (code, stderr) = client.close();
        assert!(
            stopped.elapsed() < Duration::from_secs(30),
            "{how}: {:?}",
            stopped.elapsed()
        );
        let expected = if how == "TERM" { 130 } else { 0 };
        assert_eq!(code, Some(expected), "{how}: {stderr}");
        assert_eq!(
            names(&folder),
            [".long.kinolift.mkv.kinolift", "long.mkv"],
            "{how}: only the job's finished work is left"
        );
        assert_only_finished_work(&folder.join(".long.kinolift.mkv.kinolift"));
    }
}
