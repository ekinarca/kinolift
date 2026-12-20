//! ncnn's own log lines: routed to the application's handler when one is set; otherwise errors go
//! to standard error and the Vulkan device table nowhere (it used to land in the middle of the
//! command line's progress output on every run).
//!
//! The handler and the Vulkan instance are process-wide, so this binary holds its own tests: one
//! in this process with a handler, one that checks the default in a child process, where
//! standard error can be captured, and one whose handler calls back into the crate, in a child
//! process too, so that a deadlock fails the test instead of hanging it.

mod common;

use std::io::Read;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use common::{gpu_config, skip};
use kinolift_ncnn::{
    Backend, Error, GpuInstance, NativeLogLevel, Net, NetOptions, reset_native_log_handler,
    set_native_log_handler,
};

/// Set in the child process that checks the default logging.
const CHILD_ENV: &str = "KINOLIFT_TEST_NATIVE_LOG_CHILD";

/// Text of a line ncnn prints for every Vulkan device when it creates the instance.
const DEVICE_TABLE_MARK: &str = "queueC=";

/// A description with a layer type ncnn does not know; ncnn names the type in its error line.
fn unknown_layer(name: &str) -> String {
    format!("7767517\n1 1\n{name} layer0 0 1 out0\n")
}

fn load_unknown_layer(name: &str) {
    let err = Net::from_memory(
        Backend::Cpu,
        &NetOptions::default(),
        &unknown_layer(name),
        &[],
    )
    .unwrap_err();
    assert!(matches!(err, Error::ParamLoad { .. }), "{err:?}");
}

#[test]
fn a_handler_receives_errors_and_the_device_table() {
    if std::env::var_os(CHILD_ENV).is_some() {
        return;
    }
    let lines: Arc<Mutex<Vec<(NativeLogLevel, String)>>> = Arc::default();
    let sink = Arc::clone(&lines);
    set_native_log_handler(move |level, text| {
        sink.lock().unwrap().push((level, text.to_string()));
    });

    load_unknown_layer("KinoliftLogProbeA");
    let got = lines.lock().unwrap().clone();
    assert!(
        got.iter()
            .any(|(l, t)| *l == NativeLogLevel::Error && t.contains("KinoliftLogProbeA")),
        "{got:?}"
    );
    assert!(
        got.iter().all(|(_, t)| !t.ends_with('\n')),
        "lines keep a trailing newline: {got:?}"
    );

    // The device table is information, delivered when the instance is created.
    assert!(!GpuInstance::is_active());
    match GpuInstance::new(&gpu_config()) {
        Ok(gpu) => {
            let got = lines.lock().unwrap().clone();
            let table: Vec<_> = got
                .iter()
                .filter(|(_, t)| t.contains(DEVICE_TABLE_MARK))
                .collect();
            assert!(
                table.len() >= gpu.devices().len() && !table.is_empty(),
                "{got:?}"
            );
            assert!(
                table.iter().all(|(l, _)| *l == NativeLogLevel::Info),
                "{table:?}"
            );
        }
        Err(e) => skip(&format!(
            "no Vulkan ({e}); the device table was not checked"
        )),
    }

    // A panicking handler loses its line, not the process.
    set_native_log_handler(|_, _| panic!("handler panic"));
    load_unknown_layer("KinoliftLogProbeB");

    // After a reset nothing reaches the old handler.
    let sink = Arc::clone(&lines);
    set_native_log_handler(move |level, text| {
        sink.lock().unwrap().push((level, text.to_string()));
    });
    reset_native_log_handler();
    lines.lock().unwrap().clear();
    load_unknown_layer("KinoliftLogProbeC");
    assert!(lines.lock().unwrap().is_empty());
}

/// Runs only in the child process started by [`default_logging_keeps_stderr_clean`].
#[test]
fn default_logging_child() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    load_unknown_layer("KinoliftLogProbeChild");
    match GpuInstance::new(&gpu_config()) {
        Ok(gpu) => println!("child: {} Vulkan device(s)", gpu.device_count()),
        Err(e) => skip(&format!(
            "no Vulkan ({e}); the device table was not checked"
        )),
    }
}

/// Run the test `name` of this binary in a child process (with [`CHILD_ENV`] set); kill it and
/// fail if it has not finished within `limit`.
fn run_child(name: &str, limit: Duration) -> Output {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the child test process");
    // Read both pipes on their own threads, so a chatty child never blocks on a full pipe.
    let drain = |mut pipe: Box<dyn Read + Send>| {
        thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = pipe.read_to_end(&mut bytes);
            bytes
        })
    };
    let stdout = drain(Box::new(child.stdout.take().expect("piped stdout")));
    let stderr = drain(Box::new(child.stderr.take().expect("piped stderr")));
    let deadline = Instant::now() + limit;
    let status = loop {
        if let Some(status) = child.try_wait().expect("wait for the child") {
            break Some(status);
        }
        if Instant::now() >= deadline {
            // Our own child: stop it so the pipes close and the test can report.
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        thread::sleep(Duration::from_millis(20));
    };
    let stdout = stdout.join().expect("stdout reader");
    let stderr = stderr.join().expect("stderr reader");
    let Some(status) = status else {
        panic!(
            "the child test {name} did not finish within {limit:?} (deadlocked?)\nstdout:\n{}\n\
             stderr:\n{}",
            String::from_utf8_lossy(&stdout),
            String::from_utf8_lossy(&stderr)
        );
    };
    Output {
        status,
        stdout,
        stderr,
    }
}

#[test]
fn default_logging_keeps_stderr_clean() {
    if std::env::var_os(CHILD_ENV).is_some() {
        return;
    }
    let out = run_child("default_logging_child", Duration::from_secs(120));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "child failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("1 passed"),
        "the child test did not run\nstdout:\n{stdout}"
    );
    // ncnn's error still reaches stderr by default; the device table does not.
    assert!(
        stderr.contains("KinoliftLogProbeChild"),
        "stderr:\n{stderr}"
    );
    assert!(
        !stderr.contains(DEVICE_TABLE_MARK) && !stdout.contains(DEVICE_TABLE_MARK),
        "the device table was printed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

/// Runs only in the child process started by [`a_handler_may_call_back_into_the_crate`].
#[test]
fn reentrant_handler_child() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    // What the handler saw: the line, and whether a GPU instance was active then.
    let seen: Arc<Mutex<Vec<(NativeLogLevel, String, bool)>>> = Arc::default();
    let sink = Arc::clone(&seen);
    let nested = AtomicBool::new(false);
    set_native_log_handler(move |level, text| {
        // Both take the crate's process-wide GPU lock, which is held while ncnn creates the
        // instance and logs the device table.
        let active = GpuInstance::is_active();
        if active {
            let joined = GpuInstance::new(&gpu_config()).expect("join the live instance");
            assert!(joined.device_count() > 0);
            // A call into ncnn that logs, from inside the handler: its line comes after the
            // rest of the device table, not in the middle of it.
            if text.contains(DEVICE_TABLE_MARK) && !nested.swap(true, Ordering::Relaxed) {
                load_unknown_layer("KinoliftLogProbeNested");
            }
        }
        sink.lock().unwrap().push((level, text.to_string(), active));
    });

    load_unknown_layer("KinoliftLogProbeReentrant");
    match GpuInstance::new(&gpu_config()) {
        Ok(gpu) => {
            let seen = seen.lock().unwrap().clone();
            let table: Vec<_> = seen
                .iter()
                .filter(|(_, text, _)| text.contains(DEVICE_TABLE_MARK))
                .collect();
            assert!(!table.is_empty(), "{seen:?}");
            // Delivered once the instance existed and the lock was free again.
            assert!(table.iter().all(|(_, _, active)| *active), "{table:?}");
            // The table's lines for each device (patch 0004 logs them as information).
            let table_line = |text: &str| {
                ["queueC=", "fp16-p/s/u/a=", "subgroup=", "fp16-cm="]
                    .iter()
                    .any(|mark| text.contains(mark))
            };
            let last_table = seen.iter().rposition(|(_, text, _)| table_line(text));
            let nested = seen
                .iter()
                .position(|(_, text, _)| text.contains("KinoliftLogProbeNested"));
            assert!(
                matches!((last_table, nested), (Some(t), Some(n)) if n > t),
                "out of order: {seen:?}"
            );
            println!("child: {} Vulkan device(s)", gpu.device_count());
        }
        Err(e) => skip(&format!(
            "no Vulkan ({e}); the device table was not checked"
        )),
    }
    let seen = seen.lock().unwrap().clone();
    assert!(
        seen.iter()
            .any(|(level, text, _)| *level == NativeLogLevel::Error
                && text.contains("KinoliftLogProbeReentrant")),
        "{seen:?}"
    );
    reset_native_log_handler();
}

/// A handler may call any function of the crate. ncnn logs the device table from inside
/// instance creation, while the crate holds its process-wide GPU lock; a handler that asked
/// `GpuInstance::is_active()` then waited for that lock for ever.
#[test]
fn a_handler_may_call_back_into_the_crate() {
    if std::env::var_os(CHILD_ENV).is_some() {
        return;
    }
    let out = run_child("reentrant_handler_child", Duration::from_secs(60));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "child failed\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}
