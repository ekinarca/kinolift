//! The NDJSON event stream of `kinolift run --json`.
//!
//! One JSON object per line on stdout. The first line is `hello` (protocol
//! and Kinolift versions), the last is `done` or `failed`, and nothing
//! follows it, even when a second Ctrl-C ends the process while the job is
//! still running. Each event is encoded before anything is written, so a
//! line is never left half-written.

use crate::term::errln;
use kinolift_proto::{ErrorInfo, Event};
use std::io::Write;
use std::sync::{Mutex, PoisonError};

/// Where the stream is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Nothing written yet.
    New,
    /// `hello` sent, the final event not yet.
    Open,
    /// The final event was sent.
    Ended,
}

/// Also serialises writers: the job's thread and an immediate exit.
static STATE: Mutex<State> = Mutex::new(State::New);

/// One line of JSON for `event`, or `None` when it cannot be encoded.
fn encode(event: &Event) -> Option<String> {
    match serde_json::to_string(event) {
        Ok(line) => Some(line),
        Err(e) if event.is_final() => {
            // The stream must still end; this one cannot fail (text only).
            let failed = Event::Failed(ErrorInfo {
                code: "internal_error".into(),
                message: format!("cannot encode the job's last event: {e}"),
                hint: Some("This is a bug in Kinolift. Please report it.".into()),
                report: None,
            });
            serde_json::to_string(&failed).ok()
        }
        Err(e) => {
            errln!("kinolift: an event could not be encoded and was left out: {e}");
            None
        }
    }
}

fn write_line(line: &str) {
    let mut stdout = std::io::stdout().lock();
    // A reader that went away must not stop the job: the exit code still
    // tells the result.
    let _ = stdout
        .write_all(line.as_bytes())
        .and_then(|()| stdout.write_all(b"\n"))
        .and_then(|()| stdout.flush());
}

/// Send `event`, starting the stream with `hello` if it has not started.
/// Events after the final one are dropped.
pub fn send(event: &Event) {
    let Some(line) = encode(event) else {
        return;
    };
    let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    if *state == State::New {
        if let Some(hello) = encode(&Event::hello(env!("CARGO_PKG_VERSION"))) {
            write_line(&hello);
        }
        *state = State::Open;
    }
    if *state == State::Ended {
        return;
    }
    write_line(&line);
    if event.is_final() {
        *state = State::Ended;
    }
}

/// End the stream with `info` unless it has ended already: for a process
/// that exits before its job can report.
pub fn end_with(info: ErrorInfo) {
    send(&Event::Failed(info));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_encode_to_single_lines() {
        let line = encode(&Event::hello("0.1.0")).unwrap();
        assert!(!line.contains('\n'));
        assert!(line.starts_with(r#"{"event":"hello""#), "{line}");
    }
}
