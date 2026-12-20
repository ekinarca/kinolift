//! Kinolift's log lines on stderr.
//!
//! The libraries report through `tracing` (the fast tier says why it fell
//! back to the CPU, FFmpeg's own messages are traced). This is a small
//! subscriber for the CLI: plain lines on stderr, printed above the
//! progress bar and never on stdout, where `--json` streams events.
//! Warnings show by default; `-v`, `-vv` and `-vvv` add info, debug and
//! trace lines, and `KINOLIFT_LOG` (`off`, `error`, `warn`, `info`,
//! `debug`, `trace`) sets the level when no `-v` is given.
//!
//! ncnn's own log lines come here too, under `kinolift::ncnn`: its errors
//! as warnings, its information (such as the Vulkan device table) as debug
//! lines.

use crate::term::errln;
use kinolift_ncnn::NativeLogLevel;
use std::fmt::{self, Write as _};
use tracing::field::{Field, Visit};
use tracing::level_filters::LevelFilter;
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

/// The environment variable that sets the level.
const ENV: &str = "KINOLIFT_LOG";

/// Where ncnn's own log lines are traced.
const NCNN: &str = "kinolift::ncnn";

/// The level for `verbose` `-v` flags and the environment.
fn level(verbose: u8, env: Option<&str>) -> LevelFilter {
    match verbose {
        // An empty value counts as unset (tracing would read it as `error`).
        0 => env
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .and_then(|text| text.parse::<LevelFilter>().ok())
            .unwrap_or(LevelFilter::WARN),
        1 => LevelFilter::INFO,
        2 => LevelFilter::DEBUG,
        _ => LevelFilter::TRACE,
    }
}

/// Start printing Kinolift's log lines for `verbose` `-v` flags.
pub fn init(verbose: u8) {
    let env = std::env::var(ENV).ok();
    let max = level(verbose, env.as_deref());
    if max == LevelFilter::OFF {
        return;
    }
    // Fails only if a subscriber is already set, which is fine.
    let _ = tracing::subscriber::set_global_default(StderrLog { max });
}

/// Send ncnn's own log lines to the log: its errors, which often say more
/// than the error that reaches the job (the layer it does not know, the
/// shader that did not compile), as warnings, and everything else as debug
/// lines. Without this, ncnn prints its errors on stderr itself, past the
/// level the user chose and through the progress bar.
///
/// Call before anything creates a GPU instance. The handler runs on ncnn's
/// worker threads too, and only writes a line.
pub fn route_ncnn_logs() {
    kinolift_ncnn::set_native_log_handler(|level, line| {
        if level == NativeLogLevel::Error {
            tracing::warn!(target: NCNN, "{line}");
        } else {
            tracing::debug!(target: NCNN, "{line}");
        }
    });
}

/// Events from Kinolift's crates at or above a level, one line each.
struct StderrLog {
    max: LevelFilter,
}

/// Collects an event's message and fields into one line.
#[derive(Default)]
struct Line {
    message: String,
    fields: String,
}

impl Visit for Line {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message.push_str(value);
        } else {
            let _ = write!(self.fields, " {}={value}", field.name());
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            let _ = write!(self.message, "{value:?}");
        } else {
            let _ = write!(self.fields, " {}={value:?}", field.name());
        }
    }
}

impl StderrLog {
    fn wants(&self, metadata: &Metadata<'_>) -> bool {
        *metadata.level() <= self.max && metadata.target().starts_with("kinolift")
    }
}

impl Subscriber for StderrLog {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        self.wants(metadata)
    }

    fn max_level_hint(&self) -> Option<LevelFilter> {
        Some(self.max)
    }

    // Kinolift records events only; spans get a placeholder id.
    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _: &Id, _: &Record<'_>) {}

    fn record_follows_from(&self, _: &Id, _: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let metadata = event.metadata();
        if !self.wants(metadata) {
            return;
        }
        let mut line = Line::default();
        event.record(&mut line);
        let level = match *metadata.level() {
            Level::ERROR => "error",
            Level::WARN => "warning",
            Level::INFO => "info",
            Level::DEBUG => "debug",
            Level::TRACE => "trace",
        };
        errln!(
            "{level} [{}] {}{}",
            metadata.target(),
            line.message,
            line.fields
        );
    }

    fn enter(&self, _: &Id) {}

    fn exit(&self, _: &Id) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_beat_the_environment() {
        assert_eq!(level(0, None), LevelFilter::WARN);
        assert_eq!(level(0, Some("debug")), LevelFilter::DEBUG);
        assert_eq!(level(0, Some("off")), LevelFilter::OFF);
        assert_eq!(level(0, Some("nonsense")), LevelFilter::WARN);
        assert_eq!(level(0, Some(" ")), LevelFilter::WARN);
        assert_eq!(level(0, Some("Info")), LevelFilter::INFO);
        assert_eq!(level(1, Some("off")), LevelFilter::INFO);
        assert_eq!(level(2, None), LevelFilter::DEBUG);
        assert_eq!(level(9, None), LevelFilter::TRACE);
    }
}
