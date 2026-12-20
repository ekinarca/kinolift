//! Terminal styling that degrades to plain text when output is piped,
//! `NO_COLOR` is set or the terminal cannot show it.
//!
//! Colour is decided per stream: `kinolift run` talks to people on stderr
//! (stdout carries NDJSON), while `probe`, `doctor` and `models` print on
//! stdout. Redirecting one stream must not put escape codes in a log file,
//! nor strip colour from the other stream.

use console::{Style, Term};
use kinolift_proto::Severity;

/// How to print for people on one stream.
#[derive(Debug, Clone)]
pub struct Ui {
    color: bool,
    /// Whether stderr is a terminal that can draw progress bars (not a
    /// file, a pipe or a dumb terminal).
    pub interactive: bool,
}

impl Ui {
    /// For text written to stderr.
    pub fn stderr() -> Self {
        Self {
            color: console::colors_enabled_stderr(),
            interactive: Self::stderr_is_live(),
        }
    }

    /// Plain text, for tests that read what is printed.
    #[cfg(test)]
    pub fn plain() -> Self {
        Self {
            color: false,
            interactive: false,
        }
    }

    /// For text written to stdout.
    pub fn stdout() -> Self {
        Self {
            color: console::colors_enabled(),
            interactive: Self::stderr_is_live(),
        }
    }

    /// Whether indicatif will draw on stderr: it hides its bars on
    /// anything but a terminal, and on a dumb one.
    fn stderr_is_live() -> bool {
        Term::stderr().is_term() && !console::is_dumb()
    }

    fn paint(&self, style: &Style, text: &str) -> String {
        if self.color {
            // Forced: the stream was checked above; console would check
            // stdout again when the text is displayed.
            style.apply_to(text).force_styling(true).to_string()
        } else {
            text.to_string()
        }
    }

    /// Emphasis.
    pub fn bold(&self, text: &str) -> String {
        self.paint(&Style::new().bold(), text)
    }

    /// De-emphasis.
    pub fn dim(&self, text: &str) -> String {
        self.paint(&Style::new().dim(), text)
    }

    /// A row label.
    pub fn label(&self, text: &str) -> String {
        self.paint(&Style::new().cyan(), text)
    }

    /// Success.
    pub fn good(&self, text: &str) -> String {
        self.paint(&Style::new().green(), text)
    }

    /// Caution.
    pub fn warn(&self, text: &str) -> String {
        self.paint(&Style::new().yellow(), text)
    }

    /// Failure.
    pub fn bad(&self, text: &str) -> String {
        self.paint(&Style::new().red().bold(), text)
    }
}

/// The marker printed before a finding.
pub fn severity_mark(ui: &Ui, severity: Severity) -> String {
    match severity {
        Severity::Warning => ui.warn("  !"),
        Severity::Notice => ui.label("  •"),
        Severity::Info => ui.dim("  ·"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_text_stays_plain() {
        let ui = Ui {
            color: false,
            interactive: false,
        };
        assert_eq!(ui.bad("Failed:"), "Failed:");
        let ui = Ui {
            color: true,
            interactive: false,
        };
        assert!(ui.bad("Failed:").contains("\u{1b}["), "colour is forced on");
    }
}
