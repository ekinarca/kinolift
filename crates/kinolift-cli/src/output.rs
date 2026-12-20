//! Results of `probe`, `doctor` and `models`: one JSON document on stdout
//! with `--json` (an error too, as `{"error": {...}}`), else text, and the
//! exit code.

use crate::exit;
use crate::hints;
use crate::term::{errln, outln};
use crate::ui::Ui;
use kinolift_proto::ErrorInfo;
use serde::Serialize;

/// An error as a JSON document.
#[derive(Serialize)]
struct ErrorDocument<'a> {
    error: &'a ErrorInfo,
}

/// Printed if even an error cannot be encoded (it holds only text, so this
/// should not happen).
const FALLBACK: &str =
    r#"{"error":{"code":"internal_error","message":"cannot encode the error","hint":null}}"#;

/// Print `value` as one JSON document on stdout; returns the exit code.
pub fn json<T: Serialize>(value: &T) -> u8 {
    match serde_json::to_string_pretty(value) {
        Ok(text) => {
            outln!("{text}");
            exit::OK
        }
        Err(e) => unencodable(&e),
    }
}

/// Report that a result could not be written as JSON.
pub fn unencodable(e: &serde_json::Error) -> u8 {
    // serde refuses paths that are not valid Unicode; nothing else in these
    // results can fail to encode.
    let info = if e.to_string().contains("UTF-8") {
        ErrorInfo {
            code: "path_not_unicode".into(),
            message: format!("cannot write the result as JSON: {e}"),
            hint: Some(
                "A file or folder name is not valid Unicode. Rename it, or run without --json."
                    .into(),
            ),
            report: None,
        }
    } else {
        ErrorInfo {
            code: "internal_error".into(),
            message: format!("cannot write the result as JSON: {e}"),
            hint: Some("This is a bug in Kinolift. Please report it.".into()),
            report: None,
        }
    };
    error(info, true)
}

/// Report `info` with the CLI's advice: as a JSON document on stdout with
/// `json`, else on stderr. Returns the exit code.
pub fn error(info: ErrorInfo, json: bool) -> u8 {
    let info = hints::apply(info);
    if json {
        let text = serde_json::to_string_pretty(&ErrorDocument { error: &info })
            .unwrap_or_else(|_| FALLBACK.to_string());
        outln!("{text}");
    } else {
        let ui = Ui::stderr();
        errln!("{} {}", ui.bad("Error:"), info.message);
        if let Some(hint) = &info.hint {
            errln!("       {}", ui.dim(hint));
        }
    }
    exit::FAILED
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_fallback_is_json() {
        let value: serde_json::Value = serde_json::from_str(super::FALLBACK).unwrap();
        assert_eq!(value["error"]["code"], "internal_error");
    }
}
