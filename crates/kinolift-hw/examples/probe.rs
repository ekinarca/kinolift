//! Probe this machine and print the report and the recommendation as
//! pretty JSON.
//!
//! ```text
//! cargo run -p kinolift-hw --example probe -- [--quick] [--vulkan-loader PATH] [--raw | --redact]
//! ```
//!
//! `--raw` prints the unmerged observations instead (what test fixtures are
//! made of; they hold GPU UUIDs and PCI addresses). `--redact` prints the
//! report without hardware identifiers or home-directory paths, for sharing.

use kinolift_hw::{HardwareReport, ProbeOptions, Recommendation, assemble, collect, recommend};
use serde::Serialize;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

/// Keeps the field order of the structs (a `json!` map would sort keys).
#[derive(Serialize)]
struct Output<'a> {
    report: &'a HardwareReport,
    recommendation: &'a Recommendation,
}

fn main() -> ExitCode {
    let mut opts = ProbeOptions::default();
    let mut raw = false;
    let mut redact = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--quick" => opts.quick = true,
            "--raw" => raw = true,
            "--redact" => redact = true,
            "--vulkan-loader" => {
                if let Some(p) = args.next() {
                    opts.vulkan_loader = Some(PathBuf::from(p));
                } else {
                    eprintln!("--vulkan-loader needs a path");
                    return ExitCode::from(2);
                }
            }
            "-h" | "--help" => {
                println!("usage: probe [--quick] [--vulkan-loader PATH] [--raw | --redact]");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown argument {other:?}");
                return ExitCode::from(2);
            }
        }
    }
    if raw && redact {
        eprintln!("--raw observations cannot be redacted; share the --redact report instead");
        return ExitCode::from(2);
    }
    let started = Instant::now();
    let (host, obs) = collect(&opts);
    let json = if raw {
        serde_json::to_string_pretty(&serde_json::json!({ "host": host, "observations": obs }))
    } else {
        let mut report = assemble(host, &obs);
        let recommendation = recommend(&report);
        if redact {
            report = report.redacted();
        }
        serde_json::to_string_pretty(&Output {
            report: &report,
            recommendation: &recommendation,
        })
    };
    match json {
        Ok(s) => {
            println!("{s}");
            eprintln!("probe took {} ms", started.elapsed().as_millis());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("serialisation failed: {e}");
            ExitCode::FAILURE
        }
    }
}
