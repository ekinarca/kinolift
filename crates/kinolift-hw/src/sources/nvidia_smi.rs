//! `nvidia-smi` fallback for when NVML cannot be loaded directly.
//!
//! Query: `nvidia-smi --query-gpu=<FIELDS> --format=csv,noheader,nounits`.
//! Field names are documented by `nvidia-smi --help-query-gpu`;
//! `compute_cap` exists only on drivers from the R510 era onwards, so a
//! driver that rejects it is queried again without it.

use super::subprocess::{self, RunError};
use crate::observe::SmiGpu;
use crate::pci::normalize_uuid;
use crate::report::{ProbeWarning, SourceKind, WarningCode};
use std::time::Duration;

/// Fields queried, in order.
pub const FIELDS: &str = "index,name,pci.bus_id,uuid,driver_version,memory.total,memory.used,memory.free,pci.device_id,compute_cap";

/// The same without `compute_cap`, for old drivers.
pub const FIELDS_LEGACY: &str =
    "index,name,pci.bus_id,uuid,driver_version,memory.total,memory.used,memory.free,pci.device_id";

const MIB: u64 = 1024 * 1024;

fn value(s: &str) -> Option<&str> {
    let t = s.trim();
    let lower = t.to_ascii_lowercase();
    if t.is_empty()
        || lower.starts_with("[n/a")
        || lower.starts_with("[not supported")
        || lower == "n/a"
    {
        None
    } else {
        Some(t)
    }
}

fn mib(s: &str) -> Option<u64> {
    value(s)?.parse::<u64>().ok().map(|v| v.saturating_mul(MIB))
}

fn hex(s: &str) -> Option<u32> {
    let t = value(s)?;
    let t = t
        .strip_prefix("0x")
        .or_else(|| t.strip_prefix("0X"))
        .unwrap_or(t);
    u32::from_str_radix(t, 16).ok()
}

fn cc(s: &str) -> Option<(u32, u32)> {
    let (a, b) = value(s)?.split_once('.')?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

/// Parse `--format=csv,noheader,nounits` output for [`FIELDS`]
/// (`with_compute_cap`) or [`FIELDS_LEGACY`]. A comma inside the name is
/// tolerated (the name is everything between the index and the fixed tail).
/// Malformed lines are skipped and returned.
pub fn parse(text: &str, with_compute_cap: bool) -> (Vec<SmiGpu>, Vec<String>) {
    let tail = if with_compute_cap { 8 } else { 7 };
    let mut gpus = Vec::new();
    let mut bad = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() < tail + 2 {
            bad.push(line.to_owned());
            continue;
        }
        let Ok(index) = parts[0].trim().parse::<u32>() else {
            bad.push(line.to_owned());
            continue;
        };
        let name_end = parts.len() - tail;
        let name = parts[1..name_end].join(",").trim().to_owned();
        let t = &parts[name_end..];
        gpus.push(SmiGpu {
            index,
            name,
            bus_id: value(t[0]).and_then(|v| v.parse().ok()),
            uuid: value(t[1]).and_then(normalize_uuid),
            driver_version: value(t[2]).map(ToOwned::to_owned),
            memory_total: mib(t[3]),
            memory_used: mib(t[4]),
            memory_free: mib(t[5]),
            pci_device_id: hex(t[6]),
            compute_cap: t.get(7).and_then(|v| cc(v)),
        });
    }
    (gpus, bad)
}

/// Run `nvidia-smi` and parse it.
///
/// # Errors
///
/// A warning describing why no data came back. A missing `nvidia-smi` is
/// reported with [`WarningCode::LibraryNotFound`] so the caller can classify
/// it as unavailable rather than failed.
pub fn query(limit: Duration) -> Result<(Vec<SmiGpu>, Vec<ProbeWarning>), ProbeWarning> {
    let mut warnings = Vec::new();
    let run = |fields: &str| {
        let arg = format!("--query-gpu={fields}");
        subprocess::run(
            "nvidia-smi",
            &[&arg, "--format=csv,noheader,nounits"],
            limit,
        )
    };
    let to_warning = |e: RunError| {
        let code = if e.is_not_found() {
            WarningCode::LibraryNotFound
        } else if matches!(e, RunError::TimedOut { .. }) {
            WarningCode::TimedOut
        } else {
            WarningCode::SubprocessFailed
        };
        ProbeWarning::new(SourceKind::NvidiaSmi, code, e.to_string())
    };
    let mut out = run(FIELDS).map_err(to_warning)?;
    let mut with_cc = true;
    let rejected_field =
        |s: &str| s.contains("not a valid field") || s.contains("Invalid combination");
    if !out.status.success() && (rejected_field(&out.stdout) || rejected_field(&out.stderr)) {
        out = run(FIELDS_LEGACY).map_err(to_warning)?;
        with_cc = false;
    }
    if !out.status.success() {
        let msg = format!(
            "nvidia-smi exited with {}: {}{}",
            out.status,
            out.stdout.trim(),
            out.stderr.trim()
        );
        let code =
            if out.stdout.contains("version mismatch") || out.stderr.contains("version mismatch") {
                WarningCode::DriverVersionMismatch
            } else {
                WarningCode::SubprocessFailed
            };
        return Err(ProbeWarning::new(SourceKind::NvidiaSmi, code, msg));
    }
    let (gpus, bad) = parse(&out.stdout, with_cc);
    for line in bad {
        warnings.push(ProbeWarning::new(
            SourceKind::NvidiaSmi,
            WarningCode::ParseError,
            format!("unparsed nvidia-smi line: {line:?}"),
        ));
    }
    Ok((gpus, warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn parses_modern_rows() {
        let text = "0, NVIDIA GeForce RTX 4090, 00000000:01:00.0, GPU-6c3a1d0e-8f4b-4d7e-9a21-0b5c7e9f1a23, 580.95.05, 24564, 1021, 23081, 0x268410DE, 8.9\n\
                    1, NVIDIA GeForce RTX 3060, 00000000:02:00.0, GPU-11111111-2222-3333-4444-555555555555, 580.95.05, 12288, 5, 11953, 0x250310DE, 8.6\n";
        let (g, bad) = parse(text, true);
        assert!(bad.is_empty());
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].name, "NVIDIA GeForce RTX 4090");
        assert_eq!(g[0].bus_id.unwrap().to_string(), "0000:01:00.0");
        assert_eq!(g[0].memory_total, Some(24564 * MIB));
        assert_eq!(g[0].pci_device_id, Some(0x2684_10DE));
        assert_eq!(g[0].compute_cap, Some((8, 9)));
        assert_eq!(g[1].compute_cap, Some((8, 6)));
    }

    #[test]
    fn parses_legacy_rows_and_na() {
        let text = "0, Quadro K2200, 00000000:03:00.0, GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee, 470.256.02, 4096, [N/A], [N/A], 0x13BA10DE\n";
        let (g, bad) = parse(text, false);
        assert!(bad.is_empty(), "{bad:?}");
        assert_eq!(g[0].name, "Quadro K2200");
        assert_eq!(g[0].memory_used, None);
        assert_eq!(g[0].compute_cap, None);
        assert_eq!(g[0].driver_version.as_deref(), Some("470.256.02"));
    }

    #[test]
    fn tolerates_comma_in_name_and_bad_lines() {
        let text = "0, Weird, Name GPU, 00000000:01:00.0, GPU-6c3a1d0e-8f4b-4d7e-9a21-0b5c7e9f1a23, 580.95.05, 8192, 1, 8191, 0x2B8510DE, 12.0\nNo devices were found\n";
        let (g, bad) = parse(text, true);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].name, "Weird, Name GPU");
        assert_eq!(g[0].compute_cap, Some((12, 0)));
        assert_eq!(bad, vec!["No devices were found".to_owned()]);
    }

    proptest! {
        #[test]
        fn never_panics(s in "\\PC{0,200}") {
            let _ = parse(&s, true);
            let _ = parse(&s, false);
        }
    }
}
