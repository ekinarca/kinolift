//! Record the sysfs/procfs files the Linux probe reads as a `.tree`
//! fixture, for bug reports and new test machines.
//!
//! ```text
//! cargo run -p kinolift-hw --example record_sysfs -- [--keep-identifiers] [ROOT] > my_machine.sysfs.tree
//! ```
//!
//! `ROOT` defaults to `/`. Only the files the parser actually reads are
//! recorded (PCI display functions, amdgpu memory counters, KFD topology,
//! NVIDIA's procfs entries and the loaded GPU modules), so the output holds
//! no unrelated system data.
//!
//! Identifiers that single out the machine are replaced by placeholders
//! that keep the tree consistent (`TreeFs::redacted`): GPU UUIDs, AMD's
//! per-chip `unique_id` and `hive_id`, and the user and host name in the
//! version of a locally built NVIDIA kernel module. PCI addresses are kept.
//! `--keep-identifiers` records everything as it is read, for use on this
//! machine only. Review the output before sharing it.

use kinolift_hw::sources::fsview::record_tree;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: record_sysfs [--keep-identifiers] [ROOT]";

fn main() -> ExitCode {
    let mut keep_identifiers = false;
    let mut root: Option<PathBuf> = None;
    for arg in std::env::args_os().skip(1) {
        match arg.to_str() {
            Some("--keep-identifiers") => keep_identifiers = true,
            Some("-h" | "--help") => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            Some(flag) if flag.starts_with('-') => {
                eprintln!("unknown option {flag}\n{USAGE}");
                return ExitCode::from(2);
            }
            _ if root.is_none() => root = Some(PathBuf::from(arg)),
            _ => {
                eprintln!("one ROOT at most\n{USAGE}");
                return ExitCode::from(2);
            }
        }
    }
    let tree = record_tree(&root.unwrap_or_else(|| PathBuf::from("/")));
    let tree = if keep_identifiers {
        tree
    } else {
        tree.redacted()
    };
    print!("{}", tree.to_text());
    ExitCode::SUCCESS
}
