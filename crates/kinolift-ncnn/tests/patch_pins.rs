//! The ncnn patches this crate relies on are the pinned ones. `tools/ncnn/patches/SHA256SUMS` is
//! the only list of them: `tools/ncnn/build.sh` and `build.ps1` build from it, and
//! `kinolift-ncnn-sys/build.rs` refuses an install whose stamp records anything else. These tests
//! check that the list pins every patch file by its real hash, names exactly the patches whose
//! markers `build.rs` looks for, and has no second copy in the scripts that could drift from it.
//! They run without an ncnn install or a GPU (the sys crate has no SHA-256 of its own to hash with).

// The build script's own parser, so what is tested is what build.rs runs.
#[path = "../../kinolift-ncnn-sys/build/patch_pins.rs"]
mod patch_pins;

use sha2::{Digest as _, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

fn ncnn_tools() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/ncnn")
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    bytes
        .iter()
        .flat_map(|b| [DIGITS[usize::from(b >> 4)], DIGITS[usize::from(b & 0xf)]])
        .map(char::from)
        .collect()
}

fn read(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn sha256sums_pins_every_patch_by_its_hash() {
    let dir = ncnn_tools().join("patches");
    let sums = String::from_utf8(read(&dir.join("SHA256SUMS"))).expect("SHA256SUMS is UTF-8");
    let pins = patch_pins::parse_sums(&sums).unwrap_or_else(|e| panic!("SHA256SUMS: {e}"));

    for pin in &pins {
        assert_eq!(
            hex(&Sha256::digest(read(&dir.join(&pin.name)))),
            pin.sha256,
            "tools/ncnn/patches/{} does not match its pin in SHA256SUMS",
            pin.name
        );
    }

    let mut files: Vec<String> = fs::read_dir(&dir)
        .expect("tools/ncnn/patches")
        .map(|entry| entry.expect("directory entry").file_name())
        .filter_map(|name| name.into_string().ok())
        .filter(|name| Path::new(name).extension().is_some_and(|e| e == "patch"))
        .collect();
    files.sort();
    let mut pinned: Vec<String> = pins.iter().map(|p| p.name.clone()).collect();
    pinned.sort();
    assert_eq!(files, pinned, "patch files and SHA256SUMS lines differ");
}

/// `build.rs` checks a marker for every patch, so a new patch needs one in `MARKERS`, in the
/// order of the series.
#[test]
fn sha256sums_lists_exactly_the_marked_patches_in_order() {
    let sums = String::from_utf8(read(&ncnn_tools().join("patches/SHA256SUMS"))).expect("UTF-8");
    let pins = patch_pins::parse_sums(&sums).unwrap_or_else(|e| panic!("SHA256SUMS: {e}"));
    let listed: Vec<&str> = pins
        .iter()
        .map(|p| p.name.strip_suffix(".patch").unwrap_or(&p.name))
        .collect();
    let marked: Vec<&str> = patch_pins::MARKERS.iter().map(|m| m.patch).collect();
    assert_eq!(listed, marked);
}

/// The drift the review found came from pins kept in several places; none may come back.
#[test]
fn the_build_scripts_hold_no_pins_of_their_own() {
    for script in ["build.sh", "build.ps1"] {
        let text = read(&ncnn_tools().join(script));
        let longest_hex_run = text
            .split(|b| !matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            .map(<[u8]>::len)
            .max()
            .unwrap_or(0);
        assert!(
            longest_hex_run < 64,
            "tools/ncnn/{script} holds a SHA-256; the patch pins belong in tools/ncnn/patches/SHA256SUMS"
        );
    }
}
