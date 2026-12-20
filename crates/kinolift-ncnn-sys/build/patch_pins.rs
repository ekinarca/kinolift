//! Kinolift's ncnn patches: the markers that show each one was applied, their pins, and the
//! install's record of which revisions it was built from.
//!
//! `tools/ncnn/patches/SHA256SUMS` pins every patch by SHA-256, one line per patch in the order
//! they are applied, in `sha256sum`'s format (`<sha256>  <file>`, so `sha256sum -c SHA256SUMS`
//! checks the files too). It is the only list: `tools/ncnn/build.sh` and `build.ps1` read it,
//! refuse patch files that do not match it, and record the hashes in the install's stamp
//! (`kinolift-ncnn-build.txt`), build.sh on a `patches=<sha256>,<sha256>,…` line and build.ps1 as
//! the `patches=` field of its `fingerprint=` line. `build.rs` compares that record with the
//! pins, so an install built from other revisions of the patches (an old install, a CI cache
//! restored from before a patch changed) is refused. The header markers only show that some
//! revision of each patch was applied.
//!
//! Pure functions, shared by `build.rs` (which reads the files) and the crate's unit tests
//! (`src/lib.rs` includes this file under `cfg(test)`).

use std::fmt;

/// A Kinolift patch and the marker it defines in the installed headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Marker {
    /// The macro the patch defines to `1`.
    pub define: &'static str,
    /// The installed header (under `include/ncnn`) that defines it.
    pub header: &'static str,
    /// The patch file's name without `.patch`.
    pub patch: &'static str,
}

/// Kinolift's ncnn patches in the order they are applied, each with its marker. `SHA256SUMS`
/// lists exactly these (a unit test checks it). The shim uses what they add, and
/// `kinolift-ncnn` relies on their behaviour (allocation failures reported, no driver fallback).
pub const MARKERS: &[Marker] = &[
    Marker {
        define: "KINOLIFT_NCNN_PATCH_0001",
        header: "option.h",
        patch: "0001-vulkan-pending-dispatch-threshold",
    },
    Marker {
        define: "KINOLIFT_NCNN_PATCH_0002",
        header: "allocator.h",
        patch: "0002-vulkan-report-allocation-failures",
    },
    Marker {
        define: "KINOLIFT_NCNN_PATCH_0003",
        header: "gpu.h",
        patch: "0003-simplevk-strict-driver-loading",
    },
    Marker {
        define: "KINOLIFT_NCNN_PATCH_0004",
        header: "platform.h",
        patch: "0004-log-sink",
    },
];

/// One line of `SHA256SUMS`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pin {
    /// The patch's SHA-256, 64 lowercase hex digits.
    pub sha256: String,
    /// The patch's file name in `tools/ncnn/patches`.
    pub name: String,
}

/// Why `SHA256SUMS` could not be read as a list of pins. Every variant is a build error.
#[derive(Debug, PartialEq, Eq)]
pub enum SumsError {
    /// A line that is not `<sha256>  <name>.patch` (`line` counts from 1).
    Malformed {
        /// The line number.
        line: usize,
        /// The line, without its line end.
        text: String,
    },
    /// A patch listed twice.
    Duplicate(String),
    /// No patch at all.
    Empty,
}

impl fmt::Display for SumsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed { line, text } => write!(
                f,
                "line {line} is not '<sha256>  <name>.patch' (lowercase hex, two spaces): {text:?}"
            ),
            Self::Duplicate(name) => write!(f, "{name} is listed twice"),
            Self::Empty => f.write_str("it lists no patches"),
        }
    }
}

/// The pins in `SHA256SUMS`, in the order the patches are applied. Blank lines, CR line ends and
/// a UTF-8 byte order mark are tolerated (an editor may add them), as by `build.sh` and
/// `build.ps1`; anything else that is not a pin is an error.
pub fn parse_sums(text: &str) -> Result<Vec<Pin>, SumsError> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut pins: Vec<Pin> = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.is_empty() {
            continue;
        }
        let pin = parse_pin(line).ok_or_else(|| SumsError::Malformed {
            line: index + 1,
            text: line.to_owned(),
        })?;
        if pins.iter().any(|p| p.name == pin.name) {
            return Err(SumsError::Duplicate(pin.name));
        }
        pins.push(pin);
    }
    if pins.is_empty() {
        return Err(SumsError::Empty);
    }
    Ok(pins)
}

/// One `<sha256>  <name>.patch` line (` *` before the name, `sha256sum -b`'s binary mark, is
/// accepted too). Names are plain file names: ASCII letters, digits, `.`, `_` and `-`.
fn parse_pin(line: &str) -> Option<Pin> {
    let (sha256, rest) = line.split_at_checked(64)?;
    if !sha256
        .bytes()
        .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return None;
    }
    let name = rest
        .strip_prefix("  ")
        .or_else(|| rest.strip_prefix(" *"))?;
    let stem = name.strip_suffix(".patch")?;
    let plain = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-');
    if stem.is_empty() || !name.bytes().all(plain) {
        return None;
    }
    Some(Pin {
        sha256: sha256.to_owned(),
        name: name.to_owned(),
    })
}

/// The patch hashes an install's stamp records, in the order they were applied: build.sh's
/// `patches=` line, or the `patches=` field of build.ps1's `fingerprint=` line (written with a
/// byte order mark by Windows PowerShell 5.1). `None` if the stamp records none.
pub fn stamp_patches(stamp: &str) -> Option<Vec<&str>> {
    let stamp = stamp.strip_prefix('\u{feff}').unwrap_or(stamp);
    stamp.lines().find_map(|line| {
        let line = line.trim();
        let value = line.strip_prefix("patches=").or_else(|| {
            line.strip_prefix("fingerprint=")?
                .split_whitespace()
                .find_map(|field| field.strip_prefix("patches="))
        })?;
        Some(if value.is_empty() {
            Vec::new()
        } else {
            value.split(',').collect()
        })
    })
}

/// Why an install's stamp does not show the pinned patches.
#[derive(Debug, PartialEq, Eq)]
pub enum StampError {
    /// The stamp records no patch hashes.
    NoRecord,
    /// The install was built from other patches; one entry per position that differs.
    Mismatch(Vec<Difference>),
}

/// A position in the series where the install and the pins differ.
#[derive(Debug, PartialEq, Eq)]
pub struct Difference {
    /// The pinned patch there (`None` where the install has more patches than the pins).
    pub pinned: Option<Pin>,
    /// The hash the install records there (`None` where it has fewer patches than the pins).
    pub built: Option<String>,
}

impl fmt::Display for Difference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let short = |sha256: &str| format!("{}…", sha256.get(..12).unwrap_or(sha256));
        match (&self.pinned, &self.built) {
            (Some(pin), Some(built)) => write!(
                f,
                "{}: the install has {}, SHA256SUMS pins {}",
                pin.name,
                short(built),
                short(&pin.sha256)
            ),
            (Some(pin), None) => write!(f, "{}: not in the install", pin.name),
            (None, Some(built)) => {
                write!(f, "a patch {} that SHA256SUMS does not list", short(built))
            }
            (None, None) => f.write_str("no difference"),
        }
    }
}

/// Whether `stamp` records exactly `pins`, in order.
pub fn check_stamp(pins: &[Pin], stamp: &str) -> Result<(), StampError> {
    let built = stamp_patches(stamp).ok_or(StampError::NoRecord)?;
    let differences: Vec<Difference> = (0..pins.len().max(built.len()))
        .filter_map(|i| {
            let pinned = pins.get(i);
            let built = built.get(i).copied();
            (pinned.map(|p| p.sha256.as_str()) != built).then(|| Difference {
                pinned: pinned.cloned(),
                built: built.map(str::to_owned),
            })
        })
        .collect();
    if differences.is_empty() {
        Ok(())
    } else {
        Err(StampError::Mismatch(differences))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const A: &str = "cdba457ea8b9c110ae007c15e231c33c003acbea48640c7f065f4343521356f2";
    const B: &str = "befc1e1efdfc420ff0c9b792d9e9474cf9de770d337f3dc798eb2d9526eff152";
    const OLD_B: &str = "6a16db1f7a0e27d8cf11e3b3bd0747ce166dcda933f810cc056bb8fd058c71d3";

    fn pins() -> Vec<Pin> {
        parse_sums(&format!("{A}  0001-a.patch\n{B}  0002-b.patch\n")).unwrap()
    }

    /// Patch N is the Nth of the series and defines `KINOLIFT_NCNN_PATCH_000N`. (That
    /// `SHA256SUMS` lists exactly these is checked against the real file by `kinolift-ncnn`'s
    /// `tests/patch_pins.rs`, which can hash the patches.)
    #[test]
    fn markers_follow_the_series() {
        assert!(!MARKERS.is_empty());
        for (i, marker) in MARKERS.iter().enumerate() {
            let number = format!("{:04}", i + 1);
            assert_eq!(marker.define, format!("KINOLIFT_NCNN_PATCH_{number}"));
            assert!(
                marker.patch.starts_with(&format!("{number}-")),
                "{marker:?}"
            );
            assert!(
                Path::new(marker.header)
                    .extension()
                    .is_some_and(|e| e == "h"),
                "{marker:?}"
            );
        }
    }

    #[test]
    fn sums_are_read_in_order() {
        let pins = pins();
        assert_eq!(
            pins,
            [
                Pin {
                    sha256: A.into(),
                    name: "0001-a.patch".into()
                },
                Pin {
                    sha256: B.into(),
                    name: "0002-b.patch".into()
                },
            ]
        );
        // What editors and Windows checkouts may add: a byte order mark, CRLF, a blank line,
        // no final line end; and sha256sum -b's binary mark.
        let crlf = format!("\u{feff}{A}  0001-a.patch\r\n\r\n{B} *0002-b.patch");
        assert_eq!(parse_sums(&crlf).unwrap(), pins);
    }

    #[test]
    fn anything_but_a_pin_is_refused() {
        let malformed = |text: String, line: usize| {
            assert!(
                matches!(parse_sums(&text), Err(SumsError::Malformed { line: l, .. }) if l == line),
                "{text:?}: {:?}",
                parse_sums(&text)
            );
        };
        malformed(format!("{}  0001-a.patch", A.to_uppercase()), 1);
        malformed(format!("{A} 0001-a.patch"), 1);
        malformed(format!("{A}  0001-a.diff"), 1);
        malformed(format!("{A}  .patch"), 1);
        malformed(format!("{A}  ../0001-a.patch"), 1);
        malformed(format!("{A}  dir/0001-a.patch"), 1);
        malformed(format!("{A}  0001 a.patch"), 1);
        malformed(format!("{}  0001-a.patch", &A[..63]), 1);
        malformed(format!("{A}0  0001-a.patch"), 1);
        malformed(format!("{A}  0001-a.patch\n# a comment"), 2);
        malformed(format!("{A}  0001-a.patch\n0002-b.patch  {B}"), 2);
        assert_eq!(
            parse_sums(&format!("{A}  0001-a.patch\n{B}  0001-a.patch\n")),
            Err(SumsError::Duplicate("0001-a.patch".into()))
        );
        assert_eq!(parse_sums("\n\n"), Err(SumsError::Empty));
        assert_eq!(parse_sums(""), Err(SumsError::Empty));
    }

    #[test]
    fn both_stamp_formats_are_read() {
        let sh = format!("tag=20261020\nconfig_revision=3\npatches={A},{B}\ntriple=x\nlibs=a\n");
        assert_eq!(stamp_patches(&sh), Some(vec![A, B]));
        let ps1 = format!(
            "\u{feff}fingerprint=tag=20261020 commit=7e36 config=3 patches={A},{B} triple=x86_64-pc-windows-msvc crt=MD generator=Visual Studio 18 2026\r\nlibs=ncnn.lib\r\n"
        );
        assert_eq!(stamp_patches(&ps1), Some(vec![A, B]));
        assert_eq!(stamp_patches("patches=\n"), Some(vec![]));
        assert_eq!(stamp_patches("tag=20261020\ncxx_stdlib=libc++\n"), None);
        assert_eq!(stamp_patches(""), None);
    }

    #[test]
    fn a_stamp_must_record_exactly_the_pins() {
        let pins = pins();
        assert_eq!(check_stamp(&pins, &format!("patches={A},{B}\n")), Ok(()));

        // The review's case: an install built before patch 0002 changed.
        let Err(StampError::Mismatch(d)) = check_stamp(&pins, &format!("patches={A},{OLD_B}\n"))
        else {
            panic!("an old revision was accepted")
        };
        assert_eq!(
            d.iter().map(ToString::to_string).collect::<Vec<_>>(),
            ["0002-b.patch: the install has 6a16db1f7a0e…, SHA256SUMS pins befc1e1efdfc…"]
        );

        let Err(StampError::Mismatch(d)) = check_stamp(&pins, &format!("patches={A}\n")) else {
            panic!("a missing patch was accepted")
        };
        assert_eq!(d[0].to_string(), "0002-b.patch: not in the install");

        let Err(StampError::Mismatch(d)) =
            check_stamp(&pins, &format!("patches={A},{B},{OLD_B}\n"))
        else {
            panic!("an extra patch was accepted")
        };
        assert_eq!(
            d[0].to_string(),
            "a patch 6a16db1f7a0e… that SHA256SUMS does not list"
        );

        // Order is part of the record: the same patches applied the other way round differ.
        let Err(StampError::Mismatch(d)) = check_stamp(&pins, &format!("patches={B},{A}\n")) else {
            panic!("another order was accepted")
        };
        assert_eq!(d.len(), 2);

        assert_eq!(
            check_stamp(&pins, "tag=20261020\n"),
            Err(StampError::NoRecord)
        );
    }
}
