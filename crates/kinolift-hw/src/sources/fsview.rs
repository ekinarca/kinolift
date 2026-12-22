//! A read-only view of a filesystem subtree, so the Linux sysfs/procfs
//! parser runs against the live system, a recorded directory tree under any
//! root, or an in-memory tree fixture.
//!
//! # Tree fixtures
//!
//! Real sysfs paths contain `:` (`0000:01:00.0`), which Windows checkouts
//! cannot hold. Fixtures are therefore stored as `.tree` text files: a
//! recording of exactly the directory listings and files the parser read.
//! On Unix the tests materialise them into real directories and parse those
//! through [`RealFs`] (so the root-path code path is the one under test); on
//! Windows they are parsed from memory. [`record_tree`] produces a fixture
//! from a live machine (`cargo run --example record_sysfs`).
//!
//! Format (UTF-8, `#` comments):
//!
//! ```text
//! @dir sys/bus/pci/devices
//! 0000:00:02.0
//! 0000:01:00.0
//! @file sys/bus/pci/devices/0000:01:00.0/class
//! 0x030000
//! @access dev/kfd rw
//! ```
//!
//! File content runs to the next line starting with `@`; content lines that
//! themselves start with `@` are written as `@@...`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io;
use std::path::{Path, PathBuf};

/// Read-only access to a filesystem subtree. Paths are relative and use `/`.
pub trait FsView {
    /// Read a whole file as UTF-8 (lossy).
    ///
    /// # Errors
    ///
    /// The I/O error, `NotFound` for a missing file.
    fn read_to_string(&self, rel: &str) -> io::Result<String>;
    /// Names in a directory, sorted.
    ///
    /// # Errors
    ///
    /// The I/O error, `NotFound` for a missing directory.
    fn list_dir(&self, rel: &str) -> io::Result<Vec<String>>;
    /// Whether the path exists.
    fn exists(&self, rel: &str) -> bool;
    /// Whether this user may open the path for reading and writing
    /// (`access(R_OK | W_OK)`); `None` when it cannot be told.
    fn rw_access(&self, rel: &str) -> Option<bool>;
}

/// The real filesystem under `root` (`/` on a live system).
#[derive(Debug, Clone)]
pub struct RealFs {
    root: PathBuf,
}

impl RealFs {
    /// A view rooted at `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn path(&self, rel: &str) -> PathBuf {
        let mut p = self.root.clone();
        for part in rel.split('/').filter(|s| !s.is_empty() && *s != "..") {
            p.push(part);
        }
        p
    }
}

/// Files under sysfs report a page-sized length; anything far larger is not
/// one of the attributes we parse, so reads are capped to stay bounded.
const MAX_FILE_BYTES: u64 = 256 * 1024;

impl FsView for RealFs {
    fn read_to_string(&self, rel: &str) -> io::Result<String> {
        use std::io::Read as _;
        let f = std::fs::File::open(self.path(rel))?;
        let mut buf = Vec::new();
        f.take(MAX_FILE_BYTES).read_to_end(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    fn list_dir(&self, rel: &str) -> io::Result<Vec<String>> {
        let mut names: Vec<String> = std::fs::read_dir(self.path(rel))?
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        Ok(names)
    }

    fn exists(&self, rel: &str) -> bool {
        self.path(rel).exists()
    }

    fn rw_access(&self, rel: &str) -> Option<bool> {
        let p = self.path(rel);
        if !p.exists() {
            return None;
        }
        access_rw(&p)
    }
}

#[cfg(unix)]
#[allow(
    unsafe_code,
    reason = "access(2) has no safe wrapper in std; the call only reads a C string"
)]
fn access_rw(p: &Path) -> Option<bool> {
    use std::os::unix::ffi::OsStrExt as _;
    let c = std::ffi::CString::new(p.as_os_str().as_bytes()).ok()?;
    // SAFETY: `c` is a valid NUL-terminated path that outlives the call;
    // access(2) only reads it and has no other side effects.
    let rc = unsafe { libc::access(c.as_ptr(), libc::R_OK | libc::W_OK) };
    Some(rc == 0)
}

#[cfg(not(unix))]
fn access_rw(_p: &Path) -> Option<bool> {
    None
}

/// Make a materialised access marker writable or read-only, so `access(2)`
/// reproduces the recorded answer (except for root, who may write anyway).
#[cfg(unix)]
fn set_rw(p: &Path, rw: bool) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(
        p,
        std::fs::Permissions::from_mode(if rw { 0o644 } else { 0o444 }),
    )
}

#[cfg(not(unix))]
fn set_rw(p: &Path, rw: bool) -> io::Result<()> {
    let mut perm = std::fs::metadata(p)?.permissions();
    perm.set_readonly(!rw);
    std::fs::set_permissions(p, perm)
}

/// An in-memory tree (parsed from a `.tree` fixture or recorded live).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TreeFs {
    files: BTreeMap<String, String>,
    dirs: BTreeMap<String, Vec<String>>,
    access: BTreeMap<String, bool>,
}

/// Why a `.tree` fixture could not be parsed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TreeParseError {
    /// A directive was not understood.
    #[error("line {line}: unknown directive {text:?}")]
    UnknownDirective {
        /// 1-based line.
        line: usize,
        /// The line.
        text: String,
    },
    /// Content appeared before any `@file` or `@dir`.
    #[error("line {0}: content outside a block")]
    Orphan(usize),
}

fn norm(rel: &str) -> String {
    rel.split('/')
        .filter(|s| !s.is_empty() && *s != ".")
        .collect::<Vec<_>>()
        .join("/")
}

impl TreeFs {
    /// Parse a `.tree` fixture.
    ///
    /// # Errors
    ///
    /// Unknown `@` directives and content before the first block.
    pub fn parse(text: &str) -> Result<Self, TreeParseError> {
        enum Block {
            None,
            Dir(String),
            File(String, Vec<String>),
        }
        let mut t = Self::default();
        let mut block = Block::None;
        let flush = |t: &mut Self, b: Block| match b {
            Block::File(p, lines) => {
                let mut s = lines.join("\n");
                if !lines.is_empty() {
                    s.push('\n');
                }
                t.files.insert(p, s);
            }
            Block::Dir(_) | Block::None => {}
        };
        for (i, raw) in text.lines().enumerate() {
            let line_no = i + 1;
            if raw.starts_with("@@") {
                match &mut block {
                    Block::File(_, lines) => lines.push(raw[1..].to_owned()),
                    _ => return Err(TreeParseError::Orphan(line_no)),
                }
                continue;
            }
            if let Some(rest) = raw.strip_prefix('@') {
                flush(&mut t, std::mem::replace(&mut block, Block::None));
                let (kw, arg) = rest.split_once(' ').unwrap_or((rest, ""));
                match kw {
                    "dir" => {
                        let p = norm(arg);
                        t.dirs.entry(p.clone()).or_default();
                        block = Block::Dir(p);
                    }
                    "file" => block = Block::File(norm(arg), Vec::new()),
                    "access" => {
                        let (p, mode) = arg.rsplit_once(' ').unwrap_or((arg, ""));
                        t.access.insert(norm(p), mode.trim() == "rw");
                    }
                    _ => {
                        return Err(TreeParseError::UnknownDirective {
                            line: line_no,
                            text: raw.to_owned(),
                        });
                    }
                }
                continue;
            }
            match &mut block {
                Block::File(_, lines) => lines.push(raw.to_owned()),
                Block::Dir(p) => {
                    let name = raw.trim();
                    if !name.is_empty() && !name.starts_with('#') {
                        t.dirs.entry(p.clone()).or_default().push(name.to_owned());
                    }
                }
                Block::None => {
                    if !(raw.trim().is_empty() || raw.starts_with('#')) {
                        return Err(TreeParseError::Orphan(line_no));
                    }
                }
            }
        }
        flush(&mut t, block);
        for v in t.dirs.values_mut() {
            v.sort();
            v.dedup();
        }
        Ok(t)
    }

    /// Serialise to the `.tree` format.
    pub fn to_text(&self) -> String {
        let mut out = String::from("# kinolift-hw sysfs tree v1\n");
        for (p, names) in &self.dirs {
            let _ = writeln!(out, "@dir {p}");
            for n in names {
                let _ = writeln!(out, "{n}");
            }
        }
        for (p, content) in &self.files {
            let _ = writeln!(out, "@file {p}");
            for l in content.lines() {
                if l.starts_with('@') {
                    out.push('@');
                }
                let _ = writeln!(out, "{l}");
            }
        }
        for (p, rw) in &self.access {
            let _ = writeln!(out, "@access {p} {}", if *rw { "rw" } else { "denied" });
        }
        out
    }

    /// Write the tree under `dir` as real files and directories (Unix
    /// fixtures; existing files are overwritten, nothing is deleted).
    /// Access markers become empty files.
    ///
    /// Files are rewritten in place, so a reader of `dir` can see a
    /// truncated file while this runs. To share a tree between concurrent
    /// readers, materialise it into a fresh directory and `rename` that into
    /// place once, as the integration tests do.
    ///
    /// Trees may come from bug reports, so every path is checked before
    /// anything is written: a `..` component, a directory entry that is not
    /// a single name, or anything else that would land outside `dir` is
    /// refused.
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::InvalidInput`] for a path that would escape `dir`;
    /// any I/O error, including names the host filesystem cannot hold.
    pub fn materialize(&self, dir: &Path) -> io::Result<()> {
        self.check_contained()?;
        for (p, names) in &self.dirs {
            let d = dir.join(p);
            std::fs::create_dir_all(&d)?;
            for n in names {
                let child = d.join(n);
                let rel = if p.is_empty() {
                    n.clone()
                } else {
                    format!("{p}/{n}")
                };
                let is_file = self.files.contains_key(&rel) || self.access.contains_key(&rel);
                if !is_file {
                    std::fs::create_dir_all(child)?;
                }
            }
        }
        for (p, content) in &self.files {
            let f = dir.join(p);
            if let Some(parent) = f.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(f, content)?;
        }
        for (p, rw) in &self.access {
            let f = dir.join(p);
            if let Some(parent) = f.parent() {
                std::fs::create_dir_all(parent)?;
            }
            if !f.exists() {
                std::fs::write(&f, "")?;
            }
            set_rw(&f, *rw)?;
        }
        Ok(())
    }
}

impl TreeFs {
    /// A copy to share. Identifiers that single out the machine are
    /// replaced, each by one placeholder throughout the tree, so the copy
    /// parses and replays like the original:
    ///
    /// - every UUID in a file (NVIDIA's `GPU UUID`) becomes
    ///   `00000000-0000-0000-0000-00000000000N`, numbered from 1 per
    ///   distinct UUID in path order; the all-zero UUID, which drivers
    ///   report for none, stays;
    /// - the values of AMD's KFD `unique_id` (a per-chip serial number) and
    ///   `hive_id` (shared by the GPUs of one XGMI hive) become 1, 2, ... per
    ///   distinct value of each key; 0, for none, stays;
    /// - the `(user@host)` build tag on NVIDIA's `NVRM version` line, which
    ///   names the account and machine that compiled a locally built kernel
    ///   module, becomes `(<user>@<host>)`.
    ///
    /// Placeholders mean nothing outside the tree. Paths and listings are
    /// kept as they are: PCI addresses organise the tree, and they name a
    /// slot, not a machine.
    #[must_use]
    pub fn redacted(&self) -> Self {
        let mut placeholders = Placeholders::default();
        Self {
            files: self
                .files
                .iter()
                .map(|(path, text)| (path.clone(), placeholders.file(text)))
                .collect(),
            dirs: self.dirs.clone(),
            access: self.access.clone(),
        }
    }

    /// Every recorded path is relative and made of plain names only.
    fn check_contained(&self) -> io::Result<()> {
        use std::path::Component;
        let plain = |rel: &str| {
            !rel.is_empty()
                && Path::new(rel)
                    .components()
                    .all(|c| matches!(c, Component::Normal(_)))
        };
        let single = |name: &str| plain(name) && Path::new(name).components().count() == 1;
        let bad = self
            .dirs
            .iter()
            .flat_map(|(p, names)| {
                let dir_ok = p.is_empty() || plain(p);
                (!dir_ok)
                    .then(|| p.clone())
                    .into_iter()
                    .chain(names.iter().filter(|n| !single(n)).cloned())
            })
            .chain(self.files.keys().filter(|p| !plain(p)).cloned())
            .chain(self.access.keys().filter(|p| !plain(p)).cloned())
            .next();
        match bad {
            Some(p) => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("tree path {p:?} would leave the target directory"),
            )),
            None => Ok(()),
        }
    }
}

/// The placeholders [`TreeFs::redacted`] has handed out, so that each
/// identifier keeps one.
#[derive(Debug, Default)]
struct Placeholders {
    /// UUID (lowercase) → its number.
    uuids: BTreeMap<String, usize>,
    /// KFD key → value → its number.
    kfd: BTreeMap<&'static str, BTreeMap<String, usize>>,
}

impl Placeholders {
    fn file(&mut self, text: &str) -> String {
        self.uuids_in(text)
            .split_inclusive('\n')
            .map(|line| self.line(line))
            .collect()
    }

    /// `text` with every UUID but the all-zero one replaced.
    fn uuids_in(&mut self, text: &str) -> String {
        let b = text.as_bytes();
        let mut out = String::with_capacity(text.len());
        let (mut i, mut copied) = (0, 0);
        while i < b.len() {
            let starts_token = i == 0 || !b[i - 1].is_ascii_alphanumeric();
            let found = starts_token
                .then(|| crate::redact::uuid_at(b, i))
                .flatten()
                .filter(|n| b.get(i + n).is_none_or(|c| !c.is_ascii_alphanumeric()));
            let Some(n) = found else {
                i += 1;
                continue;
            };
            // A UUID is ASCII, so `i` and `i + n` are character boundaries.
            let uuid = &text[i..i + n];
            if uuid.bytes().any(|c| c != b'0' && c != b'-') {
                let next = self.uuids.len() + 1;
                let number = *self.uuids.entry(uuid.to_ascii_lowercase()).or_insert(next);
                out.push_str(&text[copied..i]);
                let _ = write!(out, "00000000-0000-0000-0000-{number:012}");
                copied = i + n;
            }
            i += n;
        }
        out.push_str(&text[copied..]);
        out
    }

    fn line(&mut self, line: &str) -> String {
        let mut tokens = line.split_whitespace();
        if let (Some(key), Some(value), None) = (tokens.next(), tokens.next(), tokens.next())
            && let Some(key) = ["unique_id", "hive_id"].into_iter().find(|k| *k == key)
            && value != "0"
        {
            let values = self.kfd.entry(key).or_default();
            let next = values.len() + 1;
            let number = *values.entry(value.to_owned()).or_insert(next);
            // The line is the key, then the value: replace the value after
            // the key, whatever it is made of.
            let after_key = line.find(key).map_or(0, |at| at + key.len());
            let (head, tail) = line.split_at(after_key);
            return format!("{head}{}", tail.replacen(value, &number.to_string(), 1));
        }
        if line.contains("NVRM version") {
            return without_build_tag(line);
        }
        line.to_owned()
    }
}

/// `line` with every `(user@host)` tag replaced by `(<user>@<host>)`.
fn without_build_tag(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(open) = rest.find('(') {
        let inner = &rest[open + 1..];
        match inner.find(')') {
            Some(close)
                if inner[..close].contains('@')
                    && !inner[..close].contains(char::is_whitespace) =>
            {
                out.push_str(&rest[..open]);
                out.push_str("(<user>@<host>)");
                rest = &inner[close + 1..];
            }
            _ => {
                out.push_str(&rest[..=open]);
                rest = inner;
            }
        }
    }
    out.push_str(rest);
    out
}

impl FsView for TreeFs {
    fn read_to_string(&self, rel: &str) -> io::Result<String> {
        self.files
            .get(&norm(rel))
            .cloned()
            .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))
    }

    fn list_dir(&self, rel: &str) -> io::Result<Vec<String>> {
        self.dirs
            .get(&norm(rel))
            .cloned()
            .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))
    }

    fn exists(&self, rel: &str) -> bool {
        let k = norm(rel);
        self.files.contains_key(&k) || self.dirs.contains_key(&k) || self.access.contains_key(&k)
    }

    fn rw_access(&self, rel: &str) -> Option<bool> {
        self.access.get(&norm(rel)).copied()
    }
}

/// Wraps a view and records everything read through it.
#[derive(Debug)]
pub struct Recorder<F: FsView> {
    inner: F,
    tree: RefCell<TreeFs>,
}

impl<F: FsView> Recorder<F> {
    /// Record reads through `inner`.
    pub fn new(inner: F) -> Self {
        Self {
            inner,
            tree: RefCell::new(TreeFs::default()),
        }
    }

    /// The recording so far.
    pub fn into_tree(self) -> TreeFs {
        self.tree.into_inner()
    }
}

impl<F: FsView> FsView for Recorder<F> {
    fn read_to_string(&self, rel: &str) -> io::Result<String> {
        let r = self.inner.read_to_string(rel);
        if let Ok(s) = &r {
            self.tree.borrow_mut().files.insert(norm(rel), s.clone());
        }
        r
    }

    fn list_dir(&self, rel: &str) -> io::Result<Vec<String>> {
        let r = self.inner.list_dir(rel);
        if let Ok(v) = &r {
            self.tree.borrow_mut().dirs.insert(norm(rel), v.clone());
        }
        r
    }

    fn exists(&self, rel: &str) -> bool {
        let e = self.inner.exists(rel);
        if e {
            // Keep the parent listing truthful for materialisation.
            let k = norm(rel);
            let mut t = self.tree.borrow_mut();
            if !t.files.contains_key(&k) && !t.dirs.contains_key(&k) {
                t.dirs.entry(k).or_default();
            }
        }
        e
    }

    fn rw_access(&self, rel: &str) -> Option<bool> {
        let a = self.inner.rw_access(rel);
        if let Some(v) = a {
            let mut t = self.tree.borrow_mut();
            let k = norm(rel);
            t.dirs.remove(&k);
            t.access.insert(k, v);
        }
        a
    }
}

/// Record the files the sysfs parser reads under `root` as a `.tree`
/// fixture (see the module docs). Run it on a Linux machine with
/// `cargo run -p kinolift-hw --example record_sysfs > machine.tree`.
///
/// The recording holds the machine's identifiers as they were read (GPU
/// UUIDs, for one); [`TreeFs::redacted`] makes a copy to share.
pub fn record_tree(root: &Path) -> TreeFs {
    let rec = Recorder::new(RealFs::new(root));
    let _ = super::sysfs::read_sysfs(&rec);
    rec.into_tree()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "# sample\n@dir sys/bus/pci/devices\n0000:01:00.0\n0000:00:00.0\n@file sys/bus/pci/devices/0000:01:00.0/class\n0x030000\n@file weird\n@@starts with at\nplain\n@access dev/kfd rw\n";

    #[test]
    fn parse_and_read() {
        let t = TreeFs::parse(SAMPLE).unwrap();
        assert_eq!(
            t.list_dir("sys/bus/pci/devices").unwrap(),
            vec!["0000:00:00.0", "0000:01:00.0"]
        );
        assert_eq!(
            t.read_to_string("/sys/bus/pci/devices/0000:01:00.0/class")
                .unwrap(),
            "0x030000\n"
        );
        assert_eq!(
            t.read_to_string("weird").unwrap(),
            "@starts with at\nplain\n"
        );
        assert_eq!(t.rw_access("dev/kfd"), Some(true));
        assert!(t.exists("dev/kfd"));
        assert!(t.read_to_string("nope").is_err());
    }

    #[test]
    fn text_roundtrip() {
        let t = TreeFs::parse(SAMPLE).unwrap();
        let again = TreeFs::parse(&t.to_text()).unwrap();
        assert_eq!(t, again);
    }

    #[test]
    fn rejects_garbage() {
        assert!(matches!(
            TreeFs::parse("@frobnicate x"),
            Err(TreeParseError::UnknownDirective { line: 1, .. })
        ));
        assert_eq!(TreeFs::parse("content"), Err(TreeParseError::Orphan(1)));
    }

    /// A recording with every identifier the parser's files can hold.
    const IDENTIFIED: &str = "\
@dir sys/class/kfd/kfd/topology/nodes
0
1
2
@dir proc/driver/nvidia/gpus
0000:01:00.0
0000:02:00.0
@file proc/driver/nvidia/gpus/0000:01:00.0/information
Model: \t\t NVIDIA GeForce RTX 4090
GPU UUID: \t GPU-6c3a1d0e-8f4b-4d7e-9a21-0b5c7e9f1a23
Bus Location: \t 0000:01:00.0
@file proc/driver/nvidia/gpus/0000:02:00.0/information
Model: \t\t NVIDIA GeForce RTX 4090
GPU UUID: \t GPU-D4E5F6A7-1B2C-4D3E-8F90-A1B2C3D4E5F6
Bus Location: \t 0000:02:00.0
@file proc/driver/nvidia/version
NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.95.05  Release Build  (root@gpu-lab-03)  Thu Sep 18 20:41:01 UTC 2025
GCC version:  gcc version 13.3.0 (Ubuntu 13.3.0-6ubuntu2~24.04)
@file sys/class/kfd/kfd/topology/nodes/0/properties
cpu_cores_count 16
unique_id 0
hive_id 0
@file sys/class/kfd/kfd/topology/nodes/1/properties
simd_count 192
gfx_target_version 110000
unique_id 9876543210123456789
hive_id 4242424242
location_id 768
@file sys/class/kfd/kfd/topology/nodes/2/properties
simd_count 192
gfx_target_version 110000
unique_id 1234567890123
hive_id 4242424242
location_id 1024
@file weird
no uuid: 00000000-0000-0000-0000-000000000000
";

    #[test]
    fn redacted_trees_hold_no_identifiers() {
        use crate::sources::sysfs::read_sysfs;
        let tree = TreeFs::parse(IDENTIFIED).unwrap();
        let redacted = tree.redacted();
        let text = redacted.to_text().to_ascii_lowercase();
        for id in [
            "6c3a1d0e-8f4b-4d7e-9a21-0b5c7e9f1a23",
            "d4e5f6a7-1b2c-4d3e-8f90-a1b2c3d4e5f6",
            "9876543210123456789",
            "1234567890123",
            "4242424242",
            "gpu-lab-03",
        ] {
            assert!(!text.contains(id), "{id} is left in\n{text}");
        }

        // One placeholder per identifier, numbered in path order.
        let file = |p: &str| redacted.read_to_string(p).unwrap();
        assert!(
            file("proc/driver/nvidia/gpus/0000:01:00.0/information")
                .contains("GPU UUID: \t GPU-00000000-0000-0000-0000-000000000001\n")
        );
        assert!(
            file("proc/driver/nvidia/gpus/0000:02:00.0/information")
                .contains("GPU-00000000-0000-0000-0000-000000000002")
        );
        let node = |n: u32| file(&format!("sys/class/kfd/kfd/topology/nodes/{n}/properties"));
        assert_eq!(node(0), "cpu_cores_count 16\nunique_id 0\nhive_id 0\n");
        assert!(node(1).contains("unique_id 1\nhive_id 1\n"), "{}", node(1));
        assert!(node(2).contains("unique_id 2\nhive_id 1\n"), "{}", node(2));
        assert!(file("proc/driver/nvidia/version").starts_with(
            "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.95.05  Release \
                 Build  (<user>@<host>)  Thu Sep 18"
        ));
        // What is not an identifier stays.
        assert_eq!(file("weird"), tree.read_to_string("weird").unwrap());
        assert_eq!(
            (&redacted.dirs, &redacted.access),
            (&tree.dirs, &tree.access)
        );

        // The parser reads the same machine, apart from the UUIDs.
        let (mut original, _) = read_sysfs(&tree);
        let (mut shared, _) = read_sysfs(&redacted);
        let uuids = |s: &mut crate::observe::SysfsSnapshot| -> Vec<Option<String>> {
            s.nvidia_gpus.iter_mut().map(|g| g.uuid.take()).collect()
        };
        assert_eq!(
            uuids(&mut shared),
            [
                Some("00000000-0000-0000-0000-000000000001".to_owned()),
                Some("00000000-0000-0000-0000-000000000002".to_owned())
            ]
        );
        assert_eq!(uuids(&mut original).len(), 2);
        assert_eq!(original, shared);
        assert_eq!(shared.nvidia_driver_version.as_deref(), Some("580.95.05"));

        // Redacting again changes nothing.
        assert_eq!(redacted.redacted(), redacted);
    }

    #[test]
    fn real_fs_never_escapes_root() {
        let fs = RealFs::new("/nonexistent-root");
        assert_eq!(
            fs.path("../../etc/passwd"),
            PathBuf::from("/nonexistent-root/etc/passwd")
        );
    }

    #[test]
    fn materialize_refuses_paths_that_escape() {
        let target = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target-never-created")
            .join("tree");
        for text in [
            "@file ../escaped\nx\n",
            "@file sys/../../escaped\nx\n",
            "@dir sys\n../escaped\n",
            "@dir sys\na/b\n",
            "@access ../escaped rw\n",
        ] {
            let tree = TreeFs::parse(text).unwrap();
            let e = tree.materialize(&target).unwrap_err();
            assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{text:?}");
        }
        assert!(
            !target.exists(),
            "nothing is written when a path is refused"
        );
    }
}
