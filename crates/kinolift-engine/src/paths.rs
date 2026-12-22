//! Paths as people write them, and whether two paths name one file.
//!
//! `std::fs::canonicalize` returns a Windows path in its verbatim form
//! (`\\?\C:\Videos\film.mkv`). That form opens the same file, but people do
//! not write it, many programs cannot open it, and it never compares equal
//! to the path a user typed or a folder listing gives. Every path Kinolift
//! resolves and then shows, compares or hands on goes through
//! [`canonicalize`], which gives the plain form (`C:\Videos\film.mkv`)
//! whenever that names the same file. These are the rules of the `dunce`
//! crate. Other systems' canonical paths are returned as they are.
//!
//! [`same_file`] tells two names of one file apart from two files:
//! through a link, in another letter case on a disk that ignores case, and
//! as hard links, on Windows too.

use std::io;
use std::path::{Path, PathBuf};

/// `path` with every link resolved, as an absolute path in its plain form
/// (see the module documentation).
///
/// # Errors
///
/// As [`std::fs::canonicalize`]: the path does not exist, or a folder on
/// the way cannot be read.
pub fn canonicalize(path: &Path) -> io::Result<PathBuf> {
    std::fs::canonicalize(path).map(|real| plain(&real))
}

/// A canonical path as people write it: on Windows, the plain form of a
/// verbatim path (`\\?\C:\dir` → `C:\dir`) whenever it names the same file;
/// otherwise the path as it is.
pub fn plain(path: &Path) -> PathBuf {
    #[cfg(windows)]
    if let Some(plain) = path.to_str().and_then(plain_windows_path) {
        return PathBuf::from(plain);
    }
    path.to_path_buf()
}

/// Whether `path` is a Windows verbatim path (`\\?\...`).
pub fn is_verbatim(path: &Path) -> bool {
    path.as_os_str().as_encoded_bytes().starts_with(br"\\?\")
}

/// The plain form of a Windows verbatim drive path (`\\?\C:\dir` →
/// `C:\dir`), or `None` when the plain form would name another file or none:
/// outside verbatim paths Windows treats `.` and `..`, trailing dots and
/// spaces, `/` and device names such as `NUL` or `COM1.txt` specially, and
/// limits a path to 260 characters. Network (`\\?\UNC\`) and volume paths
/// stay verbatim.
pub fn plain_windows_path(path: &str) -> Option<&str> {
    const MAX_PATH: usize = 260;
    let plain = path.strip_prefix(r"\\?\")?;
    let drive = plain.as_bytes();
    let is_drive =
        drive.len() >= 3 && drive[0].is_ascii_alphabetic() && drive[1] == b':' && drive[2] == b'\\';
    if !is_drive || path.encode_utf16().count() > MAX_PATH {
        return None;
    }
    let names: Vec<&str> = plain[3..].split('\\').collect();
    let last = names.len() - 1;
    let all_plain = names.iter().enumerate().all(|(i, name)| {
        // An empty name is only the end of a path with a trailing separator.
        if name.is_empty() {
            return i == last;
        }
        let bad_char = name.bytes().any(|c| {
            matches!(
                c,
                0..=31 | b'<' | b'>' | b':' | b'"' | b'/' | b'|' | b'?' | b'*'
            )
        });
        !bad_char && !name.ends_with(['.', ' ']) && !is_device_name(name)
    });
    all_plain.then_some(plain)
}

/// A name Windows reserves for a device in every directory, with or without
/// an extension (`CON`, `nul.txt`, `COM1`, `LPT²`): the list in Microsoft's
/// "Naming Files, Paths, and Namespaces", and the console names.
fn is_device_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim_end_matches(' ');
    let stem = stem.to_ascii_uppercase();
    if matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) {
        return true;
    }
    // COM0 to COM9 and LPT0 to LPT9; Windows also reads the superscript digits as port numbers.
    let Some(port) = stem
        .strip_prefix("COM")
        .or_else(|| stem.strip_prefix("LPT"))
    else {
        return false;
    };
    let mut digits = port.chars();
    matches!(
        (digits.next(), digits.next()),
        (Some('0'..='9' | '\u{b9}' | '\u{b2}' | '\u{b3}'), None)
    )
}

/// Whether `a` and `b` name one existing file: equal paths, or two names of
/// it (a link, another letter case on a disk that ignores case, a hard
/// link). Paths that cannot be opened are the same only when equal.
pub fn same_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((file_id(a), file_id(b)), (Some(a), Some(b)) if a == b)
}

/// The identity of the file at `path`: its device and inode.
#[cfg(unix)]
fn file_id(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.dev(), meta.ino()))
}

/// The identity of the file at `path`: the serial number of its volume and
/// its file index, which hard links share (std keeps both behind an
/// unstable feature). The file is opened for no access at all, sharing
/// everything, so a file another program has open is still identified;
/// folders need `FILE_FLAG_BACKUP_SEMANTICS` to be opened.
#[cfg(windows)]
#[allow(
    unsafe_code,
    reason = "GetFileInformationByHandle is a system call std does not wrap"
)]
fn file_id(path: &Path) -> Option<(u32, u64)> {
    use std::os::windows::fs::OpenOptionsExt as _;
    use std::os::windows::io::AsRawHandle as _;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, FILE_FLAG_BACKUP_SEMANTICS, GetFileInformationByHandle,
    };
    let file = std::fs::OpenOptions::new()
        .access_mode(0)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(path)
        .ok()?;
    let mut info = std::mem::MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::zeroed();
    // SAFETY: the handle is open for the duration of the call, and `info`
    // is a writable structure of the type the call fills in.
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), info.as_mut_ptr()) };
    if ok == 0 {
        return None;
    }
    // SAFETY: the call succeeded, so it filled in the structure (which
    // was zeroed before, so every field is initialised either way).
    let info = unsafe { info.assume_init() };
    let index = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
    Some((info.dwVolumeSerialNumber, index))
}

/// No file identity is known: only equal paths are one file.
#[cfg(not(any(unix, windows)))]
fn file_id(_: &Path) -> Option<()> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_verbatim_paths_are_made_plain_only_when_that_names_the_same_file() {
        for (verbatim, plain) in [
            (
                r"\\?\C:\Program Files\Kinolift",
                Some(r"C:\Program Files\Kinolift"),
            ),
            (
                r"\\?\c:\Users\me\.cargo\bin\",
                Some(r"c:\Users\me\.cargo\bin\"),
            ),
            (r"\\?\D:\", Some(r"D:\")),
            (r"\\?\C:\a\COM10\x.y", Some(r"C:\a\COM10\x.y")),
            (r"\\?\C:\a\.hidden", Some(r"C:\a\.hidden")),
            // Already plain, or not a drive path.
            (r"C:\Program Files", None),
            (r"\\?\UNC\server\share\dir", None),
            (
                r"\\?\Volume{0b1c2d3e-0000-0000-0000-100000000000}\dir",
                None,
            ),
            (r"\\?\C:", None),
            // Names Windows reads differently outside a verbatim path.
            (r"\\?\C:\a\NUL", None),
            (r"\\?\C:\a\com1.txt", None),
            (r"\\?\C:\a\COM0", None),
            (r"\\?\C:\a\conin$", None),
            (r"\\?\C:\a\nul .txt", None),
            (r"\\?\C:\a\Aux .log\b", None),
            ("\\\\?\\C:\\a\\lpt\u{b9}", None),
            ("\\\\?\\C:\\a\\COM\u{b2}.txt", None),
            (r"\\?\C:\a\trailing.", None),
            (r"\\?\C:\a\trailing ", None),
            (r"\\?\C:\a\..\b", None),
            (r"\\?\C:\a\.\b", None),
            (r"\\?\C:\a\\b", None),
            (r"\\?\C:\a/b", None),
            (r"\\?\C:\a\b:stream", None),
            (r"\\?\C:\a\what?", None),
        ] {
            assert_eq!(plain_windows_path(verbatim), plain, "{verbatim}");
        }
        // Too long for a plain path.
        let long = format!(r"\\?\C:\{}", "d\\".repeat(130));
        assert_eq!(plain_windows_path(&long), None);
        assert!(is_verbatim(Path::new(r"\\?\C:\x")));
        assert!(!is_verbatim(Path::new(r"C:\x")));
    }

    #[test]
    fn canonical_paths_are_plain_and_name_the_same_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a.mkv");
        std::fs::write(&file, b"x").unwrap();
        let real = canonicalize(&file).unwrap();
        assert!(!is_verbatim(&real), "{real:?}");
        assert!(real.is_absolute());
        assert_eq!(std::fs::read(&real).unwrap(), b"x");
        assert_eq!(
            canonicalize(&dir.path().join("sub").join("..").join("a.mkv")).ok(),
            // Windows resolves `..` before it looks for `sub`; Unix needs `sub`.
            cfg!(windows).then(|| real.clone())
        );
        assert_eq!(plain(&std::fs::canonicalize(&file).unwrap()), real);
    }

    #[test]
    fn hard_links_and_links_are_one_file_and_copies_are_not() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.mkv");
        std::fs::write(&a, b"x").unwrap();
        assert!(same_file(&a, &a));
        assert!(same_file(&a, &canonicalize(&a).unwrap()));
        let hard = dir.path().join("hard.mkv");
        std::fs::hard_link(&a, &hard).unwrap();
        assert!(same_file(&a, &hard), "a hard link is the same file");
        let copy = dir.path().join("copy.mkv");
        std::fs::copy(&a, &copy).unwrap();
        assert!(!same_file(&a, &copy), "a copy is another file");
        assert!(!same_file(&a, &dir.path().join("missing.mkv")));
        assert!(same_file(dir.path(), &dir.path().join(".")), "folders too");
        // A file another program holds open is still identified.
        let _open = std::fs::File::open(&a).unwrap();
        assert!(same_file(&hard, &a));
        #[cfg(unix)]
        {
            let link = dir.path().join("link.mkv");
            std::os::unix::fs::symlink(&a, &link).unwrap();
            assert!(same_file(&a, &link), "a symbolic link names the file");
        }
    }
}
