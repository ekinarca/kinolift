//! Paths from tool arguments.
//!
//! A client names files as text, often relative. Every path is resolved
//! against the folder the server was started in (not whatever the process
//! later considers current), and checked before any work: an input must be
//! an existing file, an output must be a file name in an existing folder.

use kinolift_engine::EngineError;
use std::path::{Component, Path, PathBuf};

fn invalid(code: &'static str, message: String, hint: &str) -> EngineError {
    EngineError::InvalidRequest {
        code,
        message,
        hint: hint.to_string(),
    }
}

/// `text` as a path, relative ones joined to `base`.
///
/// # Errors
///
/// `invalid_path` for an empty path or one with a NUL character.
pub fn resolve(base: &Path, text: &Path) -> Result<PathBuf, EngineError> {
    if text.as_os_str().is_empty() || text.to_string_lossy().contains('\0') {
        return Err(invalid(
            "invalid_path",
            format!("{} is not a file path", text.display()),
            "Give the file's path, absolute or relative to the folder the server runs in.",
        ));
    }
    Ok(if text.is_absolute() {
        text.to_path_buf()
    } else {
        base.join(text)
    })
}

/// An existing file to read, as its canonical path.
///
/// # Errors
///
/// `invalid_path`, `input_not_found` or `input_not_a_file`.
pub fn input(base: &Path, text: &Path) -> Result<PathBuf, EngineError> {
    let path = resolve(base, text)?;
    let canonical = kinolift_engine::paths::canonicalize(&path).map_err(|e| {
        invalid(
            "input_not_found",
            format!("cannot open {}: {e}", path.display()),
            "Check the path: relative paths start from the folder the server runs in, which system_info reports.",
        )
    })?;
    if !canonical.is_file() {
        return Err(invalid(
            "input_not_a_file",
            format!("{} is not a file", canonical.display()),
            "Name a video file, not a folder.",
        ));
    }
    Ok(canonical)
}

/// A file to write: its folder must exist; the result names the file in
/// the folder's canonical path, so that two spellings of one output
/// compare equal.
///
/// # Errors
///
/// `invalid_path`, `output_folder_missing` or `output_is_folder`.
pub fn output(base: &Path, text: &Path) -> Result<PathBuf, EngineError> {
    let path = resolve(base, text)?;
    let name = match path.components().next_back() {
        Some(Component::Normal(name)) => name.to_os_string(),
        _ => {
            return Err(invalid(
                "invalid_path",
                format!("{} does not name a file", path.display()),
                "Give the output's file name, such as film.kinolift.mkv.",
            ));
        }
    };
    let folder = path.parent().unwrap_or(base);
    let folder = kinolift_engine::paths::canonicalize(folder).map_err(|e| {
        invalid(
            "output_folder_missing",
            format!("the folder of {} cannot be opened: {e}", path.display()),
            "Write into a folder that exists.",
        )
    })?;
    let path = folder.join(name);
    if path.is_dir() {
        return Err(invalid(
            "output_is_folder",
            format!("{} is a folder", path.display()),
            "Give a file name inside the folder.",
        ));
    }
    Ok(path)
}

/// Whether `a` and `b` are the same file: equal paths, or two names of one
/// existing file: through a symbolic link, in another case on a disk that
/// ignores case, or a hard link (the engine checks that again when a job
/// starts).
pub fn same_file(a: &Path, b: &Path) -> bool {
    kinolift_engine::paths::same_file(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_paths_start_at_the_base() {
        let dir = tempfile::tempdir().unwrap();
        let base = kinolift_engine::paths::canonicalize(dir.path()).unwrap();
        std::fs::write(base.join("a.mkv"), b"x").unwrap();
        assert_eq!(
            input(&base, Path::new("a.mkv")).unwrap(),
            base.join("a.mkv")
        );
        assert_eq!(
            input(&base, Path::new("missing.mkv")).unwrap_err().code(),
            "input_not_found"
        );
        assert_eq!(
            input(&base, Path::new(".")).unwrap_err().code(),
            "input_not_a_file"
        );
        // Windows resolves `..` before it looks for the folder before it, for
        // every program; Unix needs that folder.
        if cfg!(windows) {
            assert_eq!(
                output(&base, Path::new("sub/../b.mkv")).unwrap(),
                base.join("b.mkv")
            );
        } else {
            assert_eq!(
                output(&base, Path::new("sub/../b.mkv")).unwrap_err().code(),
                "output_folder_missing"
            );
        }
        assert_eq!(
            output(&base, Path::new("nowhere/b.mkv"))
                .unwrap_err()
                .code(),
            "output_folder_missing"
        );
        std::fs::create_dir(base.join("sub")).unwrap();
        assert_eq!(
            output(&base, Path::new("sub/../b.mkv")).unwrap(),
            base.join("b.mkv")
        );
        assert_eq!(
            output(&base, Path::new("sub")).unwrap_err().code(),
            "output_is_folder"
        );
        assert_eq!(
            output(&base, Path::new("..")).unwrap_err().code(),
            "invalid_path"
        );
        assert_eq!(
            resolve(&base, Path::new("")).unwrap_err().code(),
            "invalid_path"
        );
        assert!(same_file(&base.join("a.mkv"), &base.join("sub/../a.mkv")));
        assert!(!same_file(&base.join("a.mkv"), &base.join("b.mkv")));
        std::fs::hard_link(base.join("a.mkv"), base.join("hard.mkv")).unwrap();
        assert!(
            same_file(&base.join("a.mkv"), &base.join("hard.mkv")),
            "a hard link is the same file"
        );
    }
}
