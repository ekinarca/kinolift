//! Which C++ standard library the shim is compiled against and the final binary links.
//!
//! ncnn's archives, the shim and the link must all use the same one: the shim's objects reference
//! the library its headers belong to, and ncnn's archives the one they were compiled against
//! (`std::__1::` symbols for LLVM libc++, `std::` for GNU libstdc++). `tools/ncnn/build.sh` records
//! the library it compiled ncnn against in the install's stamp; both decisions below derive from
//! it, so they cannot diverge.
//!
//! Pure functions, shared by `build.rs` (which reads the stamp and the environment) and the
//! crate's unit tests (`src/lib.rs` includes this file under `cfg(test)`).

/// Why no consistent C++ standard library could be chosen. Every variant is a build error.
#[derive(Debug, PartialEq, Eq)]
pub enum CxxStdlibError {
    /// `KINOLIFT_NCNN_CXX_STDLIB` names a library this crate does not know.
    Unknown(String),
    /// `KINOLIFT_NCNN_CXX_STDLIB` disagrees with the library the install's stamp records.
    Mismatch {
        /// From the environment, as `-l` names it.
        requested: &'static str,
        /// From the stamp, as `-l` names it.
        stamp: &'static str,
    },
    /// The library (libc++) can only be compiled against with clang, and the shim's compiler is
    /// not clang.
    NeedsClang {
        /// As `-l` names it.
        stdlib: &'static str,
    },
}

/// The library an install's stamp (`kinolift-ncnn-build.txt`) records on its `cxx_stdlib=` line,
/// as `-l` names it: `c++` for `libc++`, `stdc++` for `libstdc++`. `None` if the stamp records
/// none (installs made before the line existed, or by other means).
pub fn from_stamp(stamp: &str) -> Option<&'static str> {
    stamp
        .lines()
        .find_map(|line| match line.trim().strip_prefix("cxx_stdlib=")? {
            "libc++" => Some("c++"),
            "libstdc++" => Some("stdc++"),
            _ => None,
        })
}

/// The C++ standard library, as `-l` names it, for the shim and the link.
///
/// Only Linux and Android (outside MSVC-like environments) have a choice; elsewhere the platform
/// decides and this is `Ok(None)`. Otherwise: the stamp's library, or `requested`
/// (`KINOLIFT_NCNN_CXX_STDLIB`: `c++`, `libc++`, `stdc++` or `libstdc++`) for installs whose stamp
/// records none, or libstdc++, the Linux default. A request that disagrees with the stamp is an
/// error, not an override: the archives cannot change library.
///
/// # Errors
///
/// [`CxxStdlibError::Unknown`] for a request naming another library;
/// [`CxxStdlibError::Mismatch`] for a request the stamp contradicts.
pub fn choose(
    target_os: &str,
    target_env: &str,
    stamp: Option<&str>,
    requested: Option<&str>,
) -> Result<Option<&'static str>, CxxStdlibError> {
    if !matches!(target_os, "linux" | "android") || target_env == "msvc" {
        return Ok(None);
    }
    let requested = match requested.filter(|value| !value.is_empty()) {
        None => None,
        Some(value) => match value.strip_prefix("lib").unwrap_or(value) {
            "c++" => Some("c++"),
            "stdc++" => Some("stdc++"),
            _ => return Err(CxxStdlibError::Unknown(value.to_string())),
        },
    };
    match (requested, stamp.and_then(from_stamp)) {
        (Some(requested), Some(stamp)) if requested != stamp => {
            Err(CxxStdlibError::Mismatch { requested, stamp })
        }
        (Some(chosen), _) | (None, Some(chosen)) => Ok(Some(chosen)),
        (None, None) => Ok(Some("stdc++")),
    }
}

/// How the shim's compile must select `stdlib`: `Ok(Some(lib))` means pass `-stdlib=lib<lib>`
/// (clang, `cc::Build::cpp_set_stdlib`), `Ok(None)` that the compiler's own default is that
/// library already (GCC and libstdc++).
///
/// # Errors
///
/// [`CxxStdlibError::NeedsClang`] when `stdlib` is libc++ and the compiler is not clang.
pub fn shim_stdlib(
    stdlib: &'static str,
    compiler_is_clang: bool,
) -> Result<Option<&'static str>, CxxStdlibError> {
    if compiler_is_clang {
        Ok(Some(stdlib))
    } else if stdlib == "stdc++" {
        Ok(None)
    } else {
        Err(CxxStdlibError::NeedsClang { stdlib })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIBCXX_STAMP: &str = "tag=20261020\nconfig_revision=3\ncxx_stdlib=libc++\n";
    const LIBSTDCXX_STAMP: &str = "tag=20261020\nconfig_revision=3\ncxx_stdlib=libstdc++\n";
    const OLD_STAMP: &str = "tag=20261020\nconfig_revision=2\n";

    #[test]
    fn the_stamp_decides_on_linux() {
        // A libc++ install needs no environment variable: compile and link follow the stamp.
        assert_eq!(
            choose("linux", "gnu", Some(LIBCXX_STAMP), None),
            Ok(Some("c++"))
        );
        assert_eq!(
            choose("linux", "gnu", Some(LIBSTDCXX_STAMP), None),
            Ok(Some("stdc++"))
        );
        assert_eq!(
            choose("android", "", Some(LIBCXX_STAMP), None),
            Ok(Some("c++"))
        );
        // An agreeing request is fine, spelled either way.
        for requested in ["c++", "libc++"] {
            assert_eq!(
                choose("linux", "gnu", Some(LIBCXX_STAMP), Some(requested)),
                Ok(Some("c++"))
            );
        }
    }

    #[test]
    fn a_request_never_overrides_the_stamp() {
        assert_eq!(
            choose("linux", "gnu", Some(LIBSTDCXX_STAMP), Some("c++")),
            Err(CxxStdlibError::Mismatch {
                requested: "c++",
                stamp: "stdc++"
            })
        );
        assert_eq!(
            choose("linux", "musl", Some(LIBCXX_STAMP), Some("libstdc++")),
            Err(CxxStdlibError::Mismatch {
                requested: "stdc++",
                stamp: "c++"
            })
        );
    }

    #[test]
    fn without_a_recorded_library_the_request_or_libstdcxx() {
        for stamp in [None, Some(OLD_STAMP), Some("cxx_stdlib=unknown\n")] {
            assert_eq!(
                choose("linux", "gnu", stamp, Some("libc++")),
                Ok(Some("c++"))
            );
            assert_eq!(choose("linux", "gnu", stamp, None), Ok(Some("stdc++")));
            // Empty counts as unset.
            assert_eq!(choose("linux", "gnu", stamp, Some("")), Ok(Some("stdc++")));
        }
        assert_eq!(
            choose("linux", "gnu", None, Some("libfoo")),
            Err(CxxStdlibError::Unknown("libfoo".to_string()))
        );
    }

    #[test]
    fn other_platforms_have_no_choice() {
        for (os, env) in [
            ("macos", ""),
            ("ios", ""),
            ("windows", "msvc"),
            ("windows", "gnu"),
        ] {
            assert_eq!(
                choose(os, env, Some(LIBSTDCXX_STAMP), Some("c++")),
                Ok(None)
            );
        }
    }

    #[test]
    fn the_shim_is_compiled_against_the_chosen_library() {
        // clang gets -stdlib= either way, so its default (libstdc++ on most distributions) never
        // leaks into a libc++ build.
        assert_eq!(shim_stdlib("c++", true), Ok(Some("c++")));
        assert_eq!(shim_stdlib("stdc++", true), Ok(Some("stdc++")));
        assert_eq!(shim_stdlib("stdc++", false), Ok(None));
        assert_eq!(
            shim_stdlib("c++", false),
            Err(CxxStdlibError::NeedsClang { stdlib: "c++" })
        );
    }
}
