//! Build script: find the pinned static ncnn install, compile the C++ shim, and link everything.
//!
//! Search order for the install (a directory with `include/ncnn/c_api.h` and `lib/`):
//! 1. `KINOLIFT_NCNN_DIR`, if set (it must be valid; there is no silent fallback).
//! 2. `<workspace>/third_party/ncnn/<tag>/<target-triple>/`, made by `tools/ncnn/build.sh`
//!    (`build.ps1` on Windows). There is deliberately no merged "universal" macOS install:
//!    ncnn's generated `platform.h` differs per architecture, so a universal app is built per
//!    target and the final executables are combined with `lipo`.
//!
//! `KINOLIFT_NCNN_SKIP_LINK=1` (or building on docs.rs) skips the shim and all link directives so
//! the crate can be type-checked for targets that have no ncnn install, such as
//! `cargo check --target x86_64-pc-windows-msvc` on a Mac. Anything that is actually linked then
//! fails at link time, which is the intent.
//!
//! The install must carry Kinolift's ncnn patches (`tools/ncnn/patches`, marked by the
//! `KINOLIFT_NCNN_PATCH_000N` macros in its headers) in the revisions `tools/ncnn/patches/SHA256SUMS`
//! pins, as its stamp (`kinolift-ncnn-build.txt`) records them; see `build/patch_pins.rs`. On
//! Linux the shim is compiled against, and the binary linked with, the C++ standard library
//! recorded in the stamp (`cxx_stdlib=`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[path = "build/cxx_stdlib.rs"]
mod cxx_stdlib;
#[path = "build/patch_pins.rs"]
mod patch_pins;

use cxx_stdlib::CxxStdlibError;
use patch_pins::StampError;

/// The ncnn release this crate's bindings were generated from and verified against.
const NCNN_TAG: &str = "20261020";

/// Static libraries of an ncnn install, in link order (dependents before dependencies). Only
/// `ncnn` and `glslang` are required; recent glslang folds the rest into `glslang` and leaves
/// empty archives behind, older ones need them.
const NCNN_LIBS: &[(&str, bool)] = &[
    ("ncnn", true),
    ("glslang", true),
    ("SPIRV", false),
    ("MachineIndependent", false),
    ("OSDependent", false),
    ("GenericCodeGen", false),
    ("OGLCompiler", false),
    ("glslang-default-resource-limits", false),
];

fn main() {
    println!("cargo:rerun-if-env-changed=KINOLIFT_NCNN_DIR");
    println!("cargo:rerun-if-env-changed=KINOLIFT_NCNN_SKIP_LINK");
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    println!("cargo:rerun-if-env-changed=KINOLIFT_NCNN_CXX_STDLIB");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build/cxx_stdlib.rs");
    println!("cargo:rerun-if-changed=build/patch_pins.rs");
    println!("cargo:rerun-if-changed=shim/kl_shim.h");
    println!("cargo:rerun-if-changed=shim/kl_shim.cpp");

    let skip = env::var_os("DOCS_RS").is_some()
        || env::var("KINOLIFT_NCNN_SKIP_LINK")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if skip {
        println!(
            "cargo:warning=kinolift-ncnn-sys: KINOLIFT_NCNN_SKIP_LINK is set; not compiling the shim or linking ncnn (type-check only)"
        );
        return;
    }

    let target = env::var("TARGET").expect("cargo sets TARGET");
    let target_os = env::var("CARGO_CFG_TARGET_OS").expect("cargo sets CARGO_CFG_TARGET_OS");
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let pointer_width = env::var("CARGO_CFG_TARGET_POINTER_WIDTH").unwrap_or_default();
    if pointer_width != "64" {
        fail(&format!(
            "target {target} is {pointer_width}-bit; the checked-in bindings assume 64-bit pointers and size_t"
        ));
    }

    let install = locate_install(&target, &target_os);
    let include = install.join("include");
    let lib = install.join("lib");
    check_header_config(&include);
    check_patches(&install, &include, &target_os);
    check_patch_revisions(&install, &target_os);
    let cxx_stdlib = cxx_stdlib(&install, &target_os, &target_env);

    println!(
        "cargo:rerun-if-changed={}",
        install.join("kinolift-ncnn-build.txt").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        include.join("ncnn").join("platform.h").display()
    );

    // Downstream build scripts can read these as DEP_NCNN_ROOT / DEP_NCNN_INCLUDE.
    println!("cargo:root={}", install.display());
    println!("cargo:include={}", include.display());
    // The ncnn and glslang notices a binary distribution must carry (copied by build.sh /
    // build.ps1); packagers read DEP_NCNN_LICENSES instead of reaching into the source tree.
    let licenses = install.join("share").join("licenses");
    if licenses.join("ncnn").join("LICENSE.txt").is_file()
        && licenses.join("glslang").join("LICENSE.txt").is_file()
    {
        println!("cargo:licenses={}", licenses.display());
    } else {
        println!(
            "cargo:warning=kinolift-ncnn-sys: {} has no share/licenses (ncnn and glslang notices); re-run tools/ncnn/build.sh to add them",
            install.display()
        );
    }

    compile_shim(&include, &target_env, cxx_stdlib);
    link_ncnn(&lib, &target_os, &target_env, cxx_stdlib);
}

/// Stop the build with an actionable message.
fn fail(message: &str) -> ! {
    eprintln!();
    eprintln!("error: kinolift-ncnn-sys: {message}");
    eprintln!();
    panic!("kinolift-ncnn-sys: {message}");
}

/// The command that (re)builds the ncnn install for a target OS, as the messages name it.
fn build_script(target_os: &str) -> &'static str {
    if target_os == "windows" {
        "pwsh tools/ncnn/build.ps1"
    } else {
        "tools/ncnn/build.sh"
    }
}

fn workspace_root() -> PathBuf {
    let manifest =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"));
    // crates/kinolift-ncnn-sys -> workspace root
    manifest
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| manifest.clone(), Path::to_path_buf)
}

fn is_install(dir: &Path) -> bool {
    dir.join("include").join("ncnn").join("c_api.h").is_file() && dir.join("lib").is_dir()
}

fn locate_install(target: &str, target_os: &str) -> PathBuf {
    if let Some(dir) = env::var_os("KINOLIFT_NCNN_DIR") {
        let dir = PathBuf::from(dir);
        if is_install(&dir) {
            return dir;
        }
        fail(&format!(
            "KINOLIFT_NCNN_DIR={} is not an ncnn install (expected include/ncnn/c_api.h and lib/). \
             Point it at the output of tools/ncnn/build.sh, or unset it to use third_party/ncnn/{NCNN_TAG}/{target}/.",
            dir.display()
        ));
    }

    let base = workspace_root()
        .join("third_party")
        .join("ncnn")
        .join(NCNN_TAG);
    let candidates = [base.join(target)];
    for candidate in &candidates {
        // Watch the directory so that running build.sh after a failed build triggers a rerun.
        println!("cargo:rerun-if-changed={}", candidate.display());
        if is_install(candidate) {
            return candidate.clone();
        }
    }

    let script = build_script(target_os);
    let tried = candidates
        .iter()
        .map(|c| format!("  - {}", c.display()))
        .collect::<Vec<_>>()
        .join("\n");
    fail(&format!(
        "no ncnn {NCNN_TAG} install found for target {target}.\n\
         Looked in:\n{tried}\n\
         Build it once from the workspace root with:\n    {script}\n\
         (static ncnn with Vulkan via simplevk, ~1 minute on a fast machine), or set KINOLIFT_NCNN_DIR \
         to an existing install. For type-checking only, set KINOLIFT_NCNN_SKIP_LINK=1."
    ));
}

/// Refuse installs that are not the pinned release or that lack features the bindings rely on.
fn check_header_config(include: &Path) {
    let platform_h = include.join("ncnn").join("platform.h");
    let text = fs::read_to_string(&platform_h)
        .unwrap_or_else(|e| fail(&format!("cannot read {}: {e}", platform_h.display())));

    let define = |name: &str| -> Option<String> {
        text.lines().find_map(|line| {
            let rest = line.trim().strip_prefix("#define ")?;
            let (key, value) = rest.split_once(char::is_whitespace)?;
            (key == name).then(|| value.trim().trim_matches('"').to_string())
        })
    };

    let version = define("NCNN_VERSION_STRING").unwrap_or_default();
    if !version.ends_with(NCNN_TAG) {
        fail(&format!(
            "{} reports ncnn version {version:?}, but these bindings are for {NCNN_TAG}. \
             Rebuild with tools/ncnn/build.sh (it pins the tag and commit).",
            platform_h.display()
        ));
    }
    for (flag, why) in [
        ("NCNN_C_API", "the C API is what this crate binds"),
        ("NCNN_VULKAN", "the fast tier needs Vulkan compute"),
        ("NCNN_STRING", "blob names are resolved by string"),
        ("NCNN_STDIO", "file loading entry points are bound"),
    ] {
        if define(flag).as_deref() != Some("1") {
            fail(&format!(
                "{} has {flag} != 1 ({why}). Rebuild ncnn with tools/ncnn/build.sh.",
                platform_h.display()
            ));
        }
    }
}

/// Refuse installs built without Kinolift's patches, before the shim fails to compile on them.
fn check_patches(install: &Path, include: &Path, target_os: &str) {
    for marker in patch_pins::MARKERS {
        let path = include.join("ncnn").join(marker.header);
        let text = fs::read_to_string(&path)
            .unwrap_or_else(|e| fail(&format!("cannot read {}: {e}", path.display())));
        let defined = text.lines().any(|line| {
            line.trim()
                .strip_prefix("#define ")
                .and_then(|rest| rest.split_once(char::is_whitespace))
                .is_some_and(|(key, value)| key == marker.define && value.trim() == "1")
        });
        if !defined {
            fail(&format!(
                "the ncnn install at {} was built without Kinolift's patch {} \
                 ({} does not define {}). Rebuild it with {}, which applies \
                 tools/ncnn/patches to the pinned source.",
                install.display(),
                marker.patch,
                path.display(),
                marker.define,
                build_script(target_os)
            ));
        }
    }
}

/// Refuse installs built from other revisions of Kinolift's patches than
/// `tools/ncnn/patches/SHA256SUMS` pins: the markers above only show that some revision of each
/// was applied, the stamp records which (see `build/patch_pins.rs`).
fn check_patch_revisions(install: &Path, target_os: &str) {
    let script = build_script(target_os);
    let sums_path = workspace_root()
        .join("tools")
        .join("ncnn")
        .join("patches")
        .join("SHA256SUMS");
    println!("cargo:rerun-if-changed={}", sums_path.display());
    let sums = fs::read_to_string(&sums_path).unwrap_or_else(|e| {
        fail(&format!(
            "cannot read {}: {e}. It pins Kinolift's ncnn patches; build kinolift-ncnn-sys from a \
             Kinolift checkout, which has it.",
            sums_path.display()
        ))
    });
    let pins = patch_pins::parse_sums(&sums)
        .unwrap_or_else(|e| fail(&format!("{}: {e}", sums_path.display())));

    let stamp_path = install.join("kinolift-ncnn-build.txt");
    // What an install made without the scripts must record instead.
    let by_hand = "(An install made some other way needs a kinolift-ncnn-build.txt with a patches= \
                   line: the SHA-256 of each patch in tools/ncnn/patches/SHA256SUMS, in that \
                   order, separated by commas.)";
    let stamp = fs::read_to_string(&stamp_path).unwrap_or_else(|e| {
        fail(&format!(
            "cannot read {}: {e}. Without it, which revisions of Kinolift's ncnn patches the \
             install at {} carries is unknown. Rebuild it with {script}, which writes it. {by_hand}",
            stamp_path.display(),
            install.display()
        ))
    });
    match patch_pins::check_stamp(&pins, &stamp) {
        Ok(()) => {}
        Err(StampError::NoRecord) => fail(&format!(
            "{} records no patch hashes (patches=), so which revisions of Kinolift's ncnn patches \
             the install at {} carries is unknown. Rebuild it with {script}. {by_hand}",
            stamp_path.display(),
            install.display()
        )),
        Err(StampError::Mismatch(differences)) => {
            let list = differences
                .iter()
                .map(|d| format!("  - {d}"))
                .collect::<Vec<_>>()
                .join("\n");
            fail(&format!(
                "the ncnn install at {} was built from other revisions of Kinolift's ncnn patches \
                 than {} pins:\n{list}\n\
                 Rebuild it with {script}: it rebuilds an install whose stamp does not match the \
                 pins. (A CI cache restored from before the patches changed is the usual cause.)",
                install.display(),
                sums_path.display()
            ));
        }
    }
}

/// The C++ standard library to compile the shim against and link (`c++` or `stdc++`, as in
/// `-lc++`), for targets where that is a choice (Linux, Android); `None` elsewhere. See
/// `build/cxx_stdlib.rs`: the install's stamp decides, `KINOLIFT_NCNN_CXX_STDLIB` names it for
/// installs whose stamp records none, and must agree with a stamp that does.
fn cxx_stdlib(install: &Path, target_os: &str, target_env: &str) -> Option<&'static str> {
    let stamp_path = install.join("kinolift-ncnn-build.txt");
    let stamp = fs::read_to_string(&stamp_path).ok();
    let requested = env::var("KINOLIFT_NCNN_CXX_STDLIB").ok();
    cxx_stdlib::choose(target_os, target_env, stamp.as_deref(), requested.as_deref())
        .unwrap_or_else(|e| match e {
            CxxStdlibError::Unknown(value) => fail(&format!(
                "KINOLIFT_NCNN_CXX_STDLIB={value} is not a C++ standard library this crate knows; \
                 use c++ (LLVM libc++) or stdc++ (GNU libstdc++)"
            )),
            CxxStdlibError::Mismatch { requested, stamp } => fail(&format!(
                "KINOLIFT_NCNN_CXX_STDLIB={requested}, but {} records that ncnn was compiled against \
                 lib{stamp}, and the shim and the final link must use the same C++ standard library. \
                 Unset KINOLIFT_NCNN_CXX_STDLIB, or rebuild ncnn with tools/ncnn/build.sh --cxx-stdlib lib{requested}.",
                stamp_path.display()
            )),
            CxxStdlibError::NeedsClang { stdlib } => fail(&format!("lib{stdlib} needs clang")),
        })
}

fn compile_shim(include: &Path, target_env: &str, cxx_stdlib: Option<&'static str>) {
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .file("shim/kl_shim.cpp")
        .include(include)
        .include("shim")
        .warnings(true)
        .extra_warnings(true);
    if target_env == "msvc" {
        build.flag("/std:c++14").flag("/EHsc");
    } else {
        build.flag("-std=c++11").flag("-fvisibility=hidden");
    }
    if let Some(stdlib) = cxx_stdlib {
        let compiler = build.get_compiler();
        match cxx_stdlib::shim_stdlib(stdlib, compiler.is_like_clang()) {
            // -stdlib=lib<stdlib>: the headers must match the library ncnn was compiled against.
            Ok(Some(flag)) => {
                build.cpp_set_stdlib(flag);
            }
            Ok(None) => {}
            Err(_) => fail(&format!(
                "ncnn was compiled against lib{stdlib}, which only clang can build against, but the \
                 C++ compiler for the shim ({}) is not clang. Set CXX=clang++ (and CC=clang).",
                compiler.path().display()
            )),
        }
    }
    if env::var_os("CARGO_FEATURE_FAULT_INJECTION").is_some() {
        build.define("KL_FAULT_INJECTION", "1");
    }
    // The C++ standard library is linked by hand after ncnn (see link_ncnn) so that GNU ld with
    // --as-needed sees it after the archives that need it. Last, because cpp_set_stdlib sets it.
    build.cpp_link_stdlib(None);
    build.compile("kl_shim");
}

fn find_static_lib(lib_dir: &Path, name: &str, target_env: &str) -> bool {
    let file = if target_env == "msvc" {
        format!("{name}.lib")
    } else {
        format!("lib{name}.a")
    };
    lib_dir.join(file).is_file()
}

fn link_ncnn(lib: &Path, target_os: &str, target_env: &str, cxx_stdlib: Option<&str>) {
    println!("cargo:rustc-link-search=native={}", lib.display());
    for &(name, required) in NCNN_LIBS {
        if find_static_lib(lib, name, target_env) {
            println!("cargo:rustc-link-lib=static={name}");
        } else if required {
            let script = if target_os == "windows" {
                "pwsh tools/ncnn/build.ps1 -Force"
            } else {
                "tools/ncnn/build.sh --force"
            };
            fail(&format!(
                "{} lacks the static library '{name}'. The install is incomplete; rebuild with {script}.",
                lib.display()
            ));
        }
    }

    match (target_os, target_env) {
        // No Vulkan library is linked anywhere: simplevk dlopens the driver at run time, and
        // on Apple the shim defines the weak `vkGetInstanceProcAddr` simplevk references (see
        // shim/kl_shim.cpp), so binaries carry no libvulkan load command at all.
        ("macos" | "ios", _) => println!("cargo:rustc-link-lib=dylib=c++"),
        ("linux" | "android", _) => {
            let cxx = cxx_stdlib.unwrap_or("stdc++");
            println!("cargo:rustc-link-lib=dylib={cxx}");
            println!("cargo:rustc-link-lib=dylib=pthread");
            println!("cargo:rustc-link-lib=dylib=dl");
            println!("cargo:rustc-link-lib=dylib=m");
        }
        ("windows", "msvc") => {
            // The MSVC CRT, the C++ runtime and the OpenMP runtime (vcomp.lib -> VCOMP140.DLL,
            // part of the VC++ redistributable; build.ps1 compiles ncnn with /openmp) come in
            // through /DEFAULTLIB directives embedded in the objects. simplevk and the shim only
            // need kernel32 (LoadLibraryW, FormatMessageW), which is always linked.
        }
        ("windows", _) => {
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=pthread");
        }
        _ => {}
    }
}
