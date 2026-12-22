#!/usr/bin/env bash
# Build the kinolift program for a release archive (macOS and Linux), without the folders of this
# machine in it.
#
#   tools/build-release.sh --target aarch64-apple-darwin
#   tools/build-release.sh --target x86_64-unknown-linux-gnu -- --timings    # more cargo arguments
#
# It runs `cargo build --release --locked -p kinolift-cli --target TARGET` in the repository;
# tools/package.sh then packages ${CARGO_TARGET_DIR:-target}/TARGET/release/kinolift. Windows:
# tools/build-release.ps1.
#
# rustc writes the source file of every place that can panic into the program, and C and C++
# compilers do the same for __FILE__. Kinolift's own crates are compiled from paths relative to
# the workspace, but the crates from crates.io are compiled from CARGO_HOME, and the standard
# library's generic code, compiled into the program too, names the toolchain's rust-src folder when
# that component is installed. Such paths would show everyone who downloads the archive the user
# name and folders of the machine that built it, so they are rewritten (rustc --remap-path-prefix):
#
#   the workspace                     -> /kinolift
#   CARGO_TARGET_DIR, when set        -> /target
#   CARGO_HOME (default ~/.cargo)     -> /cargo
#   SYSROOT/lib/rustlib/src/rust      -> /rustc/COMMIT, where the precompiled standard library
#                                        already points (SYSROOT and COMMIT: rustc --print sysroot,
#                                        rustc -vV's commit-hash)
#
# Each folder is remapped as named and with links resolved. C and C++ compiled by build scripts
# get -ffile-prefix-map=WORKSPACE=. and -ffile-prefix-map=CARGO_HOME=/cargo. The flags are added
# to those in RUSTFLAGS (or CARGO_ENCODED_RUSTFLAGS), CFLAGS and CXXFLAGS, and passed as
# CARGO_ENCODED_RUSTFLAGS and shell-quoted with CC_SHELL_ESCAPED_FLAGS=1, so folders with spaces
# work. tools/package.sh checks the result with tools/check-build-paths.py: it refuses a program
# that still names a folder of this machine, or anyone's home folder.
#
# Works with the bash 3.2 that ships with macOS.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

log() { printf '[build-release] %s\n' "$*" >&2; }
die() { printf '[build-release] error: %s\n' "$*" >&2; exit 1; }

TARGET=""
CARGO_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --target) shift; [ $# -gt 0 ] || die "--target needs a value"; TARGET="$1" ;;
        --) shift; CARGO_ARGS=("$@"); break ;;
        -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
    shift
done
[ -n "${TARGET}" ] || die "--target is required (see --help)"
case "${TARGET}" in *-windows-*) die "Windows builds: tools/build-release.ps1" ;; esac
command -v cargo >/dev/null 2>&1 || die "'cargo' is required"

# Cargo and rustc pick the toolchain from the directory they run in.
cd "${REPO_ROOT}"
RUSTC_BIN="${RUSTC:-rustc}"
SYSROOT="$("${RUSTC_BIN}" --print sysroot)" || die "${RUSTC_BIN} --print sysroot failed"
COMMIT="$("${RUSTC_BIN}" -vV | sed -n 's/^commit-hash: //p')"
case "${COMMIT}" in ''|unknown) RUST_SRC_TO="/rustc" ;; *) RUST_SRC_TO="/rustc/${COMMIT}" ;; esac

# An absolute form of a folder (relative ones are relative to the repository, where cargo runs).
absolute() { case "$1" in /*) printf '%s\n' "$1" ;; *) printf '%s\n' "${REPO_ROOT}/$1" ;; esac; }
# A folder as named, then with links resolved if that differs: rustc may see either.
both_forms() {
    local resolved
    printf '%s\n' "$1"
    if [ -d "$1" ]; then
        resolved="$(cd "$1" && pwd -P)"
        [ "${resolved}" = "$1" ] || printf '%s\n' "${resolved}"
    fi
}
# A flag quoted for a POSIX shell (cc's CC_SHELL_ESCAPED_FLAGS).
shell_quote() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }

SEP="$(printf '\037')"
RUST_FLAGS=()
if [ -n "${CARGO_ENCODED_RUSTFLAGS:-}" ]; then
    IFS="${SEP}" read -r -a RUST_FLAGS <<< "${CARGO_ENCODED_RUSTFLAGS}"
elif [ -n "${RUSTFLAGS:-}" ]; then
    read -r -a RUST_FLAGS <<< "${RUSTFLAGS}"
fi
C_FLAGS=""
REMAPS=""
# rustc applies the last remapping that matches, so the more specific folders come later.
remap() { # folder to [c]
    local folder to
    while IFS= read -r folder; do
        [ -n "${folder}" ] || continue
        RUST_FLAGS+=("--remap-path-prefix=${folder}=$2")
        REMAPS="${REMAPS}  ${folder} -> $2
"
        if [ "${3:-}" = c ]; then
            to="$2"
            [ "${to}" != /kinolift ] || to="."
            C_FLAGS="${C_FLAGS:+${C_FLAGS} }$(shell_quote "-ffile-prefix-map=${folder}=${to}")"
        fi
    done <<EOF
$(both_forms "$1")
EOF
}
remap "${REPO_ROOT}" /kinolift c
if [ -n "${CARGO_TARGET_DIR:-}" ]; then
    remap "$(absolute "${CARGO_TARGET_DIR}")" /target
fi
remap "$(absolute "${CARGO_HOME:-${HOME}/.cargo}")" /cargo c
remap "${SYSROOT}/lib/rustlib/src/rust" "${RUST_SRC_TO}"

ENCODED=""
for flag in ${RUST_FLAGS[@]+"${RUST_FLAGS[@]}"}; do
    ENCODED="${ENCODED}${ENCODED:+${SEP}}${flag}"
done
unset RUSTFLAGS
export CARGO_ENCODED_RUSTFLAGS="${ENCODED}"
export CFLAGS="${CFLAGS:+${CFLAGS} }${C_FLAGS}"
export CXXFLAGS="${CXXFLAGS:+${CXXFLAGS} }${C_FLAGS}"
export CC_SHELL_ESCAPED_FLAGS=1

log "building kinolift for ${TARGET}, with these folders remapped:"
printf '%s' "${REMAPS}" >&2
exec cargo build --release --locked -p kinolift-cli --target "${TARGET}" ${CARGO_ARGS[@]+"${CARGO_ARGS[@]}"}
