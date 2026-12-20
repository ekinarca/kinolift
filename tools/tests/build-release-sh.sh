#!/usr/bin/env bash
# Tests for tools/build-release.sh, with stub cargo and rustc: which folders it remaps and in what
# order, that it keeps the flags already in RUSTFLAGS, CARGO_ENCODED_RUSTFLAGS, CFLAGS and
# CXXFLAGS, and that folders with spaces and quotes reach rustc and cc intact. It builds nothing,
# needs no network and runs in a second under the bash 3.2 that ships with macOS as well as on
# Linux.
#
#   tools/tests/build-release-sh.sh
#
# Every case runs a copy of build-release.sh in a repository folder whose name has a space and a
# quote, under one fresh mktemp directory. That directory is printed and left in place for
# inspection; this script never deletes anything.

set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$(cd "${HERE}/.." && pwd)/build-release.sh"
command -v python3 >/dev/null 2>&1 || { echo "python3 is required (it parses the flags)" >&2; exit 2; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/kinolift-build-release-test.XXXXXX")" || { echo "mktemp failed" >&2; exit 2; }
WORK="$(cd "${WORK}" && pwd -P)" || { echo "cannot enter ${WORK}" >&2; exit 2; }
STUBS="${WORK}/stubs"
mkdir -p "${STUBS}"

# cargo writes its arguments and the environment build-release.sh sets up into ${KL_STUB_OUT}.*.
cat >"${STUBS}/cargo" <<'EOF'
#!/bin/sh
printf '%s\n' "$@" >"${KL_STUB_OUT}.args"
printf '%s' "${CARGO_ENCODED_RUSTFLAGS-<unset>}" >"${KL_STUB_OUT}.encoded"
printf '%s' "${RUSTFLAGS-<unset>}" >"${KL_STUB_OUT}.rustflags"
printf '%s' "${CFLAGS-<unset>}" >"${KL_STUB_OUT}.cflags"
printf '%s' "${CXXFLAGS-<unset>}" >"${KL_STUB_OUT}.cxxflags"
printf '%s' "${CC_SHELL_ESCAPED_FLAGS-<unset>}" >"${KL_STUB_OUT}.shell"
pwd -P >"${KL_STUB_OUT}.cwd"
EOF
cat >"${STUBS}/rustc" <<'EOF'
#!/bin/sh
case "$1" in
    --print) printf '%s\n' "${KL_STUB_SYSROOT}" ;;
    -vV) printf 'rustc 1.96.0 (ac68faa20 2026-05-25)\nbinary: rustc\ncommit-hash: %s\nhost: x86_64-unknown-linux-gnu\n' "${KL_STUB_COMMIT}" ;;
    *) exit 1 ;;
esac
EOF
chmod +x "${STUBS}/cargo" "${STUBS}/rustc"

FAILURES=0
CHECKS=0
CASE_DIR=""
REPO=""
STATUS=0

# A fresh repository with build-release.sh in it, in a folder named with a space and a quote.
new_case() {
    printf '\n%s\n' "$2"
    CASE_DIR="${WORK}/$1"
    REPO="${CASE_DIR}/it's a repo"
    mkdir -p "${REPO}/tools" "${CASE_DIR}/cargo home" "${CASE_DIR}/sysroot"
    cp "${SCRIPT}" "${REPO}/tools/build-release.sh"
    S_SCRIPT="${REPO}/tools/build-release.sh"
    S_COMMIT="0123456789abcdef0123456789abcdef01234567"
}

# Runs the case's build-release.sh with the arguments given and only the environment set here
# plus "$ENV_EXTRA" (NAME=value words); STATUS is its exit status.
ENV_EXTRA=()
run_script() {
    (
        cd "${CASE_DIR}" || exit 2
        env -i PATH="${STUBS}:/usr/bin:/bin" HOME="${CASE_DIR}" TMPDIR="${CASE_DIR}" \
            CARGO_HOME="${CASE_DIR}/cargo home" RUSTC="${STUBS}/rustc" \
            KL_STUB_OUT="${CASE_DIR}/cargo" KL_STUB_SYSROOT="${CASE_DIR}/sysroot" KL_STUB_COMMIT="${S_COMMIT}" \
            ${ENV_EXTRA[@]+"${ENV_EXTRA[@]}"} bash "${S_SCRIPT}" "$@"
    ) >"${CASE_DIR}/output.log" 2>&1
    STATUS=$?
}

pass() { CHECKS=$((CHECKS + 1)); printf '  ok    %s\n' "$1"; }
fail() {
    CHECKS=$((CHECKS + 1))
    FAILURES=$((FAILURES + 1))
    printf '  FAIL  %s\n        (output: %s/output.log, cargo saw: %s/cargo.*)\n' "$1" "${CASE_DIR}" "${CASE_DIR}"
}
check() {
    local what="$1"
    shift
    if "$@"; then pass "${what}"; else fail "${what}"; fi
}

succeeds() { [ "${STATUS}" -eq 0 ]; }
fails() { [ "${STATUS}" -ne 0 ]; }
says() { grep -qF -e "$1" "${CASE_DIR}/output.log"; }
cargo_not_run() { [ ! -e "${CASE_DIR}/cargo.args" ]; }
# The value cargo saw for one of the stub's files, exactly.
saw() { [ "$(cat "${CASE_DIR}/cargo.$1")" = "$2" ]; }
# rustc's flags as cargo passes them on (CARGO_ENCODED_RUSTFLAGS split at 0x1f) equal the
# arguments, one flag each.
rustc_flags_are() {
    python3 -I - "${CASE_DIR}/cargo.encoded" "$@" <<'PY'
import sys
got = open(sys.argv[1], encoding="utf-8").read().split("\x1f")
want = sys.argv[2:]
if got != want:
    print("rustc flags:", got, "\nexpected:   ", want)
    sys.exit(1)
PY
}
# CFLAGS or CXXFLAGS (the stub's file $1) as cc splits them with CC_SHELL_ESCAPED_FLAGS (POSIX
# shell words) equal the other arguments.
cc_flags_are() {
    local file="$1"
    shift
    python3 -I - "${CASE_DIR}/cargo.${file}" "$@" <<'PY'
import shlex, sys
got = shlex.split(open(sys.argv[1], encoding="utf-8").read())
want = sys.argv[2:]
if got != want:
    print("cc flags:", got, "\nexpected:", want)
    sys.exit(1)
PY
}

COMMIT="0123456789abcdef0123456789abcdef01234567"

new_case plain "The four folders, in order, with nothing in the environment"
run_script --target x86_64-unknown-linux-gnu
check "succeeds" succeeds
check "runs cargo build for the target, locked, in release" saw args "build
--release
--locked
-p
kinolift-cli
--target
x86_64-unknown-linux-gnu"
check "runs cargo in the repository" saw cwd "${REPO}"
check "remaps the workspace, CARGO_HOME and rust-src, in that order" rustc_flags_are \
    "--remap-path-prefix=${REPO}=/kinolift" \
    "--remap-path-prefix=${CASE_DIR}/cargo home=/cargo" \
    "--remap-path-prefix=${CASE_DIR}/sysroot/lib/rustlib/src/rust=/rustc/${COMMIT}"
check "leaves RUSTFLAGS unset" saw rustflags "<unset>"
check "maps the workspace to . and CARGO_HOME to /cargo for C" cc_flags_are cflags \
    "-ffile-prefix-map=${REPO}=." "-ffile-prefix-map=${CASE_DIR}/cargo home=/cargo"
check "and for C++" cc_flags_are cxxflags \
    "-ffile-prefix-map=${REPO}=." "-ffile-prefix-map=${CASE_DIR}/cargo home=/cargo"
check "tells cc the flags are shell-quoted" saw shell "1"
check "lists what it remaps" says "${CASE_DIR}/cargo home -> /cargo"

new_case rustflags "RUSTFLAGS are kept, in front"
ENV_EXTRA=("RUSTFLAGS=-C target-cpu=x86-64-v2  -Dwarnings")
run_script --target x86_64-unknown-linux-gnu
ENV_EXTRA=()
check "succeeds" succeeds
check "splits RUSTFLAGS as cargo does, then adds the remappings" rustc_flags_are \
    "-C" "target-cpu=x86-64-v2" "-Dwarnings" \
    "--remap-path-prefix=${REPO}=/kinolift" \
    "--remap-path-prefix=${CASE_DIR}/cargo home=/cargo" \
    "--remap-path-prefix=${CASE_DIR}/sysroot/lib/rustlib/src/rust=/rustc/${COMMIT}"
check "unsets RUSTFLAGS, which CARGO_ENCODED_RUSTFLAGS replaces" saw rustflags "<unset>"

new_case encoded "CARGO_ENCODED_RUSTFLAGS are kept as they are, and win over RUSTFLAGS as in cargo"
ENV_EXTRA=("CARGO_ENCODED_RUSTFLAGS=--cfg$(printf '\037')a b" "RUSTFLAGS=-Dwarnings")
run_script --target aarch64-unknown-linux-gnu
ENV_EXTRA=()
check "succeeds" succeeds
check "keeps a flag with a space whole" rustc_flags_are \
    "--cfg" "a b" \
    "--remap-path-prefix=${REPO}=/kinolift" \
    "--remap-path-prefix=${CASE_DIR}/cargo home=/cargo" \
    "--remap-path-prefix=${CASE_DIR}/sysroot/lib/rustlib/src/rust=/rustc/${COMMIT}"

new_case cflags "CFLAGS and CXXFLAGS already set are kept, in front"
ENV_EXTRA=("CFLAGS=-O2 -fno-plt" "CXXFLAGS=-O3")
run_script --target x86_64-unknown-linux-gnu
ENV_EXTRA=()
check "succeeds" succeeds
check "CFLAGS" cc_flags_are cflags "-O2" "-fno-plt" \
    "-ffile-prefix-map=${REPO}=." "-ffile-prefix-map=${CASE_DIR}/cargo home=/cargo"
check "CXXFLAGS" cc_flags_are cxxflags "-O3" \
    "-ffile-prefix-map=${REPO}=." "-ffile-prefix-map=${CASE_DIR}/cargo home=/cargo"

new_case target-dir "A relative CARGO_TARGET_DIR is the repository's, and comes after the workspace"
ENV_EXTRA=("CARGO_TARGET_DIR=out/build")
run_script --target x86_64-unknown-linux-gnu
ENV_EXTRA=()
check "succeeds" succeeds
check "remaps it to /target after the workspace" rustc_flags_are \
    "--remap-path-prefix=${REPO}=/kinolift" \
    "--remap-path-prefix=${REPO}/out/build=/target" \
    "--remap-path-prefix=${CASE_DIR}/cargo home=/cargo" \
    "--remap-path-prefix=${CASE_DIR}/sysroot/lib/rustlib/src/rust=/rustc/${COMMIT}"

new_case linked "A repository reached through a link is remapped as named and as resolved"
ln -s "${REPO}" "${CASE_DIR}/link"
S_SCRIPT="${CASE_DIR}/link/tools/build-release.sh"
run_script --target x86_64-unknown-linux-gnu
check "succeeds" succeeds
check "remaps both forms of the workspace" rustc_flags_are \
    "--remap-path-prefix=${CASE_DIR}/link=/kinolift" \
    "--remap-path-prefix=${REPO}=/kinolift" \
    "--remap-path-prefix=${CASE_DIR}/cargo home=/cargo" \
    "--remap-path-prefix=${CASE_DIR}/sysroot/lib/rustlib/src/rust=/rustc/${COMMIT}"
check "and both for C" cc_flags_are cflags \
    "-ffile-prefix-map=${CASE_DIR}/link=." "-ffile-prefix-map=${REPO}=." \
    "-ffile-prefix-map=${CASE_DIR}/cargo home=/cargo"

new_case no-commit "A rustc that knows no commit maps rust-src to /rustc"
S_COMMIT="unknown"
run_script --target x86_64-unknown-linux-gnu
check "succeeds" succeeds
check "maps rust-src to /rustc" rustc_flags_are \
    "--remap-path-prefix=${REPO}=/kinolift" \
    "--remap-path-prefix=${CASE_DIR}/cargo home=/cargo" \
    "--remap-path-prefix=${CASE_DIR}/sysroot/lib/rustlib/src/rust=/rustc"

new_case cargo-args "Arguments after -- go to cargo"
run_script --target x86_64-unknown-linux-gnu -- --timings -v
check "succeeds" succeeds
check "passes them after the build arguments" saw args "build
--release
--locked
-p
kinolift-cli
--target
x86_64-unknown-linux-gnu
--timings
-v"

new_case refused "What it refuses"
run_script
check "no --target: refused" fails
check "  and says so" says "--target is required"
check "  before cargo runs" cargo_not_run
run_script --target x86_64-pc-windows-msvc
check "a Windows target: refused" fails
check "  and names build-release.ps1" says "tools/build-release.ps1"
check "  before cargo runs" cargo_not_run
run_script --target x86_64-unknown-linux-gnu --release
check "an unknown argument: refused" fails
check "  before cargo runs" cargo_not_run

printf '\n%d checks, %d failed. Work directory (kept): %s\n' "${CHECKS}" "${FAILURES}" "${WORK}"
[ "${FAILURES}" -eq 0 ]
