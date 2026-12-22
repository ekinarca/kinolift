#!/usr/bin/env bash
# Tests for the runtime check of Linux programs in tools/package.sh, with stub uname, file,
# readelf and cargo: which shared libraries a release program may need (glibc, libmvec among it,
# libgcc_s and libstdc++), and that no glibc symbol it needs is newer than --max-glibc (default
# 2.35, the release's promise). It packages nothing, needs no network and runs in a second under
# the bash 3.2 that ships with macOS as well as on Linux.
#
#   tools/tests/package-sh-runtime.sh
#
# A program that passes the check goes on to be staged, which fails here for want of models; the
# cases only look at what the check itself said. Every case runs under one fresh mktemp
# directory, which is printed and left in place for inspection; this script never deletes
# anything.

set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$(cd "${HERE}/.." && pwd)/package.sh"
command -v python3 >/dev/null 2>&1 || { echo "python3 is required (package.sh reads cargo metadata with it)" >&2; exit 2; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/kinolift-package-sh-test.XXXXXX")" || { echo "mktemp failed" >&2; exit 2; }
WORK="$(cd "${WORK}" && pwd -P)" || { echo "cannot enter ${WORK}" >&2; exit 2; }
STUBS="${WORK}/stubs"
mkdir -p "${STUBS}"

# A Linux host, an x86-64 ELF program, and kinolift-cli 0.0.0.
cat >"${STUBS}/uname" <<'EOF'
#!/bin/sh
case "$1" in
    -m) echo x86_64 ;;
    *) echo Linux ;;
esac
EOF
cat >"${STUBS}/file" <<'EOF'
#!/bin/sh
echo "ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), dynamically linked"
EOF
cat >"${STUBS}/cargo" <<'EOF'
#!/bin/sh
echo '{"packages": [{"name": "kinolift-cli", "version": "0.0.0"}]}'
EOF
# readelf -d prints a NEEDED line per word of KL_NEEDED; readelf -V a version line per word of
# KL_VERSIONS.
cat >"${STUBS}/readelf" <<'EOF'
#!/bin/sh
case "$1" in
    -d)
        for lib in ${KL_NEEDED}; do
            printf ' 0x0000000000000001 (NEEDED)             Shared library: [%s]\n' "${lib}"
        done ;;
    -V)
        echo "Version needs section '.gnu.version_r' contains 3 entries:"
        for v in ${KL_VERSIONS}; do
            printf '  0x0010:   Name: %s  Flags: none  Version: 2\n' "${v}"
        done ;;
    *) exit 1 ;;
esac
EOF
chmod +x "${STUBS}/uname" "${STUBS}/file" "${STUBS}/cargo" "${STUBS}/readelf"

FAILURES=0
CHECKS=0
CASE_DIR=""
STATUS=0

new_case() {
    printf '\n%s\n' "$2"
    CASE_DIR="${WORK}/$1"
    mkdir -p "${CASE_DIR}/dist"
    printf 'not really a program\n' >"${CASE_DIR}/kinolift"
}

# Runs package.sh for x86_64-unknown-linux-gnu on the case's program, with the libraries $1 and
# symbol versions $2 (space-separated) and the other arguments given; STATUS is its exit status.
run_script() {
    local needed="$1" versions="$2"
    shift 2
    (
        cd "${CASE_DIR}" || exit 2
        env -i PATH="${STUBS}:/usr/bin:/bin" HOME="${CASE_DIR}" TMPDIR="${CASE_DIR}" \
            KL_NEEDED="${needed}" KL_VERSIONS="${versions}" \
            bash "${SCRIPT}" --target x86_64-unknown-linux-gnu --binary "${CASE_DIR}/kinolift" \
            --out-dir "${CASE_DIR}/dist" --models-root "${CASE_DIR}/no-models" "$@"
    ) >"${CASE_DIR}/output.log" 2>&1
    STATUS=$?
}

pass() { CHECKS=$((CHECKS + 1)); printf '  ok    %s\n' "$1"; }
fail() {
    CHECKS=$((CHECKS + 1))
    FAILURES=$((FAILURES + 1))
    printf '  FAIL  %s\n        (output: %s/output.log)\n' "$1" "${CASE_DIR}"
}
check() {
    local what="$1"
    shift
    if "$@"; then pass "${what}"; else fail "${what}"; fi
}

fails() { [ "${STATUS}" -ne 0 ]; }
says() { grep -qF -e "$1" "${CASE_DIR}/output.log"; }
does_not_say() { ! says "$1"; }
# The check passed: it logged the requirements it found and complained about nothing.
check_passed() {
    says "runtime requirements: glibc >= $1, libstdc++ GLIBCXX $2" \
        && does_not_say "kinolift needs" && does_not_say "lists no GLIBC_"
}

GLIBC_LIBS="libc.so.6 libm.so.6 libgcc_s.so.1 libstdc++.so.6 ld-linux-x86-64.so.2"
UBUNTU_2204="GLIBC_2.2.5 GLIBC_2.14 GLIBC_2.22 GLIBC_2.34 GLIBC_2.35 GLIBCXX_3.4 GLIBCXX_3.4.29"

new_case libmvec "a program built on Ubuntu 22.04 that needs libmvec (ncnn's vectorised math)"
run_script "${GLIBC_LIBS} libmvec.so.1" "${UBUNTU_2204}"
check "is accepted" check_passed 2.35 3.4.29

new_case vulkan "a program that links the Vulkan loader"
run_script "${GLIBC_LIBS} libvulkan.so.1" "${UBUNTU_2204}"
check "fails" fails
check "names the library" says "kinolift needs libvulkan.so.1; release binaries may only need glibc, libgcc_s and libstdc++"

new_case newer-glibc "a program that needs a glibc 2.38 symbol (built on a newer system)"
run_script "${GLIBC_LIBS} libmvec.so.1" "${UBUNTU_2204} GLIBC_2.38"
check "fails" fails
check "names the version and the ceiling" says "kinolift needs glibc 2.38, newer than 2.35"

new_case max-glibc "the same program with --max-glibc 2.39"
run_script "${GLIBC_LIBS} libmvec.so.1" "${UBUNTU_2204} GLIBC_2.38" --max-glibc 2.39
check "is accepted" check_passed 2.38 3.4.29

new_case older-glibc "a program that needs glibc 2.17 at most"
run_script "${GLIBC_LIBS}" "GLIBC_2.2.5 GLIBC_2.17 GLIBCXX_3.4.21"
check "is accepted (2.17 is older than 2.35, not newer: versions compare as numbers)" check_passed 2.17 3.4.21

new_case no-glibcxx "a program that needs no libstdc++ symbol version"
run_script "libc.so.6 libgcc_s.so.1" "GLIBC_2.2.5 GLIBC_2.34"
check "is accepted (no GLIBCXX_ is not an error)" check_passed 2.34 none

new_case no-glibc "a program with no GLIBC_ symbol version"
run_script "libc.so.6" ""
check "fails" fails
check "says why" says "lists no GLIBC_ symbol version"

new_case bad-max "--max-glibc with something that is not a version"
run_script "${GLIBC_LIBS}" "${UBUNTU_2204}" --max-glibc latest
check "fails" fails
check "says what it takes" says "--max-glibc takes a glibc version such as 2.35, not 'latest'"

printf '\n%d checks, %d failed. Work directory (kept): %s\n' "${CHECKS}" "${FAILURES}" "${WORK}"
[ "${FAILURES}" -eq 0 ]
