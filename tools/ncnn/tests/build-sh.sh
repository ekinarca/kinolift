#!/usr/bin/env bash
# Tests for the decisions tools/ncnn/build.sh makes, with stub uname, git, cmake, c++ and readelf
# in place of a real checkout, CMake and compiler: what it refuses before doing any work, what it
# passes to CMake, what it installs and what its stamp records. It emulates a Linux host, needs no
# network, builds nothing and runs in a few seconds under the bash 3.2 that ships with macOS as
# well as on Linux.
#
#   tools/ncnn/tests/build-sh.sh
#
# Every case runs a copy of build.sh (and tools/ncnn/patches with its SHA256SUMS) in its own
# directory under one fresh mktemp directory. That directory is printed and left in place for
# inspection; this script never deletes anything.

set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NCNN_TOOLS="$(cd "${HERE}/.." && pwd)"
BUILD_SH="${NCNN_TOOLS}/build.sh"

pin() { sed -n "s/^readonly $1=\"\\(.*\\)\"\$/\\1/p" "${BUILD_SH}"; }
NCNN_TAG="$(pin NCNN_TAG)"
NCNN_COMMIT="$(pin NCNN_COMMIT)"
GLSLANG_COMMIT="$(pin GLSLANG_COMMIT)"
if [ -z "${NCNN_TAG}" ] || [ -z "${NCNN_COMMIT}" ] || [ -z "${GLSLANG_COMMIT}" ]; then
    echo "could not read the pins from ${BUILD_SH}" >&2
    exit 2
fi
# The patch pins as the stamp must record them: the hashes in SHA256SUMS, in its order (read here
# with awk, independently of build.sh's own parser).
PATCH_PINS="$(awk 'NF { print $1 }' "${NCNN_TOOLS}/patches/SHA256SUMS" | paste -sd , -)"
if [ -z "${PATCH_PINS}" ]; then
    echo "could not read the patch pins from ${NCNN_TOOLS}/patches/SHA256SUMS" >&2
    exit 2
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/kinolift-build-sh-test.XXXXXX")" || { echo "mktemp failed" >&2; exit 2; }
# The path build.sh will see (it resolves its directory with cd and pwd): macOS's TMPDIR ends in a
# slash, and the doubled slash would not match the paths build.sh prints.
WORK="$(cd "${WORK}" && pwd)" || { echo "cannot enter ${WORK}" >&2; exit 2; }
STUBS="${WORK}/stubs"
mkdir -p "${STUBS}"

# ---------------------------------------------------------------------------------------------
# Stubs. They take their behaviour from KL_STUB_* variables and append every git and cmake call
# to ${KL_STUB_LOG}.
# ---------------------------------------------------------------------------------------------
cat >"${STUBS}/uname" <<'EOF'
#!/bin/sh
case "${1:-}" in
    -m) echo "${KL_STUB_ARCH}" ;;
    *) echo "${KL_STUB_OS}" ;;
esac
EOF

# A git that "clones" an empty tree and keeps whether the patches were applied in a marker file,
# enough for build.sh's verification of the checkout (source_state) to pass.
cat >"${STUBS}/git" <<'EOF'
#!/bin/sh
printf 'git %s\n' "$*" >>"${KL_STUB_LOG}"
repo="."
while [ $# -gt 0 ]; do
    case "$1" in
        -C) repo="$2"; shift 2 ;;
        -c) shift 2 ;;
        *) break ;;
    esac
done
cmd="$1"
shift
case "${cmd}" in
    rev-parse)
        case "${repo}" in
            */glslang) echo "${KL_STUB_GLSLANG_COMMIT}" ;;
            *) echo "${KL_STUB_NCNN_COMMIT}" ;;
        esac ;;
    ls-tree) printf '160000 commit %s\tglslang\n' "${KL_STUB_GLSLANG_COMMIT}" ;;
    status|ls-files|read-tree|submodule) ;;
    write-tree) echo "1111111111111111111111111111111111111111" ;;
    apply)
        case " $* " in
            *" --cached "*) ;;
            *) : >"${repo}/.stub-patched" ;;
        esac ;;
    diff)
        # diff --quiet HEAD --: unchanged unless patched; diff --quiet <patched tree> --: the reverse.
        if [ "$2" = "HEAD" ]; then [ ! -e "${repo}/.stub-patched" ]; else [ -e "${repo}/.stub-patched" ]; fi
        exit $? ;;
    clone)
        for dest in "$@"; do :; done
        mkdir -p "${dest}/glslang"
        echo "ncnn licence (stub)" >"${dest}/LICENSE.txt"
        echo "glslang licence (stub)" >"${dest}/glslang/LICENSE.txt" ;;
    *) echo "git stub: unexpected command: ${cmd} $*" >&2; exit 2 ;;
esac
EOF

# A cmake whose configure step writes a CMakeCache.txt, whose build writes an "archive" holding
# its architecture as text (KL_STUB_ARCHIVE_ARCH), and whose install copies it into the prefix
# unless KL_STUB_INSTALL_LIBS=0.
cat >"${STUBS}/cmake" <<'EOF'
#!/bin/sh
printf 'cmake %s\n' "$*" >>"${KL_STUB_LOG}"
case "${1:-}" in
    --version) echo "cmake version 3.31.6 (stub)"; exit 0 ;;
    --build)
        mkdir -p "$2/src"
        printf '%s\n' "${KL_STUB_ARCHIVE_ARCH}" >"$2/src/libncnn.a"
        exit 0 ;;
    --install)
        prefix="$(sed -n 's/^CMAKE_INSTALL_PREFIX:PATH=//p' "$2/CMakeCache.txt")"
        mkdir -p "${prefix}/lib" "${prefix}/include/ncnn"
        if [ "${KL_STUB_INSTALL_LIBS}" = 1 ]; then
            cp "$2/src/libncnn.a" "${prefix}/lib/libncnn.a"
            cp "$2/src/libncnn.a" "${prefix}/lib/libglslang.a"
        fi
        exit 0 ;;
esac
build="" prefix="" generator="Unix Makefiles"
while [ $# -gt 0 ]; do
    case "$1" in
        -B) build="$2"; shift ;;
        -G) generator="$2"; shift ;;
        -DCMAKE_INSTALL_PREFIX=*) prefix="${1#-DCMAKE_INSTALL_PREFIX=}" ;;
    esac
    shift
done
[ -n "${build}" ] || { echo "cmake stub: configure without -B" >&2; exit 2; }
mkdir -p "${build}"
{
    printf 'CMAKE_GENERATOR:INTERNAL=%s\n' "${generator}"
    printf 'CMAKE_CXX_COMPILER:FILEPATH=%s\n' "${KL_STUB_CXX}"
    printf 'CMAKE_INSTALL_PREFIX:PATH=%s\n' "${prefix}"
} >"${build}/CMakeCache.txt"
EOF

# A C++ compiler that is clang or GCC (KL_STUB_CXX_KIND), targets KL_STUB_CXX_TARGET, and uses
# libc++ when given -stdlib=libc++ and libstdc++ otherwise.
cat >"${STUBS}/c++" <<'EOF'
#!/bin/sh
case " $* " in
    *" --version "*)
        if [ "${KL_STUB_CXX_KIND}" = clang ]; then echo "clang version 19.1.7 (stub)"; else echo "g++ (GCC) 14.2.0 (stub)"; fi ;;
    *" -dumpmachine "*) echo "${KL_STUB_CXX_TARGET}" ;;
    *" -dM "*)
        cat >/dev/null
        case " $* " in
            *" -stdlib=libc++ "*) echo "#define _LIBCPP_VERSION 190107" ;;
            *) echo "#define __GLIBCXX__ 20250207" ;;
        esac ;;
    *) echo "c++ stub: unexpected arguments: $*" >&2; exit 2 ;;
esac
EOF

cat >"${STUBS}/readelf" <<'EOF'
#!/bin/sh
for archive in "$@"; do :; done
case "$(cat "${archive}")" in
    x86_64) echo "  Machine:                           Advanced Micro Devices X86-64" ;;
    aarch64) echo "  Machine:                           AArch64" ;;
    *) echo "  Machine:                           None" ;;
esac
EOF

chmod +x "${STUBS}/uname" "${STUBS}/git" "${STUBS}/cmake" "${STUBS}/c++" "${STUBS}/readelf"

# ---------------------------------------------------------------------------------------------
# Cases.
# ---------------------------------------------------------------------------------------------
FAILURES=0
CHECKS=0
CASE_DIR=""
ROOT=""
STATUS=0

# A fresh repository copy for a case, and the stub settings of a native x86_64 Linux host with GCC.
new_case() {
    printf '\n%s\n' "$2"
    CASE_DIR="${WORK}/$1"
    mkdir -p "${CASE_DIR}/repo/tools/ncnn/patches"
    cp "${BUILD_SH}" "${CASE_DIR}/repo/tools/ncnn/build.sh"
    cp "${NCNN_TOOLS}/patches/"*.patch "${NCNN_TOOLS}/patches/SHA256SUMS" "${CASE_DIR}/repo/tools/ncnn/patches/"
    ROOT="${CASE_DIR}/repo/third_party/ncnn/${NCNN_TAG}"
    S_OS="Linux" S_ARCH="x86_64" S_CXX_KIND="gcc" S_CXX_TARGET="x86_64-linux-gnu"
    S_ARCHIVE_ARCH="x86_64" S_INSTALL_LIBS=1 S_TOOLCHAIN="" S_STUBS="${STUBS}"
}

# Runs the case's build.sh with exactly the arguments given and the stubs (S_STUBS) first on PATH;
# STATUS is its exit status.
run_script() {
    : >"${CASE_DIR}/calls.log"
    (
        unset CC CXX CMAKE_TOOLCHAIN_FILE MACOSX_DEPLOYMENT_TARGET
        if [ -n "${S_TOOLCHAIN}" ]; then export CMAKE_TOOLCHAIN_FILE="${S_TOOLCHAIN}"; fi
        export PATH="${S_STUBS}:/usr/bin:/bin"
        export TMPDIR="${CASE_DIR}"
        export CXX="${STUBS}/c++"
        export KL_STUB_LOG="${CASE_DIR}/calls.log" KL_STUB_CXX="${STUBS}/c++"
        export KL_STUB_OS="${S_OS}" KL_STUB_ARCH="${S_ARCH}" KL_STUB_CXX_KIND="${S_CXX_KIND}"
        export KL_STUB_CXX_TARGET="${S_CXX_TARGET}" KL_STUB_ARCHIVE_ARCH="${S_ARCHIVE_ARCH}"
        export KL_STUB_INSTALL_LIBS="${S_INSTALL_LIBS}"
        export KL_STUB_NCNN_COMMIT="${NCNN_COMMIT}" KL_STUB_GLSLANG_COMMIT="${GLSLANG_COMMIT}"
        bash "${CASE_DIR}/repo/tools/ncnn/build.sh" "$@"
    ) >"${CASE_DIR}/output.log" 2>&1
    STATUS=$?
}

# A build with two parallel jobs.
run_build() { run_script --jobs 2 "$@"; }

pass() { CHECKS=$((CHECKS + 1)); printf '  ok    %s\n' "$1"; }
# A check this machine cannot make, with the reason.
not_checked() { printf '  skip  %s (%s)\n' "$1" "$2"; }
fail() {
    CHECKS=$((CHECKS + 1))
    FAILURES=$((FAILURES + 1))
    printf '  FAIL  %s\n        (output: %s/output.log, calls: %s/calls.log)\n' "$1" "${CASE_DIR}" "${CASE_DIR}"
}
check() {
    local what="$1"
    shift
    if "$@"; then pass "${what}"; else fail "${what}"; fi
}

succeeds() { [ "${STATUS}" -eq 0 ]; }
fails() { [ "${STATUS}" -ne 0 ]; }
says() { grep -qF -e "$1" "${CASE_DIR}/output.log"; }
called() { grep -qE -e "$1" "${CASE_DIR}/calls.log"; }
called_with() { grep -qF -e "$1" "${CASE_DIR}/calls.log"; }
not_called() { ! grep -qE -e "$1" "${CASE_DIR}/calls.log"; }
exists() { [ -e "$1" ]; }
absent() { [ ! -e "$1" ]; }
has_line() { [ -f "$1" ] && grep -qxF -e "$2" "$1"; }

# A configure call, with or without -G before -S (a fresh build tree gets none without ninja).
CONFIGURE='^cmake (.* )?-S '

new_case cross-no-toolchain "Linux --arch for another architecture needs a cross toolchain (repo-9)"
run_build --arch aarch64
check "stops" fails
check "names the missing toolchain" says "needs a cross toolchain: set CMAKE_TOOLCHAIN_FILE"
check "before any checkout" not_called '^git '
check "before any configure" not_called "${CONFIGURE}"
check "installs nothing" absent "${ROOT}/aarch64-unknown-linux-gnu"

new_case cross-toolchain "Linux --arch with a cross toolchain passes it to CMake and records it (repo-9)"
S_TOOLCHAIN="${CASE_DIR}/aarch64-linux-gnu.cmake"
: >"${S_TOOLCHAIN}"
S_CXX_TARGET="aarch64-linux-gnu" S_ARCHIVE_ARCH="aarch64"
run_build --arch aarch64
STAMP="${ROOT}/aarch64-unknown-linux-gnu/kinolift-ncnn-build.txt"
check "succeeds" succeeds
check "configures with the toolchain file" called_with "-DCMAKE_TOOLCHAIN_FILE=${S_TOOLCHAIN}"
check "stamp: triple" has_line "${STAMP}" "triple=aarch64-unknown-linux-gnu"
check "stamp: toolchain file" has_line "${STAMP}" "toolchain_file=${S_TOOLCHAIN}"
check "stamp: compiler target" has_line "${STAMP}" "cxx_target=aarch64-linux-gnu"
check "stamp: libraries, no trailing space (repo-10)" has_line "${STAMP}" "libs=libglslang.a libncnn.a"
check "stamp: C++ standard library" has_line "${STAMP}" "cxx_stdlib=libstdc++"
check "licences installed" exists "${ROOT}/aarch64-unknown-linux-gnu/share/licenses/ncnn/LICENSE.txt"

printf '\n%s\n' "An up-to-date install needs no checkout and builds nothing (repo-11)"
mv "${ROOT}/src" "${ROOT}/src.moved"
run_build --arch aarch64
check "succeeds" succeeds
check "reports it up to date" says "up to date"
check "never calls git" not_called '^git '
check "never calls cmake" not_called '^cmake '

printf '\n%s\n' "A different compiler target is a different configuration (repo-9)"
S_CXX_TARGET="aarch64-linux-musl"
run_build --arch aarch64
check "rebuilds" called "${CONFIGURE}"
check "stamp: the new compiler target" has_line "${STAMP}" "cxx_target=aarch64-linux-musl"
check "keeps the previous install" exists "${ROOT}/aarch64-unknown-linux-gnu.previous/kinolift-ncnn-build.txt"

new_case cross-wrong-arch "An archive for the wrong architecture is never installed (repo-9)"
S_TOOLCHAIN="${CASE_DIR}/not-really-cross.cmake"
: >"${S_TOOLCHAIN}"
S_CXX_TARGET="aarch64-linux-gnu" S_ARCHIVE_ARCH="x86_64"
run_build --arch aarch64
check "stops" fails
check "names both architectures" says "was built for x86_64, not aarch64"
check "never installs" not_called '^cmake --install'
check "no install" absent "${ROOT}/aarch64-unknown-linux-gnu"
check "no partial install" absent "${ROOT}/aarch64-unknown-linux-gnu.partial"

new_case no-libraries "An install without static libraries stops with a message (repo-10)"
S_INSTALL_LIBS=0
run_build
check "stops" fails
check "says why" says "no static libraries were installed into"
check "leaves the partial install for inspection" exists "${ROOT}/x86_64-unknown-linux-gnu.partial/lib"
check "no install" absent "${ROOT}/x86_64-unknown-linux-gnu"

printf '\n%s\n' "The partial install from that failure stops the next run before any work (repo-11)"
run_build
check "stops" fails
check "names the stale directory" says "stale ${ROOT}/x86_64-unknown-linux-gnu.partial"
check "before any checkout" not_called '^git '
check "before any configure" not_called "${CONFIGURE}"

new_case libcxx-gcc "libc++ needs clang (ncnn-12)"
run_build --cxx-stdlib libc++
check "stops" fails
check "says so" says "--cxx-stdlib libc++ needs clang"
check "before any checkout" not_called '^git '

new_case libcxx-clang "libc++ with clang reaches CMake and the stamp (ncnn-12)"
S_CXX_KIND="clang"
run_build --cxx-stdlib libc++
STAMP="${ROOT}/x86_64-unknown-linux-gnu/kinolift-ncnn-build.txt"
check "succeeds" succeeds
check "compiles ncnn with -stdlib=libc++" called_with "-stdlib=libc++"
check "stamp: the library ncnn was compiled against" has_line "${STAMP}" "cxx_stdlib=libc++"
check "stamp: the request" has_line "${STAMP}" "cxx_stdlib_request=libc++"

new_case native "A native Linux build records the default library and no toolchain"
run_build
STAMP="${ROOT}/x86_64-unknown-linux-gnu/kinolift-ncnn-build.txt"
check "succeeds" succeeds
check "configures without a toolchain file" not_called 'CMAKE_TOOLCHAIN_FILE'
check "stamp: C++ standard library" has_line "${STAMP}" "cxx_stdlib=libstdc++"
check "stamp: no toolchain file" has_line "${STAMP}" "toolchain_file="
check "stamp: compiler target" has_line "${STAMP}" "cxx_target=x86_64-linux-gnu"
check "stamp: the patch pins from SHA256SUMS, in order (ncnn-1 review)" has_line "${STAMP}" "patches=${PATCH_PINS}"

printf '\n%s\n' "An install built from other revisions of the patches is rebuilt (ncnn-1 review)"
sed "s/^patches=.*/patches=${PATCH_PINS%%,*},6a16db1f7a0e27d8cf11e3b3bd0747ce166dcda933f810cc056bb8fd058c71d3/" \
    "${STAMP}" >"${STAMP}.edited" && mv "${STAMP}.edited" "${STAMP}"
run_build
check "succeeds" succeeds
check "rebuilds" called "${CONFIGURE}"
check "stamp: the pinned patches again" has_line "${STAMP}" "patches=${PATCH_PINS}"

new_case crlf-sums "SHA256SUMS with CRLF line ends and a byte order mark reads the same (ncnn-1 review)"
SUMS="${CASE_DIR}/repo/tools/ncnn/patches/SHA256SUMS"
{ printf '\357\273\277'; sed 's/$/\r/' "${NCNN_TOOLS}/patches/SHA256SUMS"; } >"${SUMS}"
run_build
STAMP="${ROOT}/x86_64-unknown-linux-gnu/kinolift-ncnn-build.txt"
check "succeeds" succeeds
check "stamp: the same patch pins" has_line "${STAMP}" "patches=${PATCH_PINS}"
cp "${NCNN_TOOLS}/patches/SHA256SUMS" "${SUMS}"
run_build
check "the same fingerprint as with LF: up to date" says "up to date"

new_case missing-sums "Without SHA256SUMS nothing is built (ncnn-1 review)"
mv "${CASE_DIR}/repo/tools/ncnn/patches/SHA256SUMS" "${CASE_DIR}/SHA256SUMS.moved"
run_build
check "stops" fails
check "names the file" says "missing tools/ncnn/patches/SHA256SUMS"
check "before any checkout" not_called '^git '

new_case malformed-sums "A malformed SHA256SUMS line stops the build (ncnn-1 review)"
printf '0005-reversed.patch  %s\n' "${PATCH_PINS%%,*}" >>"${CASE_DIR}/repo/tools/ncnn/patches/SHA256SUMS"
run_build
check "stops" fails
check "names the line" says "SHA256SUMS line 5 is not '<sha256>  <name>.patch'"
check "before any checkout" not_called '^git '

new_case uppercase-sums "Pins in uppercase hex are refused, not compared case-blind (ncnn-1 review)"
SUMS="${CASE_DIR}/repo/tools/ncnn/patches/SHA256SUMS"
tr 'abcdef' 'ABCDEF' <"${NCNN_TOOLS}/patches/SHA256SUMS" >"${SUMS}"
run_build
check "stops" fails
check "names the first line" says "SHA256SUMS line 1 is not"

new_case duplicate-sums "A patch listed twice stops the build (ncnn-1 review)"
head -n 1 "${NCNN_TOOLS}/patches/SHA256SUMS" >>"${CASE_DIR}/repo/tools/ncnn/patches/SHA256SUMS"
run_build
check "stops" fails
check "names the patch" says "lists 0001-vulkan-pending-dispatch-threshold.patch twice"
check "before any checkout" not_called '^git '

printf '\n%s\n' "The scripts hold no patch pins of their own: SHA256SUMS is the only list (ncnn-1 review)"
no_sha256() { ! grep -qE '[0123456789abcdef]{64}' "$1"; }
check "build.sh" no_sha256 "${BUILD_SH}"
check "build.ps1" no_sha256 "${NCNN_TOOLS}/build.ps1"

new_case edited-patch "A patch that does not match its pin stops the build"
printf '\n' >>"${CASE_DIR}/repo/tools/ncnn/patches/0001-vulkan-pending-dispatch-threshold.patch"
run_build
check "stops" fails
check "names the patch" says "0001-vulkan-pending-dispatch-threshold.patch has SHA-256"
check "names the pin file" says "but tools/ncnn/patches/SHA256SUMS pins"
check "before any checkout" not_called '^git '

new_case unlisted-patch "A patch that SHA256SUMS does not list stops the build"
printf 'diff --git a/x b/x\n' >"${CASE_DIR}/repo/tools/ncnn/patches/0099-unlisted.patch"
run_build
check "stops" fails
check "names the patch" says "0099-unlisted.patch is not listed in tools/ncnn/patches/SHA256SUMS"
check "before any checkout" not_called '^git '

new_case source-only "--source-only fetches and patches the source and builds nothing (repo-2)"
# The stubs without cmake: --source-only must not need it.
mkdir -p "${CASE_DIR}/stubs"
for tool in uname git c++ readelf; do
    ln -s "${STUBS}/${tool}" "${CASE_DIR}/stubs/${tool}"
done
S_STUBS="${CASE_DIR}/stubs"
run_script --source-only
if PATH="/usr/bin:/bin" command -v cmake >/dev/null 2>&1; then
    check "succeeds" succeeds
    not_checked "without cmake on PATH" "this machine has a cmake in /usr/bin or /bin"
else
    check "succeeds without cmake on PATH" succeeds
fi
check "clones the pinned tag" called_with "clone --quiet --depth 1 --branch ${NCNN_TAG} "
check "fetches glslang" called_with "submodule update --quiet --init --depth 1 glslang"
check "applies the patches" exists "${ROOT}/src/.stub-patched"
check "says where the source is" says "source ready in ${ROOT}/src"
no_partial_checkout() {
    local path
    for path in "${ROOT}"/src.partial.*; do
        if [ -e "${path}" ]; then return 1; fi
    done
}
check "leaves no partial checkout" no_partial_checkout
check "configures nothing" not_called "${CONFIGURE}"
check "installs nothing" absent "${ROOT}/x86_64-unknown-linux-gnu"
check "no build tree" absent "${ROOT}/build"

printf '\n%s\n' "--source-only again keeps the patched source (repo-2)"
run_script --source-only
check "succeeds" succeeds
check "accepts the patched checkout" says "source ok: ${ROOT}/src"
check "does not clone again" not_called '^git .* clone '

printf '\n%s\n' "A build after --source-only uses that source (repo-2)"
S_STUBS="${STUBS}"
run_build
check "succeeds" succeeds
check "does not clone again" not_called '^git .* clone '
check "builds" called "${CONFIGURE}"

new_case source-only-options "--source-only takes none of the build options (repo-2)"
refused() {
    fails && says "--source-only fetches and patches the source and builds nothing" && not_called '^git '
}
for option in --force --universal --lto "--arch x86_64" "--jobs 2" "--cxx-stdlib libc++"; do
    # shellcheck disable=SC2086 # an option, or an option and its value
    run_script --source-only ${option}
    check "${option}: refused before any checkout" refused
done
run_script --force --source-only
check "--force before --source-only: refused as well" refused

new_case source-only-edited-patch "--source-only checks the patch pins first (repo-2)"
printf '\n' >>"${CASE_DIR}/repo/tools/ncnn/patches/0001-vulkan-pending-dispatch-threshold.patch"
run_script --source-only
check "stops" fails
check "names the patch" says "0001-vulkan-pending-dispatch-threshold.patch has SHA-256"
check "before any checkout" not_called '^git '

printf '\n%d checks, %d failed. Work directory (kept): %s\n' "${CHECKS}" "${FAILURES}" "${WORK}"
[ "${FAILURES}" -eq 0 ]
