#!/usr/bin/env bash
# Build the pinned Tencent ncnn release, with Kinolift's patches, as a static library for
# kinolift-ncnn-sys.
#
#   tools/ncnn/build.sh                       # host target (arm64/x86_64 macOS, x86_64/aarch64 Linux)
#   tools/ncnn/build.sh --universal           # macOS: both aarch64- and x86_64-apple-darwin installs
#   tools/ncnn/build.sh --arch x86_64         # macOS: build the other architecture. Linux: only with
#                                             # a cross toolchain named by CMAKE_TOOLCHAIN_FILE
#   tools/ncnn/build.sh --cxx-stdlib libc++   # Linux with clang: build against libc++
#   tools/ncnn/build.sh --force               # rebuild even if the install stamp matches
#   tools/ncnn/build.sh --lto                 # embed LLVM bitcode (only if the final link uses the same clang)
#   tools/ncnn/build.sh --jobs 8              # parallel build jobs (default: all cores)
#   tools/ncnn/build.sh --source-only         # fetch and patch the source, build nothing
#
# Idempotent: an install is skipped when its stamp file records the same tag, commit, patches and
# configuration, and the source is fetched only when something has to be built (or --source-only
# asks for it). The checkout is accepted in exactly two states, the pinned commit or the pinned
# commit with every patch in tools/ncnn/patches applied (applied here when missing); anything else
# stops the build.
#
# --source-only leaves third_party/ncnn/<tag>/src as a build would (a shallow fetch of the pinned
# ncnn and glslang, verified, with every patch applied) and exits without building or touching
# any install. It needs git but neither CMake nor a compiler; the build options do not apply to
# it, and giving one is an error.
# The source is what tools/ncnn/tests/windows-compile.sh and kinolift-hw's ncnn drift tests read,
# for example after CI restored only a cached install.
#
# Output: third_party/ncnn/<tag>/<rust-target-triple>/{include,lib,share/licenses,kinolift-ncnn-build.txt}
# kinolift-ncnn-sys/build.rs finds it there (or wherever KINOLIFT_NCNN_DIR points).
#
# Works with the bash 3.2 that ships with macOS (no associative arrays, no mapfile).

set -euo pipefail

# ---------------------------------------------------------------------------------------------
# Pins. Verified on 2026-12-20:
#   git ls-remote https://github.com/Tencent/ncnn.git refs/tags/20261020
#     -> 7e36d25cb153092ba87a60530455c7376fedf452 (lightweight tag, so this is the commit)
#   git ls-tree 7e36d25 glslang
#     -> 780b6a209132dc74e99458f62ebe5fa7e57c41cf (nihui/glslang fork used by ncnn)
# Release page: https://github.com/Tencent/ncnn/releases/tag/20261020
# ---------------------------------------------------------------------------------------------
readonly NCNN_TAG="20261020"
readonly NCNN_COMMIT="7e36d25cb153092ba87a60530455c7376fedf452"
readonly GLSLANG_COMMIT="780b6a209132dc74e99458f62ebe5fa7e57c41cf"
readonly NCNN_REPO="https://github.com/Tencent/ncnn.git"
# Bump when the CMake configuration below changes, so stale installs are rebuilt.
readonly CONFIG_REVISION="3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PATCH_DIR="${SCRIPT_DIR}/patches"
# Kinolift's patches to ncnn are pinned in tools/ncnn/patches/SHA256SUMS (see "Patches" below).
PATCH_SUMS="${PATCH_DIR}/SHA256SUMS"
NCNN_ROOT="${REPO_ROOT}/third_party/ncnn/${NCNN_TAG}"
SRC_DIR="${NCNN_ROOT}/src"

FORCE=0
SOURCE_ONLY=0
UNIVERSAL=0
LTO=0
ARCH=""
JOBS=""
CXX_STDLIB="default"

log() { printf '[ncnn-build] %s\n' "$*" >&2; }
die() { printf '[ncnn-build] error: %s\n' "$*" >&2; exit 1; }

usage() {
    # The comment block at the top of this file, without its leading "# ".
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"
    exit "${1:-0}"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --force) FORCE=1 ;;
        --source-only) SOURCE_ONLY=1 ;;
        --universal) UNIVERSAL=1 ;;
        --lto) LTO=1 ;;
        --arch) shift; [ $# -gt 0 ] || die "--arch needs a value (arm64, aarch64 or x86_64)"; ARCH="$1" ;;
        --jobs|-j) shift; [ $# -gt 0 ] || die "--jobs needs a value"; JOBS="$1" ;;
        --cxx-stdlib) shift; [ $# -gt 0 ] || die "--cxx-stdlib needs a value (libstdc++ or libc++)"; CXX_STDLIB="$1" ;;
        -h|--help) usage 0 ;;
        *) printf 'unknown argument: %s\n\n' "$1" >&2; usage 2 ;;
    esac
    shift
done

# The source alone is the same for every target and configuration, so the build options would
# be silently meaningless with --source-only.
if [ "${SOURCE_ONLY}" -eq 1 ] && { [ "${FORCE}${UNIVERSAL}${LTO}" != "000" ] || [ -n "${ARCH}${JOBS}" ] \
    || [ "${CXX_STDLIB}" != "default" ]; }; then
    die "--source-only fetches and patches the source and builds nothing, so it takes none of the build options (--force, --universal, --arch, --lto, --jobs, --cxx-stdlib)"
fi

need() { command -v "$1" >/dev/null 2>&1 || die "'$1' is required but not on PATH"; }
need git
[ "${SOURCE_ONLY}" -eq 1 ] || need cmake

OS="$(uname -s)"
HOST_ARCH="$(uname -m)"
CXX_FOR_CHECKS="${CXX:-c++}"

if [ -z "${JOBS}" ] && [ "${SOURCE_ONLY}" -eq 0 ]; then
    if [ "${OS}" = "Darwin" ]; then JOBS="$(sysctl -n hw.ncpu)"; else JOBS="$(nproc 2>/dev/null || echo 4)"; fi
fi

GENERATOR_ARGS=()
if command -v ninja >/dev/null 2>&1; then GENERATOR_ARGS=(-G Ninja); fi

normalize_arch() {
    case "$1" in
        arm64|aarch64) echo "aarch64" ;;
        x86_64|amd64) echo "x86_64" ;;
        *) echo "$1" ;;
    esac
}

# ---------------------------------------------------------------------------------------------
# C++ standard library. ncnn's archives, the kinolift-ncnn-sys shim and the final link must all
# use the same one; the stamp records it and kinolift-ncnn-sys/build.rs follows the stamp.
# ---------------------------------------------------------------------------------------------
cxx_is_clang() {
    # Not a pipe: under pipefail the compiler's SIGPIPE, after grep -q stops at the first match,
    # would turn a match into a failure.
    grep -qi 'clang' < <("${CXX_FOR_CHECKS}" --version 2>/dev/null)
}

case "${CXX_STDLIB}" in
    default) ;;
    libc++)
        if [ "${OS}" = "Linux" ] && ! cxx_is_clang; then
            die "--cxx-stdlib libc++ needs clang (GCC cannot build against libc++): set CC=clang CXX=clang++ and re-run"
        fi ;;
    libstdc++)
        [ "${OS}" != "Darwin" ] || die "--cxx-stdlib libstdc++ is not available on macOS; Apple's toolchain uses libc++" ;;
    *) die "--cxx-stdlib must be libstdc++ or libc++, not '${CXX_STDLIB}'" ;;
esac

# The -stdlib= flag for the requested library, if the compiler needs one.
stdlib_flag() {
    case "${CXX_STDLIB}" in
        libc++) [ "${OS}" = "Darwin" ] || echo "-stdlib=libc++" ;;
        libstdc++) if cxx_is_clang; then echo "-stdlib=libstdc++"; fi ;;
    esac
}

# Which standard library a compiler really uses with the flags given: libc++, libstdc++ or unknown.
detect_cxx_stdlib() {
    local compiler="$1" flags="$2" macros
    # shellcheck disable=SC2086 # flags is a list of words on purpose
    macros="$(printf '#include <cstddef>\n' | "${compiler}" ${flags} -x c++ -E -dM - 2>/dev/null || true)"
    case "${macros}" in
        *_LIBCPP_VERSION*) echo "libc++" ;;
        *__GLIBCXX__*) echo "libstdc++" ;;
        *) echo "unknown" ;;
    esac
}

# ---------------------------------------------------------------------------------------------
# Patches. tools/ncnn/patches/SHA256SUMS pins each one by SHA-256, one line per patch in the order
# they are applied, in sha256sum's format ("<sha256>  <file>", so `sha256sum -c SHA256SUMS` checks
# them too). It is the only list: build.ps1 and kinolift-ncnn-sys/build.rs read the same file. The
# pins go into every install's fingerprint and stamp, so a changed patch rebuilds every install,
# and build.rs refuses an install whose stamp records other patches. Each patch file explains what
# it changes and why.
# ---------------------------------------------------------------------------------------------

# Reads SHA256SUMS into PATCHES, as "<file>:<sha256>" entries in order of application. A CR at
# the end of a line and a UTF-8 byte order mark are tolerated; anything else malformed stops.
read_patch_pins() {
    local line number=0 entry
    # Character lists, not ranges: what a range such as a-f covers depends on the locale.
    local re='^([0123456789abcdef]{64}) [ *]([ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-]+\.patch)$'
    [ -f "${PATCH_SUMS}" ] || die "missing tools/ncnn/patches/SHA256SUMS, the SHA-256 pins of the patches in the order they apply"
    PATCHES=()
    while IFS= read -r line || [ -n "${line}" ]; do
        number=$((number + 1))
        line="${line%$'\r'}"
        [ "${number}" -ne 1 ] || line="${line#$'\xef\xbb\xbf'}"
        [ -n "${line}" ] || continue
        [[ "${line}" =~ ${re} ]] || die "tools/ncnn/patches/SHA256SUMS line ${number} is not '<sha256>  <name>.patch' (lowercase hex, two spaces): ${line}"
        for entry in ${PATCHES[@]+"${PATCHES[@]}"}; do
            [ "${entry%%:*}" != "${BASH_REMATCH[2]}" ] || die "tools/ncnn/patches/SHA256SUMS lists ${BASH_REMATCH[2]} twice"
        done
        PATCHES+=("${BASH_REMATCH[2]}:${BASH_REMATCH[1]}")
    done <"${PATCH_SUMS}"
    [ "${#PATCHES[@]}" -gt 0 ] || die "tools/ncnn/patches/SHA256SUMS lists no patches"
}
read_patch_pins
readonly PATCHES

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{ print $1 }'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{ print $1 }'
    else
        die "sha256sum or shasum is required to verify tools/ncnn/patches"
    fi
}

patch_name() { printf '%s\n' "${1%%:*}"; }
patch_sha() { printf '%s\n' "${1##*:}"; }

# Every listed patch must exist with its pinned hash, and every patch in the directory must be
# listed, so a patch can be neither edited nor added without the pin (and the fingerprint) moving.
check_patch_pins() {
    local entry name want have file listed
    for entry in "${PATCHES[@]}"; do
        name="$(patch_name "${entry}")"
        want="$(patch_sha "${entry}")"
        [ -f "${PATCH_DIR}/${name}" ] || die "missing patch tools/ncnn/patches/${name}"
        have="$(sha256_of "${PATCH_DIR}/${name}")"
        [ "${have}" = "${want}" ] || die "tools/ncnn/patches/${name} has SHA-256 ${have}, but tools/ncnn/patches/SHA256SUMS pins ${want}. If the patch changed on purpose, update its line there (shasum -a 256 or sha256sum prints it)."
    done
    for file in "${PATCH_DIR}"/*.patch; do
        [ -e "${file}" ] || continue
        listed=0
        for entry in "${PATCHES[@]}"; do
            if [ "$(patch_name "${entry}")" = "${file##*/}" ]; then listed=1; fi
        done
        [ "${listed}" -eq 1 ] || die "tools/ncnn/patches/${file##*/} is not listed in tools/ncnn/patches/SHA256SUMS; add its line (its SHA-256 and name) where it applies in the series"
    done
}

# The patch files in order, as an array (the repository path may contain spaces).
PATCH_FILES=()
for patch_entry in "${PATCHES[@]}"; do
    PATCH_FILES+=("${PATCH_DIR}/$(patch_name "${patch_entry}")")
done
unset patch_entry
readonly PATCH_FILES

patch_fingerprint() {
    local entry out=""
    for entry in "${PATCHES[@]}"; do
        out="${out:+${out},}$(patch_sha "${entry}")"
    done
    printf '%s\n' "${out}"
}

# Prints the id of the tree the checkout must have once patched: the pinned commit with every
# patch applied, computed in a scratch index so neither the working tree nor its index changes.
patched_tree() {
    local repo="$1" scratch tree status=0
    scratch="$(mktemp -d "${TMPDIR:-/tmp}/kinolift-ncnn-patch.XXXXXX")"
    {
        GIT_INDEX_FILE="${scratch}/index" git -C "${repo}" read-tree "${NCNN_COMMIT}" &&
        # One git apply call for the whole series: it applies all of it or nothing.
        GIT_INDEX_FILE="${scratch}/index" git -C "${repo}" apply --cached "${PATCH_FILES[@]}" &&
        tree="$(GIT_INDEX_FILE="${scratch}/index" git -C "${repo}" write-tree)"
    } >/dev/null 2>&1 || status=1
    if [ -e "${scratch}/index" ]; then rm -f "${scratch}/index"; fi
    rmdir "${scratch}" 2>/dev/null || log "warning: could not remove the scratch directory ${scratch}"
    [ "${status}" -eq 0 ] || return 1
    printf '%s\n' "${tree}"
}

# Prints pristine (the pinned commit), patched (the pinned commit with every patch applied) or
# other (anything else: another commit, a moved submodule, untracked files, local edits).
source_state() {
    local repo="$1" tree
    [ "$(git -C "${repo}" rev-parse HEAD 2>/dev/null || true)" = "${NCNN_COMMIT}" ] || { echo other; return; }
    [ "$(git -C "${repo}/glslang" rev-parse HEAD 2>/dev/null || true)" = "${GLSLANG_COMMIT}" ] || { echo other; return; }
    # The submodule pointer recorded in the superproject must agree with our pin as well.
    [ "$(git -C "${repo}" ls-tree HEAD glslang | awk '{ print $3 }')" = "${GLSLANG_COMMIT}" ] || { echo other; return; }
    [ -z "$(git -C "${repo}/glslang" status --porcelain 2>/dev/null)" ] || { echo other; return; }
    [ -z "$(git -C "${repo}" ls-files --others --exclude-standard 2>/dev/null)" ] || { echo other; return; }
    if git -C "${repo}" diff --quiet HEAD -- 2>/dev/null; then echo pristine; return; fi
    tree="$(patched_tree "${repo}")" || { echo other; return; }
    if git -C "${repo}" diff --quiet "${tree}" -- 2>/dev/null; then echo patched; else echo other; fi
}

apply_patches() {
    local repo="$1"
    log "applying Kinolift's patches to ${repo}"
    # One git apply call for the whole series: it applies all of it or nothing.
    git -C "${repo}" apply "${PATCH_FILES[@]}" \
        || die "the patches in tools/ncnn/patches do not apply to ${repo}; nothing was changed"
    [ "$(source_state "${repo}")" = "patched" ] || die "patching ${repo} did not produce the expected tree"
}

# ---------------------------------------------------------------------------------------------
# Source checkout: shallow clone of the tag, verify the commit, the glslang submodule, patch.
# ---------------------------------------------------------------------------------------------
prepare_source() {
    if [ -d "${SRC_DIR}" ]; then
        case "$(source_state "${SRC_DIR}")" in
            patched)
                log "source ok: ${SRC_DIR} @ ${NCNN_COMMIT} with Kinolift's patches"
                return 0 ;;
            pristine)
                apply_patches "${SRC_DIR}"
                return 0 ;;
            *)
                die "existing checkout ${SRC_DIR} is neither ncnn ${NCNN_COMMIT} (glslang ${GLSLANG_COMMIT}) nor that commit with exactly the patches in tools/ncnn/patches. Move it aside (do not delete work you need) and re-run." ;;
        esac
    fi

    mkdir -p "${NCNN_ROOT}"
    local tmp="${NCNN_ROOT}/src.partial.$$"
    if [ -e "${tmp}" ]; then die "temporary path ${tmp} already exists"; fi
    log "cloning ${NCNN_REPO} tag ${NCNN_TAG} into ${tmp}"
    git -c advice.detachedHead=false clone --quiet --depth 1 --branch "${NCNN_TAG}" "${NCNN_REPO}" "${tmp}"
    local head
    head="$(git -C "${tmp}" rev-parse HEAD)"
    [ "${head}" = "${NCNN_COMMIT}" ] || die "tag ${NCNN_TAG} resolved to ${head}, expected ${NCNN_COMMIT}. The upstream tag moved; refusing to build."

    log "fetching glslang submodule (pinned ${GLSLANG_COMMIT})"
    if ! git -C "${tmp}" submodule update --quiet --init --depth 1 glslang; then
        log "shallow submodule fetch failed, retrying with full history"
        git -C "${tmp}" submodule update --quiet --init glslang
    fi
    [ "$(source_state "${tmp}")" = "pristine" ] || die "fresh checkout ${tmp} failed verification"
    apply_patches "${tmp}"
    mv "${tmp}" "${SRC_DIR}"
    log "source verified and patched: ncnn ${NCNN_COMMIT}, glslang ${GLSLANG_COMMIT}"
}

# ---------------------------------------------------------------------------------------------
# Target triples (Rust naming, so build.rs can find the install by $TARGET).
# ---------------------------------------------------------------------------------------------
triple_for() {
    # $1 = arch as reported by uname -m or passed via --arch
    local arch="$1"
    case "${OS}" in
        Darwin)
            case "${arch}" in
                arm64|aarch64) echo "aarch64-apple-darwin" ;;
                x86_64) echo "x86_64-apple-darwin" ;;
                *) die "unsupported macOS architecture: ${arch}" ;;
            esac ;;
        Linux)
            case "${arch}" in
                x86_64|amd64) echo "x86_64-unknown-linux-gnu" ;;
                aarch64|arm64) echo "aarch64-unknown-linux-gnu" ;;
                *) die "unsupported Linux architecture: ${arch}" ;;
            esac ;;
        *) die "unsupported OS ${OS}; on Windows use tools/ncnn/build.ps1" ;;
    esac
}

apple_arch_for() {
    case "$1" in
        aarch64-apple-darwin) echo "arm64" ;;
        x86_64-apple-darwin) echo "x86_64" ;;
    esac
}

# Rust's default deployment targets (rustc --print deployment-target): 11.0 for arm64, 10.12 for
# x86_64. Matching them avoids "built for newer macOS version" linker warnings. An explicit
# MACOSX_DEPLOYMENT_TARGET in the environment wins, as it does for rustc.
deployment_target_for() {
    if [ -n "${MACOSX_DEPLOYMENT_TARGET:-}" ]; then echo "${MACOSX_DEPLOYMENT_TARGET}"; return; fi
    case "$1" in
        aarch64-apple-darwin) echo "11.0" ;;
        x86_64-apple-darwin) echo "10.12" ;;
    esac
}

# The target the C++ compiler builds for. On Linux this is what decides the architecture of the
# archives (there is no -arch switch), so it belongs in the fingerprint. On macOS the architecture
# comes from CMAKE_OSX_ARCHITECTURES, and -dumpmachine would add the OS version.
compiler_target() {
    if [ "${OS}" = "Linux" ]; then
        "${CXX_FOR_CHECKS}" -dumpmachine 2>/dev/null || echo "unknown"
    else
        echo "n/a"
    fi
}

config_fingerprint() {
    # Everything that changes the produced binaries goes here.
    local triple="$1"
    printf 'tag=%s\ncommit=%s\nglslang=%s\nconfig_revision=%s\npatches=%s\ntriple=%s\nlto=%s\ndeployment_target=%s\ncxx_stdlib_request=%s\ncxx_target=%s\ntoolchain_file=%s\n' \
        "${NCNN_TAG}" "${NCNN_COMMIT}" "${GLSLANG_COMMIT}" "${CONFIG_REVISION}" "$(patch_fingerprint)" \
        "${triple}" "${LTO}" "$(deployment_target_for "${triple}")" "${CXX_STDLIB}" \
        "$(compiler_target)" "${CMAKE_TOOLCHAIN_FILE:-}"
}

stamp_matches() {
    local dir="$1" triple="$2"
    [ -f "${dir}/kinolift-ncnn-build.txt" ] || return 1
    # The stamp starts with the fingerprint; compare only that block.
    local want have
    want="$(config_fingerprint "${triple}")"
    have="$(head -n "$(printf '%s\n' "${want}" | wc -l | tr -d ' ')" "${dir}/kinolift-ncnn-build.txt")"
    [ "${want}" = "${have}" ]
}

# The architecture of the objects in a static archive: arm64/x86_64 on macOS (lipo's names),
# aarch64/x86_64 on Linux, or unknown when no tool can tell.
archive_arch() {
    local lib="$1" out=""
    if [ "${OS}" = "Darwin" ]; then
        lipo -archs "${lib}" 2>/dev/null || echo "unknown"
        return
    fi
    if command -v readelf >/dev/null 2>&1; then
        # awk reads to the end rather than exiting at the first match: an archive has a header per
        # member, and a reader that quits early kills the writer with SIGPIPE, a failure under
        # pipefail.
        out="$(readelf -h "${lib}" 2>/dev/null | awk '/Machine:/ && !n { print; n = 1 }')"
    elif command -v llvm-readelf >/dev/null 2>&1; then
        out="$(llvm-readelf -h "${lib}" 2>/dev/null | awk '/Machine:/ && !n { print; n = 1 }')"
    elif command -v objdump >/dev/null 2>&1; then
        out="$(objdump -f "${lib}" 2>/dev/null | awk '/architecture:/ && !n { print; n = 1 }')"
    fi
    case "${out}" in
        *X86-64*|*x86-64*) echo "x86_64" ;;
        *AArch64*|*aarch64*) echo "aarch64" ;;
        *) echo "unknown" ;;
    esac
}

check_archive_arch() {
    local lib="$1" triple="$2" want have
    if [ "${OS}" = "Darwin" ]; then want="$(apple_arch_for "${triple}")"; else want="${triple%%-*}"; fi
    have="$(archive_arch "${lib}")"
    if [ "${have}" = "unknown" ]; then
        log "warning: could not check the architecture of ${lib} (no lipo, readelf or objdump)"
        return 0
    fi
    [ "${have}" = "${want}" ] || die "${lib} was built for ${have}, not ${want} (${triple}). Check CMAKE_TOOLCHAIN_FILE, CC and CXX; nothing was installed."
}

cmake_cache_value() {
    # $1 = CMakeCache.txt, $2 = variable name
    [ -f "$1" ] || return 0
    awk -F= -v key="$2" 'index($1, key ":") == 1 { sub(/^[^=]*=/, ""); print; exit }' "$1"
}

# An interrupted install (cmake --install or finalize_install cut short, or an install without
# libraries left for inspection) has to be looked at by a person, before any other work.
check_no_partial() {
    local install_dir="$1"
    if [ -e "${install_dir}.partial" ]; then
        die "stale ${install_dir}.partial exists from an interrupted or failed run; look at it, move it aside and re-run"
    fi
}

build_one() {
    local triple="$1"
    local install_dir="${NCNN_ROOT}/${triple}"
    local build_dir="${NCNN_ROOT}/build/${triple}"

    check_no_partial "${install_dir}"

    local generator_args=(${GENERATOR_ARGS[@]+"${GENERATOR_ARGS[@]}"})
    local cached_generator
    cached_generator="$(cmake_cache_value "${build_dir}/CMakeCache.txt" CMAKE_GENERATOR)"
    if [ -n "${cached_generator}" ]; then
        # A build tree keeps the generator it was configured with (ninja may have been installed
        # or removed since); asking CMake for another one fails.
        generator_args=(-G "${cached_generator}")
    fi

    local cflags="-ffunction-sections -fdata-sections"
    local cxxflags="${cflags}"
    local stdlib
    stdlib="$(stdlib_flag)"
    if [ -n "${stdlib}" ]; then cxxflags="${cxxflags} ${stdlib}"; fi
    # "${array[@]+...}": bash < 4.4 (macOS ships 3.2) treats expanding an empty array as an
    # unbound variable under `set -u`, which would abort the build whenever ninja is absent.
    local cmake_args=(
        ${generator_args[@]+"${generator_args[@]}"}
        -S "${SRC_DIR}"
        -B "${build_dir}"
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON
        -DNCNN_VERSION="${NCNN_TAG}"
        -DNCNN_SHARED_LIB=OFF
        -DNCNN_VULKAN=ON
        -DNCNN_SIMPLEVK=ON
        -DNCNN_SYSTEM_GLSLANG=OFF
        -DNCNN_OPENMP=ON
        -DNCNN_SIMPLEOMP=ON
        -DNCNN_THREADS=ON
        -DNCNN_C_API=ON
        -DNCNN_STDIO=ON
        -DNCNN_STRING=ON
        -DNCNN_VALIDATION=ON
        -DNCNN_RUNTIME_CPU=ON
        -DNCNN_INSTALL_SDK=ON
        -DNCNN_BUILD_TOOLS=OFF
        -DNCNN_BUILD_EXAMPLES=OFF
        -DNCNN_BUILD_BENCHMARK=OFF
        -DNCNN_BUILD_TESTS=OFF
        -DNCNN_PYTHON=OFF
        -DNCNN_ENABLE_LTO="$([ "${LTO}" -eq 1 ] && echo ON || echo OFF)"
        -DCMAKE_INSTALL_PREFIX="${install_dir}.partial"
        -DCMAKE_INSTALL_LIBDIR=lib
        -DCMAKE_C_FLAGS="${cflags}"
        -DCMAKE_CXX_FLAGS="${cxxflags}"
    )
    if [ -n "${CMAKE_TOOLCHAIN_FILE:-}" ]; then
        cmake_args+=(-DCMAKE_TOOLCHAIN_FILE="${CMAKE_TOOLCHAIN_FILE}")
    fi
    if [ "${OS}" = "Darwin" ]; then
        cmake_args+=(
            -DCMAKE_OSX_ARCHITECTURES="$(apple_arch_for "${triple}")"
            -DCMAKE_OSX_DEPLOYMENT_TARGET="$(deployment_target_for "${triple}")"
        )
        # No CMAKE_SYSTEM_PROCESSOR override is needed for the other architecture: ncnn picks its
        # SIMD family from CMAKE_OSX_ARCHITECTURES on Apple (CMakeLists.txt, NCNN_TARGET_ARCH).
    fi

    log "configuring ${triple} in ${build_dir}"
    cmake "${cmake_args[@]}" >"${NCNN_ROOT}/build-${triple}.configure.log" 2>&1 \
        || { tail -n 40 "${NCNN_ROOT}/build-${triple}.configure.log" >&2; die "cmake configure failed (full log: ${NCNN_ROOT}/build-${triple}.configure.log)"; }

    # The standard library the archives are compiled against, with the compiler CMake chose.
    local compiler cxx_stdlib
    compiler="$(cmake_cache_value "${build_dir}/CMakeCache.txt" CMAKE_CXX_COMPILER)"
    [ -n "${compiler}" ] || compiler="${CXX_FOR_CHECKS}"
    cxx_stdlib="$(detect_cxx_stdlib "${compiler}" "${stdlib}")"
    if [ "${CXX_STDLIB}" != "default" ] && [ "${cxx_stdlib}" != "${CXX_STDLIB}" ]; then
        die "${compiler} uses ${cxx_stdlib}, not the requested ${CXX_STDLIB}"
    fi

    log "building ${triple} with ${JOBS} jobs (log: ${NCNN_ROOT}/build-${triple}.log)"
    cmake --build "${build_dir}" --config Release --parallel "${JOBS}" >"${NCNN_ROOT}/build-${triple}.log" 2>&1 \
        || { tail -n 60 "${NCNN_ROOT}/build-${triple}.log" >&2; die "build failed (full log: ${NCNN_ROOT}/build-${triple}.log)"; }

    # A wrong architecture would otherwise only show up as a link error in a later cargo build.
    [ -f "${build_dir}/src/libncnn.a" ] || die "the build produced no ${build_dir}/src/libncnn.a"
    check_archive_arch "${build_dir}/src/libncnn.a" "${triple}"

    cmake --install "${build_dir}" --config Release >"${NCNN_ROOT}/install-${triple}.log" 2>&1 \
        || { tail -n 40 "${NCNN_ROOT}/install-${triple}.log" >&2; die "install failed"; }

    # Note: ncnn's CMake config links simplevk.tbd (a stub for @rpath/libvulkan.dylib) on Apple.
    # kinolift-ncnn-sys deliberately does not: its shim defines the weak vkGetInstanceProcAddr
    # that simplevk references, so no Kinolift binary depends on any Vulkan library.

    finalize_install "${install_dir}" "${triple}" "${compiler}" "${cxx_stdlib}"
}

# Copy the notices of everything that ends up statically linked into the install, so a packager
# (or kinolift-ncnn-sys's DEP_NCNN_LICENSES) finds them next to the libraries: ncnn is
# BSD-3-Clause and glslang mixes BSD-3-Clause, BSD-2-Clause, Apache-2.0, MIT-style and
# GPL-3.0-with-Bison-exception files, all of which require their notices in binary distributions.
install_licenses() {
    local dir="$1/share/licenses"
    mkdir -p "${dir}/ncnn" "${dir}/glslang"
    cp "${SRC_DIR}/LICENSE.txt" "${dir}/ncnn/LICENSE.txt"
    cp "${SRC_DIR}/glslang/LICENSE.txt" "${dir}/glslang/LICENSE.txt"
    if [ -d "${SRC_DIR}/glslang/LICENSES" ]; then
        mkdir -p "${dir}/glslang/LICENSES"
        cp "${SRC_DIR}/glslang/LICENSES/"*.txt "${dir}/glslang/LICENSES/"
    fi
}

finalize_install() {
    local install_dir="$1" triple="$2" compiler="$3" cxx_stdlib="$4"
    install_licenses "${install_dir}.partial"
    # A glob loop, not ls: under pipefail a failing ls would end the script before the message.
    local libs="" file
    for file in "${install_dir}.partial"/lib/*.a; do
        [ -e "${file}" ] || continue
        libs="${libs:+${libs} }${file##*/}"
    done
    [ -n "${libs}" ] || die "no static libraries were installed into ${install_dir}.partial/lib (left there for inspection; move it aside before re-running)"
    {
        config_fingerprint "${triple}"
        printf 'libs=%s\n' "${libs}"
        printf 'cxx_stdlib=%s\n' "${cxx_stdlib}"
        printf 'built_at=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        printf 'cmake=%s\n' "$(cmake --version | head -n 1)"
        printf 'cxx=%s\n' "$("${compiler}" --version 2>/dev/null | head -n 1)"
    } >"${install_dir}.partial/kinolift-ncnn-build.txt"

    # Swap the new install in. The previous one (if any) is kept as <triple>.previous so a bad
    # build can be rolled back by hand; nothing is deleted.
    if [ -d "${install_dir}" ]; then
        if [ -e "${install_dir}.previous" ]; then
            mv "${install_dir}.previous" "${install_dir}.previous.$(date +%Y%m%d%H%M%S)"
        fi
        mv "${install_dir}" "${install_dir}.previous"
    fi
    mv "${install_dir}.partial" "${install_dir}"
    log "installed ${install_dir} (${libs}; ${cxx_stdlib})"
}

up_to_date() {
    local install_dir="$1"
    # Copy the notices again when the source is at hand (cheap, and repairs a damaged install);
    # without it, the install must already have them.
    if [ -f "${SRC_DIR}/LICENSE.txt" ] && [ -f "${SRC_DIR}/glslang/LICENSE.txt" ]; then
        install_licenses "${install_dir}"
    elif [ ! -f "${install_dir}/share/licenses/ncnn/LICENSE.txt" ]; then
        die "${install_dir} has no share/licenses and the source is not here to copy them from; re-run with --force"
    fi
    log "up to date: ${install_dir}"
}

main() {
    check_patch_pins

    if [ "${SOURCE_ONLY}" -eq 1 ]; then
        prepare_source
        log "source ready in ${SRC_DIR}; nothing was built (--source-only)"
        return 0
    fi

    local triples=() single
    if [ "${UNIVERSAL}" -eq 1 ]; then
        [ "${OS}" = "Darwin" ] || die "--universal is only meaningful on macOS"
        triples=("aarch64-apple-darwin" "x86_64-apple-darwin")
    elif [ -n "${ARCH}" ]; then
        if [ "${OS}" = "Linux" ] && [ "$(normalize_arch "${ARCH}")" != "$(normalize_arch "${HOST_ARCH}")" ] \
            && [ -z "${CMAKE_TOOLCHAIN_FILE:-}" ]; then
            die "--arch ${ARCH} on a ${HOST_ARCH} Linux host needs a cross toolchain: set CMAKE_TOOLCHAIN_FILE (and CC/CXX) to one that targets $(normalize_arch "${ARCH}")"
        fi
        single="$(triple_for "${ARCH}")"
        triples=("${single}")
    else
        single="$(triple_for "${HOST_ARCH}")"
        triples=("${single}")
    fi

    # Decide what needs building before touching the source: an up-to-date install needs no
    # checkout at all (CI may cache only the installs).
    local triple pending=()
    for triple in "${triples[@]}"; do
        if [ "${FORCE}" -eq 0 ] && stamp_matches "${NCNN_ROOT}/${triple}" "${triple}"; then
            up_to_date "${NCNN_ROOT}/${triple}"
        else
            pending+=("${triple}")
        fi
    done

    if [ "${#pending[@]}" -gt 0 ]; then
        # Before the checkout too: a stale install would stop the build after it anyway.
        for triple in "${pending[@]}"; do
            check_no_partial "${NCNN_ROOT}/${triple}"
        done
        prepare_source
        for triple in "${pending[@]}"; do
            build_one "${triple}"
        done
    fi

    if [ "${UNIVERSAL}" -eq 1 ]; then
        log "universal app: cargo build --target aarch64-apple-darwin and --target x86_64-apple-darwin,"
        log "then lipo -create the two final executables. ncnn's platform.h is generated per"
        log "architecture (NCNN_ARM82*/NCNN_AVX* differ), so the archives are kept per triple."
    fi
    log "done. kinolift-ncnn-sys will pick the install up automatically for its target."
}

main
