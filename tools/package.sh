#!/usr/bin/env bash
# Package a release build of the kinolift CLI as a self-contained archive (macOS and Linux).
#
#   tools/package.sh --target aarch64-apple-darwin
#   tools/package.sh --target x86_64-unknown-linux-gnu --binary path/to/kinolift --out-dir dist
#
# Windows targets: tools/package.ps1.
#
# Input: a release build of kinolift for TARGET (default:
# ${CARGO_TARGET_DIR:-target}/TARGET/release/kinolift, as `tools/build-release.sh --target TARGET`
# builds it), plus what tools/bootstrap.sh provides: the ncnn install (for its licence notices),
# the model bundles listed in tools/package-models.txt, and on macOS MoltenVK from
# tools/moltenvk/fetch.sh.
#
# No folder of the build machine may be named in the archive. rustc writes source paths into the
# program, and tools/build-release.sh rewrites them (rustc --remap-path-prefix): the workspace to
# /kinolift, CARGO_TARGET_DIR to /target, CARGO_HOME to /cargo, the toolchain's rust-src folder to
# /rustc/COMMIT; C and C++ get -ffile-prefix-map=WORKSPACE=. and CARGO_HOME=/cargo. A plain
# `cargo build --release` leaves them in. Before the archive is written, tools/check-build-paths.py
# searches every staged file for this machine's folders (the workspace, HOME, CARGO_HOME,
# RUSTUP_HOME, the Rust sysroot, CARGO_TARGET_DIR, TMPDIR, RUNNER_TEMP), and the program also for
# anyone's home folder (/Users/NAME/, /home/NAME/, C:\Users\NAME\); any it finds are listed and
# fail the packaging.
#
# Output: OUT_DIR/kinolift-VERSION-TARGET.tar.gz and a .sha256 file next to it
# (default OUT_DIR: ${CARGO_TARGET_DIR:-target}/dist). VERSION is kinolift-cli's version.
#
# Archive layout (one top-level directory, kinolift-VERSION-TARGET/):
#   kinolift              the program
#   libMoltenVK.dylib     macOS: the Vulkan driver; kinolift loads it from next to itself
#   MoltenVK_icd.json     macOS: ICD manifest pointing at ./libMoltenVK.dylib, for Vulkan loaders
#   models/<bundle>/      models with their Kinolift sidecars and notices
#   LICENSES/             the licences of everything in the archive (index: LICENSES/README.txt)
#   README.md, CHANGELOG.md, BUILDINFO.txt
#
# The archive is reproducible for a given build: entries are sorted, owners are 0:0, every
# timestamp is SOURCE_DATE_EPOCH (default: the HEAD commit time) and gzip stores no name or time.
#
# Nothing is ever deleted. The archive is staged in a new temporary directory; an existing
# archive is replaced only with --force, by renaming the new file over it.
#
# Linux: the program may need only glibc (libmvec included), libgcc_s and libstdc++, and no glibc
# symbol newer than --max-glibc (default 2.35, the glibc the release promises: Ubuntu 22.04,
# Debian 12, Fedora 36 and later; release.yml builds on Ubuntu 22.04 to keep it). Packaging a
# build made on a newer system needs --max-glibc with that system's glibc, and the archive then
# does not keep the promise: for local experiments only.
#
# --allow-incomplete packages what exists when README.md, CHANGELOG.md or a model bundle is
# missing and marks the archive with INCOMPLETE.txt (tools/smoke-test.sh rejects such archives
# unless told otherwise). For local experiments only; CI never passes it.
#
# Works with the bash 3.2 that ships with macOS.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

log() { printf '[package] %s\n' "$*" >&2; }
warn() { printf '[package] warning: %s\n' "$*" >&2; }
die() { printf '[package] error: %s\n' "$*" >&2; exit 1; }

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"
    exit "${1:-0}"
}

TARGET=""
BINARY=""
OUT_DIR=""
MODELS_ROOT="${REPO_ROOT}/third_party/models"
NCNN_DIR="${KINOLIFT_NCNN_DIR:-}"
ALLOW_INCOMPLETE=0
FORCE=0
MAX_GLIBC="2.35"
while [ $# -gt 0 ]; do
    case "$1" in
        --target) shift; [ $# -gt 0 ] || die "--target needs a value"; TARGET="$1" ;;
        --binary) shift; [ $# -gt 0 ] || die "--binary needs a value"; BINARY="$1" ;;
        --out-dir) shift; [ $# -gt 0 ] || die "--out-dir needs a value"; OUT_DIR="$1" ;;
        --models-root) shift; [ $# -gt 0 ] || die "--models-root needs a value"; MODELS_ROOT="$1" ;;
        --ncnn-dir) shift; [ $# -gt 0 ] || die "--ncnn-dir needs a value"; NCNN_DIR="$1" ;;
        --max-glibc) shift; [ $# -gt 0 ] || die "--max-glibc needs a value"; MAX_GLIBC="$1" ;;
        --allow-incomplete) ALLOW_INCOMPLETE=1 ;;
        --force) FORCE=1 ;;
        -h|--help) usage 0 ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
    shift
done
[ -n "${TARGET}" ] || die "--target is required (see --help)"
case "${MAX_GLIBC}" in
    [0-9]*.[0-9]*) ;;
    *) die "--max-glibc takes a glibc version such as 2.35, not '${MAX_GLIBC}'" ;;
esac

case "${TARGET}" in
    aarch64-apple-darwin) PLATFORM=macos; ARCH=arm64 ;;
    x86_64-apple-darwin) PLATFORM=macos; ARCH=x86_64 ;;
    x86_64-unknown-linux-gnu) PLATFORM=linux; ARCH=x86_64 ;;
    aarch64-unknown-linux-gnu) PLATFORM=linux; ARCH=aarch64 ;;
    *-pc-windows-msvc) die "Windows archives are made by tools/package.ps1" ;;
    *) die "unsupported target ${TARGET}" ;;
esac
case "$(uname -s)" in
    Darwin) [ "${PLATFORM}" = macos ] || die "package ${TARGET} on Linux (its checks need the target's tools)" ;;
    Linux) [ "${PLATFORM}" = linux ] || die "package ${TARGET} on macOS (its checks need the target's tools)" ;;
    *) die "unsupported host $(uname -s); use tools/package.ps1 on Windows" ;;
esac

for tool in cargo python3 tar gzip find sort file; do
    command -v "${tool}" >/dev/null 2>&1 || die "'${tool}' is required"
done

sha256_of() {
    if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | awk '{print $1}'
    else sha256sum "$1" | awk '{print $1}'; fi
}

TARGET_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}"
case "${TARGET_DIR}" in /*) ;; *) TARGET_DIR="${REPO_ROOT}/${TARGET_DIR}" ;; esac
[ -n "${BINARY}" ] || BINARY="${TARGET_DIR}/${TARGET}/release/kinolift"
[ -n "${OUT_DIR}" ] || OUT_DIR="${TARGET_DIR}/dist"
[ -f "${BINARY}" ] || die "no kinolift binary at ${BINARY}; build it with: tools/build-release.sh --target ${TARGET}"

VERSION="$(cargo metadata --no-deps --format-version 1 --manifest-path "${REPO_ROOT}/Cargo.toml" \
    | python3 -I -c 'import json, sys; m = json.load(sys.stdin); print(next(p["version"] for p in m["packages"] if p["name"] == "kinolift-cli"))')" \
    || die "could not read kinolift-cli's version with cargo metadata"
NAME="kinolift-${VERSION}-${TARGET}"
mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"
ARCHIVE="${OUT_DIR}/${NAME}.tar.gz"
if [ -e "${ARCHIVE}" ] && [ "${FORCE}" -eq 0 ]; then
    die "${ARCHIVE} exists; pass --force to replace it"
fi

MISSING=""
missing() {
    [ "${ALLOW_INCOMPLETE}" -eq 1 ] || die "$1 (pass --allow-incomplete to package anyway)"
    warn "INCOMPLETE: $1"
    MISSING="${MISSING}- $1
"
}

# ---------------------------------------------------------------------------------------------
# The binary
# ---------------------------------------------------------------------------------------------
desc="$(file -b "${BINARY}")"
case "${PLATFORM}-${ARCH}" in
    macos-arm64) case "${desc}" in *Mach-O*arm64*) ;; *) die "${BINARY} is not an arm64 Mach-O executable: ${desc}" ;; esac ;;
    macos-x86_64) case "${desc}" in *Mach-O*x86_64*) ;; *) die "${BINARY} is not an x86_64 Mach-O executable: ${desc}" ;; esac ;;
    linux-x86_64) case "${desc}" in *ELF*x86-64*) ;; *) die "${BINARY} is not an x86-64 ELF executable: ${desc}" ;; esac ;;
    linux-aarch64) case "${desc}" in *ELF*aarch64*) ;; *) die "${BINARY} is not an aarch64 ELF executable: ${desc}" ;; esac ;;
esac

# Kinolift loads Vulkan (and MoltenVK) at run time; the binary must not link either, nor any
# library a user's machine might not have.
RUNTIME_NOTES=""
if [ "${PLATFORM}" = macos ]; then
    command -v otool >/dev/null 2>&1 || die "'otool' is required (Xcode command line tools)"
    libs="$(otool -L "${BINARY}" | tail -n +2 | awk '{print $1}')"
    for lib in ${libs}; do
        case "${lib}" in
            /usr/lib/*|/System/Library/*) ;;
            *) die "kinolift links ${lib}; release binaries may only link system libraries" ;;
        esac
        case "${lib}" in *ulkan*|*MoltenVK*) die "kinolift links ${lib}; Vulkan must be loaded at run time" ;; esac
    done
    # awk reads to the end: quitting early would kill otool with SIGPIPE, a failure under pipefail.
    minos="$(otool -l "${BINARY}" | awk '/LC_BUILD_VERSION/ {f = 1} f && $1 == "minos" && !n {print $2; n = 1}')"
    RUNTIME_NOTES="macos_minimum=${minos:-unknown}"
else
    if command -v readelf >/dev/null 2>&1; then
        needed="$(readelf -d "${BINARY}" | sed -n 's/.*(NEEDED).*\[\(.*\)\].*/\1/p')"
        for lib in ${needed}; do
            case "${lib}" in
                # libmvec.so.1 is glibc's vector math library, built and packaged with libc itself
                # (in libc6 on Debian and Ubuntu, in glibc on Fedora): on x86_64 since glibc 2.22, on
                # aarch64 since 2.38. GCC calls it when it vectorises loops over expf, logf and the
                # like: ncnn builds with -ffast-math, under which glibc's math.h declares the vector
                # variants. Its symbols carry GLIBC_ versions, so the ceiling below covers it too.
                libc.so.6|libm.so.6|libmvec.so.1|libdl.so.2|libpthread.so.0|librt.so.1|libgcc_s.so.1|libstdc++.so.6|ld-linux-x86-64.so.2|ld-linux-aarch64.so.1) ;;
                *) die "kinolift needs ${lib}; release binaries may only need glibc, libgcc_s and libstdc++" ;;
            esac
        done
        versions="$(readelf -V "${BINARY}")"
        # The newest version of each family the program asks for ({ grep || true; }: none is not an
        # error here, under pipefail).
        newest() {
            printf '%s\n' "${versions}" | { grep -o "$1_[0-9][0-9.]*" || true; } | sed "s/^$1_//" \
                | sort -t. -k1,1n -k2,2n -k3,3n | tail -n 1
        }
        glibc="$(newest GLIBC)"
        glibcxx="$(newest GLIBCXX)"
        [ -n "${glibc}" ] || die "readelf -V lists no GLIBC_ symbol version in ${BINARY}; is it linked against glibc?"
        top="$(printf '%s\n%s\n' "${glibc}" "${MAX_GLIBC}" | sort -t. -k1,1n -k2,2n -k3,3n | tail -n 1)"
        if [ "${glibc}" != "${MAX_GLIBC}" ] && [ "${top}" = "${glibc}" ]; then
            die "kinolift needs glibc ${glibc}, newer than ${MAX_GLIBC}: build on a system with glibc ${MAX_GLIBC} (release.yml uses Ubuntu 22.04), or pass --max-glibc ${glibc} for a local archive that does not keep the release's promise"
        fi
        RUNTIME_NOTES="needed=$(printf '%s\n' "${needed}" | paste -sd, -)
glibc_minimum=${glibc:-unknown}
glibcxx_minimum=${glibcxx:-none}"
        log "runtime requirements: glibc >= ${glibc:-?}, libstdc++ GLIBCXX ${glibcxx:-none}"
    else
        warn "readelf not found; skipping the dynamic dependency check"
    fi
fi

STAGE_PARENT="$(mktemp -d "${TMPDIR:-/tmp}/kinolift-package.XXXXXX")"
STAGE="${STAGE_PARENT}/${NAME}"
mkdir -p "${STAGE}/LICENSES/kinolift" "${STAGE}/models"
log "staging ${NAME} in ${STAGE}"
cp "${BINARY}" "${STAGE}/kinolift"

# ---------------------------------------------------------------------------------------------
# MoltenVK (macOS)
# ---------------------------------------------------------------------------------------------
MVK_INFO=""
if [ "${PLATFORM}" = macos ]; then
    mvk_dylib="$(bash "${REPO_ROOT}/tools/moltenvk/fetch.sh" --print-path)" \
        || die "MoltenVK is not installed or does not verify; run tools/moltenvk/fetch.sh"
    mvk_dir="$(dirname "${mvk_dylib}")"
    mvk_version="$(sed -n 's/^moltenvk_version=//p' "${mvk_dir}/kinolift-fetch.txt")"
    [ -n "${mvk_version}" ] || die "${mvk_dir}/kinolift-fetch.txt names no moltenvk_version"
    case " $(lipo -archs "${mvk_dylib}") " in
        *" ${ARCH} "*) ;;
        *) die "${mvk_dylib} has no ${ARCH} slice" ;;
    esac
    notices="${REPO_ROOT}/tools/licenses/moltenvk-${mvk_version}"
    [ -d "${notices}" ] || die "no licence notices for MoltenVK ${mvk_version} in ${notices} (see tools/licenses/README.md)"
    cp "${mvk_dylib}" "${STAGE}/libMoltenVK.dylib"
    cp "${mvk_dir}/MoltenVK_icd.json" "${STAGE}/MoltenVK_icd.json"
    mkdir -p "${STAGE}/LICENSES/MoltenVK/third-party"
    cp "${mvk_dir}/LICENSE" "${STAGE}/LICENSES/MoltenVK/LICENSE"
    cp "${notices}"/* "${STAGE}/LICENSES/MoltenVK/third-party/"
    MVK_INFO="$(sed 's/^/  /' "${mvk_dir}/kinolift-fetch.txt")"
    log "MoltenVK ${mvk_version} bundled"
fi

# ---------------------------------------------------------------------------------------------
# ncnn and glslang notices: the install the binary was linked against. kinolift-ncnn-sys's build
# script reports it (DEP_NCNN_ROOT / DEP_NCNN_LICENSES); read that from the build output first.
# ---------------------------------------------------------------------------------------------
ncnn_root=""
ncnn_licenses=""
if [ -n "${NCNN_DIR}" ]; then
    ncnn_root="${NCNN_DIR}"
    ncnn_licenses="${NCNN_DIR}/share/licenses"
else
    # shellcheck disable=SC2012 # newest first; the paths are Cargo's own hashed directory names
    out="$(ls -1t "${TARGET_DIR}/${TARGET}/release/build"/kinolift-ncnn-sys-*/output 2>/dev/null | head -n 1 || true)"
    if [ -n "${out}" ]; then
        ncnn_root="$(sed -n 's/^cargo::\{0,1\}\(metadata=\)\{0,1\}root=//p' "${out}" | tail -n 1)"
        ncnn_licenses="$(sed -n 's/^cargo::\{0,1\}\(metadata=\)\{0,1\}licenses=//p' "${out}" | tail -n 1)"
    fi
    if [ -z "${ncnn_licenses}" ]; then
        for dir in "${REPO_ROOT}"/third_party/ncnn/*/"${TARGET}"; do
            [ -d "${dir}/share/licenses" ] || continue
            [ -z "${ncnn_root}" ] || die "several ncnn installs for ${TARGET}; pick one with --ncnn-dir"
            ncnn_root="${dir}"
            ncnn_licenses="${dir}/share/licenses"
        done
    fi
fi
[ -n "${ncnn_licenses}" ] && [ -f "${ncnn_licenses}/ncnn/LICENSE.txt" ] \
    || die "no ncnn licence notices found (looked for share/licenses of the ncnn install); re-run tools/ncnn/build.sh or pass --ncnn-dir"
cp -R "${ncnn_licenses}/ncnn" "${STAGE}/LICENSES/ncnn"
if [ -d "${ncnn_licenses}/glslang" ]; then
    cp -R "${ncnn_licenses}/glslang" "${STAGE}/LICENSES/glslang"
else
    die "${ncnn_licenses} has no glslang notices; re-run tools/ncnn/build.sh"
fi
NCNN_INFO=""
if [ -f "${ncnn_root}/kinolift-ncnn-build.txt" ]; then
    NCNN_INFO="$(sed 's/^/  /' "${ncnn_root}/kinolift-ncnn-build.txt")"
fi
log "ncnn notices from ${ncnn_licenses}"

# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------
verify_bundle() {
    python3 -I - "$1" <<'PY'
import hashlib, json, pathlib, sys
d = pathlib.Path(sys.argv[1])
sidecars = sorted(d.glob("*.json"))
if not sidecars:
    sys.exit(f"{d}: no model sidecars (*.json)")
for s in sidecars:
    spec = json.loads(s.read_text(encoding="utf-8"))
    for key in ("param", "bin"):
        f = d / spec[key]
        want = spec.get(f"{key}_sha256")
        if not want:
            sys.exit(f"{s.name}: no {key}_sha256 pin; release models must be pinned")
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != want:
            sys.exit(f"{f}: SHA-256 {h.hexdigest()} does not match the sidecar's {want}")
    print(spec["name"])
PY
}

MODEL_LIST=""
bundles="$(sed -e 's/#.*//' -e 's/[[:space:]]*$//' -e '/^$/d' "${REPO_ROOT}/tools/package-models.txt")"
[ -n "${bundles}" ] || die "tools/package-models.txt lists no model bundle"
for bundle in ${bundles}; do
    src="${MODELS_ROOT}/${bundle}"
    if [ ! -d "${src}" ]; then
        missing "model bundle ${bundle} is not installed at ${src} (run tools/bootstrap.sh)"
        continue
    fi
    names="$(verify_bundle "${src}")" || die "model bundle ${bundle} does not verify"
    mkdir -p "${STAGE}/models/${bundle}" "${STAGE}/LICENSES/models/${bundle}"
    for f in "${src}"/*; do
        [ -f "${f}" ] || continue
        base="$(basename "${f}")"
        case "${base}" in
            *.param|*.bin|*.json) cp "${f}" "${STAGE}/models/${bundle}/" ;;
            NOTICE*|LICENSE*|LICENCE*)
                cp "${f}" "${STAGE}/models/${bundle}/"
                cp "${f}" "${STAGE}/LICENSES/models/${bundle}/" ;;
        esac
    done
    ls "${STAGE}/LICENSES/models/${bundle}"/* >/dev/null 2>&1 \
        || die "model bundle ${bundle} has no NOTICE or LICENSE file"
    names="$(printf '%s\n' "${names}" | paste -sd, -)"
    MODEL_LIST="${MODEL_LIST}  ${bundle}: ${names}
"
    log "models: ${bundle} (${names})"
done
cp "${REPO_ROOT}/tools/licenses/Real-ESRGAN.LICENSE.txt" "${STAGE}/LICENSES/models/"
cp "${REPO_ROOT}/tools/licenses/Real-ESRGAN-ncnn-vulkan.LICENSE.txt" "${STAGE}/LICENSES/models/"

# ---------------------------------------------------------------------------------------------
# Kinolift's own licences, the Rust crates' notices, docs
# ---------------------------------------------------------------------------------------------
for f in LICENSE-AGPL LICENSE-APACHE; do
    [ -f "${REPO_ROOT}/${f}" ] || die "${f} is missing from the repository root"
    cp "${REPO_ROOT}/${f}" "${STAGE}/LICENSES/kinolift/${f}"
done
python3 -I "${REPO_ROOT}/tools/third-party-licenses.py" --target "${TARGET}" \
    --output "${STAGE}/LICENSES/rust-crates.txt" || die "could not write the Rust crate notices"
for f in README.md CHANGELOG.md; do
    if [ -f "${REPO_ROOT}/${f}" ]; then cp "${REPO_ROOT}/${f}" "${STAGE}/${f}"
    else missing "${f} is missing from the repository root"; fi
done

SOURCE_URL="${KINOLIFT_SOURCE_URL:-https://github.com/ekinarca/kinolift}"
COMMIT="unknown"
if git -C "${REPO_ROOT}" rev-parse --git-dir >/dev/null 2>&1; then
    COMMIT="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
    if [ -n "$(git -C "${REPO_ROOT}" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
        COMMIT="${COMMIT}-modified"
    fi
fi
if [ -z "${SOURCE_DATE_EPOCH:-}" ]; then
    SOURCE_DATE_EPOCH="$(git -C "${REPO_ROOT}" log -1 --format=%ct 2>/dev/null || date +%s)"
fi
source_date="$(date -u -r "${SOURCE_DATE_EPOCH}" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null \
    || date -u -d "@${SOURCE_DATE_EPOCH}" +%Y-%m-%dT%H:%M:%SZ)"

{
    echo "Licences of the files in this archive"
    echo "====================================="
    echo
    echo "kinolift (the program)          GNU AGPL-3.0-only    kinolift/LICENSE-AGPL"
    echo "Kinolift's library crates in it Apache-2.0           kinolift/LICENSE-APACHE"
    echo "Model sidecars (models/*/*.json) Apache-2.0          kinolift/LICENSE-APACHE"
    echo "Rust crates compiled into it    see the file         rust-crates.txt"
    echo "ncnn (Tencent), linked in       BSD-3-Clause         ncnn/LICENSE.txt (with its third-party notices)"
    echo "glslang (part of ncnn's build)  BSD-3-Clause, others glslang/LICENSE.txt, glslang/LICENSES/"
    if [ "${PLATFORM}" = macos ]; then
        echo "libMoltenVK.dylib               Apache-2.0           MoltenVK/LICENSE"
        echo "  libraries inside MoltenVK     see the files        MoltenVK/third-party/"
    fi
    echo "Real-ESRGAN model weights       BSD-3-Clause         models/Real-ESRGAN.LICENSE.txt"
    echo "Real-ESRGAN ncnn conversions    MIT                  models/Real-ESRGAN-ncnn-vulkan.LICENSE.txt"
    echo "Each model bundle's own notices                      models/<bundle>/"
    echo
    echo "Corresponding source code of this build (AGPL-3.0 section 6):"
    echo "  ${SOURCE_URL} at commit ${COMMIT}"
    echo "  (release tags: ${SOURCE_URL}/releases/tag/v${VERSION})"
    echo
    echo "FFmpeg is not part of this archive; Kinolift runs the ffmpeg and ffprobe programs"
    echo "installed on the system, under their own licences."
} > "${STAGE}/LICENSES/README.txt"

{
    echo "kinolift_version=${VERSION}"
    echo "target=${TARGET}"
    echo "source=${SOURCE_URL}"
    echo "commit=${COMMIT}"
    echo "source_date=${source_date}"
    echo "rustc=$(rustc -V 2>/dev/null || echo unknown)"
    echo "cargo=$(cargo -V 2>/dev/null || echo unknown)"
    [ -z "${RUNTIME_NOTES}" ] || echo "${RUNTIME_NOTES}"
    echo "models:"
    printf '%s' "${MODEL_LIST}"
    if [ -n "${NCNN_INFO}" ]; then echo "ncnn:"; echo "${NCNN_INFO}"; fi
    if [ -n "${MVK_INFO}" ]; then echo "moltenvk:"; echo "${MVK_INFO}"; fi
} > "${STAGE}/BUILDINFO.txt"

if [ -n "${MISSING}" ]; then
    {
        echo "This archive is INCOMPLETE and must not be published. Missing:"
        printf '%s' "${MISSING}"
    } > "${STAGE}/INCOMPLETE.txt"
fi

# ---------------------------------------------------------------------------------------------
# No folder of this machine in the archive
# ---------------------------------------------------------------------------------------------
python3 -I "${REPO_ROOT}/tools/check-build-paths.py" --workspace "${REPO_ROOT}" \
    --executable "${STAGE}/kinolift" "${STAGE}" \
    || die "the archive would name folders of this machine (listed above); build kinolift with tools/build-release.sh --target ${TARGET}, which remaps them"

# ---------------------------------------------------------------------------------------------
# Self-check: run the staged binary when this machine can.
# ---------------------------------------------------------------------------------------------
can_run=0
case "$(uname -s)-$(uname -m)-${ARCH}" in
    Darwin-arm64-arm64|Darwin-x86_64-x86_64|Linux-x86_64-x86_64|Linux-aarch64-aarch64) can_run=1 ;;
    Darwin-arm64-x86_64) arch -x86_64 /usr/bin/true >/dev/null 2>&1 && can_run=1 ;;
esac
if [ "${can_run}" -eq 1 ]; then
    got="$("${STAGE}/kinolift" --version)" || die "the staged kinolift does not run"
    [ "${got}" = "kinolift ${VERSION}" ] || die "the staged kinolift reports '${got}', expected 'kinolift ${VERSION}'"
    log "self-check: ${got}"
else
    log "self-check skipped: this machine cannot run ${TARGET} binaries"
fi

# ---------------------------------------------------------------------------------------------
# Normalise and archive
# ---------------------------------------------------------------------------------------------
find "${STAGE}" -type d -exec chmod 755 {} +
find "${STAGE}" -type f -exec chmod 644 {} +
chmod 755 "${STAGE}/kinolift"
stamp="$(date -u -r "${SOURCE_DATE_EPOCH}" +%Y%m%d%H%M.%S 2>/dev/null \
    || date -u -d "@${SOURCE_DATE_EPOCH}" +%Y%m%d%H%M.%S)"
find "${STAGE}" -exec env TZ=UTC0 touch -t "${stamp}" {} +

list="${STAGE_PARENT}/files.txt"
(cd "${STAGE_PARENT}" && find "${NAME}" -print | LC_ALL=C sort) > "${list}"
partial="${OUT_DIR}/.${NAME}.tar.gz.partial.$$"
# Not a pipe: under pipefail tar's SIGPIPE, after grep -q stops at the first line, would make
# GNU tar look like another tar.
if grep -q 'GNU tar' < <(tar --version 2>/dev/null); then
    (cd "${STAGE_PARENT}" && tar --format=gnu --owner=0 --group=0 --numeric-owner \
        --no-recursion -T "${list}" -cf -) | gzip -9 -n > "${partial}"
else
    (cd "${STAGE_PARENT}" && COPYFILE_DISABLE=1 tar --format ustar --uid 0 --gid 0 \
        --uname root --gname root --no-mac-metadata --no-xattrs --no-acls \
        -n -T "${list}" -cf -) | gzip -9 -n > "${partial}"
fi
mv -f "${partial}" "${ARCHIVE}"
sum="$(sha256_of "${ARCHIVE}")"
printf '%s  %s\n' "${sum}" "${NAME}.tar.gz" > "${ARCHIVE}.sha256"

size="$(wc -c < "${ARCHIVE}" | tr -d ' ')"
log "wrote ${ARCHIVE} (${size} bytes)"
log "sha256 ${sum}"
[ -z "${MISSING}" ] || warn "the archive is INCOMPLETE (see INCOMPLETE.txt inside); do not publish it"
printf '%s\n' "${ARCHIVE}"
