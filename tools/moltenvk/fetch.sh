#!/usr/bin/env bash
# Fetch the pinned official MoltenVK runtime (KhronosGroup, Apache-2.0) for macOS.
#
#   tools/moltenvk/fetch.sh               # download (once), verify, install; prints the dylib path
#   tools/moltenvk/fetch.sh --print-path  # print the dylib path only (fails if not installed)
#
# Result: third_party/moltenvk/<version>/libMoltenVK.dylib (+ MoltenVK_icd.json, LICENSE)
#
# ncnn is built with NCNN_SIMPLEVK, which loads the Vulkan driver at run time. Debug builds of
# Kinolift find this dylib by themselves; release builds look next to the executable, where the
# release archives put it. To use this copy anyway, name it with an absolute path:
#   - KINOLIFT_VULKAN_DRIVER="$(tools/moltenvk/fetch.sh --print-path)", or
#   - kinolift_ncnn::GpuConfig { driver: VulkanDriver::Path(<absolute path>) }.
# Do not use a relative path, NCNN_VULKAN_DRIVER or DYLD_LIBRARY_PATH instead: when the driver it
# is given fails to load, ncnn falls back to bare library names such as libMoltenVK.dylib, which
# macOS also looks for in the current directory, so a library planted there would run.
#
# Nothing is installed system-wide and nothing from the archive is executed: the archive is
# hash-checked, then only three regular files are extracted into a new, empty directory and
# hash-checked again.
#
# A run that fails or is interrupted leaves nothing behind: the download, the extraction
# directory and the staging directory live under third_party/moltenvk/downloads/ and are removed
# by exact path when the run ends. The install appears in one step, once it is verified.
#
# Two runs never interleave: a run holds the lock third_party/moltenvk/downloads/<version>.lock
# while it changes anything, and the lock records the holder's pid, host and start time. Another
# run fails at once while the holder is running; once the holder is gone (killed outright, or the
# machine went down), the next run takes the lock over. The lock is tools/lib/fetch-lock.sh,
# shared by the fetch scripts and tested by tools/ci/test-fetch-locks.sh.

set -euo pipefail

# ---------------------------------------------------------------------------------------------
# Pins, verified 2026-12-20 against https://github.com/KhronosGroup/MoltenVK/releases/tag/v1.4.2
# (published 2026-07-24). The archive hash equals the asset digest GitHub reports for
# MoltenVK-macos.tar; the per-file hashes were computed from that verified archive.
# ---------------------------------------------------------------------------------------------
readonly MVK_VERSION="1.4.2"
readonly MVK_URL="https://github.com/KhronosGroup/MoltenVK/releases/download/v${MVK_VERSION}/MoltenVK-macos.tar"
readonly MVK_ARCHIVE_SHA256="f95765a6229cb7b915990a2890ce12ebe36a730b021545d3d52ae69ce4c4024e"
readonly MVK_ARCHIVE_SIZE="59563008"
# member path in archive | installed name | sha256
readonly MVK_FILES="
MoltenVK/MoltenVK/dynamic/dylib/macOS/libMoltenVK.dylib|libMoltenVK.dylib|aef00b13bcc808adf15b85bef9ae67393d92be7ed5dfe41cad16fa809e4a4c5f
MoltenVK/MoltenVK/dynamic/dylib/macOS/MoltenVK_icd.json|MoltenVK_icd.json|578ff08cd0d8734619357541771a5abc9c3470ca300030219a971a9e9dbbe466
MoltenVK/LICENSE|LICENSE|cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30
"
# What the install holds besides the archive's files.
readonly RECORD="kinolift-fetch.txt"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MVK_ROOT="${REPO_ROOT}/third_party/moltenvk"
DEST="${MVK_ROOT}/${MVK_VERSION}"
DOWNLOADS="${MVK_ROOT}/downloads"
ARCHIVE="${DOWNLOADS}/MoltenVK-macos-v${MVK_VERSION}.tar"
# Held while this script changes anything, so that two runs cannot interleave (take_lock in
# tools/lib/fetch-lock.sh, which reads it).
# shellcheck disable=SC2034
LOCK="${DOWNLOADS}/${MVK_VERSION}.lock"

log() { printf '[moltenvk] %s\n' "$*" >&2; }
die() { printf '[moltenvk] error: %s\n' "$*" >&2; exit 1; }

sha256_of() {
    if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | awk '{print $1}'
    else sha256sum "$1" | awk '{print $1}'; fi
}

# The archive members to extract and the names they are installed under, separated by spaces
# (none contains a space).
members=""
installed_names=""
while IFS= read -r line; do
    [ -n "${line}" ] || continue
    IFS='|' read -r member name _ <<EOF
${line}
EOF
    members="${members} ${member}"
    installed_names="${installed_names} ${name}"
done <<EOF
${MVK_FILES}
EOF

# Everything this run creates and has not handed over yet; cleanup removes it by exact path,
# then gives the lock back (release_lock).
partial=""      # the download, until it is verified and becomes the cached archive
curl_pid=""     # the curl writing it
extract_dir=""  # the extracted members, until they are verified and staged
stage=""        # the new install, until it is moved into place

# The lock (take_lock, release_lock, and signals while it changes hands): shared by the fetch
# scripts.
# shellcheck source=tools/lib/fetch-lock.sh
. "${REPO_ROOT}/tools/lib/fetch-lock.sh"

cleanup() {
    local status=$? item
    set +e
    # A second interrupt abandons the cleanup.
    trap - INT TERM HUP
    if [ -n "${curl_pid}" ]; then
        kill "${curl_pid}" 2>/dev/null
        wait "${curl_pid}" 2>/dev/null
    fi
    if [ -n "${partial}" ] && [ -f "${partial}" ]; then rm -- "${partial}"; fi
    if [ -n "${extract_dir}" ] && [ -d "${extract_dir}" ]; then
        for item in ${members}; do
            if [ -f "${extract_dir}/${item}" ] || [ -L "${extract_dir}/${item}" ]; then
                rm -- "${extract_dir}/${item}"
            fi
        done
        # What remains are the directories tar created; rmdir refuses any that is not empty.
        find "${extract_dir}" -depth -type d -exec rmdir {} \; 2>/dev/null
        [ ! -d "${extract_dir}" ] || log "left ${extract_dir}: it holds files this script did not create"
    fi
    if [ -n "${stage}" ] && [ -d "${stage}" ]; then
        for item in ${installed_names} ${RECORD}; do
            if [ -f "${stage}/${item}" ] || [ -L "${stage}/${item}" ]; then rm -- "${stage}/${item}"; fi
        done
        rmdir -- "${stage}" 2>/dev/null || log "left ${stage}: it holds files this script did not create"
    fi
    release_lock
    exit "${status}"
}
trap cleanup EXIT
exit_on_signals

installed_ok() {
    local line member name sum
    while IFS= read -r line; do
        [ -n "${line}" ] || continue
        IFS='|' read -r member name sum <<EOF
${line}
EOF
        [ -f "${DEST}/${name}" ] && [ ! -L "${DEST}/${name}" ] || return 1
        [ "$(sha256_of "${DEST}/${name}")" = "${sum}" ] || return 1
    done <<EOF
${MVK_FILES}
EOF
    return 0
}

# Fail, describing what arrived, unless the download matches the pins. The file itself is
# discarded when the run ends.
check_download() {
    local file="$1" size got
    size="$(wc -c <"${file}" | tr -d ' ')"
    got="$(sha256_of "${file}")"
    [ "${size}" != "${MVK_ARCHIVE_SIZE}" ] || [ "${got}" != "${MVK_ARCHIVE_SHA256}" ] || return 0
    log "the server sent ${size} bytes with sha256 ${got}"
    log "expected ${MVK_ARCHIVE_SIZE} bytes with sha256 ${MVK_ARCHIVE_SHA256}"
    if [ "${size}" -lt 65536 ]; then
        # Often an error page from a proxy; shown with control characters blanked out.
        log "it begins: $(head -c 160 "${file}" | LC_ALL=C tr -c '[:print:]' ' ')"
    fi
    die "the download does not match the pinned archive and was discarded; to inspect it, download ${MVK_URL} by hand"
}

if [ "${1:-}" = "--print-path" ]; then
    installed_ok || die "MoltenVK ${MVK_VERSION} is not installed; run tools/moltenvk/fetch.sh"
    printf '%s\n' "${DEST}/libMoltenVK.dylib"
    exit 0
fi
[ $# -eq 0 ] || die "unknown argument: $1 (only --print-path is accepted)"

[ "$(uname -s)" = "Darwin" ] || die "MoltenVK is only needed on macOS; Linux and Windows use the system Vulkan loader"

if installed_ok; then
    log "already installed and verified: ${DEST}"
    printf '%s\n' "${DEST}/libMoltenVK.dylib"
    exit 0
fi

mkdir -p "${DOWNLOADS}"
take_lock
if installed_ok; then
    log "installed by another run meanwhile: ${DEST}"
    printf '%s\n' "${DEST}/libMoltenVK.dylib"
    exit 0
fi
[ ! -e "${DEST}" ] && [ ! -L "${DEST}" ] || die "${DEST} exists but does not verify; move it aside and re-run"

# Runs killed outright (or older versions of this script) may have left temporary files behind.
# They are reported, not removed: this run did not create them.
for leftover in "${ARCHIVE}".partial.* "${DOWNLOADS}/${MVK_VERSION}".extract.* \
    "${DOWNLOADS}/${MVK_VERSION}".stage.* "${DEST}".partial.* "${MVK_ROOT}"/extract.*; do
    [ -e "${leftover}" ] || [ -L "${leftover}" ] || continue
    log "note: ${leftover} is left over from an interrupted run; delete it when convenient"
done

command -v tar >/dev/null 2>&1 || die "'tar' is required"

if [ -f "${ARCHIVE}" ] && [ ! -L "${ARCHIVE}" ] && [ "$(sha256_of "${ARCHIVE}")" = "${MVK_ARCHIVE_SHA256}" ]; then
    log "using cached archive ${ARCHIVE}"
else
    [ ! -e "${ARCHIVE}" ] && [ ! -L "${ARCHIVE}" ] \
        || die "cached ${ARCHIVE} has the wrong hash; move it aside and re-run"
    command -v curl >/dev/null 2>&1 || die "'curl' is required"
    log "downloading ${MVK_URL}"
    partial="$(mktemp "${ARCHIVE}.partial.XXXXXX")"
    # In the background, so that an interrupt is handled at once instead of after the download.
    curl --fail --location --silent --show-error --proto '=https' --tlsv1.2 \
        --max-filesize 100000000 --output "${partial}" "${MVK_URL}" &
    curl_pid=$!
    if ! wait "${curl_pid}"; then
        curl_pid=""
        die "downloading ${MVK_URL} failed"
    fi
    curl_pid=""
    check_download "${partial}"
    mv -- "${partial}" "${ARCHIVE}"
    partial=""
    log "archive verified (sha256 ${MVK_ARCHIVE_SHA256})"
fi

# Extract into a brand-new empty directory, naming each member explicitly: nothing else in the
# archive (symlinks, docs, static libs) is ever written to disk.
extract_dir="$(mktemp -d "${DOWNLOADS}/${MVK_VERSION}.extract.XXXXXX")"
# shellcheck disable=SC2086 # word splitting of the fixed member list is intended
tar -x -f "${ARCHIVE}" -C "${extract_dir}" ${members}

stage="$(mktemp -d "${DOWNLOADS}/${MVK_VERSION}.stage.XXXXXX")"
while IFS= read -r line; do
    [ -n "${line}" ] || continue
    IFS='|' read -r member name sum <<EOF
${line}
EOF
    src="${extract_dir}/${member}"
    [ -f "${src}" ] && [ ! -L "${src}" ] || die "archive member ${member} is missing or not a regular file"
    got="$(sha256_of "${src}")"
    [ "${got}" = "${sum}" ] || die "${member}: sha256 ${got} != pinned ${sum}"
    mv -- "${src}" "${stage}/${name}"
done <<EOF
${MVK_FILES}
EOF
chmod 0644 "${stage}/MoltenVK_icd.json" "${stage}/LICENSE"
chmod 0755 "${stage}/libMoltenVK.dylib"

# The extraction tree now only holds empty directories; rmdir refuses anything else. (find
# succeeds even when rmdir fails, hence the check.)
find "${extract_dir}" -depth -type d -exec rmdir {} \; 2>/dev/null
[ ! -d "${extract_dir}" ] || die "tar wrote files that were not asked for"
extract_dir=""

{
    printf 'moltenvk_version=%s\n' "${MVK_VERSION}"
    printf 'source=%s\n' "${MVK_URL}"
    printf 'archive_sha256=%s\n' "${MVK_ARCHIVE_SHA256}"
    printf 'license=Apache-2.0\n'
    printf 'fetched_at=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >"${stage}/${RECORD}"
# mktemp -d creates the directory readable by its owner only.
chmod 0755 "${stage}"
# mv would move the stage *into* an existing directory; the lock keeps other runs out, this
# catches anything else.
[ ! -e "${DEST}" ] && [ ! -L "${DEST}" ] || die "${DEST} appeared while this script ran; move it aside and re-run"
mv -- "${stage}" "${DEST}"
stage=""
installed_ok || die "post-install verification failed"
log "installed ${DEST}"
printf '%s\n' "${DEST}/libMoltenVK.dylib"
