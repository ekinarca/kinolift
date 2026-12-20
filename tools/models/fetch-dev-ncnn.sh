#!/usr/bin/env bash
# Fetch the official Real-ESRGAN ncnn models used for development and integration tests.
#
#   tools/models/fetch-dev-ncnn.sh               # download once, verify, install; prints the dir
#   tools/models/fetch-dev-ncnn.sh --print-dir   # print the model dir only (fails if missing)
#
# Result: third_party/models/realesrgan-ncnn-vulkan-20220424/
#           <model>.param, <model>.bin, <model>.json (kinolift ModelSpec sidecar), NOTICE
#
# Debug builds of Kinolift find these models by themselves. A release build looks only in its own
# install and contains no path from the machine that built it: point it at this copy with
# --models-dir third_party/models, or KINOLIFT_MODELS=third_party/models (absolute paths work
# from any directory).
#
# Where the models come from (verified 2026-12-20):
#   The Real-ESRGAN-ncnn-vulkan v0.2.0 release (xinntao/Real-ESRGAN-ncnn-vulkan, MIT, published
#   2022-04-24) ships only the executable, README and LICENSE: its three zips contain no models.
#   The same build *with* its models directory is the official portable bundle attached to
#   xinntao/Real-ESRGAN release v0.2.5.0 on the same day, realesrgan-ncnn-vulkan-20220424-*.zip,
#   which the Real-ESRGAN README links as the ncnn executable. We take the models directory from
#   the Linux bundle; the windows and macos bundles carry byte-identical model files.
#
# The archive is untrusted data: it is hash-checked, then only the ten named model files are
# extracted into a new, empty directory and hash-checked again. The bundled executable, demo
# video and images are never written to disk, let alone run.
#
# A run that fails or is interrupted leaves nothing behind: the download, the extraction
# directory and the staging directory live under third_party/models/downloads/, where the model
# catalog does not look, and are removed by exact path when the run ends. The install appears
# under third_party/models/ in one step, once it is complete and verified.
#
# Two runs never interleave: a run holds the lock third_party/models/downloads/<bundle>.lock while
# it changes anything, and the lock records the holder's pid, host and start time. Another run
# fails at once while the holder is running; once the holder is gone (killed outright, or the
# machine went down), the next run takes the lock over. The lock is tools/lib/fetch-lock.sh,
# shared by the fetch scripts and tested by tools/ci/test-fetch-locks.sh.

set -euo pipefail

readonly BUNDLE="realesrgan-ncnn-vulkan-20220424"
readonly URL="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/${BUNDLE}-ubuntu.zip"
readonly ARCHIVE_SHA256="e5aa6eb131234b87c0c51f82b89390f5e3e642b7b70f2b9bbe95b6a285a40c96"
readonly ARCHIVE_SIZE="46931474"
# archive member | sha256 (computed from the verified archive; identical in the windows bundle)
readonly FILES="
models/realesr-animevideov3-x2.bin|548a36f9c3f4ab8da56cd3b13badf23968bee207b396dad14d04b830e5f2ab2d
models/realesr-animevideov3-x2.param|b88ff4f00ebf019a7fdac17fdd45a7fd3665d37509efc5baf2e4da2e24420a04
models/realesr-animevideov3-x3.bin|548a36f9c3f4ab8da56cd3b13badf23968bee207b396dad14d04b830e5f2ab2d
models/realesr-animevideov3-x3.param|d1a5755008791d09b57e3425fc9dd0bd26b00fdf79c606210bc0e693f8230881
models/realesr-animevideov3-x4.bin|548a36f9c3f4ab8da56cd3b13badf23968bee207b396dad14d04b830e5f2ab2d
models/realesr-animevideov3-x4.param|850a248e7c14c27e5bd8cf7265113a9441036a7db63963bb8aa5169d788a435e
models/realesrgan-x4plus-anime.bin|fe01c269cfd10cdef8e018ab66ebe750cf79c7af4d1f9c16c737e1295229bacc
models/realesrgan-x4plus-anime.param|2b8fb6e0ae4d2d85704ca08c119a2f5ea40add4f2ecd512eb7f4cd44b6127ed4
models/realesrgan-x4plus.bin|713ee713b0353afaa27976f0563a64a5043bd70b9bd8936c2e26e25ebcdbcddf
models/realesrgan-x4plus.param|35330ececcea33b6c397a72548e788d5d53becee4734c50b7fada36e89f10a86
"
readonly MODELS="realesr-animevideov3-x2 realesr-animevideov3-x3 realesr-animevideov3-x4 realesrgan-x4plus realesrgan-x4plus-anime"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SIDECARS="${SCRIPT_DIR}/ncnn-dev"
MODELS_ROOT="${REPO_ROOT}/third_party/models"
DEST="${MODELS_ROOT}/${BUNDLE}"
DOWNLOADS="${MODELS_ROOT}/downloads"
ARCHIVE="${DOWNLOADS}/${BUNDLE}-ubuntu.zip"
# Held while this script changes anything, so that two runs cannot interleave (take_lock in
# tools/lib/fetch-lock.sh, which reads it).
# shellcheck disable=SC2034
LOCK="${DOWNLOADS}/${BUNDLE}.lock"

log() { printf '[models] %s\n' "$*" >&2; }
die() { printf '[models] error: %s\n' "$*" >&2; exit 1; }

sha256_of() {
    if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | awk '{print $1}'
    else sha256sum "$1" | awk '{print $1}'; fi
}

# The archive members to extract, separated by spaces (none contains a space).
members=""
while IFS= read -r line; do
    [ -n "${line}" ] || continue
    members="${members} ${line%%|*}"
done <<EOF
${FILES}
EOF

# Everything this run creates and has not handed over yet; cleanup removes it by exact path,
# then gives the lock back (release_lock).
partial=""      # the download, until it is verified and becomes the cached archive
curl_pid=""     # the curl writing it
extract_dir=""  # the extracted members, until they are verified and staged
stage=""        # the new install, until it is moved into place

# The files a staging directory can hold.
staged_names() {
    local member
    for member in ${members}; do printf '%s\n' "${member#models/}"; done
    for member in ${MODELS}; do printf '%s\n' "${member}.json"; done
    printf 'NOTICE\n'
}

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
        # What remains are the directories unzip created; rmdir refuses any that is not empty.
        find "${extract_dir}" -depth -type d -exec rmdir {} \; 2>/dev/null
        [ ! -d "${extract_dir}" ] || log "left ${extract_dir}: it holds files this script did not create"
    fi
    if [ -n "${stage}" ] && [ -d "${stage}" ]; then
        for item in $(staged_names); do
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
    local line member sum name
    while IFS= read -r line; do
        [ -n "${line}" ] || continue
        member="${line%%|*}"; sum="${line##*|}"; name="${member#models/}"
        [ -f "${DEST}/${name}" ] && [ ! -L "${DEST}/${name}" ] || return 1
        [ "$(sha256_of "${DEST}/${name}")" = "${sum}" ] || return 1
    done <<EOF
${FILES}
EOF
    for name in ${MODELS}; do
        cmp -s "${SIDECARS}/${name}.json" "${DEST}/${name}.json" || return 1
    done
    return 0
}

# Fail, describing what arrived, unless the download matches the pins. The file itself is
# discarded when the run ends.
check_download() {
    local file="$1" size got
    size="$(wc -c <"${file}" | tr -d ' ')"
    got="$(sha256_of "${file}")"
    [ "${size}" != "${ARCHIVE_SIZE}" ] || [ "${got}" != "${ARCHIVE_SHA256}" ] || return 0
    log "the server sent ${size} bytes with sha256 ${got}"
    log "expected ${ARCHIVE_SIZE} bytes with sha256 ${ARCHIVE_SHA256}"
    if [ "${size}" -lt 65536 ]; then
        # Often an error page from a proxy; shown with control characters blanked out.
        log "it begins: $(head -c 160 "${file}" | LC_ALL=C tr -c '[:print:]' ' ')"
    fi
    die "the download does not match the pinned archive and was discarded; to inspect it, download ${URL} by hand"
}

if [ "${1:-}" = "--print-dir" ]; then
    installed_ok || die "dev models are not installed (or sidecars changed); run tools/models/fetch-dev-ncnn.sh"
    printf '%s\n' "${DEST}"
    exit 0
fi
[ $# -eq 0 ] || die "unknown argument: $1 (only --print-dir is accepted)"

if installed_ok; then
    log "already installed and verified: ${DEST}"
    printf '%s\n' "${DEST}"
    exit 0
fi

mkdir -p "${DOWNLOADS}"
take_lock
if installed_ok; then
    log "installed by another run meanwhile: ${DEST}"
    printf '%s\n' "${DEST}"
    exit 0
fi

# Model files present and correct but a sidecar was edited in tools/models/ncnn-dev: refresh the
# sidecars in place instead of downloading again.
models_ok=1
while IFS= read -r line; do
    [ -n "${line}" ] || continue
    member="${line%%|*}"; sum="${line##*|}"; name="${member#models/}"
    if ! { [ -f "${DEST}/${name}" ] && [ ! -L "${DEST}/${name}" ] \
        && [ "$(sha256_of "${DEST}/${name}")" = "${sum}" ]; }; then models_ok=0; fi
done <<EOF
${FILES}
EOF
if [ "${models_ok}" -eq 1 ]; then
    for name in ${MODELS}; do cp "${SIDECARS}/${name}.json" "${DEST}/${name}.json"; done
    installed_ok || die "sidecar refresh failed"
    log "model files verified; sidecars refreshed in ${DEST}"
    printf '%s\n' "${DEST}"
    exit 0
fi
[ ! -e "${DEST}" ] && [ ! -L "${DEST}" ] || die "${DEST} exists but does not verify; move it aside and re-run"

# Runs killed outright (or older versions of this script) may have left temporary files behind.
# They are reported, not removed: this run did not create them.
for leftover in "${ARCHIVE}".partial.* "${DOWNLOADS}/${BUNDLE}".extract.* "${DOWNLOADS}/${BUNDLE}".stage.* \
    "${DEST}".partial.* "${MODELS_ROOT}"/extract.*; do
    [ -e "${leftover}" ] || [ -L "${leftover}" ] || continue
    log "note: ${leftover} is left over from an interrupted run; delete it when convenient"
done

command -v unzip >/dev/null 2>&1 || die "'unzip' is required"

if [ -f "${ARCHIVE}" ] && [ ! -L "${ARCHIVE}" ] && [ "$(sha256_of "${ARCHIVE}")" = "${ARCHIVE_SHA256}" ]; then
    log "using cached archive ${ARCHIVE}"
else
    [ ! -e "${ARCHIVE}" ] && [ ! -L "${ARCHIVE}" ] \
        || die "cached ${ARCHIVE} has the wrong hash; move it aside and re-run"
    command -v curl >/dev/null 2>&1 || die "'curl' is required"
    log "downloading ${URL}"
    partial="$(mktemp "${ARCHIVE}.partial.XXXXXX")"
    # In the background, so that an interrupt is handled at once instead of after the download.
    curl --fail --location --silent --show-error --proto '=https' --tlsv1.2 \
        --max-filesize 100000000 --output "${partial}" "${URL}" &
    curl_pid=$!
    if ! wait "${curl_pid}"; then
        curl_pid=""
        die "downloading ${URL} failed"
    fi
    curl_pid=""
    check_download "${partial}"
    mv -- "${partial}" "${ARCHIVE}"
    partial=""
    log "archive verified (sha256 ${ARCHIVE_SHA256})"
fi

extract_dir="$(mktemp -d "${DOWNLOADS}/${BUNDLE}.extract.XXXXXX")"
# -o: the directory is new and empty, so there is nothing to overwrite; -q: quiet.
# Naming each member means nothing else is extracted; unzip also strips any "../" components.
# shellcheck disable=SC2086 # word splitting of the fixed member list is intended
unzip -q -o "${ARCHIVE}" ${members} -d "${extract_dir}"

stage="$(mktemp -d "${DOWNLOADS}/${BUNDLE}.stage.XXXXXX")"
while IFS= read -r line; do
    [ -n "${line}" ] || continue
    member="${line%%|*}"; sum="${line##*|}"; name="${member#models/}"
    src="${extract_dir}/${member}"
    [ -f "${src}" ] && [ ! -L "${src}" ] || die "archive member ${member} is missing or not a regular file"
    got="$(sha256_of "${src}")"
    [ "${got}" = "${sum}" ] || die "${member}: sha256 ${got} != pinned ${sum}"
    mv -- "${src}" "${stage}/${name}"
    chmod 0644 "${stage}/${name}"
done <<EOF
${FILES}
EOF
# The extraction tree now only holds empty directories; rmdir refuses anything else. (find
# succeeds even when rmdir fails, hence the check.)
find "${extract_dir}" -depth -type d -exec rmdir {} \; 2>/dev/null
[ ! -d "${extract_dir}" ] || die "unzip wrote files that were not asked for"
extract_dir=""

for name in ${MODELS}; do cp "${SIDECARS}/${name}.json" "${stage}/${name}.json"; done
cat >"${stage}/NOTICE" <<EOF
Real-ESRGAN ncnn models (realesrgan-x4plus, realesrgan-x4plus-anime, realesr-animevideov3-x2/x3/x4)

Source:  ${URL}
SHA-256: ${ARCHIVE_SHA256}
Fetched: $(date -u +%Y-%m-%dT%H:%M:%SZ) by tools/models/fetch-dev-ncnn.sh

Licences:
  - Real-ESRGAN weights: BSD-3-Clause, Copyright (c) 2021 Xintao Wang
    https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE
  - Real-ESRGAN-ncnn-vulkan (ncnn conversion and bundle): MIT, Copyright (c) 2021 Xintao Wang
    https://github.com/xinntao/Real-ESRGAN-ncnn-vulkan/blob/master/LICENSE
The *.json files are Kinolift ModelSpec sidecars (Apache-2.0) from tools/models/ncnn-dev/.
EOF
# mktemp -d creates the directory readable by its owner only.
chmod 0755 "${stage}"
# mv would move the stage *into* an existing directory; the lock keeps other runs out, this
# catches anything else.
[ ! -e "${DEST}" ] && [ ! -L "${DEST}" ] || die "${DEST} appeared while this script ran; move it aside and re-run"
mv -- "${stage}" "${DEST}"
stage=""
installed_ok || die "post-install verification failed"
log "installed ${DEST}"
printf '%s\n' "${DEST}"
