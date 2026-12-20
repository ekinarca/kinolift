#!/usr/bin/env bash
# Fetch a pinned, SHA-256-verified FFmpeg 8.1 for Linux CI runners (tests and smoke tests only).
#
#   tools/ci/fetch-ffmpeg.sh                         # host platform; prints the bin directory
#   tools/ci/fetch-ffmpeg.sh --platform linuxarm64 --dest "${RUNNER_TEMP}/ci"
#
# Result: <dest>/ffmpeg/<build>/bin/{ffmpeg,ffprobe}  (default dest: third_party/ci)
#         <dest>/downloads/<archive>                  (the verified archive, reused next time)
#
# The builds are FFmpeg-Builds' static GPL builds of the 8.1 release branch, from the November
# 2026 month-end autobuild (month-end autobuilds are kept long-term; daily ones are pruned).
# They are used to run Kinolift in CI and are never bundled: Kinolift's release archives ship
# no FFmpeg. Windows: tools/ci/fetch-ffmpeg.ps1. macOS CI uses Homebrew's ffmpeg.
#
# The archive is untrusted data: it is size- and hash-checked, then only bin/ffmpeg and
# bin/ffprobe are extracted, into a new, empty directory that is moved into place once both
# programs run. Nothing is ever deleted.

set -euo pipefail

readonly RELEASE="autobuild-2026-11-30-12-45"
readonly BASE_URL="https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/${RELEASE}"
readonly BUILD="n8.1.3-1018-g945159fc5b"
# platform | archive | size | sha256 (GitHub's asset digest, checked against the download)
readonly PINS="
linux64|ffmpeg-${BUILD}-linux64-gpl-8.1.tar.xz|62407624|3bd3f0fbc19de29dc1ab395ca8539cd4f202d6a95be6a7ff7a8e2ddb966f92da
linuxarm64|ffmpeg-${BUILD}-linuxarm64-gpl-8.1.tar.xz|52312220|ecc3b94e08441bbb1d1ed4e1d27c6000d8f8e7069a74661db639b8228fce6fdd
"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

log() { printf '[ffmpeg] %s\n' "$*" >&2; }
die() { printf '[ffmpeg] error: %s\n' "$*" >&2; exit 1; }

PLATFORM=""
DEST="${REPO_ROOT}/third_party/ci"
while [ $# -gt 0 ]; do
    case "$1" in
        --platform) shift; [ $# -gt 0 ] || die "--platform needs a value"; PLATFORM="$1" ;;
        --dest) shift; [ $# -gt 0 ] || die "--dest needs a value"; DEST="$1" ;;
        -h|--help) sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
    shift
done
[ "$(uname -s)" = Linux ] || die "this script fetches Linux builds; on Windows use tools/ci/fetch-ffmpeg.ps1, on macOS 'brew install ffmpeg'"
if [ -z "${PLATFORM}" ]; then
    case "$(uname -m)" in
        x86_64|amd64) PLATFORM=linux64 ;;
        aarch64|arm64) PLATFORM=linuxarm64 ;;
        *) die "no pinned FFmpeg build for $(uname -m)" ;;
    esac
fi

pin="$(printf '%s\n' "${PINS}" | awk -F'|' -v p="${PLATFORM}" '$1 == p')"
[ -n "${pin}" ] || die "unknown platform ${PLATFORM} (linux64 or linuxarm64)"
ARCHIVE_NAME="$(printf '%s' "${pin}" | cut -d'|' -f2)"
SIZE="$(printf '%s' "${pin}" | cut -d'|' -f3)"
SHA256="$(printf '%s' "${pin}" | cut -d'|' -f4)"
STEM="${ARCHIVE_NAME%.tar.xz}"

mkdir -p "${DEST}"
DEST="$(cd "${DEST}" && pwd)"
DOWNLOADS="${DEST}/downloads"
INSTALL="${DEST}/ffmpeg/${STEM}"
ARCHIVE="${DOWNLOADS}/${ARCHIVE_NAME}"

sha256_of() { sha256sum "$1" | awk '{print $1}'; }

if [ -x "${INSTALL}/bin/ffmpeg" ] && [ -x "${INSTALL}/bin/ffprobe" ] \
    && [ "$(cat "${INSTALL}/kinolift-fetch.txt" 2>/dev/null || true)" = "${SHA256}  ${ARCHIVE_NAME}" ]; then
    log "already installed: ${INSTALL}"
    printf '%s\n' "${INSTALL}/bin"
    exit 0
fi
[ ! -e "${INSTALL}" ] || die "${INSTALL} exists but is not a verified install; move it aside and re-run"

command -v curl >/dev/null 2>&1 || die "'curl' is required"
command -v xz >/dev/null 2>&1 || die "'xz' is required (apt install xz-utils)"
mkdir -p "${DOWNLOADS}"
if [ -f "${ARCHIVE}" ] && [ "$(sha256_of "${ARCHIVE}")" = "${SHA256}" ]; then
    log "using cached ${ARCHIVE}"
else
    [ ! -e "${ARCHIVE}" ] || die "cached ${ARCHIVE} has the wrong hash; move it aside and re-run"
    url="${BASE_URL}/${ARCHIVE_NAME}"
    log "downloading ${url}"
    partial="${ARCHIVE}.partial.$$"
    curl --fail --location --silent --show-error --proto '=https' --tlsv1.2 \
        --retry 5 --retry-all-errors --connect-timeout 30 --max-filesize 200000000 \
        --output "${partial}" "${url}"
    got_size="$(wc -c <"${partial}" | tr -d ' ')"
    [ "${got_size}" = "${SIZE}" ] || die "downloaded ${got_size} bytes, expected ${SIZE} (left at ${partial})"
    got="$(sha256_of "${partial}")"
    [ "${got}" = "${SHA256}" ] || die "sha256 ${got} != pinned ${SHA256} (left at ${partial})"
    mv "${partial}" "${ARCHIVE}"
    log "verified ${ARCHIVE_NAME} (sha256 ${SHA256})"
fi

mkdir -p "${DEST}/ffmpeg"
stage="$(mktemp -d "${DEST}/ffmpeg/.extract.XXXXXX")"
# Only the named members; GNU tar refuses absolute names and strips nothing else.
tar -xJf "${ARCHIVE}" -C "${stage}" --no-same-owner --no-same-permissions \
    "${STEM}/bin/ffmpeg" "${STEM}/bin/ffprobe" \
    || die "${ARCHIVE_NAME} does not have the expected layout (${STEM}/bin/ffmpeg and ffprobe)"
for tool in ffmpeg ffprobe; do
    f="${stage}/${STEM}/bin/${tool}"
    [ -f "${f}" ] && [ ! -L "${f}" ] || die "${tool} in the archive is not a regular file"
    chmod 0755 "${f}"
    "${f}" -hide_banner -version >/dev/null || die "the downloaded ${tool} does not run on this machine"
done
printf '%s  %s\n' "${SHA256}" "${ARCHIVE_NAME}" >"${stage}/${STEM}/kinolift-fetch.txt"
mv "${stage}/${STEM}" "${INSTALL}"
rmdir "${stage}"
log "installed $("${INSTALL}/bin/ffmpeg" -hide_banner -version | head -n 1)"
printf '%s\n' "${INSTALL}/bin"
