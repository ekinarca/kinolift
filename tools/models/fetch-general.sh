#!/usr/bin/env bash
# Fetch Real-ESRGAN's fast general-purpose model for real footage and convert it for ncnn.
#
#   tools/models/fetch-general.sh               # download once, verify, convert, install; prints the dir
#   tools/models/fetch-general.sh --print-dir   # print the model dir only (fails if missing or stale)
#
# Result: third_party/models/realesr-general-x4v3/
#           realesr-general-x4v3.{param,bin,json}       strong denoise (denoise strength s = 1)
#           realesr-general-wdn-x4v3.{param,bin,json}   its weak-denoise twin (s = 0)
#           LICENSE (Real-ESRGAN's BSD-3-Clause text), NOTICE
#
# Where the weights come from (verified 2026-12-20):
#   realesr-general-x4v3.pth and realesr-general-wdn-x4v3.pth are assets of the xinntao/Real-ESRGAN
#   release v0.2.5.0 (uploaded 2022-08-30 and 2022-09-18); Real-ESRGAN's inference script downloads
#   them from these URLs. GitHub publishes no digest for them. The pinned SHA-256 values match the
#   ones recorded independently by OpenModelDB (4x-realesr-general-x4v3, 4x-realesr-general-wdn-x4v3)
#   and by the AUR python-realesrgan package for the same URLs.
#   Real-ESRGAN ships no ncnn files for these models, so tools/models/convert_srvgg.py converts the
#   PyTorch checkpoints. It reads them with a restricted unpickler that only rebuilds tensors, so
#   nothing in a checkpoint is executed. Its output is byte-for-byte deterministic and pinned below.
#
# Both models are SRVGGNetCompact (64 features, 32 body convolutions, PReLU, x4), and their .bin
# files share one layout. Blending them elementwise in float32, s * x4v3 + (1 - s) * wdn, is
# Real-ESRGAN's deep network interpolation: its --denoise_strength s, default 0.5. The x4v3
# sidecar names its twin ("denoise": {"weak": "realesr-general-wdn-x4v3", "default": 0.5}), so
# Kinolift blends the two when it loads x4v3 with a denoise strength.
#
# Requirements: curl and Python >= 3.9 (standard library only). Set PYTHON to choose the
# interpreter; otherwise python3, then python, is used. Runs on the bash 3.2 that ships with macOS,
# on Linux, and in Git Bash on Windows.
#
# Existing installs are never deleted: an install that no longer verifies is kept as
# <dir>.previous (older ones get a timestamp suffix). Conversion happens in a new, empty directory
# under third_party/models/downloads/, which the model catalog does not search, and the result is
# moved into place in one step, only after every file matches its pin.
#
# A run that fails or is interrupted leaves nothing behind but the verified checkpoints it has
# cached: its download and its staging directory are removed by exact path when it ends.
#
# Two runs never interleave: a run holds the lock third_party/models/downloads/<pack>.lock while
# it changes anything (tools/lib/fetch-lock.sh), and the lock records the holder's pid, host and
# start time. Another run fails at once while the holder is running; once the holder is gone
# (killed outright, or the machine went down), the next run takes the lock over. The lock and
# the clean-up are tested by tools/ci/test-fetch-locks.sh.

set -euo pipefail

# ---------------------------------------------------------------------------------------------
# Pins
# ---------------------------------------------------------------------------------------------
readonly RELEASE_URL="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0"
readonly PTH_SIZE="4885111"
readonly PACK="realesr-general-x4v3"
# model | checkpoint sha256 | .param sha256 | .bin sha256 | .json sha256
# The .param/.bin/.json values are convert_srvgg.py's output for these checkpoints and the sidecar
# fields below. They are identical across Python 3.9, 3.11, 3.13 and 3.14.
readonly MODELS="
realesr-general-x4v3|8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292|5dd4225f7c1be79dfe13f7eea1d5eeb498109871520276086016ab7d203a6dd9|bfdfaebf0b26be9442faa30b8cec617fe04a808ae2aa3616ece85b92d81ae0ce|bb844c504094fd6af7c4e9939fcf3d7f1a42c4c52cf418f37883566f7f93545e
realesr-general-wdn-x4v3|1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca|5dd4225f7c1be79dfe13f7eea1d5eeb498109871520276086016ab7d203a6dd9|26a607eb84bd114cde27ea9728de9fdeef4e1c33f4f92d88c5a7822b183857c9|d7099aa75438faf93c8bdd54318f818aab0caa7c6fe8f1ea7861b287d22fe058
"

# Sidecar fields (they are part of the pinned .json).
readonly PAD=10
readonly CONTEXT=34
readonly DENOISE_DEFAULT=0.5
readonly LICENSE_ID="BSD-3-Clause"
readonly NOTES_COMMON="SRVGGNetCompact x4 (64 features, 32 body convolutions, PReLU) converted to fp32 ncnn by tools/models/convert_srvgg.py; output blob is the final BinaryOp Add."
readonly NOTES_CONTEXT="Context 34: 34 stacked 3x3 convolutions (receptive radius 34); tiled fp32 output matches whole-frame output."

notes_for() {
    case "$1" in
        realesr-general-x4v3)
            printf '%s' "${NOTES_COMMON} Strong denoise (denoise strength s = 1). Its .bin and realesr-general-wdn-x4v3.bin share one layout: s * this + (1 - s) * wdn, elementwise in float32, is Real-ESRGAN's denoise_strength s (default 0.5). ${NOTES_CONTEXT}" ;;
        realesr-general-wdn-x4v3)
            printf '%s' "${NOTES_COMMON} Weak-denoise twin of realesr-general-x4v3 (denoise strength s = 0): keeps noise and film grain. ${NOTES_CONTEXT}" ;;
        *) return 1 ;;
    esac
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONVERTER="${SCRIPT_DIR}/convert_srvgg.py"
MODELS_ROOT="${REPO_ROOT}/third_party/models"
DEST="${MODELS_ROOT}/${PACK}"
DOWNLOADS="${MODELS_ROOT}/downloads"
# Held while this script changes anything, so that two runs cannot interleave (take_lock in
# tools/lib/fetch-lock.sh, which reads it).
# shellcheck disable=SC2034
LOCK="${DOWNLOADS}/${PACK}.lock"

log() { printf '[models] %s\n' "$*" >&2; }
die() { printf '[models] error: %s\n' "$*" >&2; exit 1; }

sha256_of() {
    if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | awk '{print $1}'
    else sha256sum "$1" | awk '{print $1}'; fi
}

# Real-ESRGAN's LICENSE at tag v0.2.5.0 (commit 685d429c81888252bdb10f56c7754baededc3823),
# verbatim: 1519 bytes, SHA-256 4a699ec4863d96a91fc265948a0c90033f7e8735d515524dcf3444736406e0c2.
license_text() {
    cat <<'EOF'
BSD 3-Clause License

Copyright (c) 2021, Xintao Wang
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
EOF
}

# The NOTICE written next to the models.
notice_text() {
    local line name pth_sum
    cat <<EOF
Real-ESRGAN general-purpose models for real footage, converted for ncnn

  realesr-general-x4v3       strong denoise (denoise strength s = 1)
  realesr-general-wdn-x4v3   weak denoise, keeps noise and grain (s = 0)

Sources (xinntao/Real-ESRGAN release v0.2.5.0):
EOF
    while IFS= read -r line; do
        [ -n "${line}" ] || continue
        IFS='|' read -r name pth_sum _ <<EOF
${line}
EOF
        printf '  %s/%s.pth\n    SHA-256 %s, %s bytes\n' "${RELEASE_URL}" "${name}" "${pth_sum}" "${PTH_SIZE}"
    done <<EOF
${MODELS}
EOF
    cat <<EOF
Fetched: $(date -u +%Y-%m-%dT%H:%M:%SZ) by tools/models/fetch-general.sh

The .param/.bin files are a format conversion of those weights by tools/models/convert_srvgg.py
(fp32, values unchanged). Blending the two .bin files elementwise, s * x4v3 + (1 - s) * wdn,
gives Real-ESRGAN's denoise strength s.

Licences:
  - Real-ESRGAN weights, and the .param/.bin converted from them: BSD-3-Clause,
    Copyright (c) 2021, Xintao Wang. The full licence text is in LICENSE next to this file
    and must accompany any redistribution of these models.
  - The *.json files are Kinolift ModelSpec sidecars (Apache-2.0) written by the converter.
EOF
}

# The model names, one per line.
model_names() {
    local line
    while IFS= read -r line; do
        [ -n "${line}" ] || continue
        printf '%s\n' "${line%%|*}"
    done <<EOF
${MODELS}
EOF
}

# Everything this run creates and has not handed over yet; cleanup removes it by exact path,
# then gives the lock back (release_lock).
partial=""        # a checkpoint download, until it is verified and becomes the cached .pth
curl_pid=""       # the curl writing it
stage=""          # the new install, until it is moved into place
converter_pid=""  # the converter writing into the stage, while it runs
converter_tmp=""  # the pid the converter names its temporary files after (<file>.tmp-<pid>)

# The lock (take_lock, release_lock, and signals while it changes hands): shared by the fetch
# scripts.
# shellcheck source=tools/lib/fetch-lock.sh
. "${REPO_ROOT}/tools/lib/fetch-lock.sh"

remove_file() {
    if [ -f "$1" ] || [ -L "$1" ]; then rm -- "$1"; fi
}

cleanup() {
    local status=$? name ext
    set +e
    # A second interrupt abandons the cleanup.
    trap - INT TERM HUP
    if [ -n "${curl_pid}" ]; then
        kill "${curl_pid}" 2>/dev/null
        wait "${curl_pid}" 2>/dev/null
    fi
    if [ -n "${converter_pid}" ]; then
        kill "${converter_pid}" 2>/dev/null
        wait "${converter_pid}" 2>/dev/null
    fi
    if [ -n "${partial}" ]; then remove_file "${partial}"; fi
    if [ -n "${stage}" ] && [ -d "${stage}" ]; then
        for name in $(model_names); do
            for ext in param bin json; do
                remove_file "${stage}/${name}.${ext}"
                if [ -n "${converter_tmp}" ]; then remove_file "${stage}/${name}.${ext}.tmp-${converter_tmp}"; fi
            done
        done
        remove_file "${stage}/LICENSE"
        remove_file "${stage}/NOTICE"
        rmdir -- "${stage}" 2>/dev/null || log "left ${stage}: it holds files this script did not create"
    fi
    release_lock
    exit "${status}"
}
trap cleanup EXIT
exit_on_signals

# True if $1 is a regular file, not a symlink.
regular_file() {
    [ -f "$1" ] && [ ! -L "$1" ]
}

# True if a regular file has the given SHA-256.
file_ok() {
    regular_file "$1" && [ "$(sha256_of "$1")" = "$2" ]
}

# True if every model file in directory $1 matches its pin and the licence is intact.
pack_ok() {
    local dir="$1" line name param_sum bin_sum json_sum
    while IFS= read -r line; do
        [ -n "${line}" ] || continue
        IFS='|' read -r name _ param_sum bin_sum json_sum <<EOF
${line}
EOF
        file_ok "${dir}/${name}.param" "${param_sum}" || return 1
        file_ok "${dir}/${name}.bin" "${bin_sum}" || return 1
        file_ok "${dir}/${name}.json" "${json_sum}" || return 1
    done <<EOF
${MODELS}
EOF
    regular_file "${dir}/LICENSE" || return 1
    license_text | cmp -s - "${dir}/LICENSE" || return 1
    regular_file "${dir}/NOTICE"
}

if [ "${1:-}" = "--print-dir" ]; then
    pack_ok "${DEST}" || die "${PACK} is not installed (or no longer matches its pins); run tools/models/fetch-general.sh"
    printf '%s\n' "${DEST}"
    exit 0
fi
[ $# -eq 0 ] || die "unknown argument: $1 (only --print-dir is accepted)"

if pack_ok "${DEST}"; then
    log "already installed and verified: ${DEST}"
    printf '%s\n' "${DEST}"
    exit 0
fi

mkdir -p "${DOWNLOADS}"
take_lock
if pack_ok "${DEST}"; then
    log "installed by another run meanwhile: ${DEST}"
    printf '%s\n' "${DEST}"
    exit 0
fi

# Runs killed outright (or older versions of this script) may have left temporary files behind.
# They are reported, not removed: this run did not create them.
for name in $(model_names); do
    for leftover in "${DOWNLOADS}/${name}".pth.partial.* "${DOWNLOADS}/${name}".??????; do
        [ -e "${leftover}" ] || [ -L "${leftover}" ] || continue
        log "note: ${leftover} is left over from an interrupted run; delete it when convenient"
    done
done
for leftover in "${DOWNLOADS}/${PACK}".stage.*; do
    [ -e "${leftover}" ] || [ -L "${leftover}" ] || continue
    log "note: ${leftover} is left over from an interrupted run; delete it when convenient"
done

# ---------------------------------------------------------------------------------------------
# Python: PYTHON if set (and then nothing else), otherwise python3, then python. -I (isolated
# mode) keeps the current directory, PYTHON* variables and user site-packages out of the import
# path. A Windows "python3" that is only the Microsoft Store alias fails the probe and is skipped.
# ---------------------------------------------------------------------------------------------
python_ok() {
    "$1" -I -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1
}

if [ -n "${PYTHON:-}" ]; then
    python_ok "${PYTHON}" || die "PYTHON=${PYTHON} is not a working Python 3.9 or newer"
    py="${PYTHON}"
else
    py=""
    for candidate in python3 python; do
        if command -v "${candidate}" >/dev/null 2>&1 && python_ok "${candidate}"; then
            py="${candidate}"
            break
        fi
    done
    [ -n "${py}" ] || die "Python 3.9 or newer is required (python3 or python on PATH, or set PYTHON)"
fi
[ -f "${CONVERTER}" ] || die "missing ${CONVERTER}"
if ! selftest="$("${py}" -I "${CONVERTER}" --self-test 2>&1 </dev/null)"; then
    printf '%s\n' "${selftest}" >&2
    die "convert_srvgg.py --self-test failed with ${py}"
fi
log "converter self-test passed ($("${py}" -I -c 'import platform; print(platform.python_version())'))"

# ---------------------------------------------------------------------------------------------
# Checkpoints: reuse the cache when its hash matches, otherwise download into a new file, check
# size and SHA-256, then move it into the cache.
# ---------------------------------------------------------------------------------------------
while IFS= read -r line; do
    [ -n "${line}" ] || continue
    IFS='|' read -r name pth_sum _ <<EOF
${line}
EOF
    cached="${DOWNLOADS}/${name}.pth"
    if file_ok "${cached}" "${pth_sum}"; then
        log "using cached ${cached}"
        continue
    fi
    if [ -e "${cached}" ] || [ -L "${cached}" ]; then
        die "cached ${cached} has the wrong hash (or is not a regular file); move it aside and re-run"
    fi
    command -v curl >/dev/null 2>&1 || die "'curl' is required"
    url="${RELEASE_URL}/${name}.pth"
    log "downloading ${url}"
    partial="$(mktemp "${cached}.partial.XXXXXX")"
    # In the background, so that an interrupt is handled at once instead of after the download.
    curl --fail --location --silent --show-error --proto '=https' --tlsv1.2 \
        --max-filesize 10000000 --output "${partial}" "${url}" </dev/null &
    curl_pid=$!
    if ! wait "${curl_pid}"; then
        curl_pid=""
        die "downloading ${url} failed"
    fi
    curl_pid=""
    size="$(wc -c <"${partial}" | tr -d ' ')"
    [ "${size}" = "${PTH_SIZE}" ] || die "${url}: the server sent ${size} bytes, expected ${PTH_SIZE}; the download was discarded"
    got="$(sha256_of "${partial}")"
    [ "${got}" = "${pth_sum}" ] || die "${url}: sha256 ${got} != pinned ${pth_sum}; the download was discarded"
    mv -- "${partial}" "${cached}"
    partial=""
    log "${name}.pth verified (sha256 ${pth_sum})"
done <<EOF
${MODELS}
EOF

# ---------------------------------------------------------------------------------------------
# Convert into a new, empty directory two levels below third_party/models (out of the model
# catalog's reach), check every output against its pin, then move the directory into place.
# ---------------------------------------------------------------------------------------------
stage="$(mktemp -d "${DOWNLOADS}/${PACK}.stage.XXXXXX")"
while IFS= read -r line; do
    [ -n "${line}" ] || continue
    IFS='|' read -r name pth_sum param_sum bin_sum json_sum <<EOF
${line}
EOF
    # The strong model's sidecar names its weak-denoise twin (the positional parameters are free
    # here: the command line was checked above).
    case "${name}" in
        realesr-general-x4v3) set -- --denoise-weak realesr-general-wdn-x4v3 --denoise-default "${DENOISE_DEFAULT}" ;;
        *) set -- ;;
    esac
    # In the background, so that an interrupt is handled at once; the converter names its
    # temporary files after its pid, by which cleanup removes them.
    "${py}" -I "${CONVERTER}" "${DOWNLOADS}/${name}.pth" "${stage}" --name "${name}" \
        --expect-sha256 "${pth_sum}" --num-feat 64 --num-conv 32 --scale 4 \
        --pad "${PAD}" --context "${CONTEXT}" "$@" --license "${LICENSE_ID}" \
        --source "${RELEASE_URL}/${name}.pth" --notes "$(notes_for "${name}")" </dev/null >/dev/null &
    converter_pid=$!
    converter_tmp="${converter_pid}"
    if ! wait "${converter_pid}"; then
        converter_pid=""
        die "converting ${name}.pth failed"
    fi
    converter_pid=""
    for ext in param bin json; do
        case "${ext}" in param) want="${param_sum}" ;; bin) want="${bin_sum}" ;; json) want="${json_sum}" ;; esac
        got="$(sha256_of "${stage}/${name}.${ext}")"
        [ "${got}" = "${want}" ] || die "${name}.${ext}: sha256 ${got} != pinned ${want}"
    done
    log "${name}: .param, .bin and .json match their pins"
done <<EOF
${MODELS}
EOF

license_text >"${stage}/LICENSE"
notice_text >"${stage}/NOTICE"
chmod 0644 "${stage}"/*
chmod 0755 "${stage}"
pack_ok "${stage}" || die "the staged install does not verify"

if [ -e "${DEST}" ] || [ -L "${DEST}" ]; then
    if [ -e "${DEST}.previous" ] || [ -L "${DEST}.previous" ]; then
        older="${DEST}.previous.$(date +%Y%m%d%H%M%S)"
        [ ! -e "${older}" ] || die "${older} already exists; move it aside and re-run"
        mv "${DEST}.previous" "${older}"
        log "kept the install before that as ${older}"
    fi
    mv "${DEST}" "${DEST}.previous"
    log "kept the old install (it no longer matches the pins) as ${DEST}.previous"
fi
# mv would move the stage *into* an existing directory; the lock keeps other runs out, this
# catches anything else.
[ ! -e "${DEST}" ] && [ ! -L "${DEST}" ] || die "${DEST} appeared while this script ran; move it aside and re-run"
mv -- "${stage}" "${DEST}"
stage=""
pack_ok "${DEST}" || die "post-install verification failed"
log "installed ${DEST}"
printf '%s\n' "${DEST}"
