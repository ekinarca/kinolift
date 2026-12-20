#!/usr/bin/env bash
# Smoke-test a kinolift release archive the way a user runs it (macOS and Linux archives).
#
#   tools/smoke-test.sh target/dist/kinolift-0.1.0-aarch64-apple-darwin.tar.gz
#   tools/smoke-test.sh ARCHIVE --expect-version 0.1.0 --gpu require --ffmpeg-dir /opt/ffmpeg/bin
#
# Windows archives: tools/smoke-test.ps1.
#
# The archive is extracted into a new directory outside the repository and run from there with
# every variable that could point Kinolift at files outside the archive removed from the
# environment (KINOLIFT_MODELS, KINOLIFT_VULKAN_DRIVER, KINOLIFT_FFMPEG_DIR, VK_ICD_FILENAMES,
# VK_DRIVER_FILES, NCNN_VULKAN_DRIVER, DYLD_*/LD_* library paths, ...). It checks:
#   1. the layout: program, models, licences, docs; on macOS MoltenVK next to the program
#   2. kinolift --version
#   3. kinolift models --json: every model sidecar in the archive is found, from inside the
#      archive, without problems
#   4. kinolift doctor --json: runs, finds FFmpeg, lists the GPUs it sees; on macOS its Vulkan
#      library is the archive's libMoltenVK.dylib, and with --gpu require it sees a Vulkan GPU
#   5. real upscales on the CPU of a 12-frame lavfi clip (96x64): realesr-animevideov3-x2 and,
#      when the archive has it, realesr-general-x4v3 at x4 and the default run (no -m, no
#      --scale: the general model at twice the size); Kinolift verifies each output and ffprobe
#      checks its size and frame count
#   6. the same x2 upscale on the GPU. --gpu try (default) reports the result, --gpu require
#      fails without a working GPU path, --gpu skip does not try. On macOS a GPU run must have
#      loaded the libMoltenVK.dylib inside the archive and no other.
#   7. through a symbolic link to the program in another directory, as people put kinolift on
#      their PATH: steps 3 and 4 again, and the x2 upscale (on the GPU when step 6 got one). On
#      macOS, copies of MoltenVK named libMoltenVK.dylib, libvulkan.dylib and libvulkan.1.dylib
#      are planted in the link's directory and in the directory kinolift runs in, and none may
#      be loaded.
#
# Needs tar, python3, and ffmpeg + ffprobe 7.1 or newer: on PATH or in --ffmpeg-dir DIR (passed
# to kinolift as --ffmpeg-dir, since KINOLIFT_FFMPEG_DIR is removed from its environment).
# The archive's .sha256 file, when present next to it, is checked first.
#
# Nothing is deleted: the work directory is kept for inspection and its path is printed.
# Works with the bash 3.2 that ships with macOS.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"

log() { printf '[smoke] %s\n' "$*" >&2; }
warn() { printf '[smoke] warning: %s\n' "$*" >&2; }
die() { printf '[smoke] FAILED: %s\n' "$*" >&2; exit 1; }

ARCHIVE=""
WORK=""
EXPECT_VERSION=""
GPU_MODE="try"
FFMPEG_DIR=""
ALLOW_INCOMPLETE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --work-dir) shift; [ $# -gt 0 ] || die "--work-dir needs a value"; WORK="$1" ;;
        --expect-version) shift; [ $# -gt 0 ] || die "--expect-version needs a value"; EXPECT_VERSION="${1#v}" ;;
        --gpu) shift; [ $# -gt 0 ] || die "--gpu needs a value"; GPU_MODE="$1" ;;
        --ffmpeg-dir) shift; [ $# -gt 0 ] || die "--ffmpeg-dir needs a value"; FFMPEG_DIR="$1" ;;
        --allow-incomplete) ALLOW_INCOMPLETE=1 ;;
        -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; exit 0 ;;
        -*) die "unknown option: $1 (see --help)" ;;
        *) [ -z "${ARCHIVE}" ] || die "one archive at a time"; ARCHIVE="$1" ;;
    esac
    shift
done
[ -n "${ARCHIVE}" ] || die "usage: tools/smoke-test.sh ARCHIVE [options] (see --help)"
case "${GPU_MODE}" in try|require|skip) ;; *) die "--gpu takes try, require or skip" ;; esac
case "${ARCHIVE}" in *.tar.gz) ;; *.zip) die "Windows archives are tested by tools/smoke-test.ps1" ;; *) die "${ARCHIVE} is not a .tar.gz" ;; esac
[ -f "${ARCHIVE}" ] || die "no such archive: ${ARCHIVE}"
ARCHIVE="$(cd "$(dirname "${ARCHIVE}")" && pwd -P)/$(basename "${ARCHIVE}")"
command -v python3 >/dev/null 2>&1 || die "python3 is required"

if [ -n "${FFMPEG_DIR}" ]; then
    FFMPEG_DIR="$(cd "${FFMPEG_DIR}" && pwd -P)" || die "--ffmpeg-dir does not exist"
    FFMPEG="${FFMPEG_DIR}/ffmpeg"
    FFPROBE="${FFMPEG_DIR}/ffprobe"
else
    FFMPEG="$(command -v ffmpeg || true)"
    FFPROBE="$(command -v ffprobe || true)"
fi
[ -n "${FFMPEG}" ] && [ -x "${FFMPEG}" ] || die "ffmpeg not found (install FFmpeg 7.1+ or pass --ffmpeg-dir)"
[ -n "${FFPROBE}" ] && [ -x "${FFPROBE}" ] || die "ffprobe not found (install FFmpeg 7.1+ or pass --ffmpeg-dir)"

if [ -f "${ARCHIVE}.sha256" ]; then
    want="$(awk '{print $1}' "${ARCHIVE}.sha256")"
    if command -v shasum >/dev/null 2>&1; then got="$(shasum -a 256 "${ARCHIVE}" | awk '{print $1}')"
    else got="$(sha256sum "${ARCHIVE}" | awk '{print $1}')"; fi
    [ "${got}" = "${want}" ] || die "SHA-256 of ${ARCHIVE} is ${got}, its .sha256 file says ${want}"
    log "checksum ok: ${got}"
fi

if [ -z "${WORK}" ]; then
    WORK="$(mktemp -d "${TMPDIR:-/tmp}/kinolift-smoke.XXXXXX")"
else
    mkdir -p "${WORK}"
    [ -z "$(ls -A "${WORK}")" ] || die "the work directory ${WORK} is not empty"
fi
WORK="$(cd "${WORK}" && pwd -P)"
case "${WORK}/" in "${REPO_ROOT}/"*) die "the work directory must be outside the repository (${REPO_ROOT})" ;; esac
log "work directory: ${WORK}"

mkdir "${WORK}/pkg"
tar -xzf "${ARCHIVE}" -C "${WORK}/pkg"
top="$(ls -A "${WORK}/pkg")"
[ "$(printf '%s\n' "${top}" | wc -l | tr -d ' ')" = 1 ] || die "the archive must hold exactly one top-level directory, found: ${top}"
PKG="${WORK}/pkg/${top}"
[ -d "${PKG}" ] || die "the archive's top-level entry ${top} is not a directory"
case "${top}" in kinolift-*-*) ;; *) die "unexpected top-level directory name ${top}" ;; esac
case "$(basename "${ARCHIVE}")" in "${top}.tar.gz") ;; *) die "archive name does not match its top-level directory ${top}" ;; esac
EXE="${PKG}/kinolift"

# ---------------------------------------------------------------------------------------------
# 1. Layout
# ---------------------------------------------------------------------------------------------
require_file() { [ -f "${PKG}/$1" ] || die "the archive has no $1"; }
[ -x "${EXE}" ] || die "the archive has no executable kinolift"
for f in BUILDINFO.txt LICENSES/README.txt LICENSES/kinolift/LICENSE-AGPL LICENSES/kinolift/LICENSE-APACHE \
    LICENSES/rust-crates.txt LICENSES/ncnn/LICENSE.txt LICENSES/glslang/LICENSE.txt \
    LICENSES/models/Real-ESRGAN.LICENSE.txt LICENSES/models/Real-ESRGAN-ncnn-vulkan.LICENSE.txt; do
    require_file "${f}"
done
if [ -f "${PKG}/INCOMPLETE.txt" ]; then
    [ "${ALLOW_INCOMPLETE}" -eq 1 ] || die "the archive is marked INCOMPLETE: $(tr '\n' ' ' < "${PKG}/INCOMPLETE.txt")"
    warn "the archive is marked INCOMPLETE (allowed by --allow-incomplete)"
else
    require_file README.md
    require_file CHANGELOG.md
fi
IS_MAC=0
case "${top}" in
    *-apple-darwin)
        IS_MAC=1
        [ "$(uname -s)" = Darwin ] || die "${top} is a macOS archive"
        require_file libMoltenVK.dylib
        require_file MoltenVK_icd.json
        require_file LICENSES/MoltenVK/LICENSE ;;
    *-linux-gnu) [ "$(uname -s)" = Linux ] || die "${top} is a Linux archive" ;;
    *) die "unexpected target in ${top}" ;;
esac
# The program must be built for the archive's target (an x86_64 macOS archive runs under
# Rosetta 2 on Apple silicon, so running it alone proves nothing about its architecture).
if command -v file >/dev/null 2>&1; then
    desc="$(file -b "${EXE}")"
    case "${top}:${desc}" in
        *-x86_64-*:*x86-64*|*-x86_64-*:*x86_64*|*-aarch64-*:*aarch64*|*-aarch64-*:*arm64*) ;;
        *) die "kinolift is '${desc}', which does not match ${top}" ;;
    esac
else
    warn "'file' is not installed; not checking the program's architecture"
fi
sidecars="$(cd "${PKG}" && find models -mindepth 2 -maxdepth 2 -name '*.json' | LC_ALL=C sort)"
[ -n "${sidecars}" ] || die "the archive has no model sidecars under models/<bundle>/"
log "layout ok ($(printf '%s\n' "${sidecars}" | wc -l | tr -d ' ') models)"

# Run kinolift as a user would: from an unrelated directory, with nothing in the environment
# that points outside the archive.
CLEAN_ENV="env"
for v in KINOLIFT_MODELS KINOLIFT_DEV_MODELS KINOLIFT_VULKAN_DRIVER KINOLIFT_NCNN_DIR \
    KINOLIFT_FFMPEG_DIR VK_ICD_FILENAMES VK_DRIVER_FILES VK_ADD_DRIVER_FILES VK_LAYER_PATH \
    VK_ADD_LAYER_PATH VK_INSTANCE_LAYERS VK_LOADER_LAYERS_ENABLE NCNN_VULKAN_DRIVER \
    DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH DYLD_FRAMEWORK_PATH DYLD_INSERT_LIBRARIES \
    LD_LIBRARY_PATH LD_PRELOAD; do
    CLEAN_ENV="${CLEAN_ENV} -u ${v}"
done
# NAME=value words to add to kinolift's environment, for one run at a time.
EXTRA_ENV=()
mkdir "${WORK}/run"
kl() {
    # shellcheck disable=SC2086 # CLEAN_ENV is "env -u A -u B ...": split on purpose
    if [ -n "${FFMPEG_DIR}" ]; then
        (cd "${WORK}/run" && ${CLEAN_ENV} NO_COLOR=1 ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} "${EXE}" --ffmpeg-dir "${FFMPEG_DIR}" "$@")
    else
        (cd "${WORK}/run" && ${CLEAN_ENV} NO_COLOR=1 ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} "${EXE}" "$@")
    fi
}

# ---------------------------------------------------------------------------------------------
# 2. Version
# ---------------------------------------------------------------------------------------------
# shellcheck disable=SC2086
version="$(cd "${WORK}/run" && ${CLEAN_ENV} "${EXE}" --version)" || die "kinolift --version failed"
case "${top}" in "kinolift-${version#kinolift }-"*) ;; *) die "'${version}' does not match the archive name ${top}" ;; esac
if [ -n "${EXPECT_VERSION}" ] && [ "${version}" != "kinolift ${EXPECT_VERSION}" ]; then
    die "kinolift --version printed '${version}', expected 'kinolift ${EXPECT_VERSION}'"
fi
log "version ok: ${version}"

# ---------------------------------------------------------------------------------------------
# 3. Models
# ---------------------------------------------------------------------------------------------
# Checks kinolift models --json (in $1): every sidecar in the archive is found, from the archive.
check_models() {
    python3 -I - "${PKG}" "$1" <<'PY'
import json, os, sys
pkg = os.path.realpath(sys.argv[1])
doc = json.load(open(sys.argv[2], encoding="utf-8"))
def inside(p):
    return os.path.realpath(p).startswith(pkg + os.sep)
packaged = set()
for bundle in sorted(os.listdir(os.path.join(pkg, "models"))):
    d = os.path.join(pkg, "models", bundle)
    if os.path.isdir(d):
        packaged.update(os.path.realpath(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".json"))
found = {os.path.realpath(m["sidecar"]): m["name"] for m in doc["models"]}
errors = []
if not doc["dirs"] or os.path.realpath(doc["dirs"][0]) != os.path.join(pkg, "models"):
    errors.append(f"the first model directory searched is {doc['dirs'][:1]}, not the archive's models/")
for s in sorted(packaged - set(found)):
    errors.append(f"packaged sidecar not found by kinolift: {s}")
for s, name in sorted(found.items()):
    if not inside(s):
        errors.append(f"model {name} was found outside the archive: {s}")
for p in doc.get("problems", []):
    where = p.get("sidecar", "") if isinstance(p, dict) else str(p)
    if inside(where):
        errors.append(f"problem inside the archive: {p}")
    else:
        print(f"[smoke] warning: problem outside the archive (ignored): {p}", file=sys.stderr)
for e in errors:
    print(f"[smoke] {e}", file=sys.stderr)
if errors:
    sys.exit(1)
PY
}
kl models --json > "${WORK}/models.json" || die "kinolift models --json failed"
check_models "${WORK}/models.json" || die "kinolift models --json is not right (see above)"
model_names="$(python3 -I -c 'import json,sys; print(" ".join(sorted(m["name"] for m in json.load(open(sys.argv[1]))["models"])))' "${WORK}/models.json")"
log "models ok: ${model_names}"

# ---------------------------------------------------------------------------------------------
# 4. Doctor
# ---------------------------------------------------------------------------------------------
# Checks kinolift doctor --json (in $1), and reports what it found.
check_doctor() {
    python3 -I - "${PKG}" "$1" "${IS_MAC}" "${GPU_MODE}" <<'PY'
import json, os, sys
pkg = os.path.realpath(sys.argv[1])
d = json.load(open(sys.argv[2], encoding="utf-8"))
is_mac, gpu_mode = sys.argv[3] == "1", sys.argv[4]
hw = d["hardware"]
errors = []
ff = d.get("ffmpeg") or {}
if not isinstance(ff.get("version"), str):
    errors.append("doctor found no FFmpeg version")
working = [e["name"] for e in d.get("encoders", []) if e.get("works")]
if "ffv1" not in working:
    errors.append(f"FFV1 does not work according to doctor: {working}")
outside = [m["sidecar"] for m in d["models"]["found"] if not os.path.realpath(m["sidecar"]).startswith(pkg + os.sep)]
if outside:
    errors.append(f"doctor found models outside the archive: {outside}")
# The hardware probe must load the Vulkan library the fast tier loads: on macOS the archive's
# MoltenVK, wherever the archive is and whatever directory kinolift runs from.
library = (hw.get("vulkan_library") or {}).get("path")
if is_mac:
    bundled = os.path.realpath(os.path.join(pkg, "libMoltenVK.dylib"))
    if not library:
        errors.append(f"doctor loaded no Vulkan library (hardware.vulkan_library); it must be the archive's {bundled}")
    elif os.path.realpath(library) != bundled:
        errors.append(f"doctor's Vulkan library (hardware.vulkan_library) is {library}, not the archive's {bundled}")
gpus = [f"{g.get('name')} ({(g.get('vulkan') or {}).get('driver_name') or 'no Vulkan'})" for g in hw["gpus"]]
if gpu_mode == "require" and not any(g.get("vulkan") for g in hw["gpus"]):
    errors.append(f"--gpu require, but doctor sees no GPU through Vulkan (Vulkan library: {library or 'none'}; GPUs: {'; '.join(gpus) if gpus else 'none'})")
for e in errors:
    print(f"[smoke] {e}", file=sys.stderr)
if errors:
    sys.exit(1)
print(f"[smoke] doctor ok: FFmpeg {ff['version']} at {ff.get('ffmpeg')}; encoders {', '.join(working)}", file=sys.stderr)
print(f"[smoke] Vulkan library: {library or 'none'}", file=sys.stderr)
print(f"[smoke] GPUs: {'; '.join(gpus) if gpus else 'none'}", file=sys.stderr)
PY
}
kl doctor --json > "${WORK}/doctor.json" 2> "${WORK}/doctor.log" || { cat "${WORK}/doctor.log" >&2; die "kinolift doctor --json failed"; }
check_doctor "${WORK}/doctor.json" || die "kinolift doctor --json is not right (see above)"

# ---------------------------------------------------------------------------------------------
# 5./6. Real upscales
# ---------------------------------------------------------------------------------------------
"${FFMPEG}" -nostdin -hide_banner -loglevel error -f lavfi -i "testsrc2=size=96x64:rate=12" \
    -frames:v 12 -pix_fmt yuv420p -c:v ffv1 "${WORK}/run/in.mkv" || die "ffmpeg could not make the test clip"

check_run() { # label scale ndjson output
    python3 -I - "$1" "$2" "$3" <<'PY' || return 1
import json, sys
label, scale, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
events = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
if not events:
    sys.exit(f"[smoke] {label}: no events")
last = events[-1]
if last.get("event") != "done":
    sys.exit(f"[smoke] {label}: the job did not finish: {last}")
if not last.get("verify", {}).get("ok") or last.get("frames") != 12:
    sys.exit(f"[smoke] {label}: verification failed: {last}")
plans = [e for e in events if e.get("event") == "plan"]
if not plans or (plans[0]["output_width"], plans[0]["output_height"]) != (96 * scale, 64 * scale):
    sys.exit(f"[smoke] {label}: unexpected plan: {plans[:1]}")
print(plans[0]["processor"])
PY
    out_size="$("${FFPROBE}" -v error -select_streams v:0 -count_frames \
        -show_entries stream=width,height,nb_read_frames -of csv=p=0 "$4")"
    [ "${out_size}" = "$((96 * $2)),$((64 * $2)),12" ] || { log "$1: ffprobe says ${out_size}"; return 1; }
}

# Upscales the clip with MODEL to SCALE times its size on DEVICE, asking for that size with
# --scale. MODEL "default" names neither a model nor a size, as a user who names nothing: the
# general model at twice the size, which SCALE must then be.
upscale() { # label model scale device
    local label="$1" model="$2" scale="$3" device="$4" out processor status
    local options=(-m "${model}" --scale "${scale}")
    [ "${model}" = default ] && options=()
    out="${WORK}/run/out-${label}.mkv"
    if kl run "${WORK}/run/in.mkv" -o "${out}" ${options[@]+"${options[@]}"} --device "${device}" \
        --codec ffv1 --json > "${WORK}/run-${label}.ndjson" 2> "${WORK}/run-${label}.log"; then
        processor="$(check_run "${label}" "${scale}" "${WORK}/run-${label}.ndjson" "${out}")" || return 1
        case "${device}:${processor}" in
            cpu:*" on CPU"|gpu*:*" on Vulkan: "*) ;;
            *) log "${label}: ran as '${processor}', not on the requested device ${device}"; return 1 ;;
        esac
        case "${model}:${processor}" in
            default:"general (realesr-general-x4v3, denoise 0.5) ×4 resampled to ×2 "*) ;;
            default:*) log "${label}: the default ran as '${processor}', not the general model at x2"; return 1 ;;
        esac
        log "${label} ok: ${processor}"
        return 0
    else
        status=$?
    fi
    log "${label}: kinolift run failed (exit ${status}); last lines:"
    tail -n 5 "${WORK}/run-${label}.ndjson" "${WORK}/run-${label}.log" >&2 || true
    return 1
}

# The files named NAME that a dyld log (DYLD_PRINT_LIBRARIES) says were loaded, one path per line.
dyld_loaded() { # log name
    sed -n 's/^dyld\[[0-9]*\]: <[^>]*> //p' "$1" \
        | awk -v suffix="/$2" 'length($0) >= length(suffix) && substr($0, length($0) - length(suffix) + 1) == suffix' \
        | LC_ALL=C sort -u
}

# The directory a file is in, with links resolved.
real_dir() { (cd "$(dirname "$1")" && pwd -P); }

# Fails unless the run that wrote the dyld log $2 loaded a libMoltenVK.dylib, and only the
# archive's; $1 names the run in messages.
moltenvk_from_archive() { # what log
    local loaded lib
    [ -s "$2" ] || die "dyld wrote no log to $2, so which MoltenVK $1 loaded is unknown"
    loaded="$(dyld_loaded "$2" libMoltenVK.dylib)"
    [ -n "${loaded}" ] || die "$1 did not load any libMoltenVK.dylib"
    while IFS= read -r lib; do
        [ "$(real_dir "${lib}")" = "${PKG}" ] || die "$1 loaded ${lib}, not the archive's libMoltenVK.dylib"
    done <<EOF
${loaded}
EOF
    log "MoltenVK loaded from the archive: ${loaded}"
}

upscale cpu-x2 realesr-animevideov3-x2 2 cpu || die "CPU upscale with realesr-animevideov3-x2"
case " ${model_names} " in
    *" realesr-general-x4v3 "*)
        upscale cpu-general-x4 realesr-general-x4v3 4 cpu || die "CPU upscale with realesr-general-x4v3"
        upscale cpu-default default 2 cpu || die "CPU upscale with the defaults (the general model at x2)" ;;
    *) warn "the archive has no realesr-general-x4v3; skipping its upscale" ;;
esac

gpu_ok=0
if [ "${GPU_MODE}" != skip ]; then
    if [ "${IS_MAC}" -eq 1 ]; then
        # dyld logs every image it loads, dlopen included: the GPU run must have loaded the
        # archive's MoltenVK and no other. The log goes to a file: the ffmpeg processes kinolift
        # starts inherit the variables, and on their stderr dyld's lines would read as decode
        # errors to kinolift's verification.
        dyld_log="${WORK}/run-gpu-x2.dyld.log"
        EXTRA_ENV=(DYLD_PRINT_LIBRARIES=1 "DYLD_PRINT_TO_FILE=${dyld_log}")
        if upscale gpu-x2 realesr-animevideov3-x2 2 gpu; then gpu_ok=1; fi
        EXTRA_ENV=()
        if [ "${gpu_ok}" -eq 1 ]; then moltenvk_from_archive "the GPU run" "${dyld_log}"; fi
    elif upscale gpu-x2 realesr-animevideov3-x2 2 gpu; then
        gpu_ok=1
    fi
    if [ "${gpu_ok}" -eq 0 ]; then
        [ "${GPU_MODE}" = require ] && die "the GPU upscale failed and --gpu require was given"
        warn "no working GPU path on this machine (the CPU path passed); see ${WORK}/run-gpu-x2.log"
    fi
fi

# ---------------------------------------------------------------------------------------------
# 7. Through a link
# ---------------------------------------------------------------------------------------------
# People put a link to kinolift in a directory on their PATH. Started through such a link, from
# the same unrelated directory, kinolift must still take its models and, on macOS, its MoltenVK
# from the archive: never from the link's directory or the directory it runs in.
mkdir "${WORK}/link"
ln -s "${PKG}/kinolift" "${WORK}/link/kinolift"
EXE="${WORK}/link/kinolift"
log "through a link: ${EXE} -> ${PKG}/kinolift"
link_device=cpu
if [ "${GPU_MODE}" != skip ] && [ "${gpu_ok}" -eq 1 ]; then link_device=gpu; fi
if [ "${IS_MAC}" -eq 1 ]; then
    # Valid libraries under the names a Vulkan library could be looked up by, so that dyld's log
    # shows any that is loaded. dyld looks for a bare library name in the current directory.
    planted=(libMoltenVK.dylib libvulkan.dylib libvulkan.1.dylib)
    for name in "${planted[@]}"; do
        cp "${PKG}/libMoltenVK.dylib" "${WORK}/link/${name}"
        cp "${PKG}/libMoltenVK.dylib" "${WORK}/run/${name}"
    done
    link_log="${WORK}/link.dyld.log"
    EXTRA_ENV=(DYLD_PRINT_LIBRARIES=1 "DYLD_PRINT_TO_FILE=${link_log}")
fi
kl models --json > "${WORK}/link-models.json" || die "through a link: kinolift models --json failed"
check_models "${WORK}/link-models.json" || die "through a link: kinolift models --json is not right (see above)"
kl doctor --json > "${WORK}/link-doctor.json" 2> "${WORK}/link-doctor.log" \
    || { cat "${WORK}/link-doctor.log" >&2; die "through a link: kinolift doctor --json failed"; }
check_doctor "${WORK}/link-doctor.json" || die "through a link: kinolift doctor --json is not right (see above)"
upscale "link-${link_device}-x2" realesr-animevideov3-x2 2 "${link_device}" \
    || die "through a link: the ${link_device} upscale with realesr-animevideov3-x2"
EXTRA_ENV=()
if [ "${IS_MAC}" -eq 1 ]; then
    for name in "${planted[@]}"; do
        dyld_loaded "${link_log}" "${name}"
    done > "${WORK}/link.loaded.txt"
    while IFS= read -r lib; do
        case "$(real_dir "${lib}")" in
            "${WORK}/link"|"${WORK}/run") die "through a link, kinolift loaded the planted ${lib}" ;;
        esac
    done < "${WORK}/link.loaded.txt"
    log "through a link: none of the libraries planted in ${WORK}/link and ${WORK}/run was loaded"
    if [ "${link_device}" = gpu ]; then moltenvk_from_archive "the GPU run through a link" "${link_log}"; fi
fi
log "through a link ok"

log "PASSED: ${top} (work directory ${WORK})"
