#!/usr/bin/env bash
# Set up a Kinolift development checkout on macOS or Linux, from a fresh clone to `cargo test`.
#
#   tools/bootstrap.sh            # check prerequisites, then build and fetch everything
#   tools/bootstrap.sh --check    # check prerequisites only
#   tools/bootstrap.sh --jobs 8   # limit the parallel C++ build jobs of the ncnn build
#
# Steps, each idempotent (a second run only re-verifies):
#   1. tools/ncnn/build.sh              static ncnn for the host target   -> third_party/ncnn/
#   2. tools/models/fetch-dev-ncnn.sh   Real-ESRGAN ncnn models           -> third_party/models/
#   3. tools/models/fetch-general.sh    realesr-general-x4v3 (converted)  -> third_party/models/
#   4. tools/moltenvk/fetch.sh          macOS only: the Vulkan driver     -> third_party/moltenvk/
#
# Windows: tools/bootstrap.ps1. Nothing is installed system-wide, and nothing is deleted.
# Works with the bash 3.2 that ships with macOS.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
readonly FFMPEG_MIN="7.1"

CHECK_ONLY=0
JOBS=""
while [ $# -gt 0 ]; do
    case "$1" in
        --check) CHECK_ONLY=1 ;;
        --jobs|-j) shift; [ $# -gt 0 ] || { echo "--jobs needs a value" >&2; exit 2; }; JOBS="$1" ;;
        -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done

if [ -t 2 ] && [ -z "${NO_COLOR:-}" ]; then
    BOLD=$'\033[1m'; RED=$'\033[31m'; YELLOW=$'\033[33m'; GREEN=$'\033[32m'; RESET=$'\033[0m'
else
    BOLD=""; RED=""; YELLOW=""; GREEN=""; RESET=""
fi
log() { printf '%s[bootstrap]%s %s\n' "${BOLD}" "${RESET}" "$*" >&2; }
ok() { printf '  %sok%s       %s\n' "${GREEN}" "${RESET}" "$*" >&2; }
missing() { printf '  %smissing%s  %s\n' "${RED}" "${RESET}" "$*" >&2; FAILED=$((FAILED + 1)); }
optional() { printf '  %soptional%s %s\n' "${YELLOW}" "${RESET}" "$*" >&2; }
hint() { printf '           %s\n' "$*" >&2; }
die() { printf '%s[bootstrap] error:%s %s\n' "${RED}" "${RESET}" "$*" >&2; exit 1; }

# The oldest Rust the workspace builds with: Cargo.toml's rust-version, read rather than copied so
# that the check cannot fall behind it.
MSRV="$(awk -F'"' '/^rust-version = "[0-9][0-9.]*"$/ { print $2; exit }' "${REPO_ROOT}/Cargo.toml")"
[ -n "${MSRV}" ] || die "cannot read the workspace's rust-version from ${REPO_ROOT}/Cargo.toml"
readonly MSRV

OS="$(uname -s)"
DISTRO=""
if [ "${OS}" = Linux ] && [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091 # os-release is a system file of the machine this runs on
    DISTRO="$(. /etc/os-release && printf '%s %s' "${ID:-}" "${ID_LIKE:-}")"
fi
case "${OS}" in Darwin|Linux) ;; *) die "unsupported OS ${OS}; on Windows run tools/bootstrap.ps1" ;; esac

# How to install a package on this machine: install_hint <macOS formula> <apt> <dnf> <pacman>
install_hint() {
    case "${OS}" in
        Darwin) hint "brew install $1    (Homebrew: https://brew.sh)" ;;
        Linux)
            case " ${DISTRO} " in
                *" debian "*|*" ubuntu "*) hint "sudo apt install $2" ;;
                *" fedora "*|*" rhel "*|*" centos "*) hint "sudo dnf install $3" ;;
                *" arch "*) hint "sudo pacman -S --needed $4" ;;
                *) hint "install with your package manager: $2 (Debian/Ubuntu names)" ;;
            esac ;;
    esac
}

# version_at_least <have> <want>, dotted numeric versions
version_at_least() {
    printf '%s\n%s\n' "$2" "$1" | awk -F. '
        NR == 1 { for (i = 1; i <= 3; i++) w[i] = $i + 0 }
        NR == 2 { for (i = 1; i <= 3; i++) h[i] = $i + 0 }
        END {
            for (i = 1; i <= 3; i++) { if (h[i] > w[i]) exit 0; if (h[i] < w[i]) exit 1 }
            exit 0
        }'
}

FAILED=0
log "checking prerequisites (${OS}${DISTRO:+, ${DISTRO% }})"

for tool in git cmake curl unzip tar; do
    if command -v "${tool}" >/dev/null 2>&1; then
        ok "${tool}"
    else
        missing "${tool}"
        case "${tool}" in
            git) install_hint git git git git ;;
            cmake) install_hint cmake cmake cmake cmake ;;
            curl) install_hint curl curl curl curl ;;
            unzip) install_hint unzip unzip unzip unzip ;;
            tar) install_hint gnu-tar tar tar tar ;;
        esac
    fi
done
if command -v shasum >/dev/null 2>&1 || command -v sha256sum >/dev/null 2>&1; then
    ok "shasum/sha256sum"
else
    missing "shasum or sha256sum"
    install_hint coreutils coreutils coreutils coreutils
fi

if [ "${OS}" = Darwin ]; then
    if xcrun --find clang++ >/dev/null 2>&1; then
        ok "C++ compiler: $(xcrun --find clang++)"
    else
        missing "C++ compiler (Xcode Command Line Tools)"
        hint "xcode-select --install"
    fi
else
    cxx=""
    for c in "${CXX:-}" c++ g++ clang++; do
        if [ -n "${c}" ] && command -v "${c}" >/dev/null 2>&1; then cxx="${c}"; break; fi
    done
    if [ -n "${cxx}" ]; then
        ok "C++ compiler: $(command -v "${cxx}")"
    else
        missing "C++ compiler"
        install_hint llvm build-essential gcc-c++ base-devel
    fi
fi
if command -v ninja >/dev/null 2>&1; then ok "ninja (faster ncnn builds)"; else optional "ninja: makes the ncnn build faster"; install_hint ninja ninja-build ninja-build ninja; fi

PYTHON_BIN="${PYTHON:-}"
if [ -z "${PYTHON_BIN}" ]; then
    for p in python3 python; do
        if command -v "${p}" >/dev/null 2>&1; then PYTHON_BIN="${p}"; break; fi
    done
fi
if [ -n "${PYTHON_BIN}" ] && "${PYTHON_BIN}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1; then
    ok "Python $("${PYTHON_BIN}" -c 'import platform; print(platform.python_version())') (${PYTHON_BIN})"
else
    missing "Python 3.9 or newer (converts the general model; lists crate licences when packaging)"
    install_hint python python3 python3 python
fi

if command -v cargo >/dev/null 2>&1 && command -v rustc >/dev/null 2>&1; then
    rust_version="$(rustc --version | awk '{print $2}')"
    if version_at_least "${rust_version%%-*}" "${MSRV}"; then
        ok "Rust ${rust_version}"
    else
        missing "Rust ${MSRV} or newer (found ${rust_version})"
        hint "rustup update stable"
    fi
else
    missing "Rust ${MSRV} or newer (cargo, rustc)"
    hint "install rustup from https://rustup.rs, then: rustup default stable"
fi

ffmpeg_ok=1
for tool in ffmpeg ffprobe; do
    if ! command -v "${tool}" >/dev/null 2>&1; then ffmpeg_ok=0; fi
done
if [ "${ffmpeg_ok}" -eq 1 ]; then
    ffmpeg_version="$(ffmpeg -hide_banner -version | awk 'NR == 1 {print $3}')"
    numeric="$(printf '%s' "${ffmpeg_version}" | sed -E 's/^n//; s/[^0-9.].*$//')"
    if [ -n "${numeric}" ] && ! version_at_least "${numeric}" "${FFMPEG_MIN}"; then
        missing "FFmpeg ${FFMPEG_MIN} or newer (found ${ffmpeg_version})"
        ffmpeg_ok=0
    else
        ok "FFmpeg ${ffmpeg_version} ($(command -v ffmpeg))"
    fi
else
    missing "FFmpeg ${FFMPEG_MIN} or newer (ffmpeg and ffprobe; Kinolift runs them, and the tests need them)"
fi
if [ "${ffmpeg_ok}" -eq 0 ]; then
    case "${OS}" in
        Darwin) hint "brew install ffmpeg" ;;
        Linux)
            hint "Debian 13+, Ubuntu 25.04+, Fedora 41+ (RPM Fusion), Arch: the distribution's ffmpeg package"
            hint "Ubuntu 24.04 and older ship FFmpeg 6.x: use a static Linux build linked from"
            hint "https://ffmpeg.org/download.html and pass --ffmpeg-dir DIR (or KINOLIFT_FFMPEG_DIR=DIR)" ;;
    esac
fi

if [ "${OS}" = Linux ]; then
    # grep -q reads from a process substitution, not a pipe: it stops at the first match, and
    # under pipefail ldconfig's SIGPIPE would turn a found loader into a missing one.
    if { command -v ldconfig >/dev/null 2>&1 && grep -q 'libvulkan\.so\.1' < <(ldconfig -p 2>/dev/null); } \
        || ls /usr/lib*/libvulkan.so.1 /usr/lib/*-linux-gnu/libvulkan.so.1 >/dev/null 2>&1; then
        ok "Vulkan loader (libvulkan.so.1)"
    else
        optional "Vulkan loader and driver: without them the fast tier runs on the CPU only"
        case " ${DISTRO} " in
            *" debian "*|*" ubuntu "*) hint "sudo apt install libvulkan1 mesa-vulkan-drivers   (NVIDIA: the proprietary driver)" ;;
            *" fedora "*|*" rhel "*|*" centos "*) hint "sudo dnf install vulkan-loader mesa-vulkan-drivers" ;;
            *" arch "*) hint "sudo pacman -S --needed vulkan-icd-loader, plus vulkan-radeon, vulkan-intel or nvidia-utils" ;;
            *) hint "install the Vulkan loader (libvulkan.so.1) and your GPU's Vulkan driver" ;;
        esac
    fi
fi

if [ "${FAILED}" -gt 0 ]; then
    die "${FAILED} prerequisite(s) missing; install them (hints above) and re-run tools/bootstrap.sh"
fi
log "all prerequisites found"
[ "${CHECK_ONLY}" -eq 0 ] || exit 0

step() { log "$1"; shift; "$@"; }
if [ -n "${JOBS}" ]; then
    step "1/4 building ncnn (tools/ncnn/build.sh --jobs ${JOBS})" bash "${REPO_ROOT}/tools/ncnn/build.sh" --jobs "${JOBS}" >/dev/null
else
    step "1/4 building ncnn (tools/ncnn/build.sh)" bash "${REPO_ROOT}/tools/ncnn/build.sh" >/dev/null
fi
step "2/4 fetching the Real-ESRGAN ncnn models (tools/models/fetch-dev-ncnn.sh)" \
    bash "${REPO_ROOT}/tools/models/fetch-dev-ncnn.sh" >/dev/null
step "3/4 fetching and converting realesr-general-x4v3 (tools/models/fetch-general.sh)" \
    env PYTHON="${PYTHON_BIN}" bash "${REPO_ROOT}/tools/models/fetch-general.sh" >/dev/null
if [ "${OS}" = Darwin ]; then
    step "4/4 fetching MoltenVK (tools/moltenvk/fetch.sh)" bash "${REPO_ROOT}/tools/moltenvk/fetch.sh" >/dev/null
else
    log "4/4 MoltenVK: not needed on ${OS} (the system's Vulkan loader is used)"
fi

# A debug build finds what the steps above installed in third_party/ by itself. A release build,
# like an installed program, looks only next to itself and in system places, so the release
# command names the models (and on macOS MoltenVK, which it would otherwise not find).
run_args="run input.mp4 -o output.mkv"
if [ "${OS}" = Darwin ]; then
    release_note="A debug build like these finds the models and MoltenVK in third_party/ by itself. A release
build is much faster but, like an installed program, does not search the source tree, so give it
the models and the Vulkan driver:"
    # shellcheck disable=SC2016 # printed for the user to run, not run here
    release_run='  KINOLIFT_VULKAN_DRIVER="$(tools/moltenvk/fetch.sh --print-path)" \
    cargo run --release -p kinolift-cli -- '"${run_args}"' --models-dir third_party/models'
else
    release_note="A debug build like these finds the models in third_party/ by itself. A release build is
much faster but, like an installed program, does not search the source tree, so give it the models:"
    release_run="  cargo run --release -p kinolift-cli -- ${run_args} --models-dir third_party/models"
fi

cat >&2 <<EOF

${GREEN}${BOLD}Ready.${RESET} Next, from ${REPO_ROOT}:

  cargo test --workspace                        # unit, integration and live GPU tests
  cargo run -p kinolift-cli -- doctor           # what Kinolift finds on this machine
  cargo run -p kinolift-cli -- models           # the models it can use
  cargo run -p kinolift-cli -- ${run_args}

${release_note}

${release_run}

Release archives: tools/build-release.sh --target <triple>, then tools/package.sh --target <triple>.
EOF
