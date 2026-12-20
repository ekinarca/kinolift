#!/usr/bin/env bash
# Compiles the Windows-only C++ of kinolift-ncnn with a MinGW-w64 cross compiler, so a change that
# breaks it is caught on macOS and Linux before a Windows build sees it:
#
#   * crates/kinolift-ncnn-sys/shim/kl_shim.cpp, with and without the fault hooks, and once more
#     after a full <windows.h> (on Windows, ncnn's platform.h includes it before the shim does);
#   * ncnn's src/simplevk.cpp as Kinolift's patches leave it (patch 0003 loads drivers through
#     LoadLibraryW there).
#
#   tools/ncnn/tests/windows-compile.sh
#
# Only compilation against the Windows headers is checked (-fsyntax-only); running the code is
# the Windows CI job's work. The shim must compile without a warning. Upstream simplevk.cpp has
# warnings of its own, so there only warnings on lines the patches add count.
#
# Needs x86_64-w64-mingw32-g++ (Homebrew: mingw-w64; Debian and Ubuntu: g++-mingw-w64-x86-64, whose
# x86_64-w64-mingw32-g++-posix is used when present), or another MinGW-w64 C++ compiler named by
# CXX_WINDOWS. Also needs the patched source and an install that tools/ncnn/build.sh leaves under
# third_party/ncnn/<tag>/; where only an install is at hand (CI restores a cached one),
# tools/ncnn/build.sh --source-only fetches the source. Runs in a few seconds with bash 3.2 or
# newer and writes nothing.
#
# Exit status: 0 when everything compiles, 1 when something does not, 77 when a requirement is
# missing (the checks were skipped).

set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"
BUILD_SH="${ROOT}/tools/ncnn/build.sh"
SHIM="${ROOT}/crates/kinolift-ncnn-sys/shim"
# Debian and Ubuntu install two variants and point x86_64-w64-mingw32-g++ at the win32 one by
# default, whose libstdc++ has no std::mutex before GCC 13 (the shim uses it); the posix variant
# has it with every GCC.
if [ -z "${CXX_WINDOWS:-}" ]; then
    if command -v x86_64-w64-mingw32-g++-posix >/dev/null 2>&1; then
        CXX_WINDOWS="x86_64-w64-mingw32-g++-posix"
    else
        CXX_WINDOWS="x86_64-w64-mingw32-g++"
    fi
fi

skip() {
    echo "windows-compile: skipped: $1" >&2
    exit 77
}

NCNN_TAG="$(sed -n 's/^readonly NCNN_TAG="\(.*\)"$/\1/p' "${BUILD_SH}")"
if [ -z "${NCNN_TAG}" ]; then
    echo "windows-compile: could not read NCNN_TAG from ${BUILD_SH}" >&2
    exit 1
fi
SRC="${ROOT}/third_party/ncnn/${NCNN_TAG}/src"

command -v "${CXX_WINDOWS}" >/dev/null 2>&1 ||
    skip "${CXX_WINDOWS} not found; install MinGW-w64 or name its C++ compiler in CXX_WINDOWS"
[ -f "${SRC}/src/simplevk.cpp" ] ||
    skip "no ncnn source at ${SRC}; run tools/ncnn/build.sh (--source-only fetches just the source)"
grep -q "Kinolift patch 0003" "${SRC}/src/simplevk.cpp" ||
    skip "the ncnn source at ${SRC} lacks Kinolift's patches; run tools/ncnn/build.sh --source-only"

# Any finished install has the generated headers (platform.h, ncnn_export.h, the layer enums). The
# host's does: only the _WIN32 branches matter here.
INCLUDE=""
for dir in "${ROOT}/third_party/ncnn/${NCNN_TAG}"/*/include; do
    case "${dir}" in
        *.partial/include | *.previous*/include) continue ;;
    esac
    if [ -f "${dir}/ncnn/platform.h" ]; then
        INCLUDE="${dir}"
        break
    fi
done
[ -n "${INCLUDE}" ] || skip "no ncnn install under third_party/ncnn/${NCNN_TAG}; run tools/ncnn/build.sh"

failures=0
fail() {
    echo "FAIL: $1" >&2
    failures=$((failures + 1))
}

for variant in "" "-DKL_FAULT_INJECTION" "-include windows.h"; do
    label="kl_shim.cpp${variant:+ ${variant}}"
    # shellcheck disable=SC2086 # variant is empty, one flag, or a flag and its argument
    if "${CXX_WINDOWS}" -std=c++14 -fsyntax-only -Wall -Wextra -Werror ${variant} \
        -I "${INCLUDE}" -I "${SHIM}" "${SHIM}/kl_shim.cpp"; then
        echo "ok: ${label}"
    else
        fail "${label}"
    fi
done

# simplevk.cpp: an error anywhere fails, a warning only on a line the patches add. build.sh leaves
# the checkout at the pinned commit with the patches applied, so git diff shows those lines.
output="$("${CXX_WINDOWS}" -std=c++11 -fsyntax-only -Wall -Wextra -I "${INCLUDE}/ncnn" \
    -I "${SRC}/src" "${SRC}/src/simplevk.cpp" 2>&1)"
status=$?
if [ "${status}" -ne 0 ]; then
    printf '%s\n' "${output}" >&2
    fail "simplevk.cpp does not compile"
elif ! added="$(git -C "${SRC}" diff --unified=0 --no-color -- src/simplevk.cpp)"; then
    fail "git diff failed in ${SRC}, so the lines the patches add to simplevk.cpp are unknown"
else
    # "start count" for every hunk of added lines (a missing count means one line).
    ranges="$(printf '%s\n' "${added}" |
        sed -n 's/^@@ -[0-9,]* +\([0-9][0-9]*\)\(,\([0-9][0-9]*\)\)\{0,1\} @@.*$/\1 \3/p' |
        tr '\n' ';')"
    patched="$(printf '%s\n' "${output}" | KL_RANGES="${ranges}" awk '
        BEGIN {
            n = split(ENVIRON["KL_RANGES"], hunk, ";")
            for (i = 1; i <= n; i++) {
                split(hunk[i], field, " ")
                start[i] = field[1] + 0
                count[i] = (field[2] == "") ? 1 : field[2] + 0
            }
        }
        match($0, /simplevk\.cpp:[0-9]+:[0-9]+: warning:/) {
            split(substr($0, RSTART), part, ":")
            line = part[2] + 0
            for (i = 1; i <= n; i++) {
                if (start[i] > 0 && line >= start[i] && line < start[i] + count[i]) {
                    print
                    break
                }
            }
        }')"
    upstream="$(printf '%s\n' "${output}" | grep -c 'simplevk\.cpp:[0-9]*:[0-9]*: warning:')"
    if [ -n "${patched}" ]; then
        printf '%s\n' "${patched}" >&2
        fail "simplevk.cpp: warnings on lines Kinolift's patches add"
    else
        echo "ok: simplevk.cpp as patched (${upstream} warnings, none on a patched line)"
    fi
fi

if [ "${failures}" -ne 0 ]; then
    echo "windows-compile: ${failures} check(s) failed" >&2
    exit 1
fi
echo "windows-compile: all checks passed with ${CXX_WINDOWS}"
