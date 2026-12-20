#!/usr/bin/env bash
# Tests for tools/ci/check-tracked-paths.sh, on small git repositories made for each case: what it
# finds, what it lets pass, and what it lists. Needs git and runs in a second under the bash 3.2
# that ships with macOS as well as on Linux.
#
#   tools/tests/check-tracked-paths-sh.sh
#
# The repositories are made under one fresh mktemp directory, which is printed and left in place
# for inspection; this script never deletes anything.

set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$(cd "${HERE}/.." && pwd)/ci/check-tracked-paths.sh"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/kinolift-check-tracked-paths-test.XXXXXX")" || { echo "mktemp failed" >&2; exit 2; }
WORK="$(cd "${WORK}" && pwd -P)" || { echo "cannot enter ${WORK}" >&2; exit 2; }

# macOS's per-user temporary folders, written in two parts so that this file does not name them
# (it is tracked, and checked, too). The people and drives the cases name are made up and listed
# in tools/ci/tracked-paths-allow.txt.
PER_USER_TEMP='/private/var/''folders'

FAILURES=0
CHECKS=0
REPO=""
STATUS=0

# A fresh repository with the check, the allowlist given on stdin and nothing else.
new_case() {
    printf '\n%s\n' "$2"
    REPO="${WORK}/$1"
    mkdir -p "${REPO}/tools/ci"
    cp "${SCRIPT}" "${REPO}/tools/ci/check-tracked-paths.sh"
    cat >"${REPO}/tools/ci/tracked-paths-allow.txt"
    git -C "${REPO}" init -q
}
# A tracked file, with the content given on stdin.
tracked() {
    mkdir -p "$(dirname "${REPO}/$1")"
    cat >"${REPO}/$1"
    git -C "${REPO}" add -- "$1"
}
run_check() {
    bash "${REPO}/tools/ci/check-tracked-paths.sh" "$@" >"${REPO}.out" 2>&1
    STATUS=$?
}

pass() { CHECKS=$((CHECKS + 1)); printf '  ok    %s\n' "$1"; }
fail() {
    CHECKS=$((CHECKS + 1))
    FAILURES=$((FAILURES + 1))
    printf '  FAIL  %s\n        (output: %s.out)\n' "$1" "${REPO}"
}
check() {
    local what="$1"
    shift
    if "$@"; then pass "${what}"; else fail "${what}"; fi
}
status_is() { [ "${STATUS}" -eq "$1" ]; }
lists() { grep -qxF -e "$1" "${REPO}.out"; }
says() { grep -qF -e "$1" "${REPO}.out"; }
# The number of places listed (lines naming a file and line).
listed_count() { [ "$(grep -cE '^[^[]+:[0-9]+: ' "${REPO}.out")" -eq "$1" ]; }

new_case clean "Allowed folders, placeholders and system paths pass" <<'EOF'
# test allowlist
/home/al
C:\Users\Al
/System/Volumes/Data
EOF
tracked src/lib.rs <<'EOF'
let home = "/home/al/models"; // a made-up user
let windows = "C:\\Users\\Al\\AppData"; // written twice in source code
let raw = r"C:\Users\Al\AppData";
let mac = "/System/Volumes/Data/home/al/x";
EOF
tracked docs/guide.md <<'EOF'
Your models go in /home/<name>/models, $HOME/models or %USERPROFILE%\models
(C:\Users\<name>\models, C:\Users\...). It never reads /Users/$USER/ or {user}.
The folder is /home/al.
EOF
run_check
check "exit status 0" status_is 0
check "says ok" says "ok: no tracked file names a folder"

new_case found "Folders of people and machines are found, each place listed" <<'EOF'
/home/al
EOF
tracked src/a.rs <<'EOF'
const A: &str = "/Users/jdoe/src/kinolift/a.rs";
const B: &str = "/home/alice/x"; // /home/al is allowed, /home/alice is not
const C: &str = "C:\\Users\\jdoe\\AppData\\Local";
EOF
{
    printf '%s\n' 'Built in c:\users\jdoe\kinolift, copied from D:/Users/jdoe/x and /Volumes/Work Disk/kinolift.'
    printf 'Scratch: %s/q1/abc123/T/kinolift-x\n' "${PER_USER_TEMP}"
} | tracked "docs/notes with space:colon.md"
run_check
check "exit status 1" status_is 1
check "/Users/<name>" lists "src/a.rs:1: /Users/jdoe"
check "a name only as a whole: /home/alice is not /home/al" lists "src/a.rs:2: /home/alice"
check "a backslash written twice counts once" lists 'src/a.rs:3: C:\Users\jdoe'
check "lower-case Windows paths" lists 'docs/notes with space:colon.md:1: c:\users\jdoe'
check "Windows paths with forward slashes" lists "docs/notes with space:colon.md:1: /Users/jdoe"
check "a volume, up to the space in its name" lists "docs/notes with space:colon.md:1: /Volumes/Work"
check "macOS's per-user temporary folders" lists "docs/notes with space:colon.md:2: ${PER_USER_TEMP}"
check "nothing else listed" listed_count 7
check "says how to fix it" says "tools/ci/tracked-paths-allow.txt"

new_case scope "Binary files are searched too, untracked files not" <<'EOF'
EOF
printf '\177ELF\000\001/home/jdoe/.cargo/registry/src/a.rs\000\002/Users/jdoe\001\002' | tracked program.bin
printf 'see /Users/al/x\n' >"${REPO}/untracked.txt"
run_check
check "exit status 1" status_is 1
check "a folder in a binary file" lists "program.bin:1: /home/jdoe"
check "a name ends at a control character" lists "program.bin:1: /Users/jdoe"
check "nothing else listed" listed_count 2

new_case errors "What it cannot check" <<'EOF'
EOF
mv "${REPO}/tools/ci/tracked-paths-allow.txt" "${REPO}/allow-moved-away.txt"
run_check
check "no allowlist: exit status 2" status_is 2
check "  and says so" says "no allowlist"
mkdir -p "${WORK}/not-a-repo/tools/ci"
cp "${REPO}/allow-moved-away.txt" "${WORK}/not-a-repo/tools/ci/tracked-paths-allow.txt"
run_check "${WORK}/not-a-repo"
check "not a git repository: exit status 2" status_is 2

printf '\n%d checks, %d failed. Work directory (kept): %s\n' "${CHECKS}" "${FAILURES}" "${WORK}"
[ "${FAILURES}" -eq 0 ]
