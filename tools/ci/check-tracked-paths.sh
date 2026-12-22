#!/usr/bin/env bash
# Fails when a tracked file names someone's folder: a home folder (/Users/<name>, /home/<name>,
# <drive>:\Users\<name>), a mounted volume (/Volumes/<name>) or macOS's per-user temporary
# folders (under /private/var). Such paths tell who worked on what, and on which machine; tests
# use temporary folders and docs relative paths. Made-up and shared folders (the redaction tests'
# /home/al, /Users/Shared) pass when tools/ci/tracked-paths-allow.txt lists them.
#
#   tools/ci/check-tracked-paths.sh [REPOSITORY]
#
# REPOSITORY (default: the one this script is in) is searched with its own allowlist, as git grep
# searches it: the tracked files as they are in the working tree, binary files too (a program or
# archive built on someone's machine can name its folders). Every place found is listed. Exit
# status: 0 none found, 1 some found, 2 an error. Needs git 2.19 or newer.

set -u

die() {
    printf '[check-tracked-paths] error: %s\n' "$*" >&2
    exit 2
}

case "$#" in
    0) REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || die "cannot find the repository" ;;
    1) REPO="$1" ;;
    *) die "usage: tools/ci/check-tracked-paths.sh [REPOSITORY]" ;;
esac
ALLOW="${REPO}/tools/ci/tracked-paths-allow.txt"
[ -f "${ALLOW}" ] || die "no allowlist at ${ALLOW}"

# A folder name runs up to a slash, a backslash, white space, a control character, a quote or
# punctuation that cannot be part of one here; a name starting with one of those (<name>, $USER,
# %USERNAME%, {user}) is a placeholder and not matched. The backslash is written twice inside the
# brackets, which every regex library reads as a backslash, whether or not it takes \ as an
# escape there.
END='/\\[:space:][:cntrl:]"`<>|*?:;,(){}$%='"'"
NAME="[^][${END}]+"
# A separator: /, \, or \ written twice as in source code.
SEP='(/|\\\\|\\)'
HOMES='(/Users|/home|[A-Za-z]:(\\\\|\\)[Uu]sers)'"${SEP}${NAME}"
VOLUMES='(/System)?/Volumes/'"${NAME}"
# Written so that this line does not name the folder itself.
TEMP='/private/var/folder[s]'

# Every match, as git grep prints it (path, line and match, each ended by a NUL: the path is
# printed as it is), and then as it is listed and allowed: a backslash written twice in source
# code counts once, and dots at the end are the sentence's (a name of dots alone, as in
# C:\Users\..., is a placeholder). The subshell exits with git grep's status: 0 found, 1 none,
# more an error.
report="$(
    LC_ALL=C git -C "${REPO}" grep -z -n -o -a -E -e "${HOMES}" -e "${VOLUMES}" -e "${TEMP}" -- . \
        | tr '\000' '\034' \
        | LC_ALL=C KL_ALLOW="${ALLOW}" awk -v 'FS=\034' '
            BEGIN {
                allow = ENVIRON["KL_ALLOW"]
                while ((getline line < allow) > 0) {
                    sub(/^[ \t]+/, "", line)
                    sub(/[ \t\r]+$/, "", line)
                    if (line != "" && substr(line, 1, 1) != "#") allowed[line] = 1
                }
                close(allow)
            }
            NF >= 3 {
                place = ""
                rest = $3
                while ((i = index(rest, "\\\\")) > 0) {
                    place = place substr(rest, 1, i)
                    rest = substr(rest, i + 2)
                }
                place = place rest
                sub(/\.+$/, "", place)
                if (place ~ /[\/\\]$/) next
                if (place in allowed) next
                # Once per line, however often the line names it.
                listed = $1 ":" $2 ": " place
                if (!(listed in seen)) print listed
                seen[listed] = 1
            }'
    exit "${PIPESTATUS[0]}"
)"
case "$?" in
    0|1) ;;
    *) die "git grep failed in ${REPO}" ;;
esac

if [ -n "${report}" ]; then
    count="$(printf '%s\n' "${report}" | wc -l | tr -d ' ')"
    printf '%s\n' "${report}" >&2
    printf '[check-tracked-paths] %s place(s) above name a folder of a person or machine. Replace them with temporary folders (tests) or relative paths and <placeholders> (docs); a made-up or shared folder can be added to tools/ci/tracked-paths-allow.txt, exactly as listed.\n' "${count}" >&2
    exit 1
fi
printf '[check-tracked-paths] ok: no tracked file names a folder of a person or machine\n' >&2
