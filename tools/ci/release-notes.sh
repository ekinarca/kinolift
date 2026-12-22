#!/usr/bin/env bash
# Print the CHANGELOG.md section of one version, for the GitHub release notes.
#
#   tools/ci/release-notes.sh 0.1.0 [CHANGELOG.md]
#
# Accepts Keep a Changelog headings ("## [0.1.0] - 2026-12-20") as well as "## 0.1.0" and
# "## v0.1.0 ...". The section runs to the next "## " heading; link reference definitions
# ("[0.1.0]: https://...") are left out, surrounding blank lines trimmed. Fails when the version
# has no section or the section is empty, so a release cannot go out without notes.

set -euo pipefail

die() { printf '[release-notes] error: %s\n' "$*" >&2; exit 1; }

[ $# -ge 1 ] && [ $# -le 2 ] || die "usage: tools/ci/release-notes.sh VERSION [CHANGELOG.md]"
VERSION="${1#v}"
CHANGELOG="${2:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/CHANGELOG.md}"
[ -n "${VERSION}" ] || die "empty version"
[ -f "${CHANGELOG}" ] || die "no ${CHANGELOG}"

notes="$(awk -v ver="${VERSION}" '
    function token(line,    t) {
        t = line
        sub(/^##[ \t]+/, "", t)
        sub(/[ \t].*$/, "", t)
        gsub(/^\[|\]$/, "", t)
        sub(/^v/, "", t)
        return t
    }
    /^## / {
        if (found) { exit }
        if (token($0) == ver) { found = 1 }
        next
    }
    found && /^\[[^]]+\]:[ \t]/ { next }
    found {
        n++
        line[n] = $0
        if ($0 ~ /[^ \t\r]/) { if (!first) { first = n }; last = n }
    }
    END {
        if (!found) { exit 3 }
        for (i = first; first && i <= last; i++) { print line[i] }
    }
' "${CHANGELOG}")" || {
    status=$?
    [ "${status}" -eq 3 ] && die "${CHANGELOG} has no section for ${VERSION} (expected a heading like '## [${VERSION}] - YYYY-MM-DD')"
    die "awk failed (exit ${status})"
}
[ -n "${notes}" ] || die "the ${VERSION} section of ${CHANGELOG} is empty"
printf '%s\n' "${notes}"
