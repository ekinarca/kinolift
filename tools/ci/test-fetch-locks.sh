#!/usr/bin/env bash
# Tests for the fetch scripts' lock (tools/lib/fetch-lock.sh) and clean-up: two runs never
# interleave, a run that could not clean up never blocks the next one, and a run that fails or is
# interrupted leaves nothing behind. Each script runs in copies of the repository's tools, against
# a fake curl that serves the pinned archives from the repository's own download caches, so
# nothing is downloaded: run the fetch scripts once first. Runs under the bash 3.2 that ships with
# macOS as well as on Linux.
#
#   tools/ci/test-fetch-locks.sh [models] [general] [moltenvk]
#
#   models    tools/models/fetch-dev-ncnn.sh  (cached archive in third_party/models/downloads)
#   general   tools/models/fetch-general.sh   (cached checkpoints in third_party/models/downloads)
#   moltenvk  tools/moltenvk/fetch.sh         (cached archive in third_party/moltenvk/downloads)
#
# Default: models and general, and moltenvk on macOS. Every case gets a directory under one fresh
# mktemp directory, which is printed and left in place for inspection; this script never deletes
# anything.

set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
BASH_BIN="${BASH:-bash}"
HOST="$(uname -n)"

if [ $# -gt 0 ]; then
    kinds="$*"
elif [ "$(uname -s)" = "Darwin" ]; then
    kinds="models general moltenvk"
else
    kinds="models general"
fi

# The pinned names, read from the scripts.
pin() { sed -n "s/^readonly $2=\"\\(.*\\)\"\$/\\1/p" "${REPO}/$1"; }
BUNDLE="$(pin tools/models/fetch-dev-ncnn.sh BUNDLE)"
PACK="$(pin tools/models/fetch-general.sh PACK)"
MVK_VERSION="$(pin tools/moltenvk/fetch.sh MVK_VERSION)"
if [ -z "${BUNDLE}" ] || [ -z "${PACK}" ] || [ -z "${MVK_VERSION}" ]; then
    echo "could not read the pinned names from the fetch scripts" >&2
    exit 2
fi
MODEL_CACHE="${REPO}/third_party/models/downloads"
MVK_CACHE="${REPO}/third_party/moltenvk/downloads"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/kinolift-fetch-locks-test.XXXXXX")" || { echo "mktemp failed" >&2; exit 2; }
WORK="$(cd "${WORK}" && pwd -P)" || { echo "cannot enter ${WORK}" >&2; exit 2; }
mkdir -p "${WORK}/fakebin"

# A fake curl. FAKE_CURL says what it does:
#   copy:<path>             copy <path> (a file; or, for a directory, the file in it named as the
#                           URL ends) to --output at once
#   slowcopy:<secs>:<path>  the same after <secs> seconds
#   sleep                   write 1000 bytes, then hang for 60 s
#   fail                    fail as curl does on an HTTP 404
# It writes its pid to FAKE_CURL_PIDFILE when that is set.
cat >"${WORK}/fakebin/curl" <<'EOF'
#!/bin/sh
out=""
url=""
while [ $# -gt 0 ]; do
    case "$1" in
        --output) out="$2"; shift 2 ;;
        --*) shift ;;
        *) url="$1"; shift ;;
    esac
done
[ -z "${FAKE_CURL_PIDFILE:-}" ] || echo "$$" >"${FAKE_CURL_PIDFILE}"
serve() {
    src="$1"
    [ ! -d "${src}" ] || src="${src}/${url##*/}"
    # A clone where the file system makes them (APFS), a copy elsewhere.
    cp -c "${src}" "${out}" 2>/dev/null || cp "${src}" "${out}"
}
case "${FAKE_CURL:-}" in
    copy:*) serve "${FAKE_CURL#copy:}" ;;
    slowcopy:*)
        rest="${FAKE_CURL#slowcopy:}"
        sleep "${rest%%:*}"
        serve "${rest#*:}"
        ;;
    sleep) head -c 1000 /dev/zero >"${out}"; sleep 60 ;;
    fail) echo "curl: (22) The requested URL returned error: 404" >&2; exit 22 ;;
    *) echo "fake curl: FAKE_CURL is not set" >&2; exit 99 ;;
esac
EOF
chmod +x "${WORK}/fakebin/curl"
export PATH="${WORK}/fakebin:${PATH}"

pass=0
fail=0
ok() { pass=$((pass + 1)); printf 'PASS %s\n' "$*"; }
bad() { fail=$((fail + 1)); printf 'FAIL %s\n' "$*"; }

# Per script: what it is called, where its lock lives, what it installs, what to serve.
setup_kind() {
    case "$1" in
        models)
            SCRIPT=tools/models/fetch-dev-ncnn.sh
            LOCK_REL="third_party/models/downloads/${BUNDLE}.lock"
            DEST_REL="third_party/models/${BUNDLE}"
            ARCHIVE="${MODEL_CACHE}/${BUNDLE}-ubuntu.zip"
            ;;
        general)
            SCRIPT=tools/models/fetch-general.sh
            LOCK_REL="third_party/models/downloads/${PACK}.lock"
            DEST_REL="third_party/models/${PACK}"
            # The checkpoints, served by the name each URL ends in.
            ARCHIVE="${MODEL_CACHE}"
            for need in "${MODEL_CACHE}/realesr-general-x4v3.pth" "${MODEL_CACHE}/realesr-general-wdn-x4v3.pth"; do
                [ -f "${need}" ] || { echo "no cached ${need}; run ${SCRIPT} once first" >&2; exit 2; }
            done
            ;;
        moltenvk)
            SCRIPT=tools/moltenvk/fetch.sh
            LOCK_REL="third_party/moltenvk/downloads/${MVK_VERSION}.lock"
            DEST_REL="third_party/moltenvk/${MVK_VERSION}"
            ARCHIVE="${MVK_CACHE}/MoltenVK-macos-v${MVK_VERSION}.tar"
            ;;
        *) echo "unknown script: $1 (models, general or moltenvk)" >&2; exit 2 ;;
    esac
    [ -e "${ARCHIVE}" ] || { echo "no cached ${ARCHIVE}; run ${SCRIPT} once first" >&2; exit 2; }
}

# A fake repository with the repository's fetch scripts and what they read.
mkcase() {
    local dir="${WORK}/${KIND}-$1"
    mkdir -p "${dir}/tools/models" "${dir}/tools/moltenvk" "${dir}/tools/lib"
    cp "${REPO}/tools/models/fetch-dev-ncnn.sh" "${REPO}/tools/models/fetch-general.sh" \
        "${REPO}/tools/models/convert_srvgg.py" "${dir}/tools/models/"
    cp -R "${REPO}/tools/models/ncnn-dev" "${dir}/tools/models/"
    cp "${REPO}/tools/moltenvk/fetch.sh" "${dir}/tools/moltenvk/"
    cp "${REPO}/tools/lib/fetch-lock.sh" "${dir}/tools/lib/"
    printf '%s\n' "${dir}"
}

# run <case dir> <log> [env...]: the script in the foreground; prints its exit status.
run() {
    local dir="$1" log="$2"
    shift 2
    (cd "${dir}" && env "$@" "${BASH_BIN}" "${SCRIPT}" >"${log}.out" 2>"${log}")
    echo $?
}

# Starts the script in the background with a hanging download; sets BG_PID and BG_CURL.
start_hanging() {
    local dir="$1" log="$2" i=0
    (cd "${dir}" && exec env FAKE_CURL=sleep FAKE_CURL_PIDFILE="${dir}.curlpid" \
        "${BASH_BIN}" "${SCRIPT}" >"${log}.out" 2>"${log}") &
    BG_PID=$!
    while [ "${i}" -lt 200 ] && [ ! -s "${dir}.curlpid" ]; do
        i=$((i + 1))
        sleep 0.1
    done
    BG_CURL="$(cat "${dir}.curlpid" 2>/dev/null)"
}

# An owner record, as the lock writes it.
write_owner() {
    local lock="$1" pid="$2" host="$3" started="$4" token="$5"
    mkdir -p "${lock}"
    printf 'pid=%s\nhost=%s\nstarted=%s\ntoken=%s\n' "${pid}" "${host}" "${started}" "${token}" \
        >"${lock}/owner"
}

# A pid that no process has: one that just exited.
dead_pid() {
    local pid
    "${BASH_BIN}" -c 'exit 0' &
    pid=$!
    wait "${pid}"
    printf '%s\n' "${pid}"
}

installed() { "${BASH_BIN}" "$1/${SCRIPT}" --print-dir >/dev/null 2>&1 || "${BASH_BIN}" "$1/${SCRIPT}" --print-path >/dev/null 2>&1; }
# Nothing in the downloads directory (not even the lock) and no install.
nothing_left() {
    [ -z "$(ls -A "$1/$(dirname "${LOCK_REL}")" 2>/dev/null)" ] && [ ! -e "$1/${DEST_REL}" ]
}

scenarios() {
    local dir st lock log pid other started winners losers i

    # S1: a fresh install takes and gives back the lock.
    dir="$(mkcase s1)"; log="${dir}.log"
    st="$(run "${dir}" "${log}" FAKE_CURL="copy:${ARCHIVE}")"
    if [ "${st}" = 0 ] && installed "${dir}" && [ ! -e "${dir}/${LOCK_REL}" ]; then ok "${KIND} S1 fresh install releases the lock"
    else bad "${KIND} S1 fresh install (status ${st}): $(cat "${log}")"; fi

    # S2: a run killed outright (SIGKILL) during the download; the next run takes over.
    dir="$(mkcase s2)"; log="${dir}.log"
    start_hanging "${dir}" "${log}.first"
    kill -9 "${BG_PID}"; wait "${BG_PID}" 2>/dev/null
    [ -z "${BG_CURL}" ] || kill -9 "${BG_CURL}" 2>/dev/null
    lock="${dir}/${LOCK_REL}"
    if [ -d "${lock}" ]; then ok "${KIND} S2 SIGKILL leaves the lock behind"; else bad "${KIND} S2 no lock left by SIGKILL"; fi
    st="$(run "${dir}" "${log}" FAKE_CURL="copy:${ARCHIVE}")"
    if [ "${st}" = 0 ] && installed "${dir}" && [ ! -e "${lock}" ] \
        && grep -q "(pid ${BG_PID}) is no longer running; this run takes the lock over" "${log}"; then
        ok "${KIND} S2 the next run takes the stale lock over and installs"
    else bad "${KIND} S2 rerun after SIGKILL (status ${st}): $(cat "${log}")"; fi

    # S3: a live holder keeps others out; stopped, it leaves nothing behind, and the next run
    # installs.
    dir="$(mkcase s3)"; log="${dir}.log"
    start_hanging "${dir}" "${log}.holder"
    st="$(run "${dir}" "${log}.second" FAKE_CURL="copy:${ARCHIVE}")"
    if [ "${st}" != 0 ] && grep -q "pid ${BG_PID}" "${log}.second"; then ok "${KIND} S3 a live holder keeps a second run out"
    else bad "${KIND} S3 second run while held (status ${st}): $(cat "${log}.second")"; fi
    kill -TERM "${BG_PID}"; wait "${BG_PID}" 2>/dev/null
    if nothing_left "${dir}"; then ok "${KIND} S3 an interrupted holder leaves nothing behind, the lock included"
    else bad "${KIND} S3 left after SIGTERM: $(ls -la "$(dirname "${dir}/${LOCK_REL}")")"; fi
    st="$(run "${dir}" "${log}.third" FAKE_CURL="copy:${ARCHIVE}")"
    if [ "${st}" = 0 ] && installed "${dir}"; then ok "${KIND} S3 the next run installs"
    else bad "${KIND} S3 third run (status ${st}): $(cat "${log}.third")"; fi

    # S4: a lock without an owner record (a run killed as it started, or an older script).
    dir="$(mkcase s4)"; log="${dir}.log"; lock="${dir}/${LOCK_REL}"
    mkdir -p "${lock}"
    st="$(run "${dir}" "${log}" FAKE_CURL="copy:${ARCHIVE}")"
    if [ "${st}" != 0 ] && grep -q "no owner record" "${log}" && grep -q "rmdir" "${log}" && [ -d "${lock}" ]; then
        ok "${KIND} S4 an ownerless lock is reported with what to do"
    else bad "${KIND} S4 ownerless lock (status ${st}): $(cat "${log}")"; fi

    # S5: a lock held on another host is never taken over.
    dir="$(mkcase s5)"; log="${dir}.log"; lock="${dir}/${LOCK_REL}"
    write_owner "${lock}" 1 elsewhere.example "" 5.1
    st="$(run "${dir}" "${log}" FAKE_CURL="copy:${ARCHIVE}")"
    if [ "${st}" != 0 ] && grep -q "elsewhere.example" "${log}" && [ -f "${lock}/owner" ]; then
        ok "${KIND} S5 a lock of another host is left alone"
    else bad "${KIND} S5 other host (status ${st}): $(cat "${log}")"; fi

    # S6: a recorded pid now used by another process (its start time differs) is stale; with the
    # matching start time it is a live holder.
    sleep 60 &
    other=$!
    started="$(LC_ALL=C TZ=UTC0 ps -o lstart= -p "${other}" | sed 's/^ *//; s/ *$//')"
    dir="$(mkcase s6a)"; log="${dir}.log"; lock="${dir}/${LOCK_REL}"
    write_owner "${lock}" "${other}" "${HOST}" "Thu Jan  1 00:00:00 2026" 6.1
    st="$(run "${dir}" "${log}" FAKE_CURL="copy:${ARCHIVE}")"
    if [ "${st}" = 0 ] && grep -q "another process has its pid now); this run takes the lock over" "${log}" && [ ! -e "${lock}" ]; then
        ok "${KIND} S6 a reused pid does not keep the lock"
    else bad "${KIND} S6 reused pid (status ${st}): $(cat "${log}")"; fi
    dir="$(mkcase s6b)"; log="${dir}.log"; lock="${dir}/${LOCK_REL}"
    write_owner "${lock}" "${other}" "${HOST}" "${started}" 6.2
    st="$(run "${dir}" "${log}" FAKE_CURL="copy:${ARCHIVE}")"
    if [ "${st}" != 0 ] && grep -q "pid ${other}" "${log}" && [ -f "${lock}/owner" ]; then
        ok "${KIND} S6 a running holder with the recorded start time keeps the lock"
    else bad "${KIND} S6 live recorded holder (status ${st}): $(cat "${log}")"; fi
    kill "${other}"; wait "${other}" 2>/dev/null

    # S7: three runs find the same stale lock at once: exactly one takes it over.
    dir="$(mkcase s7)"; log="${dir}.log"; lock="${dir}/${LOCK_REL}"
    write_owner "${lock}" "$(dead_pid)" "${HOST}" "" 7.1
    for i in 1 2 3; do
        (cd "${dir}" && env FAKE_CURL="slowcopy:3:${ARCHIVE}" "${BASH_BIN}" "${SCRIPT}" \
            >"${log}.${i}.out" 2>"${log}.${i}"; echo $? >"${log}.${i}.status") &
    done
    wait
    winners=0; losers=0
    for i in 1 2 3; do
        if [ "$(cat "${log}.${i}.status")" = 0 ] && grep -q "takes the lock over" "${log}.${i}"; then winners=$((winners + 1))
        elif [ "$(cat "${log}.${i}.status")" != 0 ] && grep -q "another run (pid" "${log}.${i}"; then losers=$((losers + 1))
        fi
    done
    if [ "${winners}" = 1 ] && [ "${losers}" = 2 ] && installed "${dir}" && [ ! -e "${lock}" ]; then
        ok "${KIND} S7 one of three racing runs takes the stale lock over"
    else bad "${KIND} S7 race: ${winners} winners, ${losers} losers: $(cat "${log}".[123])"; fi

    # S8: a takeover that was itself interrupted is reported, not guessed at.
    dir="$(mkcase s8)"; log="${dir}.log"; lock="${dir}/${LOCK_REL}"
    write_owner "${lock}" "$(dead_pid)" "${HOST}" "" 8.1
    mkdir "${lock}/claim.8.1"
    st="$(run "${dir}" "${log}" FAKE_CURL="copy:${ARCHIVE}")"
    if [ "${st}" != 0 ] && grep -q "interrupted" "${log}" && grep -q "claim.8.1" "${log}"; then
        ok "${KIND} S8 an interrupted takeover is reported with what to do"
    else bad "${KIND} S8 interrupted takeover (status ${st}): $(cat "${log}")"; fi

    # S9: a stale lock with a claim left by a killed taker of an older holder: the new holder's
    # record is what counts, and the leftover claim does not keep the lock from being released.
    dir="$(mkcase s9)"; log="${dir}.log"; lock="${dir}/${LOCK_REL}"
    write_owner "${lock}" "$(dead_pid)" "${HOST}" "" 9.2
    mkdir "${lock}/claim.9.1"
    st="$(run "${dir}" "${log}" FAKE_CURL="copy:${ARCHIVE}")"
    if [ "${st}" = 0 ] && installed "${dir}" && [ ! -e "${lock}" ]; then
        ok "${KIND} S9 leftover claims of older holders are cleared"
    else bad "${KIND} S9 leftover claim (status ${st}): $(cat "${log}"; ls -la "${lock}" 2>&1)"; fi

    # S10: a signal that comes while the lock changes hands takes effect once it has. The run
    # waits on an ownerless lock, gets SIGTERM, then finds a stale record (written meanwhile),
    # takes the lock over, and only then stops, giving the lock back.
    dir="$(mkcase s10)"; log="${dir}.log"; lock="${dir}/${LOCK_REL}"
    mkdir -p "${lock}"
    (cd "${dir}" && exec env FAKE_CURL="copy:${ARCHIVE}" "${BASH_BIN}" "${SCRIPT}" >"${log}.out" 2>"${log}") &
    pid=$!
    sleep 0.5
    kill -TERM "${pid}"
    sleep 0.5
    write_owner "${lock}" "$(dead_pid)" "${HOST}" "" 10.1
    wait "${pid}"; st=$?
    if [ "${st}" = 143 ] && grep -q "takes the lock over" "${log}" && grep -q "interrupted" "${log}" \
        && [ ! -e "${lock}" ] && ! installed "${dir}"; then
        ok "${KIND} S10 a signal during the handover takes effect after it, and the lock is given back"
    else bad "${KIND} S10 deferred signal (status ${st}): $(cat "${log}"; ls -la "${lock}" 2>&1)"; fi

    # S11: a lock that cannot be made is reported as such, not as a lock without an owner record.
    dir="$(mkcase s11)"; log="${dir}.log"; lock="${dir}/${LOCK_REL}"
    mkdir -p "$(dirname "${lock}")"
    chmod 0555 "$(dirname "${lock}")"
    st="$(run "${dir}" "${log}" FAKE_CURL="copy:${ARCHIVE}")"
    chmod 0755 "$(dirname "${lock}")"
    if [ "${st}" != 0 ] && grep -q "cannot create the lock" "${log}" && ! grep -q "no owner record" "${log}"; then
        ok "${KIND} S11 a lock that cannot be made is reported as such"
    else bad "${KIND} S11 unwritable downloads (status ${st}): $(cat "${log}")"; fi

    # S12: a failed download leaves nothing behind, the lock included.
    dir="$(mkcase s12)"; log="${dir}.log"
    st="$(run "${dir}" "${log}" FAKE_CURL=fail)"
    if [ "${st}" = 1 ] && grep -q "failed" "${log}" && nothing_left "${dir}"; then
        ok "${KIND} S12 a failed download leaves nothing behind"
    else bad "${KIND} S12 failed download (status ${st}): $(cat "${log}"; ls -la "$(dirname "${dir}/${LOCK_REL}")" 2>&1)"; fi
}

for KIND in ${kinds}; do
    setup_kind "${KIND}"
    scenarios
done
printf '%s passed, %s failed (cases kept in %s)\n' "${pass}" "${fail}" "${WORK}"
[ "${fail}" = 0 ]
