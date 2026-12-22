# shellcheck shell=bash
# shellcheck disable=SC2154 # LOCK and DOWNLOADS are set by the script that sources this file
#
# The lock of Kinolift's fetch scripts (tools/models/fetch-dev-ncnn.sh, tools/models/
# fetch-general.sh, tools/moltenvk/fetch.sh): two runs of one script never interleave, and a run
# that could not clean up (killed outright, or the machine went down) never blocks the next one.
# Sourced, not run. The script that sources it:
#
#   - sets LOCK, the lock directory's path, and DOWNLOADS, the directory it is in (it must
#     exist before take_lock), and defines log and die (die exits with status 1);
#   - sets `trap cleanup EXIT` and then calls exit_on_signals, so that HUP, INT and TERM end the
#     run through its cleanup;
#   - calls take_lock before it changes anything, and release_lock last in its cleanup.
#
# take_lock fails (through die) at once, saying who holds the lock, while another run holds it.
# The state below is this file's; scripts read none of it.

locked=""       # set while this run holds the lock
lock_token=""   # names this run's hold on the lock in its owner record
claim=""        # the claim this run made on a stale lock, until it has taken the lock over

# ---------------------------------------------------------------------------------------------
# The lock is a directory, since creating one is atomic on every file system. It holds the owner
# record of the run that holds it: pid, host, process start time and a token. A run that finds
# the lock held by a process that is gone takes it over, so a run that could not clean up never
# blocks the next one. Of several runs that find the same stale record, the one that creates the
# claim directory named after its token takes the lock over.
# ---------------------------------------------------------------------------------------------
HOST_NAME="$(uname -n 2>/dev/null || true)"
[ -n "${HOST_NAME}" ] || HOST_NAME="unknown"
owner_pid=""; owner_host=""; owner_started=""; owner_token=""
holder_gone=""      # why the holder no longer holds the lock, for the takeover message
pending_signal=""   # the exit status of a signal that came while the lock changed hands

# A process's start time as ps reports it, in a fixed form; empty where ps cannot tell (Git Bash,
# for one). A pid and its start time name one process: a pid used again belongs to a later start.
start_time() {
    { LC_ALL=C TZ=UTC0 ps -o lstart= -p "$1" 2>/dev/null || true; } | sed 's/^ *//; s/ *$//'
}

# Reads the owner record into owner_pid, owner_host, owner_started and owner_token; fails if
# there is none or it is not one this script writes.
read_owner() {
    local record key value
    owner_pid=""; owner_host=""; owner_started=""; owner_token=""
    record="$(cat -- "${LOCK}/owner" 2>/dev/null)" || return 1
    while IFS='=' read -r key value; do
        case "${key}" in
            pid) owner_pid="${value}" ;;
            host) owner_host="${value}" ;;
            started) owner_started="${value}" ;;
            token) owner_token="${value}" ;;
        esac
    done <<EOF
${record}
EOF
    case "${owner_pid}" in '' | 0* | *[!0-9]*) return 1 ;; esac
    case "${owner_token}" in '' | *[!0-9.]*) return 1 ;; esac
    [ -n "${owner_host}" ]
}

# Whether the process the owner record names still runs: its pid is in use (kill -0 fails for
# another user's process, ps does not) and, where ps reports start times, by the process that
# wrote the record. Otherwise sets holder_gone.
holder_running() {
    local now
    holder_gone="is no longer running"
    [ "${owner_pid}" != "$$" ] || return 1
    kill -0 "${owner_pid}" 2>/dev/null \
        || [ -n "$(ps -o pid= -p "${owner_pid}" 2>/dev/null || true)" ] || return 1
    now="$(start_time "${owner_pid}")"
    if [ -n "${owner_started}" ] && [ -n "${now}" ] && [ "${now}" != "${owner_started}" ]; then
        holder_gone="is no longer running (another process has its pid now)"
        return 1
    fi
    return 0
}

# Records this run as the holder. The record appears whole or not at all.
write_owner() {
    printf 'pid=%s\nhost=%s\nstarted=%s\ntoken=%s\n' "$$" "${HOST_NAME}" "$(start_time "$$")" \
        "${lock_token}" >"${LOCK}/owner.$$" && mv -f -- "${LOCK}/owner.$$" "${LOCK}/owner"
}

# A signal ends the run (the EXIT trap cleans up), except while the lock changes hands: then it
# waits until the lock has, so that no stopped run leaves a lock without its owner record.
exit_on_signals() {
    trap 'log "interrupted"; exit 129' HUP
    trap 'log "interrupted"; exit 130' INT
    trap 'log "interrupted"; exit 143' TERM
    if [ -n "${pending_signal}" ]; then
        log "interrupted"
        exit "${pending_signal}"
    fi
}
defer_signals() {
    trap 'pending_signal=129' HUP
    trap 'pending_signal=130' INT
    trap 'pending_signal=143' TERM
}

# Takes the lock, taking it over from a holder that is gone, or fails, saying who holds it.
take_lock() {
    local tries=0 waiting="" seen="" stale_pid="" item
    lock_token="$$.$(date +%s).${RANDOM}"
    defer_signals
    while :; do
        if mkdir "${LOCK}" 2>/dev/null; then
            locked=1
            write_owner || die "cannot write ${LOCK}/owner"
            exit_on_signals
            return 0
        fi
        if read_owner; then
            [ "${owner_host}" = "${HOST_NAME}" ] \
                || die "${LOCK} is held by pid ${owner_pid} on ${owner_host}, which cannot be checked from here; if that run is over, remove the lock (rm \"${LOCK}/owner\" && rmdir \"${LOCK}\") and re-run"
            if holder_running; then
                die "another run (pid ${owner_pid}) holds ${LOCK}; wait for it to finish, then re-run"
            fi
            waiting="claim"
            seen="${owner_token}"
            stale_pid="${owner_pid}"
            if mkdir "${LOCK}/claim.${seen}" 2>/dev/null; then
                claim="${LOCK}/claim.${seen}"
                # Unless another run took the lock over between the look and the claim.
                if read_owner && [ "${owner_token}" = "${seen}" ]; then
                    write_owner || die "cannot write ${LOCK}/owner"
                    locked=1
                    # This claim, and any left by a run stopped while it took an earlier holder's
                    # place; claims are empty directories.
                    for item in "${LOCK}"/claim.*; do
                        if [ -d "${item}" ]; then rmdir -- "${item}" 2>/dev/null || true; fi
                    done
                    claim=""
                    log "the run that held ${LOCK} (pid ${stale_pid}) ${holder_gone}; this run takes the lock over"
                    exit_on_signals
                    return 0
                fi
                rmdir -- "${claim}" 2>/dev/null || true
                claim=""
            fi
        elif [ -d "${LOCK}" ]; then
            waiting="record"
        else
            # Either the holder has just given the lock back, or the lock cannot be made.
            waiting="lock"
        fi
        # A run that has just made the lock, or is taking it over, writes its record at once.
        if [ "${tries}" -lt 20 ]; then
            tries=$((tries + 1))
            sleep 0.1
            continue
        fi
        [ "${waiting}" != "lock" ] \
            || die "cannot create the lock ${LOCK}; check that ${DOWNLOADS} is writable and holds nothing else of that name"
        [ "${waiting}" = "claim" ] \
            || die "${LOCK} has no owner record (its run was stopped as it began, or an older version of this script made it), so whether that run is over cannot be told; if no other run is going, remove the lock (rmdir \"${LOCK}\") and re-run"
        [ ! -d "${LOCK}/claim.${seen}" ] \
            || die "a run was interrupted while it took ${LOCK} over from pid ${stale_pid}; if no other run is going, remove its claim (rmdir \"${LOCK}/claim.${seen}\") and re-run"
        die "cannot take ${LOCK} over from pid ${stale_pid}, which is gone: creating ${LOCK}/claim.${seen} fails"
    done
}

# Gives the lock back. Only this run's own record is removed: had another run taken the lock
# over, judging this one gone, the lock would be that run's now.
release_lock() {
    if [ -f "${LOCK}/owner.$$" ]; then rm -- "${LOCK}/owner.$$"; fi
    if [ -n "${claim}" ]; then rmdir -- "${claim}" 2>/dev/null; fi
    [ -n "${locked}" ] || return 0
    if read_owner; then
        if [ "${owner_token}" != "${lock_token}" ]; then
            log "another run took ${LOCK} over; it is left to that run"
            return 0
        fi
        rm -- "${LOCK}/owner"
    fi
    # A run giving up a claim it made too late can hold up the rmdir for a moment.
    rmdir -- "${LOCK}" 2>/dev/null || { sleep 0.2 && rmdir -- "${LOCK}" 2>/dev/null; } \
        || log "left ${LOCK}: it holds files this script did not create"
}
