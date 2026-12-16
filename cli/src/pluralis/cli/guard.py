"""The deadline guard every rented box runs, which its on-start starts (`pluralis.testing.gpu_run` and
`pluralis.testing.devbox` for a run or kept box, `pluralis.cli.placement.fleet` for a placement's candidate): the
script the box runs, the on-start that starts it, and how a command reads the guard's own word that it armed for this
instance, label and deadline. The design and the options set aside are `pluralis.testing.devbox`'s docstring.
"""

import base64
import gzip
import math
import re
import time
from collections.abc import Callable
from enum import StrEnum
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Final, cast

from pluralis.cli import stops
from pluralis.cli.box import SSH_SLACK_S, Box
from pluralis.cli.lines import say
from pluralis.cli.provision import Rental, wait_ssh

API: Final = "https://console.vast.ai"
GUARD_LOG: Final = "deadline-guard.log"
# why: the file on the box that holds a later deadline for its guard, beside the guard's script and log in root's home,
# on the container's disk, which a restart keeps. The on-start gives the guard its whole path; an ssh session starts in
# that home, so `extend_guard` names it by its name alone, as GUARD_READ names the guard's log
GUARD_EXTENSION: Final = "/root/deadline-guard.extension"
# units: seconds. The guard bounds each call to the provider by GUARD_CALL_S and each try of its install of curl and jq
# by GUARD_INSTALL_S; keep waits GUARD_WAIT_S after the box's ssh answers, one such try and one call, for the guard to
# say whether it armed, looks for its word GUARD_POLL_S apart, and asks again GUARD_POLL_S after a read whose ssh call
# failed. The guard tries a failed install again, reads a
# record it cannot read again, steps toward its deadline and retries past it, each GUARD_RETRY_S apart
GUARD_CALL_S: Final = 30
GUARD_INSTALL_S: Final = 300
GUARD_WAIT_S: Final = float(GUARD_INSTALL_S + GUARD_CALL_S)
GUARD_POLL_S: Final = 5
GUARD_RETRY_S: Final = 60
# why: the guard, run by sh on the box with the deadline (UTC epoch seconds), the rental's whole label, the API,
# GUARD_RETRY_S, GUARD_CALL_S, GUARD_INSTALL_S and GUARD_EXTENSION. It refuses at once a deadline that is not 1 to 12
# digits without a leading zero, since its shell would read that as octal or could not subtract from it, and it counts
# the time left before it says it armed, so no failed subtraction follows that word. As it arms and after each step
# toward its deadline it reads the extension file (`extend_guard` writes it): a time there later than its deadline
# becomes its deadline, said in an `extended:` line, and any other new content is said in a `not extended:` line and
# changes nothing. So one guard process serves a rental however often it is extended, and a restart, whose on-start
# starts the guard with the first deadline, arms the latest one. Past its deadline it reads the file no more. It
# installs curl and jq, which the CUDA image lacks, and tries again until both are there, since after keep has ended no
# one else would end the box. Each try runs under `timeout -s KILL`, which kills the try's whole process group at the
# bound: a TERM, even with -k, ends only the shell that runs the try, and an apt-get under it that ignores TERM then
# runs on holding the package manager's locks. Each try first finishes any install a kill interrupted (`dpkg
# --configure -a`). `mine` parses the reply with jq, so only the instance object's own `id` and `label` decide, never
# text elsewhere in the reply. It is 0 when the id is CONTAINER_ID and the label is the whole label, 1 when the
# instance object has an integer id and a string label and either differs, and 2 when there is no answer, because the
# call failed or the reply is not one JSON record whose instance object has an integer id and a string label. The guard
# reads the record until a read answers, since after a restart no keep is left to act on its refusal, and only a record
# that names another instance or label refuses it; it never destroys before a read shows the box is the rental's. Its
# loops end with the box, which its own destroy or the operator's ends
GUARD_SCRIPT: Final = r"""deadline=$1 label=$2 api=$3 retry=$4 call_s=$5 install_s=$6 extension=$7 asked=
say() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
refuse() { say "not armed: $*"; exit 1; }
epoch() { case $1 in "" | 0* | *[!0-9]* | ?????????????*) return 1 ;; esac; }
later() {
    next=
    [ -f "$extension" ] || return 1
    IFS= read -r next < "$extension"
    [ "$next" != "$asked" ] || return 1
    asked=$next
    epoch "$next" && [ "$next" -gt "$deadline" ] && deadline=$next && return 0
    say "not extended: $next is not a time in UTC epoch seconds later than $deadline"
    return 1
}
call() { printf 'Authorization: Bearer %s\n' "$CONTAINER_API_KEY" | curl -fsS --max-time "$call_s" -H @- "$@"; }
owned='if length == 1 then .[0].instances else error end | if type == "object" and (.id | tojson | test("^[0-9]+$"))
    and (.label | type) == "string" then .id == $id and .label == $label else error end'
mine() {
    record=$(call "$api/api/v0/instances/$CONTAINER_ID/?owner=me") || return 2
    printf '%s' "$record" | jq -se --argjson id "$CONTAINER_ID" --arg label "$label" "$owned" >/dev/null 2>&1
    case $? in 0) return 0 ;; 1) return 1 ;; esac
    return 2
}
case ${CONTAINER_ID:-} in "" | *[!0-9]*) refuse "CONTAINER_ID is not an instance id" ;; esac
epoch "$deadline" || refuse "$deadline is not a time in UTC epoch seconds"
[ -n "${CONTAINER_API_KEY:-}" ] || refuse "CONTAINER_API_KEY is unset"
install='dpkg --configure -a; apt-get update -qq && apt-get install -y -qq --no-install-recommends curl jq'
have() { command -v curl >/dev/null 2>&1 && command -v jq >/dev/null 2>&1; }
until have || { timeout -s KILL "$install_s" sh -c "$install" >/dev/null 2>&1; have; }; do
    say "curl or jq is missing and apt-get did not install it; it tries again in $retry s"
    sleep "$retry"
done
while :; do
    mine
    case $? in
    0) break ;;
    1) refuse "the record of instance $CONTAINER_ID names another instance or label than $label" ;;
    esac
    say "the key cannot read instance $CONTAINER_ID yet; it reads it again in $retry s"
    sleep "$retry"
done
later
left=$((deadline - $(date +%s)))
say "armed: instance $CONTAINER_ID labelled $label destroys itself at $deadline"
while [ "$left" -gt 0 ]; do
    sleep $((left < retry ? left : retry))
    later && say "extended: instance $CONTAINER_ID labelled $label destroys itself at $deadline"
    left=$((deadline - $(date +%s)))
done
while :; do
    mine
    case $? in
    0) if call -X DELETE -H 'Content-Type: application/json' -d '{}' "$api/api/v0/instances/$CONTAINER_ID/" >/dev/null
       then say "the deadline passed and the provider took the destroy of instance $CONTAINER_ID"
       else say "the deadline passed; the destroy of instance $CONTAINER_ID failed and is tried again in $retry s"
       fi ;;
    1) say "the deadline passed; the record names another instance or label now, so no destroy was sent" ;;
    *) say "the deadline passed; instance $CONTAINER_ID could not be read, so no destroy was sent" ;;
    esac
    sleep "$retry"
done
"""
# why: the on-start writes the guard to the box and starts it in a session of its own, so it outlives the
# on-start; @GUARD@ is the guard gzipped and then in base64, so nothing in it can break the on-start's quoting and the
# on-start stays within the provider's limit (gzip is an essential package of the image's Ubuntu)
GUARD_START: Final = (
    "echo @GUARD@ | base64 -d | gunzip > /root/deadline-guard.sh &&"
    " setsid -f sh /root/deadline-guard.sh @ARGUMENTS@ >> /root/deadline-guard.log 2>&1 < /dev/null"
)
# why: waits on the box for the guard's first word, then prints its whole log
GUARD_READ: Final = (
    "for i in $(seq @TRIES@); do grep -q 'armed:' deadline-guard.log 2>/dev/null && break; sleep @POLL@; done;"
    " cat deadline-guard.log"
)
# why: writes the later deadline whole into the guard's extension file (a rename, so the guard never reads half of
# it), waits on the box for the guard to say it moved to that deadline or why it did not, then prints its whole log.
# It writes nothing over a file that holds a later deadline, read as the guard reads it: a dead controller's ssh can
# land after a later extension, and a restart's guard, which arms from the file, would otherwise end the box early
GUARD_EXTEND: Final = (
    "e=0; [ -f @FILE@ ] && IFS= read -r e < @FILE@; case $e in '' | 0* | *[!0-9]* | ?????????????*) e=0 ;; esac;"
    " [ \"$e\" -le @LATER@ ] && printf '%s\\n' @LATER@ > @FILE@.part && mv -f @FILE@.part @FILE@ &&"
    " for i in $(seq @TRIES@); do"
    " grep -q -e ' destroys itself at @LATER@$' -e ' not extended: @LATER@ ' deadline-guard.log 2>/dev/null && break;"
    " sleep @POLL@; done; cat deadline-guard.log"
)
# units: seconds. The guard reads its extension file once a step of at most GUARD_RETRY_S, so extend_guard waits
# that long and two of its looks at the log for the guard's word
GUARD_EXTEND_WAIT_S: Final = float(GUARD_RETRY_S + 2 * GUARD_POLL_S)
GUARD_ARMED: Final = re.compile(
    r"^\S+ (?:armed|extended): instance (?P<instance>\d+) labelled (?P<label>\S+)"
    r" destroys itself at (?P<deadline>\d+)$"
)
GUARD_REFUSED: Final = re.compile(r"^\S+ not armed: (?P<reason>.+)$")
# why: the statuses of a call that read the guard's log: GUARD_READ and GUARD_EXTEND end with `cat`, which gives 0, or
# 1 while the guard has no log yet. Any other status is the call's own failure (ssh's 255, 124 at Box's bound, a
# signal's negative status), whose output is ssh's error or the guard's log cut short, so its last line may not be the
# guard's last word
ANSWERED: Final = frozenset({0, 1})


class Guard(StrEnum):
    """The deadline guard's last word in its log, or UNREAD when no ssh call to the box read that log."""

    ARMED = "armed"
    REFUSED = "refused"
    SILENT = "silent"
    UNREAD = "unread"


def guard_start(label: str, deadline: int) -> str:
    """The on-start that writes the guard to the box and starts it for `label` and `deadline`."""
    packed = base64.b64encode(gzip.compress(GUARD_SCRIPT.encode(), mtime=0)).decode("ascii")
    bounds = (GUARD_RETRY_S, GUARD_CALL_S, GUARD_INSTALL_S)
    arguments = " ".join(map(str, (deadline, label, API, *bounds, GUARD_EXTENSION)))
    return GUARD_START.replace("@GUARD@", packed).replace("@ARGUMENTS@", arguments)


def guard_word(log: str, *, instance_id: int, label: str, deadline: int) -> tuple[Guard, str]:
    """The guard's last word in its log, with the line or the reason. It is armed only when its last armed, extended
    or refused line says it armed or extended for this instance, label and deadline; such a line naming another is a
    refusal, and a log with none of them is silence."""
    for line in reversed(log.splitlines()):
        if (armed := GUARD_ARMED.match(line)) is not None:
            named = (int(armed["instance"]), armed["label"], int(armed["deadline"]))
            if named == (instance_id, label, deadline):
                return Guard.ARMED, line
            return Guard.REFUSED, f"it armed for instance {named[0]}, label {named[1]}, deadline {named[2]}"
        if (refused := GUARD_REFUSED.match(line)) is not None:
            return Guard.REFUSED, refused["reason"]
    return Guard.SILENT, "it has not said whether it armed"


def read_guard(
    box: Box, log: Path, *, instance_id: int, label: str, deadline: int, wait_s: float, left_s: Callable[[], float]
) -> tuple[Guard, str]:
    """The word of the guard on instance `instance_id` under `label`, waited for on the box for up to `wait_s`, and
    never past the rental's deadline, `left_s()` seconds away (`_said`), so a word that comes back after it is UNREAD;
    the guard's log is copied to `log`, a late one included."""
    word = partial(guard_word, instance_id=instance_id, label=label, deadline=deadline)
    said = _said(box, log, GUARD_READ, word, wait_s=wait_s, left_s=left_s, poll_s=GUARD_POLL_S)
    if said[0] is not Guard.UNREAD and left_s() <= 0:
        return Guard.UNREAD, f"its word came back after the rental's deadline ({said[0]}: {said[1]})"
    return said


def extend_guard(  # noqa: PLR0913  # why: the box, its log, the guard's three terms and the wait's three
    box: Box,
    log: Path,
    *,
    instance_id: int,
    label: str,
    later: int,
    left_s: Callable[[], float],
    wait_s: float = GUARD_EXTEND_WAIT_S,
    poll_s: float = GUARD_POLL_S,
) -> tuple[Guard, str]:
    """Give the running guard of instance `instance_id` under `label` the later deadline `later` (UTC epoch seconds)
    and its word, waited for on the box for up to `wait_s`, no call starting past the rental's deadline now, `left_s()`
    seconds away, and a word that comes back after it taken as it is, since the guard can take an extension at its
    deadline; looked for `poll_s` apart, it is armed once the guard says it destroys the box at `later`. The same guard
    process keeps counting down, so the box never runs without one or with two; the guard's log is copied to `log`. A
    call that failed is asked again (`_said`). Unverified: asking again writes nothing new, since the box writes no
    deadline over a later one and the guard says nothing more of a deadline it already took."""
    word = partial(guard_word, instance_id=instance_id, label=label, deadline=later)
    command = GUARD_EXTEND.replace("@LATER@", str(later)).replace("@FILE@", PurePosixPath(GUARD_EXTENSION).name)
    return _said(box, log, command, word, wait_s=wait_s, left_s=left_s, poll_s=poll_s)


def _said(
    box: Box,
    log: Path,
    command: str,
    word: Callable[[str], tuple[Guard, str]],
    *,
    wait_s: float,
    left_s: Callable[[], float],
    poll_s: float,
) -> tuple[Guard, str]:
    """The guard's word, `word` of what `command` prints on the box, asking again `poll_s` after a call that failed
    until `wait_s` pass or the rental's deadline, `left_s()` seconds away, does, whichever comes first, as `wait_ssh`
    ends, and UNREAD with ssh's last status when no call answered. No call starts once that deadline has passed, and
    one that started before it may end up to SSH_SLACK_S past it (`_one_call`). `command` looks at the guard's log
    @TRIES@ times @POLL@ seconds apart and prints it; each call's looks fill what is left of that wait, counted from
    the first call, and its output is written over `log`, which then holds the guard's log or the last failed call's
    error. A failed call (its status outside ANSWERED) is said once per run of failures, with the box it asked."""
    wait = min(wait_s, max(left_s(), 0.0))
    end = time.monotonic() + wait
    failed = 0
    status: int | None = None
    while left_s() > 0:
        status = _one_call(box, log, command, left_s=end - time.monotonic(), poll_s=poll_s)
        if status in ANSWERED:
            return word(log.read_text(encoding="utf-8", errors="replace") if log.is_file() else "")
        failed += 1
        if time.monotonic() >= end:
            break
        if failed == 1:
            where = f"{box.host}:{box.port}"
            say(f"a read of the deadline guard's log on {where} failed (exit {status}); asking again for {wait:.0f} s")
        stops.pause(min(poll_s, max(end - time.monotonic(), 0.0)))
    if left_s() <= 0:
        last = f"; the last exited {status}" if failed else ""
        return Guard.UNREAD, f"the rental's deadline passed before an ssh call read its log ({failed} tried){last}"
    return Guard.UNREAD, f"no ssh call read its log in {wait:.0f} s ({failed} tried); the last exited {status}"


def _one_call(box: Box, log: Path, command: str, *, left_s: float, poll_s: float) -> int:
    """The status of one call of `command` on the box, whose looks `poll_s` apart fill `left_s`, at least one, with its
    output written over `log`."""
    log.unlink(missing_ok=True)
    left_s = max(left_s, 0.0)
    looks = command.replace("@TRIES@", str(max(math.ceil(left_s / poll_s), 1))).replace("@POLL@", str(poll_s))
    # why: the looks end by the rental's deadline, and the call keeps SSH_SLACK_S past them, so it may end up to that
    # far past the deadline. Cut at the deadline, it would end before the command's closing `cat`, so a guard silent
    # until then would leave no copy of its log once `ready` refuses its box, and an extension the guard took at its
    # deadline would read as not taken. The overrun bills only a box whose guard didn't arm, since an armed guard ends
    # the box at its deadline whatever this call does, and run and keep destroy an unarmed one once `ready` refuses
    # it, so it costs at most SSH_SLACK_S of one box
    return box.ssh(looks, timeout_s=left_s + SSH_SLACK_S, log=log)


def ready(box: Box, rental: Rental, deadline: int, *, ssh_wait_s: float, guard_wait_s: float) -> str | None:
    """None once the box's ssh answers within `ssh_wait_s` and its guard says within `guard_wait_s`, and before the
    rental's deadline, that it armed for this instance, label and deadline, which is said; otherwise why no work may
    start on it. Run and keep alike start work only on a box whose own guard destroys it at its deadline, so a box
    whose operator never comes back ends, and a box whose guard can't be read, or says it armed only once its deadline
    has passed, is refused, its last call's SSH_SLACK_S past that deadline at most."""
    if not wait_ssh(box, rental, wait_s=ssh_wait_s):
        return f"no ssh answer in the {ssh_wait_s:.0f} s after the box first ran"
    log = rental.run_dir / GUARD_LOG
    word, detail = read_guard(
        box,
        log,
        instance_id=cast("int", rental.instance_id),
        label=rental.label,
        deadline=deadline,
        wait_s=guard_wait_s,
        left_s=rental.left_s,
    )
    if word is not Guard.ARMED:
        return f"its deadline guard is {word}: {detail}"
    say(f"the box's deadline guard says: {detail}")
    return None
