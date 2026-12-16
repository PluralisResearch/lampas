"""A script on the rented box that outlives the operator's network. One short ssh call starts it in a session of its
own, its output in a log beside it and its exit status written with one rename when it ends; then short calls poll
for that status. A call that fails, with ssh's own status 255, at its bound, or after the operator's address changed,
is asked again until the rental's deadline and is never read as the script's end: only the status, or the deadline,
ends it.

The start is safe to ask again: the detached shell makes a marker folder first and ends at once when it is already
there, so a start whose answer was lost never runs the script twice, and the marker tells a teardown whether the script
ever started. The marker also holds the id of the script's process group, which the start's session made, so `stopped`
ends the script and everything it started, TERM then KILL, and returns only once the box shows no process of that group
left. Beside the id it holds when the group's leader and the box's first process started, so a stop signals that group
alone, never another that took its id after it ended or after the box restarted, and a stop that saw the group gone
marks the fence so, which every later stop ends at. `pluralis.cli.provision.run_script` runs run's box script,
keep's setup and an exec's command this way, and `box attach` polls a started script whose operator process died.
"""

import hashlib
import math
import re
import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from pluralis.cli.box import RETRY_CAP_S, RETRY_S, Box, paced
from pluralis.cli.durable import flushed
from pluralis.cli.lines import say

# why: the box's own names for a script's start marker, status and log, beside the script in root's home on the box
FENCE_SUFFIX: Final = ".fence"
STATUS_SUFFIX: Final = ".status"
LOG_SUFFIX: Final = ".log"
# why: the name, after the script's own, of the copy of its log a teardown takes on the box from a script still
# running
SO_FAR_SUFFIX: Final = ".so-far"
POLL_FILE: Final = "box.poll"
# units: bytes. A poll's or a log proof's answer is kept here no further than ANSWER_BYTES: its one marked line and
# what a box's shell prints before it
ANSWER_BYTES: Final = 64 * 1024
# why: the status a start writes in place of the script's when ps cannot give it both start times, so the script never
# runs without the identity a stop checks and its waiter learns at once; 126, as a shell gives a command it cannot run
UNMARKED: Final = 126
# why: starts a shell in a session of its own, given the script's fence, status, log and script as its arguments, so no
# name is ever read as shell text. It takes the fence, a folder made with one mkdir, makes the script's log, empty, and
# writes its own pid, the id of the process group the session made, and when it and the box's first process started,
# as ps gives each, one a line, to the fence's start marker with one hard link, the log first, so a box that restarts
# at any instant after the marker holds a log for the teardown to copy back and prove; a start time ps does not give,
# its lookup failing or empty, leaves the fence without a marker and the status UNMARKED, and nothing runs. The link
# fails when the marker's name is taken, as a teardown's cancel takes it (CANCEL), and the start then ends without
# running anything. Only then does it look for a cancel, so a stop that marks the fence cancelled before it looks for
# the marker either finds the marker and ends the group or leaves a start that ends without running anything, and so
# does a stop barrier in any folder above the fence (STOP_EVERY). A start that finds the fence taken, by an earlier
# start or by a teardown's cancel, ends at once. Otherwise it runs the script once, stdin closed and output in its log,
# and writes the exit status to a part file renamed into place, so a poll reads no status or the whole one. The call's
# own output is closed, so it returns once the shell has started
START: Final = (
    "setsid -f sh -c '"
    'mkdir "$1" 2>/dev/null || exit 0; b=$(ps -o lstart= -p $$) && i=$(ps -o lstart= -p 1) && [ -n "$b" ] '
    f'&& [ -n "$i" ] || {{ echo {UNMARKED} > "$2.part" && mv "$2.part" "$2"; exit 0; }}; '
    ': > "$3" && { echo $$; echo $b; echo $i; } > "$1/start.part" && ln "$1/start.part" "$1/start" || exit 0; '
    'rm -f "$1/start.part"; test -e "$1/cancel" && exit 0; d=$(dirname "$1"); '
    'while :; do test -e "$d/@BARRIER@" && exit 0; case $d in /|.) break;; esac; d=$(dirname "$d"); done; '
    'rm -f "$2" "$2.part"; bash "$4" > "$3" 2>&1 < /dev/null; echo $? > "$2.part" && mv "$2.part" "$2"'
    "' sh @FENCE@ @STATUS@ @LOG@ @SCRIPT@ > /dev/null 2>&1 < /dev/null"
)
# why: a teardown's race for the same fence, settled by names each side takes with a call that fails when the name is
# taken, so whichever comes first decides for good. Its mkdir, when it wins, marks the fence cancelled, so no start
# that arrives later ever runs the script (exit 0). A fence a start took is settled at its start marker's name: the
# cancel takes it as a symbolic link to nothing, so a start that has not linked its marker yet, on its way to it,
# ended there by a restart or one whose ps gave no start time (UNMARKED), never runs the script (exit 0); a marker the
# start linked, a file, says started (exit 3); a name neither holds is a fence the box could not mark (exit 4)
CANCEL: Final = (
    "if mkdir @FENCE@ 2>/dev/null; then : > @FENCE@/cancel; exit 0; fi; ln -s cancelled @FENCE@/start 2>/dev/null; "
    "test -L @FENCE@/start && exit 0; test -f @FENCE@/start && exit 3; exit 4"
)
# units: seconds. A stopped script's process group gets STOP_GRACE_S after TERM before KILL, and as long again after
# KILL to be seen gone, the box looking STOP_TICK_S apart
STOP_GRACE_S: Final = 5.0
STOP_TICK_S: Final = 0.1
# why: ends a script's run for good. With no folder to hold the fence no start can run, and a fence no start took yet
# is taken here and marked cancelled, so a start still on its way ends at its own mkdir; a fence a start took is
# marked cancelled before its start marker is looked for, so a start that has not marked it yet ends at its look for
# the cancel (START). A marked fence's process group, whose id the marker holds, gets TERM, then KILL once @GRACE@ s
# pass, unless it is not the group the start made: the box's first process started at another time than the marker
# says, as after a restart, or the id's own process did, so the id is another process's now and the start's group
# ended before it, since no process takes an id a live group holds. A group whose leader is gone gets no signal
# either, since nothing then shows it is the start's: its id may have gone to another session whose leader ended too,
# so the stop exits 8 while a process of the group lives and marks the fence gone once none does. The id's own process
# is looked for in a listing of every process, never asked for alone: a lookup of one pid prints nothing both when
# that process is gone and when ps fails, and only the first is a leader gone. Exit 0 once no process of the group is
# left but zombies, which a container whose first process reaps no orphans keeps, and then the fence is marked gone,
# so a later stop signals nothing (exit 0); 5 when a process outlives KILL, 4 for a fence it cannot mark or a marker
# without a group's id and start times, and 6 when the box cannot list or filter its processes, so no stop signals or
# is read as done without a look. A look excludes zombies through ps, the procps of the boxes' setup. Its kill names
# the group as -ID with no `--`, which dash's kill, the /bin/sh of Debian and Ubuntu, refuses as an illegal number
STOP: Final = (
    'f=@FENCE@; test -d "$(dirname "$f")" || exit 0; if mkdir "$f" 2>/dev/null; then : > "$f/cancel"; exit 0; fi; '
    ': > "$f/cancel" || exit 4; test -e "$f/start" || exit 0; test -e "$f/gone" && exit 0; '
    '{ read -r g; read -r born; read -r boot; } < "$f/start" || exit 4; '
    'case $g in \'\'|*[!0-9]*) exit 4;; esac; [ -n "$born" ] && [ -n "$boot" ] || exit 4; '
    'gone() { : > "$f/gone"; exit 0; }; init=$(ps -o lstart= -p 1) || exit 6; [ "$(echo $init)" = "$boot" ] || gone; '
    "alive() { listed=$(ps -A -o pgid= -o stat=) || exit 6; printf '%s\\n' \"$listed\" | "
    "awk -v g=\"$g\" '$1 == g && $2 !~ /^Z/ { found = 1 } END { exit !found }'; r=$?; "
    '[ "$r" -le 1 ] || exit 6; return "$r"; }; '
    "lead=$(ps -A -o pid= -o lstart=) || exit 6; "
    'now=$(printf \'%s\\n\' "$lead" | awk -v g="$g" \'$1 == g { $1 = ""; print; exit }\') || exit 6; '
    'if [ -z "$now" ]; then alive && exit 8; gone; fi; [ "$(echo $now)" = "$born" ] || gone; '
    'kill -TERM "-$g" 2>/dev/null; for i in $(seq @TICKS@); do alive || gone; sleep @TICK@; done; '
    'kill -KILL "-$g" 2>/dev/null; for i in $(seq @TICKS@); do alive || gone; sleep @TICK@; done; exit 5'
)
GONE: Final = 0
# why: the stop's answers that say a group is not shown gone, or not shown the start's (8), which asking again does
# not change, 7 for a folder whose fences could not all be listed; any status but these and GONE is a call that
# failed
NOT_GONE: Final = frozenset({4, 5, 6, 7, 8})
ANSWERED: Final = NOT_GONE | {GONE}
# why: the stop barrier's name, a file in a folder no detached script below it starts under once it exists
BARRIER: Final = ".stopped"
# why: ends for good every detached script under @FOLDER@, which none was ever started under when it does not exist.
# It writes the folder's stop barrier first, so a start that has not taken its fence yet ends at its look for the
# barrier (START); then it lists every fence under the folder and ends each as STOP ends one, in a subshell of its own
# with stdin closed, so no stop reads the list. A listing that fails exits 7, never read as an empty one; the exit is
# GONE only when every group is gone, otherwise the last other answer. The whole is a subshell, so a caller can follow
# it with `&& COMMAND` that runs only after every group is gone
STOP_EVERY: Final = (
    "(test -d @FOLDER@ || exit 0; : > @FOLDER@/@BARRIER@ || exit 6; "
    "fences=$(find @FOLDER@ -name '*@SUFFIX@' -type d) || exit 7; printf '%s\\n' \"$fences\" | "
    '{ s=0; while IFS= read -r f; do [ -n "$f" ] || continue; (@STOP@) < /dev/null || s=$?; done; exit $s; })'
)
# why: the box's own size in bytes and SHA-256 of a script's log, on one marked line, to prove a copy of it
LOG_PROOF: Final = "printf '@MARK@ %s %s\\n' \"$(wc -c < @LOG@)\" \"$(sha256sum < @LOG@ | cut -d' ' -f1)\""
# why: a copy on the box of a script's log as it stands, which LOG_PROOF and the fetch then read as one file the
# script never writes to
LOG_SNAPSHOT: Final = "cp @LOG@ @COPY@"
# why: one poll prints one line, POLL_MARK, the script's status, or while it has none `restarted` when the box's
# first process started at another time than the fence's start marker says, as after a restart, which ended the
# script before it wrote one, and `running` otherwise; then its log's size in bytes. The mark tells that line from
# what the box's sshd prints first on every call (vast's "Welcome to vast.ai")
POLL: Final = (
    "printf '@MARK@ %s %s\\n' \"$(cat @STATUS@ 2>/dev/null || { b=$(sed -n 3p @FENCE@/start 2>/dev/null); "
    'i=$(ps -o lstart= -p 1); [ -n "$b" ] && [ -n "$i" ] && [ "$(echo $i)" != "$b" ] && echo restarted '
    '|| echo running; })" "$(wc -c < @LOG@ 2>/dev/null || echo 0)"'
)
POLL_MARK: Final = "poll:"
# why: a command template's markers, an at-sign, capitals and an at-sign, which `filled` replaces
MARKER: Final = re.compile(r"@[A-Z]+@")
RUNNING: Final = "running"
RESTARTED_WORD: Final = "restarted"
# why: the status a poll reads for a script its box's restart ended before it wrote one, as a shell gives a command
# SIGKILL ended
RESTARTED: Final = 137
# why: what a wait returns when the rental's deadline passed before the script's status came, as coreutils' timeout
PAST_DEADLINE: Final = 124
# why: what `awaited` returns once its caller's stop ended the wait, with the script maybe still running for the
# teardown's stop to end; 143, as a shell gives a command SIGTERM ended
CANCELLED: Final = 143


@dataclass(frozen=True, slots=True, kw_only=True)
class Pacing:
    """How a started script is polled, in seconds: the first poll `first_poll_s` after the start, each next one
    `poll_growth` times as far as the last up to `poll_s`, so a short script is seen to end soon and a long one is
    asked every `poll_s`;
    each call bounded by `call_s`; and a failed call asked again after `retry_s`, doubled for each failure in a row up
    to `retry_cap_s`."""

    first_poll_s: float = 0.05
    poll_growth: float = 1.5
    poll_s: float = 15.0
    call_s: float = 30.0
    retry_s: float = RETRY_S
    retry_cap_s: float = RETRY_CAP_S

    def poll_wait_s(self, polls: int) -> float:
        """The wait after the `polls`-th answered poll: `first_poll_s` grown by `poll_growth` once per earlier one,
        the count of growths capped first, as `backoff_s` caps its doublings."""
        growths = max(math.ceil(math.log(self.poll_s / self.first_poll_s, self.poll_growth)), 0)
        return min(self.first_poll_s * self.poll_growth ** min(polls - 1, growths), self.poll_s)

    def backoff_s(self, failed: int) -> float:
        """The wait after the `failed`-th failed call in a row: `retry_s` doubled once per earlier failure up to
        `retry_cap_s` (`box.paced`)."""
        return paced(failed, first_s=self.retry_s, cap_s=self.retry_cap_s)


PACING: Final = Pacing()


class UnfilledMarkerError(ValueError):
    """A command template whose markers a fill does not all name, which would reach a shell with a marker in it."""

    def __init__(self, markers: list[str]) -> None:
        super().__init__(f"the template's markers {markers} were given no word")


def filled(template: str, words: Mapping[str, str]) -> str:
    """`template` with each of its markers replaced by its word in `words`, in one pass over the template alone, so a
    word that holds a marker's text, as a path can, is taken as it is and never filled in again; `UnfilledMarkerError`
    when `words` lacks one of its markers."""
    if missing := sorted(set(MARKER.findall(template)) - set(words)):
        raise UnfilledMarkerError(missing)
    return MARKER.sub(lambda found: words[found.group(0)], template)


def named(command: str, script_file: str, words: Mapping[str, str] | None = None) -> str:
    """`command` filled in one pass (`filled`) with the script's own name, fence, status and log, each quoted as one
    shell word, so a path is never read as shell text, the poll's mark, and the caller's own `words`."""
    names = {"@SCRIPT@": script_file, "@FENCE@": f"{script_file}{FENCE_SUFFIX}"}
    names |= {"@STATUS@": f"{script_file}{STATUS_SUFFIX}", "@LOG@": f"{script_file}{LOG_SUFFIX}"}
    quoted = {marker: shlex.quote(name) for marker, name in names.items()}
    return filled(command, quoted | {"@MARK@": POLL_MARK, "@BARRIER@": BARRIER} | dict(words or {}))


def started(box: Box, script_file: str, left_s: Callable[[], float], pacing: Pacing = PACING) -> bool:
    """Start `script_file`, already on the box, asking again after a failed call until one succeeds (True) or
    `left_s()`, the time left before the rental's deadline, runs out, the box's stop is set (`Box.stop`) or a failed
    call finds the box's provider showing it stopped (`Box.provider_stopped`) (False)."""
    failed = 0
    while (remaining := left_s()) > 0 and not box.stopped:
        if box.ssh(named(START, script_file), timeout_s=min(pacing.call_s, remaining)) == 0:
            return True
        failed += 1
        if failed == 1:
            say(f"starting {script_file} failed; asking again until the rental's deadline")
        if box.provider_stopped() or box.pause(min(pacing.backoff_s(failed), max(left_s(), 0.0))):
            return False
    return False


def fenced(box: Box, script_file: str, *, call_s: float) -> bool | None:
    """Race any start still on its way for the script's fence (CANCEL): False once this call or an earlier cancel took
    the fence, or its start marker's name before the start that took the fence linked its marker, so the script never
    ran and never will; True when a start linked its marker, so the script started; None when the box gave no answer
    or could not mark the fence."""
    return {0: False, 3: True}.get(box.ssh(named(CANCEL, script_file), timeout_s=call_s))


def stopped(
    box: Box, script_file: str, left_s: Callable[[], float], pacing: Pacing = PACING, *, grace_s: float = STOP_GRACE_S
) -> bool:
    """End the started script's process group (STOP), TERM then KILL `grace_s` later, asking again after a failed
    call until the box answers or `left_s()`, the time this stop may take, runs out. True once the box shows no process
    of the group left, the group the start made ended before its id or the box's first process changed, or no start
    ever marked the script's fence; False when one outlived KILL, the box cannot show the group gone, a process of the
    group lives on after its leader, which then gets no signal, or no answer came, so the caller keeps what the group
    may still write to."""
    ticks = max(math.ceil(grace_s / STOP_TICK_S), 1)
    command = named(STOP, script_file, {"@TICKS@": str(ticks), "@TICK@": str(STOP_TICK_S)})
    failed = 0
    while (remaining := left_s()) > 0:
        status = box.ssh(command, timeout_s=min(pacing.call_s + 2 * grace_s, remaining))
        if status in ANSWERED:
            return status == GONE
        failed += 1
        if failed == 1:
            say(f"stopping {script_file} failed; asking again while the stop has time")
        box.pause(min(pacing.backoff_s(failed), max(left_s(), 0.0)))
    return False


def stop_every(folder: str, *, grace_s: float = STOP_GRACE_S) -> str:
    """The box's command that ends every detached script under `folder` (STOP_EVERY), each with `grace_s` from TERM
    to KILL, which a caller runs before it reads what those scripts wrote: its exit is GONE once no process of any of
    them is left, one of NOT_GONE when a group is not shown gone, and anything else a call that failed."""
    ticks = str(max(math.ceil(grace_s / STOP_TICK_S), 1))
    one = filled(STOP, {"@FENCE@": '"$f"', "@TICKS@": ticks, "@TICK@": str(STOP_TICK_S)})
    words = {"@FOLDER@": shlex.quote(folder), "@SUFFIX@": FENCE_SUFFIX, "@BARRIER@": BARRIER, "@STOP@": one}
    return filled(STOP_EVERY, words)


def copied_log(box: Box, run_dir: Path, script_file: str, log: Path, *, call_s: float) -> bool:
    """Copy the script's log to `log` only when it arrives whole: fetched under a part name, proved against the size
    and SHA-256 the box gives for it (LOG_PROOF), put on the disk itself, then renamed into place with its folder on
    the disk too (`pluralis.cli.durable.flushed`), since a True here is leave to destroy the box that held the only
    other copy; a copy short of that leaves no `log` and returns False."""
    answer = run_dir / POLL_FILE
    answer.unlink(missing_ok=True)
    if box.ssh(named(LOG_PROOF, script_file), timeout_s=call_s, log=answer, max_bytes=ANSWER_BYTES) != 0:
        return False
    text = answer.read_text(encoding="utf-8", errors="replace") if answer.is_file() else ""
    marked = [line.split()[1:] for line in text.splitlines() if line.startswith(f"{POLL_MARK} ")]
    part = log.with_name(f"{log.name}.part")
    part.unlink(missing_ok=True)
    match marked[-1] if marked else []:
        case [size, digest] if (
            size.isdigit() and box.fetch(f"{script_file}{LOG_SUFFIX}", part) == 0 and part.is_file()
        ):
            with part.open("rb") as copied:
                whole = (
                    part.stat().st_size == int(size) and hashlib.file_digest(copied, "sha256").hexdigest() == digest
                )
        case _:
            whole = False
    if not whole:
        part.unlink(missing_ok=True)
        return False
    flushed(part)
    part.replace(log)
    flushed(log.parent)
    return True


def copied_log_so_far(box: Box, run_dir: Path, script_file: str, log: Path, *, call_s: float) -> bool:
    """`copied_log` of a running script's log as it stands: copied on the box first (LOG_SNAPSHOT), then that copy,
    which the script never writes to, proved and fetched, since a log that grows between its proof and its fetch never
    arrives whole. What arrives is a prefix of the log holding every line written before the copy; False when the box's
    copy fails or `copied_log` does."""
    snapshot = f"{script_file}{SO_FAR_SUFFIX}"
    words = {"@COPY@": shlex.quote(f"{snapshot}{LOG_SUFFIX}")}
    if box.ssh(named(LOG_SNAPSHOT, script_file, words), timeout_s=call_s) != 0:
        return False
    return copied_log(box, run_dir, snapshot, log, call_s=call_s)


def looked(box: Box, run_dir: Path, script_file: str, *, call_s: float) -> tuple[int | None, int] | None:
    """One poll of a started script: its exit status, RESTARTED when its box restarted before it wrote one, or None
    while it runs, and its log's size in bytes; or None when the poll itself failed, whatever the reason, which says
    nothing of the script."""
    answer = run_dir / POLL_FILE
    answer.unlink(missing_ok=True)
    if box.ssh(named(POLL, script_file), timeout_s=call_s, log=answer, max_bytes=ANSWER_BYTES) != 0:
        return None
    text = answer.read_text(encoding="utf-8", errors="replace") if answer.is_file() else ""
    marked = [line.split() for line in text.splitlines() if line.startswith(f"{POLL_MARK} ")]
    match marked[-1][1:] if marked else []:
        case [status, size] if size.isdigit() and status == RUNNING:
            return None, int(size)
        case [status, size] if size.isdigit() and status.isdigit():
            return int(status), int(size)
        case [status, size] if size.isdigit() and status == RESTARTED_WORD:
            say(f"the box restarted while {script_file} ran, which ended it before it wrote a status")
            return RESTARTED, int(size)
        case _:
            return None


def awaited(box: Box, run_dir: Path, script_file: str, left_s: Callable[[], float], pacing: Pacing = PACING) -> int:
    """Poll the started script until it writes its status, which this returns, or until `left_s()` runs out, which
    returns 124, or the box's stop is set (`Box.stop`), which returns CANCELLED at once and says nothing. A failed poll
    is asked again after the pacing's backoff, reported once per run of failures, and ends the wait only when the box's
    provider then shows it stopped (`Box.provider_stopped`), which returns 124 too, since the script's status stays
    unread."""
    failed = polls = 0
    if box.pause(min(pacing.first_poll_s, max(left_s(), 0.0))):
        return CANCELLED
    while (remaining := left_s()) > 0:
        seen = looked(box, run_dir, script_file, call_s=min(pacing.call_s, remaining))
        if seen is None:
            failed += 1
            if failed == 1:
                say(f"a poll of {script_file} failed; asking again until the rental's deadline")
            if box.provider_stopped():
                return PAST_DEADLINE
            wait = pacing.backoff_s(failed)
        else:
            if failed:
                say(f"the box answers again after {failed} failed polls")
            failed = 0
            status, _ = seen
            if status is not None:
                return status
            polls += 1
            wait = pacing.poll_wait_s(polls)
        if box.pause(min(wait, max(left_s(), 0.0))):
            return CANCELLED
    say(f"the rental's deadline passed while {script_file} ran")
    return PAST_DEADLINE


def finished(box: Box, run_dir: Path, script_file: str, left_s: Callable[[], float], pacing: Pacing, log: Path) -> int:
    """`awaited`, then the script's log copied back to `log`, which a failed copy leaves on the box with a line
    saying so."""
    status = awaited(box, run_dir, script_file, left_s, pacing)
    if status != PAST_DEADLINE and not copied_log(box, run_dir, script_file, log, call_s=pacing.call_s):
        say(f"the box's log of {script_file} stays on the box: no whole copy came back")
    return status
