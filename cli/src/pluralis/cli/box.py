"""The rented box over ssh as root, with the rental's own key and known-hosts file in the run's folder, reading no ssh
configuration file, so nothing of this machine reaches it that the call doesn't name, whatever the operator's ssh
configuration says. Every ssh and scp call runs through one pump (`_call`), which holds it to one wait, its time, the
rental's deadline and the box's stop, and keeps what the box sends to a bound; a copy whose size the box decides is
held by its progress and the room this machine gives it too, and an act that changes the box reads the box's owner
first (`Box.refusal`). A send writes the same bytes to the same name whenever it is asked, so a failed one is
asked again, a few tries within its bound, and each failed try is said with scp's own words on why, as a failed copy
home is (`Box.fetch`). A step whose call may fail for a moment, as the operator's network dropping fails one, asks it
again `Box.backoff_s` apart within the step's own wait (`Box.tried`), so only a failure that outlasts that wait fails
the step. After a call that never reached a box or never came back, the box's rules admit this machine's address where
it has moved, within what is left of the call's wait (`Box.readmit`).
`pluralis.testing.gpu_run` is the command that rents it.
"""

import math
import os
import select
import selectors
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
from itertools import chain
from pathlib import Path
from typing import IO, Final, cast

from pluralis.cli.deadline import Deadline, Wait
from pluralis.cli.lines import say
from pluralis.cli.stops import held

KEY_FILE: Final = "id_ed25519"
# units: seconds. A copy to or from the box still running past COPY_TIMEOUT_S has hung
COPY_TIMEOUT_S: Final = 600.0
# units: seconds. A copy whose size the box decides has stopped once no byte of it arrives for COPY_STALL_S, the rule
# of rsync's --timeout
COPY_STALL_S: Final = 600.0
# units: seconds. Such a copy is looked at every COPY_POLL_S, the longest sleep between the looks of CPython's own
# Popen.wait
COPY_POLL_S: Final = 0.05
# units: tries and seconds. A send that fails is asked again, SEND_TRIES tries in all, the first wait SEND_WAIT_S and
# each next one twice the last. The fault it answers is a connection lost on one try and not on the next: tries that
# each fail one time in five, independently, all fail about 0.8% of the time. The waits stay short, since an outage
# outlasts any few tries and the caller's bound decides how long a send may take
SEND_TRIES: Final = 3
SEND_WAIT_S: Final = 0.25
# units: seconds. A step asks a failed call or owner read again RETRY_S later, doubled for each failure in a row up to
# RETRY_CAP_S (`paced`), as a detached script's failed polls are asked again (`detached.Pacing`)
RETRY_S: Final = 5.0
RETRY_CAP_S: Final = 60.0
# why: the last lines of a failed scp's stderr, ssh's own error and then scp's, which name why it failed
SCP_WORDS_LINES: Final = 3
# units: bytes and characters. A failed try's words come from the last SCP_WORDS_BYTES of its output and are said in
# at most SCP_WORDS_CHARS, since the box's side writes to that stderr too and may write anything
SCP_WORDS_BYTES: Final = 4096
SCP_WORDS_CHARS: Final = 300
# why: scp's own errors and ssh's fatal ones on stderr, never its banner or informational lines; scp's -q would hide
# ssh's errors too, so a send's or a copy's failure would say only "lost connection"
SCP_LOG_LEVEL: Final = ("-o", "LogLevel=ERROR")
# units: seconds. An ssh call gets SSH_SLACK_S beyond the wait it carries
SSH_SLACK_S: Final = 60.0
# why: `-F /dev/null` reads no configuration file, neither the operator's ~/.ssh/config nor the system's ssh_config,
# so none of their SendEnv or SetEnv variables, IdentityFile or CertificateFile keys, ProxyCommand, LocalCommand or
# shared connection reaches a box, and each setting a call needs is here or in the call. The forwardings stay off on
# the command line too, so no later -F or changed default turns one on; and no global known-hosts file is read, so the
# run's own file alone vouches for a box's host key
SSH_OPTIONS: Final = (
    "-F",
    os.devnull,
    "-o",
    "BatchMode=yes",
    "-o",
    "IdentitiesOnly=yes",
    "-o",
    "ForwardAgent=no",
    "-o",
    "ForwardX11=no",
    "-o",
    "ClearAllForwardings=yes",
    "-o",
    "StrictHostKeyChecking=accept-new",
    "-o",
    f"GlobalKnownHostsFile={os.devnull}",
    "-o",
    "ConnectTimeout=20",
    "-o",
    "ServerAliveInterval=30",
)
# why: the options of the ssh line the operator is given to reach a box by hand, which reads no configuration file,
# offers the rental's key alone and trusts no global known-hosts file, as the calls here do
BY_HAND: Final = f"-F {os.devnull} -o IdentitiesOnly=yes -o GlobalKnownHostsFile={os.devnull}"


# units: seconds. A call whose output has ended is looked at for its exit first EXIT_LOOK_S after, as CPython's own
# Popen.wait first looks
EXIT_LOOK_S: Final = 0.0005
# units: bytes. A call's output is read here at most OUTPUT_READ_BYTES at a time
OUTPUT_READ_BYTES: Final = 1 << 16
# units: bytes. What one call may append to a log here by default: a box's setup log, the largest a call writes, runs
# to tens of KiB, so a box that prints more than this is printing for no step of ours
OUTPUT_BYTES: Final = 16 * 2**20
# why: what a box runs after a call that never reached it, within what is left of that call's wait (`Box.readmit`)
type Readmit = Callable[[Wait], object]


class GaveUp(IntEnum):
    """Why a call ended before ssh or scp did, in statuses neither gives: 124 once its wait ended, by its time, the
    rental's deadline or the box's stop, as every bounded call and a send cut by its one bound give it; and two of our
    own, once more output arrived than it may keep, or, for a copy whose size the box decides, once no byte of it
    arrived for its stall bound or more bytes arrived than the room it was given."""

    LATE = 124
    STALLED = 20
    FULL = 21


# why: an ssh call's statuses when it never reached the box or never came back: ssh's own failure, and a wait's end
UNREAD: Final = frozenset({255, GaveUp.LATE})


def unread(status: int) -> bool:
    """Whether an ssh call's `status` says it never reached the box or never came back (UNREAD), so that asking it
    again may get the box's own answer."""
    return status in UNREAD


class NotOursError(RuntimeError):
    """An act on a box refused before anything reached it: its owner, read at the act, is another's or wasn't shown."""

    def __init__(self, host: str, why: str) -> None:
        shown = "isn't shown as" if isinstance(why, OwnerUnread) else "isn't"
        super().__init__(f"the box at {host} {shown} this run's: {why}")
        self.why = why


class OwnerUnread(str):
    """Why a box's owner read refuses an act when the provider's call failed and showed no record at all, as an API
    failing for a moment or this machine's network dropping fails it, rather than a record that names another owner:
    a box given `unread_s` reads it again first (`Box.refusal`), then the act is refused as for any other reason, and
    a later read may show the box this run's, so a caller may read it again before a later act. msgspec encodes no
    subclass of str, so a record keeps `str()` of one."""

    __slots__ = ()


def never_stopped() -> bool:
    """A box whose provider never stops it under a script, as far as the box's handle can tell."""
    return False


def ours() -> str | None:
    """The owner read of a box no other owner can take under a run, as far as its handle can tell: a one-box run's
    own box, whose rental reads its label itself, or a test's folder."""
    return None


def paced(failed: int, *, first_s: float = RETRY_S, cap_s: float = RETRY_CAP_S) -> float:
    """The pause before a call or owner read that failed `failed` times in a row is asked again: `first_s` doubled once
    per earlier failure, the count of doublings capped first at the few that reach `cap_s`, so no failure count
    overflows it."""
    doublings = max(math.ceil(math.log2(cap_s / first_s)), 0)
    return min(first_s * 2 ** min(failed - 1, doublings), cap_s)


@dataclass(frozen=True, slots=True, kw_only=True)
class Box:
    """The rented box over ssh as root, with the rental's own key and known-hosts file in `run_dir`. Each call runs in
    a session of its own while `own_session`, so an operator's ^C at the terminal reaches only this process, whose
    teardown then ends the call; a process that itself runs on a box, as the ring's driver does, keeps its calls in
    its own process group instead, so the stop of that group ends them with it. A copy whose size the box decides is
    timed on `monotonic`, a monotonic clock in seconds. `provider_stopped` says whether the box's provider shows it
    stopped, as GCP stops a spot box it preempts; a script's poll asks it only after a call that failed
    (`pluralis.cli.detached`), since a stopped box answers none.

    Four rules hold for every call, so no caller can leave one out. A call waits only within its `wait`: until its
    time runs out, by `deadline`, the rental's, when the box has one, and at once once `stop` is set, a call in flight
    included, and none starts after either. What the box sends back is kept here only to a bound (`OUTPUT_BYTES`, or
    the call's own), and a copy off the box, with `room_bytes`, to that much of this machine's disk counted as the
    disk counts it. And an act that changes the box, a script sent or started, a stop or a file written, first reads
    the box's owner through `owner`, at the act (`refusal`), since a box relabelled since an earlier read is
    another owner's; a look, a poll or a copy home reads none, since it changes nothing there. An owner its provider
    couldn't show (`OwnerUnread`) is read again within `unread_s`, 0 by default, before the act refuses it, and a
    failed read or a call a step asks again (`tried`) waits `backoff_s` of the failures in a row first. And a call
    that never reached the box or never came back (`unread`) runs `readmit` within what is left of its wait before it
    returns, so a cloud box's rules, which admit this machine's address alone, admit it where it has moved before the
    step asks again (`pluralis.cli.public_address.Admission`); a box with none runs nothing."""

    host: str
    port: int
    run_dir: Path
    own_session: bool = True
    monotonic: Callable[[], float] = time.monotonic
    provider_stopped: Callable[[], bool] = never_stopped
    deadline: Deadline | None = None
    room_bytes: int | None = None
    stop: threading.Event | None = None
    owner: Callable[[], str | None] = ours
    unread_s: float = 0.0
    backoff_s: Callable[[int], float] = paced
    readmit: Readmit | None = None

    def wait(self, seconds: float) -> Wait:
        """A wait of at most `seconds` from now on this box, ended by its `deadline` when it has one and at once by its
        `stop`."""
        return Wait.of(seconds, deadline=self.deadline, stop=self.stop)

    def bound(self, seconds: float) -> float:
        """At most `seconds`, at most what is left before `deadline` when the box has one, and 0 once the deadline has
        passed or `stop` is set, so no call starts."""
        return self.wait(seconds).left_s()

    @property
    def stopped(self) -> bool:
        """Whether the box's `stop` is set."""
        return self.stop is not None and self.stop.is_set()

    def pause(self, seconds: float) -> bool:
        """Sleep `seconds`, or less when the box's deadline comes first, waking at once at its stop; whether the stop
        is set."""
        self.wait(seconds).pause(seconds)
        return self.stopped

    def refusal(self) -> str | None:
        """Why the box isn't this run's, its owner read now (`owner`), just before an act that changes the box; None
        when it is this run's, and once `stop` is set, since no call reaches the box then and the act's calls end at
        once, so the read is left out. An owner its provider couldn't show (`OwnerUnread`) is read again within one
        wait of `unread_s`, `backoff_s` of the reads failed in a row apart, which the box's deadline and stop end as
        they end its calls, so only an owner still unread when that wait ends refuses the act; the first failed read of
        a box that reads again is said in one line."""
        if self.stopped:
            return None
        wait, failed = self.wait(self.unread_s), 0
        while isinstance(why := self.owner(), OwnerUnread):
            failed += 1
            if failed == 1 and (left_s := wait.left_s()) > 0:
                box = f"{self.host}:{self.port}"
                say(f"failed: a read of the owner of {box} ({why}); reading it again for up to {left_s:.0f} s")
            if wait.pause(self.backoff_s(failed)):
                return None if self.stopped else why
        return why

    def tried[T](self, call: Callable[[], T], wait: Wait, *, what: str, again: Callable[[T], bool] = bool) -> T:
        """`call`, one call on the box within `wait` or a step of such calls, asked again `backoff_s` of the failures
        in a row later while what it returns is one `again` takes, any failure unless it names fewer, and `wait` holds
        more than that pause, which the box's deadline and stop end too. A failure is a call's status but 0, or a
        step's reason, None once it took; each one asked again is said in one line naming `what`. The last call's
        status or reason, so only a failure that outlasts the step's wait reaches the step."""
        failed = 0
        while again(status := call()) and wait.left_s() > (pause := self.backoff_s(failed := failed + 1)):
            why = f"exit {status}" if isinstance(status, int) else status
            say(f"failed: {what} at {self.host}:{self.port} ({why}); trying again in {pause:g} s")
            if wait.pause(pause):
                break
        return status

    def sent(self, local: Path, remote: str, wait: Wait) -> int:
        """`send` of the file `local` to `remote` within `wait`, a send whose every try failed sent again (`tried`):
        the last send's status, 0 once one took."""
        what = f"the send of {local.name}"
        return self.tried(lambda: self.send(local, remote, timeout_s=wait.left_s()), wait, what=what)

    def fetched(self, remote: str, local: Path, wait: Wait, *, what: str) -> int:
        """`fetch` of the box's folder `remote` to `local` within `wait`, a copy that failed short of its room asked
        again (`tried`), what a failed try left at `local` removed first, since scp copies a folder into one that
        exists: the last copy's status, 0 once one took. Any status but 0 and GaveUp.FULL is asked again, since a
        lost link fails scp with 255, or with 1 under scp's legacy protocol, as scp's own errors do."""

        def copied() -> int:
            if local.exists():
                shutil.rmtree(local)
            return self.fetch(remote, local, timeout_s=wait.left_s())

        return self.tried(copied, wait, what=what, again=lambda status: status not in {0, GaveUp.FULL})

    def confirm_ours(self) -> None:
        """The owner read of `refusal` for an act inside a call that can't answer with a reason: `NotOursError` with
        why the read refuses the box, before anything reaches it."""
        if (why := self.refusal()) is not None:
            raise NotOursError(self.host, why)

    def _options(self, port_flag: str) -> list[str]:
        known = self.run_dir / "known_hosts"
        key = self.run_dir / KEY_FILE
        return ["-i", str(key), "-o", f"UserKnownHostsFile={known}", *SSH_OPTIONS, port_flag, str(self.port)]

    def ssh(
        self,
        command: str,
        *,
        timeout_s: float,
        script: str | None = None,
        log: Path | None = None,
        max_bytes: int = OUTPUT_BYTES,
    ) -> int:
        """`command` on the box, with `script` on its stdin and at most `max_bytes` of its output appended to `log`,
        or none kept. It returns the exit status, 255 for ssh's own failure, 124 once its wait ends (`_call`) and
        GaveUp.FULL once it prints more, the call then ended."""
        argv = ["ssh", *self._options("-p"), f"root@{self.host}", command]
        wait = self.wait(timeout_s)
        return _call(argv, wait, box=self, script=script, sink=log, max_bytes=max_bytes)

    def output(self, command: str, *, timeout_s: float, max_bytes: int) -> bytes | int:
        """The standard output of `command` on the box, kept here no further than `max_bytes`: those bytes once it
        exits 0 within its wait; else its exit status, 255 for ssh's own failure, 124 once its wait ends and
        GaveUp.FULL once it prints more, the call then ended."""
        argv = ["ssh", *self._options("-p"), f"root@{self.host}", command]
        kept = bytearray()
        status = _call(argv, self.wait(timeout_s), box=self, sink=kept, max_bytes=max_bytes)
        return bytes(kept) if status == 0 else status

    def fetch(self, remote: str, local: Path, *, timeout_s: float = COPY_TIMEOUT_S) -> int:
        """Copy the box's folder `remote` to `local`, a path not taken yet. It returns scp's exit status, or 124
        once its wait ends, and with the box's `room_bytes` GaveUp.FULL once more than that have arrived, the copy then
        ended and what it wrote left for the caller to remove. A copy that fails is said in one line
        (`_copied_home`)."""
        if self.room_bytes is not None:
            room = self.room_bytes
            return self.fetch_while_arriving(remote, local, timeout_s=timeout_s, stall_s=timeout_s, room_bytes=room)
        argv = ["scp", *SCP_LOG_LEVEL, "-r", *self._options("-P"), f"root@{self.host}:{remote}", str(local)]
        return self._copied_home(argv, remote, self.wait(timeout_s))

    def fetch_while_arriving(
        self, remote: str, local: Path, *, timeout_s: float, stall_s: float, room_bytes: int
    ) -> int:
        """Copy the box's folder `remote`, whose size the box decides, to `local`, a path not taken yet, while it keeps
        arriving. It returns scp's exit status or, timed on `monotonic`, GaveUp.LATE once `timeout_s` pass and at once
        when it is not above 0, GaveUp.STALLED once no byte arrives for `stall_s`, and GaveUp.FULL once what has
        arrived takes more than `room_bytes` of this disk (`_bytes_at`), so a copy that keeps arriving runs at any
        rate until `timeout_s`. A copy that fails is said in one line (`_copied_home`)."""
        argv = ["scp", *SCP_LOG_LEVEL, "-r", *self._options("-P"), f"root@{self.host}:{remote}", str(local)]
        block_bytes = os.statvfs(local.parent).f_frsize
        watch = _CopyWatch(
            path=local,
            timeout_s=timeout_s,
            stall_s=stall_s,
            room_bytes=room_bytes,
            block_bytes=block_bytes,
            clock=self.monotonic,
        )
        return self._copied_home(argv, remote, self.wait(timeout_s), watch)

    def _copied_home(self, argv: list[str], remote: str, wait: Wait, watched: "_CopyWatch | None" = None) -> int:
        """One copy of the box's `remote` here (`_call`) and its status; a copy that fails is said in one line naming
        the box, with its status and the tail of scp's own words (`_last_words`), as a failed send is."""
        words = _Tail(SCP_WORDS_BYTES)
        if (status := _call(argv, wait, box=self, sink=words, watched=watched)) != 0:
            said = _last_words(words.kept) or "nothing on stderr"
            say(f"failed: {remote} didn't come home from {self.host}:{self.port} (scp exit {status}: {said})")
        return status

    def send(self, local: Path, remote: str, *, timeout_s: float = COPY_TIMEOUT_S) -> int:
        """Copy the file `local` to `remote` on the box, every try within one wait of `timeout_s` together on this
        machine's monotonic clock, which the box's deadline and stop end too. A send writes the same bytes to the same
        name, which its caller has the box read only after the send returns, so a failed try is asked again, at most
        SEND_TRIES tries in all, SEND_WAIT_S apart and doubled after each failure. Each failed try is said in one line
        naming the box, with scp's status, the seconds after which the bound cut it or the stop that cut it, and the
        tail of scp's own words (`_last_words`). It returns the last try's exit status, 0 once one took, or 124 once
        the wait ended before a try."""
        argv = ["scp", *SCP_LOG_LEVEL, *self._options("-P"), str(local), f"root@{self.host}:{remote}"]
        wait, wait_s, status = self.wait(timeout_s), SEND_WAIT_S, int(GaveUp.LATE)
        for tried in range(1, SEND_TRIES + 1):
            if (left_s := wait.left_s()) <= 0:
                break
            words = _Tail(SCP_WORDS_BYTES)
            if (status := _call(argv, wait, box=self, sink=words)) == 0:
                break
            again = tried < SEND_TRIES and wait.left_s() > wait_s
            if wait.stopped:
                ended, last = "cut at its caller's stop", "its caller stopped"
            else:
                ended = f"timed out after {left_s:.0f} s" if status == GaveUp.LATE else f"scp exit {status}"
                last = "no tries left" if tried == SEND_TRIES else "no time left in its bound"
            why = f"{ended}: {_last_words(words.kept) or 'nothing on stderr'}"
            after = f"trying again in {wait_s:g} s" if again else last
            box = f"{self.host}:{self.port}"
            say(f"failed: {local.name} didn't reach {box}, try {tried} of {SEND_TRIES} ({why}); {after}")
            if not again:
                break
            wait.pause(wait_s)
            wait_s *= 2
        return status


class _CopyWatch:
    """A copy writing `path` here, looked at once a tick of its call (`verdict`) and timed on `clock`, a monotonic
    clock in seconds: over once `timeout_s` have passed, stopped once no byte of it arrives for `stall_s`, and outgrown
    once what has arrived takes more than `room_bytes` of this disk in blocks of `block_bytes` (`_bytes_at`)."""

    def __init__(
        self,
        *,
        path: Path,
        timeout_s: float,
        stall_s: float,
        room_bytes: int,
        block_bytes: int,
        clock: Callable[[], float],
    ) -> None:
        self._path = path
        self._timeout_s = timeout_s
        self._stall_s = stall_s
        self._room_bytes = room_bytes
        self._block_bytes = block_bytes
        self._clock = clock
        self._started = self._grew_at = clock()
        self._arrived = 0

    def outgrown(self) -> bool:
        """Whether what has arrived takes more than the copy's room."""
        return self._taken() > self._room_bytes

    def verdict(self) -> GaveUp | None:
        """At one look: GaveUp.FULL once what has arrived takes more than the copy's room, GaveUp.LATE once its time
        has passed and GaveUp.STALLED once no byte has arrived for its stall bound, as rsync's --timeout gives a
        transfer up; None while it may go on. A bound on the whole time alone cuts every copy larger than the link
        moves in that time; the stall bound ends only a copy that stopped, and the room only one that would fill this
        machine's disk."""
        now, taken = self._clock(), self._taken()
        if taken > self._room_bytes:
            return GaveUp.FULL
        if now - self._started >= self._timeout_s:
            return GaveUp.LATE
        if taken > self._arrived:
            self._arrived, self._grew_at = taken, now
        elif now - self._grew_at >= self._stall_s:
            return GaveUp.STALLED
        return None

    def _taken(self) -> int:
        return _bytes_at(self._path, block_bytes=self._block_bytes, room_bytes=self._room_bytes)


class _Tail:
    """The last `keep` bytes of a call's output, its stderr with it: a call that prints without end is never cut for
    it, and no more than `keep` bytes and one read of the call's output are held here."""

    def __init__(self, keep: int) -> None:
        self._keep = keep
        self.kept = bytearray()

    def extend(self, chunk: bytes) -> None:
        """`chunk` appended, then all but the last `keep` bytes dropped."""
        self.kept += chunk
        del self.kept[: max(len(self.kept) - self._keep, 0)]


def _last_words(tail: bytes | bytearray) -> str:
    """The last SCP_WORDS_LINES lines that are not blank in `tail`, a failed try's last SCP_WORDS_BYTES (`_Tail`), on
    one line, each character a terminal would act on replaced by `?` and only the last SCP_WORDS_CHARS kept, since the
    last lines name the cause; empty when there are none."""
    lines = [line.strip() for line in tail.decode("utf-8", errors="replace").splitlines() if line.strip()]
    words = " | ".join(lines[-SCP_WORDS_LINES:])
    return "".join(char if char.isprintable() else "?" for char in words)[-SCP_WORDS_CHARS:]


def _call(
    argv: list[str],
    wait: Wait,
    *,
    box: Box,
    script: str | None = None,
    sink: Path | bytearray | _Tail | None = None,
    max_bytes: int = OUTPUT_BYTES,
    watched: _CopyWatch | None = None,
) -> int:
    """One ssh or scp call to a box, as every call to one runs, and the one way what a box sends reaches this
    machine. `script` goes on its stdin, or nothing; its output is appended as it arrives to `sink`, its stderr with
    it when `sink` is a log or a tail, its standard output alone when `sink` is a buffer, or none of it is kept. A log
    or a buffer keeps no more than `max_bytes`, the call ended with GaveUp.FULL at the first byte past that, since the
    box decides how much it sends, so a log or buffer a call fills is read whole within its bound; a tail keeps only
    its last bytes (`_Tail`), so it never ends the call. The call ends with 124 once `wait`
    does, by its end or at once by its stop, looked at every COPY_POLL_S while it runs, so neither the rental's
    deadline nor an interrupt waits on a call in flight; and, for the copy `watched` names, with the GaveUp status of
    a look that ends it (`_CopyWatch.verdict`), and GaveUp.FULL for one that ended past its room. It runs in a session
    of its own with the box's `own_session`, so an operator's ^C at the terminal reaches only this process, whose
    teardown then ends the call, and in this process's group otherwise, so a stop of that group ends it too. A call
    that ends short of its own end, by its wait, its bound, an interrupt or any other exception, is killed and reaped
    before this returns or the exception goes on, and an interrupt that arrives while its process starts is held until
    the call can end that process (`held`). A call that never reached the box or never came back (`unread`) runs the
    box's `readmit` once it is reaped, within what is left of `wait`. It returns the call's exit status, or 124 at
    once, starting nothing, when its wait has ended."""
    if wait.left_s() <= 0:
        return GaveUp.LATE
    log = sink if isinstance(sink, Path) else None
    stdin = subprocess.PIPE if script is not None else subprocess.DEVNULL
    stdout = subprocess.PIPE if sink is not None else subprocess.DEVNULL
    stderr = subprocess.STDOUT if isinstance(sink, Path | _Tail) else subprocess.DEVNULL
    with (
        (log or Path(os.devnull)).open("ab", buffering=0) as file,
        held() as release,
        subprocess.Popen(argv, stdin=stdin, stdout=stdout, stderr=stderr, start_new_session=box.own_session) as child,
    ):
        try:  # why: a call that ends short of its own end is killed and reaped however this ends
            release()
            into = sink.extend if isinstance(sink, bytearray | _Tail) else file.write
            bound = None if isinstance(sink, _Tail) else max_bytes
            status = _Pump(child, (script or "").encode(), into, max_bytes=bound).run(wait, watched)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    if unread(status) and box.readmit is not None and wait.left_s() > 0:
        box.readmit(wait)
    return GaveUp.FULL if status == 0 and watched is not None and watched.outgrown() else status


class _Pump:
    """One call's pipes: what is left of the script for its stdin, written as the pipe takes it, and its output handed
    to `into` as it arrives, no more than `max_bytes` of it, or all of it when `max_bytes` is None."""

    def __init__(
        self, child: subprocess.Popen[bytes], script: bytes, into: Callable[[bytes], object], *, max_bytes: int | None
    ) -> None:
        self._child = child
        self._pending = memoryview(script)
        self._into = into
        self._left = max_bytes

    def run(self, wait: Wait, watched: _CopyWatch | None) -> int:
        """The call's pipes served until its output ends, then its exit awaited, `wait` and `watched` looked at before
        every step and at least every COPY_POLL_S: the exit status, or the GaveUp status that ended it (`_call`)."""
        with selectors.DefaultSelector() as selector:
            self._register(selector)
            while selector.get_map():
                if (ended := _ended(wait, watched)) is not None:
                    return ended
                for key, _ in selector.select(min(wait.left_s(), COPY_POLL_S)):
                    if (full := self._served(selector, key)) is not None:
                        return full
        # why: the looks for its exit start short and double up to COPY_POLL_S, as CPython's own Popen.wait does, so a
        # quick call isn't held a whole look past its end
        look_s = EXIT_LOOK_S
        while (status := self._child.poll()) is None:
            if (ended := _ended(wait, watched)) is not None:
                return ended
            wait.pause(look_s)
            look_s = min(2 * look_s, COPY_POLL_S)
        return status

    def _register(self, selector: selectors.BaseSelector) -> None:
        stdin, stdout = self._child.stdin, self._child.stdout
        if stdout is not None:
            selector.register(stdout, selectors.EVENT_READ)
        if stdin is not None and self._pending:
            selector.register(stdin, selectors.EVENT_WRITE)
        elif stdin is not None:
            stdin.close()

    def _served(self, selector: selectors.BaseSelector, key: selectors.SelectorKey) -> int | None:
        """One ready pipe served: the next piece of the script written, or the next piece of output handed on, a pipe
        that ended taken off the selector; GaveUp.FULL once the output passes its bound, else None."""
        if (stdin := self._child.stdin) is not None and key.fileobj is stdin:
            self._pending = self._pending[_written(stdin, self._pending) :]
            if not self._pending:
                selector.unregister(stdin)
                stdin.close()
            return None
        if not (chunk := os.read(key.fd, OUTPUT_READ_BYTES)):
            selector.unregister(key.fileobj)
            return None
        if self._left is None:
            self._into(chunk)
            return None
        self._into(chunk[: max(self._left, 0)])
        self._left -= len(chunk)
        return GaveUp.FULL if self._left < 0 else None


def _ended(wait: Wait, watched: _CopyWatch | None) -> int | None:
    """The status that ends a call at this look, its wait's or its copy's, or None while it goes on."""
    if wait.left_s() <= 0:
        return GaveUp.LATE
    return None if watched is None else watched.verdict()


def _written(stdin: IO[bytes], pending: memoryview) -> int:
    """The bytes of `pending` one write puts on the call's stdin, at most PIPE_BUF, which a pipe the selector shows
    writable takes whole; all of them once the box's side has closed it, since none of them can reach the box then,
    and the call's exit says why."""
    try:  # boundary: a box that stops reading its stdin closes the pipe, which the call's exit status then explains
        return os.write(stdin.fileno(), pending[: select.PIPE_BUF])
    except BrokenPipeError:
        return len(pending)


def _bytes_at(path: Path, *, block_bytes: int, room_bytes: int) -> int:
    """The most of this disk a copy has taken at `path`, in whole blocks of `block_bytes`: a block for each entry it
    made, the folder itself and each folder, file and link under it, and each one's data in whole blocks, as
    `pack.unpacked_bytes` counts an unpack, so a copy of many empty files or folders counts as one of large files
    does; counted until it passes `room_bytes`, so a copy of more entries than the room holds is walked no further; 0
    before the copy makes it."""
    if not os.path.lexists(path):
        return 0
    under = path.walk() if path.is_dir() and not path.is_symlink() else ()
    taken = 0
    for entry in chain([path], (folder / name for folder, folders, names in under for name in (*folders, *names))):
        taken += block_bytes * (1 + -(-entry.lstat().st_size // block_bytes))
        if taken > room_bytes:
            break
    return taken


def ssh_address(fields: dict[str, object]) -> tuple[str, int] | None:
    """The box's ssh address is its public address and the host port the provider maps to its port 22 for the direct
    connection. Otherwise it is the provider's ssh proxy, or None while neither is listed."""
    public, proxy, proxy_port = fields.get("public_ipaddr"), fields.get("ssh_host"), fields.get("ssh_port")
    direct = _direct_ssh_port(fields)
    if isinstance(public, str) and public.strip() and direct is not None:
        return public.strip(), direct
    if isinstance(proxy, str) and proxy and isinstance(proxy_port, int):
        return proxy, proxy_port
    return None


def _direct_ssh_port(fields: dict[str, object]) -> int | None:
    """The host port the provider maps to the box's port 22 for a direct connection, when it lists one."""
    ports = fields.get("ports")
    if not isinstance(ports, dict):
        return None
    binds = cast("dict[str, object]", ports).get("22/tcp")
    if not isinstance(binds, list) or not binds or not isinstance(binds[0], dict):
        return None
    host_port = cast("dict[str, object]", binds[0]).get("HostPort")
    return int(host_port) if isinstance(host_port, str) and host_port.isdigit() else None
