"""The run folder `up` and `reproduce` write and `down` reads: one folder a run under the command's own folder in the
user's data folder, `$XDG_DATA_HOME` when it's set and `~/.local/share` otherwise, so `down` finds every run with no
index.

A run folder holds placement's folder (PLACE: the seed, the ownership log and the steps' records), the ring run's
folder (RING: `ring.json` and the records each box's teardown copies home under `results/<role>/`), each box's minute
pulls (PULLS, by role, and a `reproduce` part's on the tail in that part's folder in RING), the lost marks (LOST_FILE),
the holder record (HOLDER_FILE), `down`'s own record (DOWN_FILE) and its log, and the lock (LOCK_FILE) the command that
changes the run holds for as long as it does. The ownership log, not a process, says whether a run is live: a run whose
laptop crashed still holds its boxes. A box marked lost has a copy window (`Windows`) that runs on its clock's
monotonic reading, from the mark when the command makes it and from its first read of another command's mark.

A process is named by its pid, the kernel's id of the boot it runs in and its start as that kernel keeps it, counted
from the start of the boot on a clock no setting of the wall clock moves, so a pid the system has since given another
process, in this boot or a later one, is never signalled as the run's, and a clock set between the record and the
check (a laptop's clock set on waking) changes neither read.
"""

import ctypes
import fcntl
import os
import sys
import time
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import IO, Final, Literal, NamedTuple

import msgspec

from pluralis.cli import stops
from pluralis.cli.deadline import NS_PER_S, Clock
from pluralis.cli.durable import replaced
from pluralis.cli.names import command
from pluralis.cli.part_pull import SO_FAR
from pluralis.cli.placement import records
from pluralis.cli.placement.records import Sighting
from pluralis.cli.provider import BoxId
from pluralis.cli.provision import LOCK_FILE
from pluralis.cli.ring_cut import TAIL
from pluralis.cli.ring_part import RECORDS
from pluralis.cli.ring_teardown import settled

PLACE, RING, PULLS = "place", "ring", "pulls"
LOST_FILE, HOLDER_FILE, DOWN_FILE, DOWN_LOG = "lost.jsonl", "holder.json", "down.json", "down.log"
# units: seconds between two looks for a lock another process holds
LOCK_POLL_S: Final = 0.2
# why: the kernel's id of the boot a process runs in, which no setting of the clock changes: Linux keeps it in procfs,
# and macOS in the kern.bootsessionuuid sysctl, a UUID's 36 characters and a NUL within BOOT_ID_BYTES
BOOT_ID_FILE: Final = Path("/proc/sys/kernel/random/boot_id")
BOOT_ID_BYTES: Final = 64
# why: where each kernel keeps a process's start, counted from the start of its boot: Linux in clock ticks, the 22nd
# field of /proc/PID/stat and so the 20th after the command's closing parenthesis, and macOS in Mach time units, in
# libproc's rusage_info_v0 (flavor RUSAGE_INFO_V0), which mach_timebase_info turns into nanoseconds
STAT_START: Final = 19
RUSAGE_INFO_V0: Final = 0


def root() -> Path:
    """The folder that holds every run's folder."""
    data = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(data) / command() / "runs"


def folders() -> list[Path]:
    """Every run's folder, by name."""
    return sorted(path for path in root().iterdir() if path.is_dir()) if root().is_dir() else []


def kept_words(words: Sequence[str], run: Path) -> tuple[str, ...]:
    """A command's `words` as the run's record keeps them, naming no path of the machine that ran it: each absolute
    path, alone or as an option's `=` value, relative to the run's folder `run` when inside it, else by its name."""
    kept: list[str] = []
    for word in words:
        option, equals, value = word.partition("=") if word.startswith("--") else ("", "", word)
        path = Path(value)
        if path.is_absolute():
            value = path.relative_to(run).as_posix() if path.is_relative_to(run) else path.name
        kept.append(f"{option}{equals}{value}")
    return tuple(kept)


def kept_text(text: str, run: Path) -> str:
    """A reason as the run's record keeps it, naming no path of the machine that ran it: each path under the run's
    folder `run`, as given or resolved, relative to it, as an error that read the run's records names one."""
    # why: the longer form first, since one may hold the other, as macOS's /private/var/x holds /var/x
    for folder in sorted({f"{run}/", f"{run.resolve()}/"}, key=len, reverse=True):
        text = text.replace(folder, "")
    return text


def held(run: Path) -> dict[BoxId, Sighting]:
    """Every box the run's ownership log holds, by id with its last sighting: each one no destroy has proven gone."""
    last = {line.instance: line for line in records.lines(run / PLACE, records.OWNED, Sighting)}
    return {instance: line for instance, line in last.items() if line.event != "gone"}


def gone_utc(run: Path) -> dict[BoxId, str]:
    """When a destroy proved each of the run's gone boxes gone, by id."""
    lines = records.lines(run / PLACE, records.OWNED, Sighting)
    return {line.instance: line.utc for line in lines if line.event == "gone"}


def live(run: Path) -> bool:
    """Whether the run still holds a box, whatever its command is doing."""
    return bool(held(run))


@cache
def boot_id() -> str | None:
    """The kernel's id of the boot this process runs in, or None on a system whose id this module doesn't read."""
    if BOOT_ID_FILE.is_file():
        return BOOT_ID_FILE.read_text(encoding="ascii").strip() or None
    if sys.platform != "darwin":
        return None
    size = ctypes.c_size_t(BOOT_ID_BYTES)
    found = ctypes.create_string_buffer(BOOT_ID_BYTES)
    read = ctypes.CDLL(None).sysctlbyname(b"kern.bootsessionuuid", found, ctypes.byref(size), None, ctypes.c_size_t(0))
    return (found.value.decode("ascii") or None) if read == 0 else None


class _Usage(ctypes.Structure):
    """libproc's rusage_info_v0 as far as the process's start and exit, in Mach time units: a 16-byte UUID and eight
    64-bit counters come before them."""

    _fields_ = (("before", ctypes.c_uint8 * 80), ("start", ctypes.c_uint64), ("exit", ctypes.c_uint64))
    start: int


class _Timebase(ctypes.Structure):
    """mach_timebase_info's ratio of nanoseconds to Mach time units."""

    _fields_ = (("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32))
    numer: int
    denom: int


@cache
def _timebase() -> tuple[int, int]:
    """Nanoseconds per Mach time unit on this Mac, as a numerator and a denominator."""
    base = _Timebase()
    ctypes.CDLL(None).mach_timebase_info(ctypes.byref(base))
    return base.numer, base.denom


def _start_ns(pid: int) -> int | None:
    """When the process `pid` started, in nanoseconds from the start of its boot on the kernel's own clock, which no
    setting of the wall clock moves; None when no such process runs, this user can't read it, or on a system other
    than Linux and macOS."""
    if sys.platform == "darwin":
        usage = _Usage()
        if ctypes.CDLL(None).proc_pid_rusage(pid, RUSAGE_INFO_V0, ctypes.byref(usage)) != 0:
            return None
        numer, denom = _timebase()
        return usage.start * numer // denom
    if sys.platform != "linux":
        return None
    try:  # boundary: procfs; a process that has ended, ends while it's read, or that this user can't read names none
        stat = Path(f"/proc/{pid}/stat").read_bytes()
    except OSError:
        return None
    ticks = int(stat[stat.rindex(b")") + 1 :].split()[STAT_START])
    return ticks * NS_PER_S // os.sysconf("SC_CLK_TCK")


class Started(msgspec.Struct, frozen=True, kw_only=True):
    """A process by its pid, the kernel's id of the boot it runs in (`boot_id`) and its start, in nanoseconds from the
    start of that boot on the kernel's own clock (`since_boot_ns`), which no setting of the wall clock moves."""

    pid: int
    boot_id: str
    since_boot_ns: int


class Holder(msgspec.Struct, frozen=True, kw_only=True):
    """The command that holds a run, None on a system whose processes this module doesn't name, and each process group
    it started in a session of its own (the tunnel, the sleep inhibitor), by its leader."""

    command: Started | None
    groups: list[Started] = []


def started(pid: int) -> Started | None:
    """The process `pid` with its start, or None when no such process runs, this user can't read it, or this system's
    boot or its processes' starts aren't read here."""
    boot, start = boot_id(), _start_ns(pid)
    return None if boot is None or start is None else Started(pid=pid, boot_id=boot, since_boot_ns=start)


def same(recorded: Started, now: Started) -> bool:
    """Whether `now` is the process `recorded` names: the same pid, started at the same moment of the same boot, the
    boot named by the kernel's id. Each start is the kernel's own count from the start of its boot, which no clock set
    after it moves, and a process that took the pid since started later in that boot or in another boot, so only the
    recorded process matches."""
    return now == recorded


def signalled(process: Started, number: int, *, group: bool = False) -> bool:
    """Send signal `number` to `process`, or with `group` to the process group it leads, once the pid's process is
    the one the record names (`same`); whether it was sent. The signal goes out right after that check; a process that
    ends between the two gets none, which counts as stopped."""
    now = started(process.pid)
    if now is None or not same(process, now):
        return False
    try:  # boundary: the process table; a process that ends between its check and its signal is already stopped
        if group:
            os.killpg(process.pid, number)
        else:
            os.kill(process.pid, number)
    except ProcessLookupError:
        return False
    return True


def write_holder(run: Path, groups: Sequence[int] = ()) -> None:
    """Record this process as the run's holder, with the process groups it started by their leaders' pids, whole and
    on the disk itself. `up` and `reproduce` write it before their first rent and again with each new group."""
    holder = Holder(
        command=started(os.getpid()), groups=[process for pid in groups if (process := started(pid)) is not None]
    )
    replaced(run / HOLDER_FILE, msgspec.json.encode(holder).decode() + "\n")


def holder(run: Path) -> Holder | None:
    """The run's holder record, or None when no command wrote one."""
    path = run / HOLDER_FILE
    return msgspec.json.decode(path.read_bytes(), type=Holder) if path.is_file() else None


def _taken(handle: IO[str]) -> bool:
    """Whether this process now holds the lock on `handle`; False while another process holds it."""
    try:  # boundary: another command holds the run, which the caller waits out or names
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


@contextmanager
def locked(run: Path, *, wait_s: float) -> Generator[bool]:
    """The run's lock held for the block, True, or False when another process held it for all of `wait_s`. The lock
    is the kernel's on an open file, as `provision.held`'s is, so it ends with the process that held it, however that
    process ends."""
    with (run / LOCK_FILE).open("a", encoding="utf-8") as handle:
        end = time.monotonic() + wait_s
        while not (taken := _taken(handle)) and time.monotonic() < end:
            stops.pause(min(LOCK_POLL_S, max(end - time.monotonic(), 0.0)))
        yield taken


class LostMark(msgspec.Struct, frozen=True, kw_only=True):
    """A box of the run's ring that stopped answering (`lost`), or whose copies were given up once its window ended
    (`given_up`), by its role, when that was and why."""

    role: str
    utc: str
    why: str
    event: Literal["lost", "given_up"] = "lost"


def first_lost(run: Path) -> dict[str, datetime]:
    """When each role was first marked lost."""
    first: dict[str, datetime] = {}
    for mark in records.lines(run, LOST_FILE, LostMark):
        if mark.event == "lost":
            first.setdefault(mark.role, datetime.fromisoformat(mark.utc))
    return first


def given_up(run: Path) -> set[str]:
    """The roles whose copies were given up, whichever command gave them up."""
    return {mark.role for mark in records.lines(run, LOST_FILE, LostMark) if mark.event == "given_up"}


class Windows:
    """The copy window of each box of `run` marked lost, as an end on `clock`'s monotonic reading, so a wall clock
    set while a command waits neither stretches a window nor cuts one short. A mark this process makes (`mark`) ends
    `lost_copy_s` after it is made. Another command's mark, made before this process started, ends when this process
    first reads it: `lost_copy_s` after that read, less the time since the mark by the wall clock, at least none and at
    most the whole window; one already over then is judged only after a pass of this process has asked its box for its
    records. A box whose own call got no answer gets a window in this process alone (`opened`), with no mark. The first
    pass at or after a window's end judges the box (`give_up`), and no pass waits on it after that (`closed`). A box
    is given up only once two looks have got no answer, the one that marked it lost and one at its window's end, since
    a single look may drop."""

    def __init__(self, run: Path, lost_copy_s: float, clock: Clock) -> None:
        self.run, self.lost_copy_s, self.clock = run, lost_copy_s, clock
        self.ends: dict[str, float] = {}
        self.closed: set[str] = set()

    def _now_s(self) -> float:
        """The monotonic reading, in seconds."""
        return self.clock.monotonic_ns() / NS_PER_S

    def mark(self, role: str, why: str) -> None:
        """Mark the box of `role` lost now, on the disk itself, stamped by the clock's wall reading; its window ends
        `lost_copy_s` from that same moment on the monotonic clock, since a role's first mark starts the clock of its
        copies."""
        wall, now = self.clock.wall(), self._now_s()
        records.append(self.run, LOST_FILE, [LostMark(role=role, utc=wall.isoformat(), why=why)])
        self.ends.setdefault(role, now + self.lost_copy_s)

    def opened(self, role: str, why: str, *, lost: bool) -> datetime | None:
        """Give the box of `role` its copy window from now unless it has one: marked lost on the disk itself when
        `lost` (`mark`), and otherwise, for a box whose own call got no answer, in this process alone, so no command
        gives the box up on that call. The wall time the window ends when this opened it, else None."""
        known = role in self.ends
        if lost:
            self.mark(role, why)
        self.ends.setdefault(role, self._now_s() + self.lost_copy_s)
        return None if known else self.clock.wall() + timedelta(seconds=self.ends[role] - self._now_s())

    def _read(self) -> dict[str, float]:
        """When each marked role's window ends, in monotonic seconds."""
        wall, now = self.clock.wall(), self._now_s()
        for role, at in first_lost(self.run).items():
            since_s = min(max((wall - at).total_seconds(), 0.0), self.lost_copy_s)
            self.ends.setdefault(role, now + self.lost_copy_s - since_s)
        return self.ends

    def give_up(
        self, boxes: Mapping[str, BoxId | None], quiet: Callable[[Collection[str]], Collection[str]]
    ) -> set[str]:
        """The roles of `boxes`, the ring's instances by role, whose window has ended and which the teardown releases
        unreached: each whose box the run's ownership log no longer holds (`held`) or whose copies are settled, and
        each marked lost whose copies the run still owes then (no copy home, no proof it holds none) and whose box
        still doesn't answer, which `quiet` names among the roles it's given, read now. A box that answers then, whose
        owner can't be read, or on a cloud whose rules failed to admit this machine (`down.unanswered`) isn't given up,
        nor is one whose window its own call opened, with no mark (`opened`), since one look may drop: the teardown
        copies its records or keeps it. The copies of each ended role the log still holds are read as
        the disk holds them (`ring_teardown.settled`), whether or not a command gave them up before, so the results
        folder's entry that settles them, and a proven copy a crash left in its attempt's folder, are on the disk
        itself before the teardown destroys the box. Each given up while its copies are owed is recorded on the disk
        as given up the first time, before any command destroys its box, so the run's record names its minute pulls
        as where its records end whichever command gave them up. The ownership log and the copies are both read from
        the run folder here, while the caller holds placement's lock, which every command that records a box gone
        takes, so a box the run no longer holds, or whose records came home or were proven absent, is never given up,
        by this command or a later one. Once a role's window has ended the log of lost marks is on the disk itself,
        every line in it, before this returns, since a command that died before flushing may have left a line the
        teardown's destroy rests on, and the role is closed, so no later pass of this command waits on it. A role
        this process first reads here, whose copies are owed, is left to the teardown of this pass and judged by the
        next."""
        known = set(self.ends)
        ends = self._read()
        now = self._now_s()
        ended = {role for role in boxes if role in ends and now >= ends[role]}
        still = held(self.run)
        owed = {role for role in ended if boxes[role] in still and not settled(self.run / RING, role)}
        # why: one look may drop, so a box is given up only once two looks have got no answer, the one that marked it
        # lost and this one: a mark first read here, its window over, waits for this pass's teardown to ask its box for
        # its records, and a window a box's own call opened, with no mark, is never judged by a look, so the teardown
        # copies its records or keeps it
        ended, owed = ended - (owed - known), owed & known
        lost = set(quiet(owed.intersection(first_lost(self.run))))
        why = f"no copy came home within {self.lost_copy_s:.0f} s of its first mark"
        utc = self.clock.wall().isoformat()
        marks = [LostMark(role=role, utc=utc, why=why, event="given_up") for role in sorted(lost - given_up(self.run))]
        if ended:
            records.append(self.run, LOST_FILE, marks)
        self.closed |= ended
        return ended - (owed - lost)

    def wait_s(self, kept: Collection[str], retry_s: float) -> float | None:
        """Seconds until the next pass, at most `retry_s`, while a kept box is lost and its window hadn't ended by the
        last pass (`give_up`); None when none is."""
        waiting = [end for role, end in self._read().items() if role in kept and role not in self.closed]
        return max(0.0, min(retry_s, min(waiting) - self._now_s())) if waiting else None


class Pulled(NamedTuple):
    """A box's newest minute pull: when it came home, and the folder it came home into."""

    utc: datetime
    folder: Path


def last_pull(run: Path, role: str) -> Pulled | None:
    """The box's newest pull: the latest change of any file in a folder its pulls come home to, its role's in PULLS
    (`part_pull`), and for the tail each part's in RING, where `reproduce` pulls the running part's records from the
    tail each minute (SO_FAR) and whole at its end (RECORDS, `ring_part.brought_home`); None when none came home."""
    parts = run / RING / "parts"
    tails = sorted([*parts.glob(f"*/{SO_FAR}"), *parts.glob(f"*/{RECORDS}")]) if role == TAIL else []
    folders = [run / PULLS / role, *tails]
    times = [(path.stat().st_mtime, folder) for folder in folders for path in folder.rglob("*") if path.is_file()]
    if not times:
        return None
    mtime, folder = max(times)
    return Pulled(utc=datetime.fromtimestamp(mtime, UTC), folder=folder)
