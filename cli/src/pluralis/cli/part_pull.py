"""A running part's records on the tail pulled home every minute, so a tail lost mid-part, a GCP spot box preempted
with its disk among them, loses at most a minute of them. A part's records come home whole only once it ends
(`ring_part.brought_home`); meanwhile `pulls` runs beside the poll of its script and, each tick, has the tail pack
only the files whose size or modification time changed since the last pull that came home, each at most the end
pull's copy cap, then copies that pack into the part's folder, proves it by its SHA-256 as the end pull's copy is
proven (`rental.copy_problems`) and merges it into SO_FAR there. The part's folder, its records on the tail and the cap
are the end pull's; the end pull still writes the part's `records` archive, which supersedes SO_FAR once it lands.

This is rsync's model of a transfer, files whose size and modification time changed sent whole, over the copy path
every other record of a box comes home by (an archive packed by the box's own python3, scp, a SHA-256 manifest), so a
box needs nothing a ring's setup doesn't already give it. A file still being written comes as the bytes it held when
the pack read it, a line cut short included, and whole at a later pull. Its stamps are kept here and sent with each
pull, so the tail holds no state a lost copy could leave wrong.

A caller that prices the pulls or acts on what they leave behind gives them a `Tally`: each copy's bytes as they
landed here, the compressed archive, its stamps, the list of files left on the tail and the manifest, whether or not
the copy then proved whole; and the files the tail's last proven pull held past the cap, which the pack names
(OVER) where it would otherwise leave them out unsaid.
"""

import base64
import contextlib
import tarfile
import tempfile
import threading
import time
import zlib
from collections.abc import Generator, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Final

import msgspec

from pluralis.cli.box import Box
from pluralis.cli.deadline import Deadline
from pluralis.cli.detached import filled
from pluralis.cli.durable import flushed, made, replaced
from pluralis.cli.lines import say
from pluralis.cli.rental import MANIFEST, copy_problems
from pluralis.cli.ring_setup import ARCHIVE, NO_RECORDS, OUT
from pluralis.cli.stops import Threads

# why: each part's pull on the tail, apart from the records the teardown packs and from the end pull's export; in the
# part's folder here, its records as the last pull brought them, and the stamp of each file in it, its size in bytes
# and modification time in ns on the tail; and the stamps' name in a pull
PULLS: Final = "ring/pull-parts"
SO_FAR, SO_FAR_STAMPS = "records-so-far", "records-so-far.json"
STAMPS: Final = "stamps.json"
# why: a pull's list of the files it left on the tail for holding more than the cap, each name with its size in bytes
OVER: Final = "over.json"
# why: the pack runs beside the part's serving on the tail, so it yields the box's CPU to it
PULL_COMMAND: Final = "nice -n 19 python3 -"
# why: the pack's exit when no file changed since the last pull that came home, so nothing is copied
UNCHANGED: Final = 4
# why: the tail's half of a pull, run by the python3 placement's host check made sure of: every file of the part's
# records at most @CAP@ bytes whose stamp differs from the one @HAD@, the base64 of SO_FAR_STAMPS, gives it, each read
# whole before it is packed, so a file being written arrives as the prefix it held and one cut shorter than its stamp
# waits for the next pull, in one archive beside the stamps of every such file, OVER naming each file past @CAP@ with
# its size, and a manifest of the three's SHA-256 that `rental.copy_problems` reads; exit NO_RECORDS when the part has
# written none yet and UNCHANGED when every stamp is the one @HAD@ gives and no file is past @CAP@. gzip's level 1
# packs a MB in a few ms of the box's CPU, which the part's serving shares. @NAME@ is the part's name
PULL_SCRIPT: Final = f"""import base64, hashlib, io, json, os, sys, tarfile
from pathlib import Path
home = Path.home()
part = home / "{OUT}" / "@NAME@"
if not part.is_dir():
    sys.exit({NO_RECORDS})
had = json.loads(base64.b64decode("@HAD@"))
pull = home / "{PULLS}" / "@NAME@"
pull.mkdir(parents=True, exist_ok=True)
stamps, over = {{}}, {{}}
with tarfile.open(pull / "{ARCHIVE}", "w:gz", compresslevel=1) as archive:
    for path in sorted(p for p in part.rglob("*") if p.is_file() and not p.is_symlink()):
        name = str(path.relative_to(part))
        try:
            file = path.open("rb")
        except FileNotFoundError:
            continue
        with file:
            seen = os.fstat(file.fileno())
            stamp = [seen.st_size, seen.st_mtime_ns]
            if seen.st_size > @CAP@:
                over[name] = seen.st_size
                continue
            if had.get(name) != stamp:
                data = file.read(seen.st_size)
                if len(data) < seen.st_size:
                    continue
                info = tarfile.TarInfo(name)
                info.size, info.mtime = len(data), seen.st_mtime
                archive.addfile(info, io.BytesIO(data))
        stamps[name] = stamp
if stamps == had and not over:
    sys.exit({UNCHANGED})
(pull / "{STAMPS}").write_text(json.dumps(stamps))
(pull / "{OVER}").write_text(json.dumps(over))
sums = [hashlib.sha256((pull / n).read_bytes()).hexdigest() + "  " + n for n in ("{ARCHIVE}", "{STAMPS}", "{OVER}")]
(pull / "{MANIFEST}").write_text("".join(line + chr(10) for line in sums))
"""


@dataclass(frozen=True, slots=True, kw_only=True)
class Pulling:
    """How a running part's records come home: a pull each `every_s` seconds from the start of its poll, a tick a pull
    outlasts skipped, so a lost tail loses at most `every_s` of them and a failed pull is asked again a tick later,
    never sooner; each pull's pack and copy each bounded by `call_s` seconds; and at most `room_bytes` of files in one
    pull."""

    every_s: float = 60.0
    # why: a pull carries a minute's new records, a few MB for a 430-prompt part, so a call still going two ticks
    # later has hung
    call_s: float = 120.0
    # units: bytes. A pull is refused before it is unpacked here when its files, whose sizes the tail decides, hold
    # more than this, so no pull fills this machine's disk; a part's records are a few MB to tens of MB
    room_bytes: int = 4 * 2**30

    def __post_init__(self) -> None:
        """Refuse an interval, a bound or a room that isn't above 0, which would pull back to back or refuse every
        pull."""
        if min(self.every_s, self.call_s, self.room_bytes) <= 0:
            reason = f"a pull's interval, call bound and room must be above 0, not {self}"
            raise ValueError(reason)


PULLING: Final = Pulling()


@dataclass(slots=True, kw_only=True)
class Tally:
    """What a part's pulls moved and found, written by the pulls' one thread and read by the part's: the bytes every
    copy landed here, as the tail sent them, the files the tail's last proven pull left there for holding more than
    the cap, each name with its size in bytes, and the pulls in a row that failed, none once one comes home."""

    copied_bytes: int = 0
    over: Mapping[str, int] = field(default_factory=dict[str, int])
    failed: int = 0


def landed_bytes(copy: Path) -> int:
    """The bytes of every file under `copy`, none when a copy made no folder."""
    return sum(path.stat().st_size for path in copy.rglob("*") if path.is_file()) if copy.is_dir() else 0


def _leaves(name: str) -> bool:
    """Whether the archive's member name `name` is absolute or climbs out of the folder it unpacks into."""
    path = PurePosixPath(name)
    return path.is_absolute() or ".." in path.parts


def merged(copy: Path, folder: Path, copy_bytes: int, room_bytes: int) -> str | None:
    """The proven pull in `copy` merged into SO_FAR in the part's `folder`: its archive unpacked beside it, each file
    then put in place by one rename and flushed to the disk, then SO_FAR_STAMPS replaced by the pull's stamps, so a
    crash at any point leaves no file the stamps say came home short of its bytes. An archive holding anything but
    regular files of at most `copy_bytes` under names inside the folder, or more than `room_bytes` in all, is refused
    before anything is unpacked, and tarfile's data filter unpacks the rest, each file at this machine's time. None
    once merged, otherwise why not."""
    stamps = msgspec.json.decode((copy / STAMPS).read_bytes(), type=dict[str, tuple[int, int]])
    unpacked = copy / SO_FAR
    with tarfile.open(copy / ARCHIVE, "r:gz") as archive:
        # why: nothing here reads the tail's file times, and one past this machine's time_t raises OverflowError
        members = [member.replace(mtime=time.time(), deep=False) for member in archive.getmembers()]
        if any(not member.isfile() or member.size > copy_bytes or _leaves(member.name) for member in members):
            return f"its archive holds more than regular files of at most {copy_bytes} B inside the part's folder"
        if (total := sum(member.size for member in members)) > room_bytes:
            return f"its files hold {total} B, more than a pull's {room_bytes} B"
        archive.extractall(unpacked, members=members, filter="data")
    files = sorted(path for path in unpacked.rglob("*") if path.is_file())
    targets = [folder / SO_FAR / path.relative_to(unpacked) for path in files]
    parents = sorted({target.parent for target in targets})
    for parent in parents:
        made(parent)
    for path, target in zip(files, targets, strict=True):
        path.replace(target)
    flushed(*targets, *parents)
    replaced(folder / SO_FAR_STAMPS, msgspec.json.encode(stamps).decode() + "\n")
    return None


def pulled(
    tail: Box,
    deadline: Deadline,
    folder: Path,
    name: str,
    *,
    copy_bytes: int,
    pulling: Pulling,
    tally: Tally | None = None,
) -> str | None:
    """One pull of the part `name`'s records on the tail into its `folder` here: the files changed since the last pull
    that came home packed on the tail (PULL_SCRIPT), copied into a new folder in `folder`, proven whole by their
    SHA-256 and merged into SO_FAR (`merged`), the new folder removed after; each call bounded by `pulling.call_s`
    within the rental's `deadline`. A `tally` adds the bytes the copy landed, a copy that fails or doesn't prove whole
    among them, and takes OVER's files once the copy proves whole. None once they came home, when none changed, or
    while the part has written no records; otherwise why not."""
    # why: a process this machine can't start, a short or corrupt gzip stream, a tar or a stamps file it can't read,
    # and this machine's disk each fail this one pull, which the next tick asks again
    try:  # boundary: the tail's ssh and scp, and a pull copied from the tail, proven, then read and unpacked here
        stamps = folder / SO_FAR_STAMPS
        had = base64.b64encode(stamps.read_bytes() if stamps.is_file() else b"{}").decode("ascii")
        script = filled(PULL_SCRIPT, {"@NAME@": name, "@CAP@": str(copy_bytes), "@HAD@": had})
        packed = tail.ssh(PULL_COMMAND, timeout_s=deadline.bound(pulling.call_s), script=script)
        if packed in {NO_RECORDS, UNCHANGED}:
            return None
        if packed != 0:
            return f"the pack on the tail exited {packed}"
        with tempfile.TemporaryDirectory(prefix=".pull-", dir=folder) as attempt:
            copy = Path(attempt) / "pull"
            fetched = tail.fetch(f"{PULLS}/{name}", copy, timeout_s=deadline.bound(pulling.call_s))
            if tally is not None:
                tally.copied_bytes += landed_bytes(copy)
            if fetched != 0:
                return f"the copy exited {fetched}"
            if problems := copy_problems(copy, required=[ARCHIVE, STAMPS, OVER]):
                return "; ".join(problems)
            if tally is not None:
                tally.over = msgspec.json.decode((copy / OVER).read_bytes(), type=dict[str, int])
            return merged(copy, folder, copy_bytes, pulling.room_bytes)
    except (OSError, EOFError, ValueError, msgspec.DecodeError, zlib.error, tarfile.TarError) as error:
        return f"{type(error).__name__}: {error}"


def pulls(  # noqa: PLR0913  # why: `pulled`'s part, cap, cadence and tally, and the stop
    tail: Box,
    deadline: Deadline,
    folder: Path,
    name: str,
    *,
    copy_bytes: int,
    pulling: Pulling,
    stop: threading.Event,
    tally: Tally | None = None,
) -> None:
    """Pull the running part `name`'s records home (`pulled`, into `tally` when given) at each tick of
    `pulling.every_s` from now until `stop` is set, which ends the wait for a tick at once and a pull under way once it
    returns. A failed pull is said in one line and asked again at the next tick, never sooner, the failed pulls in a
    row are counted in `tally`, and the first pull that comes home after failures says how many there were."""
    start, failed = time.monotonic(), 0
    while not stop.wait(pulling.every_s - (time.monotonic() - start) % pulling.every_s):
        why = pulled(tail, deadline, folder, name, copy_bytes=copy_bytes, pulling=pulling, tally=tally)
        if why is not None:
            say(f"failed: the minute pull of the part {name}'s records ({why}); the next within {pulling.every_s:g} s")
        elif failed:
            say(f"the part {name}'s records came home again after {failed} failed pull{'s' if failed > 1 else ''}")
        failed = 0 if why is None else failed + 1
        if tally is not None:
            tally.failed = failed


@contextlib.contextmanager
def meanwhile(
    tail: Box,
    deadline: Deadline,
    folder: Path,
    name: str,
    *,
    copy_bytes: int,
    pulling: Pulling,
    tally: Tally | None = None,
) -> Generator[Future[None]]:
    """`pulls` in a thread of its own, into `tally` when given, while the body runs, stopped once the body ends,
    however it ends, and waited for: a pull under way ends first, or at its next look when the operator's stop ends
    the body (`stops.Threads`), since the run's teardown then copies the records home. It gives the thread's future,
    whose `result()` raises a fault of the pulls, so the caller reads it once the work that must come first, the end's
    own pull, has run."""
    stop = threading.Event()
    with Threads(1) as pool:
        future = pool.submit(
            pulls, tail, deadline, folder, name, copy_bytes=copy_bytes, pulling=pulling, stop=stop, tally=tally
        )
        try:  # why: the thread stops however the body ends, so the pool's shutdown waits for one pull at most
            yield future
        finally:
            stop.set()
