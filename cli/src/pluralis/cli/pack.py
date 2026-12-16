"""An exec's packed `out/` on the kept box (`pluralis.testing.devbox`): what the box holds of it, as our own commands
ask the box, the states an exec's entry in the rental's record takes, and how the pack is fetched, since the command
decides its size: for as long as it keeps arriving before the box's deadline and fits the room this machine's disk
has for it, proven by its digest (`pluralis.cli.rental`) and unpacked here under tarfile's `data` filter, which
refuses absolute paths, `..` and links that leave the folder, read as the uncompressed tar the box writes, and only
once what its members would write fits the room it was given (`unpacked_bytes`), since links, sparse members and deep
paths unpack to far more than their pack. An exec settles only once its pack has arrived and is proven here.
"""

import os
import re
import shutil
import tarfile
import time
from enum import IntEnum, StrEnum
from pathlib import Path, PurePosixPath
from typing import Final, cast

from pluralis.cli.box import COPY_STALL_S, SSH_SLACK_S, Box, GaveUp
from pluralis.cli.rental import PreconditionError, copy_problems

TRANSFER: Final = "transfer"
PACK: Final = "out.tar"
# why: the box's word on how the exec ended, `<how> <status>`, written into the pack by the box's script after the
# command, so nothing the command prints or returns can stand in for it
EXIT_FILE: Final = "exit-status"
EXIT_LINE: Final = re.compile(r"^(?P<ended>command|stopped|setup) (?P<status>\d{1,3})$")
# why: the files an exec's pack must arrive with, each listed in its manifest with its digest
PACKED: Final = (PACK, EXIT_FILE)
OUT: Final = "out"
# units: bytes. The least of this machine's disk that the copy back of a pack and its unpacking leave free, for the
# shell, git, builds and logs of everything else that runs here: the copy back takes at most half of what is free
# above it, and the unpack at most what is left
ROOM_FLOOR_BYTES: Final = 10 * 2**30
# why: a floor of a machine's own, in whole GiB from 1 to FLOOR_MAX_GIB, for one whose disk has less free than
# ROOM_FLOOR_BYTES, as a CI runner's has
FLOOR_VARIABLE: Final = "GPU_RUN_ROOM_FLOOR_GIB"
# units: GiB. 1 PiB, past any disk this command runs on, so a larger floor is a mistyped one; a value with more digits
# is refused before int() reads it, which raises on more than 4,300
FLOOR_MAX_GIB: Final = 2**20


class Where(IntEnum):
    """What the box holds of one exec's pack, the pack with its manifest, a folder with no manifest yet, or no folder,
    as the exit status of WHERE, our own commands, tells it. Only the pack settles the exec, since its run can start,
    and make its folder, after the look."""

    PACKED = 10
    UNPACKED = 11
    NO_FOLDER = 12


# why: the box's answer on one exec's pack, in statuses of our own that neither ssh nor a shell gives for its own
# failure
WHERE: Final = (
    f"test -f @DIR@/MANIFEST.sha256 && exit {Where.PACKED.value}; test -d @DIR@ && exit {Where.UNPACKED.value}; "
    f"exit {Where.NO_FOLDER.value}"
)
# why: what the box shows of an exec it holds no pack of, for the operator, who alone may drop the exec
UNSEEN: Final = {
    Where.UNPACKED.value: "it has a folder on the box but no pack yet, so its run may still be going",
    Where.NO_FOLDER.value: "it has no folder on the box, and its run may still start",
}


class ExecState(StrEnum):
    """Where an exec's `out/` is, as its entry in the rental's record keeps it. PENDING is written before anything
    reaches the box and stays until the exec's pack is fetched and proven here, which makes it WHOLE, or the operator's
    --no-results makes it DROPPED. Nothing else the box shows settles it, since a run can start, and make its folder,
    after any look. UNSTARTED is the one settled state this machine writes on its own word: one of the exec's files
    failed every try of its send, so its run line, sent last, was never asked to start, and only that ask starts it,
    so nothing of it ran there or ever will, and nothing waits on it."""

    PENDING = "pending"
    WHOLE = "whole"
    DROPPED = "dropped"
    UNSTARTED = "unstarted"


# why: the states an exec's entry may hold, which `exec_history` checks every entry against
STATES: Final = frozenset(state.value for state in ExecState)


def room_floor_bytes() -> int:
    """The bytes the copy back of a pack leaves free on this machine's disk: FLOOR_VARIABLE's whole GiB from 1 to
    FLOOR_MAX_GIB, written with no leading zero, when it is set, or ROOM_FLOOR_BYTES. Any other value is refused by
    name, so no floor is switched off or misread."""
    named = os.environ.get(FLOOR_VARIABLE)
    if named is None:
        return ROOM_FLOOR_BYTES
    digits = len(str(FLOOR_MAX_GIB))
    canonical = named.isascii() and named.isdecimal() and not named.startswith("0") and len(named) <= digits
    if not (canonical and 1 <= int(named) <= FLOOR_MAX_GIB):
        reason = (
            f"{FLOOR_VARIABLE} is {named!r}, not a whole number of GiB from 1 to {FLOOR_MAX_GIB}; set it to one, or "
            f"unset it to keep {ROOM_FLOOR_BYTES // 2**30} GiB free"
        )
        raise PreconditionError(reason)
    return int(named) * 2**30


def free_above(work: Path, floor_bytes: int) -> int:
    """The bytes this machine's disk has free at the exec's folder `work` above `floor_bytes`, or none."""
    return max(0, shutil.disk_usage(work).free - floor_bytes)


def settle_exec(
    box: Box, work: Path, *, deadline: float, floor_bytes: int, stall_s: float = COPY_STALL_S
) -> tuple[ExecState, str | None, int | None, list[str]]:
    """Where an exec's `out/` is, as its pack on the box makes it, with how the exec ended, its status and the lines
    that say why it is still pending. It is whole once the box's pack of it arrived with its digest and is unpacked
    here, how it ended and its status read from the pack. Anything short of that leaves it pending, whatever the box
    shows of it. The box is asked, and its pack copied, only until `deadline`, the box's deadline in UTC epoch seconds,
    at which its guard destroys it with all it holds, and into the room this disk has above `floor_bytes`
    (`fetch_out`)."""
    remote = f"{work.name}-out"
    left_s = deadline - time.time()
    if left_s <= 0:
        return ExecState.PENDING, None, None, [copy_problem(remote, GaveUp.LATE, stall_s=stall_s, room_bytes=0)]
    where = box.ssh(WHERE.replace("@DIR@", remote), timeout_s=min(SSH_SLACK_S, left_s))
    if where != Where.PACKED:
        unseen = UNSEEN.get(where, f"the box could not be asked for its pack (exit {where})")
        return ExecState.PENDING, None, None, [unseen]
    problems = fetch_out(box, work, deadline=deadline, stall_s=stall_s, floor_bytes=floor_bytes)
    if problems:
        return ExecState.PENDING, None, None, problems
    ended, status = exit_of(work / TRANSFER) or (None, None)
    return ExecState.WHOLE, ended, status, []


def fetch_out(box: Box, work: Path, *, deadline: float, stall_s: float, floor_bytes: int) -> list[str]:
    """Copy the exec's pack back and unpack it into the exec's `out/`; the problems that stop it. The copy runs while
    the pack keeps arriving, at any rate, until `deadline`, the box's deadline in UTC epoch seconds, and ends once no
    byte arrives for `stall_s` or the pack outgrows half of what this machine's disk has free above `floor_bytes`, and
    the out/ it unpacks into is held to the same room, so the two fit together (`Box.fetch_while_arriving`,
    `unpack`)."""
    remote = f"{work.name}-out"
    if (work / TRANSFER).exists():
        shutil.rmtree(work / TRANSFER)
    room = free_above(work, floor_bytes) // 2
    copied = (
        box.fetch_while_arriving(
            remote, work / TRANSFER, timeout_s=deadline - time.time(), stall_s=stall_s, room_bytes=room
        )
        if room
        else GaveUp.FULL
    )
    if copied != 0:
        return [copy_problem(remote, copied, stall_s=stall_s, room_bytes=room)]
    return unpack(work, room_bytes=room)


def copy_problem(remote: str, copied: int, *, stall_s: float, room_bytes: int) -> str:
    """Why the copy back of the pack `remote` ended short of it, from the status `Box.fetch_while_arriving` gave, in
    the words the operator reads."""
    match copied:
        case GaveUp.LATE:
            return f"the box's deadline came before {remote} was back, so this exec's out/ goes with the box"
        case GaveUp.STALLED:
            return (
                f"no byte of {remote} arrived for {stall_s:.0f} s, so its copy back stopped and the box holds this "
                "exec's out/"
            )
        case GaveUp.FULL:
            return (
                f"{remote} needs more than the {room_bytes / 2**30:.1f} GiB this disk has room for, so the box holds "
                f"this exec's out/; free space here, or name a smaller floor in {FLOOR_VARIABLE}, and run the command "
                "again"
            )
        case _:
            return f"copying {remote} back failed (scp exit {copied}), so the box holds this exec's out/"


def exit_of(transfer: Path) -> tuple[str, int] | None:
    """How the exec ended and its status, as the box wrote them into the pack in `transfer`, or None when it wrote
    neither."""
    path = transfer / EXIT_FILE
    line = path.read_text(encoding="utf-8", errors="replace").strip() if path.is_file() else ""
    written = EXIT_LINE.match(line)
    return None if written is None else (written["ended"], int(written["status"]))


def pack_problems(transfer: Path) -> list[str]:
    """The problems that stop the pack in `transfer` from being proven whole: its manifest's, a pack or exit status it
    does not list, a file that arrived with another digest, and an exit status that is not `<how> <status>`."""
    problems = copy_problems(transfer, required=PACKED)
    if not problems and exit_of(transfer) is None:
        problems.append(f"{EXIT_FILE} is not `<how> <status>`")
    return problems


def unpack(work: Path, *, room_bytes: int) -> list[str]:
    """Prove the pack in the exec's transfer folder by its digest and unpack it into the exec's `out/`, nothing of it
    outside and no more of this disk than `room_bytes`, the room it was given; the problems that stop either. The pack
    is read as the uncompressed tar the box writes, so a compressed one is refused, and a pack whose members would
    write more than the room is refused before anything is written (`unpacked_bytes`)."""
    problems = pack_problems(work / TRANSFER)
    if problems:
        return problems
    block_bytes = os.statvfs(work).f_frsize
    try:  # boundary: the pack's bytes come from the box, and a member that would leave out/ is refused by name
        with tarfile.open(work / TRANSFER / PACK, "r:") as pack:
            if unpacked_bytes(pack, block_bytes=block_bytes, room_bytes=room_bytes) > room_bytes:
                return [
                    (
                        f"refused: {PACK} would take more than the {room_bytes / 2**30:.1f} GiB this disk has room "
                        f"for once unpacked; free space here, or name a smaller floor in {FLOOR_VARIABLE}, and run "
                        "the command again"
                    )
                ]
            pack.extractall(work / OUT, filter="data")
    except tarfile.TarError as error:
        return [f"{PACK} arrived whole but could not be unpacked: {error}"]
    return []


def unpacked_bytes(pack: tarfile.TarFile, *, block_bytes: int, room_bytes: int) -> int:
    """The most of this disk that unpacking `pack` takes, in bytes, as whole blocks of `block_bytes`, counted until it
    passes `room_bytes`, so a pack of more members than the room holds is read no further. Each member takes a block
    for every part of its name, its entry and each folder its path may make, and its data in whole blocks: its size,
    a sparse member's declared size or the end of its furthest piece if later, and none for a folder. A link, hard or
    symbolic, takes the most data a member of the name it links to has, since tarfile copies that member where it
    can't make the link, and the largest member's data when that name is a link's, which bounds a chain of links."""
    data: dict[str, int] = {}
    linked: set[str] = set()
    targets: list[str] = []
    blocks = 0
    for member in pack:
        name = os.path.normpath(member.name.lstrip("/"))
        written = 0
        if member.islnk() or member.issym():
            linked.add(name)
            targets.append(link_target(member))
        elif not member.isdir():
            # why: typeshed types `sparse` as bytes, where tarfile holds a sparse member's (offset, size) pieces
            pieces = cast("list[tuple[int, int]] | None", member.sparse) or []
            written = max(0, member.size, *(offset + size for offset, size in pieces))
        data[name] = max(written, data.get(name, 0))
        blocks += max(1, len(PurePosixPath(member.name).parts)) + -(-written // block_bytes)
        if blocks * block_bytes > room_bytes:
            return blocks * block_bytes
    largest = max(data.values(), default=0)
    for target in targets:
        blocks += -(-(largest if target in linked else data.get(target, 0)) // block_bytes)
        if blocks * block_bytes > room_bytes:
            break
    return blocks * block_bytes


def link_target(link: tarfile.TarInfo) -> str:
    """The name of the member a link's fallback copies, normalized as `unpacked_bytes` keys members: a hard link's
    own target, and a symbolic link's target beside it, as tarfile finds them (`TarFile._find_link_target`)."""
    target = os.path.normpath(link.linkname)
    if link.issym():
        target = "/".join(filter(None, (os.path.dirname(link.name.lstrip("/")), target)))
    return os.path.normpath(target.lstrip("/"))
