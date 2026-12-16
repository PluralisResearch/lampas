"""A kept box's exec pack (`pluralis.cli.pack`) against packs built here as the box packs `out/`, with their
manifests: what it takes as whole and unpacks into the exec's `out/`, what it refuses, and the memory its proof and its
unpacking may use (DEVBOX-5), and when its copy back ends, through the stand-in ssh and scp of `stand_in.py`
(DEVBOX-17). Every expected value is written by hand.
"""

import hashlib
import io
import tarfile
import time
import tracemalloc
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from pluralis.cli import pack
from pluralis.cli.box import Box, GaveUp
from pluralis.cli.rental import MANIFEST, PreconditionError

# why: the files the box's pack holds, as its manifest lists them
PACKED_FILES = ("out.tar", "exit-status")


def seal(transfer: Path) -> None:
    """The box's word that its command exited 0, and the manifest of the pack and that word, as the box writes them."""
    (transfer / "exit-status").write_text("command 0\n", encoding="utf-8")
    lines = [f"{hashlib.sha256((transfer / name).read_bytes()).hexdigest()}  {name}" for name in PACKED_FILES]
    (transfer / MANIFEST).write_text("\n".join(lines) + "\n", encoding="utf-8")


def packed(transfer: Path, members: list[tuple[tarfile.TarInfo, bytes]]) -> None:
    """The transfer folder `transfer`, holding `members` with their data packed as the box packs out/, sealed."""
    transfer.mkdir(parents=True)
    with tarfile.open(transfer / "out.tar", "w") as pack:
        for member, data in members:
            pack.addfile(member, io.BytesIO(data))
    seal(transfer)


def whole_pack(work: Path, files: dict[str, bytes]) -> None:
    """The transfer folder of an exec in `work`, holding `files` packed as the box packs out/, sealed."""
    members = []
    for name, data in files.items():
        member = tarfile.TarInfo(name)
        member.size = len(data)
        members.append((member, data))
    packed(work / "transfer", members)


# units: bytes. Room for every pack these tests build but the ones built to need more
ROOMY = 2**30


@pytest.mark.unit
@pytest.mark.assertion("DEVBOX-5")
def test_a_whole_pack_unpacks_into_the_execs_out(tmp_path):
    """A pack that arrived with its digest unpacks into the exec's out/, so the operator reads the command's files.
    A check that refused it would leave every exec's results unread."""
    whole_pack(tmp_path, {"./gpu.json": b'{"status": "pass"}'})

    unpacked = pack.unpack(tmp_path, room_bytes=ROOMY)

    assert (unpacked, (tmp_path / "out" / "gpu.json").read_bytes()) == ([], b'{"status": "pass"}')


def a_member_leaving_out(transfer: Path) -> None:
    """A pack whose member's name climbs out of out/."""
    whole_pack(transfer.parent, {"../escape": b"x"})


def a_link_to_an_absolute_path(transfer: Path) -> None:
    """A pack holding a symbolic link to an absolute path, as a command that links to a system file writes."""
    work = transfer.parent
    whole_pack(work, {})
    with tarfile.open(transfer / "out.tar", "w") as pack:
        link = tarfile.TarInfo("./escape")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc"
        pack.addfile(link)
    seal(transfer)


def a_pack_changed_after_its_manifest(transfer: Path) -> None:
    """A whole pack with a byte appended after the box wrote its manifest."""
    whole_pack(transfer.parent, {"./escape": b"x"})
    with (transfer / "out.tar").open("ab") as pack:
        pack.write(b"\0")


def a_compressed_pack(transfer: Path) -> None:
    """A pack the box's tar never writes, compressed under a manifest that matches it: about 1 KiB of gzip that
    unpacks to 1 MiB, as a few MiB could to hundreds of GiB."""
    whole_pack(transfer.parent, {})
    with tarfile.open(transfer / "out.tar", "w:gz") as pack:
        member = tarfile.TarInfo("./escape")
        member.size = 2**20
        pack.addfile(member, io.BytesIO(bytes(member.size)))
    seal(transfer)


def a_manifest_without_the_pack(transfer: Path) -> None:
    """A pack beside a manifest that lists only another file, with that file's digest, so nothing checks the pack."""
    whole_pack(transfer.parent, {"./escape": b"x"})
    (transfer / "marker.txt").write_bytes(b"marker")
    (transfer / MANIFEST).write_text(f"{hashlib.sha256(b'marker').hexdigest()}  marker.txt\n", encoding="utf-8")


@pytest.mark.unit
@pytest.mark.assertion("DEVBOX-5")
@pytest.mark.parametrize(
    "build",
    [
        pytest.param(a_member_leaving_out, id="a-member-climbing-out"),
        pytest.param(a_link_to_an_absolute_path, id="a-link-to-an-absolute-path"),
        pytest.param(a_pack_changed_after_its_manifest, id="changed-after-the-manifest"),
        pytest.param(a_manifest_without_the_pack, id="a-manifest-that-omits-the-pack"),
        pytest.param(a_compressed_pack, id="a-compressed-pack"),
    ],
)
def test_a_pack_that_would_leave_out_or_is_not_whole_is_refused(tmp_path, build):
    """A pack whose member would land outside the exec's out/, that differs from its digest, that its manifest does
    not list, or that is compressed, is refused by name and writes nothing outside out/. Unpacking it would let a box
    write anywhere this machine's user can, take bytes no digest checked, or fill this disk from a pack that fit the
    room its copy back was given."""
    work = tmp_path / "exec-1"
    build(work / "transfer")

    problems = pack.unpack(work, room_bytes=ROOMY)

    assert problems != []
    assert not (work / "escape").exists()
    assert not (work / "out" / "escape").is_symlink()


# why: 16 KiB, a file that tarfile copies whole for each hard link to it that it can't make, so its pack with three
# links, 20 KiB, can write 64 KiB
LINKED = b"l" * 16 * 1024


def hard_links_to_one_file(transfer: Path) -> None:
    """A pack of a 16 KiB file and three hard links to it."""
    file = tarfile.TarInfo("./a")
    file.size = len(LINKED)
    links = []
    for number in range(3):
        link = tarfile.TarInfo(f"./a-{number}")
        link.type, link.linkname = tarfile.LNKTYPE, "./a"
        links.append((link, b""))
    packed(transfer, [(file, LINKED), *links])


# why: 64 KiB, a file tarfile copies whole for each link it can't make to a link to it, so its pack with that link
# and three more over planted paths, 70 KiB, writes 256 KiB
CHAINED = b"c" * 64 * 1024


def links_over_planted_paths_to_a_link(transfer: Path) -> None:
    """A pack of a 64 KiB file a, a hard link b to a, then three empty files c-<n>, each followed by a hard link of its
    own name to b. tarfile can't link over the file each empty one planted, so it copies b, and through b a, for each:
    four copies of a, 256 KiB on disk."""
    file = tarfile.TarInfo("./a")
    file.size = len(CHAINED)
    first = tarfile.TarInfo("./b")
    first.type, first.linkname = tarfile.LNKTYPE, "./a"
    members = [(file, CHAINED), (first, b"")]
    for number in range(3):
        link = tarfile.TarInfo(f"./c-{number}")
        link.type, link.linkname = tarfile.LNKTYPE, "./b"
        members += [(tarfile.TarInfo(f"./c-{number}"), b""), (link, b"")]
    packed(transfer, members)


def a_sparse_member(transfer: Path) -> None:
    """A pack of one sparse member, 512 bytes stored and 1 MiB declared, in the pax form GNU tar writes."""
    member = tarfile.TarInfo("./sparse")
    member.size = 512
    member.pax_headers = {"GNU.sparse.map": "0,512", "GNU.sparse.realsize": str(2**20)}
    packed(transfer, [(member, bytes(member.size))])


def a_sparse_piece_past_its_size(transfer: Path) -> None:
    """A pack of one sparse member declared at 512 bytes whose one piece of 512 bytes lies 1 MiB in, which tarfile
    writes before it truncates the file to its size."""
    member = tarfile.TarInfo("./sparse")
    member.size = 512
    member.pax_headers = {"GNU.sparse.map": f"{2**20},512", "GNU.sparse.realsize": "512"}
    packed(transfer, [(member, bytes(member.size))])


def a_path_200_folders_deep(transfer: Path) -> None:
    """A pack of one empty file under 199 nested folders."""
    packed(transfer, [(tarfile.TarInfo("d/" * 199 + "f"), b"")])


# units: bytes. The room each pack below was given, more than the pack itself (20 KiB of a file and its links, 10 KiB
# of a sparse member or of a deep path), so its copy back took it whole
PACKED_ROOM = 36 * 1024
# units: bytes. The room the pack of links over planted paths was given: more than the pack, 70 KiB, and than the
# 160 KiB a count that took a link to a link at that link's own data would charge, less than the 256 KiB tarfile writes
CHAIN_ROOM = 192 * 1024


@pytest.mark.unit
@pytest.mark.assertion("DEVBOX-5")
@pytest.mark.parametrize(
    ("build", "room_bytes"),
    [
        pytest.param(hard_links_to_one_file, PACKED_ROOM, id="hard-links-to-one-file"),
        pytest.param(links_over_planted_paths_to_a_link, CHAIN_ROOM, id="links-over-planted-paths-to-a-link"),
        pytest.param(a_sparse_member, PACKED_ROOM, id="a-sparse-member"),
        pytest.param(a_sparse_piece_past_its_size, PACKED_ROOM, id="a-sparse-piece-past-its-size"),
        pytest.param(a_path_200_folders_deep, PACKED_ROOM, id="a-path-200-folders-deep"),
    ],
)
def test_a_pack_that_would_write_more_than_its_room_is_refused_before_it_writes(tmp_path, build, room_bytes):
    """A pack that fit the room its copy back was given, but whose members would write more than that room, is
    refused with no out/ written: three hard links count the 16 KiB file they name each, 64 KiB, links over planted
    paths to a link count the file at the chain's end for each, as tarfile copies it, a sparse member its declared
    1 MiB or the end of a piece past its size, and a path 200 parts deep a block of this disk for each folder it
    makes. Unpacking it would let a box fill this disk from a pack that fit its room, through links tarfile copies
    when it can't make them, holes or folders."""
    work = tmp_path / "exec-1"
    build(work / "transfer")

    problems = pack.unpack(work, room_bytes=room_bytes)

    assert (problems != [], (work / "out").exists()) == (True, False)


# units: bytes. A pack of PACK_BYTES must be proven and unpacked while Python's traced allocations stay under
# MEMORY_ALLOWANCE, an eighth of it, which no step that holds the whole pack in memory can meet
PACK_BYTES = 32 * 2**20

MEMORY_ALLOWANCE = 4 * 2**20


@pytest.fixture
def traced() -> Iterator[None]:
    """Python's allocations traced for the test, however it ends, so it can read their peak."""
    tracemalloc.start()
    yield
    tracemalloc.stop()


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-5")
@pytest.mark.usefixtures("traced")
def test_a_pack_far_larger_than_the_memory_it_may_use_is_proven_and_unpacked(tmp_path):
    """A pack of 32 MiB is proven by its digest and unpacked whole while Python's allocations peak under 4 MiB, so an
    exec's out/ far larger than this machine's free memory, a checkpoint or a profile's raw reports, still settles. The
    digest read the whole pack into memory, so such an out/ could never be proven here and its exec stayed pending
    until the guard destroyed the box."""
    whole_pack(tmp_path, {"./big": bytes(PACK_BYTES)})
    tracemalloc.reset_peak()

    problems = pack.unpack(tmp_path, room_bytes=ROOMY)

    assert (problems, (tmp_path / "out" / "big").stat().st_size) == ([], PACK_BYTES)
    assert tracemalloc.get_traced_memory()[1] < MEMORY_ALLOWANCE


# units: times as fast as this machine's clock. The copy back is timed here on a clock that runs FAST times as fast, so
# the paced pack below, about 1.3 s here, spans about 36 h on it, past every whole-time bound but the deadline
FAST = 100_000.0
# units: seconds on the copy's clock. Its stall bound, 0.5 s here. The paced pack is 32 pieces of at most 1 KiB (its
# manifest, its exit status and a 30 KiB out.tar), which the paced stand-in sends 0.04 s apart
STALL_S = 0.5 * FAST
# why: 28 KiB, which tarfile packs with its 512-byte header and 1 KiB end into three 10 KiB records, the 30 KiB out.tar
PACED = "v" * 28 * 1024
# why: what the operator reads of a pack not back by the box's deadline, of one that stopped arriving and of one this
# disk has no room for
LATE = "the box's deadline came before exec-1-out was back, so this exec's out/ goes with the box"
STALLED = "no byte of exec-1-out arrived for 50000 s, so its copy back stopped and the box holds this exec's out/"
NO_ROOM = (
    "exec-1-out needs more than the 0.0 GiB this disk has room for, so the box holds this exec's out/; free space "
    "here, or name a smaller floor in GPU_RUN_ROOM_FLOOR_GIB, and run the command again"
)


def arrived(out: Path) -> dict[str, str]:
    """The files an exec's out/ holds here, by name."""
    return {path.name: path.read_text(encoding="utf-8") for path in out.iterdir()} if out.is_dir() else {}


def fast_clock() -> Callable[[], float]:
    """A monotonic clock, in seconds, that runs FAST times as fast as this machine's from now."""
    start = time.monotonic()
    return lambda: start + (time.monotonic() - start) * FAST


def on_the_box(tmp_path: Path, box_home: Path, switch: str) -> None:
    """The box's pack of exec 1, holding the paced file, sent back as `switch` in the box's home says."""
    whole_pack(tmp_path / "packed", {"./r": PACED.encode()})
    (tmp_path / "packed" / "transfer").rename(box_home / "exec-1-out")
    (box_home / switch).touch()


# why: the paced copy must show its first piece within 0.5 s of its start; beside other tests on a busy machine the
# stand-in's start can outlast that, and the copy that keeps arriving is then given up for a reason of the test's own
@pytest.mark.serial
@pytest.mark.model
@pytest.mark.assertion("DEVBOX-17")
@pytest.mark.parametrize(
    ("switch", "left_s", "floor_bytes", "settled"),
    [
        pytest.param(
            "fetch-paced", 100 * FAST, 0, (pack.ExecState.WHOLE, [], {"r": PACED}), id="a-pack-that-keeps-arriving"
        ),
        pytest.param("fetch-stalls", 100 * FAST, 0, (pack.ExecState.PENDING, [STALLED], {}), id="a-pack-that-stops"),
        pytest.param(
            "fetch-paced", 0.8 * FAST, 0, (pack.ExecState.PENDING, [LATE], {}), id="a-pack-arriving-at-the-deadline"
        ),
        pytest.param("fetch-paced", -1.0, 0, (pack.ExecState.PENDING, [LATE], {}), id="asked-for-past-the-deadline"),
        pytest.param(
            "fetch-paced", 100 * FAST, 2**62, (pack.ExecState.PENDING, [NO_ROOM], {}), id="a-pack-with-no-room-here"
        ),
    ],
)
def test_an_execs_pack_comes_back_while_it_arrives_until_the_boxs_deadline_within_this_disks_room(
    tmp_path, box_home, switch, left_s, floor_bytes, settled
):
    """An exec settles from its pack on the box once the pack comes back whole, and its copy back runs for as long as
    the pack keeps arriving, at any rate, until the box's deadline. Timed on a clock FAST times as fast as this
    machine's, a pack whose pieces arrive 0.04 s apart for 1.3 s, 36 h on that clock, comes back whole into out/. The
    exec stays pending, with no out/ and the line that says why, for a pack that stops after its first piece, given up
    0.5 s after it, one still arriving when the deadline comes 0.8 s in, one asked for past the deadline and one this
    disk has no room for above its floor. The copy back was bounded by its whole time, so a 1.3 GB pack over a
    0.6 MB/s link was cut a quarter of the way on every settle, and then only by its progress, so it ran past the
    box's deadline."""
    on_the_box(tmp_path, box_home, switch)
    work = tmp_path / "run" / "exec-1"
    work.mkdir(parents=True)
    box = Box(host="127.0.0.1", port=2222, run_dir=work.parent, monotonic=fast_clock())

    found = pack.settle_exec(box, work, deadline=time.time() + left_s, stall_s=STALL_S, floor_bytes=floor_bytes)

    assert (found[0], found[3], arrived(work / "out")) == settled


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-17")
def test_a_copy_back_that_outgrows_its_room_on_this_disk_is_given_up_short_of_the_pack(tmp_path, box_home):
    """A copy back given 4 KiB of room for a pack of about 31 KiB is given up once more than that has arrived, with no
    more than 24 KiB of it here, the room and the pieces that arrive between two looks. The copy ran on for as long as
    bytes kept arriving, so a box that kept writing its pack could fill this machine's disk."""
    on_the_box(tmp_path, box_home, "fetch-paced")
    local = tmp_path / "transfer"

    copied = Box(host="127.0.0.1", port=2222, run_dir=tmp_path).fetch_while_arriving(
        "exec-1-out", local, timeout_s=60.0, stall_s=10.0, room_bytes=4 * 1024
    )

    assert copied == GaveUp.FULL
    assert sum(path.stat().st_size for path in local.iterdir()) <= 24 * 1024


@pytest.mark.unit
@pytest.mark.assertion("DEVBOX-17")
@pytest.mark.parametrize(
    "named",
    ["0", "-1", "1.5", "ten", "", "1048577", "9" * 4301, "010"],
    ids=["zero", "negative", "a-fraction", "a-word", "empty", "past-1-pib", "too-long-for-int", "a-leading-zero"],
)
def test_a_floor_this_machine_names_that_is_not_whole_gib_from_one_is_refused(monkeypatch, named):
    """A copy-back floor this machine names that is not a whole number of GiB from 1 to 1 PiB, written with no leading
    zero, is refused by name. Taken as given, 0 would switch the floor off, so a copy back could fill this disk, and
    the others would end the command on a traceback, keep a floor nobody named, or take one spelling of a floor and
    refuse another by its length."""
    monkeypatch.setenv(pack.FLOOR_VARIABLE, named)

    with pytest.raises(PreconditionError, match=pack.FLOOR_VARIABLE):
        pack.room_floor_bytes()


@pytest.mark.unit
@pytest.mark.assertion("DEVBOX-17")
def test_with_no_floor_named_the_copy_back_keeps_10_gib_of_this_disk_free(monkeypatch):
    """With no floor named, the copy back and its unpack leave 10 GiB of this disk free. A lower default would let
    one exec's pack leave a disk shared by every other run here nearly full."""
    monkeypatch.delenv(pack.FLOOR_VARIABLE, raising=False)

    assert pack.room_floor_bytes() == 10 * 2**30


@pytest.mark.unit
@pytest.mark.assertion("DEVBOX-17")
@pytest.mark.parametrize(
    ("named", "floor_bytes"), [("2", 2 * 2**30), ("1048576", 2**50)], ids=["two-gib", "the-top-of-the-range"]
)
def test_a_floor_this_machine_names_is_read_in_gib(monkeypatch, named, floor_bytes):
    """A floor this machine names is read in GiB, up to and including 1,048,576, so 2 keeps 2 GiB free. Read in bytes,
    it would keep almost nothing free and let a copy back fill this disk; a range cut short would refuse a floor its
    clause accepts."""
    monkeypatch.setenv(pack.FLOOR_VARIABLE, named)

    assert pack.room_floor_bytes() == floor_bytes
