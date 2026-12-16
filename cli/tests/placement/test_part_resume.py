"""What a resumed part reads of its earlier part's folder (SESSION-11), given here as a broken or hostile tail, or an
operator's misfiled copy, could leave it: an end archive past its bounds, a held line msgspec can't decode, and a copy
of the folder outside its run's parts/. The rest of a resume's cases run through `ring-run part --resume` in
`test_ring_session.py`."""

import io
import shutil
import tarfile
from pathlib import Path

import pytest

from pluralis.cli import part_resume, ring_part
from pluralis.cli.rental import PreconditionError
from pluralis.cli.ring_part import Part, PartState, Session

# why: the request file a resume of the part x1 reads from its end archive
REQUESTS = "x1/main/requests.jsonl"


@pytest.mark.model
@pytest.mark.assertion("SESSION-11")
@pytest.mark.parametrize(
    ("ahead", "size", "said"),
    [
        (
            1024,
            0,
            r"holds more than 1024 members, the most a resume reads, and x1/main/requests\.jsonl isn't among them",
        ),
        (1, 2**27, r"unpacks to more than 134217728 B, the most a resume reads"),
    ],
    ids=["many-empty-members-ahead", "a-member-of-128-mib-of-zeros-ahead"],
)
def test_an_end_archive_past_its_bounds_is_refused_before_more_of_it_is_unpacked(tmp_path, ahead, size, said):
    """An end archive whose one-line request file comes after 1,024 empty members, or after one member of 128 MiB of
    zeros that packs to under a MB, is refused in one line naming its bound, and none of its lines is held. The tail
    packs the archive, so a resume that listed every member before it looked for its request file would let a tail's
    archive of empty members or of zeros spend this machine's memory and CPU without bound."""
    archive, line = tmp_path / "records.tar.gz", b'{"id": "r1", "occurrence": 0}\n'
    with tarfile.open(archive, "w:gz", compresslevel=1) as packed, Path("/dev/zero").open("rb") as zeros:
        for index in range(ahead):
            member = tarfile.TarInfo(f"x1/main/{index:04d}.bin")
            member.size = size
            packed.addfile(member, zeros)
        requests = tarfile.TarInfo(REQUESTS)
        requests.size = len(line)
        packed.addfile(requests, io.BytesIO(line))

    with pytest.raises(
        PreconditionError, match=rf"^refused: \S+/records\.tar\.gz {said}; run the part without --resume$"
    ):
        part_resume.archived(archive, REQUESTS)


@pytest.mark.unit
@pytest.mark.assertion("SESSION-11")
@pytest.mark.parametrize(
    "line",
    [
        b'{"id": "r1\xff", "occurrence": 0}\n',
        b'{"id": "r1", "occurrence": 0, "x": ' + b"[" * 10**5 + b"]" * 10**5 + b"}\n",
    ],
    ids=["an-id-holding-the-byte-0xff", "a-field-nested-100001-levels-deep"],
)
def test_a_held_line_msgspec_cannot_decode_is_refused_in_one_line_naming_it(tmp_path, line):
    """A minute pull's held line whose id holds the byte 0xff, or with a field a request's record leaves out nested
    100,001 levels deep, is refused in one line naming the line and its file, as a line that isn't JSON is. msgspec
    raises UnicodeDecodeError for the first and RecursionError for the second, neither its DecodeError, so a resume
    that caught that alone would end in a traceback over a line a broken or hostile tail wrote."""
    held = tmp_path / "x1" / "records-so-far" / "main" / "requests.jsonl"
    held.parent.mkdir(parents=True)
    held.write_bytes(line)

    with pytest.raises(
        PreconditionError,
        match=(
            r"^refused: line 1 of \S+/requests\.jsonl isn't a request's record, JSON naming an id and an occurrence "
            r"\(.+\); run the part without --resume$"
        ),
    ):
        part_resume.held_records(tmp_path / "x1", "x1", PartState(state="sent"))


@pytest.mark.unit
@pytest.mark.assertion("SESSION-11")
def test_a_copy_of_a_parts_folder_outside_its_runs_parts_is_refused_as_no_folder_a_session_sent(tmp_path):
    """A resume from RUN/backup/x1, a copy of the folder RUN/parts/x1 its session sent the part x1 from, script and
    all, is refused in one line as no folder a session sent. The run is read as the folder two levels above the one
    given, so a resume that took the copy would take the record of the part its session sent from RUN/parts/x1, the
    workload's SHA-256 and the folder that part resumed from among them, beside held lines that may be other ones."""
    part = Part(name="x1", script="exit 0\n", inputs={})
    ring_part.write_session(tmp_path, Session(draft_length=3, commit="c0ffee", parts={"x1": PartState(state="sent")}))
    (tmp_path / "parts" / "x1").mkdir(parents=True)
    (tmp_path / "parts" / "x1" / "part.sh").write_text(part.script, encoding="utf-8")
    shutil.copytree(tmp_path / "parts" / "x1", tmp_path / "backup" / "x1")

    with pytest.raises(
        PreconditionError,
        match=(
            r"^refused: \S+/backup/x1 is no folder of a part a session sent, which tools/ring-run part writes as "
            r"RUN/parts/NAME beside RUN/session\.json; give that folder$"
        ),
    ):
        part_resume.earlier_session(part, tmp_path / "backup" / "x1")
