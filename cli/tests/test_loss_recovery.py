"""What a part that ended short says of its ring's hops and skips for the next search (REPRODUCE-9), read from four
cuts of real parts' records (`data/loss_recovery`): each stage's box samples cut to their last 100 s and to the fields
read, the ring's manifest whole, and each role's box as the run's seed recorded it. Two are V4 Pro parts that a vast
site's lossy ingress stalled, and two are MiMo's, one cut while its lone hop into one site was in loss recovery and one
at its clean end. Each case's site, onset and machines were placed from the parts' whole records by a script apart from
the code under test. A fifth case's archive is a text file, as a damaged copy reads, and four more are MiMo's clean cut
as a part's end can leave its records (`cases`). Each line is checked for the facts a user acts on, never its wording:
the line on screen names a place and never a host's or a machine's id or an address, which the reason the part's record
keeps holds, beside the cause it names.
"""

import io
import json
import re
import shutil
import tarfile
from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from pluralis.cli import loss_recovery
from pluralis.cli.names import state_dir
from pluralis.cli.part_resume import ARCHIVE_MEMBERS
from pluralis.cli.placement import history
from pluralis.cli.placement.seed_records import Candidate
from pluralis.cli.ring_part import RECORDS
from pluralis.cli.ring_setup import ARCHIVE

DATA = Path(__file__).parent / "data" / "loss_recovery"
# why: a clock time as a line names when the loss began, an IPv4 address as the record names where a hop leads, and
# a vast host's or machine's id, five digits or more
CLOCK = re.compile(r"\b[0-9]{2}:[0-9]{2}:[0-9]{2}\b")
IPV4 = re.compile(r"\b[0-9]{1,3}(?:\.[0-9]{1,3}){3}\b")
ID = re.compile(r"\b[0-9]{5,}\b")
# units: bytes. The most a part's records may hold, which the reader is given (`part_bytes.Bounds`): past every cut
# here, each under 1 MiB unpacked, as each real part's 308 to 656 MiB is past its records, and under `past-bound`'s
ROOM_BYTES = 4 * 2**20
# why: the instant MiMo's clean cut ends, which every case built from it shares
CLEAN = "2026-11-25T01:11:24Z"


def packed(folder: Path, members: Iterable[tuple[str, bytes]]) -> None:
    """The end archive of the part's folder `folder`, holding `members`, each a path and its bytes, in order."""
    (folder / RECORDS).mkdir()
    with tarfile.open(folder / RECORDS / ARCHIVE, "w:gz") as archive:
        for name, data in members:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


@pytest.fixture(scope="module")
def cases(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The cuts in DATA, and four of MiMo's clean one as a part's end can leave its records: `no-archive`, which its
    end pull didn't bring home; `past-bound`, beside a file of ROOM_BYTES on the tail, so it unpacks past the bound;
    `many-members`, beside ARCHIVE_MEMBERS small files on the tail, more than a record reads; and `no-samples`, whose
    stages wrote none, the ring's manifest alone."""
    root = shutil.copytree(DATA, tmp_path_factory.mktemp("cases"), dirs_exist_ok=True)
    with tarfile.open(DATA / "mimo-clean" / RECORDS / ARCHIVE) as clean:
        cut = [(member.name, read.read()) for member in clean.getmembers() if (read := clean.extractfile(member))]
    for case in ("no-archive", "past-bound", "many-members", "no-samples"):
        (root / case).mkdir()
        shutil.copy(DATA / "mimo-clean" / "boxes.json", root / case)
    tail = "check20/main/ring/tail"
    packed(root / "past-bound", [*cut, (f"{tail}/frame-digests.jsonl", bytes(ROOM_BYTES))])
    packed(root / "many-members", [*cut, *((f"{tail}/{index}.json", b"{}") for index in range(ARCHIVE_MEMBERS))])
    packed(root / "no-samples", [(name, data) for name, data in cut if name.endswith(loss_recovery.MANIFEST)])
    return root


def boxes_of(folder: Path) -> dict[str, Candidate]:
    """Each ring role's box from the case's `boxes.json`, in ring order, a vast box listed at its own address."""
    facts = json.loads((folder / "boxes.json").read_text())
    return {
        role: Candidate(
            label="",
            offer_id=None,
            listed_ip=fact["public_ip"] if fact["host_id"] is not None else None,
            usd_per_hour=0.0,
            usd_per_download_gb=0.0,
            state="answering",
            **fact,
        )
        for role, fact in facts.items()
    }


@pytest.mark.unit
@pytest.mark.assertion("REPRODUCE-9")
@pytest.mark.parametrize(
    ("case", "ended", "began", "place", "into", "refused", "why"),
    [
        (
            "pro-1913",
            "2026-11-27T19:45:10Z",
            ["19:43:47"],
            "Czechia",
            ["11.100.11.71", "11.100.11.76"],
            {153531, 156869},
            "vast host 258806",
        ),
        (
            "pro-169f",
            "2026-11-27T12:57:15Z",
            ["12:56:22"],
            "Czechia",
            ["11.100.3.53", "11.100.3.55"],
            {156601, 157269},
            "vast host 214845",
        ),
        (
            "mimo-720157",
            "2026-11-25T02:58:29Z",
            ["02:56:51"],
            "Czechia",
            ["11.100.8.19"],
            set(),
            "body-4->body-5 58 s",
        ),
        ("mimo-clean", CLEAN, [], "", [], set(), "no hop in TCP loss recovery"),
        ("unreadable", CLEAN, [], "", [], set(), "Not a gzipped file"),
        ("no-archive", CLEAN, [], "", [], set(), "end pull didn't bring it home"),
        ("past-bound", CLEAN, [], "", [], set(), "more than 4194304 B"),
        ("many-members", CLEAN, [], "", [], set(), "more than 1024 members"),
        ("no-samples", CLEAN, [], "", [], set(), "no sample of a connection between the ring's stages"),
    ],
    ids=[
        "three hops into one site stall it",
        "four hops into one site stall it",
        "one lossy hop",
        "no loss",
        "a damaged archive",
        "no archive home",
        "records past their bound",
        "records past the members a record reads",
        "no box samples",
    ],
)
def test_a_short_part_names_the_site_its_hops_lost_packets_into_and_skips_its_machines(  # noqa: PLR0913, PLR0917  # why: the built cases and a row's seven columns
    cases: Path, case: str, ended: str, began: list[str], place: str, into: list[str], refused: set[int], why: str
):
    """A part whose hops into one vast site, from senders on two other sites or more, fell into TCP loss recovery
    tells the user when the loss began and the country of the machines those hops lead into, its record keeps the
    vast host and the addresses they lead into, and the next search skips the ring's machines on that site, and none
    else, from the part's last sample for a day; one lossy hop is told with its seconds kept and nothing skipped. A
    clean end, which the rule can't call lossless, tells the user nothing of the network and its record says no hop
    was in loss recovery; records that don't read within the part's bound, a damaged archive, none home, more members
    than a record reads or no box samples, tell the user nothing either, and the record says why no sample was read.
    Each case notes its record's reason in the run's log, once. A rule that counted a healthy hop's resends, placed the
    loss on one hop's receiver, missed a stalled hop or refused a machine off the site fails here, and so does a reader
    that matched no connection to its stage's ring address, raised on records it can't read or read them past a bound,
    a record that gives one of those reasons for another, a refusal stamped at another instant, a line that shows the
    user an address or an id or claims the network kept its packets, and a reason the log doesn't note."""
    folder = cases / case
    noted: list[str] = []

    found = loss_recovery.ended_short(folder, boxes_of(folder), ROOM_BYTES, lambda _word, text: noted.append(text))

    said, detail = " ".join(found.said), " ".join(found.detail)
    assert (len(found.said), len(found.detail), noted) == (len(began), 1, [*found.detail])
    assert why in detail
    assert CLOCK.findall(said) == CLOCK.findall(detail) == began
    assert place in said
    assert IPV4.findall(said) == ID.findall(said) == []
    assert sorted(set(IPV4.findall(detail))) == into
    assert (
        history.refused_machines(history.read(state_dir()), datetime.fromisoformat(ended) + timedelta(hours=1))
        == refused
    )
    assert (
        history.refused_machines(history.read(state_dir()), datetime.fromisoformat(ended) + timedelta(hours=25))
        == set()
    )
