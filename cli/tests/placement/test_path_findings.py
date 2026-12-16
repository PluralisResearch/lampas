"""The path findings at a run's or a session part's end (RINGRUN-9, RINGRUN-11, SESSION-6): the stages' event records
written through a stage's own sink (`open_sink`), so each event's envelope and fields are the catalog's, in archives
packed as the teardown packs them (`ring_setup.PACK_SCRIPT`), and placement's fake boxes and stand-in vast CLI
(`conftest.py`, `stand_in.py`) for a run and a part, so each box's egress is read by the box tool's own `egress`
command. Each line is checked for what the operator acts on, its outcome, both boxes by role and host, the address
seen and the allowed addresses, never its wording (LP-6).
"""

import dataclasses
import gzip
import io
import math
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path

import msgspec
import pytest
from msgspec import structs

from pluralis.cli import path_findings, ring_part, ring_run, ring_session
from pluralis.cli.box import Box
from pluralis.cli.deadline import Deadline
from pluralis.cli.path_findings import EGRESS, RECORD_BYTES, TEXT_CHARS, Egress, ReadBound, findings
from pluralis.cli.placement import records
from pluralis.cli.placement.seed_records import Candidate
from pluralis.cli.provision import EXIT_FAIL, EXIT_PASS
from pluralis.cli.ring_part import Part, Session
from pluralis.cli.ring_session import Setup
from pluralis.cli.ring_setup import ARCHIVE, EXPORT, PACK_SCRIPT
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE, open_sink

type Event = tuple[EventName, Mapping[str, str | int]]

# why: a V4 Flash ring's three boxes as a placement chose them, by role: placement name, a documentation address (RFC
# 5737) in place of its rented host's public IP, and QUIC port
BOXES = {
    "head": ("c1", "192.0.2.201", 21438),
    "body-1": ("c2", "198.51.100.202", 16147),
    "tail": ("c3", "203.0.113.203", 18390),
}
IDS = {"head": "0a" * 32, "body-1": "0b" * 32, "tail": "0c" * 32}


def check(direction: str, peer: str, seen: str, allowed: str, reason: str = "path_outside_manifest") -> Event:
    """A start check of the link to or from `peer`'s stage, as phase 3a's engine or supervisor records it, naming the
    peer by its endpoint id at either end."""
    fields = {"direction": direction, "peer": IDS[peer], "reason": reason, "local_address": "0.0.0.0:1"}
    return EventName.TRANSPORT_PATH_CHECKED, fields | {"remote_address": seen, "allowed_addresses": allowed}


def left(direction: str, peer: str, seen: str, allowed: str) -> Event:
    """A watchdog's move on the link to or from `peer`'s stage."""
    fields = {"direction": direction, "peer": IDS[peer], "remote_address": seen, "allowed_addresses": allowed}
    return EventName.TRANSPORT_PATH_LEFT, fields | {"incarnation": 1}


def record(role: str, *events: Event) -> bytes:
    """`role`'s stage record as a stage's own sink writes it: a stage process's `engine.process.started` first, or for
    the tail, which runs in the driver's process, a build event from before its correlation ids are bound, as a real
    tail's record holds, then `events`."""
    _, host, port = BOXES[role]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / EVENTS_FILE
        if role == "tail":
            build = {"device": "cuda:0", "capability": "12.0", "arch_list": "sm_120", "kernel_image": "sm_120"}
            open_sink(path).emit(EventName.ENGINE_DEVICE_BOUND, **build)
        sink = open_sink(path, epoch="1", node_run_id=f"run-{role}", ring_id="ring-1")
        if role != "tail":
            started = {"node_id": role, "stage_index": list(BOXES).index(role), "layer_start": 0, "layer_end": 1}
            started |= {"adapter": "quic", "address": f"{IDS[role]}@{host}:{port}"}
            sink.emit(EventName.ENGINE_PROCESS_STARTED, **started)
        for name, fields in events:
            sink.emit(name, **fields)
        return path.read_bytes()


# why: a refused check in each direction, an admitted one, and a move seen at both ends of the tail's hop to the head;
# the tail sees the body's link come from Google's public resolver, a global address no individual holds, since
# the line for an inbound check depends on the address seen being public and RFC 5737's aren't
RECORDS = {
    "head": record(
        "head",
        check("outbound", "body-1", "10.0.4.2:16147", "198.51.100.202"),
        check("inbound", "tail", "203.0.113.203:18390", "203.0.113.203", reason="admitted"),
        left("inbound", "tail", "10.8.0.3:18390", "203.0.113.203"),
    ),
    "body-1": record("body-1"),
    "tail": record(
        "tail",
        check("inbound", "body-1", "8.8.8.8:16147", "198.51.100.202"),
        left("outbound", "head", "10.8.0.2:21438", "192.0.2.201"),
    ),
}
# why: one per hop in ring order: the outcome, the dialler and the acceptor, the address seen and the allowed IPs
LINES = [
    ("refused", "head", "body-1", "10.0.4.2:16147", "198.51.100.202"),
    ("refused", "body-1", "tail", "8.8.8.8:16147", "198.51.100.202"),
    ("failed", "tail", "head", "10.8.0.2:21438", "192.0.2.201"),
]


def packed(tmp_path: Path, records: Mapping[str, bytes], on_boxes: tuple[str, ...], streamed: int = -5) -> list[Path]:
    """Each box's archive as the teardown packs it (PACK_SCRIPT), from a home holding what that box holds: a stage's
    record in its own box's folder for each role `on_boxes` names, and on the tail the tail's own record and every
    other stage's as the driver keeps it, the copy taken at its stop for a role `on_boxes` names beside the streamed
    copy, the record's first `streamed` bytes, cut inside its last line as a pull mid-write leaves it."""
    for role, data in records.items():
        driver = tmp_path / "tail/ring/out/main/ring" / role
        driver.mkdir(parents=True)
        if role == "tail":
            (driver / "events.jsonl").write_bytes(data)
            continue
        (driver / "events.streamed.jsonl").write_bytes(data[:streamed])
        for folder in [tmp_path / role / "ring/out" / role / "main-1", driver / "record"] if role in on_boxes else []:
            folder.mkdir(parents=True)
            (folder / "events.jsonl").write_bytes(data)
    homes = [tmp_path / role for role in BOXES]
    for home in homes:
        home.mkdir(exist_ok=True)
        subprocess.run([sys.executable, "-c", PACK_SCRIPT], env=os.environ | {"HOME": str(home)}, check=False)
    return [home / EXPORT / ARCHIVE for home in homes]


@dataclasses.dataclass(frozen=True)
class Ring:
    """The ring's boxes by role, as the launcher holds them."""

    boxes: Mapping[str, ring_run.RingBox]


def ring_of(tmp_path: Path) -> Ring:
    """The ring's three boxes."""
    boxes = {}
    for role, (name, host, port) in BOXES.items():
        candidate = Candidate(
            name=name,
            label=f"erfan-place-0-{name}",
            offer_id=None,
            instance_id=None,
            host_id=None,
            machine_id=None,
            location="Texas, US",
            listed_ip=host,
            usd_per_hour=1.0,
            usd_per_download_gb=0.0,
            state="answering",
            public_ip=host,
            udp_ports={str(port): port},
        )
        box = Box(host=host, port=22, run_dir=tmp_path)
        boxes[role] = ring_run.RingBox(role=role, candidate=candidate, box=box)
    return Ring(boxes=boxes)


def named(line: str, role: str) -> bool:
    """Whether `line` names the box of `role` by its role and host."""
    return f"{role} " in line and BOXES[role][1] in line


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-9")
@pytest.mark.parametrize(
    ("records", "on_boxes", "streamed", "cut_role"),
    [
        (RECORDS, tuple(BOXES), -5, None),
        (RECORDS, tuple(BOXES), 10, None),
        (RECORDS | {"head": RECORDS["head"][:-9]}, tuple(BOXES), -5, "head"),
        (RECORDS, ("body-1", "tail"), -5, "head"),
    ],
    ids=[
        "every-copy-of-every-record",
        "streamed-copies-cut-in-their-first-line",
        "a-record-a-kill-cut",
        "a-stage-whose-only-copy-home-is-streamed",
    ],
)
def test_a_runs_path_findings_are_said_once_each_naming_both_boxes_of_the_hop(
    tmp_path, records, on_boxes, streamed, cut_role
):
    """Each stage's record in its box's archive and in the tail's, as the driver's copy beside its streamed copy, with
    a refused check in each direction and a move at both ends of one hop: one line per hop in ring order, each in rule
    19's shape with its outcome, both boxes by role and host, the address seen and the allowed IPs, and no more when
    the streamed copies beside the driver's are cut inside their first line; a record a KILL cut, or a stage whose
    only copy home is its streamed one, gives one more line naming that box and the record. A renderer that read every
    copy would say each finding three times, one that stopped at a cut line would lose the run's records, one that
    named a streamed prefix of a whole copy would report damage that isn't there, and one that never read a streamed
    copy would lose a lost box's findings."""
    archives = packed(tmp_path, records, on_boxes, streamed)

    said = findings(archives, ring_of(tmp_path), tmp_path / EGRESS, ending="run")

    assert len(said) == len(LINES) + (cut_role is not None)
    for line, (outcome, dialler, acceptor, seen, allowed) in zip(said, LINES, strict=False):
        assert line.startswith(f"{outcome}: "), line
        assert line.count("; ") == 1, line
        assert named(line, dialler), line
        assert named(line, acceptor), line
        assert seen in line, line
        assert allowed in line, line
    if cut_role is not None:
        assert said[-1].startswith("failed: "), said[-1]
        assert named(said[-1], cut_role), said[-1]
        assert f"{cut_role}/" in said[-1], said[-1]


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-9")
@pytest.mark.parametrize(
    ("tail", "action_names"),
    [
        (record("tail", check("inbound", "body-1", "10.0.4.3:16147", "198.51.100.202")), "tail"),
        (record("tail"), None),
    ],
    ids=["an-acceptor-that-sees-a-private-address", "nothing-refused-or-moved"],
)
def test_an_acceptor_that_sees_a_private_address_is_the_box_its_line_drops(tmp_path, tail, action_names):
    """The tail refuses the body's link from a private address: its provider rewrites incoming sources, so the line's
    action names the tail and not the body, which did nothing wrong; records with nothing refused or moved give no
    line. A line that told the operator to fix the body would send the ring back with the same tail."""
    nothing = {role: record(role) for role in BOXES}
    archives = packed(tmp_path, nothing | {"tail": tail}, tuple(BOXES))

    said = findings(archives, ring_of(tmp_path), tmp_path / EGRESS, ending="run")

    assert len(said) == (action_names is not None)
    for line in said:
        action = line.split("; ")[1]
        assert line.startswith("refused: "), line
        assert "10.0.4.3:16147" in line, line
        assert named(action, "tail"), line
        assert not named(action, "body-1"), line


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-9")
def test_a_records_lines_that_dont_decode_are_named_and_never_raised(tmp_path):
    """The head's record ends with a refused start check whose reason is one past TEXT_CHARS, an event whose
    `node_run_id` holds a byte that isn't UTF-8 and one nested 10,000 deep, and the body's only copy home is a streamed
    one holding no event: one line names the head's record, one the body's streamed copy, and nothing raises. A reader
    that caught only msgspec's DecodeError would crash the run's end and lose its exit status; one that kept a text of
    any length would let an archive's few kept events hold the 4 GiB it's read to; one that dropped a streamed copy
    with no event would lose the only sign of a lost box's record."""
    nested = b'{"event_name": "x", "offset": 10, "junk": ' + b"[" * 10_000 + b"]" * 10_000 + b"}\n"
    too_long = check("outbound", "body-1", "10.0.4.2:16147", "198.51.100.202", reason="x" * (TEXT_CHARS + 1))
    bad_head = record("head", too_long) + b'{"event_name": "x", "node_run_id": "\xff", "offset": 9}\n' + nested
    stage_records = {"head": bad_head, "body-1": b"\x00 not an event\n" * 2, "tail": record("tail")}

    archives = packed(tmp_path, stage_records, ("head", "tail"))
    said = findings(archives, ring_of(tmp_path), tmp_path / EGRESS, ending="run")

    assert [line.startswith("failed: ") for line in said] == [True, True]
    assert named(said[0], "head"), said[0]
    assert "body-1/events.streamed.jsonl" in said[1], said[1]


def unpacked_archive(tmp_path: Path, kind: str) -> Path:
    """An archive no teardown packed: an xz one cut short, bytes that aren't an archive, a gzip one whose record says
    it holds more than RECORD_BYTES, or a PAX one whose record's sparse size isn't a number."""
    archive = tmp_path / ARCHIVE
    if kind == "xz":
        with tarfile.open(archive, "w:xz") as packing:
            member = tarfile.TarInfo("out/head/main-1/events.jsonl")
            member.size = len(RECORDS["head"])
            packing.addfile(member, io.BytesIO(RECORDS["head"]))
        archive.write_bytes(archive.read_bytes()[:-24])
    elif kind == "bytes":
        archive.write_bytes(b"not an archive")
    elif kind == "pax":
        with tarfile.open(archive, "w:gz", format=tarfile.PAX_FORMAT) as packing:
            member = tarfile.TarInfo("out/head/main-1/events.jsonl")
            member.size, member.pax_headers = len(RECORDS["head"]), {"GNU.sparse.size": "abc"}
            packing.addfile(member, io.BytesIO(RECORDS["head"]))
    else:
        member = tarfile.TarInfo("out/head/main-1/events.jsonl")
        member.size = RECORD_BYTES + 1
        archive.write_bytes(gzip.compress(member.tobuf()))
    return archive


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-9")
@pytest.mark.parametrize(
    ("kind", "names"),
    [
        ("xz", [ARCHIVE]),
        ("bytes", [ARCHIVE]),
        ("too-big", ["out/head/main-1/events.jsonl", ARCHIVE]),
        ("pax", [ARCHIVE]),
    ],
    ids=["an-xz-archive-cut-short", "bytes-that-arent-an-archive", "a-record-past-record-bytes", "a-pax-sparse-size"],
)
def test_an_archive_the_teardown_didnt_pack_is_named_and_never_raised(tmp_path, kind, names):
    """An archive in another compression cut short, bytes that aren't an archive, a record that says it's past
    RECORD_BYTES and a PAX header whose sparse size isn't a number each give failed lines naming what wasn't read, and
    nothing raises. A reader that let the archive's
    own decoder raise would lose the run's exit status after its boxes were released."""
    said = findings([unpacked_archive(tmp_path, kind)], ring_of(tmp_path), tmp_path / EGRESS, ending="run")

    assert [line.startswith("failed: ") for line in said] == [True] * len(names)
    assert [name for name in names if not any(name in line for line in said)] == []


NAMES = ("b1", "b2", "b3")
# why: the body's watchdog closing its link from the head on a move the head's traced IP doesn't admit
MOVE = (left("inbound", "head", "10.8.0.4:7000", "127.0.0.1"),)
# why: a documentation address the trace stand-in never answers with, so a manifest naming it puts a box elsewhere
ELSEWHERE = "198.51.100.20"


def finding_lines(said: str) -> list[str]:
    """The operator's lines, past their times, that give an outcome."""
    lines = [line.split(" ", 1)[1] for line in said.splitlines() if " " in line]
    return [line for line in lines if line.startswith(("failed: ", "refused: "))]


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-11")
@pytest.mark.parametrize(
    ("manifest", "status"), [({"b2": ELSEWHERE}, EXIT_FAIL), ({}, EXIT_PASS)], ids=["moved", "every-box-traced"]
)
def test_a_runs_end_fails_on_a_box_whose_egress_left_its_traced_ip(
    fake_net, tmp_path, trace_url, capsys, manifest, status
):
    """A run whose driver exits 0 on the fake boxes, each box's trace seeing it at 127.0.0.1: a box whose manifest
    names another IP fails the run with one line naming it and both IPs, and every box is released as a passing run's
    are; with every box on its traced IP, no line and exit 0. A run that never compared would pass hops whose box left
    its address."""
    net = fake_net(list(NAMES))
    placed = ring_run.placed_ring(net.placed(tmp_path / "vast", trace_url=trace_url).resolve())
    boxes = dict(placed.boxes)
    for role, box in placed.boxes.items():
        if box.candidate.name in manifest:
            moved = structs.replace(box.candidate, public_ip=manifest[box.candidate.name])
            boxes[role] = dataclasses.replace(box, candidate=moved)
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / "commit.bundle").write_bytes(b"bundle")
    work = ring_run.Work(setup="mkdir -p ring/mailbox ring/out", driver="true", workload=run_dir / "commit.bundle")

    ended = ring_run.serve_and_release(
        dataclasses.replace(placed, boxes=boxes), run_dir, work, "vastai", gate_connects=1, pause_s=0.0
    )

    lines = finding_lines(capsys.readouterr().out)
    assert (ended, net.listed(tmp_path / "vast")) == (status, [5555])
    assert len(lines) == len(manifest)
    for line in lines:
        assert line.startswith("failed: b2"), line
        assert ELSEWHERE in line, line
        assert "127.0.0.1" in line, line


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-11")
def test_a_box_that_never_answers_the_egress_check_is_named_once_its_bound_ends(fake_net, tmp_path, trace_url):
    """The body's box hangs 30 s on the check and the placement's deadline is a second and a half away: the check ends
    there, with the body written as unanswered and not as moved, so the run keeps its driver's status, and its line
    names the box. A check without the bound would hold the run, and its boxes' bill, on a box that never answers."""
    net = fake_net(list(NAMES))
    placed = ring_run.placed_ring(net.placed(tmp_path / "vast", trace_url=trace_url).resolve())
    now, clock = time.time(), time.monotonic()
    due = Deadline(hours=placed.seed.hours, utc=math.floor(now + 1.5), monotonic=clock + 1.5)
    (net.homes["b2"] / "stall").write_text("egress 30\n", encoding="utf-8")
    egress = tmp_path / EGRESS

    moved = path_findings.egress_at_end(dataclasses.replace(placed, deadline=due), egress)

    took_s, lines = time.monotonic() - clock, path_findings.egress_lines(egress, "run")
    seen = msgspec.json.decode(egress.read_bytes(), type=dict[str, Egress])["body-1"]
    assert (moved, took_s < 10.0) == (frozenset(), True)
    assert (seen.seen, bool(seen.why)) == (None, True)
    assert [line.startswith("failed: b2") for line in lines] == [True]


def session_on(place_dir: Path, tmp_path: Path) -> Path:
    """The run folder of a session set up on the boxes `place_dir` placed."""
    run_dir = (tmp_path / "session").resolve()
    run_dir.mkdir()
    (run_dir / "commit.bundle").write_bytes(b"bundle")
    setup = Setup(script="mkdir -p ring/mailbox ring/out", stages={}, session=Session(draft_length=3, commit="c0ffee"))
    placed = ring_run.placed_ring(place_dir)
    assert ring_session.session_set_up(placed, run_dir, setup, vastai="vastai", pause_s=0.0, connects=1) == 0
    return run_dir


@pytest.mark.model
@pytest.mark.assertion("SESSION-6")
@pytest.mark.parametrize(
    ("trace", "body", "said"),
    [
        ("trace_url", MOVE, [("the link from", "head", "body-1", "10.8.0.4:7000")]),
        ("moved_trace_url", (), [(" sent from ", name, "127.0.0.1", "192.0.2.77") for name in NAMES]),
    ],
    ids=["a-body-stage-whose-link-moved", "boxes-seen-elsewhere-at-the-parts-end"],
)
def test_a_parts_end_says_its_path_findings_and_fails_on_a_box_seen_elsewhere(
    fake_net, tmp_path, request, capsys, trace, body, said
):
    """A part on a session set up, whose body stage recorded a move in the driver's copy of its record in the part's
    archive, ends with exit 1 and says the watchdog's line naming the head and the body; a part whose boxes are seen
    leaving from another IP at its end ends with exit 1 and says each box's egress line. A part that read neither
    would pass a hop its link or its box left."""
    net = fake_net(list(NAMES))
    place_dir = net.placed(tmp_path / "vast", trace_url=request.getfixturevalue(trace)).resolve()
    run_dir = session_on(place_dir, tmp_path)
    driver = net.homes["b3"] / "ring/out/x1/main/ring"
    for role, data in [("head", record("head")), ("body-1", record("body-1", *body))]:
        (driver / role / "record").mkdir(parents=True)
        (driver / role / "record/events.jsonl").write_bytes(data)
    part = Part(
        name="x1", script="exit 1\n" if body else "true\n", inputs={"workload.jsonl": run_dir / "commit.bundle"}
    )
    capsys.readouterr()

    status = ring_session.ran(place_dir, run_dir, part, vastai=None, connects=1)

    lines = finding_lines(capsys.readouterr().out)
    assert status == EXIT_FAIL
    assert len(lines) == len(said)
    for line, words in zip(lines, said, strict=True):
        assert line.startswith("failed: "), line
        assert [word for word in words if word not in line] == [], line


@pytest.mark.model
@pytest.mark.assertion("SESSION-6")
def test_a_part_asked_again_after_its_end_keeps_the_egress_its_first_end_read(
    fake_net, tmp_path, trace_url, moved_trace_url
):
    """A sent part whose boxes an end read as seen elsewhere into its egress.json, stopped before its state said it
    ended, is asked again once the trace sees every box home: it still ends with exit 1, and its egress.json is the
    first read's. A replay that read the egress again would pass a part whose boxes left their addresses."""
    place_dir = fake_net(list(NAMES)).placed(tmp_path / "vast", trace_url=moved_trace_url).resolve()
    run_dir = session_on(place_dir, tmp_path)
    placed, egress = ring_run.placed_ring(place_dir), run_dir / "parts/x1" / EGRESS
    part = Part(name="x1", script="true\n", inputs={"workload.jsonl": run_dir / "commit.bundle"})
    assert ring_part.sent_part(placed, run_dir, part, ring_part.read_session(run_dir), connects=1) == EXIT_PASS
    assert path_findings.egress_at_end(placed, egress)
    first = egress.read_bytes()
    host_check = records.read(place_dir, records.CHECK, records.Check)
    records.write(place_dir, records.CHECK, structs.replace(host_check, trace_url=trace_url))

    status = ring_session.ran(place_dir, run_dir, part, vastai=None, connects=1)

    assert (status, egress.read_bytes()) == (EXIT_FAIL, first)


# why: a record of a build event alone, which holds no finding, as the records past an archive's bound are
BUILD = record("tail")
HEAD_BYTES = len(RECORDS["head"])
# why: the body's record, its start and then a refusal of its link to the tail, as an archive's last record, so a
# bound that stops inside it keeps the start and never says the refusal
LATE = record("body-1", check("outbound", "tail", "10.0.4.9:18390", "203.0.113.203"))


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-9")
@pytest.mark.parametrize(
    "bound",
    [
        ReadBound(record_bytes=HEAD_BYTES, records=2),
        ReadBound(record_bytes=HEAD_BYTES, archive_bytes=HEAD_BYTES + len(BUILD)),
        ReadBound(record_bytes=HEAD_BYTES, kept_events=7),
    ],
    ids=["past-its-records", "past-its-bytes", "past-its-kept-events-inside-a-record"],
)
def test_an_archive_past_its_bound_is_read_to_the_bound_and_named(tmp_path, bound):
    """An archive of the head's record, its refusal and its move, a member one byte past the bound's record bytes, a
    build record and the body's record of its start and a refusal, read within two records, within the head's record
    and the build record in bytes, or within seven kept events, the head's stage run and four events and the body's
    stage run and start: the head's two lines, one naming the member past its bytes, and one naming the rest of the
    archive as unread, never the body's refusal. A reader with no bound on an archive would let a box hold the run's
    end on records no stage wrote, one that counted a member it skipped against the archive would leave the records
    after it unread, and one that counted kept events only between records would keep every path line of one record."""
    archive = tmp_path / ARCHIVE
    with tarfile.open(archive, "w:gz") as packing:
        for index, data in enumerate([RECORDS["head"], bytes(HEAD_BYTES + 1), BUILD, LATE]):
            member = tarfile.TarInfo(f"out/head/main-{index}/events.jsonl")
            member.size = len(data)
            packing.addfile(member, io.BytesIO(data))

    said = findings([archive], ring_of(tmp_path), tmp_path / EGRESS, ending="run", bound=bound)

    assert [line.split(":")[0] for line in said] == ["refused", "failed", "failed", "failed"]
    assert named(said[0], "head"), said[0]
    assert named(said[1], "head"), said[1]
    assert "main-1/events.jsonl" in said[2], said[2]
    assert str(archive) in said[3], said[3]
    assert "main-3" not in said[3], said[3]
