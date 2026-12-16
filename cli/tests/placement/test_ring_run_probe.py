"""The probe ring as a run's preflight and a session's part (PROBE-2, PROBE-6, RINGRUN-10, SESSION-7, SESSION-8):
placement's fake boxes and stand-in vast CLI (`conftest.py`, `stand_in.py`), with stand-in AWS and GCP CLIs for a ring
on cloud boxes, each box's `ring-probe` a short script that prints a ready line, waits for its go file and leaves the
record a real probe ring wrote on loopback (`probe_records/`, whose README says how each case is recorded), so no box
builds anything. The starts, polls, go files, proofs,
copies, stop and teardown are the launcher's own code.
"""

import contextlib
import dataclasses
import http.server
import itertools
import os
import re
import secrets
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import override

import msgspec
import pytest

from pluralis.cli import ring_part, ring_probe, ring_run, ring_session
from pluralis.cli.box import SEND_TRIES, Box
from pluralis.cli.path_findings import EGRESS, Egress
from pluralis.cli.probe_spans import HopSpans, HopTransport, Spans
from pluralis.cli.provision import EXIT_FAIL, EXIT_NOT_RENTED, EXIT_PASS
from pluralis.cli.rental import PreconditionError, copy_problems
from pluralis.cli.ring_args import parse_session_arguments
from pluralis.cli.ring_part import Session
from pluralis.cli.ring_session import Setup
from pluralis.cli.ring_setup import OUT, PROBE_BINARY
from pluralis.contracts.transports import RING_TRANSPORT
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID, PRO_0813_ID
from pluralis.engine.plugins.mimo_v2.config import MIMO_V2_TINY_ID

NAMES = ("b1", "b2", "b3")
PROBE_ROLES = ("head", "body", "tail")
ROLES = ("head", "body-1", "tail")
RECORDS = Path(__file__).parent / "probe_records"
# why: a documentation address, which no fake box is traced to
MOVED = "192.0.2.9"
SETUP = "mkdir -p ring/mailbox ring/out"
DRIVER = "touch ring/out/driver-ran"
# why: each box's probe's endpoint id, so a go file shows whose address it holds
IDS = {"b1": "0a", "b2": "0b", "b3": "0c"}
# why: each box's predecessor and successor on the ring b1, b2, b3, and on it run tail to head
# why: a ring box's failed call asked again 50 ms later, so a row whose send fails every try ends fast
AGAIN_S = 0.05
NEIGHBOURS = {"b1": ("b3", "b2"), "b2": ("b1", "b3"), "b3": ("b2", "b1")}
REVERSED = {"b1": ("b2", "b3"), "b2": ("b3", "b1"), "b3": ("b1", "b2")}
# why: a probe as the launcher starts it, which takes the adapter, role and records folder it is given, notes the
# adapter in its records folder, prints a ready line with its box's endpoint id at an address no peer dials, waits for
# its go file and then leaves its role's recorded record there after the delay its box names, exiting with the exit
# status its box names; a box that names a status in `unready` has its probe exit with it before the ready line, as one
# whose port a leftover probe holds does. Run with no words, it does nothing, as the kept program's first run asks
PROBE = r"""#!/usr/bin/env bash
set -eu
[ $# -gt 0 ] || exit 0
while [ $# -gt 0 ]; do
  case $1 in
    --adapter) adapter=$2; shift 2;; --role) role=$2; shift 2;; --records) records=$2; shift 2;; *) shift;;
  esac
done
[ ! -e "$HOME/probe-case/unready" ] || exit "$(cat "$HOME/probe-case/unready")"
mkdir -p "$records"
echo "$adapter" > "$records/adapter"
echo "ready $(cat "$HOME/probe-case/id")@127.0.0.1:1"
until [ -e "$records/go" ]; do sleep 0.02; done
sleep "$(cat "$HOME/probe-case/delay")"
cp "$HOME/probe-case/$role.jsonl" "$records/probe.jsonl"
exit "$(cat "$HOME/probe-case/$role.exit")"
"""


@pytest.fixture
def probes(kept_program: Callable[[str, str], Path]) -> Callable[..., None]:
    """Make every box's probe PROBE, linked to its kept program, with its box's endpoint id, its record the role's it
    runs in the recorded `case` and its exit status that role's in `exits`, head, body and tail, after `delay_s`; each
    box holds every role's, so a ring run tail to head finds its own."""
    program = kept_program("ring-probe", PROBE)

    def make(net, case: str, exits: tuple[int, int, int], *, delay_s: float = 0.0) -> None:
        for name in NAMES:
            home = net.homes[name]
            binary = home / PROBE_BINARY
            binary.parent.mkdir(parents=True, exist_ok=True)
            binary.symlink_to(program)
            folder = home / "probe-case"
            folder.mkdir(exist_ok=True)
            for role, status in zip(PROBE_ROLES, exits, strict=True):
                (folder / f"{role}.jsonl").write_bytes((RECORDS / case / f"{role}.jsonl").read_bytes())
                (folder / f"{role}.exit").write_text(f"{status}\n", encoding="utf-8")
            (folder / "delay").write_text(f"{delay_s}\n", encoding="utf-8")
            (folder / "id").write_text(f"{IDS[name]}\n", encoding="utf-8")

    return make


def flash_run(net, tmp_path: Path, stages: dict[str, str]) -> tuple[Path, ring_run.Work]:
    """V4 Flash's placement on the three fake boxes, the run's folder with its bundle, and the run's work with the
    stage scripts given and Flash's probe load."""
    place_dir = net.placed(tmp_path / "vast", model_id=FLASH_0731_ID)
    workload = tmp_path / "workload.jsonl"
    workload.write_text('{"id": "r1"}\n', encoding="utf-8")
    run_dir = tmp_path / "ring"
    run_dir.mkdir()
    (run_dir / "commit.bundle").write_bytes(b"bundle")
    work = ring_run.Work(setup=SETUP, driver=DRIVER, workload=workload, stages=stages, probe=ring_probe.FLASH)
    return place_dir, work


def go_file(net, name: str, neighbours: dict[str, tuple[str, str]] = NEIGHBOURS) -> str:
    """The go file the probe on box `name` should get on a placement of the seed's default transport: its
    predecessor's then its successor's endpoint id, as `neighbours` names them, at that box's public address and the
    host port its provider maps to its port for the ring's link (`FakeNet.link`), as the box's stage is dialled."""
    lines = []
    for neighbour in neighbours[name]:
        _, public = net.link(neighbour)
        lines.append(f"{IDS[neighbour]}@{net.candidates[neighbour].public_ip}:{public}\n")
    return "".join(lines)


def running(marker: str) -> bool:
    """Whether a process whose command line holds `marker` runs on this machine."""
    return subprocess.run(["pgrep", "-f", marker], capture_output=True, check=False).returncode == 0


@pytest.mark.unit
@pytest.mark.assertion("PROBE-2")
@pytest.mark.parametrize(
    ("load", "stages", "by_k"),
    [
        pytest.param(
            ring_probe.FLASH, 3, {5: ("53", "619+196608", "634+262144", "366+0")}, id="flash-on-three-stages"
        ),
        pytest.param(
            ring_probe.PRO,
            11,
            {3: ("139", "1213+229376", "1242+458752", "352+0"), 5: ("139", "1227+344064", "1242+458752", "366+0")},
            id="pro-on-eleven-stages",
        ),
        pytest.param(
            ring_probe.FLASH_DECODE, 3, {5: ("53", "619+196608", "574+0", "366+0")}, id="flash-decode-on-three-stages"
        ),
        pytest.param(
            ring_probe.PRO_DECODE,
            11,
            {3: ("139", "1213+229376", "1182+0", "352+0"), 5: ("139", "1227+344064", "1182+0", "366+0")},
            id="pro-decode-on-eleven-stages",
        ),
        pytest.param(ring_probe.PRO_W6, 3, {5: ("139", "1227+344064", "none", "none")}, id="pro-w6-on-three-boxes"),
        pytest.param(ring_probe.PRO_W1, 3, {5: ("139", "1191+57344", "none", "none")}, id="pro-w1-on-three-boxes"),
        pytest.param(ring_probe.PRO_W32, 3, {5: ("139", "none", "1414+1835008", "none")}, id="pro-w32-on-three-boxes"),
        pytest.param(
            ring_probe.PRO_MIX, 3, {5: ("139", "1227+344064", "1414+1835008", "none")}, id="pro-mix-on-three-boxes"
        ),
        pytest.param(ring_probe.BULK, 3, {5: ("bulk", "1413+1835008", "none", "none")}, id="bulk-on-three-boxes"),
        pytest.param(ring_probe.FLASH_W6, 4, {5: ("53", "619+196608", "none", "none")}, id="flash-w6-on-four-boxes"),
        pytest.param(ring_probe.FLASH_W1, 3, {5: ("53", "583+32768", "none", "none")}, id="flash-w1-on-three-boxes"),
        pytest.param(
            ring_probe.FLASH_W32, 3, {5: ("53", "none", "806+1048576", "none")}, id="flash-w32-on-three-boxes"
        ),
        pytest.param(
            ring_probe.FLASH_MIX, 3, {5: ("53", "619+196608", "806+1048576", "none")}, id="flash-mix-on-three-boxes"
        ),
        pytest.param(ring_probe.MIMO_W8, 3, {7: ("125", "1112+196608", "none", "none")}, id="mimo-w8-on-three-boxes"),
        pytest.param(ring_probe.MIMO_W1, 3, {7: ("125", "1063+24576", "none", "none")}, id="mimo-w1-on-three-boxes"),
        pytest.param(ring_probe.MIMO_W6, 3, {7: ("125", "1098+147456", "none", "none")}, id="mimo-w6-on-three-boxes"),
        pytest.param(
            ring_probe.MIMO_W32, 3, {7: ("125", "none", "1288+786432", "none")}, id="mimo-w32-on-three-boxes"
        ),
        pytest.param(
            ring_probe.MIMO_MIX, 3, {7: ("125", "1112+196608", "1288+786432", "none")}, id="mimo-mix-on-three-boxes"
        ),
    ],
)
def test_a_probe_load_sends_the_frames_a_stage_of_its_model_writes_at_its_k(tmp_path, load, stages, by_k):
    """Each load gives its probes the frames a stage writes, each as its header's and its payload's bytes after the 14
    B prefix, at the largest header, whose row starts at the served context's end less its positions, six digits at
    262,144 positions where 8,192 had four. Flash on three stages at K = 5: a decode frame of 6 positions of four
    streams of 4,096 bf16 values (196,608 B) behind a 619 B header with two stamps, its row's `tap_count` 14 B of it
    (PLACE-3, 197,241 B whole); a prefill frame of 8 positions (262,144 B) behind a header 15 B longer, two more
    six-digit token ids with their commas and `prefill` one letter longer than `decode`; and the 366 B header of the
    plan frame. Pro on eleven stages, four streams of 7,168 (57,344 B a position) and eight stamps more at 76 B each:
    at K = 3, 229,376 B behind 605 + 608 B of header, and at K = 5, 344,064 B behind 619 + 608 B; its prefill frame
    458,752 B behind 634 + 608 B. The decode loads' prefill frame has no positions, so it is a header 45 B shorter than
    the decode frame's at K = 5: its six token ids and their commas (41 B) and five digits of the tensor's byte length
    gone, one letter of `prefill` more; 574 B for Flash and 1,182 B for Pro. The loads that stand in for Pro's served
    ring size at its eleven stages and K = 5 on a three-box probe ring, and send no plan frame, so the closing hop
    carries their frames: the cross-cloud ring's frame table (its prereg, section 3) puts the served decode frame at
    1,225 B of prefix and header and 344,064 of payload, one position's at 1,189 and 57,344, and the 32-position prompt
    chunk at 1,411 and 1,835,008, at its 8,192 positions, 2 B more each here and 14 B more for the row's `tap_count`,
    15 at 32 positions, on the prefill stream for `pro-w32` and beside the decode frame in `pro-mix`; `bulk` sends
    32-position decode frames back to back, a header one byte shorter than the chunk's. The loads that stand in for
    Flash's served ring size at its three stages and K = 5 and send no plan frame, on a four-box probe ring as on
    three: the frame table puts the served decode frame at 617 B of prefix and header and 196,608 of payload, one
    position's at 581 and 32,768, and the 32-position prompt chunk at 803 and 1,048,576, 2 B more each here and the
    `tap_count`'s 14 or 15, on the prefill stream for `flash-w32` and beside the decode frame in `flash-mix`. The loads
    that stand in for MiMo's served ring size at its eight stages and K = 7, a hidden row and a running sum of DFlash's
    taps of 6,144 bf16 values each a position (24,576 B), two tensors, and send no plan frame: 196,608 B of payload
    behind a 1,112 B header at 8 positions, 24,576 behind 1,063 at one, 147,456 behind 1,098 at 6 and the 32-position
    prompt chunk's 786,432 behind 1,288, each header by an independent sorted, compact json.dumps with seven stamps,
    both tensors' descriptors and the row's `tap_count`, on the prefill stream for `mimo-w32` and beside the decode
    frame in `mimo-mix`. Every K in a load's row is its own; a K with no row here fails. A load sized at K positions,
    without the streams or MiMo's taps, without the header, at another model's frames or at the probe ring's three
    boxes, or with its chunk on the decode stream, would load each hop with frames the ring never sends, and a decode
    load with a prefill frame of any position would lift the pace its decode frames leave at."""
    box = Box(host="203.0.113.1", port=22, run_dir=tmp_path)
    seat = ring_probe.Seat(role="head", name="b1", box=box, bind="0.0.0.0:7000", advertise=None, adapter="tls")
    pace, decode, prefill, plan = by_k[load.draft_length]

    script = ring_probe.probe_script(seat, 0, stages, load, 180, "ring/out/probe/head")

    assert f"--round-ms {pace} " in script
    assert f"--decode {decode} --prefill {prefill} --plan {plan}" in script


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-10")
@pytest.mark.parametrize(
    ("case", "exits", "line", "driven", "dropped"),
    [
        pytest.param(
            "body-killed",
            (1, 137, 1),
            "failed: the probe ring's hop from b2 to b3 closed after 92 rounds (timed_out); the run stopped before "
            "its ring, so place it again without b2 or b3",
            False,
            0,
            id="a-closed-link-stops-the-run",
        ),
        pytest.param(
            "path-refused",
            (1, 1, 1),
            "refused: b2 sees the link from b1 as coming from 127.0.0.1:58580, a private address, so b2's provider "
            "rewrites the source of incoming packets; place the ring without b2",
            False,
            0,
            id="a-link-its-start-check-refused-stops-the-run",
        ),
        pytest.param(
            "clean",
            (0, 143, 0),
            "failed: the probe ring's probe on b2 exited 143 after a clean part; the run stopped before its ring, so "
            "place it again without b2",
            False,
            0,
            id="a-probe-ended-by-a-signal-stops-the-run",
        ),
        pytest.param("clean", (0, 0, 0), None, True, 0, id="a-clean-ring-lets-the-driver-run"),
        pytest.param(
            "clean",
            (0, 0, 0),
            None,
            True,
            SEND_TRIES,
            id="every-try-of-a-probes-script-send",
            marks=pytest.mark.assertion("RINGRUN-1"),
        ),
    ],
)
def test_a_probe_ring_beside_the_stage_setup_decides_whether_the_ring_starts(  # noqa: PLR0913, PLR0917  # why: four fixtures and a row's five columns
    fake_net, probes, tmp_path, capsys, case, exits, line, driven, dropped
):
    """The probe ring runs beside a stage setup that would take 30 s, on a placement of the seed's default transport,
    TLS: each probe starts on TLS, given its neighbours' endpoint ids at their public addresses and the host ports
    mapped to their TCP ring ports. With the records of a ring whose body died, of a ring whose body's start check
    refused the head's link, or of a clean ring whose body's probe a SIGTERM ended (143) with no stop set, the run
    stops before its driver well inside that setup, says the probe's line once, the start check's own for the refusal,
    and neither the setup's status line nor a deadline line, and the teardown leaves no setup script running on any
    box. With a clean ring's records, the driver runs once the setup ends, also when every try of the body's probe
    script send fails with ssh's 255 and the send is sent again. A launcher that started the ring past a closed link,
    a refused one or a killed probe, sent a probe the wrong neighbours, their private addresses or another transport's
    ports, started it on another transport than the ring's, waited out the setup first, left a box's setup running or
    said lines that aren't true would bill a ring that can't serve, or time its hops on a transport it doesn't run, and
    one that took a send whose every try failed for the probe's end would stop a ring whose link only dropped."""
    net = fake_net(list(NAMES))
    # why: a setup's sleep of its own length, which no other process on this machine runs, so its process is found
    marker = f"sleep {30 if not driven else 0}.0{secrets.randbelow(10**5):05d}"
    place_dir, work = flash_run(net, tmp_path, dict.fromkeys(ROLES, marker))
    probes(net, case, exits)
    placed = ring_run.placed_ring(place_dir)
    quick = {
        role: dataclasses.replace(ring_box, box=dataclasses.replace(ring_box.box, backoff_s=lambda _: AGAIN_S))
        for role, ring_box in placed.boxes.items()
    }
    drop = net.homes["b2"] / "drop"
    drop.write_text(f"probe-body-1.sh {dropped}", encoding="utf-8")
    start = time.monotonic()

    status = ring_run.serve_and_release(
        dataclasses.replace(placed, boxes=quick), tmp_path / "ring", work, "vastai", gate_connects=1, pause_s=0.0
    )
    said = capsys.readouterr().out

    assert status == (EXIT_PASS if driven else EXIT_FAIL)
    assert drop.read_text(encoding="utf-8").split()[-1] == "0"
    assert ("the driver ended with exit status 0" in said) == driven
    for name, role in zip(NAMES, ROLES, strict=True):
        folder = net.homes[name] / OUT / "probe" / role
        assert (folder / "adapter").read_text(encoding="utf-8") == f"{RING_TRANSPORT}\n"
        assert (folder / "go").read_text(encoding="utf-8") == go_file(net, name)
    if line is not None:
        assert said.count(line) == 1
        assert "the GPU stages' setup, exit status" not in said
        assert "the rental's deadline passed" not in said
        assert time.monotonic() - start < 20
        assert not running(marker)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-10")
def test_a_failed_stage_setup_ends_the_probe_rings_wait(fake_net, probes, tmp_path, capsys):
    """The body's stage setup exits 1 while every probe still runs its rounds, for 30 s: the setup's status line is
    said, the run stops well inside the probes' rounds with no probe line, the driver never runs, and the teardown
    leaves no probe running. A probe ring that kept the run waiting past a failed setup, or outlived it, would bill
    the ring for nothing."""
    net = fake_net(list(NAMES))
    # why: the body's setup fails 0.2 s after its box's probe has its go file, so every probe is in its rounds by
    # then and each wait for one is past its first poll, which comes 0.05 s after the wait begins
    stages = {
        "head": "exit 0",
        "body-1": f"until [ -e {OUT}/probe/body-1/go ]; do sleep 0.02; done; sleep 0.2; exit 1",
    }
    stages["tail"] = "exit 0"
    place_dir, work = flash_run(net, tmp_path, stages)
    # why: the probes' sleep of its own length, which no other process on this machine runs, so its process is found
    delay_s = 30 + secrets.randbelow(10**6) / 10**6
    probes(net, "clean", (0, 0, 0), delay_s=delay_s)
    start = time.monotonic()

    status = ring_run.serve_and_release(
        ring_run.placed_ring(place_dir), tmp_path / "ring", work, "vastai", gate_connects=1, pause_s=0.0
    )
    said = capsys.readouterr().out

    assert status == EXIT_FAIL
    unstarted = [
        name
        for name, role in zip(NAMES, ROLES, strict=True)
        if not (net.homes[name] / OUT / "probe" / role / "go").exists()
    ]
    assert unstarted == []
    assert "the GPU stages' setup, exit status by role" in said
    assert "failed: the probe ring" not in said
    assert "the driver ended" not in said
    assert time.monotonic() - start < 20
    assert not running(f"sleep {delay_s}")


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-10")
@pytest.mark.parametrize(
    "probed",
    [
        pytest.param(True, id="while-the-probes-run"),
        # why: the preparation's own wait, in the thread beside the launcher's, which only the shared stop ends
        pytest.param(False, id="with-no-probe-ring"),
    ],
)
def test_an_interrupt_in_the_preflight_reaches_the_teardown_at_once(fake_net, probes, tmp_path, capsys, probed):
    """The operator's SIGTERM, sent by the body's stage setup while every setup sleeps 30 s, once the body's probe has
    its go file and every probe runs its rounds for 30 s, or with no probe ring: the run ends in its teardown well
    inside the setup and the rounds, says the signal's line, and leaves no setup or probe running on any box. A
    preflight whose interrupt waited out the probes' rounds or the stage setup before the teardown would bill every box
    for that wait."""
    net = fake_net(list(NAMES))
    # why: the setups' sleep and the probes', each of its own length, which no other process on this machine runs
    marker = f"sleep 30.{secrets.randbelow(10**6):06d}"
    delay_s = 30 + secrets.randbelow(10**6) / 10**6
    stages: dict[str, str] = dict.fromkeys(ROLES, marker)
    # why: the box's shell starts from the box's own environment, so the launcher's process id is in the script
    wait = f"until [ -e {OUT}/probe/body-1/go ]; do sleep 0.02; done; sleep 0.3" if probed else "sleep 0.3"
    stages["body-1"] = f"{wait}; kill -TERM {os.getpid()}; {marker}"
    place_dir, work = flash_run(net, tmp_path, stages)
    if not probed:
        work = dataclasses.replace(work, probe=None)
    probes(net, "clean", (0, 0, 0), delay_s=delay_s)
    start = time.monotonic()

    status = ring_run.serve_and_release(
        ring_run.placed_ring(place_dir), tmp_path / "ring", work, "vastai", gate_connects=1, pause_s=0.0
    )
    said = capsys.readouterr().out

    assert status == EXIT_FAIL
    assert "a signal; the steps end here and the teardown decides the exit status" in said
    assert time.monotonic() - start < 20
    assert not running(marker)
    assert not running(f"sleep {delay_s}")


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-10")
def test_a_probe_that_exits_before_its_ready_line_stops_every_probe_and_blames_no_box(
    fake_net, probes, tmp_path, capsys
):
    """The body's probe exits 2 before its ready line, as one whose port a leftover probe holds does, while the
    other two print theirs and wait for their go files, and every setup sleeps 30 s: the run stops well inside the
    setup with the line naming the body's probe and its exit status, unjudged, and no probe or setup is left running.
    A launcher that judged the box, or left the two waiting probes holding their stages' ports, would send the
    operator to drop a box the records never blamed, or leave a kept ring's ports taken."""
    net = fake_net(list(NAMES))
    # why: the setups' sleep, of its own length, which no other process on this machine runs
    marker = f"sleep 30.{secrets.randbelow(10**6):06d}"
    place_dir, work = flash_run(net, tmp_path, dict.fromkeys(ROLES, marker))
    probes(net, "clean", (0, 0, 0))
    (net.homes["b2"] / "probe-case" / "unready").write_text("2\n", encoding="utf-8")
    start = time.monotonic()

    status = ring_run.serve_and_release(
        ring_run.placed_ring(place_dir), tmp_path / "ring", work, "vastai", gate_connects=1, pause_s=0.0
    )
    said = capsys.readouterr().out

    assert status == EXIT_FAIL
    line = (
        "failed: the probe ring's probe on b2 never printed its ready line (its script exited 2), so its hops aren't "
        "judged; the run stopped before its ring, so place it again"
    )
    assert said.count(line) == 1
    assert time.monotonic() - start < 20
    assert not running(marker)
    assert [name for name in NAMES if running(str(net.homes[name] / PROBE_BINARY))] == []


def clock_on_once(path: Path, seconds: float) -> Callable[[], float]:
    """This process's monotonic clock, `seconds` on from the moment `path` exists, as it reads after a call that took
    that long to make it."""
    clock = time.monotonic
    return lambda: clock() + (seconds if path.exists() else 0.0)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-10")
def test_a_go_file_that_went_past_the_stall_margin_blames_no_box(fake_net, probes, tmp_path, monkeypatch):
    """The probe ring alone on the three boxes, with the records of a ring whose body died, and the body's box taking
    its go file last and 11 s after the writes began, as a slow call or a lost one asked again does: the fault names
    the body's probe, unjudged, and how late its go file can have gone, past the probe's 10 s stall margin. A launcher
    that dropped the go-file times would send the operator to drop b2 and b3 for its own slow call, since on a real
    ring the neighbours stall waiting for that file."""
    net = fake_net(list(NAMES))
    placed = ring_run.placed_ring(net.placed(tmp_path / "vast", model_id=FLASH_0731_ID))
    probes(net, "body-killed", (1, 137, 1))
    # why: the body's box holds its go file's write until the other two boxes have taken theirs
    (net.homes["b2"] / "stall").write_text("go.part 0.15", encoding="utf-8")
    # why: the clock 11 s on once the body's box took its go file, as after an 11 s call, with no 11 s wait
    monkeypatch.setattr(time, "monotonic", clock_on_once(net.homes["b2"] / OUT / "probe" / "body-1" / "go", 11.0))

    fault = ring_probe.run_probe(
        ring_probe.seats_of(placed.boxes, ring_run.plan_of(placed)),
        ring_probe.FLASH,
        10,
        remote=f"{OUT}/probe",
        local=tmp_path / "probe",
        deadline=placed.deadline,
        stop=threading.Event(),
    )

    assert fault is not None
    assert (fault.sender, fault.receiver, fault.judged) == ("b2", None, False)
    late = re.fullmatch(
        r"got its go file up to (\d+\.\d) s after the writes began, past the probe's 10 s stall margin", fault.reason
    )
    assert late is not None
    assert 11 <= float(late[1]) < 13


@pytest.mark.model
@pytest.mark.assertion("PROBE-6")
def test_a_probe_ring_writes_each_hops_spans_beside_its_records_by_box_name(fake_net, probes, tmp_path):
    """The probe ring alone on the three boxes of a QUIC placement with the clean QUIC ring's records, whose span and
    counters lines the probe wrote: the records come home and `spans.json` beside them holds each hop by its two
    boxes' names in ring order, from its receiver's record, its 185 frames of each priority at the spans read by hand
    from that record (b1 to b2 the body's, b2 to b3 the tail's, and b3 to b1 the head's 364 B plan frames, with no
    prefill), and its transport from its sender's ten outbound counters lines, read by hand from that record: the RTT
    at the open, then at the median and the largest of the nine lines after it, with the window, estimate and pacing
    rate at their medians, and the last line's counts. A launcher that wrote no spans, gave a hop its sender's spans
    or its receiver's transport, or read a span or counters line the probe writes as something else would show the
    acceptance run a pacing floor on the wrong hop or none at all."""
    net = fake_net(list(NAMES))
    placed = ring_run.placed_ring(net.placed(tmp_path / "vast", model_id=FLASH_0731_ID, transport="quic"))
    probes(net, "clean", (0, 0, 0))

    fault = ring_probe.run_probe(
        ring_probe.seats_of(placed.boxes, ring_run.plan_of(placed)),
        ring_probe.FLASH,
        10,
        remote=f"{OUT}/probe",
        local=tmp_path / "probe",
        deadline=placed.deadline,
        stop=threading.Event(),
    )
    hops = msgspec.json.decode((tmp_path / "probe" / "spans.json").read_bytes(), type=list[HopSpans])

    assert fault is None
    assert hops == [
        HopSpans(
            sender="b1",
            receiver="b2",
            decode=Spans(frames=185, bytes=197_225, p50_ms=1.223, p90_ms=1.9, p99_ms=2.487, max_ms=2.638),
            prefill=Spans(frames=185, bytes=262_776, p50_ms=2.048, p90_ms=3.163, p99_ms=4.073, max_ms=4.564),
            unread=None,
            transport=HopTransport(
                lines=10,
                rtt_open_ms=1.214,
                rtt_p50_ms=0.238,
                rtt_max_ms=0.352,
                cwnd_p50_bytes=41_706_872,
                bandwidth_p50_mbit_s=1123.21524,
                pacing_p50_mbit_s=1045.857288,
                congestion_events=0,
                sent_packets=54_697,
                lost_packets=0,
                lost_probes=0,
                black_holes=0,
                mtu_bytes=1452,
            ),
        ),
        HopSpans(
            sender="b2",
            receiver="b3",
            decode=Spans(frames=185, bytes=197_225, p50_ms=1.401, p90_ms=2.278, p99_ms=3.147, max_ms=3.597),
            prefill=Spans(frames=185, bytes=262_776, p50_ms=1.824, p90_ms=2.867, p99_ms=4.087, max_ms=4.178),
            unread=None,
            transport=HopTransport(
                lines=10,
                rtt_open_ms=1.516,
                rtt_p50_ms=0.256,
                rtt_max_ms=0.659,
                cwnd_p50_bytes=41_984_071,
                bandwidth_p50_mbit_s=1212.962912,
                pacing_p50_mbit_s=1200.83328,
                congestion_events=0,
                sent_packets=54_346,
                lost_packets=0,
                lost_probes=0,
                black_holes=0,
                mtu_bytes=1452,
            ),
        ),
        HopSpans(
            sender="b3",
            receiver="b1",
            decode=Spans(frames=185, bytes=364, p50_ms=0.006, p90_ms=0.009, p99_ms=0.012, max_ms=0.013),
            prefill=None,
            unread=None,
            transport=HopTransport(
                lines=10,
                rtt_open_ms=1.62,
                rtt_p50_ms=1.469,
                rtt_max_ms=4.303,
                cwnd_p50_bytes=5808,
                bandwidth_p50_mbit_s=0.119496,
                pacing_p50_mbit_s=0.118304,
                congestion_events=0,
                sent_packets=357,
                lost_packets=0,
                lost_probes=0,
                black_holes=0,
                mtu_bytes=1452,
            ),
        ),
    ]


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-10")
def test_a_run_whose_probe_load_is_of_another_k_is_refused_before_its_bundle(fake_net, tmp_path, capsys):
    """`run --probe flash` on Flash's placement at K = 3, where the load sends K = 5's frames: exit 2, the line naming
    both Ks, no bundle made and no script started on any box. A preflight that loaded the hosts with another K's
    frames would pass a ring on a load it never carries."""
    net = fake_net(list(NAMES))
    place_dir = net.placed(tmp_path / "vast", model_id=FLASH_0731_ID)
    run_dir = tmp_path / "ring"
    workload = tmp_path / "workload.jsonl"
    workload.write_text('{"id": "r1"}\n', encoding="utf-8")
    command = ["run", "--place-dir", str(place_dir), "--run-dir", str(run_dir), "--workload", str(workload)]

    status = ring_run.main([*command, "--probe", "flash", "--draft-length", "3"], pause_s=0.0)
    said = capsys.readouterr().out

    assert status == EXIT_NOT_RENTED
    assert (
        f"refused: --probe flash sends {FLASH_0731_ID}'s frames at K = 5, and this run serves {FLASH_0731_ID} at "
        "K = 3; run without --probe, or with a load of this run's model and K"
    ) in said
    assert not (run_dir / "commit.bundle").exists()
    assert [path for name in NAMES for path in net.homes[name].rglob("*.fence")] == []


@pytest.mark.unit
@pytest.mark.assertion("RINGRUN-10")
@pytest.mark.parametrize("load", [ring_probe.PRO_W6, ring_probe.BULK], ids=["pro-w6", "bulk"])
def test_a_run_refuses_a_load_that_stands_in_for_a_served_ring(load):
    """A Pro run at K = 5 refuses as its preflight a load sized for Pro's served ring, though the load names Pro and
    K = 5. A preflight that took one would send wide frames on the closing hop, or 32-position frames back to back,
    beside every box's weight fetch for its whole length, and judge the ring on frames it never sends."""
    refused = ring_probe.mismatch(load, PRO_0813_ID, 5)

    assert refused == (
        f"refused: --probe {load.name} stands in for {PRO_0813_ID}'s served ring and runs only as a session's part "
        "(tools/ring-run part); run without --probe, or with a load of this run's model and K"
    )


@contextlib.contextmanager
def trace_server(*, moved: bool) -> Iterator[str]:
    """A stand-in for Cloudflare's trace, which sees each fake box leave from 127.0.0.1, but, when `moved`, the box
    whose request comes second leave from MOVED; its URL."""
    asked = itertools.count()

    class Trace(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            ip = MOVED if moved and next(asked) == 1 else "127.0.0.1"
            body = f"fl=1\nip={ip}\nloc=XX\ncolo=TST\nwarp=off\n".encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        @override
        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Trace)
    # why: shutdown waits for the serving loop's next poll, half a second apart by default
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/cdn-cgi/trace"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.model
@pytest.mark.assertion("SESSION-7")
@pytest.mark.parametrize("egress", ["kept", "moved", "unanswered"])
# why: its boxes run the probe's egress read, in one case with no trace answering, which no other test's boxes run
@pytest.mark.usefixtures("measured_boxes")
def test_a_probe_part_brings_each_record_home_and_reads_each_boxs_egress_again(
    fake_net, probes, tmp_path, unused_port, capsys, egress
):
    """A probe part on a session set up: each box's record comes home to the part's folder by role, proven whole and
    the bytes that box's probe wrote, and every box's egress is read again into the part's `egress.json`. With every
    box seen leaving from its traced address the part exits 0 and prints no egress line; with one seen leaving from
    another, it exits 1 with one line naming that box, both addresses and what to do; with no trace answering, it keeps
    its 0 and names each box whose check got no answer. A part that ran the probe on the tail alone, left a box's
    record behind, or never read the boxes' egress at its end would judge a hop it never saw, or pass hops whose box
    had moved."""
    net = fake_net(list(NAMES))
    with trace_server(moved=egress == "moved") as url:
        closed = f"http://127.0.0.1:{unused_port()}/cdn-cgi/trace"
        place_dir = net.placed(tmp_path / "vast", trace_url=closed if egress == "unanswered" else url).resolve()
        run_dir = (tmp_path / "session").resolve()
        run_dir.mkdir()
        (run_dir / "commit.bundle").write_bytes(b"bundle")
        setup = Setup(script=SETUP, stages={}, session=Session(draft_length=3, commit="c0ffee"))
        placed = ring_run.placed_ring(place_dir)
        assert ring_session.session_set_up(placed, run_dir, setup, vastai="vastai", pause_s=0.0, connects=1) == 0
        probes(net, "clean", (0, 0, 0))
        part = ring_part.ProbePart(name="p1", load=ring_probe.FLASH, seconds=10)
        capsys.readouterr()

        status = ring_session.ran(place_dir, run_dir, part, vastai=None, connects=1)

    for role, probe_role in zip(ROLES, PROBE_ROLES, strict=True):
        home = run_dir / "parts" / "p1" / role
        assert copy_problems(home, required=["probe.jsonl"]) == []
        assert (home / "probe.jsonl").read_bytes() == (RECORDS / "clean" / f"{probe_role}.jsonl").read_bytes()
    found = msgspec.json.decode((run_dir / "parts" / "p1" / EGRESS).read_bytes(), type=dict[str, Egress])
    assert list(found) == list(ROLES)
    assert {box.traced for box in found.values()} == {"127.0.0.1"}
    lines = [
        line.split(" ", 1)[1] for line in capsys.readouterr().out.splitlines() if "egress" in line or MOVED in line
    ]
    match egress:
        case "kept":
            assert (status, lines) == (EXIT_PASS, [])
            assert [box.seen for box in found.values()] == ["127.0.0.1"] * 3
        case "moved":
            [mover] = [box for box in found.values() if box.seen == MOVED]
            [line] = lines
            assert status == EXIT_FAIL
            assert line.startswith(f"failed: {mover.name} sent from {MOVED} ")
            assert "not from its traced 127.0.0.1" in line
            assert line.endswith("place and trace the ring again")
        case _:
            assert status == EXIT_PASS
            assert [box.seen for box in found.values()] == [None] * 3
            for box, line in zip(found.values(), lines, strict=True):
                assert line.startswith(f"failed: {box.name}'s egress check at the part's end got no answer (")
                assert line.endswith("its hops are proven at the part's start only; mark them so in the part's README")


@pytest.mark.model
@pytest.mark.assertion("SESSION-7")
def test_a_reversed_probe_part_runs_the_ring_tail_to_head(fake_net, probes, tmp_path):
    """`part --probe pro-w6 --reverse` on a session set up, through the command's parse and its part, runs the probe
    ring tail to head: the tail's box
    b3 runs the head's probe, b2 a body's and b1 the tail's, so each record home under a box's role is the record of
    the probe role it ran, and each box's go file names the box after it in the ring as its predecessor and the one
    before it as its successor; the part passes on the clean ring's records. A part that dropped `--reverse`, at parse
    or where the command builds the part, would load each hop in the direction the forward part already did, and leave
    the other three unmeasured."""
    net = fake_net(list(NAMES))
    with trace_server(moved=False) as url:
        place_dir = net.placed(tmp_path / "vast", trace_url=url).resolve()
        run_dir = (tmp_path / "session").resolve()
        run_dir.mkdir()
        (run_dir / "commit.bundle").write_bytes(b"bundle")
        setup = Setup(script=SETUP, stages={}, session=Session(draft_length=3, commit="c0ffee"))
        placed = ring_run.placed_ring(place_dir)
        assert ring_session.session_set_up(placed, run_dir, setup, vastai="vastai", pause_s=0.0, connects=1) == 0
        probes(net, "clean", (0, 0, 0))
        words = ["part", "--place-dir", str(place_dir), "--run-dir", str(run_dir), "--name", "p1", "--probe", "pro-w6"]

        status = ring_session.main([*words, "--seconds", "10", "--reverse"], connects=1)

    assert status == EXIT_PASS
    for name, role, ran_as in zip(NAMES, ROLES, ("tail", "body", "head"), strict=True):
        home = run_dir / "parts" / "p1" / role
        assert (home / "probe.jsonl").read_bytes() == (RECORDS / "clean" / f"{ran_as}.jsonl").read_bytes()
        go = (net.homes[name] / OUT / "p1" / role / "go").read_text(encoding="utf-8")
        assert go == go_file(net, name, REVERSED)


@pytest.mark.unit
@pytest.mark.assertion("SESSION-7")
@pytest.mark.parametrize(
    "extra",
    [["--workload", "w.jsonl", "--probe", "flash"], [], ["--workload", "w.jsonl", "--reverse"]],
    ids=["both-a-workload-and-a-probe", "neither", "reverse-without-a-probe"],
)
def test_a_part_given_both_a_workload_and_a_probe_is_refused_at_parse(extra):
    """A part asked for both `--workload` and `--probe` exits 2 at parse, before any step, as one that names neither
    does, and as a workload part given `--reverse`, which only a probe ring takes. A part that took both would run one
    of them and say nothing of the other, and a reversed workload part would run forward and say it ran reversed."""
    base = ["part", "--place-dir", "p", "--run-dir", "r", "--name", "x1"]

    with pytest.raises(SystemExit, match=r"^2$"):
        parse_session_arguments([*base, *extra])


@pytest.mark.model
@pytest.mark.assertion("SESSION-8")
def test_a_probe_only_setup_builds_the_probe_and_gives_no_box_a_stage_to_prepare(
    fake_net, aws_account, gcp_project, tmp_path
):
    """`setup --probe-only` on V4 Pro's ring, its body an AWS box and its tail a GCP VM, with no --store: no box gets a
    stage script, so none prepares a stage or fetches weights; the box setup checks the commit out and builds the probe
    ring's binary with no workspace sync, neither the GPU's setup nor the lock's; and the session is recorded
    probe-only, with no refusal for the cloud stages, whose key no driver needs. A probe-only setup that ran a stage's
    script would fetch hundreds of GB of checkpoint for a run that measures the network, and one that ran the GPU's
    setup would build CUDA on every box for a quarter of an hour. The session names no K, since no stage was set up at
    one."""
    net = fake_net(list(NAMES))
    place_dir = net.placed(tmp_path / "vast", model_id=PRO_0813_ID, clouds=net.on_clouds(aws_account, gcp_project))
    args = parse_session_arguments(["setup", "--place-dir", str(place_dir), "--run-dir", "s", "--probe-only"])

    _, setup = ring_session.setup_of(args, "c0ffee")

    assert (setup.stages, setup.session) == ({}, Session(draft_length=None, commit="c0ffee", probe_only=True))
    built = "cargo build --manifest-path node/transport/Cargo.toml --release --locked --quiet -p pluralis-ring-probe"
    assert ('= "c0ffee"' in setup.script, built in setup.script) == (True, True)
    assert ("tools/gpu-setup" in setup.script, "uv sync" in setup.script) == (False, False)


@pytest.mark.model
@pytest.mark.assertion("SESSION-8")
def test_a_probe_only_session_on_vast_aws_and_gcp_boxes_sends_no_plan_and_serves_probe_parts_alone(
    fake_net, probes, aws_account, gcp_project, tmp_path
):
    """A probe-only session of the tiny MiMo-V2, a model no stage of this command serves, set up on a ring of a vast
    head, an AWS body and a GCP tail: the setup passes with nothing attached and no plan sent; a probe part
    of Pro's frames then runs on all three boxes and brings each record home, proven; and a workload part is refused
    before it reaches a box, since no stage was prepared. A setup that sent the plan would give the tail a driver's
    ring no stage was prepared for, a part that read the ring as a served model's would refuse the model while its
    boxes bill, and a
    workload part would start stages that were never set up. The model must stay outside the served models for this to
    test that; once a store manifest makes it served, the first assert fails and the case moves to a model still
    outside."""
    assert MIMO_V2_TINY_ID in ring_run.PROBED - ring_run.MODELS
    net = fake_net(list(NAMES))
    with trace_server(moved=False) as url:
        clouds = net.on_clouds(aws_account, gcp_project)
        place_dir = net.placed(tmp_path / "vast", trace_url=url, model_id=MIMO_V2_TINY_ID, clouds=clouds).resolve()
        run_dir = (tmp_path / "session").resolve()
        run_dir.mkdir()
        (run_dir / "commit.bundle").write_bytes(b"bundle")
        args = parse_session_arguments(["setup", "--place-dir", str(place_dir), "--run-dir", "s", "--probe-only"])
        placed, setup = ring_session.setup_of(args, "c0ffee")
        status = ring_session.session_set_up(
            placed, run_dir, dataclasses.replace(setup, script=SETUP), vastai="vastai", pause_s=0.0, connects=1
        )
        probes(net, "clean", (0, 0, 0))
        part = ring_part.ProbePart(name="p1", load=ring_probe.PRO, seconds=10)
        probed = ring_session.ran(place_dir, run_dir, part, vastai=None, connects=1)
        workload = ring_part.Part(name="w1", script="exit 0", inputs={})
        with pytest.raises(PreconditionError, match=r"^refused: w1 is a workload part, and the session was set up "):
            ring_session.ran(place_dir, run_dir, workload, vastai=None, connects=1)

    assert (status, probed, ring_part.read_session(run_dir).parts["p1"].status) == (EXIT_PASS, EXIT_PASS, 0)
    sent = [(net.homes["b3"] / "ring" / "plan.json").exists(), (tmp_path / "vast" / "attached").exists()]
    assert sent == [False, False]
    assert [copy_problems(run_dir / "parts" / "p1" / role, required=["probe.jsonl"]) for role in ROLES] == [[]] * 3
