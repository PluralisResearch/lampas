"""The laptop's answer to a RELEASE (`launcher.Launcher`, `barrier.released`) against placement's stand-in boxes
(`stand_in.py`): b1's and b2's stages, started at the tail's ask, get their gos only once each one's record holds its
`stage.ready` and every box, the tail's among them, reads as the run's, a RELEASE that can't be answered so is refused
by name, and a release that passes reads no owner of the tail's once a go has landed. Each box's checkout holds a
stand-in interpreter (INTERPRETER) that, as a stage, writes the checkout's `record.jsonl` as its event record and its
ready line and serves until its input ends; each ask is written as the tail writes it (`mailbox.write_answer`).
"""

import dataclasses
import functools
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import msgspec
import pytest

from pluralis.cli.barrier import GO_FILE, RELEASE, RELEASED, ReleaseAsk, Released
from pluralis.cli.deadline import Deadline
from pluralis.cli.detached import stop_every
from pluralis.cli.launcher import Launcher, PlannedTail, Seat
from pluralis.cli.mailbox import CLOSE, START, CloseAsk, StartAsk, write_answer, write_answer_bytes
from pluralis.cli.remote import RemoteStage

STAGES: Final = ("b1", "b2")
TAIL: Final = "b3"
RUN: Final = "r1"
# why: the key every stand-in stage's ready line gives, at 127.0.0.1:1
ENDPOINT: Final = "0a1b" * 16
# why: the interpreter in each stand-in box's checkout: as `-m pluralis.engine` it copies the checkout's
# `record.jsonl` into its record folder as its event record, gives its ready line and reads its input to its end, as a
# stage serves until its input ends; run any other way, as the box's sampler is, it exits at once
INTERPRETER: Final = f"""#!/bin/sh
[ "$2" = pluralis.engine ] || exit 0
record='' previous=''
for word do [ "$previous" = --record-dir ] && record=$word; previous=$word; done
mkdir -p "$record" && cp record.jsonl "$record/events.jsonl"
echo "ready {ENDPOINT}@127.0.0.1:1"
exec cat > /dev/null
"""
# why: a stage's record as the events sink writes it, built, and failed before its build ended
READY: Final = b'{"event_name":"stage.ready","warm_ms":1500}\n'
FAILED: Final = b'{"event_name":"engine.process.failed","reason":"out of memory"}\n'
RELEASE_R1: Final = msgspec.json.encode(ReleaseAsk(ring_epoch=1, build_ms=2000))


@dataclass(frozen=True, kw_only=True)
class Given:
    """A RELEASE's case: b1's event record, whether r1's stages were started first, the node whose box reads as
    another owner's by the ask, whether b1's box refuses its go's write, whether the run's CLOSE or the laptop's own
    answer sits beside the ask, whether the answer's first write drops (ssh's 255) so a second look writes it, and the
    ask's bytes."""

    record: bytes = READY
    started: bool = True
    relabelled: str | None = None
    go_refused: bool = False
    close: bool = False
    answered: bool = False
    dropped: bool = False
    ask: bytes = RELEASE_R1


def go_path(net: Any, node_id: str) -> Path:
    """Where the stage `node_id`'s go lands on its stand-in box: its record folder of run r1."""
    return net.homes[node_id] / "ring" / "out" / node_id / RUN / GO_FILE


@pytest.fixture
def launch(
    fake_net: Callable[..., Any], tmp_path: Path
) -> Iterator[tuple[Launcher, Any, Path, dict[str, str], list[bool]]]:
    """The launcher of b1's and b2's stages before the tail b3, each stage's record READY unless a test writes another,
    and each box's owner, the tail's too, read from the dict it yields, empty for the run's own, each read of the
    tail's noted by whether a go was on a stage's box by then: the launcher, the boxes, r1's folder in the tail's
    mailbox, that dict and those notes. After the test the launcher ends as its answering's end ends it, and every
    detached script left on b1 and b2 is ended."""
    net, owners, reads = fake_net([*STAGES, TAIL]), dict[str, str](), list[bool]()
    seats = []
    for node_id in STAGES:
        home, box = net.homes[node_id], net.nodes[node_id].box
        python = home / "checkout" / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text(INTERPRETER)
        python.chmod(0o755)
        (home / "checkout" / "record.jsonl").write_bytes(READY)
        record_dir = home / "ring" / "out" / node_id
        record_dir.mkdir(parents=True)
        stage = RemoteStage(
            host=box.host, ssh_port=box.port, checkout=str(home / "checkout"), record_dir=str(record_dir), bind="0:0"
        )
        owner = functools.partial(owners.get, node_id)
        seats.append(Seat(node_id=node_id, box=dataclasses.replace(box, owner=owner), stage=stage))

    def tail_owner() -> str | None:
        reads.append(any(go_path(net, node_id).exists() for node_id in STAGES))
        return owners.get(TAIL)

    mailbox = net.homes[TAIL] / "ring" / "mailbox"
    (mailbox / RUN).mkdir(parents=True)
    (tmp_path / "laptop").mkdir()
    launcher = Launcher(
        tail=dataclasses.replace(net.nodes[TAIL].box, owner=tail_owner),
        mailbox=str(mailbox),
        seats=seats,
        planned=PlannedTail(node_id=TAIL, advertise=None),
        run_dir=tmp_path / "laptop",
        deadline=Deadline.after(1.0),
    )
    yield launcher, net, mailbox / RUN, owners, reads
    launcher.stop()
    launcher.close()
    for node_id in STAGES:
        net.nodes[node_id].box.ssh(stop_every(str(net.homes[node_id] / "ring")), timeout_s=30.0)


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-1")
@pytest.mark.parametrize(
    ("given", "named", "reached", "read_after_a_go"),
    [
        (Given(), "refused: None", [True, True], False),
        (Given(relabelled="b1"), "refused: the b1's box carries the label teammate-x", [False, False], False),
        (Given(relabelled=TAIL), "absent", [False, False], False),
        (
            Given(record=FAILED),
            "refused: the b1 stage failed before it was built (out of memory)",
            [False, False],
            False,
        ),
        (Given(started=False), "refused: no stage of this ring is held here", [False, False], False),
        (Given(ask=b"[]"), "refused: its release.json is no ReleaseAsk", [False, False], False),
        (Given(close=True), "absent", [False, False], False),
        (Given(go_refused=True), "refused: the b1 stage took no go on its box", [False, True], True),
        (Given(answered=True), "refused: None", [False, False], False),
        (Given(dropped=True), "refused: None", [True, True], False),
    ],
    ids=[
        "every-stage-built-and-every-box-the-runs",
        "a-stages-box-relabelled-before-the-release",
        "the-tails-box-relabelled-before-the-release",
        "a-stage-that-failed-before-it-was-built",
        "a-release-of-stages-this-laptop-never-started",
        "a-release-that-doesnt-decode",
        "a-release-beside-its-runs-close",
        "a-go-its-box-refuses-to-write",
        "a-release-already-answered",
        "an-answer-whose-first-write-drops",
    ],
)
def test_a_release_writes_the_gos_only_once_every_stage_is_built_and_every_box_is_the_runs(
    launch, given, named, reached, read_after_a_go
):
    """b1's and b2's stages started at the tail's ask, then a RELEASE. With each record holding its `stage.ready` and
    every box the run's, both stages get their gos and the answer refuses nothing, written with no read of the tail's
    owner once a go has landed, and so again at the next look after its first write drops. With b1's box or the tail's
    relabelled to another owner's, b1's record holding its failure first, no stage of the ring started here, an ask
    that doesn't decode, or the run's CLOSE beside it, no stage gets a go, and the answer names why, or for the tail
    and the CLOSE isn't written. A go b1's box refuses to write refuses the release by name, b2's go landing beside it,
    and a release already answered is never worked again. A launcher that read no owner before the gos, or not the
    tail's with them, would write into another owner's box; one that read the tail's owner again once a go landed, at
    the answer's write or its rewrite, would open the stages' links around a provider's read; one that took a failed
    stage or a refused go for released, or worked a RELEASE beside its CLOSE or its answer, would open the links of a
    ring that can't serve or write every go again; and one that crashed its tick on an unheld or undecodable RELEASE
    would answer no later ask."""
    launcher, net, folder, owners, reads = launch
    (net.homes["b1"] / "checkout" / "record.jsonl").write_bytes(given.record)
    if given.started:
        write_answer(folder / START, StartAsk(run_id=RUN))
        launcher.tick()
    if given.relabelled is not None:
        owners[given.relabelled] = "carries the label teammate-x"
    if given.go_refused:
        # why: a folder where b1's go writes its partial file, so b1's shell refuses the go's write
        go_path(net, "b1").with_name(f"{GO_FILE}.tmp").mkdir(parents=True)
    if given.close:
        write_answer(folder / CLOSE, CloseAsk())
    if given.answered:
        write_answer(folder / RELEASED, Released())
    if given.dropped:
        (net.homes[TAIL] / "drop").write_text(f"{RELEASED}.part 1")
    write_answer_bytes(folder / RELEASE, given.ask)

    launcher.tick()
    if given.dropped:
        launcher.tick()
    path = folder / RELEASED
    answer = f"refused: {msgspec.json.decode(path.read_bytes(), type=Released).refused}" if path.exists() else "absent"
    gos = [go_path(net, node_id).exists() for node_id in STAGES]

    assert (named in answer, gos, True in reads) == (True, reached, read_after_a_go), answer
