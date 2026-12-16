"""The tail's half of the stage asks: a stage's record the laptop sent back through the mailbox is unpacked only inside
its stage's folder, and one tarfile's data filter refuses, or whose manifest isn't UTF-8, leaves that stage's history
unknown, never short, while the next stage's record still unpacks (MAILBOX-2); a tail whose mailbox is an earlier
commit's reads the laptop's answer to a replay as it did, and an answer past its bound is refused after reading no
more than the bound (MAILBOX-1); once the tail answers an ask itself, the laptop away past its wait, its driver runs
no later step and a later replay asks the laptop nothing (MAILBOX-3).

Each archive is built here with tarfile, as the laptop packs a record (`launcher.Launcher`), with one member changed
per case; the laptop's answer is written in its own format (`mailbox.write_answer`).
"""

import hashlib
import io
import itertools
import json
import os
import subprocess
import tarfile
import time
import tracemalloc
from pathlib import Path
from typing import Final

import msgspec
import pytest

from pluralis.cli.box_replay import NOT_SENT, REPLAY_S
from pluralis.cli.mailbox import (
    ANSWER_BYTES,
    ANSWER_SLACK_S,
    CLOSED,
    Closed,
    MailboxError,
    MailboxLaunch,
    MailedStages,
    Replayed,
    StartAsk,
    replay,
    write_answer,
)
from pluralis.cli.placement.records import GATES
from pluralis.cli.remote import RecordNotCopiedError, StartFlags
from pluralis.cli.rental import MANIFEST
from pluralis.cli.ring_setup import MAILBOX, RUN_STOPPED, driver_script, with_gate
from pluralis.telemetry.sink import EVENTS_FILE, SCHEMA_VERSION


def packed(archive: Path, member: tarfile.TarInfo, data: bytes = b"") -> None:
    """`archive` holding the record's folder first, as the laptop packs it, then `member`, with `data` as its bytes
    when it is a file."""
    folder = tarfile.TarInfo(".")
    folder.type, folder.mode = tarfile.DIRTYPE, 0o755
    with tarfile.open(archive, "w") as out:
        out.addfile(folder)
        out.addfile(member, io.BytesIO(data) if member.isfile() else None)


def file_member(name: str, data: bytes) -> tarfile.TarInfo:
    member = tarfile.TarInfo(name)
    member.size = len(data)
    return member


def link_member(name: str, target: str, kind: bytes) -> tarfile.TarInfo:
    member = tarfile.TarInfo(name)
    member.type, member.linkname = kind, target
    return member


class EarlierReplayed(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """`mailbox.Replayed` as every earlier commit of the mailbox has it, kept as written: the replay's exit status
    alone, any other field refused. `run --commit` sets up the boxes at such a commit while the laptop's launcher runs
    this tree."""

    status: int


@pytest.mark.unit
@pytest.mark.assertion("MAILBOX-2")
@pytest.mark.parametrize(
    "member",
    [
        file_member("../escape", b"out\n"),
        link_member("events.jsonl", "/etc/passwd", tarfile.SYMTYPE),
        link_member("events.jsonl", "../../escape", tarfile.SYMTYPE),
        link_member("events.jsonl", "/etc/passwd", tarfile.LNKTYPE),
    ],
    ids=["a-file-climbing-out", "a-link-to-etc", "a-link-climbing-out", "a-hard-link-to-etc"],
)
def test_a_record_archive_reaching_outside_its_stage_folder_is_refused_and_its_history_stays_unknown(tmp_path, member):
    """The laptop answers the close with the head's record sent, and the head's archive holds a file climbing out of
    its folder, or a symbolic or hard link to /etc/passwd or out of the folder: the close writes nothing outside the
    stage's folder and keeps nothing of the archive, and the head's events are refused naming the stage, never read as
    an empty history. An unpack without the data filter would let whatever wrote the record write or read any file the
    tail's driver can."""
    folder = tmp_path / "mailbox" / "r1"
    folder.mkdir(parents=True)
    write_answer(folder / CLOSED, Closed())
    packed(folder / "head.tar", member, b"out\n")
    stages = MailedStages(folder, ("head",), tmp_path / "ring" / "deep" / "er", ("192.0.2.1:7101",))

    stages.close()
    written = sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file())

    with pytest.raises(RecordNotCopiedError, match="the head stage's record never came back"):
        stages.handles[0].events()
    assert written == ["mailbox/r1/close.json", "mailbox/r1/closed.json"]


@pytest.mark.unit
@pytest.mark.assertion("MAILBOX-1")
def test_a_tail_of_an_earlier_commit_reads_a_replay_that_ran_by_its_status_and_refuses_one_never_sent(tmp_path):
    """The laptop answers two replays for a tail whose mailbox is an earlier commit's: one that ran and exited 0, and
    one it never sent, since b1's box carries another owner's label. The first answer holds the status alone, which
    that tail reads as exit 0; the second also names why, a field that tail refuses, so it counts that replay as never
    sent (`ring_replay.replay_mailed`), as this tree's tail does. An answer that carried its unset refusal as well
    would be refused there too, so a replay that passed would read as never run and fail the driver."""
    write_answer(tmp_path / "ran.json", Replayed(status=0))
    write_answer(tmp_path / "never-sent.json", Replayed(status=NOT_SENT, refused="the b1's box carries their label"))
    ran = (tmp_path / "ran.json").read_bytes()

    assert (ran, msgspec.json.decode(ran, type=EarlierReplayed)) == (b'{"status":0}\n', EarlierReplayed(status=0))
    with pytest.raises(msgspec.ValidationError, match="unknown field `refused`"):
        msgspec.json.decode((tmp_path / "never-sent.json").read_bytes(), type=EarlierReplayed)


# why: the one event of a record, a stage's stop as its sink writes it, envelope first
STOPPED: Final[dict[str, object]] = {
    "schema_version": SCHEMA_VERSION,
    "ts": "2026-11-01T10:00:01.000000+00:00",
    "event_name": "engine.process.stopped",
    "level": "INFO",
    "outcome": "success",
    "subsystem": "engine",
    "phase": "stop",
    "evidence_kind": "self_report",
    "offset": 0,
    "node_run_id": "a1",
    "reason": "input_closed",
}


def record_archive(archive: Path, manifest_tail: bytes = b"") -> None:
    """`archive` holding a stage's record folder as the laptop packs it: its events, STOPPED alone, and its box's
    manifest of them, with `manifest_tail` after the manifest's line."""
    events = f"{json.dumps(STOPPED)}\n".encode()
    manifest = f"{hashlib.sha256(events).hexdigest()}  {EVENTS_FILE}\n".encode() + manifest_tail
    folder = tarfile.TarInfo(".")
    folder.type, folder.mode = tarfile.DIRTYPE, 0o755
    with tarfile.open(archive, "w") as out:
        out.addfile(folder)
        for name, data in ((EVENTS_FILE, events), (MANIFEST, manifest)):
            out.addfile(file_member(name, data), io.BytesIO(data))


@pytest.mark.unit
@pytest.mark.assertion("MAILBOX-2")
def test_a_record_whose_manifest_isnt_utf_8_is_refused_by_its_stage_and_the_next_still_unpacks(tmp_path):
    """The laptop answers the close with the head's and the body's records sent, and the head's manifest ends in a
    byte that isn't UTF-8, as a process on its box writing into its folder while it was copied leaves it: the head's
    events are refused naming the stage, no partial copy of it is left, and the body's record unpacks whole. A proof
    that raised on the byte would end the close at the head, its partial copy left and the body's history unread."""
    folder = tmp_path / "mailbox" / "r1"
    folder.mkdir(parents=True)
    write_answer(folder / CLOSED, Closed())
    record_archive(folder / "head.tar", b"\xff\n")
    record_archive(folder / "body.tar")
    stages = MailedStages(folder, ("head", "body"), tmp_path / "ring", ("192.0.2.1:7101", "192.0.2.2:7101"))

    stages.close()
    left = sorted(path.name for path in (tmp_path / "ring" / "head").iterdir())

    with pytest.raises(RecordNotCopiedError, match="the head stage's record never came back"):
        stages.handles[0].events()
    assert (left, stages.handles[1].events()) == ([], [STOPPED])


@pytest.mark.unit
@pytest.mark.assertion("MAILBOX-1")
def test_an_answer_past_its_bound_is_refused_after_reading_no_more_than_the_bound(tmp_path):
    """The laptop's answer to the close is 16 MiB, as a damaged or hostile write leaves it: each stage's record is
    refused with the answer's bound named, and the tail reads under 2 MiB of the file into memory. A tail that read the
    whole answer before judging its size would hold whatever the file holds."""
    folder = tmp_path / "mailbox" / "r1"
    folder.mkdir(parents=True)
    (folder / CLOSED).write_bytes(b" " * 2**24)
    stages = MailedStages(folder, ("head",), tmp_path / "ring", ("192.0.2.1:7101",))

    tracemalloc.start()
    try:
        stages.close()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    with pytest.raises(RecordNotCopiedError, match=f"is over {ANSWER_BYTES} bytes"):
        stages.handles[0].events()
    assert peak < 2 * 2**20, peak


# why: the tail's checkout's interpreter, as each of the driver's steps runs it: every run is listed in `ran`, and the
# run numbered @AT@ fails, @MARK@ first, as a bench run ends once the tail answered one of its asks itself
STEP: Final = """#!/bin/sh
echo "$*" >> "$HOME/ran"
[ "$(wc -l < "$HOME/ran")" -eq @AT@ ] || exit 0
@MARK@
exit 1
"""


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-3")
@pytest.mark.parametrize(
    ("at", "marks", "left", "ran"),
    [(1, True, False, 1), (3, True, False, 3), (1, False, False, 7), (1, False, True, 7)],
    ids=[
        "a-rate-run-whose-ask-the-tail-answered-itself",
        "a-check-run-whose-ask-the-tail-answered-itself",
        "a-run-failing-otherwise",
        "a-run-failing-otherwise-beside-an-earlier-runs-stop",
    ],
)
def test_the_driver_runs_no_step_after_one_whose_ask_the_tail_answered_itself(tmp_path, at, marks, left, ran):
    """The tail's driver of two rate runs and the checks, seven steps, one of which fails: when the tail answered one
    of that step's asks itself, the laptop away past its wait, the driver ends after that step; a step failing
    otherwise, even beside the stop an earlier run left in the mailbox, has every later step run. A driver that went
    on would ask the laptop for the next arm's stages on boxes whose ports and cards the last arm's may still hold;
    one that stopped at any failure would drop a run's checks for one arm that failed."""
    home = tmp_path / "tail"
    python = home / "work" / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    mark = f'echo "the laptop never answered" > "$HOME/{MAILBOX}/{RUN_STOPPED}"' if marks else ":"
    python.write_text(STEP.replace("@AT@", str(at)).replace("@MARK@", mark), encoding="utf-8")
    python.chmod(0o755)
    (home / MAILBOX).mkdir(parents=True)
    if left:
        (home / MAILBOX / RUN_STOPPED).write_text("an earlier run's ask\n", encoding="utf-8")
    (tmp_path / GATES).mkdir()
    (tmp_path / GATES / "gate.json").write_text("{}", encoding="utf-8")
    driver = with_gate(driver_script(5, 64, checks_only=False), tmp_path)

    driven = subprocess.run(
        ["/bin/bash", "-c", driver],
        env={"PATH": os.environ["PATH"], "HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    steps = (home / "ran").read_text(encoding="utf-8").splitlines()

    assert (len(steps), driven.returncode) == (ran, 1), driven.stderr


@pytest.mark.unit
@pytest.mark.assertion("MAILBOX-3")
def test_once_the_tail_answers_an_ask_itself_a_later_replay_asks_the_laptop_nothing(tmp_path, monkeypatch):
    """The laptop is away when the tail asks for run r1's stage b1, and the tail stops waiting at its bound, which
    passes between two reads of its clock: the mailbox holds r1's folder and the run's stop, and b1's replay, asked
    after it as the driver's last step asks one, is refused with no ask written. A tail that asked would wait out a
    replay's bound, 32 minutes, for every stage of every arm while every box bills."""
    mailbox = tmp_path / "mailbox"
    clock, reads = time.monotonic, itertools.count()
    with monkeypatch.context() as patched:
        patched.setattr(time, "monotonic", lambda: clock() + next(reads) * (REPLAY_S + ANSWER_SLACK_S))
        with pytest.raises(MailboxError, match="the laptop never answered the start of run r1's stages"):
            MailboxLaunch(folder=mailbox, run_id="r1").start(("b1",), tmp_path / "tail", StartFlags())
        replayed = replay(mailbox, "r1", "b1", replay_s=REPLAY_S)

    assert (isinstance(replayed, str), sorted(path.name for path in mailbox.iterdir())) == (True, ["r1", RUN_STOPPED])


@pytest.mark.unit
@pytest.mark.assertion("ACODEC-8")
@pytest.mark.parametrize("coder", [None, "table_ans", "nvcomp"])
def test_a_start_ask_carries_the_activation_coder_to_the_stages_it_starts(coder):
    """The coder a run asks for crosses the mailbox to the box and comes back as its stages' flag, None as None; an ask
    that dropped it would start the box's stages on the model's coder while the tail codes with the asked one, and
    every hop into the tail would refuse its frames."""
    asked = StartAsk.of("r1", StartFlags(activation_coder=coder))
    arrived = msgspec.json.decode(msgspec.json.encode(asked), type=StartAsk)
    assert arrived.flags().activation_coder == coder
