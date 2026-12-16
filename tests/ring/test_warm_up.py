"""A stage started once as the kernel warm-up starts it, on the CPU, with the tiny DeepSeek V4 (WARM-2, ring lane).

`pluralis.testing.warm_up.start_once` starts a stage as `tools/warm-kernels` does, as `python -m pluralis.engine` under
a manifest of its model's cut whose other stages are endpoints of the calling process, waits until the stage reports
ready, then opens its links and lets it stop. Here the stage is the tiny V4's tail, layers 5 to 7 with the drafter and
the coordinator, in the ring lane's cut, on the CPU, where no kernel compiles. The faults are real: a GPU the machine
lacks, a stage process killed with SIGKILL from the warm-up's own status check, and a status check that returns only
once the stage has exited, the order a loaded box's scheduler can give. The GPU half, on the same tail in V4 Flash's
weight formats and on V4 Flash's real tail, is WARM-1 in the gpu lane.
"""

import errno
import json
import os
import re
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, cast

import pytest
import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY
from pluralis.cli.stage_records import StageStartError
from pluralis.engine.config import LINK_OPEN_TIMEOUT_S
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE
from pluralis.testing.warm_up import CACHE_VARIABLE, start_once

CPU: Final = torch.device("cpu")
CUT: Final = tuple(range(start, end) for _, start, end in DEEPSEEK_V4_TINY.partition)
TAIL: Final = len(CUT) - 1
# why: the events that show a start: the stage reported ready, opened its link to its successor, took its
# predecessor's and stopped, in that order
SHOWN: Final = (
    EventName.ENGINE_PROCESS_STARTED.value,
    EventName.TRANSPORT_LINK_OPENED.value,
    EventName.ENGINE_PROCESS_STOPPED.value,
)
# units: seconds the test waits for a stage process to report ready, or to exit once it is killed
PATIENCE_S: Final = 30.0
# units: seconds between two looks at a stage's record while the killing status check waits for its report, so the
# kill lands within a millisecond of it
LOOK_S: Final = 0.001
# why: Popen's own status check, which the reordered one calls once the process has exited
POLL: Final = subprocess.Popen.poll


def record(record_dir: Path) -> list[dict[str, object]]:
    """Every event of a stage's record, parsed."""
    return [json.loads(line) for line in (record_dir / EVENTS_FILE).read_text(encoding="utf-8").splitlines()]


def shown(events: list[dict[str, object]]) -> list[tuple[object, ...]]:
    """The events that show a start, each as its name and its direction or its reason."""
    return [
        (event["event_name"], event.get("direction", event.get("reason")))
        for event in events
        if event["event_name"] in SHOWN
    ]


def reported_ready(record_dir: Path) -> bool:
    """Whether the stage's record holds a whole engine.process.started line."""
    path = record_dir / EVENTS_FILE
    whole = path.read_text(encoding="utf-8").split("\n")[:-1] if path.exists() else []
    return any(json.loads(line)["event_name"] == EventName.ENGINE_PROCESS_STARTED.value for line in whole)


def kill_at_ready(record_dir: Path) -> Callable[[subprocess.Popen[str]], int | None]:
    """Popen's status check, but its first call on the stage process whose record goes in `record_dir` returns only
    once that record holds engine.process.started, and kills the stage there with SIGKILL, as the kernel's
    out-of-memory killer ends a process, then returns its exit status; every other call is Popen's own. The kill goes
    through the stage's own Popen inside the warm-up's status check, the one call that would reap it, before it has
    reaped it, so no other process can hold its id yet, and the warm-up takes no next step before it."""
    killed: list[int] = []

    def poll(process: subprocess.Popen[str]) -> int | None:
        # why: the stage's command, a list of words (StageProcess.start), names its record folder
        if killed or str(record_dir) not in cast("list[str]", process.args):
            return POLL(process)
        killed.append(process.pid)
        deadline = time.monotonic() + PATIENCE_S
        while not reported_ready(record_dir):
            if time.monotonic() > deadline:
                raise LookupError(record_dir)
            time.sleep(LOOK_S)
        process.kill()
        return process.wait(PATIENCE_S)

    return poll


def poll_once_exited(process: subprocess.Popen[str]) -> int | None:
    """Popen's status check, returning once the process has exited by itself, as a check that a loaded box runs late
    returns it."""
    process.wait(PATIENCE_S)
    return POLL(process)


@pytest.mark.assertion("WARM-2")
def test_a_stage_started_once_reports_ready_opens_both_its_links_and_stops(tmp_path, monkeypatch):
    """The tiny V4's tail, started once, writes engine.process.started, then opens its link to its successor and
    takes its predecessor's, and stops with reason link_closed and exit status 0 once its links close. The start is
    timed to the stage's own report: its manifest goes out after the call began, and its ready time is the record's
    engine.process.started, later still. It takes no checkpoint's load, since the tiny V4 draws its weights, and adds
    no file to the kernel cache, which nothing on the CPU fills. A start that dialled the stage's links from the wrong
    endpoints would wait out the link-open wait and fail; one that closed neither link would leave no clean stop; and
    one that took the time to ready from its own clock instead of the stage's report would time no build."""
    monkeypatch.setenv(CACHE_VARIABLE, str(tmp_path / "kernel-cache"))
    called = datetime.now(UTC)
    start = start_once(DEEPSEEK_V4_TINY.model_id, CUT, TAIL, tmp_path / "tail", device=CPU, folder=None)
    events = record(tmp_path / "tail")
    assert shown(events) == [
        (EventName.ENGINE_PROCESS_STARTED.value, None),
        (EventName.TRANSPORT_LINK_OPENED.value, "outbound"),
        (EventName.TRANSPORT_LINK_OPENED.value, "inbound"),
        (EventName.ENGINE_PROCESS_STOPPED.value, "link_closed"),
    ]
    (started,) = [event for event in events if event["event_name"] == EventName.ENGINE_PROCESS_STARTED.value]
    assert (start.reported, called < start.delivered < start.reported) == (
        datetime.fromisoformat(str(started["ts"])),
        True,
    )
    assert (start.load_s, start.added) == (0.0, frozenset())


@pytest.mark.assertion("WARM-2")
def test_a_stage_that_exits_before_it_reports_ready_is_named_with_its_reason(tmp_path, monkeypatch):
    """A tail started on cuda:99, a GPU no machine here has, exits at once with reason device_unavailable, and the
    start raises naming that reason and its exit status instead of waiting out its 15-minute bound, so a box's setup
    fails in seconds on a stage that cannot start. Every status check here returns only once the stage has exited, so
    the warm-up's first look at the record, at its manifest's delivery, comes before the stage writes its failure and
    the check after the stage's exit. A start that named the reasons the look before that check read would name
    none."""
    monkeypatch.setenv(CACHE_VARIABLE, str(tmp_path / "kernel-cache"))
    monkeypatch.setattr(subprocess.Popen, "poll", poll_once_exited)
    gone = torch.device("cuda", 99)
    named = r"exited before it could report ready, with exit status 1 and the failure reasons \['device_unavailable'\]"
    with pytest.raises(StageStartError, match=named):
        start_once(DEEPSEEK_V4_TINY.model_id, CUT, TAIL, tmp_path / "tail", device=gone, folder=None)


@pytest.mark.assertion("WARM-2")
def test_a_stage_killed_once_it_reports_ready_is_named_with_its_exit_status(tmp_path, monkeypatch):
    """A tail killed with SIGKILL as soon as its record holds engine.process.started, as an out-of-memory kill ends a
    GPU stage once its build is over, makes the start raise StageStartError naming exit status -9 and no failure
    reason, inside the link-open wait. The kill comes from the warm-up's first status check, which returns only once
    the stage has reported ready, so it lands before the warm-up opens its predecessor's link, and just before or just
    after the stage opens its link to its successor, within a millisecond of its report, which only the stage's own
    timing decides. In a run where it lands before, a start that waited for that link without looking at the process
    would wait out the link-open wait; in one where it lands after, a start that let the transport's TransportError
    through, from opening its predecessor's link to a dead stage, would raise it. Neither is the error the command
    names in one line."""
    monkeypatch.setenv(CACHE_VARIABLE, str(tmp_path / "kernel-cache"))
    monkeypatch.setattr(subprocess.Popen, "poll", kill_at_ready(tmp_path / "tail"))
    began = time.monotonic()
    with pytest.raises(StageStartError, match=r"with exit status -9 and the failure reasons \[\] in its record"):
        start_once(DEEPSEEK_V4_TINY.model_id, CUT, TAIL, tmp_path / "tail", device=CPU, folder=None)
    took_s = time.monotonic() - began
    assert took_s < LINK_OPEN_TIMEOUT_S.value


@pytest.mark.assertion("WARM-2")
def test_a_start_counts_the_files_added_to_the_cache_folder_of_the_stages_own_environment(tmp_path, monkeypatch):
    """A tail whose start is given an environment naming its record folder as tilelang's cache folder, while this
    process names another, counts every file its start leaves in that folder, its manifest and its record, as added
    to the stage's cache, and reports that folder. No kernel compiles on the CPU, so the record folder stands in for
    the cache a GPU stage fills. A start that counted this process's cache folder would report no file added to the
    stage's own, and a check that a start after the warm-up compiles nothing would pass on a stage that compiled every
    kernel into a folder of its own."""
    monkeypatch.setenv(CACHE_VARIABLE, str(tmp_path / "warm-up-cache"))
    tail = tmp_path / "tail"
    start = start_once(
        DEEPSEEK_V4_TINY.model_id, CUT, TAIL, tail, device=CPU, folder=None, environment={CACHE_VARIABLE: str(tail)}
    )
    assert (start.cache, start.added) == (tail, frozenset(path.name for path in tail.iterdir()))


@pytest.mark.assertion("WARM-2")
def test_a_start_counts_the_files_added_to_the_default_cache_folder_under_the_stages_own_home(tmp_path, monkeypatch):
    """A tail whose start is given a HOME of its own, with TILELANG_CACHE_DIR set nowhere and another HOME in this
    process, counts every file its start leaves in .tilelang/cache under its own HOME, the folder tilelang takes there,
    where its record goes here, and reports that folder. A start that expanded the default cache folder with this
    process's HOME would report the other folder and no file added to the stage's own."""
    monkeypatch.delenv(CACHE_VARIABLE, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "warm-up-home"))
    home = tmp_path / "home"
    tail = home / ".tilelang" / "cache"
    start = start_once(
        DEEPSEEK_V4_TINY.model_id, CUT, TAIL, tail, device=CPU, folder=None, environment={"HOME": str(home)}
    )
    assert (start.cache, start.added) == (tail, frozenset(path.name for path in tail.iterdir()))


@pytest.mark.assertion("WARM-2")
def test_a_start_whose_cache_holds_a_folder_it_cannot_list_fails_naming_that_folder(tmp_path, monkeypatch):
    """A start whose kernel cache holds a folder that cannot be listed, as one whose permissions forbid it or whose
    disk fails the read, raises that folder's OSError, naming it, instead of counting the files it can list. A count
    that skipped the folder would miss every kernel the stage compiled into it, and WARM-1 would read a start that
    compiled as one that compiled nothing."""
    cache = tmp_path / "kernel-cache"
    unlistable = cache / "unlistable"
    unlistable.mkdir(parents=True)
    monkeypatch.setenv(CACHE_VARIABLE, str(cache))
    scandir = os.scandir

    # why: root lists a folder whatever its permissions, so the refused read is made here, for that folder alone
    def refused(path: Path) -> object:
        if Path(path) == unlistable:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(unlistable))
        return scandir(path)

    monkeypatch.setattr(os, "scandir", refused)
    with pytest.raises(PermissionError, match=re.escape(str(unlistable))):
        start_once(DEEPSEEK_V4_TINY.model_id, CUT, TAIL, tmp_path / "tail", device=CPU, folder=None)
