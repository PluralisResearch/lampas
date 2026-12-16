"""A run that outlives the operator's network, on a box run here: stand-ins for ssh and scp that run the box's
commands in a folder of their own and drop the network when told to, and a stand-in for vast CLI 1.5.1. A teardown
destroys the box only on proof that it holds nothing more to keep, and leaves it otherwise. A detached script's stop,
which the teardown and attach use, is `test_detached_stop.py`'s."""

import fcntl
import hashlib
import html
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

from pluralis.cli.box import SEND_TRIES, Box
from pluralis.cli.deadline import Wait
from pluralis.cli.detached import (
    PAST_DEADLINE,
    START,
    Pacing,
    fenced,
    looked,
    named,
)
from pluralis.cli.lines import say
from pluralis.cli.provision import EXIT_BOX_LEFT, EXIT_FAIL, EXIT_PASS, Rental, run_script
from pluralis.cli.rental import PreconditionError
from pluralis.engine.plugins.deepseek_v4.config import FLASH_0731_ID
from pluralis.testing import gpu_run, gpu_run_args
from pluralis.testing.renters import VastRenter

# why: these tests rent on vast, since GCP is the default provider
ERFAN_ON_VAST = ("--provider", "vast", "--owner", "erfan")

INSTANCE_ID = 58020251
LABEL = "erfan-gpu-lane-a9c54f0e"
COMMIT = "63d61b8a3e21327c94e79d3a9c80c49682c58660"
PUBLIC_KEY = f"ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGdwdS1sYW5lLXJlbnRhbC1rZXk {LABEL}"
# why: polls 50 ms apart and a failed call asked again after 50 ms, doubled up to 200 ms, so a test's run ends fast
FAST = Pacing(poll_s=0.05, call_s=10.0, retry_s=0.05, retry_cap_s=0.2)
# why: the record the provider shows for the run's box, running at a direct ssh port on this machine
RUNNING: dict[str, object] = {
    "id": INSTANCE_ID,
    "label": LABEL,
    "actual_status": "running",
    "intended_status": "running",
    "status_msg": "success, running nvidia/cuda_13.0.3-devel-ubuntu24.04/ssh",
    "public_ipaddr": "127.0.0.1",
    "ports": {"22/tcp": [{"HostPort": "2222"}]},
}
# why: the record of a box the provider stopped before it ran and then fails to destroy once, so a run ends at once
NEVER_STARTED: dict[str, object] = {
    "id": INSTANCE_ID,
    "label": LABEL,
    "actual_status": "created",
    "intended_status": "stopped",
    "status_msg": "Successfully loaded nvidia/cuda:13.0.3-devel-ubuntu24.04",
    "destroy_fails": 1,
}
# why: a script that drops the network 0.1 s in, for the call holding its session, if one does, and the next three,
# then writes its result and ends 0.6 s later
DROPS_MIDWAY = "sleep 0.1; echo 3 > drops; sleep 0.6; mkdir -p work/out; echo whole > work/out/result\n"
# why: a box script's wait for the next call `hold` holds at the box, looked for every 10 ms for at most ten seconds,
# far longer than any step here takes to reach one; it takes that call's `held` away, so the next wait waits for the
# next call, and a script whose wait runs out ends there, before the signal that would follow it
ON_A_HELD_CALL = "for _ in $(seq 1000); do [ -e held ] && break; sleep 0.01; done; rm held || exit 1"


def a_rental(
    folder: Path, *, wait_s: float, script: str | None = None, state: str = "created", vastai: str = "vastai"
) -> Rental:
    """A created rental of INSTANCE_ID whose deadline is `wait_s` from now, with its key's public line and its record
    as run writes it, in `state`, its box script at `script`, the stage run records, or none."""
    run_dir = folder / "run"
    run_dir.mkdir()
    (run_dir / "id_ed25519.pub").write_text(f"{PUBLIC_KEY}\n", encoding="utf-8")
    record = {"label": LABEL, "commit": COMMIT, "instance": INSTANCE_ID, "state": state, "vastai": vastai}
    record |= {} if script is None else {"script": script}
    record |= {"usd_per_hour": 0.523, "usd_per_download_gb": 0.005, "download_gb": 10.0, "max_usd": 2.0}
    record |= {"deadline": math.floor(time.time() + wait_s), "created_utc": time.time()}
    (run_dir / "rental.json").write_text(json.dumps(record), encoding="utf-8")
    now = time.monotonic()
    return Rental(
        instance_id=INSTANCE_ID,
        label=LABEL,
        commit=COMMIT,
        run_dir=run_dir,
        usd_per_hour=0.523,
        usd_per_download_gb=0.005,
        download_gb=10.0,
        max_usd=2.0,
        created=now,
        deadline=now + wait_s,
        public_key=PUBLIC_KEY,
    )


def staged_results(home: Path, more: Mapping[str, bytes] | None = None) -> None:
    """A passing lane's results for COMMIT, with `more` files if any, and their manifest, staged in the box's home for
    its script to put in place as the lane's out/."""
    staged = home / "staged"
    staged.mkdir()
    files = {
        "gpu.json": json.dumps({"status": "pass", "git": {"head": COMMIT, "dirty": False}}).encode(),
        "gpu-lane.log": f"GPU COMMIT {COMMIT}\n".encode(),
        **(more or {}),
    }
    for name, data in files.items():
        (staged / name).write_bytes(data)
    lines = [f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())]
    (staged / "MANIFEST.sha256").write_text("".join(lines), encoding="utf-8")


def started_by_a_dead_operator(home: Path, run_dir: Path, script: str) -> None:
    """The run's box script, `script`, started detached on the box as run starts it, by an operator process that then
    died before it polled; this returns once the start has taken the script's fence, at most five seconds on."""
    (home / "box.sh").write_text(script, encoding="utf-8")
    assert Box(host="127.0.0.1", port=2222, run_dir=run_dir).ssh(named(START, "box.sh"), timeout_s=10.0) == 0
    for _ in range(500):
        if (home / "box.sh.fence" / "start").exists():
            break
        time.sleep(0.01)


def written(path: Path) -> bool:
    """Whether the file at `path` holds a line, looked for every 10 ms for at most five seconds."""
    for _ in range(500):
        if path.is_file() and path.read_text(encoding="utf-8").strip():
            return True
        time.sleep(0.01)
    return False


def ended(pid: int) -> bool:
    """Whether the process `pid` has ended, looked for every 10 ms for at most five seconds."""
    for _ in range(500):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.01)
    return False


def recorded_state(run_dir: Path) -> object:
    """The state the run's record ends in."""
    return json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))["state"]


# why: what vast's sshd writes to stderr on every call, before the command's own output
VAST_BANNER = (
    "Welcome to vast.ai. If authentication fails, try again after a few seconds, and double check your ssh key.\n"
    "Have fun!\n"
)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-16")
def test_a_poll_reads_the_scripts_status_past_the_boxs_welcome(tmp_path, box_home):
    """A poll reads the script's status from its own marked line, past the welcome vast's sshd writes to stderr on
    every call, which the call's log holds too. A poll that read the whole answer never found a status on a vast box,
    so the first live run polled until its deadline."""
    (box_home / "banner").write_text(VAST_BANNER, encoding="utf-8")
    rental = a_rental(tmp_path, wait_s=5.0)
    (rental.run_dir / "commit.bundle").write_bytes(b"")
    (rental.run_dir / "job.sh").write_text("exit 3\n", encoding="utf-8")

    ended = run_script(Box(host="127.0.0.1", port=2222, run_dir=rental.run_dir), rental, "job.sh", pacing=FAST)

    assert ended == 3


@pytest.mark.model
@pytest.mark.assertion("RENTAL-16")
@pytest.mark.parametrize(
    ("drops", "script", "said"),
    [
        ("0", DROPS_MIDWAY, "the box answers again after 3 failed polls"),
        (str(SEND_TRIES), "mkdir -p work/out; echo whole > work/out/result\n", "the send of commit.bundle"),
    ],
    ids=["mid-run", "every-try-of-the-bundles-send"],
)
def test_a_script_whose_network_drops_runs_to_its_end(tmp_path, box_home, capsys, drops, script, said):
    """A box script runs to its end through a network drop, in the middle of its run or before it starts. Mid-run,
    the call in flight and the next three fail with ssh's own status and each failed poll is asked again; before the
    start, every try of the bundle's send fails with ssh's own status and the send is sent again. Either way its
    status and result arrive and every dropped call was made. A run held in one ssh session lost the script with the
    session, a failed poll read as the run's end would end a run that is still going, and a send whose every try
    failed, read as the run's end, would end it before its script started."""
    rental = a_rental(tmp_path, wait_s=60.0)
    (rental.run_dir / "commit.bundle").write_bytes(b"")
    (rental.run_dir / "job.sh").write_text(script, encoding="utf-8")
    (box_home / "drops").write_text(drops, encoding="utf-8")
    box = Box(host="127.0.0.1", port=2222, run_dir=rental.run_dir, backoff_s=FAST.backoff_s)

    ended = run_script(box, rental, "job.sh", pacing=FAST)

    assert ended == 0
    assert (box_home / "work" / "out" / "result").read_text(encoding="utf-8") == "whole\n"
    assert said in capsys.readouterr().out
    assert (box_home / "drops").read_text(encoding="utf-8") == "0"


# why: a start time no process on this machine has, as ps prints one
LONG_AGO = "Thu Jan 1 00:00:00 1970"


def restarted(home: Path) -> None:
    """The box script started in `home` ended with its session and no status written, and the box's first process
    read as started anew, as after a spot preemption and its revive."""
    marker = home / "box.sh.fence" / "start"
    group, born, _ = marker.read_text(encoding="utf-8").splitlines()
    os.killpg(int(group), signal.SIGKILL)
    marker.write_text(f"{group}\n{born}\n{LONG_AGO}\n", encoding="utf-8")


# why: an mv and an ln first on the box's PATH, each the tool its name says, that, while `hold-mv` is in the box's
# home, put a start marker in place and then hold its start there, before the start's next step, writing `held-mv` so
# a test knows; a restart's kill ends the hold, which otherwise ends ten seconds on
HELD_MV = (
    '#!/bin/sh\n"/bin/${0##*/}" "$@" || exit\n'
    'test -e hold-mv && case "$2" in */start) echo held > held-mv; sleep 10;; esac\nexit 0\n'
)


def restarted_once_marked(home: Path, run_dir: Path, script: str) -> None:
    """The box script `script`, started in `home` as `started_by_a_dead_operator` starts it, `restarted` at the first
    instant the box shows it started: its start marker in place, held there by HELD_MV, and nothing after it run."""
    (home / "hold-mv").touch()
    started_by_a_dead_operator(home, run_dir, script)
    assert written(home / "held-mv")
    restarted(home)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-16")
def test_a_poll_reads_a_script_its_boxs_restart_ended_as_ended(tmp_path, box_home, capsys):
    """A script whose box restarted mid-run, its session gone with no status written and the box's first process
    started anew, as after a spot preemption and its revive, reads as ended with status 137 and a line that says why.
    A poll that read it as running would wait until the rental's deadline, two days on a kept box."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    started_by_a_dead_operator(box_home, run_dir, "sleep 30\n")
    restarted(box_home)

    seen = looked(Box(host="127.0.0.1", port=2222, run_dir=run_dir), run_dir, "box.sh", call_s=10.0)

    assert seen is not None
    assert seen[0] == 137
    assert "the box restarted while box.sh ran" in capsys.readouterr().out


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_attach_takes_a_run_whose_operator_died_to_its_teardown(tmp_path, stand_in, box_home):
    """attach takes over a run whose box script started and whose operator process died: it polls the script to its
    end, copies the lane's results back whole, proves them, destroys the box and passes. Nothing could finish such a
    run, so its box billed with its results on it until someone destroyed both."""
    cli = stand_in(tmp_path / "cli", [RUNNING])
    rental = a_rental(tmp_path, wait_s=60.0, script="started", vastai=cli.vast.cli)
    staged_results(box_home)
    started_by_a_dead_operator(box_home, rental.run_dir, "sleep 0.5; mkdir -p work; mv staged work/out\n")

    args = gpu_run_args.parse_arguments(["attach", "--run-dir", str(rental.run_dir)])
    status = gpu_run.attach(args, pause_s=0.0, pacing=FAST)

    assert gpu_run.COMMANDS[args.command] is gpu_run.attach
    assert (status, cli.listed(), recorded_state(rental.run_dir)) == (EXIT_PASS, [], "destroyed")
    assert (rental.run_dir / "results" / "gpu.json").is_file()


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_a_stop_mid_run_and_a_second_in_the_teardown_leave_the_box_for_its_guard(
    tmp_path, stand_in, box_home, monkeypatch, capsys
):
    """attach, through gpu-run's own entry, takes a SIGTERM while its box script still runs as an interrupt, and its
    teardown, which a second signal (SIGINT) cannot cut short, finds the script unfinished, so it leaves the box with
    the commands that finish or end it, exit 3, the record left: no proof says the box holds nothing more. The
    interrupt escaped the teardown and left the box billing, and a teardown read a script still writing as one that
    never reached its lane and destroyed its box."""
    monkeypatch.setenv("OPERATOR_PID", str(os.getpid()))
    # why: a provider 0.5 s slow to show the box, as a slow API is, or as coverage's tracer on a loaded runner makes
    # attach, so the box script runs well ahead of attach and its stops have to wait for attach's steps
    cli = stand_in(tmp_path / "cli", [RUNNING | {"show_s": 0.5}])
    rental = a_rental(tmp_path, wait_s=60.0, script="started", vastai=cli.vast.cli)
    # why: the stops go to this process, which runs attach, each once the step it stops is held at the box, the SIGTERM
    # at attach's look at the script's fence and the SIGINT at its teardown's. Timed from the script's start instead,
    # the SIGTERM reaches attach before it sees the box and the SIGINT reaches this pytest worker after attach returns
    stops = f'{ON_A_HELD_CALL}; kill -TERM "$OPERATOR_PID"; {ON_A_HELD_CALL}; kill -INT "$OPERATOR_PID"; '
    started_by_a_dead_operator(box_home, rental.run_dir, f"{stops}rm -f hold; sleep 30\n")
    (box_home / "hold").write_text("box.sh.fence", encoding="utf-8")

    status = gpu_run.main(["attach", "--run-dir", str(rental.run_dir)])

    said = capsys.readouterr().out
    assert (status, cli.listed(), recorded_state(rental.run_dir)) == (EXIT_BOX_LEFT, [INSTANCE_ID], "left")
    assert "interrupted: the teardown" in said
    assert "signal 2 noted: the teardown runs on" in said
    assert "box.sh has not ended" in said


@contextmanager
def stopped_as_said(words: str) -> Iterator[None]:
    """Inside, this process gets a SIGTERM as the first line holding `words` is said, sent by a trace function at the
    call of `say` for it, the one instant no test reaches by timing; the trace function set before goes back after."""
    code = say.__code__
    sent: list[str] = []

    def called(frame: FrameType, event: str, _: object) -> None:
        if event == "call" and frame.f_code is code and not sent and words in str(frame.f_locals["message"]):
            sent.append(words)
            signal.raise_signal(signal.SIGTERM)

    previous = sys.gettrace()
    sys.settrace(called)
    try:
        yield
    finally:
        sys.settrace(previous)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize("command", ["run", "keep"])
def test_a_stop_as_the_steps_end_is_said_is_only_noted_and_the_teardown_follows(
    tmp_path, stand_in, offer, capsys, command
):
    """run and keep, through gpu-run's own entry, whose steps end on the provider's refusal of the rental's key, only
    note a SIGTERM that lands as they say that refusal, and their teardown follows: its one destroy call, which the
    stand-in fails here, leaves the box listed and its record left, exit 3. The stop is real, sent by a trace function
    as the line is said, the one instant no test reaches by timing. A stop raised there, outside the teardown's shield,
    would end the command with no teardown and no destroy call, its box billing until its guard."""
    cli = stand_in(tmp_path / "cli", [], offers=[offer], created=NEVER_STARTED | {"attach_refused": True})
    run_dir = tmp_path / "run"
    argv = [command, *ERFAN_ON_VAST, "--max-usd", "1.0", "--hours", "1.0", "--run-dir", str(run_dir)]

    with stopped_as_said("did not attach the key"):
        status = gpu_run.main([*argv, "--vastai", cli.vast.cli])

    served = [json.loads(line) for line in (cli.folder / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    destroys = [words for words in served if words[0] == "destroy"]
    noted = "signal 15 noted" in capsys.readouterr().out
    assert (status, destroys, recorded_state(run_dir), noted) == (
        EXIT_BOX_LEFT,
        [["destroy", "instance", str(INSTANCE_ID), "-y"]],
        "left",
        True,
    )


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("case", "outcome"),
    [
        pytest.param("the-provider-fails", (EXIT_BOX_LEFT, [INSTANCE_ID], "left"), id="the-provider-fails"),
        pytest.param("the-log-stays", (EXIT_BOX_LEFT, [INSTANCE_ID], "left"), id="the-log-cannot-be-copied"),
        pytest.param("the-log-arrives-short", (EXIT_BOX_LEFT, [INSTANCE_ID], "left"), id="the-log-arrives-corrupt"),
        pytest.param("the-destroy-fails", (EXIT_BOX_LEFT, [INSTANCE_ID], "left"), id="the-destroy-fails"),
        pytest.param("never-started", (EXIT_FAIL, [], "destroyed"), id="starting-but-never-started"),
        pytest.param("started", (EXIT_PASS, [], "destroyed"), id="starting-and-started"),
        pytest.param("left-by-a-teardown", (EXIT_PASS, [], "destroyed"), id="left-by-a-teardown"),
    ],
)
def test_attach_destroys_a_box_only_on_proof_that_it_holds_nothing_more(tmp_path, stand_in, box_home, case, outcome):
    """attach destroys a run's box only on positive proof that it holds nothing more to keep: the record says the
    script was starting, the box's start marker says it never started, and it is destroyed; it started, ran to its
    end, its log and results came back whole, and it is destroyed. A provider that fails to show the box, the log of
    a script that ended without results that cannot be copied back or comes back with the size the box gives for it
    but another digest, and a destroy the provider fails each leave the box, with its record written. attach
    destroyed a box it could not see, threw away a log it could not copy, took no record that was only starting or
    whose box a teardown had left, and a failed destroy ended its teardown before the record."""
    faults = {"the-provider-fails": {"show_fails": True}, "the-destroy-fails": {"destroy_fails": 6}}
    cli = stand_in(tmp_path / "cli", [RUNNING | faults.get(case, {})])
    script = "starting" if case in {"never-started", "started"} else "started"
    state = "left" if case == "left-by-a-teardown" else "created"
    rental = a_rental(tmp_path, wait_s=60.0, script=script, state=state, vastai=cli.vast.cli)
    staged_results(box_home)
    run = "echo the setup failed\n" if case.startswith("the-log") else "mkdir -p work; mv staged work/out\n"
    if case != "never-started":
        started_by_a_dead_operator(box_home, rental.run_dir, run)
    if case == "the-log-stays":
        (box_home / "fetch-fails").touch()
    if case == "the-log-arrives-short":
        (box_home / "fetch-corrupts").write_text("9", encoding="utf-8")

    args = gpu_run_args.parse_arguments(["attach", "--run-dir", str(rental.run_dir)])
    status = gpu_run.attach(args, pause_s=0.0, pacing=FAST)

    assert (status, cli.listed(), recorded_state(rental.run_dir)) == outcome


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("script", "start", "script_status"),
    [("exit 3\n", started_by_a_dead_operator, 3), ("sleep 30\n", restarted_once_marked, 137)],
    ids=["its-script-ended-on-its-own", "its-boxs-restart-ended-its-script"],
)
def test_the_record_of_a_box_attach_destroyed_keeps_how_its_script_ended(
    tmp_path, stand_in, box_home, monkeypatch, script, start, script_status
):
    """attach keeps in the record of the box it destroyed the exit status it read for the box's script: the script's
    own, or 137 when the box's restart ended it before it wrote one, as GCP's stop and attach's start do, here at the
    first instant the box shows it started, before the script ran. tools/land reads it to tell a script that ended on
    its own, whose red stands, from one the stop killed, whose lane it rents again; without it, a setup that failed on
    its own just before a preemption would be rented again, and a green rerun would land over the red. A start that
    wrote its marker before it made the script's log left a box restarted at that instant with no log to copy back, so
    attach left it billing until its guard."""
    held = tmp_path / "held"
    held.mkdir()
    for name in ("mv", "ln"):
        (held / name).write_text(HELD_MV, encoding="utf-8")
        (held / name).chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join((str(held), os.environ["PATH"])))
    cli = stand_in(tmp_path / "cli", [RUNNING])
    rental = a_rental(tmp_path, wait_s=60.0, script="started", vastai=cli.vast.cli)
    start(box_home, rental.run_dir, script)

    args = gpu_run_args.parse_arguments(["attach", "--run-dir", str(rental.run_dir)])
    status = gpu_run.attach(args, pause_s=0.0, pacing=FAST)

    record = json.loads((rental.run_dir / "rental.json").read_text(encoding="utf-8"))
    assert (status, record["state"], record.get("script_status")) == (EXIT_FAIL, "destroyed", script_status)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("fault", "link_bytes"),
    [
        pytest.param({}, "4096", id="a-results-copy-the-link-cut"),
        pytest.param({"destroy_fails": 1}, "1000000", id="a-destroy-the-provider-failed"),
    ],
)
def test_attach_after_a_teardown_left_the_box_proves_a_fresh_copy_and_destroys_it(
    tmp_path, stand_in, box_home, fault, link_bytes
):
    """A teardown that leaves the box, its copy of the lane's results cut after 4 KiB, which scp leaves as a partial
    tree with its 255, or its copy proven and its destroy failed, is followed by the attach it names, which copies the
    results whole into a folder of its own, proves them, puts them in place of what the teardown left, the proven
    copy set aside first, since a rename onto a folder that holds files fails, destroys the box and passes, results/
    holding the manifest's files and nothing nested. The attach's scp nested its whole copy inside what was there and
    exited 0, the proof read the copy at the top, a partial one, and every attach and destroy after it left the box
    billing until its guard ended it."""
    cli = stand_in(tmp_path / "cli", [RUNNING | fault])
    rental = a_rental(tmp_path, wait_s=60.0, script="started", vastai=cli.vast.cli)
    staged_results(box_home, {"gpu-lane.log": f"GPU COMMIT {COMMIT}\n".encode() * 1024})
    started_by_a_dead_operator(box_home, rental.run_dir, "mkdir -p work; mv staged work/out\n")
    args = gpu_run_args.parse_arguments(["attach", "--run-dir", str(rental.run_dir)])
    (box_home / "fetch-fails").write_text(link_bytes, encoding="utf-8")
    first = (gpu_run.attach(args, pause_s=0.0, pacing=FAST), cli.listed())
    (box_home / "fetch-fails").unlink()

    status = gpu_run.attach(args, pause_s=0.0, pacing=FAST)

    results = sorted(entry.name for entry in (rental.run_dir / "results").iterdir())
    assert (first, status, cli.listed(), recorded_state(rental.run_dir), results) == (
        (EXIT_BOX_LEFT, [INSTANCE_ID]),
        EXIT_PASS,
        [],
        "destroyed",
        ["MANIFEST.sha256", "gpu-lane.log", "gpu.json"],
    )


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("script", "ready", "outcome"),
    [
        pytest.param(
            "echo started; mkdir -p work/out; echo partial > work/out/gpu-lane.log; sleep 5\n",
            "box.sh.log",
            (EXIT_BOX_LEFT, [INSTANCE_ID], "left", "started", True, False),
            id="a-script-still-running",
        ),
        pytest.param(
            "echo started; i=0; while [ $i -lt 2500 ]; do echo tick $i; i=$((i + 1)); sleep 0.002; done\n",
            "box.sh.log",
            (EXIT_BOX_LEFT, [INSTANCE_ID], "left", "started", True, False),
            id="a-script-still-writing-its-log",
        ),
        pytest.param(
            "echo started; mkdir -p work; mv staged work/out\n",
            "box.sh.status",
            (EXIT_PASS, [], "destroyed", "started", True, False),
            id="a-lane-that-passed-in-the-waits-last-seconds",
        ),
    ],
)
def test_a_teardown_given_the_deadlines_status_judges_the_run_by_the_scripts_own(
    tmp_path, capsys, stand_in, box_home, script, ready, outcome
):
    """A run's teardown given PAST_DEADLINE, 124, the status the wait returns once the rental's deadline passes before
    the box script writes its own, reads the script's status on the box and judges the run by it, never by 124: a
    script still running, quiet or writing to its log all through the teardown, leaves the box for its guard, exit 3,
    the record left, its log so far copied home, since nothing reaches the box after this before its guard ends it; a
    lane that passed after the wait's last look has its results copied, the box destroyed and the run passed. The
    outcome is the exit status, the instances left, the record's state, the copied log's first line, whether the copy
    is a prefix of the box's log and whether the teardown said the script ended with 124. Taking that 124 for the
    script's own exit destroyed a box whose script still ran, its partial out/ and its log unread, and failed a lane
    that passed; and a log that grew between its proof and its fetch never arrived whole, so its only copy stayed on a
    box its guard then destroyed."""
    cli = stand_in(tmp_path / "cli", [RUNNING])
    rental = a_rental(tmp_path, wait_s=60.0, script="started", vastai=cli.vast.cli)
    staged_results(box_home)
    started_by_a_dead_operator(box_home, rental.run_dir, script)
    assert written(box_home / ready)
    seen = gpu_run.Seen(box=Box(host="127.0.0.1", port=2222, run_dir=rental.run_dir), lane=PAST_DEADLINE)

    status = gpu_run.torn_down(VastRenter(cli.vast), rental, seen, pause_s=0.0, pacing=FAST)

    log = rental.run_dir / "box.log"
    copied = log.read_text(encoding="utf-8") if log.is_file() else ""
    prefix = (box_home / "box.sh.log").read_text(encoding="utf-8").startswith(copied)
    said_124 = "exit status 124" in capsys.readouterr().out
    shown = (status, cli.listed(), recorded_state(rental.run_dir), copied.partition("\n")[0], prefix, said_124)
    assert shown == outcome


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_a_start_that_arrives_after_attach_cancelled_it_never_runs_the_script(
    tmp_path, stand_in, box_home, program, monkeypatch
):
    """attach on a run whose script was starting, on a box no start has reached yet, takes the script's fence with one
    mkdir as a cancel and destroys the box, and a start that reaches the box after it, as one in a session of its own
    can, finds the fence taken and never runs the script; the stand-in setsid, which writes the pid of the start's
    shell, launches it on every host, so the test waits for that shell to end. attach read a missing marker as proof
    that the script never started, so a late start could still run it on a box already given up."""
    launcher = tmp_path / "launcher"
    launcher.mkdir()
    (launcher / "setsid").symlink_to(program)
    monkeypatch.setenv("PATH", os.pathsep.join((str(launcher), os.environ["PATH"])))
    cli = stand_in(tmp_path / "cli", [RUNNING])
    rental = a_rental(tmp_path, wait_s=60.0, script="starting", vastai=cli.vast.cli)
    (box_home / "box.sh").write_text(": > ran\n", encoding="utf-8")

    status = gpu_run.attach(gpu_run_args.parse_arguments(["attach", "--run-dir", str(rental.run_dir)]), pause_s=0.0)
    late = Box(host="127.0.0.1", port=2222, run_dir=rental.run_dir).ssh(named(START, "box.sh"), timeout_s=10.0)
    attempt = int((box_home / "setsid.pids").read_text(encoding="utf-8").split()[-1])

    assert (status, cli.listed(), late, ended(attempt), (box_home / "ran").exists()) == (EXIT_FAIL, [], 0, True, False)


# why: a ps first on the box's PATH that prints nothing, as a lookup that gives no start time does
SILENT_PS = "#!/bin/sh\nexit 0\n"
# why: an mv and an ln first on the box's PATH, each the tool its name says, that, while `hold-start` is in the box's
# home, hold a start just before it puts its marker in place, its fence taken and unmarked, writing `held-start` so a
# test knows; the hold ends once `hold-start` goes, or ten seconds on
UNMARKED_MV = (
    '#!/bin/sh\ncase "$2" in */start) test -e hold-start && echo held > held-start && '
    'for _ in $(seq 1000); do test -e hold-start || break; sleep 0.01; done;; esac\nexec "/bin/${0##*/}" "$@"\n'
)
# why: the box's tools each case stands in for, each program's text by the name it takes on the box's PATH
UNMARKING = {"ps": {"ps": SILENT_PS}, "marker": {"mv": UNMARKED_MV, "ln": UNMARKED_MV}}


def first_on_the_boxs_path(
    folder: Path, monkeypatch: pytest.MonkeyPatch, program: Path, tools: Mapping[str, str]
) -> None:
    """`tools`, each a program's text by the name it takes, in `folder`, first on the box's PATH with the stand-in
    setsid, which writes the pid of each start's shell to `setsid.pids` in the box's home."""
    folder.mkdir()
    (folder / "setsid").symlink_to(program)
    for name, text in tools.items():
        (folder / name).write_text(text, encoding="utf-8")
        (folder / name).chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join((str(folder), os.environ["PATH"])))


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("tool", "taken"),
    [
        pytest.param("ps", "box.sh.status", id="a-start-whose-ps-gave-no-start-time"),
        pytest.param("marker", "held-start", id="a-start-that-marks-the-fence-after-attach"),
    ],
)
def test_attach_destroys_a_box_whose_start_took_the_fence_and_never_marked_it(
    tmp_path, stand_in, box_home, program, monkeypatch, tool, taken
):
    """attach on a run whose start took the script's fence and wrote no start marker in it marks the fence cancelled
    and destroys the box, the script never run: a start whose ps gave no start time, which wrote its status 126 and
    ended, and a start still on its way, which marks the fence only once attach has returned and then ends at the
    cancel. The second holds the fence as a restart at that instant leaves it, as a spot preemption can. The outcome is
    attach's exit status, the instances left, the record's state, whether the start's shell ended and whether the
    script ran. attach read such a fence as unknown, so it polled until the deadline and its teardown left the box
    billing until its guard, and the start still on its way then ran the script on a box already given up."""
    first_on_the_boxs_path(tmp_path / "tools", monkeypatch, program, UNMARKING[tool])
    cli = stand_in(tmp_path / "cli", [RUNNING])
    rental = a_rental(tmp_path, wait_s=3.0, script="started", vastai=cli.vast.cli)
    (box_home / "box.sh").write_text(": > ran\n", encoding="utf-8")
    (box_home / "hold-start").touch()
    assert Box(host="127.0.0.1", port=2222, run_dir=rental.run_dir).ssh(named(START, "box.sh"), timeout_s=10.0) == 0
    assert written(box_home / taken)

    status = gpu_run.attach(gpu_run_args.parse_arguments(["attach", "--run-dir", str(rental.run_dir)]), pause_s=0.0)
    (box_home / "hold-start").unlink()
    start = int((box_home / "setsid.pids").read_text(encoding="utf-8").split()[-1])

    shown = (status, cli.listed(), recorded_state(rental.run_dir), ended(start), (box_home / "ran").exists())
    assert shown == (EXIT_FAIL, [], "destroyed", True, False)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
def test_a_cancel_before_a_starts_marker_still_says_so_once_that_start_goes_on(
    tmp_path, box_home, program, monkeypatch
):
    """A teardown's cancel of a fence whose start has not put its marker in place yet says the script never ran, and
    once that start goes on and ends, a second cancel, as attach's teardown asks after attach's own, says the same,
    the script never run. The outcome is the first answer, whether the start ended, the second answer and whether the
    script ran. A start that marked the fence after the first cancel ended at its look for that cancel and left its
    marker there, so the second cancel read the script as started, the poll read it as running, and the teardown left
    the box billing until its guard."""
    first_on_the_boxs_path(tmp_path / "tools", monkeypatch, program, UNMARKING["marker"])
    (box_home / "box.sh").write_text(": > ran\n", encoding="utf-8")
    (box_home / "hold-start").touch()
    box = Box(host="127.0.0.1", port=2222, run_dir=tmp_path)
    assert box.ssh(named(START, "box.sh"), timeout_s=10.0) == 0
    assert written(box_home / "held-start")

    first = fenced(box, "box.sh", call_s=10.0)
    (box_home / "hold-start").unlink()
    gone = ended(int((box_home / "setsid.pids").read_text(encoding="utf-8").split()[-1]))
    second = fenced(box, "box.sh", call_s=10.0)

    assert (first, gone, second, (box_home / "ran").exists()) == (False, True, False, False)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("script", "kept", "outcome"),
    [
        pytest.param("echo the setup failed\n", "box.log", EXIT_FAIL, id="the-log-of-a-script-without-results"),
        pytest.param("mkdir -p work; mv staged work/out\n", "results", EXIT_PASS, id="the-lanes-results"),
    ],
)
def test_what_a_box_held_is_on_the_disk_itself_before_the_box_is_destroyed(
    tmp_path, stand_in, box_home, monkeypatch, script, kept, outcome
):
    """attach asks the provider to destroy a box only once what it proved the box held is on the disk itself: the log
    of a script that ended without results, or the lane's results, each synced before its rename into place, and the
    run folder synced after that rename and before the destroy. Each was renamed into place from the operating
    system's cache, so a power loss after the destroy could take the only copy left."""
    cli = stand_in(tmp_path / "cli", [RUNNING])
    rental = a_rental(tmp_path, wait_s=60.0, script="started", vastai=cli.vast.cli)
    staged_results(box_home)
    started_by_a_dead_operator(box_home, rental.run_dir, script)
    events: list[tuple[str, int]] = []
    real = (os.fsync, fcntl.fcntl, subprocess.Popen, os.replace, os.rename)

    def fsync(descriptor: int) -> None:
        events.append(("sync", os.fstat(descriptor).st_ino))
        real[0](descriptor)

    def full_fsync(descriptor: int, command: int, *rest: int) -> object:
        if command == getattr(fcntl, "F_FULLFSYNC", None):
            events.append(("sync", os.fstat(descriptor).st_ino))
        return real[1](descriptor, command, *rest)

    def popen(argv: Any, *rest: Any, **options: Any) -> object:
        if "destroy" in list(argv):
            events.append(("destroy", 0))
        return real[2](argv, *rest, **options)

    def replace(source: Any, target: Any) -> None:
        events.append(("rename", os.stat(source).st_ino))
        real[3](source, target)

    def rename(source: Any, target: Any) -> None:
        events.append(("rename", os.stat(source).st_ino))
        real[4](source, target)

    traced = (
        (os, "fsync", fsync),
        (fcntl, "fcntl", full_fsync),
        (subprocess, "Popen", popen),
        (os, "replace", replace),
        (os, "rename", rename),
    )
    for module, name, spy in traced:
        monkeypatch.setattr(module, name, spy)

    status = gpu_run.attach(gpu_run_args.parse_arguments(["attach", "--run-dir", str(rental.run_dir)]), pause_s=0.0)

    entry, folder = os.stat(rental.run_dir / kept).st_ino, os.stat(rental.run_dir).st_ino
    renamed, destroyed = events.index(("rename", entry)), events.index(("destroy", 0))
    entry_synced = ("sync", entry) in events[:renamed]
    folder_synced = ("sync", folder) in events[renamed:destroyed]
    assert (status, cli.listed(), entry_synced, folder_synced) == (outcome, [], True, True)


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-16")
def test_a_failed_call_waits_no_longer_than_the_cap_however_many_came_before():
    """The wait after a failed call doubles up to the pacing's cap and stays there for any count of failures in a
    row, 2,000 among them, which a doubling computed before its cap overflowed."""
    assert [FAST.backoff_s(failed) for failed in (1, 2, 3, 4, 2_000)] == [0.05, 0.1, 0.2, 0.2, 0.2]


# why: a child's line that prints the id of the session it runs in
SESSION = "import os; print(os.getsid(0))"


def ssh_session(tmp_path: Path) -> str:
    """The session an ssh call to the box runs its command in, the last word of the call's log."""
    log = tmp_path / "session"
    Box(host="127.0.0.1", port=2222, run_dir=tmp_path).ssh(f"python3 -c '{SESSION}'", timeout_s=10.0, log=log)
    return log.read_text(encoding="utf-8").split()[-1]


def provider_session(_: Path) -> str:
    """The session a provider's CLI runs in, as every gcloud and AWS CLI call runs through `Wait.run`."""
    return Wait.of(10.0).run([sys.executable, "-c", SESSION]).stdout


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
@pytest.mark.usefixtures("box_home")
@pytest.mark.parametrize("session_of", [ssh_session, provider_session], ids=["ssh-to-the-box", "gcloud-or-aws-cli"])
def test_a_call_to_the_box_or_its_provider_runs_in_a_session_of_its_own(tmp_path, session_of):
    """Each ssh call and each gcloud or AWS CLI call runs in a session of its own, so an operator's ^C at the terminal,
    which goes to this process's group, never reaches a call the teardown still needs. The ssh calls shared the
    terminal's group, and a second ^C killed the teardown's own destroy; the provider calls did, and a ^C in a
    teardown killed a cloud box's owner read, so the box was kept billing with its records on it."""
    assert int(session_of(tmp_path)) != os.getsid(0)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-18")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
def test_a_runs_box_is_created_with_the_deadline_guard_in_its_on_start(tmp_path, stand_in, offer):
    """run creates its box with the deadline guard in its on-start, armed for the run's deadline and label, so a box
    whose operator never comes back is destroyed at its deadline by its own key; here the provider stops the box
    before it runs and fails to destroy it, exit 3. A run's box had no guard, so a closed laptop left it billing."""
    cli = stand_in(tmp_path / "cli", [], offers=[offer], created=NEVER_STARTED)
    argv = ["run", *ERFAN_ON_VAST, "--max-usd", "1.0", "--hours", "1.0", "--run-dir", str(tmp_path / "run")]

    status = gpu_run.main([*argv, "--vastai", cli.vast.cli])

    served = [json.loads(line) for line in (tmp_path / "cli" / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    create = next(words for words in served if words[:2] == ["create", "instance"])
    onstart = create[create.index("--onstart-cmd") + 1]
    deadline = json.loads((tmp_path / "run" / "rental.json").read_text(encoding="utf-8"))["deadline"]
    assert status == EXIT_BOX_LEFT
    assert "deadline-guard.sh" in onstart
    assert f" {deadline} " in onstart
    assert create[create.index("--label") + 1] in onstart


def checkpoint_record(name: str) -> bytes:
    """A checkpoint step's JUnit record whose test suite holds one property `name[stage-<i>]` for each of V4 Flash's
    three stages, each stating an excess, as pytest's `record_testsuite_property` writes them."""
    value = html.escape(json.dumps({"excess": 3_300_249_152}), quote=True)
    listed = "".join(f'<property name="{name}[stage-{stage}]" value="{value}" />' for stage in range(3))
    suite = f'<testsuite name="pytest" tests="1"><properties>{listed}</properties></testsuite>'
    return f"<testsuites>{suite}</testsuites>".encode()


@pytest.mark.model
@pytest.mark.assertion("HEADROOM-2")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("properties", "status"),
    [
        pytest.param("mem-1", EXIT_PASS, id="every-stage-measured"),
        pytest.param("flash-stage-load", EXIT_FAIL, id="nothing-measured"),
    ],
)
def test_an_attached_measuring_run_passes_only_when_its_record_shows_every_stages_excess(
    tmp_path, stand_in, box_home, properties, status
):
    """attach takes over a V4 Flash measuring run with the model and the headroom its record keeps, as run writes them,
    so its teardown judges the measurement as run's would have: a passing lane whose checkpoint record holds MEM-1's
    excess for the three stages passes, and one whose record holds only the stages' loads fails, the box destroyed
    either way. An attach that rebuilt the rental without them passed a measuring run that measured nothing."""
    cli = stand_in(tmp_path / "cli", [RUNNING])
    rental = a_rental(tmp_path, wait_s=60.0, script="started", vastai=cli.vast.cli)
    record = rental.run_dir / "rental.json"
    measuring = {"checkpoint": FLASH_0731_ID, "measure_headroom_bytes": 33_554_432_000}
    record.write_text(json.dumps(json.loads(record.read_text(encoding="utf-8")) | measuring), encoding="utf-8")
    staged_results(box_home, {"gpu-checkpoint.xml": checkpoint_record(properties)})
    started_by_a_dead_operator(box_home, rental.run_dir, "mkdir -p work; mv staged work/out\n")

    attached = gpu_run.attach(
        gpu_run_args.parse_arguments(["attach", "--run-dir", str(rental.run_dir)]), pause_s=0.0, pacing=FAST
    )

    assert (attached, cli.listed(), recorded_state(rental.run_dir)) == (status, [], "destroyed")


@pytest.mark.model
@pytest.mark.assertion("HEADROOM-2")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    "measuring",
    [
        pytest.param({"checkpoint": FLASH_0731_ID, "measure_headroom_bytes": "33554432000"}, id="headroom-as-text"),
        pytest.param({"checkpoint": FLASH_0731_ID, "measure_headroom_bytes": 0}, id="headroom-of-nothing"),
        pytest.param({"checkpoint": 731, "measure_headroom_bytes": 33_554_432_000}, id="model-as-a-number"),
        pytest.param({"measure_headroom_bytes": 33_554_432_000}, id="headroom-without-its-model"),
        pytest.param({"checkpoint": FLASH_0731_ID}, id="model-without-its-headroom"),
    ],
)
def test_attach_refuses_a_measuring_record_it_cannot_read(tmp_path, stand_in, box_home, measuring):
    """attach refuses, naming both fields, a record whose measuring run's model and headroom are not a model id and
    whole bytes above zero, or that keeps one without the other, before it acts on the box, which its guard still
    ends; a record that keeps neither is a run held to the measured headroom. Read as a run held to the measured
    headroom, such a record passed a measuring run whose results hold no stage's excess."""
    cli = stand_in(tmp_path / "cli", [RUNNING])
    rental = a_rental(tmp_path, wait_s=60.0, script="started", vastai=cli.vast.cli)
    record = rental.run_dir / "rental.json"
    record.write_text(json.dumps(json.loads(record.read_text(encoding="utf-8")) | measuring), encoding="utf-8")
    staged_results(box_home)
    started_by_a_dead_operator(box_home, rental.run_dir, "mkdir -p work; mv staged work/out\n")

    with pytest.raises(PreconditionError, match=r"checkpoint .* and measure_headroom_bytes"):
        gpu_run.attach(
            gpu_run_args.parse_arguments(["attach", "--run-dir", str(rental.run_dir)]), pause_s=0.0, pacing=FAST
        )

    assert (cli.listed(), recorded_state(rental.run_dir)) == ([INSTANCE_ID], "created")
