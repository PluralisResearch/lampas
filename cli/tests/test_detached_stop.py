"""A detached script's stop (RENTAL-20), on a box run here through the stand-ins for ssh and scp: a stop ends the
script's whole process group and no other, says the group is gone only once the box shows it gone, and keeps a start
it came before from ever running the script. A run's teardown and attach, which stop scripts this way, are
`test_detached.py`'s."""

import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from pluralis.cli.box import Box
from pluralis.cli.detached import (
    NOT_GONE,
    START,
    STOP,
    STOP_TICK_S,
    UNMARKED,
    Pacing,
    UnfilledMarkerError,
    filled,
    named,
    stop_every,
    stopped,
)

# why: polls 50 ms apart and a failed call asked again after 50 ms, doubled up to 200 ms, so a test's run ends fast
FAST = Pacing(poll_s=0.05, call_s=10.0, retry_s=0.05, retry_cap_s=0.2)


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


def within(seconds: float) -> Callable[[], float]:
    """The seconds left of a stop's time of `seconds`, from now."""
    end = time.monotonic() + seconds
    return lambda: end - time.monotonic()


def running(pid: int) -> bool:
    """Whether the process `pid` runs now."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# why: a script whose child, a shell of its own, sets its TERM trap, which marks a TERM it gets, then writes its pid
# as its ready mark and runs on for 20 s at most, so only KILL ends it and a stop that cannot leaves no process long
# after its test; the script waits on it
RUNS_ON_TERM = (
    "sh -c 'trap \"echo got > termed\" TERM; echo $$ > ready; for i in $(seq 400); do sleep 0.05; done' &\nwait\n"
)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-20")
def test_a_stop_run_by_dash_ends_the_scripts_whole_process_group(tmp_path, box_home):
    """A started script whose child marks a TERM it gets and runs on, its stop run by dash, the /bin/sh of Debian and
    Ubuntu, whose kill takes no `--`: the stop exits 0, the child marked the TERM, and KILL ended the child. A stop
    whose TERM dash refused would leave no mark, and one whose KILL it refused would leave the child running past its
    stop. What the stop leaves goes to the stand-in box's own stop afterwards, which checks the leader's start time
    before any signal, so the test never signals a group id that may be another's by then; a child that stop cannot
    end runs out its 20 s."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    started_by_a_dead_operator(box_home, run_dir, RUNS_ON_TERM)
    assert written(box_home / "ready")
    child = int((box_home / "ready").read_text(encoding="utf-8"))
    command = named(STOP, "box.sh", {"@TICKS@": "5", "@TICK@": str(STOP_TICK_S)})
    try:
        status = subprocess.run(["dash", "-c", command], cwd=box_home, check=False).returncode
        killed = ended(child)
    finally:
        stopped(Box(host="127.0.0.1", port=2222, run_dir=run_dir), "box.sh", within(10.0), FAST, grace_s=0.2)

    assert (status, (box_home / "termed").is_file(), killed) == (0, True, True)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-20")
@pytest.mark.parametrize(
    ("drops", "broken", "within_s", "said"),
    [(0, "", 10.0, True), (2, "", 10.0, True), (1000, "", 0.5, False), (0, "ps", 2.0, False), (0, "awk", 2.0, False)],
    ids=["network-up", "network-drops-twice", "network-down", "box-cannot-list-processes", "box-cannot-filter-them"],
)
def test_a_stop_ends_the_scripts_whole_process_group_and_says_so_only_once_the_box_shows_it_gone(
    tmp_path, box_home, monkeypatch, drops, broken, within_s, said
):
    """A started script that ignores TERM, with a child of its own that ignores it too. With the network up, or back
    after two failed calls, the stop ends both with KILL after its grace and says yes; while the network is down past
    its time, or the box's ps or awk fails, it says no and both still run, and a later stop ends them. A stop that
    signals only the script, gives up after one failed call, or reads a failed call, a sent TERM or a box that cannot
    look as the group gone, fails."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    started_by_a_dead_operator(box_home, run_dir, "trap '' TERM\nsleep 300 &\necho $! > child.pid\nsleep 300\n")
    for _ in range(500):
        if (box_home / "child.pid").is_file() and (box_home / "child.pid").read_text(encoding="utf-8").strip():
            break
        time.sleep(0.01)
    child = int((box_home / "child.pid").read_text(encoding="utf-8"))
    box = Box(host="127.0.0.1", port=2222, run_dir=run_dir)
    path = os.environ["PATH"]
    (tmp_path / "blind").mkdir()
    (tmp_path / "blind" / (broken or "unused")).write_text("#!/bin/sh\nexit 2\n", encoding="utf-8")
    (tmp_path / "blind" / (broken or "unused")).chmod(0o755)
    (box_home / "drops").write_text(str(drops), encoding="utf-8")
    monkeypatch.setenv("PATH", f"{tmp_path / 'blind'}{os.pathsep}{path}")
    answer = stopped(box, "box.sh", within(within_s), FAST, grace_s=0.2)
    after = running(child)
    (box_home / "drops").write_text("0", encoding="utf-8")
    monkeypatch.setenv("PATH", path)
    later = stopped(box, "box.sh", within(10.0), FAST, grace_s=0.2)
    assert (answer, after, later, ended(child)) == (said, not said, True, True)


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-20")
def test_a_fill_takes_each_word_as_it_is_and_refuses_a_marker_left_unfilled():
    """A template's markers are filled in one pass: a word that holds another marker's text, as a path can, comes out
    as it went in, and a template with a marker the words do not name is refused naming it. A fill that ran marker
    after marker over its own output would put a later word inside an earlier quoted one."""
    words = {"@RECORD@": "'body @LOG@'", "@LOG@": "'stage.log'"}

    assert filled("cat @RECORD@ @LOG@", words) == "cat 'body @LOG@' 'stage.log'"
    with pytest.raises(UnfilledMarkerError, match="@FENCE@"):
        filled("test -e @FENCE@", words)


def processes(text: str) -> list[int]:
    """The pids of this machine's processes whose command line holds `text`."""
    # why: -ww, since ps cuts each line at COLUMNS, which pytest's early import of readline sets to 80 for its children
    # on Ubuntu's Python, and an ssh client's address comes far past that
    listed = subprocess.run(["ps", "-A", "-ww", "-o", "pid=,args="], capture_output=True, text=True, check=True).stdout
    return [int(line.split()[0]) for line in listed.splitlines() if text in line]


@pytest.mark.model
@pytest.mark.assertion("RENTAL-20")
def test_a_stop_ends_the_calls_a_detached_script_made_to_another_box(tmp_path, box_home):
    """A detached script on the box runs a process that calls another box, as the ring's driver calls the stages'
    boxes, its calls kept in its own process group, and the call still runs when the script is stopped: the stop
    ends that call's client with the script's group. A client in a session of its own would outlive the stop and
    could still write into the records the teardown packs."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    remote = f"sleep {37 + secrets.randbelow(1000) / 1000:.3f}"
    caller = (
        f'"{sys.executable}" -c "from pathlib import Path; from pluralis.cli.box import Box; '
        f"Box(host='127.0.0.1', port=2222, run_dir=Path('{run_dir}'), own_session=False).ssh('{remote}', "
        'timeout_s=60)"\n'
    )
    client = f"root@127.0.0.1 {remote}"
    try:
        started_by_a_dead_operator(box_home, run_dir, caller)
        for _ in range(500):
            if processes(client):
                break
            time.sleep(0.01)
        calling = bool(processes(client))
        answer = stopped(Box(host="127.0.0.1", port=2222, run_dir=run_dir), "box.sh", within(10.0), FAST, grace_s=0.2)
        left = processes(client)
    finally:
        for pid in processes(remote):
            os.kill(pid, signal.SIGKILL)

    assert (calling, answer, left) == (True, True, [])


# why: a start time no process on this machine has, as ps prints one
LONG_AGO = "Thu Jan 1 00:00:00 1970"


def lstart(pid: int) -> str:
    """When the process `pid` started, as ps prints it with its spaces made single, as the start marker holds it."""
    found = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, check=True)
    return " ".join(found.stdout.split())


@pytest.mark.model
@pytest.mark.assertion("RENTAL-20")
@pytest.mark.parametrize(
    "case",
    ["its-ids-process-started-at-another-time", "the-boxs-first-process-started-anew", "a-stop-already-saw-it-gone"],
)
def test_a_stop_signals_no_group_but_the_one_its_start_made(tmp_path, box_home, case):
    """A script that ended at once, its fence's start marker then naming an unrelated live group: under a leader that
    started at another time than the marker says, as when its id went to another process after the group ended; on a
    box whose first process started at another time, as after a restart; or exactly, after a stop that already saw the
    start's group gone. Each stop says the group is gone and the unrelated group runs on. A stop that signalled the
    numeric id it kept would end whatever group holds that id now."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    started_by_a_dead_operator(box_home, run_dir, "true\n")
    box = Box(host="127.0.0.1", port=2222, run_dir=run_dir)
    marker = box_home / "box.sh.fence" / "start"
    _, born, boot = marker.read_text(encoding="utf-8").splitlines()
    other = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        identity = {
            "its-ids-process-started-at-another-time": (LONG_AGO, boot),
            "the-boxs-first-process-started-anew": (lstart(other.pid), LONG_AGO),
            "a-stop-already-saw-it-gone": (lstart(other.pid), boot),
        }[case]
        first = (
            stopped(box, "box.sh", within(10.0), FAST, grace_s=0.2) if case == "a-stop-already-saw-it-gone" else True
        )
        marker.write_text(f"{other.pid}\n{identity[0]}\n{identity[1]}\n", encoding="utf-8")

        answer = stopped(box, "box.sh", within(10.0), FAST, grace_s=0.2)
        alive = other.poll() is None
    finally:
        other.kill()
        other.wait()

    assert (born != LONG_AGO, first, answer, alive) == (True, True, True, True)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-20")
@pytest.mark.parametrize(
    ("tool", "script"),
    [
        ("ps", 'case " $* " in *lstart=*) case " $* " in *" -p 1 "*) ;; *) exit 1;; esac;; esac\nexec @REAL@ "$@"'),
        ("awk", "exit 2"),
    ],
    ids=["every-start-time-lookup-but-the-first-processs-fails", "the-box-cannot-filter-its-listing"],
)
def test_a_stop_that_cannot_look_up_its_groups_leader_signals_nothing(tmp_path, box_home, monkeypatch, tool, script):
    """A script that ended at once, its fence's start marker then naming an unrelated live group whose leader started
    at another time than the marker says, as when its id went to another process; the box's first process looks up
    as the marker says, but every other start-time lookup fails with no output, or the filter of the box's listing
    fails. The stop signals nothing and says the group is not shown gone, the unrelated group running on; once the
    box looks again a stop says it is gone. A stop that read a failed lookup's or filter's empty answer as a leader
    already gone would signal whatever group holds the id."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    started_by_a_dead_operator(box_home, run_dir, "true\n")
    box = Box(host="127.0.0.1", port=2222, run_dir=run_dir)
    marker = box_home / "box.sh.fence" / "start"
    boot = marker.read_text(encoding="utf-8").splitlines()[2]
    blind = tmp_path / "blind"
    blind.mkdir()
    (blind / tool).write_text(f"#!/bin/sh\n{script.replace('@REAL@', str(shutil.which(tool)))}\n", encoding="utf-8")
    (blind / tool).chmod(0o755)
    path = os.environ["PATH"]
    other = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        marker.write_text(f"{other.pid}\n{LONG_AGO}\n{boot}\n", encoding="utf-8")
        monkeypatch.setenv("PATH", f"{blind}{os.pathsep}{path}")
        unseen = stopped(box, "box.sh", within(5.0), FAST, grace_s=0.2)
        survived = other.poll() is None
        monkeypatch.setenv("PATH", path)
        seen = stopped(box, "box.sh", within(10.0), FAST, grace_s=0.2)
        alive = other.poll() is None
    finally:
        other.kill()
        other.wait()

    assert (unseen, survived, seen, alive) == (False, True, True, True)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-20")
def test_a_stop_signals_nothing_to_a_group_whose_leader_ended_while_a_process_of_it_runs(tmp_path, box_home):
    """A script that ended at once, its fence's start marker then naming an unrelated group whose leader ended and left
    a process of the group running, as when the id went to another session after the start's group ended. The stop
    signals nothing and says the group is not shown gone, the process running on; once that process ends, a stop says
    gone. A stop that read an absent leader as leave to signal the id would end the other session's process."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    started_by_a_dead_operator(box_home, run_dir, "true\n")
    box = Box(host="127.0.0.1", port=2222, run_dir=run_dir)
    marker = box_home / "box.sh.fence" / "start"
    _, born, boot = marker.read_text(encoding="utf-8").splitlines()
    leader = subprocess.Popen(
        ["sh", "-c", "sleep 30 > /dev/null 2>&1 < /dev/null & echo $!"],
        start_new_session=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    member = int(leader.communicate(timeout=10.0)[0])
    try:
        marker.write_text(f"{leader.pid}\n{born}\n{boot}\n", encoding="utf-8")
        unseen = stopped(box, "box.sh", within(5.0), FAST, grace_s=0.2)
        survived = running(member)
    finally:
        subprocess.run(["kill", "-KILL", str(member)], capture_output=True, check=False)
    over = ended(member)
    seen = stopped(box, "box.sh", within(10.0), FAST, grace_s=0.2)

    assert (unseen, survived, over, seen) == (False, True, True, True)


# why: a box script that leaves a mark when it runs, so a test sees whether a start ever ran it
MARKS = "touch ran\n"


@pytest.mark.model
@pytest.mark.assertion("RENTAL-20")
@pytest.mark.parametrize(
    "fails",
    ['*" -p 1 "*) ;; *) exit 1;;', '*" -p 1 "*) exit 1;;'],
    ids=["its-own-start-time", "the-boxs-first-processs-start-time"],
)
def test_a_start_that_cannot_look_up_a_start_time_runs_nothing_and_says_so(tmp_path, box_home, monkeypatch, fails):
    """A start whose ps gives no start time for its own process, or none for the box's first process, as a failing
    lookup does: it writes no start marker, never runs the script and leaves the status UNMARKED, so its waiter ends at
    once, and a stop then says the group is gone. A start that wrote its marker from the empty lookups would run a
    script whose marker lacks the identity every stop checks, so no stop could ever end it."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (box_home / "box.sh").write_text(MARKS, encoding="utf-8")
    blind = tmp_path / "blind"
    blind.mkdir()
    lookup = f'case " $* " in *lstart=*) case " $* " in {fails} esac;; esac\nexec {shutil.which("ps")} "$@"\n'
    (blind / "ps").write_text(f"#!/bin/sh\n{lookup}", encoding="utf-8")
    (blind / "ps").chmod(0o755)
    monkeypatch.setenv("PATH", f"{blind}{os.pathsep}{os.environ['PATH']}")
    box = Box(host="127.0.0.1", port=2222, run_dir=run_dir)
    status = box_home / "box.sh.status"

    launched = box.ssh(named(START, "box.sh"), timeout_s=10.0)
    for _ in range(500):
        if status.exists():
            break
        time.sleep(0.01)
    gone = stopped(box, "box.sh", within(5.0), FAST, grace_s=0.2)

    marked, ran = (box_home / "box.sh.fence" / "start").exists(), (box_home / "ran").exists()
    assert (launched, status.read_text(encoding="utf-8").strip(), marked, ran, gone) == (
        0,
        str(UNMARKED),
        False,
        False,
        True,
    )


@pytest.mark.model
@pytest.mark.assertion("RENTAL-20")
def test_a_stop_before_a_start_reaches_the_box_keeps_that_start_from_running(tmp_path, box_home):
    """A stop of a script no start has reached says yes, and the start that reaches the box after it, as one still on
    its way does, ends without running the script. A stop that read the missing start marker as nothing to do would
    leave the late start free to run after the records were packed."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (box_home / "box.sh").write_text(MARKS, encoding="utf-8")
    box = Box(host="127.0.0.1", port=2222, run_dir=run_dir)

    answer = stopped(box, "box.sh", within(10.0), FAST, grace_s=0.2)
    late = box.ssh(named(START, "box.sh"), timeout_s=10.0)
    time.sleep(0.5)

    assert (answer, late, (box_home / "ran").exists()) == (True, 0, False)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-20")
def test_a_stop_while_a_start_has_its_fence_but_no_marker_keeps_that_start_from_running(
    tmp_path, box_home, monkeypatch
):
    """A start holds its fence and is paused before it renames its start marker into place, the window between its
    mkdir and its marker: the stop says yes, and once the start goes on it ends without running the script. A stop that
    read the missing marker as nothing to do, or a start that ran without looking for the cancel, would run the script
    after the stop said its group was gone."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (box_home / "box.sh").write_text(MARKS, encoding="utf-8")
    held = tmp_path / "held"
    held.mkdir()
    for name in ("mv", "ln"):
        (held / name).write_text(
            '#!/bin/sh\ncase "$2" in */start) touch held-mv; while [ -e hold-mv ]; do sleep 0.01; done;; esac\n'
            'exec "/bin/${0##*/}" "$@"\n',
            encoding="utf-8",
        )
        (held / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{held}{os.pathsep}{os.environ['PATH']}")
    (box_home / "hold-mv").touch()
    box = Box(host="127.0.0.1", port=2222, run_dir=run_dir)
    assert box.ssh(named(START, "box.sh"), timeout_s=10.0) == 0
    for _ in range(500):
        if (box_home / "held-mv").exists():
            break
        time.sleep(0.01)

    answer = stopped(box, "box.sh", within(10.0), FAST, grace_s=0.2)
    (box_home / "hold-mv").unlink()
    time.sleep(0.5)

    assert (answer, (box_home / "held-mv").exists(), (box_home / "ran").exists()) == (True, True, False)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-5")
def test_a_stop_of_every_script_under_a_folder_keeps_any_later_start_there_from_running(tmp_path, box_home):
    """Once every detached script under ring/out is stopped, the start of a new script there, as a driver that outlived
    its stop sends, ends without running it. A stop that ended only the scripts it listed would let that start write
    after the folder was packed."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (box_home / "ring" / "out" / "head").mkdir(parents=True)
    (box_home / "ring" / "out" / "head" / "arm.sh").write_text(MARKS, encoding="utf-8")
    box = Box(host="127.0.0.1", port=2222, run_dir=run_dir)

    every = box.ssh(stop_every("ring/out", grace_s=0.2), timeout_s=10.0)
    late = box.ssh(named(START, "ring/out/head/arm.sh"), timeout_s=10.0)
    time.sleep(0.5)

    assert (every, late, (box_home / "ran").exists()) == (0, 0, False)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-5")
@pytest.mark.parametrize(
    "find",
    ["#!/bin/sh\nexit 1\n", '#!/bin/sh\necho "$1/other.sh.fence"\nexit 1\n'],
    ids=["listing-fails", "listing-cut-short"],
)
def test_a_stop_of_every_script_whose_fence_listing_fails_never_says_they_are_gone(
    tmp_path, box_home, monkeypatch, find
):
    """A script under ring/out ignores TERM; the box's find fails before it lists the script's fence, or lists one
    other fence and fails: the stop exits 7, one of NOT_GONE, and the script still runs. A stop that dropped find's
    status would read an empty or partial list as every group gone, and the box would be packed and released."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (box_home / "ring" / "out").mkdir(parents=True)
    (box_home / "ring" / "out" / "w.sh").write_text(
        "trap '' TERM\nsleep 300 &\necho $! > child.pid\nsleep 300\n", encoding="utf-8"
    )
    box = Box(host="127.0.0.1", port=2222, run_dir=run_dir)
    assert box.ssh(named(START, "ring/out/w.sh"), timeout_s=10.0) == 0
    for _ in range(500):
        if (box_home / "child.pid").is_file() and (box_home / "child.pid").read_text(encoding="utf-8").strip():
            break
        time.sleep(0.01)
    child = int((box_home / "child.pid").read_text(encoding="utf-8"))
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "find").write_text(find, encoding="utf-8")
    (broken / "find").chmod(0o755)
    path = os.environ["PATH"]
    monkeypatch.setenv("PATH", f"{broken}{os.pathsep}{path}")

    every = box.ssh(stop_every("ring/out", grace_s=0.2), timeout_s=10.0)
    after = running(child)
    monkeypatch.setenv("PATH", path)
    later = box.ssh(stop_every("ring/out", grace_s=0.2), timeout_s=10.0)

    assert (every, every in NOT_GONE, after, later, ended(child)) == (7, True, True, 0, True)
