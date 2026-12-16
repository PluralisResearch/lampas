"""exec and keep when another command runs beside them or one is killed part way: an exec beside a running one
(DEVBOX-10), an exec killed after its command ran (DEVBOX-11), an exec whose out/ never came back whole, whose
dispatch reaches the box late or whose folder the box can't make (DEVBOX-12), and a keep renting in a folder a rental
has yet to claim (DEVBOX-13). Each command runs in a process the `processes` fixture of `conftest.py` owns. Every
expected value is written by hand.
"""

import fcntl
import hashlib
import io
import json
import subprocess
import tarfile
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest

from pluralis.cli.rental import MANIFEST
from pluralis.testing import gpu_run, gpu_run_args

# why: these tests rent on vast, since GCP is the default provider
ERFAN_ON_VAST = ("--provider", "vast", "--owner", "erfan")

INSTANCE_ID = 58020251


COMMIT = "63d61b8a3e21327c94e79d3a9c80c49682c58660"


GUARD_LABEL = "erfan-gpu-dev-1a2b3c4d"


# why: the record the provider shows for a kept box that runs, with a direct ssh port
KEPT_RUNNING: dict[str, object] = {
    "id": INSTANCE_ID,
    "label": GUARD_LABEL,
    "actual_status": "running",
    "intended_status": "running",
    "status_msg": "Successfully loaded nvidia/cuda:13.0.3-devel-ubuntu24.04",
    "public_ipaddr": "127.0.0.1",
    "ports": {"22/tcp": [{"HostPort": "2222"}]},
}


RAN_ONCE: list[dict[str, object]] = [{"exec": 1, "commit": COMMIT, "command": ["true"], "state": "whole", "status": 0}]


# why: the files the box's pack holds, as its manifest lists them
PACKED_FILES = ("out.tar", "exit-status")


def seal(transfer: Path) -> None:
    """The box's word that its command exited 0, and the manifest of the pack and that word, as the box writes them."""
    (transfer / "exit-status").write_text("command 0\n", encoding="utf-8")
    lines = [f"{hashlib.sha256((transfer / name).read_bytes()).hexdigest()}  {name}" for name in PACKED_FILES]
    (transfer / MANIFEST).write_text("\n".join(lines) + "\n", encoding="utf-8")


def whole_pack(work: Path, files: dict[str, bytes]) -> None:
    """The transfer folder of an exec in `work`, holding `files` packed as the box packs out/, sealed."""
    transfer = work / "transfer"
    transfer.mkdir(parents=True)
    with tarfile.open(transfer / "out.tar", "w") as pack:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            pack.addfile(member, io.BytesIO(data))
    seal(transfer)


# why: a command that says it runs, then waits for the test's release, at most five seconds, and writes out/
WAITS = (
    ': > "$HOME/running"; for i in $(seq 500); do [ -f "$HOME/release" ] && break; sleep 0.01; done; printf a > out/a'
)


def arrived(out: Path) -> dict[str, str]:
    """The files an exec's out/ holds here, by name."""
    return {path.name: path.read_text(encoding="utf-8") for path in out.iterdir()} if out.is_dir() else {}


# units: seconds. How long a test waits for a step of an exec it runs beside another
STEP_WAIT_S = 10.0


def wait_until(happened: Callable[[], bool]) -> bool:
    """Whether `happened` comes true within STEP_WAIT_S."""
    end = time.monotonic() + STEP_WAIT_S
    while not happened() and time.monotonic() < end:
        time.sleep(0.01)
    return happened()


def lock_free(lock: Path) -> bool:
    """Whether no process holds the box's lock file `lock`, which an exec's run holds from flock(1) down."""
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


type Started = subprocess.Popen[bytes]


def exec_argv(kept, *words: str) -> list[str]:
    """The exec command line that runs `words` on the kept box at its commit."""
    return ["exec", "--run-dir", str(kept.run_dir), "--commit", kept.commit, "--", *words]


def recorded_execs(run_dir: Path) -> list[dict[str, object]]:
    """The execs the kept box's record holds."""
    return json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))["execs"]


def recorded_states(run_dir: Path) -> list[tuple[object, object]]:
    """Each exec the kept box's record holds, by number, with its state."""
    return [(entry["exec"], entry["state"]) for entry in recorded_execs(run_dir)]


def at_barrier(barrier: Path, process: Started) -> None:
    """Fail unless `barrier`, the mark a stand-in writes where it holds the run, appears within STEP_WAIT_S while
    `process` still runs, so a crash test acts on the command only at the point it means to crash it at."""
    assert wait_until(barrier.exists), f"{barrier.name} never appeared"
    assert process.poll() is None, f"the command ended with {process.returncode} before its barrier"


def killed_at(barrier: Path, process: Started, run_dir: Path) -> None:
    """Kill `process` once it is at `barrier`, then wait until nothing holds `run_dir`, the run folder it held. A
    child the command was starting shares the folder's lock until it closes what it inherited, just before its
    program runs, so the lock can outlast the kill by as long as that child waits for a CPU."""
    at_barrier(barrier, process)
    process.kill()
    process.wait()
    assert wait_until(partial(lock_free, run_dir / ".lock")), f"{run_dir} stayed held after its command was killed"


def killed_before_its_folder(kept, processes) -> None:
    """An exec killed after its run took the box's lock and before the box made its folder, which the run makes once
    the test ends."""
    (kept.home / "hold-mkdir").write_text("exec-1-out", encoding="utf-8")
    run = processes.start(exec_argv(kept, "sh", "-c", "printf v > out/r"))
    killed_at(kept.home / "held-mkdir", run, kept.run_dir)


def killed_before_its_dispatch_arrives(kept, processes) -> None:
    """An exec killed while the call that starts its run line has yet to reach the box; the call, in a session of its
    own, outlives the exec and reaches the box once `hold` goes."""
    (kept.home / "hold").write_text("exec-1.run.fence", encoding="utf-8")
    killed_at(kept.home / "held", processes.start(exec_argv(kept, "sh", "-c", "printf v > out/r")), kept.run_dir)


def killed_mid_run(kept, processes) -> None:
    """An exec killed while its command runs on the box and waits for the test's release."""
    killed_at(kept.home / "running", processes.start(exec_argv(kept, "sh", "-c", WAITS)), kept.run_dir)


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-10")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_an_exec_beside_a_running_one_never_erases_its_record(kept, processes):
    """A second exec started while the first runs touches neither the box nor the record, so the first exec's entry
    and its claim on the box survive: its copy back fails, it stays pending, and destroy leaves the box. The second
    read the record before the first wrote, met the box's lock, and wrote last from its old list, erasing the first
    exec's entry, so destroy dropped the only copy of its out/."""
    first = processes.start(exec_argv(kept, "sh", "-c", WAITS))
    at_barrier(kept.home / "running", first)
    (kept.home / "hold").write_text("exec-2-out", encoding="utf-8")
    second = processes.start(exec_argv(kept, "true"))
    wait_until(lambda: second.poll() is not None or (kept.home / "held").exists())
    (kept.home / "fetch-fails").touch()
    (kept.home / "release").touch()
    processes.ended(first)
    (kept.home / "hold").unlink()
    processes.ended(second)

    destroyed = gpu_run.destroy_left(
        gpu_run_args.parse_arguments(["destroy", "--run-dir", str(kept.run_dir)]), pause_s=0.0
    )

    assert (first.returncode, second.returncode, destroyed) == (3, 2, 3)
    assert kept.listed() == [INSTANCE_ID]
    assert recorded_states(kept.run_dir) == [(1, "pending")]


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-11")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_an_exec_killed_after_its_command_ran_is_settled_before_the_box_goes(kept, processes):
    """An exec killed while its command runs on the box leaves its intent in the record, so destroy and the next exec
    each refuse while the box has not packed that command's out/, and once it has, destroy brings the out/ back whole
    before it destroys the box. The exec wrote its entry only after the copy back, so a kill between left no entry
    and destroy dropped the only copy of the command's out/."""
    run = processes.start(exec_argv(kept, "sh", "-c", f"printf v > out/r; {WAITS}"))
    killed_at(kept.home / "running", run, kept.run_dir)
    down = gpu_run_args.parse_arguments(["destroy", "--run-dir", str(kept.run_dir)])

    while_running = gpu_run.destroy_left(down, pause_s=0.0)
    next_exec = gpu_run.main(["exec", "--run-dir", str(kept.run_dir), "--commit", kept.commit, "--", "true"])
    (kept.home / "release").touch()
    packed = wait_until((kept.home / "exec-1-out" / MANIFEST).exists)
    once_packed = gpu_run.destroy_left(down, pause_s=0.0)

    assert (while_running, next_exec, packed, once_packed) == (3, 2, True, 0)
    assert arrived(kept.run_dir / "exec-1" / "out") == {"r": "v", "a": "a"}
    assert kept.listed() == []


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-11")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_the_operators_word_drops_a_killed_execs_out_for_good(kept, processes):
    """An exec killed while its command runs is dropped by the next exec's --no-results, the operator's word, and the
    record keeps the drop. That next exec meets the box's lock the killed exec's run still holds, and the box shows no
    folder of it, which proves nothing, so it stays pending, exit 3. A drop the record did not keep would leave
    destroy refusing a box nothing on it matters for, and the exec that met the lock, taken for one never run, let
    destroy end a box whose run could still write its out/."""
    killed_mid_run(kept, processes)

    dropped = gpu_run.main(["exec", "--run-dir", str(kept.run_dir), "--no-results", "--", "true"])

    assert (dropped, recorded_states(kept.run_dir)) == (3, [(1, "dropped"), (2, "pending")])


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-12")
@pytest.mark.usefixtures("no_vast_cli_on_path", "stand_in_mkdir")
@pytest.mark.parametrize(
    "outcome",
    [
        pytest.param(killed_before_its_folder, id="no-folder-under-the-box-lock"),
        pytest.param(killed_before_its_dispatch_arrives, id="a-dispatch-that-reaches-the-box-late"),
        pytest.param(killed_mid_run, id="killed-mid-run"),
    ],
)
def test_an_exec_not_brought_back_whole_blocks_destroy_until_the_operator_drops_it(kept, processes, outcome):
    """An exec whose out/ has not come back whole stays pending however recovery finds it, whether the box shows no
    folder of it while its run holds the box's lock, or no folder while the call that starts its run line has yet to
    reach the box (the case a failed removal of its script left open), or the exec was killed while its command ran.
    An ordinary destroy leaves the box, exit 3, and destroy --no-results, the operator's word, records the exec
    dropped and destroys the box, exit 0. Recovery took a missing folder, or an ssh call that had returned, for
    proof that the run would never start, so destroy ended a box whose run then wrote its out/ unread."""
    outcome(kept, processes)
    unsettled = recorded_states(kept.run_dir)
    down = ["destroy", "--run-dir", str(kept.run_dir)]

    blocked = gpu_run.destroy_left(gpu_run_args.parse_arguments(down), pause_s=0.0)
    listed_while_blocked = kept.listed()
    dropped = gpu_run.destroy_left(gpu_run_args.parse_arguments([*down, "--no-results"]), pause_s=0.0)

    assert (unsettled, blocked, listed_while_blocked) == ([(1, "pending")], 3, [INSTANCE_ID])
    assert (dropped, recorded_states(kept.run_dir), kept.listed()) == (0, [(1, "dropped")], [])


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-12")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_an_exec_whose_dispatch_reaches_the_box_late_has_its_out_brought_back_before_the_box_goes(kept, processes):
    """An exec killed while the call that starts its run line has yet to reach the box stays pending, so the next exec
    refuses, and when that call reaches the box and the run packs, destroy brings its out/ back whole and then ends the
    box. Recovery settled it as never run once a look found no folder and removed its script, so a removal that failed
    let the late run write an out/ that destroy then dropped unread."""
    killed_before_its_dispatch_arrives(kept, processes)

    next_exec = gpu_run.main(exec_argv(kept, "true"))
    (kept.home / "hold").unlink()
    packed = wait_until((kept.home / "exec-1-out" / MANIFEST).exists)
    destroyed = gpu_run.destroy_left(
        gpu_run_args.parse_arguments(["destroy", "--run-dir", str(kept.run_dir)]), pause_s=0.0
    )

    assert (next_exec, packed, destroyed) == (2, True, 0)
    assert arrived(kept.run_dir / "exec-1" / "out") == {"r": "v"}
    assert (recorded_states(kept.run_dir), kept.listed()) == ([(1, "whole")], [])


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-12")
@pytest.mark.usefixtures("no_vast_cli_on_path", "stand_in_mkdir")
def test_an_exec_whose_folder_the_box_cannot_make_never_runs_its_command(kept):
    """An exec whose folder the box cannot make, as on a full disk, never runs its command there, and stays pending,
    exit 3. The box's script went on without its folder and ran the command, whose out/ the box could then never pack,
    so the drop the operator must give to get past the exec threw away results that existed."""
    (kept.home / "fail-mkdir").write_text("exec-1-out", encoding="utf-8")

    status = gpu_run.main(exec_argv(kept, "sh", "-c", ': > "$HOME/ran"'))

    assert (status, recorded_states(kept.run_dir)) == (3, [(1, "pending")])
    assert not (kept.home / "ran").exists()


def with_execs(kept, execs: object) -> bytes:
    """The kept box's record with `execs` in place of its exec history, as written to its file."""
    path = kept.run_dir / "rental.json"
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | {"execs": execs}), encoding="utf-8")
    return path.read_bytes()


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-12")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_an_exec_never_takes_an_earlier_execs_number_or_settles_from_its_pack(kept, processes):
    """An exec takes the number one above every exec the record holds, never one its local folders or the count of
    entries suggest, so with exec 1 lost to a crash, exec 2 recorded whole and every exec folder here gone, the next
    exec is exec 3. Killed while its dispatch is held, it stays pending, and destroy leaves the box, since the box
    holds exec 2's pack and nothing of exec 3's. exec took number 2 again, so recovery fetched exec 2's pack as the new
    command's out/ and destroy ended the box before the new run wrote its own."""
    with_execs(kept, [RAN_ONCE[0] | {"exec": 2, "commit": kept.commit, "ended": "command"}])
    whole_pack(kept.home / "earlier", {"./result": b"exec 2"})
    (kept.home / "earlier" / "transfer").rename(kept.home / "exec-2-out")
    # why: the detached start passes its fence first after the shell's own name, so this matches its dispatch alone
    (kept.home / "hold").write_text("sh exec-", encoding="utf-8")
    argv = ["exec", "--run-dir", str(kept.run_dir), "--commit", kept.commit, "--no-results", "--", "true"]
    killed_at(kept.home / "held", processes.start(argv), kept.run_dir)

    destroyed = gpu_run.destroy_left(
        gpu_run_args.parse_arguments(["destroy", "--run-dir", str(kept.run_dir)]), pause_s=0.0
    )

    assert (destroyed, kept.listed()) == (3, [INSTANCE_ID])
    assert recorded_states(kept.run_dir) == [(2, "dropped"), (3, "pending")]


# why: the CLI's entry point, given the box group, in a process that holds itself at its first audit event of the kind
# named first on its command line, an open or a mkdir of the path named second, until the file named fourth exists,
# with the file named third written so the test knows; the command then runs on unchanged, as a slow or suspended one
# does
PAUSED_DRIVER = """import runpy
import sys
import time
from pathlib import Path

event, path, paused, release, *argv = sys.argv[1:]


def hold(name, args):
    if name == event and str(args[0]) == path and not Path(paused).exists():
        Path(paused).touch()
        while not Path(release).exists():
            time.sleep(0.01)


sys.addaudithook(hold)
sys.argv = ["", "box", *argv]
runpy.run_module("pluralis.cli", run_name="__main__", alter_sys=True)
"""


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-13")
@pytest.mark.usefixtures("repository", "no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("command", "pause_at"),
    [
        pytest.param("keep", ("open", ".lock"), id="a-keep-between-its-look-and-its-claim"),
        pytest.param("run", ("open", ".lock"), id="a-run-between-its-look-and-its-claim"),
        pytest.param("run", ("os.mkdir", ""), id="a-run-before-it-makes-the-folder"),
    ],
)
def test_a_rental_that_has_not_claimed_its_folder_when_a_keep_rents_in_it_refuses(
    tmp_path, stand_in, offer, box_home, processes, command, pause_at
):
    """A run or a keep paused before it claims its run folder, as a slow or suspended command is, refuses with exit 2
    once it goes on when a keep rented in the folder meanwhile, and leaves that rental's record, bundle and key as they
    were and its box listed: run and keep share one claim, the folder's lock file, created only when it is missing.
    run found the folder empty and then made it, holding nothing, so it wrote its own record over the kept box's,
    losing the only record of a box that bills."""
    cli = stand_in(tmp_path / "cli", [], offers=[offer], created=KEPT_RUNNING)
    run_dir = tmp_path / "run"
    rental = [*ERFAN_ON_VAST, "--max-usd", "1.0", "--hours", "1.0", "--run-dir", str(run_dir), "--vastai"]
    driver = tmp_path / "paused.py"
    driver.write_text(PAUSED_DRIVER, encoding="utf-8")
    event, under = pause_at
    pause = (str(driver), event, str(run_dir.resolve() / under), str(box_home / "paused"), str(box_home / "release"))
    (box_home / "hold").write_text("true", encoding="utf-8")
    waiting = processes.start([command, *rental, cli.vast.cli], driver=pause)
    at_barrier(box_home / "paused", waiting)
    killed_at(box_home / "held", processes.start(["keep", *rental, cli.vast.cli]), run_dir)
    rented = {name: (run_dir / name).read_bytes() for name in ("rental.json", "commit.bundle", "id_ed25519")}

    (box_home / "release").touch()
    refused = waiting.wait(timeout=STEP_WAIT_S)

    assert (refused, json.loads(rented["rental.json"])["state"]) == (2, "created")
    assert {name: (run_dir / name).read_bytes() for name in rented} == rented
    assert cli.listed() == [INSTANCE_ID]
