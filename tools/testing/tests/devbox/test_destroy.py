"""destroy of a kept box: it leaves a box that holds the only copy of an exec's out/ (DEVBOX-6), past the box's
deadline it copies nothing back and leaves the box (DEVBOX-17), and a stop while it destroys the box is only noted
(RENTAL-17). The kept box is `conftest.py`'s. Every expected value is written by hand.
"""

import hashlib
import io
import json
import signal
import tarfile
import time
from pathlib import Path

import pytest

from pluralis.cli.pack import FLOOR_MAX_GIB, FLOOR_VARIABLE
from pluralis.cli.rental import MANIFEST
from pluralis.testing import gpu_run, gpu_run_args

INSTANCE_ID = 58020251


COMMIT = "63d61b8a3e21327c94e79d3a9c80c49682c58660"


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


RAN_ONCE: list[dict[str, object]] = [{"exec": 1, "commit": COMMIT, "command": ["true"], "state": "whole", "status": 0}]


def a_manifest_without_the_pack(transfer: Path) -> None:
    """A pack beside a manifest that lists only another file, with that file's digest, so nothing checks the pack."""
    whole_pack(transfer.parent, {"./escape": b"x"})
    (transfer / "marker.txt").write_bytes(b"marker")
    (transfer / MANIFEST).write_text(f"{hashlib.sha256(b'marker').hexdigest()}  marker.txt\n", encoding="utf-8")


def a_whole_pack(transfer: Path) -> None:
    """A pack of the lane's result, as the box packs out/, with its manifest."""
    whole_pack(transfer.parent, {"./gpu.json": b"{}"})


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-6")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("execs", "build", "destroyed", "listed"),
    [
        pytest.param(RAN_ONCE, None, 3, [INSTANCE_ID], id="an-out-that-never-arrived"),
        pytest.param(RAN_ONCE, a_whole_pack, 0, [], id="an-out-that-arrived-whole"),
        pytest.param(RAN_ONCE, a_manifest_without_the_pack, 3, [INSTANCE_ID], id="its-manifest-omits-the-pack"),
        pytest.param([RAN_ONCE[0] | {"state": "dropped"}], None, 0, [], id="an-out-the-operator-dropped"),
        pytest.param([RAN_ONCE[0] | {"state": "unstarted"}], None, 0, [], id="an-exec-that-never-started"),
        pytest.param(
            [RAN_ONCE[0] | {"state": "pending"}], None, 3, [INSTANCE_ID], id="an-intent-with-no-folder-on-the-box"
        ),
        pytest.param([], None, 0, [], id="no-exec-ran"),
    ],
)
def test_destroy_keeps_a_kept_box_holding_the_only_copy_of_an_out(kept, execs, build, destroyed, listed):
    """destroy of a kept box leaves it, exit 3, while an exec has not brought its out/ back whole and the box holds no
    pack to settle it from, a pack its manifest does not list and an intent the box shows no folder of included, and
    destroys it after its label is read back once that out/ arrived, the operator dropped it, its exec never started,
    or no exec ran. It read a run's results/, which a kept box never has, so it refused every kept box without
    --no-results, and it took an intent with no folder on the box for one that never ran."""
    path = kept.run_dir / "rental.json"
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | {"execs": execs}), encoding="utf-8")
    if build is not None:
        build(kept.run_dir / "exec-1" / "transfer")

    down = gpu_run_args.parse_arguments(["destroy", "--run-dir", str(kept.run_dir)])
    exit_status = gpu_run.destroy_left(down, pause_s=0.0)

    assert (exit_status, kept.listed()) == (destroyed, listed)


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-5")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_a_pending_execs_pack_already_here_unpacks_only_into_what_is_free_above_the_floor(kept, monkeypatch):
    """destroy settles a pending exec whose proven pack is already here into what this disk has free above its floor,
    so under a floor of 1 PiB, with nothing free above it, the pack is refused, the exec stays pending with no out/,
    and the box is left, exit 3. Unpacked with no floor, a later settle of a pack its exec's own unpack refused could
    fill this disk."""
    path = kept.run_dir / "rental.json"
    pending = [RAN_ONCE[0] | {"state": "pending"}]
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | {"execs": pending}), encoding="utf-8")
    a_whole_pack(kept.run_dir / "exec-1" / "transfer")
    monkeypatch.setenv(FLOOR_VARIABLE, str(FLOOR_MAX_GIB))

    down = gpu_run_args.parse_arguments(["destroy", "--run-dir", str(kept.run_dir)])
    exit_status = gpu_run.destroy_left(down, pause_s=0.0)

    assert (exit_status, kept.listed(), (kept.run_dir / "exec-1" / "out").exists()) == (3, [INSTANCE_ID], False)


def with_execs(kept, execs: object) -> bytes:
    """The kept box's record with `execs` in place of its exec history, as written to its file."""
    path = kept.run_dir / "rental.json"
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | {"execs": execs}), encoding="utf-8")
    return path.read_bytes()


def a_pack_the_box_holds(kept) -> Path:
    """A pending exec whose pack the box holds, which destroy fetches and proves before it destroys; its copy here."""
    with_execs(kept, [RAN_ONCE[0] | {"state": "pending", "commit": kept.commit}])
    whole_pack(kept.home / "earlier", {"./result": b"exec 1"})
    (kept.home / "earlier" / "transfer").rename(kept.home / "exec-1-out")
    return kept.run_dir / "exec-1" / "transfer"


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-17")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_destroy_past_a_kept_boxs_deadline_copies_nothing_back_and_leaves_the_box(kept):
    """destroy of a kept box past its deadline, the box holding the pack of a pending exec, copies nothing back and
    leaves the box to its guard, exit 3; before the deadline it fetches that pack and destroys the box (RENTAL-3).
    destroy gave the copy back no deadline, so past it the copy ran on while the guard's destroy took the box."""
    copy = a_pack_the_box_holds(kept)
    path = kept.run_dir / "rental.json"
    late = json.loads(path.read_text(encoding="utf-8")) | {"deadline": int(time.time()) - 60}
    path.write_text(json.dumps(late), encoding="utf-8")

    destroyed = gpu_run.destroy_left(
        gpu_run_args.parse_arguments(["destroy", "--run-dir", str(kept.run_dir)]), pause_s=0.0
    )

    assert (destroyed, copy.exists(), kept.listed()) == (3, False, [INSTANCE_ID])


@pytest.mark.model
@pytest.mark.assertion("RENTAL-17")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_a_stop_while_destroy_destroys_the_box_is_only_noted(kept, tmp_path, monkeypatch):
    """SIGTERM reaches `destroy` through its entry point as vast destroys the kept box, as a `kill` or a closed
    terminal's SIGHUP lands then: destroy notes it and goes on, the box gone and its record destroyed, exit 0. It took
    the stop as an interrupt, killing its vast call before vast took it or skipping the listings that prove the box
    gone, so it said no teardown had started and left the box billing until its guard, exit 3."""
    state = tmp_path / "cli" / "instances.json"
    rows = json.loads(state.read_text(encoding="utf-8"))
    state.write_text(json.dumps([row | {"destroy_stops": True} for row in rows]), encoding="utf-8")
    # why: vast's listings 20 s apart, which prove the box gone, take a millisecond each, and each sleep still lets go
    # of the interpreter, which the main thread's wake at the stop needs (`stops.woken`)
    monkeypatch.setattr(time, "sleep", lambda seconds, sleep=time.sleep: sleep(min(seconds, 0.001)))
    late: list[int] = []
    previous = signal.signal(signal.SIGTERM, lambda signum, _: late.append(signum))
    try:
        destroyed = gpu_run.main(["destroy", "--run-dir", str(kept.run_dir), "--no-results"])
    finally:
        signal.signal(signal.SIGTERM, previous)
    record = json.loads((kept.run_dir / "rental.json").read_text(encoding="utf-8"))

    assert (destroyed, kept.listed(), record["state"], late) == (0, [], "destroyed", [])
