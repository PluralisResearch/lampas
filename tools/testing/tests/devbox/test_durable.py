"""What reaches the disk itself before exec or destroy acts: an exec's intent before anything reaches the box
(DEVBOX-11), and a proven copy before the provider is asked to destroy the box (RENTAL-3). Each test traces this
process's syncs, renames and calls in order. The kept box is `conftest.py`'s. Every expected value is written by hand.
"""

import fcntl
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

from pluralis.cli.rental import MANIFEST
from pluralis.testing import gpu_run, gpu_run_args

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


type Event = tuple[str, tuple[int, ...]]


# why: the fcntl command that flushes the drive's own cache, which only macOS has
FULLFSYNC = getattr(fcntl, "F_FULLFSYNC", None)


def identity(state: os.stat_result) -> tuple[int, ...]:
    """A file's or a folder's inode, size and modification time, which a write or a new entry changes and a sync or a
    rename of it does not."""
    return (state.st_ino, state.st_size, state.st_mtime_ns)


def recorded_execs(run_dir: Path) -> list[dict[str, object]]:
    """The execs the kept box's record holds."""
    return json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))["execs"]


class DiskTrace:
    """The order in which this process makes things durable and acts on an exec in `run_dir`, each call going on to
    the real one: a sync that reaches the disk itself, F_FULLFSYNC on macOS, whose fsync leaves the data in the drive's
    cache, and fsync elsewhere; a rename, by the inode it moves; the exec's first side effect, its folder here made or
    its first ssh or scp call, by the record and the folder as they are then; and each destroy sent to the provider.
    `listed` holds the execs the record lists at that first side effect."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.events: list[Event] = []
        self.listed: list[object] = []
        self.real = (os.fsync, fcntl.fcntl, os.replace, os.mkdir, subprocess.Popen)

    def acted(self) -> None:
        """The exec's first side effect, with the record and the folder as they are now."""
        if not self.listed:
            record, folder = os.stat(self.run_dir / "rental.json"), os.stat(self.run_dir)
            self.events.append(("dispatch", identity(record) + identity(folder)))
            self.listed.append([(entry["exec"], entry["state"]) for entry in recorded_execs(self.run_dir)])

    def fsync(self, descriptor: int) -> None:
        if sys.platform != "darwin":
            self.events.append(("sync", identity(os.fstat(descriptor))))
        self.real[0](descriptor)

    def fcntl(self, descriptor: int, command: int, *rest: int) -> object:
        if command == FULLFSYNC:
            self.events.append(("sync", identity(os.fstat(descriptor))))
        return self.real[1](descriptor, command, *rest)

    def replace(self, source: Path, target: Path) -> None:
        self.events.append(("rename", (os.stat(source).st_ino,)))
        self.real[2](source, target)

    def mkdir(self, path: Path, *rest: Any, **options: Any) -> None:
        if Path(path).parent == self.run_dir and Path(path).name.startswith("exec-"):
            self.acted()
        self.real[3](path, *rest, **options)

    def popen(self, argv: Any, *rest: Any, **options: Any) -> object:
        words = list(argv) if isinstance(argv, (list, tuple)) else [argv]
        if words[:1] in (["ssh"], ["scp"]):
            self.acted()
        if "destroy" in words and "instance" in words:
            self.events.append(("destroy", ()))
        return self.real[4](argv, *rest, **options)


def traced_disk(monkeypatch: pytest.MonkeyPatch, run_dir: Path) -> DiskTrace:
    """A DiskTrace of `run_dir`, its calls in place of the real ones for the test."""
    trace = DiskTrace(run_dir)
    for module, name, traced in (
        (os, "fsync", trace.fsync),
        (fcntl, "fcntl", trace.fcntl),
        (os, "replace", trace.replace),
        (os, "mkdir", trace.mkdir),
        (subprocess, "Popen", trace.popen),
    ):
        monkeypatch.setattr(module, name, traced)
    return trace


def durable_at_dispatch(events: list[Event], listed: list[object]) -> object:
    """The execs a power loss at the first call that reached the box would leave in the record, by the rules the disk
    keeps: a file's bytes survive once it is synced, and a rename once its folder is synced after it. So the record
    there then survives only when its bytes were synced before the rename that put it in place and the folder after
    that rename; None when a power loss could have lost it."""
    at = next(index for index, (kind, _) in enumerate(events) if kind == "dispatch")
    record, folder = events[at][1][:3], events[at][1][3]
    renamed = max((index for index in range(at) if events[index] == ("rename", record[:1])), default=None)
    if renamed is None:
        return None
    kept_bytes = ("sync", record) in events[:renamed]
    kept_name = any(kind == "sync" and held[0] == folder for kind, held in events[renamed:at])
    return listed[0] if kept_bytes and kept_name else None


def exec_argv(kept, *words: str) -> list[str]:
    """The exec command line that runs `words` on the kept box at its commit."""
    return ["exec", "--run-dir", str(kept.run_dir), "--commit", kept.commit, "--", *words]


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-11")
@pytest.mark.usefixtures("no_vast_cli_on_path")
def test_an_execs_intent_is_on_the_disk_itself_before_anything_reaches_the_box(kept, monkeypatch):
    """exec's record of its intent is on the disk itself before the exec's first side effect, its folder here or its
    first copy to the box: the record's bytes are synced before the rename that puts it in place and its folder after
    that rename, so a power loss once anything has happened leaves a record that lists the exec pending, and recovery
    never destroys a box whose run it forgot. The record was renamed into place with neither synced, so a power loss
    could take it from the operating system's cache and the next destroy would drop the run's out/; and the exec's
    folder came before its record, so a crash between them left a folder whose number the record never held."""
    trace = traced_disk(monkeypatch, kept.run_dir)

    exit_status = gpu_run.main(exec_argv(kept, "true"))

    assert (exit_status, durable_at_dispatch(trace.events, trace.listed)) == (0, [(1, "pending")])


def lost_at_destroy(trace: DiskTrace, copy: Path) -> list[str]:
    """What a power loss at the provider's destroy could take of the proven copy in the folder `copy`: each file in it,
    and the folder itself, not synced as it is now before the destroy, and the folder that holds it never synced
    before it."""
    at = next(index for index, (kind, _) in enumerate(trace.events) if kind == "destroy")
    synced = {held for kind, held in trace.events[:at] if kind == "sync"}
    lost = [path.name for path in (*sorted(copy.iterdir()), copy) if identity(os.stat(path)) not in synced]
    held_in = os.stat(copy.parent).st_ino
    return lost if any(held[0] == held_in for held in synced) else [*lost, copy.parent.name]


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


def a_runs_results(kept) -> Path:
    """A lane run's record, its box left, and its results here with their manifest; its copy here."""
    path = kept.run_dir / "rental.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    lane_run = {key: record[key] for key in ("label", "instance", "state", "vastai")}
    path.write_text(json.dumps(lane_run), encoding="utf-8")
    results = kept.run_dir / "results"
    results.mkdir()
    (results / "gpu.json").write_text('{"status": "pass"}', encoding="utf-8")
    digest = hashlib.sha256((results / "gpu.json").read_bytes()).hexdigest()
    (results / MANIFEST).write_text(f"{digest}  gpu.json\n", encoding="utf-8")
    return results


@pytest.mark.model
@pytest.mark.assertion("RENTAL-3")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    "copy_of",
    [
        pytest.param(a_pack_the_box_holds, id="a-kept-boxs-pack-settled-at-the-destroy"),
        pytest.param(a_runs_results, id="a-runs-results"),
    ],
)
def test_a_proven_copy_is_on_the_disk_itself_before_the_provider_is_asked_to_destroy(kept, monkeypatch, copy_of):
    """destroy asks the provider to destroy a box only once the copy of its results it proved whole, a kept box's pack
    it fetched and unpacked or a lane run's results, is on the disk itself: each of its files and its folder synced as
    they are, and the folder that holds it synced too. The copy was proven from the operating system's cache, so a
    power loss after the destroy could take the only copy left."""
    copy = copy_of(kept)
    trace = traced_disk(monkeypatch, kept.run_dir)

    destroyed = gpu_run.destroy_left(
        gpu_run_args.parse_arguments(["destroy", "--run-dir", str(kept.run_dir)]), pause_s=0.0
    )

    assert (destroyed, kept.listed(), lost_at_destroy(trace, copy)) == (0, [], [])
