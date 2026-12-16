"""The checkpoint fetch, `tools/fetch-checkpoint`, downloads exactly the files the engine pins for a model's
checkpoint, from its Hugging Face repository at its pinned revision, into a folder, and puts each file there only once
its size and SHA-256 are the pinned ones.

Usage, from the repository root:

    tools/fetch-checkpoint MODEL_ID FOLDER [--stage K] [--workers N] [--deadline-s S]

MODEL_ID names a model whose checkpoint the engine pins (`PINNED`), and FOLDER is the folder to fill, made when
missing. The files are the table's index and its shards and nothing else of the repository. With `--stage K` they are
the index and only the shards stage K of the model's cut (`pluralis.testing.stage_memory.CUTS`) reads: the index comes
first, and the stage's shards are the files its pinned weight map names for the tensors the engine's stage rule gives
that stage (`stage_files`), as the stage's load reads them, so a ring box downloads its own stage and no other. Each
fetch makes a staging folder of its own inside FOLDER, named `.fetch-` and a unique suffix, which puts it on FOLDER's
filesystem, so one rename moves a file from it into FOLDER. Each file comes through huggingface_hub's `hf_hub_download`
into that staging folder, `--workers` of them at once (8 by default), with the client's lock and bookkeeping beside it,
is read whole there, and moves under its own name in FOLDER only when its size and SHA-256 are the pinned ones. A file
a fetch puts under its own name is therefore always whole and verified, and two fetches into one folder never wait on
each other's client locks; the rename holds the file's own locks in FOLDER's `.partial`, its bytes' and its name's,
which every writer of the file's name holds, the node's stage fetch too (its name's), so two renames into one name take
turns, whatever bytes each pins for it. A file found under its own name from an earlier run is read whole where it is
and kept when its bytes are the pinned ones; one with other bytes is downloaded again, checked in the staging folder
and moved over that copy with the same one rename, and the fetch names the copy it replaced. The fetch removes no name
in FOLDER: the one change it makes there is that rename of verified bytes, so a fetch that refused an older copy never
deletes the verified file another fetch has published under that name since. The fetch reaches FOLDER through its path,
so the folder it writes into is the one FOLDER names only where no one but the fetch's user may write FOLDER's parent.
The shim runs the command with `HF_HUB_DISABLE_XET=1`, so the client downloads over plain HTTPS, since the xet protocol
stalled for tens of minutes on wan-pp's rented boxes, and the command refuses to start without that setting. The client
resumes a stream the network drops from where it stopped, up to five times in a row without new bytes (its `http_get`),
and waits out a 429's Retry-After however long it asks, so the client alone bounds no download, and a thread blocked
there cannot be cancelled. The downloads therefore run in a child process the fetch owns
(`pluralis.testing.fetch_worker`): the whole fetch ends `--deadline-s` after it starts (by default the checkpoint's
bytes at SLOWEST_RATE), when the fetch kills that process, waits for it to end and removes its staging folder before it
returns, so no download outlives the fetch or writes into the folder after it, and a stopped download leaves nothing
behind. Every file not checked and in place by then is named. Exit 0 when every pinned file is in FOLDER with its
pinned bytes, 1 when a file did not arrive whole by the deadline, arrived with other bytes or could not be read, each
named, and 2 when the command refused before any request (a model with no pinned checkpoint, or the xet setting
missing).

The precedent is huggingface_hub's own `snapshot_download`, which calls `hf_hub_download` once per file, eight at once
by default, over the files its patterns allow; here the pin is the list, and the check comes before the rename into
place, where the client moves its own download into place unchecked. The loader still holds every file to its pin at
every load (`pluralis.engine.plugins.checkpoint`), so a stage never serves a file this fetch let through by mistake.
Left out: the stage rule of a plugin other than DeepSeek V4's, so a stage fetch of another pinned model, Qwen3.8-27B,
is refused before any request and its whole checkpoint is fetched without `--stage`; a gated repository's token, since
the pinned checkpoints are public and download without one; a check of the free disk, since a full disk fails the file
it stopped and the run sizes the box's disk (`box run --disk-gb`); and resuming a stopped fetch's partial downloads,
which go with its staging folder, so the next run starts those files again, since no fetch can tell a stopped fetch's
staging folder from a running one's. A fetch killed outright, before its own cleanup, leaves its staging folder for the
operator to remove.
"""

import argparse
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, TypedDict, Unpack, cast

from huggingface_hub import constants

from pluralis.cli.quantities import positive_finite
from pluralis.engine.plugins.checkpoint import (
    Checkpoint,
    CheckpointError,
    CheckpointFault,
    PinnedFile,
    name_list,
    read_weight_map,
)
from pluralis.engine.plugins.deepseek_v4.checkpoint_weights import stage_tensors, stored_tensors
from pluralis.engine.plugins.deepseek_v4.config import CONFIGS, V4Config
from pluralis.engine.plugins.deepseek_v4.weights import weight_specs
from pluralis.engine.plugins.registry import CHECKPOINTS
from pluralis.testing import fetch_worker
from pluralis.testing.fetch_worker import FetchFault, Landed, Missed, read_outcome
from pluralis.testing.stage_memory import CUTS

# why: every model whose checkpoint the engine pins, by its model id, as the plugins' registry gathers them
PINNED: Final[Mapping[str, Checkpoint]] = CHECKPOINTS
# why: snapshot_download's default, eight downloads at once, while the files a fetch checks at once stay within the
# page cache
WORKERS: Final = 8
XET_SETTING: Final = "HF_HUB_DISABLE_XET"
# units: bytes per second. why: the slowest whole fetch measured, Qwen3.8-27B's 54 GB at about 12 MB/s from the Hub's
# anonymous streams, sets the default deadline's rate with some margin, so only a fetch that stalls reaches it
SLOWEST_RATE: Final = 10_000_000
# units: seconds between the fetch's looks at its downloads' process
POLL_S: Final = 0.05
EXIT_FETCHED, EXIT_FAILED, EXIT_REFUSED = 0, 1, 2
__all__ = (
    "PINNED",
    "FetchError",
    "FetchFault",
    "Landed",
    "Missed",
    "fetch",
    "fetch_stage",
    "fetched_weight_map",
    "main",
    "stage_files",
)


class FetchOptions(TypedDict, total=False):
    """How `fetch` takes the files: how many at once and the Hub's endpoint."""

    workers: int
    endpoint: str | None


class FetchError(RuntimeError):
    """A fetch that left pinned files out of the folder, each named with its fault."""

    def __init__(self, missed: Sequence[Missed]) -> None:
        self.missed = tuple(missed)
        lines = "; ".join(f"{miss.fault.value}: {miss.name}: {miss.detail}" for miss in self.missed)
        super().__init__(f"{len(self.missed)} pinned files are not in the folder: {lines}")


def say(message: str) -> None:
    """One line for the operator, with the time."""
    print(f"{datetime.now(UTC).isoformat(timespec='seconds')} {message}", flush=True)


def pinned_bytes(checkpoint: Checkpoint) -> int:
    """The bytes of every file `checkpoint` pins, its index and its shards."""
    return checkpoint.index.size_bytes + sum(shard.size_bytes for shard in checkpoint.shards)


def default_deadline_s(checkpoint: Checkpoint) -> float:
    """The seconds a fetch of `checkpoint` may take by default, its bytes at SLOWEST_RATE: 16,689 s for V4 Flash
    0731's 166.9 GB."""
    return pinned_bytes(checkpoint) / SLOWEST_RATE


def fetch(
    checkpoint: Checkpoint,
    folder: Path,
    *,
    deadline_s: float,
    workers: int = WORKERS,
    endpoint: str | None = None,
    files: Sequence[PinnedFile] | None = None,
) -> list[Landed]:
    """Each of `files` of `checkpoint`, by default every file it pins, its index first and then its shards, in
    `folder`, made when missing, with its pinned bytes, from the Hub at `endpoint` (huggingface.co, or `HF_ENDPOINT`,
    by default), `workers` files at once, within `deadline_s` seconds. The downloads run in a child process this call
    owns, through a staging folder it makes inside `folder`, and a file moves under its own name only once its size and
    SHA-256 are the pinned ones. On every exit the call kills the process, waits for it and removes the staging folder,
    so when it returns no download is running and nothing the downloads wrote is left but files with their pinned
    bytes. A file that did not arrive, arrived with another size or SHA-256, could not be read, or was not checked and
    in place when the deadline passed is named, and they are all named in one `FetchError`; a copy found with other
    bytes is replaced, and the landed file's `replaced` names its fault, its `source` where its bytes came from."""
    files = (checkpoint.index, *checkpoint.shards) if files is None else files
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fetch-", dir=folder) as own:
        staging = Path(own)
        pins = [[pinned.name, pinned.size_bytes, pinned.sha256] for pinned in files]
        fields = {"repo": checkpoint.repo, "revision": checkpoint.revision, "folder": str(folder), "files": pins}
        spec = fields | {"endpoint": endpoint, "workers": workers}
        (staging / fetch_worker.SPEC).write_text(json.dumps(spec), "utf-8")
        status = _run_owned((sys.executable, "-m", fetch_worker.__name__, str(staging)), deadline_s)
        out = staging / fetch_worker.OUTCOMES
        lines = out.read_text(encoding="utf-8").splitlines(keepends=True) if out.is_file() else []
    ended = {outcome.name: outcome for outcome in map(read_outcome, (line for line in lines if line.endswith("\n")))}
    results = [ended.get(pinned.name) or _unfinished(pinned.name, status, deadline_s) for pinned in files]
    missed = [outcome for outcome in results if isinstance(outcome, Missed)]
    if missed:
        raise FetchError(missed)
    return [outcome for outcome in results if isinstance(outcome, Landed)]


def stage_files(
    checkpoint: Checkpoint, config: V4Config, layers: range, weight_map: Mapping[str, str]
) -> tuple[PinnedFile, ...]:
    """The shards of `checkpoint` a stage holding `layers` of the model `config` describes reads, in name order: every
    file `weight_map`, the checkpoint's pinned index, names for one of the stored tensors the engine's stage rule gives
    the stage, its drafter's on the tail (the stage that ends at the last layer), as the stage's load reads them
    (`pluralis.engine.plugins.deepseek_v4.checkpoint_weights`). A tensor the map places in no file is refused by
    name."""
    stored = stored_tensors(
        weight_specs(config), stage_tensors(config, layers, drafter=layers.stop == config.n_layers)
    )
    unplaced = sorted(stored - weight_map.keys())
    if unplaced:
        detail = f"{checkpoint.index.name} places no file for {name_list(unplaced)}"
        raise CheckpointError(CheckpointFault.TENSOR_MISSING, detail)
    return tuple(checkpoint.shard(name) for name in sorted({weight_map[tensor] for tensor in stored}))


def fetch_stage(
    checkpoint: Checkpoint,
    config: V4Config,
    layers: range,
    folder: Path,
    *,
    deadline_s: float,
    **options: Unpack[FetchOptions],
) -> list[Landed]:
    """The index of `checkpoint` and then the shards the stage holding `layers` reads (`stage_files`) in `folder`, as
    `fetch` puts them there with `options`, all within `deadline_s` seconds of the call; the index is read between the
    two downloads by `fetched_weight_map`, which waits on no file."""
    ends = time.monotonic() + deadline_s
    landed = fetch(checkpoint, folder, deadline_s=deadline_s, files=[checkpoint.index], **options)
    shards = stage_files(checkpoint, config, layers, fetched_weight_map(folder, checkpoint))
    left_s = max(ends - time.monotonic(), 0.0)
    return landed + fetch(checkpoint, folder, deadline_s=left_s, files=shards, **options)


def fetched_weight_map(folder: Path, checkpoint: Checkpoint) -> Mapping[str, str]:
    """The weight map of the checkpoint's index in `folder`, as the engine reads and checks it (`read_weight_map`),
    from a copy of the index in a folder of this call's own, which no other process can change. The index in `folder`
    is opened without waiting for a writer and refused by name unless it is a regular file of its pinned size, so an
    index someone swapped for a FIFO after a fetch checked it is refused at once, where the engine's own open would
    wait for a writer, and the stage fetch with it, past its deadline."""
    index = checkpoint.index
    path = folder / index.name
    if not path.exists():
        raise CheckpointError(CheckpointFault.FILE_MISSING, f"{index.name} is not in {folder}")
    # why: O_NONBLOCK opens a FIFO without a writer at once, so the regular-file check refuses it; a regular file reads
    # as it would without it
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as handle:
        found = os.fstat(handle.fileno())
        if not stat.S_ISREG(found.st_mode):
            detail = f"{index.name} is not a regular file (it is {stat.filemode(found.st_mode)})"
            raise CheckpointError(CheckpointFault.FILE_SIZE_MISMATCH, detail)
        if found.st_size != index.size_bytes:
            detail = f"{index.name} is {found.st_size} bytes, and the pinned revision's is {index.size_bytes}"
            raise CheckpointError(CheckpointFault.FILE_SIZE_MISMATCH, detail)
        data = handle.read(index.size_bytes)
    with tempfile.TemporaryDirectory(prefix="index-") as own:
        (Path(own) / index.name).write_bytes(data)
        return read_weight_map(Path(own), checkpoint)


def _run_owned(command: Sequence[str], deadline_s: float) -> int | None:
    """The exit status of the child process `command` starts, or None when `deadline_s` passed first and the process
    was killed. The process has ended and been waited for whenever this call is left, by a return or by any exception,
    a KeyboardInterrupt included, so no download outlives the fetch that started it."""
    child = subprocess.Popen(command)
    try:
        end = time.monotonic() + deadline_s
        while child.poll() is None and time.monotonic() < end:
            time.sleep(min(POLL_S, max(end - time.monotonic(), 0.0)))
        return child.returncode
    finally:
        if child.poll() is None:
            child.kill()
        child.wait()


def _unfinished(name: str, status: int | None, deadline_s: float) -> Missed:
    """A file the downloads' process gave no outcome for: past the deadline it was not checked and in place, and what
    the process had of it went with the staging folder; otherwise the process ended without its outcome."""
    if status is None:
        detail = f"not checked and in place when the {deadline_s:.0f} s passed"
        return Missed(name=name, fault=FetchFault.DEADLINE, detail=detail)
    detail = f"the downloads' process ended with exit status {status} without its outcome"
    return Missed(name=name, fault=FetchFault.NOT_DOWNLOADED, detail=detail)


def worker_count(text: str) -> int:
    """The `--workers` value, a whole number of downloads at once, at least one."""
    if not (text.isascii() and text.isdigit()) or int(text) < 1:
        message = f"{text!r} is not a whole number of downloads at once, at least one"
        raise argparse.ArgumentTypeError(message)
    return int(text)


def stage_index(text: str) -> int:
    """The `--stage` value, a stage's index in the model's cut, counted from 0."""
    if not (text.isascii() and text.isdigit()):
        message = f"{text!r} is not a stage's index, a whole number from 0"
        raise argparse.ArgumentTypeError(message)
    return int(text)


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line of the fetch."""
    parser = argparse.ArgumentParser(
        prog="tools/fetch-checkpoint", description="Download the files the engine pins for a model's checkpoint."
    )
    parser.add_argument("model", help=f"a model whose checkpoint the engine pins: {', '.join(sorted(PINNED))}")
    parser.add_argument("folder", type=Path, help="the folder to fill, made when missing")
    parser.add_argument("--stage", type=stage_index, help="fetch the index and only this stage's shards of the cut")
    parser.add_argument(
        "--workers", type=worker_count, default=WORKERS, help=f"downloads at once, {WORKERS} by default"
    )
    parser.add_argument(
        "--deadline-s",
        type=positive_finite,
        help=f"the seconds the whole fetch may take; by default the checkpoint's bytes at {SLOWEST_RATE:,} bytes/s",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Fetch one model's pinned checkpoint, or one stage's files of it, and report each file; refuse before any request
    a model with no pinned checkpoint, a repackaged variant, which the Hub doesn't hold, a stage outside its model's
    cut or of a model whose stage rule the fetch lacks, and a run without the xet setting."""
    args = parse_arguments(argv)
    checkpoint = PINNED.get(args.model)
    if checkpoint is None:
        say(f"refused: {args.model!r} has no pinned checkpoint; the pinned models are {sorted(PINNED)}")
        return EXIT_REFUSED
    if checkpoint.variant is not None:
        say(f"refused: {args.model}'s files are a repackaged variant, which the weights store alone holds")
        return EXIT_REFUSED
    cut, stage = CUTS.get(args.model, ()), cast("int | None", args.stage)
    if stage is not None and (stage >= len(cut) or args.model not in CONFIGS):
        detail = f"its cut has {len(cut)} stages, and the fetch holds the stage rule of DeepSeek V4's models alone"
        say(f"refused: no stage {stage} of {args.model} to fetch alone: {detail}")
        return EXIT_REFUSED
    if not constants.HF_HUB_DISABLE_XET:
        say(f"refused: run with {XET_SETTING}=1, as tools/fetch-checkpoint does, so no download takes the xet path")
        return EXIT_REFUSED
    folder: Path = args.folder.resolve()
    workers = cast("int", args.workers)
    deadline_s = default_deadline_s(checkpoint) if args.deadline_s is None else args.deadline_s
    what = "every file" if stage is None else f"the index and stage {stage}'s shards"
    say(f"fetching {what} of {checkpoint.repo} at {checkpoint.revision} from the Hub")
    say(f"the fetch ends {deadline_s:.0f} s from now at the latest")
    started = time.monotonic()
    try:  # boundary: the Hub, whose failed or mismatched files the fetch names in one line before it exits 1
        if stage is None:
            landed = fetch(checkpoint, folder, deadline_s=deadline_s, workers=workers)
        else:
            layers, config = cut[stage], CONFIGS[args.model]
            landed = fetch_stage(checkpoint, config, layers, folder, deadline_s=deadline_s, workers=workers)
    except (FetchError, CheckpointError) as error:
        say(str(error))
        return EXIT_FAILED
    seconds = time.monotonic() - started
    for file in landed:
        origin = "found in the folder" if file.source is None else f"from {file.source.value}"
        timing = f"fetched in {file.fetch_s:.1f} s, checked in {file.check_s:.1f} s"
        over = "" if file.replaced is None else f", over a copy found with other bytes ({file.replaced.value})"
        say(f"{file.name}: {file.size_bytes} bytes {origin}, {timing}{over}")
    total = sum(file.size_bytes for file in landed)
    origins = Counter("the folder" if file.source is None else file.source.value for file in landed)
    counted = ", ".join(f"{count} from {origin}" for origin, count in sorted(origins.items()))
    rate = f"{total / seconds / 1e9:.2f} GB/s"
    say(f"{len(landed)} files ({counted}), {total} bytes, in {folder} after {seconds:.0f} s, {rate}")
    return EXIT_FETCHED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
