"""The checkpoint fetch's downloads, run in a child process the fetch owns (`pluralis.testing.fetch`), so the fetch
can stop every download it started and wait for it to end before it returns.

huggingface_hub's client sleeps out a 429's Retry-After however long it asks, and a thread blocked there cannot be
cancelled. A process can: at its deadline the fetch kills this one and waits for it, so no download outlives the fetch
or writes into the folder after it returns.

Usage, by the fetch: `python -m pluralis.testing.fetch_worker STAGING`, where STAGING is the staging folder the fetch
made for itself inside the folder it fills. The fetch writes SPEC there, a JSON file holding the repository, its
revision, the folder, the Hub's endpoint or null, the number of downloads at once and each pinned file as [name, size
in bytes, SHA-256]; this process appends each file's outcome to OUTCOMES there, and the client downloads into DOWNLOADS
there, with its lock and its bookkeeping beside the files, so no other fetch's client waits on them. A file found in
the folder under its own name, from an earlier run, is read whole where it is and kept when its size and SHA-256 are
the pinned ones. Any other, and one found with other bytes, comes from the Hub (`fetch_one`): through `hf_hub_download`
into DOWNLOADS, read whole there and moved under its own name in the folder with one rename (`os.replace`) only when
its size and SHA-256 are the pinned ones, over the copy with other bytes where one was found, and the file's outcome
names that copy. That rename holds the file's locks, its bytes' and its name's in the folder's `.partial`
(`pluralis.testing.fetch_folder`), which every writer of the file's name holds, the node's stage fetch too (its
name's), so two renames into one name take turns. The rename reaches the folder through its path, as the fetch names
it, and so do this process's locks, so they stay in that folder only on a machine where no one but the fetch's user may
write the folder's parent, the scope this risk is accepted for: someone else who may rename there could put a symlink
in the folder's place and have the rename move the file into another folder, over a file of its name there. A download
with other bytes is removed from DOWNLOADS. This process removes no name in the folder: the one change it makes there
is that rename of verified bytes, so a file it puts under its own name is always whole and the pinned one, and a
verified file another fetch published there while this one read an older copy is never deleted, only replaced by the
same pinned bytes. Each file's outcome is appended as one JSON line as soon as it ends, so the fetch reads every
outcome that ended before it stopped this process, and a line cut off by the stop has no newline and is not read; a
landed file's outcome names the source its bytes came from, none for a file found in the folder. The downloads run as
tasks of a thread pool whose every result is read once all have ended, so every pinned file is attempted whatever
another's download raised, and a download that raised an error no outcome names, a defect, ends this process with a
nonzero status and the exception named. The module imports no torch, so the process starts in a tenth of a second."""

import hashlib
import hmac
import json
import os
import sys
import threading
import time
from collections.abc import Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, cast

import httpx
from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]  # why: its user_agent and tqdm_class, which the fetch never passes, lack type arguments
from huggingface_hub.utils import disable_progress_bars

from pluralis.testing.fetch_folder import file_lock, name_lock

# why: a failed download's line keeps this much of the client's message, which names the file's URL
DETAIL_CHARS: Final = 300
# why: what a fetch's staging folder holds, named once for the fetch and this process: the fetch's specification of
# the downloads, each file's outcome, and the client's downloads before each is checked and moved into the folder
SPEC: Final = "spec.json"
OUTCOMES: Final = "outcomes.jsonl"
DOWNLOADS: Final = "downloads"


class FetchFault(StrEnum):
    """Why a pinned file is not in the folder after a fetch."""

    NOT_DOWNLOADED = "fetch_not_downloaded"
    UNREADABLE = "fetch_unreadable"
    SIZE_MISMATCH = "fetch_size_mismatch"
    DIGEST_MISMATCH = "fetch_digest_mismatch"
    DEADLINE = "fetch_deadline"


class Source(StrEnum):
    """Where a landed file's bytes came from: the model's Hugging Face repository at its pinned revision."""

    HUGGINGFACE = "huggingface"


@dataclass(frozen=True, slots=True, kw_only=True)
class Missed:
    """A pinned file a fetch could not keep: its name, the fault and what was found."""

    name: str
    fault: FetchFault
    detail: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Landed:
    """A pinned file in the folder with its pinned bytes: its name, its size, the seconds the client took to hand it
    back and the check took to read it, the fault of the copy with other bytes it replaced under its name, None when
    it replaced none, and the source its bytes came from, None when the fetch found them in the folder."""

    name: str
    size_bytes: int
    fetch_s: float
    check_s: float
    replaced: FetchFault | None
    source: Source | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Pinned:
    """One file the fetch must put in the folder: its name, its size in bytes and its SHA-256."""

    name: str
    size_bytes: int
    sha256: str


def outcome_line(outcome: Landed | Missed) -> str:
    """One outcome as the outcomes file holds it, a JSON object on one line with its newline."""
    fields = asdict(outcome) | ({"fault": None} if isinstance(outcome, Landed) else {})
    return json.dumps(fields) + "\n"


def read_outcome(line: str) -> Landed | Missed:
    """The outcome one complete line of the outcomes file holds."""
    fields = cast("dict[str, object]", json.loads(line))
    fault = fields.pop("fault")
    if fault is None:
        replaced, source = fields.pop("replaced"), fields.pop("source")
        landed = cast("dict[str, int | float | str | None]", fields)
        return Landed(
            **landed,  # pyright: ignore[reportArgumentType]  # why: the line holds exactly Landed's other fields, as outcome_line wrote them
            replaced=None if replaced is None else FetchFault(str(replaced)),
            source=None if source is None else Source(str(source)),
        )
    return Missed(name=str(fields["name"]), fault=FetchFault(str(fault)), detail=str(fields["detail"]))


def download(
    *,
    repo: str,
    revision: str,
    files: Sequence[Pinned],
    folder: Path,
    staging: Path,
    endpoint: str | None,
    workers: int,
) -> None:
    """Each of `files` into `folder` from `repo` at `revision` through the fetch's `staging` folder, `workers` at
    once in the order given, each outcome appended to the staging folder's OUTCOMES as one line as soon as it ends.
    Every file is attempted whatever another's download raised. Once all have ended, the first download that raised,
    in that order, raises its exception again: an error no outcome names is a defect, and it ends the worker."""
    written = threading.Lock()
    out, downloads = staging / OUTCOMES, staging / DOWNLOADS

    def fetch_and_record(pinned: Pinned) -> None:
        outcome = fetch_one(repo, revision, pinned, folder, downloads, endpoint, lock=_locked(folder, pinned))
        line = outcome_line(outcome)
        with written, out.open("a", encoding="utf-8") as handle:
            handle.write(line)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fetch") as pool:
        tasks = [pool.submit(fetch_and_record, pinned) for pinned in files]
    for task in tasks:
        task.result()


def fetch_one(
    repo: str,
    revision: str,
    pinned: Pinned,
    folder: Path,
    staged: Path,
    endpoint: str | None,
    *,
    lock: AbstractContextManager[object],
) -> Landed | Missed:
    """One pinned file in `folder` with its pinned bytes: found there under its own name from an earlier run, read
    where it is and kept, or downloaded from the Hub at `endpoint` (huggingface.co, or HF_ENDPOINT, when None) into
    `staged`, the staging folder's DOWNLOADS, read there and moved under its own name with one rename inside `lock`,
    over a found copy whose bytes differ, which the outcome names. `lock` is what the rename holds, the file's
    locks, `_locked`'s two, taken through the folder's path. The rename reaches `folder` through its
    path, so it stays in the folder the fetch named only where no one but the fetch's user may write the folder's
    parent. A download with other bytes is removed, and no name in `folder` is: a refusal holds for the bytes it
    read, and the file under that name may since be another fetch's verified one. The client's HTTP and file errors
    are OSErrors, and a request it could not complete raises one of its request errors (a transport failure it could
    not resume, a body it could not decode, too many redirects); either names the file as not downloaded, an OSError
    reading, locking, moving or removing a file names it as unreadable, and any other error is a defect that ends
    the process."""
    started = time.monotonic()
    final = folder / pinned.name
    replaced: Missed | None = None
    # why: a failure names the step it stopped, reading or moving a file, or the client's download
    fault = FetchFault.UNREADABLE
    try:  # boundary: the Hub through huggingface_hub, and the folder's disk; a failure left after the retries names it
        if final.is_file():
            replaced = _refusal(final, pinned)
            if replaced is None:
                check_s = time.monotonic() - started
                return Landed(
                    name=pinned.name,
                    size_bytes=pinned.size_bytes,
                    fetch_s=0.0,
                    check_s=check_s,
                    replaced=None,
                    source=None,
                )
        fault = FetchFault.NOT_DOWNLOADED
        asked = time.monotonic()
        path = Path(
            hf_hub_download(repo, pinned.name, revision=revision, local_dir=staged, endpoint=endpoint, token=False)
        )
        fault = FetchFault.UNREADABLE
        fetched = time.monotonic()
        refused = _refusal(path, pinned)
        if refused is not None:
            path.unlink()
            return refused
        with lock:
            path.replace(final)
    except (OSError, httpx.RequestError) as failure:
        detail = f"{type(failure).__name__}: {failure}"[:DETAIL_CHARS]
        return Missed(name=pinned.name, fault=fault, detail=detail)
    return Landed(
        name=pinned.name,
        size_bytes=pinned.size_bytes,
        fetch_s=fetched - asked,
        check_s=time.monotonic() - fetched,
        replaced=None if replaced is None else replaced.fault,
        source=Source.HUGGINGFACE,
    )


@contextmanager
def _locked(folder: Path, pinned: Pinned) -> Generator[None]:
    """The locks of the pinned file in `folder`, its bytes' and then its name's (`fetch_folder.file_lock` and
    `name_lock`), held until the block ends; the folder is opened through its path, as the rename into place names
    it."""
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with file_lock(pinned.sha256, fd) as partial, name_lock(pinned.name, partial):
            yield
    finally:
        os.close(fd)


def _refusal(path: Path, pinned: Pinned) -> Missed | None:
    """Why the file at `path` is not the pinned one, its size checked before any byte is read, or None when its size
    and SHA-256 are the pinned ones; the digests are compared in the same time wherever they differ."""
    size = path.stat().st_size
    if size != pinned.size_bytes:
        detail = f"it is {size} bytes, and the pinned revision's is {pinned.size_bytes}"
        return Missed(name=pinned.name, fault=FetchFault.SIZE_MISMATCH, detail=detail)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if not hmac.compare_digest(digest, pinned.sha256):
        detail = f"it has SHA-256 {digest}, and the pinned revision's is {pinned.sha256}"
        return Missed(name=pinned.name, fault=FetchFault.DIGEST_MISMATCH, detail=detail)
    return None


def main(argv: Sequence[str]) -> int:
    """Run the downloads the SPEC in STAGING, the one argument, names; exit 0 once every file's outcome is written,
    and end with a download's defect raised, a nonzero status, once every other file's outcome is."""
    staging = Path(argv[0])
    spec = cast("dict[str, object]", json.loads((staging / SPEC).read_text(encoding="utf-8")))
    pins = cast("list[tuple[str, int, str]]", spec["files"])
    files = [Pinned(name=name, size_bytes=size, sha256=digest) for name, size, digest in pins]
    disable_progress_bars()
    endpoint = spec["endpoint"]
    download(
        repo=str(spec["repo"]),
        revision=str(spec["revision"]),
        files=files,
        folder=Path(str(spec["folder"])),
        staging=staging,
        endpoint=None if endpoint is None else str(endpoint),
        workers=int(cast("int", spec["workers"])),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
