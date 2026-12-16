"""The stage fetch puts in a folder the pinned checkpoint files that one stage of a model loads, so a node can start
that stage from them.

Usage, on the machine that will run the stage:

    python -m pluralis.engine.fetch MODEL_ID FOLDER --layers START END --record-dir DIR [--store URL] [--hub URL]
        [--connections N] [--deadline-s S]

MODEL_ID names a model whose checkpoint and store manifest the engine pins (`plugins.registry`), START and END the
stage's layers, FOLDER the folder to fill. The files are the index, then the shards the stage's load reads by it, the
last stage's with its drafter's: the files that hold the tensors the model's plugin names for the stage
(`ModelPlugin.stored_tensors`, `plugins.stage_files`), and the last stage's also with the checkpoint's tokenizer,
which the coordinator on that stage reads. The plugin's architecture gives the model's layers, where the last stage
ends. URL, the store's base, is the public weights store (PUBLIC_STORE) unless `--store` names another: a bucket
holding each pinned checkpoint's weights at `<store>/<repo>/<revision>/<name>` beside its weights manifest, read over
HTTPS with no key, and used only when that manifest's SHA-256 is the engine's pin. The store holds the weights alone,
so the tokenizer comes from the Hub alone. A repackaged variant's files (`Checkpoint.variant`) are in the store
alone, so the Hub is never asked for them, and a store whose manifest isn't the pinned one misses the index at once.

A fetch holds FOLDER alone and removes a stopped fetch's part files; a file already there is kept once its SHA-256 is
its pin's. Each other file comes in ranges through `fetch_http`, each retried alone on a 429, a 5xx or a dropped
connection, then taken from the Hugging Face Hub at the pinned revision (`<hub>/<repo>/resolve/<revision>/<name>`),
into a part file whose disk is reserved first; it is checked once, other bytes bringing it whole from the Hub, and
renamed under the R2 stack's lock of its name, waited for no longer than the deadline. The fetch ends at
`--deadline-s`, by default `default_deadline_s` of the files it takes: the index's while it reads the manifest and the
index, then the stage's. Each file's outcome is one event in DIR's record, and a source's failure is written before the
next source starts.

`fetch_linked` brings pinned files from a private store the same way, each from its own signed link, which the store's
operator makes for the run so no key reaches the box, with no Hub to fall back on: the activation codec's state a stage
reads beside its checkpoint (`pluralis.testing.codec_state`).

Exit 0 when every file is in FOLDER, 1 when a file isn't or the folder's own disk failed, and 2 when refused before any
request: a model without a pinned manifest, layers outside the model, a value out of its range, or a folder another
fetch holds.

Precedent: huggingface_hub's `hf_hub_download` (the resolve URL into a temporary file, renamed into place), and
hf_transfer's and s5cmd's parallel ranged GETs. Left out: resuming a part file; stamina, which the lock doesn't hold
yet, so one bounded loop stands in.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import secrets
import sys
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Final

from pluralis.engine.fetch_http import (
    DIGEST_MISMATCH,
    PAST_DEADLINE,
    PUBLIC_STORE,
    RANGE_BYTES,
    Connections,
    Failure,
    get_range,
    read_body,
    retried,
)
from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile, read_weight_map
from pluralis.engine.plugins.registry import CHECKPOINTS, PLUGINS, STORE_MANIFESTS, model_plugin
from pluralis.engine.plugins.stage_files import stage_files
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE, Sink, open_sink

# why: the Hub is every pin's upstream, so its address is no deployment's choice
HUB: Final = "https://huggingface.co"
MANIFEST: Final = "manifest.json"
PART_SUFFIX: Final = ".part"
# why: the R2 stack's lock folder, whose name locks every writer of a final name takes, and this fetch's folder lock
LOCKS, FOLDER_LOCK = ".partial", "fetch.lock"
# why: a part file this fetch made, `.<name>.<8 hex>.part`, the only kind its cleanup removes
_PART: Final = re.compile(r"\.(?P<name>.+)\.[0-9a-f]{8}" + re.escape(PART_SUFFIX))
# units: bytes a second. why: the test kit's fetch bounds a fetch by the checkpoint's bytes at this rate; the slowest
# store rate a rented box gave this fetch was 14 MB/s
SLOWEST_RATE_BYTES_S: Final = 10_000_000
# units: seconds a fetch may take beside its bytes at SLOWEST_RATE_BYTES_S: the connects, the manifest and the retries
MIN_DEADLINE_S: Final = 60.0
# units: seconds between two tries of a name lock another writer holds
LOCK_POLL_S: Final = 0.05
NAME_LOCK_PAST_DEADLINE: Final = "past_deadline waiting for its name's lock"
# units: ranges in flight, each on its own connection, and the most `--connections` takes. why: a rented box's rate
# from the store grew with connections, 0.119 GB/s at 8, 0.296 at 16, 0.485 at 32 and 0.859 at 64, with no 429 in 900
CONNECTIONS, MAX_CONNECTIONS = 64, 256
# units: seconds, the longest `--deadline-s` a fetch takes, a week
MAX_DEADLINE_S: Final = 7 * 86_400.0
STORE_SOURCE, HUB_SOURCE = "store", "hub"
# why: the reason a file's fetched event gives for the store not asked, a file the store's manifest doesn't list
NOT_LISTED: Final = "not_listed"
EXIT_FETCHED, EXIT_MISSED, EXIT_REFUSED = 0, 1, 2


class FolderHeldError(RuntimeError):
    """Another fetch holds the folder, so this one makes no request and changes nothing there."""

    def __init__(self, folder: Path) -> None:
        super().__init__(f"another fetch holds {folder}")


class ManifestMismatchError(ValueError):
    """The pinned manifest and the pinned checkpoint disagree on a file, which one engine build never holds."""

    def __init__(self, name: str) -> None:
        super().__init__(f"the pinned manifest lists {name} otherwise than the pinned checkpoint")


@dataclass(frozen=True, slots=True, kw_only=True)
class Got:
    """How one range ended: the source that delivered it, None when neither did, and each failed source's reason."""

    source: str | None
    failures: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Source:
    """Where a checkpoint's files come from: the source's name and the URL prefix of each of its files, or for a
    source of signed links, each file's own link by its name."""

    name: str
    prefix: str = ""
    links: Mapping[str, str] = field(default_factory=dict[str, str])

    def url(self, name: str) -> str:
        """The URL of the file `name` at this source."""
        return self.links[name] if self.links else self.prefix + name


@dataclass(frozen=True, slots=True, kw_only=True)
class Fetch:
    """One stage's fetch: the folder it fills, the record its events go to, its connections, the sources in the order
    to try, the Hub among them unless the files are a variant's, which the store alone holds, why the store is not
    among them, the bytes of a range, when it started and when it ends on the monotonic clock, and each (file, source,
    reason) whose failure the record already names."""

    folder: Path
    sink: Sink
    connections: Connections
    sources: tuple[Source, ...]
    hub: Source | None
    no_store: str
    range_bytes: int
    started: float
    ends: float
    told: set[tuple[str, str, str]] = field(default_factory=set[tuple[str, str, str]])
    told_lock: threading.Lock = field(default_factory=threading.Lock)

    def files(self, files: Sequence[PinnedFile], pool: ThreadPoolExecutor) -> dict[str, str]:
        """Fetch `files` with the pool's threads, each placed under its name once its SHA-256 is its pin's; each one
        that wasn't placed, by name, with why. A file already there is kept only when its SHA-256 is its pin's."""
        kept = list(pool.map(self._kept, files))
        todo = [pinned for pinned, held in zip(files, kept, strict=True) if not held]
        for pinned in files:
            if pinned not in todo:
                self._fetched(pinned, (), 0)
        opened = {pinned.name: _part_file(self.folder, pinned) for pinned in todo}
        running = {pinned.name: self._ranges(pinned, opened[pinned.name][0], self.sources, pool) for pinned in todo}
        missed: dict[str, str] = {}
        for pinned in todo:
            descriptor, path = opened[pinned.name]
            self._until_deadline(running[pinned.name])
            got = [future.result() for future in running[pinned.name]]
            got, reason = self._checked(pinned, descriptor, path, got, pool)
            if not reason:
                os.fsync(descriptor)
            os.close(descriptor)
            if not reason and not _renamed(self.folder, path, pinned.name, self.ends):
                reason = NAME_LOCK_PAST_DEADLINE
            if reason:
                path.unlink()
                self.sink.emit(EventName.ENGINE_WEIGHTS_MISSED, file_name=pinned.name, reason=reason)
                missed[pinned.name] = reason
            else:
                self._fetched(pinned, got, round((time.monotonic() - self.started) * 1000))
        return missed

    def _kept(self, pinned: PinnedFile) -> bool:
        """Whether the file already at the pinned name holds the pinned bytes."""
        path = self.folder / pinned.name
        return path.is_file() and path.stat().st_size == pinned.size_bytes and _sha256(path) == pinned.sha256

    def _until_deadline(self, running: Sequence[Future[Got]]) -> None:
        """Wait for `running` until the fetch's deadline, then shut every connection, so a range still reading ends."""
        _, waiting = wait(running, timeout=max(self.ends - time.monotonic(), 0.0))
        if waiting:
            self.connections.abort()

    def _ranges(
        self, pinned: PinnedFile, descriptor: int, sources: Sequence[Source], pool: ThreadPoolExecutor
    ) -> list[Future[Got]]:
        size = pinned.size_bytes
        return [
            pool.submit(self._range, pinned.name, descriptor, start, min(start + self.range_bytes, size), sources)
            for start in range(0, size, self.range_bytes)
        ]

    def _checked(
        self, pinned: PinnedFile, descriptor: int, path: Path, got: list[Got], pool: ThreadPoolExecutor
    ) -> tuple[list[Got], str]:
        """The ranges' outcomes, and why the file can't be placed, empty when it can. A store's other bytes send the
        whole file to the Hub, whose copy is checked once more."""
        reason = _refusal(got, path, pinned)
        if reason != DIGEST_MISMATCH:
            return got, reason
        if all(one.source == HUB_SOURCE for one in got):
            return got, f"{HUB_SOURCE} {DIGEST_MISMATCH}"
        failure = f"{STORE_SOURCE} {DIGEST_MISMATCH}"
        if self.hub is None:
            return got, failure
        self.told_once(pinned.name, STORE_SOURCE, DIGEST_MISMATCH, HUB_SOURCE)
        running = self._ranges(pinned, descriptor, (self.hub,), pool)
        self._until_deadline(running)
        again = [future.result() for future in running]
        again = [replace(one, failures=(failure, *one.failures)) for one in again]
        reason = _refusal(again, path, pinned)
        return again, f"{failure}; {HUB_SOURCE} {DIGEST_MISMATCH}" if reason == DIGEST_MISMATCH else reason

    def _range(self, name: str, descriptor: int, start: int, end: int, sources: Sequence[Source]) -> Got:
        failures: list[str] = []
        for at, source in enumerate(sources):
            if time.monotonic() >= self.ends:
                failures.append(f"{source.name} {PAST_DEADLINE}")
                break
            get = partial(get_range, self.connections, source.url(name), descriptor, start, end, self.ends)
            failure = retried(self.sink, name, source.name, get, self.ends)
            if failure is None:
                return Got(source=source.name, failures=tuple(failures))
            failures.append(f"{source.name} {failure.reason}")
            if at + 1 < len(sources):
                self.told_once(name, source.name, failure.reason, sources[at + 1].name)
        return Got(source=None, failures=tuple(failures))

    def told_once(self, name: str, source: str, reason: str, next_source: str) -> None:
        """Write a source's failure of a file to the record before the next source starts, once per reason."""
        with self.told_lock:
            if (name, source, reason) in self.told:
                return
            # invariant: marked only once written, so no worker that sees the mark starts its fallback before the line
            self.sink.emit(
                EventName.ENGINE_SOURCE_FAILED, file_name=name, source=source, reason=reason, next_source=next_source
            )
            self.told.add((name, source, reason))

    def _fetched(self, pinned: PinnedFile, got: Sequence[Got], fetch_ms: int) -> None:
        no_store = f"manifest {self.no_store}" if self.no_store and got else ""
        store_failure = next((one.failures[0] for one in got if one.failures), no_store)
        self.sink.emit(
            EventName.ENGINE_WEIGHTS_FETCHED,
            file_name=pinned.name,
            byte_count=pinned.size_bytes,
            fetch_ms=fetch_ms,
            store_range_count=sum(one.source == STORE_SOURCE for one in got),
            hub_range_count=sum(one.source == HUB_SOURCE for one in got),
            store_failure=store_failure,
        )


def fetch_stage(  # noqa: PLR0913  # why: the stage, its folder and record, the two sources, two widths and the deadline
    model_id: str,
    checkpoint: Checkpoint,
    manifest_sha256: str,
    layers: range,
    folder: Path,
    sink: Sink,
    *,
    store: str,
    hub: str = HUB,
    connections_count: int = CONNECTIONS,
    range_bytes: int = RANGE_BYTES,
    deadline_s: float | None = None,
) -> list[str]:
    """Fetch into `folder` the index of `checkpoint` and then the shards the stage holding `layers` of `model_id`
    reads, with the tokenizer for the last stage, from the store at `store` beside the manifest
    whose SHA-256 is `manifest_sha256`, and from the Hub at `hub` in its place, `connections_count` workers on ranges
    of `range_bytes`, all within `deadline_s` seconds, by default `default_deadline_s` of the files it takes; the names
    of the files that didn't arrive, none when the stage can load. `FolderHeldError` before any request when another
    fetch holds `folder`."""
    started = time.monotonic()
    plugin = model_plugin(model_id)
    text = _text_files(plugin.spec(model_id).layer_count, checkpoint, layers)
    pinned_files = (checkpoint.index, *checkpoint.shards, *text)

    def ends(files: Sequence[PinnedFile]) -> float:
        return started + (default_deadline_s(files) if deadline_s is None else deadline_s)

    folder.mkdir(parents=True, exist_ok=True)
    repo, revision = checkpoint.repo, checkpoint.revision
    from_hub = Source(name=HUB_SOURCE, prefix=f"{hub}/{repo}/resolve/{revision}/")
    from_store = Source(name=STORE_SOURCE, prefix=f"{store}/{repo}/{revision}/")
    with _held(folder), Connections() as connections, ThreadPoolExecutor(connections_count) as pool:
        _remove_parts(folder, pinned_files)
        index_ends = ends([checkpoint.index])
        read = partial(read_body, connections, from_store.prefix + MANIFEST, index_ends)
        reading = pool.submit(retried, sink, MANIFEST, STORE_SOURCE, read, index_ends)
        if wait([reading], timeout=max(index_ends - time.monotonic(), 0.0)).not_done:
            connections.abort()
        manifest = reading.result()
        no_store = _store_refusal(manifest, manifest_sha256, checkpoint)
        if no_store and checkpoint.variant is not None:
            # why: a variant's files are in the store alone, so a store whose manifest isn't the pinned one has none
            sink.emit(EventName.ENGINE_WEIGHTS_MISSED, file_name=checkpoint.index.name, reason=f"manifest {no_store}")
            return [checkpoint.index.name]
        fallback = (from_hub,) if checkpoint.variant is None else ()
        fetch = Fetch(
            folder=folder,
            sink=sink,
            connections=connections,
            sources=(from_hub,) if no_store else (from_store, *fallback),
            hub=from_hub if fallback else None,
            no_store=no_store,
            range_bytes=range_bytes,
            started=started,
            ends=index_ends,
        )
        if no_store:
            fetch.told_once(MANIFEST, STORE_SOURCE, no_store, HUB_SOURCE)
        missed = fetch.files([checkpoint.index], pool)
        if missed:
            return list(missed)
        shards = stage_files(checkpoint, read_weight_map(folder, checkpoint), plugin.stored_tensors(model_id, layers))
        staged = replace(fetch, ends=ends([checkpoint.index, *shards, *text]))
        # why: the store holds a checkpoint's weights alone, so it is never asked for the tokenizer
        from_hub_alone = replace(staged, sources=(from_hub,), hub=from_hub, no_store=no_store or NOT_LISTED)
        return [*staged.files(shards, pool), *from_hub_alone.files(text, pool)]


def fetch_linked(
    files: Sequence[PinnedFile],
    links: Mapping[str, str],
    folder: Path,
    sink: Sink,
    *,
    connections_count: int = CONNECTIONS,
    range_bytes: int = RANGE_BYTES,
    deadline_s: float | None = None,
) -> dict[str, str]:
    """Fetch `files` into `folder`, each in ranges from its own signed link in `links` by its name, which a store's
    operator made for this fetch, and each placed under its name only once its SHA-256 is its pin's, as a stage's
    checkpoint is, `connections_count` workers on ranges of `range_bytes`, all within `deadline_s` seconds, by default
    `default_deadline_s` of the files; each file that didn't arrive, by name, with why. No other source is asked, and
    every file of `files` must have its link. `FolderHeldError` before any request when another fetch holds the
    folder."""
    started = time.monotonic()
    folder.mkdir(parents=True, exist_ok=True)
    with _held(folder), Connections() as connections, ThreadPoolExecutor(connections_count) as pool:
        _remove_parts(folder, files)
        fetch = Fetch(
            folder=folder,
            sink=sink,
            connections=connections,
            sources=(Source(name=STORE_SOURCE, links=links),),
            hub=None,
            no_store="",
            range_bytes=range_bytes,
            started=started,
            ends=started + (default_deadline_s(files) if deadline_s is None else deadline_s),
        )
        return fetch.files(files, pool)


def _remove_parts(folder: Path, files: Sequence[PinnedFile]) -> None:
    """Remove the part files a stopped fetch of any of `files` left in `folder`, and no other file."""
    names = {pinned.name for pinned in files}
    for stale in folder.glob(f".*{PART_SUFFIX}"):
        if (found := _PART.fullmatch(stale.name)) is not None and found["name"] in names:
            stale.unlink()


def _text_files(layer_count: int, checkpoint: Checkpoint, layers: range) -> tuple[PinnedFile, ...]:
    """The files beside the weights that the stage holding `layers` of a model of `layer_count` layers reads: the
    tokenizer, on the last stage, the coordinator's, when the checkpoint pins one; none elsewhere."""
    last = layers.stop == layer_count
    return (checkpoint.tokenizer,) if last and checkpoint.tokenizer is not None else ()


def default_deadline_s(files: Sequence[PinnedFile]) -> float:
    """The seconds a fetch of `files` may take when its caller names none: their bytes at SLOWEST_RATE_BYTES_S, and
    MIN_DEADLINE_S beside them."""
    return MIN_DEADLINE_S + sum(pinned.size_bytes for pinned in files) / SLOWEST_RATE_BYTES_S


def _store_refusal(answer: bytes | Failure, sha256: str, checkpoint: Checkpoint) -> str:
    """Why the store isn't used, empty when its manifest is the pinned one; `ManifestMismatchError` when that manifest
    lists a pinned file otherwise than the checkpoint."""
    if isinstance(answer, Failure):
        return answer.reason
    if hashlib.sha256(answer).hexdigest() != sha256:
        return "not_pinned"
    # invariant: these bytes have the pinned digest, so the document is the one the engine pinned, of the known schema
    listed = {file["name"]: (file["size_bytes"], file["sha256"]) for file in json.loads(answer)["files"]}
    for pinned in (checkpoint.index, *checkpoint.shards):
        if listed.get(pinned.name) != (pinned.size_bytes, pinned.sha256):
            raise ManifestMismatchError(pinned.name)
    return ""


def _refusal(got: Sequence[Got], path: Path, pinned: PinnedFile) -> str:
    """Why a file's ranges can't be placed, empty when they can: a range no source delivered, by each source's reason,
    else the file's one SHA-256 check."""
    lost = next((one for one in got if one.source is None), None)
    if lost is not None:
        return "; ".join(lost.failures)
    return "" if _sha256(path) == pinned.sha256 else DIGEST_MISMATCH


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextmanager
def _held(folder: Path) -> Iterator[None]:
    """`folder` held for this fetch alone through `.partial/fetch.lock`, until the block ends; `FolderHeldError` at
    once while another fetch holds it."""
    locks = folder / LOCKS
    locks.mkdir(mode=0o700, exist_ok=True)
    descriptor = os.open(locks / FOLDER_LOCK, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if not _locked(descriptor):
            raise FolderHeldError(folder)
        yield
    finally:
        os.close(descriptor)


def _locked(descriptor: int) -> bool:
    """Whether this process now holds the lock of the open file `descriptor`, taken without waiting."""
    try:  # boundary: a lock another writer holds is the designed answer, not a failure
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _renamed(folder: Path, path: Path, name: str, ends: float) -> bool:
    """Whether the checked part file at `path` moved to `name` in `folder` under the R2 stack's lock of that name,
    which another writer may hold for a while; False, nothing moved, when `ends` on the monotonic clock comes first."""
    lock = folder / LOCKS / f"name-{hashlib.sha256(name.encode()).hexdigest()}.lock"
    descriptor = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        while not _locked(descriptor):
            if time.monotonic() >= ends:
                return False
            time.sleep(LOCK_POLL_S)
        path.replace(folder / name)
        return True
    finally:
        os.close(descriptor)


def _part_file(folder: Path, pinned: PinnedFile) -> tuple[int, Path]:
    """A new part file of the pinned size in `folder`, readable by this user alone, opened for writing, its disk space
    reserved, so a disk too small for the file fails here and not minutes into its download."""
    path = folder / f".{pinned.name}.{secrets.token_hex(4)}{PART_SUFFIX}"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    if sys.platform == "darwin":
        # why: macOS has no posix_fallocate, and only the test lanes run the fetch there
        os.ftruncate(descriptor, pinned.size_bytes)
    elif pinned.size_bytes:
        os.posix_fallocate(descriptor, 0, pinned.size_bytes)
    return descriptor, path


def main(argv: Sequence[str]) -> int:
    """Run the fetch the usage describes; its exit status, a refusal's through argparse's usage error."""
    parser = argparse.ArgumentParser(prog="python -m pluralis.engine.fetch", description="fetch one stage's files")
    parser.add_argument("model_id")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--layers", nargs=2, type=int, required=True, metavar=("START", "END"))
    parser.add_argument("--store", default=PUBLIC_STORE, help="the store's base URL; the public store by default")
    parser.add_argument("--record-dir", type=Path, required=True)
    parser.add_argument("--hub", default=HUB)
    parser.add_argument("--connections", type=int, default=CONNECTIONS)
    parser.add_argument("--deadline-s", type=float, help="the fetch's bound; the checkpoint at 10 MB/s by default")
    args = parser.parse_args(argv)
    checkpoint = CHECKPOINTS.get(args.model_id)
    start, end = args.layers
    if args.model_id not in PLUGINS or checkpoint is None or args.model_id not in STORE_MANIFESTS:
        parser.error(f"{args.model_id} has no pinned checkpoint and store manifest")
    layer_count = model_plugin(args.model_id).spec(args.model_id).layer_count
    if not 0 <= start < end <= layer_count:
        parser.error(f"layers {start} to {end} are not a stage of {args.model_id}'s {layer_count}")
    deadline = MAX_DEADLINE_S if args.deadline_s is None else args.deadline_s
    if not (0 < args.connections <= MAX_CONNECTIONS and 0 < deadline <= MAX_DEADLINE_S):
        parser.error(f"--connections takes 1 to {MAX_CONNECTIONS} and --deadline-s above 0 to {MAX_DEADLINE_S:.0f}")
    try:  # boundary: a folder another fetch holds is a refusal before any request, in argparse's usage error
        missed = fetch_stage(
            args.model_id,
            checkpoint,
            STORE_MANIFESTS[args.model_id],
            range(start, end),
            args.folder,
            open_sink(args.record_dir / EVENTS_FILE),
            store=args.store.rstrip("/"),
            hub=args.hub.rstrip("/"),
            connections_count=args.connections,
            deadline_s=args.deadline_s,
        )
    except FolderHeldError as error:
        parser.error(str(error))
    return EXIT_MISSED if missed else EXIT_FETCHED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
