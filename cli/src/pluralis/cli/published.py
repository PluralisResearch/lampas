"""The records this release publishes, each by its name:
`reproduce NAME` reruns the record pinned under NAME on the user's own ring and judges the rerun against it (`judge`).

`pins.PUBLISHED` pins each name's record by the SHA-256 and the size of its bytes, written by hand in the release's
data commit, so the pin comes with the code that trusts it, and the record pins the rest: its preregistration names
each workload's SHA-256 and the commit the record ran. Each file sits at `results/<sha256>` in the store the weights
come from, the public one unless an operator names another, read with no key before anything rents: at most the pinned
size (a workload at most WORKLOAD_BYTES) in one GET and the engine fetch's retries within FETCH_S, checked against its
SHA-256 and kept at `<data>/published/<sha256>` (`published_root`), where a later run finds it and checks it again.

A name's run is a user's run of the record's preregistration (`asked_of`): the record's model, stages, K, transport and
workloads, every guard armed for DEADLINE_FACTOR times the record's measured wall time; `reproduce` leaves out the
preregistration's own seed options, which placed our ring, and its boxes run this command's own commit whatever
commit the record ran, since the release that pins the record vouches for it (`reproduce.refusal`).
"""

import hashlib
import http.client
import random
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from http import HTTPStatus
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli import models, runs, stops
from pluralis.cli.judge import Against
from pluralis.cli.judge_record import Published
from pluralis.cli.pins import PUBLISHED
from pluralis.cli.prereg import Prereg, Read
from pluralis.cli.provision import commit_of
from pluralis.cli.record import MEASURED, Record, wall_hours
from pluralis.cli.reproduce import Asked, shape_for

# why: the store's folder of published files, each named by its SHA-256
RESULTS: Final = "results"
# why: Cloudflare refuses urllib's own agent with a 403, as the engine's fetch found (`fetch_http.USER_AGENT`)
USER_AGENT: Final = "pluralis-cli-published/1"
# units: seconds one file's fetch may take, its retries included
FETCH_S: Final = 60.0
# units: bytes. A workload is at most a few thousand prompts; past this it's none of ours, and nothing more is read
WORKLOAD_BYTES: Final = 64 * 2**20
# why: the plan arms a rerun's guards for twice the record's measured wall time, placement and loading included
DEADLINE_FACTOR: Final = 2.0


class FetchError(Exception):
    """A published file that didn't download or isn't the bytes pinned, with nothing rented: why, in the one line the
    command says."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"failed: {reason}; nothing is rented, so rerun later")


def name_refusal(name: str) -> str | None:
    """Why `name` is refused, a name no record is published under, None for a published one."""
    if name in PUBLISHED:
        return None
    names = sorted(PUBLISHED)
    listed = " and ".join(filter(None, (", ".join(names[:-1]), names[-1]))) if names else ""
    action = f"name one of {listed}" if names else "this version publishes none yet"
    return f"refused: no published record is named {name}; {action}"


def published_root() -> Path:
    """The folder each published file is kept in by its SHA-256, beside the runs' folder."""
    return runs.root().parent / "published"


def fetched(store: str, sha256: str, size: int, what: str) -> Path:
    """The file of `sha256` kept in `published_root`, downloaded from `store` when it isn't there whole, at most
    `size` bytes, and checked against its SHA-256; `what` names it in a line. FetchError for one that doesn't download
    or isn't those bytes."""
    path = published_root() / sha256
    if path.is_file():
        with path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() == sha256:
                return path
    url = f"{store.rstrip('/')}/{RESULTS}/{sha256}"
    data = downloaded(url, size, what)
    if (found := hashlib.sha256(data).hexdigest()) != sha256:
        reason = f"{what} from {url} has SHA-256 {found[:12]}, not the {sha256[:12]} this version pins"
        raise FetchError(reason)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{sha256}.", delete=False) as file:
        file.write(data)
    Path(file.name).replace(path)
    return path


def downloaded(url: str, size: int, what: str) -> bytes:
    """The bytes at `url`, at most `size`: one GET, and another after a full-jitter backoff while the answer is a 429,
    a 5xx or a failed connection, at most the engine fetch's GETs (`models.Engine`), all within FETCH_S; FetchError
    when none answers."""
    engine = models.engine()
    ends = time.monotonic() + FETCH_S
    agent = {"User-Agent": USER_AGENT}
    request = urllib.request.Request(url, headers=agent)  # noqa: S310  # why: the public store, or the operator's
    why = ""
    for attempt in range(1, engine.fetch_attempts + 1):
        answer = answered(request, size, ends)
        if isinstance(answer, bytes):
            return answer
        why, retryable = answer
        backoff_s = min(engine.backoff_cap_s, engine.backoff_base_s * 2**attempt)
        wait_s = random.uniform(0.0, backoff_s)  # noqa: S311  # why: jitter
        if not retryable or attempt == engine.fetch_attempts or time.monotonic() + wait_s >= ends:
            break
        stops.pause(wait_s)
    reason = f"{what} didn't download from {url} ({why})"
    raise FetchError(reason)


def answered(request: urllib.request.Request, size: int, ends: float) -> bytes | tuple[str, bool]:
    """The first `size` bytes of the answer to `request`, read before `ends` on the monotonic clock, or why not and
    whether another GET may mend it."""
    try:  # boundary: the store over HTTP; an answer that isn't the bytes is the fetch's failure, named
        opened = urllib.request.urlopen(request, timeout=ends - time.monotonic())  # noqa: S310  # why: as `downloaded`
        with opened as response:
            return response.read(size)
    except urllib.error.HTTPError as error:
        transient = error.code == HTTPStatus.TOO_MANY_REQUESTS or error.code >= HTTPStatus.INTERNAL_SERVER_ERROR
        return f"HTTP {error.code}", transient
    except (OSError, http.client.HTTPException) as error:
        reason = error.reason if isinstance(error, urllib.error.URLError) else error
        return str(reason) or type(reason).__name__, True


def read_of(name: str, store: str) -> tuple[Read, Against]:
    """The preregistration the record pinned under `name` holds, read from the record and the workloads it names,
    each fetched from `store` (`fetched`), with what the rerun is judged against; FetchError for a file that doesn't
    download or isn't the pinned bytes. The read's path is the name, which every line that names the run says."""
    pin = PUBLISHED[name]
    record = msgspec.json.decode(fetched(store, pin.sha256, pin.size, f"the record {name}").read_bytes(), type=Record)
    data = bytes(record.preregistration)
    prereg = msgspec.json.decode(data, type=Prereg)
    workloads = {
        key: fetched(store, workload.sha256, WORKLOAD_BYTES, f"the record {name}'s workload {key}")
        for key, workload in prereg.workloads.items()
    }
    read = Read(path=Path(name), data=data, sha256=record.preregistration_sha256, prereg=prereg, workloads=workloads)
    return read, Against(published=Published(name=name, sha256=pin.sha256), record=record)


def hours_of(record: Record) -> float:
    """The hours a rerun of `record` arms every guard for: DEADLINE_FACTOR times the record's measured wall time
    (`record.wall_hours`)."""
    return DEADLINE_FACTOR * wall_hours(record)


def asked_of(name: str, *, store: str, parts: Sequence[str] = (), seed_options: Sequence[str] = ()) -> Asked:
    """The rerun of the record published as `name`, fetched from `store` (`read_of`), the parts `parts` names or every
    part, with the operator's `seed_options`: the ring's shape its preregistration asks (`reproduce.shape_for`), every
    guard armed for `hours_of` and its boxes running this command's own commit (`provision.commit_of`). FetchError for
    a file that doesn't download or isn't the pinned bytes, PreconditionError for a model no ring of that shape serves
    and a command that can't name its commit."""
    read, against = read_of(name, store)
    return Asked(
        read=read,
        shape=shape_for(read, store),
        hours=hours_of(against.record),
        store=store,
        commit=commit_of(None),
        parts=tuple(parts),
        seed_options=tuple(seed_options),
        against=against,
    )


def record_line(asked: Asked, against: Against) -> str:
    """The `record` line: the name, the SHA-256 checked, the parts measured, when and at which commit, and the hours
    every guard is armed for."""
    record, prereg = against.record, asked.read.prereg
    measured = sum(part.status == MEASURED for part in record.parts.values())
    return (
        f"{against.published.name}: SHA-256 {against.published.sha256[:12]} as pinned, {measured} of "
        f"{len(record.parts)} parts measured from {record.attempts[0].started_utc[:10]} at {prereg.commit[:12]}; "
        f"every guard armed for {asked.hours:.1f} h, {DEADLINE_FACTOR:g} times its wall time"
    )
