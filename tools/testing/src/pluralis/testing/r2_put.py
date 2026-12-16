"""`tools/r2-put`: a run's large records into the records store, each file of a folder under the run's key prefix and
its path in the folder, read back at its size and SHA-256, and listed by key in the run's records folder: `R2.txt` for
a reader, with each object's size and SHA-256, and `SHA256SUMS` for `sha256sum -c`.

Usage, from the repository root, on the operator's machine, with the store's place and its write key in the
environment, never on the command line:

    tools/r2-put FOLDER PREFIX --records DIR [--match PATTERN]... [--min-bytes N] [--workers N]

The store's place is RECORDS_STORE_ENDPOINT, RECORDS_STORE_BUCKET and RECORDS_STORE_PREFIX, the key prefix of the
records' root in the bucket, and its write key RECORDS_STORE_WRITE_KEY_ID and RECORDS_STORE_WRITE_SECRET, each refused
by name when missing or malformed (`links.store_from`, `links.credential_from`). They're the records store's own
names, so an environment set up for the weights store, whose bucket may be public, never takes a run's records. A file
of FOLDER goes up when its path there matches a `--match` pattern, `*` crossing folders (`fnmatch`), every file by
default, and it holds at least `--min-bytes` bytes; its key is PREFIX and that path, below the store's prefix.

Before any request each chosen file is read whole for its size and SHA-256, and the command is refused, exit 2, in one
line, when the store's place or key is missing or malformed, FOLDER or DIR is not a folder, a folder in FOLDER can't
be listed, no file is chosen, or a chosen entry is a link, which is never followed, or not a regular file, holds more
than one PUT takes (`transfers.SINGLE_PUT_BYTES`), gives a key with a character a key here can't hold, or begins with
a private key's PEM header, as a box's ssh key does, which the store would keep for every reader of the bucket.

Each file then goes up as the publisher's do (`pluralis.testing.publish`), `--workers` at once, through links signed
here for LINK_LIFE_S that never leave the process. A HEAD finds the file stored with its SHA-256 and size and leaves
it, or finds another object, which is never written over, and fails it, or finds none. Then a PUT sends it with its
SHA-256 signed in, so the store refuses other bytes, and `if-none-match: *`, so it never replaces an object, and a
second HEAD confirms it. Every file in place is listed in DIR once the uploads end: `R2.txt`, begun with a line naming
the bucket and how each object was checked, gets `<key>  <size> B  SHA-256 <hex>`, and `SHA256SUMS` gets
`<hex>  <key>`, each key the bucket's. A list is rewritten whole through a new file and a rename and never gets a line
it holds already, so a rerun that finds every file in place adds nothing. No line holds a link's URL, the key's id or
its secret.

Exit statuses: 0 when every chosen file is in place and listed; 1 when one is not, each named, the others listed; 2
when refused before any request.
"""

import argparse
import errno
import fnmatch
import hashlib
import hmac
import os
import re
import stat
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Final

from pluralis.cli.lines import say
from pluralis.testing.links import (
    Credential,
    LinkError,
    Links,
    Method,
    Store,
    Wanted,
    checksum_headers,
    checksum_mode_headers,
    credential_from,
    query_of,
    sign_links,
    store_from,
)
from pluralis.testing.transfers import SINGLE_PUT_BYTES, TIMEOUT_S, Client, Stored, TransferError, client_until

# why: the records store's variables, its prefix followed by ENDPOINT, BUCKET, PREFIX, WRITE_KEY_ID and WRITE_SECRET
RECORDS_STORE: Final = "RECORDS_STORE_"
# units: seconds. why: every link is signed when the uploads start and used in this process alone; a run's records,
# tens of GB over an operator's upload of a few MB/s, go up well within it, and the client stops at its end
LINK_LIFE_S: Final = 12 * 3600
# why: uploads at once by default, the old per-run upload scripts' setting; at most MAX_WORKERS threads
WORKERS: Final = 8
MAX_WORKERS: Final = 64
# units: bytes a file is read in while it is hashed
READ_BYTES: Final = 2**20
# why: a PUT that signs this header in is create-only, so the store never replaces an object for it
CREATE_ONLY: Final = "if-none-match"
# why: the header a PEM private key file begins with, OpenSSH's, PKCS #8's and the older RSA and EC ones among them
PRIVATE_KEY: Final = re.compile(rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
# why: a key here is a link's (`links.Link.key`), and PREFIX is path segments each ending in /
_KEY: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,1023}")
_PREFIX: Final = re.compile(r"(?:[A-Za-z0-9][A-Za-z0-9._-]*/)+")
LISTED, SUMS = "R2.txt", "SHA256SUMS"
# why: what each refusal of a chosen file tells the operator to do
LEAVE_OUT: Final = "leave it out with --match"
EXIT_PUT, EXIT_FAILED, EXIT_REFUSED = 0, 1, 2


class RecordsError(ValueError):
    """A folder this command can't use, or a chosen file it won't put; the message names it and says what to do."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Record:
    """A chosen file: its path, its key below the store's prefix, its size in bytes and its SHA-256 in lowercase
    hex."""

    path: Path
    key: str
    size_bytes: int
    sha256: str


class State(StrEnum):
    """How a chosen file ended an upload."""

    UPLOADED = "uploaded"
    KEPT = "kept"
    FAILED = "failed"


@dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """A chosen file's end in an upload: its record, its state, why when it failed, and the seconds it took."""

    record: Record
    state: State
    detail: str
    seconds: float


def chosen(folder: Path, prefix: str, patterns: Sequence[str], *, min_bytes: int) -> list[Record]:
    """Every file under `folder` whose path there matches one of `patterns`, `*` crossing folders, and holds at least
    `min_bytes`, keyed by `prefix` and that path and read whole, in key order; refused (`RecordsError`) when none is,
    for a folder under it that can't be listed (`_unlisted`), and for a chosen entry `_record` refuses."""
    records: list[Record] = []
    for root, folders, files in folder.walk(on_error=_unlisted):
        folders.sort()
        for name in sorted(files):
            path = root / name
            relative = path.relative_to(folder).as_posix()
            if any(fnmatch.fnmatchcase(relative, pattern) for pattern in patterns):
                record = _record(path, f"{prefix}{relative}", min_bytes=min_bytes)
                records += [record] if record is not None else []
    if not records:
        reason = f"no file under {folder} matches {' or '.join(patterns)} with at least {min_bytes} bytes; "
        reason += "name the run's folder, or other --match patterns"
        raise RecordsError(reason)
    return sorted(records, key=lambda record: record.key)


def _unlisted(error: OSError) -> None:
    """`Path.walk`'s handler for a folder it can't list: refuse it by name, where the walk would skip it without a
    word, and the put would leave its files out of the store and both lists and still exit 0."""
    reason = f"{error.filename} can't be listed ({error.strerror}), so its files can't be chosen; make it readable "
    reason += "to this user"
    raise RecordsError(reason) from error


def _record(path: Path, key: str, *, min_bytes: int) -> Record | None:
    """The file at `path` as the record of `key`, read whole for its SHA-256, or None when it holds under `min_bytes`;
    refused for a key outside `_KEY`, a link, which is opened without following it, and a file `_refusal` names."""
    if _KEY.fullmatch(key) is None:
        reason = f"{path}'s key {key!r} holds a character past letters, digits and . _ - /; rename it or {LEAVE_OUT}"
        raise RecordsError(reason)
    # boundary: a link, which O_NOFOLLOW refuses with ELOOP, is named as one; any other failure to open is the error's
    try:
        # why: O_NONBLOCK opens a FIFO without a writer at once, so the regular-file check refuses it
        handle = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb")
    except OSError as error:
        why = "is a link, which is never followed" if error.errno == errno.ELOOP else f"can't be read ({error})"
        reason = f"{path} {why}; {LEAVE_OUT}"
        raise RecordsError(reason) from None
    with handle:
        status = os.fstat(handle.fileno())
        regular = stat.S_ISREG(status.st_mode)
        if regular and status.st_size < min_bytes:
            return None
        block = handle.read(READ_BYTES) if regular else b""
        if (why := _refusal(status, block)) is not None:
            reason = f"{path} {why}; {LEAVE_OUT}"
            raise RecordsError(reason)
        digest, size = hashlib.sha256(), 0
        while block:
            digest.update(block)
            size += len(block)
            block = handle.read(READ_BYTES)
    return Record(path=path, key=key, size_bytes=size, sha256=digest.hexdigest())


def _refusal(status: os.stat_result, first: bytes) -> str | None:
    """Why an open chosen file isn't put, from its status and its first bytes: it isn't a regular file, it holds more
    than one PUT takes, or it begins with a private key's PEM header; None when none holds."""
    if not stat.S_ISREG(status.st_mode):
        return f"is not a regular file (it is {stat.filemode(status.st_mode)})"
    if status.st_size > SINGLE_PUT_BYTES:
        return f"holds {status.st_size} bytes, past one PUT's {SINGLE_PUT_BYTES}"
    if PRIVATE_KEY.match(first):
        return "begins with a private key, which no record holds"
    return None


def put_records(records: Sequence[Record], store: Store, credential: Credential, *, workers: int) -> list[Outcome]:
    """Each record into `store` under its key (`_place`), `workers` at once, through a HEAD and a create-only PUT link
    for each, signed with `credential` for LINK_LIFE_S; each outcome in `records`' order. The uploads end by the links'
    expiry and TIMEOUT_S more, the client stopped then (`client_until`). On an interrupt, the uploads not started are
    cancelled and the client is stopped before the call waits for the running ones, so it ends at once."""
    wanted = [
        want
        for record in records
        for want in (
            Wanted(method=Method.HEAD, key=record.key, headers=checksum_mode_headers()),
            Wanted(method=Method.PUT, key=record.key, headers=checksum_headers(record.sha256) | {CREATE_ONLY: "*"}),
        )
    ]
    signed = sign_links(store, credential, wanted, now=datetime.now(UTC), expires_s=LINK_LIFE_S)
    links = Links(by_object={(link.method, link.key, query_of(link.query)): link for link in signed.links})
    with (
        client_until(time.monotonic() + LINK_LIFE_S + TIMEOUT_S) as client,
        ThreadPoolExecutor(max_workers=workers, thread_name_prefix="r2-put") as pool,
    ):
        return _placed(pool, partial(_place, links=links, client=client), records, client)


def _placed(
    pool: ThreadPoolExecutor, place: Callable[[Record], Outcome], records: Sequence[Record], client: Client
) -> list[Outcome]:
    """Each record's outcome from `pool`; on any early exit, an interrupt among them, the uploads not started are
    cancelled and the client is stopped, so the pool's wait for its running uploads ends at once."""
    finished = False
    try:
        outcomes = list(pool.map(place, records))
        finished = True
    finally:
        if not finished:
            pool.shutdown(wait=False, cancel_futures=True)
            client.abort()
    return outcomes


def _place(record: Record, *, links: Links, client: Client) -> Outcome:
    """The record's object in the store: a HEAD that finds it with the file's SHA-256 and size leaves it, one that
    finds another fails it and sends nothing, and one that finds none sends it through the create-only PUT and confirms
    it with a second HEAD, which keeps it when another put the same bytes there first. A store's refusal or failure
    and a file that can't be read fail it with the error, which never holds a link's URL."""
    started = time.monotonic()
    state, detail = State.FAILED, ""
    try:  # boundary: the store through the links; a refusal or a failure names the object, never a link's URL
        head = links.link(Method.HEAD, record.key)
        found = client.head(head)
        if found is None:
            stored = client.put(links.link(Method.PUT, record.key), record.path, record.size_bytes)
            found = client.head(head)
            state = (State.UPLOADED if stored else State.KEPT) if _holds(found, record) else State.FAILED
        else:
            state = State.KEPT if _holds(found, record) else State.FAILED
        if state is State.FAILED:
            detail = f"the store holds {_described(found, record)}, and the file is {record.size_bytes} bytes"
    except (TransferError, LinkError, OSError) as error:
        detail = str(error)
    return Outcome(record=record, state=state, detail=detail, seconds=time.monotonic() - started)


def _holds(found: Stored | None, record: Record) -> bool:
    """Whether the store's object is the record's file: its size and SHA-256 the file's."""
    if found is None or found.size_bytes != record.size_bytes or found.sha256 is None:
        return False
    return hmac.compare_digest(found.sha256, record.sha256)


def _described(found: Stored | None, record: Record) -> str:
    """What the store holds under a record's key: no object, or its size and whether the SHA-256 it recorded is the
    file's. The store's own SHA-256 is never shown, since a store answering with a link's signature in its place would
    have the signature printed."""
    if found is None:
        return "no object"
    if found.sha256 is None:
        return f"{found.size_bytes} bytes with no SHA-256 recorded"
    same = hmac.compare_digest(found.sha256, record.sha256)
    return f"{found.size_bytes} bytes with {'its' if same else 'another'} SHA-256"


def list_records(records_dir: Path, store: Store, records: Sequence[Record]) -> None:
    """Add each record to the run's two lists in `records_dir` by its key in the bucket, the store's prefix and its
    own: `R2.txt`, begun with a line naming the bucket and how each object was checked, and `SHA256SUMS`."""
    header = (
        f"Large records kept in R2 (bucket {store.bucket}, endpoint {store.endpoint}), not here. Each was put by "
        "tools/r2-put with its SHA-256, so the store refused other bytes, and read back at the size and SHA-256 "
        f"listed. Each line gives the key, the size and the SHA-256; {SUMS} beside it lists the same objects by key "
        "for sha256sum -c."
    )
    keyed = [(f"{store.prefix}{record.key}", record) for record in records]
    _added(records_dir / LISTED, [f"{key}  {r.size_bytes} B  SHA-256 {r.sha256}" for key, r in keyed], [header, ""])
    _added(records_dir / SUMS, [f"{r.sha256}  {key}" for key, r in keyed], [])


def _added(path: Path, lines: Sequence[str], first: Sequence[str]) -> None:
    """`path` with each of `lines` it doesn't hold yet added at its end, in order, and `first` before them when the
    file is new. The whole text goes into a new file beside it, which takes its name in one rename, so a stop part way
    leaves the list as it was."""
    held = path.read_text(encoding="utf-8").splitlines() if path.exists() else list(first)
    new = [line for line in lines if line not in set(held)]
    if path.exists() and not new:
        return
    fd, staged = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o644)
            handle.write("\n".join([*held, *new]) + "\n")
        os.replace(staged, path)
    finally:
        Path(staged).unlink(missing_ok=True)


def report(outcomes: Sequence[Outcome], records_dir: Path, seconds: float) -> int:
    """Print each outcome and the totals, and return the command's exit status."""
    for outcome in outcomes:
        key, size = outcome.record.key, outcome.record.size_bytes
        if outcome.state is State.UPLOADED:
            say(f"{key}: uploaded, {size} bytes in {outcome.seconds:.1f} s")
        elif outcome.state is State.KEPT:
            say(f"{key}: kept, already stored with its SHA-256, {size} bytes")
        else:
            say(f"{key}: failed: {outcome.detail}")
    sent = sum(o.record.size_bytes for o in outcomes if o.state is State.UPLOADED)
    failed = [o.record.key for o in outcomes if o.state is State.FAILED]
    placed = len(outcomes) - len(failed)
    say(f"uploaded {sent} bytes in {seconds:.0f} s; {placed} objects in place, listed in {records_dir / LISTED}")
    if not failed:
        return EXIT_PUT
    named, count = ", ".join(failed), f"{len(failed)} of {len(outcomes)}"
    say(f"failed: {count} files are not in place ({named}); run the same command again once the cause is fixed")
    return EXIT_FAILED


def run_prefix(text: str) -> str:
    """The PREFIX value, path segments each ending in /."""
    if _PREFIX.fullmatch(text) is None:
        message = f"{text!r} is not path segments of letters, digits and . _ -, each ending in /"
        raise argparse.ArgumentTypeError(message)
    return text


def byte_count(text: str) -> int:
    """The `--min-bytes` value, a whole number of bytes."""
    if not (text.isascii() and text.isdigit()):
        message = f"{text!r} is not a whole number of bytes"
        raise argparse.ArgumentTypeError(message)
    return int(text)


def worker_count(text: str) -> int:
    """The `--workers` value, a whole number of uploads at once from 1 to MAX_WORKERS."""
    if not (text.isascii() and text.isdigit()) or not 1 <= int(text) <= MAX_WORKERS:
        message = f"{text!r} is not a whole number of uploads at once from 1 to {MAX_WORKERS}"
        raise argparse.ArgumentTypeError(message)
    return int(text)


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line of `tools/r2-put`."""
    parser = argparse.ArgumentParser(
        prog="tools/r2-put", description="Put a run's large records into the records store and list each by key."
    )
    parser.add_argument("folder", type=Path, help="the folder whose files go up, each keyed by its path there")
    parser.add_argument("prefix", type=run_prefix, help="the run's key prefix, such as flash-2026-11-20/")
    parser.add_argument(
        "--records", type=Path, required=True, help=f"the run's records folder, for {LISTED} and {SUMS}"
    )
    parser.add_argument("--match", action="append", help="a pattern over a file's path in FOLDER, * crossing folders")
    parser.add_argument("--min-bytes", type=byte_count, default=0, help="the fewest bytes a file holds to go up")
    parser.add_argument("--workers", type=worker_count, default=WORKERS, help=f"uploads at once, {WORKERS} by default")
    return parser.parse_args(argv)


def _check_folders(folder: Path, records_dir: Path) -> None:
    """Refuse a FOLDER, or a records folder, that isn't a folder."""
    for place, name, action in (
        (folder, "FOLDER", "name the folder the run's records came home to"),
        (records_dir, "--records", "make the run's records folder, or name it"),
    ):
        if not place.is_dir():
            reason = f"{name} {place} is not a folder; {action}"
            raise RecordsError(reason)


def main(argv: Sequence[str]) -> int:
    """Put the chosen files of a run's folder into the records store and list each one in place."""
    args = parse_arguments(argv)
    folder, records_dir = args.folder.resolve(), args.records.resolve()
    # boundary: a store or key the environment lacks, a folder that isn't one and a chosen file this won't put are
    # refused by name, never by a key's value, before any request
    try:
        store = store_from(os.environ, variables=RECORDS_STORE)
        credential = credential_from(os.environ, variables=RECORDS_STORE)
        _check_folders(folder, records_dir)
        records = chosen(folder, args.prefix, args.match or ["*"], min_bytes=args.min_bytes)
    except (LinkError, RecordsError) as error:
        say(f"refused: {error}")
        return EXIT_REFUSED
    total = sum(record.size_bytes for record in records)
    say(f"putting {len(records)} files, {total} bytes, under {store.prefix}{args.prefix} in the bucket {store.bucket}")
    started = time.monotonic()
    outcomes = put_records(records, store, credential, workers=args.workers)
    try:  # boundary: a list the disk refuses fails the command; the objects stay in the store for a rerun to list
        list_records(records_dir, store, [o.record for o in outcomes if o.state is not State.FAILED])
    except OSError as error:
        say(f"failed: the lists in {records_dir} weren't written ({error}); run the same command again to list them")
        return EXIT_FAILED
    return report(outcomes, records_dir, time.monotonic() - started)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
