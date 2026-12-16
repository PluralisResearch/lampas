"""The publisher, `tools/publish-checkpoint`: a model's pinned checkpoint, fetched into a folder, into the weights
store through signed links, its files first and its manifest last, each under the key the node's stage fetch reads
below the store's root (`weights_manifest.file_key`, `manifest_key`). The store's place, its bucket and prefix
(`pluralis.testing.links`), is that root only when its public URL is the one a fetch's `--store` names.

Usage, from the repository root:

    tools/publish-checkpoint manifest MODEL_ID FOLDER OUT
    tools/publish-checkpoint parts MODEL_ID FOLDER PLAN [--part-mib N] [--workers N]
    tools/publish-checkpoint sign MODEL_ID MANIFEST LINKS --expires-s S [--parts PLAN]
    tools/publish-checkpoint put MODEL_ID FOLDER MANIFEST LINKS [--parts PLAN] [--workers N]
    tools/publish-checkpoint repackage MODEL_ID UPSTREAM OUT [--check]

`repackage` runs on the box for a model with a repackaged variant (`pluralis.testing.repackage`): it writes the variant
into OUT from the pinned upstream files in UPSTREAM, or with `--check` compares OUT with them. `manifest` runs on the
box once `tools/fetch-checkpoint` has filled FOLDER: it writes the canonical bytes of the checkpoint's weights manifest
(`pluralis.testing.weights_manifest`) to OUT, a new file, and prints the manifest's SHA-256 and key. `sign` runs on the
operator's machine, with the store's place and its write key in its environment (`pluralis.testing.links`): it checks
MANIFEST against the engine's pins and writes LINKS, a new file of mode 0600, holding a HEAD and a PUT link for each
pinned file and for the manifest, each PUT with its object's SHA-256 and `if-none-match: *` signed in, all valid
`--expires-s` seconds. The pins, never the manifest, give each file's key and checksum. A file past one PUT goes up as
a multipart upload (`pluralis.testing.multipart`, which says what that trusts the box with): `parts` runs on the box
and writes PLAN, each such file's part size and each part's MD5 from one read that checks the file's SHA-256 against
its pin; `sign --parts PLAN` checks the plan against the pins, starts from the operator's machine one upload for each
such file whose key holds no object yet, and signs each part's PUT with its MD5 and the create-only POST that completes
the upload; and `put --parts PLAN` sends the parts, completes the upload, and takes the object for its pin only at the
pinned size and the ETag its parts' MD5s give. `sign` and `put` refuse, before any request, a checkpoint with a file
past one PUT that PLAN does not cover, and a PLAN that takes a file one PUT holds. `put` runs on the box, which holds
only LINKS: for each file of the manifest, `--workers` at once, a HEAD finds the file stored with the pinned SHA-256
and size and leaves it, or finds none, and the file goes up in one PUT, which the store refuses unless the bytes it
received have the pinned SHA-256, and a second HEAD confirms it. The manifest goes up the same way, and only once every
file's HEAD matched, so a manifest only ever names files in place and checked, a multipart file by the ETag of the
box's plan. An object found stored with another digest or size is never written over: the command names it and sends
nothing for it. Every PUT is create-only, so two publishers that both found a key empty never replace each other's
object: the store takes one PUT and answers the other 412, evaluating the condition atomically as R2's PutObject does
(developers.cloudflare.com/r2/api/s3/api/), and the second HEAD of the one refused finds the object there, kept when it
is the pinned one and named when it is another manifest. A failed file is not retried: a second `put` of the same
folder sends only what is not yet in place, since it leaves every file it finds stored with its pinned digest. `put`
ends by its links' expiry and TIMEOUT_S more, and at once on an interrupt, but for at most one name lookup and one
connect attempt in flight then (`publish`), naming every file not in place by then.

No line the commands print, and no error they report, holds a link's URL, a key or a secret (`pluralis.testing.links`
and `pluralis.testing.transfers` keep them out), or a SHA-256 the store answered, which a store could make a link's
signature. Exit statuses: 0 when every file and the manifest are in place and checked, or `sign` wrote LINKS; 1 when a
file was refused, failed or found stored with another digest, each named, or `sign` failed after its first request,
naming each file whose upload it started; and 2 when the command refused before any request.
"""

import argparse
import hashlib
import hmac
import os
import stat
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Final

from pluralis.engine.plugins.checkpoint import Checkpoint, CheckpointError, PinnedFile
from pluralis.engine.plugins.safetensors import FormatError
from pluralis.testing import multipart, repackage
from pluralis.testing.fetch import PINNED, worker_count
from pluralis.testing.links import (
    Credential,
    LinkError,
    Links,
    LinksFile,
    Method,
    Store,
    Wanted,
    check_life,
    checksum_headers,
    credential_from,
    read_links,
    sign_links,
    store_from,
    write_links,
)
from pluralis.testing.multipart import PartsError, PartsFile, PlannedFile
from pluralis.testing.transfers import SINGLE_PUT_BYTES, TIMEOUT_S, Client, Stored, TransferError, client_until
from pluralis.testing.variants import VARIANTS, variant_of
from pluralis.testing.weights_manifest import (
    HASH_WORKERS,
    MAX_MANIFEST_BYTES,
    ManifestError,
    ManifestFault,
    encode_manifest,
    file_key,
    licence_of,
    manifest_for,
    manifest_key,
    pinned_manifest,
)

# why: 32 transfers at once, the fetch's setting in the pilot that compares the store with the Hub
WORKERS: Final = 32
EXIT_PUBLISHED, EXIT_FAILED, EXIT_REFUSED = 0, 1, 2
# why: a PUT that signs this header in is create-only, so the store never replaces an object for it, and a box that
# holds the link cannot drop the header, since its signature covers it
CREATE_ONLY: Final = "if-none-match"


class State(StrEnum):
    """How a file of the manifest, or the manifest, ended a publish."""

    KEPT = "kept"
    UPLOADED = "uploaded"
    FAILED = "failed"


@dataclass(frozen=True, slots=True, kw_only=True)
class Outcome:
    """A file's end in a publish: its name, size, state, why when it failed, and the seconds its HEADs and upload
    took."""

    name: str
    size_bytes: int
    state: State
    detail: str
    seconds: float


def say(message: str) -> None:
    """One line for the operator, with the time."""
    print(f"{datetime.now(UTC).isoformat(timespec='seconds')} {message}", flush=True)


def publish_links(  # noqa: PLR0913  # why: the signing's inputs and the multipart uploads' plan and ids
    checkpoint: Checkpoint,
    manifest: bytes,
    store: Store,
    credential: Credential,
    *,
    now: datetime,
    expires_s: int,
    planned: Mapping[str, PlannedFile] | None = None,
    uploads: Mapping[str, str] | None = None,
) -> LinksFile:
    """The links a box needs to publish `checkpoint` with `manifest`, its manifest's canonical bytes, once they match
    the checkpoint's pins: a HEAD for each pinned file, its key and checksum from the pin, and a create-only PUT of its
    SHA-256, or for a file `planned` names, by name, the links of its multipart upload under the id `uploads` gives
    its name (`multipart.upload_links`), and none when `uploads` gives none, as for a file the store already held;
    then the same HEAD and PUT for the manifest, each link signed with `credential` for `store`."""
    pinned_manifest(manifest, checkpoint)
    planned, uploads = planned or {}, uploads or {}
    wanted: list[Wanted] = []
    objects = [
        (pinned.name, file_key(checkpoint.repo, checkpoint.revision, pinned.name), pinned.sha256)
        for pinned in (checkpoint.index, *checkpoint.shards)
    ]
    objects.append(("", manifest_key(checkpoint.repo, checkpoint.revision), hashlib.sha256(manifest).hexdigest()))
    for name, key, sha256 in objects:
        wanted.append(multipart.head_link(key))
        if name not in planned:
            wanted.append(Wanted(method=Method.PUT, key=key, headers=checksum_headers(sha256) | {CREATE_ONLY: "*"}))
        elif name in uploads:
            wanted += multipart.upload_links(key, planned[name], uploads[name])
    return sign_links(store, credential, wanted, now=now, expires_s=expires_s)


def links_deadline(links: Links) -> float:
    """The monotonic time a publish through `links` ends by: when its first link expires, after which the store
    refuses any request it starts, and TIMEOUT_S more for a request in flight then. The plan signs the links for the
    copy's whole duration, so this bounds the copy without a setting of its own."""
    expires_at = min((link.expires_at for link in links.by_object.values()), default=0)
    return time.monotonic() + max(0.0, expires_at - time.time()) + TIMEOUT_S


def publish(
    checkpoint: Checkpoint,
    folder: Path,
    manifest: bytes,
    links: Links,
    *,
    workers: int = WORKERS,
    ends: float | None = None,
    parts: PartsFile | None = None,
) -> list[Outcome]:
    """Each pinned file of `checkpoint` from `folder` into the store under its key, `workers` at once, a file `parts`
    plans going up in its parts (`multipart.send_parts`), then `manifest`, the manifest's canonical bytes, under its
    key, only once every file is in place with its pinned digest and size; each file's outcome in the table's order,
    and the manifest's last when it was tried. The publish ends by `ends`, a time of the monotonic clock, by default
    its links' deadline (`links_deadline`): the client then stops (`client_until`), so a request the store never
    answers fails, as does every later one, and a file not in place by then is named failed. On an interrupt, the
    uploads not yet started are cancelled and the client stops before the call waits for the running ones, so it ends
    at once. Neither end waits on anything but at most one name lookup, which only the OS resolver's own timeout
    bounds, and one connect attempt, whose timeout is capped at the time left before `ends`, so an attempt still in
    flight at `ends` ends by it: a stop reaches neither (`Client.abort`)."""
    pinned_manifest(manifest, checkpoint)
    with client_until(links_deadline(links) if ends is None else ends) as client:
        planned = {} if parts is None else {file.name: file for file in parts.files}
        part_bytes = 0 if parts is None else parts.part_bytes
        place = partial(
            _place_file,
            checkpoint=checkpoint,
            folder=folder,
            links=links,
            client=client,
            planned=planned,
            part_bytes=part_bytes,
        )
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="publish") as pool:
            outcomes = _placed(pool, place, (checkpoint.index, *checkpoint.shards), client)
        if any(outcome.state is State.FAILED for outcome in outcomes):
            return outcomes
        key = manifest_key(checkpoint.repo, checkpoint.revision)
        stored = PinnedFile(name=key, size_bytes=len(manifest), sha256=hashlib.sha256(manifest).hexdigest())
        send = partial(client.put_bytes, links.link(Method.PUT, key), manifest)
        return [*outcomes, _place(stored, key, links, client, send)]


def _placed(
    pool: ThreadPoolExecutor, place: Callable[[PinnedFile], Outcome], files: Sequence[PinnedFile], client: Client
) -> list[Outcome]:
    """Each file's outcome from `pool`. On any early exit, an interrupt among them, the uploads not yet started are
    cancelled and the client is stopped, so the pool's wait for its running uploads ends at once, but for a name lookup
    or a connect attempt in flight, which a stop does not reach (`publish`)."""
    finished = False
    try:
        outcomes = list(pool.map(place, files))
        finished = True
    finally:
        if not finished:
            pool.shutdown(wait=False, cancel_futures=True)
            client.abort()
    return outcomes


def _place_file(
    pinned: PinnedFile,
    *,
    checkpoint: Checkpoint,
    folder: Path,
    links: Links,
    client: Client,
    planned: Mapping[str, PlannedFile],
    part_bytes: int,
) -> Outcome:
    """One pinned file of `checkpoint` under its key: left when stored with its pinned digest and size, or for a file
    `planned` names, its pinned size and the ETag its parts give (`multipart.multipart_etag`); sent and confirmed when
    not. A planned file that fails while the links hold its upload's completion is named with that upload open, as
    any parts sent stay in the store until a rerun completes the upload or a lifecycle rule on the bucket aborts it."""
    key, file = file_key(checkpoint.repo, checkpoint.revision, pinned.name), planned.get(pinned.name)
    if file is not None:
        send = partial(multipart.send_parts, file, folder / pinned.name, key, part_bytes, links=links, client=client)
        outcome = _place(pinned, key, links, client, send, etag=multipart.multipart_etag(file.md5s))
        if outcome.state is State.FAILED and links.matching(Method.POST, key):
            detail = f"{outcome.detail}; its upload stays open with any parts sent, for a rerun through these links"
            return replace(outcome, detail=detail)
        return outcome
    if pinned.size_bytes > SINGLE_PUT_BYTES:
        detail = (
            f"{pinned.size_bytes} bytes are past one PUT's {SINGLE_PUT_BYTES}; pass its multipart plan with --parts"
        )
        return Outcome(name=pinned.name, size_bytes=pinned.size_bytes, state=State.FAILED, detail=detail, seconds=0.0)
    send = partial(_put_file, links, key, folder / pinned.name, pinned.size_bytes, client=client)
    return _place(pinned, key, links, client, send)


def _put_file(links: Links, key: str, path: Path, size_bytes: int, *, client: Client) -> bool:
    """The file at `path` sent through the key's create-only PUT link."""
    return client.put(links.link(Method.PUT, key), path, size_bytes)


def _place(
    pinned: PinnedFile, key: str, links: Links, client: Client, send: Callable[[], bool], *, etag: str | None = None
) -> Outcome:
    """The object `key`, whose bytes are `pinned`'s, in the store: a HEAD that finds it with the pinned digest and
    size, or with the pinned size and `etag` when one is given, as for a multipart object, of which the store keeps no
    SHA-256, leaves it; one that finds another fails it and nothing is sent; and one that finds none sends it with
    `send`, a create-only PUT or a multipart upload, and confirms it with a second HEAD, which keeps the object when
    another publisher put the pinned bytes there first and fails it, naming the size it found and no digest the store
    answered, when that publisher put others. A store's refusal or failure, a link the file lacks and a local file that
    cannot be read each fail the object with the error, which never holds a link's URL."""
    started = time.monotonic()
    state, detail = State.FAILED, ""
    try:  # boundary: the store through the links; a refusal, a failure or a missing link names the object
        found = client.head(links.link(Method.HEAD, key))
        if found is None:
            stored = send()
            found = client.head(links.link(Method.HEAD, key))
            state = (State.UPLOADED if stored else State.KEPT) if _holds(found, pinned, etag) else State.FAILED
        else:
            state = State.KEPT if _holds(found, pinned, etag) else State.FAILED
        if state is State.FAILED:
            held = _described(found, pinned, etag)
            detail = f"the store holds {held}, and the pin is {pinned.size_bytes} bytes {pinned.sha256}"
    except (TransferError, LinkError, OSError) as error:
        detail = str(error)
    seconds = time.monotonic() - started
    return Outcome(name=pinned.name, size_bytes=pinned.size_bytes, state=state, detail=detail, seconds=seconds)


def _holds(found: Stored | None, pinned: PinnedFile, etag: str | None) -> bool:
    """Whether the store's object is the pinned file: its size and SHA-256 the pin's, or with `etag`, its size the
    pin's and its ETag `etag`."""
    if found is None or found.size_bytes != pinned.size_bytes:
        return False
    if etag is None:
        return found.sha256 is not None and hmac.compare_digest(found.sha256, pinned.sha256)
    return found.etag is not None and hmac.compare_digest(found.etag, etag)


def _described(found: Stored | None, pinned: PinnedFile, etag: str | None = None) -> str:
    """What the store holds under a key, against the pin: no object, or its size and whether the SHA-256 the store
    recorded is the pin's, or with `etag`, whether its ETag is `etag`, another or none the client could read. The
    store's own SHA-256 and ETag are never shown: a store answering with a link's signature in their place would have
    the signature printed."""
    if found is None:
        return "no object"
    if etag is not None:
        if found.etag is None:
            return f"{found.size_bytes} bytes with no ETag to read"
        same = hmac.compare_digest(found.etag, etag)
        return f"{found.size_bytes} bytes with {'the planned multipart' if same else 'another'} ETag"
    if found.sha256 is None:
        return f"{found.size_bytes} bytes with no SHA-256 recorded"
    pinned_digest = hmac.compare_digest(found.sha256, pinned.sha256)
    return f"{found.size_bytes} bytes with {'the pinned' if pinned_digest else 'another'} SHA-256"


def report(outcomes: Sequence[Outcome], seconds: float, *, manifest: str) -> int:
    """Print each outcome and the totals, and return the command's exit status. `manifest` is the manifest's key; its
    outcome is among `outcomes` only once every file was in place, so a failed manifest is named not confirmed in
    place, never kept back, since a PUT the store took and a confirming HEAD that failed leave it stored."""
    for outcome in outcomes:
        rate = outcome.size_bytes / outcome.seconds / 1e6 if outcome.seconds > 0 else 0.0
        timing = f" in {outcome.seconds:.1f} s, {rate:.0f} MB/s" if outcome.state is State.UPLOADED else ""
        failure = f": {outcome.detail}" if outcome.state is State.FAILED else ""
        say(f"{outcome.name}: {outcome.state.value}, {outcome.size_bytes} bytes{timing}{failure}")
    sent = sum(outcome.size_bytes for outcome in outcomes if outcome.state is State.UPLOADED)
    failed = [outcome.name for outcome in outcomes if outcome.state is State.FAILED]
    say(f"uploaded {sent} bytes in {seconds:.0f} s, {sent / max(seconds, 1e-9) / 1e6:.0f} MB/s over the whole publish")
    if not failed:
        return EXIT_PUBLISHED
    if manifest in failed:
        say(f"every file is in place, and the manifest is not confirmed in place: {manifest}")
    else:
        say(f"{len(failed)} files are not confirmed in place, so the manifest did not go up: {', '.join(failed)}")
    return EXIT_FAILED


def read_manifest(path: Path) -> bytes:
    """The bytes of the manifest file at `path`, read no further than MAX_MANIFEST_BYTES and one more; a file past the
    bound is refused before the rest of it is read, so a shard named as the manifest by mistake costs no memory, and a
    path that is not a regular file, a FIFO among them, is refused at once, not waited on."""
    # why: O_NONBLOCK opens a FIFO without a writer at once, so the regular-file check refuses it
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ManifestError(ManifestFault.INVALID, f"{path} is not a regular file")
        data = handle.read(MAX_MANIFEST_BYTES + 1)
    if len(data) > MAX_MANIFEST_BYTES:
        raise ManifestError(ManifestFault.INVALID, f"{path} is past the bound of {MAX_MANIFEST_BYTES} bytes")
    return data


def run_manifest(checkpoint: Checkpoint, folder: Path, out: Path) -> int:
    """The `manifest` command for `checkpoint`: OUT made with the manifest's bytes whole, or a refusal and no OUT."""
    # boundary: a folder whose file is not its pin, an index missing or not the pinned one, an unknown licence, a
    # variant no entry writes, an existing OUT and a disk that refuses OUT's bytes are refused by name
    try:
        variant = variant_of(checkpoint)
        layers_of = None if variant is None else partial(repackage.model_layers, variant)
        data = encode_manifest(manifest_for(checkpoint, folder, licence=licence_of(checkpoint), layers_of=layers_of))
        _created(out, data)
    except (ManifestError, CheckpointError, FormatError, repackage.RepackageError, OSError) as error:
        say(f"refused: {error}")
        return EXIT_REFUSED
    key = manifest_key(checkpoint.repo, checkpoint.revision)
    say(f"{out}: the manifest of {checkpoint.repo} at {checkpoint.revision}, {len(data)} bytes")
    say(f"its SHA-256 is {hashlib.sha256(data).hexdigest()} and its key {key}")
    return EXIT_PUBLISHED


def _created(path: Path, data: bytes) -> None:
    """`path` made, mode 0644, with `data` whole, or not made: the bytes go into a new file beside it, which takes the
    name through one hard link once written and closed, and is removed either way. A write the disk refuses leaves
    nothing, a stop part way leaves at most that file under a name of its own, never a short file under `path`, and a
    file already under `path` is never replaced (FileExistsError)."""
    fd, staged = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            os.fchmod(handle.fileno(), 0o644)
            handle.write(data)
        os.link(staged, path)
    finally:
        os.unlink(staged)


def run_parts(checkpoint: Checkpoint, folder: Path, out: Path, *, part_bytes: int, workers: int) -> int:
    """The `parts` command for `checkpoint`: OUT made with the plan of every pinned file past one PUT, or a refusal and
    no OUT."""
    try:  # boundary: a file that is not its pin, an unreadable file and an existing OUT are refused by name
        plan = multipart.plan_parts(checkpoint, folder, part_bytes=part_bytes, workers=workers)
        multipart.write_parts(out, plan)
    except (PartsError, OSError) as error:
        say(f"refused: {error}")
        return EXIT_REFUSED
    count = sum(len(file.md5s) for file in plan.files)
    say(f"{out}: {len(plan.files)} files past one PUT, {count} parts of {part_bytes} bytes, read against their pins")
    return EXIT_PUBLISHED


def run_sign(
    checkpoint: Checkpoint,
    manifest: Path,
    links: Path,
    *,
    environ: Mapping[str, str],
    expires_s: int,
    parts: Path | None = None,
    over_bytes: int = SINGLE_PUT_BYTES,
) -> int:
    """The `sign` command for `checkpoint`: LINKS made with the publisher's links once each file PARTS plans has an
    upload started from this machine or an object already under its key (`multipart.start_upload`), a refusal before
    any request, or after one a failure naming each file whose upload was started. A file past `over_bytes`, one
    PUT's limit, goes up in parts."""
    # boundary: a manifest that is not the pinned checkpoint's, a plan that is not its pins', a store or key the
    # environment lacks, a link's life out of range and an existing LINKS are refused by name, never by a key's value,
    # and a HEAD or start the store refuses, or a LINKS the disk refuses, after a request fails by name
    if links.exists():
        say(f"refused: {links} exists, and a links file is never written over; name a new file")
        return EXIT_REFUSED
    uploads: dict[str, str] = {}
    requested = False
    try:
        store, credential = store_from(environ), credential_from(environ)
        check_life(expires_s)
        data = read_manifest(manifest)
        pinned_manifest(data, checkpoint)
        plan = None if parts is None else multipart.read_parts(parts)
        planned = multipart.checked_parts(plan, checkpoint, over_bytes=over_bytes)
        requested = bool(planned)
        with client_until(time.monotonic() + multipart.START_LIFE_S + TIMEOUT_S) as client:
            for name in planned:
                key = file_key(checkpoint.repo, checkpoint.revision, name)
                upload_id = multipart.start_upload(store, credential, key, now=datetime.now(UTC), client=client)
                if upload_id is not None:
                    uploads[name] = upload_id
        signed = publish_links(
            checkpoint,
            data,
            store,
            credential,
            now=datetime.now(UTC),
            expires_s=expires_s,
            planned=planned,
            uploads=uploads,
        )
        write_links(links, signed)
    except (ManifestError, LinkError, PartsError, TransferError, OSError) as error:
        if not requested:
            say(f"refused: {error}")
            return EXIT_REFUSED
        started = "no upload was started"
        if uploads:
            started = f"uploads were started for {', '.join(uploads)}, which hold no parts"
        say(f"failed: {error}; {started}; sign again once the cause is fixed")
        return EXIT_FAILED
    ends = datetime.fromtimestamp(signed.links[0].expires_at, UTC).isoformat(timespec="seconds")
    say(f"{links}: {len(signed.links)} links for {len(checkpoint.shards) + 2} objects, valid until {ends}")
    if planned:
        held = len(planned) - len(uploads)
        say(
            f"{len(uploads)} multipart uploads started and {held} files past one PUT found in the store; each upload "
            "stays open until `put` completes it or a lifecycle rule on the bucket aborts it"
        )
    return EXIT_PUBLISHED


def run_put(
    checkpoint: Checkpoint,
    folder: Path,
    manifest: Path,
    links: Path,
    *,
    workers: int,
    parts: Path | None = None,
    over_bytes: int = SINGLE_PUT_BYTES,
) -> int:
    """The `put` command for `checkpoint`: every file and then the manifest in place, or the files that are not. A
    file past `over_bytes`, one PUT's limit, goes up in parts."""
    # boundary: an unreadable or exposed links file, a manifest that is not the pinned one and a plan that is not its
    # pins' are refused
    try:
        held, data = read_links(links), read_manifest(manifest)
        pinned_manifest(data, checkpoint)
        plan = None if parts is None else multipart.read_parts(parts)
        multipart.checked_parts(plan, checkpoint, over_bytes=over_bytes)
    except (ManifestError, LinkError, PartsError, OSError) as error:
        say(f"refused: {error}")
        return EXIT_REFUSED
    files = len(checkpoint.shards) + 1
    say(f"publishing {files} files of {checkpoint.repo} at {checkpoint.revision}, then its manifest")
    left_s = links_deadline(held) - time.monotonic()
    say(f"the publish ends {left_s:.0f} s from now, as its links expire, but for a name lookup in flight then")
    started = time.monotonic()
    outcomes = publish(checkpoint, folder, data, held, workers=workers, parts=plan)
    return report(outcomes, time.monotonic() - started, manifest=manifest_key(checkpoint.repo, checkpoint.revision))


def expiry(text: str) -> int:
    """The `--expires-s` value, whole seconds."""
    if not (text.isascii() and text.isdigit()):
        message = f"{text!r} is not a whole number of seconds"
        raise argparse.ArgumentTypeError(message)
    return int(text)


def part_mib(text: str) -> int:
    """The `--part-mib` value, whole MiB from R2's 5 MiB floor to its 5 GiB ceiling on a part, in bytes."""
    low, high = multipart.MIN_PART_BYTES // 2**20, multipart.MAX_PART_BYTES // 2**20
    if not (text.isascii() and text.isdigit()) or not low <= int(text) <= high:
        message = f"{text!r} is not a whole number of MiB from {low} to {high}"
        raise argparse.ArgumentTypeError(message)
    return int(text) * 2**20


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line of the publisher."""
    parser = argparse.ArgumentParser(
        prog="tools/publish-checkpoint", description="Publish a model's pinned checkpoint into the weights store."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    built = commands.add_parser("manifest", help="write the manifest of a fetched folder, on the box")
    planned = commands.add_parser("parts", help="write the multipart plan of the files past one PUT, on the box")
    signed = commands.add_parser("sign", help="sign the publisher's links, on the operator's machine")
    put = commands.add_parser("put", help="publish the folder's files, then the manifest, on the box")
    repackaged = commands.add_parser("repackage", help="write a model's variant from its upstream files, on the box")
    repackaged.add_argument("model", help=f"a model with a variant: {', '.join(sorted(VARIANTS))}")
    repackaged.add_argument("upstream", type=Path, help="the folder holding the variant's pinned upstream files")
    repackaged.add_argument("out", type=Path, help="the empty folder to write the variant into")
    repackaged.add_argument("--check", action="store_true", help="write nothing; compare OUT with the variant")
    for command in (built, planned, signed, put):
        command.add_argument("model", help=f"a model whose checkpoint the engine pins: {', '.join(sorted(PINNED))}")
    built.add_argument("folder", type=Path, help="the folder tools/fetch-checkpoint filled")
    built.add_argument("out", type=Path, help="the manifest file to make")
    planned.add_argument("folder", type=Path, help="the folder tools/fetch-checkpoint filled")
    planned.add_argument("out", type=Path, help="the plan file to make")
    default_mib = multipart.DEFAULT_PART_BYTES // 2**20
    planned.add_argument(
        "--part-mib",
        type=part_mib,
        default=multipart.DEFAULT_PART_BYTES,
        dest="part_bytes",
        help=f"each part's size, every one but a file's last, {default_mib} MiB by default",
    )
    planned.add_argument(
        "--workers", type=worker_count, default=HASH_WORKERS, help=f"files read at once, {HASH_WORKERS} by default"
    )
    for command in (signed, put):
        command.add_argument("--parts", type=Path, help="the plan `parts` made, for the files past one PUT")
    signed.add_argument("manifest", type=Path, help="the manifest the box made")
    signed.add_argument("links", type=Path, help="the links file to make, mode 0600")
    signed.add_argument("--expires-s", type=expiry, required=True, help="the seconds every link stays valid")
    put.add_argument("folder", type=Path, help="the folder tools/fetch-checkpoint filled")
    put.add_argument("manifest", type=Path, help="the manifest `manifest` made")
    put.add_argument("links", type=Path, help="the links file `sign` made")
    put.add_argument("--workers", type=worker_count, default=WORKERS, help=f"uploads at once, {WORKERS} by default")
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Run one command of the publisher for a model the engine pins; refuse any other model before any request."""
    args = parse_arguments(argv)
    if args.command == "repackage":
        upstream, out = args.upstream.resolve(), args.out.resolve()
        return repackage.run(args.model, upstream, out, checking=args.check, variants=VARIANTS, say=say)
    checkpoint = PINNED.get(args.model)
    if checkpoint is None:
        say(f"refused: {args.model!r} has no pinned checkpoint; the pinned models are {sorted(PINNED)}")
        return EXIT_REFUSED
    if args.command == "manifest":
        return run_manifest(checkpoint, args.folder.resolve(), args.out)
    if args.command == "parts":
        return run_parts(checkpoint, args.folder.resolve(), args.out, part_bytes=args.part_bytes, workers=args.workers)
    if args.command == "sign":
        return run_sign(
            checkpoint, args.manifest, args.links, environ=os.environ, expires_s=args.expires_s, parts=args.parts
        )
    return run_put(
        checkpoint, args.folder.resolve(), args.manifest, args.links, workers=args.workers, parts=args.parts
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
