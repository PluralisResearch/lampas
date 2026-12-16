"""Multipart uploads into the weights store of a checkpoint's files past one PUT, through signed links
(`pluralis.testing.links`), so no reusable key of the store reaches the box that holds the files. The publisher
(`pluralis.testing.publish`) runs them in its own three steps, on the same two machines:

    parts  on the box: read each file the plan takes once, check its size and SHA-256 against the engine's pin, and
           write its part plan, the part size and each part's MD5 (`plan_parts`)
    sign   on the operator's machine, with the store's write key: check the plan against the pins (`checked_parts`),
           start one multipart upload for each file whose key holds no object yet (`start_upload`), and sign each
           part's PUT with its MD5 as `content-md5` and the create-only POST that completes the upload
           (`upload_links`)
    put    on the box: each part in its own PUT, which the store refuses unless the part's bytes have the signed MD5,
           then the POST that completes the upload (`send_parts`), before the publisher's second HEAD confirms it

The plan binds every part to the pin: one read of the file gives its SHA-256, which must be the pinned one, and each
part's MD5 from the same bytes. The store checks each part against its MD5, and a completed multipart object's ETag is
the MD5 of its parts' MD5s and their count (`multipart_etag`, developers.cloudflare.com/r2/objects/multipart-objects/),
which the publisher compares, so an object put together from other parts, or in another order, is never taken for the
pinned file. The store keeps no whole-object SHA-256 of a multipart object, so a fetch checks each file's SHA-256
against its pin, as it checks every file.

The box is trusted with more here than with a single PUT. A single PUT's SHA-256 comes from the pin, where a part's MD5
comes from the box's plan, and the POST that completes an upload signs no body, so the box chooses which of its parts
the object is made of. A box that lied in its plan could have the store make an object of other bytes under a pinned
file's key, which the publisher takes by the plan's ETag, and one that completed an upload from fewer parts than its
plan's would leave an object there that the publisher refuses by its ETag. A fetch refuses either object by its pin,
so what it costs is the file's availability, and the object must be deleted with the store's admin key before a
publish can put the pinned bytes there. `sign` starts no upload for a key that already holds an object, so links
signed after a publish give the box no completion over a file in place, whether or not the store honours the
completion's `if-none-match: *`.

A plan comes from the box, so a refusal of one names the pin's repository and revision, a file by its place in the
plan and counts, never a value the plan holds, and a document the decoder refuses by the place of its fault alone, as
`pluralis.testing.links` names a links file's. R2 takes parts of 5 MiB to 5 GiB, every part but the last of one size,
and at most 10,000 of them, and its default lifecycle rule aborts an upload left incomplete after 7 days. Precedent:
S3's multipart upload as boto3's transfer manager drives it, with the signing kept on the operator's machine as the
single-PUT publish keeps it.
"""

import base64
import hashlib
import hmac
import os
import re
import stat
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Final, Literal

import msgspec

from pluralis.contracts.limits import SAFE_INTEGER_MAX
from pluralis.contracts.scalars import Contract
from pluralis.engine.plugins.checkpoint import Checkpoint, PinnedFile
from pluralis.testing.links import (
    CHECKSUM_MODE_HEADER,
    Credential,
    LinkError,
    LinkFault,
    Links,
    Method,
    Store,
    Wanted,
    sign_links,
)
from pluralis.testing.transfers import SINGLE_PUT_BYTES, STATUS_OK, Client, TransferError, TransferFault
from pluralis.testing.weights_manifest import FileName, RepoId, Revision, Sha256

SCHEMA: Final = "upload-parts/1"
# units: bytes. R2's bounds on a part, every one but the last, and on the parts of one upload
MIN_PART_BYTES: Final = 5 * 2**20
MAX_PART_BYTES: Final = 5 * 2**30
MAX_PARTS: Final = 10_000
# why: 1 GiB parts put V4 Pro 0813's largest shard, under 15 GB, in 14 parts and its 893 GB in about 830, about 0.9 MB
# of links
DEFAULT_PART_BYTES: Final = 2**30
# units: bytes read from a file at a time while its plan is made
READ_BYTES: Final = 8 * 2**20
# units: bytes a plan's file may hold, far past V4 Pro's 66 files at a few KB each
MAX_PARTS_FILE_BYTES: Final = 16 * 2**20
# units: seconds a link that starts an upload, or the HEAD before it, lives; the operator's machine sends it at once
START_LIFE_S: Final = 900
UPLOADS, UPLOAD_ID, PART_NUMBER = "uploads", "uploadId", "partNumber"
CONTENT_MD5: Final = "content-md5"
# why: the upload id in the store's answer to a start, as S3 writes it, printable ASCII as a link's query value is
_UPLOAD_ID: Final = re.compile(rb"<UploadId>([!-;=?-~]{1,1024})</UploadId>")

Md5 = Annotated[str, msgspec.Meta(pattern=r"^[0-9a-f]{32}(?!\n)$")]


class PartsFault(StrEnum):
    """Why a plan, or a start of an upload, is refused."""

    FILE = "parts_file_invalid"
    PIN = "parts_not_the_pin"
    START = "parts_start_refused"


class PartsError(ValueError):
    """A plan or a start refused for `fault`; the detail never holds a value the plan holds or a link's URL."""

    def __init__(self, fault: PartsFault, detail: str) -> None:
        self.fault = fault
        super().__init__(f"{fault.value}: {detail}")


class PlannedFile(Contract, frozen=True, kw_only=True):
    """One file's part plan: its name, size and SHA-256 as its bytes gave them, and each part's MD5 in order."""

    name: FileName
    size_bytes: Annotated[int, msgspec.Meta(ge=1, le=SAFE_INTEGER_MAX)]
    sha256: Sha256
    md5s: tuple[Md5, ...]


class PartsFile(Contract, frozen=True, kw_only=True):
    """A checkpoint's part plan: its repository and revision, the size of every part but each file's last, and each
    file the plan takes."""

    schema: Literal["upload-parts/1"]
    repo: RepoId
    revision: Revision
    part_bytes: Annotated[int, msgspec.Meta(ge=MIN_PART_BYTES, le=MAX_PART_BYTES)]
    files: tuple[PlannedFile, ...]


# why: where the decoder places a fault, `$` then field names and list places, kept from its message only when every
# field is one of the schema's own, so no value of the plan, which comes from the box, rides along
_FAULT_AT: Final = re.compile(r" - at `([^`]*)`\Z")
_PLACE: Final = re.compile(
    rf"\$(?:\.(?:{'|'.join(sorted({*PartsFile.__struct_fields__, *PlannedFile.__struct_fields__}))})|\[\d+\])*"
)


def part_ranges(size_bytes: int, part_bytes: int) -> list[tuple[int, int]]:
    """Each part's offset and length in a file of `size_bytes`: `part_bytes` each but the last, which holds the
    rest."""
    return [(offset, min(part_bytes, size_bytes - offset)) for offset in range(0, size_bytes, part_bytes)]


def multipart_etag(md5s: Sequence[str]) -> str:
    """The ETag the store gives a multipart object of parts with these MD5s, in order: the MD5 of their binary MD5s
    joined, a hyphen and their count."""
    joined = b"".join(bytes.fromhex(md5) for md5 in md5s)
    return f"{hashlib.md5(joined, usedforsecurity=False).hexdigest()}-{len(md5s)}"


def complete_body(md5s: Sequence[str]) -> bytes:
    """The body of the POST that completes an upload of parts with these MD5s: each part's number and ETag."""
    parts = "".join(f'<Part><PartNumber>{n}</PartNumber><ETag>"{md5}"</ETag></Part>' for n, md5 in enumerate(md5s, 1))
    return f"<CompleteMultipartUpload>{parts}</CompleteMultipartUpload>".encode()


def plan_file(pinned: PinnedFile, path: Path, part_bytes: int) -> PlannedFile:
    """The part plan of the file at `path`, read once: each part's MD5 and the whole file's SHA-256. A path that is not
    a regular file, or a file whose size is not `pinned`'s, is refused before a byte of it is read, and a file whose
    SHA-256 is not the pin's once it is read."""
    sha256 = hashlib.sha256()
    md5s: list[str] = []
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as handle:
        status = os.fstat(handle.fileno())
        if not stat.S_ISREG(status.st_mode):
            raise PartsError(PartsFault.PIN, f"{pinned.name} is not a regular file")
        if status.st_size != pinned.size_bytes:
            detail = f"{pinned.name} is {status.st_size} bytes, and its pin is {pinned.size_bytes}"
            raise PartsError(PartsFault.PIN, detail)
        for _, length in part_ranges(pinned.size_bytes, part_bytes):
            md5 = hashlib.md5(usedforsecurity=False)
            left = length
            while left and (block := handle.read(min(READ_BYTES, left))):
                sha256.update(block)
                md5.update(block)
                left -= len(block)
            md5s.append(md5.hexdigest())
    if not hmac.compare_digest(sha256.hexdigest(), pinned.sha256):
        raise PartsError(PartsFault.PIN, f"{pinned.name}'s SHA-256 is not its pin's")
    return PlannedFile(name=pinned.name, size_bytes=pinned.size_bytes, sha256=pinned.sha256, md5s=tuple(md5s))


def plan_parts(
    checkpoint: Checkpoint, folder: Path, *, part_bytes: int, workers: int, over_bytes: int = SINGLE_PUT_BYTES
) -> PartsFile:
    """The part plan of each pinned file of `checkpoint` in `folder` past `over_bytes`, one PUT's limit by default,
    `workers` files read at once, each refused as `plan_file` refuses it."""
    taken = [pinned for pinned in (checkpoint.index, *checkpoint.shards) if pinned.size_bytes > over_bytes]

    def planned(pinned: PinnedFile) -> PlannedFile:
        return plan_file(pinned, folder / pinned.name, part_bytes)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="parts") as pool:
        files = tuple(pool.map(planned, taken))
    return PartsFile(
        schema=SCHEMA, repo=checkpoint.repo, revision=checkpoint.revision, part_bytes=part_bytes, files=files
    )


def write_parts(path: Path, parts: PartsFile) -> None:
    """Make `path`, mode 0644, holding `parts` whole, or not at all, and never over an existing file
    (FileExistsError): the bytes go into a new file beside it, which takes the name through one hard link once
    written and closed, and is removed either way, so a write the disk refuses, or a stop part way, leaves no short
    plan under `path` for `sign` to refuse and a rerun of `parts` to find in its way."""
    fd, staged = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            os.fchmod(handle.fileno(), 0o644)
            handle.write(msgspec.json.encode(parts))
        os.link(staged, path)
    finally:
        os.unlink(staged)


def read_parts(path: Path) -> PartsFile:
    """The plan in `path`, a regular file under MAX_PARTS_FILE_BYTES that decodes strictly as an `upload-parts/1`
    document; refused otherwise, a FIFO at once, and a document the decoder refuses by the place of its fault alone,
    since the decoder's message can quote a value the plan holds."""
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise PartsError(PartsFault.FILE, f"{path} is not a regular file")
        data = handle.read(MAX_PARTS_FILE_BYTES + 1)
    if len(data) > MAX_PARTS_FILE_BYTES:
        raise PartsError(PartsFault.FILE, f"{path} is past {MAX_PARTS_FILE_BYTES} bytes")
    parsed = _decoded(data)
    if isinstance(parsed, str):
        raise PartsError(PartsFault.FILE, f"{path} is not an {SCHEMA} document{parsed}")
    return parsed


def _decoded(data: bytes) -> PartsFile | str:
    """The plan `data` holds, or where the decoder found its fault, as `; its fault is at $.files[0].md5s`, or nothing
    when its message names no place made of the schema's field names alone. The caller raises its refusal outside this
    handler, so the refusal carries no decoder error, whose message can quote a value of the plan."""
    # boundary: a plan is bytes from the box; msgspec's DecodeError becomes the place of its fault
    try:
        parsed = msgspec.json.decode(data, type=PartsFile)
    except (msgspec.DecodeError, UnicodeDecodeError) as error:
        found = _FAULT_AT.search(str(error))
        return (
            "" if found is None or _PLACE.fullmatch(found.group(1)) is None else f"; its fault is at {found.group(1)}"
        )
    return parsed


def checked_parts(
    parts: PartsFile | None, checkpoint: Checkpoint, *, over_bytes: int = SINGLE_PUT_BYTES
) -> dict[str, PlannedFile]:
    """The plan's files by name, once the plan is `checkpoint`'s and takes exactly its pinned files past `over_bytes`,
    one PUT's limit by default, each at its pinned size and SHA-256, named once, with one MD5 for each of its parts and
    at most MAX_PARTS of them; refused otherwise, None as a plan that takes no file. A refusal names a file of the plan
    by its place and counts, never by a value the plan holds."""
    pins = {pinned.name: pinned for pinned in (checkpoint.index, *checkpoint.shards)}
    planned = {} if parts is None else _planned(parts, checkpoint, pins, over_bytes)
    if unplanned := [name for name, pinned in pins.items() if pinned.size_bytes > over_bytes and name not in planned]:
        named = ", ".join(unplanned)
        detail = f"no plan takes {named}, past one PUT; run `parts` on the box and pass its plan with --parts"
        raise PartsError(PartsFault.FILE, detail)
    return planned


def _planned(
    parts: PartsFile, checkpoint: Checkpoint, pins: Mapping[str, PinnedFile], over_bytes: int
) -> dict[str, PlannedFile]:
    """The files of `parts` by name, each checked against its pin in `pins` as `checked_parts` says, the size of
    every part checked only once the file's size is the pin's."""
    if (parts.repo, parts.revision) != (checkpoint.repo, checkpoint.revision):
        detail = f"the plan names a repository or revision other than {checkpoint.repo} at {checkpoint.revision}"
        raise PartsError(PartsFault.PIN, detail)
    for index, file in enumerate(parts.files):
        pinned = pins.get(file.name)
        if (
            pinned is None
            or file.size_bytes != pinned.size_bytes
            or not hmac.compare_digest(file.sha256, pinned.sha256)
        ):
            detail = f"the plan's file {index} is not a pinned file at its pinned size and SHA-256"
            raise PartsError(PartsFault.PIN, detail)
        if pinned.size_bytes <= over_bytes:
            detail = f"the plan's file {index} fits one PUT, which signs in its pinned SHA-256, so no plan takes it"
            raise PartsError(PartsFault.FILE, detail)
        count = len(part_ranges(pinned.size_bytes, parts.part_bytes))
        if count > MAX_PARTS:
            detail = f"the plan's file {index} makes {count} parts, past the store's {MAX_PARTS}"
            raise PartsError(PartsFault.FILE, detail)
        if len(file.md5s) != count:
            detail = f"the plan's file {index} holds {len(file.md5s)} MD5s for its {count} parts"
            raise PartsError(PartsFault.FILE, detail)
    planned = {file.name: file for file in parts.files}
    if len(planned) != len(parts.files):
        raise PartsError(PartsFault.FILE, "the plan names a file twice")
    return planned


def start_upload(store: Store, credential: Credential, key: str, *, now: datetime, client: Client) -> str | None:
    """The id of a multipart upload started for `key`, or None when the store already holds an object under the key,
    which `put` then keeps or names and no upload may replace: a HEAD and then the POST that starts the upload, each
    signed with `credential` and sent at once. A store's refusal raises TransferError, and an answer to the start
    without an upload id is refused by the key."""
    wanted = [head_link(key), Wanted(method=Method.POST, key=key, headers={}, query={UPLOADS: ""})]
    head, start = sign_links(store, credential, wanted, now=now, expires_s=START_LIFE_S).links
    if client.head(head) is not None:
        return None
    _, answer = client.post(start, b"")
    found = _UPLOAD_ID.search(answer)
    if found is None:
        raise PartsError(PartsFault.START, f"the store's answer to the start of {key}'s upload holds no upload id")
    return found[1].decode()


def upload_links(key: str, file: PlannedFile, upload_id: str) -> list[Wanted]:
    """The links an upload of `file` under `key` needs: a PUT for each part with its number, the upload's id and its
    MD5 signed in as `content-md5`, and the create-only POST that completes the upload."""
    puts = [
        Wanted(
            method=Method.PUT,
            key=key,
            headers={CONTENT_MD5: base64.b64encode(bytes.fromhex(md5)).decode()},
            query={PART_NUMBER: str(number), UPLOAD_ID: upload_id},
        )
        for number, md5 in enumerate(file.md5s, 1)
    ]
    complete = Wanted(method=Method.POST, key=key, headers={"if-none-match": "*"}, query={UPLOAD_ID: upload_id})
    return [*puts, complete]


def head_link(key: str) -> Wanted:
    """The HEAD that reads an object's size, SHA-256 and ETag."""
    return Wanted(method=Method.HEAD, key=key, headers={CHECKSUM_MODE_HEADER: "ENABLED"})


def send_parts(file: PlannedFile, path: Path, key: str, part_bytes: int, *, links: Links, client: Client) -> bool:
    """Send each part of `file` from `path` through its PUT link under `key`, in order, then complete the upload:
    True once the store completed it, False when the create-only POST found an object already under the key. A links
    file whose PUT and POST links for the key are not exactly one PUT for each part, numbered from 1, and one POST
    that completes the same upload fails the file before any request, and a part whose ETag the store answered is not
    its planned MD5 fails it after that part's PUT."""
    puts, posts = links.matching(Method.PUT, key), links.matching(Method.POST, key)
    parts = {link.query[PART_NUMBER]: link for link in puts if set(link.query) == {PART_NUMBER, UPLOAD_ID}}
    numbers = {str(number) for number in range(1, len(file.md5s) + 1)}
    uploads = {link.query.get(UPLOAD_ID) for link in (*puts, *posts)}
    completes = [set(link.query) for link in posts] == [{UPLOAD_ID}]
    if set(parts) != numbers or len(puts) != len(numbers) or not completes or len(uploads) != 1:
        detail = f"the links file holds no whole upload of {key}'s {len(file.md5s)} parts and its completion"
        raise LinkError(LinkFault.LINK_MISSING, detail)
    for number, (offset, length) in enumerate(part_ranges(file.size_bytes, part_bytes), 1):
        link = parts[str(number)]
        tag = client.put_part(link, path, offset, length)
        if tag is None or not hmac.compare_digest(tag, file.md5s[number - 1]):
            raise TransferError(TransferFault.FAILED, link, f"part {number}'s ETag is not its planned MD5")
    status, _ = client.post(posts[0], complete_body(file.md5s))
    return status == STATUS_OK
