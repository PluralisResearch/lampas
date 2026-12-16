"""Signed links to the weights store: presigned URLs, each a bearer capability for one method on one object until it
expires, made on the operator's machine and handed to a box in a file, so no reusable key of the store reaches a box.

A link is AWS Signature Version 4 query-string authentication, which R2's S3 API accepts: the method, the object's
path, the expiry and every header the request must carry are signed into the URL with HMAC-SHA256, so the store refuses
the link for another method, another object, another value of a signed header or after its expiry. A PUT link signs in
the blob's SHA-256 as `x-amz-checksum-sha256`, so the store refuses any body whose SHA-256 differs and keeps the
digest, and a HEAD link signs in `x-amz-checksum-mode: ENABLED`, so the store answers with that digest. A link may also
sign query parameters of its own (`Link.query`), as a multipart upload's do: the POST that starts it (`uploads`), each
part's PUT (`partNumber` and `uploadId`, with the part's `content-md5` signed in, so the store refuses a part whose MD5
differs) and the POST that completes it (`uploadId`). The signature follows AWS's specification and reproduces its
published example (`sigv4-query-string-auth.html`), which the tests pin. Precedent: botocore's
`generate_presigned_url`, which the test kit leaves out as a dependency; the standard library's hmac and hashlib
compute the same signature in a page of code.

The store's place is configuration with one home, the environment of the command that signs: WEIGHTS_STORE_ENDPOINT
(scheme and host of the S3 API), WEIGHTS_STORE_BUCKET and WEIGHTS_STORE_PREFIX (the key prefix of the store's root in
the bucket, empty for a bucket of its own), read by `store_from`. The key that signs the publisher's PUT and HEAD
links, the store's write key, comes from the same environment (`credential_from`). Its value and the decision behind it
are recorded with the maintainers, outside this public repository. Another store's variables carry its own prefix in
WEIGHTS_STORE_'s place, as the run records' store's do (`pluralis.testing.r2_put`) and the activation codec's store's,
whose GET links a key that reads signs (`pluralis.testing.codec_state`), so no command reads one store's place or key
for another's.

The links file, `signed-links/2`, is canonical JSON naming the store's endpoint, bucket and prefix and each link's
method, store-relative key, signed query parameters, URL, signed headers and expiry. `write_links` creates it with mode
0600 and never over an existing file; `read_links` refuses a path that is not a regular file, without waiting on a
FIFO, a file that other users may read, and a link whose URL is not the store's path of its key with the query
parameters it names and no others but the signature's, so a box never follows a link for another object, part or upload
than the one it names (a confused deputy). A link's expiry must be the one its signature carries, a signature dated at
most MAX_SKEW_S ahead and living at most MAX_EXPIRES_S, so no expiry lies further off than a week. A link's URL and its
headers' names and values are printable ASCII without spaces, so a malformed one is refused when the file is read,
before the HTTP client could quote it in an error. The endpoint and a link's URL are matched as text and never parsed
whole, since a URL parser refuses a malformed host or port with a message that quotes it. A link's repr and every
refusal name its method and key and never its URL, which carries the signature: a document the decoder refuses is named
with the place of the fault alone, since the decoder's own message can quote a value, and any value in the file may be
a link. The HTTP client that uses links (`pluralis.testing.transfers`) logs nothing. A link over plain HTTP is refused
unless its host is the loopback address, where only a test's stand-in listens. A committed golden pins the file's
bytes.
"""

import base64
import hashlib
import hmac
import os
import re
import stat
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from http.client import HTTP_PORT, HTTPS_PORT
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final, Literal, override
from urllib.parse import parse_qsl, quote, urlsplit

import msgspec

from pluralis.contracts.canonical import encode_canonical
from pluralis.contracts.limits import SAFE_INTEGER_MAX
from pluralis.contracts.scalars import Contract

SCHEMA: Final = "signed-links/2"
# why: a store's variables are its prefix followed by ENDPOINT, BUCKET and PREFIX, and its write key's by WRITE_KEY_ID
# and WRITE_SECRET; this is the weights store's
WEIGHTS_STORE: Final = "WEIGHTS_STORE_"
# why: R2 signs every request for the region `auto`, the one its S3 API documents
REGION: Final = "auto"
ALGORITHM: Final = "AWS4-HMAC-SHA256"
# why: a presigned URL signs no body; the store reads the body's digest from the signed checksum header instead
UNSIGNED_PAYLOAD: Final = "UNSIGNED-PAYLOAD"
# units: seconds. why: Signature Version 4 caps a presigned URL's life at seven days
MAX_EXPIRES_S: Final = 7 * 24 * 3600
# units: seconds. why: the clock skew S3 allows a request, fifteen minutes; a link signed further ahead of the box's
# clock than this is refused, so no link's expiry can lie further off than its life
MAX_SKEW_S: Final = 15 * 60
CHECKSUM_HEADER: Final = "x-amz-checksum-sha256"
CHECKSUM_MODE_HEADER: Final = "x-amz-checksum-mode"
# units: bytes. why: a links file for a whole checkpoint holds two links for a file in one PUT and, for a file past it,
# a HEAD, a PUT for each part and the POST that completes them, 600 bytes to about 1 KB each, so about 970 links and
# 0.9 MB for V4 Pro 0813 in 1 GiB parts; this bounds a file past any catalogue checkpoint's before it is parsed
MAX_LINKS_BYTES: Final = 16 * 2**20
LOOPBACK: Final = frozenset({"127.0.0.1", "::1", "localhost"})
# why: the highest TCP port
MAX_PORT: Final = 65535
# why: an HTTP client leaves the port out of the Host header it sends when the port is its scheme's default
# (http.client and curl do, as RFC 3986 section 6.2.3 normalises), and the store checks a signature against the Host
# it receives, so a link's host is signed without that port, as botocore's `_host_from_url` signs it
_DEFAULT_PORTS: Final[Mapping[str, int]] = MappingProxyType({"http": HTTP_PORT, "https": HTTPS_PORT})
_PORT: Final = re.compile(r"[0-9]{1,5}")
_TIMESTAMP: Final = "%Y%m%dT%H%M%SZ"
_BUCKET: Final = re.compile(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]")
_PREFIX: Final = re.compile(r"(?:[A-Za-z0-9._-]+/)*")
_KEY_ID: Final = re.compile(r"[A-Za-z0-9]{16,128}")
# why: an endpoint is a scheme, a host name or the bracketed IPv6 loopback address, and an optional port, matched whole
# and never parsed, since a URL parser refuses a malformed host or port with a message that quotes it, credentials and
# all, and checks a bracketed host as an IP address the same way. A host name is at most 253 characters of labels of 1
# to 63 letters, digits and hyphens joined by dots, a trailing dot allowed, the names the name lookup's IDNA encoding
# takes: it refuses an empty label or a longer one with a UnicodeError, which is no OSError, so no client would name it
_ENDPOINT: Final = re.compile(
    r"(?P<scheme>https?)://"
    r"(?P<host>(?=[A-Za-z0-9.-]{1,253}(?::|\Z))(?:[A-Za-z0-9-]{1,63}\.)*[A-Za-z0-9-]{1,63}\.?|\[::1\])"
    r"(?::(?P<port>[0-9]{1,5}))?"
)
# why: a signature's date, Signature Version 4's basic ISO 8601 form in UTC, and its life in whole seconds, no longer
# than MAX_EXPIRES_S's digits, so its conversion meets no digit limit
_SIGNED_AT: Final = re.compile(r"[0-9]{8}T[0-9]{6}Z")
_LIFE: Final = re.compile(r"[0-9]{1,7}")
# why: a request carries a link's URL and headers as they stand, so each is printable ASCII without a space, a CR or an
# LF, which http.client would refuse with an error quoting the value
Url = Annotated[str, msgspec.Meta(max_length=8192, pattern=r"^[!-~]+(?!\n)$")]
HeaderName = Annotated[str, msgspec.Meta(pattern=r"^[A-Za-z0-9-]{1,64}(?!\n)$")]
HeaderValue = Annotated[str, msgspec.Meta(pattern=r"^[!-~]{1,1024}(?!\n)$")]
# why: a signed query parameter's name and value, such as `partNumber` and `uploadId` or `uploads` with no value; a
# name of Signature Version 4's own (`X-Amz-`) is the signature's and never a link's
QueryName = Annotated[str, msgspec.Meta(pattern=r"^(?!X-Amz-)[A-Za-z][A-Za-z0-9-]{0,63}(?!\n)$")]
QueryValue = Annotated[str, msgspec.Meta(pattern=r"^[!-~]{0,1024}(?!\n)$")]


class Method(StrEnum):
    """The methods a link may grant."""

    GET = "GET"
    HEAD = "HEAD"
    POST = "POST"
    PUT = "PUT"


class LinkFault(StrEnum):
    """Why a store's configuration, a key or a links file is refused."""

    CONFIGURATION = "links_configuration"
    FILE_EXPOSED = "links_file_exposed"
    FILE_INVALID = "links_file_invalid"
    LINK_MISSING = "links_link_missing"
    LINK_MISMATCH = "links_link_mismatch"


class LinkError(ValueError):
    """A configuration, a key or a links file refused for `fault`; the detail never holds a URL or a secret."""

    def __init__(self, fault: LinkFault, detail: str) -> None:
        self.fault = fault
        super().__init__(f"{fault.value}: {detail}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Store:
    """The weights store's place: the S3 API's endpoint (scheme and host), the bucket, and the key prefix of the
    store's root in it."""

    endpoint: str
    bucket: str
    prefix: str

    def path(self, key: str) -> str:
        """The URL path of the object at store-relative `key`, path-style and percent-encoded as Signature Version 4
        encodes a path."""
        return quote(f"/{self.bucket}/{self.prefix}{key}", safe="/-_.~")


@dataclass(frozen=True, slots=True, kw_only=True)
class Credential:
    """A key of the store: its id and its secret, which no repr shows."""

    key_id: str
    secret: str = field(repr=False)


class Link(Contract, frozen=True, kw_only=True):
    """One signed link: the method it grants, the store-relative key of its object, the query parameters it signs
    beyond the signature's own, its URL, the headers its request must carry as they were signed, and its expiry in UTC
    epoch seconds. Its repr never shows the URL."""

    method: Literal["GET", "HEAD", "POST", "PUT"]
    key: Annotated[str, msgspec.Meta(pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,1023}(?!\n)$")]
    query: dict[QueryName, QueryValue]
    url: Url
    headers: dict[HeaderName, HeaderValue]
    expires_at: Annotated[int, msgspec.Meta(ge=0, le=SAFE_INTEGER_MAX)]

    @override
    def __repr__(self) -> str:
        return f"Link({self.method} {self.key})"


class LinksFile(Contract, frozen=True, kw_only=True):
    """A links file: the store's endpoint, bucket and prefix, and its links."""

    schema: Literal["signed-links/2"]
    endpoint: str
    bucket: str
    prefix: str
    links: tuple[Link, ...]


# why: where the decoder places a fault, `$` then field names and list or mapping places, kept from its message only
# when every field is one of the schema's own, so no value of the document rides along
_FAULT_AT: Final = re.compile(r" - at `([^`]*)`\Z")
_PLACE: Final = re.compile(
    rf"\$(?:\.(?:{'|'.join(sorted({*LinksFile.__struct_fields__, *Link.__struct_fields__}))})|\[\d+\]|\[\.\.\.\])*"
)


type Query = tuple[tuple[str, str], ...]


def query_of(query: Mapping[str, str]) -> Query:
    """A link's signed query parameters in the one order `Links` keys them by."""
    return tuple(sorted(query.items()))


@dataclass(frozen=True, slots=True, kw_only=True)
class Links:
    """The links a box holds, one per method, key and signed query (`query_of`)."""

    by_object: Mapping[tuple[str, str, Query], Link]

    def link(self, method: Method, key: str, query: Mapping[str, str] = MappingProxyType({})) -> Link:
        """The link that grants `method` on `key` with the signed query parameters `query`; refused when the file
        holds none."""
        found = self.by_object.get((method.value, key, query_of(query)))
        if found is None:
            named = "".join(f" {name}" for name in sorted(query))
            raise LinkError(LinkFault.LINK_MISSING, f"the links file holds no {method.value}{named} link for {key}")
        return found

    def matching(self, method: Method, key: str) -> list[Link]:
        """Every link that grants `method` on `key`, whatever its signed query parameters."""
        return [link for (held, object_key, _), link in self.by_object.items() if (held, object_key) == (method, key)]


@dataclass(frozen=True, slots=True, kw_only=True)
class Wanted:
    """A link to sign: the method, the store-relative key, the headers its request must carry, and the query
    parameters it signs beyond the signature's own."""

    method: Method
    key: str
    headers: Mapping[str, str]
    query: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


def store_from(environ: Mapping[str, str], *, variables: str = WEIGHTS_STORE) -> Store:
    """The store's place from `environ`, read from `variables` followed by ENDPOINT, BUCKET and PREFIX: an endpoint of
    https (http only on the loopback address) and a host alone, a bucket name, and a prefix of whole path segments
    each ending in `/`, or empty; anything else is refused by the variable's name."""
    endpoint, bucket, prefix = (f"{variables}{name}" for name in ("ENDPOINT", "BUCKET", "PREFIX"))
    if missing := [name for name in (endpoint, bucket, prefix) if name not in environ]:
        raise LinkError(LinkFault.CONFIGURATION, f"set {', '.join(missing)} to the store's place")
    store = Store(endpoint=environ[endpoint], bucket=environ[bucket], prefix=environ[prefix])
    _check_endpoint(store.endpoint, variable=endpoint)
    if _BUCKET.fullmatch(store.bucket) is None:
        raise LinkError(LinkFault.CONFIGURATION, f"{bucket} is not a bucket name")
    if _PREFIX.fullmatch(store.prefix) is None:
        detail = f"{prefix} is not empty or path segments each ending in /"
        raise LinkError(LinkFault.CONFIGURATION, detail)
    return store


def credential_from(
    environ: Mapping[str, str], *, variables: str = WEIGHTS_STORE, access: Literal["READ", "WRITE"] = "WRITE"
) -> Credential:
    """The store's key from `environ`, its write key unless `access` asks for one that reads, read from `variables`
    followed by `<access>_KEY_ID` and `<access>_SECRET`; a missing one, an id that is not 16 to 128 letters and digits
    and a secret that is empty or holds whitespace are refused by the variable's name, never its value."""
    id_name, secret_name = f"{variables}{access}_KEY_ID", f"{variables}{access}_SECRET"
    key_id, secret = environ.get(id_name, ""), environ.get(secret_name, "")
    if _KEY_ID.fullmatch(key_id) is None:
        raise LinkError(LinkFault.CONFIGURATION, f"{id_name} is missing or not a key id")
    if not secret or any(character.isspace() for character in secret):
        raise LinkError(LinkFault.CONFIGURATION, f"{secret_name} is missing or holds whitespace")
    return Credential(key_id=key_id, secret=secret)


def checksum_headers(sha256: str) -> dict[str, str]:
    """The signed header of a PUT whose body must have SHA-256 `sha256`: the digest's 32 bytes in base64."""
    return {CHECKSUM_HEADER: base64.b64encode(bytes.fromhex(sha256)).decode()}


def checksum_mode_headers() -> dict[str, str]:
    """The signed header of a HEAD that asks the store for the object's SHA-256."""
    return {CHECKSUM_MODE_HEADER: "ENABLED"}


def presign(  # noqa: PLR0913  # why: Signature Version 4's terms, each a separate input of the signature
    url: str,
    *,
    method: Method,
    headers: Mapping[str, str],
    credential: Credential,
    region: str,
    now: datetime,
    expires_s: int,
    query: Mapping[str, str] = MappingProxyType({}),
) -> str:
    """`url`, an object's URL with no query, signed for `method` with `headers`, the query parameters `query` and the
    host signed in as an HTTP client sends it (`_sent_host`), valid `expires_s` seconds from `now`: Signature Version
    4's query-string authentication for S3. The URL keeps its authority as written."""
    parts = urlsplit(url)
    stamp = now.astimezone(UTC).strftime(_TIMESTAMP)
    scope = f"{stamp[:8]}/{region}/s3/aws4_request"
    signed = {"host": _sent_host(parts.scheme, parts.netloc)}
    signed |= {name.lower(): value.strip() for name, value in headers.items()}
    names = ";".join(sorted(signed))
    signed_query = {
        **query,
        "X-Amz-Algorithm": ALGORITHM,
        "X-Amz-Credential": f"{credential.key_id}/{scope}",
        "X-Amz-Date": stamp,
        "X-Amz-Expires": str(expires_s),
        "X-Amz-SignedHeaders": names,
    }
    canonical_query = "&".join(f"{_encode(name)}={_encode(value)}" for name, value in sorted(signed_query.items()))
    canonical_headers = "".join(f"{name}:{signed[name]}\n" for name in sorted(signed))
    canonical = "\n".join((method.value, parts.path, canonical_query, canonical_headers, names, UNSIGNED_PAYLOAD))
    to_sign = "\n".join((ALGORITHM, stamp, scope, hashlib.sha256(canonical.encode()).hexdigest()))
    key = f"AWS4{credential.secret}".encode()
    for part in (stamp[:8], region, "s3", "aws4_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    return f"{parts.scheme}://{parts.netloc}{parts.path}?{canonical_query}&X-Amz-Signature={signature}"


def _sent_host(scheme: str, netloc: str) -> str:
    """The Host header an HTTP client sends for the authority `netloc` over `scheme`, as http.client writes it from
    the port it parsed to a number: the host alone when the port is the scheme's default, the host and the port's
    number otherwise, leading zeros dropped, and the authority as written when it names no port."""
    host, colon, port = netloc.rpartition(":")
    if not colon or _PORT.fullmatch(port) is None:
        return netloc
    number = int(port)
    return host if number == _DEFAULT_PORTS.get(scheme) else f"{host}:{number}"


def check_life(expires_s: int) -> None:
    """Refuse a link's life past MAX_EXPIRES_S or under one second, so a signer can refuse it before any request."""
    if not 1 <= expires_s <= MAX_EXPIRES_S:
        detail = f"a link's life is 1 to {MAX_EXPIRES_S} s, not {expires_s}"
        raise LinkError(LinkFault.CONFIGURATION, detail)


def sign_links(
    store: Store, credential: Credential, wanted: Sequence[Wanted], *, now: datetime, expires_s: int
) -> LinksFile:
    """A links file granting each link of `wanted`, every link valid `expires_s` seconds from `now`; an expiry past
    MAX_EXPIRES_S or under one second is refused (`check_life`)."""
    check_life(expires_s)
    expires_at = int((now + timedelta(seconds=expires_s)).timestamp())
    links = tuple(
        Link(
            method=want.method.value,
            key=want.key,
            query=dict(want.query),
            url=presign(
                f"{store.endpoint}{store.path(want.key)}",
                method=want.method,
                headers=want.headers,
                credential=credential,
                region=REGION,
                now=now,
                expires_s=expires_s,
                query=want.query,
            ),
            headers=dict(want.headers),
            expires_at=expires_at,
        )
        for want in wanted
    )
    return LinksFile(schema=SCHEMA, endpoint=store.endpoint, bucket=store.bucket, prefix=store.prefix, links=links)


def write_links(path: Path, links: LinksFile) -> None:
    """Create `path` holding `links` whole, or not at all, readable and writable by its owner alone, and never over an
    existing file, whose mode could let others read it (FileExistsError). The bytes go into a new file of mode 0600
    beside it, which takes the name through one hard link once written and closed, and is removed either way, so a
    write the disk refuses, or a stop part way, leaves no short file under `path` for a later signing to refuse."""
    fd, staged = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encode_canonical(links))
        os.link(staged, path)
    finally:
        os.unlink(staged)


def read_links(path: Path) -> Links:
    """The links `path` holds, once the file is a regular file that no other user may read or write, under
    MAX_LINKS_BYTES and a `signed-links/2` document, and every link's URL is the store's path of its key with the
    query parameters and signed headers it names (`_check_link`). A FIFO is refused at once, not waited on for a
    writer."""
    # why: O_NONBLOCK opens a FIFO without a writer at once, so the regular-file check refuses it; a regular file
    # reads as it would without it
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        status = os.fstat(handle.fileno())
        if not stat.S_ISREG(status.st_mode) or status.st_mode & 0o077:
            detail = f"{path} is not a regular file of mode 0600 (it is {stat.filemode(status.st_mode)})"
            raise LinkError(LinkFault.FILE_EXPOSED, detail)
        data = handle.read(MAX_LINKS_BYTES + 1)
    if len(data) > MAX_LINKS_BYTES:
        raise LinkError(LinkFault.FILE_INVALID, f"{path} is past {MAX_LINKS_BYTES} bytes")
    parsed = _decoded(data)
    if isinstance(parsed, str):
        raise LinkError(LinkFault.FILE_INVALID, f"{path} is not a {SCHEMA} document{parsed}")
    _check_endpoint(parsed.endpoint)
    store = Store(endpoint=parsed.endpoint, bucket=parsed.bucket, prefix=parsed.prefix)
    now = datetime.now(UTC)
    by_object: dict[tuple[str, str, Query], Link] = {}
    for index, link in enumerate(parsed.links):
        _check_link(store, link, index, now)
        by_object[(link.method, link.key, query_of(link.query))] = link
    return Links(by_object=by_object)


def _decoded(data: bytes) -> LinksFile | str:
    """The links file `data` holds, or where the decoder found its fault (`_place`). The caller raises its refusal
    outside this handler, so the refusal carries no decoder error, whose message can quote a value of the file."""
    # boundary: a links file is bytes from the operator's machine; msgspec's DecodeError becomes the place of its fault
    try:
        parsed = msgspec.json.decode(data, type=LinksFile)
    except (msgspec.DecodeError, UnicodeDecodeError) as error:
        return _place(error)
    return parsed


def _check_link(store: Store, link: Link, index: int, now: datetime) -> None:
    """Refuse a link whose URL does not start with the store's endpoint and its key's path, whose request the client
    would send other than the URL reads (`_sent_query`), whose query parameters beyond the signature's are not the
    ones it names, whose signed headers leave out one it names, or whose expiry is not the one its signature carries
    (`_signed_expiry`). The URL is compared before it is split, and the refusal names the link by its place in the
    file and its method, never by its key, its URL or any other value it holds, any of which may carry a signature."""
    prefix = f"{store.endpoint}{store.path(link.key)}?"
    query = _sent_query(link.url, prefix) if link.url.startswith(prefix) else None
    signed = set[str]() if query is None else set(query.get("X-Amz-SignedHeaders", "").split(";"))
    own = {} if query is None else {name: value for name, value in query.items() if not name.startswith("X-Amz-")}
    named = f"link {index} of the file, a {link.method} link,"
    if (
        query is None
        or own != link.query
        or not {name.lower() for name in link.headers} <= signed
        or "X-Amz-Signature" not in query
    ):
        raise LinkError(LinkFault.LINK_MISMATCH, f"{named} is not signed for the object its key names and its headers")
    if _signed_expiry(query, now) != link.expires_at:
        detail = (
            f"{named} names an expiry other than its signature's, or its signature is dated ahead or lives too long"
        )
        raise LinkError(LinkFault.LINK_MISMATCH, detail)


def _sent_query(url: str, prefix: str) -> dict[str, str] | None:
    """The query parameters of `url`, which starts with `prefix`, as the store receives them, or None when the request
    the client sends would differ from what `url` reads. The client sends the path and query `urlsplit` gives, which
    drops a fragment and removes every tab, CR and LF, so a URL that does not rebuild from those parts unchanged is
    refused, as is a parameter named twice, which this check would read once and the store could read either way."""
    parts = urlsplit(url)
    pairs = parse_qsl(url.removeprefix(prefix), keep_blank_values=True)
    query = dict(pairs)
    if f"{parts.scheme}://{parts.netloc}{parts.path}?{parts.query}" != url or len(query) != len(pairs):
        return None
    return query


def _signed_expiry(query: Mapping[str, str], now: datetime) -> int | None:
    """The UTC epoch second a link's signature stops being honoured, its X-Amz-Date plus its X-Amz-Expires, or None
    when either is malformed, the date is more than MAX_SKEW_S ahead of `now`, or the life is outside 1 to
    MAX_EXPIRES_S seconds, so a link's expiry lies at most a week and the skew from now."""
    date, life = query.get("X-Amz-Date", ""), query.get("X-Amz-Expires", "")
    if _SIGNED_AT.fullmatch(date) is None or _LIFE.fullmatch(life) is None or not 1 <= int(life) <= MAX_EXPIRES_S:
        return None
    # boundary: a date of the right shape that the calendar refuses, a day past its month's end among them, is no
    # signature's date
    try:
        signed_at = datetime.strptime(date, _TIMESTAMP).replace(tzinfo=UTC)
    except ValueError:
        return None
    if signed_at > now + timedelta(seconds=MAX_SKEW_S):
        return None
    return int(signed_at.timestamp()) + int(life)


def _place(error: Exception) -> str:
    """Where the decoder found its fault, as `; its fault is at $.links[0].method`, or nothing when its message names
    no place made of the schema's field names alone; never a value from the document."""
    found = _FAULT_AT.search(str(error))
    if found is None or _PLACE.fullmatch(found.group(1)) is None:
        return ""
    return f"; its fault is at {found.group(1)}"


def _check_endpoint(endpoint: str, *, variable: str = f"{WEIGHTS_STORE}ENDPOINT") -> None:
    """Refuse an endpoint that is not a scheme, a host and an optional port alone, a host name with an empty label or
    one past 63 characters (`_ENDPOINT`), a port past MAX_PORT, and plain HTTP off the loopback address, where a link
    would cross a network in the clear; the refusal names `variable`, never the endpoint."""
    found = _ENDPOINT.fullmatch(endpoint)
    host = "" if found is None else found.group("host").strip("[]")
    port = 0 if found is None or found.group("port") is None else int(found.group("port"))
    secure = found is not None and (found.group("scheme") == "https" or host in LOOPBACK)
    if not secure or port > MAX_PORT:
        detail = f"{variable} is not https://host[:port] (http only on the loopback address)"
        raise LinkError(LinkFault.CONFIGURATION, detail)


def _encode(text: str) -> str:
    """`text` percent-encoded as Signature Version 4 encodes a query's names and values: every byte but the
    unreserved letters, digits, `-`, `_`, `.` and `~`."""
    return quote(text, safe="-_.~")
