"""The stage fetch's HTTP sources (`pluralis.engine.fetch`): one fetch's persistent connections, a ranged GET into a
part file, a bounded read of a small body, and the retry of a GET that a retry can mend.

Each worker thread holds one connection per host and one BLOCK_BYTES buffer, through which a range streams to its
offset, and dials again only after a GET left its connection's state unknown. A redirect is followed at most
MAX_REDIRECTS times and only to http or https, its body read up to MAX_REDIRECT_BODY_BYTES and the connection dropped
past that. Every GET takes the fetch's deadline: no block is read past it; `Connections.abort` shuts the socket each
thread reads from, a `Connection: close` response's among them, and refuses every GET after it, before it dials. A dial
already under way when the deadline passes ends within its connect and its TLS handshake, READ_TIMEOUT_S each, beside
the system resolver's own wait. A 429, a 5xx, a dropped connection or a short body is retried after its `Retry-After`
in seconds, at most MAX_RETRY_AFTER_S, or else a full-jitter backoff, at most ATTEMPTS GETs and never past the
deadline, each retry one `engine.weights.retried` event.

Precedent: hf_transfer's and s5cmd's parallel ranged GETs, one connection each. Left out: stamina, which the lock
doesn't hold yet, so one bounded loop stands in, and a `Retry-After` given as an HTTP date, which takes the backoff.
"""

import contextlib
import errno
import http
import http.client
import os
import random
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Self
from urllib.parse import urljoin, urlsplit

from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import Sink

# units: bytes. why: a redirect's body is a short note; one past this is never read, and its connection is dropped
MAX_REDIRECT_BODY_BYTES: Final = 64 * 2**10
# why: Cloudflare refuses urllib's own agent with a 403
USER_AGENT: Final = "pluralis-engine-fetch/1"
# units: bytes. why: V4 Flash 0731's manifest is 190,821 bytes; the bound refuses a body past any catalogue manifest
MAX_MANIFEST_BYTES: Final = 32 * 2**20
# units: seconds one read of a response may wait before the GET counts as failed
READ_TIMEOUT_S: Final = 60.0
# units: bytes of each worker's buffer, so a range streams to its offset and 64 workers hold 64 MiB, not 4 GiB
BLOCK_BYTES: Final = 2**20
# why: the Hub answers a file's resolve URL with one redirect to its CDN
MAX_REDIRECTS: Final = 3
# why: a GET and two retries, the observability skill's bound, for each source of a range
ATTEMPTS: Final = 3
# units: seconds. The base and the cap of the full-jitter backoff, and the longest Retry-After the fetch waits out
BACKOFF_BASE_S, BACKOFF_CAP_S, MAX_RETRY_AFTER_S = 1.0, 30.0, 60.0
SCHEMES: Final = frozenset({"http", "https"})
REDIRECTS: Final = frozenset({http.HTTPStatus.FOUND, http.HTTPStatus.MOVED_PERMANENTLY, 307, 308})
# why: these name the folder's own disk, which no other source mends; a socket's failure never carries them
DISK_ERRORS: Final = frozenset({errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EIO, errno.EBADF})
PAST_DEADLINE: Final = "past_deadline"
# why: the reason a source's copy of a file fails its pinned SHA-256, which no retry of that source mends
DIGEST_MISMATCH: Final = "digest_mismatch"
# units: bytes per range. why: 64 MiB ranges reached 0.32 GB/s on a rented box, and a failed range costs that much
RANGE_BYTES: Final = 64 * 2**20
# why: the bucket every pinned checkpoint is published to, which anyone reads with no key; a fetch trusts it for
# nothing, since it takes the manifest only at its pinned SHA-256 and each file only at its pin's
PUBLIC_STORE: Final = "https://pub-9418b4c70d364ceb9ce154a62f296ade.r2.dev"


@dataclass(frozen=True, slots=True, kw_only=True)
class Failure:
    """Why a GET failed, whether a retry can mend it, and the wait in seconds its answer asked for."""

    reason: str
    retryable: bool
    retry_after_s: float | None = None


class DeadlinePassedError(ConnectionAbortedError):
    """A GET asked for after the fetch's deadline shut its connections."""

    def __init__(self) -> None:
        super().__init__("the fetch's deadline has passed")


class Connections:
    """One fetch's persistent connections, each thread's own, one to a host, with each thread's read buffer; all are
    closed when the fetch ends. A connection is dropped when a GET on it fails, so the next GET dials afresh."""

    def __init__(self) -> None:
        self._local = threading.local()
        self._every: list[http.client.HTTPConnection] = []
        self._reading: dict[int, socket.socket] = {}
        self._aborted = False
        self._lock = threading.Lock()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        with self._lock:
            every = list(self._every)
        for connection in every:
            connection.close()

    def abort(self) -> None:
        """Shut the socket each thread last sent a GET on, so a read blocked there ends at once, a `Connection:
        close` response's too, whose socket its connection no longer holds; every later GET is refused."""
        with self._lock:
            self._aborted = True
            sockets = list(self._reading.values())
        for each in sockets:
            with contextlib.suppress(OSError):  # boundary: a socket its thread closed or never connected meanwhile
                each.shutdown(socket.SHUT_RDWR)

    def buffer(self) -> memoryview:
        """This thread's read buffer of BLOCK_BYTES."""
        if not hasattr(self._local, "buffer"):
            self._local.buffer = memoryview(bytearray(BLOCK_BYTES))
        return self._local.buffer

    def response(self, url: str, headers: dict[str, str]) -> http.client.HTTPResponse:
        """The answer to a GET of `url` over this thread's connection to its host, redirects followed, at most
        MAX_REDIRECTS, one to a scheme outside SCHEMES answered as the redirect itself; a redirect's body is read up
        to MAX_REDIRECT_BODY_BYTES, so its connection serves the next request, and one longer drops it unread."""
        response = self._sent(url, headers)
        for _ in range(MAX_REDIRECTS):
            if response.status not in REDIRECTS:
                return response
            if len(response.read(MAX_REDIRECT_BODY_BYTES + 1)) > MAX_REDIRECT_BODY_BYTES or not response.isclosed():
                self.drop()
            url = urljoin(url, response.getheader("Location", ""))
            if urlsplit(url).scheme not in SCHEMES:
                return response
            response = self._sent(url, headers)
        return response

    def drop(self) -> None:
        """Close this thread's connections, whose state a failed GET or an unread body left unknown."""
        for connection in self._hosts().values():
            connection.close()
        self._hosts().clear()

    def _sent(self, url: str, headers: dict[str, str]) -> http.client.HTTPResponse:
        if self._aborted:
            raise DeadlinePassedError
        parts = urlsplit(url)
        connection = self._to(parts.scheme, parts.netloc)
        path = f"{parts.path}?{parts.query}" if parts.query else parts.path
        connection.request("GET", path, headers={"User-Agent": USER_AGENT, **headers})
        with self._lock:
            if self._aborted:
                raise DeadlinePassedError
            if connection.sock is not None:
                # why: getresponse lets go of a closing response's socket, so the abort holds its own reference
                self._reading[threading.get_ident()] = connection.sock
        return connection.getresponse()

    def _hosts(self) -> dict[str, http.client.HTTPConnection]:
        if not hasattr(self._local, "hosts"):
            self._local.hosts = {}
        return self._local.hosts

    def _to(self, scheme: str, host: str) -> http.client.HTTPConnection:
        hosts = self._hosts()
        if host not in hosts:
            kind = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
            hosts[host] = kind(host, timeout=READ_TIMEOUT_S)
            with self._lock:
                self._every.append(hosts[host])
        return hosts[host]


def retried[T](sink: Sink, name: str, source: str, call: Callable[[], T | Failure], ends: float) -> T | Failure:
    """`call`'s answer, called again while it is a `Failure` a retry can mend, at most ATTEMPTS calls, each retry one
    event; a wait past MAX_RETRY_AFTER_S, or one that would reach `ends` on the monotonic clock, ends it."""
    answer = call()
    for attempt in range(1, ATTEMPTS):
        if not isinstance(answer, Failure) or not answer.retryable:
            return answer
        wait_s = _wait_s(answer, attempt)
        if wait_s > MAX_RETRY_AFTER_S or time.monotonic() + wait_s >= ends:
            return answer
        sink.emit(
            EventName.ENGINE_WEIGHTS_RETRIED,
            file_name=name,
            source=source,
            attempt=attempt,
            reason=answer.reason,
            wait_ms=round(wait_s * 1000),
        )
        time.sleep(wait_s)
        answer = call()
    return answer


def read_body(connections: Connections, url: str, ends: float) -> bytes | Failure:
    """The body at `url`, at most MAX_MANIFEST_BYTES + 1 bytes, or why not, PAST_DEADLINE once `ends` on the
    monotonic clock has passed, when the caller's `Connections.abort` ends a read still going."""
    try:  # boundary: the store; a body it can't give is the source's failure
        response = connections.response(url, {})
        if response.status != http.HTTPStatus.OK:
            connections.drop()
            return _refused(response)
        data = response.read(MAX_MANIFEST_BYTES + 1)
    except (OSError, http.client.HTTPException) as error:
        connections.drop()
        past = time.monotonic() >= ends
        return Failure(reason=PAST_DEADLINE if past else type(error).__name__, retryable=not past)
    if not response.isclosed():
        connections.drop()
    return data


def get_range(
    connections: Connections, url: str, descriptor: int, start: int, end: int, ends: float
) -> Failure | None:
    """GET bytes [start, end) of the file at `url` into `descriptor` at their offsets, through this thread's buffer,
    reading no block past `ends` on the monotonic clock; None once they all came, else why not. A failure of the
    folder's own disk raises, as no other source mends it."""
    at = start
    buffer = connections.buffer()
    try:  # boundary: an HTTP source; whatever fails this range is its reason, and a retry or the next source takes it
        response = connections.response(url, {"Range": f"bytes={start}-{end - 1}"})
        if response.status != http.HTTPStatus.PARTIAL_CONTENT:
            connections.drop()
            return _refused(response)
        while (
            at < end and time.monotonic() < ends and (count := response.readinto(buffer[: min(BLOCK_BYTES, end - at)]))
        ):
            os.pwrite(descriptor, buffer[:count], at)
            at += count
        reason, whole = "short_body", response.isclosed()
    except (OSError, http.client.HTTPException) as error:
        if isinstance(error, OSError) and error.errno in DISK_ERRORS:
            raise
        reason, whole = type(error).__name__, False
    if at != end or not whole:
        connections.drop()
    if at == end:
        return None
    past = time.monotonic() >= ends
    return Failure(reason=PAST_DEADLINE if past else reason, retryable=not past)


def _refused(response: http.client.HTTPResponse) -> Failure:
    """The failure an answer other than the bytes asked for gives: by its status, a 429 or a 5xx retryable with the
    wait in seconds it asks for."""
    status, asked = response.status, response.getheader("Retry-After", "")
    transient = status == http.HTTPStatus.TOO_MANY_REQUESTS or status >= http.HTTPStatus.INTERNAL_SERVER_ERROR
    seconds = float(asked) if asked.isascii() and asked.isdigit() else None
    return Failure(reason=f"http_{status}", retryable=transient, retry_after_s=seconds)


def _wait_s(failure: Failure, attempt: int) -> float:
    """The seconds before GET `attempt` + 1: what the answer asked for, else a full-jitter backoff."""
    if failure.retry_after_s is not None:
        return failure.retry_after_s
    return random.uniform(0.0, min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2**attempt))  # noqa: S311  # why: jitter, no secret
