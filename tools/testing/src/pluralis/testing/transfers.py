"""The weights store's objects through signed links (`pluralis.testing.links`): a HEAD that reads an object's size,
SHA-256 and ETag, a PUT of a file or of one part of it, and a POST of a few bytes, which starts and completes a
multipart upload. A PUT or POST whose link signs in `if-none-match: *` is create-only: the store answers it 412 when an
object is already under the key and leaves that object as it was, which the call reports as not stored rather than as
a failure.

The client is the standard library's http.client, which writes no log line, so a link's URL, whose query carries its
signature, reaches no log through the HTTP client (httpx, the test kit's other client, logs every request's URL at
INFO). Each thread keeps one connection to the store's endpoint and opens it again after a failure, or after an answer
not read to its end. A failure is a `TransferError` naming the link's method and key and the store's status or the
error's class, never the URL or the error's message, which for a malformed request can quote the URL. Every byte of a
PUT goes from the file to the socket in blocks of BLOCK_BYTES, and what is left of an answer once its caller is done is
read into a buffer of DRAIN_BYTES, so no body is copied whole in memory and none is read further than a buffer holds,
whatever chunk size the store's answer names. A client from `client_until` is stopped by a timer at its deadline, so no
request the store never answers outlasts it.
"""

import base64
import contextlib
import http.client
import os
import re
import socket
import ssl
import stat
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO, Final
from urllib.parse import urlsplit

from pluralis.testing.links import CHECKSUM_HEADER, Link

# units: seconds a connection waits for the store on one read or write before it fails
TIMEOUT_S: Final = 60.0
# units: bytes. why: R2 takes one PUT, and copies one object, of at most 5 GiB less 5 MiB; 5 GB stays under it however
# a GB is read
SINGLE_PUT_BYTES: Final = 5 * 10**9
# units: bytes http.client reads from a file and sends at a time
BLOCK_BYTES: Final = 2**20
# units: bytes of an answer's body left after its caller read it that are read into a buffer and dropped, so the
# connection can serve the next request; an answer with more left closes its connection
DRAIN_BYTES: Final = 2**16
STATUS_OK, STATUS_MISSING, STATUS_PRECONDITION_FAILED = 200, 404, 412
STOPPED: Final = "the client was stopped, at its deadline or an interrupt"
# why: a SHA-256 in base64 is 43 characters and one `=`, as the store's checksum header gives it, and a size has at
# most 16 digits, past any object's, so its conversion meets no digit limit
_SHA256_BASE64: Final = re.compile(r"[A-Za-z0-9+/]{43}=")
_SIZE: Final = re.compile(r"[0-9]{1,16}")
# why: an ETag as S3 quotes it, the MD5 of a single PUT's or a part's bytes in hex, or a multipart object's MD5 of its
# parts' MD5s and its count of parts, `"<hex>-<n>"`
_ETAG: Final = re.compile(r'"?([0-9a-f]{32}(?:-[0-9]{1,5})?)"?')
# units: bytes of a POST's answer the caller may read: a multipart upload's start or completion, a few hundred bytes of
# XML, far under this
MAX_ANSWER_BYTES: Final = 2**16


class TransferFault(StrEnum):
    """Why a transfer through a link failed."""

    REFUSED = "transfer_refused"
    FAILED = "transfer_failed"
    SHORT = "transfer_short"


class TransferError(RuntimeError):
    """A transfer through a link that failed for `fault`; the message names the method and the key, never the URL."""

    def __init__(self, fault: TransferFault, link: Link, detail: str) -> None:
        self.fault = fault
        self.key = link.key
        super().__init__(f"{fault.value}: {link.method} {link.key}: {detail}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Stored:
    """An object the store holds: its size in bytes, the SHA-256 it was stored with, in lowercase hex, or None when
    the store kept no whole-object digest, as for a multipart object, and its ETag unquoted, or None when the store
    gave none."""

    size_bytes: int
    sha256: str | None
    etag: str | None = None


class _TLSConnection(http.client.HTTPConnection):
    """A connection to an https endpoint, its port HTTPS's when the endpoint names none. The client makes its socket
    and the TLS session on it itself (`Client._open`), so the socket is where `abort` finds it before the handshake."""

    default_port = http.client.HTTPS_PORT


class _Window:
    """The next `size_bytes` of an open file as a body http.client reads in blocks, never past them, so a part goes
    from the file to the socket without a copy of the whole part in memory."""

    def __init__(self, handle: BinaryIO, size_bytes: int) -> None:
        self._handle = handle
        self._left = size_bytes

    def read(self, size: int = -1) -> bytes:
        """At most `size` bytes, or what is left of the window when `size` is under 0, and b"" once it is spent."""
        wanted = self._left if size < 0 else min(size, self._left)
        data = self._handle.read(wanted)
        self._left -= len(data)
        return data


class Client:
    """The store's objects through signed links, one keep-alive connection per thread; `close` ends them all, and
    `abort`, from any thread, ends the requests in flight and refuses every later one. A client given `ends`, a time
    of the monotonic clock, caps each connect attempt's timeout at the time left before it."""

    def __init__(self, *, timeout_s: float = TIMEOUT_S, ends: float | None = None) -> None:
        self._timeout_s = timeout_s
        self._ends = ends
        self._local = threading.local()
        self._opened: set[http.client.HTTPConnection] = set()
        self._live: set[socket.socket] = set()
        self._lock = threading.Lock()
        self._aborted = False
        self._tls = ssl.create_default_context()

    def abort(self) -> None:
        """Stop the client: the socket of every open connection and of every request in flight is shut down, so a
        request blocked on it, in its TLS handshake or on an answer the store keeps alive with interim answers or a
        trickled body, ends at once in a TransferError, and every later request fails before it is sent. A stop
        reaches neither a name lookup nor a connect attempt in flight: the lookup ends by the OS resolver's own
        timeout and the attempt by its own, which `ends` caps (`_connect`), and no request goes out after either."""
        with self._lock:
            self._aborted = True
            for connection in self._opened:
                _shut(connection.sock)
            for sock in self._live:
                _shut(sock)

    def close(self) -> None:
        """Close every connection a thread opened."""
        with self._lock:
            for connection in self._opened:
                connection.close()
            self._opened.clear()

    def head(self, link: Link) -> Stored | None:
        """The object's size, stored SHA-256 and ETag, or None when the store holds no object under the link's key.
        An empty checksum header is read as no SHA-256, and an ETag of another shape as none."""
        with self._answer(link, body=None, length=None) as response:
            if response.status == STATUS_MISSING:
                return None
            self._expect(link, response, STATUS_OK)
            length, digest = response.getheader("Content-Length", ""), response.getheader(CHECKSUM_HEADER) or None
            if _SIZE.fullmatch(length) is None or (digest is not None and _SHA256_BASE64.fullmatch(digest) is None):
                raise TransferError(TransferFault.FAILED, link, "the store's answer gives no size or SHA-256 to read")
            tag = _ETAG.fullmatch(response.getheader("ETag", ""))
            return Stored(
                size_bytes=int(length),
                sha256=None if digest is None else base64.b64decode(digest).hex(),
                etag=None if tag is None else tag[1],
            )

    def put(self, link: Link, path: Path, size_bytes: int) -> bool:
        """Send the file at `path`, of `size_bytes`, as the link's object, with the headers the link signed in: True
        once the store holds it, False when a create-only PUT found an object already under the key. A file of another
        size is refused before a byte is sent, and a path that is not a regular file, a FIFO among them, at once, not
        waited on."""
        # why: O_NONBLOCK opens a FIFO without a writer at once, so the regular-file check refuses it; a regular file
        # reads as it would without it
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as body:
            mode = os.fstat(body.fileno()).st_mode
            if not stat.S_ISREG(mode):
                detail = f"the file is not a regular file (it is {stat.filemode(mode)})"
                raise TransferError(TransferFault.SHORT, link, detail)
            found = body.seek(0, 2)
            body.seek(0)
            if found != size_bytes:
                raise TransferError(TransferFault.SHORT, link, f"the file is {found} bytes, not {size_bytes}")
            with self._answer(link, body=body, length=size_bytes) as response:
                return self._stored(link, response)

    def put_part(self, link: Link, path: Path, offset: int, size_bytes: int) -> str | None:
        """Send `size_bytes` of the file at `path` from `offset` as one part of a multipart upload, with the headers
        the link signed in, and return the part's ETag the store answered, unquoted, or None when it gave none of the
        shape an MD5 has. A file too short for the part is refused before a byte is sent, and a path that is not a
        regular file at once."""
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as handle:
            mode = os.fstat(handle.fileno()).st_mode
            if not stat.S_ISREG(mode):
                detail = f"the file is not a regular file (it is {stat.filemode(mode)})"
                raise TransferError(TransferFault.SHORT, link, detail)
            if (found := handle.seek(0, 2)) < offset + size_bytes:
                detail = f"the file is {found} bytes, short of the part's end at {offset + size_bytes}"
                raise TransferError(TransferFault.SHORT, link, detail)
            handle.seek(offset)
            with self._answer(link, body=_Window(handle, size_bytes), length=size_bytes) as response:
                self._expect(link, response, STATUS_OK)
                tag = _ETAG.fullmatch(response.getheader("ETag", ""))
                return None if tag is None else tag[1]

    def post(self, link: Link, data: bytes) -> tuple[int, bytes]:
        """Send `data` to the link's POST, with the headers the link signed in, and return the store's status and at
        most MAX_ANSWER_BYTES of its answer: 200 with the answer, or 412 when a create-only POST found an object
        already under the key; any other status is refused."""
        with self._answer(link, body=data, length=len(data)) as response:
            if response.status == STATUS_PRECONDITION_FAILED:
                return response.status, b""
            self._expect(link, response, STATUS_OK)
            return response.status, response.read(MAX_ANSWER_BYTES)

    def put_bytes(self, link: Link, data: bytes) -> bool:
        """Send `data` as the link's object, with the headers the link signed in: True once the store holds it, False
        when a create-only PUT found an object already under the key."""
        with self._answer(link, body=data, length=len(data)) as response:
            return self._stored(link, response)

    @contextmanager
    def _answer(
        self,
        link: Link,
        *,
        body: BinaryIO | _Window | bytes | None,
        length: int | None,
    ) -> Generator[http.client.HTTPResponse]:
        """The store's answer to the link's request, what is left of its body read into a buffer of DRAIN_BYTES and
        dropped when the caller is done, so the connection serves the next request; the read goes no further than
        that buffer, whatever chunk size the answer names. A connection, TLS or protocol failure, while the connection
        is made, the request is sent or the caller reads the answer, becomes a TransferError naming the error's class,
        raised apart from that error and from any error the caller's read raised, either of which can quote the URL or
        the answer's bytes. The connection serves the thread's next request only when this answer was read to its end,
        every byte of its length, without a failure; any other is closed, so the next request opens a new one."""
        parts = urlsplit(link.url)
        headers = dict(link.headers)
        if length is not None:
            headers["Content-Length"] = str(length)
        connection: http.client.HTTPConnection | None = None
        response: http.client.HTTPResponse | None = None
        sock: socket.socket | None = None
        failure, ended = "", False
        # boundary: the store over the network; a socket, TLS or protocol failure names the link and the error's
        # class, never the error's message
        try:
            connection = self._connection(link, parts.scheme, parts.netloc)
            sock = self._open(link, connection, parts.scheme)
            connection.request(link.method, f"{parts.path}?{parts.query}", body=body, headers=headers)
            response = connection.getresponse()
            yield response
            # why: readinto fills the buffer and stops, where http.client's read takes a chunk size under 0 as a read
            # to the stream's end, or one past a C size's as a read size that overflows
            response.readinto(bytearray(DRAIN_BYTES))
            # why: http.client closes an answer whose body stops short of its length as it closes one read to its end,
            # with that length's rest still counted, and leaves the connection holding the socket that stopped
            ended = response.isclosed() and not response.length
        except (OSError, http.client.HTTPException) as error:
            failure = _named(error)
        finally:
            self._release(sock)
            if connection is not None and not ended:
                self._drop(connection, response)
        if failure:
            raise TransferError(TransferFault.FAILED, link, failure) from None

    def _stored(self, link: Link, response: http.client.HTTPResponse) -> bool:
        """Whether a PUT stored its object: 412 is a create-only PUT that found one under the key, any other answer
        but 200 is refused."""
        if response.status == STATUS_PRECONDITION_FAILED:
            return False
        self._expect(link, response, STATUS_OK)
        return True

    def _expect(self, link: Link, response: http.client.HTTPResponse, status: int) -> None:
        if response.status != status:
            detail = f"the store answered {response.status}, not {status}"
            raise TransferError(TransferFault.REFUSED, link, detail)

    def _connection(self, link: Link, scheme: str, netloc: str) -> http.client.HTTPConnection:
        """This thread's connection to the store, opened on its first request or after a failure closed it; refused
        once the client is aborted."""
        if self._aborted:
            raise TransferError(TransferFault.FAILED, link, STOPPED)
        connection: http.client.HTTPConnection | None = getattr(self._local, "connection", None)
        if connection is None:
            kind = _TLSConnection if scheme == "https" else http.client.HTTPConnection
            connection = kind(netloc, timeout=self._timeout_s, blocksize=BLOCK_BYTES)
            self._local.connection = connection
            with self._lock:
                self._opened.add(connection)
        return connection

    def _open(self, link: Link, connection: http.client.HTTPConnection, scheme: str) -> socket.socket:
        """The socket the request goes over, held where `abort` finds it: the connection's own, or one made for it, a
        TCP connection (`_connect`) and then, for https, a TLS session whose socket is held before its handshake
        starts, so a stop during the handshake ends it at once and none lets the request out."""
        sock: socket.socket | None = connection.sock
        if sock is not None:
            return self._hold(sock)
        raw = self._connect(link, connection.host, connection.port)
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if scheme != "https":
            connection.sock = raw
            return self._hold(raw)
        tls = self._tls.wrap_socket(raw, server_hostname=connection.host, do_handshake_on_connect=False)
        connection.sock = tls
        self._hold(tls)
        tls.do_handshake()
        return tls

    def _connect(self, link: Link, host: str, port: int) -> socket.socket:
        """A TCP connection to `host` at `port`, made as socket.create_connection makes one, with every attempt
        bounded: one name lookup, which only the OS resolver's own timeout bounds, then one connect attempt per address
        it gives, in its order, until one connects. Each attempt's timeout is the client's, capped at the time left
        before `ends`, and none starts once the client is stopped or `ends` has passed, so an attempt in flight at
        `ends` ends by it. The socket comes back with the client's timeout for each read and write."""
        failure = OSError("the name lookup gave no address")
        for family, kind, proto, _, address in socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM):
            timeout_s = self._connect_timeout_s()
            if timeout_s <= 0:
                raise TransferError(TransferFault.FAILED, link, STOPPED)
            sock: socket.socket | None = None
            # boundary: an address that refuses the connection, or whose attempt times out, leaves the next address
            # to try, as socket.create_connection does; the last failure is the connection's
            try:
                sock = socket.socket(family, kind, proto)
                sock.settimeout(timeout_s)
                sock.connect(address)
            except OSError as error:
                if sock is not None:
                    sock.close()
                failure = error
            else:
                sock.settimeout(self._timeout_s)
                return sock
        raise failure

    def _connect_timeout_s(self) -> float:
        """The timeout of a connect attempt that starts now: none once the client is stopped, and otherwise the
        client's timeout or the time left before `ends`, whichever is shorter."""
        if self._aborted:
            return 0.0
        if self._ends is None:
            return self._timeout_s
        return min(self._timeout_s, self._ends - time.monotonic())

    def _hold(self, sock: socket.socket) -> socket.socket:
        """The socket a request goes over, kept where `abort` finds it even after http.client hands it from the
        connection to the answer, as it does for an answer that closes the connection; shut at once when the client
        has already stopped."""
        with self._lock:
            self._live.add(sock)
            if self._aborted:
                _shut(sock)
        return sock

    def _release(self, sock: socket.socket | None) -> None:
        if sock is not None:
            with self._lock:
                self._live.discard(sock)

    def _drop(self, connection: http.client.HTTPConnection, response: http.client.HTTPResponse | None) -> None:
        """Close `connection` and its answer, when there is one, and keep nothing of either, so the thread's next
        request opens a new connection: the answer holds the socket http.client hands it with an answer that closes
        the connection, which then closes at once rather than when the answer is collected, and a socket whose TLS
        handshake failed is the connection's alone, since the request that made it never got it back."""
        with self._lock:
            self._opened.discard(connection)
            if connection.sock is not None:
                self._live.discard(connection.sock)
        if response is not None:
            response.close()
        connection.close()
        self._local.connection = None


@contextmanager
def client_until(deadline: float) -> Generator[Client]:
    """A client that stops at `deadline`, a time of the monotonic clock: a timer stops it then (`Client.abort`), so a
    request the store never answers fails by then, as does every later one, and each connect attempt's timeout is
    capped at the time left. Leaving the block cancels the timer and closes every connection."""
    client = Client(ends=deadline)
    # why: a wait past TIMEOUT_MAX makes the timer's thread raise before it stops anything
    timer = threading.Timer(min(max(0.0, deadline - time.monotonic()), threading.TIMEOUT_MAX), client.abort)
    timer.daemon = True
    timer.start()
    try:
        yield client
    finally:
        timer.cancel()
        client.close()


def _shut(sock: socket.socket | None) -> None:
    """End both directions of `sock`, when there is one, waking any thread blocked on it. A TLS socket is shut as the
    socket under its session: SSLSocket.shutdown also drops the session, and a handshake that starts after it ends in
    an AttributeError, where on the shut socket it ends in an OSError, as every other request a stop ends does."""
    if sock is not None:
        # boundary: a socket already closed, by the peer or by another thread, refuses the shutdown; nothing is left
        with contextlib.suppress(OSError):
            socket.socket.shutdown(sock, socket.SHUT_RDWR)


def _named(error: BaseException) -> str:
    """An error as its class and, for an OS error, its errno: never its message."""
    errno = getattr(error, "errno", None)
    return type(error).__name__ if errno is None else f"{type(error).__name__} (errno {errno})"
