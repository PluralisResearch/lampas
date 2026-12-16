"""The store client (PUBLISH-1, PUBLISH-7): what one client keeps of a connection once a failure has closed it, and how
a stop reaches its TLS handshake, against the stand-in store and a listener that hangs up, both on localhost.

The stand-in (`conftest.py`) checks each presigned request's signature and answers a failure planned for its key in
place of the object; the key needs no object behind it.
"""

import contextlib
import gc
import http.client
import secrets
import socket
import ssl
import subprocess
import sys
import threading
from collections.abc import Iterator
from datetime import UTC, datetime

import msgspec
import pytest

from pluralis.testing.links import Credential, Link, Method, Store, Wanted, sign_links
from pluralis.testing.transfers import Client, TransferError

PREFIX = "weights/"
KEY = "blobs/sha256/" + "0" * 64
# units: seconds a test's links live, far past any test's run
LIFE_S = 3600
# units: failed requests a test sends through one client, enough that a client keeping one object per failure is
# plain against any other object of the kind the process holds
FAILURES = 50
# units: seconds a client's process may take to end once stopped, far past what a connect on localhost needs
END_S = 10.0


@pytest.fixture
def write_key() -> Credential:
    """A key made for this run, the shape of R2's."""
    return Credential(key_id=secrets.token_hex(16), secret=secrets.token_hex(32))


@pytest.fixture
def store(start_store, write_key):
    """A stand-in store for the bucket under PREFIX that knows the write key."""
    return start_store(prefix=PREFIX, secrets={write_key.key_id: write_key.secret})


def alive(kind: type) -> int:
    """The objects of `kind` this process holds once its garbage is collected, found by their type, which reads
    no attribute of theirs as isinstance does."""
    gc.collect()
    return sum(issubclass(type(found), kind) for found in gc.get_objects())


def link_to(endpoint: str, write_key: Credential, method: Method) -> Link:
    """A link for `method` on KEY at `endpoint`, signed with the write key."""
    place = Store(endpoint=endpoint, bucket="test-bucket", prefix=PREFIX)
    return sign_links(
        place, write_key, [Wanted(method=method, key=KEY, headers={})], now=datetime.now(UTC), expires_s=LIFE_S
    ).links[0]


def failed_heads(client: Client, endpoint: str, write_key: Credential) -> list[str]:
    """The fault of each of FAILURES HEADs of KEY at `endpoint` through `client`, each of which must fail."""
    link = link_to(endpoint, write_key, Method.HEAD)
    faults: list[str] = []
    for _ in range(FAILURES):
        with pytest.raises(TransferError, match=KEY) as raised:
            client.head(link)
        faults.append(raised.value.fault.value)
    return faults


@pytest.fixture
def hung_up() -> Iterator[str]:
    """A TCP server on localhost that closes every connection as it accepts it, so a TLS handshake with it fails at
    once: its https endpoint."""
    server = socket.create_server(("127.0.0.1", 0))

    def take() -> None:
        while True:
            try:
                connection, _ = server.accept()
            except OSError:
                return
            connection.close()

    thread = threading.Thread(target=take, daemon=True)
    thread.start()
    yield f"https://127.0.0.1:{server.getsockname()[1]}"
    # why: on Linux a close leaves the thread blocked in accept, and a shutdown first wakes it; macOS refuses to shut
    # down a socket that is not connected, and there the close wakes it
    with contextlib.suppress(OSError):
        server.shutdown(socket.SHUT_RDWR)
    server.close()
    thread.join()


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-1")
def test_a_client_keeps_no_connection_a_refused_answer_dropped(store, write_key):
    """FAILURES HEADs through one client, each answered 503, each fail refused, and no more HTTP connections are
    alive after them than before. A client that kept every connection a failure closed, where it finds them to stop,
    would hold one more for each refusal for as long as it runs, every retried chunk of a fetch among them."""
    store.fail[("HEAD", KEY)] = [503] * FAILURES
    client = Client()
    before = alive(http.client.HTTPConnection)

    faults = failed_heads(client, store.url, write_key)

    assert (faults, alive(http.client.HTTPConnection) <= before) == (["transfer_refused"] * FAILURES, True)


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-1")
def test_a_client_keeps_no_socket_whose_tls_handshake_failed(hung_up, write_key):
    """FAILURES HEADs through one client to an https endpoint that hangs up on every connection, so each TLS
    handshake fails, each fail, and no more TLS sockets are alive after them than before. A client that kept each
    socket whose handshake failed, where it finds them to stop, would hold one more for each failed handshake for as
    long as it runs."""
    client = Client()
    before = alive(ssl.SSLSocket)

    faults = failed_heads(client, hung_up, write_key)

    assert (faults, alive(ssl.SSLSocket) <= before) == (["transfer_failed"] * FAILURES, True)


# why: a client in a process of its own whose audit hook stops it as its connect to the endpoint starts, after its last
# check for a stop and before its TLS handshake; the process prints the fault of the request's failure, and ends in a
# traceback when any other error escapes the client
STOPPED_AT_CONNECT = """
import sys

import msgspec

from pluralis.testing.links import Link
from pluralis.testing.transfers import Client, TransferError

link = msgspec.json.decode(sys.argv[1], type=Link)
client = Client()


def stop_at_connect(event, arguments):
    if event == "socket.connect":
        client.abort()


sys.addaudithook(stop_at_connect)
try:
    client.head(link)
except TransferError as error:
    print(error.fault.value, flush=True)
"""


@pytest.mark.model
@pytest.mark.assertion("PUBLISH-7")
def test_a_client_stopped_before_its_tls_handshake_fails_the_request_by_name(hung_up, write_key):
    """A client in a process of its own, stopped as its connect to an https endpoint starts, so the stop shuts the TLS
    socket before its handshake runs, fails its HEAD as a TransferError, transfer_failed, and its process ends with
    that line and nothing on its error stream. A stop that dropped the socket's TLS session would end the handshake in
    an AttributeError, no OSError, which no caller catches, so a publish stopped there at its deadline would lose
    every file's outcome."""
    place = Store(endpoint=hung_up, bucket="test-bucket", prefix=PREFIX)
    link = sign_links(
        place, write_key, [Wanted(method=Method.HEAD, key=KEY, headers={})], now=datetime.now(UTC), expires_s=LIFE_S
    ).links[0]

    stopped = subprocess.run(
        [sys.executable, "-c", STOPPED_AT_CONNECT, msgspec.json.encode(link).decode()],
        capture_output=True,
        text=True,
        timeout=END_S,
        check=False,
    )

    assert (stopped.returncode, stopped.stdout, stopped.stderr) == (0, "transfer_failed\n", "")
