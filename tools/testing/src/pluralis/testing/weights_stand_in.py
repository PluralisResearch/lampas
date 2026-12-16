"""A stand-in for the public weights store and the Hugging Face Hub on localhost, for the stage fetch's tests
(`pluralis.engine.fetch`): each object by its path, answered by one `bytes=a-b` range, and a Hub resolve path by a
redirect to its CDN copy, `/cdn/` and the file's name, as the Hub answers. A path's status in `statuses` answers
instead, with a zero Retry-After so a test waits for nothing; `throttled` answers one range of a path 429 once with
Retry-After 1; `endless` gives a redirect a body that never ends, and `dripping` sends one range of a path one byte at
a time without end on a connection it then closes, each ending when the client hangs up or DRIP_S passes; a path it
doesn't hold is a 404. Before it answers a path in `before`, it calls that path's function and keeps its result in
`observed`. Each request it answered is in `asked`, as (path, range), with its time on the monotonic clock in `times`,
and each client address that sent one in `peers`. The connection persists, as the store's and the Hub's do. Given a
TLS context, `serving` answers over HTTPS with that context's certificate, as the public store does.
`served` puts a checkpoint's folder behind it in the Hub's layout and in the store's at the keys the publisher writes
(`pluralis.testing.weights_manifest`), so a fetch test passes only where the fetch reads what a publish wrote, and
`fetched` runs the stage fetch against it.
"""

import hashlib
import json
import ssl
import sys
import threading
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final, cast, override

from pluralis.engine.fetch import fetch_stage
from pluralis.engine.plugins.checkpoint import Checkpoint
from pluralis.telemetry.sink import EVENTS_FILE, open_sink
from pluralis.testing.weights_manifest import encode_manifest, file_key, manifest_for, manifest_key, revision_folder

# units: seconds a never-ending answer goes on, far past any test's deadline, and between two of its writes
DRIP_S, DRIP_PAUSE_S = 30.0, 0.05
# units: seconds between two looks of the serving thread at its stop
POLL_S: Final = 0.01
# units: bytes of a test's ranges and manifest chunks, so each of a small checkpoint's files spans several
RANGE_BYTES: Final = 64 * 1024
# units: ranges in flight in a test's fetch
WORKERS: Final = 4


class StandInServer(ThreadingHTTPServer):
    """The stand-in's server and the state its handler answers from, which a test changes to plant a fault."""

    def __init__(self, objects: Mapping[str, bytes]) -> None:
        super().__init__(("127.0.0.1", 0), StandInHandler)
        self.objects = dict(objects)
        self.statuses: dict[str, int] = {}
        self.throttled: set[tuple[str, str]] = set()
        self.endless: set[str] = set()
        self.dripping: set[tuple[str, str]] = set()
        self.before: dict[str, Callable[[], object]] = {}
        self.observed: list[object] = []
        self.asked: list[tuple[str, str]] = []
        self.times: list[float] = []
        self.peers: set[tuple[str, int]] = set()

    @property
    def url(self) -> str:
        """The stand-in's base URL."""
        return f"http://127.0.0.1:{self.server_address[1]}"

    @override
    def handle_error(self, request: object, client_address: object) -> None:
        """A client that hangs up on a never-ending answer ends it; any other error is reported as the base does."""
        if not isinstance(sys.exception(), OSError):
            super().handle_error(request, client_address)  # pyright: ignore[reportArgumentType]  # why: the base's own


class StandInHandler(BaseHTTPRequestHandler):
    """The stand-in's answers, as the module says."""

    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        """Answer one GET from the server's state."""
        served = cast("StandInServer", self.server)
        asked = self.headers.get("Range", "")
        served.asked.append((self.path, asked))
        served.times.append(time.monotonic())
        served.peers.add(self.client_address)
        if (look := served.before.get(self.path)) is not None:
            served.observed.append(look())
        data = served.objects.get(self.path)
        if (self.path, asked) in served.throttled:
            served.throttled.remove((self.path, asked))
            self._status(429, "1")
        elif data is None or self.path in served.statuses:
            self._status(served.statuses.get(self.path, 404), "0")
        elif "/resolve/" in self.path:
            endless = self.path in served.endless
            self.send_response(302)
            self.send_header("Location", "/cdn/" + self.path.rsplit("/", 1)[-1])
            self.send_header("Content-Length", str(2**40 if endless else 0))
            self.end_headers()
            if endless:
                self._drip(b"x" * 4096)
        else:
            first, last = map(int, asked.removeprefix("bytes=").split("-")) if asked else (0, len(data) - 1)
            body = data[first : last + 1]
            dripping = (self.path, asked) in served.dripping
            self.send_response(206 if asked else 200)
            self.send_header("Content-Length", str(len(body)))
            if dripping:
                self.send_header("Connection", "close")
            self.end_headers()
            if dripping:
                self._drip(body[:1])
            else:
                self.wfile.write(body)

    def _status(self, status: int, retry_after: str) -> None:
        self.send_response(status)
        self.send_header("Retry-After", retry_after)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _drip(self, part: bytes) -> None:
        """Write `part` over and over until DRIP_S passes; a client that hangs up first ends it with an OSError."""
        ends = time.monotonic() + DRIP_S
        while time.monotonic() < ends:
            self.wfile.write(part)
            self.wfile.flush()
            time.sleep(DRIP_PAUSE_S)

    @override
    def log_message(self, format: str, *args: object) -> None:  # why: the base class's own name
        del format, args


@contextmanager
def serving(objects: Mapping[str, bytes], tls: ssl.SSLContext | None = None) -> Generator[StandInServer]:
    """A stand-in holding `objects` by path, serving until the block ends, over HTTPS with `tls`'s certificate when it
    is given; a client reaches that one by the name its certificate is for, not by `url`."""
    server = StandInServer(objects)
    if tls is not None:
        server.socket = tls.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL_S}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@dataclass(frozen=True, slots=True, kw_only=True)
class Sources:
    """A stand-in serving a checkpoint: the server, the store's and the Hub's base URLs on it, the path prefix of each
    one's files of the checkpoint, and the SHA-256 of the manifest beside the store's."""

    server: StandInServer
    store: str
    hub: str
    store_path: str
    hub_path: str
    manifest_sha256: str


@contextmanager
def served(folder: Path, checkpoint: Checkpoint) -> Generator[Sources]:
    """The checkpoint's files in `folder` in the store under `/store/` at the publisher's keys, with its manifest at
    RANGE_BYTES chunks, and in the Hub's layout, each resolve path redirected to its `/cdn/` copy, on a stand-in
    serving until the block ends."""
    manifest = encode_manifest(manifest_for(checkpoint, folder, licence="mit", chunk_bytes=RANGE_BYTES))
    repo, revision = checkpoint.repo, checkpoint.revision
    store_path = f"/store/{revision_folder(repo, revision)}"
    hub_path = f"/hub/{repo}/resolve/{revision}/"
    files = {path.name: path.read_bytes() for path in folder.iterdir()}
    objects = {f"/store/{file_key(repo, revision, name)}": data for name, data in files.items()}
    objects |= {hub_path + name: b"" for name in files} | {f"/cdn/{name}": data for name, data in files.items()}
    objects |= {f"/store/{manifest_key(repo, revision)}": manifest}
    with serving(objects) as server:
        yield Sources(
            server=server,
            store=f"{server.url}/store",
            hub=f"{server.url}/hub",
            store_path=store_path,
            hub_path=hub_path,
            manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        )


def fetched(
    sources: Sources, checkpoint: Checkpoint, model_id: str, layers: range, work: Path, deadline_s: float
) -> tuple[list[str], list[dict[str, object]]]:
    """The files a fetch of the stage holding `layers` of `model_id` into `work / fetched`, from `sources` within
    `deadline_s`, missed, and its record's events, read from `work / record`."""
    record = work / "record" / EVENTS_FILE
    missed = fetch_stage(
        model_id,
        checkpoint,
        sources.manifest_sha256,
        layers,
        work / "fetched",
        open_sink(record),
        store=sources.store,
        hub=sources.hub,
        connections_count=WORKERS,
        range_bytes=RANGE_BYTES,
        deadline_s=deadline_s,
    )
    return missed, [cast("dict[str, object]", json.loads(line)) for line in record.read_text().splitlines()]
