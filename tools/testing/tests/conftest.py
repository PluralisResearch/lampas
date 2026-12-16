"""The stand-ins the operator command's tests share: the vast CLI, a one-commit repository a run ships from, a recorded
offer the rental rule passes, and a PATH that holds no real vast CLI.

The stand-ins are `stand_in.py`, one program each test links a name to. The stand-in CLI answers as vast CLI 1.5.1
does at these calls, over a file of instance records with the fields of
`vastai show instance`: `show instance ID` prints one, `show instances --limit` prints a page of them as the API
answers it, and `destroy instance ID -y` removes one and prints nothing, since 1.5.1's destroy command drops the API's
reply
(`vastai/cli/commands/instances.py`, `destroy__instance`). `search offers` prints the offers in its `offers.json`
on a machine the query's `machine_id notin [..]` doesn't name, as vast leaves them out, and `create instance` adds
the record in its `created.json` under the label the call gives and prints the new contract. A
record's `lag` makes that many listings omit it while it still exists, as a lagging listing does, its `show_fails`
makes `show instance` fail as an unavailable API does, its `destroy_fails` fails that many destroy calls, and its
`destroy_stops` sends the command a SIGTERM at each destroy call, as an operator's stop that lands then.

`start_hub` is a stand-in for the Hugging Face Hub on localhost, for the checkpoint fetch's tests and the box script's.
It answers HEAD and GET of `/<repo>/resolve/<revision>/<name>` as the Hub does for a file of a repository at a
revision, with the commit, the ETag and the size in the headers huggingface_hub's client reads, and 404 for any other
path, and it records every request it served. A GET of a file it throttles is answered 429 with a Retry-After, as the
Hub answers a client past its rate limit, and every request for a file it loops is redirected to that file's own URL,
a loop huggingface_hub's client gives up on with TooManyRedirects.

`start_store` is a stand-in for the weights store on localhost, for the publisher's tests and the links'. It answers
presigned GET, HEAD and PUT requests path-style, `/<bucket>/<prefix><key>`, as R2's S3 API does, a GET with a
`bytes=a-b` range by those bytes alone with status 206: it refuses with 403 a
request whose Signature Version 4 query signature is not valid for its method, path and signed headers, an expired one,
and one that carries an unsigned x-amz header; it refuses with 400 a PUT whose body's SHA-256 is not its
`x-amz-checksum-sha256`, and stores that digest beside the object; it refuses with 412 a PUT carrying
`if-none-match: *` when an object is already under its key, checking and storing in one step as R2 does, so of two
such PUTs at once one stores; and a HEAD with `x-amz-checksum-mode: ENABLED` answers with the digest. Every HEAD gives
the object's ETag, the MD5 of a single PUT's bytes. It answers a multipart upload as R2 does
(developers.cloudflare.com/r2/objects/multipart-objects/): a POST with `uploads` starts one and answers its id; a PUT
with a part number and the upload's id stores a part and answers its MD5 as the ETag, refused 400 unless its bytes have
the MD5 its `content-md5` gives; and a POST with the upload's id completes it from the parts its body lists, refused
400 when a listed ETag is not its part's MD5, the parts are not numbered from 1 in order, or a part but the last is
under 5 MiB or not the first part's size, and 412 under `if-none-match: *` when an object is already under the key.
The object a completion makes keeps no SHA-256, and its ETag is the MD5 of its parts' MD5s, a hyphen and their count.

`bystander` is a process whose command line names a folder the test gives it while it is not the test's child, as a
`tail -f` of a file there would be, for the tests whose kills must reach only their own processes.

The fixtures that write these stand-ins out, beside `cli_name` and `unused_port`, are shared with the CLI's tests
(`pluralis.testing.fixtures`).
"""

import base64
import contextlib
import hashlib
import hmac
import itertools
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import override
from urllib.parse import parse_qsl, quote, unquote

import pytest

from pluralis.testing.fixtures import (
    box_home,
    catalog_url,
    cli_name,
    cloud_accounts,
    gcp_project,
    kept_program,
    port_slots,
    program,
    repository,
    stand_in,
    unused_port,
)

# why: pytest takes the fixtures a conftest's namespace holds, so the shared ones serve every test below it
__all__ = [
    "box_home",
    "catalog_url",
    "cli_name",
    "cloud_accounts",
    "gcp_project",
    "kept_program",
    "port_slots",
    "program",
    "repository",
    "stand_in",
    "unused_port",
]


@pytest.fixture
def offer() -> dict[str, object]:
    """The recorded RTX 5090 search record the rental rule reads (`pluralis.cli.rental`), with a documentation
    address and its host's rental ending a month after the test starts, so it outlasts any deadline a test gives; the
    rule passes it for one hour under a 1 USD ceiling."""
    return {
        "id": 52190818,
        "machine_id": 144963,
        "host_id": 406325,
        "gpu_name": "RTX 5090",
        "num_gpus": 1,
        "gpu_ram": 32607,
        "cuda_max_good": 13.0,
        "dph_total": 0.46898148148148144,
        "disk_space": 434.0,
        "reliability2": 0.9978408,
        "inet_down": 601.4,
        "inet_down_cost": 0.005208333333333333,
        "verification": "verified",
        "rentable": True,
        "rented": False,
        "direct_port_count": 98,
        "geolocation": "South Korea, KR",
        "public_ipaddr": "203.0.113.7",
        "end_date": time.time() + 30 * 86400.0,
    }


@pytest.fixture
def no_vast_cli_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """PATH without any folder where a lookup finds a vastai, or the uvx that runs one where none is found, so no test
    reaches a real vast CLI; the vast key is a stand-in that the stand-in CLI never reads."""
    folders = os.environ.get("PATH", "").split(os.pathsep)
    kept = [folder for folder in folders if not any(shutil.which(cli, path=folder) for cli in ("vastai", "uvx"))]
    monkeypatch.setenv("PATH", os.pathsep.join(kept))
    monkeypatch.setenv("VAST_API_KEY", "stand-in")


# why: a helper of the test's own starts the bystander, so the bystander's parent is never the test's process
BYSTANDER = """
import os
import subprocess
import sys

child = subprocess.Popen((sys.executable, "-c", "import time; time.sleep(60)", os.environ["BYSTANDER_FOLDER"]))
print("started", flush=True)
child.wait()
"""


@pytest.fixture
def bystander() -> Iterator[Callable[[Path], subprocess.Popen[bytes]]]:
    """Start, for a folder, a helper process in a session of its own whose child, the bystander, sleeps with the
    folder's path in its command line, once the bystander has started; the helper runs while the bystander does, and
    both are killed, by the helper's session, when the test ends."""
    helpers: list[subprocess.Popen[bytes]] = []

    def start(folder: Path) -> subprocess.Popen[bytes]:
        helper = subprocess.Popen(
            (sys.executable, "-c", BYSTANDER),
            env=os.environ | {"BYSTANDER_FOLDER": str(folder)},
            stdout=subprocess.PIPE,
            start_new_session=True,
        )
        helpers.append(helper)
        assert helper.stdout is not None
        helper.stdout.readline()
        return helper

    yield start
    for helper in helpers:
        # why: the helper, not yet reaped, keeps its pid and so its session's id; a bystander a faulty kill reached has
        # taken the helper with it, leaving no process in the session to signal
        with contextlib.suppress(ProcessLookupError):
            os.killpg(helper.pid, signal.SIGKILL)
        helper.communicate()


# units: seconds between the stand-in's looks for its stop, so a test ends soon after its last request
POLL_S = 0.02
# units: seconds a stalled answer goes on at most, far past any test's deadline
STALL_S = 30.0


@dataclass
class Hub:
    """The stand-in's address, the files it serves under `repo` at `revision` by name, and the requests it served as
    (method, file name) pairs."""

    repo: str
    revision: str
    served: dict[str, bytes]
    throttled: dict[str, int] = field(default_factory=dict[str, int])
    looped: frozenset[str] = frozenset()
    url: str = ""
    requests: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])

    def gets(self) -> list[str]:
        """The file names the stand-in served a GET for."""
        return [name for method, name in self.requests if method == "GET"]


def handler(hub: Hub) -> type[BaseHTTPRequestHandler]:
    """The request handler that answers as the Hub's resolve endpoint for `hub`'s files."""

    class Resolve(BaseHTTPRequestHandler):
        def do_HEAD(self) -> None:
            self.answer(body=False)

        def do_GET(self) -> None:
            self.answer(body=True)

        def answer(self, *, body: bool) -> None:
            prefix = f"/{hub.repo}/resolve/{hub.revision}/"
            name = unquote(self.path.removeprefix(prefix)) if self.path.startswith(prefix) else self.path
            hub.requests.append((self.command, name))
            data = hub.served.get(name)
            if name in hub.looped:
                self.send_response(302)
                self.send_header("Location", self.path)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if body and name in hub.throttled:
                self.send_response(429)
                self.send_header("Retry-After", str(hub.throttled[name]))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if data is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("X-Repo-Commit", hub.revision)
            self.send_header("ETag", f'"{hashlib.sha256(data).hexdigest()}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if body:
                self.wfile.write(data)

    return Resolve


type StartHub = Callable[..., Hub]


@pytest.fixture
def start_hub() -> Iterator[StartHub]:
    """Start a stand-in Hub on a free localhost port serving the given files of `repo` at `revision`; every one a test
    starts is stopped when the test ends."""
    servers: list[tuple[ThreadingHTTPServer, threading.Thread]] = []

    def start(
        served: dict[str, bytes],
        *,
        repo: str,
        revision: str,
        throttled: dict[str, int] | None = None,
        looped: frozenset[str] = frozenset(),
    ) -> Hub:
        hub = Hub(repo=repo, revision=revision, served=served, throttled=throttled or {}, looped=looped)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler(hub))
        hub.url = f"http://127.0.0.1:{server.server_address[1]}"
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL_S}, daemon=True)
        thread.start()
        servers.append((server, thread))
        return hub

    yield start
    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join()


# why: the stand-in object store checks a presigned request as Signature Version 4 specifies, written here from the
# specification apart from pluralis.testing.links, so a link the signer gets wrong is refused as the store refuses it
_V4_TIMESTAMP = "%Y%m%dT%H%M%SZ"
_V4_REQUIRED = ("X-Amz-Algorithm", "X-Amz-Credential", "X-Amz-Date", "X-Amz-Expires", "X-Amz-SignedHeaders")
# units: bytes, R2's least size of a multipart upload's part, every one but the last
_MIN_PART_BYTES = 5 * 2**20
# why: one part a completion's body lists, as S3 writes it, its ETag quoted or bare
_LISTED_PART = re.compile(rb'<Part><PartNumber>([0-9]{1,5})</PartNumber><ETag>"?([0-9a-f]{32})"?</ETag></Part>')


@dataclass
class StoreStandIn:
    """A stand-in for the weights store's S3 API on localhost: its bucket and prefix, the secret of each key id it
    knows and the ids that may write, the objects it holds by store-relative key with the SHA-256 each was stored with
    (base64, as the store's checksum header gives it), and every request it answered as (method, key, status). `fail`
    answers a (method, key) with a status instead, once per listed count; `lose` answers a PUT of a key 200 and stores
    nothing; `held` keeps each request of a (method, key) waiting at its barrier until as many as the barrier's parties
    have come, so they are answered together; `stalled` answers a PUT of a key with interim 100 Continue lines and
    never a final answer, and `trickled` with a final 200 that closes the connection and a body it never finishes,
    each noting the key in `stalling`; `head_headers` replaces headers of a HEAD answer for a key; and `canned` answers
    a (method, key) it would serve with those bytes as they stand, once, a PUT's body stored first, and then closes the
    connection, or stops once the client hangs up before it has them all. `etags` holds each object's ETag, and
    `uploads` each multipart upload not yet completed, by id, with its key and the parts it holds by number."""

    bucket: str
    prefix: str
    secrets: dict[str, str]
    url: str = ""
    objects: dict[str, bytes] = field(default_factory=dict[str, bytes])
    checksums: dict[str, str] = field(default_factory=dict[str, str])
    requests: list[tuple[str, str, int]] = field(default_factory=list[tuple[str, str, int]])
    fail: dict[tuple[str, str], list[int]] = field(default_factory=dict[tuple[str, str], list[int]])
    lose: set[str] = field(default_factory=set[str])
    held: dict[tuple[str, str], threading.Barrier] = field(default_factory=dict[tuple[str, str], threading.Barrier])
    stalled: set[str] = field(default_factory=set[str])
    trickled: set[str] = field(default_factory=set[str])
    stalling: list[str] = field(default_factory=list[str])
    head_headers: dict[str, dict[str, str]] = field(default_factory=dict[str, dict[str, str]])
    canned: dict[tuple[str, str], bytes] = field(default_factory=dict[tuple[str, str], bytes])
    etags: dict[str, str] = field(default_factory=dict[str, str])
    uploads: dict[str, tuple[str, dict[int, bytes]]] = field(default_factory=dict[str, tuple[str, dict[int, bytes]]])
    started: Iterator[int] = field(default_factory=lambda: itertools.count(1))
    lock: threading.Lock = field(default_factory=threading.Lock)

    def answered(self, method: str) -> list[str]:
        """The keys of the requests of `method` the stand-in answered with a success."""
        return [key for asked, key, status in self.requests if asked == method and status < 300]


def _v4_encode(text: str) -> str:
    return quote(text, safe="-_.~")


def _v4_refusal(store: StoreStandIn, method: str, raw_path: str, query: str, headers: dict[str, str]) -> int | None:
    """The status a presigned request is refused with, 403, or None when its signature is valid, unexpired, and every
    x-amz header it carries is signed."""
    params = dict(parse_qsl(query, keep_blank_values=True))
    if any(name not in params for name in (*_V4_REQUIRED, "X-Amz-Signature")):
        return 403
    scope_parts = params["X-Amz-Credential"].split("/")
    if len(scope_parts) != 5:
        return 403
    key_id, date, region, service, terminal = scope_parts
    secret = store.secrets.get(key_id)
    stamp = datetime.strptime(params["X-Amz-Date"], _V4_TIMESTAMP).replace(tzinfo=UTC)
    expired = datetime.now(UTC) > stamp + timedelta(seconds=int(params["X-Amz-Expires"]))
    if secret is None or expired or (service, terminal) != ("s3", "aws4_request") or date != params["X-Amz-Date"][:8]:
        return 403
    names = params["X-Amz-SignedHeaders"].split(";")
    unsigned = [name for name in headers if name.startswith("x-amz-") and name not in names]
    if unsigned or any(name not in headers for name in names):
        return 403
    canonical_query = "&".join(
        f"{_v4_encode(name)}={_v4_encode(value)}"
        for name, value in sorted(params.items())
        if name != "X-Amz-Signature"
    )
    canonical_headers = "".join(f"{name}:{headers[name].strip()}\n" for name in names)
    request = f"{method}\n{raw_path}\n{canonical_query}\n{canonical_headers}\n{';'.join(names)}\nUNSIGNED-PAYLOAD"
    scope = f"{date}/{region}/s3/aws4_request"
    to_sign = f"AWS4-HMAC-SHA256\n{params['X-Amz-Date']}\n{scope}\n{hashlib.sha256(request.encode()).hexdigest()}"
    signing = f"AWS4{secret}".encode()
    for part in (date, region, "s3", "aws4_request"):
        signing = hmac.new(signing, part.encode(), hashlib.sha256).digest()
    expected = hmac.new(signing, to_sign.encode(), hashlib.sha256).hexdigest()
    return None if hmac.compare_digest(expected, params["X-Amz-Signature"]) else 403


class StoreHandler(BaseHTTPRequestHandler):
    """The request handler that answers as the store's S3 API for its class's `store`, one subclass per stand-in."""

    store: StoreStandIn

    def do_GET(self) -> None:
        self.answer("GET")

    def do_HEAD(self) -> None:
        self.answer("HEAD")

    def do_PUT(self) -> None:
        self.answer("PUT")

    def do_POST(self) -> None:
        self.answer("POST")

    def answer(self, method: str) -> None:
        store = self.store
        raw_path, _, query = self.path.partition("?")
        root = f"/{store.bucket}/{store.prefix}"
        key = unquote(raw_path.removeprefix(root)) if raw_path.startswith(root) else raw_path
        headers = {name.lower(): value for name, value in self.headers.items()}
        body = self.rfile.read(int(headers.get("content-length", "0"))) if method in {"PUT", "POST"} else b""
        upload = {name: value for name, value in parse_qsl(query, keep_blank_values=True) if name[:6] != "X-Amz-"}
        barrier = store.held.get((method, key))
        if barrier is not None:
            barrier.wait()
        if method == "PUT" and key in store.stalled | store.trickled:
            store.stalling.append(key)
            if key in store.stalled:
                self.stall(b"", b"HTTP/1.1 100 Continue\r\n\r\n")
            else:
                self.stall(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 1000000\r\n\r\n", b"0")
            return
        refused = _v4_refusal(store, method, raw_path, query, headers)
        planned = store.fail.get((method, key))
        if refused is None and planned:
            refused = planned.pop(0)
        if refused is None and method == "POST":
            self.multipart(key, upload, body, headers)
            return
        if refused is None and method == "PUT":
            refused = self.put_part(upload, body, headers) if "uploadId" in upload else self.put(key, body, headers)
        if refused is not None:
            self.finish_with(method, key, refused)
            return
        canned = store.canned.pop((method, key), None)
        if canned is not None:
            status = int(canned[: canned.index(b"\r\n")].split()[1])
            self.record(method, key, status)
            self.close_connection = True
            # boundary: a client that refuses the answer part way hangs up, and the rest has nowhere to go
            with contextlib.suppress(OSError):
                self.wfile.write(canned)
            return
        self.serve(method, key, headers, body)

    def record(self, method: str, key: str, status: int) -> None:
        with self.store.lock:
            self.store.requests.append((method, key, status))

    def put(self, key: str, body: bytes, headers: dict[str, str]) -> int | None:
        digest = base64.b64encode(hashlib.sha256(body).digest()).decode()
        if "x-amz-checksum-sha256" in headers and headers["x-amz-checksum-sha256"] != digest:
            return 400
        with self.store.lock:
            if headers.get("if-none-match") == "*" and key in self.store.objects:
                return 412
            if key not in self.store.lose:
                self.store.objects[key], self.store.checksums[key] = body, digest
                self.store.etags[key] = hashlib.md5(body, usedforsecurity=False).hexdigest()
        return None

    def put_part(self, upload: dict[str, str], body: bytes, headers: dict[str, str]) -> int | None:
        """Store a part of the upload `upload` names, or the status it is refused with: 404 for an upload the store
        never started or has completed, and 400 for a part number out of 1 to 10,000 or bytes whose MD5 is not the
        one `content-md5` gives."""
        md5 = base64.b64encode(hashlib.md5(body, usedforsecurity=False).digest()).decode()
        number = upload.get("partNumber", "")
        if not (number.isdigit() and 1 <= int(number) <= 10_000) or headers.get("content-md5", md5) != md5:
            return 400
        with self.store.lock:
            started = self.store.uploads.get(upload["uploadId"])
            if started is None:
                return 404
            started[1][int(number)] = body
        return None

    def multipart(self, key: str, upload: dict[str, str], body: bytes, headers: dict[str, str]) -> None:
        """Start a multipart upload of `key`, answering its id, or complete the one `upload` names from the parts
        its body lists, answering 200 once the object is stored."""
        if set(upload) == {"uploads"}:
            with self.store.lock:
                upload_id = f"upload-{next(self.store.started)}"
                self.store.uploads[upload_id] = (key, {})
            self.reply("POST", key, f"<InitiateMultipartUploadResult><UploadId>{upload_id}</UploadId>".encode())
            return
        with self.store.lock:
            status = self.complete(key, upload.get("uploadId", ""), body, headers)
        if status is None:
            self.reply("POST", key, b"<CompleteMultipartUploadResult></CompleteMultipartUploadResult>")
        else:
            self.finish_with("POST", key, status)

    def complete(self, key: str, upload_id: str, body: bytes, headers: dict[str, str]) -> int | None:
        """Make `key`'s object from the parts of `upload_id` its completion lists, with the lock held, or the status
        it is refused with."""
        started = self.store.uploads.get(upload_id)
        listed = [(int(number), md5.decode()) for number, md5 in _LISTED_PART.findall(body)]
        if started is None or started[0] != key:
            return 404
        parts = [started[1].get(number, b"") for number, _ in listed]
        same_size = all(len(part) == len(parts[0]) >= _MIN_PART_BYTES for part in parts[:-1])
        md5s = [hashlib.md5(part, usedforsecurity=False).hexdigest() for part in parts]
        if not listed or [number for number, _ in listed] != list(range(1, len(listed) + 1)) or not same_size:
            return 400
        if md5s != [md5 for _, md5 in listed]:
            return 400
        if headers.get("if-none-match") == "*" and key in self.store.objects:
            return 412
        joined = hashlib.md5(b"".join(bytes.fromhex(md5) for md5 in md5s), usedforsecurity=False).hexdigest()
        self.store.objects[key], self.store.etags[key] = b"".join(parts), f"{joined}-{len(parts)}"
        self.store.checksums.pop(key, None)
        del self.store.uploads[upload_id]
        return None

    def reply(self, method: str, key: str, body: bytes) -> None:
        """Answer 200 with `body`."""
        self.record(method, key, 200)
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def serve(self, method: str, key: str, headers: dict[str, str], body: bytes = b"") -> None:
        """Answer a GET or HEAD with the object under `key`, or a PUT the store took, with its bytes' MD5 as the
        ETag."""
        store = self.store
        data = store.objects.get(key) if method != "PUT" else b""
        if data is None:
            self.finish_with(method, key, 404)
            return
        asked = headers.get("range", "") if method == "GET" else ""
        if asked:
            first, last = map(int, asked.removeprefix("bytes=").split("-"))
            data = data[first : last + 1]
        status = 206 if asked else 200
        self.record(method, key, status)
        self.send_response(status)
        sent = {"Content-Length": str(len(data) if method != "PUT" else 0)}
        if method == "PUT":
            sent["ETag"] = f'"{hashlib.md5(body, usedforsecurity=False).hexdigest()}"'
        if method == "HEAD" and key in store.etags:
            sent["ETag"] = f'"{store.etags[key]}"'
        if method == "HEAD" and headers.get("x-amz-checksum-mode") == "ENABLED" and key in store.checksums:
            sent["x-amz-checksum-sha256"] = store.checksums[key]
        for name, value in (sent | store.head_headers.get(key, {}) if method == "HEAD" else sent).items():
            self.send_header(name, value)
        self.end_headers()
        if method == "GET":
            self.wfile.write(data)

    def stall(self, opening: bytes, piece: bytes) -> None:
        """Answer with `opening`, then `piece` once each POLL_S and never the answer's end, until the client goes or
        STALL_S passes."""
        self.close_connection = True
        ends = time.monotonic() + STALL_S
        sent = opening
        while time.monotonic() < ends:
            try:
                self.wfile.write(sent)
            except OSError:
                return
            sent = piece
            time.sleep(POLL_S)

    def finish_with(self, method: str, key: str, status: int) -> None:
        self.record(method, key, status)
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    @override
    def log_message(self, format: str, *args: object) -> None:
        """Nothing: a request line holds the link's signature, which no test's output may show."""


type StartStore = Callable[..., StoreStandIn]


@pytest.fixture
def start_store() -> Iterator[StartStore]:
    """Start a stand-in store on a free localhost port for `bucket` under `prefix`, knowing the keys `secrets` names;
    every one a test starts is stopped when the test ends."""
    servers: list[tuple[ThreadingHTTPServer, threading.Thread]] = []

    def start(*, bucket: str = "test-bucket", prefix: str = "", secrets: dict[str, str]) -> StoreStandIn:
        store = StoreStandIn(bucket=bucket, prefix=prefix, secrets=secrets)
        server = ThreadingHTTPServer(("127.0.0.1", 0), type("S3", (StoreHandler,), {"store": store}))
        store.url = f"http://127.0.0.1:{server.server_address[1]}"
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL_S}, daemon=True)
        thread.start()
        servers.append((server, thread))
        return store

    yield start
    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join()
