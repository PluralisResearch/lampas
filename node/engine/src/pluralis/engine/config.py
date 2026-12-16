"""The engine's own settings, each value beside the source that fixes it, and the name of the build this process runs.

Precedent: the transport's `config.rs`, which writes every setting once with its provenance, so a run can print what it
ran. These are bounds on the engine's own waits and tables, and they are not knobs, but for two: GPU_INTRA_OP_THREADS
is the knob of torch's intra-op threads in a GPU stage, and API_KEEPALIVE_S the endpoint's keep-alive cadence, each
with its home here and its entry in `contracts/knobs.toml`.
No epoch manifest, profile or request changes any of them, so they live in code, where a change is reviewed with its
new source and makes a new engine build. A value that a manifest or a profile could change is never here (the
coding-practices rule "derive, never hardcode").

The engine build is how a process names its own build, in one place. It starts with the versions of the installed
`pluralis-engine` and torch distributions, for a reader, then a digest of what fixes the bits of the rows a stage
computes, the engine's code and torch's kernels. The digest covers every Python source file of the engine package this
process imports and every file the plugins vendor (a revision's configuration and chat template), by its path in the
package and its bytes, and torch's version and wheel tags. Two trees one byte apart under one package version name two
builds, and a copy of a tree, editable or installed from a wheel, anywhere on disk, names the same one. Every stage
compares it with the manifest's `profile.engine_build` at start, and the test kit writes this value into the manifests
it builds. The name fits that field, which allows at most 128 letters, digits, dots, underscores, plus signs and
hyphens. The checkpoints a plugin loads are pinned in its source, each file by its size and SHA-256
(`plugins.deepseek_v4.checkpoints`, `plugins.qwen3_5.checkpoints`), so the build names the weights it serves as well.
Two trees that pin different files name two builds, and a stage's load refuses any file whose bytes are not the pinned
ones, so a manifest's engine build fixes every stage's weights digest, the SHA-256 over the (file name, SHA-256) pairs
of the files a stage reads (`plugins.checkpoint.weights_digest`).
"""

import hashlib
import hmac
import os
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import distribution, version
from pathlib import Path
from types import MappingProxyType
from typing import Final

# units: hex digits of the source digest kept in the build's name, 128 bits. Two different trees do not share a name by
# chance, and the versions before it keep the name well inside the field's 128 characters
_DIGEST_HEX: Final = 32
_WHEEL_TAG: Final = "Tag:"
# why: the files the plugins read from their own folder, a revision's configuration and chat template among them, which
# fix the bits a stage computes as its sources do
VENDORED: Final = Path("plugins") / "vendor"
_BYTECODE: Final = ".pyc"


@dataclass(frozen=True, slots=True, kw_only=True)
class Sourced[T]:
    """A value and the document or measurement it comes from."""

    value: T
    source: str


WAIT_POLL_S: Final = Sourced(
    value=0.1,
    source="the timeout of each blocking bridge call, so a thread sees the stop signal within a tenth of a second, "
    "while each wakeup costs one call",
)
MATMUL_THREADS: Final = Sourced(
    value=2,
    source="the threads of a stage process that run its matrix products, each with its own cuBLAS handle: the one "
    "that builds, loads and warms the stage (the composition root's caller) and the engine's worker, which serves "
    "every frame, samples, drafts and captures a slot made mid-serve; the ingress and egress threads only copy rows "
    "(`engine.Engine`, `backends.memory`)",
)
HOLD_FOR_GO_MAX_S: Final = Sourced(
    value=1_800.0,
    source="the longest hold for the launcher's go a stage accepts: the launcher sizes the hold from its slowest "
    "stage's load and warm-up, which the setup budget decided under 'a cold load against the link-open wait' puts at "
    "about 25 s to 2 min a stage; half an hour holds that budget many times over and refuses a hold that would switch "
    "the go's timeout off",
)
LINK_OPEN_TIMEOUT_S: Final = Sourced(
    value=30.0,
    source="a stage's whole wait for its successor's link to open and its predecessor's to arrive: every stage is "
    "bound before the launcher writes the manifest, and a stage builds its layers in under a second on the CPU ring, "
    "so a neighbour that has not come by then is gone",
)
REFUSAL_REPORT_S: Final = Sourced(
    value=60.0,
    source="the shortest interval between two records of one reason and source's count of connections the TLS "
    "acceptor refused while a stage waits for its predecessor, so a flood of refused connections writes one line a "
    "minute for each; the wait's last read records every count that moved",
)
LINK_CLOSE_TIMEOUT_S: Final = Sourced(
    value=9.0,
    source="the bridge's bound on a close at the production settings: up to 6 s on TCP, as tested, and up to 9 s on "
    "QUIC by its bounds (`Outbound.close`)",
)
DIGEST_QUEUE_LINES: Final = Sourced(
    value=4096,
    source="the frame digest lines that may wait for the record's writer thread, two a frame a stage relays: sixteen "
    "prefills of 32k positions in 256-position chunks, or about nine minutes of decode rounds at the reference ring's "
    "538 ms round with two sessions, about a megabyte, before a frame is counted lost instead of queued",
)
DIGEST_DRAIN_S: Final = Sourced(
    value=5.0,
    source="how long a frame digest record's close waits for its writer: a full queue of DIGEST_QUEUE_LINES lines was "
    "written in 7 ms on an M-series Mac, under 2 us a line, so a writer still busy after 5 s holds a file that takes "
    "nothing",
)
TIMING_QUEUE_LINES: Final = Sourced(
    value=4096,
    source="the frame timing lines that may wait for the record's writer thread on a test ring's stage started with "
    "--profile, one a frame: the digest record's bound, which holds about nine minutes of decode rounds at the "
    "reference ring's 538 ms round with two sessions, before a frame is counted lost instead of queued",
)
TIMING_DRAIN_S: Final = Sourced(
    value=5.0,
    source="how long a frame timing record's close waits for its writer, as DIGEST_DRAIN_S for the digest record: a "
    "full queue's lines take milliseconds to write, so a writer still busy after 5 s holds a file that takes nothing",
)
PAYLOAD_QUEUE_BYTES: Final = Sourced(
    value=64 * 2**20,
    source="the frame payload bytes that may wait for the record's writer thread on a test ring's stage: 64 MiB, "
    "about 325 width-6 V4 Flash decode frames of 196,608 bytes of rows, or 100 Qwen3.8-27B prompt chunks of 64 "
    "positions, before a frame is counted lost instead of queued",
)
PAYLOAD_DRAIN_S: Final = Sourced(
    value=30.0,
    source="how long a frame payload record's close waits for its writer: a full queue of PAYLOAD_QUEUE_BYTES "
    "written at a slow disk's 100 MB/s takes under a second, so a writer still busy after 30 s holds a file that "
    "takes nothing",
)
SERVED_CONTEXT: Final = Sourced(
    value=262_144,
    source="the most positions a served model's context holds, 256k tokens, or the model's own context where that is "
    "shorter: two sessions of it fit every stage of V4 Flash, V4 Pro and MiMo-V2.6-Pro-RL on a 96 GB card, and a "
    "benchmark's prompts of at most 8,192 tokens read what they read at a context of 8,192",
)
RESULT_DEADLINE_S: Final = Sourced(
    value=300.0,
    source="the coordinator's bound on the age of the oldest plan in flight, past which the ring has stalled and the "
    "role fails. On a WAN ring a hop can collapse under loss while it still delivers, its TCP windows down to a few "
    "segments and its rate to a few Mbit/s, so plans age while results keep arriving. The rings' box samples show "
    "such loss episodes lasting 9 to 327 s, and rings rode them out wherever their plans stayed young. The bound "
    "weighs the two costs: waiting 300 s rather than 30 on a V4 Pro ring that is really gone costs at most about 1.8 "
    "USD at its hourly price, while a live ring with no spare that ends loses the 35 to 120 USD its run has spent, "
    "since its sample can't continue on another ring",
)
STALL_NOTICE_S: Final = Sourced(
    value=RESULT_DEADLINE_S.value / 10,
    source="the age of the oldest plan in flight at which the coordinator records that its ring has stalled, a tenth "
    "of the result deadline, 30 s: no loss episode a ring rode out aged a plan that far, while a healthy ring's round "
    "takes about a second at most",
)
SEND_WAIT_S: Final = Sourced(
    value=RESULT_DEADLINE_S.value + STALL_NOTICE_S.value,
    source="the bound on one frame's send, a buffer acquired and its bytes written: the result deadline plus the "
    "stall notice, 330 s. A send starts after its plan was issued, so while plans fly the coordinator always ends a "
    "stalled ring first, and a stage's own give-up is the backstop for a coordinator that stopped; the transport's "
    "TLS user timeout (`pluralis.transport.TLS_USER_TIMEOUT_S`) is the same 330 s, so TCP ends no link the engine "
    "still waits on",
)
OUTBOX_FRAMES: Final = Sourced(
    value=2,
    source="the frames of one priority waiting for its egress thread: the link's send buffers hold the priority's "
    "credit window behind it, so two keep the thread fed while the worker computes the next, and a full outbox "
    "stops the worker, which stops the predecessor through its credit",
)
API_KEEPALIVE_S: Final = Sourced(
    value=10.0,
    source="an SSE comment every 10 s while a request waits, so a client's read timeout doesn't fire before its "
    "first token",
)
API_MAX_CONNECTIONS: Final = Sourced(
    value=8,
    source="the endpoint's open connections on the coordinator's machine: one request per member is in flight and "
    "each connection carries one request, so 8 leave a client room to retry and reconnect while any more is a process "
    "that opens connections and holds them",
)
API_HEAD_TIMEOUT_S: Final = Sourced(
    value=10.0,
    source="the time a connection has to send its whole request head, a few hundred bytes from a local client, so a "
    "connection that dribbles its head holds no slot of API_MAX_CONNECTIONS past it",
)
API_BODY_TIMEOUT_S: Final = Sourced(
    value=30.0,
    source="the time a request has to send its body, at most 4 MiB (`MAX_CHAT_REQUEST_BYTES`), 3.4 s through a "
    "tunnel at 10 Mbit/s",
)
API_SHUTDOWN_S: Final = Sourced(
    value=5.0,
    source="the endpoint's wait for its open connections at a stop: every stream ends at the coordinator's stop with "
    "an error event, so a connection still open past it is a client that stopped reading",
)
API_IDEMPOTENCY_KEYS: Final = Sourced(
    value=1024,
    source="the newest idempotency keys of admitted requests the endpoint keeps, each at most 255 bytes, so a "
    "quarter of a megabyte at most; a client retries within seconds, far inside 1,024 requests",
)
MAX_SESSIONS: Final = Sourced(
    value=2,
    source="the sessions a stage holds at once: the active one, since the coordinator runs one session at a time, "
    "and the one before it, whose state the stage holds until its release arrives",
)
GPU_INTRA_OP_THREADS: Final = Sourced(
    value=1,
    source="torch's default counts the host's CPUs, not the container's quota, so on a rented box, an EPYC 9554 "
    "under a 15.36-CPU quota, it took 128 threads and one sampler round took 7.09 s. There one thread ran a round at "
    "most 8.4% slower than 16 threads, and faster at top-p 0.95, and one count on every box keeps the float64 sums "
    "from depending on the box",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class Build:
    """A build's name and, by its path relative to the package, the SHA-256 of each vendored file's bytes as the
    name's digest read them."""

    name: str
    vendored: Mapping[str, str]


class VendoredFileError(ValueError):
    """A vendored file whose bytes are not the ones the engine build hashed at import, or that it never hashed."""

    def __init__(self, path: Path, why: str) -> None:
        super().__init__(f"vendored file {path.name} {why}")


def build_of(package: Path) -> Build:
    """The build whose engine package is the folder `package`: its name is `<engine version>+torch<torch version>+`
    followed by the first `_DIGEST_HEX` hex digits of a SHA-256 over each Python source file below `package` and each
    file the plugins vendor (`VENDORED`), in the order of its path relative to `package`, framed by that path and its
    length, then over torch's version and wheel tags; beside it, each vendored file's SHA-256 from the same read."""
    digest = hashlib.sha256()
    vendored = {path for path in (package / VENDORED).rglob("*") if path.is_file() and path.suffix != _BYTECODE}
    digests: dict[str, str] = {}
    for path in sorted({*package.rglob("*.py"), *vendored}, key=lambda found: found.relative_to(package).as_posix()):
        source, relative = path.read_bytes(), path.relative_to(package).as_posix()
        digest.update(f"{relative}\0{len(source)}\0".encode())
        digest.update(source)
        if path in vendored:
            digests[relative] = hashlib.sha256(source).hexdigest()
    torch = distribution("torch")
    # why: an editable or source install of torch has no WHEEL file, so its version alone names its build.
    tags = [line for line in (torch.read_text("WHEEL") or "").splitlines() if line.startswith(_WHEEL_TAG)]
    digest.update("\0".join((torch.version, *tags)).encode())
    name = f"{version('pluralis-engine')}+torch{torch.version}+{digest.hexdigest()[:_DIGEST_HEX]}"
    return Build(name=name, vendored=MappingProxyType(digests))


def engine_build(package: Path) -> str:
    """The name of the build whose engine package is the folder `package` (`build_of`)."""
    return build_of(package).name


_PACKAGE: Final = Path(__file__).resolve().parent
_BUILD: Final = build_of(_PACKAGE)
ENGINE_BUILD: Final = Sourced(
    value=_BUILD.name,
    source="the engine package this process imports and the torch distribution it runs: the engine's code and torch's "
    "kernels together fix the bits of the rows a stage computes",
)


def read_vendored(path: Path) -> bytes:
    """The bytes of the vendored file at `path`, read once, refused as `VendoredFileError` unless their SHA-256 is the
    one this process's engine build hashed at import, so a plugin computes with exactly the bytes its build names."""
    # why: the digest is chosen by the path asked for, normalised without following links, so a link to another
    # vendored file is held to the digest of the file it replaces
    relative = Path(os.path.abspath(path)).relative_to(_PACKAGE).as_posix()
    expected = _BUILD.vendored.get(relative)
    if expected is None:
        raise VendoredFileError(path, "is not one the engine build hashed")
    data = path.read_bytes()
    if not hmac.compare_digest(hashlib.sha256(data).hexdigest(), expected):
        raise VendoredFileError(path, "changed after the engine build hashed it")
    return data
