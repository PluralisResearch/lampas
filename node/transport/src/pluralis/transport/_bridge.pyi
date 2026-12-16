"""Type stubs of the extension module built from the crate pluralis-bridge (`node/transport/crates/bridge`)."""

from collections.abc import Buffer
from typing import Literal, final, override

type PriorityName = Literal["decode", "prefill"]
type IoCause = Literal[
    "timed_out",
    "reset",
    "closed_by_peer",
    "bad_record",
    "key_refused",
    "truncated",
    "transport_error",
    "locally_closed",
    "path_refused",
    "path_left",
    "other",
]
type RefusalReason = Literal["address_refused", "unexpected_peer", "handshake_failed"]
type LinkClose = tuple[Literal["local", "peer", "protocol"], Literal["none"]] | tuple[Literal["io"], IoCause]

type LinkFault = Literal["path_outside_manifest"]

class TransportError(Exception):
    """A transport call failed: the link closed, the frame was cancelled or refused, or a link could not open."""

class LinkRefusedError(TransportError):
    """A link was refused when it started: `code` names the fault, `direction` is `outbound` from `open` and `inbound`
    from `accept`, `peer` is the peer's endpoint id and `path` the start check's record, whose `remote` is the address
    outside the set."""

    code: LinkFault
    direction: Literal["outbound", "inbound"]
    peer: str
    path: LinkPath

class WrongKeyError(TransportError):
    """A dialled TLS peer presented another key than its manifest entry names, so no byte of the link left: `address`
    is where it was dialled, `expected` the manifest's key and `presented` the key it presented, each 64 lowercase hex
    digits, `presented` None when what it presented was no Ed25519 key."""

    address: str
    expected: str
    presented: str | None

@final
class Setting:
    """A production setting of the transport as Python reads it."""

    @property
    def value(self) -> bool:
        """The setting's value."""
    @property
    def source(self) -> str:
        """The document or measurement the value comes from."""

# why: the production switch of a TLS link's decode keep-warm, `KEEP_WARM_PRODUCTION` in the transport crate
DECODE_KEEP_WARM: Setting
# units: seconds; a TLS connection's production user timeout, `TLS_PRODUCTION` in the transport crate, which the
# engine's send wait must equal
TLS_USER_TIMEOUT_S: float

@final
class LinkPath:
    """A checked QUIC link's path record as it read when it was asked for. Every address comes from the transport's one
    renderer, an IP path as `ip:port`."""

    @property
    def local(self) -> str:
        """The address the endpoint bound."""
    @property
    def remote(self) -> str:
        """The address the link started on."""
    @property
    def allowed(self) -> str:
        """The IPs the peer's manifest entry allows, canonical and joined by commas."""
    @property
    def left(self) -> str | None:
        """The address of the path outside the set that the link's watchdog closed it on; `None` while it stays on
        the set."""
    @property
    def opened(self) -> int:
        """The admitted path openings the watchdog read after the start check."""
    @property
    def selected(self) -> int:
        """The admitted path selections the watchdog read after the start check."""

@final
class Transport:
    """An endpoint of one adapter: `memory` (a name), `tcp` (an IP address and port; port 0 takes a free one), `tls`
    (TCP inside TLS 1.3 at the production settings on an interface's own IP address and port; its address is
    `<public key>@<ip:port>`; a ring's links run it) or `quic` (Iroh at the production settings on an IP address and
    port; its address is `<endpoint id>@<ip:port>`)."""

    def __init__(
        self,
        adapter: str,
        bind: str,
        *,
        decode_window: int | None = None,
        prefill_window: int | None = None,
        decode_keep_warm: bool | None = None,
    ) -> None:
        """Bind an endpoint; the windows narrow the production ones, in frames: 0 or a wider one is a `ValueError`.
        `decode_keep_warm` sets a `tls` endpoint's decode keep-warm, the production switch (`DECODE_KEEP_WARM`) when
        None; on any other adapter, whose links never pad, True is a `ValueError`."""
    @property
    def address(self) -> str:
        """The address a peer passes to `open`."""
    @property
    def decode_keep_warm(self) -> bool:
        """Whether the endpoint's links pad their decode connections while they idle: the switch a `tls` endpoint bound
        with, read from the endpoint, and False on every other adapter, whose links never pad."""
    def expect(self, peer: str) -> None:
        """Expect links from `peer`. On `tls`, `peer` is `<public key>@<ip:port>`, and `accept` takes only links whose
        connections come from its IP and prove its key, refusing the rest before any frame; nothing is accepted before
        the first call. On `quic`, it is `<endpoint id>@<ip:port>[,...]`, and `accept` checks each link from its id
        against the IPs it names and refuses one that had a path to another with `LinkRefusedError`. A `memory` link
        has no network path, so there the call reads either form and checks nothing, which lets a ring's stage replay
        over memory links; `tcp` checks no peer and refuses the call with `ValueError`."""
    def refusals(self) -> list[tuple[RefusalReason, str | None, int]]:
        """The `tls` acceptor's refusals since the endpoint bound: a reason, a source IP (`None` for the entry that
        pools sources past the accept backlog's number) and a cumulative count each; empty on every other adapter."""
    def open(self, peer: str, timeout_s: float) -> Outbound:
        """Open a link to `peer` and return its sending side; on `tls`, a peer that proves another key than `peer`
        names is refused with `TransportError` before any byte of the link is sent; on `quic`, a link that had a path
        to an IP `peer` doesn't name is refused with `LinkRefusedError` before any byte is sent."""
    def accept(self, timeout_s: float) -> Inbound:
        """Wait for the next link a peer opens and return its receiving side; on `quic`, a link from an expected id
        that had a path to an IP its entry doesn't name is refused with `LinkRefusedError`."""

@final
class Outbound:
    """The sending side of a link."""

    @property
    def incarnation(self) -> int: ...
    def acquire_buffer(
        self, priority_name: PriorityName, length: int, timeout_s: float, *, zeroed: bool = True
    ) -> SendBuffer:
        """Wait for a free send buffer of `length` bytes for one whole frame v1 message. Its bytes are zeroed unless
        `zeroed` is false, which leaves them as an earlier frame left them, for a caller that writes every byte."""
    def send(self, buffer: SendBuffer) -> SendTicket:
        """Submit a filled buffer; refused while a view of it is held."""
    def cancel(self, ticket: SendTicket) -> bool:
        """Withdraw a frame that has not started on the wire; returns whether it was withdrawn, at once, even while
        another thread waits on the ticket."""
    @property
    def closed(self) -> LinkClose | None:
        """`None` while the link is open, else why it closed: its kind and, for an `io` close, its cause, with no error
        text."""
    @property
    def path(self) -> LinkPath | None:
        """The link's path record as it reads now; `None` for a link no check ran on, a memory or TCP link."""
    def credit(self, priority_name: PriorityName) -> tuple[int, int, int, int]:
        """The receiver's limit, frames sent, frames queued and buffers out, for one priority."""
    def buffer_regions(self) -> list[tuple[int, int]]:
        """Every send buffer's address and length, decode's then prefill's, fixed while this object lives."""
    def close(self, timeout_s: float) -> None:
        """Close the link; queued frames end with `TransportError`, and frames already started are finished
        first. Pass a `timeout_s` of at least 9 s: at the production settings a close takes up to 6 s on TCP, as
        tested, and up to 9 s on QUIC by its bounds, untested. A shorter `timeout_s` raises `TimeoutError` while
        the close goes on, and dropping the link before it ends cuts what is still being written."""

@final
class SendTicket:
    """The handle `send` returns."""

    def wait(self, timeout_s: float) -> None:
        """Wait until the frame's bytes are written and its buffer is reusable."""

@final
class Inbound:
    """The receiving side of a link."""

    @property
    def incarnation(self) -> int: ...
    @property
    def peer(self) -> str:
        """Who opened the link: the dialling endpoint's authenticated id for `quic`, its proven public key in hex for
        `tls`, the socket address for `tcp`."""
    @property
    def closed(self) -> LinkClose | None:
        """`None` while the link is open, else why it closed: its kind and, for an `io` close, its cause, with no error
        text."""
    @property
    def path(self) -> LinkPath | None:
        """The link's path record as it reads now; `None` for a link no check ran on: a memory or TCP link, or a QUIC
        link from an id nobody expects."""
    def receive(self, timeout_s: float) -> ReceivedFrame:
        """The next frame, decode before prefill."""
    def buffers_out(self, priority_name: PriorityName) -> int:
        """Receive buffers of a priority out of the pool: frames still held, plus one being filled."""
    def buffer_regions(self) -> list[tuple[int, int]]:
        """Every receive buffer's address and length, decode's then prefill's, fixed while this object lives."""
    def close(self, timeout_s: float) -> None:
        """Close the link; frames still held stay valid."""

@final
class SendBuffer(Buffer):
    """A send buffer, writable through the buffer protocol until it is sent."""

    @property
    def priority(self) -> PriorityName: ...
    @property
    def buffer_address(self) -> int:
        """The address of the send buffer, which every view of it exports, and the start of one of its link's
        regions."""
    def __len__(self) -> int: ...
    @override
    def __buffer__(self, flags: int, /) -> memoryview: ...

@final
class ReceivedFrame(Buffer):
    """A received frame v1 message, read-only through the buffer protocol."""

    @property
    def priority(self) -> PriorityName: ...
    @property
    def incarnation(self) -> int: ...
    @property
    def buffer_address(self) -> int:
        """The address of the receive buffer, which every view of this frame exports, and the start of one of its
        link's regions."""
    def __len__(self) -> int: ...
    @override
    def __buffer__(self, flags: int, /) -> memoryview: ...
