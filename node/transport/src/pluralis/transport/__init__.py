"""The transport port from Python. It reaches the Rust transport's endpoints and links through the PyO3 bridge.

A `Transport` is an endpoint of one adapter (`memory`, `tcp`, `tls` or `quic`). `open` returns a link's sending side,
and `accept` returns its receiving side. A `SendBuffer` and a `ReceivedFrame` export their bytes through the buffer
protocol without a copy. Fill a `memoryview` of the send buffer, release it, then `send`. Read a `memoryview` of a
received frame for as long as it is needed, since the view keeps the frame, its buffer and its credit until it is
released.

Every call that waits takes a timeout in seconds and releases the GIL while it waits. On `quic`, each link checks its
paths when it starts against its peer's addresses (`expect` names the acceptor's peer), a link that started off them is
refused with `LinkRefusedError`, and a checked link's `path` is its `LinkPath`. On `tls`, a dialled peer that presents
another key than its address names is refused with `WrongKeyError`, and a `tls` endpoint pads each link's decode
connection while it idles when its decode keep-warm is on, `DECODE_KEEP_WARM` unless the caller sets it. A `tls`
connection's kernel ends it once data it sent stays unacknowledged, or its peer silent, for `TLS_USER_TIMEOUT_S`.
"""

from pluralis.transport._bridge import (
    DECODE_KEEP_WARM,
    TLS_USER_TIMEOUT_S,
    Inbound,
    LinkPath,
    LinkRefusedError,
    Outbound,
    ReceivedFrame,
    SendBuffer,
    SendTicket,
    Setting,
    Transport,
    TransportError,
    WrongKeyError,
)

__all__ = [
    "DECODE_KEEP_WARM",
    "TLS_USER_TIMEOUT_S",
    "Inbound",
    "LinkPath",
    "LinkRefusedError",
    "Outbound",
    "ReceivedFrame",
    "SendBuffer",
    "SendTicket",
    "Setting",
    "Transport",
    "TransportError",
    "WrongKeyError",
]
