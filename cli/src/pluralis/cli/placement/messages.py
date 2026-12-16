"""The messages a candidate box prints to the operator, one contract per kind, and the one decoder every reader of a
box's output goes through before it decides anything. A box's output is untrusted input: a message is decoded
strictly, every field required and of its type, every measurement finite and at or above zero (JSON has no NaN or
infinity, and msgspec refuses a number out of range), and the counts that must add up checked against each other and
against what the operator asked for. A command that exited nonzero, printed no message or printed a malformed or
incomplete one is refused by name, and never read as a measurement with defaults.

`placement.probe`, `placement.route` and `placement.survey_box` write these messages with the standard library alone,
with `allow_nan` off, so the box never prints a value the contract refuses for its type. The persisted step records
are `placement.records`.
"""

import ipaddress
from collections.abc import Callable
from typing import Annotated, Final, Literal

import msgspec

# why: a duration in ms or a rate in Mbit/s, finite and at or above zero, the only measurements a box can make
Measure = Annotated[float, msgspec.Meta(ge=0.0)]
Count = Annotated[int, msgspec.Meta(ge=0)]
Port = Annotated[int, msgspec.Meta(ge=1, le=65535)]


class Message(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """The base of every message a box prints: immutable, keyword-only, every field required, no unknown field."""


class Ready(Message, frozen=True, kw_only=True):
    """A server bound its port and waits for its peer."""

    ready: Port


class Connects(Message, frozen=True, kw_only=True):
    """TCP connects to one peer: the times of those that connected, an error name for each that failed, the warm-up
    apart, how many the box was asked for, and its load average."""

    samples_ms: list[Measure]
    failures: list[str]
    warmup_ms: list[Measure]
    warmup_failures: list[str]
    requested: Count
    loadavg: list[Measure]

    def __post_init__(self) -> None:
        if len(self.samples_ms) + len(self.failures) != self.requested:
            message = f"{len(self.samples_ms)} samples and {len(self.failures)} failures for {self.requested} connects"
            raise ValueError(message)


class Listened(Message, frozen=True, kw_only=True):
    """The connects a listener accepted before its END or its deadline."""

    accepted: Count


class Ended(Message, frozen=True, kw_only=True):
    """Whether a server on the box took the operator's END."""

    ended: bool


class Received(Message, frozen=True, kw_only=True):
    """A burst as its receiver took it: every frame logged, those kept after the warm-up, and over those kept the
    median and p95 delivery time after the first byte and the median's rate, absent when none was kept."""

    logged: Count
    frames: Count
    read_ms_p50: Measure | None
    read_ms_p95: Measure | None
    mbit_s_p50: Measure | None

    def __post_init__(self) -> None:
        summary = (self.read_ms_p50, self.read_ms_p95, self.mbit_s_p50)
        if self.frames > self.logged:
            message = f"{self.frames} frames kept of {self.logged} logged"
            raise ValueError(message)
        if (self.frames == 0) != all(value is None for value in summary) or (None in summary and self.frames > 0):
            message = f"a summary {summary} for {self.frames} kept frames"
            raise ValueError(message)
        if self.read_ms_p50 is not None and self.read_ms_p95 is not None and self.read_ms_p95 < self.read_ms_p50:
            message = f"a p95 of {self.read_ms_p95} ms under the median's {self.read_ms_p50} ms"
            raise ValueError(message)


class FrameRead(Message, frozen=True, kw_only=True):
    """One line of a burst receiver's per-frame log: the frame's sequence number and its delivery time after its first
    byte."""

    seq: Count
    read_ms: Measure


class Sent(Message, frozen=True, kw_only=True):
    """A burst as its sender sent it: whether it connected, the frames sent, its send times, and the error when it
    never connected or when it stopped on one after the frames sent."""

    connected: bool
    frames: Count
    send_ms_p50: Measure | None
    send_ms_max: Measure | None
    error: str | None

    def __post_init__(self) -> None:
        sent = self.frames > 0 and self.send_ms_p50 is not None and self.send_ms_max is not None
        if self.connected and not sent and (self.frames or self.error is None or self.send_ms_p50 is not None):
            message = f"a connected sender with {self.frames} frames and error {self.error!r}"
            raise ValueError(message)
        if not self.connected and (self.frames or self.send_ms_p50 is not None or self.error is None):
            message = f"a sender that never connected with {self.frames} frames and error {self.error!r}"
            raise ValueError(message)


class Forwarded(Message, frozen=True, kw_only=True):
    """The frames a relay forwarded before its END, and each one's delivery in ms after its first byte."""

    forwarded: Count
    read_ms: list[Measure]

    def __post_init__(self) -> None:
        if len(self.read_ms) != self.forwarded:
            message = f"{len(self.read_ms)} delivery times for {self.forwarded} frames"
            raise ValueError(message)


class Lapped(Message, frozen=True, kw_only=True):
    """The laps the head timed, each in ms on its own clock."""

    laps: Count
    lap_ms: list[Measure]

    def __post_init__(self) -> None:
        if len(self.lap_ms) != self.laps:
            message = f"{len(self.lap_ms)} lap times for {self.laps} laps"
            raise ValueError(message)


class Trace(Message, frozen=True, kw_only=True):
    """Cloudflare's trace of the box's egress, or the error that kept the box from it."""

    ip: str | None
    loc: str | None
    colo: str | None
    warp: str | None
    error: str | None

    def __post_init__(self) -> None:
        if (self.ip is None) == (self.error is None):
            message = f"a trace with address {self.ip!r} and error {self.error!r}"
            raise ValueError(message)


class HostChecked(Message, frozen=True, kw_only=True):
    """What says whether the box's traffic is direct: proxy variables, interfaces, the egress trace, CPUs, load, and
    the mapped ports it can bind."""

    proxy_vars: list[str]
    interfaces: list[str]
    trace: Trace
    nproc: Count | None
    loadavg: list[Measure]
    free_ports: list[Port]


class Echoed(Message, frozen=True, kw_only=True):
    """ICMP echoes to one peer: how many ping sent, the round trip in ms of each first reply, and the second
    replies."""

    sent: Count
    rtt_ms: list[Measure]
    duplicates: Count

    def __post_init__(self) -> None:
        if len(self.rtt_ms) > self.sent:
            message = f"{len(self.rtt_ms)} replies to {self.sent} echoes"
            raise ValueError(message)


class PathMtu(Message, frozen=True, kw_only=True):
    """The IPv4 packet sizes in bytes whose don't-fragment echoes got a reply, and those that got none; a sweep tries
    its smallest size first, so it holds at least one, and a bisection ends with the largest that passed one byte under
    the smallest that failed."""

    passed: list[Count]
    failed: list[Count]

    def __post_init__(self) -> None:
        if not self.passed and not self.failed:
            message = "a sweep that tried no size"
            raise ValueError(message)
        if self.passed and self.failed and min(self.failed) - max(self.passed) != 1:
            message = f"{max(self.passed)} B passed and {min(self.failed)} B failed, not one byte apart"
            raise ValueError(message)


class Bulk(Message, frozen=True, kw_only=True):
    """iperf3's TCP run over `streams` streams: the rates sent and received in Mbit/s and the sender's retransmits,
    None where the kernel doesn't count them."""

    streams: Annotated[int, msgspec.Meta(ge=1)]
    sent_mbit_s: Measure
    received_mbit_s: Measure
    retransmits: Count | None


class Served(Message, frozen=True, kw_only=True):
    """Whether a one-off iperf3 server ended its test cleanly before its time ran out."""

    served: bool


class DatagramsSent(Message, frozen=True, kw_only=True):
    """A sender's sequence-numbered datagrams: how many it sent, the rounds it began late, the median and longest time
    from a round's first datagram to its last in ms, and its namespace's UDP send-buffer drops, None off Linux."""

    sent: Count
    late_rounds: Count
    span_ms_p50: Measure
    span_ms_max: Measure
    sndbuf_errors: Count | None

    def __post_init__(self) -> None:
        if self.span_ms_max < self.span_ms_p50:
            message = f"a longest span of {self.span_ms_max} ms under the median's {self.span_ms_p50} ms"
            raise ValueError(message)


class DatagramsReceived(Message, frozen=True, kw_only=True):
    """A receiver's tally of one sender's datagrams against the rounds asked for: the distinct ones received, the
    duplicates, the reordered (RFC 4737), the rounds that lost one, the strays (another address, too short or past the
    rounds), its socket's granted buffer in bytes and its namespace's UDP receive-buffer drops, None off Linux."""

    expected: Count
    received: Count
    duplicates: Count
    reordered: Count
    lossy_rounds: Count
    strays: Count
    rcvbuf_bytes: Count
    rcvbuf_errors: Count | None

    def __post_init__(self) -> None:
        if self.received > self.expected or self.reordered > self.received:
            message = f"{self.received} received and {self.reordered} reordered of {self.expected} expected"
            raise ValueError(message)
        if (self.lossy_rounds > 0) != (self.received < self.expected):
            message = f"{self.lossy_rounds} lossy rounds with {self.received} of {self.expected} received"
            raise ValueError(message)


class RouteHop(Message, frozen=True, kw_only=True):
    """One TTL of a traced route: the addresses that answered it, none for a row of stars, and their round trips."""

    ttl: Annotated[int, msgspec.Meta(ge=1)]
    addresses: list[str]
    rtt_ms: list[Measure]

    def __post_init__(self) -> None:
        for address in self.addresses:
            ipaddress.ip_address(address)


class ProbedRoute(Message, frozen=True, kw_only=True):
    """The route to the target as traceroute found it by one probe method (`route.PROBES`): each TTL in order,
    traceroute's lines as it printed them, and the error that cut it short, None when it ran to its end."""

    probe: Literal["udp", "icmp"]
    hops: list[RouteHop]
    printed: list[str]
    error: str | None


class Routed(Message, frozen=True, kw_only=True):
    """The route from the box to `target` by each probe method, or the error that kept them from running; and the
    box's `source` address toward `target`, the one its kernel sends from, None when it has no route there. A source
    that is no address, or the unspecified address, which names no interface, refuses the message."""

    target: str
    source: str | None
    routes: list[ProbedRoute]
    error: str | None

    def __post_init__(self) -> None:
        if self.source is not None and ipaddress.ip_address(self.source).is_unspecified:
            why = f"the source {self.source} names no interface"
            raise ValueError(why)


# why: a Linux interface name, which the kernel keeps under IFNAMSIZ with its NUL and refuses with a slash, a colon or
# whitespace in it (`dev_valid_name`); the operator hands it on to the probe, so no other text gets through
Interface = Annotated[str, msgspec.Meta(pattern=r"^[^/:\s]{1,15}\Z")]


class Egress(Message, frozen=True, kw_only=True):
    """The way out from the box toward `target`: the source address the kernel sends from and the device its route
    leaves through, or the error that left either unknown."""

    target: str
    source: str | None
    interface: Interface | None
    error: str | None

    def __post_init__(self) -> None:
        if self.source is not None:
            ipaddress.ip_address(self.source)
        if (self.error is None) == (self.source is None or self.interface is None):
            message = "a way out holds its source and its device, or the error that left one unknown"
            raise ValueError(message)


type Check[T] = Callable[[T], str | None]

# why: ssh's own status once its connection or its session failed, which a command's own exit rarely takes
SSH_ERROR: Final = 255
# why: how ssh's last line ends once the session's far end closed the connection after it was up, the end of stream
# reaching this machine (OpenSSH's client loop), which this machine's link dropping never makes it print: a new call
# then fails at its connect, and a call in flight once ServerAlive's probes go unanswered
FAR_END_CLOSED: Final = "closed by remote host."
# why: why a box command is refused once the box's end closed its ssh session: the box's network answering, so the
# refusal is the box's own
CLOSED: Final = "the box's end closed its ssh session"


def exited(status: int) -> str:
    """Why a box command's message is refused once the command exits `status`, not 0."""
    return f"the command exited {status}"


def failed(exit_status: int, output: str) -> str:
    """Why a box command that exited `exit_status`, not 0, is refused, `output` all it printed with ssh's own words:
    CLOSED once ssh failed on the box's end closing the session (FAR_END_CLOSED), else `exited`."""
    last = output.strip().splitlines()[-1:]
    closed = exit_status == SSH_ERROR and bool(last) and last[0].rstrip().endswith(FAR_END_CLOSED)
    return CLOSED if closed else exited(exit_status)


def decode[T: Message](exit_status: int, output: str, kind: type[T], check: Check[T] | None = None) -> T | str:
    """The last JSON line of a box command's `output` as a `kind`, or why it is refused: a nonzero exit (`failed`), no
    message, a message the contract refuses, or one `check` refuses against what the operator asked for."""
    if exit_status != 0:
        return failed(exit_status, output)
    line = next((line for line in reversed(output.splitlines()) if line.startswith("{") and line.endswith("}")), None)
    if line is None:
        return "the command printed no message"
    try:  # boundary: a box's output is untrusted bytes, refused by name when the contract does not hold
        message = msgspec.json.decode(line, type=kind, strict=True)
    except (msgspec.DecodeError, msgspec.ValidationError) as error:
        return f"its {kind.__name__} message is refused: {error}"
    return (check(message) if check else None) or message
