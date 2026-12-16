"""The verdict of a probe ring (`pluralis.cli.ring_probe`) from each probe's record and how the launcher saw its run
end. A record is the JSON lines `ring-probe` writes (`node/transport/crates/ring-probe/src/records.rs`), each kind and
value read as that file writes them, so a line the probe never writes leaves the record unread. A record comes from a
rented box, so no byte of it reaches the operator's terminal raw: the addresses a refusal's line quotes are read as
addresses, and the why of a record that can't be read writes each character a terminal would act on as its escape.

A hop fails, in this order of rank, on a link its start check refused, on a link that never opened, on a link that
closed or stalled under the probe, on frames lost, added or broken between the sender's and the receiver's summaries,
and on a close passed on from another hop. A refusal comes first: it shows the hop's link had a path outside its
manifest's addresses, and an acceptor's refusal closes the dialler's link, whose close names it (`path_refused`); its
line is the start check's own (`refusal_line`), since the same cause gets the same words. A link that never opened
comes next: a probe whose own two links opened waits one round and its stall margin for a frame the unopened probe
never sends, and records a stall. Among the hops of one rank, the one that carried the fewest rounds comes first, since
a hop that stops carrying them starves every hop after it, and then the first in ring order. Before every hop comes a
probe that never got its go file, whose neighbours then record links that never opened; before a passed-on close, a
record that can't be read here, which may hold the close's cause; after every hop, a probe whose own end wasn't clean.
A fault the records can't place, a go file never written, a record that can't be read or an end the launcher never saw,
says its hops aren't judged and asks for the run again, so no line names a box the records don't blame; so does any
fault but a refusal of a ring whose last go file went past the probe's stall margin, since its neighbours may have
stopped waiting for it, while a start check refuses only a path its link had.
"""

import ipaddress
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal

import msgspec

type Direction = Literal["outbound", "inbound"]
type Natural = Annotated[int, msgspec.Meta(ge=0)]


class Count(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The frames of one priority a probe counted on one link, and their bytes."""

    frames: Natural
    bytes: Natural


class Counts(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """A probe's counts on one link, by priority."""

    decode: Count
    prefill: Count


class RoundTrips(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The head's round trips around the ring, in milliseconds, at the median and the 99th percentile."""

    p50: float
    p99: float


type IP = ipaddress.IPv4Address | ipaddress.IPv6Address
# why: a port is a decimal of one to five ASCII digits, at most 65,535
_PORT: Final = re.compile(r"[0-9]{1,5}")
_HIGHEST_PORT: Final = 65_535


def _ip(text: str) -> IP:
    """The IP `text` names; ValueError for any other text, and for an IPv6 IP with a scope, since `ipaddress` takes any
    text after the `%` as one, a newline or an escape sequence among them, and the transport never writes one."""
    ip = ipaddress.ip_address(text)
    if isinstance(ip, ipaddress.IPv6Address) and ip.scope_id is not None:
        message = f"{text!r} names an IPv6 scope, which the transport never writes"
        raise ValueError(message)
    return ip


def _socket(text: str) -> IP:
    """The IP of a socket address as the transport renders an IP path's, `ip:port`, or `[ip]:port` for IPv6; ValueError
    for any other text."""
    host, _colon, port = text.rpartition(":")
    ip = _ip(host.removeprefix("[").removesuffix("]"))
    bracketed = host.startswith("[") and host.endswith("]")
    if bracketed != isinstance(ip, ipaddress.IPv6Address) or not _PORT.fullmatch(port) or int(port) > _HIGHEST_PORT:
        message = f"{text!r} isn't a socket address, `ip:port` or `[ip]:port`"
        raise ValueError(message)
    return ip


class StartCheck(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """A start check's refusal of a link (the transport's `Error::LinkRefused`): the link's direction, the fault's
    code, the socket address the probe bound (`local`), the socket address outside the set that the check saw
    (`remote`), and the set, its IPs joined by commas (`allowed`), each as the transport renders an IP path's. A relay
    path's address, which these rings never carry, or any other text leaves the record unread."""

    direction: Direction
    reason: Literal["path_outside_manifest"]
    local: str
    remote: str
    allowed: str

    def __post_init__(self) -> None:
        # why: the refusal's line quotes the address seen and the set as they stand (`refusal_line`), so text that
        # isn't an address, which could forge a second line or drive the operator's terminal, leaves the record
        # unread, its ValueError the decoder's
        _socket(self.local)
        _socket(self.remote)
        for ip in self.allowed.split(","):
            _ip(ip)


class _Line(msgspec.Struct, frozen=True, kw_only=True, tag_field="line", forbid_unknown_fields=True):
    """A line of a probe's record, each kind as `records.rs` in the probe's crate writes it."""

    at_ms: Natural


class FrameLengths(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """A frame of the load, by its header's and its payload's bytes after the 14 B prefix."""

    header_bytes: Natural
    payload_bytes: Natural


class Started(_Line, frozen=True, tag="started"):
    """The probe's load: its round time, None for rounds back to back, and each round's frames, None for none, the
    plan frame None when the closing hop carries the round's frames."""

    role: Literal["head", "body", "tail"]
    address: str
    round_ms: Natural | None
    decode: FrameLengths | None
    prefill: FrameLengths | None
    plan: FrameLengths | None
    seconds: Natural


class Go(_Line, frozen=True, tag="go"):
    predecessor: str
    successor: str


class Link(_Line, frozen=True, tag="link"):
    direction: Direction
    peer: str
    local: str
    remote: str


class Counters(_Line, frozen=True, tag="counters"):
    """The transport's counters for one open path of a link, read at the link's open and once a second after: the
    path's remote address as the transport renders it and whether it carries the link's data, then Iroh's RTT estimate
    in microseconds, congestion window in bytes, bandwidth estimate in bits per second, pacing rate in bytes per second
    and send quantum in bytes, the last three null where the controller gives none, and the path's counts since it
    opened. No verdict reads them: they explain a hop's frame spans (`probe_spans`), and no line quotes `remote`."""

    direction: Direction
    remote: str
    selected: bool
    rtt_us: Natural
    cwnd_bytes: Natural
    bandwidth_estimate_bps: Natural | None
    pacing_rate_bytes_per_s: Natural | None
    send_quantum_bytes: Natural | None
    congestion_events: Natural
    sent_packets: Natural
    sent_bytes: Natural
    lost_packets: Natural
    lost_bytes: Natural
    sent_plpmtud_probes: Natural
    lost_plpmtud_probes: Natural
    black_holes_detected: Natural
    current_mtu_bytes: Natural
    udp_tx_datagrams: Natural
    udp_tx_bytes: Natural
    udp_rx_datagrams: Natural
    udp_rx_bytes: Natural


class Unopened(_Line, frozen=True, tag="unopened"):
    direction: Direction
    peer: str
    reason: Literal["refused", "timed_out", "endpoint_failed"]
    detail: str


class Refused(_Line, frozen=True, tag="refused"):
    """A link refused by the probe's own check of its peer's `id`, or by the transport's `start_check`, which alone
    carries the check's record."""

    by: Literal["id", "start_check"]
    peer: str
    check: StartCheck | None = None

    def __post_init__(self) -> None:
        if (self.by == "start_check") != (self.check is not None):
            message = f"a refusal by {self.by} {'without' if self.check is None else 'with'} a start check's record"
            raise ValueError(message)


class Span(_Line, frozen=True, tag="span"):
    """A frame the probe counted as received, with its bytes and its receive span in microseconds, first byte to last
    (`pluralis.cli.probe_spans` reads them; the verdict doesn't)."""

    priority: Literal["decode", "prefill"]
    round: Natural
    bytes: Natural
    span_us: Natural


class Broken(_Line, frozen=True, tag="broken"):
    priority: Literal["decode", "prefill"]
    reason: Literal["prefix", "length", "after_end", "past_run", "out_of_order"]


class Stalled(_Line, frozen=True, tag="stalled"):
    direction: Direction
    waited_ms: Natural


class Closed(_Line, frozen=True, tag="closed"):
    direction: Direction
    reason: Literal["local", "peer", "protocol", "io"]
    # why: the transport's IoCause names for an io close, and "none" for any other (transport/src/error.rs)
    cause: Literal[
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
        "none",
    ]
    orderly: bool


class Summary(_Line, frozen=True, tag="summary"):
    """A probe's last line; `receiving_us` runs from its first received frame's first byte to the last one's last
    byte, None with none received."""

    role: Literal["head", "body", "tail"]
    rounds: Natural
    sent: Counts
    received: Counts
    receiving_us: Natural | None
    broken: Natural
    ended: bool
    round_trip_ms: RoundTrips | None
    clean: bool


type Line = Started | Go | Link | Counters | Unopened | Refused | Span | Broken | Stalled | Closed | Summary
_LINE: Final = msgspec.json.Decoder(Line)


def read_record(path: Path) -> list[Line] | str:
    """A probe's record, each whole line one of the kinds the probe writes, or why it can't be read: missing, holding
    no whole line, or holding a line the probe never writes. A last line cut short, as a probe killed inside a write
    leaves it, is dropped, since the probe writes each line and then its newline. The why is printable, since the
    decoder's words can quote the record's bytes raw, as they do an unknown field's name."""
    try:  # boundary: a record that never came home, or holds a line the probe never writes, is read as why
        lines = [_LINE.decode(row) for row in path.read_bytes().split(b"\n")[:-1]]
    except (OSError, msgspec.DecodeError, UnicodeDecodeError) as error:
        return _printable(str(error))
    return lines or "it holds no whole line"


def _printable(text: str) -> str:
    """`text` with each character `str.isprintable` refuses, a newline, an escape or a bidirectional override among
    them, written as its escape."""
    return "".join(char if char.isprintable() else char.encode("unicode_escape").decode("ascii") for char in text)


@dataclass(frozen=True, slots=True, kw_only=True)
class Unfinished:
    """A probe whose exit status the launcher never saw: `reason`, a fault's, says why, `unsent` whether it was its go
    file that never reached it, and `stopped` whether its box showed its process gone, so its record no longer
    changes."""

    reason: str
    unsent: bool = False
    stopped: bool


type Outcome = int | Unfinished


@dataclass(frozen=True, slots=True, kw_only=True)
class ProbeFault:
    """What failed in a probe ring, and why: the hop from `sender` to `receiver`, or the probe on `sender` alone when
    `receiver` is None; `judged` when the records place the fault there, and not when the launcher can't tell. A hop
    its start check refused has the check's line (`refusal_line`), which a run and a part both say."""

    sender: str
    receiver: str | None = None
    reason: str
    judged: bool = True
    refusal: str | None = None

    def _subject(self) -> str:
        return f"probe on {self.sender}" if self.receiver is None else f"hop from {self.sender} to {self.receiver}"

    def run_line(self) -> str:
        """The line of a run's preflight that found this fault, which stops the run before its ring."""
        if self.refusal is not None:
            return self.refusal
        if not self.judged:
            return (
                f"failed: the probe ring's {self._subject()} {self.reason}, so its hops aren't judged; the run "
                "stopped before its ring, so place it again"
            )
        without = self.sender if self.receiver is None else f"{self.sender} or {self.receiver}"
        return (
            f"failed: the probe ring's {self._subject()} {self.reason}; the run stopped before its ring, so place it "
            f"again without {without}"
        )

    def part_line(self) -> str:
        """The line of a session's probe part that found this fault, whose ring stays up."""
        if self.refusal is not None:
            return self.refusal
        if not self.judged:
            return (
                f"failed: the probe ring's {self._subject()} {self.reason}, so its hops aren't judged; the session's "
                "boxes stay up, so run the part again under a new name"
            )
        on, which = (
            (self.sender, "it") if self.receiver is None else (f"{self.sender} and {self.receiver}", "one of them")
        )
        return (
            f"failed: the probe ring's {self._subject()} {self.reason}; the session's boxes stay up, so run the "
            f"prechecks on {on}, or place the ring again without {which}"
        )


def refusal_line(sender: str, receiver: str, check: StartCheck) -> str:
    """The start check's line for the hop from `sender` to `receiver` it refused: the dialler's check, or the
    acceptor's, which names the acceptor's provider when the address it saw isn't a public one (private, loopback,
    link-local or otherwise not global)."""
    ips = check.allowed.replace(",", ", ")
    if check.direction == "outbound":
        return (
            f"refused: the link from {sender} to {receiver} started on {check.remote}, which the manifest doesn't "
            f"name for {receiver} ({ips}); check that the two machines share no private network or VPN, then place "
            "the ring again"
        )
    if not _socket(check.remote).is_global:
        return (
            f"refused: {receiver} sees the link from {sender} as coming from {check.remote}, a private address, so "
            f"{receiver}'s provider rewrites the source of incoming packets; place the ring without {receiver}"
        )
    return (
        f"refused: the link from {sender} to {receiver} came from {check.remote}, but the manifest names {ips} for "
        f"{sender}; give {sender} one public address for traffic in and out, then place the ring again"
    )


def _summary(lines: Sequence[Line]) -> Summary | None:
    return next((line for line in reversed(lines) if isinstance(line, Summary)), None)


# why: the faults by rank, each cause before what it causes (the module's docstring); a record that can't be read is
# a probe's fault, not a hop's, and ranks among the hops' so it comes before a close it may hold the cause of
_REFUSED, _UNOPENED, _LINK_FAILED, _FRAMES, _UNREAD, _PASSED_ON = range(6)
# units: seconds a probe whose links opened waits for a frame past a round (STALL_MARGIN in its ring.rs), so a go file
# that went this much later than the first may have found its neighbours stalled
STALL_MARGIN_S: Final = 10.0


def hop_fault(out: Sequence[Line] | None, into: Sequence[Line] | None) -> tuple[int, int, str | StartCheck] | None:
    """The worst fault of the hop whose sender's record is `out` and whose receiver's is `into`, None for one not
    read, with its rank and the rounds the hop carried: the sender's outbound link and the receiver's inbound link,
    and the frames the two summaries count; None for a hop that carried every frame and closed in order. A refusal
    by start check is its record, which the hop's line is worded from."""
    sent, received = _summary(out or []), _summary(into or [])
    rounds = _rounds(received.received) if received else _rounds(sent.sent) if sent else 0
    lines = [line for line in out or [] if _about(line, "outbound")]
    lines += [line for line in into or [] if _about(line, "inbound")]
    found = [fault for line in lines if (fault := _line_fault(line, rounds)) is not None]
    if sent is not None and received is not None:
        found += _frame_faults(sent.sent, received.received, received.broken)
    worst = min(found, default=None, key=lambda fault: fault[0])
    return None if worst is None else (worst[0], rounds, worst[1])


def _rounds(counts: Counts) -> int:
    """The rounds a link carried, its frames on the round's lead priority: decode, or prefill for a load with no
    decode frame, whose other priority carries at most as many."""
    return max(counts.decode.frames, counts.prefill.frames)


def _about(line: Line, direction: Direction) -> bool:
    if isinstance(line, Refused):
        return line.check is not None and line.check.direction == direction
    return isinstance(line, Unopened | Stalled | Closed) and line.direction == direction


def _line_fault(line: Line, rounds: int) -> tuple[int, str | StartCheck] | None:
    """The fault one line names, with its rank, or None for a line that names none."""
    match line:
        case Refused(check=StartCheck() as check):
            return _REFUSED, check
        case Closed(reason="io" | "protocol", orderly=False):
            cause = line.cause if line.reason == "io" else "a protocol fault"
            return _LINK_FAILED, f"closed after {rounds} rounds ({cause})"
        case Stalled(waited_ms=waited):
            return _LINK_FAILED, f"stalled after {rounds} rounds (no frame for {waited} ms)"
        case Unopened(reason=reason):
            return _UNOPENED, f"never opened ({reason})"
        case Closed(orderly=False):
            return (
                _PASSED_ON,
                f"closed after {rounds} rounds (by its {'peer' if line.reason == 'peer' else 'own'} end)",
            )
        case _:
            return None


def _frame_faults(sent: Counts, received: Counts, broken: int) -> list[tuple[int, str | StartCheck]]:
    """The frame faults of a hop whose sender counted `sent` and whose receiver counted `received` and `broken`:
    broken frames, then per priority the frames lost or the frames more than were sent."""
    found: list[tuple[int, str | StartCheck]] = [(_FRAMES, f"carried {broken} broken frames")] if broken else []
    for priority, out, into in [
        ("decode", sent.decode.frames, received.decode.frames),
        ("prefill", sent.prefill.frames, received.prefill.frames),
    ]:
        if into < out:
            found.append((_FRAMES, f"lost {out - into} of {out} {priority} frames"))
        elif into > out:
            found.append((_FRAMES, f"carried {into - out} more {priority} frames than were sent"))
    return found


def verdict(
    names: Sequence[str],
    records: Sequence[Sequence[Line] | str],
    outcomes: Sequence[Outcome],
    went: Mapping[str, float] | None = None,
) -> ProbeFault | None:
    """The probe ring's fault from each probe's record, or why it can't be read, and its outcome, all in ring order
    by box name, and the seconds by which each box's go file had gone, counted from when the writes began (`went`):
    a probe that never got its go file, else the worst of the hops' faults and the unread records, among those of its
    rank the hop that carried the fewest rounds and then the first in ring order, else the first probe whose own end
    wasn't clean; a judged fault other than a start check's refusal is unjudged when the last go file went past the
    probe's stall margin; None when every probe exited 0 with a clean summary and every hop carried every frame."""
    for name, outcome in zip(names, outcomes, strict=True):
        if isinstance(outcome, Unfinished) and outcome.unsent:
            return ProbeFault(sender=name, reason=outcome.reason, judged=False)
    fault = _worst(names, records, outcomes)
    # why: a late go file can leave a neighbour stalled or a link unopened, but a start check refuses a path the link
    # had, which no wait makes or unmakes, so its refusal stands
    if fault is None or not fault.judged or fault.refusal is not None or not went:
        return fault
    last, by = max(went.items(), key=lambda item: item[1])
    if by <= STALL_MARGIN_S:
        return fault
    reason = (
        f"got its go file up to {by:.1f} s after the writes began, past the probe's {STALL_MARGIN_S:g} s stall margin"
    )
    return ProbeFault(sender=last, reason=reason, judged=False)


def _worst(
    names: Sequence[str], records: Sequence[Sequence[Line] | str], outcomes: Sequence[Outcome]
) -> ProbeFault | None:
    """The worst of the hops' faults and the unread records by rank, rounds carried and ring order, else the first
    probe whose own end wasn't clean."""
    count = len(names)
    read = [None if isinstance(record, str) else record for record in records]
    found: list[tuple[int, int, int, ProbeFault]] = []
    for at, (name, record, outcome) in enumerate(zip(names, records, outcomes, strict=True)):
        if (fault := hop_fault(read[at], read[(at + 1) % count])) is not None:
            rank, rounds, reason = fault
            receiver = names[(at + 1) % count]
            hop = (
                ProbeFault(sender=name, receiver=receiver, reason=reason)
                if isinstance(reason, str)
                else ProbeFault(
                    sender=name, receiver=receiver, reason=reason.reason, refusal=refusal_line(name, receiver, reason)
                )
            )
            found.append((rank, rounds, at, hop))
        if isinstance(record, str):
            ended = f"exited {outcome}" if isinstance(outcome, int) else outcome.reason
            reason = f"{ended}, and its record can't be read here ({record})"
            found.append((_UNREAD, 0, at, ProbeFault(sender=name, reason=reason, judged=False)))
    if found:
        return min(found, key=lambda entry: entry[:3])[3]
    for name, record, outcome in zip(names, read, outcomes, strict=True):
        if record is not None and (fault := _end_fault(name, record, outcome)) is not None:
            return fault
    return None


def _end_fault(name: str, record: Sequence[Line], outcome: Outcome) -> ProbeFault | None:
    """The fault of the probe on `name` from its own end, when no hop has one: an end the launcher never saw, a record
    without its summary, a part that wasn't clean, or an exit other than 0 after a clean one."""
    if isinstance(outcome, Unfinished):
        return ProbeFault(sender=name, reason=outcome.reason, judged=False)
    summary = _summary(record)
    if summary is None:
        return ProbeFault(sender=name, reason=f"exited {outcome} before its record's summary")
    if not summary.clean:
        rounds = summary.rounds if summary.role == "head" else _rounds(summary.received)
        return ProbeFault(sender=name, reason=f"exited {outcome} with its part unclean after {rounds} rounds")
    if outcome != 0:
        return ProbeFault(sender=name, reason=f"exited {outcome} after a clean part")
    return None
