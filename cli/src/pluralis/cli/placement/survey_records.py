"""The survey's persisted records (`placement.survey`), under the run's SURVEYS folder, each named for its UTC instant
to the microsecond (`records.TRACE_STAMP`) and its mode, so a later survey never writes over an earlier one: the light
survey's ICMP echoes and path MTU over every directed pair of checked candidates, and the ring survey's iperf3 runs
and datagram rounds over the chosen ring's directed hops. The messages inside them are the boxes' own
(`placement.messages`), kept as the boxes printed them.
"""

from typing import Final

import msgspec

from pluralis.cli.placement.messages import Bulk, DatagramsReceived, DatagramsSent, Echoed, PathMtu
from pluralis.cli.placement.records import Step

SURVEYS: Final = "surveys"


class Rtt(msgspec.Struct, frozen=True, kw_only=True):
    """Round trips in ms, each percentile the nearest rank: the median, p90, p99, p99.9 and the mean."""

    p50: float
    p90: float
    p99: float
    p999: float
    mean: float


class EchoPair(msgspec.Struct, frozen=True, kw_only=True):
    """One directed pair's ICMP survey, from `src`'s box to `dst`'s public address `target`, in rotation `round`: the
    echoes, or why they were refused, the echoes lost and their round trips' summary; and the don't-fragment sweep, or
    why it was refused, and the path MTU, the largest IPv4 packet in bytes that got an echo back."""

    src: str
    dst: str
    target: str
    round: int
    refused: str | None
    echoes: Echoed | None
    lost: int | None
    rtt: Rtt | None
    sweep_refused: str | None
    sweep: PathMtu | None
    mtu_bytes: int | None


class SurveyLight(Step, frozen=True, kw_only=True):
    """`survey --light` at `utc`: the echoes a pair takes, their interval in s, their payload in bytes, the sweep's
    range of IPv4 packet bytes and its tries a size, why each box couldn't be prepared (None when it was), and every
    directed pair of the checked candidates; and why the step failed: a box not prepared or a measure refused."""

    utc: str
    echoes: int
    interval_s: float
    payload_bytes: int
    low_bytes: int
    high_bytes: int
    tries: int
    prepared: dict[str, str | None]
    pairs: list[EchoPair]


class IperfRun(msgspec.Struct, frozen=True, kw_only=True):
    """One iperf3 run over `streams` streams: why it was refused (None when it ran), the end of the hop its refusal is
    pinned on (None for neither), whether that only suspects the end, its call having got no answer, and the client's
    measure."""

    streams: int
    refused: str | None
    on: str | None = None
    suspected: bool = False
    bulk: Bulk | None


class DatagramRun(msgspec.Struct, frozen=True, kw_only=True):
    """One rate's rounds of datagrams: the rate in Mbit/s each round was paced at, None when no rate could be set, why
    the rounds were refused (None when they ran), the end of the hop their refusal is pinned on (None for neither),
    whether that only suspects the end, its call having got no answer, the sender's and the receiver's messages, and
    the datagrams lost."""

    mbit_s: float | None
    refused: str | None
    on: str | None = None
    suspected: bool = False
    sender: DatagramsSent | None
    receiver: DatagramsReceived | None
    lost: int | None


class SurveyHop(msgspec.Struct, frozen=True, kw_only=True):
    """One directed hop of the ring, from `src`'s box to `dst`'s public address `target`, in rotation `round`: iperf3
    at each stream count, and the datagram rounds at each rate."""

    src: str
    dst: str
    target: str
    round: int
    iperf: list[IperfRun]
    datagrams: list[DatagramRun]


class SurveyRing(Step, frozen=True, kw_only=True):
    """`survey --ring` at `utc` over the ring `order`: iperf3's measured and omitted seconds, the frame's bytes that
    set each round's datagrams, a datagram's bytes, the datagrams a round, the rounds and their period in s, why each
    box couldn't be prepared (None when it was), and every directed hop; and why the step failed: a box not prepared or
    a measure refused."""

    utc: str
    order: list[str]
    iperf_s: float
    omit_s: float
    frame_bytes: int
    datagram_bytes: int
    datagrams: int
    rounds: int
    period_s: float
    prepared: dict[str, str | None]
    hops: list[SurveyHop]
