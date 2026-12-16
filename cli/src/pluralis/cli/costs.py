"""What a served ring costs, read from the placement's records and the tail's: the money the search spent finding the
ring, each hop's cost, and the run's spend so far, which `up` checks against its cap every minute. The coordinator
reads the first two in every placement record before a ring's rate is reported, so `up` writes them to the run's folder
(COSTS) once the ring is chosen and again once the candidates outside it are released.

The search spend is every candidate the seed rented that serves no stage: its hours, from the ownership log's first
sighting of its box to the sighting that proved it gone (or to now while it's still held), at its hourly price, and its
transfer, the verify frames the bursts sent from it and into it, taken in at its download price and sent at its upload
price, an AWS box's sent bytes at AWS's internet egress price (`aws_prices.EGRESS_USD_PER_GB`). The probe's connects
and the check's copies move a few KB a box and are left out.

A hop's costs are its median round trip from the probe, the model's verify frame over the hop's burst rate and a
PROMPT_TOKENS prompt's prefill frame over the same rate, the frames sized by the model's architecture and the codec
(`placement.frame`). The closing hop, tail to head, carries a plan with no hidden rows, so its two frames are the plan
frames of a decode round and of the prompt's prefill.

The spend so far (`billed`, the one accounting the cap, the record and every line that says a spend read) is every box
the run holds at its hourly price from its first sighting to now or to its end, the search's transfer, each stage's
weights at its box's download price (the bytes its fetch's record shows it downloaded, `fetched_bytes`), the bytes the
minute pulls' copies landed here at the tail's upload price, and the serving traffic the tail's records show: each
admitted prompt's tokens (`prompt_count` of `session.request.admitted`) at the model's hidden row bytes on each wide
hop, and each round's verify frame on each wide hop and plan frame on the closing hop, every hop's bytes taken in by
its destination at its download price and sent by its source at its upload price, as `placement.extend` prices a
stage's frames. A prompt's chunk headers are left out, a few hundred bytes against megabytes of rows. The precedent is
`placement.extend`'s estimate, which prices a box's frames the same way.
"""

import json
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli import models
from pluralis.cli.aws import AWS
from pluralis.cli.aws_prices import EGRESS_USD_PER_GB
from pluralis.cli.durable import replaced
from pluralis.cli.placement import records
from pluralis.cli.placement.edges import burst_of, kept_bursts
from pluralis.cli.placement.frame import plan_head, wide_head
from pluralis.cli.placement.records import Choice, Sighting
from pluralis.cli.placement.seed_records import Candidate, Seed
from pluralis.cli.provider import provider_of
from pluralis.contracts.frame import ELEMENT_BYTES
from pluralis.contracts.plan import Operation
from pluralis.telemetry.catalog import EventName

# why: the prompt a hop's prefill cost is priced at, the first-token check's 1,024 uncached tokens
PROMPT_TOKENS: Final = 1024
COSTS: Final = "costs.json"
GB: Final = 1e9
SECONDS_PER_HOUR: Final = 3600.0
MS_PER_S: Final = 1e3
BITS_PER_BYTE: Final = 8
MBIT: Final = 1e6
GONE: Final = "gone"


@dataclass(frozen=True, slots=True, kw_only=True)
class Unserved:
    """A candidate rented that serves no stage: its name and box, the hours it was held, its transfer in GB both ways,
    and what both cost in USD."""

    name: str
    box: str
    hours: float
    usd_per_hour: float
    taken_gb: float
    sent_gb: float
    usd: float


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchSpend:
    """The money the search spent finding the ring: each candidate that serves no stage, and their sums."""

    unserved: list[Unserved]
    hours: float
    transfer_gb: float
    usd: float


@dataclass(frozen=True, slots=True, kw_only=True)
class HopCost:
    """One hop of the ring, from `src` to `dst`: its median round trip and burst rate as measured, None where
    unmeasured, and the bytes and the time over that rate of a decode round's frame and of a prompt's prefill frame."""

    src: str
    dst: str
    closing: bool
    rtt_ms: float | None
    mbit_s: float | None
    verify_bytes: int
    verify_ms: float | None
    prompt_tokens: int
    prompt_bytes: int
    prompt_ms: float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Traffic:
    """What a served ring moved beyond the search: the prompt tokens admitted and the rounds run, as the tail's records
    show them; the bytes each box's minute pulls brought home from it; and each stage's weight bytes, which its setup
    downloads onto its box; each by the box's name."""

    prompt_tokens: int
    rounds: int
    pulled_bytes: Mapping[str, int] = field(default_factory=dict[str, int])
    weight_bytes: Mapping[str, int] = field(default_factory=dict[str, int])


def held_spans(place_dir: Path) -> dict[str, tuple[datetime, datetime | None]]:
    """Each box the ownership log names, by the text of its id, with its first sighting and the sighting that proved
    it gone, None while the log still holds it."""
    first: dict[str, datetime] = {}
    gone: dict[str, datetime] = {}
    for sighting in records.lines(place_dir, records.OWNED, Sighting):
        key, at = records.box_key(sighting.instance), datetime.fromisoformat(sighting.utc)
        first.setdefault(key, at)
        if sighting.event == GONE:
            gone[key] = at
        else:
            gone.pop(key, None)
    return {key: (start, gone.get(key)) for key, start in first.items()}


def held_hours(place_dir: Path, now: datetime) -> dict[str, float]:
    """Each box the ownership log names, by the text of its id, with the hours from its first sighting to the sighting
    that proved it gone, or to `now` while the log still holds it."""
    return {
        key: ((end or now) - start).total_seconds() / SECONDS_PER_HOUR
        for key, (start, end) in held_spans(place_dir).items()
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class Billed:
    """The run's spend to a moment (`billed`), the USD an hour of the boxes still held then, and how many those are."""

    spent_usd: float
    usd_per_hour: float
    held: int


def billed(place_dir: Path, now: datetime, order: Sequence[str] = (), served: Traffic | None = None) -> Billed:
    """The run's spend to `now`, the one accounting every line, the cap and the record read: every box the ownership
    log names at its hourly price for the hours it was held (`held_spans`), every candidate's bursts at its transfer
    prices, and the traffic `served` so far on the ring `order` (`serving_usd`), none before the ring serves; with the
    held boxes' hourly price (`Billed`). Read from this machine's records alone: the seed writes each candidate's
    record as its create returns, so a box the log names that the record doesn't price yet counts nothing, and before
    the seed's first create nothing is held."""
    if not (place_dir / records.SEED).is_file():
        return Billed(spent_usd=0.0, usd_per_hour=0.0, held=0)
    seed = records.read(place_dir, records.SEED, Seed)
    spans = held_spans(place_dir)
    taken, sent = burst_bytes(place_dir)
    usd, usd_per_hour, held = serving_usd(seed, order, served or Traffic(prompt_tokens=0, rounds=0)), 0.0, 0
    for candidate in seed.candidates:
        if candidate.instance_id is None:
            continue
        usd += transfer_usd(candidate, taken.get(candidate.name, 0), sent.get(candidate.name, 0))
        if (span := spans.get(records.box_key(candidate.instance_id))) is None:
            continue
        start, end = span
        usd += ((end or now) - start).total_seconds() / SECONDS_PER_HOUR * candidate.usd_per_hour
        if end is None:
            usd_per_hour += candidate.usd_per_hour
            held += 1
    return Billed(spent_usd=usd, usd_per_hour=usd_per_hour, held=held)


def burst_bytes(place_dir: Path) -> tuple[dict[str, int], dict[str, int]]:
    """The bytes every burst took in and sent, the placement's record's and each one's kept before a burst ran again
    (`edges.kept_bursts`), by candidate name; none before a burst ran, and none for a refusal's record, which moved
    nothing (`edges.burst_of`)."""
    taken: dict[str, int] = {}
    sent: dict[str, int] = {}
    bursts, current = kept_bursts(place_dir), place_dir / records.BURST
    if current.is_file() and (held := burst_of(current)) is not None:
        bursts.append(held)
    for burst in bursts:
        for edge in burst.edges:
            # why: a sender whose message was refused may have sent every frame it was asked for
            moved = (burst.frames if edge.sent is None else edge.sent) * burst.frame_bytes
            sent[edge.src] = sent.get(edge.src, 0) + moved
            taken[edge.dst] = taken.get(edge.dst, 0) + moved
    return taken, sent


def transfer_usd(candidate: Candidate, taken_bytes: float, sent_bytes: float) -> float:
    """What `candidate`'s transfer costs: the bytes taken in at its download price and those sent at its upload price,
    an AWS box's sent bytes at AWS's internet egress price, a missing upload price counted as none."""
    sent_price = EGRESS_USD_PER_GB if _on_aws(candidate) else candidate.usd_per_upload_gb or 0.0
    return (taken_bytes * candidate.usd_per_download_gb + sent_bytes * sent_price) / GB


def search_spend(place_dir: Path, served: Collection[str], now: datetime) -> SearchSpend:
    """The money the placement in `place_dir` spent on the candidates outside `served`, the ring's names, priced to
    `now` for a box still held."""
    seed = records.read(place_dir, records.SEED, Seed)
    hours = held_hours(place_dir, now)
    taken, sent = burst_bytes(place_dir)
    unserved: list[Unserved] = []
    for candidate in seed.candidates:
        if candidate.name in served or candidate.instance_id is None:
            continue
        box = records.box_key(candidate.instance_id)
        held = hours.get(box, 0.0)
        moved_in, moved_out = taken.get(candidate.name, 0), sent.get(candidate.name, 0)
        usd = held * candidate.usd_per_hour + transfer_usd(candidate, moved_in, moved_out)
        unserved.append(
            Unserved(
                name=candidate.name,
                box=box,
                hours=held,
                usd_per_hour=candidate.usd_per_hour,
                taken_gb=moved_in / GB,
                sent_gb=moved_out / GB,
                usd=usd,
            )
        )
    return SearchSpend(
        unserved=unserved,
        hours=sum(u.hours for u in unserved),
        transfer_gb=sum(u.taken_gb + u.sent_gb for u in unserved),
        usd=sum(u.usd for u in unserved),
    )


def hop_costs(place_dir: Path, prompt_tokens: int = PROMPT_TOKENS) -> list[HopCost]:
    """Each hop of the chosen ring, head first and the closing hop last, with its measured round trip and rate and its
    two frames' bytes and times over that rate (`HopCost`)."""
    seed = records.read(place_dir, records.SEED, Seed)
    choice = records.read(place_dir, records.CHOICE, Choice)
    edges = {(edge.src, edge.dst): edge for edge in choice.edges}
    order = choice.order
    wide_verify = wide_head(seed.model_id, Operation.DECODE, seed.drafts + 1, seed.stages).length
    wide_prompt = wide_head(seed.model_id, Operation.PREFILL, prompt_tokens, seed.stages).length
    plan_verify = plan_head(seed.model_id, Operation.DECODE, seed.drafts + 1).length
    plan_prompt = plan_head(seed.model_id, Operation.PREFILL, prompt_tokens).length
    costs: list[HopCost] = []
    for index, src in enumerate(order):
        dst = order[(index + 1) % len(order)]
        closing = index == len(order) - 1
        edge = edges.get((src, dst))
        mbit_s = edge.mbit_s if edge is not None else None
        verify, prompt = (plan_verify, plan_prompt) if closing else (wide_verify, wide_prompt)
        costs.append(
            HopCost(
                src=src,
                dst=dst,
                closing=closing,
                rtt_ms=edge.rtt_ms if edge is not None else None,
                mbit_s=mbit_s,
                verify_bytes=verify,
                verify_ms=over(verify, mbit_s),
                prompt_tokens=prompt_tokens,
                prompt_bytes=prompt,
                prompt_ms=over(prompt, mbit_s),
            )
        )
    return costs


def over(size_bytes: int, mbit_s: float | None) -> float | None:
    """The milliseconds `size_bytes` take at `mbit_s`, None at no measured rate."""
    if mbit_s is None or mbit_s <= 0:
        return None
    return size_bytes * BITS_PER_BYTE / (mbit_s * MBIT) * MS_PER_S


def write_costs(place_dir: Path, run_dir: Path, served: Collection[str], now: datetime) -> Path:
    """The search spend and each hop's costs, written whole to the run's COSTS; its path."""
    spend = search_spend(place_dir, served, now)
    record = {"utc": now.isoformat(), "search": asdict(spend), "hops": [asdict(hop) for hop in hop_costs(place_dir)]}
    path = run_dir / COSTS
    replaced(path, json.dumps(record, indent=1) + "\n")
    return path


class _Admitted(msgspec.Struct, frozen=True):
    """The two fields of an event line that `traffic` reads; every other field is passed over."""

    event_name: str = ""
    prompt_count: int = 0


ADMITTED: Final = "session.request.admitted"
_EVENT: Final = msgspec.json.Decoder(_Admitted)


def traffic(
    events: Iterable[bytes],
    round_lines: int,
    *,
    pulled_bytes: Mapping[str, int] | None = None,
    weight_bytes: Mapping[str, int] | None = None,
) -> Traffic:
    """The traffic the tail's event lines `events` and its count of round records show: every admitted request's
    prompt tokens (`prompt_count`), and the rounds; with the pulls' bytes and the stages' weight bytes as given. A
    line that isn't an admitted request's event counts nothing (`_event`)."""
    admitted = (event for line in events if (event := _event(line)) is not None and event.event_name == ADMITTED)
    prompts = sum(max(event.prompt_count, 0) for event in admitted)
    return Traffic(
        prompt_tokens=prompts, rounds=round_lines, pulled_bytes=pulled_bytes or {}, weight_bytes=weight_bytes or {}
    )


def _event(line: bytes) -> _Admitted | None:
    """The fields `traffic` reads of one event line, None for a line that isn't a JSON object of them."""
    try:  # boundary: a record line from a rented box, untrusted; a line that isn't an event counts nothing
        return _EVENT.decode(line)
    except msgspec.DecodeError:
        return None


class _FetchEvent(msgspec.Struct, frozen=True):
    """The fields of a fetch's event line that `fetched_bytes` and `fetched_seconds` read; every other field is passed
    over."""

    event_name: str = ""
    file_name: str = ""
    byte_count: int = 0
    fetch_ms: int = 0
    store_range_count: int = 0
    hub_range_count: int = 0
    reason: str = ""


_FETCH_EVENT: Final = msgspec.json.Decoder(_FetchEvent)
FETCHED: Final = EventName.ENGINE_WEIGHTS_FETCHED.value
RETRIED: Final = EventName.ENGINE_WEIGHTS_RETRIED.value
SOURCE_FAILED: Final = EventName.ENGINE_SOURCE_FAILED.value


def fetched_bytes(events: Iterable[bytes]) -> int:
    """The bytes a stage's fetch downloaded, from its record's event lines `events` (`pluralis.engine.fetch`): each
    file it took a range of from a source (FETCHED; a file already in place took none) at its size, and that size once
    more for a file whose store copy failed its digest, since the Hub's then came whole (SOURCE_FAILED with
    `Engine.digest_mismatch`); and each attempt the record names as failed, asked again (RETRIED) or handed to the
    next source (SOURCE_FAILED), at a whole range of its file (`Engine.range_bytes`), the most it could have brought,
    since the record keeps no count of a failed attempt's bytes. A line that isn't a fetch's event counts nothing."""
    read = [event for line in events if (event := _fetch_event(line)) is not None]
    sizes = {event.file_name: max(event.byte_count, 0) for event in read if event.event_name == FETCHED}
    return sum(_downloaded(event, sizes.get(event.file_name, models.engine().range_bytes)) for event in read)


def fetched_seconds(events: Iterable[bytes]) -> float:
    """The seconds a stage's fetch took from its start until the last file it placed was in place, from its record's
    event lines `events`: the largest `fetch_ms` its FETCHED events give, 0 when it placed none."""
    read = [event for line in events if (event := _fetch_event(line)) is not None and event.event_name == FETCHED]
    return max((max(event.fetch_ms, 0) for event in read), default=0) / 1000.0


def _downloaded(event: _FetchEvent, size: int) -> int:
    """The bytes one of a fetch's events counts in `fetched_bytes`, `size` its file's."""
    engine = models.engine()
    match event.event_name:
        case name if name == FETCHED:
            return size if event.store_range_count + event.hub_range_count > 0 else 0
        case name if name == SOURCE_FAILED and event.reason == engine.digest_mismatch:
            return size
        case name if name in {RETRIED, SOURCE_FAILED}:
            return min(engine.range_bytes, size)
        case _:
            return 0


def _fetch_event(line: bytes) -> _FetchEvent | None:
    """The fields `fetched_bytes` and `fetched_seconds` read of one event line, None for a line that isn't a JSON
    object of them."""
    try:  # boundary: a fetch's record from a rented box, untrusted; a line that isn't an event counts nothing
        return _FETCH_EVENT.decode(line)
    except msgspec.DecodeError:
        return None


def serving_usd(seed: Seed, order: Sequence[str], served: Traffic) -> float:
    """What `served`, the ring `order`'s traffic, costs at each box's prices: each wide hop's prompt rows and verify
    frames taken in by its destination and sent by its source, the closing hop's plan frames the same, each stage's
    weights taken in by its box, and each box's pulled bytes sent by that box. A prompt position's row holds its
    drafter taps too, where the model's frames carry them, which overstates a prompt longer than the drafter's window,
    whose older positions' taps no frame carries."""
    by_name = {candidate.name: candidate for candidate in seed.candidates}
    spec = models.model(seed.model_id)
    row = math.prod(spec.position_shape) + (0 if spec.tap_shape is None else math.prod(spec.tap_shape))
    row_bytes = row * ELEMENT_BYTES[spec.position_dtype]
    wide = served.prompt_tokens * row_bytes + served.rounds * seed.verify_bytes
    closing = served.rounds * seed.plan_bytes
    usd = 0.0
    for index, src in enumerate(order):
        dst = order[(index + 1) % len(order)]
        moved = closing if index == len(order) - 1 else wide
        usd += transfer_usd(by_name[src], 0, moved) + transfer_usd(by_name[dst], moved, 0)
    usd += sum(transfer_usd(by_name[name], size, 0) for name, size in served.weight_bytes.items())
    return usd + sum(transfer_usd(by_name[name], 0, size) for name, size in served.pulled_bytes.items())


def spent_usd(place_dir: Path, order: Sequence[str], served: Traffic, now: datetime) -> float:
    """The run's spend to `now` with the traffic `served` on the ring `order` (`billed`)."""
    return billed(place_dir, now, order, served).spent_usd


def ring_usd_per_hour(seed: Seed, order: Sequence[str]) -> float:
    """The ring's boxes' hourly price, summed."""
    prices = {candidate.name: candidate.usd_per_hour for candidate in seed.candidates}
    return sum(prices[name] for name in order)


def _on_aws(candidate: Candidate) -> bool:
    """Whether `candidate` is an AWS box."""
    return candidate.instance_id is not None and provider_of(candidate.instance_id) == AWS


def now_utc() -> datetime:
    """The wall clock's now, in UTC."""
    return datetime.now(UTC)


def lines_of(paths: Iterable[Path]) -> list[bytes]:
    """Every line of the files `paths` names that exist, as bytes."""
    return [line for path in paths if path.is_file() for line in path.read_bytes().splitlines()]
