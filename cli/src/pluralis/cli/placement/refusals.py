"""Why a placement step ended the search, in a form a run command words for its user: a reason from a closed set
(`Reason`) and the facts behind it, which the step that ended the search writes to its run folder (`refused`) beside
its own record and its operator line, and `up` and `reproduce` read once the search ends (`read`), so after the release
they say what happened, what became of the machines and what was spent in their own words. The reason is the cause, not
the last symptom: a choose that seats no ring only because a measurement barred some hops names that bar
(`attribution`), the routes a trace refused, the connections no burst measured, or the connections that never connected
or that a probe, burst, survey or lap found lossy, unreachable or stalled. A step that ends for a reason outside the
set writes none, and the run command says which step stopped. Each step of the search starts with the record cleared
(`cleared`) and the release neither clears nor writes it, so it holds the refusal of the step that ended the search, if
any, once the run ends.
"""

from enum import StrEnum
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli.placement import records

REFUSAL: Final = "refusal.json"


class Reason(StrEnum):
    """Why the search ended: no ring keeps the round-trip bar, too few machines passed their checks to seat one, a
    hop's route wasn't shown to cross the public internet, a hop's connection lost packets, stalled or never
    connected, no burst measured a hop's connection, no ring keeps the first-token budget, the provider failed or
    refused a call, or the machines that answer are short of a ring and the search may rent no more."""

    ROUND_TRIPS = "round_trips"
    TOO_FEW = "too_few"
    ROUTE = "route"
    CONNECTION = "connection"
    UNMEASURED = "unmeasured"
    TTFT = "ttft"
    PROVIDER = "provider"
    SHORT = "short"


class Refusal(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True):
    """Why a step ended the search, and its facts: the step; for ROUND_TRIPS, the bar's mean and the mean hop round
    trip in ms of the cheapest ring of the machines held without it, None when the search found none or a hop it could
    take had no timed round trip; for TOO_FEW, the machines that passed their checks, the ring's stages and the hop
    ceiling in ms, None from the check, which judges no round trip; for ROUTE, CONNECTION and UNMEASURED, the hops of
    the ring traced, or of the ring that bar's hops seat once given back, and how many of them it barred, as routes not
    shown to cross, as connections that lost packets, stalled or never connected, or as connections no burst measured;
    for TTFT, the first-token gate in s; for PROVIDER, the provider, None when it isn't vast, and whether it refused
    calls as too frequent; for SHORT, the ring's stages, the machines it still lacks and what bounded the search: the
    most machines it rents, its stop in USD, or neither when it rented and started no more."""

    reason: Reason
    step: str
    limit_ms: float | None = None
    ceiling_ms: float | None = None
    mean_ms: float | None = None
    passed: int | None = None
    stages: int | None = None
    hops: int | None = None
    barred: int | None = None
    gate_s: float | None = None
    provider: str | None = None
    rate_limited: bool = False
    short: int | None = None
    rentals: int | None = None
    stop_usd: float | None = None


def refused(run_dir: Path, refusal: Refusal) -> None:
    """`refusal` as the run folder's REFUSAL, over any earlier one."""
    records.write(run_dir, REFUSAL, refusal)


def cleared(run_dir: Path) -> None:
    """The run folder's REFUSAL removed, as a step starts."""
    (run_dir / REFUSAL).unlink(missing_ok=True)


def read(run_dir: Path) -> Refusal | None:
    """The run folder's REFUSAL, None when no step wrote one."""
    path = run_dir / REFUSAL
    return records.read(run_dir, REFUSAL, Refusal) if path.is_file() else None
