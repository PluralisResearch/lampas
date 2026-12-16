"""The offers vast lists for the seed's search, an offer of every machine its query matches, though each read shows a
sample of them.

vast answers `search offers` with at most 64 offers a read, whatever `--limit` asks, and shows one random offer of each
bundle of similar offers, so two identical reads list different offers and neither lists them all. So the search reads
its query, narrowed to the countries named, again and again, each read leaving out every machine listed so far
(`machine_id notin [..]`), until a read lists none: every machine vast holds for the query has then shown an offer,
whichever offers each read showed, and a read cut at its limit loses none, since the next leaves its machines out. One
offer a machine is all a ring can use, since no two of its stages share a vast host. A read that lists offers but no
new machine means vast ignored the exclusion, and the search is refused rather than read again. At most READS_A_WINDOW
reads go in any READ_WINDOW_S, since vast refused reads past about 30 in 30 s with HTTP 429.

Precedent: our exact count of vast's RTX PRO 6000 machines, whose machine loop this takes. Changed: it runs through the
vast CLI with the seed's query and options, and merges the offers by offer id. Left out: its exclusion by offer id,
which vast didn't honour, and its reads of a machine alone.
"""

import re
import time
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from typing import Final, cast

from pluralis.cli import stops
from pluralis.cli.placement.offer_sets import SeedRefusedError
from pluralis.cli.vast import RATE_WINDOW_S, Vast

# why: at most READS_A_WINDOW reads in any READ_WINDOW_S seconds, the window of vast's rate limit, under the about 30
# in 30 s past which vast answered HTTP 429
READS_A_WINDOW: Final = 25
READ_WINDOW_S: Final = RATE_WINDOW_S
COUNTRY_CODE: Final = re.compile(r"[A-Z]{2}")
IGNORED_EXCLUSION: Final = (
    "vast's offer search listed again only machines it was asked to leave out, so it can't show every offer; "
    "run the step again, and check the vast CLI's version if it repeats"
)


def country_of(location: object) -> str | None:
    """The ISO 3166-1 code a listing's geolocation ends with (`Czechia, CZ`, `Texas, US`), or None."""
    code = location.rpartition(", ")[2].strip() if isinstance(location, str) else ""
    return code if COUNTRY_CODE.fullmatch(code) else None


def offers(
    vast: Vast,
    query: str,
    options: Sequence[str],
    *,
    countries: Collection[str] = (),
    limit: int,
) -> list[object]:
    """The offers vast lists for `query` with `options` (`search offers`), in `countries`, ISO 3166-1 codes, when any
    are named and anywhere otherwise, at least one of every machine, each once, cheapest an hour first, through reads
    that leave out the machines listed so far. A reply that is no list of offers, or a read that lists no new machine,
    is refused by name. `limit`, the most offers one read may list, needs no check, since a read cut there loses no
    machine."""
    del limit
    market = _Reads(vast=vast, query=query, options=tuple(options))
    market.every_machine(set(countries))
    return list[object](sorted(market.found.values(), key=_price))


@dataclass(kw_only=True)
class _Reads:
    """The reads of one search, when each started on the monotonic clock, the machines they listed, and the offers
    they found, by offer id."""

    vast: Vast
    query: str
    options: tuple[str, ...]
    started: list[float] = field(default_factory=list[float])
    machines: set[int] = field(default_factory=set[int])
    found: dict[object, dict[str, object]] = field(default_factory=dict[object, dict[str, object]])

    def read(self, where: str) -> list[dict[str, object]]:
        """One read of the query narrowed by `where`, once fewer than READS_A_WINDOW started in the last READ_WINDOW_S;
        its offers."""
        if len(self.started) >= READS_A_WINDOW:
            stops.pause(max(0.0, self.started[-READS_A_WINDOW] + READ_WINDOW_S - time.monotonic()))
        self.started.append(time.monotonic())
        reply = self.vast.call("search", "offers", f"{self.query} {where}".strip(), *self.options)
        if not isinstance(reply, list):
            message = (
                f"vast's offer search answered with a JSON {type(reply).__name__}, not a list of offers; run the "
                "step again, and check the vast CLI's version if it repeats"
            )
            raise SeedRefusedError(message)
        return [cast("dict[str, object]", row) for row in cast("list[object]", reply) if isinstance(row, dict)]

    def every_machine(self, countries: Collection[str]) -> None:
        """Read the query, in `countries` when any are named, each read leaving out every machine listed so far, until
        a read lists none, keeping the offers in `countries` not found before, by offer id; a read that lists offers
        but no new machine is refused (IGNORED_EXCLUSION), since every later read would list the same."""
        narrowed = f"geolocation in [{','.join(sorted(countries))}]" if countries else ""
        # why: each read lists a machine not listed before or ends the loop, so the reads number at most the machines
        # vast lists for the query, plus one
        while rows := self.read(f"{narrowed} {self._leaving_out()}".strip()):
            listed = {machine for row in rows if (machine := _machine(row)) is not None}
            if not listed - self.machines:
                raise SeedRefusedError(IGNORED_EXCLUSION)
            self.machines |= listed
            for row in rows:
                if not countries or country_of(row.get("geolocation")) in countries:
                    self.found.setdefault(row.get("id", repr(row)), row)

    def _leaving_out(self) -> str:
        """The query's term that leaves out every machine listed so far, or none before the first read, since the vast
        CLI refuses an empty list."""
        return f"machine_id notin [{','.join(map(str, sorted(self.machines)))}]" if self.machines else ""


def _machine(row: dict[str, object]) -> int | None:
    """The vast machine a listed offer is on (`machine_id`), or None when the listing names none."""
    value = row.get("machine_id")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _price(row: dict[str, object]) -> float:
    """A record's USD an hour (`dph_total`), by which the search orders offers; infinite when it has none."""
    value = row.get("dph_total")
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else float("inf")
