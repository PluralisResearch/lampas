"""Each box's own expected end, which a run's estimate prices the box's compute to wherever it's checked against the
run's cap: the plan's, the seed's, the census's, each add's and each extension's. A run rents more candidates than its
ring has places and releases every box outside the ring once the ring is chosen, so such a box bills until that
release, not to the guard instant every box is armed for. Each estimate prices every box's compute to its guard
(`rental.run_cost`), what a session that dies could bill, and `Ends.past_usd` is what that counts past each box's own
end, which the cap's check takes off:

- a box the run no longer holds ended before the estimate, so it's priced to the estimate's moment at most;
- of the boxes the run holds, the ring's places, its stages and its spare, end where the estimate prices them to. No
  step before the ring serves names them for sure, so they're taken as the boxes that count the most past the release,
  which bounds the spend of any ring the run can choose;
- every other box it holds ends at its release after choose, at most the hours every guard allows to place and load
  (`setup_hours`) from the estimate on, since the run releases it before the ring loads.

Transfer stays priced as the estimate prices it, every box's downloads and frames to its guard. The guards still end
every box at the deadline, so a session that dies before its release can bill past the cap: the cap limits what the
run is expected to bill. What an estimate takes off for the boxes held is at most what the plan took off for its own
set (`most_past_usd`), so under a cap every box a run rents, a fill, a dearer offer in a refused pick's place, is
admitted only while the boxes held bill at most that past the cap to their guards. A run whose seed is given no cap,
as every user's run is, admits each box at any price, a fill or a dearer offer alike, and its warning says that any
machine rented beyond the plan's set costs extra (`pricing.warning_line`).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Self

# units: hours. Placement and setup take about 1.0 h on V4 Flash's 3 stages and 1.5 h on Pro's 11, so every guard
# allows the line through both
SETUP_HOURS_BASE: Final = 1.0
SETUP_BASE_STAGES: Final = 3
SETUP_HOURS_PER_STAGE: Final = 0.0625


def setup_hours(stages: int) -> float:
    """The hours every guard allows a ring of `stages` stages to place and set up before its serving hours
    (SETUP_HOURS_BASE and its slope), a backstop over the modelled time (`run_steps.modelled_setup_hours`)."""
    return SETUP_HOURS_BASE + SETUP_HOURS_PER_STAGE * max(stages - SETUP_BASE_STAGES, 0)


@dataclass(frozen=True, slots=True)
class Priced:
    """One box as an estimate prices it: its USD an hour, the hours of compute the estimate counts for it from the
    estimate's moment on, and whether the run still holds it."""

    usd_per_hour: float
    hours: float
    held: bool = True


@dataclass(frozen=True, slots=True, kw_only=True)
class Ends:
    """What a run's boxes are priced to: the ring's places, its stages and its spare, the hours from an estimate to
    the release of every box outside the ring, and the most an estimate takes off for the held boxes' hours past that
    release, in USD, none for no bound."""

    places: int
    release_h: float
    most_past_usd: float = math.inf

    @classmethod
    def of(cls, stages: int, *, spare: bool, most_past_usd: float | None = None) -> Self:
        """The ends of a ring of `stages` stages, with its spare when `spare`, released `setup_hours` on, and what an
        estimate takes off for the held boxes held to `most_past_usd`, when given."""
        most = math.inf if most_past_usd is None else most_past_usd
        return cls(places=stages + int(spare), release_h=setup_hours(stages), most_past_usd=most)

    def past_usd(self, boxes: Sequence[Priced]) -> float:
        """What an estimate that prices each of `boxes` for its hours counts past the box's own end, in USD (the
        module's rules): a box no longer held all its hours, and each held box past the ring's places its hours past
        the release, these at most `most_past_usd` together."""
        gone = sum(box.usd_per_hour * max(box.hours, 0.0) for box in boxes if not box.held)
        past = [box.usd_per_hour * max(box.hours - self.release_h, 0.0) for box in boxes if box.held]
        return gone + min(sum(sorted(past, reverse=True)[self.places :]), self.most_past_usd)
