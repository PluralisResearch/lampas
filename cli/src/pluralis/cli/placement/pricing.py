"""The price of a user's run before anything rents, for the plan (`areas`): what a run in an area of vast's is expected
to bill at most (`priced`, the plan's step 5), the line that says it, the warning that the run can cost a lot
(`warning_line`), and the refusal of a run whose vast balance is under that bound (`balance_refusal`). A user's run
takes no cap, so the warning is what the user reads about cost before anything rents, and its figures price the
machines the plan's set rents: any machine rented beyond them, in place of one vast refuses or that fails its checks,
costs extra, which the warning says. The bound counts the ring's stages to their guards' deadline and every other
candidate to its release once the ring is chosen (`ends`); the worst case counts every candidate to its guard, as a
session that stops before its release leaves them; what it's expected to spend counts the run's own time, since a run
can end long before its deadline, as `reproduce` ends once it has measured its parts.
"""

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

from pluralis.cli.console import duration
from pluralis.cli.part_pull import PULLING
from pluralis.cli.placement.ends import Ends
from pluralis.cli.placement.offer_sets import IMAGE_DOWNLOAD_GB, own_end_usd, spend_usd
from pluralis.cli.provision import SETUP_DOWNLOAD_GB
from pluralis.cli.rental import OfferRule, run_cost
from pluralis.cli.ring_part import PART_COPY_BYTES

if TYPE_CHECKING:
    from pluralis.cli.placement.areas import Area, Run

# units: bytes a GB, as vast prices a transfer
GB: Final = 1e9


@dataclass(frozen=True, slots=True, kw_only=True)
class Price:
    """What the machines a plan's set rents can bill on vast in USD: at most, the ring's stages to their guard and
    every other candidate to its release after choose (`ends`), which the balance must cover; what at most takes off
    every candidate's bill to its guard that way, rounded up to the cent, which the seed's words carry so every later
    estimate takes off no more (`Ends.most_past_usd`); and the spend expected."""

    at_most: float
    past: float
    expected: float

    @property
    def worst(self) -> float:
        """The most the run's candidates bill if every one runs to its guard, as a session that stops before the
        search ends leaves them: at most with what it takes off for the candidates released after choose."""
        return self.at_most + self.past


@dataclass(frozen=True, slots=True)
class Approved:
    """The spend in USD a preregistration approves for its run, which the run's price takes as its expected spend,
    since a preregistration holds no hours its parts serve."""

    usd: float


def priced(area: "Area", rule: OfferRule, run: "Run") -> Price:
    """What a run in `area` can bill under the seed's `rule` (step 5), its candidates the set's picks. At
    most counts the ring's stages to their guard, `--hours` out, and every other candidate to its release once the
    ring is chosen, at the end of the setup hours every guard allows, as every later estimate prices it (`Ends.of`,
    `own_end_usd`), each with its downloads and frames, and the minute pulls of every stage from the modelled setup
    (`run.setup_hours`) to the guard, each pull an allowance of one PART_COPY_BYTES file a minute, the largest a pull
    brings home, sent at the stage's upload price (the live check counts what they really send).
    Past is what at most takes off the candidates' bill to their guards (`spend_usd`). Expected counts the run's own
    time, never its guard's: every candidate's image and compute for the modelled setup, then the stages for the hours
    the run serves with their setup's downloads, weights and frames, each stage at the candidates' mean; or the spend
    its preregistration approves (`Approved`)."""
    args, setup_h, serving = run.args, run.setup_hours, run.serving
    frames_gb_an_hour = rule.upload_gb / rule.hours
    pulls_gb = max(args.hours - setup_h, 0.0) * 3600.0 / PULLING.every_s * PART_COPY_BYTES / GB
    boxes = area.picks
    uploads = sorted((pick.offer.usd_per_upload_gb or 0.0 for pick in boxes), reverse=True)[: args.stages]
    ends = Ends.of(args.stages, spare=not args.no_spare)
    pulls_usd = pulls_gb * sum(uploads)
    own_end = own_end_usd(boxes, rule, ends)
    at_most, past = own_end + pulls_usd, math.ceil(round(100 * (spend_usd(boxes, rule) - own_end), 6)) / 100
    if isinstance(serving, Approved):
        expected = serving.usd
    else:
        placing = replace(rule, hours=setup_h, download_gb=IMAGE_DOWNLOAD_GB, upload_gb=0.0)
        staged = replace(
            rule,
            hours=serving,
            download_gb=SETUP_DOWNLOAD_GB + args.stage_gb + frames_gb_an_hour * serving,
            upload_gb=frames_gb_an_hour * serving,
        )
        expected = sum(run_cost(pick.offer, placing) for pick in boxes)
        expected += args.stages / len(boxes) * sum(run_cost(pick.offer, staged) for pick in boxes)
    return Price(at_most=at_most, past=past, expected=expected)


def price_line(price: Price, run: "Run") -> str:
    """The price line: the spend expected, the preregistration's for a run whose preregistration approves it, and the
    plan's set billing the ring to the deadline its guards are armed for and every other machine to its release once
    the ring is chosen (`priced`); the `time` line gives the run's own hours."""
    basis = ", as the preregistration approves" if isinstance(run.serving, Approved) else ""
    limit = duration(run.args.hours * 3600)
    most = (
        f"or {price.at_most:.2f} USD if the ring's machines run to their {limit} limit and the rest shut down once "
        "it's chosen"
    )
    return f"about {price.expected:.2f} USD in all{basis}, {most}"


def warning_line(price: Price | None, *, rented: int, stages: int, most: bool) -> str:
    """The one line before anything rents that warns the run can cost a lot: with a plan's `price`, the spend expected
    and the worst case (`Price.worst`), both for the `rented` machines of the plan's set; with none, as for an
    operator's run, whose seed options place it, that no plan prices it. Then how many are beyond the ring's `stages`,
    rented to time their round trips and find the ring, "up to" that many when `rented` is the most the run rents
    (`most`), as an operator's seed rents up to its count, and that any machine rented beyond those costs extra, in
    place of one vast refuses or that fails its checks, since no figure here counts them."""
    beyond = max(rented - stages, 0)
    more = f"{beyond} more machine{'' if beyond == 1 else 's'}" if beyond else "no more machines"
    figures = (
        f"about {price.expected:.2f} USD, or {price.worst:.2f} USD if this computer stops before the search ends"
        if price is not None
        else "its seed options place it, so no plan prices it"
    )
    bound = "up to " if most and beyond else ""
    return (
        f"this run can cost a lot: {figures}; it rents {bound}{more} than the ring's {stages} to time round trips and "
        "find the ring, and any machine it rents beyond those, in place of one that's refused or fails or to seat a "
        "faster ring, costs extra"
    )


def balance_refusal(price: Price, credit_usd: float) -> str | None:
    """Why a run priced at `price` doesn't rent on a vast balance of `credit_usd`: under what it's expected to bill at
    most; None when the balance covers that."""
    if credit_usd >= price.at_most:
        return None
    return (
        f"refused: your vast balance is {credit_usd:.2f} USD and this run is expected to bill up to "
        f"{price.at_most:.2f} USD on vast; add credit and rerun"
    )
