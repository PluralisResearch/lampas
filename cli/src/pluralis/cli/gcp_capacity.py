"""How obtainable a spot box is in each GCP zone, read before it is rented from Compute Engine's capacity advisor
(`regions.advice.capacity`, compute beta), which creates nothing: one request a zone, for one spot VM of the machine
with that zone its only target, whose reply scores how likely a create gets the VM now (`obtainability`, 0 to 1) and
how long the VM is estimated to run before GCP preempts it (`estimatedUptime`). A zone's price says nothing about
either, and a create in a zone the advisor scores low can succeed and be preempted minutes later, so a rental tries
zones by the advisor's scores first and by price only among zones it scores alike (`ranked`).

The advisor has no gcloud command, so it is read over REST as the billing catalog is (`gcp_prices.catalog`): with the
configuration's own access token, held for the read alone (`Gcp.token`), sent only to Compute Engine over https or to
this machine's loopback, its quota the project's own, a redirect refused, and each request bounded by ADVICE_TIMEOUT_S,
ADVICE_BYTES and, when the Gcp carries a rental's deadline, what is left of it. A zone whose advice doesn't read (a
token gcloud can't print, an HTTP error, a reply with no scores) gets no score made up for it: it ranks after every
advised zone, by price, and one line names it with the reason.
"""

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Final, cast, override
from urllib.parse import urlsplit

from pluralis.cli.gcp import Gcp, GcpError, Machine
from pluralis.cli.gcp_prices import LOOPBACK, QUOTA_HEADER, GcpOffer
from pluralis.cli.lines import say
from pluralis.cli.stops import Threads

# why: Compute Engine's beta API, which alone serves the capacity advisor, and the host the login's token may go to
ADVICE_URL: Final = "https://compute.googleapis.com/compute/beta"
COMPUTE_HOST: Final = "compute.googleapis.com"
# units: seconds one zone's request may take, from its request to its last byte; bytes a reply may hold, where one
# zone's advice is under 1 KB
ADVICE_TIMEOUT_S: Final = 20.0
ADVICE_BYTES: Final = 1 << 16
# why: the zones asked at once; one answers in about 0.5 s, so a G4's 47 zones take about 6 s with the token's read,
# rather than about 25
ADVICE_WORKERS: Final = 8
# why: a protobuf Duration as JSON writes it, seconds with an `s`, such as `3600s` or `1.5s`
DURATION: Final = re.compile(r"\d+(\.\d+)?s")


class _Unredirected(urllib.request.HTTPRedirectHandler):
    """Refuses every redirect, which urllib would follow with the Authorization header, to any host."""

    @override
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


# why: the advisor's reads, which carry the login's token, so a reply that redirects ends the read rather than taking
# the token to wherever it points
_OPENER: Final = urllib.request.build_opener(_Unredirected)


@dataclass(frozen=True, slots=True, kw_only=True)
class Advice:
    """The advisor's scores for one spot VM in one zone: how likely a create gets it now, from 0 to 1, and how long it
    is estimated to run before a preemption, in seconds."""

    obtainability: float
    uptime_s: float


# why: a zone's offer with the advisor's scores for it, None when its advice didn't read
type Choice = tuple[GcpOffer, Advice | None]


def advice_text(advice: Advice | None) -> str:
    """The scores a zone was chosen by, as the renting line shows them."""
    if advice is None:
        return "no capacity advice"
    return f"obtainability {advice.obtainability:g}, estimated uptime {advice.uptime_s:g} s"


def advise(gcp: Gcp, zones: Sequence[str], machine: Machine, *, url: str = ADVICE_URL) -> dict[str, Advice]:
    """The advisor's scores for one spot `machine` in each of `zones` whose advice reads (`_replies`); one line names
    the zones whose advice didn't, grouped by why, and says they rank after every advised zone, by price."""
    replies = _replies(gcp, zones, machine, url)
    scores = {zone: reply for zone, reply in replies.items() if isinstance(reply, Advice)}
    unread: dict[str, list[str]] = {}
    for zone, reply in sorted(replies.items()):
        if isinstance(reply, str):
            unread.setdefault(reply, []).append(zone)
    if unread:
        reasons = "; ".join(f"{', '.join(named)}: {reason}" for reason, named in unread.items())
        then = "they rank after every advised zone, by price" if scores else "every zone ranks by price alone"
        say(f"failed: GCP's capacity advice ({reasons}); {then}")
    return scores


def _replies(gcp: Gcp, zones: Sequence[str], machine: Machine, url: str) -> dict[str, Advice | str]:
    """Each zone's advice or why it didn't read, ADVICE_WORKERS zones asked at once with the configuration's token; no
    token is read when `url` is neither Compute Engine over https nor on this machine's loopback, since the token
    opens the configuration's account."""
    parts = urlsplit(url)
    if not ((parts.scheme, parts.hostname) == ("https", COMPUTE_HOST) or parts.hostname in LOOPBACK):
        return dict.fromkeys(zones, f"{parts.hostname} is not {COMPUTE_HOST}, so no token goes to it")
    if not zones:
        return {}
    try:  # boundary: gcloud's token for the advisor; one it can't print leaves every zone unadvised, never the rent
        token = gcp.token()
    except GcpError as error:
        return dict.fromkeys(zones, str(error))
    with Threads(ADVICE_WORKERS) as pool:
        return dict(zip(zones, pool.map(partial(_zone_advice, gcp, token, url, machine=machine), zones), strict=True))


def _zone_advice(gcp: Gcp, token: str, url: str, zone: str, machine: Machine) -> Advice | str:
    """The advice for one spot `machine` in `zone` alone, or why it didn't read."""
    bound = ADVICE_TIMEOUT_S if gcp.deadline is None else gcp.deadline.bound(ADVICE_TIMEOUT_S)
    if bound <= 0:
        return "the rental's deadline has passed, so no read starts"
    region = zone.rsplit("-", 1)[0]
    asked = {
        "distributionPolicy": {"targetShape": "ANY_SINGLE_ZONE", "zones": [{"zone": f"zones/{zone}"}]},
        "instanceFlexibilityPolicy": {"instanceSelections": {"box": {"machineTypes": [machine.name]}}},
        "instanceProperties": {"scheduling": {"provisioningModel": "SPOT"}},
        "size": 1,
    }
    request = urllib.request.Request(  # noqa: S310  # why: Compute Engine's fixed https URL, or a test's loopback one
        f"{url}/projects/{gcp.project}/regions/{region}/advice/capacity",
        data=json.dumps(asked).encode(),
        headers={"Authorization": f"Bearer {token}", QUOTA_HEADER: gcp.project, "Content-Type": "application/json"},
        method="POST",
    )
    try:  # boundary: the advisor over the public internet; a request that fails or doesn't read leaves its zone
        reply = json.loads(_reply(request, bound))
    except urllib.error.HTTPError as error:
        return f"HTTP {error.code}"
    except TimeoutError:
        return f"no reply within {bound:.0f} s"
    except urllib.error.URLError as error:
        return f"no connection ({error.reason})"
    except (OSError, http.client.HTTPException, ValueError, RecursionError) as error:
        return f"a reply that doesn't read ({type(error).__name__})"
    return _scores(reply)


def _reply(request: urllib.request.Request, bound_s: float) -> bytes:
    """A reply's body, every byte of it within `bound_s` of the request, since urllib's timeout bounds each socket call
    alone; TimeoutError past the bound, ValueError past ADVICE_BYTES."""
    end, chunks, size = time.monotonic() + bound_s, list[bytes](), 0
    with _OPENER.open(request, timeout=bound_s) as reply:
        while chunk := reply.read1(ADVICE_BYTES):
            size += len(chunk)
            if time.monotonic() > end:
                raise TimeoutError
            if size > ADVICE_BYTES:
                raise ValueError
            chunks.append(chunk)
    return b"".join(chunks)


def _scores(reply: object) -> Advice | str:
    """The scores of the reply's first recommendation, or why there are none: an obtainability from 0 to 1 and an
    estimated uptime as a Duration."""
    held = cast("dict[str, object]", reply) if isinstance(reply, dict) else {}
    listed = held.get("recommendations")
    first = cast("list[object]", listed)[0] if isinstance(listed, list) and listed else None
    found = cast("dict[str, object]", first).get("scores") if isinstance(first, dict) else None
    scores = cast("dict[str, object]", found) if isinstance(found, dict) else {}
    obtainability, uptime = scores.get("obtainability"), scores.get("estimatedUptime")
    if not isinstance(obtainability, int | float) or isinstance(obtainability, bool) or not 0 <= obtainability <= 1:
        return "a reply with no obtainability"
    if not isinstance(uptime, str) or not DURATION.fullmatch(uptime):
        return "a reply with no estimated uptime"
    return Advice(obtainability=float(obtainability), uptime_s=float(uptime[:-1]))


def ranked(offers: Sequence[GcpOffer], scores: Mapping[str, Advice], disk_gb: float) -> list[Choice]:
    """`offers`, each with its zone's scores, in the order a rental tries their zones: every advised zone before every
    other, the higher obtainability first, then the longer estimated uptime, then the lower price with a `disk_gb` GiB
    boot disk, then the name; among zones scored alike, a zone with fewer of its region's zones ranked above it goes
    first, so each region's first goes before any region's second, since a stockout holds a whole region."""

    def score(offer: GcpOffer) -> tuple[int, float, float]:
        advice = scores.get(offer.zone)
        return (1, 0.0, 0.0) if advice is None else (0, -advice.obtainability, -advice.uptime_s)

    by_rank = sorted(offers, key=lambda offer: (score(offer), round(offer.usd_per_hour(disk_gb), 6), offer.zone))
    nth, tried = dict[str, int](), Counter[str]()
    for offer in by_rank:
        region = offer.zone.rsplit("-", 1)[0]
        nth[offer.zone] = tried[region]
        tried[region] += 1
    ordered = sorted(by_rank, key=lambda offer: (score(offer), nth[offer.zone]))
    return [(offer, scores.get(offer.zone)) for offer in ordered]
