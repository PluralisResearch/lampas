"""What a GCP box costs, read before it is rented from the Cloud Billing Catalog's Compute Engine SKUs: the spot
machine, a g4-standard-48 or a c4d-highcpu-32, its vCPUs, memory and card, if it has one, from the machine type, and
its boot disk, public IPv4 address and Standard-tier internet egress. GCP takes no ceiling on a spot price, so the cap
counts the price read now; our own boxes rent spot only (the project's on-demand quota is 0), and a user's G4 is also
priced on demand, the market a user's cloud box rents in.

The catalog has no gcloud command, so it is read over REST with the configuration's own access token, held in memory
for the read alone (`Gcp.token`), its quota the project's own (`QUOTA_HEADER`). A g4-standard-48 bills its vCPUs, its
memory and its card under three SKUs a region in each market (the local SSD's SKU is 0 USD), a c4d-highcpu-32 its vCPUs
and memory under two spot SKUs, each found by its description, group, market and region and refused by name unless it
is one single-tier USD price in its unit. The disk, the address and the egress are priced at the highest tier any of
their SKUs lists in the box's region, an upper bound on what the box pays, and refused by name when a part has none.
The offers of a read that priced are kept on this machine, a file a machine type (`record`, `recorded`), so a rental
whose read fails can rank its zones by the last prices read, saying how old they are. Unverified: the disk's
description start and the egress's resource group follow the catalog's naming of its other SKUs and haven't been read
from it yet; the live check's first step lists them, and a wrong name refuses every rent."""

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal, cast, override
from urllib.parse import urlencode, urlsplit

from pluralis.cli.gcp import CPU_MACHINE_TYPE, G4, MACHINE_TYPE, Gcp, GcpError, Machine

# why: Compute Engine's service in the Cloud Billing Catalog, and the hosts the login's token may go to: Google's
# catalog over https, or a stand-in on this machine's loopback
CATALOG_URL: Final = "https://cloudbilling.googleapis.com/v1/services/6F81-5844-456A/skus"
CATALOG_HOST: Final = "cloudbilling.googleapis.com"
LOOPBACK: Final = frozenset({"127.0.0.1", "::1", "localhost"})
# why: the header that bills a REST read's quota to the project; without it a user login's reads count against
# gcloud's own shared client project, whose per-minute quota has answered 429 to three reads in a row
QUOTA_HEADER: Final = "x-goog-user-project"
# why: Compute Engine lists about 34,000 SKUs, at most 5,000 a page; a catalog past MAX_PAGES pages is refused
PAGE_SIZE: Final = 5000
MAX_PAGES: Final = 20
# units: seconds a page may take, from its request to its last byte; bytes a read takes at most
PAGE_TIMEOUT_S: Final = 60.0
READ_BYTES: Final = 1 << 16
type Market = Literal["spot", "on-demand"]
# why: each part of each machine a box bills in each market, its SKU's description before the region's city, its
# resource group and its usage unit; C4D's memory bills by the GB (GBy), G4's by the GiB (GiBy)
MACHINE_SKUS: Final[Mapping[Market, Mapping[str, Mapping[str, tuple[str, str, str]]]]] = {
    "spot": {
        MACHINE_TYPE: {
            "core": ("Spot Preemptible G4 Instance Core running in ", "CPU", "h"),
            "ram": ("Spot Preemptible G4 Instance Ram running in ", "RAM", "GiBy.h"),
            "gpu": ("RTX 6000 96GB attached to Spot Preemptible VMs running in ", "GPU", "h"),
        },
        CPU_MACHINE_TYPE: {
            "core": ("Spot Preemptible C4D Instance Core running in ", "CPU", "h"),
            "ram": ("Spot Preemptible C4D Instance Ram running in ", "RAM", "GBy.h"),
        },
    },
    "on-demand": {
        MACHINE_TYPE: {
            "core": ("G4 Instance Core running in ", "CPU", "h"),
            "ram": ("G4 Instance Ram running in ", "RAM", "GiBy.h"),
            "gpu": ("RTX 6000 96GB running in ", "GPU", "h"),
        },
    },
}
# why: the catalog's usage type for each market's SKUs
USAGE: Final[Mapping[Market, str]] = {"spot": "Preemptible", "on-demand": "OnDemand"}
# units: bytes. The bytes of memory each memory SKU's unit bills an hour; a machine type's memoryMb is MiB
RAM_UNIT_BYTES: Final = {"GiBy.h": 1 << 30, "GBy.h": 10**9}
# why: the rest of what a spot box bills, each part's SKUs found by what they list: the Hyperdisk Balanced boot disk's
# capacity by its description's start, in the box's region; the spot VM's public IPv4 address by its whole
# description, listed for every region at once ("global"), the market's own; Standard-tier internet egress by its
# resource group, in the box's region. Each part's usage unit: a GiB-month, an hour and a GiB
DISK_SKU: Final = "Hyperdisk Balanced Capacity"
ADDRESS_SKUS: Final[Mapping[Market, str]] = {
    "spot": "External IP Charge on a Spot Preemptible VM",
    "on-demand": "External IP Charge on a Standard VM",
}
EGRESS_GROUP: Final = "StandardInternetEgress"
BOX_UNITS: Final = {"disk": "GiBy.mo", "address": "h", "egress": "GiBy"}
# why: GCP bills a GiB-month of disk over 730 hours, and egress by the GiB
HOURS_PER_MONTH: Final = 730.0
GIB: Final = 1 << 30


class _Unredirected(urllib.request.HTTPRedirectHandler):
    """Refuses every redirect, which urllib would follow with the Authorization header, to any host."""

    @override
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


# why: the catalog's reads, which carry the login's token, so a reply that redirects ends the read rather than taking
# the token to wherever it points
_OPENER: Final = urllib.request.build_opener(_Unredirected)


@dataclass(frozen=True, slots=True, kw_only=True)
class GcpOffer:
    """A box in one zone and market, each price read now: the machine's USD an hour, its disk's USD a GiB-month, its
    address's USD an hour and its egress's USD a GiB."""

    zone: str
    instance_usd_per_hour: float
    disk_usd_per_gib_month: float
    address_usd_per_hour: float
    egress_usd_per_gib: float

    def usd_per_hour(self, disk_gb: float) -> float:
        """The box's USD an hour with a boot disk of `disk_gb` GiB (GCP's GB): its machine, disk and address."""
        disk = disk_gb * self.disk_usd_per_gib_month / HOURS_PER_MONTH
        return self.instance_usd_per_hour + self.address_usd_per_hour + disk

    def egress_usd(self, bytes_per_s: float, hours: float) -> float:
        """What sending `bytes_per_s` to the internet for `hours` costs."""
        return bytes_per_s * 3600.0 * hours / GIB * self.egress_usd_per_gib


def catalog(gcp: Gcp, *, url: str = CATALOG_URL) -> list[dict[str, object]]:
    """Every Compute Engine SKU the catalog at `url` lists in USD, page by page with the configuration's token, each
    page bounded by PAGE_TIMEOUT_S and what is left of the rental's deadline; GcpError on a page that fails, doesn't
    read, redirects, or past MAX_PAGES, and before the token is read when `url` is neither Google's catalog over https
    nor on this machine's loopback, since the token opens the configuration's account."""
    parts = urlsplit(url)
    if not ((parts.scheme, parts.hostname) == ("https", CATALOG_HOST) or parts.hostname in LOOPBACK):
        raise GcpError(
            ("billing", "catalog", "skus"), f"{parts.hostname} is not {CATALOG_HOST}, so no token goes to it"
        )
    token, skus, page = gcp.token(), list[dict[str, object]](), ""
    for _ in range(MAX_PAGES):
        query = {"currencyCode": "USD", "pageSize": str(PAGE_SIZE)} | ({"pageToken": page} if page else {})
        bound = PAGE_TIMEOUT_S if gcp.deadline is None else gcp.deadline.bound(PAGE_TIMEOUT_S)
        if bound <= 0:
            raise GcpError(("billing", "catalog", "skus"), "the rental's deadline has passed, so no read starts")
        headers = {"Authorization": f"Bearer {token}", QUOTA_HEADER: gcp.project}
        request = urllib.request.Request(f"{url}?{urlencode(query)}", headers=headers)  # noqa: S310  # why: the catalog's fixed https URL, or a test's loopback one
        try:  # boundary: the catalog over the public internet; a page that fails or doesn't read is a failed read
            body = json.loads(_page(request, bound))
        except (OSError, http.client.HTTPException, ValueError) as error:
            status = f" {error.code}" if isinstance(error, urllib.error.HTTPError) else ""
            raise GcpError(
                ("billing", "catalog", "skus"), f"a page failed ({type(error).__name__}{status})"
            ) from error
        held = cast("dict[str, object]", body) if isinstance(body, dict) else {}
        skus += cast("list[dict[str, object]]", held.get("skus") or [])
        page = str(held.get("nextPageToken") or "")
        if not page:
            return skus
    raise GcpError(("billing", "catalog", "skus"), f"more than {MAX_PAGES} pages")


def _page(request: urllib.request.Request, bound_s: float) -> bytes:
    """One page's body, every byte of it within `bound_s` of the request, so a reply that trickles fails as a slow one
    does: urllib's timeout bounds each socket call alone. GcpError past the bound."""
    end, chunks = time.monotonic() + bound_s, list[bytes]()
    with _OPENER.open(request, timeout=bound_s) as reply:
        while chunk := reply.read1(READ_BYTES):
            if time.monotonic() > end:
                raise GcpError(("billing", "catalog", "skus"), f"a page took over {bound_s:.1f} s")
            chunks.append(chunk)
    return b"".join(chunks)


def _tiers_usd(sku: Mapping[str, object], unit: str, what: str) -> list[float]:
    """The USD price in `unit` of each tier the SKU's current pricing lists, refused unless there is at least one and
    each is USD in whole units and nanos."""
    info = cast("list[dict[str, dict[str, object]]]", sku.get("pricingInfo") or [{}])[-1]
    expression = info.get("pricingExpression") or {}
    rates = cast("list[dict[str, object]]", expression.get("tieredRates") or [])
    prices = [cast("dict[str, object]", rate.get("unitPrice") or {}) for rate in rates]
    if expression.get("usageUnit") != unit or not prices or any(p.get("currencyCode") != "USD" for p in prices):
        raise GcpError(("billing", "catalog", "skus"), f"{what} lists no USD price a {unit}: {json.dumps(info)[:200]}")
    tiers = list[float]()
    for price in prices:
        units, nanos = price.get("units", "0"), price.get("nanos", 0)
        if not (isinstance(units, str) and units.isdecimal() and isinstance(nanos, int)):
            raise GcpError(("billing", "catalog", "skus"), f"{what} lists no price in whole units and nanos: {price}")
        tiers.append(int(units) + nanos / 1e9)
    return tiers


def _usd(sku: Mapping[str, object], unit: str, what: str) -> float:
    """The SKU's one single-tier USD price in `unit`, refused otherwise."""
    tiers = _tiers_usd(sku, unit, what)
    if len(tiers) != 1:
        raise GcpError(("billing", "catalog", "skus"), f"{what} is not one USD price a {unit}: {len(tiers)} tiers")
    if not tiers[0] > 0:
        raise GcpError(("billing", "catalog", "skus"), f"{what} lists {tiers[0]} USD a {unit}, no price above 0")
    return tiers[0]


def machine_usd(
    skus: Sequence[Mapping[str, object]], region: str, machine: Machine = G4, market: Market = "spot"
) -> dict[str, float]:
    """The USD a unit of each part MACHINE_SKUS names for `machine` in `market`, in `region`: the one SKU whose
    description, group, usage and region match it, refused by name when there are none or several."""
    prices: dict[str, float] = {}
    for part, (prefix, group, unit) in MACHINE_SKUS[market][machine.name].items():
        found = [
            sku
            for sku in skus
            if str(sku.get("description", "")).startswith(prefix)
            and cast("dict[str, object]", sku.get("category") or {}).get("resourceGroup") == group
            and cast("dict[str, object]", sku.get("category") or {}).get("usageType") == USAGE[market]
            and sku.get("serviceRegions") == [region]
        ]
        if len(found) != 1:
            raise GcpError(("billing", "catalog", "skus"), f"{len(found)} {market} {part} SKUs in {region}, not one")
        prices[part] = _usd(found[0], unit, f"the {market} {part} SKU in {region}")
    return prices


def _box_part(sku: Mapping[str, object], region: str, market: Market) -> str | None:
    """The part of a `market` box's bill outside its machine that `sku` prices in `region` (BOX_UNITS' names), or
    None."""
    description = str(sku.get("description", ""))
    group = cast("dict[str, object]", sku.get("category") or {}).get("resourceGroup")
    regions = cast("list[str]", sku.get("serviceRegions") or [])
    if description.startswith(DISK_SKU) and region in regions:
        return "disk"
    if description == ADDRESS_SKUS[market] and ("global" in regions or region in regions):
        return "address"
    if group == EGRESS_GROUP and region in regions:
        return "egress"
    return None


def box_usd(skus: Sequence[Mapping[str, object]], region: str, market: Market = "spot") -> dict[str, float]:
    """The USD a unit of each part BOX_UNITS names for a `market` box, in `region`: the highest tier any of the part's
    SKUs lists, since egress is tiered by volume and a box's traffic may land in any tier; refused by name when a part
    has no SKU or no price above 0."""
    tiers: dict[str, list[float]] = {part: [] for part in BOX_UNITS}
    for sku in skus:
        if part := _box_part(sku, region, market):
            tiers[part] += _tiers_usd(sku, BOX_UNITS[part], f"the {part} SKU {str(sku.get('description'))[:80]!r}")
    if missing := [part for part, listed in tiers.items() if not listed or max(listed) <= 0]:
        raise GcpError(("billing", "catalog", "skus"), f"no {' or '.join(missing)} SKU priced above 0 in {region}")
    return {part: max(listed) for part, listed in tiers.items()}


def shape(gcp: Gcp, zone: str, machine: Machine = G4) -> tuple[int, int, int]:
    """`machine`'s vCPUs, MB of memory and cards as `zone` describes it, the same in every zone that offers it; refused
    when it lists no card for a machine with one, or any for a machine without."""
    described = gcp.call("compute", "machine-types", "describe", machine.name, f"--zone={zone}")
    fields = cast("dict[str, object]", described) if isinstance(described, dict) else {}
    cards = cast("list[dict[str, object]]", fields.get("accelerators") or [])
    cpus, memory_mb = fields.get("guestCpus"), fields.get("memoryMb")
    count = cards[0].get("guestAcceleratorCount") if len(cards) == 1 else (0 if not cards else None)
    expected, held = (1, "one card") if machine.gpu is not None else (0, "no card")
    if not all(isinstance(value, int) and value > 0 for value in (cpus, memory_mb)) or count != expected:
        raise GcpError(("compute", "machine-types", "describe"), f"no vCPUs, memory and {held} in {fields}")
    return cast("int", cpus), cast("int", memory_mb), cast("int", count)


def priced(
    zone: str,
    sized: tuple[int, int, int],
    skus: Sequence[Mapping[str, object]],
    machine: Machine = G4,
    market: Market = "spot",
) -> GcpOffer:
    """A `machine`'s offer in `zone` and `market` with `sized`'s vCPUs, MB of memory and cards (`shape`), each at its
    region's SKU in that market, and its disk, address and egress at their region's SKUs' highest prices."""
    cpus, memory_mb, count = sized
    region = zone.rsplit("-", 1)[0]
    box, usd = box_usd(skus, region, market), machine_usd(skus, region, machine, market)
    memory = memory_mb * (1 << 20) / RAM_UNIT_BYTES[MACHINE_SKUS[market][machine.name]["ram"][2]]
    return GcpOffer(
        zone=zone,
        instance_usd_per_hour=cpus * usd["core"] + memory * usd["ram"] + count * usd.get("gpu", 0.0),
        disk_usd_per_gib_month=box["disk"],
        address_usd_per_hour=box["address"],
        egress_usd_per_gib=box["egress"],
    )


def offer(gcp: Gcp, zone: str, skus: Sequence[Mapping[str, object]], market: Market = "spot") -> GcpOffer:
    """A MACHINE_TYPE box's offer in `zone` and `market`: its shape there (`shape`) at its region's prices
    (`priced`)."""
    return priced(zone, shape(gcp, zone), skus, market=market)


def prices_file(machine: str = MACHINE_TYPE) -> Path:
    """Where this machine keeps the offers of its last catalog read that priced `machine`, under the operator's
    home."""
    return Path.home() / ".cache" / "gpu-run" / f"gcp-prices-{machine}.json"


def record(path: Path, offers: Mapping[str, GcpOffer], read_utc: float) -> None:
    """Keep `offers`, read from the catalog at `read_utc` (UTC epoch seconds), in `path`, whole or not at all, since
    another command on this machine may read it while this one writes."""
    rows = {
        zone: {key: value for key, value in asdict(offer).items() if key != "zone"} for zone, offer in offers.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    written = path.with_name(f"{path.name}.{os.getpid()}")
    written.write_text(json.dumps({"read_utc": read_utc, "offers": rows}, indent=1), encoding="utf-8")
    written.replace(path)


def recorded(path: Path) -> tuple[float, dict[str, GcpOffer]] | None:
    """The offers `path` keeps by zone and when they were read (UTC epoch seconds); None when it keeps none that read
    as offers, an empty record among them."""
    try:  # boundary: the price file this machine wrote; one missing or unreadable is no record, never a guess
        kept = json.loads(path.read_text(encoding="utf-8"))
        read_utc = float(kept["read_utc"])
        offers = {zone: GcpOffer(zone=zone, **fields) for zone, fields in kept["offers"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return (read_utc, offers) if offers else None
