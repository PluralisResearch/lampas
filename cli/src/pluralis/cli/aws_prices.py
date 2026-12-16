"""What an AWS box costs, read before it is rented: the instance on demand from the Price List API and on spot from the
region's spot price history, both under a read-only profile the environment names (READ_PROFILE_VARIABLE), since a
permission set that may launch boxes need not read the Price List; its gp3 root disk from the Price List; and the
public IPv4 address and internet egress at their listed prices. A spot box is a one-time request whose `MaxPrice` is
the spot price read now times SPOT_MARGIN, and the cap counts it at that price, so a rise interrupts the box rather
than passing the cap.
"""

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final, Literal, cast

from pluralis.cli.aws import INSTANCE_TYPE, PROFILE_NAME, Aws, AwsError, result_list
from pluralis.cli.deadline import Deadline
from pluralis.cli.rental import setting

# why: the environment variable that names the read-only AWS CLI profile prices are read under, as the operator's
# `.env` sets it; no profile is assumed
READ_PROFILE_VARIABLE: Final = "AWS_READ_PROFILE"
# why: the Price List API answers only in a few regions, us-east-1 among them, for every region's products
PRICING_REGION: Final = "us-east-1"
# units: USD. A public IPv4 address an hour, and a GB out to the internet at the first tier's price, both AWS's listed
# prices
IPV4_USD_PER_HOUR: Final = 0.005
EGRESS_USD_PER_GB: Final = 0.09
# why: AWS bills a GB-month of disk over 730 hours
HOURS_PER_MONTH: Final = 730.0
# why: a spot box's MaxPrice over the spot price read at rent, room for the price to rise a quarter before AWS
# interrupts the box
SPOT_MARGIN: Final = 1.25
type Market = Literal["on-demand", "spot"]


@dataclass(frozen=True, slots=True, kw_only=True)
class AwsOffer:
    """A box in one region and market: the instance's USD an hour, on spot its `MaxPrice`, which the cap counts, and
    that `MaxPrice` again, None on demand; and its gp3 disk's USD a GB-month."""

    region: str
    market: Market
    instance_usd_per_hour: float
    max_price: float | None
    disk_usd_per_gb_month: float

    def usd_per_hour(self, disk_gb: float) -> float:
        """The box's USD an hour with a root disk of `disk_gb`: the instance, its disk and its public IPv4 address."""
        return self.instance_usd_per_hour + IPV4_USD_PER_HOUR + disk_gb * self.disk_usd_per_gb_month / HOURS_PER_MONTH


def egress_usd(bytes_per_s: float, hours: float) -> float:
    """What sending `bytes_per_s` to the internet for `hours` costs."""
    return bytes_per_s * 3600.0 * hours / 1e9 * EGRESS_USD_PER_GB


def _one_price(reply: object, unit: str, what: str) -> float:
    """The one on-demand price in `unit` of the one product a Price List reply holds, refused otherwise."""
    items = cast("list[str]", result_list(("pricing", "get-products"), reply, "PriceList"))
    if len(items) != 1:
        raise AwsError(("pricing", "get-products"), f"{len(items)} products for {what}, not one")
    terms = cast("dict[str, dict[str, dict[str, object]]]", json.loads(items[0]).get("terms", {})).get("OnDemand", {})
    rates = [
        rate
        for term in terms.values()
        for rate in cast("dict[str, dict[str, object]]", term["priceDimensions"]).values()
    ]
    usd = [float(cast("dict[str, str]", rate["pricePerUnit"])["USD"]) for rate in rates if rate.get("unit") == unit]
    if len(usd) != 1 or not usd[0] > 0:
        raise AwsError(("pricing", "get-products"), f"no single price a {unit} for {what}: {usd}")
    return usd[0]


def _price_list(pricing: Aws, fields: dict[str, str], unit: str, what: str) -> float:
    """The Price List's one price in `unit` for the Amazon EC2 product whose attributes match `fields` exactly."""
    filters = [f"Type=TERM_MATCH,Field={field},Value={value}" for field, value in fields.items()]
    reply = pricing.call("pricing", "get-products", "--service-code", "AmazonEC2", "--filters", *filters)
    return _one_price(reply, unit, what)


def spot_price(regional: Aws) -> float:
    """The spot price of an INSTANCE_TYPE box in the region now: the latest price of each availability zone, and the
    highest of them, since a one-time request names no zone. Refused when a zone's price is no finite number above 0,
    since a MaxPrice of 0 or NaN would count nothing against the cap."""
    start = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    reply = regional.call(
        "ec2",
        "describe-spot-price-history",
        "--instance-types",
        INSTANCE_TYPE,
        "--product-descriptions",
        "Linux/UNIX",
        "--start-time",
        start,
    )
    rows = cast("list[dict[str, str]]", result_list(("ec2", "describe-spot-price-history"), reply, "SpotPriceHistory"))
    latest: dict[str, tuple[str, float]] = {}
    for row in rows:
        zone, stamp, price = row["AvailabilityZone"], row["Timestamp"], float(row["SpotPrice"])
        if not 0 < price < math.inf:
            message = f"a spot price of {row['SpotPrice']!r} in {zone}, no finite price above 0"
            raise AwsError(("ec2", "describe-spot-price-history"), message)
        if zone not in latest or stamp > latest[zone][0]:
            latest[zone] = (stamp, price)
    if not latest:
        raise AwsError(
            ("ec2", "describe-spot-price-history"), f"no spot price for {INSTANCE_TYPE} in {regional.region}"
        )
    return max(price for _, price in latest.values())


def read_profile() -> str:
    """The read-only profile READ_PROFILE_VARIABLE names, refused by name when it is unset (`rental.setting`)."""
    return setting(READ_PROFILE_VARIABLE, "AWS read-only profile", PROFILE_NAME)


def offer(region: str, market: Market, *, cli: str, profile: str, deadline: Deadline | None = None) -> AwsOffer:
    """An INSTANCE_TYPE box's offer in `region` and `market`, every price read now under the read-only `profile`."""
    pricing = Aws(region=PRICING_REGION, cli=cli, profile=profile, deadline=deadline)
    box = {
        "instanceType": INSTANCE_TYPE,
        "regionCode": region,
        "operatingSystem": "Linux",
        "tenancy": "Shared",
        "preInstalledSw": "NA",
        "capacitystatus": "Used",
    }
    disk = {"productFamily": "Storage", "volumeApiName": "gp3", "regionCode": region}
    disk_usd = _price_list(pricing, disk, "GB-Mo", f"gp3 in {region}")
    if market == "spot":
        spot = spot_price(Aws(region=region, cli=cli, profile=profile, deadline=deadline))
        max_price = round(SPOT_MARGIN * spot, 5)
        return AwsOffer(
            region=region,
            market=market,
            instance_usd_per_hour=max_price,
            max_price=max_price,
            disk_usd_per_gb_month=disk_usd,
        )
    usd = _price_list(pricing, box, "Hrs", f"{INSTANCE_TYPE} in {region}")
    return AwsOffer(
        region=region, market=market, instance_usd_per_hour=usd, max_price=None, disk_usd_per_gb_month=disk_usd
    )
