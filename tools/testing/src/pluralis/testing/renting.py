"""Renting one GPU box on vast.ai for the operator command, the CLI's `box` group: the search for the order's offers,
the create on the cheapest the rule passes under the rental's label, the record written at each create, and the next
offer after a create the provider refused for that offer alone. The steps before and after it, the preconditions, the
record and the waits until the box runs, are `pluralis.cli.provision`.

The precedent is the v4ring harness's `vast.py` and the network bake-off's `rent.py` (`pluralis.cli.rental` names
them): the label goes into the create call, and a create whose outcome is unknown is settled from the listing by the
whole label. A create the provider refuses for its offer alone, with no box listed after it, moves to the next offer on
another host, up to CREATE_TRIES, since such a refusal follows the offer's host, and the next offer takes the same
request; the rental's record keeps the status and reason of each refusal the listing settled. A box whose own
/proc/cpuinfo lacks the avx512_bf16 its order needs, which its user found and destroyed, moves to the next offer on
another host the same way and within the same tries, under the same label, since the listings proved no box left under
it (`pluralis.testing.lane_cpu`); the record keeps each such box.
"""

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Final, cast

from pluralis.cli.cpu_families import FLAG
from pluralis.cli.create_tries import CREATE_TRIES
from pluralis.cli.lines import BOX_COMMAND, say
from pluralis.cli.provision import (
    BUNDLE_FILE,
    EXIT_FAIL,
    EXIT_NOT_RENTED,
    Order,
    Rental,
    bundle,
    keypair,
    read_record,
    rental_onstart,
    write_record,
)
from pluralis.cli.rental import Offer, OfferRule, choose, run_cost
from pluralis.cli.vast import Created, Refusal, Vast, create
from pluralis.testing.lane_cpu import Unfit, unfit_box

OFFER_LIMIT: Final = 200
# why: the end of every line that says a rental rented nothing, the same words for the same outcome
AGAIN: Final = "run the command again later with a new --run-dir"
NOTHING_RENTED: Final = f"so nothing was rented; {AGAIN}"


def rent[T](vast: Vast, order: Order, use: Callable[[Rental], T]) -> T | None:
    """Rent the box of the cheapest offer the order's rule passes, created under the order's label with the disk the
    rule asks of an offer and the record written at each step, the box's GPU count among it, and return what `use`
    returns for it. The search asks the provider for offers of the rule's GPU count with that disk and prices them
    with it, so its price per hour includes the disk's. The box's on-start installs the rental's key with its owner and
    modes repaired before the order's own (`rental_onstart`). A create the provider refused for its offer alone, after
    which the listing showed no instance under the label (`vast.create`), and a box `use` gives back as Unfit, which it
    destroyed and the listings proved gone, each move to the next offer the rule passes on a host not yet tried, at
    most CREATE_TRIES creates in all and none once the order's deadline has passed. A create the provider refused for
    every offer alike ends the rental, since the next offer would be refused the same way, and so does one it failed or
    whose outcome is unknown, since the provider may have made its box and another create could make a second, and so
    does an operator's stop that came while an unfit box was destroyed. The last Unfit once any box was destroyed for
    its CPU, however the tries then ended; otherwise None when no offer passes or no create made a box, so nothing was
    rented. Either way the last line says so and what to do next."""
    rule = order.rule
    disk = str(rule.min_disk_gb)
    names = json.dumps(sorted(rule.gpu_names))
    query = f"gpu_name in {names} num_gpus={rule.gpus} rentable=true verified=true disk_space>={disk}"
    search = ("search", "offers", query, "-o", "dph_total", "--limit", str(OFFER_LIMIT), "--storage", disk)
    records = cast("list[object]", found) if isinstance(found := vast.call(*search), list) else []
    refused: list[tuple[Offer, Refusal]] = []
    unfit: list[dict[str, object]] = []
    last: T | None = None
    public_key, dropped, ended = "", "", ""
    for attempt in range(1, CREATE_TRIES + 1):
        choice = choose(records, rule)
        say(f"offers passed over, by reason: {dict(choice.refused)}")
        offer = choice.offer
        if offer is None:
            break
        if attempt == 1:
            bundle(order.commit, order.run_dir / BUNDLE_FILE)
            public_key = keypair(order.run_dir, order.label)
        else:
            say(f"{dropped}; trying offer {offer.offer_id} on host {offer.host_id}, try {attempt} of {CREATE_TRIES}")
        if order.deadline.left_s() <= 0:
            ended = f"the rental's deadline passed before the create on offer {offer.offer_id}"
            break
        outcome = create_on(vast, order, offer, public_key, refused, unfit)
        if outcome.instance is not None:
            used = use(rented(order, offer, outcome.instance, public_key))
            if not isinstance(used, Unfit):
                return used
            last = used
            unfit.append(unfit_box(offer, used, read_record(order.run_dir)))
            if used.stopped:
                ended = f"a stop came while box {order.label} was destroyed for its CPU"
                break
            dropped = f"refused: box {order.label} has no {FLAG} ({used.model})"
        elif outcome.refusal is None:
            ended = f"the create on offer {offer.offer_id} made no box the listing shows"
            break
        elif not outcome.refusal.offer_alone:
            answer = outcome.refusal.answer
            ended = f"vast answered the create on offer {offer.offer_id} with {answer} and the listing shows no box"
            break
        else:
            refused.append((offer, outcome.refusal))
            dropped = f"dropped: offer {offer.offer_id} on host {offer.host_id}, refused by vast with no box made"
        rule = replace(rule, skip_hosts=rule.skip_hosts | {offer.host_id})
    if unfit:
        write_record(order.run_dir, {**read_record(order.run_dir), "unfit_boxes": unfit})
    unfit_ids = [cast("int", box["offer"]) for box in unfit]
    refused_ids = [offer.offer_id for offer, _ in refused]
    say(f"failed: {ended}, {_left(unfit_ids)}" if ended else not_rented(rule, refused_ids, unfit_ids))
    return last


def rented_exit(ended: int | Unfit | None) -> int:
    """The exit status of a command whose `rent` ended with `ended`: EXIT_NOT_RENTED when nothing was rented, EXIT_FAIL
    when every box rented was unfit and is destroyed, and otherwise the status its use of the box gave."""
    if ended is None:
        return EXIT_NOT_RENTED
    return EXIT_FAIL if isinstance(ended, Unfit) else ended


def not_rented(rule: OfferRule, refused: Sequence[int], unfit: Sequence[int] = ()) -> str:
    """The last line of a rental whose tries ended with no box to use once no offer passed `rule`: none at first, or
    none after vast refused the create on each offer in `refused` for its offer alone and each offer in `unfit` gave a
    box without FLAG, which is destroyed, or CREATE_TRIES such tries."""
    if not refused and not unfit:
        return f"failed: no offer passes the rule {rule}, {NOTHING_RENTED}"
    tries = [f"vast refused the create on {_offers(refused)}"] if refused else []
    tries += [f"{_offers(unfit)} gave {'a box' if len(unfit) == 1 else 'boxes'} with no {FLAG}"] if unfit else []
    left = "" if len(refused) + len(unfit) == CREATE_TRIES else " and no other offer passes the rule"
    return f"failed: {' and '.join(tries)}{left}, {_left(unfit)}"


def _left(unfit: Sequence[int]) -> str:
    """How the line that ends a rental's tries with no box to use ends: nothing was rented, or each box the offers in
    `unfit` gave is destroyed for its CPU; either way, what to do next."""
    return NOTHING_RENTED if not unfit else f"so no box is left, each one rented destroyed for its CPU; {AGAIN}"


def _offers(ids: Sequence[int]) -> str:
    """The offers `ids` names, in words."""
    return f"{len(ids)} offers ({', '.join(map(str, ids))})" if len(ids) > 1 else f"offer {ids[0]}"


def create_on(
    vast: Vast,
    order: Order,
    offer: Offer,
    public_key: str,
    refused: Sequence[tuple[Offer, Refusal]],
    unfit: Sequence[Mapping[str, object]] = (),
) -> Created:
    """One create on `offer` for the order, as `vast.create` answers it, with the record written before it and after
    it, each refusal of the rental's creates whose listing answered in it with its status and reason, each box an
    earlier try destroyed for its CPU with its offer, host, instance and CPU, the flag the order's box needs, if any,
    and the offer's price and the most the rental costs on it said first; the first try also says how to destroy the
    box if the command stops."""
    rule = order.rule
    refusals = [refused_create(earlier, why) for earlier, why in refused]
    record: dict[str, object] = {
        "label": order.label,
        "commit": order.commit,
        "offer": offer.offer_id,
        "gpus": offer.gpus,
        "usd_per_hour": offer.usd_per_hour,
        "usd_per_download_gb": offer.usd_per_download_gb,
        "download_gb": rule.download_gb,
        "state": "creating",
        "deadline": order.deadline.utc,
        "vastai": vast.cli,
        "max_usd": order.max_usd,
        **order.record,
    }
    if order.measure_headroom_bytes is not None:
        record |= {"checkpoint": order.checkpoint, "measure_headroom_bytes": order.measure_headroom_bytes}
    if refusals:
        record["refused_creates"] = refusals
    if rule.cpu_bf16:
        record["cpu_flag"] = FLAG
    if unfit:
        record["unfit_boxes"] = list(unfit)
    write_record(order.run_dir, record)
    box = f"{offer.gpus} x {offer.gpu_name}"
    say(f"renting offer {offer.offer_id}, {box} at {offer.usd_per_hour:.3f} USD/h, labelled {order.label}")
    terms = f"{order.deadline.hours:g} h and {rule.download_gb:.0f} GB of download"
    say(f"at most about {run_cost(offer, rule):.2f} USD: {terms} at its prices")
    if not refused and not unfit:
        say(f"if this command stops before its end, run: {BOX_COMMAND} destroy --run-dir {order.run_dir}")
    onstart = rental_onstart(public_key, order.onstart)
    outcome = create(vast, offer.offer_id, order.label, disk_gb=rule.min_disk_gb, onstart=onstart)
    state = "not_created" if outcome.instance is None else "created"
    if outcome.refusal is not None:
        record["refused_creates"] = [*refusals, refused_create(offer, outcome.refusal)]
    write_record(order.run_dir, {**record, "instance": outcome.instance, "state": state, "created_utc": time.time()})
    return outcome


def refused_create(offer: Offer, refusal: Refusal) -> dict[str, object]:
    """A refused create as the rental's record keeps it: the offer, its host, the API's status and its reason."""
    return {"offer": offer.offer_id, "host": offer.host_id, "status": refusal.status, "reason": refusal.reason}


def rented(order: Order, offer: Offer, instance_id: int, public_key: str) -> Rental:
    """The rental of the box `instance_id` the create made on `offer`, its time from now on the monotonic clock."""
    return Rental(
        instance_id=instance_id,
        label=order.label,
        commit=order.commit,
        run_dir=order.run_dir,
        usd_per_hour=offer.usd_per_hour,
        usd_per_download_gb=offer.usd_per_download_gb,
        download_gb=order.rule.download_gb,
        max_usd=order.max_usd,
        created=time.monotonic(),
        deadline=order.deadline.monotonic,
        public_key=public_key,
        profile=order.profile,
        checkpoint=order.checkpoint,
        measure_headroom_bytes=order.measure_headroom_bytes,
        cpu_bf16=order.rule.cpu_bf16,
    )
