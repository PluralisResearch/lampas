"""The stand-in vast setup the placement fleet tests share: an offer, the provider's instance record and its listing,
the seed arguments and the release command."""

import argparse
import json
import time
from pathlib import Path
from typing import cast

from pluralis.cli.placement import command, seed_records
from pluralis.cli.placement.records import Choice


def offer(offer_id: int, price: float, host: int, address: str, location: str) -> dict[str, object]:
    """An RTX 3060 offer as vast's search prints it, on its own machine, with the fields the rental rule reads, its
    host's rental of the machine ending 30 days from now."""
    return {
        "id": offer_id,
        "machine_id": host + 1000,
        "host_id": host,
        "gpu_name": "RTX 3060",
        "num_gpus": 1,
        "gpu_ram": 12288.0,
        "cuda_max_good": 13.0,
        "dph_total": price,
        "disk_space": 100.0,
        "reliability2": 0.99,
        "inet_down": 800.0,
        "inet_down_cost": 0.001,
        "inet_up_cost": 0.0,
        "verification": "verified",
        "rentable": True,
        "rented": False,
        "direct_port_count": 10,
        "geolocation": location,
        "public_ipaddr": address,
        "end_date": time.time() + 30 * 86400.0,
    }


def instance(candidate: seed_records.Candidate, offer_id: int) -> dict[str, object]:
    """The provider's record of the box a create of `offer_id` makes: running, its ssh port and mapped ports."""
    ports = {"22/tcp": [{"HostPort": str(candidate.ssh_port)}]}
    ports |= {f"{inner}/tcp": [{"HostPort": str(outer)}] for inner, outer in candidate.tcp_ports.items()}
    ports |= {f"{inner}/udp": [{"HostPort": str(outer)}] for inner, outer in candidate.udp_ports.items()}
    return {
        "id": 7000 + offer_id,
        "actual_status": "running",
        "intended_status": "running",
        "status_msg": "running",
        "public_ipaddr": "127.0.0.1",
        "ports": ports,
        "host_id": offer_id,
        "machine_id": offer_id + 1000,
        "geolocation": "Testland, XX",
    }


def listing(vast: Path, offers: Path, made: dict[int, seed_records.Candidate]) -> None:
    """The stand-in provider listing the search records in the file `offers`, a list of them or a recorded listing
    that holds them under `offers`, a create of each offer in `made` making that candidate's box at the address the
    offer lists and on its machine, as vast's do, which the stand-in ssh reaches by port alone."""
    read = json.loads(offers.read_text())
    rows = cast("list[dict[str, object]]", read["offers"] if isinstance(read, dict) else read)
    listed = {row["id"]: row for row in rows}
    created = {
        str(offer): instance(candidate, offer)
        | {"public_ipaddr": listed[offer]["public_ipaddr"], "machine_id": listed[offer]["machine_id"]}
        for offer, candidate in made.items()
    }
    (vast / "offers.json").write_text(json.dumps(list(listed.values())))
    (vast / "created.json").write_text(json.dumps(created))


# why: another owner's box on the shared account, which no release of a placement may touch
OTHER = {"id": 5555, "label": "teammate-train-0001", "actual_status": "running"}


ADDRESSES = ("192.31.196.1", "192.52.193.1", "192.175.48.1", "192.88.99.1")


def provider(
    candidates: dict[str, seed_records.Candidate],
    vast: Path,
    count: int,
    faults: dict[int, dict[str, object]] | None = None,
) -> None:
    """The stand-in provider's `count` offers in one metro on distinct hosts and /24s, the box each create makes for
    the fake box of that number with its faults, and another owner's box already on the account."""
    offers = [offer(n, 0.1, n, ADDRESSES[n - 1], "Testland, XX") for n in range(1, count + 1)]
    created = {str(n): instance(candidates[f"b{n}"], n) | (faults or {}).get(n, {}) for n in range(1, count + 1)}
    (vast / "offers.json").write_text(json.dumps(offers))
    (vast / "created.json").write_text(json.dumps(created))
    (vast / "instances.json").write_text(json.dumps([OTHER]))


def seed_args(run_dir: Path, count: int, *more: str) -> argparse.Namespace:
    """`seed` for a two-stage ring and its spare from `count` candidates, with the options `more` adds."""
    words = ["seed", "--run-dir", str(run_dir), "--owner", "erfan", "--max-usd", "1.0", "--hours", "1.0"]
    words += ["--count", str(count), "--stages", "2", "--gpu", "RTX 3060", *more]
    return command.parse_arguments(words)


def release(run_dir: Path, scope: str) -> int:
    """`release` of the run in `run_dir`, its destroy's listings with no pause between them."""
    return command.release_step(command.parse_arguments(["release", "--run-dir", str(run_dir), scope]), pause_s=0.0)


def chose(order: list[str], spare: str) -> Choice:
    """The record of a choice that placed ring `order` with `spare`."""
    return Choice(
        inputs={},
        order=order,
        lap_ms=1.0,
        hops_ms=[0.5] * len(order),
        reverse_lap_ms=1.0,
        spare=spare,
        spare_laps_ms=[1.0],
        excluded={},
        sites={},
        frame_bytes=1,
        edges=[],
        problems=[],
    )


def listed(vast: Path) -> list[int]:
    """The ids the stand-in provider lists."""
    return sorted(row["id"] for row in json.loads((vast / "instances.json").read_text()))
