"""The run folders the placement steps' tests share: a run's seed, check, probe and burst records over direct
candidates and the ownership log naming each one's box, in the shape the steps write them. Every address is in an IANA
special-purpose block that is globally reachable and that no rented host holds, so the /24 rule applies to it, and
each candidate's origin is an AS number reserved for documentation, its own unless a test says otherwise.
"""

import itertools
from pathlib import Path

from pluralis.cli.placement import fleet, records
from pluralis.cli.placement.origin import Origin
from pluralis.cli.placement.records import Burst, BurstEdge, Check, HostCheck, Probe, Visit
from pluralis.cli.placement.seed_records import Candidate, Seed

NAMES = ("c1", "c2", "c3", "c4")
ADDRESSES = ("192.31.196.1", "192.52.193.1", "192.175.48.1", "192.88.99.1", "192.0.0.9")
# units: ms one way from each candidate to the nearest of the others: c1 to c3 sit together, c4 farther, c5 farthest
REACH = {"c1": 1.0, "c2": 1.0, "c3": 1.0, "c4": 10.0, "c5": 12.0}
# why: each candidate's origin AS, from the block RFC 5398 reserves for documentation, one each
ASNS = {"c1": 64496, "c2": 64497, "c3": 64498, "c4": 64499, "c5": 64500}


def origin(asn: int, organisation: str) -> Origin:
    """The origin of an address in documentation AS `asn`, whose name holds `organisation` after its handle."""
    return Origin(asn=asn, prefix="192.0.0.0/8", country="XX", registry="other", name=f"AS{asn} - {organisation}")


def host(name: str, address: str) -> HostCheck:
    """A host check that showed `name` direct, its probe and burst ports picked, in a network of its own."""
    return HostCheck(
        name=name,
        instance_id=None,
        public_ip=address,
        ssh=True,
        egress_ip=address,
        egress_loc="XX",
        colo="TST",
        warp="off",
        proxy_vars=[],
        tunnels=[],
        gpu="NVIDIA RTX 3060, 12288 MiB",
        nproc=8,
        loadavg=[0.1],
        probe_port=40000,
        burst_port=40001,
        problems=[],
        origin=origin(ASNS[name], f"Example Network {name}, XX"),
    )


def run_folder(
    run_dir: Path, names: tuple[str, ...] = NAMES, *, spare: bool = True, stages: int = 3, alternate: bool = False
) -> None:
    """A run's seed, check, probe and burst records for direct candidates `names`, three stages unless `stages` says
    otherwise, the seed made with --alternate when `alternate` says so, and its ownership log naming each candidate's
    box. c1 to c3 are 1 ms one way apart, c4 10 ms from each and c5 12 ms (`REACH`), every edge carrying frames at
    1,000 Mbit/s, so the ring is c1 to c3, c4 can stand in for any of them, the dearer for its distance, and c5 is
    neither."""
    candidates = [
        Candidate(
            name=name,
            label=f"erfan-place-0a1b2c3d-{n}",
            offer_id=n,
            instance_id=7000 + n,
            host_id=n,
            machine_id=1000 + n,
            location="Testland, XX",
            listed_ip=address,
            usd_per_hour=0.1,
            usd_per_download_gb=0.001,
            state="answering",
            public_ip=address,
            ssh_port=22000 + n,
            tcp_ports={"40000": 40000, "40001": 40001},
        )
        for n, (name, address) in enumerate(zip(names, ADDRESSES, strict=False), start=1)
    ]
    seed = Seed(
        run="0a1b2c3d",
        owner="erfan",
        model_id="deepseek-ai/DeepSeek-V4-Flash-0731",
        drafts=5,
        stages=stages,
        spare=spare,
        alternate=alternate,
        verify_bytes=197_225,
        plan_bytes=364,
        gpu_names=["RTX 3060"],
        location="Testland, XX",
        max_usd=1.0,
        hours=1.0,
        estimate_usd=0.4,
        created_utc="2026-10-30T00:00:00+00:00",
        deadline_utc="2099-01-01T00:00:00+00:00",
        vastai="vastai",
        refused={},
        candidates=candidates,
    )
    pairs = list(itertools.permutations(names, 2))
    rtt = {(a, b): 2 * max(REACH[a], REACH[b]) for a, b in pairs}
    visits = [
        Visit(
            src=a,
            dst=b,
            round=1,
            refused=None,
            samples_ms=[rtt[a, b]] * 3,
            failures=[],
            warmup_ms=[],
            requested=3,
            loadavg=[],
        )
        for a, b in pairs
    ]
    records.write(run_dir, records.SEED, seed)
    fleet.Holdings(run_dir, "erfan-place-0a1b2c3d").saw(
        {7000 + n: c.label for n, c in enumerate(candidates, 1)}, "created"
    )
    hosts = [host(name, address) for name, address in zip(names, ADDRESSES, strict=False)]
    records.write(
        run_dir, records.CHECK, Check(inputs={}, trace_url="https://1.1.1.1/cdn-cgi/trace", hosts=hosts, problems=[])
    )
    records.write(
        run_dir,
        records.PROBE,
        Probe(inputs={}, connects=3, pause_s=0.25, listeners=dict.fromkeys(names), visits=visits, problems=[]),
    )
    burst(run_dir, names, lost=())


def burst(run_dir: Path, names: tuple[str, ...], lost: tuple[str, ...]) -> None:
    """The burst record of every directed edge between `names` at 1,000 Mbit/s, the per-frame logs of `lost` never
    copied off their boxes (scp exit 1), so the step failed naming them."""
    edges = [
        BurstEdge(
            src=a,
            dst=b,
            connected=True,
            sent=30,
            logged=30,
            frames=26,
            read_ms_p50=1.578,
            read_ms_p95=1.7,
            mbit_s_p50=1000.0,
            problem=None,
        )
        for a, b in itertools.permutations(names, 2)
    ]
    copies = {name: int(name in lost) for name in names}
    problems = [f"the per-frame logs of {name} never arrived (scp exit 1)" for name in lost]
    records.write(
        run_dir,
        records.BURST,
        Burst(inputs={}, frame_bytes=197_225, period_s=0.5, frames=30, edges=edges, copies=copies, problems=problems),
    )
