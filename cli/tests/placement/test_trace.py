"""Ring placement's proof that a hop crosses the public internet (`trace.unproven`), through the record each trace
writes (`trace.traced_hops`), on the routes of the V4 Flash run's first placement set: a box on Verizon's network and a
box on Cogent's, whose two networks peer directly, so neither route shows a third network, and the ring's third box, on
Amazon's; and on V4 Pro's ring's hop that meets at an exchange, NIX.CZ. Then the refusal of a ring with a hop the proof
doesn't pass (`trace.refusals`), by the trace step and by the ring launcher (`trace.launch_check`), on the same routes
printed by the stand-in boxes' traceroute and on trace records an older tool or a hand wrote.
"""

import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from pluralis.cli import ring_run
from pluralis.cli.placement import command, records, route
from pluralis.cli.placement.messages import Egress, ProbedRoute, Routed, RouteHop, decode
from pluralis.cli.placement.origin import server_address
from pluralis.cli.placement.trace import traced_hops, verdicts
from pluralis.cli.rental import PreconditionError

# why: the trace step runs the route tool on the stand-in boxes, so coverage measures the boxes' processes too
pytestmark = pytest.mark.usefixtures("measured_boxes")

# why: the two ends, c1 on Verizon's AS701 and c3 on Cogent's AS174, each at a documentation address (RFC 5737) in
# place of its rented host's own, since the proof never asks whether an end's address is public; and the AS number and
# name of every address their routes show, as the set's trace record holds them, the private gateways with none
C1, C3 = "192.0.2.101", "203.0.113.103"
VERIZON, COGENT = (701, "UUNET - Verizon Business, US"), (174, "COGENT-174 - Cogent Communications, LLC, US")
COGENT_CORE = ["154.54.45.177", "154.54.170.70", "154.54.84.214", "154.54.84.202", "154.54.45.230", "154.54.80.6"]
ROWS: dict[str, tuple[int, str] | None] = {
    C1: VERIZON,
    "71.178.245.1": VERIZON,
    "100.41.22.176": VERIZON,
    "100.41.22.178": VERIZON,
    C3: COGENT,
    "38.82.223.1": COGENT,
    **dict.fromkeys(COGENT_CORE, COGENT),
    "172.17.0.1": None,
    "192.168.1.1": None,
}
# why: c1's recorded route to c3 by TTL, its silent TTLs after the tenth left out: c1's two private gateways, Verizon's
# routers, then Cogent's from TTL 7, c3 itself never answering. Its AS path is 701 then 174, the two ends' alone
THERE = [
    (1, ["172.17.0.1"]),
    (2, ["192.168.1.1"]),
    (3, ["71.178.245.1"]),
    (4, ["100.41.22.176", "100.41.22.178"]),
    (5, []),
    (6, []),
    (7, ["154.54.45.177"]),
    (8, ["154.54.170.70"]),
    (9, ["154.54.84.214", "154.54.84.202"]),
    (10, ["154.54.45.230", "154.54.80.6"]),
]
# why: the route there with Cogent's answers gone, only c1's gateways and Verizon's own routers left, and with one
# Cogent router in their place
INSIDE = THERE[:6]
VIA = [*INSIDE, (7, COGENT_CORE[:1])]
# why: c3's route back to c1, assembled from the same record, which holds no trace back: c3's own two gateways, from
# its recorded route to c2, then the route there's routers in reverse
BACK = [
    (1, ["172.17.0.1"]),
    (2, ["38.82.223.1"]),
    (3, ["154.54.45.230", "154.54.80.6"]),
    (4, ["154.54.84.214", "154.54.84.202"]),
    (5, ["154.54.170.70"]),
    (6, ["154.54.45.177"]),
    (7, ["100.41.22.176", "100.41.22.178"]),
    (8, ["71.178.245.1"]),
]
# why: the ring's third end, c2 on Amazon's AS14618, at a documentation address too, with its recorded route to c1,
# its private gateway and Amazon's reserved addresses (240/4, no origin) then Verizon's border, and c3's recorded route
# to it, Cogent's routers alone
C2, AMAZON = "198.51.100.102", (14618, "AMAZON-AES - Amazon.com, Inc., US")
C2_TO_C1 = [
    (1, ["172.17.0.1"]),
    (2, ["244.5.9.149", "244.5.9.153", "244.5.9.151"]),
    (3, ["240.7.56.2", "240.7.56.0", "240.7.56.3"]),
    (4, ["242.22.203.145", "242.22.203.23", "242.22.203.151"]),
    (5, ["240.3.180.230", "240.3.180.174", "240.3.180.231"]),
    (6, []),
    (7, ["100.41.22.177", "100.41.22.179"]),
]
C3_TO_C2 = [
    (1, ["172.17.0.1"]),
    (2, ["38.82.223.1"]),
    (3, ["154.54.45.229", "154.54.80.5"]),
    (4, ["154.54.84.201", "154.54.84.213"]),
    (5, ["154.54.89.178", "154.54.90.62", "154.54.0.142"]),
]
# why: the two routes the record lacks, assembled from it: c2's to c3, its gateway and Amazon's reserved addresses
# then c3's Cogent routers in reverse, and c1's to c2, its gateways and Verizon's routers then c2's route in reverse
C2_TO_C3 = [
    *C2_TO_C1[:5],
    (6, ["154.54.89.178", "154.54.90.62", "154.54.0.142"]),
    (7, ["154.54.84.201", "154.54.84.213"]),
    (8, ["154.54.45.229", "154.54.80.5"]),
    (9, ["38.82.223.1"]),
]
C1_TO_C2 = [
    *THERE[:4],
    (5, ["100.41.22.177", "100.41.22.179"]),
    (6, []),
    (7, ["240.3.180.230", "240.3.180.174", "240.3.180.231"]),
    (8, ["242.22.203.145", "242.22.203.23", "242.22.203.151"]),
    (9, ["240.7.56.2", "240.7.56.0", "240.7.56.3"]),
    (10, ["244.5.9.149", "244.5.9.153", "244.5.9.151"]),
]
RING_ROWS = ROWS | {
    C2: AMAZON,
    "100.41.22.177": VERIZON,
    "100.41.22.179": VERIZON,
    **dict.fromkeys(["154.54.45.229", "154.54.80.5", "154.54.84.201", "154.54.84.213"], COGENT),
    **dict.fromkeys(["154.54.89.178", "154.54.90.62", "154.54.0.142"], COGENT),
    **dict.fromkeys(["244.5.9.149", "244.5.9.153", "244.5.9.151", "240.7.56.2", "240.7.56.0", "240.7.56.3"], None),
    **dict.fromkeys(["242.22.203.145", "242.22.203.23", "242.22.203.151"], None),
    **dict.fromkeys(["240.3.180.230", "240.3.180.174", "240.3.180.231"], None),
}
# why: V4 Pro's ring's c7 on CD-Telematika's AS25512 and c8 on T-Mobile's AS13036, at c1's and c3's documentation
# addresses, c7's gateway on its own /24 at one too, and their routes both ways by TTL as the hand ICMP trace record
# holds them, each through NIX.CZ's peering LAN, whose routers no AS announces; then the route there with T-Mobile's
# router silent, and the route back with CD-Telematika's, so each way's only answer outside its source's network is the
# exchange's
CDT, TMOBILE = (25512, "CDT-AS - CD-Telematika a.s., CZ"), (13036, "TMOBILE-CZ - T-Mobile Czech Republic a.s., CZ")
C7_GATEWAY = "192.0.2.1"
PRO: dict[str, tuple[int, str] | None] = {
    C1: CDT,
    C7_GATEWAY: CDT,
    "81.19.33.34": CDT,
    "81.19.33.29": CDT,
    C3: TMOBILE,
    "62.141.5.8": TMOBILE,
    **dict.fromkeys(["91.210.16.26", "91.210.16.100", "192.168.2.1"]),
}
PRO_THERE = [
    (1, ["172.17.0.1"]),
    (2, [C7_GATEWAY]),
    (3, ["81.19.33.34"]),
    (4, ["91.210.16.26"]),
    (5, ["62.141.5.8"]),
    (6, [C3]),
]
PRO_BACK = [
    (1, ["172.17.0.1"]),
    (2, ["192.168.2.1"]),
    (3, ["62.141.5.8"]),
    (4, []),
    (5, ["91.210.16.100"]),
    (6, ["81.19.33.29"]),
    (7, [C1]),
]
# why: the same hop's UDP routes, as the CLI's trace record before the hand trace holds them: there through the
# exchange into T-Mobile's router, and back with no answer between T-Mobile's router and c7, where the ICMP probe
# drew NIX.CZ's and CD-Telematika's; and an ICMP probe that drew only the box's own gateway, as one from NGN's box in
# Prague did
PRO_UDP_THERE, PRO_UDP_BACK = (
    [PRO_THERE[0], (2, []), (3, []), *PRO_THERE[3:]],
    [*PRO_BACK[:4], (5, []), (6, []), PRO_BACK[6]],
)
GATEWAY_ONLY = [(1, ["172.17.0.1"])]
LAN_THERE, LAN_BACK = [*PRO_THERE[:4], (5, []), PRO_THERE[5]], [*PRO_BACK[:5], (6, []), PRO_BACK[6]]
# why: an AS of Verizon's organisation under another number, a documentation one, and a shared address (100.64/10)
IN_VERIZON = (64496, "EXAMPLE - Verizon Business, US")
SHARED = "100.64.0.1"
EVERY = "0.0.0.0"  # noqa: S104  # why: the address the refusal is about
type Rows = list[tuple[int, list[str]]]


def routed(target: str, rows: Rows, error: str | None = None, icmp: Rows = GATEWAY_ONLY) -> Routed:
    """The box's message for a trace to `target` from a private source address, its UDP probe's route over `rows` and
    its ICMP probe's over `icmp`, the trace cut short by `error`."""
    udp, by_icmp = ([RouteHop(ttl=ttl, addresses=row, rtt_ms=[]) for ttl, row in way] for way in (rows, icmp))
    routes = [
        ProbedRoute(probe="udp", hops=udp, printed=[], error=None),
        ProbedRoute(probe="icmp", hops=by_icmp, printed=[], error=None),
    ]
    return Routed(target=target, source="172.17.0.2", routes=routes, error=error)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-22")
@pytest.mark.parametrize(
    ("there", "back", "changed", "refused", "icmp", "proven"),
    [
        pytest.param(THERE, BACK, {}, None, GATEWAY_ONLY, True, id="direct-peering-both-ways"),
        pytest.param(INSIDE, BACK, {}, None, GATEWAY_ONLY, False, id="no-outside-answer-there"),
        pytest.param(THERE, BACK[:6], {}, None, GATEWAY_ONLY, False, id="no-outside-answer-back"),
        pytest.param(
            [*INSIDE, (7, [C3])], BACK, {}, None, GATEWAY_ONLY, False, id="only-the-destination-answers-outside"
        ),
        pytest.param(
            [*INSIDE, (7, [C3]), (8, COGENT_CORE[:1])],
            BACK,
            {},
            None,
            GATEWAY_ONLY,
            False,
            id="outside-after-the-destination",
        ),
        pytest.param(
            THERE, BACK, {C3: IN_VERIZON}, None, GATEWAY_ONLY, False, id="ends-of-one-organisation-under-two-ases"
        ),
        pytest.param(
            VIA, BACK, {COGENT_CORE[0]: IN_VERIZON}, None, GATEWAY_ONLY, False, id="router-of-the-sources-organisation"
        ),
        pytest.param(VIA, BACK, {COGENT_CORE[0]: None}, None, GATEWAY_ONLY, False, id="router-unresolved"),
        pytest.param(
            INSIDE, BACK, {"192.168.1.1": COGENT}, None, GATEWAY_ONLY, False, id="private-gateway-with-an-origin"
        ),
        pytest.param(
            [*INSIDE, (7, [SHARED])],
            BACK,
            {SHARED: COGENT},
            None,
            GATEWAY_ONLY,
            False,
            id="shared-address-with-an-origin",
        ),
        pytest.param(
            THERE, BACK, {}, "no route to 192.0.2.101: Network is unreachable", BACK, False, id="way-back-refused"
        ),
        pytest.param(PRO_UDP_THERE, PRO_UDP_BACK, PRO, None, PRO_BACK, True, id="icmp-alone-shows-the-way-back"),
        pytest.param(PRO_UDP_THERE, PRO_UDP_BACK, PRO, None, GATEWAY_ONLY, False, id="no-probe-shows-the-way-back"),
        pytest.param(
            LAN_THERE, PRO_BACK, PRO, None, GATEWAY_ONLY, True, id="an-exchanges-lan-the-only-outside-answer-there"
        ),
        pytest.param(
            PRO_THERE, LAN_BACK, PRO, None, GATEWAY_ONLY, True, id="an-exchanges-lan-the-only-outside-answer-back"
        ),
    ],
)
def test_a_hop_crosses_only_when_each_way_leaves_its_own_sources_network(
    whois_of, there, back, changed, refused, icmp, proven
):
    """Both records of the hop between c1 and c3 are proven on the recorded route there and the assembled one back,
    each leaving its source's network straight into the other end's. Both are unproven when Cogent's answers leave the
    route there or Verizon's the route back; when the only answer outside Verizon is c3's own address, or the one
    outside answer comes after it; when c3's address, or the one Cogent router left, belongs to Verizon's organisation
    under another AS number; when that router has no origin; when a private gateway or a shared address is named an AS
    by the lookup; and when the trace back did not run, though its ICMP route would show it. A proof that read one way
    only, counted the destination or what answered past it, compared AS numbers alone, counted an unresolved, private
    or shared address, trusted a refused trace, or left a hop's two records apart would pass a hop the route never
    shows crossing. Each of those ways back also holds an ICMP probe that drew only the box's gateway, which changes
    no verdict. Pro's hop between c7 and c8 is proven when either way's only answer outside its source's network is a
    router on NIX.CZ's peering LAN, which no AS announces; a proof that counted no address on a listed exchange's LAN
    would refuse it. The same hop, whose UDP probes drew nothing outside T-Mobile on the way back, is proven when that
    way's ICMP probe drew NIX.CZ's and CD-Telematika's routers, and unproven when it drew only the gateway too; a proof
    that read the UDP route alone would refuse the first, and one that let either way's probe stand for the other
    would pass the second."""
    server = server_address(whois_of(ROWS | changed))
    traces = [("c1", "c3", routed(C3, there)), ("c3", "c1", routed(C1, back, refused, icmp))]

    hops = traced_hops(traces, {"c1": C1, "c3": C3}, server=server)

    assert [hop.proven for hop in hops] == [proven, proven], verdicts(hops)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-22")
def test_each_record_holds_its_own_hops_verdict_in_a_ring_of_three(whois_of):
    """In the set's ring of c3, c2 and c1, traced both ways in the order the trace step runs them, only the hop
    between c1 and c3 is proven: c3's route to c2 shows Cogent's routers alone, and c1's route to c2 Verizon's and
    reserved addresses alone, so the two hops at c2 are unproven on all four of their records, and each record names
    the UDP probe as showing its own route leave its source's network, but those two. A proof that judged a trace with
    another hop's, paired by its source end alone or by position, would prove the hop between c2 and c3, and a record
    judged from another source's network would name the wrong traces."""
    server = server_address(whois_of(RING_ROWS))
    traces = [
        ("c3", "c2", routed(C2, C3_TO_C2)),
        ("c2", "c1", routed(C1, C2_TO_C1)),
        ("c1", "c3", routed(C3, THERE)),
        ("c2", "c3", routed(C3, C2_TO_C3)),
        ("c1", "c2", routed(C2, C1_TO_C2)),
        ("c3", "c1", routed(C1, BACK)),
    ]

    hops = traced_hops(traces, {"c1": C1, "c2": C2, "c3": C3}, server=server)

    assert [(hop.proven, hop.shown_by) for hop in hops] == [
        (False, []),
        (False, ["udp"]),
        (True, ["udp"]),
        (False, ["udp"]),
        (False, []),
        (True, ["udp"]),
    ], verdicts(hops)


# why: each box of the set at its own recorded address, every route the set's trace record holds or the table above
# assembles from it, by its two ends, each refusal line's hop and why, and why each hop at c2 is unproven: c3's route
# to c2 shows Cogent's routers alone, and c1's route to c2 Verizon's and reserved addresses alone
ADDRESS = {"c1": C1, "c2": C2, "c3": C3}
SET_ONE = {
    ("c3", "c2"): C3_TO_C2,
    ("c2", "c1"): C2_TO_C1,
    ("c1", "c3"): THERE,
    ("c2", "c3"): C2_TO_C3,
    ("c1", "c2"): C1_TO_C2,
    ("c3", "c1"): BACK,
}
REFUSED_HOP = re.compile(r"the hop (\S+) is not shown to cross the public internet: ([^;]+)")
FROM_C3 = "no address outside c3's network answered on the route c3->c2 to udp or icmp probes"
FROM_C1 = "no address outside c1's network answered on the route c1->c2 to udp or icmp probes"
# why: a two-stage trace record of c1 and c2 through documentation addresses, each hop marked proven since a transit's
# address answered on its way, which proof (b) refuses; and an address no fake box has
GOLDEN_TRACE = Path(__file__).with_name("goldens") / "trace.json"
ELSEWHERE = "192.0.2.9"
# why: the fake boxes of the launcher's table, but for the golden record's two
THREE = ("b1", "b2", "b3")


def printed(target: str, rows: list[tuple[int, list[str]]]) -> str:
    """traceroute -n's text for the route to `target` over `rows`, each answering address with one round trip."""
    lines = [f"traceroute to {target} ({target}), 30 hops max, 60 byte packets"]
    lines += [f" {ttl}  " + ("  ".join(f"{a}  1.000 ms" for a in row) or "* * *") for ttl, row in rows]
    return "\n".join(lines) + "\n"


def launch_refusal(place_dir: Path) -> str:
    """The ring launcher's refusal of the placement in `place_dir`, empty when it serves the ring."""
    try:
        ring_run.placed_ring(place_dir)
    except PreconditionError as error:
        return str(error)
    return ""


@pytest.mark.model
@pytest.mark.assertion("PLACE-23")
@pytest.mark.assertion("PLACE-28")
@pytest.mark.assertion("PLACE-38")
@pytest.mark.parametrize(
    ("ring", "seats", "routes", "status", "refused", "advised"),
    [
        pytest.param(("c1", "c3"), {}, {("c1", "c3"): THERE, ("c3", "c1"): BACK}, 0, [], None, id="every-hop-proven"),
        pytest.param(
            ("c2", "c1", "c3"),
            {},
            SET_ONE | {("c1", "c2"): VIA},
            1,
            [("c3->c2", FROM_C3)],
            "",
            id="a-ring-of-three-whose-closing-hop-alone-is-unproven",
        ),
        pytest.param(
            ("c3", "c2", "c1"),
            {"body": "c2"},
            SET_ONE,
            1,
            [("c3->c2", FROM_C3), ("c2->c1", FROM_C1)],
            " --body c2",
            id="the-sets-ring-of-three-with-its-body-seat-fixed",
        ),
        pytest.param(
            ("c3", "c2", "c1"),
            {"head": "c3", "body": "c2"},
            SET_ONE,
            1,
            [("c3->c2", FROM_C3), ("c2->c1", FROM_C1)],
            " --head c3 --body c2",
            id="the-sets-ring-of-three-with-its-head-and-body-seat-fixed",
        ),
    ],
)
def test_a_ring_with_a_hop_not_shown_to_cross_is_refused_by_its_trace_and_by_its_launcher(  # noqa: PLR0913, PLR0917  # why: four fixtures and a row's six columns
    fake_net, whois_of, capsys, cli_name, ring, seats, routes, status, refused, advised
):
    """Each box prints its recorded route to each peer as traceroute would, and the trace step, then the ring launcher,
    run on what the step recorded. The ring of c1 and c3 traced both ways passes both: the step exits 0 and the
    launcher serves it. With c1's route to c2 through a Cogent router, the ring of c2, c1 and c3 has one hop unproven,
    its closing one; in the set's own ring of three, chosen with c2 in its body seat, and again with c3 at its head as
    well, both hops at c2 are. Each is refused at both places, naming the hop and why and ending with what to do next:
    the step exits 1, the hop among its record's problems and in what it prints, and the launcher refuses the
    placement, each telling the set's ring to choose again with --body c2, or --head c3 --body c2. A step that only
    recorded an unproven hop or skipped the closing one, a launcher that read no trace or an older one or refused a
    ring its trace proves, or a refusal that left out what to do next or a seat it was chosen with, would each fail
    here."""
    net = fake_net(["c1", "c2", "c3"], listed=ADDRESS)
    for (src, dst), rows in routes.items():
        (net.homes[src] / "routes").mkdir(exist_ok=True)
        (net.homes[src] / "routes" / ADDRESS[dst]).write_text(printed(ADDRESS[dst], rows))
    place_dir = net.placed(net.run_dir.with_name("vast"), ring=ring, **seats).resolve()

    traced = command.main(["trace", "--run-dir", str(place_dir), "--whois", whois_of(RING_ROWS)])
    said = capsys.readouterr().out
    newest = max((place_dir / records.TRACES).glob("*.json"))
    problems = "; ".join(records.read(newest.parent, newest.name, records.Traced).problems)
    refusal = launch_refusal(place_dir)
    choose = f"({cli_name} place choose --run-dir {place_dir}{advised}, with --exclude NAME to bar a candidate too)"

    assert (
        traced,
        REFUSED_HOP.findall(problems),
        REFUSED_HOP.findall(said),
        REFUSED_HOP.findall(refusal),
        refusal == "",
        choose in said,
        choose in refusal,
    ) == (status, refused, refused, refused, not refused, advised is not None, advised is not None)


type Record = dict[str, Any]


def rewritten(change: Callable[[Record], Record]) -> Callable[[Path], object]:
    """An edit of a trace record's file: its JSON read, changed by `change`, and written back."""
    return lambda path: path.write_text(json.dumps(change(json.loads(path.read_text()))))


def one_way(record: Record) -> Record:
    """The record with each hop traced in the ring's direction alone, the first half of the step's order."""
    return record | {"hops": record["hops"][: len(record["hops"]) // 2]}


def golden(record: Record) -> Record:
    """The golden trace, whose hops are marked proven since a transit's address answered on their way, which proof (b)
    refuses, made from this placement's records."""
    return json.loads(GOLDEN_TRACE.read_text()) | {"inputs": record["inputs"]}


def verdict_gone(record: Record) -> Record:
    """The record with its first trace's `proven` taken out."""
    first, *rest = record["hops"]
    return record | {"hops": [{key: value for key, value in first.items() if key != "proven"}, *rest]}


def routers_gone(record: Record) -> Record:
    """The record with no router answering on the trace b2->b3, its `proven` left as it was."""
    return record | {
        "hops": [h | {"routes": []} if (h["src"], h["dst"]) == ("b2", "b3") else h for h in record["hops"]]
    }


def twice(record: Record) -> Record:
    """The record with its trace b2->b3 held twice, the first copy with its routers gone."""
    gone = next(h for h in routers_gone(record)["hops"] if (h["src"], h["dst"]) == ("b2", "b3"))
    return record | {"hops": [gone, *record["hops"]]}


def retargeted(record: Record) -> Record:
    """The record with its first trace, b1->b2, aimed at an address that isn't b2's, given b2's origin."""
    first, *rest = record["hops"]
    origins = first["origins"] | {ELSEWHERE: first["origins"][first["target"]]}
    return record | {"hops": [first | {"target": ELSEWHERE, "origins": origins}, *rest]}


def misread(record: Record) -> Record:
    """The record with its first trace's router written as a word, not an address."""
    first, *rest = record["hops"]
    route = [{"ttl": 1, "addresses": ["a-router"], "rtt_ms": [1.0]}]
    probed = {"probe": "udp", "route": route, "printed": [], "refused": None, "as_path": []}
    return record | {"hops": [first | {"routes": [probed]}, *rest]}


def choose_again(trace: Path) -> None:
    """The ring chosen again after the trace, as `--exclude` does, its choice's record changed."""
    choice = trace.parent.parent / records.CHOICE
    choice.write_text(json.dumps(json.loads(choice.read_text()) | {"lap_ms": 1.0}))


def shadowed(trace: Path) -> None:
    """The record copied under a name the trace step never gives, then the step's own with b2->b3's routers gone."""
    trace.with_name("latest.json").write_bytes(trace.read_bytes())
    rewritten(routers_gone)(trace)


@pytest.mark.model
@pytest.mark.assertion("PLACE-23")
@pytest.mark.parametrize(
    ("ring", "edit", "refusal"),
    [
        pytest.param(THREE, Path.unlink, r"holds no trace record under traces/", id="no-trace"),
        pytest.param(
            THREE,
            rewritten(one_way),
            r"the hop b1->b2 is not shown to cross the public internet: the record holds no trace b2->b1",
            id="each-hop-one-way-as-before-proof-b",
        ),
        pytest.param(
            ("c1", "c2"),
            rewritten(golden),
            r"the hop c1->c2 is not shown to cross the public internet: no address outside c1's network answered",
            id="a-two-stage-record-from-before-proof-b",
        ),
        pytest.param(
            THREE,
            rewritten(verdict_gone),
            r"is not a trace record the launcher can read: .*missing required field `proven`",
            id="a-hop-missing-its-verdict",
        ),
        pytest.param(
            THREE,
            rewritten(lambda record: record | {"problems": ["the trace b1->b2 was refused: timed out"]}),
            r"records a step that did not pass: the trace b1->b2 was refused",
            id="a-trace-that-did-not-pass",
        ),
        pytest.param(
            THREE, choose_again, r"was made from a choice\.json that has changed since", id="a-ring-chosen-since"
        ),
        pytest.param(
            THREE,
            rewritten(lambda record: record | {"inputs": {}}),
            r"names no choice\.json it was made from",
            id="a-trace-of-no-choice",
        ),
        pytest.param(
            THREE,
            rewritten(retargeted),
            r"its trace b1->b2 went to 192\.0\.2\.9, not to b2's address 127\.0\.0\.1",
            id="a-trace-to-another-address",
        ),
        pytest.param(THREE, rewritten(twice), r"holds 2 traces b2->b3", id="a-trace-held-twice"),
        pytest.param(
            THREE,
            rewritten(misread),
            r"is not a trace record the launcher can read: 'a-router' does not appear to be an IPv4 or IPv6 address",
            id="a-router-that-is-no-address",
        ),
        pytest.param(
            THREE,
            rewritten(routers_gone),
            r"the hop b2->b3 is not shown to cross the public internet: no address outside b2's network answered",
            id="a-hop-proven-by-hand",
        ),
        pytest.param(
            THREE,
            shadowed,
            r"the hop b2->b3 is not shown to cross the public internet: no address outside b2's network answered",
            id="a-copy-under-a-name-the-step-never-gives",
        ),
    ],
)
def test_the_launcher_refuses_a_trace_record_that_does_not_prove_each_hop_whatever_tool_or_hand_wrote_it(
    fake_net, tmp_path, ring, edit, refusal
):
    """A placement whose trace proves every hop (`FakeNet.traced`), changed as an older tool or a hand leaves it, is
    refused before any step, the refusal naming the record or the hop and why: with no trace at all; with each hop
    traced in the ring's direction alone, as the step traced before proof (b), so b1->b2 has no way back; with the
    golden two-stage record the step wrote then, whose hops it marked proven though no public address outside c1's
    network answered; with a trace's `proven` gone; with the record marked failed; with the ring chosen again since;
    with the record naming no choice it was made from; with the trace b1->b2 aimed at another address; with the trace
    b2->b3 held twice, its first copy emptied of its routers; with a router written as a word; with the trace b2->b3
    emptied of its routers but still marked proven; and with the proven record copied under a name the step never
    gives beside the step's own, so emptied. A launcher that trusted a record's `proven` or outcome, decoded it
    loosely, judged a hop from one direction, took a trace of another choice or address, kept the last of two traces
    of a direction, or read a file the step never wrote would serve one of them."""
    net = fake_net(list(ring))
    place_dir = net.placed(tmp_path / "vast", ring=ring)
    edit(max((place_dir / records.TRACES).glob("*.json")))

    with pytest.raises(PreconditionError, match=refusal):
        ring_run.placed_ring(place_dir)


@pytest.mark.model
@pytest.mark.assertion("PLACE-23")
def test_a_teardown_reads_no_trace_so_a_ring_whose_trace_is_gone_still_has_its_boxes_released(fake_net, tmp_path):
    """The teardown's read of a placement whose ring served, its trace record gone since, still names every box of
    the ring by its role. A teardown refused for its trace would leave every box of the ring billing."""
    net = fake_net(["b1", "b2", "b3"])
    place_dir = net.placed(tmp_path / "vast")
    max((place_dir / records.TRACES).glob("*.json")).unlink()

    placed = ring_run.placed_ring(place_dir, served=["b1", "b2", "b3"])

    assert [ring_box.candidate.name for ring_box in placed.boxes.values()] == ["b1", "b2", "b3"]


def changed(traces: dict[tuple[str, str], Record]) -> Callable[[Record], Record]:
    """An edit of a trace record: each trace `traces` names, by its two ends, with the fields given changed."""
    return lambda record: record | {"hops": [h | traces.get((h["src"], h["dst"]), {}) for h in record["hops"]]}


@pytest.mark.model
@pytest.mark.assertion("PLACE-34")
@pytest.mark.parametrize(
    ("traces", "facts"),
    [
        pytest.param(
            {("b2", "b1"): {"source": "10.0.0.2"}, ("b2", "b3"): {"source": "10.0.1.2"}},
            r"\bb2\b[^;]*\b10\.0\.0\.2\b[^;]*\b10\.0\.1\.2\b[^;]*;[^;]*\binterface\b",
            id="a-box-whose-two-traces-leave-from-two-addresses",
        ),
        pytest.param(
            {("b3", "b1"): {"source": None, "refused": "no route to 127.0.0.1: Network is unreachable"}},
            r"\bb3\b[^;]*\bb1\b[^;]*no route to 127\.0\.0\.1: Network is unreachable",
            id="a-trace-that-recorded-no-source",
        ),
        pytest.param(
            {("b1", "b2"): {"source": EVERY}},
            r"^(?![\s\S]*\binterface\b)[\s\S]*\bb1\b[^;]*\bb2\b[^;]*\b0\.0\.0\.0\b",
            id="a-trace-record-whose-source-is-the-unspecified-address-beside-a-real-one",
        ),
    ],
)
def test_the_launcher_refuses_a_box_whose_outgoing_traces_name_no_source_or_two(fake_net, tmp_path, traces, facts):
    """A ring of three whose trace proves every hop, with b2's trace to its predecessor b1 leaving from one address and
    its trace to its successor b3 from another, is refused before any step, the refusal naming b2, the predecessor's
    address and then the successor's, and an interface to give the machine; with b3's trace to b1 recording no source,
    since the box had no route there, it is refused naming the trace's two ends and its error; with b1's trace to b2
    naming 0.0.0.0 beside its real source toward b3, a stored record no live message could give, it is refused naming
    b1, the trace's other end and the address, and not as a box of two sources. A launcher that bound a box on one of
    its two sources would leave its other hop off the address its trace proved, one that took a trace with no source
    would bind its stage on nothing it could name, and one that took 0.0.0.0 would bind every address of the box."""
    net = fake_net(list(THREE))
    place_dir = net.placed(tmp_path / "vast")
    rewritten(changed(traces))(max((place_dir / records.TRACES).glob("*.json")))

    with pytest.raises(PreconditionError, match=facts):
        ring_run.placed_ring(place_dir)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-34")
def test_the_route_tool_names_the_address_the_kernel_sends_from_toward_its_target():
    """Toward 127.0.0.2 the kernel sends from 127.0.0.1, the loopback interface's own address, on Linux and on macOS,
    and the route tool's source is that address with no error. A tool that named the target, the wildcard, or an
    address of its own choosing would bind a box's QUIC endpoint off the address its traces leave from."""
    assert route.source_toward("127.0.0.2") == ("127.0.0.1", None)


@pytest.mark.unit
@pytest.mark.assertion("NETCLASS-15")
@pytest.mark.skipif(sys.platform != "linux", reason="the route's device is read from rtnetlink, which only Linux has")
def test_the_route_tools_way_out_leaves_from_its_traces_source_through_the_device_its_route_names(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """The route tool run as placement runs it, with --egress toward 127.0.0.2, prints the way out from 127.0.0.1, the
    source its trace records, through lo, the device the kernel's route from that source names, with no error, in a
    line placement's decoder takes. A way out that took its source from a second lookup, lost the device, or read
    another attribute of the kernel's answer than the output device's would name another address, no device or none
    at all, and the probe would check the wrong interface for a tunnel. On loopback every route leaves through lo, so a
    query packed wrongly is NETCLASS-11's to catch, in the netns lane's policy-routed tunnels."""
    monkeypatch.setattr(sys, "argv", ["place-route.py", "127.0.0.2", "--egress"])

    route.main()

    way_out = decode(0, capsys.readouterr().out, Egress)

    assert way_out == Egress(target="127.0.0.2", source="127.0.0.1", interface="lo", error=None)
