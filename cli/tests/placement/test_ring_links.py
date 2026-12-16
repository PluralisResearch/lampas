"""A session's link commands (LINKS-1 to LINKS-4): the box's shape script run by bash against a stand-in `tc` that
keeps the qdiscs and filters it is given, as the kernel keeps a device's; the bands a measured hop is judged within,
each case's figures taken from a run on real netem queues between network namespaces; and `shape`, `unshape` and
`links` on placement's fake boxes (`conftest.py`), whose plan is given an address a box, since they share 127.0.0.1.
"""

import itertools
import json
import os
import subprocess
from pathlib import Path

import pytest

from pluralis.cli import metrics, part_rings, provision, ring_run, ring_session
from pluralis.cli.link_measure import BulkRun, problems
from pluralis.cli.link_shape import (
    CLEAR,
    LINKS_FILE,
    Links,
    Peer,
    Shape,
    rate_problem,
    round_trip_problem,
    shape_script,
    write_links,
)
from pluralis.cli.placement.records import GateHop
from pluralis.cli.plan import read_plan
from pluralis.cli.ring_links import LINKS_DIR
from pluralis.cli.ring_part import HOPS, Part, Session
from pluralis.cli.ring_session import Setup
from pluralis.testing.bench import labelled

NAMES = ("b1", "b2", "b3")
ROLES = {"b1": "head", "b2": "body-1", "b3": "tail"}
SETUP = Setup(script="mkdir -p ring/mailbox ring/out", stages={}, session=Session(draft_length=3, commit="c0ffee"))
# why: the shape the tests ask for, 100 Mbit/s and 7.5 ms each way, as tc is given it
ASKED = Shape(mbit_s=100, delay_ms=7.5)
FAR = Shape(mbit_s=1000, delay_ms=20)
LONG = Shape(mbit_s=100, delay_ms=400)
FAST = Shape(mbit_s=4000, delay_ms=7.5)
QUEUE = "delay 7500us rate 100000000bit limit 10000"
# why: each fake box's advertised and bound address in the session's plan, documentation and private ranges
PUBLIC = {"b1": "192.0.2.1", "b2": "192.0.2.2", "b3": "192.0.2.3"}
INNER = {"b1": "10.0.0.1", "b2": "10.0.0.2", "b3": "10.0.0.3"}
# why: tc as a box's shape script calls it, holding the root qdisc, the queues and the filters it is given under
# `tc/` in the box's home: a default root of handle 0:, which no delete removes, until a root is added; netem refused
# as a kernel without the module refuses it while the home holds `no-netem`; at its first call it copies the file the
# box's `watch` names, when it has one, to `watched`, so a test reads what that file held as the box was reached
TC = r"""#!/bin/sh
state=$HOME/tc
[ -d "$state" ] || [ ! -f "$HOME/watch" ] || cp "$(cat "$HOME/watch")" "$HOME/watched"
mkdir -p "$state"
root=$(cat "$state/root" 2>/dev/null || echo "mq 0:")
case "$1 $2" in
"qdisc show")
  dev=" dev ens4"
  [ "${3-}" = dev ] && dev=""
  echo "qdisc $root$dev root refcnt 2"
  [ ! -f "$state/queues" ] || sed "s/^\([^ ]* [^ ]*\) /qdisc \1$dev /" "$state/queues"
  exit 0 ;;
"qdisc del")
  case "$root" in *" 0:") echo "Error: Cannot delete qdisc with handle of zero." >&2; exit 2 ;; esac
  rm -f "$state/root" "$state/queues" "$state/filters"
  exit 0 ;;
"qdisc add")
  shift 4
  if [ "$1" = root ]; then echo "$4 $3" > "$state/root"; exit 0; fi
  class=$2 handle=$4 kind=$5
  shift 5
  if [ "$kind" = netem ] && [ -f "$HOME/no-netem" ]; then
    echo "Error: Specified qdisc kind is unknown." >&2
    exit 2
  fi
  echo "$kind $handle parent $class $*" >> "$state/queues"
  exit 0 ;;
"filter add") shift 4; echo "$*" >> "$state/filters"; exit 0 ;;
"filter show") cat "$state/filters" 2>/dev/null; exit 0 ;;
esac
echo "tc stand-in: $*" >&2
exit 64
"""
# why: `ip -4 -o route get ADDRESS` as iproute2 prints a route, every address through one device
IP = '#!/bin/sh\nfor address; do :; done\necho "$address dev ens4 src 10.0.0.9 uid 0 \\\\    cache "\n'


def tools(home: Path) -> Path:
    """The stand-in `tc`, `ip` and `modprobe` in a box's own `bin/`, first on its PATH; the box's home."""
    (home / "bin").mkdir(parents=True, exist_ok=True)
    for name, text in (("tc", TC), ("ip", IP), ("modprobe", "#!/bin/sh\nexit 0\n")):
        (home / "bin" / name).write_text(text, encoding="utf-8")
        (home / "bin" / name).chmod(0o755)
    return home


def on_box(home: Path, script: str) -> subprocess.CompletedProcess[str]:
    """`script` run by bash in a box's home with its own `bin/` first on PATH, as the stand-in ssh runs it."""
    env = {"HOME": str(home), "PATH": os.pathsep.join((str(home / "bin"), os.environ["PATH"]))}
    return subprocess.run(["bash", "-s"], input=script, env=env, cwd=home, capture_output=True, text=True, check=False)


def held(home: Path) -> tuple[str, set[str], set[tuple[str, str, str, str, str]]]:
    """What a box's tc holds: its root qdisc, each queue as `band figures`, and each filter as its destination,
    protocol, port's end, port and band."""
    state = home / "tc"
    root = (state / "root").read_text(encoding="utf-8").strip() if (state / "root").is_file() else "mq 0:"
    queues = (state / "queues").read_text(encoding="utf-8").splitlines() if (state / "queues").is_file() else []
    filters = (state / "filters").read_text(encoding="utf-8").splitlines() if (state / "filters").is_file() else []
    words = [line.split() for line in filters]
    return (
        root,
        {" ".join(line.split()[3:]) for line in queues},
        {(w[w.index("dst") + 1], w[w.index("protocol", 3) + 1], w[-5], w[-4], w[-1]) for w in words},
    )


def matched(band: str, address: str, port: int, listen: int) -> set[tuple[str, str, str, str, str]]:
    """The filters that send one address of a peer to `band`: to its port and from this box's listener, on TCP and
    UDP."""
    ends = (("dport", port), ("sport", listen))
    return {(f"{address}/32", protocol, end, str(number), band) for protocol in ("6", "17") for end, number in ends}


@pytest.mark.model
@pytest.mark.assertion("LINKS-1")
def test_a_shaped_box_sends_each_peers_link_port_through_a_queue_of_its_own(tmp_path):
    """A box listening on 40003 shaped for two peers, one dialled on 40003 at two addresses and one on 41003: its
    device holds a prio root of three bands, a netem queue at the asked rate, delay and limit in bands 2 and 3, and
    filters that send to each band its peer's addresses on TCP and UDP, to the peer's port and from 40003. A script
    that matched only the peer's port would leave this box's answers to a peer's connections unshaped, so a hop's
    round trip would gain one delay and its acknowledgements none; one band for both peers would make two links
    share one rate."""
    box = tools(tmp_path / "box")
    peers = [
        Peer(name="b2", places=(("192.0.2.2", 40003), ("10.0.0.2", 40003))),
        Peer(name="b3", places=(("192.0.2.3", 41003),)),
    ]

    done = on_box(box, shape_script(ASKED, 40003, peers))

    root, queues, filters = held(box)
    assert (done.returncode, root) == (0, "prio 1e00:")
    assert queues == {f"1e00:2 {QUEUE}", f"1e00:3 {QUEUE}"}
    assert filters == (
        matched("1e00:2", "192.0.2.2", 40003, 40003)
        | matched("1e00:2", "10.0.0.2", 40003, 40003)
        | matched("1e00:3", "192.0.2.3", 41003, 40003)
    )


@pytest.mark.model
@pytest.mark.assertion("LINKS-1")
def test_a_box_shaped_again_holds_the_new_shape_alone(tmp_path):
    """A box shaped for two peers at 100 Mbit/s and 7.5 ms, then for one peer at 50 Mbit/s and no delay: it holds the
    second shape's one queue and four filters and nothing of the first. A script that added to the root it found
    would leave the first shape's queue and filters matching beside the second's, so a link would keep the old
    rate."""
    box = tools(tmp_path / "box")
    both = [Peer(name="b2", places=(("192.0.2.2", 40003),)), Peer(name="b3", places=(("192.0.2.3", 40003),))]
    on_box(box, shape_script(ASKED, 40003, both))

    done = on_box(box, shape_script(Shape(mbit_s=50, delay_ms=0), 40003, both[:1]))

    _, queues, filters = held(box)
    assert done.returncode == 0
    assert queues == {"1e00:2 delay 0us rate 50000000bit limit 10000"}
    assert filters == matched("1e00:2", "192.0.2.2", 40003, 40003)


@pytest.mark.model
@pytest.mark.assertion("LINKS-1")
@pytest.mark.parametrize(
    ("root", "fault", "status", "left"),
    [("htb 8001:", None, 3, "htb 8001:"), (None, "no-netem", 2, "mq 0:")],
    ids=["another-tools-root-is-refused-untouched", "a-kernel-without-netem-keeps-no-part-of-the-shape"],
)
def test_a_box_that_cannot_take_the_shape_is_left_as_it_was(tmp_path, root, fault, status, left):
    """A box whose device another tool gave a root qdisc, and a box whose kernel refuses netem: the script exits with
    its refusal's status, 3, or tc's, 2, and the device holds the root it held before, with no queue and no filter.
    A script that replaced another tool's root would undo that tool's work unasked, and one that stopped at the
    first failed step would leave a prio root with bands that shape nothing, which a later read takes for a
    shape."""
    box = tools(tmp_path / "box")
    if root is not None:
        (box / "tc").mkdir()
        (box / "tc" / "root").write_text(f"{root}\n", encoding="utf-8")
    if fault is not None:
        (box / fault).touch()

    done = on_box(box, shape_script(ASKED, 40003, [Peer(name="b2", places=(("192.0.2.2", 40003),))]))

    assert (done.returncode, held(box)) == (status, (left, set(), set()))


@pytest.mark.model
@pytest.mark.assertion("LINKS-1")
@pytest.mark.parametrize(
    ("root", "left"),
    [("prio 1e00:", "mq 0:"), (None, "mq 0:"), ("htb 8001:", "htb 8001:")],
    ids=["a-shaped-box-gets-its-default-back", "an-unshaped-box-loses-nothing", "another-tools-root-stays"],
)
def test_the_clear_script_removes_this_commands_shape_and_nothing_else(tmp_path, root, left):
    """The clear script on a shaped box, on one that holds no shape and on one whose root is another tool's: exit 0
    each time, the shaped box back at its default root and the other two as they were. A clear that deleted
    whatever root it found would remove another tool's queues, and one that failed on an unshaped box would make
    `unshape` fail on every ring a shape never reached."""
    box = tools(tmp_path / "box")
    if root == "prio 1e00:":
        on_box(box, shape_script(ASKED, 40003, [Peer(name="b2", places=(("192.0.2.2", 40003),))]))
    elif root is not None:
        (box / "tc").mkdir()
        (box / "tc" / "root").write_text(f"{root}\n", encoding="utf-8")

    done = on_box(box, CLEAR)

    assert (done.returncode, held(box)) == (0, (left, set(), set()))


@pytest.mark.unit
@pytest.mark.assertion("LINKS-2")
@pytest.mark.parametrize(
    ("unshaped_ms", "median_ms", "fails"),
    [(0.11, 15.2, False), (0.11, 0.11, True), (0.11, 7.6, True), (0.11, 30.2, True), (0.11, None, True)],
    ids=["both-ends-delay", "no-delay-at-all", "one-end-alone-delays", "twice-the-delay", "no-connect-crossed"],
)
def test_a_hops_round_trip_is_judged_against_its_unshaped_one_plus_twice_the_delay(unshaped_ms, median_ms, fails):
    """Under 100 Mbit/s and 7.5 ms each way, a hop of 0.11 ms unshaped: 15.2 ms, as two netem queues measured, is
    the shape's; 0.11 ms, 7.6 ms, 30.2 ms and no connect at all are each named. A band that read only an upper bound
    would pass a ring no box shaped, and one that took one end's delay for the hop's would pass a ring whose answers
    travel unshaped."""
    assert (round_trip_problem(ASKED, unshaped_ms, median_ms) is not None) is fails


@pytest.mark.unit
@pytest.mark.assertion("LINKS-2")
@pytest.mark.parametrize(
    ("shape", "sent", "received", "fails"),
    [
        (ASKED, 95.7, 95.6, False),
        (ASKED, 98.2, 42.9, False),
        (ASKED, 105.1, 93.0, False),
        (ASKED, 20928.7, 20914.4, True),
        (ASKED, 48.0, 47.5, True),
        (FAR, 610.0, 608.0, False),
        (FAR, 400.0, 398.0, True),
        (LONG, 16.0, 15.8, True),
        (LONG, 140.0, 139.0, True),
    ],
    ids=[
        "the-shapes-rate-less-its-headers",
        "a-receiver-that-waited-at-the-tests-end",
        "a-sender-that-counts-its-queue",
        "no-shape-on-the-link",
        "half-the-rate",
        "one-window-a-round-trip-on-a-long-fast-link",
        "under-what-one-window-carries",
        "a-slow-start-longer-than-the-omitted-seconds-is-named",
        "over-the-rate-however-long-the-ramp",
    ],
)
def test_a_hops_rate_is_judged_by_what_the_link_carried_whichever_end_miscounts(shape, sent, received, fails):
    """One stream's iperf3 sender and receiver rates over a hop of 0.5 ms unshaped, its first 2 s omitted. Under 100
    Mbit/s and 7.5 ms: 95.7 and 95.6, a shaped link's; 98.2 and 42.9, the same link under iperf3 3.9, whose receiver
    divides by the seconds it waited at the test's end; and 105.1 and 93.0, four streams whose sender counts what it
    left queued, all pass, while 20,929 and 20,914, the link with no shape, and 48.0 and 47.5 are each named. Under 1
    Gbit/s and 20 ms, one stream's 3 MiB window carries about 620 Mbit/s a 40.5 ms round trip, so 610 passes and 400
    is named. Under 100 Mbit/s and 400 ms, slow start takes about 6.4 s of 800 ms round trips, past the omitted 2 s, so
    a ramping 16 is named as unjudged, never passed or failed on its floor, and 140 over the ceiling. A band on the
    receiver's rate alone would fail every shaped link an older iperf3 measures, one on the sender's alone would fail
    four streams on a link that holds its rate, one on the shape's rate alone would fail every long fast link, and one
    that took a ramp for the window's rate would fail, or silently pass, every long link."""
    round_trip_ms = 0.5 + 2 * shape.delay_ms
    assert (rate_problem(shape, 1, round_trip_ms, 2.0, sent, received) is not None) is fails


def gate_hop(median_ms: float | None) -> GateHop:
    """A hop b1 to b2 timed by its connects at `median_ms`, every connect through."""
    return GateHop(
        src="b1",
        dst="b2",
        refused=None,
        connects=10,
        failed=0,
        slow=0,
        median_ms=median_ms,
        qualified_ms=50.0,
        healthy=True,
    )


@pytest.mark.unit
@pytest.mark.assertion("LINKS-2")
@pytest.mark.parametrize(
    ("unshaped_ms", "streams", "carried", "named"),
    [(0.5, 1, 610.0, 0), (0.5, 4, 700.0, 1), (None, 1, 300.0, 0)],
    ids=["one-window-a-round-trip", "four-windows-carry-the-shapes-rate", "no-unshaped-round-trip-no-floor"],
)
def test_a_measures_rates_are_judged_over_the_hops_shaped_round_trip(unshaped_ms, streams, carried, named):
    """A hop measured under 1 Gbit/s and 20 ms each way, 0.5 ms unshaped and 40.5 ms through the link's port: one
    stream carrying 610 Mbit/s holds what its window carries a 40.5 ms round trip; four at 700, whose windows would
    carry 2.5 Gbit/s, are named under the shape's rate; and with no connect through the unshaped port the floor isn't
    judged, the hop already named for that. A measure that took the round trip as 0 ms or as the unshaped one alone,
    or counted one window for four streams, would judge each against another rate."""
    shaped = gate_hop(None if unshaped_ms is None else unshaped_ms + 2 * FAR.delay_ms)
    runs = [BulkRun(streams=streams, sent_mbit_s=carried, received_mbit_s=carried - 1)]

    found = problems(FAR, gate_hop(unshaped_ms), shaped, runs, omit_s=2.0)

    assert len([line for line in found if "carried" in line]) == named


def set_up(fake_net, tmp_path: Path, names: tuple[str, ...]):
    """A placement of the fake boxes `names` set up for a session in `tmp_path/session`, each box holding the
    stand-in `tc`: the boxes, the placement's folder and the session's."""
    net = fake_net(list(names))
    place_dir = net.placed(tmp_path / "vast", ring=names).resolve()
    run_dir = (tmp_path / "session").resolve()
    run_dir.mkdir()
    (run_dir / "commit.bundle").write_bytes(b"bundle")
    placed = ring_run.placed_ring(place_dir)
    assert ring_session.session_set_up(placed, run_dir, SETUP, vastai="vastai", pause_s=0.0, connects=1) == 0
    for home in net.homes.values():
        tools(home)
    return net, place_dir, run_dir


@pytest.fixture
def session(fake_net, tmp_path):
    """A session on the three fake boxes (`set_up`)."""
    return set_up(fake_net, tmp_path, NAMES)


def apart(run_dir: Path) -> None:
    """The session's plan rewritten so that each stage advertises its box's PUBLIC address and binds its INNER one,
    on the ports the plan gave it."""
    plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
    for name, stage in zip(NAMES, [*plan["stages"], plan["tail"]], strict=True):
        stage["advertise"] = f"{PUBLIC[name]}:{stage['advertise'].rpartition(':')[2]}"
        stage["bind"] = f"{INNER[name]}:{stage['bind'].rpartition(':')[2]}"
    (run_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")


def recorded(run_dir: Path) -> tuple[dict[str, float] | None, list[str]]:
    """The shape and the unsure boxes the session's record of its links holds, as its JSON gives them."""
    record = json.loads((run_dir / LINKS_FILE).read_text(encoding="utf-8"))
    return record["shape"], record["unsure"]


def link_command(command: str, place_dir: Path, run_dir: Path, *words: str) -> int:
    """A link command's exit status through the session's entry point."""
    return ring_session.main([command, "--place-dir", str(place_dir), "--run-dir", str(run_dir), *words], connects=1)


SHAPE = ("--mbit-s", "100", "--delay-ms", "7.5")


@pytest.mark.model
@pytest.mark.assertion("LINKS-3")
def test_shape_puts_every_box_of_the_ring_under_the_shape(session):
    """`shape` at 100 Mbit/s and 7.5 ms on a session of three boxes: exit 0, each box holding a queue at those
    figures for each of its two peers, with filters for both of a peer's addresses to the peer's link port and from
    its own, and the session's record holding the shape with no box unsure, which as the head was first reached
    named all three boxes unsure. A command that shaped only the ring's direction would leave each hop's
    acknowledgements and its reverse unshaped, and one that wrote its record only at its end would, stopped midway,
    leave boxes shaped under a record that says none is."""
    net, place_dir, run_dir = session
    apart(run_dir)
    port = {name: net.link(name)[0] for name in NAMES}
    (net.homes["b1"] / "watch").write_text(str(run_dir / LINKS_FILE), encoding="utf-8")

    status = link_command("shape", place_dir, run_dir, *SHAPE)

    reached = json.loads((net.homes["b1"] / "watched").read_text(encoding="utf-8"))
    assert (reached["shape"]["mbit_s"], reached["unsure"]) == (100, ["head", "body-1", "tail"])
    assert (status, recorded(run_dir)) == (0, ({"mbit_s": 100, "delay_ms": 7.5, "queue_packets": 10000}, []))
    for name in NAMES:
        peers = [peer for peer in NAMES if peer != name]
        root, queues, filters = held(net.homes[name])
        assert (root, queues) == ("prio 1e00:", {f"1e00:2 {QUEUE}", f"1e00:3 {QUEUE}"})
        assert filters == set().union(
            *(
                matched(f"1e00:{band}", address, port[peer], port[name])
                for band, peer in enumerate(peers, start=2)
                for address in (PUBLIC[peer], INNER[peer])
            )
        )


@pytest.mark.model
@pytest.mark.assertion("LINKS-3")
def test_a_box_that_refuses_the_shape_leaves_the_whole_ring_unshaped(session, capsys):
    """`shape` on a ring whose body's kernel refuses netem: exit 1, no box holding a queue or a filter, the record
    holding no shape and no box unsure, and one line naming the body with tc's own words. A command that left the
    other two boxes shaped would serve the next part on a ring whose links into the body are delayed one way."""
    net, place_dir, run_dir = session
    apart(run_dir)
    (net.homes["b2"] / "no-netem").touch()

    status = link_command("shape", place_dir, run_dir, *SHAPE)

    assert (status, recorded(run_dir)) == (1, (None, []))
    assert [held(net.homes[name]) for name in NAMES] == [("mq 0:", set(), set())] * 3
    said = [line for line in capsys.readouterr().out.splitlines() if "the body-1 took no shape" in line]
    assert len(said) == 1
    assert "Specified qdisc kind is unknown" in said[0]


@pytest.mark.model
@pytest.mark.assertion("LINKS-3")
def test_unshape_takes_the_shape_off_every_box(session):
    """`unshape` after `shape`: exit 0, every box back at its default root with no queue and no filter, and the
    record holding no shape and no box unsure. An unshape that cleared the record alone would let the next part run
    as if on the network's own links while every box still delays them."""
    net, place_dir, run_dir = session
    apart(run_dir)
    assert link_command("shape", place_dir, run_dir, *SHAPE) == 0

    status = link_command("unshape", place_dir, run_dir)

    assert (status, recorded(run_dir)) == (0, (None, []))
    assert [held(net.homes[name]) for name in NAMES] == [("mq 0:", set(), set())] * 3


@pytest.mark.model
@pytest.mark.assertion("LINKS-3")
def test_shape_is_refused_before_any_box_when_two_boxes_share_an_address(session, capsys):
    """`shape` on the fake boxes' own plan, whose three stages share 127.0.0.1: exit 2, one line naming the address,
    no record written and no box's tc called. A command that went on would give one address's band every link of
    the boxes behind it, so their links would share one rate."""
    net, place_dir, run_dir = session

    status = link_command("shape", place_dir, run_dir, *SHAPE)

    assert (status, (run_dir / LINKS_FILE).exists()) == (2, False)
    assert [(net.homes[name] / "tc").exists() for name in NAMES] == [False] * 3
    assert "share 127.0.0.1" in capsys.readouterr().out


@pytest.mark.model
@pytest.mark.assertion("LINKS-3")
def test_a_link_command_is_refused_while_another_command_holds_the_session(session):
    """`shape` while the session's folder is held, as a running part holds it: exit 2, no record written and no
    box's tc called. A shape that landed while a part served would change the links under a measurement in
    flight."""
    net, place_dir, run_dir = session
    apart(run_dir)

    with provision.held(run_dir, command="a part"):
        status = link_command("shape", place_dir, run_dir, *SHAPE)

    assert (status, (run_dir / LINKS_FILE).exists()) == (2, False)
    assert [(net.homes[name] / "tc").exists() for name in NAMES] == [False] * 3


@pytest.mark.model
@pytest.mark.assertion("LINKS-3")
@pytest.mark.parametrize("command", ["part", "links"], ids=["a-part", "a-measure"])
def test_no_part_or_measure_runs_while_a_box_is_not_shown_to_hold_the_records_shape(session, tmp_path, command):
    """A session whose record of its links names the body unsure, as a shape that stopped midway leaves it: a part
    and `links` are each refused, exit 2, with no gate record more and no measure's record. A part that ran would
    time its rates on a ring shaped on some boxes and not on others, under a record that says one shape."""
    _, place_dir, run_dir = session
    write_links(run_dir, Links(utc="2026-12-05T00:00:00+00:00", shape=ASKED, unsure=["body-1"]))
    workload = tmp_path / "workload.jsonl"
    workload.write_text('{"id": "r1"}\n', encoding="utf-8")
    before = len(list((place_dir / "gates").glob("*.json")))
    words = ("--name", "x1", "--workload", str(workload)) if command == "part" else ()

    status = link_command(command, place_dir, run_dir, *words)

    assert (status, len(list((place_dir / "gates").glob("*.json"))) - before) == (2, 0)
    assert not (run_dir / "parts").exists()
    assert not (run_dir / LINKS_DIR).exists()


@pytest.mark.model
@pytest.mark.assertion("LINKS-3")
def test_a_part_sent_under_a_shape_keeps_the_sessions_record_of_it(session, tmp_path):
    """A part that exits 0 on a session whose record holds a shape on every box: the part's folder holds the record,
    byte for byte, and the gate it was sent behind names the shape, so the label its record and the tail's bench
    give it is a working check that says so. A part that kept none would leave its rates with nothing to say whether
    its links ran at the network's own rate or at a shape's, and one labelled from the gate alone, whose probes the
    shape leaves alone, could pass as a validation of an emulated ring."""
    _, place_dir, run_dir = session
    write_links(run_dir, Links(utc="2026-12-05T00:00:00+00:00", shape=ASKED))
    workload = tmp_path / "workload.jsonl"
    workload.write_text('{"id": "r1"}\n', encoding="utf-8")
    part = Part(name="x1", script="exit 0\n", inputs={"workload.jsonl": workload})

    status = ring_session.ran(place_dir, run_dir, part, vastai=None, connects=1)

    assert status == 0
    assert (run_dir / "parts" / "x1" / LINKS_FILE).read_bytes() == (run_dir / LINKS_FILE).read_bytes()
    recorded = part_rings.gate_label(run_dir / "parts" / "x1")
    served = labelled(read_plan(run_dir / "plan.json"), run_dir / "parts" / "x1" / HOPS)
    for label, reasons, _ in (recorded, served):
        assert label is metrics.Label.WORKING_CHECK
        assert any(ASKED.words in reason for reason in reasons)


MEASURE = ("--connects", "1", "--iperf-s", "1", "--omit-s", "0")


RATES = [(1, 800.0), (4, 3200.0)]


@pytest.mark.model
@pytest.mark.assertion("LINKS-4")
@pytest.mark.parametrize(
    ("shape", "words", "status", "runs", "named", "rated"),
    [
        (None, (), 0, [], 0, None),
        (None, ("--rates",), 0, RATES, 0, None),
        (ASKED, (), 1, RATES, 3, "over the shape's"),
        (FAST, (), 1, RATES, 3, "--omit-s"),
        (FAST, ("--omit-s", "2"), 1, RATES, 3, "under"),
    ],
    ids=[
        "with-no-shape-it-times-round-trips-and-runs-no-iperf3",
        "with-no-shape-it-runs-iperf3-only-when-asked",
        "under-a-shape-it-names-each-hop-outside-it",
        "a-ramp-the-omitted-seconds-dont-cover-is-named",
        "past-the-ramp-each-run-is-held-to-what-its-windows-carry",
    ],
)
def test_links_measures_every_hop_both_ways_on_the_ring_links_port(session, shape, words, status, runs, named, rated):
    """`links` on three fake boxes, whose loopback hops carry no delay and whose stand-in iperf3 reports 800 Mbit/s a
    stream: with no shape on, exit 0 and a record of all six directed hops, each with a round trip to the probe port
    and to the link's port, none judged, and no iperf3 run, the survey's tool on no box, unless `--rates` asks, when
    each hop holds its rate at one stream and at four; under a record of 100 Mbit/s and 7.5 ms, exit 1 and each hop
    named three times, for its round trip and for both rates over the shape's; under 4 Gbit/s and 7.5 ms, both rates
    are named for a slow start the measure's 0 s omitted can't cover, and with 2 s omitted for carrying under what
    their windows carry a 15 ms round trip. Each box's listener, in the ring's pass and in its
    reverse, and its iperf3 servers said they bound its ring link's port. A measure that timed the probe port alone,
    or the ring's direction alone, would pass a shape no box held, or one that left a hop's reverse unshaped; and one
    that ran iperf3 unasked on a ring with no shape on would send at the links' own rate, 1.2 TB over an 11-box ring
    of 23 Gbit/s links."""
    net, place_dir, run_dir = session
    if shape is not None:
        write_links(run_dir, Links(utc="2026-12-05T00:00:00+00:00", shape=shape))

    exited = link_command("links", place_dir, run_dir, *MEASURE, *words)

    (path,) = (run_dir / LINKS_DIR).glob("measure-*.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    hops = {(hop["src"], hop["dst"]): hop for hop in record["hops"]}
    assert (exited, record["passed"], set(hops)) == (status, status == 0, set(itertools.permutations(NAMES, 2)))
    for hop in hops.values():
        assert None not in (hop["unshaped_ms"], hop["median_ms"])
        assert [(run["streams"], run["received_mbit_s"]) for run in hop["bulk"]] == runs
        assert len(hop["problems"]) == named
        assert rated is None or sum(rated in line for line in hop["problems"]) == len(runs)
    logs = path.with_suffix("")
    for name in NAMES:
        ready = {"ready": net.link(name)[0]}
        passes = ("forward", "reverse")
        listened = [(logs / "link-port" / way / f"{name}-listen.log").read_text(encoding="utf-8") for way in passes]
        served = [log.read_text(encoding="utf-8") for log in (logs / "bulk").glob(f"*-{name}-iperf*-serve.log")]
        expected = [ready] * (len(passes) + 2 * len(runs))
        assert [json.loads(text.splitlines()[0]) for text in (*listened, *served)] == expected
        assert (net.homes[name] / "place-survey.py").exists() is bool(runs)
