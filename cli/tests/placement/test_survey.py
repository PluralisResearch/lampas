"""Ring placement's survey (`place survey`): its rotations, its refusal before a ring is chosen, the box's
count of a datagram capture, and the light and ring surveys on stand-in boxes, whose ping and iperf3 answer as the
real programs do and whose datagrams cross real UDP sockets on this machine.
"""

import json
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pluralis.cli.placement import command, records, survey, survey_box, survey_records
from pluralis.cli.placement.messages import DatagramsReceived, PathMtu, decode

# why: the surveys run the box's survey tool on the stand-in boxes, so coverage measures the boxes' processes too
pytestmark = pytest.mark.usefixtures("measured_boxes")

LOCAL = "127.0.0.1"
# why: a three-box ring, each of whose boxes a survey test fails at once, and the teammate's box the stand-in vast
# lists beside the run's, which no release of the run's touches
RING3 = ("b1", "b2", "b3")
TEAMMATE = 5555


@pytest.mark.unit
@pytest.mark.assertion("PLACE-35")
@given(st.lists(st.text("abcdefgh", min_size=1, max_size=3), min_size=2, max_size=8, unique=True))
def test_each_rotation_has_one_sender_and_one_receiver_a_box_and_every_pair_comes_once(names):
    """Over any two to eight boxes, every rotation of the light survey's shifts and of a ring's shifts names each box
    once as a sender and once as a receiver at most, and the rotations hold each ordered pair, or each ring hop in its
    direction and back, exactly once. A box sending to two peers at once would split its link between them and halve
    each measure; a pair measured twice or never would skew or empty its record."""
    every = survey.rotations(names, range(1, len(names)))
    ring = survey.rotations(names, (1, len(names) - 1))
    forward = {(name, names[(index + 1) % len(names)]) for index, name in enumerate(names)}

    for rotation in [*every, *ring]:
        assert len({src for src, _ in rotation}) == len({dst for _, dst in rotation}) == len(rotation)
    assert sorted(pair for rotation in every for pair in rotation) == sorted(
        (a, b) for a in names for b in names if a != b
    )
    assert sorted(pair for rotation in ring for pair in rotation) == sorted(forward | {(b, a) for a, b in forward})


@pytest.mark.model
@pytest.mark.assertion("PLACE-35")
def test_a_ring_survey_before_the_choice_is_refused_and_reaches_no_box(fake_net, tmp_path, capsys):
    """A placement of b1 and b2 whose choice.json is gone: `survey --ring` exits 2 naming the missing choice, copies
    nothing to either box and writes no log or record. A survey that went on without the choice would measure hops no
    ring holds, and one that reached the boxes first would spend their time on a refused step."""
    net = fake_net(["b1", "b2"])
    place_dir = net.placed(tmp_path / "vast", ring=("b1", "b2"))
    (place_dir / records.CHOICE).unlink()

    status = command.main(["survey", "--run-dir", str(place_dir), "--ring"])

    assert status == 2
    assert "no choice.json: the step that writes it has not run here" in capsys.readouterr().out
    assert [home / survey.TOOL for home in net.homes.values() if (home / survey.TOOL).exists()] == []
    assert not (place_dir / "logs").exists()
    assert not (place_dir / survey_records.SURVEYS).exists()


END = survey_box.SEQUENCE.pack(survey_box.END_SEQUENCE)


def _datagram(sequence: int) -> bytes:
    return survey_box.SEQUENCE.pack(sequence) + bytes(16)


@pytest.mark.model
@pytest.mark.assertion("PLACE-35")
@pytest.mark.parametrize(
    ("shape", "capture", "counts"),
    [
        pytest.param(
            (2, 3),
            [*map(_datagram, (0, 1, 3, 2, 2, 5, 6)), bytes(4), END],
            (6, 5, 1, 1, 1, 2),
            id="loss-reordering-duplicates-and-strays",
        ),
        pytest.param(
            (1, 3), [_datagram(0), _datagram(1), END, _datagram(2), END, END], (3, 3, 0, 1, 0, 0), id="behind-end"
        ),
    ],
)
def test_the_receiver_counts_datagrams_lost_reordered_and_duplicated_by_their_sequence(
    unused_port, shape, capture, counts
):
    """The box's receiver takes a capture over a real UDP socket, its counts (expected, received, lossy rounds,
    reordered, duplicates, strays) worked out by hand. Two rounds of three, sequences 0, 1, 3, 2, 2 and 5, then 6, past
    the rounds, a 4-byte datagram and the sender's END: 5 of 6 received, 4 lost, so the second round lossy, 2
    reordered (it came after 3), 2 duplicated and 2 strays. One round of three, 0 and 1, the first END, then 2 and the
    END's two other copies, as a path that reorders the last datagram behind the END delivers them: all 3 received and
    2 reordered, since the sender sent END after it. A tally that took a duplicate as fresh would hide a loss, one that
    missed reordering would pass a path that reorders, which the transport pays for in recovery, and a receiver that
    stopped at the first END would count a loss the path never made."""
    port = unused_port()
    rounds, datagrams = shape
    command = [sys.executable, survey_box.__file__, "udp-recv", "--port", str(port), "--peer", LOCAL]
    command += ["--rounds", str(rounds), "--datagrams", str(datagrams), "--seconds", "10"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as receiver:
        assert receiver.stdout is not None
        ready = receiver.stdout.readline()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            for payload in capture:
                sender.sendto(payload, (LOCAL, port))
        output, _ = receiver.communicate(timeout=10)

    tally = decode(receiver.returncode, output, DatagramsReceived)

    assert json.loads(ready) == {"ready": port}
    assert isinstance(tally, DatagramsReceived)
    measured = (tally.expected, tally.received, tally.lossy_rounds, tally.reordered, tally.duplicates, tally.strays)
    assert measured == counts


@pytest.mark.unit
@pytest.mark.assertion("PLACE-35")
@pytest.mark.parametrize(
    ("line", "refusal"),
    [
        pytest.param(
            '{"passed": [], "failed": [0]}', "not from the 1200 to 9000 B asked", id="from-under-the-low-size"
        ),
        pytest.param(
            '{"passed": [1200, 9100], "failed": []}', "not from the 1200 to 9000 B asked", id="over-the-high"
        ),
        pytest.param('{"passed": [1200, 4000], "failed": []}', "under the 9000 B asked", id="short-of-the-high-size"),
    ],
)
def test_a_path_mtu_sweep_is_refused_unless_it_tried_the_sizes_asked(line, refusal):
    """A sweep from 1,200 to 9,000 B starts at 1,200 and, with no size failed, ends at 9,000, as the box's bisection
    tries them. One that names a size under the low one (a 0 B the operator's line would print as the smallest tried),
    one above the high one, or one that stopped short with nothing failed is refused, never read as a path MTU."""
    outcome = decode(0, line, PathMtu, survey.sweep_asked(1200, 9000))

    assert isinstance(outcome, str)
    assert refusal in outcome


def _survey(place_dir: Path, mode: str) -> dict[str, object]:
    """The survey record of `mode` the step just wrote, as JSON."""
    (path,) = (place_dir / survey_records.SURVEYS).glob(f"*-{mode}.json")
    return json.loads(path.read_text())


def _pinned(record: dict[str, Any]) -> set[str]:
    """The boxes a survey record keeps a refusal against: the end each refused ring run is pinned on, and the source
    of each light pair whose echoes were refused."""
    runs = [run for hop in record.get("hops", []) for run in (*hop["iperf"], *hop["datagrams"])]
    pairs = record.get("pairs", [])
    return {run["on"] for run in runs if run["refused"] and run["on"]} | {p["src"] for p in pairs if p["refused"]}


@pytest.mark.model
@pytest.mark.assertion("PLACE-35")
def test_a_light_survey_records_each_pairs_echoes_and_path_mtu(fake_net, tmp_path):
    """b1 and b2, four echoes a pair and the path MTU swept from 1,400 to 1,520 B. From b1, whose ping loses echo 2,
    answers echo 3 twice and has a 1,460 B path: 1 of 4 lost, 1 duplicate, round trips 1.1, 1.3 and 1.4 ms with a
    median of 1.3, and a path MTU of 1,460 B. From b2, with no loss and a 1,500 B path: none lost, a median of 1.3 ms
    (the nearest rank of 1.1 to 1.4) and 1,500 B. A survey that counted a duplicate as a reply would hide a loss, and a
    sweep that stopped short would understate the datagrams a path carries."""
    net = fake_net(["b1", "b2"])
    place_dir = net.placed(tmp_path / "vast", ring=("b1", "b2"))
    (net.homes["b1"] / "ping.json").write_text(json.dumps({"lost": [2], "duplicated": [3], "mtu": 1460}))
    argv = ["survey", "--run-dir", str(place_dir), "--light", "--echoes", "4", "--echo-interval-s", "0.01"]

    status = command.main([*argv, "--mtu-low", "1400", "--mtu-high", "1520"])
    record = _survey(place_dir, "light")

    assert (status, record["problems"], record["prepared"]) == (0, [], {"b1": None, "b2": None})
    assert [
        (p["src"], p["dst"], p["lost"], p["echoes"]["duplicates"], p["rtt"]["p50"], p["mtu_bytes"])
        for p in record["pairs"]
    ] == [("b1", "b2", 1, 1, 1.3, 1460), ("b2", "b1", 0, 0, 1.3, 1500)]


@pytest.mark.model
@pytest.mark.assertion("PLACE-35")
def test_a_ring_survey_records_each_hops_iperf3_rates_and_datagram_counts(fake_net, tmp_path):
    """The ring b1 and b2, a 3,000 B frame (3 datagrams of 1,200 B a round), 3 rounds a rate. iperf3 from b1 gives 500
    Mbit/s a stream and from b2 800, so b1->b2 reads 500 at one stream and 2,000 at four, and its datagrams run at the
    266 Mbit/s floor and at 0.8 of 500, 400; b2->b1 reads 800 and 3,200, and runs at 266 and 640. Each run takes all 9
    datagrams over loopback. A survey that paced its second rate off the wrong hop's iperf3 would measure loss at a
    rate the hop never carries."""
    net = fake_net(["b1", "b2"])
    place_dir = net.placed(tmp_path / "vast", ring=("b1", "b2"))
    (net.homes["b1"] / "iperf.json").write_text(json.dumps({"mbit_s": 500}))
    argv = ["survey", "--run-dir", str(place_dir), "--ring", "--iperf-s", "1", "--omit-s", "0"]

    status = command.main([*argv, "--frame-bytes", "3000", "--rounds", "3", "--period-s", "0.01"])
    record = _survey(place_dir, "ring")

    assert (status, record["problems"], record["datagrams"]) == (0, [], 3)
    assert [
        (h["src"], h["dst"], [(r["streams"], r["bulk"]["received_mbit_s"]) for r in h["iperf"]])
        for h in record["hops"]
    ] == [("b1", "b2", [(1, 500.0), (4, 2000.0)]), ("b2", "b1", [(1, 800.0), (4, 3200.0)])]
    assert [
        [(r["mbit_s"], r["lost"], r["receiver"]["received"], r["sender"]["sent"]) for r in h["datagrams"]]
        for h in record["hops"]
    ] == [[(266.0, 0, 9, 9), (400.0, 0, 9, 9)], [(266.0, 0, 9, 9), (640.0, 0, 9, 9)]]


# why: each survey's options, its measures cut short so a run takes a few seconds
SURVEYS = {
    "light": ["--light", "--echoes", "4", "--echo-interval-s", "0.01", "--mtu-low", "1400", "--mtu-high", "1520"],
    "ring": ["--ring", "--iperf-s", "1", "--omit-s", "0", "--rounds", "3", "--period-s", "0.01"],
}


@pytest.mark.model
@pytest.mark.assertion("PLACE-52")
@pytest.mark.parametrize(
    ("boxes", "ring", "mode", "faults", "expected"),
    [
        pytest.param(
            RING3,
            RING3,
            "ring",
            (("b2", "lost", "iperf-serve 1"),),
            (1, [TEAMMATE, 7001, 7003], {"b2"}),
            id="a-server-preempted-mid-run",
        ),
        pytest.param(
            RING3,
            RING3,
            "ring",
            (("b2", "lost", "--streams 1"),),
            (1, [TEAMMATE, 7001, 7003], {"b2"}),
            id="a-client-preempted-mid-run",
        ),
        pytest.param(
            RING3,
            RING3,
            "ring",
            (("b2", "lost", "udp-send 1"),),
            (1, [TEAMMATE, 7001, 7003], {"b2"}),
            id="a-datagram-sender-preempted-mid-run",
        ),
        pytest.param(
            RING3,
            RING3,
            "ring",
            (("b1", "lost", "--streams 1"), ("b2", "lost", "iperf-serve 1")),
            (1, [TEAMMATE, 7001, 7002, 7003], set()),
            id="both-ends-of-a-hop-preempted",
        ),
        pytest.param(
            RING3,
            RING3,
            "ring",
            (("b2", "drop", "iperf-serve 1"),),
            (1, [TEAMMATE, 7001, 7002, 7003], {"b2"}),
            id="a-server-this-machine-loses",
        ),
        pytest.param(
            RING3,
            RING3,
            "ring",
            (("b2", "fails", "iperf-serve 1"),),
            (1, [TEAMMATE, 7001, 7003], {"b2"}),
            id="a-server-that-fails-to-start",
        ),
        pytest.param(
            RING3,
            RING3,
            "ring",
            (("b1", "unheard", "--streams 1"), ("b2", "lost", "iperf-serve 1")),
            (1, [TEAMMATE, 7001, 7002, 7003], {"b1"}),
            id="a-client-this-machine-loses-and-its-server-preempted",
        ),
        pytest.param(
            RING3,
            RING3,
            "ring",
            tuple((name, "drop", "iperf-serve 1") for name in RING3),
            (1, [TEAMMATE, 7001, 7002, 7003], set(RING3)),
            id="every-server-this-machine-loses",
        ),
        pytest.param(
            (*RING3, "b4"),
            ("b1", "b2"),
            "light",
            (("b4", "drop", f"{survey.TOOL} 3"),),
            (1, [TEAMMATE, 7001, 7002, 7003, 7004], {"b4"}),
            id="a-tool-copy-lost-here-for-a-moment",
        ),
        pytest.param(
            (*RING3, "b4"),
            ("b1", "b2"),
            "light",
            (("b3", "lost", "apt-get 1"),),
            (0, [TEAMMATE, 7001, 7002, 7004], {"b3"}),
            id="an-install-preempted-mid-run",
        ),
        pytest.param(
            (*RING3, "b4"),
            ("b1", "b2"),
            "light",
            (("b3", "lost", "echoes 1"),),
            (0, [TEAMMATE, 7001, 7002, 7004], {"b3"}),
            id="an-echo-preempted-mid-run",
        ),
        pytest.param(
            (*RING3, "b4"),
            ("b1", "b2"),
            "light",
            (("b3", "drop", "echoes 1"),),
            (1, [TEAMMATE, 7001, 7002, 7003, 7004], {"b3"}),
            id="an-echo-lost-here-for-a-moment",
        ),
        pytest.param(
            RING3,
            RING3,
            "light",
            (("b2", "lost", "echoes 1"),),
            (1, [TEAMMATE, 7001, 7003], {"b2"}),
            id="an-echo-preempted-leaving-no-ring",
        ),
        pytest.param(
            RING3,
            RING3,
            "light",
            tuple((name, "lost", "echoes 1") for name in RING3),
            (1, [TEAMMATE, 7001, 7002, 7003], set(RING3)),
            id="every-echo-this-machine-loses",
        ),
    ],
)
def test_a_survey_releases_a_box_whose_end_closed_its_session_and_keeps_one_that_got_no_answer(
    fake_net, tmp_path, boxes, ring, mode, faults, expected
):
    """b1 to b3, and b4 beside them for a light survey that seats b1 and b2; each refusal stays in the survey's record
    against the box it is pinned on. When b2's end closes the session of its iperf3 server, its iperf3 client or its
    datagram sender once it has run, as a box preempted mid-test does, the ring survey releases b2, keeps the peer that
    answered, and exits 1 for choose to seat the ring again. When b2's first server call exits 1 before its server
    comes up, as a server that can't bind its port does, the survey releases b2 too, not b1, whose client never ran,
    and exits 1. When both ends of b1->b2 close their sessions, it pins neither, as a path failing between two boxes
    fails both ends alike, and exits 1. When b2's first server call alone gets no answer, so its server never comes up,
    it pins that on b2, not on b1, whose client never ran; when b1's first iperf3 client call gets no answer once it
    has run and b2's server session closes, it pins that on b1, whose call alone got no answer; each time it keeps
    every box and exits 1. When b3's end closes its install's session or its first echoes', the light survey releases
    b3 and passes, b1, b2 and b4 seating the ring, and when b2's closes its first echoes' in a light survey of a ring
    of three, it releases b2 and exits 1, b1 and b3 seating no ring. When the copy of the survey tool to b4 fails each
    of its three tries, or b3's first echoes call gets no answer, as a link lost here for a few seconds fails them, it
    keeps the box, which it tries nothing again on, and exits 1. When every box's first server call gets no answer, as
    this machine's connection dropping fails them, or every box's first echoes session closes at once, which the survey
    can't tell from a fault of this machine's, it keeps every box and exits 1. A survey that pinned one end's failure
    on its peer destroyed a healthy box; one that pinned on no box a server that failed before it came up kept a box
    whose server can't start; one that destroyed a box over a call lost here destroyed a healthy box for a moment's
    drop; one that destroyed every box once this machine lost its connection ended a healthy pool; one that passed once
    its release left no ring sent choose to seat a ring the boxes can't hold."""
    net = fake_net(list(boxes))
    place_dir = net.placed(tmp_path / "vast", ring=ring)
    for name, fault, words in faults:
        (net.homes[name] / fault).write_text(words)

    status = survey.survey_step(
        command.parse_arguments(["survey", "--run-dir", str(place_dir), *SURVEYS[mode]]), pause_s=0
    )

    assert (status, net.listed(tmp_path / "vast"), _pinned(_survey(place_dir, mode))) == expected
