"""The contracts of the messages a candidate box prints, on message text in the shape `placement.probe` prints it. A
box's output is untrusted, so every reader decodes it here first, and a message that breaks its contract is a named
refusal, never a measurement read with defaults.
"""

import pytest

from pluralis.cli.placement.messages import Connects, Lapped, PathMtu, Received, Routed, Sent, decode

CONNECTS = (
    '{"samples_ms": [1.5, 2.0], "failures": ["ECONNREFUSED"], "warmup_ms": [1.0], "warmup_failures": [], '
    '"requested": 3, "loadavg": [0.1, 0.2, 0.3]}'
)
RECEIVED = '{"logged": 30, "frames": 26, "read_ms_p50": 3.5, "read_ms_p95": 4.1, "mbit_s_p50": 450.8}'
SENT = '{"connected": true, "frames": 30, "send_ms_p50": 0.12, "send_ms_max": 0.4, "error": null}'
LAPPED = '{"laps": 2, "lap_ms": [28.4, 27.9]}'
ROUTED = '{"target": "192.0.2.1", "source": "10.0.0.2", "routes": [], "error": null}'
EVERY = "0.0.0.0"  # noqa: S104  # why: the address the refusal is about


@pytest.mark.unit
@pytest.mark.assertion("PLACE-14")
def test_a_whole_message_decodes_into_its_contract():
    """A message that keeps its contract decodes, with the box's banner lines before it: a reader that refused every
    message would leave every edge unmeasured."""
    assert decode(0, "Welcome to vast.ai\n" + CONNECTS, Connects) == Connects(
        samples_ms=[1.5, 2.0],
        failures=["ECONNREFUSED"],
        warmup_ms=[1.0],
        warmup_failures=[],
        requested=3,
        loadavg=[0.1, 0.2, 0.3],
    )


@pytest.mark.unit
@pytest.mark.assertion("PLACE-14")
@pytest.mark.parametrize(
    ("exit_status", "output", "kind", "refusal"),
    [
        pytest.param(124, '{"samples_ms": [1]}', Connects, "exited 124", id="nonzero-exit-with-part-of-a-message"),
        pytest.param(0, '{"samples_ms": [1]}', Connects, "missing required field", id="fields-missing"),
        pytest.param(
            0,
            CONNECTS.replace('"requested": 3', '"requested": 50'),
            Connects,
            "for 50 connects",
            id="samples-and-failures-short-of-the-connects",
        ),
        pytest.param(0, CONNECTS.replace("1.5", "-1.5"), Connects, ">= 0.0", id="negative-round-trip"),
        pytest.param(0, CONNECTS.replace("1.5", "NaN"), Connects, "malformed", id="not-a-number"),
        pytest.param(0, CONNECTS.replace("1.5", "1e999"), Connects, "out of range", id="infinite-round-trip"),
        pytest.param(
            0,
            CONNECTS.replace('"requested": 3', '"requested": "3"'),
            Connects,
            "Expected `int`",
            id="count-of-the-wrong-type",
        ),
        pytest.param(0, "Welcome to vast.ai", Connects, "no message", id="no-message-at-all"),
        pytest.param(
            0, RECEIVED.replace('"frames": 26', '"frames": 31'), Received, "kept of", id="more-frames-kept-than-logged"
        ),
        pytest.param(
            0,
            RECEIVED.replace('"read_ms_p50": 3.5', '"read_ms_p50": null'),
            Received,
            "summary",
            id="frames-kept-without-a-median",
        ),
        pytest.param(
            0,
            RECEIVED.replace('"read_ms_p95": 4.1', '"read_ms_p95": 2.0'),
            Received,
            "under the median",
            id="p95-under-the-median",
        ),
        pytest.param(
            0,
            SENT.replace('"frames": 30', '"frames": 0'),
            Sent,
            "connected sender",
            id="connected-sender-that-sent-nothing",
        ),
        pytest.param(
            0,
            LAPPED.replace('"laps": 2', '"laps": 3'),
            Lapped,
            "lap times for 3 laps",
            id="lap-count-without-its-times",
        ),
        pytest.param(0, LAPPED.replace("27.9", "-27.9"), Lapped, ">= 0.0", id="negative-lap"),
        pytest.param(0, ROUTED.replace("10.0.0.2", EVERY), Routed, EVERY, id="routed-from-every-address"),
        pytest.param(0, ROUTED.replace("10.0.0.2", "a-box"), Routed, "a-box", id="routed-from-no-address"),
        pytest.param(0, '{"passed": [], "failed": []}', PathMtu, "tried no size", id="path-mtu-sweep-of-no-size"),
        pytest.param(
            0, '{"passed": [1200], "failed": [9000]}', PathMtu, "not one byte apart", id="path-mtu-sweep-left-open"
        ),
    ],
)
def test_a_box_message_is_refused_by_name_unless_its_contract_holds(exit_status, output, kind, refusal):
    """A command that exited nonzero, a message missing a field, holding a value of another type, a negative or
    non-finite measurement, or counts that do not add up (samples and failures short of the connects asked, more
    frames kept than logged, a lap count without its times, a path MTU sweep that tried no size or stopped before its
    bisection closed), or a route whose source is the unspecified address or no address, is refused, naming why. Read
    with defaults instead, a gate probe that exited 124 after printing one sample passed its hop as healthy, a burst
    missing its counters read as zero frames, a survey would report a pair's path as echoing nothing at 0 B or at a
    size it never narrowed, and a box would bind its QUIC endpoint on every address or none."""
    outcome = decode(exit_status, output, kind)

    assert isinstance(outcome, str)
    assert refusal in outcome
