"""The probe ring's verdict from its records and how each probe's run ended (PROBE-4): the records as the probe writes
them (`probe_records/`, a real probe ring's on loopback) or built line by line from the kinds `records.rs` writes, and
the outcomes the launcher sees.
"""

from collections.abc import Callable
from pathlib import Path

import msgspec
import pytest

from pluralis.cli.probe_verdict import (
    Closed,
    Count,
    Counts,
    Direction,
    Line,
    Link,
    Outcome,
    ProbeFault,
    Refused,
    Stalled,
    StartCheck,
    Summary,
    Unfinished,
    Unopened,
    read_record,
    verdict,
)

NAMES = ("b1", "b2", "b3")
RECORDS = Path(__file__).parent / "probe_records"
HEAD = (RECORDS / "clean" / "head.jsonl").read_bytes()
# why: one closed line per close the probe writes, which PROBE-3's Rust test holds to the probe's own lines
CLOSED = (RECORDS / "closed.jsonl").read_bytes()
# why: a real ring's records whose body's go file named the head at 127.0.0.2 while the head dialled from 127.0.0.1
REFUSED_RING = [read_record(RECORDS / "path-refused" / f"{role}.jsonl") for role in ("head", "body", "tail")]
UNREAD = "[Errno 2] No such file or directory"
UNSENT = Unfinished(reason="never got its go file (its write exited 255)", unsent=True, stopped=True)
UNSEEN = Unfinished(reason="ran past its wait", stopped=True)


def counts(decode: int, prefill: int) -> Counts:
    """Counts of `decode` and `prefill` frames, 1,000 B each."""
    return Counts(
        decode=Count(frames=decode, bytes=decode * 1000), prefill=Count(frames=prefill, bytes=prefill * 1000)
    )


def summary(
    *, sent: tuple[int, int] = (10, 10), received: tuple[int, int] = (10, 10), broken: int = 0, clean: bool = True
) -> Summary:
    """A body's summary that sent and received the decode and prefill frames given, beside `broken` broken ones."""
    return Summary(
        at_ms=9000,
        role="body",
        rounds=0,
        sent=counts(*sent),
        received=counts(*received),
        receiving_us=None,
        broken=broken,
        ended=True,
        round_trip_ms=None,
        clean=clean,
    )


def unopened(direction: Direction) -> Unopened:
    """The line of a link in `direction` that never opened in the probe's 30 s."""
    return Unopened(at_ms=30_000, direction=direction, peer="0b@192.0.2.2:7000", reason="timed_out", detail="30 s")


FAILED = {
    direction: Closed(at_ms=4000, direction=direction, reason="io", cause="timed_out", orderly=False)
    for direction in ("outbound", "inbound")
}
PASSED_ON = {
    direction: Closed(at_ms=4000, direction=direction, reason="peer", cause="none", orderly=False)
    for direction in ("outbound", "inbound")
}


def refused(direction: Direction, remote: str) -> Refused:
    """The line of a link in `direction` whose start check saw `remote`, outside the peer's two manifest addresses."""
    check = StartCheck(
        direction=direction,
        reason="path_outside_manifest",
        local="198.51.100.1:7000",
        remote=remote,
        allowed="198.51.100.2,198.51.100.3",
    )
    return Refused(at_ms=60, by="start_check", peer="0b", check=check)


def start_check_line(**check: str) -> bytes:
    """An acceptor's refused line by start check as the probe writes it, its record holding the refused ring's own
    socket, address seen and set (127.0.0.1:46970, 127.0.0.1:58580 and 127.0.0.2) but for the fields in `check`."""
    record = {"local": "127.0.0.1:46970", "remote": "127.0.0.1:58580", "allowed": "127.0.0.2"} | check
    refusal = {"direction": "inbound", "reason": "path_outside_manifest"} | record
    line = {"at_ms": 79, "line": "refused", "by": "start_check", "peer": "0a", "check": refusal}
    return msgspec.json.encode(line) + b"\n"


CLEAN: list[list[Line] | str] = [[summary()], [summary()], [summary()]]
# why: b2's start check saw the head's loopback address, which no provider routes, in the refused ring's records
REFUSED_HOP = ProbeFault(
    sender="b1",
    receiver="b2",
    reason="path_outside_manifest",
    refusal="refused: b2 sees the link from b1 as coming from 127.0.0.1:58580, a private address, so b2's provider "
    "rewrites the source of incoming packets; place the ring without b2",
)
# why: a probe whose links opened and that got no frame for a round and its stall margin
STALL = Stalled(at_ms=10_063, direction="inbound", waited_ms=10_053)


@pytest.mark.unit
@pytest.mark.assertion("PROBE-4")
@pytest.mark.parametrize(
    ("records", "outcomes", "fault"),
    [
        pytest.param(CLEAN, (0, 0, 0), None, id="a-clean-ring-passes"),
        pytest.param(
            [[unopened("outbound")], [unopened("inbound")], [STALL]],
            (1, 1, 1),
            ProbeFault(sender="b1", receiver="b2", reason="never opened (timed_out)"),
            id="a-link-that-never-opened-outranks-the-stall-it-causes",
        ),
        pytest.param(
            REFUSED_RING,
            (1, 1, 1),
            REFUSED_HOP,
            id="a-refusal-by-the-acceptors-start-check-outranks-the-closes-it-causes",
        ),
        pytest.param(
            [[refused("outbound", "10.0.0.9:7000")], [unopened("inbound")], [STALL]],
            (1, 1, 1),
            ProbeFault(
                sender="b1",
                receiver="b2",
                reason="path_outside_manifest",
                refusal="refused: the link from b1 to b2 started on 10.0.0.9:7000, which the manifest doesn't name "
                "for b2 (198.51.100.2, 198.51.100.3); check that the two machines share no private network or VPN, "
                "then place the ring again",
            ),
            id="a-refusal-by-the-diallers-start-check-outranks-the-link-it-left-unopened",
        ),
        pytest.param(
            [[FAILED["outbound"]], [refused("inbound", "1.2.3.4:7000")], [PASSED_ON["inbound"]]],
            (1, 1, 1),
            ProbeFault(
                sender="b1",
                receiver="b2",
                reason="path_outside_manifest",
                refusal="refused: the link from b1 to b2 came from 1.2.3.4:7000, but the manifest names 198.51.100.2, "
                "198.51.100.3 for b1; give b1 one public address for traffic in and out, then place the ring again",
            ),
            id="a-refusal-of-a-public-address-by-the-acceptors-start-check",
        ),
        pytest.param(
            [
                [STALL, summary(sent=(11, 11), received=(10, 10), clean=False)],
                [STALL, summary(sent=(11, 11), received=(11, 11), clean=False)],
                [STALL, summary(sent=(10, 10), received=(10, 10), clean=False)],
            ],
            (1, 1, 1),
            ProbeFault(sender="b2", receiver="b3", reason="stalled after 10 rounds (no frame for 10053 ms)"),
            id="a-hop-that-carried-fewer-rounds-outranks-an-earlier-stall-it-caused",
        ),
        pytest.param(
            [[summary()], [summary(received=(10, 9), clean=False)], [summary()]],
            (0, 1, 0),
            ProbeFault(sender="b1", receiver="b2", reason="lost 1 of 10 prefill frames"),
            id="frames-lost-on-one-priority",
        ),
        pytest.param(
            [[summary()], [summary(received=(11, 10), clean=False)], [summary()]],
            (0, 1, 0),
            ProbeFault(sender="b1", receiver="b2", reason="carried 1 more decode frames than were sent"),
            id="frames-more-than-were-sent",
        ),
        pytest.param(
            [[summary()], [summary(received=(8, 10), broken=2, clean=False)], [summary()]],
            (0, 1, 0),
            ProbeFault(sender="b1", receiver="b2", reason="carried 2 broken frames"),
            id="broken-frames",
        ),
        pytest.param(
            [[PASSED_ON["outbound"], summary()], [summary()], [summary(received=(8, 10), broken=2, clean=False)]],
            (1, 0, 1),
            ProbeFault(sender="b2", receiver="b3", reason="carried 2 broken frames"),
            id="frames-outrank-an-earlier-hops-close-passed-on",
        ),
        pytest.param(
            [UNREAD, [summary()], [summary(received=(10, 9), clean=False)]],
            (1, 0, 1),
            ProbeFault(sender="b2", receiver="b3", reason="lost 1 of 10 prefill frames"),
            id="frames-outrank-an-earlier-record-that-cant-be-read",
        ),
        pytest.param(
            [[summary()], [summary(received=(10, 9), clean=False), FAILED["outbound"]], [FAILED["inbound"]]],
            (0, 1, 1),
            ProbeFault(sender="b2", receiver="b3", reason="closed after 10 rounds (timed_out)"),
            id="a-link-that-failed-outranks-an-earlier-hops-lost-frames",
        ),
        pytest.param(
            [[FAILED["outbound"]], UNREAD, [FAILED["inbound"]]],
            (1, 137, 1),
            ProbeFault(sender="b1", receiver="b2", reason="closed after 0 rounds (timed_out)"),
            id="a-link-that-failed-outranks-a-record-that-cant-be-read",
        ),
        pytest.param(
            [
                [summary(sent=(0, 7), received=(0, 7), clean=False), FAILED["outbound"]],
                [summary(sent=(0, 7), received=(0, 7), clean=False), FAILED["inbound"]],
                [summary(sent=(0, 7), received=(0, 7))],
            ],
            (1, 1, 0),
            ProbeFault(sender="b1", receiver="b2", reason="closed after 7 rounds (timed_out)"),
            id="a-prefill-only-load-counts-its-rounds-in-prefill-frames",
        ),
        pytest.param(
            [[PASSED_ON["outbound"]], UNREAD, [PASSED_ON["inbound"]]],
            (1, 1, 1),
            ProbeFault(sender="b2", reason=f"exited 1, and its record can't be read here ({UNREAD})", judged=False),
            id="a-record-that-cant-be-read-outranks-a-close-passed-on",
        ),
        pytest.param(
            [[unopened("outbound")], [], [unopened("inbound")]],
            (1, UNSENT, 1),
            ProbeFault(sender="b2", reason=UNSENT.reason, judged=False),
            id="a-go-file-that-never-went-outranks-the-links-it-left-unopened",
        ),
        pytest.param(
            [
                [summary()],
                [
                    Link(
                        at_ms=104,
                        direction="outbound",
                        peer="0c@192.0.2.3:7000",
                        local="192.0.2.2:7000",
                        remote="192.0.2.3:7000",
                    )
                ],
                [summary()],
            ],
            (0, 137, 0),
            ProbeFault(sender="b2", reason="exited 137 before its record's summary"),
            id="a-record-without-its-summary",
        ),
        pytest.param(
            [[summary()], [summary(clean=False)], [summary()]],
            (0, 1, 0),
            ProbeFault(sender="b2", reason="exited 1 with its part unclean after 10 rounds"),
            id="a-part-that-wasnt-clean-on-hops-that-carried-every-frame",
        ),
        pytest.param(
            CLEAN, (0, UNSEEN, 0), ProbeFault(sender="b2", reason=UNSEEN.reason, judged=False), id="an-end-never-seen"
        ),
    ],
)
def test_the_verdict_names_the_cause_before_what_it_caused(
    records: list[list[Line] | str], outcomes: tuple[Outcome, ...], fault: ProbeFault | None
):
    """The verdict on three probes' records and outcomes: a clean ring passes; a link its start check refused is named
    first, in the start check's own line: the acceptor's for a private address, from a real ring's records, before the
    dialler's `path_refused` close, the dialler's before the link it left unopened, and the acceptor's for a public
    address; a link that never opened is named before the stall its neighbour's open link recorded waiting for it, a
    hop that carried 10 rounds before an earlier hop's
    stall after 11 that it caused, frames lost, added or broken on one priority name the hop, after a link that failed
    and before a record that can't be read or a close passed on, each on an earlier hop, a link that failed is named
    before a record that can't be read, which is named unjudged before a close passed on that it may hold the cause of,
    a go file that never went is named unjudged before the unopened links it caused, a record without its summary names
    its probe, so does a part that wasn't clean on hops that carried every frame, an end the launcher never saw names
    its probe unjudged, and a link that failed under a load with no decode frame names the rounds its prefill frames
    carried. A verdict that named a hop by what another hop caused, summed the priorities, counted a prefill-only
    load's rounds in decode frames, or judged hops from records it never read would send the operator to drop boxes
    that served, or tell them a hop failed before its first round, and one that named a refused hop by the close it
    caused would hide the address the check saw."""
    assert verdict(NAMES, records, outcomes) == fault


@pytest.mark.unit
@pytest.mark.assertion("PROBE-4")
@pytest.mark.parametrize(
    ("data", "read"),
    [
        pytest.param(HEAD + HEAD.split(b"\n")[1][:40], HEAD.count(b"\n"), id="a-cut-last-line-is-dropped"),
        pytest.param(b"", "it holds no whole line", id="an-empty-record"),
        pytest.param(HEAD[:40], "it holds no whole line", id="a-record-of-one-cut-line"),
        pytest.param(b'{"at_ms":1,"line":"refused","by":"id","peer":"\xff"}\n', "invalid", id="invalid-utf-8"),
        pytest.param(
            b'{"at_ms":1,"line":"refused","by":"id","peer":"p","local":"0.0.0.0:7000"}\n',
            "unknown field",
            id="a-field-the-probe-never-writes",
        ),
        pytest.param(
            b'{"at_ms":1,"line":"closed","direction":"inbound","reason":"io","cause":"fell_over","orderly":false}\n',
            "Invalid enum value",
            id="a-value-the-probe-never-writes",
        ),
        pytest.param(CLOSED, 14, id="every-close-the-probe-writes"),
        pytest.param(
            b'{"at_ms":1,"line":"refused","by":"id","peer":"p","check":{"direction":"inbound",'
            b'"reason":"path_outside_manifest","local":"127.0.0.1:1","remote":"127.0.0.1:2","allowed":"127.0.0.2"}}\n',
            "a refusal by id with a start check's record",
            id="a-refusal-by-id-with-a-start-checks-record",
        ),
        pytest.param(
            start_check_line(
                local="[2001:db8::2]:7000", remote="[2001:db8::1]:50005", allowed="2001:db8::3,198.51.100.2"
            ),
            1,
            id="a-start-checks-record-of-ipv6-addresses",
        ),
        pytest.param(
            start_check_line(remote="relay:443"),
            "does not appear to be an IPv4 or IPv6 address",
            id="a-start-check-that-saw-an-address-without-an-ip",
        ),
        pytest.param(
            start_check_line(local="127.0.0.1:46970\n\x1b[2J"),
            "isn't a socket address",
            id="a-bound-address-with-a-newline-and-an-esc-after-its-port",
        ),
        pytest.param(
            start_check_line(remote="[fe80::1%\n\x1b[2J]:50005"),
            "names an IPv6 scope",
            id="an-address-seen-with-a-newline-and-an-esc-as-its-ipv6-scope",
        ),
        pytest.param(
            start_check_line(allowed="127.0.0.2,\n\x1b[2J"),
            "does not appear to be an IPv4 or IPv6 address",
            id="a-set-with-a-newline-and-an-esc-as-an-ip",
        ),
        pytest.param(
            b'{"at_ms":1,"line":"refused","by":"id","peer":"p","\\n\\u001b[2J":1}\n',
            r"unknown field `\n\x1b[2J`",
            id="a-field-named-with-a-newline-and-an-esc",
        ),
    ],
)
def test_a_record_is_read_whole_or_says_why_not(tmp_path: Path, data: bytes, read: int | str):
    """A record is read as its whole lines, a last line cut short dropped and a start check's record of IPv6 addresses
    among them; one with no whole line, a byte that isn't UTF-8, a field or value the probe never writes, a refusal by
    id with a start check's record, or a start check's record whose bound address, address seen or set isn't a socket
    address or IPs, a relay's address or a newline and an escape in each field among them, gives why, not a record,
    and every why is printable, the decoder's quote of a field's name written as its escapes; while every close the
    probe writes, one line per kind of close and per I/O cause the transport names, is a line it reads. A reader that
    raised on a box's bytes would leave the other boxes' records unread, one that took a field it doesn't know would
    judge a line it can't read, one that took a refusal without its record would word a line from nothing, one that
    took any text as an address or passed the decoder's words on raw would let a box forge a line or drive the
    operator's terminal, and one without a kind or cause the transport names, such as a watchdog's `path_left`,
    called that hop's record unreadable."""
    path = tmp_path / "probe.jsonl"
    path.write_bytes(data)

    found = read_record(path)

    match read:
        case int():
            assert isinstance(found, list)
            assert len(found) == read
        case str():
            assert isinstance(found, str)
            assert read in found
            assert found.isprintable()


LATE = ProbeFault(
    sender="b2",
    reason="got its go file up to 35.2 s after the writes began, past the probe's 10 s stall margin",
    judged=False,
)


@pytest.mark.unit
@pytest.mark.assertion("PROBE-4")
@pytest.mark.parametrize(
    ("records", "outcomes", "went_s", "fault"),
    [
        pytest.param([[STALL], [STALL], [STALL]], (1, 1, 1), 35.2, LATE, id="stalls-past-the-margin"),
        pytest.param(
            [[unopened("outbound")], [unopened("inbound")], [STALL]],
            (1, 1, 1),
            35.2,
            LATE,
            id="unopened-past-the-margin",
        ),
        pytest.param(
            [[unopened("outbound")], [unopened("inbound")], [STALL]],
            (1, 1, 1),
            6.5,
            ProbeFault(sender="b1", receiver="b2", reason="never opened (timed_out)"),
            id="unopened-inside-the-margin",
        ),
        pytest.param(CLEAN, (0, 0, 0), 35.2, None, id="a-clean-ring-past-the-margin"),
        pytest.param(REFUSED_RING, (1, 1, 1), 35.2, REFUSED_HOP, id="a-refusal-past-the-margin-stands"),
    ],
)
def test_a_go_file_that_went_past_the_stall_margin_leaves_every_fault_but_a_refusal_unjudged(
    records: list[list[Line] | str], outcomes: tuple[Outcome, ...], went_s: float, fault: ProbeFault | None
):
    """b1's and b3's go files went within half a second and b2's `went_s` after the writes began, as after a lost
    first write: past the probe's 10 s stall margin, a ring whose links stalled or never opened names b2 unjudged,
    since its neighbours may have stopped waiting for it before it dialled; inside the margin the hop is judged; a
    clean ring passes either way; and the refused ring's records still name the refused hop in its start check's line,
    since no wait makes a link's path. A verdict that judged those links would send the operator to drop two boxes for
    the launcher's own slow or lost call, and one that unjudged the refusal would hide the address its check saw and
    ask for a run that its pair refuses again."""
    assert verdict(NAMES, records, outcomes, {"b1": 0.4, "b2": went_s, "b3": 0.5}) == fault


HOP = ProbeFault(sender="b1", receiver="b2", reason="never opened (timed_out)")
UNJUDGED = ProbeFault(sender="b2", reason="ran past its wait", judged=False)


@pytest.mark.unit
@pytest.mark.assertion("PROBE-4")
@pytest.mark.parametrize(
    ("fault", "line_of", "line"),
    [
        pytest.param(
            HOP,
            ProbeFault.run_line,
            "failed: the probe ring's hop from b1 to b2 never opened (timed_out); the run stopped before its ring, so "
            "place it again without b1 or b2",
            id="a-run-on-a-hop",
        ),
        pytest.param(
            HOP,
            ProbeFault.part_line,
            "failed: the probe ring's hop from b1 to b2 never opened (timed_out); the session's boxes stay up, so run "
            "the prechecks on b1 and b2, or place the ring again without one of them",
            id="a-part-on-a-hop",
        ),
        pytest.param(
            UNJUDGED,
            ProbeFault.run_line,
            "failed: the probe ring's probe on b2 ran past its wait, so its hops aren't judged; the run stopped "
            "before its ring, so place it again",
            id="a-run-unjudged",
        ),
        pytest.param(
            UNJUDGED,
            ProbeFault.part_line,
            "failed: the probe ring's probe on b2 ran past its wait, so its hops aren't judged; the session's boxes "
            "stay up, so run the part again under a new name",
            id="a-part-unjudged",
        ),
        pytest.param(REFUSED_HOP, ProbeFault.run_line, REFUSED_HOP.refusal, id="a-run-on-a-refused-hop"),
        pytest.param(REFUSED_HOP, ProbeFault.part_line, REFUSED_HOP.refusal, id="a-part-on-a-refused-hop"),
    ],
)
def test_a_faults_line_says_what_to_do_and_blames_only_what_the_records_place(
    fault: ProbeFault, line_of: Callable[[ProbeFault], str], line: str
):
    """A judged fault's line names the boxes to drop or check; an unjudged one's says its hops aren't judged and asks
    for the run or the part again, naming no box to drop; a refused hop's is the start check's own at a run and at a
    part. A line that blamed a box the records can't place would send the operator to drop a box that served, and a
    refused hop's in other words than the stage's would split one cause across two searches."""
    assert line_of(fault) == line
