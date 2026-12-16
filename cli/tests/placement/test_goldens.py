"""The committed bytes of ring placement's persisted records and of the messages a candidate box prints, each decoded
by the contract a reader uses today, and each message's bytes printed by the probe's own code. A record outlives the
executable that wrote it (a release must still read the seed record an earlier version wrote to find what it rented),
and a box runs the probe it was given while the operator reads with whatever the repository holds, so a change to
either format shows here as a reviewed golden diff. Python reads both, so the goldens are Python's alone.
"""

import json
from pathlib import Path

import msgspec
import pytest

from pluralis.cli.placement import extensions, messages, probe, records, route
from pluralis.cli.placement.seed_records import Seed
from pluralis.cli.ring_serving import RunRecord

GOLDENS = Path(__file__).with_name("goldens")
RECORDS = [
    (records.SEED, Seed),
    ("seed-cloud.json", Seed),
    ("seed-gcp.json", Seed),
    (records.CHECK, records.Check),
    (records.PROBE, records.Probe),
    (records.BURST, records.Burst),
    (records.CHOICE, records.Choice),
    ("choice-body.json", records.Choice),
    ("choice-seats.json", records.Choice),
    ("choice-refused.json", records.Step),
    ("qualify.json", records.Qualify),
    ("gate.json", records.Gate),
    ("trace.json", records.Traced),
    (records.RELEASE, records.Released),
]
# why: a burst's 26 kept delivery times in ms, whose median (the 14th) is 2.454 and p95 (the 25th) 2.794, after the
# warm-up's frames; 30 send times in ms, whose median (the 16th) is 0.125 and longest 0.4
KEPT = [2.4] * 13 + [2.454] + [2.5] * 10 + [2.794, 3.0]
SEND_MS = [0.1] * 15 + [0.125] + [0.2] * 13 + [0.4]
TRACE = "fl=1\nip=192.31.196.1\nloc=XX\ncolo=YUL\nwarp=off\n"
# why: traceroute -n's text for a route through a private gateway, a silent TTL, two routers of one TTL and an
# annotated answer from the target
ROUTE = (
    "traceroute to 192.52.193.1 (192.52.193.1), 30 hops max, 60 byte packets\n"
    " 1  10.0.0.1  0.412 ms  0.388 ms  0.371 ms\n"
    " 2  * * *\n"
    " 3  198.51.100.1  1.204 ms 198.51.100.2  1.311 ms  1.198 ms\n"
    " 4  192.52.193.1  3.402 ms !X  3.388 ms  3.391 ms\n"
)
# why: traceroute -n -I's text as a box on T-Mobile's network in Prague printed it toward a box on CD-Telematika's,
# whose address the golden's target stands in for: an answer beside a star in one TTL, a silent TTL, NIX.CZ's router
# and CD-Telematika's, on a route whose UDP trace drew no answer between T-Mobile's router and the destination
ICMP_ROUTE = (
    "traceroute to 192.52.193.1 (192.52.193.1), 30 hops max, 60 byte packets\n"
    " 1  172.17.0.1  0.046 ms *  0.010 ms\n"
    " 2  * 192.168.2.1  0.115 ms  0.124 ms\n"
    " 3  62.141.5.8  1.347 ms  1.341 ms  1.334 ms\n"
    " 4  * * *\n"
    " 5  91.210.16.100  1.562 ms  1.555 ms  1.547 ms\n"
    " 6  81.19.33.29  1.534 ms * *\n"
    " 7  192.52.193.1  1.506 ms * *\n"
)
LOAD = (0.21, 0.3, 0.25)
MESSAGES = [
    ("ready", messages.Ready, probe.ready(40001)),
    ("connects", messages.Connects, probe.connects(([10.2], []), ([9.7, 9.8], ["ECONNREFUSED"]), 3, LOAD)),
    ("listened", messages.Listened, probe.listened(183)),
    ("ended", messages.Ended, probe.ended(stopped=True)),
    ("received", messages.Received, probe.received([5.0] * probe.WARMUP_FRAMES + KEPT, 197_200)),
    ("received-nothing-kept", messages.Received, probe.received([], 197_200)),
    ("sent", messages.Sent, probe.sent(SEND_MS)),
    ("sent-never-connected", messages.Sent, probe.sent([], "ECONNREFUSED")),
    ("sent-stopped", messages.Sent, probe.sent(SEND_MS[:5], "ECONNRESET", stopped=True)),
    ("forwarded", messages.Forwarded, probe.forwarded([4.1, 3.9, 9.25])),
    ("lapped", messages.Lapped, probe.lapped([30.1, 28.4, 27.9])),
    ("traced", messages.Trace, probe.traced(TRACE)),
    (
        "hostchecked",
        messages.HostChecked,
        probe.host_checked([], ["lo", "eth0"], probe.traced(TRACE), 16, LOAD, [40000, 40001, 40002]),
    ),
]
# why: the trace's box half prints its own messages, with its own printer: a route by UDP and by ICMP from a box behind
# a gateway, whose kernel sends from its private address, one cut short on a box with no route there and no
# traceroute, and the way out through a tunnel and one the kernel has no route for
UNROUTED = "no route to 192.52.193.1: Network is unreachable; traceroute is not installed"
PROBED = [route.probed("udp", ROUTE, "", 0), route.probed("icmp", ICMP_ROUTE, "", 0)]
ROUTED = [
    ("routed", messages.Routed, route.routed("192.52.193.1", "10.0.0.2", PROBED)),
    ("routed-cut-short", messages.Routed, route.routed("192.52.193.1", None, [], UNROUTED)),
    ("egress", messages.Egress, route.egressed("192.52.193.1", "192.168.1.2", "wg0", None)),
    (
        "egress-unknown",
        messages.Egress,
        route.egressed("192.52.193.1", None, None, "no route to 192.52.193.1: Network is unreachable"),
    ),
]
PRINTED = [(*row, probe.line) for row in MESSAGES] + [(*row, route.line) for row in ROUTED]


@pytest.mark.unit
@pytest.mark.assertion("PLACE-16")
@pytest.mark.parametrize(("name", "kind"), [pytest.param(name, kind, id=name) for name, kind in RECORDS])
def test_a_persisted_record_reads_and_writes_back_byte_for_byte(golden, tmp_path, name, kind):
    """Each step's record, as an earlier version wrote it, decodes with today's record kind and writes back to the same
    bytes. A field renamed, dropped or added as required would leave a release unable to read the seed record that
    names the boxes still billing."""
    record = records.read(GOLDENS, name, kind)

    written = records.write(tmp_path, name, record)

    golden(GOLDENS / name, written.read_bytes(), render=bytes.decode)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-16")
def test_a_seed_record_written_before_its_udp_ports_reads_with_none():
    """The seed record as the version before the UDP ports wrote it, kept as written in `legacy/`, its candidates with
    no udp_ports field, decodes with today's seed, each candidate holding no UDP port and so no QUIC port, which the
    launcher refuses by name. A reader that made udp_ports required would leave a release unable to read a placement
    recorded before it, with the boxes it names still billing."""
    seed = records.read(GOLDENS / "legacy", records.SEED, Seed)

    assert [(candidate.udp_ports, candidate.quic_port) for candidate in seed.candidates] == [({}, None)] * 3


def seed_with(tmp_path: Path, instance_id: object) -> Path:
    """The run folder holding the seed golden with its first candidate's id replaced by `instance_id`."""
    seed = json.loads((GOLDENS / records.SEED).read_text())
    seed["candidates"][0]["instance_id"] = instance_id
    (tmp_path / records.SEED).write_text(json.dumps(seed))
    return tmp_path


@pytest.mark.unit
@pytest.mark.assertion("PLACE-16")
@pytest.mark.parametrize(
    "instance_id",
    [7001, "aws:us-east-1:i-0123456789abcdef0", "gcp:us-east4-c:4000000000000000001"],
    ids=["vast", "aws", "gcp"],
)
def test_a_seed_record_reads_a_box_id_in_its_providers_own_form(tmp_path, instance_id):
    """The seed golden with its first candidate's id replaced reads vast's integer and a cloud's
    `<provider>:<place>:<id>` as written. A reader that refused either would leave a release unable to find the box."""
    assert records.read(seed_with(tmp_path, instance_id), records.SEED, Seed).candidates[0].instance_id == (
        instance_id
    )


@pytest.mark.unit
@pytest.mark.assertion("PLACE-16")
@pytest.mark.parametrize(
    "instance_id",
    ["7001", "vast:7001", " aws:us-east-1:i-0a", "aws:us-east-1:i-0a\n", "aws:US-EAST-1:i-0a", "gcp:us-east4-c:12a"],
    ids=["bare", "qualified", "leading-space", "trailing-newline", "region-in-capitals", "gcp-id-not-a-number"],
)
def test_a_seed_record_holding_a_box_id_in_no_providers_form_is_refused(tmp_path, instance_id):
    """The seed golden with its first candidate's id written in no provider's form is refused when read: a vast id as
    text, a cloud id padded with a space or a newline, a region AWS never writes, a GCP id that is no number. A reader
    that took "7001" would let a release match it against the ownership log's integer 7001, fail, and destroy the box
    --keep named; one that took a padded id would never match the listing's, and leave the box billing."""
    with pytest.raises(msgspec.ValidationError, match=r"candidates\[0\]\.instance_id"):
        records.read(seed_with(tmp_path, instance_id), records.SEED, Seed)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-16")
def test_a_run_record_reads_a_cloud_boxs_id():
    """A run record naming its head as an AWS box reads that id whole. A record type that kept vast's integer alone
    would stop a teardown at its first read, with the ring's boxes still billing."""
    text = b'{"placement": "/runs/place", "boxes": {"head": ["c3", "aws:us-east-1:i-0123456789abcdef0"]}}'

    assert msgspec.json.decode(text, type=RunRecord).boxes == {"head": ("c3", "aws:us-east-1:i-0123456789abcdef0")}


@pytest.mark.unit
@pytest.mark.assertion("PLACE-16")
@pytest.mark.parametrize(
    ("name", "kind"),
    [(records.OWNED, records.Sighting), (extensions.EXTENSIONS, extensions.Extension)],
    ids=["ownership-log", "extension-log"],
)
def test_each_append_only_log_reads_and_appends_back_byte_for_byte(golden, tmp_path, name, kind):
    """The ownership log and the extension log, as an earlier version appended them, decode line by line with today's
    line kind and append back to the same bytes. A field renamed, an event spelled anew or a default dropped would
    leave a release unable to read what the run owns, and every box the log names billing, or stop every step and the
    ring launcher, which read the rental's deadline from the extension log, on a placement extended before."""
    lines = records.lines(GOLDENS, name, kind)

    records.append(tmp_path, name, lines)

    golden(GOLDENS / name, (tmp_path / name).read_bytes(), render=bytes.decode)


@pytest.mark.unit
@pytest.mark.assertion("PLACE-16")
@pytest.mark.parametrize(("name", "kind", "message", "printer"), [pytest.param(*row, id=row[0]) for row in PRINTED])
def test_a_box_message_the_probe_prints_holds_its_golden_and_decodes_into_its_contract(
    golden, name, kind, message, printer
):
    """Each message kind, built and printed by the probe's own code, holds its golden's bytes, which decode into the
    contract its reader uses. A key the probe renamed or reordered, or a value it printed in another form, changes
    the bytes, and a field the contract renamed or dropped refuses them: either way the operator would refuse every
    message of that kind from a box running the other version."""
    printed = printer(message) + "\n"

    decoded = messages.decode(0, printed, kind)

    golden(GOLDENS / "messages" / f"{name}.json", printed.encode(), render=bytes.decode)
    assert isinstance(decoded, kind)
