"""A remote stage's event record, as it comes back from its box, is read as the stage's history only when it is whole
(REMOTE-8): every line the events envelope with its catalog event's fields, at offsets 0, 1, 2 in order.

The records are written by hand from the envelope's fields, and one by the stage's own sink, so the reader is held to
what a stage writes.
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from pluralis.cli.rental import MANIFEST
from pluralis.cli.stage_history import HistoryDamagedError, history, proven_history
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import EVENTS_FILE, open_sink

# why: the two events a body stage that took its manifest and stopped at the end of its input writes, as the sink
# writes them, envelope first
STARTED: dict[str, object] = {
    "schema_version": 2,
    "ts": "2026-11-01T10:00:00.000000+00:00",
    "event_name": "engine.process.started",
    "level": "INFO",
    "outcome": "success",
    "subsystem": "engine",
    "phase": "start",
    "evidence_kind": "self_report",
    "offset": 0,
    "node_run_id": "a1",
    "node_id": "body",
    "stage_index": 1,
    "layer_start": 3,
    "layer_end": 5,
    "adapter": "quic",
    "address": "c0ffee@127.0.0.1:4433",
}
STOPPED: dict[str, object] = {
    "schema_version": 2,
    "ts": "2026-11-01T10:00:01.000000+00:00",
    "event_name": "engine.process.stopped",
    "level": "INFO",
    "outcome": "success",
    "subsystem": "engine",
    "phase": "stop",
    "evidence_kind": "self_report",
    "offset": 1,
    "node_run_id": "a1",
    "reason": "input_closed",
}

# why: the stop without the reason its catalog entry requires, as a stage of another build might write it
UNREASONED = {key: value for key, value in STOPPED.items() if key != "reason"}


def lines(*events: Mapping[str, object]) -> str:
    """A record's text, one JSON line an event."""
    return "".join(f"{json.dumps(event)}\n" for event in events)


@pytest.mark.unit
@pytest.mark.assertion("REMOTE-8")
def test_a_whole_record_reads_as_its_events_in_order(tmp_path):
    """A record of the started and the stopped event, at offsets 0 and 1, reads back as those two events. A reader
    that refused a whole record would fail every run that served."""
    (tmp_path / EVENTS_FILE).write_text(lines(STARTED, STOPPED), encoding="utf-8")

    assert history(tmp_path, tmp_path / EVENTS_FILE) == [STARTED, STOPPED]


@pytest.mark.unit
@pytest.mark.assertion("REMOTE-8")
def test_the_stages_own_sink_writes_a_record_the_reader_takes_whole(tmp_path):
    """Two events the stage's sink writes, the second after a correlation id is bound, read back whole, in order. A
    reader whose envelope differed from the sink's would refuse every stage's history."""
    sink = open_sink(tmp_path / EVENTS_FILE, node_run_id="a1")
    sink.emit(EventName.ENGINE_PROCESS_STOPPED, reason="input_closed")
    sink.emit(EventName.ENGINE_PROCESS_FAILED, reason="ValueError")

    events = history(tmp_path, tmp_path / EVENTS_FILE)

    assert [(event["event_name"], event["offset"], event["reason"]) for event in events] == [
        ("engine.process.stopped", 0, "input_closed"),
        ("engine.process.failed", 1, "ValueError"),
    ]


@pytest.mark.unit
@pytest.mark.assertion("REMOTE-8")
@pytest.mark.parametrize(
    ("text", "refusal"),
    [
        ("", "it is empty"),
        ("{}\n", "line 1 is not a typed event"),
        (lines(STARTED | {"event_name": "engine.process.paused"}), "line 1 is not a typed event"),
        (lines(STARTED | {"offset": "0"}), "line 1 is not a typed event"),
        (lines(STARTED, UNREASONED), "line 2: engine.process.stopped without reason"),
        (lines(STARTED | {"schema_version": 1}, STOPPED), "line 1: schema version 1"),
        (lines(STOPPED), "line 1: offset 1, not 0"),
        (lines(STARTED, STOPPED | {"offset": 2}), "line 2: offset 2, not 1"),
        (lines(STARTED) + json.dumps(STOPPED)[:40], "line 2 is not a typed event"),
        (lines(STARTED | {"node_id": None}), "line 1 is not a typed event"),
        (lines(STARTED | {"stage_index": [1]}), "line 1 is not a typed event"),
        (lines(STARTED | {"layer_start": {"start": 3}}), "line 1 is not a typed event"),
        (lines(STARTED | {"layer_end": 5.0}), "line 1 is not a typed event"),
        (lines(STARTED, STOPPED | {"reason": True}), "line 2 is not a typed event"),
    ],
    ids=[
        "an-empty-record",
        "an-empty-object",
        "an-event-outside-the-catalog",
        "an-offset-that-is-text",
        "an-event-without-its-reason",
        "another-schema-version",
        "its-first-line-lost",
        "a-line-lost-between",
        "its-last-line-cut",
        "a-null-node-id",
        "an-array-stage-index",
        "an-object-layer-start",
        "a-float-layer-end",
        "a-boolean-reason",
    ],
)
def test_a_record_that_is_not_its_stages_whole_history_is_refused_naming_the_stage(tmp_path, text, refusal):
    """An empty record, a line that is not the events envelope (an empty object, an event the catalog does not hold,
    a field of another type, a line cut short), a payload value the sink never writes (null, an array, an object, a
    float, a boolean, where it writes text or an integer), an event without its catalog fields, another schema's line,
    and a first or a middle line lost, which the offsets show, are each refused naming the stage and the line. A
    reader that took any of them would let a run's stage history pass shorter, emptier or other than its stage wrote
    it."""
    body = tmp_path / "body"
    body.mkdir()
    (body / EVENTS_FILE).write_text(text, encoding="utf-8")

    with pytest.raises(
        HistoryDamagedError, match=f"the body stage's event record is not its whole history: {refusal}"
    ):
        history(body, body / EVENTS_FILE)


@pytest.mark.unit
@pytest.mark.assertion("REMOTE-8")
def test_a_record_folder_without_its_event_record_is_refused_naming_the_stage(tmp_path):
    """A record folder that came back without its event record is refused naming the stage, never read as no
    events."""
    with pytest.raises(HistoryDamagedError, match=r"the body stage's event record .* holds no events\.jsonl"):
        history(tmp_path / "body", tmp_path / "body" / EVENTS_FILE)


def copied(folder: Path, text: str) -> Path:
    """A stage's record folder as a close copies it back: its event record holding `text`, and the manifest its box
    wrote of it after the stage stopped, each file's SHA-256 as sha256sum writes it."""
    folder.mkdir()
    (folder / EVENTS_FILE).write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode()).hexdigest()
    (folder / MANIFEST).write_text(f"{digest}  {EVENTS_FILE}\n", encoding="utf-8")
    return folder


@pytest.mark.unit
@pytest.mark.assertion("REMOTE-8")
def test_a_copy_proven_against_its_boxs_manifest_reads_as_its_history(tmp_path):
    """A record folder whose event record holds the bytes its box hashed reads back as the started and the stopped
    event. A reader that refused a proven copy would fail every run that served."""
    folder = copied(tmp_path / "body", lines(STARTED, STOPPED))

    assert proven_history(folder, folder) == [STARTED, STOPPED]


@pytest.mark.unit
@pytest.mark.assertion("REMOTE-8")
@pytest.mark.parametrize(
    ("damage", "refusal"),
    [
        ("its-whole-last-line-cut", f"{EVENTS_FILE} arrived with another SHA-256 than {MANIFEST} lists"),
        ("its-whole-first-line-cut", f"{EVENTS_FILE} arrived with another SHA-256 than {MANIFEST} lists"),
        ("no-manifest", f"{MANIFEST} is missing"),
        ("a-manifest-without-the-record", f"{MANIFEST} does not list {EVENTS_FILE}"),
    ],
    ids=["its-whole-last-line-cut", "its-whole-first-line-cut", "no-manifest", "a-manifest-without-the-record"],
)
def test_a_copy_that_is_not_what_its_box_held_is_refused_naming_the_stage(tmp_path, damage, refusal):
    """The copied record loses its whole last line, whose prefix is still a history at offsets 0 on, or its whole
    first line; or the folder came back without its box's manifest, or with one that lists no event record. Each is
    refused naming the body. A reader that judged the lines alone would take a record shorter than its stage wrote,
    since a stage killed at its stop's bound writes no last event to look for."""
    folder = copied(tmp_path / "body", lines(STARTED, STOPPED))
    match damage:
        case "its-whole-last-line-cut":
            (folder / EVENTS_FILE).write_text(lines(STARTED), encoding="utf-8")
        case "its-whole-first-line-cut":
            (folder / EVENTS_FILE).write_text(lines(STOPPED), encoding="utf-8")
        case "no-manifest":
            (folder / MANIFEST).unlink()
        case _:
            (folder / MANIFEST).write_text(f"{'0' * 64}  frame-digests.jsonl\n", encoding="utf-8")

    with pytest.raises(HistoryDamagedError, match=rf"the body stage's event record .*{refusal}"):
        proven_history(folder, folder)
