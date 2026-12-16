"""The composition root's check of what a stage's backend runs (EXECUTION-1), on the CPU.

A backend's report says what it runs, observed rather than configured: whether graphs were asked for, its live graphs,
the families it ran eagerly and each operation's stream. On a CUDA device the composition root records the report, one
event for each live graph, graph family, eager family and stream, and it refuses a stage whose backend runs other than
it was asked. Neither step touches the device, so the reports here are written by hand, as a DeepSeek V4 tail's on an
RTX PRO 6000 S, whose stream priorities run from 0, the least, to -3, the greatest: two of the tail's six decode keys,
nine graph parts a step, and the drafter's commit step, the drafter's and the stage's eager families, and decode asking
for -3 and prefill for 0. The record is a real sink's file, read back line by line. A CPU stage records nothing of its
report, which TELEMETRY-1 holds in the ring lane.
"""

import json
import re
from pathlib import Path

import pytest
import torch

from pluralis.contracts.plan import Operation
from pluralis.engine.composition_root import StartRefusedError, _report_execution
from pluralis.engine.ports import BoundGraph, ExecutionReport, StreamBinding
from pluralis.telemetry.catalog import EVENTS, EventName
from pluralis.telemetry.sink import EVENTS_FILE, open_sink

CUDA = torch.device("cuda", 0)
# why: an RTX PRO 6000 S's stream priorities, the (least, greatest) pair torch's priority_range() gives on it
LEAST, GREATEST = 0, -3
# why: the first two keys the tail of all eight layers meets, as (slot, indexer width, its flag, plain width, its
# flag), each of nine graph parts; a warm load's six captures take about 0.6 s, so about 0.1 s each; and the drafter's
# commit step on its first slot, one part, whose capture took 0.24 s on V4 Flash's tail
GRAPHS = (
    BoundGraph(family="decode", key=(0, 16, False, 32, False), parts=9, capture_us=98_400),
    BoundGraph(family="decode", key=(0, 16, True, 32, False), parts=9, capture_us=101_700),
    BoundGraph(family="dspark-commit-step", key=(0,), parts=1, capture_us=238_300),
)
EAGER = ("dspark-commit", "dspark-draft", "moe", "per-position")
DECODE = StreamBinding(operation=Operation.DECODE, requested=GREATEST, priority=GREATEST)
PREFILL = StreamBinding(operation=Operation.PREFILL, requested=LEAST, priority=LEAST)
EAGER_EVENTS = [
    ("engine.eager.bound", "dspark-commit"),
    ("engine.eager.bound", "dspark-draft"),
    ("engine.eager.bound", "moe"),
    ("engine.eager.bound", "per-position"),
]
GRAPH_EVENTS = [
    ("engine.family.warmed", "decode", 2, 200),
    ("engine.family.warmed", "dspark-commit-step", 1, 238),
    ("engine.graph.bound", "decode", "0,16,false,32,false", 9, 98_400),
    ("engine.graph.bound", "decode", "0,16,true,32,false", 9, 101_700),
    ("engine.graph.bound", "dspark-commit-step", "0", 1, 238_300),
]


def tail_report(
    *,
    graphs_requested: bool = True,
    graphs: tuple[BoundGraph, ...] = GRAPHS,
    eager: tuple[str, ...] = EAGER,
    streams: tuple[StreamBinding, ...] = (DECODE, PREFILL),
) -> ExecutionReport:
    """The tail's report on cuda:0 under a bound of 66 graphs, each field the one it asked for unless given."""
    return ExecutionReport(
        device="cuda:0", graphs_requested=graphs_requested, graph_bound=66, graphs=graphs, eager=eager, streams=streams
    )


def recorded(record: Path) -> list[tuple[object, ...]]:
    """Each event of `record` as its name followed by its catalog fields' values, sorted, since the record promises no
    order among a report's events."""
    events = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]
    return sorted(
        (event["event_name"], *(event[field] for field in EVENTS[EventName(event["event_name"])].fields))
        for event in events
    )


@pytest.mark.unit
@pytest.mark.assertion("EXECUTION-1")
@pytest.mark.parametrize(
    ("report", "expected"),
    [
        pytest.param(
            tail_report(),
            [
                *EAGER_EVENTS,
                *GRAPH_EVENTS,
                ("engine.stream.bound", "decode", -3, -3),
                ("engine.stream.bound", "prefill", 0, 0),
            ],
            id="graphs-and-both-ends-of-the-priority-range",
        ),
        pytest.param(
            tail_report(
                streams=(
                    StreamBinding(operation=Operation.DECODE, requested=0, priority=0),
                    StreamBinding(operation=Operation.PREFILL, requested=0, priority=0),
                )
            ),
            [
                *EAGER_EVENTS,
                *GRAPH_EVENTS,
                ("engine.stream.bound", "decode", 0, 0),
                ("engine.stream.bound", "prefill", 0, 0),
            ],
            id="a-device-with-one-priority-level",
        ),
        pytest.param(
            tail_report(graphs_requested=False, graphs=(), eager=("decode", *EAGER)),
            [
                ("engine.eager.bound", "decode"),
                *EAGER_EVENTS,
                ("engine.stream.bound", "decode", -3, -3),
                ("engine.stream.bound", "prefill", 0, 0),
            ],
            id="no-graphs-asked-for-and-none-held",
        ),
    ],
)
def test_a_gpu_stage_whose_backend_runs_what_it_asked_for_records_its_report_and_starts(tmp_path, report, expected):
    """On a CUDA device a backend that runs what it was asked for starts the stage: graphs held and each stream at the
    end of the range it asked for, a device with one priority level giving both streams that level, or no graphs asked
    for and none held. The record then holds one engine.graph.bound for each live graph, its key spelled with true and
    false, one engine.family.warmed for each graph family, its graphs' warm-up and capture times summed to whole
    milliseconds, one engine.eager.bound for each eager family and one engine.stream.bound for each stream. A check
    that refused one of these would keep such a GPU stage out of every ring, and a record missing an event, or spelling
    a key as Python does, would leave a measurement unable to name the graphs and streams it ran on, or a slow start
    the family that slowed it."""
    _report_execution(open_sink(tmp_path / EVENTS_FILE), report, CUDA)
    assert recorded(tmp_path / EVENTS_FILE) == expected


@pytest.mark.unit
@pytest.mark.assertion("EXECUTION-1")
@pytest.mark.parametrize(
    ("report", "detail"),
    [
        pytest.param(
            tail_report(graphs=()),
            "graphs were asked for on cuda:0, and its backend holds none",
            id="graphs-asked-for-and-none-held",
        ),
        pytest.param(
            tail_report(
                streams=(StreamBinding(operation=Operation.DECODE, requested=GREATEST, priority=LEAST), PREFILL)
            ),
            "decode runs at priority 0, asked for -3",
            id="decode-at-the-least-priority",
        ),
        pytest.param(
            tail_report(
                streams=(DECODE, StreamBinding(operation=Operation.PREFILL, requested=LEAST, priority=GREATEST))
            ),
            "prefill runs at priority -3, asked for 0",
            id="prefill-at-the-greatest-priority",
        ),
    ],
)
def test_a_gpu_stage_whose_backend_runs_other_than_it_asked_for_is_refused_at_start(tmp_path, report, detail):
    """A backend asked for graphs that holds none, or one running a stream at a priority other than the one it asked
    for, refuses the stage at start with execution_mismatch and a detail naming what differs. A stage that started
    anyway would serve every step eagerly, at more than twice a graphed decode frame's time, or serve decode frames and
    prompt chunks at one priority, and every rate measured on it would describe an execution nobody asked for."""
    with pytest.raises(StartRefusedError, match=re.escape(f"execution_mismatch: {detail}")):
        _report_execution(open_sink(tmp_path / EVENTS_FILE), report, CUDA)
