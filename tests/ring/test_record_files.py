"""The node's two local records, each file held open by its writer. A line is in the file when the call that wrote it
returns, so a process that dies after it loses nothing (DURABLE-1).

Each case runs a child process that writes one line through the production writer, the event sink or the round
recorder, with the writer still holding its file, and then ends through `os._exit`, which skips Python's cleanup as
a crash does. No buffer is flushed and no file is closed on the way out. One event-sink case, with the cyclic
garbage collector paused, removes the file a first sink on the path wrote and writes its line through a sink
opened again on the path, so the line reaches a new file there only when the first sink's record went with its
last reference."""

import json
import subprocess
import sys
from typing import Final

import pytest

# units: the exit status the children end with, which no uncaught exception gives, so the test knows each child
# reached its end and did not fail on the way
CRASHED: Final = 57
CHILD_TIMEOUT_S: Final = 60.0
EVENT_SINK_CHILD: Final = f"""
import os, sys
from pathlib import Path
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import open_sink
sink = open_sink(Path(sys.argv[1]))
sink.emit(EventName.ENGINE_PROCESS_STOPPED, reason="input_closed")
os._exit({CRASHED})
"""
# why: with the cyclic collector paused only reference counting frees the first sink's record, as it must once its
# last sink is gone
EVENT_SINK_REOPENED_CHILD: Final = f"""
import gc, os, sys
from pathlib import Path
from pluralis.telemetry.catalog import EventName
from pluralis.telemetry.sink import open_sink
gc.disable()
path = Path(sys.argv[1])
open_sink(path).emit(EventName.ENGINE_PROCESS_STOPPED, reason="input_closed")
path.unlink()
sink = open_sink(path)
sink.emit(EventName.STAGE_STATE_RELEASED, positions_count=1)
os._exit({CRASHED})
"""
ROUND_RECORDER_CHILD: Final = f"""
import os, sys
from pathlib import Path
from pluralis.contracts.plan import Operation, Plan, PlanRow, SessionRef
from pluralis.engine.coordinator.records import RoundRecorder
from pluralis.engine.executor import RoundResult, RowResult
session = SessionRef(session_id="s-1", session_epoch=1)
row = PlanRow(session_id="s-1", session_epoch=1, start_position=0, position_count=1, tap_count=1, token_ids=(7,))
plan = Plan(ring_epoch=1, fencing_token=1, plan_id=1, operation=Operation.DECODE, rows=(row,), released_sessions=())
outcome = RowResult(
    session=session, start_position=0, position_count=1, draft_count=0, accepted_count=0, committed=(9,),
    next_drafts=(),
)
recorder = RoundRecorder(Path(sys.argv[1]))
recorder.write(RoundResult(plan=plan, rows=(outcome,), stage_stamps=(), verify_us=1, draft_us=0), (1,), 10, 20)
os._exit({CRASHED})
"""


@pytest.mark.assertion("DURABLE-1")
@pytest.mark.parametrize(
    ("child", "field", "value"),
    [
        (EVENT_SINK_CHILD, "event_name", "engine.process.stopped"),
        (EVENT_SINK_REOPENED_CHILD, "event_name", "stage.state.released"),
        (ROUND_RECORDER_CHILD, "plan_id", 1),
    ],
    ids=["event-sink", "event-sink-opened-again", "round-recorder"],
)
def test_a_line_written_survives_its_process_ending_without_cleanup(tmp_path, child, field, value):
    """The one line the child wrote is in the file after the child ends without flushing or closing anything. A writer
    that kept the line in a Python buffer would lose it, and with it the record of what a crashed stage did last,
    the line an operator reads first. A record kept past its last sink, as a reference cycle keeps one until the
    cyclic collector runs, would take the reopened sink's line into the removed file and leave the path with no
    record."""
    path = tmp_path / "record.jsonl"
    ended = subprocess.run([sys.executable, "-c", child, str(path)], check=False, timeout=CHILD_TIMEOUT_S)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert (ended.returncode, [json.loads(line)[field] for line in lines]) == (CRASHED, [value])
