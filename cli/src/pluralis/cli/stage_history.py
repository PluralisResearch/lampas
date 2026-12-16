"""A stage's event record, copied back from its box (`pluralis.cli.remote`), read as the stage's history only once
it is whole (REMOTE-8): proven against the manifest its box wrote once the stage stopped (`proven_history`), so a line
lost here, even a whole last one, is refused by name, and only when its lines are a history (`history`): at least one
line, each the events envelope with its catalog event's fields, every value text or an integer, at offsets 0, 1, 2 in
order (`HistoryDamagedError`).
"""

from pathlib import Path
from typing import Annotated

import msgspec

from pluralis.cli.rental import copy_problems
from pluralis.telemetry.catalog import EVENTS, EventName, Level, Outcome, Phase
from pluralis.telemetry.sink import EVENTS_FILE, SCHEMA_VERSION


class HistoryDamagedError(ValueError):
    """A remote stage's event record that came back but is not the history its stage wrote: empty, a line that is not
    a typed event, or a line missing, so the history is unknown, never shorter than the stage wrote it."""

    def __init__(self, local_dir: Path, why: str) -> None:
        super().__init__(f"the {local_dir.name} stage's event record is not its whole history: {why}")


class EventLine(msgspec.Struct, frozen=True, kw_only=True):
    """The envelope each line of a stage's event record opens with (`pluralis.telemetry.sink`), each field of its
    type; the correlation ids and the event's own fields follow it."""

    schema_version: int
    ts: str
    event_name: EventName
    level: Level
    outcome: Outcome
    subsystem: str
    phase: Phase
    evidence_kind: str
    offset: Annotated[int, msgspec.Meta(ge=0)]


def proven_history(local_dir: Path, folder: Path) -> list[dict[str, object]]:
    """The history (`history`) of the stage of `local_dir` in its copied record folder `folder`, once every file the
    box's manifest lists there holds the bytes the box hashed after the stage stopped (`rental.copy_problems`), its
    event record among them, so a record cut here, even by a whole last line, is refused by name."""
    if problems := copy_problems(folder, required=(EVENTS_FILE,)):
        raise HistoryDamagedError(local_dir, f"its copy is not what its box held: {'; '.join(problems)}")
    return history(local_dir, folder / EVENTS_FILE)


def history(local_dir: Path, path: Path) -> list[dict[str, object]]:
    """Every event of the record at `path`, in order, once it is the whole history its stage wrote: at least one
    line, each the events envelope (`EventLine`) at this schema's version with its catalog event's fields, every value
    text or an integer as the sink writes them, at offsets 0, 1, 2 and on in order, so no line is missing;
    `HistoryDamagedError` naming the stage of `local_dir` and the line otherwise."""
    if not path.is_file():
        raise HistoryDamagedError(local_dir, f"its record folder holds no {EVENTS_FILE}")
    lines = path.read_bytes().splitlines()
    if not lines:
        raise HistoryDamagedError(local_dir, "it is empty")
    return [_event(local_dir, number, line) for number, line in enumerate(lines, start=1)]


def _event(local_dir: Path, number: int, line: bytes) -> dict[str, object]:
    """Line `number` of a stage's event record as the typed event it must be, the `number - 1`-th of the record."""
    try:  # boundary: a record copied back from a box is untrusted bytes, refused by its line when it is not an event
        envelope = msgspec.json.decode(line, type=EventLine)
        # why: the sink writes every value as text or an integer, the envelope's, the correlation ids and the payload's
        fields: dict[str, object] = dict(msgspec.json.decode(line, type=dict[str, str | int]))
    except msgspec.DecodeError as error:
        raise HistoryDamagedError(local_dir, f"line {number} is not a typed event: {error}") from error
    missing = sorted(set(EVENTS[envelope.event_name].fields) - set(fields))
    problems = [
        *([f"schema version {envelope.schema_version}"] if envelope.schema_version != SCHEMA_VERSION else []),
        *([f"offset {envelope.offset}, not {number - 1}"] if envelope.offset != number - 1 else []),
        *([f"{envelope.event_name.value} without {', '.join(missing)}"] if missing else []),
    ]
    if problems:
        raise HistoryDamagedError(local_dir, f"line {number}: {'; '.join(problems)}")
    return fields
