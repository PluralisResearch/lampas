"""The coordinator's records as the benchmark driver (`pluralis.testing.bench`) reads them while a run serves: its
round records and its event record, each read as the file grows, and the sampling each session was admitted at.
"""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

from pluralis.telemetry.catalog import EventName
from pluralis.testing.identity import MILLI


class RecordReader[T]:
    """One of the coordinator's records, its round records or its event record, read as the file grows, each complete
    line once and decoded by `decode`."""

    def __init__(self, path: Path, decode: Callable[[bytes], T]) -> None:
        self._path = path
        self._decode = decode
        self._offset = 0

    def new(self) -> list[T]:
        """The lines written since the last call, decoded, in file order."""
        if not self._path.exists():
            return []
        with self._path.open("rb") as file:
            file.seek(self._offset)
            data = file.read()
        complete = data[: data.rfind(b"\n") + 1]
        self._offset += len(complete)
        return [self._decode(line) for line in complete.splitlines()]


class AdmissionUnrecordedError(RuntimeError):
    """A served session with no `session.request.admitted` event in the coordinator's record: an invariant of the
    coordinator, which records every request it admits before it serves it."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"session {session_id} was served but the coordinator's record holds no admission of it")


def event_line(line: bytes) -> dict[str, object]:
    """One line of the coordinator's event record, which its sink always writes as one JSON object."""
    return cast("dict[str, object]", json.loads(line))


def admitted(events: Sequence[dict[str, object]], session_id: str) -> tuple[float, float, str]:
    """The temperature, top-p and drafting rule the coordinator admitted `session_id` at, from its admission event in
    `events`."""
    for event in events:
        if (
            event.get("event_name") == EventName.SESSION_REQUEST_ADMITTED.value
            and event.get("session_id") == session_id
        ):
            temperature, top_p = cast("int", event["temperature_milli"]), cast("int", event["top_p_milli"])
            return temperature / MILLI, top_p / MILLI, cast("str", event["drafting_rule"])
    raise AdmissionUnrecordedError(session_id)
