"""The one event sink of a node process renders catalog events with structlog, as one line of the events envelope each.

Precedent: structlog's processor chain, with the context-local correlation ids merged first, and the observability
skill's envelope and scrubber. A line holds, in order, `schema_version`, a UTC `ts`, `event_name`, `level`, `outcome`,
`subsystem`, `phase`, `evidence_kind` and `offset` (0, 1, 2 within one record file, so a line's offset is its index in
the file. A process that appends to a record another process wrote continues from the lines already there, and the
daemon's outbox can deduplicate by file and offset), then the correlation ids in scope, sorted, then the event's
payload fields in catalog order. The last processor renders the line and then masks secret-shaped text in it, a
backstop, since no catalog field carries free text. Every sink on one file in a process shares that file's lock and
offsets, so the process entry point and the components the composition root builds write one record. A record's file is
opened once, by the first sink on it, and stays open while a sink on it lives, as the standard library's
`logging.FileHandler` holds its stream: each line is written and flushed before `emit` returns, so a crash of the
process loses no line already emitted. A flush puts the line in the operating system's page cache, as opening,
appending and closing the file each time did; neither syncs to disk, so a power loss can lose the latest lines. The
file closes when its last sink is gone or the process exits, so no file handle outlives its use. A record that cannot
be opened or written fails the process, since a stage nobody can observe must not go on serving. One process at a time
writes a record file: each stage process has its own record folder, and a process started again on the same folder
begins after its predecessor stopped. A record whose lines carry another schema version is refused before a line is
written (`RecordVersionError`), so a record's lines are one version's and a reader of that version reads them all.

A library on the engine's path that logs through the standard library, the HTTP server of the coordinator's
endpoint, is taken over by `library_logs` while it runs: each named logger's records at WARNING or above go to the
sink as one `engine.library.logged` event with the logger's name, the level and the exception's type, never the
message or the traceback, which a library may format from a request's text, and none propagates to Python's fallback
handler on stderr. Left out: structlog's global configuration (each sink wraps its own logger, so two records in one
process stay apart), rotation (a stage-1 run is short), sampling and the bounded buffer (nothing is emitted per frame),
and shipping, which the daemon in `node/nodelet/` adds later.
"""

import functools
import json
import logging
import re
import threading
import weakref
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, override

import structlog
from structlog.contextvars import bind_contextvars, bound_contextvars, merge_contextvars
from structlog.typing import EventDict, WrappedLogger

from pluralis.telemetry.catalog import EVENTS, EventName, Level, Outcome

EVENTS_FILE: Final = "events.jsonl"
# why: the envelope's version moves when an event's required fields change, so a reader of an older record names its
# version rather than refusing its events as damaged; 2 since `stage.frame.refused` gained `source` and `count`
SCHEMA_VERSION: Final = 2
# why: every event of a node process is the node's report about itself, never a client's or the server's observation
EVIDENCE_KIND: Final = "self_report"
MASK: Final = "[masked]"
# why: the shapes of the credentials a node or its operator handles (bearer tokens, the common providers' API keys,
# signed tokens, private keys, a presigned URL's signature); a 64-hex endpoint id is a public key and stays readable
_SIGNED_QUERY: Final = r"(?i)([?&](?:x-amz-signature|x-amz-credential|x-amz-security-token|signature|sig|token|key)=)"
_SECRET_SHAPES: Final = (
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"), MASK),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,255}"), MASK),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,255}"), MASK),
    (re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"), MASK),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), MASK),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"), MASK),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), MASK),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----"), MASK),
    (re.compile(_SIGNED_QUERY + r"[^&\s\"]+"), rf"\g<1>{MASK}"),
)
_ENVELOPE: Final = (
    "schema_version",
    "ts",
    "event_name",
    "level",
    "outcome",
    "subsystem",
    "phase",
    "evidence_kind",
    "offset",
)


class EventFieldsError(ValueError):
    """An emission whose payload fields differ from its catalog entry's. This means a component is out of step with the
    catalog."""

    def __init__(self, name: EventName, given: list[str], expected: tuple[str, ...]) -> None:
        super().__init__(f"{name.value} carries the fields {list(expected)}, not {given}")


class RecordVersionError(ValueError):
    """A record whose first line carries another schema version than this sink writes."""

    def __init__(self, path: Path, found: object) -> None:
        super().__init__(
            f"refused: the record {path} holds events of schema version {found}, not {SCHEMA_VERSION}; "
            "start the stage on a record folder of its own"
        )


class _Record:
    """One record file in this process: its path, the lock every line is written under, the next line's offset, which
    starts after the complete lines the file already holds, and the file, held open for appending until the record is
    collected, once no sink holds it, or the process exits. A file whose first line carries another schema version is
    refused (`RecordVersionError`) before it is opened for appending."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        held = path.read_bytes() if path.exists() else b""
        if held and (found := json.loads(held.partition(b"\n")[0]).get("schema_version")) != SCHEMA_VERSION:
            raise RecordVersionError(path, found)
        self.next_offset = held.count(b"\n")
        self._file = path.open("a", encoding="utf-8")
        weakref.finalize(self, self._file.close)

    def msg(self, line: str) -> None:
        """Append one rendered line and flush it; structlog's logger method, called with the record's lock held."""
        self._file.write(f"{line}\n")
        self._file.flush()


# why: held weakly, so a record and its open file live exactly as long as a sink on it
_RECORDS: weakref.WeakValueDictionary[Path, _Record] = weakref.WeakValueDictionary()
_RECORDS_LOCK: Final = threading.Lock()


def _envelope(record: _Record, logger: WrappedLogger, method_name: str, event_dict: EventDict) -> EventDict:
    """The envelope fields first, then the correlation ids, then the payload in catalog order; runs with the record's
    lock held, so offsets follow the order of the lines."""
    del logger, method_name
    name = EventName(event_dict.pop("event"))
    spec = EVENTS[name]
    payload = {field: event_dict.pop(field) for field in spec.fields}
    routine = payload.get("reason") in spec.info_reasons
    offset = record.next_offset
    record.next_offset += 1
    envelope = (
        SCHEMA_VERSION,
        datetime.now(UTC).isoformat(timespec="microseconds"),
        name.value,
        (Level.INFO if routine else spec.level).value,
        (Outcome.SUCCESS if routine else spec.outcome).value,
        spec.subsystem,
        spec.phase.value,
        EVIDENCE_KIND,
        offset,
    )
    ids = {key: event_dict[key] for key in sorted(event_dict)}
    return {**dict(zip(_ENVELOPE, envelope, strict=True)), **ids, **payload}


def _render(logger: WrappedLogger, method_name: str, event_dict: EventDict) -> str:
    """The last processor renders the event as one compact JSON line, and then masks every secret-shaped run of text in
    it."""
    del logger, method_name
    line = json.dumps(event_dict, separators=(",", ":"))
    for pattern, replacement in _SECRET_SHAPES:
        line = pattern.sub(replacement, line)
    return line


class _RecordLogger(structlog.BoundLoggerBase):
    """A bound logger over one record with its one method defined on the class, as structlog's custom wrappers are
    written. structlog's generic `BoundLogger` caches each method it proxies on the instance, a partial over its own
    bound method, so each logger built for an event is a reference cycle that holds the record, and with it the
    record's file, until the cyclic garbage collector runs."""

    def msg(self, event: str, **fields: str | int) -> None:
        """Run the processors over one event and append the line they render to the record."""
        self._proxy_to_logger("msg", event, **fields)


class Sink:
    """Emits catalog events into one record; components receive it and never call a logger."""

    def __init__(self, record: _Record, ids: Mapping[str, str]) -> None:
        self._record = record
        # why: the envelope binds the record, not this sink, and the logger's method lives on its class, so no cycle
        # keeps a sink, and its record's file, alive after its last use
        self._logger = structlog.wrap_logger(
            record,
            processors=[merge_contextvars, functools.partial(_envelope, record), _render],
            wrapper_class=_RecordLogger,
            context_class=dict,
            cache_logger_on_first_use=False,
            **ids,
        )

    def emit(self, name: EventName, **fields: str | int) -> None:
        """Write one event with exactly its catalog fields; any other set of fields raises `EventFieldsError`."""
        spec = EVENTS[name]
        if sorted(fields) != sorted(spec.fields):
            raise EventFieldsError(name, sorted(fields), spec.fields)
        with self._record.lock:
            self._logger.msg(name.value, **fields)

    @contextmanager
    def scope(self, **ids: str) -> Iterator[None]:
        """Correlation ids on every event emitted in this context until the block ends, a session's id among them."""
        with bound_contextvars(**ids):
            yield

    def bind(self, **ids: str) -> None:
        """Correlation ids on every event emitted in this context from now on. These are a process's ids, bound at its
        entry. Threads started in a copy of the context, as the engine starts its own, carry them too."""
        bind_contextvars(**ids)


def open_sink(path: Path, **ids: str) -> Sink:
    """A sink appending to the record at `path`, its folder created if missing, with `ids` on every event it emits;
    every sink opened on one path in this process, while another lives, shares that record's file, lock and offsets."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _RECORDS_LOCK:
        record = _RECORDS.get(path)
        if record is None:
            record = _RECORDS[path] = _Record(path)
    return Sink(record, ids)


class _LibraryHandler(logging.Handler):
    """A library's log record at WARNING or above as one `engine.library.logged` event: the logger's name, the level
    and the exception's type, never the message or the traceback."""

    def __init__(self, sink: Sink) -> None:
        super().__init__(level=logging.WARNING)
        self._sink = sink

    @override
    def emit(self, record: logging.LogRecord) -> None:
        error = record.exc_info[1] if record.exc_info else None
        self._sink.emit(
            EventName.ENGINE_LIBRARY_LOGGED,
            logger_name=record.name,
            level_name=record.levelname,
            error_type="" if error is None else type(error).__name__,
        )


@contextmanager
def library_logs(sink: Sink, names: Iterable[str]) -> Iterator[None]:
    """While the block runs, the standard-library loggers `names` write to `sink` alone: a record at WARNING or above
    becomes one `engine.library.logged` event, one below it nothing, and none propagates to Python's fallback handler,
    which would print its message and traceback to stderr. Each logger's handlers, level and propagation come back at
    the end."""
    handler = _LibraryHandler(sink)
    taken = [logging.getLogger(name) for name in names]
    saved = [(logger.handlers, logger.level, logger.propagate) for logger in taken]
    for logger in taken:
        logger.handlers = [handler]
        logger.setLevel(logging.WARNING)
        logger.propagate = False
    # why: the loggers come back however the block ends
    try:
        yield
    finally:
        for logger, (handlers, level, propagate) in zip(taken, saved, strict=True):
            logger.handlers = handlers
            logger.setLevel(level)
            logger.propagate = propagate
