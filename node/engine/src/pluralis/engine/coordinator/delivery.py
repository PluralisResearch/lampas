"""Delivery sends each session's committed tokens to its client, a round's at a time with the offset of the first,
then the session's end.

Precedent: vLLM v1's output processor, which streams each request's new tokens as they commit, one output for the
tokens a step committed, and closes the stream with the finish reason (`vllm/v1/engine/output_processor.py`), under
the decoding contract's rule that a delivered token is never withdrawn. The coordinator applies a round's tokens once,
cut at a stop token or the token limit, and delivers exactly those as one event, so a client's chunk holds one round's
commit and the offsets run 0, 1, 2 without a gap or a repeat. A round that applies no token delivers nothing. A
session's stream holds at most its token limit's tokens plus its end, so it needs no bound of its own; when the
coordinator stops, every open stream ends with `CoordinatorStoppedError`, so no client waits for a ring that has gone.
`SessionHandle.next` takes one event at a time, so a caller may wait for it under a deadline and wait again; an
iteration of `events` ends at the end. Left out: acknowledgements and a resumable stream.
"""

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from enum import StrEnum

from pluralis.contracts.plan import SessionRef


class FinishReason(StrEnum):
    """A session ends on a committed stop token, its token limit, or the client's cancel."""

    STOP_TOKEN = "stop_token"  # noqa: S105  # why: a finish reason, not a credential
    MAX_TOKENS = "max_tokens"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True, kw_only=True)
class Delivered:
    """The tokens one round committed for the session, in order, the first at `offset` among the session's committed
    tokens, counted from 0."""

    offset: int
    token_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Finished:
    """The session's end; no token follows it."""

    reason: FinishReason


@dataclass(frozen=True, slots=True)
class _Stopped:
    """The coordinator stopped before the session ended."""


type _Event = Delivered | Finished | _Stopped


class CoordinatorStoppedError(RuntimeError):
    """The coordinator stopped serving before this session ended."""

    def __init__(self, session_id: str) -> None:
        super().__init__(f"the coordinator stopped before session {session_id!r} ended")


class SessionHandle:
    """A client's view of one admitted session. It holds the session's identity and its stream of tokens and end."""

    def __init__(self, session: SessionRef, events: asyncio.Queue[_Event]) -> None:
        self._session = session
        self._events = events

    @property
    def session(self) -> SessionRef:
        """The session's id and epoch."""
        return self._session

    async def next(self) -> Delivered | Finished:
        """The next delivery or the session's end; `CoordinatorStoppedError` when the coordinator stopped first. A
        wait cancelled before an event arrives takes none, so the next call gets it."""
        event = await self._events.get()
        if isinstance(event, _Stopped):
            raise CoordinatorStoppedError(self._session.session_id)
        return event

    async def events(self) -> AsyncIterator[Delivered | Finished]:
        """Each delivery in order, then the session's end; `CoordinatorStoppedError` when the coordinator stops
        first."""
        while True:
            event = await self.next()
            yield event
            if isinstance(event, Finished):
                return


@dataclass(slots=True, kw_only=True)
class _Stream:
    events: asyncio.Queue[_Event]
    next_offset: int = 0


class Delivery:
    """The open streams of the sessions that have not ended, each with its next offset."""

    def __init__(self) -> None:
        self._open: dict[str, _Stream] = {}

    def open(self, session: SessionRef) -> SessionHandle:
        """A new session's stream, its first token at offset 0."""
        stream = _Stream(events=asyncio.Queue())
        self._open[session.session_id] = stream
        return SessionHandle(session, stream.events)

    def deliver(self, session_id: str, tokens: Sequence[int]) -> None:
        """Deliver the tokens the coordinator applied from one round as one event, from the next offset; none when the
        round applied none."""
        if not tokens:
            return
        stream = self._open[session_id]
        stream.events.put_nowait(Delivered(offset=stream.next_offset, token_ids=tuple(tokens)))
        stream.next_offset += len(tokens)

    def finish(self, session_id: str, reason: FinishReason) -> None:
        """End a session's stream with its reason and close it."""
        self._open.pop(session_id).events.put_nowait(Finished(reason=reason))

    def stop(self) -> None:
        """End every open stream with `CoordinatorStoppedError`."""
        for stream in self._open.values():
            stream.events.put_nowait(_Stopped())
        self._open.clear()
