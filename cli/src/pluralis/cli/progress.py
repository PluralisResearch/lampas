"""What a running step tells the run's console (`console.Lines.running`): facts only, since the console owns every
word, the clock and the money. A step sends a `Progress` at its start and at its end, the end with how the step ended
(`Outcome`); a command that shows no waiting view, as an operator's `place` or `ring-run`, has no listener, and a send
then reaches no one.

The listener is bound for the block `listening` runs (a context variable), so a step deep in the session's setup
(`ring_session`) reaches the console of the run that called it without either importing the other.
"""

import contextlib
from collections.abc import Callable, Generator
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Final

import msgspec


class Progress(msgspec.Struct, frozen=True, kw_only=True):
    """One step's state: its name as the code calls it (`seed`, `probe`, `install`, `part`, ...), the items it has in
    all, in `unit`, 0 while it can't count them, a part's name, whether this is its last state, and whether the step
    failed (`Outcome`), which its final line reads."""

    step: str
    total: float = 0.0
    unit: str = ""
    name: str = ""
    ended: bool = False
    failed: bool = False


@dataclass(slots=True)
class Outcome:
    """How a running step ended, the one source every line that says so reads: failed once its block sets it from the
    step's own result, as a placement step's failing exit status, which only the block sees, or once an exception
    leaves the block, a stop among them (`step`)."""

    failed: bool = False


type Listener = Callable[[Progress], None]
_LISTENER: Final[ContextVar[Listener | None]] = ContextVar("progress listener", default=None)


@contextlib.contextmanager
def listening(listener: Listener) -> Generator[None]:
    """`listener` takes every Progress sent in this context for as long as the block runs."""
    token = _LISTENER.set(listener)
    try:  # why: the listener unbinds however the block ends
        yield
    finally:
        _LISTENER.reset(token)


def sent(progress: Progress) -> None:
    """`progress` to the listener bound in this context, if any."""
    if (listener := _LISTENER.get()) is not None:
        listener(progress)


@contextlib.contextmanager
def step(word: str, *, name: str = "", total: float = 0.0, unit: str = "", to: Listener = sent) -> Generator[Outcome]:
    """The step `word`'s start and end sent to `to`, the listener bound in this context unless given: its start as
    the block starts, and its end however the block ends, a stop that lands while the start is sent among the causes,
    with its outcome, which the block sets from the step's own result and an exception leaving the block fails; a
    part's `name` and its `total` items in `unit`."""
    outcome, done = Outcome(), False
    try:  # why: the step's end and its outcome are sent however the block ends
        to(Progress(step=word, name=name, total=total, unit=unit))
        yield outcome
        done = True
    finally:
        to(Progress(step=word, name=name, total=total, unit=unit, ended=True, failed=outcome.failed or not done))
