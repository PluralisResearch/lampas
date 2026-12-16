"""One read shared by the threads that ask for it at once: request coalescing, as Go's singleflight does it, except
that a read never joins a call already in flight, so what it gets started after it asked and is as fresh as a call of
its own. vast's listing is read this way (`pluralis.cli.vast.Vast.listing`), so the owner reads of a step's boxes,
each in its own thread, send vast one or two listings rather than a call for each box.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import cast


@dataclass(slots=True)
class Coalesced[T]:
    """The calls of `read` that ask at once, one read made for them. Each call takes a ticket; a read answers every
    ticket taken before it started, and the calls that ask while one runs wait for the next read, which the first of
    them starts once that one ends. So calls that ask together make two reads at most, one in flight at a time. A
    failed read raises its error in every call it answers, as one future's error is raised in every thread that waits
    on it (`concurrent.futures.Future.result`)."""

    turns: threading.Condition = field(default_factory=threading.Condition)
    asked: int = 0
    answered: int = 0
    reading: bool = False
    result: T | None = None
    error: BaseException | None = None

    def read(self, call: Callable[[], T]) -> T:
        """What `call` returned in a read that started after this one asked, or the error it raised there."""
        with self.turns:
            self.asked += 1
            ticket = self.asked
            while self.reading and self.answered < ticket:
                self.turns.wait()
            if self.answered >= ticket:
                return self._given()
            self.reading, covered = True, self.asked
        try:  # why: the read's outcome, its error included, answers every call it covers and wakes the next
            result = call()
        except BaseException as error:
            self._ended(covered, None, error)
            raise
        self._ended(covered, result, None)
        return result

    def _ended(self, covered: int, result: T | None, error: BaseException | None) -> None:
        """The read that answers every ticket up to `covered` ended with `result` or `error`, and the calls waiting
        wake."""
        with self.turns:
            self.reading, self.answered, self.result, self.error = False, covered, result, error
            self.turns.notify_all()

    def _given(self) -> T:
        """The last read's result, or its error raised."""
        if self.error is not None:
            raise self.error
        return cast("T", self.result)
