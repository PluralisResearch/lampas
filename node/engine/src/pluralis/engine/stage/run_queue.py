"""The run queue holds received work between the ingress thread and the worker, in two priorities, decode first.

Precedent: the scheduler review's decode-first rule (strict priority, each priority first in first out) and the
transport's two credit windows, which already bound what a peer may send per priority. A decoded frame keeps its
receive buffer until the worker takes it, with or without hidden rows (`frames.codec.Work`), so each priority's depth
here is bounded by that priority's window, 16 decode frames and 2 prefill frames at the production settings, and this
queue needs no bound of its own. A session's reservation (`engine.Control`, the tail's) waits with the decode frames,
in order with them. Left out: ageing inside the prefill queue, live scheduling policy that arrives with many sessions.
"""

import threading
from collections import deque
from typing import TYPE_CHECKING

from pluralis.contracts.plan import Operation
from pluralis.engine.frames.codec import Work

if TYPE_CHECKING:
    from pluralis.engine.engine import Control


class RunQueue:
    """Work in two first-in first-out queues; `get` takes decode work before any prefill work."""

    def __init__(self) -> None:
        self._decode: deque[Work | Control] = deque()
        self._prefill: deque[Work] = deque()
        self._ready = threading.Condition()

    def put(self, item: "Work | Control") -> None:
        """Queue a frame at its plan's priority, or a reservation at decode priority."""
        with self._ready:
            if isinstance(item, Work) and item.plan.operation is Operation.PREFILL:
                self._prefill.append(item)
            else:
                self._decode.append(item)
            self._ready.notify()

    def get(self, timeout_s: float) -> "Work | Control | None":
        """The oldest decode item, else the oldest prefill frame; None when nothing arrives within `timeout_s`."""
        with self._ready:
            if not self._ready.wait_for(lambda: self._decode or self._prefill, timeout_s):
                return None
            return self._decode.popleft() if self._decode else self._prefill.popleft()
