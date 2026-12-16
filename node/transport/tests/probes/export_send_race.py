"""This probe has one thread export writable views of a send buffer while another sends it. It counts the rounds in
which a view was still held after the send succeeded, so Python could write bytes the transport owned. Run it on a
free-threaded interpreter, where the GIL does not serialise the two calls.

The counts in VIEW-4's evidence came from cpython-3.14.7+freethreaded, with the bridge built for that interpreter, as
`python -X gil=0 node/transport/tests/probes/export_send_race.py 1000000`. `PYTHON_GIL=0` does the same as the option.
The bridge declares `gil_used = true`, so without one of the two a plain import turns the GIL back on, and the probe
then refuses to run with exit 2. With the GIL on, the two calls are ordered, and a count of 0 would say nothing about
the bridge.

One exporter thread lives for the whole run. Each round the main thread fills a new buffer, hands it over, waits for
the first view to be released, then sends. The exporter makes views back to back until the buffer refuses one. Every
wait is bounded by `PATIENCE_S`, and a failure of the main thread at any point of a round (a timeout, a refused
send, a frame that differs, an interrupt) stops the exporter before the failure propagates, so the interpreter can
exit."""

import struct
import sys
import threading
import time

from pluralis.transport import Inbound, Outbound, SendBuffer, SendTicket, Transport, TransportError

PAYLOAD = 64
HEADER = b"{}"
# why: the bound on every wait, the one the transport's own calls take here; a round takes microseconds
PATIENCE_S = 10.0


def frame(fill: int) -> bytes:
    """A frame v1 message, read by its prefix (the transport reads nothing else), has a 2-byte header and then the
    payload."""
    return struct.pack("<4sHII", b"LMPF", 1, len(HEADER), PAYLOAD) + HEADER + bytes([fill]) * PAYLOAD


class Round:
    """One buffer, the flag the sender raises once its send returned, and what the exporter saw."""

    def __init__(self, buffer: SendBuffer) -> None:
        self.buffer = buffer
        self.sent = threading.Event()
        self.exporting = threading.Event()
        self.done = threading.Event()
        self.late = False


def exporter(rounds: "list[Round | None]", ready: threading.Semaphore, stop: threading.Event) -> None:
    """Make views of each handed round's buffer back to back until it refuses one. Return on the stop, on the None
    round, or when no round comes within `PATIENCE_S`."""
    while ready.acquire(timeout=PATIENCE_S):
        current = rounds[-1]
        if current is None or stop.is_set():
            return
        while not stop.is_set():
            try:
                view = memoryview(current.buffer)
            except BufferError:
                break
            if current.sent.is_set():
                current.late = True
            view.release()
            current.exporting.set()
        current.exporting.set()
        current.done.set()


def wait(event: threading.Event, what: str) -> None:
    """Wait at most `PATIENCE_S` for `event`, or raise naming what did not happen."""
    if not event.wait(PATIENCE_S):
        message = f"{what} within {PATIENCE_S} s"
        raise TimeoutError(message)


def send(outbound: Outbound, buffer: SendBuffer) -> tuple[SendTicket, int]:
    """Send `buffer`, trying again while a view of it is held, for at most `PATIENCE_S`. It returns the ticket and
    the tries."""
    deadline = time.monotonic() + PATIENCE_S
    tries = 0
    while True:
        tries += 1
        try:
            return outbound.send(buffer), tries
        except TransportError as error:
            if "views of it are held" not in str(error) or time.monotonic() > deadline:
                raise


def run(
    outbound: Outbound, inbound: Inbound, count: int, handed: "list[Round | None]", ready: threading.Semaphore
) -> tuple[int, int]:
    """`count` rounds over one link. The result holds the rounds in which a view was held after the send, and the
    send attempts."""
    late = attempts = 0
    for serial in range(count):
        data = frame(serial % 251)
        buffer = outbound.acquire_buffer("decode", len(data), PATIENCE_S)
        with memoryview(buffer) as view:
            view[:] = data
        current = Round(buffer)
        handed.append(current)
        ready.release()
        wait(current.exporting, "the exporter made no view")
        ticket, tries = send(outbound, buffer)
        current.sent.set()
        attempts += tries
        ticket.wait(PATIENCE_S)
        if bytes(inbound.receive(PATIENCE_S)) != data:
            message = f"round {serial}: the frame received is not the one sent"
            raise RuntimeError(message)
        wait(current.done, "the exporter did not finish its round")
        late += current.late
        if len(handed) > 64:
            del handed[:-1]
    return late, attempts


def gil_enabled() -> bool:
    """Whether this interpreter runs with the GIL, checked after the bridge is imported. It is always on for a build
    without free threading, which has no `sys._is_gil_enabled`."""
    check = getattr(sys, "_is_gil_enabled", None)
    return True if check is None else bool(check())


def main() -> int:
    if gil_enabled():
        sys.stderr.write(
            "export_send_race.py: the GIL is on, so the export and the send are ordered and the race cannot occur; "
            "run it on a free-threaded interpreter with -X gil=0 or PYTHON_GIL=0, since the bridge turns the GIL back "
            "on at import\n"
        )
        return 2
    count = int(sys.argv[1])
    sender = Transport("memory", "probe-sender")
    receiver = Transport("memory", "probe-receiver")
    outbound = sender.open(receiver.address, PATIENCE_S)
    inbound = receiver.accept(PATIENCE_S)
    handed: list[Round | None] = []
    ready, stop = threading.Semaphore(0), threading.Event()
    thread = threading.Thread(target=exporter, args=(handed, ready, stop))
    thread.start()
    try:
        late, attempts = run(outbound, inbound, count, handed, ready)
    finally:
        # why: a failure anywhere in a round would leave the exporter waiting for a round or making views of an unsent
        # buffer, and the interpreter would hang at exit joining it; the stop and the None round end it either way
        stop.set()
        handed.append(None)
        ready.release()
        thread.join(PATIENCE_S)
    print(f"gil={gil_enabled()} rounds={count} views-held-after-a-send={late} send-attempts={attempts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
