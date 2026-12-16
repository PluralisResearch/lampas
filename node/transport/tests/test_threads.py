"""The bridge under Python threads. A frame one thread waits on can be cancelled from another, a link one thread opens
reaches another's accept polled with a zero bound, and a send racing exports from another thread never leaves a view
on a sent buffer. The free-threaded probe of that race refuses an interpreter on which the race cannot occur.

Every case drives real endpoints of each adapter, as the buffer-lifetime suite does, with the waits in their own
threads so a call that blocks shows as a thread still running.
"""

import contextlib
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pluralis.contracts.frame import encode_frame
from pluralis.testing.corpus_values import FRAME_DECODE, FRAME_DECODE_PAYLOAD
from pluralis.transport import Inbound, Outbound, SendBuffer, SendTicket, Transport, TransportError

PATIENCE_S = 10.0
QUIET_S = 0.2
ADAPTERS = ["memory", "tcp", "quic"]
PROBE = Path(__file__).resolve().parent / "probes" / "export_send_race.py"


def bind_address(adapter: str) -> str:
    """A fresh address for an endpoint of `adapter`."""
    return f"endpoint-{uuid.uuid4().hex}" if adapter == "memory" else "127.0.0.1:0"


def frame(fill: int) -> bytes:
    """A whole frame v1 message whose payload is 384 bytes of `fill`."""
    return encode_frame(FRAME_DECODE, bytes([fill]) * len(FRAME_DECODE_PAYLOAD))


def submit(outbound: Outbound, data: bytes) -> SendTicket:
    """Fill a decode send buffer through a view, release the view and send it."""
    buffer = outbound.acquire_buffer("decode", len(data), PATIENCE_S)
    with memoryview(buffer) as view:
        view[:] = data
    return outbound.send(buffer)


def wait_on(ticket: SendTicket, started: threading.Event, outcome: list[BaseException | None]) -> None:
    """Wait on `ticket` and record how the wait ended. The result is None when the frame was written, and otherwise
    the exception."""
    started.set()
    try:
        ticket.wait(PATIENCE_S)
    except (TransportError, TimeoutError) as error:
        outcome.append(error)
    else:
        outcome.append(None)


@pytest.mark.assertion("CANCEL-1")
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_frame_one_thread_waits_on_cancels_from_another_thread(adapter):
    """With the receive window held, a queued frame whose ticket one thread waits on is cancelled from another
    thread at once. The wait ends cancelled, and the receiver never sees the frame. A cancel that needed the
    waiter's lock blocked until credit returned, and the frame it was meant to withdraw was delivered."""
    sender = Transport(adapter, bind_address(adapter))
    receiver = Transport(adapter, bind_address(adapter), decode_window=1)
    outbound = sender.open(receiver.address, PATIENCE_S)
    inbound = receiver.accept(PATIENCE_S)
    submit(outbound, frame(0x01)).wait(PATIENCE_S)
    held = inbound.receive(PATIENCE_S)
    ticket = submit(outbound, frame(0x02))
    started, waited = threading.Event(), []
    waiter = threading.Thread(target=wait_on, args=(ticket, started, waited), daemon=True)
    waiter.start()
    assert started.wait(PATIENCE_S)
    time.sleep(QUIET_S)
    cancelled: list[bool] = []
    canceller = threading.Thread(target=lambda: cancelled.append(outbound.cancel(ticket)), daemon=True)
    canceller.start()
    canceller.join(PATIENCE_S / 2)
    assert cancelled == [True], "the cancel did not return while another thread waited on the ticket"
    waiter.join(PATIENCE_S)
    assert len(waited) == 1
    assert isinstance(waited[0], TransportError)
    assert "cancelled" in str(waited[0])
    del held
    with pytest.raises(TimeoutError, match="deadline"):
        inbound.receive(QUIET_S)


# why: at 1000 links a case, an accept that drops 0.7% of its polled links, as TLS's did, fails 999 runs in 1000
POLLED_LINKS = 1000


def accepted_while_polled(receiver: Transport) -> Inbound | None:
    """The link `receiver` accepts when polled with a zero bound, as a stage polls for its predecessor's, or None when
    none comes within PATIENCE_S; a poll that raises anything but the bound's TimeoutError fails the case."""
    deadline = time.monotonic() + PATIENCE_S
    while time.monotonic() < deadline:
        with contextlib.suppress(TimeoutError):
            return receiver.accept(0.0)
    return None


@pytest.mark.assertion("ACCEPT-1")
@pytest.mark.parametrize("adapter", [*ADAPTERS, "tls"])
def test_each_link_another_thread_opens_reaches_an_accept_polled_with_a_zero_bound(adapter):
    """Each of POLLED_LINKS links, opened from another thread to a fresh receiver, reaches the receiver's accept polled
    with a zero bound. An adapter whose accept waited after taking a link from its queue, as TLS's did for its acceptor
    to end, dropped the link whenever a poll's bound ended in that wait, and the stage lost its predecessor at the
    ring's start."""
    with ThreadPoolExecutor(max_workers=1) as opener:
        for _ in range(POLLED_LINKS):
            sender, receiver = Transport(adapter, bind_address(adapter)), Transport(adapter, bind_address(adapter))
            if adapter == "tls":
                receiver.expect(sender.address)
            # why: the future holds each link until it's accepted, as a stage holds its own; a QUIC connection closes
            # once its last handle drops and sends nothing after, so a link dropped at once can lose its hellos
            opened = opener.submit(sender.open, receiver.address, PATIENCE_S)
            accepted = accepted_while_polled(receiver)
            opened.result(PATIENCE_S)
            assert accepted is not None


EXPORTS_PER_ROUND = 50
ROUNDS = 200


@pytest.mark.assertion("VIEW-4")
def test_a_send_racing_exports_from_another_thread_never_leaves_a_view_on_a_sent_buffer():
    """One thread exports writable views of a filled send buffer, back to back, while another sends it. The send is
    refused while a view is held. Once it succeeds, no view is held, every later export is refused, and the receiver
    gets exactly the frame. A bridge whose export and send were separate critical sections let a send take a buffer
    between an export and its count, leaving Python a writable view of transport memory. The memory adapter is enough,
    since the buffer protocol is the same on every adapter.

    The limit is that Python 3.12's GIL orders the old bridge's two operations, since neither releases it, so on
    this interpreter the case guards the rule but cannot show the race. The free-threaded probe
    `node/transport/tests/probes/export_send_race.py` showed the race on CPython 3.14 with the GIL off. A writable
    view was still held after the send in 36 of 1,000,000 rounds before the fix, and in 0 of 1,000,000 after it."""
    sender = Transport("memory", bind_address("memory"))
    receiver = Transport("memory", bind_address("memory"))
    outbound = sender.open(receiver.address, PATIENCE_S)
    inbound = receiver.accept(PATIENCE_S)
    late_views: list[int] = []
    for serial in range(ROUNDS):
        data = frame(serial % 251)
        buffer = outbound.acquire_buffer("decode", len(data), PATIENCE_S)
        with memoryview(buffer) as view:
            view[:] = data
        sent, exporting = threading.Event(), threading.Event()

        def export(buffer=buffer, sent=sent, exporting=exporting, serial=serial):
            for _ in range(EXPORTS_PER_ROUND):
                try:
                    view = memoryview(buffer)
                except BufferError:
                    break
                if sent.is_set():
                    late_views.append(serial)
                view.release()
                exporting.set()
            exporting.set()

        exporter = threading.Thread(target=export, daemon=True)
        exporter.start()
        exporting.wait(PATIENCE_S)
        ticket = send_when_no_view_is_held(outbound, buffer)
        sent.set()
        exporter.join(PATIENCE_S)
        ticket.wait(PATIENCE_S)
        assert bytes(inbound.receive(PATIENCE_S)) == data
        with pytest.raises(BufferError, match="was sent"):
            memoryview(buffer)
    assert late_views == []


def send_when_no_view_is_held(outbound: Outbound, buffer: SendBuffer) -> SendTicket:
    """Send `buffer`, trying again while a view of it is held; any other refusal fails the case."""
    deadline = time.monotonic() + PATIENCE_S
    while True:
        try:
            return outbound.send(buffer)
        except TransportError as error:
            if "views of it are held" not in str(error) or time.monotonic() > deadline:
                raise


@pytest.mark.assertion("VIEW-5")
def test_the_free_threaded_probe_refuses_to_run_with_the_gil_on():
    """The probe of the export and send race counts views held after a send, and with the GIL on the two calls are
    ordered, so it would report 0 whatever the bridge does. The bridge declares gil_used = true, so even a
    free-threaded interpreter turns the GIL back on at import unless told otherwise. On this lane's Python 3.12 the
    GIL is always on, so the probe refuses with exit 2 and reports no count. On a free-threaded interpreter the
    probe ran its rounds instead."""
    result = subprocess.run(
        [sys.executable, str(PROBE), "10"], capture_output=True, text=True, timeout=PATIENCE_S, check=False
    )
    assert (result.returncode, result.stdout) == (2, ""), result.stderr[-300:]
