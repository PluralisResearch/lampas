"""The buffer lifetime from Python, through the bridge, on every adapter. A held view keeps its frame, a written view
blocks the send, and a frame from another process arrives without a copy.

The suite drives real endpoints. In-process pipes serve the memory adapter, sockets on localhost serve TCP, TLS and
QUIC, and the cross-process case uses a peer in its own Python process.
"""

import ctypes
import gc
import socket
import subprocess
import sys
import time
import uuid

import pytest

from pluralis.contracts.frame import decode_frame, encode_frame
from pluralis.testing.corpus_values import FRAME_DECODE, FRAME_DECODE_PAYLOAD
from pluralis.transport import Inbound, Outbound, Transport, TransportError

PATIENCE_S = 10.0
QUIET_S = 0.2
ADAPTERS = ["memory", "tcp", "tls", "quic"]
SOCKET_ADAPTERS = ["tcp", "quic"]


def bind_address(adapter: str) -> str:
    """A fresh address for an endpoint of `adapter`."""
    return f"endpoint-{uuid.uuid4().hex}" if adapter == "memory" else "127.0.0.1:0"


def link(adapter: str, *, decode_window: int) -> tuple[Transport, Transport, Outbound, Inbound]:
    """Two endpoints and the link between them; the endpoints are returned so they outlive the link."""
    sender = Transport(adapter, bind_address(adapter))
    receiver = Transport(adapter, bind_address(adapter), decode_window=decode_window)
    if adapter == "tls":
        receiver.expect(sender.address)
    outbound = sender.open(receiver.address, PATIENCE_S)
    inbound = receiver.accept(PATIENCE_S)
    return sender, receiver, outbound, inbound


def frame(fill: int) -> bytes:
    """A whole frame v1 message whose payload is 384 bytes of `fill`."""
    return encode_frame(FRAME_DECODE, bytes([fill]) * len(FRAME_DECODE_PAYLOAD))


def send(outbound: Outbound, data: bytes) -> None:
    """Fill a send buffer through a view, release the view, send, and wait until the bytes are written."""
    buffer = outbound.acquire_buffer("decode", len(data), PATIENCE_S)
    with memoryview(buffer) as view:
        view[:] = data
    outbound.send(buffer).wait(PATIENCE_S)


def wait_for_limit(outbound: Outbound, limit: int) -> int:
    """The decode credit limit once it reaches `limit`, or as it stands when the patience runs out."""
    deadline = time.monotonic() + PATIENCE_S
    while outbound.credit("decode")[0] < limit and time.monotonic() < deadline:
        time.sleep(0.001)
    return outbound.credit("decode")[0]


class _PyBuffer(ctypes.Structure):
    _fields_ = (
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.c_void_p),
        ("strides", ctypes.c_void_p),
        ("suboffsets", ctypes.c_void_p),
        ("internal", ctypes.c_void_p),
    )


def exported_address(exporter: object) -> int:
    """The address an object's buffer protocol exports, read through the C API as a consumer of the buffer sees it."""
    view = _PyBuffer()
    get_buffer = ctypes.pythonapi.PyObject_GetBuffer
    get_buffer.argtypes = (ctypes.py_object, ctypes.POINTER(_PyBuffer), ctypes.c_int)
    assert get_buffer(exporter, ctypes.byref(view), 0) == 0
    try:
        return int(view.buf)
    finally:
        ctypes.pythonapi.PyBuffer_Release(ctypes.byref(view))


@pytest.mark.assertion("VIEW-1")
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_held_view_keeps_its_frame_bytes_and_its_credit(adapter):
    """A view held after the frame object is deleted and collected keeps the frame's bytes while later frames pass
    through the same pool, its buffer counts as out, and its credit returns only when the view is released; a bridge
    that let the buffer go with the object would hand a view of recycled memory to the engine."""
    _sender, _receiver, outbound, inbound = link(adapter, decode_window=2)
    send(outbound, frame(0xA1))
    received = inbound.receive(PATIENCE_S)
    view = memoryview(received)
    del received
    gc.collect()
    for fill in range(0xB0, 0xB8):
        send(outbound, frame(fill))
        assert bytes(inbound.receive(PATIENCE_S)) == frame(fill)
    assert bytes(view) == frame(0xA1)
    assert inbound.buffers_out("decode") >= 1
    # why: a window of 2 frames and 8 frames consumed give a limit of 10 while the held frame is unconsumed
    assert wait_for_limit(outbound, 10) == 10
    time.sleep(QUIET_S)
    assert outbound.credit("decode")[0] == 10
    view.release()
    assert wait_for_limit(outbound, 11) == 11


@pytest.mark.assertion("VIEW-1")
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_held_view_outlives_its_closed_link(adapter):
    """A view taken before the link closes still reads the frame's bytes after both sides are closed; a bridge that
    freed received buffers with the link would leave the engine reading freed memory."""
    _sender, _receiver, outbound, inbound = link(adapter, decode_window=2)
    send(outbound, frame(0xC4))
    view = memoryview(inbound.receive(PATIENCE_S))
    inbound.close(PATIENCE_S)
    outbound.close(PATIENCE_S)
    gc.collect()
    assert bytes(view) == frame(0xC4)
    view.release()


@pytest.mark.assertion("VIEW-2")
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_send_buffer_with_a_held_view_is_refused_until_the_view_is_released(adapter):
    """`send` refuses a buffer while a writable view of it is held, accepts it once the view is released, and
    afterwards refuses a new view; otherwise Python could change bytes the transport is writing."""
    _sender, _receiver, outbound, inbound = link(adapter, decode_window=2)
    data = frame(0x5E)
    buffer = outbound.acquire_buffer("decode", len(data), PATIENCE_S)
    view = memoryview(buffer)
    view[:] = data
    with pytest.raises(TransportError, match="views of it are held"):
        outbound.send(buffer)
    view.release()
    outbound.send(buffer).wait(PATIENCE_S)
    with pytest.raises(BufferError, match="was sent"):
        memoryview(buffer)
    assert bytes(inbound.receive(PATIENCE_S)) == data


PEER = """
import sys
from pluralis.contracts.frame import encode_frame
from pluralis.testing.corpus_values import FRAME_DECODE, FRAME_DECODE_PAYLOAD
from pluralis.transport import Transport

adapter, address = sys.argv[1], sys.argv[2]
endpoint = Transport(adapter, "127.0.0.1:0")
outbound = endpoint.open(address, 10.0)
for fill in (0x11, 0x22, 0x33):
    data = encode_frame(FRAME_DECODE, bytes([fill]) * len(FRAME_DECODE_PAYLOAD))
    buffer = outbound.acquire_buffer("decode", len(data), 10.0)
    with memoryview(buffer) as view:
        view[:] = data
    outbound.send(buffer).wait(10.0)
outbound.close(10.0)
"""


@pytest.mark.assertion("VIEW-3")
@pytest.mark.parametrize("adapter", SOCKET_ADAPTERS)
def test_a_frame_from_a_peer_process_arrives_without_a_copy(adapter):
    """Frames sent by another process arrive as views whose exported address is the receive buffer itself, and decode
    with the contracts' decoder; a bridge that copied each frame into a Python bytes object would cost a copy per hop
    and show another address."""
    receiver = Transport(adapter, bind_address(adapter))
    peer = subprocess.Popen([sys.executable, "-c", PEER, adapter, receiver.address])
    try:
        inbound = receiver.accept(PATIENCE_S)
        for fill in (0x11, 0x22, 0x33):
            received = inbound.receive(PATIENCE_S)
            assert exported_address(received) == received.buffer_address
            with memoryview(received) as view:
                decoded = decode_frame(view)
                header, payload = decoded.header, bytes(decoded.payload)
                del decoded
            assert header == FRAME_DECODE
            assert payload == bytes([fill]) * len(FRAME_DECODE_PAYLOAD)
        assert peer.wait(timeout=PATIENCE_S) == 0
        with pytest.raises(TransportError, match="closed"):
            inbound.receive(PATIENCE_S)
    finally:
        peer.kill()
        peer.wait()


SILENT_PEER = """
import sys, time
from pluralis.contracts.frame import encode_frame
from pluralis.testing.corpus_values import FRAME_DECODE, FRAME_DECODE_PAYLOAD
from pluralis.transport import Transport

endpoint = Transport("quic", "127.0.0.1:0")
outbound = endpoint.open(sys.argv[1], 10.0)
data = encode_frame(FRAME_DECODE, FRAME_DECODE_PAYLOAD)
buffer = outbound.acquire_buffer("decode", len(data), 10.0)
with memoryview(buffer) as view:
    view[:] = data
outbound.send(buffer).wait(10.0)
time.sleep(60)
"""


@pytest.mark.assertion("IROH-1")
def test_a_quic_peer_killed_without_closing_is_detected_by_the_idle_timeout():
    """A peer process killed while its link is open sends no close; the QUIC link must close within the production
    idle timeout of 3 s, not noq's default of 30 s, or a dead stage would hold its ring for half a minute."""
    receiver = Transport("quic", bind_address("quic"))
    peer = subprocess.Popen([sys.executable, "-c", SILENT_PEER, receiver.address])
    try:
        inbound = receiver.accept(PATIENCE_S)
        assert bytes(inbound.receive(PATIENCE_S)) == encode_frame(FRAME_DECODE, FRAME_DECODE_PAYLOAD)
        peer.kill()
        peer.wait()
        killed = time.monotonic()
        with pytest.raises(TransportError, match="closed"):
            inbound.receive(30.0)
        assert time.monotonic() - killed < 6.0
    finally:
        peer.kill()
        peer.wait()


@pytest.mark.assertion("PEER-1")
def test_an_accepted_quic_link_names_its_dialler_and_reports_its_close():
    """The accepting side sees the dialling endpoint's id, which the QUIC handshake authenticated, and a closed link
    reports why; without the id a stage could not refuse a link from a node outside its manifest."""
    sender = Transport("quic", bind_address("quic"))
    receiver = Transport("quic", bind_address("quic"))
    outbound = sender.open(receiver.address, PATIENCE_S)
    inbound = receiver.accept(PATIENCE_S)
    assert inbound.peer == sender.address.split("@", 1)[0]
    assert (outbound.closed, inbound.closed) == (None, None)
    outbound.close(PATIENCE_S)
    with pytest.raises(TransportError, match="closed"):
        inbound.receive(PATIENCE_S)
    assert inbound.closed == ("peer", "none")


@pytest.mark.assertion("TLS-19")
def test_a_tls_endpoint_reports_each_refusal_by_reason_source_and_count():
    """A TLS endpoint expecting a key at 127.0.0.1 counts two plaintext connections from there as one entry,
    `handshake_failed` from 127.0.0.1 twice, and no other adapter reports any; a bridge that dropped the record or
    reset it on each read would hide a stranger's handshakes from the stage's events."""
    sender = Transport("tls", "127.0.0.1:0")
    receiver = Transport("tls", "127.0.0.1:0")
    receiver.expect(sender.address)
    host, port = receiver.address.split("@")[1].rsplit(":", 1)
    for _ in range(2):
        with socket.create_connection((host, int(port)), timeout=PATIENCE_S) as plain:
            plain.sendall(b"LMPL" + bytes(20))
            plain.settimeout(PATIENCE_S)
            while plain.recv(4096):
                pass
    deadline = time.monotonic() + PATIENCE_S
    while receiver.refusals() != [("handshake_failed", "127.0.0.1", 2)] and time.monotonic() < deadline:
        time.sleep(0.01)

    assert receiver.refusals() == [("handshake_failed", "127.0.0.1", 2)]
    assert Transport("tcp", "127.0.0.1:0").refusals() == []
