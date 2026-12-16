"""The transport's fixed buffers from Python, through the bridge, on every adapter. Each link side lends only the
buffers it reports, in place for the link's life, and a send buffer is lent zeroed.

An engine on a GPU page-locks each reported region once when a link opens and copies frames straight between the GPU
and the buffers, so the regions are the contract it relies on.
"""

import itertools
import uuid
from typing import Literal

import pytest

from pluralis.contracts.frame import encode_frame
from pluralis.testing.corpus_values import FRAME_DECODE, FRAME_DECODE_PAYLOAD
from pluralis.transport import Inbound, Outbound, Transport

PATIENCE_S = 10.0
ADAPTERS = ["memory", "tcp", "quic"]
# units: bytes; the production frame bounds (`PRODUCTION` in `config.rs`), 2 MiB a decode frame and 16 MiB a prefill
# frame, and the 64 KiB unit every buffer starts on and spans whole multiples of (`BUFFER_ALIGN` in `buffers.rs`)
DECODE_BOUND = 2 * 1024 * 1024
PREFILL_BOUND = 16 * 1024 * 1024
BUFFER_ALIGN = 64 * 1024


def bind_address(adapter: str) -> str:
    """A fresh address for an endpoint of `adapter`."""
    return f"endpoint-{uuid.uuid4().hex}" if adapter == "memory" else "127.0.0.1:0"


def link(adapter: str, *, decode_window: int, prefill_window: int) -> tuple[Transport, Transport, Outbound, Inbound]:
    """Two endpoints with the same windows and the link between them; the endpoints outlive the link."""
    sender = Transport(adapter, bind_address(adapter), decode_window=decode_window, prefill_window=prefill_window)
    receiver = Transport(adapter, bind_address(adapter), decode_window=decode_window, prefill_window=prefill_window)
    outbound = sender.open(receiver.address, PATIENCE_S)
    inbound = receiver.accept(PATIENCE_S)
    return sender, receiver, outbound, inbound


def frame(fill: int) -> bytes:
    """The golden decode frame with its 384-byte payload all `fill`."""
    return encode_frame(FRAME_DECODE, bytes([fill]) * len(FRAME_DECODE_PAYLOAD))


def bound_frame(length: int, fill: int) -> bytes:
    """A whole frame v1 message of `length` bytes, the golden decode frame's head and then `fill`; the transport reads
    only its prefix."""
    head = len(encode_frame(FRAME_DECODE, b""))
    return encode_frame(FRAME_DECODE, bytes([fill]) * (length - head))


def passes(
    outbound: Outbound, inbound: Inbound, priority: Literal["decode", "prefill"], data: bytes
) -> tuple[int, int]:
    """Send `data` on `priority` and receive it; the send buffer's address and the received frame's."""
    buffer = outbound.acquire_buffer(priority, len(data), PATIENCE_S)
    with memoryview(buffer) as view:
        view[:] = data
    sent_at = buffer.buffer_address
    outbound.send(buffer).wait(PATIENCE_S)
    return sent_at, inbound.receive(PATIENCE_S).buffer_address


@pytest.mark.assertion("POOL-2")
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_every_buffer_a_link_lends_starts_one_of_its_fixed_regions(adapter):
    """Each side of a link with windows of 2 decode frames and 1 prefill frame reports two regions of the decode bound,
    then one of the prefill bound, each on a 64 KiB boundary and none overlapping another; every send buffer and
    received frame, of the golden frame's length and of each bound, starts one of its side's regions of its priority,
    and the regions stay the same. An engine page-locks the regions once when the link opens, so a buffer outside them,
    or one that moved or grew, would carry frames through memory it never locked."""
    _sender, _receiver, outbound, inbound = link(adapter, decode_window=2, prefill_window=1)
    sent_regions, received_regions = outbound.buffer_regions(), inbound.buffer_regions()
    small_sent, small_received = passes(outbound, inbound, "decode", frame(0x3C))
    decode_sent, decode_received = passes(outbound, inbound, "decode", bound_frame(DECODE_BOUND, 0x3D))
    prefill_sent, prefill_received = passes(outbound, inbound, "prefill", bound_frame(PREFILL_BOUND, 0x3E))
    sent_decode_starts = {sent_regions[0][0], sent_regions[1][0]}
    received_decode_starts = {received_regions[0][0], received_regions[1][0]}
    spans = sorted(sent_regions + received_regions)
    assert [length for _address, length in sent_regions] == [DECODE_BOUND, DECODE_BOUND, PREFILL_BOUND]
    assert [length for _address, length in received_regions] == [DECODE_BOUND, DECODE_BOUND, PREFILL_BOUND]
    assert [address % BUFFER_ALIGN for address, _length in spans] == [0] * 6
    assert [start + length <= after for (start, length), (after, _) in itertools.pairwise(spans)] == [True] * 5
    assert (small_sent in sent_decode_starts, decode_sent in sent_decode_starts, prefill_sent) == (
        True,
        True,
        sent_regions[2][0],
    )
    assert (small_received in received_decode_starts, decode_received in received_decode_starts, prefill_received) == (
        True,
        True,
        received_regions[2][0],
    )
    assert (outbound.buffer_regions(), inbound.buffer_regions()) == (sent_regions, received_regions)


@pytest.mark.assertion("FILL-1")
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_send_buffer_is_lent_zeroed_after_a_frame_filled_it(adapter):
    """With one decode buffer, after a frame whose payload is 0xFF passes, the next acquire of the frame's length lends
    the same buffer with every byte zero. The buffer keeps an earlier frame's bytes in place between frames, so a
    filler that skipped a byte would send them on."""
    _sender, _receiver, outbound, inbound = link(adapter, decode_window=1, prefill_window=1)
    data = frame(0xFF)
    first_at, _received_at = passes(outbound, inbound, "decode", data)
    again = outbound.acquire_buffer("decode", len(data), PATIENCE_S)
    with memoryview(again) as view:
        lent = bytes(view)
    assert (again.buffer_address, lent) == (first_at, bytes(len(data)))
