"""The UDP probe of ring placement's host check (PLACE-8): a datagram passes only when its echo comes back from the
address and port it was sent to, as a QUIC dialler needs.
"""

import socket
import threading
from collections.abc import Iterator

import pytest

from pluralis.cli.udp_probe import echoes


@pytest.fixture
def echo() -> Iterator[tuple[socket.socket, socket.socket]]:
    """Two UDP sockets on localhost: the probe's target and another port of the same host."""
    target = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    other = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    target.bind(("127.0.0.1", 0))
    other.bind(("127.0.0.1", 0))
    yield target, other
    target.close()
    other.close()


def answer(receive: socket.socket, send: socket.socket) -> threading.Thread:
    """A thread that waits for one datagram on `receive` and sends it back to its sender from `send`."""

    def run() -> None:
        receive.settimeout(5.0)
        data, sender = receive.recvfrom(64)
        send.sendto(data, sender)

    thread = threading.Thread(target=run)
    thread.start()
    return thread


@pytest.mark.unit
@pytest.mark.assertion("PLACE-8")
@pytest.mark.parametrize(("from_target", "expected"), [(True, True), (False, False)], ids=["same-port", "other-port"])
def test_a_box_passes_the_udp_probe_only_when_it_answers_from_the_address_it_was_sent_to(echo, from_target, expected):
    """A datagram echoed from the probed address and port passes; the same echo sent from another port of the host,
    as a box whose answers leave through another mapping sends it, fails, since a QUIC dialler drops such an answer
    during its handshake. A probe that accepts any answer would place a stage on a box no peer can dial."""
    target, other = echo
    thread = answer(target, target if from_target else other)
    assert echoes(target.getsockname(), tries=1, wait_s=2.0) is expected
    thread.join()


@pytest.mark.unit
@pytest.mark.assertion("PLACE-8")
def test_a_box_that_never_answers_fails_the_probe(echo):
    """A forwarded port with nothing answering fails the probe once its tries are spent."""
    target, _ = echo
    assert echoes(target.getsockname(), tries=2, wait_s=0.02) is False
