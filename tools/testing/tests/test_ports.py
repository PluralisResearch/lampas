"""The test kit's port allocator (`pluralis.testing.fixtures.unused_port`), which names the ports a test's boxes bind
before their servers start."""

import contextlib
import socket
from collections.abc import Callable

import pytest

from pluralis.testing.fixtures import SLOT_PORTS


@pytest.mark.unit
@pytest.mark.assertion("PORTS-1")
def test_a_test_is_never_given_a_port_it_named_however_many_of_its_slots_ports_are_held(
    unused_port: Callable[[], int],
):
    """A test names a port, then a slot's worth more, each held as a box's server holds its port once it binds, so
    the slot has no free port left that the test hasn't named: every port comes once, the first never again. An
    allocator that went round its slot into a port named but not yet bound would give two boxes one port, and the
    second box's bind would fail, as b1's UDP echo did in the merge queue's host check once 39 of its slot's 100 ports
    were held."""
    first = unused_port()
    with contextlib.ExitStack() as stack:
        later = [_held(stack, unused_port()) for _ in range(SLOT_PORTS)]

    assert len({first, *later}) == 1 + SLOT_PORTS


def _held(stack: contextlib.ExitStack, port: int) -> int:
    """`port`, bound on every address by a TCP socket that `stack` closes, as a box's server holds it."""
    sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
    sock.bind(("0.0.0.0", port))  # noqa: S104  # why: a box's servers bind every address, as the allocator checks
    return port
