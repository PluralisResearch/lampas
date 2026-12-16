"""The TCP listener's failures, in a process of their own. Descriptor exhaustion closes the endpoint by name.

The endpoint lives in a child process that lowers its own descriptor limit and fills every descriptor left, so the
listener's next accept fails with EMFILE while the test's own process is untouched.
"""

import contextlib
import socket
import subprocess
import sys
import textwrap

import pytest

PATIENCE_S = 10.0

EXHAUSTED = textwrap.dedent(
    """
    import resource, sys
    from pluralis.transport import Transport, TransportError

    endpoint = Transport("tcp", "127.0.0.1:0")
    print(endpoint.address, flush=True)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(soft, 256), hard))
    filler = []
    try:
        while True:
            filler.append(open("/dev/null", "rb"))
    except OSError:
        pass
    print("full", flush=True)
    sys.stdin.readline()
    try:
        endpoint.accept(5.0)
        outcome = "accepted"
    except (TransportError, TimeoutError) as error:
        outcome = f"{type(error).__name__}: {error}"
    for handle in filler:
        handle.close()
    print(outcome, flush=True)
    """
)


@pytest.mark.assertion("TCP-4")
def test_a_listener_out_of_descriptors_closes_its_endpoint_by_name():
    """With every descriptor of its process in use, the listener's accept fails with EMFILE for a waiting
    connection. The endpoint stops accepting, and `accept` names the listener's failure, instead of retrying the
    same error in a loop no caller ever sees while every `accept` waits out its timeout."""
    with subprocess.Popen(
        [sys.executable, "-c", EXHAUSTED], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as child:
        try:
            assert child.stdout is not None
            assert child.stdin is not None
            address = child.stdout.readline().strip()
            assert child.stdout.readline().strip() == "full"
            host, port = address.rsplit(":", 1)
            with contextlib.ExitStack() as held:
                # why: the listener fails on this connection and closes, which resets it; on a loaded host the reset
                # can land before connect returns, and that reset is the failure this case waits for
                with contextlib.suppress(ConnectionResetError):
                    held.enter_context(socket.create_connection((host, int(port)), timeout=PATIENCE_S))
                child.stdin.write("go\n")
                child.stdin.flush()
                outcome = child.stdout.readline().strip()
            assert child.wait(timeout=PATIENCE_S) == 0
        finally:
            child.kill()
    assert outcome.startswith("TransportError: "), outcome
    assert "listener" in outcome, outcome
    assert "os error 24" in outcome, outcome
