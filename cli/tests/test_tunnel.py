"""The link from the laptop to the served endpoint (UP-7): one local port on 127.0.0.1 forwarded to the tail's
endpoint over ssh, with forwarding kept on and failing the tunnel when it can't bind; ready only once that port takes a
connection, and closed with its block. A stand-in ssh on PATH binds the forwarded port as ssh does once it has
logged in, or exits at once as ssh does on a refused login, since a real ssh needs a box."""

import os
import socket
import sys
import time
from pathlib import Path

import pytest

from pluralis.cli.box import Box
from pluralis.cli.tunnel import CLEARED, LOOPBACK, Tunnel, free_port, options

LISTENING = f"""#!{sys.executable}
import socket, sys
spec = sys.argv[sys.argv.index("-L") + 1]
host, port = spec.split(":")[:2]
server = socket.socket()
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind((host, int(port)))
server.listen()
while True:
    server.accept()[0].close()
"""
REFUSED = f"#!{sys.executable}\nimport sys\nsys.exit(255)\n"


@pytest.mark.model
@pytest.mark.assertion("UP-7")
@pytest.mark.parametrize(("ssh", "ready"), [(LISTENING, True), (REFUSED, False)], ids=["logged in", "login refused"])
def test_the_tunnel_is_ready_only_once_its_local_port_forwards_and_closes_with_its_block(
    tmp_path: Path, monkeypatch, ssh, ready
):
    """The tunnel forwards 127.0.0.1's port to the tail's endpoint port with forwarding left on, and says it's ready
    once that port takes a connection; an ssh that exits first is never ready, so `up` never prints an endpoint that
    goes nowhere; and the tunnel ends with its block, so no ssh outlives the run."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "ssh").write_text(ssh, encoding="utf-8")
    (bin_dir / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join((str(bin_dir), os.environ["PATH"])))
    local = free_port(0)
    box = Box(host=LOOPBACK, port=22, run_dir=tmp_path)
    with Tunnel(box, api_port=8000, local_port=local, opened=lambda _: None) as tunnel:
        argv = tunnel.argv()
        got = tunnel.ready(give_up_s=time.monotonic() + 5.0)
    assert got == ready
    assert argv[argv.index("-L") + 1] == f"127.0.0.1:{local}:127.0.0.1:8000"
    assert CLEARED not in argv
    assert "ExitOnForwardFailure=yes" in options()
    assert tunnel.url == f"http://localhost:{local}/v1"
    with pytest.raises(ConnectionRefusedError, match="Connection refused"):
        socket.create_connection((LOOPBACK, local), timeout=1.0)


@pytest.mark.unit
@pytest.mark.assertion("UP-7")
def test_a_taken_preferred_port_gives_another_free_one():
    """When the endpoint's preferred local port is taken, the tunnel binds another the kernel gives, so a second run
    on the same laptop doesn't fail its tunnel."""
    with socket.socket() as taken:
        taken.bind((LOOPBACK, 0))
        preferred = taken.getsockname()[1]
        assert free_port(preferred) != preferred
