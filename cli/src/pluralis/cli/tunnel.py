"""The link from the laptop to a served ring's endpoint: `ssh -N -L 127.0.0.1:PORT:127.0.0.1:API_PORT` to the tail over
the box's own key, with the run's own known-hosts file and the options every call to a rented box takes
(`box.SSH_OPTIONS`) but the one that clears forwardings, so the laptop only dials out and forwards one local port bound
to 127.0.0.1. A tunnel that drops is opened again at the next look (`Tunnel.kept`) without touching the ring. The
tunnel runs in a session of its own, so ^C at the terminal reaches the command, whose teardown closes it, and never the
tunnel first; each process it starts is handed to `opened`, so the run's holder record names its group for `down` to
end (`runs.write_holder`).
"""

import socket
import subprocess
import time
from collections.abc import Callable
from typing import Final, Self

from pluralis.cli import stops
from pluralis.cli.box import KEY_FILE, SSH_OPTIONS, Box

LOOPBACK: Final = "127.0.0.1"
# why: the local port the endpoint is offered on when it's free, the one the CLI's examples show
PREFERRED_PORT: Final = 8400
# why: the option every other call keeps, which would clear the one forwarding the tunnel exists for
CLEARED: Final = "ClearAllForwardings=yes"
# units: seconds a closing tunnel has to end before it's killed
CLOSE_S: Final = 5.0
# units: seconds between the looks at a tunnel that is opening, and the connect each look tries
READY_LOOK_S: Final = 0.2


def free_port(preferred: int = PREFERRED_PORT) -> int:
    """`preferred` when nothing on 127.0.0.1 holds it, else a port the kernel gives."""
    return _bound(preferred) or _bound(0) or preferred


def _bound(asked: int) -> int | None:
    """The port a socket on 127.0.0.1 binds when it asks for `asked`, 0 for the kernel's pick; None when it can't."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:  # boundary: the local port may be taken
            probe.bind((LOOPBACK, asked))
        except OSError:
            return None
        return int(probe.getsockname()[1])


def options() -> list[str]:
    """`box.SSH_OPTIONS` without the pair that clears forwardings, with the one that fails the tunnel when its
    forwarding can't bind."""
    kept: list[str] = []
    words = list(SSH_OPTIONS)
    for index, word in enumerate(words):
        if word == CLEARED or (word == "-o" and index + 1 < len(words) and words[index + 1] == CLEARED):
            continue
        kept.append(word)
    return [*kept, "-o", "ExitOnForwardFailure=yes"]


class Tunnel:
    """One local port forwarded to the endpoint on the tail, over the tail's own key, each tunnel process's pid, the
    leader of its own process group, given to `opened` as it starts."""

    def __init__(self, box: Box, api_port: int, local_port: int, *, opened: Callable[[int], object]) -> None:
        self.box = box
        self.api_port = api_port
        self.local_port = local_port
        self._on_open = opened
        self._process: subprocess.Popen[bytes] | None = None
        self.opened = 0

    @property
    def url(self) -> str:
        """The endpoint's base URL on this machine, as an OpenAI client takes it."""
        return f"http://localhost:{self.local_port}/v1"

    def argv(self) -> list[str]:
        """The tunnel's ssh command line."""
        key, known = self.box.run_dir / KEY_FILE, self.box.run_dir / "known_hosts"
        forward = f"{LOOPBACK}:{self.local_port}:{LOOPBACK}:{self.api_port}"
        return [
            "ssh",
            "-i",
            str(key),
            "-o",
            f"UserKnownHostsFile={known}",
            *options(),
            "-p",
            str(self.box.port),
            "-N",
            "-L",
            forward,
            f"root@{self.box.host}",
        ]

    def __enter__(self) -> Self:
        """The tunnel, opened (`kept`)."""
        self.kept()
        return self

    def __exit__(self, *_: object) -> None:
        """Close the tunnel however its block ends."""
        self.close()

    def ready(self, *, give_up_s: float) -> bool:
        """Whether the tunnel forwards: its local port takes a connection, which ssh binds only once it has logged in,
        before `give_up_s` on the monotonic clock; False once the tunnel's ssh ends first or the time runs out."""
        while time.monotonic() < give_up_s:
            if self._process is None or self._process.poll() is not None:
                return False
            try:  # boundary: the local port refuses until ssh has bound it
                socket.create_connection((LOOPBACK, self.local_port), timeout=READY_LOOK_S).close()
            except OSError:
                stops.pause(READY_LOOK_S)
                continue
            return True
        return False

    def kept(self) -> bool:
        """Open the tunnel when it isn't running, the first time or after it dropped; whether it was running."""
        if self._process is not None and self._process.poll() is None:
            return True
        self._process = subprocess.Popen(  # noqa: S603  # why: ssh with a list of arguments, no shell
            self.argv(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.opened += 1
        self._on_open(self._process.pid)
        return False

    def close(self) -> None:
        """End the tunnel, killed when it doesn't end within CLOSE_S."""
        process, self._process = self._process, None
        if process is None:
            return
        process.terminate()
        try:  # boundary: a tunnel that doesn't end when asked is killed
            process.wait(CLOSE_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
