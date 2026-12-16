"""The box's half of ring placement against a hostile peer: the burst receiver run as a real local process, attacked
over a real localhost socket, as a peer on the public internet could attack a candidate's mapped port. The receiver
takes the burst the operator announced (its sender, its frame length and its frame count) and lives until a deadline,
so no header, count or trickle of bytes holds it past that or makes it read more than one frame. Each end of a burst
also meets a path that stops delivering, and still names its error or its count.

A receiver counts its lifetime from its own start, so a peer that connects to it can arrive after the receiver has
already stopped at its deadline, as it should, whenever this machine is slow to run the test. No case here races that
clock. A case the receiver refuses for what it sends gives it a lifetime the case never reaches and waits for the
refusal. The deadline is tested where nothing has to arrive in time: a receiver that no peer reaches, and the
receiver's wire and its burst in this process, reading from a peer it accepted before its deadline was set.
"""

import contextlib
import socket
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pluralis.cli.placement import messages, probe

HEADER = struct.Struct(">QB")
FRAME_BYTES = 1000
FRAMES = 3
LOCAL = "127.0.0.1"
# units: seconds, the lifetime of a receiver whose deadline is under test
LIFETIME_S = 0.5
# units: seconds a sender's write or a keep-warm noop may block in the stall cases, where a box's sender takes 1 s
STALL_S = 0.2
# why: 256 frames of a mebibyte, more than any kernel's largest send and receive buffers hold together (Linux tunes a
# connection's up to 4 and 6 MiB, macOS caps a socket's at 8 MiB), so a sender's write blocks before its last frame
STALLED_FRAMES = 256
# units: seconds the keep-warm case waits before its peer drains: its noop goes out KEEPWARM_S after the block opens
# and times out STALL_S later, and two more STALL_S are the noop thread's margin
NOOP_FAILED_S = probe.KEEPWARM_S + 3 * STALL_S
# units: seconds. A receiver refused for what its peer sends lives this long, which none of those cases reaches, and a
# trickle gives up after it
UNREACHED_S = 10.0
# units: seconds this test waits for a receiver to end, past every lifetime it gives one
PATIENCE_S = 20.0
# units: seconds between two bytes of a trickle, so in UNREACHED_S it sends at most 500 bytes of a 1,000-byte frame
TRICKLE_S = 0.02


def frame(sequence: int, size: int = FRAME_BYTES) -> bytes:
    """One frame as a sender writes it: its header, its sequence number and the rest of its bytes."""
    return HEADER.pack(size, ord("F")) + struct.pack(">Q", sequence) + bytes(size - 8)


def trickle(sock: socket.socket) -> None:
    """A frame's header, then one byte of its payload every TRICKLE_S, never the frame's last byte, until the receiver
    closes the connection or UNREACHED_S passes; then this side closes too."""
    give_up = time.monotonic() + UNREACHED_S
    with sock, contextlib.suppress(OSError):
        sock.sendall(HEADER.pack(FRAME_BYTES, ord("F")))
        while time.monotonic() < give_up:
            time.sleep(TRICKLE_S)
            sock.sendall(b"\0")


def receiver_command(port: int, out: Path, seconds: float) -> list[str]:
    """The box's receiver of a 1,000-byte, 3-frame burst from this machine on `port`, logging its frames into `out` and
    alive for `seconds` from its own start."""
    return [
        sys.executable,
        "-I",
        probe.__file__,
        "recv",
        "--port",
        str(port),
        "--peer",
        LOCAL,
        "--out",
        str(out),
        "--frame-bytes",
        str(FRAME_BYTES),
        "--frames",
        str(FRAMES),
        "--seconds",
        str(seconds),
    ]


@pytest.mark.model
@pytest.mark.assertion("PLACE-13")
@pytest.mark.parametrize(
    ("attack", "refusal"),
    [
        pytest.param(
            lambda sock: sock.sendall(HEADER.pack(1 << 40, ord("F")) + bytes(1 << 20)),
            "announcing",
            id="header-announcing-a-terabyte",
        ),
        pytest.param(lambda sock: sock.sendall(HEADER.pack(FRAME_BYTES, ord("X"))), "announcing", id="unknown-kind"),
        pytest.param(
            lambda sock: sock.sendall(b"".join(frame(n) for n in range(FRAMES + 1))),
            "past the 3",
            id="a-frame-past-the-announced-count",
        ),
    ],
)
def test_receiver_takes_only_the_announced_burst(tmp_path, unused_port, attack, refusal):
    """A receiver announced a 1,000-byte, 3-frame burst refuses a header announcing a terabyte or another kind before
    reading a byte of its payload, and refuses a fourth frame, each time exiting nonzero naming why. A receiver that
    trusted the length would grow its buffer until the box ran out of memory, or wait for the payload and end on the
    peer's close instead."""
    port = unused_port()
    command = receiver_command(port, tmp_path / "frames.jsonl", UNREACHED_S)

    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as receiver:
        ready = receiver.stdout.readline() if receiver.stdout else ""
        # why: the receiver closes on a refused peer, so the attack's later sends may meet a reset connection
        with socket.create_connection((LOCAL, port)) as sock, contextlib.suppress(OSError):
            attack(sock)
        _, stderr = receiver.communicate(timeout=PATIENCE_S)

    assert '"ready"' in ready
    assert receiver.returncode != 0
    assert refusal in stderr


@pytest.mark.model
@pytest.mark.assertion("PLACE-13")
def test_receiver_that_no_peer_reaches_stops_at_its_deadline(tmp_path, unused_port):
    """A receiver given a 0.5 s lifetime that no sender reaches stops by itself, exiting nonzero on its accept's
    timeout, so a box never holds the port past the burst's window. One that ignored `--seconds`, or read it in a
    larger unit, would hold the port past this test's 20 s patience."""
    command = receiver_command(unused_port(), tmp_path / "frames.jsonl", LIFETIME_S)

    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as receiver:
        ready = receiver.stdout.readline() if receiver.stdout else ""
        _, stderr = receiver.communicate(timeout=PATIENCE_S)

    assert '"ready"' in ready
    assert receiver.returncode != 0
    assert stderr.splitlines()[-1].startswith("TimeoutError")


@pytest.mark.model
@pytest.mark.assertion("PLACE-13")
def test_receiver_stops_at_its_deadline_while_a_peer_trickles_a_frame():
    """A peer that trickles a frame's bytes one at a time and never sends the last cannot keep the receiver's wire
    reading past its deadline: the read is refused as a timeout. A wire with only an idle timeout would read for as
    long as bytes came and end when the peer gave up, on the closed stream."""
    with socket.create_server((LOCAL, 0)) as listener, socket.create_connection(listener.getsockname()) as peer:
        conn, _ = listener.accept()
        # why: the deadline is set once the peer is accepted, so however late this test runs, the wire reads from a
        # peer it already holds and only its deadline can end the read
        wire = probe.Wire(LOCAL, FRAME_BYTES, time.monotonic() + LIFETIME_S)
        with ThreadPoolExecutor(1) as pool, conn:
            pool.submit(trickle, peer)
            with pytest.raises(TimeoutError, match=r"timed out|deadline passed"):
                wire.read(conn)


@pytest.mark.model
@pytest.mark.assertion("PLACE-10")
def test_a_receiver_whose_peer_goes_silent_returns_the_frames_it_logged_at_its_deadline(tmp_path):
    """A receiver of a 3-frame burst whose peer sends one frame and then nothing, its connection open, stops at its
    0.5 s deadline and returns 1 frame logged, short of the burst, which bars the edge. One that caught only a closed
    connection would raise on the deadline's timeout, and the hop, its message refused, would read as unmeasured."""
    with socket.create_server((LOCAL, 0)) as listener, socket.create_connection(listener.getsockname()) as peer:
        conn, _ = listener.accept()
        peer.sendall(frame(0))
        wire = probe.Wire(LOCAL, FRAME_BYTES, time.monotonic() + LIFETIME_S)

        taken = probe.take_burst(conn, tmp_path / "frames.jsonl", wire, FRAMES)

    assert taken["logged"] == 1


@pytest.mark.model
@pytest.mark.assertion("PLACE-10")
def test_a_sender_whose_write_stalls_prints_its_frames_so_far_and_the_timeout():
    """A sender whose writes may block STALL_S, bursting STALLED_FRAMES frames of a mebibyte back to back into a peer
    that never reads, stops at the write that blocks, exits 0 within the dial's 5 s bound and prints a connected
    sender's message with fewer frames than asked and the error `timed out`. One that caught only a closed connection
    would crash on the timeout, and the hop, its message refused, would read as unmeasured instead of barred; one that
    kept the dial's bound on its writes would wait 5 s on a stalled write, past a frame's 1 s bar."""
    with socket.create_server((LOCAL, 0)) as peer:
        port = str(peer.getsockname()[1])
        burst = ["--frames", str(STALLED_FRAMES), "--frame-bytes", str(1 << 20), "--period-s", "0", "--dial-s", "1"]
        command = [sys.executable, "-I", probe.__file__, "send", LOCAL, port, *burst, "--stall-s", str(STALL_S)]
        started = time.monotonic()
        sender = subprocess.run(command, capture_output=True, text=True, timeout=PATIENCE_S, check=False)
        elapsed = time.monotonic() - started

    sent = messages.decode(sender.returncode, sender.stdout, messages.Sent)
    assert isinstance(sent, messages.Sent)
    assert (sent.connected, sent.frames < STALLED_FRAMES, sent.error) == (True, True, "timed out")
    assert elapsed < probe.CONNECT_TIMEOUT_S


@pytest.mark.model
@pytest.mark.assertion("PLACE-10")
def test_a_keep_warm_noop_that_timed_out_is_raised_by_the_next_write():
    """The keep-warm thread's noop into a full buffer times out after STALL_S, and once the peer drains the buffer the
    next write raises that timeout instead of going out. A thread that dropped the noop's error would let the sender
    write on after a noop that may have gone out in part, and report a clean burst."""
    left, right = socket.socketpair()
    with left, right:
        left.settimeout(STALL_S)
        # why: the pair's buffers hold far less than 4 MiB, so this write times out with them full, as a sender's
        # does on a path that stopped delivering
        with contextlib.suppress(TimeoutError):
            left.sendall(bytes(1 << 22))
        with probe.KeepWarm(left) as warm:
            time.sleep(NOOP_FAILED_S)
            right.recv(1 << 22)
            with pytest.raises(TimeoutError, match="timed out"):
                warm.send(bytes(1))


@pytest.mark.model
@pytest.mark.assertion("PLACE-9")
@pytest.mark.parametrize(
    ("count", "after"), [(2, False), (1, True)], ids=["two-connects", "one-connect-after-a-warm-up"]
)
def test_a_series_of_connects_waits_its_pause_between_connects_and_none_after_its_last(count, after):
    """Two connects 0.3 s apart to a local listener take one pause, not two, and one connect measured after a warm-up
    starts a pause after it: a series ends at its last connect. A probe that slept after its last connect would hold
    every gate hop and every edge visit a pause past its connects."""
    with socket.socket() as listener:
        listener.bind((LOCAL, 0))
        listener.listen(8)
        started = time.monotonic()
        times, failures = probe.connect_times(LOCAL, listener.getsockname()[1], count, 0.3, 1.0, after=after)
        elapsed = time.monotonic() - started

    assert (len(times), failures, 0.3 <= elapsed < 0.55) == (count, [], True)
