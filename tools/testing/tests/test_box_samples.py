"""The box sampler run as its stage's script runs it, `python -m pluralis.testing.box_samples`, on this machine's own
host and network, into a real file (SAMPLES-1 to SAMPLES-3). Its PATH holds no nvidia-smi, as a CPU ring's box doesn't,
so the cards are missing on any machine, and ss only where a test puts it there. Nothing of ours is faked.
"""

import itertools
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import msgspec
import pytest

from pluralis.cli import part_bytes
from pluralis.testing.box_samples import LEAST_BYTES, SAMPLING, Ended, Sample, Started

# units: seconds between two lines in the first run, short so its lines take under a second
INTERVAL_S = 0.1
# units: bytes sent over localhost while the sampler runs, far above what anything else here sends there meanwhile
LOOPBACK_BYTES = 8 * 2**20
# units: seconds a run may take to write the lines a test waits for, far past them on a loaded machine
WITHIN_S = 10.0
# why: a ring port no connection here uses
RING_PORT = "40003"
# units: segments. Linux's initial window (TCP_INIT_CWND, include/net/tcp.h), the least a connection's window holds
INITIAL_WINDOW = 10
# why: the TCP settings a sampler's first line records, each also a file of the kernel's under KERNEL_TCP
SETTINGS = ("tcp_rmem", "tcp_wmem", "tcp_rto_min_us", "tcp_congestion_control", "tcp_slow_start_after_idle")
KERNEL_TCP = Path("/proc/sys/net/ipv4")


def started(out: Path, tmp_path: Path, *options: str, tools: tuple[str, ...] = ()) -> subprocess.Popen[bytes]:
    """The sampler into `out`, its PATH a folder holding `tools` alone, so the box has no nvidia-smi."""
    folder = tmp_path / "tools"
    folder.mkdir(exist_ok=True)
    for tool in tools:
        found = shutil.which(tool)
        assert found is not None, f"no {tool} on this machine's PATH"
        (folder / tool).symlink_to(found)
    command = [sys.executable, "-m", "pluralis.testing.box_samples", "--out", str(out), *options]
    return subprocess.Popen(command, env={**os.environ, "PATH": str(folder)})


def kernel_words(name: str) -> list[str]:
    """A TCP setting's words as the kernel's own file holds them, none where the kernel has no such file."""
    path = KERNEL_TCP / name
    return path.read_text().split() if path.exists() else []


def recorded_words(value: list[int] | int | str | None) -> list[str]:
    """A setting as the first line recorded it, as words: each bound of a list, a lone value, or none for None."""
    match value:
        case None:
            return []
        case list():
            return [str(bound) for bound in value]
        case _:
            return [str(value)]


def lines(out: Path) -> list[bytes]:
    """Every line of the samples file, none before the sampler made it."""
    return out.read_bytes().splitlines() if out.exists() else []


def decoded(lines: list[bytes]) -> tuple[Started, list[Sample], Ended]:
    """`lines` as the line that starts them, the samples, each its own type, then the line that ends them."""
    first, *samples, last = lines
    return (
        msgspec.json.decode(first, type=Started),
        [msgspec.json.decode(line, type=Sample) for line in samples],
        msgspec.json.decode(last, type=Ended),
    )


def waited_for(out: Path, count: int) -> None:
    """Return once the samples file holds `count` lines, or fail past WITHIN_S."""
    deadline = time.monotonic() + WITHIN_S
    while len(lines(out)) < count:
        assert time.monotonic() < deadline, f"{out} held fewer than {count} lines after {WITHIN_S} s"
        time.sleep(INTERVAL_S / 4)


def drained(receiver: socket.socket) -> None:
    """Read the connection to its end."""
    while receiver.recv(2**16):
        pass


def received(receiver: socket.socket, count: int) -> None:
    """Read `count` bytes from the connection and leave it open."""
    while count > 0 and (chunk := receiver.recv(2**16)):
        count -= len(chunk)


def sent_over_localhost(count: int) -> None:
    """Send `count` bytes over a TCP connection on localhost, read to their end on the other side."""
    with socket.create_server(("127.0.0.1", 0)) as server, socket.create_connection(server.getsockname()) as sender:
        receiver, _ = server.accept()
        with receiver:
            reader = threading.Thread(target=drained, args=(receiver,))
            reader.start()
            sender.sendall(bytes(count))
            sender.shutdown(socket.SHUT_WR)
            reader.join(timeout=WITHIN_S)


@pytest.mark.model
@pytest.mark.assertion("SAMPLES-1")
def test_a_box_is_sampled_once_an_interval_its_missing_card_said_and_ended_by_term(tmp_path):
    """The sampler at a tenth of a second, given a ring port: once its first sample is written, 8 MiB cross localhost,
    then four more samples, then TERM: exit 0; the first line names the ring port; each sample a tenth of a second
    after the one before; every sample's cards and connections None and missing because the box has neither
    nvidia-smi nor ss; each line's CPU share within 0 and 100 and its available memory within its total; some
    interface's received bytes up by at least the 8 MiB from the first sample to the last; and the file's last line
    ends it on TERM. A sampler that drifts or writes a tick twice, fills in a card or a connection it has no reading
    of, reads no interface's counters, or never ends its file, fails."""
    out = tmp_path / "samples.jsonl"
    sampler = started(out, tmp_path, "--interval-s", str(INTERVAL_S), "--port", RING_PORT)
    waited_for(out, 2)
    sent_over_localhost(LOOPBACK_BYTES)
    waited_for(out, 6)
    sampler.send_signal(signal.SIGTERM)
    status = sampler.wait(timeout=WITHIN_S)
    begun, samples, last = decoded(lines(out))
    stamps = [datetime.fromisoformat(sample.ts).timestamp() for sample in samples]
    gaps = [later - earlier for earlier, later in itertools.pairwise(stamps)]
    first, final = samples[0].interfaces, samples[-1].interfaces
    risen = max(final[name].received_bytes - first[name].received_bytes for name in first.keys() & final.keys())
    missing = {
        (sample.cards, sample.cards_missing, sample.connections, sample.connections_missing) for sample in samples
    }

    assert status == 0
    assert begun.ring_ports == [int(RING_PORT)]
    assert gaps == pytest.approx([INTERVAL_S] * len(gaps), abs=INTERVAL_S / 2)
    assert missing == {(None, "no nvidia-smi on this box", None, "no ss on this box")}
    assert all(0 <= sample.host.cpu_busy_pct <= 100 for sample in samples)
    assert all(0 < sample.host.memory_available_bytes <= sample.host.memory_total_bytes for sample in samples)
    assert risen >= LOOPBACK_BYTES
    assert last == Ended(ts=last.ts, why="TERM")


@pytest.mark.model
@pytest.mark.assertion("SAMPLES-2")
def test_a_samples_file_never_passes_its_bound_and_its_sampler_ends_there_by_itself(tmp_path):
    """The sampler at a hundredth of a second into a file bound at LEAST_BYTES, appended to after a line already
    there: it exits 0 by itself; the file is at most the bound, every line whole; the earlier line is kept; at least
    one sample came after it; and the last line ends the file at its bound. A sampler that writes past its bound, cuts
    a line, truncates the file, or runs on once full, fails."""
    out = tmp_path / "samples.jsonl"
    earlier = msgspec.json.encode(Ended(ts="2026-01-01T00:00:00.000000+00:00", why="an earlier part")) + b"\n"
    out.write_bytes(earlier)
    sampler = started(out, tmp_path, "--interval-s", "0.01", "--max-bytes", str(LEAST_BYTES))
    status = sampler.wait(timeout=WITHIN_S)
    kept, *rest = lines(out)
    _, samples, last = decoded(rest)

    assert status == 0
    assert out.stat().st_size <= LEAST_BYTES
    assert kept + b"\n" == earlier
    assert samples
    assert last == Ended(ts=last.ts, why=f"the file reached its bound of {LEAST_BYTES} bytes")


@pytest.mark.unit
@pytest.mark.assertion("REPRODUCE-10")
def test_a_parts_records_are_bounded_by_the_samplers_own_bound_on_a_stages_samples():
    """The CLI bounds a part's records by each stage's samples file at no less than the sampler's own bound
    (`part_bytes`), which it can't import; a sampler bound past the CLI's would have a long part's records refused on
    the laptop."""
    assert SAMPLING.max_bytes <= part_bytes.SAMPLES_BYTES


@pytest.mark.model
@pytest.mark.assertion("SAMPLES-3")
@pytest.mark.skipif(sys.platform != "linux", reason="ss reads Linux's socket table through sock_diag")
def test_each_sample_lists_the_ring_ports_connections_and_the_first_line_the_boxs_tcp_settings(tmp_path):
    """The sampler at a tenth of a second given one ring port, its PATH holding ss alone, while 8 MiB cross a
    connection to that port and a connection to another port stays open: exit 0 on TERM; the first line names the
    ring port and holds each TCP setting as the kernel's own file does, or None where it has none; the last sample
    lists both ends of the ring port's connection and nothing else, each established on the first line's controller
    with a window of at least the initial 10 segments and no flag on its timeout; and the sending end has a delivery
    rate. A sampler that lists another port's connection, misses an end, reads a field from the wrong word, flags a
    default timeout, or records a setting from the wrong file, fails."""
    out = tmp_path / "samples.jsonl"
    with socket.create_server(("127.0.0.1", 0)) as ring, socket.create_server(("127.0.0.1", 0)) as other:
        port = ring.getsockname()[1]
        sampler = started(out, tmp_path, "--interval-s", str(INTERVAL_S), "--port", str(port), tools=("ss",))
        with socket.create_connection(ring.getsockname()) as sender, socket.create_connection(other.getsockname()):
            client, server = f"127.0.0.1:{sender.getsockname()[1]}", f"127.0.0.1:{port}"
            receiver, _ = ring.accept()
            with receiver:
                reader = threading.Thread(target=received, args=(receiver, LOOPBACK_BYTES))
                reader.start()
                sender.sendall(bytes(LOOPBACK_BYTES))
                reader.join(timeout=WITHIN_S)
                waited_for(out, len(lines(out)) + 2)
                sampler.send_signal(signal.SIGTERM)
                status = sampler.wait(timeout=WITHIN_S)
    begun, samples, _ = decoded(lines(out))
    ends = {(end.local, end.peer): end for end in samples[-1].connections or []}
    sending = ends[(client, server)]
    settings = {name: recorded_words(getattr(begun, name)) for name in SETTINGS}
    named = {(end.state, end.congestion, end.rto_below_floor) for end in ends.values()}

    assert status == 0
    assert begun.ring_ports == [port]
    assert settings == {name: kernel_words(name) for name in SETTINGS}
    assert ends.keys() == {(client, server), (server, client)}
    assert named == {("ESTAB", begun.tcp_congestion_control, False)}
    assert all((end.cwnd or 0) >= INITIAL_WINDOW for end in ends.values())
    assert (sending.delivery_rate_bps or 0) > 0
