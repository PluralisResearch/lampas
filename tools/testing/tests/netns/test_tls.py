"""The TLS adapter's cases that need a path the loopback alone doesn't give, run from the transport's own network suite
(`node/transport/crates/transport/tests/network/tls_netns.rs`): each case runs that suite's test binary, with
`--ignored` and the case's exact name, in a fresh network namespace as this process's user, where one loopback
carries both ends and its netem qdisc shapes the path between them. The lane's build steps build the binary, and
cargo names it.

A 5 ms delay each way gives the frames' case its 10 ms of round trip, and 0.1% loss each way its retransmissions; the
silent path drops every packet both ways once the case's links are open, the case and this file agreeing through two
marker files in a folder of the test's own. The keep-warm's case runs on a clean path of the same round trip over
1,500 B packets and keeps its runs in that folder, which this file copies to the lane's records.
"""

import json
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from pluralis.testing import netns
from pluralis.testing.lanes import find_root
from pluralis.testing.netns import Network

SPACE = "tls"
LOSSY = ("delay", "5ms", "loss", "0.1%")
SILENT = ("delay", "5ms", "loss", "100%")
# why: netem holds 1,000 packets by default, under the 1,268 of one V4 Pro prompt chunk's burst, so its tail drop would
# lose the decode connection's packets too; 20,000 holds what a link's two connections can have in flight
CLEAN = ("delay", "5ms", "limit", "20000")
# why: a ring hop carries 1,500 B packets, so V4 Pro's decode frame fills 239 segments; the loopback's 64 KiB packets
# would carry it in 6, inside the 10 of a restarted window, and hide the restart the keep-warm prevents
MTU = "1500"
# why: the silent case's own bounds, 9.5 s for its closes after its 30 s wait for the drop, with room for a busy runner
CASE_S = 60.0


@pytest.fixture(scope="session")
def suite() -> Path:
    """The transport's network suite, the executable cargo names for this checkout's build."""
    return netns.suite_binary(find_root(Path.cwd()))


@pytest.fixture
def space() -> Iterator[Network]:
    """A namespace with its loopback up and shaped lossy, torn down after the test."""
    network = Network.fresh()
    network.add(SPACE)
    network.inside(SPACE, "tc", "qdisc", "add", "dev", "lo", "root", "netem", *LOSSY)
    yield network
    network.close()


@pytest.fixture
def clean_space() -> Iterator[Network]:
    """A namespace whose loopback carries 1,500 B packets, shaped to 10 ms of round trip with no loss and room in
    netem's queue for every packet in flight, torn down after the test."""
    network = Network.fresh()
    network.add(SPACE)
    network.ip(SPACE, "link", "set", "dev", "lo", "mtu", MTU)
    network.inside(SPACE, "tc", "qdisc", "add", "dev", "lo", "root", "netem", *CLEAN)
    yield network
    network.close()


def case(network: Network, suite: Path, name: str, *, folder: Path | None = None) -> list[str]:
    """The command that runs the suite's case `name` alone in the namespace, with the silent case's folder if any."""
    env = [f"TLS_NETNS_DIR={folder}"] if folder else []
    return network.as_user(SPACE, ["env", *env, str(suite), "--ignored", "--exact", name, "--test-threads=1"])


def passed(done: subprocess.CompletedProcess[str], name: str) -> None:
    """Fail with the case's own output unless it ran and passed."""
    assert done.returncode == 0, f"{name} failed:\n{done.stdout[-4000:]}\n{done.stderr[-4000:]}"
    assert "1 passed" in done.stdout, f"{name} didn't run:\n{done.stdout[-4000:]}"


@pytest.mark.assertion("TLS-10")
def test_every_frame_crosses_byte_for_byte_over_a_lossy_path(space: Network, suite: Path) -> None:
    """The models' frames and both bounds cross a TLS link over 10 ms of round trip and 0.1% loss byte for byte and in
    order; a record layer that lost or reordered bytes under retransmission would pass on a clean loopback alone."""
    name = "tls_netns::tls_10__every_frame_crosses_byte_for_byte_over_a_lossy_path"

    done = subprocess.run(case(space, suite, name), capture_output=True, text=True, timeout=CASE_S, check=False)

    passed(done, name)


@pytest.mark.assertion("TLS-12")
def test_a_link_closed_inside_a_frame_over_a_lossy_path_delivers_no_part_of_it(space: Network, suite: Path) -> None:
    """A prefill connection closed inside a 1,836,419 B chunk over the lossy path delivers no part of it, with and
    without `close_notify`; loss that split the chunk's last records from the close would show here alone."""
    name = "tls_netns::tls_12__a_link_closed_inside_a_frame_over_a_lossy_path_delivers_no_part_of_it"

    done = subprocess.run(case(space, suite, name), capture_output=True, text=True, timeout=CASE_S, check=False)

    passed(done, name)


@pytest.mark.assertion("TLS-15")
def test_each_side_of_a_link_on_a_silent_path_closes_as_timed_out(space: Network, suite: Path, tmp_path: Path) -> None:
    """Once the case's idle and busy links are open, the path drops every packet both ways, and each side of each link
    closes as `timed_out` within the case's bound; a connection without the user timeout or the keep-alive would hold
    a dead hop for minutes, or for ever when idle."""
    name = "tls_netns::tls_15__each_side_of_a_link_on_a_silent_path_closes_as_timed_out"
    process = subprocess.Popen(
        case(space, suite, name, folder=tmp_path), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    deadline = time.monotonic() + CASE_S
    while not (tmp_path / "ready").exists() and process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)

    space.inside(SPACE, "tc", "qdisc", "change", "dev", "lo", "root", "netem", *SILENT)
    (tmp_path / "silent").write_bytes(b"")
    stdout, stderr = process.communicate(timeout=CASE_S)

    passed(subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr), name)


def keep(runs: Path, request: pytest.FixtureRequest) -> None:
    """Copy a case's runs so far to the lane's records folder, when the run names one, and onto the case's report; a
    case that failed before its first run ended leaves nothing, and its own output says why."""
    if not runs.is_file():
        return
    named = os.environ.get(netns.RECORDS_ENV)
    if named:
        records = find_root(Path.cwd()) / named
        records.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(runs, records / f"tls-23-{runs.name}")
    request.node.user_properties.append(("runs", runs.read_text(encoding="utf-8")))


@pytest.mark.assertion("TLS-23")
def test_a_decode_window_holds_through_prefill_with_the_keep_warm_on(
    clean_space: Network, suite: Path, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """After 1.5 s of V4 Pro's prompt chunks offered at 1 Gbit/s, a link's decode window holds V4 Pro's decode frame
    with the keep-warm turned on, reads Linux's 10-segment restart with it off, and the frame crosses at least two
    round trips sooner with it on, each run kept in the lane's records, a timed-out or failed case's runs so far
    included; a keep-warm whose pads came late or short would leave the window restarted or halved, which only a real
    kernel's TCP over a real round trip shows, and a case that passed without its records would leave no evidence."""
    name = "tls_netns::tls_23__a_decode_window_holds_through_prefill_with_the_keep_warm_on"
    runs = tmp_path / "keep_warm.json"

    try:
        done = subprocess.run(
            case(clean_space, suite, name, folder=tmp_path),
            capture_output=True,
            text=True,
            timeout=CASE_S,
            check=False,
        )
    finally:
        keep(runs, request)

    passed(done, name)
    arms = {row["keep_warm"] for row in json.loads(runs.read_text(encoding="utf-8"))}
    assert arms == {True, False}, f"the case passed with records of the arms {arms}"
