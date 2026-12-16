"""The namespace suite's fixtures: the probe command the lane's first step built, and per test a lab, a fresh network
of namespaces torn down after the test with the node keys of every role and the folder that keeps the test's reports.

Every role is keyed before anything starts, since a responder admits only the ids it is given: the five machines A to
E, of which A, B and C serve and D and E stay down, so a responder that is down has an id and an address and answers
nothing, as a machine whose probe died would; and the two boxes. Nothing here runs without `--run-netns`, the netns
lane's flag, which collects this folder alone.
"""

import os
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from pluralis.testing import netns
from pluralis.testing.lanes import find_root

ROLES = ("a", "b", "c", "d", "e", "box", "box2")


@pytest.fixture(scope="session")
def probe() -> Path:
    """The release probe command, built by the netns lane's first step."""
    binary = netns.probe_binary(find_root(Path.cwd()))
    if not binary.is_file():
        pytest.fail(
            f"{binary} is missing; build it: cargo build --manifest-path node/transport/Cargo.toml --release --locked "
            "-p pluralis-transport --bin probe"
        )
    return binary


@pytest.fixture
def lab(probe: Path, tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[netns.Lab]:
    """A network no other test shares, every role's key, and the reports' folder: the lane's records folder, or the
    test's own temporary folder when the run names none. The network's processes and namespaces end with the test."""
    named = os.environ.get(netns.RECORDS_ENV)
    records = find_root(Path.cwd()) / named if named else tmp_path
    records.mkdir(parents=True, exist_ok=True)
    network = netns.Network.fresh()
    yield netns.Lab(
        network=network,
        probe=probe,
        keys={role: (tmp_path / f"{role}.key", netns.keygen(probe, tmp_path / f"{role}.key")) for role in ROLES},
        scratch=tmp_path,
        records=records,
        test=re.sub(r"[^A-Za-z0-9.-]+", "-", request.node.name).strip("-"),
    )
    network.close()
