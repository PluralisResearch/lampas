"""A stage asked to bind an address it refuses, as its own process: exit status 1 with one event and one line for its
operator, before it binds or writes a ready line (BIND-1, BIND-2).

Each case runs `python -m pluralis.engine` with `--bind` set to an address the stage must refuse and reads how it
ended: its exit status, its stdout, its stderr's lines and its record's events. Nothing of ours is faked.
"""

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from pluralis.telemetry.sink import EVENTS_FILE

PATIENCE_S = 10.0


@dataclass(frozen=True, slots=True)
class RefusedBind:
    """How a stage asked to bind an address it refuses ended: its exit status, its stdout, its stderr's lines, each of
    them split as `<outcome>: <reason>; <action>`, and its record's events as (name, reason)."""

    status: int
    stdout: str
    lines: list[tuple[str, str, str]]
    events: list[tuple[str, str]]


def refused_bind(record: Path, adapter: str, bind: str) -> RefusedBind:
    """Start a stage with `adapter` on `bind`, its record in `record`, and read how it ended."""
    command = [sys.executable, "-m", "pluralis.engine", "--node-id", "body", "--adapter", adapter, "--bind", bind]
    completed = subprocess.run(
        [*command, "--record-dir", str(record)],
        input="",
        capture_output=True,
        text=True,
        timeout=PATIENCE_S,
        check=False,
    )
    events = [json.loads(line) for line in (record / EVENTS_FILE).read_text(encoding="utf-8").splitlines()]
    return RefusedBind(
        status=completed.returncode,
        stdout=completed.stdout,
        lines=[operator_line(line) for line in completed.stderr.splitlines()],
        events=[(event["event_name"], event["reason"]) for event in events],
    )


def operator_line(line: str) -> tuple[str, str, str]:
    """A line for an operator split as `<outcome>: <reason>; <action>`, each part empty where the line lacks it."""
    outcome, _, rest = line.partition(": ")
    reason, _, action = rest.partition("; ")
    return outcome, reason, action


@pytest.mark.assertion("BIND-1")
@pytest.mark.parametrize("bind", ["0.0.0.0:0", "[::]:0"], ids=["every-ipv4-interface", "every-ipv6-interface"])
def test_a_tcp_stage_refuses_a_bind_address_that_is_not_loopback(tmp_path, bind):
    """A stage asked to bind TCP on every interface writes exactly one event, engine.process.failed with reason
    tcp_bind_not_loopback, and one refusal line on stderr, naming the address and --bind, and exits with status 1
    before it binds or writes a ready line. TCP carries no authenticated identity, so a TCP stage reachable from other
    hosts would run frames from anyone who can reach it."""
    ended = refused_bind(tmp_path / "body", "tcp", bind)

    assert (ended.status, ended.stdout, ended.events) == (1, "", [("engine.process.failed", "tcp_bind_not_loopback")])
    assert [
        (bind in reason, "--bind" in action) for outcome, reason, action in ended.lines if outcome == "refused"
    ] == [(True, True)]


@pytest.mark.assertion("BIND-2")
@pytest.mark.parametrize(
    "bind",
    ["0.0.0.0:0", "[::]:0", "[::ffff:0.0.0.0]:0"],
    ids=["every-ipv4-interface", "every-ipv6-interface", "every-ipv4-interface-mapped"],
)
@pytest.mark.parametrize(("adapter", "fault"), [("tls", "tls_bind_wildcard"), ("quic", "quic_bind_wildcard")])
def test_a_tls_or_quic_stage_refuses_a_wildcard_bind_in_one_line_its_operator_can_act_on(
    tmp_path, bind, adapter, fault
):
    """A stage asked to bind TLS or QUIC on every interface, by either family's unspecified address or the IPv4 one
    mapped into IPv6, as the transport reads it, writes one refusal line on stderr, `<outcome>: <reason>; <action>`
    with the outcome refused, the reason naming the address it refused and the action naming --bind, and one event,
    engine.process.failed with its adapter's reason, tls_bind_wildcard or quic_bind_wildcard, and exits with status 1
    before it binds or writes a ready line. A socket on every address leaves the kernel to pick a link's address, so a
    link could leave the address pair its hop's trace proved, and a refusal without its line leaves the operator who
    started the stage only an exit status."""
    ended = refused_bind(tmp_path / "body", adapter, bind)

    assert (ended.status, ended.stdout, ended.events) == (1, "", [("engine.process.failed", fault)])
    assert [
        (bind in reason, "--bind" in action) for outcome, reason, action in ended.lines if outcome == "refused"
    ] == [(True, True)]
