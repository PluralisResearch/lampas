"""What the box's ssh and scp calls carry to a rented box, read from this machine's own ssh client (RENTAL-27).

`ssh -G` resolves every setting a call would connect with and prints them without connecting. The `ssh` first on PATH
here runs it over the words each call hands ssh, scp's through this machine's own scp, which hands them on to the
program `-S` names. A planted file stands ahead of those words where the operator's ~/.ssh/config would be: ssh reads
that file from the home its password entry names, never from $HOME, so a test can't plant the real one, and ssh takes
the last `-F` it is given, so the planted file applies to a call that names no file of its own, as the operator's
would. A box's owner is read through a function of the test's own, as a provider's API that never answers is read,
and a call that never reaches its box readmits this machine through a ring's own rules, over a provider's CLI that
never answers and a trace read from a file. Every expected value is written by hand.
"""

import math
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from pluralis.cli.aws import Aws
from pluralis.cli.box import KEY_FILE, Box, GaveUp, OwnerUnread
from pluralis.cli.deadline import Deadline
from pluralis.cli.gcp import Gcp
from pluralis.cli.placement.cloud import AwsProvider, readmitting
from pluralis.cli.placement.gcp_boxes import GcpProvider
from pluralis.cli.provider import Provider

# why: the operator's settings a hostile box would want: each sends a variable, offers a key, runs a command on this
# machine or keeps a connection open past the call, unless the call reads no configuration file
OPERATOR_CONFIG = """Host *
    SendEnv OPERATOR_*
    SetEnv OPERATOR_SET=1
    IdentityFile ~/.ssh/operator_key
    CertificateFile ~/.ssh/operator_key-cert.pub
    ProxyCommand /bin/echo proxied %h
    ControlMaster auto
    ControlPersist 10m
    PermitLocalCommand yes
    LocalCommand /bin/echo local
"""
RESOLVER = '#!/bin/sh\n/usr/bin/ssh -G -F "$PLANTED" "$@" >> "$RESOLVED" 2>&1\nexit 255\n'
SCP = '#!/bin/sh\nexec /usr/bin/scp -S "${0%/*}/ssh" "$@"\n'
CALLS: dict[str, Callable[[Box, Path], object]] = {
    "ssh": lambda box, _: box.ssh("true", timeout_s=30.0),
    "fetch": lambda box, here: box.fetch("/root/out", here / "out", timeout_s=30.0),
    "fetch-while-arriving": lambda box, here: box.fetch_while_arriving(
        "/root/out", here / "out", timeout_s=30.0, stall_s=30.0, room_bytes=2**20
    ),
    "send": lambda box, here: box.send(here / "bundle", "/root/bundle", timeout_s=30.0),
    "output": lambda box, _: box.output("true", timeout_s=30.0, max_bytes=2**20),
}
# why: a box that answers any command with output that never ends
FLOOD = "#!/bin/sh\nexec yes\n"
# why: what the run's read of an owner gives when the provider's API never answers (`ring_teardown.owned`)
UNREAD = OwnerUnread("7001: its owner could not be read: vast exit 1: the API answered 503")
# why: ssh that never reaches its box, as a cloud box's rules drop an address they don't admit
REFUSED = "#!/bin/sh\nexit 255\n"
# why: a provider's CLI whose every call hangs, as its API that stops answering, marking `asked` beside it as a call
# begins; exec, so the end of the call it serves ends the sleep with it
HUNG = '#!/bin/sh\n: > "${0%/*}/asked"\nexec sleep 60\n'
LABEL = "erfan-place-0a1b2c3d"
# why: a ring's AWS groups and GCP rules, as its readmission reaches them through the CLI and the trace given
RULES: dict[str, Callable[[str, str], Provider]] = {
    "aws": lambda cli, url: AwsProvider(
        {"us-east-1": Aws(region="us-east-1", cli=cli)}, owner="erfan", run="0a1b2c3d", name=LABEL, trace_url=url
    ),
    "gcp": lambda cli, url: GcpProvider(Gcp(cli=cli), owner="erfan", run="0a1b2c3d", label=LABEL, trace_url=url),
}


@pytest.mark.model
@pytest.mark.assertion("RENTAL-27")
@pytest.mark.parametrize("call", list(CALLS.values()), ids=list(CALLS))
def test_a_call_to_a_box_takes_no_setting_from_an_ssh_configuration_file(tmp_path, monkeypatch, call):
    """Under an operator's file that sends variables, offers its own key and certificate, proxies, runs a local command
    and shares connections, each ssh and scp call resolves with none of them: no variable sent, the rental's key the
    only identity, no proxy, local command or shared connection, and the run's own known-hosts file the only one read.
    A call that read the operator's file, or the system's, would hand a box the operator's environment, under `op run`
    the provider keys, and its public keys, and run the operator's commands at every connection."""
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, text in (("ssh", RESOLVER), ("scp", SCP)):
        (tools / name).write_text(text, encoding="utf-8")
        (tools / name).chmod(0o755)
    (tmp_path / "operator_config").write_text(OPERATOR_CONFIG, encoding="utf-8")
    (tmp_path / KEY_FILE).write_text("the rental's own key\n", encoding="utf-8")
    (tmp_path / "bundle").write_bytes(b"the commit")
    monkeypatch.setenv("PATH", f"{tools}:/usr/bin:/bin")
    monkeypatch.setenv("PLANTED", str(tmp_path / "operator_config"))
    monkeypatch.setenv("RESOLVED", str(tmp_path / "resolved.txt"))
    box = Box(host="203.0.113.7", port=2222, run_dir=tmp_path)

    call(box, tmp_path)

    lines = (tmp_path / "resolved.txt").read_text(encoding="utf-8").splitlines()
    watched = ("sendenv", "setenv", "identityfile", "certificatefile", "proxycommand", "localcommand")
    watched += ("controlmaster", "controlpersist", "permitlocalcommand", "userknownhostsfile", "globalknownhostsfile")
    resolved = {name: {line.split(" ", 1)[1] for line in lines if line.split(" ", 1)[0] == name} for name in watched}
    assert resolved == {
        "sendenv": set(),
        "setenv": set(),
        "identityfile": {str(tmp_path / KEY_FILE)},
        "certificatefile": set(),
        "proxycommand": set(),
        "localcommand": set(),
        "controlmaster": {"false"},
        "controlpersist": {"no"},
        "permitlocalcommand": {"no"},
        "userknownhostsfile": {str(tmp_path / "known_hosts")},
        "globalknownhostsfile": {"/dev/null"},
    }


@pytest.mark.model
@pytest.mark.assertion("MAILBOX-2")
def test_a_call_whose_output_the_box_decides_ends_once_it_passes_its_bound(tmp_path, monkeypatch):
    """A box answers a command with output that never ends: a read of it with room for 1 MiB gives GaveUp.FULL well
    inside the call's 30 s, the call ended there. A read bounded only by its time would take in everything the box
    sends for 30 s, into this machine's memory or disk, whatever the command asked for."""
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "ssh").write_text(FLOOD, encoding="utf-8")
    (tools / "ssh").chmod(0o755)
    (tmp_path / KEY_FILE).write_text("the rental's own key\n", encoding="utf-8")
    monkeypatch.setenv("PATH", f"{tools}:/usr/bin:/bin")
    box = Box(host="203.0.113.7", port=2222, run_dir=tmp_path)
    started = time.monotonic()

    got = box.output("head -c 1 events.jsonl", timeout_s=30.0, max_bytes=2**20)

    assert (got, time.monotonic() - started < 10.0) == (GaveUp.FULL, True)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-3")
@pytest.mark.parametrize(
    ("unread_s", "stop_after_s", "expected", "ends_s"),
    [(0.3, 60.0, UNREAD, 0.3), (60.0, 0.1, None, 0.1)],
    ids=["the-window-ends", "the-stop-comes-first"],
)
def test_an_owner_unread_at_every_read_refuses_the_act_once_its_window_ends(
    tmp_path, unread_s, stop_after_s, expected, ends_s
):
    """A box whose provider fails every read of its owner (`OwnerUnread`) reads it again, 0.05 s apart: the act is
    refused with that unread owner once a 0.3 s window ends, and a stop set 0.1 s into a 60 s window ends the reads at
    once with no refusal, as it ends the act's calls. A box that read again past its window would hold its act, and
    the ask's answer, while the provider stays down, and one deaf to its stop would hold an operator's interrupt."""
    reads: list[float] = []

    def unread() -> str:
        reads.append(time.monotonic())
        return UNREAD

    stop = threading.Event()
    box = Box(
        host="203.0.113.7",
        port=2222,
        run_dir=tmp_path,
        stop=stop,
        owner=unread,
        unread_s=unread_s,
        backoff_s=lambda _: 0.05,
    )
    timer = threading.Timer(stop_after_s, stop.set)
    timer.daemon = True
    started = time.monotonic()
    timer.start()

    got = box.refusal()

    elapsed = time.monotonic() - started
    timer.cancel()
    assert (got, len(reads) > 1, ends_s <= elapsed < 5.0) == (expected, True, True)


@pytest.mark.model
@pytest.mark.assertion("RINGRUN-1")
@pytest.mark.parametrize(
    ("rules", "deadline_s", "stop_s"),
    [("aws", 60.0, 1.0), ("gcp", 1.0, 60.0)],
    ids=["the-stop-ends-its-aws-call", "the-rentals-deadline-ends-its-gcloud-call"],
)
def test_a_call_whose_readmission_hangs_ends_at_its_stop_or_the_rentals_deadline(
    tmp_path, monkeypatch, rules, deadline_s, stop_s
):
    """A call to a ring's cloud box never reaches it, ssh's 255, so it measures this machine's address again, which the
    trace shows moved from 198.51.100.7 to 203.0.113.9, and asks the ring's AWS groups or GCP rules to admit it through
    a CLI that never answers: a stop 1 s into the call ends it there, and so does the rental's deadline 1 s away,
    each with ssh's 255 within 5 s. A readmission outside its call's wait would hold the call, and the operator's
    interrupt or the teardown behind it, for the CLI's 120 s bound, past the deadline, every box billing."""
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, text in (("ssh", REFUSED), ("cli", HUNG)):
        (tools / name).write_text(text, encoding="utf-8")
        (tools / name).chmod(0o755)
    trace = tmp_path / "trace"
    trace.write_text("fl=1\nip=203.0.113.9\nloc=XX\n", encoding="utf-8")
    monkeypatch.setenv("PATH", f"{tools}:/usr/bin:/bin")
    readmit = readmitting({rules: RULES[rules](str(tools / "cli"), trace.as_uri())}, "198.51.100.7")
    deadline = Deadline(hours=1.0, utc=math.floor(time.time() + deadline_s), monotonic=time.monotonic() + deadline_s)
    stop = threading.Event()
    box = Box(host="203.0.113.7", port=2222, run_dir=tmp_path, deadline=deadline, stop=stop, readmit=readmit)
    timer = threading.Timer(stop_s, stop.set)
    timer.daemon = True
    started = time.monotonic()
    timer.start()

    status = box.ssh("true", timeout_s=60.0)

    elapsed = time.monotonic() - started
    timer.cancel()
    assert (status, (tools / "asked").exists(), elapsed < 5.0) == (255, True, True), elapsed
