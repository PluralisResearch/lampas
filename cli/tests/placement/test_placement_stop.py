"""A stop while placing reaches the calls the placement's steps have in flight in their pools' threads (STOPS-1): run
through `up`'s and `reproduce`'s placement (`run_steps.placement_of`) and the `place probe` command on placement's fake
boxes and stand-in vast CLI (`conftest.py`), the probe and the release placement's own steps, and in each other wait
a pool's worker makes; while the providers' destroys finish at a stop, and a ^C to a command with no `interrupts`
block leaves a worker's call to finish. `down` and `place release` run as their user runs them, a process of their own
on a terminal of its own, through ^C, SIGTERM and the terminal's window closing. A stopped `place` step names what
finishes what it left: its own rerun, or for the seed the release, exit 3, or 1 for the census."""

import codecs
import contextlib
import fcntl
import io
import json
import os
import pty
import re
import signal
import socket
import stat
import struct
import subprocess
import sys
import termios
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import pytest

from pluralis.cli import dispatch, down, provider, provider_cli, run_steps, runs, stops
from pluralis.cli.console import Lines
from pluralis.cli.deadline import Wait
from pluralis.cli.dispatch import DOWN
from pluralis.cli.lines import PLACE_COMMAND
from pluralis.cli.names import PLACE
from pluralis.cli.placement import command, grow, network
from pluralis.cli.tcp_probe import answer_failure
from pluralis.cli.udp_probe import PROBE_TRIES, PROBE_WAIT_S, echoes
from pluralis.cli.vast import Vast, VastProvider
from pluralis.testing.fleet_stand_in import ADDRESSES, OTHER, instance, offer, seed_args

RING = ["b1", "b2", "b3"]
# why: the box another owner holds, which the stand-in vast lists beside the run's and no release touches
OTHERS = [5555]
# why: the probe's terms that keep each listener's call up for 93 s, 3 rounds of 2 connects 0.5 s apart, each connect's
# timeout 5 s, plus its 60 s of slack (`network.matrix`), so a run that waits on the calls shows it at once
LISTENING = ["--again", "--connects", "2", "--warmup", "0", "--pause-s", "0.5"]
# units: s each wait below lasts unless a stop ends it, far past the second the stop is given
HELD_S = 30.0
# why: a vast CLI whose every call stalls, as one waiting on vast's API does
STALLED_VAST = "#!/bin/sh\nexec sleep 30\n"
# units: s a stop waits once the worker has started, so it lands with the worker inside its wait and, for a stop that
# lands while the block joins, the main thread inside the join
SETTLE_S = 0.2
# why: the seed of a two-stage ring and its spare from b1 to b3, as an operator gives `place seed` it
SEEDING = [
    "--owner",
    "erfan",
    "--max-usd",
    "1.0",
    "--hours",
    "1.0",
    "--count",
    "3",
    "--stages",
    "2",
    "--gpu",
    "RTX 3060",
]
# why: a census of a two-stage ring of three RTX 3060s in the offers' metro, its whois a closed port here, so a census
# the stop missed fails at once rather than asking the internet
CENSUSING = [
    "--max-usd",
    "1.0",
    "--hours",
    "1.0",
    "--count",
    "3",
    "--stages",
    "2",
    "--gpu",
    "RTX 3060",
    "--set",
    "Testland, XX",
    "--whois",
    "127.0.0.1:1",
]
# units: s each of vast's destroys takes here, as a slow API's does, and the seconds into the destroys a stop lands
DESTROY_S = 0.6
DESTROYING_S = 0.3
# units: s vast's listing of the boxes no run holds takes here, so every stop a row sends lands while `down` lists
LISTING_S = 2.0
# why: a command as its user's shell runs it: a process leading a session of its own whose controlling terminal is the
# test's pseudo-terminal, so a closed window hangs it up as the kernel does. Its clock's sleeps last a millisecond at
# most, so vast's listings 20 s apart take next to none of the test's time, and each still lets go of the interpreter
# as a real sleep does, which the main thread's wake needs (`stops.woken`): a sleep that returns at once kept the
# waking thread on the interpreter while it signalled the main thread, which then never got it back
COMMAND = """
import fcntl, sys, termios, time
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
time.sleep = lambda seconds, sleep=time.sleep: sleep(min(seconds, 0.001))
from pluralis.cli.dispatch import main
sys.exit(main(sys.argv[1:]))
"""
# why: the run `down` ends, its placement the fake boxes', and the stop that closes the terminal's window
RUN = "4d1e"
HANG_UP = "hang up"
# units: s between two stops a row sends, the most the test waits for a line, which comes at once, and the most it
# waits for a vast call or for the command to end
APART_S = 0.15
SHOWN_S = 10.0
ENDS_S = 60.0
# why: the escape codes the rich form draws with, which the test reads past
DRAWING = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _signal_once_listening(place_dir: Path, signum: signal.Signals, signalled: list[float], step: str) -> None:
    """`signum` to this process, as the operator's terminal or `down` sends it, once the listeners `step`, the probe or
    the gate, starts on every box of RING print their ready line, its instant added to `signalled`."""
    end = time.monotonic() + 30.0
    while time.monotonic() < end:
        listening = sorted(place_dir.glob(f"{network.LOGS}/{step}-*/b*-listen.log"))
        if len(listening) == len(RING) and all('"ready"' in log.read_text() for log in listening):
            signalled.append(time.monotonic())
            os.kill(os.getpid(), signum)
            return
        time.sleep(0.01)


@pytest.mark.model
@pytest.mark.assertion("STOPS-1")
def test_a_sigterm_while_the_probe_listens_ends_its_calls_and_releases_every_candidate_within_seconds(
    fake_net, tmp_path
):
    """SIGTERM, which `down` sends a run's process, lands once the probe's listeners on b1 to b3 print their ready
    line, each listener's call up for 93 s: the calls end at once, so the release follows and the stand-in vast lists
    only the other owner's box within ten seconds of the signal, and the run exits 1. A run whose pool waited on its
    workers' calls would hold every box billing for the listeners' 93 s, and for an hour on a ring of nine boxes."""
    vast, net = tmp_path / "vast", fake_net(RING)
    place_dir = net.placed(vast)
    signalled: list[float] = []
    watcher = threading.Thread(target=_signal_once_listening, args=(place_dir, signal.SIGTERM, signalled, "probe"))

    def place(argv: Sequence[str]) -> int:
        if argv[0] == "probe":
            watcher.start()
            return command.probe_step(command.parse_arguments([*argv, *LISTENING]), pause_s=0.0)
        if argv[0] == "release":
            return command.release_step(command.parse_arguments(argv), pause_s=0.0)
        return 0

    lines = Lines(tmp_path / "lines.log", err=io.StringIO(), out=io.StringIO(), rich=False)
    # why: a signal that reaches this process once the run's handlers have gone back is only counted, so a run that
    # never takes it can't end the test's own process
    late: list[int] = []
    previous = signal.signal(signal.SIGTERM, lambda signum, _: late.append(signum))
    try:
        with (tmp_path / "up.log").open("w", encoding="utf-8") as log:
            ring, ended = run_steps.placement_of(lines, log, place_dir, [], place, candidates=None)
        released = time.monotonic()
    finally:
        signal.signal(signal.SIGTERM, previous)
        watcher.join()
    lines.close()

    assert (ring, ended, net.listed(vast), late, len(signalled)) == (None, 1, OTHERS, [], 1)
    assert released - signalled[0] < 10.0


@pytest.mark.model
@pytest.mark.assertion("STOPS-1")
@pytest.mark.parametrize(
    ("step", "terms", "rerun"),
    [
        pytest.param(
            "probe", LISTENING, "a box may exist: run this probe again, which releases each box it refuses", id="probe"
        ),
        pytest.param("gate", ["--connects", "100"], "it rents and releases no box: run this gate again", id="gate"),
    ],
)
def test_a_ctrl_c_to_place_probe_or_gate_while_it_listens_ends_its_calls_within_seconds(
    fake_net, tmp_path, capsys, step, terms, rerun
):
    """A ^C reaches the `place probe` or `place gate` command, the operator's own step, as a terminal sends it to the
    process, once the listeners on b1 to b3 print their ready line, the probe's each up for 93 s and the gate's hops
    each 100 connects 0.2 s apart: the step takes the operator's stop as `up`'s placement does, so the calls end and
    the step ends within ten seconds of the signal, exit 3, its last line naming its own rerun: the probe's releases
    each box it refuses and keeps the rest, and the gate rents and releases no box. A step that took no stop would
    hold every box billing for the listeners' life before the operator could act; one that ended on a traceback
    named nothing to run, one whose line named the release of every box sent the operator to end the pool the step
    measures, and a gate that exited 1 said it had measured the ring and found a hop unhealthy."""
    vast, net = tmp_path / "vast", fake_net(RING)
    place_dir = net.placed(vast)
    signalled: list[float] = []
    watcher = threading.Thread(target=_signal_once_listening, args=(place_dir, signal.SIGINT, signalled, step))

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        watcher.start()
        status = dispatch.main([PLACE, step, "--run-dir", str(place_dir), *terms])
        ended = time.monotonic()
    finally:
        signal.signal(signal.SIGINT, previous)
        watcher.join()
    said = capsys.readouterr().out.splitlines()[-1]

    assert (status, len(signalled), said.endswith(rerun)) == (3, 1, True)
    assert ended - signalled[0] < 10.0


@pytest.mark.model
@pytest.mark.assertion("STOPS-1")
def test_a_stop_while_vast_destroys_the_boxes_leaves_each_destroy_to_finish(fake_net, tmp_path):
    """SIGTERM, which a block that takes the operator's stop takes, lands while vast destroys b1 to b3
    (`provider.destroy_all`), each destroy 0.6 s as a slow API's is: the destroys finish, so vast lists only the other
    owner's box, and the stop then reaches the caller. A pool that ended its calls at the stop would kill a destroy
    before vast took it and leave that box billing, though the step around it, `place check`'s release of a box
    whose guard never armed among them, has no teardown after it that destroys the box again."""
    vast, net = tmp_path / "vast", fake_net(RING)
    net.placed(vast)
    (vast / "destroy-instance-delay-s").write_text(f"{DESTROY_S:g}")
    boxes = {net.candidates[name].instance_id: net.candidates[name].label for name in RING}
    signalled: list[float] = []

    def signal_once_destroying() -> None:
        time.sleep(DESTROYING_S)
        signalled.append(time.monotonic())
        os.kill(os.getpid(), signal.SIGTERM)

    def destroyed() -> None:
        provider.destroy_all({provider.VAST: VastProvider(Vast(cli="vastai"))}, boxes, pause_s=0.0)

    signaller = threading.Thread(target=signal_once_destroying)
    late: list[int] = []
    previous = signal.signal(signal.SIGTERM, lambda signum, _: late.append(signum))
    try:
        signaller.start()
        with stops.interrupts(), pytest.raises(KeyboardInterrupt, match=r"^$"):
            destroyed()
    finally:
        signal.signal(signal.SIGTERM, previous)
        signaller.join()

    assert (net.listed(vast), late, len(signalled)) == (OTHERS, [], 1)


def _silent(held: ExitStack, kind: socket.SocketKind) -> tuple[str, int]:
    """A port on this machine that takes what it is sent and never answers: a UDP socket, or a TCP listener that never
    reads its connections."""
    port = held.enter_context(socket.socket(socket.AF_INET, kind))
    port.bind(("127.0.0.1", 0))
    if kind == socket.SOCK_STREAM:
        port.listen()
    return port.getsockname()


def _stalled_vast(folder: Path) -> Vast:
    """The vast CLI as one whose every call stalls."""
    cli = folder / "vastai"
    cli.write_text(STALLED_VAST)
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    return Vast(cli=str(cli))


def _in_a_nested_pool(wait: Callable[[], object]) -> object:
    """`wait` in a pool made in a worker of another."""
    with stops.Threads(1) as pool:
        return pool.submit(wait).result()


def _busy_then_paused() -> None:
    """A worker busy when the stop lands with work that looks at no stop, as writing its record is, then a sleep."""
    time.sleep(2 * SETTLE_S)
    stops.pause(HELD_S)


@pytest.mark.model
@pytest.mark.assertion("STOPS-1")
@pytest.mark.parametrize(
    ("waiting", "joining"),
    [
        pytest.param(
            lambda held, _: partial(echoes, _silent(held, socket.SOCK_DGRAM), tries=PROBE_TRIES, wait_s=PROBE_WAIT_S),
            False,
            id="a-udp-echo-probe",
        ),
        pytest.param(
            lambda held, _: partial(
                answer_failure, _silent(held, socket.SOCK_STREAM), tries=PROBE_TRIES, wait_s=PROBE_WAIT_S
            ),
            False,
            id="a-tcp-echo-probe",
        ),
        pytest.param(
            lambda _, folder: partial(_stalled_vast(folder).call, "show", "instances"), False, id="a-vast-call"
        ),
        pytest.param(
            lambda *_: partial(provider_cli.call, ["sleep", f"{HELD_S:g}"], timeout_s=HELD_S), False, id="a-cli-call"
        ),
        pytest.param(lambda *_: partial(Wait.of(HELD_S).run, ["sleep", f"{HELD_S:g}"]), False, id="a-wait-run"),
        pytest.param(lambda *_: partial(stops.pause, HELD_S), False, id="a-sleep"),
        pytest.param(
            lambda *_: partial(_in_a_nested_pool, partial(stops.pause, HELD_S)), False, id="a-sleep-in-a-nested-pool"
        ),
        pytest.param(lambda *_: _busy_then_paused, True, id="a-stop-while-the-block-joins"),
    ],
)
def test_a_sigterm_ends_each_wait_a_pools_worker_makes_within_a_second(waiting, joining, tmp_path):
    """Each wait a worker of the CLI's pools makes, held 30 s here: the host check's echo probe of a port that never
    answers, over UDP and over TCP; a vast call, a provider CLI's call and a process run within a wait (`Wait.run`,
    gcloud's and the AWS CLI's) that never end; a sleep; and that sleep in a pool made in a worker. SIGTERM, once the
    worker waits, ends the worker's wait and the pool's block within a second, and the work queued behind it never
    starts, so the release follows at once. A SIGTERM that lands while the block's end joins a worker busy with work
    that looks at no stop ends the block once that work and its sleep after have ended, not before, so the release
    never runs beside a call. A wait that ignored the stop would hold the block, and every box, for its own 15 to 30
    s."""
    started, queued = threading.Event(), threading.Event()
    late, signalled, waits = list[int](), list[float](), list[Future[object]]()

    def signal_once_waiting() -> None:
        started.wait()
        time.sleep(SETTLE_S)
        signalled.append(time.monotonic())
        os.kill(os.getpid(), signal.SIGTERM)

    signaller = threading.Thread(target=signal_once_waiting)
    with ExitStack() as held:
        call = waiting(held, tmp_path)

        def worker() -> object:
            started.set()
            return call()

        def stopped() -> None:
            with stops.interrupts(), stops.Threads(1) as pool:
                waits.append(pool.submit(worker))
                pool.submit(queued.set)
                signaller.start()
                if not joining:
                    waits[0].result()

        previous = signal.signal(signal.SIGTERM, lambda signum, _: late.append(signum))
        try:
            with pytest.raises(KeyboardInterrupt, match=r"^$"):
                stopped()
            ended = time.monotonic()
        finally:
            signal.signal(signal.SIGTERM, previous)
            signaller.join()

    (wait,) = waits
    assert (late, len(signalled), wait.done(), queued.is_set()) == ([], 1, True, False)
    assert ended - signalled[0] < 1.0


@pytest.mark.model
@pytest.mark.assertion("STOPS-1")
def test_a_ctrl_c_to_a_command_with_no_interrupts_block_leaves_a_workers_call_to_finish():
    """The setup check `up` and `reproduce` run before they rent takes no stop of its own, so a ^C reaches it as
    Python's own KeyboardInterrupt in the main thread. Raised in the block while a worker of its pool runs a
    provider's call, as the check's calls run, it leaves that call to finish before the block ends. A pool that took it
    as the operator's stop would kill the call in flight."""
    started, destroys = threading.Event(), list[Future[provider_cli.Replied | provider_cli.Failed]]()

    def destroying() -> provider_cli.Replied | provider_cli.Failed:
        started.set()
        return provider_cli.call(["sleep", f"{3 * SETTLE_S:g}"])

    def interrupted() -> None:
        with stops.Threads(1) as pool:
            destroys.append(pool.submit(destroying))
            started.wait()
            time.sleep(SETTLE_S)
            signal.raise_signal(signal.SIGINT)

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt, match=r"^$"):
            interrupted()
    finally:
        signal.signal(signal.SIGINT, previous)

    (destroy,) = destroys
    assert destroy.exception() is None
    assert isinstance(destroy.result(), provider_cli.Replied)


class Terminal:
    """A pseudo-terminal 100 columns wide, the one a command's shell gives it: what the command draws is read off its
    leader as it comes, so no write of the command's waits, until the window closes (`hang_up`)."""

    def __init__(self) -> None:
        self.leader, self.follower = pty.openpty()
        fcntl.ioctl(self.follower, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 100, 0, 0))
        self.drawn, self.hung = "", False
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        with contextlib.suppress(OSError):  # why: the leader reads EIO once the follower closes, which ends the reads
            while not self.hung and (chunk := os.read(self.leader, 65536)):
                self.drawn += decoder.decode(chunk)

    def shows(self, text: str) -> bool:
        """Whether `text` is drawn within SHOWN_S."""
        end = time.monotonic() + SHOWN_S
        while text not in DRAWING.sub("", self.drawn) and time.monotonic() < end:
            time.sleep(0.01)
        return text in DRAWING.sub("", self.drawn)

    def hang_up(self) -> None:
        """Close the leader under the follower, as a terminal's window closes, once a byte written to the follower has
        woken the last read; the kernel then sends the session SIGHUP and fails its every write. A terminal whose
        command has already ended refuses the byte, as its reads have ended."""
        self.hung = True
        with contextlib.suppress(OSError):  # why: a terminal whose command ended refuses the byte (the docstring)
            os.write(self.follower, b"\0")
        self._reader.join(timeout=ENDS_S)
        os.close(self.leader)

    def close(self) -> None:
        """Close the follower, and the leader unless the window already closed."""
        os.close(self.follower)
        if not self.hung:
            self.hung = True
            os.close(self.leader)


def _calls(vast: Path, call: str) -> int:
    """How many calls the stand-in vast has taken whose first two words, joined by a hyphen, are `call`."""
    calls = vast / "calls.jsonl"
    lines = calls.read_text().splitlines() if calls.is_file() else []
    return sum("-".join(json.loads(line)[:2]) == call for line in lines)


@pytest.mark.model
@pytest.mark.assertion("STOPS-1")
@pytest.mark.parametrize(
    ("words", "slow", "stops", "outcome"),
    [
        pytest.param(
            [DOWN, RUN, "-v"],
            ("destroy-instance", f"{DESTROY_S:g}"),
            [signal.SIGTERM, signal.SIGINT, HANG_UP],
            (down.NOTED, [*OTHERS], 0),
            id="down",
        ),
        pytest.param(
            [PLACE, "release", "--run-dir", "PLACE", "--all"],
            ("destroy-instance", f"{DESTROY_S:g}"),
            [signal.SIGTERM, signal.SIGINT, HANG_UP],
            ("signal 15 noted", [*OTHERS], 0),
            id="place-release",
        ),
        pytest.param(
            [DOWN, RUN],
            ("show-instances", f"{LISTING_S:g} 1"),
            [signal.SIGTERM, signal.SIGINT, HANG_UP],
            (down.NOTED, [*OTHERS], 0),
            id="down-before-a-box",
        ),
    ],
)
def test_a_release_finishes_every_destroy_through_any_stop_and_a_closed_terminal(
    fake_net, own_home, tmp_path, words, slow, stops, outcome
):
    """`down` and `place release` run on a terminal of their own, as their user's shell runs them, over the run of b1
    to b3, each of vast's destroys 0.6 s. A `kill` (SIGTERM) once vast's first destroy is in flight is noted on the
    terminal at once; then a ^C and the terminal's window closing, its SIGHUP and every write failing after it, end
    nothing: every destroy finishes, vast lists only the other owner's box, and the command exits 0. The same three
    stops while `down` lists vast's boxes, the listing held 2 s, before it reaches any box, end nothing either: `down`
    destroys all three, exit 0. SIGTERM's and SIGHUP's default action killed both commands at the first destroy, two
    boxes billing until their guards, a ^C ended them on a traceback with no record, and once the window closed the
    next line raised into the release, or the exit status was Python's 120; a stop while `down` listed ended it there,
    exit 3, its line lost once the window closed and every box billing until its guard."""
    vast, net = tmp_path / "vast", fake_net(RING)
    place = net.placed(vast)
    run = runs.root() / RUN
    run.mkdir(parents=True)
    (run / runs.PLACE).symlink_to(place)
    call, delay = slow
    (vast / f"{call}-delay-s").write_text(delay)
    line, listed, status = outcome
    terminal = Terminal()
    command = subprocess.Popen(
        [sys.executable, "-c", COMMAND, *(str(place) if word == "PLACE" else word for word in words)],
        stdin=terminal.follower,
        stdout=terminal.follower,
        stderr=terminal.follower,
        start_new_session=True,
    )
    try:
        end = time.monotonic() + ENDS_S
        while not _calls(vast, call) and command.poll() is None and time.monotonic() < end:
            time.sleep(0.01)
        first, *later = stops
        os.kill(command.pid, first)
        shown = terminal.shows(line)
        for stop in later:
            time.sleep(APART_S)
            if stop == HANG_UP:
                terminal.hang_up()
            else:
                os.kill(command.pid, stop)
        ended = command.wait(timeout=ENDS_S)
    finally:
        # why: a command still running holds the terminal, which then can't close, so it ends first
        command.kill()
        command.wait()
        terminal.close()

    assert (shown, net.listed(vast), ended) == (True, listed, status)


@pytest.mark.model
@pytest.mark.assertion("STOPS-1")
@pytest.mark.parametrize(
    ("words", "held", "status", "finishing"),
    [
        pytest.param(
            ["census", *CENSUSING],
            ("search-offers", 0),
            1,
            "it rents and releases no box: run this census again",
            id="census",
        ),
        pytest.param(
            ["seed", *SEEDING],
            ("create-instance", 0),
            3,
            f"a box may exist: see seed.json, then {PLACE_COMMAND} release --run-dir DIR --all",
            id="seed",
        ),
        pytest.param(
            ["add", "--max-usd", "1.0"], ("create-instance", 2), 3, f"a box may exist: {grow.AGAIN}", id="add"
        ),
    ],
)
def test_a_stop_while_a_step_calls_vast_ends_it_naming_what_finishes_what_it_left(
    fake_net, tmp_path, capsys, words, held, status, finishing
):
    """A ^C reaches `place census` once its search of vast's offers is in flight, or `place seed` of b1 to b3, or
    `place add` of b3 to a seed of b1 and b2, once the step's own create is, each call held for 30 s: the step ends,
    its last line naming what finishes what it left. The census rents nothing, so it names its own rerun, exit 1; a
    seed's folder takes no second seed, so it names the release of every box, exit 3; an add's rerun waits for each
    box it made, while that release would end the pool it grows, exit 3. The line that named the release and a rerun
    for every step sent a stopped census's operator to release boxes it never rented, a stopped seed's to a refused
    rerun and a stopped add's to the end of its pool."""
    (call, made), net, vast, run_dir = held, fake_net(RING), tmp_path / "vast", tmp_path / "placement"
    offers = [offer(n, 0.1, n, ADDRESSES[n - 1], "Testland, XX") for n in (1, 2, 3)]
    (vast / "created.json").write_text(json.dumps({str(n): instance(net.candidates[f"b{n}"], n) for n in (1, 2, 3)}))
    (vast / "instances.json").write_text(json.dumps([OTHER]))
    if made:
        (vast / "offers.json").write_text(json.dumps(offers[:made]))
        command.seed_step(seed_args(run_dir, 3, "--partial"), pause_s=0.0)
    (vast / "offers.json").write_text(json.dumps(offers))
    (vast / f"{call}-delay-s").write_text(f"{HELD_S:g}")
    capsys.readouterr()
    signalled: list[int] = []

    def stop_at_its_call() -> None:
        end = time.monotonic() + HELD_S
        while _calls(vast, call) <= made and time.monotonic() < end:
            time.sleep(0.01)
        signalled.append(_calls(vast, call))
        os.kill(os.getpid(), signal.SIGINT)

    watcher = threading.Thread(target=stop_at_its_call)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        watcher.start()
        code = dispatch.main([PLACE, *words, "--run-dir", str(run_dir)])
    finally:
        signal.signal(signal.SIGINT, previous)
        watcher.join()
    said = capsys.readouterr().out.splitlines()[-1]

    assert (code, signalled, said.endswith(f"ended at a stop; {finishing}")) == (status, [made + 1], True)
