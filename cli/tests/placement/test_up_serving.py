"""`up` from a qualified placement through its served endpoint to the teardown, on placement's fake boxes and
stand-in vast CLI (`conftest.py`): its exit status, the endpoint alone on stdout, a ^C while it serves, no gate run on
its ring, and a box the provider won't destroy, which `down` then ends under the run's name `up` closes with (UP-10);
and the chat under the endpoint on a terminal, through its keys, and `--no-chat` (UP-13). Each step that rents or
measures over a network is scripted to pass, as in `test_up.py`; the box setup and the GPU stages' fetch are given as
short scripts, so no box installs or fetches anything, and the serving driver on the tail is a stand-in that answers
HTTP on its loopback, a chat request with the endpoint's own chunks. The setup, the serving, the tunnel over the
stand-in ssh, the minute pulls, the chat, the teardown and the release are `up`'s, the session's and placement's own
code; the terminal is a pseudo-terminal the test types into."""

import argparse
import codecs
import contextlib
import fcntl
import io
import json
import os
import pty
import re
import shutil
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
import tty
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TextIO

import pytest

from pluralis.cli import chat, chat_stream, chat_terminal, down, part_pull, ring_session, runs, up, up_inputs
from pluralis.cli.accounts import Setup, VastAccount
from pluralis.cli.console import Lines
from pluralis.cli.dispatch import command_line, main
from pluralis.cli.gpu_stage import FETCH_RECORDS
from pluralis.cli.metrics import Delivery
from pluralis.cli.placement import records
from pluralis.cli.placement.records import Burst
from pluralis.cli.ring_run import Placed
from pluralis.cli.ring_setup import OUT
from pluralis.cli.stage_records import ENDPOINT_FILE
from pluralis.telemetry.catalog import EVENTS, EventName
from pluralis.telemetry.sink import EVENTS_FILE, open_sink

RING = ["b1", "b2", "b3"]
ENDPOINT = re.compile(r"http://localhost:\d+/v1\n")
# why: the box setup's one effect the session reads back, its ring folders
SHORT_SETUP = "mkdir -p ring/keys ring/out"
# why: the seed's line, where its three machines are and their price, said however the serving ends
RENTED = "rent    3 machines: 3 in Testland, at 0.30 USD/h"
# why: a GPU model whose plugin records one ring of 3 stages and a K of 3, so its boxes fetch and its tail serves
QWEN = "qwen3.8-27b"
# why: an operator's run places as the seed options say, so the serving tests skip the plan, which AREA-1 covers
OPERATOR = ("--stages", "3")
SETUP = Setup(
    owner="erfan",
    vast=VastAccount(account="erfan@example.com", credit_usd=10.0, cli="vastai"),
)
BURST = Burst(inputs={}, problems=[], frame_bytes=1, period_s=0.1, frames=0, edges=[], copies={})
# why: the other owner's box the stand-in vast lists beside the run's (`conftest.OTHER`)
OTHERS = [5555]
# why: the run's first stop raises KeyboardInterrupt after whichever bytecode its main thread is at, as a Python signal
# handler's exception does, and `stops.woken` makes that the one after the call it's in, so a serving loop at work
# takes it most often just after pathlib opened a file or a directory scan and before the `with` that would close it;
# the object closes as it's collected instead, with a ResourceWarning the unit lane raises; the run is ending anyway.
# Only those two objects' warnings are ignored, so a socket or a loop left open still fails the lane
STOPPED_AT_WORK = pytest.mark.filterwarnings("ignore:unclosed (file|scandir iterator):ResourceWarning")
# why: other clients' sessions as the tail's endpoint records them, one still in flight and one finished
OTHERS_EVENTS = (
    ("other-1", EventName.SESSION_REQUEST_ADMITTED),
    ("other-2", EventName.SESSION_REQUEST_ADMITTED),
    ("other-2", EventName.SESSION_REQUEST_FINISHED),
)
# why: the stand-in endpoint's replies by the last user message: its chunks 0.05 s apart, each as (reasoning, answer,
# committed tokens), then its finish, the first as the endpoint ends a reply at the context's end, and the usage of a
# 12-token prompt, or a wait for its client to go, which it records; or, as the endpoint answers a conversation its
# context can't hold, HTTP 400 with the refusal's error body
REPLIES = {
    "hello": {
        "chunks": [["Let me think.\n", "", 1], ["Two lines.\n", "", 4], ["", "Hi there.", 4]],
        "waits": False,
        "finish": "length",
    },
    "slow": {"chunks": [["", "Thinking slowly", 1]], "waits": True},
    "ponder": {"chunks": [["Weighing every case.\n", "", 8192]], "waits": True},
    "long": {
        "refused": {
            "error": {
                "message": "the prompt and max_tokens exceed the context",
                "type": "invalid_request_error",
                "param": None,
                "code": "context_too_long",
            }
        }
    },
}
# why: the serving driver on the tail, run as the workspace's `.venv/bin/python -m pluralis.testing.serve`: it keeps
# its words beside its endpoint file, which it writes whole once its port answers, and answers every GET for a minute
# at most, so a teardown that never ended it leaves nothing behind
DRIVER = f"""#!{sys.executable} -S
import http.server, json, os, sys, time
words = sys.argv[1:]
out = words[words.index("--out") + 1]
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "words.json"), "w") as kept:
    json.dump(words, kept)

replies = json.loads({json.dumps(REPLIES)!r})

def kept(record):
    with open(os.path.join(out, "requests.jsonl"), "a") as kept:
        kept.write(json.dumps(record) + "\\n")

class Answer(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{{"object": "list", "data": []}}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        kept(request)
        reply = replies[request["messages"][-1]["content"]]
        if "refused" in reply:
            body = json.dumps(reply["refused"]).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def chunk(delta, extension, finish=None, usage=None):
            body = {{"id": "c", "object": "chat.completion.chunk", "created": 0, "model": request["model"]}}
            choice = {{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None}}
            body["choices"] = [] if usage else [choice]
            body["pluralis"] = extension
            if usage:
                body["usage"] = usage
            self.wfile.write(b"data: " + json.dumps(body).encode() + b"\\n\\n")
            self.wfile.flush()

        chunk({{"role": "assistant", "content": ""}}, {{"session_id": "s-1", "prompt_token_ids": list(range(12))}})
        committed = 0
        for reasoning, content, count in reply["chunks"]:
            time.sleep(0.05)
            delivery = {{"offset": committed, "token_count": count}}
            chunk({{"reasoning_content": reasoning, "content": content}}, delivery)
            committed += count
        if reply["waits"]:
            self.connection.settimeout(30)
            kept({{"cancelled": self.connection.recv(1) == b""}})
            return
        chunk({{}}, {{}}, reply.get("finish", "stop"))
        usage = {{"prompt_tokens": 12, "completion_tokens": committed, "total_tokens": 12 + committed}}
        chunk(None, {{}}, usage=usage)
        self.wfile.write(b"data: [DONE]\\n\\n")

    def log_message(self, *args):
        pass

server = http.server.HTTPServer(("127.0.0.1", 0), Answer)
server.timeout = 0.1
with open(os.path.join(out, "endpoint.part"), "w") as part:
    json.dump({{"port": server.server_address[1]}}, part)
os.replace(os.path.join(out, "endpoint.part"), os.path.join(out, "{ENDPOINT_FILE}"))
end = time.monotonic() + 60
while time.monotonic() < end:
    server.handle_request()
"""


def short(args: argparse.Namespace, commit: str) -> tuple[Placed, ring_session.Setup]:
    """The session's setup `up` asks for, its box script and each stage's script replaced by short ones (SHORT_SETUP,
    and `true`), so no box installs, builds or fetches anything."""
    ring, given = ring_session.setup_of(args, commit)
    return ring, replace(given, script=SHORT_SETUP, stages=dict.fromkeys(given.stages, "true"))


def boxes_ready(homes: dict[str, Path]) -> None:
    """Each box's home as its setup and its stage's fetch leave it: the fetch's record of 1,000 bytes downloaded, and
    on the tail the workspace's interpreter, the serving driver's stand-in (DRIVER)."""
    for home in homes.values():
        sink = open_sink(home / OUT / FETCH_RECORDS / EVENTS_FILE)
        fields = {"fetch_ms": 1, "store_range_count": 1, "hub_range_count": 0, "store_failure": ""}
        sink.emit(EventName.ENGINE_WEIGHTS_FETCHED, file_name="a.safetensors", byte_count=1000, **fields)
    driver = homes["b3"] / "work" / ".venv" / "bin" / "python"
    driver.parent.mkdir(parents=True)
    driver.write_text(DRIVER, encoding="utf-8")
    driver.chmod(0o755)


def others_in_flight(records: Path) -> None:
    """The tail's serving records in `records` as two other clients' requests leave them, the second finished, so one
    other request is in flight."""
    sink = open_sink(records / EVENTS_FILE)
    for session, name in OTHERS_EVENTS:
        with sink.scope(session_id=session):
            sink.emit(name, **dict.fromkeys(EVENTS[name].fields, 0))


def watched(out: io.StringIO, answered: list[int], *, interrupt: bool) -> threading.Thread:
    """A thread that waits for the endpoint on `out`, asks it once for its models, keeps the HTTP status in
    `answered`, and with `interrupt` then sends this process SIGINT, as ^C at the terminal does."""

    def watch() -> None:
        end = time.monotonic() + 60
        while not out.getvalue() and time.monotonic() < end:
            time.sleep(0.02)
        if not out.getvalue():
            return
        with urllib.request.urlopen(f"{out.getvalue().strip()}/models", timeout=5) as reply:  # noqa: S310  # why: the test's own loopback endpoint
            answered.append(reply.status)
        if interrupt:
            os.kill(os.getpid(), signal.SIGINT)

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    return thread


@pytest.mark.model
@pytest.mark.assertion("UP-10")
# why: the code `up` bundles for its boxes is the working directory's checkout, a repository of one commit here
@pytest.mark.usefixtures("repository")
@pytest.mark.parametrize(
    ("ending", "status", "said", "last"),
    [
        ("planned", 0, RENTED, r"down +every machine is shut down; the run's records are in \S+/up"),
        pytest.param(
            "interrupted",
            1,
            "stopped: ^C or SIGTERM ended the run",
            r"down +every machine is shut down; the run's records are in \S+/up",
            marks=STOPPED_AT_WORK,
        ),
    ],
    ids=["served to its planned end", "a ^C while it serves"],
)
def test_up_serves_its_endpoint_and_tears_the_ring_down_however_the_serving_ends(
    fake_net, tmp_path, monkeypatch, ending, status, said, last
):
    """`up` of Qwen3.8-27B on a placement whose steps pass sets the ring up with no gate run, prints the endpoint
    alone on stdout once the tunnel forwards it, and the endpoint answers through the tunnel with the driver at the
    model's K of 3. Served to its planned end, every box is destroyed and it exits 0; at a ^C while it serves, every
    box is destroyed and it exits 1. A run that dropped the teardown's `finally`, wrote anything else on stdout or
    gated a ring the plan never gates would fail one of them."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    vast, net = tmp_path / "vast", fake_net(RING)
    placement = net.placed(vast, model_id=QWEN)
    boxes_ready(net.homes)
    run_dir = tmp_path / "up"
    run_dir.mkdir()
    place_dir = run_dir / runs.PLACE

    def place(argv: Sequence[str]) -> int:
        if argv[0] == "seed":
            shutil.copytree(placement, place_dir, dirs_exist_ok=True)
        if argv[0] == "burst":
            records.write(place_dir, records.BURST, BURST)
        return 0

    err, out, answered = io.StringIO(), io.StringIO(), []
    lines = Lines(tmp_path / "lines.log", err=err, out=out, rich=False)
    asked = up_inputs.Asked(model=QWEN, hours=3600.0 if ending == "interrupted" else 1.0 / 3600, seed_options=OPERATOR)
    watcher = watched(out, answered, interrupt=ending == "interrupted")
    # why: the listings after each destroy wait LIST_PAUSE_S apart, which the stand-in vast doesn't need, and each
    # case takes a local port the kernel gives, so cases run at once never both find 8400 free and race for it
    reach = up.Reach(place=place, prepare=short, ending=down.Options(pause_s=0.0), port=0)
    with (run_dir / up.LOG).open("w", encoding="utf-8") as log:
        ended = up.run_in(lines, log, run_dir, asked, SETUP, reach=reach)
    lines.close()
    watcher.join(timeout=10)
    words = json.loads((net.homes["b3"] / OUT / "serve" / "main" / "words.json").read_text())
    said_lines = err.getvalue().splitlines()

    assert (ended, ENDPOINT.fullmatch(out.getvalue()) is not None, answered) == (status, True, [200])
    assert (words[words.index("--draft-length") + 1], (place_dir / records.GATES).exists()) == ("3", False)
    assert (said in said_lines, re.fullmatch(last, said_lines[-1]) is not None) == (True, True)
    assert net.listed(vast) == OTHERS


@pytest.fixture
def hangup_restored() -> Iterator[None]:
    """SIGHUP's handler put back once the test ends, since `up.run` ignores SIGHUP in this process for good."""
    handler = signal.getsignal(signal.SIGHUP)
    yield
    signal.signal(signal.SIGHUP, handler)


@pytest.mark.model
@pytest.mark.assertion("UP-10")
@pytest.mark.usefixtures("repository", "hangup_restored")
def test_down_ends_the_box_up_left_under_the_run_name_up_closes_with(fake_net, tmp_path, monkeypatch, capsys):
    """`up` of Qwen3.8-27B served for a second, whose teardown can't destroy the body b2 since the provider fails its
    destroy, exits 3 with b2 left, its last line naming the command that ends the run; that command, `down` with the
    run's name through the command's entry point, once the provider destroys boxes again, ends b2 and exits 0 with
    only the other owner's box listed. An `up` whose run folder `down` doesn't find, whose line named another run or
    no command, or that returned 0 with a box kept, and a `down` that couldn't end a run `up` left, each fail it."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    vast, net = tmp_path / "vast", fake_net(RING)
    placement, rows = net.placed(vast, model_id=QWEN), vast / "instances.json"
    listed = json.loads(rows.read_text())
    rows.write_text(json.dumps([row | {"destroy_fails": row["id"] == 7002} for row in listed]))
    boxes_ready(net.homes)

    def place(argv: Sequence[str]) -> int:
        place_dir = Path(argv[argv.index("--run-dir") + 1])
        if argv[0] == "seed":
            shutil.copytree(placement, place_dir, dirs_exist_ok=True)
        if argv[0] == "burst":
            records.write(place_dir, records.BURST, BURST)
        return 0

    asked = up_inputs.Asked(model=QWEN, hours=1.0 / 3600, seed_options=OPERATOR)
    reach = up.Reach(place=place, prepare=short, ending=down.Options(pause_s=0.0), port=0)
    status = up.run(asked, SETUP, reach=reach)
    last = capsys.readouterr().err.splitlines()[-1]
    rows.write_text(json.dumps([row | {"destroy_fails": False} for row in json.loads(rows.read_text())]))
    # why: `down`'s listings after each destroy wait 20 s apart, which the stand-in vast doesn't need, and the command
    # takes no options
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    ended = main(["down", last.rsplit(" ", 1)[-1]])

    assert (status, re.fullmatch(r"failed: .+; end them with \S+ down [0-9a-f]{4}", last) is not None) == (3, True)
    assert (ended, net.listed(vast)) == (0, OTHERS)


# why: what a terminal draws that isn't text: escape sequences (CSI, OSC and the two-byte ones), carriage returns and
# backspaces, which move the cursor
DRAWING = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*\x07|[()][0-9A-Za-z]|[=>78])|[\r\x08]")
# units: seconds a step of the typist waits for what it looks for
WAIT_S = 10.0
# units: seconds between the serving's looks and between each box's pulls, so the toolbar shows the tail's sessions
# within the test's seconds rather than its minute
LOOK_S = 0.2
PULLS = part_pull.Pulling(every_s=LOOK_S)
# why: a terminal's report of the cursor's place (CPR), asked and answered, which prompt_toolkit needs before it draws
# its toolbar
WHERE_IS_THE_CURSOR, CURSOR_AT_TOP = b"\x1b[6n", b"\x1b[1;1R"


class Pty:
    """A pseudo-terminal 100 columns wide: its follower opened to read and to write, as the run's stdin and stderr or
    its stdout, and what's written there read off its leader as it comes, so it never fills, its drawing dropped. It
    answers each request for the cursor's place with the top row, as a terminal answers, so prompt_toolkit knows the
    rows under its prompt and draws the toolbar there."""

    def __init__(self) -> None:
        self.leader, follower = pty.openpty()
        fcntl.ioctl(follower, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 100, 0, 0))
        self.keys: TextIO = open(os.dup(follower), encoding="utf-8")  # noqa: SIM115  # why: closed by `close`
        self.shows: TextIO = open(follower, "w", encoding="utf-8", buffering=1)  # noqa: SIM115  # why: as above
        self.drawn, self.at, self.hung = "", 0, False
        self._changed = threading.Condition()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        with contextlib.suppress(OSError):  # why: the leader reads EIO once the follower closes, which ends the reads
            while not self.hung and (chunk := os.read(self.leader, 65536)):
                os.write(self.leader, CURSOR_AT_TOP * chunk.count(WHERE_IS_THE_CURSOR))
                with self._changed:
                    self.drawn += decoder.decode(chunk)
                    self._changed.notify_all()

    def text(self) -> str:
        """Everything drawn so far, as text."""
        with self._changed:
            return DRAWING.sub("", self.drawn)

    def until(self, pattern: str) -> str:
        """Wait for `pattern` to show past what the last wait found: `pattern` once it does, else, after WAIT_S, what
        was drawn instead."""
        compiled = re.compile(pattern)
        with self._changed:
            self._changed.wait_for(lambda: compiled.search(DRAWING.sub("", self.drawn), self.at), timeout=WAIT_S)
        found = compiled.search(self.text(), self.at)
        if found is None:
            return f"no {pattern!r} past {self.text()[self.at :]!r}"
        self.at = found.end()
        return pattern

    def type(self, keys: str) -> None:
        """Type `keys`, as the user's keyboard does."""
        os.write(self.leader, keys.encode())

    def hang_up(self) -> None:
        """Close the leader under the follower, as a terminal emulator does as its window closes, once a byte written
        to the follower has woken the last read."""
        self.hung = True
        os.write(self.shows.fileno(), b"\0")
        self._reader.join(timeout=WAIT_S)
        os.close(self.leader)

    def close(self) -> None:
        """Close both ends, once the reads have taken what's written."""
        self.keys.close()
        with contextlib.suppress(OSError):  # why: a follower hung up fails the flush of what the run wrote after
            self.shows.close()
        if not self.hung:
            self._reader.join(timeout=WAIT_S)
            os.close(self.leader)


@pytest.fixture
def terminals(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Pty, Pty]]:
    """Two terminals as the user's: the keyboard and the chat on one, which `served_up` makes stdin and stderr, and
    stdout on the other, so the endpoint's line is read alone; every line is plain, so the test reads text."""
    keyboard, screen = Pty(), Pty()
    for name, value in (("NO_COLOR", "1"), ("TERM", "xterm-256color")):
        monkeypatch.setenv(name, value)
    yield keyboard, screen
    keyboard.close()
    screen.close()


def served_up(
    fake_net,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminals: tuple[Pty, Pty],
    asked: up_inputs.Asked,
    typist: Callable[[], None],
    *,
    seeding: Callable[[], None] = lambda: None,
) -> tuple[int, Path]:
    """`up.run` of `asked` on the fake ring of Qwen3.8-27B whose steps pass, the stand-in endpoint on its tail beside
    other clients' sessions (`others_in_flight`), with `terminals` as its streams, while `typist` types in a thread of
    its own and `seeding` runs as placement seeds the ring: the exit status, once the typist has ended, and the
    stand-in's folder. The streams are set in the test's own phase, since pytest sets its capture's again as each phase
    starts."""
    keyboard, screen = terminals
    monkeypatch.setattr(sys, "stdin", keyboard.keys)
    monkeypatch.setattr(sys, "stderr", keyboard.shows)
    monkeypatch.setattr(sys, "stdout", screen.shows)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    vast, net = tmp_path / "vast", fake_net(RING)
    placement = net.placed(vast, model_id=QWEN)
    boxes_ready(net.homes)
    others_in_flight(net.homes["b3"] / OUT / "serve" / "main")

    def place(argv: Sequence[str]) -> int:
        place_dir = Path(argv[argv.index("--run-dir") + 1])
        if argv[0] == "seed":
            seeding()
            shutil.copytree(placement, place_dir, dirs_exist_ok=True)
        if argv[0] == "burst":
            records.write(place_dir, records.BURST, BURST)
        return 0

    reach = up.Reach(
        place=place, prepare=short, ending=down.Options(pause_s=0.0), port=0, look_s=LOOK_S, pulling=PULLS
    )
    typing = threading.Thread(target=typist, daemon=True)
    typing.start()
    status = up.run(asked, SETUP, reach=reach)
    typing.join(timeout=WAIT_S)
    return status, net.homes["b3"] / OUT / "serve" / "main"


# why: the toolbar under the prompt as a look at the ring draws it: the three stages up, the spend so far at three
# boxes of 0.1 USD/h, the time left of the serving's minute, and the one other request in flight
TOOLBAR = r" 3 of 3 stages up   0\.\d\d USD so far, 0\.30 USD/h   (\d+ min )?\d+ s left   1 other request"
# why: the user's keys through every cell of the chat's keys, each typed once what it waits for shows: a turn once the
# chat opens, its reply cut at the context's end, a reply stopped at Ctrl-C, a turn the endpoint refuses as too long
# for the context, a turn whose reasoning reaches the chat's limit, a typed line cleared at Ctrl-C and then Ctrl-D on
# the empty line, Enter at the footer, Enter on the empty line once the other request shows, `/exit` once the whole
# toolbar shows, and Ctrl-C at the footer. A redraw writes only the cells that changed, which the text, its drawing
# dropped, can't piece together, so the whole toolbar shows only as a prompt draws afresh, as it does after Enter
STEPS = (
    ("chat +type to talk", "hello\r"),
    ("tok/s per sequence(.|\n)*stopped: the conversation filled the model's 8,192 tokens(.|\n)*\n>", "slow\r"),
    ("Thinking slowly", "\x03"),
    ("stopped: Ctrl-C ended the reply(.|\n)*\n>", "long\r"),
    ("refused: the conversation doesn't fit the model's 8,192 tokens(.|\n)*fix +/new(.|\n)*\n>", "ponder\r"),
    ("stopped: the reasoning reached the chat's limit of 8,192 tokens before an answer(.|\n)*\n>", "abc\x03\x04"),
    ("chat +closed", "\r"),
    ("chat +type to talk(.|\n)*1 other request", "\r"),
    (TOOLBAR, "/exit\r"),
    ("chat +closed", "\x03"),
)


def typed(keyboard: Pty, done: list[str]) -> Callable[[], None]:
    """The typist of STEPS on `keyboard`, which keeps in `done` each wait it passed and, at the first that fails, what
    was drawn instead, and stops there."""

    def steps() -> None:
        for wait, keys in STEPS:
            done.append(keyboard.until(wait))
            if done[-1] != wait:
                return
            keyboard.type(keys)

    return steps


@STOPPED_AT_WORK
@pytest.mark.model
@pytest.mark.assertion("UP-13")
@pytest.mark.usefixtures("repository", "hangup_restored")
def test_the_chat_under_the_endpoint_keeps_the_ring_serving_until_ctrl_c_at_its_footer(
    fake_net, tmp_path, monkeypatch, terminals
):
    """`up` of Qwen3.8-27B with all three streams terminals opens the chat under the endpoint, and the keys typed at it
    do what the chat's table says: a turn's reply streams with its numbers under it, and a line pointing to `/new` once
    the context's end cut it, its request naming no token limit, since Qwen's context of 8,192 can't surely hold the
    chat's limit after the prompt; Ctrl-C stops a reply that streams, the endpoint sees its client go, and the chat
    stays open; a turn the endpoint refuses as too long for the model's context shows `/new` as its fix; a turn whose
    reasoning reaches the chat's limit of 8,192 tokens with no limit named, as on every turn at Qwen's context, is
    stopped by the chat itself, the endpoint sees its client go, and the line under it asks for a narrower question,
    since no later turn holds a reply without an answer; Ctrl-C clears a typed line, so Ctrl-D on the line then leaves;
    Enter at the footer opens the chat again; `/exit` leaves; and only Ctrl-C at the footer ends the ring, exit 1. The
    second turn carries the first with its answer and no reasoning, and neither names a sampling setting; stdout holds
    the endpoint alone; the run's log holds each reply's line and no text of the conversation; the deadline's warning
    prints above the prompt, and the toolbar under it shows the stages up, the spend of the cap at the ring's USD an
    hour, the time left and the one other client's request the tail's records hold in flight; and the terminal takes
    its keys as signals again once the run ends. A Ctrl-C the terminal turned into a signal, one that ended the ring
    from the chat, a Ctrl-C that left the line, a turn without its history, a limit the endpoint would refuse, a reply
    left running past the chat's limit, a reply's numbers counted otherwise, a cut reply or a refusal drawn or logged
    without its line or its fix, a toolbar that counted a finished session or a stage wrongly, or a terminal left raw
    would fail it."""
    keyboard, screen = terminals
    done: list[str] = []
    asked = up_inputs.Asked(model=QWEN, hours=1.0 / 60, seed_options=OPERATOR)

    status, endpoint = served_up(fake_net, tmp_path, monkeypatch, terminals, asked, typed(keyboard, done))
    asked_for = [json.loads(line) for line in (endpoint / "requests.jsonl").read_text().splitlines()]
    (log,) = (tmp_path / "data").glob("**/lines.log")
    replies = [line for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("reply ")]
    drawn = keyboard.text()

    signalling = bool(termios.tcgetattr(keyboard.keys)[tty.LFLAG] & termios.ISIG)

    assert (done, status, re.fullmatch(r"http://localhost:\d+/v1\n", screen.text()) is not None, signalling) == (
        [wait for wait, _ in STEPS],
        1,
        True,
        True,
    )
    assert sorted(asked_for[0]) == ["messages", "model", "pluralis", "stream", "stream_options"]
    assert [message["content"] for message in asked_for[1]["messages"]] == ["hello", "Hi there.", "slow"]
    last = [asked["messages"][-1]["content"] for asked in (asked_for[3], asked_for[4])]
    assert (asked_for[2], last, asked_for[5:]) == ({"cancelled": True}, ["long", "ponder"], [{"cancelled": True}])
    assert re.fullmatch(
        r"reply +\d+\.\d tok/s per sequence, first token \d\.\d\d s, 4\.0 tokens a step, 9 tokens, "
        r"context 21 of 8,192",
        replies[0],
    )
    assert (replies[1:4], "Hi there" in log.read_text(encoding="utf-8")) == (
        [
            "reply   stopped: the conversation filled the model's 8,192 tokens of context; /new starts another",
            "reply   stopped after 1 token",
            "reply   refused after 0 tokens (context_too_long)",
        ],
        False,
    )
    assert re.fullmatch(r"reply +one delivery, so no rate, first token \d\.\d\d s, 8192 tokens", replies[4])
    cut = "the reasoning reached the chat's limit of 8,192 tokens before an answer; ask a narrower question"
    assert replies[5:] == [f"reply   stopped: {cut}"]
    assert "warn    the serving ends in 1 min" in drawn


@pytest.mark.parametrize(
    ("prompt_tokens", "limit"),
    [(12, chat_stream.REPLY_TOKENS), (245_744, chat_stream.REPLY_TOKENS), (245_745, None)],
    ids=["a second turn early in the context", "room for the limit twice over exactly", "one token short of it"],
)
@pytest.mark.unit
@pytest.mark.assertion("UP-13")
def test_the_chat_names_its_reply_limit_only_while_its_conversation_surely_leaves_room_for_it(prompt_tokens, limit):
    """After a kept turn of `prompt_tokens` and 9 committed tokens in a 262,144-token context at K = 5, the next turn,
    "hi", names the chat's limit of 8,192 tokens while the room it leaves, 262,128 less the prompt by hand, holds the
    limit twice over, and none from one token under that, so the turn stops the reply itself; it carries the kept
    turn's answer. A chat that named no limit would let one reply hold the endpoint's one slot for hours, and one that
    left the kept tokens, K or the line out of the room would name a limit past the endpoint's room, which refuses a
    conversation that still fits."""
    conversation = chat_stream.Conversation(positions=262_144, draft_length=5)
    timing = chat_stream.Timing(prompt_tokens=prompt_tokens, deliveries=[Delivery(at_s=0.0, tokens=9)])
    conversation.keep("hello", "Hi there.", timing)

    body = json.loads(conversation.request("m", "hi"))

    assert (body.get("max_tokens"), [message["content"] for message in body["messages"]]) == (
        limit,
        ["hello", "Hi there.", "hi"],
    )


# why: `up` serving without the chat: told so with `--no-chat`, as the command's parser reads it, or on a terminal
# whose window closes as placement seeds the ring, before the chat opens, or under the open chat; each with the chat's
# lines its run logs, cut where a closed terminal's line names what failed
WITHOUT_THE_CHAT = (
    (["--no-chat"], "", []),
    ([], "at the seed", ["chat    closed: the terminal closed"]),
    ([], "under the chat", [f"chat    {chat.OPENING}", "chat    closed: the terminal closed"]),
)
# why: a login shell's stand-in, as a terminal's tab runs one: the leader of a session whose controlling terminal the
# keyboard is, which says so once it is and then waits; the window's close hangs the keyboard up, which ends the shell
# with SIGHUP, and once the shell has exited macOS takes the terminal from every process that holds it, as Linux does
# at the hang-up itself
SHELL = """
import fcntl, signal, termios
signal.signal(signal.SIGHUP, signal.SIG_DFL)
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
print(flush=True)
signal.pause()
"""


@pytest.fixture
def close_window(terminals: tuple[Pty, Pty]) -> Iterator[Callable[[], None]]:
    """The keyboard's window closing, its shell (SHELL) leading its session until then: the keyboard hung up and the
    shell ended by the hang-up. A shell still running as the test ends is killed."""
    keyboard, _ = terminals
    with subprocess.Popen(
        [sys.executable, "-c", SHELL], stdin=keyboard.keys, stdout=subprocess.PIPE, start_new_session=True
    ) as shell:
        assert shell.stdout is not None
        shell.stdout.readline()

        def closed() -> None:
            keyboard.hang_up()
            shell.wait(timeout=WAIT_S)

        yield closed
        shell.kill()


def logged(home: Path, text: str) -> None:
    """Wait for `text` in the log of the run under `home`, for WAIT_S at most."""
    end = time.monotonic() + WAIT_S
    while not any(text in log.read_text(encoding="utf-8") for log in home.glob("**/lines.log")):
        if time.monotonic() > end:
            return
        time.sleep(LOOK_S)


@STOPPED_AT_WORK
@pytest.mark.model
@pytest.mark.assertion("UP-13")
@pytest.mark.usefixtures("repository", "hangup_restored")
@pytest.mark.parametrize(
    ("flags", "closes", "said"),
    WITHOUT_THE_CHAT,
    ids=["--no-chat", "terminal closed before the chat opens", "terminal closed under the open chat"],
)
def test_up_serves_on_without_the_chat_under_no_chat_or_once_its_terminal_closes(  # noqa: PLR0913, PLR0917  # why: five fixtures and a row's three columns
    fake_net, tmp_path, monkeypatch, terminals, close_window, flags, closes, said
):
    """`up` on three terminals serves without the chat as it did before it: under `--no-chat`, as the command's parser
    reads it, no chat opens; on a terminal whose window closes as `up` sets the ring up, the chat doesn't open, and
    under the open chat it ends, each with one line in the run's log. Each way the endpoint answers after, and the
    first ^C ends the ring, exit 1. A flag the parser dropped, a chat that opened anyway, or one that took its
    terminal's close into the run, a closed terminal's setting at the chat's open among them, would fail it."""
    keyboard, screen = terminals
    words = command_line().parse_args(["up", "deepseek-v4-flash", *flags])
    asked = replace(up_inputs.asked_of(words, ()), model=QWEN, hours=1.0 / 60, seed_options=OPERATOR)
    answered: list[int] = []

    def typist() -> None:
        if screen.until(r"http://localhost:\d+/v1") != r"http://localhost:\d+/v1":
            return
        if closes == "under the chat" and keyboard.until("chat +type to talk") == "chat +type to talk":
            close_window()
        if said:
            logged(tmp_path / "data", said[-1])
        with urllib.request.urlopen(f"{screen.text().strip()}/models", timeout=5) as reply:  # noqa: S310  # why: the test's own loopback endpoint
            answered.append(reply.status)
        os.kill(os.getpid(), signal.SIGINT)

    seeding = close_window if closes == "at the seed" else lambda: None
    status, _ = served_up(fake_net, tmp_path, monkeypatch, terminals, asked, typist, seeding=seeding)
    (log,) = (tmp_path / "data").glob("**/lines.log")
    text = log.read_text(encoding="utf-8")
    chatted = [line.split(" (")[0] for line in text.splitlines() if line.startswith("chat ")]

    assert (status, answered, chatted, "stopped: ^C or SIGTERM ended the run" in text) == (1, [200], said, True)


# why: `up` as a job of an interactive shell, on the terminal the shell's session holds, as a terminal tab runs it: the
# shell, the session's leader, forks the job into a process group of its own, which takes the terminal ("fg") or
# leaves it to the shell ("&") and opens the chat as `up` does once its endpoint is up (`chat.opened`), serving on
# until its chat lines end in a close or a refusal; the shell exits with the job's status, or 128 and the signal that
# stopped it
JOB = """
import fcntl, os, re, signal, sys, termios, time
from pathlib import Path

fcntl.ioctl(0, termios.TIOCSCTTY, 0)
log, how = Path(sys.argv[1]), sys.argv[2]
job = os.fork()
if job == 0:
    os.setpgid(0, 0)
    if how == "fg":
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTTOU})
        os.tcsetpgrp(0, os.getpgrp())
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTTOU})
    from pluralis.cli import chat, console
    from pluralis.cli.chat_stream import Conversation

    lines = console.Lines(log, err=sys.stderr, out=sys.stdout, rich=False)
    terminal, conversation = console.terminal_of(True), Conversation(positions=8, draft_length=0)
    with chat.opened(lines, terminal, url="http://localhost:9/v1", model="m", conversation=conversation):
        end = time.monotonic() + 5
        while time.monotonic() < end and not re.search("chat +(closed|not opened)", log.read_text()):
            time.sleep(0.05)
    lines.close()
    os._exit(0)
_, status = os.waitpid(job, os.WUNTRACED)
if os.WIFSTOPPED(status):
    os.kill(job, signal.SIGKILL)
    sys.exit(128 + os.WSTOPSIG(status))
sys.exit(os.waitstatus_to_exitcode(status))
"""
# why: the two places a shell runs `up`: in the background, where the chat doesn't open and the run serves on, and in
# the foreground, where Ctrl-Z and Ctrl-\ typed at the chat stop and end nothing, Ctrl-C clears the line the literal
# Ctrl-Z left, as prompt_toolkit inserts it, and Ctrl-D then leaves
JOBS = (
    ("&", "", [f"chat    {chat_terminal.BACKGROUND}"]),
    ("fg", "\x1a\x1c\x03\x04", [f"chat    {chat.OPENING}", f"chat    {chat.CLOSED}"]),
)


@pytest.mark.model
@pytest.mark.assertion("UP-13")
@pytest.mark.parametrize(("how", "keys", "said"), JOBS, ids=["background", "foreground"])
def test_the_chat_opens_only_in_the_foreground_where_no_key_typed_at_it_signals(terminals, tmp_path, how, keys, said):
    """`up`'s chat in a shell's job, on the terminal the job's session holds: started with `&`, the chat says it
    doesn't open and the run serves on; in the foreground, Ctrl-Z and Ctrl-\\ typed at the chat neither stop nor end
    the run, and Ctrl-D leaves the chat. A chat that set or read a terminal another job holds, which SIGTTOU or
    SIGTTIN stops, or a key the terminal turned into SIGTSTP or SIGQUIT would fail it."""
    keyboard, _ = terminals
    log = tmp_path / "lines.log"
    job = subprocess.Popen(
        [sys.executable, "-c", JOB, str(log), how],
        stdin=keyboard.keys,
        stdout=keyboard.shows,
        stderr=keyboard.shows,
        start_new_session=True,
    )
    if keys and keyboard.until("chat +type to talk") == "chat +type to talk":
        keyboard.type(keys)
    ended = job.wait(timeout=WAIT_S)
    chatted = [line for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("chat ")]

    assert (ended, chatted) == (0, said)
