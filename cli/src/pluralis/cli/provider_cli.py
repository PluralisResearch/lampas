"""One call of a provider's CLI, vast's, gcloud or the AWS CLI, within a time and a size bound: its reply decoded
within the contracts' nesting bound, or why there is none, a failed call in the CLI's own words (`said`).

A call runs with no prompt and its standard input at /dev/null. Its standard output and error output are read up to
REPLY_LIMIT bytes in all, its time bound holding while the pipes are read and while the CLI is waited for, and a CLI
past either bound is killed; every CLI is reaped before the call returns. Only a `keyed` call, vast's, has the vast key
in its environment, and its XDG folders (XDG_FOLDERS) sit in a folder made for it, since vast CLI 1.5.1 keeps its saved
key and two-factor session there, copies a legacy `~/.vast_api_key` there, and on a key vast refuses deletes the
session and tries the saved key: a mistyped key can't cost the user their session or read the account of another key.
A JSON reply is decoded from its UTF-8 text within the contracts' nesting bound, as `pluralis.testing.weights_manifest`
decodes a manifest.
"""

import contextlib
import os
import selectors
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli import stops
from pluralis.cli.vast import KEY_VARIABLE, masked
from pluralis.contracts.canonical import nesting_depth
from pluralis.contracts.limits import MAX_DOCUMENT_DEPTH

# units: seconds. A vast, gcloud or AWS CLI call past CALL_TIMEOUT_S is a wedged CLI or a network that doesn't answer
CALL_TIMEOUT_S: Final = 60.0
# units: bytes. A reply the check reads (vast's user record, gcloud's configuration listing or token, STS's identity)
# is a few KiB, and a call's time bound doesn't bound its memory, so a reply past REPLY_LIMIT is no reply and its CLI
# is ended rather than read on
REPLY_LIMIT: Final = 2**20
# units: bytes. One read of a reply, a pipe's buffer on Linux
READ_CHUNK: Final = 64 * 1024
# units: characters of a provider's own words a line keeps
SAID_LIMIT: Final = 300
# why: the word gcloud's and the AWS CLI's error lines carry (`ERROR: (gcloud.auth...)`, `aws: [ERROR]: ...`), from
# which their words for a failure start; output with no such line ends on its words, as a Python traceback does
ERROR_MARK: Final = "ERROR"
# why: gcloud asks nothing of a call with prompts off, so a call never waits on a terminal it doesn't have
NO_PROMPTS: Final = {"CLOUDSDK_CORE_DISABLE_PROMPTS": "1"}
# why: the XDG base folders, under which vast CLI 1.5.1 keeps its key files and session, its cache and its state, each
# given its own folder inside the vast call's folder; the home stays the user's, where a CLI's own code may live
XDG_FOLDERS: Final = {
    "XDG_CONFIG_HOME": "config",
    "XDG_CACHE_HOME": "cache",
    "XDG_STATE_HOME": "state",
    "XDG_DATA_HOME": "data",
}
# why: what a line tells the user to do after a read that may pass, and after one the network kept from answering
LATER: Final = "rerun later"
NETWORK: Final = "check the network and rerun"
NOT_JSON: Final = "a reply that isn't the JSON asked for"


@dataclass(frozen=True, slots=True)
class Replied:
    """A provider CLI's call that exited 0: its standard output and its error output."""

    out: bytes
    err: bytes


@dataclass(frozen=True, slots=True)
class Failed:
    """A provider CLI's call, or the read of its reply, that failed: why, in the provider's own words where it gave
    some, and what the user can do."""

    why: str
    action: str


def call(argv: Sequence[str], *, keyed: bool = False, timeout_s: float = CALL_TIMEOUT_S) -> Replied | Failed:
    """One call of a provider's CLI that exits 0 within `timeout_s`, its standard output and its error output read up
    to REPLY_LIMIT bytes in all; or why it failed: a CLI that doesn't start, doesn't answer in time or replies past
    REPLY_LIMIT, each named by its bound, and one that exits otherwise in its own words (`said`). A CLI past either
    bound is killed, and every CLI is reaped before the call returns. Only a `keyed` call, the vast CLI's, has the vast
    key in its environment, with its XDG folders in a folder made for the call."""
    name = Path(argv[0]).name
    late = Failed(why=f"no answer within {timeout_s:g} s", action=NETWORK)
    with tempfile.TemporaryDirectory() if keyed else contextlib.nullcontext() as own:
        made = {variable: str(Path(own, folder)) for variable, folder in XDG_FOLDERS.items()} if own else {}
        environment = {key: value for key, value in os.environ.items() if keyed or key != KEY_VARIABLE}
        deadline = time.monotonic() + timeout_s
        try:  # boundary: a provider's CLI; one that can't start is a failed call
            process = subprocess.Popen(  # noqa: S603  # why: a CLI found on PATH, its arguments a list, no shell
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=environment | NO_PROMPTS | made,
            )
        except OSError as error:
            return Failed(why=f"it didn't start ({error.strerror})", action=f"check that {name} runs")
        with process:
            try:  # why: a CLI still running at its deadline, or once a stop ends the read, is killed, then reaped
                read = _read(process, deadline, late)
                try:  # boundary: a provider's CLI; one still running at its deadline is a failed call
                    status = process.wait(max(deadline - time.monotonic(), 0.0)) if isinstance(read, Replied) else None
                except subprocess.TimeoutExpired:
                    read, status = late, None
            finally:
                if process.poll() is None:
                    process.kill()
    if isinstance(read, Failed) or status == 0:
        return read
    return Failed(why=said(read.err) or f"exit {status}", action=f"fix what {name} says, then rerun")


def replied[T](kind: type[T], *argv: str) -> T | Failed:
    """The reply of one call of a provider's CLI that exits 0 (`call`), decoded as JSON of `kind`, or why there is
    none."""
    called = call(argv)
    if isinstance(called, Failed):
        return called
    reply = decoded(called.out, lambda text: msgspec.json.decode(text, type=kind))
    return Failed(why=NOT_JSON, action=LATER) if reply is None else reply


def decoded[T](data: bytes, decode: Callable[[str], T]) -> T | None:
    """A provider's reply decoded by `decode` from its UTF-8 text; None for a reply that isn't UTF-8 text, for one
    nested past the contracts' bound, refused before it's decoded since a decoder recurses once a level, even through
    a value it skips, and for one `decode` refuses as not JSON of its kind. The bound's scan reads a quote, a backslash
    or a bracket as one byte, as UTF-8 writes them, so `decode` reads the text and never the bytes, which json would
    also read as UTF-16 or UTF-32, where an escaped quote ends a string for the scan and hides the nesting after it."""
    try:  # boundary: a provider's reply; one that isn't UTF-8 text, or isn't JSON of its kind, is no reply
        text = data.decode()
        return None if nesting_depth(data) > MAX_DOCUMENT_DEPTH else decode(text)
    except (msgspec.DecodeError, ValueError):
        return None


def said(err: bytes) -> str:
    """A provider CLI's own words for a failure, from its error output: its lines from the first that holds ERROR_MARK,
    else its last line, the vast key masked, as one printable line cut to SAID_LIMIT characters."""
    lines = [line for line in err.decode(errors="replace").splitlines() if line.strip()]
    start = next((index for index, line in enumerate(lines) if ERROR_MARK in line), len(lines) - 1)
    return printable(masked("\n".join(lines[start:])))[:SAID_LIMIT]


def printable(text: str) -> str:
    """`text` as one line: each run of whitespace and unprintable characters one space."""
    return " ".join("".join(char if char.isprintable() else " " for char in text).split())


def _read(process: subprocess.Popen[bytes], deadline: float, late: Failed) -> Replied | Failed:
    """A call's standard output and error output, each read from its pipe to its end; or why not: the two past
    REPLY_LIMIT bytes in all, or `late` for a pipe still open at `deadline`, the monotonic time its call ends. It reads
    the pipes itself, so no more than one READ_CHUNK a pipe past REPLY_LIMIT is ever held, and looks every LOOK_S, so
    in a pool's worker the operator's stop ends the read at once (`pluralis.cli.stops.check`)."""
    streams = (process.stdout, process.stderr)
    read = {stream.fileno(): bytearray() for stream in streams if stream is not None}
    with selectors.DefaultSelector() as selector:
        for descriptor in read:
            selector.register(descriptor, selectors.EVENT_READ)
        while (
            selector.get_map()
            and sum(map(len, read.values())) <= REPLY_LIMIT
            and (left := deadline - time.monotonic()) > 0
        ):
            stops.check()
            for key, _ in selector.select(min(left, stops.LOOK_S)):
                chunk = os.read(key.fd, READ_CHUNK)
                read[key.fd] += chunk
                if not chunk:
                    selector.unregister(key.fd)
        if sum(map(len, read.values())) > REPLY_LIMIT:
            return Failed(why=f"its reply passed {REPLY_LIMIT // 2**20} MiB", action=LATER)
        if selector.get_map():
            return late
    out, err = (b"" if stream is None else bytes(read[stream.fileno()]) for stream in streams)
    return Replied(out, err)
