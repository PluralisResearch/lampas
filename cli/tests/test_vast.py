"""A vast CLI call's failure as the operator commands see it (`pluralis.cli.vast`), against stand-in CLIs that fail
as vast CLI 1.5.1 does: in transport, with requests' traceback, whose message holds the request's URL with the key in
its `api_key` query (`vastai/api/client.py`, `_build_url`), and the key as the environment gives it; and refused by the
API, with the JSON error it prints to stderr under --raw before it exits 0 (`vastai/cli/main.py`, `_emit_error`).
And how a process runs the pinned vast CLI where none is on PATH, through a stand-in uvx, and how much of a reply it
reads."""

import json
import secrets
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote_plus

import pytest

from pluralis.cli.vast import (
    KEY_MASK,
    KEY_VARIABLE,
    PIN,
    REPLY_BYTES,
    URL_MASK,
    RefusedError,
    Reply,
    Vast,
    VastError,
    found,
)

# why: requests' message for a refused connection, the URL as the CLI builds it, then the key as the CLI read it
FAILING = """#!@PYTHON@
import os, sys
from urllib.parse import quote_plus
key = os.environ["VAST_API_KEY"]
sys.stderr.write(
    "requests.exceptions.ConnectionError: HTTPSConnectionPool(host='console.vast.ai', port=443): Max retries exceeded"
    f" with url: /api/v1/instances/?api_key={quote_plus(key)} (Caused by NewConnectionError: refused); key {key}\\n"
)
sys.exit(1)
"""
# why: what vast CLI 1.5.1 prints under --raw when the API refuses a call, before it exits 0: the API's own msg, here
# one that holds the key, a URL with the key in its query, a line break and a tail of 300 x's, as an API's reply text
# may, such as an error page
REFUSING = """#!@PYTHON@
import json, os, sys
key = os.environ["VAST_API_KEY"]
msg = f"permission denied for key {key};\\nsee https://console.vast.ai/api/v0/users/current/?api_key={key} for scopes "
print(json.dumps({"error": True, "status_code": 403, "msg": msg + "x" * 300}), file=sys.stderr)
"""
# why: that refusal as the error says it, the key and the URL masked, the line break made a space, and the reason cut
# to its first 200 characters before the URL is masked: 126 up to the x's, the masked key in the URL's query among
# them, and 74 x's
SHOWN = (
    f"vastai show user: the API refused it with HTTP 403: permission denied for key {KEY_MASK}; see {URL_MASK}"
    f" for scopes {'x' * 74}"
)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-21")
@pytest.mark.parametrize(
    "key",
    ["0123456789abcdef" * 4, "vast-ab+cd/ef=gh"],
    ids=["hex-key", "key-a-url-encodes"],
)
def test_a_failed_calls_error_never_holds_the_vast_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str):
    """A listing whose CLI fails in transport raises an error naming the failure with the key masked, as given and as
    the URL encodes it. An error that kept the CLI's output as printed would carry the account's key into the run's
    log, its records and a CI job's artifact, which anyone who can read the repository downloads."""
    cli = tmp_path / "vastai"
    cli.write_text(FAILING.replace("@PYTHON@", sys.executable), encoding="utf-8")
    cli.chmod(0o755)
    monkeypatch.setenv(KEY_VARIABLE, key)

    with pytest.raises(VastError, match="Max retries exceeded") as raised:
        Vast(cli=str(cli)).listing()

    message = str(raised.value)
    assert (key in message, quote_plus(key) in message, message.count(KEY_MASK)) == (False, False, 2)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-22")
def test_a_call_the_api_refuses_is_a_refusal_with_its_status_and_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A call the API refuses, which the CLI reports as its JSON error and still exits 0 for, raises a refusal naming
    HTTP 403 and the API's reason in one line, cut to 200 characters, the key and the whole URL the reason held masked,
    a destroy whose reply is never read among them, and the call's status reads 403. One read as an unreadable reply
    hid why it failed, and a refused destroy passed for one sent, so the listings that followed blamed the provider;
    one that kept only the status left refused creates logged as HTTP 400 and nothing else, so nobody could tell why;
    one that masked a URL only up to the masked key in its query left the rest of the URL in the log; one that masked
    the URLs before the cut ran the URL pattern over a reply of any length."""
    cli = tmp_path / "vastai"
    cli.write_text(REFUSING.replace("@PYTHON@", sys.executable), encoding="utf-8")
    cli.chmod(0o755)
    key = secrets.token_hex(32)
    monkeypatch.setenv(KEY_VARIABLE, key)
    vast = Vast(cli=str(cli))

    with pytest.raises(RefusedError, match="HTTP 403: permission denied for key") as shown:
        vast.call("show", "user")
    with pytest.raises(RefusedError, match="HTTP 403: permission denied for key"):
        vast.call("destroy", "instance", "7001", "-y", reply=Reply.UNREAD)

    assert (str(shown.value), vast.refused("show", "user")) == (SHOWN, 403)


# why: uvx as a process meets it where no vast CLI is on PATH: each start writes its words and whether the vast key
# reached it to `starts` beside it, then prints the vast CLI of the environment it made for the requirement, here a
# stand-in that writes its words to `calls` and answers every call with an empty page of the listing
UVX = """#!@PYTHON@
import json, os, pathlib, sys
here = pathlib.Path(sys.argv[0]).parent
with (here / "starts").open("a") as starts:
    starts.write(json.dumps([sys.argv[1:8], "VAST_API_KEY" in os.environ]) + "\\n")
print(here / "environment" / "vastai")
"""
LISTING = """#!@PYTHON@
import json, pathlib, sys
with (pathlib.Path(sys.argv[0]).parent / "calls").open("a") as calls:
    calls.write(json.dumps(sys.argv[1:3]) + "\\n")
print(json.dumps({"success": True, "instances": [], "next_token": None, "total_instances": 0}))
"""


def stand_in(path: Path, text: str) -> None:
    """The program `text` at `path`, run by this interpreter."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace("@PYTHON@", sys.executable), encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.model
@pytest.mark.assertion("RENTAL-29")
def test_with_no_vast_cli_on_path_a_process_starts_uvx_once_for_every_call(tmp_path, monkeypatch):
    """With uvx on PATH and no vast CLI, three listings asked at once and two calls after them start uvx once between
    them, for the pinned CLI on a Python under 3.15 and without the vast key, and every call runs the CLI that uvx
    named. A uvx started for each call resolved the pin again and wrote uv's cache, and two such starts at once raced
    there, which lost Pro's run a719 an owner read."""
    stand_in(tmp_path / "bin" / "uvx", UVX)
    stand_in(tmp_path / "bin" / "environment" / "vastai", LISTING)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setenv(KEY_VARIABLE, secrets.token_hex(32))
    vast = Vast(cli=str(found()))

    with ThreadPoolExecutor(max_workers=3) as pool:
        listings = list(pool.map(lambda _: vast.listing(), range(3)))
    vast.call("show", "instance", "7001")
    vast.call("show", "user")

    starts = [json.loads(line) for line in (tmp_path / "bin" / "starts").read_text().splitlines()]
    calls = [json.loads(line) for line in (tmp_path / "bin" / "environment" / "calls").read_text().splitlines()]
    uvx_words = ["--quiet", "--python", "<3.15", "--from", PIN, "python", "-c"]
    assert (vast.cli, starts, listings) == (PIN, [[uvx_words, False]], [{}] * 3)
    assert (calls[-2:], 1 <= calls.count(["show", "instances"]) <= 2) == (
        [["show", "instance"], ["show", "user"]],
        True,
    )


@pytest.mark.model
@pytest.mark.assertion("RENTAL-29")
def test_a_reply_past_its_bound_fails_the_call(tmp_path):
    """A vast CLI that prints one byte past REPLY_BYTES fails its call with an error naming the bound. A call that read
    its reply whole held whatever the CLI printed in this machine's memory."""
    cli = tmp_path / "vastai"
    stand_in(cli, f"#!@PYTHON@\nimport sys\nsys.stdout.write('x' * {REPLY_BYTES + 1})\n")

    with pytest.raises(VastError, match="a reply past 16 MiB"):
        Vast(cli=str(cli)).call("show", "user")
