"""The real CLIs the rental tools call, for the clis lane's parser check (`test_real_parsers.py`): gcloud, the AWS CLI,
vast's CLI, ssh and scp, each found on PATH when the session starts, run with no credential of the operator's and with
nothing answering where it connects but gcloud's compute endpoint, a local server that refuses every request.

`clis` runs one argument list on one real CLI in an environment of its own: PATH, a home folder here and the CLI's own
settings, and nothing else of the caller's, so no key, token, profile or login of the operator's reaches it. Every
address it connects to but gcloud's endpoint is a port on this machine that nothing listens on, so each connection is
refused at once, and every proxy names that port too, so a call that names a real host fails at the proxy before it
leaves this machine.
gcloud has an `example` configuration with no account, in a configuration folder of its own, a made-up access token,
and its compute endpoint at a local server that answers every request at once with 400 and REFUSED_BY_ENDPOINT, so a
call reaches the checks gcloud makes only once credentials load (a filter's syntax, a firewall rule's `--rules`, a
missing `--zone`) and fails only at the server; the AWS CLI reads a configuration file of its own, whose every profile
the call names holds a made-up key and sends to the closed port in one attempt; vast's CLI has no key and sends there
(`VAST_URL`); ssh and scp connect there over no configuration file. A call that got through the CLI's parser then
fails on the server or the network, and `Clis.parsed` reads which from what the CLI printed, never from its exit
status alone, since vast CLI 1.5.1 exits 0 on some refusals and the AWS CLI's 255 is both a refused connection and a
refused value. A CLI missing from PATH fails the case that needs it, so a runner without one can't pass by skipping,
and so does one whose version isn't the one the lane pins (REQUIREMENTS). Each case records the versions of the CLIs it
found in its junit properties, the lane's record of what it ran on.

`recorder` puts a program in front of a stand-in: it writes each call's words to a log, one JSON list a line, then
runs the stand-in with them, so our code gets the stand-in's answers and goes on to its next call, and the log holds
every argument list the code built. With no stand-in, the call ends with ssh's own failure status, 255.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Final, override

import pytest

from pluralis.testing.fixtures import PortSlots

LOCAL: Final = "127.0.0.1"
NAMES: Final = ("gcloud", "aws", "vastai", "ssh", "scp")
# units: seconds. A real CLI that hasn't failed on the closed port by then has hung, which is a failure of its own,
# given the status HUNG, -1, which a CLI killed by SIGHUP ends with too; either way the call didn't parse
RUN_S: Final = 60.0
HUNG: Final = -1
# why: what the local compute endpoint answers each of gcloud's requests with, a line only a call that got through
# every check of gcloud's own reaches
REFUSED_BY_ENDPOINT: Final = "refused by the clis lane's local compute endpoint"
# why: the CLIs whose version the lane holds to a pin, each read from the closure the CI job installs
REQUIREMENTS: Final = {"vastai": Path(__file__).parents[4] / "tools" / "nightly" / "vast-requirements.txt"}
# why: the CLIs whose version line the lane records; scp is OpenSSH's, whose version is ssh's
VERSIONED: Final = ("gcloud", "aws", "vastai", "ssh")
# why: what each CLI prints once a call got through its parser and failed on the server or the network, any one of
# which proves the call parsed. gcloud's calls that need no request (`config get account`, `auth print-access-token`
# with a token file) exit 0, and so does `compute instances list` past a failed request (compute/allow_partial_error),
# while every check of gcloud's own exits 1 or 2
PROOFS: Final = {
    "gcloud": (REFUSED_BY_ENDPOINT,),
    "aws": ("Could not connect to the endpoint URL",),
    "vastai": ("Connection refused",),
    "ssh": ("Connection refused",),
    "scp": ("Connection closed",),
}
SUCCEEDS: Final = frozenset({"gcloud"})
# why: what marks a refusal even beside a proof. vast CLI 1.5.1 warns of a query field it doesn't know and sends it,
# answers a query it can't read with `Error:` and an exit 0, a destroy without -y with `Aborted.`, and its own
# ValueError as status 0; its import reads GPU names from the server, a failure that isn't the call's. scp's -q quiets
# ssh's own line about the refused connection, leaving only scp's, which a bad ssh option ends with too, and ssh's
# refusal of an option on the command line starts with `command-line`
REFUSALS: Final = {
    "gcloud": (),
    "aws": (),
    "vastai": ("Warning: Unrecognized field", "Error:  ", "Aborted.", '"status_code": 0', ": error: ", "gpu_names"),
    "ssh": ("command-line",),
    "scp": ("command-line", "usage:"),
}
RECORDER: Final = """\
import json, os, sys
log, target, *words = sys.argv[1:]
with open(log, "a", encoding="utf-8") as held:
    held.write(json.dumps(words) + "\\n")
if not target:
    sys.exit(255)
os.execv(target, [target, *words])
"""
WRAPPER: Final = '#!/bin/sh\nexec "@PYTHON@" -S "@RECORDER@" "@LOG@" "@TARGET@" "$@"\n'


@dataclass(frozen=True, slots=True)
class Outcome:
    """One real call: its words, its exit status and what it printed, stdout and stderr together."""

    words: tuple[str, ...]
    status: int
    output: str


@dataclass(frozen=True, slots=True)
class Clis:
    """The real CLIs found on PATH at the session's start, run in `home`'s sandboxes against the closed `port` and
    gcloud's compute `endpoint`, with each one's version line and the versions the lane pins."""

    found: dict[str, str]
    path: str
    home: Path
    port: int
    endpoint: str
    versions: dict[str, str]
    pins: dict[str, str]

    @property
    def url(self) -> str:
        """The closed port as a URL, where every endpoint and proxy of a sandbox points."""
        return f"http://{LOCAL}:{self.port}"

    def run(self, name: str, words: Sequence[str]) -> Outcome:
        """`words` on the real CLI `name`, in its sandbox (`env`), bounded by RUN_S."""
        if name not in self.found:
            pytest.fail(f"{name} isn't on PATH; the clis lane runs each argument list on the real CLI")
        if (pin := self.pins.get(name)) is not None and self.versions[name] != pin:
            pytest.fail(f"{name} on PATH is {self.versions[name]!r}, not its pinned {pin}; install the pin first")
        # why: ssh and scp read no configuration file, so the operator's own (a ProxyJump, an IdentityFile) stays out
        unread = ("-F", os.devnull) if name in {"ssh", "scp"} else ()
        argv = [self.found[name], *unread, *words]
        try:  # boundary: a real CLI that hangs is reported as hung, with whatever it printed
            done = subprocess.run(
                argv, env=self.env(name, words), capture_output=True, text=True, timeout=RUN_S, check=False
            )
        except subprocess.TimeoutExpired as error:
            # why: on POSIX the output a timed-out call printed so far comes as bytes, whatever `text` says
            printed = "".join(
                part.decode(errors="replace") if isinstance(part, bytes) else part or ""
                for part in (error.stdout, error.stderr)
            )
            return Outcome(tuple(words), HUNG, f"no end within {RUN_S:.0f} s: {printed}")
        return Outcome(tuple(words), done.returncode, done.stdout + done.stderr)

    def env(self, name: str, words: Sequence[str]) -> dict[str, str]:
        """The whole environment of one call of `name`: PATH, a home of its own, every proxy at the closed port but
        for this machine's own address, and the CLI's own settings; gcloud's configuration folder, the AWS CLI's
        configuration file with every profile the call names, and vast's server; gcloud's token file and compute
        endpoint."""
        env = {"PATH": self.path, "HOME": str(self.home / name), "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
        env |= dict.fromkeys(("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"), self.url)
        env |= {"NO_PROXY": LOCAL, "no_proxy": LOCAL}
        match name:
            case "gcloud":
                env |= {
                    "CLOUDSDK_CONFIG": str(self.home / "gcloud-config"),
                    "CLOUDSDK_AUTH_ACCESS_TOKEN_FILE": str(self.home / "gcloud-token"),
                    "CLOUDSDK_API_ENDPOINT_OVERRIDES_COMPUTE": self.endpoint,
                    "CLOUDSDK_CORE_CHECK_GCE_METADATA": "false",
                    "CLOUDSDK_CORE_DISABLE_PROMPTS": "1",
                    "CLOUDSDK_COMPONENT_MANAGER_DISABLE_UPDATE_CHECK": "true",
                    "CLOUDSDK_CORE_DISABLE_USAGE_REPORTING": "true",
                }
            case "aws":
                profiles = {words[at + 1] for at, word in enumerate(words[:-1]) if word == "--profile"}
                config = self.home / "aws" / "config"
                config.write_text("".join(_aws_profile(profile, self.url) for profile in sorted(profiles)))
                env |= {
                    "AWS_CONFIG_FILE": str(config),
                    "AWS_SHARED_CREDENTIALS_FILE": str(self.home / "aws" / "credentials"),
                    "AWS_EC2_METADATA_DISABLED": "true",
                    "AWS_PAGER": "",
                }
            case "vastai":
                # why: 1.5.1 reads its server from VAST_URL alone at import, where it asks for GPU names before any
                # command runs, and with no key it sends the request with none
                env |= {"VAST_URL": self.url, "VASTAI_NO_UPDATE_CHECK": "1"}
        return env

    def parsed(self, name: str, outcome: Outcome) -> bool:
        """Whether the call got through the real CLI's parser: it ended, it printed one of its PROOFS and none of its
        REFUSALS, or, for a CLI that can succeed without the network, it exited 0."""
        if outcome.status == HUNG:
            return False
        if outcome.status == 0 and name in SUCCEEDS:
            return True
        proven = any(proof in outcome.output for proof in PROOFS[name])
        return proven and not any(mark in outcome.output for mark in REFUSALS[name])

    def refusals(self, name: str, calls: Sequence[Sequence[str]]) -> list[str]:
        """One line for each of `calls` the real CLI `name` didn't parse, with its exit status and the end of what it
        printed; none when every call parsed."""
        refused = [outcome for words in calls if not self.parsed(name, outcome := self.run(name, words))]
        return [f"{name} {' '.join(o.words)}: exit {o.status}: {' '.join(o.output.split())[-400:]}" for o in refused]


def _aws_profile(profile: str, endpoint: str) -> str:
    """One profile of the AWS CLI's sandbox: a made-up key, the closed endpoint, one attempt and no pager."""
    section = "default" if profile == "default" else f"profile {profile}"
    return (
        f"[{section}]\nregion = us-east-1\naws_access_key_id = SANDBOXKEYID00000000\n"
        f"aws_secret_access_key = sandbox-key-of-no-account\nendpoint_url = {endpoint}\n"
        "max_attempts = 1\nretry_mode = standard\ncli_pager =\n\n"
    )


class Refuser(BaseHTTPRequestHandler):
    """The compute endpoint gcloud's calls reach: every request read and answered at once with 400 and a Google API
    error body whose message is REFUSED_BY_ENDPOINT, as the API answers a request it refuses."""

    def _refuse(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        error = {"code": 400, "message": REFUSED_BY_ENDPOINT, "status": "INVALID_ARGUMENT"}
        body = json.dumps({"error": error}).encode()
        self.send_response(400)
        self.send_header("Content-Type", "application/json; charset=UTF-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _refuse

    @override
    def log_message(self, format: str, *args: object) -> None:
        return


def _version(found: str, env: dict[str, str]) -> str:
    """A real CLI's version line, the first it prints, read in its sandbox: ssh's from `-V`, every other's from
    `--version`."""
    flag = "-V" if Path(found).name == "ssh" else "--version"
    done = subprocess.run([found, flag], env=env, capture_output=True, text=True, timeout=RUN_S, check=False)
    lines = (done.stdout + done.stderr).strip().splitlines()
    return lines[0] if lines else ""


def _pin(requirements: Path, name: str) -> str:
    """The version `requirements` pins `name` at, as `name==VERSION`."""
    pinned = re.search(rf"^{re.escape(name)}==(\S+)", requirements.read_text(encoding="utf-8"), re.MULTILINE)
    if pinned is None:
        pytest.fail(f"{requirements} pins no {name}; the clis lane runs {name} at the version CI installs")
    return pinned[1]


@pytest.fixture(scope="session")
def real_clis(tmp_path_factory: pytest.TempPathFactory, port_slots: PortSlots) -> Iterator[Clis]:
    """The real CLIs on PATH, each with its sandbox's home made, gcloud's `example` configuration with no account
    and its made-up token among them, each one's version line, the pins, a port nothing listens on, from this test
    process's own block and named for the session (`port_slots`), so no other socket can bind it first and no test is
    given it, and the local compute endpoint, which holds its port until the session ends."""
    path = os.environ.get("PATH", "")
    found = {name: where for name in NAMES if (where := shutil.which(name, path=path)) is not None}
    home = tmp_path_factory.mktemp("real-clis")
    for name in (*NAMES, "gcloud-config"):
        (home / name).mkdir()
    (home / "gcloud-token").write_text("made-up-token-of-no-account\n", encoding="utf-8")
    server = ThreadingHTTPServer((LOCAL, 0), Refuser)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    endpoint = f"http://{LOCAL}:{server.server_address[1]}/"
    bare = Clis(found=found, path=path, home=home, port=port_slots.take(), endpoint=endpoint, versions={}, pins={})
    versions = {name: _version(found[name], bare.env(name, [])) for name in VERSIONED if name in found}
    pins = {name: _pin(requirements, name) for name, requirements in REQUIREMENTS.items()}
    made = Clis(found=found, path=path, home=home, port=bare.port, endpoint=endpoint, versions=versions, pins=pins)
    if "gcloud" in found:
        created = made.run("gcloud", ["config", "configurations", "create", "example", "--no-activate"])
        if created.status != 0:
            made_by = versions.get("gcloud", "gcloud")
            pytest.fail(f"{made_by} made no example configuration: exit {created.status}: {created.output.strip()}")
    yield made
    server.shutdown()
    server.server_close()


@pytest.fixture
def clis(real_clis: Clis, request: pytest.FixtureRequest) -> Clis:
    """The session's real CLIs, with the version line of each one found recorded on the case."""
    # why: the versions reach the lane's JUnit report as the case's properties; `record_property` would warn under the
    # report's xunit2 family wherever a case runs in the process that writes the report, as under -n 0
    request.node.user_properties.extend((f"{name}-version", version) for name, version in real_clis.versions.items())
    return real_clis


@dataclass(frozen=True, slots=True)
class Log:
    """The recorder's log of one program's calls."""

    path: Path

    def calls(self) -> list[list[str]]:
        """Every call's words, in order, none when nothing called the program."""
        lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []
        return [json.loads(line) for line in lines]


@pytest.fixture
def recorder(tmp_path: Path) -> Callable[..., tuple[Path, Log]]:
    """Makes a program named `name` in a folder of its own that logs each call's words and runs `target` with them,
    or ends with 255 when there's none; it returns the program and its log."""
    recorder = tmp_path / "recorder.py"
    recorder.write_text(RECORDER, encoding="utf-8")

    def make(name: str, target: Path | None = None) -> tuple[Path, Log]:
        folder = tmp_path / f"recorded-{name}"
        folder.mkdir(exist_ok=True)
        log = folder / "calls.jsonl"
        program = folder / name
        fields = {"@PYTHON@": sys.executable, "@RECORDER@": str(recorder), "@LOG@": str(log)}
        fields["@TARGET@"] = "" if target is None else str(target)
        program.write_text(re.sub("|".join(fields), lambda found: fields[found[0]], WRAPPER), encoding="utf-8")
        program.chmod(0o755)
        return program, Log(log)

    return make
