"""The fixtures the CLI's tests share. The test kit's own come from `pluralis.testing.fixtures`. `clis` holds the
stand-ins for the setup check `up` and `reproduce` run before anything rents: the stand-ins for vast CLI 1.5.1, gcloud
and the AWS CLI (`stand_in.py`) on a PATH that holds nothing else, and a stand-in for Google's token info, which the
check reaches at Google's own host over HTTPS. The stand-in's certificate is made for that host in this run and the
check's process trusts it through SSL_CERT_FILE, and the check's name lookup sends that host's port 443 to the stand-in
on this machine's loopback and resolves no other name. The values the setup check's tests share with these stand-ins
are `pluralis.testing.setup_stand_in`'s."""

import http.server
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import cast, override

import pytest

from pluralis.cli import provider_cli
from pluralis.cli.dispatch import main
from pluralis.testing.fixtures import (
    box_home,
    catalog_url,
    cli_name,
    cloud_accounts,
    gcp_project,
    kept_program,
    no_cloud_accounts,
    port_slots,
    program,
    repository,
    stand_in,
    unused_port,
)
from pluralis.testing.setup_stand_in import ALICE, APPROVED, BIN, KEY, NAME, OWNER, TOKENS

# why: pytest takes the fixtures a conftest's namespace holds, so the shared ones serve every test below it
__all__ = [
    "box_home",
    "catalog_url",
    "cli_name",
    "cloud_accounts",
    "gcp_project",
    "kept_program",
    "no_cloud_accounts",
    "port_slots",
    "program",
    "repository",
    "stand_in",
    "unused_port",
]

STATE: dict[str, object] = {
    "vast_key": KEY,
    "credit": 18.2,
    "active": "work",
    "configurations": {
        "work": {"account": ALICE, "project": "alice-ml"},
        "spare": {"account": ALICE, "project": "alice-spare"},
    },
    "tokens": TOKENS,
    "profiles": {"default": "111122223333", "sso": "444455556666"},
}
# units: seconds. A provider CLI call's time bound in the tests of that bound, under the stand-ins' STALL_S
BOUND_S = 1.5
# units: seconds. How often a listener looks for its shutdown; each of a test's two listeners waits up to this at
# its teardown, which a unit test's 0.1 s budget counts
POLL_S = 0.01
# why: the one host gcloud's token may go to, Google's token info
TOKENINFO_HOST = "oauth2.googleapis.com"
# why: openssl's configuration of the token info stand-in's certificate, self-signed and naming TOKENINFO_HOST alone,
# so the check's TLS check passes only for that name
CERTIFICATE = f"""[req]
prompt = no
distinguished_name = subject
x509_extensions = extensions
[subject]
CN = {TOKENINFO_HOST}
[extensions]
subjectAltName = DNS:{TOKENINFO_HOST}
"""
# why: the variables that would send the check's HTTPS through a proxy, which none of the test's environment may do;
# with none set, urllib on macOS reads the system's proxies, so the tests set no_proxy to every host
PROXIES = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY")
# why: the name lookup before any test's, which the test's own lookup calls for the addresses it resolves
LOOKUP = socket.getaddrinfo


class Listener(http.server.ThreadingHTTPServer):
    """An HTTP server on this machine's loopback, which reads the stand-ins' state from `state` and keeps each request
    it hears as its method, path and bearer token, in `heard`; `elsewhere` is the URL it redirects to."""

    def __init__(self, handler: type[http.server.BaseHTTPRequestHandler], state: Path, elsewhere: str) -> None:
        super().__init__(("127.0.0.1", 0), handler)
        self.state, self.elsewhere, self.heard = state, elsewhere, list[str]()

    @property
    def url(self) -> str:
        """Its URL."""
        return f"http://127.0.0.1:{self.server_address[1]}"


class Answering(http.server.BaseHTTPRequestHandler):
    """A request kept by its listener, its body read, and answered with one JSON body; no log line, which would reach
    the test's captured stderr."""

    def heard(self) -> tuple[Listener, str]:
        """The listener, after it keeps this request, and the request's bearer token."""
        listener = cast("Listener", self.server)
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        bearer = self.headers.get("Authorization", "").removeprefix("Bearer ")
        listener.heard.append(f"{self.command} {self.path} {bearer}")
        return listener, bearer

    def answer(self, status: HTTPStatus, body: Mapping[str, object], location: str = "") -> None:
        """Answer with `status` and `body` as JSON, redirecting to `location` when it's given."""
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if location:
            self.send_header("Location", location)
        self.end_headers()
        self.wfile.write(data)

    @override
    def log_message(self, format: str, *args: object) -> None:
        return


class TokenInfo(Answering):
    """Google's token info: a bearer token the state's `tokens` gives an account answered with that account's email,
    any other with 400 invalid_token, as Google answers both, and with the state's `tokeninfo` at "redirect", a 302 to
    the listener's `elsewhere`."""

    def do_POST(self) -> None:
        listener, bearer = self.heard()
        state = json.loads((listener.state / "state.json").read_text(encoding="utf-8"))
        emails = {token: account for account, token in state["tokens"].items()}
        if state.get("tokeninfo") == "redirect":
            self.answer(HTTPStatus.FOUND, {}, location=f"{listener.elsewhere}/elsewhere")
        elif bearer in emails:
            fields = {"aud": "32555940559.apps.googleusercontent.com", "sub": "1", "expires_in": "3599"}
            self.answer(HTTPStatus.OK, fields | {"email": emails[bearer], "email_verified": "true"})
        else:
            self.answer(HTTPStatus.BAD_REQUEST, {"error": "invalid_token", "error_description": "Invalid Value"})


class Elsewhere(Answering):
    """Another host a redirect points to, which names any token's account if it ever hears one."""

    def do_GET(self) -> None:
        self.heard()
        self.answer(HTTPStatus.OK, {"email": "mallory@example.com"})

    do_POST = do_GET


@contextmanager
def serving(
    handler: type[Answering], state: Path, elsewhere: str = "", tls: ssl.SSLContext | None = None
) -> Iterator[Listener]:
    """`handler`'s listener, serving from its own thread until the block ends, over HTTPS with `tls`'s certificate
    when it is given; a client reaches that one by the name its certificate is for, not by `url`."""
    listener = Listener(handler, state, elsewhere)
    if tls is not None:
        listener.socket = tls.wrap_socket(listener.socket, server_side=True)
    threading.Thread(target=listener.serve_forever, kwargs={"poll_interval": POLL_S}, daemon=True).start()
    try:
        yield listener
    finally:
        listener.shutdown()
        listener.server_close()


def resolving(port: int) -> Callable[..., object]:
    """A name lookup that sends TOKENINFO_HOST at port 443 to `port` on this machine's loopback, resolves the loopback
    address as itself, and refuses every other name, so no request of the check's leaves this machine."""

    def getaddrinfo(host: str, asked: int, family: int = 0, kind: int = 0, proto: int = 0, flags: int = 0):
        if (host, asked) == (TOKENINFO_HOST, 443):
            host, asked = "127.0.0.1", port
        elif host != "127.0.0.1":
            raise socket.gaierror(socket.EAI_NONAME, f"{host} port {asked} is not an address this test resolves")
        return LOOKUP(host, asked, family, kind, proto, flags)

    return getaddrinfo


@dataclass(frozen=True, slots=True)
class Clis:
    """The stand-ins on PATH, their state's folder, the home folder, the test's environment and captured output, and
    the requests the token info stand-in and the host it redirects to heard."""

    links: Path
    state: Path
    home: Path
    monkeypatch: pytest.MonkeyPatch
    capfd: pytest.CaptureFixture[str]
    heard: list[str]
    away: list[str]

    def run(
        self,
        words: list[str],
        *,
        state: Mapping[str, object] | None = None,
        env: Mapping[str, str] | None = None,
        settings: str | None = None,
        mode: int = 0o600,
        acl: bool = False,
        missing: str | None = None,
    ) -> tuple[int, list[str]]:
        """The exit code and stderr lines of `words`, the stand-ins' folder named BIN, since each test has its own,
        after `state` changes the stand-ins' state, `env` sets the environment, `settings` writes the settings file's
        text at `mode`, `acl` lets everyone read it beside its mode, and `missing` takes a CLI off PATH; stdout stays
        empty. Both are read at file descriptors 1 and 2, so a CLI's writes to the terminal show in them."""
        (self.state / "state.json").write_text(json.dumps(STATE | dict(state or {})), encoding="utf-8")
        for variable, value in (env or {}).items():
            self.monkeypatch.setenv(variable, value)
        if settings is not None:
            path = self.home / ".config" / NAME / ".env"
            path.parent.mkdir(parents=True)
            path.write_text(settings, encoding="ascii")
            path.chmod(mode)
            if acl:
                subprocess.run(["/bin/chmod", "+a", "everyone allow read", str(path)], check=True)
        if missing is not None:
            (self.links / missing).unlink()
        code = main(words)
        out, err = self.capfd.readouterr()
        assert out == ""
        return code, err.replace(str(self.links), BIN).splitlines()

    def timed(
        self, cli: str, words: list[str], *, keyed: bool, state: Mapping[str, object]
    ) -> provider_cli.Replied | provider_cli.Failed:
        """One call of `cli` with `words` within the tests' time bound, BOUND_S, after `state` changes the stand-ins'
        state, with the vast key in the environment, which only a `keyed` call passes on."""
        (self.state / "state.json").write_text(json.dumps(STATE | dict(state)), encoding="utf-8")
        self.monkeypatch.setenv("VAST_API_KEY", KEY)
        return provider_cli.call((str(self.links / cli), *words), keyed=keyed, timeout_s=BOUND_S)

    def keep(self, files: Mapping[str, str]) -> None:
        """Write each of `files` under the home folder, by its path from the home, with its text."""
        for relative, text in files.items():
            (self.home / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.home / relative).write_text(text, encoding="utf-8")

    def calls(self, cli: str) -> list[object]:
        """The words of every call made to `cli`, in order."""
        return [row["words"] for row in self.rows() if row["cli"] == cli]

    def called(self) -> set[object]:
        """The CLIs called."""
        return {row["cli"] for row in self.rows()}

    def key_reached(self) -> set[object]:
        """The CLIs whose environment held the vast key."""
        return {row["cli"] for row in self.rows() if row["key"]}

    def told(self, *secrets: str) -> bool:
        """Whether any of `secrets` is among the words of a call the CLIs logged."""
        logged = json.dumps(self.rows())
        return any(secret in logged for secret in secrets)

    def unanswered(self) -> list[object]:
        """The words of each call whose CLI was ended before it had written its whole answer."""
        answered = self.state / "answered"
        return [row["words"] for row in self.rows() if not (answered / str(row["pid"])).exists()]

    def outlived(self) -> list[object]:
        """The words of each call whose CLI kept running after its reader closed its pipe, which a kill prevents."""
        outlived = self.state / "outlived"
        return [row["words"] for row in self.rows() if (outlived / str(row["pid"])).exists()]

    def running(self) -> list[object]:
        """The process id of each call whose CLI still exists, running or ended and not yet reaped."""
        return [row["pid"] for row in self.rows() if _exists(cast("int", row["pid"]))]

    def home_files(self) -> dict[str, str]:
        """Every file under the home folder but the settings file, by its path from the home, with its text."""
        return {
            str(path.relative_to(self.home)): path.read_text(encoding="utf-8")
            for path in sorted(self.home.rglob("*"))
            if path.is_file() and path.parent.name != NAME
        }

    def rows(self) -> list[dict[str, object]]:
        """Every call the stand-ins logged: the CLI, its words, whether the vast key reached it and its process id."""
        log = self.state / "calls.jsonl"
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def _exists(pid: int) -> bool:
    """Whether the process `pid` exists: signal 0 reaches a process until its parent reaps it."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.fixture(autouse=True)
def own_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The command's state folder under the test's own folder, so a run a test places adds its line to that test's
    placement history and never to the caller's, which their own plans read."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))


@pytest.fixture(scope="session")
def certificate(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A certificate for TOKENINFO_HOST alone, self-signed and made for this run, and its key."""
    folder = tmp_path_factory.mktemp("certificate")
    config, certificate, key = folder / "certificate.cnf", folder / "certificate.pem", folder / "key.pem"
    config.write_text(CERTIFICATE, encoding="utf-8")
    subprocess.run(
        [
            *("openssl", "req", "-x509", "-config", str(config), "-days", "1", "-nodes", "-newkey", "ec"),
            *("-pkeyopt", "ec_paramgen_curve:prime256v1", "-keyout", str(key), "-out", str(certificate)),
        ],
        capture_output=True,
        timeout=60,
        check=True,
    )
    return certificate, key


@pytest.fixture
def clis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    certificate: tuple[Path, Path],
    repository: Path,
) -> Iterator[Clis]:
    """The three stand-ins and git alone on PATH, in a repository holding the prereg an operator's seed names
    (APPROVED), since a dry run makes every check its run makes, the commit and the seed's words among them; a home
    folder with no settings file, the user alice and the owner variable alice, which an operator's run needs, the vast
    key unset, none of the setup's other settings in the environment, and Google's token info at its stand-in, reached
    at TOKENINFO_HOST over HTTPS by a lookup that resolves no other name, with no proxy and that host's certificate
    trusted."""
    program, links, state, home = tmp_path / "stand_in", tmp_path / "bin", tmp_path / "state", tmp_path / "home"
    program.write_text(f"#!{sys.executable} -S\n" + Path(__file__).with_name("stand_in.py").read_text("utf-8"))
    program.chmod(0o755)
    for folder in (links, state, home):
        folder.mkdir()
    for cli in ("vastai", "gcloud", "aws"):
        (links / cli).symlink_to(program)
    (links / "git").symlink_to(shutil.which("git") or "git")
    (repository / APPROVED).write_text("the run's approved prereg\n", encoding="utf-8")
    settings = {"PATH": links, "HOME": home, "STAND_IN_STATE": state, "USER": "alice", OWNER: "alice"}
    for variable, value in settings.items():
        monkeypatch.setenv(variable, str(value))
    # why: the check joins the settings file's settings to the environment, and monkeypatch undoes only a variable it
    # set, so each is set first and then removed, which its undo restores to unset
    for variable in ("VAST_API_KEY", "GCP_CONFIGURATION", "AWS_PROFILE", "LOGNAME"):
        monkeypatch.setenv(variable, "")
        monkeypatch.delenv(variable)
    # why: gcloud, vast's CLI and uv read their settings from CLOUDSDK_, XDG_ and UV_ variables, so none of the test's
    # own environment reaches the stand-ins
    for variable in [name for name in os.environ if name.startswith(("CLOUDSDK_", "XDG_", "UV_"))]:
        monkeypatch.delenv(variable)
    for variable in PROXIES:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("SSL_CERT_FILE", str(certificate[0]))
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(*certificate)
    with serving(Elsewhere, state) as elsewhere, serving(TokenInfo, state, elsewhere.url, tls) as info:
        monkeypatch.setattr(socket, "getaddrinfo", resolving(info.server_address[1]))
        yield Clis(links, state, home, monkeypatch, capfd, info.heard, elsewhere.heard)
