"""What a run rents under, checked before anything rents: the owner its labels carry, the vast account its key reaches
with the credit that account holds, and the user's own login on each cloud an operator's run rents on, GCP's or AWS's,
each named by its own provider.

Each provider names the identity a run would rent under, and the check rebuilds none of their login rules: vast's user
record names the account its key reaches, Google's token info names the account behind the token gcloud gives the
configuration, an impersonated service account or a token from the environment among them, and STS names the identity
behind the AWS profile. A configuration or profile name reaches its CLI as one `--configuration=` or `--profile=` word,
so the CLI alone judges it. A read that fails is named in the provider's own words (`provider_cli.said`).

vast is required, so a vast key that is missing, still a 1Password reference or refused, and a vast that doesn't
answer, stop the command with a `SetupError`. A user's run rents on vast alone, so its check reads no cloud; an
operator's run checks each cloud its seed options rent on (`check`'s `clouds`). A cloud checked whose CLI isn't
installed, that isn't set up, whose identity read fails, or that its variable leaves out with `none` is `Unused`, with
why and, when the check knows the one command that fixes it, that command. The command never asks for a key, stores
none and runs no cloud's login.

Every CLI is called within the bounds `provider_cli.call` keeps, and the vast key reaches the vast CLI's environment
alone, with that call's saved-file folders made for it. gcloud's token is held in memory for one POST to Google's token
info, in its Authorization header, over a connection that follows no redirect, and appears in no line. A token with no
email in its info is named by its id (`sub`). Unverified: a configuration with `auth/disable_credentials` set gives its
calls no credentials, which the seed's first read of GCP refuses before anything rents.

The settings come from the environment, else from the settings file (`names.settings_file`): `NAME=VALUE` lines, with
an `export ` before a name and matching quotes round a value allowed, and `#` comments on lines of their own. The
command's own settings (`setting_names`) join this process's environment where it lacks them, as `op run --env-file`
would put them there, so every vast call after the check reads the key from one place. The file is refused, before
anything is read from it, when its group or other users can read it, by its mode or, on macOS, an access-control list;
so is a file that isn't a regular file, is over SETTINGS_LIMIT or isn't ASCII text, and a line that isn't a setting,
named by its number and never by its text.
"""

import ctypes
import errno
import http.client
import json
import os
import re
import shlex
import shutil
import stat
import string
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from enum import StrEnum
from getpass import getuser
from http import HTTPStatus
from pathlib import Path
from typing import Annotated, Final, cast, override

import msgspec

from pluralis.cli import logins, vast
from pluralis.cli.aws import AWS, PROFILE_VARIABLE
from pluralis.cli.gcp import CONFIGURATION_VARIABLE, GCP
from pluralis.cli.names import command, owner_variable, settings_file, shown
from pluralis.cli.provider_cli import (
    CALL_TIMEOUT_S,
    LATER,
    NETWORK,
    NOT_JSON,
    READ_CHUNK,
    SAID_LIMIT,
    Failed,
    call,
    decoded,
    printable,
    replied,
)
from pluralis.cli.rental import OWNER
from pluralis.cli.stops import Threads
from pluralis.cli.vast import ERROR_LINE, KEY_REFUSALS, KEY_VARIABLE, VastError, refusal_of

# why: the value of a cloud's variable that leaves that cloud out though it's set up
LEFT_OUT: Final = "none"
DEFAULT_PROFILE: Final = "default"
# why: the start of a 1Password reference, which `op run` resolves into the environment and this command never does
UNRESOLVED: Final = "op://"
# units: bytes. A settings file holds a few short lines; a larger file is no settings file
SETTINGS_LIMIT: Final = 64 * 1024
# why: a setting's line as a shell sources it, with an optional `export ` before the name
SETTING: Final = re.compile(r"(?:export\s+)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)=(?P<value>.*)")
QUOTES: Final = ("'", '"')
# why: macOS's type of an extended access-control list (`<sys/acl.h>`), which grants reads its file's mode doesn't
# show; Linux needs no read of its own, since a POSIX list's mask is the mode's group bits (acl(5))
ACL_TYPE_EXTENDED: Final = 0x00000100
# why: acl_get_fd_np's errors for a file with no extended list and for a filesystem that keeps none
NO_ACL: Final = frozenset({errno.ENOENT, errno.EOPNOTSUPP, errno.ENOTSUP})
CONFIGURATIONS: Final = ("config", "configurations", "list", "--format=json(name,is_active,properties.core.project)")
UNLISTED: Final = "gcloud config configurations list"
# why: an access token as RFC 6750 writes one, visible ASCII with no space, so it goes into a header as it is
TOKEN: Final = re.compile(rb"[\x21-\x7e]+")
# why: Google's endpoint that names the account behind an access token, which it reads from a POST's Authorization
# header, so the token never sits in a URL
TOKENINFO_URL: Final = "https://oauth2.googleapis.com/tokeninfo"
TOKENINFO_FORM: Final = "application/x-www-form-urlencoded;charset=UTF-8"
# units: seconds. The token info answers in well under a second; one past this is a network that doesn't answer
TOKENINFO_TIMEOUT_S: Final = 20.0
# units: bytes. The token info's reply is a few hundred bytes
TOKENINFO_LIMIT: Final = 64 * 1024
# why: STS answers in every region, and a profile need not name one
STS_REGION: Final = "us-east-1"
# why: the vast CLI's read of the user record the key belongs to, which `--raw` prints as JSON
USER_READ: Final = ("show", "user")
OWNER_CHARACTERS: Final = frozenset(string.ascii_lowercase + string.digits)
# why: what a line tells the user to do about a token Google refuses, and about a login the CLI's words show lapsed
RELOGIN: Final = "fix the login that gives it, then rerun"
RENEW: Final = "renew the login, then rerun"


class Outcome(StrEnum):
    """How a setup stops the command: refused for one the user can correct, failed for a provider that didn't
    answer."""

    REFUSED = "refused"
    FAILED = "failed"


class SetupError(Exception):
    """A setup that stops the command before anything rents, as one line `<outcome>: <reason>; <action>`, with the
    one command that fixes it when there is one."""

    def __init__(self, outcome: Outcome, reason: str, action: str, *, fix: str | None = None) -> None:
        super().__init__(f"{outcome}: {reason}; {action}")
        self.outcome = outcome
        self.fix = fix


@dataclass(frozen=True, slots=True, kw_only=True)
class VastAccount:
    """The vast account the key reaches: its email and the credit it holds in USD, read by the vast CLI `cli`, as
    `vast.found` names it."""

    account: str
    credit_usd: float
    cli: str


@dataclass(frozen=True, slots=True, kw_only=True)
class GcpLogin:
    """A gcloud configuration a run can rent under: its name, the account Google names for its token and the project
    it rents in."""

    configuration: str
    account: str
    project: str


@dataclass(frozen=True, slots=True, kw_only=True)
class AwsLogin:
    """An AWS CLI profile a run can rent under: its name, the account it reaches and the identity STS names, an
    ARN."""

    profile: str
    account: str
    arn: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Unused:
    """A cloud a run can't rent on: why, what the user can do, and the one command that does it when there is one."""

    reason: str
    action: str
    fix: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Setup:
    """What a run rents under: the owner its labels carry, the vast account, and the login of each cloud the run
    rents on or why it's unused, None for a cloud it doesn't rent on."""

    owner: str
    vast: VastAccount
    gcp: GcpLogin | Unused | None = None
    aws: AwsLogin | Unused | None = None

    def lines(self) -> list[tuple[str, str]]:
        """The setup as step lines, each its first word and its text as one printable line (`printable`), a cloud
        that's unused followed by its fix, a cloud the run doesn't rent on left out, and the vast CLI's line by the
        words its calls start with."""
        credit = f"account {self.vast.account}, {self.vast.credit_usd:.2f} USD of credit"
        cli = f"CLI {vast.spelled(self.vast.cli)}"
        found: list[tuple[str, str]] = [("owner", self.owner), ("vast", credit), ("vast", cli)]
        for cloud, login in (("gcp", self.gcp), ("aws", self.aws)):
            match login:
                case GcpLogin(configuration=configuration, account=account, project=project):
                    found.append(
                        (cloud, f"project {project}, gcloud configuration {configuration}, account {account}")
                    )
                case AwsLogin(profile=profile, account=account, arn=arn):
                    found.append((cloud, f"account {account}, AWS profile {profile}, as {arn}"))
                case Unused(reason=reason, action=action, fix=fix):
                    found.append((cloud, f"not used: {reason}; {action}"))
                    found.extend([("fix", fix)] if fix else [])
                case None:
                    pass
        return [(word, printable(text)) for word, text in found]


class _Core(msgspec.Struct, frozen=True, kw_only=True):
    """A gcloud configuration's core section as CONFIGURATIONS' listing gives it: the project it rents in, None when
    unset."""

    project: str | None = None


class _Properties(msgspec.Struct, frozen=True, kw_only=True):
    """The properties of a gcloud configuration that CONFIGURATIONS' format lists."""

    core: _Core = msgspec.field(default_factory=_Core)


class _Listed(msgspec.Struct, frozen=True, kw_only=True):
    """One configuration of gcloud's listing: its name, whether it's the active one, and its properties."""

    name: str
    is_active: bool = False
    properties: _Properties = msgspec.field(default_factory=_Properties)


class _Identity(msgspec.Struct, frozen=True, kw_only=True, rename="pascal"):
    """STS's answer to get-caller-identity: the account a profile's credentials reach and the identity they are, an
    ARN."""

    account: Annotated[str, msgspec.Meta(min_length=1)]
    arn: Annotated[str, msgspec.Meta(min_length=1)]


class _TokenInfo(msgspec.Struct, frozen=True, kw_only=True):
    """Google's token info: the email of the account behind a token and the account's id (`sub`), or the error it
    refused the token with and its description."""

    email: str | None = None
    sub: str | None = None
    error: str | None = None
    error_description: str | None = None


class _AsAnswered(urllib.request.HTTPErrorProcessor):
    """Hands every response back as it came: no redirect is followed, which urllib would do with the request's
    Authorization header, to any host, and an error status is read as any reply is, since its body holds Google's
    reason."""

    @override
    def http_response(
        self, request: urllib.request.Request, response: http.client.HTTPResponse
    ) -> http.client.HTTPResponse:
        return response

    @override
    def https_response(
        self, request: urllib.request.Request, response: http.client.HTTPResponse
    ) -> http.client.HTTPResponse:
        return response


def setting_names() -> tuple[str, ...]:
    """The settings the settings file may hold: the vast key, the owner and the two clouds' choices."""
    return (KEY_VARIABLE, owner_variable(), CONFIGURATION_VARIABLE, PROFILE_VARIABLE)


def check(argv: Sequence[str], *, operator: bool, clouds: Collection[str]) -> Setup:
    """The setup a run of `argv` rents under, for an operator's rental when `operator`: the settings file joined
    first, then the owner, refused before any provider is called, then the vast account beside the login of each of
    `clouds`, GCP or AWS, that the run rents on (`up_inputs.clouds_named`), the providers asked at once. A run that
    rents on no cloud, as every user's run does, reads none."""
    joined = load_settings(settings_file())
    found = owner(operator=operator)
    gcp_choice, aws_choice = (os.environ.get(name) or None for name in (CONFIGURATION_VARIABLE, PROFILE_VARIABLE))
    with Threads(2) as pool:
        gcp = pool.submit(gcp_login, gcp_choice) if GCP in clouds else None
        aws = pool.submit(aws_login, aws_choice) if AWS in clouds else None
        vast = vast_account(argv, from_file=KEY_VARIABLE in joined)
        return Setup(
            owner=found,
            vast=vast,
            gcp=None if gcp is None else gcp.result(),
            aws=None if aws is None else aws.result(),
        )


def load_settings(path: Path) -> frozenset[str]:
    """Join the settings file's settings to this process's environment where it lacks them, and return the names it
    joined; a file that doesn't exist joins none. The file's mode and access-control list are read from the open file
    before its bytes are."""
    try:  # boundary: the filesystem; no settings file is no settings
        descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except FileNotFoundError:
        return frozenset()
    where = shown(path)
    with os.fdopen(descriptor, "rb") as file:
        mode = os.fstat(file.fileno()).st_mode
        if not stat.S_ISREG(mode):
            raise SetupError(Outcome.REFUSED, f"{where} isn't a file", "make it a file of NAME=VALUE lines")
        if mode & (stat.S_IRGRP | stat.S_IROTH):
            reason = f"{where} can be read by other users"
            raise SetupError(Outcome.REFUSED, reason, "make it readable by you alone", fix=f"chmod 600 {where}")
        if _extended_acl(file.fileno()):
            reason = f"{where} has an access-control list, which can let other users read it"
            raise SetupError(Outcome.REFUSED, reason, "remove it", fix=f"chmod -N {where}")
        data = file.read(SETTINGS_LIMIT + 1)
    if len(data) > SETTINGS_LIMIT or not data.isascii():
        reason = f"{where} isn't a settings file of ASCII text under {SETTINGS_LIMIT // 1024} KiB"
        raise SetupError(Outcome.REFUSED, reason, "write it as NAME=VALUE lines")
    settings: dict[str, str] = {}
    for number, line in enumerate(data.decode("ascii").splitlines(), start=1):
        text = line.strip()
        matched = SETTING.fullmatch(text)
        if matched is not None:
            settings[matched["name"]] = unquoted(matched["value"].strip())
        elif text and not text.startswith("#"):
            raise SetupError(
                Outcome.REFUSED, f"line {number} of {where} isn't NAME=VALUE", "write it so, or start it with #"
            )
    joined = {name: settings[name] for name in setting_names() if settings.get(name) and not os.environ.get(name)}
    os.environ.update(joined)
    return frozenset(joined)


def _extended_acl(descriptor: int) -> bool:
    """Whether the open file `descriptor` carries an extended access-control list (ACL_TYPE_EXTENDED), read on macOS
    alone; OSError for an error that says neither."""
    if sys.platform != "darwin":
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    libc.acl_get_fd_np.restype = ctypes.c_void_p
    libc.acl_get_fd_np.argtypes = (ctypes.c_int, ctypes.c_int)
    libc.acl_free.argtypes = (ctypes.c_void_p,)
    acl = cast("int | None", libc.acl_get_fd_np(descriptor, ACL_TYPE_EXTENDED))
    if acl:
        libc.acl_free(acl)
        return True
    number = ctypes.get_errno()
    if number in NO_ACL:
        return False
    raise OSError(number, os.strerror(number))


def unquoted(value: str) -> str:
    """`value` without the matching quotes round it, when it has them."""
    quote = value[:1]
    if quote in QUOTES and len(value) > 1 and value.endswith(quote):
        return value[1:-1]
    return value


def owner(*, operator: bool) -> str:
    """The owner every label of the run carries: the owner variable's value, else, for a user's run, the OS user name
    lowercased with everything but letters and digits dropped. An operator's rental needs the variable, the owner the
    box watch reads, since an operator's user name needn't be that owner. An owner is a label's (`rental.OWNER`), so a
    hyphen never splits `<owner>-<purpose>-<run>-<n>` in two places."""
    variable = owner_variable()
    given = os.environ.get(variable, "")
    if given and OWNER.fullmatch(given) is None:
        raise SetupError(
            Outcome.REFUSED, f"{variable} isn't a lowercase name that starts with a letter", "set it to one"
        )
    if given:
        return given
    if operator:
        action = f"set it in the environment or in {shown(settings_file())}"
        raise SetupError(
            Outcome.REFUSED, f"an operator's rental needs {variable}, the owner the box watch reads", action
        )
    reduced = "".join(char for char in getuser().lower() if char in OWNER_CHARACTERS)
    if OWNER.fullmatch(reduced) is None:
        action = f"set {variable} to a lowercase name that starts with a letter"
        raise SetupError(Outcome.REFUSED, "your user name gives no owner for the boxes' labels", action)
    return reduced


def vast_account(argv: Sequence[str], *, from_file: bool) -> VastAccount:
    """The vast account the key reaches, by its email and its credit, read with `vastai show user` by the vast CLI on
    PATH, else the pinned one through uvx (`vast.found`). A key still a 1Password reference is refused with `op run`
    round the command line `argv`, given the settings file when the key came `from_file`, and a PATH with neither the
    vast CLI nor uv by what to install."""
    key = os.environ.get(KEY_VARIABLE, "")
    where = shown(settings_file())
    if not key:
        raise SetupError(Outcome.REFUSED, "no vast key is set", f"set {KEY_VARIABLE} in the environment or in {where}")
    if key.startswith(UNRESOLVED):
        rerun = f"op run {f'--env-file {where} ' if from_file else ''}-- {shlex.join((command(), *argv))}"
        reason = f"{KEY_VARIABLE} is a 1Password reference that isn't resolved"
        raise SetupError(Outcome.REFUSED, reason, "run the command under op run", fix=rerun)
    cli = vast.found()
    if cli is None:
        raise SetupError(Outcome.REFUSED, *vast.NONE_FOUND)
    record = user_record(cli)
    credit = nested(record, "credit")
    # why: json reads NaN and Infinity, and 1e309 as infinity, and an integer past a float's range has no float;
    # comparing an int with a float is exact and NaN compares false, so the bound refuses all three
    if isinstance(credit, bool) or not isinstance(credit, int | float) or not abs(credit) <= sys.float_info.max:
        raise SetupError(Outcome.FAILED, "vast's account reply holds no credit", LATER)
    email = nested(record, "email")
    if not isinstance(email, str) or not email:
        raise SetupError(Outcome.FAILED, "vast's account reply names no account", LATER)
    return VastAccount(account=email, credit_usd=float(credit), cli=cli)


def user_record(cli: str) -> object:
    """vast's record of the user the key belongs to, as the vast CLI `cli`'s `show user --raw` answers it
    (`provider_cli.call`), decoded within the clouds' bounds, in folders of the call's own. vast CLI 1.5.1 prints a
    refusal as its error output's last line (`vast.ERROR_LINE`) and exits 0, and that line is read as `_refused` reads
    it; a call that fails, a reply that isn't the JSON asked for, and a pinned vast CLI uvx gives none of
    (`vast.command`), fail the check."""
    if isinstance(words := vast.command(cli, bound_s=CALL_TIMEOUT_S), str):
        raise SetupError(Outcome.FAILED, f"vast didn't answer the account read ({words})", NETWORK)
    called = call((*words, *USER_READ, "--raw"), keyed=True)
    if isinstance(called, Failed):
        raise SetupError(Outcome.FAILED, f"vast didn't answer the account read ({called.why})", called.action)
    last = (called.err.strip().splitlines() or [b""])[-1]
    if last.startswith(ERROR_LINE.encode()):
        raise _refused(decoded(last, json.loads))
    # why: json, unlike msgspec, reads NaN and Infinity, so a credit that isn't a finite number reaches vast_account's
    # check and is named there
    record = decoded(called.out, json.loads)
    if record is None:
        raise SetupError(Outcome.FAILED, f"vast didn't answer the account read ({NOT_JSON})", LATER)
    return record


def _refused(printed: object) -> SetupError:
    """The setup error for a refusal vast CLI 1.5.1 printed as `printed`, with the API's reason: the key refused for a
    status in KEY_REFUSALS, the account read for any other, and the CLI's own failure as a read vast didn't answer."""
    try:  # boundary: the vast CLI's error line; the CLI's own failure (`vast.CLI_FAILED`) says nothing of the key
        refusal = refusal_of(USER_READ, printed)
    except VastError as error:
        return SetupError(Outcome.FAILED, f"vast didn't answer the account read ({error})", LATER)
    answer = f"HTTP {refusal.status}: {refusal.reason}"
    if refusal.status in KEY_REFUSALS:
        reason = f"vast refused the key in {KEY_VARIABLE} ({answer})"
        return SetupError(Outcome.REFUSED, reason, "set it to a key from your vast account")
    return SetupError(Outcome.FAILED, f"vast refused the account read ({answer})", LATER)


def gcp_login(chosen: str | None) -> GcpLogin | Unused:
    """The user's own gcloud configuration: the one `chosen` names, else the active one, with the project gcloud
    lists for it and the account Google's token info names for the token gcloud gives it (`principal`). Every call
    after the listing names the configuration in one `--configuration=` word, and none makes it the active one."""
    if chosen == LEFT_OUT:
        return Unused(reason=f"{CONFIGURATION_VARIABLE} is {LEFT_OUT}", action="unset it to rent on GCP")
    gcloud = shutil.which("gcloud")
    if gcloud is None:
        return Unused(reason="gcloud isn't installed", action="install the Google Cloud CLI to rent on GCP")
    found = configuration(gcloud, chosen)
    if isinstance(found, Unused):
        return found
    name, project = found.name, found.properties.core.project
    configured = f"--configuration={name}"
    if not project:
        fix = shlex.join(("gcloud", "config", "set", "project", "PROJECT_ID", configured))
        return Unused(reason=f"the gcloud configuration {name} names no project", action="set one", fix=fix)
    token = call((gcloud, "auth", "print-access-token", configured, "--quiet"))
    if isinstance(token, Failed):
        reason = f"gcloud gave no token for the configuration {name} ({token.why})"
        return unused_for(logins.GCLOUD, name, reason, token)
    account = principal(token.out.strip(), name)
    return account if isinstance(account, Unused) else GcpLogin(configuration=name, account=account, project=project)


def configuration(gcloud: str, chosen: str | None) -> _Listed | Unused:
    """gcloud's listing of the configuration named `chosen`, else of the active one, or why there is none."""
    listed = replied(list[_Listed], gcloud, *CONFIGURATIONS)
    if isinstance(listed, Failed):
        reason = f"gcloud didn't list its configurations ({listed.why})"
        return Unused(reason=reason, action=listed.action, fix=UNLISTED)
    found = next((row for row in listed if (row.name == chosen if chosen else row.is_active)), None)
    if found is not None:
        return found
    if chosen:
        reason = f"{CONFIGURATION_VARIABLE} names no gcloud configuration ({chosen})"
        return Unused(reason=reason, action="set it to one gcloud lists", fix=UNLISTED)
    return Unused(reason="gcloud has no active configuration", action="set one up", fix="gcloud init")


def principal(token: bytes, name: str) -> str | Unused:
    """The account Google's token info names for `token`, the token gcloud gave the configuration `name`: its email,
    else its id (`sub`); or why there is none, in Google's words where it gave some. The token goes in one POST's
    Authorization header to TOKENINFO_URL alone, over a connection that follows no redirect (`_AsAnswered`), made for
    this read, so it takes the certificates and proxies the environment names when the check runs. The connection and
    each read wait at most TOKENINFO_TIMEOUT_S, and the reply's body is read up to TOKENINFO_LIMIT bytes and ends
    TOKENINFO_TIMEOUT_S after the request starts."""
    if TOKEN.fullmatch(token) is None:
        reason = f"gcloud gave a token for the configuration {name} that isn't one word of printable text"
        return Unused(reason=reason, action=RELOGIN)
    headers = {"Authorization": f"Bearer {token.decode()}", "Content-Type": TOKENINFO_FORM}
    request = urllib.request.Request(TOKENINFO_URL, data=b"", headers=headers, method="POST")
    opener = urllib.request.build_opener(_AsAnswered)
    deadline = time.monotonic() + TOKENINFO_TIMEOUT_S
    try:  # boundary: Google's token info over the network; a read that fails names no account
        with opener.open(request, timeout=TOKENINFO_TIMEOUT_S) as reply:
            status, body = int(reply.status), _drained(reply, deadline)
    except (OSError, http.client.HTTPException) as error:
        return Unused(reason=f"Google didn't say whose gcloud's token is ({_cause(error)})", action=NETWORK)
    info = None if body is None else decoded(body, lambda text: msgspec.json.decode(text, type=_TokenInfo))
    answered = info is not None and HTTPStatus.OK <= status < HTTPStatus.MULTIPLE_CHOICES
    account = (info.email or info.sub) if info is not None and answered else None
    if account:
        return account
    if HTTPStatus.BAD_REQUEST <= status < HTTPStatus.INTERNAL_SERVER_ERROR:
        words = ", ".join(word for word in (info.error, info.error_description) if word) if info else ""
        given = f"HTTP {status}: {printable(words)[:SAID_LIMIT]}" if words else f"HTTP {status}"
        return Unused(reason=f"Google refused gcloud's token for the configuration {name} ({given})", action=RELOGIN)
    reason = f"Google's token info names no account for gcloud's token for the configuration {name} (HTTP {status})"
    return Unused(reason=reason, action=LATER)


def _drained(reply: http.client.HTTPResponse, deadline: float) -> bytes | None:
    """`reply`'s body to its end, or None once it holds past TOKENINFO_LIMIT bytes; TimeoutError once `deadline`, the
    monotonic time the read ends, has passed, since a socket's timeout bounds each read alone."""
    body = bytearray()
    while chunk := reply.read1(READ_CHUNK):
        body += chunk
        if len(body) > TOKENINFO_LIMIT:
            return None
        if time.monotonic() > deadline:
            raise TimeoutError
    return bytes(body)


def _cause(error: OSError | http.client.HTTPException) -> str:
    """Why a read of the token info failed: the bound for one that timed out, else the system's words for the error,
    else its kind; never the error's message, which can hold what a server or a proxy sent."""
    cause = error.reason if isinstance(error, urllib.error.URLError) else error
    if isinstance(cause, TimeoutError):
        return f"no answer within {TOKENINFO_TIMEOUT_S:g} s"
    if isinstance(cause, OSError) and cause.strerror:
        return cause.strerror
    return type(cause if isinstance(cause, BaseException) else error).__name__


def aws_login(chosen: str | None) -> AwsLogin | Unused:
    """The user's own AWS CLI profile: the one `chosen` names, else DEFAULT_PROFILE, given to the CLI as one
    `--profile=` word, with the account and identity STS names for it; or why there is none, in the CLI's words."""
    if chosen == LEFT_OUT:
        return Unused(reason=f"{PROFILE_VARIABLE} is {LEFT_OUT}", action="unset it to rent on AWS")
    profile = chosen or DEFAULT_PROFILE
    aws = shutil.which("aws")
    if aws is None:
        return Unused(reason="the AWS CLI isn't installed", action="install it to rent on AWS")
    identity = replied(
        _Identity,
        aws,
        "sts",
        "get-caller-identity",
        f"--profile={profile}",
        "--region",
        STS_REGION,
        "--output",
        "json",
    )
    if isinstance(identity, Failed):
        reason = f"aws gave no identity for the AWS profile {profile} ({identity.why})"
        return unused_for(logins.AWS_SSO, profile, reason, identity)
    return AwsLogin(profile=profile, account=identity.account, arn=identity.arn)


def unused_for(cli: logins.Cli, account: str, reason: str, failed: Failed) -> Unused:
    """A cloud the run can't rent on, since a call under `account`'s login failed for `reason`: the login's renewal
    its fix when the CLI's words show it lapsed (`logins.Cli.renewal`), else what the CLI says to do."""
    renew = cli.renewal(account, failed.why)
    return Unused(reason=reason, action=failed.action if renew is None else RENEW, fix=renew)


def nested(value: object, *keys: str) -> object:
    """The value under `keys`, one key a level, in a JSON reply's nested objects; None where one is missing."""
    for key in keys:
        value = cast("dict[str, object]", value).get(key) if isinstance(value, dict) else None
    return value
