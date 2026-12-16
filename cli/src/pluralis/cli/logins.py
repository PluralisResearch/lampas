"""The operator's cloud logins as a run's calls meet them. Every gcloud and AWS CLI call a run makes goes under the
operator's own login, a gcloud configuration's account or an AWS SSO profile, and that login lapses on its own clock,
set by Google's reauthentication policy or the SSO session's length, never by the run. A lapse fails every call until
the operator renews the login, and only the CLI's own words tell it from a call that failed for a moment (`Cli.words`).

The two boundaries that run the CLIs (`gcp.Gcp._run`, `aws.Aws.call`) give this module every call (`called`): one that
fails in its CLI's words opens a lapse of its provider and account, at that UTC time, and the next call of that
account that passes closes it. The record decides nothing, and no path reads it before an act; it only names the lapse
to the operator. Inside a `telling` block, which a run opens over its steps, the first failed call of a lapse tells one
`warn` line with the renew command on a `fix` line under it, from whichever thread made the call, and the first call
that passes after it tells one line saying the login works again; outside one the record keeps quiet, so a command
that refuses names the fix in its own line. The lines that end a run name each lapse still open (`lapsed`) and put its
renew command before their own fix (`renewing`).
"""

import subprocess
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

from pluralis.cli.console import clock_time

# why: a run's step line, by its first word and its text (`console.Lines.step`)
type Tell = Callable[[str, str], None]


@dataclass(frozen=True, slots=True, kw_only=True)
class Cli:
    """A cloud CLI's login as its error output shows a lapse: `words`, any one of which that output holds only when a
    login alone renews it, the kind of account the login is for, and the command that renews an account's login, its
    `{}` the account."""

    words: tuple[str, ...]
    kind: str
    renew: str

    def renewal(self, account: str, said: str) -> str | None:
        """The command that renews `account`'s login when `said`, a failed call's error output, holds one of `words`;
        None for a call that failed for any other reason."""
        return self.renew.format(account) if any(word in said for word in self.words) else None


# why: gcloud 587.0.0's words for a login only a new login renews (google-auth's errors and gcloud's
# `core/credentials`): a reauthentication it can't prompt for, by each of three paths, a refresh token revoked or
# expired, an account with no credentials and a configuration with no account. A token refresh the network cut prints
# gcloud's advice to log in too, which no login fixes, so that advice is no word here
GCLOUD: Final = Cli(
    words=(
        "Reauthentication failed",
        "reauthenticating while refreshing",
        "to complete reauthentication",
        "invalid_grant",
        "does not have any valid credentials",
        "You do not currently have an active account selected",
    ),
    kind="configuration",
    renew="gcloud auth login --configuration={}",
)
# why: AWS CLI 2.36.8's words for an SSO session that lapsed or holds no token (botocore's TokenRetrievalError,
# UnauthorizedSSOTokenError and SSOTokenLoadError); the CLI exits 255 for these and for every network error alike
AWS_SSO: Final = Cli(
    words=(
        "Error when retrieving token from sso",
        "To refresh this SSO session run aws sso login",
        "Error loading SSO Token",
    ),
    kind="profile",
    renew="aws sso login --profile {}",
)


@dataclass(slots=True, kw_only=True)
class Lapse:
    """One login that lapsed: its provider, its account and the account's kind, the command that renews it, when its
    first call failed, in UTC, and whether a run's lines have said so."""

    provider: str
    account: str
    kind: str
    renew: str
    at: datetime
    told: bool = False

    def login(self) -> str:
        """The login in the operator's words."""
        return f"{self.provider}'s login for the {self.kind} {self.account}"


# why: the lapses open now, by provider and account, and the step lines of the `telling` blocks open now, the newest
# last; the launcher's thread, the teardown's pool and the main thread all call the CLIs, so both change under _LOCK
LAPSES: Final[dict[tuple[str, str], Lapse]] = {}
TELLERS: Final[list[Tell]] = []
_LOCK: Final = threading.Lock()


def called(
    provider: str, cli: Cli, account: str, done: subprocess.CompletedProcess[str], *, clears: bool = True
) -> str | None:
    """Take one finished call of `cli` under `account`'s login on `provider`: one that failed with `cli`'s words
    anywhere in its error output opens a lapse, or finds the one open, told once inside a `telling` block (the module's
    docstring); one that passed closes an open lapse, told when its opening was, unless `clears` is False, as for a
    call that reads this machine's own files and passes while the login is lapsed. The lapse and its renew command in
    the operator's words, for the call's error, when the call failed with those words; None otherwise."""
    key = (provider, account)
    with _LOCK:
        if done.returncode == 0:
            ended = LAPSES.pop(key, None) if clears else None
            if ended is not None and ended.told and TELLERS:
                TELLERS[-1]("login", f"{ended.login()} works again")
            return None
        renew = cli.renewal(account, done.stderr)
        if renew is None:
            return None
        opened = Lapse(provider=provider, account=account, kind=cli.kind, renew=renew, at=datetime.now(UTC))
        lapse = LAPSES.setdefault(key, opened)
        if not lapse.told and TELLERS:
            lapse.told = True
            until = f"so the run can't reach its {provider} boxes until it's renewed"
            TELLERS[-1]("warn", f"{lapse.login()} lapsed at {clock_time(lapse.at, datetime.now(UTC))}, {until}")
            TELLERS[-1]("fix", renew)
        return f"{lapse.login()} has lapsed; renew it with {renew}"


@contextmanager
def telling(tell: Tell) -> Generator[None]:
    """`tell` says each lapse for the block (`called`), whichever thread meets it; while blocks nest, the newest's
    says it."""
    with _LOCK:
        TELLERS.append(tell)
    try:  # why: the block's teller goes with it however the block ends
        yield
    finally:
        with _LOCK:
            TELLERS.remove(tell)


def _open() -> list[Lapse]:
    """The lapses open now, by provider and account."""
    with _LOCK:
        return sorted(LAPSES.values(), key=lambda lapse: (lapse.provider, lapse.account))


def lapsed() -> str:
    """The words a run's closing line names the lapses still open in, ` while gcp's login was lapsed`; empty when
    none is."""
    providers = sorted({lapse.provider for lapse in _open()})
    if not providers:
        return ""
    names = " and ".join(f"{provider}'s" for provider in providers)
    return f" while {names} {'logins were' if len(providers) > 1 else 'login was'} lapsed"


def renewing() -> str:
    """The words that put each open lapse's renew command before a closing line's own fix, `renew gcp's login with
    gcloud auth login --configuration=C, then `; empty when none is open."""
    renewals = [f"{lapse.provider}'s login with {lapse.renew}" for lapse in _open()]
    return f"renew {' and '.join(renewals)}, then " if renewals else ""
