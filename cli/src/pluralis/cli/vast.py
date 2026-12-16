"""The vast CLI as the rental tools call it, every call bounded and the key taken from this process's environment:
the create of a rental's box under its label, the attach of its key through the API, and its destroy, whose label is
read back before each destroy call and whose absence from consecutive listings after it is the proof that it is gone.
Every call the tools make to vast sits here. `pluralis.testing.gpu_run` and `pluralis.cli.placement.command` are
the commands.

The listing is read a page at a time, each page as the API answers it, and a page that is not such an answer is a
failed call. vast CLI 1.5.1's own listing of every page prints `[]` and exits 0 for an HTTP 200 whose body holds no
instances list, and stops at a later page that answers so (`vastai/api/instances.py`, `show_instances`), so read
through it a box would be gone from the listing while it bills.

vast CLI 1.5.1 sends the key as a bearer header and again as the `api_key` query of every request's URL
(`vastai/api/client.py`), and a call that fails in transport, such as a refused connection, prints a traceback whose
message holds that URL. So every call's output has the key, as given and as a URL carries it, masked before anything
reads or keeps it, and no error, log line or record holds the key. A call the API refuses keeps the API's own reason,
the msg the CLI prints, in one line with every URL taken out, so a refusal says why in the log.

vast refuses a call as too frequent, HTTP 429, while one key and address ask an endpoint past its limit, before the
call does anything. That refusal alone is waited out and the call sent again, a bounded number of tries, each wait
said in one line (`Vast._paced`); every other refusal and failure goes to the caller at once. A destroy proves all of
a release's boxes gone with one listing a look (`destroyed`), so a release of a ring reads the listing as often as a
release of one box; a failed listing settles no box, and the next look reads it again. The threads of a step that
read the listing at once share it (`coalesce.Coalesced`), so a step that reads every box of a ring, as the owner
reads before each act do (`VastProvider.owner_refusal`), sends vast one or two listings rather than a call for each.

`VastProvider` is vast behind the provider port (`pluralis.cli.provider`): its listing in the port's terms and its
destroy; vast maps its own ports, so a run makes no network rules there to drop.

The CLI these calls run is the one `found` names: the vast CLI on PATH, else the release they're written against (PIN)
in the environment uvx makes for it, so its exact pins never meet the command's lock; uvx is asked where that CLI
is once a process, and every call starts it directly (`uvx.executable`). A call's output is read only to REPLY_BYTES.
"""

import ast
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import IO, Final, cast
from urllib.parse import quote_plus

from pluralis.cli import stops, uvx
from pluralis.cli.box import ssh_address
from pluralis.cli.coalesce import Coalesced
from pluralis.cli.deadline import Deadline
from pluralis.cli.lines import say
from pluralis.cli.provider import BoxId, Listed, ProviderError
from pluralis.cli.rental import PreconditionError, label_refusal

# why: the vast CLI a run looks for on PATH, and the release the calls here are written against, which uvx runs where
# none is on PATH
NAME: Final = "vastai"
PIN: Final = "vastai==1.5.1"
# why: uvx's words for PIN, quiet so the vast CLI's own lines alone end a call's error output, on a Python under 3.15,
# since vastai 1.5.1 pins pillow 12.2.0, whose wheels stop at 3.14, and a 3.15 found first would build it from source
UVX_OPTIONS: Final = ("--quiet", "--python", "<3.15")
UVX: Final = (uvx.PROGRAM, *UVX_OPTIONS, PIN)
# why: what a run that finds no vast CLI says, its reason and the action that fixes it
NONE_FOUND: Final = ("neither the vast CLI nor uv is on PATH", f"install uv, which runs {PIN} for this command")
# units: seconds. A vast call past VAST_TIMEOUT_S is a wedged CLI; listings repeat LIST_PAUSE_S apart
VAST_TIMEOUT_S: Final = 120.0
# units: bytes. A call's stdout and its stderr are each read to REPLY_BYTES at most, and a call past it fails. The
# largest reply asked for, a search of 1,000 offers at about 3 KB each as --raw prints them, is about 3 MiB, and a
# listing page of PAGE_ROWS instances about 130 KB
REPLY_BYTES: Final = 16 * 2**20
LIST_PAUSE_S: Final = 20.0
# why: the listings that must lack a destroyed box in a row before it counts as gone, since one listing can lag
ABSENT_LISTINGS: Final = 2
DESTROY_LISTINGS: Final = 6
PAST_DEADLINE: Final = "the rental's deadline has passed, so no call starts"
KEY_VARIABLE: Final = "VAST_API_KEY"
KEY_MASK: Final = "[the vast key]"
# why: the start of the error vast CLI 1.5.1 prints as the last line of stderr under --raw when a call fails,
# `{"error": true, "status_code": N, "msg": ...}` as json.dumps writes it, after which it exits 0
# (`vastai/cli/main.py`, `_emit_error`); a last line with that start is read as JSON and its fields by key, and its
# msg is the API reply's own, the reason it gives (`main.py`, its HTTPError handler)
ERROR_LINE: Final = '{"error": true, "status_code": '
# why: the status that error carries for the CLI's own failure, a ValueError such as an answer it could not read as
# JSON (`main.py`, its ValueError handler), which says nothing of what the API did, so it is a failed call, never a
# refusal
CLI_FAILED: Final = 0
# why: a URL in the API's reason, the masked key in its query counted as part of it, so no query reaches a log
URL: Final = re.compile(rf"[A-Za-z][A-Za-z0-9+.-]*://(?:{re.escape(KEY_MASK)}|\S)+")
URL_MASK: Final = "[a URL]"
# units: characters of the API's reason a log line keeps
REASON_LIMIT: Final = 200
NO_REASON: Final = "no reason given"
# why: the API's statuses that refuse a create for its offer alone, after which another offer may take the same
# request: a bad request for that offer, as for an offer still listed while its machine takes no box, no such offer,
# a conflict over it and an offer gone. A key or credit refusal (401, 402, 403) and a rate limit (429) refuse every
# offer alike, and a server error leaves unknown whether the instance was made
OFFER_REFUSALS: Final = frozenset({400, 404, 409, 410})
# why: two read-only calls the API refuses a key with neither user_read nor billing_read, the nightly's limited key,
# and answers for the account's own: its user record and its charges; a status here is a refusal of the key
KEY_PROOFS: Final = (("show", "user"), ("show", "invoices", "--only_charges"))
KEY_REFUSALS: Final = frozenset({401, 403})
# why: vast's API reference caps a page of `GET /api/v1/instances` at 25 instances; a listing reads at most
# LISTING_PAGES pages, 1,000 instances, far past the team account's, and one longer is refused, never cut short
PAGE_ROWS: Final = 25
LISTING_PAGES: Final = 40
# why: the status the API refuses `show instance` with for an instance it doesn't hold, beside the reply 1.5.1 prints
# for one under --raw, `{"instances": null}` (`vastai/cli/commands/instances.py`, `show__instance`)
NOT_FOUND: Final = 404
# why: the status vast refuses a call with as too frequent, its rate limit, which acts before the call does anything
RATE_LIMITED: Final = 429
# units: tries and seconds. A call vast refuses as too frequent is tried again RATE_WINDOW_S to twice that later, at
# random, RATE_TRIES tries in all. vast documents a limit per endpoint and per key and address, a least interval
# between calls and a cap on short bursts, with no Retry-After and no numbers (docs.vast.ai, "Rate limits and errors").
# It refused offer searches past about 30 in 30 s and listings read 9 to 14 at once past about 6, and answered each
# such listing a minute or two later. A try a whole window later lets the longest window measured pass, and the random
# part spreads calls refused together over the next one. vast CLI 1.5.1's own three tries of a request refused with
# 429, 502, 503 or 504 or cut off come within 0.4 s (`vastai/api/client.py`, `_request`), inside any such window
RATE_TRIES: Final = 3
RATE_WINDOW_S: Final = 30.0

# why: the CUDA 13.0.3 toolkit the lock's torch 2.14.1+cu130 was built with, with nvcc for fast_hadamard_transform's
# build, pinned by the digest of its multi-architecture manifest
IMAGE: Final = (
    "nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266"
)
# why: vast's API reference limits an instance's on-start to 4048 characters
ONSTART_LIMIT: Final = 4048


def found(name: str = NAME) -> str | None:
    """The vast CLI `name` names, as a run records it: the absolute path of the executable file or command on PATH
    `name` names; else, for NAME or PIN, PIN, which `command` runs through uvx, when uvx is on PATH; None otherwise."""
    if (path := shutil.which(name)) is not None:
        return str(Path(path).absolute())
    return PIN if name in {NAME, PIN} and shutil.which(UVX[0]) is not None else None


def command(cli: str, *, bound_s: float = VAST_TIMEOUT_S) -> tuple[str, ...] | str:
    """The words that run the vast CLI `cli`, as `found` names it: `cli` itself, or for PIN the vast CLI in the
    environment uvx makes for it, found once a process with the vast key kept out of uvx's environment
    (`uvx.executable`), or why uvx gave none within `bound_s`."""
    if cli != PIN:
        return (cli,)
    return uvx.executable(PIN, NAME, options=UVX_OPTIONS, bound_s=bound_s, hidden=(KEY_VARIABLE,))


def spelled(cli: str) -> str:
    """The vast CLI `cli` as a line spells it, as a shell reads it: UVX for PIN, which a user can run, else `cli`."""
    return shlex.join(UVX if cli == PIN else (cli,))


class Reply(Enum):
    """How a call's reply is read: as JSON, which `--raw` gives for most calls; as the Python literal the CLI prints
    for a call that ignores `--raw`, as vast CLI 1.5.1's attach ssh does; or not at all."""

    JSON = "JSON"
    PRINTED = "a printed Python literal"
    UNREAD = "unread"


READERS: Final[dict[Reply, Callable[[str], object]]] = {Reply.JSON: json.loads, Reply.PRINTED: ast.literal_eval}


class VastError(ProviderError):
    """A vast CLI call that failed, timed out or answered with something it cannot read."""

    def __init__(self, call: Sequence[str], reason: str) -> None:
        super().__init__(f"vastai {' '.join(call[:2])}: {reason}")


@dataclass(frozen=True, slots=True)
class Refusal:
    """Why the provider refused a call: the HTTP status the API answered with, None for a reply that says the call
    failed, and the API's reason in one line (`api_reason`)."""

    status: int | None
    reason: str

    @property
    def offer_alone(self) -> bool:
        """Whether a create so refused was refused for its offer alone (OFFER_REFUSALS, or a reply that says it
        failed), after which another offer may take the same request."""
        return self.status is None or self.status in OFFER_REFUSALS

    @property
    def answer(self) -> str:
        """The refusal as a log line names it: its HTTP status, or the reply that says the call failed, and the API's
        reason."""
        given = "a reply that says it failed" if self.status is None else f"HTTP {self.status}"
        return f"{given} ({self.reason})"


@dataclass(frozen=True, slots=True)
class Created:
    """What one create request made: the instance the reply named or the listing then showed under the label, None
    when neither did, and the provider's refusal when it answered the request with one, kept beside a listed box too,
    since a refused create that made a box is the case its record most needs."""

    instance: int | None
    refusal: Refusal | None


class RefusedError(VastError):
    """A vast CLI call the API refused with an HTTP status, which the CLI printed as its JSON error with the API's
    reason."""

    def __init__(self, call: Sequence[str], refusal: Refusal) -> None:
        super().__init__(call, f"the API refused it with HTTP {refusal.status}: {refusal.reason}")
        self.refusal = refusal


class RateLimitedError(RefusedError):
    """A call vast still refused as too frequent (RATE_LIMITED) at its last try (`Vast._paced`), the refusal's reason
    naming that try and the seconds waited before it, so what the call would have shown or done is unknown."""


type Rows = dict[int, dict[str, object]]


@dataclass(frozen=True, slots=True, kw_only=True)
class Vast:
    """The vast CLI `cli`, as `found` names it, every call bounded, the key taken from this process's environment;
    with a rental's `deadline`, each call and each wait out of vast's rate limit is bounded by what is left of it too,
    and no call starts once it has passed. Its listings are shared by the threads that read them at once
    (`Coalesced`)."""

    cli: str
    deadline: Deadline | None = None
    listings: Coalesced[Rows] = field(default_factory=Coalesced[Rows], init=False, compare=False, repr=False)

    def call(self, *args: str, reply: Reply = Reply.JSON) -> object:
        """One call under `--raw`, in a session of its own so an operator's ^C at the terminal never cuts it, returns
        its reply read as `reply` says, or None when it is UNREAD; a call vast refuses as too frequent is waited out
        and sent again (`_paced`). It raises `RefusedError` when the API refused it, `RateLimitedError` when vast still
        refused it as too frequent at its last try, and `VastError` past VAST_TIMEOUT_S or the deadline, before it
        starts once the deadline has passed, on a non-zero exit, or on a reply that does not read as `reply` says. The
        error keeps the first 300 characters of the call's error output, with the key masked (`masked`), and a refusal
        keeps the API's reason."""
        refusal, parsed = self._paced(args, reply)
        if refusal is not None:
            raise RefusedError(args, refusal)
        return parsed

    def refused(self, *args: str) -> int | None:
        """The HTTP status the API refused this call with, or None when it answered; its reply is not read. A refusal
        as too frequent is waited out first (`_paced`), and raises RateLimitedError past the last try, since it says
        nothing of the call itself; the CLI's own failure (CLI_FAILED) raises VastError, as a call that fails in any
        other way does."""
        refusal = self._paced(args, Reply.UNREAD)[0]
        return None if refusal is None else refusal.status

    def _paced(self, args: Sequence[str], reply: Reply) -> tuple[Refusal | None, object]:
        """One bounded call (`_once`), tried again while vast refuses it as too frequent (RATE_LIMITED), and never
        for any other refusal or failure: each such refusal said in one line with the API's reason and waited out,
        RATE_WINDOW_S to twice that at random, RATE_TRIES tries in all. A refusal at the last try, or with less than
        its wait left before the deadline, raises RateLimitedError naming the try and the seconds waited."""
        refusal, parsed = self._once(args, reply)
        tried, waited_s = 1, 0.0
        while refusal is not None and refusal.status == RATE_LIMITED:
            wait_s = random.uniform(RATE_WINDOW_S, 2 * RATE_WINDOW_S)  # noqa: S311  # why: jitter
            if tried == RATE_TRIES or (self.deadline is not None and self.deadline.bound(wait_s) < wait_s):
                ends = f"after {waited_s:.0f} s of waits" if tried == RATE_TRIES else "with the deadline nearer"
                reason = f"{refusal.reason}, at try {tried} of {RATE_TRIES} {ends}"
                raise RateLimitedError(args, Refusal(RATE_LIMITED, reason))
            what = f"vastai {' '.join(args[:2])}, try {tried} of {RATE_TRIES} (HTTP {RATE_LIMITED}: {refusal.reason})"
            say(f"failed: {what}; trying again in {wait_s:.0f} s")
            stops.pause(wait_s)
            tried, waited_s = tried + 1, waited_s + wait_s
            refusal, parsed = self._once(args, reply)
        return refusal, parsed

    def _once(self, args: Sequence[str], reply: Reply) -> tuple[Refusal | None, object]:
        """One bounded call: the API's refusal with its status and reason, when the CLI printed one, and the reply read
        as `reply` says otherwise. Its output goes to files rather than pipes, so it never waits on a reader, and each
        is read back only to REPLY_BYTES. In a pool's worker the operator's stop ends it too (`stops.exited`)."""
        if isinstance(words := command(self.cli, bound_s=self._bound(args)), str):
            raise VastError(args, words)
        timeout_s = self._bound(args)
        with (
            tempfile.TemporaryFile() as outputs,
            tempfile.TemporaryFile() as errors,
            subprocess.Popen(
                (*words, *args, "--raw"),
                stdin=subprocess.DEVNULL,
                stdout=outputs,
                stderr=errors,
                start_new_session=True,
            ) as child,
        ):
            try:  # boundary: the vast CLI and its API; a hang and a reply that does not read are each a failed call
                stops.exited(child, timeout_s)
                out, err = (_read_back(args, file) for file in (outputs, errors))
                last = err.strip().splitlines()[-1] if err.strip() else ""
                printed = json.loads(last) if last.startswith(ERROR_LINE) else None
                read = READERS.get(reply) if child.returncode == 0 and printed is None else None
                parsed = None if read is None else read(out)
            except subprocess.TimeoutExpired as error:
                child.kill()
                child.wait()
                raise VastError(args, f"no answer within {timeout_s:.1f} s") from error
            except KeyboardInterrupt:
                child.kill()
                child.wait()
                raise
            except (ValueError, SyntaxError) as error:
                raise VastError(args, f"a reply that is not {reply.value}") from error
        if printed is None and child.returncode != 0:
            reason = f"exit {child.returncode}: {err.strip()[:300]}"
            raise VastError(args, reason)
        return (None if printed is None else refusal_of(args, printed)), parsed

    def _bound(self, args: Sequence[str]) -> float:
        """The seconds a call of `args` may take: VAST_TIMEOUT_S, at most what is left of the deadline; VastError once
        the deadline has passed, so no call starts."""
        timeout_s = VAST_TIMEOUT_S if self.deadline is None else self.deadline.bound(VAST_TIMEOUT_S)
        if timeout_s <= 0:
            raise VastError(args, PAST_DEADLINE)
        return timeout_s

    def listing(self) -> Rows:
        """The account's instances by id, for every owner (`_pages`), from a listing that started after this call
        asked, which the threads reading it meanwhile share (`Coalesced`), a copy of its own. The listing is read to
        settle this rental's state, never to act on another owner's box."""
        return dict(self.listings.read(self._pages))

    def _pages(self) -> Rows:
        """The account's instances by id, for every owner, read PAGE_ROWS at a time with `show instances --limit`,
        under which 1.5.1 prints each page as the API answers it (`listing_page`). A page that is not such an answer, a
        listing past LISTING_PAGES and one holding fewer instances than its last page counts each raise VastError, so
        a reply without its instances, on any page, never reads as a box gone. The count is the last page's, since a
        box created while the pages are read joins the last one."""
        found: Rows = {}
        after: tuple[str, ...] = ()
        for _ in range(LISTING_PAGES):
            args = ("show", "instances", "--limit", str(PAGE_ROWS), *after)
            rows, total, token = listing_page(args, self.call(*args))
            found |= {cast("int", row["id"]): row for row in rows if isinstance(row.get("id"), int)}
            if token is None:
                break
            after = ("--next-token", token)
        else:
            raise VastError(
                ("show", "instances"), f"a listing past {LISTING_PAGES} pages, which no account here holds"
            )
        if len(found) < total:
            reason = f"its pages hold {len(found)} instances where vast counts {total}, so a box may be missing"
            raise VastError(("show", "instances"), reason)
        return found


def _read_back(call: Sequence[str], file: IO[bytes]) -> str:
    """What the call `call` wrote to `file`, read from its start, as text with the key masked (`masked`); VastError
    for output past REPLY_BYTES, of which no more is read."""
    file.seek(0)
    if len(written := file.read(REPLY_BYTES + 1)) > REPLY_BYTES:
        raise VastError(call, f"a reply past {REPLY_BYTES // 2**20} MiB")
    return masked(written.decode(errors="replace"))


def listing_page(call: Sequence[str], reply: object) -> tuple[list[dict[str, object]], int, str | None]:
    """One page of the listing as vast's API reference answers `GET /api/v1/instances`: its rows, the instances it
    counts in all (`total_instances`) and the next page's token, None on the last. A reply that says it failed, or that
    lacks its instances list or its count, raises VastError naming the API's reason (`api_reason`) or the keys it
    holds."""
    fields = cast("dict[str, object]", reply) if isinstance(reply, dict) else {}
    rows, total, token = fields.get("instances"), fields.get("total_instances"), fields.get("next_token")
    if fields.get("success") is False:
        raise VastError(call, f"a page that says it failed ({api_reason(fields.get('msg'))})")
    if (
        not isinstance(rows, list)
        or isinstance(total, bool)
        or not isinstance(total, int)
        or not (token is None or isinstance(token, str))
    ):
        keys = ", ".join(sorted(fields)) or "none"
        raise VastError(call, f"a page that is not the API's listing (its keys: {keys})")
    instances = [cast("dict[str, object]", row) for row in cast("list[object]", rows) if isinstance(row, dict)]
    return instances, total, token or None


def limited_key(vast: Vast) -> str | None:
    """None when the API refuses this process's key each call of KEY_PROOFS with 401 or 403, as it refuses a key with
    neither user_read nor billing_read; otherwise why the key is broader, such as the account's own key."""
    for proof in KEY_PROOFS:
        status = vast.refused(*proof)
        if status not in KEY_REFUSALS:
            answer = "answered" if status is None else f"refused with HTTP {status}"
            return f"the API {answer} `vastai {' '.join(proof)}` for this key, which a limited key is refused"
    return None


def masked(text: str) -> str:
    """`text` with this process's vast key, as given and as a URL's query carries it, replaced by KEY_MASK."""
    key = os.environ.get(KEY_VARIABLE, "")
    return text.replace(quote_plus(key), KEY_MASK).replace(key, KEY_MASK) if key else text


def refusal_of(call: Sequence[str], printed: object) -> Refusal:
    """The refusal of `call` the CLI printed, its error line as read: the status and the API's reason (`api_reason`),
    each read by its key. The CLI's own failure (CLI_FAILED) raises VastError instead, since it says nothing of what
    the API did with the call."""
    fields = cast("dict[str, object]", printed) if isinstance(printed, dict) else {}
    status, reason = fields.get("status_code"), api_reason(fields.get("msg"))
    if not isinstance(status, int) or status == CLI_FAILED:
        raise VastError(call, f"the CLI failed: {reason}")
    return Refusal(status, reason)


def api_reason(msg: object) -> str:
    """The API's reason for a refusal as one line a log can keep: `msg` as text, its JSON when it is not a string,
    with the key masked, each run of whitespace and unprintable characters made one space, and cut to REASON_LIMIT
    characters before each URL left in it is replaced by URL_MASK, so neither the key nor a URL's query reaches the
    log and the replacement never reads a long reply; NO_REASON when the API gave none."""
    text = "" if msg is None else msg if isinstance(msg, str) else json.dumps(msg)
    line = " ".join("".join(char if char.isprintable() else " " for char in masked(text)).split())
    return URL.sub(URL_MASK, line[:REASON_LIMIT])[:REASON_LIMIT] or NO_REASON


def destroy(vast: Vast, instance_id: int, label: str, *, pause_s: float = LIST_PAUSE_S) -> str | None:
    """`destroyed` of this rental's one box `instance_id` under `label`: None once it is gone, else why not."""
    return destroyed(vast, {instance_id: label}, pause_s=pause_s)[instance_id]


@dataclass(slots=True)
class _Destroy:
    """One box's destroy as its looks go (`destroyed`): its whole label; whether a look listed it; whether a destroy
    call went out, answered or not, since one whose answer was lost may still have acted; the looks in a row since
    that lacked it; how it ended, gone or why it isn't proven gone, neither while it goes on; and the failed call that
    kept it from its step at its latest look, its reason should no later look take that step."""

    label: str
    listed: bool = False
    sent: bool = False
    absent: int = 0
    gone: bool = False
    why: str | None = None
    failed: str | None = None

    @property
    def settled(self) -> bool:
        """Whether its destroy has ended, the box gone or not."""
        return self.gone or self.why is not None


def destroyed(vast: Vast, boxes: Mapping[int, str], *, pause_s: float = LIST_PAUSE_S) -> dict[int, str | None]:
    """Destroy each of this rental's boxes `boxes` names, by instance id with its whole label, once its label reads
    back, and wait until ABSENT_LISTINGS looks in a row after its destroy lack it. A look reads the listing once for
    every box not yet settled, then takes each one's step in turn (`_looked`), so a release reads the listing as often
    for a ring of boxes as for one; the looks come `pause_s` apart, at most DESTROY_LISTINGS of them, each pause at
    most what is left of the client's deadline when it has one. By id, None for each box proven gone, and otherwise why
    the operator must look: a label that reads back as another's, the box left alone; a call that failed; or a box
    still listed at the last look. So every teardown goes on to write its record and the box's guard still ends it."""
    destroys = {instance: _Destroy(label) for instance, label in boxes.items()}
    for look in range(DESTROY_LISTINGS):
        if not (pending := {instance: each for instance, each in destroys.items() if not each.settled}):
            break
        if look:
            stops.pause(pause_s if vast.deadline is None else vast.deadline.bound(pause_s))
        _looked(vast, pending)
    still = f"still listed after {DESTROY_LISTINGS} listings"
    return {
        i: None if each.gone else each.why or each.failed or f"instance {i} {still}" for i, each in destroys.items()
    }


def _looked(vast: Vast, pending: Mapping[int, _Destroy]) -> None:
    """One look for the boxes `pending`: the listing, read once for them all, then each one's step in turn (`_step`).
    A failed listing keeps every box from its step, and a call vast still refuses as too frequent (`Vast._paced`) its
    own box and each after it, since each would meet the same limit: neither proves anything of a box, so each such box
    takes its step at the next look (`_kept`). Any other failed call is why its own box isn't proven gone."""
    try:  # boundary: the provider's listing; a failed one proves nothing of any box, each kept to the next look
        listed = vast.listing()
    except VastError as error:
        _kept(pending.values(), error)
        return
    for at, (instance, each) in enumerate(pending.items()):
        try:  # boundary: one box's calls; vast's limit keeps it and each after it to the next look, else it is left
            _step(vast, instance, each, listed.get(instance))
        except RateLimitedError as error:
            _kept(list(pending.values())[at:], error)
            return
        except VastError as error:
            each.why = f"the destroy failed on the provider: {error}"


def _kept(boxes: Iterable[_Destroy], error: VastError) -> None:
    """Each of `boxes` kept from its step this look by the failed call `error`."""
    for each in boxes:
        each.failed = f"the destroy failed on the provider: {error}"


def _step(vast: Vast, instance: int, each: _Destroy, record: object) -> None:
    """One box's step in a look, `record` its row in the look's listing; a failed call raises VastError, and the
    step clears the failure that kept the box from an earlier look's. Until a look has listed the box, a look whose
    listing lacks it reads it by its id (`shown`), since a listing that never showed it proves nothing of it. A box
    neither listed nor shown before any destroy went out is gone at once, and after one, once ABSENT_LISTINGS looks in
    a row lack it; a box under another label is left alone, and one under its own label gets a destroy."""
    each.failed = None
    each.listed |= record is not None
    if record is None and not each.listed:
        record = shown(vast, instance)
    if record is None:
        each.absent += 1
        each.gone = not each.sent or each.absent >= ABSENT_LISTINGS
    elif (refused := label_refusal(record, instance_id=instance, label=each.label)) is not None:
        each.why = f"{refused}; it was left alone"
    else:
        each.absent, each.sent = 0, True
        # why: vast CLI 1.5.1 prints nothing for `destroy instance --raw`, since its command drops the API's reply, so
        # the looks that follow prove the box gone and the reply is not read
        vast.call("destroy", "instance", str(instance), "-y", reply=Reply.UNREAD)


def shown(vast: Vast, instance_id: int) -> object:
    """vast's record of the instance `instance_id`, read by its id (`show instance`), or None when vast says it holds
    no such instance: 1.5.1's reply `{"instances": null}`, or the API's refusal with HTTP 404 (NOT_FOUND). Any other
    reply is returned as it is, for the label read back to judge; a call that fails raises VastError."""
    try:  # boundary: the API's 404 for this call is its answer that it holds no such instance, never a failed call
        record = vast.call("show", "instance", str(instance_id))
    except RefusedError as error:
        if error.refusal.status != NOT_FOUND:
            raise
        return None
    return None if record == {"instances": None} else record


def create(vast: Vast, offer_id: int, label: str, *, disk_gb: float, onstart: str = "", env: str = "") -> Created:
    """The new instance from one create request under `label` for a box with `disk_gb` of disk. Unless the reply names
    the new instance, the listing by the whole label, which only this rental's instance can carry, settles whether one
    was made, after a refusal as after an answer lost on the way, so no box is made that nobody knows of; a listing
    that fails, or that shows two such instances, raises VastError. The provider's refusal, when it answered the
    create with one, is logged in one line and returned with the listed box or with none, its `offer_alone` saying
    whether another offer may take the same request. Neither a box nor a refusal means the outcome is unknown (no
    answer, or one the CLI could not read), since the provider may have acted on a create it never answered. The box's
    on-start runs `onstart`, when there is one; one longer than ONSTART_LIMIT is refused before the request, since the
    provider would refuse or cut it. `env` holds the provider's docker options for the box, such as the ports a
    placement's probes map; none by default. A rental `rent` makes gets its key through `attach_key`, never the
    on-start."""
    if len(onstart) > ONSTART_LIMIT:
        reason = f"the on-start is {len(onstart)} characters, over the provider's {ONSTART_LIMIT}"
        raise PreconditionError(reason)
    starts = ("--onstart-cmd", onstart) if onstart else ()
    args = ("create", "instance", str(offer_id), "--image", IMAGE, "--disk", str(disk_gb), "--ssh", "--direct")
    args += ("--env", env) if env else ()
    reply: object = None
    refusal: Refusal | None = None
    try:  # boundary: a create whose answer is lost may still have made the instance; the listing settles it
        reply = vast.call(*args, "--label", label, *starts, "--cancel-unavail", "--retry", "1")
    except RefusedError as error:
        refusal = error.refusal
    except VastError as error:
        say(f"the create's outcome is unknown ({error}); looking for {label} in the listing")
    fields = cast("dict[str, object]", reply) if isinstance(reply, dict) else {}
    contract = fields.get("new_contract")
    if isinstance(contract, int):
        return Created(contract, None)
    if fields.get("success") is False:
        refusal = Refusal(None, api_reason(fields.get("msg")))
    if refusal is not None:
        say(f"vast answered the create on offer {offer_id} with {refusal.answer}; looking for {label} in the listing")
    mine = [instance for instance, listed in vast.listing().items() if listed.get("label") == label]
    if len(mine) > 1:
        reason = f"{len(mine)} instances carry the label {label}, which only one create could make"
        raise VastError(args, reason)
    return Created(mine[0] if mine else None, refusal)


def attach_key(vast: Vast, instance_id: int, public_key: str) -> None:
    """Attach `public_key`, one public key line, to the instance `instance_id` through the provider's API (`vastai
    attach ssh`), so the provider's own key list carries it for the box's whole life. vast's ssh setup writes the
    box's authorized_keys from that list, at the container's start and again later: such a rewrite dropped a key only
    the on-start had installed after about 1.5 hours in the Flash landing run, and wrote an attached one back 23 s
    after its attach on a kept box. The CLI prints the API's reply as a Python literal, and any reply but success is a
    failed call."""
    args = ("attach", "ssh", str(instance_id), public_key)
    reply = vast.call(*args, reply=Reply.PRINTED)
    answer = cast("dict[str, object]", reply) if isinstance(reply, dict) else {}
    if answer.get("success") is not True:
        raise VastError(args, f"the provider did not attach the key: {reply!s:.200}")
    say(f"a key is attached to instance {instance_id} through the provider's API")


class VastProvider:
    """vast behind the provider port (`provider.Provider`): its account's listing read into the port's terms, one
    instance's owner read from the listing, and its destroy, which reads the label back before each destroy call."""

    def __init__(self, vast: Vast) -> None:
        self.vast = vast

    def listing(self) -> dict[BoxId, Listed]:
        """Every instance of the account, by id, as the port lists a box (`listed_from_vast`)."""
        return {instance: listed_from_vast(fields) for instance, fields in self.vast.listing().items()}

    def owner_refusal(self, box_id: BoxId, label: str) -> str | None:
        """`rental.label_refusal` of the provider's record of the instance `box_id` names, its row in a listing read
        now (`Vast.listing`), which the reads of a step's boxes at once share, so a ring's boxes cost a listing or two
        rather than a call each; no other row of the account is read. A listing that lacks the box shows it gone, and
        the refusal says so. A box of another provider is no vast instance."""
        if not isinstance(box_id, int):
            return f"{box_id} is no vast instance"
        record = self.vast.listing().get(box_id)
        if record is None:
            return f"vast holds no instance {box_id}"
        return label_refusal(record, instance_id=box_id, label=label)

    def destroy(self, boxes: Mapping[BoxId, str], *, pause_s: float) -> dict[BoxId, str | None]:
        """`vast.destroyed` of the instances `boxes` names, one listing a look for them all; a box of another provider
        is no vast instance, left alone."""
        left: dict[BoxId, str | None] = {
            box_id: f"left alone: {box_id} is no vast instance; destroy it through its own provider"
            for box_id in boxes
            if not isinstance(box_id, int)
        }
        mine = {box_id: label for box_id, label in boxes.items() if isinstance(box_id, int)}
        return left | destroyed(self.vast, mine, pause_s=pause_s)

    def drop_rules(self, members: Collection[str]) -> None:
        """Nothing for any `members`: vast maps a box's ports itself, so a run makes no network rules on it."""


def listed_from_vast(fields: Mapping[str, object]) -> Listed:
    """One vast instance's record as the port lists a box: lost when the provider stopped it before it ran, or when it
    runs with no direct ssh port, only the provider's proxy; running with its direct ssh address and the host ports
    the provider maps to its TCP and UDP ports; starting otherwise."""
    held = fields.get("label")
    label = held if isinstance(held, str) else None
    if fields.get("intended_status") == "stopped":
        return Listed(label=label, state="lost", note="the provider stopped it before it ran")
    address, public = ssh_address(dict(fields)), fields.get("public_ipaddr")
    if fields.get("actual_status") != "running" or address is None or not isinstance(public, str):
        return Listed(label=label, state="starting")
    if address[0] != public.strip():
        return Listed(label=label, state="lost", note="no direct ssh port, only the provider's proxy")
    return Listed(
        label=label,
        state="running",
        public_ip=address[0],
        ssh_port=address[1],
        tcp_ports=mapped_ports(fields, "tcp"),
        udp_ports=mapped_ports(fields, "udp"),
    )


def mapped_ports(fields: Mapping[str, object], protocol: str) -> dict[str, int]:
    """The host port the provider maps to each of the box's `protocol` ports but ssh's, by the box's port."""
    ports = fields.get("ports")
    mapped: dict[str, int] = {}
    for key, binds in cast("dict[str, object]", ports).items() if isinstance(ports, dict) else ():
        port, _, kind = key.partition("/")
        first = cast("list[object]", binds)[0] if isinstance(binds, list) and binds else None
        host = cast("dict[str, object]", first).get("HostPort") if isinstance(first, dict) else None
        if kind == protocol and port != "22" and isinstance(host, str) and host.isdigit():
            mapped[port] = int(host)
    return mapped
