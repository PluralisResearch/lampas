"""The operator's public IPv4 address as Cloudflare's trace names it, which ring placement's AWS groups and GCP rules
and `box`'s GCP rule admit, and the admission that keeps it admitted while a command runs (`Admission`). It stands
apart from ring placement's command line and cloud modules, which load torch, numpy and scipy, so that a `box` command
reads the address without loading them; the trace's reader, `placement.probe`, holds to the standard library.
"""

import ipaddress
import json
import subprocess
import sys
import threading
from collections.abc import Callable
from typing import Final, cast

from pluralis.cli.deadline import Wait
from pluralis.cli.lines import say
from pluralis.cli.placement import probe
from pluralis.cli.provider import ProviderError
from pluralis.cli.rental import PreconditionError

# why: the trace Cloudflare serves at every site, which names the address and country a box's traffic leaves from; at
# 1.1.1.1 it is reached over IPv4, so a box with an IPv6 route still shows the IPv4 egress its listing names
TRACE_URL: Final = "https://1.1.1.1/cdn-cgi/trace"
# why: one write to the rules at a time in this process, so two failed calls that measured the same move write it once
_ADMITTING: Final = threading.Lock()


def operator_address(trace_url: str, wait: Wait | None = None) -> str:
    """This machine's public IPv4 address as Cloudflare's trace at `trace_url` sees it, which the groups and rules
    admit; refused when the trace names none. Within `wait`, when one is given, the trace is read in a process of its
    own (`_egress`), since no other thread can cut a read in this one."""
    seen = probe.trace(trace_url) if wait is None else _egress(trace_url, wait)
    address = seen.get("ip")
    try:  # boundary: the trace is outside input; an address that is no IPv4 one is the caller's refusal
        return str(ipaddress.IPv4Address(str(address)))
    except ValueError as error:
        message = f"the trace at {trace_url} names no IPv4 address for this machine ({seen.get('error')}); "
        message += "check its reach or pass --trace-url"
        raise PreconditionError(message) from error


def _egress(trace_url: str, wait: Wait) -> dict[str, object]:
    """The trace at `trace_url` as probe's own `egress` command prints it (`probe.trace`), run in a process of its own
    within `wait` and TRACE_TIMEOUT_S, which the wait's end or its stop ends at once (`Wait.run`); that of no body,
    with `error` naming why, for a process the wait ended or one that ended without its record."""
    within = wait.within(probe.TRACE_TIMEOUT_S)
    span_s = within.left_s()
    try:  # boundary: a trace whose wait ended first named no address, as a trace that failed names none
        done = within.run([sys.executable, "-I", probe.__file__, "egress", "--trace-url", trace_url])
    except subprocess.TimeoutExpired:
        ended = "cut at its caller's stop" if wait.stopped else f"no answer within {span_s:.1f} s"
        return probe.traced("") | {"error": ended}
    if done.returncode != 0:
        return probe.traced("") | {"error": f"its process ended with exit {done.returncode}"}
    return cast("dict[str, object]", json.loads(done.stdout))


class Admission:
    """This machine's address kept admitted to the rules in front of a run's cloud boxes while a command runs. The
    rules admit one address, a /32, and it moves whenever this machine's network changes, so after a move no call from
    here reaches those boxes until the rules admit the new one. Called once a call to such a box never reached it or
    never came back (`pluralis.cli.box.Box.readmit`), with what is left of that call's wait, it measures the
    address again at the trace at `trace_url` and, when it isn't the one admitted last (`admitted`, unknown while
    None), admits it through `admit`, the provider writes that put it in the rules in place of the old one, each of
    their calls within that wait (`Aws.wait`, `Gcp.wait`); the failed call's step then asks the box again within its
    own bound, as after any failed call. A trace or provider call that fails is said in one line, once for a run of
    failures, since the call's own failure already ends or delays its step, and one that the wait's stop ended is not
    said."""

    def __init__(self, trace_url: str, admit: Callable[[str, Wait], object], *, admitted: str | None = None) -> None:
        self._trace_url = trace_url
        self._admit = admit
        self._admitted = admitted
        self._failing = False

    def __call__(self, wait: Wait) -> None:
        """This machine's address measured again and, when it moved, admitted, one write to the rules in this process
        at a time, all of it within `wait`, the failed call's: the trace, the wait for the one write and each provider
        call end at once at the wait's end or its stop, so neither the rental's deadline nor an interrupt waits on
        them; nothing raised."""
        try:  # boundary: the trace and the provider writes that admit this machine; a failure is said, not raised
            address = operator_address(self._trace_url, wait)
            if not wait.acquired(_ADMITTING):
                return
            try:  # why: the one write at a time is let go however the write ends
                if moved := address != self._admitted:
                    self._admit(address, wait)
                    self._admitted = address
            finally:
                _ADMITTING.release()
        except (PreconditionError, ProviderError) as error:
            if not (self._failing or wait.stopped):
                reason = f"failed: the cloud boxes' rules may not admit this machine's address now ({error}); "
                say(reason + "the step goes on, and its calls to those boxes may be refused")
            self._failing = True
            return
        self._failing = False
        if moved:
            say(f"the cloud boxes' rules admit this machine at {address} now, read again after a call failed")
