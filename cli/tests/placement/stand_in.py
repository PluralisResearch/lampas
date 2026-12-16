"""The stand-ins for the programs ring placement runs, one program that acts by the name it is run under, so each test
links that name to it, and ssh and scp apart in SHELL and a measured box's `python3` in PYTHON3, POSIX sh programs;
each is kept once in pytest's cache (`kept_program`), since this Mac checks a new program for about 0.4 s the first
time it runs and a link to one it has checked not at all.

`vastai` answers as vast CLI 1.5.1 does at the calls placement makes, over the files in STAND_IN_VAST, and appends the
words of each call 1.5.1's parser takes to `calls.jsonl` there: `instances.json`
(the account's instances, with the fields of `vastai show instance`), `offers.json` (what `search offers` prints of
the offers whose geolocation's country the query's `geolocation in [..]` or `notin [..]` admits and whose machine its
`machine_id notin [..]` doesn't name, unless `exclusion-ignored` is in STAND_IN_VAST, an offer whose `unrentable_for`
counts searches shown not rentable for that many, as a machine someone else rents, at most the number in `sample` a
read, each read the next of them in turn, as vast answers a sample of what a query matches, and every search failing
while `search-fails` counts searches to fail), `created.json` (by offer id, the record a create of that offer makes,
under the label the call gives; an offer missing there is refused as vast refuses an offer its search lists and it no
longer has, HTTP 400 `no_such_ask`, which 1.5.1 prints as its JSON error) and `offers-next.json` (listings each create
moves into offers.json's place in turn, as vast's listing moves while a step rents); a call with an option its
command's 1.5.1 help doesn't list, a value of a type 1.5.1 doesn't read or the wrong positionals is refused as 1.5.1's
parser refuses it, with exit 2 (`vast_refusal`); a create appends its on-start, by the new instance's id, to
`onstarts.jsonl`. A call whose first word, or first two joined by a
hyphen, is NAME answers after the seconds in `NAME-delay-s` when STAND_IN_VAST holds that file, as a slow or hung API
does, for the next calls its second number counts when it has one, fails while `NAME-fails` counts such calls to
fail, as an API failing for a moment does, and is refused as too frequent while `NAME-too-frequent` counts such calls
to refuse, printing the JSON error 1.5.1 prints under --raw for the API's HTTP 429 and exiting 0, as vast's rate
limit refuses a call before it acts. `show instance ID` prints one, or for an id it doesn't hold
`{"instances": null}`, or the API's 404 as 1.5.1 prints it under --raw while `not-found` is in STAND_IN_VAST,
vast's two answers for an instance it no longer holds, and `show instances --limit` a page of the listing as the
API answers it, or `{}` from the page a `blank` file names on, as for an HTTP 200 whose body holds no instances
list.
A box a create makes is starting until the next whole listing, and a create on a machine where another box is
starting makes a box vast stops before it runs (`intended_status` stopped), as vast runs one of the boxes created on a
machine together and stops the rest.
`destroy instance ID -y` removes one and prints nothing, since 1.5.1's destroy drops the API's reply. A record's `lag`
hides it from that many listings; an `undying`
record stays listed after its destroy, as a box the provider keeps billing; a `destroy_fails` record fails its destroy
as an unavailable API does and stays listed; a created record whose `answer_lost` makes the box, then fails the create
and every listing until `listing-fails` is gone from STAND_IN_VAST, so the command ends after the provider made the box
and before it learns the box's id. Every call the parser takes fails as an unavailable API does while `api-fails` is in
STAND_IN_VAST, as in an outage. `show user` answers alice's record (USER) and `show invoices` an answer, or, while
`key-refused` is in STAND_IN_VAST, each prints the JSON error 1.5.1 prints under --raw for an API's 403 to stderr and
exits 0, as for a key without those rights.
`attach ssh ID KEY` writes the id and the key to `attached` in STAND_IN_VAST and prints the API's reply as 1.5.1 prints
it, a Python literal, a refusal for a record whose `attach_refused` is set. On a box, `setsid` does what util-linux's
does at the detached start's call, for a host without it, as macOS is; `nvidia-smi` prints a card's name and memory,
and fails while `gpu-fails` is in the box's home, as a card that does not answer; `traceroute` prints `ROUTE` to its
last word, or the route a test left in the box's `routes/<word>`, and fails while `route-fails` is in the box's home,
as a box with no route out, and for ICMP probes alone while `icmp-fails` is, and at its first call copies the file
the box's `watch` names, when it has one, to `watched`, so a test reads what that file held as the box first traced;
`busctl get-property` prints the
deadline timer's ActiveState or NextElapseUSecRealtime as systemd's bus does, from the state and the microseconds in
the box's `timer`, and fails as the bus does for a unit it doesn't know while there is no `timer`, and for any other
object, interface or property. An AWS box's boot timer guard
keeps its extension file and its units under the box's root, which ssh keeps under the box's home; there `systemctl
daemon-reload` does nothing, and `systemctl restart deadline-guard.timer` arms `timer` for the instant the timer's unit
names, as systemd arms it, or, while `timer-stale` is in the box's home, exits 0 and leaves `timer` as it was, as a
restart of the unit systemd still holds from before the reload; and on a host whose own date isn't GNU's, as macOS's
isn't, `date` answers the guard's two calls as GNU date does.

On a box, `ping` answers as iputils ping -n does at the survey's echoes and path MTU sweep, over the box's `ping.json`,
and `iperf3` as iperf3 does at its one-off server and its client's JSON run, at the rate in the box's `iperf.json`.
"""

import contextlib
import fcntl
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

FAULTS = ("lag", "undying", "answer_lost", "destroy_fails", "attach_refused", "unrentable_for", "starting")
# why: the account `show user --raw` answers for, with the two fields of vast's user record the setup check reads
USER: Final = {"id": 1, "email": "alice@example.com", "credit": 500.0}
# why: pluralis.testing.vast_parser's check, copied, since this program runs without site and so can't import the
# testkit. The options each vast CLI 1.5.1 command the tools call takes beside the global --raw, each read from that
# command's --help in 1.5.1, with the type its parser reads the value as, "" for a flag; and the positionals each takes
# by type, None for any number of words (a search's query); an option the tools start to pass joins only once that
# help lists it
VAST_OPTIONS: Final[dict[tuple[str, str], dict[str, str]]] = {
    ("search", "offers"): {"-o": "str", "--limit": "int", "--storage": "float"},
    ("create", "instance"): {
        "--image": "str",
        "--disk": "float",
        "--ssh": "",
        "--direct": "",
        "--env": "str",
        "--label": "str",
        "--onstart-cmd": "str",
        "--cancel-unavail": "",
        "--retry": "int",
    },
    ("show", "instances"): {"--limit": "int", "--next-token": "str"},
    ("destroy", "instance"): {"-y": ""},
    ("show", "invoices"): {"--only_charges": "", "--instance_label": "str"},
}
VAST_POSITIONALS: Final[dict[tuple[str, str], tuple[str, ...] | None]] = {
    ("search", "offers"): None,
    ("create", "instance"): ("int",),
    ("show", "instance"): ("int",),
    ("show", "instances"): (),
    ("attach", "ssh"): ("int", "str"),
    ("destroy", "instance"): ("int",),
    ("show", "user"): (),
    ("show", "invoices"): (),
}
# why: the grammar of int() and float(), the types 1.5.1's parser reads values with, so a value is judged without
# catching their ValueError
VAST_NUMBERS: Final[dict[str, re.Pattern[str]]] = {
    "int": re.compile(r"\s*[+-]?\d(?:_?\d)*\s*"),
    "float": re.compile(
        r"\s*[+-]?(?:(?:\d(?:_?\d)*(?:\.(?:\d(?:_?\d)*)?)?|\.\d(?:_?\d)*)(?:e[+-]?\d(?:_?\d)*)?|inf(?:inity)?|nan)\s*",
        re.IGNORECASE,
    ),
}
VAST_NEGATIVE: Final = re.compile(r"-\d+|-\d*\.\d+")
VAST_SHORT: Final[dict[tuple[str, str], frozenset[str]]] = {
    ("search", "offers"): frozenset({"-b", "-d", "-h", "-i", "-n", "-o", "-r", "-t"}),
    ("create", "instance"): frozenset({"-h"}),
    ("show", "instance"): frozenset({"-h", "-q"}),
    ("show", "instances"): frozenset({"-a", "-h", "-l", "-q", "-s", "-t", "-v"}),
    ("attach", "ssh"): frozenset({"-h"}),
    ("destroy", "instance"): frozenset({"-h", "-y"}),
    ("show", "user"): frozenset({"-h", "-q"}),
    ("show", "invoices"): frozenset({"-c", "-e", "-h", "-p", "-q", "-s"}),
}


def vast_refusal(words: list[str]) -> str | None:
    """What vast CLI 1.5.1's parser says of a call it refuses with its usage exit 2: an option the command lacks, an
    option with no value or one of the wrong type, or a positional missing, extra or of the wrong type; None when it
    takes the call."""
    head = [*words[:2], "", ""]
    command, rest = (head[0], head[1]), [word for word in words[2:] if word != "--raw"]
    options = VAST_OPTIONS.get(command, {})
    positionals: list[str] = []
    while rest:
        word = rest.pop(0)
        if not _option_like(word, command):
            positionals.append(word)
        elif word not in options:
            return f"unrecognized arguments: {word}"
        elif options[word] and (not rest or _option_like(rest[0], command)):
            return f"argument {word}: expected one argument"
        elif options[word] and not _reads(options[word], value := rest.pop(0)):
            return f"argument {word}: invalid {options[word]} value: '{value}'"
    kinds = VAST_POSITIONALS.get(command, ())
    if kinds is not None and len(positionals) != len(kinds):
        return f"{' '.join(command)} takes {len(kinds)} arguments, not {len(positionals)}"
    pairs = zip(kinds, positionals, strict=True) if kinds is not None else iter(())
    wrong = [(kind, value) for kind, value in pairs if not _reads(kind, value)]
    return f"invalid {wrong[0][0]} value: '{wrong[0][1]}'" if wrong else None


def _reads(kind: str, value: str) -> bool:
    """Whether 1.5.1's parser reads `value` as the type `kind` names."""
    return kind == "str" or VAST_NUMBERS[kind].fullmatch(value) is not None


def _option_like(word: str, command: tuple[str, str]) -> bool:
    """Whether 1.5.1's argparse reads `word` as an option of `command` rather than as a value or a positional."""
    if not word.startswith("-") or word == "-":
        return False
    name, equals, _ = word.partition("=")
    return (
        word[:2] in VAST_SHORT.get(command, frozenset())
        or (name.startswith("--") and equals == "=" and " " not in name)
        or (VAST_NEGATIVE.fullmatch(word) is None and " " not in word)
    )


def vastai(words: list[str]) -> int:
    """vast CLI 1.5.1 at search offers, create instance, show instance, show instances and destroy instance, each
    call 1.5.1's parser refuses ended as it ends it (`vast_refusal`)."""
    if (refused := vast_refusal(words)) is not None:
        print(f"vastai: error: {refused}", file=sys.stderr)
        return 2
    here = Path(os.environ["STAND_IN_VAST"])
    if (here / "api-fails").exists():
        sys.exit("the provider's API is unavailable")
    with (here / ".lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with (here / "calls.jsonl").open("a") as calls:
            calls.write(json.dumps([word for word in words if word != "--raw"]) + "\n")
        if words[:2] in (["show", "user"], ["show", "invoices"]):
            return _key_proof(here, words[1])
        return _vastai(here, words)


def _vastai(here: Path, words: list[str]) -> int:
    """One call over the provider's state, which the caller holds alone, as the API serialises an account's calls."""
    if _refused_before_it_acts(here, words):
        return 0
    state = here / "instances.json"
    instances = json.loads(state.read_text())
    match [word for word in words if word != "--raw"]:
        case ["search", "offers", query, *options]:
            return _search(here, query, options)
        case ["create", "instance", offer, *options]:
            _create(here, instances, offer, options)
        case ["show", "instance", number]:
            _show_instance(here, instances, int(number))
        case ["show", "instances", *_] if (here / "listing-fails").exists():
            sys.exit("the provider's API is unavailable")
        case ["show", "instances", "--limit", limit, *after]:
            return _listing_page(here, instances, int(limit), int(after[1]) if after else 1)
        case ["attach", "ssh", number, key]:
            row = next(row for row in instances if row["id"] == int(number))
            with (here / "attached").open("a") as attached:
                attached.write(f"{number} {key}\n")
            print({"success": not row.get("attach_refused"), "msg": "SSH key attached successfully"})
        case ["destroy", "instance", number, "-y"]:
            if any(row["id"] == int(number) and row.get("destroy_fails") for row in instances):
                sys.exit("the provider's API is unavailable")
            kept = [row for row in instances if row["id"] != int(number) or row.get("undying")]
            state.write_text(json.dumps(kept))
        case other:
            sys.exit(f"the stand-in has no answer for {other}")
    return 0


def _create(here: Path, instances: list[dict[str, Any]], offer: str, options: list[str]) -> None:
    """`create instance OFFER`: the box `created.json` names for the offer, under the call's label and starting, or
    stopped before it runs when another box on its machine is starting; or the refusal of an offer vast no longer has
    (the module's docstring). Either way the first listing `offers-next.json` holds takes offers.json's place."""
    if (later := here / "offers-next.json").is_file() and (listings := json.loads(later.read_text())):
        (here / "offers.json").write_text(json.dumps(listings[0]))
        later.write_text(json.dumps(listings[1:]))
    created = json.loads((here / "created.json").read_text())
    if offer not in created:
        gone = f"error 404/3603: no_such_ask Instance type by id {offer} is not available."
        print(json.dumps({"error": True, "status_code": 400, "msg": gone}), file=sys.stderr)
        return
    row = created[offer] | {"label": options[options.index("--label") + 1], "starting": True}
    machine = row.get("machine_id")
    if machine is not None and any(box.get("starting") and box.get("machine_id") == machine for box in instances):
        row |= {"intended_status": "stopped"}
    (here / "instances.json").write_text(json.dumps([*instances, row]))
    _record_onstart(here, row["id"], options)
    if row.get("answer_lost"):
        (here / "listing-fails").touch()
        sys.exit("the provider's API is unavailable")
    print(json.dumps({"success": True, "new_contract": row["id"]}))


def _refused_before_it_acts(here: Path, words: list[str]) -> bool:
    """Whether vast's rate limit refused the call `words` names, its JSON error printed, after the call's delay, and
    unless it failed first, by its first word or its first two joined by a hyphen (the module's docstring)."""
    for name in {words[0], "-".join(words[:2])}:
        _delay(here / f"{name}-delay-s")
        _failed_while_counted(here / f"{name}-fails")
        if _counted(here / f"{name}-too-frequent"):
            print(json.dumps({"error": True, "status_code": 429, "msg": "API requests too frequent"}), file=sys.stderr)
            return True
    return False


def _show_instance(here: Path, instances: list[dict[str, Any]], instance_id: int) -> None:
    """`show instance ID`: the record of the instance `instance_id`, or for one the account doesn't hold
    `{"instances": null}`, or while `not-found` is here the API's 404 as 1.5.1 prints it under --raw, to stderr before
    it exits 0."""
    row = next((row for row in instances if row["id"] == instance_id), None)
    if row is None and (here / "not-found").exists():
        print(json.dumps({"error": True, "status_code": 404, "msg": "no such instance"}), file=sys.stderr)
    else:
        shown = {"instances": None} if row is None else row
        print(json.dumps({key: value for key, value in shown.items() if key not in FAULTS}))


def _listing_page(here: Path, instances: list[dict[str, Any]], size: int, page: int) -> int:
    """`show instances --limit SIZE`, page `page` of the listing as vast's API answers it, its instances by id with
    the next page's token and the count of all, a record whose `lag` is above 0 hidden from it, each such count one
    lower and no box starting once its last page is read; `{}` from the page `blank` names on, as 1.5.1 prints a page
    the API answers with an HTTP 200 whose body holds no instances list."""
    shown = [
        {key: value for key, value in row.items() if key not in FAULTS} for row in instances if not row.get("lag")
    ]
    shown.sort(key=lambda row: row["id"])
    more = len(shown) > page * size
    blank = here / "blank"
    if blank.is_file() and page >= int(blank.read_text()):
        print("{}")
    else:
        rows, token = shown[(page - 1) * size : page * size], str(page + 1) if more else None
        print(json.dumps({"success": True, "instances": rows, "next_token": token, "total_instances": len(shown)}))
    if not more:
        lagged = [row | {"lag": max(row.get("lag", 0) - 1, 0), "starting": False} for row in instances]
        (here / "instances.json").write_text(json.dumps(lagged))
    return 0


def _failed_while_counted(fails: Path) -> None:
    """End the call as an unavailable API ends it while the file `fails` holds a count of calls to fail above 0, which
    it then holds one lower."""
    if _counted(fails):
        sys.exit("the provider's API is unavailable")


def _counted(calls: Path) -> bool:
    """Whether the file `calls` holds a count of calls above 0, which it then holds one lower."""
    if calls.is_file() and (left := int(calls.read_text())) > 0:
        calls.write_text(str(left - 1))
        return True
    return False


def _search(here: Path, query: str, options: list[str]) -> int:
    """`search offers`: every offer whose country and machine `query` admits (`_admitted`, `_machine_admitted`), one
    whose `unrentable_for` is above 0 shown not rentable, each such count then one lower, and at most `sample` of them,
    from where the last read's stopped, and at most the `--limit` the call names, as vast caps a reply; offers.json as
    it is when it holds no JSON list, as vast prints a reply that lists no offers."""
    listing = (here / "offers.json").read_text()
    if not listing.lstrip().startswith("["):
        print(listing)
        return 0
    offers = json.loads(listing)
    shown = [
        {key: value for key, value in row.items() if key not in FAULTS}
        | ({"rentable": False} if row.get("unrentable_for") else {})
        for row in offers
        if _admitted(query, str(row.get("geolocation", "")).rpartition(", ")[2])
        and _machine_admitted(query, row.get("machine_id"), ignored=(here / "exclusion-ignored").exists())
    ]
    if (sample := here / "sample").is_file() and shown:
        most, read = int(sample.read_text()), here / "sample-reads"
        start = (int(read.read_text()) if read.is_file() else 0) * most % len(shown)
        read.write_text(str((int(read.read_text()) if read.is_file() else 0) + 1))
        shown = (shown[start:] + shown[:start])[:most]
    limit = int(options[options.index("--limit") + 1]) if "--limit" in options else None
    print(json.dumps(shown[:limit]))
    (here / "offers.json").write_text(
        json.dumps([row | {"unrentable_for": max(row.get("unrentable_for", 0) - 1, 0)} for row in offers])
    )
    return 0


def _admitted(query: str, country: str) -> bool:
    """Whether `query`'s `geolocation in [..]` or `geolocation notin [..]` admits an offer in `country`, its ISO code;
    a query with neither admits every offer."""
    found = re.search(r"geolocation (in|notin) \[([A-Z,]*)\]", query)
    if found is None:
        return True
    return (country in found.group(2).split(",")) == (found.group(1) == "in")


def _machine_admitted(query: str, machine: object, *, ignored: bool) -> bool:
    """Whether `query`'s `machine_id notin [..]`, unless `ignored`, leaves `machine` in; a query without one admits
    every machine."""
    left_out = re.search(r"machine_id notin \[([0-9,]*)\]", query)
    return ignored or left_out is None or str(machine) not in left_out.group(1).split(",")


def _key_proof(here: Path, read: str) -> int:
    """`show user` (`read` "user") or `show invoices`: an answer, USER for the user, or the API's 403 as 1.5.1
    prints it while `key-refused` is here."""
    if (here / "key-refused").exists():
        print(json.dumps({"error": True, "status_code": 403, "msg": "permission denied"}), file=sys.stderr)
    else:
        print(json.dumps(USER if read == "user" else {"id": 1}))
    return 0


def _record_onstart(here: Path, instance_id: int, options: list[str]) -> None:
    """Append a create's on-start, when it has one, by the new instance's id to `onstarts.jsonl`."""
    if "--onstart-cmd" in options:
        onstart = options[options.index("--onstart-cmd") + 1]
        with (here / "onstarts.jsonl").open("a") as onstarts:
            onstarts.write(json.dumps({"id": instance_id, "onstart": onstart}) + "\n")


def _delay(delay: Path) -> None:
    """Sleep the seconds `delay` holds, when it exists, once for each of the calls its second number counts when it
    has one."""
    if not delay.is_file():
        return
    seconds, *calls = delay.read_text().split()
    if calls:
        if int(calls[0]) <= 0:
            return
        delay.write_text(f"{seconds} {int(calls[0]) - 1}")
    time.sleep(float(seconds))


def nvidia_smi(_: list[str]) -> int:
    """A card's name and memory, or a failure while `gpu-fails` is in the box's home."""
    if Path("gpu-fails").exists():
        print("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.")
        return 9
    print("NVIDIA RTX PRO 6000 Blackwell Server Edition, 97887 MiB")
    return 0


# why: a route as traceroute -n prints one across the public internet: the box's own gateway, a TTL no router
# answered, two routers of one TTL on parallel paths, an answer annotated !X, then the target
ROUTE = (
    "traceroute to {target} ({target}), 30 hops max, 60 byte packets\n"
    " 1  10.0.0.1  0.412 ms  0.388 ms  0.371 ms\n"
    " 2  * * *\n"
    " 3  198.51.100.1  1.204 ms 198.51.100.2  1.311 ms  1.198 ms\n"
    " 4  203.0.113.7  2.950 ms !X  3.010 ms  2.987 ms\n"
    " 5  {target}  3.402 ms  3.388 ms  3.391 ms\n"
)


def traceroute(words: list[str]) -> int:
    """`ROUTE` to the last word, or the box's own route there when its home holds one under `routes/`, or a failure
    while `route-fails` is in the box's home, and for ICMP probes (-I) while `icmp-fails` is; at its first call, the
    file `watch` names copied to `watched`."""
    if Path("watch").is_file() and not Path("watched").exists():
        Path("watched").write_bytes(Path(Path("watch").read_text()).read_bytes())
    if Path("route-fails").exists() or ("-I" in words and Path("icmp-fails").exists()):
        print("connect: Network is unreachable", file=sys.stderr)
        return 1
    own = Path("routes", words[-1])
    print(own.read_text() if own.is_file() else ROUTE.format(target=words[-1]), end="")
    return 0


# units: bytes of IPv4 and ICMP header around ping's payload; the MTU a box's path has unless its `ping.json` names one
ICMP_IPV4_HEADERS = 28
PATH_MTU = 1500


def ping(words: list[str]) -> int:
    """iputils ping -n: `-c` echoes to the last word, sequences from 1, sequence n's round trip 1 + n / 10 ms, none
    for a sequence in the box's `ping.json` under `lost` and a second reply marked (DUP!) for one under `duplicated`;
    with `-M do`, no reply to an IPv4 packet, `-s` bytes of payload and its headers, over the `mtu` there, 1500 unless
    named. Exit 1 when no echo came back, as ping's."""
    script = json.loads(Path("ping.json").read_text()) if Path("ping.json").is_file() else {}
    count, payload, target = int(words[words.index("-c") + 1]), int(words[words.index("-s") + 1]), words[-1]
    too_big = "-M" in words and payload + ICMP_IPV4_HEADERS > script.get("mtu", PATH_MTU)
    lost = set(range(1, count + 1)) if too_big else set(script.get("lost", []))
    print(f"PING {target} ({target}) {payload}({payload + ICMP_IPV4_HEADERS}) bytes of data.")
    replies = [n for n in range(1, count + 1) if n not in lost]
    for n in replies:
        reply = f"{payload + 8} bytes from {target}: icmp_seq={n} ttl=64 time={1 + n / 10:.2f} ms"
        print(reply)
        if n in script.get("duplicated", []):
            print(f"{reply} (DUP!)")
    print(f"\n--- {target} ping statistics ---")
    print(f"{count} packets transmitted, {len(replies)} received, {100 * len(lost) / count:g}% packet loss")
    return 0 if replies else 1


def iperf3(words: list[str]) -> int:
    """iperf3 at the survey's two calls: `-s -1 -p PORT` listens, says so as iperf3 does, at once with `--forceflush`
    and only as it exits without, as iperf3 3.16 does into a pipe, takes one client's bytes to their end and exits 0;
    `-c HOST -p PORT -P N` sends to that server, then prints iperf3's JSON summary at `mbit_s` a stream in the box's
    `iperf.json`, 800 unless named, sent and received alike, with no retransmits."""
    port = int(words[words.index("-p") + 1])
    if "-s" in words:
        banner, held = f"-----------\nServer listening on {port} (test #1)\n-----------", "--forceflush" not in words
        with socket.create_server(("127.0.0.1", port)) as server:
            if not held:
                print(banner, flush=True)
            peer, _ = server.accept()
            with peer:
                while peer.recv(1 << 16):
                    pass
        if held:
            print(banner)
        return 0
    with socket.create_connection((words[words.index("-c") + 1], port)) as peer:
        peer.sendall(bytes(1 << 16))
    script = json.loads(Path("iperf.json").read_text()) if Path("iperf.json").is_file() else {}
    bits = script.get("mbit_s", 800) * int(words[words.index("-P") + 1]) * 1e6
    sums = {"sum_sent": {"bits_per_second": bits, "retransmits": 0}, "sum_received": {"bits_per_second": bits}}
    print(json.dumps({"start": {}, "intervals": [], "end": sums}, indent=1))
    return 0


# why: the deadline timer's object on systemd's bus, `deadline-guard.timer` escaped as sd-bus escapes a path's label,
# each byte but a letter or a digit as `_` and its two hex digits, and the two properties read there, by interface
TIMER_PATH = "/org/freedesktop/systemd1/unit/deadline_2dguard_2etimer"
TIMER_PROPERTIES = {
    ("org.freedesktop.systemd1.Unit", "ActiveState"): 's "{state}"',
    ("org.freedesktop.systemd1.Timer", "NextElapseUSecRealtime"): "t {due}",
}


def busctl(words: list[str]) -> int:
    """`busctl get-property` on systemd's bus of the timer's ActiveState on its Unit interface, as `s "<state>"`, or
    its NextElapseUSecRealtime on its Timer interface, as `t <microseconds>`, from the box's `timer`. Any other object,
    or the timer's while there is no `timer`, is refused as the bus refuses an object it doesn't know, and any other
    interface or property as it refuses one it doesn't know."""
    _, _, path, interface, name = words
    if path != TIMER_PATH or not Path("timer").is_file():
        print(f"Failed to get property {name} on interface {interface}: Unknown object '{path}'.", file=sys.stderr)
        return 1
    if (shown := TIMER_PROPERTIES.get((interface, name))) is None:
        why = f"Unknown interface {interface} or property {name}."
        print(f"Failed to get property {name} on interface {interface}: {why}", file=sys.stderr)
        return 1
    state, due = Path("timer").read_text().split()
    print(shown.format(state=state, due=due))
    return 0


# why: the boot timer's unit, under the box's home as ssh keeps it there (SHELL), and the line naming its
# instant as `aws.extension_script` writes it
TIMER_UNIT = Path("etc/systemd/system/deadline-guard.timer")
ON_CALENDAR = "OnCalendar="


def systemctl(words: list[str]) -> int:
    """systemd's `daemon-reload`, which does nothing here, and `restart deadline-guard.timer`, which arms `timer` for
    the instant the timer's unit names on its OnCalendar line, in UTC, or leaves it as it was while `timer-stale` is in
    the box's home; any other call fails as systemctl does for a unit it doesn't know."""
    match words:
        case ["daemon-reload"]:
            return 0
        case ["restart", "deadline-guard.timer"] if Path("timer-stale").exists():
            return 0
        case ["restart", "deadline-guard.timer"]:
            (line,) = [line for line in TIMER_UNIT.read_text().splitlines() if line.startswith(ON_CALENDAR)]
            due = datetime.strptime(line.removeprefix(ON_CALENDAR), "%Y-%m-%d %H:%M:%S UTC").replace(tzinfo=UTC)
            Path("timer").write_text(f"active {int(due.timestamp()) * 1_000_000}")
            return 0
        case _:
            print(f"Failed to {' '.join(words)}: Unit not found.", file=sys.stderr)
            return 5


def date(words: list[str]) -> int:
    """GNU date at the boot timer guard's two calls: `+%s`, now in epoch seconds, and `-u -d @SECONDS +FORMAT`, that
    instant in UTC; any other call fails."""
    match words:
        case ["+%s"]:
            print(int(time.time()))
        case ["-u", "-d", instant, form] if instant.startswith("@") and form.startswith("+"):
            print(datetime.fromtimestamp(int(instant[1:]), UTC).strftime(form[1:]))
        case _:
            print(f"date: the stand-in takes no {' '.join(words)}", file=sys.stderr)
            return 1
    return 0


def setsid(words: list[str]) -> int:
    """util-linux's setsid at the detached start's call, `setsid -f COMMAND...`: the command runs in a session of its
    own, in the background, and this returns at once."""
    subprocess.Popen(words[1:] if words[:1] == ["-f"] else words, start_new_session=True)  # why: as setsid
    return 0


def forward(words: list[str]) -> int:
    """ssh's local forwarding at the tunnel's `-N -L 127.0.0.1:PORT:127.0.0.1:BOX_PORT` (`SHELL`): PORT on this
    machine's loopback takes connections, each carried to BOX_PORT on the box's loopback, which a stand-in box shares
    with this machine, until the process is ended; exit 255 at once when PORT can't be bound, as ssh's
    ExitOnForwardFailure ends it."""
    bind, port, host, box_port = words[0].rsplit(":", 3)
    listener = socket.socket()
    try:  # why: a port another process holds ends the tunnel as the real client does
        listener.bind((bind, int(port)))
    except OSError as error:
        print(f"bind [{bind}]:{port}: {error.strerror}", file=sys.stderr)
        return 255
    listener.listen()
    while True:
        client, _ = listener.accept()
        try:  # why: a box port nothing holds closes the forwarded connection, as sshd's refused channel does
            upstream = socket.create_connection((host, int(box_port)))
        except OSError:
            client.close()
            continue
        for source, sink in ((client, upstream), (upstream, client)):
            threading.Thread(target=_carried, args=(source, sink), daemon=True).start()


def _carried(source: socket.socket, sink: socket.socket) -> None:
    """Every byte `source` sends, sent on to `sink`, until `source` ends; then `sink`'s sending side is shut."""
    with contextlib.suppress(OSError):  # why: either end closing ends the copy
        while block := source.recv(65536):
            sink.sendall(block)
        sink.shutdown(socket.SHUT_WR)


def checked(_: list[str]) -> int:
    """Run by its own name, the stand-in does nothing, so the first run this Mac checks a new program at is spent."""
    return 0


# why: ssh and scp, which the fixtures keep as a program of their own; a launcher's run makes tens of their calls
# one after another, and this interpreter's start would cost each about three times a shell's
SHELL: Final = r"""#!/bin/sh
# The stand-ins for ssh and scp that ring placement's tests put first on PATH (`conftest.py`, `programs`), one program
# that acts by the name it is run under, as the Python program around this text does for the rest. It is POSIX sh,
# since a launcher's run makes tens of these calls one after another, and an interpreter's start costs each about three
# times a shell's.
#
# `ssh` runs its command, the last word, with bash in the home folder of the box whose ssh port follows `-p`
# (STAND_IN_BOXES/<port>), with the box's own `bin/` and then `box-tools/` beside the folder of the name it runs under
# first on PATH, as root's shell does in /root on a box, from the box's own small environment and never this machine's,
# whose proxy variables would read as the box's, with the stand-in boxes' folder, which a box's own ssh reaches the
# other boxes through. The forwardings the real client leaves on for the call, an agent, an X11 display or a port,
# resolved by `ssh -G` over the operator's configuration file, STAND_IN_SSH_CONFIG or none, are appended as one line a
# session to `forwarded.log` in STAND_IN_BOXES, and a session that forwards an agent hands the box the caller's agent
# socket, as sshd does. A box whose home holds `stall`, a word and a count of seconds, sleeps that long before any
# command holding the word, as a box whose probe hangs does, marking `stalling` in its home as it begins, and one whose
# home holds `linger` sleeps that long after such a command, its output already with the caller, as a call that has
# not returned yet. A box whose home holds `drop`, a word and a count of calls, fails that many calls holding the word
# with ssh's 255 and its words for a connect that timed out, as this machine's connection lost for a moment fails
# them, the count one lower each time, and one whose home holds `lost` fails them once each has run, with ssh's words
# for a session the box's end closed, as a box whose network closes its sessions fails them, or `unheard`, with its
# words for a session whose keepalives got no answer, as a call in flight fails once this machine's connection drops,
# and one whose home holds `fails` fails them before each runs, with exit 1 and Python's words for a port another
# process holds, as a server that can't bind its port fails at once, its box answering; a third count lets that many
# calls holding the word through first, one lower each time. A box
# whose home holds `flood`, a count of bytes, prints that many and a newline before every command's output, as a
# compromised box's shell prints whatever it likes, whatever the command asks for. A box whose home holds `banner`
# writes it to stderr first on every call, as vast's sshd writes its welcome. A call with `-N` runs no command and
# holds its `-L` forwarding open through `forward` beside it until it is ended, as the tunnel's call does. An AWS box's
# boot timer guard keeps its extension file and its units under the box's root, which a test can't write on this
# machine, so those two folders are kept under the box's home. While coverage measures this machine's run and the test
# measures its boxes (STAND_IN_MEASURED, which `measured_boxes` sets), the box's environment holds its
# COVERAGE_PROCESS_CONFIG too, with `measured/` and its `python3` (PYTHON3) ahead of `box-tools/` on its PATH, so
# coverage measures each Python process the box runs as it measures this machine's.
#
# `scp` copies a file, or a folder, between this machine and a path under the home of the box whose port follows `-P`:
# the second to last word to the last, either of them `root@HOST:PATH`. It forwards nothing, since OpenSSH's scp turns
# forwarding off for its own ssh. A copy onto a box is kept as a line of `copies.log` in STAND_IN_BOXES, the copy's
# path and its source's with a tab between them, which the box's `python3` reads (PYTHON3). The copy is written by
# the call's own process, as scp's own sink writes it, so a call
# killed mid-copy writes nothing more, except while a fault below follows the copy. A folder copied to a path that
# exists fails, and a copy whose source or target holds the word of the box's `drop` fails as an ssh call holding it
# does. A copy off the box fails while
# `fetch-fails` is in its home, only that many copies when it holds a count, which it then holds one lower, as a link
# lost for a while; while `fetch-garbled` is there, the copy comes with a byte that isn't UTF-8 added to its manifest,
# as a process on the box writing into a folder being copied off it; and while `fetch-cut` is there, it fails after
# it has copied everything but the second half of the copy's largest file, as a connection lost mid-copy leaves it,
# only that many copies when it holds a count, which it then holds one lower.
#
# Each refuses, with ssh's status 255 and its words, the options the real ssh refuses, read with `ssh -G` over no
# configuration file: ssh its own, and scp the -F, -i, -o and -P it hands to ssh as ssh's -F, -i, -o and -p, beside a
# flag outside the -q and -r the tools pass, which it refuses as scp refuses one it lacks. A port with no home, or
# whose home holds `unreachable`, fails with 255 too, as a refused connection and a box the operator lost its route to,
# and so does a cloud box whose `firewall`, the ssh sources its provider's rules admit as the AWS and GCP stand-ins
# write them, lists no /32 of this machine's address, STAND_IN_OPERATOR's or 127.0.0.1, as its provider drops it.
# Run by any other name, it does nothing.
#
# A file-size limit its caller set, as a test sets one for a full disk here, reaches only the copy scp writes onto
# this machine: a box writes to its own disk, which no limit of this machine's reaches, and these stand-ins' own
# logs are no part of the run.
set -u

# why: the caller's limit, in the shell's own blocks, for scp's copy onto this machine alone
cut=$(ulimit -f)
ulimit -f unlimited

real_ssh=/usr/bin/ssh

# replaced TEXT OLD NEW: TEXT with every OLD in it NEW
replaced() {
  rest=$1 out=''
  while :; do
    case $rest in
      *"$2"*) out=$out${rest%%"$2"*}$3 rest=${rest#*"$2"} ;;
      *) break ;;
    esac
  done
  printf '%s' "$out$rest"
}

# reached PORT: the box's home for an ssh port, in `box`; false for a port with no home, one lost, or one whose
# firewall doesn't admit this machine's address
reached() {
  box=${STAND_IN_BOXES:?}/$1
  [ -n "$1" ] && [ -d "$box" ] && [ ! -e "$box/unreachable" ] || return 1
  [ ! -e "$box/firewall" ] || grep -qxF "${STAND_IN_OPERATOR:-127.0.0.1}/32" "$box/firewall"
}

# forwardings ANSWER: the forwardings `ssh -G`'s ANSWER leaves on, as ` NAME ... `, in `on`
forwardings() {
  on=' ' saved_ifs=$IFS
  IFS='
'
  set -f
  for line in $1; do
    name=${line%% *} value=${line#* }
    case $name in
      forwardagent | forwardx11 | localforward | remoteforward | dynamicforward) [ "$value" = no ] || on="$on$name " ;;
    esac
  done
  set +f
  IFS=$saved_ifs
}

# resolved WORDS...: refuse WORDS with ssh's words and status 255 as `ssh -G` over no configuration file refuses
# them, and otherwise set `on` to the forwardings they leave on; the same words resolve the same way, so each answer is
# kept in `resolved.log` beside the boxes and read from there again, since a session's calls repeat a few sets of
# options and ssh's own start would cost each about a quarter of the call
resolved() {
  memo=${STAND_IN_BOXES:+$STAND_IN_BOXES/resolved.log} key='' on=''
  for word do key=$key${#word}:$word; done
  if [ -n "$memo" ] && [ -f "$memo" ]; then
    while IFS= read -r line; do
      case $line in "$key|"*) on=${line#"$key|"} && return ;; esac
    done <"$memo"
  fi
  answer=$("$real_ssh" -G -F /dev/null "$@" 2>&1) || {
    printf '%s\n' "$answer" >&2
    exit 255
  }
  forwardings "$answer"
  [ -z "$memo" ] || printf '%s|%s\n' "$key" "$on" >>"$memo"
}

# slept_for FILE COMMAND: sleep the seconds FILE names when COMMAND holds the word it names first, marking FILE's name
# and `ing` beside it as the sleep begins
slept_for() {
  [ -f "$1" ] || return 0
  read -r word seconds _ <"$1" || :
  case $2 in *"$word"*) [ -z "$word" ] || { : >"${1}ing"; sleep "$seconds"; } ;; esac
}

# dropped_for FILE COMMAND WORDS: fail with ssh's 255 and WORDS when COMMAND holds the word FILE names first and the
# count after it is above 0, which FILE then holds one lower, once the third count, of such calls let through first,
# is down to 0
dropped_for() {
  [ -f "$1" ] || return 0
  read -r word left first _ <"$1" || :
  case $2 in *"$word"*) ;; *) return 0 ;; esac
  [ -n "$word" ] && [ "${left:-0}" -gt 0 ] || return 0
  if [ "${first:-0}" -gt 0 ]; then
    printf '%s %s %s\n' "$word" "$left" "$((first - 1))" >"$1"
    return 0
  fi
  printf '%s %s\n' "$word" "$((left - 1))" >"$1"
  echo "$3" >&2
  exit 255
}

as_ssh() {
  case $0 in */*) here=${0%/*} ;; *) here=. ;; esac
  case $here in /*) ;; *) here=$PWD/$here ;; esac
  # why: the command is the last word; every word before it, an option or the destination, stays in "$@"
  count=$# index=0 command=''
  for word do
    index=$((index + 1))
    [ "$index" -eq 1 ] && set --
    if [ "$index" -eq "$count" ]; then command=$word; else set -- "$@" "$word"; fi
  done
  # why: a call with -N runs no command, so its last word is the destination
  case " $* " in *" -N "*) set -- "$@" "$command" && command='' ;; esac
  port='' previous='' spec=''
  for word do
    [ "$previous" != -p ] || port=$word
    [ "$previous" != -L ] || spec=$word
    previous=$word
  done
  resolved "$@"
  reached "$port" || {
    echo "ssh: connect to host: Connection refused" >&2
    exit 255
  }
  dropped_for "$box/drop" "$command" "ssh: connect to host host port $port: Operation timed out"
  slept_for "$box/stall" "$command"
  if [ -n "${STAND_IN_SSH_CONFIG:-}" ]; then
    answer=$("$real_ssh" -G -F "$STAND_IN_SSH_CONFIG" "$@" 2>/dev/null) || exit 1
    forwardings "$answer"
  fi
  forwarded=''
  for key in dynamicforward forwardagent forwardx11 localforward remoteforward; do
    case $on in *" $key "*) forwarded=${forwarded:+$forwarded }$key ;; esac
  done
  printf '%s\n' "$forwarded" >>"$STAND_IN_BOXES/forwarded.log"
  [ -n "$command" ] || exec "$here/forward" "$spec"
  [ ! -f "$box/banner" ] || cat "$box/banner" >&2
  measured=''
  [ -z "${STAND_IN_MEASURED:-}" ] || [ -z "${COVERAGE_PROCESS_CONFIG+set}" ] || measured=$here/../measured:
  set -- HOME="$box" PATH="$box/bin:$measured$here/../box-tools:$PATH" LANG=C.UTF-8 STAND_IN_BOXES="$STAND_IN_BOXES"
  [ -z "$measured" ] || set -- "$@" COVERAGE_PROCESS_CONFIG="$COVERAGE_PROCESS_CONFIG"
  case " $forwarded " in
    *" forwardagent "*) [ -z "${SSH_AUTH_SOCK+set}" ] || set -- "$@" SSH_AUTH_SOCK="$SSH_AUTH_SOCK" ;;
  esac
  run=$command
  case $run in
    */var/lib/deadline-guard* | */etc/systemd/system*)
      run=$(replaced "$run" /var/lib/deadline-guard var/lib/deadline-guard)
      run=$(replaced "$run" /etc/systemd/system etc/systemd/system)
      ;;
  esac
  cd "$box" || exit 255
  if [ -f "$box/flood" ]; then
    read -r bytes <"$box/flood" || :
    head -c "$bytes" /dev/zero | tr '\0' x
    echo
  fi
  (dropped_for "$box/fails" "$command" "OSError: [Errno 98] Address already in use") || exit 1
  env -i "$@" bash -c "$run"
  status=$?
  slept_for "$box/linger" "$command"
  dropped_for "$box/lost" "$command" "Connection to host closed by remote host."
  dropped_for "$box/unheard" "$command" "Timeout, server host not responding."
  exit "$status"
}

# on_this_machine WORD: the path a word names on this machine, under the box's home for `USER@HOST:PATH`
on_this_machine() {
  case $1 in
    *:*@* | *@*:*) ;;
    *) printf '%s' "$1" && return ;;
  esac
  case ${1#*:} in
    /*) printf '%s' "${1#*:}" ;;
    '') printf '%s' "$box" ;;
    *) printf '%s' "$box/${1#*:}" ;;
  esac
}

as_scp() {
  # why: the source and the target are the last two words; each option before them that scp hands to ssh stays in
  # "$@" as ssh's own
  count=$# index=0 source='' target='' port='' handed=''
  for word do
    index=$((index + 1))
    [ "$index" -eq 1 ] && set --
    if [ "$index" -eq "$((count - 1))" ]; then
      source=$word
    elif [ "$index" -eq "$count" ]; then
      target=$word
    elif [ -n "$handed" ]; then
      set -- "$@" "$handed" "$word"
      [ "$handed" != -p ] || [ -n "$port" ] || port=$word
      handed=''
    else
      case $word in
        -F | -i | -o) [ "$index" -lt "$((count - 2))" ] && handed=$word && continue ;;
        -P) [ "$index" -lt "$((count - 2))" ] && handed=-p && continue ;;
        -q | -r) continue ;;
      esac
      echo "scp: illegal option -- ${word#"${word%%[!-]*}"}" >&2
      exit 255
    fi
  done
  resolved "$@" box
  reached "$port" || exit 255
  dropped_for "$box/drop" "$source $target" "ssh: connect to host host port $port: Operation timed out"
  from_box=''
  case $source in *:*) from_box=yes ;; esac
  if [ -n "$from_box" ] && [ -f "$box/fetch-fails" ]; then
    read -r left <"$box/fetch-fails" || :
    if [ -z "$left" ] || [ "$left" -gt 0 ]; then
      [ -z "$left" ] || printf '%s' "$((left - 1))" >"$box/fetch-fails"
      echo "scp: Connection reset by peer" >&2
      exit 1
    fi
  fi
  source=$(on_this_machine "$source")
  target=$(on_this_machine "$target")
  if [ ! -e "$source" ]; then
    echo "scp: $source: No such file or directory" >&2
    exit 1
  fi
  name=$source
  while :; do case $name in */) name=${name%/} ;; *) break ;; esac; done
  copy=$target
  [ ! -d "$target" ] || copy=$target/${name##*/}
  if [ -z "$from_box" ]; then
    case $source in /*) original=$source ;; *) original=$PWD/$source ;; esac
    printf '%s\t%s\n' "$copy" "$original" >>"$STAND_IN_BOXES/copies.log"
  fi
  faulted='' cutting=''
  if [ -n "$from_box" ] && [ -f "$box/fetch-cut" ]; then
    read -r cuts <"$box/fetch-cut" || :
    if [ -z "$cuts" ] || [ "$cuts" -gt 0 ]; then
      [ -z "$cuts" ] || printf '%s' "$((cuts - 1))" >"$box/fetch-cut"
      cutting=yes faulted=yes
    fi
  fi
  [ -z "$from_box" ] || [ ! -e "$box/fetch-garbled" ] || faulted=yes
  [ -z "$from_box" ] || ulimit -f "$cut"
  if [ ! -d "$source" ]; then
    [ -n "$faulted" ] || exec cp -p "$source" "$copy"
    cp -p "$source" "$copy" || exit 1
  elif [ -e "$copy" ]; then
    echo "scp: $copy: File exists" >&2
    exit 1
  else
    [ -n "$faulted" ] || exec cp -RLp "$source" "$copy"
    cp -RLp "$source" "$copy" || exit 1
  fi
  if [ -n "$from_box" ] && [ -e "$box/fetch-garbled" ]; then
    printf '\377\n' >>"$copy/MANIFEST.sha256" || exit 1
  fi
  if [ -n "$cutting" ]; then
    # why: wc ends a call of more than one file with their total, a line no path of the copy's reads as
    find "$copy" -type f -exec wc -c {} + | {
      largest='' most=-1
      while read -r size file; do
        [ "$file" = total ] || [ "$size" -le "$most" ] || { largest=$file && most=$size; }
      done
      dd if=/dev/null of="$largest" bs=1 seek="$((most / 2))" 2>/dev/null
    }
    echo "scp: Connection reset by peer" >&2
    exit 1
  fi
  exit 0
}

case ${0##*/} in
  ssh) as_ssh "$@" ;;
  scp) as_scp "$@" ;;
esac
"""


# why: a shell program, so a box's call of python3 starts one interpreter, the one it runs
PYTHON3: Final = r"""#!/bin/sh
# The stand-in for a measured box's `python3` (`conftest.py`, `programs`, `measured_boxes`): this machine's
# interpreter, whose path the fixture writes in place of @PYTHON@, except that a script copied onto the box from this
# machine, each copy a line of `copies.log` in STAND_IN_BOXES that scp or the fixture setting the box up writes, runs
# as the module it was copied from while the two hold the same bytes: that file's lines, under the name an import from
# this machine's path gives it, as `python3 -m` names the module it runs, so coverage counts them as the module's own
# with no package imported. The script keeps its name as its first word and the box's folder as the one it runs from,
# as python3 gives a script, and a copy the box has changed runs as itself. Run with no words, as it is once when it is
# kept, it does nothing.
set -u
[ "$#" -gt 0 ] || exit 0
real='@PYTHON@'
log=${STAND_IN_BOXES:-}/copies.log
if [ -f "$1" ] && [ -f "$log" ]; then
  case $1 in /*) script=$1 ;; *) script=$PWD/$1 ;; esac
  tab=$(printf '\t')
  while IFS=$tab read -r copy source; do
    case $script in
      "$copy") original=$source ;;
      "$copy"/*) original=$source/${script#"$copy"/} ;;
      *) continue ;;
    esac
    cmp -s "$script" "$original" || continue
    exec "$real" -c '
import importlib.machinery, os, sys
source = sys.argv.pop(1)
del sys.argv[0]
path = os.path.realpath(source)
roots = [root for root in map(os.path.realpath, filter(None, sys.path)) if path.startswith(root + os.sep)]
if roots:
    name = os.path.relpath(path, max(roots, key=len)).removesuffix(".py").replace(os.sep, ".")
    __spec__ = importlib.machinery.ModuleSpec(name, None, origin=source)
exec(compile(open(source, "rb").read(), source, "exec"))
' "$original" "$@"
  done <"$log"
fi
exec "$real" "$@"
"""


PROGRAMS = {
    "vastai": vastai,
    "nvidia-smi": nvidia_smi,
    "traceroute": traceroute,
    "ping": ping,
    "iperf3": iperf3,
    "busctl": busctl,
    "systemctl": systemctl,
    "date": date,
    "setsid": setsid,
    "forward": forward,
    "stand_in": checked,
}

if __name__ == "__main__":
    sys.exit(PROGRAMS[Path(sys.argv[0]).name](sys.argv[1:]))
