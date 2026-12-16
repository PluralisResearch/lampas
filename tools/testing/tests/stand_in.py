"""The stand-ins for the programs the operator command runs, one program that acts by the name it is run under, so each
test links that name to it. This Mac checks a new program for about 0.4 s the first time it runs and a link to a
program already checked not at all, so one program, written once a session, keeps every test inside its size budget.

`vastai` answers as vast CLI 1.5.1 does at the calls the command makes, over the files beside the name it was run under
(`conftest.py` names them), and writes the words of each call to `calls.jsonl` there. `show instance` answers
`show_s` seconds late for an instance whose record holds it, as a slow API does, and `{"instances": null}` for an id
it doesn't hold, or for any id the API's refusal with the HTTP status a `show-status` file there holds, as 1.5.1 prints
it under --raw; `show instances --limit` prints a page of the listing as the API answers it, or `{}` from the page a
`blank` file there names on, as for an HTTP 200 whose body holds no instances list, and from the page a `cut` file
names on, no next page's token while instances remain, as a listing the API ends early, and a `listing-s` file's
seconds after it read the account, as a slow reply. `create instance` refuses each
offer the `refusals` of `created.json` name with the API's status and message, printed as 1.5.1 prints a refusal under
--raw before it exits 0 (`vastai/cli/main.py`, `_emit_error`), after making the instance when the refusal says `made`,
answers each offer `failed_replies` names with a reply that says it failed, and with `answer_lost` it fails as a read
timeout does, `before` or `after` the instance is made. `show user` and `show invoices --only_charges`, the key's
proofs (`vast.KEY_PROOFS`), are refused with the API's 403 as 1.5.1 prints it, as for a limited key. A call with an
option its command's 1.5.1 help doesn't list, an option's value of a type 1.5.1 doesn't read, or the wrong positionals
is refused as 1.5.1's parser refuses it, with exit 2 (`pluralis.testing.vast_parser`). `ssh` runs its command with bash
in the box's home folder, STAND_IN_BOX_HOME, with `box-tools/` beside this program first on PATH, as root's login shell
does in /root on the box; `scp` copies a file, or a folder with -r, between this machine and a path under that home.
Each first refuses, with ssh's own status 255, the options the real ssh refuses, read with `ssh -G`, which scp hands
its -F, -i, -o and -P to, and scp a flag outside the -q and -r the tools pass.
While `fetch-fails` is in that home, a copy from the box loses its link after the count of bytes the file holds, at
once when it holds none, as the real scp does: the files ahead of the cut, in the order of their paths, arrive whole,
the one in flight holds what arrived, the rest never arrive, and scp says `Connection closed` and gives ssh's own
status 255; a copy within the count arrives whole.
While `fetch-paced` is in that home, a folder copied from the box arrives PACE_BYTES at a time, PACE_S apart, as over a
slow link, and while `fetch-stalls` is there it stops after its first PACE_BYTES, hangs for HANG_S and fails, as a copy
whose link stopped moving. While `drops` in that home holds a count above 0, the network drops: each ssh or scp call it
meets fails with ssh's own status 255, a call already running is hung up with its processes, as sshd hangs up a
session, and each drop lowers the count by one. ssh first writes `banner` in that home, when there is one, to stderr,
as vast's sshd writes its welcome on every call. On the box, `rustup` installs nothing, `gpu-setup` records the commit
it ran at in `set-up-at` in the home folder and its words in `set-up-with`, `date` is the box's clock, which a test can
set apart from this machine's, and `flock`, `timeout` and `setsid` do what util-linux's and coreutils' do at the calls
the box's scripts, the detached start and the deadline guard make, for a host without them, as macOS is. `mkdir`, which
a test puts first on PATH itself, holds the box's script where it makes a folder the test names or fails to make it,
and otherwise runs the system's mkdir. `apt-get`, in the deadline guard's own tools folder, is the box's package
manager, so the guard's tests never reach this machine's.
"""

import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from pluralis.testing.vast_parser import refusal as vast_refusal

# why: the provider's record fields the stand-in keeps for its faults, which `vastai` never prints
FAULTS = ("lag", "show_fails", "show_s", "destroy_fails", "destroy_stops", "attach_refused")
# units: seconds. A held ssh or mkdir looks for its release HOLD_POLL_S apart, for HOLD_POLLS looks at most; a hung
# apt-get sleeps HANG_S, longer than any test waits
HOLD_POLL_S = 0.01
HOLD_POLLS = 1000
HANG_S = 30.0
# units: bytes and seconds. A paced copy from the box writes PACE_BYTES at a time, each flushed, PACE_S apart
PACE_BYTES = 1024
PACE_S = 0.04
# why: the status ssh and scp give for a failure of their own
SSH_FAILED = 255
# why: what vast CLI 1.5.1 prints under --raw, to stderr with exit 0, for the API's 403, its answer to the key's two
# proofs from a key with neither user_read nor billing_read
KEY_REFUSED = {"error": True, "status_code": 403, "msg": "permission denied"}
# why: what vast CLI 1.5.1 prints when requests gives up waiting for the API's answer
TIMED_OUT = "requests.exceptions.ReadTimeout: HTTPSConnectionPool(host='console.vast.ai', port=443): Read timed out."
# why: the system's OpenSSH client, at this path on macOS and on Ubuntu; the flags scp takes of the ones the tools
# pass, and the options it hands to ssh as ssh's own, its -P as ssh's -p
REAL_SSH = "/usr/bin/ssh"
SCP_FLAGS = frozenset({"-q", "-r"})
SCP_TO_SSH = {"-F": "-F", "-i": "-i", "-o": "-o", "-P": "-p"}


def ssh_refusal(options: list[str]) -> str | None:
    """What the real ssh says when it refuses these options and the destination after them, read with `ssh -G`, which
    parses its command line and prints the configuration it makes without connecting, over no configuration file;
    None when it takes them."""
    done = subprocess.run([REAL_SSH, "-G", "-F", os.devnull, *options], capture_output=True, text=True, check=False)
    return None if done.returncode == 0 else done.stderr.strip()


def scp_refusal(options: list[str]) -> str | None:
    """What scp says of its options: a flag outside the ones the tools pass refused as scp refuses one it lacks, and
    the options it hands to ssh as ssh says of them (`ssh_refusal`); None when both take them."""
    handed: list[str] = []
    words = list(options)
    while words:
        option = words.pop(0)
        if option in SCP_TO_SSH and words:
            handed += [SCP_TO_SSH[option], words.pop(0)]
        elif option not in SCP_FLAGS:
            return f"scp: illegal option -- {option.lstrip('-')}"
    return ssh_refusal([*handed, "box"])


def vastai(words: list[str]) -> int:
    """vast CLI 1.5.1: the call written to `calls.jsonl`, then refused as 1.5.1's parser refuses it (`vast_refusal`)
    or answered (`answered`)."""
    here = Path(sys.argv[0]).parent
    said = [word for word in words if word != "--raw"]
    with (here / "calls.jsonl").open("a") as calls:
        calls.write(json.dumps(said) + "\n")
    if (refused := vast_refusal(words)) is not None:
        print(f"vastai: error: {refused}", file=sys.stderr)
        return 2
    return answered(here, said)


def answered(here: Path, words: list[str]) -> int:
    """vast CLI 1.5.1's answer at search offers, create instance, show instance, show instances, attach ssh, which
    prints the API's reply as a Python literal and writes the instance and the key to `attached`, the key's two proofs,
    which a limited key is refused, and destroy instance."""
    state = here / "instances.json"
    instances = json.loads(state.read_text())
    match words:
        case ["search", "offers", query, *_]:
            print(json.dumps(searched(here, query)))
        case ["create", "instance", offer, *options]:
            return create(here, offer, options[options.index("--label") + 1])
        case ["show", "instance", _] if (here / "show-status").is_file():
            status = int((here / "show-status").read_text())
            print(json.dumps({"error": True, "status_code": status, "msg": "the API refused it"}), file=sys.stderr)
        case ["show", "instance", number]:
            row: dict[str, Any] = next((row for row in instances if row["id"] == int(number)), {"instances": None})
            if row.get("show_fails"):
                return fail("the provider's API is unavailable")
            time.sleep(row.get("show_s", 0.0))
            print(json.dumps({key: value for key, value in row.items() if key not in FAULTS}))
        case ["show", "instances", "--limit", limit, *after]:
            return listing_page(here, instances, int(limit), int(after[1]) if after else 1)
        case ["attach", "ssh", number, key]:
            row = next(row for row in instances if row["id"] == int(number))
            with (here / "attached").open("a") as attached:
                attached.write(f"{number} {key}\n")
            print({"success": not row.get("attach_refused"), "msg": "SSH key attached successfully"})
        case ["show", "user"] | ["show", "invoices", "--only_charges"]:
            print(json.dumps(KEY_REFUSED), file=sys.stderr)
        case ["destroy", "instance", number, "-y"]:
            row = next(row for row in instances if row["id"] == int(number))
            if row.get("destroy_stops"):
                # why: an operator's stop that lands while the command destroys the box, sent to the command itself
                os.kill(os.getppid(), signal.SIGTERM)
            if row.get("destroy_fails"):
                row["destroy_fails"] -= 1
                state.write_text(json.dumps(instances))
                return fail("the provider's API is unavailable")
            state.write_text(json.dumps([row for row in instances if row["id"] != int(number)]))
        case other:
            return fail(f"the stand-in has no answer for {other}")
    return 0


def searched(here: Path, query: str) -> list[dict[str, Any]]:
    """`search offers QUERY`: the offers in `offers.json` on a machine the query's `machine_id notin [..]` doesn't
    name, as vast leaves them out."""
    offers: list[dict[str, Any]] = json.loads((here / "offers.json").read_text())
    left_out = re.search(r"machine_id notin \[([0-9,]*)\]", query)
    named = set(left_out.group(1).split(",")) if left_out else set[str]()
    return [offer for offer in offers if str(offer.get("machine_id")) not in named]


def listing_page(here: Path, instances: list[dict[str, Any]], size: int, page: int) -> int:
    """`show instances --limit SIZE`, page `page` of the listing as vast's API answers it, its instances by id with
    the next page's token and the count of all, a record whose `lag` is above 0 hidden from it, each such count one
    lower once its last page is read; `{}` from the page `blank` names on, as 1.5.1 prints a page the API answers with
    an HTTP 200 whose body holds no instances list, and no next page's token from the page `cut` names on. While
    `listing-s` holds a number of seconds, the page answers that long after it read `instances`, `listing-read` marked
    once it has, as a slow reply holds the account as it was when the API read it."""
    if (slow := here / "listing-s").is_file():
        (here / "listing-read").touch()
        time.sleep(float(slow.read_text()))
    shown = [
        {key: value for key, value in row.items() if key not in FAULTS} for row in instances if not row.get("lag")
    ]
    shown.sort(key=lambda row: row["id"])
    more = len(shown) > page * size
    blank, cut = here / "blank", here / "cut"
    if blank.is_file() and page >= int(blank.read_text()):
        print("{}")
    else:
        ended = cut.is_file() and page >= int(cut.read_text())
        rows, token = shown[(page - 1) * size : page * size], str(page + 1) if more and not ended else None
        print(json.dumps({"success": True, "instances": rows, "next_token": token, "total_instances": len(shown)}))
    # why: only a count to lower is written back, so a late page never writes the account as it read it over a box a
    # create made meanwhile
    if not more and any(row.get("lag") for row in instances):
        lagged = [row | {"lag": max(row.get("lag", 0) - 1, 0)} for row in instances]
        (here / "instances.json").write_text(json.dumps(lagged))
    return 0


def create(here: Path, offer: str, label: str) -> int:
    """`create instance` of `offer` under `label`: answered with a reply that says it failed, with the message
    `failed_replies` in `created.json` gives the offer; refused with the status and message `refusals` gives it,
    printed as 1.5.1 prints a refusal under --raw before it exits 0, the instance made first when its third word is
    `made`; failed as a read timeout, before or after the instance is made as `answer_lost` says; otherwise the record
    in `created.json` added under the label and the new contract printed."""
    created = json.loads((here / "created.json").read_text())
    refusal, failed = created.pop("refusals", {}).get(offer), created.pop("failed_replies", {}).get(offer)
    lost = created.pop("answer_lost", None)
    if failed is not None:
        print(json.dumps({"success": False, "msg": failed}))
        return 0
    row = created | {"label": label}
    if lost != "before" and (refusal is None or refusal[2:] == ["made"]):
        state = here / "instances.json"
        state.write_text(json.dumps([*json.loads(state.read_text()), row]))
    if refusal is not None:
        print(json.dumps({"error": True, "status_code": refusal[0], "msg": refusal[1]}), file=sys.stderr)
        return 0
    if lost is not None:
        return fail(TIMED_OUT)
    print(json.dumps({"success": True, "new_contract": row["id"]}))
    return 0


def ssh(words: list[str]) -> int:
    """The box's command, the last word, run by bash in the box's home folder, held first while `hold` in that home
    names a word of it, and for at most the seconds `hold-s` there gives when there is one, as a box slow to answer
    is, with `held` written so a test knows; options the real ssh refuses end it as ssh ends."""
    if (refused := ssh_refusal(words[:-1])) is not None:
        print(refused, file=sys.stderr)
        return SSH_FAILED
    home = os.environ["STAND_IN_BOX_HOME"]
    if counted_down(Path(home) / "drops"):
        return dropped()
    if (Path(home) / "banner").is_file():
        print((Path(home) / "banner").read_text(), end="", file=sys.stderr, flush=True)
    hold = Path(home) / "hold"
    if hold.is_file() and hold.read_text().strip() in words[-1]:
        (Path(home) / "held").touch()
        timed = Path(home) / "hold-s"
        for _ in range(round(float(timed.read_text()) / HOLD_POLL_S) if timed.is_file() else HOLD_POLLS):
            if not hold.exists():
                break
            time.sleep(HOLD_POLL_S)
    tools = Path(sys.argv[0]).resolve().with_name("box-tools")
    # why: the box's GNU tar packs no AppleDouble `._` entries, which macOS's tar adds unless COPYFILE_DISABLE is set
    env = {
        **os.environ,
        "HOME": home,
        "PATH": os.pathsep.join((str(tools), os.environ["PATH"])),
        "COPYFILE_DISABLE": "1",
    }
    child = subprocess.Popen(["bash", "-c", words[-1]], cwd=home, env=env, process_group=0)
    while child.poll() is None:
        if counted_down(Path(home) / "drops"):
            os.killpg(child.pid, signal.SIGHUP)
            child.wait()
            return dropped()
        time.sleep(HOLD_POLL_S)
    return child.returncode


def dropped() -> int:
    """What ssh and scp say and give when the network drops under them."""
    print("client_loop: send disconnect: Broken pipe", file=sys.stderr)
    return SSH_FAILED


def scp(words: list[str]) -> int:
    """The copy `copied` makes, once scp and the ssh it hands its options to take them; otherwise their refusal, with
    ssh's own status."""
    if (refused := scp_refusal(words[:-2])) is not None:
        print(refused, file=sys.stderr)
        return SSH_FAILED
    return copied(words)


def copied(words: list[str]) -> int:
    """A copy from the second to last word to the last, either of them `root@HOST:PATH` under the box's home; a copy
    from the box loses its link while `fetch-fails` is in that home (`cut_short`), and one from or to it arrives with
    its first byte flipped while `fetch-corrupts` or `send-corrupts` counts down there; a folder from the box arrives a
    piece at a time while `fetch-paced` is there and stops after its first piece while `fetch-stalls` is; a copy to the
    box takes the first of the seconds `send-stalls` lists there, waits that long and fails, as one whose link stopped
    moving, and fails with the bytes of `send-says` on stderr while that file is there."""
    home = Path(os.environ["STAND_IN_BOX_HOME"])
    if (failed := faulted(home, words)) is not None:
        return failed
    cut = home / "fetch-fails"
    after = cut.read_text().strip() if ":" in words[-2] and cut.is_file() else None
    if after == "":
        return lost()
    source, target = (on_this_machine(word) for word in words[-2:])
    if not source.exists() or (source.is_dir() and "-r" not in words):
        why = "not a regular file" if source.exists() else "No such file or directory"
        return fail(f"scp: {words[-2]}: {why}")
    target = target / source.name if target.is_dir() else target
    if after is not None:
        return cut_short(source, target, int(after))
    stalls = (home / "fetch-stalls").exists()
    if source.is_dir() and ":" in words[-2] and (stalls or (home / "fetch-paced").exists()):
        return paced(source, target, stalls=stalls)
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copy2(source, target)
    corrupts = home / ("fetch-corrupts" if ":" in words[-2] else "send-corrupts")
    if target.is_file() and counted_down(corrupts):
        data = target.read_bytes()
        target.write_bytes(bytes([data[0] ^ 0xFF]) + data[1:] if data else data)
    return 0


def lost() -> int:
    """What the real scp under -q says and gives when its link is lost, its ssh's own reason hidden by -q."""
    print("scp: Connection closed", file=sys.stderr)
    return SSH_FAILED


def cut_short(source: Path, target: Path, after: int) -> int:
    """Copy the file or folder `source` to `target` over a link lost once `after` bytes of the copy have arrived:
    the files in the order of their paths, each folder made as the copy reaches it, the file in flight holding what
    arrived, and the files after it never arriving, then scp's status for the lost link; a copy within `after`
    arrives whole and gives 0."""
    paths = [source] if source.is_file() else [source, *sorted(source.rglob("*"))]
    for path in paths:
        into = target / path.relative_to(source) if source.is_dir() else target
        if path.is_dir():
            into.mkdir(exist_ok=True)
            continue
        data = path.read_bytes()
        into.write_bytes(data[:after])
        if len(data) > after:
            return lost()
        after -= len(data)
    return 0


def paced(source: Path, target: Path, *, stalls: bool) -> int:
    """Copy the folder `source` to `target` a file at a time, PACE_BYTES at a time, PACE_S apart, each piece flushed
    so its size shows here at once, and give scp's status; a copy that `stalls` hangs for HANG_S after its first piece
    and then fails, as one over a link that stopped moving."""
    target.mkdir()
    for path in sorted(source.iterdir()):
        with path.open("rb") as read, (target / path.name).open("wb") as write:
            while piece := read.read(PACE_BYTES):
                write.write(piece)
                write.flush()
                if stalls:
                    time.sleep(HANG_S)
                    return fail(f"scp: {path.name}: Connection timed out")
                time.sleep(PACE_S)
    return 0


def sha256sum(words: list[str]) -> int:
    """coreutils' sha256sum at the calls the box makes, the log proof's `sha256sum < FILE` and the exec script's
    `sha256sum FILE...`: each digest beside its file's name, or `-` for stdin."""
    for name in words or ["-"]:
        data = sys.stdin.buffer.read() if name == "-" else Path(name).read_bytes()
        print(f"{hashlib.sha256(data).hexdigest()}  {name}")
    return 0


def setsid(words: list[str]) -> int:
    """util-linux's setsid at the detached start's call, `setsid -f COMMAND...`: the command runs in a session of its
    own, in the background, its pid written to `setsid.pids` in the box's home, and this returns at once."""
    child = subprocess.Popen(words[1:] if words[:1] == ["-f"] else words, start_new_session=True)
    with (Path(os.environ["STAND_IN_BOX_HOME"]) / "setsid.pids").open("a") as pids:
        pids.write(f"{child.pid}\n")
    return 0


def on_this_machine(word: str) -> Path:
    """Where an scp operand is here: a remote path lands under the box's home folder, which is all the box holds."""
    host, colon, path = word.partition(":")
    if not colon or "@" not in host:
        return Path(word)
    if path.startswith("/"):
        sys.exit(f"scp: {path}: the stand-in box holds only paths under its home")
    return Path(os.environ["STAND_IN_BOX_HOME"]) / path


def flock(words: list[str]) -> int:
    """`flock -n -E CODE FILE COMMAND...`: CODE while another process holds FILE, else COMMAND's status."""
    no_wait, conflict, code, path, *command = words
    if (no_wait, conflict) != ("-n", "-E"):
        return fail(f"the stand-in flock takes -n -E CODE FILE COMMAND..., not {words}")
    with Path(path).open("a") as held:
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return int(code)
        return status_of(subprocess.run(command, pass_fds=(held.fileno(),), check=False).returncode)


def timeout(words: list[str]) -> int:
    """`timeout [-s KILL] [-k GRACE] DURATION COMMAND...` runs COMMAND in a process group of its own with every
    descriptor it was given, the box's lock among them, and gives its status. Once DURATION passes it sends the group
    TERM, or KILL with -s KILL, which ends this process too, then KILL GRACE later when -k gives one and COMMAND still
    runs, and gives 124, as coreutils' timeout does, which takes a DURATION of 0 for no limit."""
    options: dict[str, str] = {}
    while words[0] in ("-s", "-k"):
        options[words[0]], words = words[1], words[2:]
    duration, *command = words
    grace = float(options["-k"]) if "-k" in options else None
    os.setpgid(0, 0)
    child = subprocess.Popen(command, close_fds=False)
    try:
        return status_of(child.wait(timeout=float(duration) or None))
    except subprocess.TimeoutExpired:
        if options.get("-s") == "KILL":
            os.killpg(0, signal.SIGKILL)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        os.killpg(0, signal.SIGTERM)
    try:
        child.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        os.killpg(0, signal.SIGKILL)
    return 124


def gpu_setup(words: list[str]) -> int:
    """The shipped commit's tools/gpu-setup, which records the commit the box was set up at and the words it took."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
    (Path(os.environ["HOME"]) / "set-up-at").write_text(head)
    (Path(os.environ["HOME"]) / "set-up-with").write_text(" ".join(words))
    return 0


def status_of(code: int) -> int:
    """A child's exit status as a shell reports it, 128 and the signal for a child a signal ended."""
    return 128 - code if code < 0 else code


def fail(message: str) -> int:
    """Report `message` and give the failed call's status."""
    print(message, file=sys.stderr)
    return 1


def rustup(_: list[str]) -> int:
    """rustup on the box, which has every toolchain a commit names."""
    return 0


def mkdir(words: list[str]) -> int:
    """The box's mkdir. While the folder it makes is missing, it fails when `fail-mkdir` in the box's home names that
    folder, as on a full disk, and is held first while `hold-mkdir` names it, with `held-mkdir` written so a test
    knows; then the system's mkdir makes it."""
    home = Path(os.environ["HOME"])
    marks = (home / "fail-mkdir", home / "hold-mkdir")
    named = {mark.name: mark.read_text().strip() for mark in marks if mark.is_file()}
    missing = {Path(word).name for word in words if not (home / Path(word).name).exists()}
    if named.get("fail-mkdir") in missing:
        return fail(f"mkdir: {named['fail-mkdir']}: No space left on device")
    if named.get("hold-mkdir") in missing:
        (home / "held-mkdir").touch()
        for _ in range(HOLD_POLLS):
            if not (home / "hold-mkdir").exists():
                break
            time.sleep(HOLD_POLL_S)
    return subprocess.run(["/bin/mkdir", *words], check=False).returncode


def apt_get(words: list[str]) -> int:
    """The box's apt-get, in the guard's tools folder, the folder of the name it was run under. It writes each call's
    time on the monotonic clock and its words to `apt-calls` there. `install` hangs for HANG_S, ignoring TERM, as a
    stuck apt-get can, while `apt-hangs` there holds a count above 0, writing its pid to `apt-hung`; it fails, as with
    a mirror it cannot reach, while `apt-fails` there does; each such call lowers its count by one. Otherwise it links
    each program `apt-installs` names into that folder."""
    here = Path(sys.argv[0]).parent
    with (here / "apt-calls").open("a") as calls:
        calls.write(f"{time.monotonic():.6f} {' '.join(words)}\n")
    if words[:1] != ["install"]:
        return 0
    if counted_down(here / "apt-hangs"):
        (here / "apt-hung").write_text(str(os.getpid()))
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        time.sleep(HANG_S)
    if counted_down(here / "apt-fails"):
        return fail("E: Unable to fetch some archives, maybe run apt-get update")
    for program in (here / "apt-installs").read_text().split():
        (here / Path(program).name).symlink_to(program)
    return 0


def faulted(home: Path, words: list[str]) -> int | None:
    """The status of an scp call the network fails before it copies anything: a drop while `drops` counts down, a
    copy to the box that writes the bytes of `send-says` to stderr, as the box's side and ssh may, removes that file
    and fails, or one that takes the first of the seconds `send-stalls` lists, waits that long and fails; None
    otherwise."""
    if counted_down(home / "drops"):
        return dropped()
    if ":" in words[-1] and (says := home / "send-says").is_file():
        sys.stderr.buffer.write(says.read_bytes())
        says.unlink()
        return 1
    if ":" in words[-1] and (stall_s := popped(home / "send-stalls")) is not None:
        time.sleep(stall_s)
        return fail(f"scp: {words[-1]}: Connection timed out")
    return None


def popped(path: Path) -> float | None:
    """The first of the seconds listed in `path`, which it then removes from the list; None for no file or an empty
    list."""
    listed = path.read_text().split() if path.is_file() else []
    if not listed:
        return None
    path.write_text(" ".join(listed[1:]))
    return float(listed[0])


def counted_down(path: Path) -> bool:
    """Whether the count in `path` was above 0, which it then lowers by one; no file counts as 0."""
    left = int(path.read_text()) if path.is_file() else 0
    if left > 0:
        path.write_text(str(left - 1))
    return left > 0


def date(words: list[str]) -> int:
    """`date +%s.%N`, the box's clock in seconds since the epoch: the time in `clock-at` in the box's home when that
    file is there, and this machine's otherwise. While `clock-fails` is in that home it prints nothing and fails, as
    a date that cannot read the clock does."""
    if words != ["+%s.%N"]:
        return fail(f"the stand-in date takes +%s.%N, not {words}")
    home = Path(os.environ["HOME"])
    if (home / "clock-fails").exists():
        return fail("date: cannot read the clock")
    print((home / "clock-at").read_text().strip() if (home / "clock-at").is_file() else f"{time.time():.9f}")
    return 0


# why: each program by the name it is run under
PROGRAMS = {
    "vastai": vastai,
    "ssh": ssh,
    "scp": scp,
    "flock": flock,
    "timeout": timeout,
    "rustup": rustup,
    "mkdir": mkdir,
    "date": date,
    "apt-get": apt_get,
    "setsid": setsid,
    "sha256sum": sha256sum,
}


def main() -> int:
    """Act as the program whose name this was run under."""
    name = Path(sys.argv[0]).name
    if name == "gpu-setup":
        return gpu_setup(sys.argv[1:])
    if name not in PROGRAMS:
        return fail(f"the stand-in has no program named {name}")
    return PROGRAMS[name](sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
