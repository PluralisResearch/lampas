"""Sends to a kept box against stand-ins: `box send` (DEVBOX-16), a send's tries and the words each failed
try says (RENTAL-24), and an exec whose files never reach the box (DEVBOX-18). The box's ssh and scp run here in a home
folder of its own (`stand_in.py`, the `box_home` fixture), the provider is the stand-in vast CLI of `conftest.py`, and
the files sent are written in each test; one test sends through this machine's own scp. Every expected value is
written by hand.
"""

import hashlib
import json
import socket
import threading
import time
import tracemalloc
from pathlib import Path

import pytest

from pluralis.cli.box import Box
from pluralis.cli.provision import EXIT_FAIL, EXIT_NOT_RENTED, EXIT_PASS
from pluralis.testing import gpu_run

INSTANCE_ID = 58020251
LABEL = "erfan-gpu-dev-1a2b3c4d"
# why: the record the provider shows for a kept box that runs, with a direct ssh port
RUNNING: dict[str, object] = {
    "id": INSTANCE_ID,
    "label": LABEL,
    "actual_status": "running",
    "intended_status": "running",
    "public_ipaddr": "127.0.0.1",
    "ports": {"22/tcp": [{"HostPort": "2222"}]},
}
# why: two inputs of an exec, one in a folder of the run folder, by their paths there
FILES = {"inputs/workload.jsonl": b'{"id": "p0"}\n', "floor.json": b'{"kl_median": 0.0001}\n'}


def kept_folder(folder: Path, cli: str) -> Path:
    """A kept box's run folder, its record as keep writes it and FILES in it."""
    run_dir = folder / "run"
    (run_dir / "inputs").mkdir(parents=True)
    record = {"kind": "kept", "state": "kept", "label": LABEL, "instance": INSTANCE_ID, "vastai": cli}
    (run_dir / "rental.json").write_text(json.dumps(record | {"deadline": int(time.time()) + 3600}), encoding="utf-8")
    (run_dir / "id_ed25519").write_text("the rental's own key\n", encoding="utf-8")
    for name, data in FILES.items():
        (run_dir / name).write_bytes(data)
    return run_dir


def sent(run_dir: Path, *names: str | Path) -> int:
    """The send command's exit status for `names`, each a path inside the run folder or a path as given."""
    files = [str(name if isinstance(name, Path) else run_dir / name) for name in names]
    return gpu_run.main(["send", "--run-dir", str(run_dir), *files])


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-16")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("corrupted", "status", "arrived"),
    [(0, EXIT_PASS, sorted(FILES)), (1, EXIT_FAIL, ["floor.json"])],
    ids=["both-arrive-whole", "the-first-arrives-changed"],
)
def test_send_puts_only_the_files_whose_digest_the_box_proves_in_place(
    tmp_path, stand_in, box_home, corrupted, status, arrived
):
    """send copies each file to the box's sent/ folder under its path in the run folder, the box's sha256sum proves
    it, and only a proven file takes its name, recorded with its digest; a file that arrives with a byte changed stays
    a part and the command exits 1. A send that named a file without its digest would let an exec read a workload
    that isn't the one the operator froze."""
    (box_home / "send-corrupts").write_text(str(corrupted), encoding="utf-8")
    cli = stand_in(tmp_path / "cli", [RUNNING])
    run_dir = kept_folder(tmp_path, str(cli.folder / "vastai"))

    exit_status = sent(run_dir, *FILES)

    on_box = sorted(
        str(path.relative_to(box_home / "sent")) for path in (box_home / "sent").rglob("*") if path.is_file()
    )
    record = json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))
    assert (exit_status, [name for name in on_box if not name.endswith(".part")]) == (status, arrived)
    assert {name: (box_home / "sent" / name).read_bytes() for name in arrived} == {
        name: FILES[name] for name in arrived
    }
    assert sorted((e["name"], e["sha256"]) for e in record["sent"]) == [
        (name, hashlib.sha256(FILES[name]).hexdigest()) for name in arrived
    ]


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-16")
@pytest.mark.usefixtures("no_vast_cli_on_path")
@pytest.mark.parametrize(
    ("label", "name"),
    [
        (LABEL, "outside"),
        (LABEL, "run/id_ed25519"),
        ("erfan-gpu-dev-0badc0de", "run/floor.json"),
    ],
    ids=["a-file-outside-the-run-folder", "the-rentals-own-key", "a-box-another-rental-holds"],
)
def test_send_refuses_before_anything_reaches_the_box(tmp_path, stand_in, box_home, label, name):
    """send refuses a file outside the run folder and the rental's own key, so no other file of this machine, a
    credential least of all, leaves it, and a box whose record carries another rental's label, so another rental's box
    gets nothing; each exits 2 with nothing on the box."""
    cli = stand_in(tmp_path / "cli", [RUNNING | {"label": label}])
    run_dir = kept_folder(tmp_path, str(cli.folder / "vastai"))
    (tmp_path / "outside").write_text("a file of this machine\n", encoding="utf-8")

    exit_status = sent(run_dir, tmp_path / name)

    assert (exit_status, (box_home / "sent").exists()) == (EXIT_NOT_RENTED, False)


# why: what the stand-in's scp says on stderr when the network drops under it, as OpenSSH's client loop does
DROPPED_WORDS = "client_loop: send disconnect: Broken pipe"


@pytest.mark.model
@pytest.mark.assertion("RENTAL-24")
@pytest.mark.parametrize(
    ("drops", "status", "on_box", "failed_tries", "drops_left"),
    [
        pytest.param(2, 0, ["drops", "exec-1.bundle"], 2, "0", id="taken-on-its-third-try"),
        pytest.param(4, 255, ["drops"], 3, "1", id="three-tries-fail-and-no-fourth-is-made"),
    ],
)
def test_a_failed_send_is_asked_again_at_most_three_tries_each_said_with_scps_words(
    box_home, capsys, drops, status, on_box, failed_tries, drops_left
):
    """A send whose network drops is asked again: one that fails twice arrives on its third try, status 0, and one
    that keeps failing gives scp's status after three tries and never makes a fourth, so the fourth drop is still
    waiting. Each failed try is one line holding scp's own words. A send tried once lost one exec in five to this
    laptop's CLAT46 drops, and its stderr went to /dev/null, so nothing said why."""
    (box_home / "drops").write_text(str(drops), encoding="utf-8")
    bundle = box_home.parent / "exec-1.bundle"
    bundle.write_bytes(b"the commit")
    box = Box(host="127.0.0.1", port=2222, run_dir=box_home.parent)

    sent = box.send(bundle, "exec-1.bundle")

    said = capsys.readouterr().out.splitlines()
    assert sent == status
    assert sorted(path.name for path in box_home.iterdir()) == on_box
    assert sum(DROPPED_WORDS in line for line in said) == failed_tries
    assert (box_home / "drops").read_text(encoding="utf-8") == drops_left


# units: seconds. A stop set during a send's first try waits for the box's stalls to show that try waiting on its
# stall, looked for every STALL_LOOK_S, since the stand-in scp, a new Python process, may take longer to start than a
# fixed delay allows on a loaded runner
STALL_LOOK_S = 0.01


def stop_once_left(stop: threading.Event, stalls: Path, left: str) -> None:
    """Set `stop` once the box's `stalls` read `left`, as they do once a try has taken its stall and waits on it; the
    looks end once `stop` is set, here or by the test."""
    while not stop.wait(STALL_LOOK_S):
        if stalls.read_text(encoding="utf-8") == left:
            stop.set()


@pytest.mark.model
@pytest.mark.assertion("RENTAL-24")
@pytest.mark.parametrize(
    ("stalls", "stopped", "ended", "last_says", "within_s"),
    [
        pytest.param(("0.3 30", ""), "never", (124, 2), "timed out after", 1.6, id="a-slow-failure-then-a-hang"),
        pytest.param(("0.3 30", "0.3 30"), "before", (124, 0), "", 0.4, id="a-stop-set-before-it"),
        pytest.param(
            ("3 30", "30"), "during", (124, 1), "its caller's stop", 1.0, id="a-stop-set-during-its-first-try"
        ),
    ],
)
def test_a_sends_tries_end_within_its_one_bound_and_at_its_callers_stop(
    box_home, capsys, stalls, stopped, ended, last_says, within_s
):
    """A send given 1.2 s whose first try fails after 0.3 s and whose second hangs ends with 124 within the bound and a
    little slack, its second try cut at what was left and said as timed out; one whose box's stop is already set makes
    no try, and one whose stop is set once its first try has taken a stall of 3 s ends that try at once, as an
    operator's interrupt ends an scp in flight, and makes no second. A send that gave each try the whole bound would
    end 0.55 s or more past its caller's deadline, and one that looked at the stop only between its tries would hold a
    teardown for the whole of a hung copy. Every line names the box. `stalls` holds the box's stalls before the send
    and those left after it."""
    given, stalls_left = stalls
    (box_home / "send-stalls").write_text(given, encoding="utf-8")
    bundle = box_home.parent / "exec-1.bundle"
    bundle.write_bytes(b"the commit")
    stop = threading.Event()
    setter = threading.Thread(target=stop_once_left, args=(stop, box_home / "send-stalls", stalls_left), daemon=True)
    if stopped == "before":
        stop.set()
    if stopped == "during":
        setter.start()
    box = Box(host="127.0.0.1", port=2222, run_dir=box_home.parent, stop=stop)
    began = time.monotonic()

    sent = box.send(bundle, "exec-1.bundle", timeout_s=1.2)

    took_s = time.monotonic() - began
    stop.set()  # why: ends the setter's looks, which a send that never reached its stall would leave running
    said = capsys.readouterr().out.splitlines()
    assert (sent, len(said)) == ended
    assert all("didn't reach 127.0.0.1:2222" in line for line in said)
    assert last_says in "".join(said[-1:])
    assert (box_home / "send-stalls").read_text(encoding="utf-8") == stalls_left
    assert took_s < within_s


@pytest.mark.model
@pytest.mark.assertion("RENTAL-24")
def test_a_failed_tries_words_are_the_end_of_its_output_with_nothing_a_terminal_acts_on(box_home, capsys):
    """A first try whose output is 16 MiB on one line, then 400 characters ending in a clipboard escape, a bell and a
    clear-screen escape, then ssh's and scp's own words, says the last 300 characters of its last three lines, ending
    in those words, each escape and bell said as `?`, and reads under 1 MiB of that output into memory; its second
    try takes. A cap from the front would drop the cause, and a whole read would hold all 16 MiB."""
    escapes = b"B" * 400 + b"\x1b]52;c;aGk=\x07\x1b[2J\n"
    words = f"{DROPPED_WORDS}\nscp: Connection closed\n".encode()
    (box_home / "send-says").write_bytes(b"A" * 2**24 + b"\n" + escapes + words)
    bundle = box_home.parent / "exec-1.bundle"
    bundle.write_bytes(b"the commit")
    box = Box(host="127.0.0.1", port=2222, run_dir=box_home.parent)
    tracemalloc.start()

    sent = box.send(bundle, "exec-1.bundle")

    peak_bytes = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    said = capsys.readouterr().out.splitlines()
    assert (sent, len(said)) == (0, 1)
    kept = said[0].split("scp exit 1: ", 1)[1].rsplit("); ", 1)[0]
    assert kept.endswith(f"B?]52;c;aGk=??[2J | {DROPPED_WORDS} | scp: Connection closed")
    assert len(kept) == 300
    assert not {"\x1b", "\x07"} & set(said[0])
    assert peak_bytes < 2**20


@pytest.mark.model
@pytest.mark.assertion("RENTAL-24")
@pytest.mark.parametrize(
    ("says", "kept"),
    [
        pytest.param(b"from the box\nfirst\n\nsecond\nthird\n", "first | second | third", id="four-short-lines"),
        pytest.param(b"from long ago\n" + b"\n" * 4096 + b"the cause\n", "the cause", id="a-line-past-the-last-4-kib"),
    ],
)
def test_a_failed_tries_words_are_its_last_three_lines_within_its_outputs_last_4_kib(box_home, capsys, says, kept):
    """A first try whose output ends in four short lines says only the last three, and one whose earlier line sits
    just past its output's last 4 KiB, behind blank lines, says only the line after them; its second try takes. Words
    said from further back would come from past the bounds the line promises."""
    (box_home / "send-says").write_bytes(says)
    bundle = box_home.parent / "exec-1.bundle"
    bundle.write_bytes(b"the commit")
    box = Box(host="127.0.0.1", port=2222, run_dir=box_home.parent)

    sent = box.send(bundle, "exec-1.bundle")

    said = capsys.readouterr().out.splitlines()
    assert (sent, len(said)) == (0, 1)
    assert said[0].split("scp exit 1: ", 1)[1].rsplit("); ", 1)[0] == kept


@pytest.mark.model
@pytest.mark.assertion("RENTAL-24")
@pytest.mark.parametrize(
    ("copy", "tries"),
    [
        pytest.param(lambda box, here: box.send(here / "exec-1.bundle", "exec-1.bundle"), 3, id="a-send"),
        pytest.param(lambda box, here: box.fetch("ring/export", here / "head"), 1, id="a-copy-home"),
    ],
)
def test_a_failed_copy_through_this_machines_scp_says_sshs_own_error(tmp_path, capsys, copy, tries):
    """A send or a copy home through this machine's own scp to a port where nothing listens fails, a send all three
    tries, each try said in a line that holds ssh's own error, the refused connection. With scp's -q, which hides
    ssh's errors, each line of a send said only that the connection closed, and a copy home whose stderr went nowhere
    said nothing, so a box its teardown kept named scp's status alone."""
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
    (tmp_path / "exec-1.bundle").write_bytes(b"the commit")
    box = Box(host="127.0.0.1", port=port, run_dir=tmp_path)

    status = copy(box, tmp_path)

    said = capsys.readouterr().out.splitlines()
    assert (status, sum("Connection refused" in line for line in said)) == (255, tries)


@pytest.mark.model
@pytest.mark.assertion("DEVBOX-18")
@pytest.mark.usefixtures("no_vast_cli_on_path", "repository")
def test_an_exec_whose_files_never_reach_the_box_is_unstarted_and_blocks_no_later_exec(tmp_path, stand_in, box_home):
    """Two execs whose bundles each fail all three tries never start their run lines, so each is recorded unstarted
    with no status, exit 2, and neither command runs; the second is exec 2, never refused for the first. Such an exec
    was recorded pending, so every later exec and the destroy refused until the operator dropped results that never
    existed."""
    (box_home / "drops").write_text("6", encoding="utf-8")
    cli = stand_in(tmp_path / "cli", [RUNNING])
    run_dir = kept_folder(tmp_path, str(cli.folder / "vastai"))
    words = ["exec", "--run-dir", str(run_dir), "--", "sh", "-c", ': > "$HOME/ran"']

    statuses = (gpu_run.main(words), gpu_run.main(words))

    execs = json.loads((run_dir / "rental.json").read_text(encoding="utf-8"))["execs"]
    assert statuses == (EXIT_NOT_RENTED, EXIT_NOT_RENTED)
    assert [(entry["exec"], entry["state"], entry["status"]) for entry in execs] == [
        (1, "unstarted", None),
        (2, "unstarted", None),
    ]
    assert not (box_home / "ran").exists()
