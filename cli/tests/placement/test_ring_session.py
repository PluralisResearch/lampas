"""A session on a placement's ring (SESSION-1 to SESSION-11): placement's fake boxes and stand-in vast CLI
(`conftest.py`, `stand_in.py`), the box setup and each part's script given as short scripts, so no box installs or
serves anything. The gates, the sends, the detached start and poll, the copy home and the teardown are the session's,
the launcher's and placement's own code.
"""

import hashlib
import io
import json
import re
import shlex
import shutil
import tarfile
from functools import partial
from pathlib import Path

import msgspec
import pytest
from msgspec import structs

from pluralis.cli import part_pull, ring_part, ring_run, ring_session
from pluralis.cli.detached import started
from pluralis.cli.ring_args import parse_session_arguments
from pluralis.cli.ring_part import Part, PartState, Session
from pluralis.cli.ring_session import Setup
from pluralis.cli.ring_setup import OUT

NAMES = ("b1", "b2", "b3")
# why: the stand-in provider's listing of the ring's three boxes beside another owner's
EVERY_BOX = [5555, 7001, 7002, 7003]
SETUP = Setup(script="mkdir -p ring/mailbox ring/out", stages={}, session=Session(draft_length=3, commit="c0ffee"))
# why: a pull each tenth of a second, so a part's minute pulls run within a test's budget
TENTHS = part_pull.Pulling(every_s=0.1)
# why: a paired plan as `python -m pluralis.cli.blocks` writes one, two blocks of one prompt under arms k3 and k0
PAIRED_PLAN = {
    "arms": [{"name": "k3", "draft_length": 3}, {"name": "k0", "draft_length": 0}],
    "control": "k3",
    "blocks": [["r1"], ["r2"]],
    "orders": [["k3", "k0"], ["k0", "k3"]],
    "why": "the K = 0 arm beside the session's K",
}


def gates(place_dir: Path) -> int:
    """How many gate records the placement holds."""
    return len(list((place_dir / "gates").glob("*.json")))


@pytest.fixture
def session(fake_net, tmp_path):
    """The three fake boxes' placement set up for a session in `tmp_path/session` from a stand-in bundle, and a
    one-line workload."""
    net = fake_net(list(NAMES))
    place_dir = net.placed(tmp_path / "vast").resolve()
    run_dir = (tmp_path / "session").resolve()
    run_dir.mkdir()
    (run_dir / "commit.bundle").write_bytes(b"bundle")
    placed = ring_run.placed_ring(place_dir)
    assert ring_session.session_set_up(placed, run_dir, SETUP, vastai="vastai", pause_s=0.0, connects=1) == 0
    workload = tmp_path / "workload.jsonl"
    workload.write_text('{"id": "r1"}\n', encoding="utf-8")
    return net, place_dir, run_dir, workload


def part(name: str, script: str, workload: Path) -> Part:
    """A part `name` whose tail script is `script`."""
    return Part(name=name, script=script, inputs={"workload.jsonl": workload})


@pytest.mark.model
@pytest.mark.assertion("SESSION-1")
def test_a_part_that_fails_leaves_every_box_up_after_a_gate_of_its_own(session, tmp_path):
    """A part whose script exits 1, on a session set up: exit 1, one gate record more than the setup left, and every
    box still listed. A session that tore the ring down at a failed part would lose the ring that showed it, and one
    that skipped a part's gate would label its rates by hops measured hours before."""
    net, place_dir, run_dir, workload = session
    before = gates(place_dir)

    status = ring_session.ran(place_dir, run_dir, part("x1", "exit 1\n", workload), vastai=None, connects=1)

    assert (status, gates(place_dir) - before, net.listed(tmp_path / "vast")) == (1, 1, EVERY_BOX)


@pytest.mark.model
@pytest.mark.assertion("SESSION-1")
def test_an_ended_parts_records_come_home_proven_and_its_large_files_stay_named(session):
    """A part that writes a 5-byte result and a 200-byte file under a 100-byte copy cap: exit 0, the result in an
    archive whose SHA-256 its manifest proves, and the large file named as left on the box. A session that waited for
    the teardown to copy records would lose every part's at a stop; one that copied every file would carry a cell's
    53 GB of rows home."""
    _, place_dir, run_dir, workload = session
    script = f"mkdir -p {OUT}/e2e/main && echo done > {OUT}/e2e/main/result.json && "
    script += f"head -c 200 /dev/zero > {OUT}/e2e/main/payloads.bin\n"

    status = ring_session.ran(
        place_dir, run_dir, part("e2e", script, workload), vastai=None, connects=1, copy_bytes=100
    )
    records = run_dir / "parts" / "e2e" / "records"
    with tarfile.open(records / "records.tar.gz") as archive:
        result = archive.extractfile("e2e/main/result.json")
        text = result.read() if result else b""

    assert (status, text) == (0, b"done\n")
    assert (records / "left-on-box.txt").read_text(encoding="utf-8") == "200 main/payloads.bin\n"


@pytest.mark.model
@pytest.mark.assertion("SESSION-9")
def test_records_a_running_part_writes_come_home_before_it_ends(session):
    """A part that writes a request line, waits for that line to reach its folder here, then appends a second and
    ends: exit 0, so the line came home while the part ran, the part's records-so-far holding the line, and the end's
    archive both lines. A session that brought records home only at a part's end would lose every line on a tail lost
    mid-part, and this part would wait out its bound and exit 7."""
    _, place_dir, run_dir, workload = session
    so_far = run_dir / "parts" / "m1" / part_pull.SO_FAR / "main" / "requests.jsonl"
    here = shlex.quote(str(so_far))
    script = f"mkdir -p {OUT}/m1/main && echo first > {OUT}/m1/main/requests.jsonl\n"
    script += f"for i in $(seq 400); do test -f {here} && break; sleep 0.05; done\n"
    script += f"test -f {here} || exit 7\necho second >> {OUT}/m1/main/requests.jsonl\n"

    status = ring_session.ran(
        place_dir, run_dir, part("m1", script, workload), vastai=None, connects=1, pulling=TENTHS
    )
    with tarfile.open(run_dir / "parts" / "m1" / "records" / "records.tar.gz") as archive:
        ended = archive.extractfile("m1/main/requests.jsonl")
        text = ended.read() if ended else b""

    assert (status, text) == (0, b"first\nsecond\n")
    assert so_far.read_bytes() in {b"first\n", b"first\nsecond\n"}


@pytest.mark.model
@pytest.mark.assertion("SESSION-9")
def test_a_minute_pull_that_fails_once_brings_the_records_home_at_the_next_tick(session, capsys):
    """A part whose tail loses one copy off it while its request line waits there, then waits for that line to reach
    its folder here: exit 0, the line home byte for byte, and two lines naming the part's records, the failed pull and
    the pull that came home after it. A pull that gave up after a failure would leave every later record on the tail,
    and this part would exit 7; one that said nothing would hide that records stopped coming home."""
    _, place_dir, run_dir, workload = session
    so_far = run_dir / "parts" / "m2" / part_pull.SO_FAR / "main" / "requests.jsonl"
    line, here = '{"id": "r1", "output_tokens": 7}', shlex.quote(str(so_far))
    script = (
        f"echo 1 > fetch-fails && mkdir -p {OUT}/m2/main && echo {shlex.quote(line)} > {OUT}/m2/main/requests.jsonl\n"
    )
    script += f"for i in $(seq 400); do test -f {here} && break; sleep 0.05; done\ntest -f {here} || exit 7\n"
    capsys.readouterr()

    status = ring_session.ran(
        place_dir, run_dir, part("m2", script, workload), vastai=None, connects=1, pulling=TENTHS
    )
    said = [text for text in capsys.readouterr().out.splitlines() if "m2's records" in text]

    assert (status, so_far.read_text(encoding="utf-8"), len(said)) == (0, line + "\n", 2)


@pytest.mark.model
@pytest.mark.assertion("SESSION-9")
def test_a_minute_pull_copies_only_the_files_that_changed_since_the_last_one(session, tmp_path):
    """Two files of a part's records on the tail, both pulled home, then a line appended to one: the next pull's pack
    holds that file alone, and the copy here holds both its lines. A pull that ignored the stamps of the last pull
    would carry every file of the part each minute, its bytes growing with the part."""
    _, place_dir, run_dir, _ = session
    placed = ring_run.placed_ring(place_dir)
    tail, folder = placed.boxes["tail"].box, run_dir / "parts" / "m4"
    folder.mkdir(parents=True)
    records, listing = f"{OUT}/m4/main", tmp_path / "listing.txt"
    pull = partial(part_pull.pulled, tail, placed.deadline, folder, "m4", copy_bytes=1024, pulling=TENTHS)
    written = f"mkdir -p {records} && echo r1 > {records}/requests.jsonl && echo 7 > {records}/result.json"
    assert (tail.ssh(written, timeout_s=5.0), pull()) == (0, None)
    assert tail.ssh(f"echo r2 >> {records}/requests.jsonl", timeout_s=5.0) == 0

    second = pull()
    assert tail.ssh(f"tar -tzf {part_pull.PULLS}/m4/records.tar.gz", timeout_s=5.0, log=listing) == 0
    home = (folder / part_pull.SO_FAR / "main" / "requests.jsonl").read_text(encoding="utf-8")

    assert (second, listing.read_text(encoding="utf-8").split(), home) == (None, ["main/requests.jsonl"], "r1\nr2\n")


@pytest.mark.model
@pytest.mark.assertion("SESSION-9")
def test_a_minute_pull_whose_copy_cannot_be_read_says_why_and_the_next_comes_home(session):
    """A pull whose copy arrives with a byte that isn't UTF-8 in its manifest gives a reason back with nothing merged,
    and the next pull, its copy whole, brings the records home. A pull that raised instead would end the minute pulls
    unsaid, and every later record would stay on the tail until the part's end."""
    _, place_dir, run_dir, _ = session
    placed = ring_run.placed_ring(place_dir)
    tail, folder = placed.boxes["tail"].box, run_dir / "parts" / "m6"
    folder.mkdir(parents=True)
    pull = partial(part_pull.pulled, tail, placed.deadline, folder, "m6", copy_bytes=1024, pulling=TENTHS)
    written = f"mkdir -p {OUT}/m6/main && echo r1 > {OUT}/m6/main/requests.jsonl && touch fetch-garbled"
    assert tail.ssh(written, timeout_s=5.0) == 0

    garbled = pull()
    unmerged = not (folder / part_pull.SO_FAR).exists()
    assert tail.ssh("rm fetch-garbled", timeout_s=5.0) == 0
    whole = pull()
    home = (folder / part_pull.SO_FAR / "main" / "requests.jsonl").read_text(encoding="utf-8")

    assert (garbled is None, unmerged, whole, home) == (False, True, None, "r1\n")


@pytest.mark.unit
@pytest.mark.assertion("SESSION-9")
@pytest.mark.parametrize(
    ("name", "kind", "size", "room"),
    [
        ("main/requests.jsonl", tarfile.SYMTYPE, 0, 6),
        ("main/payloads.bin", tarfile.REGTYPE, 9, 16),
        ("../escaped.jsonl", tarfile.REGTYPE, 4, 6),
        ("main/requests.jsonl", tarfile.REGTYPE, 7, 6),
    ],
    ids=["a-link", "a-file-past-the-cap", "a-name-leaving-the-folder", "files-past-the-room"],
)
def test_a_pull_whose_archive_breaks_its_bounds_is_refused_before_anything_is_unpacked(
    tmp_path, name, kind, size, room
):
    """A proven pull whose archive holds a link to /etc/passwd, 9 bytes against the 8-byte cap with room for them, a
    name climbing out of its folder, or 7 bytes against a 6-byte room: a reason comes back, and nothing is unpacked
    beside the pull or into the part's records-so-far. The tail decides an archive's names and sizes, so a merge that
    unpacked it could write outside the run folder or past the bounds onto this machine's disk."""
    copy, folder = tmp_path / "pull", tmp_path / "parts" / "m5"
    copy.mkdir()
    folder.mkdir(parents=True)
    (copy / part_pull.STAMPS).write_text("{}", encoding="utf-8")
    member = tarfile.TarInfo(name)
    member.type, member.size, member.linkname = kind, size, "/etc/passwd"
    with tarfile.open(copy / "records.tar.gz", "w:gz") as archive:
        archive.addfile(member, io.BytesIO(bytes(size)))

    why = part_pull.merged(copy, folder, copy_bytes=8, room_bytes=room)

    assert (why is None, sorted(path.name for path in tmp_path.rglob("*"))) == (
        False,
        ["m5", "parts", "pull", "records.tar.gz", "stamps.json"],
    )


@pytest.mark.unit
@pytest.mark.assertion("SESSION-9")
def test_a_pull_whose_archive_gives_a_file_a_time_past_any_clock_here_merges_its_bytes(tmp_path):
    """A proven pull whose archive gives its one file a modification time of 1e300 s, past any time_t, merges, the
    file's bytes in the part's records-so-far. A merge that kept the tail's time would end in an OverflowError that
    no boundary names, which ends the minute pulls unsaid."""
    copy, folder = tmp_path / "pull", tmp_path / "parts" / "m7"
    copy.mkdir()
    folder.mkdir(parents=True)
    (copy / part_pull.STAMPS).write_text('{"main/requests.jsonl": [3, 1]}', encoding="utf-8")
    member = tarfile.TarInfo("main/requests.jsonl")
    member.size, member.mtime = 3, 1e300
    with tarfile.open(copy / "records.tar.gz", "w:gz", format=tarfile.PAX_FORMAT) as archive:
        archive.addfile(member, io.BytesIO(b"r1\n"))

    why = part_pull.merged(copy, folder, copy_bytes=8, room_bytes=8)

    assert (why, (folder / part_pull.SO_FAR / "main" / "requests.jsonl").read_bytes()) == (None, b"r1\n")


@pytest.mark.model
@pytest.mark.assertion("SESSION-2")
def test_a_part_asked_again_after_its_operator_stopped_is_never_gated_sent_or_started_again(session):
    """The operator's process sent a part and started its script, then stopped, so the session's record says the part
    was sent: asking for the part again writes no gate record, starts no second copy of the script (it appends one
    line a run), and returns the script's status, the part recorded as ended. A part asked again that gated and sent
    anew would overwrite the script a running shell reads, or run the part twice on one ring."""
    _, place_dir, run_dir, workload = session
    asked = part("x1", f"echo ran >> {OUT}/x1.runs\n", workload)
    placed = ring_run.placed_ring(place_dir)
    tail = placed.boxes["tail"].box
    assert ring_part.sent_part(placed, run_dir, asked, ring_part.read_session(run_dir), connects=1) == 0
    assert started(tail, f"{OUT}/x1.sh", placed.deadline.left_s)
    before = gates(place_dir)

    status = ring_session.ran(place_dir, run_dir, asked, vastai=None, connects=1)

    assert (status, gates(place_dir) - before) == (0, 0)
    assert ring_part.read_session(run_dir).parts["x1"].state == "ended"
    assert tail.ssh(f"test $(wc -l < {OUT}/x1.runs) -eq 1", timeout_s=5.0) == 0


@pytest.mark.model
@pytest.mark.assertion("SESSION-3")
@pytest.mark.parametrize(
    ("name", "run", "said"),
    [
        ("tail", "session", r"tail is a stage's folder"),
        ("../x3", "session", r"\.\./x3 names no folder"),
        ("x1", "elsewhere", r"\S+/elsewhere holds no session; run tools/ring-run setup there first"),
    ],
    ids=["a-stages-folder", "a-path-out-of-the-records", "a-folder-with-no-session"],
)
def test_a_part_that_cannot_run_as_asked_is_refused_before_its_gate(session, capsys, tmp_path, name, run, said):
    """A part named for a stage's own records folder, one whose name climbs out of the records' folder, and one asked
    of a folder that holds no session are each refused, exit 2, with no gate record written and one line that says
    `refused:` once and then why. A part that ran anyway would write over a stage's records, outside the folder the
    teardown packs, or on a ring no setup gave it."""
    _, place_dir, _, workload = session
    before = gates(place_dir)
    words = [
        "part",
        "--place-dir",
        str(place_dir),
        "--run-dir",
        str(tmp_path / run),
        "--name",
        name,
        "--workload",
        str(workload),
    ]
    capsys.readouterr()

    status = ring_session.main(words, connects=1)

    assert (status, gates(place_dir) - before) == (2, 0)
    assert re.search(rf"^\S+ refused: {said}$", capsys.readouterr().out, re.MULTILINE)


@pytest.mark.model
@pytest.mark.assertion("SESSION-3")
def test_a_probe_part_of_a_session_whose_setup_wrote_no_plan_is_refused_before_its_gate(session, capsys):
    """A probe part asked of a session whose setup stopped before it wrote the plan is refused, exit 2, with no gate
    record written and one line naming the session's folder and its missing plan. Each probe binds the address the
    plan gives its stage, since a part reads no trace, so a part that ran anyway would stop at its first probe with a
    traceback and its part recorded as sent."""
    _, place_dir, run_dir, _ = session
    (run_dir / "plan.json").unlink()
    before = gates(place_dir)
    words = ["part", "--place-dir", str(place_dir), "--run-dir", str(run_dir), "--name", "p1", "--probe", "flash"]
    capsys.readouterr()

    status = ring_session.main(words, connects=1)

    assert (status, gates(place_dir) - before) == (2, 0)
    assert re.search(rf"^\S+ refused: .*{re.escape(str(run_dir))}.*\bplan\b", capsys.readouterr().out, re.MULTILINE)


@pytest.mark.model
@pytest.mark.assertion("SESSION-3")
@pytest.mark.parametrize(
    ("plan", "block", "arm", "said"),
    [
        ("blocks.json", "3", "k3", r"has no block 3 \(its blocks are 1 to 2\); give a block and an arm it holds"),
        ("blocks.json", "1", "k9", r"has no arm k9 \(its arms are k3, k0\); give a block and an arm it holds"),
        ("missing.json", "1", "k3", r"is no file; write one with python -m pluralis\.cli\.blocks"),
    ],
    ids=["a-block-the-plan-lacks", "an-arm-the-plan-lacks", "a-plan-that-is-no-file"],
)
def test_a_paired_part_its_plan_cannot_serve_is_refused_in_one_line_before_its_gate(
    session, capsys, tmp_path, plan, block, arm, said
):
    """A paired part asked for a block or an arm its plan doesn't hold, or of a plan that is no file, is refused,
    exit 2, with no gate record written and one line that names the plan and what it holds. A part sent anyway would
    fail on the tail after its gate, recorded as sent, or stop with a traceback."""
    _, place_dir, run_dir, workload = session
    (tmp_path / "blocks.json").write_text(json.dumps(PAIRED_PLAN), encoding="utf-8")
    before = gates(place_dir)
    asked = ["--name", "b1-k3", "--workload", str(workload), "--blocks", str(tmp_path / plan), "--block", block]
    words = ["part", "--place-dir", str(place_dir), "--run-dir", str(run_dir), *asked, "--arm", arm]
    capsys.readouterr()

    status = ring_session.main(words, connects=1)

    assert (status, gates(place_dir) - before) == (2, 0)
    named = re.escape(str(tmp_path / plan))
    assert re.fullmatch(rf"\S+ refused: the paired plan {named} {said}\n", capsys.readouterr().out)


def paired_part(session: tuple[object, Path, Path, Path], plan: Path, block: int, arm: str) -> list[str]:
    """`ring-run part`'s words for block `block` of `plan` under `arm`, named as `ring-run run` names that run."""
    _, place_dir, run_dir, workload = session
    where = ["--place-dir", str(place_dir), "--run-dir", str(run_dir), "--name", f"b{block}-{arm}"]
    return ["part", *where, "--workload", str(workload), "--blocks", str(plan), "--block", str(block), "--arm", arm]


@pytest.mark.model
@pytest.mark.assertion("SESSION-10")
@pytest.mark.parametrize(
    ("asked", "blocks", "statuses", "said"),
    [
        (((1, "k0"), (2, "k0")), [["r1"], ["r2"]], (0, 0, 1), []),
        (
            ((2, "k3"), (2, "k0")),
            [["r1"], ["r2"]],
            (0, 2, 0),
            [
                (
                    "b2-k0 (block 2, arm k0) comes before b2-k3 (block 2, arm k3) in the paired plan {plan}, and the "
                    "session already ran b2-k3; run a plan's parts in its order, or leave b2-k0 out"
                )
            ],
        ),
        (
            ((2, "k0"), (1, "k3")),
            [["r1"], ["r2"]],
            (0, 2, 0),
            [
                (
                    "b1-k3 (block 1, arm k3) comes before b2-k0 (block 2, arm k0) in the paired plan {plan}, and the "
                    "session already ran b2-k0; run a plan's parts in its order, or leave b1-k3 out"
                )
            ],
        ),
        (
            ((1, "k3"), (2, "k0")),
            [["r2"], ["r1"]],
            (0, 2, 0),
            [
                (
                    "the paired plan {plan} (SHA-256 {now}) isn't the plan b1-k3 ran under ({ran}); give the plan "
                    "the session's paired parts ran under, or set a new session up for this one"
                )
            ],
        ),
    ],
    ids=[
        "one-arms-blocks-in-order",
        "an-arm-ahead-of-its-blocks-rotation",
        "a-block-after-a-later-one",
        "a-plan-changed-after-a-part-ran",
    ],
)
def test_a_paired_part_that_would_break_its_plans_order_is_refused_before_its_gate(
    session, capsys, tmp_path, asked, blocks, statuses, said
):
    """On a plan whose block 1 runs k3 then k0 and block 2 k0 then k3, after one paired part ran through `ring-run
    part`: block 2 under k0 after block 1 under k0 runs, a K = 0 session's subset in order; block 2 under k0 after
    block 2 under k3, against block 2's rotation, block 1 under k3 after block 2 under k0, and a part asked once the
    plan's file holds other bytes than the first ran under are each refused, exit 2, with no gate record written and
    one line naming both parts or both SHA-256s. The tail's checkout is stood in by an interpreter that exits 0, as
    the fixture stands in each box's setup. A session that let parts run out of the plan's order would put network
    drift on one arm alone, and one that took a changed plan would compare arms over other prompts than the blocks it
    reports."""
    _, place_dir, _, workload = session
    workload.write_text('{"id": "r1"}\n{"id": "r2"}\n', encoding="utf-8")
    plan = tmp_path / "blocks.json"
    plan.write_text(json.dumps(PAIRED_PLAN), encoding="utf-8")
    ran = hashlib.sha256(plan.read_bytes()).hexdigest()[:12]
    stand_in_checkout(place_dir)
    first_status = ring_session.main(paired_part(session, plan, *asked[0]), connects=1)
    plan.write_text(json.dumps(PAIRED_PLAN | {"blocks": blocks}), encoding="utf-8")
    now = hashlib.sha256(plan.read_bytes()).hexdigest()[:12]
    before = gates(place_dir)
    capsys.readouterr()

    status = ring_session.main(paired_part(session, plan, *asked[1]), connects=1)

    assert (first_status, status, gates(place_dir) - before) == statuses
    refused = re.findall(r"^\S+ refused: (.*)$", capsys.readouterr().out, re.MULTILINE)
    assert refused == [line.format(plan=plan, now=now, ran=ran) for line in said]


@pytest.mark.unit
@pytest.mark.assertion("SESSION-3")
@pytest.mark.parametrize(
    ("words", "said"),
    [
        (["--block", "1", "--arm", "k0"], "--blocks, --block and --arm come together"),
        (
            ["--blocks", "b.json", "--block", "1", "--arm", "k0", "--draft-length", "3"],
            "the arm sets the part's K and drafting rule",
        ),
        (
            ["--blocks", "b.json", "--block", "1", "--arm", "k0", "--drafting-rule", "point-mass"],
            "the arm sets the part's K and drafting rule",
        ),
    ],
    ids=["a-block-and-arm-with-no-plan", "a-k-beside-the-arm", "a-drafting-rule-beside-the-arm"],
)
def test_a_paired_part_missing_its_plan_or_given_a_k_or_rule_beside_its_arm_is_refused_at_parse(
    tmp_path, capsys, words, said
):
    """A part given a block and an arm but no plan, or a K or drafting rule beside the arm that sets both, is refused
    at parse, exit 2, naming why. The first sent anyway would serve the whole workload at the session's K as if
    paired, the second would drop the K asked for unsaid, and the third would record the arm's rule under a part asked
    for another."""
    base = ["part", "--place-dir", str(tmp_path), "--run-dir", str(tmp_path), "--name", "x1", "--workload", "w.jsonl"]

    with pytest.raises(SystemExit, match="2"):
        parse_session_arguments([*base, *words])

    assert said in capsys.readouterr().err


@pytest.mark.unit
@pytest.mark.assertion("SESSION-4")
@pytest.mark.parametrize(
    ("words", "expected", "absent"),
    [
        ([], ["--draft-length 5", "--production"], ["--greedy", "--drafting-rule"]),
        (["--greedy", "--draft-length", "0"], ["--draft-length 0", "--greedy"], ["--production"]),
        (["--drafting-rule", "point-mass"], ["--draft-length 5", "--drafting-rule point-mass", "--production"], []),
        (["--temperature", "0", "--top-p", "0.95"], ["--temperature 0", "--top-p 0.95", "--production"], ["--greedy"]),
    ],
    ids=["a-production-ring-at-the-sessions-k", "the-identity-pairs-plain-arm", "point-mass-drafts", "its-sampling"],
)
def test_a_parts_bench_run_takes_the_ring_k_and_drafting_rule_it_asks_for(tmp_path, words, expected, absent):
    """A part's bench command on a session at K = 5: by default a production ring's run at 5; a greedy part at K = 0,
    the identity pair's plain arm, on a test ring's stages; a point-mass part with its rule; and a part's own sampling.
    A greedy part sent to production stages would be refused there, a part that dropped its own K would compare the
    drafting arm with itself, and one that dropped its temperature would measure the workload's."""
    base = ["part", "--place-dir", str(tmp_path), "--run-dir", str(tmp_path), "--name", "x1", "--workload", "w.jsonl"]
    args = parse_session_arguments([*base, *words])

    script = ring_part.part_of(args, Session(draft_length=5, commit="c0ffee"), tmp_path).script

    command = next(line for line in script.splitlines() if "--draft-length" in line)
    assert [word for word in expected if word not in command] == []
    assert [word for word in absent if word in command] == []


@pytest.mark.unit
@pytest.mark.assertion("SESSION-5")
@pytest.mark.parametrize(
    ("words", "expected", "absent"),
    [
        (
            ["--nsys-tail", "--nsys-node", "body", "--nsys-delay-s", "30", "--nsys-duration-s", "15"],
            [
                "nsys profile",
                "--delay 30",
                "--duration 15",
                "--kill none",
                "/ring/out/x1/nsys-tail",
                "--nsys-node body",
            ],
            [],
        ),
        ([], ["--draft-length 5"], ["nsys profile", "--nsys-node"]),
    ],
    ids=["the-tail-and-a-middle-stage", "no-capture"],
)
def test_a_part_runs_the_tail_and_named_stages_under_the_nsight_window_it_asks_for(tmp_path, words, expected, absent):
    """A part asked for a capture on the tail and on the body: its bench line starts under Nsight Systems for that
    window, the process left to serve after it and the report in the part's records, and the bench gets the body's
    node and the window for its remote stage; a part asked for none has no prefix. A capture that killed its process
    at the window's end would cut the part short, and one written outside the part's records would never come home."""
    base = ["part", "--place-dir", str(tmp_path), "--run-dir", str(tmp_path), "--name", "x1", "--workload", "w.jsonl"]
    args = parse_session_arguments([*base, *words])

    script = ring_part.part_of(args, Session(draft_length=5, commit="c0ffee"), tmp_path).script

    command = " ".join(script.split("pluralis.testing.bench run")[0].splitlines()[-1:]) + script.split("bench run")[1]
    assert [word for word in expected if word not in command] == []
    assert [word for word in absent if word in command] == []


# why: a workload opening on a warm-up, as the TTFT set does, and asking for its first request twice, so a held record
# is matched by its id and its occurrence both
ASKED = (
    b'{"id": "warmup-1k-0", "gates_label": "warmup-1k"}\n',
    b'{"id": "r1"}\n',
    b'{"id": "r1", "occurrence": 1}\n',
    b'{"id": "r2"}\n',
)
SO_FAR_REQUESTS = "records-so-far/main/requests.jsonl"
ASKED_SHA256 = hashlib.sha256(b"".join(ASKED)).hexdigest()
# why: an earlier session's record of x1 once a resume of its own was sent, holding one line of the workload ASKED
ONCE = PartState(state="sent", resumed_from="first/parts/x1", held_records=1, workload_sha256=ASKED_SHA256)
X1_RESUMED = msgspec.json.encode(structs.replace(SETUP.session, parts={"x1": ONCE}))


def record(request_id: str, occurrence: int = 0) -> bytes:
    """A request's record line as `bench run` writes it, cut to the two fields a resume reads and one it doesn't."""
    return json.dumps({"id": request_id, "occurrence": occurrence, "committed": 4}).encode() + b"\n"


def earlier_part(tmp_path: Path, run_dir: Path, words: list[str], held: dict[str, bytes | None]) -> Path:
    """The folder an earlier session's `ring-run part` left for the part `words` asks for once it was sent and its
    records came home, that session set up as the one in `run_dir` was (its K, commit and plan): its record naming the
    part sent with its workload's SHA-256, beside the paired plan it served, the part's script, and each file of `held`
    at its path from the folder, one held as None removed."""
    run = tmp_path / "earlier"
    run.mkdir(exist_ok=True)
    shutil.copy(run_dir / "plan.json", run / "plan.json")
    args = parse_session_arguments(["part", "--place-dir", str(tmp_path), "--run-dir", str(run), *words])
    asked = ring_part.part_of(args, ring_part.read_session(run_dir), run)
    paired = asked.paired
    state = PartState(state="sent", workload_sha256=hashlib.sha256(args.workload.read_bytes()).hexdigest())
    if paired is not None:
        state = structs.replace(state, block=paired.block, arm=paired.arm, plan_sha256=paired.sha256)
    ring_part.write_session(run, structs.replace(ring_part.read_session(run_dir), parts={asked.name: state}))
    folder = run / "parts" / asked.name
    for name, data in held.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        if data is None:
            (folder / name).unlink()
        else:
            (folder / name).write_bytes(data)
    (folder / "part.sh").write_text(asked.script, encoding="utf-8")
    return folder


def ended_with(place_dir: Path, folder: Path, requests: bytes | None) -> None:
    """The earlier part's end pull brought home to `folder` (`ring_part.brought_home`) from a tail whose records held
    `requests` as its request file, the tail then left as a fresh one holds it; nothing when `requests` is None, a part
    lost before its end."""
    if requests is None:
        return
    placed = ring_run.placed_ring(place_dir)
    tail = placed.boxes["tail"].box
    ends = f"mkdir -p {OUT}/x1/main && cat > {OUT}/x1/main/requests.jsonl"
    assert tail.ssh(ends, timeout_s=5.0, script=requests.decode()) == 0
    assert ring_part.brought_home(placed, folder.parent.parent, "x1", ring_part.PART_COPY_BYTES) is None
    assert tail.ssh(f"rm -r {OUT}/x1 {ring_part.EXPORTS}/x1", timeout_s=5.0) == 0


def stand_in_checkout(place_dir: Path) -> None:
    """The tail's checkout stood in by an interpreter that exits 0, as the fixture stands in each box's setup."""
    interpreter = "mkdir -p work/.venv/bin && printf '#!/bin/sh\\nexit 0\\n' > work/.venv/bin/python"
    tail = ring_run.placed_ring(place_dir).boxes["tail"].box
    assert tail.ssh(f"{interpreter} && chmod +x work/.venv/bin/python", timeout_s=5.0) == 0


@pytest.mark.model
@pytest.mark.assertion("SESSION-11")
@pytest.mark.parametrize(
    ("held", "ended", "sent", "kept"),
    [
        ({SO_FAR_REQUESTS: record("r1") + record("r1", 1)[:9]}, None, ASKED[0] + ASKED[2] + ASKED[3], (record("r1"),)),
        (
            {SO_FAR_REQUESTS: record("r1")},
            record("r1") + record("r1", 1),
            ASKED[0] + ASKED[3],
            (record("r1"), record("r1", 1)),
        ),
        (
            {"../../session.json": X1_RESUMED, "resumed/requests.jsonl": record("r1"), SO_FAR_REQUESTS: record("r2")},
            None,
            ASKED[0] + ASKED[2],
            (record("r1"), record("r2")),
        ),
        (
            {SO_FAR_REQUESTS: record("warmup-1k-0") + record("r1")},
            None,
            ASKED[0] + ASKED[2] + ASKED[3],
            (record("r1"),),
        ),
    ],
    ids=[
        "the-minute-pulls-whole-lines",
        "the-end-archive-over-the-minute-pulls",
        "an-earlier-resumes-held-lines",
        "a-held-warm-up-served-again",
    ],
)
def test_a_resumed_part_sends_the_tail_only_the_requests_its_earlier_part_holds_no_record_of(
    session, tmp_path, disk_order, held, ended, sent, kept
):
    """A part resumed through `ring-run part --resume` from an earlier part's folder of its name: exit 0, the tail's
    workload the asked one's lines with no record there, byte for byte, and the held lines kept verbatim in the new
    part's `resumed/`, its record naming the folder and their count, and its script, which a later resume compares,
    put in place whole and on the disk itself before the tail is reached. The held records are the minute pulls' whole
    lines (a line cut short is served again, and the second request of r1 is told from the first by its occurrence),
    the end archive's over the minute pulls' once it landed, and the lines an earlier resume held beside them, which
    its session's record names; the warm-up line is sent again, its held record left out. A resume that sent the whole
    workload would serve a request twice, one that dropped a cut line's request would lose it, one that read the
    minute pulls over the end archive would serve again requests whose records it holds, one that held a warm-up
    would time the fresh ring's first use of a prompt length on a measured request, and a script a power loss took
    would refuse every resume of the part as asked with another K, arm or option."""
    _, place_dir, run_dir, workload = session
    workload.write_bytes(b"".join(ASKED))
    words = ["--name", "x1", "--workload", str(workload)]
    folder = earlier_part(tmp_path, run_dir, words, held)
    ended_with(place_dir, folder, ended)
    stand_in_checkout(place_dir)
    tail = ring_run.placed_ring(place_dir).boxes["tail"].box
    asked = ["part", "--place-dir", str(place_dir), "--run-dir", str(run_dir), *words, "--resume", str(folder)]

    status = ring_session.main(asked, connects=1)

    assert tail.ssh(f"cat {ring_part.PARTS}/x1/workload.jsonl", timeout_s=5.0, log=tmp_path / "sent.jsonl") == 0
    resumed = ring_part.read_session(run_dir).parts["x1"]
    assert (status, (tmp_path / "sent.jsonl").read_bytes()) == (0, sent)
    assert (run_dir / "parts" / "x1" / "resumed" / "requests.jsonl").read_bytes() == b"".join(kept)
    assert (resumed.resumed_from, resumed.held_records) == (str(folder), len(kept))
    assert disk_order.versions(run_dir / "parts" / "x1" / "part.sh") == ["whole"]


@pytest.fixture
def resuming(tmp_path, monkeypatch):
    """A session's folder whose setup recorded K = 3 and a plan of the model m, with no ring behind it, so a part
    refused before its gate is all a command can do there; the asked workload, one that isn't, one whose panel is r1,
    and two paired plans of other bytes."""
    monkeypatch.setenv("VAST_API_KEY", "stand-in")
    run_dir = tmp_path / "session"
    run_dir.mkdir()
    ring_part.write_session(run_dir, SETUP.session)
    (run_dir / "plan.json").write_text('{"model_id": "m"}', encoding="utf-8")
    (tmp_path / "workload.jsonl").write_bytes(b"".join(ASKED))
    (tmp_path / "broken.jsonl").write_bytes(ASKED[1] + b"[1]\n")
    (tmp_path / "panel.jsonl").write_bytes(b'{"id": "r1", "panel": true}\n{"id": "r2"}\n')
    (tmp_path / "blocks.json").write_text(json.dumps(PAIRED_PLAN), encoding="utf-8")
    (tmp_path / "swapped.json").write_text(json.dumps(PAIRED_PLAN | {"blocks": [["r2"], ["r1"]]}), encoding="utf-8")
    return run_dir


ONE_HELD = {SO_FAR_REQUESTS: record("r1")}
# why: an earlier resume's attempt that recorded r1, which its resumed/ already holds, twice more beside r2
TWICE_AGAIN = record("r1") * 2 + record("r2")
PLAIN = ["--name", "x1", "--workload", "{dir}/workload.jsonl"]
RESUME_X1 = ["--resume", "{dir}/earlier/parts/x1"]
PAIRED_K0 = ["--name", "b1-k0", "--workload", "{dir}/workload.jsonl", "--block", "1"]
RESUME_K0 = ["--resume", "{dir}/earlier/parts/b1-k0"]
# why: an earlier session's record as its setup and part left it, at a commit other than the session's c0ffee
AT_ANOTHER_COMMIT = msgspec.json.encode(
    structs.replace(SETUP.session, commit="0ld0ld", parts={"x1": PartState(state="sent")})
)
PANEL = ["--name", "x1", "--workload", "{dir}/panel.jsonl", "--panel"]


@pytest.mark.unit
@pytest.mark.assertion("SESSION-11")
@pytest.mark.parametrize(
    ("earlier", "asked", "held", "said"),
    [
        (
            PLAIN,
            [*PLAIN, "--resume", "{dir}/earlier/parts/x2"],
            ONE_HELD,
            r"\S+/earlier/parts/x2 is the folder of the part x2, not x1; resume a part under its own name",
        ),
        (
            PLAIN,
            [*PLAIN, "--resume", "{dir}/elsewhere/x1"],
            ONE_HELD,
            (
                r"\S+/elsewhere/x1 is no folder of a part a session sent, which tools/ring-run part writes as "
                r"RUN/parts/NAME beside RUN/session\.json; give that folder"
            ),
        ),
        (
            [*PAIRED_K0, "--blocks", "{dir}/blocks.json", "--arm", "k0"],
            [*PAIRED_K0, "--blocks", "{dir}/blocks.json", "--arm", "k3", *RESUME_K0],
            ONE_HELD,
            (
                r"b1-k0's script isn't the one in \S+/earlier/parts/b1-k0/part\.sh \(another K, arm or option\); ask "
                r"the part as the earlier one was asked"
            ),
        ),
        (
            [*PAIRED_K0, "--blocks", "{dir}/blocks.json", "--arm", "k0"],
            [*PAIRED_K0, "--blocks", "{dir}/swapped.json", "--arm", "k0", *RESUME_K0],
            ONE_HELD,
            (
                r"the paired plan \S+/swapped\.json \(SHA-256 [0-9a-f]{12}\) isn't the plan \S+/earlier/parts/b1-k0 "
                r"ran under \([0-9a-f]{12}\); give the plan it ran under"
            ),
        ),
        (
            PLAIN,
            [*PLAIN, *RESUME_X1],
            {"resumed/requests.jsonl": record("r1"), SO_FAR_REQUESTS: record("r1")[:9]},
            r"\S+/earlier/parts/x1 holds no whole record of a measured request; run x1 without --resume",
        ),
        (
            PLAIN,
            ["--name", "x1", "--workload", "{dir}/changed.jsonl", *RESUME_X1],
            {"../../../changed.jsonl": ASKED[0] + b'{"id": "r1", "seed": 7}\n' + ASKED[2] + ASKED[3], **ONE_HELD},
            (
                r"the workload \S+/changed\.jsonl \(SHA-256 [0-9a-f]{12}\) isn't the one \S+/earlier/parts/x1 was "
                r"asked to serve \([0-9a-f]{12}\); give the workload it served, or run x1 without --resume"
            ),
        ),
        (
            PLAIN,
            [*PLAIN, *RESUME_X1],
            {"../../plan.json": b'{"model_id": "other"}', **ONE_HELD},
            (
                r"\S+/earlier/parts/x1 ran on other, and the session in \S+/session serves m; resume it in a session "
                r"of other"
            ),
        ),
        (
            PLAIN,
            [*PLAIN, *RESUME_X1],
            {"../../plan.json": None, "../../../session/plan.json": None, **ONE_HELD},
            (
                r"\S+/earlier holds no plan\.json, which a session's setup writes, so the model it served can't be "
                r"told; give a session whose setup finished"
            ),
        ),
        (
            PLAIN,
            [*PLAIN, *RESUME_X1],
            {"../../session.json": AT_ANOTHER_COMMIT, **ONE_HELD},
            (
                r"\S+/earlier/parts/x1 ran at commit 0ld0ld, and the session in \S+/session runs c0ffee; set a "
                r"session up with --commit 0ld0ld"
            ),
        ),
        (
            PLAIN,
            [*PLAIN, *RESUME_X1],
            {"records/records.tar.gz": b"not gzip", **ONE_HELD},
            (
                r"\S+/records/records\.tar\.gz's x1/main/requests\.jsonl can't be read \(.+\); run the part without "
                r"--resume"
            ),
        ),
        (
            PLAIN,
            [*PLAIN, *RESUME_X1],
            {SO_FAR_REQUESTS: b"not json\n"},
            (
                r"line 1 of \S+/records-so-far/main/requests\.jsonl isn't a request's record, JSON naming an id and "
                r"an occurrence \(.+\); run the part without --resume"
            ),
        ),
        (
            PLAIN,
            [*PLAIN, *RESUME_X1],
            {SO_FAR_REQUESTS: record("r1") + b'{"id": "r2"}\n'},
            r"line 2 of \S+/requests\.jsonl isn't a request's record, JSON naming an id and an occurrence \(.+\); .+",
        ),
        (
            PLAIN,
            [*PLAIN, *RESUME_X1],
            {SO_FAR_REQUESTS: record("r1") + record("r1")},
            r"\S+/earlier/parts/x1 holds r1#0 more than once; run x1 without --resume",
        ),
        (
            PLAIN,
            [*PLAIN, *RESUME_X1],
            {"../../session.json": X1_RESUMED, "resumed/requests.jsonl": record("r1"), SO_FAR_REQUESTS: TWICE_AGAIN},
            r"\S+/earlier/parts/x1 holds r1#0 more than once; run x1 without --resume",
        ),
        (
            PLAIN,
            [*PLAIN, *RESUME_X1],
            {SO_FAR_REQUESTS: record("r1\n\x1b[2J") * 2},
            r"\S+/earlier/parts/x1 holds 'r1\\n\\x1b\[2J'#0 more than once; run x1 without --resume",
        ),
        (
            PLAIN,
            [*PLAIN, *RESUME_X1],
            {SO_FAR_REQUESTS: record("r9")},
            r"\S+/earlier/parts/x1 holds r9#0, which \S+/workload\.jsonl doesn't ask; give the workload it served",
        ),
        (
            PLAIN,
            [*PLAIN, *RESUME_X1],
            {SO_FAR_REQUESTS: record("r1") + record("r1", 1) + record("r2")},
            (
                r"\S+/earlier/parts/x1 holds a record of every measured request x1 serves of \S+/workload\.jsonl; "
                r"nothing is left to serve"
            ),
        ),
        (
            [*PAIRED_K0, "--blocks", "{dir}/blocks.json", "--arm", "k0"],
            [*PAIRED_K0, "--blocks", "{dir}/blocks.json", "--arm", "k0", *RESUME_K0],
            ONE_HELD,
            (
                r"\S+/earlier/parts/b1-k0 holds a record of every measured request b1-k0 serves of "
                r"\S+/workload\.jsonl; nothing is left to serve"
            ),
        ),
        (
            PANEL,
            [*PANEL, *RESUME_X1],
            ONE_HELD,
            (
                r"\S+/earlier/parts/x1 holds a record of every measured request x1 serves of \S+/panel\.jsonl; "
                r"nothing is left to serve"
            ),
        ),
        (
            PLAIN,
            ["--name", "x1", "--workload", "{dir}/broken.jsonl", *RESUME_X1],
            ONE_HELD,
            r"line 2 of \S+/broken\.jsonl isn't a request, JSON naming an id \(.+\); fix that line",
        ),
        (
            PLAIN,
            ["--name", "x1", "--probe", "flash", *RESUME_X1],
            ONE_HELD,
            r"x1 is a probe part, which serves no request to resume; leave --resume out, or give --workload",
        ),
    ],
    ids=[
        "a-folder-of-another-name",
        "a-folder-no-session-sent",
        "another-arm-under-its-name",
        "another-plans-bytes",
        "no-whole-record-of-its-own",
        "a-workload-changed-under-its-ids",
        "a-session-of-another-model",
        "two-sessions-of-no-plan",
        "a-session-at-another-commit",
        "an-end-archive-that-cant-be-read",
        "a-held-line-that-isnt-json",
        "a-held-line-naming-no-occurrence",
        "a-request-held-twice",
        "a-held-request-its-resume-recorded-twice-more",
        "an-id-a-terminal-acts-on",
        "a-request-the-workload-doesnt-ask",
        "every-request-held",
        "every-request-of-its-block-held",
        "every-request-of-its-panel-held",
        "a-workload-line-that-isnt-a-request",
        "beside-a-probe",
    ],
)
def test_a_resume_its_earlier_part_cannot_serve_is_refused_in_one_line_before_its_gate(
    resuming, capsys, tmp_path, earlier, asked, held, said
):
    """A part resumed from an earlier part's folder is refused through `ring-run part`, exit 2, in one line that says
    `refused:` once and then why, with no part folder written, for each case the resume can't serve: a folder of
    another name or one no session sent a part from, an earlier part asked with another arm or under a plan of other
    bytes, a folder holding no whole record of a measured request of its own (its minute pulls' one line cut short,
    and the held line of a resume whose send its session never recorded), a workload whose r1 asks another seed under
    its id, an earlier session of another model or commit, two sessions whose models can't be told, an end archive
    that can't be read, a held line that isn't JSON or names no occurrence, a request held twice, in one file or as an
    earlier resume's held line its attempt recorded twice more (its id written escaped where a terminal would act on
    it), a held request the workload doesn't ask, every measured request the
    part serves held (of the workload, its paired block or its panel), a workload line that isn't a request, and a
    probe part. A resume sent anyway would serve its requests under another arm, model, build, workload or other
    prompts than the records it holds, count a request twice, end in a traceback, or start a ring that serves
    nothing."""
    run_dir = resuming
    earlier_part(tmp_path, run_dir, [word.format(dir=tmp_path) for word in earlier], held)
    words = [word.format(dir=tmp_path) for word in asked]
    capsys.readouterr()

    status = ring_session.main(["part", "--place-dir", str(tmp_path / "place"), "--run-dir", str(run_dir), *words])

    assert (status, (run_dir / "parts").exists()) == (2, False)
    assert re.fullmatch(rf"\S+ refused: {said}\n", capsys.readouterr().out)


@pytest.mark.model
@pytest.mark.assertion("SESSION-11")
@pytest.mark.parametrize(
    ("ran", "then", "ends", "recorded"),
    [
        ({"b1-k0": (1, "k0")}, [], ((0,), []), {"b1-k0": (1, "k0", False), "b2-k0": (2, "k0", True)}),
        (
            {"b2-k3": (2, "k3")},
            [],
            (
                (2,),
                [
                    (
                        "b2-k0 (block 2, arm k0) comes before b2-k3 (block 2, arm k3) in the paired plan {plan}, and "
                        "the session already ran b2-k3; run a plan's parts in its order, or leave b2-k0 out"
                    )
                ],
            ),
            {"b2-k3": (2, "k3", False)},
        ),
        (
            {},
            [["--name", "b2-k0", "--probe", "flash"]],
            ((0, 2), ["b2-k0 names a paired part of this session; give the probe part a name of its own"]),
            {"b2-k0": (2, "k0", True)},
        ),
    ],
    ids=["after-the-part-before-it", "before-a-part-the-session-ran", "a-probe-under-its-name"],
)
def test_a_resumed_paired_part_keeps_its_place_in_its_plans_order(
    session, capsys, tmp_path, ran, then, ends, recorded
):
    """On a plan whose block 1 runs k3 then k0 and block 2 (r2 and r3) k0 then k3, block 2 under k0 resumed through
    `ring-run part --resume` from an earlier part whose records hold r2, in a session whose record holds the parts
    `ran`: after block 1 under k0 it runs, exit 0, recorded at its block and arm as resumed; before block 2 under k3,
    which the session ran, it is refused, exit 2, in the order rule's line; and once it ran, a probe part under its
    name is refused, exit 2, its record kept; `ends` holds each command's exit status and the refusals said. A resume
    the order rule refused would leave a lost part's block unserved, one it let past would put drift on one arm alone,
    and a probe let under its name would write over its record."""
    _, place_dir, run_dir, workload = session
    workload.write_bytes(b'{"id": "r1"}\n{"id": "r2"}\n{"id": "r3"}\n')
    plan = tmp_path / "blocks.json"
    plan.write_text(json.dumps(PAIRED_PLAN | {"blocks": [["r1"], ["r2", "r3"]]}), encoding="utf-8")
    digest = hashlib.sha256(plan.read_bytes()).hexdigest()
    ended = PartState(state="ended", status=0, plan_sha256=digest)
    parts = {name: structs.replace(ended, block=block, arm=arm) for name, (block, arm) in ran.items()}
    ring_part.write_session(run_dir, structs.replace(SETUP.session, parts=parts))
    asked = ["--name", "b2-k0", "--workload", str(workload), "--blocks", str(plan), "--block", "2", "--arm", "k0"]
    folder = earlier_part(tmp_path, run_dir, asked, {SO_FAR_REQUESTS: record("r2")})
    stand_in_checkout(place_dir)
    where = ["part", "--place-dir", str(place_dir), "--run-dir", str(run_dir)]
    capsys.readouterr()

    status = [ring_session.main([*where, *words], connects=1) for words in [[*asked, "--resume", str(folder)], *then]]

    held = ring_part.read_session(run_dir).parts
    statuses, said = ends
    assert tuple(status) == statuses
    assert re.findall(r"^\S+ refused: (.*)$", capsys.readouterr().out, re.MULTILINE) == [
        line.format(plan=plan) for line in said
    ]
    assert {
        name: (state.block, state.arm, state.resumed_from == str(folder)) for name, state in held.items()
    } == recorded


@pytest.mark.model
@pytest.mark.assertion("SESSION-11")
def test_a_part_the_session_already_ended_is_never_cut_again(session, capsys, tmp_path):
    """A part whose session record holds it ended with exit status 0, asked again through `ring-run part --resume`
    from a folder that no longer exists: exit 0 with its end said, as for any part asked again. A resume that cut a
    part the session already holds would read the earlier folder again and refuse, or send it a second time."""
    _, place_dir, run_dir, workload = session
    ring_part.write_session(run_dir, structs.replace(SETUP.session, parts={"x1": PartState(state="ended", status=0)}))
    stand_in_checkout(place_dir)
    words = ["--name", "x1", "--workload", str(workload), "--resume", str(tmp_path / "gone" / "parts" / "x1")]
    capsys.readouterr()

    status = ring_session.main(["part", "--place-dir", str(place_dir), "--run-dir", str(run_dir), *words], connects=1)

    assert status == 0
    assert re.fullmatch(r"\S+ the part x1 ended with exit status 0\n", capsys.readouterr().out)
