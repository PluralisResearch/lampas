"""`reproduce NAME`'s published record, fetched by name from an HTTP server on this machine's loopback serving a
store's `results/` folder, with the setup check's vast stand-in (`stand_in.py`) and git alone on PATH (REPRODUCE-5);
the judge's interval over hand-written count tables (REPRODUCE-7), its rate projection over hand-written rounds
(REPRODUCE-8), a resumed part's round and lap over hand-written rings (REPRODUCE-2) and the seed's words and a part's
reasons as a record keeps them (REPRODUCE-1)."""

import functools
import hashlib
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import override

import msgspec
import pytest

from pluralis.cli import attribution, judge, metrics, part_rings, pins, published, runs
from pluralis.cli.bench_report import PartReport
from pluralis.cli.dispatch import main
from pluralis.cli.names import owner_variable
from pluralis.cli.part_rings import Ring
from pluralis.cli.prereg import PartAsked
from pluralis.cli.record import ENDED_SHORT, MEASURED, Attempt, PartRecord, Record, Sampling, Served, short_of

KEY = "vk-right"
WORKLOAD = b'{"id": "gsm8k-04"}\n'


def record_of(commit: str) -> bytes:
    """The record of a preregistration pinning `commit` of one part a ring of Qwen3.8-27B serves at three stages and
    K = 3 over WORKLOAD: one attempt of 30 minutes that measured its part."""
    prereg = json.dumps(
        {
            "version": 1,
            "name": "qwen-check",
            "model": "qwen3.8-27b",
            "commit": commit,
            "stages": 3,
            "draft_length": 3,
            "workloads": {"check": {"path": "check.jsonl", "sha256": hashlib.sha256(WORKLOAD).hexdigest()}},
            "parts": [{"name": "t1", "workload": "check"}],
            "expected_usd": 1.0,
        }
    ).encode()
    attempt = Attempt(
        run_id="r1",
        started_utc="2026-11-28T10:00:00+00:00",
        ended_utc="2026-11-28T10:30:00+00:00",
        owner="erfan",
        commit=commit,
        store="https://store.example",
        seed=(),
    )
    return msgspec.json.encode(
        Record(
            version=1,
            preregistration=msgspec.Raw(prereg),
            preregistration_sha256=hashlib.sha256(prereg).hexdigest(),
            attempts=(attempt,),
            parts={"t1": PartRecord(status=MEASURED, asked=Sampling(), planned=1)},
            complete=True,
        )
    )


RECORD = record_of("a" * 40)
# why: an operator's seed option after --, which skips the plan, so a dry run reads no vast listing
OPERATOR = ("--", "--max-download-usd-per-gb", "0.02")
SHA256 = hashlib.sha256(RECORD).hexdigest()
OFF = RECORD[:-1] + b" "
NAMES = "name one of qwen-check and qwen-pro"
# why: the `record` line of a record pinned as qwen-check, {sha256} and {ran} the first 12 digits of its SHA-256 and
# of the commit it ran
RECORDED = (
    "record  qwen-check: SHA-256 {sha256} as pinned, 1 of 1 parts measured from 2026-11-28 at {ran}; every guard "
    "armed for 1.0 h, 2 times its wall time"
)


class Quiet(http.server.SimpleHTTPRequestHandler):
    """A file server that writes no log line, which would reach the command's captured stderr."""

    @override
    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Path, str]]:
    """A store's folder served over HTTP on this machine's loopback, its URL, and the command's setup: the vast
    stand-in and git alone on PATH with its key, the two clouds left out, the owner alice set, so the store an operator
    names is taken, and the release's own pins set aside for the record pinned as qwen-check beside a qwen-pro this
    store never holds."""
    folder, links, state = tmp_path / "store", tmp_path / "bin", tmp_path / "state"
    for each in (folder / published.RESULTS, links, state):
        each.mkdir(parents=True)
    program = links / "vastai"
    program.write_text(f"#!{sys.executable} -S\n" + Path(__file__).with_name("stand_in.py").read_text("utf-8"))
    program.chmod(0o755)
    (links / "git").symlink_to(shutil.which("git") or "git")
    (state / "state.json").write_text(json.dumps({"vast_key": KEY, "credit": 18.2}), encoding="utf-8")
    env = {"PATH": links, "HOME": tmp_path / "home", "XDG_DATA_HOME": tmp_path / "data", "STAND_IN_STATE": state}
    env |= {"VAST_API_KEY": KEY, "GCP_CONFIGURATION": "none", "AWS_PROFILE": "none", owner_variable(): "alice"}
    for variable, value in (env | {"no_proxy": "*"}).items():
        monkeypatch.setenv(variable, str(value))
    for name in list(pins.PUBLISHED):
        monkeypatch.delitem(pins.PUBLISHED, name)
    monkeypatch.setitem(pins.PUBLISHED, "qwen-check", pins.Pin(SHA256, len(RECORD)))
    monkeypatch.setitem(pins.PUBLISHED, "qwen-pro", pins.Pin("b" * 64, 1))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(folder)))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    try:
        yield folder / published.RESULTS, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-5")
@pytest.mark.parametrize(
    ("lacked", "later"),
    [(False, None), (False, "judge.py"), (True, None)],
    ids=["the release's commit", "a later commit that changes the judge", "a record of a commit the install lacks"],
)
def test_a_published_record_reruns_on_any_commit_of_the_release_that_pins_it(repository, store, lacked, later):
    """The package committed as C in a repository, a record of C's run fetched by name from the store, and the
    publishing step's commit P on C: the record pinned in `pins.py`. The command run from P, its pin read from P's tree
    as an install of the release reads it, with a seed option after `--` that skips the plan, prints the `record` line,
    exit 0, and no cloud's line, since nothing after `--` rents on one; so does a commit on P that changes the judge,
    and so does a record of a commit the repository lacks, as GitHub lacks MiMo's, since the release that pins a record
    vouches for it. A check of the record's commit against the command's refuses
    the last; one that read a cloud's login with no seed option renting there prints its line."""
    results, url = store
    package = repository / "cli" / "src" / "pluralis" / "cli"
    shutil.copytree(Path(pins.__file__).parent, package, ignore=shutil.ignore_patterns("__pycache__"))
    code = committed(repository, "the code")
    ran = "9" * 40 if lacked else code
    record = record_of(ran)
    sha256 = hashlib.sha256(record).hexdigest()
    results.mkdir(parents=True, exist_ok=True)
    (results / sha256).write_bytes(record)
    (results / hashlib.sha256(WORKLOAD).hexdigest()).write_bytes(WORKLOAD)
    with (package / "pins.py").open("a", encoding="utf-8") as pins_file:
        pins_file.write(f'PUBLISHED["qwen-check"] = Pin("{sha256}", {len(record)})\n')
    committed(repository, "publish qwen-check")
    if later is not None:
        with (package / later).open("a", encoding="utf-8") as changed:
            changed.write("# a later change\n")
        committed(repository, "a later change")

    done = subprocess.run(
        (sys.executable, "-m", "pluralis.cli", "reproduce", "qwen-check", "--dry-run", "--store", url, *OPERATOR),
        capture_output=True,
        text=True,
        check=False,
        env=os.environ | {"PYTHONPATH": str(repository / "cli" / "src")},
    )

    lines = [line for line in done.stderr.splitlines() if line.startswith(("record ", "refused:", "gcp ", "aws "))]
    assert (done.returncode, lines) == (0, [RECORDED.format(sha256=sha256[:12], ran=ran[:12])])


@pytest.mark.model
@pytest.mark.assertion("REPRODUCE-5")
@pytest.mark.parametrize(
    ("words", "served", "code", "said"),
    [
        (
            ["qwen-check"],
            OFF,
            1,
            (
                f"failed: the record qwen-check from {{url}}/results/{SHA256} has SHA-256 "
                f"{hashlib.sha256(OFF).hexdigest()[:12]}, not the {SHA256[:12]} this version pins; nothing is rented, "
                "so rerun later"
            ),
        ),
        (["deepseek-v4-flsh"], RECORD, 2, f"refused: no published record is named deepseek-v4-flsh; {NAMES}"),
        (
            ["deepseek-ai/DeepSeek-V4-Flash-0731"],
            RECORD,
            2,
            f"refused: no published record is named deepseek-ai/DeepSeek-V4-Flash-0731; {NAMES}",
        ),
        ([], RECORD, 2, f"refused: no published record is named deepseek-v4-flash; {NAMES}"),
    ],
    ids=["its bytes one byte off", "a name misspelt", "a model's id", "no name, while Flash's record isn't published"],
)
def test_a_published_record_is_checked_before_anything_rents(store, capfd, words, served, code, said):
    """`reproduce NAME --dry-run` fetches the record pinned under NAME from the store and checks its SHA-256 before the
    setup check calls any provider: the pinned bytes one byte off fail in one line, exit 1, with vast never called; a
    name misspelt and a model's id are answered with the names, exit 2, nothing fetched or called, and so is a bare
    `reproduce`, which asks for the default model's record, Flash's, by its name. A record used unchecked, a typo or a
    model's id read as a preregistration, a fetch after the setup check, or a parser that required a name would fail
    one."""
    results, url = store
    (results / SHA256).write_bytes(served)
    (results / hashlib.sha256(WORKLOAD).hexdigest()).write_bytes(WORKLOAD)

    status = main(["reproduce", *words, "--dry-run", "--store", url])

    lines = capfd.readouterr().err.splitlines()
    shown = [line for line in lines if line.startswith(("record ", "failed:", "refused:"))]
    calls = (results.parents[1] / "state" / "calls.jsonl").is_file()
    assert (status, shown, calls) == (code, [said.format(url=url)], False)


def committed(repository: Path, message: str) -> str:
    """Every change in `repository` committed under `message`; the commit's full hash."""
    git = ("git", "-C", str(repository), "-c", "user.name=Test", "-c", "user.email=test@example.invalid")
    for step in (("add", "."), ("commit", "-q", "-m", message)):
        subprocess.run((*git, *step), capture_output=True, check=True)
    return subprocess.run((*git, "rev-parse", "HEAD"), capture_output=True, text=True, check=True).stdout.strip()


@pytest.mark.unit
@pytest.mark.assertion("REPRODUCE-7")
@pytest.mark.parametrize(
    ("rerun", "low", "high", "verdict"),
    [
        ([(100, 200)] * 5, 0.0, 0.0, "reproduced"),
        ([(100, 233)] * 5, 0.11, 0.11, "not reproduced"),
        ([(100, 200)] * 4 + [(100, 140)], -0.12, 0.0, "inconclusive"),
    ],
    ids=["the same counts", "every pair 11% above", "one pair of five 20% below"],
)
def test_a_class_reproduces_only_when_both_ends_of_its_interval_sit_inside_ten_percent(rerun, low, high, verdict):
    """Five requests of 100 full rounds and 200 kept drafts each, E[C] 3.0, against a rerun's counts: the same counts
    reproduce, both ends at 0; every request at E[C] 3.33, 11% above, doesn't, both ends at +11%; one request of five
    at 2.4, 20% below, leaves the estimate at -4% and puts the 5th percentile at -12%, since 5.8% of the resamples hold
    that request three times or more, so the class is inconclusive. An interval of one end, of the 25th and 75th
    percentiles (-8% and 0) or the estimate alone would pass the third, and a margin past 11% the second."""
    found = judge.compared([((100, 200), pair) for pair in rerun])

    assert (found.verdict, found.low, found.high) == (verdict, pytest.approx(low), pytest.approx(high))


@pytest.mark.unit
@pytest.mark.assertion("REPRODUCE-8")
@pytest.mark.parametrize(
    ("lap_ms", "rerun_tok_s", "rate"),
    [(90.0, 6.0, "within 15%"), (90.0, 5.0, "outside 15%"), (40.0, 8.0, "outside 15%")],
    ids=["a slower lap, near the rate it allows", "a slower lap, 25% under it", "our lap, 20% under ours"],
)
def test_a_rate_is_judged_against_ours_moved_onto_the_reruns_lap(lap_ms, rerun_tok_s, rate):
    """Ours 10 tok/s at p50 over a 100 ms round of which 40 ms is the lap: onto a 90 ms lap the round is 150 ms and
    ours 6.67 tok/s, so 6.0 is -10%, within 15%, and 5.0 is -25%, outside; on our own lap 8.0 is -20%, outside. A
    projection that kept our lap, scaled the whole round by the laps' ratio or a margin past 20% would fail one."""
    validation = metrics.Label.VALIDATION
    report = PartReport(label=validation, label_reasons=(), draft_length=5, round_s=0.1, classes={})
    ours = PartRecord(status=MEASURED, asked=Sampling(), planned=1, report=report, round_ms=100.0, lap_ms=40.0)

    projected = judge.projected(10.0, ours, validation, lap_ms)

    assert projected is not None
    assert judge.rate_of(rerun_tok_s / projected - 1.0) == rate


def served(run_id: str, recorded: int, rounds: tuple[int, float, float], labelled: metrics.Label, *why: str) -> Served:
    """The attempt `run_id` as a part's record keeps it: `recorded` requests on a ring labelled `labelled` for `why`,
    whose decode rounds are `rounds`, their count, mean round and lap in ms."""
    count, round_ms, lap_ms = rounds
    parts = {"stages": round_ms - lap_ms, attribution.NETWORK: lap_ms}
    rounded = attribution.Attribution(
        engine=run_id, rounds=count, round_ms=round_ms, round_p50_ms=None, parts_ms=parts
    )
    ring = Ring(label=labelled, label_reasons=why, attributed=rounded)
    return Served(run_id=run_id, epoch=None, hops=(), gate_sha256=None, recorded=recorded, files={}, ring=ring)


@pytest.mark.unit
@pytest.mark.assertion("REPRODUCE-2")
def test_a_resumed_part_takes_the_label_and_lap_of_every_ring_whose_requests_it_counts():
    """A part served by three attempts: r0's ring, a working check, ran 500 rounds of 300 ms with a 250 ms lap and was
    lost before it recorded a request; r1's recorded 2 over 100 rounds of 120 ms, 60 ms of each the lap; r2's
    recorded 3 over 300 rounds of 100 ms with a 40 ms lap. The part is a validation, since r0 served none of its
    requests, and its round and lap, which the judge projects its rate with (REPRODUCE-8), are r1's and r2's pooled by
    their rounds: 105 ms with a 45 ms lap. A part that took its last ring's alone would project with 100 and 40 ms, and
    one that counted r0 would be a working check with a 213 ms round."""
    attempts = [
        served("r0", 0, (500, 300.0, 250.0), metrics.Label.WORKING_CHECK, "no gate record"),
        served("r1", 2, (100, 120.0, 60.0), metrics.Label.VALIDATION),
        served("r2", 3, (300, 100.0, 40.0), metrics.Label.VALIDATION),
    ]

    pooled = part_rings.part_rounds("t1", attempts)

    assert pooled is not None
    assert (pooled.round_ms, pooled.parts_ms[attribution.NETWORK]) == (pytest.approx(105.0), pytest.approx(45.0))
    assert part_rings.part_label(attempts) == (metrics.Label.VALIDATION, ())


@pytest.mark.unit
@pytest.mark.assertion("REPRODUCE-1")
@pytest.mark.parametrize(
    ("words", "kept"),
    [
        (["--run-dir", "{run}/place", "--keys-dir", "{state}/keys/r1"], ("--run-dir", "place", "--keys-dir", "r1")),
        (
            ["--listing={run}/a/listing.json", "--prereg={home}/prereg.json"],
            ("--listing=a/listing.json", "--prereg=prereg.json"),
        ),
        (
            ["--location", "Czechia, CZ", "--offers", "offers.json"],
            ("--location", "Czechia, CZ", "--offers", "offers.json"),
        ),
    ],
    ids=["paths inside and outside the run's folder", "the same as options' = values", "words that name no path"],
)
def test_a_seed_s_words_name_no_path_of_the_machine_that_ran_it(tmp_path, words, kept):
    """The seed's words keep a path inside the run's folder relative to it and any other absolute path by its name,
    alone or as an option's `=` value, and leave a relative path and every other word alone. A path kept whole, or an
    `=` value missed, would publish the operator's home with the record."""
    run, state = tmp_path / "runs" / "r1", tmp_path / "state"
    given = [word.format(run=run, state=state, home=tmp_path) for word in words]

    assert runs.kept_words(given, run) == kept


@pytest.mark.unit
@pytest.mark.assertion("REPRODUCE-1")
def test_a_part_that_ended_short_keeps_its_reasons_from_the_run_s_folder(tmp_path):
    """A part that ended short with records that don't read keeps both reasons, its end archive's naming the run's
    folder resolved and its session's naming it as given, relative to that folder, when the folder is reached through
    a link whose target ends with the link's own path, as macOS's /private/var/x ends with /var/x. A reason kept whole,
    or cut at the given form inside the resolved one, would publish the operator's home with the record."""
    linked = tmp_path / "runs"
    target = Path(f"{tmp_path}/real{linked}")
    (target / "r1").mkdir(parents=True)
    linked.symlink_to(target)
    ring_dir = linked / "r1" / "ring"
    archive = f"no box samples read from {target}/r1/ring/parts/t0/records: gone"

    entry = short_of(ring_dir, PartAsked(name="t0", workload="w"), 5, ENDED_SHORT, "r1", None, why=(archive,))

    assert entry.check == (
        "no box samples read from ring/parts/t0/records: gone",
        "its records don't read (ring holds no session; run tools/ring-run setup there first)",
    )
