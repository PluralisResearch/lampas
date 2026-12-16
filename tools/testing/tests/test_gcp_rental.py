"""The box group on GCP spot boxes (`pluralis.testing.gcp_rental`) against the stand-in gcloud (`gcp_stand_in.py`),
the stand-in billing catalog (`conftest.py`), a local stand-in for GCP's capacity advisor, one for Cloudflare's trace
that sees this machine leave from 198.51.100.7, and the box run here through the stand-in ssh: the zone with room that
costs least among those the advisor scores alike, the zone it scores best before the cheapest, the machine asked for
from its own image at its own price, the machine keep's command line names, keep's setup on a box without a GPU, a
create's unknown outcome, a price read that fails, the guard read back, a revive with the time left, a wait that ends
on a stopped box, an exec whose box GCP stops mid-command, tools/land's end of a box GCP stopped before its script
started, through this package's CLI as a command, a destroy of its own box alone, one whose create never named it
and one that refuses after a revive, a run and a keep whose trace is lost once the box exists, and the refusals at the
command line. The catalog prices us-east4 alone, so us-east5 is passed over.
"""

import http.server
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast, override

import pytest

from pluralis.cli import gcp_prices
from pluralis.cli.box import Box
from pluralis.cli.deadline import Deadline
from pluralis.cli.gcp import CPU, G4, G4_GPU, Gcp, rfc3339
from pluralis.cli.gcp_prices import QUOTA_HEADER, GcpOffer
from pluralis.cli.provision import Order, Rental, offer_rule, read_record, write_record
from pluralis.cli.rental import PreconditionError
from pluralis.testing import devbox, gcp_rental, gpu_run, gpu_run_args, land_checks
from pluralis.testing.fixtures import GCP_BEARER, STAND_IN_PROJECT
from pluralis.testing.gcp_rental import GUARD_SLACK_S, GcpRenter

LABEL = "erfan-gpu-dev-1a2b3c4d"
OPERATOR = "198.51.100.7"
FIRST = "4000000000000000001"
TEAMMATES_VM = "4000000000000000999"
ZONES = ("us-east4-c", "us-east5-a", "us-east4-b")
# why: the words every call names, without which the stand-in gcloud refuses it
GCLOUD_WORDS = "--configuration=example --project=example-project --quiet"
# why: the create's flags that say which machine it makes, from which image, on how large a boot disk
MADE_BY = ("--machine-type=", "--image-family=", "--boot-disk-size=")
# why: the capacity advisor's scores for a zone a test sets none for, alike in every zone, so zones rank by price
ADVISED = {"obtainability": 0.9, "estimatedUptime": "3600s"}
LOW = {"obtainability": 0.1, "estimatedUptime": "60s"}
# why: tools/land runs the box group as a command found on PATH, so the command there runs this package's CLI under
# this interpreter, its destroy's listings 0 s apart, as the in-process tests pass pause_s=0.0
GPU_RUN = """#!{python}
import sys
from pluralis.cli.dispatch import main
from pluralis.testing import renters
renters.GCP_LIST_PAUSE_S = 0.0
sys.exit(main(sys.argv[1:]))
"""


class Trace(http.server.BaseHTTPRequestHandler):
    """A stand-in for Cloudflare's trace that sees every caller leave from OPERATOR."""

    def do_GET(self) -> None:
        body = f"fl=1\nip={OPERATOR}\nloc=XX\n".encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: object) -> None:
        return


class TraceOnce(Trace):
    """The trace that stops listening as it answers its first read, so every later connection is refused."""

    @override
    def do_GET(self) -> None:
        self.server.server_close()
        super().do_GET()


@dataclass
class Advisor:
    """The capacity advisor's stand-in: its URL, and the scores it answers a zone with, ADVISED for a zone `scores`
    doesn't name and 503 for one it names with None."""

    url: str = ""
    scores: dict[str, dict[str, object] | None] = field(default_factory=dict)


@pytest.fixture
def advisor() -> Iterator[Advisor]:
    """Compute Engine's capacity advisor on localhost, answering a request for one spot G4 or C4D with one zone its
    only target, at that zone's region's path, with the zone's scores; 400 to any other request, as GCP answers one
    it can't serve, and 401 to one without the stand-in gcloud's token or the stand-in project billed for its quota."""
    advisor = Advisor()

    class Capacity(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            targets = [target["zone"].removeprefix("zones/") for target in asked["distributionPolicy"]["zones"]]
            chosen = asked["instanceFlexibilityPolicy"]["instanceSelections"].values()
            region = targets[0].rsplit("-", 1)[0]
            served = (
                self.path == f"/compute/beta/projects/{STAND_IN_PROJECT}/regions/{region}/advice/capacity"
                and len(targets) == asked["size"] == 1
                and [selection["machineTypes"] for selection in chosen] in ([[G4.name]], [[CPU.name]])
                and asked["instanceProperties"]["scheduling"]["provisioningModel"] == "SPOT"
            )
            billed = (self.headers.get("Authorization"), self.headers.get(QUOTA_HEADER)) == (
                f"Bearer {GCP_BEARER}",
                STAND_IN_PROJECT,
            )
            scores = advisor.scores.get(targets[0], ADVISED)
            status = 401 if not billed else 400 if not served else 503 if scores is None else 200
            body = json.dumps({"recommendations": [{"scores": scores}]} if status == 200 else {}).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        @override
        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Capacity)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    advisor.url = f"http://127.0.0.1:{server.server_address[1]}/compute/beta"
    yield advisor
    server.shutdown()
    server.server_close()


@pytest.fixture
def trace_url() -> Iterator[str]:
    """The trace on localhost, its URL."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Trace)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/cdn-cgi/trace"
    server.shutdown()
    server.server_close()


@pytest.fixture
def trace_once() -> Iterator[str]:
    """The trace on localhost answering one read, as when this machine's network drops just after it, its URL."""
    server = http.server.HTTPServer(("127.0.0.1", 0), TraceOnce)
    threading.Thread(target=server.handle_request, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/cdn-cgi/trace"
    server.server_close()


@pytest.fixture
def renter(gcp_project: Path, catalog_url: str, advisor: Advisor, trace_url: str, tmp_path: Path) -> GcpRenter:
    """Erfan's renter through the stand-in gcloud, trying ZONES, its revive and its price read asking again at once,
    its prices kept under `tmp_path`, its capacity advice read from the stand-in advisor."""
    gcp = Gcp(cli=str(gcp_project / "gcloud"))
    return GcpRenter(
        gcp=gcp,
        owner="erfan",
        zones=ZONES,
        catalog_url=catalog_url,
        catalog_pause_s=0.0,
        prices_file=tmp_path / "prices.json",
        advice_url=advisor.url,
        trace_url=trace_url,
        revive_pause_s=0.01,
    )


def kept_offer(zone: str, usd_per_hour: float) -> GcpOffer:
    """A kept offer in `zone` whose machine costs `usd_per_hour`, its disk, address and egress at us-east4's prices."""
    return GcpOffer(
        zone=zone,
        instance_usd_per_hour=usd_per_hour,
        disk_usd_per_gib_month=0.1,
        address_usd_per_hour=0.005,
        egress_usd_per_gib=0.12,
    )


def order(run_dir: Path, commit: str, hours: float = 2.0, max_usd: float = 10.0) -> Order:
    """A kept box for two hours under a 10 USD ceiling unless told otherwise, with the least disk."""
    run_dir.mkdir(exist_ok=True)
    deadline = Deadline.after(hours)
    rule = offer_rule([G4_GPU], max_usd, deadline, disk_gb=64, download_gb=10.0, min_gpu_bytes={})
    return Order(
        label=LABEL,
        commit=commit,
        run_dir=run_dir,
        rule=rule,
        deadline=deadline,
        max_usd=max_usd,
        record={"kind": "kept"},
    )


def state(home: Path) -> dict[str, dict]:
    """The stand-in project's state now."""
    return json.loads((home / "state.json").read_text())


def changed(home: Path, **fields: object) -> None:
    """The stand-in project's state with `fields` set at its top level."""
    (home / "state.json").write_text(json.dumps(state(home) | fields))


def calls(home: Path, verb: str) -> list[list[str]]:
    """The stand-in's recorded calls that hold the word `verb`."""
    rows = [json.loads(line) for line in (home / "calls.jsonl").read_text().splitlines()]
    return [row for row in rows if verb in row]


def vm_creates(home: Path) -> list[list[str]]:
    """The stand-in's recorded VM creates."""
    return [call for call in calls(home, "create") if "instances" in call]


def rented(renter: GcpRenter, run_dir: Path, *, kept: bool = True) -> tuple[Rental, Box]:
    """A box rented in us-east4-b, the first zone with room by name, and brought up, its disk labelled: a kept box, or
    a run's when `kept` is false."""
    asked = order(run_dir, "HEAD")
    rental = renter.rent(asked if kept else replace(asked, record={}), lambda rental: rental)
    assert rental is not None
    box = renter.bring_up(rental)
    assert isinstance(box, Box)
    return rental, box


def shipped(repository: Path, home: Path, program: Path) -> str:
    """The commit an exec ships, the repository's second, whose tools/gpu-setup is the stand-in's, after the box's
    home `home` holds a checkout of the first, as keep leaves it."""
    subprocess.run(("git", "clone", "-q", str(repository), str(home / "work")), check=True)
    (repository / "tools").mkdir()
    (repository / "tools" / "gpu-setup").symlink_to(program)
    git = ("git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid")
    for step in (("add", "tools/gpu-setup"), ("commit", "-q", "-m", "the commit an exec ships")):
        subprocess.run((*git, *step), check=True)
    return subprocess.run(("git", "rev-parse", "HEAD"), check=True, capture_output=True, text=True).stdout.strip()


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-1")
def test_a_rental_takes_the_cheapest_zone_with_room_under_erfans_marks_and_a_stopping_guard(
    renter, gcp_project, tmp_path
):
    """us-east5, which the catalog prices no spot box in, is passed over; us-east4-b and us-east4-c cost the same and
    the capacity advisor scores them alike, so b goes first by name, its stockout moves the create to c, and the record
    names both. The VM carries createdby erfan, run and deadline, is spot, stops at a preemption and runs at most the
    time left before the deadline, and the rental's one rule admits ssh from the operator's address alone. A create
    that ignored a stockout would rent nothing; one with DELETE would lose the disk at a preemption; a rule open wider
    would admit strangers."""
    changed(gcp_project, stockouts=["us-east4-b"])
    asked = order(tmp_path / "run", "HEAD")
    started = time.time()

    rental = renter.rent(asked, lambda rental: rental)

    record = read_record(asked.run_dir)
    vm = state(gcp_project)["vms"][FIRST]
    run_s = int(vm["scheduling"]["maxRunDuration"]["seconds"])
    rule = state(gcp_project)["rules"][f"{LABEL}-op"]
    assert rental is not None
    assert [next(w for w in call if w.startswith("--zone=")) for call in vm_creates(gcp_project)] == [
        "--zone=us-east4-b",
        "--zone=us-east4-c",
    ]
    assert (rental.instance_id, record["instance"]) == (f"gcp:us-east4-c:{FIRST}", f"gcp:us-east4-c:{FIRST}")
    assert [refusal["zone"] for refusal in cast("list[dict[str, str]]", record["refused_creates"])] == ["us-east4-b"]
    assert vm["labels"] == {"createdby": "erfan", "run": LABEL, "deadline": str(asked.deadline.utc)}
    assert (vm["scheduling"]["provisioningModel"], vm["scheduling"]["instanceTerminationAction"]) == ("SPOT", "STOP")
    assert asked.deadline.utc - time.time() - 5 <= run_s <= asked.deadline.utc - started
    assert (rule["sourceRanges"], rule["targetTags"]) == ([f"{OPERATOR}/32"], [LABEL])


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-1")
@pytest.mark.parametrize(
    ("fields", "instance", "creates", "rules"),
    [
        ({"create_fails_after": "deadline exceeded"}, f"gcp:us-east4-b:{FIRST}", 1, [f"{LABEL}-op"]),
        ({"stockouts": ["us-east4-c", "us-east4-b"]}, None, 2, []),
    ],
    ids=["a-create-that-timed-out-after-making-its-vm", "no-zone-with-room"],
)
def test_a_create_whose_outcome_is_unknown_is_settled_by_the_vms_listed_under_its_labels(
    renter, gcp_project, tmp_path, fields, instance, creates, rules
):
    """A create that failed after GCP made its VM is the rental of that VM, found by its labels, never a second create
    beside it; when every zone refuses, nothing is rented and the rental's rule is deleted. A create that ignored the
    listing would leave a VM billing unrecorded; one that kept the rule would leave the operator admitted for good."""
    changed(gcp_project, **fields)

    rental = renter.rent(order(tmp_path / "run", "HEAD"), lambda rental: rental)

    assert (None if rental is None else rental.instance_id) == instance
    assert len(vm_creates(gcp_project)) == creates
    assert sorted(state(gcp_project)["rules"]) == rules


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-1")
@pytest.mark.parametrize(
    ("path", "zone", "said", "fresh"),
    [("/down-once", "us-east4-b", "reading again", True), ("/down", "us-east4-c", "2.0 h ago", False)],
    ids=["a-read-that-fails-once", "every-read-fails"],
)
def test_a_failed_price_read_is_read_again_then_zones_rank_by_the_prices_kept(
    renter, tmp_path, capsys, path, zone, said, fresh
):
    """Prices kept two hours earlier put us-east4-c below us-east4-b. A catalog read that fails is read again, and one
    that answers ranks the zones at its own prices, where b and c tie and b goes first by name, and keeps them; when
    every read fails, the zones rank by the kept prices, c first, and the line says their age. A rental that refused
    on a failed read would rent nothing while GCP had room; one that kept no prices would have none to fall back on."""
    kept = {"us-east4-c": kept_offer("us-east4-c", 1.0), "us-east4-b": kept_offer("us-east4-b", 2.0)}
    gcp_prices.record(renter.prices_file, kept, time.time() - 7200)
    started = time.time()

    rental = replace(renter, catalog_url=renter.catalog_url + path).rent(
        order(tmp_path / "run", "HEAD"), lambda rental: rental
    )

    read = gcp_prices.recorded(renter.prices_file)
    assert rental is not None
    assert rental.instance_id == f"gcp:{zone}:{FIRST}"
    assert said in capsys.readouterr().out
    assert read is not None
    assert (read[0] >= started) is fresh


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-1")
@pytest.mark.parametrize(
    ("scores", "zone"),
    [({}, "us-south1-a"), ({"us-south1-a": LOW}, "us-east4-c")],
    ids=["next-region-scored-alike", "next-region-scored-lower"],
)
def test_a_stockout_moves_the_create_to_the_next_region_before_the_next_zone_scored_alike(
    renter, advisor, gcp_project, tmp_path, scores, zone
):
    """A stockout holds a whole region, so once us-east4-b refuses for room the create tries us-south1-a, the next
    region's cheapest zone, before us-east4-c, which costs less, when the capacity advisor scores them alike; one it
    scores lower waits until after us-east4-c. Trying zones by price alone spent every try in the three cheap regions
    that stocked out together in each live keep; interleaving regions across scores would create in a zone the
    advisor expects GCP to preempt within a minute while a better zone was left."""
    prices = {"us-east4-b": 1.0, "us-east4-c": 1.0, "us-south1-a": 1.5}
    gcp_prices.record(renter.prices_file, {z: kept_offer(z, usd) for z, usd in prices.items()}, time.time())
    advisor.scores.update(scores)
    changed(gcp_project, stockouts=["us-east4-b"])
    spread = replace(renter, zones=tuple(prices), catalog_url=renter.catalog_url + "/down")

    rental = spread.rent(order(tmp_path / "run", "HEAD"), lambda rental: rental)

    assert rental is not None
    assert rental.instance_id == f"gcp:{zone}:{FIRST}"


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-1")
@pytest.mark.parametrize(
    ("scores", "zone", "chosen_by", "said"),
    [
        ({"us-east4-b": LOW}, "us-south1-a", {"obtainability": 0.9, "uptime_s": 3600.0}, "(obtainability 0.9, "),
        (
            {"us-east4-b": ADVISED | {"estimatedUptime": "600s"}},
            "us-south1-a",
            {"obtainability": 0.9, "uptime_s": 3600.0},
            "estimated uptime 3600 s)",
        ),
        (
            {"us-east4-b": None, "us-south1-a": LOW},
            "us-south1-a",
            {"obtainability": 0.1, "uptime_s": 60.0},
            "advice (us-east4-b: HTTP 503); they rank after every advised zone, by price",
        ),
        ({"us-east4-b": None, "us-south1-a": None}, "us-east4-b", None, "503); every zone ranks by price alone"),
    ],
    ids=["more-obtainable-before-cheaper", "longer-uptime-before-cheaper", "unadvised-after-advised", "advisor-down"],
)
def test_a_rental_tries_the_zone_gcps_capacity_advisor_scores_best_before_the_cheapest(  # noqa: PLR0913, PLR0917  # why: four fixtures and a row's four columns
    renter, advisor, tmp_path, capsys, scores, zone, chosen_by, said
):
    """us-east4-b costs 1.0 USD an hour and us-south1-a 1.5. The zone GCP's capacity advisor scores more obtainable is
    created in first, whatever its price, then at the same obtainability the one it expects to run longer, and the
    record and the renting line keep the scores it was chosen by; a zone whose advice doesn't read ranks after every
    advised zone, by price, and one line names it with why. A rental by price alone took the cheapest zone, where GCP
    preempted spot G4s minutes in; one that made up a score for an unadvised zone would try a zone nobody scored first;
    one that refused on a failed read would rent nothing while GCP had room."""
    prices = {"us-east4-b": 1.0, "us-south1-a": 1.5}
    gcp_prices.record(renter.prices_file, {z: kept_offer(z, usd) for z, usd in prices.items()}, time.time())
    advisor.scores.update(scores)
    spread = replace(renter, zones=tuple(prices), catalog_url=renter.catalog_url + "/down")

    rental = spread.rent(order(tmp_path / "run", "HEAD"), lambda rental: rental)

    assert rental is not None
    assert rental.instance_id == f"gcp:{zone}:{FIRST}"
    assert read_record(tmp_path / "run")["capacity_advice"] == chosen_by
    assert said in capsys.readouterr().out


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-8")
@pytest.mark.parametrize(
    ("words", "made", "gpus", "usd_per_hour"),
    [
        ([], ["g4-standard-48", "common-cu129-ubuntu-2404-nvidia-580", "114GB"], 1, 1.8314764),
        (["--machine", "c4d-highcpu-32"], ["c4d-highcpu-32", "ubuntu-2404-lts-amd64", "74GB"], 0, 0.7238860),
    ],
    ids=["no-machine-named", "c4d-highcpu-32"],
)
def test_keep_creates_the_machine_its_command_line_names_from_its_image_at_its_price(
    renter, gcp_project, tmp_path, words, made, gpus, usd_per_hour
):
    """The machine keep's command line names, a g4-standard-48 when --machine names none, is the one the renter it
    builds (`from_arguments`) creates, from its own image with that image's GB beside the 64 GB asked (50 for the CUDA
    image, 10 for Ubuntu's), and priced by hand at its own spot SKUs in us-east4: 48 vCPUs at 0.0181, 180 GiB at
    0.002177 and a card at 0.5527, or 32 vCPUs at 0.0182 and 64.42 GB (60 GiB) at 0.002, each with the disk at 0.10 a
    GiB-month and the address at 0.0025; the record counts its GPUs. A C4D keep that rented a G4, or a C4D created from
    the CUDA image, would fail or bill a card, its memory priced by the GiB would read 0.0088 USD/h low, and a record
    counting a GPU would set it up with CUDA's steps, which fail on a box with no card. gpu-run takes no catalog or
    trace address, so the renter reads the stand-ins the `renter` fixture reads, in its zones, its prices kept here."""
    argv = ["keep", "--owner", "erfan", "--max-usd", "10", "--hours", "2", "--run-dir", str(tmp_path / "run"), *words]
    named = gcp_rental.from_arguments(gpu_run_args.parse_arguments([*argv, "--gcloud", str(gcp_project / "gcloud")]))
    stand_ins = replace(
        named,
        zones=renter.zones,
        catalog_url=renter.catalog_url,
        trace_url=renter.trace_url,
        prices_file=renter.prices_file,
        advice_url=renter.advice_url,
    )

    rental = stand_ins.rent(order(tmp_path / "run", "HEAD"), lambda rental: rental)

    create = vm_creates(gcp_project)[-1]
    record = read_record(tmp_path / "run")
    assert rental is not None
    assert [word.split("=", 1)[1] for word in create if word.startswith(MADE_BY)] == made
    assert (record["gpus"], record["usd_per_hour"]) == (gpus, pytest.approx(usd_per_hour))


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-9")
def test_keep_holds_a_box_without_a_gpu_for_a_week(renter, gcp_project, tmp_path):
    """keep --machine c4d-highcpu-32 --hours 168 rents its box with a run duration of the week asked, so a hook box
    serves seven days before its guard stops it. With the 24-hour cap of a box with a GPU, the command line is refused
    and the hook pool must be replaced daily; with a run duration cut to a day, the box stops six days early."""
    argv = ["keep", "--owner", "erfan", "--max-usd", "130", "--hours", "168", "--machine", "c4d-highcpu-32"]
    args = gpu_run_args.parse_arguments(
        [*argv, "--run-dir", str(tmp_path / "run"), "--gcloud", str(gcp_project / "gcloud")]
    )
    named = gcp_rental.from_arguments(args)
    stand_ins = replace(
        named,
        zones=renter.zones,
        catalog_url=renter.catalog_url,
        trace_url=renter.trace_url,
        prices_file=renter.prices_file,
        advice_url=renter.advice_url,
    )
    week_s = 168 * 3600

    rental = stand_ins.rent(order(tmp_path / "run", "HEAD", args.hours, args.max_usd), lambda rental: rental)

    run_s = int(state(gcp_project)["vms"][FIRST]["scheduling"]["maxRunDuration"]["seconds"])
    assert rental is not None
    assert week_s - 60 <= run_s <= week_s


@pytest.mark.usefixtures("repository", "box_home")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-8")
@pytest.mark.parametrize(
    ("machine", "setup"),
    [(G4, ["tools/gpu-setup"]), (CPU, ["tools/gpu-setup", "--no-gpu"])],
    ids=["g4-standard-48", "c4d-highcpu-32"],
)
def test_keep_sets_a_box_without_a_gpu_up_without_cudas_steps(renter, tmp_path, machine, setup):
    """keep's setup (`devbox.set_up`) on a box whose record counts no GPU, a c4d-highcpu-32's, writes a script that
    ends in tools/gpu-setup --no-gpu, and on a g4-standard-48 one that ends in tools/gpu-setup with no word. Without
    the flag, every C4D's setup fails at CUDA's toolkit and keep destroys the box; with it on a G4, the CUDA kernels
    the gpu lane needs are never built. The script installs packages as root, so it must not run here: the rental's
    deadline has passed by the time its setup starts, so keep writes the script and sends nothing."""
    kept = replace(renter, machine=machine)
    rental, box = rented(kept, tmp_path / "run")
    deadline = cast("int", read_record(tmp_path / "run")["deadline"])

    devbox.set_up(kept, box, replace(rental, deadline=0.0), deadline, waits=(5.0, 0.0))

    script = (tmp_path / "run" / devbox.SETUP_FILE).read_text(encoding="utf-8")
    assert script.splitlines()[-1].split() == setup


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-1")
def test_every_failed_price_read_with_no_prices_kept_rents_nothing(renter, gcp_project, tmp_path):
    """With every catalog read failing and no prices kept on this machine, nothing is ranked, so nothing is rented and
    the refusal names the missing prices, rather than a create at a price nobody read."""
    down = replace(renter, catalog_url=renter.catalog_url + "/down")

    with pytest.raises(PreconditionError, match="no earlier prices are kept"):
        down.rent(order(tmp_path / "run", "HEAD"), lambda rental: rental)

    assert vm_creates(gcp_project) == []


@pytest.mark.usefixtures("repository", "box_home")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-2")
@pytest.mark.parametrize(
    ("scheduling", "disk_labels", "refused"),
    [
        ({}, None, None),
        ({"instanceTerminationAction": "DELETE"}, None, "its termination action is DELETE, not STOP"),
        ({"late_s": GUARD_SLACK_S + 3600}, None, "not by the deadline"),
        ({}, {}, "its boot disk: its createdby label reads None"),
    ],
    ids=["armed", "deleted-at-a-preemption", "ends-past-the-deadline", "an-unlabelled-disk"],
)
def test_work_reaches_a_box_only_once_gcp_shows_its_stopping_guard(
    renter, gcp_project, tmp_path, scheduling, disk_labels, refused
):
    """Before any work, the box's ssh answers and GCP shows it spot, stopped at a preemption, ending no later than its
    deadline and the slack its start takes (an hour past that is refused), and its boot disk carries the rental's
    labels; a box that reads back otherwise is refused by name, so it is destroyed rather than billed past its
    deadline or left with a disk no watcher reads as Erfan's."""
    rental, box = rented(renter, tmp_path / "run")
    deadline = read_record(rental.run_dir)["deadline"]
    project = state(gcp_project)
    late = {"terminationTimestamp": rfc3339(deadline + scheduling.pop("late_s"))} if "late_s" in scheduling else {}
    project["vms"][FIRST]["scheduling"] |= scheduling
    project["vms"][FIRST]["resourceStatus"]["scheduling"] |= late
    if disk_labels is not None:
        project["disks"][f"us-east4-b/{LABEL}"]["labels"] = disk_labels
    changed(gcp_project, **project)

    word = renter.ready(box, rental, deadline, ssh_wait_s=5.0, guard_wait_s=0.0)

    assert (word is None, refused is None or refused in str(word)) == (refused is None, True)


@pytest.mark.usefixtures("repository", "box_home")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-3")
@pytest.mark.parametrize(
    ("refusals", "left_s", "starts", "revived"),
    [(0, 3600, 1, True), (1, 3600, 2, True), (0, -60, 0, False)],
    ids=["preempted", "preempted-and-refused-for-room-once", "preempted-past-its-deadline"],
)
def test_a_stopped_box_is_started_again_with_only_the_time_left_before_its_deadline(
    renter, gcp_project, tmp_path, refusals, left_s, starts, revived
):
    """A box GCP stopped is started again when a command reaches it before its deadline, its run duration first set
    to the time left, since a start re-arms the whole duration, and a start refused for room is asked again; past the
    deadline it stays stopped. A revive with the whole duration would bill past the deadline; one past it would bill
    a box nobody asked for."""
    rented(renter, tmp_path / "run")
    project = state(gcp_project)
    project["vms"][FIRST]["status"] = "TERMINATED"
    changed(gcp_project, vms=project["vms"], start_refusals=refusals)
    deadline = time.time() + left_s

    reached = renter.reached(f"gcp:us-east4-b:{FIRST}", LABEL, tmp_path / "run", deadline=deadline)

    durations = [
        int(w.split("=")[1].removesuffix("s"))
        for c in calls(gcp_project, "set-scheduling")
        for w in c
        if "max-run" in w
    ]
    assert isinstance(reached, Box) is revived
    assert len(calls(gcp_project, "start")) == starts
    assert all(left_s - 5 <= seconds <= left_s for seconds in durations)
    assert bool(durations) is revived


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-3")
@pytest.mark.parametrize(
    ("status", "waits"),
    [("RUNNING", True), ("STOPPING", False), ("TERMINATED", False), (None, False)],
    ids=["running", "stopping", "stopped", "gone"],
)
def test_a_wait_on_a_script_ends_once_gcp_shows_its_box_stopped(renter, gcp_project, tmp_path, status, waits):
    """A rental's time left reads 0 once GCP shows its box stopping, stopped or gone, so a script's poll on a
    preempted box ends at once instead of asking a dead address until the deadline, hours later."""
    rental = renter.rent(order(tmp_path / "run", "HEAD"), lambda rental: rental)
    assert rental is not None
    vms = state(gcp_project)["vms"]
    if status is None:
        del vms[FIRST]
    else:
        vms[FIRST]["status"] = status
    changed(gcp_project, vms=vms)

    left_s = renter.watched(rental).left_s()

    assert (left_s > 0) is waits


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-3")
def test_a_failed_read_of_a_boxs_state_is_said_once_with_its_reason_and_the_login_command(
    renter, gcp_project, tmp_path, capsys
):
    """A watch whose reads of its box's state fail, as every gcloud call does once the login lapses, counts the box
    running, since a failed read shows no stop, and says why once, with the command that renews the login. Unsaid, an
    exec on a box whose login lapsed polls a dead address to its deadline, up to 24 h on a G4, with no line saying why;
    said at every read, it repeats each minute of that wait."""
    rental = renter.rent(order(tmp_path / "run", "HEAD"), lambda rental: rental)
    assert rental is not None
    (gcp_project / "faults.json").write_text(
        json.dumps({"*": [1, "ERROR: (gcloud.compute.instances.list) Reauthentication failed"]})
    )
    watch = renter.stop_watch(rental.instance_id, rental.label)
    capsys.readouterr()

    first = watch()
    # why: a watch reads at most STOP_LOOK_S apart; moving its last read back that far lets the second read now
    watch.seen_at -= gcp_rental.STOP_LOOK_S
    second = watch()

    said = capsys.readouterr().out
    assert (first, second, said.count("Reauthentication failed"), "auth login" in said) == (False, False, 1, True)


@pytest.mark.usefixtures("repository", "box_home")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-2")
@pytest.mark.parametrize(
    ("vast_id", "said"),
    [
        (None, "its guard stops it at its deadline, and its disk bills until you destroy it"),
        (61000002, "its guard destroys it at its deadline"),
    ],
    ids=["gcp", "vast"],
)
def test_a_kept_boxs_line_says_what_its_providers_guard_does_at_its_deadline(renter, tmp_path, capsys, vast_id, said):
    """keep's line for a kept box says what its guard does at the deadline: GCP's stops it, its disk billing until a
    destroy deletes it, and vast's destroys it. An operator told that a GCP box's guard destroys it leaves the box
    stopped past its deadline, its disk billing with nothing left to end it."""
    rental, box = rented(renter, tmp_path / "run")
    kept = rental if vast_id is None else replace(rental, instance_id=vast_id)
    capsys.readouterr()

    devbox.report_kept(box, kept, int(time.time()) + 3600)

    assert said in capsys.readouterr().out


@pytest.mark.usefixtures("repository", "box_home")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-3")
@pytest.mark.parametrize(
    ("left_s", "preempted"), [(3600.0, True), (-60.0, False)], ids=["before-its-deadline", "past-its-deadline"]
)
def test_a_run_whose_box_gcp_stopped_leaves_the_box_and_its_disk(
    renter, gcp_project, tmp_path, capsys, left_s, preempted
):
    """A run whose box GCP stopped mid-script, its script killed by the stop with status 143, is left with exit 3
    and its VM kept for attach, rather than read as a lane that failed and destroyed with its environment; its record
    says preempted, in us-east4-b, only when the stop came before the deadline, which tools/land answers with a new
    rental, since past it the stop is the guard's, which a new rental would meet again. The line that leaves it says
    its guard stops it and its disk bills until a destroy: the vast wording, that the guard destroys it, would tell the
    operator a left GCP box ends its own bill."""
    rental, box = rented(renter, tmp_path / "run")
    vms = state(gcp_project)["vms"]
    vms[FIRST]["status"] = "TERMINATED"
    changed(gcp_project, vms=vms)
    stopped = replace(renter.watched(rental), deadline=time.monotonic() + left_s)

    exit_status = gpu_run.torn_down(renter, stopped, gpu_run.Seen(box=box, lane=143), pause_s=0.0)

    record = read_record(rental.run_dir)
    out = capsys.readouterr().out
    assert exit_status == 3
    assert FIRST in state(gcp_project)["vms"]
    assert (record["state"], record["zone"], "preempted_utc" in record) == ("left", "us-east4-b", preempted)
    assert ("its guard stops it" in out, "its disk bills" in out, "guard destroys" in out) == (True, True, False)


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("LAND-2")
def test_tools_land_ends_a_box_gcp_stopped_before_its_script_started_and_rents_again(
    renter, gcp_project, tmp_path, monkeypatch, cli_name
):
    """A box GCP stopped before run recorded its script's start, here during the ssh wait, is left marked preempted
    with no script stage, which proves the script never started; tools/land ends it through gpu-run's destroy
    --no-results, its VM deleted and its record destroyed, and rents the lane again. attach refuses such a record, so a
    landing that sent it there exited 4 naming attach, a remedy that refuses again, while GCP's guard only stops the
    box, whose disk bills until someone deletes it."""
    rental, _ = rented(renter, tmp_path / "run", kept=False)
    vms = state(gcp_project)["vms"]
    vms[FIRST]["status"] = "TERMINATED"
    changed(gcp_project, vms=vms)
    gpu_run.torn_down(renter, renter.watched(rental), gpu_run.Seen(), pause_s=0.0)
    checkout, command = tmp_path / "checkout", tmp_path / "bin" / cli_name
    for folder in (checkout, command.parent):
        folder.mkdir()
    command.write_text(GPU_RUN.format(python=sys.executable), encoding="utf-8")
    command.chmod(0o755)
    monkeypatch.setenv("PATH", f"{command.parent}{os.pathsep}{os.environ['PATH']}")
    options = land_checks.GpuOptions(owner="erfan", max_usd=2.0, hours=1.0, gpus=())

    ended = land_checks.attached(checkout, rental.run_dir, options)

    record = read_record(rental.run_dir)
    assert (ended, FIRST in state(gcp_project)["vms"], record["state"]) == (None, False, "destroyed")


@pytest.mark.model
@pytest.mark.assertion("GPURUN-3")
def test_an_exec_whose_box_gcp_stops_mid_command_ends_pending_and_leaves_the_box_stopped(
    renter, gcp_project, repository, program, box_home, tmp_path
):
    """An exec on a kept box that GCP stops mid-command, as it stops a spot box it preempts, after which the box
    answers no call, ends with exit 3 at the first poll that fails, its exec pending and the VM stopped with its disk,
    neither started again nor deleted, so the next exec reruns it there. The exec's poll asked the address it started
    with until the box's deadline, up to 24 h on a G4."""
    rental, _ = rented(renter, tmp_path / "run")
    write_record(rental.run_dir, read_record(rental.run_dir) | {"state": "kept"})
    commit = shipped(repository, box_home, program)
    stop = f'"$STAND_IN_GCP/gcloud" compute instances stop {FIRST} --zone=us-east4-b {GCLOUD_WORDS}'
    words = ["sh", "-c", f'{stop} && echo 2 > "$HOME/drops" && sleep 20']

    exit_status = gpu_run.main(["exec", "--run-dir", str(rental.run_dir), "--commit", commit, "--", *words])

    execs = devbox.exec_history(read_record(rental.run_dir), rental.run_dir)
    assert exit_status == 3
    assert [(entry["exec"], entry["state"]) for entry in execs] == [(1, "pending")]
    assert state(gcp_project)["vms"][FIRST]["status"] == "TERMINATED"


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-4")
@pytest.mark.parametrize(
    ("run_label", "gone"), [(LABEL, True), ("teammate-run", False)], ids=["its-own-vm", "a-vm-relabelled-another-run"]
)
def test_destroy_deletes_its_own_vm_by_id_and_its_rule_and_nothing_else(
    renter, gcp_project, tmp_path, run_label, gone
):
    """destroy reads the VM's name and labels back, deletes it by its numeric id and then the rental's rule; a VM whose
    run label reads as another's is left alone with its rule, and a teammate's VM is never touched."""
    rented(renter, tmp_path / "run")
    vms = state(gcp_project)["vms"]
    vms[FIRST]["labels"]["run"] = run_label
    changed(gcp_project, vms=vms)

    left = renter.destroy(f"gcp:us-east4-b:{FIRST}", LABEL, pause_s=0.0)

    after = state(gcp_project)
    assert (left is None, FIRST not in after["vms"], f"{LABEL}-op" not in after["rules"]) == (gone, gone, gone)
    assert TEAMMATES_VM in after["vms"]


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-4")
@pytest.mark.parametrize("vm_left", [True, False], ids=["a-vm-its-record-never-named", "no-vm"])
def test_destroy_of_a_create_that_never_named_its_vm_finds_it_by_its_labels(renter, gcp_project, tmp_path, vm_left):
    """A record a killed create left with no instance is settled by the VMs GCP lists under its labels: the one found
    is deleted, and with none found nothing is left; either way the rental's rule is deleted and a teammate's VM is
    untouched. A destroy that refused such a record would leave the VM billing with no command to end it."""
    run_dir = tmp_path / "run"
    renter.rent(order(run_dir, "HEAD"), lambda rental: rental)
    write_record(run_dir, {k: v for k, v in read_record(run_dir).items() if k != "instance"} | {"state": "creating"})
    vms = state(gcp_project)["vms"]
    if not vm_left:
        del vms[FIRST]
    changed(gcp_project, vms=vms)
    down = gpu_run_args.parse_arguments(
        ["destroy", "--run-dir", str(run_dir), "--gcloud", str(gcp_project / "gcloud")]
    )

    exit_status = gpu_run.destroy_left(down, pause_s=0.0)

    after = state(gcp_project)
    assert exit_status == 0
    assert FIRST not in after["vms"]
    assert f"{LABEL}-op" not in after["rules"]
    assert TEAMMATES_VM in after["vms"]


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-4")
def test_destroy_under_another_gcp_project_than_the_rentals_is_refused_and_leaves_the_box(
    renter, gcp_project, tmp_path, monkeypatch, capsys
):
    """A destroy whose GCP_PROJECT names another project than the rental's exits 2 with a line naming the variable and
    leaves the VM and its rule, and the record names no project. A destroy that looked in the other project would find
    no VM there and count a box that still bills as destroyed."""
    run_dir = tmp_path / "run"
    renter.rent(order(run_dir, "HEAD"), lambda rental: rental)
    monkeypatch.setenv("GCP_PROJECT", "another-project")

    exit_status = gpu_run.main(["destroy", "--run-dir", str(run_dir), "--gcloud", str(gcp_project / "gcloud")])

    after = state(gcp_project)
    assert (exit_status, FIRST in after["vms"], f"{LABEL}-op" in after["rules"]) == (2, True, True)
    assert "refused: GCP_PROJECT names another account than the boxes were rented under" in capsys.readouterr().out
    assert "example-project" not in json.dumps(read_record(run_dir))


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-4")
def test_destroy_records_the_boxs_spend_at_its_rental_price(renter, gcp_project, tmp_path):
    """GCP bills no VM by itself, so destroy records the spend as the hours since the create at the rental's price:
    a box created an hour ago at us-east4-b's price records about that price. A destroy that recorded nothing would end
    every GCP box with no dollar figure in its record."""
    run_dir = tmp_path / "run"
    renter.rent(order(run_dir, "HEAD"), lambda rental: rental)
    write_record(run_dir, read_record(run_dir) | {"created_utc": time.time() - 3600.0, "download_gb": 0.0})
    down = gpu_run_args.parse_arguments(
        ["destroy", "--run-dir", str(run_dir), "--gcloud", str(gcp_project / "gcloud")]
    )

    exit_status = gpu_run.destroy_left(down, pause_s=0.0)

    record = read_record(run_dir)
    assert exit_status == 0
    assert record["spend_usd"] == pytest.approx(record["usd_per_hour"], rel=0.01)


@pytest.mark.usefixtures("repository", "box_home")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-4")
@pytest.mark.parametrize(
    ("status", "stops"), [("TERMINATED", 1), ("RUNNING", 0)], ids=["a-box-it-started-again", "a-running-box"]
)
def test_a_refused_destroy_leaves_the_box_stopped_or_running_as_it_found_it(
    renter, gcp_project, tmp_path, status, stops
):
    """destroy of a kept box GCP had stopped starts it to fetch a pending exec's out/, and when the box holds no pack
    of it and the destroy refuses, the box is stopped again with its disk; a box it found running stays running. A
    refused destroy that left the started box running would bill the GPU until the guard, up to 48 hours."""
    rental, _ = rented(renter, tmp_path / "run")
    pending = [{"exec": 1, "commit": "HEAD", "command": ["true"], "state": "whole", "status": 0}]
    write_record(rental.run_dir, read_record(rental.run_dir) | {"execs": pending})
    vms = state(gcp_project)["vms"]
    vms[FIRST]["status"] = status
    changed(gcp_project, vms=vms)

    exit_status = gpu_run.destroy_left(gpu_run_args.parse_arguments(["destroy", "--run-dir", str(rental.run_dir)]))

    assert exit_status == 3
    assert state(gcp_project)["vms"][FIRST]["status"] == status
    assert len(calls(gcp_project, "stop")) == stops


@pytest.mark.model
@pytest.mark.assertion("GPURUN-5")
@pytest.mark.parametrize(
    ("command", "words", "said"),
    [
        ("keep", ["--gpus", "2"], "a GCP box holds one RTX PRO 6000 S"),
        ("keep", ["--skip-host", "7"], "--skip-host names vast hosts"),
        ("keep", ["--gpu", "RTX 5090"], "a GCP box's GPU is the RTX PRO 6000 S"),
        ("keep", ["--provider", "vast", "--zone", "us-east4-c"], "--zone names GCP zones"),
        ("keep", ["--provider", "vast", "--machine", "c4d-highcpu-32"], "--machine names GCP machines"),
        ("run", ["--machine", "c4d-highcpu-32"], "the gpu lane needs a GPU and a c4d-highcpu-32 has none"),
        ("keep", ["--machine", "c4d-highcpu-32", "--gpu", "RTX PRO 6000 S"], "a c4d-highcpu-32 has no GPU"),
        ("keep", ["--machine", "c4d-highcpu-32", "--profile"], "--profile runs NVIDIA's profilers"),
        ("keep", ["--hours", "24.5"], "is more than 24, the longest a box with a GPU runs"),
        ("keep", ["--provider", "vast", "--hours", "24.5"], "is more than 24, the longest a box with a GPU runs"),
        (
            "keep",
            ["--machine", "c4d-highcpu-32", "--hours", "168.5"],
            "is more than 168 hours, the longest any box runs",
        ),
    ],
    ids=[
        "two-gpus",
        "a-vast-host",
        "another-card",
        "a-zone-on-vast",
        "a-machine-on-vast",
        "the-gpu-lane-without-a-gpu",
        "a-card-without-a-gpu",
        "a-profile-without-a-gpu",
        "a-g4-past-a-day",
        "a-vast-box-past-a-day",
        "a-c4d-past-a-week",
    ],
)
def test_a_rental_its_provider_cant_give_is_refused_at_parse(tmp_path, capsys, command, words, said):
    """GCP is the default and a G4 box has one RTX PRO 6000 S and no vast host, vast has no zones or machines, a
    c4d-highcpu-32 has no GPU for the gpu lane, a card or NVIDIA's profilers, and a box with a GPU runs at most a day
    and one without at most a week, so each of these is refused at parse with exit 2 before anything is read or rented,
    rather than renting a box that isn't asked, one whose setup fails, or a G4 whose guard bills a week."""
    argv = [command, "--owner", "erfan", "--max-usd", "5", "--hours", "1", "--run-dir", str(tmp_path / "run"), *words]

    with pytest.raises(SystemExit, match="2"):
        gpu_run.main(argv)

    assert said in capsys.readouterr().err


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-5")
def test_a_lapsed_gcp_login_rents_nothing_and_says_how_to_renew_it(gcp_project, tmp_path, capsys):
    """keep on the default provider whose gcloud login lapsed exits 2, makes no VM and no rule, and its line says
    nothing was rented and names the login command, so the operator renews it rather than looks for a box."""
    (gcp_project / "faults.json").write_text(
        json.dumps({"*": [1, "ERROR: (gcloud.config.get) Reauthentication failed"]})
    )
    argv = ["keep", "--owner", "erfan", "--max-usd", "5", "--hours", "1", "--run-dir", str(tmp_path / "run")]

    exit_status = gpu_run.main([*argv, "--gcloud", str(gcp_project / "gcloud")])

    out = capsys.readouterr().out
    assert exit_status == 2
    assert "nothing was rented" in out
    assert "auth login" in out
    assert vm_creates(gcp_project) == []
    assert calls(gcp_project, "firewall-rules") == []


@pytest.mark.usefixtures("repository")
@pytest.mark.model
@pytest.mark.assertion("GPURUN-7")
@pytest.mark.parametrize(
    "after_the_rent",
    [
        lambda renter, rental: gpu_run.teardown_after_run(renter, rental, pause_s=0.0),
        lambda renter, rental: devbox.settle(renter, rental, gpu_run.recorded_deadline(rental), pause_s=0.0),
    ],
    ids=["run", "keep"],
)
def test_a_trace_lost_once_the_box_exists_ends_in_the_destroy_of_the_box_nothing_reached(
    renter, gcp_project, tmp_path, trace_once, after_the_rent
):
    """run and keep read this machine's address again as they bring their new box up, to admit the network the laptop
    is on now; a trace that answered the rent's read and can't be reached then ends the steps in the teardown, which
    destroys the box and its rule, since nothing reached it, and exits 1. The refusal used to skip the teardown, so the
    command exited 2, "nothing rented", with the VM billing until its guard, up to 48 hours later."""
    renting = replace(renter, trace_url=trace_once)

    exit_status = renting.rent(order(tmp_path / "run", "HEAD"), lambda rental: after_the_rent(renting, rental))

    after = state(gcp_project)
    assert exit_status == 1
    assert (FIRST in after["vms"], f"{LABEL}-op" in after["rules"]) == (False, False)
    assert read_record(tmp_path / "run")["state"] == "destroyed"
