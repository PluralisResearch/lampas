"""The decisions of the gpu lane's operator command without a network (RENTAL-1 to RENTAL-4, RENTAL-10 and
RENTAL-19): which offer it rents, for one GPU or for the count a rule names, whether an instance is the one it created,
whether a run's results arrived whole, whether they show the lane passing on the commit, and what vast's invoice says a
rental cost.

The offer records keep the fields and values of a vast.ai search record of an RTX 5090 host, recorded for the
network study, with its address replaced by a documentation one (RFC 5737); its host's rental of the machine ends at
1792335600 (2026-10-18T15:00:00Z), and the rule's deadline is before it. The instance records keep the fields of
`vastai show instance`, and the invoice is vast's reply for a V4 Flash checkpoint run's rental. Every expected value is
written by hand.
"""

import hashlib
import html
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest

from pluralis.cli.rental import (
    MANIFEST,
    NESTED,
    LabelError,
    OfferRefusal,
    OfferRule,
    OfferRuleError,
    choose,
    copy_problems,
    invoice,
    label_refusal,
    measurement_problems,
    rental_label,
    run_problems,
)

# why: a one-dollar ceiling over one hour for a run that downloads the setup's 10 GB, on a GPU of 31.5 GiB at least,
# just under the recorded RTX 5090's 32,607 MiB (31.84 GiB), so reading vast's MiB as 10^6 bytes would refuse it
RULE = OfferRule(
    gpu_names=frozenset({"RTX 5090"}),
    min_gpu_bytes={"RTX 5090": 63 * 2**29},
    max_usd=1.0,
    hours=1.0,
    download_gb=10.0,
    min_cuda=13.0,
    min_disk_gb=64.0,
    min_reliability=0.98,
    min_download_mbit=500.0,
    max_usd_per_download_gb=0.02,
    min_end_date=1_792_000_000.0,
    skip_hosts=frozenset({579888}),
)
OFFER = {
    "id": 52190818,
    "machine_id": 144963,
    "host_id": 406325,
    "gpu_name": "RTX 5090",
    "num_gpus": 1,
    "gpu_ram": 32607,
    "compute_cap": 1200,
    "cuda_max_good": 13.0,
    "driver_version": "580.105.08",
    "dph_total": 0.46898148148148144,
    "disk_space": 434.0,
    "reliability2": 0.9978408,
    "inet_down": 601.4,
    "inet_down_cost": 0.005208333333333333,
    "verification": "verified",
    "rentable": True,
    "rented": False,
    "direct_port_count": 98,
    "geolocation": "South Korea, KR",
    "public_ipaddr": "203.0.113.7",
    "end_date": 1792335600.0,
}
COMMIT = "856798ee722099e6eec7560f67641aee7a396c2a"
OTHER_COMMIT = "ac7b65f0000000000000000000000000000000aa"
LABEL = "erfan-gpu-lane-1a2b3c4d"
INSTANCE = {"id": 31337001, "label": LABEL, "actual_status": "running", "public_ipaddr": "198.51.100.23"}


def offer(**changes: object) -> dict[str, object]:
    """The recorded offer with fields changed, or removed where the change is None."""
    return {key: value for key, value in (OFFER | changes).items() if value is not None}


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-1")
@pytest.mark.parametrize(
    ("record", "reason"),
    [
        pytest.param(offer(gpu_name="RTX 4090"), OfferRefusal.GPU, id="another-gpu"),
        pytest.param(offer(num_gpus=2), OfferRefusal.GPU_COUNT, id="two-gpus"),
        pytest.param(offer(gpu_ram=24564), OfferRefusal.GPU_MEMORY, id="24-gib-under-a-31-5-gib-floor"),
        pytest.param(offer(gpu_ram=None), OfferRefusal.MALFORMED, id="no-gpu-memory-field"),
        pytest.param(offer(gpu_ram=float("nan")), OfferRefusal.MALFORMED, id="gpu-memory-not-a-number"),
        pytest.param(offer(gpu_ram=float("inf")), OfferRefusal.MALFORMED, id="gpu-memory-past-what-json-holds"),
        pytest.param(offer(dph_total=float("inf")), OfferRefusal.MALFORMED, id="price-past-what-json-holds"),
        pytest.param(offer(gpu_ram=1e308), OfferRefusal.MALFORMED, id="gpu-memory-whose-bytes-no-float-holds"),
        pytest.param(offer(disk_space=10**400), OfferRefusal.MALFORMED, id="disk-an-integer-past-every-float"),
        pytest.param(offer(dph_total=-0.47), OfferRefusal.MALFORMED, id="price-below-zero"),
        pytest.param(offer(verification="unverified"), OfferRefusal.UNVERIFIED, id="unverified-host"),
        pytest.param(offer(rented=True), OfferRefusal.UNAVAILABLE, id="rented-already"),
        pytest.param(offer(cuda_max_good=12.8), OfferRefusal.DRIVER, id="driver-runs-cuda-12-8-only"),
        pytest.param(offer(dph_total=1.02), OfferRefusal.PRICE, id="above-the-hourly-ceiling"),
        pytest.param(offer(dph_total=0.95), OfferRefusal.TRANSFER, id="hourly-within-the-ceiling-download-past-it"),
        pytest.param(offer(disk_space=40.0), OfferRefusal.DISK, id="40-gb-of-disk"),
        pytest.param(offer(reliability2=0.9), OfferRefusal.RELIABILITY, id="unreliable-host"),
        pytest.param(offer(inet_down=120.0), OfferRefusal.DOWNLOAD, id="slow-download"),
        pytest.param(offer(inet_down_cost=0.05), OfferRefusal.DOWNLOAD_PRICE, id="dear-download"),
        pytest.param(offer(direct_port_count=0), OfferRefusal.NO_DIRECT_PORT, id="no-direct-port"),
        pytest.param(offer(host_id=579888), OfferRefusal.SKIPPED_HOST, id="host-the-operator-skips"),
        pytest.param(
            offer(end_date=1_791_999_999.0), OfferRefusal.ENDS_EARLY, id="host-rental-ends-before-the-deadline"
        ),
        pytest.param(offer(end_date=None), OfferRefusal.MALFORMED, id="no-end-date-field"),
        pytest.param(offer(host_id=None), OfferRefusal.MALFORMED, id="no-host-field"),
        pytest.param(offer(cuda_max_good=None), OfferRefusal.MALFORMED, id="no-cuda-field"),
        pytest.param(offer(dph_total="0.47"), OfferRefusal.MALFORMED, id="price-as-text"),
        pytest.param(offer(rentable=1), OfferRefusal.MALFORMED, id="rentable-as-a-number"),
    ],
)
def test_an_offer_that_breaks_one_criterion_is_never_rented(record, reason):
    """An offer failing one criterion of the rule, the recorded RTX 5090 offer with one field changed, is passed over
    for that reason and nothing is chosen. A filter that let a host whose driver runs only CUDA 12.8 through would
    rent a box where the CUDA 13 build cannot run, one that read a price given as text would rent above the ceiling,
    and one that let a host whose rental ends a second before the deadline through would rent a box the host stops
    first, where no guard can destroy it. At 0.95 USD an hour the hourly price fits the one-dollar ceiling, but the
    setup's 10 GB of download at 0.0052 USD a GB (0.052 USD) takes the run to 1.002 USD, so a rule that priced the
    hours alone would rent past it."""
    choice = choose([record], RULE)
    assert (choice.offer, dict(choice.refused)) == (None, {reason: 1})


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-1")
def test_the_cheapest_passing_offer_is_chosen_then_the_more_reliable_host():
    """Among passing offers the cheapest is rented, and at one price the more reliable host is rented. Offer 3 at
    0.40 USD an hour is refused for its driver, offers 2 and 4 tie at 0.48, and 4's host is the more reliable. A
    choice by another order rents dearer or flakier boxes."""
    records = [
        offer(id=1, dph_total=0.62),
        offer(id=2, dph_total=0.48, reliability2=0.990),
        offer(id=3, dph_total=0.40, cuda_max_good=12.9),
        offer(id=4, dph_total=0.48, reliability2=0.995),
    ]
    choice = choose(records, RULE)
    assert choice.offer is not None
    assert (choice.offer.offer_id, dict(choice.refused)) == (4, {OfferRefusal.DRIVER: 1})


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-1")
def test_the_offer_whose_run_costs_least_is_chosen_its_download_included():
    """Over a one-hour run that downloads 10 GB, offer 1 at 0.48 USD an hour and 0.0156 USD a downloaded GB costs
    0.636 USD and offer 2 at 0.50 and 0.0026 costs 0.526, so offer 2 is rented although its hour is dearer. A choice
    by the hourly price alone rents the run that costs more."""
    records = [
        offer(id=1, dph_total=0.48, inet_down_cost=0.015625),
        offer(id=2, dph_total=0.50, inet_down_cost=0.0026041666666666665),
    ]
    choice = choose(records, RULE)
    assert choice.offer is not None
    assert choice.offer.offer_id == 2


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-1")
def test_a_run_that_sends_data_never_rents_an_offer_whose_upload_price_is_unknown():
    """Under a rule whose run sends 10 GB, as a ring's stage sends its frames, offer 1 at 0.47 USD an hour gives no
    upload price and is passed over for it, and offer 2 at 0.50 and 0.005 USD a GB up, 0.602 USD in all, is rented. A
    rule that read a missing upload price as free would rent offer 1, whose bill for what it sends no ceiling holds."""
    records = [offer(id=1), offer(id=2, dph_total=0.50, inet_up_cost=0.005)]

    choice = choose(records, replace(RULE, upload_gb=10.0))

    assert (choice.offer.offer_id if choice.offer else None, dict(choice.refused)) == (
        2,
        {OfferRefusal.UPLOAD_PRICE: 1},
    )


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-1")
def test_each_offer_is_held_to_the_memory_its_own_gpu_needs():
    """A rule naming the RTX 5090 at 31.5 GiB and the RTX 4090 at 21 GiB, each GPU's card holding its own headroom,
    passes over a 24,564 MiB RTX 5090 at 0.40 USD an hour for its memory and rents the 24,564 MiB RTX 4090 at 0.48.
    One floor for every GPU named rents neither at the larger floor, and at the smaller rents the cheaper RTX 5090,
    which cannot hold what its own card needs."""
    rule = replace(
        RULE,
        gpu_names=frozenset({"RTX 5090", "RTX 4090"}),
        min_gpu_bytes={"RTX 5090": 63 * 2**29, "RTX 4090": 21 * 2**30},
    )
    records = [
        offer(id=1, gpu_name="RTX 5090", gpu_ram=24564, dph_total=0.40),
        offer(id=2, gpu_name="RTX 4090", gpu_ram=24564, dph_total=0.48),
    ]
    choice = choose(records, rule)
    assert choice.offer is not None
    assert (choice.offer.offer_id, dict(choice.refused)) == (2, {OfferRefusal.GPU_MEMORY: 1})


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-19")
@pytest.mark.parametrize(
    ("record", "reason"),
    [
        pytest.param(offer(), OfferRefusal.GPU_COUNT, id="one-gpu-under-two"),
        pytest.param(offer(num_gpus=4), OfferRefusal.GPU_COUNT, id="four-gpus-over-two"),
        pytest.param(
            offer(num_gpus=2, gpu_ram=24564), OfferRefusal.GPU_MEMORY, id="two-24-gib-gpus-under-a-31-5-gib-floor"
        ),
    ],
)
def test_a_rule_of_two_gpus_passes_over_another_count_and_holds_each_gpu_to_its_floor(record, reason):
    """Under a rule of two GPUs an offer of one GPU or of four is passed over for its count, and an offer of two
    24,564 MiB GPUs for its memory under the 31.5 GiB floor, although the two hold 48 GiB together, since vast gives
    one GPU's memory and a stage runs on one GPU. A count check that let one GPU through rents a box the run cannot
    spread over, and a floor held to the box's whole memory rents GPUs that cannot hold a stage."""
    choice = choose([record], replace(RULE, gpus=2))
    assert (choice.offer, dict(choice.refused)) == (None, {reason: 1})


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-19")
def test_a_rule_of_two_gpus_rents_an_offer_of_two():
    """Under a rule of two GPUs the recorded offer as a host of two RTX 5090s is rented; a count check that still held
    every offer to one GPU passes it over."""
    choice = choose([offer(num_gpus=2)], replace(RULE, gpus=2))
    assert (None if choice.offer is None else choice.offer.gpus, dict(choice.refused)) == (2, {})


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-19")
@pytest.mark.parametrize(
    "gpus",
    [0, -1, 1.5, True, 10**400],
    ids=["zero", "negative", "fractional", "bool", "past-the-largest-float"],
)
def test_a_rule_of_no_whole_gpu_count_is_refused_by_name(gpus):
    """An offer rule whose GPU count is not an integer from 1 to the largest float is refused by name when it is
    built: zero or fewer asks the search for a box with no GPU, 1.5 for part of one, and True is a flag taken for a
    count of one. A count checked only for a finite number above zero lets 1.5 and True through, and converting
    10**400 to a float for that check raises OverflowError, which the command's refusal never catches."""
    with pytest.raises(OfferRuleError, match="rule's gpus cannot be"):
        replace(RULE, gpus=gpus)


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-2")
@pytest.mark.parametrize(
    ("record", "ours"),
    [
        pytest.param(INSTANCE, True, id="this-rentals-id-and-whole-label"),
        pytest.param(INSTANCE | {"label": "erfan-gpu-lane-0badc0de"}, False, id="another-rental-of-the-same-owner"),
        pytest.param(INSTANCE | {"label": "erfan-gpu-lane"}, False, id="the-label-without-its-nonce"),
        pytest.param(INSTANCE | {"label": "sam-vast-h100x1"}, False, id="a-teammates-box"),
        pytest.param(INSTANCE | {"label": None}, False, id="no-label"),
        pytest.param(INSTANCE | {"id": 31337002}, False, id="another-instance-id"),
        pytest.param([INSTANCE], False, id="not-one-record"),
    ],
)
def test_only_the_instance_with_this_rentals_id_and_whole_label_counts_as_ours(record, ours):
    """An instance is this rental's only when its id and its whole label, nonce included, are the ones the rental
    recorded. A check by the label's prefix would destroy the owner's other rentals, and one that took a missing
    label as ours would destroy a teammate's box."""
    assert (label_refusal(record, instance_id=31337001, label=LABEL) is None) is ours


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-2")
@pytest.mark.parametrize(
    ("owner", "nonce"),
    [
        pytest.param("Erfan", "1a2b3c4d", id="owner-in-capitals"),
        pytest.param("erfan-x", "1a2b3c4d", id="owner-holding-a-hyphen"),
        pytest.param("erfan", "1a2b3c4", id="nonce-of-seven-digits"),
        pytest.param("erfan", "1A2B3C4D", id="nonce-in-capitals"),
    ],
)
def test_a_label_that_would_not_name_its_owner_alone_is_refused(owner, nonce):
    """The label is `<owner>-gpu-lane-<nonce>` from a lowercase owner without a hyphen and eight hex digits. An
    owner holding a hyphen makes one owner's labels another's prefix, and a short nonce makes two rentals share a
    label."""
    with pytest.raises(LabelError, match="a rental label's"):
        rental_label(owner, "gpu-lane", nonce)


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-2")
def test_a_label_from_a_valid_owner_purpose_and_nonce_joins_them():
    """The label the create call carries is exactly `<owner>-<purpose>-<nonce>`, which the label check compares
    whole; a label built otherwise would never match the instance the rental made."""
    assert rental_label("erfan", "gpu-lane", "1a2b3c4d") == LABEL


def results(folder: Path, files: dict[str, bytes], manifest: str | None = None) -> Path:
    """A results folder holding `files` and a manifest of them as sha256sum writes it, or `manifest` as given."""
    folder.mkdir()
    for name, data in files.items():
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_bytes(data)
    lines = [f"{hashlib.sha256(data).hexdigest()}  {name}" for name, data in files.items()]
    (folder / MANIFEST).write_text("\n".join(lines) + "\n" if manifest is None else manifest, encoding="utf-8")
    return folder


LANE_RESULT = b'{"status": "pass", "reason": "", "git": {"head": "%s", "dirty": false}}' % COMMIT.encode()
LANE_LOG = b"== facts\nGPU COMMIT %s\n== pytest\n42 passed\n" % COMMIT.encode()
# why: the result a profiled run's lane wrote on a box that refused the performance counters, cut to what is read
REFUSED_PROFILE = (
    b'{"status": "infrastructure_error", "reason": "", "git": {"head": "%s", "dirty": false}, "steps": ['
    b'{"name": "pytest", "status": "pass", "message": "", "report_only": false}, '
    b'{"name": "kernels", "status": "infrastructure_error", "message": "not run: performance counters not permitted", '
    b'"report_only": false}]}' % COMMIT.encode()
)
WHOLE = {"gpu.json": LANE_RESULT, "gpu-lane.log": LANE_LOG}


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-3")
def test_a_copy_whose_every_listed_file_has_its_digest_is_whole(tmp_path):
    """Every file the box's manifest lists arrived with its SHA-256, a stored frame payload in the record's payload
    folder among them, so the copy is proven and the box may go; a check that refused a whole copy would leave every
    box billing."""
    assert copy_problems(results(tmp_path / "out", WHOLE | {f"{NESTED}/received-decode.bin": b"\x00"})) == []


def change_a_byte(folder: Path) -> None:
    """One byte of the lane's result changed after the box wrote its manifest."""
    (folder / "gpu.json").write_bytes(LANE_RESULT.replace(b"pass", b"Pass"))


def lose_the_log(folder: Path) -> None:
    """The lane's log, which the manifest lists, never arrived."""
    (folder / "gpu-lane.log").unlink()


def lose_the_manifest(folder: Path) -> None:
    """The manifest never arrived."""
    (folder / MANIFEST).unlink()


def empty_the_manifest(folder: Path) -> None:
    """The manifest arrived empty."""
    (folder / MANIFEST).write_text("", encoding="utf-8")


def garble_the_manifest(folder: Path) -> None:
    """A byte that isn't UTF-8 joined the manifest, as a write into a folder while it's copied off a box leaves it."""
    with (folder / MANIFEST).open("ab") as manifest:
        manifest.write(b"\xff\n")


def change_a_payload(folder: Path) -> None:
    """One byte of a stored frame payload, in the record's one nested folder, changed after the box's manifest."""
    (folder / NESTED / "received-decode.bin").write_bytes(b"\x01")


def name_another_folder(folder: Path) -> None:
    """The manifest names a file in a folder of the record other than its payload folder."""
    (folder / MANIFEST).write_text(f"{'0' * 64}  other/record.json\n", encoding="utf-8")


def name_a_file_outside(folder: Path) -> None:
    """The manifest names a file outside the results folder."""
    (folder / MANIFEST).write_text(f"{'0' * 64}  ../escape.json\n", encoding="utf-8")


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-3")
@pytest.mark.parametrize(
    ("change", "named"),
    [
        pytest.param(change_a_byte, "gpu.json", id="one-byte-changed-after-the-manifest"),
        pytest.param(lose_the_log, "gpu-lane.log", id="a-listed-file-missing"),
        pytest.param(lose_the_manifest, MANIFEST, id="no-manifest"),
        pytest.param(empty_the_manifest, MANIFEST, id="an-empty-manifest"),
        pytest.param(garble_the_manifest, MANIFEST, id="a-manifest-byte-that-isnt-utf-8"),
        pytest.param(name_a_file_outside, MANIFEST, id="a-name-outside-the-folder"),
        pytest.param(change_a_payload, f"{NESTED}/received-decode.bin", id="a-stored-payload-changed"),
        pytest.param(name_another_folder, MANIFEST, id="a-name-in-another-folder"),
    ],
)
def test_a_copy_not_proven_whole_keeps_the_box(tmp_path, change, named):
    """A copy with a changed byte, a stored frame payload changed, a listed file missing, no manifest, an empty
    manifest, a manifest holding a byte that isn't UTF-8, or one naming a file outside the folder or in a folder other
    than the payloads' is not proven whole, and the problem names the file. A check that passed any of them would
    destroy the box holding the only good copy of a result, and one that raised on a byte it can't read would stop the
    command reading the copy before it kept or ended the box."""
    folder = results(tmp_path / "out", WHOLE | {f"{NESTED}/received-decode.bin": b"\x00"})
    change(folder)
    problems = copy_problems(folder)
    assert len(problems) == 1
    assert named in problems[0]


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-4")
@pytest.mark.parametrize(
    ("files", "verdict"),
    [
        pytest.param(WHOLE, [], id="passed-on-the-commit"),
        pytest.param(WHOLE | {"gpu.json": LANE_RESULT.replace(b'"pass"', b'"fail"')}, ["status"], id="lane-failed"),
        pytest.param(
            WHOLE | {"gpu.json": REFUSED_PROFILE},
            ["; steps not passed: kernels infrastructure_error not run: performance counters not permitted"],
            id="profile-step-refused-by-the-box",
        ),
        pytest.param(WHOLE | {"gpu.json": LANE_RESULT.replace(b"false", b"true")}, ["changed tree"], id="dirty-tree"),
        pytest.param(
            WHOLE | {"gpu.json": LANE_RESULT.replace(COMMIT.encode(), OTHER_COMMIT.encode())},
            ["changed tree"],
            id="another-commit",
        ),
        pytest.param(WHOLE | {"gpu-lane.log": b"== pytest\n42 passed\n"}, ["GPU COMMIT"], id="no-commit-line"),
        pytest.param({"gpu-lane.log": LANE_LOG}, ["gpu.json"], id="no-lane-result"),
        pytest.param(WHOLE | {"gpu.json": b"not json"}, ["gpu.json"], id="result-not-json"),
    ],
)
def test_the_results_show_a_passing_lane_only_on_the_commit_that_ran(tmp_path, files, verdict):
    """The copied results show the gpu lane passing on the commit only with a passing result whose git head is the
    commit on an unchanged tree and a `GPU COMMIT <commit>` line in the lane's log. A verdict that read another
    commit's pass, or a pass without the commit line, would let a pull request claim a GPU run it never had."""
    problems = run_problems(results(tmp_path / "out", files), COMMIT)
    assert len(problems) == len(verdict)
    assert all(word in problem for word, problem in zip(verdict, problems, strict=True))


def as_json(records: Mapping[str, object]) -> dict[str, str]:
    """Each record as the JSON text a test passes to `record_testsuite_property`."""
    return {name: json.dumps(record) for name, record in records.items()}


def checkpoint_record(properties: dict[str, str]) -> bytes:
    """A checkpoint step's JUnit record whose test suite holds `properties`, as pytest's `record_testsuite_property`
    writes them."""
    listed = "".join(
        f'<property name="{name}" value="{html.escape(value, quote=True)}" />' for name, value in properties.items()
    )
    suite = f'<testsuite name="pytest" tests="1"><properties>{listed}</properties></testsuite>'
    return f'<?xml version="1.0" encoding="utf-8"?><testsuites>{suite}</testsuites>'.encode()


# why: the three stages' records of a V4 Flash measuring run, each with the excess its stage took, by hand
MEASURED = {f"mem-1[stage-{stage}]": {"peak_reserved": 1, "excess": 3_300_249_152} for stage in range(3)}
# why: the names a V4 Flash run's verdict expects, its three stages' MEM-1 records
STAGES = tuple(MEASURED)
# why: what a commit's checkpoint step records when it does not measure: the load and the kernels, no excess
UNMEASURED = {"flash-stage-load[stage-0]": {"gpu_resident_gib": 48.2}, "kernel-1-real[stage-0]": {"cases": 690}}


@pytest.mark.unit
@pytest.mark.assertion("HEADROOM-2")
@pytest.mark.parametrize(
    ("record", "verdict"),
    [
        pytest.param(checkpoint_record(as_json(MEASURED)), [], id="every-stage-measured"),
        pytest.param(
            checkpoint_record(as_json(UNMEASURED)), ["for 0 of the run's 3"], id="a-commit-whose-step-measures-nothing"
        ),
        pytest.param(
            checkpoint_record(as_json({name: MEASURED[name] for name in ("mem-1[stage-0]", "mem-1[stage-1]")})),
            ["for 2 of the run's 3"],
            id="the-tail-unmeasured",
        ),
        pytest.param(
            checkpoint_record(as_json({name: {"peak_reserved": 1} for name in MEASURED})),
            ["for 0 of the run's 3"],
            id="records-without-an-excess",
        ),
        pytest.param(
            checkpoint_record(as_json({name: {"excess": True} for name in MEASURED})),
            ["for 0 of the run's 3"],
            id="an-excess-that-is-no-number",
        ),
        pytest.param(
            checkpoint_record(as_json({f"q{name}": value for name, value in MEASURED.items()})),
            ["for 0 of the run's 3"],
            id="another-models-records",
        ),
        pytest.param(
            checkpoint_record(as_json(MEASURED) | {"mem-1[stage-1]": '{"excess": 3300249152'}),
            ["for 2 of the run's 3"],
            id="a-record-that-is-no-json",
        ),
        pytest.param(
            checkpoint_record(as_json(MEASURED) | {"mem-1[stage-2]": "{}"} | {"mem-1[stage-99]": '{"excess": 1}'}),
            ["for 2 of the run's 3", "no stage of the run's cut"],
            id="a-stage-outside-the-cut-in-the-tails-place",
        ),
        pytest.param(
            checkpoint_record(as_json(MEASURED) | {"mem-1[stage-3]": '{"peak_reserved": 1}'}),
            ["no stage of the run's cut"],
            id="every-stage-and-a-record-outside-the-cut",
        ),
        pytest.param(b"not a junit record", ["for 0 of the run's 3"], id="not-xml"),
        pytest.param(None, ["for 0 of the run's 3"], id="no-checkpoint-record"),
    ],
)
def test_a_measuring_runs_results_must_record_the_excess_of_every_stage(tmp_path, record, verdict):
    """A measuring run of V4 Flash's three stages shows a measurement only when its checkpoint step's JUnit record
    holds a MEM-1 property with a whole-number excess for exactly the stages of its cut. A commit whose step records
    its load and its kernels and no excess, a tail left unmeasured, records without an excess or with one that is no
    number, another clause's records, a stage's record cut off before its JSON ends, a file that is not XML and no file
    at all each show what they measured short of three; a record of a stage outside the cut, in the tail's place or
    beside the three, is named. A verdict that read the lane's pass alone would report a run that measured nothing as
    a measuring run, and one that counted records passed three whichever stages they named."""
    files = {} if record is None else {"gpu-checkpoint.xml": record}
    problems = measurement_problems(results(tmp_path / "out", files), "MEM-1", STAGES)
    assert len(problems) == len(verdict)
    assert all(words in problem for words, problem in zip(verdict, problems, strict=True))


# why: vast's reply to `vastai show invoices --only_charges --instance_label <label> --raw` for the rental of a V4
# Flash checkpoint run (instance 58320932), as saved
FLASH_INVOICE: list[dict[str, object]] = [
    {
        "amount": "2.252",
        "description": "Instance 58320932 GPU  charge:    hours * $/hr",
        "instance_id": 58320932,
        "quantity": "1.609",
        "rate": "1.4000",
        "timestamp": 1793318400,
        "type": "charge",
    },
    {
        "amount": "0.112",
        "description": "Instance 58320932 storage charge: hours * $/hr",
        "instance_id": 58320932,
        "quantity": "1.609",
        "rate": "0.0694",
        "timestamp": 1793318400,
        "type": "charge",
    },
    {
        "amount": "0.448",
        "description": "Instance 58320932 download charge",
        "instance_id": 58320932,
        "quantity": "172.000",
        "rate": "0.003",
        "timestamp": 1793318400,
        "type": "charge",
    },
    {
        "amount": "0.003",
        "description": "Instance 58320932 upload charge",
        "instance_id": 58320932,
        "quantity": "0.664",
        "rate": "0.004",
        "timestamp": 1793318400,
        "type": "charge",
    },
]
FLASH_CHARGES = {"GPU charge": 2.252, "download charge": 0.448, "storage charge": 0.112, "upload charge": 0.003}


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-10")
def test_the_invoice_of_a_rental_is_the_sum_of_its_instances_charges():
    """vast's saved invoice for the V4 Flash rental gives each charge by its kind and their total, 2.252 + 0.112 +
    0.448 + 0.003 = 2.815 USD, the spend of record against gpu-run's estimate of 2.38. A reading that dropped the
    download line, the one the estimate missed, would report 2.367."""
    found = invoice(FLASH_INVOICE, 58320932)
    assert not isinstance(found, str)
    assert (dict(found.charges), found.total_usd) == (FLASH_CHARGES, 2.815)


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-10")
@pytest.mark.parametrize(
    ("reply", "named"),
    [
        pytest.param(FLASH_INVOICE, "no charge for instance 58020251", id="charges-of-another-instance-only"),
        pytest.param([], "no charge for instance 58020251", id="nothing-posted-yet"),
        pytest.param({"invoices": []}, "not a list", id="not-a-list"),
    ],
)
def test_an_invoice_without_the_instances_charges_gives_no_total(reply, named):
    """A reply that lists no charge for the rental's own instance, a teammate's or one not posted yet, gives no total
    and says why, so another instance's spend is never recorded as this rental's."""
    found = invoice(reply, 58020251)
    assert isinstance(found, str)
    assert named in found


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-10")
@pytest.mark.parametrize(
    "amount",
    [pytest.param("n/a", id="text"), pytest.param(0.448, id="a-number-not-text"), pytest.param(None, id="missing")],
)
def test_an_invoice_with_a_charge_it_cannot_read_gives_no_total(amount):
    """A charge of the instance whose amount is not vast's text of a number of USD makes the invoice give no total, so
    a total that left that charge out is never recorded as what the rental cost."""
    lines = [*FLASH_INVOICE[:2], FLASH_INVOICE[2] | {"amount": amount}, FLASH_INVOICE[3]]
    found = invoice(lines, 58320932)
    assert isinstance(found, str)
    assert "holds no amount in USD" in found


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-1")
@pytest.mark.parametrize("gpu_ram", [float("nan"), 1e308], ids=["not-a-number", "bytes-past-every-float"])
def test_a_record_with_a_number_no_rule_can_read_is_passed_over_and_the_search_goes_on(gpu_ram):
    """An offer whose GPU memory is NaN, as a provider's record can hold it, or a finite 1e308 MiB, whose bytes no
    float holds, is passed over as malformed and the next offer is rented. Converting either to a count of bytes
    raised out of the search, so one bad record stopped every later offer from being considered."""
    choice = choose([offer(id=1, gpu_ram=gpu_ram), offer(id=2)], RULE)
    assert choice.offer is not None
    assert (choice.offer.offer_id, dict(choice.refused)) == (2, {OfferRefusal.MALFORMED: 1})


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-12")
@pytest.mark.parametrize("field", ["max_usd", "hours"])
@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")], ids=["zero", "negative", "nan", "inf"])
def test_a_rule_whose_ceiling_or_hours_would_switch_it_off_is_refused(field, value):
    """An offer rule whose spend ceiling or hours is zero, below zero, NaN or infinite is refused by name when it is
    built. Zero hours drops the hourly price from the ceiling, a negative value lets a dearer offer pass, and NaN or
    infinity bounds nothing, so each would let an offer through that the ceiling exists to refuse."""
    with pytest.raises(OfferRuleError, match=f"rule's {field} cannot be"):
        replace(RULE, **{field: value})
