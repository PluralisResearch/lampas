"""The ring plan's reader refuses a plan it cannot serve before any box is touched (PLAN-1), and the driver refuses a
workload that holds no request to serve before it either (BENCH-6).

Every plan here is written by hand in the plan file's format, from one valid plan of the tiny V4, a cross-box ring's
whose stages the laptop starts through its mailbox, with one field changed per case.
"""

import json
from pathlib import Path

import msgspec
import pytest

from pluralis.cli.plan import PlanError, StagePlan, read_plan, socket_address
from pluralis.cli.remote import TailStage
from pluralis.cli.workload import RepeatedRequestError
from pluralis.testing import bench
from pluralis.testing.bench import EmptyWorkloadError


def stage(role: str) -> dict[str, object]:
    return {
        "checkout": "/root/work",
        "record_dir": f"/root/ring/{role}",
        "bind": "127.0.0.1:41871",
        "advertise": "203.0.113.7:41871",
        "device": "cuda:0",
        "checkpoint_folder": "/root/checkpoint",
    }


def plan(**changes: object) -> dict[str, object]:
    valid: dict[str, object] = {
        "model_id": "deepseek-v4-tiny",
        "layers": 8,
        "partition": [["head", 0, 3], ["body", 3, 5], ["tail", 5, 8]],
        "prefill_chunk_positions": 16,
        "mailbox": "/root/ring/mailbox",
        "stages": [stage("head"), stage("body")],
        "tail": {"bind": "127.0.0.1:41872", "device": "cuda", "checkpoint_folder": "/root/checkpoint"},
    }
    return valid | changes


def written(tmp_path: Path, document: dict[str, object]) -> Path:
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@pytest.mark.unit
@pytest.mark.assertion("PLAN-1")
@pytest.mark.parametrize(
    ("partition", "before_tail"),
    [
        ([["head", 0, 3], ["body", 3, 5], ["tail", 5, 8]], ["head", "body"]),
        ([["head", 0, 2], ["body-1", 2, 4], ["body-2", 4, 6], ["tail", 6, 8]], ["head", "body-1", "body-2"]),
    ],
    ids=["three-stages", "four-stages"],
)
def test_a_plan_names_each_stages_box_device_and_checkpoint_folder(tmp_path, partition, before_tail):
    """The valid plan of three stages, and one of four, gives the head its folders, addresses, device and checkpoint
    folder, each stage before the tail its record folder in ring order, the mailbox, and the tail its bind, device and
    checkpoint folder, as written. A reader that drops a field, swaps two stages or takes a fixed count of them
    fails."""
    read = read_plan(written(tmp_path, plan(partition=partition, stages=[stage(role) for role in before_tail])))
    head, *_ = read.stages
    assert [stage.record_dir for stage in read.stages] == [f"/root/ring/{role}" for role in before_tail]
    assert (read.mailbox, read.key_dir) == ("/root/ring/mailbox", None)
    assert head == StagePlan(
        checkout="/root/work",
        record_dir="/root/ring/head",
        bind="127.0.0.1:41871",
        advertise="203.0.113.7:41871",
        device="cuda:0",
        checkpoint_folder="/root/checkpoint",
    )
    assert read.tail_stage() == TailStage(bind="127.0.0.1:41872", device="cuda", checkpoint_folder="/root/checkpoint")


@pytest.mark.unit
@pytest.mark.assertion("PLAN-1")
@pytest.mark.parametrize(
    ("changes", "adapter", "ports"),
    [({}, "tls", [(41871,), (41871, 41872), (41872, 41871)]), ({"transport": "quic"}, "quic", [(), (), ()])],
    ids=["tls-by-default", "quic"],
)
def test_a_plans_transport_reaches_every_stage_and_its_boxs_sampler(tmp_path, changes, adapter, ports):
    """A plan naming no transport runs TLS and one naming QUIC runs QUIC: each stage before the tail starts on that
    adapter and the tail serves on it, and each box's sampler lists the TCP connections on the port its stage binds and
    the one it dials its successor at, the successor's advertised port or else its bound one, once each; on QUIC, none,
    since ss lists TCP's alone. A plan that dropped its transport, or sampled another stage's ports, would start a
    stage on the wrong adapter or record none of its connections."""
    read = read_plan(written(tmp_path, plan(**changes)))
    before = [read.stage_on(index, "box.example", 22) for index in range(len(read.stages))]
    assert [stage.adapter for stage in before] + [read.tail_stage().adapter] == [adapter] * 3
    assert [stage.ports for stage in before] + [read.sampled_ports(len(read.stages))] == ports


# why: a one-box ring's stage, which its driver starts over ssh to its own box
def on_box(role: str, host: str) -> dict[str, object]:
    return stage(role) | {"host": host, "ssh_port": 22}


@pytest.mark.unit
@pytest.mark.assertion("PLAN-2")
@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.2", "::1", "localhost"], ids=str)
def test_a_one_box_plan_starts_its_stages_over_ssh_to_its_own_box(tmp_path, host):
    """A plan with a key folder whose stages before the tail sit on the driver's own box, by any loopback address or
    its name, gives each its ssh address for the driver's own launch. A reader that refused loopback by one spelling
    would refuse the one-box ring `tools/gpu-run exec` serves."""
    document = plan(mailbox=None, key_dir="/root/ring/keys", stages=[on_box("head", host), on_box("body", host)])

    read = read_plan(written(tmp_path, document))

    assert [(remote.host, remote.ssh_port) for remote in read.remote_stages()] == [(host, 22), (host, 22)]


@pytest.mark.unit
@pytest.mark.assertion("PLAN-2")
@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"mailbox": None}, "neither or both"),
        ({"key_dir": "/root/ring/keys"}, "neither or both"),
        ({"stages": [on_box("head", "127.0.0.1"), stage("body")]}, "stages 0 give an ssh address"),
        (
            {"mailbox": None, "key_dir": "/root/ring/keys", "stages": [on_box("head", "203.0.113.7"), stage("body")]},
            "stage 0 names 203.0.113.7, which isn't the driver's own box",
        ),
        (
            {"mailbox": None, "key_dir": "/root/ring/keys", "stages": [on_box("head", "127.example.com")] * 2},
            "stage 0 names 127.example.com",
        ),
        (
            {"mailbox": None, "key_dir": "/root/ring/keys", "stages": [on_box("head", "::1"), stage("body")]},
            "stage 1 gives no ssh address",
        ),
    ],
    ids=[
        "neither",
        "both",
        "a-mailbox-stage-with-an-ssh-address",
        "a-key-to-another-box",
        "a-name-that-only-starts-like-loopback",
        "a-key-stage-with-no-ssh-address",
    ],
)
def test_a_plan_whose_stages_cant_start_or_would_take_a_key_to_another_box_is_refused(tmp_path, changes, match):
    """A plan naming neither or both of a mailbox and a key folder, a mailbox plan whose stage gives an ssh address,
    and a key-folder plan whose stage names a box other than the driver's own, or no ssh address, is refused by name
    before the driver touches a file. A reader that let a key-folder plan name another box would have the driver on
    the tail hold a key to it, which the threat model forbids."""
    with pytest.raises(PlanError, match=match):
        read_plan(written(tmp_path, plan(**changes)))


@pytest.mark.unit
@pytest.mark.assertion("PLAN-1")
@pytest.mark.parametrize(
    "partition",
    [
        [["head", 0, 3], ["body", 4, 5], ["tail", 5, 8]],
        [["head", 0, 4], ["body", 3, 5], ["tail", 5, 8]],
        [["head", 0, 3], ["body", 3, 5], ["tail", 5, 7]],
        [["head", 0, 3], ["body", 3, 3], ["tail", 3, 8]],
    ],
    ids=["gap", "overlap", "short-of-the-layers", "empty-cut"],
)
def test_a_partition_that_does_not_cover_the_layers_in_order_is_refused(tmp_path, partition):
    """Cuts with a gap, an overlap, an end short of the model's eight layers, or a cut holding no layer would give a
    ring that skips or repeats a layer, so the plan is refused by name."""
    with pytest.raises(PlanError, match="does not cover"):
        read_plan(written(tmp_path, plan(partition=partition)))


@pytest.mark.unit
@pytest.mark.assertion("PLAN-1")
def test_a_plan_whose_stages_before_the_tail_are_not_one_a_cut_is_refused(tmp_path):
    """Three cuts with one stage before the tail would leave the body with no box, so the plan is refused by name."""
    with pytest.raises(PlanError, match="take 2 stages before the tail, not 1"):
        read_plan(written(tmp_path, plan(stages=[stage("head")])))


@pytest.mark.unit
@pytest.mark.assertion("PLAN-1")
@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"stages": [on_box("head", "127.0.0.1") | {"ssh_port": 0}, stage("body")]}, "ssh_port"),
        ({"stages": [stage("head") | {"device": "mps"}, stage("body")]}, "device"),
        ({"tail": {"bind": "127.0.0.1:41872", "relay": True}}, "relay"),
        ({"layers": 1}, "layers"),
        ({"prefill_chunk_positions": 0}, "prefill_chunk_positions"),
        ({"partition": [["../victim", 0, 3], ["body", 3, 5], ["tail", 5, 8]]}, r"partition\[0\]\[0\]"),
        ({"partition": [["/etc", 0, 3], ["body", 3, 5], ["tail", 5, 8]]}, r"partition\[0\]\[0\]"),
        ({"stages": [stage("head") | {"record_dir": "/root/ring/../../etc"}, stage("body")]}, "record_dir"),
        (
            {"stages": [stage("head") | {"record_dir": "/root/ring/head; touch /tmp/pwned"}, stage("body")]},
            "record_dir",
        ),
        ({"stages": [stage("head") | {"record_dir": "ring/head"}, stage("body")]}, "record_dir"),
        ({"stages": [stage("head") | {"checkout": "/root/$(id)"}, stage("body")]}, "checkout"),
        ({"key_dir": "/root/ring keys"}, "key_dir"),
        ({"stages": [on_box("head", "head.box;id"), stage("body")]}, "host"),
        ({"transport": "udp"}, "transport"),
    ],
    ids=[
        "port-zero",
        "unserved-device",
        "unknown-field",
        "too-few-layers",
        "no-prefill-chunk",
        "node-id-climbing-out",
        "node-id-absolute",
        "record-folder-climbing-out",
        "record-folder-with-shell-text",
        "record-folder-relative",
        "checkout-with-a-substitution",
        "key-folder-with-a-space",
        "host-with-shell-text",
        "unknown-transport",
    ],
)
def test_a_plan_field_outside_its_range_is_refused_by_name(tmp_path, changes, match):
    """A port of 0, a device no backend computes on, a field the plan does not know, a model of fewer layers than a
    ring's fewest stages need and no prefill chunk are each refused naming the field, before any box is touched; so are
    a node id that is not the manifest's identifier, which names a stage's folder, a folder on a box with a dot step,
    shell text, a space or no leading slash, and a host with shell text, since each goes into a path here or a root
    shell's command on a box, and a transport no declaration names, which no stage's `--adapter` takes."""
    with pytest.raises(msgspec.ValidationError, match=match):
        read_plan(written(tmp_path, plan(**changes)))


@pytest.mark.unit
@pytest.mark.assertion("PLAN-1")
def test_a_plan_whose_node_id_climbs_out_is_refused_before_the_driver_touches_a_file(tmp_path):
    """The driver given a plan whose head's node id is ../../victim, which from the run's ring folder names a folder
    beside the run's own, refuses it at the plan, so the stage script already at that path stays as it was and no
    output folder is made. A reader that let the id through would have the driver write the stage's script there."""
    victim = tmp_path / "out" / "victim"
    victim.mkdir(parents=True)
    (victim / "stage.sh").write_text("kept\n", encoding="utf-8")
    climbing = plan(partition=[["../../victim", 0, 3], ["body", 3, 5], ["tail", 5, 8]])
    workload = tmp_path / "workload.jsonl"
    workload.write_text("", encoding="utf-8")
    command = ["run", "--plan", str(written(tmp_path, climbing)), "--workload", str(workload)]

    with pytest.raises(msgspec.ValidationError, match=r"partition\[0\]\[0\]"):
        bench.main([*command, "--out", str(tmp_path / "out" / "run"), "--draft-length", "3"])

    kept = (victim / "stage.sh").read_text(encoding="utf-8")
    assert (kept, (tmp_path / "out" / "run").exists()) == ("kept\n", False)


@pytest.mark.unit
@pytest.mark.assertion("PLAN-1")
def test_a_plan_that_names_a_stage_twice_is_refused_before_the_driver_makes_a_folder(tmp_path):
    """A partition whose head and body cuts both name head, each cut and the coverage valid, is refused naming the
    repeated id before the driver makes its output folder or starts a stage. A reader that let it through would give
    the two remote stages one record folder here, so one stage's script, history and record would take the other's."""
    twice = plan(partition=[["head", 0, 3], ["head", 3, 5], ["tail", 5, 8]])
    workload = tmp_path / "workload.jsonl"
    workload.write_text("", encoding="utf-8")
    command = ["run", "--plan", str(written(tmp_path, twice)), "--workload", str(workload)]

    with pytest.raises(PlanError, match="names head more than once"):
        bench.main([*command, "--out", str(tmp_path / "run"), "--draft-length", "3"])

    assert not (tmp_path / "run").exists()


# why: one request of the workload format, of no panel, so a --panel run of it selects nothing
UNPANELLED = (
    '{"id": "r1", "gates_label": "prose", "prompt_ids": [1, 2], "seed": 7, "max_new": 4, "temp": 1.0, "top_p": 1.0}'
)


# why: the workload format's request r1 under another prompt, as a hand-merged workload names one request twice
REPEATED = UNPANELLED.replace('"prompt_ids": [1, 2]', '"prompt_ids": [3, 4]')


@pytest.mark.unit
@pytest.mark.assertion("BENCH-6")
@pytest.mark.parametrize("second", [UNPANELLED, REPEATED], ids=["the-same-line-twice", "another-prompt-under-its-id"])
def test_a_workload_that_names_a_request_twice_is_refused_before_the_driver_makes_a_folder(tmp_path, second):
    """A workload whose request r1, occurrence 0, is on two lines, the same line twice or another prompt under its
    id, is refused naming r1#0 before the driver makes its output folder or starts a stage. A driver that went on would
    weigh r1 twice in its class's median and bound, or serve two prompts as one request."""
    workload = tmp_path / "workload.jsonl"
    workload.write_text(f"{UNPANELLED}\n{second}\n", encoding="utf-8")
    command = ["run", "--plan", str(written(tmp_path, plan())), "--workload", str(workload), "--draft-length", "3"]

    with pytest.raises(RepeatedRequestError, match="r1#0"):
        bench.main([*command, "--out", str(tmp_path / "run")])

    assert not (tmp_path / "run").exists()


@pytest.mark.unit
@pytest.mark.assertion("BENCH-6")
@pytest.mark.parametrize(
    ("lines", "panel", "match"),
    [("", False, "it holds no request"), (UNPANELLED + "\n", True, "its panel holds no request")],
    ids=["an-empty-file", "a-panel-of-nothing"],
)
def test_a_workload_that_holds_no_request_is_refused_before_the_driver_makes_a_folder(tmp_path, lines, panel, match):
    """A valid plan given an empty workload file, or a workload whose one request is in no panel run with --panel, is
    refused naming the workload before the driver makes its output folder or starts a stage. A driver that went on
    would start the ring, serve nothing and write a passing result."""
    workload = tmp_path / "workload.jsonl"
    workload.write_text(lines, encoding="utf-8")
    command = ["run", "--plan", str(written(tmp_path, plan())), "--workload", str(workload), "--draft-length", "3"]

    with pytest.raises(EmptyWorkloadError, match=match):
        bench.main([*command, "--out", str(tmp_path / "run"), *(["--panel"] if panel else [])])

    assert not (tmp_path / "run").exists()


@pytest.mark.unit
@pytest.mark.assertion("PLACE-34")
@pytest.mark.parametrize(
    ("host", "written"),
    [("10.0.0.2", "10.0.0.2:7000"), ("2001:db8::1", "[2001:db8::1]:7000")],
    ids=["ipv4", "ipv6-in-brackets"],
)
def test_a_plan_writes_each_address_as_a_socket_address_reads_it(host, written):
    """An IPv4 host is written as it is, and an IPv6 host in brackets, with the port after a colon. A plan that wrote
    2001:db8::1:7000 would name no address a stage's `--bind` or a probe's `SocketAddr` parse takes, and the stage
    would fail its start once its box was set up."""
    assert socket_address(host, 7000) == written
