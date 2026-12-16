"""Each cloud's account a placement reads from the environment (`rental.setting`) and keeps in its seed as a
fingerprint (`rental.same_accounts`): a seed refused by the variable before any call, and a release under another
account that leaves that cloud's boxes and releases the rest, through the stand-in vast, AWS CLI and gcloud."""

import json

import pytest

from pluralis.cli.aws import Aws
from pluralis.cli.gcp import Gcp
from pluralis.cli.placement import command, records

# why: the ring's cloud boxes as `conftest.FakeNet.on_clouds` makes them, the body on AWS and the tail on GCP
AWS_ID, GCP_ID = "aws:us-east-1:i-0000000000000000b", "gcp:us-east4-c:4000000000000000003"


WIDENED = "refused: GCP_NETWORK isn't one GCP network name; set it to the name alone"


def unset(what: str, variable: str) -> str:
    """The refusal of a seed whose environment names no `what` under `variable`."""
    return f"refused: no {what} is set; set {variable} in the environment or the .env the command runs under"


@pytest.mark.model
@pytest.mark.assertion("PLACE-29")
@pytest.mark.assertion("PLACE-32")
@pytest.mark.usefixtures("fake_net")
@pytest.mark.parametrize(
    "case",
    [
        ("aws:us-east-1=1", "AWS_PROFILE", None, unset("AWS profile", "AWS_PROFILE")),
        ("aws:us-east-1=1", "AWS_READ_PROFILE", "", unset("AWS read-only profile", "AWS_READ_PROFILE")),
        ("gcp:us-east4-c=1", "GCP_CONFIGURATION", None, unset("gcloud configuration", "GCP_CONFIGURATION")),
        ("gcp:us-east4-c=1", "GCP_PROJECT", None, unset("GCP project", "GCP_PROJECT")),
        ("gcp:us-east4-c=1", "GCP_NETWORK", "example-ring OR name:default", WIDENED),
    ],
    ids=["no-profile", "empty-read-profile", "no-configuration", "no-project", "widening-network"],
)
def test_a_seed_whose_environment_names_no_cloud_account_is_refused_by_the_variable_before_any_call(
    aws_account, gcp_project, trace_url, tmp_path, monkeypatch, capsys, case
):
    """A seed renting on AWS with AWS_PROFILE unset or AWS_READ_PROFILE empty, or on GCP with GCP_CONFIGURATION or
    GCP_PROJECT unset or a GCP_NETWORK that would widen the network's filter to a second network, exits 2 with one line
    naming the variable to set, before any call reaches either cloud's CLI and before a run folder. A seed that fell
    back to a built-in account would rent in someone else's project or profile, and one that sent the network as given
    would read the default network's rules as the run's."""
    cloud, variable, value, refusal = case
    if value is None:
        monkeypatch.delenv(variable)
    else:
        monkeypatch.setenv(variable, value)
    run_dir, prereg = tmp_path / "placement", tmp_path / "prereg.md"
    prereg.write_text("the run's approved prereg\n")
    argv = ["seed", "--run-dir", str(run_dir), "--owner", "erfan", "--max-usd", "20", "--hours", "1", "--count", "4"]
    argv += ["--stages", "2", "--cloud", cloud, "--no-outside-guard", "--prereg", str(prereg)]
    argv += ["--aws", str(aws_account / "aws"), "--gcloud", str(gcp_project / "gcloud"), "--trace-url", trace_url]

    code = command.main(argv)
    lines = [line.partition(" ")[2] for line in capsys.readouterr().out.splitlines()]
    refused = [line for line in lines if line.startswith("refused:")]
    called = [(home / "calls.jsonl").exists() for home in (aws_account, gcp_project)]

    assert (code, run_dir.exists(), refused, called) == (2, False, [refusal], [False, False])


@pytest.mark.model
@pytest.mark.assertion("PLACE-32")
def test_a_release_under_another_gcp_project_releases_every_other_box_and_leaves_gcps(
    fake_net, aws_account, gcp_project, tmp_path, monkeypatch
):
    """A placement of a vast box, an AWS box and a GCP VM whose seed kept the stand-ins' accounts, released under
    another GCP_PROJECT: the vast and AWS boxes are destroyed, the VM stays outstanding with no gcloud call, GCP is
    named left and the release exits 3. A release that stopped at the refusal would leave every box billing, and one
    that looked in the other project would count a VM that still bills as destroyed."""
    net = fake_net(["b1", "b2", "b3"])
    vast = tmp_path / "vast"
    accounts = Aws(region="us-east-1").accounts | Gcp().accounts
    place_dir = net.placed(vast, clouds=net.on_clouds(aws_account, gcp_project) | {"accounts": accounts})
    monkeypatch.setenv("GCP_PROJECT", "another-project")

    every = command.parse_arguments(["release", "--run-dir", str(place_dir), "--all"])
    status = command.release_step(every, pause_s=0.0)

    released = records.read(place_dir, records.RELEASE, records.Released)
    left_on_vast = sorted(row["id"] for row in json.loads((vast / "instances.json").read_text()))
    assert (status, sorted(released.left), list(released.outstanding), left_on_vast) == (3, ["gcp"], [GCP_ID], [5555])
    assert (AWS_ID in released.destroyed, (gcp_project / "calls.jsonl").exists()) == (True, False)
