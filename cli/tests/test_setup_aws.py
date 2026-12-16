"""The setup check's AWS identity, through the command's entry point against the stand-ins in `conftest.py`
(`clis`): the AWS CLI profile it uses and the account and ARN STS names for it, or why AWS is left out (SETUP-4)."""

import pytest

from pluralis.testing.setup_stand_in import AWS, CHECKED, DRY_RUN, GCP, KEY, VAST


def sts(profile: str) -> list[str]:
    """The words of the AWS CLI's identity read for `profile`."""
    return ["sts", "get-caller-identity", f"--profile={profile}", "--region", "us-east-1", "--output", "json"]


@pytest.mark.model
@pytest.mark.assertion("SETUP-4")
@pytest.mark.parametrize(
    ("env", "state", "missing", "lines", "calls"),
    [
        ({}, {}, None, [AWS], [sts("default")]),
        (
            {"AWS_PROFILE": "sso"},
            {},
            None,
            ["aws     account 444455556666, AWS profile sso, as arn:aws:iam::444455556666:user/alice"],
            [sts("sso")],
        ),
        (
            {"AWS_PROFILE": "ml team"},
            {"profiles": {"ml team": "777788889999"}},
            None,
            ["aws     account 777788889999, AWS profile ml team, as arn:aws:iam::777788889999:user/alice"],
            [sts("ml team")],
        ),
        (
            {},
            {
                "aws_errors": {
                    "default": (
                        "An error occurred (InvalidClientTokenId) when calling the GetCallerIdentity operation: The "
                        "security token included in the request is invalid."
                    )
                }
            },
            None,
            [
                (
                    "aws     not used: aws gave no identity for the AWS profile default (aws: [ERROR]: An error "
                    "occurred (InvalidClientTokenId) when calling the GetCallerIdentity operation: The security token "
                    "included in the request is invalid.); fix what aws says, then rerun"
                )
            ],
            [sts("default")],
        ),
        (
            {"AWS_PROFILE": "role"},
            {
                "profiles": {"role": "111122223333"},
                "aws_errors": {"role": "Error loading SSO Token: Token for corp does not exist"},
            },
            None,
            [
                (
                    "aws     not used: aws gave no identity for the AWS profile role (aws: [ERROR]: Error loading SSO "
                    "Token: Token for corp does not exist); renew the login, then rerun"
                ),
                "fix     aws sso login --profile role",
            ],
            [sts("role")],
        ),
        (
            {},
            {"aws_errors": {"default": 'Connect timeout on endpoint URL: "https://sts.us-east-1.amazonaws.com/"'}},
            None,
            [
                (
                    "aws     not used: aws gave no identity for the AWS profile default (aws: [ERROR]: Connect "
                    'timeout on endpoint URL: "https://sts.us-east-1.amazonaws.com/"); fix what aws says, then rerun'
                )
            ],
            [sts("default")],
        ),
        (
            {"AWS_PROFILE": "gone"},
            {},
            None,
            [
                (
                    "aws     not used: aws gave no identity for the AWS profile gone (aws: [ERROR]: The config "
                    "profile (gone) could not be found); fix what aws says, then rerun"
                )
            ],
            [sts("gone")],
        ),
        ({"AWS_PROFILE": "none"}, {}, None, ["aws     not used: AWS_PROFILE is none; unset it to rent on AWS"], []),
        ({}, {}, "aws", ["aws     not used: the AWS CLI isn't installed; install it to rent on AWS"], []),
    ],
    ids=[
        "the default profile",
        "the one named",
        "a name the CLI takes",
        "keys STS refuses",
        "a role whose SSO source has no login",
        "STS out of reach",
        "no such one",
        "none",
        "no AWS CLI",
    ],
)
def test_the_aws_identity_is_the_one_sts_names_for_the_profile(clis, env, state, missing, lines, calls):
    """AWS is the profile AWS_PROFILE names, else default, given to the CLI in one word so the CLI alone judges the
    name, and its account and ARN are the ones STS names for it. A read that fails leaves AWS out in the CLI's own
    words, whether STS refuses the keys, a role's SSO source has no login, STS is out of reach or the profile doesn't
    exist, from that one call and no reading of the CLI's configuration; `none` and no AWS CLI leave it out with no
    call."""
    environment = {"VAST_API_KEY": KEY, **env}
    assert clis.run(DRY_RUN, env=environment, state=state, missing=missing) == (0, [*VAST, GCP, *lines, *CHECKED])
    assert clis.calls("aws") == calls
