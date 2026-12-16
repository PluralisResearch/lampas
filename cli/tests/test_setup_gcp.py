"""The setup check's GCP account, through the command's entry point against the stand-ins in `conftest.py`
(`clis`): the gcloud configuration it uses and the account Google's token info names for that configuration's token,
or why GCP is left out (SETUP-3)."""

import pytest

from pluralis.testing.setup_stand_in import (
    ALICE,
    AWS,
    CHECKED,
    DEEP,
    DRY_RUN,
    GCP,
    KEY,
    LISTING,
    RENTER,
    TOKENS,
    UNLISTED,
    VAST,
)

WORK_TOKEN = ["auth", "print-access-token", "--configuration=work", "--quiet"]
# why: the request the token info stand-in hears for alice's token: a POST to its path with no query
ASKED = "POST /tokeninfo ya29.a0-alice"


@pytest.mark.model
@pytest.mark.assertion("SETUP-3")
@pytest.mark.parametrize(
    ("env", "state", "missing", "lines", "calls", "heard"),
    [
        ({}, {}, None, [GCP], [LISTING, WORK_TOKEN], [ASKED]),
        (
            {"GCP_CONFIGURATION": "spare"},
            {},
            None,
            ["gcp     project alice-spare, gcloud configuration spare, account alice@example.com"],
            [LISTING, ["auth", "print-access-token", "--configuration=spare", "--quiet"]],
            [ASKED],
        ),
        (
            {},
            {"configurations": {"work": {"account": ALICE, "project": "alice-ml", "impersonate": RENTER}}},
            None,
            [f"gcp     project alice-ml, gcloud configuration work, account {RENTER}"],
            [LISTING, WORK_TOKEN],
            ["POST /tokeninfo ya29.a0-renter"],
        ),
        ({"CLOUDSDK_AUTH_GIT_HELPER_USE_ADC": "false"}, {}, None, [GCP], [LISTING, WORK_TOKEN], [ASKED]),
        (
            {"GCP_CONFIGURATION": "research-"},
            {"configurations": {"research-": {"account": ALICE, "project": "alice-research"}}},
            None,
            ["gcp     project alice-research, gcloud configuration research-, account alice@example.com"],
            [LISTING, ["auth", "print-access-token", "--configuration=research-", "--quiet"]],
            [ASKED],
        ),
        (
            {},
            {"lapsed": ["work"]},
            None,
            [
                (
                    "gcp     not used: gcloud gave no token for the configuration work (ERROR: "
                    "(gcloud.auth.print-access-token) There was a problem refreshing auth tokens for account "
                    "alice@example.com: Reauthentication failed. cannot prompt during non-interactive execution. "
                    "Please run: $ gcloud auth login to obtain new credentials. If you have already logged in with a "
                    "different account); renew the login, then rerun"
                ),
                "fix     gcloud auth login --configuration=work",
            ],
            [LISTING, WORK_TOKEN],
            [],
        ),
        (
            {"CLOUDSDK_CORE_ACCOUNT": "bob@example.com"},
            {},
            None,
            [
                (
                    "gcp     not used: gcloud gave no token for the configuration work (ERROR: "
                    "(gcloud.auth.print-access-token) Your current active account [bob@example.com] does not have any "
                    "valid credentials Please run: $ gcloud auth login to obtain new credentials. For service "
                    "account, please activate it first: $ gcloud auth activate-service-account ACCOUNT); renew the "
                    "login, then rerun"
                ),
                "fix     gcloud auth login --configuration=work",
            ],
            [LISTING, WORK_TOKEN],
            [],
        ),
        (
            {"CLOUDSDK_AUTH_ACCESS_TOKEN": "not-a-token"},
            {},
            None,
            [
                (
                    "gcp     not used: Google refused gcloud's token for the configuration work (HTTP 400: "
                    "invalid_token, Invalid Value); fix the login that gives it, then rerun"
                )
            ],
            [LISTING, WORK_TOKEN],
            ["POST /tokeninfo not-a-token"],
        ),
        (
            {},
            {"tokeninfo": "redirect"},
            None,
            [
                (
                    "gcp     not used: Google's token info names no account for gcloud's token for the configuration "
                    "work (HTTP 302); rerun later"
                )
            ],
            [LISTING, WORK_TOKEN],
            [ASKED],
        ),
        (
            {},
            {"configurations": {"work": {"account": ALICE, "project": None}}},
            None,
            [
                "gcp     not used: the gcloud configuration work names no project; set one",
                "fix     gcloud config set project PROJECT_ID --configuration=work",
            ],
            [LISTING],
            [],
        ),
        (
            {"GCP_CONFIGURATION": "gone"},
            {},
            None,
            [
                "gcp     not used: GCP_CONFIGURATION names no gcloud configuration (gone); set it to one gcloud lists",
                UNLISTED,
            ],
            [LISTING],
            [],
        ),
        (
            {"GCP_CONFIGURATION": "none"},
            {},
            None,
            ["gcp     not used: GCP_CONFIGURATION is none; unset it to rent on GCP"],
            [],
            [],
        ),
        (
            {},
            {},
            "gcloud",
            ["gcp     not used: gcloud isn't installed; install the Google Cloud CLI to rent on GCP"],
            [],
            [],
        ),
        (
            {},
            {"configurations": {"work": {"account": ALICE, "project": "alice-ml", "note": DEEP}}},
            None,
            [
                (
                    "gcp     not used: gcloud didn't list its configurations (a reply that isn't the JSON asked for); "
                    "rerun later"
                ),
                UNLISTED,
            ],
            [LISTING],
            [],
        ),
    ],
    ids=[
        "the active one",
        "the one named",
        "a configuration that impersonates",
        "an auth setting that moves no login",
        "a name gcloud takes",
        "a lapsed login",
        "an account from the environment",
        "a token from the environment",
        "token info that redirects",
        "no project",
        "no such one",
        "none",
        "no gcloud",
        "a listing nested past the bound",
    ],
)
def test_the_gcloud_account_is_the_one_google_names_for_its_token(clis, env, state, missing, lines, calls, heard):
    """GCP is the gcloud configuration GCP_CONFIGURATION names, else the active one, with its project, and its account
    is the one Google's token info names for the token gcloud gives it: an impersonated service account, an account
    or a token from the environment, and any setting gcloud reads come out as what every gcloud call will run as, with
    no rule of gcloud's rebuilt. A token gcloud won't give, or Google refuses or won't name, leaves GCP out in their
    own words; so do no project, a name gcloud doesn't list, a listing nested past the contracts' bound, `none` and no
    gcloud, with the command that fixes it where there is one. Every call after the listing names the configuration,
    and none activates one. The token goes to the token info alone, by POST with no query, never through a redirect,
    and into no line or CLI's words."""
    environment = {"VAST_API_KEY": KEY, **env}
    assert clis.run(DRY_RUN, env=environment, state=state, missing=missing) == (0, [*VAST, *lines, AWS, *CHECKED])
    assert (clis.calls("gcloud"), clis.heard, clis.away) == (calls, heard, [])
    assert clis.told(*TOKENS.values(), "not-a-token") is False
