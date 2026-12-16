"""The setup check's bounds on a provider CLI's reply, against the stand-ins in `conftest.py` (`clis`): a reply past
its size bound, and a CLI past its call's time bound, are no reply, and the CLI is ended (SETUP-6)."""

import pytest

from pluralis.cli import provider_cli
from pluralis.testing.setup_stand_in import ALICE, AWS, CHECKED, DRY_RUN, KEY, LISTING, UNLISTED, VAST

USER_READ = ["show", "user", "--raw"]
# why: a value past a reply's size bound, so the reply that holds it, gcloud's listing or vast's user record, is too
PAST_BOUND = " " * (2 * provider_cli.REPLY_LIMIT)


@pytest.mark.model
@pytest.mark.assertion("SETUP-6")
@pytest.mark.parametrize(
    ("state", "code", "lines", "cut"),
    [
        (
            {"configurations": {"work": {"account": ALICE, "project": "alice-ml", "note": PAST_BOUND}}},
            0,
            [
                *VAST,
                "gcp     not used: gcloud didn't list its configurations (its reply passed 1 MiB); rerun later",
                UNLISTED,
                AWS,
                *CHECKED,
            ],
            [LISTING],
        ),
        (
            {"vast_note": PAST_BOUND},
            1,
            ["failed: vast didn't answer the account read (its reply passed 1 MiB); rerun later"],
            [USER_READ],
        ),
    ],
    ids=["gcloud's listing", "vast's user record"],
)
def test_a_reply_past_its_size_bound_is_cut_off_and_its_cli_ended(clis, state, code, lines, cut):
    """A call's time bound doesn't bound its memory, so a provider CLI's reply is read only up to its size bound:
    gcloud's listing past it leaves GCP out, and vast's user record past it, though its credit is good, fails the
    check, each naming the bound. The CLI is killed before it has written the rest, and no CLI the check started is
    left running or unreaped. The stand-in keeps running once its pipe is closed, as a CLI that ignores a closed pipe
    does, so a check that closed the pipe without the kill would wait on it."""
    assert clis.run(DRY_RUN, env={"VAST_API_KEY": KEY}, state=state) == (code, lines)
    assert (clis.unanswered(), clis.outlived(), clis.running()) == (cut, [], [])


@pytest.mark.model
@pytest.mark.assertion("SETUP-6")
@pytest.mark.parametrize(
    ("cli", "words", "keyed", "state", "cut"),
    [
        ("gcloud", LISTING, False, {"stall": ["gcloud"]}, [LISTING]),
        ("vastai", USER_READ, True, {"linger": ["vastai"]}, []),
    ],
    ids=["a listing gcloud never writes", "a record whose CLI runs on after it"],
)
def test_a_cli_past_its_time_bound_is_ended(clis, cli, words, keyed, state, cut):
    """A provider CLI that doesn't answer within its call's time bound is no answer, named by the bound, whether it
    stays silent with its pipes open or writes its answer, closes its output and runs on, as a wedged CLI's helper can:
    the bound holds while its pipes are read and while it is waited for, the CLI is killed, and none is left running or
    unreaped. A call without either bound would wait for each stand-in's STALL_S and pass its answer."""
    late = provider_cli.Failed(why="no answer within 1.5 s", action="check the network and rerun")
    assert clis.timed(cli, words, keyed=keyed, state=state) == late
    assert (clis.unanswered(), clis.outlived(), clis.running()) == (cut, [], [])
