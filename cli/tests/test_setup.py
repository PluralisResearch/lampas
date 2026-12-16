"""The setup check's refusals before any provider is called, through the command's entry point against the
stand-ins in `conftest.py` (`clis`): a settings file other users can read (SETUP-1), an owner that can't be a label's
and an operator's rental with no owner (SETUP-5), and up with no cap, a second cap or a word that names no model
(UP-5)."""

import sys

import pytest

from pluralis.cli.accounts import SetupError, owner
from pluralis.cli.dispatch import main
from pluralis.cli.names import BOX, PLACE
from pluralis.cli.placement.arguments import parse_arguments as place_arguments
from pluralis.testing.gpu_run_args import parse_arguments as box_arguments
from pluralis.testing.setup_stand_in import AWS, CHECKED, DRY_RUN, FLASH, GCP, KEY, OWNER, PLANNED, SETTINGS, VAST

# why: the names up serves, which its refusal of any other word lists, and V4 Flash's id, one such word
NAMES = f"name {FLASH}, deepseek-v4-pro or mimo-v2.6-pro-rl"
FLASH_ID = "deepseek-ai/DeepSeek-V4-Flash-0731"
STAGES = "refused: --stages after -- takes a whole number of at least 2; give it as -- --stages N"
READABLE = f"refused: {SETTINGS} can be read by other users; make it readable by you alone"
CHMOD = f"fix     chmod 600 {SETTINGS}"
NO_OWNER = (
    "refused: your user name gives no owner for the boxes' labels; "
    f"set {OWNER} to a lowercase name that starts with a letter"
)
# why: the renting commands of the operator groups, each with every option it requires but the owner and its run
# folder, which goes last
BOX_RUN = ["run", "--max-usd", "5", "--hours", "1", "--run-dir"]
PLACE_SEED = ["seed", "--max-usd", "5", "--hours", "1", "--run-dir"]


@pytest.mark.model
@pytest.mark.assertion("SETUP-1")
@pytest.mark.parametrize(
    ("mode", "acl", "code", "lines", "called", "reached"),
    [
        (0o600, False, 0, [*VAST, GCP, AWS, *CHECKED], {"vastai", "gcloud", "aws"}, {"vastai"}),
        (0o640, False, 2, [READABLE, CHMOD], set(), set()),
        (0o604, False, 2, [READABLE, CHMOD], set(), set()),
        pytest.param(
            0o600,
            True,
            2,
            [
                f"refused: {SETTINGS} has an access-control list, which can let other users read it; remove it",
                f"fix     chmod -N {SETTINGS}",
            ],
            set(),
            set(),
            marks=pytest.mark.skipif(sys.platform != "darwin", reason="a list beside the mode's bits is macOS's"),
        ),
    ],
    ids=["yours alone", "its group can read it", "anyone can read it", "an access-control list lets anyone read it"],
)
def test_a_settings_file_others_can_read_is_refused_before_any_call(clis, mode, acl, code, lines, called, reached):
    """The settings file holds the vast key, so one its group or other users can read is refused by name with the
    command that fixes it, before any provider is called: by its mode's bits, and on macOS by an access-control list,
    which grants reads beside them, so `chmod 600` leaves it readable. One only its owner can read gives the check its
    key, which reaches vast's CLI alone."""
    assert clis.run(DRY_RUN, settings=f"VAST_API_KEY={KEY}\n", mode=mode, acl=acl) == (code, lines)
    assert (clis.called(), clis.key_reached()) == (called, reached)


@pytest.mark.model
@pytest.mark.assertion("SETUP-5")
@pytest.mark.parametrize(
    ("words", "env", "code", "lines", "called"),
    [
        (DRY_RUN, {OWNER: "bob"}, 0, ["owner   bob", *VAST[1:], GCP, AWS, *CHECKED], {"vastai", "gcloud", "aws"}),
        (PLANNED, {OWNER: "", "USER": "42"}, 2, [NO_OWNER], set()),
        (
            DRY_RUN,
            {OWNER: "Bob"},
            2,
            [f"refused: {OWNER} isn't a lowercase name that starts with a letter; set it to one"],
            set(),
        ),
    ],
    ids=["the owner variable", "a user name with no letter", "an owner that isn't one"],
)
def test_the_owner_is_checked_before_any_provider_is_called(clis, words, env, code, lines, called):
    """The labels' owner is the owner variable, else the user name lowercased to its letters and digits; an owner that
    can't be a label's is refused with exit 2 before any provider's CLI is called, so a refused run asks no provider
    anything."""
    assert clis.run(words, env={"VAST_API_KEY": KEY, **env}) == (code, lines)
    assert clis.called() == called


@pytest.mark.unit
@pytest.mark.assertion("SETUP-5")
def test_an_operator_rental_needs_the_owner_variable(clis):
    """An operator's user name needn't be the owner the box watch reads, so an operator's rental without the owner
    variable is refused by its name, and one with it rents under it; a user's run without it takes the user name,
    lowercased to its letters and digits."""
    clis.monkeypatch.delenv(OWNER)
    clis.monkeypatch.setenv("USER", "Alice.Smith-2")
    with pytest.raises(
        SetupError, match=f"refused: an operator's rental needs {OWNER}, the owner the box watch reads"
    ):
        owner(operator=True)
    assert owner(operator=False) == "alicesmith2"
    clis.monkeypatch.setenv(OWNER, "erfan")
    assert owner(operator=True) == "erfan"


@pytest.mark.unit
@pytest.mark.assertion("SETUP-5")
@pytest.mark.parametrize(
    ("parse", "words"), [(box_arguments, BOX_RUN), (place_arguments, PLACE_SEED)], ids=["box run", "place seed"]
)
@pytest.mark.parametrize(
    ("flag", "expected"),
    [([], "erfan"), (["--owner", "bob"], "bob")],
    ids=["the owner variable", "--owner over the variable"],
)
def test_an_operator_rental_takes_its_owner_from_the_owner_variable_unless_owner_is_passed(
    clis, tmp_path, parse, words, flag, expected
):
    """box run, box keep and place seed label their boxes with --owner, else the owner variable, the owner the box
    watch reads; an owner taken from anywhere else, the user name above all, would label a box the box watch never
    reads, and a variable over --owner would rent under an owner the command line didn't name."""
    clis.monkeypatch.setenv(OWNER, "erfan")
    assert parse([*words, str(tmp_path / "run"), *flag]).owner == expected


@pytest.mark.unit
@pytest.mark.assertion("SETUP-5")
@pytest.mark.parametrize("words", [[BOX, *BOX_RUN], [PLACE, *PLACE_SEED]], ids=["box run", "place seed"])
def test_an_operator_rental_with_neither_owner_nor_the_owner_variable_is_refused_before_anything_rents(
    clis, tmp_path, words
):
    """With neither --owner nor the owner variable, box run and place seed are refused at their command line through
    the entry point with exit 2, naming --owner, before any CLI is called or the run folder is made; a fallback to the
    user name would rent under an owner the box watch never reads."""
    clis.monkeypatch.delenv(OWNER)
    run_dir = tmp_path / "run"
    with pytest.raises(SystemExit, match=r"^2$"):
        main([*words, str(run_dir)])
    assert clis.capfd.readouterr().err.endswith("error: the following arguments are required: --owner\n")
    assert (clis.called(), run_dir.exists()) == (set(), False)


@pytest.mark.model
@pytest.mark.assertion("UP-5")
@pytest.mark.parametrize(
    ("words", "line"),
    [
        (
            ["up", FLASH, "--", "--hours=9"],
            "refused: --hours=9 after -- is set by up itself; give it to up, or leave it out",
        ),
        (
            ["up", FLASH, "--dry-run", "--", "--hou", "9"],
            "refused: --hou after -- is set by up itself; give it to up, or leave it out",
        ),
        pytest.param(
            ["up", FLASH, "--dry-run", "--", "--stages", "9" * (sys.get_int_max_str_digits() + 1)],
            STAGES,
            marks=pytest.mark.skipif(sys.get_int_max_str_digits() == 0, reason="Python's digit limit is disabled"),
        ),
        (["up", FLASH, "--", "--stages", "three"], STAGES),
        (["up", "no-such-model", "--dry-run"], f"refused: no model is named no-such-model; {NAMES}"),
        (["up", FLASH_ID], f"refused: no model is named {FLASH_ID}; {NAMES}"),
    ],
    ids=[
        "a seed option up sets",
        "its prefix under --dry-run",
        "a decimal past the integer digit limit under --dry-run",
        "stages that aren't a count",
        "a word that names no model",
        "a model's id",
    ],
)
def test_up_refuses_its_own_seed_options_and_any_other_word_before_any_cli_is_called(clis, words, line):
    """An option up sets itself, a stage count the seed can't read, and a word that isn't a model name are each
    refused in one line before the setup check calls any CLI. A dry run that skipped the count's conversion would
    pass a typo or crash on a decimal past the digit limit."""
    assert clis.run(words, env={"VAST_API_KEY": KEY}) == (2, [line])
    assert clis.called() == set()
