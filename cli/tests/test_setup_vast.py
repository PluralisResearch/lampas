"""The setup check's vast key and account, through the command's entry point against the stand-ins in
`conftest.py` (`clis`): where the key comes from, the vast CLI that reads its account, and each refusal and failure of
that read (SETUP-2), beside the cloud logins an operator's seed options alone make it read (SETUP-3, SETUP-4)."""

import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pytest

from pluralis.cli.provision import commit_of
from pluralis.testing.setup_stand_in import AWS, CHECKED, DEEP, DRY_RUN, FLASH, GCP, KEY, NAME, SETTINGS, VAST

NO_KEY = f"refused: no vast key is set; set VAST_API_KEY in the environment or in {SETTINGS}"
NO_VAST_CLI = "refused: neither the vast CLI nor uv is on PATH; install uv, which runs vastai==1.5.1 for this command"
KEY_REFUSED = (
    "refused: vast refused the key in VAST_API_KEY (HTTP 401: Invalid user key); set it to a key from your vast "
    "account"
)
NO_CREDIT = "failed: vast's account reply holds no credit; rerun later"
UNREAD = "failed: vast didn't answer the account read (a reply that isn't the JSON asked for); rerun later"
# why: DEEP between a string that holds a quote and another string. In UTF-16 the escape's backslash is two bytes, so
# a scan that takes an escape as two bytes ends the string at the escaped quote and reads the nesting as text
HIDDEN = ['"', DEEP, ""]
# why: a preregistration of one check part whose own seed options rent one GCP box, run with nothing after --, so the
# check reads GCP's login alone; and the line its dry run ends on
PREREG = "-runs/bench"
PREREG_LINE = "bench   a 1-prompt check; about 1 USD of your 18.20 USD vast balance"
LISTINGS = Path(__file__).with_name("placement") / "listings"
ORIGINS = LISTINGS / "origins-0107.json"
NO_OFFERS = (
    "no 3 offers in any one metro sit in distinct clusters: 0 of 8 listed pass the rule (8 malformed); "
    "name more --location"
)
UNREAD_ORIGINS = (
    "origins.json doesn't read as the seed reads it ('utf-8' codec can't decode byte 0xff in position 0: "
    "invalid start byte); plan the run again"
)
# why: past the decoder's depth, which ends a value nested this deep with a RecursionError
DEPTH = 10**5
UNREAD_DEEP = (
    "deep.json doesn't read as the seed reads it (maximum recursion depth exceeded while deserializing an object); "
    "plan the run again"
)
# why: geo.json's one record names its geolocation as a list, which the offer reads as no place, so it lies outside
OUTSIDE = (
    "no 3 offers in 'Germany, DE' sit in distinct clusters: 0 of 0 listed pass the rule, and 1 more lies outside "
    "it; name more --location"
)
MIMO = "mimo-v2.6-pro-rl"
HUNT = ["--machine", "1", "--machine-wait-s", "60"]
# why: on listing-fills, host C's 2 cards stand on one host, one cluster, so beside machine 1, a cluster of its own
# before the hunt finds its offer, they fill 2 of MiMo's 8 places; the 8 clusters the seed needs, its fewest, less the
# hunt's leave 7 offers to choose in distinct clusters, and host C's are one
HOST_C = 800503
UNSEATED = "no 7 offers in any one metro sit in distinct clusters: 2 of 2 listed pass the rule; name more --location"
# why: Flash's 3 places stand in 3 clusters, so every set beside the hunted machine holds 2 others, the fewest, and
# no lower --count is offered. A
# listing-fills card bills to its guard, 3 h and the 660 s grace, 3.183333 h, 0.40 USD an hour, 1.273333 USD, and
# downloads 13.974 GB of image and setup, 76 GB of stage files and 18.0831 GB of 197,241-byte verify frames 8 a second,
# 0.281399 USD at 1/384 USD a GB, and sends those frames, 0.070637 at 1/256: 1.625369 each, under a 2 USD cap, which
# the offer rule holds each to, and 3.250738 the pair
OVER_CAP = (
    "the cheapest 2 offers in 'Germany, DE' cost about 3.25 USD, the rest past the ring released after choose, over "
    "the 2.00 USD ceiling; raise --max-usd, or lower --hours"
)
PAST_LAYERS = "deepseek-v4-flash's 43 layers make no ring of 44 stages, each holding one; give at most 43 stages"


@pytest.fixture
def checkout(repository: Path, clis) -> Path:
    """`clis`' repository, the working directory, with PREREG in it pinning its HEAD, beside its workload of one
    request, and the seed files an operator's rows name: an origins file with a byte that isn't UTF-8, a listing nested
    DEPTH levels, one whose record's geolocation is a list, and listing-fills' offers, their rental ends moved by the
    time since its read, whole and HOST_C's alone."""
    workload = b'{"id": "gsm8k-04"}\n'
    target = repository / PREREG
    target.parent.mkdir()
    target.with_name("check.jsonl").write_bytes(workload)
    prereg = {
        "version": 1,
        "name": "qwen-check",
        "model": "qwen3.8-27b",
        "commit": commit_of("HEAD"),
        "stages": 3,
        "draft_length": 3,
        "workloads": {"check": {"path": "check.jsonl", "sha256": hashlib.sha256(workload).hexdigest()}},
        "check": {"min_e_c": 2.0},
        "parts": [{"name": "t0", "workload": "check", "temperature": 0.0, "check": True}],
        "expected_usd": 1.0,
        "seed_options": ["--cloud", "gcp:us-east4-c=1"],
    }
    target.write_text(json.dumps(prereg), encoding="utf-8")
    (repository / "origins.json").write_bytes(b'[["192.0.2.1","\xff"]]')
    (repository / "deep.json").write_bytes(b"[" * DEPTH + b"]" * DEPTH)
    (repository / "geo.json").write_text(json.dumps([{"geolocation": ["Germany", "DE"]}]), encoding="utf-8")
    record = json.loads((LISTINGS / "listing-fills.json").read_text(encoding="utf-8"))
    since = time.time() - datetime.fromisoformat(record["read_utc"]).timestamp()
    offers = [offer | {"end_date": offer["end_date"] + since} for offer in record["offers"]]
    (repository / "fills.json").write_text(json.dumps(offers), encoding="utf-8")
    host_c = [offer for offer in offers if offer["host_id"] == HOST_C]
    (repository / "fills-c.json").write_text(json.dumps(host_c), encoding="utf-8")
    return repository


@pytest.mark.model
@pytest.mark.assertion("SETUP-2")
@pytest.mark.parametrize(
    ("words", "env", "settings", "state", "code", "lines"),
    [
        (DRY_RUN, {"VAST_API_KEY": KEY}, None, {}, 0, [*VAST, GCP, AWS, *CHECKED]),
        (DRY_RUN, {"VAST_API_KEY": KEY}, "VAST_API_KEY=vk-wrong\n", {}, 0, [*VAST, GCP, AWS, *CHECKED]),
        (DRY_RUN, {}, f'# the vast key\n\nexport VAST_API_KEY="{KEY}"\n', {}, 0, [*VAST, GCP, AWS, *CHECKED]),
        (DRY_RUN, {"VAST_API_KEY": KEY, "PATH": os.devnull}, None, {}, 2, [NO_VAST_CLI]),
        (DRY_RUN, {}, None, {}, 2, [NO_KEY]),
        (
            DRY_RUN,
            {"VAST_API_KEY": "op://vault/vast/key"},
            None,
            {},
            2,
            [
                "refused: VAST_API_KEY is a 1Password reference that isn't resolved; run the command under op run",
                f"fix     op run -- {NAME} {' '.join(DRY_RUN)}",
            ],
        ),
        (
            DRY_RUN,
            {},
            "VAST_API_KEY=op://vault/vast/key\n",
            {},
            2,
            [
                "refused: VAST_API_KEY is a 1Password reference that isn't resolved; run the command under op run",
                f"fix     op run --env-file {SETTINGS} -- {NAME} {' '.join(DRY_RUN)}",
            ],
        ),
        (DRY_RUN, {"VAST_API_KEY": "vk-wrong"}, None, {}, 2, [KEY_REFUSED]),
        (
            DRY_RUN,
            {"VAST_API_KEY": KEY},
            None,
            {"vast_down": True},
            1,
            [
                (
                    "failed: vast didn't answer the account read (requests.exceptions.ConnectionError: "
                    "HTTPSConnectionPool(host='console.vast.ai', port=443): Max retries exceeded with url: "
                    '/api/v0/users/current?api_key=[the vast key] (Caused by NameResolutionError("Failed to resolve '
                    "'console.vast.ai'\"))); fix what vastai says, then rerun"
                )
            ],
        ),
        (DRY_RUN, {"VAST_API_KEY": KEY}, None, {"vast_note": DEEP}, 1, [UNREAD]),
        (DRY_RUN, {"VAST_API_KEY": KEY, "PYTHONIOENCODING": "utf-16-le"}, None, {"vast_note": HIDDEN}, 1, [UNREAD]),
        (DRY_RUN, {"VAST_API_KEY": KEY}, None, {"credit": float("nan")}, 1, [NO_CREDIT]),
        (DRY_RUN, {"VAST_API_KEY": KEY}, None, {"credit": float("inf")}, 1, [NO_CREDIT]),
        (DRY_RUN, {"VAST_API_KEY": KEY}, None, {"credit": 10**400}, 1, [NO_CREDIT]),
        (
            DRY_RUN,
            {"VAST_API_KEY": KEY},
            None,
            {"vast_email": None},
            1,
            ["failed: vast's account reply names no account; rerun later"],
        ),
        (
            DRY_RUN,
            {},
            f"VAST_API_KEY {KEY}\n",
            {},
            2,
            [f"refused: line 1 of {SETTINGS} isn't NAME=VALUE; write it so, or start it with #"],
        ),
        pytest.param(
            [
                "up",
                FLASH,
                "--no-chat",
                "--dry-run",
                "--",
                "--stages",
                "4",
                "--stages",
                "+3",
                "--clo",
                "aws:eu-west-2=1",
                "--no-outside-guard",
            ],
            {"VAST_API_KEY": KEY},
            None,
            {},
            0,
            [
                *VAST,
                AWS,
                CHECKED[0],
                (
                    f"next    {NAME} up {FLASH} --no-chat -- --stages 4 --stages +3 --clo aws:eu-west-2=1"
                    " --no-outside-guard"
                ),
            ],
            marks=pytest.mark.assertion("SETUP-4"),
        ),
        *[
            pytest.param(
                ["up", model, "--dry-run", "--", *options],
                {"VAST_API_KEY": KEY},
                None,
                {},
                2,
                [*VAST, f"refused: {reason}"],
                marks=pytest.mark.assertion(clause),
            )
            for model, options, reason, clause in [
                (
                    FLASH,
                    ["--listing", f"./{PREREG}"],
                    f"{PREREG} holds a JSON dict, not a list of offers; plan the run again",
                    "AREA-2",
                ),
                (FLASH, ["--listing", str(ORIGINS)], NO_OFFERS, "AREA-2"),
                (FLASH, ["--listing", "origins.json"], UNREAD_ORIGINS, "AREA-2"),
                (FLASH, ["--origins", "origins.json", "--location", "Czechia, CZ"], UNREAD_ORIGINS, "AREA-2"),
                (FLASH, ["--listing", "deep.json"], UNREAD_DEEP, "AREA-2"),
                (FLASH, ["--listing", "geo.json", "--location", "Germany, DE"], OUTSIDE, "AREA-2"),
                (MIMO, [*HUNT, "--listing", "fills-c.json"], UNSEATED, "AREA-2"),
                (FLASH, [*HUNT, "--listing", "fills.json", "--max-usd", "2"], OVER_CAP, "AREA-2"),
                (FLASH, ["--stages", "3", "--stages", "+44"], PAST_LAYERS, "UP-5"),
            ]
        ],
        pytest.param(
            ["reproduce", f"./{PREREG}", "--dry-run"],
            {"VAST_API_KEY": KEY},
            None,
            {},
            0,
            [*VAST, GCP, PREREG_LINE, CHECKED[0], f"next    {NAME} reproduce ./{PREREG} --hours 48"],
            marks=pytest.mark.assertion("SETUP-3"),
        ),
    ],
    ids=[
        "from the environment",
        "the environment's over the file's",
        "from the file",
        "neither the vast CLI nor uv on PATH",
        "no key",
        "a reference in the environment",
        "a reference in the file",
        "a key vast refuses",
        "vast doesn't answer",
        "a reply nested past the bound",
        "a UTF-16 reply nested past the bound",
        "a credit that isn't a number",
        "an infinite credit",
        "a credit past a float's range",
        "a record that names no account",
        "a line that isn't a setting",
        "a prefix of --cloud renting on AWS alone",
        "a listing the seed refuses, under --dry-run",
        "the origins supplied as the listing",
        "a listing containing invalid UTF-8",
        "an origins file containing invalid UTF-8",
        "a listing nested past the decoder's depth",
        "a listing whose geolocation is a list, outside the area named",
        "a hunt beside one cluster that can't seat the ring with the hunted machine",
        "a hunt whose fewest others beside the machine pass the cap",
        "more stages than the model's layers, the last count given",
        "a preregistration's own seed options renting on GCP alone",
    ],
)
@pytest.mark.usefixtures("checkout")
def test_the_vast_key_is_checked_before_anything_rents(clis, words, env, settings, state, code, lines):
    """The vast key comes from the environment, else the settings file, and its account is read, its email and its
    credit, by the vast CLI on PATH, which a line names. A key missing, still a 1Password reference or refused by vast,
    a PATH with neither the vast CLI nor uv and a settings line that isn't one are each refused in one line with exit
    2, the reference with the op run that resolves it, the PATH with what to install and the refusal with vast's
    reason. A vast that doesn't answer, in the words its CLI ends on, or answers a record with no email or a credit
    that isn't a finite number (NaN, Infinity, or an integer no float holds), fails with exit 1. A user record nested
    past the contracts' bound isn't the reply asked for even beside a good credit, refused before it is decoded, since
    the decoder recurses once a level. So is that record printed in UTF-16, as the CLI prints it to a pipe under
    PYTHONIOENCODING, with no byte-order mark: its bytes are valid UTF-8, and json would still read them as UTF-16,
    where an escaped quote hides the nesting from a scan of the bytes. The key is in no line or CLI's words. Beside the
    vast account, an operator's run checks the login of each cloud its seed options rent on, and no other: `--cloud` in
    any spelling argparse reads, a prefix among them, and a preregistration's own seed options with nothing after `--`.
    A check that read every cloud, missed a prefix or read the command line's seed options alone would fail one. Each
    dry run names the command that runs it, which reads back as the run it checked, `--no-chat` and the `./` before a
    relative preregistration kept, so the copied command opens the same file even in a folder starting with a dash; and
    a listing with no offers or an unreadable origins file stops an operator's dry run before the warning, as do a
    listing nested past the decoder's depth, a record whose geolocation is a list, counted outside the area named, a
    hunt's listing that seats no ring beside the hunted machine, a cluster of its own, or whose cheapest others beside
    it pass the cap, and more stages than the model's layers, each in the seed's one line, exit 2. A dry run that let a
    decoder's, a record's or the cut's error through, or judged a hunt by count alone and at no price, would crash or
    pass."""
    assert clis.run(words, env=env, settings=settings, state=state) == (code, lines)
    assert (clis.told(KEY), clis.key_reached() <= {"vastai"}) == (False, True)


@pytest.mark.model
@pytest.mark.assertion("SETUP-2")
def test_with_no_vast_cli_on_path_the_key_check_runs_the_pinned_one_through_uvx(clis):
    """With uv on PATH and no vast CLI, as `uv tool install` leaves a user's, uvx is asked where vast CLI 1.5.1 is on a
    Python below 3.15, as the line says, without the key and in the user's own uv folders, so no check fetches its
    closure anew, and the key check runs that CLI itself."""
    (clis.links / "uvx").symlink_to((clis.links / "vastai").readlink())
    uvx = "vast    CLI uvx --quiet --python '<3.15' vastai==1.5.1"
    assert clis.run(DRY_RUN, env={"VAST_API_KEY": KEY}, missing="vastai") == (0, [*VAST[:2], uvx, GCP, AWS, *CHECKED])
    folders = dict.fromkeys(("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "XDG_CACHE_HOME", "XDG_DATA_HOME"))
    rows = [row for row in clis.rows() if row["cli"] in {"uvx", "vastai"}]
    ran = [(row["cli"], row["words"][:5], row["key"], row.get("uv")) for row in rows]
    assert ran == [
        ("uvx", ["--quiet", "--python", "<3.15", "--from", "vastai==1.5.1"], False, folders),
        ("vastai", ["show", "user", "--raw"], True, None),
    ]


@pytest.mark.model
@pytest.mark.assertion("SETUP-2")
def test_the_vast_call_leaves_the_users_saved_vast_files_alone(clis):
    """vast CLI 1.5.1 keeps a saved two-factor session and key in its folder under the user's home: it copies a legacy
    key into that folder, and when vast refuses the key it was given it deletes the session and tries the saved key.
    Run with the user's folders, a mistyped key would cost the user their session and rent under another key, so the
    call gets folders of its own: vast refuses the key given, in its own words, and the user's files stay as they
    were."""
    saved = {".config/vastai/vast_tfa_key": "tfa-session\n", ".vast_api_key": "vk-saved\n"}
    clis.keep(saved)
    assert clis.run(DRY_RUN, env={"VAST_API_KEY": "vk-wrong"}) == (2, [KEY_REFUSED])
    assert clis.home_files() == saved
