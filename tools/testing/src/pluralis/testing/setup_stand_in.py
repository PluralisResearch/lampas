"""The values the setup check's tests and their stand-ins (`clis` in `cli/tests/conftest.py`) share: the command's
name and settings, the vast key and the gcloud accounts the stand-ins answer for, the dry run the tests start, the line
each provider's check prints when it passes, gcloud's listing and its fix, and a value nested as deep as the contracts
allow."""

import json
import tomllib

from pluralis.contracts.limits import MAX_DOCUMENT_DEPTH
from pluralis.testing.fixtures import CLI_MANIFEST

((NAME, _target),) = tomllib.loads(CLI_MANIFEST.read_text(encoding="utf-8"))["project"]["scripts"].items()
OWNER = f"{NAME.upper()}_OWNER"
SETTINGS = f"~/.config/{NAME}/.env"
KEY = "vk-right"
ALICE = "alice@example.com"
RENTER = "renter@alice-ml.iam.gserviceaccount.com"
# why: the access token gcloud gives each account, which the token info stand-in names that account for
TOKENS = {ALICE: "ya29.a0-alice", RENTER: "ya29.a0-renter"}
FLASH = "deepseek-v4-flash"
# why: the approved prereg an operator's seed rents a GCP box under, which `clis` writes in its repository
APPROVED = "prereg.md"
# why: an operator's dry run, where a user's, PLANNED, plans its ring on vast alone; its seed rents on both clouds,
# each named in one of the option's two spellings, so the check reads both logins, under the prereg a GCP box needs
# and the boot guard alone an AWS box has (`placement.arguments`)
CLOUDS = ["--cloud", "gcp:europe-west4-c=1", "--cloud=aws:eu-west-2=1", "--no-outside-guard", "--prereg", APPROVED]
DRY_RUN = ["up", FLASH, "--dry-run", "--", "--stages", "3", *CLOUDS]
PLANNED = ["up", FLASH, "--dry-run"]
# why: what DRY_RUN says once its setup passes and its seed's words parse: the warning, with no plan to price the pool
# of 7, up to 4 past the ring's 3, and the command that runs it
CHECKED = [
    (
        "warning this run can cost a lot: its seed options place it, so no plan prices it; it rents up to 4 more "
        "machines than the ring's 3 to time round trips and find the ring, and any machine it rents beyond those, in "
        "place of one that's refused or fails or to seat a faster ring, costs extra"
    ),
    f"next    {NAME} up {FLASH} -- --stages 3 {' '.join(CLOUDS)}",
]
BIN = "<stand-ins>"
VAST = ["owner   alice", "vast    account alice@example.com, 18.20 USD of credit", f"vast    CLI {BIN}/vastai"]
GCP = "gcp     project alice-ml, gcloud configuration work, account alice@example.com"
AWS = "aws     account 111122223333, AWS profile default, as arn:aws:iam::111122223333:user/alice"
LISTING = ["config", "configurations", "list", "--format=json(name,is_active,properties.core.project)"]
UNLISTED = "fix     gcloud config configurations list"
# why: a value that alone nests as deep as the contracts allow, so the reply that holds it, gcloud's listing or vast's
# user record, nests deeper
DEEP = json.loads("[" * MAX_DOCUMENT_DEPTH + "]" * MAX_DOCUMENT_DEPTH)
