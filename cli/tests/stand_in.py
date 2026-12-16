"""Stand-ins for vast CLI 1.5.1, gcloud and the AWS CLI at the calls the setup check makes. One program is linked under
each CLI's name and answers as the one it's run as, from the state in STAND_IN_STATE (`state.json`), and appends each
call to `calls.jsonl` there: the CLI, its words, whether the vast key reached it and its process id. Once its whole
answer is written, it leaves a file named by that id in `answered/` there. One whose reader closes its pipe before then
keeps running for OUTLIVE_S, as a CLI that ignores a closed pipe does, and then leaves that file in `outlived/`, so
only a kill ends it sooner. A CLI the state's `stall` names writes nothing for STALL_S first, and one its `linger`
names closes its output once its answer is written and runs on for STALL_S, so only a kill ends either sooner.

- vastai `show user --raw` reads its saved files as 1.5.1 does, from `vastai/` under XDG_CONFIG_HOME, else under the
  home's `.config`, after copying a legacy `~/.vast_api_key` there when that folder holds no key. It answers the user
  record of the state's key with the state's credit, its `vast_email` (alice's unless set) and, as a note the check
  doesn't read, its `vast_note`. Any other key gets the API's 401 as 1.5.1 prints it under --raw, its JSON error on
  stderr with exit 0; when a two-factor session is saved, 1.5.1 first deletes it, says so in two lines on stdout and
  tries the saved key instead. With `vast_down`, it fails as a call that can't reach the API does, a traceback whose
  URL holds the key, with exit 1.
- gcloud lists the state's configurations, each one's core properties, `active` naming the active one, and `auth
  print-access-token --configuration=C` prints the state's token (`tokens`) for the account the call runs as:
  CLOUDSDK_AUTH_ACCESS_TOKEN's value when it's set, handed back unchecked, else the service account C impersonates,
  through C's account, or CLOUDSDK_CORE_ACCOUNT's account over C's. An account with no token, and a configuration in
  `lapsed`, fail in gcloud 587.0.0's own words with exit 1.
- aws `sts get-caller-identity --profile P` answers profile P's account and ARN; a profile `aws_errors` names fails
  with that error, and one the state lacks with the CLI's own words for it, each as the AWS CLI prints it, exit 255.
- uvx, asked where the tool its requirement names is (`--from NAME==VERSION python -c ...`), prints the path of the
  stand-in linked under that name in an environment folder of its own in STAND_IN_STATE, and its call's row adds the
  folders uv's and the XDG variables name, where uv would keep its cache and Pythons.
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

# units: seconds. How long a stand-in outlives its closed pipe; the check's kill comes before it closes the pipe, so a
# kill always lands first
OUTLIVE_S = 2.0
# units: seconds. How long a stalled stand-in stays silent, or a lingering one runs on, well past a test's time bound
STALL_S = 5.0
# why: gcloud 587.0.0's words for a login whose refresh needs a prompt it can't give, and for an account with no
# credentials (`googlecloudsdk/core/credentials/exceptions.py` and `store.py`), after its command's ERROR prefix
REAUTH = (
    "There was a problem refreshing auth tokens for account {account}: Reauthentication failed. cannot prompt during "
    "non-interactive execution.\nPlease run:\n\n  $ gcloud auth login\n\nto obtain new credentials.\n\nIf you have "
    "already logged in with a different account, run:\n\n  $ gcloud config set account ACCOUNT\n\nto select an "
    "already authenticated account to use.\n"
)
NO_CREDENTIALS = (
    "Your current active account [{account}] does not have any valid credentials\nPlease run:\n\n  $ gcloud auth "
    "login\n\nto obtain new credentials.\n\nFor service account, please activate it first:\n\n  $ gcloud auth "
    "activate-service-account ACCOUNT\n"
)
HOME = Path(os.environ["STAND_IN_STATE"])
STATE = json.loads((HOME / "state.json").read_text(encoding="utf-8"))
NAME = Path(sys.argv[0]).name
WORDS = sys.argv[1:]
# why: what a uvx call adds to its row, the folders that decide where uv keeps its cache and Pythons
UV_VARIABLES = ("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "XDG_CACHE_HOME", "XDG_DATA_HOME")
RAN_BY = {"uv": {name: os.environ.get(name) for name in UV_VARIABLES}} if NAME == "uvx" else {}
given_key = os.environ.get("VAST_API_KEY")


def uvx() -> int:
    """uvx's run of `python -c` in the environment it makes for the requirement after `--from`, as the vast client asks
    it where that environment's tool is: the stand-in linked under the tool's name there."""
    tool = WORDS[WORDS.index("--from") + 1].split("==")[0]
    environment = HOME / "uv-environment"
    environment.mkdir(exist_ok=True)
    if not (environment / tool).exists():
        (environment / tool).symlink_to(Path(sys.argv[0]).resolve())
    sys.stdout.write(f"{environment / tool}\n")
    return 0


def vastai() -> int:
    """vast CLI 1.5.1's `show user --raw`."""
    if WORDS != ["show", "user", "--raw"]:
        sys.stderr.write(f"vastai: error: unrecognized arguments: {WORDS}\n")
        return 2
    if STATE.get("vast_down"):
        sys.stderr.write(
            'Traceback (most recent call last):\n  File "vastai", line 8, in <module>\n    sys.exit(main())\n'
            "requests.exceptions.ConnectionError: HTTPSConnectionPool(host='console.vast.ai', port=443): Max retries "
            f'exceeded with url: /api/v0/users/current?api_key={given_key} (Caused by NameResolutionError("Failed '
            "to resolve 'console.vast.ai'\"))\n"
        )
        return 1
    home = Path(os.environ["HOME"])
    saved = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "vastai"
    if not (saved / "vast_api_key").exists() and (home / ".vast_api_key").exists():
        saved.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(home / ".vast_api_key", saved / "vast_api_key")
    key = given_key
    if key != STATE["vast_key"] and (saved / "vast_tfa_key").exists():
        sys.stdout.write("Failed with error 401: Your 2FA session has expired.\n")
        (saved / "vast_tfa_key").unlink()
        key = (saved / "vast_api_key").read_text(encoding="utf-8").strip()
        sys.stdout.write(f"Trying again with your normal API Key from {saved / 'vast_api_key'}...\n")
    if key != STATE["vast_key"]:
        sys.stderr.write('{"error": true, "status_code": 401, "msg": "Invalid user key"}\n')
        return 0
    email = STATE.get("vast_email", "alice@example.com")
    record = {"id": 7, "credit": STATE["credit"], "balance": 0.0, "email": email, "note": STATE.get("vast_note")}
    sys.stdout.write(json.dumps(record))
    return 0


def gcloud() -> int:
    """gcloud's configuration listing and its token for one configuration."""
    configurations = STATE["configurations"]
    match WORDS:
        case ["config", "configurations", "list", shape] if shape.startswith("--format=json(name,is_active,"):
            rows = [
                {
                    "name": name,
                    "is_active": name == STATE.get("active"),
                    "properties": {"core": {key: value for key, value in core.items() if key != "impersonate"}},
                }
                for name, core in configurations.items()
            ]
            sys.stdout.write(json.dumps(rows))
            return 0
        case ["auth", "print-access-token", flag, "--quiet"] if flag.startswith("--configuration="):
            name = flag.removeprefix("--configuration=")
            return token(name, configurations.get(name, {}))
    sys.stderr.write(f"ERROR: (gcloud) unrecognized arguments: {WORDS}\n")
    return 2


def token(name: str, configuration: dict[str, str]) -> int:
    """The access token gcloud prints for the configuration `name`, or its refusal."""
    if handed := os.environ.get("CLOUDSDK_AUTH_ACCESS_TOKEN"):
        sys.stdout.write(f"{handed}\n")
        return 0
    account = os.environ.get("CLOUDSDK_CORE_ACCOUNT") or configuration.get("account")
    tokens = STATE["tokens"]
    if name in STATE.get("lapsed", []) or account not in tokens:
        words = REAUTH if account in tokens else NO_CREDENTIALS
        sys.stderr.write(f"ERROR: (gcloud.auth.print-access-token) {words.format(account=account)}")
        return 1
    if impersonated := configuration.get("impersonate"):
        sys.stderr.write(
            "WARNING: This command is using service account impersonation. All API calls will be executed as "
            f"[{impersonated}].\n"
        )
    sys.stdout.write(f"{tokens[impersonated or account]}\n")
    return 0


def aws() -> int:
    """The AWS CLI's identity read, its profile given in one word or two."""
    match WORDS:
        case ["sts", "get-caller-identity", flag, *_] if flag.startswith("--profile="):
            return identity(flag.removeprefix("--profile="))
        case ["sts", "get-caller-identity", "--profile", profile, *_]:
            return identity(profile)
    sys.stderr.write(f"\naws: [ERROR]: unrecognized arguments: {WORDS}\n")
    return 252


def identity(profile: str) -> int:
    """STS's answer for `profile`, or the AWS CLI's error."""
    profiles, errors = STATE["profiles"], STATE.get("aws_errors", {})
    if profile in profiles and profile not in errors:
        arn = f"arn:aws:iam::{profiles[profile]}:user/alice"
        sys.stdout.write(json.dumps({"UserId": "AIDA", "Account": profiles[profile], "Arn": arn}))
        return 0
    error = errors.get(profile, f"The config profile ({profile}) could not be found")
    sys.stderr.write(f"\naws: [ERROR]: {error}\n")
    return 255


with (HOME / "calls.jsonl").open("a", encoding="utf-8") as calls:
    row = {"cli": NAME, "words": WORDS, "key": given_key is not None, "pid": os.getpid()}
    calls.write(json.dumps(row | RAN_BY) + "\n")
if NAME in STATE.get("stall", []):
    time.sleep(STALL_S)
try:
    status = {"vastai": vastai, "gcloud": gcloud, "aws": aws, "uvx": uvx}[NAME]()
    sys.stdout.flush()
except BrokenPipeError:
    time.sleep(OUTLIVE_S)
    (HOME / "outlived").mkdir(exist_ok=True)
    (HOME / "outlived" / str(os.getpid())).touch()
    # why: stdout's buffer still holds the reply, and the interpreter's exit would flush it into the closed pipe
    os._exit(1)
(HOME / "answered").mkdir(exist_ok=True)
(HOME / "answered" / str(os.getpid())).touch()
if NAME in STATE.get("linger", []):
    sys.stderr.flush()
    os.close(1)
    os.close(2)
    time.sleep(STALL_S)
    # why: both of its output's descriptors are closed, which the interpreter's exit would flush to
    os._exit(status)
sys.exit(status)
