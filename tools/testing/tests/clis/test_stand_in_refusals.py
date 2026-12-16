"""Each stand-in the rental tools' tests run in place of a real CLI, handed a call that CLI's parser refuses, beside
the real CLI (`conftest.Clis`). A stand-in that took such a call would let the unit lane pass a flag, value or
positional that every rental fails on, as gcloud's stand-in took the delete's `--async` that gcloud 587.0.0 refused.

Each row plants one fault a stand-in reads: an option the command lacks, a value of the wrong type or none, where the
word after an option is one argparse reads as an option, a positional of the wrong type, a required flag missing, or a
misspelt ssh option. The stand-in must end the call with its real CLI's usage status and print the line that names
that fault, and the real CLI must refuse the same words with that line, so a row either refused for another reason
can't pass. The vast rows run on each of the three vast stand-ins: gpu-run's and placement's programs, and the one
`test_gpu_run.py` writes for itself, read from that file's STAND_IN as its `stand_in` writes it.
"""

import ast
import runpy
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest

from pluralis.testing import ssh_stand_in

TESTS: Final = Path(__file__).parent.parent
PLACEMENT_STAND_IN: Final = Path(__file__).parents[4] / "cli" / "tests" / "placement" / "stand_in.py"
# units: seconds. A stand-in refuses a call before it reads any state, so one that hasn't ended by then has hung
STAND_IN_S: Final = 30.0
# why: the status each CLI's parser ends a refused call with: argparse's 2 for gcloud and vast's CLI, the AWS CLI's
# 252, and ssh's 255, which scp ends with too when ssh refuses the options scp hands it
USAGE: Final = {"gcloud": 2, "vastai": 2, "aws": 252, "ssh": 255, "scp": 255}
# why: the global options the tools end every call to these CLIs with, added after each row's words
GLOBALS: Final = {
    "gcloud": ["--configuration=example", "--project=example-project", "--quiet"],
    "aws": ["--profile", "example-agent", "--region", "us-east-1", "--output", "json"],
}
VAST: Final = [
    (["destroy", "instance", "7001", "-y", "--async"], "unrecognized arguments: --async"),
    (["create", "instance", "52190818", "--disk", "64GB"], "argument --disk: invalid float value: '64GB'"),
    (["create", "instance", "52190818", "--label", "-x"], "argument --label: expected one argument"),
    (["show", "instance", "seven"], "invalid int value: 'seven'"),
    (["create", "instance", "52190818", "--env", "-h box1 -p 70000:70000"], "argument --env: expected one argument"),
    (["create", "instance", "52190818", "--label", "--env=a b"], "argument --label: expected one argument"),
]
MISSPELT: Final = {
    "ssh": ["-o", "StrictHostKeyCheckng=no", "-p", "1", "root@127.0.0.1", "true"],
    "scp": ["-q", "-o", "StrictHostKeyCheckng=no", "-P", "1", "/dev/null", "root@127.0.0.1:/root/copy"],
}
REFUSED: Final = [
    ("gcloud", ["compute", "instances", "delete", "1", "--zone=us-east4-c", "--async"], VAST[0][1]),
    *[(f"{owner} vastai", words, line) for owner in ("gpu-run", "gpu-run-test", "placement") for words, line in VAST],
    ("aws", ["ec2", "terminate-instances", "--instance-ids", "i-0", "--no-such"], "Unknown options: --no-such"),
    ("aws", ["ec2", "terminate-instances"], "the following arguments are required: --instance-ids"),
    *[
        (
            "aws",
            ["ec2", "create-security-group", "--group-name", "g", "--description", value],
            "argument --description: expected one argument",
        )
        for value in ("-x", "--group-name=a b")
    ],
    *[
        (f"{owner} {cli}", words, "Bad configuration option")
        for owner in ("gpu-run", "placement", "ring")
        for cli, words in MISSPELT.items()
    ],
]


@pytest.fixture(scope="session")
def placement_programs(kept_program: Callable[[str, str], Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The folder of placement's stand-ins, as its fixture makes them: vastai linked to its kept program, which runs
    without site, and ssh and scp linked to its kept shell program (`stand_in.py`'s SHELL)."""
    folder = tmp_path_factory.mktemp("placement-stand-in")
    program = kept_program("stand_in", f"#!{sys.executable} -S\n" + PLACEMENT_STAND_IN.read_text(encoding="utf-8"))
    shell = kept_program("stand_in.sh", runpy.run_path(str(PLACEMENT_STAND_IN))["SHELL"])
    (folder / "vastai").symlink_to(program)
    for name in MISSPELT:
        (folder / name).symlink_to(shell)
    return folder


@pytest.fixture
def stand_ins(
    program: Path, placement_programs: Path, gcp_project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, list[str]]:
    """The command that runs each stand-in by the name of the CLI it stands in for: gcloud's, the AWS CLI's, gpu-run's
    and placement's vastai, ssh and scp, `test_gpu_run.py`'s vastai, beside the empty record of instances it reads
    first, and the ring launcher's ssh and scp (`ssh_stand_in`)."""
    (tmp_path / "gpu-run").mkdir()
    (tmp_path / "gpu-run" / "vastai").symlink_to(program)
    module = ast.parse((TESTS / "test_gpu_run.py").read_text())
    script = next(
        ast.literal_eval(node.value)
        for node in module.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "STAND_IN"
    )
    (tmp_path / "gpu-run-test").mkdir()
    (tmp_path / "gpu-run-test" / "instances.json").write_text("[]")
    (tmp_path / "gpu-run-test" / "vastai").write_text(script.replace("@PYTHON@", sys.executable))
    (tmp_path / "gpu-run-test" / "vastai").chmod(0o755)
    aws = tmp_path / "aws"
    aws.mkdir()
    (aws / "aws").write_text(f"#!{sys.executable}\n" + (TESTS / "aws_stand_in.py").read_text())
    (aws / "aws").chmod(0o755)
    monkeypatch.setenv("STAND_IN_AWS", str(aws))
    ring = ssh_stand_in.install(tmp_path / "ring")
    return {
        "gcloud": [str(gcp_project / "gcloud")],
        "aws": [str(aws / "aws")],
        **{f"{owner} vastai": [str(tmp_path / owner / "vastai")] for owner in ("gpu-run", "gpu-run-test")},
        **{f"gpu-run {cli}": [str(program.with_name("bin") / cli)] for cli in MISSPELT},
        **{f"placement {cli}": [str(placement_programs / cli)] for cli in ("vastai", *MISSPELT)},
        **{f"ring {cli}": [str(ring / cli)] for cli in MISSPELT},
    }


@pytest.mark.assertion("CLI-2")
@pytest.mark.parametrize(
    ("stand_in", "words", "line"), REFUSED, ids=[f"{stand_in}: {shlex.join(words)}" for stand_in, words, _ in REFUSED]
)
def test_each_stand_in_refuses_what_its_real_cli_refuses(
    clis, stand_ins: dict[str, list[str]], stand_in: str, words: list[str], line: str
):
    """The stand-in ends a call its real CLI refuses with that CLI's usage status and the line naming the planted
    fault, and the real CLI refuses the same words with that line. A stand-in that took the call, or that failed it
    for another reason (a missing state file, a closed connection), fails here."""
    cli = stand_in.rsplit(maxsplit=1)[-1]
    called = [*words, *GLOBALS.get(cli, [])]
    done = subprocess.run(
        [*stand_ins[stand_in], *called], capture_output=True, text=True, check=False, timeout=STAND_IN_S
    )
    real = clis.run(cli, called)

    assert (done.returncode, line in done.stderr, line in real.output) == (USAGE[cli], True, True), (
        f"{done.stderr} | {real.output}"
    )
