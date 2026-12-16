"""The hooks' lanes on the hook box, against a scratch repository and a box that is a folder here, reached through a
stand-in for ssh that runs each command in that folder."""

import importlib.util
import io
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
LOCAL = REPO / "tools" / "runner" / "hook_lanes.py"
BOX = REPO / "tools" / "runner" / "hook_box.py"
# why: the stand-in takes the command after the host as ssh does; it refuses every call while the box is down, drops
# each call whose command holds BOX_DROPS, sends the file BOX_RESULTS names as the box's results, and answers the
# control socket's check and the shared connection's start at once
SSH = f"""#!{sys.executable}
import os, subprocess, sys
args = sys.argv[1:]
if os.environ.get("BOX_DOWN"):
    sys.exit(255)
if "-O" in args or "-fN" in args:
    sys.exit(0)
command = " ".join(args[args.index("box") + 1 :])
drops = os.environ.get("BOX_DROPS")
if drops and drops in command:
    sys.exit(255)
results = os.environ.get("BOX_RESULTS")
if results and "tar -cf" in command:
    with open(results, "rb") as archive:
        sys.stdout.buffer.write(archive.read())
    sys.exit(0)
home = os.environ["BOX_HOME"]
sys.exit(subprocess.run(["sh", "-c", command], cwd=home, env={{**os.environ, "HOME": home}}).returncode)
"""
# why: the lanes' stand-in records where it ran and with what, in out/, which is ignored as the real out/ is, and
# exits with LANE_EXIT
CHECK = '#!/bin/sh\nmkdir -p out && echo "$*" >> out/ran.log\nexit "${LANE_EXIT:-0}"\n'
STUB = '#!/bin/sh\nexit "${SETUP_EXIT:-0}"\n'
# why: the box side reads its disk's free space through os.statvfs, and the box here is a folder on this machine, whose
# disk holds whatever it holds; each python3 the box's environment starts imports this from PYTHONPATH, which reports
# BOX_FREE bytes free on any path, 1 TiB when it is unset
DISK = """import os

_statvfs = os.statvfs


def statvfs(path):
    disk = _statvfs(path)
    free = int(os.environ.get("BOX_FREE", 2**40)) // disk.f_frsize
    return os.statvfs_result((*disk[:3], free, free, *disk[5:]))


os.statvfs = statvfs
"""
# why: the laptop's guard records each call's arguments in GUARD_LOG, refuses a call that isn't `--minutes N --
# COMMAND` with exit 2 as safe-test does, refuses with GUARD_EXIT when it is set, and otherwise runs COMMAND as a
# child, as safe-test does, so it stays the hook's ancestor
GUARD = """#!/bin/sh
echo "$*" >> "$GUARD_LOG"
[ "$1" = --minutes ] && [ "$3" = -- ] || exit 2
case "$2" in ''|0*|*[!0-9]*) exit 2 ;; esac
if [ -n "$GUARD_EXIT" ]; then exit "$GUARD_EXIT"; fi
shift 3
"$@"
"""
# why: the box's cargo records each call where the lanes' stand-in does, so the record shows the order, answers
# `install --list` with CARGO_LIST and ends an install with CARGO_EXIT
CARGO = """#!/bin/sh
mkdir -p out && echo "cargo $*" >> out/ran.log
if [ "$1 $2" = "install --list" ]; then printf "%s" "$CARGO_LIST"; exit 0; fi
exit "${CARGO_EXIT:-0}"
"""
# why: the Rust workflow's pins in the forms YAML allows an install step: two quoted on a line, a space after the
# comma, then one bare, each with a comment after it
PINS = """steps:
  - uses: taiki-e/install-action@v2
    with:
      tool: "cargo-deny@0.20.2, cargo-vet@0.10.2"  # the source job's
  - uses: taiki-e/install-action@v2
    with:
      tool: cargo-nextest@0.9.148 # the build job's
"""
# why: `cargo install --list` with cargo-deny at its pin, cargo-nextest at an older release and no cargo-vet, then
# with all three at their pins
HELD = "cargo-deny v0.20.2:\n    cargo-deny\ncargo-nextest v0.9.100:\n    cargo-nextest\n"
HELD_ALL = HELD.replace("v0.9.100", "v0.9.148") + "cargo-vet v0.10.2:\n    cargo-vet\n"
HERE = "unit --report-budgets\ncontracts\n"
PLANTED = b"planted by the box\n"
# why: a call's line for each folder it removed, with what went: the folder whole, or only its build's debug folder
REMOVED = re.compile(r"the box removed (node/transport/target/debug of )?the worktree folder ([\w-]+),")
# why: an extended header that makes a regular file sparse, which tarfile writes at the size it names, 32 MiB against
# the 16 MiB cap, from one block of the archive
SPARSE = {"GNU.sparse.map": "0,0", "GNU.sparse.size": str(2**25)}


@pytest.fixture
def box(tmp_path: Path) -> dict[str, str]:
    """The environment of a run whose ssh reaches a box in a folder here, with uv and rustup stand-ins there that
    exit with SETUP_EXIT, and cargo's (CARGO), whose home holds the laptop's guard (GUARD), which logs to guard.log,
    and whose python3 reads the box's disk through DISK."""
    home = tmp_path / "box"
    tools = tmp_path / "bin"
    laptop = tmp_path / "laptop"
    site = tmp_path / "site"
    for folder, name, text in [
        (tools, "ssh", SSH),
        (site, "sitecustomize.py", DISK),
        (laptop / ".local" / "bin", "safe-test", GUARD),
        (home / ".local" / "bin", "uv", STUB),
        (home / ".local" / "bin", "rustup", STUB),
        (home / ".local" / "bin", "cargo", CARGO),
    ]:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
        (folder / name).chmod(0o755)
    config = tmp_path / "ssh_config"
    config.write_text("Host box\n", encoding="utf-8")
    return {
        **os.environ,
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": str(site),
        "BOX_HOME": str(home),
        "HOME": str(laptop),
        "GUARD_LOG": str(tmp_path / "guard.log"),
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "lanes.box",
        "GIT_CONFIG_VALUE_0": str(config),
    }


@pytest.fixture
def repo(scratch):
    """A scratch repository with one commit: two files, the lanes' stand-in, a toolchain file and an ignore rule."""
    scratch.write(".gitignore", "out/\nignored/\n")
    scratch.write("a.txt", "committed\n")
    scratch.write("b.txt", "kept\n")
    scratch.write("rust-toolchain.toml", '[toolchain]\nchannel = "1.99.1"\n')
    scratch.write("tools/check", CHECK)
    (scratch.root / "tools" / "check").chmod(0o755)
    scratch.run("git", "add", "-A")
    scratch.run("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "one")
    return scratch


def lanes(repo, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    """Run tools/hook-lanes's logic from the scratch repository's root."""
    return repo.run(sys.executable, str(LOCAL), *args, env=env)


def held(env: dict[str, str]) -> Path:
    """The one worktree folder on the box."""
    [folder] = (Path(env["BOX_HOME"]) / "hook" / "wt").iterdir()
    return folder


def ran(repo) -> str | None:
    """What the lanes' stand-in recorded in this folder's out/, or None when it holds no record."""
    log = repo.root / "out" / "ran.log"
    return log.read_text(encoding="utf-8") if log.exists() else None


def removed(said: str) -> list[str]:
    """The folders a call says it removed, in order, each as `name/debug` when only its build's debug folder went."""
    return [f"{name}/debug" if build else name for build, name in REMOVED.findall(said)]


def hostile(path: Path, name: str, header: dict[str, object]) -> Path:
    """A results archive as a hostile box could send it: out/ok.json, then a member `name`, a regular file holding
    PLANTED unless `header` makes it a link, or a sparse file through its extended header."""
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as archive:
        ok = tarfile.TarInfo("out/ok.json")
        ok.size = 3
        archive.addfile(ok, io.BytesIO(b"{}\n"))
        member = tarfile.TarInfo(name)
        for field, value in header.items():
            setattr(member, field, value)
        if member.isreg():
            member.size = len(PLANTED)
        archive.addfile(member, io.BytesIO(PLANTED) if member.isreg() else None)
    return path


@pytest.mark.assertion("RUNNER-21")
def test_the_box_runs_the_lanes_on_exactly_the_staged_tree(repo, box):
    """The box holds the staged tree, never the working tree: a change staged and then edited again arrives as
    staged, an untracked and an ignored file stay here, the unit lane runs as given, so its budgets hold, and a file
    deleted for the next commit, or one left untracked on the box, is gone from the box at the next run, whose results
    here hold that run's lanes only. Both runs print the staged tree's id."""
    repo.write("a.txt", "staged\n")
    repo.run("git", "add", "a.txt")
    repo.write("a.txt", "edited after staging\n")
    repo.write("untracked.txt", "never sent\n")
    repo.write("ignored/x.txt", "never sent\n")
    tree = repo.run("git", "write-tree").stdout.strip()
    first = lanes(repo, box, "commit", "unit", "contracts")
    folder = held(box)
    assert (first.returncode, f"staged tree {tree}" in first.stdout) == (0, True), first.stdout + first.stderr
    assert (folder / "a.txt").read_text(encoding="utf-8") == "staged\n"
    assert not (folder / "untracked.txt").exists()
    assert not (folder / "ignored").exists()
    assert ran(repo) == "unit\ncontracts\n"
    repo.run("git", "rm", "-q", "b.txt")
    (folder / "stray.txt").write_text("left untracked on the box\n", encoding="utf-8")
    tree = repo.run("git", "write-tree").stdout.strip()
    second = lanes(repo, box, "commit", "unit")
    assert (second.returncode, f"the box holds exactly tree {tree}" in second.stdout) == (0, True), second.stdout
    assert not (folder / "b.txt").exists()
    assert not (folder / "stray.txt").exists()
    assert ran(repo) == "unit\n"


@pytest.mark.assertion("RUNNER-21")
@pytest.mark.parametrize("drift", ["deleted", "untracked", "mode"])
def test_a_copy_that_drifts_from_the_named_tree_runs_no_lane(repo, box, drift):
    """A copy that differs from the tree the hook named, by a file it lost, a file it gained or a mode it changed, is
    refused with exit 65 before any lane runs, naming the named tree."""
    commit = repo.run("git", "rev-parse", "HEAD").stdout.strip()
    tree = repo.run("git", "rev-parse", "HEAD^{tree}").stdout.strip()
    hook = Path(box["BOX_HOME"]) / "hook"
    hook.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "--bare", str(hook / "repo.git")], check=True)
    repo.run("git", "send-pack", str(hook / "repo.git"), f"{commit}:refs/hook/one")
    run = {**box, "HOME": box["BOX_HOME"]}
    subprocess.run([sys.executable, str(BOX), "copy", "one", commit], env=run, check=True)
    folder = hook / "wt" / "one"
    if drift == "deleted":
        (folder / "b.txt").unlink()
    elif drift == "untracked":
        (folder / "c.txt").write_text("not in the tree\n", encoding="utf-8")
    else:
        (folder / "a.txt").chmod(0o755)
    refused = subprocess.run(
        [sys.executable, str(BOX), "check", "one", tree, "unit"], env=run, capture_output=True, text=True, check=False
    )
    assert (refused.returncode, f"not the named tree {tree}" in refused.stdout) == (65, True), refused.stdout
    assert not (folder / "out").exists()


@pytest.mark.assertion("RUNNER-21")
def test_a_copy_that_drifts_on_the_box_fails_the_hook_with_no_lane_run(repo, box, tmp_path):
    """A box copy that drifts from the staged tree, here through a checkout hook on the box that edits a file, fails
    the hook with 65 naming the named tree, and no lane runs there or here, as one would if the refusal were read as a
    box that can't run them."""
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    (hooks / "post-checkout").write_text("#!/bin/sh\necho drift >> a.txt\n", encoding="utf-8")
    (hooks / "post-checkout").chmod(0o755)
    tree = repo.run("git", "write-tree").stdout.strip()
    env = {**box, "GIT_CONFIG_COUNT": "2", "GIT_CONFIG_KEY_1": "core.hooksPath", "GIT_CONFIG_VALUE_1": str(hooks)}
    result = lanes(repo, env, "commit", "unit")
    assert (result.returncode, f"not the named tree {tree}" in result.stdout) == (65, True), result.stdout
    assert ran(repo) is None


@pytest.mark.assertion("RUNNER-24")
@pytest.mark.parametrize(
    ("given", "held", "record"),
    [
        pytest.param(
            ("rust --only nextest", "lint --only typecheck"),
            HELD,
            "cargo install --list\ncargo install --locked --quiet cargo-vet@0.10.2 cargo-nextest@0.9.148\n"
            "rust --only nextest\nlint --only typecheck\n",
            id="rust-lane",
        ),
        pytest.param(("rust --only deny",), HELD_ALL, "cargo install --list\nrust --only deny\n", id="every-pin-held"),
        pytest.param(("lint --only typecheck",), HELD, "lint --only typecheck\n", id="no-rust-lane"),
    ],
)
def test_a_push_runs_its_lanes_on_the_box_with_the_cargo_tools_ci_pins(repo, box, given, held, record):
    """A push runs its lanes on the box as given, and before a rust lane the box installs, in one `cargo install
    --locked`, each tool the Rust workflow pins that cargo's list lacks at its pin: cargo-vet, missing, and
    cargo-nextest, at an older release, never cargo-deny, held at its pin. With every pin held it installs nothing,
    since `cargo install` with no crate fails at the repository's root and would send every warm push's lanes here,
    and without a rust lane it asks cargo nothing, so no other lane waits on an install."""
    repo.write(".github/workflows/rust.yml", PINS)
    repo.run("git", "add", ".github/workflows/rust.yml")
    result = lanes(repo, {**box, "CARGO_LIST": held}, "push", *given)
    assert (result.returncode, "passed on the box" in result.stdout) == (0, True), result.stdout + result.stderr
    assert ran(repo) == record


@pytest.mark.assertion("RUNNER-24")
def test_the_box_reads_each_cargo_tool_the_rust_workflow_installs():
    """The box reads the pins of the repository's own Rust workflow as YAML does, each `tool` an install step
    names, in order, so an edit to that file's form can't drop a pin and leave the box on an older release than CI's
    runners install."""
    spec = importlib.util.spec_from_file_location("hook_box", BOX)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    text = (REPO / module.CARGO_PINS).read_text(encoding="utf-8")
    steps = [step for job in yaml.safe_load(text)["jobs"].values() for step in job["steps"]]
    values = [str(step.get("with", {}).get("tool", "")) for step in steps]
    named = [item.strip() for value in values for item in value.split(",") if item.strip()]
    assert module.cargo_pins(text) == named


@pytest.mark.assertion("RUNNER-24")
@pytest.mark.parametrize(
    ("workflow", "change", "said"),
    [
        pytest.param(
            "steps:\n  - with:\n      tool: cargo-nextest\n", {}, "as name@version: 'cargo-nextest'", id="no-release"
        ),
        pytest.param(
            "steps:\n  - with:\n      tool: cargo-deny@0.20.2,\n        cargo-nextest@0.9.148\n",
            {},
            "as name@version: ''",
            id="value-on-two-lines",
        ),
        pytest.param(
            "steps:\n  - with:\n      tool: --locked@1.0.0, cargo-nextest@0.9\n",
            {},
            "as name@version: '--locked@1.0.0', 'cargo-nextest@0.9'",
            id="flag-or-partial-release",
        ),
        pytest.param("steps: []\n", {}, "pins no cargo tool", id="no-tool-line"),
        pytest.param(PINS, {"CARGO_EXIT": "101"}, "returned non-zero exit status 101", id="install-fails"),
    ],
)
def test_a_push_whose_cargo_tools_the_box_cannot_ready_runs_its_lanes_here(repo, box, workflow, change, said):
    """A Rust workflow that pins no release of a tool, a value the box can't read whole, such as one continued on
    the next line, a pin that would reach cargo as a flag or at a partial release, no tool at all, and an install that
    fails each make the box refuse to ready its copy, said in one line, rather than run whatever release it holds, and
    the lanes run here."""
    repo.write(".github/workflows/rust.yml", workflow)
    repo.run("git", "add", ".github/workflows/rust.yml")
    result = lanes(repo, {**box, **change}, "push", "rust --only nextest")
    fell_back = "the box could not ready its copy, so the lanes run here through safe-test\n" in result.stdout
    assert (result.returncode, said in result.stdout, fell_back) == (0, True, True), result.stdout + result.stderr
    assert ran(repo) == "rust --only nextest\n"


@pytest.mark.assertion("RUNNER-24")
def test_each_hook_lanes_call_runs_only_by_hand():
    """Both `tools/hook-lanes` hooks in the pre-commit configuration, `commit` and `push`, run only at the manual
    stage, so no commit or push waits on a local run of the lanes, which CI runs on every push."""
    config = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hooks = [hook for group in config["repos"] for hook in group["hooks"]]
    calls = [hook for hook in hooks if hook["entry"].startswith("tools/hook-lanes")]
    staged = {hook["entry"].split()[1]: hook.get("stages", config["default_stages"]) for hook in calls}
    assert staged == {"commit": ["manual"], "push": ["manual"]}


@pytest.mark.assertion("RUNNER-22")
@pytest.mark.parametrize(
    ("change", "code", "said", "record"),
    [
        pytest.param({"GIT_CONFIG_VALUE_0": ""}, 0, "no box set", HERE, id="no-box-set"),
        pytest.param({"BOX_DOWN": "1"}, 0, "did not answer", HERE, id="box-does-not-answer"),
        pytest.param({"BOX_DROPS": "git-receive-pack"}, 0, "copy to the box failed", HERE, id="copy-fails"),
        pytest.param({"SETUP_EXIT": "1"}, 0, "could not ready its copy", HERE, id="box-setup-fails"),
        pytest.param({"BOX_DROPS": "python3"}, 0, "connection to the box dropped", HERE, id="run-drops"),
        pytest.param({"LANE_EXIT": "255"}, 1, "failed on the box", "unit\n", id="lane-exits-255-on-the-box"),
        pytest.param({"GIT_CONFIG_VALUE_0": "/nowhere/ssh_config"}, 64, "which is no file", None, id="no-such-file"),
    ],
)
def test_the_lanes_run_here_only_when_the_box_is_unset_or_cannot_run_them(repo, box, change, code, said, record):
    """With no box set, a box that doesn't answer, a copy that fails, a box that can't ready its copy or a run whose
    connection drops, the lanes run here, the unit lane reporting its budgets, and the hook says why in one line; a
    lane's own exit 255 on the box fails the hook as the box ran it, never read as a dropped connection that reruns it
    here; and a setting that names no file is refused with no lane run."""
    result = lanes(repo, {**box, **change}, "commit", "unit", "contracts")
    assert (result.returncode, said in result.stdout + result.stderr) == (code, True), result.stdout + result.stderr
    assert ran(repo) == record


@pytest.mark.assertion("RUNNER-26")
@pytest.mark.parametrize(
    ("guard", "lane_exit", "code", "calls", "record"),
    [
        pytest.param("installed", "0", 0, 1, HERE, id="through-the-guard-once"),
        pytest.param("installed", "3", 3, 1, "unit --report-budgets\n", id="failing-lane-through-the-guard"),
        pytest.param("refusing", "0", 75, 1, None, id="guard-refuses"),
        pytest.param("above-this-hook", "0", 0, 1, HERE, id="already-under-the-guard"),
        pytest.param("absent", "0", 0, 0, HERE, id="no-guard-installed"),
        pytest.param("absent", "3", 3, 0, "unit --report-budgets\n", id="failing-lane-with-no-guard"),
    ],
)
def test_the_lanes_here_run_in_one_call_of_the_laptops_guard(repo, box, guard, lane_exit, code, calls, record):
    """With no box set, the lanes run here in one call of the laptop's guard, stopping at the first failing lane, and
    the guard's refusal fails the hook with its exit 75 and no lane run. A hook started below the guard, as a commit
    made through it is, a few processes down, runs them directly, since a second call would wait on the lock the first
    holds; so does a laptop with no guard installed."""
    stand_in = Path(box["HOME"]) / ".local" / "bin" / "safe-test"
    env = {**box, "GIT_CONFIG_VALUE_0": "", "LANE_EXIT": lane_exit}
    if guard == "refusing":
        env["GUARD_EXIT"] = "75"
    command = [sys.executable, str(LOCAL), "commit", "unit", "contracts"]
    if guard == "above-this-hook":
        # why: `; exit $?` keeps sh from exec'ing the hook, so sh stands between it and the guard, as git does
        command = [str(stand_in), "--minutes", "1", "--", "sh", "-c", f"{shlex.join(command)}; exit $?"]
    if guard == "absent":
        stand_in.unlink()
    result = repo.run(*command, env=env)
    log = Path(box["GUARD_LOG"])
    logged = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    assert (result.returncode, len(logged), ran(repo)) == (code, calls, record), result.stdout + result.stderr


@pytest.mark.assertion("RUNNER-23")
@pytest.mark.parametrize(
    ("name", "header"),
    [
        pytest.param("tools/check", {}, id="file-outside-out"),
        pytest.param("out/../planted.txt", {}, id="path-climbing-out-of-out"),
        pytest.param("out/link", {"type": tarfile.SYMTYPE, "linkname": "../tools/check"}, id="link-to-tools-check"),
        pytest.param("out", {}, id="file-named-out"),
        pytest.param("out/big.json", {"pax_headers": SPARSE}, id="sparse-file-past-the-cap"),
    ],
)
def test_results_from_the_box_write_nothing_here_outside_out(repo, box, tmp_path, name, header):
    """A results archive holding anything but the folder out/ and regular files and folders under it, such as a link,
    a file named out or a sparse file, which would be written at any size its header names, is refused by name and
    fails the hook, and nothing is written here: not tools/check, which the next commit would run, not a planted file,
    and not the archive's own out/ok.json."""
    env = {**box, "BOX_RESULTS": str(hostile(tmp_path / "results.tar", name, header))}
    result = lanes(repo, env, "commit", "unit")
    said = ("refused the box's results" in result.stdout, name in result.stdout)
    assert (result.returncode, *said) == (65, True, True), result.stdout + result.stderr
    assert (repo.root / "tools" / "check").read_text(encoding="utf-8") == CHECK
    assert not (repo.root / "planted.txt").exists()
    assert not (repo.root / "out").exists()


@pytest.mark.assertion("RUNNER-23")
def test_results_past_the_cap_are_refused_with_nothing_written(repo, box, tmp_path):
    """Results from the box past 16 MiB are refused unread and fail the hook, so a box can't make this laptop hold and
    write as much as it sends: here an archive of one 16 MiB file under out/, which the member check alone takes."""
    big = tmp_path / "results.tar"
    with tarfile.open(big, "w") as archive:
        member = tarfile.TarInfo("out/big.bin")
        member.size = 2**24
        archive.addfile(member, io.BytesIO(bytes(member.size)))
    result = lanes(repo, {**box, "BOX_RESULTS": str(big)}, "commit", "unit")
    assert (result.returncode, "past 16 MiB" in result.stdout) == (65, True), result.stdout + result.stderr
    assert not (repo.root / "out").exists()


@pytest.mark.assertion("RUNNER-23")
def test_results_this_folder_cannot_write_fail_the_hook_in_one_line(repo, box, tmp_path):
    """Results this folder can't write, here a member whose name holds a NUL byte, which no path can, fail the hook
    with 65 in one line rather than a traceback."""
    archive = hostile(tmp_path / "results.tar", "out/nul", {"pax_headers": {"path": "out/a\x00b"}})
    result = lanes(repo, {**box, "BOX_RESULTS": str(archive)}, "commit", "unit")
    said = ("could not be read or written here" in result.stdout, "Traceback" in result.stderr)
    assert (result.returncode, *said) == (65, True, False), result.stdout + result.stderr


@pytest.mark.assertion("RUNNER-23")
@pytest.mark.parametrize("kind", ["absolute", "climbing"], ids=["absolute-path", "path-climbing-out-with-dot-dot"])
def test_the_box_side_touches_no_folder_outside_its_own(repo, box, kind):
    """hook_box.py given a NAME that isn't one plain path component, by hand or by a bug, refuses it with exit 64
    before any git command runs, so the worktree it names keeps its unstaged edit and its untracked file; without the
    check, `copy` would force-check-out HEAD there and delete the untracked file."""
    wt = Path(box["BOX_HOME"]) / "hook" / "wt"
    name = {"absolute": str(repo.root), "climbing": os.path.relpath(repo.root, wt)}[kind]
    repo.write("a.txt", "an unstaged edit\n")
    repo.write("untracked.txt", "kept\n")
    env = {**box, "HOME": box["BOX_HOME"]}
    copied = subprocess.run(
        [sys.executable, str(BOX), "copy", name, "HEAD"], env=env, capture_output=True, check=False
    )
    assert copied.returncode == 64, copied.stderr
    assert (repo.root / "a.txt").read_text(encoding="utf-8") == "an unstaged edit\n"
    assert (repo.root / "untracked.txt").read_text(encoding="utf-8") == "kept\n"


@pytest.mark.assertion("RUNNER-25")
def test_a_box_call_removes_only_the_worktree_folders_long_unused(repo, box, tmp_path):
    """A call removes each worktree folder on the box unused for a month, a read-only folder inside it included, with
    its toolchain stamp and git's record of it, in one line each, and keeps a folder used a minute ago, one whose name
    the box side couldn't have made, a link to a folder outside and a file. Its own folder, unused as long, it marks as
    used first rather than remove and build again for the run it is about to hold."""
    hook = Path(box["BOX_HOME"]) / "hook"
    first = lanes(repo, box, "commit", "unit")
    assert first.returncode == 0, first.stdout + first.stderr
    own = held(box)
    env = {**box, "HOME": box["BOX_HOME"]}
    ref = subprocess.run(
        ["git", f"--git-dir={hook / 'repo.git'}", "rev-parse", f"refs/hook/{own.name}"],
        capture_output=True,
        text=True,
        check=True,
    )
    subprocess.run([sys.executable, str(BOX), "copy", "stale", ref.stdout.strip()], env=env, check=True)
    (hook / "stale.toolchain").write_text("1.99.1", encoding="utf-8")
    locked = hook / "wt" / "stale" / "locked"
    locked.mkdir()
    (locked / "kept.txt").write_text("a test's\n", encoding="utf-8")
    locked.chmod(0o555)
    locked.parent.chmod(0o555)
    for name in ("fresh", "by.hand"):
        (hook / "wt" / name).mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (hook / "wt" / "linked").symlink_to(outside)
    (hook / "wt" / "notes").write_text("kept\n", encoding="utf-8")
    month = time.time() - 30 * 86400
    for path in (hook / "wt" / "stale", own, hook / "wt" / "by.hand", outside, hook / "wt" / "notes"):
        os.utime(path, (month, month))

    second = lanes(repo, box, "commit", "unit")
    removals = [line for line in second.stdout.splitlines() if "removed the worktree folder" in line]
    said = ("passed on the box" in second.stdout, [" stale, " in line for line in removals])
    assert (second.returncode, *said) == (0, True, [True]), second.stdout + second.stderr
    kept = sorted(path.name for path in (hook / "wt").iterdir())
    assert kept == sorted(["fresh", "by.hand", "linked", "notes", own.name])
    listed = subprocess.run(
        ["git", f"--git-dir={hook / 'repo.git'}", "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    stale = any(line.endswith("/wt/stale") for line in listed.stdout.splitlines())
    left = (stale, (hook / "stale.toolchain").exists(), list((hook / "trash").iterdir()), outside.is_dir())
    assert left == (False, False, [], True), listed.stdout + second.stdout


@pytest.mark.assertion("RUNNER-25")
def test_a_box_call_whose_idle_folders_wont_go_still_runs_its_lanes(repo, box):
    """A call that can't move an idle folder, nor delete either of two entries already in the trash, here a trash its
    owner can't write, says so in one line for each, even on a disk short of FREE_FLOOR, whose free-space pass then
    leaves that folder alone, and runs its lanes on the box, rather than send them to the laptop for every commit
    until someone clears the box."""
    hook = Path(box["BOX_HOME"]) / "hook"
    first = lanes(repo, box, "commit", "unit")
    assert first.returncode == 0, first.stdout + first.stderr
    env = {**box, "HOME": box["BOX_HOME"]}
    ref = subprocess.run(
        ["git", f"--git-dir={hook / 'repo.git'}", "rev-parse", f"refs/hook/{held(box).name}"],
        capture_output=True,
        text=True,
        check=True,
    )
    subprocess.run([sys.executable, str(BOX), "copy", "stale", ref.stdout.strip()], env=env, check=True)
    month = time.time() - 30 * 86400
    os.utime(hook / "wt" / "stale", (month, month))
    for entry in ("stale-1", "stale-2"):
        (hook / "trash" / entry).mkdir(parents=True)
    (hook / "trash").chmod(0o555)

    second = lanes(repo, {**box, "BOX_FREE": "0"}, "commit", "unit")
    (hook / "trash").chmod(0o755)
    lines = second.stdout.splitlines()
    said = (
        sum("could not remove the worktree folder stale," in line for line in lines),
        sum("could not delete" in line for line in lines),
        "passed on the box" in second.stdout,
    )
    assert (second.returncode, *said) == (0, 1, 2, True), second.stdout + second.stderr
    assert sorted(path.name for path in (hook / "trash").iterdir()) == ["stale-1", "stale-2"]


@pytest.mark.assertion("RUNNER-25")
def test_a_box_call_empties_no_trash_that_is_a_link(repo, box, tmp_path):
    """A call whose ~/hook/trash is a link to a folder elsewhere deletes nothing there, says so in one line and runs
    its lanes on the box, rather than delete every entry of the folder the link names."""
    hook = Path(box["BOX_HOME"]) / "hook"
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "kept").mkdir(parents=True)
    hook.mkdir(parents=True)
    (hook / "trash").symlink_to(elsewhere)

    called = lanes(repo, box, "commit", "unit")
    said = sum("a link, not a folder" in line for line in called.stdout.splitlines())
    found = (called.returncode, said, "passed on the box" in called.stdout, (elsewhere / "kept").is_dir())
    assert found == (0, 1, True, True), called.stdout + called.stderr


@pytest.mark.assertion("RUNNER-27")
@pytest.mark.parametrize(
    ("floor_mib", "left", "removals", "short"),
    [
        (
            8,
            {"own": True, "oldest": False, "older": True, "linked": True, "newest": False, "recent": True},
            ["idle", "oldest/debug"],
            False,
        ),
        (
            15,
            {"own": True, "older": False, "linked": True, "newest": False, "recent": True},
            ["idle", "oldest/debug", "older/debug", "oldest"],
            False,
        ),
        (
            30,
            {"own": True, "recent": True},
            ["idle", "oldest/debug", "older/debug", "oldest", "older", "linked", "newest"],
            True,
        ),
    ],
    ids=["one-build-after-the-idle-pass", "whole-folders-after-every-other-build", "floor-out-of-reach"],
)
def test_a_box_short_of_disk_frees_the_least_recently_used_builds_then_folders(
    tmp_path, monkeypatch, capsys, floor_mib, left, removals, short
):
    """With less than its floor free (FREE_FLOOR on the box, `floor_mib` MiB here) once its idle pass has emptied the
    trash, a call removes node/transport/target/debug from its least recently used folders first, then whole folders in
    the same order with their toolchain stamps, each deleted at once and said in one line, in that order, until the
    floor is met, and says so in one more line when it can't be. It never touches its own folder, here the least
    recently used after the idle pass, a folder used a minute ago, whose hook may still be fetching its results, or a
    build reached through a link, here the call's own behind another folder's target. Without the pass, folders all
    used within IDLE_S fill the disk, and every commit's lanes fall back to the laptop."""
    hook = tmp_path / "home" / "hook"
    subprocess.run(["git", "init", "-q", "--bare", str(hook / "repo.git")], check=True)
    (hook / "trash").mkdir()
    # why: each folder's hours unused, idle's past IDLE_S, and its target: a build of its own (4 MiB), none, or a link
    # to own's; each copy holds 2 MiB
    for name, (hours, target) in {
        "idle": (7, "build"),
        "own": (5, "build"),
        "oldest": (4, "build"),
        "older": (3, "build"),
        "linked": (2, "own's"),
        "newest": (1, None),
        "recent": (1 / 60, "build"),
    }.items():
        folder = hook / "wt" / name
        folder.mkdir(parents=True)
        (folder / "copy.bin").write_bytes(bytes(2 * 2**20))
        if target == "build":
            (folder / "node/transport/target/debug").mkdir(parents=True)
            (folder / "node/transport/target/debug/deps.bin").write_bytes(bytes(4 * 2**20))
        elif target:
            (folder / "node/transport").mkdir(parents=True)
            (folder / "node/transport/target").symlink_to(hook / "wt" / "own" / "node/transport/target")
        (hook / f"{name}.toolchain").write_text("1.99.1", encoding="utf-8")
        used = time.time() - hours * 3600
        os.utime(folder, (used, used))
    capacity = sum(path.stat().st_size for path in hook.rglob("*") if path.is_file())

    def full_disk(_: object) -> os.statvfs_result:
        """A disk that holds the box's folders and nothing else, full before the call."""
        free = capacity - sum(path.stat().st_size for path in hook.rglob("*") if path.is_file())
        return os.statvfs_result((4096, 1, capacity, free, free, 0, 0, 0, 0, 255))

    spec = importlib.util.spec_from_file_location("hook_box", BOX)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(os, "statvfs", full_disk)

    module.prune("own", free_floor=floor_mib * 2**20)

    said = capsys.readouterr().out
    kept = {path.name: (path / "node/transport/target/debug").is_dir() for path in (hook / "wt").iterdir()}
    stamps = sorted(path.stem for path in hook.glob("*.toolchain"))
    found = (kept, stamps, list((hook / "trash").iterdir()), removed(said), "free its disk by hand" in said)
    assert found == (left, sorted(left), [], removals, short), said
