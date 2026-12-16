"""The hooks' lanes, `tools/hook-lanes`, run on the hook box when one is set and here otherwise.

Usage, from the repository root, as `.pre-commit-config.yaml` runs it:

    tools/hook-lanes commit LANE...
    tools/hook-lanes push LANE...
    tools/hook-lanes prepare

`commit` is the commit stage's call and `push` the pre-push stage's, and the two run their lanes the same way. Each
LANE is one `tools/check` command line in quotes, such as "unit" or "rust --only clippy". The setting is git's
`lanes.box`, the path of an ssh configuration file whose `Host box` entry reaches the box as its unprivileged user; it
lives in this clone's `.git/config`, so every worktree of the clone shares it, and it never enters the repository
(`git config lanes.box ~/.cache/gpu-run/<run>/ssh_config` turns the box on, `git config --unset lanes.box` turns it
off, and `git -c lanes.box= commit` runs one commit's lanes here). A setting that names no file is refused, since a
mistyped path would otherwise move every hook's lanes here.

With no box set, the lanes run here, and the unit lane only reports its tests over their size budgets
(`--report-budgets`), since other work on this laptop slows passing tests past them. Here they run in one call of
GUARD, the laptop's guard for local test runs, which runs one at a time across agents and refuses to start on a loaded
or full machine with exit 75 and its own line, which fails the hook with no lane run, and stops a run past its time
limit with exit 124. They run directly when GUARD
isn't installed, as on CI's runners, and when this process already runs under GUARD, as a commit made through it does,
since a second call would wait on the lock the first holds until it refused. With a box set, each call takes
the staged tree (`git write-tree`) and prints its id. pre-commit runs both stages with unstaged changes stashed, so it
is the tree the lanes would read here. For a push of this worktree's HEAD with nothing staged, that is the pushed
commit's tree; a push of another ref is checked at this worktree's index, as the lanes here would check it, not at the
commit it pushes. The tree travels as a commit object pushed with `git send-pack` to the box's bare repository, so only
the objects the box lacks are sent: a commit's is the staged tree with this worktree's HEAD as its parent and a fixed
author and date, so git counts as known everything the box already holds of the history. Untracked and ignored files
never travel. On the box, `tools/runner/hook_box.py`, sent as source, checks the commit out in this worktree's own
folder, refuses to run any lane unless that folder's tree id is the one printed here, and runs the lanes as given, so
the unit lane enforces its budgets there, one call's lanes at a time from any worktree. GitHub Actions does not enforce
the budgets, since its unit run takes `--coverage`, under which the budget step only reports. A box that doesn't answer
within PROBE_S seconds, a copy that fails or runs past COPY_S, a run past RUN_S and any exit above 65, which only the
box's side gives, since it reports a lane's own exit as 1 to 64 (a box that can't ready its copy, a dropped connection,
a box process killed), each send the lanes back here, said in one line; a refused tree (exit 65) fails the hook. Every
ssh call takes its forwarding, keepalive and shared-connection options from the command line, which outranks the file.

After a run on the box, the box's `out/`, which holds that run's results only, is written over this folder's. The
box's host can send any archive, so only an archive of at most RESULTS_BYTES is taken, and only when it holds just the
folder `out` and regular files and folders under it, with no link and no sparse file, which `tarfile` writes at
whatever size its header names. Any other archive is refused with nothing written, naming the members refused, and
one that can't be read or written here is refused in one line. A refusal fails the hook.

`prepare` makes a fresh box ready as root, once: the user `hook` with root's authorized key, uv on the system path,
`HOME` taken out of `/etc/environment` (vast's image sets it to `/root` for every login), and rustup for the user.

Exit codes: the lanes' (`tools/check`), 65 for a refused tree or results archive, 64 for a usage error or a setting
that names no file, and GUARD's own when the lanes run here: 75 when it refuses to start, 124 at its time limit.
"""

import io
import os
import shlex
import subprocess
import sys
import tarfile
import threading
import time
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Any

import hook_box

PROBE_S = 5.0  # units: s
COPY_S = 120.0  # units: s
# why: a run's out/ is about 1 MiB; the cap bounds what a box can make this laptop hold and write
RESULTS_BYTES = 16 * 2**20  # units: bytes
RESULT_TYPES = {tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE}
USAGE = 64
REFUSED = hook_box.MISMATCH
# why: the hook stages that call this, the commit stage and the pre-push stage
STAGES = {"commit", "push"}
SETTING = "lanes.box"
BUDGETED = "unit"
# why: AGENTS.md, "Tests may run on the laptop, through safe-test"
GUARD = Path.home() / ".local" / "bin" / "safe-test"
# why: safe-test's own default; the commit lanes took 92 s here, so the limit stops only a run that hangs
GUARD_MINUTES = 30
DISCONNECTED = 255
# why: the command line outranks the configuration file, so no file can forward this laptop's agent, display or ports
# to the box; keepalives end a call to a box that's gone in about 30 s; and the shared connection's socket is named
# here, since without one `ssh -fN` would leave a connection behind for every commit
SSH_OPTIONS = [
    f"-o{option}"
    for option in (
        "BatchMode=yes",
        "IdentitiesOnly=yes",
        "ForwardAgent=no",
        "ForwardX11=no",
        "ClearAllForwardings=yes",
        "ConnectTimeout=10",
        "ServerAliveInterval=10",
        "ServerAliveCountMax=3",
        "ControlPath=~/.ssh/cm-hook-lanes-%C",
    )
]
FALLBACK_REASONS = {
    None: f"the run on the box went past {hook_box.RUN_S:g} s",
    DISCONNECTED: "the connection to the box dropped",
    hook_box.UNAVAILABLE: "the box could not ready its copy",
}
# why: the author and date are fixed so that the same tree on the same HEAD is the same commit, which the box then
# already holds
IDENTITY = {
    "GIT_AUTHOR_NAME": "hook-lanes",
    "GIT_AUTHOR_EMAIL": "hook-lanes@localhost",
    "GIT_AUTHOR_DATE": "@0 +0000",
    "GIT_COMMITTER_NAME": "hook-lanes",
    "GIT_COMMITTER_EMAIL": "hook-lanes@localhost",
    "GIT_COMMITTER_DATE": "@0 +0000",
}
PREPARE = """set -eu
id hook >/dev/null 2>&1 || useradd -m -s /bin/sh hook
install -d -m 700 -o hook -g hook /home/hook/.ssh
install -m 600 -o hook -g hook /root/.ssh/authorized_keys /home/hook/.ssh/authorized_keys
install -m 755 "$(command -v uv || echo /root/.local/bin/uv)" /usr/local/bin/uv
sed -i '/^HOME=/d' /etc/environment
su -s /bin/sh hook -c 'cd && test -x .cargo/bin/rustup || curl --proto =https --tlsv1.2 -sSf https://sh.rustup.rs \
  | sh -s -- -y -q --profile minimal --default-toolchain none --no-modify-path'
"""


def _git(*args: str, env: dict[str, str] | None = None) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True, env=env).stdout.strip()


def _within(command: list[str], seconds: float, **options: Any) -> subprocess.CompletedProcess[Any] | None:
    """Run a command for at most `seconds`, 0.1 at least; its result, or None when it ran out of time and was
    killed."""
    try:  # boundary: a box that stops answering must not hang a commit, so a call past its bound is ended
        return subprocess.run(command, timeout=max(seconds, 0.1), check=False, **options)
    except subprocess.TimeoutExpired:
        return None


def worktree_name(root: Path) -> str:
    """The box folder's name for a worktree: its folder's name, with each character a path or a ref name reads
    anything into made a hyphen, and a digest of its whole path, so two worktrees of one name never share a folder."""
    return f"{hook_box.OUTSIDE_NAME.sub('-', root.name)}-{sha256(str(root).encode()).hexdigest()[:8]}"


def staged() -> tuple[str, str]:
    """The staged tree and the commit that carries it to the box."""
    tree = _git("write-tree")
    head = subprocess.run(["git", "rev-parse", "-q", "--verify", "HEAD"], capture_output=True, text=True, check=False)
    parent = ["-p", head.stdout.strip()] if head.returncode == 0 else []
    env = {**os.environ, **IDENTITY}
    return tree, _git("commit-tree", tree, *parent, "-m", "hook-lanes: the staged tree", env=env)


def here(lanes: list[str], why: str) -> int:
    """Say why and by which route in one line, then run the lanes in this folder, the unit lane reporting its budgets
    only: in one call of GUARD, or directly when GUARD isn't installed or already runs this process. The first failing
    lane's exit code, or GUARD's own: 75 when it refuses to start, 124 at its time limit."""
    budgeted = any(shlex.split(lane)[:1] == [BUDGETED] for lane in lanes)
    runs = [["tools/check", *shlex.split(lane)] for lane in lanes]
    for run in runs:
        if run[1:2] == [BUDGETED] and "--report-budgets" not in run:
            run.append("--report-budgets")
    if not os.access(GUARD, os.X_OK):
        route, guarded = "directly, with no safe-test here", False
    elif _under(GUARD):
        route, guarded = "under the safe-test this hook runs in", False
    else:
        route, guarded = "through safe-test", True
    print(f"hook-lanes: {why}, so the lanes run here {route}{', budgets reported' if budgeted else ''}", flush=True)
    if guarded:
        chain = " && ".join(shlex.join(run) for run in runs)
        guard = [str(GUARD), "--minutes", str(GUARD_MINUTES), "--", "sh", "-c", chain]
        return subprocess.run(guard, check=False).returncode
    for run in runs:
        code = subprocess.run(run, check=False).returncode
        if code:
            return code
    return 0


def _under(guard: Path) -> bool:
    """Whether a process this one descends from runs `guard`, whose command line `ps` shows as the guard's path or an
    interpreter and then that path."""
    listed = subprocess.run(
        ["ps", "-A", "-ww", "-o", "pid=,ppid=,args="], capture_output=True, text=True, errors="replace", check=True
    ).stdout
    parents: dict[int, int] = {}
    words: dict[int, list[str]] = {}
    # why: one process a line; a command line may hold a character splitlines() also breaks at
    for line in filter(str.strip, listed.split("\n")):
        pid, ppid, *command = line.split(None, 2)
        parents[int(pid)] = int(ppid)
        words[int(pid)] = command[0].split()[:2] if command else []
    target = guard.resolve()
    pid, seen = os.getppid(), set()
    while pid in parents and pid not in seen:
        seen.add(pid)
        if any(word.startswith("/") and Path(word).resolve() == target for word in words[pid]):
            return True
        pid = parents[pid]
    return False


def unpack(packed: bytes, root: Path) -> list[str]:
    """Write the box's results archive over this folder's `out/`, or nothing when it holds a member that isn't a
    regular file or folder at `out` or under it; those members' names. `tarfile`'s data filter alone lets a member
    write any file inside this folder, directly or through a link an earlier member made."""
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r:") as archive:
        members = archive.getmembers()
        refused = [member.name for member in members if not _is_result(member)]
        if not refused:
            archive.extractall(root, members=members, filter="data")
    return refused


def _is_result(member: tarfile.TarInfo) -> bool:
    """Whether an archive member is the folder `out`, or a regular file or folder under it, with no link and no
    sparse file."""
    parts = PurePosixPath(member.name).parts
    kinds = RESULT_TYPES if parts[1:] else {tarfile.DIRTYPE}
    return member.type in kinds and parts[:1] == ("out",) and ".." not in parts and not member.issparse()


class Box:
    """The box the setting names, reached through ssh with its configuration file."""

    def __init__(self, config: str) -> None:
        self.config = str(Path(config).expanduser())
        # why: no call but `answers` may start the shared connection, since a connection that stays behind holds
        # the pipes of the call that started it open, and that call would wait on them for as long as it persists
        self.ssh = ["ssh", "-F", self.config, *SSH_OPTIONS, "-oControlMaster=no", "box"]

    def answers(self) -> bool:
        """Whether the box answers within PROBE_S in all, with its bare repository made on first use."""
        deadline = time.monotonic() + PROBE_S
        ssh = ["ssh", "-F", self.config, *SSH_OPTIONS]
        made = "mkdir -p hook && { test -d hook/repo.git || git init -q --bare hook/repo.git; }"
        quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        shared = _within([*ssh, "-O", "check", "box"], deadline - time.monotonic(), **quiet)
        if shared is not None and shared.returncode:
            start = [*ssh, "-oControlMaster=auto", "-oControlPersist=30m", "-fN", "box"]
            _within(start, deadline - time.monotonic(), **quiet)
        probe = _within([*self.ssh, made], deadline - time.monotonic(), **quiet)
        return probe is not None and probe.returncode == 0

    def send(self, commit: str, name: str) -> str:
        """Push the commit to the box's bare repository, only the objects the box lacks travelling; why it failed,
        or nothing once it's there."""
        env = {**os.environ, "GIT_SSH_COMMAND": shlex.join(self.ssh[:-1])}
        command = ["git", "send-pack", "--thin", "--force", "box:hook/repo.git", f"{commit}:refs/hook/{name}"]
        sent = _within(command, COPY_S, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env)
        if sent is None:
            return f"the copy to the box ran past {COPY_S:g} s"
        return f"the copy to the box failed: {sent.stderr.strip()}"[:300] if sent.returncode else ""

    def run(self, *args: str) -> int | None:
        """Run hook_box.py's command on the box, its output streamed here; its exit code, or None past RUN_S."""
        source = Path(hook_box.__file__).read_text(encoding="utf-8")
        done = _within(
            [*self.ssh, shlex.join(["python3", "-c", source, *args])], hook_box.RUN_S, stdin=subprocess.DEVNULL
        )
        return None if done is None else done.returncode

    def results(self, name: str) -> bytes | None:
        """The worktree's `out/` on the box as an archive, empty when it has none and cut one byte past
        RESULTS_BYTES; None when the fetch failed or ran past RESULTS_S."""
        # why: macOS's tar adds an AppleDouble `._` member for each file with extended attributes unless told not
        # to, and those members are refused here; GNU tar ignores the variable
        listing = f"cd hook/wt/{shlex.quote(name)} && if test -d out; then COPYFILE_DISABLE=1 tar -cf - out; fi"
        with subprocess.Popen([*self.ssh, listing], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as fetch:
            # why: the box sends what it likes, so the bytes held here and the wait are both bounded on this side
            stop = threading.Timer(hook_box.RESULTS_S, fetch.kill)
            stop.daemon = True
            stop.start()
            packed = fetch.stdout.read(RESULTS_BYTES + 1) if fetch.stdout else b""
            if len(packed) > RESULTS_BYTES:
                fetch.kill()
            code = fetch.wait()
            stop.cancel()
        return packed if code == 0 or len(packed) > RESULTS_BYTES else None


def _take_results(box: Box, name: str, root: Path) -> int:
    """Write the box's results over this folder's; REFUSED when the archive passes RESULTS_BYTES, holds anything
    else or can't be read or written here, 0 otherwise."""
    packed = box.results(name)
    if packed is None:
        print("hook-lanes: the box's results could not be fetched, so out/ here is as it was", flush=True)
        return 0
    if len(packed) > RESULTS_BYTES:
        print(f"hook-lanes: refused the box's results, past {RESULTS_BYTES // 2**20} MiB, writing nothing", flush=True)
        return REFUSED
    try:  # boundary: an archive the box garbled, or one this folder can't take, refuses the commit in one line
        refused = unpack(packed, root) if packed else []
    except (tarfile.TarError, OSError, ValueError) as error:
        print(f"hook-lanes: refused the box's results, which could not be read or written here: {error}", flush=True)
        return REFUSED
    if refused:
        names = ", ".join(refused)[:300]
        print(
            f"hook-lanes: refused the box's results, writing nothing: not files or folders under out/: {names}",
            flush=True,
        )
        return REFUSED
    return 0


def on_box(config: str, lanes: list[str], root: Path) -> int:
    """Run the lanes on the box, or here when it can't run them; the exit code."""
    tree, commit = staged()
    print(f"hook-lanes: staged tree {tree}", flush=True)
    box, name, started = Box(config), worktree_name(root), time.monotonic()
    failed = "" if box.answers() else f"the box did not answer within {PROBE_S:g} s"
    failed = failed or box.send(commit, name)
    if failed:
        return here(lanes, failed)
    copied = time.monotonic()
    code = box.run("run", name, commit, tree, *lanes)
    if code is None or not 0 <= code <= REFUSED:
        return here(lanes, FALLBACK_REASONS.get(code, f"the box's side ended with {code}"))
    if code != REFUSED:
        code = _take_results(box, name, root) or code
    took = f"copy {copied - started:.2f} s, lanes {time.monotonic() - copied:.1f} s"
    print(f"hook-lanes: tree {tree} {'passed' if code == 0 else 'failed'} on the box ({took})", flush=True)
    return code


def prepare(config: str) -> int:
    """Make a fresh box ready, as root, for the hook user."""
    if not config:
        print(f"tools/hook-lanes: prepare needs the box's ssh configuration in git's {SETTING}", file=sys.stderr)
        return USAGE
    ssh = ["ssh", "-F", str(Path(config).expanduser()), *SSH_OPTIONS, "-oControlMaster=no", "-l", "root", "box"]
    return subprocess.run([*ssh, PREPARE], check=False).returncode


def main(argv: list[str]) -> int:
    """Run one command of the usage above and return its exit code."""
    if not argv or argv[0] not in {*STAGES, "prepare"} or (argv[0] in STAGES and not argv[1:]):
        print("usage: tools/hook-lanes commit|push LANE... | tools/hook-lanes prepare", file=sys.stderr)
        return USAGE
    root = Path.cwd()
    if Path(_git("rev-parse", "--show-toplevel")).resolve() != root.resolve():
        print("tools/hook-lanes: run it from the repository root", file=sys.stderr)
        return USAGE
    setting = subprocess.run(["git", "config", "--get", SETTING], capture_output=True, text=True, check=False)
    config = setting.stdout.strip()
    if config and not Path(config).expanduser().is_file():
        refusal = f"git's {SETTING} names {config}, which is no file: point it at the box's ssh file or unset it"
        print(f"tools/hook-lanes: {refusal}", file=sys.stderr)
        return USAGE
    if argv[0] == "prepare":
        return prepare(config)
    if not config:
        return here(argv[1:], f"no box set ({SETTING})")
    return on_box(config, argv[1:], root)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
