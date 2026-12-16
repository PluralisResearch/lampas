"""The hook box's side of `tools/hook-lanes`: it checks out one commit in a worktree's own folder, proves that the
folder holds exactly the tree the hook named, and only then runs the lanes there.

Usage, as `tools/hook-lanes` sends it, the source passed to the box's python3 with `-c`:

    python3 -c SOURCE run NAME COMMIT TREE LANE...
    python3 -c SOURCE copy NAME COMMIT
    python3 -c SOURCE check NAME TREE LANE...

NAME is one plain path component of letters, digits, `_` and `-`, and any other is refused before a git command
runs: `copy` force-checks-out and deletes files in `~/hook/wt/NAME`, and an absolute or `..` NAME would name a folder
outside `~/hook/wt`. Every command runs under the box's one lock, so one commit's lanes run at a time, from any
worktree. `run` is `copy` and then `check`. `copy` checks out COMMIT, which the hook has just pushed to the bare
repository `~/hook/repo.git`, in the folder `~/hook/wt/NAME`, kept between runs with its `.venv/` and
`node/transport/target/` so the environment stays warm; the checkout rewrites only the files that differ and removes
the files the commit doesn't hold, and every untracked file that no ignore rule covers is removed. `check` removes the
last run's `out/`, then takes the folder's tree id the way git takes the staged tree's, every file staged into the
folder's own index (`git add -A`) and the index written as a tree, and refuses with exit 65 and no lane run when that
id isn't TREE: a tracked or untracked file the copy left, missed or changed, or a mode it got wrong, never reaches a
lane. Ignored files are outside that proof: the `.venv/`, `node/transport/target/` and caches earlier runs left stay,
as they do on the laptop. Only then does it install the toolchain `rust-toolchain.toml` names when that file has
changed since its last install, run `uv sync --frozen`, which costs about 20 ms when nothing has changed and rebuilds
only what the lock or a member's cache keys say changed, and, before a `rust` lane, install each cargo tool the copy's
CARGO_PINS pins at a version the box doesn't hold (`cargo install --list`), built from its crates.io source with its
own lock (`cargo install --locked`), so the box runs the releases CI's runners install. The box holds one release of
each tool for every worktree, so a branch that pins another reinstalls its own, under the box's one lock. Then it runs
`tools/check LANE` for each LANE, one quoted command line each, with no CUDA device visible, as on CI's runners, and
xdist's workers one per physical core, as on this laptop, which has no second thread per core.

Each call marks its own folder as used now (the folder's mtime) before it waits for the box's one lock. Under the
lock, before its command, it moves every folder in `~/hook/wt` that no call has used for IDLE_S, and whose name the
box side could have made, to `~/hook/trash` in one rename, removes its toolchain stamp, and says so in one line each;
then it empties the trash, making each folder there writable first, unless the trash is a link, which it says in one
line. Then, while the disk holds less than FREE_FLOOR free, it tries every other folder's DEBUG_BUILD, which only the
pre-push lanes build, in least recently used order, then every other folder whole in the same order, each deleted at
once and said in one line, and says in one line when the floor is still out of reach. That pass spares the caller's
own folder, each folder the idle pass couldn't move, and each folder a call marked within RECENT_S, whose hook may
still be waiting for the lock, running its lanes or fetching their results. Then it prunes git's record of each
worktree removed. A run in progress holds the lock and marked its folder before it began, and a link or a file in
`~/hook/wt` is left alone. A folder the box can't move, or an entry of the trash it can't delete, is said in one line
with what to do, and the call goes on.

The exit code is the first failing lane's, or 0; 1 for a lane that ended past 64 or by a signal, since the hook reads
255 as ssh's own dropped connection; 65 for a refused tree; 69 when the box can't ready its copy (a git, rustup, uv or
cargo install failure, or a CARGO_PINS that pins no tool or holds a `tool:` value not read whole as name@version
items), which sends the lanes back to the laptop; 64 for a usage error.

It runs on the box under the unprivileged user the box was prepared with (`tools/hook-lanes prepare`), since a test
that checks a folder's permissions passes for root whatever they are, and with the umask 022 this laptop and CI's
runners have. Its folders are under `$HOME/hook`. It needs only the standard library, git, uv, and rustup with the
cargo it installs.
"""

import contextlib
import fcntl
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

MISMATCH = 65
UNAVAILABLE = 69
USAGE = 64
LANE_FAILED = 1
# why: the command, the worktree's name and the commit or tree every command takes
LEAST_ARGS = 3
# why: NAME is one path component under ~/hook/wt and one component of the hook's ref refs/hook/NAME, so it holds only
# characters that neither a path nor a ref name reads anything into
OUTSIDE_NAME = re.compile(r"[^A-Za-z0-9_-]")
# why: the rust lane's cargo tools are pinned once, as `tool: name@version,...` lines of the workflow that installs
# them on CI's runners, which also names every tool the lane's steps need
CARGO_PINS = ".github/workflows/rust.yml"
# why: a `tool:` line's whole value, which the box reads only when it stands on that one line, quoted or not and with
# or without a comment after it; the lint lane holds the real workflow to PyYAML's reading of it
PIN_LINE = re.compile(r"^\s*tool:(.*)$", re.MULTILINE)
COMMENT = re.compile(r"(?:^|\s)#.*$")
# why: a crate name, which starts with a letter, so no pin reaches cargo's argv as a flag, at a full release, the form
# `cargo install --list` names it in, so a partial one such as `@0.9` can't miss the held release on every push
PIN = re.compile(r"[A-Za-z][A-Za-z0-9_-]*@[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?")
# why: `cargo install --list` names each installed package as `name vVERSION:` at the start of a line
HELD_LINE = re.compile(r"^(\S+) v(\S+):$", re.MULTILINE)
CARGO_LANE = "rust"
# why: a branch's commits come minutes to an hour or two apart while its pull request is open, so a folder unused this
# long has most often landed or been parked, and a folder removed while its branch still commits costs that branch's
# next run a few minutes to rebuild
IDLE_S = 6 * 3600  # units: s
# why: a worktree's first commit on the box makes a folder of about 2.1 GiB (the checkout, its .venv/ and the maturin
# build's node/transport/target/release) and its first push builds about 4.4 GiB of node/transport/target/debug more,
# so a call that starts with this much free makes and builds its own folder without filling the disk; at four new
# folders an hour, IDLE_S alone keeps about 25, near 100 GiB
FREE_FLOOR = 8 * 2**30  # units: bytes
# why: the pre-push lanes' Rust build, which no commit lane reads and cargo builds again on the folder's next push
DEBUG_BUILD = Path("node/transport", "target", "debug")
# why: the hook's bounds on a call of the box's side and on its fetch of the run's out/, which it makes in a call of
# its own once the run has ended. The lanes take about 40 s on the box, a new worktree's toolchain and environment a
# few minutes, and a box's first push about two more for that and its cargo tool builds (130 s of a 177 s cold run,
# against 19 s warm), and a call can wait behind other worktrees' runs for the box's one lock
RUN_S = 900.0  # units: s
RESULTS_S = 60.0  # units: s
# why: a hook still uses its folder this long after its call marked it, through the wait for the lock, the run and the
# fetch of out/; the second RESULTS_S covers the laptop's start of that fetch once the run ends
RECENT_S = RUN_S + 2 * RESULTS_S  # units: s


def base() -> Path:
    """The folder that holds the bare repository, the worktrees' folders, the lock and the toolchain stamps."""
    return Path.home() / "hook"


def _git(*args: str, cwd: Path) -> str:
    # why: git looks for no repository above the worktrees' folder, so a folder there that isn't a worktree fails
    # instead of acting on a repository that holds the home folder
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(base() / "wt")}
    return subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=True).stdout


def copy(name: str, commit: str) -> Path:
    """Check out `commit` in the worktree's folder and remove every untracked file no ignore rule covers."""
    folder = base() / "wt" / name
    if not folder.is_dir():
        # why: -f adds the folder again when git still lists it as a worktree after it was deleted
        _git("--git-dir=repo.git", "worktree", "add", "-f", "-q", "--detach", str(folder), commit, cwd=base())
    _git("checkout", "-q", "-f", "--detach", commit, cwd=folder)
    listed = _git("ls-files", "-z", "--others", "--exclude-standard", cwd=folder)
    for stray in [folder / path for path in listed.split("\0") if path]:
        # why: git lists a repository nested in the folder as one folder, which unlink can't remove
        if stray.is_dir() and not stray.is_symlink():
            shutil.rmtree(stray)
        else:
            stray.unlink()
    return folder


def copied_tree(folder: Path) -> str:
    """The tree id of what the folder holds: every file, and no ignored one, staged into its index, then written."""
    _git("add", "-A", cwd=folder)
    return _git("write-tree", cwd=folder).strip()


def check(name: str, tree: str, lanes: list[str]) -> int:
    """Run the lanes in the worktree's folder once its tree id is `tree`; MISMATCH, with no lane run, otherwise."""
    folder = base() / "wt" / name
    # why: out/ then holds this run's results only, which the hook writes over its own
    shutil.rmtree(folder / "out", ignore_errors=True)
    held = copied_tree(folder)
    if held != tree:
        print(f"hook-lanes: the box's copy is tree {held}, not the named tree {tree}; no lane ran", flush=True)
        return MISMATCH
    print(f"hook-lanes: the box holds exactly tree {tree}", flush=True)
    home = str(base().parent)
    env = {**os.environ, "HOME": home, "CUDA_VISIBLE_DEVICES": ""}
    env["PATH"] = os.pathsep.join([f"{home}/.local/bin", f"{home}/.cargo/bin", "/usr/local/bin", env.get("PATH", "")])
    cores = _cores()
    if cores:
        # why: xdist's `-n auto` takes a worker per logical CPU, two per core on the box, and a test sharing its core
        # runs about half as fast: at 24 workers on 12 cores, 58 passing tests ran past their budgets and the retimes
        # took 15 s; at 12, six did
        env.setdefault("PYTEST_XDIST_AUTO_NUM_WORKERS", str(cores))
    _environment(folder, env, lanes)
    for lane in lanes:
        lane_run = ["tools/check", *shlex.split(lane)]
        code = subprocess.run(lane_run, cwd=folder, env=env, stdin=subprocess.DEVNULL, check=False).returncode
        if 0 < code <= USAGE:
            return code
        if code:
            print(f"hook-lanes: tools/check {lane} ended with {code} on the box", flush=True)
            return LANE_FAILED
    return 0


def _cores() -> int:
    """The physical cores this process may run on, from the kernel's topology; 0 where the kernel has none to read."""
    if sys.platform != "linux":
        return 0
    cores = set()
    for cpu in os.sched_getaffinity(0):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        if not topology.is_dir():
            return 0
        cores.add(
            (topology / "physical_package_id").read_text().strip() + ":" + (topology / "core_id").read_text().strip()
        )
    return len(cores)


def _environment(folder: Path, env: dict[str, str], lanes: list[str]) -> None:
    """Install the pinned Rust toolchain when its file changed since the last install, sync the environment, and
    before a rust lane install the cargo tools CARGO_PINS pins that the box lacks."""
    stamp = base() / f"{folder.name}.toolchain"
    toolchain = _git("rev-parse", "HEAD:rust-toolchain.toml", cwd=folder).strip()
    if not stamp.is_file() or stamp.read_text(encoding="utf-8") != toolchain:
        subprocess.run(["rustup", "toolchain", "install"], cwd=folder, env=env, check=True, stdin=subprocess.DEVNULL)
    subprocess.run(["uv", "sync", "--frozen", "-q"], cwd=folder, env=env, check=True, stdin=subprocess.DEVNULL)
    stamp.write_text(toolchain, encoding="utf-8")
    if any(shlex.split(lane)[:1] == [CARGO_LANE] for lane in lanes):
        _cargo_tools(folder, env)


class PinsUnread(ValueError):
    """CARGO_PINS pins no tool, or holds a `tool:` value the box can't read whole as `name@version` items, so the box
    would run whatever release of a tool it holds."""

    def __init__(self, unread: list[str]) -> None:
        said = ", ".join(repr(item) for item in unread)
        why = f"has a tool value not read as name@version: {said}" if unread else "pins no cargo tool"
        super().__init__(f"{CARGO_PINS} {why}")


def cargo_pins(text: str) -> list[str]:
    """Each `name@version` the `tool:` lines of CARGO_PINS's text name, in order; PinsUnread when there is none, or
    when an item isn't `name@version`, as the empty item of a value continued on the next line is."""
    values = [COMMENT.sub("", line).strip() for line in PIN_LINE.findall(text)]
    items = [item.strip() for value in values for item in _unquoted(value).split(",")]
    unread = [item for item in items if not PIN.fullmatch(item)]
    if not items or unread:
        raise PinsUnread(unread)
    return items


def _unquoted(value: str) -> str:
    """A value without the one pair of quotes around it, as YAML takes a quoted scalar."""
    return value[1:-1] if len(value) > 1 and value[0] in "\"'" and value[-1] == value[0] else value


def _cargo_tools(folder: Path, env: dict[str, str]) -> None:
    """Install each `name@version` CARGO_PINS pins that `cargo install --list` doesn't name at that version."""
    pins = cargo_pins((folder / CARGO_PINS).read_text(encoding="utf-8"))
    listed = subprocess.run(
        ["cargo", "install", "--list"],
        cwd=folder,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    held = {f"{name}@{version}" for name, version in HELD_LINE.findall(listed)}
    missing = [pin for pin in pins if pin not in held]
    if missing:
        print(f"hook-lanes: the box builds {', '.join(missing)} from crates.io", flush=True)
        install = ["cargo", "install", "--locked", "--quiet", *missing]
        subprocess.run(install, cwd=folder, env=env, check=True, stdin=subprocess.DEVNULL)


def _plain(name: str) -> bool:
    """Whether a NAME is one plain path component."""
    return bool(name) and not OUTSIDE_NAME.search(name)


def _command(command: str, name: str, args: list[str]) -> int:
    if command == "copy":
        copy(name, args[0])
        return 0
    if command == "check":
        return check(name, args[0], args[1:])
    copy(name, args[0])
    return check(name, args[1], args[2:])


def mark(name: str) -> None:
    """Mark the worktree folder `name` as used now, unless it is missing or a link."""
    folder = base() / "wt" / name
    if folder.is_dir() and not folder.is_symlink():
        # why: a call holding the lock can move this folder to the trash between the check and the mark, and the
        # call's copy then makes it again
        with contextlib.suppress(FileNotFoundError):
            os.utime(folder)


def prune(own: str, *, free_floor: int) -> None:
    """Move each folder in `~/hook/wt` that no call has used for IDLE_S, and whose name the box side could have made,
    to `~/hook/trash`, with its toolchain stamp removed, then empty the trash unless it is a link; then make room on
    the disk until it holds `free_floor` bytes free (`_make_room`), sparing `own`, the caller's folder, and each folder
    the idle pass couldn't move; then prune git's record of each worktree removed. Each removal, and each folder or
    entry the box can't move or delete, said in one line. The caller holds the box's one lock."""
    wt, trash = base() / "wt", base() / "trash"
    spared = {own}
    for folder in _folders(wt):
        idle = time.time() - folder.stat().st_mtime
        said = f"unused for {idle / 3600:.1f} h, past the bound of {IDLE_S / 3600:g} h"
        if idle > IDLE_S and _evict(folder, trash, said) is None:
            spared.add(folder.name)
    if trash.is_symlink():
        # why: a link's folder holds entries the box never moved there, and emptying it would delete them
        print(f"hook-lanes: the box left {trash} as it is, a link, not a folder; make it a folder by hand", flush=True)
    else:
        for gone in sorted(trash.iterdir()):
            _empty(gone)
    _make_room(wt, trash, spared, free_floor)
    _git("--git-dir=repo.git", "worktree", "prune", cwd=base())


def _make_room(wt: Path, trash: Path, spared: set[str], free_floor: int) -> None:
    """While the disk holds less than `free_floor` bytes free, remove each folder's DEBUG_BUILD in least recently used
    order, then each folder whole in the same order, skipping the folders `spared` names and each folder a call marked
    within RECENT_S; each is deleted at once, so the next look at the disk counts it, and one line says so when the
    floor is still out of reach once every folder has been tried."""
    if _free() >= free_floor:
        return
    others = sorted(
        (folder for folder in _folders(wt) if folder.name not in spared), key=lambda folder: folder.stat().st_mtime
    )
    builds = [folder for folder in others if _holds_build(folder)]
    for folder, build in [*((folder, True) for folder in builds), *((folder, False) for folder in others)]:
        if _free() >= free_floor:
            return
        # why: read at each step, since a call marks its folder as it starts, before it waits for the lock, and so
        # possibly after the order above was taken
        idle = time.time() - folder.stat().st_mtime
        said = f"unused for {idle / 3600:.1f} h, to keep {free_floor / 2**30:g} GiB free"
        gone = _evict(folder, trash, said, build=build) if idle >= RECENT_S else None
        if gone is not None:
            _empty(gone)
    free = _free()
    if free < free_floor:
        short = f"{free / 2**30:.1f} GiB free, under its floor of {free_floor / 2**30:g} GiB"
        print(f"hook-lanes: the box has {short}, after removing what it could; free its disk by hand", flush=True)


def _folders(wt: Path) -> list[Path]:
    """The folders in `wt` whose name the box side could have made, in name order; never a link or a file."""
    return [path for path in sorted(wt.iterdir()) if not path.is_symlink() and path.is_dir() and _plain(path.name)]


def _holds_build(folder: Path) -> bool:
    """Whether `folder` holds its own DEBUG_BUILD; one reached through a link lies outside it, and moving that would
    empty another folder's."""
    build = folder / DEBUG_BUILD
    return build.is_dir() and build.resolve() == folder.resolve() / DEBUG_BUILD


def _free() -> int:
    """The bytes the box's user may still write on the disk that holds its folders, as df's Avail counts them."""
    disk = os.statvfs(base())
    return disk.f_bavail * disk.f_frsize


def _evict(folder: Path, trash: Path, said: str, *, build: bool = False) -> Path | None:
    """Move a worktree folder, or with `build` only its DEBUG_BUILD, into `trash` in one rename, a whole folder's
    toolchain stamp removed with it, said in one line, as a move that fails is; where it went, None when it stayed."""
    what = f"{DEBUG_BUILD} of the worktree folder {folder.name}" if build else f"the worktree folder {folder.name}"
    gone = trash / f"{folder.name}{'-debug' if build else ''}-{time.time_ns()}"
    failed = _move(folder / DEBUG_BUILD if build else folder, gone)
    if failed:
        print(
            f"hook-lanes: the box could not remove {what}, {said}: {failed}; delete it by hand on the box", flush=True
        )
        return None
    if not build:
        (base() / f"{folder.name}.toolchain").unlink(missing_ok=True)
    print(f"hook-lanes: the box removed {what}, {said}", flush=True)
    return gone


def _empty(gone: Path) -> None:
    """Delete one entry of the trash, said in one line when any of it stays."""
    failed = _delete(gone)
    if failed:
        print(f"hook-lanes: the box could not delete {gone}: {failed}; the next call tries again", flush=True)


def _move(path: Path, gone: Path) -> str:
    """Move `path` to `gone`, in the trash, in one rename, which takes it out of its folder whole, so a delete that
    stops partway leaves nothing there for a later call to check out into or build on; the error's text when it can't,
    empty otherwise."""
    try:  # boundary: a folder the box can't move stays where it was, said in one line, and the call goes on
        # why: Linux moves a folder to another parent only when its owner can write it
        path.chmod(0o700)
        path.rename(gone)
    except OSError as error:
        return str(error)
    return ""


def _delete(gone: Path) -> str:
    """Delete one entry of the trash, a link or a file as itself and a folder made writable first, since a test can
    leave one read-only; the error's text when any of it stays, empty otherwise."""
    try:  # boundary: what the box can't delete stays in the trash, said in one line, and the call goes on
        if gone.is_symlink() or not gone.is_dir():
            gone.unlink()
        else:
            _writable(gone)
            shutil.rmtree(gone)
    except OSError as error:
        return str(error)
    return ""


def _writable(folder: Path) -> None:
    """Give the owner write and search on `folder` and on each folder in it, links aside, top down, so each is open
    before the walk lists it."""
    folder.chmod(0o700)
    for root, folders, _ in os.walk(folder):
        for child in [Path(root) / name for name in folders if not (Path(root) / name).is_symlink()]:
            child.chmod(0o700)


def main(argv: list[str]) -> int:
    """Run one command of the usage above and return its exit code."""
    if len(argv) < LEAST_ARGS or argv[0] not in {"run", "copy", "check"} or not _plain(argv[1]):
        usage = "run NAME COMMIT TREE LANE... | copy NAME COMMIT | check NAME TREE LANE..., NAME one plain component"
        print(f"usage: {usage}", file=sys.stderr)
        return USAGE
    # why: a login's umask on Ubuntu is 002, which leaves the files the checkout writes and the folders tests make
    # writable by the group, and the engine refuses a kernel folder another user can write; this laptop and CI's
    # runners use 022
    os.umask(0o022)
    try:  # boundary: the box's own failure to ready its copy sends the lanes back to the laptop, said in one line
        (base() / "wt").mkdir(parents=True, exist_ok=True)
        # why: made on the first call, while the disk has room, since a folder made on a full disk needs a block it
        # can't have, and every removal goes through the trash
        (base() / "trash").mkdir(exist_ok=True)
        mark(argv[1])
        with (base() / "box.lock").open("a") as lock:
            # why: one commit's lanes run on the box at a time, from any worktree: two at once share its cores, and
            # at 24 workers on its 12 cores 58 passing tests ran past their budgets; two commits from one worktree
            # would also check out over each other's lanes
            fcntl.flock(lock, fcntl.LOCK_EX)
            prune(argv[1], free_floor=FREE_FLOOR)
            return _command(argv[0], argv[1], argv[2:])
    except (subprocess.CalledProcessError, OSError, PinsUnread) as error:
        said = getattr(error, "stderr", None) or ""
        print(f"hook-lanes: the box could not ready its copy: {error} {said}".strip(), flush=True)
        return UNAVAILABLE


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
