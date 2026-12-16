"""Where this command reads the code a run's boxes run (`source`): a git repository, and the one commit an installed
command runs.

The repository's own environment installs the command editable, so it reads the working folder's git, and `--commit`
names any commit there, as the operator's rings take. An install from a git URL runs the commit it was built from, the
one its install record names (`direct_url.json`'s `vcs_info.commit_id`, PEP 610): fetched whole, never shallow, since
a shallow repository's bundle won't clone, into a repository under the cache folder, which a later run finds holding
it, and bundled from there as the working folder's is; `--commit` is refused, since such an install holds the code of
no other commit. A fetch that stalls ends at git's own low-speed bound (LOW_SPEED). Any other install, from a plain
folder or an index, names no commit and is refused in one line: an index's install would need the repository's URL in
the package's metadata, which no file of code or configuration here may spell.

So every install reads git history, and a preregistration's run checks its commit by it (`descends`): its boxes run
this command's own commit, which is the one the preregistration pins or one descended from it, so a preregistration
stays valid while later code changes. A record the release publishes skips the check, since the release vouches for
it, and reruns on the release's own commit whatever commit it ran (`reproduce.refusal`). Whether a later change could
move a record's numbers is the operator's judgement, never this check's.
"""

import os
import subprocess
from dataclasses import dataclass
from importlib.metadata import distribution
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli.names import DISTRIBUTION, command
from pluralis.cli.rental import PreconditionError

# why: a fetch that moves under 1 KB/s for 60 s has stalled, so git ends it, however long the whole repository takes
LOW_SPEED: Final = ("-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=60")


class VcsInfo(msgspec.Struct, frozen=True):
    """The commit a git URL's install was built from."""

    commit_id: str


class DirInfo(msgspec.Struct, frozen=True):
    """Whether a folder's install is editable."""

    editable: bool = False


class InstallRecord(msgspec.Struct, frozen=True):
    """The fields of an install record (`direct_url.json`, PEP 610) this module reads: the URL installed from, the
    package's folder in it, and the commit for a git URL or the editable flag for a folder."""

    url: str
    subdirectory: str | None = None
    vcs_info: VcsInfo | None = None
    dir_info: DirInfo | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Source:
    """The git repository `folder` commits are read from, and `pinned`, the one commit an installed command runs, None
    for the working folder's checkout, where `--commit` names one."""

    folder: Path
    pinned: str | None


def source() -> Source:
    """This command's code source: the working folder for an editable install, else the commit a git URL's install
    came from, fetched into the cache folder once (`fetched`); `PreconditionError` for an install whose record names
    no commit, and for a fetch that fails."""
    record = install_record()
    if record is not None and record.dir_info is not None and record.dir_info.editable:
        return Source(folder=Path.cwd(), pinned=None)
    if record is None or record.vcs_info is None:
        reason = f"this {command()} wasn't installed from a git URL, so it names no commit for its boxes"
        raise PreconditionError(reason + "; install it as the README shows")
    return fetched(record.url, record.vcs_info.commit_id)


def running() -> str:
    """The full hash of the commit whose code this command runs: the one an install from a git URL was built from, or
    for the repository's editable install the HEAD of the checkout this package sits in, wherever the command is run
    from; `PreconditionError` for any other install, which names no commit, and a checkout git can't read."""
    record = install_record()
    if record is not None and record.vcs_info is not None:
        return record.vcs_info.commit_id
    if record is None or record.dir_info is None or not record.dir_info.editable:
        reason = f"this {command()} wasn't installed from a git URL or a checkout, so it names no commit"
        raise PreconditionError(reason + "; install it as the README shows")
    here = Path(__file__).parent
    done = subprocess.run(("git", "-C", str(here), "rev-parse", "HEAD"), capture_output=True, text=True, check=False)
    if done.returncode != 0:
        reason = f"git can't read the commit of the checkout at {here} ({done.stderr.strip()})"
        raise PreconditionError(reason + "; run it from a git checkout")
    return done.stdout.strip()


def install_record() -> InstallRecord | None:
    """This command's install record, None when its installer wrote none."""
    text = distribution(DISTRIBUTION).read_text("direct_url.json")
    return None if text is None else msgspec.json.decode(text, type=InstallRecord)


def installing(commit: str) -> str:
    """What makes this command run `commit`, as a refusal's action: for an install from a git URL, the uv command that
    installs `commit` from that URL in its place; else, the repository's own install, the checkout of `commit`."""
    record = install_record()
    if record is None or record.vcs_info is None:
        return f"check out {commit} here with git checkout {commit}"
    folder = f"#subdirectory={record.subdirectory}" if record.subdirectory else ""
    return f"install it in this one's place with uv tool install --force 'git+{record.url}@{commit}{folder}'"


def descends(own: str, commit: str) -> bool:
    """Whether `own` is `commit` or descends from it, read in this command's code source (`source`); False when
    either is no commit there."""
    return _git(source().folder, "merge-base", "--is-ancestor", commit, own).returncode == 0


def fetched(url: str, revision: str) -> Source:
    """The commit `revision` at `url`, fetched whole into the cache folder's repository unless it holds it already, so
    the commit an install came from is fetched once; `PreconditionError` when git can't fetch it."""
    folder = cache_folder() / "repository.git"
    if not folder.is_dir():
        subprocess.run(("git", "init", "-q", "--bare", str(folder)), capture_output=True, check=True)
    held = _git(folder, "rev-parse", "--verify", "-q", f"{revision}^{{commit}}")
    if held.returncode == 0:
        return Source(folder=folder, pinned=held.stdout.strip())
    done = _git(folder, *LOW_SPEED, "fetch", "-q", url, revision)
    if done.returncode != 0:
        said = (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1]
        reason = f"git couldn't fetch {revision} from {url}, the commit this install runs ({said})"
        raise PreconditionError(reason + "; check the network and your access to it, then rerun")
    commit = _git(folder, "rev-parse", "--verify", "FETCH_HEAD^{commit}").stdout.strip()
    return Source(folder=folder, pinned=commit)


def cache_folder() -> Path:
    """The command's cache folder, under XDG_CACHE_HOME or else `~/.cache`."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / command()


def _git(folder: Path, *words: str) -> subprocess.CompletedProcess[str]:
    """`git -C folder words`, its output captured as text."""
    return subprocess.run(("git", "-C", str(folder), *words), capture_output=True, text=True, check=False)
