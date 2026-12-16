"""The code an installed command's boxes run (`pluralis.cli.code_source`), read through `provision.commit_of` and
`provision.bundle` as a run reads it."""

import json
import subprocess
from importlib.metadata import distribution

import pytest

from pluralis.cli.names import DISTRIBUTION
from pluralis.cli.provision import BUNDLE_BRANCH, bundle, commit_of
from pluralis.cli.rental import PreconditionError


@pytest.mark.model
@pytest.mark.assertion("CODE-1")
def test_an_installed_commands_bundle_holds_the_commit_its_install_record_names(repository, tmp_path, monkeypatch):
    """The command installed from a git URL at the repository's first commit, as a real install record on the import
    path says, the repository one commit past it since and the working folder no repository at all: the commit the
    boxes run is the first, fetched from that URL into the command's cache, and a clone of the bundle checks it out;
    `--commit HEAD` is refused in one line. A bundle of the working folder would fail where there's no checkout, or
    ship whatever checkout the user stood in; one of the URL's HEAD would ship code the install doesn't run."""
    git = ("git", "-C", str(repository), "-c", "user.name=Test", "-c", "user.email=test@example.invalid")
    first = subprocess.run((*git, "rev-parse", "HEAD"), capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run((*git, "commit", "-q", "--allow-empty", "-m", "a later commit"), capture_output=True, check=True)
    installed = distribution(DISTRIBUTION)
    record = tmp_path / "site" / f"{DISTRIBUTION.replace('-', '_')}-{installed.version}.dist-info"
    record.mkdir(parents=True)
    for name in ("METADATA", "entry_points.txt"):
        (record / name).write_text(installed.read_text(name) or "", encoding="utf-8")
    direct = {"url": repository.as_uri(), "vcs_info": {"vcs": "git", "commit_id": first}, "subdirectory": "cli"}
    (record / "direct_url.json").write_text(json.dumps(direct), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")

    commit = commit_of(None)
    bundle(commit, tmp_path / "commit.bundle")
    clone = ("git", "clone", "-q", "--branch", BUNDLE_BRANCH, str(tmp_path / "commit.bundle"), str(tmp_path / "work"))
    subprocess.run(clone, capture_output=True, check=True)
    shipped = subprocess.run(
        ("git", "-C", str(tmp_path / "work"), "rev-parse", "HEAD"), capture_output=True, text=True, check=True
    )

    assert (commit, shipped.stdout.strip()) == (first, first)
    with pytest.raises(PreconditionError, match=r"^refused: --commit HEAD needs the repository's checkout"):
        commit_of("HEAD")
