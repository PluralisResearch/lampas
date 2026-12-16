"""A box's package installs against an image whose apt sources name GCP's regional Ubuntu mirror while that mirror
answers 503 (RENTAL-28): each script that runs apt-get on a box we rent, run by bash as written, with this machine's
sed and grep, and stand-ins for apt-get, an outside tool, and for curl, which stops a setup script after its packages.
The image's /etc/apt is a GCP Ubuntu 24.04 box's, recorded from one, under the test's own folder. Every expected value
is written by hand.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from pluralis.cli import provision, ring_setup
from pluralis.cli.placement.network import INSTALL_PYTHON
from pluralis.cli.placement.survey import IPERF3, PING
from pluralis.cli.placement.trace import INSTALL_TRACEROUTE

# why: a GCP box's apt sources, recorded from a europe-west2 box of Ubuntu's own 24.04 image, whose cloud-init names
# the region's mirror, as the Deep Learning VM image the G4s run does
IMAGE = Path(__file__).parent / "data" / "gcp-ubuntu-2404-apt"
# why: the one line of the image's ubuntu.sources that names the region's mirror, and the line it becomes
MIRROR_URIS = "URIs: http://europe-west2.gce.archive.ubuntu.com/ubuntu/\n"
ARCHIVE_URIS = "URIs: http://archive.ubuntu.com/ubuntu/\n"
# why: apt-get as a box whose regional mirror fails runs it: it reads the image's sources as apt does (sources.list and
# the .list and .sources files beside it) and logs each call's verb and source hosts; with any source on GCP's mirror,
# update warns and goes on, and install fails with apt's status 100, each with a failed box's own words
APT_GET = r"""#!/bin/sh
PATH=/usr/bin:/bin
verb=
for word in "$@"; do case $word in update | install) verb=$word && break ;; esac; done
hosts=$(cat "$ETC/sources.list" "$ETC"/sources.list.d/*.list "$ETC"/sources.list.d/*.sources 2>/dev/null |
  sed -nE '/^[[:space:]]*#/!s#.*https?://([^/[:space:]]+).*#\1#p' | sort -u | tr '\n' ' ')
echo "$verb ${hosts% }" >> "$LOG"
mirror=http://europe-west2.gce.archive.ubuntu.com/ubuntu
case $verb:$hosts in
update:*.gce.archive.ubuntu.com*)
  echo "W: Failed to fetch $mirror/dists/noble/InRelease  503  Service Unavailable [IP: 35.189.204.58 80]" >&2 ;;
install:*.gce.archive.ubuntu.com*)
  deb=$mirror/pool/main/b/build-essential/build-essential_12.10ubuntu1_amd64.deb
  echo "E: Failed to fetch $deb  503  Service Unavailable [IP: 35.189.204.58 80]" >&2
  exit 100 ;;
esac
"""
# why: curl's status when it can't connect, which stops a setup script at its first download, after its packages
CURL = "#!/bin/sh\nexit 7\n"
# why: how each script ends with its packages in: a placement install with 0, a setup with curl's 7 at its first
# download, which comes right after its packages
SCRIPTS = [
    pytest.param(provision.SETUP_SCRIPT, 7, id="gpu-run-box-setup"),
    pytest.param(ring_setup.SETUP_SCRIPT, 7, id="ring-box-setup"),
    pytest.param(INSTALL_PYTHON, 0, id="placement-python3"),
    pytest.param(PING, 0, id="placement-ping"),
    pytest.param(IPERF3, 0, id="placement-iperf3"),
    pytest.param(INSTALL_TRACEROUTE, 0, id="placement-traceroute"),
]


@pytest.fixture
def box(tmp_path):
    """A box's root: the image's /etc/apt as etc/apt, an empty apt-get log, and a tools folder of this machine's env,
    grep, sed, seq and sh beside the stand-ins for apt-get and curl, which is all the PATH the scripts get."""
    shutil.copytree(IMAGE, tmp_path / "etc" / "apt")
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("env", "grep", "sed", "seq", "sh"):
        found = shutil.which(name)
        assert found, f"the scripts run this machine's {name}, which no folder on PATH holds"
        (tools / name).symlink_to(found)
    for name, text in (("apt-get", APT_GET), ("curl", CURL)):
        (tools / name).write_text(text, encoding="utf-8")
        (tools / name).chmod(0o755)
    (tmp_path / "apt-get.log").touch()
    return tmp_path


def run(box: Path, script: str) -> subprocess.CompletedProcess[str]:
    """`script` run by bash as a box runs it, with its /etc/apt/ paths moved to the box's etc/apt."""
    etc = box / "etc" / "apt"
    environment = {"PATH": str(box / "tools"), "HOME": str(box), "ETC": str(etc), "LOG": str(box / "apt-get.log")}
    command = ["/bin/bash", "-c", script.replace("/etc/apt/", f"{etc}/")]
    return subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30, check=False)


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-28")
@pytest.mark.parametrize(("script", "status"), SCRIPTS)
def test_a_box_whose_regional_mirror_fails_installs_from_canonical_archive(box, script, status):
    """Each script that runs apt-get on a box updates and installs from archive.ubuntu.com when the image names GCP's
    regional mirror, so a mirror that answers 503 fails no setup; a script that kept the mirror stops at its install
    with apt's status 100 and the mirror's 503. Each script ends as it does with its packages in. The image's
    ubuntu.sources then names Canonical's archive on the one line that named the mirror, with every other line as the
    image has it, security.ubuntu.com's included, and the image's own file stays beside it as ubuntu.sources.orig."""
    image = (IMAGE / "sources.list.d" / "ubuntu.sources").read_text(encoding="utf-8")
    etc = box / "etc" / "apt" / "sources.list.d"
    ran = run(box, script)
    assert ran.returncode == status, ran.stderr
    assert (box / "apt-get.log").read_text(encoding="utf-8").splitlines() == [
        "update archive.ubuntu.com security.ubuntu.com",
        "install archive.ubuntu.com security.ubuntu.com",
    ]
    assert (etc / "ubuntu.sources").read_text(encoding="utf-8") == image.replace(MIRROR_URIS, ARCHIVE_URIS)
    assert (etc / "ubuntu.sources.orig").read_text(encoding="utf-8") == image


@pytest.mark.unit
@pytest.mark.assertion("RENTAL-28")
def test_a_second_script_on_the_box_keeps_the_images_sources_beside_them(box):
    """Placement installs ping on a box and the ring's setup then runs there, as a ring's placement and setup do: the
    setup finds no mirror left to change, so ubuntu.sources.orig still holds the image's file, where a setup that wrote
    the file again would put the already changed file there in its place."""
    image = (IMAGE / "sources.list.d" / "ubuntu.sources").read_text(encoding="utf-8")
    placed, set_up = run(box, PING), run(box, ring_setup.SETUP_SCRIPT)
    assert (placed.returncode, set_up.returncode) == (0, 7), placed.stderr + set_up.stderr
    assert (box / "etc" / "apt" / "sources.list.d" / "ubuntu.sources.orig").read_text(encoding="utf-8") == image
