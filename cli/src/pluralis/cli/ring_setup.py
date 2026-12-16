"""The cross-box ring's box setup, which the launcher (`pluralis.cli.ring_run`) gives each box before its driver
runs: the setup script that takes every box from its image to the commit checked out with the workspace synced, and the
mailbox on the tail's box through which the driver asks the launcher for the stages before the tail
(`pluralis.cli.mailbox`); the driver script the tail runs once the boxes are set up, and the bench options a
session's part serves one block of a paired plan by; and the pack script that a teardown runs on each box to put its
records, however its run ended, in one archive beside the archive's manifest.
"""

import shlex
from pathlib import Path
from typing import Final

import msgspec

from pluralis.cli.bench_results import REQUESTS_FILE
from pluralis.cli.blocks import BlockPlan, read_block_plan
from pluralis.cli.placement.records import GATES
from pluralis.cli.provision import UBUNTU_ARCHIVE
from pluralis.cli.rental import MANIFEST

# why: the box's records under its home, which the stages and the driver write, and the folder its archive is packed in
OUT, EXPORT, ARCHIVE = "ring/out", "ring/export", "records.tar.gz"
# why: the driver's asks for its stages and the launcher's answers, on the tail's box under its home
MAILBOX: Final = "ring/mailbox"
# why: the file in the mailbox that the tail writes, its one line saying why, once it answers an ask itself, the
# laptop away past its wait (`mailbox`); the run then stops at that ask: the driver runs no later step, and no replay
# is asked
RUN_STOPPED: Final = "run-stopped"
# why: the box's setup from the image to the commit checked out with the workspace synced and the probe ring's binary
# built, run from the home as root on a vast image, AWS's Deep Learning Base OSS image or GCP's Deep Learning VM image
# (Ubuntu 24.04 on both clouds), with Rust from rustup whatever the image holds; a cloud image's own apt-daily and
# unattended-upgrades can hold apt's locks when the setup starts: the install waits up to 600 s for dpkg's lock, and
# the list update, whose lock that wait doesn't cover, tries again 30 s later while apt names that lock, up to 20
# tries, and fails at once on any other error, both inside the setup's own bound; iproute2 brings ss, which the box's
# sampler (`box_samples`) reads each ring connection's TCP state with, and which a vast image lacks. Ubuntu's
# packages come from Canonical's own archive (`provision.UBUNTU_ARCHIVE`); @COMMIT@, @BRANCH@, @UV@ and @SYNC@ are
# filled in
SETUP_SCRIPT: Final = f"""set -euo pipefail
export DEBIAN_FRONTEND=noninteractive PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
{UBUNTU_ARCHIVE}
apt="apt-get -o DPkg::Lock::Timeout=600"
for try in $(seq 20); do
  if out=$($apt update -qq 2>&1); then break; fi
  printf '%s\\n' "$out" >&2
  case $out in *lists/lock*) test "$try" -lt 20 ;; *) exit 1 ;; esac
  echo "apt's lists lock is held, try $try of 20; trying again in 30 s" >&2
  sleep 30
done
$apt install -y -qq git curl ca-certificates build-essential openssh-client procps time iproute2 >/dev/null
curl -LsSf https://astral.sh/uv/@UV@/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
git clone -q --branch @BRANCH@ "$HOME/commit.bundle" "$HOME/work"
cd "$HOME/work"
test "$(git rev-parse HEAD)" = "@COMMIT@"
rustup toolchain install
@SYNC@
cargo build --manifest-path node/transport/Cargo.toml --release --locked --quiet -p pluralis-ring-probe
mkdir -p "$HOME/ring/mailbox" "$HOME/ring/out"
echo setup-done
"""
# why: where the setup's build leaves the probe ring's binary (`ring_probe`), in the checkout it clones, from home
PROBE_BINARY: Final = "work/node/transport/target/release/ring-probe"
# why: what brings a box's workspace up to the commit: the lock alone for a CPU stage, the lock's CUDA build and what
# it builds from source for a GPU stage
CPU_SYNC, GPU_SYNC = "uv sync --frozen", "tools/gpu-setup --profile"
# why: a probe-only box runs the probe's binary and the image's own python3 alone (the host check's tool, the pack and
# the proof), so its setup syncs no workspace, and installs no torch, no CUDA build and no model
PROBE_SYNC: Final = ": no workspace sync for a probe-only box"
# why: a box script runs the workspace's interpreter by path, `.venv/bin/python`, which leaves the workspace's own
# tools off PATH where `uv run` puts them first; the engine's CUDA extensions build with torch's `load_inline`, which
# runs `ninja` from PATH, and tools/gpu-setup installs ninja by hash into the workspace, so each script that starts
# the engine puts the workspace's bin first, run from the checkout
WORKSPACE_TOOLS: Final = 'export PATH="$PWD/.venv/bin:$PATH"'
# why: the gate record of the ring's hops and a paired plan, where the driver writes them on the tail's box from the
# copies it carries (`with_gate`, `driver_script`), each in a quoted here-document, so the shell expands nothing there
HOPS_FILE, BLOCKS_FILE = "ring/hops.json", "ring/blocks.json"
GATE_MARK: Final = "@GATE@"
_CARRIED: Final = """cat > "$HOME/{path}" <<'CARRIED_RECORD'
{text}
CARRIED_RECORD
"""
# why: the driver's two rate runs, which serve the same workload at the same sampling and token limit, drafting at K
# and plain at 0, so each drafting rate has a paired plain rate. They record no frame digests or payloads, since a rate
# is never timed with a diagnostic on, and each is labelled by the gate record of the ring's hops (BENCH-7)
RATE_RUNS: Final = f"""{GATE_MARK}$bench run $args $gated --out "$HOME/ring/out/main" --draft-length @K@ || failed
$bench run $args $gated --out "$HOME/ring/out/plain" --draft-length 0 || failed
"""
# why: the driver's runs, the identity check and the stage replay on the tail's box, each step going on whatever the
# one before it did, except once the tail has answered one of that step's asks itself, the laptop away past its wait
# (`mailbox`, RUN_STOPPED, which the driver clears as it starts): the run then stops after that step, its records kept.
# Its exit status says whether all passed. The rate runs come first (`driver_script`); the identity runs record both
# digests and payloads, so each hop's fidelity is checked there, and so does one sampled run of the panel at the
# workload's own sampling; then every stage of those three runs replays on its own box (`pluralis.testing.ring_replay`,
# RING-1 across boxes). @RATES@, @CHECKS@, @K@ and @NEW@ are filled in
DRIVER_SCRIPT: Final = f"""set -uo pipefail
cd "$HOME/work"
{WORKSPACE_TOOLS}
bench=".venv/bin/python -m pluralis.testing.bench"
args="--plan $HOME/ring/plan.json --workload $HOME/ring/workload.jsonl --max-new-tokens @NEW@"
recorded="--panel --frame-digests --frame-payloads"
gated="--hops $HOME/{HOPS_FILE}"
stopped="$HOME/{MAILBOX}/{RUN_STOPPED}"
rm -f "$stopped"
status=0
failed() {{
  status=1
  if [ -e "$stopped" ]; then echo "stopped: $(cat "$stopped"); no later step runs" >&2; exit "$status"; fi
}}
@RATES@@CHECKS@exit "$status"
"""
# why: the driver's checks after its rate runs: the identity pair, the sampled panel run, the identity check and the
# stage replay of those three runs
CHECK_RUNS: Final = """$bench run $args --out "$HOME/ring/out/on" --draft-length @K@ --greedy $recorded || failed
$bench run $args --out "$HOME/ring/out/off" --draft-length 0 --greedy $recorded || failed
$bench run $args --out "$HOME/ring/out/sampled" --draft-length @K@ $recorded || failed
$bench identity --on "$HOME/ring/out/on" --off "$HOME/ring/out/off" || failed
replay=".venv/bin/python -m pluralis.testing.ring_replay"
$replay --plan "$HOME/ring/plan.json" --workload "$HOME/ring/workload.jsonl" --out-root "$HOME/ring/out" \\
  --arm on --arm off --arm sampled || failed
"""
# why: the pack's exit status on a box that holds no records, so nothing there needs keeping
NO_RECORDS: Final = 3


def block_runs(plan: BlockPlan) -> str:
    """A paired plan's rate runs in its order, block by block, each arm's run in `out/b<block>-<arm>`, then their
    comparison; like the two rate runs, each labelled by the gate record and timed with no diagnostic on. The plan
    rides in the script."""
    plan_file = f"$HOME/{BLOCKS_FILE}"
    carried = _CARRIED.format(path=BLOCKS_FILE, text=msgspec.json.encode(plan).decode())
    runs = [
        f'$bench run $args $gated --blocks "{plan_file}" --block {block} --arm {shlex.quote(arm)} '
        f'--out "$HOME/ring/out/b{block}-{arm}" || failed\n'
        for block, order in enumerate(plan.orders, 1)
        for arm in order
    ]
    compare = f'$bench compare --blocks "{plan_file}" --runs "$HOME/ring/out" || failed\n'
    return GATE_MARK + carried + "".join(runs) + compare


def driver_script(
    draft_length: int, max_new_tokens: int, blocks: Path | None = None, *, checks_only: bool, checks: bool = True
) -> str:
    """The tail's driver at K = `draft_length` and `max_new_tokens` a request: the rate runs unless `checks_only`, as
    a smoke ring that reports no rate asks, the two at K and at 0 or the paired plan in `blocks` (`block_runs`), then,
    unless `checks` is False, the checks (CHECK_RUNS): the identity pair, the sampled panel run, the identity check and
    the stage replay; a driver with rate runs is given its gate (`with_gate`) before it is sent. `BlockPlanError` for a
    plan that cannot pair its arms, and `ValueError` for a driver asked for neither rate runs nor checks."""
    if checks_only and not checks:
        detail = "a driver of checks only, asked for no checks, runs nothing"
        raise ValueError(detail)
    plan = read_block_plan(blocks) if blocks is not None else None
    rates = "" if checks_only else RATE_RUNS if plan is None else block_runs(plan)
    filled = DRIVER_SCRIPT.replace("@RATES@", rates).replace("@CHECKS@", CHECK_RUNS if checks else "")
    return filled.replace("@K@", str(draft_length)).replace("@NEW@", str(max_new_tokens))


def with_gate(driver: str, place_dir: Path) -> str:
    """The driver carrying the newest gate record of the placement in `place_dir`, the gate the launcher ran just
    before it, written where its rate runs read it; a driver with no rate run is left as it is."""
    if GATE_MARK not in driver:
        return driver
    newest = max((place_dir / GATES).glob("*.json"))
    return driver.replace(GATE_MARK, _CARRIED.format(path=HOPS_FILE, text=newest.read_text(encoding="utf-8").strip()))


# why: a box's half of the copy check, run by the python3 that placement's host check made sure of: the box's records,
# however its run ended, packed beside a manifest of the archive's SHA-256 that `rental.copy_problems` reads; exit
# NO_RECORDS on a box that holds none. Request files go first, smallest first, so a bounded read can reach its
# part without unpacking an oversized file from an earlier part
PACK_SCRIPT: Final = f"""import hashlib, sys, tarfile
from pathlib import Path
home = Path.home()
out = home / "{OUT}"
if not out.is_dir():
    sys.exit({NO_RECORDS})
requests = []
if not out.is_symlink():
    for part in out.iterdir():
        main = part / "main"
        path = main / "{REQUESTS_FILE}"
        if not (part.is_symlink() or main.is_symlink() or path.is_symlink()) and path.is_file():
            requests.append(path)
first = {{str(path.relative_to(out.parent)) for path in requests}}
export = home / "{EXPORT}"
export.mkdir(parents=True, exist_ok=True)
with tarfile.open(export / "{ARCHIVE}", "w:gz") as archive:
    for path in sorted(requests, key=lambda p: p.stat().st_size):
        archive.add(path, arcname=str(path.relative_to(out.parent)), recursive=False)
    archive.add(out, arcname="out", filter=lambda member: None if member.name in first else member)
digest = hashlib.sha256((export / "{ARCHIVE}").read_bytes()).hexdigest()
(export / "{MANIFEST}").write_text(digest + "  {ARCHIVE}" + chr(10))
"""
