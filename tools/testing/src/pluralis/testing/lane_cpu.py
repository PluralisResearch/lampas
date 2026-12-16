"""The CPU a box that runs the gpu lane needs: one whose cores have avx512_bf16, since the lane's CPU torch arms
multiply bf16 tensors, and torch on a CPU without that flag widens every product in software. One 8,192-key case of the
MiMo attention test at 32 rows took 151.7 s there on an AMD EPYC 7663 (Zen 3), at one thread and at 36 alike, a pace
past the lane's time limits, while a Zen 5 box ran the same test to three quarters in 14 minutes.

Two checks hold a lane rental to it. Before the rental, the offer rule (`pluralis.cli.rental`) reads the offer's
`cpu_name` against the families of `pluralis.cli.cpu_families`, each with its source in Intel's or AMD's
documentation: it passes over a family known to lack the flag and ranks one known to have it above a name no family
matches. Once the box answers ssh, its own /proc/cpuinfo decides (`cpu_refusal`), since a name can be wrong or a
hypervisor can hide the flag; the command destroys a box that lacks it and `pluralis.testing.renting` rents the next
offer.
"""

import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, override

from pluralis.cli.box import Box
from pluralis.cli.cpu_families import FLAG
from pluralis.cli.lines import say
from pluralis.cli.provider import BoxId
from pluralis.cli.provision import Rental
from pluralis.cli.rental import Offer

CPUINFO: Final = "/proc/cpuinfo"
# why: the line the box's check prints before its flag test, which no vast welcome on the same output starts with
MODEL_LINE: Final = "cpu model: "
# why: the box's check: the first of the model name lines, one per core, then grep's status as the call's own, 0 when
# the flags list FLAG as a whole word, 1 when they don't and 2 when @CPUINFO@ is unreadable; sed's status, a broken
# pipe once head has closed, never reaches the call's
CHECK: Final = "sed -n 's/^model name[[:space:]]*: /@MODEL@/p' @CPUINFO@ | head -n 1; grep -qw @FLAG@ @CPUINFO@"
FOUND, MISSING = 0, 1
# units: seconds. The box's check, one sed and one grep over /proc/cpuinfo, is one ssh call within CPU_CHECK_S
CPU_CHECK_S: Final = 60.0
# units: bytes and characters. The box writes its output, so the check reads at most CHECK_READ_BYTES of it, which
# holds the provider's welcome and the one model line many times over, and keeps at most MODEL_CHARS of the model
# name, past the longest Intel and AMD name, each character a terminal acts on shown as ?
CHECK_READ_BYTES: Final = 65536
MODEL_CHARS: Final = 96
# why: the fields of a teardown's record that say what a box cost, which an unfit box's entry keeps
SPENT: Final = ("spend_usd", "invoice_usd", "invoice", "invoice_command")


@dataclass(frozen=True, slots=True, kw_only=True)
class BoxCpu:
    """What a box's own /proc/cpuinfo says: its first model name, empty when it gives none, and whether its flags list
    FLAG, None when the box gave no answer (ssh failed, the call timed out, or the file was unreadable) and `status`
    the call's exit status."""

    model: str
    bf16: bool | None
    status: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Unfit:
    """A rental's box whose own /proc/cpuinfo lists no FLAG though its order needs it, which is what its user gives
    back once it destroyed the box and the listings proved it gone, so `renting.rent` takes the next offer: the
    instance and the CPU's model name the box gave, empty when it gave none, and whether an operator's stop came while
    the box was destroyed, which ends the tries there."""

    instance_id: BoxId
    cpu: str
    stopped: bool = False

    @property
    def model(self) -> str:
        """The CPU's model name as a line says it."""
        return self.cpu or "no model name"

    @override
    def __str__(self) -> str:
        return f"its CPU ({self.model}) has no {FLAG}"


def box_cpu(box: Box, log: Path, *, timeout_s: float, cpuinfo: str = CPUINFO) -> BoxCpu:
    """What `cpuinfo` on the box says of its CPU, read by one ssh call bounded by `timeout_s` whose output, the
    provider's welcome included, is appended to `log`, which the run folder keeps as the record."""
    check = CHECK.replace("@MODEL@", MODEL_LINE).replace("@FLAG@", FLAG).replace("@CPUINFO@", shlex.quote(cpuinfo))
    status = box.ssh(check, timeout_s=timeout_s, log=log)
    text = b""
    if log.is_file():
        with log.open("rb") as output:
            text = output.read(CHECK_READ_BYTES)
    lines = text.decode("utf-8", errors="replace").splitlines()
    models = [line.removeprefix(MODEL_LINE).strip() for line in lines if line.startswith(MODEL_LINE)]
    bf16 = {FOUND: True, MISSING: False}.get(status)
    return BoxCpu(model=_shown(models[-1]) if models else "", bf16=bf16, status=status)


def _shown(model: str) -> str:
    """The box's model name as a line or the record shows it: at most MODEL_CHARS, each character a terminal acts on
    as ?."""
    return "".join(char if char.isprintable() else "?" for char in model[:MODEL_CHARS])


def cpu_refusal(box: Box, rental: Rental) -> str | Unfit | None:
    """None when the rental needs no CPU flag, or when its box's own /proc/cpuinfo lists FLAG, which is said;
    otherwise why nothing may start on the box: an Unfit when the flags lack it, which its user destroys and `rent`
    replaces, and in words when the box gave no answer within CPU_CHECK_S or the rental's deadline. The check's output
    stays in the run folder as `cpu-<instance>.txt`."""
    if not rental.cpu_bf16:
        return None
    log = rental.run_dir / f"cpu-{rental.instance_id}.txt"
    cpu = box_cpu(box, log, timeout_s=min(CPU_CHECK_S, rental.left_s()))
    if cpu.bf16 is None:
        return (
            f"the box did not say whether its CPU has {FLAG} (exit status {cpu.status}); {log.name} holds its output"
        )
    if not cpu.bf16:
        return Unfit(instance_id=rental.instance_id, cpu=cpu.model)
    say(f"the box's CPU ({cpu.model or 'no model name'}) has {FLAG}")
    return None


def unfit_box(offer: Offer, box: Unfit, record: Mapping[str, object]) -> dict[str, object]:
    """A box destroyed for its CPU as the rental's record keeps it once the next create rewrites the record: the offer,
    its host, the instance, the CPU's model name the box gave and the name the offer gave, with the state and the
    spend its user wrote into `record`, the record as the box's teardown left it."""
    spent = {key: record[key] for key in SPENT if key in record}
    return {
        "offer": offer.offer_id,
        "host": offer.host_id,
        "instance": box.instance_id,
        "cpu": box.cpu,
        "offer_cpu": offer.cpu_name,
        "state": record.get("state"),
        **spent,
    }
