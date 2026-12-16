"""The renter port of the CLI's `box` group: what its commands ask of the provider that rents their one box, so `run`,
`keep`, `exec`, `send`, `attach` and `destroy` read the same on vast.ai and on GCP. vast's renter (`VastRenter`) wraps
the vast calls the commands made before GCP joined; GCP's is `pluralis.testing.gcp_rental.GcpRenter`. `run` and `keep`
pick one with `--provider`; every later command reads it off the record's box id (`provider.provider_of`), so a record
never names its provider twice.

A box that runs the gpu lane needs a CPU with avx512_bf16 (`pluralis.testing.lane_cpu`). vast's offers name many
CPUs, so its renter holds an offer and the box to that (`renting.rent`, `lane_cpu.cpu_refusal`) and replaces a box
that lacks it. GCP's G4 is one machine type on AMD EPYC 9B45 (Zen 5), whose cores have it, so GCP's renter checks no
CPU.
"""

import argparse
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol, cast

from pluralis.cli.box import Box, ssh_address
from pluralis.cli.gcp import LIST_PAUSE_S as GCP_LIST_PAUSE_S
from pluralis.cli.guard import ready
from pluralis.cli.lines import say
from pluralis.cli.provider import CLOUD_ID, VAST, BoxId, provider_of
from pluralis.cli.provision import DEFAULT_GPU, Order, Rental, bring_up, checked_key, found_cli, wait_running
from pluralis.cli.rental import PreconditionError, invoice, label_refusal
from pluralis.cli.vast import LIST_PAUSE_S, Vast, VastError, destroy
from pluralis.testing import gcp_rental
from pluralis.testing.lane_cpu import Unfit, cpu_refusal
from pluralis.testing.renting import rent

GCP: Final = gcp_rental.PROVIDER


class Renter(Protocol):
    """The calls a gpu-run command makes of the provider that rents its box, each bounded by the provider's own call
    bounds. A failed call raises `provider.ProviderError`, which the commands settle as they settled vast's; a call
    refused once the box exists raises `rental.PreconditionError`, which they settle the same way (GCP's bring-up when
    this machine's address can't be read)."""

    def rent[T](self, order: Order, use: Callable[[Rental], T]) -> T | None:
        """What `use` gives for the box the order asks for, created under its label with the record written at each
        step; None when nothing was rented, the last line saying so and what to do next. A box `use` gives back as
        Unfit, destroyed for its CPU, is replaced where the provider offers other CPUs, and the last Unfit returned
        once the tries end."""
        ...

    def bring_up(self, rental: Rental) -> Box | str | None:
        """The box just created once it runs at an ssh address; None when it never will before the deadline, so it
        holds nothing to keep; why it was left alone when it reads back as another's."""
        ...

    def wait_running(self, rental: Rental) -> Box | str | None:
        """As `bring_up`, for a box created earlier (`attach`)."""
        ...

    def ready(
        self, box: Box, rental: Rental, deadline: int, *, ssh_wait_s: float, guard_wait_s: float
    ) -> str | Unfit | None:
        """None once the box's ssh answers and its deadline guard, at `deadline` in UTC epoch seconds, reads back
        armed; otherwise why no work may start on it, an Unfit when its CPU lacks the flag the rental needs."""
        ...

    def reached(self, box_id: BoxId, label: str, run_dir: Path, *, deadline: float) -> Box | str:
        """The kept box over ssh, after its provider's record shows `box_id` under `label` whole, started again when
        its provider stopped it and its `deadline`, UTC epoch seconds, allows; otherwise why it is left alone."""
        ...

    def rest(self, box_id: BoxId, label: str) -> None:
        """Leave the box as this command found it, its marks read back as `label`'s first: stopped again when the
        command started it (`reached`) and then refused to go on, so a refused destroy never leaves it billing."""
        ...

    def destroy(self, box_id: BoxId, label: str, *, pause_s: float) -> str | None:
        """Destroy the box once its marks read back as `label`'s, then wait until it is gone, `pause_s` apart; None
        when it is gone, otherwise why the operator must look."""
        ...

    def spent(self, box_id: BoxId, label: str) -> dict[str, object]:
        """The provider's own bill of the gone box as the record keeps it beside the estimate, or why there is none."""
        ...

    def watched(self, rental: Rental) -> Rental:
        """`rental` with its waits ended once the provider shows its box stopped, where a provider can stop one."""
        ...


@dataclass(frozen=True, slots=True)
class VastRenter:
    """vast.ai behind the renter port, through the vast CLI `vast`."""

    vast: Vast

    def rent[T](self, order: Order, use: Callable[[Rental], T]) -> T | None:
        """The cheapest offer's box, replaced by the next offer's when `use` finds its CPU unfit (`renting.rent`)."""
        return rent(self.vast, order, use)

    def bring_up(self, rental: Rental) -> Box | str | None:
        """The rental's key attached, then the wait (`provision.bring_up`)."""
        return bring_up(self.vast, rental)

    def wait_running(self, rental: Rental) -> Box | str | None:
        """The wait alone (`provision.wait_running`)."""
        return wait_running(self.vast, rental)

    def ready(
        self, box: Box, rental: Rental, deadline: int, *, ssh_wait_s: float, guard_wait_s: float
    ) -> str | Unfit | None:
        """The box's own guard's word over ssh (`guard.ready`), then, for a rental that needs it, its own CPU's
        avx512_bf16 (`lane_cpu.cpu_refusal`)."""
        refused = ready(box, rental, deadline, ssh_wait_s=ssh_wait_s, guard_wait_s=guard_wait_s)
        return refused if refused is not None else cpu_refusal(box, rental)

    def reached(self, box_id: BoxId, label: str, run_dir: Path, *, deadline: float) -> Box | str:
        """The box once vast shows it running at an ssh address under its id and whole label; vast restarts a
        stopped box itself, so `deadline` asks nothing here."""
        del deadline
        instance_id = cast("int", box_id)
        fields = self.vast.call("show", "instance", str(instance_id))
        refused = label_refusal(fields, instance_id=instance_id, label=label)
        if refused is not None:
            return refused
        shown = cast("dict[str, object]", fields)
        address = ssh_address(shown)
        if shown.get("actual_status") != "running" or address is None:
            return f"the provider shows the box {shown.get('actual_status')!r}, not running at an ssh address"
        return Box(host=address[0], port=address[1], run_dir=run_dir)

    def rest(self, box_id: BoxId, label: str) -> None:
        """Nothing: `reached` never starts a vast box, which vast restarts itself."""
        del box_id, label

    def destroy(self, box_id: BoxId, label: str, *, pause_s: float) -> str | None:
        """`vast.destroy`, its label read back first."""
        return destroy(self.vast, cast("int", box_id), label, pause_s=pause_s)

    def spent(self, box_id: BoxId, label: str) -> dict[str, object]:
        """vast's invoice for the gone instance: the total in USD and each charge, or no total and why vast gave none,
        with the command that reads it later."""
        command = ("show", "invoices", "--only_charges", "--instance_label", label)
        again = f"vastai {' '.join(command)} --raw"
        try:  # boundary: the vast CLI once the box is gone; an invoice it cannot give is recorded as unread
            found = invoice(self.vast.call(*command), cast("int", box_id))
        except VastError as error:
            found = str(error)
        if isinstance(found, str):
            say(f"no invoice of record: {found}; read it later with: {again}")
            return {"invoice_usd": None, "invoice": found, "invoice_command": again}
        charges = ", ".join(f"{kind} {usd:.3f}" for kind, usd in found.charges.items())
        say(f"vast's invoice for {label}: {found.total_usd:.3f} USD ({charges})")
        return {"invoice_usd": found.total_usd, "invoice": dict(found.charges), "invoice_command": again}

    def watched(self, rental: Rental) -> Rental:
        """`rental` as it is: a vast box's restart is read by the script's poll (`detached.RESTARTED`)."""
        return rental


def chosen(args: argparse.Namespace) -> tuple[Renter, list[str]]:
    """The renter `run` or `keep` rents through, by `--provider`, and the GPU names its box may have: on GCP its
    machine's card alone, or none, or `--gpu`'s names on vast, DEFAULT_GPU when none is given; vast's key and CLI are
    checked here."""
    if args.provider == GCP:
        renter = gcp_rental.from_arguments(args)
        return renter, [] if renter.machine.gpu is None else [renter.machine.gpu]
    checked_key()
    return VastRenter(Vast(cli=found_cli(str(args.vastai)))), args.gpu or [DEFAULT_GPU]


def pause_of(box_id: BoxId) -> float:
    """The pause between a destroy's listings on the provider of the box `box_id` names."""
    return LIST_PAUSE_S if provider_of(box_id) == VAST else GCP_LIST_PAUSE_S


def at_deadline(rental: Rental) -> str:
    """What the guard of the rental's box does at its deadline, as a line tells the operator: vast's destroys the box,
    while GCP's stops it, as it does at a preemption (`gcp.KEEP_ACTION`, since gpu-run's GCP boxes have a run
    duration), so its disk is kept for a revive and bills until a destroy deletes it."""
    if provider_of(rental.instance_id) == VAST:
        return "its guard destroys it at its deadline"
    return "its guard stops it at its deadline, and its disk bills until you destroy it"


def recorded_id(record: Mapping[str, object], run_dir: Path) -> BoxId:
    """The box id a rental's record names: vast's whole number, or GCP's `gcp:<zone>:<numeric id>`; any other value
    is refused, so no command acts on a box the record doesn't name exactly."""
    value = record.get("instance")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.startswith(f"{GCP}:") and re.fullmatch(CLOUD_ID, value):
        return value
    reason = f"{run_dir}'s record names no created box ({value!r})"
    raise PreconditionError(reason)


def renter_for(record: Mapping[str, object], run_dir: Path, *, vastai: str | None, gcloud: str | None) -> Renter:
    """The renter of the box the record names: vast's through `vastai`, else the CLI the record keeps, else vastai
    on PATH, its key checked first; GCP's through `gcloud`, else the record's, else gcloud on PATH, under the owner
    the record keeps."""
    box_id = recorded_id(record, run_dir)
    if provider_of(box_id) == VAST:
        checked_key()
        kept = record.get("vastai")
        return VastRenter(Vast(cli=found_cli(vastai or (kept if isinstance(kept, str) else "vastai"))))
    return gcp_rental.renter_of(record, run_dir, gcloud_cli=gcloud)
