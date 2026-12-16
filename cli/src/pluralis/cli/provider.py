"""The provider port: what ring placement asks of whatever rented its boxes. The seed's wait for its boxes and every
release list and destroy through it, a release drops what a run made beside its boxes through it, and the ring's
launcher reads each box's owner through it before any command reaches the box (`ring_teardown.owned`); the rent, the
key, the network rules and the launcher call each provider's own module (`pluralis.cli.vast`,
`pluralis.cli.aws`).

A box is named by its provider's id. vast's is its integer instance id, the form the placement records and the
ownership log hold, so they still read; a cloud box's is a string that names its provider and place,
`aws:<region>:<instance id>` or `gcp:<zone>:<numeric id>`, since neither cloud's id says which account, region or zone
holds it, and GCP lets a new VM take a gone VM's name. A record whose id is text of any other form, a vast id written
as text, one padded with a space or a newline, or a place or id the cloud never writes among them, is refused when it
is read, so no release matches it against the log's integer and destroys a box
it was told to keep. The provider of a box is read off its id (`provider_of`), so no record keeps it twice. The
providers are a plain mapping from a provider's name to its object in the command that rents, with no registry.
"""

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Annotated, Final, Literal, Protocol

import msgspec

from pluralis.cli.stops import Threads

# why: the two forms a cloud's id takes, whole: msgspec searches the pattern, and `$` also matches before a final
# newline, so the anchors are `\A` and `\Z`
CLOUD_ID: Final = r"\A(aws:[a-z0-9-]+:i-[0-9a-f]+|gcp:[a-z0-9-]+:[0-9]+)\Z"
type BoxId = int | Annotated[str, msgspec.Meta(pattern=CLOUD_ID)]

VAST: Final = "vast"


class ProviderError(RuntimeError):
    """A provider's call that failed, timed out or answered with something it cannot read, so what it would have shown
    or done is unknown; each provider's own error (`VastError`, `AwsError`) is one."""


def provider_of(box_id: BoxId) -> str:
    """The provider that holds the box `box_id` names: vast for an integer id, else the id's first part."""
    return VAST if isinstance(box_id, int) else box_id.split(":", 1)[0]


@dataclass(frozen=True, slots=True, kw_only=True)
class Listed:
    """One box as its provider lists it now: its whole label, None when it carries none; whether it runs with a
    direct ssh address on its public address, was lost (stopped by the provider, or reachable only through a proxy),
    or is still starting; once it runs, its public address and ssh port and the host ports the provider maps to its
    TCP and UDP ports, by the box's port; and why a lost box is lost."""

    label: str | None
    state: Literal["starting", "running", "lost"]
    public_ip: str | None = None
    ssh_port: int | None = None
    tcp_ports: Mapping[str, int] = field(default_factory=dict[str, int])
    udp_ports: Mapping[str, int] = field(default_factory=dict[str, int])
    note: str = ""


class Provider(Protocol):
    """The calls a placement makes of one provider after its boxes are rented, each bounded by the provider's own call
    bounds and by what is left of the rental's deadline when the provider was given one. A release calls `destroy`
    once for each provider, with every box of the run there, so each provider paces its own calls. The port has no
    guard verb yet: the host check reads a box's guard over its ssh."""

    def listing(self) -> Mapping[BoxId, Listed]:
        """Every box the provider shows that may carry one of the owner's labels, by id, read-only: what the seed's
        wait and a release read to find each box's state and label. A box of another owner may be listed, never acted
        on. ProviderError when the provider's listing fails."""
        ...

    def owner_refusal(self, box_id: BoxId, label: str) -> str | None:
        """Why the box `box_id` names is not this run's to reach, read now from the provider's record of that id with
        the marks its `destroy` reads back (vast's label, AWS's owner and name tags, GCP's name and owner and run
        labels): no box recorded under the id, a mark that is another's or missing, or a box of another provider;
        None when every mark is this run's under `label` whole. Read-only. ProviderError when the read fails, and the
        caller then leaves the box alone, as it does another owner's."""
        ...

    def destroy(self, boxes: Mapping[BoxId, str], *, pause_s: float) -> dict[BoxId, str | None]:
        """Destroy each box `boxes` names by its id once its label, read back, is the label given it there whole, and
        wait until the provider's listings show it gone, `pause_s` apart. By id, None for each box that is gone, and
        otherwise why the operator must look, a box that reads back as another's among them, which is left alone."""
        ...

    def drop_rules(self, members: Collection[str]) -> str | None:
        """Make the network rules the run made on this provider (AWS's security groups) admit only `members`, the
        public addresses of the boxes the run keeps, beside the operator's, and delete them once its listing shows none
        of the run's boxes, each read back as the run's by name and owner first; a provider that makes none has none.
        None when none is left otherwise; else why the operator must look."""
        ...


@dataclass(frozen=True, slots=True)
class Unreachable:
    """A provider no call reaches, `why` said in place of each answer, for a step that destroys and goes on through
    the other providers: its listing fails, so a release names it left, and each of its boxes stays outstanding and
    unreached, since nothing here reads it back."""

    why: str

    def listing(self) -> Mapping[BoxId, Listed]:
        """Never a listing: ProviderError with `why`."""
        raise ProviderError(self.why)

    def owner_refusal(self, box_id: BoxId, label: str) -> str | None:
        """`why`, so no command reaches `box_id`."""
        return self.why

    def destroy(self, boxes: Mapping[BoxId, str], *, pause_s: float) -> dict[BoxId, str | None]:
        """`why` for each box `boxes` names, so each stays outstanding."""
        return dict.fromkeys(boxes, self.why)

    def drop_rules(self, members: Collection[str]) -> str | None:
        """`why`, so the run's rules on the provider stay as they are."""
        return self.why


def destroy_all(
    providers: Mapping[str, Provider], boxes: Mapping[BoxId, str], *, pause_s: float
) -> dict[BoxId, str | None]:
    """Each box `boxes` names, by id with its label, destroyed through its own provider (`provider_of`), each provider
    given all of its boxes at once (`Provider.destroy`) and the providers in parallel; by id in the order given, None
    for each box gone and else why not, a box whose provider `providers` lacks left alone."""
    by_provider: dict[str, dict[BoxId, str]] = {}
    for box_id, label in boxes.items():
        by_provider.setdefault(provider_of(box_id), {})[box_id] = label

    def ended(name: str) -> Mapping[BoxId, str | None]:
        if (provider := providers.get(name)) is not None:
            return provider.destroy(by_provider[name], pause_s=pause_s)
        return {
            box: f"left alone: this release reaches no {name} box, {box}; destroy it there"
            for box in by_provider[name]
        }

    with Threads(max(1, len(by_provider)), finishing=True) as pool:
        ends = {box_id: why for each in pool.map(ended, by_provider) for box_id, why in each.items()}
    return {box_id: ends[box_id] for box_id in boxes}


def each_at_once(boxes: Mapping[BoxId, str], destroy: Callable[[BoxId, str], str | None]) -> dict[BoxId, str | None]:
    """`destroy` of each box `boxes` names, by id with its label, all at once, each in a thread of its own: by id, what
    each returned. A cloud's destroy, whose own reads look for one box, goes this way."""
    with Threads(max(1, len(boxes)), finishing=True) as pool:
        return dict(zip(boxes, pool.map(destroy, boxes, boxes.values()), strict=True))
