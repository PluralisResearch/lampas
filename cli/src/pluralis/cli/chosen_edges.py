"""The fields of a placement choice the projection (`pluralis.testing.projection`) reads."""

import msgspec


class Edge(msgspec.Struct, frozen=True):
    """The fields of a placement choice's edge the projection reads: its ends and its burst rate in Mbit/s."""

    src: str
    dst: str
    mbit_s: float | None


class Chosen(msgspec.Struct, frozen=True):
    """The fields of a placement choice the projection reads: every edge it read."""

    edges: tuple[Edge, ...]
