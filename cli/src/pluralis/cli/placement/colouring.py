"""The burst's batches: the usable directed edges coloured so that no box is in two edges of one colour, each colour a
batch whose bursts run at once.

A batch holds at most one edge at each box, so the batches are an edge colouring of the multigraph whose edges are the
directed pairs, a pair's two directions two parallel edges. No schedule needs fewer batches than the most edges at one
box, nor than the edge count over the most edges a batch can hold, half the boxes rounded down. Two colourings run and
the one with fewer colours is kept. The first colours the pairs by Misra and Gries's algorithm, in at most one colour
more than the most pairs at one box, and runs each colour as two batches, its pairs one way and then the other; on a
pool where every pair is usable and the box count is odd, which needs every batch to be a full matching, that is the
fewest any schedule needs. The second colours the directed edges one at a time, each into a colour free at both its
boxes or one a Kempe chain swap frees, opening a colour only when neither works; with pairs missing it needs fewer,
since a pair's two directions needn't share a colour.

Precedent: Misra and Gries, "A constructive proof of Vizing's theorem" (Information Processing Letters 41, 1992), and
the Kempe chain behind Vizing's proof. Left out: the circle method, a schedule only for a pool where every pair is
usable.
"""

from collections.abc import Collection, Sequence

type Edge = tuple[str, str]


class _Colouring:
    """A proper colouring of `edges` in progress: each edge's colour, None until it has one, and each box's edges by
    colour, at most one a colour."""

    def __init__(self, edges: Sequence[Edge]) -> None:
        self.edges = edges
        self.colour: list[int | None] = [None] * len(edges)
        self.at: dict[str, dict[int, int]] = {box: {} for edge in edges for box in edge}

    def free(self, box: str, palette: int) -> list[int]:
        """The colours under `palette` that no edge at `box` holds, lowest first."""
        return [colour for colour in range(palette) if colour not in self.at[box]]

    def put(self, index: int, colour: int) -> None:
        self.colour[index] = colour
        for box in self.edges[index]:
            self.at[box][colour] = index

    def take(self, index: int) -> int:
        colour = self.colour[index]
        if colour is None:
            message = f"edge {self.edges[index]} has no colour to take"
            raise ValueError(message)
        for box in self.edges[index]:
            del self.at[box][colour]
        self.colour[index] = None
        return colour

    def chain(self, box: str, first: int, second: int) -> tuple[list[int], str]:
        """The path of edges coloured `first` and `second` in turn from `box`, which holds no `second` edge, so the
        path is all of its two-coloured component: its edges and the box it ends at."""
        path: list[int] = []
        here, want = box, first
        while (index := self.at[here].get(want)) is not None:
            path.append(index)
            a, b = self.edges[index]
            here, want = (b if a == here else a), (second if want == first else first)
        return path, here

    def flip(self, path: Sequence[int], first: int, second: int) -> None:
        """Swap `first` and `second` along `path`, a whole two-coloured component, so the colouring stays proper."""
        taken = [self.take(index) for index in path]
        for index, colour in zip(path, taken, strict=True):
            self.put(index, second if colour == first else first)

    def classes(self) -> list[list[Edge]]:
        """The edges by colour, in colour order, each sorted."""
        found: dict[int, list[Edge]] = {}
        for edge, colour in zip(self.edges, self.colour, strict=True):
            if colour is None:
                message = f"edge {edge} was left without a colour"
                raise ValueError(message)
            found.setdefault(colour, []).append(edge)
        return [sorted(found[colour]) for colour in sorted(found)]


def _degree(edges: Collection[Edge]) -> int:
    """The most edges at one box."""
    count: dict[str, int] = {}
    for edge in edges:
        for box in edge:
            count[box] = count.get(box, 0) + 1
    return max(count.values(), default=0)


def _misra_gries(colouring: _Colouring, index: int, palette: int, pair_of: dict[frozenset[str], int]) -> None:
    """Colour pair `index` within `palette`, the most pairs at a box plus one, by Misra and Gries's steps: a maximal
    fan at its first box, the path of that box's free colour and the fan's last free colour inverted, then the fan
    rotated up to the first box whose prefix is still a fan and leaves that colour free, the pair to it taking it."""
    u, v = colouring.edges[index]

    def edge(w: str) -> int:
        return pair_of[frozenset((u, w))]

    fan = [v]
    neighbours = sorted(w for i in colouring.at[u].values() for w in colouring.edges[i] if w != u)
    while grown := [w for w in neighbours if w not in fan and colouring.colour[edge(w)] not in colouring.at[fan[-1]]]:
        fan.append(grown[0])
    held, wanted = colouring.free(u, palette)[0], colouring.free(fan[-1], palette)[0]
    if wanted in colouring.at[u]:
        colouring.flip(colouring.chain(u, wanted, held)[0], wanted, held)
    for end, w in enumerate(fan):
        prefix = all(colouring.colour[edge(fan[t + 1])] not in colouring.at[fan[t]] for t in range(end))
        if prefix and wanted not in colouring.at[w]:
            for t in range(end):
                colouring.put(edge(fan[t]), colouring.take(edge(fan[t + 1])))
            colouring.put(edge(w), wanted)
            return
    message = f"no fan box of {u} leaves colour {wanted} free, which Misra and Gries's proof rules out"
    raise ValueError(message)


def _by_pairs(directed: Sequence[Edge]) -> list[list[Edge]]:
    """The pairs coloured by Misra and Gries's algorithm, each colour two batches: its pairs one way, then the other,
    each holding only the directions that are usable."""
    pairs: list[Edge] = sorted({(min(a, b), max(a, b)) for a, b in directed})
    pair_of = {frozenset(pair): index for index, pair in enumerate(pairs)}
    colouring = _Colouring(pairs)
    palette = _degree(pairs) + 1
    for index in range(len(pairs)):
        _misra_gries(colouring, index, palette, pair_of)
    usable = set(directed)
    ways = [way for matched in colouring.classes() for way in (matched, sorted((b, a) for a, b in matched))]
    return [batch for way in ways if (batch := [edge for edge in way if edge in usable])]


def _kempe(colouring: _Colouring, index: int, palette: int) -> bool:
    """Colour edge `index` within `palette`: a colour free at both its boxes, or else, for a colour free at one box and
    another free at the other, the two-coloured path from either box swapped when it doesn't end at the other box, so
    the first box's free colour is free at both; False when no colour and no swap fits."""
    u, v = colouring.edges[index]
    free_u, free_v = colouring.free(u, palette), colouring.free(v, palette)
    if shared := [colour for colour in free_u if colour in free_v]:
        colouring.put(index, shared[0])
        return True
    for at_u in free_u:
        for at_v in free_v:
            for start, other, first, second in ((v, u, at_u, at_v), (u, v, at_v, at_u)):
                path, end = colouring.chain(start, first, second)
                if end != other:
                    colouring.flip(path, first, second)
                    colouring.put(index, first)
                    return True
    return False


def _by_edges(directed: Sequence[Edge]) -> list[list[Edge]]:
    """The directed edges coloured one at a time from the most edges at one box, a colour opened only for an edge no
    colour and no Kempe swap fits."""
    colouring = _Colouring(directed)
    palette = _degree(directed)
    for index in range(len(directed)):
        while not _kempe(colouring, index, palette):
            palette += 1
    return colouring.classes()


def batches(edges: Collection[Edge]) -> list[list[Edge]]:
    """The burst's batches over the directed `edges`: every edge in exactly one, no box in two edges of a batch, and
    of the two colourings the one with fewer, the pairs' first on a tie. Never more than twice one more than the most
    pairs at one box, which Misra and Gries's bound gives the pairs' colouring."""
    directed = sorted(set(edges))
    return min(_by_pairs(directed), _by_edges(directed), key=len)
