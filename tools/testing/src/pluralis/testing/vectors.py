"""RNG-3's committed draw vectors are twelve draw addresses, each with the 64-bit draw it gives under address
version 1.

The expected values were computed once by the reference chain of `node/engine/tests/test_draw_address.py`, which is
written from the constants of Vigna's `splitmix64.c` and checked there against its first three outputs from state 0;
the engine's `draw` did not produce them. RNG-3 checks every row against both the reference chain and the engine. A
row changes only with a new address version, because every recorded draw changes with it.

The rows hold plain integers, the role as its value (1 proposal, 2 acceptance, 3 residual, 4 bonus), so the test kit
needs no engine import. Seeds and positions follow the sampler's address rules: a round anchored at position 40 with
two drafts, the first token after a five-token prompt, a position drafted again from a new anchor, and the extremes of
the 64-bit range.
"""

from dataclasses import dataclass
from typing import Final

_SEED_A: Final = 0x0123456789ABCDEF
_SEED_B: Final = 0xD1B54A32D192ED03
_LARGEST: Final = (1 << 64) - 1


@dataclass(frozen=True, slots=True, kw_only=True)
class DrawVector:
    """One committed address and the draw it must give."""

    case_id: str
    version: int
    seed: int
    namespace: int
    position: int
    branch: int
    role: int
    index: int
    expected: int


DRAW_VECTORS: Final = (
    DrawVector(
        case_id="zero-seed-proposal-at-the-origin",
        version=1,
        seed=0,
        namespace=0,
        position=0,
        branch=0,
        role=1,
        index=0,
        expected=0xFA8656F77FCFA66B,
    ),
    DrawVector(
        case_id="first-token-after-a-five-token-prompt",
        version=1,
        seed=_SEED_A,
        namespace=1,
        position=5,
        branch=4,
        role=4,
        index=0,
        expected=0xF26EA3BF6A7379B9,
    ),
    DrawVector(
        case_id="acceptance-of-the-first-draft",
        version=1,
        seed=_SEED_A,
        namespace=1,
        position=41,
        branch=40,
        role=2,
        index=0,
        expected=0xDAB63C596698EB37,
    ),
    DrawVector(
        case_id="residual-of-the-first-draft",
        version=1,
        seed=_SEED_A,
        namespace=1,
        position=41,
        branch=40,
        role=3,
        index=0,
        expected=0x89F6B94F0DEA542F,
    ),
    DrawVector(
        case_id="bonus-after-two-drafts",
        version=1,
        seed=_SEED_A,
        namespace=1,
        position=43,
        branch=40,
        role=4,
        index=0,
        expected=0x70B8AF150E927237,
    ),
    DrawVector(
        case_id="proposal-drafted-from-anchor-40",
        version=1,
        seed=_SEED_A,
        namespace=1,
        position=42,
        branch=40,
        role=1,
        index=0,
        expected=0xFCB400F6DEC702EC,
    ),
    DrawVector(
        case_id="proposal-redrafted-from-anchor-41",
        version=1,
        seed=_SEED_A,
        namespace=1,
        position=42,
        branch=41,
        role=1,
        index=0,
        expected=0x7F8FF54008AB31E5,
    ),
    DrawVector(
        case_id="second-generation-namespace",
        version=1,
        seed=_SEED_A,
        namespace=2,
        position=41,
        branch=40,
        role=2,
        index=0,
        expected=0xFB2E263B732CDC69,
    ),
    DrawVector(
        case_id="largest-seed",
        version=1,
        seed=_LARGEST,
        namespace=1,
        position=41,
        branch=40,
        role=2,
        index=0,
        expected=0xB98FB9253E6290B8,
    ),
    DrawVector(
        case_id="largest-position-and-branch",
        version=1,
        seed=_SEED_B,
        namespace=1,
        position=_LARGEST,
        branch=_LARGEST - 1,
        role=3,
        index=0,
        expected=0x6457CF91A9517E26,
    ),
    DrawVector(
        case_id="nonzero-index",
        version=1,
        seed=_SEED_B,
        namespace=1,
        position=41,
        branch=40,
        role=2,
        index=1,
        expected=0x53BB178495903958,
    ),
    DrawVector(
        case_id="next-address-version",
        version=2,
        seed=_SEED_B,
        namespace=1,
        position=41,
        branch=40,
        role=2,
        index=0,
        expected=0xBD2EEC831E79767F,
    ),
)
