"""Every random draw is a pure function of its address, and every field of the address reaches the draw, so a retry
draws nothing new and no two roles, positions or branches share a uniform."""

import dataclasses
import math
import re

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from pluralis.engine.sampling.address import (
    ADDRESS_VERSION,
    AddressFieldError,
    DrawAddress,
    Role,
    draw,
    draw_each,
    top53,
    top53_each,
    uniform,
)
from pluralis.testing.vectors import DRAW_VECTORS, DrawVector

U64 = st.integers(min_value=0, max_value=(1 << 64) - 1)
FIELD_VALUES = {
    "version": U64,
    "seed": U64,
    "namespace": U64,
    "position": U64,
    "branch": U64,
    "role": st.sampled_from(Role),
    "index": U64,
}
ADDRESSES = st.builds(DrawAddress, **FIELD_VALUES)

# why: the reference step below is written from Vigna's splitmix64.c, separately from the engine's module, so the
# committed vectors are anchored to the published generator.
GAMMA = 0x9E3779B97F4A7C15
MULTIPLIER_1 = 0xBF58476D1CE4E5B9
MULTIPLIER_2 = 0x94D049BB133111EB
VIGNA_FIRST_OUTPUTS = (0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F)

# why: draws at other addresses, made between RNG-1's two reads; built at import so the test times only the draws
INTERLEAVED = tuple(
    DrawAddress(version=ADDRESS_VERSION, seed=7, namespace=2, position=p, branch=p - 1, role=Role.PROPOSAL, index=0)
    for p in range(1, 10_001)
)
DKW_ALPHA = 1e-6
DKW_POSITIONS = 65_536


def splitmix64(state):
    """One call of Vigna's `next()`, returning the advanced state and its output."""
    state = (state + GAMMA) % 2**64
    z = ((state ^ (state >> 30)) * MULTIPLIER_1) % 2**64
    z = ((z ^ (z >> 27)) * MULTIPLIER_2) % 2**64
    return state, z ^ (z >> 31)


def reference_chain(vector: DrawVector) -> int:
    """The draw address's chain with the reference step. It starts from the seed, then folds in version, namespace,
    position, branch, role and index, each by xor and one SplitMix64 output from that state."""
    value = vector.seed
    for field in (vector.version, vector.namespace, vector.position, vector.branch, vector.role, vector.index):
        _, value = splitmix64(value ^ field)
    return value


def one_field_apart(field):
    """Two addresses equal in every field except `field`."""
    return (
        st.tuples(ADDRESSES, FIELD_VALUES[field])
        .filter(lambda pair: getattr(pair[0], field) != pair[1])
        .map(lambda pair: (pair[0], dataclasses.replace(pair[0], **{field: pair[1]})))
    )


def kolmogorov_distance(sorted_uniforms):
    """sup |F_n(x) - x| of the empirical distribution of sorted values in [0, 1)."""
    n = len(sorted_uniforms)
    return max(max((i + 1) / n - u, u - i / n) for i, u in enumerate(sorted_uniforms))


@pytest.mark.unit
@pytest.mark.assertion("RNG-1")
@pytest.mark.parametrize("role", list(Role), ids=lambda role: role.name.lower())
def test_an_address_draws_the_same_value_after_other_draws(role):
    """One address gives the same draw before and after 10,000 other draws; a generator with hidden state would draw a
    new value on a retry or a resume, so a replayed round could commit another token."""
    address = DrawAddress(
        version=ADDRESS_VERSION, seed=0x5EED, namespace=1, position=42, branch=41, role=role, index=0
    )
    before = draw(address)
    for other in INTERLEAVED:
        draw(other)
    assert draw(address) == before


@pytest.mark.model
@pytest.mark.assertion("RNG-2")
@pytest.mark.parametrize("field", list(FIELD_VALUES))
@given(data=st.data())
def test_a_change_in_any_one_field_changes_the_draw(field, data):
    """Two addresses that differ in exactly one field give different 64-bit draws; a field the chain ignores lets two
    draws share a value, such as a position drafted again from a new anchor reusing its old uniform."""
    base, changed = data.draw(one_field_apart(field), label="addresses")
    assert draw(changed) != draw(base)


@pytest.mark.unit
@pytest.mark.assertion("RNG-2")
@pytest.mark.parametrize("field", ["version", "seed", "namespace", "position", "branch", "role", "index"])
@pytest.mark.parametrize(
    "value",
    [-1, 1 << 64, 0.5, 5.0, True],
    ids=["below-zero", "past-64-bits", "a-fraction", "a-whole-float", "a-boolean"],
)
def test_a_field_that_is_not_an_integer_in_64_bits_is_refused(field, value):
    """A field outside [0, 2^64), a float or a bool is refused at construction. Taken modulo 2^64, a wider value would
    alias an address inside the range, so position 2^64 + 5 would share the draws of position 5. A float or a bool
    passes the range check but is no integer, so the chain would fail on it at the draw or read True as 1."""
    fields = {
        "version": 1,
        "seed": 7,
        "namespace": 1,
        "position": 5,
        "branch": 4,
        "role": Role.ACCEPTANCE,
        "index": 0,
        field: value,
    }
    with pytest.raises(AddressFieldError, match=rf"field {field} = {re.escape(str(value))} "):
        DrawAddress(**fields)


@pytest.mark.model
@pytest.mark.assertion("RNG-2")
@given(base=ADDRESSES)
def test_the_four_roles_at_one_position_draw_four_uniforms(base):
    """The proposal, acceptance, residual and bonus draws at one position are four different 53-bit uniforms, so the
    residual of a rejected draft never reuses the uniform that rejected it."""
    assert len({top53(draw(dataclasses.replace(base, role=role))) for role in Role}) == len(Role)


@pytest.mark.unit
@pytest.mark.assertion("RNG-3")
def test_the_reference_step_reproduces_splitmix64_from_state_zero():
    """The test's SplitMix64 step gives the first three outputs of Vigna's splitmix64.c from state 0, so the reference
    chain that checks the committed vectors runs the published generator, and the engine's code plays no part."""
    first_state, first = splitmix64(0)
    second_state, second = splitmix64(first_state)
    _, third = splitmix64(second_state)
    assert (first, second, third) == VIGNA_FIRST_OUTPUTS


@pytest.mark.unit
@pytest.mark.assertion("RNG-3")
@pytest.mark.parametrize("vector", DRAW_VECTORS, ids=lambda vector: vector.case_id)
def test_a_committed_address_gives_its_recorded_draw(vector):
    """A committed address gives its recorded draw, and the reference chain gives the same value; a changed constant,
    field order or role value would change every recorded draw without a new address version."""
    address = DrawAddress(
        version=vector.version,
        seed=vector.seed,
        namespace=vector.namespace,
        position=vector.position,
        branch=vector.branch,
        role=Role(vector.role),
        index=vector.index,
    )
    assert reference_chain(vector) == vector.expected
    assert draw(address) == vector.expected


@pytest.mark.model
@pytest.mark.assertion("RNG-4")
def test_consecutive_positions_draw_uniforms_inside_the_dkw_band():
    """The uniforms of 65,536 consecutive positions stay inside the DKW band of U(0, 1) at a false-alarm rate of 1e-6;
    a mixing step without its multiplies never carries low bits into the top bits, so neighbouring positions cluster
    and leave the band. One lost multiply or shift still mixes; RNG-3's committed values catch it."""
    uniforms = sorted(
        uniform(
            draw(
                DrawAddress(
                    version=ADDRESS_VERSION,
                    seed=0xC0FFEE,
                    namespace=1,
                    position=position,
                    branch=17,
                    role=Role.ACCEPTANCE,
                    index=0,
                )
            )
        )
        for position in range(DKW_POSITIONS)
    )
    assert kolmogorov_distance(uniforms) < math.sqrt(math.log(2 / DKW_ALPHA) / (2 * DKW_POSITIONS))


def word(value: int) -> int:
    """A value in [0, 2^64) as the int64 with the same bits, how a tensor holds an address field."""
    return value - 2**64 if value >= 2**63 else value


def tensor_draws(addresses: list[DrawAddress]) -> tuple[list[int], list[int]]:
    """The tensor chain's 64-bit draws and top 53 bits for addresses that share every field but position, branch and
    role, as unsigned integers."""
    first = addresses[0]

    def column(name: str) -> torch.Tensor:
        return torch.tensor([word(int(getattr(address, name))) for address in addresses], dtype=torch.int64)

    words = draw_each(
        seed=first.seed,
        namespace=first.namespace,
        position=column("position"),
        branch=column("branch"),
        role=column("role"),
        version=first.version,
        index=first.index,
    )
    return [value % 2**64 for value in words.tolist()], top53_each(words).tolist()


@pytest.mark.model
@pytest.mark.assertion("RNG-5")
@given(base=ADDRESSES, varied=st.lists(st.tuples(U64, U64, st.sampled_from(Role)), min_size=1, max_size=64))
def test_the_tensor_chain_draws_what_the_scalar_chain_draws(base, varied):
    """For addresses with every field anywhere in [0, 2^64), up to 64 of them in one call that differ in position,
    branch and role, the tensor chain gives each address's 64-bit draw and its top 53 bits. An arithmetic right shift
    where the chain shifts logically, a multiply that does not wrap modulo 2^64, or a field folded out of its order,
    gives another draw for some address."""
    addresses = [
        dataclasses.replace(base, position=position, branch=branch, role=role) for position, branch, role in varied
    ]
    expected = [draw(address) for address in addresses]
    assert tensor_draws(addresses) == (expected, [top53(value) for value in expected])


@pytest.mark.unit
@pytest.mark.assertion("RNG-5")
@pytest.mark.parametrize(
    ("field", "value"),
    [("seed", -1), ("namespace", 2**64), ("version", 0.5)],
    ids=["seed-below-zero", "namespace-at-2-to-the-64", "version-not-an-integer"],
)
def test_the_tensor_chain_refuses_a_shared_field_outside_its_range(field, value):
    """A shared field the host folds, outside [0, 2^64) or not an integer, is refused by name as `DrawAddress` refuses
    it; a chain that took it would fold an aliased value into every draw of the session."""
    fields = {"seed": 7, "namespace": 1, "version": ADDRESS_VERSION, field: value}
    position = torch.tensor([1], dtype=torch.int64)
    with pytest.raises(AddressFieldError, match=f"^draw address field {field} = "):
        draw_each(position=position, branch=position, role=position, **fields)
