"""A state slot that one session released gives the next session DeepSeek's rows over the same tensors, on the tiny
DeepSeek V4 on the CPU (SLOT-1).

A stage keeps each session's state in a slot whose tensors stay at fixed addresses, since a CUDA graph captured over a
slot reads and writes those addresses at every replay. When a session ends, the state pool hands its slot back to the
stage, which resets it and gives it to the next session. The sessions here take their states from the real state pool,
as the stage's `execute` takes them for each row. Each session's rows are held to DeepSeek's reference fed its prompt
from position 0 (`ReferenceV4.rows`), never to another run of the plugin, which would share a reset that missed a
tensor or a slot given to two sessions; RING-1's one-process reference ring runs the plugin's code, so it would share
them too. Since kernels run batched, no row is compared with the reference's by bits: each is within MARGIN-1 of the
reference run in float64 and within KERNEL-1's gate of its bf16 run (`outside_margins`). Both tiny configurations run,
bf16 and V4 Flash's formats.
"""

import dataclasses
from typing import Final

import pytest
import torch

from pluralis.cli.ring_cut import DEEPSEEK_V4_TINY
from pluralis.contracts.plan import SessionRef
from pluralis.engine.backends.cpu import CpuBackend
from pluralis.engine.config import MAX_SESSIONS
from pluralis.engine.plugins.deepseek_v4.config import CONFIGS, TINY
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.plugins.deepseek_v4.slots import Slot, SlotError
from pluralis.engine.plugins.deepseek_v4.weights import SeededWeights
from pluralis.engine.ports import StageModelPort
from pluralis.engine.state.pool import StatePool
from pluralis.testing.manifests import RingStage, manifest
from pluralis.testing.reference import first_difference, outside_margins
from pluralis.testing.reference.deepseek_v4 import ReferenceV4

# why: the bf16 tiny configuration and the one with V4 Flash's weight formats
MODELS = (
    pytest.param("deepseek-v4-tiny", id="bf16"),
    pytest.param("deepseek-v4-tiny-quantised", id="fp8-fp4"),
)
# why: the ring lane's profile drafts K = 3, so its first session gets the slot the stage made at load
DRAFT_LENGTH: Final = 3
# why: 40 tokens cross the ratio-4 and ratio-8 compression boundaries and wrap the window ring, so the first session
# writes every row of every ring before it releases its slot
FIRST = tuple(torch.randint(0, TINY.vocab_size, (40,), generator=torch.Generator().manual_seed(4)).tolist())
SECOND = tuple(torch.randint(0, TINY.vocab_size, (40,), generator=torch.Generator().manual_seed(6)).tolist())
FIRST_SESSION: Final = SessionRef(session_id="s-1", session_epoch=1)
SECOND_SESSION: Final = SessionRef(session_id="s-2", session_epoch=1)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Served:
    """One session's tail logits at every position of its prompt, [40, vocab] in fp32, the state the pool gave it,
    and the names of that state's tensors that differed from a never-used state's when the pool gave it."""

    rows: torch.Tensor
    state: object
    stale: list[str]


@pytest.fixture(scope="module")
def backend() -> CpuBackend:
    """The CPU backend runs one thread and deterministic algorithms for the whole worker process."""
    return CpuBackend()


@pytest.fixture(scope="module", params=MODELS)
def model_id(request: pytest.FixtureRequest) -> str:
    """Each tiny configuration's model id, the plugin's and the reference's."""
    return request.param


@pytest.fixture(scope="module")
def reference(model_id: str) -> ReferenceV4:
    """DeepSeek's reference model in bf16 on the configuration's seeded weights, which computes each prompt's rows
    once."""
    config = CONFIGS[model_id]
    return ReferenceV4(config, SeededWeights(config))


@pytest.fixture(scope="module")
def oracle(model_id: str) -> ReferenceV4:
    """The same reference in float64, the oracle of its declared algorithm, which computes each prompt's rows once."""
    config = CONFIGS[model_id]
    return ReferenceV4(config, SeededWeights(config), dtype=torch.float64)


def outside_reference(
    rows: torch.Tensor, prompt: tuple[int, ...], reference: ReferenceV4, oracle: ReferenceV4
) -> str | None:
    """None when a session's logits [40, vocab] are within the error margins of the reference's for its prompt;
    otherwise the first reason, in one line."""
    return outside_margins(rows, reference.rows(prompt), oracle.rows(prompt))


def stage_of_every_layer(model_id: str, backend: CpuBackend) -> StageModelPort:
    """One stage holding all eight layers, loaded with its first slot; no address is ever dialled."""
    model = dataclasses.replace(DEEPSEEK_V4_TINY, model_id=model_id)
    ring = manifest([RingStage(node_id="node-0", address="127.0.0.1:9", layer_start=0, layer_end=8)], model=model)
    return DeepSeekV4Plugin().load_stage(ring, 0, backend)


def pool_of(stage: StageModelPort) -> StatePool:
    """The stage's state pool, as the composition root builds it at the profile's K and the session limit."""
    return StatePool(stage, DRAFT_LENGTH, MAX_SESSIONS.value, recurrent=False)


def stale(state: object) -> list[str]:
    """The names of the slot's state tensors whose bits differ from a never-used state's, every element at its
    descriptor's value as the backend allocates it."""
    assert isinstance(state, Slot)
    return [
        descriptor.name
        for descriptor, tensor in state.state
        if first_difference(tensor, torch.full(descriptor.shape, descriptor.fill, dtype=descriptor.dtype)) is not None
    ]


def serve_in_turn(stage: StageModelPort, pool: StatePool, prompts: dict[SessionRef, tuple[int, ...]]) -> list[Served]:
    """Each session's rows and state, in the order of `prompts`. Position p of each session runs alone, the sessions in
    turn, each row's state taken from the pool as the stage's `execute` takes it."""
    rows: dict[SessionRef, list[torch.Tensor]] = {session: [] for session in prompts}
    states = {session: pool.acquire(session, 0, 1, prefill=False) for session in prompts}
    handed = {session: stale(state) for session, state in states.items()}
    for position in range(len(FIRST)):
        for session, prompt in prompts.items():
            states[session] = pool.acquire(session, position, 1, prefill=False)
            logits = stage.run(states[session], position, [prompt[position]], None).logits
            assert logits is not None
            rows[session].append(logits)
    return [Served(rows=torch.cat(rows[session]), state=states[session], stale=handed[session]) for session in prompts]


def addresses(state: object) -> dict[str, int]:
    """The address of every tensor of a slot that its steps read and write: each state tensor by its name, the
    position, and each layer's buffers."""
    assert isinstance(state, Slot)
    tensors = {descriptor.name: tensor for descriptor, tensor in state.state}
    tensors["position"] = state.position
    for index, part in enumerate(state.layers):
        for field in dataclasses.fields(part.buffers):
            tensors[f"buffers.{index}.{field.name}"] = getattr(part.buffers, field.name)
    return {name: tensor.data_ptr() for name, tensor in tensors.items()}


@pytest.mark.assertion("SLOT-1")
def test_a_released_slot_gives_the_next_session_the_reference_rows_over_the_same_tensors(
    backend, model_id, reference, oracle
):
    """The second session, given the slot the first released, gets it holding a never-used state's values and gets
    rows within the error margins of DeepSeek's for its own prompt, and every tensor of the slot keeps the address it
    had in the first session, which a graph captured over the slot reads at each replay. A slot handed back without its
    reset would let the second session's first overlap window pool the first session's rows at position 3. A pool
    that kept a released state, or a stage that made each session a new slot, would serve right rows over new tensors,
    and on a GPU capture a new set of graphs before each session's first token."""
    stage = stage_of_every_layer(model_id, backend)
    pool = pool_of(stage)
    (first,) = serve_in_turn(stage, pool, {FIRST_SESSION: FIRST})
    first_addresses = addresses(first.state)
    pool.release(FIRST_SESSION)
    (second,) = serve_in_turn(stage, pool, {SECOND_SESSION: SECOND})
    assert second.stale == []
    assert outside_reference(second.rows, SECOND, reference, oracle) is None
    assert addresses(second.state) == first_addresses


@pytest.mark.slow
@pytest.mark.assertion("SLOT-1")
def test_two_sessions_held_at_once_each_get_the_reference_rows(backend, model_id, reference, oracle):
    """Two sessions held at once, their positions run in turn one at a time, each get a slot holding a never-used
    state's values and rows within the error margins of DeepSeek's for their own prompt. A slot given to the second
    session while the first held it would let each session's writes reach the other's reads. The second session's
    slot is made and warmed while the first holds slot 0, so a warm-up left without its reset would hand it the
    warm-up's rows, which at some draft lengths a session reads before it writes them (at K = 4, the first overlap
    window's rows). Slow: both references run each session's prompt, about 100 s on a 2-CPU runner in V4 Flash's
    formats."""
    stage = stage_of_every_layer(model_id, backend)
    first, second = serve_in_turn(stage, pool_of(stage), {FIRST_SESSION: FIRST, SECOND_SESSION: SECOND})
    assert (first.stale, second.stale) == ([], [])
    assert outside_reference(first.rows, FIRST, reference, oracle) is None
    assert outside_reference(second.rows, SECOND, reference, oracle) is None


def released(stage: StageModelPort, other: StageModelPort) -> object:
    """A slot that this stage handed out and took back."""
    del other
    state = stage.new_state(DRAFT_LENGTH)
    stage.release_state(state)
    return state


def another_stages(stage: StageModelPort, other: StageModelPort) -> object:
    """A slot that another stage of the same layers holds for a session, while this stage holds its own slot of the
    same index for one, so only the slot's owner tells the two apart."""
    stage.new_state(DRAFT_LENGTH)
    return other.new_state(DRAFT_LENGTH)


def not_a_slot(stage: StageModelPort, other: StageModelPort) -> object:
    """A value that is no slot."""
    del stage, other
    return object()


@pytest.mark.assertion("SLOT-1")
@pytest.mark.parametrize(
    "state_of",
    [
        pytest.param(released, id="released"),
        pytest.param(another_stages, id="another-stages"),
        pytest.param(not_a_slot, id="not-a-slot"),
    ],
)
def test_a_state_no_session_holds_on_this_stage_is_refused(backend, state_of):
    """`run` refuses by name a slot this stage took back, a slot another stage holds and a value that is no slot. Run,
    the first would compute from whatever the next session writes into it, and the second through the other stage's
    steps over its state, both with no error."""
    stage, other = (stage_of_every_layer("deepseek-v4-tiny", backend) for _ in range(2))
    with pytest.raises(SlotError, match="is not a slot this stage holds for a session"):
        stage.run(state_of(stage, other), 0, [FIRST[0]], None)
