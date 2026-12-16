"""The table ANS on a CUDA device at V4 Pro 0813's width (ACODEC-7): every mode gives back exactly the symbols it
coded, the auto mode's frame is the frame of the mode it took, a frame that outgrows its lanes travels raw, a receiver
with other tables refuses the stream, and a stage codec coding with it round-trips a coded frame through the frame
codec.

The symbols are what the transform gives a row its cut's fit describes: channel j's coefficient a Laplacian of the
variance the spectrum gives it, in units of the step times the spectrum's root mean, rounded with the dead zone, the
channels in the coding order. The spectrum decays as a fitted cut's does, and the stage codec's state is random at the
real shapes and dtypes, as ACODEC-1's is.
"""

import math
from pathlib import Path
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.frames.activation import EMBEDDING_FILE, Side, cut_file
from pluralis.engine.frames.activation_cuda import ActivationCodec, load_cut, load_embedding
from pluralis.engine.frames.codec import CodedTensor, FrameCodec
from pluralis.engine.frames.table_ans import (
    Mode,
    TableAns,
    TableAnsMismatchError,
    coding_order,
    spectrum_tables,
)
from pluralis.engine.plugins.deepseek_v4.config import PRO_0813_ID
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.engine.ports import ActivationCoder
from pluralis.testing.profiling.frame_hops import PageableCopies

CUDA: Final = torch.device("cuda", 0)
SPEC: Final = DeepSeekV4Plugin().spec(PRO_0813_ID)
D: Final = math.prod(SPEC.position_shape)
E_DIM: Final = SPEC.position_shape[1]
CUT: Final = 4
ROWS: Final = (1, 6, 32, 64, 128)
STEP: Final = 1.0
MODES: Final = (None, Mode.SHARED, Mode.OWN)


def spectrum() -> Tensor:
    """A decaying spectrum at V4 Pro 0813's width, as ACODEC-1's state holds."""
    return 2 * (0.5 * torch.exp(-torch.arange(D, dtype=torch.float64) / (D / 8))) ** 2


def symbols(rows: int, seed: int, spread: float = 1.0) -> Tensor:
    """`rows` rows of symbols (int16 [rows, D], coding order) the transform gives rows the fit describes, their
    coefficients `spread` times as wide."""
    generator = torch.Generator(device=CUDA).manual_seed(seed)
    values = spectrum()
    scale = values[coding_order(values)].sqrt() / (STEP * values.mean().sqrt())
    uniform = torch.rand((rows, D), generator=generator, device=CUDA) - 0.5
    magnitude = -torch.log1p(-2 * uniform.abs().clamp_max(0.4999999)) / math.sqrt(2)
    coded = torch.sign(uniform) * torch.floor(magnitude * scale.to(CUDA, torch.float32) * spread + 0.5)
    return coded.clamp(-32_768, 32_767).to(torch.int16)


@pytest.fixture(scope="module")
def coder() -> TableAns:
    return TableAns(spectrum_tables(spectrum(), STEP), D, CUDA)


@pytest.mark.assertion("ACODEC-7")
@pytest.mark.parametrize("mode", MODES, ids=["auto", "shared", "own"])
@pytest.mark.parametrize("rows", ROWS)
def test_every_mode_gives_back_exactly_the_symbols_it_coded(coder, rows, mode):
    """A kernel that drops a lane's last word, misplaces a lane, packs a frequency into the wrong field or reads the
    wrong class's table decodes another symbol somewhere, or misses its start, which the check refuses."""
    coded = symbols(rows, seed=rows)
    stream, taken = coder.encode(coded, mode)
    if mode is not None:
        assert taken is mode
    assert torch.equal(coder.decode(stream, rows, check=True), coded)


@pytest.mark.assertion("ACODEC-7")
@pytest.mark.parametrize("rows", ROWS)
def test_the_auto_mode_codes_the_frame_of_the_mode_it_took(coder, rows):
    """The auto frame is byte for byte the frame of the mode it chose, so it chose between the two frames' sizes and
    nothing else changed; a frame the shared tables fit keeps them at one row, where the own tables' block costs more
    than it saves, and a frame twice as narrow as the fit takes its own at 128 rows, where it saves more."""
    coded = symbols(rows, seed=10 + rows)
    auto, taken = coder.encode(coded)
    forced, _ = coder.encode(coded, taken)
    assert torch.equal(auto, forced)
    if rows == 1:
        assert taken is Mode.SHARED
    narrow = symbols(128, seed=20, spread=0.5)
    _, taken_narrow = coder.encode(narrow)
    assert taken_narrow is Mode.OWN


@pytest.mark.assertion("ACODEC-7")
def test_a_frame_whose_lanes_outgrow_their_slots_travels_raw(coder):
    """Symbols of +-32,767 throughout cost more words than a lane's slot holds; the frame then carries them raw and
    still comes back exact, where a coder that wrote the overflowing lanes anyway would corrupt memory or the rows."""
    signs = torch.where(torch.arange(6 * D, device=CUDA) % 2 == 0, 1, -1).view(6, D)
    coded = (signs * 32_767).to(torch.int16)
    stream, taken = coder.encode(coded)
    assert taken is Mode.RAW
    assert torch.equal(coder.decode(stream, 6, check=True), coded)


@pytest.mark.assertion("ACODEC-7")
def test_a_receiver_with_other_shared_tables_refuses_the_stream(coder):
    """A stream coded with the step-1.0 tables reaching a receiver at step 0.15 is refused by the tables' digest
    before any decode, where decoding it would give wrong rows without a word."""
    stream, _ = coder.encode(symbols(32, seed=3), Mode.SHARED)
    other = TableAns(spectrum_tables(spectrum(), 0.15), D, CUDA)
    with pytest.raises(TableAnsMismatchError, match="coded with shared tables"):
        other.decode(stream, 32)


def _orthogonal(n: int, generator: torch.Generator) -> Tensor:
    q, r = torch.linalg.qr(torch.randn(n, n, device=CUDA, generator=generator))
    return q * torch.sign(torch.diagonal(r)).unsqueeze(0)


@pytest.fixture(scope="module")
def state_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One cut's state and the embedding table at V4 Pro 0813's shapes, as ACODEC-1's fixture writes them."""
    folder = tmp_path_factory.mktemp("table-ans-state")
    generator = torch.Generator(device=CUDA).manual_seed(0)
    state = {
        "mu_h": 0.5 * torch.randn(D, device=CUDA, generator=generator),
        "mu_e": 0.1 * torch.randn(E_DIM, device=CUDA, generator=generator),
        "W": torch.randn(E_DIM, D, device=CUDA, generator=generator) / math.sqrt(E_DIM),
        "V": torch.kron(_orthogonal(7, generator), _orthogonal(D // 7, generator)),
        "lam": spectrum().to(CUDA, torch.float32),
    }
    torch.save({name: tensor.cpu() for name, tensor in state.items()}, folder / cut_file(CUT))
    table = torch.randn(SPEC.vocab_size, E_DIM, device=CUDA, generator=generator).to(torch.bfloat16)
    torch.save(table.cpu(), folder / EMBEDDING_FILE)
    return folder


def prompt_plan(positions: int) -> Plan:
    """A prefill frame of two prompts: one from position 0, whose first row travels exact, and one further on."""
    first = positions // 2
    rows = (
        PlanRow(
            session_id="s-1",
            session_epoch=1,
            start_position=0,
            position_count=first,
            tap_count=first,
            token_ids=tuple(range(first)),
        ),
        PlanRow(
            session_id="s-2",
            session_epoch=1,
            start_position=64,
            position_count=positions - first,
            tap_count=positions - first,
            token_ids=tuple(range(7, 7 + positions - first)),
        ),
    )
    return Plan(ring_epoch=1, fencing_token=1, plan_id=1, operation=Operation.PREFILL, rows=rows, released_sessions=())


@pytest.mark.assertion("ACODEC-7")
def test_a_table_coded_frame_round_trips_through_the_frame_codec(state_folder):
    """A stage codec under the table ANS, warmed as a stage warms it, sends a prompt's position 0 exact and every other
    row as the codec's own decode of the frame's gains and stream; a stream whose head the frame codec misread, or a
    basis the two sides permuted differently, fails it."""
    embedding = load_embedding(state_folder, CUDA)
    cut = load_cut(state_folder, CUT, CUDA, ActivationCoder.TABLE_ANS)
    steps = {(Side.ENCODE, Operation.PREFILL): STEP, (Side.DECODE, Operation.PREFILL): STEP}
    codec = ActivationCodec(
        CudaBackend(CUDA, graphs=True, graph_bound=64),
        embedding,
        receive=cut,
        send=cut,
        steps=steps,
        max_rows={Operation.PREFILL: max(ROWS)},
        coder=ActivationCoder.TABLE_ANS,
    )
    codec.warm()
    plan = prompt_plan(32)
    ids = torch.tensor([token for row in plan.rows for token in row.token_ids], device=CUDA)
    anchor = cut.mu_h + torch.mm(embedding[ids] - cut.mu_e, cut.w).float()
    noise = symbols(32, seed=7).float() * STEP * cut.root_mean
    hidden = (anchor + torch.mm(noise.to(torch.bfloat16), cut.v.t()).float()).to(torch.bfloat16)
    hidden = hidden.view(32, *SPEC.position_shape)
    frame_codec = FrameCodec(SPEC, head=False, copies=PageableCopies(), activation=codec)
    payload = frame_codec.encode_rows(hidden, None, plan)
    head = frame_codec.head(plan, payload, ())
    frame = bytearray(head.length)
    with memoryview(frame) as view:
        frame_codec.write(view, head, payload)
    taken = frame_codec.decode(bytes(frame), 0).take_rows().hidden
    assert taken is not None
    assert torch.equal(taken[0], hidden[0])
    coded = [index for index in range(32) if index != 0]
    stream, gain = payload["symbols"], payload["gain"]
    assert isinstance(stream, CodedTensor)
    assert isinstance(gain, Tensor)
    expected = codec.decode(gain, stream.stream, ids[coded].tolist(), Operation.PREFILL)
    assert torch.equal(taken[coded].reshape(len(coded), D), expected)
