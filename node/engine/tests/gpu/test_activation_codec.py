"""The activation codec at V4 Pro 0813's shapes on synthetic state (KERNEL-1, MARGIN-1, REPEAT, DRAFTS-1 and a coded
frame's round trip in the gpu lane).

The oracle is the codec team's transform code (`_tc_rows` and `_anchor` of their vLLM plugin) computed in float64 from
the same state, and their own bf16 path, written here from their source, is the reference whose distance to the oracle
sets each bar: our symbols are off by at most 1 and in at most 4 times the share of theirs, our gains within one bf16
ulp, and each row's reconstruction from our symbols within 4 times theirs from the same symbols, both floored at 4 fp32
ulps of the row's largest value. The state is random at the real shapes and dtypes, its basis dense and orthogonal and
its spectrum decaying, and each frame is an anchor plus Laplacian coefficients on that basis, so the symbols spread as
a fitted cut's do. Each side's time at 6 and 32 rows goes on record in the lane's summary.
"""

import math
from pathlib import Path
from typing import Final

import pytest
import torch
from torch import Tensor

from pluralis.contracts.plan import Operation, Plan, PlanRow
from pluralis.engine.backends.cuda import CudaBackend
from pluralis.engine.frames.activation import EMBEDDING_FILE, PLANES, Side, cut_file
from pluralis.engine.frames.activation_cuda import ActivationCodec, AnsCoder, CutState, load_cut, load_embedding
from pluralis.engine.frames.codec import CodedTensor, FrameCodec
from pluralis.engine.plugins.deepseek_v4.config import PRO_0813_ID
from pluralis.engine.plugins.deepseek_v4.plugin import DeepSeekV4Plugin
from pluralis.testing.profiling.frame_hops import PageableCopies

CUDA: Final = torch.device("cuda", 0)
SPEC: Final = DeepSeekV4Plugin().spec(PRO_0813_ID)
D: Final = math.prod(SPEC.position_shape)
E_DIM: Final = SPEC.position_shape[1]
CUT: Final = 4
WIDTHS: Final = (1, 4, 6, 32, 64, 128)
# why: every step in the plugin's table, the prompt rows' and the generated rows'
STEPS: Final = (1.0, 0.3, 0.2, 0.15, 0.1)
BAR: Final = 4
FP32_ULPS: Final = 4
TIMED_RUNS: Final = 200
WARM_RUNS: Final = 20


def _orthogonal(n: int, generator: torch.Generator) -> Tensor:
    q, r = torch.linalg.qr(torch.randn(n, n, device=CUDA, generator=generator))
    return q * torch.sign(torch.diagonal(r)).unsqueeze(0)


@pytest.fixture(scope="module")
def state_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One cut's state and the embedding table at V4 Pro 0813's shapes, written as the codec team's fit writes them."""
    folder = tmp_path_factory.mktemp("codec-state")
    generator = torch.Generator(device=CUDA).manual_seed(0)
    scales = 0.5 * torch.exp(-torch.arange(D, device=CUDA) / (D / 8))
    basis = torch.kron(_orthogonal(7, generator), _orthogonal(D // 7, generator))
    state = {
        "mu_h": 0.5 * torch.randn(D, device=CUDA, generator=generator),
        "mu_e": 0.1 * torch.randn(E_DIM, device=CUDA, generator=generator),
        "W": torch.randn(E_DIM, D, device=CUDA, generator=generator) / math.sqrt(E_DIM),
        "V": basis,
        "lam": 2 * scales * scales,
    }
    torch.save({name: tensor.cpu() for name, tensor in state.items()}, folder / cut_file(CUT))
    table = torch.randn(SPEC.vocab_size, E_DIM, device=CUDA, generator=generator).to(torch.bfloat16)
    torch.save(table.cpu(), folder / EMBEDDING_FILE)
    return folder


@pytest.fixture(scope="module")
def state(state_folder: Path) -> tuple[Tensor, CutState]:
    return load_embedding(state_folder, CUDA), load_cut(state_folder, CUT, CUDA)


@pytest.fixture(scope="module")
def backend() -> CudaBackend:
    return CudaBackend(CUDA, graphs=True, graph_bound=64)


def codec_at(backend: CudaBackend, state: tuple[Tensor, CutState], step: float) -> ActivationCodec:
    """A body stage's codec at one cut on both sides, coding prefill frames at `step`."""
    embedding, cut = state
    steps = {(Side.ENCODE, Operation.PREFILL): step, (Side.DECODE, Operation.PREFILL): step}
    return ActivationCodec(
        backend, embedding, receive=cut, send=cut, steps=steps, max_rows={Operation.PREFILL: max(WIDTHS)}
    )


@pytest.fixture(scope="module")
def codecs(backend: CudaBackend, state: tuple[Tensor, CutState]) -> dict[float, ActivationCodec]:
    return {step: codec_at(backend, state, step) for step in STEPS}


def spectrum(cut: CutState) -> Tensor:
    """The fixture's spectrum, which `CutState` keeps only as its roots."""
    del cut
    return 2 * (0.5 * torch.exp(-torch.arange(D, device=CUDA) / (D / 8))) ** 2


def frames(state: tuple[Tensor, CutState], rows: int, seed: int) -> tuple[Tensor, Tensor]:
    """`rows` bf16 rows [rows, 4, 7168] and their token ids, each an anchor plus Laplacian coefficients on V."""
    embedding, cut = state
    generator = torch.Generator(device=CUDA).manual_seed(seed)
    ids = torch.randint(0, embedding.shape[0], (rows,), device=CUDA, generator=generator)
    scales = (spectrum(cut) / 2).sqrt()
    uniform = torch.rand(rows, D, device=CUDA, generator=generator) - 0.5
    laplace = -torch.sign(uniform) * torch.log1p(-2 * uniform.abs()) * scales
    anchor = cut.mu_h + torch.mm(embedding[ids] - cut.mu_e, cut.w).float()
    hidden = anchor + torch.mm(laplace.to(torch.bfloat16), cut.v.t()).float()
    return hidden.to(torch.bfloat16).view(rows, *SPEC.position_shape), ids


def oracle(state: tuple[Tensor, CutState], hidden: Tensor, ids: Tensor, step: float) -> dict[str, Tensor]:
    """`_tc_rows` with its anchor in float64: the gains, the symbols, and the anchor and basis to rebuild from."""
    embedding, cut = state
    v = cut.v.double()
    anchor = cut.mu_h.double() + (embedding[ids].double() - cut.mu_e.double()) @ cut.w.double()
    residual = hidden.reshape(len(ids), D).double() - anchor
    lam_root_sum, lam_root_mean = cut.root_energy.double(), cut.root_mean.double()
    gain = (residual.norm(dim=1, keepdim=True) / lam_root_sum).clamp_min(1e-12)
    delta = max(step, 1e-6) * lam_root_mean
    coefficients = (residual / gain) @ v
    symbols = torch.sign(coefficients) * torch.floor(coefficients.abs() / delta + 0.5)
    return {"gain": gain.squeeze(1), "symbols": symbols, "anchor": anchor, "v": v, "delta": delta}


def theirs(state: tuple[Tensor, CutState], hidden: Tensor, ids: Tensor, step: float) -> tuple[Tensor, Tensor]:
    """Their bf16 path's gains and symbols, as `static.py:290-299` and `__init__.py:314-319` write it."""
    embedding, cut = state
    a = cut.mu_h + ((embedding[ids].to(torch.bfloat16) - cut.mu_e.to(torch.bfloat16)) @ cut.w).float()
    r = hidden.reshape(len(ids), D).float() - a
    g = (r.norm(dim=1, keepdim=True) / cut.root_energy).to(torch.bfloat16).float().clamp_min(1e-12)
    cvec = ((r / g).to(torch.bfloat16) @ cut.v).float()
    delta = torch.tensor(step, device=CUDA).clamp_min(1e-6) * cut.root_mean
    q = torch.sign(cvec) * torch.floor(cvec.abs() / delta + 0.5)
    return g.squeeze(1), q


def their_rebuild(state: tuple[Tensor, CutState], symbols: Tensor, gain: Tensor, ids: Tensor, step: float) -> Tensor:
    embedding, cut = state
    a = cut.mu_h + ((embedding[ids].to(torch.bfloat16) - cut.mu_e.to(torch.bfloat16)) @ cut.w).float()
    delta = torch.tensor(step, device=CUDA).clamp_min(1e-6) * cut.root_mean
    rec = ((symbols * delta).to(torch.bfloat16) @ cut.v.t()).float() * gain.float().unsqueeze(1)
    return (a + rec).to(torch.bfloat16)


def symbols_of(coded: Tensor, rows: int) -> Tensor:
    """The signed symbols an ANS stream of zigzag byte planes holds."""
    planes = AnsCoder(torch.cuda.current_stream(CUDA)).decode(coded, PLANES * rows * D).view(PLANES, rows, D)
    zigzag = planes[0].int() | (planes[1].int() << 8)
    return ((zigzag >> 1) ^ -(zigzag & 1)).float()


@pytest.mark.assertion("ACODEC-1")
@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("rows", WIDTHS)
def test_each_side_is_within_the_kernel_bars_of_the_float64_oracle(state, codecs, rows, step):
    """Each side against the oracle (KERNEL-1, MARGIN-1). A product in a narrower dtype than theirs, a rounding
    offset or sign rule of our own, a gain rounded elsewhere, a padded row leaking into a real one, or an anchor built
    from the wrong token moves a symbol by more than 1, too many symbols, a gain or the rebuilt rows past the bars."""
    hidden, ids = frames(state, rows, seed=rows)
    codec = codecs[step]
    gain, coded = codec.encode(hidden, ids.tolist(), Operation.PREFILL)
    exact = oracle(state, hidden, ids, step)
    ours = symbols_of(coded, rows)
    _, their_symbols = theirs(state, hidden, ids, step)
    off = (ours - exact["symbols"]).abs()
    their_share = (their_symbols != exact["symbols"]).double().mean().item()
    assert off.max().item() <= 1
    assert (off > 0).double().mean().item() <= BAR * max(their_share, 1 / off.numel())
    ulp = torch.exp2(torch.floor(torch.log2(exact["gain"])) - 7)
    assert ((gain.double() - exact["gain"]).abs() <= ulp).all()
    rebuilt = codec.decode(gain, coded, ids.tolist(), Operation.PREFILL).double()
    rebuild64 = exact["anchor"] + ((ours.double() * exact["delta"]) @ exact["v"].t()) * gain.double().unsqueeze(1)
    reference = their_rebuild(state, ours, gain, ids, step).double()
    floor = FP32_ULPS * torch.finfo(torch.float32).eps * rebuild64.abs().amax(dim=1)
    our_error = (rebuilt - rebuild64).abs().amax(dim=1)
    their_error = (reference - rebuild64).abs().amax(dim=1)
    assert (our_error <= BAR * torch.maximum(their_error, floor)).all()


@pytest.mark.assertion("ACODEC-1")
@pytest.mark.parametrize("rows", WIDTHS)
def test_the_same_rows_code_to_the_same_bits_and_a_later_row_never_moves_an_earlier_one(state, codecs, rows):
    """REPEAT and DRAFTS-1 for the codec: a nondeterministic reduction, a graph replaying stale buffers, or a
    product that mixes rows gives other gains or symbols the second time or moves an earlier row's. The stream is held
    by its length and what it decodes to, not its bytes: nvCOMP's ANS leaves the alignment padding between its chunks
    undefined, so those bytes differ between two encodes of the same input, even into zeroed memory, and its decoder
    never reads them."""
    codec = codecs[STEPS[0]]
    hidden, ids = frames(state, rows, seed=100 + rows)
    first = codec.encode(hidden, ids.tolist(), Operation.PREFILL)
    again = codec.encode(hidden, ids.tolist(), Operation.PREFILL)
    assert torch.equal(first[0], again[0])
    assert first[1].numel() == again[1].numel()
    assert torch.equal(symbols_of(first[1], rows), symbols_of(again[1], rows))
    if rows > 1:
        changed, _ = frames(state, rows, seed=200 + rows)
        kept = rows // 2
        mixed = torch.cat((hidden[:kept], changed[kept:]))
        gain, coded = codec.encode(mixed, ids.tolist(), Operation.PREFILL)
        assert torch.equal(gain[:kept], first[0][:kept])
        assert torch.equal(symbols_of(coded, rows)[:kept], symbols_of(first[1], rows)[:kept])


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


@pytest.mark.assertion("ACODEC-2")
def test_a_coded_frame_round_trips_through_the_frame_codec(state, codecs):
    """A prompt's position 0 travels exact and every other row decodes to the codec's own decode of the frame's gains
    and stream. A layout that misplaces the exact row, the gains or the stream, or a stream cut short, fails it."""
    codec = codecs[STEPS[0]]
    plan = prompt_plan(32)
    ids = torch.tensor([token for row in plan.rows for token in row.token_ids], device=CUDA)
    hidden, _ = frames(state, 32, seed=7)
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
    symbols, gain = payload["symbols"], payload["gain"]
    assert isinstance(symbols, CodedTensor)
    assert isinstance(gain, Tensor)
    expected = codec.decode(gain, symbols.stream, ids[coded].tolist(), Operation.PREFILL)
    assert torch.equal(taken[coded].reshape(len(coded), D), expected)


def timed_ms(fn) -> list[float]:
    times = []
    for index in range(WARM_RUNS + TIMED_RUNS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(CUDA)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize(CUDA)
        if index >= WARM_RUNS:
            times.append(start.elapsed_time(end))
    return sorted(times)


@pytest.mark.assertion("ACODEC-1")
@pytest.mark.parametrize("rows", [6, 32])
def test_each_sides_time_goes_on_record(state, codecs, rows, lane_summary):
    """Each side's time at 6 and 32 rows, recorded and not gated; a side that raises at a served width fails it."""
    codec = codecs[STEPS[0]]
    hidden, ids = frames(state, rows, seed=300 + rows)
    token_ids = ids.tolist()
    gain, coded = codec.encode(hidden, token_ids, Operation.PREFILL)
    encode = timed_ms(lambda: codec.encode(hidden, token_ids, Operation.PREFILL))
    decode = timed_ms(lambda: codec.decode(gain, coded, token_ids, Operation.PREFILL))
    for side, times in ((Side.ENCODE, encode), (Side.DECODE, decode)):
        mean = sum(times) / len(times)
        lane_summary.append(
            f"activation codec {side.value} at {rows} rows: mean {mean:.3f} ms, p50 {times[len(times) // 2]:.3f} ms, "
            f"{coded.numel()} coded bytes of {rows * D * 2} raw"
        )
