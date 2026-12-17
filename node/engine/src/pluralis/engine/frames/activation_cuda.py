"""The activation codec on a CUDA device: each side's graphs and the symbols' entropy coder, nvCOMP's ANS or the table
ANS (`frames.table_ans`) as the plan's coder says, loaded from a stage's plan (`frames.activation.CodecPlan`,
`load_codec`). Only CUDA runs it, so the CPU lanes don't measure it, and the gpu lane holds it to the codec team's
transform (ACODEC-1, ACODEC-2) and the table ANS to an exact round trip (ACODEC-7).

Precedent: the codec team's transform code, `_tc_rows` and `_anchor` of their vLLM plugin, whose operations each side
runs in the same order and dtypes, so a row comes out as theirs does up to the products' kernels. A *cut* is the layer
whose output a frame carries. Per row the sender subtracts an *anchor* from the token's embedding row,
`mu_h + (E[t] - mu_e) W`, divides the residual by its *gain* (its norm over the root of the spectrum's sum, rounded to
bf16), projects it on the cut's basis `V` and rounds each coordinate half away from zero to an integer *symbol* in
units of the row's *step* times the root of the spectrum's mean. The receiver rebuilds the residual from the symbols
and the gain and adds the same anchor, from the token ids the plan carries. The symbols travel as int16, zigzag-mapped
(0, -1, 1, -2 to 0, 1, 2, 3) into a low and a high byte plane that nvCOMP's ANS codes (`AnsCoder`).

Each side's products and elementwise steps compile under torch.compile's max-autotune into one function, which runs as
a graph variant of the stage's backend (family `FAMILY`, keyed by side, operation and width), captured at load after
the stage's own, so the stage's graphs don't change and a stage with the codec off holds none. A frame's rows are
padded up to the next of `WIDTHS`, since each side reads `V` and `W` once a call whatever its rows. nvCOMP's coder runs
eagerly on the same stream, since its API allocates its output, with its configurations built per byte count at
warm-up; the one wait is the sender's, for the coded length that sizes the frame. Under the table ANS the graphs give
and take the int16 symbols themselves, in the coding order the cut's basis is permuted to at load, and its kernels
run on the same stream with the same one wait. Both sides run on the operation's stream
(`ExecutionBackendPort.priority`). Left out: the receiver's anchor off the critical path on a side stream.
"""

import importlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import torch
from torch import Tensor

from pluralis.contracts.plan import Operation
from pluralis.engine.frames import table_ans
from pluralis.engine.frames.activation import (
    EMBEDDING_FILE,
    FAMILY,
    PLANES,
    CodecFault,
    CodecPlan,
    CodecRefusedError,
    Side,
    cut_file,
    widths,
)
from pluralis.engine.ports import ActivationCoder, ExecutionBackendPort, GraphVariant

# units: bytes of uncoded input per ANS chunk, one state a lane under the latency policy: the configuration with the
# least encode, decode and transfer a hop in the codec's timing on both RTX PRO 6000 editions
ANS_CHUNK_BYTES: Final = 65_536
# why: their rounding offset, `dz`, which rounds half away from zero
_DEAD_ZONE: Final = 0.5
# why: their floors, which keep a zero residual's gain and a zero step finite
_GAIN_FLOOR: Final = 1e-12
_STEP_FLOOR: Final = 1e-6
# why: an int16 symbol; at step 0.1 a fitted cut's symbols reach 1,693, so the clamp never binds on its state
_SYMBOL_MIN: Final = -32_768
_SYMBOL_MAX: Final = 32_767
_BYTE: Final = 8
_LOW_BYTE: Final = 0xFF
_COMPILE_MODE: Final = "max-autotune-no-cudagraphs"
# why: a unit-variance Laplacian is -sign(u) log(1 - 2|u|) / sqrt(2) of u uniform on [-0.5, 0.5), kept off the log's
# pole at |u| = 0.5
_ROOT_TWO: Final = 2**0.5
_HALF_OPEN: Final = 0.4999999


@dataclass(frozen=True, slots=True, kw_only=True)
class CutState:
    """One cut's fitted state on the device: the hidden and embedding means `mu_h` (fp32 [d]) and `mu_e` (bf16 [e]),
    the anchor map `w` (bf16 [e, d]), the basis `v` (bf16 [d, d]), the roots of the spectrum's sum and mean, and the
    spectrum itself on the CPU (fp64 [d]), from which the table ANS builds its shared tables. For the table ANS the
    basis's columns are in the tables' coding order (`table_ans.coding_order`), so the symbols come out in it."""

    mu_h: Tensor
    mu_e: Tensor
    w: Tensor
    v: Tensor
    root_energy: Tensor
    root_mean: Tensor
    spectrum: Tensor | None = None


def load_cut(
    folder: Path, cut: int, device: torch.device, coder: ActivationCoder = ActivationCoder.NVCOMP
) -> CutState:
    """Cut `cut`'s state from `folder`, read without unpickling code, in the dtypes the codec team's plugin holds, its
    basis's columns in the coding order of `coder`'s tables where it has one."""
    state = torch.load(folder / cut_file(cut), map_location="cpu", mmap=True, weights_only=True)
    spectrum = state["lam"].to(device, torch.float32)
    on_host = state["lam"].to(torch.float64)
    basis = state["V"].to(device, torch.bfloat16)
    if coder is ActivationCoder.TABLE_ANS:
        basis = basis[:, table_ans.coding_order(on_host).to(device)]
    return CutState(
        mu_h=state["mu_h"].to(device, torch.float32),
        mu_e=state["mu_e"].to(device, torch.float32).to(torch.bfloat16),
        w=state["W"].to(device, torch.bfloat16).contiguous(),
        v=basis.contiguous(),
        root_energy=spectrum.sum().sqrt(),
        root_mean=spectrum.mean().sqrt(),
        spectrum=on_host,
    )


def load_embedding(folder: Path, device: torch.device) -> Tensor:
    """The embedding table every cut's anchor reads, bf16 [vocabulary, e]."""
    table = torch.load(folder / EMBEDDING_FILE, map_location="cpu", mmap=True, weights_only=True)
    return table.to(device, torch.bfloat16).contiguous()


def anchor_rows(ids: Tensor, embedding: Tensor, cut: CutState) -> Tensor:
    """Each row's anchor, `mu_h + (E[t] - mu_e) W`, fp32 [rows, d], the product in bf16 as theirs."""
    return cut.mu_h + torch.mm(embedding[ids] - cut.mu_e, cut.w).float()


def _signed_symbols(x: Tensor, ids: Tensor, embedding: Tensor, cut: CutState, delta: Tensor) -> tuple[Tensor, Tensor]:
    """The rows' gains (bf16 [rows]) and integer symbols (int32 [rows, d], within int16), the transform both coders'
    graphs share."""
    residual = x.float() - anchor_rows(ids, embedding, cut)
    gain = torch.linalg.vector_norm(residual, dim=1, keepdim=True) / cut.root_energy
    gain = gain.to(torch.bfloat16).float().clamp_min(_GAIN_FLOOR)
    coefficients = torch.mm((residual / gain).to(torch.bfloat16), cut.v).float()
    symbols = torch.sign(coefficients) * torch.floor(coefficients.abs() / delta + _DEAD_ZONE)
    return gain.squeeze(1).to(torch.bfloat16), symbols.clamp(_SYMBOL_MIN, _SYMBOL_MAX).to(torch.int32)


def _rebuilt_rows(
    symbols: Tensor, gain: Tensor, ids: Tensor, embedding: Tensor, cut: CutState, delta: Tensor
) -> Tensor:
    """The rows (bf16 [rows, d]) that symbols (fp32 [rows, d]) and gains stand for, the anchor of tokens `ids` added
    back."""
    residual = torch.mm((symbols * delta).to(torch.bfloat16), cut.v.t()).float() * gain.float().unsqueeze(1)
    return (anchor_rows(ids, embedding, cut) + residual).to(torch.bfloat16)


def encode_rows(x: Tensor, ids: Tensor, embedding: Tensor, cut: CutState, delta: Tensor) -> tuple[Tensor, Tensor]:
    """The rows `x` (bf16 [rows, d]) of tokens `ids` as their gains (bf16 [rows]) and their symbols' zigzag byte planes
    (uint8 [2, rows, d], the low byte first), at quantiser step `delta` (fp32, the step times the spectrum's root)."""
    gain, signed = _signed_symbols(x, ids, embedding, cut, delta)
    zigzag = (signed << 1) ^ (signed >> 31)
    planes = torch.stack((zigzag & _LOW_BYTE, zigzag >> _BYTE)).to(torch.uint8)
    return gain, planes


def decode_rows(planes: Tensor, gain: Tensor, ids: Tensor, embedding: Tensor, cut: CutState, delta: Tensor) -> Tensor:
    """The rows (bf16 [rows, d]) that `encode_rows`'s byte planes and gains stand for, the anchor of tokens `ids`
    added back."""
    zigzag = planes[0].to(torch.int32) | (planes[1].to(torch.int32) << _BYTE)
    symbols = ((zigzag >> 1) ^ -(zigzag & 1)).float()
    return _rebuilt_rows(symbols, gain, ids, embedding, cut, delta)


def encode_symbols(x: Tensor, ids: Tensor, embedding: Tensor, cut: CutState, delta: Tensor) -> tuple[Tensor, Tensor]:
    """The rows `x` (bf16 [rows, d]) of tokens `ids` as their gains (bf16 [rows]) and their symbols (int16 [rows, d],
    in the basis's column order), as the table ANS codes them."""
    gain, signed = _signed_symbols(x, ids, embedding, cut, delta)
    return gain, signed.to(torch.int16)


def decode_symbols(
    symbols: Tensor, gain: Tensor, ids: Tensor, embedding: Tensor, cut: CutState, delta: Tensor
) -> Tensor:
    """The rows (bf16 [rows, d]) that `encode_symbols`'s symbols and gains stand for."""
    return _rebuilt_rows(symbols.float(), gain, ids, embedding, cut, delta)


class AnsCoder:
    """nvCOMP's ANS over bytes on one CUDA stream: byte symbols, `ANS_CHUNK_BYTES` chunks, the latency policy and one
    state a lane. A compression configuration needs only the input's size; a decompression configuration is parsed
    from a coded buffer, which waits on the stream, so `prepare` builds both per byte count before any frame. Arrays
    reach torch through the CUDA array interface, since `torch.from_dlpack` on nvCOMP 6's Array frees it twice."""

    def __init__(self, stream: torch.cuda.Stream) -> None:
        self._nvcomp: Any = importlib.import_module("nvidia.nvcomp")
        self._codec: Any = self._nvcomp.Codec(
            algorithm="ANS",
            cuda_stream=stream.cuda_stream,
            uncomp_chunk_size=ANS_CHUNK_BYTES,
            data_type="|u1",
            execution_policy=self._nvcomp.ExecutionPolicy.LATENCY,
            states_per_lane=1,
        )
        self._compress: dict[int, Any] = {}
        self._decompress: dict[int, Any] = {}

    def prepare(self, size: int, device: torch.device) -> None:
        """Build both configurations for an input of `size` bytes, waiting on the stream once."""
        if size not in self._decompress:
            coded = self.encode(torch.zeros(size, dtype=torch.uint8, device=device))
            self._decompress[size] = self._codec.decompression_config(self._nvcomp.as_array(coded))

    def encode(self, data: Tensor) -> Tensor:
        """`data`'s bytes (uint8, contiguous, on the device) as ANS's stream, uint8 [the stream's length]; reading the
        length waits for the stream's work so far."""
        size = data.numel()
        config = self._compress.get(size)
        if config is None:
            config = self._compress[size] = self._codec.compression_config(size)
        coded = self._codec.encode(self._nvcomp.as_array(data), compression_config=config)
        return torch.as_tensor(coded, device=data.device).reshape(-1).view(torch.uint8)

    def decode(self, coded: Tensor, size: int) -> Tensor:
        """The `size` bytes (uint8 [size]) that the stream `coded` holds, by the configuration built for that size."""
        if size not in self._decompress:
            self._decompress[size] = self._codec.decompression_config(self._nvcomp.as_array(coded))
        decoded = self._codec.decode(self._nvcomp.as_array(coded), decompression_config=self._decompress[size])
        return torch.as_tensor(decoded, device=coded.device).reshape(-1).view(torch.uint8)


@dataclass(slots=True, kw_only=True)
class _Graph:
    """The static buffers of one side at one operation and width, and its variant, the same object at every call. The
    symbols are nvCOMP's byte planes (uint8 [2, width, d]) or the table ANS's int16 [width, d]."""

    variant: GraphVariant
    rows: Tensor
    ids: Tensor
    gain: Tensor
    symbols: Tensor
    run: Any = field(default=None)


class ActivationCodec:
    """The codec of one stage: the cut it decodes at (the layer before its first) and the cut it encodes at (its last
    layer), each None where the stage takes or sends no hidden rows, each side's step at each operation it codes, the
    most rows a frame of that operation holds, which sets its graphs' widths, and the entropy coder of the symbols,
    nvCOMP's ANS or the table ANS, whose shared tables each side builds from its cut's spectrum at each step. Both
    sides run on the device of `backend`, through its graphs and its streams."""

    def __init__(
        self,
        backend: ExecutionBackendPort,
        embedding: Tensor,
        *,
        receive: CutState | None,
        send: CutState | None,
        steps: Mapping[tuple[Side, Operation], float],
        max_rows: Mapping[Operation, int],
        coder: ActivationCoder = ActivationCoder.NVCOMP,
    ) -> None:
        self._backend = backend
        self._device = embedding.device
        self._embedding = embedding
        self._cuts = {Side.DECODE: receive, Side.ENCODE: send}
        self._deltas = {
            (side, operation): torch.tensor(step, dtype=torch.float32, device=self._device).clamp_min(_STEP_FLOOR)
            * self._cut(side).root_mean
            for (side, operation), step in steps.items()
        }
        self.operations = frozenset(operation for _, operation in steps)
        self._max_rows = dict(max_rows)
        self._widths = {operation: widths(rows) for operation, rows in max_rows.items()}
        self._d = self._cut_width()
        self.coder = coder
        tabled = coder is ActivationCoder.TABLE_ANS
        self._compiled = {
            Side.ENCODE: torch.compile(
                encode_symbols if tabled else encode_rows, mode=_COMPILE_MODE, dynamic=False, fullgraph=True
            ),
            Side.DECODE: torch.compile(
                decode_symbols if tabled else decode_rows, mode=_COMPILE_MODE, dynamic=False, fullgraph=True
            ),
        }
        self._graphs: dict[tuple[Side, Operation, int], _Graph] = {}
        self._coders: dict[int, AnsCoder] = {}
        self._tables: dict[tuple[Side, Operation], table_ans.TableAns] = {}
        if tabled:
            for (side, operation), step in steps.items():
                spectrum = self._cut(side).spectrum
                if spectrum is None:
                    detail = f"the table ANS builds its tables from the {side.value} cut's spectrum, which isn't held"
                    raise ValueError(detail)
                tables = table_ans.spectrum_tables(spectrum, step)
                self._tables[side, operation] = table_ans.TableAns(tables, self._d, self._device)

    def codes(self, side: Side, operation: Operation) -> bool:
        """Whether `side` codes frames of `operation`."""
        return (side, operation) in self._deltas

    def encode(self, rows: Tensor, token_ids: Sequence[int], operation: Operation) -> tuple[Tensor, Tensor]:
        """`rows` (bf16 [n, *position_shape], n >= 1) of tokens `token_ids` as their gains (bf16 [n]) and the coder's
        stream of their symbols (uint8 [stream length]), each in memory of its own; it returns once the stream is
        written, since its length sizes the frame."""
        n = rows.shape[0]
        tabled = self.coder is ActivationCoder.TABLE_ANS
        with self._backend.priority(operation):
            ids = torch.as_tensor(token_ids, dtype=torch.int64).to(self._device)
            gains: list[Tensor] = []
            symbols: list[Tensor] = []
            block = self._widths[operation][-1]
            for start in range(0, n, block):
                count = min(block, n - start)
                graph = self._graph(Side.ENCODE, operation, count)
                graph.rows[:count].copy_(rows[start : start + count].reshape(count, -1))
                graph.ids[:count].copy_(ids[start : start + count])
                self._backend.forward(graph.variant, graph.run)
                gains.append(graph.gain[:count].clone())
                symbols.append(graph.symbols[:count] if tabled else graph.symbols[:, :count])
            if tabled:
                coded, _ = self._tables[Side.ENCODE, operation].encode(torch.cat(symbols))
            else:
                coded = self._nvcomp().encode(torch.cat(symbols, dim=1).reshape(-1))
        return torch.cat(gains), coded

    def decode(
        self, gain: Tensor, coded: Tensor, token_ids: Sequence[int], operation: Operation, head: bytes | None = None
    ) -> Tensor:
        """The rows (bf16 [n, d]) that `encode` gave `gain` (bf16 [n]) and `coded` for, of tokens `token_ids`, the
        decoded size taken from the plan's n, never the stream, in memory of their own. `head` is the stream's first
        bytes as received, from which the table ANS reads its mode and checks the sender's tables without waiting on
        the device; None reads them from the device."""
        n = gain.shape[0]
        tabled = self.coder is ActivationCoder.TABLE_ANS
        with self._backend.priority(operation):
            ids = torch.as_tensor(token_ids, dtype=torch.int64).to(self._device)
            if tabled:
                symbols = self._tables[Side.DECODE, operation].decode(coded, n, head)
            else:
                symbols = self._nvcomp().decode(coded, PLANES * n * self._d).view(PLANES, n, self._d)
            out = torch.empty((n, self._d), dtype=torch.bfloat16, device=self._device)
            block = self._widths[operation][-1]
            for start in range(0, n, block):
                count = min(block, n - start)
                graph = self._graph(Side.DECODE, operation, count)
                if tabled:
                    graph.symbols[:count].copy_(symbols[start : start + count])
                else:
                    graph.symbols[:, :count].copy_(symbols[:, start : start + count])
                graph.gain[:count].copy_(gain[start : start + count])
                graph.ids[:count].copy_(ids[start : start + count])
                self._backend.forward(graph.variant, graph.run)
                out[start : start + count].copy_(graph.rows[:count])
        return out

    def warm(self) -> float:
        """Capture every graph this stage can meet and ready the coder, on each operation's stream: nvCOMP's
        configurations for every frame of up to the operation's most rows, or the table ANS's extension, built, and
        each side's tables round-tripped once at one row and at the most rows in each mode; the seconds it took."""
        started = time.monotonic()
        for operation in sorted(self.operations):
            with self._backend.priority(operation):
                if self.coder is ActivationCoder.TABLE_ANS:
                    self._check_tables(operation)
                else:
                    coder = self._nvcomp()
                    for rows in range(1, self._max_rows[operation] + 1):
                        coder.prepare(PLANES * rows * self._d, self._device)
            for side in Side:
                if not self.codes(side, operation):
                    continue
                for width in self._widths[operation]:
                    with self._backend.priority(operation):
                        graph = self._graph(side, operation, width)
                        self._backend.forward(graph.variant, graph.run)
        torch.cuda.synchronize(self._device)
        return time.monotonic() - started

    def _cut(self, side: Side) -> CutState:
        cut = self._cuts[side]
        if cut is None:
            detail = f"this stage has no cut to {side.value} at"
            raise ValueError(detail)
        return cut

    def _cut_width(self) -> int:
        cut = self._cuts[Side.ENCODE] or self._cuts[Side.DECODE]
        if cut is None:
            detail = "a stage's codec needs a cut to encode or decode at"
            raise ValueError(detail)
        return cut.v.shape[0]

    def _nvcomp(self) -> AnsCoder:
        """nvCOMP's coder of the calling thread's current stream, made at its first use."""
        stream = torch.cuda.current_stream(self._device)
        coder = self._coders.get(stream.cuda_stream)
        if coder is None:
            coder = self._coders[stream.cuda_stream] = AnsCoder(stream)
        return coder

    def _check_tables(self, operation: Operation) -> None:
        """Round-trip a frame through each side's table ANS at `operation`, at one row and at the operation's most
        rows, in each mode, refusing the codec when one comes back changed: the frame's symbols spread as a Laplacian
        of the cut's spectrum at the side's step would, with a raw-sized symbol in its last row, so every path the
        kernels take runs once before a frame does."""
        generator = torch.Generator(device=self._device).manual_seed(0)
        for side in Side:
            coder = self._tables.get((side, operation))
            if coder is None:
                continue
            spectrum = self._cut(side).spectrum
            if spectrum is None:
                continue
            # why: a coefficient of channel j has variance spectrum[j], in units of the step's delta here
            order = table_ans.coding_order(spectrum).to(self._device)
            spread = spectrum.to(self._device, torch.float32).clamp_min(0).sqrt()[order]
            spread = spread / self._deltas[side, operation]
            for rows in sorted({1, self._max_rows[operation]}):
                uniform = torch.rand((rows, self._d), generator=generator, device=self._device) - 0.5
                magnitude = -torch.log1p(-2 * uniform.abs().clamp_max(_HALF_OPEN)) / _ROOT_TWO
                values = torch.sign(uniform) * torch.floor(magnitude * spread + _DEAD_ZONE)
                symbols = values.clamp(_SYMBOL_MIN, _SYMBOL_MAX).to(torch.int16)
                symbols[-1, -1] = _SYMBOL_MAX
                for mode in table_ans.Mode:
                    if mode is table_ans.Mode.RAW:
                        continue
                    stream, _ = coder.encode(symbols, mode)
                    back = coder.decode(stream, rows, check=True)
                    if not torch.equal(back, symbols):
                        detail = f"the table ANS at the {side.value} cut changed a {rows}-row frame, mode {mode.name}"
                        raise RuntimeError(detail)

    def _graph(self, side: Side, operation: Operation, rows: int) -> _Graph:
        """The graph of `side` at `operation` for a block of `rows`, at the narrowest of its widths that holds them."""
        width = next(width for width in self._widths[operation] if width >= rows)
        key = (side, operation, width)
        graph = self._graphs.get(key)
        if graph is None:
            graph = self._graphs[key] = self._new_graph(side, operation, width)
        return graph

    def _new_graph(self, side: Side, operation: Operation, width: int) -> _Graph:
        device, d = self._device, self._d
        tabled = self.coder is ActivationCoder.TABLE_ANS
        graph = _Graph(
            variant=GraphVariant(family=FAMILY, key=(side.value, operation.value, width)),
            rows=torch.zeros((width, d), dtype=torch.bfloat16, device=device),
            ids=torch.zeros(width, dtype=torch.int64, device=device),
            gain=torch.zeros(width, dtype=torch.bfloat16, device=device),
            symbols=torch.zeros((width, d), dtype=torch.int16, device=device)
            if tabled
            else torch.zeros((PLANES, width, d), dtype=torch.uint8, device=device),
        )
        cut, delta, compiled = self._cut(side), self._deltas[side, operation], self._compiled[side]
        embedding = self._embedding

        if side is Side.ENCODE:

            def run() -> None:
                gain, symbols = compiled(graph.rows, graph.ids, embedding, cut, delta)
                graph.gain.copy_(gain)
                graph.symbols.copy_(symbols)

        else:

            def run() -> None:
                graph.rows.copy_(compiled(graph.symbols, graph.gain, graph.ids, embedding, cut, delta))

        graph.run = run
        return graph


def state_bytes(folder: Path, names: Sequence[str]) -> int:
    """The bytes the state files `names` hold on disk, which their tensors take on the device in bf16, the means
    aside."""
    return sum((folder / name).stat().st_size for name in names)


def load_codec(
    plan: CodecPlan, backend: ExecutionBackendPort, stage_tensor: Callable[[str], Tensor]
) -> ActivationCodec:
    """`plan`'s codec on `backend`'s device, its graphs captured and its coder's configurations built, its embedding
    table the stage's own tensor through `stage_tensor` where the plan names one, refused in one line when the state
    doesn't fit in the device's free memory."""
    device = backend.device_group()[0]
    needed = state_bytes(plan.folder, plan.files())
    free = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else needed
    if needed > free:
        detail = f"the codec's state takes {needed / 2**30:.2f} GiB and the GPU has {free / 2**30:.2f} GiB free"
        raise CodecRefusedError(CodecFault.MEMORY_SHORT, detail)
    codec = ActivationCodec(
        backend,
        load_embedding(plan.folder, device) if plan.embedding is None else stage_tensor(plan.embedding),
        receive=None if plan.receive is None else load_cut(plan.folder, plan.receive, device, plan.coder),
        send=None if plan.send is None else load_cut(plan.folder, plan.send, device, plan.coder),
        steps=plan.steps,
        max_rows=plan.max_rows,
        coder=plan.coder,
    )
    codec.warm()
    return codec
