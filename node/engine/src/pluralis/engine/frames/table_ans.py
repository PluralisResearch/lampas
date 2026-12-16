"""The table ANS of a coded frame's symbols on a CUDA device (`table_ans.cu`), the entropy coder a model's codec takes
when its `CodecCuts.coder` says so: range ANS over the int16 symbols with one frequency table per class of channels.

A cut's channels are put in *coding order* once, V's columns sorted by the cut's spectrum (`coding_order`), and cut
into `CLASSES` classes of equal count, so a class holds channels of like spread. Each side of a hop builds the cut's
*shared tables* at the operation's step from the same state file (`spectrum_tables`): each channel's symbols taken as a
Laplacian of the variance its spectrum entry gives, rounded with the transform's dead zone, pooled by class and
quantised to `PREC` bits; their digest travels in every frame, and a receiver whose own differ refuses it. Per frame
the encoder also counts the frame's own symbols by class and builds a table per class from them, and codes the frame
with whichever of the two codes it smaller, its own tables' block (`BLOCK_WORDS`) charged to them; a frame some lane of
which outgrows its slot travels raw. The frame says which (`Mode`) in its first words, which the receiver reads on the
host from the received bytes before any copy to the device (`TableAns.mode_of`).

Precedent: the codec research's fixed-table coder and its per-frame tables (research/fixed-table-ans), whose kernels
`table_ans.cu` holds, round-tripped exactly on every frame of 1 to 16,384 rows in each mode on an RTX PRO 6000; on
stand-in rows its own tables coded within 1% of the shared ones' size where the rows matched the shared tables' model
and 2 to 9% smaller where their spread differed, and the auto mode kept the shared tables for frames of 1 and 6 rows.
The extension compiles with torch's `load_inline` at the codec's warm-up, which needs nvcc and ninja on the process's
`PATH`, as the engine's other extensions do, and torch loads it from a build folder no other local user can write.
"""

import functools
import hashlib
import struct
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from types import ModuleType
from typing import Final, cast

import torch
from torch import Tensor
from torch.utils import cpp_extension

from pluralis.engine.kernels.routed_experts_checks import build_folder, check_build_folder

# why: a symbol in [-K, K] is coded as itself; a larger one as ESC, then its size from the escape table
K: Final = 15
SYMBOLS: Final = 2 * K + 2
ESC: Final = 2 * K + 1
CLASSES: Final = 64
# why: an escaped symbol's size past K + 1 + OVER travels as its two raw bytes
OVER: Final = 127
ESCAPES: Final = 2 * (OVER + 1)
# units: bits of a frequency; a class's frequencies sum to 2**PREC
PREC: Final = 12
# why: the first of a frame's words, so a receiver tells a table-ANS stream from another
MAGIC: Final = 0xA5F8
# units: 16-bit words: magic, mode, the shared tables' digest
PREFIX_WORDS: Final = 3
HEAD_BYTES: Final = 2 * PREFIX_WORDS
# units: 16-bit words of a frame's own tables, NSYM - 1 frequencies a class at PREC bits each
BLOCK_WORDS: Final = (CLASSES * (SYMBOLS - 1) * PREC + 15) // 16
# why: 8 lanes a row codes a prompt chunk of HARD-51's rows within 3.6% of their entropy and 32 lanes within 6.5%, but
# a frame fills an RTX PRO 6000 only from about 1,024 lanes (32 rows coded in 0.16 ms at 32 lanes against 0.33 ms at
# 8), so a row takes 1,024 / rows lanes, at least 8 and at most 128
LANE_TARGET: Final = 1024
FEWEST_LANES: Final = 8
MOST_LANES: Final = 128
# why: their floor on a step (`activation_cuda._STEP_FLOOR`), so a zero step's tables stay finite
_STEP_FLOOR: Final = 1e-6
_DEAD_ZONE: Final = 0.5
_TINY: Final = 1e-300
# why: an escaped size's geometric mean is held within this range, so the escape table stays a distribution
_EXTRA_RANGE: Final = (1e-3, 1e4)
_DIGEST_MASK: Final = 0xFFFF
EXTENSION: Final = "table_ans"
SOURCE: Final = Path(__file__).with_suffix(".cu")
DEFINES: Final = (
    f"-DPREC={PREC}",
    f"-DNSYM={SYMBOLS}",
    f"-DNCLASS={CLASSES}",
    f"-DESCSYM={ESC}",
    f"-DKCLIP={K}",
    f"-DOVER={OVER}",
    f"-DAMAGIC={MAGIC}u",
)

BINDING: Final = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <tuple>

int table_ans_lane_cap(int d, int lanes);
int table_ans_prefix_words();
int table_ans_header_words();
int table_ans_block_words();
cudaError_t table_ans_encode(const short* q, int n, int d, int lanes, int force, unsigned digest, unsigned cmagic,
                             int hist_rows, const unsigned* fix_enc, const unsigned* fix_rcp, unsigned* enc,
                             unsigned* rcp, unsigned* a_enc, unsigned* a_rcp, unsigned short* a_freq, unsigned* hist,
                             float* bits, unsigned short* scratch, unsigned* counts, unsigned* chunk_total,
                             unsigned short* out, int* meta, cudaStream_t stream);
cudaError_t table_ans_decode(const unsigned short* frame, long long size, int n, int d, int lanes, int mode, int per,
                             unsigned cmagic, const unsigned short* fix_cum, unsigned short* cum, const unsigned* lut,
                             unsigned* chunk_total, short* q, int* meta, cudaStream_t stream);

namespace {
constexpr int64_t kChunk = 1024;
constexpr int64_t kRaw = 2;

unsigned class_magic(int64_t d) { return static_cast<unsigned>((uint64_t{1} << 32) / (d / NCLASS) + 1); }

void check_tensor(const at::Tensor& t, at::ScalarType dtype, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == dtype && t.is_contiguous(), what, " must be contiguous ", dtype,
              " on a CUDA device");
}

unsigned* u32(const at::Tensor& t) { return reinterpret_cast<unsigned*>(t.data_ptr<int32_t>()); }
unsigned short* u16(const at::Tensor& t) { return reinterpret_cast<unsigned short*>(t.data_ptr<int16_t>()); }
}  // namespace

std::tuple<at::Tensor, int64_t> encode(const at::Tensor& q, int64_t lanes, int64_t force, int64_t digest,
                                       const at::Tensor& fix_enc, const at::Tensor& fix_rcp, int64_t hist_rows) {
  check_tensor(q, at::kShort, "the symbols");
  check_tensor(fix_enc, at::kInt, "the encoder's table");
  check_tensor(fix_rcp, at::kInt, "the reciprocals");
  TORCH_CHECK(q.dim() == 2 && q.size(0) >= 1, "the symbols must be [rows >= 1, channels]");
  const int64_t n = q.size(0), d = q.size(1);
  TORCH_CHECK(d % NCLASS == 0 && d < 65536 && lanes >= 2 && lanes <= 4096 && force >= -1 && force <= 1,
              "a frame's channels are whole classes, under 65,536, its lanes 2 to 4,096");
  const c10::cuda::CUDAGuard guard(q.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
  const auto i32 = q.options().dtype(at::kInt);
  const auto i16 = q.options().dtype(at::kShort);
  const int64_t n_lanes = n * lanes, cap = table_ans_lane_cap(d, lanes), prefix = table_ans_prefix_words();
  const int64_t entries = NCLASS * NSYM;
  const at::Tensor enc = fix_enc.clone(), rcp = fix_rcp.clone();
  const at::Tensor a_enc = at::empty({entries}, i32), a_rcp = at::empty({entries}, i32);
  const at::Tensor a_freq = at::empty({entries}, i16), hist = at::empty({entries}, i32);
  const at::Tensor bits = at::empty({2 * NCLASS}, q.options().dtype(at::kFloat));
  const at::Tensor scratch = at::empty({n_lanes * cap}, i16), counts = at::empty({n_lanes}, i32);
  const at::Tensor chunk_total = at::empty({n_lanes / kChunk + 1}, i32);
  const at::Tensor out = at::empty(
      {prefix + table_ans_header_words() + n_lanes + n_lanes * cap + table_ans_block_words()}, i16);
  const at::Tensor meta = at::empty({4}, i32);
  C10_CUDA_CHECK(table_ans_encode(q.data_ptr<int16_t>(), n, d, lanes, force, static_cast<unsigned>(digest),
                                  class_magic(d), hist_rows, u32(fix_enc), u32(fix_rcp), u32(enc), u32(rcp),
                                  u32(a_enc), u32(a_rcp), u16(a_freq), u32(hist), bits.data_ptr<float>(),
                                  u16(scratch), u32(counts), u32(chunk_total), u16(out), meta.data_ptr<int32_t>(),
                                  stream));
  // the one wait: the frame's length sizes the frame
  const at::Tensor host = meta.to(at::kCPU);
  const int32_t* m = host.data_ptr<int32_t>();
  if (m[1] != 0) {
    const at::Tensor raw = out.narrow(0, 0, prefix + n * d);
    const at::Tensor head = torch::tensor({static_cast<int16_t>(AMAGIC), static_cast<int16_t>(kRaw),
                                           static_cast<int16_t>(digest)}, torch::dtype(at::kShort));
    raw.narrow(0, 0, prefix).copy_(head);
    raw.narrow(0, prefix, n * d).copy_(q.reshape({-1}));
    return {raw.view(at::kByte), kRaw};
  }
  return {out.narrow(0, 0, m[3]).view(at::kByte), m[2]};
}

at::Tensor decode(const at::Tensor& frame, int64_t n, int64_t d, int64_t lanes, int64_t mode,
                  const at::Tensor& fix_cum, const at::Tensor& lut, bool check) {
  check_tensor(frame, at::kByte, "the frame");
  check_tensor(fix_cum, at::kShort, "the cumulative frequencies");
  check_tensor(lut, at::kInt, "the escape table");
  TORCH_CHECK(frame.dim() == 1 && frame.numel() % 2 == 0 && reinterpret_cast<uintptr_t>(frame.data_ptr()) % 2 == 0,
              "a frame is whole 16-bit words");
  TORCH_CHECK(n >= 1 && d % NCLASS == 0 && d < 65536 && lanes >= 2 && mode >= 0 && mode <= kRaw,
              "a frame's rows, channels, lanes and mode");
  const int64_t words = frame.numel() / 2, prefix = table_ans_prefix_words();
  const int64_t least = mode == kRaw ? prefix + n * d
                                     : prefix + table_ans_header_words() + n * lanes +
                                           (mode == 1 ? table_ans_block_words() : 0);
  TORCH_CHECK(words >= least, "the frame holds ", words, " words, fewer than its mode's layout takes, ", least);
  const c10::cuda::CUDAGuard guard(frame.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(frame.get_device()).stream();
  const auto i32 = frame.options().dtype(at::kInt);
  const auto i16 = frame.options().dtype(at::kShort);
  const at::Tensor q = at::empty({n, d}, i16), cum = at::empty({NCLASS * (NSYM + 1)}, i16);
  const at::Tensor chunk_total = at::empty({n * lanes / kChunk + 1}, i32), meta = at::empty({2}, i32);
  C10_CUDA_CHECK(table_ans_decode(reinterpret_cast<const unsigned short*>(frame.data_ptr<uint8_t>()), words, n, d,
                                  lanes, mode, d / NCLASS, class_magic(d), u16(fix_cum), u16(cum), u32(lut),
                                  u32(chunk_total), q.data_ptr<int16_t>(), meta.data_ptr<int32_t>(), stream));
  if (check) {
    const at::Tensor host = meta.to(at::kCPU);
    TORCH_CHECK(host.data_ptr<int32_t>()[1] == 0,
                "the frame did not decode: a lane ran out of words or missed its start, or its tables don't sum");
  }
  return q;
}
"""


class Mode(IntEnum):
    """Which tables a frame's symbols are coded with: the cut's shared tables, the frame's own, or none (raw)."""

    SHARED = 0
    OWN = 1
    RAW = 2


class TableAnsMismatchError(ValueError):
    """A stream this coder can't decode: not a table-ANS stream, an unknown mode, or coded with shared tables other
    than the receiver's."""


def quantise(counts: Tensor) -> Tensor:
    """Counts [..., n] (non-negative) as integer frequencies (int64), every one at least 1, each row summing to
    2**PREC, the rounding left to the largest."""
    n = counts.shape[-1]
    total = 1 << PREC
    weights = counts.to(torch.float64) + 1e-9
    share = weights / weights.sum(-1, keepdim=True)
    frequencies = torch.floor(share * (total - n)).to(torch.int64) + 1
    top = frequencies.argmax(-1, keepdim=True)
    left = total - frequencies.sum(-1, keepdim=True)
    return frequencies.scatter_add(-1, top, left)


def escape_probabilities(mean_extra: float) -> Tensor:
    """The escape symbols' probabilities (fp64 [ESCAPES]), e = 2 * min(v, OVER) + sign, for an escaped size v past
    K + 1 geometric of mean `mean_extra`, everything from OVER on in its last entry."""
    ratio = mean_extra / (1.0 + mean_extra)
    sizes = torch.arange(OVER + 1, dtype=torch.float64)
    probabilities = (1 - ratio) * ratio**sizes
    probabilities[OVER] = ratio**OVER
    return torch.repeat_interleave(probabilities / probabilities.sum(), 2) / 2


def coding_order(spectrum: Tensor) -> Tensor:
    """The coding order of a cut's channels (int64 [d], on the CPU): by their spectrum entry, smallest first and ties
    in place, so class 0 holds the calmest channels."""
    return torch.argsort(spectrum.detach().to("cpu", torch.float64), stable=True)


def lanes(rows: int) -> int:
    """The lanes a row of a frame of `rows` rows codes in, which both sides take from the plan's row count."""
    return min(MOST_LANES, max(FEWEST_LANES, LANE_TARGET // max(rows, 1)))


def _words32(values: Tensor) -> Tensor:
    """Unsigned 32-bit values (int64) as the int32 words of the same bits, the dtype the extension takes them in."""
    return torch.where(values >= 2**31, values - 2**32, values).to(torch.int32)


@dataclass(frozen=True, slots=True, kw_only=True)
class SharedTables:
    """A cut's shared tables at one step: each class's frequencies (int64 [CLASSES, SYMBOLS]), the escape table's
    (int64 [ESCAPES]) and their digest, the low 16 bits of their hash with the step's, which a frame carries."""

    frequencies: Tensor
    escape_frequencies: Tensor
    digest: int

    def encoder_entries(self) -> Tensor:
        """int32 words of uint32 [CLASSES * SYMBOLS + ESCAPES]: each frequency << 16 | its cumulative frequency, the
        classes' and then the escape table's."""
        parts = []
        for table in (self.frequencies, self.escape_frequencies.unsqueeze(0)):
            cumulative = torch.cumsum(table, 1) - table
            parts.append(((table << 16) | cumulative).reshape(-1))
        return _words32(torch.cat(parts))

    def reciprocals(self) -> Tensor:
        """int32 words of uint32 beside `encoder_entries`: floor((2**32 - 1) / frequency)."""
        frequencies = torch.cat([self.frequencies.reshape(-1), self.escape_frequencies])
        return _words32(torch.full_like(frequencies, 0xFFFFFFFF) // frequencies)

    def cumulative(self) -> Tensor:
        """int16 words of uint16 [CLASSES * (SYMBOLS + 1)]: each class's cumulative frequencies, 0 first and 2**PREC
        last."""
        out = torch.zeros((CLASSES, SYMBOLS + 1), dtype=torch.int64)
        out[:, 1:] = torch.cumsum(self.frequencies, 1)
        return out.reshape(-1).to(torch.int16)

    def slot_table(self) -> Tensor:
        """int32 words of uint32 [(CLASSES + 1) << PREC]: for a table and slot, symbol << 24 | frequency << PREC | the
        slot's offset in its symbol's range; the decoder reads the escape table's, the last."""
        size = 1 << PREC
        rows = []
        for table in [*self.frequencies, self.escape_frequencies]:
            symbol = torch.repeat_interleave(torch.arange(table.shape[0]), table)
            start = torch.cumsum(table, 0) - table
            slot = torch.arange(size)
            rows.append((symbol << 24) | (table[symbol] << PREC) | (slot - start[symbol]))
        return _words32(torch.cat(rows))


def spectrum_tables(spectrum: Tensor, step: float) -> SharedTables:
    """A cut's shared tables at quantiser `step` from its spectrum [d] (the fit's eigenvalues), in fp64 on the CPU:
    channel j's coefficient taken as a Laplacian of variance spectrum[j], in units of the step times the spectrum's
    root mean as the transform divides it, rounded with the dead zone; the classes in `coding_order`, each class's
    probabilities pooled and quantised, and the escaped sizes' mean pooled over the channels by their chance of
    escaping. Both ends of a hop build them from the same file with the same code, and the digest checks it."""
    variance = spectrum.detach().to("cpu", torch.float64).clamp_min(0.0)
    channels = variance.numel()
    if channels % CLASSES:
        detail = f"a cut's {channels} channels don't split into {CLASSES} equal classes"
        raise ValueError(detail)
    mean = float(variance.mean())
    ordered = variance[coding_order(variance)]
    spread = (ordered / mean).sqrt() / max(step, _STEP_FLOOR) if mean > 0 else torch.zeros_like(ordered)
    # why: a Laplacian of standard deviation s has rate sqrt(2) / s; a channel of no spread has an infinite one
    rate = torch.where(spread > 0, 2.0**0.5 / spread.clamp_min(_TINY), torch.full_like(spread, torch.inf))
    edges = torch.arange(1, K + 2, dtype=torch.float64) - _DEAD_ZONE
    tails = torch.exp(-torch.outer(rate, edges))
    probabilities = torch.empty((channels, SYMBOLS), dtype=torch.float64)
    probabilities[:, K] = 1.0 - tails[:, 0]
    each = (tails[:, :-1] - tails[:, 1:]) / 2
    probabilities[:, K + 1 : 2 * K + 1] = each
    probabilities[:, :K] = each.flip(1)
    probabilities[:, ESC] = tails[:, -1]
    pooled = probabilities.reshape(CLASSES, channels // CLASSES, SYMBOLS).sum(1)
    ratio = torch.exp(-rate)
    escaping = tails[:, -1]
    weight = float(escaping.sum())
    pooled_extra = float((escaping * ratio / (1 - ratio).clamp_min(_TINY)).sum()) / weight if weight > 0 else 1.0
    mean_extra = min(max(pooled_extra, _EXTRA_RANGE[0]), _EXTRA_RANGE[1])
    frequencies = quantise(pooled)
    escape_frequencies = quantise(escape_probabilities(mean_extra))
    hashed = hashlib.sha256(struct.pack("<d", step))
    for table in (frequencies, escape_frequencies):
        values = table.reshape(-1).tolist()
        hashed.update(struct.pack(f"<{len(values)}q", *values))
    digest = int.from_bytes(hashed.digest()[:2], "little") & _DIGEST_MASK
    return SharedTables(frequencies=frequencies, escape_frequencies=escape_frequencies, digest=digest)


@functools.cache
def extension() -> ModuleType:
    """The compiled extension, built once a process, after its build folder is checked, and kept on disk by torch."""
    check_build_folder(build_folder(EXTENSION))
    return cast(
        "ModuleType",
        cpp_extension.load_inline(
            name=EXTENSION,
            cpp_sources=BINDING,
            cuda_sources=SOURCE.read_text(encoding="utf-8"),
            functions=["encode", "decode"],
            extra_cflags=["-O3", *DEFINES],
            extra_cuda_cflags=["-O3", *DEFINES],
            no_implicit_headers=True,
            verbose=False,
        ),
    )


class TableAns:
    """One cut's coder at one step on a CUDA device: its shared tables (`spectrum_tables`) on the device, a frame's
    symbols (int16 [rows, d], in coding order) coded to a stream of bytes and back, on the caller's current stream."""

    def __init__(self, tables: SharedTables, channels: int, device: torch.device) -> None:
        self.tables = tables
        self.channels = channels
        self._entries = tables.encoder_entries().to(device)
        self._reciprocals = tables.reciprocals().to(device)
        self._cumulative = tables.cumulative().to(device)
        self._slots = tables.slot_table().to(device)
        processors = torch.cuda.get_device_properties(device).multi_processor_count
        # why: the count's grid takes a block of 256 channels by a stride of rows, about 16 blocks an SM in all
        self._count_rows = max(1, 16 * processors // max(1, channels // 256))

    def encode(self, symbols: Tensor, mode: Mode | None = None) -> tuple[Tensor, Mode]:
        """`symbols` as the frame's stream (uint8, its own memory) and the mode it took: `mode`, or the smaller of the
        shared tables and the frame's own when None, or raw when a lane outgrew its slot. It returns once the stream is
        written, since its length sizes the frame."""
        rows = symbols.shape[0]
        force = -1 if mode is None else int(mode)
        stream, taken = extension().encode(
            symbols.contiguous(),
            lanes(rows),
            force,
            self.tables.digest,
            self._entries,
            self._reciprocals,
            min(rows, self._count_rows),
        )
        return stream, Mode(taken)

    def decode(self, stream: Tensor, rows: int, head: bytes | None = None, *, check: bool = False) -> Tensor:
        """The symbols (int16 [rows, d]) the stream `stream` (uint8 on the device) holds, its mode read from `head`,
        the stream's first HEAD_BYTES bytes as received, or from the device when None (which waits on the stream).
        `check` waits for the decode and refuses a stream whose lanes didn't come back to their start."""
        mode = self.mode_of(bytes(stream[:HEAD_BYTES].cpu().tolist()) if head is None else head)
        return extension().decode(
            stream, rows, self.channels, lanes(rows), int(mode), self._cumulative, self._slots, check
        )

    def mode_of(self, head: bytes) -> Mode:
        """The mode of a stream whose first bytes are `head`, checked against these shared tables (`stream_mode`)."""
        return stream_mode(head, self.tables.digest)


def stream_mode(head: bytes, digest: int) -> Mode:
    """The mode of a stream whose first bytes are `head`, refused as `TableAnsMismatchError` when it isn't a table-ANS
    stream or, unless raw, was coded with shared tables other than those of digest `digest`, the receiver's."""
    if len(head) < HEAD_BYTES:
        detail = f"a table-ANS stream starts with {HEAD_BYTES} bytes, this one holds {len(head)}"
        raise TableAnsMismatchError(detail)
    magic, mode, sent = struct.unpack("<HHH", head[:HEAD_BYTES])
    if magic != MAGIC or mode not in {member.value for member in Mode}:
        detail = f"the stream starts {magic:#06x} {mode}, not a table-ANS stream's {MAGIC:#06x} and a mode"
        raise TableAnsMismatchError(detail)
    if mode != Mode.RAW and sent != digest:
        detail = f"the stream was coded with shared tables {sent:#06x}, the receiver holds {digest:#06x}"
        raise TableAnsMismatchError(detail)
    return Mode(mode)
