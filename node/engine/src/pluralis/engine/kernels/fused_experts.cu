// The routed experts of one mixture-of-experts layer on sm_120 in two persistent launches: fc1 (the gate and up
// GEMM, the SwiGLU and the quantisation of its product) and fc2 (the down GEMM and each row's sum over its slots). A
// call is memory-bound, so its floor is the touched experts' fp4 codes and e8m0 scales read at the card's linear read
// rate; the SwiGLU, the quantisation and the sum run inside the two GEMM launches, since launches of their own would
// add time above that floor. `fused_experts.py` holds the binding and the rules a CPU can check.
//
// Terms. A slot is one row's pick of one expert, slot s = row * picks + j. T experts are touched by a call. A unit is
// one touched expert's 16 consecutive weight rows (one MMA tile) over the whole K, for at most 8 of its slots (one
// MMA's columns); an expert with more than 8 slots takes one unit an 8-slot chunk of each tile, the chunks of a tile
// adjacent so the later ones read its weights from L2. A worker is `split` warps that split each unit's K into equal
// parts; a CTA holds 8 / split workers.
//
// A stage is 16 weight rows by 256 K, one whole 128-byte line of fp4 codes a row: a stage reading half a line a row
// streams at about 1.1 TB/s on the RTX PRO 6000, against 1.53 TB/s for whole lines, the card's linear read rate. The
// split is the largest of 8, 4, 2 and 1 that divides a row's lines, so a warp reads whole lines and the split depends
// on the shape alone. A shape whose K is an odd multiple of 128 takes 128-K stages, half a line a row.
//
// B, the slots' activations, rides the same pipeline: each lane copies its 8 bytes of each 32 block and its column's
// scale word into the stage beside the weights. A load issued apart returns behind the SM's queued weight copies,
// several µs later, longer than a stage takes.
//
// The MMA is mma.sync m16n8k32 kind::mxf8f6f4 block_scale scale_vec::1X with e2m1 weights as A (16 output rows),
// e4m3 activations as B (8 slots) and ue8m0 scales, each from a zero accumulator, its result added in fp32 on the CUDA
// cores as DeepSeek's fp4_gemm adds each 32 block. A lane 4g + t takes the K values 8t to 8t + 7 of each 32 block for
// the fragment's 4t to 4t + 3 and 16 + 4t to 16 + 4t + 3, for weights and activations alike, so each weight meets its
// own activation.
//
// The weights are in MegaMoE's layout: fp4 codes row-major as the checkpoint stores them (value 2i in byte i's low
// nibble), w13's rows interleaved 8 gate rows then 8 up rows, and each expert's e8m0 scales in 512-byte atoms, the
// atom of 128-row block R and 128-K group C at byte 512 * (R * K / 128 + C), row r's 32 block j of the group at byte
// 16 * (r % 32) + 4 * ((r % 128) / 32) + j.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <utility>

namespace fused_experts {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kTileRows = 16;
constexpr int kChunkSlots = 8;
constexpr int kMaxPicks = 8;
constexpr int kActGroup = 128;
// why: a 128-byte line of fp4 codes, the unit a stage reads of each weight row
constexpr int kLineK = 256;
constexpr int kPartialBytes = kWarps * 32 * 16;
// why: sm_120's opt-in shared memory a block, 99 KiB
constexpr int kMaxSharedBytes = 101376;
// why: a ue8m0 code of 2^0, the scale an unused MMA column reads
constexpr uint32_t kUnitScale = 127;

// One stage's layout, 16 weight rows by kStageK for 8 slots: the weights' codes, each row's scale word of each 128 K
// group, each lane's 8 B bytes of each 32 block, and each lane's column's scale word or pair of fp32 scales.
template <int kStageK>
struct Stage {
  static constexpr int kRowBytes = kStageK / 2;
  static constexpr int kChunks = kRowBytes / 16;
  static constexpr int kBlocks = kStageK / 32;
  static constexpr int kGroups = kStageK / kActGroup;
  static constexpr int kCodeBytes = kTileRows * kRowBytes;
  static constexpr int kBValues = kCodeBytes + kTileRows * 4 * kGroups;
  static constexpr int kBScales = kBValues + kBlocks * 32 * 8;
  static constexpr int kBytes = kBScales + 32 * 8;
};

struct Params {
  const uint8_t* act;        // fc1's input [rows, hidden] e4m3
  const void* act_scale;     // [rows, hidden / 128], e8m0 bytes or fp32 powers of two
  int act_scale_fp32;
  const int32_t* ids;        // [rows, picks]
  const float* weights;      // [rows, picks]
  int rows, picks, experts, hidden, inter;
  const uint8_t* w13;        // [experts, 2 * inter, hidden / 2]
  const uint8_t* w13_scale;  // [experts, 2 * inter * hidden / 32], blocked
  const uint8_t* w2;         // [experts, hidden, inter / 2]
  const uint8_t* w2_scale;   // [experts, hidden * inter / 32], blocked
  __nv_bfloat16* products;   // [slots, inter], fc1's SwiGLU products
  uint8_t* down_act;         // [slots, inter] e4m3, fc2's input
  uint8_t* down_scale;       // [slots, inter / 128] ue8m0 codes
  __nv_bfloat16* slot_out;   // [slots, hidden], each slot's down product
  void* out;                 // [rows, hidden], fp32 or bf16
  int32_t* block_counters;   // [experts * inter / 128]
  int32_t* tile_counters;    // [hidden / 16]
  float swiglu_limit;        // 0 for none
  int weight_in_fc1;         // V4 scales the SwiGLU by the routing weight, MiMo the slot's output
  int bf16_chain;            // MiMo rounds silu(gate) and its product with up to bf16
  float amax_floor;
  int out_bf16;
};

// The grouping every CTA derives from the same ids: the touched experts in ascending id, each one's slots in
// ascending slot (so ascending row), and the prefix of their 8-slot chunks.
struct Grouping {
  int32_t* counts;      // [experts], then each expert's cursor
  int32_t* touched;     // [T] expert ids
  int32_t* slot_start;  // [T + 1] offsets into `slots`
  int32_t* chunk_start; // [T + 1] prefix of chunks
  int16_t* slots;       // [rows * picks]
  int32_t* scalars;     // [0] T, [1] total chunks
};

struct Unit {
  int index;     // touched index
  int expert;
  int tile;
  int chunk;
  int count;     // slots in this unit, 1 to 8
  int first;     // offset of its first slot in Grouping::slots
};

// The parts a GEMM's K splits into, from a row's lines alone.
__host__ __device__ constexpr int k_split(int lines) {
  return lines % 8 == 0 ? 8 : lines % 4 == 0 ? 4 : lines % 2 == 0 ? 2 : 1;
}

__device__ __forceinline__ uint32_t shared_address(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void copy_16(uint32_t destination, const void* source) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(destination), "l"(source));
}

__device__ __forceinline__ void copy_4(uint32_t destination, const void* source) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(destination), "l"(source));
}

__device__ __forceinline__ void copy_8(uint32_t destination, const void* source) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(destination), "l"(source));
}

__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int kPending>
__device__ __forceinline__ void wait_copies() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
}

__device__ __forceinline__ void worker_barrier(int id, int threads) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ void wait_for_previous_grid() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }

__device__ __forceinline__ void launch_dependents() { asm volatile("griddepcontrol.launch_dependents;\n" ::); }

// Loads through L2 alone, for what another SM wrote in this launch or the one before it, which an SM's L1 can hold
// stale.
__device__ __forceinline__ uint2 load_l2(const void* pointer) {
  uint2 value;
  asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n" : "=r"(value.x), "=r"(value.y) : "l"(pointer));
  return value;
}

__device__ __forceinline__ uint4 load_l2_16(const void* pointer) {
  uint4 value;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(pointer));
  return value;
}

__device__ __forceinline__ int32_t load_l2_int(const int32_t* pointer) {
  int32_t value;
  asm volatile("ld.global.cg.s32 %0, [%1];\n" : "=r"(value) : "l"(pointer));
  return value;
}


// One block-scaled MMA from a zero accumulator; kByte picks A's scale byte, the 32 block's place in its 128 group.
template <uint16_t kByte>
__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1, uint32_t scale_a, uint32_t scale_b) {
  const float zero = 0.0f;
  const uint16_t byte_a = kByte, thread_a = 0, byte_b = 0, thread_b = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, {%14}, {%15, %16}, {%17}, {%18, %19};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(zero), "f"(zero), "f"(zero), "f"(zero),
        "r"(scale_a), "h"(byte_a), "h"(thread_a), "r"(scale_b), "h"(byte_b), "h"(thread_b));
}

// Eight fp4 codes of a word (value 2i in byte i's low nibble) into the MMA's two e2m1 registers, each code at bits
// 5:2 of its byte: the first four values and the last four.
__device__ __forceinline__ void unpack(uint32_t word, uint32_t& first, uint32_t& last) {
  const uint32_t low = (word << 2) & 0x3C3C3C3Cu;
  const uint32_t high = (word >> 2) & 0x3C3C3C3Cu;
  first = __byte_perm(low, high, 0x5140);
  last = __byte_perm(low, high, 0x7362);
}

// The swizzled byte of a stage row's 16-byte chunk, so the 8 rows a 4-byte load reads sit in distinct banks: a
// 128-byte row XORs the chunk with the row's low three bits, a 64-byte row (two rows a 128 bytes) with bits 2:1.
template <int kStageK>
__device__ __forceinline__ int code_offset(int row, int chunk) {
  if constexpr (Stage<kStageK>::kChunks == 8) {
    return row * 128 + ((chunk ^ (row & 7)) << 4);
  } else {
    return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4);
  }
}

__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// torch's silu in fp32, x / (1 + exp(-x)), with IEEE division.
__device__ __forceinline__ float silu(float x) { return __fdiv_rn(x, __fadd_rn(1.0f, expf(-x))); }

// The power-of-two scale of a block whose largest magnitude is amax: DeepSeek's act_quant and SGLang's quantiser,
// 2 ^ ceil(log2(max(amax, floor) * fp32(1 / 448))), as its ue8m0 code.
__device__ __forceinline__ uint32_t scale_code(float amax, float floor) {
  const float raw = __fmul_rn(fmaxf(amax, floor), 1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw);
  return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0);
}

__device__ __forceinline__ float code_scale_inverse(uint32_t code) { return __uint_as_float((254u - code) << 23); }

// Each CTA's grouping, by its first warp, 32 slots at a time; the other warps wait at the barrier after it.
__device__ void build_grouping(const Params& p, const Grouping& g) {
  const int lane = threadIdx.x & 31;
  const int total = p.rows * p.picks;
  for (int e = threadIdx.x; e < p.experts; e += blockDim.x) g.counts[e] = 0;
  __syncthreads();
  if (threadIdx.x < 32) {
    for (int base = 0; base < total; base += 32) {
      const int s = base + lane;
      const int id = s < total ? load_l2_int(p.ids + s) : -1;
      const unsigned same = __match_any_sync(0xFFFFFFFFu, id);
      if (id >= 0 && lane == __ffs(same) - 1) g.counts[id] += __popc(same);
      __syncwarp();
    }
    // the touched experts in ascending id with their slot offsets and chunk prefix
    int touched = 0, slot_total = 0, chunk_total = 0;
    for (int base = 0; base < p.experts; base += 32) {
      const int e = base + lane;
      const int count = e < p.experts ? g.counts[e] : 0;
      const unsigned hit = __ballot_sync(0xFFFFFFFFu, count > 0);
      int slot_prefix = count, chunk_prefix = (count + kChunkSlots - 1) / kChunkSlots;
      for (int step = 1; step < 32; step <<= 1) {
        const int s_up = __shfl_up_sync(0xFFFFFFFFu, slot_prefix, step);
        const int c_up = __shfl_up_sync(0xFFFFFFFFu, chunk_prefix, step);
        if (lane >= step) {
          slot_prefix += s_up;
          chunk_prefix += c_up;
        }
      }
      if (count > 0) {
        const int index = touched + __popc(hit & ((1u << lane) - 1));
        g.touched[index] = e;
        g.slot_start[index] = slot_total + slot_prefix - count;
        g.chunk_start[index] = chunk_total + chunk_prefix - (count + kChunkSlots - 1) / kChunkSlots;
      }
      if (e < p.experts) g.counts[e] = slot_total + slot_prefix - count;  // the expert's cursor
      touched += __popc(hit);
      slot_total += __shfl_sync(0xFFFFFFFFu, slot_prefix, 31);
      chunk_total += __shfl_sync(0xFFFFFFFFu, chunk_prefix, 31);
    }
    if (lane == 0) {
      g.slot_start[touched] = slot_total;
      g.chunk_start[touched] = chunk_total;
      g.scalars[0] = touched;
      g.scalars[1] = chunk_total;
    }
    __syncwarp();
    // each expert's slots in ascending slot: equal ids ranked by lane within each 32
    for (int base = 0; base < total; base += 32) {
      const int s = base + lane;
      const int id = s < total ? load_l2_int(p.ids + s) : -1;
      const unsigned same = __match_any_sync(0xFFFFFFFFu, id);
      if (id >= 0) {
        const int rank = __popc(same & ((1u << lane) - 1));
        g.slots[g.counts[id] + rank] = static_cast<int16_t>(s);
      }
      __syncwarp();
      if (id >= 0 && lane == __ffs(same) - 1) g.counts[id] += __popc(same);
      __syncwarp();
    }
  }
  __syncthreads();
}

// The touched index whose chunks hold `chunk`: the last i with chunk_start[i] <= chunk.
__device__ __forceinline__ int find_expert(const Grouping& g, int touched, int chunk) {
  int low = 0, high = touched - 1;
  while (low < high) {
    const int middle = (low + high + 1) >> 1;
    if (g.chunk_start[middle] <= chunk) {
      low = middle;
    } else {
      high = middle - 1;
    }
  }
  return low;
}

// Unit u of fc1, in (expert, tile, chunk) order, or of fc2, in (tile, expert, chunk) order.
template <bool kDown>
__device__ __forceinline__ Unit decode(const Grouping& g, int touched, int chunks, int tiles, int u) {
  Unit unit;
  if constexpr (kDown) {
    unit.tile = u / chunks;
    const int r = u - unit.tile * chunks;
    unit.index = find_expert(g, touched, r);
    unit.chunk = r - g.chunk_start[unit.index];
  } else {
    unit.index = find_expert(g, touched, u / tiles);
    const int r = u - tiles * g.chunk_start[unit.index];
    const int expert_chunks = g.chunk_start[unit.index + 1] - g.chunk_start[unit.index];
    unit.tile = r / expert_chunks;
    unit.chunk = r - unit.tile * expert_chunks;
  }
  unit.expert = g.touched[unit.index];
  unit.first = g.slot_start[unit.index] + unit.chunk * kChunkSlots;
  unit.count = min(kChunkSlots, g.slot_start[unit.index + 1] - unit.first);
  return unit;
}

// The fixup key a unit's counter belongs to: fc1's (expert, 128-column block), fc2's 16-row tile.
template <bool kDown>
__device__ __forceinline__ int fixup_key(const Unit& unit, int inter_blocks) {
  if constexpr (kDown) {
    return unit.tile;
  } else {
    return unit.expert * inter_blocks + unit.tile / (kActGroup / 8);
  }
}

// Where a lane reads a unit's B: its column's row of the GEMM's input at the lane's 8 bytes and the index of that
// row's first scale, or a null row past the unit's slots.
struct UnitB {
  const uint8_t* row;
  int scale_row;
};

template <bool kDown>
__device__ __forceinline__ UnitB locate_b(const Params& p, const Grouping& g, const Unit& unit) {
  const int lane = threadIdx.x & 31;
  const int column = lane >> 2, t = lane & 3;
  const int k = kDown ? p.inter : p.hidden;
  if (column >= unit.count) return UnitB{nullptr, 0};
  const int slot = g.slots[unit.first + column];
  const int row = kDown ? slot : slot / p.picks;
  return UnitB{(kDown ? p.down_act : p.act) + static_cast<size_t>(row) * k + 8 * t, row * (k / kActGroup)};
}

// One stage's weights for one warp: 16 rows by kStageK, their codes and each row's scale word of each group.
template <bool kDown, int kStageK>
__device__ __forceinline__ void issue_a(const Params& p, const Unit& unit, int k0, uint8_t* stage) {
  using S = Stage<kStageK>;
  const int lane = threadIdx.x & 31;
  const int k = kDown ? p.inter : p.hidden;
  const int n = kDown ? p.hidden : 2 * p.inter;
  const uint8_t* codes = (kDown ? p.w2 : p.w13) + static_cast<size_t>(unit.expert) * n * (k / 2);
  const uint8_t* scales = (kDown ? p.w2_scale : p.w13_scale) + static_cast<size_t>(unit.expert) * n * (k / 32);
  const uint32_t base = shared_address(stage);
#pragma unroll
  for (int h = 0; h < kTileRows * S::kChunks / 32; ++h) {
    const int i = lane + 32 * h;
    const int row = i / S::kChunks, chunk = i % S::kChunks;
    const int r = unit.tile * kTileRows + row;
    copy_16(base + code_offset<kStageK>(row, chunk), codes + static_cast<size_t>(r) * (k / 2) + k0 / 2 + chunk * 16);
  }
  if (lane < kTileRows * S::kGroups) {
    const int row = lane % kTileRows, group = lane / kTileRows;
    const int r = unit.tile * kTileRows + row;
    const int atom = (r / 128) * (k / kActGroup) + k0 / kActGroup + group;
    const size_t offset = static_cast<size_t>(atom) * 512 + 16 * (r % 32) + 4 * ((r % 128) / 32);
    copy_4(base + S::kCodeBytes + 4 * lane, scales + offset);
  }
}

// One stage's B for one warp: each lane's 8 bytes of each 32 block and its column's scales. A lane past the unit's
// slots copies nothing: an MMA column reads only its own B bytes and scale, so the stale bytes it leaves reach only
// that column's sums, which no slot keeps. B's scales are copied as the aligned word holding them, or their fp32 pair:
// a row's first scale and the stage's first group are both even where a stage holds two groups, so the pair never
// straddles the word.
template <bool kDown, int kStageK>
__device__ __forceinline__ void issue_b(const Params& p, const UnitB& where, int k0, uint8_t* stage) {
  using S = Stage<kStageK>;
  const int lane = threadIdx.x & 31;
  const uint32_t base = shared_address(stage);
  if (where.row == nullptr) return;
#pragma unroll
  for (int j = 0; j < S::kBlocks; ++j) copy_8(base + S::kBValues + 8 * (32 * j + lane), where.row + k0 + 32 * j);
  const int index = where.scale_row + k0 / kActGroup;
  if (!kDown && p.act_scale_fp32) {
    const float* pair = static_cast<const float*>(p.act_scale) + index;
    if constexpr (S::kGroups == 2) {
      copy_8(base + S::kBScales + 8 * lane, pair);
    } else {
      copy_4(base + S::kBScales + 8 * lane, pair);
    }
  } else {
    const uint8_t* codes_b = kDown ? p.down_scale : static_cast<const uint8_t*>(p.act_scale);
    copy_4(base + S::kBScales + 8 * lane, codes_b + (index & ~3));
  }
}

// The lane's column's B scale codes of a ready stage, one a 128 K group, from the word or fp32 pair its copy left.
template <bool kDown, int kGroups>
__device__ __forceinline__ void b_scales(const Params& p, const uint8_t* slot, int index, uint32_t (&codes)[kGroups]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(slot);
  if (!kDown && p.act_scale_fp32) {
    codes[0] = (raw.x >> 23) & 0xFF;
    if constexpr (kGroups == 2) codes[1] = (raw.y >> 23) & 0xFF;
  } else {
    const int shift = 8 * (index & 3);
#pragma unroll
    for (int c = 0; c < kGroups; ++c) codes[c] = (raw.x >> (shift + 8 * c)) & 0xFF;
  }
}

// One 32 block of a ready stage into the lane's sums.
template <int kStageK, int kBlock>
__device__ __forceinline__ void consume_block(const uint8_t* stage, const uint32_t* scale_b, float (&acc)[4]) {
  using S = Stage<kStageK>;
  constexpr int kGroup = kBlock / 4;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const uint32_t scale_a =
      *reinterpret_cast<const uint32_t*>(stage + S::kCodeBytes + 4 * (kTileRows * kGroup + g + 8 * (t & 1)));
  const uint32_t top = *reinterpret_cast<const uint32_t*>(stage + code_offset<kStageK>(g, kBlock) + 4 * t);
  const uint32_t bottom = *reinterpret_cast<const uint32_t*>(stage + code_offset<kStageK>(g + 8, kBlock) + 4 * t);
  const uint2 b = *reinterpret_cast<const uint2*>(stage + S::kBValues + 8 * (32 * kBlock + lane));
  uint32_t a0, a1, a2, a3;
  unpack(top, a0, a2);
  unpack(bottom, a1, a3);
  float d[4];
  mma<kBlock % 4>(d, a0, a1, a2, a3, b.x, b.y, scale_a, scale_b[kGroup]);
  acc[0] += d[0];
  acc[1] += d[1];
  acc[2] += d[2];
  acc[3] += d[3];
}

// Every 32 block of one ready stage into the lane's sums, in ascending K.
template <int kStageK, int... kBlock>
__device__ __forceinline__ void consume_stage(const uint8_t* stage, const uint32_t* scale_b, float (&acc)[4],
                                              std::integer_sequence<int, kBlock...>) {
  (consume_block<kStageK, kBlock>(stage, scale_b, acc), ...);
}

// fc1's value for one feature of one slot from its gate and up sums, by the model's recipe.
__device__ __forceinline__ float swiglu(const Params& p, float gate_sum, float up_sum, float weight) {
  float gate = bf16_round(gate_sum), up = bf16_round(up_sum);
  if (p.swiglu_limit > 0.0f) {
    up = fminf(fmaxf(up, -p.swiglu_limit), p.swiglu_limit);
    gate = fminf(gate, p.swiglu_limit);
  }
  if (p.bf16_chain) return __fmul_rn(bf16_round(silu(gate)), up);
  float product = __fmul_rn(silu(gate), up);
  if (p.weight_in_fc1) product = __fmul_rn(weight, product);
  return product;
}

// The unit's epilogue for the lane holding `lane`'s place of its sums: rows lane / 4 and lane / 4 + 8, columns
// 2 * (lane % 4) and the next.
template <bool kDown>
__device__ __forceinline__ void store_unit(const Params& p, const Grouping& g, const Unit& unit, int lane,
                                           const float (&d)[4]) {
  const int row = lane >> 2, t = lane & 3;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int index = 2 * t + c;
    if (index >= unit.count) continue;
    const int slot = g.slots[unit.first + index];
    if constexpr (kDown) {
      __nv_bfloat16* out = p.slot_out + static_cast<size_t>(slot) * p.hidden + unit.tile * kTileRows + row;
      out[0] = __float2bfloat16_rn(d[c]);
      out[8] = __float2bfloat16_rn(d[2 + c]);
    } else {
      const float weight = p.weight_in_fc1 ? p.weights[slot] : 0.0f;
      const int feature = unit.tile * 8 + row;
      const float product = swiglu(p, d[c], d[2 + c], weight);
      p.products[static_cast<size_t>(slot) * p.inter + feature] = __float2bfloat16_rn(product);
    }
  }
}

// fc1's fixup of one (expert, 128-column block): each slot's 128 products quantised to e4m3 under the power-of-two
// scale of their largest magnitude, a warp a slot.
__device__ void quantise_block(const Params& p, const Grouping& g, int index, int block, int warp, int warps) {
  const int lane = threadIdx.x & 31;
  const int first = g.slot_start[index], last = g.slot_start[index + 1];
  for (int i = first + warp; i < last; i += warps) {
    const int slot = g.slots[i];
    const size_t offset = static_cast<size_t>(slot) * p.inter + block * kActGroup + 4 * lane;
    const uint2 raw = load_l2(p.products + offset);
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float v[4] = {__low2float(lo), __high2float(lo), __low2float(hi), __high2float(hi)};
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, step));
    const uint32_t code = scale_code(amax, p.amax_floor);
    const float inverse = code_scale_inverse(code);
    const __nv_fp8x2_storage_t first_pair =
        __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inverse, v[1] * inverse), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t last_pair =
        __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inverse, v[3] * inverse), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(p.down_act + offset) =
        static_cast<uint32_t>(first_pair) | (static_cast<uint32_t>(last_pair) << 16);
    if (lane == 0) p.down_scale[static_cast<size_t>(slot) * (p.inter / kActGroup) + block] = code;
  }
}

// fc2's fixup of one 16-row tile: every row's sum over its slots in ascending expert id, a thread a row.
__device__ void sum_tile(const Params& p, int tile, int thread, int threads) {
  for (int row = thread; row < p.rows; row += threads) {
    int ids[kMaxPicks], order[kMaxPicks];
#pragma unroll
    for (int j = 0; j < kMaxPicks; ++j) {
      ids[j] = j < p.picks ? load_l2_int(p.ids + row * p.picks + j) : INT32_MAX;
      order[j] = j;
    }
    // insertion sort of at most 8 picks; a row's picks are distinct
#pragma unroll
    for (int i = 1; i < kMaxPicks; ++i) {
#pragma unroll
      for (int j = i; j > 0; --j) {
        if (ids[j] < ids[j - 1]) {
          const int id = ids[j], at = order[j];
          ids[j] = ids[j - 1];
          order[j] = order[j - 1];
          ids[j - 1] = id;
          order[j - 1] = at;
        }
      }
    }
    float sum[kTileRows];
#pragma unroll
    for (int f = 0; f < kTileRows; ++f) sum[f] = 0.0f;
    for (int j = 0; j < p.picks; ++j) {
      const int slot = row * p.picks + order[j];
      const float weight = p.weight_in_fc1 ? 1.0f : p.weights[slot];
      const __nv_bfloat16* source = p.slot_out + static_cast<size_t>(slot) * p.hidden + tile * kTileRows;
      const uint4 halves[2] = {load_l2_16(source), load_l2_16(source + 8)};
      const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(halves);
#pragma unroll
      for (int f = 0; f < kTileRows / 2; ++f) {
        const float x = __low2float(pairs[f]), y = __high2float(pairs[f]);
        if (p.weight_in_fc1) {
          sum[2 * f] = __fadd_rn(sum[2 * f], x);
          sum[2 * f + 1] = __fadd_rn(sum[2 * f + 1], y);
        } else {
          sum[2 * f] = __fadd_rn(sum[2 * f], __fmul_rn(x, weight));
          sum[2 * f + 1] = __fadd_rn(sum[2 * f + 1], __fmul_rn(y, weight));
        }
      }
    }
    const size_t offset = static_cast<size_t>(row) * p.hidden + tile * kTileRows;
    if (p.out_bf16) {
      __nv_bfloat16* out = static_cast<__nv_bfloat16*>(p.out) + offset;
#pragma unroll
      for (int f = 0; f < kTileRows; ++f) out[f] = __float2bfloat16_rn(sum[f]);
    } else {
      float4* out = reinterpret_cast<float4*>(static_cast<float*>(p.out) + offset);
#pragma unroll
      for (int f = 0; f < kTileRows / 4; ++f) {
        out[f] = make_float4(sum[4 * f], sum[4 * f + 1], sum[4 * f + 2], sum[4 * f + 3]);
      }
    }
  }
}

// One GEMM of the call, persistent: each worker takes a contiguous range of the units.
template <bool kDown, int kStageK, int kStages>
__global__ void __launch_bounds__(kThreads, 1) gemm_kernel(const Params p) {
  using S = Stage<kStageK>;
  extern __shared__ __align__(16) uint8_t shared[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int k = kDown ? p.inter : p.hidden;
  const int ksplit = k_split(k / kStageK);
  const int workers_per_cta = kWarps / ksplit;
  const int worker_in_cta = warp / ksplit, warp_in_worker = warp % ksplit;
  const int worker_threads = ksplit * 32, worker_thread = threadIdx.x - worker_in_cta * worker_threads;
  const int barrier = 1 + worker_in_cta;

  uint8_t* ring = shared + static_cast<size_t>(warp) * kStages * S::kBytes;
  float4* partial = reinterpret_cast<float4*>(shared + kWarps * kStages * S::kBytes);
  uint8_t* grouping_base = shared + kWarps * kStages * S::kBytes + kPartialBytes;
  Grouping g;
  g.scalars = reinterpret_cast<int32_t*>(grouping_base);
  int32_t* flags = g.scalars + 4;  // [kWarps]
  g.counts = flags + kWarps;
  g.touched = g.counts + p.experts;
  g.slot_start = g.touched + p.experts;
  g.chunk_start = g.slot_start + p.experts + 1;
  g.slots = reinterpret_cast<int16_t*>(g.chunk_start + p.experts + 1);

  if constexpr (!kDown) wait_for_previous_grid();
  build_grouping(p, g);
  if constexpr (!kDown) launch_dependents();

  const int touched = g.scalars[0], chunks = g.scalars[1];
  const int tiles = kDown ? p.hidden / kTileRows : 2 * p.inter / kTileRows;
  const int inter_blocks = p.inter / kActGroup;
  const long long units = static_cast<long long>(tiles) * chunks;
  const long long workers = static_cast<long long>(gridDim.x) * workers_per_cta;
  const long long worker = static_cast<long long>(blockIdx.x) * workers_per_cta + worker_in_cta;
  const int u_begin = static_cast<int>(units * worker / workers);
  const int u_end = static_cast<int>(units * (worker + 1) / workers);
  const int k_part = k / ksplit;
  const int k_low = warp_in_worker * k_part;
  const int per_unit = k_part / kStageK;
  const int total = (u_end - u_begin) * per_unit;

  // the ring runs kStages - 1 stages ahead across unit boundaries; fc2 copies its prologue's B, fc1's output, only
  // once fc1 has ended
  const UnitB no_b{nullptr, 0};
  int issue_unit = u_begin;
  Unit issued = decode<kDown>(g, touched, chunks, tiles, min(issue_unit, max(u_end - 1, 0)));
  UnitB issued_b = locate_b<kDown>(p, g, issued);
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < total) {
      const int u = u_begin + s / per_unit;
      if (u != issue_unit) {
        issue_unit = u;
        issued = decode<kDown>(g, touched, chunks, tiles, u);
        issued_b = locate_b<kDown>(p, g, issued);
      }
      const int k0 = k_low + (s % per_unit) * kStageK;
      issue_a<kDown, kStageK>(p, issued, k0, ring + (s % kStages) * S::kBytes);
      issue_b<kDown, kStageK>(p, kDown ? no_b : issued_b, k0, ring + (s % kStages) * S::kBytes);
    }
    commit();
  }
  if constexpr (kDown) {
    wait_for_previous_grid();
    for (int s = 0; s < kStages - 1 && s < total; ++s) {
      const Unit unit = decode<kDown>(g, touched, chunks, tiles, u_begin + s / per_unit);
      issue_b<kDown, kStageK>(p, locate_b<kDown>(p, g, unit), k_low + (s % per_unit) * kStageK,
                              ring + (s % kStages) * S::kBytes);
    }
    commit();
  }

  Unit current = decode<kDown>(g, touched, chunks, tiles, min(u_begin, max(u_end - 1, 0)));
  int scale_row = locate_b<kDown>(p, g, current).scale_row;
  float acc[4];
  int run_key = -1, run_length = 0;

  for (int s = 0; s < total; ++s) {
    const int next = s + kStages - 1;
    if (next < total) {
      const int u = u_begin + next / per_unit;
      if (u != issue_unit) {
        issue_unit = u;
        issued = decode<kDown>(g, touched, chunks, tiles, u);
        issued_b = locate_b<kDown>(p, g, issued);
      }
      const int k0 = k_low + (next % per_unit) * kStageK;
      issue_a<kDown, kStageK>(p, issued, k0, ring + (next % kStages) * S::kBytes);
      issue_b<kDown, kStageK>(p, issued_b, k0, ring + (next % kStages) * S::kBytes);
    }
    commit();
    const int step = s % per_unit;
    if (step == 0) acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;
    // fc2's prologue B sits in one group after the prologue's weights, which a ring deeper than 2 stages outruns
    if (kDown && s < kStages - 2) {
      wait_copies<0>();
    } else {
      wait_copies<kStages - 1>();
    }
    __syncwarp();
    const uint8_t* stage = ring + (s % kStages) * S::kBytes;
    uint32_t scale_b[S::kGroups];
    b_scales<kDown, S::kGroups>(p, stage + S::kBScales + 8 * lane, scale_row + (k_low + step * kStageK) / kActGroup,
                                scale_b);
    consume_stage<kStageK>(stage, scale_b, acc, std::make_integer_sequence<int, S::kBlocks>{});
    __syncwarp();
    if (step != per_unit - 1) continue;

    // the unit's last stage: its sums, its epilogue, and the counter of its block or tile
    if (ksplit == 1) {
      store_unit<kDown>(p, g, current, lane, acc);
      __syncwarp();
    } else {
      partial[warp * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
      worker_barrier(barrier, worker_threads);
      if (worker_thread < 32) {
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int w = 0; w < ksplit; ++w) {
          const float4 part = partial[(worker_in_cta * ksplit + w) * 32 + worker_thread];
          d[0] += part.x;
          d[1] += part.y;
          d[2] += part.z;
          d[3] += part.w;
        }
        store_unit<kDown>(p, g, current, worker_thread, d);
      }
      worker_barrier(barrier, worker_threads);
    }

    const int u = u_begin + s / per_unit;
    const int key = fixup_key<kDown>(current, inter_blocks);
    run_key = key;
    ++run_length;
    bool flush = u + 1 >= u_end;
    if (!flush) flush = fixup_key<kDown>(decode<kDown>(g, touched, chunks, tiles, u + 1), inter_blocks) != key;
    if (flush) {
      int32_t* counter = kDown ? p.tile_counters + run_key : p.block_counters + run_key;
      const int expert_chunks = g.chunk_start[current.index + 1] - g.chunk_start[current.index];
      const int target = kDown ? chunks : (kActGroup / 8) * expert_chunks;
      if (worker_thread == 0) {
        __threadfence();
        const int before = atomicAdd(counter, run_length);
        const int last = before + run_length == target;
        if (last) {
          *counter = 0;
          __threadfence();
        }
        flags[worker_in_cta] = last;
      }
      worker_barrier(barrier, worker_threads);
      if (flags[worker_in_cta]) {
        if constexpr (kDown) {
          sum_tile(p, run_key, worker_thread, worker_threads);
        } else {
          quantise_block(p, g, current.index, run_key % inter_blocks, warp_in_worker, ksplit);
        }
      }
      worker_barrier(barrier, worker_threads);
      run_length = 0;
    }
    if (u + 1 < u_end) {
      current = decode<kDown>(g, touched, chunks, tiles, u + 1);
      scale_row = locate_b<kDown>(p, g, current).scale_row;
    }
  }
  wait_copies<0>();
}

size_t shared_bytes(int stage_k, int stages, int experts, int slots) {
  const int stage = stage_k == kLineK ? Stage<kLineK>::kBytes : Stage<kActGroup>::kBytes;
  const size_t grouping =
      4 * (4 + kWarps) + 4 * (4 * static_cast<size_t>(experts) + 2) + 2 * static_cast<size_t>(slots);
  return static_cast<size_t>(kWarps) * stages * stage + kPartialBytes + ((grouping + 15) & ~15);
}

template <bool kDown, int kStageK, int kStages>
void launch(const Params& p, size_t bytes, int grid, bool pdl, cudaStream_t stream) {
  auto kernel = gemm_kernel<kDown, kStageK, kStages>;
  // why: once a process, at sm_120's opt-in bound; a launch's own bytes decide its occupancy
  static const bool configured = [kernel] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxSharedBytes));
    return true;
  }();
  (void)configured;
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(grid);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = bytes;
  config.stream = stream;
  cudaLaunchAttribute attribute[1];
  attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  config.attrs = attribute;
  config.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, p));
}

// One GEMM's launch at its K: whole-line stages where K is a multiple of 256, half-line otherwise, and a ring of 3
// stages where the block's shared memory holds it beside the grouping, 2 otherwise. Whole-line stages for 8 warps take
// 2 (71,680 bytes), which already keep about 70 KB of reads in flight an SM.
template <bool kDown>
void launch_gemm(const Params& p, int k, int grid, bool pdl, cudaStream_t stream) {
  const int stage_k = k % kLineK == 0 ? kLineK : kActGroup;
  const int slots = p.rows * p.picks;
  const int stages = shared_bytes(stage_k, 3, p.experts, slots) <= kMaxSharedBytes ? 3 : 2;
  const size_t bytes = shared_bytes(stage_k, stages, p.experts, slots);
  TORCH_CHECK(bytes <= kMaxSharedBytes, "the routed experts' grouping of ", slots, " slots over ", p.experts,
              " experts leaves no room for a 2-stage ring in a block's shared memory");
  if (stage_k == kLineK) {
    if (stages == 3) return launch<kDown, kLineK, 3>(p, bytes, grid, pdl, stream);
    return launch<kDown, kLineK, 2>(p, bytes, grid, pdl, stream);
  }
  if (stages == 3) return launch<kDown, kActGroup, 3>(p, bytes, grid, pdl, stream);
  return launch<kDown, kActGroup, 2>(p, bytes, grid, pdl, stream);
}

}  // namespace fused_experts

// The binding's one entry: both launches of a call on torch's current stream, fc2 by programmatic dependent launch
// when `pdl` is set. The binding (`fused_experts.py`) checks the shapes, dtypes and devices; this checks what would
// write out of bounds.
void run(torch::Tensor act, torch::Tensor act_scale, torch::Tensor ids, torch::Tensor weights, torch::Tensor w13,
         torch::Tensor w13_scale, torch::Tensor w2, torch::Tensor w2_scale, torch::Tensor products,
         torch::Tensor down_act, torch::Tensor down_scale, torch::Tensor slot_out, torch::Tensor out,
         torch::Tensor block_counters, torch::Tensor tile_counters, double swiglu_limit, bool weight_in_fc1,
         bool bf16_chain, double amax_floor, int64_t grid, bool pdl) {
  using namespace fused_experts;
  const int64_t rows = ids.size(0), picks = ids.size(1), experts = w13.size(0);
  const int64_t hidden = act.size(1), inter = w13.size(1) / 2, slots = rows * picks;
  TORCH_CHECK(picks >= 1 && picks <= kMaxPicks && slots <= INT16_MAX, "the routed experts take 1 to ", kMaxPicks,
              " picks a row and at most ", INT16_MAX, " slots, not ", picks, " picks over ", rows, " rows");
  TORCH_CHECK(hidden % kActGroup == 0 && inter % kActGroup == 0, "the routed experts take a width and an expert width",
              " that are multiples of ", kActGroup, ", not ", hidden, " and ", inter);
  TORCH_CHECK(act.size(0) == rows && products.numel() == slots * inter && down_act.numel() == slots * inter &&
                  down_scale.numel() == slots * inter / kActGroup && slot_out.numel() == slots * hidden &&
                  out.numel() == rows * hidden && block_counters.numel() == experts * inter / kActGroup &&
                  tile_counters.numel() == hidden / kTileRows,
              "the routed experts' workspaces don't match ", rows, " rows of ", picks, " picks");
  TORCH_CHECK(act_scale.numel() == rows * hidden / kActGroup && weights.numel() == slots,
              "the routed experts' scales or routing weights don't match ", rows, " rows of ", picks, " picks");
  // why: B's 8-byte copies read each row and its scales' word or fp32 pair in place
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(act.data_ptr()) % 8 == 0 &&
                  reinterpret_cast<std::uintptr_t>(act_scale.data_ptr()) % 8 == 0,
              "the routed experts' input rows and their scales must start 8-byte aligned");
  const c10::cuda::CUDAGuard guard(act.device());
  Params p = {};
  p.act = act.data_ptr<uint8_t>();
  p.act_scale = act_scale.data_ptr();
  p.act_scale_fp32 = act_scale.scalar_type() == torch::kFloat32;
  p.ids = ids.data_ptr<int32_t>();
  p.weights = weights.data_ptr<float>();
  p.rows = static_cast<int>(rows);
  p.picks = static_cast<int>(picks);
  p.experts = static_cast<int>(experts);
  p.hidden = static_cast<int>(hidden);
  p.inter = static_cast<int>(inter);
  p.w13 = w13.data_ptr<uint8_t>();
  p.w13_scale = w13_scale.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.w2_scale = w2_scale.data_ptr<uint8_t>();
  p.products = reinterpret_cast<__nv_bfloat16*>(products.data_ptr());
  p.down_act = down_act.data_ptr<uint8_t>();
  p.down_scale = down_scale.data_ptr<uint8_t>();
  p.slot_out = reinterpret_cast<__nv_bfloat16*>(slot_out.data_ptr());
  p.out = out.data_ptr();
  p.block_counters = block_counters.data_ptr<int32_t>();
  p.tile_counters = tile_counters.data_ptr<int32_t>();
  p.swiglu_limit = static_cast<float>(swiglu_limit);
  p.weight_in_fc1 = weight_in_fc1;
  p.bf16_chain = bf16_chain;
  p.amax_floor = static_cast<float>(amax_floor);
  p.out_bf16 = out.scalar_type() == torch::kBFloat16;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_gemm<false>(p, p.hidden, static_cast<int>(grid), pdl, stream);
  launch_gemm<true>(p, p.inter, static_cast<int>(grid), pdl, stream);
}
