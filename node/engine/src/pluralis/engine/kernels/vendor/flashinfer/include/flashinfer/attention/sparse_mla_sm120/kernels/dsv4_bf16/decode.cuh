// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Modified 2026 by Pluralis Research: a bf16-math variant of the DSV4 sparse
// MLA decode kernel in fp8_decode/decode.cuh. The IO warp, its cp.async.bulk
// gather of the 584 B fp8 records, the double buffer, the split-K grid and the
// merge are the fp8 kernel's. The math differs in two places:
//   - q stays bf16. The nope scores are bf16 MMAs whose K fragments are the
//     cache's e4m3 bytes times their UE8M0 scale, converted to bf16 (exact:
//     e4m3 carries 3 mantissa bits and the scale is a power of two).
//   - the probabilities stay bf16. The nope value product is a bf16 MMA over
//     the same converted fragments, with no e4m3 quantisation of P.
// Accumulation is fp32 throughout, as in the fp8 kernel.

#pragma once

#include "../../arch/cp_async.cuh"
#include "../../arch/matrix_memory.cuh"
#include "../../arch/mma_sm120.cuh"
#include "../../common/zero_row.cuh"
#include "../../compute/online_softmax.cuh"
#include "../../compute/q_stage.cuh"
#include "../../compute/warp_tiles.cuh"
#include "../../execution/attention_params.cuh"
#include "../../model/kv_cache_traits.cuh"
#include "../../model/scale_convert.cuh"
#include "../../pipeline/staged_pipeline.cuh"
#include "resources.cuh"

namespace flashinfer::sparse_mla_sm120 {

// Two e4m3 values (low byte first) times their power-of-two scales, as the
// bf16x2 an MMA fragment register holds (low half first).
__device__ __forceinline__ uint32_t dsv4_bf16x2_from_e4m3x2(uint32_t pair, float scale_lo,
                                                            float scale_hi) {
  uint32_t f16x2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(static_cast<uint16_t>(pair)));
  const __half2 h = *reinterpret_cast<const __half2*>(&f16x2);
  const float lo = __low2float(h) * scale_lo;
  const float hi = __high2float(h) * scale_hi;
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
  return out;
}

// Group `group`'s UE8M0 scale out of a candidate's 8 B footer row, as fp32.
__device__ __forceinline__ float dsv4_group_scale(uint64_t row, int group) {
  return fp32_from_exponent_byte(static_cast<uint8_t>(row >> (8 * group)));
}

// The fp8 kernel's DSV4 signature, so decode_launch.cuh can select either.
template <int NUM_HEADS>
__global__ void __launch_bounds__(DecodeTileCfg<ModelType::DSV4>::BASE_BLOCK_THREADS)
    sparse_mla_decode_dsv4_bf16_kernel(
        const bf16* __restrict__ Q, const uint8_t* __restrict__ KV_cache,
        const int32_t* __restrict__ indices, bf16* __restrict__ mid_out,
        float* __restrict__ mid_lse, const int* __restrict__ topk_length_ptr,
        const uint8_t* __restrict__ extra_KV_cache, const int32_t* __restrict__ extra_indices,
        const int* __restrict__ extra_topk_length_ptr, int extra_topk, int pbs_extra,
        size_t extra_page_stride_bytes, int num_tokens, int num_heads, int topk,
        int scratch_split_stride, int chunks_per_block, float sm_scale, size_t page_stride_bytes,
        size_t indices_stride_elems, size_t extra_indices_stride_elems, Dsv4PageDivisors pages) {
  constexpr ModelType MT = ModelType::DSV4;
  using KV = KVCacheTraits<MT>;
  using Cfg = DecodeTileCfg<MT>;
  using Layout = Dsv4Bf16DecodeSharedLayout;
  constexpr int D_NOPE = KV::D_NOPE;                                // 448
  constexpr int D_ROPE_C = KV::D_ROPE;                              // 64
  constexpr int D_QK = KV::D_QK;                                    // 512
  constexpr int D_V_C = KV::D_V;                                    // 512
  constexpr int QUANT_TILE = KV::QUANT_TILE;                        // 64
  constexpr int KV_SMEM_STRIDE = KV::KV_SMEM_STRIDE;                // 464
  constexpr int SCALE_BYTES_PER_TOKEN = KV::SCALE_BYTES_PER_TOKEN;  // 8
  constexpr int IO_STRIDE = D_NOPE + D_ROPE_C * 2;
  using CacheLayout = FooterScaleLayout<IO_STRIDE, SCALE_BYTES_PER_TOKEN>;
  static_assert(KV::V_HAS_ROPE && D_V_C == D_NOPE + D_ROPE_C);
  static_assert(!KV::SCALE_IN_KV_SMEM && SCALE_BYTES_PER_TOKEN == sizeof(uint64_t));
  static_assert(Cfg::XV_FOLD == 1 && Cfg::QK_N_TILES == 1 && !Cfg::HAS_WINDOW);
  const int pbs = int(uint32_t(pages.main));

  constexpr bool RUNTIME_H = (NUM_HEADS == 0);
  constexpr int VALID_HPB = RUNTIME_H ? HPB : ((NUM_HEADS < HPB) ? NUM_HEADS : HPB);

  const int t_idx = blockIdx.x;
  const int h_block_idx = blockIdx.y;
  const int split_idx = blockIdx.z;
  if (t_idx >= num_tokens) return;

  const int h_start = h_block_idx * HPB;
  const int q_heads = RUNTIME_H ? num_heads : NUM_HEADS;
  const int mid_heads = RUNTIME_H ? (int)gridDim.y * HPB : NUM_HEADS;
  const int valid_h = RUNTIME_H ? min(num_heads - h_start, HPB) : VALID_HPB;
  int topk_len = topk_length_ptr ? __ldg(topk_length_ptr + t_idx) : topk;
  topk_len = topk_len < 0 ? 0 : (topk_len > topk ? topk : topk_len);
  int extra_topk_len =
      (extra_KV_cache != nullptr)
          ? (extra_topk_length_ptr ? __ldg(extra_topk_length_ptr + t_idx) : extra_topk)
          : 0;
  extra_topk_len =
      extra_topk_len < 0 ? 0 : (extra_topk_len > extra_topk ? extra_topk : extra_topk_len);

  const int num_orig_chunks = (topk_len + Cfg::BI - 1) / Cfg::BI;
  const int num_extra_chunks = (extra_topk_len + Cfg::BI - 1) / Cfg::BI;
  const int num_chunks_total = num_orig_chunks + num_extra_chunks;
  const int chunk_lo = split_idx * chunks_per_block;
  const int chunk_hi = min(chunk_lo + chunks_per_block, num_chunks_total);

  const int warp_id = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const bool is_io = (warp_id >= Cfg::N_WARPS);

  if (chunk_lo >= num_chunks_total) {
    if (!is_io && threadIdx.x < valid_h) {
      const int h = h_start + threadIdx.x;
      const size_t lse_off = (size_t)t_idx * mid_heads * scratch_split_stride +
                             (size_t)h * scratch_split_stride + split_idx;
      mid_lse[lse_off] = -1e30f;
    }
    return;
  }

  constexpr int N_V_CHUNKS = D_NOPE / QUANT_TILE;              // 7
  constexpr int ROPE_DIMS_PER_WARP = D_ROPE_C / Cfg::N_WARPS;  // 8
  static_assert(ROPE_DIMS_PER_WARP == 8, "one rope n-tile a warp");
  constexpr int P_STRIDE = Layout::P_STRIDE;

  extern __shared__ __align__(16) char smem_raw[];
  auto sm = Layout::init(smem_raw);
  const int32_t* idx_base = indices + (size_t)t_idx * indices_stride_elems;

  using Ring = flashinfer::sparse_mla_sm120::pipeline::AsyncRing<Cfg::KV_BUF_COUNT>;
  if (threadIdx.x == 0) {
    Ring::init(sm.mbar_full(0), sm.mbar_empty(0));
  }
  __syncthreads();

  constexpr uint32_t BULK_NOPE_BYTES = (uint32_t)KV::KV_SMEM_COPY_BYTES;    // 448
  constexpr uint32_t BULK_ROPE_BYTES = (uint32_t)D_ROPE_C * sizeof(bf16);  // 128
  constexpr uint32_t BULK_TX_BYTES = (uint32_t)Cfg::BI * (BULK_NOPE_BYTES + BULK_ROPE_BYTES);

  // The fp8 kernel's IO gather for the footer layout, unchanged.
  auto issue_gather = [&](int gather_chunk_idx, int buf) {
    const bool is_extra = (gather_chunk_idx >= num_orig_chunks);
    const int chunk_in_section = is_extra ? (gather_chunk_idx - num_orig_chunks) : gather_chunk_idx;
    const int section_len = is_extra ? extra_topk_len : topk_len;
    const int g_start = chunk_in_section * Cfg::CAND_WINDOW;
    const int g_end = min(g_start + Cfg::CAND_WINDOW, section_len);
    const int32_t* section_idx_base =
        is_extra ? (extra_indices + (size_t)t_idx * extra_indices_stride_elems) : idx_base;
    const uint8_t* section_kv = is_extra ? extra_KV_cache : KV_cache;
    const size_t section_stride = is_extra ? extra_page_stride_bytes : page_stride_bytes;
    const int section_pbs = is_extra ? pbs_extra : pbs;
    auto page_index = [&](int idx) {
      return int(uint32_t(idx) / (is_extra ? pages.extra : pages.main));
    };
    uint8_t* kv_fp8_dst = sm.kv_fp8(buf);
    bf16* kv_rope_dst = sm.kv_rope(buf);

    constexpr int EPW = Cfg::BI / Cfg::IO_THREADS;
    static_assert(Cfg::BI % Cfg::IO_THREADS == 0, "IO lanes must split BI evenly");
    int idx_raw[EPW];
#pragma unroll
    for (int e = 0; e < EPW; e++) {
      const int cand_pos = g_start + e * Cfg::IO_THREADS + lane;
      idx_raw[e] = (cand_pos < g_end) ? section_idx_base[cand_pos] : -1;
    }

    uint8_t* kv_sc_dst = sm.kv_sc(buf);
    uint64_t scale_word[EPW];
#pragma unroll
    for (int e = 0; e < EPW; e++) {
      scale_word[e] = 0;
      if (idx_raw[e] >= 0) {
        const int idx = idx_raw[e];
        const int block_idx_g = page_index(idx);
        const int local_idx_g = idx - block_idx_g * section_pbs;
        const uint8_t* scale_base = section_kv + (size_t)block_idx_g * section_stride +
                                    CacheLayout::scale_offset(size_t(section_pbs),
                                                              size_t(local_idx_g));
        scale_word[e] = __ldg(reinterpret_cast<const uint64_t*>(scale_base));
      }
    }
#pragma unroll
    for (int e = 0; e < EPW; e++) {
      *reinterpret_cast<uint64_t*>(kv_sc_dst + (size_t)(e * Cfg::IO_THREADS + lane) *
                                                   SCALE_BYTES_PER_TOKEN) = scale_word[e];
    }
    __threadfence_block();

    if (lane == 0) {
      pipeline::BulkReady::expect(sm.mbar_full(buf), BULK_TX_BYTES);
    }

#pragma unroll
    for (int e = 0; e < EPW; e++) {
      const int entry_idx = e * Cfg::IO_THREADS + lane;
      const bool valid = idx_raw[e] >= 0;
      const int idx = valid ? idx_raw[e] : 0;
      const int block_idx_g = page_index(idx);
      const int local_idx_g = idx - block_idx_g * section_pbs;
      const uint8_t* data_base = section_kv + (size_t)block_idx_g * section_stride +
                                 CacheLayout::data_offset(size_t(local_idx_g));
      data_base = valid ? data_base : sparse_mla_zero_row;
      static_assert(BULK_NOPE_BYTES + BULK_ROPE_BYTES <= SPARSE_MLA_ZERO_ROW_BYTES);
      cp_async_bulk_g2s(kv_fp8_dst + (size_t)entry_idx * KV_SMEM_STRIDE, data_base,
                        BULK_NOPE_BYTES, sm.mbar_full(buf));
      cp_async_bulk_g2s(kv_rope_dst + (size_t)entry_idx * D_ROPE_C, data_base + D_NOPE,
                        BULK_ROPE_BYTES, sm.mbar_full(buf));
    }
  };

  if (is_io) {
    uint32_t prod_phase = 1;
    int prod_idx = 0;
    for (int chunk_idx = chunk_lo; chunk_idx < chunk_hi; ++chunk_idx) {
      const int buf = (chunk_idx - chunk_lo) & 1;
      Ring::Free::wait(sm.mbar_empty(prod_idx), prod_phase);
      issue_gather(chunk_idx, buf);
      Ring::advance(prod_idx, prod_phase);
    }
    return;
  }

  // ── Math warps ─────────────────────────────────────────────────
  const int gid = lane >> 2;
  const int tid = lane & 3;

  // Stage 0: q in bf16 (bar 2 over the math threads; rows past valid_h zeroed).
  const bf16* q_base = Q + (size_t)t_idx * q_heads * D_QK + (size_t)h_start * D_QK;
  load_q_bf16_to_smem<MT, Cfg::MATH_THREADS>(sm.q_bf16(), sm.q_rope(), q_base, valid_h);

  // acc_nope[vc]: this warp's 8 value dims of group vc (vc * 64 + warp * 8 + n).
  float acc_nope[N_V_CHUNKS][4] = {};
  float acc_rope[4] = {};
  float global_max[2] = {-1e30f, -1e30f};
  float global_sum[2] = {0.f, 0.f};

  uint32_t cons_phase = 0;
  int cons_idx = 0;
  const int warp_first_cand = warp_id * Cfg::ENTRIES_PER_WARP;

  for (int chunk_idx = chunk_lo; chunk_idx < chunk_hi; ++chunk_idx) {
    const int buf = (chunk_idx - chunk_lo) & 1;
    const bool is_extra_chunk = (chunk_idx >= num_orig_chunks);
    const int chunk_in_section = is_extra_chunk ? (chunk_idx - num_orig_chunks) : chunk_idx;
    const int section_len = is_extra_chunk ? extra_topk_len : topk_len;
    const int split_cand_start = chunk_in_section * Cfg::CAND_WINDOW;
    const int split_cand_end = min(split_cand_start + Cfg::CAND_WINDOW, section_len);

    Ring::Ready::wait(sm.mbar_full(cons_idx), cons_phase);
    // mbarrier.try_wait has no fence: a CTA-wide acquire before reading smem.
    bar_sync_t<Cfg::MATH_BARRIER, Cfg::MATH_THREADS>();

    const uint8_t* sm_kv_fp8 = sm.kv_fp8(buf);
    const uint8_t* sm_kv_sc = sm.kv_sc(buf);
    const bf16* sm_kv_rope = sm.kv_rope(buf);

    // ── QK: nope in bf16 from the fp8 rows, then rope ──────────────
    float qk[1][4] = {};
    qk_bf16_from_fp8_nope_16x8<KV>(
        qk, sm.q_bf16(), 0, sm_kv_fp8 + (size_t)(warp_first_cand + gid) * KV_SMEM_STRIDE,
        sm_kv_sc + (size_t)(warp_first_cand + gid) * SCALE_BYTES_PER_TOKEN, lane);
#pragma unroll
    for (int ks = 0; ks < D_ROPE_C / 16; ks++) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_load_A_bf16(a0, a1, a2, a3, sm.q_rope() + ks * 16, D_ROPE_C, lane);
      const bf16* kv_rope_row = sm_kv_rope + (size_t)(warp_first_cand + gid) * D_ROPE_C + ks * 16;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kv_rope_row + tid * 2);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kv_rope_row + tid * 2 + 8);
      MmaBf16Result r =
          mma_bf16_m16n8k16(a0, a1, a2, a3, b0, b1, qk[0][0], qk[0][1], qk[0][2], qk[0][3]);
      qk[0][0] = r.d0;
      qk[0][1] = r.d1;
      qk[0][2] = r.d2;
      qk[0][3] = r.d3;
    }

    // Mask, scale, softmax: the fp8 kernel's, unchanged.
    const int32_t* section_idx_base =
        is_extra_chunk ? (extra_indices + (size_t)t_idx * extra_indices_stride_elems) : idx_base;
    bool valid_candidate[2];
    {
      const int c0 = warp_first_cand + tid * 2;
      const int abs_c0 = c0 + split_cand_start;
      const int abs_c1 = abs_c0 + 1;
      const int idx0 = (abs_c0 < section_len) ? section_idx_base[abs_c0] : -1;
      const int idx1 = (abs_c1 < section_len) ? section_idx_base[abs_c1] : -1;
      valid_candidate[0] = abs_c0 < split_cand_end && idx0 >= 0;
      valid_candidate[1] = abs_c1 < split_cand_end && idx1 >= 0;
      qk[0][0] = valid_candidate[0] ? qk[0][0] * (sm_scale * LOG2E) : -1e30f;
      qk[0][1] = valid_candidate[1] ? qk[0][1] * (sm_scale * LOG2E) : -1e30f;
      qk[0][2] = valid_candidate[0] ? qk[0][2] * (sm_scale * LOG2E) : -1e30f;
      qk[0][3] = valid_candidate[1] ? qk[0][3] * (sm_scale * LOG2E) : -1e30f;
    }

    float local_max[2] = {fmaxf(qk[0][0], qk[0][1]), fmaxf(qk[0][2], qk[0][3])};
#pragma unroll
    for (int s = 2; s >= 1; s >>= 1) {
      local_max[0] = fmaxf(local_max[0], __shfl_xor_sync(0xffffffff, local_max[0], s));
      local_max[1] = fmaxf(local_max[1], __shfl_xor_sync(0xffffffff, local_max[1], s));
    }
    float p[4];
    p[0] = valid_candidate[0] ? exp2f(qk[0][0] - local_max[0]) : 0.f;
    p[1] = valid_candidate[1] ? exp2f(qk[0][1] - local_max[0]) : 0.f;
    p[2] = valid_candidate[0] ? exp2f(qk[0][2] - local_max[1]) : 0.f;
    p[3] = valid_candidate[1] ? exp2f(qk[0][3] - local_max[1]) : 0.f;
    float local_sum[2] = {p[0] + p[1], p[2] + p[3]};
#pragma unroll
    for (int s = 2; s >= 1; s >>= 1) {
      local_sum[0] += __shfl_xor_sync(0xffffffff, local_sum[0], s);
      local_sum[1] += __shfl_xor_sync(0xffffffff, local_sum[1], s);
    }

    if (tid == 0) {
      sm.warp_max()[warp_id * HPB + gid] = local_max[0];
      sm.warp_max()[warp_id * HPB + gid + 8] = local_max[1];
      sm.warp_sum()[warp_id * HPB + gid] = local_sum[0];
      sm.warp_sum()[warp_id * HPB + gid + 8] = local_sum[1];
    }
    bar_sync_t<Cfg::MATH_BARRIER, Cfg::MATH_THREADS>();
    if (threadIdx.x < VALID_HPB) {
      const int h = threadIdx.x;
      float wmax[Cfg::N_WARPS], wsum[Cfg::N_WARPS];
#pragma unroll
      for (int w = 0; w < Cfg::N_WARPS; w++) {
        wmax[w] = sm.warp_max()[w * HPB + h];
        wsum[w] = sm.warp_sum()[w * HPB + h];
      }
      float bmax = -1e30f;
#pragma unroll
      for (int w = 0; w < Cfg::N_WARPS; w++) bmax = fmaxf(bmax, wmax[w]);
      float bsum = 0.f;
#pragma unroll
      for (int w = 0; w < Cfg::N_WARPS; w++) bsum += wsum[w] * exp2f(wmax[w] - bmax);
      sm.warp_max()[h] = bmax;
      sm.warp_sum()[h] = bsum;
    }
    bar_sync_t<Cfg::MATH_BARRIER, Cfg::MATH_THREADS>();

    const float block_local_max0 = sm.warp_max()[gid];
    const float block_local_max1 = sm.warp_max()[gid + 8];
    const float block_local_sum0 = sm.warp_sum()[gid];
    const float block_local_sum1 = sm.warp_sum()[gid + 8];

    const float new_gmax0 = fmaxf(global_max[0], block_local_max0);
    const float new_gmax1 = fmaxf(global_max[1], block_local_max1);
    const float alpha0 = (global_max[0] > -1e29f) ? exp2f(global_max[0] - new_gmax0) : 0.f;
    const float alpha1 = (global_max[1] > -1e29f) ? exp2f(global_max[1] - new_gmax1) : 0.f;
    const float block_rescale0 = exp2f(block_local_max0 - new_gmax0);
    const float block_rescale1 = exp2f(block_local_max1 - new_gmax1);
    const float warp_rescale0 = exp2f(local_max[0] - new_gmax0);
    const float warp_rescale1 = exp2f(local_max[1] - new_gmax1);

    if (chunk_idx > chunk_lo) {
#pragma unroll
      for (int vc = 0; vc < N_V_CHUNKS; vc++) {
        acc_nope[vc][0] *= alpha0;
        acc_nope[vc][1] *= alpha0;
        acc_nope[vc][2] *= alpha1;
        acc_nope[vc][3] *= alpha1;
      }
      acc_rope[0] *= alpha0;
      acc_rope[1] *= alpha0;
      acc_rope[2] *= alpha1;
      acc_rope[3] *= alpha1;
      global_sum[0] = global_sum[0] * alpha0 + block_local_sum0 * block_rescale0;
      global_sum[1] = global_sum[1] * alpha1 + block_local_sum1 * block_rescale1;
    } else {
      global_sum[0] = block_local_sum0 * block_rescale0;
      global_sum[1] = block_local_sum1 * block_rescale1;
    }
    global_max[0] = new_gmax0;
    global_max[1] = new_gmax1;

    // P in the global max frame, stored once in bf16 for every value product.
    bf16* sm_p = sm.p();
    {
      const int c0 = warp_first_cand + tid * 2;
      *reinterpret_cast<__nv_bfloat162*>(sm_p + gid * P_STRIDE + c0) =
          __floats2bfloat162_rn(p[0] * warp_rescale0, p[1] * warp_rescale0);
      *reinterpret_cast<__nv_bfloat162*>(sm_p + (gid + 8) * P_STRIDE + c0) =
          __floats2bfloat162_rn(p[2] * warp_rescale1, p[3] * warp_rescale1);
    }
    bar_sync_t<Cfg::MATH_BARRIER, Cfg::MATH_THREADS>();

    // ── PV: nope from the fp8 rows in bf16, then rope ─────────────
    // Fragment B[k][n] is candidate k's value at dim n; this lane holds
    // candidates c0, c0 + 1 (b0) and c0 + 8, c0 + 9 (b1) at dim n = gid.
    {
      const int nope_col = warp_id * 8 + gid;
      const int rope_col = warp_id * ROPE_DIMS_PER_WARP + gid;
#pragma unroll
      for (int ks = 0; ks < Cfg::BI / 16; ks++) {
        uint32_t a0, a1, a2, a3;
        ldmatrix_load_A_bf16(a0, a1, a2, a3, sm_p + ks * 16, P_STRIDE, lane);
        const int c0 = ks * 16 + tid * 2;
        const uint8_t* v = sm_kv_fp8 + (size_t)c0 * KV_SMEM_STRIDE + nope_col;
        const uint64_t* sc =
            reinterpret_cast<const uint64_t*>(sm_kv_sc + (size_t)c0 * SCALE_BYTES_PER_TOKEN);
        const uint64_t sc0 = sc[0], sc1 = sc[1], sc8 = sc[8], sc9 = sc[9];
#pragma unroll
        for (int vc = 0; vc < N_V_CHUNKS; vc++) {
          const int off = vc * QUANT_TILE;
          const uint32_t e01 =
              uint32_t(v[off]) | (uint32_t(v[off + KV_SMEM_STRIDE]) << 8);
          const uint32_t e89 = uint32_t(v[off + 8 * KV_SMEM_STRIDE]) |
                               (uint32_t(v[off + 9 * KV_SMEM_STRIDE]) << 8);
          const uint32_t b0 = dsv4_bf16x2_from_e4m3x2(e01, dsv4_group_scale(sc0, vc),
                                                      dsv4_group_scale(sc1, vc));
          const uint32_t b1 = dsv4_bf16x2_from_e4m3x2(e89, dsv4_group_scale(sc8, vc),
                                                      dsv4_group_scale(sc9, vc));
          MmaBf16Result r = mma_bf16_m16n8k16(a0, a1, a2, a3, b0, b1, acc_nope[vc][0],
                                              acc_nope[vc][1], acc_nope[vc][2], acc_nope[vc][3]);
          acc_nope[vc][0] = r.d0;
          acc_nope[vc][1] = r.d1;
          acc_nope[vc][2] = r.d2;
          acc_nope[vc][3] = r.d3;
        }
        const uint16_t* rope = reinterpret_cast<const uint16_t*>(sm_kv_rope) +
                               (size_t)c0 * D_ROPE_C + rope_col;
        const uint32_t b0 = uint32_t(rope[0]) | (uint32_t(rope[D_ROPE_C]) << 16);
        const uint32_t b1 = uint32_t(rope[8 * D_ROPE_C]) | (uint32_t(rope[9 * D_ROPE_C]) << 16);
        MmaBf16Result r = mma_bf16_m16n8k16(a0, a1, a2, a3, b0, b1, acc_rope[0], acc_rope[1],
                                            acc_rope[2], acc_rope[3]);
        acc_rope[0] = r.d0;
        acc_rope[1] = r.d1;
        acc_rope[2] = r.d2;
        acc_rope[3] = r.d3;
      }
    }

    // P, the reduce buffers and this KV slot are reused next chunk: every math
    // warp is done reading them before the slot goes back to IO.
    bar_sync_t<Cfg::MATH_BARRIER, Cfg::MATH_THREADS>();
    if (threadIdx.x == 0) {
      Ring::Free::publish(sm.mbar_empty(cons_idx));
    }
    Ring::advance(cons_idx, cons_phase);
  }  // chunk loop

  // ── Per-split partial output and LSE: the fp8 kernel's writeback ───
  const float inv_g0 = (global_sum[0] > 0.f) ? (1.f / global_sum[0]) : 0.f;
  const float inv_g1 = (global_sum[1] > 0.f) ? (1.f / global_sum[1]) : 0.f;
  const size_t mid_o_base =
      ((size_t)t_idx * mid_heads + h_start) * (size_t)scratch_split_stride * D_V_C +
      (size_t)split_idx * D_V_C;
#pragma unroll
  for (int vc = 0; vc < N_V_CHUNKS; vc++) {
    const int d0 = vc * QUANT_TILE + warp_id * 8 + tid * 2;
    const __nv_bfloat162 pair_lo =
        __floats2bfloat162_rn(acc_nope[vc][0] * inv_g0, acc_nope[vc][1] * inv_g0);
    const __nv_bfloat162 pair_hi =
        __floats2bfloat162_rn(acc_nope[vc][2] * inv_g1, acc_nope[vc][3] * inv_g1);
    *reinterpret_cast<__nv_bfloat162*>(
        &mid_out[mid_o_base + (size_t)gid * scratch_split_stride * D_V_C + d0]) = pair_lo;
    if constexpr (VALID_HPB > 8) {
      *reinterpret_cast<__nv_bfloat162*>(
          &mid_out[mid_o_base + (size_t)(gid + 8) * scratch_split_stride * D_V_C + d0]) = pair_hi;
    }
  }
  {
    const int d0 = D_NOPE + warp_id * ROPE_DIMS_PER_WARP + tid * 2;
    const __nv_bfloat162 pair_lo =
        __floats2bfloat162_rn(acc_rope[0] * inv_g0, acc_rope[1] * inv_g0);
    const __nv_bfloat162 pair_hi =
        __floats2bfloat162_rn(acc_rope[2] * inv_g1, acc_rope[3] * inv_g1);
    *reinterpret_cast<__nv_bfloat162*>(
        &mid_out[mid_o_base + (size_t)gid * scratch_split_stride * D_V_C + d0]) = pair_lo;
    if constexpr (VALID_HPB > 8) {
      *reinterpret_cast<__nv_bfloat162*>(
          &mid_out[mid_o_base + (size_t)(gid + 8) * scratch_split_stride * D_V_C + d0]) = pair_hi;
    }
  }
  if (warp_id == 0 && tid == 0) {
    const float lse0 = (global_sum[0] > 0.f) ? (log2f(global_sum[0]) + global_max[0]) : -1e30f;
    const float lse1 = (global_sum[1] > 0.f) ? (log2f(global_sum[1]) + global_max[1]) : -1e30f;
    const size_t lse_base =
        (size_t)t_idx * mid_heads * scratch_split_stride + (size_t)h_start * scratch_split_stride;
    mid_lse[lse_base + (size_t)gid * scratch_split_stride + split_idx] = lse0;
    if constexpr (VALID_HPB > 8) {
      mid_lse[lse_base + (size_t)(gid + 8) * scratch_split_stride + split_idx] = lse1;
    }
  }
}

}  // namespace flashinfer::sparse_mla_sm120
