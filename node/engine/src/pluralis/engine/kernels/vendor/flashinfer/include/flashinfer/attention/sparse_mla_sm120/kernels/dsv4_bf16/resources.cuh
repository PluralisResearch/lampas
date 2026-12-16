// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Modified 2026 by Pluralis Research: the shared memory of the DSV4 bf16-math
// decode kernel (dsv4_bf16/decode.cuh), derived from fp8_decode/resources.cuh.
#pragma once

#include "../../compute/tile_traits.cuh"
#include "../../model/kv_cache_traits.cuh"
#include "../fp8_decode/resources.cuh"

namespace flashinfer::sparse_mla_sm120 {

// The fp8 decode kernel's KV double buffer, footer scales and rope rows, with
// q staged in bf16 and the probabilities kept in bf16. The fp8 kernel's q
// quantisation (e4m3 q, per-tile scales) and its probability quantisation
// buffers (per-group head scales, e4m3 weights) are gone.
struct Dsv4Bf16DecodeSharedLayout {
  using KV = KVCacheTraits<ModelType::DSV4>;
  using Cfg = DecodeTileCfg<ModelType::DSV4>;

  // P is [HPB][P_STRIDE] bf16; the 8-element pad puts ldmatrix's eight rows
  // in eight distinct bank groups (a 128 B row pitch would put all eight in one).
  static constexpr int P_STRIDE = Cfg::BI + 8;

  static constexpr size_t SMEM_Q_ROPE = HPB * KV::D_ROPE * sizeof(bf16);
  static constexpr size_t SMEM_Q_BF16 = HPB * KV::Q_NOPE_BF16_STRIDE * sizeof(bf16);
  static constexpr size_t SMEM_KV_FP8_BUF = Cfg::BI * KV::KV_SMEM_STRIDE;
  static constexpr size_t SMEM_KV_SC_BUF = Cfg::BI * KV::SCALE_BYTES_PER_TOKEN;
  static constexpr size_t SMEM_KV_ROPE_BUF = Cfg::BI * KV::D_ROPE * sizeof(bf16);
  static constexpr size_t SMEM_MBAR_PAIR = 2 * sizeof(uint64_t);
  static constexpr size_t SMEM_REDUCE = 2 * Cfg::N_WARPS * HPB * sizeof(float);
  static constexpr size_t SMEM_P = HPB * P_STRIDE * sizeof(bf16);

  static constexpr size_t OFF_Q_ROPE = 0;
  static constexpr size_t OFF_Q_BF16 = OFF_Q_ROPE + SMEM_Q_ROPE;
  static constexpr size_t OFF_KV_FP8 = OFF_Q_BF16 + SMEM_Q_BF16;
  static constexpr size_t OFF_KV_SC = OFF_KV_FP8 + Cfg::KV_BUF_COUNT * SMEM_KV_FP8_BUF;
  static constexpr size_t OFF_KV_ROPE = OFF_KV_SC + Cfg::KV_BUF_COUNT * SMEM_KV_SC_BUF;
  static constexpr size_t OFF_MBAR_FULL = OFF_KV_ROPE + Cfg::KV_BUF_COUNT * SMEM_KV_ROPE_BUF;
  static constexpr size_t OFF_MBAR_EMPTY = OFF_MBAR_FULL + SMEM_MBAR_PAIR;
  static constexpr size_t OFF_REDUCE = OFF_MBAR_EMPTY + SMEM_MBAR_PAIR;
  static constexpr size_t OFF_P = OFF_REDUCE + SMEM_REDUCE;
  static constexpr size_t TOTAL_BYTES = OFF_P + SMEM_P;

  // cp.async.bulk needs 16 B aligned destinations, ldmatrix 16 B aligned rows,
  // mbarriers 8 B.
  static_assert(OFF_Q_BF16 % 16 == 0 && (KV::Q_NOPE_BF16_STRIDE * sizeof(bf16)) % 16 == 0);
  static_assert(OFF_KV_FP8 % 16 == 0 && KV::KV_SMEM_STRIDE % 16 == 0);
  static_assert(OFF_KV_SC % 8 == 0 && OFF_KV_ROPE % 16 == 0 && OFF_MBAR_FULL % 16 == 0);
  static_assert(OFF_P % 16 == 0 && (P_STRIDE * sizeof(bf16)) % 16 == 0);
  // sm_120's per-block opt-in limit
  static_assert(TOTAL_BYTES <= 101376, "the bf16 decode layout must fit one block's shared memory");

  char* base;

  __device__ static Dsv4Bf16DecodeSharedLayout init(char* base) {
    return Dsv4Bf16DecodeSharedLayout{base};
  }
  __device__ __forceinline__ bf16* q_rope() const {
    return reinterpret_cast<bf16*>(base + OFF_Q_ROPE);
  }
  __device__ __forceinline__ bf16* q_bf16() const {
    return reinterpret_cast<bf16*>(base + OFF_Q_BF16);
  }
  __device__ __forceinline__ uint8_t* kv_fp8(int i) const {
    return reinterpret_cast<uint8_t*>(base + OFF_KV_FP8 + i * SMEM_KV_FP8_BUF);
  }
  __device__ __forceinline__ uint8_t* kv_sc(int i) const {
    return reinterpret_cast<uint8_t*>(base + OFF_KV_SC + i * SMEM_KV_SC_BUF);
  }
  __device__ __forceinline__ bf16* kv_rope(int i) const {
    return reinterpret_cast<bf16*>(base + OFF_KV_ROPE + i * SMEM_KV_ROPE_BUF);
  }
  __device__ __forceinline__ uint64_t* mbar_full(int i) const {
    return reinterpret_cast<uint64_t*>(base + OFF_MBAR_FULL) + i;
  }
  __device__ __forceinline__ uint64_t* mbar_empty(int i) const {
    return reinterpret_cast<uint64_t*>(base + OFF_MBAR_EMPTY) + i;
  }
  __device__ __forceinline__ float* warp_max() const {
    return reinterpret_cast<float*>(base + OFF_REDUCE);
  }
  __device__ __forceinline__ float* warp_sum() const { return warp_max() + Cfg::N_WARPS * HPB; }
  __device__ __forceinline__ bf16* p() const { return reinterpret_cast<bf16*>(base + OFF_P); }
};

}  // namespace flashinfer::sparse_mla_sm120
