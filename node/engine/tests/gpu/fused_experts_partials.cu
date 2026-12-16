// A probe of the fused routed experts' block-scaled MMA for the gpu test ROUTED-5 (`test_fused_experts.py`). The
// test builds it after `fused_experts.cu` in one translation unit, so it runs fc2's own stage copies (`issue_a`,
// `issue_b`), B scale read (`b_scales`) and block sum (`consume_block`) on one whole-line stage of 16 weight rows by
// 256 K and 8 activation rows, and keeps each 32 block's partial in fp32, every block from a zero sum.

namespace fused_experts {

// One 32 block of the ready stage from a zero sum into out [tiles, blocks, 32 lanes] of the lane's four MMA results.
template <int kBlock>
__device__ __forceinline__ void store_partial(const uint8_t* stage, const uint32_t* scale_b, float4* out) {
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  consume_block<kLineK, kBlock>(stage, scale_b, acc);
  const int at = (blockIdx.x * Stage<kLineK>::kBlocks + kBlock) * 32 + (threadIdx.x & 31);
  out[at] = make_float4(acc[0], acc[1], acc[2], acc[3]);
}

template <int... kBlock>
__device__ __forceinline__ void store_partials(const uint8_t* stage, const uint32_t* scale_b, float4* out,
                                               std::integer_sequence<int, kBlock...>) {
  (store_partial<kBlock>(stage, scale_b, out), ...);
}

// One warp a 16-row tile of w2 against the 8 activation rows, as fc2 loads the first stage of a unit of 8 slots.
__global__ void partials_kernel(const Params p, float4* out) {
  using S = Stage<kLineK>;
  extern __shared__ __align__(16) uint8_t stage[];
  const int lane = threadIdx.x & 31, column = lane >> 2;
  Unit unit = {};
  unit.tile = static_cast<int>(blockIdx.x);
  unit.count = kChunkSlots;
  const UnitB where{p.down_act + column * p.inter + 8 * (lane & 3), column * (p.inter / kActGroup)};
  issue_a<true, kLineK>(p, unit, 0, stage);
  issue_b<true, kLineK>(p, where, 0, stage);
  commit();
  wait_copies<0>();
  __syncwarp();
  uint32_t scale_b[S::kGroups];
  b_scales<true, S::kGroups>(p, stage + S::kBScales + 8 * lane, where.scale_row, scale_b);
  store_partials(stage, scale_b, out, std::make_integer_sequence<int, S::kBlocks>{});
}

}  // namespace fused_experts

// Each 32 block's partial [n / 16, 8, 32, 4] of the weights w2 [1, n, 128] (e2m1 bytes) under their e8m0 scales in
// MegaMoE's atoms [1, n * 8] and the activations act [8, 256] (e4m3 bytes) under their e8m0 codes [16], whose storage
// runs 3 bytes past the last code as a workspace's does.
torch::Tensor block_partials(torch::Tensor w2, torch::Tensor w2_scale, torch::Tensor act, torch::Tensor act_scale) {
  using namespace fused_experts;
  using S = Stage<kLineK>;
  const int64_t n = w2.size(1);
  TORCH_CHECK(w2.size(0) == 1 && w2.size(2) == kLineK / 2 && n % kActGroup == 0 && w2_scale.numel() == n * S::kBlocks &&
                  act.size(0) == kChunkSlots && act.size(1) == kLineK &&
                  act_scale.numel() == kChunkSlots * S::kGroups,
              "the probe takes one expert of n rows by 256 K, n a multiple of 128, and 8 activation rows of 256 K");
  const c10::cuda::CUDAGuard guard(act.device());
  Params p = {};
  p.rows = kChunkSlots;
  p.picks = 1;
  p.experts = 1;
  p.hidden = static_cast<int>(n);
  p.inter = kLineK;
  p.w2 = w2.data_ptr<uint8_t>();
  p.w2_scale = w2_scale.data_ptr<uint8_t>();
  p.down_act = act.data_ptr<uint8_t>();
  p.down_scale = act_scale.data_ptr<uint8_t>();
  torch::Tensor out = torch::empty({n / kTileRows, S::kBlocks, 32, 4}, act.options().dtype(torch::kFloat32));
  partials_kernel<<<static_cast<unsigned>(n / kTileRows), 32, S::kBytes, at::cuda::getCurrentCUDAStream()>>>(
      p, reinterpret_cast<float4*>(out.data_ptr<float>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
