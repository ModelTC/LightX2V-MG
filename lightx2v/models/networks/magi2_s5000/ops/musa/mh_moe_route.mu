// The routing tail of a multi-head MoE in one pass over the router's logits: the sigmoid of each, the expert bias
// that steers the choice, the top k of the biased scores and the L1 normalization of the unbiased ones.
//
// torch walks the [heads, tokens, experts] fp32 logits six times for it (sigmoid, the bias add, the top-k, the
// gather, the sum and the divide) and holds two more copies of them; a 10 s MoE SR layer routes 597K tokens in 19
// chunks of 64 MB of logits, 0.47 ms a chunk on an S5000 where this kernel takes 0.33 and allocates nothing.
//
// One thread owns a row: the top k of 256 experts is a 6-deep insertion that a compare against its last entry skips
// for all but a few of them, so the row is read once into registers and never leaves them. Splitting a row over
// several threads reads it in whole lines but was slower at every width tried (0.38 ms at 2, 4 and 8 lanes), the
// merge of their lists through shared memory costing more than the scattered reads do.
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/function.h>

#include "op_utils.hpp"

namespace ffi = tvm::ffi;

constexpr int kThreads = 256;
// The experts a thread reads at once, as one load.
constexpr int kPerLoad = 4;

// Whether (score a, expert i) ranks above (score b, expert j): the higher score, the earlier expert on a tie, as
// torch's top-k orders them.
__device__ __forceinline__ bool above(float a, int i, float b, int j) { return a > b || (a == b && i < j); }

// Put the biased score of expert e, and the score it is to report, in a row's descending top-K lists.
template <int K>
__device__ __forceinline__ void insert(float (&best)[K], float (&score)[K], int (&index)[K], float biased, float s,
                                       int e) {
  if (!above(biased, e, best[K - 1], index[K - 1])) return;
  int at = K - 1;
#pragma unroll
  for (int i = K - 1; i > 0; --i) {
    if (above(biased, e, best[i - 1], index[i - 1])) {
      best[i] = best[i - 1];
      score[i] = score[i - 1];
      index[i] = index[i - 1];
      at = i - 1;
    }
  }
  best[at] = biased;
  score[at] = s;
  index[at] = e;
}

template <int K>
__global__ void route_topk_kernel(float const* __restrict__ logits, float const* __restrict__ bias,
                                  float* __restrict__ probs, int64_t* __restrict__ indices, int64_t num_rows,
                                  int num_tokens, int num_experts, bool route_norm) {
  int64_t const row = int64_t(blockIdx.x) * kThreads + threadIdx.x;
  if (row >= num_rows) return;
  float best[K], score[K];
  int index[K];
#pragma unroll
  for (int i = 0; i < K; ++i) {
    best[i] = -INFINITY;
    score[i] = 0.0f;
    index[i] = num_experts;
  }
  float const* in = logits + row * num_experts;
  float const* head_bias = bias == nullptr ? nullptr : bias + (row / num_tokens) * num_experts;
  for (int e0 = 0; e0 < num_experts; e0 += kPerLoad) {
    float4 const v = *reinterpret_cast<float4 const*>(in + e0);
    float const value[kPerLoad] = {v.x, v.y, v.z, v.w};
    float steer[kPerLoad] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (head_bias != nullptr) {
      float4 const b = *reinterpret_cast<float4 const*>(head_bias + e0);
      steer[0] = b.x, steer[1] = b.y, steer[2] = b.z, steer[3] = b.w;
    }
#pragma unroll
    for (int j = 0; j < kPerLoad; ++j) {
      float const s = 1.0f / (1.0f + expf(-value[j]));
      insert(best, score, index, s + steer[j], s, e0 + j);
    }
  }
  float scale = 1.0f;
  if (route_norm) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < K; ++i) sum += fabsf(score[i]);
    scale = 1.0f / fmaxf(sum, 1e-12f);  // torch's F.normalize(p=1, eps=1e-12)
  }
#pragma unroll
  for (int i = 0; i < K; ++i) {
    probs[row * K + i] = score[i] * scale;
    indices[row * K + i] = index[i];
  }
}

// logits [H, S, E] fp32, bias [H, E] fp32 or none -> probs [H, S, K] fp32, indices [H, S, K] int64.
void run(ffi::TensorView logits, ffi::Optional<ffi::TensorView> bias, ffi::TensorView probs, ffi::TensorView indices,
         bool route_norm) {
  CHECK_INPUT_AND_TYPE(logits, dl_float32);
  CHECK_INPUT_AND_TYPE(probs, dl_float32);
  CHECK_INPUT_AND_TYPE(indices, dl_int64);
  TVM_FFI_ICHECK_EQ(logits.ndim(), 3);
  TVM_FFI_ICHECK_EQ(probs.ndim(), 3);
  int const num_heads = logits.size(0), num_tokens = logits.size(1), num_experts = logits.size(2);
  int const k = probs.size(2);
  TVM_FFI_ICHECK_EQ(num_experts % kPerLoad, 0);
  TVM_FFI_ICHECK_EQ(probs.size(0), num_heads);
  TVM_FFI_ICHECK_EQ(probs.size(1), num_tokens);
  TVM_FFI_ICHECK_EQ(indices.numel(), probs.numel());
  float const* bias_ptr = nullptr;
  if (bias.has_value()) {
    CHECK_INPUT_AND_TYPE(bias.value(), dl_float32);
    TVM_FFI_ICHECK_EQ(bias.value().numel(), int64_t(num_heads) * num_experts);
    bias_ptr = static_cast<float const*>(bias.value().data_ptr());
  }
  int64_t const num_rows = int64_t(num_heads) * num_tokens;
  if (num_rows == 0) return;
  ffi::MUSADeviceGuard guard(logits.device().device_id);
  musaStream_t const stream = get_stream(logits.device());
  dim3 const grid((num_rows + kThreads - 1) / kThreads);
#define MAGI2_LAUNCH_ROUTE(K)                                                                                 \
  route_topk_kernel<K><<<grid, kThreads, 0, stream>>>(                                                         \
      static_cast<float const*>(logits.data_ptr()), bias_ptr, static_cast<float*>(probs.data_ptr()),           \
      static_cast<int64_t*>(indices.data_ptr()), num_rows, num_tokens, num_experts, route_norm)
  switch (k) {
    case 6:
      MAGI2_LAUNCH_ROUTE(6);
      break;
    case 8:
      MAGI2_LAUNCH_ROUTE(8);
      break;
    default:
      TVM_FFI_ICHECK(false) << "mh_moe_route: no kernel for top_k " << k;
  }
#undef MAGI2_LAUNCH_ROUTE
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, run);
