// The router's GEMM on S5000's tensor cores: the logits of a block of tokens against all 256 experts of a head.
//
// The gate is FP32, and this card's FP32 is 23 TFLOP/s against 154 for BF16 at this shape. So each gate weight is
// split into three BF16 pieces that sum to it to the bit (FP32 keeps 24 mantissa bits, a BF16 8), and one
// accumulator takes the three MMAs of their products; the tokens are BF16 already and need no piece of their own.
// The pieces are cut on the device each call (``split``) and lie along the channels ([E, 3 * D]) smallest first, and the tile of tokens that all three read stays
// in the L2 between them, so only the gate is read three times. This is not the BF16 precision its speed comes
// from: every product of two BF16s is exact in FP32, and with the small pieces in the accumulator before the large
// ones take its low bits, a logit is no further from the FP64 product than the FP32 GEMM's -- 1.9e-7 rms against
// 2.9e-7, on logits of about 0.8 -- for a quarter of what that GEMM and the FP32 copy of the tokens it reads take.
//
// The pipeline follows inference/ops/musa/gate_up_swiglu7_bf16.mu. The accumulators go out through the pipeline's
// shared memory, which its MMAs are done with by then, so a tile leaves in whole rows.
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/function.h>

#include <mutlass/mutlass.h>
#include <mutlass/numeric_types.h>
#include <mute/arch/copy_mp31_tme.hpp>
#include <mute/arch/mma_mp31.hpp>
#include <mute/tensor.hpp>
#include <mutlass/arch/barrier.hpp>
#include <mutlass/gemm/collective/collective_builder.hpp>
#include <mutlass/pipeline/mp31_pipeline.hpp>

#include "mate/attention/fmha/pipeline_ws.hpp"
#include "mate/common/mma_mp31_sqmma.hpp"
#include "op_utils.hpp"

using namespace mute;
namespace ffi = tvm::ffi;

constexpr int kExperts = 256;
// BF16 pieces of a gate weight; see ``_gate_bf16x3``.
constexpr int kTerms = 3;
constexpr int BM = 128, BN = kExperts, BK = 64, STAGES = 3;

using Element = mutlass::bfloat16_t;
using RowMajor = Stride<int64_t, _1, int64_t>;
using TileShape = Shape<Int<BM>, Int<BN>, Int<BK>>;
using CollectiveMma = typename mutlass::gemm::collective::CollectiveBuilder<
    mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp, Element, RowMajor, 2, Element, RowMajor, 2, float, TileShape,
    Shape<_1, _1, _1>, Int<STAGES>, mutlass::gemm::KernelTme>::CollectiveOp;
using TiledMma = typename CollectiveMma::TiledMma;
using SmemLayoutA = decltype(tile_to_shape(typename CollectiveMma::SmemLayoutAtomA{},
                                           make_shape(Int<BM>{}, Int<BK>{}, Int<STAGES>{})));
using SmemLayoutB = decltype(tile_to_shape(typename CollectiveMma::SmemLayoutAtomB{},
                                           make_shape(Int<BN>{}, Int<BK>{}, Int<STAGES>{})));
constexpr int kWarpsPerSquad = mutlass::NumThreadsPerWarpSquad / mutlass::NumThreadsPerWarp;
constexpr int kMmaSquads = size(TiledMma{}) / mutlass::NumThreadsPerWarpSquad;
constexpr int kMmaWarps = kMmaSquads * kWarpsPerSquad;
constexpr int kThreads = (1 + kMmaSquads) * mutlass::NumThreadsPerWarpSquad;
using PipelineAB = mutlass::Mp31PipelineTmeAsync<STAGES>;
using PipelineSeq = mutlass::OrderedSequenceBarrier<1, kMmaSquads>;

struct MUTE_ALIGNAS(1) BarrierStorage {
  uint8_t ab[PipelineAB::NumBarriers];
  uint8_t seq[PipelineSeq::NumBarriers];
};
struct Pipe {
  mute::array_aligned<Element, cosize_v<SmemLayoutA>, 256> a;
  mute::array_aligned<Element, cosize_v<SmemLayoutB>, 256> b;
};
static_assert(sizeof(Pipe) >= sizeof(float) * BM * kExperts, "a tile's logits must fit the pipeline's memory");

template <class Layout>
auto make_tme(Element const* ptr, int rows, int k, int64_t row_stride, Layout smem) {
  auto g = make_tensor(make_gmem_ptr(ptr), make_shape(rows, k, 1), make_stride(row_stride, _1{}, int64_t(rows) * k));
  return make_tme_copy(MP31_TME_LOAD{}, g, take<0, 2>(smem));
}
using TmeA = decltype(make_tme(nullptr, 0, 0, int64_t(0), SmemLayoutA{}));
using TmeB = decltype(make_tme(nullptr, 0, 0, int64_t(0), SmemLayoutB{}));

struct Params {
  TmeA tme_a;
  TmeB tme_b;
  float* logits;
  int tokens, d;
};

__global__ __launch_bounds__(kThreads, 1) void router_logits_kernel(Params p) {
  extern __shared__ __align__(256) char smem[];
  Pipe& shared = *reinterpret_cast<Pipe*>(smem);
  mutlass::arch::allocate_async_barriers(sizeof(BarrierStorage));
  BarrierStorage* barriers = reinterpret_cast<BarrierStorage*>(0);

  typename PipelineAB::Params pipe_params;
  pipe_params.transaction_bytes = (size(take<0, 2>(SmemLayoutA{})) + size(take<0, 2>(SmemLayoutB{}))) * sizeof(Element);
  pipe_params.num_consumers = kMmaWarps;
  pipe_params.num_producers = 1;
  PipelineAB pipeline(pipe_params, reinterpret_cast<uint64_t>(&barriers->ab));

  int const squad = mutlass::canonical_warp_squad_idx();
  int const warp_in_squad = mutlass::canonical_warp_idx_sync() & (kWarpsPerSquad - 1);
  typename PipelineSeq::Params seq_params{};
  seq_params.group_size = kWarpsPerSquad;
  seq_params.group_id = squad > 0 ? squad - 1 : 0;
  PipelineSeq pipeline_seq(seq_params, PipelineAB::NumBarriers);
  __syncthreads();

  auto sA = make_tensor(make_smem_ptr(shared.a.data()), SmemLayoutA{});
  auto sB = make_tensor(make_smem_ptr(shared.b.data()), SmemLayoutB{});
  auto gA = local_tile(p.tme_a.get_tme_tensor(make_shape(p.tokens, p.d, 1)),
                       make_shape(Int<BM>{}, Int<BK>{}, Int<1>{}), make_coord(_, _, _));
  auto gB = local_tile(p.tme_b.get_tme_tensor(make_shape(int(kExperts), kTerms * p.d, 1)),
                       make_shape(Int<BN>{}, Int<BK>{}, Int<1>{}), make_coord(_, _, _));
  uint32_t const m_block = blockIdx.x;
  int const k_blocks = p.d / BK;
  auto pipe_write = mutlass::make_producer_start_state<PipelineAB>();
  typename PipelineAB::PipelineState pipe_read;

  TiledMma mma;
  auto thr = mma.get_thread_slice(squad > 0 ? int(threadIdx.x) - mutlass::NumThreadsPerWarpSquad : 0);
  auto acc = partition_fragment_C(mma, take<0, 2>(TileShape{}));
  auto coords = thr.partition_C(make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
  fill(acc, 0.f);

  if (squad == 0) {
    auto tme_a = p.tme_a.get_slice(0);
    auto tme_b = p.tme_b.get_slice(0);
    // A piece's block of channels against the same block of tokens: the gate's three pieces one after the other.
    MUTLASS_PRAGMA_NO_UNROLL
    for (int kb = 0; kb < kTerms * k_blocks; ++kb) {
      if (warp_in_squad == 0) {
        pipeline.producer_acquire(pipe_write);
        uint32_t const bar = pipeline.producer_get_barrier_id(pipe_write);
        int const stage = int(pipe_write.index());
        copy(p.tme_a.with(bar), tme_a.partition_S(gA(_, _, _0{}, m_block, uint32_t(kb % k_blocks), 0u)),
             tme_a.partition_D(sA(_, _, stage)));
        copy(p.tme_b.with(bar), tme_b.partition_S(gB(_, _, _0{}, 0u, uint32_t(kb), 0u)),
             tme_b.partition_D(sB(_, _, stage)));
      }
      ++pipe_write;
    }
  } else {
    auto tA = thr.make_fragment_A(thr.partition_A(sA));
    auto tB = thr.make_fragment_B(thr.partition_B(sB));
    MUTLASS_PRAGMA_NO_UNROLL
    for (int kb = 0; kb < kTerms * k_blocks; ++kb) {
      pipeline.consumer_wait(pipe_read);
      pipeline_seq.wait();
      int const stage = int(pipe_read.index());
      MUTE_UNROLL
      for (int i = 0; i < size<2>(tA); ++i) mute::gemm(mma, tA(_, _, i, stage), tB(_, _, i, stage), acc);
      mate::warpsquad_commit_batch();
      pipeline_seq.arrive();
      mate::warpsquad_wait();
      pipeline.consumer_release(pipe_read);
      ++pipe_read;
    }
  }

  // The logits are made, and the pipeline's shared memory holds them instead: a thread's accumulator is scattered
  // over the tile's rows, which then leave whole, four logits a thread.
  __syncthreads();
  auto* tile = reinterpret_cast<float(*)[kExperts]>(smem);
  if (squad > 0) {
    MUTE_UNROLL
    for (int i = 0; i < size(acc); ++i) tile[get<0>(coords(i))][get<1>(coords(i))] = acc(i);
  }
  __syncthreads();
  int64_t const token0 = int64_t(m_block) * BM;
  int const rows = int(min(int64_t(BM), p.tokens - token0));
  constexpr int kPerRow = kExperts / 4;
  for (int i = int(threadIdx.x); i < rows * kPerRow; i += kThreads) {
    int const r = i / kPerRow, c = i - r * kPerRow;
    reinterpret_cast<float4*>(p.logits + (token0 + r) * kExperts)[c] = reinterpret_cast<float4 const*>(tile[r])[c];
  }
}

// gate [H, E, D] fp32 -> pieces [H, E, kTerms * D] bf16, smallest first. Each piece is the top 16 bits of what the
// ones before it left -- the sign, the exponent and the next 7 mantissa bits below a leading 1 -- and the remainder
// is exact in FP32, so three take all 24 bits. Cut rather than rounded, a piece never carries into the exponent
// above, and no finite weight overflows.
__device__ __forceinline__ uint32_t cut(float& rest) {
  uint32_t const top = __float_as_uint(rest) & 0xFFFF0000u;
  rest -= __uint_as_float(top);
  return top >> 16;
}

// A row of the gate a block, four channels a thread.
__global__ void split_kernel(float4 const* __restrict__ gate, uint2* __restrict__ pieces, int quads) {
  float4 const* in = gate + int64_t(blockIdx.x) * quads;
  uint2* out = pieces + int64_t(blockIdx.x) * kTerms * quads;
  for (int q = int(threadIdx.x); q < quads; q += int(blockDim.x)) {
    float4 rest = in[q];
    MUTE_UNROLL
    for (int t = kTerms - 1; t >= 0; --t) {
      uint32_t const x = cut(rest.x), y = cut(rest.y), z = cut(rest.z), w = cut(rest.w);
      out[t * quads + q] = make_uint2(x | y << 16, z | w << 16);
    }
  }
}

void split(ffi::TensorView gate, ffi::TensorView pieces) {
  CHECK_INPUT_AND_TYPE(gate, dl_float32);
  CHECK_INPUT_AND_TYPE(pieces, dl_bfloat16);
  TVM_FFI_ICHECK_EQ(gate.ndim(), 3);
  TVM_FFI_ICHECK_EQ(pieces.ndim(), 3);
  TVM_FFI_ICHECK_EQ(pieces.size(0), gate.size(0));
  TVM_FFI_ICHECK_EQ(pieces.size(1), gate.size(1));
  TVM_FFI_ICHECK_EQ(pieces.size(2), kTerms * gate.size(2));
  TVM_FFI_ICHECK_EQ(gate.size(2) % 4, 0);
  int64_t const rows = int64_t(gate.size(0)) * gate.size(1);
  int const quads = gate.size(2) / 4;
  if (rows * quads == 0) return;
  ffi::MUSADeviceGuard guard(gate.device().device_id);
  split_kernel<<<dim3(rows), 128, 0, get_stream(gate.device())>>>(
      static_cast<float4 const*>(gate.data_ptr()), static_cast<uint2*>(pieces.data_ptr()), quads);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(split, split);

// x [S, H, D] bf16, gate [H, E, kTerms * D] bf16 (the FP32 gate's pieces, see ``split``) -> logits [H, S, E] fp32.
void run(ffi::TensorView x, ffi::TensorView gate, ffi::TensorView logits) {
  CHECK_INPUT_AND_TYPE(x, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(gate, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(logits, dl_float32);
  TVM_FFI_ICHECK_EQ(x.ndim(), 3);
  TVM_FFI_ICHECK_EQ(gate.ndim(), 3);
  int const tokens = x.size(0), heads = x.size(1), d = x.size(2);
  TVM_FFI_ICHECK_EQ(gate.size(0), heads);
  TVM_FFI_ICHECK_EQ(gate.size(1), kExperts);
  TVM_FFI_ICHECK_EQ(gate.size(2), kTerms * d);
  TVM_FFI_ICHECK_EQ(d % BK, 0);
  TVM_FFI_ICHECK_EQ(logits.size(0), heads);
  TVM_FFI_ICHECK_EQ(logits.size(1), tokens);
  TVM_FFI_ICHECK_EQ(logits.size(2), kExperts);
  if (tokens == 0 || heads == 0) return;
  ffi::MUSADeviceGuard guard(x.device().device_id);
  musaStream_t const stream = get_stream(x.device());
  dim3 const grid((tokens + BM - 1) / BM);
  auto const* x_ptr = static_cast<Element const*>(x.data_ptr());
  auto const* gate_ptr = static_cast<Element const*>(gate.data_ptr());
  auto* out = static_cast<float*>(logits.data_ptr());
  MATE_MUSA_RUNTIME_CHECK(musaFuncSetAttribute(router_logits_kernel, musaFuncAttributeMaxDynamicSharedMemorySize,
                                               int(sizeof(Pipe))));
  for (int head = 0; head < heads; ++head) {
    Params p{make_tme(x_ptr + int64_t(head) * d, tokens, d, int64_t(heads) * d, SmemLayoutA{}),
             make_tme(gate_ptr + int64_t(head) * kExperts * kTerms * d, kExperts, kTerms * d, int64_t(kTerms) * d,
                      SmemLayoutB{}),
             out + int64_t(head) * tokens * kExperts, tokens, d};
    router_logits_kernel<<<grid, kThreads, sizeof(Pipe), stream>>>(p);
    MATE_CHECK_MUSA_KERNEL_LAUNCH();
  }
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, run);
