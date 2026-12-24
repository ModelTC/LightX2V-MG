// Gate/Up FP8 GEMM for the dense W8A8 MLPs on S5000, with SwiGLU7 and the Down projection's quantizer both in its
// epilogue: neither the (rows, 2 * intermediate) BF16 pre-activation nor the BF16 hidden ever reaches memory, so the
// MLP holds only an FP8 hidden and one scale per row and 128 hidden columns.
// Weights are packed by inference/ops/musa/gate_up_swiglu7_fp8.py: each 128-row group holds 64 gate rows, then their 64
// up rows, which puts the hidden in its natural column order. The row scales are the activation's per-token FP8
// scales and the column scale is its modality group's weight scale.
// Adapted from gate_up_swiglu7_bf16.mu (the pipeline) and gate_up_swiglu7_fp8_moe.mu (the MP31 FP8 MMA).
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <mutlass/mutlass.h>
#include <mutlass/numeric_types.h>
#include <mute/tensor.hpp>
#include <mute/arch/simd_mp31.hpp>
#include <mutlass/arch/barrier.hpp>
#include <mutlass/gemm/collective/collective_builder.hpp>
#include <mutlass/pipeline/mp31_pipeline.hpp>
#include "mate/attention/fmha/pipeline_ws.hpp"
#include "mate/common/mma_mp31_sqmma.hpp"
#include "mate/gemm/deep_gemm/gemm_type.hpp"
#include "mate/gemm/deep_gemm/mp31_scheduler.hpp"
#include "mate/gemm/deep_gemm/scaling_accumulation.hpp"
#include "op_utils.hpp"
using namespace mute;
namespace ffi = tvm::ffi;

// A tile is one row block and one 128-column block of the hidden, the granularity of its FP8 scales; BK and
// STAGES are the deepest pipeline the 192 KiB of shared memory holds beside the tile's amax.
constexpr int BM = 256, BN = 256, BK = 64, STAGES = 5;
using Element = mutlass::float_e4m3_t;
using Out = mutlass::bfloat16_t;
using RowMajor = Stride<int64_t, _1, int64_t>;
using TileShape = Shape<Int<BM>, Int<BN>, Int<BK>>;
using CollectiveMma = typename mutlass::gemm::collective::CollectiveBuilder<
    mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp, Element, RowMajor, 4, Element, RowMajor, 4, float, TileShape,
    Shape<_1, _1, _1>, Int<STAGES>, mutlass::gemm::KernelTme>::CollectiveOp;
using TiledMma = typename CollectiveMma::TiledMma;
using SmemLayoutA = decltype(tile_to_shape(typename CollectiveMma::SmemLayoutAtomA{},
                                           make_shape(Int<BM>{}, Int<BK>{}, Int<STAGES>{})));
using SmemLayoutB = decltype(tile_to_shape(typename CollectiveMma::SmemLayoutAtomB{},
                                           make_shape(Int<BN>{}, Int<BK>{}, Int<STAGES>{})));
constexpr int kWarpsPerSquad = mutlass::NumThreadsPerWarpSquad / mutlass::NumThreadsPerWarp;
constexpr int kMmaSquads = size(TiledMma{}) / mutlass::NumThreadsPerWarpSquad;
constexpr int kMmaWarps = kMmaSquads * kWarpsPerSquad;
constexpr int kMmaThreads = kMmaSquads * mutlass::NumThreadsPerWarpSquad;
constexpr int kThreads = mutlass::NumThreadsPerWarpSquad + kMmaThreads;
using PipelineAB = mutlass::Mp31PipelineTmeAsync<STAGES>;
using PipelineSeq = mutlass::OrderedSequenceBarrier<1, kMmaSquads>;
using Scheduler = mate::deep_gemm::detail::Mp31PersistentTileScheduler<mate::deep_gemm::GemmType::Normal, BM, BN, 4>;

using EpiBarrier = mutlass::arch::AsyncBarrier;
struct MUTE_ALIGNAS(1) BarrierStorage {
  uint8_t ab[PipelineAB::NumBarriers];
  uint8_t seq[PipelineSeq::NumBarriers];
  uint8_t epi[1];
};
struct SharedStorage {
  mute::array_aligned<Element, cosize_v<SmemLayoutA>, 256> a;
  mute::array_aligned<Element, cosize_v<SmemLayoutB>, 256> b;
  // A tile's rows' amax over the 128 hidden columns it fills, which its 16 holders reduce into; see the epilogue.
  float amax[3][BM];
};

#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
#define LOOP_OUTERMOST() __musa_loop_transparent_outermost()
#else
#define LOOP_OUTERMOST()
#endif

template <TME::CacheHint kOuter, class Layout>
auto make_tme(Element const* ptr, int rows, int k, Layout smem) {
  auto g = make_tensor(make_gmem_ptr(ptr), make_shape(rows, k, 1), make_stride(int64_t(k), _1{}, int64_t(rows) * k));
  return make_tme_copy<TME::CacheHint::CACHE_NORMAL, kOuter>(MP31_TME_LOAD{}, g, take<0, 2>(smem));
}
using TmeA = decltype(make_tme<TME::CacheHint::CACHE_NORMAL>(nullptr, 0, 0, SmemLayoutA{}));
using TmeB = decltype(make_tme<TME::CacheHint::CACHE_NONE>(nullptr, 0, 0, SmemLayoutB{}));

struct Params {
  TmeA tme_a;
  TmeB tme_b;
  const float* a_scale;
  const float* b_scale;
  // Reciprocal of the group's SmoothQuant divisor, a hidden column each, and its static input scale.
  const float* inv_div;
  const float* input_scale;
  Element* out;
  float* out_scale;
  int m, n, k, d;
};

__global__ __launch_bounds__(kThreads, 1) void gate_up_swiglu7_fp8(Params p) {
  extern __shared__ __align__(256) char smem[];
  SharedStorage& shared = *reinterpret_cast<SharedStorage*>(smem);
  mutlass::arch::allocate_async_barriers(sizeof(BarrierStorage) + EpiBarrier::ReservedAsyncBarrierCount);
  BarrierStorage* barriers = reinterpret_cast<BarrierStorage*>(0);

  typename PipelineAB::Params pipe_params;
  pipe_params.transaction_bytes = (size(take<0, 2>(SmemLayoutA{})) + size(take<0, 2>(SmemLayoutB{}))) * sizeof(Element);
  pipe_params.num_consumers = kMmaWarps;
  pipe_params.num_producers = 1;
  PipelineAB pipeline(pipe_params, reinterpret_cast<uint64_t>(&barriers->ab));

  const int squad = mutlass::canonical_warp_squad_idx();
  const int warp = mutlass::canonical_warp_idx_sync() & (kWarpsPerSquad - 1);
  typename PipelineSeq::Params seq_params{};
  seq_params.group_size = kWarpsPerSquad;
  seq_params.group_id = squad > 0 ? squad - 1 : 0;
  PipelineSeq pipeline_seq(seq_params, PipelineAB::NumBarriers);
  // A row's 128 hidden columns are spread over 16 threads of two squads, so its amax is reduced through shared
  // memory behind a barrier of every MMA warp; the producer squad never reaches it.
  EpiBarrier epilogue(PipelineAB::NumBarriers + PipelineSeq::NumBarriers);
  if (threadIdx.x == 0) epilogue.init(kMmaWarps);
  __syncthreads();

  auto sA = make_tensor(make_smem_ptr(shared.a.data()), SmemLayoutA{});
  auto sB = make_tensor(make_smem_ptr(shared.b.data()), SmemLayoutB{});
  auto gA = local_tile(p.tme_a.get_tme_tensor(make_shape(p.m, p.k, 1)), make_shape(Int<BM>{}, Int<BK>{}, Int<1>{}),
                       make_coord(_, _, _));
  auto gB = local_tile(p.tme_b.get_tme_tensor(make_shape(p.n, p.k, 1)), make_shape(Int<BN>{}, Int<BK>{}, Int<1>{}),
                       make_coord(_, _, _));
  Scheduler scheduler(uint32_t(p.m), uint32_t(p.n), 1u, nullptr, 0u);
  const int k_blocks = ceil_div(p.k, BK);
  auto pipe_write = mutlass::make_producer_start_state<PipelineAB>();
  typename PipelineAB::PipelineState pipe_read;

  if (squad == 0) {
    auto tme_a = p.tme_a.get_slice(0);
    auto tme_b = p.tme_b.get_slice(0);
    MUTLASS_PRAGMA_NO_UNROLL
    for (auto work = scheduler.initial_work_tile_info(); work.is_valid(); work = scheduler.get_work_tile_info()) {
      LOOP_OUTERMOST();
      const uint32_t m_block = work.m_row_offset / BM, n_block = uint32_t(work.N_idx);
      MUTLASS_PRAGMA_NO_UNROLL
      for (int kb = 0; kb < k_blocks; ++kb) {
        if (warp == 0) {
          pipeline.producer_acquire(pipe_write);
          const uint32_t bar = pipeline.producer_get_barrier_id(pipe_write);
          const int stage = int(pipe_write.index());
          copy(p.tme_a.with(bar), tme_a.partition_S(gA(_, _, _0{}, m_block, uint32_t(kb), 0u)),
               tme_a.partition_D(sA(_, _, stage)));
          copy(p.tme_b.with(bar), tme_b.partition_S(gB(_, _, _0{}, n_block, uint32_t(kb), 0u)),
               tme_b.partition_D(sB(_, _, stage)));
        }
        ++pipe_write;
      }
      scheduler.advance_to_next_work();
    }
    return;
  }

  for (int i = int(threadIdx.x) - mutlass::NumThreadsPerWarpSquad; i < 3 * BM; i += kMmaThreads)
    shared.amax[i / BM][i % BM] = 0.f;
  epilogue.sync();
  int tile = 0;
  MUTLASS_PRAGMA_NO_UNROLL
  for (auto work = scheduler.initial_work_tile_info(); work.is_valid(); work = scheduler.get_work_tile_info()) {
    LOOP_OUTERMOST();
    if (!work.is_compute_valid()) {
      MUTLASS_PRAGMA_NO_UNROLL
      for (int kb = 0; kb < k_blocks; ++kb) {
        pipeline.consumer_wait(pipe_read);
        pipeline_seq.wait();
        pipeline_seq.arrive();
        pipeline.consumer_release(pipe_read);
        ++pipe_read;
      }
      scheduler.advance_to_next_work();
      continue;
    }
    TiledMma mma;
    auto thr = mma.get_thread_slice(int(threadIdx.x) - mutlass::NumThreadsPerWarpSquad);
    auto acc = partition_fragment_C(mma, take<0, 2>(TileShape{}));
    fill(acc, 0.f);
    auto tA = thr.make_fragment_A(thr.partition_A(sA));
    auto tB = thr.make_fragment_B(thr.partition_B(sB));
    MUTLASS_PRAGMA_NO_UNROLL
    for (int kb = 0; kb < k_blocks; ++kb) {
      pipeline.consumer_wait(pipe_read);
      pipeline_seq.wait();
      const int stage = int(pipe_read.index());
      MUTE_UNROLL
      for (int i = 0; i < size<2>(tA); ++i) mute::gemm(mma, tA(_, _, i, stage), tB(_, _, i, stage), acc);
      mate::warpsquad_commit_batch();
      pipeline_seq.arrive();
      mate::warpsquad_wait();
      pipeline.consumer_release(pipe_read);
      ++pipe_read;
    }

    // Slots 16g..16g+7 hold gate columns and 16g+8..16g+15 the matching up columns, all of one row; the 16 columns
    // repeat for every g, so the thread's SmoothQuant divisors are read once.
    auto coords = thr.partition_C(make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
    const int m0 = int(work.m_row_offset / BM) * BM, n0 = int(work.N_idx) * BN;
    // The hidden tile seen through the pack: tile column c + 64 * b + 128 * t is half b of hidden column c + 64 * t,
    // so a zero stride on the gate/up axis hands MUTE the mapping and lets it lay out the stores.
    auto tD = thr.partition_C(make_tensor(make_gmem_ptr(p.out + int64_t(m0) * p.d + n0 / 2),
                                          make_shape(Int<BM>{}, make_shape(_64{}, _2{}, Int<BN / 128>{})),
                                          make_stride(int64_t(p.d), make_stride(_1{}, _0{}, _64{}))));
    const float b_scale = p.b_scale[0];
    static_assert(size(acc) % 16 == 0);
    constexpr int kRowGroups = size(acc) / 16;
    auto acc4 = recast<f4>(acc);
    f4 inv_div[2];
    MUTE_UNROLL
    for (int j = 0; j < 2; ++j) {
      MUTE_UNROLL
      for (int q = 0; q < 4; ++q) {
        const int c = get<1>(coords(j * 4 + q));
        inv_div[j][q] = p.inv_div[n0 / 2 + (c / 128) * 64 + c % 64];
      }
    }
    // SwiGLU7 of one row group, SmoothQuant-normalized, as FP32 with bf16's precision: the unfused pair writes the
    // hidden as bf16 and the quantizer that reads it divides by the same column divisors.
    auto normalized = [&](int g, int j) {
      const int row = m0 + get<0>(coords(g * 16));
      const float row_scale = row < p.m ? p.a_scale[row] * b_scale : 0.f;
      f4 gate = __musa_mul_f_bst4_sv(row_scale, acc4(g * 4 + j));
      f4 up = __musa_mul_f_bst4_sv(row_scale, acc4(g * 4 + 2 + j));
      gate = __builtin_convertvector(__builtin_convertvector(gate, bf4), f4);
      up = __builtin_convertvector(__builtin_convertvector(up, bf4), f4);
      gate = -__musa_max_f_bst4_sv(-7.f, -gate);
      up = -__musa_max_f_bst4_sv(-7.f, -__musa_max_f_bst4_sv(-7.f, up));
      up = __musa_add_f_bst4_sv(1.f, up);
      f4 x = __musa_mul_f_bst4_sv(-1.702f * 1.4426950408889634f, gate);
      float4 e;
      mute::fast_exp2(e, make_float4(x[0], x[1], x[2], x[3]));
      f4 den = __musa_add_f_bst4_sv(1.f, f4{e.x, e.y, e.z, e.w}), r;
      MUTE_UNROLL
      for (int q = 0; q < 4; ++q) r[q] = 1.f / den[q];
      f4 h = __musa_mul_f_bst4_vv(__musa_mul_f_bst4_vv(gate, r), up);
      h = __builtin_convertvector(__builtin_convertvector(h, bf4), f4);
      return __musa_mul_f_bst4_vv(h, inv_div[j]);
    };

    // The amax rotates through three buffers, so one barrier a tile orders everything: the next tile's buffer was
    // last read two tiles ago, before this thread passed the last tile's barrier, and is first raised after this one's.
    float* amax_rows = shared.amax[tile % 3];
    for (int i = int(threadIdx.x) - mutlass::NumThreadsPerWarpSquad; i < BM; i += kMmaThreads)
      shared.amax[(tile + 1) % 3][i] = 0.f;
    ++tile;
    // Each row group's hidden replaces the gate columns it came from, which nothing reads after.
    MUTE_UNROLL
    for (int g = 0; g < kRowGroups; ++g) {
      float amax = 0.f;
      MUTE_UNROLL
      for (int j = 0; j < 2; ++j) {
        f4 h = normalized(g, j);
        acc4(g * 4 + j) = h;
        MUTE_UNROLL
        for (int q = 0; q < 4; ++q) amax = max(amax, fabsf(h[q]));
      }
      // Positive floats order as their bits do, and every row starts at zero.
      atomicMax(reinterpret_cast<int*>(&amax_rows[get<0>(coords(g * 16))]), __float_as_int(amax));
    }
    epilogue.sync();

    const int blocks = p.d / 128, block = n0 / 256;
    MUTE_UNROLL
    for (int g = 0; g < kRowGroups; ++g) {
      const int row_in_tile = get<0>(coords(g * 16));
      if (m0 + row_in_tile >= p.m) continue;
      const float inv_token = 448.f / max(amax_rows[row_in_tile], 1.0e-12f);
      MUTE_UNROLL
      for (int j = 0; j < 2; ++j) {
        f4 q8 = __musa_mul_f_bst4_sv(inv_token, acc4(g * 4 + j));
        q8 = -__musa_max_f_bst4_sv(-448.f, -__musa_max_f_bst4_sv(-448.f, q8));
        MUTE_UNROLL
        for (int q = 0; q < 4; ++q) tD(g * 16 + j * 4 + q) = Element(q8[q]);
      }
    }
    // One scale a row and 128-column block, the FP8 row scale the Down projection's GEMM dequantizes with.
    for (int i = int(threadIdx.x) - mutlass::NumThreadsPerWarpSquad; i < BM; i += kMmaThreads)
      if (m0 + i < p.m)
        p.out_scale[int64_t(m0 + i) * blocks + block] = max(amax_rows[i], 1.0e-12f) / 448.f * p.input_scale[0];
    scheduler.advance_to_next_work();
  }
}

void run(ffi::TensorView a, ffi::TensorView w, ffi::TensorView a_scale, ffi::TensorView b_scale,
         ffi::TensorView inv_div, ffi::TensorView input_scale, ffi::TensorView out, ffi::TensorView out_scale,
         int grid) {
  CHECK_INPUT_AND_TYPE(a, dl_float8_e4m3fn);
  CHECK_INPUT_AND_TYPE(w, dl_float8_e4m3fn);
  CHECK_INPUT_AND_TYPE(out, dl_float8_e4m3fn);
  TVM_FFI_ICHECK_EQ(a.size(1), w.size(1));
  TVM_FFI_ICHECK_EQ(a.size(1) % BK, 0);
  TVM_FFI_ICHECK_EQ(w.size(0) % BN, 0);
  TVM_FFI_ICHECK_EQ(out.size(0), a.size(0));
  TVM_FFI_ICHECK_EQ(a_scale.numel(), a.size(0));
  TVM_FFI_ICHECK_EQ(b_scale.numel(), 1);
  TVM_FFI_ICHECK_EQ(input_scale.numel(), 1);
  TVM_FFI_ICHECK_EQ(2 * out.size(1), w.size(0));
  TVM_FFI_ICHECK_EQ(out.size(1) % 128, 0);
  TVM_FFI_ICHECK_EQ(inv_div.numel(), out.size(1));
  TVM_FFI_ICHECK_EQ(out_scale.size(0), a.size(0));
  TVM_FFI_ICHECK_EQ(out_scale.size(1), out.size(1) / 128);
  ffi::MUSADeviceGuard guard(a.device().device_id);
  if (a.size(0) == 0) return;
  const int m = a.size(0), n = w.size(0), k = a.size(1);
  Params p{make_tme<TME::CacheHint::CACHE_NORMAL>(static_cast<Element const*>(a.data_ptr()), m, k, SmemLayoutA{}),
           make_tme<TME::CacheHint::CACHE_NONE>(static_cast<Element const*>(w.data_ptr()), n, k, SmemLayoutB{}),
           static_cast<const float*>(a_scale.data_ptr()),
           static_cast<const float*>(b_scale.data_ptr()),
           static_cast<const float*>(inv_div.data_ptr()),
           static_cast<const float*>(input_scale.data_ptr()),
           static_cast<Element*>(out.data_ptr()),
           static_cast<float*>(out_scale.data_ptr()),
           m,
           n,
           k,
           int(out.size(1))};
  MATE_MUSA_RUNTIME_CHECK(
      musaFuncSetAttribute(gate_up_swiglu7_fp8, musaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(SharedStorage))));
  gate_up_swiglu7_fp8<<<grid, kThreads, sizeof(SharedStorage), get_stream(a.device())>>>(p);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, run);
