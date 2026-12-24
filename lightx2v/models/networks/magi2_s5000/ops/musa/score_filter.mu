// Score GEMM of one window_dsa pool with the threshold filter in its epilogue, on S5000: the TF32 products of a
// tile's features against the pool's key features are compared against the tile's threshold where they are made,
// so the scores never reach memory. F (the indexer features of a KV group) is given at build time.
// The MMA and the TME pipeline follow inference/ops/musa/gate_up_swiglu7_fp8_moe.mu and MATE 0.2.7's
// mate/gemm/deep_gemm/mp31_tf32_hc_prenorm_gemm.hpp.
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <mutlass/mutlass.h>
#include <mutlass/numeric_types.h>
#include <mute/algorithm/clear.hpp>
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
using namespace tvm;

constexpr int F = MAGI2_SCORE_F;
// 64 tile rows by 128 keys is the widest key block two MMA warp squads have the shared memory for at two CTAs a
// multiprocessor: a stage holds BK of the keys' F features, a quarter of their shared memory, and at 96 KiB a CTA
// a multiprocessor holds two, the epilogue of one running while the other's MMA does.
constexpr int BM = 64, BN = 128, STAGES = 2, BK = 32, KTILES = F / BK;
static_assert(F % BK == 0, "the features must divide into MMA tiles");
using Elem = mutlass::tfloat32_t;
using ShapeMNK = Shape<Int<BM>, Int<BN>, Int<BK>>;
// Both operands are [rows, F] fp32 with a runtime row stride: a group's tile and key features are a slice of
// [C, G, F] and [P, G, F].
using StrideRow = decltype(make_stride(int64_t{}, _1{}));
using Collective = typename mutlass::gemm::collective::CollectiveBuilder<
 mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp,
 Elem, StrideRow, 4, Elem, StrideRow, 4, float, ShapeMNK, Shape<_1, _1, _1>,
 Int<2>, mutlass::gemm::KernelTme>::CollectiveOp;
using TiledMma = typename Collective::TiledMma;
constexpr int MMA_THREADS = size(TiledMma{});
constexpr int MMA_SQUADS = MMA_THREADS / 128;
constexpr int NT = MMA_THREADS + 128;
static_assert(NT <= 1024, "CTA thread limit requires a different MMA tile mapping");
// A's tile, every feature piece of it, stays for every key block of the CTA's row block; only the keys are
// pipelined, a piece a stage.
using SmemLayoutA = decltype(tile_to_shape(typename Collective::SmemLayoutAtomA{},
 make_shape(Int<BM>{}, Int<BK>{}, Int<KTILES>{})));
using SmemLayoutB = decltype(tile_to_shape(typename Collective::SmemLayoutAtomB{},
 make_shape(Int<BN>{}, Int<BK>{}, Int<STAGES>{})));
using PipelineA = mutlass::Mp31PipelineTmeAsyncWarpSpecialized<KTILES, 4>;
using PipelineB = mutlass::Mp31PipelineTmeAsyncWarpSpecialized<STAGES, 4>;
// Feature pieces of one MMA batch: the stages they are in are held until the batch is done, so one must be left
// for the producer.
constexpr int BATCH = STAGES > KTILES ? KTILES : (STAGES > 1 ? STAGES - 1 : 1);
static_assert(BATCH >= 1 && KTILES % BATCH == 0, "the feature pieces must divide into MMA batches");
using Barrier = mutlass::arch::AsyncBarrier;
struct MUTE_ALIGNAS(1) BarrierStorage {
 uint8_t a[PipelineA::NumBarriers];
 uint8_t b[PipelineB::NumBarriers];
};
// The SQMMA accumulator of a thread holds ROWS rows of its tile, KEYS keys each: its i-th score is in row i / KEYS,
// 16 rows apart, and ROW_LANES * (i % KEYS) keys past its first. The 8 lanes of a warp at one index share the row,
// and a row is in one warp of a squad.
constexpr int ROW_LANES = 8, ROWS = BM / 16, KEYS = BM * BN / MMA_THREADS / ROWS;
// Scores the epilogue puts in shared memory at a time, where it reads the kept ones by index: a piece of 16 is
// empty seven times in ten, and the smaller the buffer the more CTAs a multiprocessor holds.
constexpr int PIECE = 16, PIECES = ROWS * KEYS / PIECE;
// One bit a score of the thread's accumulator.
using Mask = mute::conditional_t<(ROWS * KEYS > 32), uint64_t, uint32_t>;
static_assert(KEYS == ROW_LANES && (ROWS * KEYS) % PIECE == 0, "the epilogue reads whole rows by pieces");
constexpr int WARPS = MMA_THREADS / 32;
// Kept scores a warp lists a key block, about five times the 23 it averages; more (a threshold far too low) take
// the slow path.
constexpr int LIST = 128;
struct SharedStorage {
 mute::array_aligned<Elem, cosize_v<SmemLayoutA>, 256> a;
 mute::array_aligned<Elem, cosize_v<SmemLayoutB>, 256> b;
 float thr[BM];
 // A piece of a thread's accumulator, where its kept scores are read from by index.
 float4 spill[PIECE / 4][MMA_THREADS];
 // A warp's kept scores of a key block and their row, key and window bit, written out a lane each.
 int fill[WARPS];
 float list_s[WARPS][LIST];
 int list_d[WARPS][LIST];
 // Slots a squad has taken in each row's segment; only the warp holding a row touches its count.
 int kept[MMA_SQUADS][BM];
};
static_assert(sizeof(SharedStorage) <= 96 * 1024, "two CTAs a multiprocessor");
using TmeRow = decltype(make_tme_copy(MP31_TME_LOAD{},
 make_tensor(make_gmem_ptr(static_cast<Elem const*>(nullptr)), repeat_like(StrideRow{}, int32_t(0)), StrideRow{}),
 take<0, 2>(SmemLayoutA{})));
using TmeKey = decltype(make_tme_copy(MP31_TME_LOAD{},
 make_tensor(make_gmem_ptr(static_cast<Elem const*>(nullptr)), repeat_like(StrideRow{}, int32_t(0)), StrideRow{}),
 take<0, 2>(SmemLayoutB{})));

__global__ __launch_bounds__(NT, 1) void score_filter(
 TmeRow tme_a, TmeKey tme_b, int rows, int keys, const float* __restrict__ thr,
 const int* __restrict__ runs, int num_runs, float* cand_s, int* cand_p, int* count, int cap, int start) {
 extern __shared__ __align__(256) uint8_t smem[];
 auto& shared = *reinterpret_cast<SharedStorage*>(smem);
 auto* bars = reinterpret_cast<BarrierStorage*>(0);
 mutlass::arch::allocate_async_barriers(sizeof(BarrierStorage) + Barrier::ReservedAsyncBarrierCount);
 typename PipelineA::Params pa;
 pa.transaction_bytes = mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutA{})) * sizeof_bits_v<Elem>);
 pa.num_consumers = MMA_THREADS / 32;
 pa.num_producers = 1;
 PipelineA pipe_a(pa, reinterpret_cast<uint64_t>(&bars->a));
 typename PipelineB::Params pb;
 pb.transaction_bytes = mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutB{})) * sizeof_bits_v<Elem>);
 pb.num_consumers = MMA_THREADS / 32;
 pb.num_producers = 1;
 PipelineB pipe_b(pb, reinterpret_cast<uint64_t>(&bars->b));

 const int m_block = blockIdx.x, m_offset = m_block * BM;
 const int valid_m = min(BM, rows - m_offset);
 const int n_blocks = (keys + BN - 1) / BN;
 for (int i = threadIdx.x; i < BM; i += NT) shared.thr[i] = i < valid_m ? thr[m_offset + i] : INFINITY;
 for (int i = threadIdx.x; i < MMA_SQUADS * BM; i += NT) shared.kept[0][i] = 0;
 for (int i = threadIdx.x; i < WARPS; i += NT) shared.fill[i] = 0;
 // Slots of a row's buffer a squad of a key wave appends to (see _SEGMENT in score_filter.py).
 const int segment = cap / (int(gridDim.y) * MMA_SQUADS);
 const int mma_thread = max(int(threadIdx.x) - 128, 0), squad = mma_thread / 128;
 const int warp = mma_thread / 32, lane = mma_thread % 32;
 const int seg_base = (int(blockIdx.y) * MMA_SQUADS + squad) * segment;

 auto sa = make_tensor(make_smem_ptr(shared.a.data()), SmemLayoutA{});
 auto sb = make_tensor(make_smem_ptr(shared.b.data()), SmemLayoutB{});
 auto write_a = mutlass::make_producer_start_state_warpspecialized<PipelineA>();
 auto write_b = mutlass::make_producer_start_state_warpspecialized<PipelineB>();
 typename PipelineA::PipelineState read_a;
 typename PipelineB::PipelineState read_b, done_b;
 __syncthreads();

 if (threadIdx.x < 32) {
  auto cta_a = tme_a.get_slice(0);
  auto cta_b = tme_b.get_slice(0);
  auto ma = tme_a.get_tme_tensor(make_shape(rows, int(F)));
  auto mb = tme_b.get_tme_tensor(make_shape(keys, int(F)));
  auto ga = local_tile(ma, make_shape(Int<BM>{}, Int<BK>{}), make_coord(_, _));
  auto gb = local_tile(mb, make_shape(Int<BN>{}, Int<BK>{}), make_coord(_, _));
  MUTE_UNROLL
  for (int kt = 0; kt < KTILES; ++kt) {
   pipe_a.producer_acquire(write_a);
   copy(tme_a.with(pipe_a.producer_get_barrier_id(write_a)), cta_a.partition_S(ga(_, _, m_block, kt)),
    cta_a.partition_D(sa(_, _, kt)));
   ++write_a;
  }
  MUTLASS_PRAGMA_NO_UNROLL
  for (int nb = blockIdx.y; nb < n_blocks; nb += gridDim.y) {
   MUTE_UNROLL
   for (int kt = 0; kt < KTILES; ++kt) {
    pipe_b.producer_acquire(write_b);
    copy(tme_b.with(pipe_b.producer_get_barrier_id(write_b)), cta_b.partition_S(gb(_, _, nb, kt)),
     cta_b.partition_D(sb(_, _, write_b.index())));
    ++write_b;
   }
  }
 } else if (threadIdx.x >= 128) {
  TiledMma mma;
  auto thr_mma = mma.get_thread_slice(int(threadIdx.x) - 128);
  decltype(partition_fragment_C(mma, take<0, 2>(ShapeMNK{}))) accs[2];
  auto& acc = accs[0];
  auto coords = thr_mma.partition_C(make_identity_tensor(make_shape(Int<BM>{}, Int<BN>{})));
  auto ra = thr_mma.make_fragment_A(thr_mma.partition_A(sa));
  auto rb = thr_mma.make_fragment_B(thr_mma.partition_B(sb));
  static_assert(ROWS * KEYS == decltype(size(acc))::value, "accumulator rows");
  int row[ROWS], win_lo[ROWS], win_hi[ROWS];
  float bar[ROWS];
  const int col = get<1>(coords(0)), row0 = get<0>(coords(0));
  MUTE_UNROLL
  for (int r = 0; r < ROWS; ++r) {
   row[r] = m_offset + get<0>(coords(r * KEYS));
   bar[r] = shared.thr[get<0>(coords(r * KEYS))];
   // The keys from the row's first window run to its last: a key block outside them is outside the window.
   win_lo[r] = keys, win_hi[r] = 0;
   for (int w = 0; row[r] < rows && w < num_runs; ++w) {
    const int lo = runs[(row[r] * num_runs + w) * 2], hi = runs[(row[r] * num_runs + w) * 2 + 1];
    if (lo < hi) win_lo[r] = min(win_lo[r], lo), win_hi[r] = max(win_hi[r], hi);
   }
  }
  // One kept score: out unless a window run of its row holds it, into the squad's next slot of the row.
  auto emit = [&](float score, int d, int n_offset) {
   const int rl = d & (BM - 1), pos = n_offset + (d >> 6 & (BN - 1)), at_row = m_offset + rl;
   if (d >> 13 & 1) {
    // Almost every key block lies outside the row's window, which its window bit says; the runs are only scanned
    // for the few blocks inside.
    for (int w = 0; w < num_runs; ++w) {
     const int lo = runs[(at_row * num_runs + w) * 2], hi = runs[(at_row * num_runs + w) * 2 + 1];
     if (pos >= lo && pos < hi) return;
    }
   }
   const int at = atomicAdd(&shared.kept[squad][rl], 1);
   if (at < segment) {
    cand_s[size_t(at_row) * cap + seg_base + at] = score;
    cand_p[size_t(at_row) * cap + seg_base + at] = start + pos;
   }
  };
  // Every kept score of one key block, after its MMA: it runs while the next block's MMA does, which is what the
  // squad's second accumulator is for.
  auto filter = [&](auto& acc, int nb, uint32_t windowed) {
   const int n_offset = nb * BN;
   // The scores the row's threshold keeps, found without a branch: a branch a score costs more than the GEMM.
   Mask mask = 0;
   MUTE_UNROLL
   for (int i = 0; i < size(acc); ++i) mask |= Mask(acc(i) >= bar[i / KEYS]) << i;
   if (n_offset + BN > keys) {
    MUTE_UNROLL
    for (int i = 0; i < size(acc); ++i) {
     if (n_offset + get<1>(coords(i)) >= keys) mask &= ~(Mask(1) << i);
    }
   }
   // A lane holds 0.7 of a warp's 23 kept scores: they are listed in the warp's list and written out a lane each,
   // instead of every lane looping as long as the fullest. The slots come from a shared counter, which S5000
   // takes faster than a shuffle scan; the few that do not fit are written out by the lane that found them.
   const int n = sizeof(Mask) == 8 ? __popcll((unsigned long long)mask) : __popc((unsigned)mask);
   int at = n ? atomicAdd(&shared.fill[warp], n) : LIST;
   MUTE_UNROLL
   for (int h = 0; h < PIECES; ++h) {
    uint32_t left = uint32_t(mask >> (h * PIECE)) & ((1u << PIECE) - 1);
    if (!left) continue;
    MUTE_UNROLL
    for (int q = 0; q < PIECE / 4; ++q) {
     const int i = h * PIECE + q * 4;
     shared.spill[q][mma_thread] = make_float4(acc(i), acc(i + 1), acc(i + 2), acc(i + 3));
    }
    do {
     const int j = __ffs(left) - 1, i = h * PIECE + j;
     left &= left - 1;
     const float score = reinterpret_cast<const float*>(&shared.spill[j / 4][mma_thread])[j % 4];
     // The score's row in the tile, key in the block and window bit.
     const int d = (row0 + 16 * (i / KEYS)) | (col + ROW_LANES * (i % KEYS)) << 6 | int(windowed >> (i / KEYS) & 1) << 13;
     if (at < LIST) {
      shared.list_s[warp][at] = score;
      shared.list_d[warp][at] = d;
      ++at;
     } else {
      emit(score, d, n_offset);
     }
    } while (left);
   }
   __syncwarp();
   const int total = shared.fill[warp];
   if (total) {
    for (int e = lane; e < (total < LIST ? total : LIST); e += 32) {
     emit(shared.list_s[warp][e], shared.list_d[warp][e], n_offset);
    }
    __syncwarp();
    if (lane == 0) shared.fill[warp] = 0;
   }
  };
  // Whether each of the thread's rows' window reaches a key block.
  auto window_bits = [&](int nb) {
   uint32_t bits = 0;
   MUTE_UNROLL
   for (int r = 0; r < ROWS; ++r) bits |= uint32_t(nb * BN < win_hi[r] && nb * BN + BN > win_lo[r]) << r;
   return bits;
  };
  // The first feature piece of a key block, left running: the squad's other accumulator is filtered while it does.
  auto issue = [&](auto& acc) {
   mma.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
   MUTE_UNROLL
   for (int t = 0; t < BATCH; ++t) {
    if ((threadIdx.x & 31) == 0) pipe_b.consumer_wait(read_b);
    __syncwarp();
    MUTE_UNROLL
    for (int ki = 0; ki < size<2>(ra); ++ki) gemm(mma, ra(_, _, ki, t), rb(_, _, ki, read_b.index()), acc);
    mma.accumulate_ = MP31::SQMMA::ScaleOut::One;
    ++read_b;
   }
   ::mate::warpsquad_commit_batch();
  };
  // Its remaining pieces, each released as the MMA reading it is done: holding a whole block of them would take
  // the 64 KiB that a second CTA of the multiprocessor needs.
  auto done_batch = [&]() {
   ::mate::warpsquad_wait();
   __syncwarp();
   if ((threadIdx.x & 31) == 0) {
    MUTE_UNROLL
    for (int t = 0; t < BATCH; ++t) {
     pipe_b.consumer_release(done_b);
     ++done_b;
    }
   }
  };
  auto rest = [&](auto& acc) {
   done_batch();
   MUTE_UNROLL
   for (int kt = BATCH; kt < KTILES; kt += BATCH) {
    MUTE_UNROLL
    for (int t = 0; t < BATCH; ++t) {
     if ((threadIdx.x & 31) == 0) pipe_b.consumer_wait(read_b);
     __syncwarp();
     MUTE_UNROLL
     for (int ki = 0; ki < size<2>(ra); ++ki) gemm(mma, ra(_, _, ki, kt + t), rb(_, _, ki, read_b.index()), acc);
     ++read_b;
    }
    ::mate::warpsquad_commit_batch();
    done_batch();
   }
  };
  if ((threadIdx.x & 31) == 0) {
   MUTE_UNROLL
   for (int kt = 0; kt < KTILES; ++kt) {
    pipe_a.consumer_wait(read_a);
    ++read_a;
   }
  }
  __syncwarp();
  // The key blocks of the wave two at a time, so each MMA names its accumulator at build time, which the commit
  // and wait of a squad's batch are matched by.
  int done = -1;
  uint32_t done_windowed = 0;
  bool done_in_1 = false;
  MUTLASS_PRAGMA_NO_UNROLL
  for (int nb = blockIdx.y; nb < n_blocks; nb += 2 * int(gridDim.y)) {
   const uint32_t windowed = window_bits(nb);
   issue(accs[0]);
   if (done >= 0) filter(accs[1], done, done_windowed);
   rest(accs[0]);
   done = nb, done_windowed = windowed, done_in_1 = false;
   const int nb2 = nb + int(gridDim.y);
   if (nb2 >= n_blocks) break;
   const uint32_t windowed2 = window_bits(nb2);
   issue(accs[1]);
   filter(accs[0], done, done_windowed);
   rest(accs[1]);
   done = nb2, done_windowed = windowed2, done_in_1 = true;
  }
  if (done >= 0) {
   if (done_in_1) filter(accs[1], done, done_windowed);
   else filter(accs[0], done, done_windowed);
  }
  // A segment the candidates overflowed takes the row past ``cap``, where the selection falls back to the exact
  // scores of the row.
  __syncwarp();
  if (lane % ROW_LANES == 0) {
   MUTE_UNROLL
   for (int r = 0; r < ROWS; ++r) {
    const int n = shared.kept[squad][row[r] - m_offset];
    if (n) atomicAdd(count + row[r], n > segment ? cap + 1 : n);
   }
  }
 }
}

void run(ffi::TensorView a, ffi::TensorView b, ffi::TensorView thr, ffi::TensorView runs,
 ffi::TensorView cand_s, ffi::TensorView cand_p, ffi::TensorView count,
 int64_t start, int64_t waves) {
 CHECK_INPUT_AND_TYPE(thr, dl_float32);
 CHECK_INPUT_AND_TYPE(runs, dl_int32);
 CHECK_INPUT_AND_TYPE(cand_s, dl_float32);
 CHECK_INPUT_AND_TYPE(cand_p, dl_int32);
 CHECK_INPUT_AND_TYPE(count, dl_int32);
 TVM_FFI_ICHECK_EQ(a.dtype(), dl_float32);
 TVM_FFI_ICHECK_EQ(b.dtype(), dl_float32);
 TVM_FFI_ICHECK_EQ(a.size(1), F);
 TVM_FFI_ICHECK_EQ(b.size(1), F);
 TVM_FFI_ICHECK_EQ(a.stride(1), 1);
 TVM_FFI_ICHECK_EQ(b.stride(1), 1);
 TVM_FFI_ICHECK_EQ(runs.size(0), a.size(0));
 TVM_FFI_ICHECK_EQ(cand_s.size(0), a.size(0));
 TVM_FFI_ICHECK_EQ(cand_p.size(0), a.size(0));
 TVM_FFI_ICHECK_EQ(count.size(0), a.size(0));
 ffi::MUSADeviceGuard guard(a.device().device_id);
 const int rows = int(a.size(0)), keys = int(b.size(0)), cap = int(cand_s.size(1));
 if (rows == 0 || keys == 0) return;
 auto ga = make_tensor(make_gmem_ptr(static_cast<Elem const*>(a.data_ptr())), make_shape(rows, int(F)),
  make_stride(int64_t(a.stride(0)), _1{}));
 auto gb = make_tensor(make_gmem_ptr(static_cast<Elem const*>(b.data_ptr())), make_shape(keys, int(F)),
  make_stride(int64_t(b.stride(0)), _1{}));
 auto tme_a = make_tme_copy(MP31_TME_LOAD{}, ga, take<0, 2>(SmemLayoutA{}));
 auto tme_b = make_tme_copy(MP31_TME_LOAD{}, gb, take<0, 2>(SmemLayoutB{}));
 const int m_blocks = (rows + BM - 1) / BM;
 const int n_blocks = (keys + BN - 1) / BN;
 const dim3 grid(m_blocks, min(int64_t(n_blocks), max(waves, int64_t(1))));
 MATE_MUSA_RUNTIME_CHECK(musaFuncSetAttribute(score_filter, musaFuncAttributeMaxDynamicSharedMemorySize,
  sizeof(SharedStorage)));
 score_filter<<<grid, NT, sizeof(SharedStorage), get_stream(a.device())>>>(tme_a, tme_b, rows, keys,
  static_cast<const float*>(thr.data_ptr()), static_cast<const int*>(runs.data_ptr()), int(runs.size(1)),
  static_cast<float*>(cand_s.data_ptr()), static_cast<int*>(cand_p.data_ptr()), static_cast<int*>(count.data_ptr()),
  cap, int(start));
 MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, run);
