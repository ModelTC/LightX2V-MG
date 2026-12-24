// Two neighbouring query tiles' key lists as an intersection and what each keeps to itself.
//
// The tile indexer scores a key by relu features, so every tile's query vector sits in the positive orthant and
// the keys that rank highest rank highest for all of them: neighbouring tiles of the MoE SR agree on 92% of
// their 8192 keys. Attending the agreed keys once with both tiles' query rows instead of twice with one tile's
// halves the key traffic and doubles the rows a key is amortised over, which is where S5000's IndexSparse is
// short - 128 rows a block leaves its MMA waiting on the gather.
//
// A CTA hashes A into a shared-memory table at most half full, looks each of B's keys up in it, marking what it
// finds, so an A key left unmarked afterwards is one only A wants. The table goes with K, not with the sequence
// length (2.1M positions at the 30s SR), and a key costs one insert or lookup, as a bit a position would.
// Nothing is dropped or counted twice, so attention over the three segments merged by their lse is the same
// softmax as before.
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/function.h>

#include "op_utils.hpp"

namespace ffi = tvm::ffi;

constexpr int THREADS = 1024;
// Positions are non-negative, so the sign bit is free to mark an A key B wants too; no marked key is EMPTY.
constexpr uint32_t FOUND = 1u << 31, EMPTY = ~0u;
// S5000 launches a CTA with 128 KiB of shared memory: a table of 32768 slots, so up to 16384 keys a list.
constexpr int MAX_SLOTS = (128 << 10) / sizeof(uint32_t);

// Fibonacci hashing: the top bits of the product, so neighbouring positions land far apart.
__device__ __forceinline__ int slot_of(uint32_t p, int shift) { return int((p * 2654435769u) >> shift); }

__global__ __launch_bounds__(THREADS, 1) void pair_split(int32_t const* __restrict__ lists,
                                                         int32_t* __restrict__ shared, int32_t* __restrict__ priv,
                                                         int32_t* __restrict__ shared_len,
                                                         int32_t* __restrict__ priv_len, int k, int slots,
                                                         int shift, int groups) {
  extern __shared__ uint32_t table[];
  __shared__ int count[3];

  int const pair = blockIdx.x / groups, g = blockIdx.x - pair * groups;
  int32_t const* a = lists + (int64_t(2 * pair) * groups + g) * k;
  int32_t const* b = a + int64_t(groups) * k;
  int32_t* out_shared = shared + int64_t(blockIdx.x) * k;
  int32_t* out_a = priv + int64_t(2 * blockIdx.x) * k;
  int32_t* out_b = out_a + k;

  // Both lists are in registers before the table is cleared: a lane's loads then wait once, not once a key.
  constexpr int PER = MAX_SLOTS / 2 / THREADS;
  uint32_t va[PER], vb[PER];
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    int const i = threadIdx.x + j * THREADS;
    va[j] = i < k ? uint32_t(a[i]) : EMPTY;
    vb[j] = i < k ? uint32_t(b[i]) : EMPTY;
  }
  for (int i = threadIdx.x; i < slots; i += THREADS) table[i] = EMPTY;
  if (threadIdx.x < 3) count[threadIdx.x] = 0;
  __syncthreads();
  // Linear probing. A list never repeats a key, so an insert stops at the first slot it claims.
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    uint32_t const p = va[j];
    if (p == EMPTY) continue;
    int s = slot_of(p, shift);
    while (atomicCAS(&table[s], EMPTY, p) != EMPTY) s = (s + 1) & (slots - 1);
  }
  __syncthreads();

  // No two lanes mark the same slot, and a lookup that reads a slot as it is marked compares it unmarked
  // either way.
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    uint32_t const p = vb[j];
    if (p == EMPTY) continue;
    int s = slot_of(p, shift);
    uint32_t v;
    while ((v = table[s]) != EMPTY && (v & ~FOUND) != p) s = (s + 1) & (slots - 1);
    if (v != EMPTY) {
      atomicOr(&table[s], FOUND);
      out_shared[atomicAdd(&count[0], 1)] = int32_t(p);
    } else {
      out_b[atomicAdd(&count[2], 1)] = int32_t(p);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < slots; i += THREADS) {
    uint32_t const v = table[i];
    if (!(v & FOUND)) out_a[atomicAdd(&count[1], 1)] = int32_t(v);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    shared_len[blockIdx.x] = count[0];
    priv_len[2 * blockIdx.x] = count[1];
    priv_len[2 * blockIdx.x + 1] = count[2];
  }
}

// lists [2 * pairs, G, K] non-negative int32 positions, none repeated inside a list. Writes the pairs'
// intersections to shared [pairs, G, K] and the two remainders to priv [pairs, G, 2, K], each padded to K and as
// long as the matching entry of shared_len [pairs, G] / priv_len [pairs, G, 2] says.
void run(ffi::TensorView lists, ffi::TensorView shared, ffi::TensorView priv, ffi::TensorView shared_len,
         ffi::TensorView priv_len) {
  CHECK_INPUT_AND_TYPE(lists, dl_int32);
  CHECK_INPUT_AND_TYPE(shared, dl_int32);
  CHECK_INPUT_AND_TYPE(priv, dl_int32);
  CHECK_INPUT_AND_TYPE(shared_len, dl_int32);
  CHECK_INPUT_AND_TYPE(priv_len, dl_int32);
  TVM_FFI_ICHECK_EQ(lists.ndim(), 3);
  int const pairs = shared.size(0), groups = lists.size(1), k = lists.size(2);
  TVM_FFI_ICHECK_EQ(lists.size(0), 2 * pairs);
  TVM_FFI_ICHECK_EQ(shared.size(2), k);
  TVM_FFI_ICHECK_EQ(priv.numel(), int64_t(2) * pairs * groups * k);
  TVM_FFI_ICHECK_EQ(shared_len.numel(), int64_t(pairs) * groups);
  TVM_FFI_ICHECK_EQ(priv_len.numel(), int64_t(2) * pairs * groups);
  int slots = 2, shift = 31;
  while (slots < 2 * k) slots <<= 1, --shift;
  TVM_FFI_ICHECK_LE(slots, MAX_SLOTS) << "pair_split hashes a list of at most " << MAX_SLOTS / 2 << " keys";
  ffi::MUSADeviceGuard guard(lists.device().device_id);
  pair_split<<<pairs * groups, THREADS, slots * sizeof(uint32_t), get_stream(lists.device())>>>(
      static_cast<int32_t const*>(lists.data_ptr()), static_cast<int32_t*>(shared.data_ptr()),
      static_cast<int32_t*>(priv.data_ptr()), static_cast<int32_t*>(shared_len.data_ptr()),
      static_cast<int32_t*>(priv_len.data_ptr()), k, slots, shift, groups);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, run);
