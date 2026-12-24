// A narrow linear layer over some rows of a sequence, written straight into those rows of its output: MAGI-2's video
// and audio embedders (48 or 64 channels into 4 * 3072 or 4 * 6144).
//
// The embedding is computed in fp32, which is 2.7x the bf16 it rounds to, so the torch reference walks 24 GB of HBM
// to leave a 5 GB result behind and has to cut the rows into chunks to hold the fp32 at all. Here a block keeps its
// tile of the embedding in registers and only the rounded rows ever reach memory: a 30 s SR rank's 191K video rows
// take 26 ms on one S5000 where the reference takes 83, and 45 without the condition row it adds.
//
// What is left is the arithmetic. 112G multiply-adds at the 8.8 TFLOP/s a thread of 8 by 4 accumulators sustains is
// most of those 26 ms; mudnn's GEMM gets 18 of the card's 23 TFLOP/s on the same shape, so a tile that keeps the
// multiply-add pipes fuller has room to halve this.
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/function.h>

#include "op_utils.hpp"

namespace ffi = tvm::ffi;

// A block embeds kRows rows into kCols columns, kBlockK of the input's channels at a time. Its threads are
// kColLanes columns by kRows / kRowsPerThread rows, and each holds its own tile's accumulators.
constexpr int kThreads = 512;
constexpr int kColLanes = 32;
constexpr int kRowsPerThread = 8;
constexpr int kColsPerThread = 4;
constexpr int kRows = (kThreads / kColLanes) * kRowsPerThread;
constexpr int kCols = kColLanes * kColsPerThread;
constexpr int kBlockK = 16;

__device__ __forceinline__ uint16_t to_bf16(float f) {
  uint32_t const u = __float_as_uint(f);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);  // round to nearest even
}

// A thread's columns of one row, as the single store they are next to each other for.
__device__ __forceinline__ void store_cols(uint16_t* dst, float const (&value)[4]) {
  *reinterpret_cast<uint2*>(dst) = make_uint2(uint32_t(to_bf16(value[0])) | (uint32_t(to_bf16(value[1])) << 16),
                                              uint32_t(to_bf16(value[2])) | (uint32_t(to_bf16(value[3])) << 16));
}

__device__ __forceinline__ void store_cols(float* dst, float const (&value)[4]) {
  *reinterpret_cast<float4*>(dst) = make_float4(value[0], value[1], value[2], value[3]);
}

// out[rows[m], c] = sum_k x[rows[m], k] * weight_t[k, c] + bias[c], plus extra[c] where the row is marked. The
// weight is tiny (2 MB at most) and every row block reads all of it, so it comes out of L2 rather than HBM; the
// rows' own channels are a few hundred bytes each. What is left is the one pass over the output.
template <typename Out>
__global__ void embed_rows_kernel(Out* __restrict__ out, int64_t out_stride, float const* __restrict__ x,
                                  int64_t x_stride, int64_t const* __restrict__ rows,
                                  float const* __restrict__ weight_t, float const* __restrict__ bias,
                                  float const* __restrict__ extra, uint8_t const* __restrict__ extra_mask,
                                  int num_rows, int n, int k) {
  // Neighbouring threads fill a row of the x tile, which is a column of this, so it carries a float of padding to
  // keep their banks apart.
  __shared__ float xs[kBlockK][kRows + 1];
  __shared__ float ws[kBlockK][kCols];
  __shared__ int64_t at[kRows];
  __shared__ bool marked[kRows];

  int const row0 = blockIdx.y * kRows, col0 = blockIdx.x * kCols;
  int const lane = threadIdx.x % kColLanes, group = threadIdx.x / kColLanes;
  int const col = col0 + lane * kColsPerThread;

  if (threadIdx.x < kRows) {
    // Past the last row the block stands in for one that is not there, and nothing is stored for it.
    int64_t const row = row0 + int(threadIdx.x) < num_rows ? rows[row0 + threadIdx.x] : -1;
    at[threadIdx.x] = row;
    marked[threadIdx.x] = extra != nullptr && row >= 0 && extra_mask[row] != 0;
  }
  __syncthreads();

  float acc[kRowsPerThread][kColsPerThread] = {};
  for (int base = 0; base < k; base += kBlockK) {
    for (int t = threadIdx.x; t < kBlockK * kRows; t += kThreads) {
      int const channel = t % kBlockK, m = t / kBlockK;
      xs[channel][m] = at[m] >= 0 && base + channel < k ? x[at[m] * x_stride + base + channel] : 0.0f;
    }
    for (int t = threadIdx.x; t < kBlockK * kCols; t += kThreads) {
      int const channel = t / kCols, c = t % kCols;
      ws[channel][c] = base + channel < k && col0 + c < n ? weight_t[int64_t(base + channel) * n + col0 + c] : 0.0f;
    }
    __syncthreads();
    for (int channel = 0; channel < kBlockK; ++channel) {
      float const* w = &ws[channel][lane * kColsPerThread];
#pragma unroll
      for (int i = 0; i < kRowsPerThread; ++i) {
        float const a = xs[channel][group * kRowsPerThread + i];
#pragma unroll
        for (int j = 0; j < kColsPerThread; ++j) acc[i][j] += a * w[j];
      }
    }
    __syncthreads();
  }
  if (col >= n) return;

  float plain[kColsPerThread], with_extra[kColsPerThread];
#pragma unroll
  for (int j = 0; j < kColsPerThread; ++j) {
    plain[j] = bias[col + j];
    with_extra[j] = extra != nullptr ? plain[j] + extra[col + j] : plain[j];
  }
#pragma unroll
  for (int i = 0; i < kRowsPerThread; ++i) {
    int const m = group * kRowsPerThread + i;
    if (at[m] < 0) continue;
    float const* add = marked[m] ? with_extra : plain;
    float value[kColsPerThread];
#pragma unroll
    for (int j = 0; j < kColsPerThread; ++j) value[j] = acc[i][j] + add[j];
    store_cols(out + at[m] * out_stride + col, value);
  }
}

// out [rows, N] bf16 or fp32 of row stride out_stride: its rows ``rows`` [M] (int64, distinct) set to the fp32
// x [rows, >= K] (row stride x_stride) through weight_t [K, N] and bias [N], rounded once, plus extra [N] on the
// rows the bool extra_mask [rows] marks.
void run(ffi::TensorView out, int64_t out_stride, ffi::TensorView x, int64_t x_stride, ffi::TensorView rows,
         ffi::TensorView weight_t, ffi::TensorView bias, ffi::Optional<ffi::TensorView> extra,
         ffi::Optional<ffi::TensorView> extra_mask) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(out);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(x);
  CHECK_INPUT_TYPE(x, dl_float32);
  CHECK_INPUT_AND_TYPE(rows, dl_int64);
  CHECK_INPUT_AND_TYPE(weight_t, dl_float32);
  CHECK_INPUT_AND_TYPE(bias, dl_float32);
  TVM_FFI_ICHECK(out.dtype() == dl_bfloat16 || out.dtype() == dl_float32);
  TVM_FFI_ICHECK_EQ(out.ndim(), 2);
  TVM_FFI_ICHECK_EQ(x.ndim(), 2);
  TVM_FFI_ICHECK_EQ(weight_t.ndim(), 2);
  int const k = weight_t.size(0), n = weight_t.size(1);
  TVM_FFI_ICHECK_EQ(out.size(1), n);
  TVM_FFI_ICHECK_EQ(bias.numel(), n);
  TVM_FFI_ICHECK_LE(k, x.size(1));
  // A thread's columns are one store, so they must not straddle the end of a row.
  TVM_FFI_ICHECK_EQ(n % kColsPerThread, 0);
  TVM_FFI_ICHECK_EQ(out_stride % kColsPerThread, 0);
  float const* extra_ptr = nullptr;
  uint8_t const* mask_ptr = nullptr;
  if (extra.has_value()) {
    TVM_FFI_ICHECK(extra_mask.has_value());
    CHECK_INPUT_AND_TYPE(extra.value(), dl_float32);
    CHECK_INPUT_AND_TYPE(extra_mask.value(), dl_uint8);
    TVM_FFI_ICHECK_EQ(extra.value().numel(), n);
    TVM_FFI_ICHECK_EQ(extra_mask.value().numel(), x.size(0));
    extra_ptr = static_cast<float const*>(extra.value().data_ptr());
    mask_ptr = static_cast<uint8_t const*>(extra_mask.value().data_ptr());
  }
  if (rows.numel() == 0) return;
  ffi::MUSADeviceGuard guard(out.device().device_id);
  dim3 const grid((n + kCols - 1) / kCols, (rows.numel() + kRows - 1) / kRows);
  musaStream_t const stream = get_stream(out.device());

#define MAGI2_LAUNCH_EMBED_ROWS(T)                                                                            \
  embed_rows_kernel<T><<<grid, kThreads, 0, stream>>>(                                                         \
      static_cast<T*>(out.data_ptr()), out_stride, static_cast<float const*>(x.data_ptr()), x_stride,           \
      static_cast<int64_t const*>(rows.data_ptr()), static_cast<float const*>(weight_t.data_ptr()),             \
      static_cast<float const*>(bias.data_ptr()), extra_ptr, mask_ptr, int(rows.numel()), n, k)

  if (out.dtype() == dl_bfloat16) {
    MAGI2_LAUNCH_EMBED_ROWS(uint16_t);
  } else {
    MAGI2_LAUNCH_EMBED_ROWS(float);
  }
#undef MAGI2_LAUNCH_EMBED_ROWS
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, run);
