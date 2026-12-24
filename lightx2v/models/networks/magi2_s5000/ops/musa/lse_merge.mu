// Two attentions over disjoint key sets combined into the one they would have been together.
//
// Softmax over a union is its parts weighted by exp(lse - logaddexp), which is six torch ops over three 84 MB
// tensors and one more to put a pair's two tiles back in sequence order. Each of those walks HBM, so the merge
// costs 2.6 ms where the traffic alone is 0.2 ms. Here it is one pass.
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/function.h>

#include "op_utils.hpp"

namespace ffi = tvm::ffi;

__device__ __forceinline__ float from_bf16(uint16_t u) { return __uint_as_float(uint32_t(u) << 16); }

__device__ __forceinline__ uint16_t to_bf16(float f) {
  uint32_t const u = __float_as_uint(f);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);  // round to nearest even
}

// The union's lse and the two parts' weights in it. Neither part is empty often, but a pair that agrees on
// everything leaves one of them nothing, and its lse is -inf over an output that is not a number.
__device__ __forceinline__ void lse_weights(float a, float b, float& merged, float& wa, float& wb) {
  float const high = fmaxf(a, b);
  merged = high > -INFINITY ? high + log1pf(__expf(-fabsf(a - b))) : -INFINITY;
  wa = a > -INFINITY ? __expf(a - merged) : 0.0f;
  wb = b > -INFINITY ? __expf(b - merged) : 0.0f;
}

// Two packed bf16 values of each part, weighed together.
__device__ __forceinline__ uint32_t merge_packed(uint32_t a, uint32_t b, float wa, float wb) {
  uint16_t value[2];
  for (int part = 0; part < 2; ++part) {
    int const shift = 16 * part;
    float acc = 0.0f;
    if (wa != 0.0f) acc += wa * from_bf16(uint16_t(a >> shift));
    if (wb != 0.0f) acc += wb * from_bf16(uint16_t(b >> shift));
    value[part] = to_bf16(acc);
  }
  return uint32_t(value[0]) | (uint32_t(value[1]) << 16);
}

// Blocks come in as [pairs, G, 2, Q, D] - a pair's two tiles next to each other, as the attention wanted them -
// and leave as [2 * pairs, G, Q, D], which is the tile order the rest of window_dsa reads. A lane carries four
// of a row's D values, so the loads are 8 bytes rather than the 2 a value at a time would be.
__global__ void paired_lse_merge(uint16_t const* __restrict__ out_a, float const* __restrict__ lse_a,
                                 uint16_t const* __restrict__ out_b, float const* __restrict__ lse_b,
                                 uint16_t* __restrict__ out, float* __restrict__ lse, int groups, int queries, int dim,
                                 int rows) {
  int const lanes = dim / 4, lane = threadIdx.x % lanes;
  int const row = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
  if (row >= rows * queries) return;
  int const query = row % queries, rest = row / queries;
  int const group = rest % groups, tile = rest / groups;
  int64_t const src = (int64_t((tile >> 1) * groups + group) * 2 + (tile & 1)) * queries + query;

  float merged, wa, wb;
  lse_weights(lse_a[src], lse_b[src], merged, wa, wb);
  if (lane == 0) lse[row] = merged;

  uint2 const pa = reinterpret_cast<uint2 const*>(out_a + src * dim)[lane];
  uint2 const pb = reinterpret_cast<uint2 const*>(out_b + src * dim)[lane];
  reinterpret_cast<uint2*>(out + int64_t(row) * dim)[lane] =
      make_uint2(merge_packed(pa.x, pb.x, wa, wb), merge_packed(pa.y, pb.y, wa, wb));
}

// The window branch's output merged in place over the rows the sparse branch also attended. Same merge, no pair
// to unwind; a row is in one tile only, so no two lanes write the same values.
__global__ void lse_merge_rows(uint16_t* __restrict__ out_a, float const* __restrict__ lse_a,
                               int64_t const* __restrict__ rows, uint16_t const* __restrict__ out_b,
                               float const* __restrict__ lse_b, int heads, int dim, int cells) {
  int const lanes = dim / 4, lane = threadIdx.x % lanes;
  int const cell = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
  if (cell >= cells) return;
  int64_t const target = rows[cell / heads] * heads + cell % heads;

  uint2 const pa = reinterpret_cast<uint2 const*>(out_a + target * dim)[lane];
  uint2 const pb = reinterpret_cast<uint2 const*>(out_b + int64_t(cell) * dim)[lane];
  float merged, wa, wb;
  lse_weights(lse_a[target], lse_b[cell], merged, wa, wb);
  reinterpret_cast<uint2*>(out_a + target * dim)[lane] =
      make_uint2(merge_packed(pa.x, pb.x, wa, wb), merge_packed(pa.y, pb.y, wa, wb));
}

// paired_lse_merge's merge of a pair's two segments, then lse_merge_rows's of that into the window branch's
// output, in one pass: the merged segments never reach HBM, nor the copies that put them in sequence order. Cell
// (i, h) is head h of the tiles' row tile_rows[i] = c * tile + m, at row rows[i] of out_a; its packed query is
// m * hpg + h % hpg of tile c's group h / hpg. The segments' merge is rounded to bf16 as paired_lse_merge stores
// it, so out_a is the two kernels' to the bit. A lane carries eight of a row's D values.
// pos_s / pos_p (or null): where each pair-group block (pair * groups + g) of the shared segment, and each of its two
// private blocks, sits in out_s / out_p when the attention left them in its longest-first order, so that order is
// never undone in memory; null reads them in pair order.
__global__ void paired_lse_merge_rows(uint16_t* __restrict__ out_a, float const* __restrict__ lse_a,
                                      int64_t const* __restrict__ rows, int64_t const* __restrict__ tile_rows,
                                      uint16_t const* __restrict__ out_s, float const* __restrict__ lse_s,
                                      uint16_t const* __restrict__ out_p, float const* __restrict__ lse_p, int tile,
                                      int groups, int queries, int heads, int dim, int cells,
                                      int64_t const* __restrict__ pos_s, int64_t const* __restrict__ pos_p) {
  int const lanes = dim / 8, lane = threadIdx.x % lanes;
  int const cell = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
  if (cell >= cells) return;
  int const head = cell % heads, hpg = heads / groups;
  int const at = int(tile_rows[cell / heads]), c = at / tile, m = at - c * tile;
  int64_t const block = int64_t((c >> 1) * groups + head / hpg), query = m * hpg + head % hpg;
  int64_t const src_s = ((pos_s ? pos_s[block] : block) * 2 + (c & 1)) * queries + query;
  int64_t const src_p = (pos_p ? pos_p[block * 2 + (c & 1)] : block * 2 + (c & 1)) * queries + query;
  int64_t const target = rows[cell / heads] * heads + head;

  float sparse, ws, wp, merged, wa, wb;
  lse_weights(lse_s[src_s], lse_p[src_p], sparse, ws, wp);
  lse_weights(lse_a[target], sparse, merged, wa, wb);
  uint4 const ps = reinterpret_cast<uint4 const*>(out_s + src_s * dim)[lane];
  uint4 const pp = reinterpret_cast<uint4 const*>(out_p + src_p * dim)[lane];
  uint4 const pa = reinterpret_cast<uint4 const*>(out_a + target * dim)[lane];
  reinterpret_cast<uint4*>(out_a + target * dim)[lane] = make_uint4(
      merge_packed(pa.x, merge_packed(ps.x, pp.x, ws, wp), wa, wb),
      merge_packed(pa.y, merge_packed(ps.y, pp.y, ws, wp), wa, wb),
      merge_packed(pa.z, merge_packed(ps.z, pp.z, ws, wp), wa, wb),
      merge_packed(pa.w, merge_packed(ps.w, pp.w, ws, wp), wa, wb));
}

// out_a [N, H, D] bf16 with lse_a [N, H]: its rows ``rows`` [n] (int64, distinct) merged in place with out_b
// [n, H, D] / lse_b [n, H].
void run_lse_merge_rows(ffi::TensorView out_a, ffi::TensorView lse_a, ffi::TensorView rows, ffi::TensorView out_b,
                        ffi::TensorView lse_b) {
  CHECK_INPUT_AND_TYPE(out_a, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(out_b, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(lse_a, dl_float32);
  CHECK_INPUT_AND_TYPE(lse_b, dl_float32);
  CHECK_INPUT_AND_TYPE(rows, dl_int64);
  TVM_FFI_ICHECK_EQ(out_a.ndim(), 3);
  int const heads = out_a.size(1), dim = out_a.size(2);
  int64_t const cells = rows.numel() * heads;
  TVM_FFI_ICHECK_EQ(out_b.numel(), cells * dim);
  TVM_FFI_ICHECK_EQ(lse_b.numel(), cells);
  TVM_FFI_ICHECK_EQ(lse_a.numel(), out_a.size(0) * heads);
  TVM_FFI_ICHECK_EQ(dim % 4, 0);
  TVM_FFI_ICHECK_LE(dim / 4, 256);
  if (cells == 0) return;
  ffi::MUSADeviceGuard guard(out_a.device().device_id);
  // A whole number of cells a block: a cell's lanes must not straddle two blocks, which would merge it twice.
  int const per_block = 256 / (dim / 4), threads = per_block * (dim / 4);
  lse_merge_rows<<<(cells + per_block - 1) / per_block, threads, 0, get_stream(out_a.device())>>>(
      static_cast<uint16_t*>(out_a.data_ptr()), static_cast<float const*>(lse_a.data_ptr()),
      static_cast<int64_t const*>(rows.data_ptr()), static_cast<uint16_t const*>(out_b.data_ptr()),
      static_cast<float const*>(lse_b.data_ptr()), heads, dim, int(cells));
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_lse_merge_rows, run_lse_merge_rows);

// out_a / out_b [pairs, G, 2, Q, D] bf16 with lse_a / lse_b [pairs, G, 2, Q] fp32, merged into out
// [2 * pairs * G, Q, D] and lse [2 * pairs * G, Q].
void run_paired_lse_merge(ffi::TensorView out_a, ffi::TensorView lse_a, ffi::TensorView out_b, ffi::TensorView lse_b,
                          ffi::TensorView out, ffi::TensorView lse) {
  CHECK_INPUT_AND_TYPE(out_a, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(out_b, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(out, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(lse_a, dl_float32);
  CHECK_INPUT_AND_TYPE(lse_b, dl_float32);
  CHECK_INPUT_AND_TYPE(lse, dl_float32);
  TVM_FFI_ICHECK_EQ(out.ndim(), 3);
  int const groups = out_a.size(1), queries = out.size(1), dim = out.size(2);
  int const rows = out.size(0);
  TVM_FFI_ICHECK_EQ(rows, 2 * int(out_a.size(0)) * groups);
  TVM_FFI_ICHECK_EQ(out_a.numel(), out.numel());
  TVM_FFI_ICHECK_EQ(out_b.numel(), out.numel());
  TVM_FFI_ICHECK_EQ(lse.numel(), int64_t(rows) * queries);
  TVM_FFI_ICHECK_EQ(dim % 4, 0);
  TVM_FFI_ICHECK_LE(dim / 4, 256);
  ffi::MUSADeviceGuard guard(out.device().device_id);
  // A whole number of cells a block: a cell's lanes must not straddle two blocks, which would merge it twice.
  int const per_block = 256 / (dim / 4), threads = per_block * (dim / 4);
  paired_lse_merge<<<(rows * queries + per_block - 1) / per_block, threads, 0, get_stream(out.device())>>>(
      static_cast<uint16_t const*>(out_a.data_ptr()), static_cast<float const*>(lse_a.data_ptr()),
      static_cast<uint16_t const*>(out_b.data_ptr()), static_cast<float const*>(lse_b.data_ptr()),
      static_cast<uint16_t*>(out.data_ptr()), static_cast<float*>(lse.data_ptr()), groups, queries, dim, rows);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_paired_lse_merge, run_paired_lse_merge);

// out_a [N, H, D] bf16 with lse_a [N, H]: its rows ``rows`` [n] (int64, distinct) merged in place with the pair
// segments out_s / out_p [pairs, G, 2, Q, D] bf16 (lse [pairs, G, 2, Q] fp32) at the tiles' rows ``tile_rows`` [n]
// (int64, c * tile + m).
static void paired_lse_merge_rows_impl(ffi::TensorView out_a, ffi::TensorView lse_a, ffi::TensorView rows,
                                       ffi::TensorView tile_rows, int64_t tile, ffi::TensorView out_s,
                                       ffi::TensorView lse_s, ffi::TensorView out_p, ffi::TensorView lse_p,
                                       int64_t const* pos_s, int64_t const* pos_p) {
  CHECK_INPUT_AND_TYPE(out_a, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(out_s, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(out_p, dl_bfloat16);
  CHECK_INPUT_AND_TYPE(lse_a, dl_float32);
  CHECK_INPUT_AND_TYPE(lse_s, dl_float32);
  CHECK_INPUT_AND_TYPE(lse_p, dl_float32);
  CHECK_INPUT_AND_TYPE(rows, dl_int64);
  CHECK_INPUT_AND_TYPE(tile_rows, dl_int64);
  TVM_FFI_ICHECK_EQ(out_a.ndim(), 3);
  TVM_FFI_ICHECK_EQ(out_s.ndim(), 5);
  int const heads = out_a.size(1), dim = out_a.size(2);
  int const groups = out_s.size(1), queries = out_s.size(3);
  TVM_FFI_ICHECK_EQ(out_s.size(2), 2);
  TVM_FFI_ICHECK_EQ(out_s.size(4), dim);
  TVM_FFI_ICHECK_EQ(out_p.numel(), out_s.numel());
  TVM_FFI_ICHECK_EQ(lse_s.numel(), out_s.numel() / dim);
  TVM_FFI_ICHECK_EQ(lse_p.numel(), out_s.numel() / dim);
  TVM_FFI_ICHECK_EQ(lse_a.numel(), out_a.size(0) * heads);
  TVM_FFI_ICHECK_EQ(rows.numel(), tile_rows.numel());
  TVM_FFI_ICHECK_EQ(heads % groups, 0);
  TVM_FFI_ICHECK_LE(tile * (heads / groups), queries);
  TVM_FFI_ICHECK_EQ(dim % 8, 0);
  TVM_FFI_ICHECK_LE(dim / 8, 256);
  int64_t const cells = rows.numel() * heads;
  if (cells == 0) return;
  ffi::MUSADeviceGuard guard(out_a.device().device_id);
  // A whole number of cells a block: a cell's lanes must not straddle two blocks, which would merge it twice.
  int const per_block = 256 / (dim / 8), threads = per_block * (dim / 8);
  paired_lse_merge_rows<<<(cells + per_block - 1) / per_block, threads, 0, get_stream(out_a.device())>>>(
      static_cast<uint16_t*>(out_a.data_ptr()), static_cast<float const*>(lse_a.data_ptr()),
      static_cast<int64_t const*>(rows.data_ptr()), static_cast<int64_t const*>(tile_rows.data_ptr()),
      static_cast<uint16_t const*>(out_s.data_ptr()), static_cast<float const*>(lse_s.data_ptr()),
      static_cast<uint16_t const*>(out_p.data_ptr()), static_cast<float const*>(lse_p.data_ptr()), int(tile), groups,
      queries, heads, dim, int(cells), pos_s, pos_p);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}

void run_paired_lse_merge_rows(ffi::TensorView out_a, ffi::TensorView lse_a, ffi::TensorView rows,
                               ffi::TensorView tile_rows, int64_t tile, ffi::TensorView out_s, ffi::TensorView lse_s,
                               ffi::TensorView out_p, ffi::TensorView lse_p) {
  paired_lse_merge_rows_impl(out_a, lse_a, rows, tile_rows, tile, out_s, lse_s, out_p, lse_p, nullptr, nullptr);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_paired_lse_merge_rows, run_paired_lse_merge_rows);

// run_paired_lse_merge_rows with the segments' blocks in their attention order: pos_s [pairs * G] and pos_p
// [pairs * G * 2] (int64) give each block's place in out_s / out_p.
void run_paired_lse_merge_rows_perm(ffi::TensorView out_a, ffi::TensorView lse_a, ffi::TensorView rows,
                                    ffi::TensorView tile_rows, int64_t tile, ffi::TensorView out_s,
                                    ffi::TensorView lse_s, ffi::TensorView out_p, ffi::TensorView lse_p,
                                    ffi::TensorView pos_s, ffi::TensorView pos_p) {
  CHECK_INPUT_AND_TYPE(pos_s, dl_int64);
  CHECK_INPUT_AND_TYPE(pos_p, dl_int64);
  TVM_FFI_ICHECK_EQ(pos_s.numel() * 2, pos_p.numel());
  TVM_FFI_ICHECK_EQ(pos_s.numel(), out_s.size(0) * out_s.size(1));
  paired_lse_merge_rows_impl(out_a, lse_a, rows, tile_rows, tile, out_s, lse_s, out_p, lse_p,
                             static_cast<int64_t const*>(pos_s.data_ptr()), static_cast<int64_t const*>(pos_p.data_ptr()));
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_paired_lse_merge_rows_perm, run_paired_lse_merge_rows_perm);
