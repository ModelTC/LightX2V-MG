// The window_dsa indexer's key selection: the k largest scores of a tile, as positions, in no order. Included by
// musa/topk_select.mu and cuda/topk_select.cu, which define DeviceGuard and CHECK_KERNEL_LAUNCH() and include the
// headers for get_stream and the CHECK_ macros.
//
// torch.topk sorts what it selects. The lists only feed IndexSparse, which reads the keys as a set, so a radix
// selection does: a 4096 bin histogram of the ordered float's top 12 bits names the bin the k-th largest falls in,
// a byte more of it is binned while that bin holds more keys than the candidate buffer, a last read emits every
// key above the bin and moves the bin's keys to the buffer, and passes over the buffer pin the exact threshold.
//
// The MoE SR selects 8192 of 514080 keys for 261 (tile, group) rows a call: a block a row leaves S5000's 56 MPs
// one 2 MB row each to stream with a single block's loads, so every read over the rows is split into slices
// ``slices`` blocks a row share, and the per-row passes in between (picking the bin, refining the candidates) run
// a block a row on what the slices left in global memory. A short row a single block reads (a reference video's
// pool of ~21K keys) takes all of its passes in that block instead, in one launch (``whole_row``).
//
// The keys inside a tile's own window are excluded here rather than by writing -inf over them first. That write
// is a full read and modify of the scores, and the scores are being read anyway.
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <type_traits>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/function.h>

namespace ffi = tvm::ffi;

namespace topk_select {

constexpr int THREADS = 512;
// The first pass bins sign, exponent and three mantissa bits: most of a row's scores share an exponent, so a byte
// would leave the k-th largest's bin holding most of the row.
constexpr int TOP_BITS = 12, TOP_BINS = 1 << TOP_BITS, TOP_SHIFT = 32 - TOP_BITS;
constexpr int BINS = 256;
// A byte a pass takes the 20 bits under the first pass's prefix to 12, 4 and 0.
constexpr int NARROW_PASSES = 3;
// compact's block stages this many kept positions and candidates before spilling to global memory.
constexpr int STAGE_ABOVE = 2048, STAGE_TIES = 4096;
// compact's registers hold two of its blocks a multiprocessor, too few warps to keep a load each in flight for the
// bandwidth: a build that defines these loads a thread's next quad before keeping the current one's, and caps
// compact's registers for more of its blocks a multiprocessor.
#ifndef TOPK_SELECT_PREFETCH
#define TOPK_SELECT_PREFETCH 0
#endif
#ifndef TOPK_SELECT_COMPACT_BLOCKS
#define TOPK_SELECT_COMPACT_BLOCKS 1
#endif
// A sampled row's threshold comes from this many of its keys, a quad of them every (p / 4) / SAMPLE_QUADS.
constexpr int SAMPLE_QUADS = 2048, SAMPLE_KEYS = 4 * SAMPLE_QUADS;
// filter's block stages this many candidates before spilling to global memory, a key's atomic each, and a thread
// loads this many quads before testing them.
constexpr int FILTER_STAGE = 4096, FILTER_LOADS = 2;
// A row's state between the launches; FLOOR is a sampled row's threshold, EXACT marks a row the sample left to the
// two-pass path.
enum { PREFIX, MASK, SHIFT, REMAINING, HELD, WRITTEN, KEPT, TIES, FLOOR, EXACT, STATE_WORDS };

// Floats compare as unsigned ints under this map: set the sign bit of a positive, invert a negative.
__device__ __forceinline__ uint32_t ordered(float f) {
  uint32_t const u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// A tile's window as a bitmap of the positions from its first key on: a window spans a few frames however long
// the pool is, so the bitmap is sized by the widest window rather than by the pool.
struct Window {
  uint32_t const* bits;
  int base, positions;

  __device__ __forceinline__ bool has(int i) const {
    unsigned const offset = unsigned(i - base);
    return offset < unsigned(positions) && ((bits[offset >> 5] >> (offset & 31)) & 1u);
  }

  // Bit j: whether key 4q + j is in the window, from one or two bitmap words rather than a load a key.
  __device__ __forceinline__ uint32_t quad(int q) const {
    int const offset = 4 * q - base;
    if (offset >= 0 && offset + 3 < positions) {
      int const shift = offset & 31;
      uint32_t m = bits[offset >> 5] >> shift;
      if (shift > 28) m |= bits[(offset >> 5) + 1] << (32 - shift);
      return m & 15u;
    }
    if (offset + 3 < 0 || offset >= positions) return 0;
    return uint32_t(has(4 * q)) | uint32_t(has(4 * q + 1)) << 1 | uint32_t(has(4 * q + 2)) << 2 |
           uint32_t(has(4 * q + 3)) << 3;
  }
};

// 0 sits under every ordered float, -inf included, so a windowed key is never selected while the pool has more
// keys outside the window than k - which is what makes the pool sparse in the first place.
__device__ __forceinline__ uint32_t ordered_outside(float f, int i, Window const& window) {
  return window.has(i) ? 0u : ordered(f);
}

struct Args {
  float const* scores;
  int64_t stride_c, stride_g;
  int p, k, groups, slice, words, capacity;
  uint32_t const* bits;
  int const* bases;
  int* state;
  int* hist;
  int32_t* out;
  int64_t out_c, out_g;
  int start;
  uint32_t* candidate_keys;
  int* candidate_positions;
  // The rank in a row's sample that sets its threshold; 0 reads every row twice.
  int sample_rank;
};

// Whether the two-pass kernels skip row r, settled by its sample.
__device__ __forceinline__ bool sampled(Args const& a, int r) {
  return a.sample_rank && !a.state[r * STATE_WORDS + EXACT];
}

// Row r's list in ``out``, and the key row it holds for position i: (start + i) * groups + group, of the keys
// [S, groups] the pool starts ``start`` into, viewed [S * groups].
struct List {
  int32_t* out;
  int groups, offset;
  __device__ __forceinline__ int32_t row(int i) const { return i * groups + offset; }
};

__device__ __forceinline__ List list_of(Args const& a, int r) {
  int const c = r / a.groups, g = r - c * a.groups;
  return List{a.out + int64_t(c) * a.out_c + int64_t(g) * a.out_g, a.groups, a.start * a.groups + g};
}

// The slice of row r (= tile * groups + group) that block s of the row reads.
struct Slice {
  float const* scores;
  int begin, end;
  Window window;
  bool vectorise;
};

__device__ __forceinline__ Slice slice_of(Args const& a, int r, int s) {
  int const c = r / a.groups;
  float const* scores = a.scores + int64_t(c) * a.stride_c + int64_t(r - c * a.groups) * a.stride_g;
  int const begin = s * a.slice;
  bool const vectorise = (a.p & 3) == 0 && (a.slice & 3) == 0 && (uintptr_t(scores) & 15) == 0;
  Window const window{a.bits + int64_t(c) * a.words, a.bases[c], a.words * 32};
  return Slice{scores, begin, min(a.p, begin + a.slice), window, vectorise};
}

// Every score of a slice, four to a load where the row allows it: the scan is memory bound and a thread's next
// load should not wait on what it did with the previous one.
template <typename Body>
__device__ __forceinline__ void for_each_score(Slice const& s, Body body) {
  if (s.vectorise) {
    auto const* quads = reinterpret_cast<float4 const*>(s.scores);
    for (int q = s.begin / 4 + threadIdx.x; q < s.end / 4; q += THREADS) {
      float4 const f = quads[q];
      uint32_t const in = s.window.quad(q);
      body(4 * q, in & 1u ? 0u : ordered(f.x));
      body(4 * q + 1, in & 2u ? 0u : ordered(f.y));
      body(4 * q + 2, in & 4u ? 0u : ordered(f.z));
      body(4 * q + 3, in & 8u ? 0u : ordered(f.w));
    }
  } else {
    for (int i = s.begin + threadIdx.x; i < s.end; i += THREADS) body(i, ordered_outside(s.scores[i], i, s.window));
  }
}

// The bin of ``NBINS`` the k-th largest falls in, scanning down from the top: every thread sums a run of bins, a
// scan over the threads names the run, and its thread finds the bin. scratch[1] is left holding how many of the k
// that bin still owes once every bin above it is taken. The scan runs by shuffles within a warp and over the warps'
// sums: a step a barrier costs more than the bins (S5000).
template <int NBINS>
__device__ int split_bin(int const* bins, int k, int* sums, int* scratch) {
  constexpr int PER = NBINS > THREADS ? NBINS / THREADS : 1, WARPS = THREADS / 32;
  int const hi = NBINS - 1 - int(threadIdx.x) * PER, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  // No thread names a bin when the bins hold fewer than k between them, which a caller counting one thing and
  // keeping another leaves them doing; the lowest bin, owing all of k, is then the answer closest to the keys the
  // row actually has. Seeding it here rather than after the scan costs no barrier: the thread that does name a
  // bin writes two barriers further down.
  if (threadIdx.x == 0) scratch[0] = 0, scratch[1] = k;
  int own = 0;
  if (hi >= 0) {
    for (int j = 0; j < PER; ++j) own += bins[hi - j];
  }
  int through = own;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    int const below = __shfl_up_sync(0xffffffffu, through, offset);
    if (lane >= offset) through += below;
  }
  if (lane == 31) sums[warp] = through;
  __syncthreads();
  if (warp == 0) {
    int const total = lane < WARPS ? sums[lane] : 0;
    int before = total;
#pragma unroll
    for (int offset = 1; offset < WARPS; offset <<= 1) {
      int const below = __shfl_up_sync(0xffffffffu, before, offset);
      if (lane >= offset) before += below;
    }
    if (lane < WARPS) sums[WARPS + lane] = before - total;
  }
  __syncthreads();
  through += sums[WARPS + warp];
  int const above = through - own;
  if (above < k && through >= k) {
    int taken = above, bin = hi;
    for (; bin > hi - PER + 1; --bin) {
      if (taken + bins[bin] >= k) break;
      taken += bins[bin];
    }
    scratch[0] = bin;
    scratch[1] = k - taken;
  }
  __syncthreads();
  return scratch[0];
}

// The tiles' window runs as bitmaps of ``words`` words from each tile's first window key (``bases``): a thread a
// word, from the runs that meet it.
__global__ __launch_bounds__(THREADS) void mark_windows(int32_t const* __restrict__ runs, int num_runs, int words,
                                                        uint32_t* bits, int* bases) {
  __shared__ int base;
  runs += int64_t(blockIdx.x) * num_runs * 2;
  bits += int64_t(blockIdx.x) * words;
  if (threadIdx.x == 0) base = INT_MAX;
  __syncthreads();
  for (int r = threadIdx.x; r < num_runs; r += THREADS) {
    if (runs[2 * r] < runs[2 * r + 1]) atomicMin(&base, runs[2 * r]);
  }
  __syncthreads();
  int const first = base == INT_MAX ? 0 : base;
  for (int w = threadIdx.x; w < words; w += THREADS) {
    int const lo = first + 32 * w;
    uint32_t m = 0;
    for (int r = 0; r < num_runs; ++r) {
      int const b = max(runs[2 * r], lo), e = min(runs[2 * r + 1], lo + 32);
      if (b < e) m |= (e - b == 32 ? 0xffffffffu : (1u << (e - b)) - 1) << (b - lo);
    }
    bits[w] = m;
  }
  if (threadIdx.x == 0) bases[blockIdx.x] = first;
}

// Every key of a slice into ``bins`` by its top 12 bits.
__device__ __forceinline__ void count_top_bins(Slice const& s, int* bins) {
  if (s.vectorise) {
    // Most of a row's scores fall in a few bins and the atomics on a bin serialise, so a quad's keys that share a
    // bin go in with one.
    auto const* quads = reinterpret_cast<float4 const*>(s.scores);
    for (int q = s.begin / 4 + threadIdx.x; q < s.end / 4; q += THREADS) {
      float4 const f = quads[q];
      uint32_t const in = s.window.quad(q);
      uint32_t const b0 = (in & 1u ? 0u : ordered(f.x)) >> TOP_SHIFT, b1 = (in & 2u ? 0u : ordered(f.y)) >> TOP_SHIFT;
      uint32_t const b2 = (in & 4u ? 0u : ordered(f.z)) >> TOP_SHIFT, b3 = (in & 8u ? 0u : ordered(f.w)) >> TOP_SHIFT;
      atomicAdd(&bins[b0], 1 + (b1 == b0) + (b2 == b0) + (b3 == b0));
      if (b1 != b0) atomicAdd(&bins[b1], 1 + (b2 == b1) + (b3 == b1));
      if (b2 != b0 && b2 != b1) atomicAdd(&bins[b2], 1 + (b3 == b2));
      if (b3 != b0 && b3 != b1 && b3 != b2) atomicAdd(&bins[b3], 1);
    }
  } else {
    for_each_score(s, [&](int, uint32_t u) { atomicAdd(&bins[u >> TOP_SHIFT], 1); });
  }
}

// Pass 0 bins every key's top 12 bits; a later pass bins the next byte of the keys under the row's prefix, for the
// rows whose bin still holds more keys than the candidate buffer. Grid (slices, rows).
__global__ __launch_bounds__(THREADS) void histogram(Args a, int pass) {
  __shared__ int bins[TOP_BINS];
  int const r = blockIdx.y;
  int const* state = a.state + r * STATE_WORDS;
  uint32_t prefix = 0, mask = 0;
  int down = 0;
  if (sampled(a, r)) return;
  if (pass) {
    if (state[HELD] <= a.capacity || state[SHIFT] == 0) return;
    prefix = state[PREFIX], mask = state[MASK], down = max(state[SHIFT] - 8, 0);
  }
  int const n = pass ? BINS : TOP_BINS;
  for (int i = threadIdx.x; i < n; i += THREADS) bins[i] = 0;
  __syncthreads();
  Slice const s = slice_of(a, r, blockIdx.x);
  if (pass) {
    for_each_score(s, [&](int, uint32_t u) {
      if ((u & mask) == prefix) atomicAdd(&bins[(u >> down) & 0xffu], 1);
    });
  } else {
    count_top_bins(s, bins);
  }
  __syncthreads();
  int* hist = a.hist + int64_t(r) * TOP_BINS;
  for (int i = threadIdx.x; i < n; i += THREADS) {
    if (bins[i]) atomicAdd(&hist[i], bins[i]);
  }
}

// The bin a pass's histogram puts the k-th largest in becomes more of the row's prefix; the histogram is left
// zeroed for the next pass. A block a row.
__global__ __launch_bounds__(THREADS) void pick_bin(Args a, int pass) {
  __shared__ int bins[TOP_BINS];
  __shared__ int sums[THREADS];
  __shared__ int scratch[2];
  int const r = blockIdx.x;
  if (sampled(a, r)) return;
  int* state = a.state + r * STATE_WORDS;
  int* hist = a.hist + int64_t(r) * TOP_BINS;
  int const held = state[HELD], shift = state[SHIFT], remaining = state[REMAINING];
  if (pass && (held <= a.capacity || shift == 0)) return;
  int const n = pass ? BINS : TOP_BINS;
  for (int i = threadIdx.x; i < n; i += THREADS) bins[i] = hist[i], hist[i] = 0;
  __syncthreads();
  if (pass == 0) {
    int const top = split_bin<TOP_BINS>(bins, a.k, sums, scratch);
    if (threadIdx.x == 0) {
      state[PREFIX] = top << TOP_SHIFT, state[MASK] = ~0u << TOP_SHIFT, state[SHIFT] = TOP_SHIFT;
      state[REMAINING] = scratch[1], state[HELD] = bins[top];
      state[WRITTEN] = 0, state[KEPT] = 0, state[TIES] = 0;
    }
    return;
  }
  int const down = max(shift - 8, 0);
  int const bin = split_bin<BINS>(bins, remaining, sums, scratch);
  if (threadIdx.x == 0) {
    state[PREFIX] |= bin << down, state[MASK] |= 0xffu << down, state[SHIFT] = down;
    state[REMAINING] = scratch[1], state[HELD] = bins[bin];
  }
}

// A slice's keys of a four-aligned row: positions whose key's ``mask`` bits beat ``prefix`` go to ``out``, and the
// keys that tie it, with their positions, to the candidates. Taking every key's slot by an atomic on the row's
// counters serialises the row on the atomics' returns, so a warp counts what its lanes keep of four keys each by
// ballots (cheaper than a shuffle scan on S5000) and one lane takes the warp's slots - in the block's shared
// stage, which the block copies out with one atomic a list at the end; a warp past the stage's end takes its slots
// on the row's counters instead. Summing over the block every pass costs more in barriers than it saves.
__device__ __forceinline__ void keep_quads(Slice const& s, uint32_t prefix, uint32_t mask, uint32_t floor, int capacity,
                                           List const& list, uint32_t* keys, int* positions, int* written, int* kept) {
  __shared__ int stage_above[STAGE_ABOVE], stage_positions[STAGE_TIES];
  __shared__ uint32_t stage_keys[STAGE_TIES];
  __shared__ int count[2], base[2];
  if (threadIdx.x == 0) count[0] = 0, count[1] = 0;
  __syncthreads();
  auto const* quads = reinterpret_cast<float4 const*>(s.scores);
  int const lane = threadIdx.x & 31;
  uint32_t const lower = (1u << lane) - 1;
  int const end = s.end / 4;
#if TOPK_SELECT_PREFETCH
  float4 next = s.begin / 4 + int(threadIdx.x) < end ? quads[s.begin / 4 + threadIdx.x] : make_float4(0, 0, 0, 0);
#endif
  for (int first = s.begin / 4; first < end; first += THREADS) {
    int const q = first + threadIdx.x;
    uint32_t u[4] = {0, 0, 0, 0};
    bool const valid = q < end;
#if TOPK_SELECT_PREFETCH
    float4 const f = next;
    if (q + THREADS < end) next = quads[q + THREADS];
#endif
    if (valid) {
#if !TOPK_SELECT_PREFETCH
      float4 const f = quads[q];
#endif
      uint32_t const in = s.window.quad(q);
      u[0] = in & 1u ? 0u : ordered(f.x);
      u[1] = in & 2u ? 0u : ordered(f.y);
      u[2] = in & 4u ? 0u : ordered(f.z);
      u[3] = in & 8u ? 0u : ordered(f.w);
    }
    uint32_t up[4], tie[4];
    int above = 0, tying = 0, warp_above = 0, warp_tying = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t const m = u[j] & mask;
      up[j] = __ballot_sync(0xffffffffu, valid && m > prefix);
      tie[j] = __ballot_sync(0xffffffffu, valid && m == prefix && u[j] >= floor);
      above += __popc(up[j] & lower), tying += __popc(tie[j] & lower);
      warp_above += __popc(up[j]), warp_tying += __popc(tie[j]);
    }
    if (!(warp_above | warp_tying)) continue;
    int slot_above = 0, slot_tying = 0, spill_above = 0, spill_tying = 0;
    if (lane == 0) {
      if (warp_above) slot_above = atomicAdd(&count[0], warp_above);
      if (warp_tying) slot_tying = atomicAdd(&count[1], warp_tying);
      int const over_above = min(slot_above + warp_above - STAGE_ABOVE, warp_above);
      int const over_tying = min(slot_tying + warp_tying - STAGE_TIES, warp_tying);
      if (over_above > 0) spill_above = atomicAdd(written, over_above);
      if (over_tying > 0) spill_tying = atomicAdd(kept, over_tying);
    }
    slot_above = __shfl_sync(0xffffffffu, slot_above, 0);
    slot_tying = __shfl_sync(0xffffffffu, slot_tying, 0);
    spill_above = __shfl_sync(0xffffffffu, spill_above, 0) - max(slot_above, STAGE_ABOVE);
    spill_tying = __shfl_sync(0xffffffffu, spill_tying, 0) - max(slot_tying, STAGE_TIES);
    above += slot_above, tying += slot_tying;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (up[j] >> lane & 1) {
        if (above < STAGE_ABOVE) {
          stage_above[above] = 4 * q + j;
        } else {
          list.out[spill_above + above] = list.row(4 * q + j);
        }
        ++above;
      } else if (tie[j] >> lane & 1) {
        if (tying < STAGE_TIES) {
          stage_keys[tying] = u[j];
          stage_positions[tying] = 4 * q + j;
        } else if (spill_tying + tying < capacity) {
          keys[spill_tying + tying] = u[j];
          positions[spill_tying + tying] = 4 * q + j;
        }
        ++tying;
      }
    }
  }
  __syncthreads();
  int const staged_above = min(count[0], STAGE_ABOVE), staged_tying = min(count[1], STAGE_TIES);
  if (threadIdx.x == 0) {
    base[0] = staged_above ? atomicAdd(written, staged_above) : 0;
    base[1] = staged_tying ? atomicAdd(kept, staged_tying) : 0;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < staged_above; i += THREADS) list.out[base[0] + i] = list.row(stage_above[i]);
  for (int i = threadIdx.x; i < min(staged_tying, capacity - base[1]); i += THREADS) {
    keys[base[1] + i] = stage_keys[i];
    positions[base[1] + i] = stage_positions[i];
  }
}

// The rows' last read: keys above the prefix are in and the keys under it become candidates. A row whose prefix is
// the k-th largest itself (its bin outgrew the buffer down to the last bit) takes its ties straight to ``out``.
// Grid (slices, rows).
__global__ __launch_bounds__(THREADS, TOPK_SELECT_COMPACT_BLOCKS) void compact(Args a) {
  int const r = blockIdx.y;
  if (sampled(a, r)) return;
  int* state = a.state + r * STATE_WORDS;
  uint32_t const prefix = state[PREFIX], mask = state[MASK];
  int const shift = state[SHIFT], remaining = state[REMAINING];
  Slice const s = slice_of(a, r, blockIdx.x);
  List const list = list_of(a, r);
  if (shift == 0) {
    for_each_score(s, [&](int i, uint32_t u) {
      if (u > prefix) {
        list.out[atomicAdd(&state[WRITTEN], 1)] = list.row(i);
      } else if (u == prefix && atomicAdd(&state[TIES], 1) < remaining) {
        list.out[atomicAdd(&state[WRITTEN], 1)] = list.row(i);
      }
    });
    return;
  }
  uint32_t* keys = a.candidate_keys + int64_t(r) * a.capacity;
  int* positions = a.candidate_positions + int64_t(r) * a.capacity;
  if (s.vectorise) {
    keep_quads(s, prefix, mask, 0u, a.capacity, list, keys, positions, &state[WRITTEN], &state[KEPT]);
  } else {
    for_each_score(s, [&](int i, uint32_t u) {
      if ((u & mask) > prefix) {
        list.out[atomicAdd(&state[WRITTEN], 1)] = list.row(i);
      } else if ((u & mask) == prefix) {
        int const j = atomicAdd(&state[KEPT], 1);
        keys[j] = u;
        positions[j] = i;
      }
    });
  }
}

// A row's threshold: the floor of the 20-bit bin of the ``sample_rank``-th largest of SAMPLE_KEYS of its keys, spread
// evenly over the row, which the row's k largest lie above unless the row is far from evenly spread. The sampled
// row's list is then every key from the threshold up, which refine resolves from the top (shift 32). A row whose
// threshold is a window key's 0, or whose sample has more keys from the threshold up than the candidate buffer would
// hold, takes the two-pass path. Most keys share a byte's bin, so the first pass bins 12 bits, as histogram does.
// A block a row; rows of four-aligned, 16-byte-aligned scores only.
__global__ __launch_bounds__(THREADS) void sample(Args a) {
  constexpr int PER = SAMPLE_QUADS / THREADS, NEXT_SHIFT = TOP_SHIFT - 8;
  __shared__ int bins[TOP_BINS];
  __shared__ int sums[THREADS];
  __shared__ int scratch[2];
  __shared__ int above;
  int const r = blockIdx.x;
  int* state = a.state + r * STATE_WORDS;
  Slice const s = slice_of(a, r, 0);
  auto const* quads = reinterpret_cast<float4 const*>(s.scores);
  int64_t const quad_count = a.p / 4;
  uint32_t u[4 * PER];
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    int const q = int((int64_t(j * THREADS + threadIdx.x) * quad_count) / SAMPLE_QUADS);
    float4 const f = quads[q];
    uint32_t const in = s.window.quad(q);
    u[4 * j] = in & 1u ? 0u : ordered(f.x);
    u[4 * j + 1] = in & 2u ? 0u : ordered(f.y);
    u[4 * j + 2] = in & 4u ? 0u : ordered(f.z);
    u[4 * j + 3] = in & 8u ? 0u : ordered(f.w);
  }
  for (int i = threadIdx.x; i < TOP_BINS; i += THREADS) bins[i] = 0;
  if (threadIdx.x == 0) above = 0;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4 * PER; ++j) atomicAdd(&bins[u[j] >> TOP_SHIFT], 1);
  __syncthreads();
  uint32_t const top = split_bin<TOP_BINS>(bins, a.sample_rank, sums, scratch);
  int const remaining = scratch[1];
  for (int i = threadIdx.x; i < BINS; i += THREADS) bins[i] = 0;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4 * PER; ++j) {
    if (u[j] >> TOP_SHIFT == top) atomicAdd(&bins[(u[j] >> NEXT_SHIFT) & 0xffu], 1);
  }
  __syncthreads();
  uint32_t const prefix = top << TOP_SHIFT | uint32_t(split_bin<BINS>(bins, remaining, sums, scratch)) << NEXT_SHIFT;
  int own = 0;
#pragma unroll
  for (int j = 0; j < 4 * PER; ++j) own += u[j] >= prefix;
  atomicAdd(&above, own);
  __syncthreads();
  if (threadIdx.x == 0) {
    bool const exact = prefix == 0 || int64_t(above) * a.p * 5 / (4 * SAMPLE_KEYS) > a.capacity;
    state[EXACT] = exact, state[FLOOR] = int(prefix);
    state[PREFIX] = 0, state[MASK] = 0, state[SHIFT] = 32, state[REMAINING] = a.k;
    state[HELD] = 0, state[WRITTEN] = 0, state[KEPT] = 0, state[TIES] = 0;
  }
}

// A sampled row's one read: its keys from the threshold up, with their positions, become its candidates; a list
// past the buffer is counted, not written. Few keys pass, but most warps' loads hold one, so a lane takes its own
// keys' slots by atomics rather than its warp counting by ballots, which cost S5000 a third of the read; the
// window's bits are read only for a passing quad: a window key is 0, under every threshold. A thread keeps
// FILTER_LOADS quads in flight. Grid (slices, rows).
__global__ __launch_bounds__(THREADS) void filter(Args a) {
  __shared__ uint32_t stage_keys[FILTER_STAGE];
  __shared__ int stage_positions[FILTER_STAGE];
  __shared__ int count, base;
  int const r = blockIdx.y;
  if (!sampled(a, r)) return;
  int* state = a.state + r * STATE_WORDS;
  uint32_t const floor = uint32_t(state[FLOOR]);
  Slice const s = slice_of(a, r, blockIdx.x);
  uint32_t* keys = a.candidate_keys + int64_t(r) * a.capacity;
  int* positions = a.candidate_positions + int64_t(r) * a.capacity;
  if (threadIdx.x == 0) count = 0;
  __syncthreads();
  auto const* quads = reinterpret_cast<float4 const*>(s.scores);
  int const end = s.end / 4;
  // From a non-negative threshold up, ordered(f) >= floor is the bits of f, as a signed int, against floor's
  // without its sign bit: one compare a key, the order's map only for the few that pass.
  auto scan = [&](auto non_negative) {
    int const bar = int(floor & 0x7fffffffu);
    auto passes = [&](float x) {
      return decltype(non_negative)::value ? int(__float_as_uint(x)) >= bar : ordered(x) >= floor;
    };
    for (int first = s.begin / 4 + int(threadIdx.x); first - int(threadIdx.x) < end; first += FILTER_LOADS * THREADS) {
      float4 f[FILTER_LOADS];
      uint32_t hits[FILTER_LOADS], any = 0;
#pragma unroll
      for (int l = 0; l < FILTER_LOADS; ++l) {
        int const q = first + l * THREADS;
        f[l] = q < end ? quads[q] : make_float4(0.f, 0.f, 0.f, 0.f);
      }
#pragma unroll
      for (int l = 0; l < FILTER_LOADS; ++l) {
        bool const valid = first + l * THREADS < end;
        hits[l] = uint32_t(valid && passes(f[l].x)) | uint32_t(valid && passes(f[l].y)) << 1 |
                  uint32_t(valid && passes(f[l].z)) << 2 | uint32_t(valid && passes(f[l].w)) << 3;
        any |= hits[l];
      }
      if (!any) continue;
#pragma unroll
      for (int l = 0; l < FILTER_LOADS; ++l) {
        int const q = first + l * THREADS;
        uint32_t hit = hits[l];
        if (!hit) continue;
        hit &= ~s.window.quad(q);
        uint32_t const u[4] = {ordered(f[l].x), ordered(f[l].y), ordered(f[l].z), ordered(f[l].w)};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          if (hit >> k & 1) {
            int const slot = atomicAdd(&count, 1);
            if (slot < FILTER_STAGE) {
              stage_keys[slot] = u[k];
              stage_positions[slot] = 4 * q + k;
            } else {
              int const at = atomicAdd(&state[KEPT], 1);
              if (at < a.capacity) {
                keys[at] = u[k];
                positions[at] = 4 * q + k;
              }
            }
          }
        }
      }
    }
  };
  if (floor >= 0x80000000u) {
    scan(std::true_type{});
  } else {
    scan(std::false_type{});
  }
  __syncthreads();
  int const staged = min(count, FILTER_STAGE);
  if (threadIdx.x == 0) base = staged ? atomicAdd(&state[KEPT], staged) : 0;
  __syncthreads();
  for (int i = threadIdx.x; i < min(staged, a.capacity - base); i += THREADS) {
    keys[base + i] = stage_keys[i];
    positions[base + i] = stage_positions[i];
  }
}

// A sampled row's list holds its k largest if it has k keys and fit the buffer; otherwise the row goes the
// two-pass way. A thread a row.
__global__ __launch_bounds__(THREADS) void settle(Args a, int rows) {
  int const r = blockIdx.x * THREADS + threadIdx.x;
  if (r >= rows || !sampled(a, r)) return;
  int* state = a.state + r * STATE_WORDS;
  int const kept = state[KEPT];
  if (kept < a.k || kept > a.capacity) {
    state[EXACT] = 1;
  } else {
    state[HELD] = kept;
  }
}

// The candidates' remaining bytes a pass each (a sampled row's first 12 bits at once, as histogram's first pass),
// then the keys above the k-th largest and as many of its ties as the row still owes. ``bins`` (TOP_BINS),
// ``sums`` (THREADS) and ``scratch`` (4: split bin, what it owes, positions written, ties seen) are the block's
// shared memory. The row's state comes in as arguments: a block that has just written it has it in registers, and
// reading a word back out of global memory inside the block that wrote it is what the caller must not do.
__device__ __forceinline__ void refine_row(Args const& a, int r, int* bins, int* sums, int* scratch, uint32_t prefix,
                                           uint32_t mask, int shift, int remaining, int held, int written) {
  if (shift == 0) return;
  uint32_t const* keys = a.candidate_keys + int64_t(r) * a.capacity;
  int const* positions = a.candidate_positions + int64_t(r) * a.capacity;
  auto each = [&](auto body) {
    for (int j = threadIdx.x; j < held; j += THREADS) body(positions[j], keys[j]);
  };
  while (shift > 0) {
    bool const top = shift == 32;
    shift = top ? TOP_SHIFT : max(shift - 8, 0);
    uint32_t const bin_mask = top ? TOP_BINS - 1 : BINS - 1;
    for (int i = threadIdx.x; i <= int(bin_mask); i += THREADS) bins[i] = 0;
    __syncthreads();
    each([&](int, uint32_t u) {
      if ((u & mask) == prefix) atomicAdd(&bins[(u >> shift) & bin_mask], 1);
    });
    __syncthreads();
    int const bin =
        top ? split_bin<TOP_BINS>(bins, remaining, sums, scratch) : split_bin<BINS>(bins, remaining, sums, scratch);
    prefix |= uint32_t(bin) << shift;
    mask |= bin_mask << shift;
    remaining = scratch[1];
    __syncthreads();
  }
  if (threadIdx.x == 0) scratch[2] = written, scratch[3] = 0;
  __syncthreads();
  // A key's slot by an atomic of its own serialises the row on one shared word; a warp takes its keys' at once.
  List const list = list_of(a, r);
  int const lane = threadIdx.x & 31;
  uint32_t const lower = (1u << lane) - 1;
  for (int first = 0; first < held; first += THREADS) {
    int const j = first + threadIdx.x;
    uint32_t const u = j < held ? keys[j] : 0u;
    bool const tie = j < held && u == prefix;
    uint32_t const ties = __ballot_sync(0xffffffffu, tie);
    int seen = 0;
    if (ties && lane == 0) seen = atomicAdd(&scratch[3], __popc(ties));
    seen = __shfl_sync(0xffffffffu, seen, 0) + __popc(ties & lower);
    bool const take = (j < held && u > prefix) || (tie && seen < remaining);
    uint32_t const taken = __ballot_sync(0xffffffffu, take);
    if (!taken) continue;
    int slot = 0;
    if (lane == 0) slot = atomicAdd(&scratch[2], __popc(taken));
    slot = __shfl_sync(0xffffffffu, slot, 0) + __popc(taken & lower);
    if (take) list.out[slot] = list.row(positions[j]);
  }
}

// A block a row.
__global__ __launch_bounds__(THREADS) void refine(Args a) {
  __shared__ int bins[TOP_BINS];
  __shared__ int sums[THREADS];
  __shared__ int scratch[4];
  int const* state = a.state + blockIdx.x * STATE_WORDS;
  refine_row(a, blockIdx.x, bins, sums, scratch, state[PREFIX], state[MASK], state[SHIFT], state[REMAINING],
             state[HELD], state[WRITTEN]);
}

// An unsampled four-aligned row a single block reads: histogram's and pick_bin's passes on the block's own bins,
// compact's read, and refine's passes, in one launch. A launch a pass leaves a short row to the passes' fixed
// costs: over 2048 rows of 21056 keys S5000 took 1.38 ms by ten launches, whose reads take 0.13. The block alone
// writes the row's list and candidates, so a warp takes its slots from shared counters and writes them in place,
// without compact's stage. A block a row.
__global__ __launch_bounds__(THREADS) void whole_row(Args a) {
  __shared__ int bins[TOP_BINS];
  __shared__ int sums[THREADS];
  __shared__ int scratch[4];
  int const r = blockIdx.x;
  Slice const s = slice_of(a, r, 0);
  for (int i = threadIdx.x; i < TOP_BINS; i += THREADS) bins[i] = 0;
  __syncthreads();
  count_top_bins(s, bins);
  __syncthreads();
  int const top = split_bin<TOP_BINS>(bins, a.k, sums, scratch);
  uint32_t prefix = uint32_t(top) << TOP_SHIFT, mask = ~0u << TOP_SHIFT;
  int shift = TOP_SHIFT, remaining = scratch[1], held = bins[top];
  __syncthreads();
  while (held > a.capacity && shift > 0) {
    int const down = max(shift - 8, 0);
    for (int i = threadIdx.x; i < BINS; i += THREADS) bins[i] = 0;
    __syncthreads();
    for_each_score(s, [&](int, uint32_t u) {
      if ((u & mask) == prefix) atomicAdd(&bins[(u >> down) & 0xffu], 1);
    });
    __syncthreads();
    int const bin = split_bin<BINS>(bins, remaining, sums, scratch);
    prefix |= uint32_t(bin) << down, mask |= 0xffu << down, shift = down;
    remaining = scratch[1], held = bins[bin];
    __syncthreads();
  }
  // scratch[2], scratch[3]: positions written to the list, keys of the prefix's bin seen.
  if (threadIdx.x == 0) scratch[2] = 0, scratch[3] = 0;
  __syncthreads();
  List const list = list_of(a, r);
  uint32_t* keys = a.candidate_keys + int64_t(r) * a.capacity;
  int* positions = a.candidate_positions + int64_t(r) * a.capacity;
  auto const* quads = reinterpret_cast<float4 const*>(s.scores);
  int const lane = threadIdx.x & 31;
  uint32_t const lower = (1u << lane) - 1;
  for (int first = 0; first < a.p / 4; first += THREADS) {
    int const q = first + threadIdx.x;
    bool const valid = q < a.p / 4;
    uint32_t u[4] = {0, 0, 0, 0};
    if (valid) {
      float4 const f = quads[q];
      uint32_t const in = s.window.quad(q);
      u[0] = in & 1u ? 0u : ordered(f.x);
      u[1] = in & 2u ? 0u : ordered(f.y);
      u[2] = in & 4u ? 0u : ordered(f.z);
      u[3] = in & 8u ? 0u : ordered(f.w);
    }
    uint32_t up[4], tie[4];
    int warp_above = 0, warp_tying = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t const m = u[j] & mask;
      up[j] = __ballot_sync(0xffffffffu, valid && m > prefix);
      tie[j] = __ballot_sync(0xffffffffu, valid && m == prefix);
      warp_above += __popc(up[j]), warp_tying += __popc(tie[j]);
    }
    if (!(warp_above | warp_tying)) continue;
    int slots[2] = {0, 0};
    if (lane == 0) {
      if (warp_above) slots[0] = atomicAdd(&scratch[2], warp_above);
      if (warp_tying) slots[1] = atomicAdd(&scratch[3], warp_tying);
    }
    int above = __shfl_sync(0xffffffffu, slots[0], 0), tying = __shfl_sync(0xffffffffu, slots[1], 0);
    // The warp's j-th keys of its quads take one run of slots after its earlier ones', so each store is one run
    // (S5000 does not merge a store's lanes a few slots apart).
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (up[j] >> lane & 1) {
        list.out[above + __popc(up[j] & lower)] = list.row(4 * q + j);
      } else if (tie[j] >> lane & 1) {
        int const t = tying + __popc(tie[j] & lower);
        if (shift == 0) {
          if (t < remaining) list.out[a.k - remaining + t] = list.row(4 * q + j);
        } else {
          keys[t] = u[j];
          positions[t] = 4 * q + j;
        }
      }
      above += __popc(up[j]), tying += __popc(tie[j]);
    }
  }
  __syncthreads();
  refine_row(a, r, bins, sums, scratch, prefix, mask, shift, remaining, held, scratch[2]);
}

}  // namespace topk_select

// scores [C, G, P] fp32, runs [C, NR, 2] int32 the window runs of tile c inside the pool, out [C, G, K] int32 (its
// last dimension contiguous) the selected keys' rows (start + position) * G + group. No window spans more than
// ``span`` positions from its first key to its last. Workspace: hist [C * G, 4096] int32 zeroed (and left zeroed),
// state [C * G, 8] int32, bits [C, ceil(span / 32)] int32, bases [C] int32, candidate keys and positions
// [C * G, capacity] int32; ``slices`` blocks share each row's reads; ``sample_rank`` (0: none) as in ``sample``.
void run(ffi::TensorView scores, ffi::TensorView runs, ffi::TensorView out, int64_t start, int64_t longest,
         int64_t span, ffi::TensorView hist, ffi::TensorView state, ffi::TensorView bits, ffi::TensorView bases,
         ffi::TensorView candidate_keys, ffi::TensorView candidate_positions, int64_t slices, int64_t sample_rank) {
  using namespace topk_select;
  TVM_FFI_ICHECK_EQ(out.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(out.ndim(), 3);
  TVM_FFI_ICHECK_EQ(out.stride(2), 1);
  CHECK_INPUT_AND_TYPE(runs, dl_int32);
  TVM_FFI_ICHECK_EQ(scores.dtype(), dl_float32);
  TVM_FFI_ICHECK_EQ(scores.ndim(), 3);
  TVM_FFI_ICHECK_EQ(scores.stride(2), 1);
  TVM_FFI_ICHECK_EQ(runs.ndim(), 3);
  TVM_FFI_ICHECK_EQ(runs.size(0), scores.size(0));
  TVM_FFI_ICHECK_EQ(runs.size(2), 2);
  int const c = scores.size(0), groups = scores.size(1), p = scores.size(2), k = out.size(2), rows = c * groups;
  TVM_FFI_ICHECK_EQ(out.size(0), c);
  TVM_FFI_ICHECK_EQ(out.size(1), groups);
  TVM_FFI_ICHECK_LE(k, p);
  TVM_FFI_ICHECK_GE(start, 0);
  TVM_FFI_ICHECK_LE((start + p) * groups, int64_t(INT32_MAX));
  TVM_FFI_ICHECK_GE(span, longest);
  int const words = std::max(int((span + 31) / 32), 1);
  TVM_FFI_ICHECK_EQ(hist.numel(), int64_t(rows) * TOP_BINS);
  TVM_FFI_ICHECK_EQ(state.numel(), int64_t(rows) * STATE_WORDS);
  TVM_FFI_ICHECK_EQ(bits.numel(), int64_t(c) * words);
  TVM_FFI_ICHECK_EQ(bases.numel(), c);
  TVM_FFI_ICHECK_EQ(candidate_keys.size(0), rows);
  TVM_FFI_ICHECK_EQ(candidate_positions.size(0), rows);
  int const capacity = candidate_keys.size(1);
  TVM_FFI_ICHECK_GE(slices, 1);
  TVM_FFI_ICHECK(sample_rank >= 0 && sample_rank <= SAMPLE_KEYS);
  if (sample_rank) {
    TVM_FFI_ICHECK(p % 4 == 0 && p / 4 >= SAMPLE_QUADS && scores.stride(0) % 4 == 0 && scores.stride(1) % 4 == 0 &&
                   (uintptr_t(scores.data_ptr()) & 15) == 0);
  }
  TVM_FFI_ICHECK_LE(rows, 65535);
  if (rows == 0) return;
  // Slices of whole quads, so a slice's loads stay four-aligned.
  int const slice = (int((p + slices - 1) / slices) + 3) / 4 * 4;
  dim3 const sliced((p + slice - 1) / slice, rows);
  Args const a{static_cast<float const*>(scores.data_ptr()),
               scores.stride(0),
               scores.stride(1),
               p,
               k,
               groups,
               slice,
               words,
               capacity,
               static_cast<uint32_t const*>(bits.data_ptr()),
               static_cast<int const*>(bases.data_ptr()),
               static_cast<int*>(state.data_ptr()),
               static_cast<int*>(hist.data_ptr()),
               static_cast<int32_t*>(out.data_ptr()),
               out.stride(0),
               out.stride(1),
               int(start),
               static_cast<uint32_t*>(candidate_keys.data_ptr()),
               static_cast<int*>(candidate_positions.data_ptr()),
               int(sample_rank)};
  DeviceGuard guard(scores.device().device_id);
  auto const stream = get_stream(scores.device());
  mark_windows<<<c, THREADS, 0, stream>>>(static_cast<int32_t const*>(runs.data_ptr()), int(runs.size(1)), words,
                                          static_cast<uint32_t*>(bits.data_ptr()), static_cast<int*>(bases.data_ptr()));
  bool const four_aligned =
      p % 4 == 0 && scores.stride(0) % 4 == 0 && scores.stride(1) % 4 == 0 && (uintptr_t(scores.data_ptr()) & 15) == 0;
  if (!sample_rank && sliced.x == 1 && four_aligned) {
    whole_row<<<rows, THREADS, 0, stream>>>(a);
    CHECK_KERNEL_LAUNCH();
    return;
  }
  if (sample_rank) {
    sample<<<rows, THREADS, 0, stream>>>(a);
    filter<<<sliced, THREADS, 0, stream>>>(a);
    settle<<<(rows + THREADS - 1) / THREADS, THREADS, 0, stream>>>(a, rows);
  }
  for (int pass = 0; pass <= NARROW_PASSES; ++pass) {
    histogram<<<sliced, THREADS, 0, stream>>>(a, pass);
    pick_bin<<<rows, THREADS, 0, stream>>>(a, pass);
  }
  compact<<<sliced, THREADS, 0, stream>>>(a);
  refine<<<rows, THREADS, 0, stream>>>(a);
  CHECK_KERNEL_LAUNCH();
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, run);
