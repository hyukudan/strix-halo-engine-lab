#pragma once
// Exact tensor-parallel joins and the split argmax on HIP: the device side of strix/pair/tp_layout.hpp (join map of an
// all-gather, ArgPick rule) for any engine that splits a decode pass by column / head shares over ranks. Nothing here is
// model-specific: slots, join maps, vocab shares and draft-row group maps are arguments.
// Home: shared (backend core, HIP). Bound by: qwen35 dense HIP exact TP decode (src/qwen35/hip/engine.hip run_tp /
// mtp_run_tp). Bodies moved unchanged from that engine (normalised ISA compare of the six symbols).
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "iu4_x_pairs.hpp"
#include "tp_join_sum.hpp"

#if defined(__HIPCC__)
#define STRIX_TP_JOIN_HD __host__ __device__
#else
#define STRIX_TP_JOIN_HD
#endif

namespace strix::core::tp_join {

// Wire sentinels for the 8 B finite-checked split-argmax pick ({word0, word1} packed in two floats):
//   valid && !bad -> {best_value, token_id}
//   valid &&  bad -> {qNaN, kFinitePickBadValid}
//  !valid &&  bad -> {qNaN, kFinitePickBadEmpty}
//  !valid && !bad -> {0.0f, kFinitePickEmpty}
// Matches strix::argmax (include/strix/hip_argmax_core.hpp): integer order key preserves IEEE-754 ordering
// including subnormals regardless of device FTZ mode, maps -0.0f and +0.0f to one key, breaks ties to the
// lowest global token ID, and reports status = bad | (any_valid ? 0 : 2).
inline constexpr std::uint32_t kFinitePickEmpty = 0xfffffffdU;
inline constexpr std::uint32_t kFinitePickBadValid = 0xfffffffeU;
inline constexpr std::uint32_t kFinitePickBadEmpty = 0xffffffffU;
inline constexpr std::uint32_t kQuietNanBits = 0x7fc00000U;

STRIX_TP_JOIN_HD inline std::uint32_t f32_to_bits(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(v);
#else
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
#endif
}

STRIX_TP_JOIN_HD inline float bits_to_f32(std::uint32_t bits) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float v = 0.0F;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
#endif
}

STRIX_TP_JOIN_HD constexpr std::uint32_t finite_order_key(std::uint32_t bits) {
    if ((bits & 0x7fffffffU) == 0U) bits = 0U;
    return (bits & 0x80000000U) ? ~bits : (bits ^ 0x80000000U);
}

STRIX_TP_JOIN_HD constexpr bool bits_nonfinite(std::uint32_t bits) {
    return (bits & 0x7f800000U) == 0x7f800000U;
}

struct FinitePick {
    float value;
    std::uint32_t token;
    std::uint32_t bad;    // 0 or 1: non-finite logit seen
    std::uint32_t valid;  // 0 or 1: finite candidate held in (value, token)
};

struct FinitePickResult {
    std::uint32_t token;
    std::uint32_t status;  // 0 = ok, bit0 = non-finite seen, bit1 = no finite candidate
};

STRIX_TP_JOIN_HD constexpr FinitePick finite_pick_empty() {
    return FinitePick{0.0F, 0U, 0U, 0U};
}

STRIX_TP_JOIN_HD inline FinitePick finite_pick_load(float v, std::uint32_t token) {
    const std::uint32_t bad = bits_nonfinite(f32_to_bits(v)) ? 1U : 0U;
    return FinitePick{v, token, bad, bad ? 0U : 1U};
}

STRIX_TP_JOIN_HD inline bool finite_pick_better(float vb, std::uint32_t tb, float va, std::uint32_t ta) {
    const std::uint32_t kb = finite_order_key(f32_to_bits(vb));
    const std::uint32_t ka = finite_order_key(f32_to_bits(va));
    return kb > ka || (kb == ka && tb < ta);
}

STRIX_TP_JOIN_HD inline FinitePick finite_pick_merge(FinitePick a, const FinitePick& b) {
    const std::uint32_t bad = a.bad | b.bad;
    if (b.valid && (!a.valid || finite_pick_better(b.value, b.token, a.value, a.token))) a = b;
    a.bad = bad;
    return a;
}

STRIX_TP_JOIN_HD inline void encode_finite_pick(const FinitePick& p, float* out2) {
    if (p.bad != 0U) {
        out2[0] = bits_to_f32(kQuietNanBits);
        out2[1] = bits_to_f32(p.valid ? kFinitePickBadValid : kFinitePickBadEmpty);
    } else if (p.valid == 0U) {
        out2[0] = 0.0F;
        out2[1] = bits_to_f32(kFinitePickEmpty);
    } else {
        out2[0] = p.value;
        out2[1] = bits_to_f32(p.token);
    }
}

STRIX_TP_JOIN_HD inline FinitePickResult join_finite_picks_row(
    const float* picks, std::uint32_t ranks, std::uint32_t rank_stride, std::uint32_t row) {
    FinitePick acc = finite_pick_empty();
    for (std::uint32_t q = 0U; q < ranks; ++q) {
        const std::size_t off = std::size_t{q} * rank_stride + std::size_t{2U} * row;
        const float v = picks[off];
        const std::uint32_t code = f32_to_bits(picks[off + 1U]);
        if (code == kFinitePickEmpty) {
            continue;
        } else if (code == kFinitePickBadValid) {
            acc.bad |= 1U;
            acc.valid = 1U;
        } else if (code == kFinitePickBadEmpty || bits_nonfinite(f32_to_bits(v))) {
            acc.bad |= 1U;
        } else {
            acc = finite_pick_merge(acc, FinitePick{v, code, 0U, 1U});
        }
    }
    const std::uint32_t status = acc.bad | (acc.valid ? 0U : 2U);
    return FinitePickResult{status != 0U ? 0U : acc.token, status};
}

#if defined(__HIPCC__)

// Join of an all-gather (strix/pair/tp_layout.hpp): out[r][c] = slots[base[c] + r * stride[c]].
__global__ void tp_join_kernel(const float* slots, const int* base, const int* stride, unsigned cols, unsigned rows, float* out) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < std::size_t(rows) * cols; i += std::size_t(gridDim.x) * blockDim.x) {
        const unsigned r = unsigned(i / cols), c = unsigned(i % cols);
        out[i] = slots[std::size_t(base[c]) + std::size_t(r) * unsigned(stride[c])];
    }
}
// The same join of FP16 slots straight into the IU4 activation rows: xh[pos(r * cols + c)], pos = the placement of
// dense_iu4::prepare (iu4_pairs::paired_index under scalar_x, identity otherwise). Each rank converted its own share
// with prepare's elementwise kernel (to_f16_kernel) before the gather, so xh is bitwise prepare(joined FP32 rows).
__global__ void tp_join16_kernel(const _Float16* slots, const int* base, const int* stride, unsigned cols, unsigned rows,
                                 _Float16* xh, bool paired) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < std::size_t(rows) * cols; i += std::size_t(gridDim.x) * blockDim.x) {
        const unsigned r = unsigned(i / cols), c = unsigned(i % cols);
        xh[paired ? core::iu4_pairs::paired_index(i) : i] = slots[std::size_t(base[c]) + std::size_t(r) * unsigned(stride[c])];
    }
}
// Subset argmax index (compact column, as draft_argmax_map_kernel) -> vocab id through the draft-row group map.
__global__ void tp_draft_map_kernel(const int* idx, unsigned count, const std::uint32_t* map, unsigned group, unsigned rows, int* out) {
    const unsigned r = threadIdx.x;
    if (r >= rows) return;
    const unsigned c = unsigned(idx[r]);
    out[r] = c < count ? int(map[c / group] * group + c % group) : idx[r];
}
// out[r][j] = src[r * src_stride + map[j]]: a replicated full row -> this rank's local order.
__global__ void tp_select_kernel(const float* src, const int* map, unsigned src_stride, unsigned cols, unsigned rows, float* out) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * cols; i += gridDim.x * blockDim.x)
        out[i] = src[std::size_t(i / cols) * src_stride + unsigned(map[i % cols])];
}
// Two independent replicated full rows -> this rank's local order in one launch.
__global__ void tp_select2_kernel(const float* src0, const float* src1, const int* map, unsigned src_stride,
                                  unsigned cols, unsigned rows, float* out0, float* out1) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * cols; i += gridDim.x * blockDim.x) {
        const std::size_t off = std::size_t(i / cols) * src_stride + unsigned(map[i % cols]);
        out0[i] = src0[off];
        out1[i] = src1[off];
    }
}
// argmax_kernel over this rank's vocab share (row stride `stride`), reporting (value, global index) per row.
__global__ void tp_pick_kernel(const float* logits, unsigned count, unsigned stride, int index0, float* pick) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    const float* row = logits + std::size_t(blockIdx.x) * stride;
    float best = -INFINITY;
    int bidx = 0x7fffffff;
    for (unsigned i = threadIdx.x; i < count; i += 1024U)
        if (row[i] > best) { best = row[i]; bidx = int(i) + index0; }
    bv[threadIdx.x] = best;
    bi[threadIdx.x] = bidx;
    __syncthreads();
    for (unsigned s = 512U; s > 0U; s >>= 1U) {
        if (threadIdx.x < s) {
            const float v = bv[threadIdx.x + s];
            const int i = bi[threadIdx.x + s];
            if (v > bv[threadIdx.x] || (v == bv[threadIdx.x] && i < bi[threadIdx.x])) { bv[threadIdx.x] = v; bi[threadIdx.x] = i; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { pick[2U * blockIdx.x] = bv[0]; pick[2U * blockIdx.x + 1U] = __int_as_float(bi[0]); }
}
// Fold of the ranks' picks in rank order with the same rule (pair::tp::beats): the one-rank argmax index.
__global__ void tp_pick_join_kernel(const float* picks, unsigned ranks, unsigned stride, unsigned rows, int* out) {
    const unsigned r = threadIdx.x;
    if (r >= rows) return;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (unsigned q = 0; q < ranks; ++q) {
        const float v = picks[std::size_t(q) * stride + 2U * r];
        const int i = __float_as_int(picks[std::size_t(q) * stride + 2U * r + 1U]);
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    out[r] = bi;
}
// Fold of the ranks' picks followed immediately by the draft-row group map (no intermediate global round-trip).
__global__ void tp_pick_join_draft_map_kernel(const float* picks, unsigned ranks, unsigned stride, unsigned count,
                                              const std::uint32_t* map, unsigned group, unsigned rows, int* out) {
    const unsigned r = threadIdx.x;
    if (r >= rows) return;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (unsigned q = 0; q < ranks; ++q) {
        const float v = picks[std::size_t(q) * stride + 2U * r];
        const int i = __float_as_int(picks[std::size_t(q) * stride + 2U * r + 1U]);
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    const unsigned c = unsigned(bi);
    out[r] = c < count ? int(map[c / group] * group + c % group) : bi;
}

// Shared 1024-thread block reduction for finite-checked split argmax of one row slice [0, count).
__device__ __forceinline__ void tp_pick_block_finite(
    const float* __restrict__ row_logits, unsigned count, std::uint32_t index0, float* __restrict__ out2,
    float* bv, std::uint32_t* bi, std::uint32_t* bflags) {
    FinitePick best = finite_pick_empty();
    for (unsigned i = threadIdx.x; i < count; i += 1024U) {
        best = finite_pick_merge(best, finite_pick_load(row_logits[i], index0 + i));
    }
    bv[threadIdx.x] = best.value;
    bi[threadIdx.x] = best.token;
    bflags[threadIdx.x] = best.bad | (best.valid << 1U);
    __syncthreads();
    for (unsigned s = 512U; s > 0U; s >>= 1U) {
        if (threadIdx.x < s) {
            const unsigned o = threadIdx.x + s;
            const FinitePick a{bv[threadIdx.x], bi[threadIdx.x], bflags[threadIdx.x] & 1U, (bflags[threadIdx.x] >> 1U) & 1U};
            const FinitePick b{bv[o], bi[o], bflags[o] & 1U, (bflags[o] >> 1U) & 1U};
            const FinitePick m = finite_pick_merge(a, b);
            bv[threadIdx.x] = m.value;
            bi[threadIdx.x] = m.token;
            bflags[threadIdx.x] = m.bad | (m.valid << 1U);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        const FinitePick final_pick{bv[0], bi[0], bflags[0] & 1U, (bflags[0] >> 1U) & 1U};
        encode_finite_pick(final_pick, out2);
    }
}

// Finite-checked split argmax over this rank's vocab share: writes 8 B encoded FinitePick to pick[0..1].
// Any non-finite logit (NaN or Inf) in [0, count) encodes a nonfinite sentinel so tp_pick_join_finite_kernel reports status != 0.
__global__ __launch_bounds__(1024) void tp_pick_finite_kernel(
    const float* __restrict__ logits, unsigned count, int index0, float* __restrict__ pick) {
    __shared__ float bv[1024];
    __shared__ std::uint32_t bi[1024];
    __shared__ std::uint32_t bflags[1024];
    tp_pick_block_finite(logits, count, static_cast<std::uint32_t>(index0), pick, bv, bi, bflags);
}

// Multi-row finite-checked split argmax over this rank's vocab share.
// Grid: dim3(rows), Block: dim3(1024). Row r = blockIdx.x reads logits[r * stride .. r * stride + count)
// with global token IDs index0 + i and writes its 8 B encoded FinitePick to pick[2 * r .. 2 * r + 1].
__global__ __launch_bounds__(1024) void tp_pick_rows_finite_kernel(
    const float* __restrict__ logits, unsigned count, unsigned stride, unsigned index0, float* __restrict__ pick) {
    __shared__ float bv[1024];
    __shared__ std::uint32_t bi[1024];
    __shared__ std::uint32_t bflags[1024];
    const unsigned row = blockIdx.x;
    tp_pick_block_finite(logits + std::size_t{row} * stride, count, index0, pick + std::size_t{2U} * row, bv, bi, bflags);
}

// Fold `ranks` 8 B finite-checked picks (stride = 2 floats per rank) into {token, status} (HipGreedyRowsReply layout).
__global__ __launch_bounds__(32) void tp_pick_join_finite_kernel(
    const float* __restrict__ picks, unsigned ranks, unsigned* __restrict__ out_token, unsigned* __restrict__ out_status) {
    if (threadIdx.x != 0U) return;
    const FinitePickResult res = join_finite_picks_row(picks, ranks, 2U, 0U);
    *out_token = res.token;
    *out_status = res.status;
}

// Fold `ranks` per-row 8 B finite-checked picks (`rank_stride` floats per rank, >= 2 * rows) into `rows`
// Reply{token, status} entries (matches strix::HipGreedyRowsReply).
template <class Reply>
__global__ __launch_bounds__(64) void tp_pick_join_rows_finite_kernel(
    const float* __restrict__ picks, unsigned ranks, unsigned rank_stride, unsigned rows, Reply* __restrict__ out_replies) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const FinitePickResult res = join_finite_picks_row(picks, ranks, rank_stride, r);
    out_replies[r] = Reply{res.token, res.status};
}

#endif  // defined(__HIPCC__)

}  // namespace strix::core::tp_join

#undef STRIX_TP_JOIN_HD
