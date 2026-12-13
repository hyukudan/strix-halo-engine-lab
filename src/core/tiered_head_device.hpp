#pragma once

// Common Wave32/warp implementation. The backend binds lane exchange,
// native row arithmetic and its stream/error types. All decisions stay on
// the stream, including per-lane replay during graph execution.
#include "core/head_softcap.hpp"
#include "core/tiered_head_launch.hpp"

#include <stdexcept>

namespace strix::core::tiered_head::device {

using detail::Activation;
using detail::Norms;
using head_argmax::Pick;

template <class Ops, class T>
__device__ __forceinline__ T sum32(T value) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) value += Ops::exchange(value, d);
    return value;
}

template <class Ops>
__device__ __forceinline__ float max32(float value) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) value = fmaxf(value, Ops::exchange(value, d));
    return value;
}

// A wave owns one query. No transpose through shared memory. The quantized
// activation is a proposal operand only. Its measured error enters the bound.
template <class Ops>
__global__ void __launch_bounds__(32) activate(Args args) {
    const unsigned r = blockIdx.x, lane = threadIdx.x;
    const auto* x = args.x + std::size_t{r} * args.stride;
    const unsigned groups = args.image.shape.width / group;
    auto* out = args.work.activations + std::size_t{r} * groups;
    float xx = 0.0F, ee = 0.0F;
    unsigned bad = 0;
    for (unsigned g = 0; g < groups; ++g) {
        float v = x[g * group + lane];
        if (!detail::admitted(v)) { bad = 1U; v = 0.0F; }
        xx = __fmaf_rn(v, v, xx);
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const float peer = Ops::exchange(v, d);
            v = (lane & static_cast<unsigned>(d)) ? peer - v : v + peer;
        }
        const float scale = __fdiv_rn(max32<Ops>(fabsf(v)), 127.0F);
        const int q = scale == 0.0F ? 0 : __float2int_rn(__fdiv_rn(v, scale));
        const float diff = __fmaf_rn(-static_cast<float>(q), scale, v);
        ee = __fmaf_rn(diff, diff, ee);
        const int total = sum32<Ops>(q);
#pragma unroll
        for (unsigned b = 0; b < 8U; ++b) {
            const auto mask = Ops::ballot((static_cast<unsigned>(q) & (1U << b)) != 0U);
            if (!lane) out[g].masks[b] = mask;
        }
        if (!lane) {
            out[g].scale = scale;
            out[g].sum = total;
        }
    }
    const bool unsafe = Ops::ballot(bad != 0U) != 0U;
    const float nx = __fsqrt_rn(sum32<Ops>(xx));
    const float ne = __fsqrt_rn(sum32<Ops>(ee) / group);
    if (!lane) args.work.norms[r] = {unsafe ? -1.0F : nx, ne};
}

__device__ __forceinline__ unsigned word(uint4 v, unsigned j) {
    return j == 0U ? v.x : j == 1U ? v.y : j == 2U ? v.z : v.w;
}

struct Popcount {
    __device__ __forceinline__ int operator()(unsigned bits) const { return static_cast<int>(__popc(bits)); }
};

__device__ __forceinline__ float next_up(float v) {
    const unsigned bits = __float_as_uint(v);
    if (!(bits & 0x7fffffffU)) return __uint_as_float(1U);
    return __uint_as_float((bits >> 31U) ? bits - 1U : bits + 1U);
}

__device__ __forceinline__ float output(float y, float cap) {
    return cap == 0.0F ? y : row_transforms::bf16_softcap(y, cap);
}

// Once at load. Verifying the device function avoids assuming that an
// implementation of tanhf inherits monotonicity from real arithmetic.
template <class Ops>
__global__ void check_cap(float cap, unsigned* rejected) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i + 1U >= detail::finite_bf16) return;
    const float a = output(detail::cap_operand(i), cap);
    const float b = output(detail::cap_operand(i + 1U), cap);
    if (!isfinite(a) || !isfinite(b) || a > b) atomicOr(rejected, 1U);
}

template <class Ops>
auto launch_check_cap(float cap, unsigned* rejected, typename Ops::Stream stream) {
    if (!rejected || !detail::admitted(cap) || !(cap > 0.0F)) return Ops::invalid;
    check_cap<Ops><<<(detail::finite_bf16 + threads - 1U) / threads, threads, 0, stream>>>(cap, rejected);
    return Ops::status();
}

// One thread per token with adjacent 128-bit weight vectors in a wave.
// A plane load feeds every query in this tile. The same group of activation
// masks is broadcast to all threads, including across hot bit planes.
template <bool Hot, unsigned R>
__global__ void __launch_bounds__(128) screen(Args args) {
    constexpr unsigned bits = Hot ? 3U : 1U;
    const auto p = args.image;
    const unsigned groups = p.shape.width / group;
    const unsigned rows = Hot ? p.layout.hot : p.shape.rows - p.layout.hot;
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const unsigned first = blockIdx.y * R;
    const unsigned packed = Hot ? row : row + p.layout.hot;
    const auto* codes = reinterpret_cast<const uint4*>(p.masks) +
                        (Hot ? 0U : std::size_t{(groups + 3U) / 4U} * p.layout.hot * 3U);
    const auto* scales = p.scales + (Hot ? 0U : std::size_t{groups} * p.layout.hot);
    float acc[R]{};
    for (unsigned g = 0; g < groups; g += 4U) {
        const auto base = std::size_t{g / 4U} * bits * rows + row;
        const uint4 lo = codes[base];
        uint4 mid{}, hi{};
        if constexpr (Hot) {
            mid = codes[base + rows];
            hi = codes[base + 2U * rows];
        }
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            if (g + j >= groups) break;
            const auto s = detail::scale_value(scales[std::size_t{Hot ? g + j : g / 8U} * rows + row]);
#pragma unroll
            for (unsigned l = 0; l < R; ++l) {
                if (first + l >= args.lanes) continue;
                const auto& a = args.work.activations[std::size_t{first + l} * groups + g + j];
                int dot = detail::sign_dot(word(lo, j), a, Popcount{});
                if constexpr (Hot) {
                    dot += 2 * detail::sign_dot(word(mid, j), a, Popcount{});
                    dot += 4 * detail::sign_dot(word(hi, j), a, Popcount{});
                }
                acc[l] = __fmaf_rn(static_cast<float>(dot), __fmul_rn(a.scale, s), acc[l]);
            }
        }
    }
    const auto id = p.ids ? p.ids[packed] : packed;
    const Radius radius = p.radii[packed];
#pragma unroll
    for (unsigned l = 0; l < R; ++l) {
        if (first + l >= args.lanes) break;
        const auto n = args.work.norms[first + l];
        const float high = next_up(__fadd_rn(acc[l], detail::margin(radius, n)));
        args.work.estimates[std::size_t{first + l} * p.shape.rows + id] = {acc[l], high};
    }
}

template <class Ops>
__device__ __forceinline__ unsigned inclusive(unsigned v) {
#pragma unroll
    for (unsigned d = 1U; d < 32U; d *= 2U) {
        const auto peer = Ops::up(v, d);
        if ((threadIdx.x & 31U) >= d) v += peer;
    }
    return v;
}

struct Selection {
    unsigned bins[256], prefix[8], key, need, counts;
    float high[8];
};

template <class Ops>
__device__ __forceinline__ unsigned exclusive(unsigned v, Selection& s) {
    const unsigned warp = threadIdx.x / 32U, lane = threadIdx.x % 32U;
    const unsigned through = inclusive<Ops>(v);
    if (lane == 31U) s.prefix[warp] = through;
    Ops::barrier();
    if (warp == 0U) {
        const unsigned total = lane < 8U ? s.prefix[lane] : 0U;
        const unsigned offset = inclusive<Ops>(total) - total;
        if (lane < 8U) s.prefix[lane] = offset;
        if (lane == 8U) s.counts = offset;
    }
    Ops::barrier();
    return s.prefix[warp] + through - v;
}

template <bool Merge>
struct Source {
    const Estimate* estimates;
    const Candidate* local;
    unsigned base;
    __device__ __forceinline__ Candidate get(unsigned i) const {
        if constexpr (Merge) return local[i];
        const auto v = estimates[base + i];
        return {head_argmax::order_key(__float_as_uint(v.score)), base + i, v.upper};
    }
};

// Exact radix selection by (proposal desc, original id asc). Each tile
// retains its best M, then a second block selects from their union. A key
// equal to the threshold keeps its original order through both compactions.
// Each discarded upper bound is folded once, even in a tie or a partial tile.
template <class Ops, bool Merge>
__global__ void __launch_bounds__(threads) select(Args args) {
    __shared__ Selection s;
    const unsigned r = blockIdx.y, t = threadIdx.x, lane = t % 32U;
    const unsigned rows = args.image.shape.rows, m = args.image.layout.shortlist;
    const unsigned base = blockIdx.x * tile;
    const auto offset = std::size_t{r} * args.tile_count;
    auto* local = args.work.local + offset * m;
    const unsigned tail = rows - (args.tile_count - 1U) * tile;
    const unsigned n = Merge ? (args.tile_count - 1U) * m + (tail < m ? tail : m) :
                               (rows - base < tile ? rows - base : tile);
    const unsigned keep = n < m ? n : m;
    const Source<Merge> source{args.work.estimates + std::size_t{r} * rows, local, base};
    unsigned key = 0, need = keep;
    if (keep < n) {
        // Four bytes, high first. The histogram stays block-local. The first
        // bin reaching the requested rank supplies the next byte and rank.
#pragma unroll 1
        for (int shift = 24; shift >= 0; shift -= 8) {
            s.bins[t] = 0U;
            Ops::barrier();
            const auto mask = 0xffffff00U << shift;
            for (unsigned i = t; i < n; i += threads) {
                const auto k = source.get(i).key;
                if ((k & mask) == key) atomicAdd(s.bins + (255U - ((k >> shift) & 255U)), 1U);
            }
            Ops::barrier();
            const unsigned size = s.bins[t], before = exclusive<Ops>(size, s);
            if (before < need && need <= before + size) {
                s.key = key | ((255U - t) << shift);
                s.need = need - before;
            }
            Ops::barrier();
            key = s.key;
            need = s.need;
        }
    } else {
        need = 0U;  // key 0 is below every finite score
    }

    float high = head_argmax::kMissingScore;
    if constexpr (Merge) {
        for (unsigned b = t; b < args.tile_count; b += threads)
            high = fmaxf(high, args.work.omitted[offset + b]);
    }
    unsigned greater = 0, equal = 0;
    for (unsigned first = 0; first < n; first += threads) {
        const unsigned i = first + t;
        const Candidate c = i < n ? source.get(i) : Candidate{};
        const bool gt = i < n && c.key > key, eq = i < n && c.key == key;
        // Two independent 16-bit counters (at most 256 of either in this block).
        const unsigned prefix = exclusive<Ops>(static_cast<unsigned>(gt) + (static_cast<unsigned>(eq) << 16U), s);
        const unsigned slot = gt ? greater + (prefix & 65535U) : keep - need + equal + (prefix >> 16U);
        if ((gt || eq) && slot < keep) {
            if constexpr (Merge) args.work.ids[std::size_t{r} * m + slot] = c.id;
            else local[std::size_t{blockIdx.x} * m + slot] = c;
        } else if (i < n) {
            high = fmaxf(high, c.upper);
        }
        greater += s.counts & 65535U;
        equal += s.counts >> 16U;
        Ops::barrier();
    }
    high = max32<Ops>(high);
    if (!lane) s.high[t / 32U] = high;
    Ops::barrier();
    if (t < 32U) {
        high = max32<Ops>(lane < 8U ? s.high[lane] : head_argmax::kMissingScore);
        if (!lane) {
            if constexpr (Merge) {
                auto& receipt = args.work.receipts[r];
                receipt.omitted_upper = keep == rows ? head_argmax::kMissingScore : output(high, args.image.shape.softcap);
            } else {
                args.work.omitted[offset + blockIdx.x] = high;
            }
        }
    }
}

// Native rows are never evaluated from the proposal image. This is the same
// kernel and operand order for a gather and for an identity-mapped full replay.
template <class Ops, Format F, bool Prefetch>
__global__ void __launch_bounds__(waves * 32U, Ops::residency) native(Args args, bool replay) {
    const unsigned r = blockIdx.y;
    if (replay ? args.work.receipts[r].reason == Reason::certified : args.work.norms[r].x < 0.0F) return;
    const auto& p = args.image;
    const unsigned count = replay ? p.shape.rows : p.layout.shortlist;
    const auto* ids = replay ? nullptr : args.work.ids + std::size_t{r} * p.layout.shortlist;
    const float* x = args.x + std::size_t{r} * args.stride;
    float* logits = args.work.logits + std::size_t{r} * p.shape.rows;
    for (unsigned b = blockIdx.x; b < (count + waves - 1U) / waves; b += gridDim.x)
        Ops::template project<F, Prefetch>(p, x, logits, ids, count, b);
}

// Additional scalar-codec operands of the native dense row. The same
// ascending chunks and 16..1 butterfly as the backend's native FP32 sweep.
template <class Ops, Format F, unsigned Chunk>
__device__ __forceinline__ float scalar_dot(const std::uint8_t* row, const float* x, unsigned width) {
    float dot = 0.0F;
    for (unsigned k = (threadIdx.x % 32U) * Chunk; k < width; k += 32U * Chunk) {
#pragma unroll 4
        for (unsigned j = 0; j < Chunk; ++j)
            dot = __fadd_rn(dot, __fmul_rn(detail::decode<F>(row, k + j), x[k + j]));
    }
    return sum32<Ops>(dot);
}

__device__ __forceinline__ Pick combine(Pick a, Pick b) {
    const unsigned bad = a.nonfinite + b.nonfinite;
    if (head_argmax::KeyOrder{}(b.value, b.index, a.value, a.index)) a = b;
    a.nonfinite = bad;
    return a;
}

template <class Ops>
__device__ __forceinline__ Pick pick32(Pick p) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
        p = combine(p, {Ops::exchange(p.value, d), Ops::exchange(p.index, d), Ops::exchange(p.nonfinite, d)});
    return p;
}

struct PickSpace {
    float value[8], scores[threads], kth;
    unsigned id[8], bad[8];
};

template <class Ops, bool Replay>
__global__ void __launch_bounds__(threads) finish(Args args) {
    __shared__ PickSpace s;
    const unsigned r = blockIdx.x, t = threadIdx.x, lane = t % 32U;
    auto& receipt = args.work.receipts[r];
    const unsigned rows = args.image.shape.rows, m = args.image.layout.shortlist;
    if constexpr (Replay) {
        if (receipt.reason == Reason::certified) return;
    } else if (args.work.norms[r].x < 0.0F) {
        if (t == 0U) receipt = {{}, Reason::activation_guard, 0U, rows, head_argmax::kMissingScore};
        return;
    }
    auto* logits = args.work.logits + std::size_t{r} * rows;
    const auto* ids = args.work.ids + std::size_t{r} * m;
    const unsigned n = Replay ? rows : m;
    Pick pick;
    for (unsigned i = t; i < n; i += threads) {
        const float y = output(logits[i], args.image.shape.softcap);
        if (args.image.shape.softcap != 0.0F) logits[i] = y;
        if constexpr (!Replay) s.scores[i] = y;
        if (isfinite(y)) pick = combine(pick, {y, Replay ? i : ids[i], 0U});
        else ++pick.nonfinite;
    }
    pick = pick32<Ops>(pick);
    if (!lane) {
        s.value[t / 32U] = pick.value;
        s.id[t / 32U] = pick.index;
        s.bad[t / 32U] = pick.nonfinite;
    }
    if (!t) s.kth = head_argmax::kMissingScore;
    Ops::barrier();
    if (t < 32U) {
        pick = pick32<Ops>(lane < 8U ? Pick{s.value[lane], s.id[lane], s.bad[lane]} : Pick{});
    }
    if constexpr (!Replay) {
        // Only a requested k > 1 needs a second order statistic. Ranking
        // equal logits by slot gives a unique writer and the same kth value.
        const unsigned k = args.filter.top_k;
        if (k > 1U && k <= m && t < m) {
            unsigned rank = 1U;
            const auto v = head_argmax::order_key(__float_as_uint(s.scores[t]));
            for (unsigned j = 0; j < m; ++j) {
                const auto other = head_argmax::order_key(__float_as_uint(s.scores[j]));
                rank += static_cast<unsigned>(other > v || (other == v && j < t));
            }
            if (rank == k) s.kth = s.scores[t];
        }
        Ops::barrier();
        if (!t) {
            const float kth = k == 1U ? pick.value : s.kth;
            const Reason reason = pick.nonfinite ? Reason::overlap :
                detail::decide(args.filter, receipt.omitted_upper, pick.value, kth, m, rows);
            receipt = {pick, reason, m, reason == Reason::certified ? m : rows, receipt.omitted_upper};
        }
    } else if (!t) {
        receipt.pick = pick;
    }
}

template <class Ops, unsigned R>
auto launch_screen(Args a, typename Ops::Stream stream) {
    const auto& l = a.image.layout;
    const unsigned groups = (a.lanes + R - 1U) / R;
    if (l.hot) {
        screen<true, R><<<dim3((l.hot + 127U) / 128U, groups), 128, 0, stream>>>(a);
        if (auto rc = Ops::status(); rc != Ops::success) return rc;
    }
    if (l.rows > l.hot)
        screen<false, R><<<dim3((l.rows - l.hot + 127U) / 128U, groups), 128, 0, stream>>>(a);
    return Ops::status();
}

template <class Ops, Format F, bool Prefetch = false>
auto launch_native(Args a, typename Ops::Stream stream) {
    const unsigned blocks = (a.image.layout.shortlist + waves - 1U) / waves;
    native<Ops, F, Prefetch><<<dim3(blocks, a.lanes), waves * 32U, 0, stream>>>(a, false);
    if (auto rc = Ops::status(); rc != Ops::success) return rc;
    finish<Ops, false><<<a.lanes, threads, 0, stream>>>(a);
    if (auto rc = Ops::status(); rc != Ops::success) return rc;
    // Empty blocks on certified lanes return before any load of a native weight.
    const unsigned replay_blocks = std::min(1024U, (a.image.shape.rows + waves - 1U) / waves);
    native<Ops, F, Prefetch><<<dim3(replay_blocks, a.lanes), waves * 32U, 0, stream>>>(a, true);
    if (auto rc = Ops::status(); rc != Ops::success) return rc;
    finish<Ops, true><<<a.lanes, threads, 0, stream>>>(a);
    return Ops::status();
}

template <class Ops>
auto enqueue(const Launch& launch, typename Ops::Stream stream) {
    if (!valid(launch) || !Ops::admitted(launch.image.shape)) return Ops::invalid;
    Filter f;
    try {
        f = filter(launch.policy);
    } catch (const std::invalid_argument&) {
        return Ops::invalid;
    }
    const Args a{launch.image, launch.workspace(), launch.x, launch.lanes,
                 launch.stride, tiles(launch.image.shape.rows), f};
    activate<Ops><<<a.lanes, 32, 0, stream>>>(a);
    if (auto rc = Ops::status(); rc != Ops::success) return rc;
    const auto rc = a.lanes == 1U ? launch_screen<Ops, 1U>(a, stream) :
                    a.lanes == 2U ? launch_screen<Ops, 2U>(a, stream) : launch_screen<Ops, 4U>(a, stream);
    if (rc != Ops::success) return rc;
    select<Ops, false><<<dim3(a.tile_count, a.lanes), threads, 0, stream>>>(a);
    if (auto status = Ops::status(); status != Ops::success) return status;
    select<Ops, true><<<dim3(1U, a.lanes), threads, 0, stream>>>(a);
    if (auto status = Ops::status(); status != Ops::success) return status;
    switch (a.image.shape.format) {
        case Format::bf16: return launch_native<Ops, Format::bf16>(a, stream);
        case Format::f16: return launch_native<Ops, Format::f16>(a, stream);
        case Format::q4_k: return launch_native<Ops, Format::q4_k>(a, stream);
        case Format::q8_0:
            if constexpr (Ops::prefetch8)
                if (a.image.shape.order == Order::q8_prefetch8)
                    return launch_native<Ops, Format::q8_0, true>(a, stream);
            return launch_native<Ops, Format::q8_0>(a, stream);
        default: return Ops::invalid;
    }
}

}  // namespace strix::core::tiered_head::device
