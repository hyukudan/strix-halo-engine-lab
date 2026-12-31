// Shared HIP vision encoder: "vision-f16-v1" (one term, default) or "vision-f16-attn2-v1" (two terms), class FAST.
// The device projector (default on) adds its identity suffix: see Encoder::effective_arithmetic().
//
// Every linear (patch embedding over flattened patches, qkv, out, MLP, projector) is the shared dense FP16 tall GEMM
// (core/f16_dense_tall.hpp): weights as FP16 panels with a power-of-two tensor scale (undone exactly in the FP32
// epilogue), activations rounded to FP16 by the core, FP32 accumulation. Attention is the shared dense flash core
// (attn_core/dense_flash_prefill.hpp) under a non-causal policy: mask::bidir_* gives every row a window of n logical
// keys and the policy backs logical key p with physical key p % n, so the causal core computes full bidirectional
// attention unchanged. The attention operands Q, K, V, P are optionally hi + lo FP16 terms (the core's kTerms 2:
// hi.hi + hi.lo + lo.hi per product, ~3 x 2^-22 |ab| instead of ~2^-10 |ab| for normal f16 remainders, 2^-25
// absolute below; bounds in attn_core/two_term_model.hpp; 3x the attention WMMA); attention_terms
// 1 is the one-term form. Norms, activations, rotary rotation, residual and the softmax stay FP32.
// Buffers: encoder_layout.hpp (the same numbers plan() reports). Input pads of the GEMM (in % 128) are zero columns.
// EncoderForms (strix/vision/encoder.hpp) selects other forms of the same steps, each off by default: their kernels
// stand next to the incumbent ones, which they leave unchanged.
#include "strix/env_flags.hpp"
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/vision/encoder.hpp"

#include "encoder_layout.hpp"
#include "encoder_plan.hpp"

#include <hip/hip_runtime.h>

#include "../attn_core/dense_flash_prefill.hpp"
#include "../attn_core/masks.hpp"
#include "../core/f16_dense_tall.hpp"
#include "../core/lds_barrier.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace strix::vision {
namespace {

namespace mask = attn_core::mask;
namespace tall = core::f16_dense_tall;

// Every row of a tile of n keys sees logical keys r .. n - 1 + r (n keys, all backed) under the causal window rule.
constexpr bool bidir_covers(unsigned n) {
    for (unsigned r = 0; r < n; ++r) {
        const unsigned p = mask::bidir_position(n) + r, w = mask::bidir_window(n);
        const unsigned lo = w && p >= w ? p - w + 1U : 0U;
        if (lo != r || p - lo + 1U != n || p >= mask::bidir_capacity(n)) return false;
        if (mask::bidir_key(lo, n) != r % n || mask::bidir_key(p, n) != (r + n - 1U) % n) return false;
    }
    return mask::bidir_capacity(n) % 16U == 0U && mask::bidir_capacity(n) == layout::key_slots(n);
}
static_assert(bidir_covers(1) && bidir_covers(2) && bidir_covers(15) && bidir_covers(16) && bidir_covers(17) && bidir_covers(169) &&
              bidir_covers(1521));

void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string("vision encoder: ") + what + ": " + hipGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    std::size_t n = 0;
    Dev() = default;
    explicit Dev(std::size_t bytes) {
        if (bytes) {
            ck(hipMalloc(&p, bytes), "hipMalloc");
            n = bytes;
        }
    }
    Dev(Dev&& o) noexcept : p(std::exchange(o.p, nullptr)), n(std::exchange(o.n, 0U)) {}
    Dev& operator=(Dev&& o) noexcept {
        if (this != &o) {
            reset();
            p = std::exchange(o.p, nullptr);
            n = std::exchange(o.n, 0U);
        }
        return *this;
    }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() { reset(); }
    void reset() {
        if (p) (void)hipFree(p);
        p = nullptr;
        n = 0;
    }
    template <class T> T* as() const { return static_cast<T*>(p); }
};

inline constexpr unsigned kNonfinite = 1U, kOperandRange = 8U;  // failure bits of this file (the cores use 1, 2, 4)

// ---- kernels ---------------------------------------------------------------------------------------------------

// Store modes of the GEMM (GemmArgs::flags). Without kAffine the sums go to y; with it the store is the epilogue of
// the linear and the separate affine kernel is not launched.
inline constexpr unsigned kSum = 1U;        // sum = y[r][c] + sum first (y holds the high-part pass of a split operand)
inline constexpr unsigned kAffine = 2U;     // dst[r][c] = sum * scale + bias[c] for c < n
inline constexpr unsigned kResidual = 4U;   // ... + dst[r][c]
inline constexpr unsigned kPadRaw = 8U;     // dst is y: padding columns c >= n keep the raw sum, as the two-kernel form left them
inline constexpr unsigned kSkipIdle = 16U;  // row waves without a live row skip their WMMAs

struct GemmArgs {
    const float* x;      // [rows][in]
    const _Float16* w;   // [tiles * 16][in]
    float* y;            // [rows][stride]
    unsigned in, rows, stride, tiles, tile0;
    float* dst;          // kAffine: [rows][dstride]
    const float* bias;   // kAffine: [tiles * 16]
    unsigned* failure;   // kAffine: kNonfinite is reported here
    unsigned dstride, n, flags;
    float scale;
};
struct GemmCols {
    const GemmArgs& a;
    __device__ __forceinline__ tall::ColumnTile tile(unsigned i) const {
        const unsigned t = a.tile0 + i;
        const bool live = t < a.tiles;
        const unsigned u = live ? t : a.tiles - 1U;
        return {a.w + static_cast<std::size_t>(u) * 16U * a.in, a.y + u * 16U, a.stride, live};
    }
};
// Same arithmetic, in the same order, as sum_kernel followed by affine_kernel: (high + low) * scale + bias, + residual.
template <unsigned M> struct GemmModeStore {  // M = the store-mode bits of GemmArgs::flags, fixed at compile time
    const GemmArgs& a;
    unsigned bad = 0U;
    struct Tile {
        float* y;
        float* dst;
        float bias;
        unsigned c;
        bool inside;
    };
    __device__ __forceinline__ Tile open(unsigned i, const tall::ColumnTile& ct, unsigned c) const {
        const unsigned col = (a.tile0 + i) * 16U + c;
        Tile t{tall::detail::uniform(ct.y), nullptr, 0.0F, c, false};
        if (M & kAffine) {
            t.dst = a.dst + col;
            t.bias = a.bias[col];
            t.inside = col < a.n;
        }
        return t;
    }
    __device__ __forceinline__ void put(const Tile& t, unsigned r, float v) {
        float* const raw = t.y + static_cast<std::size_t>(r) * a.stride + t.c;
        if (M & kSum) v = *raw + v;
        if (!(M & kAffine)) {
            *raw = v;
        } else if (t.inside) {
            float* const d = t.dst + static_cast<std::size_t>(r) * a.dstride;
            v = v * a.scale + t.bias;
            if (M & kResidual) v += *d;
            if (!__builtin_isfinite(v)) bad = 1U;
            *d = v;
        } else if (M & kPadRaw) {
            *raw = v;
        }
    }
    __device__ __forceinline__ void close() const {
        if (bad) atomicOr(a.failure, kNonfinite);
    }
};
struct GemmStore {
    const GemmArgs& a;
    template <unsigned M, class F> __device__ __forceinline__ void mode(F& f) const {
        GemmModeStore<M> s{a};
        f(s);
    }
    template <class F> __device__ __forceinline__ void run(F&& f) const {
        switch (tall::detail::uni(a.flags) & (kSum | kAffine | kResidual | kPadRaw)) {
        case 0U: mode<0U>(f); break;
        case kSum: mode<kSum>(f); break;
        case kAffine: mode<kAffine>(f); break;
        case kAffine | kSum: mode<kAffine | kSum>(f); break;
        case kAffine | kResidual: mode<kAffine | kResidual>(f); break;
        case kAffine | kResidual | kSum: mode<kAffine | kResidual | kSum>(f); break;
        case kAffine | kPadRaw: mode<kAffine | kPadRaw>(f); break;
        case kAffine | kPadRaw | kSum: mode<kAffine | kPadRaw | kSum>(f); break;
        case kAffine | kPadRaw | kResidual: mode<kAffine | kPadRaw | kResidual>(f); break;
        default: mode<kAffine | kPadRaw | kResidual | kSum>(f); break;
        }
    }
};
template <unsigned TC> __global__ __launch_bounds__(256) void gemm_kernel(GemmArgs a) {
    __shared__ tall::Storage<TC> lds;
    tall::core<TC>(a.x, a.in, a.rows, GemmCols{a}, lds, GemmStore{a}, (a.flags & kSkipIdle) != 0U);
}

// Zero-LDS, zero-barrier register-streaming FP16 WMMA fast path for small row batches (rows <= 16).
// Same ascending K16 WMMA chain and fused store/epilogue as gemm_kernel/gemm_form_kernel (bit-identical).
template <unsigned R16Waves = tall::kR16Waves>
__global__ __launch_bounds__(32U * R16Waves) void gemm_r16_kernel(GemmArgs a) {
    tall::core_r16<R16Waves>(a.x, a.in, a.rows, a.tiles, GemmCols{a}, GemmStore{a});
}

// ---- EncoderForms: column-fast grid, one-pass split operand, pair epilogue ------------------------------------------

// The low operand of a split activation, as split_lo_kernel + the core's cast produce it: fp16(x - fp32(fp16(x))),
// 0 when the high part overflows.
__device__ __forceinline__ tall::Half16 lo_fragment(const float* x, unsigned in, unsigned row, unsigned unit) {
    const auto raw = tall::detail::row_raw(reinterpret_cast<const unsigned char*>(tall::detail::uniform(x)), row * in * 4U + unit * 64U);
    tall::Half16 h;
#pragma unroll
    for (unsigned i = 0; i < 16U; ++i) {
        const float v = raw.f[i / 4U][i % 4U], hi = static_cast<float>(static_cast<_Float16>(v));
        h[i] = static_cast<_Float16>(__builtin_isfinite(hi) ? v - hi : 0.0F);
    }
    return h;
}
// GemmCols on a column-fast grid (grid.x = column block): same tiles, same chains.
struct GemmFastCols {
    static constexpr bool kColumnFast = true;
    const GemmArgs& a;
    __device__ __forceinline__ tall::ColumnTile tile(unsigned i) const { return GemmCols{a}.tile(i); }
};
// Split activations in one pass: the core runs a chain on the high operand (its own cast of x) and one on the low
// operand per column tile and stores hi + lo * 1 = the sum the two-pass form stores with kSum (unblocked merge).
struct GemmHiLoCols : GemmFastCols {
    static constexpr unsigned kHiLoBlockUnits = 0U;
    static constexpr float kHiLoUnscale = 1.0F;
    __device__ __forceinline__ tall::Half16 fragment_lo(unsigned row, unsigned unit) const { return lo_fragment(a.x, a.in, row, unit); }
};
template <unsigned TC, bool HiLo> __global__ __launch_bounds__(256) void gemm_form_kernel(GemmArgs a) {
    __shared__ tall::Storage<TC> lds;
    if constexpr (HiLo) tall::core<TC>(a.x, a.in, a.rows, GemmHiLoCols{{a}}, lds, GemmStore{a}, (a.flags & kSkipIdle) != 0U);
    else tall::core<TC>(a.x, a.in, a.rows, GemmFastCols{a}, lds, GemmStore{a}, (a.flags & kSkipIdle) != 0U);
}

// SwiGLU in the store of the first MLP GEMM. The panel holds 2 m outputs (m % 16 == 0): rows [0, m) and [m, 2 m) are
// the two products of output j (gate | up or up | gate). A work-group of TC column tiles covers TC / 2 output tiles:
// tile t < TC / 2 is the first product, tile t + TC / 2 the second product of the same outputs.
struct PairArgs {
    const float* x;      // [rows][in]
    const _Float16* w;   // [2 * tiles * 16][in]
    float* out;          // [rows][ostride], columns < tiles * 16 written
    const float* bias;   // [2 * tiles * 16]
    unsigned* failure;
    unsigned in, rows, ostride, tiles, tile0, gate_first, skip;  // tiles = m / 16 output tiles, tile0 = first of the launch
    float scale, limit;
};
template <unsigned TC> struct PairCols {
    static constexpr bool kColumnFast = true;
    const PairArgs& a;
    __device__ __forceinline__ tall::ColumnTile tile(unsigned i) const {
        const unsigned t = i % TC, ot = a.tile0 + i / TC * (TC / 2U) + t % (TC / 2U);
        const bool live = ot < a.tiles;
        const unsigned o = live ? ot : a.tiles - 1U, u = o + (t >= TC / 2U ? a.tiles : 0U);
        return {a.w + static_cast<std::size_t>(u) * 16U * a.in, a.out + o * 16U, a.ostride, live};
    }
};
template <unsigned TC> struct PairHiLoCols : PairCols<TC> {
    static constexpr unsigned kHiLoBlockUnits = 0U;
    static constexpr float kHiLoUnscale = 1.0F;
    __device__ __forceinline__ tall::Half16 fragment_lo(unsigned row, unsigned unit) const {
        return lo_fragment(this->a.x, this->a.in, row, unit);
    }
};
// The arithmetic of act_kernel mode 2, in its order, on the two sums of one output.
template <unsigned TC> struct PairStore {
    const PairArgs& a;
    unsigned bad = 0U;
    struct Tile {
        float* out;
        float gate_bias, up_bias;
    };
    __device__ __forceinline__ Tile open(unsigned i, const tall::ColumnTile& ct, unsigned c) const {
        const unsigned col = (a.tile0 + i / TC * (TC / 2U) + i % TC) * 16U + c, other = a.tiles * 16U + col;
        return {tall::detail::uniform(ct.y) + c, a.bias[a.gate_first ? col : other], a.bias[a.gate_first ? other : col]};
    }
    __device__ __forceinline__ void put_pair(const Tile& t, unsigned r, float first, float second) {
        float g = (a.gate_first ? first : second) * a.scale + t.gate_bias, u = (a.gate_first ? second : first) * a.scale + t.up_bias;
        if (a.limit > 0.0F) {
            g = fminf(g, a.limit);
            u = fminf(fmaxf(u, -a.limit), a.limit);
        }
        const float y = g / (1.0F + expf(-g)) * u;
        if (!__builtin_isfinite(y)) bad = 1U;
        t.out[static_cast<std::size_t>(r) * a.ostride] = y;
    }
    __device__ __forceinline__ void close() const {
        if (bad) atomicOr(a.failure, kNonfinite);
    }
    template <class F> __device__ __forceinline__ void run(F&& f) { f(*this); }
};
template <unsigned TC, bool HiLo> __global__ __launch_bounds__(256) void pair_kernel(PairArgs a) {
    __shared__ tall::Storage<TC> lds;
    if constexpr (HiLo) tall::core<TC>(a.x, a.in, a.rows, PairHiLoCols<TC>{{a}}, lds, PairStore<TC>{a}, a.skip != 0U);
    else tall::core<TC>(a.x, a.in, a.rows, PairCols<TC>{a}, lds, PairStore<TC>{a}, a.skip != 0U);
}

// dst[r][c] = (add ? dst[r][c] : 0) + src[r][c] * scale + bias[c]
__global__ __launch_bounds__(256) void affine_kernel(float* dst, unsigned dstride, const float* src, unsigned sstride, unsigned n,
                                                     unsigned rows, const float* bias, float scale, unsigned add, unsigned* failure) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    if (i >= static_cast<std::size_t>(rows) * n) return;
    const std::size_t r = i / n;
    const unsigned c = static_cast<unsigned>(i % n);
    float v = src[r * sstride + c] * scale + bias[c];
    if (add) v += dst[r * dstride + c];
    if (!__builtin_isfinite(v)) atomicOr(failure, kNonfinite);
    dst[r * dstride + c] = v;
}

// dst[i] += src[i] over two buffers of the same pitch.
__global__ __launch_bounds__(256) void sum_kernel(float* dst, const float* src, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    if (i < count) dst[i] += src[i];
}

// x[r][c] += pos[r][c], x rows of xstride floats, pos rows of n.
__global__ __launch_bounds__(256) void add_rows_kernel(float* x, unsigned xstride, const float* pos, unsigned n, unsigned rows) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    if (i >= static_cast<std::size_t>(rows) * n) return;
    x[i / n * xstride + i % n] += pos[i];
}

// lo[i] = x[i] - fp32(fp16(x[i])): the part of the operand the GEMM's FP16 rounding drops (0 when it overflows).
__global__ __launch_bounds__(256) void split_lo_kernel(const float* x, float* lo, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    if (i >= count) return;
    const float v = x[i], hi = static_cast<float>(static_cast<_Float16>(v));
    lo[i] = __builtin_isfinite(hi) ? v - hi : 0.0F;
}

// Producer of f16_dense_tall::X16Cols. tile_rows is the physical pitch in rows, unchanged across
// short MLP tails, so no live result can become padding on the next chunk or the next layer.
__device__ __forceinline__ void put_operand(float* dst, unsigned r, unsigned c, unsigned pitch, unsigned, float v) {
    dst[static_cast<std::size_t>(r) * pitch + c] = v;
}
__device__ __forceinline__ void put_operand(_Float16* dst, unsigned r, unsigned c, unsigned, unsigned tile_rows, float v) {
    // Pin the FP32 store boundary before the RNE cast (as in x16_tiles_map2_kernel).
    asm volatile("" : "+v"(v));
    dst[layout::operand_index(r, c, tile_rows)] = static_cast<_Float16>(v);
}

__device__ __forceinline__ float gelu_tanh(float v) {
    return 0.5F * v * (1.0F + tanhf(0.79788456080286536F * (v + 0.044715F * v * v * v)));
}

// One work-group per row. layer != 0: LayerNorm (mean removed); else RMSNorm. y = (x - mean) * rsqrt(var + eps) * w + b.
template <class Out>
__global__ __launch_bounds__(256) void norm_kernel(const float* x, unsigned xstride, Out* y, unsigned ystride, unsigned n,
                                                   const float* w, const float* b, float eps, unsigned layer) {
    __shared__ float part[256];
    const unsigned tid = threadIdx.x;
    const float* xr = x + static_cast<std::size_t>(blockIdx.x) * xstride;
    float mean = 0.0F;
    if (layer) {
        float s = 0.0F;
        for (unsigned i = tid; i < n; i += 256U) s += xr[i];
        part[tid] = s;
        __syncthreads();
        for (unsigned step = 128U; step; step >>= 1U) {
            if (tid < step) part[tid] += part[tid + step];
            __syncthreads();
        }
        mean = part[0] / static_cast<float>(n);
        __syncthreads();
    }
    float s = 0.0F;
    for (unsigned i = tid; i < n; i += 256U) {
        const float d = xr[i] - mean;
        s += d * d;
    }
    part[tid] = s;
    __syncthreads();
    for (unsigned step = 128U; step; step >>= 1U) {
        if (tid < step) part[tid] += part[tid + step];
        __syncthreads();
    }
    const float inv = 1.0F / sqrtf(part[0] / static_cast<float>(n) + eps);
    for (unsigned i = tid; i < n; i += 256U)
        put_operand(y, blockIdx.x, i, ystride, gridDim.x, (xr[i] - mean) * inv * w[i] + b[i]);
}

// Sum of the work-group's 256 partial sums in the order of the LDS tree of norm_kernel: the levels of step 128, 64 and
// 32 as one expression of wave 0 (lane t: ((p[t] + p[t+128]) + (p[t+64] + p[t+192])) + ((p[t+32] + p[t+160]) +
// (p[t+96] + p[t+224]))), the levels of step 16 .. 1 as wave shuffles (lane t < step gets v[t] + v[t + step]).
// Two barriers instead of nine; every thread gets the total.
__device__ __forceinline__ float tree_sum(float* part, float s) {
    const unsigned tid = threadIdx.x;
    part[tid] = s;
    __syncthreads();
    if (tid < 32U) {
        float v = ((part[tid] + part[tid + 128U]) + (part[tid + 64U] + part[tid + 192U])) +
                  ((part[tid + 32U] + part[tid + 160U]) + (part[tid + 96U] + part[tid + 224U]));
        for (int step = 16; step; step >>= 1) v = v + __shfl_xor(v, step, 32);
        if (tid == 0U) part[0] = v;
    }
    __syncthreads();
    return part[0];
}
// norm_kernel for n <= 2048 (EncoderForms::norm_wave): each thread keeps its (at most 8) elements of the row in
// registers for the three passes and the reductions are tree_sum. Same sums in the same order, same formula.
inline constexpr unsigned kNormWaveWidth = 2048;
template <class Out>
__global__ __launch_bounds__(256) void norm_wave_kernel(const float* x, unsigned xstride, Out* y, unsigned ystride, unsigned n,
                                                        const float* w, const float* b, float eps, unsigned layer) {
    __shared__ float part[256];
    const unsigned tid = threadIdx.x;
    const float* xr = x + static_cast<std::size_t>(blockIdx.x) * xstride;
    float v[8];
#pragma unroll
    for (unsigned k = 0; k < 8U; ++k) {
        const unsigned i = tid + 256U * k;
        v[k] = i < n ? xr[i] : 0.0F;
    }
    float mean = 0.0F;
    if (layer) {
        float s = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < 8U; ++k)
            if (tid + 256U * k < n) s += v[k];
        mean = tree_sum(part, s) / static_cast<float>(n);
        __syncthreads();  // every thread has read the total before the slots are written again
    }
    float s = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < 8U; ++k)
        if (tid + 256U * k < n) {
            const float d = v[k] - mean;
            s += d * d;
        }
    const float inv = 1.0F / sqrtf(tree_sum(part, s) / static_cast<float>(n) + eps);
#pragma unroll
    for (unsigned k = 0; k < 8U; ++k) {
        const unsigned i = tid + 256U * k;
        if (i < n) put_operand(y, blockIdx.x, i, ystride, gridDim.x, (v[k] - mean) * inv * w[i] + b[i]);
    }
}

// EncoderConfig::qk_norm: every head's q and k vector of a row is normed over head_dim, in place, before the rotary
// step (the tower's norm kind and eps; w, b of head_dim shared by the heads). One wave per vector: grid (rows,
// ceil(2 heads / 8)), vector v = 8 blockIdx.y + wave: q of head v for v < heads, k of head v - heads after. A lane
// holds elements lane + 32 * k (k < Items; Items=3 for d <= 96, Items=4 for d <= 128); the sums are wave reductions,
// the formula is norm_kernel's.
template <unsigned Items>
__global__ __launch_bounds__(256) void qk_norm_kernel(float* qkv, unsigned qstride, unsigned heads, unsigned d, unsigned w,
                                                      const float* qw, const float* qb, const float* kw, const float* kb, float eps,
                                                      unsigned layer) {
    const unsigned lane = threadIdx.x & 31U, vec = blockIdx.y * 8U + (threadIdx.x >> 5U);
    if (vec >= 2U * heads) return;
    const bool key = vec >= heads;
    float* const p = qkv + static_cast<std::size_t>(blockIdx.x) * qstride + (key ? w : 0U) + (key ? vec - heads : vec) * d;
    const float* const nw = key ? kw : qw;
    const float* const nb = key ? kb : qb;
    float v[Items];
#pragma unroll
    for (unsigned k = 0; k < Items; ++k) {
        const unsigned e = lane + 32U * k;
        v[k] = e < d ? p[e] : 0.0F;
    }
    const auto wave_sum = [](float s) __attribute__((always_inline)) {
        for (int step = 16; step; step >>= 1) s = s + __shfl_xor(s, step, 32);
        return s;
    };
    float mean = 0.0F;
    if (layer) {
        float s = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < Items; ++k)
            if (lane + 32U * k < d) s += v[k];
        mean = wave_sum(s) / static_cast<float>(d);
    }
    float s = 0.0F;
#pragma unroll
    for (unsigned k = 0; k < Items; ++k)
        if (lane + 32U * k < d) {
            const float c = v[k] - mean;
            s += c * c;
        }
    const float inv = 1.0F / sqrtf(wave_sum(s) / static_cast<float>(d) + eps);
#pragma unroll
    for (unsigned k = 0; k < Items; ++k) {
        const unsigned e = lane + 32U * k;
        if (e < d) p[e] = (v[k] - mean) * inv * nw[e] + nb[e];
    }
}

// Tiled inputs use the shared core's fragment load, weight staging and WMMA chains. The first
// MLP product writes the activation tile directly. Other products keep their FP32 affine store.
struct StageArgs {
    const _Float16 *x, *w;
    const float* bias;
    float* dst;
    _Float16* act;
    unsigned* failure;
    unsigned in, rows, tile_rows, tiles, tile0, n, pitch;
    float scale;
    bool add, skip;
};
struct StageCols {
    const StageArgs& a;
    __device__ __forceinline__ tall::ColumnTile tile(unsigned i) const {
        const unsigned t = a.tile0 + i;
        const bool live = t < a.tiles;
        return {a.w + static_cast<std::size_t>(live ? t : 0U) * 16U * a.in, nullptr, 0U, live};
    }
};
template <bool Gelu> struct StageStore {
    const StageArgs& a;
    unsigned bad = 0;
    struct Tile { unsigned col; float bias; };
    __device__ __forceinline__ Tile open(unsigned i, const tall::ColumnTile&, unsigned c) const {
        const unsigned col = (a.tile0 + i) * 16U + c;
        return {col, a.bias[col]};
    }
    __device__ __forceinline__ void put(Tile t, unsigned r, float v) {
        if (t.col >= a.n) return;
        v = v * a.scale + t.bias;
        if constexpr (Gelu) {
            v = gelu_tanh(v);
            put_operand(a.act, r, t.col, 0U, a.pitch, v);
        } else {
            float& dst = a.dst[static_cast<std::size_t>(r) * a.pitch + t.col];
            if (a.add) v += dst;
            dst = v;
        }
        if (!__builtin_isfinite(v)) bad = 1U;
    }
    __device__ __forceinline__ void close() const { if (bad) atomicOr(a.failure, kNonfinite); }
    template <class F> __device__ __forceinline__ void run(F&& f) { f(*this); }
};
template <unsigned TC, bool Gelu>
__global__ __launch_bounds__(256) void staged_kernel(StageArgs a) {
    __shared__ tall::Storage<TC> lds;
    const tall::X16Cols<StageCols> cols{{a}, a.x, a.tile_rows};
    tall::core<TC>(nullptr, a.in, a.rows, cols, lds, StageStore<Gelu>{a}, a.skip);
}

// SwiGLU in the store of the first staged MLP GEMM: reads X16Cols FP16 tiled input and writes
// X16Cols FP16 tiled activation directly, avoiding FP32->FP16 reconversion across K steps.
// A work-group of TC column tiles covers TC / 2 output tiles (tiles = mlp_width / 16).
struct StagePairArgs {
    const _Float16 *x, *w;
    const float* bias;
    _Float16* act;
    unsigned* failure;
    unsigned in, rows, tile_rows, tiles, tile0, pitch, gate_first;
    float scale, limit;
    bool skip;
};
template <unsigned TC> struct StagePairCols {
    static constexpr bool kColumnFast = true;
    const StagePairArgs& a;
    __device__ __forceinline__ tall::ColumnTile tile(unsigned i) const {
        const unsigned t = i % TC, ot = a.tile0 + i / TC * (TC / 2U) + t % (TC / 2U);
        const bool live = ot < a.tiles;
        const unsigned o = live ? ot : a.tiles - 1U, u = o + (t >= TC / 2U ? a.tiles : 0U);
        return {a.w + static_cast<std::size_t>(u) * 16U * a.in, nullptr, 0U, live};
    }
};
template <unsigned TC> struct StagePairStore {
    const StagePairArgs& a;
    unsigned bad = 0;
    struct Tile {
        unsigned col;
        float gate_bias, up_bias;
    };
    __device__ __forceinline__ Tile open(unsigned i, const tall::ColumnTile&, unsigned c) const {
        const unsigned col = (a.tile0 + i / TC * (TC / 2U) + i % TC) * 16U + c;
        const unsigned other = a.tiles * 16U + col;
        return {col, a.bias[a.gate_first ? col : other], a.bias[a.gate_first ? other : col]};
    }
    __device__ __forceinline__ void put_pair(const Tile& t, unsigned r, float first, float second) {
        float g = (a.gate_first ? first : second) * a.scale + t.gate_bias;
        float u = (a.gate_first ? second : first) * a.scale + t.up_bias;
        if (a.limit > 0.0F) {
            g = fminf(g, a.limit);
            u = fminf(fmaxf(u, -a.limit), a.limit);
        }
        const float y = g / (1.0F + expf(-g)) * u;
        if (!__builtin_isfinite(y)) bad = 1U;
        put_operand(a.act, r, t.col, 0U, a.pitch, y);
    }
    __device__ __forceinline__ void close() const {
        if (bad) atomicOr(a.failure, kNonfinite);
    }
    template <class F> __device__ __forceinline__ void run(F&& f) { f(*this); }
};
template <unsigned TC>
__global__ __launch_bounds__(256) void staged_pair_kernel(StagePairArgs a) {
    __shared__ tall::Storage<TC> lds;
    const tall::X16Cols<StagePairCols<TC>> cols{{a}, a.x, a.tile_rows};
    tall::core<TC>(nullptr, a.in, a.rows, cols, lds, StagePairStore<TC>{a}, a.skip);
}

struct ActArgs {
    const float* mid;   // [rows][mstride] raw GEMM sums
    float* out;         // [rows][ostride]
    const float* bias;  // [m or 2 m]
    unsigned* failure;
    float scale, limit;
    unsigned mstride, ostride, m, rows, mode, gate_first;  // mode 0 gelu, 1 gelu-tanh, 2 swiglu
};
__global__ __launch_bounds__(256) void act_kernel(ActArgs a) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    if (i >= static_cast<std::size_t>(a.rows) * a.m) return;
    const std::size_t r = i / a.m;
    const unsigned j = static_cast<unsigned>(i % a.m);
    const float* m = a.mid + r * a.mstride;
    float y;
    if (a.mode == 2U) {
        const unsigned gi = a.gate_first ? j : a.m + j, ui = a.gate_first ? a.m + j : j;
        float g = m[gi] * a.scale + a.bias[gi], u = m[ui] * a.scale + a.bias[ui];
        if (a.limit > 0.0F) {
            g = fminf(g, a.limit);
            u = fminf(fmaxf(u, -a.limit), a.limit);
        }
        y = g / (1.0F + expf(-g)) * u;
    } else {
        const float v = m[j] * a.scale + a.bias[j];
        y = a.mode == 0U ? 0.5F * v * (1.0F + erff(v * 0.70710678118654752F))
                         : gelu_tanh(v);
    }
    if (!__builtin_isfinite(y)) atomicOr(a.failure, kNonfinite);
    a.out[r * a.ostride + j] = y;
}

// qkv sums -> rotated FP32 queries [row][head][dp], FP16 keys [slot][heads * dp] and FP16 V^T [heads * dp][slots],
// keys and values repeated cyclically over the tile's logical positions.
struct PackArgs {
    const float* qkv;   // [rows][qstride]: q | k | v, each [heads][d], scale and bias applied
    const float* cosv;  // [rows][d / 2] or null
    const float* sinv;
    float* q;
    _Float16* k;
    _Float16* vt;
    _Float16* klo;   // two-term attention: lo terms of k / vt (tile::to_operand2), null for one term
    _Float16* vtlo;
    unsigned* failure;
    unsigned qstride, row0, n, slot0, heads, d, dp, w, vstride, half;
};
// Each logical (slot, component) computes the same Q/K rotation and half operands in both store schedules.
// The storage-order form fills its final tile with zeroes. The rotated form wraps even in its padding.
template <bool Storage>
__device__ __forceinline__ bool pack_one(const PackArgs& a, unsigned slot, unsigned e, _Float16& hi, _Float16& lo) {
    const unsigned src = a.row0 + (Storage ? (slot < a.n ? slot : 0U) : mask::bidir_key(slot, a.n));
    const unsigned hw = a.heads * a.dp, hd = a.d / 2U;
    const float* row = a.qkv + static_cast<std::size_t>(src) * a.qstride;
    const unsigned h = e / a.dp, d = e % a.dp;
    float qv = 0.0F, kv = 0.0F, vv = 0.0F;
    if (d < a.d && (!Storage || slot < a.n)) {
        const unsigned at = h * a.d + d;
        qv = row[at];
        kv = row[a.w + at];
        vv = row[2U * a.w + at];
        if (a.cosv) {
            const bool first = a.half ? d < hd : (d & 1U) == 0U;
            const unsigned pair = a.half ? (first ? d : d - hd) : d >> 1U;
            const unsigned other = h * a.d + (a.half ? (first ? d + hd : d - hd) : d ^ 1U);
            const float c = a.cosv[static_cast<std::size_t>(src) * hd + pair], s = a.sinv[static_cast<std::size_t>(src) * hd + pair];
            const float qo = row[other], ko = row[a.w + other];
            qv = first ? qv * c - qo * s : qv * c + qo * s;
            kv = first ? kv * c - ko * s : kv * c + ko * s;
        }
    }
    if (slot < a.n) a.q[(static_cast<std::size_t>(src) * a.heads + h) * a.dp + d] = qv;
    const _Float16 kh = static_cast<_Float16>(kv), vh = static_cast<_Float16>(vv);
    const bool bad = !__builtin_isfinite(static_cast<float>(kh)) || !__builtin_isfinite(static_cast<float>(vh));
    a.k[static_cast<std::size_t>(a.slot0 + slot) * hw + e] = kh;
    hi = vh;
    if (a.klo) {
        using attn_core::tile::Operand;
        a.klo[static_cast<std::size_t>(a.slot0 + slot) * hw + e] =
            __builtin_bit_cast(_Float16, attn_core::tile::to_operand2<Operand::f16>(kv).lo);
        lo = __builtin_bit_cast(_Float16, attn_core::tile::to_operand2<Operand::f16>(vv).lo);
    }
    return bad;
}
template <bool Storage> __global__ __launch_bounds__(256) void pack_direct_kernel(PackArgs a) {
    const unsigned slot = blockIdx.x;
    bool bad = false;
    for (unsigned e = threadIdx.x; e < a.heads * a.dp; e += 256U) {
        _Float16 hi, lo;
        bad |= pack_one<Storage>(a, slot, e, hi, lo);
        const std::size_t i = static_cast<std::size_t>(e) * a.vstride + a.slot0 + slot;
        a.vt[i] = hi;
        if (a.klo) a.vtlo[i] = lo;
    }
    if (bad) atomicOr(a.failure, kOperandRange);
}

// A half-wave reads adjacent components. After the LDS transpose eight adjacent lanes write 128 B
// of one component, with no row crossing even for the final 16/32/48 slots. Only LDS is shared.
using PT = layout::PackTile;
template <bool Storage> __global__ __launch_bounds__(PT::threads) void pack_kernel(PackArgs a, unsigned cap) {
    __shared__ _Float16 hi[PT::slots][PT::pitch], lo[PT::slots][PT::pitch];
    const unsigned tid = threadIdx.x, first = blockIdx.x * PT::slots, base = blockIdx.y * PT::dims;
    const unsigned d = tid % PT::dims;
    bool bad = false;
#pragma unroll 1
    for (unsigned s = tid / PT::dims; s < PT::slots && first + s < cap; s += PT::threads / PT::dims) {
        _Float16 vh, vl;
        bad |= pack_one<Storage>(a, first + s, base + d, vh, vl);
        hi[s][d] = vh;
        if (a.klo) lo[s][d] = vl;
    }
    core::lds_barrier();
    const unsigned e = PT::write_dim(tid), s = PT::write_slot(tid);
    if (tid < PT::stores && first + s < cap) {
        using H8 = _Float16 __attribute__((ext_vector_type(8)));
        H8 v, l;
#pragma unroll
        for (unsigned j = 0; j < PT::vector; ++j) {
            v[j] = hi[s + j][e];
            if (a.klo) l[j] = lo[s + j][e];
        }
        const std::size_t i = static_cast<std::size_t>(base + e) * a.vstride + a.slot0 + first + s;
        *reinterpret_cast<H8*>(a.vt + i) = v;
        if (a.klo) *reinterpret_cast<H8*>(a.vtlo + i) = l;
    }
    if (bad) atomicOr(a.failure, kOperandRange);
}

// Attention output [row][head][dp] -> GEMM input [row][heads * d] (pitch ostride).
template <class Out>
__global__ __launch_bounds__(256) void compact_kernel(const float* ao, Out* out, unsigned ostride, unsigned heads, unsigned d,
                                                      unsigned dp, unsigned rows) {
    const unsigned w = heads * d;
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    if (i >= static_cast<std::size_t>(rows) * w) return;
    const std::size_t r = i / w;
    const unsigned c = static_cast<unsigned>(i % w);
    put_operand(out, static_cast<unsigned>(r), c, ostride, rows, ao[(r * heads + c / d) * dp + c % d]);
}

__global__ __launch_bounds__(256) void splice_kernel(float* dst, std::size_t dstride, const std::uint16_t* src, unsigned width,
                                                     const std::uint32_t* dst_row, const std::uint32_t* src_row) {
    const std::uint16_t* s = src + static_cast<std::size_t>(src_row[blockIdx.x]) * width;
    float* d = dst + static_cast<std::size_t>(dst_row[blockIdx.x]) * dstride;
    for (unsigned c = threadIdx.x; c < width; c += 256U) d[c] = __builtin_bit_cast(float, static_cast<std::uint32_t>(s[c]) << 16U);
}

// ---- non-causal policy on the dense flash core -------------------------------------------------------------------

struct AttnArgs {
    const float* q;      // [row][head][dp]
    float* out;          // [row][head][dp]
    const _Float16* k;   // [slot][heads * dp]
    const _Float16* vt;  // [heads * dp][vstride]
    const _Float16* klo;   // two-term: lo terms of k, vt (same layouts)
    const _Float16* vtlo;
    unsigned* failure;
    unsigned n, q_offset, q_rows, row0, slot0, heads, vstride;
};
// Terms: FP16 terms per attention operand (EncoderOptions::attention_terms): 2 = hi + lo, 1 = one term (default).
template <unsigned D, unsigned DP, unsigned Terms>
struct BidirPolicy {
    using Args = AttnArgs;
    static constexpr unsigned kTerms = Terms;
    // With two terms and padded D=80 there are 160 pieces per tile. Eight waves
    // need only one 16-byte prefetch per plane per lane. Keep the original register
    // budget here: the generic eight-wave occupancy target spills the low terms.
    // The encoder never splits K. Each wave still owns the same 16 consecutive
    // queries with the same first and last active 16-key tiles in ascending order.
    static constexpr bool wide_pair = Terms == 2 && DP >= 80 && DP < 128;
    // DP=128 one-term: 8 waves (128 positions, Split=1, per_thread=1, LDS 18,688 B, allow five waves/SIMD for the mask temporaries).
    // DP=128 two-term: Split=2 across 8 waves (64 positions, frags=4, per_thread=1, LDS 27,136 B, cap at 5 waves/SIMD)
    // to keep the low-term Q/O fragments inside the 256-VGPR wave32 file without spilling.
    static constexpr bool wide_two = Terms == 2 && DP == 128;
    static constexpr unsigned split = wide_two ? 2U : 1U;
    static constexpr unsigned positions = wide_two ? 64U : (DP == 128 || wide_pair ? 128U : 64U);
    using Shape = attn_core::dense::Shape<DP, 1, split, positions>;
    static_assert((!wide_pair && !wide_two) || Shape::per_thread == 1);
    static constexpr unsigned kWavesPerEu = (wide_pair || DP == 128) ? 5U :
        attn_core::dense::occupancy_target(Shape::frags, Shape::per_thread, Terms, Shape::waves);
    static constexpr float kInvSqrt = D == 64U    ? 0.125F
                                    : D == 72U  ? 0.11785113019775792F
                                    : D == 80U  ? 0.11180339887498948F
                                    : D == 96U  ? 0.10206207261596577F
                                                : 0.08838834764831844F;
    static constexpr float kScaleLog2 = kInvSqrt * 1.44269504088896341F;
    static constexpr attn_core::tile::Operand kOp = attn_core::tile::Operand::f16;
    __device__ static bool valid(const Args& a) {
        return a.n != 0U && a.n <= 0x3FFFFFFFU && a.q_rows != 0U && a.q_offset <= a.n && a.q_rows <= a.n - a.q_offset;
    }
    __host__ __device__ static unsigned rows(const Args& a) { return a.q_rows; }
    __device__ static unsigned position(const Args& a) { return mask::bidir_position(a.n) + a.q_offset; }
    __device__ static unsigned window(const Args& a) { return mask::bidir_window(a.n); }
    __device__ static const float* query(const Args& a, unsigned row, unsigned h) {
        return a.q + ((static_cast<std::size_t>(a.row0) + a.q_offset + row) * a.heads + h) * DP;
    }
    __device__ static float* out(const Args& a, unsigned row, unsigned h) {
        return a.out + ((static_cast<std::size_t>(a.row0) + a.q_offset + row) * a.heads + h) * DP;
    }
    __device__ static const std::uint16_t* key(const Args& a, unsigned p, unsigned kvh) {
        return reinterpret_cast<const std::uint16_t*>(a.k + static_cast<std::size_t>(a.slot0 + p) * (a.heads * DP) + kvh * DP);
    }
    __device__ static const std::uint16_t* value_t(const Args& a, unsigned kvh, unsigned d) {
        return reinterpret_cast<const std::uint16_t*>(a.vt + static_cast<std::size_t>(kvh * DP + d) * a.vstride + a.slot0);
    }
    __device__ static const std::uint16_t* key_lo(const Args& a, unsigned p, unsigned kvh) {
        return reinterpret_cast<const std::uint16_t*>(a.klo + static_cast<std::size_t>(a.slot0 + p) * (a.heads * DP) + kvh * DP);
    }
    __device__ static const std::uint16_t* value_t_lo(const Args& a, unsigned kvh, unsigned d) {
        return reinterpret_cast<const std::uint16_t*>(a.vtlo + static_cast<std::size_t>(kvh * DP + d) * a.vstride + a.slot0);
    }
    __device__ static unsigned* failure(const Args& a) { return a.failure; }
};
// EncoderForms::key_range: every row reads the keys 0 .. n - 1 in storage order (the core's fixed key range) instead
// of its rotated causal window, so each key is stored once. Same operands and accessors.
template <unsigned D, unsigned DP, unsigned Terms>
struct StoragePolicy : BidirPolicy<D, DP, Terms> {
    using Args = AttnArgs;
    __device__ static unsigned position(const Args&) { return 0U; }
    __device__ static unsigned window(const Args&) { return 0U; }
    __host__ __device__ static mask::Range key_range(const Args& a) { return mask::all_keys(a.n); }
};

// One-term DP=80. Keep the logical D while doubling the 16-query waves sharing K/V.
// Both key layouts retain their per-wave mask and ascending 16-key reduction order.
template <template <unsigned, unsigned, unsigned> class Policy, unsigned D>
struct WideAttention80 : Policy<D, 80, 1> {
    using Shape = attn_core::dense::Shape<80, 1, 1, 128>;
    static_assert(Shape::threads == 256 && Shape::per_thread == 1 && Shape::lds_bytes == 15616);
    static constexpr unsigned kWavesPerEu =
        attn_core::dense::occupancy_target(Shape::frags, Shape::per_thread, 1, Shape::waves);
};

unsigned blocks_of(std::size_t count) { return static_cast<unsigned>((count + 255U) / 256U); }

// ---- host side ---------------------------------------------------------------------------------------------------

struct Panel {
    Dev w, b;  // FP16 [n16][inp] scaled by 2^k; FP32 bias [n16] (zeros when the linear has none)
    unsigned in = 0, inp = 0, n = 0, n16 = 0;
    float inv = 1.0F;  // 2^-k
    std::size_t bytes() const { return w.n + b.n; }
};

using LoadClock = std::chrono::steady_clock;
double ms_from(LoadClock::time_point& t) {  // ms since t, and t moves to now
    const auto now = LoadClock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - t).count();
    t = now;
    return ms;
}

Panel make_panel(const Tensor& w, const Tensor& bias, EncoderLoadStats* st = nullptr) {
    EncoderLoadStats none;
    EncoderLoadStats& ls = st ? *st : none;
    auto t = LoadClock::now();
    if (!w || !w.rows || !w.cols || w.rows > 0x00FFFFFFU || w.cols > 0x00FFFFFFU) throw std::invalid_argument("vision encoder: linear shape");
    if (bias && bias.size() != w.rows) throw std::invalid_argument("vision encoder: linear bias");
    Panel p;
    p.in = static_cast<unsigned>(w.cols);
    p.n = static_cast<unsigned>(w.rows);
    p.inp = layout::round_up(p.in, layout::kGemmIn);
    p.n16 = layout::round_up(p.n, layout::kGemmOut);
    // Per-row magnitude in parallel (max is exact, so the split cannot change it), then the scale.
    std::vector<float> row_top(p.n, 0.0F);
    std::atomic<bool> nonfinite{false};
    layout::parallel_ranges(p.n, p.in, [&](std::size_t o0, std::size_t o1) {
        for (std::size_t o = o0; o < o1; ++o) {
            float most = 0.0F;
            for (std::size_t c = 0; c < p.in; ++c) {
                const float v = w.at(o * p.in + c);
                if (!std::isfinite(v)) {
                    nonfinite = true;
                    return;
                }
                most = std::max(most, std::fabs(v));
            }
            row_top[o] = most;
        }
    });
    if (nonfinite) throw std::invalid_argument("vision encoder: nonfinite weight");
    ls.scan_ms += ms_from(t);
    float top = 0.0F;
    for (const float row : row_top) top = std::max(top, row);
    // Largest magnitude lands in [2^13, 2^14): far from the FP16 overflow, small entries far from the subnormals.
    const int k = top > 0.0F ? std::clamp(13 - std::ilogb(top), -60, 60) : 0;
    p.inv = std::ldexp(1.0F, -k);
    // v * 2^k == ldexp(v, k) bit for bit: 2^k (|k| <= 60) is a normal float and both round the exact product once.
    const float scale = std::ldexp(1.0F, k);
    std::vector<_Float16> h(std::size_t{p.n16} * p.inp, static_cast<_Float16>(0.0F));
    ls.host_alloc_ms += ms_from(t);
    layout::parallel_ranges(p.n, p.in, [&](std::size_t o0, std::size_t o1) {
        for (std::size_t o = o0; o < o1; ++o)
            for (std::size_t c = 0; c < p.in; ++c) h[o * p.inp + c] = static_cast<_Float16>(w.at(o * p.in + c) * scale);
    });
    std::vector<float> b(p.n16, 0.0F);
    if (bias)
        for (std::size_t o = 0; o < p.n; ++o) b[o] = bias.at(o);
    ls.convert_ms += ms_from(t);
    p.w = Dev(layout::aligned(h.size() * 2U));
    p.b = Dev(layout::aligned(b.size() * 4U));
    ls.device_alloc_ms += ms_from(t);
    ck(hipMemcpy(p.w.p, h.data(), h.size() * 2U, hipMemcpyHostToDevice), "panel upload");
    ck(hipMemcpy(p.b.p, b.data(), b.size() * 4U, hipMemcpyHostToDevice), "bias upload");
    ls.upload_ms += ms_from(t);
    return p;
}

Dev make_vector(const Tensor& t, unsigned n) {  // FP32 [n], zeros when the tensor is absent
    std::vector<float> v(n, 0.0F);
    if (t)
        for (unsigned i = 0; i < n; ++i) v[i] = t.at(i);
    Dev d(layout::aligned(std::size_t{n} * 4U));
    ck(hipMemcpy(d.p, v.data(), std::size_t{n} * 4U, hipMemcpyHostToDevice), "vector upload");
    return d;
}

// Page-locked host buffer: the source of one asynchronous upload per encode (grows only).
struct Pinned {
    void* p = nullptr;
    std::size_t n = 0;
    Pinned() = default;
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
    ~Pinned() { reset(); }
    void reset() {
        if (p) (void)hipHostFree(p);
        p = nullptr;
        n = 0;
    }
    void grow(std::size_t bytes) {
        if (bytes <= n) return;
        reset();
        ck(hipHostMalloc(&p, bytes, hipHostMallocDefault), "hipHostMalloc");
        n = bytes;
    }
};
// Device scratch that grows only: a call with a shape seen before allocates nothing.
void grow(Dev& d, std::size_t bytes) {
    if (bytes > d.n) {
        d.reset();
        d = Dev(layout::aligned(bytes));
    }
}

// Projector steps on the device. x[t][inp] = unshuffled hidden rows (zeros past the grid edge and in the pads).
__global__ __launch_bounds__(256) void unshuffle_kernel(const float* hid, unsigned pitch, float* x, unsigned inp, unsigned in,
                                                        unsigned ratio, unsigned row_major, unsigned grid_h, unsigned grid_w,
                                                        unsigned mw, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    if (i >= count) return;
    const unsigned t = static_cast<unsigned>(i / inp), j = static_cast<unsigned>(i % inp);
    float v = 0.0F;
    if (j < in) {
        const unsigned rr = ratio * ratio, c = j / rr, slot = j % rr;
        const unsigned dy = row_major ? slot / ratio : slot % ratio, dx = row_major ? slot % ratio : slot / ratio;
        const unsigned gy = (t / mw) * ratio + dy, gx = (t % mw) * ratio + dx;
        if (gy < grid_h && gx < grid_w) v = hid[(static_cast<std::size_t>(gy) * grid_w + gx) * pitch + c];
    }
    x[i] = v;
}
// Packed cells (MergeProjector::Layout::packed_cells): token t is the concatenation of its ratio^2 consecutive hidden
// rows. x[t][inp], zeros in the pads.
__global__ __launch_bounds__(256) void pack_cells_kernel(const float* hid, unsigned pitch, float* x, unsigned inp, unsigned in,
                                                         unsigned width, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    if (i >= count) return;
    const std::size_t t = i / inp;
    const unsigned j = static_cast<unsigned>(i % inp);
    x[i] = j < in ? hid[(t * (in / width) + j / width) * pitch + j % width] : 0.0F;
}
// The host activate() formula (src/vision/projector.cpp) in FP64, same operation order; this file is built without
// contraction, so no step is fused.
__device__ float activate_f64(unsigned act, float v) {
    const double x = static_cast<double>(v);
    if (act == 0U) return static_cast<float>(0.5 * x * (1.0 + erf(x * 0.70710678118654752440)));
    if (act == 1U) return static_cast<float>(0.5 * x * (1.0 + tanh(0.79788456080286535588 * (x + 0.044715 * x * x * x))));
    return static_cast<float>(x / (1.0 + exp(-x)));
}
// x[r][xstride] = act(y[r][ystride] columns < n), zero pads.
__global__ __launch_bounds__(256) void project_act_kernel(const float* y, unsigned ystride, float* x, unsigned xstride, unsigned n,
                                                          unsigned act, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256U + threadIdx.x;
    if (i >= count) return;
    const std::size_t r = i / xstride;
    const unsigned c = static_cast<unsigned>(i % xstride);
    x[i] = c < n ? activate_f64(act, y[r * ystride + c]) : 0.0F;
}

struct Block {
    Panel qkv, out, mlp1, mlp2;
    Dev n1w, n1b, n2w, n2b;
    Dev qnw, qnb, knw, knb;  // EncoderConfig::qk_norm: [head_dim]
    std::size_t vector_bytes() const { return n1w.n + n1b.n + n2w.n + n2b.n + qnw.n + qnb.n + knw.n + knb.n; }
};

}  // namespace

struct Encoder::Impl {
    EncoderConfig cfg;
    EncoderOptions opt;
    const bool wide_attention_80 = envcfg::strict_flag("STRIX_VISION_ATTN_128", false);
    hipStream_t stream = nullptr;
    bool loaded = false;
    EncoderLoadStats load_stats;
    Panel patch;
    std::vector<Block> blocks;
    Dev enw, enb, fnw, fnb, failure, ws;
    tower::PanelCache<Panel> projector;
    // Workspace zeroing: the pads are never written, so a buffer already cleared for the same geometry (rows + tile
    // ends) still holds zero pads; any other geometry moves the sub-buffers and is cleared again.
    bool ws_clear = false;
    unsigned ws_rows = 0;
    std::vector<unsigned> ws_tiles;
    Pinned stage;                                  // inputs of one encode (patches, position addend, cos, sin)
    Dev px, py, pact, py2, plo, pylo, phid;        // projector / linear() scratch, grow only
    std::uint64_t epoch = 0;                       // encodes run; EncoderOutput::device_epoch of a resident result
    const std::shared_ptr<const void> owner = std::make_shared<const char>(char{0});
    const float* hid = nullptr;                    // resident hidden rows of encode `epoch` (null: none)
    unsigned hid_pitch = 0;
    // Cached RoPE trig signature so repeated encodes with identical layout skip CPU trig + H2D upload.
    const float* rope_cos = nullptr;
    const float* rope_sin = nullptr;
    std::vector<float> rope_angles;

    const Panel& panel_for(const Tensor& w, const Tensor& bias) {
        return projector.get(w, bias, [&] { return make_panel(w, bias); });
    }
    void drop_workspace() {
        ws.reset();
        ws_clear = false;
        hid = nullptr;
        rope_cos = nullptr;
        rope_sin = nullptr;
        rope_angles.clear();
    }

    // y[rows][p.n16] = raw sums of x[rows][p.inp] (scale and bias are the caller's epilogue). With `lo`/`ylo`
    // (split activations) the FP16 rounding residue of x goes through a second GEMM and is added.
    static bool fused() { return layout::fused_epilogue(); }
    void gemm(const Panel& p, const float* x, unsigned rows, float* y, float* lo, float* ylo) const {
        const unsigned cap = std::max(128U, static_cast<unsigned>(0xFFFFFFFFULL / (4ULL * p.inp)) / 128U * 128U);
        for (unsigned r0 = 0; r0 < rows; r0 += cap) {
            const unsigned nr = std::min(cap, rows - r0);
            const float* xs = x + static_cast<std::size_t>(r0) * p.inp;
            float* ys = y + static_cast<std::size_t>(r0) * p.n16;
            if (lo && opt.forms.hilo) {  // both operands in one pass
                launch_hilo(p, xs, nr, ys);
                continue;
            }
            launch(p, xs, nr, ys);
            if (lo) {
                const std::size_t count = static_cast<std::size_t>(nr) * p.inp, sums = static_cast<std::size_t>(nr) * p.n16;
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, split_lo_kernel, dim3(blocks_of(count)), dim3(256), 0, stream, xs, lo, count);
                if (fused()) {  // the low pass adds the high sums in its store
                    launch(p, lo, nr, ys, kSum);
                    continue;
                }
                launch(p, lo, nr, ylo);
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, sum_kernel, dim3(blocks_of(sums)), dim3(256), 0, stream, ys, static_cast<const float*>(ylo), sums);
            }
        }
    }
    void launch(const Panel& p, const float* x, unsigned rows, float* y, unsigned flags = 0U, float* dst = nullptr,
                unsigned dstride = 0U) const {
        const bool tail = tall::tail_policy();
        GemmArgs a{x, p.w.as<const _Float16>(), y, p.inp, rows, p.n16, p.n16 / 16U, 0U, dst, p.b.as<const float>(), failure.as<unsigned>(),
                   dstride, p.n, flags | (tail ? kSkipIdle : 0U), p.inv};
        if (tall::r16_wmma_enabled() && rows > 0U && rows <= 16U && a.tiles > 0U && p.inp % layout::kGemmIn == 0U &&
            static_cast<std::uint64_t>(rows) * p.inp * 4ULL < 0x100000000ULL) {
            const unsigned grid_x = (a.tiles + tall::kR16Waves - 1U) / tall::kR16Waves;
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gemm_r16_kernel<tall::kR16Waves>, dim3(grid_x),
                                 dim3(32U * tall::kR16Waves), 0, stream, a);
            return;
        }
        const unsigned gx = (rows + tall::kRows - 1U) / tall::kRows;
        const tall::Plan pl = tall::plan(a.tiles, rows, tail);
        if (opt.forms.column_fast) {  // the same launches on a column-fast grid (grid.x = column block)
            if (pl.full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gemm_form_kernel<16, false>), dim3(pl.full, gx), dim3(256), 0, stream, a);
            a.tile0 = pl.full * 16U;
            const dim3 fast(pl.gy, gx);
            switch (pl.tc) {
            case 4: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gemm_form_kernel<4, false>), fast, dim3(256), 0, stream, a); break;
            case 2: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gemm_form_kernel<2, false>), fast, dim3(256), 0, stream, a); break;
            case 1: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gemm_form_kernel<1, false>), fast, dim3(256), 0, stream, a); break;
            default: break;
            }
            return;
        }
        if (pl.full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gemm_kernel<16>, dim3(gx, pl.full), dim3(256), 0, stream, a);
        a.tile0 = pl.full * 16U;
        const dim3 grid(gx, pl.gy);
        switch (pl.tc) {
        case 4: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gemm_kernel<4>, grid, dim3(256), 0, stream, a); break;
        case 2: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gemm_kernel<2>, grid, dim3(256), 0, stream, a); break;
        case 1: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, gemm_kernel<1>, grid, dim3(256), 0, stream, a); break;
        default: break;
        }
    }
    // Split operand in one pass (EncoderForms::hilo): a hi and a lo chain per column tile, so a work-group holds at
    // most four column tiles (eight accumulators). They do not all stay in registers: the recorded build of the
    // four-tile form spills 231 VGPRs (480 B of scratch) and the two-tile form 57 (120 B), see
    // tools/kernel_scratch_allowance.txt; read the generated code before timing this form. A dead tile of the last
    // column block is computed and never stored. `flags` are the store bits of the finished sum (no kSum: the store
    // gets hi + lo).
    void launch_hilo(const Panel& p, const float* x, unsigned rows, float* y, unsigned flags = 0U, float* dst = nullptr,
                     unsigned dstride = 0U) const {
        const GemmArgs a{x, p.w.as<const _Float16>(), y, p.inp, rows, p.n16, p.n16 / 16U, 0U, dst, p.b.as<const float>(), failure.as<unsigned>(),
                         dstride, p.n, flags | (tall::tail_policy() ? kSkipIdle : 0U), p.inv};
        const unsigned gx = (rows + tall::kRows - 1U) / tall::kRows, tc = a.tiles >= 4U ? 4U : a.tiles >= 2U ? 2U : 1U;
        const dim3 grid((a.tiles + tc - 1U) / tc, gx);
        switch (tc) {
        case 4: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gemm_form_kernel<4, true>), grid, dim3(256), 0, stream, a); break;
        case 2: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gemm_form_kernel<2, true>), grid, dim3(256), 0, stream, a); break;
        default: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (gemm_form_kernel<1, true>), grid, dim3(256), 0, stream, a); break;
        }
    }
    // EncoderForms::mlp_pair applies: SwiGLU, whole output tiles, and a split operand only in its one-pass form.
    bool pair_mlp(const Panel& p, unsigned mode, bool split) const {
        return opt.forms.mlp_pair && mode == 2U && p.n % 32U == 0U && p.n16 == p.n && (!split || opt.forms.hilo);
    }
    // out[rows][ostride] (columns < p.n / 2) = swiglu of the two halves of x * p: the first MLP linear and its
    // activation in one pass (pair store). Bits of gemm() + act_kernel mode 2.
    void mlp_pair(const Panel& p, const float* x, unsigned rows, float* out, unsigned ostride, bool gate_first, float limit, bool split) const {
        const unsigned cap = std::max(128U, static_cast<unsigned>(0xFFFFFFFFULL / (4ULL * p.inp)) / 128U * 128U);
        for (unsigned r0 = 0; r0 < rows; r0 += cap) {
            const unsigned nr = std::min(cap, rows - r0), gx = (nr + tall::kRows - 1U) / tall::kRows;
            PairArgs a{x + static_cast<std::size_t>(r0) * p.inp, p.w.as<const _Float16>(), out + static_cast<std::size_t>(r0) * ostride,
                       p.b.as<const float>(), failure.as<unsigned>(), p.inp, nr, ostride, p.n / 32U, 0U, gate_first ? 1U : 0U,
                       tall::tail_policy() ? 1U : 0U, p.inv, limit};
            if (split) {  // two chains per column tile: two output tiles per work-group
                const unsigned full = a.tiles / 2U;
                if (full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (pair_kernel<4, true>), dim3(full, gx), dim3(256), 0, stream, a);
                a.tile0 = full * 2U;
                if (a.tiles % 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (pair_kernel<2, true>), dim3(1U, gx), dim3(256), 0, stream, a);
                continue;
            }
            const unsigned full = a.tiles / 8U;
            if (full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (pair_kernel<16, false>), dim3(full, gx), dim3(256), 0, stream, a);
            a.tile0 = full * 8U;
            if (a.tiles % 8U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (pair_kernel<2, false>), dim3(a.tiles % 8U, gx), dim3(256), 0, stream, a);
        }
    }
    // dst[rows][dstride] (columns < p.n) = (add ? dst : 0) + sums * scale + bias: the whole linear. `raw` is the
    // [rows][p.n16] scratch of the two-kernel form (it may be dst when dstride == p.n16). Fused form (default): the GEMM
    // stores the final value; with split activations the low pass reads the high sums from `raw` and finishes there.
    // STRIX_VISION_GEMM_EPILOGUE=0 restores GEMM + affine kernel (bit-identical results).
    void linear(const Panel& p, const float* x, unsigned rows, float* raw, float* dst, unsigned dstride, bool add, float* lo,
                float* ylo) const {
        if (!fused() || (dst == raw && dstride != p.n16)) {
            gemm(p, x, rows, raw, lo, ylo);
            affine(dst, dstride, raw, p, rows, add);
            return;
        }
        const unsigned mode = kAffine | (add ? kResidual : 0U) | (dst == raw ? kPadRaw : 0U);
        const unsigned cap = std::max(128U, static_cast<unsigned>(0xFFFFFFFFULL / (4ULL * p.inp)) / 128U * 128U);
        for (unsigned r0 = 0; r0 < rows; r0 += cap) {
            const unsigned nr = std::min(cap, rows - r0);
            const float* xs = x + static_cast<std::size_t>(r0) * p.inp;
            float* ys = raw + static_cast<std::size_t>(r0) * p.n16;
            float* ds = dst + static_cast<std::size_t>(r0) * dstride;
            if (!lo) {
                launch(p, xs, nr, ys, mode, ds, dstride);
                continue;
            }
            if (opt.forms.hilo) {
                launch_hilo(p, xs, nr, ys, mode, ds, dstride);
                continue;
            }
            const std::size_t count = static_cast<std::size_t>(nr) * p.inp;
            launch(p, xs, nr, ys);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, split_lo_kernel, dim3(blocks_of(count)), dim3(256), 0, stream, xs, lo, count);
            launch(p, lo, nr, ys, mode | kSum, ds, dstride);
        }
    }
    void affine(float* dst, unsigned dstride, const float* src, const Panel& p, unsigned rows, bool add) const {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, affine_kernel, dim3(blocks_of(static_cast<std::size_t>(rows) * p.n)), dim3(256), 0, stream, dst, dstride, src,
                           p.n16, p.n, rows, p.b.as<const float>(), p.inv, add ? 1U : 0U, failure.as<unsigned>());
    }
    template <bool Gelu = false>
    void staged(const Panel& p, const _Float16* x, unsigned tile_rows, unsigned rows, float* dst,
                unsigned pitch, bool add, _Float16* act = nullptr) const {
        const bool tail = tall::tail_policy();
        const unsigned cap = std::min(65535U * tall::kRows, std::max(128U, static_cast<unsigned>(0xFFFFFFFFULL / (4ULL * p.inp)) / 128U * 128U));
        for (unsigned r0 = 0; r0 < rows; r0 += cap) {
            const unsigned nr = std::min(cap, rows - r0), gy = (nr + tall::kRows - 1U) / tall::kRows;
            StageArgs a{x + std::size_t{r0} * 64U, p.w.as<const _Float16>(), p.b.as<const float>(),
                        dst ? dst + std::size_t{r0} * pitch : nullptr, act ? act + std::size_t{r0} * 64U : nullptr,
                        failure.as<unsigned>(), p.inp, nr, tile_rows, p.n16 / 16U, 0U, p.n, pitch, p.inv, add, tail};
            const tall::Plan pl = tall::plan(a.tiles, nr, tail);
            // The x16 form loads its A fragments straight from global memory: like every x16 launch (tall::x16_tc)
            // it uses at most 4-tile columns. A 16-tile column keeps 16 accumulator chains live and spills. Same
            // chains per column, so the bits match the 16-tile grouping.
            if (pl.full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (staged_kernel<4, Gelu>), dim3(pl.full * 4U, gy), dim3(256), 0, stream, a);
            a.tile0 = pl.full * 16U;
            const dim3 grid(pl.gy, gy);
            switch (pl.tc) {
            case 4: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (staged_kernel<4, Gelu>), grid, dim3(256), 0, stream, a); break;
            case 2: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (staged_kernel<2, Gelu>), grid, dim3(256), 0, stream, a); break;
            case 1: STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (staged_kernel<1, Gelu>), grid, dim3(256), 0, stream, a); break;
            default: break;
            }
        }
    }
    void staged_pair(const Panel& p, const _Float16* x, unsigned tile_rows, unsigned rows, _Float16* act,
                     unsigned pitch, bool gate_first, float limit) const {
#if defined(STRIX_HAS_WMMA_F16_W32) || defined(__gfx1151__) || defined(__HIP_PLATFORM_AMD__)
        const bool tail = tall::tail_policy();
        const unsigned cap = std::min(65535U * tall::kRows, std::max(128U, static_cast<unsigned>(0xFFFFFFFFULL / (4ULL * p.inp)) / 128U * 128U));
        for (unsigned r0 = 0; r0 < rows; r0 += cap) {
            const unsigned nr = std::min(cap, rows - r0), gy = (nr + tall::kRows - 1U) / tall::kRows;
            StagePairArgs a{x + std::size_t{r0} * 64U, p.w.as<const _Float16>(), p.b.as<const float>(),
                            act + std::size_t{r0} * 64U, failure.as<unsigned>(), p.inp, nr, tile_rows,
                            p.n / 32U, 0U, pitch, gate_first ? 1U : 0U, p.inv, limit, tail};
            // Like staged(), X16Cols loads A fragments from global memory, so cap at TC=4 (2 output tiles per WG).
            const unsigned full = a.tiles / 2U;
            if (full) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (staged_pair_kernel<4>), dim3(full, gy), dim3(256), 0, stream, a);
            a.tile0 = full * 2U;
            if (a.tiles % 2U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (staged_pair_kernel<2>), dim3(1U, gy), dim3(256), 0, stream, a);
        }
#else
        (void)p; (void)x; (void)tile_rows; (void)rows; (void)act; (void)pitch; (void)gate_first; (void)limit;
        throw std::logic_error("vision encoder: staged SwiGLU requires gfx1151 / WMMA F16 W32");
#endif
    }
    template <class Out>
    void norm(const float* x, Out* y, unsigned pitch, unsigned rows, const Dev& w, const Dev& b) const {
        const unsigned layer = cfg.norm == EncoderConfig::Norm::layernorm ? 1U : 0U;
        if (opt.forms.norm_wave && cfg.width <= kNormWaveWidth) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, norm_wave_kernel<Out>, dim3(rows), dim3(256), 0, stream, x, pitch, y, pitch, cfg.width,
                               w.as<const float>(), b.as<const float>(), cfg.eps, layer);
            return;
        }
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, norm_kernel<Out>, dim3(rows), dim3(256), 0, stream, x, pitch, y, pitch, cfg.width, w.as<const float>(),
                           b.as<const float>(), cfg.eps, layer);
    }
    template <template <unsigned, unsigned, unsigned> class Policy, unsigned D, unsigned Terms>
    void attention_dp80(const AttnArgs& slice) const {
        if constexpr (Terms == 1) {
            if (wide_attention_80) {
                attn_core::dense::launch<WideAttention80<Policy, D>>(slice, slice.heads, stream);
                return;
            }
        }
        attn_core::dense::launch<Policy<D, 80, Terms>>(slice, slice.heads, stream);
    }
    template <template <unsigned, unsigned, unsigned> class Policy, unsigned Terms> void attention_terms(const AttnArgs& a, unsigned d) const {
        static_assert(Policy<64, 64, Terms>::Shape::positions <= 128U && 128U % Policy<64, 64, Terms>::Shape::positions == 0U);
        static_assert(Policy<72, 80, Terms>::Shape::positions <= 128U && 128U % Policy<72, 80, Terms>::Shape::positions == 0U);
        static_assert(Policy<80, 80, Terms>::Shape::positions <= 128U && 128U % Policy<80, 80, Terms>::Shape::positions == 0U);
        static_assert(Policy<96, 96, Terms>::Shape::positions <= 128U && 128U % Policy<96, 96, Terms>::Shape::positions == 0U);
        static_assert(Policy<128, 128, Terms>::Shape::positions <= 128U && 128U % Policy<128, 128, Terms>::Shape::positions == 0U);
        const auto dispatch = [&](const AttnArgs& slice) {
            switch (d) {
            case 64: attn_core::dense::launch<Policy<64, 64, Terms>>(slice, slice.heads, stream); break;
            case 72: attention_dp80<Policy, 72, Terms>(slice); break;
            case 80: attention_dp80<Policy, 80, Terms>(slice); break;
            case 96: attn_core::dense::launch<Policy<96, 96, Terms>>(slice, slice.heads, stream); break;
            case 128: attn_core::dense::launch<Policy<128, 128, Terms>>(slice, slice.heads, stream); break;
            default: throw std::invalid_argument("vision encoder: head dimension");
            }
        };
        const unsigned total = a.q_rows;
        const unsigned cap = opt.attn_query_slice_rows;
        if (cap == 0U || total <= cap) {
            dispatch(a);
            return;
        }
        // Slice along contiguous 128-row-aligned query blocks so large O(N^2) attention grids (e.g. 4K = 65,536
        // patches) stay well under GPU watchdog timeouts while every work-group (64 or 128 rows) covers the exact
        // same rows and key-tile loop as an unsliced launch (bit-exact for BidirPolicy and StoragePolicy).
        const unsigned step = std::max(128U, (cap / 128U) * 128U);
        for (unsigned q0 = 0; q0 < total; q0 += step) {
            AttnArgs slice = a;
            slice.q_offset = a.q_offset + q0;
            slice.q_rows = std::min(step, total - q0);
            dispatch(slice);
        }
    }
    void attention(const AttnArgs& a, unsigned d) const {
        if (opt.forms.key_range) {
            if (a.klo) attention_terms<StoragePolicy, 2>(a, d);
            else attention_terms<StoragePolicy, 1>(a, d);
        } else if (a.klo) {
            attention_terms<BidirPolicy, 2>(a, d);
        } else {
            attention_terms<BidirPolicy, 1>(a, d);
        }
    }
    void sync(const char* what) const {
        ck(hipStreamSynchronize(stream), what);
        ck(hipGetLastError(), what);
    }
    // Rows of `pitch` floats on the device -> [rows][width] on the host.
    std::vector<float> download(const float* dev, unsigned pitch, unsigned rows, unsigned width) const {
        sync("encode");
        std::vector<float> raw(std::size_t{rows} * pitch);
        ck(hipMemcpy(raw.data(), dev, raw.size() * 4U, hipMemcpyDeviceToHost), "download");
        if (pitch == width) return raw;
        std::vector<float> out(std::size_t{rows} * width);
        for (unsigned r = 0; r < rows; ++r) std::memcpy(&out[std::size_t{r} * width], &raw[std::size_t{r} * pitch], std::size_t{width} * 4U);
        return out;
    }
    // drained: the caller's download() of this encode already waited for the stream (nothing was enqueued since), so
    // the flag is read without a second wait.
    void check_failure(bool drained = false) const {
        unsigned bits = 0;
        if (!drained) sync("encode");
        ck(hipMemcpy(&bits, failure.p, 4U, hipMemcpyDeviceToHost), "failure flag");
        if (bits) throw std::runtime_error("vision encoder: numeric failure bits " + std::to_string(bits));
    }
};

Encoder::Encoder(EncoderConfig cfg, EncoderOptions opt) : impl_(std::make_unique<Impl>()) {
    std::string why;
    if (!hip_supported(cfg, &why)) throw std::invalid_argument("vision encoder: " + why);
    if (opt.attention_terms != 1U && opt.attention_terms != 2U) throw std::invalid_argument("vision encoder: attention_terms is 1 or 2");
    impl_->cfg = std::move(cfg);
    impl_->opt = opt;
    impl_->stream = static_cast<hipStream_t>(opt.stream);
    impl_->failure = Dev(layout::kAlign);
}
Encoder::~Encoder() = default;
const char* Encoder::arithmetic() const { return effective_arithmetic(impl_->opt); }

void Encoder::load(const EncoderWeights& w) {
    auto& im = *impl_;
    validate(im.cfg, w);
    unload();
    EncoderLoadStats& ls = im.load_stats;
    ls = {};
    const auto t0 = LoadClock::now();
    im.patch = make_panel(w.patch_w, w.patch_b, &ls);
    im.blocks.reserve(w.blocks.size());
    for (const auto& b : w.blocks) {
        Block d;
        d.qkv = make_panel(b.qkv_w, b.qkv_b, &ls);
        d.out = make_panel(b.out_w, b.out_b, &ls);
        d.mlp1 = make_panel(b.mlp1_w, b.mlp1_b, &ls);
        d.mlp2 = make_panel(b.mlp2_w, b.mlp2_b, &ls);
        auto tv = LoadClock::now();
        d.n1w = make_vector(b.norm1_w, im.cfg.width);
        d.n1b = make_vector(b.norm1_b, im.cfg.width);
        d.n2w = make_vector(b.norm2_w, im.cfg.width);
        d.n2b = make_vector(b.norm2_b, im.cfg.width);
        if (im.cfg.qk_norm) {
            d.qnw = make_vector(b.q_norm_w, im.cfg.head_dim());
            d.qnb = make_vector(b.q_norm_b, im.cfg.head_dim());
            d.knw = make_vector(b.k_norm_w, im.cfg.head_dim());
            d.knb = make_vector(b.k_norm_b, im.cfg.head_dim());
        }
        ls.vectors_ms += ms_from(tv);
        im.blocks.push_back(std::move(d));
    }
    if (im.cfg.embed_norm) {
        auto tv = LoadClock::now();
        im.enw = make_vector(w.embed_norm_w, im.cfg.width);
        im.enb = make_vector(w.embed_norm_b, im.cfg.width);
        ls.vectors_ms += ms_from(tv);
    }
    if (im.cfg.final_norm) {
        auto tv = LoadClock::now();
        im.fnw = make_vector(w.final_norm_w, im.cfg.width);
        im.fnb = make_vector(w.final_norm_b, im.cfg.width);
        ls.vectors_ms += ms_from(tv);
    }
    im.loaded = true;
    ls.total_ms = std::chrono::duration<double, std::milli>(LoadClock::now() - t0).count();
}

const EncoderLoadStats& Encoder::load_stats() const { return impl_->load_stats; }

void Encoder::unload() {
    auto& im = *impl_;
    im.loaded = false;
    im.patch = Panel{};
    im.blocks.clear();
    im.enw.reset();
    im.enb.reset();
    im.fnw.reset();
    im.fnb.reset();
    im.drop_workspace();
    im.projector.clear();
    im.px.reset();
    im.py.reset();
    im.pact.reset();
    im.py2.reset();
    im.plo.reset();
    im.pylo.reset();
    im.phid.reset();
    im.stage.reset();
}

bool Encoder::loaded() const { return impl_->loaded; }

std::size_t Encoder::device_bytes() const {
    const auto& im = *impl_;
    std::size_t b = im.patch.bytes() + im.enw.n + im.enb.n + im.fnw.n + im.fnb.n + im.ws.n + im.failure.n;
    for (const auto& d : im.blocks) b += d.qkv.bytes() + d.out.bytes() + d.mlp1.bytes() + d.mlp2.bytes() + d.vector_bytes();
    for (const auto& [key, p] : im.projector.entries()) b += p.bytes();
    return b + im.px.n + im.py.n + im.pact.n + im.py2.n + im.plo.n + im.pylo.n + im.phid.n;
}

std::size_t Encoder::pinned_host_bytes() const { return impl_->stage.n; }

EncoderOutput Encoder::encode(const PatchGrid& grid, const PositionInputs& pos) {
    EncodeStats stats;
    return encode(grid, pos, stats);
}

EncoderOutput Encoder::encode(const PatchGrid& grid, const PositionInputs& pos, EncodeStats& stats) {
    return run(grid, pos, stats, false);
}

EncoderOutput Encoder::encode_for_projection(const PatchGrid& grid, const PositionInputs& pos) {
    EncodeStats stats;
    return run(grid, pos, stats, project_device());
}

void Encoder::reserve(unsigned rows, unsigned tiles) {
    auto& im = *impl_;
    const EncoderPlan pl = plan(im.cfg, rows, tiles, im.opt);
    if (im.ws.n < pl.workspace_bytes()) {
        im.drop_workspace();
        im.ws = Dev(pl.workspace_bytes());
    }
}

void Encoder::prepare_linear(const Tensor& w, const Tensor& bias) {
    if (!w) throw std::invalid_argument("vision encoder: prepare_linear operand");
    (void)impl_->panel_for(w, bias);
}

EncoderOutput Encoder::run(const PatchGrid& grid, const PositionInputs& pos, EncodeStats& stats, bool keep_hidden) {
    auto& im = *impl_;
    const auto& c = im.cfg;
    if (!im.loaded) throw std::logic_error("vision encoder: encode before load");
    validate(c, grid, pos);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<unsigned> tiles = grid.tile_end;
    if (tiles.empty()) tiles.push_back(grid.rows);
    const bool any_full = std::any_of(c.full_attention_layers.begin(), c.full_attention_layers.end(), [](bool v) { return v; });
    const bool any_window = c.full_attention_layers.empty() ||
                            std::any_of(c.full_attention_layers.begin(), c.full_attention_layers.end(), [](bool v) { return !v; });
    std::uint64_t slots64 = 0;
    const bool storage_keys = im.opt.forms.key_range;
    if (any_window)
        for (std::size_t t = 0; t < tiles.size(); ++t) slots64 += layout::key_slots(tiles[t] - (t ? tiles[t - 1U] : 0U), storage_keys);
    if (any_full) slots64 = std::max(slots64, std::uint64_t{layout::key_slots(grid.rows, storage_keys)});
    if (slots64 > 0x7FFFFFF0ULL) throw std::invalid_argument("vision encoder: too many rows");
    const unsigned N = grid.rows, slots = static_cast<unsigned>(slots64);
    const auto g = layout::geometry(c, N, slots, im.opt);
    const std::size_t need = g.fixed() + g.mlp();
    if (im.ws.n < need) {
        im.drop_workspace();
        im.ws = Dev(need);
    }
    im.hid = nullptr;  // this encode overwrites the workspace
    ++im.epoch;
    const auto stream = im.stream;
    // Zero workspace: the GEMM input pads (in % 128) and the padded head components are never written afterwards, so
    // a workspace cleared for this geometry before still has them zero; another geometry moves them.
    if (!im.ws_clear || im.ws_rows != N || im.ws_tiles != grid.tile_end) {
        ck(hipMemsetAsync(im.ws.p, 0, need, stream), "workspace clear");
        im.ws_clear = true;
        im.ws_rows = N;
        im.ws_tiles = grid.tile_end;
        im.rope_cos = nullptr;
        im.rope_sin = nullptr;
    }
    ck(hipMemsetAsync(im.failure.p, 0, 4U, stream), "failure clear");
    std::size_t used = 0;
    const auto take = [&](std::size_t bytes) {
        auto* p = static_cast<unsigned char*>(im.ws.p) + used;
        used += bytes;
        return p;
    };
    const auto f32 = [&](std::size_t bytes) { return bytes ? reinterpret_cast<float*>(take(bytes)) : nullptr; };
    float* const dpatch = f32(g.patches);
    float* const dpos = f32(g.pos);
    float* const dcos = f32(g.trig);
    float* const dsin = f32(g.trig);
    float* const x = f32(g.x);
    float* const nrm = f32(g.nrm);
    float* const qkv = f32(g.qkv);
    float* const q = f32(g.q);
    float* const ao = f32(g.ao);
    float* const cmp = f32(g.cmp);
    float* const o = f32(g.o);
    auto* const k = reinterpret_cast<_Float16*>(take(g.k));
    auto* const vt = reinterpret_cast<_Float16*>(take(g.vt));
    auto* const klo = g.klo ? reinterpret_cast<_Float16*>(take(g.klo)) : nullptr;
    auto* const vtlo = g.vtlo ? reinterpret_cast<_Float16*>(take(g.vtlo)) : nullptr;
    float* const lo = f32(g.lo);
    float* const ylo = f32(g.ylo);
    float* const mid = f32(g.mid);
    float* const act = f32(g.act);
    float* const o2 = f32(g.o2);
    float* const mlo = f32(g.mlo);
    float* const mylo = f32(g.mylo);
    if (used != need) throw std::logic_error("vision encoder: workspace layout");

    // Host -> device inputs: the four input buffers lead the workspace, so they are staged in page-locked memory
    // (zeros in the pads, as the clear leaves them) and go up in one asynchronous copy behind the clear. When the
    // cached RoPE cos/sin tables already reside at dcos/dsin, skip recomputing FP64 trig and upload only [dpatch, dpos].
    // The staging buffer is free again when this encode returns (it ends with a stream synchronisation).
    {
        const bool upload_rope = g.rope && (im.rope_cos != dcos || im.rope_sin != dsin || im.rope_angles != pos.angles);
        const auto* const prefix_end = reinterpret_cast<const unsigned char*>(upload_rope || !g.rope ? x : dcos);
        const std::size_t prefix = static_cast<std::size_t>(prefix_end - static_cast<const unsigned char*>(im.ws.p));
        im.stage.grow(prefix);
        auto* const base = static_cast<unsigned char*>(im.stage.p);
        std::memset(base, 0, prefix);
        const auto at = [&](const float* dev) {
            return reinterpret_cast<float*>(base + (reinterpret_cast<const unsigned char*>(dev) - static_cast<unsigned char*>(im.ws.p)));
        };
        if (g.pp == g.p) {
            std::memcpy(at(dpatch), grid.data.data(), grid.data.size() * 4U);
        } else {
            float* const hp = at(dpatch);
            for (unsigned r = 0; r < N; ++r) std::memcpy(&hp[std::size_t{r} * g.pp], &grid.data[std::size_t{r} * g.p], std::size_t{g.p} * 4U);
        }
        if (!pos.addend.empty()) std::memcpy(at(dpos), pos.addend.data(), pos.addend.size() * 4U);
        if (upload_rope) {
            layout::compute_rope_trig(pos.angles.data(), pos.angles.size(), at(dcos), at(dsin));
        }
        ck(hipMemcpyAsync(im.ws.p, base, prefix, hipMemcpyHostToDevice, stream), "input upload");
        if (upload_rope) {
            im.rope_cos = dcos;
            im.rope_sin = dsin;
            im.rope_angles = pos.angles;
        }
    }

    EncoderOutput out;
    out.rows = N;
    out.width = c.width;
    stats.layer_ms.clear();
    const unsigned mode = c.mlp == EncoderConfig::Mlp::gelu ? 0U : c.mlp == EncoderConfig::Mlp::gelu_tanh ? 1U : 2U;
    // Steps of the shared plan (encoder_plan.hpp): the order comes from tower::drive, the packing and kernel schedule stay here.
    // Rotary angles are applied inside the per-tile pack launch, so rope() has no separate launch.
    struct Steps {
        Encoder::Impl& im;
        const EncoderConfig& c;
        const layout::Geometry& g;
        EncodeStats& stats;
        hipStream_t stream;
        unsigned N, slots, mode;
        float *dpos, *dcos, *dsin, *dpatch, *x, *nrm, *qkvb, *q, *ao, *cmp, *o, *o2, *lo, *ylo, *mid, *act, *mlo, *mylo;
        _Float16 *k, *vt, *klo, *vtlo;
        unsigned slot0 = 0;
        std::chrono::steady_clock::time_point tl;
        const float* hidden;

        void embed() { im.linear(im.patch, dpatch, N, o, x, g.wp, false, lo, ylo); }
        void add_positions() {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, add_rows_kernel, dim3(blocks_of(static_cast<std::size_t>(N) * g.w)), dim3(256), 0, stream, x, g.wp,
                               static_cast<const float*>(dpos), g.w, N);
        }
        void norm_embed() { im.norm(x, x, g.wp, N, im.enw, im.enb); }  // in place: each thread rewrites only the elements it read
        void layer_begin(unsigned) { tl = std::chrono::steady_clock::now(); }
        void block_norm(const Dev& weight, const Dev& bias) {
            if (g.stage_f16) im.norm(x, reinterpret_cast<_Float16*>(nrm), g.wp, N, weight, bias);
            else im.norm(x, nrm, g.wp, N, weight, bias);
        }
        void attn_norm(unsigned l) { block_norm(im.blocks[l].n1w, im.blocks[l].n1b); }
        void qkv(unsigned l) {
            const auto& B = im.blocks[l];
            if (g.stage_f16) im.staged(B.qkv, reinterpret_cast<_Float16*>(nrm), N, N, qkvb, g.q16, false);
            else im.linear(B.qkv, nrm, N, qkvb, qkvb, g.q16, false, lo, ylo);
            if (c.qk_norm) {
                const dim3 qk_grid(N, (2U * g.heads + 7U) / 8U);
                const unsigned layer = c.norm == EncoderConfig::Norm::layernorm ? 1U : 0U;
                if (g.d <= 96U)
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qk_norm_kernel<3U>, qk_grid, dim3(256), 0, stream, qkvb, g.q16, g.heads, g.d, g.w,
                                         B.qnw.as<const float>(), B.qnb.as<const float>(), B.knw.as<const float>(), B.knb.as<const float>(),
                                         c.eps, layer);
                else
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qk_norm_kernel<4U>, qk_grid, dim3(256), 0, stream, qkvb, g.q16, g.heads, g.d, g.w,
                                         B.qnw.as<const float>(), B.qnb.as<const float>(), B.knw.as<const float>(), B.knb.as<const float>(),
                                         c.eps, layer);
            }
            slot0 = 0;
        }
        void rope(unsigned) {}
        void attend(unsigned, unsigned row0, unsigned n) {
            const bool storage = im.opt.forms.key_range;
            const unsigned cap = layout::key_slots(n, storage);
            const PackArgs pa{qkvb, dcos, dsin, q, k, vt, klo, vtlo, im.failure.as<unsigned>(), g.q16, row0, n, slot0, g.heads, g.d, g.dp, g.w, slots,
                              c.rope_pairing == EncoderConfig::RopePairing::half ? 1U : 0U};
            if (im.opt.forms.pack_tiled) {
                const dim3 grid((cap + PT::slots - 1U) / PT::slots, g.hw / PT::dims);
                if (storage) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, pack_kernel<true>, grid, dim3(PT::threads), 0, stream, pa, cap);
                else STRIX_HIP_LAUNCH_GGL(Rdna3Layout, pack_kernel<false>, grid, dim3(PT::threads), 0, stream, pa, cap);
            } else if (storage) {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, pack_direct_kernel<true>, dim3(cap), dim3(256), 0, stream, pa);
            } else {
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, pack_direct_kernel<false>, dim3(cap), dim3(256), 0, stream, pa);
            }
            const AttnArgs aa{q, ao, k, vt, klo, vtlo, im.failure.as<unsigned>(), n, 0U, n, row0, slot0, g.heads, slots};
            im.attention(aa, g.d);
            slot0 += cap;
        }
        void out_proj(unsigned l) {
            const float* attn = ao;
            if (g.compact) {
                if (g.stage_f16) {
                    auto* const tile = reinterpret_cast<_Float16*>(cmp);
                    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, compact_kernel<_Float16>, dim3(blocks_of(static_cast<std::size_t>(N) * g.w)),
                                         dim3(256), 0, stream, static_cast<const float*>(ao), tile, g.wp, g.heads, g.d, g.dp, N);
                    im.staged(im.blocks[l].out, tile, N, N, x, g.wp, true);
                    return;
                }
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, compact_kernel<float>, dim3(blocks_of(static_cast<std::size_t>(N) * g.w)), dim3(256), 0, stream,
                                   static_cast<const float*>(ao), cmp, g.wp, g.heads, g.d, g.dp, N);
                attn = cmp;
            }
            im.linear(im.blocks[l].out, attn, N, o, x, g.wp, true, lo, ylo);
        }
        void mlp_norm(unsigned l) { block_norm(im.blocks[l].n2w, im.blocks[l].n2b); }
        void mlp(unsigned l, unsigned r0, unsigned nr) {  // one row chunk, so the wide middle stays under the workspace cap
            const auto& B = im.blocks[l];
            if (g.stage_f16) {
                auto* const tile = reinterpret_cast<_Float16*>(act);
                const auto* const input = reinterpret_cast<const _Float16*>(nrm) + std::size_t{r0} * 64U;
                if (mode == 2U) {
                    im.staged_pair(B.mlp1, input, N, nr, tile, g.chunk, c.swiglu_gate_first, c.swiglu_limit);
                } else {
                    im.staged<true>(B.mlp1, input, N, nr, nullptr, g.chunk, false, tile);
                }
                im.staged(B.mlp2, tile, g.chunk, nr, x + std::size_t{r0} * g.wp, g.wp, true);
                return;
            }
            if (im.pair_mlp(B.mlp1, mode, mlo != nullptr)) {
                im.mlp_pair(B.mlp1, nrm + static_cast<std::size_t>(r0) * g.wp, nr, act, g.mp, c.swiglu_gate_first, c.swiglu_limit, mlo != nullptr);
            } else {
                im.gemm(B.mlp1, nrm + static_cast<std::size_t>(r0) * g.wp, nr, mid, mlo, mylo);
                const ActArgs a{mid, act, B.mlp1.b.as<const float>(), im.failure.as<unsigned>(), B.mlp1.inv, c.swiglu_limit, g.m116, g.mp, g.m, nr,
                                mode, c.swiglu_gate_first ? 1U : 0U};
                STRIX_HIP_LAUNCH_GGL(Rdna3Layout, act_kernel, dim3(blocks_of(static_cast<std::size_t>(nr) * g.m)), dim3(256), 0, stream, a);
            }
            im.linear(B.mlp2, act, nr, o2, x + static_cast<std::size_t>(r0) * g.wp, g.wp, true, mlo, mylo);
        }
        void tap(unsigned, std::vector<std::vector<float>>& taps) { taps.push_back(im.download(x, g.wp, N, g.w)); }
        void layer_end(unsigned) {
            if (stats.per_layer) {
                im.sync("encode");
                stats.layer_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl).count());
            }
        }
        void final_norm() {
            // A staged norm holds half tiles, never a hidden row. The last norm can overwrite x
            // just like norm_embed: all taps have already been collected.
            float* const result = g.stage_f16 ? x : nrm;
            im.norm(x, result, g.wp, N, im.fnw, im.fnb);
            hidden = result;
        }
    } steps{im, c, g, stats, stream, N, slots, mode, dpos, dcos, dsin, dpatch, x, nrm, qkv, q, ao, cmp, o, o2, lo, ylo, mid, act, mlo, mylo, k, vt, klo, vtlo, 0, {}, nullptr};
    steps.hidden = x;
    tower::drive(c, tower::tile_ends(grid), N, g.chunk, !pos.addend.empty(), steps, out);
    const float* const hidden = steps.hidden;
    if (!keep_hidden) out.hidden = im.download(hidden, g.wp, N, g.w);
    im.check_failure(!keep_hidden);  // the download waited for the stream; a resident result waits here
    if (keep_hidden) {  // valid until the next encode, reserve() or unload()
        im.hid = hidden;
        im.hid_pitch = g.wp;
        out.device_epoch = im.epoch;
        out.device_owner = im.owner;
    }
    stats.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

void Encoder::linear(const Tensor& w, const Tensor& bias, const float* x, std::size_t rows, float* y) {
    auto& im = *impl_;
    if (!w || !x || !y || !rows || rows > 0x00FFFFFFU) throw std::invalid_argument("vision encoder: linear operands");
    const Panel& p = im.panel_for(w, bias);
    const unsigned nr = static_cast<unsigned>(rows);
    const std::size_t bytes = rows * p.inp * sizeof(float);
    std::vector<float> padded;
    if (p.inp != p.in) {
        padded.resize(rows * p.inp);
        for (std::size_t r = 0; r < rows; ++r) std::memcpy(&padded[r * p.inp], x + r * p.in, std::size_t{p.in} * 4U);
        x = padded.data();
    }
    grow(im.px, bytes);
    grow(im.py, rows * p.n16 * 4U);
    if (im.opt.split_activations) {
        grow(im.plo, bytes);
        grow(im.pylo, rows * p.n16 * 4U);
    }
    ck(hipMemsetAsync(im.failure.p, 0, 4U, im.stream), "failure clear");
    ck(hipMemcpyAsync(im.px.p, x, bytes, hipMemcpyHostToDevice, im.stream), "linear upload");
    float* const lo = im.opt.split_activations ? im.plo.as<float>() : nullptr;
    float* const ylo = im.opt.split_activations ? im.pylo.as<float>() : nullptr;
    im.linear(p, im.px.as<const float>(), nr, im.py.as<float>(), im.py.as<float>(), p.n16, false, lo, ylo);
    const std::vector<float> got = im.download(im.py.as<const float>(), p.n16, nr, p.n);  // synchronises before `padded` dies
    im.check_failure(true);
    std::memcpy(y, got.data(), got.size() * 4U);
}

void Encoder::merge_project(const EncoderOutput& hidden, unsigned grid_h, unsigned grid_w, const MergeProjector& m, float* rows) {
    auto& im = *impl_;
    const bool resident = hidden.device_epoch != 0;
    if (resident && (!hidden.resident_for(im.owner, im.epoch) || !im.hid))
        throw std::logic_error("vision encoder: the device hidden rows of this output were overwritten");
    const bool packed = m.layout == MergeProjector::Layout::packed_cells;
    if (!project_device() || (packed && !im.opt.forms.packed_project)) {
        // Packed cells already have the GEMM order. Without EncoderForms::packed_project they use the shared host
        // graph through device linear(): it reads host hidden rows only, so a device-resident output is refused here
        // by name.
        if (resident)
            throw std::invalid_argument("vision encoder: the packed-cell merge projector takes host hidden rows "
                                        "(encode(), not a device-resident encode_for_projection() output)");
        DenseOps::merge_project(hidden, grid_h, grid_w, m, rows);
        return;
    }
    const unsigned R = m.ratio, W = hidden.width;
    const auto geometry = layout::projector_geometry(hidden, grid_h, grid_w, m, rows, resident);
    const unsigned mw = geometry.mw, tokens = geometry.tokens;
    if (tokens > 0x00FFFFFFU) throw std::invalid_argument("vision encoder: merge projector rows");
    const Panel& p1 = im.panel_for(m.w1, m.b1);
    const Panel& p2 = im.panel_for(m.w2, m.b2);
    const auto stream = im.stream;
    const float* src = im.hid;
    unsigned pitch = im.hid_pitch;
    if (!resident) {  // host rows (a caller of encode()): one upload
        grow(im.phid, hidden.hidden.size() * 4U);
        ck(hipMemcpyAsync(im.phid.p, hidden.hidden.data(), hidden.hidden.size() * 4U, hipMemcpyHostToDevice, stream), "hidden upload");
        src = im.phid.as<const float>();
        pitch = W;
    }
    src += std::size_t{m.row_offset} * pitch;
    const std::size_t x1 = std::size_t{tokens} * p1.inp, y1 = std::size_t{tokens} * p1.n16, x2 = std::size_t{tokens} * p2.inp,
                      y2 = std::size_t{tokens} * p2.n16;
    grow(im.px, x1 * 4U);
    grow(im.py, y1 * 4U);
    grow(im.pact, x2 * 4U);
    grow(im.py2, y2 * 4U);
    float* lo = nullptr;
    float* ylo = nullptr;
    if (im.opt.split_activations) {
        grow(im.plo, std::max(x1, x2) * 4U);
        grow(im.pylo, std::max(y1, y2) * 4U);
        lo = im.plo.as<float>();
        ylo = im.pylo.as<float>();
    }
    ck(hipMemsetAsync(im.failure.p, 0, 4U, stream), "failure clear");
    if (packed)
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, pack_cells_kernel, dim3(blocks_of(x1)), dim3(256), 0, stream, src, pitch, im.px.as<float>(), p1.inp, p1.in, W, x1);
    else
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, unshuffle_kernel, dim3(blocks_of(x1)), dim3(256), 0, stream, src, pitch, im.px.as<float>(), p1.inp, p1.in, R,
                           m.row_major ? 1U : 0U, grid_h, grid_w, mw, x1);
    im.linear(p1, im.px.as<const float>(), tokens, im.py.as<float>(), im.py.as<float>(), p1.n16, false, lo, ylo);
    const unsigned act = m.act == Activation::gelu ? 0U : m.act == Activation::gelu_tanh ? 1U : 2U;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, project_act_kernel, dim3(blocks_of(x2)), dim3(256), 0, stream, im.py.as<const float>(), p1.n16, im.pact.as<float>(),
                       p2.inp, p1.n, act, x2);
    im.linear(p2, im.pact.as<const float>(), tokens, im.py2.as<float>(), im.py2.as<float>(), p2.n16, false, lo, ylo);
    const std::vector<float> got = im.download(im.py2.as<const float>(), p2.n16, tokens, p2.n);  // the one synchronisation
    im.check_failure(true);
    std::memcpy(rows, got.data(), got.size() * 4U);
}

void splice_rows(float* dst, std::size_t dst_stride, const std::uint16_t* src, unsigned width, const std::uint32_t* dst_row,
                 const std::uint32_t* src_row, unsigned count, void* stream) {
    if (!count) return;
    if (!dst || !src || !dst_row || !src_row || !width || dst_stride < width) throw std::invalid_argument("vision splice_rows");
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, splice_kernel, dim3(count), dim3(256), 0, static_cast<hipStream_t>(stream), dst, dst_stride, src, width, dst_row,
                       src_row);
    ck(hipGetLastError(), "splice_rows");
}

}  // namespace strix::vision
