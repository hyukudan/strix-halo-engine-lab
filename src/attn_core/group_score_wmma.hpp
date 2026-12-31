#pragma once
#include "attn_core/group_score_scan.hpp"
#include "attn_core/index_score_band.hpp"
#include "attn_core/index_score_wmma.hpp"
#include "strix/lowprec/capability.hpp"

namespace strix::attn_core::group_scan {

inline bool wmma_device() {
    int id;
    hipDeviceProp_t prop{};
    return hipGetDevice(&id) == hipSuccess && hipGetDeviceProperties(&prop, id) == hipSuccess &&
           prop.warpSize == 32 && lowprec::device_for_gfx(prop.gcnArchName) == lowprec::Device::gfx1151;
}

// Shared BF16 key prefix, monotonically growing visibility, unscaled dots.
// Each of the two wave fragments owns a separate row of 16 heads.
template<class V> struct GroupWmma {
    static constexpr auto kOp = idx::Operand::bf16;
    // Leave room for both resident queries and the 16 per-lane weights.
    static constexpr unsigned kKeyStepsPerBatch = 2;
    static constexpr unsigned kRows = idx::kQueries / 16;
    struct Args {
        typename V::Rows d;
        const float *q, *w;
        unsigned *keys, *hist, *bound;
        unsigned rows, stride, pools;
    };
    struct Ctx { unsigned first, end; };
    struct State { unsigned row[2], end[2]; float w[2][8]; };

    __device__ static bool begin(const Args& a, Ctx& c) {
        c.first = blockIdx.y * kRows;
        const unsigned next = c.first + kRows;
        c.end = V::pools(a.d, (next < a.rows ? next : a.rows) - 1);
        return c.end != 0;
    }
    __device__ static void stage_queries(const Args& a, const Ctx& c, std::uint16_t* tile) {
        for (unsigned i = threadIdx.x; i < idx::kQueries * idx::kPieces; i += idx::kThreads) {
            const unsigned q = i / idx::kPieces, piece = i % idx::kPieces;
            uint4 v{};
            if (c.first + q / 16 < a.rows) {
                const auto* src = reinterpret_cast<const float4*>(a.q + std::size_t{c.first} * 16 * 128 + i * 8);
                v = idx::pack8<kOp>(src[0], src[1]);
            }
            reinterpret_cast<uint4*>(tile)[idx::piece_slot(q, piece)] = v;
        }
    }
    __device__ static void init(const Args& a, const Ctx& c, State& st) {
#pragma unroll
        for (unsigned f = 0; f < 2; ++f) {
            const unsigned r = c.first + threadIdx.x / 32 * 2 + f;
            st.row[f] = r;
            st.end[f] = r < a.rows ? V::pools(a.d, r) : 0;
#pragma unroll
            for (unsigned e = 0; e < 8; ++e)
                st.w[f][e] = r < a.rows ? V::weight(a.w[r * 16 + 2 * e + threadIdx.x % 32 / 16]) : 0;
        }
    }
    __device__ static unsigned tiles(const Args&, const Ctx& c) { return (c.end + 127) / 128; }
    __device__ static bool live(const Args&, const Ctx&, unsigned) { return true; }
    __device__ static uint4 key_piece(const Args& a, const Ctx& c, unsigned kt, unsigned k, unsigned piece) {
        const unsigned p = kt * 128 + k;
        return p < c.end ? reinterpret_cast<const uint4*>(V::keys(a.d, c.first))[p * 16 + piece] : uint4{};
    }
    // Keys are already packed. Stage half a tile at a time so only one
    // accumulator fragment overlaps the resident query fragments.
    using RawKeyPiece = uint4;
    __device__ static uint4 fetch_key_piece(const Args& a, const Ctx& c, unsigned kt, unsigned k, unsigned piece) {
        return key_piece(a, c, kt, k, piece);
    }
    __device__ static uint4 pack_key_piece(const Args&, uint4 piece) { return piece; }
    __device__ static void tile_begin(const Args&, const Ctx&, State&, unsigned) {}
    __device__ static void tile_end(const Args&, const Ctx&, State&, unsigned) {}
    __device__ static void fragment(const Args& a, const Ctx&, State& st, unsigned kt, unsigned kf,
                                    const idx::Acc (&acc)[2]) {
        const unsigned lane = threadIdx.x % 32, p = kt * 128 + kf * 16 + lane;
#pragma unroll
        for (unsigned f = 0; f < 2; ++f) {
            float sum = 0;
#pragma unroll
            for (unsigned e = 0; e < 8; ++e)
                sum = __builtin_fmaf(st.w[f][e], acc[f][e] > 0 ? acc[f][e] : 0.0F, sum);
            sum += __shfl_xor(sum, 16, 32);
            if (lane < 16 && p < st.end[f])
                a.keys[std::size_t{st.row[f]} * a.stride + p] = V::key_of(sum);
        }
    }
};

// Bound magnitudes before squaring and floor norms to cover underflow.
// Outliers, non-finite inputs and queries not already BF16 force full refinement.
__device__ inline float norm_term(float x) {
    return __builtin_fabsf(x) <= 0x1p30F ? x * x : __builtin_inff();
}

template<class V>
__global__ void group_key_bound(typename GroupWmma<V>::Args a) {
    const unsigned p = blockIdx.x * 256 + threadIdx.x;
    float sum = 0x1p-60F;
    if (p < a.pools) {
        const auto* k = V::keys(a.d, a.rows - 1) + std::size_t{p} * 128;
        for (unsigned i = 0; i < 128; ++i)
            sum += norm_term(__builtin_bit_cast(float, unsigned(k[i]) << 16));
    }
    for (int d = 16; d; d >>= 1) sum = __builtin_fmaxf(sum, __shfl_xor(sum, d, 32));
    if (threadIdx.x % 32 == 0) atomicMax(a.bound, __builtin_bit_cast(unsigned, sum));
}

__device__ inline float group_score_value(unsigned key) {
    return __builtin_bit_cast(float, key & 0x80000000U ? key ^ 0x80000000U : ~key);
}

template<class V>
__global__ __launch_bounds__(256) void refine_group_scores(typename GroupWmma<V>::Args a, unsigned picks) {
    __shared__ unsigned hist[256], prefix, rem, count, ids[256];
    __shared__ float q[16][128], slots[8];
    const unsigned r = blockIdx.x, l = threadIdx.x, n = V::pools(a.d, r);
    unsigned* keys = a.keys + std::size_t{r} * a.stride;
    const float* w = a.w + r * 16;
    if (!l) { prefix = 0; rem = n < picks ? n : picks; }
    // Bracket the approximate kth score by its leading 24 ordered bits.
    for (int shift = 24; shift >= 8; shift -= 8) {
        hist[l] = 0;
        __syncthreads();
        for (unsigned p = l; p < n; p += 256) {
            const unsigned k = keys[p];
            if (shift == 24 || (k >> (shift + 8)) == prefix) atomicAdd(hist + ((k >> shift) & 255), 1U);
        }
        __syncthreads();
        if (!l) {
            unsigned d = 255;
            while (d && hist[d] < rem) rem -= hist[d--];
            prefix = (prefix << 8) | d;
        }
        __syncthreads();
    }
    const unsigned h = l / 16, lane = l % 16;
    float sq = 0x1p-60F;
    for (unsigned i = lane; i < 128; i += 16) {
        const float x = a.q[(std::size_t{r} * 16 + h) * 128 + i];
        q[h][i] = x;
        sq += (__builtin_bit_cast(unsigned, x) & 65535U) ? __builtin_inff() : norm_term(x);
    }
    for (int d = 8; d; d >>= 1) sq += __shfl_xor(sq, d, 16);
    const float weight = __builtin_fabsf(V::weight(w[h]));
    const float term = weight <= 0x1p30F && sq < __builtin_inff() ? weight * __builtin_sqrtf(sq) : __builtin_inff();
    // BF16 products are exact in FP32. 2^-13 covers both 128-term dot
    // reductions, both 16-head reductions and norm rounding (Cauchy-Schwarz).
    const float sum = idx::group_reduce(lane ? 0.0F : term, slots, [](float x, float y) { return x + y; });
    const float delta = idx::kSplitDotRelError * __builtin_sqrtf(__builtin_bit_cast(float, *a.bound)) * sum + 0x1p-70F;
    const float lo = group_score_value(prefix << 8) - 2 * delta;
    const float hi = group_score_value((prefix << 8) | 255) + 2 * delta;
    hist[l] = 0;
    __syncthreads();
    for (unsigned base = 0; base < n; base += 256) {
        if (!l) count = 0;
        __syncthreads();
        const unsigned p = base + l;
        if (p < n) {
            const float s = group_score_value(keys[p]);
            if (!(delta < __builtin_inff()) || !(s < lo || s > hi)) ids[atomicAdd(&count, 1U)] = p;
            else atomicAdd(hist + (keys[p] >> 24), 1U);
        }
        __syncthreads();
        if (l < count) {
            const unsigned id = ids[l];
            const auto* k = V::keys(a.d, r) + std::size_t{id} * 128;
            float dot[16]{};
            for (unsigned i = 0; i < 128; ++i) {
                const float v = __builtin_bit_cast(float, unsigned(k[i]) << 16);
#pragma unroll
                for (unsigned j = 0; j < 16; ++j) dot[j] = __builtin_fmaf(q[j][i], v, dot[j]);
            }
            float exact = 0;
#pragma unroll
            for (unsigned j = 0; j < 16; ++j)
                exact = __builtin_fmaf(V::weight(w[j]), dot[j] > 0 ? dot[j] : 0.0F, exact);
            keys[id] = V::key_of(exact);
            atomicAdd(hist + (keys[id] >> 24), 1U);
        }
        __syncthreads();
    }
    a.hist[r * 256 + l] = hist[l];
}

template<class V>
bool try_group_wmma(typename GroupWmma<V>::Args a, unsigned picks, hipStream_t stream) {
    if constexpr (V::kHeads == 16 && V::kDim == 128 && sizeof(typename V::Key) == 2) {
        if (a.rows < GroupWmma<V>::kRows || a.pools <= picks || a.pools > a.stride) return false;
        // The caller clears the bound word in the unused selection output.
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(group_key_bound<V>), dim3((a.pools + 255) / 256), dim3(256), 0, stream, a);
        idx::launch<GroupWmma<V>, true>(a, idx::wmma_split((a.pools + 127) / 128), (a.rows + 7) / 8, stream);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(refine_group_scores<V>), dim3(a.rows), dim3(256), 0, stream, a, picks);
        return true;
    }
    return false;
}

}  // namespace strix::attn_core::group_scan
