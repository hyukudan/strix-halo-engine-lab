#include "strix/cuda/core/screened_q8.hpp"
#include "core/screened_head_plan.hpp"
#include "ptx.cuh"
#include "head_screened_compact.cuh"
#include "strix/weight/formats/ieee_half.hpp"
#include <cfloat>

namespace strix::cuda::core::screened_q8 {
namespace {
namespace plan = ::strix::core::screened_head_plan;
using Window = plan::Q8Window;
constexpr unsigned waves = plan::kPass1Waves;

struct Scratch {
    unsigned* plane; // three words per MMA fragment
    float* approx;
    plan::State* state;
    int2* moments;
};

Scratch split(Q8Tiled w, void* storage) {
    auto* p = static_cast<unsigned*>(storage);
    auto n = Window::groups(w.rows, w.width);
    auto* a = reinterpret_cast<float*>(p + n * 6);
    auto* state = reinterpret_cast<plan::State*>(a + Window::lanes * w.rows);
    return {p, a, state, reinterpret_cast<int2*>(state + Window::lanes)};
}

__device__ unsigned word(Q8Tiled w, unsigned i, unsigned g, unsigned j) {
    unsigned tg = (i / 16) * (w.width / 32) + g;
    return reinterpret_cast<const unsigned*>(w.codes)[tg * 128 + (i % 8) * 16 + (j / 2) * 4 + i % 16 / 8 + (j % 2) * 2];
}

__global__ void pack(Q8Tiled w, Scratch s) {
    unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned n = w.rows * (w.width / 16);
    if (k >= n) return;
    uint4 a = reinterpret_cast<const uint4*>(w.codes)[k];
    // Hide the fourth word's six bits in the other three words' low pairs.
    s.plane[k] = (a.x & 0xfcfcfcfcU) | ((a.w >> 2) & 0x03030303U);
    s.plane[k + n] = (a.y & 0xfcfcfcfcU) | ((a.w >> 4) & 0x03030303U);
    s.plane[k + 2 * n] = (a.z & 0xfcfcfcfcU) | ((a.w >> 6) & 0x03030303U);
}

__global__ void prep(A8Rows x, Scratch s) {
    unsigned r = blockIdx.x, g = threadIdx.x;
    if (!g) s.state[r] = {};
    if (g >= x.width / 32) return;
    int sum = 0, l1 = 0;
    for (int j = 0; j < 32; ++j) {
        int a = x.codes[r * x.stride + g * 32 + j];
        sum += a;
        l1 += abs(a);
    }
    s.moments[r * (x.width / 32) + g] = make_int2(sum, l1);
}

__device__ float tree(float a) {
    for (int d = 16; d; d /= 2) a = __fadd_rn(a, __shfl_down_sync(~0U, a, d));
    return a;
}

// One warp per vocabulary row. Retain the incumbent lane classes even for fallback.
__device__ float exact(Q8Tiled w, A8Rows x, unsigned i, unsigned r) {
    float a = 0;
    for (unsigned g = threadIdx.x % 32; g < w.width / 32; g += 32) {
        auto* v = reinterpret_cast<const int*>(x.codes + r * x.stride + g * 32);
        int dot = 0;
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) dot = __dp4a(int(word(w, i, g, j)), v[j], dot);
        unsigned tg = (i / 16) * (w.width / 32) + g;
        float m = __fmul_rn(::strix::weight::ieee_half::decode(w.scales[tg * 16 + i % 16]), x.deltas[r * (x.stride / 32) + g]);
        a = __fadd_rn(a, __fmul_rn(float(dot), m));
    }
    return tree(a);
}

// Eight warps cover disjoint groups of one 16 x 8 tile. As in the
// incumbent, adjacent activation words are paired in both MMA operands.
__global__ void screen(Q8Tiled w, A8Rows x, Scratch s, float* upper) {
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned gid = lane / 4, col = 2 * (lane % 4);
    unsigned groups = w.width / 32, n = w.rows * groups * 2;
    float a[4]{}, b[4]{};
    #pragma unroll 4
    for (unsigned g = warp; g < groups; g += waves) {
        unsigned tg = blockIdx.x * groups + g, k = tg * 32 + lane;
        unsigned p = s.plane[k], q = s.plane[k + n], t = s.plane[k + 2 * n];
        unsigned d = ((p & 0x03030303U) << 2) | ((q & 0x03030303U) << 4) | ((t & 0x03030303U) << 6);
        uint4 codes = make_uint4(p & 0xfcfcfcfcU, q & 0xfcfcfcfcU, t & 0xfcfcfcfcU, d);
        unsigned rb = gid < x.rows ? gid : 0;
        int2 v = reinterpret_cast<const int2*>(x.codes + rb * x.stride + g * 32)[lane % 4];
        int dots[4];
        ptx::mma_s8(codes, v.x, v.y, dots);
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            unsigned r = col + j % 2;
            if (r >= x.rows) continue;
            float scale = ::strix::weight::ieee_half::decode(w.scales[tg * 16 + gid + 8 * (j / 2)]);
            int2 moments = s.moments[r * groups + g];
            float m = scale * x.deltas[r * (x.stride / 32) + g];
            a[j] += (dots[j] + 1.5f * moments.x) * m;
            b[j] += moments.y * fabsf(m);
        }
    }
    __shared__ float2 parts[waves][128];
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j)
        parts[warp][lane + j * 32] = make_float2(a[j], b[j]);
    __syncthreads();
    unsigned t = threadIdx.x, j = t / 32, r = col + j % 2;
    if (t >= 128 || r >= x.rows) return;
    float z = 0, l1 = 0;
    #pragma unroll
    for (unsigned u = 0; u < waves; ++u) {
        z += parts[u][t].x;
        l1 += parts[u][t].y;
    }
    if (!(l1 < Window::limit) || !isfinite(z)) atomicExch(&s.state[r].flag, 1U);
    unsigned pos = r * w.rows + blockIdx.x * 16 + gid + 8 * (j / 2);
    s.approx[pos] = z;
    upper[pos] = __fadd_ru(z, __fadd_ru(l1 * Window::radius, Window::slack));
}

__global__ void seed(Q8Tiled w, A8Rows x, Scratch s) {
    unsigned r = blockIdx.x, t = threadIdx.x;
    if (s.state[r].flag) return;
    // The threshold is an exact score, independent of how the seed is selected.
    __shared__ float best[256];
    __shared__ unsigned index[256];
    float z = -FLT_MAX;
    unsigned id = 0;
    #pragma unroll 8
    for (unsigned i = t; i < w.rows; i += 256) {
        float y = s.approx[r * w.rows + i];
        if (y > z) { z = y; id = i; }
    }
    best[t] = z;
    index[t] = id;
    for (unsigned d = 128; d; d /= 2) {
        __syncthreads();
        if (t < d && best[t + d] > best[t]) {
            best[t] = best[t + d];
            index[t] = index[t + d];
        }
    }
    __syncthreads();
    if (t < 32) {
        float y = exact(w, x, index[0], r);
        if (!t) s.state[r].nx = y;
    }
}

// Once the exact seed is known the approximate scores are dead. Reuse
// their storage for the per-lane list (capacity is the entire vocabulary).
__global__ void compact(Q8Tiled w, Scratch s, float* y) {
    unsigned r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    auto& st = s.state[r];
    if (st.flag) return;
    unsigned offset = r * w.rows;
    bool keep = i < w.rows && !(y[offset + i] < st.nx);
    head_screened::append_candidate(keep, i, w.rows, reinterpret_cast<unsigned*>(s.approx + offset), &st.count);
    if (i < w.rows && !keep) y[offset + i] = -FLT_MAX;
}

// A tie at the running maximum (including signed zeros) conservatively
// requests full replay. A tied final maximum must have triggered this test.
template<bool Replay>
__global__ void rescore(Q8Tiled w, A8Rows x, Scratch s, float* y) {
    unsigned r = blockIdx.y, offset = r * w.rows;
    auto& st = s.state[r];
    if constexpr (Replay) {
        if (!st.flag) return;
    }
    const unsigned n = Replay ? w.rows : st.count;
    for (unsigned j = blockIdx.x * waves + threadIdx.x / 32; j < n; j += gridDim.x * waves) {
        unsigned i = Replay ? j : reinterpret_cast<unsigned*>(s.approx)[offset + j];
        float value = exact(w, x, i, r);
        if (!(threadIdx.x % 32)) {
            y[offset + i] = value;
            if constexpr (!Replay) {
                unsigned key = head_screened::order_key(value == 0 ? 0.f : value);
                if (atomicMax(&st.lkey, key) == key) atomicExch(&st.flag, 1U);
            }
        }
    }
}
}  // namespace

std::size_t bytes(Q8Tiled w) {
    if (!Window::admits(w.rows, w.width, 1)) return 0;
    return Window::groups(w.rows, w.width) * 24 + Window::lanes * (4 * w.rows + sizeof(plan::State) + 8 * (w.width / 32));
}

void prepare(Q8Tiled w, void* storage, cudaStream_t stream) {
    if (!bytes(w) || !storage || !w.codes || !w.scales || reinterpret_cast<std::uintptr_t>(w.codes) % 16 ||
        reinterpret_cast<std::uintptr_t>(storage) % 8) throw std::invalid_argument("Q8 screen image");
    pack<<<(2 * Window::groups(w.rows, w.width) + 255) / 256, 256, 0, stream>>>(w, split(w, storage));
}

void enqueue(Q8Tiled w, A8Rows x, void* storage, float* logits, cudaStream_t stream) {
    if (!Window::admits(w.rows, w.width, x.rows) || x.width != w.width || x.stride < w.width ||
        x.stride % 32 || x.stride > UINT32_MAX / x.rows || !x.codes || !x.deltas || !storage || !logits ||
        reinterpret_cast<std::uintptr_t>(x.codes) % 8) throw std::invalid_argument("Q8 screen window");
    auto s = split(w, storage);
    prep<<<x.rows, 256, 0, stream>>>(x, s);
    screen<<<w.rows / 16, waves * 32, 0, stream>>>(w, x, s, logits);
    seed<<<x.rows, 256, 0, stream>>>(w, x, s);
    compact<<<dim3((w.rows + 255) / 256, x.rows), 256, 0, stream>>>(w, s, logits);
    rescore<false><<<dim3(256, x.rows), waves * 32, 0, stream>>>(w, x, s, logits);
    rescore<true><<<dim3(256, x.rows), waves * 32, 0, stream>>>(w, x, s, logits);
}
}  // namespace strix::cuda::core::screened_q8
