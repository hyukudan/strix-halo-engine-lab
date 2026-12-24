#pragma clang fp contract(off)
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/env_flags.hpp"
#include "strix/hip_argmax_core.hpp"
#include "strix/hip_check.hpp"
#include "strix/deepseek41/dspark/hip_ds41_dspark.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_batch_plan.hpp"
#include "strix/deepseek41/dspark/ds41_dspark_shortlist.hpp"
#include "strix/hip_stream_readback.hpp"
#include <iostream>
#include <map>
#include "strix/device/runtime.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "strix/levers.hpp"
#include "../../moe_core/route.hpp"
#include "../../core/hc_core.hpp"
#include "../../ops/norm/norm_presets.hpp"  // shared norm row (wave-chunk order)

#include "strix/hip_ds41_formats.hpp"

#include "../../spec/dspark/device/markov_cand_kernels.hpp"
#include "strix/spec/dspark/markov_cand_gate.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::ds41::dspark {
namespace {

void check(hipError_t status, const char* what) {
    ::strix::hip_check_prefixed("ds41 dspark: ", status, what);
}
namespace mc = ::strix::dspark::markov_cand;
namespace gate = ::strix::spec::dspark::markov_gate;
namespace hc_core = ::strix::core::hc;
using HcForm = hc_core::PackedForm<hc_core::DeclaredArithmetic, hc_core::PackedInput::raw_with_squares, sinkhorn_iterations>;
using HcBlock = hc_core::PackedBlock<HcForm, hidden, sum_chunk>;
static_assert(HcBlock::mixes == mix_count && HcBlock::columns == stream_width);
static_assert(block_size <= mc::kMaxRows && markov_rank == mc::kRank);
hipStream_t as_stream(void* stream) { return static_cast<hipStream_t>(stream); }

__device__ __forceinline__ float f16_device(std::uint16_t bits) { return __half2float(__ushort_as_half(bits)); }
// Wave-order reduction: every lane holds its ascending partial sum; butterfly d = 16..1.
__device__ __forceinline__ float butterfly(float v) {
    for (int d = 16; d != 0; d /= 2) v = v + __shfl_xor(v, d, 32);
    return v;
}
__device__ __forceinline__ float entry_value_device(const std::uint8_t* entry, unsigned i) {
    return decode_e4m3(entry[i]) * scale_value(entry[head_dim + i / 32U]);
}

__global__ __launch_bounds__(256) void main_hidden_kernel(const float* l37, const float* l38, const float* l39, float* out) {
    const unsigned i = blockIdx.x * 256U + threadIdx.x, r = blockIdx.y;
    if (i >= main_width) return;
    const unsigned l = i / hidden, c = i % hidden;
    const float* s = (l == 0U ? l37 : l == 1U ? l38 : l39) + static_cast<std::size_t>(r) * stream_width;
    out[static_cast<std::size_t>(r) * main_width + i] = (((s[c] + s[hidden + c]) + s[2U * hidden + c]) + s[3U * hidden + c]) * 0.25F;
}

// One block per row, one wave per 640-value chunk of the row (width <= 640: one wave): the shared norm row
// (ops/norm, ReductionOrder::wave_chunk_serial at 640, mul+add squares, 1 / declared_sqrt, (x * r) * w) at the
// launch's block size.
using RmsNormTraits = ::strix::ops::norm::ChunkedF32Traits<sum_chunk, ::strix::ops::norm::SquareForm::mul_add,
                                                           ::strix::ops::norm::DeclaredRsqrt>;
__global__ __launch_bounds__(1024) void rms_norm_kernel(const float* x, unsigned width, const float* weight, float* out) {
    __shared__ float partial[32];
    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * width;
    ::strix::ops::norm::rmsnorm_row<RmsNormTraits, 0, false>(partial, x + base, nullptr, nullptr, weight, 0, width, norm_eps,
                                                             out + base, base, ::strix::ops::norm::NoStore{});
}



constexpr unsigned max_keys = window + 8U;
// Decodes the keys of a block attention once (ring positions ascending, then the block rows) into
// FP32 rows of 512 (the exact entry values), shared by every (head, row) block.
__global__ __launch_bounds__(256) void decode_keys_kernel(const std::uint8_t* ring, unsigned ring_keys, unsigned long long oldest,
                                                          const std::uint8_t* block, float* keys) {
    const unsigned j = blockIdx.x;
    const std::uint8_t* k = j < ring_keys ? ring + ((oldest + j) % window) * entry_bytes : block + static_cast<std::size_t>(j - ring_keys) * entry_bytes;
    for (unsigned d = threadIdx.x; d < head_dim; d += 256U) keys[static_cast<std::size_t>(j) * head_dim + d] = entry_value_device(k, d);
}


// One wave per vocabulary entry (markov_dot order).
__global__ __launch_bounds__(256) void add_transition_scores_kernel(const std::uint16_t* embed, const std::uint16_t* head, const std::uint32_t* tokens,
                                                          unsigned step, float* logits, float* markov) {
    const unsigned lane = threadIdx.x % 32U, v = blockIdx.x * 8U + threadIdx.x / 32U;
    const std::uint16_t* e = embed + static_cast<std::size_t>(tokens[step]) * markov_rank;
    if (blockIdx.x == 0U)
        for (unsigned j = threadIdx.x; j < markov_rank; j += 256U) markov[static_cast<std::size_t>(step) * markov_rank + j] = f16_device(e[j]);
    if (v >= vocab) return;
    const std::uint16_t* hv = head + static_cast<std::size_t>(v) * markov_rank;
    float acc = 0.0F;
    for (unsigned k = 0; k < 8U; ++k) acc = acc + f16_device(hv[8U * lane + k]) * f16_device(e[8U * lane + k]);
    acc = butterfly(acc);
    if (lane == 0U) {
        float* l = logits + static_cast<std::size_t>(step) * vocab + v;
        *l = *l + acc;
    }
}
__global__ __launch_bounds__(1024) void argmax_kernel(const float* logits, unsigned step, std::uint32_t* tokens) {
    // Ordering stays the host/device better() shared with the CPU reference (float compare: NaN never
    // wins); the block tree is the shared argmax core (R2-07).
    struct Best { float value; unsigned index; };
    __shared__ Best values[1024];
    const float* l = logits + static_cast<std::size_t>(step) * vocab;
    Best best{-__builtin_huge_valf(), vocab};
    for (unsigned v = threadIdx.x; v < vocab; v += 1024U)
        if (better(l[v], v, best.value, best.index)) best = Best{l[v], v};
    best = strix::argmax::block_reduce<1024>(values, threadIdx.x, best, [](const Best& a, const Best& b) {
        return better(b.value, b.index, a.value, a.index) ? b : a;
    });
    if (threadIdx.x == 0U) tokens[step + 1U] = best.index;
}

// ---- router of the draft rows (reference_router of ds41_moe.hpp): one wave per (expert, row) for
// the scores, then one block per row for the top-k ----
// Score rows keep the 128-expert stride; a pruned stage (count < 128) fills its first `count` scores.
__global__ __launch_bounds__(256) void draft_router_scores_kernel(const float* x, const float* weight, unsigned rows, unsigned count,
                                                                  float* scores) {
    const unsigned lane = threadIdx.x % 32U, item = blockIdx.x * 8U + threadIdx.x / 32U;
    if (item >= count * rows) return;
    const unsigned e = item % count, r = item / count;
    const float* w = weight + static_cast<std::size_t>(e) * hidden;
    const float* xr = x + static_cast<std::size_t>(r) * hidden;
    float acc = 0.0F;
    for (unsigned i = lane; i < hidden; i += 32U) acc = acc + w[i] * xr[i];
    acc = butterfly(acc);
    if (lane == 0U) scores[static_cast<std::size_t>(r) * max_experts + e] = router_score(acc);
}
struct DraftRoutePolicy {
    static constexpr unsigned threads = max_experts, max_top_k = top_k;
    const float* sc;
    float biased;
    std::uint32_t* ids;
    float* weights;
    unsigned count;  // the stage's experts; threads at or above it hold no candidate
    __device__ unsigned get_experts() const { return count; }
    __device__ unsigned get_top_k() const { return max_top_k; }
    __device__ float score(unsigned e) const { return sc[e]; }
    __device__ void seed(unsigned t, unsigned k, const unsigned* chosen, float& value, unsigned& index) const {
        bool taken = false;
        for (unsigned j = 0; j < k; ++j) taken = taken || chosen[j] == t;
        value = biased;
        index = taken || t >= count ? get_experts() : t;
    }
    __device__ void write(unsigned r, unsigned k, unsigned id, float denominator) const {
        ids[r * get_top_k() + k] = id;
        weights[r * get_top_k() + k] = sc[id] / denominator * route_scale;
    }
};

__global__ __launch_bounds__(128) void draft_router_select_kernel(const float* scores, const float* bias, unsigned count, std::uint32_t* ids,
                                                                  float* weights) {
    const unsigned r = blockIdx.x, t = threadIdx.x;
    const float* sc = scores + static_cast<std::size_t>(r) * max_experts;
    const float biased = t < count ? sc[t] + bias[t] : 0.0F;
    strix::moe_core::route_block_topk(DraftRoutePolicy{sc, biased, ids, weights, count}, r, t);
}

// ---- MoE routes built on the device (build_window_routes of ds41_moe.hpp, one thread) ----
// batch::build_lane_routes (ds41_dspark_batch_plan.hpp) at lane base 0: the union is padded to max_slots slots with
// empty entries, so launches need no host sync; the window kernels skip experts without entries.
__global__ void build_routes_kernel(const std::uint32_t* ids, unsigned rows, unsigned k_top, unsigned split, unsigned slot_rows,
                                    unsigned max_slots, std::uint32_t* experts_out,
                                    std::uint32_t* begins, std::uint32_t* rows_out, std::uint32_t* slots, std::uint32_t* order,
                                    std::uint32_t* low_counts) {
    if (threadIdx.x != 0U || rows * k_top > batch::lane_entries || k_top > top_k) return;  // the builder's fixed tables
    batch::build_lane_routes(ids, 0U, rows, k_top, split, slot_rows, 0U, max_slots, experts_out, begins, rows_out, slots, order, low_counts);
}

// The same routes for every lane of a batched pass (one block per lane, one thread): lane l owns rows
// [l * block_size, (l + 1) * block_size) and slots [l * lane_route_slots, (l + 1) * lane_route_slots), every index in
// the pass's rows and slots (ds41_dspark_batch_plan.hpp build_lane_routes).
#include "moe_core/lane_routes_kernel.inc"
#include "moe_core/ep_routes_kernels.inc"

// ---- Q8_0 rows of a wide input: one wave per output, activations read from memory (no LDS
// staging), the declared Q8_0 product per (row, output) ----
template <unsigned R>
__global__ __launch_bounds__(256) void q8_rows_kernel(const std::uint8_t* weights, unsigned long long row_bytes, unsigned width,
                                                      unsigned outputs, const signed char* codes, const float* deltas, unsigned rows,
                                                      float* out) {
    const unsigned lane = threadIdx.x % 32U, o = blockIdx.x * 8U + threadIdx.x / 32U;
    if (o >= outputs) return;
    const unsigned groups = width / 32U;
    const std::uint8_t* row = weights + static_cast<unsigned long long>(o) * row_bytes;
    float acc[R];
#pragma unroll
    for (unsigned r = 0; r < R; ++r) acc[r] = 0.0F;
    for (unsigned g = lane; g < groups; g += 32U) {
        const std::uint8_t* block = row + 34ULL * g;
        std::uint16_t half[17];
        __builtin_memcpy(half, block, 34);
        const float scale = f16_device(half[0]);
        int w[8];
#pragma unroll
        for (unsigned k = 0; k < 8U; ++k) w[k] = static_cast<int>(half[1U + 2U * k] | (static_cast<unsigned>(half[2U + 2U * k]) << 16U));
#pragma unroll
        for (unsigned r = 0; r < R; ++r)
            if (r < rows) {
                const int4* x = reinterpret_cast<const int4*>(codes + static_cast<unsigned long long>(r) * width + 32U * g);
                const int4 x0 = x[0], x1 = x[1];
                int dot = 0;
                dot = STRIX_HIP_SUDOT4(true, w[0], true, x0.x, dot, false);
                dot = STRIX_HIP_SUDOT4(true, w[1], true, x0.y, dot, false);
                dot = STRIX_HIP_SUDOT4(true, w[2], true, x0.z, dot, false);
                dot = STRIX_HIP_SUDOT4(true, w[3], true, x0.w, dot, false);
                dot = STRIX_HIP_SUDOT4(true, w[4], true, x1.x, dot, false);
                dot = STRIX_HIP_SUDOT4(true, w[5], true, x1.y, dot, false);
                dot = STRIX_HIP_SUDOT4(true, w[6], true, x1.z, dot, false);
                dot = STRIX_HIP_SUDOT4(true, w[7], true, x1.w, dot, false);
                acc[r] = acc[r] + static_cast<float>(dot) * (scale * deltas[static_cast<unsigned long long>(r) * groups + g]);
            }
    }
#pragma unroll
    for (unsigned r = 0; r < R; ++r)
        if (r < rows) {
            const float v = butterfly(acc[r]);
            if (lane == 0U) out[static_cast<unsigned long long>(r) * outputs + o] = v;
        }
}

// ---- Markov chain: one pass over the Markov head per step, fused with a partial argmax ----
// The rows of this rank: j < core (logits_core[step][j], id core_base + j) then j - core < extra
// (logits_extra, id extra_ids[extra_base + j - core]). value_j = logit_j + markov_dot(head[id_j], e)
// (ds41_dspark.hpp: lane l takes elements 8l..8l+7, one 16-byte load); per block the best (value, id),
// then a pick kernel (the token, or with two ranks this rank's candidate for the exchange).
struct HeadView {
    const float* logits_core;
    unsigned core;
    unsigned core_base;
    const float* logits_extra;
    unsigned extra;
    unsigned extra_base;
    const std::uint32_t* extra_ids;
    const std::uint16_t* embed;
    const std::uint16_t* head;
    std::uint32_t* tokens;
    float* markov;
    float* best_values;          // [blocks]
    std::uint32_t* best_ids;     // [blocks]
};
constexpr unsigned markov_blocks = 512;
__device__ __forceinline__ float head_logit(const HeadView& v, unsigned step, unsigned j) {
    return j < v.core ? v.logits_core[static_cast<unsigned long long>(step) * v.core + j]
                      : v.logits_extra[static_cast<unsigned long long>(step) * v.extra + (j - v.core)];
}
__device__ __forceinline__ unsigned head_id(const HeadView& v, unsigned j) {
    return j < v.core ? v.core_base + j : v.extra_ids[v.extra_base + (j - v.core)];
}
__device__ __forceinline__ void unpack8(const uint4 q, float (&out)[8]) {
    const unsigned w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (unsigned k = 0; k < 4U; ++k) {
        out[2U * k] = f16_device(static_cast<std::uint16_t>(w[k] & 0xffffU));
        out[2U * k + 1U] = f16_device(static_cast<std::uint16_t>(w[k] >> 16U));
    }
}
__global__ __launch_bounds__(256) void markov_pass_kernel(HeadView v, unsigned step) {
    __shared__ float values[8];
    __shared__ unsigned ids[8];
    const unsigned lane = threadIdx.x % 32U, wave = threadIdx.x / 32U;
    const std::uint16_t* erow = v.embed + static_cast<unsigned long long>(v.tokens[step]) * markov_rank;
    float e[8];
    unpack8(reinterpret_cast<const uint4*>(erow)[lane], e);
    if (blockIdx.x == 0U && wave == 0U)
#pragma unroll
        for (unsigned k = 0; k < 8U; ++k) v.markov[static_cast<unsigned long long>(step) * markov_rank + 8U * lane + k] = e[k];
    float best = -__builtin_huge_valf();
    unsigned best_id = vocab;
    const unsigned size = v.core + v.extra, waves = gridDim.x * 8U;
    for (unsigned j = blockIdx.x * 8U + wave; j < size; j += waves) {
        const unsigned id = head_id(v, j);
        float h[8];
        unpack8(reinterpret_cast<const uint4*>(v.head + static_cast<unsigned long long>(id) * markov_rank)[lane], h);
        float acc = 0.0F;
#pragma unroll
        for (unsigned k = 0; k < 8U; ++k) acc = acc + h[k] * e[k];
        acc = butterfly(acc);
        const float value = head_logit(v, step, j) + acc;
        if (better(value, id, best, best_id)) { best = value; best_id = id; }
    }
    if (lane == 0U) { values[wave] = best; ids[wave] = best_id; }
    __syncthreads();
    if (threadIdx.x == 0U) {
        for (unsigned w = 1; w < 8U; ++w)
            if (better(values[w], ids[w], best, best_id)) { best = values[w]; best_id = ids[w]; }
        v.best_values[blockIdx.x] = best;
        v.best_ids[blockIdx.x] = best_id;
    }
}
__global__ __launch_bounds__(markov_blocks) void markov_pick_kernel(HeadView v, unsigned step, std::uint32_t* candidate) {
    __shared__ float values[markov_blocks];
    __shared__ unsigned ids[markov_blocks];
    const unsigned t = threadIdx.x;
    values[t] = v.best_values[t];
    ids[t] = v.best_ids[t];
    __syncthreads();
    for (unsigned h = markov_blocks / 2U; h != 0U; h /= 2U) {
        if (t < h && better(values[t + h], ids[t + h], values[t], ids[t])) { values[t] = values[t + h]; ids[t] = ids[t + h]; }
        __syncthreads();
    }
    if (t == 0U) {
        if (candidate) { candidate[0] = __float_as_uint(values[0]); candidate[1] = ids[0]; }
        else v.tokens[step + 1U] = ids[0];
    }
}
// Two ranks: the better of the local and the remote candidate (a total order, so both ranks agree).
__global__ void markov_combine_kernel(const std::uint32_t* local, const std::uint32_t* remote, std::uint32_t* tokens, unsigned step) {
    const float a = __uint_as_float(local[0]), b = __uint_as_float(remote[0]);
    tokens[step + 1U] = better(b, remote[1], a, local[1]) ? remote[1] : local[1];
}
// Candidate-form chain (STRIX_DS41_DSPARK_MARKOV=cand): markov[r] = embed[tokens[r]] for the confidence (the full pass
// writes the same values).
__global__ __launch_bounds__(256) void markov_rows_kernel(const std::uint16_t* embed, const std::uint32_t* tokens, float* markov) {
    const unsigned r = blockIdx.x;
    const std::uint16_t* e = embed + static_cast<unsigned long long>(tokens[r]) * markov_rank;
    for (unsigned j = threadIdx.x; j < markov_rank; j += 256U) markov[static_cast<unsigned long long>(r) * markov_rank + j] = f16_device(e[j]);
}
// Gathers Q8_0 head rows of extra vocabulary ids into a packed table (rows first .. first + count).
// The shared block-drafter kernels (rotary, FP8 entries, block attention, embedding, confidence, this gather) with the
// HIP hooks: the key count is a launch argument.
__device__ __forceinline__ float block_draft_xor(float v, int d) { return __shfl_xor(v, d, 32); }
using BlockDraftKeys = unsigned;
__device__ __forceinline__ unsigned block_draft_keys(BlockDraftKeys keys) { return keys; }
#include "../../spec/dspark/device/block_drafter_kernels.inc"

// ---- device memory ----

template <class T>
struct Buffer {
    T* data = nullptr;
    std::size_t count = 0;
    Buffer() = default;
    explicit Buffer(std::size_t n) : count(n) {
        check(hipMalloc(reinterpret_cast<void**>(&data), std::max<std::size_t>(n, 1U) * sizeof(T)), "hipMalloc");
    }
    Buffer(const T* host, std::size_t n) : Buffer(n) {
        check(hipMemcpy(data, host, n * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& o) noexcept : data(o.data), count(o.count) { o.data = nullptr; o.count = 0; }
    Buffer& operator=(Buffer&& o) noexcept {
        std::swap(data, o.data);
        std::swap(count, o.count);
        return *this;
    }
    ~Buffer() {
        if (data) (void)hipFree(data);
    }
    void upload(const T* host, std::size_t n, hipStream_t stream = nullptr) {
        check(hipMemcpyAsync(data, host, n * sizeof(T), hipMemcpyHostToDevice, stream), "upload");
    }
    std::vector<T> download(hipStream_t stream = nullptr, std::size_t n = 0) const {
        std::vector<T> out(n ? n : count);
        check(hipMemcpyAsync(out.data(), data, out.size() * sizeof(T), hipMemcpyDeviceToHost, stream), "download");
        check(hipStreamSynchronize(stream), "download sync");
        return out;
    }
};
template <class T>
Buffer<T> upload_span(std::span<const T> s) { return Buffer<T>(s.data(), s.size()); }

struct DeviceQ8 {
    Buffer<std::uint8_t> bytes;
    std::uint32_t width = 0, outputs = 0;
    std::uint64_t row_bytes = 0;
    const std::uint8_t* borrowed = nullptr;
    std::uint32_t row_first = 0, row_count = 0;
    [[nodiscard]] const std::uint8_t* data() const noexcept { return borrowed ? borrowed : bytes.data; }
    [[nodiscard]] const std::uint8_t* row_ptr(std::uint32_t first, std::uint32_t count) const {
        if (first < row_first || count > row_count || first - row_first > row_count - count)
            throw std::logic_error("DSpark borrowed Q8 matrix row range outside slice");
        return data() + static_cast<std::size_t>(first - row_first) * row_bytes;
    }
    DeviceQ8() = default;
    explicit DeviceQ8(const Q8WeightGrid& m, std::span<const std::uint8_t> shared = {},
                      std::uint32_t first = 0U, std::uint32_t count = 0U)
        : width(m.width), outputs(m.outputs), row_bytes(m.row_bytes()) {
        if (shared.empty()) {
            bytes = upload_span(m.bytes);
            row_first = 0U;
            row_count = m.outputs;
            return;
        }
        const std::uint32_t expected_count = count != 0U ? count : m.outputs;
        if (first > m.outputs || expected_count > m.outputs - first ||
            shared.size() != static_cast<std::size_t>(expected_count) * row_bytes)
            throw std::invalid_argument("DSpark shared Q8 matrix size mismatch");
        borrowed = shared.data();
        row_first = first;
        row_count = expected_count;
    }
};
struct DeviceExperts {
    ExpertTensors host;
    Buffer<std::uint8_t> gate, up, down;
    DeviceExperts() = default;
    explicit DeviceExperts(const ExpertTensors& t) : host(t), gate(upload_span(t.gate)), up(upload_span(t.up)), down(upload_span(t.down)) {}
    DeviceExperts(const ExpertTensors& t, std::uint32_t first, std::uint32_t count) : host(t) {
        if (first == 0U && count == max_experts) {
            gate = upload_span(t.gate);
            up = upload_span(t.up);
            down = upload_span(t.down);
            return;
        }
        const std::size_t g_stride = static_cast<std::size_t>(t.gate_row_bytes()) * t.inter;
        const std::size_t d_stride = static_cast<std::size_t>(t.down_row_bytes()) * t.hidden;
        if (first + count > max_experts || static_cast<std::size_t>(first + count) * g_stride > t.gate.size() ||
            static_cast<std::size_t>(first + count) * g_stride > t.up.size() ||
            static_cast<std::size_t>(first + count) * d_stride > t.down.size())
            throw std::invalid_argument("ds41 dspark: routed expert slice out of bounds");
        gate = upload_span(t.gate.subspan(static_cast<std::size_t>(first) * g_stride, static_cast<std::size_t>(count) * g_stride));
        up = upload_span(t.up.subspan(static_cast<std::size_t>(first) * g_stride, static_cast<std::size_t>(count) * g_stride));
        down = upload_span(t.down.subspan(static_cast<std::size_t>(first) * d_stride, static_cast<std::size_t>(count) * d_stride));
    }
};
struct DeviceStage {
    Buffer<std::uint16_t> hc_attn_fn, hc_ffn_fn;
    Buffer<float> hc_attn_scale, hc_attn_base, hc_ffn_scale, hc_ffn_base, attn_norm, ffn_norm, sinks, q_norm, kv_norm;
    DeviceQ8 q_a, q_b, kv, out_a, out_b;
    Buffer<float> router, bias, bias_image;
    DeviceExperts routed, shared;
    Buffer<std::uint8_t> ring;
    std::uint32_t experts = max_experts;  // routed experts of the stage (stage_experts)
};

// STRIX_DS41_DSPARK_MEMLOG=1: the amdgpu GTT in use (sysfs mem_info_gtt_used of the first GPU) at each stage of the
// drafter's setup, against the bytes it allocates there (DeviceDrafter::footprint's parts). Diagnostics only.
bool memlog_on() {
    static const bool on = strix::envcfg::flag("STRIX_DS41_DSPARK_MEMLOG", false);
    return on;
}
std::uint64_t gtt_used() {
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator("/sys/class/drm", ec)) {
        std::ifstream f(de.path() / "device" / "mem_info_gtt_used");
        std::uint64_t v = 0;
        if (f >> v) return v;
    }
    return 0;
}
void memlog(const char* stage, std::uint64_t& last, std::uint64_t expected) {
    if (!memlog_on()) return;
    (void)hipDeviceSynchronize();
    const auto now = gtt_used();
    std::fprintf(stderr, "dspark memlog: %-34s GTT +%9.1f MiB (allocated here %9.1f MiB)\n", stage, static_cast<double>(static_cast<std::int64_t>(now - last)) / 1048576.0,
                 static_cast<double>(expected) / 1048576.0);
    last = now;
}

// Activation rows that one product launch stages in LDS fit in 64 KB.
std::uint32_t row_chunk(std::uint32_t width) {
    for (std::uint32_t c = 8U; c > 1U; c /= 2U)
        if (static_cast<std::size_t>(c) * width + static_cast<std::size_t>(c) * (width / 32U) * 4U <= 65536U) return c;
    return 1U;
}

} // namespace

// ---- single operations ----

void enqueue_main_hidden(const float* layer37, const float* layer38, const float* layer39, std::uint32_t rows, float* out, void* stream) {
    STRIX_HIP_LAUNCH_GGL(Wave32, main_hidden_kernel, dim3((main_width + 255U) / 256U, rows), dim3(256), 0, as_stream(stream), layer37, layer38, layer39,
                       out);
    check(hipGetLastError(), "main hidden launch");
}
void enqueue_rms_norm(const float* x, std::uint32_t rows, std::uint32_t width, const float* weight, float* out, void* stream) {
    if (rows == 0U || width % 32U != 0U) throw std::invalid_argument("ds41 dspark rms norm geometry");
    if (width > sum_chunk && width % sum_chunk != 0U) throw std::invalid_argument("ds41 dspark rms norm width is not chunked");
    const unsigned waves = width <= sum_chunk ? 1U : width / sum_chunk;
    STRIX_HIP_LAUNCH_GGL(Wave32, rms_norm_kernel, dim3(rows), dim3(32U * waves), 0, as_stream(stream), x, width, weight, out);
    check(hipGetLastError(), "rms norm launch");
}
void enqueue_hc_mixes(const float* streams, std::uint32_t rows, const std::uint16_t* fn, const float* scale, const float* base, float* scratch,
                      float* mixes, void* stream) {
    if (rows == 0U || rows > 256U) throw std::invalid_argument("ds41 dspark hc mixes rows");
    STRIX_HIP_LAUNCH_GGL(Wave32, (hc_core::mix_partial_kernel<HcBlock>), dim3(mix_count + 1U, rows),
                         dim3(32U * (stream_width / sum_chunk)), 0, as_stream(stream), streams, fn, scratch);
    STRIX_HIP_LAUNCH_GGL(Wave32, (hc_core::mix_final_kernel<HcBlock>), dim3(1), dim3(rows), 0, as_stream(stream),
                         scratch, scale, base, rows, mixes, hc_eps, norm_eps);
    check(hipGetLastError(), "hc mixes launch");
}
void enqueue_hc_pre(const float* streams, std::uint32_t rows, const float* coefficients, std::uint32_t stride, float* out, void* stream) {
    STRIX_HIP_LAUNCH_GGL(Wave32, (hc_core::collapse_kernel<HcBlock>), dim3((hidden + 255U) / 256U, rows), dim3(256), 0,
                         as_stream(stream), streams, coefficients, stride, out);
    check(hipGetLastError(), "hc pre launch");
}
void enqueue_hc_post(const float* x, const float* residual, std::uint32_t rows, const float* mixes, float* out, void* stream) {
    STRIX_HIP_LAUNCH_GGL(Wave32, (hc_core::expand_kernel<HcBlock>), dim3((hidden + 255U) / 256U, rows), dim3(256), 0,
                         as_stream(stream), x, residual, mixes, out);
    check(hipGetLastError(), "hc post launch");
}
void enqueue_rope(float* x, std::uint32_t rows, std::uint32_t row_width, std::uint32_t head_width, const float* table, bool inverse,
                  void* stream) {
    if (rows == 0U || head_width < rope_dim || row_width % head_width != 0U) throw std::invalid_argument("ds41 dspark rope geometry");
    STRIX_HIP_LAUNCH_GGL(Wave32, rope_kernel, dim3(rows), dim3(256), 0, as_stream(stream), x, row_width, head_width, table, inverse);
    check(hipGetLastError(), "rope launch");
}
void enqueue_fp8_entries(const float* x, std::uint32_t rows, std::uint8_t* entries, std::uint32_t capacity, std::uint64_t first,
                         void* stream) {
    STRIX_HIP_LAUNCH_GGL(Wave32, fp8_entries_kernel, dim3(head_dim / 32U, rows), dim3(32), 0, as_stream(stream), x, entries, capacity,
                       static_cast<unsigned long long>(first));
    check(hipGetLastError(), "fp8 entries launch");
}
void enqueue_block_attention(const float* q, std::uint32_t rows, const std::uint8_t* ring, std::uint32_t ring_keys, std::uint64_t oldest,
                             const std::uint8_t* block, const float* sinks, float* key_scratch, float* out, void* stream) {
    if (rows == 0U || rows > 8U || ring_keys > window || !key_scratch) throw std::invalid_argument("ds41 dspark block attention geometry");
    const unsigned keys = ring_keys + rows;
    STRIX_HIP_LAUNCH_GGL(Wave32, decode_keys_kernel, dim3(keys), dim3(256), 0, as_stream(stream), ring, ring_keys, static_cast<unsigned long long>(oldest),
                       block, key_scratch);
    STRIX_HIP_LAUNCH_GGL(Wave32, block_attention_kernel, dim3(heads, rows), dim3(256), 0, as_stream(stream), q, key_scratch, keys, sinks, out);
    check(hipGetLastError(), "block attention launch");
}
void enqueue_embed_block(const std::uint16_t* token_embd, const std::uint32_t* tokens, std::uint32_t rows, float* streams, void* stream) {
    STRIX_HIP_LAUNCH_GGL(Wave32, embed_block_kernel, dim3((hidden + 255U) / 256U, rows), dim3(256), 0, as_stream(stream), token_embd, tokens, streams);
    check(hipGetLastError(), "embed launch");
}
void enqueue_apply_transition_bias(const std::uint16_t* embed, const std::uint16_t* head, std::uint32_t* tokens, std::uint32_t step, float* logits,
                         float* markov, void* stream) {
    STRIX_HIP_LAUNCH_GGL(Wave32, add_transition_scores_kernel, dim3((vocab + 7U) / 8U), dim3(256), 0, as_stream(stream), embed, head, tokens, step, logits, markov);
    STRIX_HIP_LAUNCH_GGL(Wave32, argmax_kernel, dim3(1), dim3(1024), 0, as_stream(stream), logits, step, tokens);
    check(hipGetLastError(), "markov step launch");
}
void enqueue_confidence(const float* weight, const float* x, const float* markov, std::uint32_t rows, float* out, void* stream) {
    STRIX_HIP_LAUNCH_GGL(Wave32, confidence_kernel, dim3(rows), dim3(32), 0, as_stream(stream), weight, x, markov, out);
    check(hipGetLastError(), "confidence launch");
}

// ---- resident drafter ----

struct DeviceDrafter::Impl {
    static constexpr std::uint32_t max_rows = 128; // rows of one main_rows/append call
    std::uint64_t gtt_mark = memlog_on() ? gtt_used() : 0U;  // STRIX_DS41_DSPARK_MEMLOG: the GTT before any member
    hipStream_t stream{};
    DeviceQ8 main_proj, output;
    Buffer<float> main_norm, final_norm, confidence;
    Buffer<std::uint16_t> transition_token_embedding, markov_head, owned_embedding;
    const std::uint16_t* token_embd;
    std::uint32_t shard_first = 0U, shard_count = max_experts;
    Buffer<float> ep_local, ep_remote;
    DeviceStage stage[stages];
    std::uint64_t next = 0;
    std::uint64_t start = 0;  // the first position with an appended row (skip_to); attention never reads before it
    // Scratch.
    Buffer<float> x_main{static_cast<std::size_t>(max_rows) * main_width};
    Buffer<float> proj{static_cast<std::size_t>(max_rows) * hidden}, main_x{static_cast<std::size_t>(max_rows) * hidden};
    Buffer<std::int8_t> codes{static_cast<std::size_t>(max_rows) * main_width};
    Buffer<float> deltas{static_cast<std::size_t>(max_rows) * main_width / 32U};
    Buffer<std::int32_t> sums{static_cast<std::size_t>(max_rows) * main_width / 32U};
    Buffer<float> kv{static_cast<std::size_t>(max_rows) * head_dim}, kv_normed{static_cast<std::size_t>(max_rows) * head_dim};
    Buffer<float> rope_table{static_cast<std::size_t>(max_rows) * rope_dim};
    Buffer<std::uint32_t> zero{1};
    // Draft step buffers (5 rows).
    Buffer<std::uint32_t> tokens{block_size + 1U};
    Buffer<float> streams{static_cast<std::size_t>(block_size) * stream_width}, streams2{static_cast<std::size_t>(block_size) * stream_width};
    Buffer<float> attn_mix{block_size * mix_count}, ffn_mix{block_size * mix_count}, pre_mix{block_size * mix_count},
        identity{block_size * mix_count};
    Buffer<float> mix_scratch{block_size * (mix_count + 1U)};
    Buffer<float> x{static_cast<std::size_t>(block_size) * hidden}, xn{static_cast<std::size_t>(block_size) * hidden};
    Buffer<float> qa{static_cast<std::size_t>(block_size) * q_rank}, qan{static_cast<std::size_t>(block_size) * q_rank};
    Buffer<float> q{static_cast<std::size_t>(block_size) * q_width}, o{static_cast<std::size_t>(block_size) * q_width};
    Buffer<float> low{static_cast<std::size_t>(block_size) * o_width}, y{static_cast<std::size_t>(block_size) * hidden};
    Buffer<std::uint8_t> block_entries{static_cast<std::size_t>(block_size) * entry_bytes};
    Buffer<float> key_scratch{static_cast<std::size_t>(max_keys) * head_dim};
    Buffer<std::uint32_t> wo_experts, wo_begins, wo_entries;
    // MoE.
    Buffer<float> scores{static_cast<std::size_t>(block_size) * max_experts}, route_weights{block_size * top_k};
    Buffer<std::uint32_t> ids{block_size * top_k};
    Buffer<std::int8_t> act_codes{static_cast<std::size_t>(block_size) * top_k * inter};
    Buffer<float> act_deltas{static_cast<std::size_t>(block_size) * top_k * inter / 32U};
    Buffer<std::int32_t> act_sums{static_cast<std::size_t>(block_size) * top_k * inter / 32U};
    Buffer<std::int8_t> shared_codes{static_cast<std::size_t>(block_size) * inter};
    Buffer<float> shared_deltas{static_cast<std::size_t>(block_size) * inter / 32U};
    Buffer<std::int32_t> shared_sums{static_cast<std::size_t>(block_size) * inter / 32U};
    Buffer<float> raw{static_cast<std::size_t>(block_size) * top_k * hidden}, shared_out{static_cast<std::size_t>(block_size) * hidden};
    Buffer<std::uint32_t> shared_experts, shared_begins, shared_rows;
    // Device routes: slots of at most 4 entries (the MaxRows 4 window kernels); 5 rows x top-3 need at
    // most 15 + 3 slots.
    static constexpr std::uint32_t route_slot_rows = 4, route_slots = block_size * top_k + 3U;
    Buffer<std::uint32_t> r_experts{route_slots}, r_begins{route_slots + 1U}, r_rows{block_size * top_k},
        r_slots{block_size * top_k}, r_order{block_size * top_k}, r_low{block_size};
    // Head and draft vocabulary (extra_ids / extra_rows / logits_extra allocated lazily on first extra token).
    std::uint32_t extra_capacity = 0;
    std::uint32_t core = vocab;
    std::vector<std::uint32_t> extra_host;
    std::vector<std::uint8_t> member = std::vector<std::uint8_t>(vocab, 0U); // extra ids
    Buffer<std::uint32_t> extra_ids;
    Buffer<std::uint8_t> extra_rows;
    Buffer<float> logits{static_cast<std::size_t>(block_size) * vocab}, logits_extra;
    // Two ranks: this rank evaluates its half of the vocabulary rows and exchanges its candidate.
    std::uint32_t rank = 0, world = 1;
    RankExchange exchange;
    Buffer<std::uint32_t> candidate{2}, remote_candidate{2};
    Buffer<float> markov{static_cast<std::size_t>(block_size) * markov_rank};
    Buffer<float> best_values{markov_blocks};
    Buffer<std::uint32_t> best_ids{markov_blocks};
    Buffer<float> confidence_out{block_size};
    struct DraftReply {
        std::array<std::uint32_t, block_size + 1U> tokens;
        std::array<float, block_size> confidence;
    };
    std::optional<device::HipStreamReadback<DraftReply>> draft_reply;
    Buffer<DraftReply> batch_reply;
    Buffer<std::uint32_t> batch_tokens;
    Buffer<float> batch_rope;
    // Candidate-form Markov chain (STRIX_DS41_DSPARK_MARKOV=cand; kernels in dspark_common/markov_cand_kernels.hpp). The
    // domain (core ids, then extras) splits in two halves by position as in local_rows(); every chain step of row k scores
    // each half's top-C of row k's head logits (value desc, position asc) and H, the |H| domain ids of largest Markov-head
    // row sum of squares, with the full pass's per-candidate arithmetic. One rank selects both halves; two ranks select
    // their own half and exchange the payload once per draft. Both see the same candidates and `better` is a total order,
    // so the tokens do not depend on the rank count. The full pass's token is kept whenever it is a candidate.
    DeviceDrafter::MarkovConfig mcfg = DeviceDrafter::markov_config();
    struct CandState {
        std::vector<std::uint32_t> order;            // every id by row sum of squares desc, id asc (first use)
        std::uint64_t key = 0;                       // the domain H was derived for (0: none yet)
        std::vector<std::uint32_t> hid[2], hpos[2];  // H per half: ids, positions within the half
        std::uint32_t hmax = 0;
        Buffer<std::uint32_t> d_hid[2], d_hpos[2];
        Buffer<unsigned char> pay[2], ws;  // pay[0]: the payload of this rank's half (one rank: half 0), pay[1]: the other half's
        Buffer<mc::Cand> cand;
        std::array<std::uint32_t, 2U * block_size> counts{};  // both payloads' row counts (the fallback decision)
    } cs;
    // STRIX_DS41_DSPARK_MARKOV_DEVICE_GATE (markov_cand_gate.hpp Form::device; default 1, 0 = host form; read at construction): with one
    // rank the candidate chain decides its admission on the device and the counts ride the draft's reply in pinned host
    // words (2 x block_size per draft or lane); a refused chain (a nonfinite head logit) is redone with the full chain
    // after that reply. The drafts equal the host form's bit for bit; no device memory is added.
    bool gate_requested = gate::parse_switch(::strix::levers::raw("STRIX_DS41_DSPARK_MARKOV_DEVICE_GATE"),
                                             "STRIX_DS41_DSPARK_MARKOV_DEVICE_GATE", true);
    struct PinnedCounts {
        std::uint32_t* words = nullptr;
        std::size_t slots = 0;  // 2 x block_size words each
        PinnedCounts() = default;
        PinnedCounts(const PinnedCounts&) = delete;
        PinnedCounts& operator=(const PinnedCounts&) = delete;
        ~PinnedCounts() {
            if (words) (void)hipHostFree(words);
        }
        // Callers grow it only between draft calls (every earlier copy into it is complete).
        void reserve(std::size_t n) {
            if (n <= slots) return;
            if (words) check(hipHostFree(words), "markov gate counts free");
            words = nullptr;
            slots = 0;
            check(hipHostMalloc(reinterpret_cast<void**>(&words), n * 2U * block_size * sizeof(std::uint32_t), hipHostMallocDefault),
                  "markov gate counts");
            slots = n;
        }
        [[nodiscard]] std::uint32_t* slot(std::size_t i) const { return words + i * 2U * block_size; }
        [[nodiscard]] bool admitted(std::size_t i, std::uint32_t chained, std::uint32_t C) const {
            return gate::admitted(slot(i), slot(i) + block_size, chained, C);
        }
    } gate_counts;
    DeviceDrafter::MarkovGateStats gstats;
    // STRIX_DS41_DSPARK_SHORTLIST (ds41_dspark_shortlist.hpp; default 0 = the full head, 1 = opt-in shortlist; read at construction): the shortlist domain of a
    // full-vocabulary install (sl engaged) and the full head of the draft it decides so (FullHead).
    shortlist::Settings sl_settings = shortlist::settings(::strix::levers::raw("STRIX_DS41_DSPARK_SHORTLIST"),
                                                          ::strix::levers::raw("STRIX_DS41_DSPARK_SHORTLIST_ROWS"),
                                                          ::strix::levers::raw("STRIX_DS41_DSPARK_SHORTLIST_SLOTS"));
    std::optional<::strix::spec::dspark::shortlist_domain::Domain> sl;
    const char* sl_reason = "off";
    std::vector<::strix::spec::dspark::shortlist_domain::Edit> sl_edits;
    // Two ranks with replicated histories (Options::replicated_history) and an explicit STRIX_DS41_DSPARK_SHORTLIST=1:
    // the split head keeps the dynamic domain, halved by position as local_rows() halves any domain. set_rank first
    // exchanges both ranks' admission words (shortlist::split_admission_word; unequal words throw on both ranks), so the
    // per-draft exchanges below run on both ranks or on neither. Every draft then exchanges an 8-byte digest of its lanes'
    // contexts, anchors, depths, decisions and domains; both ranks compare and throw on a mismatch (each sees the other's
    // digest, so neither goes on to an exchange the other would not make).
    bool replicated_history = false;
    [[nodiscard]] bool split_shortlist() const noexcept {
        return world == 2U && shortlist::split_admitted(sl_settings, replicated_history);
    }
    static void sl_mix(std::uint64_t& key, std::uint64_t v) noexcept { key = (key ^ v) * 1099511628211ULL; }
    // One lane of a draft's digest: the selected context's domain, the draft depth and the decision taken for it.
    void sl_digest_lane(std::uint64_t& key, std::uint32_t sequence, std::uint32_t token, std::uint32_t depth,
                        bool full) const noexcept {
        sl_mix(key, sequence);
        sl_mix(key, token);
        sl_mix(key, depth);
        sl_mix(key, sl.has_value() ? 1U : 0U);
        sl_mix(key, full ? 1U : 0U);
        sl_mix(key, core);
        sl_mix(key, extra_host.size());
        for (const auto id : extra_host) sl_mix(key, id);
    }
    static constexpr std::uint64_t sl_digest_seed = 14695981039346656037ULL;
    std::array<std::uint32_t, 2> sl_agree_host{};
    Buffer<std::uint32_t> sl_agree, sl_agree_peer;  // allocated at the first split-shortlist draft
    void sl_agree_check(std::uint64_t key) {
        if (sl_agree.count == 0U) {
            sl_agree = Buffer<std::uint32_t>(2U);
            sl_agree_peer = Buffer<std::uint32_t>(2U);
        }
        sl_agree_host = {static_cast<std::uint32_t>(key), static_cast<std::uint32_t>(key >> 32U)};
        sl_agree.upload(sl_agree_host.data(), 2U, stream);
        exchange(stream, sl_agree.data, sl_agree_peer.data, 2U * sizeof(std::uint32_t));
        const auto peer = sl_agree_peer.download(stream);
        if (peer[0] != sl_agree_host[0] || peer[1] != sl_agree_host[1])
            throw std::runtime_error("ds41 dspark shortlist-split: the ranks' draft domains or decisions differ "
                                     "(histories are not replicated; STRIX_DS41_DSPARK_SHORTLIST=0 restores the full head)");
    }
    // A draft whose shortlist decision is the full head: the whole vocabulary is the domain while it runs (the packed
    // extras stay resident and return with the scope; the candidate chain re-derives H for each domain).
    struct FullHead {
        Impl& m;
        std::uint32_t saved_core;
        std::vector<std::uint32_t> saved_extras;
        explicit FullHead(Impl& impl) : m(impl), saved_core(impl.core) {
            saved_extras.swap(m.extra_host);
            m.core = vocab;
        }
        ~FullHead() {
            m.core = saved_core;
            m.extra_host.swap(saved_extras);
        }
        FullHead(const FullHead&) = delete;
        FullHead& operator=(const FullHead&) = delete;
    };
    // Domain edits of the shortlist: appends (index == the extra count, in order) through push_extra, rewrites of
    // existing extras in place (one id and one gathered head row each).
    void apply_edits(std::span<const ::strix::spec::dspark::shortlist_domain::Edit> edits) {
        std::vector<std::uint32_t> appends;
        std::vector<::strix::spec::dspark::shortlist_domain::Edit> rewrites;
        const auto have = static_cast<std::uint32_t>(extra_host.size());
        for (const auto& e : edits) {
            if (e.index < have) rewrites.push_back(e);
            else if (e.index == have + appends.size()) appends.push_back(e.id);
            else throw std::logic_error("ds41 dspark shortlist: edits out of order");
        }
        if (!rewrites.empty()) {
            if (output.row_first != 0U || output.row_count != vocab)
                throw std::logic_error("DSpark extra vocabulary rows require full output.weight");
            if (group_open) {  // leased ids, no wait: copies and gathers are ordered on the stream until settle_group()
                auto& leased = leased_ids.emplace_back();
                leased.reserve(rewrites.size());
                for (const auto& e : rewrites) {
                    member[extra_host[e.index]] = 0U;
                    extra_host[e.index] = e.id;
                    member[e.id] = 1U;
                    leased.push_back(e.id);
                }
                for (std::size_t i = 0; i < rewrites.size(); ++i) {
                    check(hipMemcpyAsync(extra_ids.data + rewrites[i].index, leased.data() + i, 4U, hipMemcpyHostToDevice, stream),
                          "shortlist extra id");
                    STRIX_HIP_LAUNCH_GGL(Wave32, gather_rows_kernel, dim3(8, 1), dim3(256), 0, stream, output.data(),
                                         static_cast<unsigned long long>(output.row_bytes), extra_ids.data, rewrites[i].index, extra_rows.data);
                }
                check(hipGetLastError(), "shortlist gather launch");
            } else {
                extra_ids_host_stage.clear();
                for (const auto& e : rewrites) {
                    member[extra_host[e.index]] = 0U;
                    extra_host[e.index] = e.id;
                    member[e.id] = 1U;
                    extra_ids_host_stage.push_back(e.id);
                }
                for (std::size_t i = 0; i < rewrites.size(); ++i) {
                    check(hipMemcpyAsync(extra_ids.data + rewrites[i].index, extra_ids_host_stage.data() + i, 4U, hipMemcpyHostToDevice, stream),
                          "shortlist extra id");
                    STRIX_HIP_LAUNCH_GGL(Wave32, gather_rows_kernel, dim3(8, 1), dim3(256), 0, stream, output.data(),
                                         static_cast<unsigned long long>(output.row_bytes), extra_ids.data, rewrites[i].index, extra_rows.data);
                }
                check(hipGetLastError(), "shortlist gather launch");
                check(hipStreamSynchronize(stream), "shortlist extra rows");
            }
        }
        push_extra(appends);
    }
    // The form of one chain call now (the world can change between calls: a cooperative draft splits the head).
    [[nodiscard]] bool device_gate() {
        const auto r = gate::resolve(gate_requested, mcfg.cand, world);
        gstats.form = gate::name(r.form);
        gstats.reason = r.reason;
        return r.form == gate::Form::device;
    }
    // Sequence contexts (set_sequences): what one request's drafting owns -- the stage rings, the position and the
    // draft vocabulary. The active context lives in the fields above; the others are parked here (parked[active]
    // holds nothing while it is active). Selecting swaps buffers, nothing is copied.
    struct Context {
        Buffer<std::uint8_t> ring[stages];
        std::uint64_t next = 0, start = 0;
        std::uint32_t core = vocab, extra_capacity = 0;
        std::vector<std::uint32_t> extra_host;
        std::vector<std::uint8_t> member;
        Buffer<std::uint32_t> extra_ids;
        Buffer<std::uint8_t> extra_rows;
        Buffer<float> logits_extra;
        std::optional<::strix::spec::dspark::shortlist_domain::Domain> sl;
        const char* sl_reason = "off";
    };
    std::vector<Context> parked;
    std::uint32_t active = 0;
    // Chained windows (set_chain_capture): a capturing block-1 draft writes each stage's kv entries straight into
    // chain_block (stage si at [si][block_size][entry_bytes]; its attention reads them there, so the capture costs no
    // copy). The per-stage scratch rings (the committed ring plus block 1's entries at positions chain_at .. chain_at + 4
    // of context chain_seq) are built from them only when a tail block 2 is drafted (chain_build_rings), so a window
    // without a second block pays nothing; the committed rings do not change in between (append, reset, import and
    // skip_to move next or clear chain_valid). Valid until the next reset / import / skip_to / capture.
    bool chain_capture = false, chain_valid = false, chain_built = false;
    std::uint64_t chain_at = 0;
    std::uint32_t chain_seq = 0;
    Buffer<std::uint8_t> chain_ring[stages];
    Buffer<std::uint8_t> chain_block;
    [[nodiscard]] std::uint8_t* chain_entries(std::uint32_t si) {
        constexpr std::size_t block_bytes = std::size_t{stages} * block_size * entry_bytes;
        if (chain_block.count != block_bytes) chain_block = Buffer<std::uint8_t>(block_bytes);
        return chain_block.data + std::size_t{si} * block_size * entry_bytes;
    }
    void chain_build_rings() {
        if (chain_built) return;
        constexpr std::size_t ring_bytes = std::size_t{window} * entry_bytes;
        const auto slot = static_cast<std::uint32_t>(chain_at % window);
        const std::uint32_t run = std::min(block_size, window - slot);
        for (std::uint32_t si = 0; si < stages; ++si) {
            if (chain_ring[si].count != ring_bytes) chain_ring[si] = Buffer<std::uint8_t>(ring_bytes);
            const std::uint8_t* entries = chain_entries(si);
            check(hipMemcpyAsync(chain_ring[si].data, stage[si].ring.data, ring_bytes, hipMemcpyDeviceToDevice, stream), "chain ring copy");
            // block 1's entries at slots chain_at % 128 .., in at most two contiguous runs
            check(hipMemcpyAsync(chain_ring[si].data + std::size_t{slot} * entry_bytes, entries, std::size_t{run} * entry_bytes,
                                 hipMemcpyDeviceToDevice, stream), "chain tail copy");
            if (run < block_size)
                check(hipMemcpyAsync(chain_ring[si].data, entries + std::size_t{run} * entry_bytes, std::size_t{block_size - run} * entry_bytes,
                                     hipMemcpyDeviceToDevice, stream), "chain tail copy");
        }
        chain_built = true;
    }
    void swap_context(Context& other) {
        for (std::uint32_t si = 0; si < stages; ++si) std::swap(stage[si].ring, other.ring[si]);
        std::swap(next, other.next);
        std::swap(start, other.start);
        std::swap(core, other.core);
        std::swap(extra_capacity, other.extra_capacity);
        std::swap(extra_host, other.extra_host);
        std::swap(member, other.member);
        std::swap(extra_ids, other.extra_ids);
        std::swap(extra_rows, other.extra_rows);
        std::swap(logits_extra, other.logits_extra);
        std::swap(sl, other.sl);
        std::swap(sl_reason, other.sl_reason);
    }
    // A fresh context: empty rings, position 0, the full vocabulary (as a new DeviceDrafter).
    Context fresh_context() {
        Context ctx;
        for (auto& r : ctx.ring) {
            r = Buffer<std::uint8_t>(static_cast<std::size_t>(window) * entry_bytes);
            check(hipMemsetAsync(r.data, 0, r.count, stream), "clear ring");
        }
        ctx.extra_capacity = 0;
        ctx.member.assign(vocab, 0U);
        return ctx;
    }

    Impl(const Weights& w, DeviceDrafter::Options opts)
        : main_proj(w.main_proj), output(w.output, opts.shared_output, opts.shared_output_first, opts.shared_output_count), main_norm(upload_span(w.main_norm)), final_norm(upload_span(w.final_norm)),
          confidence(upload_span(w.confidence)), transition_token_embedding(upload_span(w.transition_token_embedding.bits)), markov_head(upload_span(w.markov_head.bits)),
          owned_embedding(w.token_embd.bits.empty() ? Buffer<std::uint16_t>{} : upload_span(w.token_embd.bits)),
          token_embd(w.token_embd.bits.empty() ? opts.shared_token_embd : owned_embedding.data),
          shard_first(opts.expert_first), shard_count(opts.expert_count) {
        if (!token_embd) throw std::invalid_argument("DSpark missing target embedding");
        if (shard_count == 0U || shard_count > max_experts || shard_first > max_experts - shard_count)
            throw std::invalid_argument("ds41 dspark: invalid routed expert slice");
        if (shard_count < max_experts) {
            if (shard_count * 2U != max_experts || (shard_first != 0U && shard_first != max_experts / 2U))
                throw std::invalid_argument("ds41 dspark: sharded routed experts must split 128 experts in half");
            ep_local = Buffer<float>(static_cast<std::size_t>(block_size) * hidden);
            ep_remote = Buffer<float>(static_cast<std::size_t>(block_size) * hidden);
        }
        if (memlog_on()) {
            const auto f = footprint(w, 1U, opts);
            std::uint64_t stage_bytes = 0;
            for (const auto& h : w.stage)
                stage_bytes += (h.hc_attn_fn.bits.size() + h.hc_ffn_fn.bits.size()) * 2U + h.q_a.bytes.size() + h.q_b.bytes.size() + h.kv.bytes.size() +
                               h.out_a.bytes.size() + h.out_b.bytes.size() +
                               (h.routed.gate.size() + h.routed.up.size() + h.routed.down.size()) * shard_count / max_experts +
                               h.shared.gate.size() + h.shared.up.size() + h.shared.down.size() +
                               (h.hc_attn_scale.size() + h.hc_attn_base.size() + h.hc_ffn_scale.size() + h.hc_ffn_base.size() + h.attn_norm.size() +
                                h.ffn_norm.size() + h.sinks.size() + h.q_norm.size() + h.kv_norm.size() + h.router.size() + h.bias.size() + h.bias_image.size()) * 4U;
            memlog_stages_expected = stage_bytes;
            memlog("members (head weights + scratch)", gtt_mark, f.weights - stage_bytes + f.scratch);
        }
        replicated_history = opts.replicated_history;
        check(hipStreamCreate(&stream), "stream");
        for (std::uint32_t s = 0; s < stages; ++s) {
            const auto& h = w.stage[s];
            auto& d = stage[s];
            d.hc_attn_fn = upload_span(h.hc_attn_fn.bits); d.hc_ffn_fn = upload_span(h.hc_ffn_fn.bits);
            d.hc_attn_scale = upload_span(h.hc_attn_scale); d.hc_attn_base = upload_span(h.hc_attn_base);
            d.hc_ffn_scale = upload_span(h.hc_ffn_scale); d.hc_ffn_base = upload_span(h.hc_ffn_base);
            d.attn_norm = upload_span(h.attn_norm); d.ffn_norm = upload_span(h.ffn_norm); d.sinks = upload_span(h.sinks);
            d.q_norm = upload_span(h.q_norm); d.kv_norm = upload_span(h.kv_norm);
            d.q_a = DeviceQ8(h.q_a); d.q_b = DeviceQ8(h.q_b); d.kv = DeviceQ8(h.kv); d.out_a = DeviceQ8(h.out_a); d.out_b = DeviceQ8(h.out_b);
            d.router = upload_span(h.router); d.bias = upload_span(h.bias); d.bias_image = upload_span(h.bias_image);
            d.experts = stage_experts(h);
            d.routed = DeviceExperts(h.routed, shard_first, shard_count); d.shared = DeviceExperts(h.shared);
            d.ring = Buffer<std::uint8_t>(static_cast<std::size_t>(window) * entry_bytes);
            check(hipMemsetAsync(d.ring.data, 0, d.ring.count, stream), "clear ring");
        }
        memlog("stages (weights + rings)", gtt_mark, memlog_stages_expected + std::uint64_t{stages} * window * entry_bytes);
        const std::uint32_t z = 0;
        zero.upload(&z, 1, stream);
        std::vector<float> ident(block_size * mix_count, 0.0F);
        for (std::uint32_t r = 0; r < block_size; ++r) ident[r * mix_count] = 1.0F;
        identity.upload(ident.data(), ident.size(), stream);
        // Grouped output projection: expert g = rows g * 1024.. of out_a, entries (r, g) in ascending row.
        std::vector<std::uint32_t> ex, begins, entries;
        begins.push_back(0);
        for (std::uint32_t g = 0; g < o_groups; ++g) {
            ex.push_back(g);
            for (std::uint32_t r = 0; r < block_size; ++r) entries.push_back(r * o_groups + g);
            begins.push_back(static_cast<std::uint32_t>(entries.size()));
        }
        wo_experts = Buffer<std::uint32_t>(ex.data(), ex.size());
        wo_begins = Buffer<std::uint32_t>(begins.data(), begins.size());
        wo_entries = Buffer<std::uint32_t>(entries.data(), entries.size());
        // Shared expert: every row on expert 0.
        std::vector<std::uint32_t> sb{0U, block_size}, rows_list;
        for (std::uint32_t r = 0; r < block_size; ++r) rows_list.push_back(r);
        shared_experts = Buffer<std::uint32_t>(&z, 1);
        shared_begins = Buffer<std::uint32_t>(sb.data(), sb.size());
        shared_rows = Buffer<std::uint32_t>(rows_list.data(), rows_list.size());
        const auto flag = [](const char* name) {
            const char* v = ::strix::envcfg::lookup_unrecorded(name);
            return !(v && v[0] == '0');
        };
        if (const char* v = ::strix::levers::raw("STRIX_DS41_DSPARK_WIDE_ROWS")) wide_rows = static_cast<unsigned>(v[0] - '0');
        gpu_routes = flag("STRIX_DS41_DSPARK_GPU_ROUTES");
        if (mcfg.cand) cand_init();
        check(hipDeviceSynchronize(), "upload");
        if (device::hip_pinned_replies_enabled()) {
            draft_reply.emplace();
            ::strix::session::record_pinned_reply(*draft_reply, std::cerr);
        }
        memlog("route tables + extra rows", gtt_mark, 0U);
    }
    std::uint64_t memlog_stages_expected = 0;
    // Geometry belongs to this binding. StepGraph owns capture, eager fallback and
    // route accounting. Keep context rings and variable shortlist buffers outside.
    bool graphs = ::strix::envcfg::flag("STRIX_DS41_DSPARK_GRAPHS", false, EnvFlagMatch::exact);
    [[nodiscard]] bool graph_enabled() const noexcept { return graphs && gpu_routes; }
    enum class Part : unsigned { query, output, head, chain };
    using Shape = std::array<unsigned, 6>;
    std::map<Shape, device::native::StepGraph> programs;

    template <class Work>
    void submit(Part part, unsigned rows, unsigned lanes, unsigned slot, unsigned a, unsigned b, Work work) {
        if (graph_enabled() && !(sl && (part == Part::chain || part == Part::head))) {
            const Shape key{static_cast<unsigned>(part), rows, lanes, slot, a, b};
            // Bound retained executables even with changing shortlist domains.
            if (programs.size() < 128U || programs.contains(key)) {
                const exec::GraphRouteScope route(lanes ? exec::GraphRoute::draft_lanes : exec::GraphRoute::draft);
                if (programs[key].try_launch_resident(stream, rows, work, rows)) return;
            }
        }
        work();
    }

    // Both MoE paths stop at the local reduction for EP2. Replay must still
    // exchange fresh partials once per stage, including on eager fallback.
    template <class Scratch, class Work>
    void submit_output(Scratch& buf, unsigned rows, unsigned lanes, unsigned stage_index, unsigned request, Work local) {
        const bool ep = shard_count < max_experts;
        if (ep && (world != 2U || !exchange))
            throw std::logic_error("ds41 dspark: EP2 routed experts require world=2 rank exchange");
        const auto finish = [&] {
            enqueue_hc_post(buf.y.data, buf.streams2.data, rows, buf.ffn_mix.data, buf.streams.data, stream);
            if (!graph_enabled())
                check(hipMemcpyAsync(buf.pre_mix.data, buf.ffn_mix.data, std::size_t{rows} * mix_count * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream), "pre mix");
        };
        submit(Part::output, rows, lanes, stage_index, request, 0U, [&] {
            local();
            if (!ep) finish();
        });
        if (!ep) return;
        exchange(stream, buf.ep_local.data, buf.ep_remote.data, std::size_t{rows} * hidden * sizeof(float));
        STRIX_HIP_LAUNCH_GGL(Wave32, ep_combine_kernel, dim3((hidden + 255U) / 256U, rows), dim3(256), 0, stream,
                           buf.shared_out.data, buf.ep_local.data, buf.ep_remote.data, shard_first == 0U, hidden, buf.y.data);
        check(hipGetLastError(), "ep combine launch");
        finish();
    }

    ~Impl() {
        const bool fenced = std::any_of(rope_ring.begin(), rope_ring.end(), [](const RopeSlot& r) { return r.armed; }) ||
                            std::any_of(append_fences.begin(), append_fences.end(), [](const AppendFence& f) { return f.armed; });
        if (group_open || !programs.empty() || fenced) (void)hipStreamSynchronize(stream);
        programs.clear();
        if (group_event) (void)hipEventDestroy(group_event);
        for (auto& r : rope_ring)
            if (r.done) (void)hipEventDestroy(r.done);
        for (auto& f : append_fences) {
            if (f.producer) (void)hipEventDestroy(f.producer);
            if (f.done) (void)hipEventDestroy(f.done);
        }
        (void)hipStreamDestroy(stream);
    }

    // The two Q8_0 row launchers of the single and the batched draft: wide-row launches of at most R rows (activations
    // read from memory), and one LDS-staged product launch of rows [r0, r0 + rows).
    template <unsigned R>
    void q8_rows(const std::uint8_t* weights, const DeviceQ8& w, std::uint32_t outputs, const std::int8_t* in_codes, const float* in_deltas,
                 std::uint32_t rows, float* out) {
        for (std::uint32_t r0 = 0; r0 < rows; r0 += R) {
            const std::uint32_t n = std::min<std::uint32_t>(R, rows - r0);
            STRIX_HIP_LAUNCH_GGL(Wave32, q8_rows_kernel<R>, dim3((outputs + 7U) / 8U), dim3(256), 0, stream, weights, w.row_bytes, w.width, outputs,
                               reinterpret_cast<const signed char*>(in_codes) + static_cast<std::size_t>(r0) * w.width,
                               in_deltas + static_cast<std::size_t>(r0) * (w.width / 32U), n, out + static_cast<std::size_t>(r0) * outputs);
        }
        check(hipGetLastError(), "q8 rows launch");
    }
    void q8_product(const std::uint8_t* weights, const DeviceQ8& w, std::uint32_t outputs, const std::int8_t* in_codes, const float* in_deltas,
                    std::uint32_t r0, std::uint32_t rows, float* out) {
        ProductView v;
        v.weights = weights; v.expert_stride_bytes = 0; v.row_bytes = w.row_bytes; v.width = w.width; v.outputs = outputs;
        v.experts = zero.data; v.expert_count = 1; v.codes = in_codes + static_cast<std::size_t>(r0) * w.width;
        v.deltas = in_deltas + static_cast<std::size_t>(r0) * (w.width / 32U); v.rows = rows;
        v.out = out + static_cast<std::size_t>(r0) * outputs;
        enqueue_product(WeightFormat::q8_0, v, stream);
    }
    // y[rows][outputs] = Q8_0 linear from already-quantized A8 activations in codes/deltas.
    void q8_linear_staged(const DeviceQ8& w, std::uint32_t rows, float* out) {
        const auto chunk = row_chunk(w.width);
        if ((chunk < rows && wide_rows == 1U) || (rows > 1U && wide_rows == 2U))
            return q8_rows<8>(w.data(), w, w.outputs, codes.data, deltas.data, rows, out);
        for (std::uint32_t r0 = 0; r0 < rows; r0 += chunk)
            q8_product(w.data(), w, w.outputs, codes.data, deltas.data, r0, std::min(chunk, rows - r0), out);
    }
    // y[rows][outputs] = Q8_0 linear of x (A8 per row), launched in row chunks whose staged rows fit in LDS.
    void q8_linear(const DeviceQ8& w, const float* xin, std::uint32_t rows, float* out) {
        enqueue_quantize_a8(xin, w.width, rows, codes.data, deltas.data, sums.data, stream);
        q8_linear_staged(w, rows, out);
    }
    // STRIX_DS41_DSPARK_WIDE_ROWS: 0 = LDS-staged product in row chunks, 1 (default) = the wide-row
    // kernel when the staged rows do not fit in LDS, 2 = the wide-row kernel for every multi-row linear.
    unsigned wide_rows = 1;
    bool gpu_routes = true;     // STRIX_DS41_DSPARK_GPU_ROUTES=0 builds the MoE routes on the host
    // Ungrouped RoPE uploads stage their host rows in a small ring retired by events: a slot's host vector is
    // rewritten only after the event recorded behind its previous upload has completed (normally long ago), in
    // place of a whole-stream host wait per append, which also waited for the producer dependency, the main
    // projection and the norm the append had just enqueued. EXACT: the same rows, the same upload, the same stream
    // order; only the host's wait moves.
    struct RopeSlot {
        std::vector<float> host;
        hipEvent_t done = nullptr;
        bool armed = false;
    };
    static constexpr std::size_t rope_slots = 4U;
    std::array<RopeSlot, rope_slots> rope_ring{};
    std::size_t rope_cursor = 0;
    static void fill_rope(std::uint64_t first, std::uint32_t rows, std::span<float> t) {
        for (std::uint32_t r = 0; r < rows; ++r) {
            const auto row = rope_row(first + r);
            std::copy(row.c.begin(), row.c.end(), t.begin() + static_cast<std::ptrdiff_t>(r) * rope_dim);
            std::copy(row.s.begin(), row.s.end(), t.begin() + static_cast<std::ptrdiff_t>(r) * rope_dim + rope_dim / 2U);
        }
    }
    // Group preparation (DeviceDrafter::begin_group): appends and vocabulary additions of several contexts are
    // enqueued without a host wait between them. The host memory their uploads read (RoPE rows, extra ids) is leased:
    // one allocation per upload, kept until settle_group() has waited for the stream once. Outside a group every
    // upload keeps its own wait and the shared staging vectors below.
    bool group_open = false;
    hipEvent_t group_event = nullptr;
    // append_hidden_device: producer -> drafter (`producer`) and append -> producer (`done`) events. A pair is
    // re-recorded only after its previous `done` completed (which implies its `producer` did, as the drafter's stream
    // waited for it), so no event is recorded while an earlier record of it may still be pending.
    struct AppendFence {
        hipEvent_t producer = nullptr;
        hipEvent_t done = nullptr;
        bool armed = false;
    };
    std::array<AppendFence, 4> append_fences{};
    std::size_t append_cursor = 0;
    std::deque<std::vector<float>> leased_rope;
    std::deque<std::vector<std::uint32_t>> leased_ids;
    void settle_group() {
        if (!group_open) return;
        group_open = false;
        const auto status = hipStreamSynchronize(stream);  // the leases end only once nothing can read them
        leased_rope.clear();
        leased_ids.clear();
        check(status, "group settle");
    }
    void upload_rope(std::uint64_t first, std::uint32_t rows) {
        if (group_open) {
            auto& host = leased_rope.emplace_back(static_cast<std::size_t>(rows) * rope_dim);
            fill_rope(first, rows, host);
            rope_table.upload(host.data(), host.size(), stream);
            return;
        }
        auto& slot = rope_ring[rope_cursor];
        rope_cursor = (rope_cursor + 1U) % rope_slots;
        if (!slot.done) check(hipEventCreateWithFlags(&slot.done, hipEventDisableTiming), "rope slot event");
        if (slot.armed) {
            check(hipEventSynchronize(slot.done), "rope slot reuse");
            slot.armed = false;
        }
        slot.host.resize(static_cast<std::size_t>(rows) * rope_dim);
        fill_rope(first, rows, slot.host);
        rope_table.upload(slot.host.data(), slot.host.size(), stream);
        if (const auto status = hipEventRecord(slot.done, stream); status != hipSuccess) {
            (void)hipStreamSynchronize(stream);  // the submitted copy may still read the slot: drain before reporting
            check(status, "rope slot record");
        }
        slot.armed = true;
    }
    // kv entries of `rows` rows whose kv projection is already in kv.data: into the ring or `linear`.
    void kv_entries_from_kv(const DeviceStage& s, std::uint32_t rows, std::uint64_t first, std::uint8_t* linear) {
        enqueue_rms_norm(kv.data, rows, head_dim, s.kv_norm.data, kv_normed.data, stream);
        enqueue_rope(kv_normed.data, rows, head_dim, head_dim, rope_table.data, false, stream);
        if (linear) enqueue_fp8_entries(kv_normed.data, rows, linear, 0U, 0U, stream);
        else enqueue_fp8_entries(kv_normed.data, rows, s.ring.data, window, first, stream);
    }
    void append_device(const float* mx, std::uint32_t rows) {
        upload_rope(next, rows);
        // Reuse the A8 staging of mx across every stage's kv projection (EXACT: kv_entries_from_kv does not touch codes/deltas).
        enqueue_quantize_a8(mx, hidden, rows, codes.data, deltas.data, sums.data, stream);
        for (auto& s : stage) {
            q8_linear_staged(s.kv, rows, kv.data);
            kv_entries_from_kv(s, rows, next, nullptr);
        }
        next += rows;
    }
    void moe(DeviceStage& s, const float* xin, float* out) {
        constexpr std::uint32_t rows = block_size;
        RouterView rv;
        rv.x = xin; rv.weight = s.router.data; rv.bias = s.bias.data; rv.bias_image = s.bias_image.data; rv.rows = rows; rv.hidden = hidden;
        rv.experts = s.experts; rv.top_k = top_k; rv.route_scale = route_scale; rv.scores = scores.data; rv.ids = ids.data;
        rv.weights = route_weights.data;
        if (gpu_routes) {
            STRIX_HIP_LAUNCH_GGL(Wave32, draft_router_scores_kernel, dim3((s.experts * rows + 7U) / 8U), dim3(256), 0, stream, xin, s.router.data, rows,
                               s.experts, scores.data);
            STRIX_HIP_LAUNCH_GGL(Wave32, draft_router_select_kernel, dim3(rows), dim3(128), 0, stream, scores.data, s.bias.data, s.experts, ids.data,
                               route_weights.data);
            check(hipGetLastError(), "router launch");
        } else {
            enqueue_router(rv, stream);
        }
        enqueue_quantize_a8(xin, hidden, rows, codes.data, deltas.data, sums.data, stream);
        // Shared expert (Q8_0, expert 0 for every row).
        const auto& st = s.shared.host;
        RoutesView shared_routes{shared_experts.data, shared_begins.data, shared_rows.data, shared_rows.data, 1U, rows};
        GateUpView sgu;
        sgu.gate = s.shared.gate.data; sgu.up = s.shared.up.data; sgu.expert_stride_bytes = st.gate_row_bytes() * st.inter;
        sgu.row_bytes = st.gate_row_bytes(); sgu.hidden = hidden; sgu.inter = st.inter; sgu.routes = shared_routes;
        sgu.codes = codes.data; sgu.deltas = deltas.data; sgu.limit = st.limit;
        sgu.act_codes = shared_codes.data; sgu.act_deltas = shared_deltas.data; sgu.act_sums = shared_sums.data;
        enqueue_gate_up(st.gate_up_format, sgu, stream);
        RoutesProductView sdown;
        sdown.weights = s.shared.down.data; sdown.expert_stride_bytes = st.down_row_bytes() * st.hidden; sdown.row_bytes = st.down_row_bytes();
        sdown.width = st.inter; sdown.outputs = hidden; sdown.routes = shared_routes; sdown.codes = shared_codes.data;
        sdown.deltas = shared_deltas.data; sdown.out = shared_out.data;
        enqueue_routes_product(st.down_format, sdown, stream);
        if (shard_count < max_experts) {
            STRIX_HIP_LAUNCH_GGL(Wave32, build_ep_routes_kernel, dim3(1), dim3(32), 0, stream, ids.data, rows, top_k,
                               shard_first, shard_count, route_slot_rows, route_slots, r_experts.data, r_begins.data,
                               r_rows.data, r_slots.data, r_order.data, r_low.data);
            check(hipGetLastError(), "ep routes launch");
            const auto& t = s.routed.host;
            GateUpView gu;
            gu.gate = s.routed.gate.data; gu.up = s.routed.up.data; gu.expert_stride_bytes = t.gate_row_bytes() * t.inter;
            gu.row_bytes = t.gate_row_bytes(); gu.hidden = hidden; gu.inter = t.inter;
            gu.routes = RoutesView{r_experts.data, r_begins.data, r_rows.data, r_slots.data, route_slots, route_slot_rows};
            gu.codes = codes.data; gu.deltas = deltas.data; gu.limit = t.limit;
            gu.act_codes = act_codes.data; gu.act_deltas = act_deltas.data; gu.act_sums = act_sums.data;
            enqueue_gate_up(t.gate_up_format, gu, stream);
            RoutesProductView down;
            down.weights = s.routed.down.data; down.expert_stride_bytes = t.down_row_bytes() * hidden; down.row_bytes = t.down_row_bytes();
            down.width = t.inter; down.outputs = hidden;
            down.routes = RoutesView{r_experts.data, r_begins.data, r_slots.data, r_slots.data, route_slots, route_slot_rows};
            down.codes = act_codes.data; down.deltas = act_deltas.data; down.out = raw.data;
            enqueue_routes_product(t.down_format, down, stream);
            STRIX_HIP_LAUNCH_GGL(Wave32, ep_reduce_local_kernel, dim3((hidden + 255U) / 256U, rows), dim3(256), 0, stream,
                               raw.data, route_weights.data, r_order.data, r_low.data, top_k, hidden, ep_local.data);
            check(hipGetLastError(), "ep reduce local launch");
            return;
        }
        if (gpu_routes) {
            STRIX_HIP_LAUNCH_GGL(Wave32, build_routes_kernel, dim3(1), dim3(32), 0, stream, ids.data, rows, top_k, s.experts / 2U, route_slot_rows,
                               route_slots, r_experts.data, r_begins.data, r_rows.data, r_slots.data, r_order.data, r_low.data);
            routed_window(s, route_slots, route_slot_rows, out);
            return;
        }
        // Routes built on the host from the router's ids (one sync).
        const auto host_ids = ids.download(stream);
        const auto routes = build_window_routes(host_ids, rows, top_k, s.experts / 2U);
        r_experts.upload(routes.experts.data(), routes.experts.size(), stream);
        r_begins.upload(routes.begins.data(), routes.begins.size(), stream);
        r_rows.upload(routes.rows.data(), routes.rows.size(), stream);
        r_slots.upload(routes.slots.data(), routes.slots.size(), stream);
        r_order.upload(routes.order.data(), routes.order.size(), stream);
        r_low.upload(routes.low_counts.data(), routes.low_counts.size(), stream);
        routed_window(s, static_cast<std::uint32_t>(routes.experts.size()), routes.max_rows, out);
        check(hipStreamSynchronize(stream), "moe"); // the host route vectors must outlive the uploads
    }
    void routed_window(DeviceStage& s, std::uint32_t expert_count, std::uint32_t entry_rows, float* out) {
        constexpr std::uint32_t rows = block_size;
        const auto& t = s.routed.host;
        GateUpView gu;
        gu.gate = s.routed.gate.data; gu.up = s.routed.up.data; gu.expert_stride_bytes = t.gate_row_bytes() * t.inter;
        gu.row_bytes = t.gate_row_bytes(); gu.hidden = hidden; gu.inter = t.inter;
        gu.routes = RoutesView{r_experts.data, r_begins.data, r_rows.data, r_slots.data, expert_count, entry_rows};
        gu.codes = codes.data; gu.deltas = deltas.data; gu.limit = t.limit;
        gu.act_codes = act_codes.data; gu.act_deltas = act_deltas.data; gu.act_sums = act_sums.data;
        enqueue_gate_up(t.gate_up_format, gu, stream);
        RoutesProductView down;
        down.weights = s.routed.down.data; down.expert_stride_bytes = t.down_row_bytes() * hidden; down.row_bytes = t.down_row_bytes();
        down.width = t.inter; down.outputs = hidden;
        down.routes = RoutesView{r_experts.data, r_begins.data, r_slots.data, r_slots.data, expert_count, entry_rows};
        down.codes = act_codes.data; down.deltas = act_deltas.data; down.out = raw.data;
        enqueue_routes_product(t.down_format, down, stream);
        CombineView c;
        c.raw = raw.data; c.shared = shared_out.data; c.weights = route_weights.data; c.order = r_order.data; c.low_counts = r_low.data;
        c.rows = rows; c.top_k = top_k; c.hidden = hidden; c.out = out;
        enqueue_combine(c, stream);
    }
    // This rank's vocabulary rows: the domain (core ids, then extras) split in two halves by position.
    struct LocalRows { std::uint32_t core_base, core_count, extra_base, extra_count; };
    LocalRows local_rows() const {
        const auto size = core + static_cast<std::uint32_t>(extra_host.size());
        const std::uint32_t half = (size + 1U) / 2U;
        const std::uint32_t lo = world == 1U ? 0U : rank == 0U ? 0U : half, hi = world == 1U ? size : rank == 0U ? half : size;
        const auto clamp_core = [&](std::uint32_t at) { return at < core ? at : core; };
        const std::uint32_t cb = clamp_core(lo), cc = clamp_core(hi) - cb;
        const std::uint32_t eb = (lo > core ? lo : core) - core, ee = (hi > core ? hi : core) - core;
        return {cb, cc, eb, ee - eb};
    }
    // Grows the packed extra rows (keeping the gathered ones) to hold `needed` ids.
    void reserve_extra(std::uint32_t needed) {
        if (needed <= extra_capacity) return;
        const std::uint32_t cap = extra_capacity == 0U ? std::max<std::uint32_t>(8192U, needed) : needed + 16384U;
        Buffer<std::uint32_t> ids_new(cap);
        Buffer<std::uint8_t> rows_new(static_cast<std::size_t>(cap) * output.row_bytes);
        const auto have = static_cast<std::size_t>(extra_host.size());
        if (have) {
            check(hipMemcpyAsync(ids_new.data, extra_ids.data, have * 4U, hipMemcpyDeviceToDevice, stream), "grow ids");
            check(hipMemcpyAsync(rows_new.data, extra_rows.data, have * output.row_bytes, hipMemcpyDeviceToDevice, stream), "grow rows");
        }
        check(hipStreamSynchronize(stream), "grow");
        extra_ids = std::move(ids_new);
        extra_rows = std::move(rows_new);
        logits_extra = Buffer<float>(static_cast<std::size_t>(block_size) * cap);
        extra_capacity = cap;
    }
    // Appends extra ids (already checked and deduplicated) and gathers their head rows.
    void push_extra(const std::vector<std::uint32_t>& fresh) {
        if (fresh.empty()) return;
        if (output.row_first != 0U || output.row_count != vocab)
            throw std::logic_error("DSpark extra vocabulary rows require full output.weight");
        reserve_extra(static_cast<std::uint32_t>(extra_host.size() + fresh.size()));
        const auto first = static_cast<std::uint32_t>(extra_host.size());
        extra_host.insert(extra_host.end(), fresh.begin(), fresh.end());
        for (const auto id : fresh) member[id] = 1U;
        if (group_open) {  // leased ids, no wait: the gather is ordered behind the copy on the stream
            const auto& leased = leased_ids.emplace_back(fresh);
            check(hipMemcpyAsync(extra_ids.data + first, leased.data(), leased.size() * 4U, hipMemcpyHostToDevice, stream), "extra ids");
            STRIX_HIP_LAUNCH_GGL(Wave32, gather_rows_kernel, dim3(8, static_cast<unsigned>(leased.size())), dim3(256), 0, stream, output.data(),
                               static_cast<unsigned long long>(output.row_bytes), extra_ids.data, first, extra_rows.data);
            check(hipGetLastError(), "gather launch");
            return;
        }
        extra_ids_host_stage = fresh;
        check(hipMemcpyAsync(extra_ids.data + first, extra_ids_host_stage.data(), fresh.size() * 4U, hipMemcpyHostToDevice, stream), "extra ids");
        STRIX_HIP_LAUNCH_GGL(Wave32, gather_rows_kernel, dim3(8, static_cast<unsigned>(fresh.size())), dim3(256), 0, stream, output.data(),
                           static_cast<unsigned long long>(output.row_bytes), extra_ids.data, first, extra_rows.data);
        check(hipGetLastError(), "gather launch");
        check(hipStreamSynchronize(stream), "extra rows");
    }
    std::vector<std::uint32_t> extra_ids_host_stage;
    // Where a head chain reads its rows' logits and head inputs and leaves its tokens, Markov rows and confidence: the
    // single draft's own buffers, or a lane's part of a batched pass.
    struct HeadIo {
        const float* logits;
        std::uint32_t* tokens;
        float* markov;
        const float* x;
        float* confidence_out;
    };
    [[nodiscard]] HeadIo own_io() const { return {logits.data, tokens.data, markov.data, x.data, confidence_out.data}; }
    // Head logits of this rank's vocabulary rows, then the Markov chain and the confidence. counts: see head_chain.
    bool head(std::uint32_t rows, const float* pre, std::uint32_t* counts) {
        const auto [cb, cc, eb, ec] = local_rows();
        ProductView v;
        v.row_bytes = output.row_bytes; v.width = hidden; v.expert_stride_bytes = 0;
        v.experts = zero.data; v.expert_count = 1; v.codes = codes.data; v.deltas = deltas.data; v.rows = rows;
        // Split-head dynamic shortlist moves half = (core + extras + 1) / 2 as dynamic slots fill; run eager so
        // transient split offsets do not crowd the 128-entry graph cache used by stable stage segments.
        const auto run_core_head = [&] {
            enqueue_hc_pre(streams.data, rows, pre, mix_count, x.data, stream);
            enqueue_rms_norm(x.data, rows, hidden, final_norm.data, xn.data, stream);
            enqueue_quantize_a8(xn.data, hidden, rows, codes.data, deltas.data, sums.data, stream);
            if (cc != 0U) {
                v.weights = output.row_ptr(cb, cc); v.outputs = cc; v.out = logits.data;
                enqueue_product(WeightFormat::q8_0, v, stream);
            }
        };
        if (world != 1U && sl.has_value()) run_core_head();
        else submit(Part::head, rows, 0U, cb, cc, 0U, run_core_head);
        if (ec != 0U) {
            v.weights = extra_rows.data + static_cast<std::size_t>(eb) * output.row_bytes; v.outputs = ec; v.out = logits_extra.data;
            enqueue_product(WeightFormat::q8_0, v, stream);
        }
        return head_chain(rows, own_io(), counts);
    }
    // The Markov chain and the confidence of `rows` rows whose head logits are computed: the selected context's
    // domain, the rows' logits, head inputs and results at `io`. counts != nullptr and the device form admitted
    // (device_gate()): the candidate chain is admitted on the device and both payloads' counts are copied to `counts`
    // (pinned, 2 x block_size words) on the stream; returns true, and the caller must test them after its reply's wait
    // (PinnedCounts::admitted) and redo the chain with redo_chain when refused. false: nothing to test.
    bool head_chain(std::uint32_t rows, const HeadIo& io, std::uint32_t* counts = nullptr) {
        bool gated = false, chained = false;
        if (mcfg.cand) {
            if (counts != nullptr && device_gate()) chained = gated = cand_head_device(rows, io, counts);
            else chained = cand_head(rows, io);
        }
        if (!chained) full_chain(rows, io);  // the candidate chain did them all otherwise
        enqueue_confidence(confidence.data, io.x, io.markov, rows, io.confidence_out, stream);
        return gated;
    }
    // A refused device-admitted chain: the full chain over the same logits, then the confidence (the host form's
    // fallback, so the draft is the host form's draft).
    void redo_chain(std::uint32_t rows, const HeadIo& io) {
        ++gstats.refused;
        full_chain(rows, io);
        enqueue_confidence(confidence.data, io.x, io.markov, rows, io.confidence_out, stream);
    }
    // The full Markov chain over the domain (each step one pass over every vocabulary row, writing its markov row).
    void full_chain(std::uint32_t rows, const HeadIo& io) {
        const auto [cb, cc, eb, ec] = local_rows();
        HeadView h{io.logits, cc, cb, logits_extra.data, ec, eb, extra_ids.data, transition_token_embedding.data, markov_head.data, io.tokens,
                   io.markov, best_values.data, best_ids.data};
        for (std::uint32_t i = 0; i < rows; ++i) {
            STRIX_HIP_LAUNCH_GGL(Wave32, markov_pass_kernel, dim3(markov_blocks), dim3(256), 0, stream, h, i);
            STRIX_HIP_LAUNCH_GGL(Wave32, markov_pick_kernel, dim3(1), dim3(markov_blocks), 0, stream, h, i, world > 1U ? candidate.data : nullptr);
            if (world > 1U) {
                exchange(stream, candidate.data, remote_candidate.data, 2U * sizeof(std::uint32_t));
                STRIX_HIP_LAUNCH_GGL(Wave32, markov_combine_kernel, dim3(1), dim3(1), 0, stream, candidate.data, remote_candidate.data, io.tokens, i);
            }
        }
        check(hipGetLastError(), "markov launch");
    }
    // This rank's logits of the domain positions [lo, hi) (inside local_rows()).
    mc::TwoSegments half_view(std::uint32_t lo, std::uint32_t hi, const LocalRows& l, const float* row_logits) const {
        const std::uint32_t clo = std::min(lo, core), chi = std::min(hi, core), elo = std::max(lo, core) - core, ehi = std::max(hi, core) - core;
        return {row_logits, l.core_count, clo - l.core_base, chi - clo, clo, logits_extra.data, l.extra_count, elo - l.extra_base, extra_ids.data,
                elo, (chi - clo) + (ehi - elo)};
    }
    // H of the current domain (re-derived when the core or the extras change).
    void cand_h(std::uint32_t half) {
        std::uint64_t key = 14695981039346656037ULL;
        const auto mix = [&](std::uint64_t v) { key = (key ^ v) * 1099511628211ULL; };
        mix(core);
        mix(extra_host.size());
        for (const auto id : extra_host) mix(id);
        key |= 1U;
        if (key == cs.key) return;
        std::vector<std::uint32_t> extra_at;  // extra id -> its index (with extras only)
        if (!extra_host.empty()) {
            extra_at.assign(vocab, 0xffffffffU);
            for (std::uint32_t i = 0; i < extra_host.size(); ++i) extra_at[extra_host[i]] = i;
        }
        for (std::uint32_t h = 0; h < 2U; ++h) cs.hid[h].clear(), cs.hpos[h].clear();
        std::uint32_t found = 0;
        for (const auto id : cs.order) {
            if (found == mcfg.H) break;
            const std::uint32_t pos = id < core ? id : !extra_at.empty() && extra_at[id] != 0xffffffffU ? core + extra_at[id] : 0xffffffffU;
            if (pos == 0xffffffffU) continue;
            const std::uint32_t h = pos < half ? 0U : 1U;
            cs.hid[h].push_back(id);
            cs.hpos[h].push_back(pos - (h == 0U ? 0U : half));
            ++found;
        }
        cs.hmax = static_cast<std::uint32_t>(std::max(cs.hid[0].size(), cs.hid[1].size()));
        for (std::uint32_t h = 0; h < 2U; ++h) {
            cs.d_hid[h].upload(cs.hid[h].data(), cs.hid[h].size(), stream);
            cs.d_hpos[h].upload(cs.hpos[h].data(), cs.hpos[h].size(), stream);
        }
        cs.key = key;
    }
    // Top-C + owned-H payload of one half (h: which half's H).
    void cand_select(const mc::TwoSegments& lg, std::uint32_t rows, std::uint32_t h, unsigned char* pay) {
        const std::uint32_t nb = (lg.n + mc::kCh - 1U) / mc::kCh;
        unsigned char* ws = cs.ws.data;
        STRIX_HIP_LAUNCH_GGL(Wave32, mc::v2_hist_kernel<mc::TwoSegments>, dim3(nb, rows), dim3(mc::kV2Threads), 0, stream, lg, block_size, ws, nb);
        STRIX_HIP_LAUNCH_GGL(Wave32, mc::v2_compact_kernel<mc::TwoSegments>, dim3(nb, rows), dim3(mc::kV2Threads), 0, stream, lg, mcfg.C, block_size, ws, nb);
        STRIX_HIP_LAUNCH_GGL(Wave32, mc::v2_refine_kernel, dim3(rows), dim3(1024), 0, stream, lg.n, mcfg.C, block_size, ws, nb, pay);
        STRIX_HIP_LAUNCH_GGL(Wave32, mc::v2_emit_kernel<mc::TwoSegments>, dim3(nb, rows), dim3(mc::kV2Threads), 0, stream, lg, mcfg.C, block_size,
                           cs.d_hpos[h].data, static_cast<std::uint32_t>(cs.hpos[h].size()), cs.hmax, ws, nb, pay);
    }
    // At construction: the buffers and the H order (Markov-head row norms; one device sync, not in a draft).
    void cand_init() {
        const std::uint32_t n_max = (vocab + 1U) / 2U, nb_max = (n_max + mc::kCh - 1U) / mc::kCh;
        cs.ws = Buffer<unsigned char>(mc::ws_bytes(nb_max, n_max, block_size));
        check(hipMemsetAsync(cs.ws.data, 0, mc::ws_words(nb_max, block_size) * 4U, stream), "markov cand ws");
        for (std::uint32_t h = 0; h < 2U; ++h) {
            cs.pay[h] = Buffer<unsigned char>(mc::payload_bytes(mcfg.C, block_size, mcfg.H));
            cs.d_hid[h] = Buffer<std::uint32_t>(mcfg.H);
            cs.d_hpos[h] = Buffer<std::uint32_t>(mcfg.H);
        }
        cs.cand = Buffer<mc::Cand>((2U * mcfg.C + mcfg.H + 7U) / 8U);
        Buffer<float> row_norms(vocab);
        STRIX_HIP_LAUNCH_GGL(Wave32, mc::norm_kernel<mc::F16>, dim3((vocab + 7U) / 8U), dim3(256), 0, stream, markov_head.data, vocab, row_norms.data);
        check(hipGetLastError(), "markov cand norms");
        const auto n = row_norms.download(stream);
        cs.order.resize(vocab);
        for (std::uint32_t v = 0; v < vocab; ++v) cs.order[v] = v;
        std::sort(cs.order.begin(), cs.order.end(), [&](std::uint32_t ia, std::uint32_t ib) { return n[ia] > n[ib] || (n[ia] == n[ib] && ia < ib); });
    }
    // The chain over the candidates (tokens[1..rows], markov[0..rows)). false: the full passes run - a half holds fewer
    // than C positions, or a row of either half has a nonfinite logit (its count is not C). Both ranks decide alike:
    // same domain, and the counts of both halves are in both ranks' payloads.
    bool cand_head(std::uint32_t rows, const HeadIo& io) {
        auto* own = cs.pay[0].data;
        auto* peer = cs.pay[1].data;
        const auto bytes = select_payload(rows, io.logits, own, peer);
        if (!bytes) return false;
        if (world > 1U) exchange(stream, own, peer, bytes);
        read_counts(own, peer, cs.counts.data());
        check(hipStreamSynchronize(stream), "markov cand counts");
        if (!gate::admitted(cs.counts.data(), cs.counts.data() + block_size, rows, mcfg.C)) return false;
        chain_payload(rows, io, own, peer);
        return true;
    }
    std::size_t select_payload(std::uint32_t rows, const float* row_logits, unsigned char* own, unsigned char* peer) {
        const auto size = core + static_cast<std::uint32_t>(extra_host.size()), half = (size + 1U) / 2U;
        if (size - half < mcfg.C) return 0U;
        cand_h(half);
        const auto l = local_rows();
        const std::uint32_t mine = world == 1U ? 0U : rank;
        if (world == 1U) {
            cand_select(half_view(0U, half, l, row_logits), rows, 0U, own);
            cand_select(half_view(half, size, l, row_logits), rows, 1U, peer);
        } else {
            cand_select(rank == 0U ? half_view(0U, half, l, row_logits) : half_view(half, size, l, row_logits), rows, mine, own);
        }
        check(hipGetLastError(), "markov cand select");
        return mc::payload_bytes(mcfg.C, block_size, cs.hmax);
    }
    void read_counts(const unsigned char* own, const unsigned char* peer, std::uint32_t* counts) {
        const std::size_t counts_at = std::size_t{block_size} * mcfg.C * 4U;  // Payload::counts
        check(hipMemcpyAsync(counts, own + counts_at, block_size * 4U, hipMemcpyDeviceToHost, stream), "markov cand counts");
        check(hipMemcpyAsync(counts + block_size, peer + counts_at, block_size * 4U, hipMemcpyDeviceToHost, stream), "markov cand counts");
    }
    void chain_payload(std::uint32_t rows, const HeadIo& io, unsigned char* own, unsigned char* peer) {
        const std::uint32_t mine = world == 1U ? 0U : rank, other = 1U - mine;
        const auto nh_own = static_cast<std::uint32_t>(cs.hid[mine].size()), nh_peer = static_cast<std::uint32_t>(cs.hid[other].size());
        const std::uint32_t nb = (2U * mcfg.C + nh_own + nh_peer + 7U) / 8U;
        for (std::uint32_t k = 0; k < rows; ++k) {
            STRIX_HIP_LAUNCH_GGL(Wave32, (mc::cand_kernel<mc::F16>), dim3(nb), dim3(256), 0, stream, transition_token_embedding.data, markov_head.data, io.tokens + k,
                               k, block_size, own, peer, mcfg.C, cs.d_hid[mine].data, nh_own, cs.d_hid[other].data, nh_peer, cs.hmax, cs.cand.data);
            STRIX_HIP_LAUNCH_GGL(Wave32, mc::pick_kernel, dim3(1), dim3(256), 0, stream, cs.cand.data, nb, nullptr, io.tokens + k + 1U);
        }
        STRIX_HIP_LAUNCH_GGL(Wave32, markov_rows_kernel, dim3(rows), dim3(256), 0, stream, transition_token_embedding.data, io.tokens, io.markov);
        check(hipGetLastError(), "markov cand chain");
    }
    // The candidate chain admitted on the device (one rank): the same selection, chain kernels and markov rows as
    // cand_head, with no host wait; both payloads' counts go to `counts` on the stream. A refused chain writes no token
    // (the stale tokens are the staged ids, all inside the vocabulary, so markov_rows_kernel reads valid rows) and the
    // caller redoes it with redo_chain after its reply. false: a half holds fewer than C positions (the caller runs the
    // full chain, as in the host form; nothing to test).
    bool cand_head_device(std::uint32_t rows, const HeadIo& io, std::uint32_t* counts) {
        const auto size = core + static_cast<std::uint32_t>(extra_host.size()), half = (size + 1U) / 2U;
        if (size - half < mcfg.C) return false;
        cand_h(half);
        const auto l = local_rows();
        unsigned char *own = cs.pay[0].data, *peer = cs.pay[1].data;
        cand_select(half_view(0U, half, l, io.logits), rows, 0U, own);
        cand_select(half_view(half, size, l, io.logits), rows, 1U, peer);
        check(hipGetLastError(), "markov cand select");
        const auto counts_at = static_cast<std::size_t>(gate::payload_counts_offset(mcfg.C, block_size));
        check(hipMemcpyAsync(counts, own + counts_at, block_size * 4U, hipMemcpyDeviceToHost, stream), "markov gate counts");
        check(hipMemcpyAsync(counts + block_size, peer + counts_at, block_size * 4U, hipMemcpyDeviceToHost, stream), "markov gate counts");
        const auto nh_own = static_cast<std::uint32_t>(cs.hid[0].size()), nh_peer = static_cast<std::uint32_t>(cs.hid[1].size());
        const std::uint32_t nb = (2U * mcfg.C + nh_own + nh_peer + 7U) / 8U;
        // The single path always binds own_io. A packed pass addresses tokens
        // by request and Markov scratch by pass row, independently.
        const bool packed = io.tokens != tokens.data;
        const auto lane = packed ? 1U + static_cast<unsigned>(io.markov - bs->markov.data) : 0U;
        const auto token_offset = packed ? static_cast<unsigned>(io.tokens - batch_tokens.data) : 0U;
        submit(Part::chain, rows, lane, token_offset, nh_own, nh_peer, [&] {
            for (std::uint32_t k = 0; k < rows; ++k) {
                STRIX_HIP_LAUNCH_GGL(Wave32, (mc::gated_cand_kernel<mc::F16>), dim3(nb), dim3(256), 0, stream, transition_token_embedding.data,
                                     markov_head.data, io.tokens + k, k, block_size, rows, own, peer, mcfg.C, cs.d_hid[0].data, nh_own,
                                     cs.d_hid[1].data, nh_peer, cs.hmax, cs.cand.data);
                STRIX_HIP_LAUNCH_GGL(Wave32, mc::gated_pick_kernel, dim3(1), dim3(256), 0, stream, own, peer, mcfg.C, block_size, rows,
                                     cs.cand.data, nb, io.tokens + k + 1U);
            }
            STRIX_HIP_LAUNCH_GGL(Wave32, markov_rows_kernel, dim3(rows), dim3(256), 0, stream, transition_token_embedding.data, io.tokens, io.markov);
            check(hipGetLastError(), "markov gated chain");
        });
        ++gstats.device_chains;
        return true;
    }
    void output_projection(DeviceStage& s, float* out) {
        constexpr std::uint32_t rows = block_size;
        enqueue_quantize_a8(o.data, o_group_width, rows * o_groups, codes.data, deltas.data, sums.data, stream);
        RoutesProductView v;
        v.weights = s.out_a.bytes.data; v.expert_stride_bytes = s.out_a.row_bytes * o_rank; v.row_bytes = s.out_a.row_bytes;
        v.width = o_group_width; v.outputs = o_rank;
        v.routes = RoutesView{wo_experts.data, wo_begins.data, wo_entries.data, wo_entries.data, o_groups, rows};
        v.codes = codes.data; v.deltas = deltas.data; v.out = low.data;
        enqueue_routes_product(WeightFormat::q8_0, v, stream);
        q8_linear(s.out_b, low.data, rows, out);
    }

    // ---- batched draft (ds41_dspark_batch_plan.hpp): several contexts in one forward ----
    batch::Config bcfg = batch::parse_config(::strix::levers::raw("STRIX_DS41_DSPARK_BATCH_1PASS"),
                                             ::strix::levers::raw("STRIX_DS41_DSPARK_BATCH_LANES"),
                                             ::strix::levers::raw("STRIX_DS41_DSPARK_BATCH_WIDE"));
    DeviceDrafter::BatchStats bstats;
    // Activations and tables of a pass of `lanes` lanes (M = lanes * block_size rows); batch::scratch_bytes is its size.
    struct BatchScratch {
        std::uint32_t lanes;
        std::size_t M;
        Buffer<float> streams, streams2, attn_mix, ffn_mix, pre_mix, identity, mix_scratch, x, xn, y, hx, hxn, qa, qan, q, o, low, kv,
            kv_normed;
        Buffer<std::uint8_t> block_entries;
        Buffer<std::int8_t> codes;
        Buffer<float> deltas;
        Buffer<std::int32_t> sums;
        Buffer<float> scores, route_weights;
        Buffer<std::uint32_t> ids;
        Buffer<std::int8_t> act_codes, shared_codes;
        Buffer<float> act_deltas, shared_deltas;
        Buffer<std::int32_t> act_sums, shared_sums;
        Buffer<float> raw, shared_out, ep_local, ep_remote;
        Buffer<std::uint32_t> shared_experts, shared_begins, shared_rows, wo_experts, wo_begins, wo_entries;
        Buffer<std::uint32_t> r_experts, r_begins, r_rows, r_slots, r_order, r_low;
        Buffer<float> logits, markov, confidence;
        explicit BatchScratch(std::uint32_t n, bool sharded)
            : lanes(n), M(std::size_t{n} * block_size), streams(M * stream_width), streams2(M * stream_width), attn_mix(M * mix_count),
              ffn_mix(M * mix_count), pre_mix(M * mix_count), identity(M * mix_count), mix_scratch(M * (mix_count + 1U)), x(M * hidden),
              xn(M * hidden), y(M * hidden), hx(M * hidden), hxn(M * hidden), qa(M * q_rank), qan(M * q_rank), q(M * q_width),
              o(M * q_width), low(M * o_width), kv(M * head_dim), kv_normed(M * head_dim), block_entries(M * entry_bytes),
              codes(M * q_width), deltas(M * q_width / 32U), sums(M * q_width / 32U), scores(M * max_experts), route_weights(M * top_k),
              ids(M * top_k), act_codes(M * top_k * inter), shared_codes(M * inter), act_deltas(M * top_k * inter / 32U),
              shared_deltas(M * inter / 32U), act_sums(M * top_k * inter / 32U), shared_sums(M * inter / 32U), raw(M * top_k * hidden),
              shared_out(M * hidden), ep_local(sharded ? M * hidden : 0U), ep_remote(sharded ? M * hidden : 0U),
              r_experts(std::size_t{n} * batch::lane_route_slots),
              r_begins(std::size_t{n} * batch::lane_route_slots + 1U), r_rows(M * top_k), r_slots(M * top_k), r_order(M * top_k), r_low(M),
              logits(M * vocab), markov(M * markov_rank), confidence(M) {}
    };
    std::unique_ptr<BatchScratch> bs;
    // Allocates the scratch of passes of up to `lanes` lanes (set_sequences: at load, never inside a draft).
    void reserve_batch(std::uint32_t lanes) {
        lanes = std::min(lanes, bcfg.pass_lanes);
        if (!bcfg.one_pass || lanes < 2U || (bs && bs->lanes >= lanes)) return;
        check(hipStreamSynchronize(stream), "batch scratch");
        programs.clear();
        bs.reset();
        bs = std::make_unique<BatchScratch>(lanes, shard_count < max_experts);
        auto& b = *bs;
        std::vector<float> ident(b.M * mix_count, 0.0F);
        for (std::size_t r = 0; r < b.M; ++r) ident[r * mix_count] = 1.0F;
        b.identity.upload(ident.data(), ident.size(), stream);
        const auto shared = batch::shared_routes(lanes), wo = batch::output_routes(lanes);
        b.shared_experts = Buffer<std::uint32_t>(shared.experts.data(), shared.experts.size());
        b.shared_begins = Buffer<std::uint32_t>(shared.begins.data(), shared.begins.size());
        b.shared_rows = Buffer<std::uint32_t>(shared.entries.data(), shared.entries.size());
        b.wo_experts = Buffer<std::uint32_t>(wo.experts.data(), wo.experts.size());
        b.wo_begins = Buffer<std::uint32_t>(wo.begins.data(), wo.begins.size());
        b.wo_entries = Buffer<std::uint32_t>(wo.entries.data(), wo.entries.size());
        check(hipStreamSynchronize(stream), "batch scratch");
        std::fprintf(stderr, "ds41 dspark batch: one-pass=1 lanes=%u wide=%u scratch=%.1f MiB\n", lanes, bcfg.wide_rows,
                     static_cast<double>(batch::scratch_bytes(lanes)) / 1048576.0);
        memlog("batch scratch", gtt_mark, batch::scratch_bytes(lanes));
    }
    // The context of `sequence` becomes the active one (buffers swapped, nothing copied; kernels already enqueued keep
    // the device pointers they were given, later work on the stream is ordered).
    void select_context(std::uint32_t sequence) {
        if (sequence == active) return;
        swap_context(parked[active]);
        swap_context(parked[sequence]);
        active = sequence;
    }
    // y[rows][outputs] = Q8_0 linear of the rows of a pass from already-quantized A8 activations in b.codes/b.deltas.
    void batch_q8_linear_staged(const DeviceQ8& w, std::uint32_t rows, float* out) {
        auto& b = *bs;
        if (bcfg.wide_rows == 32U) return q8_rows<32>(w.data(), w, w.outputs, b.codes.data, b.deltas.data, rows, out);
        if (bcfg.wide_rows == 16U) return q8_rows<16>(w.data(), w, w.outputs, b.codes.data, b.deltas.data, rows, out);
        const auto chunk = row_chunk(w.width);
        if ((chunk < block_size && wide_rows == 1U) || wide_rows == 2U)  // the single draft's wide-row kernel
            return q8_rows<8>(w.data(), w, w.outputs, b.codes.data, b.deltas.data, rows, out);
        if (chunk >= block_size) {  // one staged launch per block in the single draft: parts in the same row class
            for (const auto& part : batch::same_bucket_parts(rows)) q8_product(w.data(), w, w.outputs, b.codes.data, b.deltas.data, part.first, part.rows, out);
            return;
        }
        for (std::uint32_t lane0 = 0; lane0 < rows; lane0 += block_size)  // the single draft's row chunks, lane by lane
            for (std::uint32_t r0 = 0; r0 < block_size; r0 += chunk)
                q8_product(w.data(), w, w.outputs, b.codes.data, b.deltas.data, lane0 + r0, std::min(chunk, block_size - r0), out);
    }
    // y[rows][outputs] = Q8_0 linear of the rows of a pass (whole blocks): the kernel q8_linear launches for one
    // block, over parts of the pass's rows.
    void batch_q8_linear(const DeviceQ8& w, const float* xin, std::uint32_t rows, float* out) {
        auto& b = *bs;
        enqueue_quantize_a8(xin, w.width, rows, b.codes.data, b.deltas.data, b.sums.data, stream);
        batch_q8_linear_staged(w, rows, out);
    }
    void batch_output_projection(DeviceStage& s, std::uint32_t lanes, float* out) {
        auto& b = *bs;
        const std::uint32_t rows = lanes * block_size;
        enqueue_quantize_a8(b.o.data, o_group_width, rows * o_groups, b.codes.data, b.deltas.data, b.sums.data, stream);
        RoutesProductView v;
        v.weights = s.out_a.bytes.data; v.expert_stride_bytes = s.out_a.row_bytes * o_rank; v.row_bytes = s.out_a.row_bytes;
        v.width = o_group_width; v.outputs = o_rank;
        v.routes = RoutesView{b.wo_experts.data, b.wo_begins.data, b.wo_entries.data, b.wo_entries.data, lanes * o_groups, block_size};
        v.codes = b.codes.data; v.deltas = b.deltas.data; v.out = b.low.data;
        enqueue_routes_product(WeightFormat::q8_0, v, stream);
        batch_q8_linear(s.out_b, b.low.data, rows, out);
    }
    void batch_moe(DeviceStage& s, std::uint32_t lanes, const float* xin, float* out) {
        auto& b = *bs;
        const std::uint32_t rows = lanes * block_size;
        STRIX_HIP_LAUNCH_GGL(Wave32, draft_router_scores_kernel, dim3((s.experts * rows + 7U) / 8U), dim3(256), 0, stream, xin, s.router.data, rows,
                           s.experts, b.scores.data);
        STRIX_HIP_LAUNCH_GGL(Wave32, draft_router_select_kernel, dim3(rows), dim3(128), 0, stream, b.scores.data, s.bias.data, s.experts, b.ids.data,
                           b.route_weights.data);
        check(hipGetLastError(), "router launch");
        enqueue_quantize_a8(xin, hidden, rows, b.codes.data, b.deltas.data, b.sums.data, stream);
        // Shared expert: one slot of block_size entries per lane (the single draft's slot).
        const auto& st = s.shared.host;
        RoutesView shared_routes{b.shared_experts.data, b.shared_begins.data, b.shared_rows.data, b.shared_rows.data, lanes, block_size};
        GateUpView sgu;
        sgu.gate = s.shared.gate.data; sgu.up = s.shared.up.data; sgu.expert_stride_bytes = st.gate_row_bytes() * st.inter;
        sgu.row_bytes = st.gate_row_bytes(); sgu.hidden = hidden; sgu.inter = st.inter; sgu.routes = shared_routes;
        sgu.codes = b.codes.data; sgu.deltas = b.deltas.data; sgu.limit = st.limit;
        sgu.act_codes = b.shared_codes.data; sgu.act_deltas = b.shared_deltas.data; sgu.act_sums = b.shared_sums.data;
        enqueue_gate_up(st.gate_up_format, sgu, stream);
        RoutesProductView sdown;
        sdown.weights = s.shared.down.data; sdown.expert_stride_bytes = st.down_row_bytes() * st.hidden; sdown.row_bytes = st.down_row_bytes();
        sdown.width = st.inter; sdown.outputs = hidden; sdown.routes = shared_routes; sdown.codes = b.shared_codes.data;
        sdown.deltas = b.shared_deltas.data; sdown.out = b.shared_out.data;
        enqueue_routes_product(st.down_format, sdown, stream);
        const std::uint32_t slots = lanes * batch::lane_route_slots;
        const auto& t = s.routed.host;
        if (shard_count < max_experts) {
            STRIX_HIP_LAUNCH_GGL(Wave32, build_ep_routes_kernel, dim3(1), dim3(32), 0, stream, b.ids.data, rows, top_k, shard_first,
                               shard_count, batch::route_slot_rows, slots, b.r_experts.data, b.r_begins.data, b.r_rows.data,
                               b.r_slots.data, b.r_order.data, b.r_low.data);
            check(hipGetLastError(), "ep batch routes launch");
            GateUpView gu;
            gu.gate = s.routed.gate.data; gu.up = s.routed.up.data; gu.expert_stride_bytes = t.gate_row_bytes() * t.inter;
            gu.row_bytes = t.gate_row_bytes(); gu.hidden = hidden; gu.inter = t.inter;
            gu.routes = RoutesView{b.r_experts.data, b.r_begins.data, b.r_rows.data, b.r_slots.data, slots, batch::route_slot_rows};
            gu.codes = b.codes.data; gu.deltas = b.deltas.data; gu.limit = t.limit;
            gu.act_codes = b.act_codes.data; gu.act_deltas = b.act_deltas.data; gu.act_sums = b.act_sums.data;
            enqueue_gate_up(t.gate_up_format, gu, stream);
            RoutesProductView down;
            down.weights = s.routed.down.data; down.expert_stride_bytes = t.down_row_bytes() * hidden; down.row_bytes = t.down_row_bytes();
            down.width = t.inter; down.outputs = hidden;
            down.routes = RoutesView{b.r_experts.data, b.r_begins.data, b.r_slots.data, b.r_slots.data, slots, batch::route_slot_rows};
            down.codes = b.act_codes.data; down.deltas = b.act_deltas.data; down.out = b.raw.data;
            enqueue_routes_product(t.down_format, down, stream);
            STRIX_HIP_LAUNCH_GGL(Wave32, ep_reduce_local_kernel, dim3((hidden + 255U) / 256U, rows), dim3(256), 0, stream,
                               b.raw.data, b.route_weights.data, b.r_order.data, b.r_low.data, top_k, hidden, b.ep_local.data);
            check(hipGetLastError(), "ep batch reduce local launch");
            return;
        }
        // Routed experts: every lane's own slots (its rows' selections), in one launch.
        STRIX_HIP_LAUNCH_GGL(Wave32, build_lane_routes_kernel, dim3(lanes), dim3(32), 0, stream, b.ids.data, s.experts / 2U, b.r_experts.data,
                           b.r_begins.data, b.r_rows.data, b.r_slots.data, b.r_order.data, b.r_low.data);
        check(hipGetLastError(), "lane routes launch");
        GateUpView gu;
        gu.gate = s.routed.gate.data; gu.up = s.routed.up.data; gu.expert_stride_bytes = t.gate_row_bytes() * t.inter;
        gu.row_bytes = t.gate_row_bytes(); gu.hidden = hidden; gu.inter = t.inter;
        gu.routes = RoutesView{b.r_experts.data, b.r_begins.data, b.r_rows.data, b.r_slots.data, slots, batch::route_slot_rows};
        gu.codes = b.codes.data; gu.deltas = b.deltas.data; gu.limit = t.limit;
        gu.act_codes = b.act_codes.data; gu.act_deltas = b.act_deltas.data; gu.act_sums = b.act_sums.data;
        enqueue_gate_up(t.gate_up_format, gu, stream);
        RoutesProductView down;
        down.weights = s.routed.down.data; down.expert_stride_bytes = t.down_row_bytes() * hidden; down.row_bytes = t.down_row_bytes();
        down.width = t.inter; down.outputs = hidden;
        down.routes = RoutesView{b.r_experts.data, b.r_begins.data, b.r_slots.data, b.r_slots.data, slots, batch::route_slot_rows};
        down.codes = b.act_codes.data; down.deltas = b.act_deltas.data; down.out = b.raw.data;
        enqueue_routes_product(t.down_format, down, stream);
        CombineView c;
        c.raw = b.raw.data; c.shared = b.shared_out.data; c.weights = b.route_weights.data; c.order = b.r_order.data; c.low_counts = b.r_low.data;
        c.rows = rows; c.top_k = top_k; c.hidden = hidden; c.out = out;
        enqueue_combine(c, stream);
    }
    // What a pass needs of a lane's context, read while it is selected.
    struct LaneState {
        std::uint64_t first = 0, oldest = 0;
        std::uint32_t ring_keys = 0;
        const std::uint8_t* ring[stages] = {};
    };
    [[nodiscard]] LaneState lane_state() const {
        LaneState l;
        l.first = next;
        l.oldest = std::max(l.first > window ? l.first - window : std::uint64_t{0}, start);
        l.ring_keys = static_cast<std::uint32_t>(l.first - l.oldest);
        for (std::uint32_t si = 0; si < stages; ++si) l.ring[si] = stage[si].ring.data;
        return l;
    }
    // One pass: the lanes' blocks through the stages and the head. lane_tokens / lane_rope: the call's staged inputs
    // ([request][block_size + 1] tokens, [request][block_size][rope_dim] rotary rows); replies[request] receives the
    // lane's tokens and confidence; candidates[request] its domain size.
    // gated[request] = 1 when that lane's candidate chain was admitted on the device (its counts are in gate_counts'
    // slot `request`, to test after the call's reply wait); counts_on: the call took the device form.
    void draft_pass(const batch::Pass& pass, std::span<const LaneState> lane_states, std::span<const std::uint8_t> lane_full,
                    std::uint32_t* lane_tokens, const float* lane_rope, DraftReply* replies, std::span<std::uint32_t> candidates,
                    std::span<std::uint8_t> gated, bool counts_on) {
        auto& b = *bs;
        constexpr auto token_words = block_size + 1U;
        const auto lanes = static_cast<std::uint32_t>(pass.lanes.size());
        const std::uint32_t rows = pass.rows, first_request = pass.lanes.front().request;
        const float* rope = lane_rope + std::size_t{first_request} * block_size * rope_dim;
        const float* pre = b.identity.data;
        for (std::uint32_t si = 0; si < stages; ++si) {
            auto& s = stage[si];
            submit(Part::query, rows, lanes, si, first_request, 0U, [&] {
                if (si == 0U)
                    for (std::uint32_t li = 0U; li < lanes; ++li)
                        enqueue_embed_block(token_embd, lane_tokens + std::size_t{first_request + li} * token_words, block_size,
                                            b.streams.data + std::size_t{li} * block_size * stream_width, stream);
                enqueue_hc_mixes(b.streams.data, rows, s.hc_attn_fn.data, s.hc_attn_scale.data, s.hc_attn_base.data, b.mix_scratch.data,
                                 b.attn_mix.data, stream);
                enqueue_hc_pre(b.streams.data, rows, pre, mix_count, b.x.data, stream);
                enqueue_rms_norm(b.x.data, rows, hidden, s.attn_norm.data, b.xn.data, stream);
                // Reuse the A8 staging of b.xn for both q_a and kv (EXACT: identical operands and products).
                enqueue_quantize_a8(b.xn.data, hidden, rows, b.codes.data, b.deltas.data, b.sums.data, stream);
                batch_q8_linear_staged(s.q_a, rows, b.qa.data);
                batch_q8_linear_staged(s.kv, rows, b.kv.data);
                enqueue_rms_norm(b.qa.data, rows, q_rank, s.q_norm.data, b.qan.data, stream);
                batch_q8_linear(s.q_b, b.qan.data, rows, b.q.data);
                enqueue_rope(b.q.data, rows, q_width, head_dim, rope, false, stream);
                enqueue_rms_norm(b.kv.data, rows, head_dim, s.kv_norm.data, b.kv_normed.data, stream);
                enqueue_rope(b.kv_normed.data, rows, head_dim, head_dim, rope, false, stream);
                enqueue_fp8_entries(b.kv_normed.data, rows, b.block_entries.data, 0U, 0U, stream);
            });
            for (const auto& lane : pass.lanes) {  // each lane's block over its own ring
                const auto& ls = lane_states[lane.request];
                enqueue_block_attention(b.q.data + std::size_t{lane.row0} * q_width, block_size, ls.ring[si], ls.ring_keys, ls.oldest,
                                        b.block_entries.data + std::size_t{lane.row0} * entry_bytes, s.sinks.data, key_scratch.data,
                                        b.o.data + std::size_t{lane.row0} * q_width, stream);
            }
            submit_output(b, rows, lanes, si, first_request, [&] {
                enqueue_rope(b.o.data, rows, q_width, head_dim, rope, true, stream);
                batch_output_projection(s, lanes, b.y.data);
                enqueue_hc_post(b.y.data, b.streams.data, rows, b.attn_mix.data, b.streams2.data, stream);
                enqueue_hc_mixes(b.streams2.data, rows, s.hc_ffn_fn.data, s.hc_ffn_scale.data, s.hc_ffn_base.data, b.mix_scratch.data,
                                 b.ffn_mix.data, stream);
                enqueue_hc_pre(b.streams2.data, rows, b.attn_mix.data, mix_count, b.x.data, stream);
                enqueue_rms_norm(b.x.data, rows, hidden, s.ffn_norm.data, b.xn.data, stream);
                batch_moe(s, lanes, b.xn.data, b.y.data);
            });
            pre = graph_enabled() ? b.ffn_mix.data : b.pre_mix.data;
        }
        // Head: every lane's leading `depth` rows, packed in head-group order.
        for (const auto& lane : pass.lanes)
            enqueue_hc_pre(b.streams.data + std::size_t{lane.row0} * stream_width, lane.depth, pre + std::size_t{lane.row0} * mix_count, mix_count,
                           b.hx.data + std::size_t{lane.head_row0} * hidden, stream);
        enqueue_rms_norm(b.hx.data, pass.head_rows, hidden, final_norm.data, b.hxn.data, stream);
        enqueue_quantize_a8(b.hxn.data, hidden, pass.head_rows, b.codes.data, b.deltas.data, b.sums.data, stream);
        for (const auto& g : pass.groups) {
            const std::int8_t* in_codes = b.codes.data + std::size_t{g.row0} * hidden;
            const float* in_deltas = b.deltas.data + std::size_t{g.row0} * (hidden / 32U);
            float* out = b.logits.data + g.logit_offset;
            std::uint32_t cb = 0U, cc = g.core;
            if (world == 2U) {
                if (g.own_extras) {  // world == 2 keeps each extras lane in its own single-lane HeadGroup
                    const auto& lane = pass.lanes[g.lanes.front()];
                    select_context(lane.sequence);
                    const auto local = local_rows();
                    cb = local.core_base; cc = local.core_count;
                } else {
                    const std::uint32_t half = (g.core + 1U) / 2U;
                    cb = rank == 0U ? 0U : half;
                    cc = rank == 0U ? half : g.core - half;
                }
            }
            const std::uint8_t* w_core = cc != 0U ? output.row_ptr(cb, cc) : nullptr;
            if (cc != 0U && bcfg.wide_rows == 32U) q8_rows<32>(w_core, output, cc, in_codes, in_deltas, g.rows, out);
            else if (cc != 0U && bcfg.wide_rows == 16U) q8_rows<16>(w_core, output, cc, in_codes, in_deltas, g.rows, out);
            else if (cc != 0U)
                for (const auto& part : batch::packed_parts(g.rows, batch::product_rows))
                    q8_product(w_core, output, cc, in_codes, in_deltas, part.first, part.rows, out);
            if (g.own_extras) {  // each lane's extra ids: its context's packed rows into its context's logits
                for (const auto lane_idx : g.lanes) {
                    const auto& lane = pass.lanes[lane_idx];
                    if (lane.extras == 0U) continue;
                    select_context(lane.sequence);
                    const auto local = local_rows();
                    if (local.extra_count == 0U) continue;
                    const std::int8_t* lane_codes = b.codes.data + std::size_t{lane.head_row0} * hidden;
                    const float* lane_deltas = b.deltas.data + std::size_t{lane.head_row0} * (hidden / 32U);
                    q8_product(extra_rows.data + static_cast<std::size_t>(local.extra_base) * output.row_bytes, output, local.extra_count,
                               lane_codes, lane_deltas, 0U, lane.depth, logits_extra.data);
                }
            }
        }
        // A lane's domain determines its H width. Pack just its actual payload,
        // skipping small domains (the ordinary full chain on both ranks).
        const bool pair = world == 2U && mcfg.cand && lanes >= 2U && lanes <= 4U;
        std::array<std::size_t, 5> offsets{};
        const auto lane_logits = [&](std::uint32_t i, const LocalRows& local) {
            const auto& lane = pass.lanes[i];
            const auto& g = pass.groups[lane.group];
            return b.logits.data + g.logit_offset + std::size_t{lane.head_row0 - g.row0} * local.core_count;
        };
        if (pair) {
            for (std::uint32_t i = 0; i < lanes; ++i) {
                const auto& lane = pass.lanes[i];
                select_context(lane.sequence);
                std::optional<FullHead> full_scope;
                if (lane_full[lane.request] != 0U) full_scope.emplace(*this);
                offsets[i + 1U] = offsets[i] + select_payload(lane.depth, lane_logits(i, local_rows()),
                    cs.pay[0].data + offsets[i], cs.pay[1].data + offsets[i]);
            }
            if (offsets[lanes]) {
                exchange(stream, cs.pay[0].data, cs.pay[1].data, offsets[lanes]);
                for (std::uint32_t i = 0; i < lanes; ++i)
                    if (offsets[i] != offsets[i + 1U])
                        read_counts(cs.pay[0].data + offsets[i], cs.pay[1].data + offsets[i], gate_counts.slot(i));
                check(hipStreamSynchronize(stream), "markov batch cand counts");
            }
        }
        for (std::uint32_t i = 0; i < lanes; ++i) {
            const auto& lane = pass.lanes[i];
            select_context(lane.sequence);
            std::optional<FullHead> full_scope;
            if (lane_full[lane.request] != 0U) full_scope.emplace(*this);
            const auto local = local_rows();
            std::uint32_t* lane_token = lane_tokens + std::size_t{lane.request} * token_words;
            float* lane_markov = b.markov.data + std::size_t{lane.row0} * markov_rank;
            float* lane_confidence = b.confidence.data + lane.row0;
            const HeadIo io{lane_logits(i, local), lane_token, lane_markov,
                            b.hx.data + std::size_t{lane.head_row0} * hidden, lane_confidence};
            bool lane_gated = false;
            if (pair) {
                if (offsets[i] != offsets[i + 1U] && gate_counts.admitted(i, lane.depth, mcfg.C)) {
                    // Selection of a subsequent lane may have replaced the H tables.
                    cand_h((core + static_cast<std::uint32_t>(extra_host.size()) + 1U) / 2U);
                    chain_payload(lane.depth, io, cs.pay[0].data + offsets[i], cs.pay[1].data + offsets[i]);
                } else {
                    full_chain(lane.depth, io);
                }
                enqueue_confidence(confidence.data, io.x, io.markov, lane.depth, io.confidence_out, stream);
            } else {
                lane_gated = head_chain(lane.depth, io, counts_on ? gate_counts.slot(lane.request) : nullptr);
            }
            gated[lane.request] = static_cast<std::uint8_t>(lane_gated);
            auto* storage = reinterpret_cast<std::byte*>(replies + lane.request);
            check(hipMemcpyAsync(storage + offsetof(DraftReply, tokens), lane_token, (lane.depth + 1U) * sizeof(std::uint32_t),
                                 hipMemcpyDeviceToDevice, stream), "batch draft token reply");
            check(hipMemcpyAsync(storage + offsetof(DraftReply, confidence), lane_confidence, lane.depth * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream), "batch draft confidence reply");
            candidates[lane.request] = local.core_count + local.extra_count;
        }
    }
};

DeviceDrafter::DeviceDrafter(const Weights& weights) : DeviceDrafter(weights, Options{}) {}
DeviceDrafter::DeviceDrafter(const Weights& weights, bool allow_graphs, const std::uint16_t* borrowed_token_embd)
    : DeviceDrafter(weights, Options{.allow_graphs = allow_graphs, .shared_token_embd = borrowed_token_embd}) {}
DeviceDrafter::DeviceDrafter(const Weights& weights, Options options) : impl_(std::make_unique<Impl>(weights, options)) {
    impl_->graphs &= options.allow_graphs;
    impl_->bcfg = batch::parse_config(::strix::levers::raw("STRIX_DS41_DSPARK_BATCH_1PASS"),
                                      ::strix::levers::raw("STRIX_DS41_DSPARK_BATCH_LANES"),
                                      ::strix::levers::raw("STRIX_DS41_DSPARK_BATCH_WIDE"),
                                      options.default_batch_one_pass);
}
DeviceDrafter::~DeviceDrafter() = default;
std::uint64_t DeviceDrafter::next() const noexcept { return impl_->next; }
void DeviceDrafter::set_vocabulary(const Vocab& requested) {
    auto& m = *impl_;
    // TP2 splits packed positions, not global token IDs. Owner-local histories can
    // disagree on slot contents, split point and full-head fallback. The candidate
    // exchange cannot reconcile those differences, so two ranks keep the common full domain
    // unless the caller replicates histories and the switch opts in (split_shortlist(); each
    // draft then checks the ranks' agreement before scoring, see set_rank).
    m.sl.reset();
    const auto admission = shortlist::admit(m.sl_settings.requested, requested.core == vocab && requested.extra.empty(),
                                            sequences(), m.world, shortlist::split_admitted(m.sl_settings, m.replicated_history));
    m.sl_reason = admission.reason;
    Vocab shortlisted;
    if (admission.on) {
        m.sl.emplace(m.sl_settings.config);
        shortlisted.core = m.sl->core();
        shortlisted.extra.assign(m.sl->extras().begin(), m.sl->extras().end());
    }
    const Vocab& vocabulary = admission.on ? shortlisted : requested;
    if (vocabulary.core > vocab || vocabulary.size() == 0U) throw std::invalid_argument("ds41 dspark draft vocabulary");
    std::vector<std::uint8_t> seen(vocab, 0U);
    for (const auto id : vocabulary.extra) {
        if (id < vocabulary.core || id >= vocab || seen[id]) throw std::invalid_argument("ds41 dspark draft vocabulary: bad extra id");
        seen[id] = 1U;
    }
    m.core = vocabulary.core;
    m.extra_host.clear();
    std::fill(m.member.begin(), m.member.end(), 0U);
    m.push_extra(vocabulary.extra);
}
std::size_t DeviceDrafter::add_vocabulary(std::span<const std::uint32_t> ids) {
    auto& m = *impl_;
    if (m.sl) {  // the shortlist domain follows the prompt / committed stream (bounded slots, rewrites in place)
        m.sl_edits.clear();
        const auto n = m.sl->feed(ids, m.sl_edits);
        m.apply_edits(m.sl_edits);
        return n;
    }
    std::vector<std::uint32_t> fresh;
    for (const auto id : ids)
        if (id < vocab && id >= m.core && !m.member[id]) {
            m.member[id] = 1U;
            fresh.push_back(id);
        }
    for (const auto id : fresh) m.member[id] = 0U; // push_extra sets them again
    m.push_extra(fresh);
    return fresh.size();
}
void DeviceDrafter::set_rank(std::uint32_t rank, std::uint32_t world, RankExchange exchange) {
    if (world == 0U || world > 2U || rank >= world || (world == 2U && !exchange)) throw std::invalid_argument("ds41 dspark rank");
    // Replicated histories (a pair-level option both ranks pass alike): agree the split-shortlist admission once, before
    // any draft or domain install, so a rank-local switch cannot leave one rank making per-draft digest exchanges its
    // peer does not make. Unequal words throw on both ranks (shortlist::split_agreed).
    if (world == 2U && impl_->replicated_history) {
        const auto word = shortlist::split_admission_word(impl_->sl_settings, true);
        Buffer<std::uint32_t> mine(word.data(), word.size()), theirs(word.size());
        exchange(impl_->stream, mine.data, theirs.data, sizeof(word));
        const auto got = theirs.download(impl_->stream);
        shortlist::SplitWord peer{};
        std::copy(got.begin(), got.end(), peer.begin());
        (void)shortlist::split_agreed(word, peer);
    }
    impl_->rank = rank;
    impl_->world = world;
    impl_->exchange = std::move(exchange);
    // Prompt history can be owner-local. Retire every dynamic domain before a cooperative head, unless the caller
    // replicates histories and the switch opts in (the domains stay; each draft checks the ranks agree).
    if (world == 2U && !impl_->split_shortlist()) {
        const auto retire = [](auto& ctx) {
            if (!ctx.sl) return;
            ctx.sl.reset();
            ctx.sl_reason = "split-head";
            ctx.core = vocab;
            ctx.extra_host.clear();
            std::fill(ctx.member.begin(), ctx.member.end(), 0U);
        };
        retire(*impl_);
        for (auto& ctx : impl_->parked) retire(ctx);
    }
}
DeviceDrafter::ShortlistStats DeviceDrafter::shortlist_stats() const noexcept {
    const auto& m = *impl_;
    ShortlistStats out;
    out.reason = m.sl_reason;
    const auto add = [&](const std::optional<::strix::spec::dspark::shortlist_domain::Domain>& d) {
        if (!d) return;
        out.on = true;
        out.reason = "shortlist";
        const auto& s = d->stats();
        out.domain = std::max(out.domain, d->size());
        out.shortlist_drafts += s.shortlist_steps;
        out.full_drafts += s.full_steps;
        out.fallback_anchor += s.fallback_anchor;
        out.fallback_window += s.fallback_window;
        out.committed += s.committed;
        out.shortlist_tokens += s.shortlist_tokens;
        out.shortlist_hits += s.shortlist_hits;
        out.misses += s.rare_miss_pressure;
        out.evictions += d->evictions();
    };
    add(m.sl);
    for (std::size_t i = 0; i < m.parked.size(); ++i)
        if (i != m.active) add(m.parked[i].sl);
    return out;
}
Vocab DeviceDrafter::vocabulary() const { return Vocab{impl_->core, impl_->extra_host}; }
DeviceDrafter::MarkovConfig DeviceDrafter::markov_config() {
    MarkovConfig c;
    const char* m = ::strix::levers::raw("STRIX_DS41_DSPARK_MARKOV");
    const std::string mode = m != nullptr && *m != '\0' ? m : "cand";
    if (mode != "full" && mode != "cand") throw std::invalid_argument("STRIX_DS41_DSPARK_MARKOV must be full or cand");
    c.cand = mode == "cand";
    const auto number = [](const char* name, std::uint32_t fallback, std::uint32_t most) {
        const char* v = ::strix::envcfg::lookup_unrecorded(name);
        if (v == nullptr || *v == '\0') return fallback;
        char* end = nullptr;
        const unsigned long n = std::strtoul(v, &end, 10);
        if (*end != '\0' || n == 0UL || n > most) throw std::invalid_argument(std::string(name) + " must be 1.." + std::to_string(most));
        return static_cast<std::uint32_t>(n);
    };
    c.C = number("STRIX_DS41_DSPARK_MARKOV_C", c.C, (vocab + 1U) / 2U);  // a half's size: every position a candidate (= full)
    c.H = number("STRIX_DS41_DSPARK_MARKOV_H", c.H, vocab);
    return c;
}
DeviceDrafter::MarkovConfig DeviceDrafter::markov() const noexcept { return impl_->mcfg; }
ContextSnapshot DeviceDrafter::export_context() const {
    if (sequences() != 1U) throw std::logic_error("DSpark export requires a single context");
    const auto& m = *impl_;
    check(hipStreamSynchronize(m.stream), "export context");
    ContextSnapshot out;
    out.start = m.start; out.next = m.next; out.core = m.core; out.extra = m.extra_host;
    for (std::uint32_t i = 0; i < stages; ++i) out.rings[i] = m.stage[i].ring.download(m.stream);
    out.validate();
    return out;
}
void DeviceDrafter::import_context(const ContextSnapshot& in) {
    in.validate(); // CPU validation before any device mutation
    if (sequences() != 1U) throw std::logic_error("DSpark import requires a single context");
    auto& m = *impl_;
    check(hipStreamSynchronize(m.stream), "import context");
    set_vocabulary(Vocab{in.core, in.extra}); // reconstruct membership, ids and gathered head rows
    for (std::uint32_t i = 0; i < stages; ++i)
        m.stage[i].ring.upload(in.rings[i].data(), in.rings[i].size(), m.stream);
    check(hipStreamSynchronize(m.stream), "import rings");
    m.start = in.start; m.next = in.next;
    m.chain_valid = false;
}
void DeviceDrafter::reset() {
    impl_->settle_group();
    for (auto& s : impl_->stage) check(hipMemsetAsync(s.ring.data, 0, s.ring.count, impl_->stream), "clear ring");
    check(hipStreamSynchronize(impl_->stream), "reset");
    impl_->next = 0;
    impl_->start = 0;
    impl_->chain_valid = false;
}
void DeviceDrafter::skip_to(std::uint64_t position) {
    if (impl_->next != 0U) throw std::logic_error("ds41 dspark: skip_to needs an empty context");
    impl_->next = position;
    impl_->start = position;
    impl_->chain_valid = false;
}
void DeviceDrafter::set_chain_capture(bool on) {
    impl_->chain_capture = on;
    impl_->chain_valid = false;
}
Draft DeviceDrafter::draft_next_block(std::uint32_t token, ChainContext context, DraftTimes* times) {
    auto& m = *impl_;
    m.settle_group();
    const bool tail = context == ChainContext::tail;
    if (tail && !(m.chain_capture && m.chain_valid && m.chain_at == m.next && m.chain_seq == m.active))
        throw std::logic_error("ds41 dspark chain: the tail context needs block 1 drafted at next() with set_chain_capture(true)");
    if (tail) m.chain_build_rings();
    // Block 2 runs the host-admitted chain form (no pinned count words, no device gate).
    return draft_impl(token, false, times, block_size, nullptr, nullptr, nullptr, nullptr, nullptr, block_size, tail);
}
std::vector<std::uint8_t> DeviceDrafter::ring(std::uint32_t s) const { return impl_->stage[s].ring.download(impl_->stream); }
void DeviceDrafter::set_sequences(std::uint32_t count) {
    auto& m = *impl_;
    if (count == 0U) throw std::invalid_argument("ds41 dspark: at least one sequence context");
    check(hipStreamSynchronize(m.stream), "sequences");
    if (m.active != 0U) select(0U);
    // P1-5: each context owns its own shortlist domain and extra-row buffers; do not drop shortlist when count > 1.
    m.parked.resize(1U);  // context 0 is the active one; contexts beyond `count` are dropped
    while (m.parked.size() < count) m.parked.push_back(m.fresh_context());
    check(hipStreamSynchronize(m.stream), "sequences");
    m.reserve_batch(count);
    if (memlog_on()) {
        const auto one = std::uint64_t{stages} * window * entry_bytes;
        memlog("sequence contexts", m.gtt_mark, one * (count - 1U));
    }
}
DeviceDrafter::Footprint DeviceDrafter::footprint(const Weights& w, std::uint32_t sequences, Options options) {
    // keep in step with Impl (its members and constructor) and Impl::fresh_context
    Footprint f;
    const auto q8 = [](const Q8WeightGrid& m) { return static_cast<std::uint64_t>(m.bytes.size()); };
    const auto f32 = [](std::span<const float> v) { return static_cast<std::uint64_t>(v.size()) * 4U; };
    const auto f16 = [](const F16Matrix& m) { return static_cast<std::uint64_t>(m.bits.size()) * 2U; };
    f.weights = q8(w.main_proj) + (options.shared_output.empty() ? q8(w.output) : 0U) + f32(w.main_norm) + f32(w.final_norm) + f32(w.confidence) + f16(w.transition_token_embedding) +
                f16(w.markov_head) + f16(w.token_embd);
    const std::uint64_t ec = std::min<std::uint64_t>(options.expert_count, max_experts);
    for (const auto& h : w.stage)
        f.weights += f16(h.hc_attn_fn) + f16(h.hc_ffn_fn) + f32(h.hc_attn_scale) + f32(h.hc_attn_base) + f32(h.hc_ffn_scale) + f32(h.hc_ffn_base) +
                     f32(h.attn_norm) + f32(h.ffn_norm) + f32(h.sinks) + f32(h.q_norm) + f32(h.kv_norm) + q8(h.q_a) + q8(h.q_b) + q8(h.kv) +
                     q8(h.out_a) + q8(h.out_b) + f32(h.router) + f32(h.bias) + f32(h.bias_image) +
                     (h.routed.gate.size() + h.routed.up.size() + h.routed.down.size()) * ec / max_experts +
                     h.shared.gate.size() + h.shared.up.size() + h.shared.down.size();
    using u64 = std::uint64_t;
    const u64 R = Impl::max_rows, B = block_size, K = top_k, slots = Impl::route_slots;
    u64 e4 = options.expert_count < max_experts ? 2U * B * hidden : u64{0}, e1 = 0;  // 4-byte and 1-byte elements of the scratch buffers
    e4 += R * main_width + 2U * R * hidden + 2U * (R * main_width / 32U) + 2U * R * head_dim + R * rope_dim + 1U;  // x_main .. zero
    e1 += R * main_width;                                                                                          // codes
    e4 += (B + 1U) + 2U * B * stream_width + 4U * B * mix_count + B * (mix_count + 1U) + 2U * B * hidden + 2U * B * q_rank + 2U * B * q_width +
          B * o_width + B * hidden + u64{max_keys} * head_dim + o_groups + (o_groups + 1U) + u64{o_groups} * B;      // tokens .. wo_entries
    e1 += B * entry_bytes;                                                                                         // block_entries
    e4 += B * max_experts + 2U * B * K + 2U * (B * K * inter / 32U) + 2U * (B * inter / 32U) + B * K * hidden + B * hidden + 1U + 2U + B;
    e1 += B * K * inter + B * inter;                                                                               // act / shared codes
    e4 += slots + (slots + 1U) + 3U * B * K + B;                                                                   // device routes
    e4 += B * vocab + 2U + 2U + B * markov_rank + 2U * u64{markov_blocks} + B;                                     // logits .. confidence_out
    if (const auto mk = markov_config(); mk.cand) {  // Impl::cand_head's buffers
        const u64 n = (vocab + 1U) / 2U, nb = (n + mc::kCh - 1U) / mc::kCh;
        e1 += mc::ws_bytes(static_cast<std::uint32_t>(nb), static_cast<std::uint32_t>(n), block_size) + 2U * mc::payload_bytes(mk.C, block_size, mk.H);
        e4 += 4U * u64{mk.H} + 2U * ((2U * u64{mk.C} + mk.H + 7U) / 8U);
    }
    f.scratch = 4U * e4 + e1;
    // Impl::chain_ring: STRIX_DS41_DSPARK_CHAIN2 != 0 with STRIX_DS41_DSPARK_CHAIN2_CTX=tail (allocated on first capture)
    if (const char* c = ::strix::levers::raw("STRIX_DS41_DSPARK_CHAIN2"), *x = ::strix::levers::raw("STRIX_DS41_DSPARK_CHAIN2_CTX");
        c && *c && std::string_view(c) != "0" && x && std::string_view(x) == "tail")
        f.scratch += chain_scratch_bytes;
    // Impl::reserve_batch: the batched forward's scratch, sized by set_sequences
    if (const auto bc = batch::parse_config(::strix::levers::raw("STRIX_DS41_DSPARK_BATCH_1PASS"),
                                            ::strix::levers::raw("STRIX_DS41_DSPARK_BATCH_LANES"),
                                            ::strix::levers::raw("STRIX_DS41_DSPARK_BATCH_WIDE"),
                                            options.default_batch_one_pass);
        bc.one_pass && std::min(sequences, bc.pass_lanes) >= 2U) {
        const auto lanes = std::min(sequences, bc.pass_lanes);
        f.scratch += batch::scratch_bytes(lanes);
        if (options.expert_count < max_experts) f.scratch += 2U * static_cast<u64>(lanes) * B * hidden * 4U;
    }
    // a context: the stage rings (extra vocabulary ids / head rows / logits are allocated lazily on first extra token)
    const u64 context = u64{stages} * window * entry_bytes;
    f.contexts = context * std::max<std::uint32_t>(sequences, 1U);
    return f;
}
std::uint32_t DeviceDrafter::sequences() const noexcept { return impl_->parked.empty() ? 1U : static_cast<std::uint32_t>(impl_->parked.size()); }
void DeviceDrafter::select(std::uint32_t sequence) {
    auto& m = *impl_;
    if (sequence >= sequences()) throw std::invalid_argument("ds41 dspark: no such sequence context");
    m.select_context(sequence);
}
DeviceDrafter::BatchStats DeviceDrafter::batch_stats() const noexcept { return impl_->bstats; }
std::uint32_t DeviceDrafter::selected() const noexcept { return impl_->active; }

std::vector<float> DeviceDrafter::main_rows(std::span<const float> main_hidden, std::uint32_t rows) {
    auto& m = *impl_;
    if (rows == 0U || rows > Impl::max_rows || main_hidden.size() != static_cast<std::size_t>(rows) * main_width)
        throw std::invalid_argument("ds41 dspark main rows geometry");
    m.x_main.upload(main_hidden.data(), main_hidden.size(), m.stream);
    m.q8_linear(m.main_proj, m.x_main.data, rows, m.proj.data);
    enqueue_rms_norm(m.proj.data, rows, hidden, m.main_norm.data, m.main_x.data, m.stream);
    return m.main_x.download(m.stream, static_cast<std::size_t>(rows) * hidden);
}
void DeviceDrafter::append(std::span<const float> main_x, std::uint32_t rows) {
    auto& m = *impl_;
    if (rows == 0U || rows > Impl::max_rows || main_x.size() != static_cast<std::size_t>(rows) * hidden)
        throw std::invalid_argument("ds41 dspark append geometry");
    m.main_x.upload(main_x.data(), main_x.size(), m.stream);
    m.append_device(m.main_x.data, rows);
    check(hipStreamSynchronize(m.stream), "append");
}
void DeviceDrafter::append_hidden(std::span<const float> main_hidden, std::uint32_t rows) {
    auto& m = *impl_;
    if (rows == 0U || rows > Impl::max_rows || main_hidden.size() != static_cast<std::size_t>(rows) * main_width)
        throw std::invalid_argument("ds41 dspark append geometry");
    m.x_main.upload(main_hidden.data(), main_hidden.size(), m.stream);
    m.q8_linear(m.main_proj, m.x_main.data, rows, m.proj.data);
    enqueue_rms_norm(m.proj.data, rows, hidden, m.main_norm.data, m.main_x.data, m.stream);
    m.append_device(m.main_x.data, rows);
    check(hipStreamSynchronize(m.stream), "append");
}

void DeviceDrafter::begin_group(void* producer) {
    auto& m = *impl_;
    if (m.group_open) throw std::logic_error("ds41 dspark: a preparation group is already open");
    if (!producer) {
        check(hipDeviceSynchronize(), "producer");
    } else if (as_stream(producer) != m.stream) {
        // The drafter's stream runs behind everything the producer has enqueued so far: a device-side dependency in
        // place of a host wait on the producer for every context.
        if (!m.group_event) check(hipEventCreateWithFlags(&m.group_event, hipEventDisableTiming), "group event");
        check(hipEventRecord(m.group_event, as_stream(producer)), "group producer event");
        check(hipStreamWaitEvent(m.stream, m.group_event, 0U), "group producer dependency");
    }
    m.group_open = true;
}
void DeviceDrafter::settle_group() { impl_->settle_group(); }
bool DeviceDrafter::group_open() const noexcept { return impl_->group_open; }
void DeviceDrafter::append_hidden_group(const float* main_hidden, std::uint32_t rows) {
    auto& m = *impl_;
    if (!m.group_open) throw std::logic_error("ds41 dspark: a grouped append outside a preparation group");
    if (rows == 0U || rows > Impl::max_rows || !main_hidden) throw std::invalid_argument("ds41 dspark append geometry");
    m.q8_linear(m.main_proj, main_hidden, rows, m.proj.data);
    enqueue_rms_norm(m.proj.data, rows, hidden, m.main_norm.data, m.main_x.data, m.stream);
    m.append_device(m.main_x.data, rows);  // RoPE rows from a lease; no wait
}

void DeviceDrafter::append_hidden_device(const float* main_hidden, std::uint32_t rows, void* stream) {
    auto& m = *impl_;
    if (rows == 0U || rows > Impl::max_rows || !main_hidden) throw std::invalid_argument("ds41 dspark append geometry");
    m.settle_group();
    if (!stream || as_stream(stream) == m.stream) {  // legacy null stream (or the drafter's own): the host waits
        if (stream) check(hipStreamSynchronize(as_stream(stream)), "producer");
        else check(hipDeviceSynchronize(), "producer");
        m.q8_linear(m.main_proj, main_hidden, rows, m.proj.data);
        enqueue_rms_norm(m.proj.data, rows, hidden, m.main_norm.data, m.main_x.data, m.stream);
        m.append_device(m.main_x.data, rows);
        check(hipStreamSynchronize(m.stream), "append");
        return;
    }
    // Device-side ordering in place of the two host waits (same kernels, same inputs, same order on the drafter's
    // stream, so the context bits are unchanged): the drafter's stream runs behind everything the producer enqueued so
    // far (the staged rows), and the producer's stream runs behind this append, so a later write of the staging rows
    // on the producer's stream (DeviceTapStaging::stage, SpecTailDrafter::stage) cannot overtake their reads. Work the
    // host enqueues next on the drafter's stream (the draft) is ordered after the append by the stream itself. The RoPE
    // rows' host vector is retired by its ring slot's event and the event pair by its own completion, so nothing here
    // waits on the host.
    auto& fence = m.append_fences[m.append_cursor];
    m.append_cursor = (m.append_cursor + 1U) % m.append_fences.size();
    if (!fence.producer) check(hipEventCreateWithFlags(&fence.producer, hipEventDisableTiming), "append event");
    if (!fence.done) check(hipEventCreateWithFlags(&fence.done, hipEventDisableTiming), "append event");
    if (fence.armed) {
        check(hipEventSynchronize(fence.done), "append event reuse");
        fence.armed = false;
    }
    check(hipEventRecord(fence.producer, as_stream(stream)), "append producer event");
    check(hipStreamWaitEvent(m.stream, fence.producer, 0U), "append producer dependency");
    try {
        m.q8_linear(m.main_proj, main_hidden, rows, m.proj.data);
        enqueue_rms_norm(m.proj.data, rows, hidden, m.main_norm.data, m.main_x.data, m.stream);
        m.append_device(m.main_x.data, rows);
        check(hipEventRecord(fence.done, m.stream), "append done event");
        fence.armed = true;
        check(hipStreamWaitEvent(as_stream(stream), fence.done, 0U), "append consumer dependency");
    } catch (...) {
        (void)hipStreamSynchronize(m.stream);  // retire `producer` and staged reads on any error
        fence.armed = false;
        throw;
    }
}

DeviceTapStaging::DeviceTapStaging(DeviceDrafter& drafter, std::uint32_t slots,
                                   std::size_t row_elements, void* target_stream)
    : drafter_(drafter), rows_(slots), row_elements_(row_elements), target_stream_(target_stream) {
    check(hipMalloc(reinterpret_cast<void**>(&buffer_), bytes(slots)), "tap staging");
}

DeviceTapStaging::~DeviceTapStaging() {
    if (target_stream_) (void)hipStreamSynchronize(as_stream(target_stream_));
    (void)hipFree(buffer_);
}

void DeviceTapStaging::stage(std::uint32_t slot, std::array<const float*, 3> taps, std::uint32_t first,
                            std::uint32_t count, void* stream) {
    if (count > capacity) throw std::invalid_argument("ds41 dspark: at most 128 tap rows per stage");
    if (count == 0U) return;
    // A group still reading the staged rows ends before any of them is rewritten.
    if (drafter_.group_open()) drafter_.settle_group();
    auto& rows = rows_.at(slot);
    if (count > capacity - rows) flush(slot);
    // A flush made target_stream_ wait for the drafter's reads of the staging rows (append_hidden_device); a write on
    // another stream waits for them on the host instead.
    if (stream != target_stream_ && target_stream_) check(hipStreamSynchronize(as_stream(target_stream_)), "staging reuse");
    const auto at = std::size_t{first} * row_elements_;
    auto* out = buffer_ + (std::size_t{slot} * capacity + rows) * main_width;
    enqueue_main_hidden(taps[0] + at, taps[1] + at, taps[2] + at, count, out, stream);
    if (stream != target_stream_) check(hipStreamSynchronize(as_stream(stream)), "seed rows");
    rows += count;
}

void DeviceTapStaging::flush(std::uint32_t slot) {
    auto& rows = rows_.at(slot);
    if (rows == 0U) return;
    drafter_.select(slot);
    drafter_.append_hidden_device(buffer_ + std::size_t{slot} * capacity * main_width, rows, target_stream_);
    rows = 0U;
}

void DeviceTapStaging::flush_group(std::span<const std::uint32_t> slots) {
    if (!drafter_.group_open()) drafter_.begin_group(target_stream_);
    const auto selected = drafter_.selected();
    for (const auto slot : slots) {
        auto& rows = rows_.at(slot);
        if (rows == 0U) continue;
        drafter_.select(slot);
        drafter_.append_hidden_group(buffer_ + std::size_t{slot} * capacity * main_width, rows);
        rows = 0U;  // enqueued: the context's position already counts them
    }
    drafter_.select(selected);
}

Draft DeviceDrafter::draft(std::uint32_t token, bool keep_logits, DraftTimes* times, std::uint32_t depth) {
    impl_->settle_group();
    auto& m = *impl_;
    std::uint32_t* counts = nullptr;
    if (m.device_gate()) {
        m.gate_counts.reserve(1U);
        counts = m.gate_counts.slot(0U);
    }
    const bool full_now = m.sl && token < vocab &&
                          m.sl->decide(token).head == ::strix::spec::dflash::shortlist::HeadKind::full;
    if (m.split_shortlist()) {  // two ranks over one shortlist domain: both must hold the same domain and decision
        std::uint64_t key = Impl::sl_digest_seed;
        m.sl_digest_lane(key, m.active, token, depth, full_now);
        m.sl_agree_check(key);
    }
    if (full_now) {  // shortlist: the full head now
        const Impl::FullHead full(m);
        return draft_impl(token, keep_logits, times, depth, nullptr, nullptr, nullptr, counts, nullptr);
    }
    return draft_impl(token, keep_logits, times, depth, nullptr, nullptr, nullptr, counts, nullptr);
}
DeviceDrafter::MarkovGateStats DeviceDrafter::markov_gate_stats() const noexcept { return impl_->gstats; }

std::vector<Draft> DeviceDrafter::draft_batch(std::span<const DraftRequest> requests) {
    if (requests.empty()) return {};
    auto& m = *impl_;
    m.settle_group();
    if ((m.world != 1U && !(m.world == 2U && m.shard_count < max_experts)) || requests.size() > sequences())
        throw std::invalid_argument("ds41 dspark independent draft batch geometry");
    const auto selected_before = selected();
    const auto count = requests.size();
    constexpr auto token_words = block_size + 1U;
    constexpr auto rope_words = std::size_t{block_size} * rope_dim;
    std::vector<std::uint32_t> tokens(count * token_words, noise_token);
    std::vector<float> rope(count * rope_words);
    std::vector<Draft> drafts(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& request = requests[i];
        if (request.sequence >= sequences() || request.token >= vocab || request.depth == 0U || request.depth > block_size)
            throw std::invalid_argument("ds41 dspark independent draft batch member");
    }
    if (m.batch_reply.count < count) {
        check(hipStreamSynchronize(m.stream), "draft batch growth");
        m.programs.clear();
        m.batch_tokens = Buffer<std::uint32_t>(count * token_words);
        m.batch_rope = Buffer<float>(count * rope_words);
        m.batch_reply = Buffer<Impl::DraftReply>(count);
        check(hipMemsetAsync(m.batch_reply.data, 0, count * sizeof(Impl::DraftReply), m.stream),
              "initialize batch draft replies");
    }
    // The schedule needs every lane's effective domain (shortlist or full fallback); the pass every lane's position and rings.
    std::vector<batch::LaneRequest> lane_requests(count);
    std::vector<Impl::LaneState> lane_states(count);
    std::vector<std::uint8_t> lane_full(count, 0U);
    const bool split_check = m.split_shortlist();
    std::uint64_t split_key = Impl::sl_digest_seed;
    for (std::size_t i = 0; i < count; ++i) {
        select(requests[i].sequence);
        tokens[i * token_words] = requests[i].token;
        tokens[(i + 1U) * token_words - 1U] = 0U;
        Impl::fill_rope(m.next, block_size, std::span(rope).subspan(i * rope_words, rope_words));
        const bool full_now =
            m.sl && requests[i].token < vocab &&
            m.sl->decide(requests[i].token).head == ::strix::spec::dflash::shortlist::HeadKind::full;
        lane_full[i] = static_cast<std::uint8_t>(full_now);
        if (split_check) m.sl_digest_lane(split_key, requests[i].sequence, requests[i].token, requests[i].depth, full_now);
        const std::uint32_t eff_core = full_now ? vocab : m.core;
        const std::uint32_t eff_extra = full_now ? 0U : static_cast<std::uint32_t>(m.extra_host.size());
        lane_requests[i] = {requests[i].sequence, requests[i].depth, eff_core, eff_extra};
        lane_states[i] = m.lane_state();
    }
    if (split_check) m.sl_agree_check(split_key);  // one digest exchange for every lane of the call
    const auto schedule = batch::plan(lane_requests, m.bcfg, batch::Eligibility{m.world, m.gpu_routes, m.bs ? m.bs->lanes : 0U, m.shard_count < max_experts});
    m.bstats.reason = schedule.reason;
    // Device-admitted candidate chains: lane i's counts in pinned slot i, tested once after the replies' wait.
    const bool counts_on = m.device_gate();
    if (schedule.batched && m.world == 2U && m.mcfg.cand) {
        std::size_t width = 0;
        for (const auto& pass : schedule.passes)
            if (pass.lanes.size() >= 2U && pass.lanes.size() <= 4U) width = std::max(width, pass.lanes.size());
        m.gate_counts.reserve(width);
        const auto bytes = width * mc::payload_bytes(m.mcfg.C, block_size, m.mcfg.H);
        for (auto& pay : m.cs.pay)
            if (pay.count < bytes) pay = Buffer<unsigned char>(bytes);
    }
    if (counts_on) m.gate_counts.reserve(count);
    std::vector<std::uint8_t> gated(count, 0U);
    const auto slot = [&](std::size_t i) { return counts_on ? m.gate_counts.slot(i) : nullptr; };
    const auto run_single = [&](std::size_t i, std::uint32_t* cnt, bool* g) {
        std::optional<Impl::FullHead> full_scope;
        if (lane_full[i] != 0U) full_scope.emplace(m);
        return draft_impl(requests[i].token, false, nullptr, requests[i].depth, m.batch_tokens.data + i * token_words,
                          m.batch_rope.data + i * rope_words, m.batch_reply.data + i, cnt, g);
    };
    try {
        m.batch_tokens.upload(tokens.data(), tokens.size(), m.stream);
        m.batch_rope.upload(rope.data(), rope.size(), m.stream);
        if (schedule.batched) {
            std::vector<std::uint32_t> candidates(count, 0U);
            for (const auto& pass : schedule.passes) {
                if (pass.single()) {  // one lane alone (a trailing pass): the single draft, the serial loop's own call
                    const std::size_t i = pass.lanes.front().request;
                    select(requests[i].sequence);
                    bool g = false;
                    const auto single = run_single(i, slot(i), &g);
                    gated[i] = static_cast<std::uint8_t>(g);
                    candidates[i] = single.candidates[0];
                    ++m.bstats.single_passes;
                    continue;
                }
                m.draft_pass(pass, lane_states, lane_full, m.batch_tokens.data, m.batch_rope.data, m.batch_reply.data, candidates, gated, counts_on);
            }
            for (std::size_t i = 0; i < count; ++i) std::fill_n(drafts[i].candidates.begin(), requests[i].depth, candidates[i]);
            ++m.bstats.batched_calls;
            m.bstats.passes += schedule.passes.size();
            m.bstats.lanes += count;
        } else {
            for (std::size_t i = 0; i < count; ++i) {
                select(requests[i].sequence);
                bool g = false;
                drafts[i] = run_single(i, slot(i), &g);
                gated[i] = static_cast<std::uint8_t>(g);
            }
            ++m.bstats.serial_calls;
        }
        auto replies = m.batch_reply.download(m.stream, count);
        // A refused device-admitted chain (a nonfinite head logit): that lane again as one host-form draft from its staged
        // inputs (a refused chain writes no token, so they are intact), which runs the full chain as the host form does.
        bool redone = false;
        for (std::size_t i = 0; i < count; ++i) {
            if (gated[i] == 0U || m.gate_counts.admitted(i, requests[i].depth, m.mcfg.C)) continue;
            select(requests[i].sequence);
            (void)run_single(i, nullptr, nullptr);
            ++m.gstats.refused;
            redone = true;
        }
        if (redone) replies = m.batch_reply.download(m.stream, count);
        for (std::size_t i = 0; i < count; ++i) {
            std::copy_n(replies[i].tokens.begin(), requests[i].depth + 1U, drafts[i].tokens.begin());
            std::copy_n(replies[i].confidence.begin(), requests[i].depth, drafts[i].confidence.begin());
        }
    } catch (...) {
        (void)hipStreamSynchronize(m.stream);
        select(selected_before);
        throw;
    }
    select(selected_before);
    return drafts;
}

Draft DeviceDrafter::draft_impl(std::uint32_t token, bool keep_logits, DraftTimes* times, std::uint32_t depth,
                                const std::uint32_t* batch_tokens, const float* batch_rope, void* batch_reply, std::uint32_t* counts,
                                bool* gated_out, std::uint64_t offset, bool tail) {
    using clock = std::chrono::steady_clock;
    auto& m = *impl_;
    constexpr std::uint32_t rows = block_size;
    if (token >= vocab) throw std::invalid_argument("ds41 dspark draft token");
    if (depth == 0U || depth > rows || (keep_logits && depth != rows))
        throw std::invalid_argument("ds41 dspark draft depth");
    if ((offset != 0U || tail) && (batch_reply || offset >= window)) throw std::invalid_argument("ds41 dspark chained block geometry");
    const auto start = clock::now();
    // A chained block (offset > 0) reads the ring's positions [oldest, next) (ring) or, through the scratch rings,
    // [oldest, first) (tail); offset 0 is the usual draft: first = next.
    const std::uint64_t first = m.next + offset, oldest = std::max(first > window ? first - window : std::uint64_t{0}, m.start);
    const auto ring_keys = static_cast<std::uint32_t>(tail ? first - oldest : (m.next > oldest ? m.next - oldest : 0U));
    const bool capture = m.chain_capture && offset == 0U && !batch_reply;
    if (capture) {
        m.chain_valid = false;
        m.chain_built = false;
    }
    std::uint32_t block_tokens[block_size + 1U] = {token, noise_token, noise_token, noise_token, noise_token, 0U};
    std::array<float, block_size * rope_dim> draft_rope;
    if (batch_reply) {
        check(hipMemcpyAsync(m.tokens.data, batch_tokens, sizeof(block_tokens), hipMemcpyDeviceToDevice, m.stream),
              "batch draft token staging");
        check(hipMemcpyAsync(m.rope_table.data, batch_rope, std::size_t{rows} * rope_dim * sizeof(float),
                             hipMemcpyDeviceToDevice, m.stream), "batch draft rope staging");
    } else {
        m.tokens.upload(block_tokens, block_size + 1U, m.stream);
        // Like block_tokens, private until the reply wait. No shared upload
        // buffer to fence before queuing the next rotary table.
        Impl::fill_rope(first, rows, draft_rope);
        m.rope_table.upload(draft_rope.data(), draft_rope.size(), m.stream);
    }
    const float* pre = m.identity.data;
    Draft out;
    auto stage_start = clock::now();
    for (std::uint32_t si = 0; si < stages; ++si) {
        auto& s = m.stage[si];
        std::uint8_t* const entries = capture ? m.chain_entries(si) : m.block_entries.data;  // capture: kept for block 2
        m.submit(Impl::Part::query, rows, 0U, si, capture, 0U, [&] {
            if (si == 0U) enqueue_embed_block(m.token_embd, m.tokens.data, rows, m.streams.data, m.stream);
            enqueue_hc_mixes(m.streams.data, rows, s.hc_attn_fn.data, s.hc_attn_scale.data, s.hc_attn_base.data, m.mix_scratch.data, m.attn_mix.data,
                             m.stream);
            enqueue_hc_pre(m.streams.data, rows, pre, mix_count, m.x.data, m.stream);
            enqueue_rms_norm(m.x.data, rows, hidden, s.attn_norm.data, m.xn.data, m.stream);
            // Reuse the A8 staging of m.xn for both q_a and kv (EXACT: identical operands and products).
            enqueue_quantize_a8(m.xn.data, hidden, rows, m.codes.data, m.deltas.data, m.sums.data, m.stream);
            m.q8_linear_staged(s.q_a, rows, m.qa.data);
            m.q8_linear_staged(s.kv, rows, m.kv.data);
            enqueue_rms_norm(m.qa.data, rows, q_rank, s.q_norm.data, m.qan.data, m.stream);
            m.q8_linear(s.q_b, m.qan.data, rows, m.q.data);
            enqueue_rope(m.q.data, rows, q_width, head_dim, m.rope_table.data, false, m.stream);
            m.kv_entries_from_kv(s, rows, first, entries);
        });
        enqueue_block_attention(m.q.data, rows, tail ? m.chain_ring[si].data : s.ring.data, ring_keys, oldest, entries, s.sinks.data,
                                m.key_scratch.data, m.o.data, m.stream);
        m.submit_output(m, rows, 0U, si, 0U, [&] {
            enqueue_rope(m.o.data, rows, q_width, head_dim, m.rope_table.data, true, m.stream);
            m.output_projection(s, m.y.data);
            enqueue_hc_post(m.y.data, m.streams.data, rows, m.attn_mix.data, m.streams2.data, m.stream);
            enqueue_hc_mixes(m.streams2.data, rows, s.hc_ffn_fn.data, s.hc_ffn_scale.data, s.hc_ffn_base.data, m.mix_scratch.data, m.ffn_mix.data,
                             m.stream);
            enqueue_hc_pre(m.streams2.data, rows, m.attn_mix.data, mix_count, m.x.data, m.stream);
            enqueue_rms_norm(m.x.data, rows, hidden, s.ffn_norm.data, m.xn.data, m.stream);
            m.moe(s, m.xn.data, m.y.data);
        });
        pre = m.graph_enabled() ? m.ffn_mix.data : m.pre_mix.data;
        if (keep_logits) out.stage_out[si] = m.streams.download(m.stream);
        if (times) {
            check(hipStreamSynchronize(m.stream), "stage");
            const auto now = clock::now();
            times->stages_ms[si] = std::chrono::duration<double, std::milli>(now - stage_start).count();
            stage_start = now;
        }
    }
    const auto head_start = clock::now();
    // Head: hc_pre with the last stage's FFN pre coefficients, final norm, target output head, Markov chain.
    const bool gated = m.head(depth, pre, counts);
    if (gated_out) *gated_out = gated;
    if (auto* reply = static_cast<Impl::DraftReply*>(batch_reply)) {
        auto* storage = reinterpret_cast<std::byte*>(reply);
        check(hipMemcpyAsync(storage + offsetof(Impl::DraftReply, tokens), m.tokens.data,
                             (depth + 1U) * sizeof(std::uint32_t), hipMemcpyDeviceToDevice, m.stream),
              "batch draft token reply");
        check(hipMemcpyAsync(storage + offsetof(Impl::DraftReply, confidence), m.confidence_out.data,
                             depth * sizeof(float), hipMemcpyDeviceToDevice, m.stream), "batch draft confidence reply");
    } else if (m.draft_reply) {
        const auto received = m.draft_reply->receive(m.stream, [&](auto& frame, auto copy) {
            copy(std::span(frame.tokens).first(depth + 1U), m.tokens.data, "draft tokens readback");
            copy(std::span(frame.confidence).first(depth), m.confidence_out.data, "draft confidence readback");
        }, "draft reply completion");
        std::copy_n(received.tokens.begin(), depth + 1U, out.tokens.begin());
        std::copy_n(received.confidence.begin(), depth, out.confidence.begin());
    } else {
        const auto tokens = m.tokens.download(m.stream, depth + 1U);
        const auto conf = m.confidence_out.download(m.stream, depth);
        std::copy(tokens.begin(), tokens.end(), out.tokens.begin());
        std::copy(conf.begin(), conf.end(), out.confidence.begin());
    }
    // Device-admitted chain of a draft that read its own reply (above, after the stream's wait): a refused chain is
    // redone over the same resident logits with the full chain and read again (a batch reply is tested by draft_batch).
    if (gated && !batch_reply && !gate::admitted(counts, counts + block_size, depth, m.mcfg.C)) {
        m.redo_chain(depth, m.own_io());
        const auto tokens = m.tokens.download(m.stream, depth + 1U);
        const auto conf = m.confidence_out.download(m.stream, depth);
        std::copy(tokens.begin(), tokens.end(), out.tokens.begin());
        std::copy(conf.begin(), conf.end(), out.confidence.begin());
    }
    const auto local = m.local_rows();
    std::fill_n(out.candidates.begin(), depth, local.core_count + local.extra_count);
    if (keep_logits) {
        // This rank's rows (all rows with one rank), core part then extras.
        const auto cc = local.core_count, ec = local.extra_count, size = cc + ec;
        const auto core_logits = m.logits.download(m.stream, static_cast<std::size_t>(rows) * cc);
        const auto extra_logits = ec != 0U ? m.logits_extra.download(m.stream, static_cast<std::size_t>(rows) * ec) : std::vector<float>{};
        out.logits.resize(static_cast<std::size_t>(rows) * size);
        for (std::uint32_t r = 0; r < rows; ++r) {
            std::copy_n(core_logits.begin() + static_cast<std::ptrdiff_t>(r) * cc, cc, out.logits.begin() + static_cast<std::ptrdiff_t>(r) * size);
            std::copy_n(extra_logits.begin() + static_cast<std::ptrdiff_t>(r) * ec, ec,
                        out.logits.begin() + static_cast<std::ptrdiff_t>(r) * size + cc);
        }
        out.head_in = m.x.download(m.stream, static_cast<std::size_t>(rows) * hidden);
        out.markov = m.markov.download(m.stream);
    }
    if (times) {
        const auto end = clock::now();
        times->head_ms = std::chrono::duration<double, std::milli>(end - head_start).count();
        times->total_ms = std::chrono::duration<double, std::milli>(end - start).count();
    }
    if (capture) {
        m.chain_valid = true;
        m.chain_at = m.next;
        m.chain_seq = m.active;
    }
    return out;
}

} // namespace strix::ds41::dspark
