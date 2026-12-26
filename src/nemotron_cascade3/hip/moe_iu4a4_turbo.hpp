#pragma once
// Opt-in `--profile turbo` IU4 (v_wmma_i32_16x16x16_iu4, 118.8 TOPS 16-clk W4A4) adapter for
// Cascade-3-30B-A3B Routed MoE Experts (Carbon Rank #5).
//
// Contract: cascade3-moe-iu4a4-turbo-v1 (reuses strix::core::iu4a4_rot & strix::core::iu4a4_dense directly).
// Zero kernel duplication:
//   - Rotated W4A4 quantization / FWHT-128 / Abel-summed group-32 dot: core/iu4a4_rot.hpp
//   - Grouped IU4 WMMA GEMM mainloop & row quantiser: core/iu4a4_dense.hpp
//   - Matches moe_core/grouped_iu4a4_csr.hpp step_index() and GroupCta contract; binds directly with
//     PlainOut / Relu2Out because Cascade-3 MoE is UNARY ReLU^2 (no gate_proj, no paired SwiGLU columns).
//
// Cascade-3 shape alignment (fwht128 requires K % 128 == 0):
//   - experts_up:   K = 2688 = 21 * 128 (exact for fwht128), N = 1856 = 116 * 16 (exact for WMMA)
//   - experts_down: K = 1856 (1856 % 128 == 64) -> zero-padded to K_pad = 1920 = 15 * 128 (+3.45%)
//                   Orthogonality of fwht128 preserves dot(R(x_pad), R(w_pad)) == dot(x, w) in exact math.
//   - TP2 mode:     Run under MoeParallelMode::ep_experts (64 full experts/rank) so K stays 1856 -> 1920.
//
// Quality profile:
//   - Strictly opt-in (`--profile turbo`) for Routed MoE FFNs ONLY.
//   - Keep dense Mamba-2 (in_proj/out_proj) and Attention (qkv_proj/o_proj) in lossless W4A16 FP16 WMMA.

#include "core/iu4a4_rot.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__HIPCC__)
#include "core/iu4a4_dense.hpp"
#include "engine_internal.hpp"
#include "strix/hip/legacy_launch.hpp"
#include <hip/hip_runtime.h>
#endif

#if defined(__HIPCC__)
#define STRIX_C3_TURBO_HD __host__ __device__
#else
#define STRIX_C3_TURBO_HD
#endif

namespace strix::nemotron_cascade3::moe_iu4a4_turbo {

namespace rot = strix::core::iu4a4_rot;

inline constexpr const char* kContractIdentity = "cascade3-moe-iu4a4-turbo-v1";

// Cascade-3-30B-A3B routed MoE geometry (matches config.hpp / models/nemotron-labs-cascade-3-30b-a3b.toml).
inline constexpr unsigned kHidden = 2688U;
inline constexpr unsigned kMoeIntermediate = 1856U;
inline constexpr unsigned kMoeIntermediatePadded = 1920U;
inline constexpr unsigned kSharedIntermediate = 3712U;
inline constexpr unsigned kNumRoutedExperts = 128U;
inline constexpr unsigned kTopK = 6U;
inline constexpr unsigned kTileRows = 128U;  // Matches iu4a4_dense::kCtaTilesM * 16U

static_assert(kHidden % rot::kBlock == 0U, "Cascade-3 hidden (2688) must be an exact multiple of 128");
static_assert(kSharedIntermediate % rot::kBlock == 0U, "Cascade-3 shared intermediate (3712) must be an exact multiple of 128");
static_assert(kMoeIntermediate % 16U == 0U, "Cascade-3 MoE intermediate (1856) must be an exact multiple of 16");
static_assert(kMoeIntermediate % rot::kBlock == 64U, "Cascade-3 MoE intermediate (1856) requires +64 zero-pad to 1920");
static_assert(kMoeIntermediatePadded % rot::kBlock == 0U, "Padded MoE intermediate (1920) must be an exact multiple of 128");

// --- Host + device shape alignment & layout helpers ---

[[nodiscard]] STRIX_C3_TURBO_HD constexpr unsigned pad_to_block128(unsigned k) noexcept {
    return ((k + rot::kBlock - 1U) / rot::kBlock) * rot::kBlock;
}

[[nodiscard]] STRIX_C3_TURBO_HD constexpr bool needs_block128_pad(unsigned k) noexcept {
    return (k % rot::kBlock) != 0U;
}

[[nodiscard]] STRIX_C3_TURBO_HD constexpr double pad_ratio(unsigned k) noexcept {
    return k == 0U ? 0.0 : static_cast<double>(pad_to_block128(k)) / static_cast<double>(k);
}

[[nodiscard]] STRIX_C3_TURBO_HD constexpr unsigned padded_rows(unsigned rows) noexcept {
    return (rows + 15U) & ~15U;
}

[[nodiscard]] STRIX_C3_TURBO_HD constexpr bool supported_shape(unsigned hidden, unsigned intermediate) noexcept {
    return rot::dense_shape(hidden, intermediate) && rot::dense_shape(pad_to_block128(intermediate), hidden);
}

static_assert(pad_to_block128(kHidden) == kHidden);
static_assert(pad_to_block128(kMoeIntermediate) == kMoeIntermediatePadded);
static_assert(pad_to_block128(kSharedIntermediate) == kSharedIntermediate);
static_assert(!needs_block128_pad(kHidden));
static_assert(needs_block128_pad(kMoeIntermediate));
static_assert(supported_shape(kHidden, kMoeIntermediate));

[[nodiscard]] STRIX_C3_TURBO_HD constexpr std::size_t align256(std::size_t n) noexcept {
    return (n + 255U) & ~std::size_t{255U};
}

// Identical to strix::core::iu4a4_dense::step_index / grouped_iu4a4_csr::step_index.
[[nodiscard]] STRIX_C3_TURBO_HD constexpr std::size_t step_index(unsigned b, unsigned n, unsigned outputs) noexcept {
    return ((std::size_t{b} * (outputs / 16U) + n / 16U) * 2U + (n % 2U)) * 8U + (n % 16U) / 2U;
}

[[nodiscard]] STRIX_C3_TURBO_HD constexpr std::size_t weight_code_bytes(unsigned padded_in, unsigned n) noexcept {
    return std::size_t{n} * padded_in / 2U;
}

[[nodiscard]] STRIX_C3_TURBO_HD constexpr std::size_t weight_step_count(unsigned padded_in, unsigned n) noexcept {
    return std::size_t{n} * (padded_in / rot::kBlock);
}

[[nodiscard]] STRIX_C3_TURBO_HD constexpr std::size_t weight_step_bytes(unsigned padded_in, unsigned n) noexcept {
    return weight_step_count(padded_in, n) * sizeof(float);
}

[[nodiscard]] STRIX_C3_TURBO_HD constexpr std::size_t act_code_bytes(unsigned rows, unsigned padded_in) noexcept {
    return std::size_t{padded_rows(rows)} * padded_in / 2U;
}

[[nodiscard]] STRIX_C3_TURBO_HD constexpr std::size_t act_u_bytes(unsigned rows, unsigned padded_in) noexcept {
    return std::size_t{padded_rows(rows)} * (padded_in / rot::kBlock) * sizeof(std::uint32_t);
}

[[nodiscard]] STRIX_C3_TURBO_HD constexpr std::size_t act_base_bytes(unsigned rows) noexcept {
    return std::size_t{padded_rows(rows)} * sizeof(float);
}

[[nodiscard]] STRIX_C3_TURBO_HD inline float relu2(float v) noexcept {
    return v > 0.0f ? (v * v) : 0.0f;
}

// Workspace byte layout (256B-aligned slices) for one routed MoE layer pass.
struct TurboMoeWorkspaceLayout {
    std::size_t token_codes = 0U;
    std::size_t token_u = 0U;
    std::size_t token_base = 0U;
    std::size_t h_pad_f32 = 0U;
    std::size_t inner_codes = 0U;
    std::size_t inner_u = 0U;
    std::size_t inner_base = 0U;
    std::size_t total_bytes = 0U;
};

[[nodiscard]] STRIX_C3_TURBO_HD constexpr TurboMoeWorkspaceLayout compute_workspace_layout(
    unsigned rows, unsigned max_slots, unsigned hidden, unsigned intermediate) noexcept {
    const unsigned inter_pad = pad_to_block128(intermediate);
    TurboMoeWorkspaceLayout l{};
    std::size_t at = 0U;
    const auto take = [&](std::size_t bytes) constexpr noexcept {
        const std::size_t off = at;
        at += align256(bytes);
        return off;
    };
    l.token_codes = take(act_code_bytes(rows, hidden));
    l.token_u = take(act_u_bytes(rows, hidden));
    l.token_base = take(act_base_bytes(rows));
    l.h_pad_f32 = take(std::size_t{max_slots} * inter_pad * sizeof(float));
    l.inner_codes = take(act_code_bytes(max_slots, inter_pad));
    l.inner_u = take(act_u_bytes(max_slots, inter_pad));
    l.inner_base = take(act_base_bytes(max_slots));
    l.total_bytes = at;
    return l;
}

// --- Host-callable padding, requantization, and reference oracle helpers ---

inline void zero_pad_row(const float* src, unsigned src_k, float* dst, unsigned dst_k) {
    for (unsigned k = 0U; k < src_k; ++k) dst[k] = src[k];
    for (unsigned k = src_k; k < dst_k; ++k) dst[k] = 0.0f;
}

// Zero-pads a single activation row from `src_in` -> `padded_in` and delegates to iu4a4_rot::quantise_row.
// `work` must hold `padded_in` floats; `codes` holds `padded_in` int8 codes; `u` holds `padded_in / 32` uint8 scales.
inline float quantise_activation_padded(const float* src, unsigned src_in, unsigned padded_in,
                                        float* work, std::int8_t* codes, std::uint8_t* u) {
    zero_pad_row(src, src_in, work, padded_in);
    return rot::quantise_row(work, padded_in, codes, u);
}

// Load-time host builder for one expert matrix [n, src_in] zero-padded to [n, pad_to_block128(src_in)].
// Delegates directly to iu4a4_rot::requantise_values. `codes` must be zero-initialized (weight_code_bytes).
template <class RowFn>
inline void build_expert_matrix_padded(const RowFn& row, unsigned src_in, unsigned n,
                                       rot::WeightRule rule, std::uint8_t* codes, float* steps) {
    const unsigned padded_in = pad_to_block128(src_in);
    std::vector<float> buf(padded_in, 0.0f);
    for (unsigned c = 0U; c < n; ++c) {
        row(c, buf.data());
        for (unsigned k = src_in; k < padded_in; ++k) buf[k] = 0.0f;
        for (unsigned b = 0U; b < padded_in / rot::kBlock; ++b) {
            const float* block = buf.data() + std::size_t{b} * rot::kBlock;
            steps[step_index(b, c, n)] = rot::requantise_values(
                [block](unsigned i) { return block[i]; }, b, c, n, codes, rule);
        }
    }
}

// Host reference dot product matching iu4a4_rot::dot with the staged step_index() layout of iu4a4_dense::grouped_gemm.
[[nodiscard]] inline float dot_ref(const std::int8_t* acodes, const std::uint8_t* u, float base,
                                   const std::uint8_t* wcodes, const float* wsteps,
                                   unsigned padded_in, unsigned n, unsigned col) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    std::int32_t c = 0;
    float acc = 0.0f;
    for (unsigned b = 0U; b < padded_in / rot::kBlock; ++b) {
        const rot::BlockCoef bc = rot::block_coef(u + b * rot::kGroupsPerBlock);
        std::int32_t t = bc.lead * c;
        for (unsigned g = 0U; g < rot::kGroupsPerBlock; ++g) {
            for (unsigned i = 0U; i < rot::kGroupA; ++i) {
                const unsigned k = b * rot::kBlock + g * rot::kGroupA + i;
                c += int{acodes[k]} * rot::pack_code(wcodes, k, col, n);
            }
            t += bc.e[g] * c;
        }
        acc = ::fmaf(static_cast<float>(t), wsteps[step_index(b, col, n)], acc);
    }
    return acc * base;
}

#if defined(__HIPCC__)

namespace dense = strix::core::iu4a4_dense;
using strix::nemotron_cascade3::hip_detail::MoeTileDesc;

static_assert(kTileRows == dense::kCtaTilesM * 16U, "Cascade-3 MoeTileDesc row height must match iu4a4_dense");

// Resident rotated W4A4 image for one Cascade-3 MoE layer's local routed expert bank.
struct TurboMoeImage {
    const std::uint8_t* up_codes = nullptr;    // [num_experts] * weight_code_bytes(hidden, inter)
    const float* up_steps = nullptr;           // [num_experts] * weight_step_count(hidden, inter)
    const std::uint8_t* down_codes = nullptr;  // [num_experts] * weight_code_bytes(inter_pad, hidden)
    const float* down_steps = nullptr;         // [num_experts] * weight_step_count(inter_pad, hidden)
    std::uint32_t num_experts = 0U;
    std::uint32_t hidden = kHidden;
    std::uint32_t inter = kMoeIntermediate;
    std::uint32_t inter_padded = kMoeIntermediatePadded;
};

struct TurboMoeWorkspace {
    std::uint8_t* base = nullptr;  // 256B-aligned device buffer >= compute_workspace_layout(...).total_bytes
    std::size_t bytes = 0U;
};

// Unary ReLU^2 epilogue for iu4a4_dense::enqueue_grouped_gemm (PlainOut path, zero kernel duplication).
struct Relu2Out : dense::PlainOut {
    __device__ __forceinline__ float round(float v) const noexcept {
        return v > 0.0f ? (v * v) : 0.0f;
    }
};

// GroupCta source adapter for Cascade-3 experts_up (gathers prompt rows via d_sorted_tok_idx).
struct GatherUpSource {
    const std::uint8_t* codes = nullptr;
    const float* steps = nullptr;
    std::size_t code_stride = 0U;
    std::size_t step_stride = 0U;
    const MoeTileDesc* tiles = nullptr;
    const std::uint32_t* d_num_tiles = nullptr;
    const std::uint32_t* sorted_tok_idx = nullptr;
    float* h_pad_out = nullptr;
    std::size_t h_pad_stride = 0U;
    unsigned in = 0U;
    unsigned n = 0U;
    unsigned num_tiles_bound = 0U;
    unsigned num_experts = 0U;

    __device__ __forceinline__ bool active(unsigned t) const noexcept {
        const unsigned count = d_num_tiles ? *d_num_tiles : num_tiles_bound;
        return t < count;
    }

    __device__ __forceinline__ dense::GroupCta bind(unsigned t) const noexcept {
        const MoeTileDesc td = tiles[t];
        if (td.local_expert >= num_experts || td.row_cnt == 0U) return {};
        dense::Weights w{
            codes + std::size_t{td.local_expert} * code_stride,
            steps + std::size_t{td.local_expert} * step_stride,
            in,
            n,
        };
        return dense::GroupCta{
            w,
            sorted_tok_idx,
            td.row_off,
            td.row_cnt,
            h_pad_out + std::size_t{td.row_off} * h_pad_stride,
            h_pad_stride,
            nullptr,
        };
    }
};

// GroupCta source adapter for Cascade-3 experts_down (reads sequential h_pad rows, writes d_moe_down_f32).
struct SeqDownSource {
    const std::uint8_t* codes = nullptr;
    const float* steps = nullptr;
    std::size_t code_stride = 0U;
    std::size_t step_stride = 0U;
    const MoeTileDesc* tiles = nullptr;
    const std::uint32_t* d_num_tiles = nullptr;
    float* down_out = nullptr;
    std::size_t down_stride = 0U;
    unsigned in = 0U;
    unsigned n = 0U;
    unsigned num_tiles_bound = 0U;
    unsigned num_experts = 0U;

    __device__ __forceinline__ bool active(unsigned t) const noexcept {
        const unsigned count = d_num_tiles ? *d_num_tiles : num_tiles_bound;
        return t < count;
    }

    __device__ __forceinline__ dense::GroupCta bind(unsigned t) const noexcept {
        const MoeTileDesc td = tiles[t];
        if (td.local_expert >= num_experts || td.row_cnt == 0U) return {};
        dense::Weights w{
            codes + std::size_t{td.local_expert} * code_stride,
            steps + std::size_t{td.local_expert} * step_stride,
            in,
            n,
        };
        return dense::GroupCta{
            w,
            nullptr,
            td.row_off,
            td.row_cnt,
            down_out + std::size_t{td.row_off} * down_stride,
            down_stride,
            nullptr,
        };
    }
};

// Zeroes the tail columns [inter, inter_padded) of h_pad_f32 (64 floats/row for Cascade-3: 1856 -> 1920).
__global__ __launch_bounds__(256) inline void zero_pad_h_tail_kernel(
    float* __restrict__ h_pad, std::uint32_t rows, std::uint32_t inter, std::uint32_t inter_padded) {
    const std::uint32_t tail = inter_padded - inter;
    const std::size_t total = std::size_t{rows} * tail;
    const std::size_t idx = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::uint32_t r = static_cast<std::uint32_t>(idx / tail);
    const std::uint32_t c = inter + static_cast<std::uint32_t>(idx % tail);
    h_pad[std::size_t{r} * inter_padded + c] = 0.0f;
}

// Opt-in TURBO entry point: drop-in replacement for Cascade-3 routed MoE experts_up + experts_down.
// Reuses core/iu4a4_dense::enqueue_quantise_rows and enqueue_grouped_gemm with zero kernel duplication.
// Output d_moe_down_f32 has shape [local_slots, image.hidden] in sorted-slot order, matching
// engine_prefill.hip's moe_gather_weighted_add_kernel directly.
inline hipError_t launch_cascade3_moe_iu4a4_turbo(
    const TurboMoeImage& image,
    const float* d_normed_f32,
    const std::uint32_t* d_sorted_tok_idx,
    const MoeTileDesc* d_moe_tiles,
    const std::uint32_t* d_num_tiles,
    std::uint32_t rows,
    std::uint32_t local_slots,
    std::uint32_t num_tiles,
    std::uint32_t moe_bm,
    TurboMoeWorkspace ws,
    float* d_moe_down_f32,
    hipStream_t stream) {
    if (rows == 0U || local_slots == 0U || num_tiles == 0U) return hipSuccess;
    if (!image.up_codes || !image.up_steps || !image.down_codes || !image.down_steps ||
        !d_normed_f32 || !d_sorted_tok_idx || !d_moe_tiles || !d_moe_down_f32 || !ws.base) {
        return hipErrorInvalidValue;
    }
    if (reinterpret_cast<std::uintptr_t>(ws.base) % 256U != 0U) return hipErrorInvalidValue;
    const unsigned inter_pad = pad_to_block128(image.inter);
    if (image.inter_padded != inter_pad || !supported_shape(image.hidden, image.inter)) {
        return hipErrorInvalidValue;
    }
    if (!dense::grouped_supported(image.hidden, image.inter, false, num_tiles, moe_bm) ||
        !dense::grouped_supported(inter_pad, image.hidden, false, num_tiles, moe_bm)) {
        return hipErrorInvalidValue;
    }
    const TurboMoeWorkspaceLayout layout = compute_workspace_layout(rows, local_slots, image.hidden, image.inter);
    if (ws.bytes < layout.total_bytes) return hipErrorInvalidValue;

    const dense::Act tokens{
        ws.base + layout.token_codes,
        reinterpret_cast<std::uint32_t*>(ws.base + layout.token_u),
        reinterpret_cast<float*>(ws.base + layout.token_base),
        rows,
        image.hidden,
    };
    auto* h_pad = reinterpret_cast<float*>(ws.base + layout.h_pad_f32);
    const dense::Act inner{
        ws.base + layout.inner_codes,
        reinterpret_cast<std::uint32_t*>(ws.base + layout.inner_u),
        reinterpret_cast<float*>(ws.base + layout.inner_base),
        local_slots,
        inter_pad,
    };

    // 1. Quantise prompt rows [rows, H] -> rotated IU4 row-major activation image (H=2688=21*128).
    dense::enqueue_quantise_rows(d_normed_f32, image.hidden, tokens, stream);
    if (const hipError_t e = hipGetLastError(); e != hipSuccess) return e;

    // 2. Grouped MoE experts_up [N=1856, K=2688] with fused unary ReLU^2 epilogue -> h_pad [slots, 1920].
    GatherUpSource up_src{};
    up_src.codes = image.up_codes;
    up_src.steps = image.up_steps;
    up_src.code_stride = weight_code_bytes(image.hidden, image.inter);
    up_src.step_stride = weight_step_count(image.hidden, image.inter);
    up_src.tiles = d_moe_tiles;
    up_src.d_num_tiles = d_num_tiles;
    up_src.sorted_tok_idx = d_sorted_tok_idx;
    up_src.h_pad_out = h_pad;
    up_src.h_pad_stride = inter_pad;
    up_src.in = image.hidden;
    up_src.n = image.inter;
    up_src.num_tiles_bound = num_tiles;
    up_src.num_experts = image.num_experts;
    dense::enqueue_grouped_gemm(up_src, num_tiles, moe_bm, image.inter, tokens, stream, Relu2Out{});
    if (const hipError_t e = hipGetLastError(); e != hipSuccess) return e;

    // 3. Zero-pad tail columns [1856, 1920) of h_pad so fwht128 sees exact zeros.
    if (inter_pad > image.inter) {
        const std::size_t tail_elems = std::size_t{local_slots} * (inter_pad - image.inter);
        const dim3 z_grid(static_cast<unsigned>((tail_elems + 255U) / 256U));
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, zero_pad_h_tail_kernel, z_grid, dim3(256U), 0, stream,
                             h_pad, local_slots, image.inter, inter_pad);
        if (const hipError_t e = hipGetLastError(); e != hipSuccess) return e;
    }

    // 4. Quantise activated rows [slots, 1920] -> rotated IU4 row-major activation image (1920=15*128).
    dense::enqueue_quantise_rows(h_pad, inter_pad, inner, stream);
    if (const hipError_t e = hipGetLastError(); e != hipSuccess) return e;

    // 5. Grouped MoE experts_down [N=2688, K=1920] -> d_moe_down_f32 [slots, 2688].
    SeqDownSource dn_src{};
    dn_src.codes = image.down_codes;
    dn_src.steps = image.down_steps;
    dn_src.code_stride = weight_code_bytes(inter_pad, image.hidden);
    dn_src.step_stride = weight_step_count(inter_pad, image.hidden);
    dn_src.tiles = d_moe_tiles;
    dn_src.d_num_tiles = d_num_tiles;
    dn_src.down_out = d_moe_down_f32;
    dn_src.down_stride = image.hidden;
    dn_src.in = inter_pad;
    dn_src.n = image.hidden;
    dn_src.num_tiles_bound = num_tiles;
    dn_src.num_experts = image.num_experts;
    dense::enqueue_grouped_gemm(dn_src, num_tiles, moe_bm, image.hidden, inner, stream, dense::PlainOut{});
    return hipGetLastError();
}

#endif  // defined(__HIPCC__)

}  // namespace strix::nemotron_cascade3::moe_iu4a4_turbo

#undef STRIX_C3_TURBO_HD
