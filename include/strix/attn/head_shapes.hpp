#pragma once
// Compiled head-dimension members of the shared CUDA attention paths. Each path is compiled for the head widths (and
// GQA group capacities) listed here; these are kernel decisions of the shared core, not model values. A model binds a
// path by checking its own descriptor row (models/*.toml -> include/strix/model_data/<model>.hpp) against the path's
// admission predicate in its engine adapter (a static_assert next to the adapter's dims), and passes its runtime dims
// to the same predicate at plan time. One membership predicate per path is used by both its plan / admission and its
// dispatch. tests/attn_head_shapes_tests.cpp checks every described model row against every path.
// Host and device safe: constexpr only, no CUDA or HIP include.
#include <cstddef>
#include <cstdint>

namespace strix::attn::head_shapes {

struct HeadShape {
    std::uint32_t head_dim, heads, kv_heads;
    [[nodiscard]] constexpr std::uint32_t group() const { return kv_heads == 0U ? 0U : heads / kv_heads; }
};

namespace detail {
template <std::size_t N> constexpr bool contains(const std::uint32_t (&set)[N], std::uint32_t v) {
    for (const auto m : set)
        if (m == v) return true;
    return false;
}
template <std::size_t N> constexpr bool distinct(const std::uint32_t (&set)[N]) {
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = i + 1U; j < N; ++j)
            if (set[i] == set[j]) return false;
    return true;
}
}  // namespace detail

// Native path: short-row production decode and native split (src/cuda/core/attn_production.cu, attn_decode.cu), FP8
// shadow decode (strix/attn/fp8_plan.hpp, attn_flash8.cu) and the plain prompt flash. Bound today by the qwen35 CUDA
// engine (src/qwen35/cuda, also lowered by src/exec/catalog_cuda_step_rows.cu; adapter strix/qwen35/config.hpp).
inline constexpr std::uint32_t kNativeHeadDim = 256U;
// Widest GQA group of the native short-row body: compiled group-width buckets 4/6/8 (attn_group_width).
inline constexpr std::uint32_t kNativeGroupCapacity = 8U;

[[nodiscard]] constexpr bool native_admits(std::uint32_t head_dim, std::uint32_t heads, std::uint32_t kv_heads) {
    return head_dim == kNativeHeadDim && kv_heads != 0U && heads % kv_heads == 0U &&
           heads / kv_heads <= kNativeGroupCapacity;
}

// Prepared BF16 flash (attn_flash.cu prepared / projected / lane forms, attn_flash_decode_split.cu, the prepared KV
// writer prepared_kv_write.hpp, the online BF16 branch of attn_decode.cu). Bound today by the Inkling2 Mini CUDA
// program (adapter src/inkling2/inkling2_mini_config.hpp). Writer, reader and split workspace share this one width.
inline constexpr std::uint32_t kPreparedHeadDim = 128U;
// The packed-query lane step packs exactly one GQA group per kv head (compiled group).
inline constexpr std::uint32_t kPackedQueryGroup = 3U;
inline constexpr std::uint32_t kPreparedGroupCapacity = 8U;       // prepared flash body
inline constexpr std::uint32_t kPreparedSplitGroupCapacity = 4U;  // decode key split body (per-thread G arrays)
static_assert(kPackedQueryGroup <= kPreparedSplitGroupCapacity && kPreparedSplitGroupCapacity <= kPreparedGroupCapacity,
              "the packed-query group fits the compiled split and flash bodies");

[[nodiscard]] constexpr bool prepared_admits(std::uint32_t head_dim, std::uint32_t heads, std::uint32_t kv_heads) {
    return head_dim == kPreparedHeadDim && kv_heads != 0U && heads % kv_heads == 0U &&
           heads / kv_heads <= kPreparedSplitGroupCapacity;
}

// Wide GQA-16 path (head_dim=128, GQA group up to 16, e.g. 32Q/2KV ungated/NoPE attention on sm120 gqa_fa_wide and
// HIP dense decode row-share). Separate from prepared_admits, whose split body caps group capacity at 4.
inline constexpr std::uint32_t kGqa16HeadDim = 128U;
inline constexpr std::uint32_t kGqa16GroupCapacity = 16U;

[[nodiscard]] constexpr bool gqa16_admits(std::uint32_t head_dim, std::uint32_t heads, std::uint32_t kv_heads) {
    return head_dim == kGqa16HeadDim && kv_heads != 0U && heads != 0U && heads % kv_heads == 0U &&
           heads / kv_heads <= kGqa16GroupCapacity;
}

// Experimental FP16-cache decode flash (attention_decode_prepared_f16x2): no production route today (fixture
// tests/cuda_core/f16_residual_decode_tests.cu). Its pre-existing compiled members.
inline constexpr std::uint32_t kF16x2HeadDims[] = {128U, 256U, 512U};
inline constexpr std::uint32_t kF16x2GroupCapacity = 16U;
static_assert(detail::distinct(kF16x2HeadDims));

[[nodiscard]] constexpr bool f16x2_admits_head_dim(std::uint32_t head_dim) {
    return detail::contains(kF16x2HeadDims, head_dim);
}

// Packed 4-bit KV readers (attn_flash8.cu packed_kv, lowprec/kv_q_read.cuh). The native member serves the qwen35
// engine's NVFP4 shadow; the prepared-width member (Inkling2 / MiniMax width) is a pre-existing instance.
inline constexpr std::uint32_t kPackedReaderHeadDims[] = {kPreparedHeadDim, kNativeHeadDim};
static_assert(detail::distinct(kPackedReaderHeadDims));

[[nodiscard]] constexpr bool packed_reader_admits_head_dim(std::uint32_t head_dim) {
    return detail::contains(kPackedReaderHeadDims, head_dim);
}

// Generic decode plan (attn_core/decode_plan.hpp) and its launch<Dim> dispatch (attn_decode.cu): register-tiled head
// widths: the prepared and native widths, the widest compiled width (512) and the library members 64, 96 and 192.
// Any other width takes the runtime-dimension walk (class 0).
inline constexpr std::uint32_t kDecodeDimClasses[] = {64U, 96U, kPreparedHeadDim, 192U, kNativeHeadDim, 512U};
static_assert(detail::distinct(kDecodeDimClasses));

[[nodiscard]] constexpr std::uint32_t decode_dim_class(std::uint32_t head_dim) {
    return detail::contains(kDecodeDimClasses, head_dim) ? head_dim : 0U;
}

}  // namespace strix::attn::head_shapes
