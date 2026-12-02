#pragma once

#include "attn_core/dense_flash_keysplit.hpp"
#include "attn_core/prepared_bf16_cohort.hpp"
#include "strix/session/resident_kv_pages.hpp"
#include "inkling2_mini_attention_prepare.hpp"
#include "inkling2_mini_state.hpp"

namespace strix::inkling2 {

using MiniHipAttentionRows = attn_core::PreparedGqaAttentionRows;
using MiniHipAttentionCache = attn_core::dense::PreparedBf16Cache;

namespace detail {

struct MiniHipAttentionPolicy
    : attn_core::dense::PreparedBf16Policy<kHeadWidth, kQueryHeads / kKvHeads, true, true> {
    static_assert(kQueryHeads % kKvHeads == 0U);
    static constexpr bool kHipDecodeWmma = true;
    static constexpr float kScaleLog2 = MiniPreparedGqaShape::kScoreScale * 1.4426950408889634F;
};

// Prefill chunks (more rows than the key-split bound, one split): 64 positions per work-group, so each staged key and
// value tile serves 4x the query rows. Every row still visits the same key tiles in the same order (each wave skips
// the tiles outside its own 16-row range), so the outputs are the bits of the 16-position tile.
struct MiniHipAttentionPrefillPolicy
    : attn_core::dense::PreparedBf16Policy<kHeadWidth, kQueryHeads / kKvHeads, true, true, 1U, 64U> {
    static constexpr float kScaleLog2 = MiniHipAttentionPolicy::kScaleLog2;
};

// The same prefill route with the relative bias projected inside the flash (shared dense::DenseProjectedBias trait):
// no [row][head][distance] image is written or read; the flash computes the producer's logits (same ascending chain,
// same bf16_round) and raises the same failure bit (attn_core/dense_flash_prefill.hpp, relative_bias.hpp).
struct MiniHipAttentionProjectedPolicy
    : attn_core::dense::PreparedBf16ProjectedBias<
          attn_core::dense::PreparedBf16Policy<kHeadWidth, kQueryHeads / kKvHeads, false, true, 1U, 64U>,
          kRelativeWidth, kRelativeExtent> {
    static constexpr float kScaleLog2 = MiniHipAttentionPolicy::kScaleLog2;
};

inline bool mini_hip_prefill_rows(unsigned rows, unsigned splits) {
    return rows > attn_core::dense::kKeySplitMaxRows && splits <= 1U;
}

}  // namespace detail

// The prefill route (one split, no device position) with 16-byte aligned features and weights takes the projected
// bias; every other route keeps the image and its producer.
inline bool mini_hip_bias_in_attention(unsigned rows, unsigned splits, const std::uint32_t* device_position,
                                       const float* features, const std::uint16_t* weights) {
    return detail::mini_hip_prefill_rows(rows, splits) && !device_position && features && weights &&
           reinterpret_cast<std::uintptr_t>(features) % 16U == 0U &&
           reinterpret_cast<std::uintptr_t>(weights) % 16U == 0U;
}

inline unsigned mini_prepared_gqa_window(LayerVisit visit) {
    return is_full_attention(visit.physical_layer) ? 0U : MiniPreparedGqaShape::kSlidingWindow;
}

inline bool valid_mini_hip_attention_rows(LayerVisit visit, const MiniHipAttentionRows& rows) {
    return valid_mini_visit(visit) && rows.first_position < kMaxContext &&
           rows.count <= kMaxContext - rows.first_position && rows.keys && rows.values;
}

inline bool can_enqueue_mini_hip_attention(
    LayerVisit visit, const MiniHipAttentionRows& rows, const MiniHipAttentionCache& cache,
    unsigned* failure, std::size_t workspace_size, unsigned splits) {
    if (!valid_mini_hip_attention_rows(visit, rows)) return false;
    namespace dense = attn_core::dense;
    using Policy = detail::MiniHipAttentionPolicy;
    const auto attention = dense::bind_prepared_bf16<Policy>(
        kKvHeads, mini_prepared_gqa_window(visit), kRelativeExtent, rows, cache, failure);
    return dense::can_launch_prepared_bf16<Policy>(attention, workspace_size, splits);
}

template <bool ProducersCheckBiasAndSinks = false>
inline hipError_t enqueue_mini_hip_attention(
    LayerVisit visit, const MiniHipAttentionRows& rows, const MiniHipAttentionCache& cache, unsigned* failure,
    hipStream_t stream, std::span<float> workspace = {}, unsigned splits = 1,
    const std::uint32_t* device_position = nullptr, bool kv_written = false, attn::HipDecodeWmma wmma = {}) {
    if (!valid_mini_hip_attention_rows(visit, rows)) return hipErrorInvalidValue;
    if (detail::mini_hip_prefill_rows(rows.count, splits))
        return attn_core::dense::append_prepared_bf16<detail::MiniHipAttentionPrefillPolicy, ProducersCheckBiasAndSinks>(
            kKvHeads, mini_prepared_gqa_window(visit), kRelativeExtent, rows, cache, failure, stream, workspace, splits,
            device_position);
    return attn_core::dense::append_prepared_bf16<detail::MiniHipAttentionPolicy, ProducersCheckBiasAndSinks>(
        kKvHeads, mini_prepared_gqa_window(visit), kRelativeExtent, rows, cache, failure, stream, workspace, splits,
        device_position, kv_written, wmma);
}

inline hipError_t enqueue_mini_hip_paged_attention(
    LayerVisit visit, const MiniHipAttentionRows& rows, const MiniHipAttentionCache& cache,
    MiniVisitKvCache kv, unsigned* failure, hipStream_t stream, std::span<float> workspace, unsigned splits,
    const std::uint32_t* device_position = nullptr, bool kv_written = false, attn::HipDecodeWmma wmma = {}) {
    if (!valid_mini_hip_attention_rows(visit, rows)) return hipErrorInvalidValue;
    namespace dense = attn_core::dense;
    const auto launch = [&]<class Policy>() {
        return dense::append_prepared_paged_rows<Policy, true>(
            kKvHeads, mini_prepared_gqa_window(visit), kRelativeExtent, rows, cache,
            kv.pages, kv.form, failure, stream, workspace, splits, device_position, {}, kv_written, wmma);
    };
    return detail::mini_hip_prefill_rows(rows.count, splits)
        ? launch.template operator()<detail::MiniHipAttentionPrefillPolicy>()
        : launch.template operator()<detail::MiniHipAttentionPolicy>();
}

inline hipError_t enqueue_mini_hip_paged_lanes(
    LayerVisit visit, const MiniHipAttentionRows& rows, const MiniHipAttentionCache& cache,
    std::span<const attn::kv_grouped_rows::Lane> lanes, kv::Form form, unsigned* failure,
    hipStream_t stream, std::span<float> workspace, attn::kv_grouped_rows::DeviceLaneBlock metadata = {},
    attn::HipDecodeWmma wmma = {}) {
    if (!valid_mini_visit(visit)) return hipErrorInvalidValue;
    return attn_core::dense::append_prepared_paged_lanes<detail::MiniHipAttentionPolicy, true>(
        kKvHeads, mini_prepared_gqa_window(visit), kRelativeExtent, rows, cache, lanes, form,
        failure, stream, workspace, metadata, wmma);
}

// Bind a staged resident BF16 visit. The caller pins the table and owns
// copy-on-write, append retirement and the directory upload.
[[nodiscard]] inline bool bind_mini_paged_hip_attention(
    const session::ResidentKvSlabLayout& slab, void* allocation, const std::uint32_t* device_pages,
    std::uint64_t first_page, std::size_t page_count, MiniVisitKvCache& cache,
    lowprec::KvQRowSelection& selection) {
    if (!allocation || !device_pages || !page_count || slab.plane.form != kv::Form::bf16 ||
        slab.plane.shape.kv_heads != kKvHeads || slab.plane.shape.head_dim != kHeadWidth ||
        slab.page_rows == 0U || slab.plane.rows == 0U) return false;
    lowprec::KvQReadArgs read{};
    slab.bind_read(read, allocation, device_pages, first_page, page_count);
    cache = {static_cast<std::uint16_t*>(allocation),
             reinterpret_cast<std::uint16_t*>(static_cast<std::uint8_t*>(allocation) + slab.value_offset),
             kMaxContext, false};
    selection = read.selection;
    return true;
}

// Prefill rows with the bias projected from the clipped features [row][head][16] and the BF16 weights [16][extent]
// (mini_hip_bias_in_attention admitted the route; rows.relative_logits is not read).
template <bool ProducersCheckBiasAndSinks = false>
inline hipError_t enqueue_mini_hip_attention_projected(
    LayerVisit visit, const MiniHipAttentionRows& rows, const MiniHipAttentionCache& cache,
    const float* features, const std::uint16_t* weights, unsigned* failure, hipStream_t stream,
    attn::kv_grouped_rows::Pages pages = {}) {
    if (!valid_mini_hip_attention_rows(visit, rows)) return hipErrorInvalidValue;
    const attn_core::RelativeBiasProjection projection{features, weights, kQueryHeads, kRelativeExtent};
    if (pages) {
        return attn_core::dense::append_prepared_paged_rows<detail::MiniHipAttentionProjectedPolicy,
                                                            ProducersCheckBiasAndSinks>(
            kKvHeads, mini_prepared_gqa_window(visit), 0U, rows, cache, pages, kv::Form::bf16,
            failure, stream, {}, 1U, nullptr, projection);
    }
    return attn_core::dense::append_prepared_bf16_projected<detail::MiniHipAttentionProjectedPolicy,
                                                            ProducersCheckBiasAndSinks>(
        kKvHeads, mini_prepared_gqa_window(visit), rows, cache, projection, failure, stream);
}

inline hipError_t enqueue_mini_hip_attention(
    LayerVisit visit, const MiniHipAttentionRows& rows, const MiniSessionStatePlan& session,
    MiniSessionKvPlanes planes, const std::uint16_t* zero_padding, unsigned* failure,
    hipStream_t stream, std::span<float> workspace = {}, unsigned splits = 1) {
    if (!session.admits(rows.first_position, rows.count)) return hipErrorInvalidValue;
    const auto cache = strix::session::slice_kv_visit(session, visit, planes);
    if (cache.slots == 0U) return hipErrorInvalidValue;
    return enqueue_mini_hip_attention(visit, rows,
        {cache.keys, cache.values, zero_padding, cache.slots, cache.wrapped}, failure, stream, workspace, splits);
}

}  // namespace strix::inkling2
