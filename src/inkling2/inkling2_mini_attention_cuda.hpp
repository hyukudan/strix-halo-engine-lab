#pragma once

#include "attn_core/prepared_gqa_attention.hpp"
#include "strix/cuda_core/attention.hpp"
#include "strix/cuda_core/attention_step_lanes.hpp"
#include "strix/lowprec/kv_q.hpp"
#include "strix/session/resident_kv_pages.hpp"
#include "inkling2_mini_attention_prepare.hpp"
#include "inkling2_mini_state.hpp"

#include <span>

namespace strix::inkling2 {

using MiniCudaAttentionRows = attn_core::PreparedGqaAttentionRows;

// Bind the prepared model tensors to the common paged append and read
// programs. The slot owner prepares and uploads these lane images after
// staging the visit, and keeps the page table pinned through retirement.
[[nodiscard]] inline bool bind_mini_paged_cuda_attention(
    LayerVisit visit, const MiniCudaAttentionRows& rows, const session::ResidentKvSlabLayout& slab,
    const void* allocation, const std::uint32_t* device_pages, std::uint64_t first_page, std::size_t page_count,
    std::uint64_t generation, session::PreparedPagedKvAppend& write, lowprec::kv_q::Lane& read) {
    if (!valid_mini_visit(visit) || rows.count == 0U || rows.first_position >= kMaxContext ||
        rows.count > kMaxContext - rows.first_position || !rows.queries || !rows.keys || !rows.values ||
        !rows.relative_logits || !rows.sinks || !rows.output || slab.plane.shape.kv_heads != kKvHeads ||
        slab.plane.shape.head_dim != kHeadWidth || !allocation || !device_pages || page_count == 0U ||
        slab.page_rows == 0U || generation == 0U) return false;
    constexpr auto head_bytes = std::size_t{kHeadWidth} * sizeof(float);
    constexpr auto row_bytes = kQueryHeads * head_bytes;
    const unsigned window = is_full_attention(visit.physical_layer) ? 0U : MiniPreparedGqaShape::kSlidingWindow;
    const auto first = attn_split::split_window_lo(rows.first_position, window);
    const auto end = rows.first_position + rows.count;
    const auto last_page = (end - 1U) / slab.page_rows;
    if (first_page > first / slab.page_rows || last_page - first_page >= page_count) return false;
    read = {};
    read.generation = generation;
    read.read.q = {rows.queries, nullptr, nullptr, nullptr, row_bytes, head_bytes};
    read.read.output = {rows.output, row_bytes, head_bytes};
    read.read.query_rows = rows.count;
    read.read.query_heads = kQueryHeads;
    read.read.query_position = rows.first_position;
    read.read.kv_position = first;
    read.read.kv_rows = end - first;
    read.read.window = window;
    read.read.softmax_scale = MiniPreparedGqaShape::kScoreScale;
    slab.bind_read(read.read, allocation, device_pages, first_page, page_count);
    read.options = {{rows.relative_logits, kQueryHeads, kRelativeExtent}, {rows.sinks, kQueryHeads}};
    write = {rows.keys, rows.values, read.read.selection, rows.first_position, generation, rows.count, true};
    return true;
}

inline cudaError_t enqueue_mini_cuda_attention(
    LayerVisit visit, const MiniCudaAttentionRows& rows, MiniVisitKvCache cache,
    cudaStream_t stream, cuda_core::FlashPipe pipe = cuda_core::FlashPipe::pad2, unsigned* failure = nullptr,
    const std::uint32_t* device_position = nullptr, bool kv_written = false,
    cuda_core::PreparedPagedRowSplit paged_split = {}) {
    if (!valid_mini_visit(visit) || rows.first_position >= kMaxContext ||
        rows.count > kMaxContext - rows.first_position || !rows.keys || !rows.values ||
        !rows.relative_logits || !rows.sinks) return cudaErrorInvalidValue;
    const unsigned window = is_full_attention(visit.physical_layer) ? 0U : MiniPreparedGqaShape::kSlidingWindow;
    const cuda_core::AttentionDims dims{kQueryHeads, kKvHeads, kHeadWidth,
                                        MiniPreparedGqaShape::kScoreScale, cache.slots};
    const cuda_core::PreparedBf16Flash logits{rows.relative_logits, rows.sinks, kRelativeExtent, window, cache.wrapped};
    const cuda_core::PreparedKvTail tail = cache.host_keys
        ? cuda_core::PreparedKvTail{cache.host_keys, cache.host_values, cache.device_slots}
        : cuda_core::PreparedKvTail{};
    if (cache.pages) {
        return cuda_core::append_attention_prepared_paged(dims, logits, rows.queries, rows.keys, rows.values,
            cache.pages, cache.form, rows.first_position, rows.count, rows.output, stream, failure, device_position,
            paged_split, kv_written, cache.writer);
    }
    if (cache.form == attn::kv_grouped_rows::Fp8::form) {
        if (device_position) return cudaErrorInvalidValue;
        return cuda_core::append_attention_prepared_fp8(dims, logits, rows.queries, rows.keys, rows.values,
            cache.keys, cache.values, rows.first_position, rows.count, rows.output, stream, failure, tail, cache.writer);
    }
    if (cache.host_keys) {
        if (device_position) return cudaErrorInvalidValue;
        return cuda_core::append_attention_prepared_bf16_tail(dims, logits, rows.queries, rows.keys, rows.values,
            cache.keys, cache.values, rows.first_position, rows.count, rows.output, stream, failure, tail);
    }
    static_assert(sizeof(__nv_bfloat16) == sizeof(std::uint16_t));
    return cuda_core::append_attention_prepared_bf16(
        dims, logits, rows.queries, rows.keys, rows.values, reinterpret_cast<__nv_bfloat16*>(cache.keys),
        reinterpret_cast<__nv_bfloat16*>(cache.values), rows.first_position, rows.count, rows.output,
        stream, pipe, failure, device_position, kv_written);
}

// The prompt route of enqueue_mini_cuda_attention with the relative bias projected inside the flash
// (cuda_core::PreparedBf16Projection) from the clipped features [row][head][16] and the BF16 weights [16][extent]:
// same output and cache bits, same failure flag, no image. Host positions, more than one row (a one-row call keeps
// the image route with its grouped prepare), 16-byte aligned operands.
inline bool mini_cuda_bias_in_attention(unsigned rows, const std::uint32_t* device_position, const float* features,
                                        const std::uint16_t* weights) {
    return rows > 1U && !device_position && features && weights &&
           reinterpret_cast<std::uintptr_t>(features) % 16U == 0U &&
           reinterpret_cast<std::uintptr_t>(weights) % 16U == 0U;
}

// The operands both the preflight and the enqueue of the projected route admit and bind (one place, so they cannot differ).
struct MiniCudaProjectedRoute {
    cuda_core::AttentionDims dims;
    cuda_core::PreparedBf16Flash shape;
    cuda_core::PreparedBf16Projection projection;
    __nv_bfloat16* key_cache;
    __nv_bfloat16* value_cache;
    attn::kv_grouped_rows::Pages pages{};
    kv::Form form = kv::Form::bf16;
    kv::Writer writer = kv::Writer::standard;
};

inline bool mini_cuda_projected_route(LayerVisit visit, const MiniCudaAttentionRows& rows, MiniVisitKvCache cache,
                                      const float* features, const std::uint16_t* weights, MiniCudaProjectedRoute& route) {
    if (!valid_mini_visit(visit) || rows.first_position >= kMaxContext ||
        rows.count > kMaxContext - rows.first_position || !rows.keys || !rows.values || !rows.sinks ||
        cache.host_keys || (!cache.pages && cache.form != kv::Form::bf16) ||
        !mini_cuda_bias_in_attention(rows.count, nullptr, features, weights)) return false;
    const unsigned window = is_full_attention(visit.physical_layer) ? 0U : MiniPreparedGqaShape::kSlidingWindow;
    static_assert(MiniPreparedGqaShape::kRelativeWidth == cuda_core::kPreparedProjectedBiasWidth);
    route = {{kQueryHeads, kKvHeads, kHeadWidth, MiniPreparedGqaShape::kScoreScale, cache.slots},
             {nullptr, rows.sinks, kRelativeExtent, window, cache.wrapped},
             {features, weights},
             reinterpret_cast<__nv_bfloat16*>(cache.keys),
             reinterpret_cast<__nv_bfloat16*>(cache.values),
             cache.pages,
             cache.form,
             cache.writer};
    return true;
}

// The ENTIRE projected append prepared once (shared cuda_core::prepare_append_prepared_bf16: admission, operand
// overlaps, failure word, device shared-memory opt-in, K/V store admission, K/V input rows against the failure word),
// without enqueuing anything. The value binds the pointers of the rows the GQA preparation will produce, so it can be
// prepared before the image producer is dropped and submitted after the preparation ran. cudaSuccess with `declined`
// true is a predictable refusal (the caller keeps the image route); any other status is a runtime error.
inline cudaError_t prepare_mini_cuda_attention_projected(LayerVisit visit, const MiniCudaAttentionRows& rows,
                                                         MiniVisitKvCache cache, const float* features,
                                                         const std::uint16_t* weights, unsigned* failure,
                                                         cuda_core::PreparedProjectedAppend& append, bool& declined) {
    MiniCudaProjectedRoute route;
    if (!mini_cuda_projected_route(visit, rows, cache, features, weights, route)) {
        append = {};
        declined = true;
        return cudaSuccess;
    }
    if (route.pages) {
        return cuda_core::prepare_append_prepared_bf16(route.dims, route.shape, route.projection, rows.queries,
                                                       rows.keys, rows.values, route.pages, route.form, route.writer,
                                                       rows.first_position, rows.count, rows.output,
                                                       cuda_core::FlashPipe::pad2, failure, append, declined);
    }
    return cuda_core::prepare_append_prepared_bf16(route.dims, route.shape, route.projection, rows.queries, rows.keys,
                                                   rows.values, route.key_cache, route.value_cache, rows.first_position,
                                                   rows.count, rows.output, cuda_core::FlashPipe::pad2, failure, append,
                                                   declined);
}

enum class MiniCudaAttentionRoute : unsigned char { image, projected };

// The route decision and submission of one admissible single-chunk prompt attention, the one the resident backend runs
// (and its fixture drives): the projected append is prepared once; a declined value runs `image()` (image producer,
// prepare stage and flash); an admitted one runs `projected_prepare()` (q / k / v without the image) and submits that same
// admitted value. Any non-decline status of the preparation is returned before anything is enqueued. `route` names the
// route that ran.
template <class ProjectedPrepare, class Image>
cudaError_t dispatch_mini_cuda_attention(LayerVisit visit, const MiniCudaAttentionRows& rows, MiniVisitKvCache cache,
                                         const float* features, const std::uint16_t* weights, unsigned* failure,
                                         cudaStream_t stream, ProjectedPrepare&& projected_prepare, Image&& image,
                                         MiniCudaAttentionRoute& route, const bool* kv_written = nullptr) {
    route = MiniCudaAttentionRoute::image;
    cuda_core::PreparedProjectedAppend append;
    bool declined = false;
    if (auto status = prepare_mini_cuda_attention_projected(visit, rows, cache, features, weights, failure, append,
                                                            declined);
        status != cudaSuccess) return status;
    if (declined) return image();
    route = MiniCudaAttentionRoute::projected;
    if (cudaError_t status = projected_prepare(); status != cudaSuccess) return status;
    return cuda_core::submit_append_prepared_bf16(append, stream, kv_written && *kv_written);
}

// Prepare + submit in one call (the fixture's projected arm); a refusal is cudaErrorInvalidValue.
inline cudaError_t enqueue_mini_cuda_attention_projected(
    LayerVisit visit, const MiniCudaAttentionRows& rows, MiniVisitKvCache cache, const float* features,
    const std::uint16_t* weights, cudaStream_t stream, unsigned* failure = nullptr) {
    cuda_core::PreparedProjectedAppend append;
    bool declined = false;
    if (auto status = prepare_mini_cuda_attention_projected(visit, rows, cache, features, weights, failure, append,
                                                            declined);
        status != cudaSuccess) return status;
    return declined ? cudaErrorInvalidValue : cuda_core::submit_append_prepared_bf16(append, stream);
}

// One-row windows of several lanes as one lane-batched append (shared contract strix/attn/prepared_lanes.hpp):
// lane l is packed row l of `rows` with its own cache and position. Each lane's bits are those of
// enqueue_mini_cuda_attention on that row alone. Host positions only.
inline cudaError_t enqueue_mini_cuda_attention_lanes(
    LayerVisit visit, const MiniCudaAttentionRows& rows, std::span<const attn::lanes::PreparedBf16Lane> lanes,
    cudaStream_t stream, unsigned* failure = nullptr,
    cuda_core::PreparedDecodeLanes layout = cuda_core::PreparedDecodeLanes::legacy, unsigned multiprocessors = 0U,
    cuda_core::PreparedBf16EagerRowSplit row_split = {}, bool kv_written = false) {
    if (!valid_mini_visit(visit) || lanes.empty() || rows.count != lanes.size() || !rows.keys || !rows.values ||
        !rows.relative_logits || !rows.sinks) return cudaErrorInvalidValue;
    for (const auto& lane : lanes)
        if (lane.first_position >= kMaxContext) return cudaErrorInvalidValue;
    const unsigned window = is_full_attention(visit.physical_layer) ? 0U : MiniPreparedGqaShape::kSlidingWindow;
    const cuda_core::AttentionDims dims{kQueryHeads, kKvHeads, kHeadWidth, MiniPreparedGqaShape::kScoreScale, 0U};
    const cuda_core::PreparedBf16Flash shape{nullptr, nullptr, kRelativeExtent, window, false};
    const cuda_core::PreparedBf16LaneImages images{rows.queries, rows.keys, rows.values, rows.relative_logits,
                                                  rows.sinks, rows.output};
    return cuda_core::append_attention_prepared_bf16_lanes(dims, shape, images, lanes, stream,
                                                           cuda_core::FlashPipe::pad2, failure, layout, multiprocessors,
                                                           row_split, kv_written);
}

inline cudaError_t enqueue_mini_cuda_paged_lanes(
    LayerVisit visit, const MiniCudaAttentionRows& rows, const MiniVisitKvCache& cache,
    std::span<const attn::kv_grouped_rows::Lane> lanes, cudaStream_t stream, unsigned* failure,
    attn::kv_grouped_rows::DeviceLaneBlock metadata = {}, std::span<float> split_records = {},
    cuda_core::PreparedPagedRowSplit row_split = {}, bool kv_written = false) {
    if (!valid_mini_visit(visit) || lanes.size() != rows.count) return cudaErrorInvalidValue;
    const unsigned window = is_full_attention(visit.physical_layer) ? 0U : MiniPreparedGqaShape::kSlidingWindow;
    const cuda_core::AttentionDims dims{kQueryHeads, kKvHeads, kHeadWidth, MiniPreparedGqaShape::kScoreScale, cache.slots};
    const cuda_core::PreparedBf16Flash shape{nullptr, nullptr, kRelativeExtent, window, cache.wrapped};
    const cuda_core::PreparedBf16LaneImages images{rows.queries, rows.keys, rows.values, rows.relative_logits,
                                                  rows.sinks, rows.output};
    return cuda_core::append_attention_prepared_paged_lanes(dims, shape, images, lanes, cache.form, stream, failure,
                                                           metadata, split_records, row_split, kv_written, cache.writer);
}

inline cudaError_t enqueue_mini_cuda_paged_step_lanes(
    LayerVisit visit, const MiniCudaAttentionRows& rows, const MiniVisitKvCache& cache,
    const attn::PagedStepLanes& lanes, cudaStream_t stream, unsigned* failure,
    cuda_core::PreparedPagedRowSplit row_split = {}, bool kv_written = false) {
    if (!valid_mini_visit(visit) || rows.count != lanes.count || !rows.relative_logits || !rows.sinks)
        return cudaErrorInvalidValue;
    const unsigned window = is_full_attention(visit.physical_layer) ? 0U : MiniPreparedGqaShape::kSlidingWindow;
    const cuda_core::AttentionDims dims{kQueryHeads, kKvHeads, kHeadWidth, MiniPreparedGqaShape::kScoreScale, cache.slots};
    const cuda_core::PreparedBf16Flash shape{nullptr, nullptr, kRelativeExtent, window, cache.wrapped};
    const cuda_core::PreparedBf16LaneImages images{rows.queries, rows.keys, rows.values, rows.relative_logits,
                                                  rows.sinks, rows.output};
    return cuda_core::append_attention_prepared_paged_step_lanes(dims, shape, images, lanes, cache.form, stream, failure,
                                                                  row_split, kv_written, cache.writer);
}

// The lanes of a replayed multi-request decode step (shared strix/cuda_core/attention_step_lanes.hpp):
// lane l is packed row l; its position and its K/V caches are resolved on the device from the step block
// and the slot directory. Each valid lane's bits are those of enqueue_mini_cuda_attention on that row alone.
inline cudaError_t enqueue_mini_cuda_attention_step_lanes(
    LayerVisit visit, const MiniCudaAttentionRows& rows, const cuda_core::PreparedBf16StepLanes& lanes,
    cudaStream_t stream, unsigned* failure = nullptr,
    cuda_core::PreparedDecodeLanes layout = cuda_core::PreparedDecodeLanes::legacy,
    cuda_core::PreparedBf16DecodePlanning planning = {}, bool* used_bf16_output = nullptr,
    bool kv_written = false, bool* used_gate = nullptr) {
    if (!valid_mini_visit(visit) || rows.count != lanes.lanes.lanes || !rows.keys || !rows.values ||
        !rows.relative_logits || !rows.sinks) return cudaErrorInvalidValue;
    const unsigned window = is_full_attention(visit.physical_layer) ? 0U : MiniPreparedGqaShape::kSlidingWindow;
    const cuda_core::AttentionDims dims{kQueryHeads, kKvHeads, kHeadWidth, MiniPreparedGqaShape::kScoreScale, 0U};
    const cuda_core::PreparedBf16Flash shape{nullptr, nullptr, kRelativeExtent, window, false};
    const cuda_core::PreparedBf16LaneImages images{rows.queries, rows.keys, rows.values, rows.relative_logits,
                                                  rows.sinks, rows.output};
    return cuda_core::append_attention_prepared_bf16_step_lanes(dims, shape, images, lanes, stream,
                                                                cuda_core::FlashPipe::pad2, failure, layout, planning, used_bf16_output, kv_written,
                                                                used_gate);
}

inline cudaError_t enqueue_mini_cuda_attention(
    LayerVisit visit, const MiniCudaAttentionRows& rows, const MiniSessionStatePlan& session,
    MiniSessionKvPlanes planes, cudaStream_t stream, cuda_core::FlashPipe pipe = cuda_core::FlashPipe::pad2) {
    if (!session.admits(rows.first_position, rows.count)) return cudaErrorInvalidValue;
    return enqueue_mini_cuda_attention(visit, rows, strix::session::slice_kv_visit(session, visit, planes), stream, pipe);
}

}  // namespace strix::inkling2
