#pragma once

// Block-diffusion drafter (the DFlash family), device-resident forward.
// Home: shared (strix::spec::dflash). Same contract as the host reference (include/strix/spec/dflash_drafter.hpp): the
// geometry, block, window, taps, conv and selector are the drafter's config.json (spec::dflash::Config), not code. The
// target supplies its boundary through a small adapter (the Target concept below): its BF16 dense rows, its embedding
// table + embedding norm, its head and its committed tap plane. The composition reuses shared device pieces only: the
// backend's BF16 dense rows, the RMS rows, split-half RoPE, the prepared BF16 attention (bidirectional block + preceding
// window bounded by the block or query position through attn_core::mask::block_row_range; with the config's is_causal
// each block row stops at its own position, attn_core::mask::block_causal_row_range), SwiGLU, and the KV row
// store. Its own pointwise functors cover grouped convolution, canonical top-k, selector edge scores and path, so
// one body serves CUDA and HIP.
//
// Numerics: BF16-rounded projections and residual rows (the DSpark device convention); the selector scores in FP32.
// Ties of the top-k keep the lower id (the host reference's order). Exactness of the emitted ids never depends on the
// drafter: verification decides every token.

#include "core/row_transforms.hpp"
#include "core/lowprec_resident_projection.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/step_family_timer_device.hpp"
#include "spec/dflash/context_graph.hpp"
#include "spec/dflash/dflash_rows.hpp"
#include "spec/dflash/resident_plan.hpp"
#include "spec/dflash/shortlist_head_kernel.hpp"
#include "spec/lane/resident_block_replies.hpp"
#include "core/weight_slice_loader.hpp"
#include "ops/glu/swiglu_rows.hpp"
#include "ops/rope/split_half_device.hpp"
#include "strix/device/runtime.hpp"
#include "strix/spec/draft/draft_runner.hpp"
#include "strix/spec/block/parallel_drafter.hpp"
#include "serve/speculative_round.hpp"
#include "strix/serve/speculative_replay.hpp"
#include "strix/spec/lane/block_batch.hpp"
#include "strix/spec/lane/draft_width.hpp"
#include "strix/exec/draft_graph.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/serve/mixed_verify.hpp"
#include "strix/serve/resident_append_kind.hpp"
#include "strix/serve/proposal_depth.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/prepared_lanes.hpp"
#include "strix/profile/all_on_tier.hpp"
#include "strix/profile/drafter.hpp"
#include "strix/serve/device_side_stream.hpp"
#include "attn_core/dense_flash_keysplit.hpp"
#include "attn_core/prepared_gqa_attention.hpp"
#include "strix/spec/block/block_parallel.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/spec/draft_input_ring.hpp"
#include "strix/serve/spec_lagged_commit.hpp"
#include "strix/env_flags.hpp"
#include "strix/lowprec/q6p32.hpp"
#include "strix/spec/dflash/linears.hpp"
#include "strix/spec/dflash/packed_projector.hpp"
#include "strix/spec/dflash/width_planner.hpp"
#include "strix/spec/target_tap.hpp"
#include "strix/weight/resident_slices.hpp"
#include "strix/weight/tensor_access.hpp"

#if defined(__HIPCC__)
#include "attn_core/prepared_bf16_blocks.hpp"
#include "attn_core/split_kv_window_decode.hpp"
#include "core/hip_weight_uploader.hpp"
#include "core/lowprec_hip/q6p32.hpp"
#include "ops/norm/rms_bf16_rows.hpp"
#include "strix/hip/legacy_launch.hpp"
#else
#include "cuda/core/dflash_ranked_top16.cuh"
#include "cuda/core/lowprec/row_weight.cuh"
#include "cuda/core/weight_uploader.hpp"
#include "strix/cuda_core/attention.hpp"
#include "strix/cuda_core/norms.hpp"
#endif

#include "strix/serve/resident_tail.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <concepts>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#include "strix/spec/dflash/block_proposal.hpp"
#endif

namespace strix::spec::dflash {

namespace device_ops {

namespace gpu = strix::device::native;

inline constexpr unsigned kHeadDim = ResidentPlan::head_dim;
using namespace row_ops;

inline void check(gpu::Status status, const char* what) { gpu::check(status, what); }

template <bool ResidentTail = false, class Transform>
void transform(std::size_t count, Transform operation, gpu::Stream stream, const char* what) {
    if (count == 0U) return;
    if constexpr (ResidentTail) check(core::pointwise::resident_elements(count, operation, stream), what);
    else check(core::pointwise::elements(count, operation, stream), what);
}

inline void rms(const float* input, const std::uint16_t* gain, float* output, unsigned rows, unsigned width, float eps,
                gpu::Stream stream) {
#if defined(__HIPCC__)
    const auto status = ops::norm::enqueue_rms_bf16_rows({const_cast<float*>(input), gain, output, rows, width, width, width},
        eps, ops::norm::RmsRowsReduction::parallel, stream);
#else
    const cuda_core::GroupedView layout{rows, 1U, width};
    const auto status = cuda_core::rmsnorm_bf16(const_cast<float*>(input), layout, gain, output, layout, eps, stream);
#endif
    check(status, "normalize DFlash rows");
}

inline void norm_rotary(float* rows_data, const std::uint16_t* gain, unsigned rows, unsigned heads, unsigned first,
                        float eps, float theta, gpu::Stream stream, const std::uint32_t* device_first = nullptr) {
    rms(rows_data, gain, rows_data, rows * heads, kHeadDim, eps, stream);
    const auto elements = std::size_t{rows} * heads * (kHeadDim / 2U);
    const ops::rope::SplitHalfBf16 rotary{rows_data, kHeadDim, heads, first, theta};
    if (device_first)
        transform(elements, ops::rope::SplitHalfBf16At{rotary, device_first}, stream, "rotate resident DFlash heads");
    else
        transform(elements, rotary, stream, "rotate DFlash heads");
}

struct RotateLaneBlocks {
    ops::rope::SplitHalfBf16 block;
    const LaneInput* lanes;
    unsigned rows;
    __device__ void operator()(std::size_t i) const {
        const auto stride = std::size_t{rows} * block.heads * (block.head_width / 2U);
        const auto lane = i / stride;
        auto body = block;
        body.rows += 2U * lane * stride;
        body.first_position = lanes[lane].position;
        body(i % stride);
    }
};

inline void norm_rotary_lanes(float* data, const std::uint16_t* gain, unsigned blocks, unsigned rows,
                              unsigned heads, float eps, float theta, const LaneInput* lanes, gpu::Stream stream) {
    rms(data, gain, data, blocks * rows * heads, kHeadDim, eps, stream);
    const auto elements = std::size_t{blocks} * rows * heads * (kHeadDim / 2U);
    transform(elements, RotateLaneBlocks{{data, kHeadDim, heads, 0U, theta}, lanes, rows}, stream,
              "rotate DFlash lane blocks");
}

struct RotateTapBlock {
    ops::rope::SplitHalfBf16 rotary;
    TapBlock block;
    __device__ void operator()(std::size_t i) const {
        const auto stride = std::size_t{rotary.heads} * (rotary.head_width / 2U);
        const auto row = static_cast<unsigned>(i / stride) + block.slices[0].offset;
        const auto& slice = block.at(row);
        auto body = rotary;
        body.rows += 2U * slice.offset * stride;
        body.first_position = slice.position;
        body(std::size_t{row - slice.offset} * stride + i % stride);
    }
};

struct StoreTapBlock {
    const float* keys;
    const float* values;
    TapBlock block;
    unsigned width, slots;
    unsigned* failure;
    __device__ void operator()(std::size_t i) const {
        const auto row = static_cast<unsigned>(i / width) + block.slices[0].offset;
        const auto& slice = block.at(row);
        const auto offset = std::size_t{slice.offset} * width;
        StoreIndirectKv{keys + offset, values + offset, slice.keys, slice.values,
                         &slice.position, nullptr, width, slots, failure}(
            std::size_t{row - slice.offset} * width + i % width);
    }
};

// Rotate each independent head pair and publish its two BF16 cells in the
// same launch. The rounded pair is also the input to the ring encoding.
struct RotateStoreTapBlock {
    ops::rope::SplitHalfBf16 rotary;
    const float* values;
    TapBlock block;
    unsigned slots;
    unsigned* failure;

    __device__ void operator()(std::size_t i) const {
        const auto half = rotary.head_width / 2U;
        const auto stride = std::size_t{rotary.heads} * half;
        const auto row = static_cast<unsigned>(i / stride) + block.slices[0].offset;
        const auto& slice = block.at(row);
        const auto offset = 2U * slice.offset * stride;
        const auto pair = std::size_t{row - slice.offset} * stride + i % stride;
        auto rotate = rotary;
        rotate.rows += offset;
        rotate.first_position = slice.position;
        rotate(pair);
        const auto channel = pair / half * rotate.head_width + pair % half;
        const StoreIndirectKv store{rotate.rows, values + offset, slice.keys, slice.values,
            &slice.position, nullptr, rotary.heads * rotary.head_width, slots, failure};
        store(channel);
        store(channel + half);
    }
};

template <bool Indirect>
struct StoreRoundContext {
    struct Ring {
        std::uint16_t* keys;
        std::uint16_t* values;
    };
    static constexpr unsigned capacity = 64U;
    Ring rings[capacity];
    const RoundDraftNext* next;
    ops::rope::SplitHalfBf16 rotary;
    const float* values;
    unsigned rows, slots;
    unsigned* failure;
    attn::lanes::DeviceLaneCaches caches{};

    __device__ void operator()(std::size_t i) const {
        const auto half = rotary.head_width / 2U;
        const auto pair_count = std::size_t{rows} * rotary.heads * half;
        const auto lane = i / pair_count;
        const auto pair = i % pair_count;
        const auto& input = next[lane].context;
        const auto width = rotary.heads * rotary.head_width;
        const auto head = pair / half;
        if (head / rotary.heads >= input.tap_rows) return;

        const auto offset = 2U * lane * pair_count;
        auto rotate = rotary;
        rotate.rows += offset;
        rotate.first_position = input.tap_begin;
        rotate(pair);

        const auto channel = head * rotary.head_width + pair % half;
        const auto ring = [&] {
            if constexpr (Indirect) {
                const auto view = caches.resolve(lane);
                return Ring{view.keys, view.values};
            } else {
                return rings[lane];
            }
        }();
        const StoreIndirectKv store{rotate.rows, values + offset, ring.keys, ring.values,
            &input.tap_begin, &input.tap_rows, width, slots, failure};
        store(channel);
        store(channel + half);
    }
};

struct StoreRoundContextLane {
    const float* keys;
    const float* values;
    const RoundDraftNext* next;
    attn::lanes::DeviceLaneCaches caches;
    unsigned width;
    unsigned* failure;

    __device__ void operator()(std::size_t i) const {
        const auto ring = caches.resolve(0U);
        StoreIndirectKv{keys, values, ring.keys, ring.values, &next->context.tap_begin,
            &next->context.tap_rows, width, ring.cache_slots, failure}(i);
    }
};

// One layer's context K/V ring (BF16 prepared rows, slot = position % slots).
struct LaneGraphInput {
    std::uint32_t frontier;
    std::uint32_t anchor;
};

struct KvRing {
private:
    std::optional<gpu::Buffer<std::uint16_t>> owned_keys, owned_values;

public:
    KvRing(unsigned capacity, unsigned kv_width, unsigned gqa_group = 4U)
        : owned_keys(std::in_place, std::size_t{capacity} * kv_width), owned_values(std::in_place, owned_keys->span().size()),
          keys(owned_keys->span()), values(owned_values->span()), slots(capacity), width(kv_width), group(gqa_group) {}

    KvRing(unsigned capacity, unsigned kv_width, std::span<std::uint16_t> storage, unsigned gqa_group = 4U)
        : keys(storage.first(std::size_t{capacity} * kv_width)), values(storage.subspan(keys.size())),
          slots(capacity), width(kv_width), group(gqa_group) {}

    void store(const float* k, const float* v, unsigned first, unsigned rows, unsigned heads, unsigned* failure,
               gpu::Stream stream) const {
#if defined(__HIPCC__)
        (void)heads;
        namespace cache = attn_core::cache_rows;
        const attn::cache_rows::Rows layout{width, slots};
        check(cache::store_pair({k, width, nullptr, first, rows, layout, keys.data(), failure},
                                {v, width, nullptr, first, rows, layout, values.data(), failure}, stream),
              "store DFlash KV");
#else
        (void)failure;
        const cuda_core::AttentionDims dims{heads * group, heads, kHeadDim, 1.0F, slots};
        check(cuda_core::kv_store_prepared_bf16(dims, k, v, reinterpret_cast<__nv_bfloat16*>(keys.data()),
                                                reinterpret_cast<__nv_bfloat16*>(values.data()), first, rows, true, stream),
              "store DFlash KV");
#endif
    }

    void store_indirect(const float* k, const float* v, unsigned rows, const std::uint32_t* first,
                        const unsigned* live_rows, unsigned* failure, gpu::Stream stream) const {
        transform(std::size_t{rows} * width,
                  StoreIndirectKv{k, v, keys.data(), values.data(), first, live_rows, width, slots, failure},
                  stream, "store indirect DFlash KV");
    }

    std::span<std::uint16_t> keys, values;
    unsigned slots, width, group;
};

#if defined(__HIPCC__)
template <unsigned Group, bool RowWindow>
struct HipAttentionPolicy
    : attn_core::dense::PreparedBf16Policy<kHeadDim, Group, false, false, 1U, 16U, true, false, RowWindow> {
    static constexpr float kScaleLog2 = 0.08838834764831845F * 1.4426950408889634F;
};

// is_causal (Config::causal_block): the same policy with each block row stopped at its own position. A separate
// type, so the bidirectional kernels keep their names and machine code.
template <unsigned Group, bool RowWindow>
struct HipCausalAttentionPolicy : attn_core::dense::PreparedBf16CausalBlock<HipAttentionPolicy<Group, RowWindow>> {};

template <unsigned Group, bool RowWindow, bool Causal>
using HipBlockPolicy = std::conditional_t<Causal, HipCausalAttentionPolicy<Group, RowWindow>,
                                          HipAttentionPolicy<Group, RowWindow>>;

template <unsigned Group, bool RowWindow, bool Causal = false>
hipError_t attend_hip_block(unsigned kv_heads, unsigned window, const attn_core::PreparedGqaAttentionRows& block,
                            const attn_core::dense::PreparedBf16Cache& view, const KvRing& ring,
                            unsigned* failure, gpu::Stream stream, const std::uint32_t* device_anchor,
                            std::span<float> split_workspace, std::span<float> window_workspace = {},
                            bool staged_block = false) {
    namespace dense = attn_core::dense;
    using Policy = HipBlockPolicy<Group, RowWindow, Causal>;
    // STRIX_DFLASH_SPLIT_HALF: 8-query half tiles over the clean ring. The block's K / V are read from the pass's
    // own rows; nothing is stored, so the ring keeps committed context only (no rollback after a rejected draft).
    if (staged_block) {
        namespace skw = attn_core::split_kv_window;
        if (window_workspace.empty() || !skw::admits_half(block.count, window, Group)) return hipErrorInvalidValue;
        const auto args = dense::bind_prepared_bf16<Policy>(kv_heads, window, 0U, block, view, failure);
        if (const auto status = skw::launch_half<Policy, RowWindow>(args, device_anchor,
                skw::StagedBlock{block.keys, block.values}, window_workspace, stream); status != hipSuccess)
            return status;
        return attn_core::enqueue_validate_prepared_finite(block, kv_heads * Group, kv_heads, kHeadDim, 0U,
                                                           failure, stream);
    }
    // TURBO STRIX_DRAFT_SPLITKV_WINDOW: split-KV window attention (attn_core/split_kv_window_decode.hpp).
    if (!window_workspace.empty() && attn_core::split_kv_window::admits(block.count, window, Group)) {
        const auto args = dense::bind_prepared_bf16<Policy>(kv_heads, window, 0U, block, view, failure);
        if (device_anchor)
            ring.store_indirect(block.keys, block.values, block.count, device_anchor, nullptr, failure, stream);
        else
            ring.store(block.keys, block.values, block.first_position, block.count, kv_heads, failure, stream);
        if (const auto status = attn_core::split_kv_window::launch<Policy, RowWindow>(args, device_anchor,
                window_workspace, stream); status != hipSuccess)
            return status;
        return attn_core::enqueue_validate_prepared_finite(block, kv_heads * Group, kv_heads, kHeadDim, 0U,
                                                           failure, stream);
    }
    if (!device_anchor && (split_workspace.empty() ||
        dense::block_key_split_plan(block.first_position, block.count, window, RowWindow).splits <= 1U))
        return dense::append_prepared_bf16<Policy, true>(kv_heads, window, 0U, block, view, failure, stream, {}, 1U);
    const auto args = dense::bind_prepared_bf16<Policy>(kv_heads, window, 0U, block, view, failure);
    if (!Policy::valid(args)) return hipErrorInvalidValue;
    if (device_anchor) {
        ring.store_indirect(block.keys, block.values, block.count, device_anchor, nullptr, failure, stream);
        return dense::launch_prepared_bf16_block_replay<Policy, RowWindow>(args, device_anchor, stream, split_workspace);
    }
    ring.store(block.keys, block.values, block.first_position, block.count, kv_heads, failure, stream);
    const unsigned heads = kv_heads * Group;
    const auto splits = dense::block_key_split_capacity(block.count, window);
    using Replay = dense::PreparedBf16BlockPolicy<Policy, RowWindow, true>;
    return dense::launch<Replay, true>({args, device_anchor}, heads, stream, split_workspace.data(), splits);
}

template <bool RowWindow, bool Causal = false>
hipError_t dispatch_hip_block(unsigned heads, unsigned kv_heads, unsigned window,
                              const attn_core::PreparedGqaAttentionRows& block,
                              const attn_core::dense::PreparedBf16Cache& view, const KvRing& ring,
                              unsigned* failure, gpu::Stream stream, const std::uint32_t* device_anchor,
                              std::span<float> split_workspace, std::span<float> window_workspace = {},
                              bool staged_block = false) {
    if (kv_heads == 0U || heads % kv_heads != 0U) return hipErrorInvalidValue;
    switch (heads / kv_heads) {
    case 4U:
        return attend_hip_block<4U, RowWindow, Causal>(kv_heads, window, block, view, ring, failure, stream,
                                                       device_anchor, split_workspace, window_workspace, staged_block);
    case 8U:
        return attend_hip_block<8U, RowWindow, Causal>(kv_heads, window, block, view, ring, failure, stream,
                                                       device_anchor, split_workspace, window_workspace, staged_block);
    default:
        return hipErrorInvalidValue;
    }
}

template <unsigned Group, bool Causal = false>
void attend_hip_blocks(unsigned kv_heads, unsigned window, bool row_window, unsigned rows,
                       std::span<const attn::lanes::PreparedBf16Lane> lanes, const float* q, const float* k,
                       const float* v, float* output, const std::uint16_t* zeros, unsigned* failure,
                       gpu::Stream stream, attn::lanes::DeviceLanePositions positions,
                       attn::lanes::DeviceLaneCaches caches, std::span<float> window_workspace,
                       bool staged_block = false) {
    namespace dense = attn_core::dense;
    const dense::PreparedBf16Args image{q, output, nullptr, nullptr, zeros, failure, rows, kv_heads,
        0U, window, 0U, true, {}, {}, 0U};
    // TURBO STRIX_DRAFT_SPLITKV_WINDOW: split-KV window attention per lane (attn_core/split_kv_window_decode.hpp).
    namespace skw = attn_core::split_kv_window;
    // STRIX_DFLASH_SPLIT_HALF: half tiles per lane; every lane's block rows are read from the packed image (k, v).
    if (staged_block) {
        if (window_workspace.empty() || !skw::admits_half(rows, window, Group))
            check(hipErrorInvalidValue, "attend DFlash split-half block lanes");
        const skw::StagedBlock staged{k, v};
        const auto status = row_window
            ? skw::launch_half_lanes<HipBlockPolicy<Group, true, Causal>, true>(image, lanes, staged,
                                                                                window_workspace, stream, positions,
                                                                                caches)
            : skw::launch_half_lanes<HipBlockPolicy<Group, false, Causal>, false>(image, lanes, staged,
                                                                                  window_workspace, stream, positions,
                                                                                  caches);
        check(status, "attend DFlash split-half block lanes");
        check(attn_core::enqueue_validate_prepared_finite(
            {q, k, v, nullptr, nullptr, output, 0U, rows * static_cast<unsigned>(lanes.size())},
            kv_heads * Group, kv_heads, kHeadDim, 0U, failure, stream), "validate DFlash split-half lanes");
        return;
    }
    if (!window_workspace.empty() && skw::admits(rows, window, Group)) {
        const auto status = row_window
            ? skw::launch_lanes<HipBlockPolicy<Group, true, Causal>, true>(image, lanes, window_workspace, stream,
                                                                           positions, caches)
            : skw::launch_lanes<HipBlockPolicy<Group, false, Causal>, false>(image, lanes, window_workspace, stream,
                                                                             positions, caches);
        check(status, "attend DFlash split-KV window block lanes");
        check(attn_core::enqueue_validate_prepared_finite(
            {q, k, v, nullptr, nullptr, output, 0U, rows * static_cast<unsigned>(lanes.size())},
            kv_heads * Group, kv_heads, kHeadDim, 0U, failure, stream), "validate DFlash split-KV window lanes");
        return;
    }
    const auto status = row_window
        ? dense::launch_prepared_bf16_blocks<HipBlockPolicy<Group, true, Causal>>(image, lanes, stream, positions,
                                                                                  caches)
        : dense::launch_prepared_bf16_blocks<HipBlockPolicy<Group, false, Causal>>(image, lanes, stream, positions,
                                                                                   caches);
    check(status, "attend DFlash block lanes");
}
#endif

// Block rows attend every block row, or with `causal` (Config::causal_block) the block rows up to their own.
// The per-query form bounds the preceding context by each position.
inline void attend(unsigned heads, unsigned kv_heads, unsigned window, bool row_window, unsigned anchor,
                   unsigned rows, const KvRing& ring,
                   const float* q, const float* k, const float* v, float* output, const std::uint16_t* zeros,
                   unsigned* failure, gpu::Stream stream, const std::uint32_t* device_anchor = nullptr,
                   std::span<float> split_workspace = {}, std::span<float> window_workspace = {},
                   bool staged_block = false, bool causal = false) {
#if defined(__HIPCC__)
    const attn_core::PreparedGqaAttentionRows block{q, k, v, nullptr, nullptr, output, anchor, rows};
    const attn_core::dense::PreparedBf16Cache view{ring.keys.data(), ring.values.data(), zeros, ring.slots, true};
    const auto dispatch = [&]<bool RowWindow, bool Causal>() {
        return dispatch_hip_block<RowWindow, Causal>(heads, kv_heads, window, block, view, ring, failure, stream,
                                                     device_anchor, split_workspace, window_workspace, staged_block);
    };
    const auto status = causal
        ? (row_window ? dispatch.template operator()<true, true>() : dispatch.template operator()<false, true>())
        : (row_window ? dispatch.template operator()<true, false>() : dispatch.template operator()<false, false>());
    check(status, "attend DFlash block");
#else
    // Causal block rows on CUDA use the per-query row-window form (ResidentPlan always enables row_window for causal_block).
    if (causal && !row_window)
        throw std::invalid_argument("DFlash device drafter: causal block rows on CUDA require row_window");
    (void)zeros;
    (void)window_workspace;
    (void)staged_block;  // HIP only: the drafter refuses the switch on this backend
    const cuda_core::AttentionDims dims{heads, kv_heads, kHeadDim, 1.0F / std::sqrt(static_cast<float>(kHeadDim)), ring.slots};
    const cuda_core::PreparedBf16Flash policy{nullptr, nullptr, 0U, window, true, !causal, row_window};
    auto* keys = reinterpret_cast<__nv_bfloat16*>(ring.keys.data());
    auto* values = reinterpret_cast<__nv_bfloat16*>(ring.values.data());
    if (split_workspace.empty()) {
        check(cuda_core::append_attention_prepared_bf16(dims, policy, q, k, v, keys, values, anchor, rows, output,
              stream, cuda_core::FlashPipe::pad2, failure, device_anchor), "attend DFlash block");
    } else {
        check(cuda_core::kv_store_prepared_bf16(dims, k, v, keys, values, anchor, rows, true, stream,
                                               device_anchor, window, failure), "store split DFlash block");
        check(cuda_core::attention_prefill_prepared_bf16_split_block(dims, policy, q, keys, values, anchor, rows,
            output, split_workspace, stream, device_anchor), "attend split DFlash block");
        check(attn_core::enqueue_validate_prepared_finite(
            {q, k, v, nullptr, nullptr, output, anchor, rows}, heads, kv_heads, kHeadDim, 0U, failure, stream),
            "validate split DFlash block");
    }
#endif
}

template <bool Indirect>
struct StoreBlockLanes {
    const float* keys;
    const float* values;
    attn::lanes::BlockLaneBlock block;
    attn::lanes::DeviceLanePositions positions;
    attn::lanes::DeviceLaneCaches caches;
    unsigned rows, width;
    unsigned* failure;
    const LaneInput* inputs;  // optional: per-lane store_rows (padded lanes store nothing)
    __device__ void operator()(std::size_t i) const {
        const auto stride = std::size_t{rows} * width;
        const auto index = block.first_row + i / stride;
        const auto lane = Indirect ? caches.resolve(index) : block.lane[i / stride];
        const auto first = index * stride;
        const auto position = positions.resolve(index, lane.first_position);
        StoreIndirectKv{keys + first, values + first, lane.keys, lane.values,
                         &position, inputs ? &inputs[index].store_rows : nullptr, width, lane.cache_slots,
                         failure}(i % stride);
    }
};

inline void attend_blocks(unsigned heads, unsigned kv_heads, unsigned window, bool row_window, unsigned rows,
    std::span<const attn::lanes::PreparedBf16Lane> lanes, const float* q, const float* k, const float* v,
    float* output, const std::uint16_t* zeros, unsigned* failure, gpu::Stream stream,
    attn::lanes::DeviceLanePositions positions = {}, attn::lanes::DeviceLaneCaches caches = {},
    const LaneInput* inputs = nullptr, std::span<float> window_workspace = {}, bool staged_block = false,
    bool causal = false) {
    // One store launch per block lane band, the band of the flash below (attention_prefill_prepared_bf16_blocks).
    // A staged block (STRIX_DFLASH_SPLIT_HALF, HIP) stores nothing: its rows are read from k / v by the attention.
    constexpr auto band = attn::lanes::kMaxPreparedBf16BlockLanes;
    const auto launches = staged_block ? 0U : attn::lanes::launch_count(lanes.size(), band);
    const unsigned width = kv_heads * kHeadDim;
#if defined(__HIPCC__)
    auto* store_failure = failure;
#else
    unsigned* store_failure = nullptr;
#endif
    for (unsigned i = 0; i < launches; ++i) {
        const auto block = attn::lanes::make_block<band>(lanes, i);
        const auto elements = std::size_t{block.count} * rows * width;
        if (caches.directory) {
            transform(elements, StoreBlockLanes<true>{k, v, block, positions, caches, rows, width, store_failure, inputs},
                      stream, "store DFlash block lanes");
        } else {
            transform(elements, StoreBlockLanes<false>{k, v, block, positions, {}, rows, width, store_failure, inputs},
                      stream, "store DFlash block lanes");
        }
    }
#if defined(__HIPCC__)
    if (kv_heads == 0U || heads % kv_heads != 0U) check(hipErrorInvalidValue, "attend DFlash block lanes");
    const auto blocks = [&]<unsigned Group, bool Causal>() {
        attend_hip_blocks<Group, Causal>(kv_heads, window, row_window, rows, lanes, q, k, v, output, zeros, failure,
                                         stream, positions, caches, window_workspace, staged_block);
    };
    switch (heads / kv_heads) {
    case 4U:
        if (causal) blocks.template operator()<4U, true>();
        else blocks.template operator()<4U, false>();
        break;
    case 8U:
        if (causal) blocks.template operator()<8U, true>();
        else blocks.template operator()<8U, false>();
        break;
    default:
        check(hipErrorInvalidValue, "attend DFlash block lanes");
    }
#else
    if (causal && !row_window)
        throw std::invalid_argument("DFlash device drafter: causal block rows on CUDA require row_window");
    (void)zeros;
    (void)window_workspace;
    const cuda_core::AttentionDims dims{heads, kv_heads, kHeadDim, 1.0F / std::sqrt(static_cast<float>(kHeadDim)), 0U};
    const cuda_core::PreparedBf16Flash policy{nullptr, nullptr, 0U, window, true, !causal, row_window};
    check(cuda_core::attention_prefill_prepared_bf16_blocks(dims, policy, {.q = q, .out = output}, rows, lanes, stream, positions, caches),
          "attend DFlash block lanes");
    check(attn_core::enqueue_validate_prepared_finite(
        {q, k, v, nullptr, nullptr, output, 0U, rows * static_cast<unsigned>(lanes.size())},
        heads, kv_heads, kHeadDim, 0U, failure, stream), "validate DFlash block lanes");
#endif
}

#if defined(__HIPCC__)
namespace w6 = lowprec::hip_backend::w6;
#endif

template <class Target>
lowprec::w6::Options w6_options(const Target& target, profile::Name tier) {
#if defined(__HIPCC__)
    bool selector = envcfg::flag("STRIX_DRAFT_SELECTOR_W6", false, EnvFlagMatch::exact);
    if constexpr (requires { target.draft_selector_w6_requested(); })
        selector |= target.draft_selector_w6_requested();
    return lowprec::w6::resolve(tier, envcfg::flag("STRIX_DRAFT_W6", false, EnvFlagMatch::exact), selector,
        envcfg::flag("STRIX_DRAFT_SELECTOR_W6_TILED", false, EnvFlagMatch::exact));
#else
    (void)target;
    (void)tier;
    return {};
#endif
}

}  // namespace device_ops

namespace tensor_projection = lowprec::resident_projection;

// The model adapter may supply a profile-resolved format. Other consumers
// keep the established W6 opt-in and BF16 defaults.
template <class Target>
lowprec::TensorWeight draft_tensor_format(const Target& target, profile::Name tier) {
    if constexpr (requires { target.draft_tensor_format(); }) {
        if (tier == profile::Name::fast || tier == profile::Name::turbo)
            return target.draft_tensor_format();
    }
    return lowprec::TensorWeight::bf16;
}

template <class Target>
lowprec::TensorSchedule draft_tensor_schedule(const Target& target, profile::Name tier) {
    if constexpr (requires { target.draft_tensor_schedule(); }) {
        if (tier == profile::Name::fast || tier == profile::Name::turbo)
            return target.draft_tensor_schedule();
    }
    return lowprec::TensorSchedule::incumbent;
}

// TURBO only, as the target's band: the drafter's 8-bit layer images run rows above kTensorW8A16MaxRows on the shared
// row-band W8A8 body, so a wide lane pass projects each call as one chunk (not one per kTensorProjectionMaxRows rows).
// The drafter proposes; target ids do not depend on its arithmetic. STRIX_DRAFT_W8A8_BAND=0 keeps the 64-row chunks.
template <class Target>
bool draft_w8a8_band(const Target& target, profile::Name tier) {
    if constexpr (requires { target.draft_w8a8_band(); })
        return tier == profile::Name::turbo && target.draft_w8a8_band() &&
               envcfg::flag("STRIX_DRAFT_W8A8_BAND", true, EnvFlagMatch::exact);
    return false;
}

// Projection matrices the target adapter holds as images of its own (strix/spec/dflash/packed_projector.hpp):
// draft_projector() returns the holder or nullptr. The drafter does not upload the matrices it names.
template <class Target>
std::span<const std::string> draft_projector_replaced(Target& target) {
    if constexpr (requires { { target.draft_projector() } -> std::convertible_to<PackedProjector*>; }) {
        if (PackedProjector* projector = target.draft_projector()) return projector->replaced();
    }
    return {};
}

// Opt-in on every backend: no measured receipt decides a default yet (drafter only; target ids do not depend on it).
[[nodiscard]] inline bool context_bf16_requested(profile::Name tier) {
    return (tier == profile::Name::fast || tier == profile::Name::turbo) &&
        envcfg::flag("STRIX_DFLASH_CONTEXT_BF16", false, EnvFlagMatch::exact);
}

// The drafter's config.json + model.safetensors, with optional packed layer linears.
class ResidentWeights {
private:
    struct TensorLayers {
        using Image = tensor_projection::Image;
        std::vector<std::array<std::unique_ptr<Image>, kLayerLinearNames.size()>> linears;
        std::vector<std::string> replaced;
        tensor_projection::WorkspaceShape scratch;
        std::size_t bytes{}, split_k4{}, band_images{};
        unsigned chunk_rows = lowprec::kTensorProjectionMaxRows;  // rows of one layer_dense call
    };

    static TensorLayers pack_tensor_layers(const Config& config, const weight::TensorLookup& lookup,
        device_ops::gpu::Stream stream, lowprec::TensorWeight format, lowprec::TensorSchedule schedule,
        bool keep_context_kv, bool w8a8_band) {
        if (format == lowprec::TensorWeight::bf16) return {};
        const auto device = tensor_projection::Device::current();
        TensorLayers packed;
        const bool w6 = format == lowprec::TensorWeight::w6_group32;
        if (w6 && schedule == lowprec::TensorSchedule::incumbent) schedule = lowprec::TensorSchedule::w6_decode;
        lowprec::w6::Pack pack(w6 ? envcfg::text("STRIX_TENSOR_W6_DRAFT_PACK") : nullptr);
        // CUDA: q/k/v and gate/up as one CTA-local launch each (bitwise the staged per-linear body).
        const bool local_group = envcfg::flag("STRIX_CUDA_DFLASH_LOCAL_GROUP", false, EnvFlagMatch::exact);
        // The row band needs 8-bit wide activations on a by-rows image (bind_w8a8_band).
        const bool band = w8a8_band && (format == lowprec::TensorWeight::int8_row ||
                                        format == lowprec::TensorWeight::e4m3_row);
        packed.linears.resize(config.layers);
        for (unsigned layer = 0U; layer < config.layers; ++layer) {
            for (std::size_t i = 0U; i < kLayerLinearNames.size(); ++i) {
                auto name = layer_linear_name(layer, static_cast<LayerLinear>(i));
                const auto* tensor = lookup.find(name);
                if (!tensor || tensor->wire_dtype != "BF16" || tensor->shape.rank != 2U ||
                    tensor->shape.dims[0] > UINT32_MAX || tensor->shape.dims[1] > UINT32_MAX)
                    throw std::invalid_argument("invalid source for packed DFlash tensor " + name);
                const auto n = static_cast<unsigned>(tensor->shape.dims[0]);
                const auto k = static_cast<unsigned>(tensor->shape.dims[1]);
                const auto packed_rows = pack.find(name, *tensor, n, k);
                const auto role = static_cast<LayerLinear>(i);
                const bool grouped = local_group && role != LayerLinear::o && role != LayerLinear::down;
                auto image = TensorLayers::Image::load(format, device, tensor->payload, n, k, stream, band,
                    schedule, packed_rows, false, lowprec::TensorActivationPolicy::by_rows, false, grouped);
                image->include_workspace(packed.scratch, lowprec::kTensorProjectionMaxRows);
                if (band && image->bind_w8a8_band(device)) ++packed.band_images;
                if (schedule == lowprec::TensorSchedule::w6_draft_split_k4 && image->splits() == 4U)
                    ++packed.split_k4;
                packed.bytes += image->bytes();
                packed.linears[layer][i] = std::move(image);
                if (!keep_context_kv || !is_context_kv(static_cast<LayerLinear>(i)))
                    packed.replaced.push_back(std::move(name));
            }
#if defined(__HIPCC__)
            const auto image = [&](LayerLinear role) {
                return packed.linears[layer][static_cast<std::size_t>(role)].get();
            };
            const std::array<const TensorLayers::Image*, 3> qkv{image(LayerLinear::q), image(LayerLinear::k),
                                                               image(LayerLinear::v)};
            const std::array<const TensorLayers::Image*, 2> gate_up{image(LayerLinear::gate), image(LayerLinear::up)};
            TensorLayers::Image::include_group_workspace(packed.scratch, lowprec::kTensorProjectionMaxRows, qkv);
            TensorLayers::Image::include_group_workspace(packed.scratch, lowprec::kTensorProjectionMaxRows, gate_up);
#endif
        }
        // Every image bound: the 8-bit codes cover the shared chunk, so one call projects a whole wide lane pass
        // (one quantiser and one band launch per projection). Any unbound image keeps the 64-row chunk.
        const auto images = packed.linears.size() * kLayerLinearNames.size();
        if (band && images != 0U && packed.band_images == images) {
            for (const auto& layer : packed.linears)
                for (const auto& image : layer) image->include_band_workspace(packed.scratch);
            packed.chunk_rows = lowprec::tensor_w8a8_workspace_rows(true, 0U);
        }
        return packed;
    }

#if defined(__HIPCC__)
    struct PackedLayers {
        using Image = device_ops::w6::ResidentImage;
        std::vector<std::array<std::unique_ptr<Image>, kLayerLinearNames.size()>> linears;
        std::vector<std::string> replaced;
    };

    static PackedLayers pack_layers(const Config& config, const weight::TensorLookup& lookup,
                                    device_ops::gpu::Stream stream, bool requested, bool keep_context_kv) {
        if (!requested || !lowprec::w6::rows_admitted(config.block) || !device_ops::w6::available()) return {};
        PackedLayers packed;
        packed.linears.resize(config.layers);
        for (unsigned layer = 0; layer < config.layers; ++layer) {
            for (std::size_t index = 0; index < kLayerLinearNames.size(); ++index) {
                auto name = layer_linear_name(layer, static_cast<LayerLinear>(index));
                const auto* tensor = lookup.find(name);
                if (!tensor || tensor->shape.rank != 2U || tensor->shape.dims[0] > UINT32_MAX ||
                    tensor->shape.dims[1] > UINT32_MAX) return {};
                auto image = PackedLayers::Image::from_bf16_slice(tensor->payload,
                    static_cast<unsigned>(tensor->shape.dims[0]), static_cast<unsigned>(tensor->shape.dims[1]), stream);
                if (!image) return {};
                packed.linears[layer][index] = std::move(image);
                if (!keep_context_kv || !is_context_kv(static_cast<LayerLinear>(index)))
                    packed.replaced.push_back(std::move(name));
            }
        }
        return packed;
    }
#endif

public:
    ResidentWeights(Asset asset, device_ops::gpu::Stream stream, bool layer_w6,
                    lowprec::TensorWeight format = lowprec::TensorWeight::bf16,
                    lowprec::TensorSchedule schedule = lowprec::TensorSchedule::incumbent,
                    bool keep_context_kv = false, bool w8a8_band = false,
                    std::span<const std::string> projector_replaced = {})
        : config_(std::move(asset.config)), lookup_(std::move(asset.tensors)),
          tensor_(pack_tensor_layers(config_, lookup_, stream, format, schedule, keep_context_kv, w8a8_band)),
          tensor_workspace_(tensor_.scratch),
#if defined(__HIPCC__)
          packed_(pack_layers(config_, lookup_, stream, layer_w6 && !tensor_bound(), keep_context_kv)),
          plan_(resident_plan(config_, lookup_, 256U,
                              not_uploaded(tensor_bound() ? tensor_.replaced : packed_.replaced, projector_replaced))),
#else
          plan_(resident_plan(config_, lookup_, 256U, not_uploaded(tensor_.replaced, projector_replaced))),
#endif
          storage_(plan_.bytes()), tensors_(weight::ResidentSlices::bind(plan_, storage_.span())),
          bf16_context_kv_(keep_context_kv && packed_layer_weights()) {
        if (!projector_replaced.empty() && packed_layer_weights())
            throw std::invalid_argument("DFlash: the adapter's projector images and packed layer weights are both bound");
#if defined(__HIPCC__)
        core::HipWeightUploader uploader;
#else
        (void)layer_w6;
        cuda::core::WeightUploader uploader;
#endif
        core::WeightSliceLoader loader(uploader, {});
        loader.load_resident(plan_, storage_.span());
        device_ops::gpu::synchronize(stream);
        if (keep_context_kv || packed_layer_weights()) {
            const auto bytes = bf16_context_kv_ ? context_kv_weight_bytes(
                config_.layers, config_.kv_heads * config_.head_dim, config_.hidden) : 0U;
            const auto format_name = bf16_context_kv_ || !packed_layer_weights() ? "bf16" : "packed";
            std::fprintf(stderr, "strix-dflash-context-kv/v1 weights=%s extra_bytes=%llu\n",
                         format_name, static_cast<unsigned long long>(bytes));
        }
        if (tensor_bound()) {
            std::fprintf(stderr, "strix-tensor-draft/v1 format %u packed_bytes %zu replaced %zu band_images %zu/%zu "
                         "chunk_rows %u\n", static_cast<unsigned>(format), tensor_.bytes, tensor_.replaced.size(),
                         tensor_.band_images, tensor_.linears.size() * kLayerLinearNames.size(), tensor_.chunk_rows);
            if (schedule == lowprec::TensorSchedule::w6_draft_split_k4)
                std::fprintf(stderr, "strix-tensor-draft-schedule/v1 %s split_k4 %zu/%zu workspace_bytes %zu\n",
                             lowprec::kW6DraftSplitK4Identity.data(), tensor_.split_k4,
                             tensor_.linears.size() * kLayerLinearNames.size(),
                             tensor_.scratch.bytes());
        }
    }

#if defined(__HIPCC__)
    [[nodiscard]] bool w6_bound() const noexcept { return !packed_.linears.empty(); }
    [[nodiscard]] q6p::Tensor w6(unsigned l, LayerLinear role) const noexcept {
        return packed_.linears[l][static_cast<std::size_t>(role)]->view();
    }
#endif
    [[nodiscard]] bool tensor_bound() const noexcept { return !tensor_.linears.empty(); }
    [[nodiscard]] unsigned tensor_chunk_rows() const noexcept { return tensor_.chunk_rows; }
    [[nodiscard]] bool bf16_context_kv() const noexcept { return bf16_context_kv_; }

    template <class Projection, std::size_t Count>
    void tensor_project(unsigned layer, unsigned width, const float* input, unsigned rows,
        const std::array<Projection, Count>& projections, device_ops::gpu::Stream stream) {
        const auto& images = tensor_.linears[layer];
        std::array<core::ResidentRowProjection, Count> packed{};
        for (std::size_t i = 0U; i < Count; ++i) {
            const auto& p = projections[i];
            packed[i] = {images[static_cast<std::size_t>(p.role)]->matrix(), p.outputs, p.output};
        }
        device_ops::check(tensor_projection::dispatch<Count>(input, width, rows, packed,
            [&images](const weight::ResidentMatrixView& view) -> const TensorLayers::Image* {
                for (const auto& image : images)
                    if (image->matrix().bytes.data() == view.bytes.data()) return image.get();
                return nullptr;
            }, tensor_workspace_, stream,
            [](std::span<const core::Bf16RowProjection>) { return core::row_transforms::invalid; },
            lowprec::TensorEpilogue::bf16), "project packed DFlash tensor group");
    }

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const std::uint16_t* get(const std::string& name) const { return tensors_.bf16(name).data(); }
    [[nodiscard]] const std::uint16_t* layer(unsigned l, const char* rest) const {
        return get("layers." + std::to_string(l) + "." + rest);
    }

private:
    // Names left out of the resident plan: the drafter's own packed images plus the adapter's projector images.
    [[nodiscard]] static std::vector<std::string> not_uploaded(const std::vector<std::string>& packed,
                                                               std::span<const std::string> projector) {
        auto names = packed;
        names.insert(names.end(), projector.begin(), projector.end());
        return names;
    }
    [[nodiscard]] bool packed_layer_weights() const noexcept {
#if defined(__HIPCC__)
        return tensor_bound() || w6_bound();
#else
        return tensor_bound();
#endif
    }

    Config config_;
    weight::TensorLookup lookup_;
    TensorLayers tensor_;
    tensor_projection::Workspace tensor_workspace_;
#if defined(__HIPCC__)
    PackedLayers packed_;
#endif
    weight::ResidentSlicePlan plan_;
    device_ops::gpu::Buffer<std::uint8_t> storage_;
    weight::ResidentSlices tensors_;
    bool bf16_context_kv_;
};

// Measurement and gate-v2 evidence for one device and window regime.
// The default constructor used by production selects unsplit attention.
struct BlockSplitQualification {
    profile::all_on::Tier tier = profile::all_on::Tier::exact;
    bool gate_v2_passed = false;
    std::uint64_t unsplit_ns = 0;
    std::uint64_t split_ns = 0;

    [[nodiscard]] bool admits() const {
        using profile::all_on::Tier;
        return (tier == Tier::fast || tier == Tier::turbo) && gate_v2_passed &&
               split_ns != 0U && split_ns < unsplit_ns;
    }
};

// Target adapter concept (the only model code):
//   gpu::Stream stream();                             the target's stream (the drafter is ordered after its commit)
//   unsigned max_rows();                              rows of one dense launch
//   void dense(const float* in, unsigned width, unsigned rows, std::span<const core::Bf16RowProjection>, gpu::Stream);
//   serve::DeviceSideStream& side_stream();           shared with the target's reply transport
//   const std::uint16_t* embed_table();               BF16 [vocab][hidden]
//   const std::uint16_t* embed_norm();                BF16 gain of the embedding boundary (nullptr: none)
//   float embed_eps();
//   void head(const float* rows, unsigned count, float* logits);  raw head logits [count][vocab_out()]
//   q6p::Tensor prepare_selector_w6(bool tiled);     optional HIP target-owned, unscaled raw head for the selector.
//                                                    A supplied image outlives the drafter and its stream work.
//   unsigned vocab_out();
//   std::span<const std::uint16_t> committed_taps();  BF16 [slot][tap_width], device, flat unless the solo target
//       supplies tap_ring() and serves_taps(position). Batched lanes supply their own flat spans.
// Optional tap contract: TargetTapContract tap_contract() declares where the committed taps are taken
// (strix/spec/target_tap.hpp, e.g. TargetTapPoint::post_mix_stream0 at the model's tap layers); the drafter refuses a
// contract that does not serve its config's tap layers and row width.
// Optional shortlist head (STRIX_DFLASH_SHORTLIST_HEAD): shortlist::Geometry shortlist_geometry() (the static
// rows and the model's control ranges over vocab_out()), shortlist::PressureConfig shortlist_pressure() and one of
//   plane form     bool shortlist_plane_bind(); void shortlist_plane_update(std::span<const shortlist::TailUpdate>);
//                  void head_shortlist(const float* rows, unsigned count, float* logits): the adapter scores the
//                  candidates with its own head into the logit plane [count][vocab_out()] and masks every other id
//                  (row_ops::shortlist_masked_logit), and the pass ranks the plane with the top-k of a full pass. A
//                  candidate's logit is the adapter's full-head logit, and no head image is built;
//   image form     const std::uint16_t* shortlist_head_table(), BF16 [vocab_out()][hidden] head rows with logits =
//                  rows . table^T through the scalar reference scorer (spec/dflash/shortlist_head_kernel.hpp).
// Optional embedding in the checkpoint layout: row_ops::TableRows embed_rows() (Q8_0, Q5_1, Q4_K, Q6_K, BF16, FP16,
// FP32 rows read in place); embed_table() is then unused.
// Optional width planner policy: std::optional<WidthPlannerConfig> width_planner_policy() (or the unconditional
// WidthPlannerConfig width_planner_config()).
// Optional graph binding: graph_context_rows() gives the largest width for
// which padding rounded dense inputs preserves the live rows' arithmetic.
// graph_identity() identifies any mutable target bindings captured by head().
template <class Target>
class Resident final : public ChainDrafter {
    using Projection = core::Bf16RowProjection;

public:
    using ProposalStorage = ResidentBlockProposalStorage;
    using ResidentProposals = ResidentBlockProposals;

    // env: the entry point's preset-bound switch lookup (empty: the process environment), so a switch set such as
    // STRIX_SERVE_PRESET binds the shared drafter levers the same way for the command line and the server.
    Resident(Target target, const std::filesystem::path& dir, profile::Name tier = profile::Name::standard,
             BlockSplitQualification split = {}, unsigned lane_slots = 1U, unsigned cohort_rows = 0U,
             unsigned wide_lanes = 0U, const profile::Lookup& env = {}, float path_gamma = 1.F)
        : Resident(std::move(target), open_asset(dir), tier, split, lane_slots, cohort_rows, wide_lanes, env, path_gamma) {}

private:
    using Rings = std::vector<std::unique_ptr<device_ops::KvRing>>;

    struct LaneContext {
        Rings rings;
        ResidentTapFrontier frontier;
        bool replay_published = false;
    };

    using ReplayLane = attn::lanes::PreparedBf16Lane;
    struct ReplayDirectory {
        explicit ReplayDirectory(std::size_t entries) : host(entries), device(entries) {}
        resident_block_detail::PinnedRows<ReplayLane> host;
        device_ops::gpu::Buffer<ReplayLane> device;
    };

    Resident(Target target, Asset asset, profile::Name tier, BlockSplitQualification split, unsigned lane_slots,
             unsigned cohort_rows, unsigned wide_lanes, const profile::Lookup& env, float path_gamma)
        : target_(std::move(target)), stream_(target_.stream()), vocab_out_(target_.vocab_out()),
          // Retain the measured anchored path by default. The query-relative path uses the host mask.
          plan_(asset.config, vocab_out_, target_.max_rows(), device_ops::kMaxTopK,
                envcfg::flag("STRIX_DFLASH_ROW_WINDOW", false, EnvFlagMatch::exact),
                profile::drafter::context_rows(tier, env)),
          path_gamma_(path_gamma),
          w6_options_(device_ops::w6_options(target_, tier)),
          weights_(std::move(asset), stream_, w6_options_.layers, draft_tensor_format(target_, tier),
                   draft_tensor_schedule(target_, tier), context_bf16_requested(tier), draft_w8a8_band(target_, tier),
                   draft_projector_replaced(target_)),
          c_(weights_.config()),
#if defined(__HIPCC__)
          w6_head_(selector_w6()), w6_activations_(w6_scratch_elements()),
#endif
          lane_slots_(std::max(lane_slots, 1U)), batch_lanes_(batch_capacity(cohort_rows, wide_lanes)),
          managed_round_(cohort_rows != 0U), early_lane_reply_(serve::cheap_mixed_verify(tier)),
          indirect_replay_(serve::speculative_replay_enabled(tier)),
          sampled_batches_(batched_proposals_ && (tier == profile::Name::fast || tier == profile::Name::turbo) &&
                           envcfg::flag("STRIX_DFLASH_BATCH_SAMPLED", true, EnvFlagMatch::exact)),
          draft_runner_({.id = "dflash", .kind = DraftKind::block, .graph = "dflash.block",
                         .block = c_.block, .layers = c_.layers, .noise_token = c_.mask_token,
                         .confidence = "selector_probability"},
                         exec::DraftRunner::DeviceBinding{.key = {.graph_id = 1U},
                            .submit = [this](const exec::ProgramKey&, const exec::StepBlock& step,
                                             std::span<exec::RowOut> picks, std::span<float> confidence) {
                                submit_draft(step, picks, confidence);
                            }}),
          controller_(Drafter::policy(c_), draft_runner_),
          x_(block_rows() * c_.hidden), n_(x_.span().size()), t_(x_.span().size()), branch_(x_.span().size()),
          q_(block_rows() * plan_.query_width), att_(q_.span().size()),
          k_(block_rows() * plan_.kv_width), v_(k_.span().size()),
          gate_(block_rows() * c_.intermediate), up_(gate_.span().size()),
          delta_(block_rows() * std::max(plan_.delta_width, 1U)), zero_(device_ops::kHeadDim), failure_(1U),
          split_workspace_(split_workspace_size(c_, split)),
          window_workspace_(window_workspace_size(c_, tier, block_rows(), env)),
          wide_(std::size_t{plan_.context_chunk} * c_.tap_width()), fused_(std::size_t{plan_.context_chunk} * c_.hidden),
          ck_(std::size_t{plan_.context_chunk} * plan_.kv_width), cv_(ck_.span().size()),
          logits_(proposal_rows() * vocab_out_),
          top_values_(proposal_rows() * device_ops::kTopChunks * plan_.top_k), top_ids_(top_values_.span().size()),
          mid_values_(top_values_.span().size()), mid_ids_(top_values_.span().size()),
          unary_(proposal_rows() * plan_.top_k), cand_(unary_.span().size()),
          hsel_(proposal_rows() * std::max(c_.selector_rank, 1U)),
          edges_(proposal_rows() * plan_.top_k * plan_.top_k), picks_(proposal_rows()),
          confidence_(proposal_rows()) {
        rings_ = make_rings();
        device_ops::gpu::clear(zero_.data(), zero_.span().size_bytes(), stream_);
        device_ops::gpu::synchronize(stream_);
        reserve_solo_reply();
        tap_contract_ = bind_tap_contract();
        bind_width_planner();
        // The block drafter levers resolve through the shared profile resolver (strix/profile/drafter.hpp) over the
        // entry point's lookup; an explicit 1 the tier, backend or sibling lever does not admit is refused there.
        split_half_ = resolve_split_half(tier, env);
        ragged_head_ = profile::drafter::ragged_head(tier, env);
        if (profile::drafter::shortlist_head(tier, kGpuDrafter, shortlist_lookup(tier, env))) bind_shortlist_head();
        if constexpr (requires(const Target& bound) { { bound.shortlist_chain_feed() } -> std::convertible_to<bool>; })
            chain_feed_ = target_.shortlist_chain_feed();
#if defined(__HIPCC__)
        if (tier == profile::Name::fast || tier == profile::Name::turbo) {
            static const bool fused = envcfg::flag("STRIX_HIP_DFLASH_TOPK_FUSED", true, EnvFlagMatch::exact);
            namespace arch = strix::hip::arch;
            fused_top_k_ = fused &&
                arch::target_from_name(arch::detail::current_device_caps().arch) == arch::Target::Gfx1151;
        }
        if (w6_options_.layers || w6_options_.selector)
            std::fprintf(stderr, "DFlash proposal projections %s selector %s\n",
                weights_.w6_bound() ? lowprec::w6::kProjectionIdentity.data() : "reference",
                w6_head_.base ? lowprec::w6::kSelectorIdentity.data() : "reference");
        if (graph_trace_ || w6_options_.selector)
            std::fprintf(stderr, "strix-dflash-draft-binding/v1 tensor_format=%u legacy_w6=%u "
                "candidate_head=%s layers=%u block=%u top_k=%u selector_rank=%u selector_layout=%s\n",
                static_cast<unsigned>(draft_tensor_format(target_, tier)), weights_.w6_bound() ? 1U : 0U,
                w6_head_.base ? lowprec::w6::kSelectorIdentity.data() : "target",
                c_.layers, c_.block, plan_.top_k, c_.selector_rank,
                !w6_head_.base ? "target" : w6_head_.kind == q6p::Kind::q6p32_tiled ? "n16" : "row");
#endif
    }

public:
#if defined(__HIPCC__) || defined(__CUDACC__)
    // Same eight-chain dot and top-k, with proposal rows sharing each weight.
    // Bind before capture. The existing full head plane covers every indexed pass.
    void bind_ordered_draft_head() {
        if (passes_ || !shortlist_ || !shortlist_->table || plan_.top_k != 16U || c_.hidden % 8U ||
            shortlist_->head.table().geometry().candidates() > vocab_out_)
            throw std::invalid_argument("ordered draft head requires a native BF16 shortlist with support 16");
        ordered_head_ = true;
    }

#endif
#if defined(__HIPCC__)
    // A binding belongs to a single, synchronous greedy lane. The image
    // and tap plane have to outlive every recorded draft program.
    void bind_parallel_drafter(ParallelDrafter& executor) {
        if (passes_ || parallel_ || lane_slots_ != 1U || w6_head_.base || (shortlist_ && !shortlist_->table))
            throw std::invalid_argument("parallel draft requires a fresh native single lane with a sliceable head");
        if (executor.trunk() != DraftTrunk::replicated) {
            if (!executor.graphs() || !graph_enabled_ || weights_.tensor_bound() || weights_.w6_bound())
                throw std::invalid_argument("split draft trunk requires native BF16 graph projections");
            if constexpr (requires(Target& t) { { t.draft_projector() } -> std::convertible_to<PackedProjector*>; })
                if (target_.draft_projector())
                    throw std::invalid_argument("split draft trunk cannot slice packed projection images");
        }
        executor.prepare({executor.trunk(), c_.block, c_.layers, c_.hidden, c_.intermediate,
                          plan_.query_width, plan_.kv_width});
        parallel_ = &executor;
    }
#endif
    ~Resident() override {
        if (replay_directory_ || (round_drafts_ && (round_drafts_->pending || round_drafts_->foreground))) {
            try { device_ops::gpu::synchronize(stream_); } catch (...) {
                if (replay_directory_) replay_directory_->host.abandon();
            }
        }
        if (pending_lanes_ != 0U) discard_lane_drafts();
        if (indirect_lane_graphs_.counts().submissions() != 0U)
            serve::print_speculative_replay_receipt("draft_staged_lanes:final", indirect_lane_graphs_.counts(),
                                                    replay_ladder_, indirect_lane_graphs_.limit());
        if (!graph_trace_) return;
        std::fprintf(stderr, "dflash solo readback pinned_replies=%llu pageable_replies=%llu\n",
                     static_cast<unsigned long long>(pinned_replies_),
                     static_cast<unsigned long long>(passes_ - pinned_replies_));
        auto captures = graphs_.instantiations();
        auto launches = graphs_.submissions().launches;
#if defined(__HIPCC__) || defined(__CUDACC__)
        if (exact_) {
            for (const auto& cache : exact_->graphs) if (cache) {
                captures += cache->instantiations();
                launches += cache->submissions().launches;
            }
        }
        if (fused_top_k_graphs_) {
            captures += fused_top_k_graphs_->instantiations();
            launches += fused_top_k_graphs_->submissions().launches;
        }
#endif
        std::fprintf(stderr, "dflash graph captures=%u launches=%llu lane_captures=%u lane_launches=%llu "
                             "staged_lane_captures=%u staged_lane_launches=%llu passes=%llu digest=%016llx\n",
                     captures, static_cast<unsigned long long>(launches),
                     lane_graphs_.instantiations(), static_cast<unsigned long long>(lane_graphs_.submissions().launches),
                     staged_captures(), static_cast<unsigned long long>(staged_runs()),
                     static_cast<unsigned long long>(passes_), static_cast<unsigned long long>(proposal_digest_));
    }

    [[nodiscard]] const Config& config() const noexcept { return c_; }
    [[nodiscard]] std::uint64_t context_identity(std::uint64_t target) const noexcept {
        return context_graph_identity(target, weights_.bf16_context_kv());
    }
    [[nodiscard]] unsigned max_drafts() const noexcept { return plan_.max_drafts(); }
    [[nodiscard]] unsigned projected_tap_frontier() const noexcept { return projected_; }

    // The tap contract the committed taps follow: the adapter's declaration when it makes one, else the drafter's
    // own side over the adapter's plane.
    [[nodiscard]] const TargetTapContract& tap_contract() const noexcept { return tap_contract_; }

    // Width planning (strix/spec/dflash/width_planner.hpp): burst gears per lane slot, the solo and joint cohort
    // verify cuts and the online cost model. Policy only: the caller applies a plan and reports each round back
    // (observe_round, observe_verify_ms, observe_draft_ms).
    // The planner is bound only when the target adapter supplies the model's drafter policy
    // (width_planner_config(): burst and micro-tree thresholds, the cost shape, the route's row caps); nothing of
    // one model is compiled in. The accessors throw while it is unbound.
    [[nodiscard]] bool width_planner_bound() const noexcept { return width_planner_.has_value(); }
    [[nodiscard]] ResidentWidthPlanner& width_planner() { return bound_width_planner(); }
    [[nodiscard]] const ResidentWidthPlanner& width_planner() const { return bound_width_planner(); }
    // The solo pass's verify width (and micro-tree) from the selector probabilities of the last submitted draft, for
    // the solo slot. The reply carries p1 only, so the plan is p2-bounded.
    [[nodiscard]] SoloWidthPlan solo_width_plan(DraftSurvivalCalibration* feedback = nullptr) const {
        return bound_width_planner().plan_solo(solo_slot_, std::span(solo_confidence_).first(solo_drafts_), {},
                                               solo_position_, feedback);
    }
    // Proposal counts of a cohort's next pass from each lane's gear under the verify row budget, for
    // LaneRequest::count. A pass whose lanes differ in count packs only the live head rows when
    // STRIX_DFLASH_RAGGED_HEAD is on. Returns the packed head rows.
    std::uint32_t plan_lane_depths(std::span<const std::uint32_t> slots, std::span<std::uint32_t> depths) const {
        return bound_width_planner().head_depths(slots, depths);
    }

    // The lane slot the solo path (submit_draft) drafts for: its shortlist decision and miss window, and its gear
    // in solo_width_plan(). 0 until the serve layer binds another.
    void bind_solo_slot(unsigned slot) {
        if (slot >= lane_slots_) throw std::out_of_range("DFlash device drafter: solo slot outside the lane slots");
        solo_slot_ = slot;
    }
    [[nodiscard]] unsigned solo_slot() const noexcept { return solo_slot_; }

    // Shortlist head (STRIX_DFLASH_SHORTLIST_HEAD, HIP): the prompt and every committed id feed the hot-rare table
    // and the lane's miss window (strix/spec/dflash/shortlist_head.hpp). No-ops while the head is not bound.
    // The feed is part of the contract: a lane's pass runs the shortlist head only when its prompt or its committed
    // ids since its previous decided pass were reported here. Without that report the pass holds the full head
    // (shortlist::FallbackReason::unfed), so a serve layer that never calls these hooks never drafts from a table
    // that does not follow its stream.
    [[nodiscard]] bool shortlist_head_bound() const noexcept {
#if defined(__HIPCC__) || defined(__CUDACC__)
        return shortlist_.has_value();
#else
        return false;
#endif
    }
    void observe_prompt_tokens([[maybe_unused]] unsigned slot, [[maybe_unused]] std::span<const std::uint32_t> ids) {
#if defined(__HIPCC__) || defined(__CUDACC__)
        if (!shortlist_) return;
        shortlist_->head.observe_prompt(slot, ids);
        shortlist_->fed.at(slot) = 1U;
        if (slot == solo_slot_) {  // a new sequence: no frontier to compare yet
            chain_frontier_.reset();
            chain_gap_ = false;
        }
#endif
    }
    // ids: what the target committed for the slot since its last draft pass, in stream order.
    void observe_committed_tokens([[maybe_unused]] unsigned slot,
                                  [[maybe_unused]] std::span<const std::uint32_t> ids) {
#if defined(__HIPCC__) || defined(__CUDACC__)
        if (!shortlist_) return;
        shortlist_->head.commit(slot, ids);
        shortlist_->fed.at(slot) = 1U;
#endif
    }
    [[nodiscard]] shortlist::Stats shortlist_stats() const {
#if defined(__HIPCC__) || defined(__CUDACC__)
        if (shortlist_) return shortlist_->head.stats();
#endif
        return {};
    }
    [[nodiscard]] unsigned batch_lanes() const noexcept { return batch_lanes_; }
    bool bind_wide_verify(unsigned lanes) {
        if (!round_lookahead_ || !supports_captured_context() || !split_workspace_.span().empty() ||
            lanes < 2U || lanes > batch_lanes_ || !serve::resident_round_inputs_enabled()) return false;
        wide_round_ = true;
        return true;
    }

    [[nodiscard]] bool batches_lane_drafts() const noexcept { return batched_proposals_; }
    [[nodiscard]] std::uint64_t lane_context_bytes() const noexcept {
        return std::uint64_t{c_.layers} * plan_.ring_slots() * plan_.kv_width * 2U * sizeof(std::uint16_t);
    }

    // Serving startup: every slot's draft KV rings, so a wide first batch
    // admits its lanes without allocating. Admission then only resets them.
    void reserve_round_lanes(unsigned slots) {
        const auto count = std::min(slots, lane_slots_);
        if (count < 2U || round_ring_storage_) return;
        lane_contexts_.resize(lane_slots_);
        auto contexts = std::span(lane_contexts_).first(count);
        const auto ring_elements = std::size_t{plan_.ring_slots()} * plan_.kv_width;
        if (ring_elements > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) / 2U / c_.layers / count)
            throw std::runtime_error("DFlash round ring reserve is too large");
        const auto layer_elements = 2U * ring_elements;
        const auto slot_elements = layer_elements * c_.layers;
        // Every span has a stable address for the duration of a captured
        // program. The singleton ring and unreserved slots keep their owners.
        if (std::ranges::all_of(contexts, [](const auto& context) { return context.rings.empty(); })) {
            try {
                round_ring_storage_.emplace(slot_elements * count);
            } catch (const std::runtime_error&) {
                // A device may accept the same budget in smaller allocations.
            }
        }
        if (trace_lane_drafts_)
            std::fprintf(stderr, "dflash-lane-reserve slots=%u bytes=%zu layout=%s\n", count,
                slot_elements * count * sizeof(std::uint16_t), round_ring_storage_ ? "packed" : "per-slot");
        if (!round_ring_storage_) {
            for (auto& context : contexts)
                if (context.rings.empty()) context.rings = make_rings();
            return;
        }
        const auto storage = round_ring_storage_->span();
        for (unsigned slot = 0U; slot < count; ++slot) {
            Rings rings;
            rings.reserve(c_.layers);
            for (unsigned layer = 0U; layer < c_.layers; ++layer) {
                const auto offset = slot * slot_elements + layer * layer_elements;
                rings.push_back(std::make_unique<device_ops::KvRing>(plan_.ring_slots(), plan_.kv_width,
                                                                    storage.subspan(offset, layer_elements),
                                                                    plan_.group));
            }
            contexts[slot].rings = std::move(rings);
        }
    }

    void admit_round_lane(unsigned slot) {
        if (slot >= lane_slots_) throw std::invalid_argument("invalid DFlash draft KV slot");
        lane_contexts_.resize(lane_slots_);
        auto& context = lane_contexts_[slot];
        if (context.rings.empty()) context.rings = make_rings();
        context.frontier.reset();
        if (wide_round_ && round_drafts_)
            round_drafts_->offer_index[slot] = RoundDrafts::kMissing;
    }

    [[nodiscard]] bool has_round_lane(unsigned slot) const {
        return slot < lane_contexts_.size() && !lane_contexts_[slot].rings.empty();
    }

    [[nodiscard]] std::uint64_t resident_round_context_bytes() const {
        if (round_ring_storage_) return round_ring_storage_->span().size_bytes();
        const auto count = std::ranges::count_if(lane_contexts_, [](const auto& context) {
            return !context.rings.empty();
        });
        return lane_context_bytes() * static_cast<std::uint64_t>(count);
    }

    void release_round_lane(unsigned slot, bool chained_successor = false) {
        if (!has_round_lane(slot) || round_ring_storage_) return;
        // The target has settled its speculative reply before retiring the
        // lane. Clear drafter graphs that captured the old physical rings.
        device_ops::gpu::synchronize(stream_);
        lane_graphs_.invalidate();
        staged_lane_graphs_.clear();
        last_round_lanes_.clear();
        if (round_drafts_) {
            round_drafts_->binding = 0U;
            round_drafts_->resident_shapes.clear();
            if (chained_successor && round_drafts_->pending) {
                round_drafts_->offer_index[slot] = RoundDrafts::kMissing;
            } else {
                round_drafts_->pending = false;
                round_drafts_->foreground = false;
                round_drafts_->lanes.clear();
                std::ranges::fill(round_drafts_->offer_index, RoundDrafts::kMissing);
                for (auto& context : lane_contexts_) context.frontier.reset();
            }
        }
        lane_contexts_[slot] = {};
    }

    struct LaneRequest {
        unsigned slot, position, anchor, count;
        std::uint64_t sequence;
        std::span<const std::uint16_t> taps;
        const TokenSampler* sampler = nullptr;
    };
    using LaneOffer = LaneDraftOffer;

private:
    struct RoundDrafts {
        RoundDrafts(unsigned slots, unsigned capacity)
            : seeds(capacity), next(capacity), input(capacity), host(capacity), offer_index(slots, kMissing) {
            ready.reserve();
        }

        static constexpr auto kMissing = std::numeric_limits<std::uint32_t>::max();
        serve::SpeculativeRoundHostBuffer<RoundDraftSeed> seeds;
        device_ops::gpu::Buffer<RoundDraftNext> next;
        device_ops::gpu::Buffer<device_ops::LaneInput> input;
        resident_block_detail::PinnedRows<RoundDraftNext> host;
        std::optional<serve::SpeculativeRoundHostBuffer<RoundDraftTake>> takes;
        ResidentBlockReplies replies;
        ResidentBlockReplies foreground_replies;
        std::vector<LaneRequest> foreground_lanes;
        std::vector<RoundFrontier> successors;
        serve::SpeculativeReplyFence ready;
        std::vector<LaneRequest> lanes;
        std::vector<LaneRequest> padded_lanes;
        std::vector<std::uint32_t> offer_index;

        [[nodiscard]] std::span<const LaneRequest> launch_lanes() const noexcept {
            return padded_lanes.empty() ? std::span(lanes) : std::span(padded_lanes);
        }
        using Shape = std::vector<std::pair<unsigned, unsigned>>;
        struct BoundShape {
            Shape lanes;
            std::uint64_t key;
        };
        Shape shape, next_shape;
        std::vector<BoundShape> resident_shapes;
        std::uint64_t binding = 0U;
        bool pending = false;
        bool host_reply_enqueued = false;
        bool foreground = false;
        bool indirect = false;
        // Device prefix of the round the lookahead advanced (the draft ring's window trait).
        const core::GreedyPrefixPass* window_batch = nullptr;
        const std::uint32_t* window_keeps = nullptr;
        core::ResidentGreedy::DevicePicks window_picks{};
    };

    [[nodiscard]] bool covers_round_inputs(const RoundDrafts& round, std::span<const LaneRequest> lanes) const {
        return round.pending && std::ranges::all_of(lanes, [&](const auto& lane) {
            const auto index = round.offer_index[lane.slot];
            if (index == RoundDrafts::kMissing) return false;
            const auto& prior = round.lanes[index];
            return lane.sequence == prior.sequence && lane.position > prior.position &&
                   lane.position - prior.position <= c_.block && lane.taps.data() == prior.taps.data();
        });
    }

public:
    bool reserve_round_inputs(std::span<LaneRequest> lanes) {
        if (!round_lookahead_ || !supports_captured_context() || failed_ || lanes.empty() || resident_inputs_declined_)
            return false;
        check_lanes(lanes);
        try {
            if (!round_drafts_) round_drafts_.emplace(lane_slots_, std::max(lane_slots_, batch_lanes_));
            if (!round_drafts_->takes) round_drafts_->takes.emplace(lane_slots_);
            if (wide_round_) round_drafts_->foreground_replies.start_device(lanes.size(), max_drafts(), lane_slots_);
        } catch (const std::runtime_error&) {
            resident_inputs_declined_ = true;
            return false;
        }
        auto& round = *round_drafts_;
        if (wide_round_) {
            // Foreground proposals have their own storage. Joining or
            // advancing one lane leaves every other prepared block intact.
            auto takes = round.takes->host();
            std::ranges::fill(takes, RoundDraftTake{});
            round.foreground_lanes.clear();
            for (const auto& lane : lanes) {
                const auto prior = round.offer_index[lane.slot];
                const RoundFrontier expected{lane.sequence, lane.position, lane.anchor, lane.count, true};
                const bool covered = round.pending && prior < round.successors.size() &&
                    round.lanes[prior].taps.data() == lane.taps.data();
                const auto take = take_wide_round_draft(expected, covered ? round.successors[prior] : RoundFrontier{},
                    prior, static_cast<unsigned>(round.foreground_lanes.size()));
                takes[lane.slot] = take;
                if (!take.use_prepared) round.foreground_lanes.push_back(lane);
            }
            last_round_lanes_.assign(lanes.begin(), lanes.end());
            round.pending = false;
            round.foreground = !round.foreground_lanes.empty();
            return true;
        }
        const bool reuse = covers_round_inputs(round, lanes);
        last_round_lanes_.assign(lanes.begin(), lanes.end());  // retain the full next-round request
        const auto takes = round.takes->host();
        std::ranges::fill(takes, RoundDraftTake{});
        for (std::uint32_t i = 0; i < lanes.size(); ++i) {
            auto& lane = lanes[i];
            const auto index = reuse ? round.offer_index[lane.slot] : i;
            if (reuse) lane.count = serve::resident_proposal_depth(lane.count, round.lanes[index].count);
            takes[lane.slot] = {{lane.sequence, lane.position, lane.anchor, lane.count, true}, index, reuse};
        }
        if (reuse) {
            for (const auto& prior : round.lanes) {
                auto& context = lane_contexts_[prior.slot].frontier;
                const auto& take = takes[prior.slot].expected;
                if (take.depth != 0U) context.publish(take.position);
                else context.reset();
            }
        }
        round.pending = false;
        round.foreground = !reuse;
        return true;
    }

    [[nodiscard]] serve::ResidentRoundInputs resident_round_inputs() const {
        const auto& round = *round_drafts_;
        return {round.takes->device(), round.next.data(), round.replies.device_rows().data(), max_drafts(), vocab_out_,
                round.launch_lanes().size(), !round.foreground,
                wide_round_ ? round.foreground_replies.device_rows().data() : nullptr};
    }

    void observe_wide_reply(std::span<const unsigned> top, std::span<const unsigned> keep,
                            std::span<const unsigned> usable, std::span<const std::span<const unsigned>> stops) {
        auto& round = *round_drafts_;
        const auto seeds = round.seeds.host().first(round.lanes.size());
        round.successors.resize(seeds.size());
        for (std::size_t i = 0; i < seeds.size(); ++i) {
            const auto& seed = seeds[i];
            const auto accepted = usable[seed.window] == seed.width ? keep[seed.window] : 0U;
            const auto id = accepted > 0U && accepted <= seed.width ? top[seed.row + accepted - 1U] : vocab_out_;
            const bool stopped = std::ranges::find(stops[seed.window], id) != stops[seed.window].end();
            const auto next = advance_round_draft(seed, accepted, id, stopped, vocab_out_).frontier;
            round.successors[i] = next;
            if (next.ready) lane_contexts_[seed.slot].frontier.publish(next.position);
        }
    }

    void finish_resident_round_inputs(std::span<const ::strix::session::SlotRows> windows,
                                      std::span<const std::uint32_t> usable) noexcept {
        auto& round = *round_drafts_;
        target_.side_stream().retire();
        round.foreground = false;
        auto& indices = round.offer_index;
        const auto takes = round.takes->host();
        for (std::size_t i = 0; i < windows.size(); ++i) {
            const auto& window = windows[i];
            if (takes[window.slot].expected.depth == 0U || usable[i] == window.rows) continue;
            // A stale or bad prior reply may have skipped some tap stores.
            // The foreground fallback will rebuild this lane from its taps.
            if (window.slot < lane_contexts_.size()) lane_contexts_[window.slot].frontier.reset();
            if (!wide_round_) indices[window.slot] = RoundDrafts::kMissing;
        }
    }

    [[nodiscard]] std::uint64_t prepare_round_lookahead(
        std::span<const ::strix::session::SlotRows> windows, std::span<const std::uint32_t> ids, unsigned tap_limit,
        bool resident, unsigned wide_lanes = 0U) {
        if (!round_lookahead_ || !supports_captured_context() || windows.size() < 2U ||
            last_round_lanes_.empty() || last_round_lanes_.size() > windows.size() || tap_limit < c_.block || tap_limit > UINT32_MAX - c_.block)
            return 0U;

        if (!round_drafts_) round_drafts_.emplace(lane_slots_, std::max(lane_slots_, batch_lanes_));
        if (resident && !draft_ring_ && serve::spec_lagged_commit_enabled()) {
            draft_ring_.emplace(std::size_t{kDraftRingDepth} * lane_slots_);
            draft_ring_head_.emplace(1U);
            draft_ring_head_->host()[0] = 0U;
            draft_ring_seen_ = 0U;
        }
        auto& round = *round_drafts_;
        if (round.pending || (wide_lanes != 0U && (!wide_round_ || max_drafts() < serve::WideVerifyPlan::max_drafts ||
            wide_lanes < windows.size() || wide_lanes > batch_lanes_))) return 0U;
        const bool foreground = resident && round.foreground;

        unsigned row = 0U;
        std::size_t next = 0U;
        auto seeds = round.seeds.host();
        for (unsigned i = 0U; i < windows.size(); ++i) {
            const auto& window = windows[i];
            if (next < last_round_lanes_.size() && window.slot == last_round_lanes_[next].slot) {
                const auto& lane = last_round_lanes_[next];
                if (lane.sampler || window.rows > c_.block || row >= ids.size() || ids[row] != lane.anchor ||
                    (wide_lanes == 0U && lane.position > tap_limit) || target_.lane_sequence(lane.slot) != lane.sequence ||
                    (!foreground && lane_contexts_[lane.slot].frontier.position(lane.sequence) != lane.position))
                    return 0U;
                seeds[next++] = {{lane.taps.data(), lane.position, 0U, lane.position, lane.anchor},
                    {lane.sequence, lane.position, lane.anchor, lane.count, false}, tap_limit, row, window.rows, i, lane.slot};
            }
            row += window.rows;
        }
        if (row != ids.size() || next != last_round_lanes_.size()) return 0U;
        const auto capacity = std::max(lane_slots_, batch_lanes_);
        round.replies.start_device(wide_lanes != 0U ? wide_lanes : next, max_drafts(), capacity);
        if (!resident) round.replies.reserve_pinned();
        if (foreground) enqueue_foreground_round(round,
            wide_round_ ? std::span<const LaneRequest>(round.foreground_lanes) : std::span<const LaneRequest>(last_round_lanes_));
        round.lanes.assign(last_round_lanes_.begin(), last_round_lanes_.end());
        std::ranges::fill(round.offer_index, RoundDrafts::kMissing);
        for (std::uint32_t i = 0; i < round.lanes.size(); ++i) round.offer_index[round.lanes[i].slot] = i;

        round.padded_lanes.clear();
        round.indirect = false;
        if (wide_lanes != 0U) {
            if (!publish_replay_rings(round.lanes)) return 0U;
            // Padded blocks can resolve a valid ring but have no tap writes,
            // proposal depth or prior context. Packed replies mask them.
            const auto& first = round.lanes.front();
            RoundDraftSeed inactive{};
            inactive.slot = first.slot;
            auto padding = seeds.first(wide_lanes).subspan(next);
            std::ranges::fill(padding, inactive);
            round.padded_lanes.assign(round.lanes.begin(), round.lanes.end());
            round.padded_lanes.resize(wide_lanes, {first.slot, 0U, 0U, 0U, 0U, {}});
            round.indirect = true;
            constexpr std::array depth{serve::WideVerifyPlan::max_drafts};
            return serve::indirect_draft_shape(wide_lanes, depth);
        }
        if ((indirect_replay_ || wide_round_) && split_workspace_.span().empty()) {
            std::array<unsigned, serve::kReplayDraftPasses> depths{};
            std::size_t passes = 0U;
            for_each_block_batch(std::span<const LaneRequest>(round.lanes), batch_lanes_, [&](auto batch, std::size_t) {
                if (passes < depths.size()) depths[passes] = std::ranges::max(batch, {}, &LaneRequest::count).count;
                ++passes;
            });
            const auto shape = passes <= depths.size() ? serve::indirect_draft_shape(
                static_cast<unsigned>(round.lanes.size()), std::span(depths).first(passes)) : 0U;
            if (shape != 0U && publish_replay_rings(round.lanes)) {
                round.indirect = true;
                return shape;
            }
        }
        round.next_shape.clear();
        for_each_block_batch(std::span<const LaneRequest>(round.lanes), batch_lanes_, [&](auto batch, std::size_t) {
            const auto depth = std::ranges::max(batch, {}, &LaneRequest::count).count;
            for (const auto& lane : batch) round.next_shape.emplace_back(lane.slot, depth);
        });
        return bind_round_shape(round, resident);
    }

    void enqueue_round_lookahead(const core::CohortGreedyPrefix& prefix, const core::ResidentGreedy& greedy,
                                 bool resident) {
        auto& round = *round_drafts_;
        const auto* batch = prefix.device_batch();
        device_ops::transform(round.launch_lanes().size(), serve::AdvanceRoundDrafts{
            round.seeds.device(), prefix.device_keeps(), batch->stops, batch->stop_offsets,
            greedy.device_picks(), round.next.data(), vocab_out_, resident ? prefix.device_usable() : nullptr},
            stream_, "advance DFlash round frontiers");
        round.window_batch = resident ? batch : nullptr;
        round.window_keeps = prefix.device_keeps();
        round.window_picks = greedy.device_picks();
    }

    // Class scope, not function-local: nvcc rejects a type local to a host function as a __global__ template argument.
    struct PrepareRoundInput {
        const RoundDraftNext* next;
        device_ops::LaneInput* input;
        bool padded;
        std::size_t live;
        __device__ void operator()(std::size_t i) const {
            input[i] = device_ops::round_lane_input(next[i], padded, i < live);
        }
    };
    struct SeedRoundForeground {
        const RoundDraftTake* takes;
        RoundDraftNext* next;
        device_ops::LaneInput* inputs;
        __device__ void operator()(std::size_t slot) const {
            const auto& take = takes[slot];
            const auto& offer = take.expected;
            if (offer.depth == 0U || take.use_prepared) return;
            if (next) next[take.index] = {{}, offer, static_cast<unsigned>(slot)};
            inputs[take.index] = {offer.anchor, offer.position, offer.depth, 0.0, 0U, false, static_cast<unsigned>(slot)};
        }
    };

    void enqueue_round_drafts(bool capturing, bool resident) {
        serve::step_family(serve::StepFamily::drafter, stream_);  // STRIX_STEP_FAMILY_TIMER: cohort route drafter
        auto& round = *round_drafts_;
        const auto physical = round.launch_lanes();
        if (trace_lane_drafts_ && (capturing || last_successor_receipt_lanes_ != physical.size())) {
            std::fprintf(stderr,
                "strix-dflash-batch/v1 phase=successor lanes=%zu physical_lanes=%zu block_rows=%zu "
                "passes=%zu batch_lanes=%u context_chunk=%u pointwise=%u indirect=%u capture=%u\n",
                round.lanes.size(), physical.size(), physical.size() * c_.block,
                (physical.size() + batch_lanes_ - 1U) / batch_lanes_, batch_lanes_, context_chunk(),
                unsigned{batch_pointwise_}, unsigned{round.indirect}, unsigned{capturing});
            last_successor_receipt_lanes_ = physical.size();
        }
        device_ops::transform(physical.size(), PrepareRoundInput{round.next.data(), round.input.data(), !round.padded_lanes.empty(),
                              round.padded_lanes.empty() ? physical.size() : round.lanes.size()},
                              stream_, "prepare resident round proposals");
        for_each_block_batch(physical, batch_lanes_, [&](auto lanes, std::size_t first) {
            device_ops::gpu::clear(failure_.data(), sizeof(unsigned), stream_);
            project_round_context(lanes, round.next.data() + first, round.indirect);
            const auto depth = round.padded_lanes.empty() ? std::ranges::max(lanes, {}, &LaneRequest::count).count
                                                          : serve::WideVerifyPlan::max_drafts;
            forward_lane_blocks(lanes, depth, nullptr, false, round.input.data() + first, false, true, round.indirect);
            round.replies.enqueue(first, lanes.size(), depth, picks_.data(), confidence_.data(), failure_.data(), stream_);
        });
        if (resident) enqueue_draft_ring(round);
        if (!resident) enqueue_round_readback(round, capturing);
    }

    // STRIX_SPEC_LAGGED_COMMIT: the next round's drafter inputs (bonus, accepted taps, frontier, chained drafts) per
    // slot in a device ring, written from the device greedy prefix and the drafts just enqueued.
    void enqueue_draft_ring(const RoundDrafts& round) {
        if (!draft_ring_ || !round.window_batch) return;
        const auto lanes = round.launch_lanes().size();
        using Window = serve::DraftWindowPicks<core::ResidentGreedy::DevicePicks, resident_block_detail::Pick>;
        const Window window{round.window_picks, round.window_batch->rows, round.window_keeps,
            round.replies.device_rows().data(), max_drafts(), vocab_out_};
        device_ops::transform(lanes, WriteDraftRing<Window>{round.seeds.device(), round.next.data(), window,
            draft_ring_view(true), vocab_out_, static_cast<unsigned>(lanes)}, stream_, "write DFlash draft ring");
        device_ops::transform(1U, AdvanceDraftRingHead{draft_ring_head_->device()}, stream_,
            "publish DFlash draft ring");
    }

    [[nodiscard]] DraftRingView draft_ring_view(bool device) const {
        return {device ? draft_ring_->device() : draft_ring_->host().data(),
                device ? draft_ring_head_->device() : draft_ring_head_->host().data(), lane_slots_};
    }

    // Host check of the newest ring entries against round N's reply (after finish_resident_round_inputs). A lane
    // that does not match leaves the ring (not ready) and reads synchronously. Returns the mismatching lanes.
    unsigned reconcile_resident_round_inputs(std::span<const unsigned> top, std::span<const unsigned> keep,
                                             std::span<const unsigned> usable,
                                             std::span<const std::span<const unsigned>> stops) {
        if (!draft_ring_ || !round_drafts_) return 0U;
        // A check, not a gate: it runs at the collect of round N and never waits for work queued after N (a round
        // N+1 submitted ahead reads the device ring itself). A busy stream leaves the newest entry unchecked; the
        // host view is then not reconciled and the next round is device-planned (serve::ApplyDraftRingRows).
        if (!draft_stream_idle()) {
            ++draft_ring_unchecked_;
            return 0U;
        }
        const auto head = draft_ring_head_->host()[0];
        if (head == draft_ring_seen_) return 0U;
        const bool fresh = head == draft_ring_seen_ + 1U;
        draft_ring_seen_ = head;
        const auto ring = draft_ring_view(false);
        // A skipped or wrapped head: no entry was checked against a reply, every slot of both entries leaves the ring.
        if (!fresh) {
            invalidate_draft_ring(ring);
            return 0U;
        }
        const auto& round = *round_drafts_;
        unsigned mismatches = 0U;
        draft_ring_checked_.assign(ring.slots, false);
        draft_ring_expected_.assign(ring.slots, RoundFrontier{});
        for (const auto& seed : round.seeds.host().first(round.launch_lanes().size())) {
            if (seed.width == 0U || seed.slot >= ring.slots || seed.window >= keep.size() ||
                seed.window >= usable.size() || seed.window >= stops.size() || seed.row + seed.width > top.size())
                continue;
            auto& entry = ring.at(seed.slot, head - 1U);
            const auto expected = expect_draft_ring_next(seed, top, keep, usable, stops[seed.window], vocab_out_);
            // The resident round keeps the chained drafts on the device: the chain is checked for form, not bits.
            if (!reconcile_draft_ring(entry, expected, keep[seed.window], vocab_out_)) {
                entry.next.frontier.ready = false;
                ++mismatches;
            } else {
                draft_ring_checked_[seed.slot] = true;
                draft_ring_expected_[seed.slot] = expected.frontier;
            }
        }
        // A slot this round did not write (or did not check) still holds an older round's entry at head - 1.
        for (unsigned slot = 0U; slot < ring.slots; ++slot)
            if (!draft_ring_checked_[slot]) ring.at(slot, head - 1U).next.frontier.ready = false;
        draft_ring_mismatches_ += mismatches;
        return mismatches;
    }
    [[nodiscard]] std::uint64_t draft_ring_mismatches() const noexcept { return draft_ring_mismatches_; }
    [[nodiscard]] std::uint64_t draft_ring_unchecked() const noexcept { return draft_ring_unchecked_; }

    // Non-blocking: true when every operation queued on the drafter's stream has completed.
    [[nodiscard]] bool draft_stream_idle() const {
#if defined(__HIPCC__)
        const auto status = hipStreamQuery(stream_);
        if (status == hipErrorNotReady) return false;
        device_ops::gpu::check(status, "query DFlash draft ring");
#else
        const auto status = cudaStreamQuery(stream_);
        if (status == cudaErrorNotReady) return false;
        device_ops::gpu::check(status, "query DFlash draft ring");
#endif
        return true;
    }

    // Lagged round N+1 (STRIX_SPEC_LAGGED_COMMIT): the host view of the ring once its newest round was reconciled
    // (reconcile_resident_round_inputs ran for the current head); otherwise nullopt and the round stays synchronous.
    [[nodiscard]] std::optional<DraftRingView> reconciled_draft_ring() const {
        if (!draft_ring_ || draft_ring_head_->host()[0] == 0U || draft_ring_head_->host()[0] != draft_ring_seen_)
            return std::nullopt;
        return draft_ring_view(false);
    }
    // Device view for the table-side apply (serve::ApplyDraftRingRows); nullopt without a ring.
    [[nodiscard]] std::optional<DraftRingView> device_draft_ring() const {
        if (!draft_ring_) return std::nullopt;
        return draft_ring_view(true);
    }

    // The lookahead of round N+1 seeded from the ring head instead of host ids: each window's first row is the
    // entry's bonus and the following rows its chained drafts. The lease is the host's own: the target's sequence and
    // the frontier (position, anchor, depth) the host computed from round N's reply at reconcile, never the entry's.
    // A lane whose entry is not ready, was not reconciled, whose lease does not match, whose start is not `starts[i]`
    // (the caller's planned window start) or whose chain does not cover the window returns 0 (synchronous path).
    [[nodiscard]] std::uint64_t prepare_round_lookahead_from_ring(std::span<const ::strix::session::SlotRows> windows,
                                                                  std::span<const std::uint32_t> starts,
                                                                  unsigned tap_limit, bool resident,
                                                                  unsigned wide_lanes = 0U) {
        const auto ring = reconciled_draft_ring();
        if (!ring || starts.size() != windows.size()) return 0U;
        ring_ids_.clear();
        for (std::size_t i = 0; i < windows.size(); ++i) {
            const auto& window = windows[i];
            const auto* entry = newest_draft_ring_entry(*ring, window.slot);
            if (entry == nullptr || window.slot >= draft_ring_checked_.size() || !draft_ring_checked_[window.slot] ||
                window.slot >= draft_ring_expected_.size() || draft_window_start_mismatch(*entry, starts[i]))
                return 0U;
            const auto& frontier = draft_ring_expected_[window.slot];
            const RoundFrontier expected{target_.lane_sequence(window.slot), frontier.position, frontier.anchor,
                                         frontier.depth, true};
            const bool covered = apply_draft_ring_window(*ring, window.slot, expected, window.rows,
                [&](unsigned, std::uint32_t token, std::uint32_t) { ring_ids_.push_back(token); });
            if (!covered) return 0U;
        }
        return prepare_round_lookahead(windows, ring_ids_, tap_limit, resident, wide_lanes);
    }
    [[nodiscard]] std::span<const std::uint32_t> ring_round_ids() const noexcept { return ring_ids_; }

    void round_drafts_submitted(bool resident) noexcept {
        round_drafts_->pending = !wide_round_ || !round_drafts_->padded_lanes.empty();
        round_drafts_->host_reply_enqueued = !resident;
    }

    bool reuse_round_drafts(std::span<const LaneRequest> lanes, std::span<LaneOffer> offers) {
        if (!round_drafts_ || !round_drafts_->pending) return false;
        auto& round = *round_drafts_;
        round.pending = false;
        if (wide_round_) return false;
        // The target may have returned at the earlier event. Wait for the
        // proposal and its frontier together before exposing either.
        if (!round.host_reply_enqueued) enqueue_round_readback(round, false);
        round.ready.wait();
        round.replies.publish_pinned_read();
        const auto next = round.host.span();
        bool hit = !lanes.empty() && lanes.size() == round.lanes.size();
        for (std::size_t i = 0; hit && i < lanes.size(); ++i) {
            const auto& lane = lanes[i];
            hit = !lane.sampler && lane.slot == round.lanes[i].slot &&
                  next[i].frontier == RoundFrontier{lane.sequence, lane.position, lane.anchor, lane.count, true};
        }
        if (hit) {
            try {
                for (std::size_t i = 0; i < lanes.size(); ++i)
                    round.replies.offer(i, lanes[i].count, vocab_out_, true, offers[i]);
                for (const auto& lane : lanes) lane_contexts_[lane.slot].frontier.publish(lane.position);
                last_round_lanes_.assign(lanes.begin(), lanes.end());
                ++round_reused_drafts_;
                return true;
            } catch (const std::runtime_error&) {
                // A failed lookahead can be retried from committed target taps.
            }
        }
        for (const auto& lane : round.lanes) lane_contexts_[lane.slot].frontier.reset();
        return false;
    }

    // The opt-in host chain can keep ready lanes across a changed grant.
    // nullopt leaves the whole grant to the caller's usual foreground path.
    // A partial hit drafts only the remaining lanes and counts as a miss.
    std::optional<bool> reuse_chained_round_drafts(std::span<const LaneRequest> lanes, std::span<LaneOffer> offers) {
        if (!round_drafts_ || !round_drafts_->pending) return std::nullopt;
        auto& round = *round_drafts_;
        round.ready.wait();  // the host-fed tail already enqueued the readback
        round.replies.publish_pinned_read();
        std::vector<std::size_t> foreground_indices;
        const auto reuse = [&](std::size_t i, std::uint32_t prior) {
            const auto& lane = lanes[i];
            try {
                round.replies.offer(prior, lane.count, vocab_out_, true, offers[i]);
            } catch (const std::runtime_error&) {
                return false;  // retry a bad reply from this lane's committed taps
            }
            lane_contexts_[lane.slot].frontier.publish(lane.position);
            return true;
        };
        reconcile_host_round_drafts(lanes, std::span<const LaneRequest>(round.lanes), round.host.span(),
            round.offer_index, foreground_indices, reuse, [&](auto slot) { lane_contexts_[slot].frontier.reset(); });
        round.pending = false;
        const auto reused = lanes.size() - foreground_indices.size();
        if (reused == 0U) return std::nullopt;

        if (!foreground_indices.empty()) {
            std::vector<LaneRequest> foreground;
            foreground.reserve(foreground_indices.size());
            for (const auto index : foreground_indices) foreground.push_back(lanes[index]);
            std::vector<LaneOffer> fresh(foreground.size());
            draft_lanes(foreground, fresh);
            for (std::size_t i = 0; i < fresh.size(); ++i) offers[foreground_indices[i]] = std::move(fresh[i]);
        }
        last_round_lanes_.assign(lanes.begin(), lanes.end());
        ++round_reused_drafts_;
        return reused == lanes.size() && reused == round.lanes.size();
    }

    [[nodiscard]] std::uint64_t round_reused_drafts() const noexcept { return round_reused_drafts_; }

    [[nodiscard]] bool samples_lane_draft(const TokenSampler& sampler) const noexcept {
        return sampled_batches_ && c_.selector_rank != 0U && sampler.coupled() && sampler.policy().temperature > 0.0F &&
            !sampler.rng_digest() && sampler.options().force_reject_row == TokenSamplerOptions::forced_rejection_off &&
            device_draft_sampling_enabled(sampler.policy());
    }

    // The target supplies committed taps. Tentative block rows live only in
    // this drafter's rings and are overwritten by the next committed delta.
    void draft_lanes(std::span<const LaneRequest> lanes, std::span<LaneOffer> offers) {
        if (lanes.size() != offers.size()) throw std::invalid_argument("invalid DFlash lane offer extent");
        if (lanes.empty()) return;
        if (reuse_round_drafts(lanes, offers)) return;
        if (batched_proposals_) {
            (void)enqueue_lane_drafts(lanes);
            finish_lane_drafts(offers);
            return;
        }
        check_lanes(lanes);
        const auto forward = [&](auto batch, std::size_t first) {
            draft_lane_pass(batch, first, lanes.size() <= batch_lanes_);
        };
        const auto publish = [&](std::size_t i, const LaneRequest& lane) {
            lane_replies_.offer(i, lane.count, vocab_out_, true, offers[i]);
        };
        resident_draft_transaction([&] {
            lane_contexts_.resize(lane_slots_);
            if (resident_runtime_enabled()) {
                lane_replies_.collect(lanes, batch_lanes_, max_drafts(), stream_, forward, publish);
            } else {
                lane_replies_.start(lanes.size(), max_drafts());
                for_each_block_batch(lanes, batch_lanes_, forward);
                lane_replies_.read(stream_);
                for (std::size_t i = 0; i < lanes.size(); ++i) publish(i, lanes[i]);
            }
            target_.side_stream().retire();
        }, [&] {
            discard_lane_drafts();
            for (auto& offer : offers) offer = {};
        });
    }

    // Device consumers can enqueue against this lane-major image on stream().
    // It has max_drafts() columns per lane, with LaneRequest::count live picks.
    // Finish the outstanding round before another operation reuses this owner.
    [[nodiscard]] std::span<const resident_block_detail::Pick> enqueue_lane_drafts(std::span<const LaneRequest> lanes,
                                                                                 bool readback = true) {
        if (!batched_proposals_) throw std::logic_error("DFlash batched proposal submission is disabled");
        check_lanes(lanes);
        last_round_lanes_.clear();
        if (lanes.empty()) return {};
        return resident_draft_transaction([&] {
            const auto start = draft_trace_stamp();
            lane_context_rows_ = 0U;
            lane_context_batches_ = 0U;
            const auto captures_before = staged_captures();
            const auto runs_before = staged_runs();
            lane_contexts_.resize(lane_slots_);
            lane_replies_.start_device(lanes.size(), max_drafts(), lane_slots_);
            if (readback) lane_replies_.reserve_pinned();
            if (!lane_input_host_) lane_input_host_.emplace(lane_slots_);
            if (!lane_input_device_) lane_input_device_.emplace(lane_slots_);
            const auto input = lane_input_host_->span().first(lanes.size());
            for (std::size_t i = 0; i < lanes.size(); ++i) {
                const auto& lane = lanes[i];
                input[i] = {lane.anchor, lane.position, lane.count};
                input[i].slot = lane.slot;
                if (lane.sampler) {
                    const auto& policy = lane.sampler->policy();
                    input[i].temperature = policy.temperature;
                    input[i].rng_key = speculation_rng_detail::identity_key(lane.sampler->rng_identity());
                    input[i].argmax = policy.temperature < lane.sampler->options().argmax_draft_below;
                }
            }
            for (const auto& lane : lanes) {
                auto& context = lane_contexts_[lane.slot];
                if (context.rings.empty()) context.rings = make_rings();
            }
            device_ops::gpu::copy(lane_input_device_->data(), input.data(), input.size_bytes(),
                                  device_ops::gpu::host_to_device, stream_);
            for_each_block_batch(lanes, batch_lanes_, [&](auto batch, std::size_t first) {
                const bool sampled = std::ranges::any_of(batch, [](const auto& lane) { return lane.sampler != nullptr; });
                draft_lane_pass(batch, first, false, lane_input_device_->data() + first, sampled);
            });
            if (readback && early_lane_reply_ && lanes.size() > 1U) lane_replies_.submit_pinned_read(stream_);
            pending_lanes_ = lanes.size();
            last_round_lanes_.assign(lanes.begin(), lanes.end());
            if (trace_lane_drafts_) {
                lane_submit_ms_ = draft_trace_ms(draft_trace_stamp() - start);
                lane_graph_captures_ = staged_captures() - captures_before;
                lane_graph_runs_ = staged_runs() - runs_before;
            }
            return lane_replies_.device_rows();
        }, [&] { discard_lane_drafts(); });
    }

    bool reserve_sampled_round_inputs(std::span<const LaneRequest> lanes) {
        if (!sampled_batches_ || failed_ || pending_lanes_ != 0U || lanes.empty() ||
            (round_drafts_ && round_drafts_->pending)) return false;
        check_lanes(lanes);
        try {
            if (!sampled_round_takes_) sampled_round_takes_.emplace(lane_slots_);
            sampled_round_lanes_.assign(lanes.begin(), lanes.end());
        } catch (const std::runtime_error&) {
            return false;
        }
        const auto takes = sampled_round_takes_->host();
        std::ranges::fill(takes, RoundDraftTake{});
        for (std::uint32_t i = 0U; i < lanes.size(); ++i) {
            const auto& lane = lanes[i];
            takes[lane.slot] = {{lane.sequence, lane.position, lane.anchor, lane.count, true}, i};
        }
        return true;
    }

    [[nodiscard]] serve::ResidentRoundInputs enqueue_sampled_round_inputs() {
        const auto picks = enqueue_lane_drafts(sampled_round_lanes_, false);
        return {sampled_round_takes_->device(), nullptr, picks.data(), max_drafts(), vocab_out_};
    }

    void finish_sampled_round_inputs(std::span<const ::strix::session::SlotRows> windows,
                                     std::span<const std::uint32_t> usable) noexcept {
        if (pending_lanes_ == 0U) return;
        for (std::size_t i = 0U; i < windows.size(); ++i) {
            if (usable.empty() || usable[i] < windows[i].rows)
                lane_contexts_[windows[i].slot].frontier.reset();
        }
        target_.side_stream().retire();
        pending_lanes_ = 0U;
    }

    void finish_lane_drafts(std::span<LaneOffer> offers) {
        if (pending_lanes_ == 0U || offers.size() != pending_lanes_)
            throw std::logic_error("DFlash lane reply does not match the outstanding round");
        resident_draft_transaction([&] {
            const auto start = draft_trace_stamp();
            const bool early = early_lane_reply_ && pending_lanes_ > 1U;
            if (early) lane_replies_.receive_pinned_read();
            else lane_replies_.read_pinned(stream_);
            if (trace_lane_drafts_) {
                std::fprintf(stderr,
                    "dflash-lane-reply lanes=%zu passes=%zu block_rows=%zu early_copy=%u "
                    "submit_ms=%.3f reply_wait_ms=%.3f context_rows=%zu context_batches=%u "
                    "captures=%u graph_runs=%llu\n",
                    pending_lanes_, (pending_lanes_ + batch_lanes_ - 1U) / batch_lanes_,
                    pending_lanes_ * c_.block, unsigned{early}, lane_submit_ms_,
                    draft_trace_ms(draft_trace_stamp() - start), lane_context_rows_, lane_context_batches_,
                    lane_graph_captures_, static_cast<unsigned long long>(lane_graph_runs_));
            }
            const auto input = lane_input_host_->span().first(pending_lanes_);
            for (std::size_t i = 0; i < input.size(); ++i) {
                lane_replies_.offer(i, input[i].count, vocab_out_, true, offers[i]);
            }
            pending_lanes_ = 0U;
            target_.side_stream().retire();
        }, [&] {
            discard_lane_drafts();
            for (auto& offer : offers) offer = {};
        });
    }

#if !defined(__HIPCC__)
    struct RowWeightOffer {
        std::string_view tensor;
        lowprec::Candidate<lowprec::GemmQContract> exact;
        lowprec::Candidate<lowprec::GemmQContract> candidate;
        lowprec::OperandView pack;
        std::span<std::uint16_t> activations;
        std::span<float> partials;
        lowprec::RowWeightPlan plan;
        std::uint64_t image_generation = 0;
        bool fixed_storage = false;
    };

    // The caller pins the packed image, identity strings and both workspaces
    // for the drafter's lifetime. Resolve before capture or tap projection.
    [[nodiscard]] std::string_view bind_row_weight(const RowWeightOffer& offer, lowprec::DeviceCaps caps,
                                                  lowprec::Tier tier) {
        namespace body = cuda::core::lowprec;
        const auto& shape = offer.plan;
        const auto& contract = offer.candidate.contract;
        if (projection_binding_frozen_ || failed_ || weights_.tensor_bound() || !shape || shape.k == 0U ||
            shape != lowprec::row_weight_plan(shape.m, shape.n, shape.k, shape.splits) || offer.image_generation == 0U ||
            (offer.tensor != "fc.weight" && !offer.tensor.starts_with("layers.")) ||
            (!offer.tensor.ends_with("_proj.weight") && offer.tensor != "fc.weight") ||
            contract.a != lowprec::Operand{lowprec::Format::bf16} || contract.b != lowprec::int8_row_weight ||
            contract.output != lowprec::Format::fp32 || lowprec::row_weight_matrix(contract) == lowprec::MatrixClass::none ||
            shape.m > offer.activations.size() / shape.k)
            throw std::invalid_argument("invalid resident DFlash row-weight offer");
        const auto* source = weights_.get(std::string(offer.tensor));
        if (std::ranges::any_of(row_weights_, [&](const auto& bound) {
            return source == bound.source && shape.m == bound.launch.plan.m;
        })) throw std::invalid_argument("duplicate resident DFlash row-weight offer");

        auto candidate = offer.candidate;
        body::RowWeightLaunch launch{};
        candidate.matrix = lowprec::row_weight_matrix(contract);
        candidate.native_body = candidate.native_body &&
            body::prepare_row_weight(contract, shape, false, launch) == cudaSuccess;
        const auto resolved = offer.fixed_storage ? lowprec::resolve_required(caps, tier, offer.exact, candidate) :
            lowprec::resolve(caps, tier, offer.exact, std::span{&candidate, 1U});
        if (!resolved || resolved.identity() == offer.exact.identity) return resolved.identity();
        if (!offer.pack.data || !offer.pack.scales ||
            (resolved.body == lowprec::Body::native && offer.partials.size_bytes() < shape.scratch_bytes))
            throw std::invalid_argument("resident DFlash row-weight storage is incomplete");
        // Fixed-storage fallback uses the same geometry for the dequant body.
        if (!launch.plan) launch.plan = shape;
        row_weights_.push_back({source, resolved, offer.pack, offer.activations, offer.partials, launch,
                                offer.image_generation, is_context_projection(offer.tensor)});
        return resolved.identity();
    }

    // Include this along with the target identity and the arena epoch in the
    // captured program key. No alternate image has the reference identity.
    [[nodiscard]] std::uint64_t row_weight_graph_identity() const noexcept {
        if (row_weights_.empty()) return 0U;
        auto identity = speculation_rng_detail::offset;
        for (const auto& bound : row_weights_) {
            const auto& shape = bound.launch.plan;
            speculation_rng_detail::hash_word(identity, reinterpret_cast<std::uintptr_t>(bound.source));
            speculation_rng_detail::hash_word(identity, bound.image_generation);
            speculation_rng_detail::hash_word(identity, shape.m);
            speculation_rng_detail::hash_word(identity, shape.n);
            speculation_rng_detail::hash_word(identity, shape.k);
            speculation_rng_detail::hash_word(identity, shape.splits);
            for (const auto byte : bound.resolution.identity())
                speculation_rng_detail::hash_word(identity, static_cast<std::uint8_t>(byte));
        }
        return identity == 0U ? 1U : identity;
    }
#endif

    // This submission uses the same forward as the greedy host adapter. The
    // lease owner supplies the device copy of input, and owns storage until
    // the target has published or rolled back.
    [[nodiscard]] ResidentProposals enqueue_resident(const exec::ResidentDraftVerifyInput& input,
        const exec::ResidentDraftVerifyInput* device_input, unsigned count, const TokenSampler* sampler = nullptr,
        ProposalStorage storage = {}) {
        if (!device_input || (sampler && input.rng_key != speculation_rng_detail::identity_key(sampler->rng_identity())))
            throw std::invalid_argument("invalid resident DFlash request identity");
        validate_proposal_storage(count, sampler, storage);
        prepare_resident_context(input, count);
        forward_block(input.anchor, input.frontier, count, false);
        return select_resident_path(device_input, count, sampler, storage);
    }

    // Existing eager binding for callers whose graph omits context projection.
    void prepare_resident_context(const exec::ResidentDraftVerifyInput& input, unsigned count) {
        validate_resident_context(input, count);
        prepare_context(input.frontier);
    }

    [[nodiscard]] bool supports_captured_context() const {
        if constexpr (requires(const Target& target) { target.graph_context_rows(); target.graph_identity(); }) {
#if !defined(__HIPCC__)
            // Joint graphs get the live tap count from the preceding device
            // reply. Their fixed projection width cannot select a row-weight
            // image based on that count.
            if (!row_weights_.empty() && (!row_weight_graph_enabled_ ||
                std::ranges::any_of(row_weights_, &BoundRowWeight::projects_context))) return false;
#endif
            return c_.block <= target_.graph_context_rows() && c_.block <= context_chunk();
        }
        return false;
    }

    [[nodiscard]] unsigned resident_block() const noexcept { return c_.block; }
    [[nodiscard]] unsigned resident_context_window() const noexcept { return c_.window; }
    [[nodiscard]] exec::DraftGraphInput stage_resident_context(
        const exec::ResidentDraftVerifyInput& input, unsigned count, const TokenSampler*, bool graph_io = false) {
        if (supports_captured_context()) return stage_captured_context(input, count, graph_io);
        // Width-specific weight images keep the eager projection shape.
        prepare_resident_context(input, count);
        return {nullptr, input.frontier, 0U, input.frontier, input.anchor};
    }
    void publish_resident_context(const exec::DraftGraphInput& input) {
        if (input.taps) publish_captured_context(input);
    }
    [[nodiscard]] ResidentProposals enqueue_block_proposals(const exec::ResidentDraftVerifyInput* input,
        const exec::DraftGraphInput* context, unsigned count, const TokenSampler* sampler, ProposalStorage storage) {
        return enqueue_captured_proposal(input, count, true, sampler, storage,
                                         supports_captured_context() ? context : nullptr);
    }

    [[nodiscard]] ResidentProposals resident_proposal_view() const {
        return {picks_.data(), failure_.data(), nullptr};
    }

    // The target and the speculative projection use the same stream. The
    // owner may publish the ordered tap range once the selected prefix is known.
    void publish_resident_lookahead(unsigned first, unsigned end) {
        if (first != projected_ || end < first || end - first > c_.block)
            throw std::logic_error("stale DFlash lookahead frontier");
        projected_ = end;
    }

    // Owners of a joint draft/verify graph stage this metadata alongside
    // the validated request. Advance the draft frontier only on submission.
    [[nodiscard]] exec::DraftGraphInput stage_captured_context(const exec::ResidentDraftVerifyInput& input,
                                                              unsigned count, bool graph_io = false) {
        validate_resident_context(input, count);
        if (!supports_captured_context()) throw std::invalid_argument("resident DFlash context capture is unbound");
        return stage_context(input.frontier, input.anchor, graph_io);
    }

    void publish_captured_context(const exec::DraftGraphInput& input) {
        if (input.tap_begin != projected_ || input.frontier < input.tap_begin ||
            input.frontier - input.tap_begin != input.tap_rows || input.tap_rows > c_.block)
            throw std::logic_error("stale resident DFlash context submission");
        projected_ = input.frontier;
    }

    // All pointers captured here must belong to the slot's program. Request
    // and context metadata are the images validated by that slot's owner.
    [[nodiscard]] ResidentProposals enqueue_captured_proposal(const exec::ResidentDraftVerifyInput* device_input,
        unsigned count, bool has_resident_block_append, const TokenSampler* sampler = nullptr,
        ProposalStorage storage = {}, const exec::DraftGraphInput* context = nullptr) {
        if (!device_input || !has_resident_block_append || (context && !supports_captured_context()))
            throw std::invalid_argument("resident DFlash block append is unbound");
        validate_proposal_storage(count, sampler, storage);
        if (context) project_captured_context(context, c_.block);
        forward_block(0U, 0U, count, false, device_input);
        return select_resident_path(device_input, count, sampler, storage);
    }

private:
    void validate_resident_context(const exec::ResidentDraftVerifyInput& input, unsigned count) const {
        if (failed_ || count == 0U || count > max_drafts() || count >= exec::kResidentDraftVerifyRows ||
            count >= exec::resident_draft_verify_room(input) || input.anchor >= c_.vocab ||
            c_.block > input.context - input.frontier || input.tap_frontier != projected_)
            throw std::invalid_argument("invalid resident DFlash proposal window");
    }

    void validate_proposal_storage(unsigned count, const TokenSampler* sampler, const ProposalStorage& storage) const {
        if (count == 0U || count > max_drafts() || count >= exec::kResidentDraftVerifyRows ||
            (!sampler && storage.batch))
            throw std::invalid_argument("invalid resident DFlash proposal storage");
        if (!sampler) return;
        const auto entries = std::size_t{count} * plan_.top_k;
        if (!storage.batch || storage.tokens.size() < entries || storage.probabilities.size() < entries ||
            sampler->keyed() || sampler->policy().temperature <= 0.0F ||
            sampler->options().force_reject_row != TokenSamplerOptions::forced_rejection_off)
            throw std::invalid_argument("invalid resident DFlash sampling binding");
    }

    [[nodiscard]] ResidentProposals select_resident_path(const exec::ResidentDraftVerifyInput* device_input,
        unsigned count, const TokenSampler* sampler, ProposalStorage storage) {
        if (sampler) {
            device_ops::transform<true>(1U, device_ops::SamplePath{path_scores(), cand_.data(), count, plan_.top_k, vocab_out_,
                sampler->policy().temperature, sampler->coupled(),
                sampler->coupled() && sampler->policy().temperature < sampler->options().argmax_draft_below,
                device_input, picks_.data(), storage.tokens.data(), storage.probabilities.data(), storage.batch,
                failure_.data()}, stream_, "sample DFlash selector path");
        } else {
            enqueue_selector_path(count);
        }
        return {picks_.data(), failure_.data(), storage.batch};
    }

public:
    void start(std::uint32_t anchor, std::uint32_t position) {
        if (!valid_frontier(target_.committed_taps(), position))
            throw std::logic_error("invalid resident DFlash start frontier");
        draft_runner_.start(anchor, position);
        controller_.start(anchor, position);
    }
    // A served slot reused by a new sequence: the next forward re-projects its context from the new taps.
    void restart_sequence() noexcept { projected_ = 0U; }
    [[nodiscard]] bool failed() const noexcept { return failed_; }

    // Full-vocabulary scores of the first proposal before top-k and
    // predecessor correction. Only qualification reads them to the host.
    void gate_logits(unsigned anchor, unsigned position, std::span<float> scores) {
        if (failed_ || anchor >= c_.vocab || position > UINT32_MAX - c_.block || scores.size() != vocab_out_)
            throw std::invalid_argument("invalid resident DFlash gate row");
        try {
            prepare_context(position);
            forward_block(anchor, position, 1U, false);
            unsigned failure = 0U;
            device_ops::gpu::copy(scores.data(), logits_.data(), scores.size_bytes(),
                                  device_ops::gpu::device_to_host, stream_);
            device_ops::gpu::copy(&failure, failure_.data(), sizeof(failure),
                                  device_ops::gpu::device_to_host, stream_);
            device_ops::gpu::synchronize(stream_);
            if (failure != 0U) throw std::runtime_error("DFlash gate forward failed");
        } catch (...) {
            failed_ = true;
            try { device_ops::gpu::synchronize(stream_); } catch (...) {}
            throw;
        }
    }

#if defined(__HIPCC__) || defined(__CUDACC__)
    // The pinned rows remain valid until the next solo pass. Stage the request
    // separately so a graph replay never reuses a captured seed or position.
    std::span<const ExactSelectorRow> draft_exact(unsigned count, double temperature,
                                                 std::uint64_t key, std::uint64_t first) {
        if (parallel_) throw std::logic_error("exact selector requires a solo drafter");
        if (!exact_) exact_.emplace(max_drafts());
        auto& state = *exact_;
        state.host.span()[0] = {temperature, key, first};
        struct Reset {
            bool& active;
            ~Reset() { active = false; }
        } reset{exact_active_};
        exact_active_ = true;
        std::vector<unsigned> picks;
        draft({}, count, picks);
        if (picks.size() > count) throw std::logic_error("oversized solo draft");
        return state.rows.span().first(picks.size());
    }
#endif

    void draft(std::span<const std::uint32_t> prefix, std::uint32_t count, std::vector<std::uint32_t>& out) override {
        if (failed_) throw std::logic_error("invalid resident DFlash session");
        try {
            controller_.draft(prefix, count, out);
        } catch (...) {
            failed_ = true;
            try { device_ops::gpu::synchronize(stream_); } catch (...) {}
            throw;
        }
    }
    void accept(std::span<const std::uint32_t> emitted) override {
        // Chain-driven feed of the shortlist head (a target adapter whose owners drive this drafter through the
        // ChainDrafter interface only, shortlist_chain_feed()): the emitted ids are the solo slot's committed ids,
        // of this drafter's round or of a round it follows (another arm's), so the frontier advances by each report.
        if (chain_feed_ && shortlist_head_bound()) {
            if (!chain_gap_) observe_committed_tokens(solo_slot_, emitted);
            if (chain_frontier_) *chain_frontier_ += static_cast<std::uint32_t>(emitted.size());
        }
        controller_.accept(emitted);
    }
    [[nodiscard]] bool defer_draft() noexcept override { return controller_.defer_draft(); }
    void price_verify(const Arbiter& arbiter, std::uint64_t context, strix::spec::ChainPrice price) override {
        controller_.price_verify(arbiter, context, price);
    }

private:
    std::uint64_t bind_round_shape(RoundDrafts& round, bool resident) {
        if (!resident) {
            if (round.shape != round.next_shape || round.binding == 0U) {
                round.binding = ++round_binding_;
                round.shape.swap(round.next_shape);
            }
            return round.binding;
        }
        auto& shapes = round.resident_shapes;
        const auto found = std::ranges::find(shapes, round.next_shape, &RoundDrafts::BoundShape::lanes);
        if (found != shapes.end()) {
            std::rotate(found, found + 1, shapes.end());
        } else {
            constexpr std::size_t shape_capacity = 8U;
            if (shapes.size() == shape_capacity) shapes.erase(shapes.begin());
            shapes.push_back({round.next_shape, ++round_binding_});
        }
        return shapes.back().key;
    }

    void enqueue_foreground_round(RoundDrafts& round, std::span<const LaneRequest> lanes) {
        resident_draft_transaction([&] {
            lane_contexts_.resize(lane_slots_);
            device_ops::transform(lane_slots_, SeedRoundForeground{round.takes->device(), wide_round_ ? nullptr : round.next.data(), round.input.data()},
                                  stream_, "seed resident draft proposals");
            for_each_block_batch(lanes, batch_lanes_, [&](auto batch, std::size_t first) {
                draft_lane_pass(batch, first, false, round.input.data() + first, false,
                                wide_round_ ? &round.foreground_replies : &round.replies);
            });
        }, [&] { discard_lane_drafts(); });
    }

    void enqueue_round_readback(RoundDrafts& round, bool capturing) {
        if (!capturing) round.replies.reserve_pinned();
        device_ops::gpu::copy(round.host.span().data(), round.next.data(),
            round.lanes.size() * sizeof(RoundDraftNext), device_ops::gpu::device_to_host, stream_);
        round.replies.enqueue_pinned_read(stream_);
        round.ready.record(stream_, capturing);
    }

    void check_lanes(std::span<const LaneRequest> lanes) {
        if (pending_lanes_ != 0U) throw std::logic_error("DFlash lane round is still outstanding");
        if (failed_) throw std::runtime_error("DFlash lane owner failed");
        if (lanes.size() > lane_slots_) throw std::invalid_argument("invalid DFlash lane batch extent");
        used_lane_slots_.assign(lane_slots_, false);
        for (const auto& lane : lanes) {
            if (lane.slot >= lane_slots_ || used_lane_slots_[lane.slot] || lane.position == 0U ||
                lane.position > UINT32_MAX - c_.block || lane.anchor >= c_.vocab || lane.count == 0U ||
                lane.count > max_drafts() || lane.taps.size() != std::size_t{lane.position} * c_.tap_width() ||
                (lane.sampler && !samples_lane_draft(*lane.sampler)))
                throw std::invalid_argument("invalid DFlash lane batch request");
            used_lane_slots_[lane.slot] = true;
        }
    }

    void discard_lane_drafts() noexcept {
        target_.side_stream().drain_on_error();
        last_round_lanes_.clear();
        if (round_drafts_) {
            round_drafts_->binding = 0U;
            round_drafts_->resident_shapes.clear();
        }
        try {
            device_ops::gpu::synchronize(stream_);
        } catch (...) {
            if (lane_input_host_) lane_input_host_->abandon();
            if (replay_directory_) replay_directory_->host.abandon();
            lane_replies_.abandon_pinned();
            failed_ = true;
        }
        lane_graphs_.invalidate();
        staged_lane_graphs_.clear();
        lane_contexts_.clear();
        pending_lanes_ = 0U;
    }

    bool publish_replay_rings(std::span<const LaneRequest> lanes) {
        if (replay_directory_failed_) return false;
        if (!replay_directory_) {
            try {
                replay_directory_.emplace(std::size_t{lane_slots_} * c_.layers);
            } catch (const std::runtime_error&) {
                replay_directory_failed_ = true;
                return false;
            }
        }
        for (const auto& lane : lanes) {
            auto& context = lane_contexts_[lane.slot];
            if (context.replay_published) continue;
            const auto first = std::size_t{lane.slot} * c_.layers;
            auto entries = replay_directory_->host.span().subspan(first, c_.layers);
            for (unsigned layer = 0; layer < c_.layers; ++layer) {
                const auto& ring = *context.rings[layer];
                entries[layer] = {ring.keys.data(), ring.values.data(), 0U, ring.slots, 1U};
            }
            // The pinned rows are immutable while the slot's rings exist.
            // Error recovery drains the stream before retiring/rebinding them.
            device_ops::gpu::copy(replay_directory_->device.data() + first, entries.data(), entries.size_bytes(),
                                  device_ops::gpu::host_to_device, stream_);
            context.replay_published = true;
        }
        return true;
    }

    template <class Input>
    [[nodiscard]] attn::lanes::DeviceLaneCaches replay_caches(unsigned layer, const Input* rows, bool indirect) const {
        if (!indirect) return {};
        return {replay_directory_->device.data() + layer,
                reinterpret_cast<const unsigned char*>(rows) + offsetof(Input, slot), sizeof(Input), c_.layers};
    }

    [[nodiscard]] unsigned staged_captures() const { return staged_lane_graphs_.instantiations() + replay_captures_; }
    [[nodiscard]] std::uint64_t staged_runs() const { return staged_lane_graphs_.runs() + replay_runs_; }

    [[nodiscard]] unsigned batch_capacity(unsigned cohort_rows, unsigned wide_lanes) const noexcept {
        auto rows = std::max(cohort_rows, target_.max_rows());
#if defined(__HIPCC__)
        if (cohort_rows == 0U && (weights_.w6_bound() || w6_head_.base))
            rows = std::min(rows, lowprec::w6::kMaxRows);
#endif
        return block_batch_capacity(std::max(lane_slots_, wide_lanes), rows, c_.block);
    }

    using DraftTraceClock = std::chrono::steady_clock;
    [[nodiscard]] DraftTraceClock::time_point draft_trace_stamp() const {
        return trace_lane_drafts_ ? DraftTraceClock::now() : DraftTraceClock::time_point{};
    }
    [[nodiscard]] static double draft_trace_ms(DraftTraceClock::duration duration) {
        return std::chrono::duration<double, std::milli>(duration).count();
    }
    [[nodiscard]] std::size_t block_rows() const noexcept { return std::size_t{batch_lanes_} * c_.block; }
    [[nodiscard]] std::size_t proposal_rows() const noexcept { return std::size_t{batch_lanes_} * max_drafts(); }

    [[nodiscard]] Rings make_rings() const {
        Rings rings;
        rings.reserve(c_.layers);
        for (unsigned l = 0; l < c_.layers; ++l)
            rings.push_back(std::make_unique<device_ops::KvRing>(plan_.ring_slots(), plan_.kv_width, plan_.group));
        return rings;
    }

    // TURBO only, default off (shared drafter lever, strix/profile/drafter.hpp): records of the split-KV window
    // attention (attn_core/split_kv_window_decode.hpp) for every block row of the solo and lane paths.
    [[nodiscard]] static std::size_t window_workspace_size(const Config& c, profile::Name tier, std::size_t rows,
                                                             const profile::Lookup& env) {
#if defined(__HIPCC__)
        constexpr bool hip_drafter = true;
#else
        constexpr bool hip_drafter = false;
#endif
        // Refuses an explicit 1 outside TURBO or on a non-HIP drafter (shared resolver).
        const bool on = profile::drafter::split_kv_window(tier, hip_drafter, env);
#if defined(__HIPCC__)
        namespace skw = attn_core::split_kv_window;
        if (!on) return 0U;
        const unsigned group = c.kv_heads != 0U && c.heads % c.kv_heads == 0U ? c.heads / c.kv_heads : 0U;
        if (!skw::admits(c.block, c.window, group))
            throw std::invalid_argument("STRIX_DRAFT_SPLITKV_WINDOW=1: the drafter block (" + std::to_string(c.block) +
                                        " rows, window " + std::to_string(c.window) +
                                        ") is outside the split-KV window admission (1..16 rows, windowed)");
        return skw::workspace_floats(c.block, c.heads, c.head_dim) * std::max<std::size_t>(rows / c.block, 1U);
#else
        // Backstop: the resolver already refuses this on a non-HIP drafter.
        if (on) throw std::invalid_argument(std::string(profile::drafter::kSplitKvWindowBackendRefusal));
        (void)c;
        (void)rows;
        return 0U;
#endif
    }

    [[nodiscard]] static std::size_t split_workspace_size(const Config& c, BlockSplitQualification split) {
        namespace dense = attn_core::dense;
        if (!split.admits() || !envcfg::flag("STRIX_DFLASH_SPLIT_KV", true, EnvFlagMatch::exact)) return 0U;
        const auto capacity = dense::block_key_split_capacity(c.block, c.window);
        return dense::workspace_floats(c.block, c.heads, c.head_dim, capacity);
    }

#if defined(__HIPCC__)
    [[nodiscard]] q6p::Tensor selector_w6() {
        if constexpr (requires(Target& target) { { target.prepare_selector_w6(false) } -> std::same_as<q6p::Tensor>; }) {
            if (w6_options_.selector && lowprec::w6::rows_admitted(max_drafts()) &&
                lowprec::w6::selector_admitted(c_.selector_rank, c_.softcap, c_.softcap_after_correction) &&
                vocab_out_ <= c_.vocab && lowprec::w6::storage_bytes(vocab_out_, c_.hidden) != 0U && device_ops::w6::available())
                return lowprec::w6::output_prefix(
                    target_.prepare_selector_w6(w6_options_.tiled_selector), vocab_out_, c_.hidden);
        }
        return {};
    }

    [[nodiscard]] std::size_t w6_scratch_elements() const {
        if (weights_.w6_bound())
            return std::size_t{lowprec::w6::kMaxRows} * std::max({c_.hidden, plan_.query_width, c_.intermediate});
        return w6_head_.base ? std::size_t{lowprec::w6::kMaxRows} * c_.hidden : 0U;
    }
    // Bound a packed projection's activation workspace independently of the
    // number of lanes sharing the draft model forward.
    template <std::size_t Count>
    void project_w6(const float* input, unsigned rows, unsigned width,
                    const std::array<device_ops::w6::Projection, Count>& projections) {
        auto slice = projections;
        for (unsigned first = 0U; first < rows;) {
            const auto take = std::min(rows - first, lowprec::w6::kMaxRows);
            for (std::size_t i = 0U; i < Count; ++i)
                slice[i].output = projections[i].output + std::size_t{first} * projections[i].weights.rows;
            device_ops::check(device_ops::w6::project(input + std::size_t{first} * width, take, width, slice,
                                                      w6_activations_.span(), stream_), "project packed DFlash rows");
            first += take;
        }
    }
#endif

    struct LayerProjection {
        LayerLinear role;
        unsigned outputs;
        float* output;
    };

    template <std::size_t Count>
    void layer_dense(const float* input, unsigned width, unsigned rows, unsigned layer,
                     const std::array<LayerProjection, Count>& projections) {
        // The adapter's own images of this layer (a whole layer or none): raw products, then the row rounding.
        if constexpr (requires(Target& target) { { target.draft_projector() } -> std::convertible_to<PackedProjector*>; }) {
            if (PackedProjector* projector = target_.draft_projector(); projector && projector->holds_layer(layer)) {
                std::array<PackedProjector::LayerOutput, Count> held{};
                for (std::size_t i = 0U; i < Count; ++i)
                    held[i] = {projections[i].role, projections[i].outputs, projections[i].output};
                projector->project_layer(layer, input, width, rows, held, static_cast<void*>(stream_));
                for (const auto& p : projections)
                    device_ops::transform(std::size_t{rows} * p.outputs, core::row_transforms::Bf16Round{p.output},
                                          stream_, "round DFlash projector rows");
                return;
            }
        }
        if (weights_.tensor_bound()) {
            auto slice = projections;
            for (unsigned first = 0U; first < rows;) {
                const auto take = std::min(rows - first, weights_.tensor_chunk_rows());
                for (std::size_t i = 0U; i < Count; ++i)
                    slice[i].output = projections[i].output + std::size_t{first} * projections[i].outputs;
                weights_.tensor_project(layer, width, input + std::size_t{first} * width, take, slice, stream_);
                first += take;
            }
            return;
        }
#if defined(__HIPCC__)
        if (weights_.w6_bound()) {
            std::array<device_ops::w6::Projection, Count> packed{};
            for (std::size_t i = 0; i < Count; ++i) {
                const auto& p = projections[i];
                const auto image = weights_.w6(layer, p.role);
                if (!lowprec::w6::matches(image, p.outputs, width))
                    throw std::logic_error("incompatible packed DFlash projection");
                packed[i] = {image, p.output, true};
            }
            project_w6(input, rows, width, packed);
            return;
        }
#endif
        std::array<Projection, Count> bf16{};
        for (std::size_t i = 0; i < Count; ++i) {
            const auto& p = projections[i];
            bf16[i] = {weights_.get(layer_linear_name(layer, p.role)), p.outputs, p.output, true};
        }
#if defined(__HIPCC__)
        if (parallel_) {
            const auto mode = parallel_->trunk();
            const auto role = projections.front().role;
            const bool gate = role == LayerLinear::gate;
            const bool attention = role == LayerLinear::q || role == LayerLinear::o;
            // Context K/V rows are independent of the live block and use
            // the replicated rings. Only the block's QKV and O are sliced.
            if (mode != DraftTrunk::replicated && (gate || role == LayerLinear::down ||
                (attention && mode == DraftTrunk::all))) {
                std::array<DraftColumns, Count> columns{};
                for (std::size_t i = 0; i < Count; ++i) {
                    auto& p = bf16[i];
                    const auto slice = draft_slice(p.outputs, parallel_->rank());
                    p.weights += std::size_t{slice.first} * width;
                    p.outputs = slice.count;
                    columns[i] = {p.output, slice.count};
                }
                dense(input, width, rows, bf16);
                if (!gate) parallel_->gather(rows, columns);
                return;
            }
        }
#endif
        dense(input, width, rows, bf16);
    }

    void dense(const float* input, unsigned width, unsigned rows, std::span<const Projection> projections) {
#if !defined(__HIPCC__)
        if (!row_weights_.empty()) {
            while (!projections.empty()) {
                const auto first = std::ranges::find_if(projections, [&](const Projection& projection) {
                    return find_row_weight(projection, rows, width) != row_weights_.end();
                });
                const auto count = static_cast<std::size_t>(first - projections.begin());
                if (count != 0U) target_.dense(input, width, rows, projections.first(count), stream_);
                projections = projections.subspan(count);
                if (projections.empty()) return;
                const auto& projection = projections.front();
                const auto& bound = *find_row_weight(projection, rows, width);
                device_ops::transform(std::size_t{rows} * width, core::row_transforms::StoreBf16Slice{
                    input, bound.activations.data(), width, width}, stream_, "form DFlash BF16 operand");
                const lowprec::GemmQArgs args{{.data = bound.activations.data()}, bound.pack,
                    {.data = projection.output}, rows, projection.outputs, width};
                device_ops::check(cuda::core::lowprec::gemm_q_enqueue(bound.resolution, args, stream_, bound.launch,
                    bound.partials), "run DFlash row-weight projection");
                if (projection.round_bf16)
                    device_ops::transform(std::size_t{rows} * projection.outputs,
                        core::row_transforms::Bf16Round{projection.output}, stream_, "round DFlash projection");
                projections = projections.subspan(1U);
            }
            return;
        }
#endif
        target_.dense(input, width, rows, projections, stream_);
    }

#if !defined(__HIPCC__)
    struct BoundRowWeight {
        const std::uint16_t* source;
        lowprec::Resolution<lowprec::GemmQContract> resolution;
        lowprec::OperandView pack;
        std::span<std::uint16_t> activations;
        std::span<float> partials;
        cuda::core::lowprec::RowWeightLaunch launch;
        std::uint64_t image_generation;
        bool projects_context;
    };

    [[nodiscard]] auto find_row_weight(const Projection& projection, unsigned rows, unsigned width) const {
        return std::ranges::find_if(row_weights_, [&](const BoundRowWeight& bound) {
            const auto& shape = bound.launch.plan;
            return bound.source == projection.weights && shape.m == rows && shape.n == projection.outputs &&
                   shape.k == width;
        });
    }
#endif

    template <class Store>
    void project_context_rows(unsigned rows, Store store) {
        const auto tw = c_.tap_width();
        bool fc_held = false;
        if constexpr (requires(Target& target) { { target.draft_projector() } -> std::convertible_to<PackedProjector*>; }) {
            if (PackedProjector* projector = target_.draft_projector(); projector && projector->holds_fc()) {
                projector->project_fc(wide_.data(), tw, rows, c_.hidden, fused_.data(), static_cast<void*>(stream_));
                device_ops::transform(std::size_t{rows} * c_.hidden, core::row_transforms::Bf16Round{fused_.data()},
                                      stream_, "round DFlash projector rows");
                fc_held = true;
            }
        }
        if (!fc_held) {
            const std::array fc{Projection{weights_.get("fc.weight"), c_.hidden, fused_.data(), true}};
            dense(wide_.data(), tw, rows, fc);
        }
        device_ops::rms(fused_.data(), weights_.get("hidden_norm.weight"), fused_.data(), rows, c_.hidden, c_.eps, stream_);
        for (unsigned l = 0; l < c_.layers; ++l) {
            const std::array kv{LayerProjection{LayerLinear::k, plan_.kv_width, ck_.data()},
                                LayerProjection{LayerLinear::v, plan_.kv_width, cv_.data()}};
            if (weights_.bf16_context_kv()) {
                const std::array context_kv{
                    Projection{weights_.get(layer_linear_name(l, LayerLinear::k)), plan_.kv_width, ck_.data(), true},
                    Projection{weights_.get(layer_linear_name(l, LayerLinear::v)), plan_.kv_width, cv_.data(), true}};
                target_.dense(fused_.data(), c_.hidden, rows, context_kv, stream_);
            } else {
                layer_dense(fused_.data(), c_.hidden, rows, l, kv);
            }
            store(l, weights_.layer(l, "self_attn.k_norm.weight"));
        }
    }

    void project_context_chunk(unsigned first, unsigned rows, const exec::DraftGraphInput* input = nullptr) {
        project_context_rows(rows, [&](unsigned l, const std::uint16_t* gain) {
            device_ops::norm_rotary(ck_.data(), gain, rows, c_.kv_heads, first, c_.eps, c_.rope_theta,
                                    stream_, input ? &input->tap_begin : nullptr);
            if (input) {
                rings_[l]->store_indirect(ck_.data(), cv_.data(), rows, &input->tap_begin, &input->tap_rows,
#if defined(__HIPCC__)
                                           failure_.data(),
#else
                                           nullptr,
#endif
                                           stream_);
            } else {
                rings_[l]->store(ck_.data(), cv_.data(), first, rows, c_.kv_heads, failure_.data(), stream_);
            }
        });
    }

    template <class Pass>
    void tap_blocks(std::span<const LaneTapSlice> slices, std::span<const LaneRequest> lanes, Pass pass) {
        constexpr auto cap = device_ops::TapBlock::capacity;
        static_assert(cap == ResidentPlan::lane_band, "ResidentPlan::context_passes counts tap launches of this band");
        for (std::size_t first = 0U; first < slices.size(); first += cap) {
            const auto part = slices.subspan(first, std::min<std::size_t>(cap, slices.size() - first));
            device_ops::TapBlock layout{};
            layout.count = static_cast<unsigned>(part.size());
            layout.rows = part.back().offset + part.back().rows - part.front().offset;
            for (std::size_t i = 0; i < part.size(); ++i) {
                const auto& row = part[i];
                const auto* taps = lanes[row.lane].taps.data() + std::size_t{row.first} * c_.tap_width();
                layout.slices[i] = {taps, nullptr, nullptr, row.offset, row.first};
            }
            pass(part, layout);
        }
    }

    void project_tap_batch(std::span<const LaneTapSlice> slices, std::span<const LaneRequest> lanes, unsigned rows) {
        const auto tap_width = c_.tap_width();
        tap_blocks(slices, lanes, [&](auto, auto block) {
            device_ops::transform(std::size_t{block.rows} * tap_width,
                device_ops::WidenTapBlock{block, tap_width, wide_.data()}, stream_, "widen DFlash tap batch");
        });
        project_context_rows(rows, [&](unsigned layer, const std::uint16_t* gain) {
            device_ops::rms(ck_.data(), gain, ck_.data(), rows * c_.kv_heads, device_ops::kHeadDim, c_.eps, stream_);
            tap_blocks(slices, lanes, [&](auto part, auto block) {
                for (std::size_t i = 0; i < part.size(); ++i) {
                    const auto& ring = *lane_contexts_[lanes[part[i].lane].slot].rings[layer];
                    block.slices[i].keys = ring.keys.data();
                    block.slices[i].values = ring.values.data();
                }
                const auto elements = std::size_t{block.rows} * plan_.kv_width;
                const ops::rope::SplitHalfBf16 rotary{ck_.data(), device_ops::kHeadDim, c_.kv_heads, 0U, c_.rope_theta};
#if defined(__HIPCC__)
                auto* tap_failure = failure_.data();
#else
                unsigned* tap_failure = nullptr;
#endif
                if (managed_round_) {
                    device_ops::transform(elements / 2U, device_ops::RotateStoreTapBlock{
                        rotary, cv_.data(), block, plan_.ring_slots(), tap_failure}, stream_, "rotate and store DFlash taps");
                } else {
                    device_ops::transform(elements / 2U, device_ops::RotateTapBlock{rotary, block}, stream_,
                                          "rotate DFlash tap batch");
                    device_ops::transform(elements, device_ops::StoreTapBlock{ck_.data(), cv_.data(), block,
                        plan_.kv_width, plan_.ring_slots(), tap_failure}, stream_, "store DFlash tap batch");
                }
            });
        });
    }


    [[nodiscard]] bool stage_lane_context(std::span<const LaneRequest> lanes) {
        lane_tap_ranges_.clear();
        bool pending = false;
        for (const auto& lane : lanes) {
            auto& context = lane_contexts_[lane.slot];
            if (context.rings.empty()) context.rings = make_rings();
            context.frontier.bind(lane.sequence, lane.position, true);
            const auto append = plan_.context_append(context.frontier.position(), lane.position);
            lane_tap_ranges_.push_back({append.begin, append.end});
            pending |= append.begin < append.end;
        }
        return pending;
    }

    void project_lane_context(std::span<const LaneRequest> lanes, bool batched = false) {
        const auto tw = c_.tap_width();
        for_each_tap_batch(lane_tap_ranges_, context_chunk(), [&](auto slices, unsigned rows) {
            if (trace_lane_drafts_) {
                lane_context_rows_ += rows;
                ++lane_context_batches_;
            }
            if (batched && slices.size() > 1U) {
                project_tap_batch(slices, lanes, rows);
                return;
            }
            for (const auto& slice : slices) {
                const auto* taps = lanes[slice.lane].taps.data() + std::size_t{slice.first} * tw;
                device_ops::transform<true>(std::size_t{slice.rows} * tw, core::row_transforms::WidenRepeatedBf16Row{
                    taps, wide_.data() + std::size_t{slice.offset} * tw, slice.rows * tw}, stream_, "widen DFlash lane taps");
            }
            project_context_rows(rows, [&](unsigned l, const std::uint16_t* gain) {
                for (const auto& slice : slices) {
                    const auto offset = std::size_t{slice.offset} * plan_.kv_width;
                    auto* keys = ck_.data() + offset;
                    device_ops::norm_rotary(keys, gain, slice.rows, c_.kv_heads, slice.first, c_.eps,
                                            c_.rope_theta, stream_);
                    auto& ring = *lane_contexts_[lanes[slice.lane].slot].rings[l];
                    ring.store(keys, cv_.data() + offset, slice.first, slice.rows, c_.kv_heads, failure_.data(), stream_);
                }
            });
        });
        for (const auto& lane : lanes) {
            auto& context = lane_contexts_[lane.slot];
            context.frontier.publish(lane.position);
        }
    }

    [[nodiscard]] unsigned context_chunk() const {
#if defined(__HIPCC__)
        if (weights_.w6_bound()) return std::min(plan_.context_chunk, lowprec::w6::kMaxRows);
#endif
        return plan_.context_chunk;
    }

    [[nodiscard]] attn_core::mask::Range context_append(unsigned end) const {
        return plan_.context_append(projected_, end);
    }

    // Transform only the newly committed tap rows in the next block's live context.
    void refresh(std::span<const std::uint16_t> taps, attn_core::mask::Range append) {
        const auto tw = c_.tap_width();
        for (auto first = append.begin; first < append.end;) {
            const auto rows = std::min(context_chunk(), append.end - first);
            // A wrapped chunk widens in two spans into the same scratch. Do not split its dense projection.
            const auto spans = attn::cache_rows::slot_spans({tw, tap_ring()}, first, first + rows);
            unsigned offset = 0U;
            for (unsigned j = 0U; j < spans.count; ++j) {
                const auto [slot, count] = spans.span[j];
                const auto elements = static_cast<unsigned>(count) * tw;
                device_ops::transform<true>(elements, core::row_transforms::WidenRepeatedBf16Row{
                    taps.data() + slot * tw, wide_.data() + offset, elements}, stream_, "widen DFlash taps");
                offset += elements;
            }
            project_context_chunk(first, rows);
            first += rows;
        }
        projected_ = append.end;
    }

    // Side 0 filters `rows` in place after computing the coefficients from it; side 1 filters the sub-block output.
    void conv(unsigned l, const char* which, unsigned side, float* rows, unsigned blocks) {
        const std::string prefix = std::string(which);
        if (side == 0U) {
            const std::array kp{Projection{weights_.layer(l, (prefix + "kernel_projection.weight").c_str()), plan_.delta_width, delta_.data(), false}};
            dense(rows, c_.hidden, c_.block * blocks, kp);
        }
        const std::size_t elements = std::size_t{c_.block} * c_.hidden;
        const auto* kernel = weights_.layer(l, (prefix + "base_kernel").c_str());
        const device_ops::GroupedDeltaConvolution<std::uint16_t, true> operation{rows, kernel, delta_.data(), t_.data(),
            c_.hidden, c_.conv_taps, c_.conv_group, side};
        if (batch_pointwise_ && blocks > 1U) {
            device_ops::transform(blocks * elements, device_ops::GroupedDeltaConvolutionBlocks{operation, c_.block, plan_.delta_width},
                                  stream_, "DFlash grouped block convolution");
        } else {
            for (unsigned block = 0; block < blocks; ++block) {
                auto body = operation;
                body.input += block * elements;
                body.delta += std::size_t{block} * c_.block * plan_.delta_width;
                body.output += block * elements;
                device_ops::transform(elements, body, stream_, "DFlash grouped convolution");
            }
        }
        device_ops::gpu::copy(rows, t_.data(), blocks * elements * sizeof(float), device_ops::gpu::device_to_device,
                              stream_);
    }

    struct LaneGraphInputs {
        device_ops::LaneGraphInput rows[exec::kCohortTableMaxRows];
    };
    struct LaneGraphKey : serve::StagedDraftReplayKey {
        std::array<unsigned, exec::kCohortTableMaxRows> slots{};
        // The captured MAP suffix must end at each lane's last live row.
        std::array<unsigned, exec::kCohortTableMaxRows> counts{};
        bool operator==(const LaneGraphKey&) const = default;
    };

    void run_layer(unsigned l, unsigned anchor, const std::uint32_t* device_anchor,
                   std::span<const LaneRequest> lanes = {}, const device_ops::LaneGraphInput* device_lanes = nullptr,
                   const device_ops::LaneInput* inputs = nullptr, bool resident_positions = false,
                   bool indirect = false) {
        const auto blocks = lanes.empty() ? 1U : static_cast<unsigned>(lanes.size());
        const auto R = c_.block * blocks;
        device_ops::rms(x_.data(), weights_.layer(l, "input_layernorm.weight"), n_.data(), R, c_.hidden, c_.eps, stream_);
        if (c_.conv_taps) conv(l, "attention_conv.", 0U, n_.data(), blocks);
        const std::array qkv{LayerProjection{LayerLinear::q, plan_.query_width, q_.data()},
                             LayerProjection{LayerLinear::k, plan_.kv_width, k_.data()},
                             LayerProjection{LayerLinear::v, plan_.kv_width, v_.data()}};
        layer_dense(n_.data(), c_.hidden, R, l, qkv);
        const auto* q_gain = weights_.layer(l, "self_attn.q_norm.weight");
        const auto* k_gain = weights_.layer(l, "self_attn.k_norm.weight");
        if (inputs) {
            device_ops::norm_rotary_lanes(q_.data(), q_gain, blocks, c_.block, c_.heads, c_.eps,
                                          c_.rope_theta, inputs, stream_);
            device_ops::norm_rotary_lanes(k_.data(), k_gain, blocks, c_.block, c_.kv_heads, c_.eps,
                                          c_.rope_theta, inputs, stream_);
        }
        if (inputs && !device_lanes && split_workspace_.span().empty()) {
            attention_lanes_.clear();
            for (const auto& lane : lanes) {
                const auto& ring = *lane_contexts_[lane.slot].rings[l];
                attention_lanes_.push_back({ring.keys.data(), ring.values.data(), lane.position, ring.slots, 1U});
            }
            const auto positions = resident_positions ? attn::lanes::DeviceLanePositions{
                reinterpret_cast<const unsigned char*>(inputs), sizeof(device_ops::LaneInput),
                offsetof(device_ops::LaneInput, position)} : attn::lanes::DeviceLanePositions{};
            device_ops::attend_blocks(c_.heads, c_.kv_heads, plan_.attention_window(), plan_.row_window, c_.block,
                attention_lanes_, q_.data(), k_.data(), v_.data(), att_.data(), zero_.data(), failure_.data(),
                stream_, positions, replay_caches(l, inputs, indirect), inputs, window_workspace_.span(),
                split_half_, c_.causal_block);
        } else {
            for (unsigned block = 0; block < blocks; ++block) {
                const auto row = std::size_t{block} * c_.block;
                const auto q_offset = row * plan_.query_width, kv_offset = row * plan_.kv_width;
                const auto position = resident_positions || device_lanes ? 0U
                    : (lanes.empty() ? anchor : lanes[block].position);
                const auto* device_position = resident_positions ? &inputs[block].position
                    : (device_lanes ? &device_lanes[block].frontier : device_anchor);
                const auto& ring = lanes.empty() ? *rings_[l] : *lane_contexts_[lanes[block].slot].rings[l];
                if (!inputs) {
                    device_ops::norm_rotary(q_.data() + q_offset, q_gain, c_.block, c_.heads, position, c_.eps,
                                            c_.rope_theta, stream_, device_position);
                    device_ops::norm_rotary(k_.data() + kv_offset, k_gain, c_.block, c_.kv_heads, position, c_.eps,
                                            c_.rope_theta, stream_, device_position);
                }
                device_ops::attend(c_.heads, c_.kv_heads, plan_.attention_window(), plan_.row_window,
                                   position, c_.block, ring, q_.data() + q_offset, k_.data() + kv_offset,
                                   v_.data() + kv_offset, att_.data() + q_offset, zero_.data(), failure_.data(),
                                   stream_, device_position, split_workspace_.span(), window_workspace_.span(),
                                   split_half_, c_.causal_block);
            }
        }
        device_ops::transform(std::size_t{R} * plan_.query_width, core::row_transforms::Bf16Round{att_.data()}, stream_,
                              "round DFlash attention");
        const std::array o{LayerProjection{LayerLinear::o, c_.hidden, branch_.data()}};
        layer_dense(att_.data(), plan_.query_width, R, l, o);
        if (c_.conv_taps) conv(l, "attention_conv.", 1U, branch_.data(), blocks);
        device_ops::transform(std::size_t{R} * c_.hidden, device_ops::AddRound{x_.data(), branch_.data()}, stream_, "DFlash residual");
        device_ops::rms(x_.data(), weights_.layer(l, "post_attention_layernorm.weight"), n_.data(), R, c_.hidden, c_.eps, stream_);
        if (c_.conv_taps) conv(l, "mlp_conv.", 0U, n_.data(), blocks);
        const std::array gate_up{LayerProjection{LayerLinear::gate, c_.intermediate, gate_.data()},
                                 LayerProjection{LayerLinear::up, c_.intermediate, up_.data()}};
        layer_dense(n_.data(), c_.hidden, R, l, gate_up);
        const bool split_ffn = parallel_ && parallel_->trunk() != DraftTrunk::replicated;
        const auto gate_width = split_ffn ? c_.intermediate / 2U : c_.intermediate;
        device_ops::transform(std::size_t{R} * gate_width, ops::glu::Bf16SwiGluProduct{gate_.data(), up_.data()}, stream_, "DFlash SwiGLU");
        if (split_ffn) parallel_->gather(R, std::array{DraftColumns{gate_.data(), gate_width}});
        const std::array down{LayerProjection{LayerLinear::down, c_.hidden, branch_.data()}};
        layer_dense(gate_.data(), c_.intermediate, R, l, down);
        if (c_.conv_taps) conv(l, "mlp_conv.", 1U, branch_.data(), blocks);
        const auto elements = std::size_t{R} * c_.hidden;
        const device_ops::AddRound residual{x_.data(), branch_.data()};
        if (l + 1U == c_.layers)
            device_ops::transform<true>(elements, residual, stream_, "DFlash final residual");
        else
            device_ops::transform(elements, residual, stream_, "DFlash residual");
    }

    // Top-k of each proposal row's target logits (canonical order) -> cand_ / unary_.
    void top_k(unsigned k, [[maybe_unused]] bool fuse_tail, unsigned vocabulary) {
        using namespace device_ops;
        const auto K = plan_.top_k;
        const TopChunks chunks{logits_.data(), vocabulary, K, top_values_.data(), top_ids_.data(), failure_.data()};
#if !defined(__HIPCC__)
        if (radix_top16_ && cuda::core::dflash_top16::admits(k, chunks))
            device::native::check(cuda::core::dflash_top16::enqueue(k, chunks, stream_), "DFlash radix top-16 chunks");
        else
#endif
#if defined(__HIPCC__)
        if (one_pass_top_k_) {
            check(row_ops::launch_top_k_onepass(K, k,
                      row_ops::TopOnePass{logits_.data(), vocabulary, unary_.data(), cand_.data(), failure_.data()},
                      stream_), "DFlash one-pass top-k");
            return;
        }
#endif
            transform<true>(std::size_t{k} * kTopChunks, chunks, stream_, "DFlash top-k chunks");
        // 1024 lists -> 64 -> 4 -> 1 per row.
        using Tail = TopMergeTail;
#if defined(__CUDACC__)
        if (one_pass_top_k_) {
            top_merge_rows_kernel<<<k, TopMergeRows::threads, 0, stream_>>>(TopMergeRows{
                top_values_.data(), top_ids_.data(), K, unary_.data(), cand_.data()});
            device_ops::check(device_ops::gpu::take_last_error(), "DFlash one-pass top-k merge");
            return;
        }
#endif
        transform<true>(std::size_t{k} * Tail::inputs,
            MergeTop{top_values_.data(), top_ids_.data(), kTopChunks, Tail::fan, K, mid_values_.data(), mid_ids_.data()},
            stream_, "DFlash top-k merge");
#if defined(__HIPCC__)
        if (fuse_tail) {
            top_merge_tail_kernel<32U><<<k, 32, 0, stream_>>>(Tail{
                mid_values_.data(), mid_ids_.data(), K, unary_.data(), cand_.data()});
            device_ops::check(hipGetLastError(), "DFlash top-k tail");
            return;
        }
#endif
        transform<true>(std::size_t{k} * Tail::local_lists,
            MergeTop{mid_values_.data(), mid_ids_.data(), Tail::inputs, Tail::fan, K, top_values_.data(), top_ids_.data()},
            stream_, "DFlash top-k merge");
        transform<true>(k, MergeTop{top_values_.data(), top_ids_.data(), Tail::local_lists, Tail::local_lists, K,
                                  unary_.data(), cand_.data()}, stream_, "DFlash top-k merge");
    }

    // STRIX_DFLASH_TOPK_ONEPASS (exact, default ON; =0 restores the staged merge): HIP runs row_ops::TopOnePass
    // (scan + merge, one launch), CUDA runs TopChunks + TopMergeRows. Bitwise equal to the staged path
    // (tests/spec_dflash_rows_tests.cpp, tests/hip_dflash_topk_onepass_tests.hip). Read once, one receipt line.
    [[nodiscard]] static bool topk_onepass() {
        static const bool on = [] {
            const bool v = envcfg::flag("STRIX_DFLASH_TOPK_ONEPASS", true, EnvFlagMatch::exact);
            std::fprintf(stderr, "strix-dflash-topk/v1 onepass=%u\n", v ? 1U : 0U);
            return v;
        }();
        return on;
    }

    [[nodiscard]] unsigned tap_ring() const noexcept {
        if constexpr (requires { target_.tap_ring(); }) return target_.tap_ring();
        return 0U;
    }

    [[nodiscard]] bool valid_frontier(std::span<const std::uint16_t> taps, std::uint64_t position) const {
        if constexpr (requires { target_.tap_ring(); target_.serves_taps(position); }) {
            if (const auto slots = tap_ring())
                return target_.serves_taps(position) &&
                       taps.size() == std::min<std::uint64_t>(slots, position) * c_.tap_width();
        }
        return taps.size() == position * c_.tap_width();
    }

    [[nodiscard]] auto validated_taps(std::uint64_t position) const {
        const auto taps = target_.committed_taps();
        if (position == 0U || position > UINT32_MAX || !valid_frontier(taps, position))
            throw std::invalid_argument("invalid resident DFlash tap frontier");
        return taps;
    }

    void prepare_context(std::uint64_t position) {
        const auto taps = validated_taps(position);
        const auto append = context_append(static_cast<unsigned>(position));
#if !defined(__HIPCC__)
        projection_binding_frozen_ = true;
#endif
        device_ops::gpu::clear(failure_.data(), sizeof(unsigned), stream_);
        refresh(taps, append);
    }

    // The block embedding rows of the target's table: BF16 rows (embed_table()), or the target's Q8_0 table read in
    // place when the adapter lends one (embed_q8(): no BF16 copy of the table exists).
    template <class Launch>
    void with_embed_block(std::uint32_t token, float* output, Launch&& launch) {
        if constexpr (requires(Target& target) {
                          { target.embed_rows() } -> std::convertible_to<device_ops::TableRows>;
                      }) {
            const device_ops::TableRows table = target_.embed_rows();
            if (!table.valid() || table.width != c_.hidden || table.rows < c_.vocab)
                throw std::invalid_argument("DFlash resident: the target's embedding table is not [vocab][hidden]");
            launch(device_ops::TableEmbedBlock{table, token, c_.mask_token, c_.hidden, output});
        } else if constexpr (requires(Target& target) {
                                 { target.embed_q8() } -> std::convertible_to<device_ops::Q8Rows>;
                             }) {
            const device_ops::Q8Rows table = target_.embed_q8();
            if (!table.valid() || table.width != c_.hidden || table.rows < c_.vocab)
                throw std::invalid_argument("DFlash resident: the target's Q8_0 embedding is not [vocab][hidden]");
            launch(device_ops::Q8EmbedBlock{table, token, c_.mask_token, c_.hidden, output});
        } else {
            launch(device_ops::EmbedBlock{target_.embed_table(), token, c_.mask_token, c_.hidden, output});
        }
    }
    [[nodiscard]] static device_ops::EmbedBlocks lane_blocks(const device_ops::EmbedBlock& block,
                                                             const device_ops::LaneInput* lanes, unsigned rows) {
        return {block, lanes, rows};
    }
    [[nodiscard]] static device_ops::Q8EmbedBlocks lane_blocks(const device_ops::Q8EmbedBlock& block,
                                                               const device_ops::LaneInput* lanes, unsigned rows) {
        return {block, lanes, rows};
    }
    [[nodiscard]] static device_ops::TableEmbedBlocks lane_blocks(const device_ops::TableEmbedBlock& block,
                                                                  const device_ops::LaneInput* lanes, unsigned rows) {
        return {block, lanes, rows};
    }

    template <class Input = exec::ResidentDraftVerifyInput>
    void forward_block(std::uint32_t token, std::uint32_t anchor, unsigned k, bool fuse_tail,
                       const Input* device_input = nullptr) {
        serve::step_family(serve::StepFamily::drafter, stream_);  // STRIX_STEP_FAMILY_TIMER (a static load when off)
        const auto R = c_.block;
        const auto elements = std::size_t{R} * c_.hidden;
        with_embed_block(token, x_.data(), [&](const auto& embedding) {
            if (device_input)
                device_ops::transform(elements, device_ops::AtResidentAnchor{embedding, device_input}, stream_,
                                      "DFlash block embedding");
            else
                device_ops::transform(elements, embedding, stream_, "DFlash block embedding");
        });
        if (const auto* gain = target_.embed_norm())
            device_ops::rms(x_.data(), gain, x_.data(), R, c_.hidden, target_.embed_eps(), stream_);
        for (unsigned l = 0; l < c_.layers; ++l) run_layer(l, anchor, device_input ? &device_input->frontier : nullptr);
        device_ops::rms(x_.data(), weights_.get("norm.weight"), n_.data(), R, c_.hidden, c_.eps, stream_);
        // Proposal j reads block row j + 1.
        score_block_rows(n_.data() + c_.hidden, k, fuse_tail);
        score_token_transitions(0U, k, token, device_input);
    }

    void score_block_rows(const float* rows, unsigned k, bool fuse_tail = false) {
        // STRIX_STEP_FAMILY_TIMER (static loads when off): the head projection, then back to the drafter's top-k and
        // selector (a reused target head opens and closes its own head span inside).
        serve::step_family(serve::StepFamily::drafter_head, stream_);
        // A shortlist pass (submit_draft decided it) scores and ranks in one launch: no logit plane, no top-k pass.
        bool ranked = false;
        DraftSlice slice{0U, vocab_out_};
#if defined(__HIPCC__) || defined(__CUDACC__)
        if (shortlist_pass_) {
            // Plane form: the adapter's own head over the candidates, ranked below like a full pass.
            ranked = score_shortlist_rows(rows, k);
        } else
#endif
#if defined(__HIPCC__)
        if (parallel_) {
            slice = draft_slice(vocab_out_, parallel_->rank());
            if constexpr (requires { target_.head_slice(rows, k, slice.first, slice.count, logits_.data()); })
                target_.head_slice(rows, k, slice.first, slice.count, logits_.data());
            else
                throw std::logic_error("parallel draft target has no vocabulary slice");
        } else if (w6_head_.base) {
            const std::array head{device_ops::w6::Projection{w6_head_, logits_.data(), true}};
            project_w6(rows, k, c_.hidden, head);
        } else
#endif
        {
            target_.head(rows, k, logits_.data());
        }
        serve::step_family(serve::StepFamily::drafter, stream_);
        if (!ranked) top_k(k, fuse_tail, slice.count);
#if defined(__HIPCC__)
        if (parallel_) parallel_->merge({rows, c_.hidden, k, plan_.top_k, vocab_out_, slice.first,
                                         unary_.data(), cand_.data(), failure_.data(), stream_});
#endif
        if (!c_.selector_rank) {
            // With one candidate the unary and edge rows have the same layout.
            if (!serve::resident_tail_overlap_enabled())
                device_ops::gpu::copy(edges_.data(), unary_.data(), std::size_t{k} * sizeof(float),
                                      device_ops::gpu::device_to_device, stream_);
            return;
        }
        const std::array h{Projection{weights_.get("candidate_selector.hidden_projection.weight"), c_.selector_rank,
                                      hsel_.data(), false}};
        dense(rows, c_.hidden, k, h);
    }

    [[nodiscard]] device_ops::EdgeScores edge_scores(std::size_t first, std::uint32_t token) const {
        const auto K = plan_.top_k;
        const auto offset = first * K;
        return {unary_.data() + offset, cand_.data() + offset, hsel_.data() + first * c_.selector_rank,
            weights_.get("candidate_selector.predecessor_codebook"),
            weights_.get("candidate_selector.successor_codebook"), token, c_.vocab, K,
            c_.selector_rank, c_.softcap, !c_.softcap_after_correction, edges_.data() + offset * K, failure_.data()};
    }

    template <class Input = exec::ResidentDraftVerifyInput>
    void score_token_transitions(unsigned first, unsigned k, std::uint32_t token, const Input* device_input = nullptr) {
        if (!c_.selector_rank) return;
        const auto count = std::size_t{k} * plan_.top_k * plan_.top_k;
        const auto score = edge_scores(first, token);
        if (device_input)
            device_ops::transform<true>(count, device_ops::AtResidentAnchor{score, device_input}, stream_, "DFlash selector scores");
        else
            device_ops::transform<true>(count, score, stream_, "DFlash selector scores");
    }

    // inputs (batched proposals): one embedding launch over every lane block; else one launch per lane.
    void embed_lane_blocks(std::span<const LaneRequest> lanes, const device_ops::LaneGraphInput* device_lanes,
                           const device_ops::LaneInput* inputs = nullptr) {
        const auto blocks = static_cast<unsigned>(lanes.size());
        const auto rows = blocks * c_.block;
        const auto hidden_elements = std::size_t{c_.block} * c_.hidden;
        if (inputs) {
            with_embed_block(0U, x_.data(), [&](const auto& embed) {
                device_ops::transform(blocks * hidden_elements, lane_blocks(embed, inputs, c_.block), stream_,
                                      "DFlash batch embedding");
            });
        } else {
            for (unsigned lane = 0U; lane < blocks; ++lane)
                with_embed_block(lanes[lane].anchor, x_.data() + lane * hidden_elements, [&](const auto& embedding) {
                    if (device_lanes)
                        device_ops::transform(hidden_elements,
                                              device_ops::AtResidentAnchor{embedding, device_lanes + lane}, stream_,
                                              "DFlash lane embedding");
                    else
                        device_ops::transform(hidden_elements, embedding, stream_, "DFlash lane embedding");
                });
        }
        if (const auto* gain = target_.embed_norm())
            device_ops::rms(x_.data(), gain, x_.data(), rows, c_.hidden, target_.embed_eps(), stream_);
    }

    // embedded: the lane embedding already ran (beside the context projection on the side stream).
    void forward_lane_blocks(std::span<const LaneRequest> lanes, unsigned depth,
                             const device_ops::LaneGraphInput* device_lanes = nullptr, bool embedded = false,
                             const device_ops::LaneInput* inputs = nullptr, bool sampled = false,
                             bool resident_positions = false, bool indirect = false, bool eager_counts = false) {
        const auto blocks = static_cast<unsigned>(lanes.size());
        const auto rows = blocks * c_.block;
        const auto hidden_elements = std::size_t{c_.block} * c_.hidden;
        if (!embedded) embed_lane_blocks(lanes, device_lanes, inputs);
        // One rotary launch covers every block of a batched pass (each lane at its own position).
        const auto* rotary_inputs = blocks > 1U || resident_positions ? inputs : nullptr;
        for (unsigned l = 0U; l < c_.layers; ++l)
            run_layer(l, 0U, nullptr, lanes, device_lanes, rotary_inputs, resident_positions, indirect);
        device_ops::rms(x_.data(), weights_.get("norm.weight"), n_.data(), rows, c_.hidden, c_.eps, stream_);

        const auto head_elements = std::size_t{depth} * c_.hidden;
        // STRIX_DFLASH_RAGGED_HEAD: an eager greedy pass whose lanes differ in count scores only its live rows.
        device_ops::RaggedHeadLayout ragged{};
        if (eager_counts && inputs && !sampled && ragged_head_layout(lanes, depth, ragged)) {
            device_ops::transform(std::size_t{ragged.total()} * c_.hidden,
                device_ops::PackRaggedHeadRows{n_.data(), t_.data(), ragged, c_.block, c_.hidden}, stream_,
                "pack ragged DFlash head rows");
            score_block_rows(t_.data(), ragged.total());
            scatter_ragged_head(ragged, depth);
            enqueue_lane_paths(inputs, blocks, depth, sampled);
            // Rows past a lane's count carry no proposal: pick 0, confidence 0 (not the fill candidate's 1 / K).
            device_ops::transform(std::size_t{blocks} * depth,
                device_ops::ClearDeadRows{picks_.data(), confidence_.data(), ragged, depth}, stream_,
                "clear dead ragged DFlash rows");
            return;
        }
        if (blocks > 1U && inputs) {
            device_ops::transform(blocks * head_elements,
                device_ops::PackHeadRows{n_.data(), t_.data(), c_.block, depth, c_.hidden}, stream_, "pack DFlash head rows");
        } else if (blocks > 1U) {
            for (unsigned lane = 0U; lane < blocks; ++lane)
                device_ops::gpu::copy(t_.data() + lane * head_elements,
                                      n_.data() + lane * hidden_elements + c_.hidden, head_elements * sizeof(float),
                                      device_ops::gpu::device_to_device, stream_);
        }
        score_block_rows(blocks == 1U ? n_.data() + c_.hidden : t_.data(), blocks * depth);
        if (inputs) {
            enqueue_lane_paths(inputs, blocks, depth, sampled);
        } else {
            for (unsigned lane = 0U; lane < blocks; ++lane) {
                const auto first = lane * depth;
                score_token_transitions(first, depth, lanes[lane].anchor, device_lanes ? device_lanes + lane : nullptr);
                enqueue_selector_path(std::min(depth, lanes[lane].count), first);
            }
        }
    }

    // The lanes' live proposal rows as a packed layout; false when the switch is off or nothing would be saved.
    [[nodiscard]] bool ragged_head_layout(std::span<const LaneRequest> lanes, unsigned depth,
                                          device_ops::RaggedHeadLayout& out) const {
        if (!ragged_head_ || lanes.size() < 2U || lanes.size() > device_ops::RaggedHeadLayout::capacity) return false;
        std::array<unsigned, device_ops::RaggedHeadLayout::capacity> counts{};
        for (std::size_t lane = 0U; lane < lanes.size(); ++lane) counts[lane] = lanes[lane].count;
        if (!device_ops::make_ragged_head_layout(std::span(counts).first(lanes.size()), depth, out)) return false;
        return out.total() != 0U && out.total() < lanes.size() * depth;
    }

    // The packed rows' candidate lists and selector projections back into the uniform [lane][depth] layout the
    // selector scores and the paths read. Rows past a lane's count take finite scores and a valid id so the selector
    // and the paths stay finite; after the paths they are cleared to pick 0 / confidence 0 (ClearDeadRows) and are
    // never returned (LaneRequest::count live picks).
    void scatter_ragged_head(const device_ops::RaggedHeadLayout& layout, unsigned depth) {
        const auto K = plan_.top_k;
        const auto packed = std::size_t{layout.total()}, rows = std::size_t{layout.lanes} * depth;
        const auto aside = [&](void* to, const void* from, std::size_t bytes) {
            device_ops::gpu::copy(to, from, bytes, device_ops::gpu::device_to_device, stream_);
        };
        // The staged top-k's scratch is free once top_k has run.
        aside(top_values_.data(), unary_.data(), packed * K * sizeof(float));
        aside(top_ids_.data(), cand_.data(), packed * K * sizeof(std::uint32_t));
        device_ops::transform(rows * K, device_ops::ScatterRaggedRows<float>{top_values_.data(), unary_.data(),
            layout, depth, K, 0.0F}, stream_, "scatter ragged DFlash unary scores");
        device_ops::transform(rows * K, device_ops::ScatterRaggedRows<std::uint32_t>{top_ids_.data(), cand_.data(),
            layout, depth, K, 0U}, stream_, "scatter ragged DFlash candidates");
        if (c_.selector_rank) {
            aside(mid_values_.data(), hsel_.data(), packed * c_.selector_rank * sizeof(float));
            device_ops::transform(rows * c_.selector_rank, device_ops::ScatterRaggedRows<float>{mid_values_.data(),
                hsel_.data(), layout, depth, c_.selector_rank, 0.0F}, stream_, "scatter ragged DFlash selector rows");
        } else if (!serve::resident_tail_overlap_enabled()) {
            // One candidate per row: the edge rows are the unary rows (score_block_rows copied the packed ones).
            aside(edges_.data(), unary_.data(), rows * sizeof(float));
        }
    }

    [[nodiscard]] bool lane_graph_eligible(std::size_t lanes) const {
        if constexpr (requires(const Target& target) { target.graph_identity(); })
            return graph_enabled_ && serve::forward_graphs_enabled() &&
                lanes <= exec::kCohortTableMaxRows / c_.block && supports_captured_context();
        return false;
    }

    bool try_lane_graph(std::span<const LaneRequest> lanes, unsigned depth) {
        if constexpr (requires(const Target& target) { target.graph_identity(); }) {
            if (!lane_graph_eligible(lanes.size())) return false;
            LaneGraphInputs input{};
            LaneGraphKey key{{static_cast<unsigned>(lanes.size()), depth, context_identity(target_.graph_identity())}};
            for (std::size_t lane = 0U; lane < lanes.size(); ++lane) {
                key.slots[lane] = lanes[lane].slot;
                key.counts[lane] = lanes[lane].count;
                input.rows[lane] = {lanes[lane].position, lanes[lane].anchor};
            }
            prepare_capture_dense();
            const exec::GraphRouteScope route(exec::GraphRoute::draft_lanes);
            const auto refused = lane_graphs_.capture_refusal().count;
            const bool launched = lane_graphs_.try_launch(stream_, key, input, key.blocks * c_.block,
                                                          [&](const LaneGraphInputs* device) {
                forward_lane_blocks(lanes, depth, device->rows);
            });
            if (!launched)
                report_capture_refusal("draft_lanes", lane_graphs_.capture_refusal(), refused, key.blocks * c_.block);
            return launched;
        }
        return false;
    }

    // A declined recording is not retried for its key and the pass runs eager, so the refusal would be silent: the
    // first one of a drafter names its cause on stderr, and STRIX_DFLASH_GRAPH_TRACE=1 names every one.
    void report_capture_refusal(const char* route, const serve::ForwardGraphRefusal& refusal, unsigned before,
                                unsigned rows) {
        if (refusal.count == before) return;
        if (std::exchange(capture_refusal_reported_, true) && !graph_trace_) return;
        std::fprintf(stderr, "strix-dflash-graph/v1 route=%s effective=0 capture=refused cause=%s detail=\"%s\" "
                             "stream=%s rows=%u refusals=%u\n",
                     route, refusal.cause, refusal.detail.c_str(), refusal.null_stream ? "default" : "own", rows,
                     refusal.count);
    }

    [[nodiscard]] bool staged_lane_graph_eligible(std::size_t lanes) const {
        if constexpr (requires(const Target& target) { target.graph_identity(); target.draft_projection_binding(); }) {
            // This is the same batched, unsplit attention route as the eager
            // path, with each position supplied by its staged input.
            // The indirect replay graph runs the batched lanes kernels for any
            // lane count, so a lane alone takes the same route as in a batch.
            return staged_graph_enabled_ && graph_enabled_ && !staged_graph_allocation_failed_ &&
                (lanes > 1U || indirect_replay_ || wide_round_) && lanes <= exec::kCohortTableMaxRows / c_.block &&
                split_workspace_.span().empty();
        }
        return false;
    }

    bool try_staged_lane_graph(std::span<const LaneRequest> lanes, unsigned depth,
                               const device_ops::LaneInput* inputs, bool sampled) {
        if constexpr (requires(const Target& target) { target.graph_identity(); target.draft_projection_binding(); }) {
            LaneGraphKey key{{static_cast<unsigned>(lanes.size()), depth, context_identity(target_.graph_identity())}};
#if !defined(__HIPCC__)
            key.weights = row_weight_graph_identity();
#endif
            key.launch = serve::launch_epoch();
            key.sampled = sampled;
            key.projection = target_.draft_projection_binding();
            if constexpr (requires(const Target& target) { target.draft_launch_binding(); }) {
                if (indirect_replay_ || wide_round_) {
                    key.native_projection = target_.draft_launch_binding();
                    key.projection = {};
                }
            }
            if (!staged_graph_input_) {
                try {
                    staged_graph_input_.emplace(batch_lanes_);
                } catch (const std::runtime_error&) {
                    staged_graph_allocation_failed_ = true;
                    trace_staged_replay(key, lanes, "eager:input-allocation");
                    return false;
                }
            }
            prepare_capture_dense();
            const auto* staged = staged_graph_input_->data();
            const auto publish = [&] {
                device_ops::gpu::copy(staged_graph_input_->data(), inputs, lanes.size() * sizeof(*inputs),
                                      device_ops::gpu::device_to_device, stream_);
                return true;
            };
            const exec::GraphRouteScope route(exec::GraphRoute::draft_staged_lanes);
            if (indirect_replay_ || wide_round_) {
                if (!publish_replay_rings(lanes)) {
                    trace_staged_replay(key, lanes, "eager:directory-allocation");
                    return false;
                }
                const auto capacity = replay_lane_capacity();
                const auto live = static_cast<unsigned>(lanes.size());
                const auto rung = serve::replay_lane_rung(live, capacity);
                if (rung == 0U) {
                    trace_staged_replay(key, lanes, "eager:width-limit");
                    return false;
                }
                bind_replay_ladder(capacity);
                indirect_lane_graphs_.reset(key.launch);
                if (indirect_replay_ && serve::speculative_replay_warm() && replay_warmed_epoch_ != key.launch)
                    warm_replay_ladder(key, lanes, inputs, sampled, capacity);
                // The rung names the executable. Filler lanes repeat live lane 0
                // (slot and position) with store_rows 0: they read its rings but
                // never store their block rows there; their other writes are
                // row-local and the replies below consume the live lanes only.
                key.blocks = rung;
                const auto padded = pad_replay_lanes(lanes, rung);
                const char* cause = "none";
                std::string detail;
                const auto result = indirect_lane_graphs_.submit(key, [&](auto& graph) {
                    publish();
                    fill_replay_lanes(live, rung);
                    const bool ran = graph.try_launch_resident(stream_, rung * c_.block, [&] {
                        forward_lane_blocks(padded, depth, nullptr, false, staged, sampled, true, true);
                    }, exec::kCohortTableMaxRows);
                    if (!ran) {
                        cause = graph.capture_failure();
                        detail = graph.capture_detail();
                    }
                    return ran;
                });
                indirect_lane_graphs_.count_lanes(live, rung);
                if (result == serve::SpeculativeReplayResult::capture_failed)
                    report_capture_failure(key, live, cause, detail);
                trace_staged_replay(key, lanes, serve::speculative_replay_result(result));
                if (indirect_lane_graphs_.receipt_due())
                    serve::print_speculative_replay_receipt("draft_staged_lanes", indirect_lane_graphs_.counts(),
                        replay_ladder_, indirect_lane_graphs_.limit());
                replay_captures_ += result == serve::SpeculativeReplayResult::capture ? 1U : 0U;
                if (serve::speculative_replay_launched(result)) {
                    ++replay_runs_;
                    return true;
                }
                return false;
            }
            for (std::size_t lane = 0U; lane < lanes.size(); ++lane) key.slots[lane] = lanes[lane].slot;
            auto* programs = staged_lane_graphs_.programs(key);
            if (!programs) {
                trace_staged_replay(key, lanes, "eager:program-allocation");
                return false;
            }
            const auto before = staged_lane_graphs_.instantiations();
            const bool ran = staged_lane_graphs_.try_launch(*programs, 0U, stream_, [&] {
                forward_lane_blocks(lanes, depth, nullptr, false, staged, sampled, true);
            }, publish);
            trace_staged_replay(key, lanes, !ran ? "eager:legacy-key-unavailable" :
                                 before == staged_lane_graphs_.instantiations() ? "replay" : "capture:legacy-slot-key");
            return ran;
        }
        return false;
    }

    void trace_staged_replay(const serve::StagedDraftReplayKey& key, std::span<const LaneRequest> lanes, const char* result) const {
        if (!serve::speculative_replay_trace()) return;
        auto slots = speculation_rng_detail::offset;
        auto positions = speculation_rng_detail::offset;
        for (const auto& lane : lanes) {
            speculation_rng_detail::hash_word(slots, lane.slot);
            speculation_rng_detail::hash_word(positions, lane.position);
        }
        const auto& proj = key.projection;
        const auto& native = key.native_projection;
        std::fprintf(stderr,
            "strix-speculative-replay/v1 route=draft_staged_lanes indirect=%u blocks=%u live=%zu depth=%u target=%llx weights=%llx "
            "epoch=%llu sampled=%u projection=%u/%u/%u/%u/%u dense=%u/%u/%u/%u/%u slots=%llx positions=%llx result=%s\n",
            unsigned{indirect_replay_ || wide_round_}, key.blocks, lanes.size(), key.depth, static_cast<unsigned long long>(key.target),
            static_cast<unsigned long long>(key.weights), static_cast<unsigned long long>(key.launch),
            unsigned{key.sampled}, static_cast<unsigned>(proj.kind), proj.rows,
            unsigned{proj.packed}, unsigned{proj.wide}, unsigned{proj.force_wide}, native.dense,
            unsigned{native.packed}, unsigned{native.wide}, unsigned{native.forced}, unsigned{native.packed_window},
            static_cast<unsigned long long>(slots), static_cast<unsigned long long>(positions), result);
    }

    [[nodiscard]] unsigned replay_lane_capacity() const noexcept {
        return std::min<unsigned>(batch_lanes_, static_cast<unsigned>(exec::kCohortTableMaxRows / c_.block));
    }

    // The key also names the dense projection binding (0 or 2) and greedy
    // or sampled drafting: up to four bindings of every (rung, depth). The
    // limit holds all of them unless the compile-time ceiling cuts it, which
    // the ladder line reports (capacity misses are then possible).
    // A target whose row-scaled dense context grows its workspace and split
    // tables on first use (cudaMalloc, pageable copies and a synchronize: all
    // illegal while a graph is recorded) stages them for every input width of
    // this drafter before its first capture. No device work on draft state;
    // the same kernels then run, so the arithmetic is unchanged. Once.
    void prepare_capture_dense() {
        if (capture_dense_prepared_) return;
        capture_dense_prepared_ = true;
        if constexpr (requires(Target& target, std::span<const unsigned> widths) {
                          target.prepare_dense_capture(widths);
                      }) {
            const std::array widths{static_cast<unsigned>(c_.hidden), static_cast<unsigned>(plan_.query_width),
                                    static_cast<unsigned>(c_.intermediate), static_cast<unsigned>(c_.tap_width())};
            target_.prepare_dense_capture(widths);
        }
    }

    static constexpr unsigned kReplayBindings = 4U;
    void bind_replay_ladder(unsigned capacity) {
        if (replay_ladder_ != 0U) return;
        replay_ladder_ = serve::replay_draft_ladder(capacity, max_drafts());
        indirect_lane_graphs_.bound(kReplayBindings * replay_ladder_);
        std::fprintf(stderr,
            "strix-speculative-replay-ladder/v1 route=draft_staged_lanes lane_capacity=%u rungs=%u max_depth=%u "
            "ladder=%zu bindings=%u limit=%zu capacity_misses_possible=%u warm=%u\n", capacity,
            serve::replay_lane_rungs(capacity), max_drafts(), replay_ladder_, kReplayBindings,
            indirect_lane_graphs_.limit(), unsigned{indirect_lane_graphs_.limit() < kReplayBindings * replay_ladder_},
            unsigned{indirect_replay_ && serve::speculative_replay_warm()});
    }

    // One line per failed capture (at most two per key: one retry).
    // `detail`: the text of the exception a throwing body raised (cause=work-threw), already quote-safe.
    void report_capture_failure(const serve::StagedDraftReplayKey& key, unsigned live, const char* cause,
                                const std::string& detail) const {
        std::fprintf(stderr, "strix-speculative-replay-capture-failed/v1 route=draft_staged_lanes blocks=%u live=%u "
            "depth=%u sampled=%u dense=%u cause=%s failed_total=%llu detail=\"%s\"\n", key.blocks, live, key.depth,
            unsigned{key.sampled}, key.native_projection.dense, cause,
            static_cast<unsigned long long>(indirect_lane_graphs_.counts().failed),
            detail.empty() ? "none" : detail.c_str());
    }

public:  // a device kernel template argument must not name a private type
    struct MaskReplayLanes {
        device_ops::LaneInput* inputs;
        __device__ void operator()(std::size_t i) const { inputs[i].store_rows = 0U; }
    };
private:

    // Live lanes first, then copies of live lane 0 up to the rung (host view).
    [[nodiscard]] std::span<const LaneRequest> pad_replay_lanes(std::span<const LaneRequest> lanes, unsigned rung) {
        const auto live = std::min<std::size_t>(lanes.size(), rung);
        replay_lanes_.assign(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(live));
        replay_lanes_.resize(rung, lanes.front());
        return replay_lanes_;
    }

    // Device view: entries [live, rung) of the staged input repeat entry 0,
    // written by doubling copies after the live inputs were published.
    void fill_replay_lanes(unsigned live, unsigned rung) {
        auto* staged = staged_graph_input_->data();
        if (live < rung)
            device_ops::gpu::copy(staged + live, staged, sizeof(*staged), device_ops::gpu::device_to_device, stream_);
        for (unsigned filled = live + 1U; filled < rung;) {
            const auto count = std::min(filled - live, rung - filled);
            device_ops::gpu::copy(staged + filled, staged + live, count * sizeof(*staged),
                                  device_ops::gpu::device_to_device, stream_);
            filled += count;
        }
        if (live < rung)
            device_ops::transform(rung - live, MaskReplayLanes{staged + live}, stream_, "mask replay filler lanes");
    }

    // Records every rung and depth of the ladder for the current binding on
    // the first eligible pass of a launch epoch. The warm launches run filler
    // work into row-local scratch that the live pass overwrites afterwards.
    void warm_replay_ladder(serve::StagedDraftReplayKey key, std::span<const LaneRequest> lanes,
                            const device_ops::LaneInput* inputs, bool sampled, unsigned capacity) {
        replay_warmed_epoch_ = key.launch;
        const auto started = std::chrono::steady_clock::now();
        const auto free_before = device_ops::gpu::memory_info().free;
        const auto counts_before = indirect_lane_graphs_.counts();
        // The pending failure word (context projection of this pass) survives
        // the warm: saved here, restored after the filler launches.
        if (!warm_failure_) warm_failure_.emplace(1U);
        device_ops::gpu::copy(warm_failure_->data(), failure_.data(), sizeof(unsigned),
                              device_ops::gpu::device_to_device, stream_);
        auto* staged = staged_graph_input_->data();
        const auto live = static_cast<unsigned>(std::min<std::size_t>(lanes.size(), capacity));
        device_ops::gpu::copy(staged, inputs, live * sizeof(*inputs), device_ops::gpu::device_to_device, stream_);
        fill_replay_lanes(live, capacity);
        // Warm output is discarded: no warm lane stores into a ring.
        device_ops::transform(live, MaskReplayLanes{staged}, stream_, "mask warm replay lanes");
        for (unsigned count = 1U, last = 0U; count <= capacity; ++count) {
            const auto rung = serve::replay_lane_rung(count, capacity);
            if (rung == last) continue;
            last = rung;
            const auto padded = pad_replay_lanes(lanes, rung);
            for (unsigned depth = 1U; depth <= max_drafts(); ++depth) {
                key.blocks = rung;
                key.depth = depth;
                if (indirect_lane_graphs_.contains(key) || indirect_lane_graphs_.size() >= indirect_lane_graphs_.limit())
                    continue;
                const char* cause = "none";
                std::string detail;
                const auto result = indirect_lane_graphs_.submit(key, [&](auto& graph) {
                    const bool ran = graph.try_launch_resident(stream_, rung * c_.block, [&] {
                        forward_lane_blocks(padded, depth, nullptr, false, staged, sampled, true, true);
                    }, exec::kCohortTableMaxRows);
                    if (!ran) {
                        cause = graph.capture_failure();
                        detail = graph.capture_detail();
                    }
                    return ran;
                });
                replay_captures_ += result == serve::SpeculativeReplayResult::capture ? 1U : 0U;
                if (result == serve::SpeculativeReplayResult::capture_failed)
                    report_capture_failure(key, rung, cause, detail);
            }
        }
        // Filler work may raise the shared failure flag; the live pass
        // resumes with the word it had before the warm.
        device_ops::gpu::copy(failure_.data(), warm_failure_->data(), sizeof(unsigned),
                              device_ops::gpu::device_to_device, stream_);
        serve::print_speculative_replay_receipt("draft_staged_lanes:warm", indirect_lane_graphs_.counts(),
                                                replay_ladder_, indirect_lane_graphs_.limit());
        const auto free_after = device_ops::gpu::memory_info().free;
        const auto& counts = indirect_lane_graphs_.counts();
        std::fprintf(stderr, "strix-speculative-replay-warm/v1 route=draft_staged_lanes live=%u host_ms=%.1f "
            "graph_mib=%.1f captures=%llu failed=%llu startup=%u\n", live,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count(),
            static_cast<double>(free_before > free_after ? free_before - free_after : 0U) / (1024.0 * 1024.0),
            static_cast<unsigned long long>(counts.capture - counts_before.capture),
            static_cast<unsigned long long>(counts.failed - counts_before.failed), unsigned{serve::speculative_replay_startup()});
    }

    // inputs points at the batched proposal image for the pass.
    void draft_lane_pass(std::span<const LaneRequest> lanes, std::size_t first_lane, bool can_reuse_staging,
                         const device_ops::LaneInput* inputs = nullptr, bool sampled = false,
                         ResidentBlockReplies* replies = nullptr) {
        // STRIX_STEP_FAMILY_TIMER (a static load when off): every lane draft pass (cohort lanes, foreground round,
        // batched proposals): context projection, layers, then drafter_head / drafter in score_block_rows.
        serve::step_family(serve::StepFamily::drafter, stream_);
        device_ops::gpu::clear(failure_.data(), sizeof(unsigned), stream_);
#if !defined(__HIPCC__)
        projection_binding_frozen_ = true;
#endif
        const bool context_pending = stage_lane_context(lanes);
        const auto depth = std::ranges::max(lanes, {}, &LaneRequest::count).count;
        const bool graphed = inputs ? staged_lane_graph_eligible(lanes.size())
                                    : can_reuse_staging && lane_graph_eligible(lanes.size());
        if (inputs && !graphed && serve::speculative_replay_trace()) {
            const char* reason = lanes.size() <= 1U && !indirect_replay_ ? "eager:single-lane" :
                !staged_graph_enabled_ || !graph_enabled_ ? "eager:disabled" :
                staged_graph_allocation_failed_ ? "eager:input-unavailable" :
                !split_workspace_.span().empty() ? "eager:split-kv" :
                lanes.size() > exec::kCohortTableMaxRows / c_.block ? "eager:width-limit" : "eager:unbound";
            trace_staged_replay({static_cast<unsigned>(lanes.size()), depth, 0U}, lanes, reason);
        }
        // An eager pass embeds its blocks beside the committed-context projection
        // (shared side stream). A replayable pass projects first, then replays.
        const auto embed = [&] { embed_lane_blocks(lanes, nullptr, inputs); };
        const auto context = [&](device_ops::gpu::Stream stream) {
            // All context kernels, including the target's dense binding, use
            // this stream until the committed rows are in the drafter's rings.
            struct RestoreStream {
                device_ops::gpu::Stream& stream;
                device_ops::gpu::Stream previous;
                ~RestoreStream() { stream = previous; }
            } restore{stream_, std::exchange(stream_, stream)};
            project_lane_context(lanes, inputs != nullptr);
        };
        if (!graphed && context_pending && target_.side_stream().run(stream_, context, embed)) {
            forward_lane_blocks(lanes, depth, nullptr, true, inputs, sampled, false, false, true);
        } else {
            project_lane_context(lanes, inputs != nullptr);
            const bool ran = graphed && (inputs ? try_staged_lane_graph(lanes, depth, inputs, sampled)
                                                : try_lane_graph(lanes, depth));
            if (!ran) forward_lane_blocks(lanes, depth, nullptr, false, inputs, sampled, false, false, true);
        }
        (replies ? *replies : lane_replies_).enqueue(first_lane, static_cast<unsigned>(lanes.size()), depth,
            picks_.data(), confidence_.data(), failure_.data(), stream_);
    }

    [[nodiscard]] const float* path_scores() const {
        return row_ops::path_score_storage(c_.selector_rank, serve::resident_tail_overlap_enabled(),
                                           unary_.data(), edges_.data());
    }

    void project_round_context(std::span<const LaneRequest> lanes, const RoundDraftNext* next, bool indirect) {
        const auto chunk = context_chunk();
        const auto block = c_.block;
        const auto tap_width = c_.tap_width();
        for_each_block_batch(lanes, chunk / block, [&](auto part, std::size_t first) {
            const auto rows = static_cast<unsigned>(part.size()) * block;
            if (batch_pointwise_ && part.size() > 1U) {
                device_ops::transform(std::size_t{rows} * tap_width, device_ops::WidenRoundTaps{
                    next + first, wide_.data(), block, tap_width}, stream_, "widen DFlash round tap batch");
                project_context_rows(rows, [&](unsigned layer, const std::uint16_t* gain) {
                    device_ops::rms(ck_.data(), gain, ck_.data(), rows * c_.kv_heads,
                                    device_ops::kHeadDim, c_.eps, stream_);
                    const auto store = [&]<bool Indirect>(auto slice, std::size_t begin) {
                        const auto offset = begin * block * plan_.kv_width;
                        device_ops::StoreRoundContext<Indirect> operation{{}, next + first + begin,
                            {ck_.data() + offset, device_ops::kHeadDim, c_.kv_heads, 0U, c_.rope_theta},
                            cv_.data() + offset, block, plan_.ring_slots(), failure_.data()};
                        if constexpr (Indirect) {
                            operation.caches = replay_caches(layer, next + first + begin, true);
                        } else {
                            for (std::size_t lane = 0; lane < slice.size(); ++lane) {
                                const auto& ring = *lane_contexts_[slice[lane].slot].rings[layer];
                                operation.rings[lane] = {ring.keys.data(), ring.values.data()};
                            }
                        }
                        device_ops::transform(slice.size() * block * plan_.kv_width / 2U, operation,
                                              stream_, "rotate and store DFlash round context batch");
                    };
                    for_each_block_batch(part, device_ops::StoreRoundContext<false>::capacity,
                        [&](auto slice, std::size_t begin) {
                            if (indirect) store.template operator()<true>(slice, begin);
                            else store.template operator()<false>(slice, begin);
                        });
                });
                return;
            }
            for (std::size_t i = 0; i < part.size(); ++i)
                device_ops::transform(std::size_t{block} * tap_width, device_ops::WidenGraphTaps{
                    &next[first + i].context, wide_.data() + i * block * tap_width, tap_width, failure_.data()},
                    stream_, "widen DFlash round taps");
            project_context_rows(rows, [&](unsigned layer, const std::uint16_t* gain) {
                for (std::size_t i = 0; i < part.size(); ++i) {
                    const auto& input = next[first + i].context;
                    const auto offset = i * block * plan_.kv_width;
                    auto* keys = ck_.data() + offset;
                    device_ops::norm_rotary(keys, gain, block, c_.kv_heads, 0U, c_.eps, c_.rope_theta,
                                            stream_, &input.tap_begin);
                    if (indirect) {
                        device_ops::transform(std::size_t{block} * plan_.kv_width, device_ops::StoreRoundContextLane{
                            keys, cv_.data() + offset, next + first + i, replay_caches(layer, next + first + i, true),
                            plan_.kv_width, failure_.data()}, stream_, "store indirect DFlash round context");
                    } else {
                        const auto& ring = *lane_contexts_[part[i].slot].rings[layer];
                        ring.store_indirect(keys, cv_.data() + offset, block, &input.tap_begin, &input.tap_rows,
                                            failure_.data(), stream_);
                    }
                }
            });
        });
    }

    void enqueue_lane_paths(const device_ops::LaneInput* lanes, unsigned blocks, unsigned depth, bool sampled) {
        const auto K = plan_.top_k;
        if (c_.selector_rank) {
            device_ops::transform(std::size_t{blocks} * depth * K * K,
                device_ops::BatchEdgeScores{edge_scores(0U, 0U), lanes, depth}, stream_, "DFlash batch selector scores");
        }
        const auto* scores = path_scores();
        const auto threads = blocks * device_ops::ViterbiPath::width;
        if (sampled) {
            device_ops::transform(threads, device_ops::BatchPaths<true, true>{scores, cand_.data(), lanes, depth,
                K, vocab_out_, picks_.data(), confidence_.data(), failure_.data(), path_gamma_}, stream_, "DFlash batch sample paths");
        } else {
            device_ops::transform(threads, device_ops::BatchPaths<false, true>{scores, cand_.data(), lanes, depth,
                K, vocab_out_, picks_.data(), confidence_.data(), failure_.data(), path_gamma_}, stream_, "DFlash batch MAP paths");
        }
    }

    void enqueue_selector_path(unsigned count, unsigned first = 0U) {
        const auto K = plan_.top_k;
        const auto offset = std::size_t{first} * K;
        device_ops::transform<true>(device_ops::ViterbiPath::width,
            device_ops::ViterbiPath{{path_scores() + offset * K, cand_.data() + offset,
            count, K, picks_.data() + first, confidence_.data() + first}, path_gamma_}, stream_, "DFlash selector path");
    }

    [[nodiscard]] exec::DraftGraphInput stage_context(unsigned anchor, unsigned token, bool graph_io = false,
                                                      bool exact_width = false) {
        const auto taps = validated_taps(anchor);
        const auto append = context_append(anchor);
        const auto tail = context_graph_tail(append.begin, append.end, context_chunk(), c_.block, exact_width, graph_io);
#if !defined(__HIPCC__)
        projection_binding_frozen_ = true;
#endif
        // A cold refresh writes the same status, so clear before that
        // refresh. On a warm pass, the tap-widen node can clear it.
        if (!tail.clear_in_graph) device_ops::gpu::clear(failure_.data(), sizeof(unsigned), stream_);
        refresh(taps, {append.begin, tail.eager_end});
        return {taps.data(), tail.eager_end, anchor - tail.eager_end, anchor, token, tail.clear_in_graph};
    }

    void project_captured_context(const exec::DraftGraphInput* input, unsigned rows) {
        const device_ops::WidenGraphTaps widen{input, wide_.data(), c_.tap_width(), failure_.data()};
        const auto elements = std::size_t{rows} * c_.tap_width();
        if (const auto slots = tap_ring())
            device_ops::transform<true>(elements, device_ops::WidenRingGraphTaps{widen, slots - 1U, elements},
                                        stream_, "widen captured DFlash tap ring");
        else
            device_ops::transform<true>(elements, widen, stream_, "widen captured DFlash taps");
        project_context_chunk(0U, rows, input);
    }

    // The synchronous greedy adapter owns staging until completion. A
    // width-specific weight image also keys the actual context tail width.
#if defined(__HIPCC__) || defined(__CUDACC__)
    struct Draw {
        double temperature;
        std::uint64_t key, first;
    };
public:  // CUDA kernel template arguments must be accessible.
    struct ExactPath {
        const float* edges;
        const unsigned* ids;
        unsigned rows, k, vocabulary;
        const Draw* draw;
        const unsigned* failure;
        ExactSelectorRow* reply;

        __device__ void operator()(std::size_t) const {
            // The solo launch has one logical thread. Keep the dynamically
            // indexed insertion-sort buffers in LDS across dependent rows.
            __shared__ unsigned sorted[16];
            __shared__ double probabilities[16];
            if (*failure || !sample_selector_path(edges, ids, rows, k, vocabulary,
                    draw->temperature, draw->key, draw->first, reply, sorted, probabilities))
                reply[0].count = 0;
        }
    };
private:
#endif
    void enqueue_solo_path(unsigned count) {
#if defined(__HIPCC__) || defined(__CUDACC__)
        if (exact_active_) {
            device_ops::transform<true>(1U, ExactPath{path_scores(), cand_.data(), count, plan_.top_k,
                vocab_out_, exact_->input.data(), failure_.data(), exact_->reply.data()},
                stream_, "exact solo proposal");
            return;
        }
#endif
        enqueue_selector_path(count);
    }

    bool try_graph(unsigned token, unsigned anchor, unsigned proposals, bool fuse_tail) {
        if constexpr (requires(const Target& target) { target.graph_context_rows(); target.graph_identity(); }) {
            if (!graph_enabled_ || (parallel_ && !parallel_->graphs()) || proposals >= exec::kResidentDraftVerifyRows) return false;
            bool exact_width = false;
            std::uint64_t row_weights = 0U;
#if !defined(__HIPCC__)
            exact_width = row_weight_graph_enabled_ && !row_weights_.empty() &&
                c_.block <= target_.graph_context_rows() && c_.block <= context_chunk();
            if (exact_width) row_weights = row_weight_graph_identity();
#endif
            if (!exact_width && !supports_captured_context()) return false;
            const auto metadata = stage_context(anchor, token, true, exact_width);
            const auto key = solo_context_graph_key(proposals, metadata.tap_rows, c_.block,
                                                    context_identity(target_.graph_identity()),
                                                    row_weights, exact_width ? serve::launch_epoch() : 0U);
            const exec::GraphRouteScope route(exec::GraphRoute::draft);
            const auto capture = [&](const exec::DraftGraphInput* input) {
                if (key.shape.context_rows != 0U) project_captured_context(input, key.shape.context_rows);
                forward_block(0U, 0U, proposals, fuse_tail, input);
                enqueue_solo_path(proposals);
            };
            if (parallel_) {
                parallel_->run(key.shape, shortlist_pass_, fuse_tail, metadata, capture);
                publish_captured_context(metadata);
                return true;
            }
            auto& graphs = solo_graphs(fuse_tail);
            const auto refused = graphs.capture_refusal().count;
            const bool launched = graphs.try_launch(stream_, key, metadata, proposals, capture);
            if (launched) {
                publish_captured_context(metadata);
            } else {
                report_capture_refusal("draft", graphs.capture_refusal(), refused, proposals);
                if (metadata.clear_failure) device_ops::gpu::clear(failure_.data(), sizeof(unsigned), stream_);
                refresh(validated_taps(anchor), {metadata.tap_begin, anchor});
                forward_block(token, anchor, proposals, fuse_tail);
                enqueue_solo_path(proposals);
            }
            return true;
        }
        return false;
    }

    using SoloGraphs = serve::DescriptorForwardGraphs<exec::DraftGraphInput, SoloContextGraphKey,
                                                      exec::kResidentDraftVerifyRows>;

    [[nodiscard]] SoloGraphs& solo_graphs([[maybe_unused]] bool fuse_tail) {
#if defined(__HIPCC__) || defined(__CUDACC__)
        if (exact_active_) {
            auto& cache = exact_->graphs[fuse_tail ? 1U : 0U];
            if (!cache) cache.emplace();
            return *cache;
        }
        // A singleton capture cannot replace or evict an incumbent graph.
        if (fuse_tail) {
            if (!fused_top_k_graphs_) fused_top_k_graphs_.emplace();
            return *fused_top_k_graphs_;
        }
#endif
        return graphs_;
    }

#if defined(__HIPCC__) || defined(__CUDACC__)
    static constexpr bool kGpuDrafter = true;
#else
    static constexpr bool kGpuDrafter = false;
#endif
#if defined(__HIPCC__)
    static constexpr bool kHipDrafter = true;
#else
    static constexpr bool kHipDrafter = false;
#endif

    // The width planner from the model's drafter policy (the adapter's width_planner_config()); the block and the
    // lane slots are the drafter's own. Unbound without an adapter policy: no default thresholds exist.
    void bind_width_planner() {
        if constexpr (requires(const Target& target) {
                          { target.width_planner_config() } -> std::convertible_to<WidthPlannerConfig>;
                      }) {
            WidthPlannerConfig config = target_.width_planner_config();
            config.block = c_.block;
            config.lanes = lane_slots_;
            width_planner_.emplace(config);
        } else if constexpr (requires(const Target& target) {
                                 { target.width_planner_policy() } -> std::convertible_to<std::optional<WidthPlannerConfig>>;
                             }) {
            if (std::optional<WidthPlannerConfig> config = target_.width_planner_policy()) {
                // The planner prices at most the rows the policy's route verifies; the drafter's block bounds it.
                config->block = std::min(config->block == 0U ? c_.block : config->block, c_.block);
                config->solo_verify_rows = std::min(config->solo_verify_rows == 0U ? config->block
                                                                                   : config->solo_verify_rows,
                                                    config->block);
                config->lanes = lane_slots_;
                width_planner_.emplace(*config);
            }
        }
    }
    [[nodiscard]] ResidentWidthPlanner& bound_width_planner() {
        if (!width_planner_)
            throw std::logic_error("DFlash device drafter: no width planner (the adapter supplies no drafter policy)");
        return *width_planner_;
    }
    [[nodiscard]] const ResidentWidthPlanner& bound_width_planner() const {
        if (!width_planner_)
            throw std::logic_error("DFlash device drafter: no width planner (the adapter supplies no drafter policy)");
        return *width_planner_;
    }

    [[nodiscard]] TargetTapContract bind_tap_contract() const {
        if constexpr (requires(const Target& target) {
                          { target.tap_contract() } -> std::convertible_to<TargetTapContract>;
                      }) {
            TargetTapContract target = target_.tap_contract();
            // Structural check of the declaration (a row, a stream, distinct layers, a plane row that fits); the
            // layer bound is the deepest tap the drafter itself reads, which serves() then pins layer for layer.
            std::uint32_t layers = 0U;
            for (const auto layer : c_.target_layers) layers = std::max(layers, static_cast<std::uint32_t>(layer) + 1U);
            target.validate(layers);
            if (!target.serves(ResidentPlan::tap_contract(c_, target.point)))
                throw std::invalid_argument("DFlash device drafter: the target's tap contract does not serve the "
                                            "drafter's tap layers and row width");
            return target;
        }
        return ResidentPlan::tap_contract(c_);
    }

    // STRIX_DFLASH_SPLIT_HALF (draft.split-half, TURBO schedule of draft.split-kv-window, default off): split-half
    // attention over the clean ring. It runs the split-KV window records (STRIX_DRAFT_SPLITKV_WINDOW must be
    // admitted: its workspace and its tier), for B in {4, 8, 16}. The resolver refuses an explicit 1 outside TURBO,
    // off HIP or without the window lever; the shape checks below refuse what it cannot see.
    [[nodiscard]] bool resolve_split_half(profile::Name tier, const profile::Lookup& env) const {
        if (!profile::drafter::split_half(tier, kHipDrafter, !window_workspace_.span().empty(), env)) return false;
#if defined(__HIPCC__)
        namespace skw = attn_core::split_kv_window;
        if (window_workspace_.span().empty() || !split_workspace_.span().empty() ||
            !ResidentPlan::half_tile_block(c_.block) ||
            !skw::admits_half(c_.block, plan_.attention_window(), plan_.group) ||
            !skw::clean_ring_holds(plan_.attention_window(), plan_.ring_slots(), true))
            throw std::invalid_argument("STRIX_DFLASH_SPLIT_HALF=1 needs STRIX_DRAFT_SPLITKV_WINDOW admitted, no "
                                        "key-split workspace, a windowed drafter of 4, 8 or 16 block rows and GQA "
                                        "group 4 or 8");
        return true;
#else
        throw std::invalid_argument("STRIX_DFLASH_SPLIT_HALF=1: split-half attention is bound on the HIP drafter only");
#endif
    }

    // The lever lookup of this binding: the entry point's, with the shortlist default of a target adapter that declares
    // one (shortlist_default_on(): the model's policy and a head this drafter can score).
    [[nodiscard]] profile::Lookup shortlist_lookup([[maybe_unused]] profile::Name tier, const profile::Lookup& env) const {
        if constexpr (requires(const Target& target) { { target.shortlist_default_on() } -> std::convertible_to<bool>; })
            return profile::drafter::with_shortlist_default(env, tier, kGpuDrafter && target_.shortlist_default_on());
        else
            return env;
    }

    // Chain feed only: a solo pass whose anchor is not where the reported ids lead (the last pass's anchor plus every
    // id reported since) followed commits this drafter was not told about, so the slot is unfed from there and its
    // passes hold the full head until the next prompt feeds it again.
    void note_chain_frontier([[maybe_unused]] std::uint32_t position) {
#if defined(__HIPCC__) || defined(__CUDACC__)
        if (!chain_feed_ || !shortlist_) return;
        if (chain_frontier_ && *chain_frontier_ != position) {
            chain_gap_ = true;
            shortlist_->fed.at(solo_slot_) = 0U;
        }
        chain_frontier_ = position;
#endif
    }

    void bind_shortlist_head() {
#if defined(__HIPCC__) || defined(__CUDACC__)
        if constexpr (requires(Target& target, std::span<const shortlist::TailUpdate> updates, const float* rows,
                               float* logits) {
                          { target.shortlist_geometry() } -> std::convertible_to<shortlist::Geometry>;
                          { target.shortlist_pressure() } -> std::convertible_to<shortlist::PressureConfig>;
                          { target.shortlist_plane_bind() } -> std::convertible_to<bool>;
                          target.shortlist_plane_update(updates);
                          target.head_shortlist(rows, 1U, logits);
                      }) {
            const shortlist::Geometry geometry = target_.shortlist_geometry();
            const shortlist::PressureConfig pressure = target_.shortlist_pressure();
            if (!geometry.valid() || geometry.vocab != vocab_out_ || !target_.shortlist_plane_bind())
                throw std::invalid_argument("STRIX_DFLASH_SHORTLIST_HEAD=1: the target's shortlist geometry does not "
                                            "cover its head vocabulary");
            shortlist_.emplace(geometry, pressure, lane_slots_, nullptr, c_.hidden, proposal_rows(), plan_.top_k,
                               stream_);
            // The control ids are candidates from the first pass on.
            shortlist_->tail.clear();
            shortlist::control_updates(geometry, shortlist_->tail);
            target_.shortlist_plane_update(shortlist_->tail);
            return;
        } else if constexpr (requires(Target& target) {
                          { target.shortlist_geometry() } -> std::convertible_to<shortlist::Geometry>;
                          { target.shortlist_pressure() } -> std::convertible_to<shortlist::PressureConfig>;
                          { target.shortlist_head_table() } -> std::convertible_to<const std::uint16_t*>;
                      }) {
            // The row counts, control ranges and miss window are the model's drafter policy (the adapter's).
            const shortlist::Geometry geometry = target_.shortlist_geometry();
            const shortlist::PressureConfig pressure = target_.shortlist_pressure();
            const std::uint16_t* table = target_.shortlist_head_table();
            if (table == nullptr || !geometry.valid() || geometry.vocab != vocab_out_)
                throw std::invalid_argument("STRIX_DFLASH_SHORTLIST_HEAD=1: the target's shortlist geometry does not "
                                            "cover its head vocabulary");
            shortlist_.emplace(geometry, pressure, lane_slots_, table, c_.hidden, proposal_rows(), plan_.top_k,
                               stream_);
            return;
        } else {
            throw std::invalid_argument("STRIX_DFLASH_SHORTLIST_HEAD=1: the target adapter supplies no shortlist head "
                                        "(shortlist_geometry, shortlist_pressure and a plane or a head table)");
        }
#else
        throw std::invalid_argument("STRIX_DFLASH_SHORTLIST_HEAD=1: the target adapter supplies no shortlist head "
                                    "(shortlist_geometry, shortlist_pressure, shortlist_head_table; drafter)");
#endif
    }

    // Decide the head of the solo pass anchored at `anchor` (the solo slot's last committed id). True: the pass runs
    // the shortlist head, with the device image brought up to the hot-rare table first. A slot whose prompt or
    // committed ids were not reported since its previous decided pass holds the full head (unfed).
    [[nodiscard]] bool shortlist_solo_pass([[maybe_unused]] std::uint32_t anchor) {
#if defined(__HIPCC__) || defined(__CUDACC__)
        if (!shortlist_) return false;
        const unsigned slot = solo_slot_;
        auto& fed = shortlist_->fed.at(slot);
        if (fed == 0U) {
            (void)shortlist_->head.hold_full(slot);
            return false;
        }
        fed = 0U;
        try {
            sync_shortlist_image();
        } catch (...) {
            // The table already counts the drained slots as carried: without the gather the head would be blind
            // to them. Unbind the shortlist head; every later pass runs the full head.
            shortlist_.reset();
            throw;
        }
        return shortlist_->head.decide(slot, anchor).head == shortlist::HeadKind::shortlist;
#else
        return false;
#endif
    }

#if defined(__HIPCC__) || defined(__CUDACC__)
    void sync_shortlist_image() {
        auto& state = *shortlist_;
        state.pending.clear();
        if (state.head.table().drain_updates(state.pending) == 0U) return;
        state.tail.clear();
        const auto& geometry = state.head.table().geometry();
        for (const auto& update : state.pending) state.tail.push_back(shortlist::tail_update(geometry, update));
        if (!state.table) {
            plane_shortlist_update(state.tail);
            return;
        }
        state.gather(state.tail, c_.hidden, stream_, "gather DFlash hot-rare head rows");
    }

    // The plane form's adapter calls (a no-op for an adapter that supplies the image form).
    void plane_shortlist_update([[maybe_unused]] std::span<const shortlist::TailUpdate> rows) {
        if constexpr (requires(Target& target) { target.shortlist_plane_update(rows); })
            target_.shortlist_plane_update(rows);
    }
    [[nodiscard]] bool plane_shortlist_rows([[maybe_unused]] const float* rows, [[maybe_unused]] unsigned k) {
        if constexpr (requires(Target& target, float* logits) { target.head_shortlist(rows, k, logits); }) {
            target_.head_shortlist(rows, k, logits_.data());
            return true;
        } else {
            return false;
        }
    }

    // The shortlist candidates of `k` proposal rows. Image form: fused score + top-k into unary_ / cand_ (the layout
    // top_k writes), returns true. Plane form: the adapter's head logits of the candidates in logits_, every other id
    // masked; returns false (the caller ranks the plane).
    [[nodiscard]] bool score_shortlist_rows(const float* rows, unsigned k) {
        auto& state = *shortlist_;
        if (!state.table) {
            if (!plane_shortlist_rows(rows, k))
                throw std::logic_error("DFlash resident: a shortlist pass without a head image or a plane");
            return false;
        }
        const auto K = plan_.top_k;
        const shortlist::Image image{state.head.table().geometry(), state.table, state.tail_rows.data(),
                                     state.tail_ids.data(), c_.hidden};
        auto top = shortlist::fused_top(image, rows, ShortlistState::segments,
                                                             state.part_values.data(), state.part_ids.data(),
                                                             failure_.data());
        if (parallel_) {
            const auto part = draft_slice(image.geometry.candidates(), parallel_->rank());
            top.score.begin = part.first;
            top.score.count = part.count;
        }
        device_ops::check(ordered_head_ ? shortlist::launch_ordered_top(K, k, top, logits_.data(), stream_)
                                       : shortlist::launch_fused_top(K, k, top, stream_), "DFlash shortlist head");
        device_ops::transform<true>(k, top.merge(K, unary_.data(), cand_.data()), stream_,
                                    "DFlash shortlist top-k merge");
        return true;
    }
#endif

    void reserve_solo_reply() {
        if (!envcfg::flag("STRIX_DFLASH_PINNED_REPLY", true, EnvFlagMatch::exact)) return;
        try {
            solo_reply_.emplace();
            solo_reply_->start_device(1U, max_drafts(), 1U);
            solo_reply_->reserve_pinned();
        } catch (const std::runtime_error&) {
            solo_reply_.reset();
        }
    }

    void submit_draft(const exec::StepBlock& step, std::span<exec::RowOut> picks, std::span<float> confidence) {
        const auto& anchor = step.row[0];
        const auto rows = std::span(step.row).first(step.h.rows);
        const auto k = static_cast<std::uint32_t>(std::ranges::count_if(rows, [](const exec::StepRow& row) {
            return (row.flags & exec::step_sample) != 0U;
        }));
        if (step.h.rows != c_.block || anchor.token >= c_.vocab || k == 0U || k > max_drafts())
            throw std::invalid_argument("invalid resident DFlash block");
        const bool fuse_tail = fused_top_k_ && device_ops::TopMergeTail::admits(ChainDraftWidthScope::live_lanes(), k);
        // A parallel graph distinguishes full and indexed projections.
        // The ordinary solo cache holds the full head only.
        note_chain_frontier(anchor.position);
        struct ShortlistScope {
            bool& flag;
            ~ShortlistScope() { flag = false; }
        } scope{shortlist_pass_};
        shortlist_pass_ = shortlist_solo_pass(anchor.token);
#if defined(__HIPCC__) || defined(__CUDACC__)
        if (exact_active_)
            device_ops::gpu::copy(exact_->input.data(), exact_->host.span().data(), sizeof(Draw),
                                  device_ops::gpu::host_to_device, stream_);
#endif
        if ((shortlist_pass_ && !parallel_) || !try_graph(anchor.token, anchor.position, k, fuse_tail)) {
            prepare_context(anchor.position);
            forward_block(anchor.token, anchor.position, k, fuse_tail);
            enqueue_solo_path(k);
        }

        // Proposal j is read from row j + 1. Confidence is the selector's per-pick softmax.
        const auto scores = confidence.subspan(1U, k);
#if defined(__HIPCC__) || defined(__CUDACC__)
        if (exact_active_) {
            const auto rows_out = exact_->rows.span().first(k);
            device_ops::gpu::copy(rows_out.data(), exact_->reply.data(), rows_out.size_bytes(),
                                  device_ops::gpu::device_to_host, stream_);
            device_ops::gpu::synchronize(stream_);
            if (!rows_out.front().count) throw std::runtime_error("invalid sampled selector path");
            for (unsigned i = 0; i < k; ++i) {
                const auto& row = rows_out[i];
                picks[i + 1U] = {row.token, 0.0F, 0.0F, exec::RowStatus::picked};
                scores[i] = 0.0F;
                for (unsigned j = 0; j < row.count; ++j)
                    if (row.entries[j].token_id == row.token)
                        scores[i] = static_cast<float>(row.entries[j].mass) / static_cast<float>(ExactDistribution::denominator);
            }
        } else
#endif
        if (solo_reply_) {
            auto& reply = *solo_reply_;
            reply.enqueue(0U, 1U, k, picks_.data(), confidence_.data(), failure_.data(), stream_);
            try {
                reply.read_pinned(stream_);
            } catch (...) {
                try { device_ops::gpu::synchronize(stream_); }
                catch (...) { reply.abandon_pinned(); }
                throw;
            }
            const auto proposals = reply.checked_rows(0U, k, vocab_out_);
            for (std::uint32_t i = 0; i < k; ++i) {
                picks[i + 1U] = {proposals[i].token, 0.0F, 0.0F, exec::RowStatus::picked};
                scores[i] = proposals[i].confidence;
            }
        } else {
            std::array<std::uint32_t, exec::kStepMaxRows> tokens{};
            const auto proposals = std::span(tokens).first(k);
            device_ops::gpu::copy(proposals.data(), picks_.data(), proposals.size_bytes(),
                                  device_ops::gpu::device_to_host, stream_);
            device_ops::gpu::copy(scores.data(), confidence_.data(), scores.size_bytes(),
                                  device_ops::gpu::device_to_host, stream_);
            device_ops::gpu::copy(&completed_failure_, failure_.data(), sizeof(completed_failure_),
                                  device_ops::gpu::device_to_host, stream_);
            device_ops::gpu::synchronize(stream_);
            if (completed_failure_ || std::ranges::any_of(proposals, [&](std::uint32_t id) { return id >= vocab_out_; }))
                throw std::runtime_error("DFlash rejected non-finite attention or proposal logits");
            for (std::uint32_t i = 0; i < k; ++i)
                picks[i + 1U] = {proposals[i], 0.0F, 0.0F, exec::RowStatus::picked};
        }
        // The pass's selector probabilities, for solo_width_plan().
        solo_drafts_ = std::min<std::uint32_t>(k, kVerifyOptMaxDepth);
        solo_position_ = static_cast<std::uint32_t>(anchor.position);
        std::copy_n(scores.begin(), solo_drafts_, solo_confidence_.begin());
        if (graph_trace_) {
            ++passes_;
            pinned_replies_ += static_cast<std::uint64_t>(solo_reply_.has_value());
            speculation_rng_detail::hash_word(proposal_digest_, k);
            for (unsigned row = 0U; row < k; ++row) {
                speculation_rng_detail::hash_word(proposal_digest_, picks[row + 1U].id);
                speculation_rng_detail::hash_word(proposal_digest_, std::bit_cast<std::uint32_t>(scores[row]));
            }
        }
    }

    Target target_;
    device_ops::gpu::Stream stream_;
    unsigned vocab_out_;
    ResidentPlan plan_;
    const float path_gamma_;
    const lowprec::w6::Options w6_options_;
    ResidentWeights weights_;
    const Config& c_;
#if defined(__HIPCC__)
    const q6p::Tensor w6_head_;
    device_ops::gpu::Buffer<std::uint16_t> w6_activations_;
#endif
    const unsigned lane_slots_;
    const unsigned batch_lanes_;
    bool chain_feed_ = false;                      // accept() feeds the shortlist head (shortlist_chain_feed)
    std::optional<std::uint32_t> chain_frontier_;  // anchor position the reported ids lead to (set by a solo pass)
    bool chain_gap_ = false;                       // the reports missed commits: unfed until the next prompt
    const bool managed_round_;
    const bool early_lane_reply_;
    const bool indirect_replay_;
    bool wide_round_ = false;
    const bool trace_lane_drafts_ = envcfg::flag("STRIX_SERVE_STEP_TRACE", false);
    std::size_t last_successor_receipt_lanes_{};
    double lane_submit_ms_ = 0.0;
    std::size_t lane_context_rows_ = 0U;
    unsigned lane_context_batches_ = 0U, lane_graph_captures_ = 0U;
    std::uint64_t lane_graph_runs_ = 0U;
    const bool batched_proposals_ = envcfg::flag("STRIX_DFLASH_BATCH_PROPOSALS", true, EnvFlagMatch::exact);
    const bool batch_pointwise_ = envcfg::flag("STRIX_DFLASH_BATCH_POINTWISE", true, EnvFlagMatch::exact);
    const bool staged_graph_enabled_ = envcfg::flag("STRIX_DFLASH_STAGED_LANE_GRAPH", true, EnvFlagMatch::exact);
    const bool sampled_batches_;
    const bool round_lookahead_ = batched_proposals_ && lane_slots_ > 1U &&
        serve::speculative_graph_lookahead_enabled() && exec::resident_draft_graph_requested();
    exec::DraftRunner draft_runner_;
#if !defined(__HIPCC__)
    const bool radix_top16_ = envcfg::flag("STRIX_CUDA_DFLASH_RADIX_TOP16", true);
#endif
    ParallelBlockDrafter controller_;
#if !defined(__HIPCC__)
    std::vector<BoundRowWeight> row_weights_;
    bool projection_binding_frozen_ = false;
    const bool row_weight_graph_enabled_ = envcfg::flag("STRIX_DFLASH_ROW_WEIGHT_GRAPH", true, EnvFlagMatch::exact);
#endif
    Rings rings_;
    std::optional<device_ops::gpu::Buffer<std::uint16_t>> round_ring_storage_;
    std::vector<LaneContext> lane_contexts_;
    std::vector<LaneRequest> last_round_lanes_;
    std::optional<RoundDrafts> round_drafts_;
    std::optional<serve::SpeculativeRoundHostBuffer<DraftRingEntry>> draft_ring_;
    std::optional<serve::SpeculativeRoundHostBuffer<std::uint32_t>> draft_ring_head_;
    std::uint32_t draft_ring_seen_ = 0U;
    std::uint64_t draft_ring_unchecked_ = 0U;
    std::vector<bool> draft_ring_checked_;
    std::vector<RoundFrontier> draft_ring_expected_;  // host successor frontier per slot at the last reconcile
    [[nodiscard]] static bool draft_window_start_mismatch(const DraftRingEntry& entry, std::uint32_t start) noexcept {
        return draft_ring_window_start(entry) != start;
    }
    std::vector<std::uint32_t> ring_ids_;
    std::uint64_t draft_ring_mismatches_ = 0U;
    std::optional<serve::SpeculativeRoundHostBuffer<RoundDraftTake>> sampled_round_takes_;
    std::vector<LaneRequest> sampled_round_lanes_;
    bool resident_inputs_declined_ = false;
    std::uint64_t round_binding_ = 0U;
    std::uint64_t round_reused_drafts_ = 0U;
    std::vector<LaneTapRange> lane_tap_ranges_;
    std::vector<attn::lanes::PreparedBf16Lane> attention_lanes_;
    ResidentBlockReplies lane_replies_;
    std::optional<ResidentBlockReplies> solo_reply_;
    std::vector<bool> used_lane_slots_;
    std::optional<resident_block_detail::PinnedRows<device_ops::LaneInput>> lane_input_host_;
    std::optional<device_ops::gpu::Buffer<device_ops::LaneInput>> lane_input_device_;
    std::size_t pending_lanes_ = 0U;
    device_ops::gpu::Buffer<float> x_, n_, t_, branch_, q_, att_, k_, v_, gate_, up_, delta_;
    device_ops::gpu::Buffer<std::uint16_t> zero_;
    device_ops::gpu::Buffer<unsigned> failure_;
    device_ops::gpu::Buffer<float> split_workspace_;
    device_ops::gpu::Buffer<float> window_workspace_;
    device_ops::gpu::Buffer<float> wide_, fused_, ck_, cv_, logits_, top_values_;
    device_ops::gpu::Buffer<std::uint32_t> top_ids_;
    device_ops::gpu::Buffer<float> mid_values_;
    device_ops::gpu::Buffer<std::uint32_t> mid_ids_;
    device_ops::gpu::Buffer<float> unary_;
    device_ops::gpu::Buffer<std::uint32_t> cand_;
    device_ops::gpu::Buffer<float> hsel_, edges_;
    device_ops::gpu::Buffer<std::uint32_t> picks_;
    device_ops::gpu::Buffer<float> confidence_;
    bool fused_top_k_ = false;
    // Exact: one-pass top-k (STRIX_DFLASH_TOPK_ONEPASS, both backends; see topk_onepass()).
    bool one_pass_top_k_ = topk_onepass();
    SoloGraphs graphs_;
#if defined(__HIPCC__) || defined(__CUDACC__)
    struct ExactState {
        explicit ExactState(unsigned count) : rows(count), reply(count) {}
        resident_block_detail::PinnedRows<Draw> host{1U};
        device_ops::gpu::Buffer<Draw> input{1U};
        resident_block_detail::PinnedRows<ExactSelectorRow> rows;
        device_ops::gpu::Buffer<ExactSelectorRow> reply;
        std::optional<SoloGraphs> graphs[2];
    };
    std::optional<ExactState> exact_;
    bool exact_active_ = false;
    std::optional<SoloGraphs> fused_top_k_graphs_;
#endif
    serve::DescriptorForwardGraphs<LaneGraphInputs, LaneGraphKey, exec::kWidthGraphCacheEntries> lane_graphs_;
    std::optional<ReplayDirectory> replay_directory_;
    bool replay_directory_failed_ = false;
    std::optional<device_ops::gpu::Buffer<device_ops::LaneInput>> staged_graph_input_;
    serve::ForwardGraphs<LaneGraphKey, exec::kWidthGraphCacheEntries> staged_lane_graphs_;
    // Bounded at first use to the (rung, depth) ladder (bind_replay_ladder).
    serve::SpeculativeReplayCache<serve::StagedDraftReplayKey, device::native::StepGraph,
        serve::kSpeculativeReplayLadderCeiling>
        indirect_lane_graphs_;
    std::size_t replay_ladder_ = 0U;
    std::optional<std::uint64_t> replay_warmed_epoch_;
    std::optional<device_ops::gpu::Buffer<unsigned>> warm_failure_;
    std::vector<LaneRequest> replay_lanes_;
    unsigned replay_captures_ = 0U;
    std::uint64_t replay_runs_ = 0U;
    bool staged_graph_allocation_failed_ = false;
    bool capture_dense_prepared_ = false;
    const bool graph_trace_ = envcfg::flag("STRIX_DFLASH_GRAPH_TRACE", false, EnvFlagMatch::exact);
    bool capture_refusal_reported_ = false;
    std::uint64_t proposal_digest_ = speculation_rng_detail::offset;
    std::uint64_t passes_ = 0U;
    std::uint64_t pinned_replies_ = 0U;
    const bool graph_enabled_ = serve::resolve_forward_graph_opt_in("STRIX_DFLASH_GRAPH");
    unsigned projected_ = 0U;
    unsigned completed_failure_ = 0U;
    bool failed_ = false;
    TargetTapContract tap_contract_;
    std::optional<ResidentWidthPlanner> width_planner_;
    std::array<float, kVerifyOptMaxDepth> solo_confidence_{};
    std::uint32_t solo_drafts_ = 0U, solo_position_ = 0U;
    unsigned solo_slot_ = 0U;
    // Block drafter levers of strix/profile/drafter.hpp, default off (see resolve_split_half, ragged_head_layout,
    // bind_shortlist_head).
    bool split_half_ = false;
    bool ragged_head_ = false;
    ParallelDrafter* parallel_ = nullptr;
    bool ordered_head_ = false;
    bool shortlist_pass_ = false;  // the pass being enqueued runs the shortlist head
#if defined(__HIPCC__) || defined(__CUDACC__)
    struct ShortlistState {
        static constexpr unsigned segments = 8U;  // candidate segments per proposal row
        ShortlistState(const shortlist::Geometry& geometry, const shortlist::PressureConfig& pressure, unsigned lanes,
                       const std::uint16_t* head_table, unsigned hidden, std::size_t rows, unsigned top_k,
                       device_ops::gpu::Stream stream)
            : head(geometry, lanes, pressure), table(head_table),
              // head_table == nullptr: the plane form (the adapter keeps the candidate ids and scores them itself),
              // so the packed tail image is one unused row.
              tail_rows(head_table ? std::size_t{geometry.tail_rows()} * hidden : std::size_t{1}),
              tail_ids(head_table ? std::size_t{geometry.tail_rows()} : std::size_t{1}),
              updates(head_table ? std::size_t{geometry.tail_rows()} : std::size_t{1}),
              part_values(head_table ? rows * segments * top_k : std::size_t{1}), part_ids(part_values.span().size()),
              fed(std::max(lanes, 1U), 0U) {
            pending.reserve(geometry.dynamic_rows);
            tail.reserve(geometry.tail_rows());
            if (!head_table) return;
            // Every dynamic slot starts empty; the control rows are gathered once, here.
            const std::vector<std::uint32_t> empty(geometry.tail_rows(), shortlist::kNoToken);
            device_ops::gpu::copy(tail_ids.data(), empty.data(), empty.size() * sizeof(std::uint32_t),
                                  device_ops::gpu::host_to_device, stream);
            shortlist::control_updates(geometry, tail);
            gather(tail, hidden, stream, "gather DFlash shortlist control rows");
        }
        // Tail rows of the packed image to rewrite (distinct rows): the head rows of their tokens.
        void gather(const std::vector<shortlist::TailUpdate>& rows, unsigned hidden, device_ops::gpu::Stream stream,
                    const char* what) {
            if (rows.empty()) {
                device_ops::gpu::synchronize(stream);
                return;
            }
            device_ops::gpu::copy(updates.data(), rows.data(), rows.size() * sizeof(shortlist::TailUpdate),
                                  device_ops::gpu::host_to_device, stream);
            device_ops::transform(rows.size() * hidden,
                shortlist::GatherTailRows{updates.data(), table, tail_rows.data(), tail_ids.data(), hidden}, stream,
                what);
            // The update list is pageable host memory: drain before it is reused. New rare ids are infrequent.
            device_ops::gpu::synchronize(stream);
        }
        shortlist::Head head;
        const std::uint16_t* table;  // the target's BF16 head rows (nullptr: the plane form)
        device_ops::gpu::Buffer<std::uint16_t> tail_rows;  // packed tail image: control rows, then dynamic slots
        device_ops::gpu::Buffer<std::uint32_t> tail_ids;
        device_ops::gpu::Buffer<shortlist::TailUpdate> updates;
        device_ops::gpu::Buffer<float> part_values;
        device_ops::gpu::Buffer<std::uint32_t> part_ids;
        std::vector<shortlist::SlotUpdate> pending;
        std::vector<shortlist::TailUpdate> tail;
        std::vector<std::uint8_t> fed;  // per lane: prompt or committed ids reported since its last decided pass
    };
    std::optional<ShortlistState> shortlist_;
#endif
};

}  // namespace strix::spec::dflash
