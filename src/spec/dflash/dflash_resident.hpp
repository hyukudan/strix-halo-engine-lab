#pragma once

// Block-diffusion drafter (the DFlash family), device-resident forward.
// Home: shared (strix::spec::dflash). Same contract as the host reference (include/strix/spec/dflash_drafter.hpp): the
// geometry, block, window, taps, conv and selector are the drafter's config.json (spec::dflash::Config), not code. The
// target supplies its boundary through a small adapter (the Target concept below): its BF16 dense rows, its embedding
// table + embedding norm, its head and its committed tap plane. The composition reuses shared device pieces only: the
// backend's BF16 dense rows, the RMS rows, split-half RoPE, the prepared BF16 attention (bidirectional block + preceding
// window bounded by the block or query position through attn_core::mask::block_row_range), SwiGLU, and the KV row
// store. Its own pointwise functors cover grouped convolution, canonical top-k, selector edge scores and path, so
// one body serves CUDA and HIP.
//
// Numerics: BF16-rounded projections and residual rows (the DSpark device convention); the selector scores in FP32.
// Ties of the top-k keep the lower id (the host reference's order). Exactness of the emitted ids never depends on the
// drafter: verification decides every token.

#include "core/row_transforms.hpp"
#include "core/lowprec_resident_projection.hpp"
#include "strix/env_flags.hpp"
#include "spec/dflash/context_graph.hpp"
#include "spec/dflash/dflash_rows.hpp"
#include "spec/dflash/resident_plan.hpp"
#include "spec/lane/resident_block_replies.hpp"
#include "core/weight_slice_loader.hpp"
#include "ops/glu/swiglu_rows.hpp"
#include "ops/rope/split_half_device.hpp"
#include "strix/device/runtime.hpp"
#include "strix/spec/draft/draft_runner.hpp"
#include "serve/speculative_round.hpp"
#include "strix/spec/lane/block_batch.hpp"
#include "strix/exec/draft_graph.hpp"
#include "strix/serve/forward_graphs.hpp"
#include "strix/serve/mixed_verify.hpp"
#include "strix/serve/resident_append_kind.hpp"
#include "strix/serve/proposal_depth.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/prepared_lanes.hpp"
#include "strix/profile/all_on_tier.hpp"
#include "strix/serve/device_side_stream.hpp"
#include "attn_core/dense_flash_keysplit.hpp"
#include "attn_core/prepared_gqa_attention.hpp"
#include "strix/spec/block/block_parallel.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/env_flags.hpp"
#include "strix/lowprec/q6p32.hpp"
#include "strix/spec/dflash/linears.hpp"
#include "strix/weight/resident_slices.hpp"
#include "strix/weight/tensor_access.hpp"

#if defined(__HIPCC__)
#include "attn_core/prepared_bf16_blocks.hpp"
#include "core/hip_weight_uploader.hpp"
#include "core/lowprec_hip/q6p32.hpp"
#include "ops/norm/rms_bf16_rows.hpp"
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

namespace strix::spec::dflash {

namespace device_ops {

namespace gpu = strix::device::native;

inline constexpr unsigned kHeadDim = ResidentPlan::head_dim;
inline constexpr unsigned kGroup = ResidentPlan::group;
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
        const auto ring = rings[lane];
        const StoreIndirectKv store{rotate.rows, values + offset, ring.keys, ring.values,
            &input.tap_begin, &input.tap_rows, width, slots, failure};
        store(channel);
        store(channel + half);
    }
};

// One layer's context K/V ring (BF16 prepared rows, slot = position % slots).
struct LaneGraphInput {
    std::uint32_t frontier;
    std::uint32_t anchor;
};

struct KvRing {
    KvRing(unsigned capacity, unsigned kv_width)
        : keys(std::size_t{capacity} * kv_width), values(keys.span().size()), slots(capacity), width(kv_width) {}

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
        const cuda_core::AttentionDims dims{heads * kGroup, heads, kHeadDim, 1.0F, slots};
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

    gpu::Buffer<std::uint16_t> keys, values;
    unsigned slots, width;
};

#if defined(__HIPCC__)
template <bool RowWindow>
struct HipAttentionPolicy
    : attn_core::dense::PreparedBf16Policy<kHeadDim, kGroup, false, false, 1U, 16U, true, false, RowWindow> {
    static constexpr float kScaleLog2 = 0.08838834764831845F * 1.4426950408889634F;
};

template <bool RowWindow>
hipError_t attend_hip_block(unsigned kv_heads, unsigned window, const attn_core::PreparedGqaAttentionRows& block,
                            const attn_core::dense::PreparedBf16Cache& view, const KvRing& ring,
                            unsigned* failure, gpu::Stream stream, const std::uint32_t* device_anchor,
                            std::span<float> split_workspace) {
    namespace dense = attn_core::dense;
    using Policy = HipAttentionPolicy<RowWindow>;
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
    const unsigned heads = kv_heads * kGroup;
    const auto splits = dense::block_key_split_capacity(block.count, window);
    using Replay = dense::PreparedBf16BlockPolicy<Policy, RowWindow, true>;
    return dense::launch<Replay, true>({args, device_anchor}, heads, stream, split_workspace.data(), splits);
}
#endif

// Block rows always attend every block row. The per-query form bounds the preceding context by each position.
inline void attend(unsigned heads, unsigned kv_heads, unsigned window, bool row_window, unsigned anchor,
                   unsigned rows, const KvRing& ring,
                   const float* q, const float* k, const float* v, float* output, const std::uint16_t* zeros,
                   unsigned* failure, gpu::Stream stream, const std::uint32_t* device_anchor = nullptr,
                   std::span<float> split_workspace = {}) {
#if defined(__HIPCC__)
    (void)heads;
    const attn_core::PreparedGqaAttentionRows block{q, k, v, nullptr, nullptr, output, anchor, rows};
    const attn_core::dense::PreparedBf16Cache view{ring.keys.data(), ring.values.data(), zeros, ring.slots, true};
    const auto status = row_window
        ? attend_hip_block<true>(kv_heads, window, block, view, ring, failure, stream, device_anchor, split_workspace)
        : attend_hip_block<false>(kv_heads, window, block, view, ring, failure, stream, device_anchor, split_workspace);
    check(status, "attend DFlash block");
#else
    (void)zeros;
    const cuda_core::AttentionDims dims{heads, kv_heads, kHeadDim, 1.0F / std::sqrt(static_cast<float>(kHeadDim)), ring.slots};
    const cuda_core::PreparedBf16Flash policy{nullptr, nullptr, 0U, window, true, true, row_window};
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

struct StoreBlockLanes {
    const float* keys;
    const float* values;
    attn::lanes::LaneBlock block;
    attn::lanes::DeviceLanePositions positions;
    unsigned rows, width;
    unsigned* failure;
    __device__ void operator()(std::size_t i) const {
        const auto stride = std::size_t{rows} * width;
        const auto lane = block.lane[i / stride];
        const auto index = block.first_row + i / stride;
        const auto first = index * stride;
        const auto position = positions.resolve(index, lane.first_position);
        StoreIndirectKv{keys + first, values + first, lane.keys, lane.values,
                         &position, nullptr, width, lane.cache_slots, failure}(i % stride);
    }
};

inline void attend_blocks(unsigned heads, unsigned kv_heads, unsigned window, bool row_window, unsigned rows,
    std::span<const attn::lanes::PreparedBf16Lane> lanes, const float* q, const float* k, const float* v,
    float* output, const std::uint16_t* zeros, unsigned* failure, gpu::Stream stream,
    attn::lanes::DeviceLanePositions positions = {}) {
    const auto launches = attn::lanes::launch_count(lanes.size());
    const unsigned width = kv_heads * kHeadDim;
#if defined(__HIPCC__)
    auto* store_failure = failure;
#else
    unsigned* store_failure = nullptr;
#endif
    for (unsigned i = 0; i < launches; ++i) {
        const auto block = attn::lanes::make_block(lanes, i);
        transform(std::size_t{block.count} * rows * width, StoreBlockLanes{k, v, block, positions, rows, width, store_failure},
                  stream, "store DFlash block lanes");
    }
#if defined(__HIPCC__)
    (void)heads;
    namespace dense = attn_core::dense;
    const dense::PreparedBf16Args image{q, output, nullptr, nullptr, zeros, failure, rows, kv_heads,
        0U, window, 0U, true, {}, {}};
    const auto status = row_window
        ? dense::launch_prepared_bf16_blocks<HipAttentionPolicy<true>>(image, lanes, stream, positions)
        : dense::launch_prepared_bf16_blocks<HipAttentionPolicy<false>>(image, lanes, stream, positions);
    check(status, "attend DFlash block lanes");
#else
    (void)zeros;
    const cuda_core::AttentionDims dims{heads, kv_heads, kHeadDim, 1.0F / std::sqrt(static_cast<float>(kHeadDim)), 0U};
    const cuda_core::PreparedBf16Flash policy{nullptr, nullptr, 0U, window, true, true, row_window};
    check(cuda_core::attention_prefill_prepared_bf16_blocks(dims, policy, {.q = q, .out = output}, rows, lanes, stream, positions),
          "attend DFlash block lanes");
    check(attn_core::enqueue_validate_prepared_finite(
        {q, k, v, nullptr, nullptr, output, 0U, rows * static_cast<unsigned>(lanes.size())},
        heads, kv_heads, kHeadDim, 0U, failure, stream), "validate DFlash block lanes");
#endif
}

#if defined(__HIPCC__)
namespace w6 = lowprec::hip_backend::w6;
#endif

inline lowprec::w6::Options w6_options(profile::Name tier) {
#if defined(__HIPCC__)
    return lowprec::w6::resolve(tier, envcfg::flag("STRIX_DRAFT_W6", false, EnvFlagMatch::exact),
        envcfg::flag("STRIX_DRAFT_SELECTOR_W6", false, EnvFlagMatch::exact));
#else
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

// The drafter's config.json + model.safetensors, with optional packed layer linears.
class ResidentWeights {
private:
    struct TensorLayers {
        using Image = tensor_projection::Image;
        std::vector<std::array<std::unique_ptr<Image>, kLayerLinearNames.size()>> linears;
        std::vector<std::string> replaced;
        tensor_projection::WorkspaceShape scratch;
        std::size_t bytes{}, split_k4{};
    };

    static TensorLayers pack_tensor_layers(const Config& config, const weight::TensorLookup& lookup,
        device_ops::gpu::Stream stream, lowprec::TensorWeight format, lowprec::TensorSchedule schedule) {
        if (format == lowprec::TensorWeight::bf16) return {};
        const auto device = tensor_projection::Device::current();
        TensorLayers packed;
        const bool w6 = format == lowprec::TensorWeight::w6_group32;
        if (w6 && schedule == lowprec::TensorSchedule::incumbent) schedule = lowprec::TensorSchedule::w6_decode;
        lowprec::w6::Pack pack(w6 ? envcfg::text("STRIX_TENSOR_W6_DRAFT_PACK") : nullptr);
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
                auto image = TensorLayers::Image::load(format, device, tensor->payload, n, k, stream, false,
                    schedule, packed_rows);
                image->include_workspace(packed.scratch, lowprec::kTensorProjectionMaxRows);
                if (schedule == lowprec::TensorSchedule::w6_draft_split_k4 && image->splits() == 4U)
                    ++packed.split_k4;
                packed.bytes += image->bytes();
                packed.linears[layer][i] = std::move(image);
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
        return packed;
    }

#if defined(__HIPCC__)
    struct PackedLayers {
        using Image = device_ops::w6::ResidentImage;
        std::vector<std::array<std::unique_ptr<Image>, kLayerLinearNames.size()>> linears;
        std::vector<std::string> replaced;
    };

    static PackedLayers pack_layers(const Config& config, const weight::TensorLookup& lookup,
                                    device_ops::gpu::Stream stream, bool requested) {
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
                packed.replaced.push_back(std::move(name));
            }
        }
        return packed;
    }
#endif

public:
    ResidentWeights(Asset asset, device_ops::gpu::Stream stream, bool layer_w6,
                    lowprec::TensorWeight format = lowprec::TensorWeight::bf16,
                    lowprec::TensorSchedule schedule = lowprec::TensorSchedule::incumbent)
        : config_(std::move(asset.config)), lookup_(std::move(asset.tensors)),
          tensor_(pack_tensor_layers(config_, lookup_, stream, format, schedule)),
          tensor_workspace_(tensor_.scratch),
#if defined(__HIPCC__)
          packed_(pack_layers(config_, lookup_, stream, layer_w6 && tensor_.replaced.empty())),
          plan_(resident_plan(config_, lookup_, 256U, tensor_.replaced.empty() ? packed_.replaced : tensor_.replaced)),
#else
          plan_(resident_plan(config_, lookup_, 256U, tensor_.replaced)),
#endif
          storage_(plan_.bytes()), tensors_(weight::ResidentSlices::bind(plan_, storage_.span())) {
#if defined(__HIPCC__)
        core::HipWeightUploader uploader;
#else
        (void)layer_w6;
        cuda::core::WeightUploader uploader;
#endif
        core::WeightSliceLoader loader(uploader, {});
        loader.load_resident(plan_, storage_.span());
        device_ops::gpu::synchronize(stream);
        if (tensor_bound()) {
            std::fprintf(stderr, "strix-tensor-draft/v1 format %u packed_bytes %zu replaced %zu\n",
                         static_cast<unsigned>(format), tensor_.bytes, tensor_.replaced.size());
            if (schedule == lowprec::TensorSchedule::w6_draft_split_k4)
                std::fprintf(stderr, "strix-tensor-draft-schedule/v1 %s split_k4 %zu/%zu workspace_bytes %zu\n",
                             lowprec::kW6DraftSplitK4Identity.data(), tensor_.split_k4, tensor_.replaced.size(),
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
//   q6p::Tensor prepare_selector_w6();               optional HIP target-owned, unscaled raw head for the selector.
//                                                    A supplied image outlives the drafter and its stream work.
//   unsigned vocab_out();
//   std::span<const std::uint16_t> committed_taps();  BF16 [position][tap_width], device
// Optional graph binding: graph_context_rows() gives the largest width for
// which padding rounded dense inputs preserves the live rows' arithmetic.
// graph_identity() identifies any mutable target bindings captured by head().
template <class Target>
class Resident final : public ChainDrafter {
    using Projection = core::Bf16RowProjection;

public:
    using ProposalStorage = ResidentBlockProposalStorage;
    using ResidentProposals = ResidentBlockProposals;

    Resident(Target target, const std::filesystem::path& dir, profile::Name tier = profile::Name::standard,
             BlockSplitQualification split = {}, unsigned lane_slots = 1U)
        : Resident(std::move(target), open_asset(dir), tier, split, lane_slots) {}

private:
    using Rings = std::vector<std::unique_ptr<device_ops::KvRing>>;

    struct LaneContext {
        Rings rings;
        ResidentTapFrontier frontier;
    };

    Resident(Target target, Asset asset, profile::Name tier, BlockSplitQualification split, unsigned lane_slots)
        : target_(std::move(target)), stream_(target_.stream()), vocab_out_(target_.vocab_out()),
          // Retain the measured anchored path by default. The query-relative path uses the host mask.
          plan_(asset.config, vocab_out_, target_.max_rows(), device_ops::kMaxTopK,
                envcfg::flag("STRIX_DFLASH_ROW_WINDOW", false, EnvFlagMatch::exact)),
          w6_options_(device_ops::w6_options(tier)),
          weights_(std::move(asset), stream_, w6_options_.layers, draft_tensor_format(target_, tier),
                   draft_tensor_schedule(target_, tier)), c_(weights_.config()),
#if defined(__HIPCC__)
          w6_head_(selector_w6()), w6_activations_(w6_scratch_elements()),
#endif
          lane_slots_(std::max(lane_slots, 1U)), batch_lanes_(batch_capacity()),
          early_lane_reply_(serve::cheap_mixed_verify(tier)),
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
#if defined(__HIPCC__)
        if (w6_options_.layers || w6_options_.selector)
            std::fprintf(stderr, "DFlash proposal projections %s selector %s\n",
                weights_.w6_bound() ? lowprec::w6::kProjectionIdentity.data() : "reference",
                w6_head_.base ? lowprec::w6::kSelectorIdentity.data() : "reference");
#endif
    }

public:
    ~Resident() override {
        if (round_drafts_ && (round_drafts_->pending || round_drafts_->foreground)) {
            try { device_ops::gpu::synchronize(stream_); } catch (...) {}
        }
        if (pending_lanes_ != 0U) discard_lane_drafts();
        if (!graph_trace_) return;
        std::fprintf(stderr, "dflash solo readback pinned_replies=%llu pageable_replies=%llu\n",
                     static_cast<unsigned long long>(pinned_replies_),
                     static_cast<unsigned long long>(passes_ - pinned_replies_));
        std::fprintf(stderr, "dflash graph captures=%u launches=%llu lane_captures=%u lane_launches=%llu "
                             "staged_lane_captures=%u staged_lane_launches=%llu passes=%llu digest=%016llx\n",
                     graphs_.instantiations(), static_cast<unsigned long long>(graphs_.submissions().launches),
                     lane_graphs_.instantiations(), static_cast<unsigned long long>(lane_graphs_.submissions().launches),
                     staged_lane_graphs_.instantiations(), static_cast<unsigned long long>(staged_lane_graphs_.runs()),
                     static_cast<unsigned long long>(passes_), static_cast<unsigned long long>(proposal_digest_));
    }

    [[nodiscard]] const Config& config() const noexcept { return c_; }
    [[nodiscard]] unsigned max_drafts() const noexcept { return plan_.max_drafts(); }
    [[nodiscard]] unsigned projected_tap_frontier() const noexcept { return projected_; }
    [[nodiscard]] unsigned batch_lanes() const noexcept { return batch_lanes_; }
    [[nodiscard]] bool batches_lane_drafts() const noexcept { return batched_proposals_; }
    [[nodiscard]] std::uint64_t lane_context_bytes() const noexcept {
        return std::uint64_t{c_.layers} * plan_.ring_slots() * plan_.kv_width * 2U * sizeof(std::uint16_t);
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
        explicit RoundDrafts(unsigned capacity)
            : seeds(capacity), next(capacity), input(capacity), host(capacity), offer_index(capacity, kMissing) {
            ready.reserve();
        }

        static constexpr auto kMissing = std::numeric_limits<std::uint32_t>::max();
        serve::SpeculativeRoundHostBuffer<RoundDraftSeed> seeds;
        device_ops::gpu::Buffer<RoundDraftNext> next;
        device_ops::gpu::Buffer<device_ops::LaneInput> input;
        resident_block_detail::PinnedRows<RoundDraftNext> host;
        std::optional<serve::SpeculativeRoundHostBuffer<RoundDraftTake>> takes;
        ResidentBlockReplies replies;
        serve::SpeculativeReplyFence ready;
        std::vector<LaneRequest> lanes;
        std::vector<std::uint32_t> offer_index;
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
            if (!round_drafts_) round_drafts_.emplace(lane_slots_);
            if (!round_drafts_->takes) round_drafts_->takes.emplace(lane_slots_);
        } catch (const std::runtime_error&) {
            resident_inputs_declined_ = true;
            return false;
        }
        auto& round = *round_drafts_;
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
                round.lanes.size(), !round.foreground};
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
            indices[window.slot] = RoundDrafts::kMissing;
        }
    }

    [[nodiscard]] std::uint64_t prepare_round_lookahead(
        std::span<const ::strix::session::SlotRows> windows, std::span<const std::uint32_t> ids, unsigned tap_limit,
        bool resident) {
        if (!round_lookahead_ || !supports_captured_context() || windows.size() < 2U ||
            last_round_lanes_.empty() || last_round_lanes_.size() > windows.size() || tap_limit < c_.block || tap_limit > UINT32_MAX - c_.block)
            return 0U;

        if (!round_drafts_) round_drafts_.emplace(lane_slots_);
        auto& round = *round_drafts_;
        if (round.pending) return 0U;
        const bool foreground = resident && round.foreground;

        unsigned row = 0U;
        std::size_t next = 0U;
        auto seeds = round.seeds.host();
        for (unsigned i = 0U; i < windows.size(); ++i) {
            const auto& window = windows[i];
            if (next < last_round_lanes_.size() && window.slot == last_round_lanes_[next].slot) {
                const auto& lane = last_round_lanes_[next];
                if (lane.sampler || window.rows > c_.block || row >= ids.size() || ids[row] != lane.anchor ||
                    lane.position > tap_limit || target_.lane_sequence(lane.slot) != lane.sequence ||
                    (!foreground && lane_contexts_[lane.slot].frontier.position(lane.sequence) != lane.position))
                    return 0U;
                seeds[next++] = {{lane.taps.data(), lane.position, 0U, lane.position, lane.anchor},
                    {lane.sequence, lane.position, lane.anchor, lane.count, false}, tap_limit, row, window.rows, i};
            }
            row += window.rows;
        }
        if (row != ids.size() || next != last_round_lanes_.size()) return 0U;
        round.replies.start_device(next, max_drafts(), lane_slots_);
        if (!resident) round.replies.reserve_pinned();
        if (foreground) enqueue_foreground_round(round, last_round_lanes_);
        round.lanes.assign(last_round_lanes_.begin(), last_round_lanes_.end());
        std::ranges::fill(round.offer_index, RoundDrafts::kMissing);
        for (std::uint32_t i = 0; i < round.lanes.size(); ++i) round.offer_index[round.lanes[i].slot] = i;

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
        device_ops::transform(round.lanes.size(), serve::AdvanceRoundDrafts{
            round.seeds.device(), prefix.device_keeps(), batch->stops, batch->stop_offsets,
            greedy.device_picks(), round.next.data(), vocab_out_, resident ? prefix.device_usable() : nullptr},
            stream_, "advance DFlash round frontiers");
    }

    // Class scope, not function-local: nvcc rejects a type local to a host function as a __global__ template argument.
    struct PrepareRoundInput {
        const RoundDraftNext* next;
        device_ops::LaneInput* input;
        __device__ void operator()(std::size_t i) const {
            const auto& lane = next[i];
            input[i] = {lane.context.anchor, lane.context.frontier, lane.frontier.depth};
        }
    };
    struct SeedRoundForeground {
        const RoundDraftTake* takes;
        RoundDraftNext* next;
        device_ops::LaneInput* inputs;
        __device__ void operator()(std::size_t slot) const {
            const auto& take = takes[slot];
            const auto& offer = take.expected;
            if (offer.depth == 0U) return;
            next[take.index] = {{}, offer};
            inputs[take.index] = {offer.anchor, offer.position, offer.depth};
        }
    };

    void enqueue_round_drafts(bool capturing, bool resident) {
        auto& round = *round_drafts_;
        device_ops::transform(round.lanes.size(), PrepareRoundInput{round.next.data(), round.input.data()},
                              stream_, "prepare resident round proposals");
        for_each_block_batch(std::span<const LaneRequest>(round.lanes), batch_lanes_, [&](auto lanes, std::size_t first) {
            device_ops::gpu::clear(failure_.data(), sizeof(unsigned), stream_);
            project_round_context(lanes, round.next.data() + first);
            const auto depth = std::ranges::max(lanes, {}, &LaneRequest::count).count;
            forward_lane_blocks(lanes, depth, nullptr, false, round.input.data() + first, false, true);
            round.replies.enqueue(first, lanes.size(), depth, picks_.data(), confidence_.data(), failure_.data(), stream_);
        });
        if (!resident) enqueue_round_readback(round, capturing);
    }

    void round_drafts_submitted(bool resident) noexcept {
        round_drafts_->pending = true;
        round_drafts_->host_reply_enqueued = !resident;
    }

    bool reuse_round_drafts(std::span<const LaneRequest> lanes, std::span<LaneOffer> offers) {
        if (!round_drafts_ || !round_drafts_->pending) return false;
        auto& round = *round_drafts_;
        round.pending = false;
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
            lane_contexts_.resize(lane_slots_);
            lane_replies_.start_device(lanes.size(), max_drafts(), lane_slots_);
            if (readback) lane_replies_.reserve_pinned();
            if (!lane_input_host_) lane_input_host_.emplace(lane_slots_);
            if (!lane_input_device_) lane_input_device_.emplace(lane_slots_);
            const auto input = lane_input_host_->span().first(lanes.size());
            for (std::size_t i = 0; i < lanes.size(); ++i) {
                const auto& lane = lanes[i];
                input[i] = {lane.anchor, lane.position, lane.count};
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
            if (trace_lane_drafts_) lane_submit_ms_ = draft_trace_ms(draft_trace_stamp() - start);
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
                    "submit_ms=%.3f reply_wait_ms=%.3f\n",
                    pending_lanes_, (pending_lanes_ + batch_lanes_ - 1U) / batch_lanes_,
                    pending_lanes_ * c_.block, unsigned{early}, lane_submit_ms_,
                    draft_trace_ms(draft_trace_stamp() - start));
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
        forward_block(input.anchor, input.frontier, count);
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
        forward_block(0U, 0U, count, device_input);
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
            enqueue_greedy_path(count);
        }
        return {picks_.data(), failure_.data(), storage.batch};
    }

public:
    void start(std::uint32_t anchor, std::uint32_t position) {
        if (target_.committed_taps().size() != std::size_t{position} * c_.tap_width())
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
            forward_block(anchor, position, 1U);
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
    void accept(std::span<const std::uint32_t> emitted) override { controller_.accept(emitted); }
    [[nodiscard]] bool defer_draft() noexcept override { return controller_.defer_draft(); }
    void price_verify(const Arbiter& arbiter, std::uint64_t context, double draft_ms) override {
        controller_.price_verify(arbiter, context, draft_ms);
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
            device_ops::transform(lane_slots_, SeedRoundForeground{round.takes->device(), round.next.data(), round.input.data()},
                                  stream_, "seed resident draft proposals");
            for_each_block_batch(lanes, batch_lanes_, [&](auto batch, std::size_t first) {
                draft_lane_pass(batch, first, false, round.input.data() + first, false, &round.replies);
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
            lane_replies_.abandon_pinned();
            failed_ = true;
        }
        lane_graphs_.invalidate();
        staged_lane_graphs_.clear();
        lane_contexts_.clear();
        pending_lanes_ = 0U;
    }

    [[nodiscard]] unsigned batch_capacity() const noexcept {
        auto rows = target_.max_rows();
#if defined(__HIPCC__)
        if (weights_.w6_bound() || w6_head_.base) rows = std::min(rows, lowprec::w6::kMaxRows);
#endif
        return block_batch_capacity(lane_slots_, rows, c_.block);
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
            rings.push_back(std::make_unique<device_ops::KvRing>(plan_.ring_slots(), plan_.kv_width));
        return rings;
    }

    [[nodiscard]] static std::size_t split_workspace_size(const Config& c, BlockSplitQualification split) {
        namespace dense = attn_core::dense;
        if (!split.admits() || !envcfg::flag("STRIX_DFLASH_SPLIT_KV", true, EnvFlagMatch::exact)) return 0U;
        const auto capacity = dense::block_key_split_capacity(c.block, c.window);
        return dense::workspace_floats(c.block, c.heads, c.head_dim, capacity);
    }

#if defined(__HIPCC__)
    [[nodiscard]] q6p::Tensor selector_w6() {
        if constexpr (requires(Target& target) { { target.prepare_selector_w6() } -> std::same_as<q6p::Tensor>; }) {
            if (w6_options_.selector && lowprec::w6::rows_admitted(max_drafts()) &&
                lowprec::w6::selector_admitted(c_.selector_rank, c_.softcap, c_.softcap_after_correction) &&
                vocab_out_ <= c_.vocab && lowprec::w6::storage_bytes(vocab_out_, c_.hidden) != 0U && device_ops::w6::available())
                return lowprec::w6::output_prefix(target_.prepare_selector_w6(), vocab_out_, c_.hidden);
        }
        return {};
    }

    [[nodiscard]] std::size_t w6_scratch_elements() const {
        if (weights_.w6_bound())
            return std::size_t{lowprec::w6::kMaxRows} * std::max({c_.hidden, plan_.query_width, c_.intermediate});
        return w6_head_.base ? std::size_t{lowprec::w6::kMaxRows} * c_.hidden : 0U;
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
        if (weights_.tensor_bound()) {
            weights_.tensor_project(layer, width, input, rows, projections, stream_);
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
            device_ops::check(device_ops::w6::project(input, rows, width, packed, w6_activations_.span(), stream_),
                              "project packed DFlash rows");
            return;
        }
#endif
        std::array<Projection, Count> bf16{};
        for (std::size_t i = 0; i < Count; ++i) {
            const auto& p = projections[i];
            bf16[i] = {weights_.get(layer_linear_name(layer, p.role)), p.outputs, p.output, true};
        }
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
        const std::array fc{Projection{weights_.get("fc.weight"), c_.hidden, fused_.data(), true}};
        dense(wide_.data(), tw, rows, fc);
        device_ops::rms(fused_.data(), weights_.get("hidden_norm.weight"), fused_.data(), rows, c_.hidden, c_.eps, stream_);
        for (unsigned l = 0; l < c_.layers; ++l) {
            const std::array kv{LayerProjection{LayerLinear::k, plan_.kv_width, ck_.data()},
                                LayerProjection{LayerLinear::v, plan_.kv_width, cv_.data()}};
            layer_dense(fused_.data(), c_.hidden, rows, l, kv);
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
                device_ops::transform(elements / 2U, device_ops::RotateTapBlock{rotary, block}, stream_,
                                      "rotate DFlash tap batch");
                device_ops::transform(elements, device_ops::StoreTapBlock{ck_.data(), cv_.data(), block,
                    plan_.kv_width, plan_.ring_slots(),
#if defined(__HIPCC__)
                    failure_.data()
#else
                    nullptr
#endif
                    }, stream_, "store DFlash tap batch");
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
            device_ops::transform<true>(std::size_t{rows} * tw, core::row_transforms::WidenRepeatedBf16Row{
                taps.data() + std::size_t{first} * tw, wide_.data(), rows * tw}, stream_, "widen DFlash taps");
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
        const device_ops::GroupedConv<std::uint16_t, true> operation{rows, kernel, delta_.data(), t_.data(),
            c_.hidden, c_.conv_taps, c_.conv_group, side};
        if (batch_pointwise_ && blocks > 1U) {
            device_ops::transform(blocks * elements, device_ops::GroupedConvBlocks{operation, c_.block, plan_.delta_width},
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
    struct LaneGraphKey {
        unsigned blocks;
        unsigned depth;
        std::uint64_t target;
        std::uint64_t weights = 0U;
        std::uint64_t launch = 0U;
        bool sampled = false;
        serve::ResidentDraftProjectionBinding projection{};
        std::array<unsigned, exec::kCohortTableMaxRows> slots{};
        bool operator==(const LaneGraphKey&) const = default;
    };

    void run_layer(unsigned l, unsigned anchor, const std::uint32_t* device_anchor,
                   std::span<const LaneRequest> lanes = {}, const device_ops::LaneGraphInput* device_lanes = nullptr,
                   const device_ops::LaneInput* inputs = nullptr, bool resident_positions = false) {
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
                attention_lanes_, q_.data(), k_.data(), v_.data(), att_.data(), zero_.data(), failure_.data(), stream_, positions);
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
                                   stream_, device_position, split_workspace_.span());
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
        device_ops::transform(std::size_t{R} * c_.intermediate, ops::glu::Bf16SwiGluProduct{gate_.data(), up_.data()}, stream_, "DFlash SwiGLU");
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
    void top_k(unsigned k) {
        using namespace device_ops;
        const auto K = plan_.top_k;
        const TopChunks chunks{logits_.data(), vocab_out_, K, top_values_.data(), top_ids_.data(), failure_.data()};
#if !defined(__HIPCC__)
        if (radix_top16_ && cuda::core::dflash_top16::admits(k, chunks))
            device::native::check(cuda::core::dflash_top16::enqueue(k, chunks, stream_), "DFlash radix top-16 chunks");
        else
#endif
            transform<true>(std::size_t{k} * kTopChunks, chunks, stream_, "DFlash top-k chunks");
        // 1024 lists -> 64 -> 4 -> 1 per row.
        transform<true>(std::size_t{k} * 64U, MergeTop{top_values_.data(), top_ids_.data(), kTopChunks, 16U, K, mid_values_.data(),
                  mid_ids_.data()}, stream_, "DFlash top-k merge");
        transform<true>(std::size_t{k} * 4U, MergeTop{mid_values_.data(), mid_ids_.data(), 64U, 16U, K, top_values_.data(),
                  top_ids_.data()}, stream_, "DFlash top-k merge");
        transform<true>(k, MergeTop{top_values_.data(), top_ids_.data(), 4U, 4U, K, unary_.data(), cand_.data()}, stream_,
                  "DFlash top-k merge");
    }

    [[nodiscard]] auto validated_taps(std::uint64_t position) const {
        const auto taps = target_.committed_taps();
        const auto tw = c_.tap_width();
        if (position == 0U || position > UINT32_MAX || taps.size() % tw != 0U || position != taps.size() / tw)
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

    template <class Input = exec::ResidentDraftVerifyInput>
    void forward_block(std::uint32_t token, std::uint32_t anchor, unsigned k, const Input* device_input = nullptr) {
        const auto R = c_.block;
        const auto elements = std::size_t{R} * c_.hidden;
        const device_ops::EmbedBlock embedding{target_.embed_table(), token, c_.mask_token, c_.hidden, x_.data()};
        if (device_input)
            device_ops::transform(elements, device_ops::AtResidentAnchor{embedding, device_input}, stream_, "DFlash block embedding");
        else
            device_ops::transform(elements, embedding, stream_, "DFlash block embedding");
        if (const auto* gain = target_.embed_norm())
            device_ops::rms(x_.data(), gain, x_.data(), R, c_.hidden, target_.embed_eps(), stream_);
        for (unsigned l = 0; l < c_.layers; ++l) run_layer(l, anchor, device_input ? &device_input->frontier : nullptr);
        device_ops::rms(x_.data(), weights_.get("norm.weight"), n_.data(), R, c_.hidden, c_.eps, stream_);
        // Proposal j reads block row j + 1.
        score_block_rows(n_.data() + c_.hidden, k);
        score_edges(0U, k, token, device_input);
    }

    void score_block_rows(const float* rows, unsigned k) {
#if defined(__HIPCC__)
        if (w6_head_.base) {
            const std::array head{device_ops::w6::Projection{w6_head_, logits_.data(), true}};
            device_ops::check(device_ops::w6::project(rows, k, c_.hidden, head, w6_activations_.span(), stream_),
                              "project packed DFlash selector logits");
        } else
#endif
        {
            target_.head(rows, k, logits_.data());
        }
        top_k(k);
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
    void score_edges(unsigned first, unsigned k, std::uint32_t token, const Input* device_input = nullptr) {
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
            const device_ops::EmbedBlock embed{target_.embed_table(), 0U, c_.mask_token, c_.hidden, x_.data()};
            device_ops::transform(blocks * hidden_elements, device_ops::EmbedBlocks{embed, inputs, c_.block},
                                  stream_, "DFlash batch embedding");
        } else {
            for (unsigned lane = 0U; lane < blocks; ++lane) {
                const device_ops::EmbedBlock embedding{target_.embed_table(), lanes[lane].anchor, c_.mask_token,
                                                        c_.hidden, x_.data() + lane * hidden_elements};
                if (device_lanes)
                    device_ops::transform(hidden_elements, device_ops::AtResidentAnchor{embedding, device_lanes + lane},
                                          stream_, "DFlash lane embedding");
                else
                    device_ops::transform(hidden_elements, embedding, stream_, "DFlash lane embedding");
            }
        }
        if (const auto* gain = target_.embed_norm())
            device_ops::rms(x_.data(), gain, x_.data(), rows, c_.hidden, target_.embed_eps(), stream_);
    }

    // embedded: the lane embedding already ran (beside the context projection on the side stream).
    void forward_lane_blocks(std::span<const LaneRequest> lanes, unsigned depth,
                             const device_ops::LaneGraphInput* device_lanes = nullptr, bool embedded = false,
                             const device_ops::LaneInput* inputs = nullptr, bool sampled = false,
                             bool resident_positions = false) {
        const auto blocks = static_cast<unsigned>(lanes.size());
        const auto rows = blocks * c_.block;
        const auto hidden_elements = std::size_t{c_.block} * c_.hidden;
        if (!embedded) embed_lane_blocks(lanes, device_lanes, inputs);
        // One rotary launch covers every block of a batched pass (each lane at its own position).
        const auto* rotary_inputs = blocks > 1U || resident_positions ? inputs : nullptr;
        for (unsigned l = 0U; l < c_.layers; ++l)
            run_layer(l, 0U, nullptr, lanes, device_lanes, rotary_inputs, resident_positions);
        device_ops::rms(x_.data(), weights_.get("norm.weight"), n_.data(), rows, c_.hidden, c_.eps, stream_);

        const auto head_elements = std::size_t{depth} * c_.hidden;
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
                score_edges(first, depth, lanes[lane].anchor, device_lanes ? device_lanes + lane : nullptr);
                enqueue_greedy_path(depth, first);
            }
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
            LaneGraphKey key{static_cast<unsigned>(lanes.size()), depth, target_.graph_identity()};
            for (std::size_t lane = 0U; lane < lanes.size(); ++lane) {
                key.slots[lane] = lanes[lane].slot;
                input.rows[lane] = {lanes[lane].position, lanes[lane].anchor};
            }
            const exec::GraphRouteScope route(exec::GraphRoute::draft_lanes);
            return lane_graphs_.try_launch(stream_, key, input, key.blocks * c_.block, [&](const LaneGraphInputs* device) {
                forward_lane_blocks(lanes, depth, device->rows);
            });
        }
        return false;
    }

    [[nodiscard]] bool staged_lane_graph_eligible(std::size_t lanes) const {
        if constexpr (requires(const Target& target) { target.graph_identity(); target.draft_projection_binding(); }) {
            // This is the same batched, unsplit attention route as the eager
            // path, with each position supplied by its staged input.
            return staged_graph_enabled_ && graph_enabled_ && !staged_graph_allocation_failed_ &&
                lanes > 1U && lanes <= exec::kCohortTableMaxRows / c_.block && split_workspace_.span().empty();
        }
        return false;
    }

    bool try_staged_lane_graph(std::span<const LaneRequest> lanes, unsigned depth,
                               const device_ops::LaneInput* inputs, bool sampled) {
        if constexpr (requires(const Target& target) { target.graph_identity(); target.draft_projection_binding(); }) {
            if (!staged_graph_input_) {
                try {
                    staged_graph_input_.emplace(batch_lanes_);
                } catch (const std::runtime_error&) {
                    staged_graph_allocation_failed_ = true;
                    return false;
                }
            }
            LaneGraphKey key{static_cast<unsigned>(lanes.size()), depth, target_.graph_identity()};
#if !defined(__HIPCC__)
            key.weights = row_weight_graph_identity();
#endif
            key.launch = serve::launch_epoch();
            key.sampled = sampled;
            key.projection = target_.draft_projection_binding();
            for (std::size_t lane = 0U; lane < lanes.size(); ++lane) key.slots[lane] = lanes[lane].slot;
            auto* programs = staged_lane_graphs_.programs(key);
            if (!programs) return false;
            const auto* staged = staged_graph_input_->data();
            const exec::GraphRouteScope route(exec::GraphRoute::draft_staged_lanes);
            return staged_lane_graphs_.try_launch(*programs, 0U, stream_, [&] {
                forward_lane_blocks(lanes, depth, nullptr, false, staged, sampled, true);
            }, [&] {
                device_ops::gpu::copy(staged_graph_input_->data(), inputs, lanes.size() * sizeof(*inputs),
                                      device_ops::gpu::device_to_device, stream_);
                return true;
            });
        }
        return false;
    }

    // inputs points at the batched proposal image for the pass.
    void draft_lane_pass(std::span<const LaneRequest> lanes, std::size_t first_lane, bool can_reuse_staging,
                         const device_ops::LaneInput* inputs = nullptr, bool sampled = false,
                         ResidentBlockReplies* replies = nullptr) {
        device_ops::gpu::clear(failure_.data(), sizeof(unsigned), stream_);
#if !defined(__HIPCC__)
        projection_binding_frozen_ = true;
#endif
        const bool context_pending = stage_lane_context(lanes);
        const auto depth = std::ranges::max(lanes, {}, &LaneRequest::count).count;
        const bool graphed = inputs ? staged_lane_graph_eligible(lanes.size())
                                    : can_reuse_staging && lane_graph_eligible(lanes.size());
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
            forward_lane_blocks(lanes, depth, nullptr, true, inputs, sampled);
        } else {
            project_lane_context(lanes, inputs != nullptr);
            const bool ran = graphed && (inputs ? try_staged_lane_graph(lanes, depth, inputs, sampled)
                                                : try_lane_graph(lanes, depth));
            if (!ran) forward_lane_blocks(lanes, depth, nullptr, false, inputs, sampled);
        }
        (replies ? *replies : lane_replies_).enqueue(first_lane, static_cast<unsigned>(lanes.size()), depth,
            picks_.data(), confidence_.data(), failure_.data(), stream_);
    }

    [[nodiscard]] const float* path_scores() const {
        return c_.selector_rank == 0U && serve::resident_tail_overlap_enabled() ? unary_.data() : edges_.data();
    }

    void project_round_context(std::span<const LaneRequest> lanes, const RoundDraftNext* next) {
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
                    for_each_block_batch(part, device_ops::StoreRoundContext::capacity, [&](auto slice, std::size_t begin) {
                        const auto offset = begin * block * plan_.kv_width;
                        device_ops::StoreRoundContext operation{{}, next + first + begin,
                            {ck_.data() + offset, device_ops::kHeadDim, c_.kv_heads, 0U, c_.rope_theta},
                            cv_.data() + offset, block, plan_.ring_slots(), failure_.data()};
                        for (std::size_t lane = 0; lane < slice.size(); ++lane) {
                            const auto& ring = *lane_contexts_[slice[lane].slot].rings[layer];
                            operation.rings[lane] = {ring.keys.data(), ring.values.data()};
                        }
                        device_ops::transform(slice.size() * block * plan_.kv_width / 2U, operation,
                                              stream_, "rotate and store DFlash round context batch");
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
                    auto& ring = *lane_contexts_[part[i].slot].rings[layer];
                    ring.store_indirect(keys, cv_.data() + offset, block, &input.tap_begin, &input.tap_rows,
                                             failure_.data(), stream_);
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
        if (sampled) {
            device_ops::transform(blocks, device_ops::BatchPaths<true>{edges_.data(), cand_.data(), lanes, depth,
                K, vocab_out_, picks_.data(), confidence_.data(), failure_.data()}, stream_, "DFlash batch sample paths");
        } else {
            device_ops::transform(blocks, device_ops::BatchPaths<false>{path_scores(), cand_.data(), lanes, depth,
                K, vocab_out_, picks_.data(), confidence_.data(), failure_.data()}, stream_, "DFlash batch greedy paths");
        }
    }

    void enqueue_greedy_path(unsigned count, unsigned first = 0U) {
        const auto K = plan_.top_k;
        const auto offset = std::size_t{first} * K;
        device_ops::transform<true>(1U, device_ops::GreedyPath{path_scores() + offset * K, cand_.data() + offset,
            count, K, picks_.data() + first, confidence_.data() + first}, stream_, "DFlash selector path");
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
        device_ops::transform<true>(std::size_t{rows} * c_.tap_width(),
            device_ops::WidenGraphTaps{input, wide_.data(), c_.tap_width(), failure_.data()},
            stream_, "widen captured DFlash taps");
        project_context_chunk(0U, rows, input);
    }

    // The synchronous greedy adapter owns staging until completion. A
    // width-specific weight image also keys the actual context tail width.
    bool try_graph(unsigned token, unsigned anchor, unsigned proposals) {
        if constexpr (requires(const Target& target) { target.graph_context_rows(); target.graph_identity(); }) {
            if (!graph_enabled_ || proposals >= exec::kResidentDraftVerifyRows) return false;
            bool exact_width = false;
            std::uint64_t row_weights = 0U;
#if !defined(__HIPCC__)
            exact_width = row_weight_graph_enabled_ && !row_weights_.empty() &&
                c_.block <= target_.graph_context_rows() && c_.block <= context_chunk();
            if (exact_width) row_weights = row_weight_graph_identity();
#endif
            if (!exact_width && !supports_captured_context()) return false;
            const auto metadata = stage_context(anchor, token, true, exact_width);
            const auto key = solo_context_graph_key(proposals, metadata.tap_rows, c_.block, target_.graph_identity(),
                                                    row_weights, exact_width ? serve::launch_epoch() : 0U);
            const exec::GraphRouteScope route(exec::GraphRoute::draft);
            const bool launched = graphs_.try_launch(stream_, key, metadata, proposals,
                                                     [&](const exec::DraftGraphInput* input) {
                if (key.shape.context_rows != 0U) project_captured_context(input, key.shape.context_rows);
                forward_block(0U, 0U, proposals, input);
                enqueue_greedy_path(proposals);
            });
            if (launched) {
                publish_captured_context(metadata);
            } else {
                if (metadata.clear_failure) device_ops::gpu::clear(failure_.data(), sizeof(unsigned), stream_);
                refresh(validated_taps(anchor), {metadata.tap_begin, anchor});
                forward_block(token, anchor, proposals);
                enqueue_greedy_path(proposals);
            }
            return true;
        }
        return false;
    }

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
        if (!try_graph(anchor.token, anchor.position, k)) {
            prepare_context(anchor.position);
            forward_block(anchor.token, anchor.position, k);
            enqueue_greedy_path(k);
        }

        // Proposal j is read from row j + 1. Confidence is the selector's per-pick softmax.
        const auto scores = confidence.subspan(1U, k);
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
    const lowprec::w6::Options w6_options_;
    ResidentWeights weights_;
    const Config& c_;
#if defined(__HIPCC__)
    const q6p::Tensor w6_head_;
    device_ops::gpu::Buffer<std::uint16_t> w6_activations_;
#endif
    const unsigned lane_slots_;
    const unsigned batch_lanes_;
    const bool early_lane_reply_;
    const bool trace_lane_drafts_ = envcfg::flag("STRIX_SERVE_STEP_TRACE", false);
    double lane_submit_ms_ = 0.0;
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
    std::vector<LaneContext> lane_contexts_;
    std::vector<LaneRequest> last_round_lanes_;
    std::optional<RoundDrafts> round_drafts_;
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
    device_ops::gpu::Buffer<float> wide_, fused_, ck_, cv_, logits_, top_values_;
    device_ops::gpu::Buffer<std::uint32_t> top_ids_;
    device_ops::gpu::Buffer<float> mid_values_;
    device_ops::gpu::Buffer<std::uint32_t> mid_ids_;
    device_ops::gpu::Buffer<float> unary_;
    device_ops::gpu::Buffer<std::uint32_t> cand_;
    device_ops::gpu::Buffer<float> hsel_, edges_;
    device_ops::gpu::Buffer<std::uint32_t> picks_;
    device_ops::gpu::Buffer<float> confidence_;
    serve::DescriptorForwardGraphs<exec::DraftGraphInput, SoloContextGraphKey,
                                   exec::kResidentDraftVerifyRows> graphs_;
    serve::DescriptorForwardGraphs<LaneGraphInputs, LaneGraphKey, exec::kWidthGraphCacheEntries> lane_graphs_;
    std::optional<device_ops::gpu::Buffer<device_ops::LaneInput>> staged_graph_input_;
    serve::ForwardGraphs<LaneGraphKey, exec::kWidthGraphCacheEntries> staged_lane_graphs_;
    bool staged_graph_allocation_failed_ = false;
    const bool graph_trace_ = envcfg::flag("STRIX_DFLASH_GRAPH_TRACE", false, EnvFlagMatch::exact);
    std::uint64_t proposal_digest_ = speculation_rng_detail::offset;
    std::uint64_t passes_ = 0U;
    std::uint64_t pinned_replies_ = 0U;
    const bool graph_enabled_ = serve::resolve_forward_graph_opt_in("STRIX_DFLASH_GRAPH");
    unsigned projected_ = 0U;
    unsigned completed_failure_ = 0U;
    bool failed_ = false;
};

}  // namespace strix::spec::dflash
