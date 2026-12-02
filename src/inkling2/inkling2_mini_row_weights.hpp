#pragma once

#include "core/lowprec_resident_projection.hpp"
#include "strix/env_flags.hpp"
#include "inkling2_mini_attention_prepare.hpp"
#include "inkling2_mini_checkpoint.hpp"
#include "inkling2_mini_resident_weights.hpp"
#include "inkling2_mini_weight_options.hpp"

#include <array>
#include <iostream>

namespace strix::inkling2 {

namespace tensor_projection = lowprec::resident_projection;

// The model's qkvr is stored as six separate tensors. Both logical visits
// share each physical layer's image.
[[nodiscard]] inline lowprec::TensorWeight mini_projection_format(MiniTensorWeights formats,
    MiniAttentionProjection role) {
    using Role = MiniAttentionProjection;
    if (role == Role::query || role == Role::key || role == Role::value || role == Role::relative ||
        role == Role::sink || role == Role::output_gate) return formats.qkvr;
    return role == Role::output ? formats.wo : lowprec::TensorWeight::bf16;
}

[[nodiscard]] inline std::vector<std::string> mini_replaced_tensor_weights(MiniTensorWeights formats) {
    std::vector<std::string> names;
    if (formats.head != lowprec::TensorWeight::bf16) names.emplace_back("unembed.weight");
    if (!formats.attention()) return names;
    for (unsigned layer = 0U; layer < kPhysicalLayers; ++layer) {
        const auto prefix = "layers." + std::to_string(layer) + ".";
        for (unsigned i = 0U; i < attn_core::ResidentPreparedGqaWeights::role_count; ++i) {
            const auto role = static_cast<MiniAttentionProjection>(i);
            if (mini_projection_format(formats, role) != lowprec::TensorWeight::bf16)
                names.push_back(prefix + std::string(mini_attention_projection_spec(role).tensor_suffix));
        }
    }
    return names;
}

class MiniTargetTensorWeights {
    using Image = tensor_projection::Image;

public:
    using Layer = std::array<std::unique_ptr<Image>, attn_core::ResidentPreparedGqaWeights::role_count>;

    MiniTargetTensorWeights(const std::string& checkpoint, MiniTensorWeights formats,
        unsigned max_rows, unsigned head_rows, tensor_projection::gpu::Stream stream) {
        MiniTextWeights source;
        if (const auto status = source.open(checkpoint); !status) throw std::runtime_error(status.detail);
        const auto device = tensor_projection::Device::current();
        tensor_projection::WorkspaceShape scratch;
        lowprec::w6::Pack w6_pack(formats.w6_head || formats.w6_attention
            ? envcfg::text("STRIX_TENSOR_W6_TARGET_PACK") : nullptr);
        std::size_t packed_bytes = 0U, source_bytes = 0U;
        const auto load = [&](std::string_view name, lowprec::TensorWeight format, unsigned n, unsigned k,
                              unsigned projection_rows, lowprec::TensorSchedule schedule, bool activation8) {
            const auto full_name = std::string(kMiniTextTensorPrefix) + std::string(name);
            const auto* tensor = source.find(full_name);
            if (!tensor || tensor->wire_dtype != "BF16" || tensor->shape.rank != 2U ||
                tensor->shape.dims[1] != k || tensor->shape.dims[0] < n)
                throw std::invalid_argument("invalid BF16 source for tensor format " + std::string(name));
            weight::Slice rows;
            if (const auto status = weight::subslice(tensor->payload, {0U, std::uint64_t{n} * k * sizeof(std::uint16_t)},
                                                     rows); !status)
                throw std::runtime_error(status.detail);
            const auto packed = format == lowprec::TensorWeight::w6_group32
                ? w6_pack.find(full_name, *tensor, n, k) : std::nullopt;
            auto image = Image::load(format, device, rows, n, k, stream, activation8, schedule, packed,
                                     formats.attention_candidate);
            image->include_workspace(scratch, projection_rows);
            packed_bytes += image->bytes();
            source_bytes += tensor->payload.range.bytes;
            return image;
        };
        using enum lowprec::TensorSchedule;
        if (formats.head != lowprec::TensorWeight::bf16)
            head = load("unembed.weight", formats.head, kOutputVocabulary, kHiddenWidth, head_rows,
                        formats.w6_head ? w6_decode : incumbent, formats.head_activation8());
        bool native_fp8_attention = false;
        if (formats.attention()) {
            for (unsigned layer = 0U; layer < kPhysicalLayers; ++layer) {
                const auto prefix = "layers." + std::to_string(layer) + ".";
                auto& bindings = layers[layer];
                for (std::size_t i = 0U; i < bindings.size(); ++i) {
                    const auto role = static_cast<MiniAttentionProjection>(i);
                    const auto format = mini_projection_format(formats, role);
                    if (format == lowprec::TensorWeight::bf16) continue;
                    const auto spec = mini_attention_projection_spec(role);
                    const auto schedule = formats.w6_tiled_attention ? w6_tiled_attention :
                        formats.w6_attention && role == MiniAttentionProjection::output ? w6_attention_output : attention;
                    bindings[i] = load(prefix + std::string(spec.tensor_suffix), format,
                                       spec.output_width, spec.input_width, max_rows, schedule, formats.activation8);
                    native_fp8_attention |= bindings[i]->activation(1U) == lowprec::TensorActivation::e4m3_row;
                }
#if defined(__HIPCC__)
                using Role = MiniAttentionProjection;
                const auto image = [&](Role role) { return bindings[static_cast<std::size_t>(role)].get(); };
                const std::array<const Image*, 6> qkvr{image(Role::query), image(Role::relative), image(Role::sink),
                    image(Role::output_gate), image(Role::key), image(Role::value)};
                Image::include_group_workspace(scratch, max_rows, qkvr);
#endif
            }
        }
        workspace = std::make_unique<tensor_projection::Workspace>(scratch);
        std::cerr << "strix-tensor-formats/v1 head " << tensor_projection::storage_id(formats.head).name
                  << " qkvr " << tensor_projection::storage_id(formats.qkvr).name
                  << " wo " << tensor_projection::storage_id(formats.wo).name << " packed_bytes " << packed_bytes
                  << " source_bytes " << source_bytes
                  << " workspace_bytes " << scratch.bytes()
                  << " activation " << (formats.activation8 ? lowprec::kTensorW8A8Identity : "bf16")
                  << " head_activation " << (head && head->activation(lowprec::kTensorW8A16MaxRows + 1U) !=
                      lowprec::TensorActivation::bf16 ? lowprec::kTensorW8A8Identity : "bf16")
                  << " attention_schedule " << (formats.w6_tiled_attention ? lowprec::kW6TiledAttentionIdentity :
                      formats.attention_candidate ? lowprec::kTensorAttentionIdentity : "incumbent")
                  << " attention_single_activation " << (native_fp8_attention ? "e4m3" : "bf16")
                  << '\n';
    }

    [[nodiscard]] static const Image* find(const Layer& layer, const weight::ResidentMatrixView& view) {
        for (const auto& member : layer)
            if (member && member->matrix().bytes.data() == view.bytes.data()) return member.get();
        return nullptr;
    }

    [[nodiscard]] attn_core::ResidentPreparedGqaWeights attention(
        const MiniResidentWeights& weights, LayerVisit visit, const float* lag) const {
        attn_core::ResidentPreparedGqaWeights bound{};
        const auto prefix = "layers." + std::to_string(visit.physical_layer) + ".";
        const bool full = is_full_attention(visit.physical_layer);
        for (std::size_t i = 0U; i < bound.matrix.size(); ++i) {
            const auto role = static_cast<MiniAttentionProjection>(i);
            if (!full && (role == MiniAttentionProjection::key_taps || role == MiniAttentionProjection::value_taps))
                continue;
            const auto& image = layers[visit.physical_layer][i];
            if (image) {
                bound.matrix[i] = image->matrix();
                continue;
            }
            const auto name = prefix + std::string(mini_attention_projection_spec(role).tensor_suffix);
            if (role == MiniAttentionProjection::output) {
                const auto view = weights.bf16_rows(name);
                const auto bytes = static_cast<std::size_t>(view.rows * view.row_bytes);
                bound.matrix[i] = weight::ResidentMatrixView{
                    {reinterpret_cast<const std::uint8_t*>(view.data), bytes}, weight::kBf16WeightStorage,
                    view.rows, view.columns, view.row_bytes};
            } else {
                bound.matrix[i] = weights.bf16(name).data();
            }
        }
        bound.query_gain = weights.bf16(prefix + "attn.q_l2_clip.scale").data();
        bound.relative_gain = weights.bf16(prefix + "attn.rel_l2_clip.scale").data();
        bound.key_convolution = lag;
        bound.value_convolution = lag + kKvWidth * kConvTaps;
        return bound;
    }

    std::array<Layer, kPhysicalLayers> layers;
    std::unique_ptr<Image> head;
    std::unique_ptr<tensor_projection::Workspace> workspace;
};

} // namespace strix::inkling2
