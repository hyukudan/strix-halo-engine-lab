#pragma once

#include "strix/models/magi2/magi2_safetensors_loader.hpp"

namespace strix::magi2::dit {
struct ExpertBank {
    safetensors::Nvfp4View gate_up, down;
};

struct WeightMap {
    // Full checkpoint names, absolute byte ranges and all NVFP4 companions.
    safetensors::Checkpoint checkpoint;
    std::array<std::optional<ExpertBank>, layers> banks;
};

namespace detail {
using Shape = std::vector<Bytes>;

// Logical matrix dimensions before packing. The checkpoint stores fused QKV
// and flattened video patches. There is no separate learned time projection.
template<class Float, class Projection>
void visit_weights(Float f32, Projection nv) {
    for (const auto& [modality, width] :
         std::map<std::string, Bytes>{{"video", 48}, {"audio", 64}, {"text", 5120}}) {
        const auto embed = "pre_adapter." + modality + "_embedder.";
        f32(embed + "weight", {24576, width});
        f32(embed + "bias", {24576});
        if (modality != "text")
            f32("post_adapter.final_linear_" + modality + ".weight", {width, 24576});
    }
    for (Bytes i = 0; i < layers; ++i) {
        const auto root = "block.layers." + std::to_string(i) + ".";
        const bool routed = i >= first_moe && i < first_moe + moe_layers;
        const Bytes groups = routed ? 1 : 3;
        for (const auto* role : {"mhc_attn.", "mhc_mlp."}) {
            f32(root + role + "bias", {24});
            f32(root + role + "proj.weight", {24 * groups, 24576});
        }
        const auto attn = root + "attention.";
        f32(attn + "pre_norm.weight", {6144 * groups});
        f32(attn + "q_norm.weight", {128 * groups});
        f32(attn + "k_norm.weight", {128 * groups});
        f32(attn + "linear_g.weight", {64 * groups, 6144});
        f32(attn + "sinks", {64});
        nv(attn + "linear_qkv", 10240 * groups, 6144, 1);
        nv(attn + "linear_proj", 6144 * groups, 8192, 1);

        const auto mlp = root + "mlp.";
        f32(mlp + "pre_norm.weight", {18432});
        if (!routed) {
            nv(mlp + "gate_up_proj", 98304, 6144, 1);
            nv(mlp + "down_proj", 18432, 16384, 1);
            continue;
        }
        nv(mlp + "split_linear", 8192, 6144, 1);
        nv(mlp + "merge_linear", 6144, 8192, 1);
        nv(mlp + "modality_gate_up_proj", 12288, 6144, 1);
        nv(mlp + "modality_down_proj", 18432, 2048, 1);
        nv(mlp + "shared_gate_up_proj", 4096, 6144, 1);
        nv(mlp + "shared_down_proj", 6144, 2048, 1);
        const auto moe = mlp + "moe_mlp.";
        f32(moe + "router.weight", {experts_per_layer, 512});
        f32(moe + "router.expert_bias", {experts_per_layer});
        nv(moe + "W_gate_up", 4096, 512, experts_per_layer);
        nv(moe + "W_down", 512, 2048, experts_per_layer);
    }
}
} // namespace detail

inline WeightMap load_weights(const std::filesystem::path& directory) {
    auto cp = safetensors::load(directory);
    std::size_t count = 0;
    detail::visit_weights([&](const std::string& name, const detail::Shape& shape) {
        auto it = cp.tensors.find(name);
        safetensors::require(it != cp.tensors.end() && it->second.dtype == "F32" &&
                             it->second.shape == shape, "missing or invalid " + name);
        ++count;
    }, [&](const std::string& prefix, Bytes rows, Bytes cols, Bytes matrices) {
        // The loader already checks the three companion roles against codes.
        const auto name = prefix + ".weight";
        auto it = cp.projections.find(name);
        safetensors::require(it != cp.projections.end() && it->second.rows() == rows &&
                             it->second.columns() == cols && it->second.matrices() == matrices &&
                             it->second.codes.shape.size() == (matrices == 1 ? 2u : 3u),
                             "missing or invalid " + name);
        count += 4;
    });
    safetensors::require(cp.tensors.size() == count, "unexpected DiT tensor");
    WeightMap result{std::move(cp), {}};
    for (Bytes i = first_moe; i < first_moe + moe_layers; ++i) {
        const auto root = "block.layers." + std::to_string(i) + ".mlp.moe_mlp.";
        const auto& projections = result.checkpoint.projections;
        result.banks[i] = ExpertBank{projections.at(root + "W_gate_up.weight"),
                                     projections.at(root + "W_down.weight")};
    }
    return result;
}
} // namespace strix::magi2::dit
