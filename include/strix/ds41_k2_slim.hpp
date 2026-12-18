#pragma once

// The trellis routed-expert pack (ds41_k2_experts.hpp) as the routed binder of a slim deepseek41 target
// (deepseek41_model.hpp SlimRoutedBinder): the slim GGUF's placeholder banks load when the pack plans every layer
// [0, num_hidden_layers), and the target records slim-banks=k2:<identity>:<fingerprint>. Shared by the HIP batch
// forward / prefill and the CUDA routed site.

#include "strix/deepseek41_model.hpp"
#include "strix/ds41_k2_experts.hpp"

#include <filesystem>
#include <utility>

namespace strix::ds41::k2 {

// The pack's geometry for a target: every matrix its own K in {1, 2}.
[[nodiscard]] inline Geometry target_geometry(const deepseek41::Config& c) {
    return {c.hidden_size, c.moe_intermediate_size, c.n_routed_experts, 0U};
}

// Empty (no binder) for an empty root.
[[nodiscard]] inline deepseek41::SlimRoutedBinder slim_binder(std::filesystem::path root) {
    if (root.empty()) return {};
    return [root = std::move(root)](const deepseek41::Config& c) {
        return slim_banks_receipt(root, target_geometry(c), c.num_hidden_layers);
    };
}

}  // namespace strix::ds41::k2
