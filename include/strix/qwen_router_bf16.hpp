#pragma once

#include "strix/model_manifest.hpp"
#include "strix/weight/bf16_storage.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix {
inline bool router_bf16_exact(std::span<const std::byte> f32) noexcept {
    return weight::bf16_storage_exact(f32);
}
inline bool qwen_router_bf16_candidate(const ManifestTensor& t) noexcept {
    if (t.role != TensorRole::moe_router || !t.name.ends_with("ffn_gate_inp.weight") ||
        t.ggml_type != 0U || t.dimensions.size() != 2U) return false;
    const auto cols = t.dimensions[0], rows = t.dimensions[1];
    return cols && rows && cols <= UINT32_MAX && rows <= UINT32_MAX &&
        cols <= UINT64_MAX / rows / 4U && t.byte_size == rows * cols * 4U;
}
// The F32 scalar shared-expert gate row of a router (ffn_gate_inp_shexp.weight, one value per hidden column), or null.
// Manifest geometry only, so the host planner and the device loader decide the shared router gate from one predicate.
inline const ManifestTensor* qwen_shared_router_gate_for(const ModelManifest& manifest, const ManifestTensor& router) {
    constexpr std::string_view suffix = "ffn_gate_inp.weight";
    if (!qwen_router_bf16_candidate(router)) return nullptr;
    const auto name = router.name.substr(0, router.name.size() - suffix.size()) + "ffn_gate_inp_shexp.weight";
    const auto hidden = router.dimensions[0];
    for (const auto& t : manifest.tensors) {
        const auto rank = t.dimensions.size();
        if (t.name == name && t.ggml_type == 0U && (rank == 1U || (rank == 2U && t.dimensions[1] == 1U)) &&
            t.dimensions[0] == hidden && t.byte_size == hidden * sizeof(float)) return &t;
    }
    return nullptr;
}
// True when some router of the manifest has its gate row: the admission geometry of the shared router gate
// (hip_shared_router_gate_reservation(manifest) != 0 on the device side).
inline bool qwen_shared_router_gate_present(const ModelManifest& manifest) {
    for (const auto& router : manifest.tensors)
        if (qwen_shared_router_gate_for(manifest, router)) return true;
    return false;
}
inline constexpr std::uint64_t qwen_router_bf16_staging_bytes = 65536U;
struct QwenRouterBf16Reservation {
    std::uint64_t device_bytes = 0, setup_host_bytes = 0;
};
// Conservative pre-device census: price every candidate, including tensors
// later declined by the exactness scan or supplied by an existing dense pack.
// The F32 backing remains charged independently; no reclaim credit for copies.
inline QwenRouterBf16Reservation qwen_router_bf16_reservation(const ModelManifest& manifest, bool enabled) {
    QwenRouterBf16Reservation result;
    if (!enabled) return result;
    for (const auto& t : manifest.tensors) if (qwen_router_bf16_candidate(t)) {
        const auto bytes = t.byte_size / 2U;
        if (bytes > UINT64_MAX - result.device_bytes) throw std::overflow_error("router BF16 reservation overflow");
        result.device_bytes += bytes;
    }
    if (result.device_bytes) result.setup_host_bytes = qwen_router_bf16_staging_bytes;
    return result;
}
} // namespace strix
