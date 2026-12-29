#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace strix::magi2 {
using Bytes = std::uint64_t;
inline constexpr Bytes moe_layers = 36;
namespace dit {
inline constexpr Bytes first_moe = 2;
inline constexpr Bytes layers = first_moe + moe_layers + 2;
static_assert(layers == 40);
} // namespace dit
inline constexpr Bytes router_heads = 16;
inline constexpr Bytes experts_per_head = 256;
inline constexpr Bytes experts_per_layer = router_heads * experts_per_head;
inline constexpr float default_route_scale = 5.16f;
inline constexpr Bytes expert_instances = moe_layers * experts_per_layer;
inline constexpr Bytes dense_projections = 304;
inline constexpr Bytes tensor_bytes = 272247008400ULL;

// Packed landing order for four independent file ranges. Each projection
// has one E2M1 pair per byte and one E4M3FN scale per 16 inputs.
inline constexpr Bytes gate_elements = 4096 * 512;
inline constexpr Bytes down_elements = 512 * 2048;
inline constexpr std::array<Bytes, 4> span_bytes{
    gate_elements / 2, gate_elements / 16, down_elements / 2, down_elements / 16};
inline constexpr auto slot_offsets = [] {
    std::array<Bytes, 5> offsets{};
    for (std::size_t i = 0; i < span_bytes.size(); ++i)
        offsets[i + 1] = offsets[i] + span_bytes[i];
    return offsets;
}();
inline constexpr Bytes slot_bytes = slot_offsets.back();
inline constexpr Bytes secondary_bytes = 2 * sizeof(float);
inline constexpr Bytes expert_bytes = slot_bytes + secondary_bytes;
inline constexpr Bytes bank_bytes = expert_instances * expert_bytes;
inline constexpr Bytes resident_scales = expert_instances * secondary_bytes;
inline constexpr Bytes fixed_bytes = tensor_bytes - bank_bytes + resident_scales;

// Reserve all non-streamed tensors and caller-supplied workspace first.
constexpr Bytes device_slots(Bytes free_vram, Bytes workspace) {
    if (free_vram < workspace || free_vram - workspace < fixed_bytes)
        return 0;
    return (std::min)(expert_instances, (free_vram - workspace - fixed_bytes) / slot_bytes);
}

struct HostBudget {
    Bytes ring_slots;
    Bytes cache_slots;
};

// Prioritize bounded pinned staging, then use whole remaining units for pageable copies.
constexpr HostBudget host_budget(Bytes free_ram, Bytes reserve, Bytes pinned_limit) {
    const Bytes slots = free_ram > reserve ? (free_ram - reserve) / slot_bytes : 0;
    const Bytes ring = (std::min)({slots, pinned_limit / slot_bytes, expert_instances});
    return {ring, (std::min)(slots - ring, expert_instances)};
}
} // namespace strix::magi2
