#pragma once
// Which per-layer attention state a deepseek41 decode stage holds on its device. A whole forward or a FRONT runs
// layers [0, end) and holds every layer's state. A pipeline TAIL runs [first, end): its own layers' state, and of the
// layers before first only what a layer it runs reads or the cut's sections fill (the live-in state of the cut):
//   - the compressed KV + index-key caches of a KV source before first (the mirror the kv@s sections fill);
//   - the selection (ids, counts) of an index source before first (the topk@s section of each step).
// Never a ring, a ratio-2 carry or compressor inputs of a layer before first: those belong to the stage that runs it.
// The tables stay indexed by the absolute layer number; a state that is not held is simply not allocated.
// Portable: no device code here.
#include "strix/ds41_attention.hpp"
#include "strix/ds41_pipeline_wire.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::ds41::pipe {

struct LayerStateUse {
    bool ring = false;        // the window ring: the layer runs here
    bool kv = false;          // compressed KV + index-key caches: a KV source that runs here, or the mirror of one before first
    bool compressor = false;  // ratio-2 carries and the compressor inputs of the last step: a KV source that runs here
    bool topk = false;        // selection ids and counts: an index source that runs here, or one the cut carries
    [[nodiscard]] constexpr bool any() const noexcept { return ring || kv || compressor || topk; }
    friend constexpr bool operator==(const LayerStateUse&, const LayerStateUse&) = default;
};

// Entries of a KV source's caches for a context of max_positions positions (the device allocation).
[[nodiscard]] constexpr std::size_t kv_cache_entries(std::uint32_t max_positions, unsigned ratio) noexcept {
    return std::size_t{max_positions} / ratio + 1U;
}

// One entry per layer [0, end). `cut` is the TAIL's boundary plan (plan_boundary(layers, first)); unused when first == 0.
[[nodiscard]] inline std::vector<LayerStateUse> layer_state_uses(std::span<const attn::LayerAttention> roles, std::uint32_t first,
                                                                 std::uint32_t end, const BoundaryPlan& cut) {
    if (end > roles.size() || first >= end) throw std::invalid_argument("stage state: layers [first, end) outside the plan");
    if (first != 0U && cut.cut != first) throw std::invalid_argument("stage state: the boundary plan is not the cut at first");
    std::vector<LayerStateUse> uses(end);
    const auto source = [&](int layer, bool LayerStateUse::* field, bool attn::LayerAttention::* owns) {
        if (layer < 0 || static_cast<std::uint32_t>(layer) >= end || !(roles[static_cast<std::size_t>(layer)].*owns))
            throw std::logic_error("stage state: a layer reads a source that owns no such state");
        uses[static_cast<std::size_t>(layer)].*field = true;
    };
    for (std::uint32_t l = first; l < end; ++l) {
        const auto& r = roles[l];
        uses[l].ring = true;
        uses[l].kv = uses[l].compressor = r.owns_kv;
        uses[l].topk = r.owns_index;
        if (r.ratio == 0U) continue;  // window only
        source(r.kv_source, &LayerStateUse::kv, &attn::LayerAttention::owns_kv);          // attention: the KV; an index source: the keys
        source(r.index_source, &LayerStateUse::topk, &attn::LayerAttention::owns_index);  // attention: the selection
    }
    if (first != 0U) {  // what a step's boundary writes (also sources only a layer >= end reads: the sections still arrive)
        for (const auto& s : cut.kv_sources) source(static_cast<int>(s.layer), &LayerStateUse::kv, &attn::LayerAttention::owns_kv);
        for (const auto& s : cut.topk_sources) source(static_cast<int>(s.layer), &LayerStateUse::topk, &attn::LayerAttention::owns_index);
    }
    return uses;
}

// Device bytes of the per-layer state (the allocations of DeviceForward): a ring of ring_entries entries, the caches
// of kv_cache_entries entries, per window row the compressor inputs and the selection, and the two ratio-2 carries.
struct LayerStateBytes {
    std::uint64_t rings = 0, caches = 0, compressor = 0, topk = 0;
    [[nodiscard]] constexpr std::uint64_t total() const noexcept { return rings + caches + compressor + topk; }
};
[[nodiscard]] inline LayerStateBytes layer_state_bytes(std::span<const LayerStateUse> uses, std::span<const attn::LayerAttention> roles,
                                                       std::uint32_t max_positions, std::uint32_t ring_entries, std::uint32_t window_rows) {
    if (uses.size() > roles.size()) throw std::invalid_argument("stage state: more layers than the plan");
    LayerStateBytes b;
    for (std::size_t l = 0; l < uses.size(); ++l) {
        const auto& u = uses[l];
        if (u.ring) b.rings += std::uint64_t{ring_entries} * attn::kWindowEntryBytes;
        if (u.kv) b.caches += std::uint64_t{kv_cache_entries(max_positions, roles[l].ratio)} * (attn::kKvEntryBytes + attn::kIdxEntryBytes);
        if (u.compressor) b.compressor += (2U * std::uint64_t{window_rows} * attn::kHeadDim + 2U * 2U * attn::kHeadDim) * 4U + 2U * 4U;
        if (u.topk) b.topk += std::uint64_t{window_rows} * (attn::kTopK + 1U) * 4U;
    }
    return b;
}

}  // namespace strix::ds41::pipe
