#pragma once

// Grouped LoRA A projections of the loop adapter (strix/core/loop_adapter.hpp).
//
// Three adapter sites of a layer read the same rows, the layer's input norm: the GDN projections qkv, b and a, or the
// attention projections q, k and v. Each site adds B (A x) to its own output. Run one by one that is three A launches
// and three B launches. The three A matrices stacked row over row are one projection of the same input, so one launch
// computes every member's A x; member i then reads its slice t[first_i .. first_i + rank_i) as the input of its B.
//
// This keeps every bit: the dense family computes each output row from that row's weights and the shared input alone
// (the lane split and the order of the sum do not depend on the number of output rows), so a stacked row holds the
// value the single projection stores, and each B reads the same operands at another address.
//
// The slices lie side by side in one scratch row, so the grouped form takes windows of one row (a decode step): with
// more rows a B projection would need its member's row stride, not the stacked one. Wider windows run site by site.
// Host-only and engine-neutral: an engine binds the plan to its dense family and its scratch.
#include "strix/core/loop_adapter.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>

namespace strix::core {

inline constexpr unsigned kLoraInputSites = 3U;
// The sites that read the input-norm rows of a layer, in the order an engine applies them.
inline constexpr std::array<AdapterSite, kLoraInputSites> kGdnLoraInputSites{
    AdapterSite::gdn_qkv, AdapterSite::gdn_b, AdapterSite::gdn_a};
inline constexpr std::array<AdapterSite, kLoraInputSites> kAttnLoraInputSites{
    AdapterSite::attn_q, AdapterSite::attn_k, AdapterSite::attn_v};
[[nodiscard]] constexpr const std::array<AdapterSite, kLoraInputSites>& lora_input_sites(bool gdn) {
    return gdn ? kGdnLoraInputSites : kAttnLoraInputSites;
}

struct LoraInputGroup {
    struct Member {
        AdapterSite site{};
        unsigned position = 0;  // index of the site in lora_input_sites(): which output of the layer it adds to
        unsigned first = 0;     // first row of the member in the stacked A = first element of its slice of A x
        unsigned rank = 0;      // rows of the member's A = inputs of its B
    };
    std::array<Member, kLoraInputSites> members{};
    unsigned count = 0;   // sites of the layer that read the input norm
    unsigned inputs = 0;  // their shared input width
    unsigned rows = 0;    // rows of the stacked A: the sum of the ranks

    // One site gains nothing from a stacked launch.
    [[nodiscard]] constexpr bool grouped() const { return count >= 2U; }
    [[nodiscard]] constexpr const Member* find(AdapterSite site) const {
        for (unsigned i = 0; i < count; ++i)
            if (members[i].site == site) return &members[i];
        return nullptr;
    }
};

// The group of one layer of the pack (gdn: the layer is a GDN layer, else an attention layer). A layer without two
// such sites, or whose sites disagree on the input width, has no group and runs site by site.
[[nodiscard]] inline LoraInputGroup plan_lora_input_group(const AdapterLayerPack& layer, bool gdn) {
    LoraInputGroup group;
    const auto& sites = lora_input_sites(gdn);
    for (unsigned position = 0; position < kLoraInputSites; ++position) {
        const AdapterLoraPack* lora = layer.find(sites[position]);
        if (lora == nullptr) continue;
        if (lora->a.rows == 0U || lora->a.cols == 0U) return {};
        if (group.count != 0U && lora->a.cols != group.inputs) return {};
        if (group.rows > ~0U - lora->a.rows) return {};
        group.inputs = lora->a.cols;
        group.members[group.count++] = {sites[position], position, group.rows, lora->a.rows};
        group.rows += lora->a.rows;
    }
    if (!group.grouped()) return {};
    return group;
}

// The stacked A of a group, [group.rows][group.inputs]: the members' rows one after another, values unchanged.
[[nodiscard]] inline AdapterMatrix stack_lora_input_a(const AdapterLayerPack& layer, const LoraInputGroup& group) {
    if (!group.grouped()) throw std::invalid_argument("stack_lora_input_a: the layer has no group");
    AdapterMatrix stacked;
    stacked.rows = group.rows;
    stacked.cols = group.inputs;
    stacked.w.reserve(std::size_t{group.rows} * group.inputs);
    for (unsigned i = 0; i < group.count; ++i) {
        const AdapterLoraPack* lora = layer.find(group.members[i].site);
        if (lora == nullptr || lora->a.rows != group.members[i].rank || lora->a.cols != group.inputs ||
            lora->a.w.size() != std::size_t{lora->a.rows} * lora->a.cols ||
            stacked.w.size() != std::size_t{group.members[i].first} * group.inputs)
            throw std::invalid_argument("stack_lora_input_a: the group does not describe this layer");
        stacked.w.insert(stacked.w.end(), lora->a.w.begin(), lora->a.w.end());
    }
    return stacked;
}

// Whether a window runs the grouped form: the switch is on, the layer has a group, the window is one row and the
// scratch row holds the stacked A x. Anything else runs site by site (the same values).
[[nodiscard]] constexpr bool lora_input_group_runs(const LoraInputGroup& group, unsigned window_rows,
                                                   std::size_t scratch_floats, bool enabled) {
    return enabled && group.grouped() && window_rows == 1U && group.rows <= scratch_floats;
}

// Launches of the input-norm LoRA terms of one layer visit: A and B of each site, or one stacked A and each B.
[[nodiscard]] constexpr unsigned lora_input_launches(const LoraInputGroup& group, unsigned sites, bool grouped_run) {
    return grouped_run ? 1U + group.count : 2U * sites;
}

}  // namespace strix::core
