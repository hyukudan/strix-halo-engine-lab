#pragma once
// Routed replacement of the hybrid sidecar overlay (strix/weight/hybrid_rot_lut_overlay.hpp): which MoE layers a pack
// replaces. One rule for every family; a family supplies its tensor naming (parse: a routed matrix name -> layer,
// expert, matrix), the checkpoint shape of each of its routed matrices, the pair widths its routed launch reads and
// the reason a layer is not one of this run's (a drafter layer, a layer another rank holds).
//
// A layer is replaced only as a whole: every one of its experts x matrices is a bound pair site of the checkpoint
// shape. Within a layer, gate (matrix 0) and up (matrix 1) share one pair width because fused SwiGLU reads them
// together, while down (matrix 2) is an independent resident bank and projection launch so it may use either admitted
// pair width (e.g. gate/up at rot-lut275 and down at rot-lut325). Anything less keeps the layer's incumbent routed
// bank, with one decline line that names the first defect.
// Home: shared (backend-neutral planning).
#include "strix/weight/hybrid_rot_lut_overlay.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::weight::hybrid_rot_lut {

inline constexpr unsigned kRoutedMatrices = 3U;  // gate, up, down

// (layer, expert, matrix 0 gate / 1 up / 2 down) of a routed matrix name.
struct RoutedName {
    unsigned layer = 0, expert = 0, matrix = 0;
};

struct RoutedRule {
    unsigned experts = 0;
    std::uint32_t hidden = 0, expert_width = 0;  // gate / up [expert_width, hidden], down [hidden, expert_width]
    bool lut325 = true, lut275 = false, lut225 = false;  // the pair widths the family's routed launch reads
    std::string_view incumbent;                  // the incumbent storage, for decline lines ("EXL3")
    std::string_view switch_name = kRoutedEnv;
};

// Pair widths of one replaced MoE layer: gate / up share one resident bank format; down has its own independent bank.
struct LayerPairWidths {
    unsigned gate_up = 0;  // 325 | 275, 0 when not replaced
    unsigned down = 0;     // 325 | 275, 0 when not replaced
    [[nodiscard]] constexpr bool valid() const noexcept { return gate_up != 0U && down != 0U; }
    [[nodiscard]] constexpr bool uniform() const noexcept { return valid() && gate_up == down; }
    [[nodiscard]] constexpr bool mixed() const noexcept { return valid() && gate_up != down; }
    [[nodiscard]] constexpr bool operator==(const LayerPairWidths&) const noexcept = default;
};

// sites[layer][(expert * 3) + matrix] for a replaced layer (empty otherwise) and its pair widths.
struct RoutedPlan {
    std::vector<std::vector<const AdmittedSite*>> layers;  // indexed by layer
    std::vector<LayerPairWidths> widths;                   // indexed by layer: {gate_up, down}, {0, 0} when not replaced
    std::vector<std::string> declines;                     // one line per layer the pack codes but cannot replace
    unsigned replaced = 0;
    [[nodiscard]] bool replaces(unsigned layer) const noexcept { return layer < layers.size() && !layers[layer].empty(); }
    [[nodiscard]] LayerPairWidths layer_widths(unsigned layer) const noexcept { return replaces(layer) ? widths[layer] : LayerPairWidths{}; }
    [[nodiscard]] unsigned gate_up_width(unsigned layer) const noexcept { return replaces(layer) ? widths[layer].gate_up : 0U; }
    [[nodiscard]] unsigned down_width(unsigned layer) const noexcept { return replaces(layer) ? widths[layer].down : 0U; }
    // Uniform width of a replaced layer (0 when not replaced or when gate/up and down use different pair widths).
    [[nodiscard]] unsigned width(unsigned layer) const noexcept {
        return replaces(layer) && widths[layer].uniform() ? widths[layer].gate_up : 0U;
    }
};

// Parse: std::optional<RoutedName>(std::string_view). LayerDefect: std::string(unsigned layer), empty when the layer
// is one this run may replace.
template <class Parse, class LayerDefect>
[[nodiscard]] RoutedPlan plan_routed(std::span<const AdmittedSite> sites, const RoutedRule& rule, Parse&& parse,
                                     LayerDefect&& layer_defect) {
    RoutedPlan plan;
    const std::size_t per_layer = std::size_t{rule.experts} * kRoutedMatrices;
    std::vector<std::vector<const AdmittedSite*>> found;
    std::vector<std::size_t> count;
    std::vector<LayerPairWidths> width;
    std::vector<std::string> defect;
    const auto admitted_width = [&](unsigned bits) {
        return (bits == kRoutedBits && rule.lut325) || (bits == kRouted275Bits && rule.lut275) ||
               (bits == kRouted225Bits && rule.lut225);
    };
    std::string widths_text;
    const auto add_width_name = [&](const char* w) {
        if (!widths_text.empty()) widths_text += " or ";
        widths_text += w;
    };
    if (rule.lut325) add_width_name("rot-lut325");
    if (rule.lut275) add_width_name("rot-lut275");
    if (rule.lut225) add_width_name("rot-lut225");
    if (widths_text.empty()) widths_text = "rot-lut325";
    for (const auto& site : sites) {
        if (site.role != Role::routed_expert) continue;
        const std::optional<RoutedName> name = parse(std::string_view(site.tensor));
        if (!name) continue;
        if (name->layer >= found.size()) {
            found.resize(name->layer + 1U);
            count.resize(name->layer + 1U, 0U);
            width.resize(name->layer + 1U);
            defect.resize(name->layer + 1U);
        }
        auto& layer = found[name->layer];
        if (layer.empty()) layer.assign(per_layer, nullptr);
        std::string& why = defect[name->layer];
        const auto fail = [&](std::string msg) {
            if (why.empty()) why = std::move(msg);
        };
        const bool wide = name->matrix != 2U;
        unsigned& bank_width = wide ? width[name->layer].gate_up : width[name->layer].down;
        if (name->expert >= rule.experts) fail(site.tensor + " names an expert outside the bank");
        else if (!site.bound) fail("its routed entries are not bound (" + std::string(rule.switch_name) + " is off)");
        else if (!admitted_width(site.bits)) fail(site.tensor + " is not a " + widths_text + " entry");
        else if (bank_width != 0U && bank_width != site.bits)
            fail(site.tensor + (wide ? " mixes the gate/up pair widths of the layer" : " mixes the down pair widths of the layer"));
        else if (site.rows != (wide ? rule.expert_width : rule.hidden) || site.columns != (wide ? rule.hidden : rule.expert_width))
            fail(site.tensor + " is " + std::to_string(site.rows) + " x " + std::to_string(site.columns) + ", not the checkpoint shape");
        else {
            auto& slot = layer[std::size_t{name->expert} * kRoutedMatrices + name->matrix];
            count[name->layer] += slot == nullptr ? 1U : 0U;
            slot = &site;
            bank_width = site.bits;
        }
    }
    plan.layers.resize(found.size());
    plan.widths.resize(found.size());
    for (unsigned l = 0; l < found.size(); ++l) {
        if (found[l].empty()) continue;
        std::string why = defect[l];
        if (why.empty()) why = layer_defect(l);
        if (why.empty() && count[l] != per_layer)
            why = "the pack codes " + std::to_string(count[l]) + " of its " + std::to_string(per_layer) + " routed matrices";
        if (!why.empty()) {
            plan.declines.push_back("layer " + std::to_string(l) + ": " + why + "; its routed experts stay on " +
                                    std::string(rule.incumbent));
            continue;
        }
        plan.layers[l] = std::move(found[l]);
        plan.widths[l] = width[l];
        ++plan.replaced;
    }
    return plan;
}

}  // namespace strix::weight::hybrid_rot_lut
