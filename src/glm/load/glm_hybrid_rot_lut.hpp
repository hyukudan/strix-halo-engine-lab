#pragma once
// GLM-5.3 binding of the hybrid sidecar overlay (strix/weight/hybrid_rot_lut_overlay.hpp): the tensor naming map and
// the roles this family's engine has a launch site for.
//
// Launch sites today:
//   head            the vocabulary head (lm_head), each rank's vocabulary slice as a row window, for the target passes
//                   and for the MTP draft head pass (a `drafter`-labelled head serves the draft pass only).
//   routed-expert   the routed replacement (STRIX_HYBRID_ROT_LUT_ROUTED=rot-lut325): a MoE layer whose 288 x 3 routed
//                   matrices are all coded as rot-lut325 entries runs its routed experts on the shared integer walk
//                   (strix/hip_rot_lut325_launcher.hpp) and never loads its EXL3 routed banks (plan_routed below; the
//                   engine skips them at plan time). The shared expert, the router and every other matrix of the layer
//                   stay on their incumbent storage. A layer the pack codes only in part, and the MTP layer, keep
//                   their EXL3 routed banks.
// The dense and shared-expert roles, and the matrices of the MTP layer, are admitted by the contract and stay on
// their incumbent storage until their sites bind the shared launch.
#include "strix/core/rot_lut325.hpp"
#include "strix/weight/hybrid_rot_lut_overlay.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <optional>
#include <string>
#include <vector>

namespace strix::glm::hybrid_rot_lut {

namespace hy = weight::hybrid_rot_lut;


inline constexpr std::string_view kMtpLayer = ".layers.45.";  // the MTP drafter layer (glm_model_facts.hpp)

// Module names; a non-routed matrix of the MTP layer is a drafter matrix.
[[nodiscard]] inline hy::Site classify(std::string_view tensor) noexcept {
    hy::Site site = hy::classify_module_names(tensor);
    if (tensor.find(kMtpLayer) != std::string_view::npos && (site.role == hy::Role::dense || site.role == hy::Role::shared_expert))
        site.role = hy::Role::drafter;
    return site;
}

inline constexpr hy::Family kFamily{"glm", "EXL3 trellis routed banks", classify,
                                    hy::mask(hy::Role::head) | hy::mask(hy::Role::drafter), 0, true};

// ---- routed replacement ----------------------------------------------------------------------------------------------------
// Identity of a run with at least one replaced layer: the rot-lut325 image evaluated by the integer walk, the family's
// R15 activation and R16 combine unchanged, the shared expert on its EXL3 arithmetic.
inline constexpr std::string_view kRoutedIdentity = "glm-routed-rot-lut325-a8g64-v1";
inline constexpr unsigned kRoutedMatrices = 3U;
inline constexpr std::array<std::string_view, kRoutedMatrices> kRoutedMatrixNames{"gate_proj", "up_proj", "down_proj"};

// "...layers.L.mlp.experts.E.{gate,up,down}_proj[.weight]" -> (L, E, matrix 0 gate / 1 up / 2 down).
struct RoutedName {
    unsigned layer = 0, expert = 0, matrix = 0;
};
[[nodiscard]] inline std::optional<RoutedName> parse_routed(std::string_view tensor) noexcept {
    constexpr std::string_view layers = ".layers.", experts = ".mlp.experts.";
    const auto number = [&](std::size_t at, unsigned& value) -> std::size_t {
        const char* first = tensor.data() + at;
        const char* last = tensor.data() + tensor.size();
        const auto parsed = std::from_chars(first, last, value);
        return parsed.ec == std::errc{} && parsed.ptr != first ? static_cast<std::size_t>(parsed.ptr - tensor.data())
                                                              : std::string_view::npos;
    };
    RoutedName name;
    const auto l = tensor.find(layers);
    if (l == std::string_view::npos) return std::nullopt;
    auto at = number(l + layers.size(), name.layer);
    if (at == std::string_view::npos || tensor.substr(at, experts.size()) != experts) return std::nullopt;
    at = number(at + experts.size(), name.expert);
    if (at == std::string_view::npos || at >= tensor.size() || tensor[at] != '.') return std::nullopt;
    std::string_view rest = tensor.substr(at + 1U);
    if (rest.ends_with(".weight")) rest.remove_suffix(7U);
    for (unsigned m = 0; m < kRoutedMatrices; ++m)
        if (rest == kRoutedMatrixNames[m]) {
            name.matrix = m;
            return name;
        }
    return std::nullopt;
}

// The rank's resident banks of one replaced layer: gate and up keep the rank's output rows, down the rank's input
// groups (the TP slice of the expert width), as contiguous [experts, rows, columns] rot-lut325 banks.
struct RoutedGeometry {
    core::rot_lut325::Shape wide{}, down{};   // gate / up [E, I / world, H]; down [E, H, I / world]
    [[nodiscard]] constexpr bool valid() const noexcept { return wide.bytes() != 0U && down.bytes() != 0U; }
    [[nodiscard]] constexpr std::uint64_t bank_bytes() const noexcept { return 2U * std::uint64_t{wide.bytes()} + down.bytes(); }
};
[[nodiscard]] constexpr RoutedGeometry routed_geometry(unsigned hidden, unsigned expert_width, unsigned experts, unsigned world) noexcept {
    if (world == 0U || expert_width % world != 0U) return {};
    const unsigned slice = expert_width / world;
    return {{slice, hidden, experts}, {hidden, slice, experts}};
}

// The pageable host buffer one layer's bank assembly fills before each matrix upload (load_routed_rot_lut325 builds
// the gate, up and down banks one after the other in one vector sized for the larger). The memory ledger counts it in
// whole_max; the pack's tiles are file mappings and are not counted.
[[nodiscard]] constexpr std::uint64_t routed_build_buffer_bytes(const RoutedGeometry& g) noexcept {
    return std::max<std::uint64_t>(g.wide.bytes(), g.down.bytes());
}

// Which MoE layers the pack replaces. sites[layer][(expert * 3) + matrix] for a replaced layer; empty otherwise.
struct RoutedPlan {
    std::vector<std::vector<const hy::AdmittedSite*>> layers;  // indexed by layer
    std::vector<std::string> declines;                          // one line per layer the pack codes but cannot replace
    unsigned replaced = 0;
    [[nodiscard]] bool replaces(unsigned layer) const noexcept { return layer < layers.size() && !layers[layer].empty(); }
};
// A layer in [first_moe, layer_end) other than `mtp_layer` is replaced when every one of its experts x 3 routed
// matrices is a bound rot-lut325 site of the checkpoint shape (gate / up [expert_width, hidden], down
// [hidden, expert_width]). Anything less keeps the layer's EXL3 routed banks, with one decline line.
[[nodiscard]] inline RoutedPlan plan_routed(std::span<const hy::AdmittedSite> sites, unsigned first_moe, unsigned layer_end,
                                            unsigned mtp_layer, unsigned experts, unsigned hidden, unsigned expert_width) {
    RoutedPlan plan;
    const std::size_t per_layer = std::size_t{experts} * kRoutedMatrices;
    std::vector<std::vector<const hy::AdmittedSite*>> found;
    std::vector<std::size_t> count;
    std::vector<std::string> defect;
    for (const auto& site : sites) {
        if (site.role != hy::Role::routed_expert) continue;
        const auto name = parse_routed(site.tensor);
        if (!name) continue;
        if (name->layer >= found.size()) {
            found.resize(name->layer + 1U);
            count.resize(name->layer + 1U, 0U);
            defect.resize(name->layer + 1U);
        }
        auto& layer = found[name->layer];
        if (layer.empty()) layer.assign(per_layer, nullptr);
        std::string& why = defect[name->layer];
        const bool wide = name->matrix != 2U;
        if (name->expert >= experts) why = site.tensor + " names an expert outside the bank";
        else if (!site.bound) why = "its routed entries are not bound (STRIX_HYBRID_ROT_LUT_ROUTED is off)";
        else if (site.bits != hy::kRoutedBits) why = site.tensor + " is not a rot-lut325 entry";
        else if (site.rows != (wide ? expert_width : hidden) || site.columns != (wide ? hidden : expert_width))
            why = site.tensor + " is " + std::to_string(site.rows) + " x " + std::to_string(site.columns) + ", not the checkpoint shape";
        else {
            auto& slot = layer[std::size_t{name->expert} * kRoutedMatrices + name->matrix];
            count[name->layer] += slot == nullptr ? 1U : 0U;
            slot = &site;
        }
    }
    plan.layers.resize(found.size());
    for (unsigned l = 0; l < found.size(); ++l) {
        if (found[l].empty()) continue;
        std::string why = defect[l];
        if (why.empty() && (l < first_moe || l >= layer_end)) why = "the layer is not a resident MoE layer of this run";
        if (why.empty() && l == mtp_layer) why = "the MTP layer keeps its EXL3 routed bank";
        if (why.empty() && count[l] != per_layer)
            why = "the pack codes " + std::to_string(count[l]) + " of its " + std::to_string(per_layer) + " routed matrices";
        if (!why.empty()) {
            plan.declines.push_back("layer " + std::to_string(l) + ": " + why + "; its routed experts stay on EXL3");
            continue;
        }
        plan.layers[l] = std::move(found[l]);
        ++plan.replaced;
    }
    return plan;
}

}  // namespace strix::glm::hybrid_rot_lut
