#pragma once
// Hy4-flash binding of the shared rot-lut family contract (strix/weight/rot_lut_family.hpp): the tensor naming map
// and the stage forms of this engine. Everything else (the switch, the pack admission, the tier gate, the checks of
// every entry, the declines) is the shared binding. Host-only.
//
// Naming map (GGUF names of the pack this engine loads):
//   head    output.weight
//   dense   blk.L.attn_output.weight, blk.L.ffn_{gate,up,down}.weight, the shared expert blk.L.ffn_{gate,up,down}_shexp.weight
//           and the latent projections blk.L.ffn_routed_{down,up}.weight
//   moe     the routed banks blk.L.ffn_{gate,up,down}_exps.weight (whole, or BANK#EXPERT entries)
// Stage forms: head, dense, and moe. The HIP forward evaluates:
//   - head (output.weight) and dense projections from rot-lut4/6 via strix/hip_rot_lut_family.hpp (project_rows),
//     applying HY4's BF16 Linear epilogue when required;
//   - routed MoE layers (blk.L.ffn_{gate,up,down}_exps.weight#E) from rot-lut325 / rot-lut275 pair entries via
//     strix/hip_rot_lut325_launcher.hpp and strix/hip_rot_lut275_launcher.hpp (stage_a8 + walk_a8 + project_a8).
// Multi-part split GGUF checkpoints are bound directly via PackCheckpoint::open_parts.
#include "strix/family_unbound_levers.hpp"
#include "strix/weight/rot_lut_family.hpp"

#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::hy4 {

namespace rot_lut_family = ::strix::weight::rot_lut::family;

inline constexpr std::string_view kRotLutFamily = "hy4-flash";
inline constexpr unsigned kRotLutStageForms =
    rot_lut_family::stage_bit(rot_lut_family::Stage::head) |
    rot_lut_family::stage_bit(rot_lut_family::Stage::dense) |
    rot_lut_family::stage_bit(rot_lut_family::Stage::moe);

// Parsed blk.L.ffn_{gate,up,down}_exps.weight#E entry (matrix: 0=gate, 1=up, 2=down).
struct Hy4RoutedEntry {
    std::uint32_t layer = 0;
    std::uint32_t expert = 0;
    std::uint32_t matrix = 0;
};

[[nodiscard]] inline std::optional<Hy4RoutedEntry> parse_hy4_routed_entry(std::string_view tensor) noexcept {
    if (!tensor.starts_with("blk.")) return std::nullopt;
    const auto dot = tensor.find('.', 4U);
    if (dot == std::string_view::npos || dot == 4U) return std::nullopt;
    const auto parse_u32 = [](std::string_view s, std::uint32_t& out) noexcept -> bool {
        if (s.empty() || s.size() > 9U) return false;
        std::uint32_t v = 0;
        for (const char c : s) {
            if (c < '0' || c > '9') return false;
            v = v * 10U + static_cast<std::uint32_t>(c - '0');
        }
        out = v;
        return true;
    };
    Hy4RoutedEntry entry;
    if (!parse_u32(tensor.substr(4U, dot - 4U), entry.layer)) return std::nullopt;
    const auto rest = tensor.substr(dot + 1U);
    const auto hash = rest.rfind('#');
    if (hash == std::string_view::npos) return std::nullopt;
    if (!parse_u32(rest.substr(hash + 1U), entry.expert)) return std::nullopt;
    const auto bank = rest.substr(0, hash);
    constexpr std::array<std::string_view, 3U> kBanks{"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
    for (std::uint32_t m = 0U; m < 3U; ++m) {
        if (bank == kBanks[m]) {
            entry.matrix = m;
            return entry;
        }
    }
    return std::nullopt;
}

[[nodiscard]] inline std::optional<rot_lut_family::Stage> rot_lut_stage(std::string_view tensor) {
    using rot_lut_family::Stage;
    if (tensor == "output.weight") return Stage::head;
    if (!tensor.starts_with("blk.")) return std::nullopt;
    const auto dot = tensor.find('.', 4U);
    if (dot == std::string_view::npos || dot == 4U) return std::nullopt;
    for (const char c : tensor.substr(4U, dot - 4U))
        if (c < '0' || c > '9') return std::nullopt;
    const auto leaf = tensor.substr(dot + 1U);
    for (const std::string_view bank : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
        if (leaf == bank) return Stage::moe;
    for (const std::string_view dense : {"attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
             "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_routed_down.weight",
             "ffn_routed_up.weight"})
        if (leaf == dense) return Stage::dense;
    return std::nullopt;
}

[[nodiscard]] inline rot_lut_family::Request rot_lut_request(::strix::profile::Name tier, std::string pack) {
    rot_lut_family::Request request;
    request.family = kRotLutFamily;
    request.pack = std::move(pack);
    request.tier = tier;
    request.stage_forms = kRotLutStageForms;
    request.classify = rot_lut_stage;
    return request;
}

// The launch-time binding for the GGUF parts this engine loads (single-file or multi-part split GGUF).
// Off (nothing read) unless STRIX_ROT_LUT_PACK is set; an off spelling (`0` / `off` / ...) is off as well.
[[nodiscard]] inline rot_lut_family::Binding bind_rot_lut_pack(std::span<const std::filesystem::path> parts,
    ::strix::profile::Name tier, std::ostream& log, const std::string& pack = rot_lut_family::pack_from_environment()) {
    if (pack.empty() || rot_lut_family::pack_switch_off(pack)) return {};
    auto binding = rot_lut_family::bind_pack(rot_lut_request(tier, pack), parts, log);
    if (binding.enabled() || !rot_lut_family::pack_switch_auto(pack))
        log << binding.receipt(kRotLutFamily) << '\n';
    return binding;
}

// The binding a forward consumes (ForwardOptions::rot_lut): null when the switch is unset, so nothing is read and the
// forward is the incumbent one.
[[nodiscard]] inline std::shared_ptr<const rot_lut_family::Binding> forward_rot_lut_pack(
    std::span<const std::filesystem::path> parts, ::strix::profile::Name tier, std::ostream& log,
    const std::string& pack = rot_lut_family::pack_from_environment()) {
    auto binding = bind_rot_lut_pack(parts, tier, log, pack);
    if (!binding.enabled()) return nullptr;
    return std::make_shared<const rot_lut_family::Binding>(std::move(binding));
}
// What a consumed pack adds to an execution identity (replica admission, pair agreement): empty when no stage reads it.
[[nodiscard]] inline std::string rot_lut_route(const rot_lut_family::Binding* binding) {
    if (binding == nullptr) return {};
    using rot_lut_family::Stage;
    std::string stages;
    for (const Stage st : {Stage::head, Stage::dense, Stage::moe}) {
        if (!binding->consumes(st)) continue;
        if (!stages.empty()) stages.push_back('+');
        stages += rot_lut_family::stage_name(st);
    }
    if (stages.empty()) return {};
    return "|rot-lut-" + stages + "=" + binding->summary.tag;
}

// The shared multipliers this engine has no binding for (strix/family_unbound_levers.hpp): a bound
// STRIX_PAGED_KV_MODE is refused by name (the forward reads its contiguous KV); STRIX_BLOCK_DRAFT_BURST and
// STRIX_PAGED_TRIGRAM_LOOKUP are recorded as declines (no arm of this engine's speculation takes the shared gear or
// the paged lookup stream). The rot-lut pack is this file's own binding. Unset: nothing happens.
inline constexpr ::strix::family_unbound::Route kUnboundLevers{kRotLutFamily, "rank forward", false, true, false, false, nullptr};
inline void require_unbound_levers(::strix::profile::Name tier, std::ostream& log,
    const ::strix::family_unbound::Lookup& env = ::strix::family_unbound::process_env()) {
    ::strix::family_unbound::require(kUnboundLevers, env, tier, false, log);
}

}  // namespace strix::hy4
