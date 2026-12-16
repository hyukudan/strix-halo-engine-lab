#pragma once
// DeepSeek-V4.1 binding of the hybrid sidecar overlay (strix/weight/hybrid_rot_lut_overlay.hpp): the tensor naming map
// and the roles this family's forwards (the rank command line's device forward and the server's batch forward) have a
// launch site for.
//
// The vocabulary head uses rank-local row windows. BatchForward can also
// bind complete replicated projections through the shared integer launcher.
// Column-split o_b and the separately checkpointed drafter stay incumbent.
// Routed pair banks use the independent per-layer replacement plan below.
#include "strix/core/rot_lut225.hpp"
#include "strix/core/rot_lut275.hpp"
#include "strix/core/rot_lut325.hpp"
#include "strix/moe/declared_exp.hpp"
#include "strix/weight/hybrid_rot_lut_overlay.hpp"
#include "strix/weight/hybrid_rot_lut_routed.hpp"

#include <array>
#include <charconv>
#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace strix::ds41::hybrid_rot_lut {

namespace hy = weight::hybrid_rot_lut;

[[nodiscard]] inline hy::Site classify(std::string_view tensor) noexcept;

inline constexpr hy::Family kFamily{"deepseek41", "ds41 trellis / FP8 / Q4_K routed banks", classify,
                                    hy::mask(hy::Role::head), 0};

// ---- routed replacement ----------------------------------------------------------------------------------------------------
// Identity of a run with at least one replaced layer: the pair image evaluated by the integer walk
// (core::rot_lut325::kIntegerIdentity / core::rot_lut275::kIntegerIdentity), the family's clamped SwiGLU and its
// combine unchanged, the shared expert on its incumbent arithmetic. Not EXACT: its first gate is TURBO.
inline constexpr std::string_view kRoutedIdentity325 = "ds41-routed-rot-lut325-a8g64-v1";
inline constexpr std::string_view kRoutedIdentity275 = "ds41-routed-rot-lut275-a8g64-v1";
inline constexpr std::string_view kRoutedIdentity225 = "ds41-routed-rot-lut225-a8g64-v1";
inline constexpr std::string_view kRoutedIdentity275_325 = "ds41-routed-rot-lut275-325-a8g64-v1";
inline constexpr std::string_view kRoutedIdentity325_275 = "ds41-routed-rot-lut325-275-a8g64-v1";
inline constexpr std::string_view kRoutedIdentity225_275 = "ds41-routed-rot-lut225-275-a8g64-v1";
inline constexpr std::string_view kRoutedIdentity275_225 = "ds41-routed-rot-lut275-225-a8g64-v1";
inline constexpr std::string_view kRoutedIdentity225_325 = "ds41-routed-rot-lut225-325-a8g64-v1";
inline constexpr std::string_view kRoutedIdentity325_225 = "ds41-routed-rot-lut325-225-a8g64-v1";
[[nodiscard]] constexpr std::string_view routed_identity(unsigned bits) noexcept {
    return bits == hy::kRouted225Bits ? kRoutedIdentity225
         : bits == hy::kRouted275Bits ? kRoutedIdentity275
         : bits == hy::kRoutedBits    ? kRoutedIdentity325 : std::string_view{};
}
[[nodiscard]] constexpr std::string_view routed_identity(hy::LayerPairWidths w) noexcept {
    if (w.uniform()) return routed_identity(w.gate_up);
    if (w.gate_up == hy::kRouted275Bits && w.down == hy::kRoutedBits) return kRoutedIdentity275_325;
    if (w.gate_up == hy::kRoutedBits && w.down == hy::kRouted275Bits) return kRoutedIdentity325_275;
    if (w.gate_up == hy::kRouted225Bits && w.down == hy::kRouted275Bits) return kRoutedIdentity225_275;
    if (w.gate_up == hy::kRouted275Bits && w.down == hy::kRouted225Bits) return kRoutedIdentity275_225;
    if (w.gate_up == hy::kRouted225Bits && w.down == hy::kRoutedBits) return kRoutedIdentity225_325;
    if (w.gate_up == hy::kRoutedBits && w.down == hy::kRouted225Bits) return kRoutedIdentity325_225;
    return {};
}

using hy::kRoutedMatrices;
// Matrix 0 gate / 1 up / 2 down under the two namings of the checkpoint: the GGUF banks (one pack entry per expert,
// "blk.L.ffn_gate_exps.weight#E", the plan tool's name of a bank member) and the per-expert tensors of the released
// safetensors checkpoint ("layers.L.ffn.experts.E.w1.weight": w1 gate, w3 up, w2 down).
inline constexpr std::array<std::string_view, kRoutedMatrices> kRoutedBankNames{"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
inline constexpr std::array<std::string_view, kRoutedMatrices> kRoutedTensorNames{"w1", "w3", "w2"};

using hy::RoutedName;
namespace detail {
[[nodiscard]] constexpr bool number(std::string_view text, unsigned& out) noexcept {
    if (text.empty() || text.size() > 9U) return false;
    unsigned value = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') return false;
        value = value * 10U + static_cast<unsigned>(c - '0');
    }
    out = value;
    return true;
}
[[nodiscard]] constexpr bool matrix_of(std::string_view name, const std::array<std::string_view, kRoutedMatrices>& names,
                                       unsigned& out) noexcept {
    for (unsigned m = 0; m < kRoutedMatrices; ++m)
        if (name == names[m]) {
            out = m;
            return true;
        }
    return false;
}
}  // namespace detail

[[nodiscard]] constexpr std::optional<RoutedName> parse_routed(std::string_view tensor) noexcept {
    RoutedName name;
    const auto field = [&](std::string_view& rest) {
        const auto dot = rest.find('.');
        const std::string_view head = rest.substr(0, dot);
        rest = dot == std::string_view::npos ? std::string_view{} : rest.substr(dot + 1U);
        return head;
    };
    if (tensor.starts_with("blk.")) {  // blk.L.ffn_{gate,up,down}_exps.weight#E
        std::string_view rest = tensor.substr(4U);
        if (!detail::number(field(rest), name.layer) || !detail::matrix_of(field(rest), kRoutedBankNames, name.matrix)) return std::nullopt;
        if (!rest.starts_with("weight#") || !detail::number(rest.substr(7U), name.expert)) return std::nullopt;
        return name;
    }
    if (tensor.starts_with("layers.")) {  // layers.L.ffn.experts.E.w{1,3,2}[.weight]
        std::string_view rest = tensor.substr(7U);
        if (!detail::number(field(rest), name.layer) || field(rest) != "ffn" || field(rest) != "experts") return std::nullopt;
        if (!detail::number(field(rest), name.expert) || !detail::matrix_of(field(rest), kRoutedTensorNames, name.matrix)) return std::nullopt;
        if (!rest.empty() && rest != "weight") return std::nullopt;
        return name;
    }
    return std::nullopt;
}

// Both namings: a routed matrix by parse_routed; then the GGUF map, and for the released safetensors names the head
// (lm_head.weight, head.weight), shared expert (layers.L.ffn.shared_experts.wN.weight), attention projections
// (layers.L.attn.w*.weight) and Engram KV projections (layers.L.engram_kv.weight). Sparse-attention indexer
// projections (.indexer.) and KV compressor projections (attn_compressor_* / compressor) are excluded so they remain
// in BF16 (protecting long-context block selection and KV compression).
[[nodiscard]] inline hy::Site classify(std::string_view tensor) noexcept {
    if (parse_routed(tensor)) return {hy::Role::routed_expert, 0U, 0U};
    if (tensor.find('#') != std::string_view::npos) return {};
    if (const hy::Site site = hy::classify_gguf_names(tensor); site.role != hy::Role::unknown) return site;
    if (tensor == "lm_head.weight" || tensor == "head.weight") return {hy::Role::head, 0U, 0U};
    if (!tensor.starts_with("layers.") || !tensor.ends_with(".weight") || tensor.find("norm") != std::string_view::npos ||
        tensor.find("sinks") != std::string_view::npos || tensor.find("_ape.") != std::string_view::npos ||
        tensor.find(".indexer.") != std::string_view::npos || tensor.find("compressor") != std::string_view::npos)
        return {};
    if (tensor.find(".ffn.shared_experts.w") != std::string_view::npos) return {hy::Role::shared_expert, 0U, 0U};
    if (tensor.find(".attn.w") != std::string_view::npos || tensor.find(".engram_kv.") != std::string_view::npos)
        return {hy::Role::dense, 0U, 0U};
    return {};
}

// The family of a forward that has bound the routed launch on all three pair widths (325, 275, 225).
inline constexpr hy::Family kRoutedFamily{"deepseek41", "ds41 trellis / FP8 / Q4_K routed banks", classify,
                                          hy::mask(hy::Role::head), 0, true, true, true};

[[nodiscard]] constexpr hy::Family batch_family(bool enable, hy::Tier tier) {
    auto family = kRoutedFamily;
    if (enable && (tier == hy::Tier::fast || tier == hy::Tier::turbo))
        family.bound = hy::mask(hy::Role::dense) | hy::mask(hy::Role::shared_expert);
    return family;
}

// Admits complete q_a/kv groups and complete shared-expert groups per active GGUF layer.
// In split shared mode (two-rank row split), gate/up are windowed by I/2 rows and down by H/2 rows;
// down still consumes full inter columns (which must satisfy rot_lut::admits(inter)).
[[nodiscard]] inline std::set<std::string, std::less<>> batch_sites(
    std::span<const hy::AdmittedSite> sites, unsigned first, unsigned end, unsigned hidden,
    unsigned inter, unsigned q_rank, unsigned head_dim, bool split) {
    const bool split_shared_ok = !split || (hidden % 2U == 0U && inter % 2U == 0U && weight::rot_lut::admits(inter));
    std::set<std::string, std::less<>> selected;
    for (const auto& site : sites) {
        const bool shared = site.role == hy::Role::shared_expert;
        if (!site.bound || site.bits != 6U || (shared ? !split_shared_ok : site.role != hy::Role::dense)) continue;
        for (unsigned l = first; l < end; ++l) {
            const auto prefix = "blk." + std::to_string(l) + ".";
            if (!site.tensor.starts_with(prefix)) continue;
            const auto name = std::string_view(site.tensor).substr(prefix.size());
            const bool down = shared && name == "ffn_down_shexp.weight";
            unsigned rows = 0U;
            if (down) rows = hidden;
            else if (shared && (name == "ffn_gate_shexp.weight" || name == "ffn_up_shexp.weight")) rows = inter;
            else if (!shared && name == "attn_q_a.weight") rows = q_rank;
            else if (!shared && name == "attn_kv.weight") rows = head_dim;
            if (rows && site.rows == rows && site.columns == (down ? inter : hidden)) selected.insert(site.tensor);
            break;
        }
    }
    for (unsigned l = first; l < end; ++l) {
        const auto prefix = "blk." + std::to_string(l) + ".";
        const auto complete = [&](std::initializer_list<const char*> names) {
            for (const auto* name : names)
                if (!selected.contains(prefix + name)) {
                    for (const auto* member : names) selected.erase(prefix + member);
                    return;
                }
        };
        complete({"attn_q_a.weight", "attn_kv.weight"});
        complete({"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"});
    }
    return selected;
}

// Per-tensor rank row windows for split shared-expert sites (-50% resident shared bytes and bandwidth per rank).
// Empty when split is off or world != 2.
[[nodiscard]] inline hy::RowWindowMap batch_site_windows(
    std::span<const hy::AdmittedSite> sites, unsigned first, unsigned end, unsigned hidden, unsigned inter,
    unsigned world, unsigned rank, bool split) {
    hy::RowWindowMap windows;
    if (!split || world != 2U || rank >= 2U || hidden % 2U != 0U || inter % 2U != 0U) return windows;
    const hy::RowWindow gu_window = hy::even_rows(inter, rank, 2U);
    const hy::RowWindow down_window = hy::even_rows(hidden, rank, 2U);
    for (const auto& site : sites) {
        if (!site.bound || site.role != hy::Role::shared_expert) continue;
        for (unsigned l = first; l < end; ++l) {
            const auto prefix = "blk." + std::to_string(l) + ".";
            if (!site.tensor.starts_with(prefix)) continue;
            const auto name = std::string_view(site.tensor).substr(prefix.size());
            if (name == "ffn_gate_shexp.weight" || name == "ffn_up_shexp.weight") windows.emplace(site.tensor, gu_window);
            else if (name == "ffn_down_shexp.weight") windows.emplace(site.tensor, down_window);
            break;
        }
    }
    return windows;
}

// Optional row-count threshold for STRIX_DS41_ROT_LUT_DENSE6 (STRIX_DS41_ROT_LUT_DENSE6_MAX_ROWS):
// 0 / unset = all decode step widths (rows_valu up to 8 rows, tile_iu8 above); N > 0 = rot-lut6 for R <= N and
// resident incumbent weights for R > N.
[[nodiscard]] inline unsigned batch_dense6_max_rows(const char* raw_env) {
    if (raw_env == nullptr || *raw_env == '\0') return 0U;
    const std::string_view text(raw_env);
    unsigned value = 0U;
    const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || ptr != text.data() + text.size())
        throw std::invalid_argument("STRIX_DS41_ROT_LUT_DENSE6_MAX_ROWS: expected a non-negative integer");
    return value;
}

[[nodiscard]] constexpr bool batch_dense6_admits_rows(unsigned rows, unsigned max_rows) noexcept {
    return rows != 0U && (max_rows == 0U || rows <= max_rows);
}


// Partition of a replaced layer's routed banks across ranks:
// - expert_parallel (EP): each rank owns whole experts [expert_first, expert_end) at full expert_width.
// - expert_tp (STRIX_DS41_EXPERT_TP=1): each rank owns all experts [0, experts) on its contiguous intermediate slice
//   [inter_first, inter_first + inter_width) where inter_width = expert_width / world is a multiple of kGroup (64).
//   For DS41 TP2 (I = 2304, world = 2): inter_width = 1152 = 18 * 64, an exact group multiple with no half-block split.
enum class RoutedPartition : std::uint8_t { expert_parallel, expert_tp };

template <class Shape>
struct BasicRoutedGeometry {
    Shape wide{}, down{};
    unsigned expert_first = 0, expert_end = 0;
    unsigned inter_first = 0, inter_width = 0;
    RoutedPartition partition = RoutedPartition::expert_parallel;
    [[nodiscard]] constexpr bool valid() const noexcept { return wide.bytes() != 0U && down.bytes() != 0U; }
    [[nodiscard]] constexpr bool is_expert_tp() const noexcept { return partition == RoutedPartition::expert_tp; }
    [[nodiscard]] constexpr unsigned experts() const noexcept { return expert_end > expert_first ? expert_end - expert_first : 0U; }
    [[nodiscard]] constexpr unsigned inter_first_group() const noexcept { return inter_first / core::rot_lut_pair::kGroup; }
    [[nodiscard]] constexpr unsigned inter_groups() const noexcept { return inter_width / core::rot_lut_pair::kGroup; }
    [[nodiscard]] constexpr std::uint64_t bank_bytes() const noexcept { return 2ULL * wide.bytes() + down.bytes(); }
};
using RoutedGeometry325 = BasicRoutedGeometry<core::rot_lut325::Shape>;
using RoutedGeometry275 = BasicRoutedGeometry<core::rot_lut275::Shape>;
using RoutedGeometry225 = BasicRoutedGeometry<core::rot_lut225::Shape>;

// EP rank bank geometry: whole experts [expert_first, expert_end) at full expert_width.
template <class Shape>
[[nodiscard]] constexpr BasicRoutedGeometry<Shape> routed_geometry(unsigned hidden, unsigned expert_width, unsigned expert_first,
                                                                   unsigned expert_end) noexcept {
    if (expert_end <= expert_first) return {};
    const unsigned count = expert_end - expert_first;
    const Shape wide{expert_width, hidden, count}, down{hidden, expert_width, count};
    if (wide.bytes() == 0U || down.bytes() == 0U) return {};
    return {wide, down, expert_first, expert_end, 0U, expert_width, RoutedPartition::expert_parallel};
}

// Expert-TP rank bank geometry (STRIX_DS41_EXPERT_TP=1): all `experts` experts on this rank's intermediate slice
// [rank * (expert_width / world), (rank + 1) * (expert_width / world)). gate / up keep rows [inter_first, +inter_width);
// down keeps input groups [inter_first / 64, +inter_width / 64).
template <class Shape>
[[nodiscard]] constexpr BasicRoutedGeometry<Shape> routed_geometry_tp(unsigned hidden, unsigned expert_width, unsigned experts,
                                                                      unsigned world, unsigned rank) noexcept {
    if (world == 0U || rank >= world || experts == 0U || expert_width == 0U || expert_width % world != 0U) return {};
    const unsigned slice = expert_width / world;
    if (slice % core::rot_lut_pair::kGroup != 0U) return {};
    const Shape wide{slice, hidden, experts}, down{hidden, slice, experts};
    if (wide.bytes() == 0U || down.bytes() == 0U) return {};
    return {wide, down, 0U, experts, rank * slice, slice, RoutedPartition::expert_tp};
}

// Unified rank bank geometry for either EP or Expert-TP. When expert_tp is true, expert_first / expert_end (which
// batch_forward_load sets to [0, experts) under STRIX_DS41_EXPERT_TP=1) map to the TP slice across `world` ranks.
template <class Shape>
[[nodiscard]] constexpr BasicRoutedGeometry<Shape> routed_geometry(unsigned hidden, unsigned expert_width, unsigned experts,
                                                                   unsigned expert_first, unsigned expert_end, unsigned world,
                                                                   unsigned rank, bool expert_tp) noexcept {
    if (expert_tp) return routed_geometry_tp<Shape>(hidden, expert_width, experts, world, rank);
    if (expert_end > experts) return {};
    return routed_geometry<Shape>(hidden, expert_width, expert_first, expert_end);
}

// Slice one checkpoint-shaped expert matrix (matrix 0 gate / 1 up / 2 down) into one expert slot of the rank's bank
// described by `geometry`. Handles both EP (full width) and Expert-TP (output rows of gate/up, input groups of down).
template <class View, class Shape>
inline void slice_routed_matrix(View matrix, const BasicRoutedGeometry<Shape>& geometry, unsigned matrix_kind,
                                std::span<std::uint8_t> out) {
    if (!geometry.valid() || matrix_kind >= kRoutedMatrices)
        throw std::invalid_argument("ds41 routed slice: invalid geometry or matrix kind");
    const bool wide = matrix_kind != 2U;
    const Shape bank = wide ? geometry.wide : geometry.down;
    if constexpr (std::is_same_v<Shape, core::rot_lut325::Shape>) {
        if (wide) core::rot_lut325::window(matrix, 0U, geometry.inter_first, geometry.inter_width, 0U, bank.groups(), bank, out);
        else core::rot_lut325::window(matrix, 0U, 0U, bank.rows, geometry.inter_first_group(), geometry.inter_groups(), bank, out);
    } else if constexpr (std::is_same_v<Shape, core::rot_lut275::Shape>) {
        if (wide) core::rot_lut275::window(matrix, 0U, geometry.inter_first, geometry.inter_width, 0U, bank.groups(), bank, out);
        else core::rot_lut275::window(matrix, 0U, 0U, bank.rows, geometry.inter_first_group(), geometry.inter_groups(), bank, out);
    } else {
        if (wide) core::rot_lut225::window(matrix, 0U, geometry.inter_first, geometry.inter_width, 0U, bank.groups(), bank, out);
        else core::rot_lut225::window(matrix, 0U, 0U, bank.rows, geometry.inter_first_group(), geometry.inter_groups(), bank, out);
    }
}

// Byte sizes of one replaced layer's resident rank banks for a given LayerPairWidths (gate/up may differ from down).
struct RoutedLayerBytes {
    std::uint64_t gate = 0, up = 0, down = 0;
    [[nodiscard]] constexpr std::uint64_t total() const noexcept { return gate + up + down; }
    [[nodiscard]] constexpr std::uint64_t max_bank() const noexcept { return gate >= down ? gate : down; }
    [[nodiscard]] constexpr bool valid() const noexcept { return gate != 0U && up != 0U && down != 0U; }
};
[[nodiscard]] constexpr RoutedLayerBytes routed_layer_bytes(hy::LayerPairWidths w, unsigned hidden, unsigned expert_width,
                                                            unsigned experts, unsigned expert_first, unsigned expert_end,
                                                            unsigned world, unsigned rank, bool expert_tp) noexcept {
    const auto wide_of = [&](unsigned bits) -> std::uint64_t {
        if (bits == hy::kRoutedBits)
            return routed_geometry<core::rot_lut325::Shape>(hidden, expert_width, experts, expert_first, expert_end, world, rank, expert_tp)
                .wide.bytes();
        if (bits == hy::kRouted275Bits)
            return routed_geometry<core::rot_lut275::Shape>(hidden, expert_width, experts, expert_first, expert_end, world, rank, expert_tp)
                .wide.bytes();
        if (bits == hy::kRouted225Bits)
            return routed_geometry<core::rot_lut225::Shape>(hidden, expert_width, experts, expert_first, expert_end, world, rank, expert_tp)
                .wide.bytes();
        return 0U;
    };
    const auto down_of = [&](unsigned bits) -> std::uint64_t {
        if (bits == hy::kRoutedBits)
            return routed_geometry<core::rot_lut325::Shape>(hidden, expert_width, experts, expert_first, expert_end, world, rank, expert_tp)
                .down.bytes();
        if (bits == hy::kRouted275Bits)
            return routed_geometry<core::rot_lut275::Shape>(hidden, expert_width, experts, expert_first, expert_end, world, rank, expert_tp)
                .down.bytes();
        if (bits == hy::kRouted225Bits)
            return routed_geometry<core::rot_lut225::Shape>(hidden, expert_width, experts, expert_first, expert_end, world, rank, expert_tp)
                .down.bytes();
        return 0U;
    };
    const std::uint64_t wb = wide_of(w.gate_up), db = down_of(w.down);
    if (wb == 0U || db == 0U) return {};
    return {wb, wb, db};
}

// Layer index of a rank-3 GGUF routed expert bank tensor ("blk.L.ffn_{gate,up,down}_exps.weight"), or nullopt.
[[nodiscard]] constexpr std::optional<unsigned> parse_gguf_routed_bank_layer(std::string_view tensor) noexcept {
    if (!tensor.starts_with("blk.")) return std::nullopt;
    std::string_view rest = tensor.substr(4U);
    const auto dot1 = rest.find('.');
    if (dot1 == std::string_view::npos) return std::nullopt;
    unsigned layer = 0U;
    if (!detail::number(rest.substr(0U, dot1), layer)) return std::nullopt;
    rest.remove_prefix(dot1 + 1U);
    const auto dot2 = rest.find('.');
    if (dot2 == std::string_view::npos) return std::nullopt;
    unsigned matrix = 0U;
    if (!detail::matrix_of(rest.substr(0U, dot2), kRoutedBankNames, matrix)) return std::nullopt;
    if (rest.substr(dot2 + 1U) != "weight") return std::nullopt;
    return layer;
}

[[nodiscard]] inline bool routed_plan_skips_gguf_bank(const hy::RoutedPlan& plan, std::string_view tensor) noexcept {
    if (plan.replaced == 0U) return false;
    const auto layer = parse_gguf_routed_bank_layer(tensor);
    return layer.has_value() && plan.replaces(*layer);
}

// The live mask comes from loaded banks. The capacity probe uses the same predicate with the admitted plan.
[[nodiscard]] inline bool skip_prefill_weight(const std::vector<bool>& layers, bool shared_head, std::string_view name) noexcept {
    if (name == "output.weight") return shared_head;
    const auto layer = parse_gguf_routed_bank_layer(name);
    return layer && *layer < layers.size() && layers[*layer];
}

[[nodiscard]] constexpr std::size_t routed_max_plan_groups(unsigned max_rows, unsigned top_k, unsigned bank_experts) noexcept {
    const std::size_t max_pairs = std::size_t{max_rows} * top_k;
    if (max_pairs == 0U || bank_experts == 0U) return 0U;
    const std::size_t tiled = std::size_t{bank_experts} + max_pairs / 32U;
    return (max_pairs < tiled ? max_pairs : tiled) + 1U;
}

[[nodiscard]] constexpr std::uint64_t routed_workspace_bytes(unsigned max_rows, unsigned top_k, unsigned hidden,
                                                             unsigned inter, unsigned bank_experts) noexcept {
    if (max_rows == 0U || top_k == 0U || hidden == 0U || inter == 0U || bank_experts == 0U ||
        hidden % core::rot_lut_pair::kGroup != 0U || inter % core::rot_lut_pair::kGroup != 0U)
        return 0U;
    const std::uint64_t pairs = std::uint64_t{max_rows} * top_k;
    const std::uint64_t groups_cap = routed_max_plan_groups(max_rows, top_k, bank_experts);
    std::uint64_t bytes = 0U;
    bytes += std::uint64_t{max_rows} * hidden * sizeof(std::int8_t);                               // x_codes
    bytes += std::uint64_t{max_rows} * (hidden / core::rot_lut_pair::kGroup) * sizeof(float);      // x_steps
    if (inter > hidden) bytes += pairs * inter * sizeof(float);  // otherwise gate/up borrows raw slots
    bytes += pairs * inter * sizeof(std::int8_t);                                                  // a_codes
    bytes += pairs * (inter / core::rot_lut_pair::kGroup) * sizeof(float);                         // a_steps
    bytes += (1U + groups_cap + (groups_cap + 1U) + 2U * pairs) * sizeof(std::uint32_t);           // compact plan
    return bytes;
}

[[nodiscard]] inline std::uint64_t routed_planned_device_bytes(const hy::RoutedPlan& plan, unsigned first_layer, unsigned layers,
                                                               unsigned hidden, unsigned expert_width, unsigned experts,
                                                               unsigned expert_first, unsigned expert_end, unsigned world,
                                                               unsigned rank, bool expert_tp, unsigned max_rows,
                                                               unsigned top_k) noexcept {
    if (plan.replaced == 0U || first_layer >= layers) return 0U;
    std::uint64_t banks = 0U;
    unsigned active = 0U;
    for (unsigned l = first_layer; l < layers; ++l) {
        if (!plan.replaces(l)) continue;
        const auto rb = routed_layer_bytes(plan.layer_widths(l), hidden, expert_width, experts, expert_first, expert_end,
                                           world, rank, expert_tp);
        if (!rb.valid()) return 0U;
        banks += rb.total();
        ++active;
    }
    if (active == 0U) return 0U;
    const unsigned inter = expert_tp ? (expert_width / world) : expert_width;
    const unsigned bank_experts = expert_tp ? experts : (expert_end > expert_first ? expert_end - expert_first : 0U);
    return banks + routed_workspace_bytes(max_rows, top_k, hidden, inter, bank_experts);
}

// Deterministic identity suffix for pair agreement and prefix-cache separation; empty when no active layer is replaced.
[[nodiscard]] inline std::string routed_identity_suffix(const hy::RoutedPlan& plan, unsigned first_layer, unsigned layers,
                                                        std::string_view pack_content_hex, bool expert_tp) {
    if (plan.replaced == 0U || first_layer >= layers) return {};
    std::uint64_t mask = 0U;
    std::uint32_t h = 0x52343131U;
    unsigned active = 0U;
    for (unsigned l = first_layer; l < layers; ++l) {
        if (!plan.replaces(l)) continue;
        ++active;
        if (l < 64U) mask |= (std::uint64_t{1U} << l);
        const auto lw = plan.layer_widths(l);
        h = (h ^ l) * 16777619U;
        h = (h ^ lw.gate_up) * 16777619U;
        h = (h ^ lw.down) * 16777619U;
    }
    if (active == 0U) return {};
    h = (h ^ (expert_tp ? 1U : 0U)) * 16777619U;
    static constexpr char hex[] = "0123456789abcdef";
    std::string out = ";routed=" + std::string(pack_content_hex) + ":n" + std::to_string(active) + ":m";
    for (int shift = 60; shift >= 0; shift -= 4) out.push_back(hex[(mask >> static_cast<unsigned>(shift)) & 15U]);
    out += ":w";
    for (int shift = 28; shift >= 0; shift -= 4) out.push_back(hex[(h >> static_cast<unsigned>(shift)) & 15U]);
    out += expert_tp ? ":tp" : ":ep";
    return out;
}

// Which layers the pack replaces (the shared rule, this family's names). Every layer [0, layers) of the target is a
// MoE layer; a layer is replaced when every expert x 3 routed matrices of the model is a bound pair site of the
// checkpoint shape, with gate/up sharing one pair width and down using either admitted pair width. A rank reads its own
// experts (or TP slice) of a replaced layer and no incumbent bank of it.
using hy::RoutedPlan;
[[nodiscard]] inline RoutedPlan plan_routed(std::span<const hy::AdmittedSite> sites, unsigned layers, unsigned experts, unsigned hidden,
                                            unsigned expert_width) {
    hy::RoutedRule rule;
    rule.experts = experts;
    rule.hidden = hidden;
    rule.expert_width = expert_width;
    rule.lut275 = true;
    rule.lut225 = true;
    rule.incumbent = "their incumbent storage";
    return hy::plan_routed(sites, rule, parse_routed, [&](unsigned layer) -> std::string {
        return layer < layers ? std::string{} : std::string("the layer is not a layer of the target");
    });
}

// ---- host reference of the routed window on pair banks -----------------------------------------------------------------------
// raw[slot][0, hidden) = L(down, e, A8(swiglu_clamped(L(gate, e, A8(x[r])), L(up, e, A8(x[r])), limit))) for slot =
// r * top_k + k and e = ids[slot], an expert index of the bank. L is the format's integer evaluation (gemv_a8), A8 the
// shared input stage (rot_lut_pair::stage_a8), the activation the family's declared clamped SwiGLU in FP32. x is
// [rows][hidden]; the route weights and the ordered combine with the shared expert stay the family's own step, as
// with every other routed storage. This is what the device sequence stage_a8, swiglu_clamped_a8, stage_a8, project_a8
// computes, bit for bit.
namespace detail {
template <class WideFormat, class DownFormat, class WideView, class DownView>
void routed_reference(WideView gate, WideView up, DownView down, std::span<const float> x, unsigned rows, std::span<const std::uint32_t> ids,
                      unsigned top_k, float limit, std::span<float> raw) {
    const auto wide = gate.shape();
    const auto narrow = down.shape();
    const unsigned hidden = wide.columns, width = wide.rows;
    if (wide.bytes() == 0U || narrow.bytes() == 0U || !(up.shape() == wide) || narrow.rows != hidden || narrow.columns != width ||
        narrow.experts != wide.experts || rows == 0U || top_k == 0U || x.size() != std::size_t{rows} * hidden ||
        ids.size() != std::size_t{rows} * top_k || raw.size() != ids.size() * hidden)
        throw std::invalid_argument("ds41 routed pair reference: shapes do not agree");
    for (const auto id : ids)
        if (id >= wide.experts) throw std::out_of_range("ds41 routed pair reference: expert outside the bank");
    const unsigned in_groups = hidden / core::rot_lut_pair::kGroup, act_groups = width / core::rot_lut_pair::kGroup;
    std::vector<std::int8_t> codes(x.size()), act_codes(width);
    std::vector<float> steps(std::size_t{rows} * in_groups), act_steps(act_groups), g(width), u(width);
    core::rot_lut_pair::stage_a8(x, hidden, codes, steps);
    for (std::size_t slot = 0; slot < ids.size(); ++slot) {
        const std::size_t r = slot / top_k;
        const auto row_codes = std::span<const std::int8_t>(codes).subspan(r * hidden, hidden);
        const auto row_steps = std::span<const float>(steps).subspan(r * in_groups, in_groups);
        WideFormat::gemv_a8(gate, row_codes, row_steps, g, ids[slot]);
        WideFormat::gemv_a8(up, row_codes, row_steps, u, ids[slot]);
        for (unsigned n = 0; n < width; ++n) g[n] = moe::declared_math::swiglu_clamped(g[n], u[n], limit);
        core::rot_lut_pair::stage_a8(g, width, act_codes, act_steps);
        DownFormat::gemv_a8(down, act_codes, act_steps, raw.subspan(slot * hidden, hidden), ids[slot]);
    }
}
struct Walk325 {
    static void gemv_a8(core::rot_lut325::View m, std::span<const std::int8_t> codes, std::span<const float> steps, std::span<float> out,
                        unsigned expert) {
        core::rot_lut325::gemv_a8(m, codes, steps, 1U, out, expert);
    }
};
struct Walk275 {
    static void gemv_a8(core::rot_lut275::View m, std::span<const std::int8_t> codes, std::span<const float> steps, std::span<float> out,
                        unsigned expert) {
        core::rot_lut275::gemv_a8(m, codes, steps, 1U, out, expert);
    }
};
struct Walk225 {
    static void gemv_a8(core::rot_lut225::View m, std::span<const std::int8_t> codes, std::span<const float> steps, std::span<float> out,
                        unsigned expert) {
        core::rot_lut225::gemv_a8(m, codes, steps, 1U, out, expert);
    }
};
}  // namespace detail

inline void routed_reference(core::rot_lut325::View gate, core::rot_lut325::View up, core::rot_lut325::View down, std::span<const float> x,
                             unsigned rows, std::span<const std::uint32_t> ids, unsigned top_k, float limit, std::span<float> raw) {
    detail::routed_reference<detail::Walk325, detail::Walk325>(gate, up, down, x, rows, ids, top_k, limit, raw);
}
inline void routed_reference(core::rot_lut275::View gate, core::rot_lut275::View up, core::rot_lut275::View down, std::span<const float> x,
                             unsigned rows, std::span<const std::uint32_t> ids, unsigned top_k, float limit, std::span<float> raw) {
    detail::routed_reference<detail::Walk275, detail::Walk275>(gate, up, down, x, rows, ids, top_k, limit, raw);
}
inline void routed_reference(core::rot_lut225::View gate, core::rot_lut225::View up, core::rot_lut225::View down, std::span<const float> x,
                             unsigned rows, std::span<const std::uint32_t> ids, unsigned top_k, float limit, std::span<float> raw) {
    detail::routed_reference<detail::Walk225, detail::Walk225>(gate, up, down, x, rows, ids, top_k, limit, raw);
}
inline void routed_reference(core::rot_lut275::View gate, core::rot_lut275::View up, core::rot_lut325::View down, std::span<const float> x,
                             unsigned rows, std::span<const std::uint32_t> ids, unsigned top_k, float limit, std::span<float> raw) {
    detail::routed_reference<detail::Walk275, detail::Walk325>(gate, up, down, x, rows, ids, top_k, limit, raw);
}
inline void routed_reference(core::rot_lut325::View gate, core::rot_lut325::View up, core::rot_lut275::View down, std::span<const float> x,
                             unsigned rows, std::span<const std::uint32_t> ids, unsigned top_k, float limit, std::span<float> raw) {
    detail::routed_reference<detail::Walk325, detail::Walk275>(gate, up, down, x, rows, ids, top_k, limit, raw);
}
inline void routed_reference(core::rot_lut225::View gate, core::rot_lut225::View up, core::rot_lut275::View down, std::span<const float> x,
                             unsigned rows, std::span<const std::uint32_t> ids, unsigned top_k, float limit, std::span<float> raw) {
    detail::routed_reference<detail::Walk225, detail::Walk275>(gate, up, down, x, rows, ids, top_k, limit, raw);
}
inline void routed_reference(core::rot_lut275::View gate, core::rot_lut275::View up, core::rot_lut225::View down, std::span<const float> x,
                             unsigned rows, std::span<const std::uint32_t> ids, unsigned top_k, float limit, std::span<float> raw) {
    detail::routed_reference<detail::Walk275, detail::Walk225>(gate, up, down, x, rows, ids, top_k, limit, raw);
}
inline void routed_reference(core::rot_lut225::View gate, core::rot_lut225::View up, core::rot_lut325::View down, std::span<const float> x,
                             unsigned rows, std::span<const std::uint32_t> ids, unsigned top_k, float limit, std::span<float> raw) {
    detail::routed_reference<detail::Walk225, detail::Walk325>(gate, up, down, x, rows, ids, top_k, limit, raw);
}
inline void routed_reference(core::rot_lut325::View gate, core::rot_lut325::View up, core::rot_lut225::View down, std::span<const float> x,
                             unsigned rows, std::span<const std::uint32_t> ids, unsigned top_k, float limit, std::span<float> raw) {
    detail::routed_reference<detail::Walk325, detail::Walk225>(gate, up, down, x, rows, ids, top_k, limit, raw);
}

}  // namespace strix::ds41::hybrid_rot_lut
