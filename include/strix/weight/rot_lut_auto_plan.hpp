#pragma once
// The plan of a one-command rot-lut pack (strix-rot-lut-pack-build --auto): every matrix of a checkpoint a tensor
// naming map places in a stage class, with the bit width of its class. Host side, any model and container
// (safetensors, GGUF, a checkpoint directory or its index, EXL3 trellis linears: strix/weight/pack_source.hpp).
//
//   mix "s2"      routed gate/up 275 except first two and last six layers, other routed 325, remaining matrices 6
//   mix "4+6"     routed expert banks 4-bit, dense projections and the vocabulary head 6-bit (rot-lut4+6-g32-v1)
//   mix "325+6"   routed expert banks rot-lut325 (3.25-bit), dense projections and the vocabulary head 6-bit
//   mix "275+6"   routed expert banks rot-lut275 (2.75-bit), dense projections and the vocabulary head 6-bit
//   mix "225+6"   routed expert banks rot-lut225 (2.25-bit), dense projections and the vocabulary head 6-bit
//   mix "6"       every matrix 6-bit (rot-lut6-g32-v1, the FAST candidate)
//   mix "4"       every matrix 4-bit (rot-lut4-g32-v1)
//
// The naming map is the family's (strix/weight/rot_lut_family.hpp Classifier), so the pack names exactly what that
// family's binding admits. generic_stage() is the map for a checkpoint without a family adapter: the common GGUF and
// safetensors layer names. dflash_stage() is the block drafter's (fc.weight and the seven linears of a layer).
// A rank-3 GGUF bank a map classes as routed is planned as its BANK#EXPERT entries (one matrix per expert). A tensor
// the coder cannot take (an input width that is not a multiple of 256, a source encoding with no matrix reader) is
// listed in Plan::skipped with the reader's reason and stays on the checkpoint's weights: nothing is dropped in
// silence. A plan built here is plain (no calibration statistics): it is a starting point that still has to pass its
// gate, not a qualified placement (docs/formats/rot-lut.md "Placement guidance").
// Home: shared (backend-neutral pack building).
#include "strix/spec/dflash/linears.hpp"
#include "strix/weight/hybrid_rot_lut_overlay.hpp"
#include "strix/weight/pack_source.hpp"
#include "strix/weight/rot_lut_family.hpp"
#include "strix/weight/rot_lut_pack.hpp"
#include "strix/weight/rot_lut_sensitivity.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::weight::rot_lut::auto_plan {

enum class Mix : std::uint8_t { lut4_6, lut325_6, lut275_6, lut225_6, lut6, lut4, s2, sensitivity };
[[nodiscard]] constexpr std::optional<Mix> parse_mix(std::string_view text) noexcept {
    if (text == "sensitivity") return Mix::sensitivity;
    if (text == "s2" || text == "s2+6") return Mix::s2;
    if (text == "4+6" || text == "6+4" || text == "mixed") return Mix::lut4_6;
    if (text == "325+6" || text == "6+325" || text == "pair+6") return Mix::lut325_6;
    if (text == "275+6" || text == "6+275") return Mix::lut275_6;
    if (text == "225+6" || text == "6+225") return Mix::lut225_6;
    if (text == "6") return Mix::lut6;
    if (text == "4") return Mix::lut4;
    return std::nullopt;
}
[[nodiscard]] constexpr std::string_view mix_name(Mix mix) noexcept {
    if (mix == Mix::sensitivity) return "sensitivity";
    if (mix == Mix::s2) return "s2";
    return mix == Mix::lut4_6   ? "4+6"
         : mix == Mix::lut325_6 ? "325+6"
         : mix == Mix::lut275_6 ? "275+6"
         : mix == Mix::lut225_6 ? "225+6"
         : mix == Mix::lut6     ? "6"
                                : "4";
}
[[nodiscard]] constexpr std::optional<unsigned> layer_of(std::string_view tensor) noexcept {
    for (const std::string_view prefix : {"blk.", "layers.", "model.layers."}) {
        if (!tensor.starts_with(prefix)) continue;
        tensor.remove_prefix(prefix.size());
        const auto dot = tensor.find('.');
        if (dot == std::string_view::npos || dot == 0 || dot > 9) return std::nullopt;
        unsigned layer = 0;
        for (const char c : tensor.substr(0, dot)) {
            if (c < '0' || c > '9') return std::nullopt;
            layer = layer * 10U + static_cast<unsigned>(c - '0');
        }
        return layer;
    }
    return std::nullopt;
}

[[nodiscard]] constexpr unsigned bits_of(Mix mix, family::Stage stage, std::string_view tensor = {},
                                         unsigned layers = 0) noexcept {
    if (mix == Mix::s2 || mix == Mix::sensitivity) {
        if (stage != family::Stage::moe) return 6U;
        const auto layer = layer_of(tensor);
        if (!layer || *layer < 2U || *layer + 6U >= layers) return kPairBits;
        const bool gate_up = tensor.find(".ffn_gate_exps.") != tensor.npos || tensor.find(".ffn_up_exps.") != tensor.npos ||
                             tensor.find(".gate_proj.") != tensor.npos || tensor.find(".up_proj.") != tensor.npos ||
                             tensor.ends_with(".w1.weight") || tensor.ends_with(".w3.weight") ||
                             tensor.ends_with(".w1") || tensor.ends_with(".w3") || tensor.ends_with(".w13_weight");
        return gate_up ? kPair275Bits : kPairBits;
    }
    if (mix == Mix::lut6) return 6U;
    if (mix == Mix::lut4) return 4U;
    if (mix == Mix::lut325_6) return stage == family::Stage::moe ? kPairBits : 6U;
    if (mix == Mix::lut275_6) return stage == family::Stage::moe ? kPair275Bits : 6U;
    if (mix == Mix::lut225_6) return stage == family::Stage::moe ? kPair225Bits : 6U;
    return stage == family::Stage::moe ? 4U : 6U;
}

namespace detail {
[[nodiscard]] constexpr std::string_view leaf_of(std::string_view tensor) noexcept {
    // The last two dot components: "q_proj.weight" of "model.layers.3.self_attn.q_proj.weight".
    const auto last = tensor.rfind('.');
    if (last == std::string_view::npos || last == 0U) return tensor;
    const auto before = tensor.rfind('.', last - 1U);
    return before == std::string_view::npos ? tensor : tensor.substr(before + 1U);
}
[[nodiscard]] constexpr bool one_of(std::string_view value, std::initializer_list<std::string_view> list) noexcept {
    for (const auto item : list)
        if (value == item) return true;
    return false;
}
}  // namespace detail

// The naming map of a checkpoint without a family adapter. Lookups (token embeddings), norms, biases, routers,
// scale planes and the drafter's candidate selector have no stage.
[[nodiscard]] constexpr std::optional<family::Stage> generic_stage(std::string_view tensor) noexcept {
    using family::Stage;
    constexpr auto has = [](std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; };
    if (!tensor.ends_with("weight")) return std::nullopt;
    const auto leaf = detail::leaf_of(tensor);
    if (tensor == "output.weight" || tensor == "lm_head.weight" || leaf == "lm_head.weight" || leaf == "unembed.weight")
        return Stage::head;
    if (has(tensor, "candidate_selector.") || has(tensor, "embed") || has(tensor, "norm") || tensor.ends_with("_inp.weight") ||
        has(tensor, "router"))
        return std::nullopt;
    // Routed banks: GGUF blk.N.ffn_*_exps.weight, safetensors ...experts.w13_weight / ...experts.N.up_proj.weight.
    if (leaf.ends_with("_exps.weight") || has(tensor, ".experts.")) return Stage::moe;
    if (tensor.starts_with("blk.") &&
        detail::one_of(leaf, {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight",
                        "ffn_up.weight", "ffn_down.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                        "ffn_down_shexp.weight"}))
        return Stage::dense;
    if (detail::one_of(leaf, {"q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "gate_proj.weight",
                              "up_proj.weight", "down_proj.weight", "fc.weight"}))
        return Stage::dense;
    return std::nullopt;
}

// The block drafter's naming map: fc.weight and layers.N.<linear> (the drafter's own names, strix/spec/dflash/linears.hpp).
inline constexpr const auto& kDflashLinears = spec::dflash::kLayerLinearNames;
// The layer of a drafter linear, or no value.
[[nodiscard]] constexpr std::optional<std::uint32_t> dflash_layer(std::string_view tensor) noexcept {
    constexpr std::string_view prefix = "layers.";
    if (!tensor.starts_with(prefix)) return std::nullopt;
    const auto layer = layer_of(tensor);
    if (!layer) return std::nullopt;
    const auto dot = tensor.find('.', prefix.size());
    for (const auto linear : kDflashLinears)
        if (tensor.substr(dot + 1U) == linear) return layer;
    return std::nullopt;
}
[[nodiscard]] constexpr std::optional<family::Stage> dflash_stage(std::string_view tensor) noexcept {
    if (tensor == "fc.weight" || dflash_layer(tensor)) return family::Stage::dense;
    return std::nullopt;
}

struct Line {
    std::string tensor;  // the pack entry name (BANK#EXPERT for an expert of a bank)
    unsigned bits = 0;
    std::string role;    // pack entry role label (head | dense | shared-expert | drafter | routed-expert | expert)
    family::Stage stage = family::Stage::dense;
    std::uint64_t rows = 0, columns = 0;
    std::string input{}, cone{};  // filled by the builder for --print-plan after matching moments
};
struct Classification {
    family::Stage stage = family::Stage::dense;
    std::string role;  // pack entry role label; empty defaults to head | dense | expert by stage
};
using RoleClassifier = std::function<std::optional<Classification>(std::string_view)>;

// Maps a hybrid sidecar overlay role (strix/weight/hybrid_rot_lut_overlay.hpp) to its auto-plan stage class (for bit
// width selection) and its exact overlay pack role label (preserving shared-expert, drafter and routed-expert so
// Overlay::open admits the generated pack).
[[nodiscard]] inline std::optional<Classification> hybrid_classification(hybrid_rot_lut::Role role) {
    namespace hy = hybrid_rot_lut;
    if (role == hy::Role::head) return Classification{family::Stage::head, std::string(hy::role_name(role))};
    if (role == hy::Role::routed_expert) return Classification{family::Stage::moe, std::string(hy::role_name(role))};
    if (role == hy::Role::dense || role == hy::Role::shared_expert || role == hy::Role::drafter)
        return Classification{family::Stage::dense, std::string(hy::role_name(role))};
    return std::nullopt;
}
struct Skipped {
    std::string tensor, reason;
};
struct Plan {
    std::vector<Line> lines;       // head first, then dense, then routed: the order of the pack entries
    std::vector<Skipped> skipped;  // classed by the naming map, not coded
    std::array<std::size_t, family::kStages> by_stage{};
    std::uint64_t weights = 0;
    [[nodiscard]] bool empty() const noexcept { return lines.empty(); }
    // The estimate of the pack's payload (row scales and tiles), exact for the planned shapes.
    std::uint64_t payload_bytes = 0;
};

struct Options {
    Mix mix = Mix::lut4_6;
    // The block drafter's admission replaces a layer whole (all seven linears) or not at all: a layer with a linear
    // the coder cannot take is skipped whole.
    bool whole_dflash_layers = false;
    // Optional sensitivity table used when mix == Mix::sensitivity (falls back to s2 for unmatched matrices).
    const sensitivity::SensitivityTable* sensitivity_table = nullptr;
    // Allowed bit widths when quantizing sensitivity target_bpw values (defaults to {225, 275, 325, 4, 6}).
    std::vector<unsigned> allowed_widths{};
};

// The plan of `checkpoint` under `classify`. Index and header reads only: no payload is decoded.
[[nodiscard]] inline Plan make(const PackCheckpoint& checkpoint, const RoleClassifier& classify, const Options& options = {}) {
    Plan out;
    if (!classify) return out;
    const auto default_role = [](family::Stage stage) -> std::string {
        return stage == family::Stage::head ? "head" : stage == family::Stage::dense ? "dense" : "expert";
    };
    const auto payload_bytes_of = [](unsigned bits, std::uint64_t rows, std::uint64_t columns) -> std::uint64_t {
        if (pair_width(bits)) return pair_payload_bytes(bits, rows, columns);
        std::uint64_t bytes = 0;
        return rot_lut_payload_bytes(storage_of(bits), rows, columns, bytes) ? bytes : 0U;
    };
    std::array<std::vector<Line>, family::kStages> staged;
    unsigned layers = 0;
    if (options.mix == Mix::s2 || options.mix == Mix::sensitivity)
        for (const auto& tensor : checkpoint.tensors())
            if (const auto layer = layer_of(tensor.name)) layers = std::max(layers, *layer + 1U);
    const std::span<const unsigned> allowed =
        options.allowed_widths.empty() ? std::span<const unsigned>(sensitivity::kDefaultAllowedWidths)
                                       : std::span<const unsigned>(options.allowed_widths);
    const auto admit = [&](const std::string& entry, const Classification& classified, std::string_view listed) {
        PackMatrixSource source;
        if (const auto status = resolve_pack_matrix(checkpoint, entry, source); !status) {
            out.skipped.push_back({std::string(listed), status.detail});
            return false;
        }
        unsigned bits = bits_of(options.mix, classified.stage, listed, layers);
        if (options.mix == Mix::sensitivity && options.sensitivity_table != nullptr) {
            if (const auto override_bits = options.sensitivity_table->bits_for(entry, listed, allowed, layer_of(listed))) {
                if (std::find(allowed.begin(), allowed.end(), *override_bits) == allowed.end() ||
                    (!pair_width(*override_bits) && *override_bits != 4U && *override_bits != 6U))
                    throw std::invalid_argument("unsupported sensitivity width for " + entry);
                bits = *override_bits;
            }
        }
        std::uint64_t bytes = 0;
        if (pair_width(bits)) {
            if (source.rows > UINT32_MAX || source.columns > UINT32_MAX) {
                out.skipped.push_back({std::string(listed), "rows and columns must fit uint32 for " + std::string(pair_name(bits))});
                return false;
            }
            bytes = pair_payload_bytes(bits, source.rows, source.columns);
            if (bytes == 0U) {
                out.skipped.push_back({std::string(listed),
                                       std::string(pair_name(bits)) + " needs complete 64-column groups and complete tiles"});
                return false;
            }
        } else if (const auto status = rot_lut_payload_bytes(storage_of(bits), source.rows, source.columns, bytes); !status) {
            out.skipped.push_back({std::string(listed), status.detail});
            return false;
        }
        const std::string role = classified.role.empty() ? default_role(classified.stage) : classified.role;
        staged[static_cast<std::size_t>(classified.stage)].push_back(
            {entry, bits, role, classified.stage, source.rows, source.columns});
        out.payload_bytes += bytes;
        out.weights += std::uint64_t{source.rows} * source.columns;
        return true;
    };
    for (const auto& tensor : checkpoint.tensors()) {
        // An EXL3 linear is indexed by its trellis plane and classed by the weight it stands for.
        constexpr std::string_view trellis = ".trellis";
        const bool exl3 = tensor.name.ends_with(trellis);
        const std::string classed = exl3 ? tensor.name.substr(0, tensor.name.size() - trellis.size()) + ".weight" : tensor.name;
        const auto classified = classify(classed);
        if (!classified) continue;
        if (!exl3 && tensor.shape.rank == 3U && classified->stage == family::Stage::moe) {
            const auto experts = tensor.shape.dims[0];
            if (experts == 0U || experts > 65536U) {
                out.skipped.push_back({tensor.name, "expert bank with an unsupported expert count"});
                continue;
            }
            // Every expert of a bank has the bank's shape and encoding: the first one decides for the bank.
            if (!admit(packed_expert_name(tensor.name, 0U), *classified, tensor.name)) continue;
            auto& lines = staged[static_cast<std::size_t>(classified->stage)];
            const Line first = lines.back();
            const std::uint64_t bytes = payload_bytes_of(first.bits, first.rows, first.columns);
            for (std::uint64_t expert = 1; expert < experts; ++expert) {
                Line line = first;
                line.tensor = packed_expert_name(tensor.name, static_cast<std::size_t>(expert));
                lines.push_back(std::move(line));
                out.payload_bytes += bytes;
                out.weights += first.rows * first.columns;
            }
            continue;
        }
        (void)admit(tensor.name, *classified, tensor.name);
    }
    if (options.whole_dflash_layers) {
        auto& dense = staged[static_cast<std::size_t>(family::Stage::dense)];
        std::map<std::uint32_t, std::size_t> linears;
        for (const auto& line : dense)
            if (const auto layer = dflash_layer(line.tensor)) ++linears[*layer];
        std::set<std::uint32_t> partial;
        for (const auto& [layer, count] : linears)
            if (count != kDflashLinears.size()) partial.insert(layer);
        std::erase_if(dense, [&](const Line& line) {
            const auto layer = dflash_layer(line.tensor);
            if (!layer || !partial.contains(*layer)) return false;
            const std::uint64_t bytes = payload_bytes_of(line.bits, line.rows, line.columns);
            out.payload_bytes -= bytes;
            out.weights -= line.rows * line.columns;
            out.skipped.push_back({line.tensor, "its drafter layer cannot be coded whole (a layer is replaced whole)"});
            return true;
        });
    }
    for (const auto stage : {family::Stage::head, family::Stage::dense, family::Stage::moe}) {
        auto& lines = staged[static_cast<std::size_t>(stage)];
        out.by_stage[static_cast<std::size_t>(stage)] = lines.size();
        out.lines.insert(out.lines.end(), std::make_move_iterator(lines.begin()), std::make_move_iterator(lines.end()));
    }
    return out;
}

[[nodiscard]] inline Plan make(const PackCheckpoint& checkpoint, const family::Classifier& classify, const Options& options = {}) {
    if (!classify) return {};
    return make(checkpoint,
                RoleClassifier([&](std::string_view tensor) -> std::optional<Classification> {
                    if (const auto stage = classify(tensor)) return Classification{*stage, {}};
                    return std::nullopt;
                }),
                options);
}

// The plan in the PLAN file form of strix-rot-lut-pack-build (TENSOR BITS ROLE [INPUT] [cone=POOLED]), one matrix per line.
[[nodiscard]] inline std::string text(const Plan& plan, std::string_view title = {}) {
    std::string out = "# rot-lut pack plan";
    if (!title.empty()) out += ": " + std::string(title);
    const bool calibrated = std::ranges::any_of(plan.lines, [](const Line& line) { return !line.input.empty(); });
    out += calibrated ? " (calibrated entries require --moments and --heldout)\n"
                      : " (plain coding; edit and pass with --plan to change a placement)\n";
    for (const auto& line : plan.lines) {
        out += line.tensor + " " + std::to_string(line.bits) + " " + line.role;
        if (!line.input.empty()) out += " " + line.input;
        if (!line.cone.empty()) out += " cone=" + line.cone;
        out += "\n";
    }
    for (const auto& skipped : plan.skipped) out += "# skipped " + skipped.tensor + ": " + skipped.reason + "\n";
    return out;
}

// Where a one-command build writes the pack so sibling discovery finds it: <stem>.rotlut-pack beside the checkpoint
// (beside the directory for a checkpoint directory or its index).
[[nodiscard]] inline std::string default_output(const std::string& checkpoint_path) {
    namespace fs = std::filesystem;
    fs::path input(checkpoint_path);
    std::error_code ec;
    if (input.extension() == ".json" && input.has_filename()) input = input.has_parent_path() ? input.parent_path() : fs::path(".");
    if (fs::is_directory(input, ec)) {
        if (!input.has_filename()) input = input.parent_path();
        if (const auto canonical = fs::weakly_canonical(input, ec); !ec && !canonical.empty()) input = canonical;
        return (input.parent_path() / (input.filename().string() + std::string(family::kPackSuffix))).string();
    }
    return (input.parent_path() / (input.stem().string() + std::string(family::kPackSuffix))).string();
}

}  // namespace strix::weight::rot_lut::auto_plan
