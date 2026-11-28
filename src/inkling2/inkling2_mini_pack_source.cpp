#include "inkling2_mini_pack_source.hpp"

#include "inkling2_mini_expert_layout.hpp"
#include "inkling2_mini_schedule.hpp"

#include <algorithm>
#include <charconv>
#include <stdexcept>

namespace strix::inkling2 {

std::string mini_expert_pack_name(unsigned layer, unsigned expert, std::string_view role) {
    return "model.llm.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(expert) + "." +
           std::string(role) + ".weight";
}

MiniFusedExpertNames mini_fused_expert_names(std::string_view gate) {
    constexpr std::string_view prefix = "model.llm.layers.", path = ".mlp.experts.", suffix = "gate.weight";
    if (!gate.starts_with(prefix) || gate.find(path) == std::string_view::npos || !gate.ends_with(".gate.weight"))
        return {};
    gate.remove_suffix(suffix.size());
    return {std::string(gate) + "gate_up.weight", std::string(gate) + "up.weight"};
}

weight::Status mini_pack_source(const weight::PackCheckpoint& checkpoint, const MiniTextWeights& weights,
                               std::string_view name, weight::PackMatrixSource& out) {
    if (const auto* tensor = checkpoint.find(name)) return weight::PackMatrixSource::bind(checkpoint, *tensor, out);
    const auto missing = [&] { return weight::Status{weight::Error::malformed, "unknown pack matrix " + std::string(name)}; };
    constexpr std::string_view prefix = "model.llm.layers.", expert_path = ".mlp.experts.";
    if (!name.starts_with(prefix)) return missing();
    auto fields = name.substr(prefix.size());
    const auto number = [&](unsigned& value) {
        const auto* end = fields.data() + fields.size();
        const auto parsed = std::from_chars(fields.data(), end, value);
        fields.remove_prefix(static_cast<std::size_t>(parsed.ptr - fields.data()));
        return parsed.ec == std::errc{};
    };
    unsigned layer{}, expert{};
    if (!number(layer) || layer >= kPhysicalLayers || !fields.starts_with(expert_path)) return missing();
    fields.remove_prefix(expert_path.size());
    if (!number(expert) || expert >= kExperts) return missing();
    const bool down = fields == ".down.weight";
    const bool up = fields == ".up.weight";
    const bool gate_up = fields == ".gate_up.weight";
    if (!down && !up && !gate_up && fields != ".gate.weight") return missing();
    const auto projection = down ? MiniExpertProjection::down : MiniExpertProjection::gate_up;
    weight::microscaled::MatrixView view;
    if (auto status = weights.expert_matrix(layer, expert, projection, view); !status) return status;
    return weight::PackMatrixSource::bind(view, mini_expert_row_order(projection), up ? kExpertWidth : 0U,
                                          down ? kHiddenWidth : (gate_up ? 2U * kExpertWidth : kExpertWidth), out);
}

std::vector<unsigned> parse_mini_layer_list(std::string_view text) {
    std::vector<unsigned> layers;
    const auto number = [](std::string_view part) {
        if (part.empty()) throw std::invalid_argument("empty physical layer index");
        unsigned value{};
        const auto* end = part.data() + part.size();
        const auto parsed = std::from_chars(part.data(), end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end || value >= kPhysicalLayers)
            throw std::invalid_argument("invalid Inkling physical layer: " + std::string(part));
        return value;
    };
    for (;;) {
        const auto comma = text.find(',');
        const auto part = text.substr(0, comma);
        const auto dash = part.find('-');
        const unsigned first = number(part.substr(0, dash));
        const unsigned last = dash == std::string_view::npos ? first : number(part.substr(dash + 1U));
        if (last < first) throw std::invalid_argument("descending Inkling physical layer range: " + std::string(part));
        for (unsigned layer = first; layer <= last; ++layer) {
            if (std::ranges::find(layers, layer) != layers.end())
                throw std::invalid_argument("duplicate Inkling physical layer: " + std::to_string(layer));
            layers.push_back(layer);
        }
        if (comma == std::string_view::npos) return layers;
        text.remove_prefix(comma + 1U);
    }
}

}  // namespace strix::inkling2
