#pragma once

#include "strix/core/profile_name.hpp"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace strix::weight {

// The tensor TSV or selected layer/class receipt printed by the pack allocator. A plan
// selects the tensors eligible for an experimental prefill arithmetic arm.
// It does not replace the checkpoint or the independently verified payload.
class PrefillAllocation {
public:
    enum class Width : std::uint8_t { source, two, three, four, six };

    [[nodiscard]] static constexpr bool eligible(profile::Name tier) {
        return tier == profile::Name::fast || tier == profile::Name::turbo;
    }

    static PrefillAllocation read(std::istream& input) {
        PrefillAllocation plan;
        std::string line;
        const auto next = [&] {
            if (!std::getline(input, line)) return false;
            if (line.ends_with('\r')) line.pop_back();
            return true;
        };
        if (!next()) throw std::invalid_argument("empty prefill allocation");
        if (line == "layer\tclass\tformat\tbytes\tmax_rel_error\tselected") {
            while (next() && !line.starts_with("FIT ")) plan.read_class(line);
            if (!line.starts_with("FIT ") || plan.classes_.empty() || next() || !input.eof())
                throw std::invalid_argument("incomplete layer/class prefill allocation");
            return plan;
        }
        if (line != "tensor\tformat\tbytes\tcoder")
            throw std::invalid_argument("invalid prefill allocation header");
        while (next()) {
            const std::string_view row = line;
            const auto tensor = field(row, 0);
            const auto format = field(row, tensor.size() + 1U);
            const auto bytes = field(row, tensor.size() + format.size() + 2U);
            const auto coder = row.substr(tensor.size() + format.size() + bytes.size() + 3U);
            std::uint64_t size{};
            const auto end = bytes.data() + bytes.size();
            const auto parsed = std::from_chars(bytes.data(), end, size);
            if (tensor.empty() || parsed.ec != std::errc{} || parsed.ptr != end || size == 0 ||
                coder.find('\t') != std::string_view::npos || (format != "keep" && coder.empty()))
                throw std::invalid_argument("invalid prefill allocation row");
            if (!plan.widths_.emplace(tensor, width(format)).second)
                throw std::invalid_argument("duplicate prefill allocation tensor: " + std::string(tensor));
            for (char c : row) plan.hash_byte(static_cast<unsigned char>(c));
            plan.hash_byte('\n');
        }
        if (!input.eof() || plan.widths_.empty()) throw std::invalid_argument("empty or unreadable prefill allocation");
        return plan;
    }

    static PrefillAllocation read_file(const char* path) {
        std::ifstream input(path);
        if (!input) throw std::runtime_error("cannot open prefill allocation: " + std::string(path));
        return read(input);
    }

    [[nodiscard]] std::uint64_t identity() const { return identity_; }

    [[nodiscard]] bool admits(std::string_view tensor, std::optional<Width> target = std::nullopt) const {
        const auto found = widths_.find(tensor);
        return found != widths_.end() && found->second != Width::source && (!target || found->second == *target);
    }

    // A fused projection takes the compact route only when the plan admits
    // every segment. Names here are the checkpoint tensor suffixes.
    [[nodiscard]] bool admits(unsigned layer, std::initializer_list<std::string_view> suffixes,
                             std::optional<Width> target = std::nullopt) const {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        for (const auto suffix : suffixes)
            if (!admits(prefix + std::string(suffix), target)) return false;
        return suffixes.size() != 0U;
    }

    [[nodiscard]] bool admits_class(unsigned layer, std::string_view role,
                                    std::optional<Width> target = std::nullopt) const {
        const auto found = classes_.find({layer, std::string(role)});
        return found != classes_.end() && found->second != Width::source && (!target || found->second == *target);
    }

private:
    void read_class(std::string_view row) {
        const auto layer = field(row, 0);
        const auto role = field(row, layer.size() + 1U);
        const auto format = field(row, layer.size() + role.size() + 2U);
        const auto bytes = field(row, layer.size() + role.size() + format.size() + 3U);
        const auto error = field(row, layer.size() + role.size() + format.size() + bytes.size() + 4U);
        const auto selected = row.substr(layer.size() + role.size() + format.size() + bytes.size() + error.size() + 5U);
        unsigned index{};
        const auto* end = layer.data() + layer.size();
        const auto parsed = std::from_chars(layer.data(), end, index);
        if (parsed.ec != std::errc{} || parsed.ptr != end || role.empty() || (selected != "0" && selected != "1"))
            throw std::invalid_argument("invalid layer/class allocation row");
        if (selected == "1") {
            if (!classes_.emplace(std::pair{index, std::string(role)}, width(format)).second)
                throw std::invalid_argument("duplicate selected layer/class allocation");
            for (char c : row) hash_byte(static_cast<unsigned char>(c));
            hash_byte('\n');
        }
    }

    void hash_byte(unsigned char byte) {
        identity_ = (identity_ ^ byte) * UINT64_C(1099511628211);
    }

    static std::string_view field(std::string_view row, std::size_t begin) {
        const auto end = row.find('\t', begin);
        if (end == std::string_view::npos) throw std::invalid_argument("incomplete prefill allocation row");
        return row.substr(begin, end - begin);
    }

    static Width width(std::string_view format) {
        if (format == "keep") return Width::source;
        if (format == "q6") return Width::six;
        if (format == "q4" || format == "sp4" || format == "sp4t") return Width::four;
        if (format == "sp3") return Width::three;
        if (format == "sp2") return Width::two;
        throw std::invalid_argument("unknown prefill allocation format: " + std::string(format));
    }

    std::map<std::string, Width, std::less<>> widths_;
    std::map<std::pair<unsigned, std::string>, Width> classes_;
    std::uint64_t identity_ = UINT64_C(14695981039346656037);
};

}  // namespace strix::weight
