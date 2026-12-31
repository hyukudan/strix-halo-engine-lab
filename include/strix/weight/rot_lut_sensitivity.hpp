#pragma once
#include "strix/serve/json.hpp"
// Shared sensitivity table loader for rot-lut auto-plan bit-width allocation.
// Supports flat TSV (`key\ttarget_bpw[\tsensitivity[\tbits_override]]`) and simple flat JSON / JSONL
// objects (`{"key":"...","target_bpw":2.75,"sensitivity":0.12,"bits_override":325}`) with zero external
// library dependencies.
//
// Lookup priority in SensitivityTable::find():
//   1. Exact entry name (e.g. `BANK#EXPERT` or tensor name)
//   2. Bank / tensor name (e.g. `model.layers.3.mlp.experts.gate_proj.weight`)
//   3. `(layer, matrix_kind)` key (tries `layer.<N>.<kind>`, `<N>:<kind>`, `blk.<N>.<kind>`)
//
// Home: shared (backend-neutral pack building).
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strix::weight::rot_lut::sensitivity {

inline constexpr std::array<unsigned, 5> kDefaultAllowedWidths{225U, 275U, 325U, 4U, 6U};

struct SensitivityEntry {
    std::string key;
    double target_bpw = 0.0;
    double sensitivity = 0.0;
    std::optional<unsigned> bits_override{};
};

[[nodiscard]] constexpr double effective_bpw(unsigned width) noexcept {
    if (width == 225U) return 2.25;
    if (width == 275U) return 2.75;
    if (width == 325U) return 3.25;
    return static_cast<double>(width);
}

// Map a continuous FITQ2 target bpw onto an allowed rot-lut width.
// For the default set {225, 275, 325, 4, 6}, uses the explicit midpoints:
//   < 2.50        -> 225
//   [2.50, 3.00)  -> 275
//   [3.00, 3.69)  -> 325
//   [3.69, 5.13)  -> 4
//   >= 5.13       -> 6
// For custom `allowed` sets, picks the width with nearest effective_bpw().
[[nodiscard]] inline unsigned quantize_bpw(double bpw, std::span<const unsigned> allowed = kDefaultAllowedWidths) noexcept {
    if (allowed.empty()) return 4U;
    const bool is_default = allowed.size() == kDefaultAllowedWidths.size() &&
                            std::equal(allowed.begin(), allowed.end(), kDefaultAllowedWidths.begin());
    if (is_default) {
        if (bpw < 2.50) return 225U;
        if (bpw < 3.00) return 275U;
        if (bpw < 3.69) return 325U;
        if (bpw < 5.13) return 4U;
        return 6U;
    }
    unsigned best = allowed.front();
    double best_dist = std::abs(bpw - effective_bpw(best));
    for (std::size_t i = 1; i < allowed.size(); ++i) {
        const unsigned w = allowed[i];
        const double d = std::abs(bpw - effective_bpw(w));
        if (d < best_dist || (d == best_dist && effective_bpw(w) > effective_bpw(best))) {
            best = w;
            best_dist = d;
        }
    }
    return best;
}

namespace detail {

[[nodiscard]] constexpr std::string_view trim(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
        s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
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

[[nodiscard]] constexpr std::string_view matrix_kind_of(std::string_view tensor) noexcept {
    if (const auto hash = tensor.find('#'); hash != std::string_view::npos) tensor = tensor.substr(0, hash);
    if (tensor.ends_with(".weight")) tensor.remove_suffix(7);
    const auto dot = tensor.rfind('.');
    return dot == std::string_view::npos ? tensor : tensor.substr(dot + 1);
}

[[nodiscard]] inline bool parse_double(std::string_view s, double& out) noexcept {
    s = trim(s);
    if (s.empty()) return false;
    std::string tmp(s);
    char* end = nullptr;
    const double val = std::strtod(tmp.c_str(), &end);
    if (end != tmp.c_str() + tmp.size() || !std::isfinite(val)) return false;
    out = val;
    return true;
}

[[nodiscard]] inline bool parse_uint(std::string_view s, unsigned& out) noexcept {
    s = trim(s);
    if (s.empty()) return false;
    unsigned val = 0;
    const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
    out = val;
    return true;
}

inline SensitivityEntry json_entry(const serve::Json& obj) {
    if (!obj.is_object()) throw std::invalid_argument("expected sensitivity object");
    SensitivityEntry e;
    bool target = false;
    for (const auto& [field, value] : obj.as_object()) {
        if (field == "key" || field == "entry" || field == "name" || field == "tensor")
            e.key = value.as_string();
        else if (field == "target_bpw" || field == "bpw") {
            e.target_bpw = value.as_double();
            target = true;
        } else if (field == "sensitivity" || field == "sens") e.sensitivity = value.as_double();
        else if ((field == "bits_override" || field == "bits") && !value.is_null()) {
            unsigned bits = 0;
            if (!parse_uint(value.number_source(), bits)) throw std::invalid_argument("invalid bits");
            e.bits_override = bits;
        }
    }
    if (e.key.empty() || (!target && !e.bits_override)) throw std::invalid_argument("missing key or width");
    return e;
}

}  // namespace detail

class SensitivityTable {
  public:
    void insert(SensitivityEntry entry) {
        std::string key = entry.key;
        entries_.insert_or_assign(std::move(key), std::move(entry));
    }

    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }

    // Lookup priority:
    //   1. Exact `entry`
    //   2. Bank / tensor name `tensor`
    //   3. `(layer, matrix_kind)` using `layer.<N>.<kind>`, `<N>:<kind>`, or `blk.<N>.<kind>`
    [[nodiscard]] const SensitivityEntry* find(std::string_view entry, std::string_view tensor = {},
                                               std::optional<unsigned> layer = std::nullopt,
                                               std::string_view matrix_kind = {}) const noexcept {
        if (!entry.empty()) {
            if (const auto it = entries_.find(std::string(entry)); it != entries_.end()) return &it->second;
        }
        if (!tensor.empty() && tensor != entry) {
            if (const auto it = entries_.find(std::string(tensor)); it != entries_.end()) return &it->second;
        }
        if (!layer) layer = detail::layer_of(tensor.empty() ? entry : tensor);
        if (matrix_kind.empty()) matrix_kind = detail::matrix_kind_of(tensor.empty() ? entry : tensor);
        if (layer && !matrix_kind.empty()) {
            const std::string lstr = std::to_string(*layer);
            for (const std::string& candidate :
                 {std::string("layer.") + lstr + "." + std::string(matrix_kind),
                  lstr + ":" + std::string(matrix_kind),
                  std::string("blk.") + lstr + "." + std::string(matrix_kind)}) {
                if (const auto it = entries_.find(candidate); it != entries_.end()) return &it->second;
            }
        }
        return nullptr;
    }

    [[nodiscard]] std::optional<unsigned> bits_for(std::string_view entry, std::string_view tensor = {},
                                                   std::span<const unsigned> allowed = kDefaultAllowedWidths,
                                                   std::optional<unsigned> layer = std::nullopt,
                                                   std::string_view matrix_kind = {},
                                                   double bpw_per_score = 0.0) const noexcept {
        const SensitivityEntry* found = find(entry, tensor, layer, matrix_kind);
        if (!found) return std::nullopt;
        if (found->bits_override) return *found->bits_override;
        // Opt in only for raw targets. Panel producers may already price sensitivity into bpw.
        return quantize_bpw(found->target_bpw + bpw_per_score * found->sensitivity, allowed);
    }

    [[nodiscard]] static bool parse_tsv(std::string_view text, SensitivityTable& out, std::string* error = nullptr) {
        std::size_t line_no = 0;
        std::size_t pos = 0;
        while (pos <= text.size()) {
            const auto nl = text.find('\n', pos);
            const std::string_view raw = nl == std::string_view::npos ? text.substr(pos) : text.substr(pos, nl - pos);
            pos = nl == std::string_view::npos ? text.size() + 1 : nl + 1;
            ++line_no;
            const std::string_view line = detail::trim(raw);
            if (line.empty() || line.front() == '#') continue;

            std::vector<std::string_view> cols;
            std::size_t cpos = 0;
            while (cpos <= line.size()) {
                const auto tab = line.find('\t', cpos);
                cols.push_back(detail::trim(tab == std::string_view::npos ? line.substr(cpos) : line.substr(cpos, tab - cpos)));
                if (tab == std::string_view::npos) break;
                cpos = tab + 1;
            }
            if (raw.starts_with("\t") || cols.size() < 2 || cols.size() > 4 || cols[0].empty()) {
                if (error) *error = "invalid TSV row at line " + std::to_string(line_no);
                return false;
            }
            SensitivityEntry e;
            e.key = std::string(cols[0]);
            if (!detail::parse_double(cols[1], e.target_bpw)) {
                if (error) *error = "invalid target_bpw at line " + std::to_string(line_no);
                return false;
            }
            if (cols.size() >= 3 && !cols[2].empty() && !detail::parse_double(cols[2], e.sensitivity)) {
                if (error) *error = "invalid sensitivity at line " + std::to_string(line_no);
                return false;
            }
            if (cols.size() >= 4 && !cols[3].empty()) {
                unsigned bits = 0;
                if (!detail::parse_uint(cols[3], bits)) {
                    if (error) *error = "invalid bits_override at line " + std::to_string(line_no);
                    return false;
                }
                e.bits_override = bits;
            }
            out.insert(std::move(e));
        }
        return true;
    }

    [[nodiscard]] static bool parse_json(std::string_view text, SensitivityTable& out, std::string* error = nullptr) {
        text = detail::trim(text);
        try {
            if (text.starts_with("[")) {
                const auto array = serve::parse_json_unique(text);
                for (const auto& item : array.as_array()) out.insert(detail::json_entry(item));
            } else {
                // A pretty-printed object is one document. JSONL has one object per line.
                const auto first = detail::trim(text.substr(0, text.find('\n')));
                if (!first.ends_with("}")) out.insert(detail::json_entry(serve::parse_json_unique(text)));
                else while (!text.empty()) {
                    const auto end = text.find('\n');
                    out.insert(detail::json_entry(serve::parse_json_unique(text.substr(0, end))));
                    if (end == text.npos) break;
                    text = detail::trim(text.substr(end + 1));
                }
            }
            return true;
        } catch (const std::exception& ex) {
            if (error) *error = std::string("invalid sensitivity JSON: ") + ex.what();
            return false;
        }
    }

    [[nodiscard]] static bool parse(std::string_view text, SensitivityTable& out, std::string* error = nullptr) {
        const std::string_view trimmed = detail::trim(text);
        SensitivityTable parsed;
        const bool json = trimmed.starts_with("{") || trimmed.starts_with("[");
        if (!(json ? parse_json(trimmed, parsed, error) : parse_tsv(text, parsed, error))) return false;
        if (parsed.empty()) {
            if (error) *error = "empty sensitivity table";
            return false;
        }
        out = std::move(parsed);
        return true;
    }

    [[nodiscard]] static bool load_file(const std::filesystem::path& path, SensitivityTable& out, std::string* error = nullptr) {
        std::ifstream in(path);
        if (!in) {
            if (error) *error = "cannot open sensitivity table: " + path.string();
            return false;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        return parse(ss.str(), out, error);
    }

  private:
    std::unordered_map<std::string, SensitivityEntry> entries_;
};

}  // namespace strix::weight::rot_lut::sensitivity
