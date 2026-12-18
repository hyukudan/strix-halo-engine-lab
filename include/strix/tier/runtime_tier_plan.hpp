#pragma once
#include <string_view>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace strix::model_description {
struct ModelDescription;
}

namespace strix::tier {
using Keys = std::vector<std::uint32_t>;
using View = std::span<const std::uint32_t>;
struct Options {
    std::optional<double> vram_total_gib, ram_total_gib, max_pinned_gib;
    std::optional<std::string> weight_dirs, residency_seed, residency_save;
    std::vector<std::string> pins;
    bool empty() const {
        return !vram_total_gib && !ram_total_gib && !max_pinned_gib && !weight_dirs && !residency_seed &&
               !residency_save && pins.empty();
    }
    bool parse_flag(std::string_view flag, const std::string& value);
};
bool takes_value(std::string_view flag);
double total_gib(std::string_view name, const std::string& value);

struct Profile {
    Keys units, layer_weights, guard_layers, moe_layers, fixed;
};
Profile profile(const model_description::ModelDescription& model);
Keys fixed_keys(const Profile&, const Options&);
using Heat = std::vector<std::uint64_t>;
Keys read_seed(const std::string& path, View units, std::string_view sha, Heat* heat = nullptr);
std::string encode_seed(View keys, View units, std::string_view sha, std::span<const std::uint64_t> heat = {});
Keys seed_from_routes(const std::string& path, const std::string& fold, unsigned layers, unsigned width);

// Global keys use prefix sums of layer widths. EP slices use contiguous local IDs.
struct Slice {
    unsigned width, first, count;
    Keys local(View global) const;
    Keys global(View local_keys) const;
};
Keys order(View seed, View units, View weights, unsigned resident, unsigned pinned, View fixed = {},
           bool skew_aware = false);

// Both keep and make_resident replace a whole layer's protection.
struct Protection {
    std::vector<std::vector<std::int32_t>> rows;
    void assign(View fixed, unsigned width);
    template <class F, class Context> auto apply(F call, Context ctx, int layer, const std::int32_t* ids, int n) const {
        const auto row = static_cast<std::size_t>(layer);
        if (layer < 0 || row >= rows.size() || rows[row].empty()) return call(ctx, layer, ids, n);
        auto merged = rows[row];
        for (int i = 0; i < n; ++i) {
            bool duplicate = false;
            for (auto id : rows[row])
                duplicate |= id == ids[i];
            if (!duplicate) merged.push_back(ids[i]);
        }
        return call(ctx, layer, merged.data(), static_cast<int>(merged.size()));
    }
};
} // namespace strix::tier
