#include "strix/model_description.hpp"
#include "strix/tier/runtime_tier_plan.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace strix::tier {
namespace {
using model_description::Value;
using Array = Value::Array;
void check(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
unsigned number(std::string_view s) {
    unsigned x{};
    auto end = s.data() + s.size();
    auto result = std::from_chars(s.data(), end, x);
    check(result.ec == std::errc{} && result.ptr == end, "invalid tier integer");
    return x;
}
unsigned integer(const Value& v) {
    auto x = std::get<std::int64_t>(v.data);
    check(x >= 0 && x <= UINT32_MAX, "tier integer out of range");
    return static_cast<unsigned>(x);
}
Keys offsets(View units) {
    Keys result{0};
    for (auto n : units) {
        check(n && n <= UINT32_MAX - result.back(), "invalid tier geometry");
        result.push_back(result.back() + n);
    }
    check(!units.empty(), "empty tier geometry");
    return result;
}
unsigned bank(View base, unsigned key) {
    check(key < base.back(), "tier key out of bounds");
    return static_cast<unsigned>(std::upper_bound(base.begin(), base.end(), key) - base.begin() - 1);
}
unsigned key_of(View base, unsigned l, unsigned e) {
    check(l < base.size() - 1 && e < base[l + 1] - base[l], "expert out of bounds");
    return base[l] + e;
}
unsigned pair_key(View base, std::string_view text) {
    auto i = text.find(':');
    check(i != text.npos, "expected layer:expert");
    return key_of(base, number(text.substr(0, i)), number(text.substr(i + 1)));
}
void unique(Keys& ids) {
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
}
std::vector<std::string> split(const std::string& text, char delimiter) {
    std::istringstream input(text);
    std::vector<std::string> out;
    for (std::string s; std::getline(input, s, delimiter);)
        out.push_back(s);
    return out;
}
std::string geometry(View units, bool compact = false) {
    if (compact && std::all_of(units.begin(), units.end(), [&](auto n) { return n == units.front(); }))
        return std::to_string(units.front());
    std::string s;
    for (auto n : units) {
        if (!s.empty()) s += ',';
        s += std::to_string(n);
    }
    return s;
}
} // namespace

double total_gib(std::string_view name, const std::string& value) {
    if (value == "none" || value == "0") return -1;
    std::size_t end{};
    auto n = std::stod(value, &end);
    if (end != value.size() || !(n > 0 && n <= 65536))
        throw std::invalid_argument("invalid GiB for " + std::string(name));
    return n;
}
bool takes_value(std::string_view flag) {
    return flag == "--vram-total-gib" || flag == "--ram-total-gib" || flag == "--max-pinned-gib" ||
           flag == "--weight-dirs" || flag == "--residency-save" || flag == "--residency-seed" ||
           flag == "--pin-experts";
}
bool Options::parse_flag(std::string_view flag, const std::string& value) {
    if (flag == "--vram-total-gib")
        vram_total_gib = total_gib(flag, value);
    else if (flag == "--ram-total-gib")
        ram_total_gib = total_gib(flag, value);
    else if (flag == "--max-pinned-gib") {
        check(value != "none", "expected pinned GiB");
        max_pinned_gib = value == "0" ? 0 : total_gib(flag, value);
    } else if (flag == "--weight-dirs")
        weight_dirs = value;
    else if (flag == "--residency-save")
        residency_save = value;
    else if (flag == "--residency-seed")
        residency_seed = value;
    else if (flag == "--pin-experts") {
        check(!value.empty() && value.back() != ',', "empty pin list");
        for (auto& s : split(value, ','))
            pins.push_back(s);
    } else
        return false;
    return true;
}

Profile profile(const model_description::ModelDescription& model) {
    Profile p;
    auto list = [&](const char* path) {
        Keys ids;
        if (auto v = model.find(path))
            for (auto& x : std::get<Array>(v->data))
                ids.push_back(integer(x));
        return ids;
    };
    auto scalar = [&](std::initializer_list<const char*> names) {
        for (auto name : names)
            if (auto v = model.find(name)) return integer(*v);
        return 0U;
    };
    auto layers = scalar({"dims.layers", "params.n_layers", "layers"});
    auto width = scalar({"tierstream.experts_per_layer", "moe.n_routed_experts", "params.moe.num_experts"});
    p.layer_weights = list("tierstream.layer_weights");
    p.units = list("tierstream.units_per_layer");
    p.moe_layers = list("tierstream.moe_layers");
    const auto* pattern = model.find("params.hybrid_layer_pattern");
    if (!pattern) pattern = model.find("extras.hybrid_layer_pattern");
    if (!pattern) pattern = model.find("hybrid_layer_pattern");
    if (p.moe_layers.empty() && pattern) {
        const auto& text = std::get<std::string>(pattern->data);
        for (unsigned i = 0; i < text.size(); ++i)
            if (text[i] == 'E') {
                check(i != 0, "missing hybrid expert predecessor");
                p.moe_layers.push_back(i - 1);
            }
    } else if (p.moe_layers.empty()) {
        p.moe_layers.resize(p.units.empty() ? layers : p.units.size());
        std::iota(p.moe_layers.begin(), p.moe_layers.end(), 0U);
    }
    const auto banks = p.moe_layers.size() + scalar({"tierstream.extra_banks"});
    if (p.units.empty()) p.units.assign(banks, width);
    check(p.units.size() == banks, "wrong expert bank count");
    for (auto l : p.moe_layers)
        check(!layers || l < layers, "MoE layer out of range");
    auto base = offsets(p.units);
    check(p.layer_weights.empty() || p.layer_weights.size() == p.units.size(), "wrong layer weight count");
    for (auto w : p.layer_weights)
        check(w != 0, "zero layer weight");
    p.guard_layers = list("tierstream.guard_layers");
    for (auto l : list("extras.engram_layer_ids")) {
        if (l) p.guard_layers.push_back(l - 1);
        p.guard_layers.push_back(l);
    }
    unique(p.guard_layers);
    for (auto l : p.guard_layers)
        check(!layers || l < layers, "guard layer out of range");
    for (auto name : {"tierstream.pin_experts", "tierstream.fixed_experts"})
        if (auto v = model.find(name))
            for (auto& x : std::get<Array>(v->data)) {
                const auto& pair = std::get<Array>(x.data);
                check(pair.size() == 2, "expected [layer, expert]");
                p.fixed.push_back(key_of(base, integer(pair[0]), integer(pair[1])));
            }
    for (auto l : list("tierstream.fixed_layers")) {
        check(l < p.units.size(), "fixed layer out of range");
        for (auto k = base[l]; k < base[l + 1]; ++k)
            p.fixed.push_back(k);
    }
    unique(p.fixed);
    return p;
}
Keys fixed_keys(const Profile& p, const Options& opts) {
    auto keys = p.fixed;
    auto base = offsets(p.units);
    for (auto& pin : opts.pins)
        keys.push_back(pair_key(base, pin));
    unique(keys);
    return keys;
}

Keys read_seed(const std::string& path, View units, std::string_view sha, Heat* heat) {
    auto base = offsets(units);
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read residency seed " + path);
    std::string line, format, hash, layers, shape, token;
    std::getline(in, line);
    std::istringstream header(line);
    header >> format >> hash >> layers >> shape;
    bool legacy = format == "ds41-residency-v1";
    const bool canonical = format == "tierstream-residency-v2";
    check(legacy || canonical || format == "tierstream/residency-v2" || format == "residency-v2", "unknown residency format");
    check(hash == "sha256=" + std::string(sha) && layers == "layers=" + std::to_string(units.size()) &&
              (legacy ? shape == "experts=" + std::to_string(units.front()) &&
                            std::all_of(units.begin(), units.end(), [&](auto n) { return n == units.front(); })
                      : canonical ? shape == "experts=" + geometry(units, true)
                      : shape == "units_per_layer=" + geometry(units)),
          "residency model / geometry mismatch");
    std::optional<unsigned> count;
    unsigned pins = 0;
    while (header >> token) {
        if (token.starts_with("n=")) count = number(token.substr(2));
        if (canonical && token.starts_with("pinned=")) pins = number(token.substr(7));
    }
    check(!canonical || count.has_value(), "missing residency count");
    Keys pinned;
    std::vector<bool> is_pin(base.back());
    for (unsigned i = 0; i < pins; ++i) {
        check(bool(in >> token), "missing residency pin");
        auto key = pair_key(base, token);
        check(!is_pin[key], "duplicate residency pin");
        is_pin[key] = true;
        pinned.push_back(key);
    }
    Keys result;
    std::vector<bool> seen(base.back());
    Heat counts(base.back());
    bool scored = false;
    while (in >> token) {
        const auto first = token.find(':');
        const auto split = legacy || first == token.npos ? token.npos : token.find(':', first + 1);
        auto key = legacy ? number(token) : pair_key(base, std::string_view(token).substr(0, split));
        if (result.empty()) scored = split != token.npos;
        check(scored == (split != token.npos), "mixed residency heat");
        if (scored) {
            const auto end = token.data() + token.size();
            const auto parsed = std::from_chars(token.data() + split + 1, end, counts.at(key));
            check(parsed.ec == std::errc{} && parsed.ptr == end, "invalid residency heat");
        }
        check(key < base.back() && !seen[key], "invalid or duplicate residency key");
        seen[key] = true;
        result.push_back(key);
    }
    check(in.eof() && (!result.empty() || !pinned.empty()) && (!count || result.size() == *count), "incomplete residency seed");
    // Equal-size units at uniform transfer cost: the global heat prefix
    // maximizes saved traffic at both cuts. Preserve seed rank on ties.
    if (scored) std::stable_sort(result.begin(), result.end(), [&](auto a, auto b) { return counts[a] > counts[b]; });
    if (!pinned.empty()) {
        for (auto k : result) if (!is_pin[k]) pinned.push_back(k);
        result.swap(pinned);
    }
    if (heat) *heat = std::move(counts);
    return result;
}
std::string encode_seed(View keys, View units, std::string_view sha, std::span<const std::uint64_t> heat) {
    auto base = offsets(units);
    check(heat.empty() || heat.size() == base.back(), "invalid residency heat geometry");
    // The device API can truncate its order at the hot + warm capacity.
    // Keep observed file keys too so the next cut considers their mass.
    Keys ranked(keys.begin(), keys.end());
    std::vector<bool> seen(base.back());
    for (auto k : keys) {
        check(k < base.back() && !seen[k], "invalid or duplicate residency key");
        seen[k] = true;
    }
    for (unsigned k = 0; k < heat.size(); ++k)
        if (heat[k] && !seen[k]) ranked.push_back(k);
    check(!ranked.empty(), "empty residency");
    std::ostringstream out;
    out << "tierstream-residency-v2 sha256=" << sha << " layers=" << units.size()
        << " experts=" << geometry(units, true) << " pinned=0 n=" << ranked.size() << '\n';
    for (auto key : ranked) {
        auto l = bank(base, key);
        out << l << ':' << key - base[l] << ':' << (heat.empty() ? 0 : heat[key]) << '\n';
    }
    return out.str();
}

Keys Slice::local(View global_keys) const {
    check(count && count <= width && first <= width - count, "invalid expert slice");
    Keys result;
    for (auto k : global_keys)
        if (k % width >= first && k % width - first < count) result.push_back(k / width * count + k % width - first);
    return result;
}
Keys Slice::global(View local_keys) const {
    check(count && count <= width && first <= width - count, "invalid expert slice");
    Keys result;
    for (auto k : local_keys) {
        auto key = std::uint64_t(k / count) * width + first + k % count;
        check(key <= UINT32_MAX, "global key overflow");
        result.push_back(static_cast<unsigned>(key));
    }
    return result;
}

Keys order(View seed, View units, View weights, unsigned resident, unsigned pinned, View fixed, bool skew_aware) {
    auto base = offsets(units);
    const auto size = base.back();
    check(resident <= size && pinned <= size - resident && fixed.size() <= resident, "invalid tier sizes");
    check(weights.empty() || weights.size() == units.size(), "wrong layer weight count");
    for (auto w : weights)
        check(w != 0, "zero tier weight");
    Keys result;
    std::vector<bool> seen(size);
    std::vector<Keys> ranked(units.size());
    Keys used(units.size()), allocated(units.size());
    for (auto k : fixed) {
        ++allocated[bank(base, k)];
        check(!seen[k], "duplicate pin");
        seen[k] = true;
        result.push_back(k);
    }
    auto add = [&](unsigned k) {
        check(k < size, "invalid seed key");
        if (seen[k]) return;
        seen[k] = true;
        if (weights.empty())
            result.push_back(k);
        else
            ranked[bank(base, k)].push_back(k);
    };
    // Fix both hot and warm prefixes in global rank order. Only unranked
    // keys compete for the remaining quota when a seed is partial.
    if (skew_aware && !seed.empty()) {
        if (result.size() == resident) std::fill(allocated.begin(), allocated.end(), 0);
        for (auto k : seed) {
            check(k < size, "invalid seed key");
            if (seen[k]) continue;
            seen[k] = true;
            result.push_back(k);
            ++allocated[bank(base, k)];
            if (result.size() == resident || result.size() == resident + pinned)
                std::fill(allocated.begin(), allocated.end(), 0);
        }
    } else {
        for (auto k : seed) add(k);
    }
    for (unsigned k = 0; k < size; ++k)
        add(k);
    // D'Hondt restarts for each tier. Fixed slots count toward the hot quota.
    for (auto limit : {resident, resident + pinned, size}) {
        if (result.size() > limit) continue;
        while (result.size() < limit) {
            auto best = units.size();
            for (unsigned l = 0; l < units.size(); ++l) {
                if (used[l] == ranked[l].size()) continue;
                if (best == units.size() || std::uint64_t(weights[l]) * (1 + allocated[best]) >
                                                std::uint64_t(weights[best]) * (1 + allocated[l]))
                    best = l;
            }
            result.push_back(ranked[best][used[best]++]);
            ++allocated[best];
        }
        std::fill(allocated.begin(), allocated.end(), 0);
    }
    return result;
}
void Protection::assign(View fixed, unsigned width) {
    check(width && width <= INT32_MAX, "invalid protection width");
    rows.clear();
    for (auto k : fixed) {
        if (rows.size() <= k / width) rows.resize(k / width + 1);
        rows[k / width].push_back(static_cast<int>(k % width));
    }
}
Keys seed_from_routes(const std::string& routes, const std::string& seqmod, std::uint32_t L, std::uint32_t E) {
    std::vector<double> freq(std::size_t{L} * E, 0.0);
    const auto mk = split(seqmod, ':');
    const auto M = std::stoul(mk.at(0)), Kf = std::stoul(mk.at(1));
    check(M != 0, "zero route fold");
    std::ifstream rf(routes);
    if (!rf) throw std::runtime_error("cannot read --routes");
    std::string line;
    long seq = -1;
    while (std::getline(rf, line)) {
        if (line.rfind("# seq", 0) == 0) {
            ++seq;
            continue;
        }
        if (line.empty() || line[0] == '#' || (seq >= 0 && static_cast<unsigned long>(seq) % M == Kf)) continue;
        std::istringstream ls(line);
        std::string item;
        while (ls >> item) {
            const auto colon = item.find(':');
            if (colon == std::string::npos) continue;
            const auto l = static_cast<std::uint32_t>(std::stoul(item.substr(0, colon)));
            if (l >= L) continue;
            for (const auto& v : split(item.substr(colon + 1), ',')) {
                const auto e = static_cast<std::uint32_t>(std::stoul(v));
                if (e < E) freq[std::size_t{l} * E + e] += 1.0;
            }
        }
    }
    std::vector<std::uint32_t> idx(std::size_t{L} * E);
    std::iota(idx.begin(), idx.end(), 0U);
    std::stable_sort(idx.begin(), idx.end(), [&](std::uint32_t a, std::uint32_t b) { return freq[a] > freq[b]; });
    return idx;
}

} // namespace strix::tier
