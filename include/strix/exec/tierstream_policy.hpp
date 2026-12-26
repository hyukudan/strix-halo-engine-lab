#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <cstdint>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace strix::exec::ts_policy {
using U64 = std::uint64_t;

// Planner reservation only. The descriptor-aware library probe owns resolution.
inline unsigned reader_bound(const std::string& dirs, unsigned staging) {
    unsigned locations = dirs.empty() ? 1u : 2u;
    for (char ch : dirs)
        if (ch == ';' && locations < 4) ++locations;
    const unsigned depth = std::clamp(6u * locations, 8u, 24u);
    return staging ? std::min(depth, staging) : depth;
}

inline unsigned checked_depth(unsigned depth, U64 staging, U64 billed, bool landing) {
    if (!depth || depth > 64 || (staging && depth > staging) || depth > billed)
        throw std::invalid_argument("TierStream queue exceeds staging or billed readers");
    if (landing && depth < 2)
        throw std::invalid_argument("landing blocks require dg_disk_queue > 1");
    return depth;
}

inline std::optional<double> ratio(U64 numerator, U64 denominator) {
    if (!denominator) return std::nullopt;
    return double(numerator) / double(denominator);
}

struct Metrics {
    U64 issued{}, promoted{}, late{}, transferred{}, evictions{};
    std::optional<U64> unique_miss_bytes, reused, k;

    template<class Json>
    void report(Json& out) const {
        auto put = [&](const char* name, std::optional<double> value) {
            out.set(name, value ? Json(*value) : Json{});
        };
        put("landing_precision", ratio(promoted, issued));
        put("late_ratio", ratio(late, promoted));
        put("transfer_amplification", ratio(transferred, unique_miss_bytes.value_or(0)));
        put("thrash_rate_k", reused && k ? ratio(*reused, evictions) : std::nullopt);
        out.set("thrash_k", k ? Json(*k) : Json{});
    }
};

// One observation window, ordered pass IDs. A demand consumes an eviction once.
// Aggregate cache stats alone cannot establish either key-based denominator or reuse.
class Trace {
    U64 horizon, pass{}, bytes{}, evictions{}, reused{};
    std::unordered_set<U64> missed;
    std::unordered_map<U64, U64> pending;
public:
    explicit Trace(U64 k) : horizon(k) {}
    void advance(U64 next) {
        if (next < pass) throw std::invalid_argument("TierStream pass went backwards");
        pass = next;
    }
    void evict(U64 key) {
        ++evictions;
        pending[key] = pass;
    }
    void demand(U64 key, U64 miss_bytes) {
        if (miss_bytes && missed.insert(key).second) bytes += miss_bytes;
        auto it = pending.find(key);
        if (it != pending.end()) {
            if (pass - it->second <= horizon) ++reused;
            pending.erase(it);
        }
    }
    Metrics metrics(U64 transferred) const {
        return {0, 0, 0, transferred, evictions, bytes, reused, horizon};
    }
};

struct Heat {
    double prefill{}, decode{};
    double score(U64 miss_bytes, double bytes_per_second) const {
        // Bound sweep influence below one decode hit for equal-cost units.
        if (!miss_bytes || !(bytes_per_second > 0) || !std::isfinite(bytes_per_second) ||
            prefill < 0 || decode < 0)
            throw std::invalid_argument("invalid TierStream heat or transfer cost");
        const double seconds = double(miss_bytes) / bytes_per_second;
        const double value = seconds * (decode + prefill / (1.0 + prefill));
        if (!std::isfinite(value)) throw std::invalid_argument("nonfinite TierStream score");
        return value;
    }
};

// Input order is the incumbent tie break. Preserve explicitly seeded residents.
inline void rank_cost(std::vector<std::uint32_t>& order, std::size_t protected_count,
                      U64 unit_bytes, const std::string& census) {
    if (protected_count > order.size()) throw std::invalid_argument("invalid seed prefix");
    std::vector<double> scores(order.size());
    std::vector<bool> seen(order.size());
    std::istringstream input(census);
    std::string line;
    bool any = false;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        row >> std::ws;
        if (row.eof() || row.peek() == '#') continue;
        std::size_t key;
        Heat heat;
        double bandwidth;
        std::string extra;
        if (!(row >> key >> heat.prefill >> heat.decode >> bandwidth) || key >= order.size() ||
            seen[key] || row >> extra)
            throw std::invalid_argument("expected unique key prefill_heat decode_heat bytes_per_second");
        scores[key] = heat.score(unit_bytes, bandwidth);
        seen[key] = any = true;
    }
    if (!any) throw std::invalid_argument("empty TierStream cost census");
    std::stable_sort(order.begin() + std::ptrdiff_t(protected_count), order.end(),
                     [&](auto a, auto b) { return scores.at(a) > scores.at(b); });
}
} // namespace strix::exec::ts_policy
