#include "strix/moe/union_cap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace eu = strix::moe::expert_union;
using strix::moe::UnionPolicy;
using strix::profile::all_on::Tier;
constexpr unsigned k = 6, experts = 512, trials = 128, width = 3;
using Id = std::uint32_t;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Window {
    std::vector<Id> ids;
    std::vector<float> gates;
};

// Synthetic normalized gates, independent of expert popularity. Bursts restart
// every four rows and otherwise reuse three experts from the preceding row.
std::vector<Window> sample(unsigned rows, std::string_view kind) {
    std::mt19937 rng(1135);
    std::array<double, experts> popularity{};
    for (unsigned e = 0; e < experts; ++e)
        popularity[e] = kind == "zipf" ? std::pow(e + 1, -1.2) : 1.0;
    std::discrete_distribution<Id> draw(popularity.begin(), popularity.end());
    std::exponential_distribution<float> gate;
    std::vector<Window> windows(trials);
    for (auto& w : windows) {
        for (unsigned r = 0; r < rows; ++r) {
            std::array<bool, experts> used{};
            float sum = 0;
            for (unsigned j = 0; j < k; ++j) {
                Id id = kind == "burst" && r % 4 && j < 3 ? w.ids[(r - 1) * k + j] : draw(rng);
                while (used[id]) id = draw(rng);
                used[id] = true;
                w.ids.push_back(id);
                w.gates.push_back(0.1f + gate(rng));
                sum += w.gates.back();
            }
            for (unsigned j = 0; j < k; ++j) w.gates[r * k + j] /= sum;
        }
    }
    return windows;
}

struct Report {
    unsigned before = 0, saved = 0, anchor = 0, winners = 0;
    std::vector<double> mass;
    double expected_loss = 0, exposure = 0;
};

// Independent dense expert-indexed oracle. T=16 projects one unsplit window
// only: splitting would protect a second anchor and spend the budget twice.
void evaluate(const Window& w, const std::vector<float>& survival, Tier tier,
              UnionPolicy policy, unsigned layer, Report& report) {
    constexpr unsigned layers = 8;  // Exercise both edge bands and the interior.
    const unsigned rows = static_cast<unsigned>(survival.size());
    const unsigned budget = layer == 2 ? policy.inner : policy.edge;
    std::array<bool, experts> seen{}, keep{};
    std::array<double, experts> score{};
    std::vector<Id> order;
    std::vector<unsigned> winners;
    for (unsigned r = 0; r < rows; ++r) {
        unsigned best = r * k;
        const double scale = std::pow(double(survival[r]), double(policy.gamma));
        for (unsigned s = r * k; s < (r + 1) * k; ++s) {
            const Id e = w.ids[s];
            if (!seen[e]) order.push_back(e);
            seen[e] = true;
            if (!r) keep[e] = true;
            if (w.gates[s] > w.gates[best]) best = s;
            score[e] += w.gates[s] * scale;
        }
        winners.push_back(best);
        keep[w.ids[best]] = true;
    }
    const auto protected_count = static_cast<unsigned>(std::count(keep.begin(), keep.end(), true));
    const auto before = static_cast<unsigned>(order.size());
    const bool bypass = tier == Tier::exact || before <= budget || protected_count > budget;
    const unsigned after = bypass ? before : budget;
    auto ranked = order;
    std::partial_sort(ranked.begin(), ranked.begin() + after, ranked.end(), [&](Id a, Id b) {
        if (keep[a] != keep[b]) return keep[a];
        return score[a] == score[b] ? a < b : score[a] > score[b];
    });
    keep.fill(false);
    for (unsigned i = 0; i < after; ++i) keep[ranked[i]] = true;

    auto gates = w.gates;
    std::vector<float> outputs(gates.size() * width, 7.0f);
    strix::moe::CapResult result{};
    if (eu::admits(rows, k)) {
        result = strix::moe::cap_union(tier, policy, layer, layers, rows, k, experts,
                                       w.ids, gates, outputs, survival);
        const auto& stats = result.stats;
        check(stats.bypassed == bypass && stats.u_before == before && stats.u_after == after &&
              stats.protected_count == protected_count, "cap statistics");
        const auto& plan = result.plan;
        check(plan.header.count == after && plan.header.rows == rows && plan.header.top_k == k &&
              !plan.header.reserved, "plan header");
        unsigned index = 0;
        for (Id e : order) {
            if (!keep[e]) continue;
            const auto& entry = plan.entries[index++];
            check(entry.expert == e, "compact dispatch order");
            // Shared CUDA/HIP gather and HIP assignment mask, executed on host.
            const auto gathered = eu::collect_entry(w.ids.data(), e, rows, k);
            unsigned mask[2]{};
            eu::assignment_mask<k>(entry, mask);
            for (unsigned r = 0; r < eu::max_rows; ++r)
                check(entry.slot[r] == gathered.slot[r], "device slot map");
            for (unsigned s = 0; s < rows * k; ++s)
                check(((mask[s / 32] >> (s % 32)) & 1U) == (w.ids[s] == e), "assignment mask");
        }
    }

    report.before += before;
    report.saved += before - after;
    for (unsigned r = 0; r < rows; ++r) {
        double mass = 0;
        for (unsigned s = r * k; s < (r + 1) * k; ++s) {
            const bool retained = keep[w.ids[s]];
            if (!retained) mass += w.gates[s];
            if (eu::admits(rows, k)) {
                check(gates[s] == (retained ? w.gates[s] : 0.0f), "gate mutation");
                for (unsigned c = 0; c < width; ++c)
                    check(outputs[s * width + c] == (retained ? 7.0f : 0.0f), "output mutation");
            }
            if (!r && retained) ++report.anchor;
            if (s == winners[r] && retained) ++report.winners;
        }
        if (eu::admits(rows, k))
            check(std::abs(result.stats.discarded_mass[r] - mass) <= 5e-7, "discarded mass");
        report.mass.push_back(mass);
        report.expected_loss += survival[r] * mass;
        report.exposure += survival[r];
    }
}

void sweep(unsigned rows, std::string_view kind) {
    const auto windows = sample(rows, kind);
    if (!eu::admits(rows, k)) {
        auto gates = windows.front().gates;
        auto outputs = gates;
        bool refused = false;
        try {
            const std::vector<float> survival(rows, 1);
            (void)strix::moe::cap_union(Tier::fast, {}, 2, 8, rows, k, experts,
                                        windows.front().ids, gates, outputs, survival);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused, "unsupported window accepted");
    }
    for (float alpha : {0.3f, 0.5f, 0.7f}) {
        std::vector<float> survival(rows, 1);
        for (unsigned r = 1; r < rows; ++r) survival[r] = survival[r - 1] * alpha;
        for (auto policy : {UnionPolicy{}, UnionPolicy{48, 44}, UnionPolicy{44, 36}, UnionPolicy{24, 20}}) {
            for (float gamma : {0.5f, 1.0f, 2.0f}) {
                policy.gamma = gamma;
                for (unsigned layer : {0U, 2U}) {
                    Report report;
                    for (unsigned i = 0; i < trials; ++i) {
                        const unsigned ordinal = !layer && i % 2 ? 7 : layer;
                        evaluate(windows[i], survival, Tier::fast, policy, ordinal, report);
                        if (eu::admits(rows, k)) {
                            Report scratch;
                            evaluate(windows[i], survival, Tier::turbo, policy, ordinal, scratch);
                            if (i == 0) evaluate(windows[i], survival, Tier::exact, policy, ordinal, scratch);
                        }
                    }
                    check(report.anchor == trials * k && report.winners == trials * rows, "protection");
                    auto& m = report.mass;
                    std::sort(m.begin(), m.end());
                    const auto percentile = [&](unsigned p) { return m[(p * m.size() + 99) / 100 - 1]; };
                    std::cout << (eu::admits(rows, k) ? "host" : "projection") << ',' << rows << ','
                              << kind << ',' << alpha << ',' << policy.edge << ',' << policy.inner << ','
                              << (layer ? "inner" : "edge") << ',' << gamma << ',' << percentile(50)
                              << ',' << percentile(95) << ',' << m.back() << ',' << report.expected_loss / report.exposure
                              << ',' << report.before << ',' << report.saved << ',' << 100.0 * report.saved / report.before
                              << ',' << report.anchor << ',' << report.winners << '\n';
                }
            }
        }
    }
}
}  // namespace

int main() {
    std::cout << "mode,T,routing,alpha,edge,inner,band,gamma,p50,p95,max,survival_mean,"
                 "unique_before,unique_saved,weight_bytes_saved_pct,anchor_hits,top1_hits\n"
              << std::setprecision(17);
    for (unsigned rows : {4U, 8U, 16U})
        for (const auto kind : {"zipf", "uniform", "burst"}) sweep(rows, kind);
}
