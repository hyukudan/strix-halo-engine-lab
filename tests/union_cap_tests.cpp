#include "strix/moe/union_cap.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>

namespace {
using namespace strix::moe;
using strix::profile::all_on::Tier;
static_assert(std::is_trivially_copyable_v<CapResult>);
constexpr UnionPolicy defaults{};
static_assert(defaults.budget(1, 6) == 64 && defaults.budget(2, 6) == 44 &&
              defaults.budget(3, 6) == 44 && defaults.budget(4, 6) == 64);

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (false)

constexpr std::array<float, 3> survival{1, 1, 0.5f};
struct Chain {
    std::array<unsigned, 9> ids{0, 1, 2, 9, 3, 8, 4, 5, 6};
    std::array<float, 9> w{0.5f, 0.25f, 0.25f, 0.125f, 0.75f, 0.125f, 0.5f, 0.25f, 0.25f};
    std::array<float, 18> out{};

    Chain() {
        for (unsigned i = 0; i < out.size(); ++i) out[i] = static_cast<float>(i + 1);
    }

    CapStats run(unsigned budget, Tier tier = Tier::fast, std::span<const float> s = survival,
                 float gamma = 1, unsigned layer = 2) {
        const auto before = *this;
        const auto [plan, stats] = cap_union(tier, {9, budget, 2, gamma}, layer, 5, 3, 3, 10, ids, w, out, s);
        const auto original = expert_union::build(ids, 3, 3, 10);
        CHECK(stats.u_before == original.size());
        CHECK(stats.u_after == plan.header.count);
        CHECK(stats.u_after == (stats.bypassed ? stats.u_before : budget));
        unsigned next = 0;
        for (const auto& entry : original) {
            const bool kept = next < stats.u_after && plan.entries[next].expert == entry.expert;
            for (unsigned r = 0; r < 3; ++r) {
                if (kept) CHECK(plan.entries[next].slot[r] == entry.slot[r]);
                if (entry.slot[r] == expert_union::no_slot) continue;
                const unsigned slot = 3 * r + entry.slot[r];
                CHECK(w[slot] == (kept ? before.w[slot] : 0));
                for (unsigned j = slot * 2; j < slot * 2 + 2; ++j)
                    CHECK(out[j] == (kept ? before.out[j] : 0));
            }
            if (kept) ++next;
        }
        CHECK(next == stats.u_after);
        for (unsigned r = 0; r < 3; ++r) {
            float lost = 0;
            for (unsigned j = 3 * r; j < 3 * r + 3; ++j) lost += before.w[j] - w[j];
            CHECK(lost == stats.discarded_mass[r]);
        }
        return stats;
    }
};
}  // namespace

int main() {
    for (unsigned b = 0; b <= 10; ++b) {
        Chain c;
        const auto stats = c.run(b);
        CHECK(stats.protected_count == 5 && stats.u_before == 9);
        CHECK(stats.bypassed == (b < 5 || b >= 9));
        CHECK(c.w[0] && c.w[1] && c.w[2] && c.w[4] && c.w[6]);
        if (b == 6) CHECK(c.w[7] && !c.w[3] && !c.w[5] && !c.w[8]); // Four-way tie, id 5 wins.
    }
    CHECK(Chain{}.run(6, Tier::exact, {}).bypassed);
    CHECK(Chain{}.run(9, Tier::fast, {}).bypassed);
    for (unsigned layer : {0U, 1U, 3U, 4U}) CHECK(Chain{}.run(6, Tier::fast, {}, 1, layer).bypassed);
    Chain duplicate;
    duplicate.ids = {0, 1, 2, 0, 1, 2, 0, 1, 2};
    const auto d = duplicate.run(3, Tier::fast, {});
    CHECK(d.bypassed && d.u_before == 3 && d.protected_count == 3);

    Chain repeated;
    repeated.ids[8] = 9;
    CHECK(!repeated.run(6, Tier::turbo).bypassed);
    CHECK(repeated.w[3] && repeated.w[8] && !repeated.w[7]);
    Chain squared;
    CHECK(!squared.run(6, Tier::fast, survival, 2).bypassed);
    CHECK(squared.w[5] && !squared.w[7]);
    Chain tied;
    tied.w[3] = tied.w[4];
    CHECK(!tied.run(5).bypassed);
    CHECK(tied.w[3] && !tied.w[4]);

    for (const auto& invalid : std::vector<std::vector<float>>{
             {}, {1, 1}, {0, 0, 0}, {1, 0, 1}, {1, 1, -1}, {1, 1, std::numeric_limits<float>::quiet_NaN()}}) {
        Chain c;
        const auto before = c;
        try {
            c.run(6, Tier::fast, invalid);
            CHECK(false);
        } catch (const std::invalid_argument&) {
            CHECK(c.w == before.w && c.out == before.out);
        }
    }
}
