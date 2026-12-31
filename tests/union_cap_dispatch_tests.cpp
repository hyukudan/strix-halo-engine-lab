#include "strix/moe/union_cap_dispatch.hpp"

#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using strix::profile::all_on::Tier;

void set_switch(const char* value) {
    constexpr auto name = "STRIX_NANO_UNION_CAP";
#ifdef _WIN32
    const int status = _putenv_s(name, value ? value : "");
#else
    const int status = value ? setenv(name, value, 1) : unsetenv(name);
#endif
    if (status != 0) throw std::runtime_error("cannot set union cap switch");
}

void verify(Tier tier, unsigned rows, unsigned layer, unsigned expected, unsigned k = 6) {
    const unsigned slots = rows * k;
    std::vector<std::uint32_t> ids(slots);
    std::iota(ids.begin(), ids.end(), 0U);
    std::vector<float> weights(slots, 0.125f), outputs(slots * 2, -2.0f);
    // Late winners have lower survival-weighted scores than early non-winners.
    for (unsigned r = 0; r < rows; ++r) weights[r * k + r % k] = 0.375f;
    const auto original = weights;
    const bool bypass = expected == slots;
    const std::vector<float> survival = bypass ? std::vector<float>{}
        : std::vector<float>{1, 1, 0.8f, 0.6f, 0.4f, 0.2f, 0.01f, 0};
    const auto result = strix::moe::dispatch_union_cap(
        tier, layer, 8, rows, k, 512, ids, weights, outputs, survival);
    if (result.stats.bypassed != bypass || result.stats.u_before != slots ||
        result.stats.protected_count != k + rows - 1 ||
        result.stats.u_after != expected || result.plan.header.count != expected)
        throw std::runtime_error("unexpected cap or bypass");

    unsigned entry = 0;
    for (unsigned i = 0; i < slots; ++i) {
        const unsigned row = i / k;
        const bool kept = entry < expected && result.plan.entries[entry].expert == ids[i];
        if ((bypass || row == 0 || i % k == row % k) && !kept)
            throw std::runtime_error("lost protected expert");
        if (kept && result.plan.entries[entry++].slot[row] != i % k)
            throw std::runtime_error("moved router slot");
        if (weights[i] != (kept ? original[i] : 0.0f) ||
            outputs[2 * i] != (kept ? -2.0f : 0.0f) || outputs[2 * i + 1] != outputs[2 * i])
            throw std::runtime_error("slot buffers disagree with plan");
    }
    if (entry != expected) throw std::runtime_error("invalid compact plan");
}
}  // namespace

int main() {
    static_assert(strix::moe::nano_union_policy(Tier::fast).gamma == 0.5f);
    static_assert(strix::moe::nano_union_policy(Tier::turbo).gamma == 0.5f);
    set_switch(nullptr);
    verify(Tier::turbo, 8, 3, 48);
    verify(Tier::turbo, 8, 3, 80, 10);
    set_switch("1");
    for (unsigned layer = 0; layer < 8; ++layer) {
        const bool edge = layer < 2 || layer >= 6;
        verify(Tier::exact, 8, layer, 48);
        verify(Tier::fast, 8, layer, edge ? 48 : 44);
        verify(Tier::turbo, 8, layer, edge ? 44 : 36);
        // All 80 experts distinct, including the last row's zero-survival winner.
        verify(Tier::exact, 8, layer, 80, 10);
        verify(Tier::fast, 8, layer, edge ? 77 : 69, 10);
        verify(Tier::turbo, 8, layer, edge ? 69 : 54, 10);
        verify(Tier::turbo, 7, layer, 70, 10);
        verify(Tier::turbo, 8, layer, 64, 8);
        for (auto tier : {Tier::exact, Tier::fast, Tier::turbo}) verify(tier, 4, layer, 24);
    }
    set_switch("0");
    verify(Tier::fast, 8, 3, 80, 10);
    verify(Tier::fast, 8, 3, 48);
}
