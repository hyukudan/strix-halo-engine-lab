#include "strix/moe/routed_window_batch.hpp"

#include <cstdint>
#include <iostream>
#include <vector>

namespace {

constexpr bool supported_windows() {
    using strix::moe::routed_window_single_read_supported;
    for (std::uint32_t rows = 0; rows <= 128U; ++rows) {
        const bool expected = rows == 8U || rows == 16U || rows == 32U;
        if (routed_window_single_read_supported(rows, true, false) != expected ||
            routed_window_single_read_supported(rows, false, false) ||
            routed_window_single_read_supported(rows, true, true)) return false;
    }
    return true;
}
static_assert(supported_windows());

constexpr bool batch_round_trips(std::uint32_t expert, std::uint32_t begin, std::uint32_t count) {
    using namespace strix::moe;
    const auto batch = unpack_routed_window_batch(pack_routed_window_batch({expert, begin, count}));
    return batch.expert == expert && batch.begin == begin && batch.count == count;
}
static_assert(batch_round_trips(0U, 0U, 1U));
static_assert(batch_round_trips(511U, 319U, 1U));
static_assert(batch_round_trips(511U, 304U, 16U));

bool batch_round_trip() {
    for (std::uint32_t expert = 0; expert < 512U; ++expert) {
        for (std::uint32_t begin = 0; begin < 320U; ++begin) {
            for (std::uint32_t count = 1U; count <= 16U && begin + count <= 320U; ++count) {
                if (!batch_round_trips(expert, begin, count)) return false;
            }
        }
    }
    return true;
}

// Host model of the decode CSR prologue (experts in order, batches of at most cap = rows assignments) and of the float down
// grid (ceil(rows/G) row groups per possible batch). The early dead-block test must select exactly the blocks the incumbent
// order runs after its status scan, and those blocks must cover every assignment once.
struct DeadBlockCount {
    std::uint64_t blocks = 0, live = 0;
};

bool early_test_matches(std::uint32_t rows, std::uint32_t seed, bool failed, DeadBlockCount& count) {
    constexpr std::uint32_t experts = 256U, top_k = 8U, group = 2U;
    std::uint32_t state = seed * 2654435761U + rows;
    const auto next = [&state] { state = state * 1664525U + 1013904223U; return state >> 8U; };
    std::vector<std::uint32_t> per_expert(experts, 0U);
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::vector<bool> used(experts, false);
        std::uint32_t first = 0;
        for (std::uint32_t k = 0; k < top_k;) {
            auto e = next() % experts;
            // Every fourth row repeats its first expert in slot 1: distinct repeated slots stay in one batch.
            if (r % 4U == 0U && k == 1U) e = first;
            else if (used[e]) continue;
            if (k == 0U) first = e;
            used[e] = true;
            ++per_expert[e];
            ++k;
        }
    }
    std::vector<std::uint32_t> begins;
    std::uint32_t offset = 0;
    for (const auto n : per_expert) {
        for (std::uint32_t b = 0; b * rows < n; ++b) begins.push_back(offset + b * rows);
        offset += n;
    }
    const auto live_batches = failed ? 0U : static_cast<std::uint32_t>(begins.size());
    begins.push_back(offset);
    const auto groups = (rows + group - 1U) / group;
    std::vector<std::uint32_t> covered(offset, 0U);
    for (std::uint32_t y = 0; y < rows * top_k; ++y) {
        for (std::uint32_t g = 0; g < groups; ++g) {
            ++count.blocks;
            // Incumbent order: scan, then the batch and group tests (no failure in this model unless 'failed').
            const bool incumbent = !failed && y < live_batches && begins[y] + g * group < begins[y + 1U];
            const bool early = y < live_batches &&
                strix::moe::routed_window_block_live(y, live_batches, begins[y] + g * group, begins[y + 1U]);
            if (incumbent != early) return false;
            if (!early) continue;
            ++count.live;
            for (auto a = begins[y] + g * group; a < begins[y + 1U] && a < begins[y] + (g + 1U) * group; ++a) ++covered[a];
        }
    }
    for (const auto c : covered) if (c != (failed ? 0U : 1U)) return false;
    return true;
}

// The union workspace binding of both routed known-rows preparations (float / A8 and exact): one window requires the
// workspace identity of its first row; a cohort union, whose owner may be any of its sessions, does not.
bool workspace_identity() {
    using strix::moe::routed_window_workspace_identity_admitted;
    static_assert(routed_window_workspace_identity_admitted(false, 7U, 7U));
    static_assert(!routed_window_workspace_identity_admitted(false, 7U, 9U));
    static_assert(routed_window_workspace_identity_admitted(true, 7U, 9U));
    // A cohort of three sessions enqueued by each owner in turn: every owner is admitted, as a window of each is.
    constexpr std::uint64_t sessions[] = {0x1111U, 0x2222U, 0x3333U};
    for (const auto owner : sessions) {
        if (!routed_window_workspace_identity_admitted(true, owner, sessions[0])) return false;
        if (routed_window_workspace_identity_admitted(false, owner, sessions[0]) != (owner == sessions[0])) return false;
    }
    return true;
}

// Singleton batches of the packed CSR: exactly the batches of one assignment, and with the direct form each
// assignment is still computed once (a singleton block by its direct form, the rest by the staged form).
bool singletons(std::uint32_t rows, std::uint32_t seed, std::uint64_t& batches, std::uint64_t& single) {
    constexpr std::uint32_t experts = 256U, top_k = 8U;
    std::uint32_t state = seed * 2246822519U + rows;
    const auto next = [&state] { state = state * 1664525U + 1013904223U; return state >> 8U; };
    std::vector<std::uint32_t> per_expert(experts, 0U);
    for (std::uint32_t r = 0; r < rows; ++r) {
        std::vector<bool> used(experts, false);
        for (std::uint32_t k = 0; k < top_k;) {
            const auto e = next() % experts;
            if (used[e]) continue;
            used[e] = true;
            ++per_expert[e];
            ++k;
        }
    }
    const std::uint32_t cap = rows == 16U ? 16U : 8U;
    std::uint32_t offset = 0;
    std::vector<std::uint32_t> covered(rows * top_k, 0U);
    for (std::uint32_t e = 0; e < experts; ++e) {
        for (std::uint32_t b = 0; b * cap < per_expert[e]; ++b) {
            const auto count = per_expert[e] - b * cap < cap ? per_expert[e] - b * cap : cap;
            const auto batch = strix::moe::unpack_routed_window_batch(
                strix::moe::pack_routed_window_batch({e, offset + b * cap, count}));
            ++batches;
            const bool direct = strix::moe::routed_window_singleton(batch.count);
            if (direct != (count == 1U)) return false;
            single += direct ? 1U : 0U;
            // Direct form: the one assignment at batch.begin. Staged form: every assignment of the batch.
            for (std::uint32_t a = batch.begin; a < batch.begin + (direct ? 1U : batch.count); ++a) ++covered[a];
        }
        offset += per_expert[e];
    }
    for (const auto c : covered) if (c != 1U) return false;
    return true;
}

} // namespace

int main() {
    if (!batch_round_trip()) {
        std::cerr << "Routed-window batch contract failed\n";
        return 1;
    }
    std::cout << "ROUTED_WINDOW_BATCH PASS rows=8,16,32 experts=512 assignments=320 cap=16\n";
    for (const std::uint32_t rows : {8U, 16U, 32U}) {
        DeadBlockCount count, failed;
        for (std::uint32_t seed = 1; seed <= 64U; ++seed) {
            if (!early_test_matches(rows, seed, false, count) || !early_test_matches(rows, seed, true, failed) ||
                failed.live != 0U) {
                std::cerr << "Routed-window dead-block test failed rows=" << rows << " seed=" << seed << '\n';
                return 1;
            }
        }
        std::cout << "ROUTED_WINDOW_DEAD_BLOCKS PASS rows=" << rows << " live_per_mille="
                  << (1000U * count.live / count.blocks) << '\n';
    }
    if (!workspace_identity()) {
        std::cerr << "Routed-window workspace identity test failed\n";
        return 1;
    }
    std::cout << "ROUTED_WINDOW_WORKSPACE_IDENTITY PASS window=same cohort=any-owner\n";
    for (const std::uint32_t rows : {8U, 16U, 32U}) {
        std::uint64_t batches = 0, single = 0;
        for (std::uint32_t seed = 1; seed <= 64U; ++seed)
            if (!singletons(rows, seed, batches, single)) {
                std::cerr << "Routed-window singleton test failed rows=" << rows << " seed=" << seed << '\n';
                return 1;
            }
        std::cout << "ROUTED_WINDOW_SINGLETON PASS rows=" << rows << " singleton_per_mille=" << (1000U * single / batches) << '\n';
    }
}
