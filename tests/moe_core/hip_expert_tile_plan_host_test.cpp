// HIP grouped decode adapter: the shared expert_tile_plan, converted to the
// incumbent compact tables, equals build_compact's tables word for word at the
// incumbent tile heights (16/32/48 and whole-expert-sized). Identical tables =>
// the projection bodies read the same operands in the same order (bit-exact).
// Also verifies the wave-parallel build_compact_from_plan algorithm against the
// original serial-scan reference across wave32 (gfx1151) and wave64 (gfx950).
// Docs: wave4/merge/moeport-SPEC.md

#include "moe_core/hip_expert_tile_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace etp = strix::moe_core::expert_tile_plan;
namespace het = strix::moe_core::hip_expert_tiles;
namespace hip_arch = strix::hip::arch;

namespace {

constexpr unsigned kSentinel = 0xdeadbeefU;

struct Compact {
    unsigned count = 0U;
    std::vector<unsigned> experts, begins, rows, slots, inverse;
};

// Host replica of expert_batch_decode::build_compact (local_slots = false): experts
// ascending, each expert's assignments in slot order, split every `height`.
Compact incumbent(const std::vector<unsigned>& ids, const std::vector<unsigned>* status, unsigned top_k,
                  unsigned experts, unsigned height) {
    Compact c;
    const auto a_n = static_cast<unsigned>(ids.size());
    unsigned pairs = 0U;
    for (unsigned e = 0; e < experts; ++e) {
        std::vector<unsigned> mine;
        for (unsigned a = 0; a < a_n; ++a) {
            const bool live = !status || (*status)[a / top_k] == 0U;
            if (live && ids[a] == e) mine.push_back(a);
        }
        for (unsigned i = 0; i < mine.size(); ++i) {
            if (i % height == 0U) {
                c.experts.push_back(e);
                c.begins.push_back(pairs + i);
            }
            c.rows.push_back(mine[i] / top_k);
            c.slots.push_back(mine[i]);
        }
        pairs += static_cast<unsigned>(mine.size());
    }
    c.count = static_cast<unsigned>(c.experts.size());
    c.begins.push_back(pairs);
    return c;
}

Compact adapted(const std::vector<unsigned>& ids, const std::vector<unsigned>* status, unsigned rows,
                unsigned top_k, unsigned experts, unsigned height, bool& shared_equal) {
    const auto p = etp::plan_for(rows, top_k, experts, height);
    std::vector<unsigned> tiles(etp::tiles_len(p)), sorted(p.rows);
    het::build_host(ids.data(), status ? status->data() : nullptr, rows, top_k, experts, p, tiles.data(),
                    sorted.data());
    shared_equal = true;
    if (!status) {  // Same layout as the shared plan builder itself.
        std::vector<int> sids(ids.begin(), ids.end());
        std::vector<unsigned> t2(etp::tiles_len(p)), s2(p.rows);
        etp::build_host(sids.data(), rows, top_k, experts, p, t2.data(), s2.data());
        shared_equal = t2 == tiles && s2 == sorted;
    }
    const unsigned live = tiles[2U * p.max_ctas];
    Compact c;
    c.experts.resize(live);
    c.begins.resize(live + 1U);
    unsigned total = 0U;
    for (unsigned t = 0; t < live; ++t) total += het::tile_count(p, tiles.data(), t);
    c.rows.resize(total);
    c.slots.resize(total);
    het::to_compact_host(p, tiles.data(), sorted.data(), top_k, &c.count, c.experts.data(), c.begins.data(),
                         c.rows.data(), c.slots.data());
    return c;
}

// Exact replica of the original build_compact_from_plan algorithm (O(E*A) count,
// serial expert prefix, fill_expert, serial tile prefix, padded-tile unpack).
Compact original_build_compact_from_plan(const std::vector<unsigned>& ids, const std::vector<unsigned>* status,
                                         unsigned rows, unsigned top_k, unsigned experts, unsigned height,
                                         bool local_slots, bool write_slots, bool write_inverse) {
    const unsigned assignments = rows * top_k;
    const auto p = etp::plan_for(rows, top_k, experts, height);
    std::vector<unsigned> tiles(etp::tiles_len(p), 0U);
    std::vector<unsigned> sorted(p.rows, etp::kEmpty);
    std::vector<unsigned> lds_begins(p.max_ctas + 1U, 0U);
    het::clear(p, tiles.data(), sorted.data());

    const unsigned* st = status ? status->data() : nullptr;
    std::vector<unsigned> counts(experts, 0U);
    std::vector<unsigned> first_tile(experts, 0U);
    for (unsigned e = 0U; e < experts; ++e) {
        unsigned n = 0U;
        for (unsigned a = 0U; a < assignments; ++a)
            n += het::expert_at(ids.data(), st, top_k, experts, a) == e ? 1U : 0U;
        counts[e] = n;
    }
    unsigned live = 0U;
    for (unsigned e = 0U; e < experts; ++e) {
        first_tile[e] = live;
        live += counts[e] == 0U ? 0U : (counts[e] + p.tile - 1U) / p.tile;
    }
    tiles[2U * p.max_ctas] = live;
    for (unsigned e = 0U; e < experts; ++e) {
        if (counts[e] != 0U)
            het::fill_expert(ids.data(), st, assignments, top_k, experts, e, first_tile[e], p, tiles.data(),
                             sorted.data());
    }

    Compact out;
    out.count = kSentinel;
    out.experts.assign(p.max_ctas + 2U, kSentinel);
    out.begins.assign(p.max_ctas + 3U, kSentinel);
    out.rows.assign(assignments + 2U, kSentinel);
    out.slots.assign(assignments + 2U, kSentinel);
    out.inverse.assign(assignments + 2U, kSentinel);

    unsigned pairs = 0U;
    for (unsigned t = 0U; t < live; ++t) {
        lds_begins[t] = pairs;
        out.experts[t] = tiles[t];
        out.begins[t] = pairs;
        pairs += het::tile_count(p, tiles.data(), t);
    }
    out.begins[live] = pairs;
    out.count = live;

    for (unsigned i = 0U; i < live * p.tile; ++i) {
        const unsigned t = i / p.tile, j = i % p.tile;
        if (j >= het::tile_count(p, tiles.data(), t)) continue;
        const unsigned a = sorted[i];
        out.rows[lds_begins[t] + j] = a / top_k;
        if (write_slots) out.slots[lds_begins[t] + j] = local_slots ? a % top_k : a;
        if (write_inverse) out.inverse[a] = lds_begins[t] + j;
    }
    return out;
}

bool bytes_equal(const std::vector<unsigned>& a, const std::vector<unsigned>& b) {
    if (a.size() != b.size()) return false;
    return a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(unsigned)) == 0;
}

template<unsigned Experts, unsigned Threads, unsigned WaveWidth>
bool check_parallel_equiv(const char* label, const std::vector<unsigned>& ids, const std::vector<unsigned>* status,
                          unsigned rows, unsigned top_k, unsigned height, bool local_slots, bool write_slots,
                          bool write_inverse, unsigned& cases, unsigned& failures) {
    const unsigned assignments = rows * top_k;
    const auto p = etp::plan_for(rows, top_k, Experts, height);
    const auto ref =
        original_build_compact_from_plan(ids, status, rows, top_k, Experts, height, local_slots, write_slots,
                                         write_inverse);

    Compact got;
    got.count = kSentinel;
    got.experts.assign(p.max_ctas + 2U, kSentinel);
    got.begins.assign(p.max_ctas + 3U, kSentinel);
    got.rows.assign(assignments + 2U, kSentinel);
    got.slots.assign(assignments + 2U, kSentinel);
    got.inverse.assign(assignments + 2U, kSentinel);

    het::build_compact_from_plan_host<Experts, Threads, WaveWidth>(
        ids.empty() ? nullptr : ids.data(),
        (status && !status->empty()) ? status->data() : nullptr,
        assignments, top_k, p.tile, local_slots, &got.count, got.experts.data(), got.begins.data(), got.rows.data(),
        write_slots ? got.slots.data() : nullptr, write_inverse ? got.inverse.data() : nullptr);

    const bool ok = ref.count == got.count && got.count <= p.max_ctas && bytes_equal(ref.experts, got.experts) &&
                    bytes_equal(ref.begins, got.begins) && bytes_equal(ref.rows, got.rows) &&
                    bytes_equal(ref.slots, got.slots) && bytes_equal(ref.inverse, got.inverse);
    ++cases;
    if (!ok) {
        ++failures;
        std::printf("FAIL [%s] E=%u T=%u W=%u rows=%u K=%u h=%u local=%u slots=%u inv=%u (want_cnt=%u got_cnt=%u)\n",
                    label, Experts, Threads, WaveWidth, rows, top_k, height, unsigned{local_slots},
                    unsigned{write_slots}, unsigned{write_inverse}, ref.count, got.count);
    }
    return ok;
}

template<unsigned Experts, unsigned Threads>
void check_both_waves(const char* label, const std::vector<unsigned>& ids, const std::vector<unsigned>* status,
                      unsigned rows, unsigned top_k, unsigned height, bool local_slots, bool write_slots,
                      bool write_inverse, unsigned& cases, unsigned& failures) {
    check_parallel_equiv<Experts, Threads, hip_arch::kGfx1151.wave_size>(
        label, ids, status, rows, top_k, height, local_slots, write_slots, write_inverse, cases, failures);
    check_parallel_equiv<Experts, Threads, hip_arch::kGfx950.wave_size>(
        label, ids, status, rows, top_k, height, local_slots, write_slots, write_inverse, cases, failures);
}

void run_edge_cases(unsigned& cases, unsigned& failures) {
    // Static arch/geometry checks for gfx1151 (wave32) and gfx950 (wave64).
    static_assert(hip_arch::kGfx1151.wave_size == 32U);
    static_assert(hip_arch::kGfx950.wave_size == 64U);
    static_assert(het::detail::wave_count<32U, 32U>() == 1U);
    static_assert(het::detail::wave_count<32U, 64U>() == 1U);
    static_assert(het::detail::wave_count<96U, 64U>() == 2U);
    static_assert(het::detail::slice_count<128U, 128U, 32U>() == 4U);
    static_assert(het::detail::slice_count<128U, 128U, 64U>() == 2U);
    static_assert(het::detail::slice_count<256U, 256U, 32U>() == 8U);
    static_assert(het::detail::slice_count<256U, 256U, 64U>() == 4U);
    static_assert(het::detail::slice_count<512U, 512U, 32U>() == 4U);
    static_assert(het::detail::slice_count<1024U, 1024U, 64U>() == 2U);

    // 1. Empty batches (rows=0, top_k=0 and top_k=4).
    {
        const std::vector<unsigned> empty_ids;
        const std::vector<unsigned> empty_status;
        for (const unsigned k : {0U, 4U}) {
            check_both_waves<1U, 1U>("empty-e1-t1", empty_ids, nullptr, 0U, k, 16U, false, true, true, cases,
                                     failures);
            check_both_waves<1U, 32U>("empty-e1-t32", empty_ids, &empty_status, 0U, k, 16U, true, true, true, cases,
                                      failures);
            check_both_waves<64U, 64U>("empty-e64", empty_ids, nullptr, 0U, k, 16U, false, false, false, cases,
                                       failures);
            check_both_waves<128U, 128U>("empty-e128", empty_ids, &empty_status, 0U, k, 32U, false, true, true, cases,
                                         failures);
        }
    }

    // 2. Single expert (Experts == 1) across Threads = 1, 32, 64, single/multi-tile & invalid.
    {
        const std::vector<unsigned> one{0U};
        check_both_waves<1U, 1U>("e1-single-t1", one, nullptr, 1U, 1U, 16U, false, true, true, cases, failures);
        check_both_waves<1U, 32U>("e1-single-t32", one, nullptr, 1U, 1U, 1U, true, true, true, cases, failures);
        check_both_waves<1U, 64U>("e1-single-t64", one, nullptr, 1U, 1U, 16U, false, false, true, cases, failures);

        std::vector<unsigned> many(137U, 0U);
        many[0] = 1U;  // out-of-range for Experts == 1
        many[73] = std::numeric_limits<unsigned>::max();
        std::vector<unsigned> st(137U, 0U);
        st[17] = 1U;
        st[136] = 5U;
        check_both_waves<1U, 1U>("e1-many-t1", many, &st, 137U, 1U, 16U, false, true, true, cases, failures);
        check_both_waves<1U, 32U>("e1-many-t32", many, &st, 137U, 1U, 16U, true, true, true, cases, failures);
        check_both_waves<1U, 64U>("e1-many-t64", many, &st, 137U, 1U, 7U, false, true, true, cases, failures);
    }

    // 3. All-same expert (first, middle, last expert; includes duplicate ids within a row).
    for (const unsigned target : {0U, 31U, 63U}) {
        const unsigned rows = 41U, top_k = 4U;
        std::vector<unsigned> ids(rows * top_k, target);
        for (const unsigned h : {1U, 16U, 32U, 48U, rows * top_k}) {
            check_both_waves<64U, 64U>("all-same-e64", ids, nullptr, rows, top_k, h, false, true, true, cases,
                                       failures);
            check_both_waves<64U, 64U>("all-same-e64-local", ids, nullptr, rows, top_k, h, true, true, true, cases,
                                       failures);
        }
    }

    // 4. Skewed experts (hot expert spans many tiles, cold experts have 1 assignment, most empty).
    {
        const unsigned rows = 64U, top_k = 8U;
        std::vector<unsigned> ids(rows * top_k, 127U);
        for (unsigned r = 0U; r < rows; ++r) {
            if (r % 8U == 0U) ids[r * top_k + 0U] = 0U;
            if (r % 13U == 0U) ids[r * top_k + 3U] = 64U;
            if (r == 63U) ids[r * top_k + 7U] = 63U;
        }
        std::vector<unsigned> st(rows, 0U);
        st[0] = 1U;
        st[31] = 2U;
        for (const unsigned h : {1U, 16U, 32U, 48U}) {
            check_both_waves<128U, 128U>("skewed-e128", ids, &st, rows, top_k, h, false, true, true, cases, failures);
            check_both_waves<128U, 128U>("skewed-e128-noslots", ids, nullptr, rows, top_k, h, true, false, true, cases,
                                         failures);
        }
    }

    // 5. Max tiles: tile == 1 and boundary tile-full + 1 across many experts.
    {
        const unsigned rows = 32U, top_k = 8U;
        std::vector<unsigned> ids(rows * top_k);
        for (unsigned a = 0U; a < rows * top_k; ++a) ids[a] = a % 256U;
        check_both_waves<256U, 256U>("max-tiles-h1", ids, nullptr, rows, top_k, 1U, false, true, true, cases,
                                     failures);
        check_both_waves<256U, 256U>("max-tiles-h16", ids, nullptr, rows, top_k, 16U, true, true, true, cases,
                                     failures);

        // Every active expert has (h + 1) assignments -> 2 tiles each, stressing tile-prefix boundaries.
        const unsigned h = 16U;
        const unsigned mrows = 34U, mk = 4U;
        std::vector<unsigned> mids(mrows * mk);
        for (unsigned a = 0U; a < mrows * mk; ++a) mids[a] = a / (h + 1U);
        check_both_waves<32U, 32U>("boundary-h16-plus1-e32", mids, nullptr, mrows, mk, h, false, true, true, cases,
                                   failures);
    }

    // 6. Invalid routes: all out-of-range, all failed rows, and mixed invalid + valid.
    {
        const unsigned rows = 25U, top_k = 4U;
        const std::vector<unsigned> all_oob(rows * top_k, 64U);
        check_both_waves<64U, 64U>("invalid-all-oob", all_oob, nullptr, rows, top_k, 16U, false, true, true, cases,
                                   failures);

        std::vector<unsigned> valid_ids(rows * top_k);
        for (unsigned a = 0U; a < rows * top_k; ++a) valid_ids[a] = a % 64U;
        const std::vector<unsigned> all_failed(rows, 1U);
        check_both_waves<64U, 64U>("invalid-all-failed", valid_ids, &all_failed, rows, top_k, 16U, true, true, true,
                                   cases, failures);

        std::vector<unsigned> mixed = valid_ids;
        std::vector<unsigned> mixed_st(rows, 0U);
        for (unsigned a = 0U; a < rows * top_k; ++a) {
            if (a % 5U == 0U) mixed[a] = 64U;
            if (a % 11U == 0U) mixed[a] = std::numeric_limits<unsigned>::max();
        }
        for (unsigned r = 0U; r < rows; ++r) {
            if (r % 3U == 0U) mixed_st[r] = r + 1U;
        }
        check_both_waves<64U, 64U>("invalid-mixed", mixed, &mixed_st, rows, top_k, 16U, false, true, true, cases,
                                   failures);
        check_both_waves<64U, 64U>("invalid-mixed-local-noinv", mixed, &mixed_st, rows, top_k, 7U, true, true, false,
                                   cases, failures);
    }

    // 7. Partial waves on wave64 (Threads=32, Threads=96) and slice-capped large Experts (512, 1024).
    {
        std::mt19937 rng(950U);
        // Partial wave on wave64: Experts=96, Threads=96 (1 full wave64 + 1 partial 32-lane wave).
        {
            const unsigned rows = 37U, top_k = 6U;
            std::vector<unsigned> ids(rows * top_k);
            std::vector<unsigned> st(rows, 0U);
            for (unsigned a = 0U; a < rows * top_k; ++a) ids[a] = static_cast<unsigned>(rng() % 104U);  // ~8% OOB
            st[5] = 1U;
            st[36] = 3U;
            check_both_waves<96U, 96U>("partial-wave-e96", ids, &st, rows, top_k, 16U, false, true, true, cases,
                                       failures);
            check_both_waves<96U, 96U>("partial-wave-e96-h1", ids, &st, rows, top_k, 1U, true, true, true, cases,
                                       failures);
        }
        // Capped slices: Experts=512 (kSlices=4 < kWaves), Experts=1024 (kSlices=2 < kWaves).
        {
            const unsigned rows = 48U, top_k = 8U;
            std::vector<unsigned> ids512(rows * top_k);
            std::vector<unsigned> ids1024(rows * top_k);
            for (unsigned a = 0U; a < rows * top_k; ++a) {
                ids512[a] = static_cast<unsigned>(rng() % 540U);
                ids1024[a] = static_cast<unsigned>(rng() % 1060U);
            }
            check_both_waves<512U, 512U>("capped-slices-e512", ids512, nullptr, rows, top_k, 16U, false, true, true,
                                         cases, failures);
            check_both_waves<1024U, 1024U>("capped-slices-e1024", ids1024, nullptr, rows, top_k, 16U, true, true, true,
                                           cases, failures);
        }
    }
}

}  // namespace

int main() {
    std::mt19937 rng(1151U);
    unsigned cases = 0U, failures = 0U;
    for (const unsigned experts : {8U, 64U, 128U, 256U}) {
        for (const unsigned top_k : {1U, 4U, 8U}) {
            if (top_k > experts) continue;
            for (const unsigned rows : {1U, 2U, 4U, 8U, 16U, 17U, 33U, 64U}) {
                for (const unsigned height : {16U, 32U, 48U, rows * top_k}) {
                    for (unsigned trial = 0; trial < 4U; ++trial) {
                        // Distinct ids per row (router contract); trial 3 skews to few experts.
                        std::vector<unsigned> ids(rows * top_k);
                        const unsigned span = trial == 3U ? (top_k > 4U ? top_k : 4U) : experts;
                        for (unsigned r = 0; r < rows; ++r) {
                            std::vector<unsigned> pool(span < experts ? span : experts);
                            for (unsigned i = 0; i < pool.size(); ++i) pool[i] = i;
                            std::shuffle(pool.begin(), pool.end(), rng);
                            for (unsigned k = 0; k < top_k; ++k) ids[r * top_k + k] = pool[k];
                        }
                        std::vector<unsigned> status(rows, 0U);
                        if (trial == 2U) status[rows / 2U] = 1U;
                        const auto* st = trial == 2U ? &status : nullptr;
                        bool shared_equal = false;
                        const auto want = incumbent(ids, st, top_k, experts, height);
                        const auto got = adapted(ids, st, rows, top_k, experts, height, shared_equal);
                        const bool ok = shared_equal && want.count == got.count && want.experts == got.experts &&
                                        want.begins == got.begins && want.rows == got.rows &&
                                        want.slots == got.slots &&
                                        got.count <= etp::plan_for(rows, top_k, experts, height).max_ctas;
                        ++cases;
                        if (!ok) {
                            ++failures;
                            std::printf("FAIL E=%u K=%u rows=%u h=%u trial=%u\n", experts, top_k, rows, height,
                                        trial);
                        }
                        if (experts == 8U) {
                            check_both_waves<8U, 32U>("rand-e8", ids, st, rows, top_k, height, trial == 1U, true, true,
                                                      cases, failures);
                        } else if (experts == 64U) {
                            check_both_waves<64U, 64U>("rand-e64", ids, st, rows, top_k, height, trial == 1U, true,
                                                       true, cases, failures);
                        } else if (experts == 128U) {
                            check_both_waves<128U, 128U>("rand-e128", ids, st, rows, top_k, height, trial == 1U, true,
                                                         true, cases, failures);
                        } else if (experts == 256U) {
                            check_both_waves<256U, 256U>("rand-e256", ids, st, rows, top_k, height, trial == 1U, true,
                                                         true, cases, failures);
                        }
                    }
                }
            }
        }
    }
    run_edge_cases(cases, failures);
    std::printf("hip expert tile plan: %u cases, %u failures\n", cases, failures);
    return failures == 0U ? 0 : 1;
}
