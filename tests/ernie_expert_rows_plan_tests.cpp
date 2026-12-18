// Expert-major rows (core/dense_linear enqueue_expert_rows + moe_core/expert_rows_plan.hpp), host side of the invariant: a
// (row, expert) slot's projection value is the declared row-sweep dot of its weight row and its input row, so it does not depend
// on the tile it lands in or on the rows that share the launch. The test builds the CSR-by-expert tile list the device planner
// builds (assignments of an expert in ascending flat order, tiles of `cap`), runs the kernel's slot mapping (flat = row * top_k
// + slot, input row = flat / divisor, unused tile rows alias live row 0 and are not stored) with the declared row_sweep_dot, and
// requires the bits of the per-slot evaluation for every cap, for a full batch and for one-row batches; it also checks the
// planner's tile capacity bound on uniform, same-experts and rotating routes.
#include "ernie/ffn_witness.hpp"
#include "ernie/hip/ffn_geometry.hpp"
#include "attn_core/declared_order_reference.hpp"

#include <array>
#include <limits>
#include "moe_core/expert_rows_plan.hpp"
#include "strix/moe/expert_union.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
namespace er = strix::moe_core::expert_rows;
namespace dor = strix::attn_core::declared_order;
constexpr unsigned kExperts = 512U, kTopK = 10U, kIn = 64U, kOut = 5U;

#define ER_CHECK(c, ...) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); std::exit(1); } } while (0)

struct Plan {
    std::vector<unsigned> offsets, tile_expert, tile_begin, rows, slots;
};

// owner = [first, end): the two-rank plan keeps only this rank's experts (moe_core::expert_rows OwnedPolicy::kept).
Plan plan(const std::vector<std::uint32_t>& ids, unsigned rows, unsigned cap, unsigned first = 0U, unsigned end = kExperts) {
    Plan p;
    const auto kept = [&](std::uint32_t e) { return e >= first && e < end; };
    p.offsets.assign(kExperts + 1U, 0U);
    for (const auto e : ids)
        if (kept(e)) ++p.offsets[e + 1U];
    for (unsigned e = 0; e < kExperts; ++e) p.offsets[e + 1U] += p.offsets[e];
    p.rows.resize(p.offsets[kExperts]);
    p.slots.resize(p.offsets[kExperts]);
    std::vector<unsigned> at(p.offsets.begin(), p.offsets.end() - 1);
    for (unsigned a = 0; a < rows * kTopK; ++a) {
        if (!kept(ids[a])) continue;
        const unsigned i = at[ids[a]]++;
        p.rows[i] = a / kTopK;
        p.slots[i] = a % kTopK;
    }
    for (unsigned e = 0; e < kExperts; ++e)
        for (unsigned b = p.offsets[e]; b < p.offsets[e + 1U]; b += cap) {
            p.tile_expert.push_back(e);
            p.tile_begin.push_back(b);
        }
    return p;
}

std::vector<std::uint32_t> route(std::mt19937& rng, unsigned rows, int mode) {
    std::vector<std::uint32_t> ids(std::size_t{rows} * kTopK);
    for (unsigned r = 0; r < rows; ++r) {
        std::vector<std::uint32_t> all(kExperts);
        std::iota(all.begin(), all.end(), 0U);
        std::shuffle(all.begin(), all.end(), rng);
        std::vector<std::uint32_t> pick(all.begin(), all.begin() + kTopK);
        if (mode == 1) std::iota(pick.begin(), pick.end(), 7U);  // every row the same 10 experts
        if (mode == 2)                                           // rotating experts
            for (unsigned k = 0; k < kTopK; ++k) pick[k] = (r * 3U + k) % kExperts;
        std::sort(pick.begin(), pick.end());
        std::copy(pick.begin(), pick.end(), ids.begin() + std::ptrdiff_t{r} * kTopK);
    }
    return ids;
}

void check_verify_union(const std::vector<std::uint32_t>& ids, unsigned rows) {
    const unsigned cap = er::verify_tile_rows(rows, kTopK);
    ER_CHECK(cap == (rows <= 4U ? 4U : 8U), "verify cap for %u rows", rows);
    const auto groups = strix::moe::expert_union::build(ids, rows, kTopK, kExperts);
    const auto csr = plan(ids, rows, cap);
    ER_CHECK(csr.tile_expert.size() == groups.size(), "one CSR tile per expert in %u verify rows", rows);
    for (const auto& entry : groups) {
        const unsigned begin = csr.offsets[entry.expert], end = csr.offsets[entry.expert + 1U];
        unsigned a = begin;
        for (unsigned row = 0; row < rows; ++row) {
            if (entry.slot[row] == strix::moe::expert_union::no_slot) continue;
            ER_CHECK(a < end && csr.rows[a] == row && csr.slots[a] == entry.slot[row],
                     "verify union expert %u row %u slot differs", entry.expert, row);
            ++a;
        }
        ER_CHECK(a == end, "extra CSR assignments for expert %u", entry.expert);
    }
}

void check_sweep_capacity() {
    namespace dev = strix::ernie::device;
    static_assert(dev::kFfnExperts == kExperts && dev::kFfnTopK == kTopK);
    constexpr auto held = dev::ffn_chunk_rows(8192U, false, false);
    static_assert(held == 128U);
    static_assert(dev::ffn_moe_bytes(held) == 103444ULL * 4U * held);
    static_assert(dev::ffn_moe_bytes(8192U) - dev::ffn_moe_bytes(held) == 103444ULL * 4U * (8192U - 128U));
    for (unsigned capacity : {1U, 8U, 16U, 17U, 63U, 64U, 127U, 128U, 129U, 204U, 205U, 2048U, 8192U}) {
        for (unsigned flags = 0U; flags < 8U; ++flags) {
            const bool tp = (flags & 1U) != 0U, grouped = (flags & 2U) != 0U, iu4 = (flags & 4U) != 0U;
            const auto reserved = dev::ffn_chunk_rows(capacity, tp, grouped, iu4);
            ER_CHECK(reserved == (flags ? capacity : std::min(capacity, 128U)), "scratch route %u", flags);
            for (const bool active : {false, grouped || iu4}) {
                const auto step = dev::ffn_chunk_rows(reserved, tp, active);
                const auto old_step = tp || active ? capacity : std::min(capacity, 128U);
                ER_CHECK(step == old_step && step <= reserved, "changed FFN pass boundaries");
                for (unsigned first = 0; first < capacity; first += step) {
                    const unsigned n = std::min(step, capacity - first);
                    const auto tables = er::table_words<kExperts, kTopK>(reserved, dev::kFfnTileMin);
                    const auto tiles = er::tile_capacity(n, kTopK, kExperts, dev::kFfnTileMin);
                    const auto required = 2ULL * kExperts + 2ULL * tiles + 2ULL * n * kTopK + 4ULL;
                    ER_CHECK(required <= tables, "planner capacity for %u of %u", n, reserved);
                }
            }
        }
    }
}

void check_ffn_witness() {
    using namespace ernie_fixture;
    Routes whole, tail;
    const std::array ids{2U, 5U};
    const std::array weights{0.25F, 0.75F};
    ER_CHECK(!whole.append(ids, weights, 3U) && whole.ids.empty(), "incomplete chunk");
    ER_CHECK(whole.append(ids, weights, 2U) && whole.append(ids, weights, 2U) &&
             tail.append(ids, weights, 2U) && whole.matches(tail, 2U), "complete multi-chunk route");
    tail.ids[0] = 3U;
    ER_CHECK(!whole.matches(tail, 2U), "bad expert must fail");
    tail.ids[0] = 2U;
    tail.weights[0] = 0.5F;
    ER_CHECK(!whole.matches(tail, 2U), "bad weight must fail");
    FfnWitness evidence{};
    ER_CHECK(evidence.pass(), "unchanged FFN must pass");
    for (auto* field : {&evidence.ids, &evidence.weights, &evidence.routes, &evidence.image, &evidence.output, &evidence.batch}) {
        *field = 1U;
        ER_CHECK(!evidence.pass(), "FFN CHECK must fail the fixture");
        *field = 0U;
    }
    evidence.rms = std::numeric_limits<double>::quiet_NaN();
    ER_CHECK(!evidence.pass(), "non-finite host comparison");
}

float bf16(float v) {
    std::uint32_t b;
    std::memcpy(&b, &v, 4);
    b &= 0xffff0000U;
    std::memcpy(&v, &b, 4);
    return v;
}
}  // namespace

int main() {
    check_sweep_capacity();
    check_ffn_witness();
    std::mt19937 rng(11U);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> weights(std::size_t{kExperts} * kOut * kIn);
    for (auto& w : weights) w = dist(rng);
    for (const unsigned rows : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 16U, 37U, 127U, 128U, 129U, 300U}) {
        for (int mode = 0; mode < 3; ++mode) {
            const auto ids = route(rng, rows, mode);
            if (rows >= 2U && rows <= 8U) check_verify_union(ids, rows);
            std::vector<float> x(std::size_t{rows} * kIn);
            for (auto& v : x) v = bf16(dist(rng));
            const auto value = [&](unsigned expert, unsigned row, unsigned o) {
                return dor::row_sweep_dot(weights.data() + (std::size_t{expert} * kOut + o) * kIn, x.data() + std::size_t{row} * kIn, kIn);
            };
            for (const unsigned cap : {4U, 8U, 16U}) {
                const Plan p = plan(ids, rows, cap);
                ER_CHECK(p.tile_expert.size() <= er::tile_capacity(rows, kTopK, kExperts, 4U),
                         "tile capacity %zu > bound %u (rows %u mode %d cap %u)", p.tile_expert.size(),
                         er::tile_capacity(rows, kTopK, kExperts, 4U), rows, mode, cap);
                std::vector<float> got(std::size_t{rows} * kTopK * kOut, -1.0F);
                std::vector<unsigned> stored(std::size_t{rows} * kTopK, 0U);
                for (std::size_t t = 0; t < p.tile_expert.size(); ++t) {
                    const unsigned e = p.tile_expert[t], begin = p.tile_begin[t];
                    const unsigned count = std::min(cap, p.offsets[e + 1U] - begin);
                    for (unsigned r = 0; r < cap; ++r) {  // unused rows alias row 0 and are not stored
                        const unsigned a = begin + (r < count ? r : 0U), flat = p.rows[a] * kTopK + p.slots[a];
                        for (unsigned o = 0; o < kOut; ++o) {
                            const float v = value(e, flat / kTopK, o);
                            if (r < count) got[std::size_t{flat} * kOut + o] = v;
                        }
                        if (r < count) ++stored[flat];
                    }
                }
                for (unsigned f = 0; f < rows * kTopK; ++f) {
                    ER_CHECK(stored[f] == 1U, "slot %u stored %u times (rows %u mode %d cap %u)", f, stored[f], rows, mode, cap);
                    for (unsigned o = 0; o < kOut; ++o) {
                        const float want = value(ids[f], f / kTopK, o);
                        ER_CHECK(std::memcmp(&want, &got[std::size_t{f} * kOut + o], 4) == 0, "slot %u output %u differs", f, o);
                    }
                }
                // Batch invariance: a row planned alone (a one-row batch) stores the bits it has in the full batch.
                for (unsigned r = 0; r < std::min(rows, 3U); ++r) {
                    const std::vector<std::uint32_t> one(ids.begin() + std::ptrdiff_t{r} * kTopK, ids.begin() + std::ptrdiff_t{r + 1U} * kTopK);
                    const Plan q = plan(one, 1U, cap);
                    for (std::size_t t = 0; t < q.tile_expert.size(); ++t) {
                        const unsigned e = q.tile_expert[t], a = q.tile_begin[t], slot = q.slots[a];
                        for (unsigned o = 0; o < kOut; ++o) {
                            const float v = value(e, r, o);
                            ER_CHECK(std::memcmp(&v, &got[std::size_t{r * kTopK + slot} * kOut + o], 4) == 0, "single row %u differs", r);
                        }
                    }
                }
            }
        }
    }
    // Two-rank decode / verify widths (FfnLayer::chunk_tp): the one-rank pick (verify tiles, then the tile policy), the
    // plan pruned to each rank's half of the experts. Every owned slot is stored once with its slot-path bits, no peer
    // slot is stored, and the two ranks' plans together store every slot exactly once (the owner join is complete).
    const auto pick = [](unsigned rows) {
        const unsigned verify = er::verify_tile_rows(rows, kTopK);
        return verify != 0U ? verify : er::tile_rows(std::uint64_t{rows} * kTopK, kExperts);
    };
    for (unsigned rows = 1U; rows <= 16U; ++rows) {
        const unsigned tile = pick(rows);
        const unsigned want_tile = rows == 1U ? 0U : rows <= 4U ? 4U : rows <= 8U ? 8U : rows <= 12U ? 0U : 4U;
        ER_CHECK(tile == want_tile, "two-rank decode tile for %u rows: %u, want %u", rows, tile, want_tile);
        if (tile == 0U) continue;  // slot path, unchanged
        for (int mode = 0; mode < 3; ++mode) {
            const auto ids = route(rng, rows, mode);
            std::vector<float> x(std::size_t{rows} * kIn);
            for (auto& v : x) v = bf16(dist(rng));
            const auto value = [&](unsigned expert, unsigned row, unsigned o) {
                return dor::row_sweep_dot(weights.data() + (std::size_t{expert} * kOut + o) * kIn, x.data() + std::size_t{row} * kIn, kIn);
            };
            std::vector<unsigned> both(std::size_t{rows} * kTopK, 0U);
            for (const unsigned first : {0U, kExperts / 2U}) {
                const unsigned end = first + kExperts / 2U;
                const Plan p = plan(ids, rows, tile, first, end);
                ER_CHECK(p.tile_expert.size() <= er::tile_capacity(rows, kTopK, kExperts, tile),
                         "owned tiles %zu > bound (rows %u mode %d)", p.tile_expert.size(), rows, mode);
                std::vector<float> got(std::size_t{rows} * kTopK * kOut, 0.0F);  // holes stay +0 (the hipMemsetAsync)
                std::vector<unsigned> stored(std::size_t{rows} * kTopK, 0U);
                for (std::size_t t = 0; t < p.tile_expert.size(); ++t) {
                    const unsigned e = p.tile_expert[t], begin = p.tile_begin[t];
                    ER_CHECK(e >= first && e < end, "tile of peer expert %u planned on rank [%u, %u)", e, first, end);
                    const unsigned count = std::min(tile, p.offsets[e + 1U] - begin);
                    for (unsigned r = 0; r < count; ++r) {
                        const unsigned a = begin + r, flat = p.rows[a] * kTopK + p.slots[a];
                        for (unsigned o = 0; o < kOut; ++o) got[std::size_t{flat} * kOut + o] = value(e, flat / kTopK, o);
                        ++stored[flat];
                    }
                }
                for (unsigned f = 0; f < rows * kTopK; ++f) {
                    const bool owned = ids[f] >= first && ids[f] < end;
                    ER_CHECK(stored[f] == (owned ? 1U : 0U), "two-rank slot %u stored %u times (owned %d, rows %u mode %d)", f,
                             stored[f], owned ? 1 : 0, rows, mode);
                    both[f] += stored[f];
                    for (unsigned o = 0; o < kOut; ++o) {
                        const float want = owned ? value(ids[f], f / kTopK, o) : 0.0F;
                        ER_CHECK(std::memcmp(&want, &got[std::size_t{f} * kOut + o], 4) == 0,
                                 "two-rank slot %u output %u differs (rows %u mode %d)", f, o, rows, mode);
                    }
                }
            }
            for (unsigned f = 0; f < rows * kTopK; ++f)
                ER_CHECK(both[f] == 1U, "two-rank join: slot %u stored %u times over both ranks (rows %u)", f, both[f], rows);
        }
    }
    ER_CHECK(er::verify_tile_rows(1U, kTopK) == 0U && er::verify_tile_rows(9U, kTopK) == 0U &&
             er::verify_tile_rows(8U, 17U) == 0U, "verify admission");
    ER_CHECK(er::tile_capacity(2048U, kTopK, kExperts, 4U) == 512U + 20479U / 4U, "capacity 2048 rows");
    ER_CHECK(er::tile_capacity(1U, kTopK, kExperts, 4U) == 10U, "capacity 1 row (10 assignments)");
    std::printf("expert rows plan tests PASS\n");
    return 0;
}
