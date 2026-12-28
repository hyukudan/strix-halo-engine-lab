// Host invariants of the owned range of the routed integer W4A4 pass (moe_core/routed_iu4a4.hpp enqueue_owned, whose range
// is the planner's expert_rows::OwnerRange, moe_core/expert_rows_plan.hpp):
//  1. OwnerRange::holds / local / count / whole and admits on the bank edges;
//  2. the owned ranges of an expert-parallel split partition every (row, slot) of a routing: each assignment is planned by
//     exactly one rank, at local index id - first < count, and the held assignments of one expert keep the order of the
//     whole-bank plan (expert-major, ascending assignment), so a rank's tiles are the whole plan's tiles of its experts;
//  3. the stream scratch and step table of a half bank are half of the bank's (the DS41 two-rank binding: 192 of 384
//     experts). The device oracle of enqueue_owned is tests/moe_core/grouped_iu4_g64_hip.hip (stream_oracle);
//  4. build_steps (the steps-only build of a streamed image's resident table) == build_matrix's steps bit for bit, both
//     weight rules, plain and paired columns, with zero, tiny and non-finite blocks. The device step search
//     (enqueue_stream_gguf_steps) is checked against build_matrix by the same device oracle.
#include "moe_core/expert_rows_plan.hpp"
#include "moe_core/grouped_iu4a4_csr.hpp"
#include "strix/ds41_expert_tp.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
namespace er = strix::moe_core::expert_rows;
namespace csr = strix::moe_core::grouped_iu4a4_csr;

int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

static_assert(er::admits({0U, 384U}, 384U) && er::admits({0U, 192U}, 384U) && er::admits({192U, 384U}, 384U));
static_assert(!er::admits({0U, 0U}, 384U) && !er::admits({192U, 192U}, 384U) && !er::admits({200U, 100U}, 384U) &&
              !er::admits({192U, 385U}, 384U));
static_assert(er::OwnerRange{0U, 384U}.whole(384U) && !er::OwnerRange{0U, 192U}.whole(384U) && !er::OwnerRange{192U, 384U}.whole(384U));
static_assert(er::OwnerRange{192U, 384U}.count() == 192U && er::OwnerRange{192U, 384U}.local(383U) == 191U);
static_assert(er::OwnerRange{192U, 384U}.holds(192U) && !er::OwnerRange{192U, 384U}.holds(191U) && !er::OwnerRange{192U, 384U}.holds(384U));

// The (row, slot) assignments a plan over `owned` holds, expert-major (bank id), ascending assignment within an expert:
// the planner contract (moe_core/expert_rows_plan.hpp, pruned by OwnerRange).
struct Planned {
    unsigned expert, local, assignment;
};
std::vector<Planned> plan(const std::vector<std::uint32_t>& ids, unsigned experts, er::OwnerRange owned) {
    std::vector<Planned> out;
    for (unsigned e = 0; e < experts; ++e) {
        if (!owned.holds(e)) continue;
        for (std::size_t a = 0; a < ids.size(); ++a)
            if (ids[a] == e) out.push_back({e, owned.local(e), static_cast<unsigned>(a)});
    }
    return out;
}

void partition(unsigned experts, unsigned top_k, unsigned rows, unsigned split, std::mt19937& rng) {
    std::vector<std::uint32_t> ids(std::size_t{rows} * top_k);
    std::uniform_int_distribution<unsigned> pick(0U, experts - 1U);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned k = 0; k < top_k; ++k) {
            unsigned id = 0;
            bool repeat = true;
            while (repeat) {
                id = pick(rng);
                repeat = false;
                for (unsigned q = 0; q < k; ++q) repeat |= ids[r * top_k + q] == id;
            }
            ids[r * top_k + k] = id;
        }
    const er::OwnerRange whole{0U, experts}, low{0U, split}, high{split, experts};
    const auto all = plan(ids, experts, whole), a = plan(ids, experts, low), b = plan(ids, experts, high);
    expect(all.size() == ids.size(), "the whole bank plans every assignment");
    expect(a.size() + b.size() == all.size(), "the two ranks plan every assignment once");
    std::vector<unsigned> seen(ids.size(), 0U);
    bool local_ok = true;
    for (const auto& p : a) {
        ++seen[p.assignment];
        local_ok &= p.local < low.count() && p.local == p.expert;
    }
    for (const auto& p : b) {
        ++seen[p.assignment];
        local_ok &= p.local < high.count() && p.local + split == p.expert;
    }
    bool once = true;
    for (const unsigned n : seen) once &= n == 1U;
    expect(once, "each assignment is held by exactly one rank");
    expect(local_ok, "local index = id - first, inside the owned image");
    // The whole plan is the low rank's plan followed by the high rank's (expert-major): the same order per expert, so
    // the same kTileRows tiles of each held expert.
    bool order = a.size() + b.size() == all.size();
    for (std::size_t i = 0; order && i < all.size(); ++i) {
        const Planned& q = i < a.size() ? a[i] : b[i - a.size()];
        order = q.expert == all[i].expert && q.assignment == all[i].assignment;
    }
    expect(order, "held assignments keep the whole plan's order");
    expect(plan(ids, experts, er::OwnerRange{experts, experts}).empty(), "an empty range holds nothing");
}

void ds41_sizes() {
    constexpr unsigned hidden = 5120U, inter = 2304U, tp_inter = 1152U;
    const auto bank = csr::stream_layout(384U, hidden, inter, true), half = csr::stream_layout(192U, hidden, inter, true);
    expect(half.bytes * 2U == bank.bytes, "a half bank's stream scratch is half the bank's");
    expect(csr::step_table_floats(192U, hidden, inter, true) * 2U == csr::step_table_floats(384U, hidden, inter, true),
           "a half bank's step table is half the bank's");
    // Expert-TP (384 experts x 1152 inter) is a supported W4A4 shape with identical step-table size and code bytes as EP.
    static_assert(csr::supported(hidden, tp_inter), "DS41 expert-TP (5120, 1152) is a supported W4A4 shape");
    expect(csr::step_table_floats(384U, hidden, tp_inter, true) == csr::step_table_floats(192U, hidden, inter, true),
           "expert-TP step table floats match EP per rank");
    const auto tp = csr::stream_layout(384U, hidden, tp_inter, true);
    expect(tp.bytes == half.bytes, "expert-TP stream layout bytes match EP per rank");
    // Q2_K down row stride for expert-TP dup layout is 5 blocks (420 B), not truncated 4 blocks (336 B).
    constexpr std::size_t q2k = strix::ds41::block_bytes(strix::ds41::WeightFormat::q2_k);
    constexpr std::size_t sb = strix::ds41::super_block_elements;
    static_assert(q2k * ((tp_inter + sb - 1U) / sb) == strix::ds41::expert_tp::down_row_bytes &&
                  strix::ds41::expert_tp::down_row_bytes == 420U, "expert-TP dup down row stride is 420 B");
    static_assert(q2k * (tp_inter / sb) == 336U, "truncating division gives 336 B (wrong stride)");
    // Rank 1's local order moves whole 128-element rotation blocks: global 128-blocks 10..17, then 9 (tail of 128).
    // Call the real expert_tp::pack_down_row / inter_index / group_index on a Q2_K row (9 blocks = 756 B) with a
    // non-zero boundary block (block 4) and compare every decoded group against the unsplit row.
    std::vector<std::uint8_t> row(9U * q2k);
    for (std::size_t b = 0; b < 9U; ++b) {
        auto* blk = row.data() + b * q2k;
        for (std::size_t i = 0; i < 16U; ++i) blk[i] = static_cast<std::uint8_t>(((b * 3U + i) & 0x0FU) | (((b + i * 2U) & 0x0FU) << 4U));
        for (std::size_t i = 0; i < 64U; ++i) blk[16U + i] = static_cast<std::uint8_t>((b * 29U + i * 7U + 5U) & 0xFFU);
        // Distinct non-zero FP16 d / dmin (small normal values) per block.
        const std::uint16_t d = static_cast<std::uint16_t>(0x3000U + b * 0x0040U);
        const std::uint16_t dmin = static_cast<std::uint16_t>(0x2800U + b * 0x0020U);
        std::memcpy(blk + 80U, &d, 2U);
        std::memcpy(blk + 82U, &dmin, 2U);
    }
    std::vector<std::uint8_t> r0(strix::ds41::expert_tp::down_row_bytes), r1(strix::ds41::expert_tp::down_row_bytes);
    strix::ds41::expert_tp::pack_down_row(row, 0U, r0);
    strix::ds41::expert_tp::pack_down_row(row, 1U, r1);
    expect(r0.size() == 420U && r1.size() == 420U, "both ranks store 5 Q2_K blocks (420 B) per down row");
    for (unsigned rank : {0U, 1U}) {
        const auto& packed = rank == 0U ? r0 : r1;
        for (unsigned j = 0; j < tp_inter; ++j) {
            const unsigned gj = strix::ds41::expert_tp::inter_index(rank, j);
            if (rank == 1U) {
                const unsigned expect_gj = j < 1024U ? 1280U + j : 1152U + (j - 1024U);
                expect(gj == expect_gj, "rank 1 inter_index matches [1280..2304), [1152..1280)");
            } else {
                expect(gj == j, "rank 0 inter_index is identity");
            }
        }
        for (unsigned g = 0; g < strix::ds41::expert_tp::half_groups; ++g) {
            const unsigned gg = strix::ds41::expert_tp::group_index(rank, g);
            if (rank == 1U) {
                const unsigned expect_128 = g < 32U ? (10U + g / 4U) : 9U;
                expect(gg / 4U == expect_128, "rank 1 holds whole global 128-blocks 10..17 then 9");
            }
            const auto got = strix::ds41::q2_k_group(std::span<const std::uint8_t, 84>(packed.data() + (g / 8U) * q2k, q2k), g % 8U);
            const auto want = strix::ds41::q2_k_group(std::span<const std::uint8_t, 84>(row.data() + (gg / 8U) * q2k, q2k), gg % 8U);
            expect(std::memcmp(&got, &want, sizeof(got)) == 0, "pack_down_row decoded group matches unsplit row");
        }
    }
    // Negative control: boundary block 4's two halves differ (rank 1 does not copy rank 0's half).
    const auto b4_r0 = strix::ds41::q2_k_group(std::span<const std::uint8_t, 84>(r0.data() + 4U * q2k, q2k), 0U);
    const auto b4_r1 = strix::ds41::q2_k_group(std::span<const std::uint8_t, 84>(r1.data() + 4U * q2k, q2k), 0U);
    expect(std::memcmp(&b4_r0, &b4_r1, sizeof(b4_r0)) != 0, "rank 0 and rank 1 boundary halves differ");
}

void steps_only(std::mt19937& rng) {
    constexpr unsigned in = 512U, n = 64U, pair = 32U;
    std::vector<float> m(std::size_t{n} * in);
    std::normal_distribution<float> dist(0.0F, 0.02F);
    std::student_t_distribution<float> tail(2.0F);
    for (std::size_t i = 0; i < m.size(); ++i) m[i] = i % 7U == 0U ? 0.01F * tail(rng) : dist(rng);
    for (unsigned k = 0; k < 128U; ++k) m[std::size_t{3} * in + k] = 0.0F;                  // a zero block
    for (unsigned k = 128U; k < 256U; ++k) m[std::size_t{5} * in + k] = 1e-42F * float(k % 3U);  // denormal block
    m[std::size_t{9} * in + 300U] = std::numeric_limits<float>::quiet_NaN();
    m[std::size_t{11} * in + 40U] = std::numeric_limits<float>::infinity();
    const auto row = [&](unsigned r, float* out) { std::memcpy(out, m.data() + std::size_t{r} * in, in * sizeof(float)); };
    for (const auto rule : {csr::rot::WeightRule::mse_clip, csr::rot::WeightRule::amax})
        for (const unsigned p : {0U, pair}) {
            std::vector<std::uint8_t> codes(std::size_t{in} * n / 2U, 0U);
            std::vector<float> want(std::size_t{n} * (in / 128U)), got(want.size(), -1.0F);
            csr::build_matrix(row, in, n, p, rule, codes.data(), want.data());
            csr::build_steps(row, in, n, p, rule, got.data());
            expect(std::memcmp(want.data(), got.data(), want.size() * sizeof(float)) == 0, "build_steps == build_matrix steps");
        }
}
}  // namespace

int main() {
    std::mt19937 rng(20261211U);
    partition(384U, 6U, 777U, 192U, rng);
    partition(384U, 6U, 64U, 192U, rng);
    partition(288U, 8U, 300U, 100U, rng);
    partition(6U, 2U, 300U, 2U, rng);
    ds41_sizes();
    steps_only(rng);
    if (fails == 0) std::puts("routed iu4a4 owned range host tests: ok");
    return fails == 0 ? 0 : 1;
}
