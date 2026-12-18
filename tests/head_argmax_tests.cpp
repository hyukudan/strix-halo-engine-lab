// Contract of the shared greedy head pick (include/strix/head_argmax.hpp): the chunked two-stage form the device bodies
// run (partial pick per chunk in index order, then a merge of the chunk picks in any order) equals the plain reference
// for every chunk count, with planted ties, +0 / -0, non-finite logits and a vocabulary offset; and the engine
// adapters' words follow from one Pick (Qwen: index or none on non-finite; DS41: value / index / finite; GLM: token /
// nonfinite / logit bits).
#include "strix/head_argmax.hpp"
#include "strix/core/head_readback.hpp"
#include "strix/lowprec/tensor_projection.hpp"
#include "strix/quality/scl.hpp"
#include "head_argmax_planted_rows.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace ha = strix::head_argmax;
namespace scl = strix::quality::scl;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}
bool same(const ha::Pick& a, const ha::Pick& b) {
    std::uint32_t va = 0, vb = 0;
    std::memcpy(&va, &a.value, 4);
    std::memcpy(&vb, &b.value, 4);
    return a.index == b.index && a.nonfinite == b.nonfinite && (a.index == ha::kNone || va == vb);
}
// Device-shaped evaluation: per chunk, `threads` lanes each scan a strided subsequence (index order within a lane),
// lanes merged by a butterfly; chunks merged in a shuffled order.
ha::Pick chunked(const std::vector<float>& x, std::uint32_t first, std::uint32_t chunks, std::uint32_t threads,
                 std::mt19937& rng) {
    const auto count = static_cast<std::uint32_t>(x.size());
    std::vector<ha::Pick> parts(chunks);
    for (std::uint32_t c = 0; c < chunks; ++c) {
        std::uint32_t lo = 0, hi = 0;
        ha::chunk_range(count, chunks, c, lo, hi);
        std::vector<ha::Pick> lane(threads);
        for (std::uint32_t t = 0; t < threads; ++t)
            for (std::uint32_t i = lo + t; i < hi; i += threads) {
                const float y = x[i];
                if (!std::isfinite(y)) ++lane[t].nonfinite;
                else if (ha::better(y, first + i, lane[t].value, lane[t].index)) { lane[t].value = y; lane[t].index = first + i; }
            }
        for (std::uint32_t d = threads / 2U; d; d /= 2U)
            for (std::uint32_t t = 0; t < d; ++t) lane[t] = ha::merge(lane[t], lane[t + d]);
        parts[c] = lane[0];
    }
    std::shuffle(parts.begin(), parts.end(), rng);
    ha::Pick p;
    for (const auto& q : parts) p = ha::merge(p, q);
    return p;
}
// Plain first-max over finite values, written independently of the header's helpers.
ha::Pick naive(const std::vector<float>& x, std::uint32_t first) {
    ha::Pick p;
    bool have = false;
    for (std::size_t j = 0; j < x.size(); ++j) {
        if (!std::isfinite(x[j])) { ++p.nonfinite; continue; }
        if (!have || x[j] > p.value) { have = true; p.value = x[j]; p.index = static_cast<std::uint32_t>(first + j); }
    }
    return p;
}
// Runner-up trait (Pick2): the same device shape with push2 per lane and merge2 for the butterfly and the chunk merge.
bool same2(const ha::Pick2& a, const ha::Pick2& b) {
    std::uint32_t va = 0, vb = 0;
    std::memcpy(&va, &a.value2, 4);
    std::memcpy(&vb, &b.value2, 4);
    return same(a.first, b.first) && a.index2 == b.index2 && (a.index2 == ha::kNone || va == vb);
}
ha::Pick2 chunked2(const std::vector<float>& x, std::uint32_t first, std::uint32_t chunks, std::uint32_t threads,
                   std::mt19937& rng) {
    const auto count = static_cast<std::uint32_t>(x.size());
    std::vector<ha::Pick2> parts(chunks);
    for (std::uint32_t c = 0; c < chunks; ++c) {
        std::uint32_t lo = 0, hi = 0;
        ha::chunk_range(count, chunks, c, lo, hi);
        std::vector<ha::Pick2> lane(threads);
        for (std::uint32_t t = 0; t < threads; ++t)
            for (std::uint32_t i = lo + t; i < hi; i += threads) {
                const float y = x[i];
                if (!std::isfinite(y)) ++lane[t].first.nonfinite;
                else ha::push2(lane[t], y, first + i);
            }
        for (std::uint32_t d = threads / 2U; d; d /= 2U)
            for (std::uint32_t t = 0; t < d; ++t) lane[t] = ha::merge2(lane[t], lane[t + d]);
        parts[c] = lane[0];
    }
    std::shuffle(parts.begin(), parts.end(), rng);
    ha::Pick2 p;
    for (const auto& q : parts) p = ha::merge2(p, q);
    return p;
}
// Runner-up written independently: the first maximum over the finite values other than the top-1 index.
std::uint32_t naive_second(const std::vector<float>& x, std::uint32_t first, std::uint32_t top) {
    std::uint32_t best = ha::kNone;
    float bv = 0.0F;
    for (std::size_t j = 0; j < x.size(); ++j) {
        const auto i = static_cast<std::uint32_t>(first + j);
        if (!std::isfinite(x[j]) || i == top) continue;
        if (best == ha::kNone || x[j] > bv) { best = i; bv = x[j]; }
    }
    return best;
}
void check_scl_top2(std::mt19937& rng) {
    static_assert(sizeof(ha::CompactPick2) == sizeof(scl::Top2));
    scl::Params policy;
    policy.on = true;
    policy.tap_layer = 1U;
    const auto finite = [&](const std::vector<float>& logits, scl::Level expected) {
        const auto plain = ha::reference(logits);
        const auto full = scl::top2(logits);
        for (const unsigned chunks : {1U, 3U, 128U}) {
            const auto reduced = chunked2(logits, 0U, chunks, 256U, rng);
            const auto reply = ha::compact_pick2(reduced);
            check(same(reduced.first, plain) && reply.first == plain.index, "compact top-1 identity");
            const scl::Top2 top{reply.first, reply.second, reply.z1, reply.z2};
            check(top.first == full.first && top.second == full.second &&
                  std::bit_cast<unsigned>(top.z1) == std::bit_cast<unsigned>(full.z1) &&
                  std::bit_cast<unsigned>(top.z2) == std::bit_cast<unsigned>(full.z2),
                  "compact ids and score bits == scl::top2");
            check(scl::decide(top, policy) == scl::decide(full, policy) &&
                  scl::decide(top, policy) == expected, "compact SCL decision and readback boundary");
        }
    };
    using enum scl::Level;
    finite({4.0F}, keep);
    finite({-3.0F, 2.0F, 7.0F, -1.0F}, keep);
    finite({-3.0F, -1.0F, -1.5F, -1.5F}, contrast);
    finite({-1.0F, 5.0F, 5.0F, 5.0F}, lookahead);
    finite({-0.0F, 0.0F, -2.0F}, lookahead);
    finite({0.0F, -0.0F, -2.0F}, lookahead);
    finite({0.0F, std::numeric_limits<float>::denorm_min(), -0.0F}, lookahead);
    std::vector<float> wide(200058U, -1.0F);
    wide[255] = wide[256] = wide.back() = 0.5F;
    finite(wide, lookahead);
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto boundary = [&](float threshold, scl::Level below, scl::Level at) {
        finite({0.0F, std::nextafter(threshold, -inf)}, below);
        finite({0.0F, threshold}, at);
        finite({0.0F, std::nextafter(threshold, inf)}, at);
    };
    boundary(policy.tau, contrast, keep);
    boundary(policy.tau_branch, lookahead, contrast);
    policy.tap_layer = 0U;
    finite({0.0F, policy.tau_branch}, keep);
    policy.on = false;
    finite({0.0F, 0.0F}, keep);

    // The full scored path rejects before SCL sees the row. A finite winner
    // cannot mask an invalid logit, even outside the winning partial.
    const auto rejected = [&](const std::vector<float>& logits) {
        const auto plain = ha::reference(logits);
        const auto reduced = chunked2(logits, 0U, 7U, 256U, rng);
        const auto reply = ha::compact_pick2(reduced);
        check(same(reduced.first, plain) && plain.nonfinite != 0U, "invalid row preserves top-1 status");
        check(reply.first == ha::kNone && reply.second == plain.nonfinite,
              "compact error carries invalid token and non-finite count");
    };
    rejected({nan, 1.0F, 2.0F});
    rejected({1.0F, inf, 2.0F});
    rejected({1.0F, 2.0F, -inf});
    rejected({nan, 1.0F, -inf});
    rejected({nan, inf, -inf});
    wide.back() = nan;
    rejected(wide);
    check(ha::compact_pick2({}).first == ha::kNone, "no candidate cannot produce a compact token");
}
// HIP top-2 order (head_argmax::KeyOrder, the comparator hip_argmax_core.hpp passes to merge2). The integer key must
// order every finite float exactly like the host float compare (+0 == -0, subnormals kept), and the device-shaped fold
// (one logit per lane, 256-lane tree per partial, strided fold of partials, tree) must reproduce reference2 bitwise.
ha::Pick2 hip_choose(const ha::Pick2& a, const ha::Pick2& b) { return ha::merge2(a, b, ha::KeyOrder{}); }
ha::Pick2 hip_tree(std::vector<ha::Pick2> lanes) {
    for (std::size_t stride = lanes.size() / 2U; stride; stride /= 2U)
        for (std::size_t lane = 0; lane < stride; ++lane) lanes[lane] = hip_choose(lanes[lane], lanes[lane + stride]);
    return lanes[0];
}
ha::Pick2 hip_shaped2(const std::vector<float>& x) {
    constexpr std::uint32_t threads = 256U;
    const auto vocabulary = static_cast<std::uint32_t>(x.size());
    const std::uint32_t count = (vocabulary - 1U) / threads + 1U;
    std::vector<ha::Pick2> partials(count);
    for (std::uint32_t block = 0; block < count; ++block) {
        std::vector<ha::Pick2> lanes(threads);
        for (std::uint32_t lane = 0; lane < threads; ++lane) {
            const std::uint32_t index = block * threads + lane;
            if (index >= vocabulary) continue;
            if (!std::isfinite(x[index])) lanes[lane].first.nonfinite = 1U;
            else lanes[lane].first = {x[index], index, 0U};
        }
        partials[block] = hip_tree(std::move(lanes));
    }
    std::vector<ha::Pick2> lanes(threads);
    for (std::uint32_t lane = 0; lane < threads; ++lane)
        for (std::uint32_t i = lane; i < count; i += threads) lanes[lane] = hip_choose(lanes[lane], partials[i]);
    return hip_tree(std::move(lanes));
}
bool same_reply(const ha::CompactPick2& a, const ha::CompactPick2& b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
void check_hip_key_order() {
    const float inf = std::numeric_limits<float>::infinity();
    const float tiny = std::numeric_limits<float>::denorm_min();
    const float low = std::numeric_limits<float>::min();
    const float high = std::numeric_limits<float>::max();
    const float sorted[] = {-inf, -high, -1.0F, -low, -low / 2.0F, -tiny, 0.0F, tiny, 2.0F * tiny,
                            low / 2.0F, low, 1.0F, high, inf};
    bool increasing = true;
    for (std::size_t i = 1; i < std::size(sorted); ++i)
        increasing &= ha::order_key(ha::float_bits(sorted[i - 1U])) < ha::order_key(ha::float_bits(sorted[i]));
    check(increasing, "HIP key: strictly increasing over finite, subnormal and infinite values");
    check(ha::order_key(ha::float_bits(-0.0F)) == ha::order_key(ha::float_bits(0.0F)), "HIP key: +0 == -0");
    check(ha::float_bits(-0.0F) == 0x80000000U && ha::float_bits(tiny) == 1U, "HIP key: float_bits is the raw word");
    const ha::KeyOrder key;
    const ha::PickOrder plain;
    bool agree = true;
    for (const float v : sorted)
        for (const float bv : sorted) {
            if (!std::isfinite(v) || !std::isfinite(bv)) continue;
            for (const auto& [i, bi] : {std::pair{3U, 5U}, std::pair{5U, 3U}, std::pair{4U, 4U}})
                agree &= key(v, i, bv, bi) == plain(v, i, bv, bi);
            agree &= key(v, 7U, bv, ha::kNone) && plain(v, 7U, bv, ha::kNone);
        }
    for (const auto& [v, bv] : {std::pair{-0.0F, 0.0F}, std::pair{0.0F, -0.0F}})
        agree &= key(v, 1U, bv, 2U) && !key(v, 2U, bv, 1U) && plain(v, 1U, bv, 2U) && !plain(v, 2U, bv, 1U);
    check(agree, "HIP key order == float order on finite pairs (ties by index, +0 == -0, kNone loses)");
    for (const auto& row : strix::head_argmax_test::planted_top2_rows()) {
        const auto reference = ha::reference2(row);
        const auto device = hip_shaped2(row);
        check(same2(device, reference), "HIP-shaped top-2 == reference2 (ids, value bits, non-finite count)");
        check(same_reply(ha::compact_pick2(device), ha::compact_pick2(reference)), "HIP-shaped 16-byte reply bitwise");
        const bool rejected = reference.first.nonfinite != 0U;
        const auto reply = ha::compact_pick2(reference);
        check(rejected ? reply.first == ha::kNone && reply.second == reference.first.nonfinite
                       : reply.first == reference.first.index,
              "planted row: rejected rows carry kNone and the count, finite rows the top-1 id");
        if (row.size() == 1U && !rejected)
            check(reply.first == 0U && reply.second == 0U && std::isinf(reply.z2) && reply.z2 < 0.0F,
                  "single token: no runner-up, -inf score");
    }
    {  // explicit subnormal row on a partial boundary: denorm_min (256) runner-up to min/2 (512)
        std::vector<float> row(513U, -tiny);
        row[256] = tiny;
        row[512] = low / 2.0F;
        const auto reply = ha::compact_pick2(hip_shaped2(row));
        check(reply.first == 512U && reply.second == 256U && ha::float_bits(reply.z2) == 1U,
              "HIP-shaped subnormal top-2 across partials");
    }
}
// Exercise the scheduling and transfer policy without a device. Reject
// nonfinite rows exactly as the resident greedy producer does.
void compact_head_rows() {
    namespace core = strix::core;
    constexpr unsigned width = 4U;
    const auto nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const std::vector<float> logits{1, 3, 3, 2, -0.0F, 0.0F, -1, -2, nan, 5, 6, 7, 1, 2, inf, 3,
                                    1, 2, 4, -1, 0, 3, 2, 9};
    struct Reader {
        std::span<const float> data;
        unsigned reductions = 0, waits = 0;
        std::size_t copied = 0;
        void reduce() { ++reductions; }
        void copy(std::size_t first, std::span<float> out) {
            copied += out.size();
            std::ranges::copy(data.subspan(first * width, out.size()), out.begin());
        }
        void wait() { ++waits; }
        std::uint32_t token(std::size_t i) const {
            check(waits != 0U && reductions == 1U, "readback consumed an unfenced pick");
            const auto p = ha::reference(data.subspan(i * width, width));
            return p.nonfinite ? ha::kNone : p.index;
        }
    };
    const std::vector<std::uint32_t> expected{1U, 0U, 0U, 2U, 2U, 3U};
    std::vector<std::uint32_t> ids(expected.size());
    Reader plain{logits};
    core::read_head_rows(plain, width, ids);
    check(ids == expected && plain.copied == 2U * width && plain.waits == 3U,
          "id-only readback must replay only rejected rows");
    Reader all{logits};
    std::vector<float> full(logits.size());
    const core::ScoreReadback full_copy[]{{0U, full}};
    core::read_head_rows(all, width, ids, full_copy);
    check(ids == expected && all.reductions == 0U && all.waits == 1U &&
              std::memcmp(full.data(), logits.data(), full.size() * sizeof(float)) == 0,
          "full-score readback changed raw bits or added a reduction");
    Reader mixed{logits};
    std::vector<float> last(width), window(2U * width);
    const core::ScoreReadback sparse[]{{2U, window}, {5U, last}};
    core::read_head_rows(mixed, width, ids, sparse);
    check(ids == expected && mixed.copied == 3U * width && mixed.waits == 1U &&
              std::memcmp(window.data(), logits.data() + 2U * width, window.size() * sizeof(float)) == 0 &&
              std::memcmp(last.data(), logits.data() + 5U * width, last.size() * sizeof(float)) == 0,
          "mixed final and verify rows lost their order or transferred unused logits");
    Reader baseline{logits};
    std::vector<float> held, host_last(width), host_window(2U * width);
    const core::ScoreReadback host_copies[]{{2U, host_window}, {5U, host_last}};
    std::vector<std::uint32_t> original(ids.size());
    core::read_head_rows(baseline, width, original, host_copies, &held);
    check(original == ids && baseline.copied == logits.size() && baseline.waits == 1U && !baseline.reductions &&
              std::memcmp(host_window.data(), window.data(), window.size() * sizeof(float)) == 0 &&
              std::memcmp(host_last.data(), last.data(), last.size() * sizeof(float)) == 0,
          "full and compact schedules disagree on ids or retained score bits");
    for (const auto& bad : {core::ScoreReadback{3U, last}, core::ScoreReadback{6U, last},
                            core::ScoreReadback{4U, std::span(last).first(3U)}, core::ScoreReadback{5U, {}}}) {
        Reader invalid{logits};
        const core::ScoreReadback wrong[]{{2U, window}, bad};
        bool rejected = false;
        try { core::read_head_rows(invalid, width, ids, wrong); }
        catch (const std::invalid_argument&) { rejected = true; }
        check(rejected && !invalid.copied && !invalid.reductions, "bad readback layout published partial work");
    }
}

}  // namespace

int main() {
    compact_head_rows();
    std::mt19937 rng(20261119U);
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const std::uint32_t chunk_set[] = {1, 2, 3, 7, 64, 121, 128};
    for (int trial = 0; trial < 40; ++trial) {
        const std::uint32_t count = trial < 4 ? static_cast<std::uint32_t>(1 + trial) : 1000U + static_cast<std::uint32_t>(rng() % 20000U);
        const std::uint32_t first = (trial % 3 == 0) ? 0U : static_cast<std::uint32_t>(rng() % 200000U);
        std::vector<float> x(count);
        std::uniform_real_distribution<float> u(-8.0F, 8.0F);
        for (auto& v : x) v = std::round(u(rng) * 4.0F) / 4.0F;  // coarse grid: many equal values
        if (count > 10) {
            const float top = 9.5F;
            for (int k = 0; k < 4; ++k) x[rng() % count] = top;  // planted ties at the maximum
            if (trial % 4 == 1) { x[rng() % count] = nan; x[rng() % count] = -inf; }
            if (trial % 4 == 2) x[rng() % count] = inf;
        }
        const ha::Pick ref = ha::reference(x, first);
        check(same(ref, naive(x, first)), "reference == naive first max");
        for (const std::uint32_t chunks : chunk_set)
            for (const std::uint32_t threads : {32U, 256U})
                check(same(chunked(x, first, chunks, threads, rng), ref), "chunked == reference");
        const ha::Pick2 ref2 = ha::reference2(x, first);
        check(same(ref2.first, ref), "top-2 trait: first == the top-1 pick (bits and index)");
        check(ref2.index2 == naive_second(x, first, ref.index), "top-2 trait: runner-up == naive second first-max");
        for (const std::uint32_t chunks : chunk_set)
            for (const std::uint32_t threads : {32U, 256U})
                check(same2(chunked2(x, first, chunks, threads, rng), ref2), "top-2 chunked == reference2");
    }
    {  // top-2 ties: equal values keep index order (+0 == -0); one finite value -> no runner-up
        std::vector<float> x = {2.0F, 5.0F, 5.0F, -0.0F};
        ha::Pick2 p = ha::reference2(x);
        check(p.first.index == 1U && p.index2 == 2U, "top-2 tie at the max: 1 then 2");
        x = {0.0F, -0.0F, -1.0F};
        p = ha::reference2(x);
        check(p.first.index == 0U && p.index2 == 1U, "top-2 +0 / -0: 0 then 1");
        const float nan2 = std::numeric_limits<float>::quiet_NaN();
        x = {nan2, 3.0F, nan2};
        p = ha::reference2(x);
        check(p.first.index == 1U && p.index2 == ha::kNone && p.first.nonfinite == 2U, "top-2 one finite: no runner-up");
    }
    {  // +0 == -0: the lower index wins whichever sign comes first
        std::vector<float> x = {-1.0F, -0.0F, 0.0F, -2.0F};
        check(ha::reference(x).index == 1U, "-0 before +0 -> index 1");
        x = {0.0F, -0.0F};
        check(ha::reference(x).index == 0U, "+0 before -0 -> index 0");
    }
    {  // all non-finite: no index, counted
        const std::vector<float> x = {nan, inf, -inf};
        const ha::Pick p = ha::reference(x, 5);
        check(p.index == ha::kNone && p.nonfinite == 3U, "all non-finite");
        check(same(chunked(x, 5, 2, 32, rng), p), "all non-finite chunked");
    }
    {  // adapters: Qwen (index or none), DS41 (value, index, finite), GLM (token, nonfinite, logit)
        const std::vector<float> x = {1.0F, 3.0F, nan, 3.0F};
        const ha::Pick p = ha::reference(x);
        check(p.index == 1U && p.nonfinite == 1U && p.value == 3.0F, "pick with a NaN");
        const std::uint32_t qwen = p.nonfinite ? ha::kNone : p.index;
        check(qwen == ha::kNone, "Qwen word: non-finite row -> none");
        const std::uint32_t ds41_finite = p.nonfinite == 0U ? 1U : 0U;
        check(ds41_finite == 0U && p.index == 1U, "DS41 candidate: index of the finite max, finite = 0");
    }
    {
        namespace lp = strix::lowprec;
        constexpr std::uint32_t panel = lp::kTensorW8A8BandCols;
        for (const std::uint32_t count : {1U, 31U, 32U, 63U, 64U, 65U, 129U, 248320U}) {
            std::vector<float> logits(count, -1.0F);
            logits[0] = -0.0F;
            if (count > panel) logits[panel] = 0.0F;
            if (count > 1U) logits.back() = nan;
            ha::Pick merged;
            const auto view = std::span(logits);
            const auto panels = lp::tensor_w8a8_band_pick_chunks(count);
            for (std::size_t p = panels; p-- != 0U;) {
                const auto first = static_cast<std::uint32_t>(p * panel);
                const auto n = std::min(panel, count - first);
                const auto middle = std::min(n, panel / 2U);
                merged = ha::merge(merged, ha::merge(ha::reference(view.subspan(first, middle), first),
                    ha::reference(view.subspan(first + middle, n - middle), first + middle)));
            }
            check(same(merged, ha::reference(logits)), "row-band tile pick preserves index, value bits and nonfinite");
        }
    }
    check(ha::default_chunks(248320) == ha::kMaxChunks && ha::default_chunks(10) == 1U, "default chunks");
    check(ha::workspace_bytes(16) == 16U * 128U * 12U, "workspace bytes");
    check(ha::workspace2_bytes(16) == 16U * 128U * 20U, "workspace2 bytes");
    {  // chunk_range covers [0, count) exactly once for every chunk count, including chunks > count
        bool ok = true;
        for (std::uint32_t count : {1U, 5U, 1000U, 248320U})
            for (std::uint32_t chunks : {1U, 3U, 128U}) {
                std::uint32_t next = 0;
                for (std::uint32_t c = 0; c < chunks; ++c) {
                    std::uint32_t lo = 0, hi = 0;
                    ha::chunk_range(count, chunks, c, lo, hi);
                    if (lo > hi || (lo < hi && lo != next)) ok = false;
                    if (lo < hi) next = hi;
                }
                if (next != count) ok = false;
            }
        check(ok, "chunk_range partition");
    }
    {  // Split-vocabulary pair words (MiniMax host head_argmax; device mirror in xport argmax_exchange).
        const std::uint32_t half = 1000;
        // The rule the MiniMax host scan used before binding: first max per half (`l[i] > l[best]`), then
        // `v1 > v0 ? id1 : id0` across ranks. Finite rows only (it threw on the rank that saw a non-finite logit).
        const auto legacy = [](const std::vector<float>& l0, const std::vector<float>& l1, std::uint32_t id0_1) {
            std::uint32_t b0 = 0, b1 = 0;
            for (std::uint32_t i = 0; i < l0.size(); ++i) if (l0[i] > l0[b0]) b0 = i;
            for (std::uint32_t i = 0; i < l1.size(); ++i) if (l1[i] > l1[b1]) b1 = i;
            return l1[b1] > l0[b0] ? id0_1 + b1 : b0;
        };
        const auto pair = [&](const std::vector<float>& l0, const std::vector<float>& l1) {
            // Both ranks call pair_pick(rank 0's word, rank 1's word), so they agree by construction.
            return ha::pair_pick(ha::pair_word(ha::reference(l0, 0)), ha::pair_word(ha::reference(l1, half)));
        };
        std::uniform_int_distribution<int> small(-4, 4);
        bool same = true;
        for (int t = 0; t < 2000; ++t) {
            const auto ut = static_cast<std::size_t>(t);
            const std::size_t n0 = 1 + ut % 37, n1 = 1 + ut % 23;
            std::vector<float> l0(n0), l1(n1);
            for (auto& v : l0) v = static_cast<float>(small(rng)) * 0.5F;  // many planted ties within and across halves
            for (auto& v : l1) v = static_cast<float>(small(rng)) * 0.5F;
            if (ut % 5 == 0) l0[ut % n0] = -0.0F;
            if (ut % 7 == 0) l1[ut % n1] = 0.0F;
            same &= pair(l0, l1) == legacy(l0, l1, half);
        }
        check(same, "pair pick == legacy MiniMax host rule on finite rows (ties, +0/-0)");
        check(pair({1.0F, 2.0F}, {2.0F, 1.0F}) == 1U, "pair tie across halves -> rank 0");
        check(pair({-0.0F}, {0.0F}) == 0U, "pair +0 == -0 -> rank 0");
        check(pair({1.0F, 2.0F}, {2.5F, 2.5F}) == half, "pair rank 1 larger -> its first max");
        check(pair({1.0F, nan}, {2.0F}) == ha::kNone, "pair NaN on rank 0 fails both");
        check(pair({1.0F}, {inf, 0.0F}) == ha::kNone, "pair +inf on rank 1 fails both");
        check(pair({-inf}, {1.0F}) == ha::kNone, "pair -inf fails both");
        const auto w = ha::pair_word(ha::reference(std::vector<float>{3.5F, 7.25F, 7.25F}, 40));
        float v = 0.0F;
        std::memcpy(&v, &w.value_bits, 4);
        check(w.index == 41U && v == 7.25F, "pair word carries value bits + global index");
    }
    check_scl_top2(rng);
    check_hip_key_order();
    std::printf("%s head_argmax: %d failures\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
