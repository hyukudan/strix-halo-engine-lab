// plan_device_sample_enqueues (strix/token_sampling_device.hpp): the groups of one device decide call that share a
// transform run in one kernel sequence, a group is never split, results slots follow the enqueue order, and the
// geometry is refused when a group or the call is too large.
#include "strix/token_sampling_device.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { std::cerr << "FAIL: " << what << '\n'; ++failures; }
}

strix::TokenSamplingPolicy policy(float temperature, float top_p, std::uint64_t seed) {
    strix::TokenSamplingPolicy p;
    p.temperature = temperature; p.top_p = top_p; p.seed = seed;
    return p;
}

template<class F>
bool throws(F f) {
    try { f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

void test_same_transform() {
    expect(strix::same_token_transform(policy(0.7F, 1.0F, 1), policy(0.7F, 1.0F, 99)), "the seed is not part of the transform");
    expect(!strix::same_token_transform(policy(0.7F, 1.0F, 1), policy(0.8F, 1.0F, 1)), "temperature is");
    expect(!strix::same_token_transform(policy(0.7F, 1.0F, 1), policy(0.7F, 0.9F, 1)), "top_p is");
    auto k = policy(0.7F, 1.0F, 1); k.top_k = 40;
    auto m = policy(0.7F, 1.0F, 1); m.min_p = 0.05F;
    expect(!strix::same_token_transform(policy(0.7F, 1.0F, 1), k) && !strix::same_token_transform(policy(0.7F, 1.0F, 1), m),
        "top_k and min_p are");
}

void test_host_boundary_oracle() {
    constexpr std::array<float, 2> signed_zeros{-0.0F, 0.0F};
    constexpr strix::TokenSamplingPolicy top_one{1.0F, 1U, 1.0F, 0.0F, 0U};
    const auto tie = strix::make_token_distribution(signed_zeros, {}, top_one);
    expect(tie.sample(0.5) == 0U, "the host transform breaks the signed-zero tie by token ID");

    for (const float top_p : {1.0F, 0.75F}) {
        const strix::TokenSamplingPolicy row_policy{1.0F, 0U, top_p, 0.0F, 0U};
        const std::vector<float> logits(top_p < 1.0F ? 8192U : 6144U, 0.0F);
        const auto host = strix::make_token_distribution(logits, {}, row_policy);
        expect(host.tokens().size() == 6144U, "both host boundary policies keep 6144 tokens");
        for (const double u : {std::nextafter(0.5, 0.0), 0.5, std::nextafter(0.5, 1.0)}) {
            expect(host.sample(u) == 3071U, "host CDF sums individually normalized weights at the boundary");
        }
    }
}

void test_plan() {
    using strix::DeviceSampleGroup;
    using strix::DeviceSampleRow;
    strix::TokenSampler a(policy(1.0F, 1.0F, 7)), b(policy(1.0F, 1.0F, 8)), c(policy(0.7F, 0.95F, 7)), d(policy(1.0F, 1.0F, 9));
    const std::vector<DeviceSampleRow> r1(1), r2(2), r3(3), r5(5), r8(8), r9(9);
    // Four requests with one transform and one row each (four concurrent plain decode rows): one sequence.
    {
        const std::array<DeviceSampleGroup, 4> g{{{&a, r1}, {&b, r1}, {&d, r1}, {&a, r1}}};
        const auto p = strix::plan_device_sample_enqueues(g, 8U);
        expect(p.enqueues.size() == 1U && p.rows == 4U && p.enqueues[0].groups == 4U && p.enqueues[0].offset == 0U &&
                   p.order == std::vector<std::uint32_t>({0U, 1U, 2U, 3U}), "one transform, one sequence");
    }
    // Mixed transforms: grouped by first appearance, input order inside a transform; slots follow the enqueue order.
    {
        const std::array<DeviceSampleGroup, 4> g{{{&a, r2}, {&c, r1}, {&b, r3}, {&c, r2}}};
        const auto p = strix::plan_device_sample_enqueues(g, 8U);
        expect(p.order == std::vector<std::uint32_t>({0U, 2U, 1U, 3U}), "order by transform");
        expect(p.enqueues.size() == 2U && p.enqueues[0].first == 0U && p.enqueues[0].groups == 2U && p.enqueues[0].rows == 5U &&
                   p.enqueues[0].offset == 0U && p.enqueues[1].first == 2U && p.enqueues[1].groups == 2U &&
                   p.enqueues[1].rows == 3U && p.enqueues[1].offset == 5U && p.rows == 8U, "two sequences, contiguous slots");
    }
    // A sequence holds at most max_rows rows and never splits a group.
    {
        const std::array<DeviceSampleGroup, 3> g{{{&a, r5}, {&b, r5}, {&d, r2}}};
        const auto p = strix::plan_device_sample_enqueues(g, 8U);
        expect(p.enqueues.size() == 2U && p.enqueues[0].rows == 5U && p.enqueues[1].rows == 7U && p.enqueues[1].offset == 5U,
            "row capacity starts a new sequence");
    }
    // One group: the single-request call keeps its one sequence.
    {
        const std::array<DeviceSampleGroup, 1> g{{{&c, r8}}};
        const auto p = strix::plan_device_sample_enqueues(g, 8U);
        expect(p.enqueues.size() == 1U && p.rows == 8U, "single group");
    }
    // A window call admits 64 x 8, including batches with different transforms.
    {
        std::vector<DeviceSampleGroup> batch(64U, DeviceSampleGroup{&a, r8});
        batch.back().sampler = &c;
        constexpr auto cap = strix::spec::sampled_window_batch_max_rows;
        const auto p = strix::plan_device_sample_enqueues(batch, 16U, cap);
        expect(p.rows == 512U && p.order.size() == 64U && p.enqueues.size() == 33U &&
               p.enqueues.back().offset == 504U, "512 sampled rows remain grouped by transform and request");
        batch.push_back({&a, r1});
        expect(throws([&] { (void)strix::plan_device_sample_enqueues(batch, 16U, cap); }), "sampled window limit");
    }
    // Refusals.
    {
        const std::array<DeviceSampleGroup, 1> over{{{&a, r9}}};
        const std::array<DeviceSampleGroup, 1> empty{{{&a, {}}}};
        const std::array<DeviceSampleGroup, 1> none{{{nullptr, r1}}};
        std::vector<DeviceSampleGroup> many(9, DeviceSampleGroup{&a, r8});
        expect(throws([&] { (void)strix::plan_device_sample_enqueues(over, 8U); }), "group over max_rows");
        expect(throws([&] { (void)strix::plan_device_sample_enqueues(empty, 8U); }), "empty group");
        expect(throws([&] { (void)strix::plan_device_sample_enqueues(none, 8U); }), "group without sampler");
        expect(throws([&] { (void)strix::plan_device_sample_enqueues(many, 8U); }), "call over device_sample_max_rows");
        expect(throws([&] { (void)strix::plan_device_sample_enqueues(none, 0U); }), "zero rows per sequence");
    }
}

}  // namespace

// The catalogue row of the device sampler (docs/optimizations.md#inkling2-device-sampled-rows) states this boundary:
// rows with at most 2,048 entries after cutoff and top-k take the host-equal sequential CDF; larger rows may pick an
// adjacent token at a CDF boundary, so STRIX_SAMPLE_PATH=host is the off switch where the host CDF is required.
static_assert(strix::device_top_p_candidates == 2048U, "update the device sampler catalogue row with this boundary");

// update_draft_vocabulary_order: the merged order of an appended draft vocabulary is the full sort's, value for value.
void test_draft_vocabulary_order() {
    using Ids = std::vector<std::uint32_t>;
    struct Order { Ids order, sorted; };
    // The order the device sampler built before: sort every entry by id.
    const auto reference = [](const Ids& ids, std::uint32_t rows) {
        Order r{Ids(rows), Ids(rows)};
        for (std::uint32_t i = 0; i < rows; ++i) r.order[i] = i;
        std::sort(r.order.begin(), r.order.end(), [&](std::uint32_t x, std::uint32_t y) { return ids[x] < ids[y]; });
        for (std::uint32_t i = 0; i < rows; ++i) r.sorted[i] = ids[r.order[i]];
        return r;
    };
    std::uint32_t state = 2463534242U;
    const auto next = [&] { state ^= state << 13U; state ^= state >> 17U; state ^= state << 5U; return state; };
    // The sampled entry of a row under this order: inverse CDF over the entries in token id order, as the device
    // scans them. Equal arrays give equal tokens for every seed; the walk shows it on the arrays themselves.
    const auto sample = [](const Order& o, std::uint32_t rows, const std::vector<double>& weights, double u) {
        double total = 0.0;
        for (std::uint32_t i = 0; i < rows; ++i) total += weights[o.order[i]];
        double run = 0.0;
        for (std::uint32_t i = 0; i < rows; ++i) {
            run += weights[o.order[i]];
            if (u * total < run) return o.sorted[i];
        }
        return o.sorted[rows - 1U];
    };
    constexpr std::uint32_t capacity = 600;
    std::size_t appended_calls = 0, partial_uploads = 0;
    for (int trial = 0; trial < 300; ++trial) {
        // A draft head's id list: distinct ids, appended in arrival order.
        Ids pool(capacity);
        for (std::uint32_t i = 0; i < capacity; ++i) pool[i] = i * 7U + 3U;
        for (std::uint32_t i = capacity - 1U; i > 0U; --i) std::swap(pool[i], pool[next() % (i + 1U)]);
        if (trial % 5 == 0) std::sort(pool.begin(), pool.end());                       // ids arrive ascending
        if (trial % 5 == 1) std::sort(pool.begin(), pool.end(), std::greater<>());     // ids arrive descending
        std::vector<double> weights(capacity);
        for (auto& w : weights) w = 1.0 + static_cast<double>(next() % 1000U);
        Order live{Ids(capacity, 0xdeadbeefU), Ids(capacity, 0xdeadbeefU)};
        Ids scratch; scratch.reserve(capacity);
        const auto reserved = scratch.capacity();
        std::uint32_t uploaded = 0;
        while (uploaded < capacity) {
            const std::uint32_t grow = 1U + next() % (trial % 2 == 0 ? 4U : 90U);
            const std::uint32_t rows = std::min(capacity, uploaded + grow);
            const Order before = live;
            const Ids ids(pool.begin(), pool.begin() + rows);
            const auto first = strix::update_draft_vocabulary_order(ids, uploaded, rows, live.order.data(),
                                                                    live.sorted.data(), scratch);
            const auto want = reference(ids, rows);
            const bool same = std::equal(want.order.begin(), want.order.end(), live.order.begin()) &&
                              std::equal(want.sorted.begin(), want.sorted.end(), live.sorted.begin());
            expect(same, "the merged vocabulary order equals the full sort (rows " + std::to_string(rows) + ")");
            if (!same) return;
            // Everything below `first` kept its value (the device copy starts there), and `first` is exact: the
            // number of earlier ids below the smallest new one.
            const auto smallest = *std::min_element(ids.begin() + uploaded, ids.end());
            const auto below = static_cast<std::uint32_t>(
                std::count_if(ids.begin(), ids.begin() + uploaded, [&](std::uint32_t id) { return id < smallest; }));
            expect(first == (uploaded == 0U ? 0U : below), "the first changed index is the smallest new id's place");
            expect(std::equal(live.order.begin(), live.order.begin() + first, before.order.begin()) &&
                   std::equal(live.sorted.begin(), live.sorted.begin() + first, before.sorted.begin()),
                   "values below the first changed index are untouched");
            expect(std::is_sorted(live.sorted.begin(), live.sorted.begin() + rows) &&
                   std::adjacent_find(live.sorted.begin(), live.sorted.begin() + rows) == live.sorted.begin() + rows,
                   "ids ascend strictly");
            for (std::uint64_t seed = 0; seed < 4U; ++seed) {
                const double u = static_cast<double>((seed * 0x9e3779b97f4a7c15ULL + rows) % 1000003ULL) / 1000003.0;
                expect(sample(live, rows, weights, u) == sample(want, rows, weights, u), "the same seed draws the same token");
            }
            appended_calls += uploaded != 0U ? 1U : 0U;
            partial_uploads += first != 0U ? 1U : 0U;
            uploaded = rows;
        }
        expect(scratch.capacity() == reserved, "a reserved scratch never grows");
    }
    expect(appended_calls > 1000U && partial_uploads > 500U, "the sample exercises appends and partial uploads");

    Ids scratch;
    Ids order(8, 99U), sorted(8, 99U);
    const auto run = [&](const Ids& ids, std::uint32_t previous, std::uint32_t rows) {
        return strix::update_draft_vocabulary_order(ids, previous, rows, order.data(), sorted.data(), scratch);
    };
    const auto holds = [&](const Ids& want_order, const Ids& want_sorted) {
        return std::equal(want_order.begin(), want_order.end(), order.begin()) &&
               std::equal(want_sorted.begin(), want_sorted.end(), sorted.begin());
    };
    // Appends above every id touch nothing below them; an append below every id moves everything.
    expect(run({50, 20, 30}, 0, 3) == 0U && holds({1, 2, 0}, {20, 30, 50}), "first build");
    expect(run({50, 20, 30, 60, 70}, 3, 5) == 3U && holds({1, 2, 0, 3, 4}, {20, 30, 50, 60, 70}), "append above");
    expect(run({50, 20, 30, 60, 70, 10}, 5, 6) == 0U && holds({5, 1, 2, 0, 3, 4}, {10, 20, 30, 50, 60, 70}), "append below");
    expect(run({50, 20, 30, 60, 70, 10, 40, 65}, 6, 8) == 3U &&
           holds({5, 1, 2, 6, 0, 3, 7, 4}, {10, 20, 30, 40, 50, 60, 65, 70}), "append inside");
    // Fewer rows, or a list whose first part changed: rebuilt whole, never merged into stale values.
    expect(run({50, 20, 30}, 8, 3) == 0U && holds({1, 2, 0}, {20, 30, 50}), "fewer rows rebuild");
    expect(run({51, 20, 30, 5}, 3, 4) == 0U && holds({3, 1, 2, 0}, {5, 20, 30, 51}), "a changed earlier id rebuilds");
    expect(run({30, 20, 51, 5, 7}, 4, 5) == 0U && holds({3, 4, 1, 0, 2}, {5, 7, 20, 30, 51}), "reordered earlier ids rebuild");
    // No id list: entry r is token r.
    expect(run({}, 0, 4) == 0U && holds({0, 1, 2, 3}, {0, 1, 2, 3}), "identity vocabulary");
    expect(run({}, 4, 6) == 0U && holds({0, 1, 2, 3, 4, 5}, {0, 1, 2, 3, 4, 5}), "identity vocabulary grows");
    // Duplicate ids are refused on every path with the sampler's message.
    const auto refused = [&](const Ids& ids, std::uint32_t previous, std::uint32_t rows) {
        try { (void)run(ids, previous, rows); }
        catch (const std::invalid_argument& error) { return std::string(error.what()) == "token distribution ids must be distinct"; }
        return false;
    };
    expect(refused({4, 9, 4}, 0, 3), "a duplicate in a first build is refused");
    expect(run({4, 9, 6}, 0, 3) == 0U && refused({4, 9, 6, 9}, 3, 4), "an appended id equal to an earlier one is refused");
    expect(run({4, 9, 6}, 0, 3) == 0U && refused({4, 9, 6, 7, 7}, 3, 5), "two equal appended ids are refused");
    expect(run({4, 9, 6}, 0, 3) == 0U && refused({4, 9, 6, 2, 4}, 3, 5), "an appended duplicate below the first change is refused");
    expect(run({4, 9, 6, 2}, 0, 4) == 0U && holds({3, 0, 2, 1}, {2, 4, 6, 9}), "a rebuild after a refusal is whole");
    expect(throws([&] { (void)run({4, 9}, 0, 3); }), "fewer ids than rows are refused");
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--expect-host-path") {
        // Run with STRIX_SAMPLE_PATH=host: the off switch of the device sampler selects the host transform.
        const auto sampled = policy(0.7F, 0.9F, 7U);
        expect(strix::token_sampling_path(sampled) == strix::TokenSamplingPath::host,
               "STRIX_SAMPLE_PATH=host selects the host sampler");
        expect(!strix::device_token_sampling_enabled(sampled), "the host path disables device sampling");
        if (failures != 0) { std::cerr << failures << " failure(s)\n"; return EXIT_FAILURE; }
        std::cout << "host sampling path selected\n";
        return EXIT_SUCCESS;
    }
    test_same_transform();
    test_host_boundary_oracle();
    test_plan();
    test_draft_vocabulary_order();
    if (failures != 0) { std::cerr << failures << " failure(s)\n"; return EXIT_FAILURE; }
    std::cout << "device sampling plan tests passed\n";
    return EXIT_SUCCESS;
}
