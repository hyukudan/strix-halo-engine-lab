#include "strix/core/tiered_head_plan.hpp"
#include "core/tiered_head_fixture.hpp"
#include "core/tiered_head_launch.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {

using namespace tiered_head_test;

template <class F>
void rejects(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid input accepted");
}

void check_result(const th::Result& result, const th::Result& full) {
    require(result.receipt.pick.index == full.receipt.pick.index &&
            result.receipt.pick.nonfinite == full.receipt.pick.nonfinite &&
            sf::f2u(result.receipt.pick.value) == sf::f2u(full.receipt.pick.value), "native pick bits or status");
    if (result.policy.temperature == 0.0F) {
        require(result.ids == full.ids, "top-k ids differ");
        for (std::size_t j = 0; j < full.ids.size(); ++j)
            require(sf::f2u(result.logits[j]) == sf::f2u(full.logits[j]), "native top-k logit bits differ");
    } else {
        const auto a = result.distribution(), b = full.distribution();
        require(std::ranges::equal(a.tokens(), b.tokens()) && std::ranges::equal(a.probabilities(), b.probabilities()),
                "nucleus distribution differs");
    }
}

void transform_and_packing() {
    for (unsigned j = 0; j < 32U; ++j) {
        std::array<float, 32> x{};
        x[j] = 1.0F;
        th::fwht32(x);
        for (unsigned k = 0; k < 32U; ++k)
            require(x[k] == (std::popcount(j & k) % 2 == 0 ? 1.0F : -1.0F), "Sylvester order");
        th::fwht32(x);
        for (unsigned k = 0; k < 32U; ++k) require(x[k] == (k == j ? 32.0F : 0.0F), "H squared");
    }
    // Encode all eight levels and both signs, including bit 31 and a final partial cold group.
    constexpr th::Shape shape{7U, 288U, Format::bf16, 576U};
    Bytes w(shape.rows * shape.row_bytes);
    constexpr std::array<unsigned, 3> hot{6, 1, 4};
    const auto code = [](bool is_hot, unsigned row, unsigned k) {
        const auto n = (k + row) % (is_hot ? 8U : 2U);
        return static_cast<int>(2U * n) - (is_hot ? 7 : 1);
    };
    for (unsigned id = 0; id < shape.rows; ++id) {
        const bool is_hot = std::ranges::find(hot, id) != hot.end();
        for (unsigned base = 0; base < shape.width; base += 32U) {
            float v[32]{};
            for (unsigned j = 0; j < 32U; ++j) v[j] = static_cast<float>(code(is_hot, id, base + j));
            th::fwht32(v);
            for (unsigned j = 0; j < 32U; ++j) set(w, shape.width, id, base + j, v[j]);
        }
    }
    const auto plan = th::pack(shape, w, {true}, hot, 3U);
    const auto& p = plan.plane;
    require(p.usable() && p.layout.hot == hot.size() && p.ids == std::vector<unsigned>{6, 1, 4, 0, 2, 3, 5},
            "non-contiguous hot vocabulary");
    for (unsigned row = 0; row < shape.rows; ++row)
        for (unsigned k = 0; k < shape.width; ++k)
            require(p.code(row, k) == code(row < hot.size(), p.token(row), k) && p.scale(row, k / 32U) == 1.0F,
                    "packed mask or BF16 scale round trip");
    const auto serial = th::pack(shape, w, {true}, hot);
    require(serial.plane.masks == p.masks && serial.plane.scales == p.scales, "parallel packing differs");
    std::array<unsigned, 2> duplicate{1, 1}, outside{0, shape.rows};
    rejects([&] { (void)th::pack(shape, w, {true}, duplicate); });
    rejects([&] { (void)th::pack(shape, w, {true}, outside); });
    rejects([&] { (void)th::pack(shape, w, {true, 0, 257}); });
    rejects([&] { (void)th::pack(shape, std::span{w}.first(w.size() - 1U), {true}); });
    require(!th::supported({10, 64, Format::q4_k, 144}) && !th::supported({0, 32, Format::f16, 64}) &&
            !th::supported({7, 33, Format::bf16, 66}) && !th::supported({3, 32, Format::q8_0, 33}) &&
            !th::supported({7, 32, Format::bf16, 64, Order::q8_block}) &&
            !th::supported({10, 32, Format::f32, 128}) &&
            !th::supported({2, 32, Format::f16, std::numeric_limits<std::size_t>::max()}), "shape admission");
}

void guards_and_sampling() {
    constexpr th::Shape shape{300, 256, Format::bf16, 512};
    Bytes w(shape.rows * shape.row_bytes);
    std::vector<float> x(shape.width, 1.0F);
    set(w, shape.width, 5U, 1U, 128.0F);
    set(w, shape.width, 8U, 1U, 127.0F);
    set(w, shape.width, 100U, 2U, 126.0F);
    auto plan = th::pack(shape, w, {true, 32U, 128U});
    auto full = th::pack(shape, w, {});
    require(!full.plane.usable() && th::evaluate(full, x).receipt.reason == th::Reason::disabled, "OFF bypass");
    for (const auto& policy : {strix::TokenSamplingPolicy{}, strix::TokenSamplingPolicy{.top_k = 3},
                               strix::TokenSamplingPolicy{.temperature = 1.0F, .top_p = 0.9F},
                               strix::TokenSamplingPolicy{.temperature = 30.0F, .top_k = 2, .top_p = 0.7F},
                               strix::TokenSamplingPolicy{.temperature = 30.0F, .top_p = 0.9F, .min_p = 0.2F}}) {
        const auto result = th::evaluate(plan, x, policy);
        require(result.receipt.certified() && result.receipt.refined == 128U, "separated rows should certify");
        check_result(result, th::evaluate(full, x, policy));
    }
    const strix::TokenSamplingPolicy nucleus{.temperature = 30.0F, .top_p = 0.95F};
    const auto replay = th::evaluate(plan, x, nucleus);
    require(replay.receipt.reason == th::Reason::sampling_tail && replay.receipt.count == shape.rows,
            "uncertain normalization must replay");
    check_result(replay, th::evaluate(full, x, nucleus));
    const auto wide = th::evaluate(plan, x, {.top_k = 150U});
    require(!wide.receipt.certified(), "top-k beyond proposal capacity");
    check_result(wide, th::evaluate(full, x, {.top_k = 150U}));
    // A cold constant row is almost entirely lost after taking signs. Its
    // estimate is zero for this query but its native dot wins by a wide margin.
    for (unsigned j = 0; j < shape.width; ++j) {
        set(w, shape.width, 299U, j, 1.0F);
        if (j % 32U == 0) x[j] = 0.0F;
    }
    plan = th::pack(shape, w, {true, 32U, 2U});
    th::Trace trace;
    const auto outlier = th::evaluate(plan, x, {}, &trace);
    require(std::ranges::find(trace.shortlist, 299U) == trace.shortlist.end() &&
            outlier.receipt.reason == th::Reason::overlap && outlier.receipt.pick.index == 299U &&
            outlier.receipt.omitted_upper >= outlier.receipt.pick.value, "missed cold winner did not trigger replay");
    check_result(outlier, th::evaluate(full, x));
    x.assign(shape.width, -0.0F);
    const auto tie = th::evaluate(plan, x);
    require(!tie.receipt.certified() && tie.receipt.pick.index == 0U, "zeros tie by original id");
    for (const auto v : {0x1p40F, 0x1p-100F, std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::infinity()}) {
        x[0] = v;
        const auto r = th::evaluate(plan, x);
        require(r.receipt.reason == th::Reason::activation_guard, "unsafe activation must replay");
        check_result(r, th::evaluate(full, x));
    }
    x[0] = 1.0F;
    set(w, shape.width, 45U, 0U, std::numeric_limits<float>::infinity());
    plan = th::pack(shape, w, {true});
    const auto bad = th::evaluate(plan, x);
    require(!plan.plane.usable() && bad.receipt.reason == th::Reason::weight_guard && bad.receipt.pick.nonfinite == 1,
            "unsafe weight must disable plane");
    rejects([&] { (void)th::evaluate_rows(plan, x, 17U, shape.width); });
    rejects([&] { (void)th::evaluate_rows(plan, x, 1U, shape.width - 1U); });
    rejects([&] { (void)th::evaluate_rows(plan, x, 2U, shape.width); });
    rejects([&] { (void)th::evaluate(plan, x, {.temperature = -1.0F}); });
}

void native_formats() {
    std::mt19937 rng(7321U);
    std::normal_distribution<float> normal;
    for (const auto& [format, order] : {std::pair{Format::bf16, Order::dense16},
             {Format::bf16, Order::dense8}, {Format::bf16, Order::dense8_fma}, {Format::f16, Order::dense16},
             {Format::q8_0, Order::dense16}, {Format::q8_0, Order::q8_prefetch8}, {Format::q8_0, Order::q8_block},
             {Format::q4_k, Order::dense16}, {Format::q4_k, Order::dense8}}) {
        constexpr unsigned width = 768, rows = 67, pitch = width + 4U;
        const th::Shape s{rows, width, format, th::native_bytes(format, width) + 16U, order,
                          format == Format::bf16 ? 30.0F : 0.0F};
        const auto w = random_weights(s, rng);
        const auto plan = th::pack(s, w, {true, 17, 15});
        const auto full = th::pack(s, w, {});
        require(plan.plane.usable(), "native format packing");
        std::vector<float> x(pitch * th::max_lanes);
        for (auto& v : x) v = normal(rng);
        const auto expected = th::evaluate_rows(full, x, th::max_lanes, pitch, {.top_k = 5});
        for (unsigned l = 0; l < th::max_lanes; ++l) {
            th::Trace trace;
            const auto one = std::span{x}.subspan(l * pitch, width);
            const auto r = th::evaluate(plan, one, {.top_k = 5}, &trace);
            check_result(r, expected[l]);
            for (unsigned i = 0; i < rows; ++i)
                require(th::native_logit(plan, i, one) <= trace.estimates[i].upper, "native upper bound violation");
        }
        th::Stats stats;
        for (unsigned lanes = 1U; lanes <= th::max_lanes; ++lanes) {
            const auto results = th::evaluate_rows(plan, x, lanes, pitch, {.top_k = 5}, &stats);
            for (unsigned l = 0; l < lanes; ++l) check_result(results[l], expected[l]);
        }
        require(stats.certified + stats.fallback == 136U && stats.refined == 136U * 15U &&
                stats.native_rows == stats.refined + stats.fallback * rows, "lane receipt counters");
        const auto all = th::pack(s, w, {true, 0U, 256U});
        const auto r = th::evaluate(all, std::span{x}.first(width), {.top_k = 5});
        require(r.receipt.certified() && r.receipt.refined == rows, "small vocabulary shortlist clipping");
        check_result(r, expected[0]);
    }
}

void launch_contract() {
    constexpr th::Shape shape{19U, 256U, Format::bf16, 512U};
    constexpr th::Layout layout{shape.rows, shape.width, 3U, 12U};
    constexpr auto scratch = th::scratch_layout(layout, 2U);
    static_assert(scratch.bytes && scratch.bytes % 256U == 0U);
    static_assert(!th::scratch_layout(layout, 17U).bytes && !th::scratch_layout(layout, 0).bytes);
    static_assert(!th::scratch_layout({100U, 256U, 101U, 10U}, 1U).bytes);
    static_assert(!th::scratch_layout({1000U, 256U, 1U, 257U}, 1U).bytes);
    static_assert(!th::scratch_layout({10U, 256U, 3U, 11U}, 1U).bytes);
    alignas(256) std::array<std::uint8_t, scratch.bytes> bytes{};
    alignas(16) std::array<float, 2U * shape.width> x{};
    alignas(16) std::array<std::uint8_t, shape.row_bytes * shape.rows> w{};
    alignas(16) std::array<unsigned, layout.words()> masks{};
    std::array<std::uint16_t, layout.scales()> scales{};
    std::array<th::Radius, shape.rows> radii{};
    const th::Launch a{{shape, layout, w.data(), masks.data(), scales.data(), radii.data(), nullptr},
                       x.data(), 2U, shape.width, bytes.data(), bytes.size()};
    require(th::valid(a), "valid launch");
    const auto invalid = [&](auto change) {
        auto b = a;
        change(b);
        require(!th::valid(b), "bad launch admitted");
    };
    invalid([](auto& b) { b.lanes = 3U; });
    invalid([](auto& b) { ++b.stride; });
    invalid([](auto& b) { --b.bytes; });
    invalid([](auto& b) { ++b.scratch; });
    invalid([](auto& b) { ++b.x; });
    invalid([](auto& b) { b.image.weights = b.scratch; });
    invalid([](auto& b) { b.image.ids = reinterpret_cast<const unsigned*>(b.scratch + 4U); });
    invalid([](auto& b) { ++b.image.masks; });
    invalid([](auto& b) { b.image.radii = nullptr; });
    invalid([](auto& b) { b.image.scales = nullptr; });
    invalid([](auto& b) { b.image.shape.softcap = 30.0F; });
    invalid([](auto& b) { ++b.image.layout.rows; });
    invalid([](auto& b) { b.image.shape.row_bytes = std::numeric_limits<std::size_t>::max(); });
    require(th::detail::cap_operand(0U) < 0 && th::detail::cap_operand(th::detail::finite_bf16 - 1U) > 0,
            "softcap proof domain");
    for (unsigned i = 1U; i < th::detail::finite_bf16; ++i)
        require(th::detail::cap_operand(i - 1U) <= th::detail::cap_operand(i), "BF16 value order");
}

void filter_boundaries() {
    using th::Reason;
    using th::detail::decide;
    const auto greedy = th::filter({});
    require(decide(greedy, 3, 3, 3, 1, 4) == Reason::overlap, "unrescored equal score could win by id");
    require(decide(greedy, std::nextafter(3.0F, 2.0F), 3, 3, 1, 4) == Reason::certified, "strict gap");
    const auto top = th::filter({.top_k = 2});
    require(decide(top, 2, 3, 2, 2, 4) == Reason::overlap, "top-k ties");
    const auto sampling = th::filter({.temperature = 1.0F, .top_p = 0.8F});
    const auto cut = static_cast<float>(sampling.cutoff);
    require(decide(sampling, cut, 0, 0, 2, 4) == Reason::sampling_tail, "cutoff includes equality");
    require(decide(sampling, std::nextafter(cut, cut - 1.0F), 0, 0, 2, 4) == Reason::certified,
            "cutoff excludes smaller weights");
    const auto normalized = th::filter({.temperature = 1.0F, .top_k = 2, .top_p = 0.95F});
    require(decide(normalized, 0.0F, 1.0F, 0x1p-80F, 2, 4) == Reason::sampling_tail,
            "distinct logits can have equal normalized offsets");
    require(decide(normalized, 0.0F, 1.0F, 0x1p-20F, 2, 4) == Reason::certified, "normalized top-k gap");
}

void traffic() {
    constexpr unsigned width = 4096, rows = 152064, hot = 16384;
    constexpr th::Layout l{rows, width, hot, 128};
    constexpr auto cold_bytes = width / 8U + width / 256U * 2U;
    constexpr auto hot_bytes = 3U * width / 8U + width / 32U * 2U;
    static_assert(cold_bytes == 544 && hot_bytes == 1792);
    static_assert(width * 2.0 / cold_bytes > 15.0 && width / 32U * 34U == 8U * cold_bytes);
    constexpr auto payload = l.words() * 4U + l.scales() * 2U;
    static_assert(payload == hot * hot_bytes + (rows - hot) * cold_bytes);
    const auto plane = payload + rows * sizeof(th::Radius);
    const auto bf16 = th::native_bytes(Format::bf16, width);
    const auto q8 = th::native_bytes(Format::q8_0, width);
    require(plane + 128U * bf16 < rows * bf16 / 11U && plane + 128U * q8 < rows * q8 / 6U,
            "plane plus certificate metadata and shortlist");
    std::printf("logical B at V=%u K=%u hot=%u payload=%zu plane=%zu BF16=%zu +128=%zu Q8=%zu +128=%zu\n",
                rows, width, hot, static_cast<std::size_t>(payload), static_cast<std::size_t>(plane),
                rows * bf16, plane + 128U * bf16, rows * q8, plane + 128U * q8);
}

// A correlated synthetic readout: hidden states are noisy mixtures of one
// vocabulary direction and independent Gaussian context. Both tiers supply
// targets. Count actual full-head winners, never assume the target won.
void large_vocabulary(bool extended) {
    constexpr unsigned rows = 152064, hot = 16384;
    const unsigned width = extended ? 2048U : 512U;
    const th::Shape s{rows, width, Format::bf16, 2U * width};
    std::mt19937 rng(291384U);
    std::normal_distribution<float> normal;
    Bytes w(rows * s.row_bytes);
    for (std::size_t i = 0; i < w.size(); i += 2U) put(w.data() + i, sf::bf16_encode(normal(rng) * 0.02F));
    const auto plan = th::pack(s, w, {true, hot, 128}, {}, 4U);
    require(plan.plane.usable() && plan.plane.ids.empty(), "152K plane");
    const auto& layout = plan.plane.layout;
    require(plan.plane.bytes() == layout.words() * 4U + layout.scales() * 2U + rows * sizeof(th::Radius),
            "152K physical plane size");
    unsigned hits = 0, cold = 0;
    th::Stats stats;
    const unsigned trials = extended ? 1024U : 16U;
    // Both tiers see every correlation. Also record an independent negative
    // control, outside the correlated recall target, without a planted winner.
    constexpr float correlations[]{0.20F, 0.25F, 0.30F, 0.35F, 0.45F, 0.55F, 0.75F, 0.90F};
    const unsigned controls = extended ? 32U : 0U;
    unsigned control_hits = 0;
    th::Stats control_stats;
    for (unsigned r = 0; r < trials + controls; ++r) {
        const unsigned target = r % 2U ? hot + static_cast<unsigned>(rng() % (rows - hot)) :
                                         static_cast<unsigned>(rng() % hot);
        const unsigned band = extended ? (r / 2U) % 8U : 4U + (r / 2U) % 4U;
        const float cosine = r >= trials ? 0.0F : correlations[band];
        std::vector<float> x(width);
        for (unsigned i = 0; i < width; ++i) {
            const float direction = th::detail::decode<Format::bf16>(w.data() + target * s.row_bytes, i) / 0.02F;
            x[i] = cosine * direction + std::sqrt(1.0F - cosine * cosine) * normal(rng);
        }
        th::Trace trace;
        const auto result = th::evaluate(plan, x, {}, &trace);
        (r < trials ? stats : control_stats).record(result.receipt);
        strix::head_argmax::Pick reference;
        for (unsigned i = 0; i < rows; ++i) {
            const float value = th::native_logit(plan, i, x);
            require(value <= trace.estimates[i].upper, "152K upper bound");
            reference = strix::head_argmax::merge(reference, {value, i, 0U});
        }
        if (std::ranges::find(trace.shortlist, reference.index) != trace.shortlist.end())
            ++(r < trials ? hits : control_hits);
        if (r < trials && reference.index >= hot) ++cold;
        require(result.ids.size() == 1 && result.ids[0] == reference.index &&
                sf::f2u(result.logits[0]) == sf::f2u(reference.value), "152K greedy exactness");
    }
    std::printf("synthetic V=%u K=%u top128 hits=%u/%u cold winners=%u certified=%llu replay=%llu\n",
                rows, width, hits, trials, cold, static_cast<unsigned long long>(stats.certified),
                static_cast<unsigned long long>(stats.fallback));
    require(hits * 1000U > trials * 999U && cold && cold < trials, "synthetic shortlist recall");
    require(stats.certified && stats.fallback && stats.certified + stats.fallback == trials, "152K decision coverage");
    if (controls)
        std::printf("independent control hits=%u/%u certified=%llu replay=%llu\n", control_hits, controls,
                    static_cast<unsigned long long>(control_stats.certified),
                    static_cast<unsigned long long>(control_stats.fallback));
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--expect-enabled")
            return th::resolve().enabled ? 0 : 1;
        if (argc == 2 && std::string_view(argv[1]) == "--expect-disabled")
            return th::resolve().enabled ? 1 : 0;
        launch_contract();
        filter_boundaries();
        transform_and_packing();
        guards_and_sampling();
        native_formats();
        traffic();
        large_vocabulary(argc == 2 && std::string_view(argv[1]) == "--extended");
        std::puts("tiered head host checks passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tiered head: %s\n", e.what());
        return 1;
    }
}
