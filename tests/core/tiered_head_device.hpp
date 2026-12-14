#pragma once

#include "tiered_head_fixture.hpp"
#include "core/tiered_head_resident.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>

namespace tiered_head_test {

namespace rt = th::rt;
using strix::head_argmax::Pick;

template <class T>
std::vector<T> readback(const T* ptr, std::size_t n, rt::Stream stream) {
    std::vector<T> dst(n);
    rt::copy(dst.data(), ptr, n * sizeof(T), rt::device_to_host, stream);
    rt::synchronize(stream);
    return dst;
}

void same_pick(Pick a, Pick b) {
    require(a.index == b.index && sf::f2u(a.value) == sf::f2u(b.value) && a.nonfinite == b.nonfinite,
            "native index, logit bits or status");
}

struct Emit {
    Pick* out;
    __device__ void operator()(unsigned lane, Pick pick) const { out[lane] = pick; }
};

struct Case {
    rt::Stream stream;
    th::Plan plan;
    rt::Buffer<std::uint8_t> native;
    rt::Buffer<float> input;
    std::unique_ptr<th::Resident> resident;
    unsigned pitch;

    Case(rt::Stream s, th::Shape shape, const Bytes& w, th::Options opt, std::span<const unsigned> hot = {})
        : stream(s), plan(th::pack(shape, w, opt, hot)), native(w.size()),
          input((shape.width + 4U) * (th::max_lanes + 1U)), pitch(shape.width + 4U) {
        rt::copy(native.data(), w.data(), w.size(), rt::host_to_device, s);
        require(!th::Resident::build(shape, native.data(), w, 1U, s, {}), "OFF must not allocate a plane");
        resident = th::Resident::build(shape, native.data(), w, 1U, s, opt, hot);
        require(resident && resident->reserve(th::max_lanes), "resident build or capacity");
        require(resident->device_bytes() == plan.plane.bytes() + th::max_lanes * sizeof(th::Stats) +
                th::scratch_layout(plan.plane.layout, th::max_lanes).bytes, "resident accounting");
    }

    void upload(std::span<const float> x) const {
        require(x.size_bytes() <= input.span().size_bytes(), "input extent");
        rt::copy(input.data(), x.data(), x.size_bytes(), rt::host_to_device, stream);
    }

    // Compare every selected row, the maximum omitted bound and *all*
    // native logit bits on fallback. No ordering assumption for the compact set.
    th::Stats run(std::span<const float> x, unsigned lanes, strix::TokenSamplingPolicy policy = {}) const {
        const auto& shape = plan.shape;
        const auto m = plan.plane.layout.shortlist;
        upload(x);
        auto a = resident->launch(input.data(), lanes, pitch, policy);
        rt::check(th::backend::enqueue(a, stream), "enqueue tiered head");
        const auto work = a.workspace();
        const auto receipts = readback(work.receipts, lanes, stream);
        const auto logits = readback(work.logits, std::size_t{lanes} * shape.rows, stream);
        const auto ids = readback(work.ids, std::size_t{lanes} * m, stream);
        const auto estimates = readback(work.estimates, std::size_t{lanes} * shape.rows, stream);
        th::Stats stats;
        for (unsigned r = 0; r < lanes; ++r) {
            const auto one = x.subspan(r * pitch, shape.width);
            const auto& got = receipts[r];
            th::Trace trace;
            const auto ref = th::evaluate(plan, one, policy, &trace);
            same_pick(got.pick, ref.receipt.pick);
            require(got.reason == ref.receipt.reason && got.count == ref.receipt.count &&
                    got.refined == ref.receipt.refined, "wrong decision or receipt");
            const auto base = std::size_t{r} * shape.rows;
            if (got.refined) {
                std::vector<unsigned> set_ids(ids.begin() + r * m, ids.begin() + (r + 1U) * m);
                std::sort(set_ids.begin(), set_ids.end());
                std::sort(trace.shortlist.begin(), trace.shortlist.end());
                require(trace.shortlist == set_ids, "device top-M membership or tie break");
                require(sf::f2u(got.omitted_upper) == sf::f2u(ref.receipt.omitted_upper), "lost upper bound");
                for (unsigned i = 0; i < shape.rows; ++i) {
                    const auto e = estimates[base + i];
                    require(sf::f2u(e.score) == sf::f2u(trace.estimates[i].score) &&
                            sf::f2u(e.upper) == sf::f2u(trace.estimates[i].upper), "pass-1 bits or bound");
                    require(th::native_logit(plan, i, one) <= e.upper, "device upper bound violation");
                }
            }
            th::Result actual;
            actual.policy = policy;
            for (unsigned j = 0; j < got.count; ++j) {
                const auto id = got.certified() ? ids[r * m + j] : j;
                const auto expected = th::native_logit(plan, id, one);
                const auto native_logit = logits[base + j];
                require(sf::f2u(native_logit) == sf::f2u(expected) ||
                        (std::isnan(native_logit) && std::isnan(expected)), "native row bits");
                actual.ids.push_back(id);
                actual.logits.push_back(native_logit);
            }
            if (policy.temperature > 0.0F) {
                const auto full = th::evaluate(th::pack(shape, plan.native, {}), one, policy).distribution();
                const auto dist = actual.distribution();
                require(std::ranges::equal(dist.tokens(), full.tokens()) &&
                        std::ranges::equal(dist.probabilities(), full.probabilities()), "sampling TV");
            }
            stats.record(got);
        }
        return stats;
    }
};

void random_cases(rt::Stream stream) {
    std::mt19937 rng(382U);
    std::normal_distribution<float> normal;
#if defined(__HIPCC__)
    constexpr auto dense = Order::dense16, q8 = Order::dense16;
#else
    constexpr auto dense = Order::dense8, q8 = Order::q8_block;
#endif
    for (const auto& [format, order] : {std::pair{Format::bf16, th::bf16_order},
             {Format::f16, dense}, {Format::q8_0, q8}, {Format::q4_k, dense}
#if defined(__HIPCC__)
             , {Format::q8_0, Order::q8_prefetch8}
#endif
         }) {
        const unsigned width = format == Format::bf16 ? 288U : 768U;
        const unsigned rows = format == Format::bf16 ? 8205U : 313U;
        const th::Shape shape{rows, width, format, th::native_bytes(format, width) + 16U, order};
        const auto w = random_weights(shape, rng);
        std::vector<unsigned> hot(73U);
        for (unsigned j = 0; j < hot.size(); ++j) hot[j] = rows - 1U - j * 2U;
        const Case c(stream, shape, w, {true, static_cast<unsigned>(hot.size()), 128U}, hot);
        std::vector<float> x(th::max_lanes * c.pitch);
        for (auto& v : x) v = normal(rng);
        const unsigned limit = format == Format::bf16 ? 4U : th::max_lanes;
        for (unsigned n = 1U; n <= limit; ++n) c.run(x, n, {.top_k = 5U});
        if (format == Format::bf16) c.run(x, th::max_lanes);
        auto a = c.resident->launch(c.input.data(), 3U, c.pitch);
        a.bytes = th::scratch_layout(a.image.layout, a.lanes).bytes - 1U;
        require(th::backend::enqueue(a, stream) == th::invalid, "short scratch accepted");
        a = c.resident->launch(c.input.data(), 1U, c.pitch);
        a.x = reinterpret_cast<const float*>(a.scratch);
        require(th::backend::enqueue(a, stream) == th::invalid, "aliased scratch accepted");
        a = c.resident->launch(c.input.data(), 1U, c.pitch, {.temperature = -1.0F});
        require(th::backend::enqueue(a, stream) == th::invalid, "invalid filter accepted");
        a.policy = {};
        a.image.shape.order = dense == Order::dense16 ? Order::dense8 : Order::dense16;
        require(th::backend::enqueue(a, stream) == th::invalid, "foreign native order accepted");
    }
}

void certify_and_replay(rt::Stream stream) {
    constexpr th::Shape shape{8205, 256, Format::bf16, 512, th::bf16_order};
    Bytes w(shape.rows * shape.row_bytes);
    set(w, shape.width, 5U, 1U, 128.0F);
    set(w, shape.width, 4101U, 1U, 127.0F);
    set(w, shape.width, 8204U, 1U, 126.0F);
    const Case c(stream, shape, w, {true, 32, 128});
    std::vector<float> x((th::max_lanes + 1U) * c.pitch, 1.0F);
    for (const auto& p : {strix::TokenSamplingPolicy{}, strix::TokenSamplingPolicy{.top_k = 3},
                          strix::TokenSamplingPolicy{.temperature = 1.0F, .top_p = 0.9F},
                          strix::TokenSamplingPolicy{.temperature = 30.0F, .top_k = 2, .top_p = 0.7F},
                          strix::TokenSamplingPolicy{.temperature = 30.0F, .top_p = 0.9F, .min_p = 0.2F}})
        require(c.run(x, 1U, p).certified == 1U, "separated rows should certify");
    require(c.run(x, 1U, {.temperature = 30.0F, .top_p = 0.9F}).fallback == 1U, "uncertain mass");
    require(c.run(x, 1U, {.top_k = 150U}).fallback == 1U, "k > M");

    // One captured program, changing hidden state. Include a second dispatch
    // of one lane, an exact tie and an input refused by the bound.
    constexpr unsigned lanes = th::max_lanes + 1U;
    rt::Buffer<Pick> out(lanes);
    rt::StepGraph graph;
    auto work = [&] {
        rt::check(c.resident->greedy(c.input.data(), lanes, c.pitch, Emit{out.data()}, stream), "greedy");
    };
    th::Stats expected;
    for (unsigned step = 0; step < 3U; ++step) {
        for (unsigned r = 0; r < lanes; ++r) {
            auto lane = std::span{x}.subspan(r * c.pitch, shape.width);
            std::fill(lane.begin(), lane.end(), (step + r) % 2U ? 1.0F : -0.0F);
            if (r == 1U) lane[3] = 0x1p40F;
        }
        c.upload(x);
        require(graph.try_launch_resident(stream, lanes, work, lanes), "resident graph launch");
        const auto picks = readback(out.data(), lanes, stream);
        for (unsigned r = 0; r < lanes; ++r) {
            const auto ref = th::evaluate(c.plan, std::span{x}.subspan(r * c.pitch, shape.width));
            expected.record(ref.receipt);
            same_pick(picks[r], ref.receipt.pick);
        }
    }
    const auto stats = c.resident->stats(stream);
    require(graph.instantiations() == 1U && stats.certified && stats.fallback &&
            stats.certified == expected.certified && stats.fallback == expected.fallback &&
            stats.refined == expected.refined && stats.native_rows == expected.native_rows, "replay receipt");

    for (unsigned j = 0; j < shape.width; ++j) {
        set(w, shape.width, 8194U, j, 1.0F);
        x[j] = j % 32U == 0U ? 0.0F : 1.0F;
    }
    const Case trap(stream, shape, w, {true, 32, 2});
    const auto bad = trap.run(x, 1U);
    require(bad.fallback == 1U && bad.refined == 2U, "missed cold winner");
    x[0] = std::numeric_limits<float>::quiet_NaN();
    require(trap.run(x, 1U).refined == 0U, "nonfinite guard");
    std::fill(x.begin(), x.end(), 0.0F);
    const Case cold(stream, shape, w, {true, 0, 256});
    require(cold.run(x, 1U).fallback == 1U, "all-cold tie");
    const Case hot(stream, shape, w, {true, shape.rows, 1});
    require(hot.run(x, 1U).fallback == 1U, "all-hot tie");
    constexpr th::Shape small{13, 256, Format::bf16, 512, th::bf16_order};
    const Bytes small_w(small.rows * small.row_bytes);
    const Case all(stream, small, small_w, {true, 3, 128});
    require(all.run(x, 1U).certified == 1U, "entire vocabulary refined");
}

inline int run_device_tests() {
    try {
        rt::StreamOwner stream;
        random_cases(stream.get());
        certify_and_replay(stream.get());
        std::puts("tiered head device checks passed");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tiered head device failure %s\n", e.what());
        return 1;
    }
}

}  // namespace tiered_head_test
