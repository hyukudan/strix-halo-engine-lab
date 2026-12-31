#include "h3/block/block_telemetry.hpp"

#include <cstring>
#include <functional>
#include <iostream>

using namespace strix::h3::block;

static void require(bool ok) {
    if (!ok) throw std::logic_error("telemetry check failed");
}

template<class Run>
static void rejects(Run run, const char* message) {
    try {
        run();
    } catch (const std::runtime_error& e) {
        require(std::string(e.what()).find(message) != std::string::npos);
        return;
    }
    throw std::logic_error("missing telemetry error");
}

int main() {
    detail::BlockTelemetry record{};
    DeviceForwardTaps taps;
    unsigned flushed = 7, bound = 0, errors = 0;
    float maxima[4 * kHeads]{};
    maxima[3 * kHeads - 1] = 9;
    maxima[4 * kHeads - 1] = 16;
    int waits = 0;
    bool fail_wait = false;
    auto run = [&](bool strict, double limit) {
        std::vector<std::function<void()>> pending;
        auto copy = [&](void* dst, const void* src, std::size_t bytes) {
            pending.emplace_back([=] { std::memcpy(dst, src, bytes); });
        };
        detail::collect_telemetry(record, 2, &flushed, maxima, &bound, copy,
            [&](auto& r) {
                require(pending.size() == 3);
                copy(&r.errors, &errors, sizeof(errors));
            },
            [&] {
                ++waits;
                require(pending.size() == 4);
                if (fail_wait) throw std::runtime_error("wait failed");
                for (auto& op : pending) op();
                pending.clear();
            },
            [&](const auto& r) {
                require(pending.empty());
                strix::h3::levers::sparse::check_lut_errors(r.errors);
            });
        detail::validate_telemetry(record, 2, record.flushed, record.bound, strict, limit, &taps);
    };
    run(false, 10);
    require(waits == 1 && taps.flushed_groups == 7 && taps.attn_score_block == 1);
    require(taps.attn_score_max == attn_score_from_sumsq(9, 16));
    bound = 3;
    rejects([&] { run(false, 10); }, "bound_rows telemetry 3");
    rejects([&] { run(false, 0); }, "violated in block 1");
    rejects([&] { run(true, 0); }, "7 flushed");
    errors = 2;
    rejects([&] { run(true, 0); }, "2 LUT contract violations");
    fail_wait = true;
    rejects([&] { run(true, 0); }, "wait failed");
    require(waits == 6);
    // A dense partial stack copies only its active prefix, even on record reuse.
    waits = 0;
    record.maxima[2 * kHeads] = 42;
    auto dense_copy = [](void* dst, const void* src, std::size_t bytes) { std::memcpy(dst, src, bytes); };
    detail::collect_telemetry(record, 1, nullptr, maxima, nullptr, dense_copy,
        [](auto&) {}, [&] { ++waits; }, [](const auto&) {});
    require(waits == 1 && record.maxima[2 * kHeads] == 42);
    rejects([&] {
        detail::collect_telemetry(record, 1, &flushed, maxima, &bound, dense_copy,
            [](auto&) { throw std::runtime_error("enqueue failed"); },
            [&] { ++waits; }, [](const auto&) { require(false); });
    }, "enqueue failed");
    require(waits == 2);
    std::cout << "block telemetry OK\n";
}
