#pragma once

#include "serve/speculative_round.hpp"

#include <chrono>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::serve::test {

inline void mixed_verify_repair(unsigned lanes) {
    namespace gpu = device::native;
    constexpr unsigned regions = 32U, rows = 3U, width = 256U, tape_rows = 7U, reps = 5U;
    constexpr std::size_t history_elements = rows * width, tape_elements = tape_rows * width;
    const auto count = std::size_t{lanes} * regions;
    gpu::StreamOwner stream;
    gpu::Buffer<float> history(count * history_elements), reference(count * history_elements);
    gpu::Buffer<float> checkpoint(count * history_elements), tape(count * tape_elements);
    gpu::Buffer<RoundHistoryRegion> descriptions(count);
    gpu::Buffer<RepairTapedHistory> repairs(lanes);
    SpeculativeRoundHostBuffer<RepairTapedHistory> staging(lanes);
    std::vector<float> base(checkpoint.span().size()), recorded(tape.span().size());
    std::iota(base.begin(), base.end(), 1.0F);
    std::iota(recorded.begin(), recorded.end(), -static_cast<float>(recorded.size()));
    std::vector<RoundHistoryRegion> host_regions;
    const auto host_repairs = staging.host();
    for (unsigned lane = 0U; lane < lanes; ++lane) {
        const auto first = std::size_t{lane} * regions;
        host_repairs[lane] = {{descriptions.data() + first, history_elements, regions}, lane % 5U + 1U};
        for (auto region = first; region < first + regions; ++region)
            host_regions.push_back({history.data() + region * history_elements,
                checkpoint.data() + region * history_elements, tape.data() + region * tape_elements, rows, width});
    }
    const auto upload = [&](const auto& source, auto* destination) {
        gpu::copy(destination, source.data(), std::span(source).size_bytes(), gpu::host_to_device, stream.get());
    };
    upload(base, checkpoint.data());
    upload(recorded, tape.data());
    upload(host_regions, descriptions.data());
    const auto original = [&] {
        for (std::size_t i = 0U; i < count; ++i) {
            const auto& region = host_regions[i];
            const auto keep = host_repairs[i / regions].keep;
            auto* dst = reference.data() + i * history_elements;
            const auto retained = keep < rows ? std::size_t{rows - keep} * width : 0U;
            if (retained != 0U)
                gpu::copy(dst, region.checkpoint + keep * width, retained * sizeof(float), gpu::device_to_device, stream.get());
            const auto start = keep > rows ? (keep - rows) * width : 0U;
            gpu::copy(dst + retained, region.tape + start, (history_elements - retained) * sizeof(float),
                      gpu::device_to_device, stream.get());
        }
    };
    const auto batched = [&] {
        upload(host_repairs, repairs.data());
        gpu::check(core::pointwise::elements(count * history_elements,
            RepairCommittedHistories{repairs.data(), regions * history_elements}, stream.get()), "repair fixture histories");
    };
    const auto time = [&](const auto& run) {
        run();
        gpu::synchronize(stream.get());
        const auto start = std::chrono::steady_clock::now();
        for (unsigned rep = 0U; rep < reps; ++rep) {
            run();
            gpu::synchronize(stream.get());
        }
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / reps;
    };
    const double original_us = time(original), batched_us = time(batched);
    gpu::copy(base.data(), reference.data(), reference.span().size_bytes(), gpu::device_to_host, stream.get());
    std::vector<float> actual(base.size());
    gpu::copy(actual.data(), history.data(), history.span().size_bytes(), gpu::device_to_host, stream.get());
    gpu::synchronize(stream.get());
    if (std::memcmp(base.data(), actual.data(), history.span().size_bytes()) != 0)
        throw std::runtime_error("mixed history repair differs from the original copies");
    std::cout << "PASS mixed history repair lanes=" << lanes << " original_us=" << original_us
              << " batch_us=" << batched_us << '\n';
}

}  // namespace strix::serve::test
