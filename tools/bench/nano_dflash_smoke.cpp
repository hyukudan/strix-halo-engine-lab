// c++ -O2 -std=c++20 -Iinclude -Isrc tools/bench/nano_dflash_smoke.cpp src/core/sha256.cpp -o smoke
// ./smoke path/to/dflash_k4.fp16.bin path/to/dflash_k4.mxfp4.bin
#include "models/nemochonk/nano_dflash_driver.hpp"

#include <chrono>
#include <iostream>

namespace {
namespace df = strix::models::nemochonk::nano_dflash;

void smoke(const std::filesystem::path& path) {
    const auto model = df::DFlashRuntime::open(path);
    const auto v = model.view();
    if (v.k != 4) throw std::runtime_error("expected K=4");
    std::vector<float> taps(v.taps), scratch(v.scratch_floats()), work(df::k4_workspace(v));
    for (std::size_t i = 0; i < taps.size(); ++i)
        taps[i] = (static_cast<float>(i % 71) - 35.f) / 32.f;
    df::DFlashRunner reference(model, {scratch});
    std::array<std::uint32_t, 4> expected{}, actual{}, fast{};
    std::cout << path.filename() << " bytes=" << model.header().file_bytes
              << " weights=" << model.weights().size() << " payload=" << model.header().sha256 << '\n';
    auto time_ns = [](auto call) {
        const auto start = std::chrono::steady_clock::now();
        if (!call()) throw std::runtime_error("draft failed");
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
    };
    auto run = [&](std::uint32_t anchor, std::size_t capacity) {
        return df::draft_k4(v, taps.data(), anchor, work.data(), capacity, actual.data());
    };
    if (run(0, work.size()-1) || run(model.header().vocab, work.size()))
        throw std::runtime_error("accepted invalid workspace or anchor");
    for (auto anchor : {0u, model.header().vocab - 1, model.header().vocab / 3, model.header().vocab / 2}) {
        const auto ref_ns = time_ns([&] { return reference.draft_block(taps, anchor, expected); });
        const auto scalar_ns = time_ns([&] { return run(anchor, work.size()); });
        const auto fast_ns = time_ns([&] {
            return df::draft_k4_fast(v, taps.data(), anchor, work.data(), work.size(), fast.data());
        });
        std::cout << path.filename() << " host smoke anchor=" << anchor << " reference_ns=" << ref_ns
                  << " scalar_ns=" << scalar_ns << " fast_ns=" << fast_ns << " ids";
        for (auto id : actual) std::cout << ' ' << id;
        std::cout << " fast";
        for (auto id : fast) std::cout << ' ' << id;
        std::cout << " reference";
        for (auto id : expected) std::cout << ' ' << id;
        std::cout << '\n';
        if (actual != expected || fast != expected) throw std::runtime_error("token mismatch");
        for (auto& x : taps) x = -x;
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 2) throw std::runtime_error("usage: smoke <K4 export.bin> ...");
    for (int i = 1; i < argc; ++i) smoke(argv[i]);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
