// Link src/core/sha256.cpp and pass the directory containing both K4 exports.
#include "strix/models/nemochonk/nano_dflash_runtime.hpp"

#include <iostream>

namespace {
namespace df = strix::models::nemochonk::nano_dflash;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void exercise(const std::filesystem::path& path, df::Format format) {
    const auto model = df::DFlashRuntime::open(path);
    const auto& h = model.header();
    const auto v = model.view();
    check(h.format == format && v.k == 4 && v.depth == 2 && v.taps == 9216 &&
          v.rank == 512 && v.d == 1024 && v.vocab == 262144, "unexpected K4 export");
    std::vector<float> taps(v.taps);
    for (std::size_t i = 0; i < taps.size(); ++i)
        taps[i] = (static_cast<float>(i % 71) - 35.f) / 32.f;
    std::vector<float> workspace(v.scratch_floats() + 1, -999.f);
    auto storage = std::span<float>(workspace).first(v.scratch_floats());
    try {
        df::DFlashRunner short_runner(model, {storage.first(storage.size() - 1)});
        throw std::runtime_error("accepted short scratch");
    } catch (const std::invalid_argument&) {}
    df::DFlashRunner runner(model, {storage});
    std::array<std::uint32_t, 4> ids{};
    check(!runner.draft_block(taps, h.vocab, ids), "accepted invalid anchor");
    check(!runner.draft_block({}, 0, ids), "accepted missing taps");
    check(!runner.draft_block(taps, 0, {}), "accepted missing output");

    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    std::vector<char> bytes(static_cast<std::size_t>(h.file_bytes));
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    const auto reference = df::load(bytes);
    for (const auto anchor : {0u, h.vocab - 1}) {
        check(runner.draft_block(taps, anchor, ids), "draft failed");
        check(workspace.back() == -999.f, "scratch overrun");
        const auto logits = reference.forward(taps, anchor);
        std::cout << path.filename() << " anchor " << anchor << " ->";
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const auto* row = logits.data() + i * v.vocab;
            const auto best = std::max_element(row, row + v.vocab);
            check(ids[i] == static_cast<std::uint32_t>(best - row), "reference mismatch");
            std::cout << ' ' << ids[i];
        }
        std::cout << '\n';
        for (auto& x : taps) x = -x;
    }
}
} // namespace

int main(int argc, char** argv) try {
    check(argc == 2, "usage: nano_dflash_runtime_tests EXPORT_DIRECTORY");
    const std::filesystem::path root(argv[1]);
    exercise(root / "dflash_k4.fp16.bin", df::Format::fp16);
    exercise(root / "dflash_k4.mxfp4.bin", df::Format::mxfp4);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
