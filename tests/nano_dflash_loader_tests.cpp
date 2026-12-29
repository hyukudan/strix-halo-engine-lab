// Run via python -B tests/nano_dflash_interop.py <path to this executable>.
#include "strix/models/nemochonk/nano_dflash_runtime.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

namespace {
namespace df = strix::models::nemochonk::nano_dflash;
using std::filesystem::path;

std::string read_file(const path& name) {
    std::ifstream in(name, std::ios::binary);
    if (!in) throw std::runtime_error("missing fixture " + name.string());
    return {std::istreambuf_iterator<char>(in), {}};
}

template<class F>
void rejects(F fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected rejection");
}

void check(const path& root, unsigned block, std::string fmt, unsigned rank) {
    auto name = root / (std::to_string(block) + "-" + fmt + "-" + std::to_string(rank));
    auto file = read_file(name);
    auto model = df::load(file);
    const auto& h = model.header();
    if (h.live_align || h.block_size != block || h.hidden != 40 || h.rank != rank || h.n_layers != 2 ||
        h.teacher_dim != 11 || h.vocab != 37 || h.file_bytes != file.size() ||
        h.format != (fmt == "fp16" ? df::Format::fp16 : df::Format::mxfp4))
        throw std::runtime_error("wrong header");

    std::ifstream ref(name.replace_extension(".ref"), std::ios::binary);
    ref.exceptions(std::ios::failbit | std::ios::badbit);
    float taps[2][33];
    ref.read(reinterpret_cast<char*>(taps), sizeof taps);
    if (block == 4 && fmt == "fp16" && rank == 19) {
        const auto legacy = df::DFlashRuntime::open(root / "4-fp16-19");
        const auto live = df::DFlashRuntime::open(root / "live");
        const auto v = live.view();
        if (!legacy.view().needs_anchor() || legacy.view().proposal_taps(taps[0], taps[1]) != taps[1] ||
            !live.header().live_align || v.needs_anchor() || v.proposal_taps(taps[0], taps[1]) != taps[0])
            throw std::runtime_error("wrong DFlash alignment route");
        std::vector<float> work(v.scratch_floats());
        df::DFlashRunner runner(live, {work});
        std::ifstream expected(root / "live.ref", std::ios::binary);
        for (unsigned i = 0; i < 2; ++i) {
            std::array<std::uint32_t, 4> ids{}, want{};
            if (!expected.read(reinterpret_cast<char*>(want.data()), sizeof want) ||
                !runner.draft_block(taps[i], 36 * (1 - i), ids) || ids != want)
                throw std::runtime_error("live pending-token proposals differ");
        }
    }
    float worst = 0;
    for (unsigned i = 0; i < 2; ++i) {
        auto logits = model.forward(taps[i], 36 * i);
        if (logits.size() != block * 37) throw std::runtime_error("wrong logit count");
        for (float actual : logits) {
            float expected;
            ref.read(reinterpret_cast<char*>(&expected), sizeof expected);
            const float error = std::abs(actual - expected);
            if (!(error <= 2e-5f)) throw std::runtime_error("logit mismatch " + std::to_string(error));
            worst = std::max(worst, error);
        }
    }
    std::cout << name.filename() << " max error " << worst << '\n';
    rejects([&] { model.forward(taps[0], 37); });
    rejects([&] { model.forward({}, 0); });
    for (auto size : {std::size_t{0}, df::header_bytes - 1, file.size() - 1})
        rejects([&] { df::load(std::span<const char>(file).first(size)); });
    const auto seal = file.find("\"header_sha256\":\"") + 17;
    for (auto pos : {std::size_t{0}, std::size_t{8}, seal, df::header_bytes, file.size() - 1}) {
        auto bad = file;
        bad[pos] = bad[pos] == 'a' ? 'b' : 'a';
        rejects([&] { df::load(bad); });
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("run via tests/nano_dflash_interop.py");
    for (unsigned block : {4u, 8u})
        for (auto fmt : {"fp16", "mxfp4"})
            for (unsigned rank : {0u, 19u}) check(argv[1], block, fmt, rank);
    for (auto key : {"legacy-live", "live-legacy", "arch_id", "block_size", "width", "layers", "vocab", "vocab_rank",
                     "teacher_dim", "heads", "version", "magic", "offset"}) {
        auto bad = read_file(path(argv[1]) / ("bad-" + std::string(key)));
        rejects([&] { df::load(bad); });
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
