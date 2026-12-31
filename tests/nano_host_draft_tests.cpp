// CPU integration smoke. Link src/core/sha256.cpp with -Iinclude -Isrc.
#include "models/nemochonk/nano_host_draft.hpp"
#include "strix/spec/eagle3_verify_state.hpp"

#include <fstream>
#include <iostream>

using strix::models::nemochonk::NanoHostDraft;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("Nano proposal/verification contract failed");
}

int main(int argc, char** argv) try {
    // Optional real-capture oracle produced by nano_host_draft_interop.py.
    if (argc == 5 && std::string_view(argv[1]) == "--oracle") {
        const bool block = std::string_view(argv[2]) == "dflash";
        check(block || std::string_view(argv[2]) == "gru");
        NanoHostDraft draft(argv[3], block, 3072, 262144);
        std::ifstream in(argv[4], std::ios::binary);
        in.exceptions(std::ios::failbit | std::ios::badbit);
        std::array<float, 3 * 3072> taps{};
        std::array<unsigned, 6> tokens{};
        for (unsigned row = 0; row < 4; ++row) {
            in.read(reinterpret_cast<char*>(taps.data()), sizeof(taps));
            in.read(reinterpret_cast<char*>(tokens.data()), sizeof(tokens));
            const auto ids = draft.propose(taps, tokens[0], tokens[1], 4);
            check(std::equal(ids.begin(), ids.end(), tokens.begin() + 2));
        }
        return 0;
    }
    if (argc != 4) throw std::invalid_argument("expected GRU V2, DFlash FP16 and DFlash MXFP4 files");
    std::vector<float> taps(3 * 3072);
    for (std::size_t i = 0; i < taps.size(); ++i)
        taps[i] = (static_cast<float>(i % 71) - 35.f) / 32.f;
    for (int file = 1; file < argc; ++file) {
        check(NanoHostDraft::is_v2(argv[file]));
        NanoHostDraft draft(argv[file], file != 1, 3072, 262144);
        const auto full = draft.propose(taps, 11, 0, 4);
        const std::vector<unsigned> expected(full.begin(), full.end());
        for (unsigned k = 1; k <= 4; ++k) {
            const auto ids = draft.propose(taps, 11, 0, k);
            check(ids.size() == k && std::equal(ids.begin(), ids.end(), expected.begin()));
            for (unsigned n = 0; n <= k; ++n) {
                strix::spec::Eagle3VerifyState overlay(1, k + 2, 262144);
                check(overlay.begin(ids.data(), k));
                std::vector<unsigned> target(ids.begin(), ids.end());
                target.push_back(0);
                target[n] = (target[n] + 1) % 262144;
                const auto commit = overlay.verify(target.data(), target.size());
                check(commit.ok && commit.accept_len == n && commit.target == target[n] &&
                      overlay.committed_cursor() == n + 2);
            }
        }
        std::cout << argv[file] << " K=1..4 OK";
        for (auto id : expected) std::cout << ' ' << id;
        std::cout << '\n';
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
