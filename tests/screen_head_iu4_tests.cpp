#include "strix/core/screen_head_iu4.hpp"
#include <iostream>
#include <random>

using namespace strix::core::screen_head_iu4;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("IU4 screen contract");
}

int main() {
    static_assert(sizeof(Plane<prefix>) * 262144ULL == 67108864);
    constexpr unsigned n = 257;
    std::mt19937 rng(591);
    std::vector<std::uint8_t> codes(n * width / 2);
    std::vector<std::uint16_t> scales(n * width / 64, 0x3c00);
    std::vector<float> x(width * max_rows);
    std::vector<int> reference(n * width);
    for (bool random : {false, true}) {
        for (unsigned j = 0; j < reference.size(); ++j) {
            const int v = random ? int(rng() % 16) - 8 : (j % 2 ? 0 : (rng() % 2 ? -3 : 3));
            if (random) scales[j / 64] = j / 64 % 2 ? 0x4000 : 0x3c00;
            reference[j] = v * (scales[j / 64] == 0x4000 ? 2 : 1);
            if (j % 2 == 0) codes[j / 2] = std::uint8_t(v & 15);
            else codes[j / 2] |= std::uint8_t((v & 15) << 4);
        }
        for (unsigned j = 0; j < x.size(); ++j)
            x[j] = random ? float(int(rng() % 17) - 8) : float(reference[width * 9 + j]);
        ScreenHead head(codes, scales);
        for (unsigned rows : {1U, 2U, 4U, 8U}) {
            const auto batch = std::span(x).first(rows * width);
            const auto results = head.run(batch, {32, 8});
            const auto full = head.run(batch, {32, 8, 0, false});
            unsigned kept = 0, hits = 0, scans = 0;
            for (unsigned t = 0; t < rows; ++t) {
                double best = -1e30;
                unsigned id = 0;
                for (unsigned i = 0; i < n; ++i) {
                    double y = 0;
                    for (unsigned j = 0; j < width; ++j)
                        y += double(reference[i * width + j]) * x[t * width + j];
                    if (y > best) {
                        id = i;
                        best = y;
                    }
                }
                const auto &r = results.at(t);
                check(r.id == id && r.score == best && full[t].id == id && full[t].exhaustive);
                check(r.survivors.size() == 32 && r.candidates.size() == 8);
                kept += std::find(r.survivors.begin(), r.survivors.end(), id) != r.survivors.end();
                hits += std::find(r.candidates.begin(), r.candidates.end(), id) != r.candidates.end();
                scans += r.exhaustive;
            }
            if (!random) check(kept == rows && hits == rows && scans == 0);
            std::cout << "random=" << random << " T=" << rows << " prefix_hits=" << kept
                      << " shortlist_hits=" << hits << " fallback=" << scans << '\n';
        }
        check(head.run(std::span(x).first(width), {32, 8, 1e9})[0].exhaustive);
    }

    // Prefix ranks row zero first, but the omitted row wins on the tail.
    std::fill(scales.begin(), scales.end(), 0x3c00);
    std::fill(codes.begin(), codes.end(), 0);
    std::fill_n(codes.begin(), prefix / 2, 1);
    std::fill_n(codes.begin() + (width + prefix) / 2, tail / 2, 7);
    x.assign(width, 1);
    ScreenHead head(codes, scales);
    auto miss = head.run(x, {1, 1}).front();
    check(miss.candidates.front() == 0 && miss.exhaustive && miss.id == 1);
    std::fill(x.begin(), x.end(), 0);
    auto tie = head.run(x, {2, 2}).front();
    check(tie.id == 0 && tie.exhaustive);
    try {
        head.run(std::span(x).first(width - 1));
        check(false);
    } catch (const std::invalid_argument &) {}
}
