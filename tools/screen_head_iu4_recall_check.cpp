#include "strix/core/screen_head_iu4_bind.hpp"
#include <bit>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>

using namespace strix::core::screen_head_iu4;

namespace {
template<class T>
std::vector<T> load(const char *path, std::size_t stride) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = file.tellg();
    if (bytes <= 0 || static_cast<std::uintmax_t>(bytes) > SIZE_MAX ||
        static_cast<std::size_t>(bytes) % (stride * sizeof(T)))
        throw std::runtime_error(std::string("missing, empty or partial rows: ") + path);
    std::vector<T> data(static_cast<std::size_t>(bytes) / sizeof(T));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(data.data()), bytes))
        throw std::runtime_error(std::string("short read: ") + path);
    return data;
}

unsigned count(std::string_view s) {
    unsigned n = 0;
    const auto end = s.data() + s.size();
    const auto [ptr, ec] = std::from_chars(s.data(), end, n);
    if (ec != std::errc{} || ptr != end || !n) throw std::invalid_argument("invalid count");
    return n;
}
} // namespace

int main(int argc, char **argv) try {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    if (argc != 4 && argc != 6) {
        std::cerr << "usage: screen_head_iu4_recall_check codes.u8 scales.f16 hidden.f32 "
                     "[survivors candidates]\nRaw little-endian rows, width 3072, signed IU4 "
                     "low nibble first, one FP16 scale per 64 weights. Defaults 256 32.\n";
        return 2;
    }
    Options policy;
    if (argc == 6) {
        policy.survivors = count(argv[4]);
        policy.candidates = count(argv[5]);
    }
    const auto codes = load<std::uint8_t>(argv[1], width / 2);
    const auto scales = load<std::uint16_t>(argv[2], width / 64);
    const auto hidden = load<float>(argv[3], width);
    const Binding head(codes, scales);
    const auto rows = hidden.size() / width;
    std::vector<std::size_t> survivors;
    std::size_t misses = 0, final_misses = 0, scans = 0;
    for (std::size_t start = 0; start < rows; start += max_rows) {
        const auto batch = std::span(hidden).subspan(start * width,
            std::min<std::size_t>(rows - start, max_rows) * width);
        const auto screened = head.argmax_batch(batch, policy);
        const auto reference = head.argmax_batch(batch, Options{.greedy = false});
        for (std::size_t i = 0; i < screened.size(); ++i) {
            const auto &r = screened[i];
            const unsigned truth = reference[i].id;
            // Exact rescoring picks the lowest id on ties. A fallback can
            // repair the output but cannot restore shortlist recall.
            misses += std::find(r.candidates.begin(), r.candidates.end(), truth) == r.candidates.end();
            final_misses += r.id != truth;
            scans += r.exhaustive;
            survivors.push_back(r.exhaustive ? head.vocabulary() : r.survivors.size());
        }
    }
    std::sort(survivors.begin(), survivors.end());
    const double median = 0.5 * (double(survivors[(rows - 1) / 2]) + double(survivors[rows / 2]));
    const double percent = 100 * median / double(head.vocabulary());
    const bool pass = percent < 1 && !misses && !final_misses;
    std::cout << std::setprecision(12) << "rows=" << rows << " vocab=" << head.vocabulary()
              << " survivors=" << policy.survivors << " candidates=" << policy.candidates
              << " full_scans=" << scans << " median_survivor_pct=" << percent
              << " top1_recall=" << double(rows - misses) / double(rows)
              << " misses=" << misses << " final_misses=" << final_misses
              << " recall_gate=" << (pass ? "PASS" : "FAIL") << '\n';
    return pass ? 0 : 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
}
