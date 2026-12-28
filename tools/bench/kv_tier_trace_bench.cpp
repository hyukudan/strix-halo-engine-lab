// One whitespace-separated block-ID selection per line. Supply a page-aligned
// chronological payload file. Build with extent_io.cpp; on Linux add
// -DSTRIX_HAVE_LIBURING and link -luring to use the kernel queue.
#include "strix/tier/extent_io.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
template <typename T> T number(std::string_view text) {
    T value{};
    auto end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end) throw std::invalid_argument("invalid trace argument or ID");
    return value;
}
} // namespace
int main(int argc, char **argv) try {
    using namespace strix::tier;
    if (argc != 4 && argc != 5)
        throw std::invalid_argument("usage: kv_tier_trace_bench TRACE PAYLOAD RECORD_BYTES [MAX_READ_AMPLIFICATION]");
    std::ifstream trace(argv[1]);
    if (!trace) throw std::runtime_error("cannot open trace");
    auto size = number<std::size_t>(argv[3]);
    auto cap = argc == 5 ? number<double>(argv[4]) : 1.0;
    constexpr std::size_t capacity = 9 * extent_page;
    ExtentIo io(argv[2], capacity, true, true);
    std::uint64_t logical = 0, batches = 0;
    std::chrono::duration<double, std::micro> latency{};
    std::string line;
    while (std::getline(trace, line)) {
        std::istringstream input(line);
        std::vector<std::uint64_t> ids;
        for (std::string word; input >> word;)
            ids.push_back(number<std::uint64_t>(word));
        if (ids.empty()) continue;
        auto plan = plan_extents(ids, size, cap);
        logical += plan.logical_bytes;
        std::array<ExtentTicket, 2> pending{};
        std::size_t count = 0;
        auto drain = [&] {
            for (std::size_t i = 0; i < count; ++i) {
                io.wait(pending[i]);
                io.begin_copy(pending[i]);
                io.finish_copy(pending[i]);
            }
            count = 0;
        };
        auto start = std::chrono::steady_clock::now();
        for (auto range : plan.reads) {
            while (range.length) {
                auto bytes = std::min<std::uint64_t>(capacity, range.length);
                pending[count++] = io.read({range.offset, bytes}, static_cast<std::uint32_t>(batches));
                range.offset += bytes;
                range.length -= bytes;
                if (count == pending.size()) drain();
            }
        }
        drain();
        latency += std::chrono::steady_clock::now() - start;
        ++batches;
    }
    if (!trace.eof() || !logical) throw std::runtime_error("empty or unreadable trace");
    auto stats = io.stats();
    std::cout << "batches=" << batches << " logical_bytes=" << logical << " physical_bytes=" << stats.read_bytes
              << " amplification=" << static_cast<double>(stats.read_bytes) / static_cast<double>(logical)
              << " mean_batch_latency_us=" << latency.count() / static_cast<double>(batches)
              << " direct=" << stats.direct << " direct_fallback=" << stats.direct_fallback.value()
              << " uring=" << stats.uring << " uring_fallback=" << stats.uring_fallback.value() << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
